"""
Two-Brain Complementary 10 Hz Upper-Brain RL Parkour Trainer (Non-Destructive)
==============================================================================
Warm-starts from `apps/web_demo/public/assets/hexapod_cad/policy_nav.json`
and fine-tunes the 96D -> [128,128 ELU] -> 6D Tanh hierarchical strategic brain
to complement the Lower-Brain Parkour Specialists (`policy_squeeze_test.json` &
`policy_wallclimb_test.json`):

  - EC-1..EC-12 (preserved obstacle, U-maze, cliff, edge & slip competence)
  - EC-13 (Sub-Width Tight Slit 26-32 cm): crisp centering (vy/wz), slow approach
          (0.24-0.30 m/s), alphaL/alphaR=1.0 held with rear-body exit margin.
  - EC-14 (Ultra-Low Overhang 10.6-13.5 cm): deep crouch body_h=-0.040 held
          until rear legs L3/R3 fully clear ceiling exit.
  - EC-15 (Tall Climbable Ledge 55-115 mm): squares up perpendicular facing
          wall instead of wall-detour, clears alpha, commands steady mantle vx.

Also runs a coupled 10 Hz Brain 1 + 50 Hz Brain 2 C++ MuJoCo closed-loop test
under the exact +-2.94 Nm BAM STS3215 cap.

Exports ONLY to `policy_nav_test.json` (zero edits to production `policy_nav.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
from mujoco import rollout
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_upper_nav_rl import (
    ACT_DIM,
    CRITIC_DIM,
    GRID_LOCAL_X,
    GRID_LOCAL_Y,
    NAV_DT,
    OBS_DIM,
    AsymmetricUpperNavPolicy,
    RunningMeanStd,
    VectorizedNavEdgeWorld,
    botk_kth,
    decode_nav_action,
    encode_nav_action,
    topk_kth,
    _FRONT_CENTER_MASK,
    _FRONT_LEFT_MASK,
    _FRONT_RIGHT_MASK,
    _LEFT_EDGE_MASK,
    _NEAR_FRONT_MASK,
    _RIGHT_EDGE_MASK,
)
from packages.algos.motion_engine.train_hexapod_parkour_test import (
    BatchedParkourEnv,
    CAD_ASSETS_DIR,
    ARTIFACTS_DIR,
    DEFAULT_YAML,
    SCHEMA_PATH,
    TORQUE_LIMIT_NM,
)
from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    validate_policy_artifact,
)


def decode_cad_nav_action(raw_act: np.ndarray) -> np.ndarray:
    """Matches web demo main.ts 1:1 CAD decode ranges for 96D -> 6D."""
    a = np.clip(raw_act, -1.0, 1.0)
    out = np.empty_like(a, dtype=np.float32)
    out[..., 0] = np.clip(0.12 + 0.28 * a[..., 0], -0.25, 0.40)
    out[..., 1] = 0.22 * a[..., 1]
    out[..., 2] = 0.85 * a[..., 2]
    out[..., 3] = -0.020 * (a[..., 3] + 1.0)
    out[..., 4] = 0.50 * (a[..., 4] + 1.0)
    out[..., 5] = 0.50 * (a[..., 5] + 1.0)
    return out


def encode_cad_nav_action(phys_cmd: np.ndarray) -> np.ndarray:
    """Exact inverse of decode_cad_nav_action matching main.ts 1:1."""
    enc = np.empty_like(phys_cmd, dtype=np.float32)
    enc[..., 0] = np.clip((phys_cmd[..., 0] - 0.12) / 0.28, -1.0, 1.0)
    enc[..., 1] = np.clip(phys_cmd[..., 1] / 0.22, -1.0, 1.0)
    enc[..., 2] = np.clip(phys_cmd[..., 2] / 0.85, -1.0, 1.0)
    enc[..., 3] = np.clip(-phys_cmd[..., 3] / 0.020 - 1.0, -1.0, 1.0)
    enc[..., 4] = np.clip(phys_cmd[..., 4] / 0.50 - 1.0, -1.0, 1.0)
    enc[..., 5] = np.clip(phys_cmd[..., 5] / 0.50 - 1.0, -1.0, 1.0)
    return enc


_FAR_CENTER_MASK = (GRID_LOCAL_X >= 0.20) & (np.abs(GRID_LOCAL_Y) <= 0.08)


class ParkourNavEdgeWorld(VectorizedNavEdgeWorld):
    """Extends EC-1..EC-12 with CAD-calibrated EC-13..EC-17 (Bridge Gap + Slope Descent) & top-lid VL53L8CX ToF DR."""

    def reset_envs(self, ids: np.ndarray) -> None:
        r = self.rng
        for i in ids:
            self._clear_env_geom(i)
            # 40% EC-1..12, 35% EC-13..15 (slit/low/wall), 25% EC-16..17 (bridge gap & downward stairs/slope)
            u = r.random()
            if u < 0.40:
                ec = int(r.integers(1, 13))
            elif u < 0.75:
                ec = int(r.integers(13, 16))
            else:
                ec = int(r.integers(16, 18))
            self.scenario[i] = ec
            self.pos[i] = [0.0, 0.0, 0.061]
            self.yaw[i] = float(
                r.uniform(-math.pi, math.pi)
                if (r.random() < 0.20 and ec in (1, 6, 8, 12))
                else r.uniform(-0.28, 0.28)
            )
            self.vel_b[i] = 0.0
            self.roll[i] = 0.0
            self.pitch[i] = 0.0
            self.prev_cmd[i] = [0.30, 0.0, 0.0, -0.008, 0.0, 0.0]
            self.hist_vx[i] = 0.0
            self.hist_wz[i] = 0.0
            self.hist_fz[i] = 0.0
            self.stall_ema[i] = 0.0
            self.escape_phase[i] = 0.0
            self.turn_dir_bias[i] = 1.0 if r.random() < 0.5 else -1.0
            self.step_count[i] = 0

            if ec <= 12:
                # Reuse single-env logic for EC-1..12 via temporary overwrite avoidance
                if ec == 1:
                    wx = float(r.uniform(0.30, 0.70))
                    wy = float(r.uniform(-0.18, 0.18))
                    wh = float(r.uniform(0.16, 0.38))
                    hy = float(r.uniform(0.30, 0.55))
                    self._set_box(i, 0, wx, wy, wh, 0.06, hy)
                    if r.random() < 0.45:
                        side = 1.0 if r.random() < 0.5 else -1.0
                        self._set_box(i, 1, wx - 0.18, wy + side * (hy + 0.04), wh, 0.20, 0.06)
                    self.target[i] = [wx + 1.2, float(r.uniform(-0.3, 0.3))]
                elif ec == 2:
                    dx = float(r.uniform(0.18, 0.40))
                    hw = float(r.uniform(0.18, 0.26))
                    self._set_box(i, 0, dx, 0.0, 0.28, 0.05, hw + 0.06)
                    self._set_box(i, 1, dx - 0.30, hw, 0.28, 0.32, 0.05)
                    self._set_box(i, 2, dx - 0.30, -hw, 0.28, 0.32, 0.05)
                    self.stall_ema[i] = float(r.uniform(0.25, 0.65))
                    self.target[i] = [dx + 1.1, 0.0]
                elif ec == 3:
                    self.yaw[i] = float(r.choice([-1.0, 1.0]) * r.uniform(0.32, 0.68))
                    self.pos[i] = [0.0, float(r.uniform(-0.12, 0.12)), 0.105]
                    self._set_box(i, 0, -0.15, 0.0, 0.045, 0.25, 0.35)
                    self._set_box(i, 1, 0.10, 0.0, 0.095, 0.11, 0.35)
                    self._set_pit(i, 0, 0.255, 0.0, 0.045, 0.35, -0.06)
                    self._set_box(i, 2, 0.55, 0.0, 0.095, 0.25, 0.35)
                    self.target[i] = [1.80, 0.0]
                elif ec == 4:
                    side = 1.0 if r.random() < 0.5 else -1.0
                    self.pos[i] = [0.0, side * float(r.uniform(0.27, 0.34)), 0.130]
                    self.yaw[i] = float(r.uniform(-0.20, 0.20))
                    self._set_box(i, 0, 0.20, 0.0, 0.070, 0.35, 0.34)
                    self._set_box(i, 1, 0.70, 0.0, 0.095, 0.22, 0.34)
                    self.target[i] = [1.80, 0.0]
                elif ec == 5:
                    w_half = float(r.uniform(0.130, 0.165))
                    self._set_box(i, 0, 0.50, w_half + 0.04, 0.22, 0.55, 0.04)
                    self._set_box(i, 1, 0.50, -(w_half + 0.04), 0.22, 0.55, 0.04)
                    self.ceil_zone[i] = [0.08, 0.95, w_half, float(r.uniform(0.110, 0.145))]
                    self.pos[i, 1] = float(r.uniform(-0.03, 0.03))
                    self.target[i] = [1.65, 0.0]
                elif ec == 6:
                    h1 = float(r.uniform(0.040, 0.065))
                    h2 = float(r.uniform(0.075, 0.115))
                    self._set_box(i, 0, 0.35, 0.0, h1, 0.14, 0.45)
                    self._set_box(i, 1, 0.65, 0.0, h2, 0.20, 0.45)
                    self.target[i] = [1.80, float(r.uniform(-0.08, 0.08))]
                elif ec == 7:
                    self._set_box(i, 0, 0.19, float(r.uniform(-0.08, 0.08)), 0.20, 0.06, 0.16)
                    self.stuck_force[i] = 1.0
                    self.stall_ema[i] = float(r.uniform(0.55, 0.85))
                    self.escape_phase[i] = 0.85
                    self.hist_vx[i] = 0.01
                    self.prev_cmd[i, 0] = 0.36
                    self.target[i] = [1.50, 0.0]
                elif ec == 8:
                    self.friction[i] = float(r.uniform(0.18, 0.35))
                    self._set_box(i, 0, 0.45, 0.08, 0.032, 0.12, 0.12)
                    self._set_box(i, 1, 0.85, -0.09, 0.038, 0.12, 0.12)
                    self.vel_b[i, 0] = 0.14
                    self.prev_cmd[i, 0] = 0.36
                    self.hist_vx[i] = 0.14
                    self.roll[i] = float(r.choice([-1.0, 1.0]) * r.uniform(0.15, 0.22))
                    self.target[i] = [1.80, float(r.uniform(-0.20, 0.20))]
                elif ec == 9:
                    px = float(r.uniform(0.55, 0.85))
                    self._set_pit(i, 0, px, 0.0, 0.25, 0.36, -0.24)
                    self.target[i] = [px + 1.2, float(r.uniform(-0.2, 0.2))]
                elif ec == 10:
                    wx = float(r.uniform(0.24, 0.42))
                    self._set_box(i, 0, wx, float(r.uniform(-0.06, 0.06)), 0.30, 0.06, 0.38)
                    self.vel_b[i, 0] = float(r.uniform(0.35, 0.42))
                    self.hist_vx[i] = self.vel_b[i, 0]
                    self.prev_cmd[i, 0] = 0.40
                    self.target[i] = [wx + 1.2, 0.0]
                elif ec == 11:
                    self._set_box(i, 0, 0.42, 0.0, 0.28, 0.06, 0.32)
                    self.target[i] = [1.45, float(r.choice([-0.15, 0.15]))]
                else:
                    self._set_box(i, 0, 0.50, 0.0, float(r.uniform(0.04, 0.090)), 0.16, 0.45)
                    self._set_box(i, 1, 0.85, float(r.choice([-0.24, 0.24])), 0.22, 0.12, 0.10)
                    self.target[i] = [1.75, 0.0]
            elif ec == 13:
                # EC-13: Extreme Sub-Width Slit (26..31 cm inner gap)
                w_half = float(r.uniform(0.130, 0.155))
                self._set_box(i, 0, 0.60, w_half + 0.04, 0.22, 0.45, 0.04)
                self._set_box(i, 1, 0.60, -(w_half + 0.04), 0.22, 0.45, 0.04)
                self.pos[i, 1] = float(r.uniform(-0.035, 0.035))
                self.target[i] = [1.75, 0.0]
            elif ec == 14:
                # EC-14: Ultra-Low Overhang Beam/Tunnel (10.6..13.5 cm) with realistic crouch pitch jitter
                self.ceil_zone[i] = [0.22, 0.98, 0.32, float(r.uniform(0.106, 0.135))]
                self.pitch[i] = float(r.uniform(-0.14, 0.18))
                self.roll[i] = float(r.uniform(-0.08, 0.08))
                self.target[i] = [1.75, float(r.uniform(-0.08, 0.08))]
            elif ec == 15:
                # EC-15: Tall Climbable Vertical Ledge (55..115 mm) -> square up & drive!
                h_wall = float(r.uniform(0.055, 0.115))
                self._set_box(i, 0, 0.72, 0.0, h_wall, 0.45, 0.48)
                self.yaw[i] = float(r.uniform(-0.26, 0.26))
                self.target[i] = [1.75, 0.0]
            elif ec == 16:
                # EC-16: Bridge Gap Between Two Staircases (platform -> 9..13 cm deep U-gap -> same-height far platform)
                plat_h = float(r.uniform(0.14, 0.22))
                gap_w = float(r.uniform(0.09, 0.13))
                self.pos[i] = [0.0, float(r.uniform(-0.08, 0.08)), plat_h + 0.061]
                self.yaw[i] = float(r.uniform(-0.24, 0.24))
                self._set_box(i, 0, -0.08, 0.0, plat_h, 0.28, 0.55)
                self._set_box(i, 1, 0.20 + gap_w + 0.45, 0.0, plat_h, 0.45, 0.55)
                if r.random() < 0.50:
                    # Course 8 gibi sol/sag kenarda sari isaret diregi (merkezden uzakta)
                    side_p = 1.0 if r.random() < 0.5 else -1.0
                    self._set_box(i, 2, 0.20 + gap_w * 0.5, side_p * 0.26, plat_h + 0.08, 0.04, 0.04)
                self.target[i] = [1.80, float(r.uniform(-0.10, 0.10))]
            else:
                # EC-17: Monotonic Downward Staircase / Slope Descent (3..4 inen basamak)
                h0 = float(r.uniform(0.15, 0.22))
                self.pos[i] = [0.0, float(r.uniform(-0.08, 0.08)), h0 + 0.061]
                self.yaw[i] = float(r.uniform(-0.22, 0.22))
                self.roll[i] = float(r.uniform(-0.12, 0.12))
                self.pitch[i] = float(r.uniform(-0.14, 0.14))
                self._set_box(i, 0, -0.05, 0.0, h0, 0.24, 0.55)
                self._set_box(i, 1, 0.34, 0.0, h0 * 0.68, 0.15, 0.55)
                self._set_box(i, 2, 0.64, 0.0, h0 * 0.34, 0.15, 0.55)
                self.target[i] = [1.85, float(r.uniform(-0.10, 0.10))]

            self.prev_goal_dist[i] = float(
                math.hypot(self.target[i, 0] - self.pos[i, 0], self.target[i, 1] - self.pos[i, 1])
            )

    def _compute_side_ceil_tof(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rear-inclusive side & ceiling ToF matching renderer.ts Step 1 upgrade."""
        clear_l = np.ones(self.N, dtype=np.float64)
        clear_r = np.ones(self.N, dtype=np.float64)
        cy = np.cos(self.yaw)
        sy = np.sin(self.yaw)
        d_probe = np.linspace(0.06, 0.55, 10)

        for ahead in (0.26, 0.06, -0.14):
            ox = self.pos[:, 0:1] + cy[:, None] * ahead
            oy = self.pos[:, 1:2] + sy[:, None] * ahead

            wx_l = ox - sy[:, None] * d_probe[None, :]
            wy_l = oy + cy[:, None] * d_probe[None, :]
            zl = self.query_height_batched(wx_l, wy_l) - (self.pos[:, 2:3] - 0.061)
            hit_l = zl > 0.09
            idx_l = np.argmax(hit_l, axis=1)
            cl_a = np.where(np.any(hit_l, axis=1), np.clip(d_probe[idx_l], 0.04, 1.0), 1.0)
            clear_l = np.minimum(clear_l, cl_a)

            wx_r = ox + sy[:, None] * d_probe[None, :]
            wy_r = oy - cy[:, None] * d_probe[None, :]
            zr = self.query_height_batched(wx_r, wy_r) - (self.pos[:, 2:3] - 0.061)
            hit_r = zr > 0.09
            idx_r = np.argmax(hit_r, axis=1)
            cr_a = np.where(np.any(hit_r, axis=1), np.clip(d_probe[idx_r], 0.04, 1.0), 1.0)
            clear_r = np.minimum(clear_r, cr_a)

        # Dual-zone top-lid VL53L8CX ceiling clearance (overhead [-0.20..0] + ahead cone [0..+0.34m]):
        # Temiz zemin/tavan verisi dondurur ki Teacher (expert) hatali dropout etiketi almasin;
        # student gozlem gurultusunu base get_observations(add_noise=True) ekler.
        in_cz = (
            (self.pos[:, 0] + 0.34 >= self.ceil_zone[:, 0])
            & (self.pos[:, 0] - 0.20 <= self.ceil_zone[:, 1])
            & (np.abs(self.pos[:, 1]) <= self.ceil_zone[:, 2] + 0.08)
            & (self.ceil_zone[:, 3] < 0.90)
        )
        clear_c = np.where(in_cz, np.clip(self.ceil_zone[:, 3] - (self.pos[:, 2] - 0.061), 0.04, 1.0), 1.0)
        return clear_l, clear_r, clear_c

    def compute_expert_physical_commands(self, obs: np.ndarray, info: Dict[str, np.ndarray]) -> np.ndarray:
        cmd = super().compute_expert_physical_commands(obs, info)
        fw = info["front_wall_peak"]
        clear_l = info["clear_l"]
        clear_r = info["clear_r"]
        clear_c = info["clear_c"]
        yaw_err = info["yaw_err"]

        # Clamp speeds to compact CAD envelope & handle tall climbable walls (0.050..0.122m) cleanly
        cmd_vx = np.clip(cmd[:, 0], -0.25, 0.38)
        cmd_vy = np.clip(cmd[:, 1], -0.22, 0.22)
        cmd_wz = np.clip(cmd[:, 2], -0.85, 0.85)
        body_h = cmd[:, 3].copy()
        alpha_l = cmd[:, 4].copy()
        alpha_r = cmd[:, 5].copy()

        narrow_ahead = (info["front_left_peak"] > 0.09) & (info["front_right_peak"] > 0.09) & (fw < 0.04)
        in_slit = ((clear_l < 0.22) & (clear_r < 0.22)) | narrow_ahead
        low_ceil = clear_c < 0.20

        # Mode 1: Open-top tight slit -> alpha=1.0, body_h=0.0 (Quadruped-Morph tuck)
        # Mode 2: Wide low overhang -> alpha=0.0, body_h=-0.040 (flat-splay)
        # Mode 3: Combined narrow + low culvert -> both active
        al_wall = np.where((clear_l < 0.22) & (clear_r < 0.22), np.clip((0.26 - clear_l) * 8.0, 0.70, 1.0), 1.0)
        ar_wall = np.where((clear_l < 0.22) & (clear_r < 0.22), np.clip((0.26 - clear_r) * 8.0, 0.70, 1.0), 1.0)
        alpha_l = np.where(in_slit, al_wall, 0.0)
        alpha_r = np.where(in_slit, ar_wall, 0.0)
        body_h = np.where(low_ceil, np.clip(-0.040 + (clear_c - 0.105) * 0.25, -0.040, -0.025), np.where(in_slit, 0.0, body_h))
        cmd_vy = np.where((clear_l < 0.24) & (clear_r < 0.24), np.clip((clear_l - clear_r) * 1.1, -0.14, 0.14), cmd_vy)
        cmd_vx = np.where(in_slit | low_ceil, np.minimum(cmd_vx, 0.29), cmd_vx)
        wide_low = low_ceil & (~in_slit) & (fw < 0.04)
        cmd_vx = np.where(wide_low, np.where(np.abs(yaw_err) < 0.45, 0.28, 0.14), cmd_vx)
        cmd_vy = np.where(wide_low, 0.0, cmd_vy)
        cmd_wz = np.where(wide_low, np.clip(2.0 * yaw_err, -0.75, 0.75), cmd_wz)

        # Tall climbable wall (0.050 .. 0.122 m)
        tall_climb = (fw >= 0.050) & (fw <= 0.122) & (~in_slit) & (~low_ceil)
        cmd_vx = np.where(tall_climb, np.where(np.abs(yaw_err) < 0.28, 0.31, 0.14), cmd_vx)
        cmd_wz = np.where(tall_climb, np.clip(1.6 * yaw_err, -0.75, 0.75), cmd_wz)
        body_h = np.where(tall_climb, 0.0, body_h)
        alpha_l = np.where(tall_climb, 0.0, alpha_l)
        alpha_r = np.where(tall_climb, 0.0, alpha_r)

        # U-profili yarik vs Monotonik inis merdiveni (EC-16 & EC-17)
        elev_63 = obs[:, 0:63]
        near_cliff = botk_kth(elev_63[:, _NEAR_FRONT_MASK], 2)
        near_or_front_cliff = np.minimum(info["front_cliff_low"], near_cliff)
        far_center_peak = topk_kth(elev_63[:, _FAR_CENTER_MASK], 2)
        far_recovery = far_center_peak - near_or_front_cliff
        is_u_gap = (
            (near_or_front_cliff < -0.075)
            & (far_recovery >= 0.065)
            & (far_center_peak >= -0.035)
            & (fw <= 0.125)
            & (~in_slit)
            & (~low_ceil)
        )
        is_mono_descent = (
            (~is_u_gap)
            & (near_or_front_cliff < -0.035)
            & (fw <= 0.125)
            & (~in_slit)
            & (~low_ceil)
            & (~tall_climb)
        )
        cmd_vx = np.where(is_u_gap, np.where(np.abs(yaw_err) < 0.35, 0.34, 0.16), cmd_vx)
        cmd_vy = np.where(is_u_gap, 0.0, cmd_vy)
        cmd_wz = np.where(is_u_gap, np.clip(2.0 * yaw_err, -0.65, 0.65), cmd_wz)
        body_h = np.where(is_u_gap, 0.0, body_h)

        cmd_vx = np.where(is_mono_descent, np.where(np.abs(yaw_err) < 0.35, 0.26, 0.14), cmd_vx)
        cmd_vy = np.where(is_mono_descent, 0.0, cmd_vy)
        cmd_wz = np.where(is_mono_descent, np.clip(2.2 * yaw_err, -0.75, 0.75), cmd_wz)
        body_h = np.where(is_mono_descent, 0.0, body_h)

        cmd[:, 0] = cmd_vx
        cmd[:, 1] = cmd_vy
        cmd[:, 2] = cmd_wz
        cmd[:, 3] = body_h
        cmd[:, 4] = alpha_l
        cmd[:, 5] = alpha_r
        return cmd


def load_nav_warmstart(model: AsymmetricUpperNavPolicy, actor_rms: RunningMeanStd, path: Path, device: torch.device) -> None:
    art = json.loads(path.read_text(encoding="utf-8"))
    w = art["weights"]
    sd = model.actor_net.state_dict()
    sd["0.weight"].copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device))
    sd["0.bias"].copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device))
    sd["2.weight"].copy_(torch.tensor(w["layer_1_w"], dtype=torch.float32, device=device))
    sd["2.bias"].copy_(torch.tensor(w["layer_1_b"], dtype=torch.float32, device=device))
    sd["4.weight"].copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device))
    sd["4.bias"].copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device))

    norm = art["manifest"]["normalizer"]
    actor_rms.mean = np.array(norm["mean"], dtype=np.float64)
    actor_rms.var = np.maximum(np.array(norm["var"], dtype=np.float64), 1e-6)
    actor_rms.count = 50_000.0
    print(f"  [WARM-START] Loaded {path.name}", flush=True)


def export_nav_test_policy(
    model: AsymmetricUpperNavPolicy,
    actor_rms: RunningMeanStd,
    out_paths: List[Path],
    total_steps: int,
) -> None:
    weights_dict: Dict[str, list] = {}
    linear_layers = [m for m in model.actor_net if isinstance(m, nn.Linear)]
    for idx, layer in enumerate(linear_layers):
        weights_dict[f"layer_{idx}_w"] = layer.weight.detach().cpu().numpy().tolist()
        weights_dict[f"layer_{idx}_b"] = layer.bias.detach().cpu().numpy().tolist()

    manifest = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": compute_file_sha256(DEFAULT_YAML),
        "kind": "perpetual",
        "slot": "nav_test",
        "description": f"1:1 CAD Hexapod 10Hz Complementary Upper-Brain Parkour RL Policy ({total_steps:,} steps)",
        "obs_spec": [
            {"term": "elevation_grid_nav", "dim": 63, "scale": 1.0, "clip": 0.40},
            {"term": "tof_side_ceil", "dim": 3, "scale": 1.0, "clip": 1.0},
            {"term": "target_and_clearance", "dim": 4, "scale": 1.0, "clip": 1.0},
            {"term": "posture_and_contacts", "dim": 6, "scale": 1.0, "clip": 1.0},
            {"term": "vel_and_prev_cmd", "dim": 6, "scale": 1.0, "clip": 1.0},
            {"term": "temporal_memory_4frame", "dim": 14, "scale": 1.0, "clip": 1.0},
        ],
        "action_spec": {"type": "pd_target_offset", "dim": 6, "scale": 1.0, "clip": 1.0},
        "normalizer": {"mean": actor_rms.mean.tolist(), "var": actor_rms.var.tolist(), "eps": 1e-8},
        "control": {"physics_dt": 0.02, "decimation": 5},
        "network": {
            "layers": [
                {"in_dim": 96, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 6, "type": "dense", "units": 6, "act": "tanh"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights_dict),
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    validate_policy_artifact(artifact, schema_path=SCHEMA_PATH)
    json_str = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json_str, encoding="utf-8")


def _load_mlp_runner(path: Path):
    art = json.loads(path.read_text(encoding="utf-8"))
    norm = art["manifest"]["normalizer"]
    mean = np.array(norm["mean"], dtype=np.float64)
    inv_std = 1.0 / np.sqrt(np.array(norm["var"], dtype=np.float64) + float(norm.get("eps", 1e-8)))
    scale = float(art["manifest"]["action_spec"]["scale"])
    layers = art["manifest"]["network"]["layers"]
    w = art["weights"]
    weights = [(np.array(w[f"layer_{i}_w"], dtype=np.float64), np.array(w[f"layer_{i}_b"], dtype=np.float64), l["act"]) for i, l in enumerate(layers)]

    def infer(obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - mean) * inv_std, -5.0, 5.0)
        for W, b, act in weights:
            x = x @ W.T + b
            if act == "elu":
                x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
            elif act == "tanh":
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)

    return infer, scale


def run_coupled_mujoco_eval(nav_path: Path) -> None:
    """Validates coupled Brain 1 (10Hz nav_test) + Brain 2 (50Hz squeeze_test / wallclimb_test) in C++ MuJoCo."""
    sqz_path = CAD_ASSETS_DIR / "policy_squeeze_test.json"
    wc_path = CAD_ASSETS_DIR / "policy_wallclimb_test.json"
    if not (sqz_path.exists() and wc_path.exists() and nav_path.exists()):
        print("  [Coupled Two-Brain Eval] Skipped (missing one or more *_test.json files).", flush=True)
        return

    nav_infer, _ = _load_mlp_runner(nav_path)
    sqz_infer, sqz_scale = _load_mlp_runner(sqz_path)
    wc_infer, wc_scale = _load_mlp_runner(wc_path)

    print("-" * 86, flush=True)
    print("  [COUPLED TWO-BRAIN MUJOCO CLOSED-LOOP BENCHMARK (+-2.94 Nm BAM)]", flush=True)
    for label, task, lane_idx, goal_x, dur_s in [
        ("Two-Brain Case A1: 28cm Sub-Width Slit", "squeeze", 2, 1.35, 7.2),
        ("Two-Brain Case A2: 10.5cm Ultra-Low Overhang", "squeeze", 4, 1.35, 7.2),
        ("Two-Brain Case B: 96mm Sheer Vertical Wall", "wallclimb", 4, 1.15, 7.5),
    ]:
        env = BatchedParkourEnv(task=task, num_envs=1, num_threads=1, seed=111)
        env.reset_envs(np.array([0], dtype=np.int64), randomize=False, fixed_lane=lane_idx)
        env.action_scale = sqz_scale if task == "squeeze" else wc_scale
        lower_infer = sqz_infer if task == "squeeze" else wc_infer

        h_vx, h_wz, h_fz = np.zeros(4), np.zeros(4), np.zeros(4)
        stall_ema, esc_phase = 0.0, 0.0
        prev_cmd = np.array([0.28, 0.0, 0.0, -0.008, 0.0, 0.0], dtype=np.float32)
        peak_tau = 0.0
        fell = False
        best_x = float(env.states[0, 1])
        best_z = float(env.states[0, 3])
        passed_ever = False
        steps_50hz = int(round(dur_s / 0.02))
        lane = env.lane_meta[lane_idx]

        for s_idx in range(steps_50hz):
            qpos = env.states[0, 1:26]
            qvel = env.states[0, 26:50]
            tx, ty, tz = float(qpos[0]), float(qpos[1]), float(qpos[2])
            qw, qx, qy, qz = qpos[3:7]
            gz = -(qw * qw - qx * qx - qy * qy + qz * qz)
            best_x = max(best_x, tx)
            best_z = max(best_z, tz)
            if task == "squeeze":
                if tx >= 1.14 and gz < -0.60:
                    passed_ever = True
            else:
                if tx >= 0.68 and tz >= lane["h2"] + 0.032 and gz < -0.65:
                    passed_ever = True
            if gz > -0.25 or tz < 0.015:
                fell = True
                break

            if s_idx % 5 == 0:
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                cy_v, sy_v = math.cos(yaw), math.sin(yaw)
                wx_g = tx + cy_v * GRID_LOCAL_X - sy_v * GRID_LOCAL_Y
                wy_g = ty + sy_v * GRID_LOCAL_X + cy_v * GRID_LOCAL_Y
                gz_g = env.get_grid_terrain_z(wx_g, wy_g)
                el_63 = np.clip((gz_g - tz) + 0.060, -0.25, 0.40)

                cl, cr, cc = 1.0, 1.0, 1.0
                if task == "squeeze":
                    if (tx + 0.28 >= lane["x_start"]) and (tx - 0.22 <= lane["x_end"]) and lane["half_w"] < 0.5:
                        cl = max(0.04, lane["half_w"] - (ty - lane["y_center"]))
                        cr = max(0.04, lane["half_w"] + (ty - lane["y_center"]))
                    if (tx + 0.36 >= lane["ceil_x_start"]) and (tx - 0.22 <= lane["ceil_x_end"]) and lane["ceil_h"] < 0.5:
                        cc = max(0.04, lane["ceil_h"] - (tz - 0.061))

                dx_g, dy_g = goal_x - tx, lane["y_center"] - ty
                dist_g = math.hypot(dx_g, dy_g)
                y_err = math.atan2(math.sin(math.atan2(dy_g, dx_g) - yaw), math.cos(math.atan2(dy_g, dx_g) - yaw))
                vx_b = cy_v * float(qvel[0]) + sy_v * float(qvel[1])
                vy_b = -sy_v * float(qvel[0]) + cy_v * float(qvel[1])
                wz_w = float(qvel[5])
                roll_r = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
                pitch_r = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))

                fw_now = float(topk_kth(el_63[_FRONT_CENTER_MASK], 2))
                h_vx[1:], h_vx[0] = h_vx[:-1].copy(), vx_b
                h_wz[1:], h_wz[0] = h_wz[:-1].copy(), wz_w
                h_fz[1:], h_fz[0] = h_fz[:-1].copy(), fw_now
                stall_ema = 0.82 * stall_ema + 0.18 * (1.0 if (prev_cmd[0] > 0.15 and abs(vx_b) < 0.045) else 0.0)
                esc_phase = 1.0 if stall_ema > 0.55 else max(0.0, esc_phase - 0.12)

                o_nav = np.zeros(OBS_DIM, dtype=np.float32)
                o_nav[0:63] = el_63
                o_nav[63:66] = [cl, cr, cc]
                o_nav[66:70] = [min(dist_g / 3.0, 1.0), math.sin(y_err), math.cos(y_err), 1.0]
                o_nav[70:76] = [roll_r, pitch_r, 1.0, 1.0, 1.0, 1.0]
                o_nav[76:82] = [vx_b, vy_b, wz_w, prev_cmd[0], prev_cmd[1], prev_cmd[2]]
                o_nav[82:86] = h_vx
                o_nav[86:90] = h_wz
                o_nav[90:94] = h_fz
                o_nav[94:96] = [stall_ema, esc_phase]

                prev_cmd = decode_cad_nav_action(nav_infer(o_nav))

            if task == "squeeze":
                al_cmd = 1.0 if (prev_cmd[4] > 0.55 or cl < 0.22) else float(prev_cmd[4])
                ar_cmd = 1.0 if (prev_cmd[5] > 0.55 or cr < 0.22) else float(prev_cmd[5])
                bh_cmd = min(float(prev_cmd[3]), -0.036) if cc < 0.20 else (0.0 if (al_cmd > 0.55 or ar_cmd > 0.55) else float(prev_cmd[3]))
                posture_mode = 1.0 if (bh_cmd < -0.018) else 0.0
                env.commands[0] = [prev_cmd[0], prev_cmd[1], prev_cmd[2], bh_cmd, al_cmd, ar_cmd, posture_mode]
            else:
                env.commands[0] = [prev_cmd[0], prev_cmd[1], prev_cmd[2], 0.06, 0.0, 0.0, 4.0]

            obs_l, _ = env.get_observations(add_noise=False)
            act_l = lower_infer(obs_l[0])[None, :]
            _, _, _, done_arr = env.step(act_l)
            peak_tau = max(peak_tau, env.last_peak_tau)
            if bool(done_arr[0]):
                break

        passed = (not fell) and passed_ever
        print(
            f"  [{label}] Passed={passed} | max_x={best_x:+.3f}m | max_z={best_z:+.3f}m | "
            f"PeakTau={peak_tau:.3f} Nm | Fell={fell}",
            flush=True,
        )


def train_nav_parkour(bc_epochs: int = 25, ppo_updates: int = 60) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_paths = [
        CAD_ASSETS_DIR / "policy_nav_test.json",
        ARTIFACTS_DIR / "policy_nav_test.json",
    ]
    print("=" * 86, flush=True)
    print("  10 Hz COMPLEMENTARY UPPER-BRAIN RL NAV TRAINER (EC-1..EC-15 -> policy_nav_test.json)", flush=True)
    print(f"  Device={device} | Output={out_paths[0]}", flush=True)
    print("=" * 86, flush=True)

    env = ParkourNavEdgeWorld(num_envs=512, seed=2027)
    model = AsymmetricUpperNavPolicy().to(device)
    actor_rms = RunningMeanStd(shape=(OBS_DIM,))
    critic_rms = RunningMeanStd(shape=(CRITIC_DIM,))

    nav_src = CAD_ASSETS_DIR / "policy_nav.json"
    if nav_src.exists():
        load_nav_warmstart(model, actor_rms, nav_src, device)

    # Phase A: Short BC Calibration across EC-1..EC-15
    bc_obs_list, bc_act_list = [], []
    for _ in range(70):
        obs_np, c_obs_np, info = env.get_observations(add_noise=True)
        actor_rms.update(obs_np)
        critic_rms.update(c_obs_np)
        exp_cmd = env.compute_expert_physical_commands(obs_np, info)
        bc_obs_list.append(obs_np)
        bc_act_list.append(encode_cad_nav_action(exp_cmd))
        step_cmd = exp_cmd.copy()
        step_cmd[:, :3] += env.rng.normal(0.0, 0.03, size=(env.N, 3))
        env.step(step_cmd)

    bc_obs_t = torch.tensor(actor_rms.normalize(np.concatenate(bc_obs_list, axis=0)), dtype=torch.float32, device=device)
    bc_act_t = torch.tensor(np.concatenate(bc_act_list, axis=0), dtype=torch.float32, device=device)
    bc_opt = optim.Adam(model.actor_net.parameters(), lr=8e-4)
    loss_fn = nn.SmoothL1Loss()
    n_samples = bc_obs_t.shape[0]
    bs = 1024
    t0 = time.time()

    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, n_samples, bs):
            idx = perm[st : st + bs]
            l = loss_fn(model(bc_obs_t[idx]), bc_act_t[idx])
            bc_opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            bc_opt.step()
            ep_loss += float(l.item())
            n_b += 1
        if ep % 10 == 0 or ep == bc_epochs:
            print(f"    BC Epoch {ep:2d}/{bc_epochs} | SmoothL1={ep_loss / max(1, n_b):.5f}", flush=True)

    # Phase B: Closed-Loop PPO Fine-Tuning
    ppo_opt = optim.Adam(model.parameters(), lr=3.0e-4, eps=1e-5)
    rollout_steps = 32
    env.reset_envs(np.arange(env.N))
    cur_o, cur_co, cur_info = env.get_observations(add_noise=True)
    best_rew = -1e9
    total_nav_steps = 0

    for upd in range(1, ppo_updates + 1):
        frac = 1.0 - (upd - 1.0) / ppo_updates
        for pg in ppo_opt.param_groups:
            pg["lr"] = 3.0e-4 * max(0.15, frac)
        bc_anchor_coef = 0.50 * max(0.10, frac)

        ro_o = torch.zeros((rollout_steps, env.N, OBS_DIM), dtype=torch.float32, device=device)
        ro_co = torch.zeros((rollout_steps, env.N, CRITIC_DIM), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, env.N, ACT_DIM), dtype=torch.float32, device=device)
        ro_prev_act = torch.zeros((rollout_steps, env.N, ACT_DIM), dtype=torch.float32, device=device)
        ro_exp = torch.zeros((rollout_steps, env.N, ACT_DIM), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        prev_enc_act = torch.tensor(encode_cad_nav_action(env.prev_cmd), dtype=torch.float32, device=device)

        for st in range(rollout_steps):
            critic_rms.update(cur_co)
            no_t = torch.tensor(actor_rms.normalize(cur_o), dtype=torch.float32, device=device)
            nco_t = torch.tensor(critic_rms.normalize(cur_co), dtype=torch.float32, device=device)
            ro_exp[st] = torch.tensor(encode_cad_nav_action(env.compute_expert_physical_commands(cur_o, cur_info)), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(no_t, nco_t)

            phys_cmd = decode_cad_nav_action(act_t.cpu().numpy())
            next_o, next_co, rew_np, done_np = env.step(phys_cmd)
            _, _, next_info = env.get_observations(add_noise=False)

            ro_o[st] = no_t
            ro_co[st] = nco_t
            ro_prev_act[st] = prev_enc_act
            ro_act[st] = act_t
            ro_lp[st] = lp_t
            ro_val[st] = val_t
            ro_rew[st] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[st] = torch.tensor(done_np, dtype=torch.float32, device=device)
            prev_enc_act = act_t.clone()
            cur_o, cur_co, cur_info = next_o, next_co, next_info

        total_nav_steps += rollout_steps * env.N
        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_co), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew)
            last_gae = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                delta = ro_rew[t] + 0.98 * nv * nonterm - ro_val[t]
                adv[t] = last_gae = delta + 0.98 * 0.95 * nonterm * last_gae
            ret = adv + ro_val

        b_o = ro_o.reshape(-1, OBS_DIM)
        b_co = ro_co.reshape(-1, CRITIC_DIM)
        b_act = ro_act.reshape(-1, ACT_DIM)
        b_prev_act = ro_prev_act.reshape(-1, ACT_DIM)
        b_exp = ro_exp.reshape(-1, ACT_DIM)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        inds = np.arange(b_o.shape[0])
        for _ in range(4):
            np.random.shuffle(inds)
            for s in range(0, b_o.shape[0], 1024):
                mb = inds[s : s + 1024]
                _, new_lp, ent, new_val = model.get_action_and_value(b_o[mb], b_co[mb], b_act[mb])
                ratio = (new_lp - b_lp[mb]).exp()
                pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                pred_act = model(b_o[mb])
                anchor_loss = loss_fn(pred_act, b_exp[mb])
                smooth_loss = ((pred_act[:, :3] - b_prev_act[mb, :3]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean() + bc_anchor_coef * anchor_loss + 0.015 * smooth_loss
                ppo_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ppo_opt.step()

        mean_rew = float(ro_rew.mean().item())
        if upd % 15 == 0 or upd == ppo_updates:
            print(f"    PPO Update {upd:2d}/{ppo_updates} | Steps={total_nav_steps:9,d} | Rew={mean_rew:+.3f} | Anchor={bc_anchor_coef:.2f}", flush=True)
        if mean_rew > best_rew and upd >= 10:
            best_rew = mean_rew
            export_nav_test_policy(model, actor_rms, out_paths, total_nav_steps)

    if best_rew <= -1e8:
        export_nav_test_policy(model, actor_rms, out_paths, total_nav_steps)
    print(f"  [DONE] nav_test exported ({time.time() - t0:.1f}s) -> {out_paths[0]}", flush=True)
    run_coupled_mujoco_eval(out_paths[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-epochs", type=int, default=25)
    parser.add_argument("--ppo-updates", type=int, default=60)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    out_nav = CAD_ASSETS_DIR / "policy_nav_test.json"
    if args.eval_only:
        run_coupled_mujoco_eval(out_nav)
    else:
        train_nav_parkour(bc_epochs=args.bc_epochs, ppo_updates=args.ppo_updates)
