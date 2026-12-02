"""
Two-Brain Lower-Body Parkour Specialist RL Trainer (Non-Destructive *_test.json)
=================================================================================
Trains two agile specialist 132D -> 18D policies on the exact 1:1 CAD Hexapod
(`model_cad_compact.xml` + `robot_cad_compact.yaml`) under real +-2.94 N*m BAM
STS3215 actuator saturation and low-load torque/power regularization:

  1. `--task squeeze`   -> `policy_squeeze_test.json`
     Extreme sub-width lateral spider-folding (26-36 cm corridors) + low-overhang
     crouching (10.6-14.5 cm ceilings), discovering full Coxa yaw fold & knee tuck.
  2. `--task wallclimb` -> `policy_wallclimb_test.json`
     Tall vertical wall / ledge mantling (45-110 mm), discovering nose-up torso
     pitching, front-leg high hooking, and low-torque pull-over + recovery.

Never overwrites production `policy_*.json` weights.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
from mujoco import rollout
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_hexapod_cad_rl import (
    CAD_ASSETS_DIR,
    DEFAULT_XML,
    DEFAULT_YAML,
    HEXAPOD_CAD_OBS_SPEC,
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
    compute_cad_mirror_loss,
    euler_to_quat,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    load_robot_spec,
    validate_policy_artifact,
)

ARTIFACTS_DIR = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact"
SCHEMA_PATH = WORKSPACE_ROOT / "spec" / "schemas" / "policy_artifact.schema.json"
TORQUE_LIMIT_NM = 2.94
ACTION_SCALE_SQUEEZE = 3.30
ACTION_SCALE_WALLCLIMB = 1.65


def build_parkour_rollout_model(xml_path: Path, task: str) -> Tuple[mujoco.MjModel, List[Dict[str, Any]]]:
    """Builds a multi-lane curriculum MjModel for either `squeeze` or `wallclimb`."""
    xml_text = xml_path.read_text(encoding="utf-8")
    lane_meta: List[Dict[str, Any]] = []

    if task == "squeeze":
        # 6 decoupled + combined lanes spaced 2.0m apart along Y
        # (name, y_c, width_m, ceil_h_m, is_open)
        specs = [
            ("open_flat", -6.0, 1.80, 1.000, True),
            ("slit_32cm", -4.0, 0.320, 1.000, False),
            ("slit_28cm", -2.0, 0.280, 1.000, False),
            ("slit_26cm", 0.0, 0.260, 1.000, False),
            ("roof_105mm", 2.0, 1.400, 0.105, False),
            ("comb_32w_138c", 4.0, 0.320, 0.138, False),
        ]
        geom_lines: List[str] = []
        wall_hx = 0.330
        wall_cx = 0.630  # tunnel spans x in [0.30, 0.96] (~1.7x full robot length)
        wall_hy = 0.03
        ceil_hx = 0.280  # ceiling spans x in [0.34, 0.90]
        ceil_cx = 0.620
        ceil_hz = 0.020
        for name, yc, width, ceil_h, is_open in specs:
            lane_meta.append(
                {
                    "name": name,
                    "y_center": yc,
                    "half_w": width * 0.5,
                    "ceil_h": ceil_h,
                    "x_start": 0.30,
                    "x_end": 0.96,
                    "ceil_x_start": 0.34,
                    "ceil_x_end": 0.90,
                    "is_open": is_open,
                }
            )
            if is_open:
                continue
            if width < 1.0:
                yw_off = width * 0.5 + wall_hy
                geom_lines.append(
                    f'    <geom name="wall_{name}_l" type="box" pos="{wall_cx:.3f} {yc + yw_off:.4f} 0.110" '
                    f'size="{wall_hx:.3f} {wall_hy:.3f} 0.110" contype="1" conaffinity="1" '
                    f'friction="0.02 0.001 0.0001" rgba="0.45 0.52 0.60 1"/>'
                )
                geom_lines.append(
                    f'    <geom name="wall_{name}_r" type="box" pos="{wall_cx:.3f} {yc - yw_off:.4f} 0.110" '
                    f'size="{wall_hx:.3f} {wall_hy:.3f} 0.110" contype="1" conaffinity="1" '
                    f'friction="0.02 0.001 0.0001" rgba="0.45 0.52 0.60 1"/>'
                )
            if ceil_h < 0.5:
                ceil_hy = min(width * 0.5 + wall_hy * 2.0, 0.45)
                ceil_cz = ceil_h + ceil_hz
                geom_lines.append(
                    f'    <geom name="ceil_{name}" type="box" pos="{ceil_cx:.3f} {yc:.3f} {ceil_cz:.4f}" '
                    f'size="{ceil_hx:.3f} {ceil_hy:.4f} {ceil_hz:.3f}" contype="1" conaffinity="1" '
                    f'friction="0.02 0.001 0.0001" rgba="0.80 0.55 0.15 0.8"/>'
                )
        xml_text = xml_text.replace("</worldbody>", "\n".join(geom_lines) + "\n  </worldbody>")

    elif task == "wallclimb":
        # 7 lanes spaced 2.2m apart along Y (index 0 = flat cruise, 1..6 = 45mm..110mm vertical walls)
        specs_wc = [
            ("wc_flat", -6.6, 0.000, 0.000, True),
            ("wc_45mm", -4.4, 0.045, 0.045, False),
            ("wc_65mm", -2.2, 0.065, 0.065, False),
            ("wc_82mm", 0.0, 0.082, 0.082, False),
            ("wc_96mm", 2.2, 0.096, 0.096, False),
            ("wc_110mm", 4.4, 0.110, 0.110, False),
            ("wc_2tier_105mm", 6.6, 0.055, 0.105, False),
        ]
        geom_lines = []
        for name, yc, h1, h2, is_flat in specs_wc:
            is_twotier = abs(h2 - h1) > 0.01
            lane_meta.append(
                {
                    "name": name,
                    "y_center": yc,
                    "h1": h1,
                    "h2": h2,
                    "is_flat": is_flat,
                    "is_twotier": is_twotier,
                    "edge_x": 0.30,
                    "edge2_x": 0.72 if is_twotier else 0.30,
                    "top_end_x": 2.40,
                }
            )
            if is_flat:
                continue
            if is_twotier:
                # Tier 1: x in [0.30, 0.72] -> cx=0.51, hx=0.21; Tier 2: x in [0.72, 2.60] -> cx=1.66, hx=0.94
                hz1 = h1 * 0.5
                hz2 = h2 * 0.5
                geom_lines.append(
                    f'    <geom name="ledge_{name}_t1" type="box" pos="0.510 {yc:.3f} {hz1:.4f}" '
                    f'size="0.210 0.650 {hz1:.4f}" contype="1" conaffinity="1" '
                    f'friction="1.45 0.02 0.004" rgba="0.45 0.48 0.54 1"/>'
                )
                geom_lines.append(
                    f'    <geom name="ledge_{name}_t2" type="box" pos="1.660 {yc:.3f} {hz2:.4f}" '
                    f'size="0.940 0.650 {hz2:.4f}" contype="1" conaffinity="1" '
                    f'friction="1.45 0.02 0.004" rgba="0.52 0.55 0.60 1"/>'
                )
            else:
                hz = h1 * 0.5
                geom_lines.append(
                    f'    <geom name="ledge_{name}" type="box" pos="1.450 {yc:.3f} {hz:.4f}" '
                    f'size="1.150 0.650 {hz:.4f}" contype="1" conaffinity="1" '
                    f'friction="1.45 0.02 0.004" rgba="0.48 0.50 0.56 1"/>'
                )
        xml_text = xml_text.replace("</worldbody>", "\n".join(geom_lines) + "\n  </worldbody>")
    else:
        raise ValueError(f"Unknown task: {task}")

    sensor_block = """
  <sensor>
    <framepos name="L1_pos" objtype="geom" objname="L1_foot"/>
    <framepos name="R1_pos" objtype="geom" objname="R1_foot"/>
    <framepos name="L2_pos" objtype="geom" objname="L2_foot"/>
    <framepos name="R2_pos" objtype="geom" objname="R2_foot"/>
    <framepos name="L3_pos" objtype="geom" objname="L3_foot"/>
    <framepos name="R3_pos" objtype="geom" objname="R3_foot"/>
    <framelinvel name="L1_vel" objtype="geom" objname="L1_foot"/>
    <framelinvel name="R1_vel" objtype="geom" objname="R1_foot"/>
    <framelinvel name="L2_vel" objtype="geom" objname="L2_foot"/>
    <framelinvel name="R2_vel" objtype="geom" objname="R2_foot"/>
    <framelinvel name="L3_vel" objtype="geom" objname="L3_foot"/>
    <framelinvel name="R3_vel" objtype="geom" objname="R3_foot"/>
    <framepos name="L1_knee_pos" objtype="body" objname="L1_knee_link"/>
    <framepos name="R1_knee_pos" objtype="body" objname="R1_knee_link"/>
    <framepos name="L2_knee_pos" objtype="body" objname="L2_knee_link"/>
    <framepos name="R2_knee_pos" objtype="body" objname="R2_knee_link"/>
    <framepos name="L3_knee_pos" objtype="body" objname="L3_knee_link"/>
    <framepos name="R3_knee_pos" objtype="body" objname="R3_knee_link"/>
  </sensor>
</mujoco>"""
    xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text), lane_meta


class BatchedParkourEnv:
    """Vectorized 20-thread MuJoCo rollout environment for Squeeze & Wallclimb specialists."""

    def __init__(
        self,
        task: str,
        num_envs: int = 512,
        num_threads: int = 20,
        seed: int = 707,
    ):
        self.task = task
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.robot_spec = load_robot_spec(DEFAULT_YAML)
        self.num_dof = 18
        self.action_scale = ACTION_SCALE_SQUEEZE if task == "squeeze" else ACTION_SCALE_WALLCLIMB

        self.model, self.lane_meta = build_parkour_rollout_model(DEFAULT_XML, task)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)
        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)

        # Extract floor terrain slabs and wall slabs from MjModel (exclude overhead ceilings from 2.5D grid)
        slabs_list = []
        wall_list = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if self.model.geom_contype[gid] <= 0 or gname == "floor" or gname.startswith("ceil_"):
                continue
            gx, gy, gz_pos = self.model.geom_pos[gid]
            hx, hy, hz = self.model.geom_size[gid]
            if gname.startswith("wall_"):
                wall_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz)])
            elif gname.startswith("ledge_"):
                slabs_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz)])
        self.floor_slabs = np.array(slabs_list, dtype=np.float64) if slabs_list else np.zeros((0, 5), dtype=np.float64)
        self.wall_slabs = np.array(wall_list, dtype=np.float64) if wall_list else np.zeros((0, 5), dtype=np.float64)

        grid_x, grid_y = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = grid_x.reshape(-1)
        self.grid_local_y = grid_y.reshape(-1)
        self.rng = np.random.default_rng(seed + (0 if task == "squeeze" else 99))

        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(num_envs, dtype=np.float64)
        self.step_counts = np.zeros(num_envs, dtype=np.int32)
        self.max_ep_steps = 360

        self.env_lane = np.zeros(num_envs, dtype=np.int32)
        self.curriculum_level = np.zeros(num_envs, dtype=np.int32)  # 0..4
        self.commands = np.zeros((num_envs, 7), dtype=np.float32)  # [vx, vy, wz, body_h, alphaL, alphaR, postureMode]
        self.prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.prev_prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((num_envs, 6), dtype=bool)
        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)

        self.prev_torso_x = np.zeros(num_envs, dtype=np.float64)
        self.max_x_reached = np.zeros(num_envs, dtype=np.float64)
        self.front_hooked_best = np.zeros(num_envs, dtype=np.float64)
        self.ep_success = np.zeros(num_envs, dtype=bool)

        self.vin_nom = np.full(num_envs, 12.0, dtype=np.float64)
        self.vin_drop_gain = np.full(num_envs, 0.012, dtype=np.float64)
        self.kp_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((num_envs, 18), dtype=np.float64)

        self.last_vx_b = 0.0
        self.last_peak_tau = 0.0
        self.last_mean_tau = 0.0
        self.last_pass_rate = 0.0
        self.last_mean_level = 0.0
        self._recent_outcomes: List[float] = []

        # 1:1 CAD leg kinematics constants for annealed 3D-IK parkour reference
        self.cad_coxa = 0.054
        self.cad_femur = 0.070
        self.cad_tibia = 0.092
        self.cad_foot_r = 0.0105
        self.cad_yaw_x = np.array([0.064, 0.064, 0.0, 0.0, -0.064, -0.064], dtype=np.float64)
        self.cad_yaw_y = np.array([0.0465, -0.0465, 0.049, -0.049, 0.0465, -0.0465], dtype=np.float64)
        self.cad_base_yaw = np.array([0.418879, -0.418879, 1.570796, -1.570796, 2.722714, -2.722714], dtype=np.float64)
        self.cad_cos_by = np.cos(self.cad_base_yaw)
        self.cad_sin_by = np.sin(self.cad_base_yaw)
        self._nom_x_open = self.cad_yaw_x + 0.1478 * self.cad_cos_by
        self._nom_y_open = self.cad_yaw_y + 0.1478 * self.cad_sin_by
        self._nom_x_quad = np.array([0.175, 0.175, 0.0, 0.0, -0.175, -0.175], dtype=np.float64)
        self._nom_y_quad = np.array([0.068, -0.068, 0.10, -0.10, 0.068, -0.068], dtype=np.float64)
        self._nom_x_low = np.array([0.215, 0.215, 0.000, 0.000, -0.215, -0.215], dtype=np.float64)
        self._nom_y_low = np.array([0.145, -0.145, 0.205, -0.205, 0.145, -0.145], dtype=np.float64)
        self._l2r2_tuck_q = np.array([-0.77, -1.70, -1.52, 0.77, -1.70, -1.52], dtype=np.float64)
        self.leg_phase_diag = np.array([0.0, 0.5, 0.5, 0.0, 0.5, 0.0], dtype=np.float64)

        self.reset_envs(np.arange(num_envs), randomize=True)

    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z_out = np.zeros_like(x, dtype=np.float64)
        for cx, cy, hx, hy, top_z in self.floor_slabs:
            inside = (np.abs(x - cx) <= hx + 0.02) & (np.abs(y - cy) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def get_grid_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z_out = self.get_terrain_z(x, y)
        for cx, cy, hx, hy, top_z in self.wall_slabs:
            inside = (np.abs(x - cx) <= hx + 0.02) & (np.abs(y - cy) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def _pick_lane_for_level(self, lvl: int) -> int:
        u = self.rng.random()
        if self.task == "squeeze":
            # Lanes: 0=open, 1=slit_32cm, 2=slit_28cm, 3=slit_26cm, 4=roof_105mm, 5=comb_32w_138c
            if lvl <= 0:
                return int(self.rng.choice([0, 1, 2, 3, 4], p=[0.10, 0.15, 0.30, 0.15, 0.30]))
            if u < 0.08:
                return 0
            if lvl == 1:
                return int(self.rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.30, 0.25, 0.25, 0.10]))
            return int(self.rng.choice([2, 3, 4, 5], p=[0.30, 0.30, 0.25, 0.15]))
        else:
            # Wallclimb lanes: 0=flat, 1=45mm, 2=65mm, 3=82mm, 4=96mm, 5=110mm, 6=2tier_105mm
            if u < 0.08:
                return 0
            if lvl <= 0:
                return int(self.rng.choice([1, 2, 3, 4], p=[0.15, 0.25, 0.35, 0.25]))
            if lvl == 1:
                return int(self.rng.choice([2, 3, 4, 5], p=[0.15, 0.35, 0.35, 0.15]))
            return int(self.rng.choice([3, 4, 5, 6], p=[0.25, 0.35, 0.20, 0.20]))

    def update_dynamic_commands(self, env_ids: np.ndarray | None = None) -> None:
        """Sets upper-brain-consistent [vx, vy, wz, body_h, alphaL, alphaR, postureMode] from current robot progress."""
        ids = np.arange(self.num_envs) if env_ids is None else env_ids
        if len(ids) == 0:
            return
        qpos_x = self.states[ids, 1]
        if self.task == "squeeze":
            for idx, ei in enumerate(ids):
                lane = self.lane_meta[self.env_lane[ei]]
                if lane["is_open"]:
                    continue
                x_now = float(qpos_x[idx])
                has_walls = lane["half_w"] < 0.5
                has_ceil = lane["ceil_h"] < 0.5
                in_or_approaching = has_walls and (x_now >= lane["x_start"] - 0.38) and (x_now <= lane["x_end"] + 0.24)
                under_ceil = has_ceil and (x_now >= lane["ceil_x_start"] - 0.28) and (x_now <= lane["ceil_x_end"] + 0.22)
                if in_or_approaching:
                    al = 1.0 if (lane["half_w"] * 2.0 <= 0.325) else float(np.clip((0.40 - lane["half_w"] * 2.0) / 0.12, 0.65, 1.0))
                    self.commands[ei, 4] = al
                    self.commands[ei, 5] = al
                else:
                    self.commands[ei, 4] = 0.0
                    self.commands[ei, 5] = 0.0
                if under_ceil:
                    bh = float(np.clip(-((0.155 - lane["ceil_h"]) / 0.045) * 0.040, -0.040, -0.025))
                    self.commands[ei, 3] = bh
                    self.commands[ei, 6] = 1.0
                else:
                    self.commands[ei, 3] = 0.0
                    self.commands[ei, 6] = 0.0
        else:
            for idx, ei in enumerate(ids):
                lane = self.lane_meta[self.env_lane[ei]]
                if lane["is_flat"]:
                    self.commands[ei, 3] = 0.0
                    self.commands[ei, 6] = 0.0
                else:
                    x_now = float(qpos_x[idx])
                    qw, qx, qy, qz = self.states[ei, 4:8]
                    yaw_now = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    # Active climb mode + Brain-1 heading-hold when approaching or mantling ledge
                    if x_now <= lane["top_end_x"] - 0.25:
                        self.commands[ei, 0] = 0.32
                        self.commands[ei, 2] = float(np.clip(-1.8 * yaw_now, -0.80, 0.80))
                        self.commands[ei, 3] = 0.06
                        self.commands[ei, 4] = 0.0
                        self.commands[ei, 5] = 0.0
                        self.commands[ei, 6] = 4.0

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True, fixed_lane: int | None = None) -> None:
        n = len(env_ids)
        if n == 0:
            return
        st = np.zeros((n, self.state_size), dtype=np.float64)
        for k, ei in enumerate(env_ids):
            li = fixed_lane if fixed_lane is not None else self._pick_lane_for_level(int(self.curriculum_level[ei]))
            self.env_lane[ei] = li
            lane = self.lane_meta[li]
            yc = lane["y_center"]
            if self.task == "squeeze":
                if lane["is_open"]:
                    sx = float(self.rng.uniform(-0.3, 0.3)) if randomize else 0.0
                    sy = yc + (float(self.rng.uniform(-0.25, 0.25)) if randomize else 0.0)
                    syaw = float(self.rng.uniform(-math.pi, math.pi)) if randomize else 0.0
                else:
                    # Half spawn outside entrance (-0.25..+0.05), half already mid-approach (+0.05..+0.25)
                    sx = float(self.rng.uniform(-0.22, 0.16)) if randomize else -0.10
                    sy = yc + (float(self.rng.uniform(-0.025, 0.025)) if randomize else 0.0)
                    syaw = float(self.rng.uniform(-0.22, 0.22)) if randomize else 0.0
                sz = 0.061
                self.commands[ei] = [
                    float(self.rng.uniform(0.20, 0.34)) if randomize else 0.28,
                    float(self.rng.uniform(-0.06, 0.06)) if randomize else 0.0,
                    float(self.rng.uniform(-0.20, 0.20)) if randomize else 0.0,
                    -0.015,
                    0.0,
                    0.0,
                    0.0,
                ]
                if lane["is_open"] and randomize:
                    p = self.rng.random()
                    if p < 0.25:
                        self.commands[ei, 2] = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.4, 1.1))
                        self.commands[ei, 0] = 0.0
                    elif p < 0.50:
                        self.commands[ei, 4] = float(self.rng.uniform(0.7, 1.0))
                        self.commands[ei, 5] = self.commands[ei, 4]
                        self.commands[ei, 3] = -0.032
                        self.commands[ei, 6] = 1.0
            else:
                if lane["is_flat"]:
                    sx = float(self.rng.uniform(-0.3, 0.3)) if randomize else 0.0
                    sy = yc + (float(self.rng.uniform(-0.25, 0.25)) if randomize else 0.0)
                    syaw = float(self.rng.uniform(-math.pi, math.pi)) if randomize else 0.0
                    sz = 0.061
                    self.commands[ei] = [
                        float(self.rng.uniform(0.20, 0.36)) if randomize else 0.30,
                        float(self.rng.uniform(-0.08, 0.08)) if randomize else 0.0,
                        float(self.rng.uniform(-0.6, 0.6)) if randomize else 0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                else:
                    # 82% approach from floor in front of ledge (-0.14..+0.12), 18% already climbing near step
                    u_sp = self.rng.random() if randomize else 0.0
                    sx = float(self.rng.uniform(-0.14, 0.14)) if randomize else -0.05
                    sy = yc + (float(self.rng.uniform(-0.12, 0.12)) if randomize else 0.0)
                    syaw = float(self.rng.uniform(-0.28, 0.28)) if randomize else 0.0
                    if randomize:
                        # Domain randomization: icy/wet (0.25) to dry (1.05) floor friction
                        self.model.geom_friction[0, 0] = float(self.rng.uniform(0.25, 1.05))
                    if u_sp > 0.85 and randomize:
                        sx = float(self.rng.uniform(0.50, 0.85))
                        sz = lane["h2"] + 0.061
                    else:
                        sz = 0.061
                    self.commands[ei] = [
                        float(self.rng.uniform(0.24, 0.36)) if randomize else 0.30,
                        float(self.rng.uniform(-0.04, 0.04)) if randomize else 0.0,
                        float(self.rng.uniform(-0.12, 0.12)) if randomize else 0.0,
                        0.06,
                        0.0,
                        0.0,
                        4.0,
                    ]

            st[k, 1] = sx
            st[k, 2] = sy
            st[k, 3] = sz
            st[k, 4:8] = euler_to_quat(np.array(0.0), np.array(0.0), np.array(syaw))
            noise_q = self.rng.uniform(-0.03, 0.03, size=18) if randomize else 0.0
            st[k, 8:26] = self.default_pose + noise_q

        self.states[env_ids] = st
        self.sim_time[env_ids] = self.rng.uniform(0.0, 0.54, size=n) if randomize else 0.0
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True
        self.prev_torso_x[env_ids] = st[:, 1]
        self.max_x_reached[env_ids] = st[:, 1]
        self.front_hooked_best[env_ids] = 0.0
        self.ep_success[env_ids] = False

        if randomize:
            self.vin_nom[env_ids] = self.rng.uniform(10.8, 12.6, size=n)
            self.vin_drop_gain[env_ids] = self.rng.uniform(0.009, 0.016, size=n)
            self.kp_scale[env_ids] = self.rng.uniform(0.90, 1.10, size=(n, 18))
            self.kd_scale[env_ids] = self.rng.uniform(0.90, 1.10, size=(n, 18))
            self.encoder_bias[env_ids] = self.rng.uniform(-0.012, 0.012, size=(n, 18))
        else:
            self.vin_nom[env_ids] = 12.0
            self.vin_drop_gain[env_ids] = 0.012
            self.kp_scale[env_ids] = 1.0
            self.kd_scale[env_ids] = 1.0
            self.encoder_bias[env_ids] = 0.0

        self.update_dynamic_commands(env_ids)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)

        vx_b = (qvel[:, 0] * cy + qvel[:, 1] * sy).astype(np.float32)
        vy_b = (-qvel[:, 0] * sy + qvel[:, 1] * cy).astype(np.float32)
        vz_b = qvel[:, 2].astype(np.float32)
        base_lin_vel = np.stack([vx_b, vy_b, vz_b], axis=-1)

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        base_ang_vel = qvel[:, 3:6].astype(np.float32)
        joint_pos_rel = (qpos[:, 7:25] + self.encoder_bias - self.default_pose[None, :]).astype(np.float32)
        joint_vel = qvel[:, 6:24].astype(np.float32)

        gx_w = qpos[:, 0:1] + cy[:, None] * self.grid_local_x[None, :] - sy[:, None] * self.grid_local_y[None, :]
        gy_w = qpos[:, 1:2] + sy[:, None] * self.grid_local_x[None, :] + cy[:, None] * self.grid_local_y[None, :]
        grid_z = self.get_grid_terrain_z(gx_w, gy_w)
        delta_elev = np.clip((grid_z - qpos[:, 2:3]) + 0.060, -0.035, 0.35).astype(np.float32)

        if add_noise:
            base_ang_vel += self.rng.normal(0.0, 0.035, size=(N, 3)).astype(np.float32)
            proj_grav += self.rng.normal(0.0, 0.010, size=(N, 3)).astype(np.float32)
            joint_pos_rel += self.rng.normal(0.0, 0.006, size=(N, 18)).astype(np.float32)
            joint_vel += self.rng.normal(0.0, 0.05, size=(N, 18)).astype(np.float32)
            delta_elev += self.rng.normal(0.0, 0.006, size=(N, 63)).astype(np.float32)

        cmd_mag = np.maximum(
            np.maximum(np.abs(self.commands[:, 0]), np.abs(self.commands[:, 1])),
            np.abs(self.commands[:, 2]),
        )
        phase_angle = 2.0 * math.pi * 1.85 * self.sim_time
        sin_p = np.where(cmd_mag < 0.03, 0.0, np.sin(phase_angle)).astype(np.float32)
        cos_p = np.where(cmd_mag < 0.03, 1.0, np.cos(phase_angle)).astype(np.float32)
        gait_phase = np.stack([sin_p, cos_p], axis=-1)

        actor_obs = np.zeros((N, 132), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase
        actor_obs[:, 69:132] = np.clip(delta_elev * 2.0, -2.0, 2.0)

        # Privileged critic context (147D + 6D lane geometry context = 153D)
        lane_hw = np.array([self.lane_meta[li].get("half_w", 1.0) for li in self.env_lane], dtype=np.float32)[:, None]
        lane_ch = np.array([self.lane_meta[li].get("ceil_h", self.lane_meta[li].get("h2", 0.0)) for li in self.env_lane], dtype=np.float32)[:, None]
        lane_yc = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane], dtype=np.float32)[:, None]
        rel_y_lane = (qpos[:, 1:2] - lane_yc).astype(np.float32)
        rel_x_start = qpos[:, 0:1].astype(np.float32)
        critic_priv = np.concatenate(
            [
                base_lin_vel,
                self.prev_contacts.astype(np.float32),
                self.foot_air_times,
                lane_hw,
                lane_ch,
                rel_y_lane,
                rel_x_start,
                qpos[:, 2:3].astype(np.float32),
                np.clip(self.last_ctrl[:, :1], -3.0, 3.0).astype(np.float32),
            ],
            axis=-1,
        )
        critic_obs = np.concatenate([actor_obs, critic_priv], axis=-1)
        return actor_obs, critic_obs

    @staticmethod
    def solve_ik_wide(
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
        coxa: float = 0.054,
        femur: float = 0.070,
        tibia: float = 0.092,
        hip_max: float = 0.35,
        knee_min: float = 0.40,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        yaw = np.clip(np.arctan2(py, np.maximum(0.012, px)), -0.77, 0.77)
        r_horiz = np.maximum(0.010, np.hypot(px, py) - coxa)
        dist = np.clip(np.hypot(r_horiz, pz), abs(tibia - femur) + 0.005, femur + tibia - 0.003)
        alpha = np.arctan2(pz, r_horiz)
        cos_phi = np.clip((femur * femur + dist * dist - tibia * tibia) / (2.0 * femur * dist), -1.0, 1.0)
        hip = np.clip(-(alpha + np.arccos(cos_phi)), -1.72, hip_max)
        cos_psi = np.clip((femur * femur + tibia * tibia - dist * dist) / (2.0 * femur * tibia), -1.0, 1.0)
        knee = np.clip(math.pi - np.arccos(cos_psi), knee_min, 2.42)
        return yaw, hip, knee

    def compute_parkour_reference_action(self) -> np.ndarray:
        """Exact 1.85 Hz phase-locked analytic 3D-IK reference for BC Pre-Fit + early annealed guidance."""
        N = self.num_envs
        qpos = self.states[:, 1:26]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        cy_b, sy_b = np.cos(yaw), np.sin(yaw)

        a_cmd = np.clip(0.5 * (self.commands[:, 4] + self.commands[:, 5]), 0.0, 1.0)
        quad_mask = (self.task == "squeeze") & (a_cmd > 0.50)
        ph_off = np.where(quad_mask[:, None], self.leg_phase_diag[None, :], self.leg_phase_offsets[None, :])
        ph = (self.sim_time[:, None] * 1.85 + ph_off) % 1.0
        in_sw = ph >= 0.5
        u_st, u_sw = ph / 0.5, (ph - 0.5) / 0.5
        sin_sw = np.sin(u_sw * math.pi)
        stride = np.where(in_sw, np.cos(u_sw * math.pi), -1.0 + 2.0 * u_st)
        cmd_active = np.maximum(np.maximum(np.abs(self.commands[:, 0]), np.abs(self.commands[:, 1])), np.abs(self.commands[:, 2])) > 0.03
        stride = np.where(cmd_active[:, None], stride, 0.0)

        vx = np.clip(self.commands[:, 0], -0.35, 0.36)
        vy = np.clip(self.commands[:, 1], -0.20, 0.20)
        wz = np.clip(self.commands[:, 2], -1.0, 1.0)

        if self.task == "squeeze":
            yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
            is_open_arr = np.array([self.lane_meta[li]["is_open"] for li in self.env_lane])
            vy = np.where(~is_open_arr, np.clip(vy - 1.2 * (qpos[:, 1] - yc_arr), -0.14, 0.14), vy)
            wz = np.where(~is_open_arr, np.clip(wz - 1.6 * yaw, -0.55, 0.55), wz)
            a = a_cmd[:, None]
            c = np.clip(-self.commands[:, 3] / 0.04, 0.0, 1.0)[:, None]
            vx_eff = np.where(quad_mask, np.clip(vx * 1.35, -0.35, 0.42), np.where(c[:, 0] > 0.5, np.clip(vx * 1.25, -0.35, 0.38), vx))
            fx_nom = (
                (1.0 - a) * (1.0 - c) * self._nom_x_open[None, :]
                + a * (1.0 - c) * self._nom_x_quad[None, :]
                + (1.0 - a) * c * self._nom_x_low[None, :]
                + a * c * self._nom_x_quad[None, :]
            )
            fy_nom = (
                (1.0 - a) * (1.0 - c) * self._nom_y_open[None, :]
                + a * (1.0 - c) * self._nom_y_quad[None, :]
                + (1.0 - a) * c * self._nom_y_low[None, :]
                + a * c * self._nom_y_quad[None, :]
            )
            stand_z = (1.0 - a) * (1.0 - c) * 0.059 + a * (1.0 - c) * 0.056 + (1.0 - a) * c * 0.034 + a * c * 0.034
            lift_h = 0.030 - 0.013 * c
            lift = np.where(in_sw & cmd_active[:, None], lift_h * sin_sw, -0.003 * np.sin(u_st * math.pi))
            half_dur = np.where(quad_mask[:, None] | (c > 0.5), 0.46 / 1.85, 0.42 / 1.85)
            vfx = vx_eff[:, None] - wz[:, None] * fy_nom
            vfy = vy[:, None] + wz[:, None] * fx_nom
            fx = fx_nom - stride * vfx * half_dur
            fy = fy_nom - stride * vfy * half_dur
            fz = -stand_z + lift + self.cad_foot_r

            dx = fx - self.cad_yaw_x[None, :]
            dy = fy - self.cad_yaw_y[None, :]
            px = dx * self.cad_cos_by[None, :] + dy * self.cad_sin_by[None, :]
            py = -dx * self.cad_sin_by[None, :] + dy * self.cad_cos_by[None, :]
            y_ik, h_ik, k_ik = self.solve_ik_wide(px, py, fz, self.cad_coxa, self.cad_femur, self.cad_tibia)

            # Smooth Quadruped-Morph L2/R2 beetle-wing fold over the carapace (20.35cm total width!)
            tuck_w = np.clip((a_cmd - 0.35) / 0.45, 0.0, 1.0)
            y_ik[:, 2] = (1.0 - tuck_w) * y_ik[:, 2] + tuck_w * (-0.77)
            y_ik[:, 3] = (1.0 - tuck_w) * y_ik[:, 3] + tuck_w * (+0.77)
            h_ik[:, 2] = (1.0 - tuck_w) * h_ik[:, 2] + tuck_w * (-1.70)
            h_ik[:, 3] = (1.0 - tuck_w) * h_ik[:, 3] + tuck_w * (-1.70)
            k_ik[:, 2] = (1.0 - tuck_w) * k_ik[:, 2] + tuck_w * (-1.52)
            k_ik[:, 3] = (1.0 - tuck_w) * k_ik[:, 3] + tuck_w * (-1.52)
        else:
            is_flat_arr = np.array([self.lane_meta[li]["is_flat"] for li in self.env_lane])
            vx = np.where(~is_flat_arr, np.clip(vx * 1.15, -0.35, 0.40), vx)
            wz = np.where(~is_flat_arr, np.clip(wz - 1.2 * yaw, -0.85, 0.85), wz)
            fx_nom = self._nom_x_open[None, :]
            fy_nom = self._nom_y_open[None, :]
            half_dur = 0.44 / 1.85
            vfx = vx[:, None] - wz[:, None] * fy_nom
            vfy = vy[:, None] + wz[:, None] * fx_nom
            wx_cur = qpos[:, 0:1] + cy_b[:, None] * (fx_nom - stride * vfx * half_dur) - sy_b[:, None] * fy_nom
            wy_cur = qpos[:, 1:2] + sy_b[:, None] * (fx_nom - stride * vfx * half_dur) + cy_b[:, None] * fy_nom
            wx_nom = qpos[:, 0:1] + cy_b[:, None] * fx_nom - sy_b[:, None] * fy_nom
            wy_nom = qpos[:, 1:2] + sy_b[:, None] * fx_nom + cy_b[:, None] * fy_nom

            gz_cur = self.get_terrain_z(wx_cur, wy_cur)
            gz_nom = self.get_terrain_z(wx_nom, wy_nom)
            gz_land = np.maximum(
                self.get_terrain_z(wx_nom + 0.055 * cy_b[:, None], wy_nom + 0.055 * sy_b[:, None]),
                self.get_terrain_z(wx_nom + 0.115 * cy_b[:, None], wy_nom + 0.115 * sy_b[:, None]),
            )
            gz_nose = np.maximum(
                self.get_terrain_z(qpos[:, 0:1] + 0.14 * cy_b[:, None], qpos[:, 1:2] + 0.14 * sy_b[:, None]),
                self.get_terrain_z(qpos[:, 0:1] + 0.26 * cy_b[:, None], qpos[:, 1:2] + 0.26 * sy_b[:, None]),
            )[:, 0]
            rear_z = np.min(gz_nom[:, 4:6], axis=-1)
            mid_z = np.min(gz_nom[:, 2:4], axis=-1)
            front_on_z = np.max(gz_nom[:, 0:2], axis=-1)

            leg_idx = np.arange(6)[None, :]
            is_front = leg_idx < 2
            is_mid = (leg_idx >= 2) & (leg_idx < 4)
            is_rear = leg_idx >= 4

            wall_h = gz_nose - rear_z
            climbing_wall = (wall_h > 0.035) & (front_on_z < gz_nose - 0.015)
            pulling_over = (front_on_z >= gz_nose - 0.015) & (rear_z < gz_nose - 0.025) & (gz_nose > 0.035)

            mount_z_w = qpos[:, 2:3] - self.cad_yaw_x[None, :] * np.sin(pitch)[:, None]
            stepping_up = gz_land > (gz_cur + 0.015)
            base_stand = np.where(climbing_wall | pulling_over, 0.086, 0.062)
            des_pitch = np.where(climbing_wall, -0.46, np.where(pulling_over, -0.16, 0.0))
            des_torso_z = np.maximum(rear_z, mid_z * 0.5 + front_on_z * 0.5) + base_stand
            des_mount_z = des_torso_z[:, None] - self.cad_yaw_x[None, :] * np.sin(des_pitch)[:, None]

            swing_tgt_w = np.where(
                stepping_up,
                np.where(
                    u_sw < 0.52,
                    gz_cur + (gz_land - gz_cur) * (u_sw / 0.52) + self.cad_foot_r + 0.055 * np.sin((u_sw / 0.52) * math.pi * 0.5),
                    gz_land + self.cad_foot_r + 0.055 * np.cos(((u_sw - 0.52) / 0.48) * math.pi * 0.5),
                ),
                gz_cur + self.cad_foot_r + 0.036 * sin_sw,
            )
            stance_tgt_w = np.where(
                (gz_nom > gz_cur + 0.015) & (stride > 0.0),
                gz_nom + self.cad_foot_r - 0.006,
                gz_cur + self.cad_foot_r - 0.006 * np.sin(u_st * math.pi),
            )

            fz_sw = swing_tgt_w - mount_z_w
            fz_st = stance_tgt_w - des_mount_z
            fz_st = np.where(climbing_wall[:, None] & is_mid & (~stepping_up), np.minimum(fz_st, -0.110), fz_st)
            fz_st = np.where(climbing_wall[:, None] & is_rear & (~stepping_up), np.clip(fz_st, -0.066, -0.040), fz_st)
            fz_st = np.where(pulling_over[:, None] & (is_front | is_mid) & (gz_cur >= gz_nose[:, None] - 0.015), np.minimum(fz_st, -0.075), fz_st)
            fz_st = np.where(pulling_over[:, None] & is_rear & (~stepping_up), np.minimum(fz_st, -0.110), fz_st)
            fz = np.clip(np.where(in_sw, fz_sw, fz_st), -0.138, 0.125)

            stride_boost = np.where(pulling_over[:, None] & (is_front | is_mid) & (gz_cur >= gz_nose[:, None] - 0.015), 1.35, 1.0)
            fx_sw_extra = np.where(
                in_sw & stepping_up,
                np.where(
                    u_sw < 0.40,
                    -0.025 * np.sin((u_sw / 0.40) * math.pi),
                    0.050 * np.sin(((u_sw - 0.40) / 0.60) * math.pi),
                ),
                0.0,
            )
            fx = fx_nom - stride * stride_boost * vfx * half_dur + fx_sw_extra
            fy = fy_nom - stride * vfy * half_dur

            dx = fx - self.cad_yaw_x[None, :]
            dy = fy - self.cad_yaw_y[None, :]
            px = dx * self.cad_cos_by[None, :] + dy * self.cad_sin_by[None, :]
            py = -dx * self.cad_sin_by[None, :] + dy * self.cad_cos_by[None, :]
            y_ik, h_ik, k_ik = self.solve_ik_wide(
                px, py, fz, self.cad_coxa, self.cad_femur, self.cad_tibia, hip_max=0.85, knee_min=0.15
            )

        q_t = np.empty((N, 18), dtype=np.float64)
        q_t[:, 0::3] = y_ik
        q_t[:, 1::3] = h_ik
        q_t[:, 2::3] = k_ik
        return np.clip((q_t - self.default_pose[None, :]) / self.action_scale, -1.0, 1.0).astype(np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(actions, -1.0, 1.0).astype(np.float64)
        pd_targets = self.default_pose[None, :] + act * self.action_scale

        kt, R, ke = 1.65, 1.05, 0.72
        nom_stall = 12.0 * kt / R
        gear_scale = (self.effs / nom_stall)[None, :]
        ctrl_buf = np.zeros((N, 1, 18), dtype=np.float64)
        sens_last = None
        step_peak_tau = 0.0
        step_mean_tau_acc = 0.0

        for _ in range(4):
            total_load = np.sum(np.abs(self.last_ctrl), axis=-1)
            v_eff = np.maximum(9.6, self.vin_nom - self.vin_drop_gain * total_load)[:, None]
            q = self.states[:, 8:26]
            qvel_j = self.states[:, 32:50]

            kp_fw = self.kps[None, :] * self.kp_scale
            kd_fw = self.kds[None, :] * self.kd_scale * 0.45
            duty = np.clip((kp_fw * (pd_targets - q) - kd_fw * qvel_j) / self.effs[None, :], -1.0, 1.0)
            v_motor = duty * v_eff
            tau_elec = gear_scale * (kt / R) * (v_motor - ke * qvel_j)
            stall_lim = gear_scale * (v_eff * kt / R)
            tau_out = np.clip(tau_elec, -stall_lim, stall_lim)
            # REAL STS3215 BAM HARD TORQUE CAP (+-2.94 Nm matching physics.ts:539-541)
            tau_out = np.clip(tau_out, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
            self.last_ctrl = tau_out
            ctrl_buf[:, 0, :] = tau_out
            step_peak_tau = max(step_peak_tau, float(np.max(np.abs(tau_out))))
            step_mean_tau_acc += float(np.mean(np.abs(tau_out)))

            st_out, sens_out = rollout.rollout(self.model, self.thread_datas, self.states, ctrl_buf)
            self.states = st_out[:, 0, :]
            sens_last = sens_out[:, 0, :]

        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau_acc / 4.0
        self.step_counts += 1
        self.sim_time += 0.02
        self.update_dynamic_commands()

        foot_x = sens_last[:, 0:18:3]
        foot_y = sens_last[:, 1:18:3]
        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
        knee_y = sens_last[:, 37:54:3]
        knee_z = sens_last[:, 38:54:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2

        ground_z = self.get_terrain_z(foot_x, foot_y)
        contacts = foot_z < (ground_z + 0.017)

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = qvel[:, 0] * cy + qvel[:, 1] * sy
        vy_b = -qvel[:, 0] * sy + qvel[:, 1] * cy
        wz_b = qvel[:, 5]
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        torso_x = qpos[:, 0]
        torso_y = qpos[:, 1]
        torso_z = qpos[:, 2]

        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        cmd_bh = self.commands[:, 3]
        cmd_al = self.commands[:, 4]
        cmd_ar = self.commands[:, 5]
        cmd_active = np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03

        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(cmd_norm > 0.03, (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_norm, 1e-4), 0.0)
        r_lin = np.where(
            cmd_norm > 0.03,
            3.8 * np.exp(-err_lin / 0.05) + 2.4 * np.exp(-err_lin / 0.018) + 6.5 * np.clip(v_proj, -0.20, 0.40),
            1.6 * np.exp(-err_lin / 0.02),
        )
        err_yaw = (wz_b - cmd_wz) ** 2
        r_yaw = 2.6 * np.exp(-err_yaw / 0.04) - 0.8 * np.minimum(err_yaw, 0.5)

        quad_mask = (self.task == "squeeze") & (0.5 * (cmd_al + cmd_ar) > 0.50)
        leg_walk_mask = np.where(
            quad_mask[:, None],
            np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float64),
            np.ones((1, 6), dtype=np.float64),
        )

        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.25)
        r_air = np.sum(
            np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.05), (clamped_air - 0.05) * 1.8 * leg_walk_mask, 0.0),
            axis=-1,
        )
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        rad_scale = self.action_scale / 1.15
        rad_scale_sq = rad_scale * rad_scale
        p_slip = -0.18 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_rate = -0.04 * rad_scale_sq * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.015 * rad_scale_sq * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        # Low-load servo budget & mechanical power penalty (smooth without freezing locomotion)
        p_tau_budget = -0.15 * np.mean(np.maximum(0.0, np.abs(self.last_ctrl) - 2.25) ** 2, axis=-1)
        p_tau_l2 = -0.008 * np.mean(self.last_ctrl ** 2, axis=-1)
        p_power = -0.008 * np.mean(np.abs(self.last_ctrl * qvel[:, 6:24]), axis=-1)

        dx_prog = torso_x - self.prev_torso_x
        self.prev_torso_x = torso_x.copy()
        self.max_x_reached = np.maximum(self.max_x_reached, torso_x)

        if self.task == "squeeze":
            yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
            hw_arr = np.array([self.lane_meta[li]["half_w"] for li in self.env_lane])
            ch_arr = np.array([self.lane_meta[li]["ceil_h"] for li in self.env_lane])
            xs_arr = np.array([self.lane_meta[li]["x_start"] for li in self.env_lane])
            xe_arr = np.array([self.lane_meta[li]["x_end"] for li in self.env_lane])
            cxs_arr = np.array([self.lane_meta[li]["ceil_x_start"] for li in self.env_lane])
            cxe_arr = np.array([self.lane_meta[li]["ceil_x_end"] for li in self.env_lane])
            is_open_arr = np.array([self.lane_meta[li]["is_open"] for li in self.env_lane])

            # Active tunnel progress & centerline tracking
            in_tun = (~is_open_arr) & (torso_x >= xs_arr - 0.25) & (torso_x <= xe_arr + 0.22)
            under_roof = (~is_open_arr) & (torso_x >= cxs_arr - 0.20) & (torso_x <= cxe_arr + 0.20)
            r_prog = np.where(~is_open_arr, 28.0 * np.clip(dx_prog, -0.02, 0.03), 0.0)
            y_err = torso_y - yc_arr
            r_center = np.where(~is_open_arr, 1.4 * np.exp(-(y_err ** 2) / 0.0020) - 2.0 * np.abs(y_err), 0.0)

            # Mode-1/2/3 bilinear foot target matching (commands alphaL/R vs body_h)
            dfx = foot_x - torso_x[:, None]
            dfy = foot_y - torso_y[:, None]
            foot_x_body = dfx * cy[:, None] + dfy * sy[:, None]
            foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])

            a = np.clip(0.5 * (cmd_al + cmd_ar), 0.0, 1.0)[:, None]
            c = np.clip(-cmd_bh / 0.04, 0.0, 1.0)[:, None]
            move_gate = np.where(cmd_norm > 0.03, 0.35 + 0.65 * np.clip(v_proj / np.maximum(cmd_norm, 0.12), 0.0, 1.0), 1.0)
            tgt_fx = (
                (1.0 - a) * (1.0 - c) * self._nom_x_open[None, :]
                + a * (1.0 - c) * self._nom_x_quad[None, :]
                + (1.0 - a) * c * self._nom_x_low[None, :]
                + a * c * self._nom_x_quad[None, :]
            )
            tgt_fy_abs = np.abs(
                (1.0 - a) * (1.0 - c) * self._nom_y_open[None, :]
                + a * (1.0 - c) * self._nom_y_quad[None, :]
                + (1.0 - a) * c * self._nom_y_low[None, :]
                + a * c * self._nom_y_quad[None, :]
            )
            foot_err_sq = (foot_y_body - tgt_fy_abs) ** 2 + 0.5 * (foot_x_body - tgt_fx) ** 2
            active_foot_w = np.where(quad_mask[:, None], np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]]), np.ones((1, 6)))
            mean_foot_err = np.sum(foot_err_sq * active_foot_w, axis=-1) / np.sum(active_foot_w, axis=-1)
            r_foot_tuck = move_gate * 1.6 * np.exp(-mean_foot_err / 0.0014)

            # Quadruped-Morph L2/R2 beetle-wing carapace tuck reward (narrow width = 20.35cm)
            q_l2r2 = qpos[:, 13:19]
            err_l2r2 = np.mean((q_l2r2 - self._l2r2_tuck_q[None, :]) ** 2, axis=-1)
            r_mid_tuck = np.where(a[:, 0] > 0.40, move_gate * a[:, 0] * 2.4 * np.exp(-err_l2r2 / 0.35), 0.0)

            # Wall scrape penalty only when tunnel has side walls (hw_arr < 0.5)
            has_walls = (~is_open_arr) & (hw_arr < 0.5)
            max_lat_extent = np.maximum(
                np.max(np.abs(knee_y - yc_arr[:, None]) + 0.014, axis=-1),
                np.max(np.abs(foot_y - yc_arr[:, None]) + 0.011, axis=-1),
            )
            wall_excess = np.maximum(0.0, max_lat_extent - (hw_arr - 0.006))
            p_wall_hit = np.where(in_tun & has_walls, -12.0 * wall_excess, 0.0)

            # Mode-consistent crouch height + roof clearance penalty only when ceiling exists (ch_arr < 0.5)
            has_ceil = (~is_open_arr) & (ch_arr < 0.5)
            target_h = (1.0 - a[:, 0]) * (1.0 - c[:, 0]) * 0.059 + a[:, 0] * (1.0 - c[:, 0]) * 0.056 + (1.0 - a[:, 0]) * c[:, 0] * 0.034 + a[:, 0] * c[:, 0] * 0.034
            r_height = move_gate * 1.3 * np.exp(-((torso_z - target_h) ** 2) / 0.00030)
            max_top_z = np.maximum(torso_z + 0.037, np.max(knee_z + 0.014, axis=-1))
            ceil_excess = np.maximum(0.0, max_top_z - (ch_arr - 0.004))
            p_ceil_hit = np.where(under_roof & has_ceil, -14.0 * ceil_excess, 0.0)

            r_upright = 1.5 * np.exp(-(gx ** 2 + gy ** 2) / 0.035)
            swing_pts = np.where(~contacts & (foot_z > 0.014) & (foot_z < 0.048), active_foot_w, 0.0)
            r_swing = 0.8 * (np.sum(swing_pts, axis=-1) / np.sum(active_foot_w, axis=-1)) * cmd_active

            # Completion bonus when robot rear legs clear the tunnel exit (x >= 1.14m)
            tunnel_done = (~is_open_arr) & (torso_x >= 1.14) & (~self.ep_success)
            self.ep_success = self.ep_success | tunnel_done
            r_done_bonus = np.where(tunnel_done, 18.0, 0.0)

            rewards = (
                r_lin + r_yaw + r_air + r_prog + r_center + r_foot_tuck + r_mid_tuck
                + r_height + r_upright + r_swing + r_done_bonus
                + p_wall_hit + p_ceil_hit + p_slip + p_rate + p_jerk + p_tau_budget + p_tau_l2 + p_power
            ).astype(np.float32)

            fell = (torso_z < 0.022) | (gz > -0.45) | (~np.isfinite(torso_z)) | ((~is_open_arr) & (np.abs(y_err) > 0.40))
            timeout = (self.step_counts >= self.max_ep_steps) | ((~is_open_arr) & (torso_x >= 1.28))
            dones = fell | timeout
            rewards = np.where(fell, rewards - 8.0, rewards)

            self.last_vx_b = float(np.mean(vx_b))

        else:
            # --- WALLCLIMB REWARD ---
            yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
            h1_arr = np.array([self.lane_meta[li]["h1"] for li in self.env_lane])
            h2_arr = np.array([self.lane_meta[li]["h2"] for li in self.env_lane])
            is_flat_arr = np.array([self.lane_meta[li]["is_flat"] for li in self.env_lane])
            is_t2_arr = np.array([self.lane_meta[li]["is_twotier"] for li in self.env_lane])
            edge2_arr = np.array([self.lane_meta[li]["edge2_x"] for li in self.env_lane])

            local_h = self.get_terrain_z(torso_x, torso_y)
            target_edge_x = np.where(is_t2_arr & (torso_x >= 0.45), edge2_arr, 0.30)
            target_wall_h = np.where(is_t2_arr & (torso_x >= 0.45), h2_arr, h1_arr)
            climbing = (~is_flat_arr) & (torso_x >= 0.02) & (torso_x <= target_edge_x + 0.30)

            r_prog = np.where(~is_flat_arr, 38.0 * np.clip(dx_prog, -0.02, 0.045), 0.0)
            y_err = torso_y - yc_arr
            r_align = np.where(~is_flat_arr, 1.2 * np.exp(-(y_err ** 2) / 0.02) + 1.0 * np.cos(yaw), 0.0)
            on_top = (~is_flat_arr) & (torso_x >= 0.62) & (torso_z >= h2_arr + 0.030) & (gz < -0.68)
            move_gate_w = np.clip(vx_b / 0.10, 0.10, 1.0)

            # Front feet (0=L1, 1=R1) reaching up & hooking onto wall top (movement-gated so robot cannot park-farm)
            front_fz = foot_z[:, 0:2]
            front_fx = foot_x[:, 0:2]
            front_reached = (front_fx >= target_edge_x[:, None] - 0.01) & (front_fz >= target_wall_h[:, None] - 0.006)
            approaching_wall = (~is_flat_arr) & (~on_top) & (torso_x >= target_edge_x - 0.30) & (torso_x <= target_edge_x + 0.14)
            front_lift_err = np.mean((front_fz - (target_wall_h[:, None] + 0.010)) ** 2, axis=-1)
            r_front_reach = np.where(approaching_wall, move_gate_w * 2.4 * np.exp(-front_lift_err / 0.0025), 0.0)
            r_front_hook = np.where((~is_flat_arr) & (~on_top), move_gate_w * 1.30 * np.sum(front_reached, axis=-1), 0.0)

            # Middle (2,3) & Rear (4,5) follow-through onto wall top
            mid_on = (foot_x[:, 2:4] >= target_edge_x[:, None] - 0.01) & (foot_z[:, 2:4] >= target_wall_h[:, None] - 0.008)
            rear_on = (foot_x[:, 4:6] >= target_edge_x[:, None] - 0.01) & (foot_z[:, 4:6] >= target_wall_h[:, None] - 0.008)
            r_follow = np.where(
                (~is_flat_arr) & (~on_top),
                move_gate_w * (1.4 * np.sum(mid_on, axis=-1) + 1.8 * np.sum(rear_on, axis=-1)),
                0.0,
            )

            # Smooth desired torso elevation ramping onto the wall
            u_ramp = np.clip((torso_x - (target_edge_x - 0.16)) / 0.38, 0.0, 1.0)
            desired_z = np.where(is_flat_arr, 0.060, (1.0 - u_ramp) * 0.072 + u_ramp * (target_wall_h + 0.060))
            r_height = 2.6 * np.exp(-((torso_z - desired_z) ** 2) / 0.0012)

            # Pitch freedom during active vertical climb (gx allowed negative = nose-up up to ~50 deg), keep roll level (gy^2)
            # High on-top cruise reward prevents hook-and-park farming at the edge
            r_on_top = np.where(on_top, 5.5 + 2.5 * np.clip(vx_b / 0.25, 0.0, 1.2), 0.0)
            r_orient = np.where(
                climbing & (~on_top),
                2.0 * np.exp(-(gy ** 2) / 0.04) + 0.8 * np.clip(-gx, 0.0, 0.70),  # rewards nose-up + flat roll
                2.4 * np.exp(-(gx ** 2 + gy ** 2) / 0.04),
            )

            # Mantle completion bonus once cleanly on top plateau with rear legs up
            mantle_done = (~is_flat_arr) & (torso_x >= 0.68) & (torso_z >= h2_arr + 0.035) & (gz < -0.72) & (~self.ep_success)
            self.ep_success = self.ep_success | mantle_done
            r_done_bonus = np.where(mantle_done, 35.0, 0.0)

            rewards = (
                r_lin + r_yaw + r_air + r_prog + r_align + r_front_reach + r_front_hook + r_follow
                + r_height + r_orient + r_on_top + r_done_bonus
                + p_slip + p_rate + p_jerk + p_tau_budget + p_tau_l2 + p_power
            ).astype(np.float32)

            on_flat_floor = (torso_x < 0.24) | is_flat_arr
            fell = (
                (on_flat_floor & (torso_z < 0.018))
                | (torso_z < 0.015)
                | (gz > -0.25)
                | (~np.isfinite(torso_z))
                | ((~is_flat_arr) & (np.abs(y_err) > 0.52))
            )
            timeout = self.step_counts >= self.max_ep_steps
            dones = fell | timeout
            rewards = np.where(fell, rewards - 8.0, rewards)

            self.last_vx_b = float(np.mean(vx_b))

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            for ei in done_ids:
                li = self.env_lane[ei]
                is_trivial = self.lane_meta[li].get("is_open", False) or self.lane_meta[li].get("is_flat", False)
                if not is_trivial:
                    ok = bool(self.ep_success[ei])
                    self._recent_outcomes.append(1.0 if ok else 0.0)
                    if ok:
                        self.curriculum_level[ei] = min(4, int(self.curriculum_level[ei]) + 1)
                    elif self.max_x_reached[ei] < 0.45:
                        self.curriculum_level[ei] = max(0, int(self.curriculum_level[ei]) - 1)
            if len(self._recent_outcomes) > 256:
                self._recent_outcomes = self._recent_outcomes[-256:]
            if self._recent_outcomes:
                self.last_pass_rate = float(np.mean(self._recent_outcomes))
            self.last_mean_level = float(np.mean(self.curriculum_level))
            self.reset_envs(done_ids, randomize=True)

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)
        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


class ParkourActorCritic(nn.Module):
    def __init__(self, actor_dim: int = 132, critic_dim: int = 153, act_dim: int = 18, action_scale: float = 1.15):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(actor_dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(critic_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        shift = math.log(1.15 / max(1e-3, action_scale))
        self.logstd_min = -3.10 + shift
        self.logstd_max = -1.95 + shift
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -2.45 + shift))

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor_net(actor_obs)

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_obs)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_net(actor_obs)
        std = torch.exp(torch.clamp(self.actor_logstd, self.logstd_min, self.logstd_max)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic_net(critic_obs).squeeze(-1)


def warmstart_from_walk(
    model: ParkourActorCritic,
    actor_rms: RunningMeanStd,
    walk_path: Path,
    target_action_scale: float,
    device: torch.device,
) -> None:
    """Loads policy_walk.json weights & rescales final layer for bumpless action_scale upgrade."""
    art = json.loads(walk_path.read_text(encoding="utf-8"))
    src_scale = float(art["manifest"]["action_spec"]["scale"])
    ratio = src_scale / target_action_scale
    w = art["weights"]
    sd = model.actor_net.state_dict()
    sd["0.weight"].copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device))
    sd["0.bias"].copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device))
    sd["2.weight"].copy_(torch.tensor(w["layer_1_w"], dtype=torch.float32, device=device))
    sd["2.bias"].copy_(torch.tensor(w["layer_1_b"], dtype=torch.float32, device=device))
    sd["4.weight"].copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device) * ratio)
    sd["4.bias"].copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device) * ratio)

    norm = art["manifest"]["normalizer"]
    actor_rms.mean = np.array(norm["mean"], dtype=np.float64)
    actor_rms.var = np.maximum(np.array(norm["var"], dtype=np.float64), 1e-6)
    actor_rms.count = 500_000.0
    print(f"  [WARM-START] Loaded {walk_path.name} (scale {src_scale:.2f} -> {target_action_scale:.2f}, ratio={ratio:.4f})", flush=True)


def export_parkour_policy(
    model: ParkourActorCritic,
    actor_rms: RunningMeanStd,
    out_paths: List[Path],
    total_steps: int,
    slot: str,
    description: str,
    action_scale: float,
) -> None:
    sd = model.actor_net.state_dict()
    weights_dict: Dict[str, Any] = {
        "layer_0_w": sd["0.weight"].detach().cpu().numpy().tolist(),
        "layer_0_b": sd["0.bias"].detach().cpu().numpy().tolist(),
        "layer_1_w": sd["2.weight"].detach().cpu().numpy().tolist(),
        "layer_1_b": sd["2.bias"].detach().cpu().numpy().tolist(),
        "layer_2_w": sd["4.weight"].detach().cpu().numpy().tolist(),
        "layer_2_b": sd["4.bias"].detach().cpu().numpy().tolist(),
    }
    obs_spec_out = [
        {"term": t.term, "dim": t.dim, "scale": t.scale, "clip": t.clip, "real_sensor": dict(t.real_sensor) if t.real_sensor else None}
        for t in HEXAPOD_CAD_OBS_SPEC
    ]
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": compute_file_sha256(DEFAULT_YAML),
        "kind": "perpetual",
        "slot": slot,
        "description": f"{description} ({total_steps:,} steps, +-2.94 Nm BAM)",
        "obs_spec": obs_spec_out,
        "action_spec": {"type": "pd_target_offset", "dim": 18, "scale": float(action_scale), "clip": 1.0},
        "normalizer": {"mean": actor_rms.mean.tolist(), "var": actor_rms.var.tolist(), "eps": 1e-8},
        "control": {"physics_dt": 0.005, "decimation": 4},
        "network": {
            "layers": [
                {"in_dim": 132, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 18, "type": "dense", "units": 18, "act": "identity"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights_dict),
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    validate_policy_artifact(artifact, schema_path=SCHEMA_PATH)
    text = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def run_eval_only(task: str, policy_path: Path, episodes: int = 50) -> Dict[str, Any]:
    """Deterministic 50-rollout benchmark on tight/tall target lanes under exact +-2.94 Nm BAM cap."""
    art = json.loads(policy_path.read_text(encoding="utf-8"))
    norm = art["manifest"]["normalizer"]
    mean = np.array(norm["mean"], dtype=np.float64)
    inv_std = 1.0 / np.sqrt(np.array(norm["var"], dtype=np.float64) + float(norm.get("eps", 1e-8)))
    scale = float(art["manifest"]["action_spec"]["scale"])
    W0, b0 = np.array(art["weights"]["layer_0_w"]), np.array(art["weights"]["layer_0_b"])
    W1, b1 = np.array(art["weights"]["layer_1_w"]), np.array(art["weights"]["layer_1_b"])
    W2, b2 = np.array(art["weights"]["layer_2_w"]), np.array(art["weights"]["layer_2_b"])

    def infer(obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - mean) * inv_std, -5.0, 5.0)
        x = x @ W0.T + b0
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        x = x @ W1.T + b1
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        return np.clip(x @ W2.T + b2, -1.0, 1.0)

    env = BatchedParkourEnv(task=task, num_envs=episodes, num_threads=16, seed=909)
    env.action_scale = scale

    # Benchmark hardest realistic target lanes:
    # squeeze -> lane 2 (slit_28cm), lane 3 (slit_26cm), lane 4 (roof_105mm), lane 5 (comb_32w_122c)
    # wallclimb -> lane 3 (82 mm), lane 4 (96 mm), lane 5 (110 mm)
    lanes_to_test = [2, 3, 4, 5] if task == "squeeze" else [3, 4, 5]
    summary: Dict[str, Any] = {}

    for li in lanes_to_test:
        lane_name = env.lane_meta[li]["name"]
        env.reset_envs(np.arange(episodes), randomize=False, fixed_lane=li)
        for ei in range(episodes):
            # slight reproducible initial jitter around centerline
            env.states[ei, 2] += (ei % 5 - 2) * 0.008
        env.prev_torso_x[:] = env.states[:, 1]
        env.max_x_reached[:] = env.states[:, 1]
        env.ep_success[:] = False

        peak_tau = 0.0
        mean_tau_list = []
        vx_list = []
        active = np.ones(episodes, dtype=bool)
        succeeded = np.zeros(episodes, dtype=bool)
        obs, _ = env.get_observations(add_noise=False)

        steps_eval = 340 if task == "squeeze" else 380
        for _ in range(steps_eval):
            act = infer(obs)
            # Manual step without auto-reset
            pd_targets = env.default_pose[None, :] + act * env.action_scale
            kt, R, ke = 1.65, 1.05, 0.72
            gear_scale = (env.effs / (12.0 * kt / R))[None, :]
            ctrl_buf = np.zeros((episodes, 1, 18), dtype=np.float64)
            sens_last = None
            for _sub in range(4):
                total_load = np.sum(np.abs(env.last_ctrl), axis=-1)
                v_eff = np.maximum(9.6, 12.0 - 0.012 * total_load)[:, None]
                q = env.states[:, 8:26]
                qv = env.states[:, 32:50]
                duty = np.clip((env.kps[None, :] * (pd_targets - q) - env.kds[None, :] * 0.45 * qv) / env.effs[None, :], -1.0, 1.0)
                tau_elec = gear_scale * (kt / R) * (duty * v_eff - ke * qv)
                tau_out = np.clip(tau_elec, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
                env.last_ctrl = tau_out
                ctrl_buf[:, 0, :] = tau_out
                peak_tau = max(peak_tau, float(np.max(np.abs(tau_out[active])) if np.any(active) else 0.0))
                if np.any(active):
                    mean_tau_list.append(float(np.mean(np.abs(tau_out[active]))))
                st_o, s_o = rollout.rollout(env.model, env.thread_datas, env.states, ctrl_buf)
                env.states = st_o[:, 0, :]
                sens_last = s_o[:, 0, :]
            env.sim_time += 0.02
            env.prev_actions = act.astype(np.float32)
            env.update_dynamic_commands()

            qpos = env.states[:, 1:26]
            qvel = env.states[:, 26:50]
            w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
            gz = -(w * w - x * x - y * y + z * z)
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            vx_b = qvel[:, 0] * np.cos(yaw) + qvel[:, 1] * np.sin(yaw)
            if np.any(active):
                vx_list.append(float(np.mean(vx_b[active])))

            if task == "squeeze":
                done_now = (qpos[:, 0] >= 1.14) & (gz < -0.60)
                fell_now = (qpos[:, 2] < 0.020) | (gz > -0.45)
            else:
                h_tgt = env.lane_meta[li]["h2"]
                done_now = (qpos[:, 0] >= 0.68) & (qpos[:, 2] >= h_tgt + 0.032) & (gz < -0.65)
                fell_now = (gz > -0.25) | (qpos[:, 2] < 0.015)

            succeeded |= (active & done_now)
            active &= ~(done_now | fell_now)
            if not np.any(active):
                break
            obs, _ = env.get_observations(add_noise=False)

        pass_pct = 100.0 * float(np.mean(succeeded))
        m_tau = float(np.mean(mean_tau_list)) if mean_tau_list else 0.0
        m_vx = float(np.mean(vx_list)) if vx_list else 0.0
        print(
            f"  [EVAL {task.upper()} | {lane_name}] Pass={pass_pct:5.1f}% ({int(np.sum(succeeded))}/{episodes}) "
            f"| PeakTau={peak_tau:.3f} Nm | MeanTau={m_tau:.3f} Nm | MeanVx={m_vx:+.2f} m/s",
            flush=True,
        )
        summary[lane_name] = {"pass_pct": pass_pct, "peak_tau": peak_tau, "mean_tau": m_tau, "mean_vx": m_vx}
    return summary


def train_parkour(task: str, total_steps: int, seed: int = 707) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 64
    steps_per_update = num_envs * rollout_steps
    num_updates = max(8, total_steps // steps_per_update)
    critic_warmup_updates = 5

    slot = f"{task}_test"
    out_paths = [
        CAD_ASSETS_DIR / f"policy_{slot}.json",
        ARTIFACTS_DIR / f"policy_{slot}.json",
    ]
    desc = (
        "1:1 CAD Hexapod Extreme Sub-Width Squeeze + Low-Ceiling Parkour"
        if task == "squeeze"
        else "1:1 CAD Hexapod Tall Vertical Wall Mantling (45-110mm)"
    )

    print("=" * 86, flush=True)
    print(f"  1:1 CAD PARKOUR SPECIALIST [{task.upper()}] | Device={device} | Steps={num_updates * steps_per_update:,}", flush=True)
    print(f"  Output (Non-Destructive): {out_paths[0]}", flush=True)
    print("=" * 86, flush=True)

    env = BatchedParkourEnv(task=task, num_envs=num_envs, num_threads=20, seed=seed)
    model = ParkourActorCritic(actor_dim=132, critic_dim=153, act_dim=18, action_scale=env.action_scale).to(device)
    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(153,))

    walk_path = CAD_ASSETS_DIR / "policy_walk.json"
    if walk_path.exists():
        warmstart_from_walk(model, actor_rms, walk_path, env.action_scale, device)

    # 10s BC Pre-Fit across all lanes (sets clean 1.85Hz spider-fold / crawl / mantle basin before pure RL)
    env.curriculum_level[:] = np.arange(num_envs, dtype=np.int32) % 5
    env.reset_envs(np.arange(num_envs), randomize=True)
    bc_obs_list, bc_act_list = [], []
    a_obs_bc, _ = env.get_observations(add_noise=True)
    actor_rms.count = 200_000.0
    bc_steps = 64 if task == "squeeze" else 96
    bc_epochs = 24 if task == "squeeze" else 36
    for _ in range(bc_steps):
        actor_rms.update(a_obs_bc)
        ref_act = env.compute_parkour_reference_action()
        bc_obs_list.append(actor_rms.normalize(a_obs_bc))
        bc_act_list.append(ref_act)
        a_obs_bc, _, _, _ = env.step(ref_act)

    bc_o_t = torch.tensor(np.concatenate(bc_obs_list, axis=0), dtype=torch.float32, device=device)
    bc_a_t = torch.tensor(np.concatenate(bc_act_list, axis=0), dtype=torch.float32, device=device)
    bc_opt = optim.Adam(model.actor_net.parameters(), lr=1.5e-3)
    bc_loss_fn = nn.SmoothL1Loss(beta=0.05)
    n_bc = bc_o_t.shape[0]
    bc_last = 0.0
    for ep in range(bc_epochs):
        perm = torch.randperm(n_bc, device=device)
        ep_l = 0.0
        nb = 0
        for s0 in range(0, n_bc, 1024):
            idx = perm[s0 : s0 + 1024]
            l = bc_loss_fn(model(bc_o_t[idx]) * env.action_scale, bc_a_t[idx] * env.action_scale)
            bc_opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            bc_opt.step()
            ep_l += float(l.item())
            nb += 1
        bc_last = ep_l / max(1, nb)
    print(f"  [BC Pre-Fit {bc_epochs}ep @ 1.85Hz] SmoothL1(rad)={bc_last:.5f}", flush=True)

    # Reset curriculum back to 0 for progressive PPO refinement
    env.curriculum_level[:] = 0
    env._recent_outcomes.clear()
    env.reset_envs(np.arange(num_envs), randomize=True)
    critic_warmup_updates = 3

    rad_scale = env.action_scale / 1.15
    rad_scale_sq = rad_scale * rad_scale
    lr_actor_base = 5.5e-4 / rad_scale
    lr_critic_base = 8.0e-4
    optimizer = optim.Adam(
        [
            {"params": list(model.actor_net.parameters()) + [model.actor_logstd], "lr": lr_actor_base, "base_lr": lr_actor_base},
            {"params": list(model.critic_net.parameters()), "lr": lr_critic_base, "base_lr": lr_critic_base},
        ],
        eps=1e-5,
    )
    critic_opt = optim.Adam(model.critic_net.parameters(), lr=1.2e-3, eps=1e-5)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_score = -1e9
    t0 = time.time()

    guide_frac_end = 0.25 if task == "squeeze" else 0.32
    guide_init = 0.30 if task == "squeeze" else 0.35
    total_loop = critic_warmup_updates + num_updates
    for upd in range(1, total_loop + 1):
        is_warmup = upd <= critic_warmup_updates
        ppo_upd = max(1, upd - critic_warmup_updates)
        frac = 1.0 - (ppo_upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * max(0.20, frac)

        g_frac = max(0.0, 1.0 - (ppo_upd - 1) / max(1.0, num_updates * guide_frac_end)) if not is_warmup else 0.0
        guidance_coef = guide_init * g_frac

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 153), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_ref = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            if not is_warmup:
                actor_rms.update(cur_a_obs)
            critic_rms.update(cur_c_obs)
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            if (not is_warmup) and guidance_coef > 0.0:
                ro_ref[step] = torch.tensor(env.compute_parkour_reference_action(), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy())
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        if not is_warmup:
            global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                delta = ro_rew[t] + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, 132)
        b_c = ro_c.reshape(-1, 153)
        b_act = ro_act.reshape(-1, 18)
        b_ref = ro_ref.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                if is_warmup:
                    v_pred = model.get_value(b_c[mb]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    critic_opt.step()
                else:
                    _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                    ratio = (new_lp - b_lp[mb]).exp()
                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    sym_loss = compute_cad_mirror_loss(model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t)
                    loss = pg_loss + 0.5 * v_loss - 0.0006 * ent.mean() + 3.5 * rad_scale_sq * sym_loss
                    if guidance_coef > 0.0:
                        loss = loss + guidance_coef * 8.0 * rad_scale_sq * ((model(b_a[mb]) - b_ref[mb]) ** 2).mean()

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        sps = int(max(1, global_steps) / max(time.time() - t0, 1e-3))
        if is_warmup:
            print(f"  [Critic Warmup {upd}/{critic_warmup_updates}] Rew={mean_rew:+.3f} | PeakTau={env.last_peak_tau:.2f} Nm", flush=True)
        else:
            if ppo_upd % 3 == 0 or ppo_upd == num_updates:
                print(
                    f"  Upd {ppo_upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} "
                    f"| Pass={env.last_pass_rate*100:4.0f}% (Lvl={env.last_mean_level:.2f}) | G={guidance_coef:.2f} "
                    f"| Vx={env.last_vx_b:+.2f} | Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | {sps:,} sps",
                    flush=True,
                )
            score = mean_rew + 6.0 * env.last_pass_rate + 1.5 * env.last_mean_level
            if score > best_score and ppo_upd >= max(8, int(num_updates * 0.30)):
                best_score = score
                export_parkour_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)

    if best_score <= -1e8:
        export_parkour_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)
    print(f"  [DONE] {task.upper()} exported in {time.time() - t0:.1f}s -> {out_paths[0]}", flush=True)
    run_eval_only(task, out_paths[0], episodes=50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Non-Destructive Parkour Lower-Brain Policies")
    parser.add_argument("--task", choices=["squeeze", "wallclimb"], required=True)
    parser.add_argument("--steps", type=int, default=2_400_000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    out_path = CAD_ASSETS_DIR / f"policy_{args.task}_test.json"
    if args.eval_only:
        if not out_path.exists():
            raise FileNotFoundError(f"Policy artifact not found: {out_path}")
        run_eval_only(args.task, out_path, episodes=args.episodes)
    else:
        train_parkour(task=args.task, total_steps=args.steps)


if __name__ == "__main__":
    main()
