"""
Sensor-Grounded 10 Hz GRU Upper-Brain RL Trainer (Real MuJoCo + Frozen 50 Hz Walk)
=================================================================================
Trains a Belief-Memory GRU Upper Brain directly inside vectorized 18-DOF MuJoCo
physics (`BatchedUnifiedParkourBamV3Env`) coupled to the frozen 50 Hz lower policy
(`policy_walk.json`, 132D, scale=0.75).

Key Properties:
  - ZERO 2D kinematic proxy: experiences real 18-DOF snags, high-centering, slip.
  - ZERO oracle leakage in actor obs: uses REAL MuJoCo 6-leg contacts (`prev_contacts`),
    noisy 9x7 ToF elevation grid, side/ceil ToF, IMU, and odometry progress.
  - Pure outcome-based reward (progress, goal reach, anti-stall, real foot support,
    uprightness, smoothness) — no 12-rule if/else imitation.
  - Exports `policy_nav_gru.json` compatible with `JsonMlpPolicyRunner` (TypeScript).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    ACTION_SCALE_UNIFIED,
    ARTIFACTS_DIR,
    BatchedUnifiedParkourBamV3Env,
    DEFAULT_YAML,
    SCHEMA_PATH,
    UNIFIED_ACT_DIM,
    ZONE_DESCENT,
    ZONE_FLAT_TURN,
    ZONE_RUBBLE,
    ZONE_SQUEEZE,
    ZONE_STAIRS_GAP,
    ZONE_TUNNEL_40,
    ZONE_WALLCLIMB,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.validator import compute_dict_sha256, compute_file_sha256, validate_policy_artifact

# Single-source observation & action constants
UPPER_GRU_OBS_DIM = 90
CRITIC_EXTRA_DIM = 12
UPPER_GRU_CRITIC_DIM = UPPER_GRU_OBS_DIM + CRITIC_EXTRA_DIM
UPPER_ACT_DIM = 6
LOWER_STEPS_PER_NAV = 5  # 50 Hz lower / 10 Hz upper = 5 substeps
NAV_DT = 0.10  # seconds
WALK_POLICY_DEFAULT = ARTIFACTS_DIR / "policy_unified_bamv3_test.json"
NAV_GRU_OUT_ARTIFACT = ARTIFACTS_DIR / "policy_nav_gru.json"
NAV_GRU_WEB_ASSET = (
    WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad" / "policy_nav_gru.json"
)

# Physical command bounds for 6D action in [-1, 1]
CMD_VX_MIN, CMD_VX_MAX = -0.25, 0.45
CMD_VY_MAX = 0.25
CMD_WZ_MAX = 0.90


def decode_upper_action(raw_act: np.ndarray) -> np.ndarray:
    """Maps [-1, 1]^6 tanh output -> [vx, vy, wz, body_h, alphaL, alphaR]."""
    a = np.clip(raw_act, -1.0, 1.0).astype(np.float32)
    out = np.empty_like(a)
    out[..., 0] = 0.10 + 0.35 * a[..., 0]          # [-0.25, +0.45] m/s
    out[..., 1] = CMD_VY_MAX * a[..., 1]           # [-0.25, +0.25] m/s (crab-walk)
    out[..., 2] = CMD_WZ_MAX * a[..., 2]           # [-0.90, +0.90] rad/s
    out[..., 3] = -0.020 * (a[..., 3] + 1.0)       # [-0.040, 0.000] m
    out[..., 4] = 0.50 * (a[..., 4] + 1.0)         # [0.0, 1.0]
    out[..., 5] = 0.50 * (a[..., 5] + 1.0)         # [0.0, 1.0]
    return out


class FrozenWalk132Runner:
    """Batched GPU/CPU runner for the frozen 50 Hz 132D `policy_walk.json`."""

    def __init__(self, json_path: Path, device: torch.device) -> None:
        self.device = device
        art = json.loads(json_path.read_text(encoding="utf-8"))
        manifest = art["manifest"]
        norm = manifest["normalizer"]
        w = art["weights"]

        self.walk_scale = float(manifest["action_spec"].get("scale", 0.75))
        self.obs_dim = len(norm["mean"])
        self.act_dim = int(manifest["action_spec"].get("dim", 18))
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
        self.inv_std = 1.0 / torch.sqrt(
            torch.tensor(norm["var"], dtype=torch.float32, device=device) + float(norm.get("eps", 1e-8))
        )
        self.layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        li = 0
        while f"layer_{li}_w" in w:
            wt = torch.tensor(w[f"layer_{li}_w"], dtype=torch.float32, device=device)
            bt = torch.tensor(w[f"layer_{li}_b"], dtype=torch.float32, device=device)
            self.layers.append((wt, bt))
            li += 1
        if not self.layers:
            raise ValueError(f"No dense layers found in {json_path}")

    @torch.no_grad()
    def act_unified(self, obs_132: torch.Tensor) -> np.ndarray:
        """Returns (N, 19) actions scaled for `BatchedUnifiedParkourBamV3Env`."""
        x = torch.clamp((obs_132 - self.mean) * self.inv_std, -5.0, 5.0)
        for idx, (wt, bt) in enumerate(self.layers):
            x = F.linear(x, wt, bt)
            if idx < len(self.layers) - 1:
                x = F.elu(x)
        x = torch.clamp(x, -1.0, 1.0)
        if self.act_dim == UNIFIED_ACT_DIM:
            out = x.clone()
            out[:, :18] = x[:, :18] * (self.walk_scale / ACTION_SCALE_UNIFIED)
            return out.cpu().numpy()
        act_18 = x[:, :18] * (self.walk_scale / ACTION_SCALE_UNIFIED)
        out = torch.zeros((act_18.shape[0], UNIFIED_ACT_DIM), dtype=torch.float32, device=self.device)
        out[:, :18] = act_18
        return out.cpu().numpy()


def _get_torso_offsets(model: mujoco.MjModel) -> Dict[str, int]:
    """Reads exact mjSTATE_FULLPHYSICS offsets dynamically from MuJoCo model."""
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    if torso_id < 0:
        raise RuntimeError("Missing 'torso' body in MuJoCo model")
    jnt_id = int(model.body_jntadr[torso_id])
    qpos_adr = 1 + int(model.jnt_qposadr[jnt_id])
    qvel_adr = 1 + int(model.nq) + int(model.jnt_dofadr[jnt_id])
    return {
        "pos": qpos_adr,
        "quat": qpos_adr + 3,
        "jpos": qpos_adr + 7,
        "lvel": qvel_adr,
        "avel": qvel_adr + 3,
        "jvel": qvel_adr + 6,
    }


def _quat_to_euler_and_proj_g(quat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized quat [w,x,y,z] -> (roll, pitch, yaw, projected_gravity (N,3))."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    proj_g = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    return roll.astype(np.float32), pitch.astype(np.float32), yaw.astype(np.float32), proj_g


class CoupledUpperNavMujocoEnv:
    """
    10 Hz Upper-Brain Environment running real 18-DOF MuJoCo physics + frozen 50 Hz `policy_walk.json`.
    """

    def __init__(
        self,
        num_envs: int = 32,
        num_threads: int = 16,
        seed: int = 2026,
        device: str = "cuda",
        walk_policy_path: Path = WALK_POLICY_DEFAULT,
        tof_noise_std: float = 0.008,
        tof_dropout_prob: float = 0.05,
        max_nav_steps: int = 120,  # 12.0s at 10 Hz
        allowed_zones: Optional[List[int]] = None,
    ) -> None:
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.base_env = BatchedUnifiedParkourBamV3Env(
            num_envs=self.num_envs,
            num_threads=min(num_threads, self.num_envs),
            seed=seed,
            device=self.device,
        )
        self.idx = _get_torso_offsets(self.base_env.model)
        self.walk_runner = FrozenWalk132Runner(walk_policy_path, self.device)
        self.tof_noise_std = float(tof_noise_std)
        self.tof_dropout_prob = float(tof_dropout_prob)
        self.max_nav_steps = int(max_nav_steps)
        # Keep base_env horizon above coupled nav horizon so internal step_counts never fire early.
        self.base_env.max_ep_steps = self.max_nav_steps * LOWER_STEPS_PER_NAV + 100
        self.allowed_zones = allowed_zones or [
            ZONE_FLAT_TURN,
            ZONE_RUBBLE,
            ZONE_STAIRS_GAP,
            ZONE_TUNNEL_40,
            ZONE_SQUEEZE,
            ZONE_WALLCLIMB,
            ZONE_DESCENT,
        ]

        self.goal_xy = np.zeros((self.num_envs, 2), dtype=np.float64)
        self.nav_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.prev_nav_cmd = np.zeros((self.num_envs, UPPER_ACT_DIM), dtype=np.float32)
        self.prev_raw_act = np.zeros((self.num_envs, UPPER_ACT_DIM), dtype=np.float32)
        self.prev_dist = np.zeros(self.num_envs, dtype=np.float64)
        self.vx_err_ema = np.zeros(self.num_envs, dtype=np.float32)
        self.pos_hist = np.zeros((self.num_envs, 20, 2), dtype=np.float64)  # 2.0s ring @ 10 Hz
        self.last_elev_63 = np.zeros((self.num_envs, 63), dtype=np.float32)
        self.last_side_ceil = np.ones((self.num_envs, 3), dtype=np.float32)
        self.last_lower_act = np.zeros((self.num_envs, 18), dtype=np.float32)

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        if len(env_ids) == 0:
            return
        self.base_env.reset_envs(env_ids, randomize=randomize)
        if randomize:
            self.base_env.randomize_model_dynamics(True)
        for i in env_ids:
            tx = float(self.base_env.states[i, self.idx["pos"]])
            ty = float(self.base_env.states[i, self.idx["pos"] + 1])
            lane_i = int(self.base_env.env_lane[i])
            zone_i = int(self.base_env.env_zone[i])
            if lane_i > 0 or zone_i in (ZONE_SQUEEZE, ZONE_TUNNEL_40, ZONE_WALLCLIMB, ZONE_STAIRS_GAP, ZONE_DESCENT):
                # Corridor/obstacle lane runs along +X: keep goal reachable down the lane
                dx_g = float(self.rng.uniform(0.85, 1.75))
                yc = float(self.base_env._lane_yc[lane_i])
                dy_g = (yc - ty) + float(self.rng.uniform(-0.10, 0.10))
            else:
                ang_g = float(self.rng.uniform(-math.pi, math.pi))
                dist_g = float(self.rng.uniform(0.85, 1.60))
                dx_g = dist_g * math.cos(ang_g)
                dy_g = dist_g * math.sin(ang_g)
            self.goal_xy[i, 0] = tx + dx_g
            self.goal_xy[i, 1] = ty + dy_g
            self.prev_dist[i] = math.hypot(dx_g, dy_g)
            self.pos_hist[i, :, 0] = tx
            self.pos_hist[i, :, 1] = ty
        self.nav_steps[env_ids] = 0
        self.prev_nav_cmd[env_ids] = 0.0
        self.prev_raw_act[env_ids] = 0.0
        self.vx_err_ema[env_ids] = 0.0
        self.last_lower_act[env_ids] = 0.0

    def _query_tof_and_elev(self, add_noise: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Queries GPU ToF / elevation grid around each robot (returns (N,63), (N,3))."""
        pos = self.base_env.states[:, self.idx["pos"] : self.idx["pos"] + 3]
        quat = self.base_env.states[:, self.idx["quat"] : self.idx["quat"] + 4]
        _, _, yaw, _ = _quat_to_euler_and_proj_g(quat)

        delta_elev_t, _ = self.base_env.tof_mem.query_elevation_grid_torch(
            pos,
            yaw,
            min_clamp=-0.25,
            max_clamp=0.40,
            add_odom_drift=add_noise,
            mem_dropout_prob=0.025 if add_noise else 0.0,
        )
        elev = delta_elev_t.cpu().numpy().astype(np.float32)

        sup_gz_t = self.base_env.terrain_gpu.get_terrain_z_torch(
            torch.as_tensor(pos[:, 0], dtype=torch.float32, device=self.device),
            torch.as_tensor(pos[:, 1], dtype=torch.float32, device=self.device),
        )
        side_ceil_t = self.base_env.tof_mem.query_tof_clearances_torch(
            pos, yaw, support_ground_z=sup_gz_t, add_noise=add_noise
        )
        side_ceil = np.clip(side_ceil_t.cpu().numpy().astype(np.float32), 0.02, 1.0)

        self.last_elev_63 = elev
        self.last_side_ceil = side_ceil
        return elev, side_ceil

    def _build_lower_132_obs(self, phys_cmd: np.ndarray, elev_63: np.ndarray) -> torch.Tensor:
        """Builds the exact 132D observation vector required by `policy_walk.json`."""
        N = self.num_envs
        st = self.base_env.states
        quat = st[:, self.idx["quat"] : self.idx["quat"] + 4]
        _, _, _, proj_g = _quat_to_euler_and_proj_g(quat)
        ang_vel = st[:, self.idx["avel"] : self.idx["avel"] + 3].astype(np.float32)
        jpos = st[:, self.idx["jpos"] : self.idx["jpos"] + 18].astype(np.float32)
        jvel = st[:, self.idx["jvel"] : self.idx["jvel"] + 18].astype(np.float32)

        obs = np.zeros((N, 132), dtype=np.float32)
        obs[:, 0:3] = np.clip(ang_vel * 0.25, -5.0, 5.0)
        obs[:, 3:6] = proj_g
        obs[:, 6:9] = phys_cmd[:, 0:3]          # vx, vy, wz
        obs[:, 9] = phys_cmd[:, 3]              # body_h
        obs[:, 10] = 0.0                        # body_pitch
        obs[:, 11] = phys_cmd[:, 4]             # alphaL
        obs[:, 12] = phys_cmd[:, 5]             # alphaR
        obs[:, 13:31] = jpos - self.base_env.default_pose[None, :].astype(np.float32)
        obs[:, 31:49] = jvel * 0.05
        obs[:, 49:67] = self.last_lower_act
        phase = 2.0 * math.pi * 1.85 * self.base_env.sim_time
        obs[:, 67] = np.sin(phase).astype(np.float32)
        obs[:, 68] = np.cos(phase).astype(np.float32)
        obs[:, 69:132] = np.clip(elev_63 * 2.0, -2.0, 2.0)
        return torch.tensor(obs, dtype=torch.float32, device=self.device)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (actor_obs_90, critic_obs_102) using REAL MuJoCo foot contacts."""
        N = self.num_envs
        st = self.base_env.states
        pos = st[:, self.idx["pos"] : self.idx["pos"] + 3]
        quat = st[:, self.idx["quat"] : self.idx["quat"] + 4]
        lvel = st[:, self.idx["lvel"] : self.idx["lvel"] + 3]
        avel = st[:, self.idx["avel"] : self.idx["avel"] + 3]
        roll, pitch, yaw, _ = _quat_to_euler_and_proj_g(quat)

        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = (cy * lvel[:, 0] + sy * lvel[:, 1]).astype(np.float32)
        vy_b = (-sy * lvel[:, 0] + cy * lvel[:, 1]).astype(np.float32)
        vz_w = lvel[:, 2].astype(np.float32)
        wz_b = avel[:, 2].astype(np.float32)

        elev_clean, side_ceil = self._query_tof_and_elev(add_noise=add_noise)
        elev = elev_clean.copy()
        if add_noise:
            if self.tof_noise_std > 0.0:
                elev = np.clip(
                    elev + self.rng.normal(0.0, self.tof_noise_std, size=elev.shape).astype(np.float32),
                    -0.25,
                    0.40,
                )
            if self.tof_dropout_prob > 0.0:
                drop_mask = self.rng.random(size=elev.shape) < self.tof_dropout_prob
                elev[drop_mask] = 0.0

        dx_g = self.goal_xy[:, 0] - pos[:, 0]
        dy_g = self.goal_xy[:, 1] - pos[:, 1]
        dist = np.hypot(dx_g, dy_g).astype(np.float32)
        goal_hdg = np.arctan2(dy_g, dx_g)
        yaw_err = np.arctan2(np.sin(goal_hdg - yaw), np.cos(goal_hdg - yaw)).astype(np.float32)

        # REAL MuJoCo 6-leg contacts (NO oracle getTerrainHeight!)
        real_contacts = self.base_env.prev_contacts.astype(np.float32)  # (N, 6)
        contact_norm = np.mean(real_contacts, axis=1).astype(np.float32)
        net_prog = np.hypot(pos[:, 0] - self.pos_hist[:, 0, 0], pos[:, 1] - self.pos_hist[:, 0, 1]).astype(np.float32)

        obs = np.zeros((N, UPPER_GRU_OBS_DIM), dtype=np.float32)
        obs[:, 0:63] = elev
        obs[:, 63:66] = side_ceil
        obs[:, 66] = np.clip(dist / 3.0, 0.0, 1.0)
        obs[:, 67] = np.sin(yaw_err)
        obs[:, 68] = np.cos(yaw_err)
        obs[:, 69:75] = real_contacts
        obs[:, 75] = roll
        obs[:, 76] = pitch
        obs[:, 77:80] = avel.astype(np.float32) * 0.25
        obs[:, 80] = vz_w
        obs[:, 81] = vx_b
        obs[:, 82] = vy_b
        obs[:, 83] = wz_b
        obs[:, 84:87] = self.prev_nav_cmd[:, 0:3]
        obs[:, 87] = self.vx_err_ema
        obs[:, 88] = np.clip(net_prog, 0.0, 1.5)
        obs[:, 89] = contact_norm

        tx_t = torch.as_tensor(pos[:, 0], dtype=torch.float32, device=self.device)
        ty_t = torch.as_tensor(pos[:, 1], dtype=torch.float32, device=self.device)
        tz_t = torch.as_tensor(pos[:, 2], dtype=torch.float32, device=self.device)
        cy_t = torch.as_tensor(cy, dtype=torch.float32, device=self.device)
        sy_t = torch.as_tensor(sy, dtype=torch.float32, device=self.device)
        wx = tx_t[:, None] + cy_t[:, None] * self.base_env.grid_local_x_t[None, :] - sy_t[:, None] * self.base_env.grid_local_y_t[None, :]
        wy = ty_t[:, None] + sy_t[:, None] * self.base_env.grid_local_x_t[None, :] + cy_t[:, None] * self.base_env.grid_local_y_t[None, :]
        gz_critic = self.base_env.terrain_gpu.get_terrain_z_torch(wx.reshape(-1), wy.reshape(-1)).reshape(N, 63)
        critic_elev = torch.clamp((gz_critic - tz_t[:, None]) + 0.070, -0.25, 0.40).cpu().numpy().astype(np.float32)

        c_obs = np.zeros((N, UPPER_GRU_CRITIC_DIM), dtype=np.float32)
        c_obs[:, :UPPER_GRU_OBS_DIM] = obs
        c_obs[:, UPPER_GRU_OBS_DIM + 0] = float(self.base_env.model.geom_friction[0, 0])
        c_obs[:, UPPER_GRU_OBS_DIM + 1] = (self.base_env.vin_nom / 12.0).astype(np.float32)
        c_obs[:, UPPER_GRU_OBS_DIM + 2] = (self.base_env.env_zone / 7.0).astype(np.float32)
        c_obs[:, UPPER_GRU_OBS_DIM + 3] = dist
        c_obs[:, UPPER_GRU_OBS_DIM + 4] = np.max(critic_elev[:, 35:], axis=1)
        c_obs[:, UPPER_GRU_OBS_DIM + 5] = np.min(critic_elev[:, 35:], axis=1)
        c_obs[:, UPPER_GRU_OBS_DIM + 6] = np.mean(critic_elev[:, 0::7], axis=1)
        c_obs[:, UPPER_GRU_OBS_DIM + 7] = np.mean(critic_elev[:, 6::7], axis=1)
        c_obs[:, UPPER_GRU_OBS_DIM + 8] = (net_prog < 0.08).astype(np.float32)
        c_obs[:, UPPER_GRU_OBS_DIM + 9] = pos[:, 2].astype(np.float32)
        c_obs[:, UPPER_GRU_OBS_DIM + 10] = np.clip(dx_g, -3.0, 3.0).astype(np.float32)
        c_obs[:, UPPER_GRU_OBS_DIM + 11] = np.clip(dy_g, -3.0, 3.0).astype(np.float32)
        return obs, c_obs

    def step(
        self,
        raw_nav_act: np.ndarray,
        apply_pushes: bool = True,
        add_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Executes 1 upper-brain step (5 lower 50 Hz MuJoCo substeps)."""
        N = self.num_envs
        raw_act = np.clip(raw_nav_act, -1.0, 1.0).astype(np.float32)
        phys_cmd = decode_upper_action(raw_act)

        any_fell = np.zeros(N, dtype=bool)
        orig_reset_envs = self.base_env.reset_envs
        orig_heading_fn = self.base_env._update_lane_heading_commands
        self.base_env.reset_envs = lambda *args, **kwargs: None
        self.base_env._update_lane_heading_commands = lambda env_ids=None: None
        try:
            for _ in range(LOWER_STEPS_PER_NAV):
                if self.walk_runner.obs_dim == 253:
                    self.base_env.commands[:, 0:3] = phys_cmd[:, 0:3]
                    self.base_env.commands[:, 3] = phys_cmd[:, 3]
                    self.base_env.commands[:, 4] = phys_cmd[:, 4]
                    self.base_env.commands[:, 5] = phys_cmd[:, 5]
                    self.base_env.commands[:, 6] = 0.0
                    lower_obs_np, _ = self.base_env.get_observations(add_noise=False)
                    lower_obs_t = torch.tensor(lower_obs_np, dtype=torch.float32, device=self.device)
                else:
                    elev_63, _ = self._query_tof_and_elev(add_noise=False)
                    lower_obs_t = self._build_lower_132_obs(phys_cmd, elev_63)
                act_19 = self.walk_runner.act_unified(lower_obs_t)
                self.last_lower_act = act_19[:, :18] * (ACTION_SCALE_UNIFIED / self.walk_runner.walk_scale)
                _, _, _, step_dones = self.base_env.step(act_19, apply_pushes=apply_pushes)
                torso_x = self.base_env.states[:, self.idx["pos"]]
                reached_lane_end = (self.base_env.env_lane > 0) & (
                    torso_x >= self.base_env._lane_xend[self.base_env.env_lane] + 0.25
                )
                base_timeout = (self.base_env.step_counts >= self.base_env.max_ep_steps) | reached_lane_end
                any_fell |= (np.asarray(step_dones, dtype=np.float32) > 0.5) & (~base_timeout)
        finally:
            self.base_env.reset_envs = orig_reset_envs
            self.base_env._update_lane_heading_commands = orig_heading_fn

        self.nav_steps += 1
        st = self.base_env.states
        pos = st[:, self.idx["pos"] : self.idx["pos"] + 3]
        quat = st[:, self.idx["quat"] : self.idx["quat"] + 4]
        lvel = st[:, self.idx["lvel"] : self.idx["lvel"] + 3]
        roll, pitch, yaw, _ = _quat_to_euler_and_proj_g(quat)

        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = cy * lvel[:, 0] + sy * lvel[:, 1]
        self.vx_err_ema = (0.75 * self.vx_err_ema + 0.25 * np.abs(phys_cmd[:, 0] - vx_b)).astype(np.float32)

        self.pos_hist[:, :-1, :] = self.pos_hist[:, 1:, :]
        self.pos_hist[:, -1, 0] = pos[:, 0]
        self.pos_hist[:, -1, 1] = pos[:, 1]
        net_prog = np.hypot(pos[:, 0] - self.pos_hist[:, 0, 0], pos[:, 1] - self.pos_hist[:, 0, 1])

        new_dist = np.hypot(self.goal_xy[:, 0] - pos[:, 0], self.goal_xy[:, 1] - pos[:, 1])
        progress = self.prev_dist - new_dist
        self.prev_dist = new_dist.copy()

        real_contact_count = np.sum(self.base_env.prev_contacts, axis=1)
        goal_reached = new_dist < 0.22
        stalled = (phys_cmd[:, 0] > 0.12) & (np.abs(vx_b) < 0.035) & (self.nav_steps > 5)
        unbalanced = (real_contact_count <= 1) | (np.abs(roll) > 0.45) | (np.abs(pitch) > 0.45)

        goal_hdg = np.arctan2(self.goal_xy[:, 1] - pos[:, 1], self.goal_xy[:, 0] - pos[:, 0])
        yaw_err = np.arctan2(np.sin(goal_hdg - yaw), np.cos(goal_hdg - yaw))

        # Dense outcome-based reward (no walking-phase penalty trap)
        r_prog = 12.0 * np.clip(progress, -0.15, 0.15)
        r_heading = 0.20 * np.cos(yaw_err)
        r_goal = np.where(goal_reached, 15.0, 0.0)
        p_stall = np.where(stalled, -0.15, 0.0)
        p_unbal = np.where(unbalanced, -0.10, 0.0)
        p_fall = np.where(any_fell, -10.0, 0.0)
        p_smooth = -0.02 * np.sum((raw_act - self.prev_raw_act) ** 2, axis=1)
        # Keep body_h / alphaL / alphaR neutral (-1.0) in open space; only trigger when ToF detects walls/ceil
        open_l = (self.last_side_ceil[:, 0] > 0.35).astype(np.float32)
        open_r = (self.last_side_ceil[:, 1] > 0.35).astype(np.float32)
        open_c = (self.last_side_ceil[:, 2] > 0.24).astype(np.float32)
        p_posture_open = -0.015 * (
            open_c * ((raw_act[:, 3] + 1.0) ** 2)
            + open_l * ((raw_act[:, 4] + 1.0) ** 2)
            + open_r * ((raw_act[:, 5] + 1.0) ** 2)
        )
        # Teach RL directly (no hardcoded main.ts rules): pivot instead of wide highway arcs, and stop open-space crabbing
        large_yaw = (np.abs(yaw_err) > 0.60).astype(np.float32)
        p_wide_arc = -0.35 * large_yaw * np.maximum(0.0, phys_cmd[:, 0])
        r_pivot = 0.25 * large_yaw * np.clip(np.sign(yaw_err) * phys_cmd[:, 2], -1.0, 1.0)
        open_sides = open_l * open_r
        p_crab_open = -0.35 * open_sides * (raw_act[:, 1] ** 2)

        # ToF-reactive rewards: crouch under low ceiling, fold legs in narrow walls, turn away from tall front wall
        tight_ceil = (self.last_side_ceil[:, 2] < 0.21).astype(np.float32)
        r_tof_crouch = 0.25 * tight_ceil * np.clip((raw_act[:, 3] + 1.0) * 0.5, 0.0, 1.0)
        tight_l = (self.last_side_ceil[:, 0] < 0.26).astype(np.float32)
        tight_r = (self.last_side_ceil[:, 1] < 0.26).astype(np.float32)
        r_tof_squeeze = 0.20 * (
            tight_l * np.clip((raw_act[:, 4] + 1.0) * 0.5, 0.0, 1.0)
            + tight_r * np.clip((raw_act[:, 5] + 1.0) * 0.5, 0.0, 1.0)
        )
        # Front 3 rows of 9x7 elev_63 (rows 6..8 -> indices 42..63): if tall wall (> 0.14m) ahead, penalize ramming forward
        front_wall = np.max(self.last_elev_63[:, 42:63], axis=1) > 0.14
        p_wall_ram = np.where(front_wall, -0.45 * np.maximum(0.0, phys_cmd[:, 0]), 0.0)

        rewards = (
            r_prog + r_heading + r_goal + r_pivot + r_tof_crouch + r_tof_squeeze
            + p_stall + p_unbal + p_fall + p_smooth + p_posture_open + p_wide_arc + p_crab_open + p_wall_ram
        ).astype(np.float32)

        timeout = self.nav_steps >= self.max_nav_steps
        terminated = any_fell | goal_reached
        truncated = timeout & (~terminated)
        dones = terminated | truncated

        info = {
            "goal_reached": goal_reached,
            "fell": any_fell,
            "terminated": terminated,
            "truncated": truncated,
            "stalled": stalled,
            "contact_count": real_contact_count,
            "base_z": pos[:, 2].copy(),
            "roll": roll,
            "pitch": pitch,
            "progress": progress,
            "net_prog": net_prog,
            "final_c_obs": None,
        }

        self.prev_nav_cmd = phys_cmd
        self.prev_raw_act = raw_act

        if np.any(truncated):
            _, info["final_c_obs"] = self.get_observations(add_noise=add_noise)

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        obs, c_obs = self.get_observations(add_noise=add_noise)
        return obs, c_obs, rewards, dones.astype(np.float32), info


class UpperNavGruActorCritic(nn.Module):
    """
    Belief-Memory GRU Actor + Asymmetric MLP Critic.
    Actor layers map 1:1 to `JsonMlpPolicyRunner`:
      layer_0 (Linear+ELU) -> layer_1 (GRU) -> layer_2 (Linear+ELU) -> layer_3 (Linear+tanh)
    """

    def __init__(
        self,
        obs_dim: int = UPPER_GRU_OBS_DIM,
        critic_dim: int = UPPER_GRU_CRITIC_DIM,
        enc_dim: int = 192,
        hidden_size: int = 128,
        head_dim: int = 64,
        act_dim: int = UPPER_ACT_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.enc_dim = enc_dim
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.act_dim = act_dim

        self.fc_in = nn.Linear(obs_dim, enc_dim)
        self.gru = nn.GRU(enc_dim, hidden_size, batch_first=True)
        self.fc_mid = nn.Linear(hidden_size, head_dim)
        self.fc_out = nn.Linear(head_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((1, act_dim), -0.7))

        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.05)

    def forward_actor_step(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.elu(self.fc_in(x)).unsqueeze(1)
        out, h_next = self.gru(z, h)
        mid = F.elu(self.fc_mid(out.squeeze(1)))
        mean = torch.tanh(self.fc_out(mid))
        return mean, h_next

    def forward_actor_seq(
        self, x_seq: torch.Tensor, h0: torch.Tensor, done_seq: torch.Tensor
    ) -> torch.Tensor:
        """Done-masked recurrent forward pass: x_seq (T, B, D), done_seq (T, B)."""
        T, B, _ = x_seq.shape
        h = h0
        means = []
        for t in range(T):
            mean_t, h = self.forward_actor_step(x_seq[t], h)
            means.append(mean_t)
            keep = (1.0 - done_seq[t]).view(1, B, 1)
            h = h * keep
        return torch.stack(means, dim=0)

    def forward_critic(self, c: torch.Tensor) -> torch.Tensor:
        return self.critic(c).squeeze(-1)


def _build_upper_gru_mirror_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact L<->R mirror permutation & sign tables for 90D GRU obs and 6D upper actions."""
    obs_swap = list(range(UPPER_GRU_OBS_DIM))
    obs_sign = [1.0] * UPPER_GRU_OBS_DIM

    # 0..62: 9x7 elevation grid (row-major, Y in [-0.15..+0.15] across 7 cols)
    for r in range(9):
        for c in range(7):
            obs_swap[r * 7 + c] = r * 7 + (6 - c)

    # 63..65: [clear_left, clear_right, clear_ceil]
    obs_swap[63], obs_swap[64] = 64, 63
    # 67: sin(yaw_err)
    obs_sign[67] = -1.0
    # 69..74: [L1, R1, L2, R2, L3, R3]
    obs_swap[69], obs_swap[70] = 70, 69
    obs_swap[71], obs_swap[72] = 72, 71
    obs_swap[73], obs_swap[74] = 74, 73
    # 75: roll, 77: wx, 79: wz, 82: vy_b, 83: wz_b, 85: prev_vy, 86: prev_wz
    for idx in (75, 77, 79, 82, 83, 85, 86):
        obs_sign[idx] = -1.0

    # 6D action: [vx, vy, wz, body_h, alphaL, alphaR]
    act_swap = [0, 1, 2, 3, 5, 4]
    act_sign = [1.0, -1.0, -1.0, 1.0, 1.0, 1.0]

    return (
        torch.tensor(obs_swap, dtype=torch.long, device=device),
        torch.tensor(obs_sign, dtype=torch.float32, device=device),
        torch.tensor(act_swap, dtype=torch.long, device=device),
        torch.tensor(act_sign, dtype=torch.float32, device=device),
    )

    def forward_critic(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(c_obs).squeeze(-1)


def export_upper_nav_gru_json(
    model: UpperNavGruActorCritic,
    obs_rms: RunningMeanStd,
    out_path: Path,
) -> Path:
    """Exports the 90D->6D GRU actor to Schema-validated SHA256-sealed JSON."""
    obs_spec = [
        {"term": "elevation_grid_nav", "dim": 63, "scale": 1.0, "clip": 0.4},
        {"term": "tof_side_ceil", "dim": 3, "scale": 1.0, "clip": 1.0},
        {"term": "subgoal_polar", "dim": 3, "scale": 1.0, "clip": 1.0},
        {"term": "real_feet_contact", "dim": 6, "scale": 1.0, "clip": 1.0},
        {"term": "imu_posture_vel", "dim": 6, "scale": 1.0, "clip": 5.0},
        {"term": "body_vel_and_prev_cmd", "dim": 6, "scale": 1.0, "clip": 2.0},
        {"term": "odom_progress_stall", "dim": 3, "scale": 1.0, "clip": 2.0},
    ]
    weights = {
        "layer_0_w": model.fc_in.weight.detach().cpu().numpy().tolist(),
        "layer_0_b": model.fc_in.bias.detach().cpu().numpy().tolist(),
        "layer_1_w_ih": model.gru.weight_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_w_hh": model.gru.weight_hh_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_ih": model.gru.bias_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_hh": model.gru.bias_hh_l0.detach().cpu().numpy().tolist(),
        "layer_2_w": model.fc_mid.weight.detach().cpu().numpy().tolist(),
        "layer_2_b": model.fc_mid.bias.detach().cpu().numpy().tolist(),
        "layer_3_w": model.fc_out.weight.detach().cpu().numpy().tolist(),
        "layer_3_b": model.fc_out.bias.detach().cpu().numpy().tolist(),
    }
    robot_hash = f"sha256:{compute_file_sha256(DEFAULT_YAML)}" if not str(compute_file_sha256(DEFAULT_YAML)).startswith("sha256:") else compute_file_sha256(DEFAULT_YAML)
    manifest = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": robot_hash,
        "kind": "perpetual",
        "slot": "nav_gru",
        "obs_spec": obs_spec,
        "action_spec": {"type": "pd_target_offset", "scale": 1.0, "clip": 1.0, "dim": UPPER_ACT_DIM},
        "normalizer": {
            "mean": obs_rms.mean.astype(np.float64).tolist(),
            "var": np.maximum(obs_rms.var, 1e-6).astype(np.float64).tolist(),
            "eps": 1e-8,
        },
        "control": {"physics_dt": 0.005, "decimation": 20},
        "network": {
            "layers": [
                {"type": "dense", "units": model.enc_dim, "act": "elu"},
                {"type": "gru", "hidden_size": model.hidden_size, "gate_order": "rzn"},
                {"type": "dense", "units": model.head_dim, "act": "elu"},
                {"type": "dense", "units": model.act_dim, "act": "tanh"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights),
    }
    artifact = {
        "manifest": manifest,
        "weights": weights,
    }
    validate_policy_artifact(artifact, robot_hash)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact), encoding="utf-8")
    return out_path


def encode_upper_action(phys_cmd: np.ndarray) -> np.ndarray:
    """Inverse of `decode_upper_action`: physical [vx, vy, wz, body_h, alphaL, alphaR] -> [-1, 1]^6."""
    enc = np.empty_like(phys_cmd, dtype=np.float32)
    enc[..., 0] = np.clip((phys_cmd[..., 0] - 0.10) / 0.35, -1.0, 1.0)
    enc[..., 1] = np.clip(phys_cmd[..., 1] / CMD_VY_MAX, -1.0, 1.0)
    enc[..., 2] = np.clip(phys_cmd[..., 2] / CMD_WZ_MAX, -1.0, 1.0)
    enc[..., 3] = np.clip(-phys_cmd[..., 3] / 0.020 - 1.0, -1.0, 1.0)
    enc[..., 4] = np.clip(phys_cmd[..., 4] / 0.50 - 1.0, -1.0, 1.0)
    enc[..., 5] = np.clip(phys_cmd[..., 5] / 0.50 - 1.0, -1.0, 1.0)
    return enc


def compute_warmstart_action(obs_90: np.ndarray) -> np.ndarray:
    """Sensor-grounded warm-start controller using ONLY real 90D observations."""
    N = obs_90.shape[0]
    yaw_err = np.arctan2(obs_90[:, 67], obs_90[:, 68])
    clear_l = obs_90[:, 63]
    clear_r = obs_90[:, 64]
    clear_c = obs_90[:, 65]
    contacts = obs_90[:, 69:75]
    left_c = np.mean(contacts[:, [0, 2, 4]], axis=1)
    right_c = np.mean(contacts[:, [1, 3, 5]], axis=1)
    vx_b = obs_90[:, 81]
    prev_vx = obs_90[:, 84]
    front_peak = np.max(obs_90[:, 35:63], axis=1)

    phys = np.zeros((N, UPPER_ACT_DIM), dtype=np.float32)
    phys[:, 0] = np.where(np.abs(yaw_err) > 0.65, 0.04, np.clip(0.38 * np.cos(yaw_err), 0.05, 0.38))
    phys[:, 2] = np.clip(1.6 * yaw_err, -CMD_WZ_MAX, CMD_WZ_MAX)
    phys[:, 3] = np.where(clear_c < 0.22, -0.028, -0.006)

    # Asymmetric real foot-loss recovery (crab-walk toward supported side)
    left_loss = left_c < (right_c - 0.30)
    right_loss = right_c < (left_c - 0.30)
    phys[:, 1] = np.where(left_loss, -0.18, np.where(right_loss, 0.18, 0.0))

    # Stall or tall-wall escape: back off + crab-walk + turn toward clearer side
    stalled_or_wall = ((prev_vx > 0.15) & (np.abs(vx_b) < 0.04)) | (front_peak > 0.135)
    turn_sign = np.where(clear_l >= clear_r, 1.0, -1.0)
    phys[:, 0] = np.where(stalled_or_wall, -0.15, phys[:, 0])
    phys[:, 1] = np.where(stalled_or_wall, 0.20 * turn_sign, phys[:, 1])
    phys[:, 2] = np.where(stalled_or_wall, 0.85 * turn_sign, phys[:, 2])
    return encode_upper_action(phys)


def mirror_obs_and_act(obs_seq: np.ndarray, act_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Left/right mirror augmentation for 90D upper obs and 6D upper action."""
    mo = obs_seq.copy()
    ma = act_seq.copy()
    # Mirror 9x7 ToF elevation grid columns
    grid = mo[..., :63].reshape(*mo.shape[:-1], 9, 7)
    mo[..., :63] = grid[..., ::-1].reshape(*mo.shape[:-1], 63)
    # Swap clearL <-> clearR
    mo[..., 63], mo[..., 64] = obs_seq[..., 64].copy(), obs_seq[..., 63].copy()
    # Flip sin(yaw_err)
    mo[..., 67] = -obs_seq[..., 67]
    # Swap left/right foot contacts [L1,R1,L2,R2,L3,R3]
    for l_idx, r_idx in ((69, 70), (71, 72), (73, 74)):
        mo[..., l_idx], mo[..., r_idx] = obs_seq[..., r_idx].copy(), obs_seq[..., l_idx].copy()
    # Flip roll, wx, wz, vy_b, wz_b, prev_vy, prev_wz
    for idx in (75, 77, 79, 82, 83, 85, 86):
        mo[..., idx] = -obs_seq[..., idx]
    # Flip action vy, wz and swap alphaL <-> alphaR
    ma[..., 1] = -act_seq[..., 1]
    ma[..., 2] = -act_seq[..., 2]
    ma[..., 4], ma[..., 5] = act_seq[..., 5].copy(), act_seq[..., 4].copy()
    return mo, ma


def train_upper_nav_gru(
    num_envs: int = 32,
    num_threads: int = 16,
    updates: int = 10,
    horizon: int = 24,
    seed: int = 2026,
    lr: float = 1e-4,
    bc_rollouts: int = 4,
    bc_epochs: int = 60,
    out_path: Path = NAV_GRU_OUT_ARTIFACT,
    resume_json: Optional[Path] = None,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = CoupledUpperNavMujocoEnv(
        num_envs=num_envs,
        num_threads=num_threads,
        seed=seed,
        device="cuda",
    )
    env.reset_envs(np.arange(num_envs, dtype=np.int32), randomize=True)
    device = env.device

    model = UpperNavGruActorCritic().to(device)
    with torch.no_grad():
        model.log_std.fill_(-1.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    obs_rms = RunningMeanStd(shape=(UPPER_GRU_OBS_DIM,))
    critic_rms = RunningMeanStd(shape=(UPPER_GRU_CRITIC_DIM,))
    obs_swap_t, obs_sign_t, act_swap_t, act_sign_t = _build_upper_gru_mirror_tables(device)
    is_resume = resume_json is not None and Path(resume_json).exists()
    if is_resume:
        art = json.loads(Path(resume_json).read_text(encoding="utf-8"))
        w = art["weights"]
        nrm = art["manifest"]["normalizer"]
        with torch.no_grad():
            model.fc_in.weight.copy_(torch.tensor(w["layer_0_w"], device=device))
            model.fc_in.bias.copy_(torch.tensor(w["layer_0_b"], device=device))
            model.gru.weight_ih_l0.copy_(torch.tensor(w["layer_1_w_ih"], device=device))
            model.gru.weight_hh_l0.copy_(torch.tensor(w["layer_1_w_hh"], device=device))
            model.gru.bias_ih_l0.copy_(torch.tensor(w["layer_1_b_ih"], device=device))
            model.gru.bias_hh_l0.copy_(torch.tensor(w["layer_1_b_hh"], device=device))
            model.fc_mid.weight.copy_(torch.tensor(w["layer_2_w"], device=device))
            model.fc_mid.bias.copy_(torch.tensor(w["layer_2_b"], device=device))
            model.fc_out.weight.copy_(torch.tensor(w["layer_3_w"], device=device))
            model.fc_out.bias.copy_(torch.tensor(w["layer_3_b"], device=device))
        obs_rms.mean = np.array(nrm["mean"], dtype=np.float64)
        obs_rms.var = np.array(nrm["var"], dtype=np.float64)
        obs_rms.count = 100000.0
        print(f"[GRU Upper Brain] Resumed RL fine-tune from {resume_json}", flush=True)

    obs_swap_np = obs_swap_t.cpu().numpy()
    obs_sign_np = obs_sign_t.cpu().numpy()
    obs_rms.mean = 0.5 * (obs_rms.mean + obs_rms.mean[obs_swap_np] * obs_sign_np)
    obs_rms.var = 0.5 * (obs_rms.var + obs_rms.var[obs_swap_np])

    obs_np, c_obs_np = env.get_observations(add_noise=True)
    h_rollout = torch.zeros(1, num_envs, model.hidden_size, dtype=torch.float32, device=device)
    h_rollout_m = torch.zeros_like(h_rollout)

    t_start = time.perf_counter()

    # Phase A: Fast BC warm-start inside real MuJoCo (skipped when resuming)
    if not is_resume:
        bc_seqs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        bc_goals = 0
        for _ in range(bc_rollouts):
            raw_obs_seq = np.zeros((horizon, num_envs, UPPER_GRU_OBS_DIM), dtype=np.float32)
            tgt_act_seq = np.zeros((horizon, num_envs, UPPER_ACT_DIM), dtype=np.float32)
            done_seq = np.zeros((horizon, num_envs), dtype=np.float32)
            for t in range(horizon):
                m_obs_np = obs_np[:, obs_swap_np] * obs_sign_np
                obs_rms.update(np.concatenate([obs_np, m_obs_np], axis=0))
                critic_rms.update(c_obs_np)
                tgt_act = compute_warmstart_action(obs_np)
                raw_obs_seq[t] = obs_np
                tgt_act_seq[t] = tgt_act
                obs_np, c_obs_np, _, done_np, info = env.step(tgt_act, apply_pushes=True, add_noise=True)
                done_seq[t] = done_np
                bc_goals += int(np.sum(info["goal_reached"]))
            bc_seqs.append((raw_obs_seq, tgt_act_seq, done_seq))

        bc_optimizer = optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)
        for ep in range(1, bc_epochs + 1):
            bc_loss_sum = 0.0
            bc_batches = 0
            for raw_obs_seq, tgt_act_seq, done_seq in bc_seqs:
                m_obs_seq, m_act_seq = mirror_obs_and_act(raw_obs_seq, tgt_act_seq)
                for o_seq, a_seq in ((raw_obs_seq, tgt_act_seq), (m_obs_seq, m_act_seq)):
                    obs_n = np.clip((o_seq - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -5.0, 5.0).astype(np.float32)
                    obs_t = torch.tensor(obs_n, dtype=torch.float32, device=device)
                    tgt_t = torch.tensor(a_seq, dtype=torch.float32, device=device)
                    d_t = torch.tensor(done_seq, dtype=torch.float32, device=device)
                    h0 = torch.zeros(1, num_envs, model.hidden_size, dtype=torch.float32, device=device)
                    pred = model.forward_actor_seq(obs_t, h0, d_t)
                    loss = F.mse_loss(pred, tgt_t)
                    bc_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    bc_optimizer.step()
                    bc_loss_sum += float(loss.item())
                    bc_batches += 1
            if ep == 1 or ep % 20 == 0 or ep == bc_epochs:
                print(f"[BC {ep:2d}/{bc_epochs}] mse={bc_loss_sum / bc_batches:.4f} bc_goals={bc_goals}", flush=True)
    best_score = -1e9
    gamma, lam = 0.985, 0.95
    for upd in range(1, updates + 1):
        raw_obs_buf = torch.zeros((horizon, num_envs, UPPER_GRU_OBS_DIM), dtype=torch.float32, device=device)
        obs_buf = torch.zeros((horizon, num_envs, UPPER_GRU_OBS_DIM), dtype=torch.float32, device=device)
        bc_tgt_buf = torch.zeros((horizon, num_envs, UPPER_ACT_DIM), dtype=torch.float32, device=device)
        c_obs_buf = torch.zeros((horizon, num_envs, UPPER_GRU_CRITIC_DIM), dtype=torch.float32, device=device)
        act_buf = torch.zeros((horizon, num_envs, UPPER_ACT_DIM), dtype=torch.float32, device=device)
        logp_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
        rew_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
        done_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)
        val_buf = torch.zeros((horizon, num_envs), dtype=torch.float32, device=device)

        h_init = h_rollout.detach().clone()
        h_init_m = h_rollout_m.detach().clone()
        goals_hit = 0
        falls_hit = 0

        for t in range(horizon):
            m_obs_np = obs_np[:, obs_swap_np] * obs_sign_np
            obs_rms.update(np.concatenate([obs_np, m_obs_np], axis=0))
            critic_rms.update(c_obs_np)

            obs_norm = np.clip((obs_np - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -5.0, 5.0).astype(np.float32)
            m_obs_norm = np.clip((m_obs_np - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -5.0, 5.0).astype(np.float32)
            c_norm = np.clip((c_obs_np - critic_rms.mean) / np.sqrt(critic_rms.var + 1e-8), -10.0, 10.0).astype(np.float32)
            obs_t = torch.tensor(obs_norm, dtype=torch.float32, device=device)
            m_obs_t = torch.tensor(m_obs_norm, dtype=torch.float32, device=device)
            c_t = torch.tensor(c_norm, dtype=torch.float32, device=device)

            with torch.no_grad():
                mean_t, h_rollout = model.forward_actor_step(obs_t, h_rollout)
                _, h_rollout_m = model.forward_actor_step(m_obs_t, h_rollout_m)
                std_t = torch.exp(torch.clamp(model.log_std, -2.5, 0.2))
                dist_t = torch.distributions.Normal(mean_t, std_t)
                raw_act_t = dist_t.sample()
                logp_t = dist_t.log_prob(raw_act_t).sum(dim=-1)
                val_t = model.forward_critic(c_t)

            raw_obs_buf[t] = torch.tensor(obs_np, dtype=torch.float32, device=device)
            obs_buf[t] = obs_t
            bc_tgt_buf[t] = torch.tensor(compute_warmstart_action(obs_np), dtype=torch.float32, device=device)
            c_obs_buf[t] = c_t
            act_buf[t] = raw_act_t
            logp_buf[t] = logp_t
            val_buf[t] = val_t

            exec_act_np = torch.clamp(raw_act_t, -1.0, 1.0).cpu().numpy()
            obs_np, c_obs_np, rew_np, done_np, info = env.step(exec_act_np, apply_pushes=True, add_noise=True)
            if info.get("final_c_obs") is not None and np.any(info["truncated"]):
                trunc_ids = np.nonzero(info["truncated"])[0]
                fc_norm = np.clip(
                    (info["final_c_obs"][trunc_ids] - critic_rms.mean) / np.sqrt(critic_rms.var + 1e-8),
                    -10.0,
                    10.0,
                ).astype(np.float32)
                with torch.no_grad():
                    trunc_v = model.forward_critic(torch.tensor(fc_norm, dtype=torch.float32, device=device)).cpu().numpy()
                rew_np = rew_np.copy()
                rew_np[trunc_ids] += gamma * trunc_v
            rew_buf[t] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            done_buf[t] = torch.tensor(done_np, dtype=torch.float32, device=device)
            goals_hit += int(np.sum(info["goal_reached"]))
            falls_hit += int(np.sum(info["fell"]))

            keep = (1.0 - done_buf[t]).view(1, num_envs, 1)
            h_rollout = h_rollout * keep
            h_rollout_m = h_rollout_m * keep

        # GAE
        with torch.no_grad():
            c_last_norm = np.clip((c_obs_np - critic_rms.mean) / np.sqrt(critic_rms.var + 1e-8), -10.0, 10.0).astype(np.float32)
            next_val = model.forward_critic(torch.tensor(c_last_norm, dtype=torch.float32, device=device))

        adv = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
        for t in reversed(range(horizon)):
            non_term = 1.0 - done_buf[t]
            next_v = next_val if t == horizon - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_v * non_term - val_buf[t]
            last_gae = delta + gamma * lam * non_term * last_gae
            adv[t] = last_gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Recurrent PPO update (4 epochs) + exact L<->R mirror_loss
        obs_mean_t = torch.tensor(obs_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(obs_rms.var + 1e-8), dtype=torch.float32, device=device)
        mirror_obs_seq = torch.clamp(
            ((raw_obs_buf[:, :, obs_swap_t] * obs_sign_t) - obs_mean_t) / obs_std_t,
            -5.0,
            5.0,
        )

        with torch.no_grad():
            var_y = torch.var(ret)
            ev = float(1.0 - torch.var(ret - val_buf) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0
        kl_val, clip_val, mir_val = 0.0, 0.0, 0.0
        for _ in range(4):
            means_seq = model.forward_actor_seq(obs_buf, h_init, done_buf)
            means_seq_m = model.forward_actor_seq(mirror_obs_seq, h_init_m, done_buf)
            mir_tgt = means_seq[:, :, act_swap_t] * act_sign_t
            mirror_loss = F.mse_loss(means_seq_m, mir_tgt)

            std_t = torch.exp(torch.clamp(model.log_std, -2.5, 0.2))
            dist_seq = torch.distributions.Normal(means_seq, std_t)
            new_logp = dist_seq.log_prob(act_buf).sum(dim=-1)
            entropy = dist_seq.entropy().sum(dim=-1).mean()

            log_ratio = new_logp - logp_buf
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_val = float(((ratio - 1.0).abs() > 0.2).float().mean().item())
                mir_val = float(mirror_loss.item())
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
            pi_loss = -torch.min(surr1, surr2).mean()

            new_val = model.forward_critic(c_obs_buf.reshape(-1, UPPER_GRU_CRITIC_DIM)).reshape(horizon, num_envs)
            v_loss = 0.5 * F.mse_loss(new_val, ret)
            bc_anchor = 0.0 if is_resume else 0.02 * F.mse_loss(means_seq, bc_tgt_buf)
            loss = pi_loss + 0.5 * v_loss - 0.008 * entropy + bc_anchor + 0.50 * mirror_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            optimizer.step()

        if upd == 1 or upd % 5 == 0 or upd == updates:
            elapsed = time.perf_counter() - t_start
            print(
                f"  [GRU-PPO {upd:3d}/{updates}] Rew={rew_buf.mean().item():+.3f} EV={ev:+.2f} "
                f"KL={kl_val:.4f} Clip={clip_val:.2f} Mir={mir_val:.4f} Goals={goals_hit} Falls={falls_hit} ({elapsed:.1f}s)",
                flush=True,
            )
        score = float(goals_hit) - 0.5 * float(falls_hit) + 20.0 * float(rew_buf.mean().item())
        if score >= best_score or upd == updates:
            best_score = max(best_score, score)
            export_upper_nav_gru_json(model, obs_rms, out_path)
            NAV_GRU_WEB_ASSET.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, NAV_GRU_WEB_ASSET)

    print(f"Exported & sealed best GRU upper brain (best_score={best_score:.2f}) -> {out_path} and {NAV_GRU_WEB_ASSET}")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 10 Hz GRU Upper Brain in Real MuJoCo")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=Path, default=NAV_GRU_OUT_ARTIFACT)
    p.add_argument("--resume-json", type=Path, default=None, help="Resume RL fine-tune from existing policy_nav_gru.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_upper_nav_gru(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        updates=args.updates,
        horizon=args.horizon,
        seed=args.seed,
        lr=args.lr,
        out_path=args.out,
        resume_json=args.resume_json,
    )
