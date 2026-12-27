"""  """"""
1:1 Uretim CAD Hexapod (204mm, 1.88kg, 54/70/92mm bacak, 18x STS3215) Saf PPO + Mirror Egitim Motoru
---------------------------------------------------------------------------------------------------
Tek gercek 1:1 CAD modeli (`model_cad_compact.xml` + `robot_cad_compact.yaml`) uzerinde:
  - Unified 132D PPO (Walk + High-Step Climb + Low Prowl + Threat Stance + Corridor Squeeze)
  - 132D Pure PPO Self-Righting (Ters Dusme & Kalkma Kurtarma)
  - 20 CPU Thread C++ OpenMP `mujoco.rollout` + CUDA Batched PPO + Morfolojik Ayna Kaybi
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

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.types import ObsTermSpec
from packages.core.validator import compute_dict_sha256, compute_file_sha256, load_robot_spec

CAD_ASSETS_DIR = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad"
DEFAULT_XML = CAD_ASSETS_DIR / "model_cad_compact.xml"
DEFAULT_YAML = CAD_ASSETS_DIR / "robot_cad_compact.yaml"

HEXAPOD_CAD_OBS_SPEC: List[ObsTermSpec] = [
    ObsTermSpec(term="base_ang_vel", dim=3, scale=0.25, clip=5.0),
    ObsTermSpec(term="projected_gravity", dim=3),
    ObsTermSpec(term="command_vel", dim=3),
    ObsTermSpec(term="command_pose", dim=4),
    ObsTermSpec(term="joint_pos_rel", dim=18),
    ObsTermSpec(term="joint_vel", dim=18, scale=0.05),
    ObsTermSpec(term="last_action", dim=18),
    ObsTermSpec(
        term="gait_phase",
        dim=2,
        real_sensor={"type": "software_clock", "frequency_hz": 1.85},
    ),
    ObsTermSpec(
        term="elevation_grid",
        dim=63,
        scale=2.0,
        clip=2.0,
        real_sensor={"type": "tof_multizone_vl53l5cx", "grid": [9, 7], "fov_deg": 65},
    ),
]

# Tum 6 bacak local yaw_link cercevesinde (+Z yaw, +Y hip/knee) tamamen simetrik oldugu icin:
# Sol <-> Sag aynalamada sadece yaw (-1), hip/knee (+1) kalir!
_LEG_SWAP_IDX = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 15, 16, 17, 12, 13, 14]
_CAD_MIRROR_SIGNS = [
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
]


def euler_to_quat(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.stack([w, x, y, z], axis=-1)


def build_cad_rollout_model(xml_path: Path, add_obstacles: bool = True) -> mujoco.MjModel:
    xml_text = xml_path.read_text(encoding="utf-8")
    if add_obstacles:
        obstacles_xml = """
    <!-- 1:1 CAD Dar Koridor (40cm ic genislik) & 28cm Merdiven / 62mm Yuksek Basamak / Enkaz Parkuru -->
    <geom name="squeeze_wall_l" type="box" pos="-1.15 0.230 0.11" size="0.70 0.03 0.11" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <geom name="squeeze_wall_r" type="box" pos="-1.15 -0.230 0.11" size="0.70 0.03 0.11" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <geom name="mini_stair_up_1" type="box" pos="3.08 0.00 0.0120" size="0.14 0.45 0.0120" rgba="0.38 0.40 0.43 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_2" type="box" pos="3.34 0.00 0.0240" size="0.14 0.45 0.0240" rgba="0.40 0.42 0.45 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_3" type="box" pos="3.60 0.00 0.0360" size="0.14 0.45 0.0360" rgba="0.42 0.44 0.47 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_1"     type="box" pos="3.92 0.00 0.0480" size="0.18 0.45 0.0480" rgba="0.45 0.47 0.50 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_2"     type="box" pos="4.36 0.00 0.0480" size="0.18 0.45 0.0480" rgba="0.45 0.47 0.50 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_1" type="box" pos="4.68 0.00 0.0360" size="0.14 0.45 0.0360" rgba="0.42 0.44 0.47 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_2" type="box" pos="4.94 0.00 0.0240" size="0.14 0.45 0.0240" rgba="0.40 0.42 0.45 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_3" type="box" pos="5.20 0.00 0.0120" size="0.14 0.45 0.0120" rgba="0.38 0.40 0.43 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_block_1" type="box" pos="1.25 0.08 0.014" size="0.14 0.16 0.014" euler="0.06 -0.04 0.20" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_block_2" type="box" pos="1.65 -0.06 0.018" size="0.15 0.18 0.018" euler="-0.05 0.06 -0.15" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mantle_step_45mm" type="box" pos="5.30 0.00 0.0225" size="0.22 0.45 0.0225" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mantle_step_62mm" type="box" pos="6.25 0.00 0.0310" size="0.24 0.45 0.0310" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
  </worldbody>"""
        xml_text = xml_text.replace("</worldbody>", obstacles_xml)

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
  </sensor>
</mujoco>"""
    xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text)


class BatchedCadHexapodEnv:
    """1:1 CAD Hexapod (1.88 kg, 54/70/92 mm, +Y radial hip/knee) paralel rollout ortami."""

    def __init__(
        self,
        xml_path: Path = DEFAULT_XML,
        yaml_path: Path = DEFAULT_YAML,
        num_envs: int = 512,
        num_threads: int = 20,
        task_mode: str = "unified",  # 'unified' or 'righting'
    ):
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.task_mode = task_mode
        self.robot_spec = load_robot_spec(yaml_path)
        self.num_dof = 18

        self.model = build_cad_rollout_model(xml_path, add_obstacles=(task_mode == "unified"))
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)
        self.q_min = np.array([j.limit[0] for j in self.robot_spec.joints], dtype=np.float64)
        self.q_max = np.array([j.limit[1] for j in self.robot_spec.joints], dtype=np.float64)
        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)
        if np.any(self.model.actuator_ctrllimited):
            self.ctrl_min = np.where(self.model.actuator_ctrllimited, self.model.actuator_ctrlrange[:, 0], -4.2)
            self.ctrl_max = np.where(self.model.actuator_ctrllimited, self.model.actuator_ctrlrange[:, 1], 4.2)
        else:
            self.ctrl_min = np.full(self.num_dof, -4.2, dtype=np.float64)
            self.ctrl_max = np.full(self.num_dof, 4.2, dtype=np.float64)

        # Tripod: A=(L1:0, R2:3, L3:4), B=(R1:1, L2:2, R3:5)
        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)
        # model_cad_compact.xml icinde tum bacaklar lokal +Y hip/knee eksenine sahiptir!
        self.up_sign_hip = -1.0  # negatif hip bacagi kaldirir
        self.fwd_yaw_sign = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        self.lat_yaw_sign = np.array([1.0, 1.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float64)
        self.lat_knee_sign = np.array([0.0, 0.0, -1.0, 1.0, 0.0, 0.0], dtype=np.float64)

        slabs_list = []
        wall_list = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if self.model.geom_contype[gid] <= 0 or gname == "floor":
                continue
            gx, gy, gz_pos = self.model.geom_pos[gid]
            hx, hy, hz = self.model.geom_size[gid]
            qw, qx, qy, qz = self.model.geom_quat[gid]
            gyaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if gname.startswith("squeeze_wall_"):
                wall_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
            elif gname.startswith(("mini_", "rubble_", "mantle_")):
                slabs_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
        self.rubble_slabs = np.array(slabs_list, dtype=np.float64) if slabs_list else np.zeros((0, 6), dtype=np.float64)
        self.wall_slabs = np.array(wall_list, dtype=np.float64) if wall_list else np.zeros((0, 6), dtype=np.float64)

        grid_x, grid_y = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = grid_x.reshape(-1)
        self.grid_local_y = grid_y.reshape(-1)
        self.rng = np.random.default_rng(101 if task_mode == "unified" else 202)

        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(num_envs, dtype=np.float64)
        self.step_counts = np.zeros(num_envs, dtype=np.int32)
        self.max_ep_steps = 150 if task_mode == "righting" else 300

        # [vx, vy, wz, body_h, body_pitch, body_roll, postureMode]
        self.commands = np.zeros((num_envs, 7), dtype=np.float32)
        self.squeeze_alpha = np.zeros((num_envs, 2), dtype=np.float32)
        self.last_truncated = np.zeros(num_envs, dtype=bool)
        self.last_pre_reset_c_obs: np.ndarray | None = None
        self.prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.prev_prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((num_envs, 6), dtype=bool)
        self.last_vx_b = 0.0
        self.last_clearance = 0.0
        self.last_righted_rate = 0.0

        self.vin_nom = np.full(num_envs, 12.0, dtype=np.float64)
        self.vin_drop_gain = np.full(num_envs, 0.012, dtype=np.float64)
        self.kp_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((num_envs, 18), dtype=np.float64)
        self.action_scale = 2.40 if task_mode == "righting" else 0.75

        # 1:1 CAD Analitik 3D IK sabitleri (hexapod_cad_compact.json ile birebir eslesir)
        self.cad_coxa = 0.054
        self.cad_femur = 0.070
        self.cad_tibia = 0.092
        self.cad_foot_r = 0.0105
        self.cad_stand_h = 0.058707
        self.cad_r_nom = 0.147827
        self.cad_yaw_x = np.array([0.064, 0.064, 0.0, 0.0, -0.064, -0.064], dtype=np.float64)
        self.cad_yaw_y = np.array([0.0465, -0.0465, 0.049, -0.049, 0.0465, -0.0465], dtype=np.float64)
        self.cad_base_yaw = np.array([0.418879, -0.418879, 1.570796, -1.570796, 2.722714, -2.722714], dtype=np.float64)
        self.cad_side_sign = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        self.cad_is_corner = np.array([True, True, False, False, True, True], dtype=bool)
        self.cad_cos_by = np.cos(self.cad_base_yaw)
        self.cad_sin_by = np.sin(self.cad_base_yaw)
        self._ik_rear_mask = (self.grid_local_x <= 0.0) & (np.abs(self.grid_local_y) <= 0.12)
        self._ik_front_mask = (self.grid_local_x >= -0.02) & (np.abs(self.grid_local_y) <= 0.14)

        self.reset_envs(np.arange(num_envs))

    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z_out = np.zeros_like(x, dtype=np.float64)
        for cx, cy, hx, hy, top_z, yaw in self.rubble_slabs:
            dx = x - cx
            dy = y - cy
            c, sn = math.cos(yaw), math.sin(yaw)
            lx = c * dx + sn * dy
            ly = -sn * dx + c * dy
            inside = (np.abs(lx) <= hx + 0.02) & (np.abs(ly) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def get_grid_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z_out = self.get_terrain_z(x, y)
        for cx, cy, hx, hy, top_z, _ in self.wall_slabs:
            inside = (np.abs(x - cx) <= hx + 0.02) & (np.abs(y - cy) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def sample_commands(self, env_ids: np.ndarray) -> None:
        n = len(env_ids)
        cmds = np.zeros((n, 7), dtype=np.float32)
        sqz = np.zeros((n, 2), dtype=np.float32)
        if self.task_mode == "righting":
            cmds[:, 0] = 0.05
            cmds[:, 6] = 3.0
            self.commands[env_ids] = cmds
            self.squeeze_alpha[env_ids] = sqz
            return

        u = self.rng.random(n)
        for k in range(n):
            p = u[k]
            if p < 0.06:
                pass  # Zero command stand
            elif p < 0.28:
                # Turn in place
                cmds[k, 2] = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.40, 1.40))
            elif p < 0.56:
                # Forward / reverse walk & climb
                cmds[k, 0] = float(self.rng.uniform(-0.26, 0.42))
                if self.rng.random() < 0.28:
                    cmds[k, 0] = float(self.rng.uniform(0.20, 0.38))
                    cmds[k, 3] = 0.06
                    cmds[k, 6] = 4.0  # climb mode
            elif p < 0.63:
                # Lateral strafe
                cmds[k, 1] = float(self.rng.uniform(-0.26, 0.26))
            elif p < 0.70:
                # Prowl (alcak profil surunme - katli bacakla hizli suzulme)
                cmds[k, 0] = float(self.rng.uniform(0.18, 0.34))
                cmds[k, 3] = -0.02
                cmds[k, 6] = 1.0
            elif p < 0.76:
                # Threat (arka 4 ayakta yuksek durus + on 2 bacak havada tehdit)
                cmds[k, 6] = 2.0
            else:
                # Combined omnidirectional + corridor squeeze (24% of envs)
                cmds[k, 0] = float(self.rng.uniform(0.16, 0.36))
                cmds[k, 1] = float(self.rng.uniform(-0.14, 0.14))
                cmds[k, 2] = float(self.rng.uniform(-0.90, 0.90))
                cmds[k, 3] = -0.02
                sqz[k, 0] = float(self.rng.uniform(0.7, 1.0))
                sqz[k, 1] = float(self.rng.uniform(0.7, 1.0))
        self.commands[env_ids] = cmds
        self.squeeze_alpha[env_ids] = sqz

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        n = len(env_ids)
        if n == 0:
            return

        st = np.zeros((n, self.state_size), dtype=np.float64)
        if self.task_mode == "righting":
            st[:, 1] = self.rng.uniform(-0.5, 0.5, size=n)
            st[:, 2] = self.rng.uniform(-0.5, 0.5, size=n)
            st[:, 3] = self.rng.uniform(0.055, 0.095, size=n)
            roll = self.rng.choice([-1.0, 1.0], size=n) * np.where(
                self.rng.random(n) < 0.45,
                self.rng.uniform(1.25, 2.35, size=n),
                self.rng.uniform(2.35, math.pi, size=n),
            )
            pitch = self.rng.uniform(-0.6, 0.6, size=n)
            yaw = self.rng.uniform(-math.pi, math.pi, size=n)
            st[:, 4:8] = euler_to_quat(roll, pitch, yaw)
            st[:, 8:26] = self.default_pose[None, :] + self.rng.uniform(-0.35, 0.35, size=(n, 18))
            st[:, 26:29] = self.rng.uniform(-0.15, 0.15, size=(n, 3))
        else:
            if randomize:
                zone_u = self.rng.random(n)
                sx = np.where(
                    zone_u < 0.18,
                    self.rng.uniform(-1.70, -0.75, size=n),
                    np.where(
                        zone_u < 0.44,
                        self.rng.uniform(-0.30, 0.45, size=n),
                        np.where(
                            zone_u < 0.68,
                            self.rng.uniform(0.95, 2.00, size=n),
                            np.where(
                                zone_u < 0.88,
                                self.rng.uniform(2.75, 4.45, size=n),
                                self.rng.uniform(5.15, 6.25, size=n),
                            ),
                        ),
                    ),
                )
                sy = np.where(zone_u < 0.18, self.rng.uniform(-0.02, 0.02, size=n), self.rng.uniform(-0.22, 0.22, size=n))
                gz = np.maximum.reduce([
                    self.get_terrain_z(sx + dx, sy + dy)
                    for dx in (-0.18, 0.0, 0.18)
                    for dy in (-0.16, 0.0, 0.16)
                ])
                st[:, 1] = sx
                st[:, 2] = sy
                st[:, 3] = gz + 0.062 + self.rng.uniform(-0.002, 0.004, size=n)
                yaw0 = np.where(zone_u < 0.18, 0.0, self.rng.uniform(-math.pi, math.pi, size=n))
                st[:, 4:8] = euler_to_quat(np.zeros(n), np.zeros(n), yaw0)
            else:
                st[:, 3] = 0.061
                st[:, 4] = 1.0
            noise_q = self.rng.uniform(-0.03, 0.03, size=(n, 18)) if randomize else 0.0
            st[:, 8:26] = self.default_pose[None, :] + noise_q

        self.states[env_ids] = st
        self.sim_time[env_ids] = (
            self.rng.uniform(0.0, 0.15, size=n)
            if (randomize and self.task_mode == "righting")
            else (self.rng.uniform(0.0, 0.54, size=n) if randomize else 0.0)
        )
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True

        if randomize:
            self.vin_nom[env_ids] = self.rng.uniform(10.5, 12.8, size=n)
            self.vin_drop_gain[env_ids] = self.rng.uniform(0.008, 0.018, size=n)
            self.kp_scale[env_ids] = self.rng.uniform(0.88, 1.12, size=(n, 18))
            self.kd_scale[env_ids] = self.rng.uniform(0.88, 1.12, size=(n, 18))
            self.encoder_bias[env_ids] = self.rng.uniform(-0.015, 0.015, size=(n, 18))

        self.sample_commands(env_ids)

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
        clock_hz = 0.45 if self.task_mode == "righting" else 1.85
        phase_angle = 2.0 * math.pi * clock_hz * self.sim_time
        force_clock = self.task_mode == "righting"
        sin_p = np.where((cmd_mag < 0.03) & (~force_clock), 0.0, np.sin(phase_angle)).astype(np.float32)
        cos_p = np.where((cmd_mag < 0.03) & (~force_clock), 1.0, np.cos(phase_angle)).astype(np.float32)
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

        critic_priv = np.concatenate(
            [base_lin_vel, self.prev_contacts.astype(np.float32), self.foot_air_times],
            axis=-1,
        )
        critic_obs = np.concatenate([actor_obs, critic_priv], axis=-1)
        return actor_obs, critic_obs

    @staticmethod
    def solve_leg_ik_batched(
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
        coxa: float = 0.054,
        femur: float = 0.070,
        tibia: float = 0.092,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vektorize 1:1 CAD analitik 3D IK cozucu (cad_gait.ts solveLegIK ile birebir)."""
        yaw = np.clip(np.arctan2(py, np.maximum(0.02, px)), -0.55, 0.55)
        r_horiz = np.maximum(0.015, np.hypot(px, py) - coxa)
        min_reach = abs(tibia - femur) + 0.008
        max_reach = femur + tibia - 0.006
        dist = np.clip(np.hypot(r_horiz, pz), min_reach, max_reach)

        alpha = np.arctan2(pz, r_horiz)
        cos_phi = np.clip((femur * femur + dist * dist - tibia * tibia) / (2.0 * femur * dist), -1.0, 1.0)
        phi = np.arccos(cos_phi)
        hip = np.clip(-(alpha + phi), -1.45, -0.15)

        cos_psi = np.clip((femur * femur + tibia * tibia - dist * dist) / (2.0 * femur * tibia), -1.0, 1.0)
        psi = np.arccos(cos_psi)
        knee = np.clip(math.pi - psi, 0.95, 2.35)
        return yaw, hip, knee

    def compute_cad_reference_action(self) -> np.ndarray:
        """model_cad_compact.xml icin 3D Analitik IK tabanli optimal yuruyus, ToF sıkısma & basamak tirmanma referansi."""
        N = self.num_envs
        if self.task_mode == "righting":
            qpos = self.states[:, 1:26]
            w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
            gz = -(w * w - x * x - y * y + z * z)
            kfs = np.array(
                [
                    [0.932, 0.992, 0.848, 0.742, -0.442, 0.933, 0.856, 0.069, -0.196, -0.781, 0.181, 0.401, -0.192, -0.188, 0.147, -0.944, 0.916, -0.420],
                    [-0.718, -0.989, 0.714, 0.726, -0.809, -0.696, -0.104, -0.629, 0.472, -0.884, 0.099, -0.234, -0.070, -0.150, -0.694, -0.559, -0.870, -0.769],
                    [0.956, -0.440, -0.386, -0.746, 0.510, 0.848, 0.580, 0.225, 0.626, -0.192, 0.719, 0.597, -0.997, -0.024, -0.471, -0.828, 0.692, -0.984],
                ],
                dtype=np.float32,
            )
            cyc = self.sim_time % 2.2222
            ph = np.where(cyc < 0.70, 0, np.where(cyc < 1.40, 1, 2))
            act = kfs[ph].copy()
            upright = gz < -0.72
            act[upright] = 0.0
            return act

        qpos = self.states[:, 1:26]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy_b, sy_b = np.cos(yaw), np.sin(yaw)

        # 9x7 ToF algidan on basamak yuksekligini hesapla (MIN arka destek ile arka ayaklar cikana kadar basamak algisi korunur)
        gx_w = qpos[:, 0:1] + cy_b[:, None] * self.grid_local_x[None, :] - sy_b[:, None] * self.grid_local_y[None, :]
        gy_w = qpos[:, 1:2] + sy_b[:, None] * self.grid_local_x[None, :] + cy_b[:, None] * self.grid_local_y[None, :]
        grid_z = self.get_terrain_z(gx_w, gy_w)
        support_z = np.min(grid_z[:, self._ik_rear_mask], axis=-1)
        front_step_z = np.max(grid_z[:, self._ik_front_mask], axis=-1) - support_z

        vx = np.clip(self.commands[:, 0], -0.40, 0.42)
        vy = np.clip(self.commands[:, 1], -0.28, 0.28)
        wz = np.clip(self.commands[:, 2], -1.50, 1.50)
        mode = self.commands[:, 6]
        is_prowl = (mode > 0.5) & (mode < 1.5)
        is_threat = (mode > 1.5) & (mode < 2.5)
        is_climb_cmd = mode > 3.5

        alpha_l = np.clip(self.squeeze_alpha[:, 0:1], 0.0, 1.0)
        alpha_r = np.clip(self.squeeze_alpha[:, 1:2], 0.0, 1.0)
        max_alpha = np.maximum(alpha_l[:, 0], alpha_r[:, 0])
        alpha_leg = np.concatenate([alpha_l, alpha_r, alpha_l, alpha_r, alpha_l, alpha_r], axis=1)
        alpha_leg = np.maximum(alpha_leg, np.where(is_prowl, 0.65, 0.0)[:, None])

        climbable_step_z = np.where((front_step_z >= 0.018) & (front_step_z <= 0.125) & (vx > 0.03), front_step_z, 0.0)
        climbable_step_z = np.where(is_climb_cmd & (vx > 0.03), np.maximum(climbable_step_z, 0.055), climbable_step_z)
        is_climb = is_climb_cmd | (climbable_step_z > 0.018)

        stand_z = np.where(
            is_prowl,
            self.cad_stand_h * 0.80,
            np.where(
                is_climb,
                np.maximum(0.080, self.cad_stand_h + np.minimum(0.024, np.maximum(climbable_step_z, 0.045) * 0.38)),
                np.clip(self.cad_stand_h + 0.011 * max_alpha - 0.012 * np.clip(-self.commands[:, 3] / 0.04, 0.0, 1.0), 0.045, 0.072),
            ),
        )
        step_height = np.where(is_climb, 0.058, np.where(is_prowl, 0.026, 0.042))
        cmd_active = np.maximum(np.maximum(np.abs(vx), np.abs(vy)), np.abs(wz)) >= 0.03
        stride_half_dur = 0.34 / 1.85

        v_mag = np.hypot(vx, vy)
        dir_lx = np.where(v_mag > 0.02, vx / np.maximum(v_mag, 1e-6), 1.0)
        dir_ly = np.where(v_mag > 0.02, vy / np.maximum(v_mag, 1e-6), 0.0)
        dir_wx = cy_b * dir_lx - sy_b * dir_ly
        dir_wy = sy_b * dir_lx + cy_b * dir_ly

        r_target = self.cad_r_nom * (1.0 - 0.34 * alpha_leg)
        nom_x = self.cad_yaw_x[None, :] + r_target * self.cad_cos_by[None, :]
        nom_y = self.cad_yaw_y[None, :] + r_target * self.cad_sin_by[None, :]
        nom_y = np.where(self.cad_is_corner[None, :], nom_y - self.cad_side_sign[None, :] * 0.018 * alpha_leg, nom_y)

        wx_nom = qpos[:, 0:1] + cy_b[:, None] * nom_x - sy_b[:, None] * nom_y
        wy_nom = qpos[:, 1:2] + sy_b[:, None] * nom_x + cy_b[:, None] * nom_y

        def sample_step_only(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
            raw_z = self.get_terrain_z(qx, qy)
            return np.where(raw_z - support_z[:, None] <= 0.122, raw_z, support_z[:, None])

        z_a1 = sample_step_only(wx_nom + dir_wx[:, None] * 0.07, wy_nom + dir_wy[:, None] * 0.07)
        z_a2 = sample_step_only(wx_nom + dir_wx[:, None] * 0.13, wy_nom + dir_wy[:, None] * 0.13)
        ahead_rise = np.maximum(z_a1, z_a2) - support_z[:, None]
        step_lift_mult = np.array([[1.15, 1.15, 0.95, 0.95, 0.85, 0.85]])
        leg_step_up = np.maximum(
            climbable_step_z[:, None] * step_lift_mult,
            np.where((ahead_rise >= 0.014) & (ahead_rise <= 0.122) & cmd_active[:, None], ahead_rise * 1.18, 0.0),
        )

        leg_phase = (self.sim_time[:, None] * 1.85 + self.leg_phase_offsets[None, :]) % 1.0
        in_swing = leg_phase >= 0.5
        u_st = leg_phase / 0.5
        u_sw = (leg_phase - 0.5) / 0.5
        sin_sw = np.sin(u_sw * math.pi)

        stride_alpha = np.where(in_swing, np.cos(u_sw * math.pi), -1.0 + 2.0 * u_st)
        stride_alpha = np.where(cmd_active[:, None], stride_alpha, 0.0)
        lift_z = np.where(in_swing, (step_height[:, None] + leg_step_up) * sin_sw, -0.002 * np.sin(u_st * math.pi))
        lift_z = np.where(cmd_active[:, None], lift_z, 0.0)
        extra_fwd_mult = np.array([[0.018, 0.018, 0.012, 0.012, 0.012, 0.012]])
        extra_fwd_x = np.where(in_swing & cmd_active[:, None] & (leg_step_up > 0.018), extra_fwd_mult * sin_sw, 0.0)

        v_foot_x = vx[:, None] - wz[:, None] * nom_y
        v_foot_y = vy[:, None] + wz[:, None] * nom_x
        off_x = -stride_alpha * v_foot_x * stride_half_dur + extra_fwd_x
        off_y = -stride_alpha * v_foot_y * stride_half_dur

        # 8 cm kopru boslugu uzerine basmayi onle: karsi platforma uzan veya geri kenara bas
        plan_x = nom_x + off_x
        plan_y = nom_y + off_y
        wx_foot = qpos[:, 0:1] + cy_b[:, None] * plan_x - sy_b[:, None] * plan_y
        wy_foot = qpos[:, 1:2] + sy_b[:, None] * plan_x + cy_b[:, None] * plan_y
        z_foot = self.get_terrain_z(wx_foot, wy_foot)
        in_gap = cmd_active[:, None] & (z_foot < support_z[:, None] - 0.030)
        if np.any(in_gap):
            z_far = self.get_terrain_z(wx_foot + dir_wx[:, None] * 0.055, wy_foot + dir_wy[:, None] * 0.055)
            z_near = self.get_terrain_z(wx_foot - dir_wx[:, None] * 0.045, wy_foot - dir_wy[:, None] * 0.045)
            can_far = in_gap & (z_far >= support_z[:, None] - 0.020)
            can_near = in_gap & (~can_far) & (z_near >= support_z[:, None] - 0.020)
            off_x = off_x + np.where(can_far, dir_lx[:, None] * 0.055, np.where(can_near, -dir_lx[:, None] * 0.045, 0.0))
            off_y = off_y + np.where(can_far, dir_ly[:, None] * 0.055, np.where(can_near, -dir_ly[:, None] * 0.045, 0.0))
            lift_z = lift_z + np.where(can_far & in_swing, 0.020 * sin_sw, 0.0)

        imu_dz = np.clip(nom_x * np.sin(pitch)[:, None] * 0.45 - nom_y * np.sin(roll)[:, None] * 0.45, -0.018, 0.018)
        threat_tilt = np.where(is_threat[:, None], -nom_x * 0.14, 0.0)

        fx_torso = nom_x + off_x
        fy_torso = nom_y + off_y
        fz_torso = -stand_z[:, None] + lift_z + imu_dz + threat_tilt + self.cad_foot_r

        dx = fx_torso - self.cad_yaw_x[None, :]
        dy = fy_torso - self.cad_yaw_y[None, :]
        px = dx * self.cad_cos_by[None, :] + dy * self.cad_sin_by[None, :]
        py = -dx * self.cad_sin_by[None, :] + dy * self.cad_cos_by[None, :]

        y_ik, h_ik, k_ik = self.solve_leg_ik_batched(px, py, fz_torso, self.cad_coxa, self.cad_femur, self.cad_tibia)
        q_target = np.empty((N, 18), dtype=np.float64)
        q_target[:, 0::3] = y_ik
        q_target[:, 1::3] = h_ik
        q_target[:, 2::3] = k_ik

        if np.any(is_threat):
            tm = is_threat[:, None]
            wave = np.sin(2.0 * math.pi * 1.6 * self.sim_time)[:, None]
            q_threat_l = np.concatenate([0.35 + 0.15 * wave, -0.95 + 0.18 * wave, 0.95 + 0.20 * np.cos(2.0 * math.pi * 1.6 * self.sim_time)[:, None]], axis=1)
            q_threat_r = np.concatenate([-0.35 - 0.15 * wave, -0.95 - 0.18 * wave, 0.95 + 0.20 * np.cos(2.0 * math.pi * 1.6 * self.sim_time)[:, None]], axis=1)
            q_target[:, 0:3] = np.where(tm, q_threat_l, q_target[:, 0:3])
            q_target[:, 3:6] = np.where(tm, q_threat_r, q_target[:, 3:6])

        act = (q_target - self.default_pose[None, :]) / self.action_scale
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def step(self, actions: np.ndarray, apply_pushes: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(actions, -1.0, 1.0).astype(np.float64)
        pd_targets = np.clip(
            self.default_pose[None, :] + act * self.action_scale,
            self.q_min[None, :],
            self.q_max[None, :],
        )

        if apply_pushes and self.task_mode == "unified":
            push_mask = (self.step_counts > 0) & (self.step_counts % 150 == 0)
            if np.any(push_mask):
                n_p = int(np.sum(push_mask))
                ang = self.rng.uniform(0.0, 2.0 * math.pi, size=n_p)
                mag = self.rng.uniform(0.25, 0.50, size=n_p)
                self.states[push_mask, 26] += mag * np.cos(ang)
                self.states[push_mask, 27] += mag * np.sin(ang)

        kt, R, ke = 1.65, 1.05, 0.72
        nom_stall = 12.0 * kt / R
        gear_scale = (self.effs / nom_stall)[None, :]
        ctrl_buf = np.zeros((N, 1, 18), dtype=np.float64)
        sens_last = None

        for _ in range(4):
            total_load = np.sum(np.abs(self.last_ctrl), axis=-1)
            v_eff = np.maximum(9.6, self.vin_nom - self.vin_drop_gain * total_load)[:, None]
            q = self.states[:, 8:26]
            qvel = self.states[:, 32:50]

            kp_fw = self.kps[None, :] * self.kp_scale
            kd_fw = self.kds[None, :] * self.kd_scale * 0.45
            duty = np.clip((kp_fw * (pd_targets - q) - kd_fw * qvel) / self.effs[None, :], -1.0, 1.0)
            v_motor = duty * v_eff
            tau_elec = gear_scale * (kt / R) * (v_motor - ke * qvel)
            stall_lim = gear_scale * (v_eff * kt / R)
            tau_out = np.clip(tau_elec, -stall_lim, stall_lim)
            tau_out = np.clip(tau_out, self.ctrl_min[None, :], self.ctrl_max[None, :])
            self.last_ctrl = tau_out
            ctrl_buf[:, 0, :] = tau_out

            st_out, sens_out = rollout.rollout(self.model, self.thread_datas, self.states, ctrl_buf)
            self.states = st_out[:, 0, :]
            sens_last = sens_out[:, 0, :]

        self.step_counts += 1
        self.sim_time += 0.02

        foot_x = sens_last[:, 0:18:3]
        foot_y = sens_last[:, 1:18:3]
        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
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
        torso_z = qpos[:, 2]

        if self.task_mode == "righting":
            # Ters durusta: once dinamik yuvarlanma/takla (gz > 0.1 iken roll+pitch hizi), sonra dikelip durus!
            r_upright = 6.0 * (1.0 - gz) * 0.5
            r_roll_help = np.where(gz > 0.10, 0.8 * (np.abs(qvel[:, 3]) + np.abs(qvel[:, 4])) + 1.2 * np.maximum(0.0, 0.12 - torso_z), 0.0)
            r_height = np.where(gz < -0.5, 3.5 * np.exp(-((torso_z - 0.060) ** 2) / 0.0008), 0.0)
            r_stand = np.where((gz < -0.82) & (torso_z >= 0.045), 6.0 * np.exp(-np.mean((qpos[:, 7:25] - self.default_pose[None, :]) ** 2, axis=-1) / 0.25), 0.0)
            p_rate = -0.015 * np.mean((act - self.prev_actions) ** 2, axis=-1)
            rewards = (r_upright + r_roll_help + r_height + r_stand + p_rate).astype(np.float32)
            self.last_righted_rate = float(np.mean((gz < -0.80) & (torso_z >= 0.045)))
            fell = ~np.isfinite(torso_z)
            timeout = self.step_counts >= self.max_ep_steps
            dones = fell | timeout
            trunc = timeout & (~fell)
            self.last_truncated = trunc
            self.prev_prev_actions = self.prev_actions.copy()
            self.prev_actions = act.astype(np.float32)
            if np.any(trunc):
                _, self.last_pre_reset_c_obs = self.get_observations(add_noise=True)
            else:
                self.last_pre_reset_c_obs = None
            done_ids = np.nonzero(dones)[0]
            if len(done_ids) > 0:
                self.reset_envs(done_ids, randomize=True)
            a_obs, c_obs = self.get_observations(add_noise=True)
            return a_obs, c_obs, rewards, dones.astype(np.float32)

        # --- Unified Locomotion / Climb / Prowl / Threat Odulleri ---
        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        mode = self.commands[:, 6]
        is_prowl = (mode > 0.5) & (mode < 1.5)
        is_threat = (mode > 1.5) & (mode < 2.5)
        is_climb = mode > 3.5

        fwd_mask = (cmd_vx > 0.15) & (mode < 0.5)
        self.last_vx_b = float(np.mean(vx_b[fwd_mask])) if np.any(fwd_mask) else float(np.mean(vx_b))
        self.last_clearance = float(np.mean(foot_z - ground_z))
        cmd_active = np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03

        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(cmd_norm > 0.03, (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_norm, 1e-4), 0.0)
        r_lin = np.where(
            cmd_norm > 0.03,
            4.2 * np.exp(-err_lin / 0.07) + 2.8 * np.exp(-err_lin / 0.025) + 8.5 * np.clip(v_proj, -0.20, 0.45),
            np.where(~cmd_active, 1.5 * np.exp(-err_lin / 0.02), 2.4 * np.exp(-err_lin / 0.015) - 1.5 * np.minimum(err_lin, 0.5)),
        )

        err_yaw = (wz_b - cmd_wz) ** 2
        w_proj = wz_b * np.sign(cmd_wz)
        abs_wz = np.abs(cmd_wz)
        r_yaw = np.where(
            abs_wz > 0.03,
            4.2 * np.exp(-err_yaw / 0.06) + 2.6 * np.exp(-err_yaw / 0.015) + 1.8 * np.clip(np.minimum(w_proj, abs_wz), -0.4, 1.4),
            3.6 * np.exp(-err_yaw / 0.020) - 2.2 * np.minimum(err_yaw, 0.5),
        )

        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.28)
        r_air = np.sum(np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.06), (clamped_air - 0.06) * 2.4, 0.0), axis=-1)
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        p_slip = -0.15 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        support_z = np.percentile(ground_z, 60, axis=-1)
        eff_gz = np.maximum(ground_z, support_z[:, None] - 0.025)
        mean_gz = np.mean(eff_gz, axis=-1)
        step_diff = np.max(eff_gz, axis=-1) - np.min(eff_gz, axis=-1)

        phase = (self.sim_time[:, None] * 1.85 + self.leg_phase_offsets[None, :]) % 1.0
        swing_h = np.where(is_climb | (step_diff > 0.015), 0.055, np.where(is_prowl, 0.022, 0.034))[:, None]
        target_swing_z = eff_gz + 0.012 + swing_h * np.maximum(0.0, np.sin(2.0 * math.pi * phase)) * cmd_active[:, None]
        r_clear = 1.0 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0010)

        # Yanal ayak genisligi + dar koridor daraltma
        dfx = foot_x - qpos[:, 0:1]
        dfy = foot_y - qpos[:, 1:2]
        foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])
        alpha_l_c = np.clip(self.squeeze_alpha[:, 0], 0.0, 1.0)[:, None]
        alpha_r_c = np.clip(self.squeeze_alpha[:, 1], 0.0, 1.0)[:, None]
        is_left = np.array([[True, False, True, False, True, False]])
        alpha_leg = np.where(is_left, alpha_l_c, alpha_r_c)
        nom_lat = np.array([[0.107, 0.107, 0.197, 0.197, 0.107, 0.107]])
        sqz_lat = np.array([[0.075, 0.075, 0.142, 0.142, 0.075, 0.075]])
        target_lat = nom_lat - (nom_lat - sqz_lat) * alpha_leg
        r_lat = 2.20 * np.exp(-np.mean((foot_y_body - target_lat) ** 2, axis=-1) / 0.0010)

        ref_act = self.compute_cad_reference_action()
        r_joint_opt = 2.80 * np.exp(-np.mean((act - ref_act) ** 2, axis=-1) / 0.08)

        # Govde yuksekligi & denge (Walk=59mm + squeeze arch, Climb=78mm, Prowl=47mm, Threat=59mm)
        max_alpha_c = np.maximum(alpha_l_c[:, 0], alpha_r_c[:, 0])
        target_h = mean_gz + np.where(is_climb, 0.078, np.where(is_prowl, 0.047, 0.059 + 0.011 * max_alpha_c))
        r_height = 1.40 * np.exp(-((torso_z - target_h) ** 2) / 0.0005)
        r_upright = 1.45 * np.exp(-(gx ** 2 + gy ** 2) / 0.050)
        r_threat = np.where(
            is_threat,
            2.8 * np.exp(-((foot_z[:, 0] - (mean_gz + 0.115)) ** 2 + (foot_z[:, 1] - (mean_gz + 0.115)) ** 2) / 0.0020)
            + 1.6 * (-gz),
            0.0,
        )

        p_rate = -0.04 * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.018 * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_torque = -0.00015 * np.mean(self.last_ctrl ** 2, axis=-1)
        r_stand = np.where((~cmd_active) & (~is_threat), 0.9 * np.exp(-(vx_b ** 2 + vy_b ** 2 + wz_b ** 2) / 0.02), 0.0)

        rewards = (
            r_lin + r_yaw + r_air + r_clear + r_lat + r_joint_opt + r_height + r_upright + r_threat + r_stand + p_slip + p_rate + p_jerk + p_torque
        ).astype(np.float32)

        min_ground_ref = mean_gz + np.where(is_prowl, 0.015, 0.020)
        fell = (torso_z < min_ground_ref) | (gz > -0.38) | (~np.isfinite(torso_z))
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        trunc = timeout & (~fell)
        self.last_truncated = trunc
        rewards = np.where(fell, rewards - 5.0, rewards)

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)
        if np.any(trunc):
            _, self.last_pre_reset_c_obs = self.get_observations(add_noise=True)
        else:
            self.last_pre_reset_c_obs = None
        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        if apply_pushes:
            resample_ids = np.nonzero((self.step_counts > 0) & (self.step_counts % 150 == 0))[0]
            if len(resample_ids) > 0:
                self.sample_commands(resample_ids)

        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


class AsymmetricActorCritic(nn.Module):
    def __init__(self, actor_dim: int = 132, critic_dim: int = 147, act_dim: int = 18):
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
        self.logstd_min = -2.8
        self.logstd_max = -1.1
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.75))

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


def compute_cad_mirror_loss(
    model: AsymmetricActorCritic,
    obs_norm_b: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    swap_idx_t: torch.Tensor,
    mirror_signs_t: torch.Tensor,
) -> torch.Tensor:
    raw = obs_norm_b * obs_std_t + obs_mean_t
    raw_m = raw.clone()
    raw_m[:, 0] = -raw[:, 0]
    raw_m[:, 2] = -raw[:, 2]
    raw_m[:, 4] = -raw[:, 4]
    raw_m[:, 7] = -raw[:, 7]
    raw_m[:, 8] = -raw[:, 8]
    raw_m[:, 11] = -raw[:, 11]
    for start in (13, 31, 49):
        seg = raw[:, start : start + 18]
        raw_m[:, start : start + 18] = seg[:, swap_idx_t] * mirror_signs_t
    cmd_mag = torch.maximum(torch.maximum(raw[:, 6].abs(), raw[:, 7].abs()), raw[:, 8].abs())
    raw_m[:, 67:69] = torch.where((cmd_mag >= 0.03)[:, None], -raw[:, 67:69], raw[:, 67:69])
    raw_m[:, 69:132] = raw[:, 69:132].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    norm_m = torch.clamp((raw_m - obs_mean_t) / obs_std_t, -5.0, 5.0)
    act_orig = model(obs_norm_b)
    act_mirrored = model(norm_m)[:, swap_idx_t] * mirror_signs_t
    return torch.mean((act_orig - act_mirrored) ** 2)


def export_cad_policy(
    model: AsymmetricActorCritic,
    obs_rms: RunningMeanStd,
    yaml_path: Path,
    out_paths: List[Path],
    total_steps: int,
    slot: str,
    action_scale: float,
    kind: str = "perpetual",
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
    obs_spec_out = []
    for t in HEXAPOD_CAD_OBS_SPEC:
        rs = dict(t.real_sensor) if t.real_sensor else None
        if t.term == "gait_phase" and rs is not None and slot == "righting":
            rs["frequency_hz"] = 0.45
        obs_spec_out.append({"term": t.term, "dim": t.dim, "scale": t.scale, "clip": t.clip, "real_sensor": rs})
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": compute_file_sha256(yaml_path),
        "kind": kind,
        "slot": slot,
        "description": f"1:1 CAD Hexapod (204mm, 1.88kg) Pure PPO + Mirror + BAM ({total_steps:,} steps)",
        "obs_spec": obs_spec_out,
        "action_spec": {"type": "pd_target_offset", "dim": 18, "scale": action_scale, "clip": 1.0},
        "normalizer": {"mean": obs_rms.mean.tolist(), "var": obs_rms.var.tolist(), "eps": 1e-8},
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
    text = json.dumps({"manifest": manifest, "weights": weights_dict}, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def train_cad_task(task_mode: str, total_steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 64
    steps_per_update = num_envs * rollout_steps
    num_updates = max(4, total_steps // steps_per_update)

    print("=" * 84, flush=True)
    print(f"  1:1 CAD HEXAPOD RL TRAINING [{task_mode.upper()}] | Device={device} | Steps={num_updates * steps_per_update:,}", flush=True)
    print("=" * 84, flush=True)

    env = BatchedCadHexapodEnv(DEFAULT_XML, DEFAULT_YAML, num_envs=num_envs, num_threads=20, task_mode=task_mode)
    model = AsymmetricActorCritic(132, 147, 18).to(device)
    if task_mode == "righting":
        model.logstd_min = -2.4
        model.logstd_max = -0.35
        model.actor_logstd.data.fill_(-0.55)
    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(147,))
    lr_base = 4.5e-4 if task_mode == "righting" else 9.0e-4
    optimizer = optim.Adam(model.parameters(), lr=lr_base, eps=1e-5)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_rew = -1e9
    t0 = time.time()

    def save_artifacts(steps: int) -> None:
        art_dir = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact"
        if task_mode == "righting":
            export_cad_policy(
                model, actor_rms, DEFAULT_YAML,
                [CAD_ASSETS_DIR / "policy_righting.json", art_dir / "policy_righting.json"],
                steps, slot="righting", action_scale=2.40, kind="episodic",
            )
        else:
            # Walk-only scope: previously the same walk weights were also exported as
            # climb/prowl/threat, which presented one model as four distinct skills.
            for slot_name in ("walk",):
                export_cad_policy(
                    model, actor_rms, DEFAULT_YAML,
                    [CAD_ASSETS_DIR / f"policy_{slot_name}.json", art_dir / f"policy_{slot_name}.json"],
                    steps, slot=slot_name, action_scale=0.75, kind="perpetual",
                )

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_base * max(0.25, frac)

        if task_mode == "righting":
            g_prog = (upd - 1) / max(1.0, num_updates * 0.60)
            guidance_coef = 2.80 * max(0.0, 1.0 - g_prog)
        else:
            g_prog = (upd - 1) / max(1.0, num_updates)
            guidance_coef = max(0.40, 1.80 * (1.0 - 0.75 * g_prog))

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 147), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_ref = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            actor_rms.update(cur_a_obs)
            critic_rms.update(cur_c_obs)
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)

            if guidance_coef > 0.0:
                ro_ref[step] = torch.tensor(env.compute_cad_reference_action(), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy(), apply_pushes=True)
            rew_t = torch.tensor(rew_np, dtype=torch.float32, device=device)
            if np.any(env.last_truncated) and env.last_pre_reset_c_obs is not None:
                with torch.no_grad():
                    nc_term = torch.tensor(critic_rms.normalize(env.last_pre_reset_c_obs), dtype=torch.float32, device=device)
                    term_val = model.get_value(nc_term).squeeze(-1)
                trunc_t = torch.tensor(env.last_truncated.astype(np.float32), dtype=torch.float32, device=device)
                rew_t = rew_t + 0.99 * term_val * trunc_t
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = rew_t
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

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
        b_c = ro_c.reshape(-1, 147)
        b_act = ro_act.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        b_ref = ro_ref.reshape(-1, 18)

        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                ratio = (new_lp - b_lp[mb]).exp()
                pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                sym_weight = 0.0 if task_mode == "righting" else 5.0
                sym_loss = compute_cad_mirror_loss(model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t)
                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean() + sym_weight * sym_loss
                if guidance_coef > 0.0:
                    loss = loss + guidance_coef * 14.0 * ((model(b_a[mb]) - b_ref[mb]) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        sps = int(global_steps / max(time.time() - t0, 1e-3))
        if upd % 3 == 0 or upd == num_updates:
            extra = f"Righted={env.last_righted_rate*100:.0f}%" if task_mode == "righting" else f"Vx={env.last_vx_b:+.2f} m/s | Clear={env.last_clearance*100:.1f} cm"
            print(f"  Upd {upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} | {extra} | {sps:,} sps", flush=True)

        if mean_rew > best_rew and upd >= max(3, num_updates // 4):
            best_rew = mean_rew
            save_artifacts(global_steps)

    if best_rew <= -1e8:
        save_artifacts(global_steps)
    print(f"  [DONE] {task_mode.upper()} exported (best_rew={best_rew:+.3f}) in {time.time() - t0:.1f}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1:1 CAD Hexapod PPO Policies")
    parser.add_argument("--walk-steps", type=int, default=1_600_000)
    parser.add_argument("--righting-steps", type=int, default=650_000)
    parser.add_argument("--mode", choices=["all", "unified", "righting"], default="all")
    args = parser.parse_args()

    if args.mode in ("all", "unified"):
        train_cad_task("unified", args.walk_steps)
    if args.mode in ("all", "righting"):
        train_cad_task("righting", args.righting_steps)


if __name__ == "__main__":
    main()
