"""
Hexapod (6-Bacak, 18-DOF) Algısal Enkaz, Basamak ve Çukur Aşma Politikası (Perceptive Climb & Chasm Policy)
---------------------------------------------------------------------------------------------------------
Proje Standartları:
- %100 SAF PPO (Öğretmen Yok, Taklit Yok, DAgger Yok, Asymmetric Critic)
- BAM M6 Elektromekanik Aktüatör Modeli (kt/R, PWM Duty, Doğal Back-EMF, Termal Direnç, Voltaj Düşüşü)
- Düşük Bütçeli Algı Mimarisi: 2x VL53L5CX ToF Çok Bölgeli Derinlik Sensörü Eşdeğeri (9x7 = 63 Nokta Yerel Yükseklik Grid)
- Çukur (Pit / Trench) ile Basamak (Stairs / Steps) Ayrımı:
    * Basamak (Delta z > 0): Salınım bacağını yukarı çek, basamağın üstüne bas, devrilmeyi önle.
    * Çukur (Delta z < 0): Boşluğa basmayı engelle, açıklığı köprüle, karşı tabliyeye adım at.
- 20 Çekirdek CPU OpenMP (mujoco.rollout C++) + RTX CUDA Batched PPO (512 Paralel Ortam)
"""

from __future__ import annotations
import sys
import math
import time
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
import mujoco
from mujoco import rollout

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.core.types import ObsTermSpec
from packages.core.validator import load_robot_spec, compute_file_sha256, compute_dict_sha256
from packages.algos.ppo.ppo import RunningMeanStd
from packages.algos.motion_engine.terrain_generator import build_standard_usar_course, ProceduralTerrainCourse


HEXAPOD_OBS_SPEC: List[ObsTermSpec] = [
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
        real_sensor={"type": "software_clock", "frequency_hz": 1.5},
    ),
    ObsTermSpec(
        term="elevation_grid",
        dim=63,
        scale=2.0,
        clip=2.0,
        real_sensor={"type": "tof_multizone_vl53l5cx", "grid": [9, 7], "fov_deg": 65},
    ),
]


def build_rollout_model_with_foot_sensors(xml_path: Path) -> mujoco.MjModel:
    xml_text = xml_path.read_text(encoding="utf-8")
    for p in ["boulder1", "boulder2", "boulder3", "boulder4", "boulder5"]:
        old = f'<geom name="{p}"'
        idx = xml_text.find(old)
        if idx != -1:
            end_idx = xml_text.find("/>", idx)
            seg = xml_text[idx:end_idx]
            seg = seg.replace('contype="1" conaffinity="1"', 'contype="0" conaffinity="0"')
            xml_text = xml_text[:idx] + seg + xml_text[end_idx:]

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
    if "<sensor>" not in xml_text:
        xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text)


class BatchedHexapodClimbEnv:
    """
    Algısal Enkaz & Basamak & Çukur Aşma Ortamı:
    - 512 ortamın dağılımı: %15 moloz, %40 tırmanış merdiveni, %30 platform çukuru, %15 iniş merdiveni
    - 9x7 = 63 nokta 2.5D yükseklik haritası (ToF Sim-to-Real)
    - BAM M6 200 Hz elektro-mekanik aktüatör simülasyonu
    """

    def __init__(self, xml_path: Path, robot_yaml_path: Path, num_envs: int = 512, num_threads: int = 20):
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.robot_spec = load_robot_spec(robot_yaml_path)
        self.num_dof = 18

        self.model = build_rollout_model_with_foot_sensors(xml_path)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        # Mini-Spider robot_spec default_pose yükle
        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)

        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)

        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)

        # Prosedürel Zemin Motoru (NIST moloz, merdivenler, çukurlar, platformlar)
        self.course = build_standard_usar_course()

        # 9x7 = 63 2.5D yükseklik tarama noktaları (Robot gövde ekseninde: x in [0.10, 0.90]m, y in [-0.30, 0.30]m)
        gx, gy = np.meshgrid(np.linspace(0.10, 0.90, 9), np.linspace(-0.30, 0.30, 7), indexing="ij")
        self.grid_local_x = gx.reshape(-1)  # (63,)
        self.grid_local_y = gy.reshape(-1)  # (63,)

        self.rng = np.random.default_rng(1234)

        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(num_envs, dtype=np.float64)
        self.step_counts = np.zeros(num_envs, dtype=np.int32)
        self.max_ep_steps = 300

        self.commands = np.zeros((num_envs, 7), dtype=np.float32)
        self.prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((num_envs, 6), dtype=bool)

        # BAM Motor ve Domain Randomization
        self.vin_nom = np.full(num_envs, 12.0, dtype=np.float64)
        self.vin_drop_gain = np.full(num_envs, 0.012, dtype=np.float64)
        self.kp_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((num_envs, 18), dtype=np.float64)
        self.motor_r_thermal = np.full((num_envs, 18), 1.05, dtype=np.float64)
        self.thermal_derate = np.ones((num_envs, 18), dtype=np.float64)

        self.last_vx_b = 0.0
        self.last_clearance = 0.0

        self.reset_envs(np.arange(num_envs))

    def sample_commands(self, env_ids: np.ndarray) -> None:
        n = len(env_ids)
        cmds = np.zeros((n, 7), dtype=np.float32)
        cmds[:, 0] = self.rng.uniform(0.20, 0.45, size=n)   # vx: kararlı ileri tırmanış
        cmds[:, 1] = self.rng.uniform(-0.12, 0.12, size=n)  # vy: strafe
        cmds[:, 2] = self.rng.uniform(-0.30, 0.30, size=n)  # yaw
        cmds[:, 3] = 0.06                                   # posture: Stilt yüksek gövde
        cmds[:, 4] = self.rng.uniform(-0.06, 0.10, size=n)  # pitch
        cmds[:, 5] = self.rng.uniform(-0.06, 0.06, size=n)  # roll
        cmds[:, 6] = 4.0                                    # mode: Climb
        self.commands[env_ids] = cmds

    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.course.query_height(x, y)

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        n = len(env_ids)
        if n == 0:
            return

        st = np.zeros((n, self.state_size), dtype=np.float64)
        if randomize:
            # USAR Parkur Müfredat Dağılımı:
            # %15 Başlangıç Moloz Sahası (x: 0.2m -> 1.8m)
            # %40 Kademeli Merdivenler (x: 3.1m -> 4.8m)
            # %30 2. Kat Platformu ve Hendek/Çukur Önü (x: 5.0m -> 5.65m)
            # %15 Karşı Geçiş Platformu ve İniş Merdivenleri (x: 6.1m -> 7.8m)
            zone_u = self.rng.random(n)
            sx = np.where(
                zone_u < 0.15,
                self.rng.uniform(0.20, 1.80, size=n),
                np.where(
                    zone_u < 0.55,
                    self.rng.uniform(3.10, 4.80, size=n),
                    np.where(
                        zone_u < 0.85,
                        self.rng.uniform(5.00, 5.65, size=n),
                        self.rng.uniform(6.10, 7.80, size=n),
                    ),
                ),
            )
            sy = self.rng.uniform(-0.35, 0.35, size=n)
            gz = self.get_terrain_z(sx, sy)
            st[:, 1] = sx
            st[:, 2] = sy
            st[:, 3] = gz + 0.078 + self.rng.uniform(-0.004, 0.008, size=n)
        else:
            st[:, 3] = 0.078

        st[:, 4] = 1.0
        noise_q = self.rng.uniform(-0.03, 0.03, size=(n, 18)) if randomize else 0.0
        st[:, 8:26] = self.default_pose[None, :] + noise_q

        self.states[env_ids] = st
        self.sim_time[env_ids] = 0.0
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True

        if randomize:
            self.vin_nom[env_ids] = self.rng.uniform(11.4, 12.4, size=n)
            self.vin_drop_gain[env_ids] = self.rng.uniform(0.008, 0.018, size=n)
            self.kp_scale[env_ids] = self.rng.uniform(0.88, 1.12, size=(n, 18))
            self.kd_scale[env_ids] = self.rng.uniform(0.88, 1.12, size=(n, 18))
            self.encoder_bias[env_ids] = self.rng.uniform(-0.015, 0.015, size=(n, 18))
            self.motor_r_thermal[env_ids] = self.rng.uniform(1.00, 1.50, size=(n, 18))

        self.sample_commands(env_ids)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]

        torso_x = qpos[:, 0]
        torso_y = qpos[:, 1]
        torso_z = qpos[:, 2]

        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        vx_w, vy_w, vz_w = qvel[:, 0], qvel[:, 1], qvel[:, 2]
        vx_b = vx_w * cy + vy_w * sy
        vy_b = -vx_w * sy + vy_w * cy
        base_lin_vel = np.stack([vx_b, vy_b, vz_w], axis=-1).astype(np.float32)

        base_ang_vel = qvel[:, 3:6].astype(np.float32)
        joint_pos_rel = (qpos[:, 7:25] + self.encoder_bias - self.default_pose[None, :]).astype(np.float32)
        joint_vel = qvel[:, 6:24].astype(np.float32)

        if add_noise:
            base_ang_vel = base_ang_vel + self.rng.normal(0.0, 0.03, size=(N, 3)).astype(np.float32)
            proj_grav = proj_grav + self.rng.normal(0.0, 0.010, size=(N, 3)).astype(np.float32)
            joint_pos_rel = joint_pos_rel + self.rng.normal(0.0, 0.006, size=(N, 18)).astype(np.float32)
            joint_vel = joint_vel + self.rng.normal(0.0, 0.05, size=(N, 18)).astype(np.float32)

        phase_angle = 2.0 * math.pi * 1.5 * self.sim_time
        sin_p = np.sin(phase_angle).astype(np.float32)
        cos_p = np.cos(phase_angle).astype(np.float32)
        gait_phase = np.stack([sin_p, cos_p], axis=-1)

        # 63D Perceptive Elevation Grid (2x VL53L5CX ToF multizone benzetimi)
        gx_w = torso_x[:, None] + cy[:, None] * self.grid_local_x[None, :] - sy[:, None] * self.grid_local_y[None, :]
        gy_w = torso_y[:, None] + sy[:, None] * self.grid_local_x[None, :] + cy[:, None] * self.grid_local_y[None, :]

        grid_terrain_z = self.course.query_height(gx_w, gy_w)
        # Bağıl yükseklik: Düz zemin -> 0.0, Basamak (+10cm) -> +0.10m, Çukur (-25cm) -> -0.25m
        delta_elev = np.clip((grid_terrain_z - torso_z[:, None]) + 0.078, -0.35, 0.35).astype(np.float32)

        if add_noise:
            noise_elev = self.rng.normal(0.0, 0.012, size=(N, 63)).astype(np.float32)
            drop_mask = (self.rng.random(size=(N, 63)) < 0.04)
            delta_elev = np.where(drop_mask, 0.0, delta_elev + noise_elev)

        # 132D Actor Gözlemi (69 Proprioception + 63 Perceptive Elevation Grid)
        actor_obs = np.zeros((N, 132), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase
        actor_obs[:, 69:132] = delta_elev * 2.0  # Scale 2.0 per ObsTermSpec

        # 154D Privileged Critic Gözlemi (Asymmetric Critic)
        critic_obs = np.zeros((N, 154), dtype=np.float32)
        critic_obs[:, 0:132] = actor_obs
        critic_obs[:, 132:135] = base_lin_vel
        critic_obs[:, 135:141] = self.foot_air_times
        critic_obs[:, 141:147] = np.where(self.prev_contacts, 1.0, 0.0)
        critic_obs[:, 147:153] = np.clip(np.abs(self.states[:, 26:32]) * 0.1, 0.0, 5.0)
        critic_obs[:, 153] = np.clip(torso_z - self.get_terrain_z(torso_x, torso_y), -0.2, 0.5)

        return actor_obs, critic_obs

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(action, -1.0, 1.0).astype(np.float64)

        # PD Hedef Pozisyonları (Stilt default pose + action * 0.50)
        pd_targets = self.default_pose[None, :] + act * 0.50

        # BAM M6 Elektromekanik Sabitler
        kt = 1.65
        R = 1.05
        ke = 0.72
        nom_stall = 12.0 * kt / R
        gear_scale = (self.effs / nom_stall)[None, :]  # (1, 18)

        ctrl_buf = np.zeros((N, 1, 18), dtype=np.float64)
        sens_last = None

        # 4 alt adım (200 Hz BAM M6 Motor Fiziği + Termal Direnç + Voltaj Düşüşü)
        for _ in range(4):
            total_load = np.sum(np.abs(self.last_ctrl), axis=-1)
            v_eff = np.maximum(9.6, self.vin_nom - self.vin_drop_gain * total_load)[:, None]

            q = self.states[:, 8:26]
            qvel = self.states[:, 32:50]

            kp_fw = self.kps[None, :] * self.kp_scale
            kd_fw = self.kds[None, :] * self.kd_scale * 0.45

            duty = np.clip((kp_fw * (pd_targets - q) - kd_fw * qvel) / self.effs[None, :], -1.0, 1.0)
            v_motor = duty * v_eff
            r_eff = self.motor_r_thermal
            tau_elec = gear_scale * (kt / r_eff) * (v_motor - ke * qvel) * self.thermal_derate
            stall_lim = gear_scale * (v_eff * kt / r_eff) * self.thermal_derate
            tau_out = np.clip(tau_elec, -stall_lim, stall_lim)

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
        foot_vz = sens_last[:, 20:36:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        torso_x = qpos[:, 0]
        torso_y = qpos[:, 1]
        torso_z = qpos[:, 2]

        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        vx_b = qvel[:, 0] * cy + qvel[:, 1] * sy
        vy_b = -qvel[:, 0] * sy + qvel[:, 1] * cy
        wz_b = qvel[:, 5]

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)

        ground_z = self.get_terrain_z(foot_x, foot_y)
        rel_foot_h = foot_z - ground_z

        contacts = (rel_foot_h < 0.028) & (np.abs(foot_vz) < 0.25)

        self.last_vx_b = float(np.mean(vx_b))
        mean_ground_z = np.mean(ground_z, axis=-1)
        self.last_clearance = float(np.mean(torso_z - mean_ground_z))

        # ==================== ALGISAL TIRMANIŞ VE ÇUKUR AŞMA ÖDÜLLERİ ====================
        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]

        # 1. İlerleme Ana Ödül
        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        r_track = 2.0 * np.exp(-err_lin / 0.25)
        progress_ratio = np.clip(vx_b / np.maximum(cmd_vx, 0.05), -1.0, 1.2)
        r_progress = 4.0 * progress_ratio
        p_stall = np.where((self.step_counts > 25) & (vx_b < 0.3 * cmd_vx), -1.5, 0.0)
        r_lin = r_track + r_progress + p_stall

        err_yaw = (wz_b - cmd_wz) ** 2
        r_yaw = 1.8 * np.exp(-err_yaw / 0.10)

        # 2. Touchdown ve Havada Kalma
        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.32)
        r_air_touch = np.sum(np.where(touchdown & (clamped_air > 0.08), (clamped_air - 0.08) * 3.0, 0.0), axis=-1)

        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        # 3. Yüksek Adımlama (Elevated Foot Arc Lift): Mini-Spider 5.5 cm yüksek adım
        phase = (self.sim_time[:, None] * 1.5 + self.leg_phase_offsets[None, :]) % 1.0
        target_swing_z = ground_z + 0.015 + 0.055 * np.maximum(0.0, np.sin(2.0 * math.pi * phase))
        r_clearance = 0.60 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0010)

        # 4. Gövde Açıklığı (Mini-Spider Climb Clearance = 7.8 cm)
        target_torso_h = mean_ground_z + 0.078
        r_height = 0.40 * np.exp(-((torso_z - target_torso_h) ** 2) / 0.0010)

        # 5. Göbek Taşa Oturma Cezası (High-Centering Penalty)
        belly_clearance = torso_z - mean_ground_z
        p_high_center = np.where(belly_clearance < 0.048, -4.0 * (0.048 - belly_clearance), 0.0)

        # 6. Dik Duruş ve Sarsıntı Cezaları
        r_upright = 0.50 * np.exp(-(gx ** 2 + gy ** 2) / 0.045)
        p_slip = -0.15 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_action_rate = -0.040 * np.mean((act - self.prev_actions) ** 2, axis=-1)

        # 7. Çukur (Pit) Boşluğuna Basmama Cezası & Karşı Tabliyeye Köprüleme Bonusu
        # Eğer bir bacak çukur yarığının içine basarsa (ground_z < -0.05m):
        in_pit = ground_z < -0.05
        p_pit = -5.0 * np.sum(in_pit, axis=-1)

        # Karşı Tabliyeye (x >= 6.00m) Başarılı Geçiş / Köprüleme Bonusu
        bridged_pit = (torso_x >= 6.00) & (torso_x <= 6.80) & (torso_z > 0.34) & (belly_clearance > 0.048)
        r_pit_bridge = np.where(bridged_pit, 3.5, 0.0)

        # 8. Merdiven Tırmanırken Basamak Aşırma Teşviği
        on_stair = (torso_x >= 3.10) & (torso_x <= 4.85)
        r_stair_climb = np.where(on_stair & (vx_b > 0.15), 2.5, 0.0)

        rewards = (
            r_lin
            + r_yaw
            + r_air_touch
            + r_clearance
            + r_height
            + p_high_center
            + r_upright
            + p_slip
            + p_action_rate
            + p_pit
            + r_pit_bridge
            + r_stair_climb
        ).astype(np.float32)

        # Sonlanma: Düşme, Çukura Yuvarlanma veya Göbeğin Taşa Çakılması
        fell = (belly_clearance < 0.038) | (gz > -0.45) | (torso_z < 0.038) | (~np.isfinite(torso_z))
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        rewards = np.where(fell, rewards - 6.0, rewards)

        self.prev_actions = act.astype(np.float32)

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        resample_ids = np.nonzero((self.step_counts > 0) & (self.step_counts % 150 == 0))[0]
        if len(resample_ids) > 0:
            self.sample_commands(resample_ids)

        actor_obs, critic_obs = self.get_observations(add_noise=True)
        return actor_obs, critic_obs, rewards, dones.astype(np.float32)


class AsymmetricActorCritic(nn.Module):
    def __init__(self, actor_dim: int = 132, critic_dim: int = 154, act_dim: int = 18):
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
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(actor_obs))

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.forward(actor_obs)
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        dist = Normal(mean, std)
        if action is None:
            action = dist.rsample()
            action = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(axis=-1)
        entropy = dist.entropy().sum(axis=-1)
        value = self.critic_net(critic_obs).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_obs)


def export_hexapod_climb_policy(
    model: AsymmetricActorCritic,
    rms: RunningMeanStd,
    robot_yaml_path: Path,
    out_paths: List[Path],
    step_count: int,
) -> None:
    weights = model.actor_net.state_dict()
    w0 = weights["0.weight"].detach().cpu().numpy().tolist()
    b0 = weights["0.bias"].detach().cpu().numpy().tolist()
    w1 = weights["2.weight"].detach().cpu().numpy().tolist()
    b1 = weights["2.bias"].detach().cpu().numpy().tolist()
    w2 = weights["4.weight"].detach().cpu().numpy().tolist()
    b2 = weights["4.bias"].detach().cpu().numpy().tolist()

    weights_dict = {
        "layer_0_w": w0,
        "layer_0_b": b0,
        "layer_1_w": w1,
        "layer_1_b": b1,
        "layer_2_w": w2,
        "layer_2_b": b2,
    }

    obs_mean = rms.mean.tolist() if rms.mean is not None else [0.0] * 132
    obs_var = rms.var.tolist() if rms.var is not None else [1.0] * 132

    robot_yaml_hash = compute_file_sha256(robot_yaml_path)
    weights_hash = compute_dict_sha256(weights_dict)

    manifest = {
        "schema_version": 1,
        "policy_id": "hexapod_climb_pure_rl",
        "robot_name": "hexapod_6leg",
        "robot_hash": robot_yaml_hash,
        "kind": "continuous",
        "skill": "climb",
        "steps_trained": step_count,
        "architecture": {
            "type": "MLP",
            "layers": [132, 128, 128, 18],
            "activation": "ELU",
            "output_activation": "tanh",
            "weights_hash": weights_hash,
        },
        "normalizer": {
            "type": "RunningMeanStd",
            "clip": 10.0,
            "mean": obs_mean,
            "var": obs_var,
        },
        "obs_spec": [
            {
                "term": t.term,
                "dim": t.dim,
                "scale": t.scale,
                "clip": t.clip,
                "real_sensor": t.real_sensor,
            }
            for t in HEXAPOD_OBS_SPEC
        ],
        "training": {
            "algorithm": "Pure PPO (Asymmetric Actor-Critic)",
            "guidance_teacher": None,
            "imitation_loss": "none",
            "stilt_clearance_target_m": 0.078,
            "num_parallel_envs": 512,
            "motor_model": "BAM M6 Electromechanical (Back-EMF + Thermal Derate + Voltage Drop)",
            "perception": "2.5D Elevation Grid (9x7=63 points, VL53L5CX ToF multizone equivalent)",
        },
    }

    artifact = {
        "manifest": manifest,
        "weights": weights_dict,
    }

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(artifact, f, indent=2)


def train_climb_pure_rl():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86, flush=True)
    print("  ALGISAL ENKAZ, BASAMAK VE ÇUKUR AŞMA POLİTİKASI (PERCEPTIVE CLIMB PPO)", flush=True)
    print(f"  Aygıt: {device} | Paralel Ortam: 512 | CPU Thread: 20 OpenMP | %100 SAF PPO", flush=True)
    print("  Göz: 9x7 = 63 Nokta ToF Yükseklik Matrisi (Merdiven Delta z > 0, Çukur Delta z < 0)", flush=True)
    print("=" * 86, flush=True)

    xml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "model.xml"
    yaml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "robot.yaml"

    env = BatchedHexapodClimbEnv(xml_path, yaml_path, num_envs=512, num_threads=20)
    model = AsymmetricActorCritic(actor_dim=132, critic_dim=154, act_dim=18).to(device)

    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(154,))

    # Sıcak Başlangıç: Önceki climb veya walk politikasından eklem kontrol dinamiklerini yükle
    pretrained_path = WORKSPACE_ROOT / "artifacts" / "policies" / "policy_hexapod_walk.json"

    if pretrained_path.exists():
        with open(pretrained_path, "r", encoding="utf-8") as f:
            p_data = json.load(f)
        pw = p_data["weights"]
        w0 = torch.tensor(pw["layer_0_w"], dtype=torch.float32)
        with torch.no_grad():
            if w0.shape[1] == 69:
                model.actor_net[0].weight[:, :69].copy_(w0)
                model.actor_net[0].weight[:, 69:].zero_()
            elif w0.shape[1] == 132:
                model.actor_net[0].weight.copy_(w0)
            model.actor_net[0].bias.copy_(torch.tensor(pw["layer_0_b"], dtype=torch.float32))
            model.actor_net[2].weight.copy_(torch.tensor(pw["layer_1_w"], dtype=torch.float32))
            model.actor_net[2].bias.copy_(torch.tensor(pw["layer_1_b"], dtype=torch.float32))
            model.actor_net[4].weight.copy_(torch.tensor(pw["layer_2_w"], dtype=torch.float32))
            model.actor_net[4].bias.copy_(torch.tensor(pw["layer_2_b"], dtype=torch.float32))

        if "normalizer" in p_data["manifest"] and "mean" in p_data["manifest"]["normalizer"]:
            p_mean = p_data["manifest"]["normalizer"]["mean"]
            p_var = p_data["manifest"]["normalizer"]["var"]
            if len(p_mean) == 69:
                actor_rms.mean[:69] = np.array(p_mean, dtype=np.float64)
                actor_rms.var[:69] = np.array(p_var, dtype=np.float64)
                actor_rms.mean[69:] = 0.0
                actor_rms.var[69:] = 1.0
            elif len(p_mean) == 132:
                actor_rms.mean = np.array(p_mean, dtype=np.float64)
                actor_rms.var = np.array(p_var, dtype=np.float64)
            actor_rms.count = 10000.0
        print(f"  [WARM-START] Temel Dinamik Ağı Başarıyla Yüklendi -> {pretrained_path.name}", flush=True)

    optimizer = optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)

    num_envs = 512
    rollout_steps = 24
    steps_per_update = num_envs * rollout_steps  # 12,288
    total_target_steps = 5_000_000  # 5 Milyon Algısal Politika Adımı (20 Milyon Fizik Alt Adımı)
    num_updates = total_target_steps // steps_per_update

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    global_steps = 0
    best_mean_reward = -999.0
    next_checkpoint = 1_000_000

    out_paths = [
        WORKSPACE_ROOT / "artifacts" / "policies" / "policy_hexapod_climb.json",
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod" / "policy_climb.json",
    ]

    t_start = time.time()

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1.0) / num_updates
        lr_now = 2.5e-4 * max(0.15, frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 154), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            actor_rms.update(cur_a_obs)
            critic_rms.update(cur_c_obs)

            na = actor_rms.normalize(cur_a_obs)
            nc = critic_rms.normalize(cur_c_obs)
            na_t = torch.tensor(na, dtype=torch.float32, device=device)
            nc_t = torch.tensor(nc, dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            act_np = act_t.cpu().numpy()
            next_a_obs, next_c_obs, rew_np, done_np = env.step(act_np)

            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)

            cur_a_obs = next_a_obs
            cur_c_obs = next_c_obs

        global_steps += steps_per_update

        with torch.no_grad():
            next_nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            next_val = model.get_value(next_nc_t).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                delta = ro_rew[t] + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, 132)
        b_c = ro_c.reshape(-1, 154)
        b_act = ro_act.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        batch_size = b_a.shape[0]
        minibatch_size = 2048
        inds = np.arange(batch_size)

        for _ in range(4):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                logratio = new_lp - b_lp[mb]
                ratio = logratio.exp()

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()

                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        elapsed = time.time() - t_start
        sps = int(global_steps / max(elapsed, 1e-3))

        if upd % 4 == 0 or global_steps >= next_checkpoint or upd == num_updates:
            print(
                f"  Update {upd:3d}/{num_updates} | Adım: {global_steps:8,d} / {total_target_steps:,} "
                f"({global_steps*4:10,d} fizik) | Ödül: {mean_rew:+.3f} | İleri Hız: {env.last_vx_b:+.2f} m/s | Gövde Kotu: {env.last_clearance*100:.1f} cm | Hız: {sps:,} adım/sn",
                flush=True,
            )

        if mean_rew > best_mean_reward and global_steps >= 250_000:
            best_mean_reward = mean_rew
            export_hexapod_climb_policy(model, actor_rms, yaml_path, out_paths, global_steps)

        if global_steps >= next_checkpoint:
            tag = f"{next_checkpoint / 1_000_000:.1f}m".replace(".0m", "m")
            ckpt_path = WORKSPACE_ROOT / "artifacts" / "policies" / f"policy_hexapod_climb_{tag}.json"
            export_hexapod_climb_policy(model, actor_rms, yaml_path, [ckpt_path] + out_paths, global_steps)
            print(f"  [CHECKPOINT] {global_steps:,} adım kaydedildi -> {ckpt_path.name}", flush=True)
            next_checkpoint += 1_000_000

    export_hexapod_climb_policy(model, actor_rms, yaml_path, out_paths, global_steps)
    total_time = time.time() - t_start
    print("=" * 86, flush=True)
    print(f"  [TAMAMLANDI] {global_steps:,} Algısal Politika Adımı {total_time:.1f} saniyede tamamlandı!", flush=True)
    print("=" * 86, flush=True)


if __name__ == "__main__":
    train_climb_pure_rl()
