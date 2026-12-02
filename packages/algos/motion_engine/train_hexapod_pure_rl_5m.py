"""
Hexapod (6-Bacak, 18-DOF) 5 Milyon Adımlık (%100 Fiziksel Ödül + C++ mujoco.rollout + CUDA PPO) Eğitim Motoru
-------------------------------------------------------------------------------------------------------------
20 Çekirdek CPU (mujoco.rollout C++ OpenMP) + NVIDIA RTX 4060 Ti (CUDA Batched PPO) üzerinde:
- 512 Paralel Ortam (Batched Vectorized Environment)
- 5.000.000 Politika Adımı = 20.000.000 Fizik Alt Adımı (200 Hz BAM M6 Motor Fiziği)
- 4 Endüstriyel Sütun:
  1. Tam Alan Rastgeleleştirmesi (Domain Randomization: Batarya Voltajı, Sargı/Kazanç Çarpanı, Enkoder Sapması, Darbeler)
  2. Saf Fiziksel Ödül (Hız Takibi + Foot Clearance + Foot Slip Cezası + Air Time + Upright + Smoothness)
  3. Sim-to-Real Sensör Gürültüsü (IMU, Yerçekimi, Enkoder Gürültüsü)
  4. BAM M6 Elektromekanik Motor Denklemi (V_in, V_drop, PWM Duty, kt/R, Doğal Back-EMF)
"""

from __future__ import annotations
import sys
import math
import time
import json
import argparse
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


def build_rollout_model_with_foot_sensors(xml_path: Path) -> mujoco.MjModel:
    """
    C++ mujoco.rollout içinde Python döngüsüne girmeden 512 ortamın tamamı için
    6 ayağın 3B dünya pozisyonunu (framepos) ve 3B hızını (framelinvel) doğrudan
    sensordata olarak döndüren modeli derler.
    """
    xml_text = xml_path.read_text(encoding="utf-8")
    # Çevresel büyük kaya engelleri ile eski dev robota ait slab/stair/pit1_bed engellerini contype=0 yap
    disable_geoms = [
        "boulder1", "boulder2", "boulder3", "boulder4", "boulder5",
        "slab_step1", "slab_step2", "slab_step3", "slab_step4", "slab_step5", "slab_step6", "slab_floor2",
        "pit1_bed", "slab_floor3",
        "stair_down1", "stair_down2", "stair_down3", "stair_down4", "stair_down5",
    ]
    for p in disable_geoms:
        old = f'<geom name="{p}"'
        idx = xml_text.find(old)
        if idx != -1:
            end_idx = xml_text.find("/>", idx)
            seg = xml_text[idx:end_idx]
            seg = seg.replace('contype="1" conaffinity="1"', 'contype="0" conaffinity="0"')
            xml_text = xml_text[:idx] + seg + xml_text[end_idx:]

    corridor_geoms = """
    <!-- Fiziksel Dar Yarık & Huni Giriş Duvarları (28 cm iç genişlik, 22 cm duvar üstü, radyan açılı huni kanatları) -->
    <geom name="squeeze_wall_l" type="box" pos="-1.15 0.170 0.11" size="0.70 0.03 0.11" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <geom name="squeeze_wall_r" type="box" pos="-1.15 -0.170 0.11" size="0.70 0.03 0.11" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <geom name="squeeze_wing_l" type="box" pos="-1.95 0.215 0.11" size="0.12 0.03 0.11" euler="0 0 -0.384" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <geom name="squeeze_wing_r" type="box" pos="-1.95 -0.215 0.11" size="0.12 0.03 0.11" euler="0 0 0.384" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.02 0.001 0.0001"/>
    <!-- Mini-Spider Gauntlet Merdiven & Platformu (environment_library.ts ile 1-1 aynı) -->
    <geom name="mini_stair_up_1" type="box" pos="3.08 0.00 0.0110" size="0.10 0.35 0.0110" rgba="0.38 0.40 0.43 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_2" type="box" pos="3.26 0.00 0.0225" size="0.10 0.35 0.0225" rgba="0.40 0.42 0.45 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_3" type="box" pos="3.44 0.00 0.0350" size="0.10 0.35 0.0350" rgba="0.42 0.44 0.47 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_1"     type="box" pos="3.65 0.00 0.0475" size="0.125 0.375 0.0475" rgba="0.45 0.47 0.50 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_2"     type="box" pos="3.99 0.00 0.0475" size="0.125 0.375 0.0475" rgba="0.45 0.47 0.50 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_1" type="box" pos="4.20 0.00 0.0350" size="0.10 0.35 0.0350" rgba="0.42 0.44 0.47 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_2" type="box" pos="4.38 0.00 0.0225" size="0.10 0.35 0.0225" rgba="0.40 0.42 0.45 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_3" type="box" pos="4.56 0.00 0.0100" size="0.10 0.35 0.0100" rgba="0.38 0.40 0.43 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <!-- Boyu Aşan Dik Ekskavatör / Mantle Engelleri (4.5cm, 7.0cm, 9.0cm, 10.5cm) -->
    <geom name="mantle_step_45mm"  type="box" pos="5.50 0.00 0.0225" size="0.20 0.40 0.0225" rgba="0.72 0.36 0.22 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mantle_step_70mm"  type="box" pos="6.30 0.00 0.0350" size="0.20 0.40 0.0350" rgba="0.75 0.32 0.20 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mantle_step_90mm"  type="box" pos="7.10 0.00 0.0450" size="0.20 0.40 0.0450" rgba="0.80 0.28 0.18 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mantle_step_105mm" type="box" pos="7.90 0.00 0.0525" size="0.20 0.40 0.0525" rgba="0.85 0.22 0.16 1" friction="1.5 0.01 0.001" contype="1" conaffinity="1"/>
  </worldbody>"""
    xml_text = xml_text.replace("</worldbody>", corridor_geoms)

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
    model = mujoco.MjModel.from_xml_string(xml_text)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("debris"):
            model.geom_pos[gid, 2] *= 0.45
            model.geom_size[gid, 2] *= 0.45
    return model


class BatchedHexapodRolloutEnv:
    """
    C++ OpenMP mujoco.rollout üzerinde 512 paralel Hexapod ortamını tek seferde yürüten,
    BAM M6 motor denklemini ve Domain Randomization'ı vektörize uygulayan yüksek hızlı ortam.
    """

    def __init__(self, xml_path: Path, robot_yaml_path: Path, num_envs: int = 512, num_threads: int = 20):
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.robot_spec = load_robot_spec(robot_yaml_path)
        self.num_dof = 18

        self.model = build_rollout_model_with_foot_sensors(xml_path)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)  # 50

        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)  # (18,)
        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)

        # Tripod faz ofsetleri (L1, R2, L3 = Grup A [0.0]; R1, L2, R3 = Grup B [0.5])
        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)
        self.leg_mount_angles = np.deg2rad(np.array([28.0, -28.0, 78.0, -78.0, 150.0, -150.0], dtype=np.float64))
        # MuJoCo Jacobian doğrulamalı dikey kaldırma (+Z) ve ileri yaw (+X) işaretleri [L1, R1, L2, R2, L3, R3]
        self.up_sign = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        self.fwd_yaw_sign = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        self.lat_yaw_sign = np.array([1.0, 1.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float64)
        self.lat_knee_sign = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)

        # NIST USAR Stepfield, Mini-Spider Merdivenleri ve Dar Koridor Duvarları
        slabs_list = []
        wall_list = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if self.model.geom_contype[gid] <= 0:
                continue
            gx, gy, gz_pos = self.model.geom_pos[gid]
            hx, hy, hz = self.model.geom_size[gid]
            qw, qx, qy, qz = self.model.geom_quat[gid]
            gyaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if gname.startswith(("debris", "mini_stair", "mini_plat", "mantle_step")):
                slabs_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
            elif gname.startswith("squeeze_wall_"):
                wall_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
        self.rubble_slabs = np.array(slabs_list, dtype=np.float64) if slabs_list else np.zeros((0, 6), dtype=np.float64)
        self.wall_slabs = np.array(wall_list, dtype=np.float64) if wall_list else np.zeros((0, 6), dtype=np.float64)

        # 9x7 = 63 Noktalı 2.5D Yükseklik Tarama Izgarası (Apps terrain.ts ile 1-1 eşdeğer)
        grid_x, grid_y = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = grid_x.reshape(-1)
        self.grid_local_y = grid_y.reshape(-1)

        self.rng = np.random.default_rng(42)

        # Durum tamponları
        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(num_envs, dtype=np.float64)
        self.step_counts = np.zeros(num_envs, dtype=np.int32)
        self.max_ep_steps = 300

        # Komutlar: [vx, vy, wz, body_h, pitch, roll, mode]
        self.commands = np.zeros((num_envs, 7), dtype=np.float32)
        self.prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.prev_prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((num_envs, 6), dtype=bool)
        self.last_is_steep = np.zeros(num_envs, dtype=bool)

        # Ekstrem USAR Domain Randomization Vektörleri (Donmuş Buz, Yanan Enkaz Termal Kayıp, Demir Takılması)
        self.vin_nom = np.full(num_envs, 12.0, dtype=np.float64)
        self.vin_drop_gain = np.full(num_envs, 0.012, dtype=np.float64)
        self.kp_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((num_envs, 18), dtype=np.float64)
        self.motor_r_thermal = np.full((num_envs, 18), 1.05, dtype=np.float64)
        self.thermal_derate = np.ones((num_envs, 18), dtype=np.float64)
        self.ice_slip_env = np.zeros(num_envs, dtype=bool)
        self.rebar_snag_env = np.zeros(num_envs, dtype=bool)

        self.reset_envs(np.arange(num_envs))

    def sample_commands(self, env_ids: np.ndarray) -> None:
        n = len(env_ids)
        u = self.rng.random(n)
        cmds = np.zeros((n, 7), dtype=np.float32)

        for k in range(n):
            p = u[k]
            if p < 0.08:
                # %8 Tam Durma (Zero Command Stand-Still)
                pass
            elif p < 0.34:
                # %26 Çevik Yerinde Yatay Dönüş (Turn-in-Place, ±1.75 rad/s)
                cmds[k, 2] = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.40, 1.75))
            elif p < 0.56:
                # %22 Saf İleri / Geri (Moloz ve 2. Kat Tabliye Tırmanışı)
                cmds[k, 0] = float(self.rng.uniform(-0.35, 0.72))
            elif p < 0.68:
                # %12 Saf Yengeç (Lateral Strafe / Dar Yarık Geçişi)
                cmds[k, 1] = float(self.rng.uniform(-0.40, 0.40))
            else:
                # %32 Çok Yönlü Kombine Çevik Dönüş + Asimetrik Dar Koridor (Sol/Sağ alphaL, alphaR) Komutları
                cmds[k, 0] = float(self.rng.uniform(-0.25, 0.65))
                cmds[k, 1] = float(self.rng.uniform(-0.25, 0.25))
                cmds[k, 2] = float(self.rng.uniform(-1.55, 1.55))
                if self.rng.random() < 0.55:
                    cmds[k, 3] = float(self.rng.choice([0.0, 0.0, -0.02, -0.04]))  # Ayaklar üzerinde dik dar duruş
                    cmds[k, 4] = float(self.rng.uniform(0.0, 0.85))  # alphaL sol kanat sıkışması
                    cmds[k, 5] = float(self.rng.uniform(0.0, 0.85))  # alphaR sağ kanat sıkışması

        self.commands[env_ids] = cmds

    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Verilen (x, y) koordinatlarının altındaki 3B açılı NIST Stepfield / merdiven
        yüksekliğini (z) vektörize olarak hesaplar.
        """
        z_out = np.zeros_like(x, dtype=np.float64)
        for s in self.rubble_slabs:
            cx, cy, hx, hy, top_z, yaw = s
            dx = x - cx
            dy = y - cy
            c = np.cos(yaw)
            sn = np.sin(yaw)
            lx = c * dx + sn * dy
            ly = -sn * dx + c * dy
            inside = (np.abs(lx) <= hx + 0.02) & (np.abs(ly) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def get_grid_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """2.5D ToF algı ızgarası için yürünebilir zemin + dar tünel yan duvar yüksekliklerini döner."""
        z_out = self.get_terrain_z(x, y)
        for s in self.wall_slabs:
            cx, cy, hx, hy, top_z, _ = s
            inside = (np.abs(x - cx) <= hx + 0.02) & (np.abs(y - cy) <= hy + 0.02)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        n = len(env_ids)
        if n == 0:
            return

        st = np.zeros((n, self.state_size), dtype=np.float64)
        if randomize:
            # %20 dar koridor, %15 düz, %20 NIST 3B moloz, %20 Mini-Spider merdiven, %25 dik mantle basamağı (4.5-10.5cm)
            zone_u = self.rng.random(n)
            mantle_edges = self.rng.choice(np.array([5.30, 6.10, 6.90, 7.70]), size=n)
            sx_mantle = mantle_edges + self.rng.uniform(-0.26, 0.08, size=n)
            sx = np.where(
                zone_u < 0.20,
                self.rng.uniform(-2.05, -0.75, size=n),
                np.where(
                    zone_u < 0.35,
                    self.rng.uniform(-0.35, 0.45, size=n),
                    np.where(
                        zone_u < 0.55,
                        self.rng.uniform(0.50, 2.50, size=n),
                        np.where(
                            zone_u < 0.75,
                            self.rng.uniform(2.68, 4.65, size=n),
                            sx_mantle,
                        ),
                    ),
                ),
            )
            sy = np.where(
                zone_u < 0.20,
                self.rng.uniform(-0.025, 0.025, size=n),
                np.where(
                    zone_u < 0.35,
                    self.rng.uniform(-0.20, 0.20, size=n),
                    np.where(
                        zone_u < 0.55,
                        self.rng.uniform(-0.30, 0.30, size=n),
                        np.where(
                            zone_u < 0.75,
                            self.rng.uniform(-0.28, 0.28, size=n),
                            self.rng.uniform(-0.10, 0.10, size=n),
                        ),
                    ),
                ),
            )
            gz = np.maximum.reduce([
                self.get_terrain_z(sx + dx, sy + dy)
                for dx in (-0.20, -0.10, 0.0, 0.10, 0.20)
                for dy in (-0.12, 0.0, 0.12)
            ])
            st[:, 1] = sx
            st[:, 2] = sy
            st[:, 3] = gz + 0.075 + self.rng.uniform(-0.002, 0.006, size=n)
        else:
            st[:, 3] = 0.072
        # qpos[3:7] (quat w, x, y, z) -> st[:, 4:8]
        st[:, 4] = 1.0
        # qpos[7:25] (joints) -> st[:, 8:26]
        noise_q = self.rng.uniform(-0.04, 0.04, size=(n, 18)) if randomize else 0.0
        st[:, 8:26] = self.default_pose[None, :] + noise_q

        self.states[env_ids] = st
        self.sim_time[env_ids] = self.rng.uniform(0.0, 0.66, size=n) if randomize else 0.0
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True

        if randomize:
            self.vin_nom[env_ids] = self.rng.uniform(10.2, 13.0, size=n)
            self.vin_drop_gain[env_ids] = self.rng.uniform(0.008, 0.020, size=n)
            self.kp_scale[env_ids] = self.rng.uniform(0.85, 1.15, size=(n, 18))
            self.kd_scale[env_ids] = self.rng.uniform(0.85, 1.15, size=(n, 18))
            self.encoder_bias[env_ids] = self.rng.uniform(-0.020, 0.020, size=(n, 18))
            # Yanan enkaz termal direnç artışı (R = 1.00 .. 1.70 Ohm) + tek bacak aşırı ısınma güç kaybı
            self.motor_r_thermal[env_ids] = self.rng.uniform(1.00, 1.70, size=(n, 18))
            derate = np.ones((n, 18), dtype=np.float64)
            hot_mask = self.rng.random(n) < 0.25
            for idx_k in np.nonzero(hot_mask)[0]:
                hot_leg = int(self.rng.integers(0, 6))
                derate[idx_k, hot_leg * 3 : (hot_leg + 1) * 3] = self.rng.uniform(0.50, 0.68)
            self.thermal_derate[env_ids] = derate
            self.ice_slip_env[env_ids] = self.rng.random(n) < 0.25
            self.rebar_snag_env[env_ids] = self.rng.random(n) < 0.25
        else:
            self.vin_nom[env_ids] = 12.0
            self.vin_drop_gain[env_ids] = 0.012
            self.kp_scale[env_ids] = 1.0
            self.kd_scale[env_ids] = 1.0
            self.encoder_bias[env_ids] = 0.0
            self.motor_r_thermal[env_ids] = 1.05
            self.thermal_derate[env_ids] = 1.0
            self.ice_slip_env[env_ids] = False
            self.rebar_snag_env[env_ids] = False

        self.sample_commands(env_ids)
        self.update_corridor_tof_commands()

    def update_corridor_tof_commands(self) -> None:
        """Fiziksel dar koridor (-2.05 <= x <= -0.45) ToF sinyali ve merdiven bölgesi (2.75 <= x <= 4.70) ileri tırmanış komutu."""
        qpos = self.states[:, 1:26]
        sx = qpos[:, 0]
        sy = qpos[:, 1]
        in_corr = (sx >= -2.05) & (sx <= -0.45) & (np.abs(sy) < 0.22)
        if np.any(in_corr):
            w, x, y, z = qpos[in_corr, 3], qpos[in_corr, 4], qpos[in_corr, 5], qpos[in_corr, 6]
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            d_left = np.maximum(0.02, 0.140 - sy[in_corr])
            d_right = np.maximum(0.02, 0.140 + sy[in_corr])
            alpha_l = np.clip((0.18 - d_left) / 0.09, 0.0, 1.0)
            alpha_r = np.clip((0.18 - d_right) / 0.09, 0.0, 1.0)

            self.commands[in_corr, 0] = np.clip(self.commands[in_corr, 0], 0.28, 0.55)
            self.commands[in_corr, 1] = 0.0
            self.commands[in_corr, 2] = np.clip(-1.5 * sy[in_corr] - 1.2 * yaw, -0.45, 0.45)
            self.commands[in_corr, 3] = (-0.04 * np.maximum(alpha_l, alpha_r)).astype(np.float32)
            self.commands[in_corr, 4] = alpha_l.astype(np.float32)
            self.commands[in_corr, 5] = alpha_r.astype(np.float32)

        in_stairs = (sx >= 2.68) & (sx <= 4.70)
        if np.any(in_stairs):
            w_s, x_s, y_s, z_s = qpos[in_stairs, 3], qpos[in_stairs, 4], qpos[in_stairs, 5], qpos[in_stairs, 6]
            yaw_s = np.arctan2(2.0 * (w_s * z_s + x_s * y_s), 1.0 - 2.0 * (y_s * y_s + z_s * z_s))
            stair_vx = np.where(self.commands[in_stairs, 0] < 0.35, 0.58, self.commands[in_stairs, 0])
            self.commands[in_stairs, 0] = np.clip(stair_vx, 0.45, 0.68)
            self.commands[in_stairs, 1] = np.where(
                np.abs(sy[in_stairs]) > 0.16,
                np.clip(-0.8 * sy[in_stairs], -0.25, 0.25),
                0.0,
            )
            self.commands[in_stairs, 2] = np.clip(-1.5 * sy[in_stairs] - 1.1 * yaw_s, -0.55, 0.55)
            self.commands[in_stairs, 3:6] = 0.0

        in_mantle = (sx >= 4.90) & (sx <= 8.30)
        if np.any(in_mantle):
            w_m, x_m, y_m, z_m = qpos[in_mantle, 3], qpos[in_mantle, 4], qpos[in_mantle, 5], qpos[in_mantle, 6]
            yaw_m = np.arctan2(2.0 * (w_m * z_m + x_m * y_m), 1.0 - 2.0 * (y_m * y_m + z_m * z_m))
            mantle_vx = np.where(self.commands[in_mantle, 0] < 0.40, 0.48, self.commands[in_mantle, 0])
            self.commands[in_mantle, 0] = np.clip(mantle_vx, 0.42, 0.55)
            self.commands[in_mantle, 1] = 0.0
            self.commands[in_mantle, 2] = np.clip(-1.2 * sy[in_mantle] - 1.0 * yaw_m, -0.40, 0.40)
            self.commands[in_mantle, 3:6] = 0.0

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        132D Birleşik Algılı Actor Gözlemi (69 Proprioception + 63 Elevation Grid)
        + 147D Privileged Critic Gözlemi (Tam Vektörize).
        """
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]

        w = qpos[:, 3]
        x = qpos[:, 4]
        y = qpos[:, 5]
        z = qpos[:, 6]

        # Projected gravity
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        # Gövde yerel hızı (Privileged Critic için)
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

        # 63D Perceptive Elevation Grid (Robot gövde ekseninde [-0.10..+0.30]m x [-0.15..+0.15]m)
        gx_w = qpos[:, 0:1] + cy[:, None] * self.grid_local_x[None, :] - sy[:, None] * self.grid_local_y[None, :]
        gy_w = qpos[:, 1:2] + sy[:, None] * self.grid_local_x[None, :] + cy[:, None] * self.grid_local_y[None, :]
        grid_z = self.get_grid_terrain_z(gx_w, gy_w)
        delta_elev = np.clip((grid_z - qpos[:, 2:3]) + 0.074, -0.035, 0.35).astype(np.float32)

        if add_noise:
            base_ang_vel = base_ang_vel + self.rng.normal(0.0, 0.04, size=(N, 3)).astype(np.float32)
            proj_grav = proj_grav + self.rng.normal(0.0, 0.012, size=(N, 3)).astype(np.float32)
            joint_pos_rel = joint_pos_rel + self.rng.normal(0.0, 0.008, size=(N, 18)).astype(np.float32)
            joint_vel = joint_vel + self.rng.normal(0.0, 0.06, size=(N, 18)).astype(np.float32)
            delta_elev = delta_elev + self.rng.normal(0.0, 0.008, size=(N, 63)).astype(np.float32)

        # Gait phase clock (1.5 Hz)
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

        critic_priv = np.concatenate(
            [base_lin_vel, self.prev_contacts.astype(np.float32), self.foot_air_times],
            axis=-1,
        )
        critic_obs = np.concatenate([actor_obs, critic_priv], axis=-1)
        return actor_obs, critic_obs

    def compute_physical_reference_action(self) -> np.ndarray:
        """
        MuJoCo Jacobian doğrulamalı faz-bacak koordinasyonu + Ekskavatör Tırmanışı + Dar Koridor Katlanması.
        """
        N = self.num_envs
        vx = self.commands[:, 0:1]
        vy = self.commands[:, 1:2]
        wz = self.commands[:, 2:3]
        cmd_mag = np.maximum(np.maximum(np.abs(vx), np.abs(vy)), np.abs(wz))

        phase = (self.sim_time[:, None] * 1.85 + self.leg_phase_offsets[None, :]) % 1.0
        s = 2.0 * math.pi * phase

        # Asimetrik Örümcek Dar Yarık Katlanması & Duvar Yaslama
        alpha_l = np.clip(self.commands[:, 4:5], 0.0, 1.0)
        alpha_r = np.clip(self.commands[:, 5:6], 0.0, 1.0)
        alpha_leg = np.concatenate([alpha_l, alpha_r, alpha_l, alpha_r, alpha_l, alpha_r], axis=1)  # (N, 6)

        gait_atten = 1.0 - 0.25 * alpha_leg

        # Ekskavatör / Mantle Basamak Tırmanışı Tespiti (ön/orta/arka yerel yükseklik farkı)
        qpos = self.states[:, 1:26]
        sx, sy_pos = qpos[:, 0], qpos[:, 1]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)

        z_rear = np.maximum(
            self.get_terrain_z(sx - 0.14 * cy - 0.08 * sy, sy_pos - 0.14 * sy + 0.08 * cy),
            self.get_terrain_z(sx - 0.14 * cy + 0.08 * sy, sy_pos - 0.14 * sy - 0.08 * cy),
        )
        z_mid = np.maximum(
            self.get_terrain_z(sx - 0.08 * sy, sy_pos + 0.08 * cy),
            self.get_terrain_z(sx + 0.08 * sy, sy_pos - 0.08 * cy),
        )
        z_front = np.maximum(
            self.get_terrain_z(sx + 0.14 * cy, sy_pos + 0.14 * sy),
            self.get_terrain_z(sx + 0.22 * cy, sy_pos + 0.22 * sy),
        )

        open_gate = (np.maximum(self.commands[:, 4], self.commands[:, 5]) < 0.25) & (self.commands[:, 0] > 0.05)
        support_z = np.maximum(z_mid, z_rear)
        step_up_front = np.clip(z_front - support_z, 0.0, 0.14)
        step_any = np.clip(
            np.maximum(z_front, z_rear) - np.minimum(z_mid, np.minimum(z_front, z_rear)),
            0.0,
            0.095,
        )
        climb_gain = (np.clip(step_up_front / 0.032, 0.0, 1.0) * open_gate)[:, None]  # (N, 1)
        rough_gain = (np.clip(step_any / 0.025, 0.0, 1.0) * open_gate)[:, None]       # (N, 1)

        swing = np.maximum(0.0, np.sin(s))
        stance = np.maximum(0.0, -np.sin(s))
        vy_norm = np.clip(vy / 0.30, -1.0, 1.0)
        yaw_ratio = np.clip(wz / 1.50, -1.0, 1.0)
        hip_amp = 0.68 + 0.28 * rough_gain + 0.14 * np.abs(yaw_ratio)
        knee_amp = 0.36 + 0.32 * rough_gain + 0.08 * np.abs(yaw_ratio)
        hip_lift = self.up_sign[None, :] * (hip_amp * swing - 0.17 * stance) * gait_atten
        knee_lift = (
            self.up_sign[None, :] * (knee_amp * swing - 0.10 * stance)
            - np.cos(s) * 0.45 * vy_norm * self.lat_knee_sign[None, :]
        ) * gait_atten

        # Ekskavatör Tırmanışı (Fiziksel-Doğrulanmış Senkron Referans):
        # L2/R2 stance fazında gövde kaldırışı + L1/R1 swing fazında yüksek kanca / stance fazında çekiş + L3/R3 itiş
        hip_lift[:, 2:4] -= self.up_sign[None, 2:4] * (0.35 * stance[:, 2:4] * climb_gain)
        knee_lift[:, 2:4] -= self.up_sign[None, 2:4] * (0.20 * stance[:, 2:4] * climb_gain)
        hip_lift[:, 0:2] += (
            self.up_sign[None, 0:2] * (0.38 * swing[:, 0:2] * climb_gain)
            - self.up_sign[None, 0:2] * (0.20 * stance[:, 0:2] * climb_gain)
        )
        knee_lift[:, 0:2] += (
            self.up_sign[None, 0:2] * (0.35 * swing[:, 0:2] * climb_gain)
            - self.up_sign[None, 0:2] * (0.28 * stance[:, 0:2] * climb_gain)
        )
        hip_lift[:, 4:6] -= self.up_sign[None, 4:6] * (0.24 * stance[:, 4:6] * climb_gain)

        # İleri/Yanal/Yaw yönlendirmesi (Jacobian doğrulamalı eksen işaretleri)
        stride_fwd = (
            np.clip(vx / 0.55, -1.0, 1.0) * self.fwd_yaw_sign[None, :]
            + vy_norm * 0.85 * self.lat_yaw_sign[None, :]
        )
        stride_yaw = yaw_ratio * 1.15
        sweep_gain = 0.82 - 0.16 * climb_gain
        sweep = -np.cos(s) * (sweep_gain * stride_fwd + stride_yaw) * gait_atten

        yaw_tuck = np.array([-0.44, 0.44, 0.0, 0.0, 0.44, -0.44])[None, :] * alpha_leg
        hip_tuck = np.array([0.0, 0.0, 0.36, -0.36, 0.0, 0.0])[None, :] * alpha_leg
        knee_tuck = np.array([0.32, 0.32, -0.60, 0.60, -0.32, -0.32])[None, :] * alpha_leg

        active_mask = (cmd_mag >= 0.03).astype(np.float64)
        tuck_active = ((cmd_mag >= 0.03) | (alpha_leg > 0.05)).astype(np.float64)
        act_scale = 0.50 + 0.35 * climb_gain
        act = np.zeros((N, 18), dtype=np.float32)
        act[:, 0::3] = np.clip((sweep * active_mask + yaw_tuck * tuck_active) * act_scale, -1.0, 1.0)
        act[:, 1::3] = np.clip((hip_lift * active_mask + hip_tuck * tuck_active) * act_scale, -1.0, 1.0)
        act[:, 2::3] = np.clip((knee_lift * active_mask + knee_tuck * tuck_active) * act_scale, -1.0, 1.0)
        return act

    def step(self, actions: np.ndarray, apply_pushes: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(actions, -1.0, 1.0).astype(np.float64)
        pd_targets = self.default_pose[None, :] + act * 1.00

        # Rastgele dış darbe (Push Perturbations — her 150 adımda bir)
        if apply_pushes:
            push_mask = (self.step_counts > 0) & (self.step_counts % 150 == 0)
            if np.any(push_mask):
                n_push = int(np.sum(push_mask))
                ang = self.rng.uniform(0.0, 2.0 * math.pi, size=n_push)
                mag = self.rng.uniform(0.25, 0.55, size=n_push)
                self.states[push_mask, 26] += mag * np.cos(ang)
                self.states[push_mask, 27] += mag * np.sin(ang)

        # BAM M6 Elektromekanik Sabitler
        kt = 1.65
        R = 1.05
        ke = 0.72
        nom_stall = 12.0 * kt / R
        gear_scale = (self.effs / nom_stall)[None, :]  # (1, 18)

        ctrl_buf = np.zeros((N, 1, 18), dtype=np.float64)
        sens_last = None

        # 4 alt adım (200 Hz BAM M6 Motor Fiziği + Yanan Enkaz Termal Direnç + Demir Takılma & Buz Kayması)
        for _ in range(4):
            total_load = np.sum(np.abs(self.last_ctrl), axis=-1)  # (N,)
            v_eff = np.maximum(9.6, self.vin_nom - self.vin_drop_gain * total_load)[:, None]  # (N, 1)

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

            # İnşaat demirine (Rebar) takılma direnci: salınım fazındaki bacakta anlık karşı-direnç
            if apply_pushes and np.any(self.rebar_snag_env):
                snag_resist = -1.6 * np.clip(qvel, -1.5, 1.5) * self.rebar_snag_env[:, None] * (self.step_counts[:, None] % 25 < 4)
                tau_out = tau_out + snag_resist

            self.last_ctrl = tau_out
            ctrl_buf[:, 0, :] = tau_out

            st_out, sens_out = rollout.rollout(self.model, self.thread_datas, self.states, ctrl_buf)
            self.states = st_out[:, 0, :]
            sens_last = sens_out[:, 0, :]

        # Donmuş buzlu enkaz (Ice Slip): %25 ortamda mikro yatay kayma etkisi
        if apply_pushes and np.any(self.ice_slip_env):
            slip_ids = np.nonzero(self.ice_slip_env & (self.step_counts % 8 == 0))[0]
            if len(slip_ids) > 0:
                self.states[slip_ids, 26] += self.rng.normal(0.0, 0.08, size=len(slip_ids))
                self.states[slip_ids, 27] += self.rng.normal(0.0, 0.08, size=len(slip_ids))

        self.step_counts += 1
        self.sim_time += 0.02

        # Sensör verilerinden 6 ayağın 3B konumu (foot_x, foot_y, foot_z) ve yatay hızı (foot_vxy)
        foot_x = sens_last[:, 0:18:3]  # (N, 6)
        foot_y = sens_last[:, 1:18:3]  # (N, 6)
        foot_z = sens_last[:, 2:18:3]  # (N, 6)
        foot_vx = sens_last[:, 18:36:3]  # (N, 6)
        foot_vy = sens_last[:, 19:36:3]  # (N, 6)
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2  # (N, 6)

        # Her ayağın altındaki yerel enkaz/basamak yüksekliği (ground_z)
        ground_z = self.get_terrain_z(foot_x, foot_y)  # (N, 6)
        contacts = foot_z < (ground_z + 0.018)  # (N, 6)

        # Gözlem ve Fiziksel Ödül Hesabı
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
        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        cmd_body_h = self.commands[:, 3]
        cmd_pitch = self.commands[:, 4]  # alphaL (sol dar koridor sıkışması)
        cmd_roll = self.commands[:, 5]   # alphaR (sağ dar koridor sıkışması)

        fwd_mask = cmd_vx > 0.15
        self.last_vx_b = float(np.mean(vx_b[fwd_mask])) if np.any(fwd_mask) else float(np.mean(vx_b))
        self.last_clearance = float(np.mean(foot_z - ground_z))
        cmd_active = (np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03)

        # 1. Hız İlerleme & Sıfır-Kayma Yatay Dönüş Baskın Ödülü
        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_vel_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(
            cmd_vel_norm > 0.03,
            (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_vel_norm, 1e-4),
            0.0,
        )
        r_lin = np.where(
            cmd_vel_norm > 0.03,
            3.5 * np.exp(-err_lin / 0.12) + 2.5 * np.exp(-err_lin / 0.04) + 8.5 * np.clip(v_proj, -0.25, 0.70),
            np.where(~cmd_active, 1.5 * np.exp(-err_lin / 0.02), 2.5 * np.exp(-err_lin / 0.015) - 2.0 * np.minimum(err_lin, 0.5)),
        )

        err_yaw = (wz_b - cmd_wz) ** 2
        w_proj = wz_b * np.sign(cmd_wz)
        abs_cmd_wz = np.abs(cmd_wz)
        w_track_cap = abs_cmd_wz + 0.08
        r_yaw = np.where(
            abs_cmd_wz > 0.03,
            4.2 * np.exp(-err_yaw / 0.08)
            + 2.4 * np.exp(-err_yaw / 0.020)
            + 2.8 * np.clip(np.minimum(w_proj, w_track_cap), -0.5, 1.85),
            3.8 * np.exp(-err_yaw / 0.025) - 2.5 * np.minimum(err_yaw, 0.5),
        )
        lin_prog = np.clip(v_proj / np.maximum(cmd_vel_norm, 0.10), 0.0, 1.0)
        yaw_prog = np.clip(w_proj / np.maximum(abs_cmd_wz, 0.15), 0.0, 1.0)
        cmd_prog = np.where(
            (cmd_vel_norm > 0.03) & (abs_cmd_wz > 0.15),
            0.5 * lin_prog + 0.5 * yaw_prog,
            np.where(cmd_vel_norm > 0.03, lin_prog, yaw_prog),
        )
        move_gate = np.where(cmd_active, 0.10 + 0.90 * cmd_prog, 1.0)

        # 2. Ayak Havada Kalma Süresi (Feet Air Time) & Touchdown Ödülü
        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.30)
        r_air_touch = np.sum(np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.08), (clamped_air - 0.08) * 2.5, 0.0), axis=-1)

        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        # 3. Ayak Sürükleme Cezası + Ekskavatör Tırmanışı Asansör Refleksi
        p_slip = -0.15 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)

        # 60. yüzdelik (6 ayaktan en düşük 4. ayak): 1-2 ayak kenar/yarıktan boşluğa sarksa bile platformu korur,
        # 4 ayak düz zeminde olup 2 ön ayak dik duvara değdiğinde ise 0.0 m kalarak tam tırmanış farkını verir.
        support_z = np.percentile(ground_z, 60, axis=-1)
        eff_ground_z = np.maximum(ground_z, support_z[:, None] - 0.025)
        mean_ground_z = np.mean(eff_ground_z, axis=-1)
        step_elevation_diff = np.max(eff_ground_z, axis=-1) - np.min(eff_ground_z, axis=-1)
        elevator_boost = np.where((step_elevation_diff[:, None] > 0.015) | self.rebar_snag_env[:, None], 0.052, 0.035)

        front_step_z = np.maximum(
            self.get_terrain_z(qpos[:, 0] + 0.14 * cy, qpos[:, 1] + 0.14 * sy),
            self.get_terrain_z(qpos[:, 0] + 0.24 * cy, qpos[:, 1] + 0.24 * sy),
        )
        mid_z = 0.5 * (eff_ground_z[:, 2] + eff_ground_z[:, 3])
        rear_z = 0.5 * (eff_ground_z[:, 4] + eff_ground_z[:, 5])
        front_eff_z = 0.5 * (eff_ground_z[:, 0] + eff_ground_z[:, 1])
        raw_step_up = np.clip(np.maximum(front_eff_z, front_step_z) - np.maximum(mid_z, rear_z), 0.0, 0.120)
        step_up_front = np.clip(raw_step_up, 0.0, 0.050)
        step_up_mid = np.clip(mid_z - rear_z, 0.0, 0.050)
        in_squeeze = np.maximum(cmd_pitch, cmd_roll) > 0.25
        is_steep = (raw_step_up > 0.036) & (~in_squeeze) & (cmd_vx > 0.05)
        self.last_is_steep = is_steep

        leg_step_boost = np.stack(
            [
                0.70 * step_up_front,
                0.70 * step_up_front,
                0.60 * np.maximum(step_up_front, step_up_mid),
                0.60 * np.maximum(step_up_front, step_up_mid),
                0.70 * step_up_mid,
                0.70 * step_up_mid,
            ],
            axis=1,
        )

        phase = (self.sim_time[:, None] * 1.85 + self.leg_phase_offsets[None, :]) % 1.0
        target_swing_z = eff_ground_z + 0.014 + np.minimum(elevator_boost + leg_step_boost, 0.085) * np.maximum(0.0, np.sin(2.0 * math.pi * phase)) * cmd_active[:, None]
        r_clearance_raw = 1.05 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0010)
        r_clearance = np.where(is_steep, 0.0, r_clearance_raw)
        r_air_touch = np.where(is_steep, 0.0, r_air_touch)

        # 4. Gövde Çerçevesinde Yanal Ayak Genişliği (|foot_y_body|) + Duvar Yaslama / İlerleme Ödülü
        dfx = foot_x - qpos[:, 0:1]
        dfy = foot_y - qpos[:, 1:2]
        foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])
        alpha_l_c = np.clip(cmd_pitch, 0.0, 1.0)[:, None]
        alpha_r_c = np.clip(cmd_roll, 0.0, 1.0)[:, None]
        is_left_mask = np.array([[True, False, True, False, True, False]])
        alpha_leg_c = np.where(is_left_mask, alpha_l_c, alpha_r_c)
        nom_lat = np.array([[0.102, 0.102, 0.126, 0.126, 0.102, 0.102]])
        squeeze_lat = np.array([[0.072, 0.072, 0.104, 0.104, 0.072, 0.072]])
        target_lat = nom_lat - (nom_lat - squeeze_lat) * alpha_leg_c
        r_foot_place = 0.85 * np.exp(-np.mean((foot_y_body - target_lat) ** 2, axis=-1) / 0.0012)
        max_wall_y = 0.145 - 0.025 * alpha_leg_c
        p_wall_over = -2.5 * np.sum(np.maximum(0.0, foot_y_body - max_wall_y) ** 2, axis=-1)
        r_wall_brace = np.where(in_squeeze & (vx_b > 0.15), 0.75 * np.clip(vx_b / 0.40, 0.0, 1.2), 0.0)

        # 5. Arazi Eğimine Gövde Uyumu + Ekskavatör/Mantle Tırmanışı Ödülü + Jerk Cezası
        front_z = np.maximum(front_eff_z, front_step_z)
        left_z = (eff_ground_z[:, 0] + eff_ground_z[:, 2] + eff_ground_z[:, 4]) / 3.0
        right_z = (eff_ground_z[:, 1] + eff_ground_z[:, 3] + eff_ground_z[:, 5]) / 3.0

        terrain_pitch_gx = np.clip((front_z - rear_z) / 0.18, -0.38, 0.38)
        terrain_roll_gy = np.clip(-(left_z - right_z) / 0.24, -0.30, 0.30)

        r_upright_flat = 1.45 * np.exp(-((gx - terrain_pitch_gx) ** 2 + (gy - terrain_roll_gy) ** 2) / 0.055)
        # Dik basamakta (is_steep) burun +40° yukarı kalkabilir; sadece yana devrilmeyi (roll) ve aşırı geriye devrilmeyi tut
        steep_pitch_excess = np.maximum(0.0, np.abs(gx) - 0.65) ** 2
        r_upright_steep = 1.25 * np.exp(-(steep_pitch_excess + (gy - terrain_roll_gy) ** 2) / 0.045)
        r_upright = np.where(is_steep, r_upright_steep, r_upright_flat)

        target_torso_h = np.where(
            is_steep,
            front_step_z + 0.072,
            mean_ground_z + 0.070 + cmd_body_h * 0.25 + 0.35 * step_up_front,
        )
        r_height = np.where(is_steep, 1.60, 0.75) * np.exp(-((torso_z - target_torso_h) ** 2) / np.where(is_steep, 0.0025, 0.0009))

        is_stair_climb = ((step_up_front > 0.008) | (step_up_mid > 0.008)) & (~is_steep)
        front_hooked = np.mean(foot_z[:, 0:2] >= (front_step_z[:, None] - 0.008), axis=-1)
        both_front_high = np.minimum(foot_z[:, 0], foot_z[:, 1]) >= (front_step_z - 0.010)
        r_excavator_climb = np.where(
            is_stair_climb & (~in_squeeze),
            1.8 * np.clip(vx_b / np.maximum(cmd_vx, 0.15), -0.2, 1.2) + 0.75 * front_hooked,
            0.0,
        )
        vel_gate = np.clip((vx_b + 0.02) / 0.22, 0.0, 1.2)
        r_mantle_climb = np.where(
            is_steep,
            3.2 * np.clip(vx_b / np.maximum(cmd_vx, 0.20), -0.2, 1.3)
            + (1.6 * front_hooked + 1.2 * both_front_high.astype(np.float32)) * vel_gate
            + 2.5 * np.where(front_hooked > 0.4, np.clip(vx_b / 0.30, 0.0, 1.2), 0.0),
            0.0,
        )

        p_action_rate = -0.045 * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.020 * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_torque = -0.00015 * np.mean(self.last_ctrl ** 2, axis=-1)

        # Durma komutunda (cmd=0) hareketsizlik bonusu + Tek ayak boştayken tereddüt/yerinde debelenme cezası
        r_stand_still = np.where(~cmd_active, 0.8 * np.exp(-(vx_b ** 2 + vy_b ** 2 + wz_b ** 2) / 0.02), 0.0)
        p_hesitate = np.where((cmd_vx > 0.15) & (vx_b < 0.08) & (~is_steep) & (raw_step_up < 0.015), -1.0, 0.0)

        rewards = (
            r_lin
            + r_yaw
            + r_air_touch
            + move_gate * (r_clearance + r_foot_place + r_upright + r_height)
            + r_excavator_climb
            + r_mantle_climb
            + p_wall_over
            + r_wall_brace
            + p_slip
            + p_action_rate
            + p_jerk
            + p_torque
            + r_stand_still
            + p_hesitate
        ).astype(np.float32)

        # Sonlanma (Dik basamak tırmanışında +45° dikilmeye ve karın sürtünmesine izin ver, devrilmeyi bitir)
        min_ground_ref = np.minimum(support_z, np.minimum(mid_z, rear_z)) + 0.022
        gz_limit = np.where(is_steep, -0.18, -0.42)
        fell = (torso_z < min_ground_ref) | (gz > gz_limit) | (~np.isfinite(torso_z))
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        rewards = np.where(fell, rewards - 5.0, rewards)

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)

        # Biten ortamları anında sıfırla
        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        # Ara komutu yeniden örnekleme (yalnızca eğitimde her 150 adımda bir yeni hız komutu)
        if apply_pushes:
            resample_ids = np.nonzero((self.step_counts > 0) & (self.step_counts % 150 == 0))[0]
            if len(resample_ids) > 0:
                self.sample_commands(resample_ids)

        self.update_corridor_tof_commands()
        actor_obs, critic_obs = self.get_observations(add_noise=True)
        return actor_obs, critic_obs, rewards, dones.astype(np.float32)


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
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.8))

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
        std = torch.exp(torch.clamp(self.actor_logstd, -2.8, -1.2)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic_net(critic_obs).squeeze(-1)
        return action, log_prob, entropy, value


def export_hexapod_policy(
    model: AsymmetricActorCritic,
    obs_rms: RunningMeanStd,
    robot_yaml_path: Path,
    out_paths: List[Path],
    total_steps: int,
    slot: str = "walk",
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
    robot_hash = compute_file_sha256(robot_yaml_path)
    weights_sha = compute_dict_sha256(weights_dict)

    obs_spec_dicts = [
        {
            "term": t.term,
            "dim": t.dim,
            "scale": t.scale,
            "clip": t.clip,
            "real_sensor": t.real_sensor,
        }
        for t in HEXAPOD_OBS_SPEC
    ]

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": "hexapod_6leg",
        "robot_hash": robot_hash,
        "kind": "perpetual",
        "slot": slot,
        "description": f"Hexapod 18-DOF Mini-Spider Unified PPO + Mirror + BAM ({total_steps:,} steps)",
        "obs_spec": obs_spec_dicts,
        "action_spec": {
            "type": "pd_target_offset",
            "dim": 18,
            "scale": 1.00,
            "clip": 1.0,
        },
        "normalizer": {
            "mean": obs_rms.mean.tolist(),
            "var": obs_rms.var.tolist(),
            "eps": 1e-8,
        },
        "control": {
            "physics_dt": 0.005,
            "decimation": 4,
        },
        "network": {
            "layers": [
                {"in_dim": 132, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 18, "type": "dense", "units": 18, "act": "identity"},
            ]
        },
        "weights_sha256": weights_sha,
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    json_str = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json_str, encoding="utf-8")


_LEG_SWAP_IDX = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 15, 16, 17, 12, 13, 14]
_LEG_MIRROR_SIGNS = [
    -1.0,  1.0,  1.0,
    -1.0,  1.0,  1.0,
    -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0,
    -1.0,  1.0,  1.0,
    -1.0,  1.0,  1.0,
]


def compute_mirror_loss(
    model: AsymmetricActorCritic,
    obs_norm_b: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    swap_idx_t: torch.Tensor,
    mirror_signs_t: torch.Tensor,
) -> torch.Tensor:
    """
    ETH RSL 2024/2025 Morfolojik Sol/Sağ Simetri Kaybı:
    || pi(s) - M_a(pi(M_s(s))) ||^2
    """
    raw = obs_norm_b * obs_std_t + obs_mean_t
    raw_m = raw.clone()
    raw_m[:, 0] = -raw[:, 0]
    raw_m[:, 2] = -raw[:, 2]
    raw_m[:, 4] = -raw[:, 4]
    raw_m[:, 7] = -raw[:, 7]
    raw_m[:, 8] = -raw[:, 8]
    raw_m[:, 10] = raw[:, 11]
    raw_m[:, 11] = raw[:, 10]

    for start in (13, 31, 49):
        seg = raw[:, start : start + 18]
        raw_m[:, start : start + 18] = seg[:, swap_idx_t] * mirror_signs_t

    raw_m[:, 67:69] = -raw[:, 67:69]
    raw_m[:, 69:132] = raw[:, 69:132].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    norm_m = torch.clamp((raw_m - obs_mean_t) / obs_std_t, -5.0, 5.0)

    act_orig = model(obs_norm_b)
    act_from_mirror = model(norm_m)
    act_mirrored = act_from_mirror[:, swap_idx_t] * mirror_signs_t
    return torch.mean((act_orig - act_mirrored) ** 2)


def sync_auxiliary_slot_policies(
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    yaml_path: Path,
    global_steps: int,
) -> None:
    """Web Demo içindeki yardımcı slotları yeni Mini-Spider 132D algılı politika ile senkronize eder."""
    assets_hex = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod"
    assets_pol = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies"
    art_pol = WORKSPACE_ROOT / "artifacts" / "policies"
    for slot_name in ("climb", "crouch", "prowl", "threat"):
        targets = [
            assets_hex / f"policy_{slot_name}.json",
            assets_pol / f"policy_hexapod_{slot_name}.json",
            art_pol / f"policy_hexapod_{slot_name}.json",
        ]
        export_hexapod_policy(model, actor_rms, yaml_path, targets, global_steps, slot=slot_name)


def train_5m_pure_rl(total_target_steps: int = 1_000_000, resume_path: str | None = None, no_guidance: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "model.xml"
    yaml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "robot.yaml"

    num_envs = 512
    rollout_steps = 64  # 512 * 64 = 32,768 policy steps per PPO update!
    steps_per_update = num_envs * rollout_steps
    start_steps = 0
    num_updates = max(1, total_target_steps // steps_per_update)

    print("=" * 86, flush=True)
    print("  CAT-MORPH MINI-SPIDER (1.35 kg) BİRLEŞİK TAKTİK PPO + MİRROR LOSS EĞİTİMİ", flush=True)
    print(f"  Cihaz: {device} | Paralel Ortam: {num_envs} (20 CPU Thread C++ mujoco.rollout)", flush=True)
    print(f"  Hedef: {num_updates * steps_per_update:,} Politika Adımı ({num_updates * steps_per_update * 4:,} Fizik Adımı)", flush=True)
    print("=" * 86, flush=True)

    env = BatchedHexapodRolloutEnv(xml_path, yaml_path, num_envs=num_envs, num_threads=20)
    model = AsymmetricActorCritic(132, 147, 18).to(device)

    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(147,))
    resumed = False
    if resume_path and Path(resume_path).exists():
        with open(resume_path, "r", encoding="utf-8") as rf:
            r_art = json.load(rf)
        r_norm = r_art["manifest"]["normalizer"]
        actor_rms.mean = np.array(r_norm["mean"], dtype=np.float64)
        actor_rms.var = np.array(r_norm["var"], dtype=np.float64)
        actor_rms.count = 1_500_000.0
        rw = r_art["weights"]
        with torch.no_grad():
            model.actor_net[0].weight.copy_(torch.tensor(rw["layer_0_w"], dtype=torch.float32, device=device))
            model.actor_net[0].bias.copy_(torch.tensor(rw["layer_0_b"], dtype=torch.float32, device=device))
            model.actor_net[2].weight.copy_(torch.tensor(rw["layer_1_w"], dtype=torch.float32, device=device))
            model.actor_net[2].bias.copy_(torch.tensor(rw["layer_1_b"], dtype=torch.float32, device=device))
            model.actor_net[4].weight.copy_(torch.tensor(rw["layer_2_w"], dtype=torch.float32, device=device))
            model.actor_net[4].bias.copy_(torch.tensor(rw["layer_2_b"], dtype=torch.float32, device=device))
        resumed = True
        print(f"  [*] Warm-start: {resume_path} ağırlıkları ve normalizer yüklendi (saf PPO ince ayarı)!", flush=True)
    else:
        print("  [*] 1.35 kg Mini-Spider 132D Birleşik Algılı RL morfolojisi için sıfırdan eğitim başlatılıyor!", flush=True)

    optimizer = optim.Adam(model.parameters(), lr=8.0e-4, eps=1e-5)
    mse_loss = nn.MSELoss()
    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_LEG_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)

    global_steps = start_steps
    next_checkpoint = 1_000_000
    best_mean_reward = -1e9
    t_start = time.time()

    out_paths = [
        WORKSPACE_ROOT / "artifacts" / "policies" / "policy_hexapod_walk.json",
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod" / "policy_walk.json",
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies" / "policy_hexapod_walk.json",
    ]

    critic_warmup = min(10, max(2, num_updates // 8)) if resumed else 0
    lr_base = 3.5e-4 if resumed else 8.0e-4

    for upd in range(1, num_updates + 1):
        frac = 1.0 - max(0, upd - critic_warmup - 1) / max(1, num_updates - critic_warmup)
        lr_now = 8.0e-4 if upd <= critic_warmup else lr_base * max(0.20, frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Kinematik referans + Mirror Symmetry ile eşzamanlı PPO eğitimi
        # Warm-start varsa: önce Critic ısınması, sonra özellikle yüksek yaw adımlarına hafif rehberlik -> 0 saf PPO
        if upd <= critic_warmup or no_guidance:
            guidance_coef = 0.0
        else:
            g_prog = (upd - critic_warmup - 1) / max(1.0, (num_updates - critic_warmup) * 0.55)
            guidance_coef = (0.45 if resumed else 1.80) * max(0.0, 1.0 - g_prog)

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 147), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_ref = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_ref_w = torch.ones((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_non_steep = torch.ones((rollout_steps, num_envs), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            actor_rms.update(cur_a_obs)
            critic_rms.update(cur_c_obs)

            na = actor_rms.normalize(cur_a_obs)
            nc = critic_rms.normalize(cur_c_obs)
            na_t = torch.tensor(na, dtype=torch.float32, device=device)
            nc_t = torch.tensor(nc, dtype=torch.float32, device=device)

            if guidance_coef > 0.0:
                ref_np = env.compute_physical_reference_action()
                ro_ref[step] = torch.tensor(ref_np, dtype=torch.float32, device=device)
                if resumed:
                    yaw_focus = np.where(np.abs(env.commands[:, 2]) > 0.50, 1.40, 0.15).astype(np.float32)
                    ro_ref_w[step] = torch.tensor(yaw_focus, dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            act_np = act_t.cpu().numpy()
            next_a_obs, next_c_obs, rew_np, done_np = env.step(act_np, apply_pushes=True)

            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            ro_non_steep[step] = torch.tensor((~env.last_is_steep).astype(np.float32), dtype=torch.float32, device=device)

            cur_a_obs = next_a_obs
            cur_c_obs = next_c_obs

        global_steps += steps_per_update

        # GAE (Generalized Advantage Estimation)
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
        b_c = ro_c.reshape(-1, 147)
        b_act = ro_act.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_ref = ro_ref.reshape(-1, 18)
        b_ref_w = ro_ref_w.reshape(-1)
        b_non_steep = ro_non_steep.reshape(-1)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        batch_size = b_a.shape[0]
        minibatch_size = 1024
        inds = np.arange(batch_size)
        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)

        for _ in range(4):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                if upd <= critic_warmup:
                    new_val = model.get_value(b_c[mb]).squeeze(-1)
                    loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    optimizer.step()
                    continue

                _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                logratio = new_lp - b_lp[mb]
                ratio = logratio.exp()

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                sym_loss = compute_mirror_loss(model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t)

                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean() + 6.5 * sym_loss
                if guidance_coef > 0.0:
                    pred_mean = model(b_a[mb])
                    ref_sq = ((pred_mean - b_ref[mb]) ** 2).mean(dim=-1) * b_ref_w[mb]
                    ref_loss = 18.0 * ref_sq.mean()
                    loss = loss + guidance_coef * ref_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        elapsed = time.time() - t_start
        steps_done = global_steps - start_steps
        sps = int(steps_done / max(elapsed, 1e-3))

        if upd % 2 == 0 or global_steps >= next_checkpoint or upd == num_updates:
            print(
                f"  Update {upd:3d}/{num_updates} | Adım: {global_steps:8,d} / {num_updates * steps_per_update:,} "
                f"({global_steps*4:10,d} fizik) | Ödül: {mean_rew:+.3f} | İleri Hız: {env.last_vx_b:+.2f} m/s | Açıklık: {env.last_clearance*100:.1f} cm | Hız: {sps:,} adım/sn | Mirror+PPO",
                flush=True,
            )

        if mean_rew > best_mean_reward and upd > critic_warmup and steps_done >= 250_000:
            best_mean_reward = mean_rew
            export_hexapod_policy(model, actor_rms, yaml_path, out_paths, global_steps)
            sync_auxiliary_slot_policies(model, actor_rms, yaml_path, global_steps)

        if global_steps >= next_checkpoint:
            tag = f"{next_checkpoint / 1_000_000:.1f}m".replace(".0m", "m")
            ckpt_path = WORKSPACE_ROOT / "artifacts" / "policies" / f"policy_hexapod_walk_{tag}.json"
            export_hexapod_policy(model, actor_rms, yaml_path, [ckpt_path] + out_paths, global_steps)
            print(f"  [CHECKPOINT] {global_steps:,} adım ({global_steps*4:,} fizik) kaydedildi -> {ckpt_path.name}", flush=True)
            next_checkpoint += 1_000_000

    export_hexapod_policy(model, actor_rms, yaml_path, out_paths, global_steps)
    sync_auxiliary_slot_policies(model, actor_rms, yaml_path, global_steps)
    total_time = time.time() - t_start
    print("=" * 86, flush=True)
    print(f"  [TAMAMLANDI] {global_steps:,} Politika Adımı ({global_steps*4:,} Fizik Adımı) {total_time:.1f} saniyede bitti!", flush=True)
    print("=" * 86, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000_000, help="Toplam politika adımı")
    parser.add_argument("--resume", type=str, default=None, help="Warm-start policy JSON yolu")
    parser.add_argument("--no-guidance", action="store_true", help="Referans kinematik kaybı olmadan saf PPO + Mirror ince ayarı")
    args = parser.parse_args()
    train_5m_pure_rl(total_target_steps=args.steps, resume_path=args.resume, no_guidance=args.no_guidance)

