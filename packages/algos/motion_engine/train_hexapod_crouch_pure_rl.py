"""
Hexapod (6-Bacak, 18-DOF) Özel Menfez ve Basık Tünel Sürünme Politikası (Dedicated Crouch / Tunnel Crawl Policy)
----------------------------------------------------------------------------------------------------------------
Proje Standartları:
- %100 SAF PPO (Öğretmen Yok, Taklit Yok, DAgger Yok, Asymmetric Critic)
- BAM M6 Elektromekanik Aktüatör Modeli (kt/R, PWM Duty, Doğal Back-EMF, Termal Direnç, Voltaj Düşüşü)
- 20 Çekirdek CPU OpenMP (mujoco.rollout C++) + RTX CUDA Batched PPO (512 Paralel Ortam)
- %100 Kör Proprioception (Gözlemde LiDAR/Kamera YOK! Sadece Eklem Direnci, Enkoder ve IMU)
- Basık Gövde Kotu (Crouch Clearance = 8.5 cm) & Geniş Açılmış Bacaklar (Yassı Sürünüş)
- Tünel Tavanına Çarpma Koruması (z_top < 15.5 cm Tavan Limiti) ile Hızlı Tünel Geçişi (0.45 m/s)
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
    xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text)


class BatchedHexapodCrouchEnv:
    """
    Özel Menfez ve Basık Tünel Sürünüş Ortamı:
    Tünel tavan yüksekliği 16.5 cm'dir. Robot bacaklarını dışa açıp gövdesini 8.5 cm'ye bastırarak
    tavanla temas etmeden dar deliklerden ve tünellerden sürünerek hızla geçmeyi öğrenir.
    """

    def __init__(self, xml_path: Path, robot_yaml_path: Path, num_envs: int = 512, num_threads: int = 20):
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.robot_spec = load_robot_spec(robot_yaml_path)
        self.num_dof = 18

        self.model = build_rollout_model_with_foot_sensors(xml_path)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        # Doğal Yassı Sürünüş Duruşu (Crouch Posture):
        # Hip femuru yukarı/yatay çeker (-0.42), Knee tibiayı dışa uzatır (+0.05)
        # Gövde yüksekliği doğal olarak 8.5 cm'ye iner.
        self.default_pose = np.array([
            0.0, -0.42, 0.05,   # L1
            0.0, -0.42, 0.05,   # R1
            0.0, -0.42, 0.05,   # L2
            0.0, -0.42, 0.05,   # R2
            0.0, -0.42, 0.05,   # L3
            0.0, -0.42, 0.05,   # R3
        ], dtype=np.float64)

        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)

        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)

        self.rng = np.random.default_rng(777)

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
        self.last_torso_h = 0.0

        self.reset_envs(np.arange(num_envs))

    def sample_commands(self, env_ids: np.ndarray) -> None:
        n = len(env_ids)
        cmds = np.zeros((n, 7), dtype=np.float32)
        # Menfez içi hızlı doğrusal sürünme ve hafif manevra:
        cmds[:, 0] = self.rng.uniform(0.30, 0.55, size=n)  # vx (hızlı sürünüş)
        cmds[:, 1] = self.rng.uniform(-0.10, 0.10, size=n) # vy
        cmds[:, 2] = self.rng.uniform(-0.25, 0.25, size=n) # yaw
        cmds[:, 3] = -0.12                                 # posture: Basık Menfez Kotu (-12 cm)
        cmds[:, 4] = 0.0
        cmds[:, 5] = 0.0
        cmds[:, 6] = 5.0                                   # mode: Crouch
        self.commands[env_ids] = cmds

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        n = len(env_ids)
        if n == 0:
            return

        st = np.zeros((n, self.state_size), dtype=np.float64)
        if randomize:
            # Ortamlar menfez tüneli girişi ve içi (x: 0.8m -> 2.6m, y: -0.22m -> 0.22m)
            sx = self.rng.uniform(0.60, 2.40, size=n)
            sy = self.rng.uniform(-0.20, 0.20, size=n)
            st[:, 1] = sx
            st[:, 2] = sy
            st[:, 3] = 0.088 + self.rng.uniform(-0.003, 0.005, size=n) # 8.8 cm basık gövde kotu
        else:
            st[:, 1] = 1.0
            st[:, 2] = 0.0
            st[:, 3] = 0.088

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
            self.vin_nom[env_ids] = self.rng.uniform(11.5, 12.3, size=n)
            self.vin_drop_gain[env_ids] = self.rng.uniform(0.008, 0.016, size=n)
            self.kp_scale[env_ids] = self.rng.uniform(0.90, 1.10, size=(n, 18))
            self.kd_scale[env_ids] = self.rng.uniform(0.90, 1.10, size=(n, 18))
            self.encoder_bias[env_ids] = self.rng.uniform(-0.012, 0.012, size=(n, 18))
            self.motor_r_thermal[env_ids] = self.rng.uniform(1.00, 1.45, size=(n, 18))

        self.sample_commands(env_ids)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]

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

        # 69D Actor Gözlemi (LiDAR YOK, %100 KÖR)
        actor_obs = np.zeros((N, 69), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase

        # 84D Privileged Critic Gözlemi (Asymmetric Critic)
        critic_obs = np.zeros((N, 84), dtype=np.float32)
        critic_obs[:, 0:69] = actor_obs
        critic_obs[:, 69:72] = base_lin_vel
        critic_obs[:, 72:78] = self.foot_air_times
        critic_obs[:, 78:84] = np.where(self.prev_contacts, 1.0, 0.0)

        return actor_obs, critic_obs

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(action, -1.0, 1.0).astype(np.float64)

        pd_targets = self.default_pose[None, :] + act * 0.50

        # BAM M6 Elektromekanik Sabitler
        kt = 1.65
        R = 1.05
        ke = 0.72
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

        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
        foot_vz = sens_last[:, 20:36:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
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

        contacts = (foot_z < 0.024) & (np.abs(foot_vz) < 0.25)

        self.last_vx_b = float(np.mean(vx_b))
        self.last_torso_h = float(np.mean(torso_z))

        # ==================== ÖZEL MENFEZ SÜRÜNME ÖDÜLLERİ ====================
        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]

        # 1. İLERLEME ANA ÖDÜLDÜR (Stall Trap Koruması: Durmak Kesinlikle Cezalandırılır)
        # Geniş bantlı hız takibi + doğrudan ileri ilerleme oranı + durma cezası
        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        r_track = 2.0 * np.exp(-err_lin / 0.25)
        progress_ratio = np.clip(vx_b / np.maximum(cmd_vx, 0.05), -1.0, 1.2)
        r_progress = 4.0 * progress_ratio
        p_stall = np.where((self.step_counts > 25) & (vx_b < 0.3 * cmd_vx), -1.5, 0.0)
        r_lin = r_track + r_progress + p_stall

        err_yaw = (wz_b - cmd_wz) ** 2
        r_yaw = 1.8 * np.exp(-err_yaw / 0.10)

        # 2. Touchdown ve Sürünüş Fazı
        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.28)
        r_air_touch = np.sum(np.where(touchdown & (clamped_air > 0.06), (clamped_air - 0.06) * 2.5, 0.0), axis=-1)

        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        # 3. Basık Gövde Kotu (Crouch Target = 8.8 cm)
        target_torso_h = 0.088
        r_crouch_height = 0.80 * np.exp(-((torso_z - target_torso_h) ** 2) / 0.0012)

        # 4. Tünel Tavanına Çarpma Cezası (Tavan z = 18.5 cm, kafa çarparsa ağır ceza)
        p_roof_collision = np.where(torso_z > 0.140, -5.0 * (torso_z - 0.140), 0.0)

        # 5. Düz Duruş ve Sarsıntı Sönümleme
        r_upright = 0.60 * np.exp(-(gx ** 2 + gy ** 2) / 0.040)
        p_slip = -0.12 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_action_rate = -0.035 * np.mean((act - self.prev_actions) ** 2, axis=-1)

        rewards = (
            r_lin
            + r_yaw
            + r_air_touch
            + r_crouch_height
            + p_roof_collision
            + r_upright
            + p_slip
            + p_action_rate
        ).astype(np.float32)

        # Sonlanma (Tavana çarpma veya devrilme)
        fell = (torso_z > 0.165) | (torso_z < 0.040) | (gz > -0.45) | (~np.isfinite(torso_z))
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        rewards = np.where(fell, rewards - 5.0, rewards)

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
    def __init__(self, actor_dim: int = 69, critic_dim: int = 84, act_dim: int = 18):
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


def export_hexapod_crouch_policy(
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

    obs_mean = rms.mean.tolist() if rms.mean is not None else [0.0] * 69
    obs_var = rms.var.tolist() if rms.var is not None else [1.0] * 69

    robot_yaml_hash = compute_file_sha256(robot_yaml_path)
    weights_hash = compute_dict_sha256(weights_dict)

    manifest = {
        "schema_version": 1,
        "policy_id": "hexapod_crouch_pure_rl",
        "robot_name": "hexapod_6leg",
        "robot_hash": robot_yaml_hash,
        "kind": "continuous",
        "skill": "crouch",
        "steps_trained": step_count,
        "architecture": {
            "type": "MLP",
            "layers": [69, 128, 128, 18],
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
            "crouch_clearance_target_m": 0.085,
            "tunnel_roof_limit_m": 0.165,
            "num_parallel_envs": 512,
            "motor_model": "BAM M6 Electromechanical (Back-EMF + Thermal Derate + Voltage Drop)",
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


def train_crouch_pure_rl():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86, flush=True)
    print("  ÖZEL MENFEZ VE BASIK TÜNEL SÜRÜNME POLİTİKASI (DEDICATED CROUCH PPO) BAŞLATILIYOR", flush=True)
    print(f"  Aygıt: {device} | Paralel Ortam: 512 | CPU Thread: 20 OpenMP | %100 SAF PPO", flush=True)
    print("  Duruş: Basık Gövde (Kot: 8.5 cm, Tavan Limiti: 16.5 cm, Yassı Sürünüş)", flush=True)
    print("=" * 86, flush=True)

    xml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "model.xml"
    yaml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "robot.yaml"

    env = BatchedHexapodCrouchEnv(xml_path, yaml_path, num_envs=512, num_threads=20)
    model = AsymmetricActorCritic(actor_dim=69, critic_dim=84, act_dim=18).to(device)

    # Sıcak Başlangıç: 20M Saf Yürüyüş Ağından Motor Dinamiği ve Ağırlıklarını Aktar
    pretrained_path = WORKSPACE_ROOT / "artifacts" / "policies" / "policy_hexapod_walk_20m.json"
    actor_rms = RunningMeanStd(shape=(69,))
    critic_rms = RunningMeanStd(shape=(84,))

    if pretrained_path.exists():
        with open(pretrained_path, "r", encoding="utf-8") as f:
            p_data = json.load(f)
        pw = p_data["weights"]
        with torch.no_grad():
            model.actor_net[0].weight.copy_(torch.tensor(pw["layer_0_w"]))
            model.actor_net[0].bias.copy_(torch.tensor(pw["layer_0_b"]))
            model.actor_net[2].weight.copy_(torch.tensor(pw["layer_1_w"]))
            model.actor_net[2].bias.copy_(torch.tensor(pw["layer_1_b"]))
            model.actor_net[4].weight.copy_(torch.tensor(pw["layer_2_w"]))
            model.actor_net[4].bias.copy_(torch.tensor(pw["layer_2_b"]))
        if "normalizer" in p_data["manifest"] and "mean" in p_data["manifest"]["normalizer"]:
            actor_rms.mean = np.array(p_data["manifest"]["normalizer"]["mean"], dtype=np.float64)
            actor_rms.var = np.array(p_data["manifest"]["normalizer"]["var"], dtype=np.float64)
            actor_rms.count = 10000.0
        print(f"  [WARM-START] 20M Yürüyüş Ağı Yüklendi -> {pretrained_path.name}", flush=True)

    optimizer = optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)

    num_envs = 512
    rollout_steps = 24
    steps_per_update = num_envs * rollout_steps
    total_target_steps = 10_000_000
    num_updates = total_target_steps // steps_per_update

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    global_steps = 0
    best_mean_reward = -999.0
    next_checkpoint = 2_500_000

    out_paths = [
        WORKSPACE_ROOT / "artifacts" / "policies" / "policy_hexapod_crouch.json",
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod" / "policy_crouch.json",
    ]

    t_start = time.time()

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1.0) / num_updates
        lr_now = 2.5e-4 * max(0.15, frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ro_a = torch.zeros((rollout_steps, num_envs, 69), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 84), dtype=torch.float32, device=device)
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

        b_a = ro_a.reshape(-1, 69)
        b_c = ro_c.reshape(-1, 84)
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
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        elapsed = time.time() - t_start
        sps = int(global_steps / max(elapsed, 1e-3))

        if upd % 4 == 0 or global_steps >= next_checkpoint or upd == num_updates:
            print(
                f"  Update {upd:3d}/{num_updates} | Adım: {global_steps:8,d} / {total_target_steps:,} "
                f"({global_steps*4:10,d} fizik) | Ödül: {mean_rew:+.3f} | İleri Hız: {env.last_vx_b:+.2f} m/s | Gövde Kotu: {env.last_torso_h*100:.1f} cm | Hız: {sps:,} adım/sn",
                flush=True,
            )

        if mean_rew > best_mean_reward and global_steps >= 500_000:
            best_mean_reward = mean_rew
            export_hexapod_crouch_policy(model, actor_rms, yaml_path, out_paths, global_steps)

        if global_steps >= next_checkpoint:
            tag = f"{next_checkpoint / 1_000_000:.1f}m".replace(".0m", "m")
            ckpt_path = WORKSPACE_ROOT / "artifacts" / "policies" / f"policy_hexapod_crouch_{tag}.json"
            export_hexapod_crouch_policy(model, actor_rms, yaml_path, [ckpt_path] + out_paths, global_steps)
            print(f"  [CHECKPOINT] {global_steps:,} adım kaydedildi -> {ckpt_path.name}", flush=True)
            next_checkpoint += 2_500_000

    export_hexapod_crouch_policy(model, actor_rms, yaml_path, out_paths, global_steps)
    total_time = time.time() - t_start
    print("=" * 86, flush=True)
    print(f"  [TAMAMLANDI] {global_steps:,} Politika Adımı ({global_steps*4:,} Fizik Adımı) {total_time:.1f} saniyede tamamlandı!", flush=True)
    print("=" * 86, flush=True)


if __name__ == "__main__":
    train_crouch_pure_rl()

