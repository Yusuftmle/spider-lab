"""
Obstacle Navigation Environment (SpiderObstacleNavEnv)
Robotun silindir engellerle dolu bir alanda hedefe holonomik (ileri, geri, yerinde dönüş ve yanal strafe)
yürüyüşle çarpışmadan ulaşmasını sağlayan takviyeli öğrenme (RL) simülasyon ortamı.

Gözlem Vektörü (23 Boyut - policy_vision.json ile %100 uyumlu):
- 16 Işın Lidar (-80° ile +80° arası engel mesafeleri, [0, 3.0m])
- 4 Boyut Hedef Durumu: [rel_dx, rel_dy, dist, angle]
- 3 Boyut Robot Gövde Hızı: [vx, vy, yaw_rate]

Eylem Vektörü (3 Boyut):
- a0: Doğrusal Hız Vx (ileri/geri: [-0.25, 0.45] m/s)
- a1: Yanal Hız Vy (sağ/sol strafe: [-0.25, 0.25] m/s)
- a2: Açısal Hız Yaw (yerinde dönüş: [-0.65, 0.65] rad/s)
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from packages.core.types import RobotSpec, State, Command, StepContext, ObsTermSpec
from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference.backend import CpuReferenceBackend
from packages.envs.observations.builder import build_observation_vector
from packages.envs.rewards.navigation import (
    TargetProgressReward,
    TargetArrivalReward,
    ObstacleCollisionPenalty,
    ObstacleClearancePenalty,
    LateralAgilityBonus,
    ActionSmoothnessPenalty,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


class LowLevelGaitController:
    """DAgger ile eğitilmiş 128x128 yürüme politikasını çalıştıran hızlı motor kontrolcüsü."""

    def __init__(self, artifact_path: Path):
        with open(artifact_path, "r", encoding="utf-8") as f:
            artifact = json.load(f)

        weights = artifact["weights"]
        self.w0 = np.array(weights["layer_0_w"], dtype=np.float32)
        self.b0 = np.array(weights["layer_0_b"], dtype=np.float32)
        self.w1 = np.array(weights["layer_1_w"], dtype=np.float32)
        self.b1 = np.array(weights["layer_1_b"], dtype=np.float32)
        self.w2 = np.array(weights["layer_2_w"], dtype=np.float32)
        self.b2 = np.array(weights["layer_2_b"], dtype=np.float32)

        norm = artifact.get("normalizer") or artifact["manifest"]["normalizer"]
        self.mean = np.array(norm["mean"], dtype=np.float32)
        self.var = np.array(norm["var"], dtype=np.float32)

        # Obs spec'i yükle
        self.obs_spec: List[ObsTermSpec] = []
        for s in artifact["manifest"]["obs_spec"]:
            self.obs_spec.append(
                ObsTermSpec(
                    term=s["term"],
                    dim=s["dim"],
                    scale=s.get("scale"),
                    clip=s.get("clip"),
                    real_sensor=s.get("real_sensor"),
                )
            )

    def act(self, ctx: StepContext) -> np.ndarray:
        raw_obs = np.array(build_observation_vector(self.obs_spec, ctx), dtype=np.float32)
        norm_obs = np.clip((raw_obs - self.mean) / np.sqrt(self.var + 1e-8), -5.0, 5.0)

        # 128x128 ELU MLP
        h1 = np.maximum(norm_obs @ self.w0.T + self.b0, 0) + np.minimum(np.exp(norm_obs @ self.w0.T + self.b0) - 1.0, 0)
        h2 = np.maximum(h1 @ self.w1.T + self.b1, 0) + np.minimum(np.exp(h1 @ self.w1.T + self.b1) - 1.0, 0)
        action = h2 @ self.w2.T + self.b2
        return np.clip(action, -1.0, 1.0)


class SpiderObstacleNavEnv:
    """
    Örümcek robot için engellerle dolu holonomik otonom sürüş ve kaçınma ortamı.
    """

    def __init__(
        self,
        robot_yaml_path: Optional[Path] = None,
        model_xml_path: Optional[Path] = None,
        policy_walk_path: Optional[Path] = None,
        max_episode_steps: int = 500,
        randomize_obstacles: bool = False,
        seed: int = 42,
    ) -> None:
        self.robot_yaml = robot_yaml_path or (WORKSPACE_ROOT / "robots" / "octopod_8leg" / "robot.yaml")
        self.model_xml = model_xml_path or (WORKSPACE_ROOT / "robots" / "octopod_8leg" / "model.xml")
        self.policy_walk = policy_walk_path or (WORKSPACE_ROOT / "artifacts" / "policies" / "policy_walk.json")

        self.robot_spec = load_robot_spec(self.robot_yaml)
        self.backend = CpuReferenceBackend()
        self.backend.init_robot(self.robot_spec, xml_path=self.model_xml)

        self.gait_controller = LowLevelGaitController(self.policy_walk)
        self.max_episode_steps = max_episode_steps
        self.randomize_obstacles = randomize_obstacles
        self.rng = np.random.RandomState(seed)

        # 16 Işın Lidar Geometrisi (-80° ila +80°)
        self.num_rays = 16
        half_fov = math.radians(80.0)
        self.ray_angles = np.linspace(-half_fov, half_fov, self.num_rays, dtype=np.float32)

        # Boyutlar
        self.obs_dim = 23  # 16 lidar + 4 target + 3 body_vel
        self.action_dim = 3  # [cmd_vx, cmd_vy, cmd_yaw]

        # Ödül Fonksiyonları
        self.rew_progress = TargetProgressReward(weight=12.0)
        self.rew_arrival = TargetArrivalReward(bonus=10.0, threshold=0.35)
        self.pen_collision = ObstacleCollisionPenalty(penalty=-15.0)
        self.pen_clearance = ObstacleClearancePenalty(weight=-3.0, safety_dist=0.70)
        self.bonus_lateral = LateralAgilityBonus(weight=2.0, front_danger_dist=0.85)
        self.pen_smooth = ActionSmoothnessPenalty(weight=-0.02)

        # Durum Değişkenleri
        self.step_count = 0
        self.sim_time = 0.0
        self.target_pos = np.array([3.0, 0.0], dtype=np.float32)
        self.prev_dist = 3.0
        self.prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.low_level_action = np.zeros(self.robot_spec.num_dof, dtype=np.float32)
        self.obstacles: List[Dict[str, float]] = []

        self._init_obstacles()

    def _init_obstacles(self) -> None:
        """Standart Web Cyber Pillars koordinatları."""
        self.obstacles = [
            {"x": 1.2, "y": 0.45, "radius": 0.26},
            {"x": 2.2, "y": -0.65, "radius": 0.28},
            {"x": 3.4, "y": 0.30, "radius": 0.32},
            {"x": 1.8, "y": -1.20, "radius": 0.25},
            {"x": 2.8, "y": 1.10, "radius": 0.30},
            {"x": 4.2, "y": -0.40, "radius": 0.35},
        ]

    def _get_yaw(self, quat_wxyz: List[float]) -> float:
        w, x, y, z = quat_wxyz
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _compute_lidar_rays(self, rx: float, ry: float, ryaw: float) -> np.ndarray:
        """16 ışın analitik silindir kesişimi hesaplar."""
        dists = np.full(self.num_rays, 3.0, dtype=np.float32)

        for i, angle_offset in enumerate(self.ray_angles):
            global_angle = ryaw + angle_offset
            cos_a = math.cos(global_angle)
            sin_a = math.sin(global_angle)

            for obs in self.obstacles:
                ox, oy, orad = obs["x"], obs["y"], obs["radius"]
                dot = (ox - rx) * cos_a + (oy - ry) * sin_a
                if dot > 0:
                    proj_x = rx + dot * cos_a
                    proj_y = ry + dot * sin_a
                    dist_to_center = math.hypot(ox - proj_x, oy - proj_y)
                    if dist_to_center < orad:
                        offset = math.sqrt(max(0.0, orad * orad - dist_to_center * dist_to_center))
                        intersect_dist = dot - offset
                        if 0 < intersect_dist < dists[i]:
                            dists[i] = float(intersect_dist)
        return dists

    def _check_collision(self, rx: float, ry: float) -> Tuple[bool, float]:
        """Robotun engellere çarpıp çarpmadığını ve en yakın engel mesafesini döner."""
        min_dist = 99.0
        is_collided = False
        robot_body_radius = 0.18  # Torso + bacak kök yarıçapı

        for obs in self.obstacles:
            dist = math.hypot(obs["x"] - rx, obs["y"] - ry) - obs["radius"]
            if dist < min_dist:
                min_dist = dist
            if dist < robot_body_radius:
                is_collided = True

        return is_collided, max(0.0, min_dist)

    def _sample_target(self, rx: float, ry: float) -> np.ndarray:
        """Robotun konumundan makul uzaklıkta ve engellerin içine düşmeyen hedef belirler."""
        for _ in range(50):
            tx = float(self.rng.uniform(1.2, 4.5))
            ty = float(self.rng.uniform(-1.5, 1.5))
            # Engellerin içinde olmasın
            inside = False
            for obs in self.obstacles:
                if math.hypot(obs["x"] - tx, obs["y"] - ty) < (obs["radius"] + 0.35):
                    inside = True
                    break
            if not inside and math.hypot(tx - rx, ty - ry) > 1.0:
                return np.array([tx, ty], dtype=np.float32)
        return np.array([3.0, 0.0], dtype=np.float32)

    def _build_observation(self, state: State) -> np.ndarray:
        rx = state.base_pos[0]
        ry = state.base_pos[1]
        ryaw = self._get_yaw(state.base_quat)

        # 1. 16 Lidar Işını (Ölçekli [0, 1])
        lidar = self._compute_lidar_rays(rx, ry, ryaw) * 0.333

        # 2. Hedef Vektörü (Robotun lokal koordinat ekseninde)
        dx_w = self.target_pos[0] - rx
        dy_w = self.target_pos[1] - ry
        rel_dx = dx_w * math.cos(ryaw) + dy_w * math.sin(ryaw)
        rel_dy = -dx_w * math.sin(ryaw) + dy_w * math.cos(ryaw)
        dist = math.hypot(rel_dx, rel_dy)
        angle = math.atan2(rel_dy, rel_dx)
        target_vec = np.array([rel_dx, rel_dy, dist, angle], dtype=np.float32)

        # 3. Gövde Hızları [vx, vy, yaw_rate]
        body_vel = np.array([
            state.base_lin_vel[0] * 2.0,
            state.base_lin_vel[1] * 2.0,
            state.base_ang_vel[2],
        ], dtype=np.float32)

        obs = np.concatenate([lidar, target_vec, body_vel], axis=0)
        return obs.astype(np.float32)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)

        state = self.backend.reset(seed=seed)
        self.step_count = 0
        self.sim_time = 0.0
        self.prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.low_level_action = np.zeros(self.robot_spec.num_dof, dtype=np.float32)

        rx = state.base_pos[0]
        ry = state.base_pos[1]
        self.target_pos = self._sample_target(rx, ry)
        self.prev_dist = float(math.hypot(self.target_pos[0] - rx, self.target_pos[1] - ry))

        return self._build_observation(state)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Yüksek seviye holonomik komutu [cmd_vx, cmd_vy, cmd_yaw] alır,
        alt seviye DAgger yürüme motoru ile 50 Hz fizik adımı atar ve ödülleri döner.
        """
        act = np.clip(action, -1.0, 1.0)
        # Eylem ölçekleme:
        # a0 -> Vx: [-0.20, 0.45]
        # a1 -> Vy: [-0.25, 0.25] (Yanal Strafe!)
        # a2 -> Yaw: [-0.65, 0.65] (Dönüş)
        cmd_vx = float(0.125 + act[0] * 0.325) if act[0] >= 0 else float(act[0] * 0.20)
        cmd_vy = float(act[1] * 0.25)
        cmd_yaw = float(act[2] * 0.65)

        cmd = Command(
            lin_vel_x=cmd_vx,
            lin_vel_y=cmd_vy,
            ang_vel_yaw=cmd_yaw,
            posture_mode=0.0,
        )

        # Alt seviye adım: StepContext ile DAgger yürüyüş politikasını çalıştır
        state = self.backend._build_state()
        ctx = StepContext(
            state=state,
            prev_state=None,
            command=cmd,
            action=self.low_level_action,
            prev_action=self.low_level_action,
            robot_spec=self.robot_spec,
            dt=0.02,
        )
        joint_targets_offset = self.gait_controller.act(ctx)
        self.low_level_action = joint_targets_offset

        pd_targets = self.robot_spec.default_pose + joint_targets_offset * 0.5
        new_state = self.backend.step(pd_targets)
        self.sim_time += 0.02
        self.step_count += 1

        rx = new_state.base_pos[0]
        ry = new_state.base_pos[1]
        curr_dist = float(math.hypot(self.target_pos[0] - rx, self.target_pos[1] - ry))

        # Çarpışma ve güvenlik mesafesi
        is_collided, min_obs_dist = self._check_collision(rx, ry)

        # Ön sektör engel mesafesi (merkez 3 lidar ışını)
        ryaw = self._get_yaw(new_state.base_quat)
        lidar_dists = self._compute_lidar_rays(rx, ry, ryaw)
        front_dist = float(min(lidar_dists[7], lidar_dists[8]))

        # Ödül terimleri
        r_prog = self.rew_progress(self.prev_dist, curr_dist)
        r_arriv = self.rew_arrival(curr_dist)
        p_coll = self.pen_collision(is_collided)
        p_clear = self.pen_clearance(min_obs_dist)
        b_lat = self.bonus_lateral(front_dist, abs(cmd_vy))
        p_smooth = self.pen_smooth(act, self.prev_action)

        total_reward = r_prog + r_arriv + p_coll + p_clear + b_lat + p_smooth

        # Hedefe varıldı mı?
        target_reached = curr_dist < 0.35
        if target_reached:
            # Yeni hedef seç
            self.target_pos = self._sample_target(rx, ry)
            curr_dist = float(math.hypot(self.target_pos[0] - rx, self.target_pos[1] - ry))

        # Sonlanma durumları (Çarpışma, devrilme veya süre sonu)
        is_fell_over = new_state.base_pos[2] < 0.10 or new_state.projected_gravity[2] > -0.5
        terminated = is_collided or is_fell_over
        truncated = self.step_count >= self.max_episode_steps
        done = terminated or truncated

        self.prev_dist = curr_dist
        self.prev_action = act.copy()

        obs = self._build_observation(new_state)

        info = {
            "target_reached": target_reached,
            "is_collided": is_collided,
            "min_obs_dist": min_obs_dist,
            "dist_to_target": curr_dist,
            "reward_breakdown": {
                "progress": r_prog,
                "arrival": r_arriv,
                "collision": p_coll,
                "clearance": p_clear,
                "lateral": b_lat,
                "smoothness": p_smooth,
            },
        }

        return obs, total_reward, done, info
