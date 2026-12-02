"""
Vision Navigation Trainer & Distiller
Extreme Parkour standardına dayalı Lidar/Derinlik + Hedef navigasyon ağı eğitici.
Çeşitli engel konfigürasyonlarında APF uzmanından veri toplar ve DAgger ile hafif JSON-MLP modeline damıtır.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from packages.core.types import RobotSpec
from packages.core.validator import load_robot_spec
from packages.export.exporter import compute_dict_sha256, compute_file_sha256, save_policy_artifact
from packages.algos.ppo.ppo import RunningMeanStd
from packages.algos.vision_navigator.expert import VisionNavigationExpert


class VisionStudentNetwork(nn.Module):
    """Lidar (16D) + Hedef (4D) + Hız (3D) -> 2D [Vx, Yaw] üreten 3 katmanlı ELU ağı."""

    def __init__(self, in_dim: int = 23, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act1 = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.ELU()
        self.fc3 = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.fc1(x))
        h = self.act2(self.fc2(h))
        return self.fc3(h)


class VisionNavigationTrainer:
    """Engel parkurunda otonom gezinme beynini eğiten ve dışa aktaran sınıf."""

    def __init__(
        self,
        robot_yaml_path: Path,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.robot_yaml_path = robot_yaml_path
        self.robot_spec: RobotSpec = load_robot_spec(robot_yaml_path)
        self.device = torch.device(device)

        self.in_dim = 23  # 16 rays + 4 target + 3 body vel
        self.student = VisionStudentNetwork(self.in_dim, hidden_dim=64).to(self.device)
        self.expert = VisionNavigationExpert(num_rays=16, fov_deg=160.0, max_range=3.0)
        self.normalizer = RunningMeanStd(shape=(self.in_dim,))

    def collect_navigation_dataset(self, num_episodes: int = 40, steps_per_ep: int = 250) -> Tuple[np.ndarray, np.ndarray]:
        """Çoklu rastgele parkur ve engellerle zengin DAgger veri kümesi toplar."""
        all_obs: List[np.ndarray] = []
        all_acts: List[np.ndarray] = []

        np.random.seed(42)

        for ep in range(num_episodes):
            # Rastgele engeller oluştur (2 ila 6 adet silindirik taş/engel)
            num_obstacles = np.random.randint(2, 6)
            obstacles = []
            for _ in range(num_obstacles):
                ox = np.random.uniform(0.5, 3.5)
                oy = np.random.uniform(-1.5, 1.5)
                orad = np.random.uniform(0.2, 0.4)
                obstacles.append((ox, oy, orad))

            # Rastgele hedef noktası
            target_x = np.random.uniform(2.5, 4.5)
            target_y = np.random.uniform(-1.5, 1.5)

            # Robot başlangıç konumu
            rx, ry, ryaw = 0.0, 0.0, 0.0
            vx, vy, yaw_rate = 0.0, 0.0, 0.0

            beta = max(0.15, 0.85 ** (ep // 3))

            for step in range(steps_per_ep):
                # 1. 16 yönlü Lidar mesafelerini hesapla (Işın kesişimi)
                ray_dists = np.full(16, 3.0, dtype=np.float32)
                for i, r_angle in enumerate(self.expert.ray_angles):
                    global_ray_angle = ryaw + r_angle
                    cos_a, sin_a = math.cos(global_ray_angle), math.sin(global_ray_angle)

                    for ox, oy, orad in obstacles:
                        # Çember ile ışın kesişimi
                        dot = (ox - rx) * cos_a + (oy - ry) * sin_a
                        if dot > 0:
                            proj_x = rx + dot * cos_a
                            proj_y = ry + dot * sin_a
                            dist_to_center = math.sqrt((ox - proj_x)**2 + (oy - proj_y)**2)
                            if dist_to_center < orad:
                                offset = math.sqrt(orad**2 - dist_to_center**2)
                                intersect_dist = dot - offset
                                if 0.0 < intersect_dist < ray_dists[i]:
                                    ray_dists[i] = intersect_dist

                # 2. Hedefin robot koordinat sistemindeki göreceli konumu
                dx_world = target_x - rx
                dy_world = target_y - ry
                rel_dx = dx_world * math.cos(ryaw) + dy_world * math.sin(ryaw)
                rel_dy = -dx_world * math.sin(ryaw) + dy_world * math.cos(ryaw)
                dist_to_target = math.sqrt(rel_dx**2 + rel_dy**2)
                angle_to_target = math.atan2(rel_dy, rel_dx)

                # 3. 23D Gözlem Vektörü
                obs = np.zeros(23, dtype=np.float32)
                obs[0:16] = ray_dists / 3.0  # [0, 1] arası normalize
                obs[16] = rel_dx / 5.0
                obs[17] = rel_dy / 5.0
                obs[18] = dist_to_target / 5.0
                obs[19] = angle_to_target / math.pi
                obs[20] = vx / 0.5
                obs[21] = vy / 0.3
                obs[22] = yaw_rate / 0.6

                self.normalizer.update(obs[None, :])
                all_obs.append(obs)

                # 4. Uzman Kararı
                exp_vx, exp_yaw = self.expert.plan_velocity(ray_dists, np.array([rel_dx, rel_dy]))
                expert_act = np.array([exp_vx, exp_yaw], dtype=np.float32)
                all_acts.append(expert_act)

                # DAgger Öğrenci Kararı
                norm_obs = np.clip((obs - self.normalizer.mean) / np.sqrt(self.normalizer.var + 1e-8), -5.0, 5.0)
                with torch.no_grad():
                    t_obs = torch.tensor(norm_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    pred = self.student(t_obs).squeeze(0).cpu().numpy()

                if np.random.rand() < beta:
                    chosen_vx, chosen_yaw = exp_vx, exp_yaw
                else:
                    chosen_vx = float(np.clip(pred[0], 0.0, 0.5))
                    chosen_yaw = float(np.clip(pred[1], -0.6, 0.6))

                # Basit kinematik durum ilerletme (dt = 0.02s)
                dt = 0.02
                vx = chosen_vx
                yaw_rate = chosen_yaw
                ryaw += yaw_rate * dt
                rx += (vx * math.cos(ryaw)) * dt
                ry += (vx * math.sin(ryaw)) * dt

                # Hedefe ulaşıldıysa yeni hedef
                if dist_to_target < 0.25:
                    target_x = np.random.uniform(2.5, 4.5)
                    target_y = np.random.uniform(-1.5, 1.5)

        return np.array(all_obs, dtype=np.float32), np.array(all_acts, dtype=np.float32)

    def train(self, epochs: int = 50, batch_size: int = 128, lr: float = 3e-3) -> None:
        """Toplanan veri üzerinde sinir ağını eğitir."""
        print("\n[Vision Navigator] Parkur ve Lidar verisi toplanıyor...")
        obs_arr, act_arr = self.collect_navigation_dataset(num_episodes=45, steps_per_ep=250)
        print(f"[Vision Navigator] Toplam örnek: {len(obs_arr)} adım")

        mean = self.normalizer.mean
        var = self.normalizer.var
        norm_obs = np.clip((obs_arr - mean) / np.sqrt(var + 1e-8), -5.0, 5.0)

        x_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(act_arr, dtype=torch.float32, device=self.device)

        dataset = torch.utils.data.TensorDataset(x_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = optim.Adam(self.student.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()

        self.student.train()
        print(f"[Vision Navigator] {epochs} epoch eğitim başlıyor...")

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            batches = 0
            for bx, by in loader:
                optimizer.zero_grad()
                pred = self.student(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batches += 1

            if epoch % 10 == 0 or epoch == 1:
                avg_loss = total_loss / max(1, batches)
                print(f"  Epoch [{epoch:2d}/{epochs}] | Loss: {avg_loss:.6f}")

    def export_artifact(self, output_path: Path) -> Dict[str, Any]:
        """Sözleşmeye %100 uygun policy_vision.json oluşturur."""
        self.student.eval()
        w0 = self.student.fc1.weight.detach().cpu().numpy().tolist()
        b0 = self.student.fc1.bias.detach().cpu().numpy().tolist()
        w1 = self.student.fc2.weight.detach().cpu().numpy().tolist()
        b1 = self.student.fc2.bias.detach().cpu().numpy().tolist()
        w2 = self.student.fc3.weight.detach().cpu().numpy().tolist()
        b2 = self.student.fc3.bias.detach().cpu().numpy().tolist()

        weights = {
            "layer_0_w": w0,
            "layer_0_b": b0,
            "layer_1_w": w1,
            "layer_1_b": b1,
            "layer_2_w": w2,
            "layer_2_b": b2,
        }

        network_layers = [
            {"type": "dense", "units": len(b0), "act": "elu"},
            {"type": "dense", "units": len(b1), "act": "elu"},
            {"type": "dense", "units": len(b2), "act": "linear"},
        ]

        obs_spec = [
            {"term": "lidar_rays", "dim": 16, "scale": 0.333, "clip": 1.0},
            {"term": "target_rel", "dim": 4, "clip": 5.0},
            {"term": "body_vel", "dim": 3, "scale": 2.0, "clip": 5.0},
        ]

        action_spec = {
            "type": "velocity_command",
            "scale": 1.0,
            "clip": 1.0,
            "dim": 2,  # [Vx, Yaw]
        }

        normalizer_dict = {
            "mean": self.normalizer.mean.tolist(),
            "var": self.normalizer.var.tolist(),
            "eps": 1e-8,
        }

        robot_hash = compute_file_sha256(self.robot_yaml_path)
        weights_hash = compute_dict_sha256(weights)

        artifact = {
            "manifest": {
                "schema_version": 1,
                "robot": self.robot_spec.name,
                "robot_hash": robot_hash,
                "kind": "perpetual",
                "slot": "vision_navigator",
                "description": "Extreme Parkour Standartlı Lidar ve Hedef Takip Eden Otonom Pilot",
                "obs_spec": obs_spec,
                "action_spec": action_spec,
                "normalizer": normalizer_dict,
                "control": {
                    "physics_dt": self.robot_spec.control.physics_dt,
                    "decimation": self.robot_spec.control.decimation,
                },
                "network": {
                    "layers": network_layers
                },
                "weights_sha256": weights_hash,
            },
            "weights": weights
        }

        save_policy_artifact(artifact, output_path)
        print(f"[Vision Navigator] Artifact kaydedildi: {output_path}")
        return artifact
