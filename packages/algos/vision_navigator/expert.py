"""
Vision & Obstacle Avoidance Expert Planner (APF-DWA)
Extreme Parkour / ANYmal standardına dayalı yüksek seviye navigasyon uzmanı.
Robotun önündeki 16 Lidar/Raycast ışınını ve hedef konumunu okur;
engellere çarpmadan en güvenli [Vx, Yaw] yönlendirme komutunu üretir.
"""

from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np


class VisionNavigationExpert:
    """Yapay Potansiyel Alanlar (Artificial Potential Fields) ve Dinamik Pencere (DWA) Uzmanı."""

    def __init__(
        self,
        num_rays: int = 16,
        fov_deg: float = 160.0,
        max_range: float = 3.0,
        safe_distance: float = 0.55,
        target_speed: float = 0.45,
    ) -> None:
        self.num_rays = num_rays
        self.fov_deg = fov_deg
        self.max_range = max_range
        self.safe_distance = safe_distance
        self.target_speed = target_speed

        # Lidar ışın açıları (-fov/2'den +fov/2'ye)
        half_fov = math.radians(fov_deg / 2.0)
        self.ray_angles = np.linspace(-half_fov, half_fov, num_rays)

    def plan_velocity(
        self,
        ray_distances: np.ndarray,      # shape (16,)
        target_rel_pos: np.ndarray,     # [dx, dy] robot koordinat sisteminde
    ) -> Tuple[float, float]:
        """
        Lidar ve hedef vektöründen güvenli [cmd_vx, cmd_yaw] üretir.
        dx: robotun ön ekseni (+X)
        dy: robotun sol ekseni (+Y)
        """
        dx, dy = float(target_rel_pos[0]), float(target_rel_pos[1])
        dist_to_target = math.sqrt(dx ** 2 + dy ** 2)

        # Eğer hedefe çok yakınsak (20 cm) dur
        if dist_to_target < 0.25:
            return 0.0, 0.0

        # 1. Çekim Kuvveti (Attraction Force): Hedefe doğru açı
        target_angle = math.atan2(dy, dx)
        f_att_x = math.cos(target_angle)
        f_att_y = math.sin(target_angle)

        # 2. İtme Kuvveti (Repulsive Force): Engellerden uzaklaşma
        f_rep_x = 0.0
        f_rep_y = 0.0

        for i, (r_dist, angle) in enumerate(zip(ray_distances, self.ray_angles)):
            # Engel güvenli mesafeden yakınsa itme kuvveti uygula
            if r_dist < self.safe_distance:
                # Engel ne kadar yakınsa itme o kadar katlanarak büyür
                strength = ((self.safe_distance - r_dist) / (r_dist + 1e-4)) ** 2
                # Engelden zıt yöne vektör
                f_rep_x -= strength * math.cos(angle)
                f_rep_y -= strength * math.sin(angle)

        # 3. Toplam Kuvvet Vektörü
        f_total_x = f_att_x + 1.2 * f_rep_x
        f_total_y = f_att_y + 1.2 * f_rep_y

        desired_angle = math.atan2(f_total_y, f_total_x)

        # İleri hız: Dönüş açısı büyükse veya önü tıkalıysa hızı düşür
        center_idx = self.num_rays // 2
        front_dist = min(ray_distances[center_idx - 1 : center_idx + 2]) if self.num_rays >= 3 else ray_distances[center_idx]
        speed_factor = max(0.1, min(1.0, (front_dist - 0.25) / 0.5))

        angle_penalty = max(0.2, math.cos(desired_angle))
        cmd_vx = self.target_speed * speed_factor * angle_penalty

        # Yaw dönüş hızı (açı farkını sınırla: [-0.6, 0.6] rad/s)
        cmd_yaw = float(np.clip(desired_angle * 1.5, -0.6, 0.6))

        return float(np.clip(cmd_vx, 0.0, 0.5)), cmd_yaw
