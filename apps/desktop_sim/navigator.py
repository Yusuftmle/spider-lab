"""
Spider Robot - Otonom LiDAR & ToF Navigasyon / Engel Algılama Beyni
MuJoCo Native C++ `mj_ray` ile donanım hızlandırmalı lazer ışın taraması yapar.
- 16 Işınlı LiDAR Yelpazesi (-75° ile +75°)
- 63 Noktalı 2.5D ToF Yükseklik Grid'i
- Dinamik Engel Kaçınma ve Otomatik Basamak/Moloz Tırmanış (Climb) Tetikleyici
- OpenGL Görsel Lazer Işını ve Çarpma Noktası Çizimi (viewer.user_scn)
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple, Any
import numpy as np
import mujoco


class LidarNavigator:
    def __init__(self, num_rays: int = 16, max_range: float = 2.5):
        self.num_rays = num_rays
        self.max_range = max_range

        # 16 Işın Yatay Açıları (-75° ile +75°)
        self.ray_angles_deg = np.linspace(-75.0, 75.0, num_rays)
        self.ray_angles_rad = np.radians(self.ray_angles_deg)

        # 2.5D Grid (9 x 7 = 63 nokta)
        xs = np.linspace(0.12, 0.48, 9)
        ys = np.linspace(-0.30, 0.30, 7)
        self.grid_local_x, self.grid_local_y = np.meshgrid(xs, ys)
        self.grid_local_x = self.grid_local_x.flatten()
        self.grid_local_y = self.grid_local_y.flatten()
        self.elevation_grid = np.zeros(63, dtype=np.float32)

        # Lidar Çıktıları
        self.distances = np.full(num_rays, max_range, dtype=np.float32)
        self.hit_points = [None] * num_rays
        self.hit_types = ["clear"] * num_rays
        self.decision = "CRUISE"
        self.auto_pilot = True  # Varsayılan: Otonom algılama ve sürüş aktif

    def scan(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        torso_body_id: int,
        base_pos: np.ndarray,
        base_yaw: float,
    ) -> None:
        """16 LiDAR ışınını robotun önünden çevreye fırlatır."""
        origin = np.array([
            base_pos[0] + 0.12 * math.cos(base_yaw),
            base_pos[1] + 0.12 * math.sin(base_yaw),
            base_pos[2] + 0.04,
        ], dtype=np.float64)

        geomid = np.zeros(1, dtype=np.int32)

        for i, angle_rel in enumerate(self.ray_angles_rad):
            global_angle = base_yaw + angle_rel
            pitch = -0.04  # Hafif aşağı açılı (zemin ve küçük engelleri yakalar)

            dir_vec = np.array([
                math.cos(global_angle) * math.cos(pitch),
                math.sin(global_angle) * math.cos(pitch),
                math.sin(pitch),
            ], dtype=np.float64)
            dir_vec /= np.linalg.norm(dir_vec)

            dist = mujoco.mj_ray(
                model, data, origin, dir_vec, None, 1, torso_body_id, geomid
            )

            if 0.08 < dist < self.max_range:
                hit_pos = origin + dir_vec * dist
                self.distances[i] = dist
                self.hit_points[i] = hit_pos

                gid = geomid[0]
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                hit_z = hit_pos[2]

                # Engel Türü Sınıflandırması
                if hit_z < 0.02 and "ground" in gname:
                    self.hit_types[i] = "ground"
                elif hit_z > 0.15 or "barrel" in gname:
                    self.hit_types[i] = "tall_obstacle"
                else:
                    self.hit_types[i] = "rubble_step"
            else:
                self.distances[i] = self.max_range
                self.hit_points[i] = origin + dir_vec * self.max_range
                self.hit_types[i] = "clear"

        # 2.5D ToF Grid Taraması (63 nokta)
        cos_y = math.cos(base_yaw)
        sin_y = math.sin(base_yaw)
        for g_idx in range(63):
            lx = self.grid_local_x[g_idx]
            ly = self.grid_local_y[g_idx]
            wx = base_pos[0] + (lx * cos_y - ly * sin_y)
            wy = base_pos[1] + (lx * sin_y + ly * cos_y)
            pnt_top = np.array([wx, wy, base_pos[2] + 0.30], dtype=np.float64)
            pnt_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

            d_down = mujoco.mj_ray(
                model, data, pnt_top, pnt_dir, None, 1, torso_body_id, geomid
            )
            if d_down > 0:
                h_val = max(0.0, (base_pos[2] + 0.30 - d_down))
                self.elevation_grid[g_idx] = h_val
            else:
                self.elevation_grid[g_idx] = 0.0

    def compute_autonomous_command(
        self,
        current_skill: str,
        target_pos: Optional[Tuple[float, float]] = None,
        base_pos: Optional[np.ndarray] = None,
        base_yaw: float = 0.0,
    ) -> Tuple[float, float, float, str, float, float]:
        """
        LiDAR verilerine ve Hedef Topu koordinatlarına göre direksiyon (yaw rate),
        hız ve uygun beyin yeteneğini belirler.
        Dönüş: (cmd_vx, cmd_vy, cmd_wz, target_skill, dist_to_target, yaw_err_deg)
        """
        dist_to_target = 0.0
        yaw_err_deg = 0.0

        if target_pos is not None and base_pos is not None:
            dx = target_pos[0] - base_pos[0]
            dy = target_pos[1] - base_pos[1]
            dist_to_target = math.hypot(dx, dy)
            target_heading = math.atan2(dy, dx)
            yaw_err = target_heading - base_yaw
            yaw_err = (yaw_err + math.pi) % (2.0 * math.pi) - math.pi
            yaw_err_deg = math.degrees(yaw_err)

        if not self.auto_pilot:
            return 0.50, 0.0, 0.0, current_skill, dist_to_target, yaw_err_deg

        # Hedefe Ulaşıldı mı?
        if target_pos is not None and dist_to_target < 0.35:
            self.decision = "TARGET REACHED 🎉"
            return 0.0, 0.0, 0.0, "walk", dist_to_target, yaw_err_deg

        # Sektörler
        left_dists = [self.distances[i] for i in range(0, 6) if self.hit_types[i] != "ground"]
        center_dists = [self.distances[i] for i in range(6, 10) if self.hit_types[i] != "ground"]
        right_dists = [self.distances[i] for i in range(10, 16) if self.hit_types[i] != "ground"]

        min_left = min(left_dists) if left_dists else self.max_range
        min_center = min(center_dists) if center_dists else self.max_range
        min_right = min(right_dists) if right_dists else self.max_range

        center_types = [self.hit_types[i] for i in range(6, 10)]
        has_tall_center = "tall_obstacle" in center_types
        has_rubble_center = "rubble_step" in center_types or np.max(self.elevation_grid) > 0.035

        target_skill = current_skill
        cmd_vx = 0.50
        cmd_vy = 0.0
        cmd_wz = 0.0

        # Hedef yönelme açısı (P controller)
        heading_wz = float(np.clip(math.radians(yaw_err_deg) * 1.4, -0.65, 0.65))

        # 1. Önünde Yüksek Engel / Varil Varsa: Kaçın ve Dön
        if min_center < 0.90 and has_tall_center:
            cmd_vx = 0.15
            if min_left > min_right:
                cmd_wz = +0.75  # Sola dön
                self.decision = "AVOID -> STEER LEFT"
            else:
                cmd_wz = -0.75  # Sağa dön
                self.decision = "AVOID -> STEER RIGHT"
            target_skill = "walk"

        # 2. Önünde Basamak veya Tuğla / Moloz Varsa: Tırmanış Modu (CLIMB)
        elif min_center < 0.70 and has_rubble_center:
            cmd_vx = 0.45
            cmd_wz = heading_wz * 0.5
            target_skill = "climb"
            self.decision = "OBSTACLE -> AUTO CLIMB"

        # 3. Yan Sektör Emniyeti
        elif min_left < 0.45:
            cmd_vx = 0.40
            cmd_wz = -0.45
            self.decision = "STEER RIGHT"
            target_skill = "walk"
        elif min_right < 0.45:
            cmd_vx = 0.40
            cmd_wz = +0.45
            self.decision = "STEER LEFT"
            target_skill = "walk"

        # 4. Yol Temiz: Hedef Topuna Doğru Hızlı Akış
        else:
            cmd_vx = 0.55 if abs(yaw_err_deg) < 30 else 0.30
            cmd_wz = heading_wz
            if current_skill == "climb" and np.max(self.elevation_grid) < 0.02:
                target_skill = "walk"
            self.decision = "TARGET SEEKING" if target_pos is not None else "CRUISE"

        return cmd_vx, cmd_vy, cmd_wz, target_skill, dist_to_target, yaw_err_deg

    def render_overlay(
        self,
        viewer: Any,
        origin: np.ndarray,
    ) -> None:
        """16 LiDAR ışınını ve çarpışma noktalarını OpenGL sahnesine çizer."""
        if not hasattr(viewer, "user_scn") or viewer.user_scn is None:
            return

        scn = viewer.user_scn
        scn.ngeom = 0

        max_geoms = len(scn.geoms)

        for i in range(self.num_rays):
            if scn.ngeom + 2 >= max_geoms:
                break

            hit_pt = self.hit_points[i]
            if hit_pt is None:
                continue

            dist = self.distances[i]
            htype = self.hit_types[i]

            # Renk: Temizse camgöbeği (cyan), yakın engelse kırmızı/turuncu
            if dist < 0.80 and htype != "ground":
                rgba_line = np.array([1.0, 0.20, 0.20, 0.85], dtype=np.float32)  # Kırmızı
                rgba_dot = np.array([1.0, 0.85, 0.10, 1.00], dtype=np.float32)   # Sarı nokta
            elif dist < 1.40 and htype != "ground":
                rgba_line = np.array([0.95, 0.60, 0.10, 0.70], dtype=np.float32) # Turuncu
                rgba_dot = np.array([1.0, 0.50, 0.10, 0.90], dtype=np.float32)
            else:
                rgba_line = np.array([0.0, 0.85, 1.0, 0.45], dtype=np.float32)   # Camgöbeği
                rgba_dot = np.array([0.0, 0.90, 1.0, 0.70], dtype=np.float32)

            # 1. Lazer Işın Silindiri
            g_line = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_line,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).flatten(),
                rgba_line,
            )
            mujoco.mjv_connector(g_line, mujoco.mjtGeom.mjGEOM_CYLINDER, 0.0025, origin, hit_pt)
            scn.ngeom += 1

            # 2. Çarpma Noktası Küresi
            if dist < self.max_range:
                g_dot = scn.geoms[scn.ngeom]
                dot_r = 0.016 if htype != "ground" else 0.008
                mujoco.mjv_initGeom(
                    g_dot,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([dot_r, 0, 0], dtype=np.float64),
                    hit_pt,
                    np.eye(3).flatten(),
                    rgba_dot,
                )
                scn.ngeom += 1

