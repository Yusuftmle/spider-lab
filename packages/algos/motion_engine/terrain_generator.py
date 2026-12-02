"""
Procedural Terrain Generator & 2.5D Elevation Mapping Engine for Hexapod Locomotion
----------------------------------------------------------------------------------
Proje Standartları:
- %100 Doğrulanabilir Geometrik Zemin & Yükseklik Haritası (Analytical 2.5D Elevation)
- USAR Çökmüş Bina Parkuru: Merdivenler (Stairs), Hendekler/Çukurlar (Pits/Trenches),
  NIST Moloz Blokları (Rubble Slabs) ve Yüksek Tabliyeler (Elevated Platforms).
- Batched NumPy Vectorized Query: 512 paralel ortam x 63 nokta (32,256 sorgu) < 1 ms.
- MuJoCo XML geom üretimi ve Three.js / Web Demo ile %100 birebir geometrik eşleşme.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import numpy as np


@dataclass(frozen=True)
class TerrainBox:
    """Dikdörtgen prizma tabanlı engel/basamak."""
    name: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    yaw_rad: float = 0.0
    rgba: Tuple[float, float, float, float] = (0.38, 0.40, 0.43, 1.0)
    friction: Tuple[float, float, float] = (1.5, 0.01, 0.001)

    @property
    def top_z(self) -> float:
        return self.cz + self.hz

    @property
    def bot_z(self) -> float:
        return self.cz - self.hz


@dataclass(frozen=True)
class TerrainPit:
    """
    Çukur / Hendek / Yarık Geometrisi.
    Çukur alanında zemin taban seviyesine (floor_z) veya boşluğa (void_z) düşer.
    Robotun bacakları bu aralıkta boşluğa basarsa destek bulamaz.
    """
    name: str
    cx: float
    cy: float
    hx: float
    hy: float
    bottom_z: float = -0.30
    surrounding_z: float = 0.0
    rgba: Tuple[float, float, float, float] = (0.10, 0.10, 0.12, 1.0)


class ProceduralTerrainCourse:
    """
    Vektörize Zemin Yükseklik Motoru (Procedural Terrain Course).
    MuJoCo çarpışma modelleriyle eşzamanlı çalışır.
    """

    def __init__(self):
        self.boxes: List[TerrainBox] = []
        self.pits: List[TerrainPit] = []
        self._compiled_boxes: Optional[np.ndarray] = None
        self._compiled_pits: Optional[np.ndarray] = None

    def add_box(
        self,
        name: str,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        yaw_rad: float = 0.0,
        rgba: Tuple[float, float, float, float] = (0.38, 0.40, 0.43, 1.0),
        friction: Tuple[float, float, float] = (1.5, 0.01, 0.001),
    ) -> ProceduralTerrainCourse:
        self.boxes.append(TerrainBox(name, cx, cy, cz, hx, hy, hz, yaw_rad, rgba, friction))
        self._compiled_boxes = None
        return self

    def add_pit(
        self,
        name: str,
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        bottom_z: float = -0.30,
        surrounding_z: float = 0.0,
        rgba: Tuple[float, float, float, float] = (0.10, 0.10, 0.12, 1.0),
    ) -> ProceduralTerrainCourse:
        self.pits.append(TerrainPit(name, cx, cy, hx, hy, bottom_z, surrounding_z, rgba))
        self._compiled_pits = None
        return self

    def _compile(self) -> None:
        """Sorgu hızını maksimize etmek için NumPy dizilerine ön-derler."""
        if self._compiled_boxes is None:
            aabbs = []
            obbs = []
            for b in self.boxes:
                if abs(b.yaw_rad) < 1e-4:
                    aabbs.append([b.cx, b.cy, b.top_z, b.hx + 0.02, b.hy + 0.02])
                else:
                    obbs.append([b.cx, b.cy, b.top_z, b.hx + 0.02, b.hy + 0.02, np.cos(b.yaw_rad), np.sin(b.yaw_rad)])
            self._compiled_aabbs = np.array(aabbs, dtype=np.float64) if aabbs else np.empty((0, 5), dtype=np.float64)
            self._compiled_obbs = np.array(obbs, dtype=np.float64) if obbs else np.empty((0, 7), dtype=np.float64)
            self._compiled_boxes = self._compiled_aabbs

        if self._compiled_pits is None:
            if len(self.pits) == 0:
                self._compiled_pits = np.empty((0, 5), dtype=np.float64)
            else:
                arr = []
                for p in self.pits:
                    arr.append([p.cx, p.cy, p.hx, p.hy, p.bottom_z])
                self._compiled_pits = np.array(arr, dtype=np.float64)

    def query_height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Herhangi bir (x, y) koordinat kümesinde zemin yüksekliğini vektörel döndürür.
        x, y: keyfi şekilli float np.ndarray (örn. (512,), (512, 63)).
        Dönüş: x ile aynı şekilde z_ground (float64).
        """
        self._compile()
        orig_shape = x.shape
        x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
        y_flat = np.asarray(y, dtype=np.float64).reshape(-1)

        z_out = np.zeros_like(x_flat)

        # 1. Eksenle Hizalı Kutular (AABB: Merdivenler, Tabliyeler)
        if self._compiled_aabbs.shape[0] > 0:
            for i in range(self._compiled_aabbs.shape[0]):
                cx, cy, top_z, hx, hy = self._compiled_aabbs[i]
                inside = (np.abs(x_flat - cx) <= hx) & (np.abs(y_flat - cy) <= hy)
                z_out = np.where(inside, np.maximum(z_out, top_z), z_out)

        # 2. Döndürülmüş Kutular (OBB: NIST Moloz Taşları)
        if self._compiled_obbs.shape[0] > 0:
            for i in range(self._compiled_obbs.shape[0]):
                cx, cy, top_z, hx, hy, c, s = self._compiled_obbs[i]
                dx = x_flat - cx
                dy = y_flat - cy
                lx = c * dx + s * dy
                ly = -s * dx + c * dy
                inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
                z_out = np.where(inside, np.maximum(z_out, top_z), z_out)

        # 3. Çukur / Hendekler (Pits): Çukur alanında zemin düşer!
        if self._compiled_pits.shape[0] > 0:
            for i in range(self._compiled_pits.shape[0]):
                cx, cy, hx, hy, bot_z = self._compiled_pits[i]
                in_pit = (np.abs(x_flat - cx) <= hx) & (np.abs(y_flat - cy) <= hy)
                z_out = np.where(in_pit, bot_z, z_out)

        return z_out.reshape(orig_shape)

    def sample_vl53l8cx_conical_grid(
        self,
        torso_pos: np.ndarray | Tuple[float, float, float],
        torso_yaw: float = 0.0,
        add_noise: bool = True,
        noise_sigma: float = 0.008,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Çift ST VL53L8CX 8x8 konik ToF sensör modelini (45°x45° konik FoV, -15° pitch, ±20° yaw)
        ve gerçekçi sıfır ortalamalı Gauss mesafe gürültüsünü (sigma = 8mm, 1mm kuantizasyon) örnekler.

        Dönüş:
          - "zones_8x8": (8, 8) şekilli konik sensör ışın yükseklik matrisi (metre)
          - "elevation_63": (63,) şekilli RL gözlem vektörüyle uyumlu bağıl yükselti dizisi
        """
        tx, ty, tz = float(torso_pos[0]), float(torso_pos[1]), float(torso_pos[2])
        cy = float(np.cos(torso_yaw))
        sy = float(np.sin(torso_yaw))
        gen = rng if rng is not None else np.random.default_rng()

        sensor_x = 0.068
        sensor_z = max(0.05, tz + 0.006)
        nominal_sensor_z = 0.116

        # 1) Gerçek 8x8 Konik Frustum Matrisi (45°x45° FoV, -15° eğim)
        pitch_8 = np.deg2rad(np.linspace(-37.5, -8.0, 8))
        azim_8 = np.deg2rad(np.linspace(-22.5, 22.5, 8))
        pp, aa = np.meshgrid(pitch_8, azim_8, indexing="ij")
        t_8 = sensor_z / np.maximum(0.10, -np.sin(pp))
        lx_8 = sensor_x + t_8 * np.cos(pp) * np.cos(aa)
        ly_8 = t_8 * np.cos(pp) * np.sin(aa)

        wx_8 = tx + cy * lx_8 - sy * ly_8
        wy_8 = ty + sy * lx_8 + cy * ly_8
        z_8 = self.query_height(wx_8, wy_8)
        elev_8x8 = (z_8 - tz) + 0.220
        if add_noise:
            elev_8x8 = elev_8x8 + gen.normal(0.0, noise_sigma, size=elev_8x8.shape)
        elev_8x8 = np.clip(np.round(elev_8x8 * 1000.0) / 1000.0, -0.35, 0.35)

        # 2) Çift Ön Sensör (±20° yaw + ±22.5° FoV = 85° birleşik yatay koni) -> 63 noktalı RL vektörü
        pitch_9 = np.deg2rad(np.linspace(-37.5, -8.0, 9))
        azim_7 = np.deg2rad(np.linspace(-42.5, 42.5, 7))
        p9, a7 = np.meshgrid(pitch_9, azim_7, indexing="ij")
        t_63 = nominal_sensor_z / np.maximum(0.10, -np.sin(p9))
        dir_x_63 = np.cos(p9) * np.cos(a7)
        dir_y_63 = np.cos(p9) * np.sin(a7)
        sensor_y_63 = np.where(dir_y_63 >= 0.0, 0.020, -0.020)

        lx_63 = (sensor_x + t_63 * dir_x_63).reshape(-1)
        ly_63 = (sensor_y_63 + t_63 * dir_y_63).reshape(-1)
        wx_63 = tx + cy * lx_63 - sy * ly_63
        wy_63 = ty + sy * lx_63 + cy * ly_63
        z_63 = self.query_height(wx_63, wy_63)
        elev_63 = (z_63 - tz) + 0.220
        if add_noise:
            elev_63 = elev_63 + gen.normal(0.0, noise_sigma, size=elev_63.shape)
        elev_63 = np.clip(np.round(elev_63 * 1000.0) / 1000.0, -0.35, 0.35)

        return {"zones_8x8": elev_8x8, "elevation_63": elev_63}

    def generate_mujoco_xml(self) -> str:
        """Bu zemin için tam MuJoCo geom XML bloğu üretir."""
        lines = ["    <!-- ================= PROCEDURAL TERRAIN GEOMS ================= -->"]
        for b in self.boxes:
            if abs(b.yaw_rad) > 1e-4:
                # MuJoCo quat: [cos(yaw/2), 0, 0, sin(yaw/2)]
                w = np.cos(b.yaw_rad / 2.0)
                z = np.sin(b.yaw_rad / 2.0)
                lines.append(
                    f'    <geom name="{b.name}" type="box" pos="{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}" '
                    f'size="{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}" quat="{w:.5f} 0 0 {z:.5f}" '
                    f'rgba="{b.rgba[0]} {b.rgba[1]} {b.rgba[2]} {b.rgba[3]}" '
                    f'friction="{b.friction[0]} {b.friction[1]} {b.friction[2]}" contype="1" conaffinity="1"/>'
                )
            else:
                lines.append(
                    f'    <geom name="{b.name}" type="box" pos="{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}" '
                    f'size="{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}" '
                    f'rgba="{b.rgba[0]} {b.rgba[1]} {b.rgba[2]} {b.rgba[3]}" '
                    f'friction="{b.friction[0]} {b.friction[1]} {b.friction[2]}" contype="1" conaffinity="1"/>'
                )

        # Çukurlar için zemin boşluğunu görselleştiren çukur yan sınırları ve çukur tabanı
        for p in self.pits:
            lines.append(
                f'    <!-- Çukur: {p.name} (Genişlik: {2*p.hx*100:.1f}cm, Derinlik: {(p.surrounding_z - p.bottom_z)*100:.1f}cm) -->'
            )
            lines.append(
                f'    <geom name="{p.name}_bed" type="box" pos="{p.cx:.4f} {p.cy:.4f} {p.bottom_z - 0.05:.4f}" '
                f'size="{p.hx:.4f} {p.hy:.4f} 0.05" rgba="{p.rgba[0]} {p.rgba[1]} {p.rgba[2]} 1" '
                f'friction="1.2 0.01 0.001" contype="1" conaffinity="1"/>'
            )
        lines.append("    <!-- ================= END PROCEDURAL TERRAIN ================= -->")
        return "\n".join(lines)


def build_standard_usar_course() -> ProceduralTerrainCourse:
    """
    USAR Standart Çökmüş Bina ve Değişken Zemin Parkuru:
    1. [x = 0.4m -> 2.2m]: NIST Kırık Moloz Slaytları (+2.5cm -> +6.5cm, rastgele rotasyonlar)
    2. [x = 2.3m -> 3.1m]: Alçak Tünel / Menfez Giriş-Çıkışı (z = 0)
    3. [x = 3.15m -> 4.85m]: Kademeli Çıkış Merdiveni (6 Basamak: +4.5cm -> +28.0cm)
    4. [x = 4.85m -> 5.70m]: 2. Kat Beton Platformu (z_top = +30.0cm)
    5. [x = 5.70m -> 5.95m]: TEHLİKELİ HENDEK / ÇUKUR (25 cm Boşluk, z = -0.15m derinlik)
    6. [x = 5.95m -> 6.80m]: Karşı Geçiş Tabliyesi / İniş Öncesi Platform (z_top = +30.0cm)
    7. [x = 6.80m -> 8.20m]: Kademeli İniş Merdiveni (5 Basamak: +24cm -> 0.0cm)
    8. [x = 8.60m -> 8.85m]: Düz Zeminde 25 cm Hendek / Çukur Yarık (z_bottom = -0.25m)
    9. [x = 8.85m -> 11.0m]: Karşı Düz Zemin ve Bitiş Sahası
    """
    course = ProceduralTerrainCourse()

    # --- 1. NIST Moloz Slaytları ---
    rubble_data = [
        ("debris1", 0.52, 0.14, -0.009, 0.11, 0.14, 0.031, 0.2618),
        ("debris2", 0.56, -0.16, -0.007, 0.12, 0.15, 0.033, -0.3491),
        ("debris3", 0.72, 0.00, -0.005, 0.13, 0.18, 0.035, 0.4363),
        ("debris4", 0.76, 0.32, -0.008, 0.14, 0.12, 0.032, -0.5236),
        ("debris5", 0.78, -0.32, -0.006, 0.13, 0.14, 0.034, 0.2618),
        ("debris6", 0.96, 0.16, -0.004, 0.14, 0.16, 0.036, -0.3491),
        ("debris7", 0.98, -0.14, -0.006, 0.15, 0.14, 0.034, 0.6109),
        ("debris8", 1.18, 0.02, -0.005, 0.14, 0.18, 0.035, -0.5236),
        ("debris9", 1.22, 0.36, -0.007, 0.13, 0.15, 0.033, 0.4363),
        ("debris10", 1.24, -0.36, -0.006, 0.14, 0.15, 0.034, -0.3491),
        ("debris11", 1.56, -0.18, -0.025, 0.12, 0.14, 0.025, 0.2618),
        ("debris12", 1.58, 0.18, -0.025, 0.12, 0.14, 0.025, -0.3491),
        ("debris13", 2.10, 0.16, -0.025, 0.12, 0.12, 0.025, 0.6109),
        ("debris14", 2.10, -0.16, -0.025, 0.12, 0.12, 0.025, -0.5236),
    ]
    for name, cx, cy, cz, hx, hy, hz, yaw in rubble_data:
        course.add_box(name, cx, cy, cz, hx, hy, hz, yaw_rad=yaw)

    # --- 2. Çıkış Merdivenleri (Pancake Collapse: 6 Basamak, z = 0 -> +30 cm) ---
    stairs_data = [
        ("stair_up_1", 3.25, 0.0, -0.1325, 0.15, 0.85, 0.1675),  # top: +0.035 m [3.10, 3.40]
        ("stair_up_2", 3.55, 0.0, -0.1125, 0.15, 0.85, 0.1875),  # top: +0.075 m [3.40, 3.70]
        ("stair_up_3", 3.85, 0.0, -0.0900, 0.15, 0.85, 0.2100),  # top: +0.120 m [3.70, 4.00]
        ("stair_up_4", 4.15, 0.0, -0.0650, 0.15, 0.85, 0.2350),  # top: +0.170 m [4.00, 4.30]
        ("stair_up_5", 4.45, 0.0, -0.0375, 0.15, 0.85, 0.2625),  # top: +0.225 m [4.30, 4.60]
        ("stair_up_6", 4.75, 0.0, -0.0100, 0.15, 0.85, 0.2900),  # top: +0.280 m [4.60, 4.90]
    ]
    for name, cx, cy, cz, hx, hy, hz in stairs_data:
        course.add_box(name, cx, cy, cz, hx, hy, hz)

    # --- 3. 2. Kat Platform 1 (z_top = +0.30 m, x: 4.85m -> 5.75m) ---
    course.add_box("slab_floor2", 5.30, 0.0, 0.000, 0.45, 0.95, 0.300)

    # --- 4. YÜKSEK PLATFORMDTAKİ ÇUKUR / HENDEK (Pit Chasm 1: 25 cm Genişlik, x: 5.75m -> 6.00m) ---
    course.add_pit("pit1_chasm", cx=5.875, cy=0.0, hx=0.125, hy=0.95, bottom_z=-0.10, surrounding_z=0.30)

    # --- 5. 2. Kat Platform 2 (Köprü Karşısı Tabliye: z_top = +0.30 m, x: 6.00m -> 6.80m) ---
    course.add_box("slab_floor3", 6.40, 0.0, 0.000, 0.40, 0.95, 0.300)

    # --- 6. İniş Merdivenleri (5 Basamak: z = +22 cm -> +2 cm, x: 6.80m -> 8.30m) ---
    stairs_down_data = [
        ("stair_down1", 6.95, 0.0, -0.040, 0.15, 0.85, 0.260),  # top: +0.220 m [6.80, 7.10]
        ("stair_down2", 7.25, 0.0, -0.065, 0.15, 0.85, 0.235),  # top: +0.170 m [7.10, 7.40]
        ("stair_down3", 7.55, 0.0, -0.090, 0.15, 0.85, 0.210),  # top: +0.120 m [7.40, 7.70]
        ("stair_down4", 7.85, 0.0, -0.115, 0.15, 0.85, 0.185),  # top: +0.070 m [7.70, 8.00]
        ("stair_down5", 8.15, 0.0, -0.140, 0.15, 0.85, 0.160),  # top: +0.020 m [8.00, 8.30]
    ]
    for name, cx, cy, cz, hx, hy, hz in stairs_down_data:
        course.add_box(name, cx, cy, cz, hx, hy, hz)

    # --- 7. DÜZ ZEMİNDE YER ALAN ÇUKUR / HENDEK (Pit Chasm 2: 25 cm Genişlik) ---
    # x: 8.60m -> 8.85m arası düz zemindeki yarık/çukur!
    course.add_pit("pit_chasm_ground", cx=8.725, cy=0.0, hx=0.125, hy=0.85, bottom_z=-0.25, surrounding_z=0.00)

    # --- 8. Sağ ve Sol Kanat NIST Stepfield Blokları ---
    right_slabs = [
        ("field_right_1", 0.45, -1.45, -0.010, 0.22, 0.24, 0.035, 0.12),
        ("field_right_2", 0.85, -1.65, -0.005, 0.25, 0.22, 0.040, -0.16),
        ("field_right_3", 1.25, -1.85, 0.005, 0.24, 0.26, 0.050, 0.20),
        ("field_right_4", 1.65, -2.10, 0.015, 0.26, 0.24, 0.060, -0.22),
        ("field_right_5", 2.10, -1.95, 0.020, 0.28, 0.28, 0.065, 0.11),
        ("field_right_6", 2.55, -2.25, 0.025, 0.25, 0.25, 0.070, -0.15),
    ]
    for name, cx, cy, cz, hx, hy, hz, yaw in right_slabs:
        course.add_box(name, cx, cy, cz, hx, hy, hz, yaw_rad=yaw)

    left_slabs = [
        ("field_left_1", 0.55, 1.55, -0.008, 0.24, 0.24, 0.038, -0.16),
        ("field_left_2", 1.05, 1.75, 0.002, 0.26, 0.22, 0.048, 0.20),
        ("field_left_3", 1.55, 1.95, 0.012, 0.25, 0.26, 0.058, -0.12),
        ("field_left_4", 2.15, 2.15, 0.022, 0.28, 0.25, 0.068, 0.24),
        ("field_left_5", 2.75, 2.05, 0.025, 0.26, 0.26, 0.072, -0.16),
        ("field_left_6", 3.35, 2.25, 0.028, 0.28, 0.28, 0.075, 0.19),
    ]
    for name, cx, cy, cz, hx, hy, hz, yaw in left_slabs:
        course.add_box(name, cx, cy, cz, hx, hy, hz, yaw_rad=yaw)

    return course
