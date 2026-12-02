"""
Masaüstü Simülatörü İçin Dinamik Çevre ve Parkur Üreteci
MuJoCo Native C++ motoru için serbest fiziksel molozlar (freejoint),
tuğlalar, çakıl taşları, devrilebilir variller ve NIST USAR engelleri üretir.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, Any


def build_arena_xml(robot_xml_path: Path, arena_preset: str = "debris_field") -> str:
    """Robot XML'ini okur ve seçilen parkur varlıklarını <worldbody> içine enjekte eder."""
    base_xml = robot_xml_path.read_text(encoding="utf-8")

    elements = []

    if arena_preset == "flat":
        # Sadece temiz zemin
        pass

    elif arena_preset == "debris_field":
        # =========================================================================
        # DİNAMİK FİZİKSEL ENKAZ & MOLOZ SAHASI (Freejoint Rigid Bodies)
        # Robotun bacaklarıyla devirip fırlatabileceği, tekmeleyebileceği serbest cisimler
        # =========================================================================

        # 1. Tuğlalar (Kırmızı pişmiş kil, 250-350g, yüksek sürtünme)
        brick_coords = [
            (0.85, 0.15, 0.04), (1.10, -0.12, 0.04), (1.35, 0.18, 0.04),
            (1.60, -0.08, 0.04), (1.85, 0.14, 0.04), (2.10, -0.16, 0.04),
            (0.95, -0.22, 0.04), (1.25, 0.25, 0.04), (1.50, -0.25, 0.04),
            (1.75, 0.22, 0.04), (2.00, -0.05, 0.04), (2.30, 0.12, 0.04),
            (2.55, -0.10, 0.04), (2.80, 0.15, 0.04), (3.05, -0.05, 0.04),
        ]
        for i, (bx, by, bz) in enumerate(brick_coords):
            elements.append(f"""
    <body name="brick_dyn_{i}" pos="{bx} {by} {bz}">
      <freejoint name="j_brick_{i}"/>
      <geom name="g_brick_{i}" type="box" size="0.065 0.038 0.024" mass="0.28" 
            rgba="0.82 0.38 0.22 1" friction="1.3 0.01 0.001" solimp="0.95 0.99 0.001" solref="0.008 1.0"/>
    </body>""")

        # 2. Çakıl Taşları / Moloz Parçaları (Granit grisi küre ve elipsoidler, 80-150g)
        pebble_coords = [
            (0.70, -0.08, 0.03), (0.90, 0.05, 0.03), (1.05, -0.18, 0.03),
            (1.20, 0.12, 0.03), (1.40, -0.05, 0.03), (1.55, 0.08, 0.03),
            (1.70, -0.15, 0.03), (1.90, 0.06, 0.03), (2.15, -0.04, 0.03),
            (2.40, 0.18, 0.03), (2.65, -0.12, 0.03), (2.90, 0.04, 0.03),
            (0.80, 0.22, 0.03), (1.15, -0.28, 0.03), (1.65, 0.28, 0.03),
            (2.05, -0.22, 0.03), (2.45, 0.24, 0.03), (2.75, -0.20, 0.03),
        ]
        for i, (px, py, pz) in enumerate(pebble_coords):
            r = 0.022 + (i % 4) * 0.004
            m = 0.07 + (i % 4) * 0.025
            elements.append(f"""
    <body name="pebble_dyn_{i}" pos="{px} {py} {pz}">
      <freejoint name="j_peb_{i}"/>
      <geom name="g_peb_{i}" type="sphere" size="{r:.3f}" mass="{m:.3f}" 
            rgba="0.62 0.60 0.58 1" friction="1.0 0.01 0.001" solimp="0.92 0.98 0.001" solref="0.008 1.0"/>
    </body>""")

        # 3. Devrilebilir Ağır Variller (Yellow Hazmat Barrels, 2.5 kg)
        elements.append("""
    <body name="barrel_dyn_1" pos="2.20 0.35 0.18">
      <freejoint name="j_barrel_1"/>
      <geom name="g_barrel_1" type="cylinder" size="0.12 0.18" mass="2.2" 
            rgba="0.95 0.75 0.10 1" friction="1.1 0.01 0.001"/>
    </body>
    <body name="barrel_dyn_2" pos="3.10 -0.38 0.18">
      <freejoint name="j_barrel_2"/>
      <geom name="g_barrel_2" type="cylinder" size="0.12 0.18" mass="2.2" 
            rgba="0.95 0.75 0.10 1" friction="1.1 0.01 0.001"/>
    </body>""")

        # 4. Devrilebilir / İtilebilir Ağır Ahşap Kalas / Kiriş (3.5 kg)
        elements.append("""
    <body name="timber_dyn_1" pos="1.95 0.0 0.04" euler="0 0 25">
      <freejoint name="j_timber_1"/>
      <geom name="g_timber_1" type="box" size="0.45 0.06 0.03" mass="3.2" 
            rgba="0.55 0.35 0.20 1" friction="1.4 0.01 0.001"/>
    </body>""")

    elif arena_preset == "usar_nist":
        # =========================================================================
        # NIST USAR KURTARMA PARKURU (Merdiven, Rampa, Bariyerler + Moloz)
        # =========================================================================
        # Beton Basamaklar
        elements.append("""
    <!-- Basamak 1 (4 cm) -->
    <geom name="step_1" type="box" pos="1.50 0.0 0.02" size="0.30 0.90 0.02" rgba="0.45 0.45 0.48 1" friction="1.2 0.01 0.001"/>
    <!-- Basamak 2 (8 cm) -->
    <geom name="step_2" type="box" pos="2.10 0.0 0.04" size="0.30 0.90 0.04" rgba="0.40 0.40 0.44 1" friction="1.2 0.01 0.001"/>
    <!-- Basamak 3 Platform (12 cm) -->
    <geom name="step_3" type="box" pos="2.90 0.0 0.06" size="0.50 0.90 0.06" rgba="0.35 0.35 0.40 1" friction="1.2 0.01 0.001"/>
    <!-- İniş Rampası -->
    <geom name="ramp_down" type="box" pos="3.80 0.0 0.06" size="0.45 0.90 0.02" euler="0 -14 0" rgba="0.48 0.46 0.42 1" friction="1.4 0.01 0.001"/>
        """)

        # Basamaklar üzerine serpiştirilmiş itilebilir taşlar
        for i, (tx, ty, tz) in enumerate([(1.55, 0.15, 0.06), (2.15, -0.12, 0.10), (2.75, 0.10, 0.14), (2.95, -0.15, 0.14)]):
            elements.append(f"""
    <body name="step_pebble_{i}" pos="{tx} {ty} {tz}">
      <freejoint name="j_step_peb_{i}"/>
      <geom name="g_step_peb_{i}" type="box" size="0.05 0.035 0.02" mass="0.22" rgba="0.75 0.35 0.20 1" friction="1.3 0.01 0.001"/>
    </body>""")

    # Her parkur için Kırmızı Hedef Takip Topu (Mocap Body - Canlı Taşınabilir)
    elements.append("""
    <!-- Kırmızı Hedef Takip Topu (Waypoint Orb) -->
    <body name="target_orb" pos="3.50 0.00 0.14" mocap="true">
      <geom name="g_target_orb" type="sphere" size="0.12" rgba="0.95 0.15 0.15 0.85" contype="0" conaffinity="0"/>
      <site name="s_target_halo" type="sphere" size="0.16" rgba="1.0 0.20 0.20 0.30"/>
    </body>""")

    joined_elements = "\n".join(elements)
    new_xml = base_xml.replace("</worldbody>", f"{joined_elements}\n  </worldbody>")
    return new_xml

