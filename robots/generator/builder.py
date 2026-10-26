"""
Parametrik Robot ve MJCF Üreticisi (Single Source of Truth)
Tek bir konfigürasyondan hem robot.yaml hem de model.xml üretir.
Eklem sırası ve isimleri tek bir döngüden çıkar, uyuşmazlık imkansızdır.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import yaml


@dataclass
class LegSpec:
    prefix: str       # "FL", "FR", "RL", "RR"
    pos: Tuple[float, float, float]
    side_sign: float  # +1.0 (sol), -1.0 (sağ)


@dataclass
class RobotGenConfig:
    name: str = "quadruped_8dof"
    schema_version: int = 1
    units: str = "SI"
    # Gövde boyutları (uzunluk X, genişlik Y, kalınlık Z)
    torso_size: Tuple[float, float, float] = (0.28, 0.20, 0.08)
    torso_mass: float = 2.5
    # Bacak boyutları
    thigh_len: float = 0.12
    shin_len: float = 0.14
    thigh_mass: float = 0.35
    shin_mass: float = 0.25
    foot_radius: float = 0.022
    foot_mass: float = 0.1
    # Eklem limitleri [min, max] (radyan)
    hip_limit: Tuple[float, float] = (-0.8, 0.8)
    knee_limit: Tuple[float, float] = (-2.2, -0.3)
    # PD ve efor parametreleri
    kp: float = 40.0
    kd: float = 1.0
    effort_max: float = 12.0
    # Varsayılan açılar (Ayaklar tam gövde ağırlık merkezinin altında dengelenir)
    default_hip_angle: float = 0.4
    default_knee_angle: float = -0.8
    # Kontrol frekansı
    physics_dt: float = 0.005
    decimation: int = 4
    # Bacak yerleşimi
    leg_spread_y: float = 0.04
    # Opsiyonel görsel katman
    visual: Optional[Dict[str, Any]] = None


def generate_robot(config: RobotGenConfig, output_dir: Path) -> Tuple[Path, Path, str]:
    """
    Verilen parametrelerden robot.yaml ve model.xml üretir.
    Dönen değerler: (yaml_path, xml_path, robot_hash)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "robot.yaml"
    xml_path = output_dir / "model.xml"

    half_x = config.torso_size[0] / 2.0
    half_y = config.torso_size[1] / 2.0
    half_z = config.torso_size[2] / 2.0

    # 4 Bacak Konfigürasyonu
    legs = [
        LegSpec(prefix="FL", pos=(half_x, half_y, 0.0), side_sign=1.0),
        LegSpec(prefix="FR", pos=(half_x, -half_y, 0.0), side_sign=-1.0),
        LegSpec(prefix="RL", pos=(-half_x, half_y, 0.0), side_sign=1.0),
        LegSpec(prefix="RR", pos=(-half_x, -half_y, 0.0), side_sign=-1.0),
    ]

    # Eklem listesi ve isimlerini tek döngüde kur
    joints_meta = []
    default_pose = []
    feet_names = []

    for leg in legs:
        hip_name = f"{leg.prefix}_hip"
        knee_name = f"{leg.prefix}_knee"
        foot_name = f"{leg.prefix}_foot"

        joints_meta.append({
            "name": hip_name,
            "limit": [float(config.hip_limit[0]), float(config.hip_limit[1])],
            "kp": float(config.kp),
            "kd": float(config.kd),
            "effort_max": float(config.effort_max),
        })
        default_pose.append(float(config.default_hip_angle))

        joints_meta.append({
            "name": knee_name,
            "limit": [float(config.knee_limit[0]), float(config.knee_limit[1])],
            "kp": float(config.kp),
            "kd": float(config.kd),
            "effort_max": float(config.effort_max),
        })
        default_pose.append(float(config.default_knee_angle))

        feet_names.append(foot_name)

    # 1. robot.yaml Sözlüğü
    robot_yaml_data = {
        "name": config.name,
        "schema_version": config.schema_version,
        "units": config.units,
        "frame": {"up": "+Z", "forward": "+X"},
        "joints": joints_meta,
        "default_pose": default_pose,
        "feet": feet_names,
        "control": {
            "physics_dt": config.physics_dt,
            "decimation": config.decimation,
        },
    }

    if config.visual:
        robot_yaml_data["visual"] = config.visual

    yaml_str = yaml.dump(robot_yaml_data, sort_keys=False)
    yaml_path.write_text(yaml_str, encoding="utf-8")

    # robot_hash hesapla
    hasher = hashlib.sha256()
    hasher.update(yaml_str.encode("utf-8"))
    robot_hash = f"sha256:{hasher.hexdigest()}"

    # 2. model.xml (MJCF) Üretimi
    # Spawn yüksekliği: duruş yüksekliği + ayak payı + 0.03m güvenlik payı
    nominal_height = (
        config.thigh_len * math.cos(abs(config.default_hip_angle)) +
        config.shin_len * math.cos(abs(config.default_knee_angle)) +
        config.foot_radius + 0.03
    )

    xml_lines = [
        f'<mujoco model="{config.name}">',
        '  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>',
        f'  <option timestep="{config.physics_dt}" gravity="0 0 -9.81" iterations="20"/>',
        '',
        '  <default>',
        '    <joint armature="0.01" damping="0.5" limited="true"/>',
        '    <geom friction="1.2 0.005 0.0001" density="1000"/>',
        f'    <motor ctrlrange="-{config.effort_max} {config.effort_max}" ctrllimited="true"/>',
        '  </default>',
        '',
        '  <worldbody>',
        '    <light directional="true" pos="0 0 3" dir="0 0 -1"/>',
        '    <geom name="ground" type="plane" size="50 50 0.1" rgba="0.85 0.85 0.85 1" contype="1" conaffinity="1"/>',
        '',
        f'    <!-- Gövde: Spawn Yüksekliği {nominal_height:.3f}m -->',
        f'    <body name="torso" pos="0 0 {nominal_height:.3f}">',
        '      <freejoint name="root"/>',
        f'      <geom name="torso_geom" type="box" size="{half_x} {half_y} {half_z}" rgba="0.2 0.3 0.8 1" mass="{config.torso_mass}" contype="1" conaffinity="0"/>',
    ]

    # Bacakları hiyerarşik ekle
    for leg in legs:
        side = leg.side_sign
        hip_name = f"{leg.prefix}_hip"
        knee_name = f"{leg.prefix}_knee"
        foot_name = f"{leg.prefix}_foot"
        thigh_knee_pos_y = side * config.leg_spread_y

        xml_lines.extend([
            f'',
            f'      <!-- {leg.prefix} Bacak -->',
            f'      <body name="{leg.prefix}_hip_link" pos="{leg.pos[0]} {leg.pos[1]} {leg.pos[2]}">',
            f'        <joint name="{hip_name}" type="hinge" axis="0 1 0" range="{config.hip_limit[0]} {config.hip_limit[1]}"/>',
            f'        <geom name="{leg.prefix}_thigh" type="capsule" fromto="0 0 0 0 {thigh_knee_pos_y} -{config.thigh_len}" size="0.02" rgba="0.3 0.3 0.3 1" mass="{config.thigh_mass}" contype="0" conaffinity="0"/>',
            f'        <body name="{leg.prefix}_knee_link" pos="0 {thigh_knee_pos_y} -{config.thigh_len}">',
            f'          <joint name="{knee_name}" type="hinge" axis="0 1 0" range="{config.knee_limit[0]} {config.knee_limit[1]}"/>',
            f'          <geom name="{leg.prefix}_calf" type="capsule" fromto="0 0 0 0 0 -{config.shin_len}" size="0.016" rgba="0.4 0.4 0.4 1" mass="{config.shin_mass}" contype="0" conaffinity="0"/>',
            f'          <body name="{leg.prefix}_foot_body" pos="0 0 -{config.shin_len}">',
            f'            <geom name="{foot_name}" type="sphere" size="{config.foot_radius}" rgba="0.9 0.2 0.2 1" mass="{config.foot_mass}" contype="1" conaffinity="1"/>',
            f'          </body>',
            f'        </body>',
            f'      </body>',
        ])

    xml_lines.extend([
        '    </body>',
        '  </worldbody>',
        '',
        '  <!-- Aktüatörler: Sıralama robot.yaml joints sırasıyla birebir aynıdır -->',
        '  <actuator>',
    ])

    for j in joints_meta:
        xml_lines.append(f'    <motor name="{j["name"]}_motor" joint="{j["name"]}"/>')

    xml_lines.extend([
        '  </actuator>',
        '</mujoco>',
        '',
    ])

    xml_str = "\n".join(xml_lines)
    xml_path.write_text(xml_str, encoding="utf-8")

    return yaml_path, xml_path, robot_hash
