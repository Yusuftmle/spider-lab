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
    prefix: str       # "FL", "FR" veya "L1", "L2", "R1"...
    pos: Tuple[float, float, float]
    side_sign: float  # +1.0 (sol), -1.0 (sağ)
    yaw_angle_rad: float = 0.0  # Doğal radyal yayılma açısı


@dataclass
class RobotGenConfig:
    name: str = "quadruped_8dof"
    num_legs: int = 4
    dof_per_leg: int = 2
    schema_version: int = 1
    units: str = "SI"
    # Gövde boyutları (uzunluk X, genişlik Y, kalınlık Z): Cat-Morph Mini-Spider 136x90x41 mm
    torso_size: Tuple[float, float, float] = (0.136, 0.090, 0.041)
    torso_mass: float = 0.65
    # Bacak boyutları
    thigh_len: float = 0.12
    shin_len: float = 0.14
    thigh_mass: float = 0.35
    shin_mass: float = 0.25
    foot_radius: float = 0.022
    foot_mass: float = 0.1
    # Eklem limitleri [min, max] (radyan)
    yaw_limit: Tuple[float, float] = (-0.6, 0.6)
    hip_limit: Tuple[float, float] = (-0.8, 0.8)
    knee_limit: Tuple[float, float] = (-2.2, -0.3)
    # PD ve efor parametreleri
    kp: float = 40.0
    kd: float = 1.0
    effort_max: float = 12.0
    # Varsayılan açılar
    default_hip_angle: float = 0.4
    default_knee_angle: float = -0.8
    # Kontrol frekansı
    physics_dt: float = 0.005
    decimation: int = 4
    # Bacak yerleşimi
    leg_spread_y: float = 0.04
    # Opsiyonel görsel katman ve çift UART bus donanım haritası
    visual: Optional[Dict[str, Any]] = None
    hardware_buses: Optional[Dict[str, Any]] = None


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

    if config.num_legs == 8:
        # 8 Bacaklı Biyolojik / Endüstriyel Örümcek Yerleşimi (Octopod)
        dx_vals = [half_x * 0.85, half_x * 0.30, -half_x * 0.30, -half_x * 0.85]
        yaw_offsets = [-0.40, -0.15, 0.15, 0.45]
        legs: List[LegSpec] = []

        for i in range(4):
            legs.append(LegSpec(
                prefix=f"L{i+1}",
                pos=(dx_vals[i], half_y, 0.0),
                side_sign=1.0,
                yaw_angle_rad=yaw_offsets[i]
            ))
            legs.append(LegSpec(
                prefix=f"R{i+1}",
                pos=(dx_vals[i], -half_y, 0.0),
                side_sign=-1.0,
                yaw_angle_rad=-yaw_offsets[i]
            ))
    elif config.num_legs == 6:
        # 6 Bacaklı Cat-Morph Mini-Spider (Gothic Arch Montaj & Sıfır Yarıçaplı Dönüş Standartı)
        dx_vals = [0.058, 0.0, -0.058]
        dy_vals = [0.040, 0.043, 0.040]
        yaw_offsets = [0.35, 0.0, -0.35]
        legs: List[LegSpec] = []

        for i in range(3):
            legs.append(LegSpec(
                prefix=f"L{i+1}",
                pos=(dx_vals[i], dy_vals[i], 0.0),
                side_sign=1.0,
                yaw_angle_rad=yaw_offsets[i]
            ))
            legs.append(LegSpec(
                prefix=f"R{i+1}",
                pos=(dx_vals[i], -dy_vals[i], 0.0),
                side_sign=-1.0,
                yaw_angle_rad=-yaw_offsets[i]
            ))
    else:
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
        foot_name = f"{leg.prefix}_foot"
        bus_name = "uart1_left" if leg.side_sign > 0 else "uart2_right"

        def _make_joint_entry(j_name: str) -> Dict[str, Any]:
            entry: Dict[str, Any] = {
                "name": j_name,
                "limit": [],
                "kp": float(config.kp),
                "kd": float(config.kd),
                "effort_max": float(config.effort_max),
            }
            if config.hardware_buses is not None:
                entry["bus"] = bus_name
                entry["actuator_model"] = "STS3215_12V"
            return entry

        if config.dof_per_leg == 3:
            # 1. Yaw Eklem (Kalça yana açılma / abduction)
            yaw_entry = _make_joint_entry(f"{leg.prefix}_yaw")
            yaw_entry["limit"] = [float(config.yaw_limit[0]), float(config.yaw_limit[1])]
            joints_meta.append(yaw_entry)
            default_pose.append(float(leg.yaw_angle_rad))

        # 2. Hip Pitch Eklem (Uyluk ileri/geri)
        hip_entry = _make_joint_entry(f"{leg.prefix}_hip")
        hip_entry["limit"] = [float(config.hip_limit[0]), float(config.hip_limit[1])]
        joints_meta.append(hip_entry)
        default_pose.append(float(config.default_hip_angle))

        # 3. Knee Eklem (Kaval bükülme)
        knee_entry = _make_joint_entry(f"{leg.prefix}_knee")
        knee_entry["limit"] = [float(config.knee_limit[0]), float(config.knee_limit[1])]
        joints_meta.append(knee_entry)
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
    if config.hardware_buses:
        robot_yaml_data["hardware"] = config.hardware_buses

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

    if config.num_legs == 6:
        xml_lines.extend([
            '      <geom name="belly_skid_plate" type="box" pos="0 0 -0.0195" size="0.064 0.038 0.001" rgba="0.12 0.14 0.18 1" friction="0.18 0.005 0.0001" mass="0.03" contype="1" conaffinity="1"/>',
            '      <geom name="left_servo_wing_pod" type="box" pos="0 0.032 0" size="0.062 0.013 0.018" rgba="0.20 0.25 0.32 1" mass="0.065" contype="0" conaffinity="0"/>',
            '      <geom name="right_servo_wing_pod" type="box" pos="0 -0.032 0" size="0.062 0.013 0.018" rgba="0.20 0.25 0.32 1" mass="0.065" contype="0" conaffinity="0"/>',
        ])

    # Bacakları hiyerarşik ekle
    for leg in legs:
        side = leg.side_sign
        hip_name = f"{leg.prefix}_hip"
        knee_name = f"{leg.prefix}_knee"
        foot_name = f"{leg.prefix}_foot"
        thigh_knee_pos_y = side * config.leg_spread_y

        if config.dof_per_leg == 3:
            yaw_name = f"{leg.prefix}_yaw"
            xml_lines.extend([
                f'',
                f'      <!-- {leg.prefix} 3-DOF Bacak -->',
                f'      <body name="{leg.prefix}_yaw_link" pos="{leg.pos[0]} {leg.pos[1]} {leg.pos[2]}">',
                f'        <joint name="{yaw_name}" type="hinge" axis="0 0 1" range="{config.yaw_limit[0]} {config.yaw_limit[1]}"/>',
                f'        <geom name="{leg.prefix}_hip_geom" type="sphere" size="0.025" rgba="0.25 0.25 0.25 1" mass="0.1"/>',
                f'        <body name="{leg.prefix}_hip_link" pos="0 0 0">',
                f'          <joint name="{hip_name}" type="hinge" axis="0 1 0" range="{config.hip_limit[0]} {config.hip_limit[1]}"/>',
                f'          <geom name="{leg.prefix}_thigh" type="capsule" fromto="0 0 0 0 {thigh_knee_pos_y} -{config.thigh_len}" size="0.02" rgba="0.3 0.3 0.3 1" mass="{config.thigh_mass}" contype="0" conaffinity="0"/>',
                f'          <body name="{leg.prefix}_knee_link" pos="0 {thigh_knee_pos_y} -{config.thigh_len}">',
                f'            <joint name="{knee_name}" type="hinge" axis="0 1 0" range="{config.knee_limit[0]} {config.knee_limit[1]}"/>',
                f'            <geom name="{leg.prefix}_calf" type="capsule" fromto="0 0 0 0 0 -{config.shin_len}" size="0.016" rgba="0.4 0.4 0.4 1" mass="{config.shin_mass}" contype="0" conaffinity="0"/>',
                f'            <body name="{leg.prefix}_foot_body" pos="0 0 -{config.shin_len}">',
                f'              <geom name="{foot_name}" type="sphere" size="{config.foot_radius}" rgba="0.9 0.2 0.2 1" mass="{config.foot_mass}" contype="1" conaffinity="1"/>',
                f'            </body>',
                f'          </body>',
                f'        </body>',
                f'      </body>',
            ])
        else:
            xml_lines.extend([
                f'',
                f'      <!-- {leg.prefix} 2-DOF Bacak -->',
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
