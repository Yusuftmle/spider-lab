"""
Tüm parametrik robot modellerini üreten CLI betiği
"""

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from robots.generator.builder import RobotGenConfig, generate_robot


def main():
    # 1. Quadruped (4 Bacak)
    quad_dir = WORKSPACE_ROOT / "robots" / "quadruped_8dof"
    quad_config = RobotGenConfig(
        name="quadruped_8dof",
        num_legs=4,
        dof_per_leg=2,
    )
    generate_robot(quad_config, quad_dir)
    print("Generated quadruped_8dof.")

    # 2. Octopod (8 Bacak, 24 DOF - Gerçek Robot Örümcek)
    octo_dir = WORKSPACE_ROOT / "robots" / "octopod_8leg"
    octo_config = RobotGenConfig(
        name="octopod_8leg",
        num_legs=8,
        dof_per_leg=3,
        torso_size=(0.42, 0.28, 0.12),
        torso_mass=7.5,
        thigh_len=0.18,
        shin_len=0.22,
        thigh_mass=0.35,
        shin_mass=0.20,
        foot_radius=0.024,
        foot_mass=0.08,
        kp=50.0,
        kd=1.5,
        effort_max=25.0,
        leg_spread_y=0.08,
        default_hip_angle=0.35,
        default_knee_angle=-0.85,
    )
    yaml_path, xml_path, robot_hash = generate_robot(octo_config, octo_dir)
    print(f"Generated {octo_config.name}:")
    print(f"  YAML: {yaml_path}")
    print(f"  XML:  {xml_path}")
    print(f"  Hash: {robot_hash}")

    # 3. Hexapod (6 Bacak, 18 DOF - Biyolojik Tripod Standartı)
    hexa_dir = WORKSPACE_ROOT / "robots" / "hexapod_6leg"
    hexa_config = RobotGenConfig(
        name="hexapod_6leg",
        num_legs=6,
        dof_per_leg=3,
        torso_size=(0.36, 0.24, 0.10),
        torso_mass=5.5,
        thigh_len=0.18,
        shin_len=0.22,
        thigh_mass=0.35,
        shin_mass=0.20,
        foot_radius=0.024,
        foot_mass=0.08,
        kp=50.0,
        kd=1.5,
        effort_max=25.0,
        leg_spread_y=0.08,
        default_hip_angle=0.35,
        default_knee_angle=-0.85,
    )
    yaml_path, xml_path, robot_hash = generate_robot(hexa_config, hexa_dir)
    print(f"Generated {hexa_config.name}:")
    print(f"  YAML: {yaml_path}")
    print(f"  XML:  {xml_path}")
    print(f"  Hash: {robot_hash}")


if __name__ == "__main__":
    main()
