"""
Tüm parametrik robot modellerini üreten CLI betiği
"""

from pathlib import Path
from robots.generator.builder import RobotGenConfig, generate_robot

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    quad_dir = WORKSPACE_ROOT / "robots" / "quadruped_8dof"
    config = RobotGenConfig(
        name="quadruped_8dof",
        visual={
            "mesh": None,
            "body_map": {}
        }
    )
    yaml_path, xml_path, robot_hash = generate_robot(config, quad_dir)
    print(f"Generated {config.name}:")
    print(f"  YAML: {yaml_path}")
    print(f"  XML:  {xml_path}")
    print(f"  Hash: {robot_hash}")


if __name__ == "__main__":
    main()
