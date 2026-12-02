"""
Parametrik Üretici ve MJCF / YAML Birebir Eşleşme Testleri
"""

from pathlib import Path
import json
import jsonschema
import mujoco
import pytest
import yaml

from robots.generator.builder import RobotGenConfig, generate_robot
from packages.core.validator import load_robot_spec, compute_file_sha256

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def test_generator_schema_validation(tmp_path):
    config = RobotGenConfig(
        name="test_quad",
        thigh_len=0.15,
        shin_len=0.18,
        visual={"mesh": None, "body_map": {}}
    )
    yaml_path, xml_path, robot_hash = generate_robot(config, tmp_path)

    # 1. JSON Schema Doğrulaması
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "robot.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=yaml_data, schema=schema)

    # 2. Spec parser ile yükleme
    spec = load_robot_spec(yaml_path)
    assert spec.name == "test_quad"
    assert spec.num_dof == 8
    assert len(spec.default_pose) == 8


def test_generator_mjcf_joint_order_parity(tmp_path):
    """
    Kritik Test: MJCF modelindeki eklem sırası ile robot.yaml içindeki sıra BİREBİR aynı olmalıdır.
    """
    config = RobotGenConfig(name="parity_quad")
    yaml_path, xml_path, _ = generate_robot(config, tmp_path)

    spec = load_robot_spec(yaml_path)
    expected_joints = spec.joint_names

    # MuJoCo MJCF modelini yükle
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))

    # MuJoCo'daki eklemleri al (ilk freejoint 'root' hariç)
    mjcf_joints = []
    for j in range(mj_model.njnt):
        j_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if j_name != "root":
            mjcf_joints.append(j_name)

    assert mjcf_joints == expected_joints, (
        f"Eklem sırası uyuşmazlığı!\nMJCF:  {mjcf_joints}\nYAML:  {expected_joints}"
    )

    # Aktüatör sırasını doğrula
    assert mj_model.nu == len(expected_joints), "Aktüatör sayısı eklem sayısına eşit olmalı"
    for i, j_name in enumerate(expected_joints):
        act_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        assert act_name == f"{j_name}_motor", f"Aktüatör {i} adı '{j_name}_motor' olmalı, bulunan: '{act_name}'"


def test_generator_octopod_joint_order_parity(tmp_path):
    """8 bacaklı (24 DOF) örümcek robotun MJCF ile YAML eklem/aktüatör sırasını doğrular."""
    config = RobotGenConfig(
        name="test_octopod",
        num_legs=8,
        dof_per_leg=3,
    )
    yaml_path, xml_path, _ = generate_robot(config, tmp_path)

    spec = load_robot_spec(yaml_path)
    assert spec.num_dof == 24
    assert len(spec.feet) == 8

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mjcf_joints = []
    for j in range(mj_model.njnt):
        j_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if j_name != "root":
            mjcf_joints.append(j_name)

    assert mjcf_joints == spec.joint_names
    assert mj_model.nu == 24
