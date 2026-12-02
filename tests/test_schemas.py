"""
Schema ve Sözleşme Birim Testleri
"""

import json
from pathlib import Path
import jsonschema
import pytest
import yaml
from packages.core.validator import (
    load_robot_spec,
    validate_robot_spec,
    compute_file_sha256,
    validate_policy_artifact,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def test_quadruped_yaml_validity():
    robot_yaml_path = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "robot.schema.json"
    assert robot_yaml_path.exists(), "quadruped_8dof/robot.yaml bulunamadı!"

    spec = load_robot_spec(robot_yaml_path)
    assert spec.name == "quadruped_8dof"
    assert spec.num_dof == 8
    assert len(spec.default_pose) == 8
    assert len(spec.feet) == 4
    assert spec.control.physics_dt == 0.005
    assert spec.control.decimation == 4
    assert spec.control.policy_hz == 50.0

    # Eklem adlarını doğrula
    expected_joints = [
        "FL_hip", "FL_knee",
        "FR_hip", "FR_knee",
        "RL_hip", "RL_knee",
        "RR_hip", "RR_knee",
    ]
    assert spec.joint_names == expected_joints
    assert validate_robot_spec(robot_yaml_path, schema_path=schema_path)


def test_octopod_yaml_validity():
    robot_yaml_path = WORKSPACE_ROOT / "robots" / "octopod_8leg" / "robot.yaml"
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "robot.schema.json"
    assert robot_yaml_path.exists(), "octopod_8leg/robot.yaml bulunamadı!"

    spec = load_robot_spec(robot_yaml_path)
    assert spec.name == "octopod_8leg"
    assert spec.num_dof == 24
    assert len(spec.default_pose) == 24
    assert len(spec.feet) == 8
    assert spec.control.physics_dt == 0.005
    assert spec.control.decimation == 4
    assert spec.control.policy_hz == 50.0

    assert validate_robot_spec(robot_yaml_path, schema_path=schema_path)


def test_robot_sha256_hash():
    for name in ["quadruped_8dof", "octopod_8leg"]:
        robot_yaml_path = WORKSPACE_ROOT / "robots" / name / "robot.yaml"
        sha = compute_file_sha256(robot_yaml_path)
        assert sha.startswith("sha256:")
        assert len(sha) == 7 + 64


def test_invalid_robot_spec_rejection(tmp_path):
    invalid_yaml = tmp_path / "invalid_robot.yaml"
    # Eksik joints
    invalid_yaml.write_text("name: broken_robot\nschema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_robot_spec(invalid_yaml)


def test_experiment_schemas():
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "experiment.schema.json"
    assert schema_path.exists()
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    exp_files = list((WORKSPACE_ROOT / "configs" / "experiments").glob("*.yaml"))
    assert len(exp_files) >= 2, "En az 2 deney YAML konfigürasyonu bulunmalı"

    for exp_path in exp_files:
        data = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
        jsonschema.validate(instance=data, schema=schema)


def test_policy_artifact_schema_validation():
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "policy_artifact.schema.json"
    policy_path = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policy.json"
    if policy_path.exists():
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        assert validate_policy_artifact(data, schema_path=schema_path)
