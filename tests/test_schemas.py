"""
Schema ve Sözleşme Birim Testleri
"""

import json
from pathlib import Path
import pytest
import yaml
from packages.core.validator import (
    load_robot_spec,
    validate_robot_spec,
    compute_file_sha256,
    validate_policy_artifact,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def test_robot_yaml_validity():
    robot_yaml_path = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    assert robot_yaml_path.exists(), "robot.yaml bulunamadı!"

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


def test_robot_sha256_hash():
    robot_yaml_path = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    sha = compute_file_sha256(robot_yaml_path)
    assert sha.startswith("sha256:")
    assert len(sha) == 7 + 64


def test_invalid_robot_spec_rejection(tmp_path):
    invalid_yaml = tmp_path / "invalid_robot.yaml"
    # Eksik joints
    invalid_yaml.write_text("name: broken_robot\nschema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_robot_spec(invalid_yaml)
