"""
Doğrulama ve Checksum Yardımcıları (Validator)
Contract-first mimarinin hash kontrolü ve schema doğrulamalarını yürütür.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from .types import RobotSpec, JointSpec, ControlSpec, PolicyManifest, PolicyArtifact, ObsTermSpec, ActionSpec


def compute_file_sha256(filepath: str | Path) -> str:
    """Dosya içeriğinin SHA256 özetini döner."""
    path = Path(filepath)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return f"sha256:{hasher.hexdigest()}"


def compute_bytes_sha256(data: bytes) -> str:
    """Byte verisinin SHA256 özetini döner."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def compute_dict_sha256(data: Dict[str, Any]) -> str:
    """Deterministik JSON serialization ile dict verisinin SHA256 özetini döner."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return compute_bytes_sha256(serialized)


def load_robot_spec(filepath: str | Path) -> RobotSpec:
    """robot.yaml dosyasını okur, doğrular ve RobotSpec nesnesi döner."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Robot spec file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Temel alan kontrolleri
    required_fields = ["name", "schema_version", "units", "frame", "joints", "default_pose", "feet", "control"]
    for req in required_fields:
        if req not in data:
            raise ValueError(f"Missing required field in robot spec: '{req}'")

    joints = [
        JointSpec(
            name=j["name"],
            limit=(float(j["limit"][0]), float(j["limit"][1])),
            kp=float(j["kp"]),
            kd=float(j["kd"]),
            effort_max=float(j["effort_max"]),
        )
        for j in data["joints"]
    ]

    control = ControlSpec(
        physics_dt=float(data["control"]["physics_dt"]),
        decimation=int(data["control"]["decimation"]),
    )

    return RobotSpec(
        name=data["name"],
        schema_version=int(data["schema_version"]),
        units=data["units"],
        frame=data["frame"],
        joints=joints,
        default_pose=[float(v) for v in data["default_pose"]],
        feet=data["feet"],
        control=control,
    )


def validate_robot_spec(filepath: str | Path, schema_path: Optional[str | Path] = None) -> bool:
    """robot.yaml dosyasını JSON schema'ya veya sözleşmeye göre doğrular."""
    spec = load_robot_spec(filepath)
    if len(spec.default_pose) != spec.num_dof:
        raise ValueError(
            f"default_pose dimension ({len(spec.default_pose)}) does not match num_dof ({spec.num_dof})"
        )
    return True


def validate_policy_artifact(
    artifact_dict: Dict[str, Any],
    expected_robot_hash: Optional[str] = None
) -> bool:
    """Politika artifact manifest ve weights bütünlüğünü doğrular."""
    if "manifest" not in artifact_dict or "weights" not in artifact_dict:
        raise ValueError("Artifact must contain both 'manifest' and 'weights' keys.")

    manifest = artifact_dict["manifest"]
    required_manifest_fields = [
        "schema_version",
        "robot",
        "robot_hash",
        "obs_spec",
        "action_spec",
        "normalizer",
        "control",
        "network",
        "weights_sha256",
    ]
    for field in required_manifest_fields:
        if field not in manifest:
            raise ValueError(f"Manifest missing required field: '{field}'")

    if expected_robot_hash and manifest["robot_hash"] != expected_robot_hash:
        raise ValueError(
            f"Robot hash mismatch! Artifact: {manifest['robot_hash']} vs Expected: {expected_robot_hash}"
        )

    # Ağırlık hash kontrolü
    calculated_weights_hash = compute_dict_sha256(artifact_dict["weights"])
    if manifest["weights_sha256"] != calculated_weights_hash:
        raise ValueError(
            f"Weights hash mismatch! Manifest: {manifest['weights_sha256']} vs Computed: {calculated_weights_hash}"
        )

    return True
