"""
Politika Dışa Aktarıcı (Policy Exporter)
Eğitilen model ve robot konfigürasyonunu sözleşmeye uygun doğrulanabilir bir JSON artifact'a paketler.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List
from packages.core.validator import compute_file_sha256, compute_dict_sha256, load_robot_spec
from packages.core.types import RobotSpec


def create_policy_artifact(
    robot_yaml_path: str | Path,
    weights: Dict[str, Any],
    network_layers: List[Dict[str, Any]],
    obs_spec: List[Dict[str, Any]],
    action_spec: Dict[str, Any],
    normalizer: Dict[str, Any],
    kind: str = "perpetual",
    slot: str = "walk",
    duration_s: Optional[float] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Sözleşmeye uygun doğrulanabilir PolicyArtifact sözlüğü üretir."""
    robot_spec: RobotSpec = load_robot_spec(robot_yaml_path)
    robot_hash = compute_file_sha256(robot_yaml_path)
    weights_hash = compute_dict_sha256(weights)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": robot_spec.name,
        "robot_hash": robot_hash,
        "kind": kind,
        "slot": slot,
        "obs_spec": obs_spec,
        "action_spec": action_spec,
        "normalizer": normalizer,
        "control": {
            "physics_dt": robot_spec.control.physics_dt,
            "decimation": robot_spec.control.decimation,
        },
        "network": {
            "layers": network_layers
        },
        "weights_sha256": weights_hash,
    }

    if duration_s is not None:
        manifest["duration_s"] = duration_s
    if description is not None:
        manifest["description"] = description

    return {
        "manifest": manifest,
        "weights": weights,
    }


def save_policy_artifact(artifact: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
