"""
Kapı 5: Golden Parity (< 1e-5) Doğrulayıcı & Sözleşmeli Politika İhracı.
Python Referans MLP <-> Node.js (Web Demo) <-> (varsa) Rust robot_core karşılaştırması yapar.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from packages.core.contract_errors import BundleSealError, ParityGateError
from packages.core.validator import (
    SCHEMAS_DIR,
    compute_dict_sha256,
    compute_file_sha256,
    load_robot_spec,
    validate_policy_artifact,
)
from packages.export.exporter import create_policy_artifact, save_policy_artifact
from packages.export.python_mlp import PythonMlpRunner

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NODE_PARITY_SCRIPT = REPO_ROOT / "packages" / "web" / "policy-port" / "run_parity.mjs"


def build_standard_obs_spec(num_dof: int) -> List[Dict[str, Any]]:
    return [
        {"term": "base_ang_vel", "dim": 3, "scale": 0.25, "clip": 5.0},
        {"term": "projected_gravity", "dim": 3},
        {"term": "command_vel", "dim": 3},
        {"term": "command_pose", "dim": 4},
        {"term": "joint_pos_rel", "dim": num_dof},
        {"term": "joint_vel", "dim": num_dof, "scale": 0.05},
        {"term": "last_action", "dim": num_dof},
        {"term": "gait_phase", "dim": 2, "real_sensor": {"type": "software_clock", "frequency_hz": 1.5}},
    ]


def export_baseline_policy(
    robot_yaml_path: str | Path,
    out_policy_path: str | Path,
    blueprint: Dict[str, Any],
    *,
    hidden_units: int = 64,
    seed: int = 42,
) -> Path:
    """
    Sözleşmeye %100 uyumlu, deterministik başlangıç/denge politikası (walk.json) üretir.
    Gerçek RL eğitimi sonrası `apps.robot_cli train` ile üzerine yazılır.
    """
    robot_spec = load_robot_spec(robot_yaml_path)
    obs_spec = build_standard_obs_spec(robot_spec.num_dof)
    in_dim = sum(int(t["dim"]) for t in obs_spec)
    out_dim = robot_spec.num_dof

    rng = random.Random(seed)
    # Küçük deterministik ağırlıklar -> güvenli, salınımsız duruş tepkisi
    w0 = [[(rng.random() * 2.0 - 1.0) * 0.04 for _ in range(in_dim)] for _ in range(hidden_units)]
    b0 = [0.0 for _ in range(hidden_units)]
    w1 = [[(rng.random() * 2.0 - 1.0) * 0.02 for _ in range(hidden_units)] for _ in range(out_dim)]
    b1 = [0.0 for _ in range(out_dim)]

    weights = {
        "layer_0_w": w0,
        "layer_0_b": b0,
        "layer_1_w": w1,
        "layer_1_b": b1,
    }
    network_layers = [
        {"type": "dense", "units": hidden_units, "in_dim": in_dim, "out_dim": hidden_units, "act": "elu"},
        {"type": "dense", "units": out_dim, "in_dim": hidden_units, "out_dim": out_dim, "act": "linear"},
    ]
    action_scale = float(blueprint["rl_contract"]["action_scale"])
    action_spec = {
        "type": "pd_target_offset",
        "scale": action_scale,
        "clip": 1.0,
        "dim": out_dim,
    }
    normalizer = {
        "mean": [0.0] * in_dim,
        "var": [1.0] * in_dim,
        "eps": 1e-8,
    }

    artifact = create_policy_artifact(
        robot_yaml_path=robot_yaml_path,
        weights=weights,
        network_layers=network_layers,
        obs_spec=obs_spec,
        action_spec=action_spec,
        normalizer=normalizer,
        kind="perpetual",
        slot="walk",
        description="Baseline contract policy (auto-generated; run `robot_cli train` for RL locomotion)",
    )
    out_p = Path(out_policy_path)
    save_policy_artifact(artifact, out_p)
    return out_p


def _find_rust_robotctl() -> Optional[Path]:
    candidates = [
        REPO_ROOT / "runtime_rust" / "target" / "release" / "robotctl.exe",
        REPO_ROOT / "runtime_rust" / "target" / "debug" / "robotctl.exe",
        REPO_ROOT / "runtime_rust" / "target" / "release" / "robotctl",
        REPO_ROOT / "runtime_rust" / "target" / "debug" / "robotctl",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def verify_policy_parity(
    policy_path: str | Path,
    robot_yaml_path: str | Path,
    *,
    num_samples: int = 1000,
    tolerance: float = 1e-5,
    out_report_path: Optional[str | Path] = None,
    seed: int = 1337,
) -> Dict[str, Any]:
    """
    Politika dosyasını şema, robot_hash, Python<->JS(<->Rust) Golden Parity açısından doğrular.
    """
    pol_p = Path(policy_path)
    rob_p = Path(robot_yaml_path)
    if not pol_p.exists():
        raise BundleSealError(
            f"Politika dosyası bulunamadı: {pol_p}",
            remediation="Önce politika üretin veya `apps.robot_cli build` çalıştırın.",
            part=str(pol_p),
        )

    artifact = json.loads(pol_p.read_text(encoding="utf-8"))
    expected_robot_hash = compute_file_sha256(rob_p)
    robot_spec = load_robot_spec(rob_p)

    try:
        validate_policy_artifact(
            artifact,
            expected_robot_hash=expected_robot_hash,
            schema_path=SCHEMAS_DIR / "policy_artifact.schema.json",
        )
    except Exception as exc:
        raise BundleSealError(
            f"Politika sözleşme/hash doğrulaması başarısız ({pol_p.name}): {exc}",
            remediation="Politikayı güncel `robot.yaml` hash'i ile yeniden dışa aktarın.",
            part=str(pol_p),
        ) from exc

    manifest = artifact["manifest"]
    obs_len = sum(int(t["dim"]) for t in manifest["obs_spec"])
    action_len = int(manifest["action_spec"]["dim"])
    if action_len != robot_spec.num_dof:
        raise BundleSealError(
            f"Politika çıkış boyutu ({action_len}) robot eklem sayısı ({robot_spec.num_dof}) ile uyuşmuyor!",
            remediation="Doğru robot için eğitilmiş politikayı kullanın.",
            part=str(pol_p),
        )

    pol_hz = 1.0 / (float(manifest["control"]["physics_dt"]) * int(manifest["control"]["decimation"]))
    if abs(pol_hz - robot_spec.control.policy_hz) > 1e-3:
        raise BundleSealError(
            f"Politika kontrol frekansı ({pol_hz} Hz) robot.yaml ({robot_spec.control.policy_hz} Hz) ile uyuşmuyor!",
            remediation="physics_dt ve decimation değerlerini eşitleyin.",
            part=str(pol_p),
        )

    rng = random.Random(seed)
    observations = [[(rng.random() * 4.0 - 2.0) for _ in range(obs_len)] for _ in range(num_samples)]

    py_runner = PythonMlpRunner(artifact)
    py_actions = [py_runner.forward(obs)[0] for obs in observations]

    # Node.js parity
    node_exe = shutil.which("node")
    if node_exe is None or not NODE_PARITY_SCRIPT.exists():
        raise ParityGateError(
            "Node.js veya run_parity.mjs bulunamadığı için Golden Parity doğrulanamadı!",
            remediation="Node.js kurun ve packages/web/policy-port/run_parity.mjs yolunu doğrulayın.",
            part=str(pol_p),
        )

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        payload_path = Path(td) / "parity_payload.json"
        payload_path.write_text(json.dumps({"artifact": artifact, "observations": observations}), encoding="utf-8")
        res = subprocess.run(
            [node_exe, str(NODE_PARITY_SCRIPT), str(payload_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise ParityGateError(
                f"JS/TS Parity çalıştırması başarısız: {res.stderr.strip()}",
                remediation="run_parity.mjs ve politika katman ağırlıklarını kontrol edin.",
                part=str(pol_p),
            )
        js_actions = json.loads(res.stdout)["actions"]

        max_abs_diff = 0.0
        for s_idx in range(num_samples):
            for j_idx in range(action_len):
                diff = abs(float(py_actions[s_idx][j_idx]) - float(js_actions[s_idx][j_idx]))
                if diff > max_abs_diff:
                    max_abs_diff = diff

        rust_checked = False
        rust_max_diff: Optional[float] = None
        rust_bin = _find_rust_robotctl()
        if rust_bin is not None:
            r_res = subprocess.run(
                [str(rust_bin), "parity-check", "--payload", str(payload_path)],
                capture_output=True,
                text=True,
            )
            if r_res.returncode != 0:
                raise ParityGateError(
                    f"Rust parity-check başarısız: {r_res.stderr.strip()}",
                    remediation="runtime_rust JsonMlpRunner çıktısını kontrol edin.",
                    part=str(pol_p),
                )
            rust_actions = json.loads(r_res.stdout)["actions"]
            r_diff = 0.0
            for s_idx in range(num_samples):
                for j_idx in range(action_len):
                    d = abs(float(py_actions[s_idx][j_idx]) - float(rust_actions[s_idx][j_idx]))
                    if d > r_diff:
                        r_diff = d
            rust_checked = True
            rust_max_diff = r_diff
            max_abs_diff = max(max_abs_diff, r_diff)

    if max_abs_diff >= tolerance:
        raise ParityGateError(
            f"Golden Parity ihlali! max_abs_diff={max_abs_diff:.8e} >= {tolerance:.1e}",
            remediation="Normalizer, aktivasyon (ELU/ReLU/Tanh) ve float32 hassasiyetini kontrol edin.",
            part=str(pol_p),
        )

    report = {
        "policy_path": str(pol_p),
        "policy_sha256": compute_file_sha256(pol_p),
        "robot_hash": expected_robot_hash,
        "obs_len": obs_len,
        "action_len": action_len,
        "control_hz": round(pol_hz, 3),
        "num_samples": num_samples,
        "tolerance": tolerance,
        "max_abs_diff": max_abs_diff,
        "rust_checked": rust_checked,
        "rust_max_abs_diff": rust_max_diff,
        "passed": True,
    }
    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
