"""
Golden Parity Testi: Python vs TypeScript/Node.js Inference
1000 rastgele gözlem üzerinde iki platformun çıktısını karşılaştırır.
Tolerans eşiği: 1e-5
"""

import json
import math
import random
import subprocess
import sys
from pathlib import Path
import pytest

from packages.core.validator import compute_file_sha256, compute_dict_sha256
from packages.export.python_mlp import PythonMlpRunner

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def generate_synthetic_weights(in_dim: int, hidden_dim: int, out_dim: int, seed: int = 42):
    rng = random.Random(seed)

    def rand_matrix(rows, cols, scale=0.1):
        return [[(rng.random() * 2.0 - 1.0) * scale for _ in range(cols)] for _ in range(rows)]

    def rand_vector(dim, scale=0.01):
        return [(rng.random() * 2.0 - 1.0) * scale for _ in range(dim)]

    return {
        "layer_0_w": rand_matrix(hidden_dim, in_dim),
        "layer_0_b": rand_vector(hidden_dim),
        "layer_1_w": rand_matrix(out_dim, hidden_dim),
        "layer_1_b": rand_vector(out_dim),
    }


def test_python_js_parity_golden_1000(tmp_path):
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    assert robot_yaml.exists()
    robot_hash = compute_file_sha256(robot_yaml)

    in_dim = 33
    hidden_dim = 64
    out_dim = 8
    num_samples = 1000

    weights = generate_synthetic_weights(in_dim, hidden_dim, out_dim)
    weights_hash = compute_dict_sha256(weights)

    # 33 boyutlu gözlem normalizasyonu
    mean = [0.05 * (i % 5) for i in range(in_dim)]
    var = [1.0 + 0.1 * (i % 3) for i in range(in_dim)]

    artifact = {
        "manifest": {
            "schema_version": 1,
            "robot": "quadruped_8dof",
            "robot_hash": robot_hash,
            "obs_spec": [
                {"term": "base_ang_vel", "dim": 3, "scale": 0.25, "clip": 5.0},
                {"term": "projected_gravity", "dim": 3},
                {"term": "command_vel", "dim": 3},
                {"term": "joint_pos_rel", "dim": 8},
                {"term": "joint_vel", "dim": 8, "scale": 0.05},
                {"term": "last_action", "dim": 8},
            ],
            "action_spec": {"type": "pd_target_offset", "scale": 0.5, "clip": 1.0, "dim": out_dim},
            "normalizer": {"mean": mean, "var": var, "eps": 1e-8},
            "control": {"physics_dt": 0.005, "decimation": 4},
            "network": {
                "layers": [
                    {"type": "dense", "units": hidden_dim, "act": "elu"},
                    {"type": "dense", "units": out_dim, "act": "linear"},
                ]
            },
            "weights_sha256": weights_hash,
        },
        "weights": weights,
    }

    # 1000 sentetik gözlem üret
    rng = random.Random(1337)
    observations = [
        [(rng.random() * 4.0 - 2.0) for _ in range(in_dim)]
        for _ in range(num_samples)
    ]

    # Python inference
    py_runner = PythonMlpRunner(artifact)
    py_actions = [py_runner.forward(obs)[0] for obs in observations]

    # Node.js runner için veriyi hazırla
    parity_json = tmp_path / "parity_payload.json"
    payload = {
        "artifact": artifact,
        "observations": observations,
    }
    parity_json.write_text(json.dumps(payload), encoding="utf-8")

    # Node.js'i çağır
    node_script = WORKSPACE_ROOT / "packages" / "web" / "policy-port" / "run_parity.mjs"
    res = subprocess.run(
        ["node", str(node_script), str(parity_json)],
        capture_output=True,
        text=True,
        check=True,
    )

    js_output = json.loads(res.stdout)
    js_actions = js_output["actions"]

    assert len(py_actions) == len(js_actions) == num_samples

    # Parity toleransı: max fark 1e-5
    max_abs_diff = 0.0
    for s_idx in range(num_samples):
        for j_idx in range(out_dim):
            diff = abs(py_actions[s_idx][j_idx] - js_actions[s_idx][j_idx])
            if diff > max_abs_diff:
                max_abs_diff = diff

    print(f"\n[Golden Parity] Max absolute difference over {num_samples} samples: {max_abs_diff:.8e}")
    assert max_abs_diff < 1e-5, f"Parity ihlali! Max fark {max_abs_diff} > 1e-5"


def test_octopod_8leg_real_walk_parity_1000(tmp_path):
    policy_path = WORKSPACE_ROOT / "artifacts" / "policies" / "policy_walk.json"
    assert policy_path.exists(), "policy_walk.json bulunamadi!"
    artifact = json.loads(policy_path.read_text(encoding="utf-8"))

    manifest = artifact["manifest"]
    obs_spec = manifest["obs_spec"]
    in_dim = sum(term["dim"] for term in obs_spec)
    out_dim = manifest["action_spec"]["dim"]
    assert in_dim == 87, f"Beklenen 87D gözlem, bulunan: {in_dim}"
    assert out_dim == 24, f"Beklenen 24D eylem, bulunan: {out_dim}"

    num_samples = 1000
    rng = random.Random(42)
    observations = [
        [(rng.random() * 4.0 - 2.0) for _ in range(in_dim)]
        for _ in range(num_samples)
    ]

    # Python inference
    py_runner = PythonMlpRunner(artifact)
    py_actions = [py_runner.forward(obs)[0] for obs in observations]

    # Node.js inference
    parity_json = tmp_path / "octopod_parity_payload.json"
    payload = {
        "artifact": artifact,
        "observations": observations,
    }
    parity_json.write_text(json.dumps(payload), encoding="utf-8")

    node_script = WORKSPACE_ROOT / "packages" / "web" / "policy-port" / "run_parity.mjs"
    res = subprocess.run(
        ["node", str(node_script), str(parity_json)],
        capture_output=True,
        text=True,
        check=True,
    )

    js_output = json.loads(res.stdout)
    js_actions = js_output["actions"]

    assert len(py_actions) == len(js_actions) == num_samples

    max_abs_diff = 0.0
    for s_idx in range(num_samples):
        for j_idx in range(out_dim):
            diff = abs(py_actions[s_idx][j_idx] - js_actions[s_idx][j_idx])
            if diff > max_abs_diff:
                max_abs_diff = diff

    print(f"\n[Octopod 24-DOF Golden Parity] Max absolute difference over {num_samples} samples: {max_abs_diff:.8e}")
    assert max_abs_diff < 1e-5, f"Parity ihlali! Max fark {max_abs_diff} > 1e-5"
