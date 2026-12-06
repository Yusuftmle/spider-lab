"""
GRU Policy Parity, Schema Validation & Overhang Raycast Tests (Faz 0)
=====================================================================
1. PyTorch (Linear -> ELU -> GRU -> Linear) vs TypeScript `JsonMlpPolicyRunner`
   50-step sequence parity (including mid-sequence `reset()`, `max_abs_err < 1e-5`).
2. `policy_artifact.schema.json` & `validate_policy_artifact` SHA256 gate.
3. `TorchBatchedTofElevationMemory` 3D `bottom_z` overhang raycast test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from packages.algos.motion_engine.tof_memory_gpu import TorchBatchedTofElevationMemory
from packages.core.validator import compute_dict_sha256, validate_policy_artifact

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "spec" / "schemas" / "policy_artifact.schema.json"
JSON_MLP_PATH = REPO_ROOT / "packages" / "web" / "policy-port" / "json_mlp.ts"


def test_gru_schema_and_ts_parity():
    torch.manual_seed(42)
    in_dim = 12
    enc_dim = 16
    hidden_size = 8
    out_dim = 4

    fc_in = nn.Linear(in_dim, enc_dim)
    gru = nn.GRU(enc_dim, hidden_size, batch_first=True)
    fc_out = nn.Linear(hidden_size, out_dim)

    weights = {
        "layer_0_w": fc_in.weight.detach().cpu().numpy().tolist(),
        "layer_0_b": fc_in.bias.detach().cpu().numpy().tolist(),
        "layer_1_w_ih": gru.weight_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_w_hh": gru.weight_hh_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_ih": gru.bias_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_hh": gru.bias_hh_l0.detach().cpu().numpy().tolist(),
        "layer_2_w": fc_out.weight.detach().cpu().numpy().tolist(),
        "layer_2_b": fc_out.bias.detach().cpu().numpy().tolist(),
    }

    manifest = {
        "schema_version": 1,
        "robot": "hexapod_test",
        "robot_hash": "sha256:" + "0" * 64,
        "obs_spec": [{"term": "test_obs", "dim": in_dim}],
        "action_spec": {"type": "pd_target_offset", "scale": 1.85, "clip": 1.0, "dim": out_dim},
        "normalizer": {"mean": [0.0] * in_dim, "var": [1.0] * in_dim, "eps": 1e-8},
        "control": {"physics_dt": 0.005, "decimation": 4},
        "network": {
            "layers": [
                {"type": "dense", "units": enc_dim, "act": "elu"},
                {"type": "gru", "hidden_size": hidden_size, "gate_order": "rzn"},
                {"type": "dense", "units": out_dim, "act": "linear"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights),
    }

    artifact = {"manifest": manifest, "weights": weights}
    assert validate_policy_artifact(artifact, schema_path=SCHEMA_PATH)

    # 50-step sequence with reset() at step 25
    rng = np.random.default_rng(123)
    obs_seq = rng.uniform(-1.5, 1.5, size=(50, in_dim)).astype(np.float32)

    py_outputs = []
    h = torch.zeros(1, 1, hidden_size)
    with torch.no_grad():
        for t in range(50):
            if t == 25:
                h.zero_()
            x = torch.from_numpy(obs_seq[t]).view(1, 1, in_dim)
            e = torch.nn.functional.elu(fc_in(x))
            g, h = gru(e, h)
            y = torch.clamp(fc_out(g), -1.0, 1.0)
            py_outputs.append(y.squeeze().numpy())
    py_outputs = np.stack(py_outputs, axis=0)

    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("Node.js not available in PATH for TS parity check")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        art_path = tmp / "artifact.json"
        obs_path = tmp / "obs.json"
        art_path.write_text(json.dumps(artifact), encoding="utf-8")
        obs_path.write_text(json.dumps(obs_seq.tolist()), encoding="utf-8")

        js_script = tmp / "run_parity.mjs"
        js_script.write_text(
            f"""
import fs from 'node:fs';
import {{ JsonMlpPolicyRunner }} from '{JSON_MLP_PATH.as_uri()}';

const artifact = JSON.parse(fs.readFileSync('{art_path.as_posix()}', 'utf8'));
const obsSeq = JSON.parse(fs.readFileSync('{obs_path.as_posix()}', 'utf8'));

const runner = new JsonMlpPolicyRunner();
runner.load(artifact);
runner.setWeightSpaceMode('surgical'); // Must be a no-op for GRU

const outs = [];
for (let t = 0; t < obsSeq.length; t++) {{
  if (t === 25) runner.reset();
  const res = runner.act(new Float32Array(obsSeq[t]));
  outs.push(Array.from(res.action));
}}
console.log(JSON.stringify(outs));
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [node_exe, "--experimental-strip-types", str(js_script)],
            capture_output=True,
            text=True,
            check=True,
        )
        ts_outputs = np.array(json.loads(proc.stdout.strip()), dtype=np.float32)

    max_err = float(np.max(np.abs(py_outputs - ts_outputs)))
    assert max_err < 1e-5, f"PyTorch vs TypeScript GRU parity error too high: {max_err}"


def test_tof_gpu_overhang_bottom_z():
    # Floating ceiling at x=0.40, y=0.0: bottom_z=0.105, top_z=0.165
    boxes = np.array([[0.40, 0.0, 0.15, 0.20, 0.165, 0.0, 0.105]], dtype=np.float32)
    mem = TorchBatchedTofElevationMemory(num_envs=1, boxes=boxes, device="cpu")

    # Ray starting at z=0.06 pointing straight ahead (+X) should pass UNDER the floating ceiling!
    env_ids = torch.tensor([0], dtype=torch.long)
    ox = torch.zeros((1, 64), dtype=torch.float32)
    oy = torch.zeros((1, 64), dtype=torch.float32)
    oz = torch.full((1, 64), 0.06, dtype=torch.float32)
    dx = torch.ones((1, 64), dtype=torch.float32)
    dy = torch.zeros((1, 64), dtype=torch.float32)
    dz = torch.zeros((1, 64), dtype=torch.float32)
    tx = torch.tensor([0.0], dtype=torch.float32)
    ty = torch.tensor([0.0], dtype=torch.float32)
    best_t, _ = mem._raycast_subset(ox, oy, oz, dx, dy, dz, tx, ty)
    assert float(best_t[0, 0]) > 0.9, f"Ray at z=0.06 should pass under bottom_z=0.105, got t={float(best_t[0, 0])}"

    # Ray starting at z=0.13 pointing straight ahead (+X) should HIT the front face of the overhang at x=0.25!
    oz_hi = torch.full((1, 64), 0.13, dtype=torch.float32)
    best_t_hi, _ = mem._raycast_subset(ox, oy, oz_hi, dx, dy, dz, tx, ty)
    assert abs(float(best_t_hi[0, 0]) - 0.25) < 1e-3, f"Ray at z=0.13 should hit x=0.25, got t={float(best_t_hi[0, 0])}"
