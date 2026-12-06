"""
Parity & Real-Sensor Contract Tests for `policy_nav_gru.json` (90D -> 6D GRU)
=============================================================================
1. Verifies PyTorch vs TypeScript `JsonMlpPolicyRunner` 50-step sequence parity
   (including mid-sequence `reset()`, `max_abs_err < 1e-5`).
2. Verifies real MuJoCo `prev_contacts` flow directly into `obs[69:75]`
   (zero oracle `getTerrainHeight` leakage).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from packages.algos.motion_engine.train_upper_nav_mujoco_gru import (
    CoupledUpperNavMujocoEnv,
    NAV_GRU_OUT_ARTIFACT,
    UPPER_GRU_OBS_DIM,
    UpperNavGruActorCritic,
)
from packages.core.validator import validate_policy_artifact

REPO_ROOT = Path(__file__).resolve().parent.parent
JSON_MLP_PATH = REPO_ROOT / "packages" / "web" / "policy-port" / "json_mlp.ts"


def test_upper_nav_gru_ts_parity_and_schema():
    assert NAV_GRU_OUT_ARTIFACT.exists(), f"Missing exported GRU artifact: {NAV_GRU_OUT_ARTIFACT}"
    art = json.loads(NAV_GRU_OUT_ARTIFACT.read_text(encoding="utf-8"))
    validate_policy_artifact(art, art["manifest"]["robot_hash"])

    w = art["weights"]
    norm = art["manifest"]["normalizer"]
    mean = torch.tensor(norm["mean"], dtype=torch.float32)
    inv_std = 1.0 / torch.sqrt(torch.tensor(norm["var"], dtype=torch.float32) + float(norm.get("eps", 1e-8)))

    model = UpperNavGruActorCritic(
        obs_dim=UPPER_GRU_OBS_DIM,
        enc_dim=len(w["layer_0_b"]),
        hidden_size=len(w["layer_1_b_ih"]) // 3,
        head_dim=len(w["layer_2_b"]),
        act_dim=len(w["layer_3_b"]),
    )
    with torch.no_grad():
        model.fc_in.weight.copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32))
        model.fc_in.bias.copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32))
        model.gru.weight_ih_l0.copy_(torch.tensor(w["layer_1_w_ih"], dtype=torch.float32))
        model.gru.weight_hh_l0.copy_(torch.tensor(w["layer_1_w_hh"], dtype=torch.float32))
        model.gru.bias_ih_l0.copy_(torch.tensor(w["layer_1_b_ih"], dtype=torch.float32))
        model.gru.bias_hh_l0.copy_(torch.tensor(w["layer_1_b_hh"], dtype=torch.float32))
        model.fc_mid.weight.copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32))
        model.fc_mid.bias.copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32))
        model.fc_out.weight.copy_(torch.tensor(w["layer_3_w"], dtype=torch.float32))
        model.fc_out.bias.copy_(torch.tensor(w["layer_3_b"], dtype=torch.float32))
    model.eval()

    rng = np.random.default_rng(123)
    seq = rng.normal(0.0, 0.5, size=(50, UPPER_GRU_OBS_DIM)).astype(np.float32)
    reset_at = 25

    py_outs = []
    h = torch.zeros(1, 1, model.hidden_size, dtype=torch.float32)
    with torch.no_grad():
        for t in range(50):
            if t == reset_at:
                h.zero_()
            x = torch.clamp((torch.tensor(seq[t : t + 1]) - mean) * inv_std, -5.0, 5.0)
            y, h = model.forward_actor_step(x, h)
            py_outs.append(y.squeeze(0).numpy().tolist())

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        seq_path = Path(tmpdir) / "seq.json"
        script_path = Path(tmpdir) / "run.mjs"
        seq_path.write_text(json.dumps(seq.tolist()), encoding="utf-8")
        script_path.write_text(
            f"""
import fs from 'node:fs';
import {{ JsonMlpPolicyRunner }} from {json.dumps(JSON_MLP_PATH.as_uri())};
const art = JSON.parse(fs.readFileSync({json.dumps(str(NAV_GRU_OUT_ARTIFACT))}, 'utf-8'));
const seq = JSON.parse(fs.readFileSync({json.dumps(str(seq_path))}, 'utf-8'));
const runner = new JsonMlpPolicyRunner();
runner.load(art);
const outs = [];
for (let t = 0; t < seq.length; t++) {{
  if (t === {reset_at}) runner.reset();
  const res = runner.act(new Float32Array(seq[t]));
  outs.push(Array.from(res.action));
}}
console.log(JSON.stringify(outs));
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [node, "--experimental-strip-types", str(script_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    ts_outs = np.array(json.loads(proc.stdout.strip()), dtype=np.float32)
    max_err = float(np.max(np.abs(np.array(py_outs, dtype=np.float32) - ts_outs)))
    assert max_err < 1e-5, f"PyTorch vs TypeScript GRU parity error too high: {max_err}"


def test_upper_nav_real_foot_contact_contract():
    env = CoupledUpperNavMujocoEnv(num_envs=2, num_threads=2, seed=42, device="cpu")
    env.reset_envs(np.arange(2, dtype=np.int32), randomize=False)
    env.base_env.prev_contacts[0] = np.array([False, True, False, True, False, True], dtype=bool)
    obs, _ = env.get_observations(add_noise=False)
    np.testing.assert_allclose(obs[0, 69:75], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], atol=1e-6)
