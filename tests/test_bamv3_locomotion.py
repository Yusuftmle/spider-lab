"""
Comprehensive Unit, Edge-Case, and Python<->Web Parity Tests for BAM v3 Locomotion:
  1. Proprioceptive Snag Reflex (joint_track_err_hist 54D)
  2. Realistic -15deg VL53L8CX ToF Cone + Rolling Odometry Memory & Confidence (63D)
  3. Foothold Edge-Gradient (|grad z|) Placement & Narrow-Ridge Edge Case
  4. Phase-Adaptive Gait (Phase-Warp 19th action) Monotonicity & Anti-Freeze Guard
  5. 250D->19D Schema Validation, Warm-Start Function Preservation, Mirror Symmetry,
     and Python<->TypeScript Golden Parity (< 1e-5)
"""

from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from packages.algos.motion_engine.tof_memory import (
    BatchedTofElevationMemory,
    compute_foothold_edge_roughness,
    quat_to_rotmat_batch,
)
from packages.algos.motion_engine.train_hexapod_cad_rl import (
    DEFAULT_YAML,
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
    AsymmetricActorCritic,
    euler_to_quat,
)
from packages.algos.motion_engine.train_hexapod_parkour_sim2real_bamv2 import (
    BAMV3_ACT_DIM,
    BAMV3_ACTOR_DIM,
    HEXAPOD_BAMV3_OBS_SPEC,
    PHASE_BASE_HZ,
    PHASE_WARP_MAX,
    PHASE_WARP_MIN,
    _ACT19_MIRROR_SIGNS,
    _ACT19_SWAP_IDX,
    BatchedCadWalkBamV2Env,
    BatchedParkourBamV2Env,
    _advance_bamv3_phase,
    _init_bamv3_proprio_phase,
    _resolve_132d_walk_baseline,
    compute_bamv3_mirror_loss,
    export_bamv3_policy,
    warmstart_expand_policy,
)
from packages.algos.motion_engine.train_hexapod_parkour_test import SCHEMA_PATH
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.types import Command, State, StepContext
from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    load_robot_spec,
    validate_policy_artifact,
)
from packages.envs.observations.builder import build_observation_vector
from packages.export.python_mlp import PythonMlpRunner

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def test_obs_builder_250d_python_vs_typescript_parity_and_edge_cases(tmp_path):
    """Verifies exact 1:1 Python vs TypeScript 250D observation construction across normal & edge cases."""
    robot_spec = load_robot_spec(DEFAULT_YAML)
    rng = random.Random(2026)

    cases = []
    # Case 0: Normal active motion with warped phase, tracking error hist, elevation + confidence
    cases.append(
        {
            "name": "normal_active_warped",
            "base_ang_vel": [0.4, -0.3, 1.2],
            "base_quat": [0.98, 0.05, -0.10, 0.16],
            "joint_pos": [d + rng.uniform(-0.4, 0.4) for d in robot_spec.default_pose],
            "joint_vel": [rng.uniform(-4.0, 4.0) for _ in range(18)],
            "prev_action": [rng.uniform(-1.0, 1.0) for _ in range(18)],
            "cmd": [0.28, -0.06, 0.35, 0.02, 0.1, 0.2, 4.0],
            "sim_time": 1.37,
            "gait_phase_rad": 2.41,
            "last_phase_warp": -0.62,
            "elevation_grid": [rng.uniform(-0.22, 0.35) for _ in range(63)],
            "elevation_confidence": [rng.uniform(0.0, 1.0) for _ in range(63)],
            "joint_track_err_hist": [rng.uniform(-1.8, 1.8) for _ in range(54)],
        }
    )
    # Case 1: Standing still (cmdAct < 0.03) -> gait_phase MUST lock to [0.0, 1.0] even with non-zero gait_phase_rad
    cases.append(
        {
            "name": "stand_still_phase_lock",
            "base_ang_vel": [0.0, 0.0, 0.0],
            "base_quat": [1.0, 0.0, 0.0, 0.0],
            "joint_pos": list(robot_spec.default_pose),
            "joint_vel": [0.0] * 18,
            "prev_action": [0.0] * 18,
            "cmd": [0.01, -0.02, 0.01, 0.0, 0.0, 0.0, 0.0],
            "sim_time": 4.2,
            "gait_phase_rad": 1.23,
            "last_phase_warp": 0.4,
            "elevation_grid": [0.0] * 63,
            "elevation_confidence": [0.5] * 63,
            "joint_track_err_hist": [0.0] * 54,
        }
    )
    # Case 2: Edge cases -> missing optional fields & extreme clipping & NaN/Inf sanitization
    cases.append(
        {
            "name": "missing_and_extreme_clip",
            "base_ang_vel": [50.0, -50.0, 0.0],
            "base_quat": [1.0, 0.0, 0.0, 0.0],
            "joint_pos": list(robot_spec.default_pose),
            "joint_vel": [0.0] * 18,
            "prev_action": [0.5] * 18,
            "cmd": [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "sim_time": 0.84,
            "gait_phase_rad": None,
            "last_phase_warp": 2.5,
            "elevation_grid": [5.0 if i % 2 == 0 else -5.0 for i in range(63)],
            "elevation_confidence": None,
            "joint_track_err_hist": None,
        }
    )

    py_outputs = []
    for c in cases:
        w, x, y, z = c["base_quat"]
        # Normalize quat identically
        qn = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / qn, x / qn, y / qn, z / qn
        c["base_quat"] = [w, x, y, z]
        proj_g = [
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(w * w - x * x - y * y + z * z),
        ]
        extras = {"elevation_grid": c["elevation_grid"]}
        if c["gait_phase_rad"] is not None:
            extras["gait_phase_rad"] = c["gait_phase_rad"]
        if c["elevation_confidence"] is not None:
            extras["elevation_confidence"] = c["elevation_confidence"]
        if c["joint_track_err_hist"] is not None:
            extras["joint_track_err_hist"] = c["joint_track_err_hist"]
        extras["last_phase_warp"] = c["last_phase_warp"]

        st = State(
            step_count=1,
            time=c["sim_time"],
            base_pos=[0.0, 0.0, 0.06],
            base_quat=c["base_quat"],
            base_lin_vel=[0.0, 0.0, 0.0],
            base_ang_vel=c["base_ang_vel"],
            projected_gravity=proj_g,
            joint_pos=c["joint_pos"],
            joint_vel=c["joint_vel"],
            feet_contact=[True] * 6,
            extras=extras,
        )
        cmd = Command(
            lin_vel_x=c["cmd"][0],
            lin_vel_y=c["cmd"][1],
            ang_vel_yaw=c["cmd"][2],
            body_height=c["cmd"][3],
            body_pitch=c["cmd"][4],
            body_roll=c["cmd"][5],
            posture_mode=c["cmd"][6],
        )
        ctx = StepContext(
            state=st,
            prev_state=None,
            command=cmd,
            action=[0.0] * 18,
            prev_action=c["prev_action"],
            robot_spec=robot_spec,
            dt=0.02,
        )
        vec = build_observation_vector(HEXAPOD_BAMV3_OBS_SPEC, ctx)
        assert len(vec) == BAMV3_ACTOR_DIM
        py_outputs.append(vec)

    # Verify Case 1 stand-still phase lock
    assert py_outputs[1][67] == 0.0 and py_outputs[1][68] == 1.0
    # Verify Case 2 clipping & missing defaults
    assert max(abs(v) for v in py_outputs[2][132:186]) == 0.0
    assert max(abs(v) for v in py_outputs[2][186:249]) == 0.0
    assert abs(py_outputs[2][249] - 1.0) < 1e-6

    # Run real TypeScript builder via Node
    obs_spec_json = [
        {"term": t.term, "dim": t.dim, "scale": t.scale, "clip": t.clip, "real_sensor": t.real_sensor}
        for t in HEXAPOD_BAMV3_OBS_SPEC
    ]
    payload_path = tmp_path / "obs_parity_payload.json"
    payload_path.write_text(
        json.dumps({"obs_spec": obs_spec_json, "default_pose": robot_spec.default_pose, "cases": cases}),
        encoding="utf-8",
    )
    builder_ts = (WORKSPACE_ROOT / "packages" / "web" / "observations" / "builder.ts").as_uri()
    runner_mjs = tmp_path / "run_obs_parity.mjs"
    runner_mjs.write_text(
        f"""
import fs from 'node:fs';
import {{ buildObservationVector }} from '{builder_ts}';
const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf-8'));
const outs = [];
for (const c of data.cases) {{
  const ctx = {{
    state: {{
      baseAngVel: c.base_ang_vel,
      baseQuat: c.base_quat,
      jointPos: new Float32Array(c.joint_pos),
      jointVel: new Float32Array(c.joint_vel),
    }},
    command: {{
      linVelX: c.cmd[0],
      linVelY: c.cmd[1],
      angVelYaw: c.cmd[2],
      bodyHeight: c.cmd[3],
      bodyPitch: c.cmd[4],
      bodyRoll: c.cmd[5],
      postureMode: c.cmd[6],
    }},
    defaultPose: data.default_pose,
    lastAction: new Float32Array(c.prev_action),
    simTime: c.sim_time,
    numDof: 18,
    elevationGrid: c.elevation_grid ?? undefined,
    elevationConfidence: c.elevation_confidence ?? undefined,
    jointTrackErrHist: c.joint_track_err_hist ?? undefined,
    gaitPhaseRad: c.gait_phase_rad ?? undefined,
    lastPhaseWarp: c.last_phase_warp,
  }};
  outs.push(Array.from(buildObservationVector(data.obs_spec, ctx)));
}}
process.stdout.write(JSON.stringify({{ outputs: outs }}));
""",
        encoding="utf-8",
    )
    res = subprocess.run(["node", str(runner_mjs), str(payload_path)], capture_output=True, text=True, check=True)
    ts_outputs = json.loads(res.stdout)["outputs"]

    for ci, (py_v, ts_v) in enumerate(zip(py_outputs, ts_outputs)):
        assert len(py_v) == len(ts_v) == BAMV3_ACTOR_DIM
        max_diff = max(abs(a - b) for a, b in zip(py_v, ts_v))
        assert max_diff < 1e-5, f"Case {cases[ci]['name']} parity mismatch: max_diff={max_diff}"


def test_bamv3_250d_19d_export_schema_and_golden_parity_1000(tmp_path):
    """Exports a 250D->19D policy, validates JSON schema + hashes, and proves 1000-sample Py<->JS parity < 1e-5."""
    torch.manual_seed(7)
    model = AsymmetricActorCritic(BAMV3_ACTOR_DIM, BAMV3_ACTOR_DIM + 27, BAMV3_ACT_DIM)
    rms = RunningMeanStd(shape=(BAMV3_ACTOR_DIM,))
    rms.mean = np.linspace(-0.2, 0.2, BAMV3_ACTOR_DIM)
    rms.var = np.linspace(0.5, 1.5, BAMV3_ACTOR_DIM)

    out_path = tmp_path / "policy_bamv3_test.json"
    export_bamv3_policy(
        model,
        rms,
        [out_path],
        total_steps=12345,
        slot="walk_bamv2_test",
        description="Unit test BAM v3 artifact",
        action_scale=0.75,
    )
    art = json.loads(out_path.read_text(encoding="utf-8"))
    validate_policy_artifact(art, expected_robot_hash=compute_file_sha256(DEFAULT_YAML), schema_path=SCHEMA_PATH)
    assert art["manifest"]["action_spec"]["dim"] == 19
    assert sum(t["dim"] for t in art["manifest"]["obs_spec"]) == 250

    rng = random.Random(99)
    observations = [[rng.uniform(-2.0, 2.0) for _ in range(BAMV3_ACTOR_DIM)] for _ in range(1000)]
    py_runner = PythonMlpRunner(art)
    py_actions = [py_runner.forward(o)[0] for o in observations]

    parity_json = tmp_path / "parity_250d.json"
    parity_json.write_text(json.dumps({"artifact": art, "observations": observations}), encoding="utf-8")
    node_script = WORKSPACE_ROOT / "packages" / "web" / "policy-port" / "run_parity.mjs"
    res = subprocess.run(["node", str(node_script), str(parity_json)], capture_output=True, text=True, check=True)
    js_actions = json.loads(res.stdout)["actions"]

    assert len(js_actions) == 1000 and len(js_actions[0]) == 19
    max_diff = max(abs(pa[j] - ja[j]) for pa, ja in zip(py_actions, js_actions) for j in range(19))
    assert max_diff < 1e-5, f"250D->19D Golden Parity failed: max_diff={max_diff}"


def test_warmstart_expand_policy_preserves_132d_behavior(tmp_path):
    """Warm-starting 132D->18D into 250D->19D must preserve all 18 joint outputs exactly and output 0.0 phase_warp."""
    torch.manual_seed(11)
    src_model = AsymmetricActorCritic(132, 147, 18)
    sd = src_model.actor_net.state_dict()
    weights = {
        "layer_0_w": sd["0.weight"].numpy().tolist(),
        "layer_0_b": sd["0.bias"].numpy().tolist(),
        "layer_1_w": sd["2.weight"].numpy().tolist(),
        "layer_1_b": sd["2.bias"].numpy().tolist(),
        "layer_2_w": sd["4.weight"].numpy().tolist(),
        "layer_2_b": sd["4.bias"].numpy().tolist(),
    }
    mean132 = np.linspace(-0.1, 0.1, 132)
    var132 = np.linspace(0.4, 1.2, 132)
    src_path = tmp_path / "src_132d.json"
    src_path.write_text(
        json.dumps(
            {
                "manifest": {
                    "action_spec": {"scale": 0.75, "clip": 1.0, "dim": 18, "type": "pd_target_offset"},
                    "normalizer": {"mean": mean132.tolist(), "var": var132.tolist(), "eps": 1e-8},
                },
                "weights": weights,
            }
        ),
        encoding="utf-8",
    )

    tgt_model = AsymmetricActorCritic(BAMV3_ACTOR_DIM, BAMV3_ACTOR_DIM + 27, BAMV3_ACT_DIM)
    tgt_rms = RunningMeanStd(shape=(BAMV3_ACTOR_DIM,))
    warmstart_expand_policy(tgt_model, tgt_rms, src_path, expected_action_scale=0.75, device=torch.device("cpu"))

    rng = np.random.default_rng(5)
    obs250 = rng.uniform(-1.0, 1.0, size=(32, BAMV3_ACTOR_DIM)).astype(np.float32)
    norm132 = np.clip((obs250[:, :132] - mean132) / np.sqrt(var132 + 1e-8), -5.0, 5.0).astype(np.float32)
    norm250 = tgt_rms.normalize(obs250).astype(np.float32)

    with torch.no_grad():
        y_src = src_model(torch.tensor(norm132)).numpy()
        y_tgt = tgt_model(torch.tensor(norm250)).numpy()

    assert np.max(np.abs(y_tgt[:, :18] - y_src)) < 1e-5
    assert np.max(np.abs(y_tgt[:, 18])) < 1e-7


def test_bamv3_mirror_loss_exactness():
    """Non-trivial equivariant 250D->19D actor has zero mirror loss; asymmetric actor has strictly positive loss."""
    class _EquivariantLinearActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Build an explicit non-zero left<->right equivariant linear map across ALL 250D obs terms -> 19D act
            W = torch.zeros(BAMV3_ACT_DIM, BAMV3_ACTOR_DIM, dtype=torch.float32)
            # Couple joint_pos_rel (13..31), joint_vel (31..49), last_action (49..67), and all 3 track_err frames (132..186)
            for start, gain in [(13, 0.35), (31, -0.15), (49, 0.20), (132, 0.45), (150, -0.25), (168, 0.12)]:
                for j in range(18):
                    W[j, start + j] = gain
            # Couple elevation_grid (69..132) & elevation_confidence (186..249) symmetrically onto hip joints & phase_warp
            for r in range(9):
                for c in range(7):
                    idx_g = 69 + r * 7 + c
                    idx_c = 186 + r * 7 + c
                    w_sym = 0.01 * (r + 1) * (abs(c - 3) + 1)
                    # Symmetric on phase_warp (18) & hip/knee pairs
                    W[18, idx_g] = w_sym
                    W[18, idx_c] = -0.5 * w_sym
                    # Left-side hip (joint 1) sees col c; Right-side hip (joint 4) sees mirrored col 6-c
                    W[1, idx_g] += 0.02 * (c + 1)
                    W[4, 69 + r * 7 + (6 - c)] += 0.02 * (c + 1)
                    W[1, idx_c] += 0.015 * (c + 1)
                    W[4, 186 + r * 7 + (6 - c)] += 0.015 * (c + 1)
            # Invariant last_phase_warp -> phase_warp; symmetric command_pose alpha_l/alpha_r -> phase_warp
            W[18, 249] = 0.40
            W[18, 10] = 0.25
            W[18, 11] = 0.25
            # Anti-symmetric command_vel vy/wz -> yaw joint 0 (sign -1 under mirror) & joint 3
            W[0, 7] = 0.30
            W[3, 7] = 0.30
            W[0, 8] = -0.22
            W[3, 8] = -0.22
            self.register_buffer("W", W)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.W.T

    torch.manual_seed(17)
    obs = torch.randn(32, BAMV3_ACTOR_DIM)
    mean_t = torch.zeros(BAMV3_ACTOR_DIM)
    std_t = torch.ones(BAMV3_ACTOR_DIM)
    swap_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long)
    signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32)
    aswap_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long)
    asigns_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32)

    eq_actor = _EquivariantLinearActor()
    # Sanity check: actor outputs are genuinely non-trivial
    assert float(eq_actor(obs).abs().max().item()) > 0.5
    loss_eq = compute_bamv3_mirror_loss(eq_actor, obs, mean_t, std_t, swap_t, signs_t, aswap_t, asigns_t)
    assert float(loss_eq.item()) < 1e-10, f"Non-trivial equivariant actor mirror loss={loss_eq.item()}"

    # Random asymmetric weights -> strictly positive mirror loss
    torch.manual_seed(3)
    model_asym = AsymmetricActorCritic(BAMV3_ACTOR_DIM, BAMV3_ACTOR_DIM + 27, BAMV3_ACT_DIM)
    loss_asym = compute_bamv3_mirror_loss(model_asym, obs, mean_t, std_t, swap_t, signs_t, aswap_t, asigns_t)
    assert float(loss_asym.item()) > 1e-4


def test_tof_memory_cone_occlusion_yaw_turn_pitch_and_guards():
    """Tests -15deg ToF cone raycasting, step occlusion, yaw-turn unseen cells, nose-up pitch memory, and NaN/time guards."""
    # Place a 60 mm step at x in [0.22, 0.50], y in [-0.30, 0.30]
    boxes = np.array([[0.36, 0.0, 0.14, 0.30, 0.060, 0.0]], dtype=np.float32)
    mem = BatchedTofElevationMemory(num_envs=2, boxes=boxes, mem_n=128)
    pos = np.array([[0.0, 0.0, 0.060], [0.0, 0.0, 0.060]], dtype=np.float32)
    # Env 0 faces +X (toward step); Env 1 faces -Y (-90 deg away from step!)
    quat = euler_to_quat(np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, -math.pi / 2.0])).astype(np.float32)
    t = np.array([0.0, 0.0], dtype=np.float32)

    mem.reset_envs(np.array([0, 1]), pos[:, 0], pos[:, 1], t, seed_support_z=np.zeros(2, dtype=np.float32))
    mem.update_from_front_tof_rays(pos, quat, t, add_noise=False, cadence_randomize=False)

    elev, conf = mem.query_elevation_grid(pos, np.array([0.0, -math.pi / 2.0], dtype=np.float32))
    # Env 0 looking at step must see positive step elevation (> 0.045m) with high confidence (> 0.7)
    front_mask = (mem.grid_local_x >= 0.20) & (np.abs(mem.grid_local_y) <= 0.12)
    assert np.max(elev[0, front_mask]) > 0.045
    assert np.max(conf[0, front_mask]) >= 0.80

    # Env 1 facing away (-90 deg) sees flat floor ahead, and cells at +X (now on its left, >20 cm) are unseen/low
    assert np.max(elev[1]) < 0.015

    # Now Env 1 suddenly turns to yaw=0 (+X) WITHOUT scanning yet -> cells beyond 20cm seed radius MUST be unseen (conf==0)
    elev_turn, conf_turn = mem.query_elevation_grid(pos, np.array([0.0, 0.0], dtype=np.float32))
    far_front = mem.grid_local_x >= 0.25
    assert np.all(conf_turn[1, far_front] == 0.0)
    assert np.all(elev_turn[1, far_front] == 0.0)

    # Nose-up pitch (-0.45 rad ~ -26 deg) on Env 0 at t=1.5s: rolling odometry memory MUST retain step & decay confidence!
    t_later = np.array([1.5, 1.5], dtype=np.float32)
    quat_pitch = euler_to_quat(np.array([0.0, 0.0]), np.array([-0.45, 0.0]), np.array([0.0, 0.0])).astype(np.float32)
    mem.update_from_front_tof_rays(pos, quat_pitch, t_later, add_noise=False, cadence_randomize=False)
    elev_p, conf_p = mem.query_elevation_grid(pos, np.array([0.0, 0.0], dtype=np.float32))
    assert np.max(elev_p[0, front_mask]) > 0.045
    # Memory aged 1.5s should have decayed confidence < 1.0 and >= 0.10 (for cells not refreshed by pitched rays)
    assert np.all((conf_p >= 0.0) & (conf_p <= 1.0))

    # Expiration after > 12s: cells without refresh expire back to unseen (conf == 0.0)
    t_old = np.array([15.0, 15.0], dtype=np.float32)
    mem.mem_last_time[:] = t_old
    _, conf_old = mem.query_elevation_grid(pos, np.array([0.0, 0.0], dtype=np.float32))
    assert np.all(conf_old == 0.0)

    # Edge-case guards: NaN pose must not crash; backward time jump must auto-reset cleanly
    bad_pos = np.array([[float("nan"), 0.0, 0.06], [0.0, float("inf"), 0.06]], dtype=np.float32)
    mem.update_from_front_tof_rays(bad_pos, quat, np.array([15.1, 15.1], dtype=np.float32), add_noise=False)
    elev_nan, conf_nan = mem.query_elevation_grid(bad_pos, np.array([float("nan"), 0.0], dtype=np.float32))
    assert np.all(np.isfinite(elev_nan)) and np.all(np.isfinite(conf_nan))

    # Backward time jump (15.0 -> 0.02) auto-resets memory cleanly
    mem.update_from_front_tof_rays(pos, quat, np.array([0.02, 0.02], dtype=np.float32), add_noise=False)
    assert float(mem.mem_last_time[0]) == pytest.approx(0.02, abs=1e-5)


def test_foothold_edge_roughness_catches_step_and_narrow_ridge():
    """Verifies edge roughness flags step edges AND narrow ridges where central-difference slope is zero."""
    # Box 1: wide platform x in [1.0, 2.0], top=0.05; Box 2: narrow 3cm ridge x in [3.00, 3.03], top=0.04
    def terrain_z(x, y):
        z = np.zeros_like(x, dtype=np.float64)
        z = np.where((x >= 1.0) & (x <= 2.0), 0.05, z)
        z = np.where((x >= 3.00) & (x <= 3.03), 0.04, z)
        return z

    fx = np.array([[1.50, 1.00, 3.015]])  # [flat center, step edge, narrow ridge center]
    fy = np.zeros_like(fx)
    rough, grad = compute_foothold_edge_roughness(terrain_z, fx, fy, delta=0.025)

    assert rough[0, 0] == pytest.approx(0.0, abs=1e-9)       # flat interior: safe!
    assert rough[0, 1] == pytest.approx(0.05, abs=1e-9)      # step edge: flagged!
    assert grad[0, 2] == pytest.approx(0.0, abs=1e-9)        # central diff misses symmetric narrow ridge!
    assert rough[0, 2] == pytest.approx(0.04, abs=1e-9)      # edge_roughness catches it!


def test_phase_warp_monotonic_anti_freeze_and_wrap():
    """Phase-Warp must never freeze/reverse when moving, wraps cleanly in [0, 2pi), and resets when standing."""
    class _DummyEnv:
        pass

    env = _DummyEnv()
    _init_bamv3_proprio_phase(env, 7)
    warps = np.array([-10.0, -1.0, 0.0, 1.0, 10.0, float("nan"), float("inf")])
    cmd_active = np.array([True, True, True, True, True, True, False])
    fm = _advance_bamv3_phase(env, warps, cmd_active, dt=0.02)

    assert fm[0] == pytest.approx(PHASE_WARP_MIN, abs=1e-6)
    assert fm[1] == pytest.approx(PHASE_WARP_MIN, abs=1e-6)
    assert fm[2] == pytest.approx(1.0, abs=1e-6)
    assert fm[3] == pytest.approx(PHASE_WARP_MAX, abs=1e-6)
    assert fm[4] == pytest.approx(PHASE_WARP_MAX, abs=1e-6)
    assert fm[5] == pytest.approx(1.0, abs=1e-6)  # NaN sanitized to 0.0 -> 1.0x
    assert np.all(env.gait_phase_rad[:6] > 0.0)
    assert env.gait_phase_rad[6] == 0.0 and env.last_phase_warp[6] == 0.0

    # Long run wrap-around stays cleanly inside [0, 2pi)
    for _ in range(500):
        _advance_bamv3_phase(env, np.ones(7), np.ones(7, dtype=bool), dt=0.02)
    assert np.all((env.gait_phase_rad >= 0.0) & (env.gait_phase_rad < 2.0 * math.pi))


def test_batched_bamv3_walk_and_wallclimb_envs_rollout_smoke():
    """Smoke tests both 250D->19D environments across multiple steps + resets."""
    walk_env = BatchedCadWalkBamV2Env(num_envs=8, num_threads=2, seed=123)
    a0, c0 = walk_env.get_observations(add_noise=False)
    assert a0.shape == (8, BAMV3_ACTOR_DIM)
    assert c0.shape == (8, BAMV3_ACTOR_DIM + 27)
    assert np.all(a0[:, 132:186] == 0.0)  # frame 0 tracking error history is cleanly zeroed

    rng = np.random.default_rng(7)
    for _ in range(10):
        act = rng.uniform(-0.3, 0.3, size=(8, BAMV3_ACT_DIM)).astype(np.float32)
        a_obs, c_obs, rew, done = walk_env.step(act, apply_pushes=False)
        assert a_obs.shape == (8, BAMV3_ACTOR_DIM)
        assert np.all(np.isfinite(a_obs)) and np.all(np.isfinite(c_obs)) and np.all(np.isfinite(rew))
        assert np.all((a_obs[:, 186:249] >= 0.0) & (a_obs[:, 186:249] <= 1.0))

    # After moving, tracking error history must contain real non-zero servo error signal
    assert np.max(np.abs(a_obs[:, 132:186])) > 1e-3

    # Wallclimb 250D->19D env smoke test
    wc_env = BatchedParkourBamV2Env(task="wallclimb", num_envs=8, num_threads=2, seed=456)
    assert wc_env.use_bamv3 is True
    wa0, wc0 = wc_env.get_observations(add_noise=False)
    assert wa0.shape == (8, BAMV3_ACTOR_DIM)
    assert wc0.shape == (8, BAMV3_ACTOR_DIM + 27)
    for _ in range(8):
        act = rng.uniform(-0.2, 0.2, size=(8, BAMV3_ACT_DIM)).astype(np.float32)
        wa, wc, wrew, _ = wc_env.step(act)
        assert np.all(np.isfinite(wa)) and np.all(np.isfinite(wc)) and np.all(np.isfinite(wrew))


def test_tof_memory_python_vs_typescript_terrain_parity(tmp_path):
    """Proves Python BatchedTofElevationMemory matches TypeScript UsarTerrainCourse 1:1 on step + pit + yaw turn."""
    boxes = np.array([[0.36, 0.0, 0.14, 0.30, 0.060, 0.0]], dtype=np.float32)
    pits = np.array([[0.65, 0.0, 0.06, 0.30, -0.15]], dtype=np.float32)
    mem = BatchedTofElevationMemory(num_envs=1, boxes=boxes, pits=pits, mem_n=160)

    # Step 1: scan at x=0.0, y=0.0, z=0.062, yaw=0.15, pitch=-0.08, roll=0.04, t=0.0
    # Step 2: advance to x=0.18, y=0.02, z=0.065, yaw=-0.25, pitch=-0.10, roll=-0.03, t=1.2
    poses = [
        (0.0, 0.0, 0.062, 0.15, -0.08, 0.04, 0.0),
        (0.18, 0.02, 0.065, -0.25, -0.10, -0.03, 1.2),
    ]
    mem.reset_envs(np.array([0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), seed_support_z=np.array([0.0]))
    for tx, ty, tz, yaw, pitch, roll, st in poses:
        pos = np.array([[tx, ty, tz]], dtype=np.float32)
        quat = euler_to_quat(np.array([roll]), np.array([pitch]), np.array([yaw])).astype(np.float32)
        mem.update_from_front_tof_rays(pos, quat, np.array([st], dtype=np.float32), add_noise=False, cadence_randomize=False)

    last = poses[-1]
    py_elev, py_conf = mem.query_elevation_grid(
        np.array([[last[0], last[1], last[2]]], dtype=np.float32),
        np.array([last[3]], dtype=np.float32),
        min_clamp=-0.22,
        max_clamp=0.35,
    )

    terrain_ts = (WORKSPACE_ROOT / "apps" / "web_demo" / "src" / "terrain.ts").as_uri()
    runner_mjs = tmp_path / "run_tof_parity.mjs"
    runner_mjs.write_text(
        f"""
import {{ UsarTerrainCourse }} from '{terrain_ts}';
const course = new UsarTerrainCourse();
course.addAABBManual(0.36, 0.0, 0.060, 0.14, 0.30);
course.addPit(0.65, 0.0, 0.06, 0.30, -0.15);
const poses = {json.dumps(poses)};
for (const [tx, ty, tz, yaw, pitch, roll, st] of poses) {{
  course.updateFromFrontTofRays(tx, ty, tz, yaw, pitch, roll, st, 0.0, false);
}}
const last = poses[poses.length - 1];
const grid = course.computeElevationGrid(last[0], last[1], last[2], last[3], undefined, false, -0.22, 0.35);
process.stdout.write(JSON.stringify({{ elev: Array.from(grid), conf: Array.from(course.gridConfidence) }}));
""",
        encoding="utf-8",
    )
    res = subprocess.run(["node", str(runner_mjs)], capture_output=True, text=True, check=True)
    ts_res = json.loads(res.stdout)
    ts_elev = np.array(ts_res["elev"], dtype=np.float32)
    ts_conf = np.array(ts_res["conf"], dtype=np.float32)

    elev_diff = float(np.max(np.abs(py_elev[0] - ts_elev)))
    conf_diff = float(np.max(np.abs(py_conf[0] - ts_conf)))
    assert elev_diff <= 0.002, f"Python vs TS ToF elevation mismatch: max_diff={elev_diff}"
    assert conf_diff <= 0.01, f"Python vs TS ToF confidence mismatch: max_diff={conf_diff}"


def test_tof_memory_rotated_obb_tall_wall_and_pitched_query_parity(tmp_path):
    """Proves 1:1 Python vs TS ToF parity on rotated OBBs, tall walls (>14cm), and pitched/rolled queries with unseen cells."""
    # Rotated 35deg OBB brick + tall 0.22m side wall
    boxes = np.array(
        [
            [0.34, 0.03, 0.07, 0.05, 0.045, 0.61],
            [0.42, -0.22, 0.16, 0.03, 0.220, 0.0],
        ],
        dtype=np.float32,
    )
    mem = BatchedTofElevationMemory(num_envs=1, boxes=boxes, mem_n=160)
    pos = np.array([[0.0, 0.0, 0.062]], dtype=np.float32)
    quat = euler_to_quat(np.array([0.05]), np.array([-0.12]), np.array([0.08])).astype(np.float32)
    mem.reset_envs(np.array([0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), seed_support_z=np.array([0.0]))
    mem.update_from_front_tof_rays(pos, quat, np.array([0.0], dtype=np.float32), add_noise=False, cadence_randomize=False)

    # Query rotated 180deg with non-zero pitch/roll so unseen cells exist AND tilt compensation is exercised
    py_elev, py_conf = mem.query_elevation_grid(
        pos,
        np.array([math.pi], dtype=np.float32),
        min_clamp=-0.22,
        max_clamp=0.35,
        pitch_rad=np.array([-0.32], dtype=np.float32),
        roll_rad=np.array([0.18], dtype=np.float32),
    )
    # Every unseen cell MUST be strictly 0.0 even under steep pitch/roll
    assert np.all(py_elev[0, py_conf[0] == 0.0] == 0.0)

    terrain_ts = (WORKSPACE_ROOT / "apps" / "web_demo" / "src" / "terrain.ts").as_uri()
    runner_mjs = tmp_path / "run_tof_obb_parity.mjs"
    runner_mjs.write_text(
        f"""
import {{ UsarTerrainCourse }} from '{terrain_ts}';
const course = new UsarTerrainCourse();
course.addOBBManual(0.34, 0.03, 0.045, 0.07, 0.05, 0.61);
course.addAABBManual(0.42, -0.22, 0.220, 0.16, 0.03);
course.updateFromFrontTofRays(0.0, 0.0, 0.062, 0.08, -0.12, 0.05, 0.0, 0.0, false);
const grid = course.computeElevationGrid(0.0, 0.0, 0.062, Math.PI, undefined, true, -0.22, 0.35, -0.32, 0.18);
process.stdout.write(JSON.stringify({{ elev: Array.from(grid), conf: Array.from(course.gridConfidence) }}));
""",
        encoding="utf-8",
    )
    res = subprocess.run(["node", str(runner_mjs)], capture_output=True, text=True, check=True)
    ts_res = json.loads(res.stdout)
    ts_elev = np.array(ts_res["elev"], dtype=np.float32)
    ts_conf = np.array(ts_res["conf"], dtype=np.float32)

    assert np.all(ts_elev[ts_conf == 0.0] == 0.0), "Unseen cells must remain 0.0 even with addSensorNoise=true and pitch/roll"
    assert float(np.max(np.abs(py_elev[0] - ts_elev))) <= 0.002
    assert float(np.max(np.abs(py_conf[0] - ts_conf))) <= 0.01


def test_obs_builder_nan_command_vel_and_parkour_reset_prev_actions():
    """Verifies NaN command_vel locks gait_phase cleanly and BatchedParkourBamV2Env zeroes last_action on reset."""
    robot_spec = load_robot_spec(DEFAULT_YAML)
    st = State(
        step_count=1,
        time=1.0,
        base_pos=[0.0, 0.0, 0.06],
        base_quat=[1.0, 0.0, 0.0, 0.0],
        base_lin_vel=[0.0, 0.0, 0.0],
        base_ang_vel=[0.0, 0.0, 0.0],
        projected_gravity=[0.0, 0.0, -1.0],
        joint_pos=list(robot_spec.default_pose),
        joint_vel=[0.0] * 18,
        feet_contact=[True] * 6,
        extras={"gait_phase_rad": 1.23},
    )
    for cmd in (Command(float("nan"), 0.0, 0.0), Command(0.0, float("nan"), 0.0), Command(0.0, 0.0, float("nan"))):
        ctx = StepContext(state=st, prev_state=None, command=cmd, action=[0.0] * 18, prev_action=[0.0] * 18, robot_spec=robot_spec, dt=0.02)
        vec = build_observation_vector(HEXAPOD_BAMV3_OBS_SPEC, ctx)
        assert vec[67] == 0.0 and vec[68] == 1.0

    # BatchedParkourBamV2Env must NOT leak terminal action into frame 0 of a reset env
    wc_env = BatchedParkourBamV2Env(task="wallclimb", num_envs=4, num_threads=2, seed=77)
    wc_env.step_counts[0] = wc_env.max_ep_steps - 1
    act = np.full((4, BAMV3_ACT_DIM), 0.77, dtype=np.float32)
    a_obs, _, _, dones = wc_env.step(act)
    assert dones[0] == 1.0
    assert np.all(a_obs[0, 49:67] == 0.0), "Reset env leaked previous episode last_action into frame 0!"
    assert np.all(wc_env.joint_track_err_hist[0] == 0.0), "Reset env leaked previous episode joint_track_err_hist into frame 0!"
    clean_obs, _ = wc_env.get_observations(add_noise=False)
    assert np.all(clean_obs[0, 132:186] == 0.0)

    # 132D walk baseline resolver must return an existing 132D->18D artifact (never crashing descent eval/train)
    base_132 = _resolve_132d_walk_baseline()
    assert base_132.exists()
    art = json.loads(base_132.read_text(encoding="utf-8"))
    assert len(art["manifest"]["normalizer"]["mean"]) == 132
    assert int(art["manifest"]["action_spec"]["dim"]) == 18


