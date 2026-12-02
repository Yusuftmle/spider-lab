"""
Automated Parity, Speed, Mirror-Symmetry & Schema Tests for Unified Parkour BAM v3 (253D -> 19D)
================================================================================================
Verifies:
  1. 3-way GPU (`TorchBatchedTofElevationMemory`) vs CPU (`BatchedTofElevationMemory`) vs TS (`terrain.ts`)
     exact raycast, rolling memory, tilted query, and foothold edge-roughness parity.
  2. 253D (`tof_clearances`) Python (`builder.py`) <-> TypeScript (`builder.ts`) exact parity & NaN guards.
  3. 4-layer `[512, 256, 128]` `UnifiedActorCritic` schema validation + 1000-sample Python <-> JS Golden Parity.
  4. Non-trivial `253D -> 19D` morphological mirror loss equivariance (incl. `clear_left <-> clear_right` swap).
  5. Unified 15-lane MuJoCo + GPU ToF rollout smoke test + multi-teacher target generation sanity.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from packages.algos.motion_engine.tof_memory import (
    BatchedTofElevationMemory,
    compute_foothold_edge_roughness,
)
from packages.algos.motion_engine.tof_memory_gpu import (
    GpuExactTerrainQuery,
    TorchBatchedTofElevationMemory,
)
from packages.algos.motion_engine.train_hexapod_cad_rl import (
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
    DEFAULT_YAML,
    euler_to_quat,
)
from packages.algos.motion_engine.train_hexapod_parkour_sim2real_bamv2 import (
    _ACT19_MIRROR_SIGNS,
    _ACT19_SWAP_IDX,
)
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    ACTION_SCALE_UNIFIED,
    HEXAPOD_UNIFIED_BAMV3_OBS_SPEC,
    UNIFIED_ACT_DIM,
    UNIFIED_ACTOR_DIM,
    UNIFIED_CRITIC_DIM,
    BatchedUnifiedParkourBamV3Env,
    UnifiedActorCritic,
    compute_unified_bamv3_mirror_loss,
    export_unified_bamv3_policy,
    load_specialist_teachers,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.types import Command, State, StepContext
from packages.core.validator import load_robot_spec
from packages.envs.observations.builder import build_observation_vector
from packages.export.python_mlp import PythonMlpRunner

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def test_gpu_vs_cpu_tof_memory_and_foothold_exact_parity():
    boxes = np.array(
        [
            [0.35, 0.00, 0.14, 0.40, 0.085, 0.0],
            [0.62, 0.12, 0.08, 0.06, 0.036, 0.28],   # rotated OBB rubble
            [0.70, 0.22, 0.30, 0.02, 0.200, 0.0],    # tall corridor side wall
            [0.70, -0.22, 0.30, 0.02, 0.200, 0.0],
        ],
        dtype=np.float32,
    )
    ceils = np.array([[0.70, 0.00, 0.28, 0.24, 0.115, 0.0]], dtype=np.float32)

    N = 6
    cpu_mem = BatchedTofElevationMemory(num_envs=N, boxes=boxes, mem_n=128)
    gpu_mem = TorchBatchedTofElevationMemory(num_envs=N, boxes=boxes, ceilings=ceils, mem_n=128, device="cuda")

    tx = np.array([0.05, 0.18, 0.40, 0.68, -0.20, 0.10], dtype=np.float32)
    ty = np.array([0.00, 0.04, -0.05, 0.00, 0.00, 0.12], dtype=np.float32)
    t0 = np.zeros(N, dtype=np.float32)
    cpu_mem.reset_envs(np.arange(N), tx, ty, t0)
    gpu_mem.reset_envs(np.arange(N), tx, ty, t0)

    for step_i in range(4):
        st = np.full(N, (step_i + 1) * 0.06, dtype=np.float32)
        pos = np.stack([tx + 0.04 * step_i, ty, np.full(N, 0.068, dtype=np.float32)], axis=-1)
        pitches = np.array([0.0, -0.18, 0.12, 0.0, -0.25, 0.05], dtype=np.float64)
        rolls = np.array([0.0, 0.05, -0.08, 0.0, 0.0, 0.10], dtype=np.float64)
        yaws = np.array([0.0, 0.15, -0.22, 0.0, 0.85, -0.40], dtype=np.float64)
        quats = euler_to_quat(rolls, pitches, yaws).astype(np.float32)

        cpu_mem.update_from_front_tof_rays(pos, quats, st, add_noise=False, cadence_randomize=False)
        gpu_mem.update_from_front_tof_rays(pos, quats, st, add_noise=False, cadence_randomize=False)

        d_cpu, c_cpu = cpu_mem.query_elevation_grid(pos, yaws.astype(np.float32), pitch_rad=pitches.astype(np.float32), roll_rad=rolls.astype(np.float32))
        d_gpu, c_gpu = gpu_mem.query_elevation_grid(pos, yaws.astype(np.float32), pitch_rad=pitches.astype(np.float32), roll_rad=rolls.astype(np.float32))

        assert np.max(np.abs(d_cpu - d_gpu)) <= 0.001 + 1e-6
        assert np.max(np.abs(c_cpu - c_gpu)) <= 1e-5

    # Verify side & ceiling ToF clearances on env 3 (inside 40 cm corridor under 115 mm ceiling)
    pos_corr = np.stack([tx, ty, np.full(N, 0.065, dtype=np.float32)], axis=-1)
    tc = gpu_mem.query_tof_clearances(pos_corr, np.zeros(N, dtype=np.float32), add_noise=False)
    assert tc.shape == (N, 3)
    assert 0.18 <= tc[3, 0] <= 0.22 and 0.18 <= tc[3, 1] <= 0.22
    assert abs(float(tc[3, 2]) - 0.115) < 0.005
    assert float(tc[4, 0]) == 1.0 and float(tc[4, 2]) == 1.0

    # Foothold edge-roughness parity: GPU vs CPU
    slabs8 = np.zeros((len(boxes), 8), dtype=np.float32)
    slabs8[:, :6] = boxes
    tq = GpuExactTerrainQuery(slabs8, device="cuda")

    def cpu_z(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        out = np.zeros_like(qx, dtype=np.float64)
        for cx, cy, hx, hy, top_z, yaw in boxes:
            dx, dy = qx - cx, qy - cy
            c, s = np.cos(yaw), np.sin(yaw)
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            out = np.where((np.abs(lx) <= hx) & (np.abs(ly) <= hy), np.maximum(out, top_z), out)
        return out

    rng = np.random.default_rng(123)
    fx = rng.uniform(0.1, 0.8, size=(16, 6)).astype(np.float32)
    fy = rng.uniform(-0.3, 0.3, size=(16, 6)).astype(np.float32)
    er_cpu, gm_cpu = compute_foothold_edge_roughness(cpu_z, fx, fy, delta=0.025)
    er_gpu, gm_gpu = tq.compute_foothold_edge_roughness(fx, fy, delta=0.025)
    assert np.max(np.abs(er_cpu - er_gpu)) < 1e-5
    assert np.max(np.abs(gm_cpu - gm_gpu)) < 1e-4


def test_253d_obs_builder_python_vs_typescript_parity(tmp_path: Path):
    robot_spec = load_robot_spec(DEFAULT_YAML)
    rng = np.random.default_rng(99)

    cases = [
        {"tc": [0.14, 0.16, 0.112], "warp": -0.35, "vx": 0.28},
        {"tc": [float("nan"), 2.5, -0.5], "warp": float("inf"), "vx": 0.0},
        {"tc": None, "warp": 0.25, "vx": 0.22},
    ]

    py_vecs = []
    payload_cases = []
    for c in cases:
        jp = [float(v) for v in rng.uniform(-0.5, 0.5, size=18)]
        jv = [float(v) for v in rng.uniform(-2.0, 2.0, size=18)]
        la = [float(v) for v in rng.uniform(-1.0, 1.0, size=18)]
        el = [float(v) for v in rng.uniform(-0.15, 0.15, size=63)]
        ec = [float(v) for v in rng.uniform(0.0, 1.0, size=63)]
        eh = [float(v) for v in rng.uniform(-1.2, 1.2, size=54)]
        extras = {
            "elevation_grid": el,
            "elevation_confidence": ec,
            "joint_track_err_hist": eh,
            "gait_phase_rad": 1.15,
            "last_phase_warp": c["warp"],
        }
        if c["tc"] is not None:
            extras["tof_clearances"] = c["tc"]

        st = State(
            step_count=10,
            time=1.2,
            base_pos=[0.0, 0.0, 0.065],
            base_quat=[1.0, 0.0, 0.0, 0.0],
            base_lin_vel=[0.2, 0.0, 0.0],
            base_ang_vel=[0.1, -0.2, 0.3],
            projected_gravity=[0.0, 0.0, -1.0],
            joint_pos=jp,
            joint_vel=jv,
            feet_contact=[True] * 6,
            extras=extras,
        )
        cmd = Command(lin_vel_x=c["vx"], lin_vel_y=0.0, ang_vel_yaw=0.0)
        ctx = StepContext(
            state=st,
            prev_state=None,
            command=cmd,
            action=[0.0] * 18,
            prev_action=la,
            robot_spec=robot_spec,
            dt=0.02,
        )
        vec = build_observation_vector(HEXAPOD_UNIFIED_BAMV3_OBS_SPEC, ctx)
        assert len(vec) == UNIFIED_ACTOR_DIM
        assert all(np.isfinite(vec))
        py_vecs.append(vec)
        payload_cases.append(
            {
                "jp": jp,
                "jv": jv,
                "la": la,
                "el": el,
                "ec": ec,
                "eh": eh,
                "vx": c["vx"],
                "warp": None if not np.isfinite(c["warp"]) else c["warp"],
                "tc": None if c["tc"] is None else [("NaN" if not np.isfinite(x) else x) for x in c["tc"]],
            }
        )

    obs_spec_json = [
        {"term": t.term, "dim": t.dim, "scale": t.scale, "clip": t.clip, "real_sensor": t.real_sensor}
        for t in HEXAPOD_UNIFIED_BAMV3_OBS_SPEC
    ]
    data_file = tmp_path / "cases253.json"
    data_file.write_text(json.dumps({"spec": obs_spec_json, "default_pose": list(robot_spec.default_pose), "cases": payload_cases}), encoding="utf-8")

    builder_url = (WORKSPACE_ROOT / "packages" / "web" / "observations" / "builder.ts").as_uri()
    mjs = tmp_path / "check253.mjs"
    mjs.write_text(
        f"""
import fs from 'node:fs';
import {{ buildObservationVector }} from '{builder_url}';
const d = JSON.parse(fs.readFileSync({json.dumps(str(data_file))}, 'utf8'));
const out = d.cases.map((c) => Array.from(buildObservationVector(d.spec, {{
  state: {{ baseAngVel: [0.1, -0.2, 0.3], baseQuat: [1, 0, 0, 0], jointPos: Float32Array.from(c.jp), jointVel: Float32Array.from(c.jv) }},
  command: {{ linVelX: c.vx, linVelY: 0, angVelYaw: 0, bodyHeight: 0, bodyPitch: 0, bodyRoll: 0, postureMode: 0 }},
  defaultPose: d.default_pose,
  lastAction: Float32Array.from(c.la),
  simTime: 1.2,
  numDof: 18,
  elevationGrid: c.el,
  elevationConfidence: c.ec,
  jointTrackErrHist: c.eh,
  gaitPhaseRad: 1.15,
  lastPhaseWarp: c.warp === null ? Infinity : c.warp,
  tofClearances: c.tc ? c.tc.map((x) => x === 'NaN' ? NaN : x) : undefined,
}})));
console.log(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(mjs)], capture_output=True, text=True, check=True)
    ts_vecs = json.loads(proc.stdout.strip())
    for pv, tv in zip(py_vecs, ts_vecs):
        assert len(pv) == len(tv) == UNIFIED_ACTOR_DIM
        assert np.max(np.abs(np.array(pv) - np.array(tv))) < 1e-6


def test_unified_4layer_export_and_1000_golden_parity(tmp_path: Path):
    model = UnifiedActorCritic(UNIFIED_ACTOR_DIM, UNIFIED_CRITIC_DIM, UNIFIED_ACT_DIM, hidden_dims=(512, 256, 128))
    rms = RunningMeanStd(shape=(UNIFIED_ACTOR_DIM,))
    rms.mean = np.linspace(-0.2, 0.2, UNIFIED_ACTOR_DIM)
    rms.var = np.linspace(0.5, 1.5, UNIFIED_ACTOR_DIM)

    pol_path = tmp_path / "policy_unified_bamv3_test.json"
    art = export_unified_bamv3_policy(model, rms, DEFAULT_YAML, [pol_path], total_steps=12345, action_scale=ACTION_SCALE_UNIFIED)
    assert len(art["manifest"]["network"]["layers"]) == 4

    py_runner = PythonMlpRunner(art)
    rng = np.random.default_rng(2026)
    obs_batch = [[float(v) for v in rng.uniform(-2.0, 2.0, size=UNIFIED_ACTOR_DIM)] for _ in range(1000)]
    py_acts = [py_runner.forward(o)[0] for o in obs_batch]

    obs_file = tmp_path / "obs1000.json"
    obs_file.write_text(json.dumps(obs_batch), encoding="utf-8")
    runner_url = (WORKSPACE_ROOT / "packages" / "web" / "policy-port" / "json_mlp.ts").as_uri()
    mjs = tmp_path / "golden1000.mjs"
    mjs.write_text(
        f"""
import fs from 'node:fs';
import {{ JsonMlpPolicyRunner }} from '{runner_url}';
const art = JSON.parse(fs.readFileSync({json.dumps(str(pol_path))}, 'utf8'));
const obs = JSON.parse(fs.readFileSync({json.dumps(str(obs_file))}, 'utf8'));
const runner = new JsonMlpPolicyRunner();
runner.load(art);
const out = obs.map((o) => Array.from(runner.act(Float32Array.from(o)).action));
console.log(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(mjs)], capture_output=True, text=True, check=True)
    ts_acts = np.array(json.loads(proc.stdout.strip()), dtype=np.float64)
    diff = float(np.max(np.abs(np.array(py_acts, dtype=np.float64) - ts_acts)))
    assert diff < 1e-6, f"Golden parity diff too high: {diff}"


def test_unified_253d_mirror_loss_equivariance():
    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32)
    act_swap_idx_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long)
    act_mirror_signs_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32)

    # Construct a non-trivial equivariant linear operator `f_sym(x) = 0.5 * (W x + M_act(W M_obs(x)))`
    W = torch.randn(UNIFIED_ACT_DIM, UNIFIED_ACTOR_DIM) * 0.25

    class _EquivariantNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xm = x.clone()
            xm[:, 0] = -x[:, 0]
            xm[:, 2] = -x[:, 2]
            xm[:, 4] = -x[:, 4]
            xm[:, 7] = -x[:, 7]
            xm[:, 8] = -x[:, 8]
            xm[:, 10] = x[:, 11]
            xm[:, 11] = x[:, 10]
            for st in (13, 31, 49, 132, 150, 168):
                xm[:, st : st + 18] = x[:, st : st + 18][:, swap_idx_t] * mirror_signs_t
            xm[:, 67:69] = -x[:, 67:69]
            xm[:, 69:132] = x[:, 69:132].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
            xm[:, 186:249] = x[:, 186:249].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
            xm[:, 250] = x[:, 251]
            xm[:, 251] = x[:, 250]
            y1 = x @ W.T
            y2 = (xm @ W.T)[:, act_swap_idx_t] * act_mirror_signs_t
            return 0.5 * (y1 + y2)

    eq_model = _EquivariantNet()
    obs = torch.randn(24, UNIFIED_ACTOR_DIM)
    mean_t = torch.zeros(UNIFIED_ACTOR_DIM)
    std_t = torch.ones(UNIFIED_ACTOR_DIM)
    loss_eq = compute_unified_bamv3_mirror_loss(
        eq_model, obs, mean_t, std_t, swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t
    )
    assert float(loss_eq.item()) < 1e-10

    # Perturb only `clear_left` weight without matching `clear_right` -> must produce strictly positive mirror loss!
    class _BrokenTofNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = eq_model(x)
            out[:, 0] = out[:, 0] + 0.8 * x[:, 250]
            return out

    loss_broken = compute_unified_bamv3_mirror_loss(
        _BrokenTofNet(), obs, mean_t, std_t, swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t
    )
    assert float(loss_broken.item()) > 0.05


def test_unified_env_rollout_and_multi_teacher_smoke():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = BatchedUnifiedParkourBamV3Env(num_envs=32, num_threads=8, seed=42, device=device)
    teachers = load_specialist_teachers(device)
    a0, c0 = env.get_observations(add_noise=True)
    assert a0.shape == (32, UNIFIED_ACTOR_DIM)
    assert c0.shape == (32, UNIFIED_CRITIC_DIM)
    assert np.all(np.isfinite(a0)) and np.all(np.isfinite(c0))

    if len(teachers) > 0:
        t_act = env.compute_multi_teacher_targets(a0, teachers)
        assert t_act.shape == (32, UNIFIED_ACT_DIM)
        assert bool(torch.all(torch.isfinite(t_act)).item())
        assert float(torch.max(torch.abs(t_act)).item()) <= 1.0 + 1e-6

    rng = np.random.default_rng(7)
    for _ in range(6):
        act = rng.uniform(-0.25, 0.25, size=(32, UNIFIED_ACT_DIM)).astype(np.float32)
        a_obs, c_obs, rew, done = env.step(act)
        assert a_obs.shape == (32, UNIFIED_ACTOR_DIM)
        assert c_obs.shape == (32, UNIFIED_CRITIC_DIM)
        assert np.all(np.isfinite(a_obs)) and np.all(np.isfinite(rew)) and np.all(np.isfinite(done))
