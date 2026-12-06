"""
Hexapod A/B Benchmark, Domain Randomization Stress Test & Telemetry Logger
=========================================================================
Compares controllers side-by-side on identical seeds & zones in
`BatchedUnifiedParkourBamV3Env`:
  - A: Hand-crafted IK Tripod Gait baseline
  - B: RL / Distilled Policy (GRU Student JSON or MLP JSON)

Outputs:
  - Console scorecard table
  - JSON report (`artifacts/benchmarks/ab_report.json`)
  - Markdown report (`artifacts/benchmarks/ab_report.md`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.expert import SpiderMotionExpert
from packages.core.types import Command, State
from packages.algos.motion_engine.distill_hexapod_gru_student import (
    GRU_HIDDEN_SIZE,
    STUDENT_OBS_DIM,
    StudentGruPolicy,
    build_student_obs,
)
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    ACTION_SCALE_UNIFIED,
    BatchedUnifiedParkourBamV3Env,
    FrozenJsonTeacher,
    UNIFIED_ACT_DIM,
    ZONE_DESCENT,
    ZONE_FLAT_TURN,
    ZONE_PROWL_THREAT,
    ZONE_RUBBLE,
    ZONE_SQUEEZE,
    ZONE_STAIRS_GAP,
    ZONE_TUNNEL_40,
    ZONE_WALLCLIMB,
)

ZONE_MAP: Dict[str, int] = {
    "flat": ZONE_FLAT_TURN,
    "prowl": ZONE_PROWL_THREAT,
    "rubble": ZONE_RUBBLE,
    "tunnel": ZONE_TUNNEL_40,
    "stairs": ZONE_STAIRS_GAP,
    "squeeze": ZONE_SQUEEZE,
    "wallclimb": ZONE_WALLCLIMB,
    "descent": ZONE_DESCENT,
}

COMMAND_SETS: Dict[str, Tuple[float, float, float]] = {
    "forward": (0.35, 0.0, 0.0),
    "lateral": (0.0, 0.25, 0.0),
    "turn": (0.0, 0.0, 0.8),
}


@dataclass
class StressProfile:
    name: str
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    vin_nom: float = 12.0
    delay_steps: int = 1
    friction_scale: float = 1.0


DEFAULT_STRESS_PROFILES: List[StressProfile] = [
    StressProfile(name="nominal"),
    StressProfile(name="low_friction_0.5x", friction_scale=0.5),
    StressProfile(name="weak_battery_9.5V", kp_scale=0.75, vin_nom=9.5),
    StressProfile(name="high_latency_40ms", delay_steps=2),
]


def get_state_indices(model: mujoco.MjModel) -> Dict[str, int]:
    """Compute exact mjSTATE_FULLPHYSICS offsets from MuJoCo model."""
    # mjSTATE_FULLPHYSICS layout: [time (1), qpos (nq), qvel (nv), act (na), ...]
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    if torso_id < 0:
        raise RuntimeError("Could not find 'torso' body in MuJoCo model")
    jnt_id = int(model.body_jntadr[torso_id])
    qpos_start = 1
    qvel_start = 1 + int(model.nq)
    torso_qpos = qpos_start + int(model.jnt_qposadr[jnt_id])
    torso_qvel = qvel_start + int(model.jnt_dofadr[jnt_id])
    return {
        "torso_pos": torso_qpos,          # 3: x, y, z
        "torso_quat": torso_qpos + 3,     # 4: qw, qx, qy, qz
        "joint_pos": torso_qpos + 7,      # 18
        "torso_lin_vel": torso_qvel,      # 3: vx, vy, vz
        "torso_ang_vel": torso_qvel + 3,  # 3: wx, wy, wz
        "joint_vel": torso_qvel + 6,      # 18
    }


class ZeroActionBaseline:
    """Sanity-check baseline: outputs all zeros."""

    def act(self, env: BatchedUnifiedParkourBamV3Env) -> np.ndarray:
        return np.zeros((env.num_envs, UNIFIED_ACT_DIM), dtype=np.float32)


class RandomActionBaseline:
    """Sanity-check baseline: outputs uniform random actions in [-1, 1]."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: BatchedUnifiedParkourBamV3Env) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(env.num_envs, UNIFIED_ACT_DIM)).astype(np.float32)


class TripodIkBaseline:
    """Repo's analytical 18-DOF SpiderMotionExpert tripod gait baseline."""

    def __init__(self, robot_spec: Any) -> None:
        self.expert = SpiderMotionExpert(robot_spec)

    def act(self, env: BatchedUnifiedParkourBamV3Env) -> np.ndarray:
        N = env.num_envs
        idx = get_state_indices(env.model)
        act = np.zeros((N, UNIFIED_ACT_DIM), dtype=np.float32)
        for i in range(N):
            st = State(
                step_count=int(env.step_counts[i]),
                time=float(env.sim_time[i]),
                base_pos=env.states[i, idx["torso_pos"] : idx["torso_pos"] + 3],
                base_quat=env.states[i, idx["torso_quat"] : idx["torso_quat"] + 4],
                base_lin_vel=env.states[i, idx["torso_lin_vel"] : idx["torso_lin_vel"] + 3],
                base_ang_vel=env.states[i, idx["torso_ang_vel"] : idx["torso_ang_vel"] + 3],
                projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
                joint_pos=env.states[i, idx["joint_pos"] : idx["joint_pos"] + 18],
                joint_vel=env.states[i, idx["joint_vel"] : idx["joint_vel"] + 18],
                feet_contact=env.prev_contacts[i],
            )
            cmd = Command(
                lin_vel_x=float(env.commands[i, 0]),
                lin_vel_y=float(env.commands[i, 1]),
                ang_vel_yaw=float(env.commands[i, 2]),
            )
            raw = self.expert.get_action_for_mode("walk", st, cmd, float(env.sim_time[i]))
            act[i, :18] = raw[:18]
        return act


class GruJsonRunner:
    """Loads a GRU student JSON artifact and runs stateful batched inference."""

    def __init__(self, json_path: Path, device: torch.device) -> None:
        self.device = device
        data = json.loads(json_path.read_text(encoding="utf-8"))
        w = data["weights"]
        norm = data["manifest"]["normalizer"]

        self.obs_mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
        self.obs_std = torch.sqrt(torch.tensor(norm["var"], dtype=torch.float32, device=device) + float(norm.get("eps", 1e-8)))

        enc_dim = len(w["layer_0_b"])
        hidden_size = len(w["layer_1_b_ih"]) // 3
        head_dim = len(w["layer_2_b"])
        act_dim = len(w["layer_3_b"])
        in_dim = len(w["layer_0_w"][0])

        self.model = StudentGruPolicy(
            obs_dim=in_dim,
            enc_dim=enc_dim,
            hidden_size=hidden_size,
            head_dim=head_dim,
            act_dim=act_dim,
        ).to(device)

        with torch.no_grad():
            self.model.fc_in.weight.copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device))
            self.model.fc_in.bias.copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device))
            self.model.gru.weight_ih_l0.copy_(torch.tensor(w["layer_1_w_ih"], dtype=torch.float32, device=device))
            self.model.gru.weight_hh_l0.copy_(torch.tensor(w["layer_1_w_hh"], dtype=torch.float32, device=device))
            self.model.gru.bias_ih_l0.copy_(torch.tensor(w["layer_1_b_ih"], dtype=torch.float32, device=device))
            self.model.gru.bias_hh_l0.copy_(torch.tensor(w["layer_1_b_hh"], dtype=torch.float32, device=device))
            self.model.fc_mid.weight.copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device))
            self.model.fc_mid.bias.copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device))
            self.model.fc_out.weight.copy_(torch.tensor(w["layer_3_w"], dtype=torch.float32, device=device))
            self.model.fc_out.bias.copy_(torch.tensor(w["layer_3_b"], dtype=torch.float32, device=device))
        self.model.eval()
        self.hidden: Optional[torch.Tensor] = None

    def reset(self, num_envs: int) -> None:
        self.hidden = torch.zeros(1, num_envs, self.model.hidden_size, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(
        self,
        env: BatchedUnifiedParkourBamV3Env,
        unified_obs_np: np.ndarray,
        dones: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.hidden is None or self.hidden.shape[1] != env.num_envs:
            self.reset(env.num_envs)
        if dones is not None and np.any(dones):
            done_mask = torch.tensor(dones, dtype=torch.bool, device=self.device)
            self.hidden[:, done_mask, :] = 0.0

        obs_t = build_student_obs(env, unified_obs_np)
        if not isinstance(obs_t, torch.Tensor):
            obs_t = torch.tensor(obs_t, dtype=torch.float32, device=self.device)
        obs_norm = torch.clamp((obs_t - self.obs_mean) / self.obs_std, -10.0, 10.0)
        act_t, self.hidden = self.model.forward_step(obs_norm, self.hidden)
        return torch.clamp(act_t, -1.0, 1.0).cpu().numpy()


def apply_stress_profile(env: BatchedUnifiedParkourBamV3Env, profile: StressProfile) -> None:
    env.kp_scale[:] = profile.kp_scale
    env.kd_scale[:] = profile.kd_scale
    env.vin_nom[:] = profile.vin_nom
    env.action_delay_steps[:] = profile.delay_steps
    env.model.geom_friction[:, 0] = 1.0 * profile.friction_scale


def quat_world_to_body(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors (N, 3) into body frame using MuJoCo quats (N, 4) [w, x, y, z]."""
    w = quat[:, 0:1]
    q_vec = -quat[:, 1:4]  # conjugate for world -> body
    t = 2.0 * np.cross(q_vec, vec)
    return vec + w * t + np.cross(q_vec, t)


def quat_to_roll_pitch_deg(quat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert MuJoCo quats (N, 4) [w, x, y, z] to roll and pitch in degrees."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.degrees(np.arcsin(sinp))
    return roll, pitch


def evaluate_controller(
    name: str,
    controller_kind: str,
    policy_path: Optional[Path],
    profile: StressProfile,
    num_envs: int = 16,
    steps: int = 200,
    seed: int = 2026,
    device: str = "cpu",
    zone_id: int = ZONE_FLAT_TURN,
    cmd_name: str = "env",
    fixed_cmd: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    env = BatchedUnifiedParkourBamV3Env(num_envs=num_envs, num_threads=min(8, num_envs), seed=seed, device=device)
    cmd_7 = [fixed_cmd[0], fixed_cmd[1], fixed_cmd[2], 0.0, 0.0, 0.0, 0.0] if fixed_cmd is not None else None
    env.reset_envs(
        np.arange(num_envs, dtype=np.int32),
        fixed_zone=zone_id,
        fixed_lane=0,
        fixed_cmd=cmd_7,
    )
    apply_stress_profile(env, profile)
    obs, _, _, _ = env.step(np.zeros((num_envs, UNIFIED_ACT_DIM), dtype=np.float32), apply_pushes=False)
    if fixed_cmd is not None:
        env.commands[:, 0] = fixed_cmd[0]
        env.commands[:, 1] = fixed_cmd[1]
        env.commands[:, 2] = fixed_cmd[2]

    if controller_kind == "ik_tripod":
        runner = TripodIkBaseline(env.robot_spec)
    elif controller_kind == "zero":
        runner = ZeroActionBaseline()
    elif controller_kind == "random":
        runner = RandomActionBaseline(seed=seed)
    elif controller_kind == "gru":
        assert policy_path is not None
        runner = GruJsonRunner(policy_path, env.device)
        runner.reset(num_envs)
    elif controller_kind == "mlp":
        assert policy_path is not None
        runner = FrozenJsonTeacher(policy_path, env.device)
    else:
        raise ValueError(f"Unknown controller_kind: {controller_kind}")

    idx = get_state_indices(env.model)
    start_xy = env.states[:, idx["torso_pos"] : idx["torso_pos"] + 2].copy()
    vel_sq_err_sum = 0.0
    vel_samples = 0
    falls = np.zeros(num_envs, dtype=bool)
    survival_steps = np.full(num_envs, steps, dtype=np.int32)
    dones = np.zeros(num_envs, dtype=bool)
    progress_accum = np.zeros(num_envs, dtype=np.float64)
    min_z_per_env = np.full(num_envs, np.inf, dtype=np.float64)
    standing_steps = np.zeros(num_envs, dtype=np.int32)
    dt = 0.02  # 50 Hz control

    t0 = time.perf_counter()
    for step_idx in range(steps):
        if fixed_cmd is not None:
            env.commands[:, 0] = fixed_cmd[0]
            env.commands[:, 1] = fixed_cmd[1]
            env.commands[:, 2] = fixed_cmd[2]

        if controller_kind in ("ik_tripod", "zero", "random"):
            actions = runner.act(env)
        elif controller_kind == "gru":
            actions = runner.act(env, obs, dones=dones)
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=env.device)
                if obs_t.shape[1] != runner.in_dim:
                    obs_t = obs_t[:, : runner.in_dim]
                act_t = runner.act_in_unified_scale(obs_t)
                if act_t.shape[1] < UNIFIED_ACT_DIM:
                    pad = torch.zeros((act_t.shape[0], UNIFIED_ACT_DIM - act_t.shape[1]), device=act_t.device)
                    act_t = torch.cat([act_t, pad], dim=1)
                actions = torch.clamp(act_t, -1.0, 1.0).cpu().numpy()

        obs, _, _, step_dones = env.step(actions, apply_pushes=True)
        step_dones = np.asarray(step_dones, dtype=np.float32) > 0.5
        dones = step_dones

        # Body-frame velocity tracking & standing/height metrics
        pos = env.states[:, idx["torso_pos"] : idx["torso_pos"] + 3]
        quat = env.states[:, idx["torso_quat"] : idx["torso_quat"] + 4]
        lin_vel_w = env.states[:, idx["torso_lin_vel"] : idx["torso_lin_vel"] + 3]
        lin_vel_b = quat_world_to_body(quat, lin_vel_w)
        vx_b = lin_vel_b[:, 0]
        vy_b = lin_vel_b[:, 1]
        vyaw_b = env.states[:, idx["torso_ang_vel"] + 2]

        vx_cmd = env.commands[:, 0]
        vy_cmd = env.commands[:, 1]
        vyaw_cmd = env.commands[:, 2]

        active = ~falls
        if np.any(active):
            vel_sq_err_sum += float(
                np.sum(
                    (vx_b[active] - vx_cmd[active]) ** 2
                    + (vy_b[active] - vy_cmd[active]) ** 2
                    + (vyaw_b[active] - vyaw_cmd[active]) ** 2
                )
            )
            vel_samples += int(np.sum(active))
            progress_accum[active] += lin_vel_w[active, 0] * dt

        z = pos[:, 2]
        min_z_per_env = np.minimum(min_z_per_env, z)
        roll_deg, pitch_deg = quat_to_roll_pitch_deg(quat)
        num_contacts = np.sum(env.prev_contacts, axis=1)
        is_standing = (z > 0.045) & (np.abs(roll_deg) < 15.0) & (np.abs(pitch_deg) < 15.0) & (num_contacts >= 3)
        standing_steps += is_standing.astype(np.int32)

        newly_fallen = step_dones & (~falls)
        if np.any(newly_fallen):
            falls[newly_fallen] = True
            survival_steps[newly_fallen] = step_idx + 1

    elapsed_s = time.perf_counter() - t0
    end_xy = env.states[:, idx["torso_pos"] : idx["torso_pos"] + 2]
    dx_arr = end_xy[:, 0] - start_xy[:, 0]
    dy_arr = end_xy[:, 1] - start_xy[:, 1]
    dist_arr = np.hypot(dx_arr, dy_arr)

    progress_m = float(np.mean(progress_accum))
    vel_rmse = math.sqrt(vel_sq_err_sum / max(1, vel_samples))
    fall_rate = float(np.mean(falls)) * 100.0
    mean_survival = float(np.mean(survival_steps))
    mean_dx = float(np.mean(dx_arr))
    mean_dist = float(np.mean(dist_arr))
    mean_min_z = float(np.mean(min_z_per_env))
    standing_pct = float(np.mean(standing_steps / float(max(1, steps)))) * 100.0

    return {
        "controller": name,
        "profile": profile.name,
        "zone_id": zone_id,
        "cmd": cmd_name,
        "num_envs": num_envs,
        "steps": steps,
        "seed": seed,
        "vel_rmse_mps": round(vel_rmse, 4),
        "fall_rate_pct": round(fall_rate, 2),
        "mean_survival_steps": round(mean_survival, 1),
        "mean_progress_m": round(progress_m, 3),
        "dx_m": round(mean_dx, 3),
        "dist_m": round(mean_dist, 3),
        "min_z_m": round(mean_min_z, 4),
        "standing_pct": round(standing_pct, 2),
        "wall_time_s": round(elapsed_s, 2),
    }


def aggregate_seed_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group per-seed rows by (controller, profile, zone_id, cmd) and compute mean ± std across seeds."""
    groups: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (r["controller"], r["profile"], int(r["zone_id"]), r["cmd"])
        groups.setdefault(key, []).append(r)

    metrics = [
        "vel_rmse_mps",
        "fall_rate_pct",
        "mean_survival_steps",
        "dx_m",
        "dist_m",
        "min_z_m",
        "standing_pct",
    ]
    agg_rows: List[Dict[str, Any]] = []
    for (ctrl, prof, zone_id, cmd), grp in groups.items():
        entry: Dict[str, Any] = {
            "controller": ctrl,
            "profile": prof,
            "zone_id": zone_id,
            "cmd": cmd,
            "num_seeds": len(grp),
            "steps": grp[0]["steps"],
        }
        for m in metrics:
            vals = np.array([g[m] for g in grp], dtype=np.float64)
            entry[f"{m}_mean"] = float(np.mean(vals))
            entry[f"{m}_std"] = float(np.std(vals, ddof=0))
        agg_rows.append(entry)
    return agg_rows


def format_markdown_table(agg_rows: List[Dict[str, Any]]) -> str:
    header = (
        "| Controller | Profile | Zone | Cmd | Vel RMSE | Fall (%) | "
        "Standing (%) | dx (m) | dist (m) | min_z (m) |\n"
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for r in agg_rows:
        lines.append(
            f"| {r['controller']} | {r['profile']} | {r['zone_id']} | {r['cmd']} | "
            f"{r['vel_rmse_mps_mean']:.3f}±{r['vel_rmse_mps_std']:.3f} | "
            f"{r['fall_rate_pct_mean']:.1f}±{r['fall_rate_pct_std']:.1f} | "
            f"{r['standing_pct_mean']:.1f}±{r['standing_pct_std']:.1f} | "
            f"{r['dx_m_mean']:.3f}±{r['dx_m_std']:.3f} | "
            f"{r['dist_m_mean']:.3f}±{r['dist_m_std']:.3f} | "
            f"{r['min_z_m_mean']:.4f}±{r['min_z_m_std']:.4f} |\n"
        )
    return "".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hexapod A/B Benchmark & Domain Randomization Suite")
    p.add_argument(
        "--policy",
        type=Path,
        default=WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact" / "policies" / "policy_oracle_gru_test.json",
        help="Path to candidate policy JSON",
    )
    p.add_argument("--kind", choices=["gru", "mlp"], default="gru", help="Candidate policy architecture")
    p.add_argument("--num-envs", type=int, default=16, help="Number of parallel envs per run")
    p.add_argument("--steps", type=int, default=200, help="Steps per episode")
    p.add_argument("--seed", type=int, default=2026, help="Single random seed (used if --seeds is omitted)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Multiple random seeds for mean ± std")
    p.add_argument("--zone", choices=list(ZONE_MAP.keys()) + ["all"], default="flat", help="Terrain zone")
    p.add_argument(
        "--commands",
        choices=["all", "forward", "lateral", "turn", "env"],
        default="all",
        help="Command set(s) to evaluate",
    )
    p.add_argument("--stress", action="store_true", help="Run all domain randomization stress profiles")
    p.add_argument("--skip-ik", action="store_true", help="Skip IK_Tripod_Baseline")
    p.add_argument("--out-dir", type=Path, default=WORKSPACE_ROOT / "artifacts" / "benchmarks")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    profiles = DEFAULT_STRESS_PROFILES if args.stress else [DEFAULT_STRESS_PROFILES[0]]
    seeds = args.seeds if args.seeds is not None else [args.seed]
    zone_ids = [ZONE_FLAT_TURN, ZONE_RUBBLE] if args.zone == "all" else [ZONE_MAP[args.zone]]
    if args.commands == "all":
        cmd_items: List[Tuple[str, Optional[Tuple[float, float, float]]]] = list(COMMAND_SETS.items())
    elif args.commands == "env":
        cmd_items = [("env", None)]
    else:
        cmd_items = [(args.commands, COMMAND_SETS[args.commands])]

    rows: List[Dict[str, Any]] = []
    for zone_id in zone_ids:
        for cmd_name, fixed_cmd in cmd_items:
            for prof in profiles:
                for seed in seeds:
                    for s_name, s_kind in [("Zero_Action_Sanity", "zero"), ("Random_Action_Sanity", "random")]:
                        rows.append(
                            evaluate_controller(
                                name=s_name,
                                controller_kind=s_kind,
                                policy_path=None,
                                profile=prof,
                                num_envs=args.num_envs,
                                steps=args.steps,
                                seed=seed,
                                zone_id=zone_id,
                                cmd_name=cmd_name,
                                fixed_cmd=fixed_cmd,
                            )
                        )
                    if not args.skip_ik:
                        rows.append(
                            evaluate_controller(
                                name="IK_Tripod_Baseline",
                                controller_kind="ik_tripod",
                                policy_path=None,
                                profile=prof,
                                num_envs=args.num_envs,
                                steps=args.steps,
                                seed=seed,
                                zone_id=zone_id,
                                cmd_name=cmd_name,
                                fixed_cmd=fixed_cmd,
                            )
                        )
                    if args.policy.exists():
                        rows.append(
                            evaluate_controller(
                                name=args.policy.stem,
                                controller_kind=args.kind,
                                policy_path=args.policy,
                                profile=prof,
                                num_envs=args.num_envs,
                                steps=args.steps,
                                seed=seed,
                                zone_id=zone_id,
                                cmd_name=cmd_name,
                                fixed_cmd=fixed_cmd,
                            )
                        )

    agg = aggregate_seed_rows(rows)
    md = format_markdown_table(agg)
    print("\n" + md)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ab_report_raw.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out_dir / "ab_report.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (args.out_dir / "ab_report.md").write_text(md, encoding="utf-8")
    print(f"Saved reports to {args.out_dir}")


if __name__ == "__main__":
    main()
