"""
10 Hz Upper-Brain A/B Benchmark & Stress Suite (Real MuJoCo + Frozen 50 Hz Walk)
=================================================================================
Compares upper-brain controllers side-by-side on identical seeds & parkour zones
inside `CoupledUpperNavMujocoEnv` (ZERO if/else override shield):
  - Zero_Cmd_Sanity
  - Random_Cmd_Sanity
  - Old `policy_nav.json` (96D MLP, shield OFF)
  - New `policy_nav_gru.json` (90D GRU, shield OFF)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_upper_nav_mujoco_gru import (
    CoupledUpperNavMujocoEnv,
    NAV_GRU_OUT_ARTIFACT,
    UPPER_ACT_DIM,
    UPPER_GRU_OBS_DIM,
    UpperNavGruActorCritic,
    _quat_to_euler_and_proj_g,
)
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import ARTIFACTS_DIR

OLD_NAV_PATH = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad" / "policy_nav.json"
DEFAULT_SEEDS = [2026, 2027, 2028, 2029, 2030]


@dataclass
class UpperStressProfile:
    name: str
    friction_scale: float = 1.0
    kp_scale: float = 1.0
    vin_nom: float = 12.0
    tof_dropout_prob: float = 0.05


STRESS_PROFILES: List[UpperStressProfile] = [
    UpperStressProfile(name="nominal"),
    UpperStressProfile(name="low_friction_0.5x", friction_scale=0.5),
    UpperStressProfile(name="weak_battery_9.5V", kp_scale=0.75, vin_nom=9.5),
    UpperStressProfile(name="tof_dropout_20pct", tof_dropout_prob=0.20),
]


class OldNav96MlpRunner:
    """Runs legacy 96D `policy_nav.json` without the 200-line if/else shield."""

    def __init__(self, json_path: Path, device: torch.device) -> None:
        self.device = device
        art = json.loads(json_path.read_text(encoding="utf-8"))
        norm = art["manifest"]["normalizer"]
        w = art["weights"]
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
        self.inv_std = 1.0 / torch.sqrt(
            torch.tensor(norm["var"], dtype=torch.float32, device=device) + float(norm.get("eps", 1e-8))
        )
        self.layers = []
        li = 0
        while f"layer_{li}_w" in w:
            self.layers.append(
                (
                    torch.tensor(w[f"layer_{li}_w"], dtype=torch.float32, device=device),
                    torch.tensor(w[f"layer_{li}_b"], dtype=torch.float32, device=device),
                )
            )
            li += 1
        self.hist_vx: Optional[np.ndarray] = None
        self.hist_wz: Optional[np.ndarray] = None
        self.hist_fz: Optional[np.ndarray] = None

    def reset(self, num_envs: int) -> None:
        self.hist_vx = np.zeros((num_envs, 4), dtype=np.float32)
        self.hist_wz = np.zeros((num_envs, 4), dtype=np.float32)
        self.hist_fz = np.zeros((num_envs, 4), dtype=np.float32)

    @torch.no_grad()
    def act(self, obs_90: np.ndarray, env: CoupledUpperNavMujocoEnv) -> np.ndarray:
        N = obs_90.shape[0]
        if self.hist_vx is None or self.hist_vx.shape[0] != N:
            self.reset(N)
        assert self.hist_vx is not None and self.hist_wz is not None and self.hist_fz is not None

        obs_96 = np.zeros((N, 96), dtype=np.float32)
        obs_96[:, 0:63] = obs_90[:, 0:63]
        obs_96[:, 63:66] = obs_90[:, 63:66]
        obs_96[:, 66:69] = obs_90[:, 66:69]
        obs_96[:, 69] = 1.0 - np.clip(np.max(obs_90[:, 35:63], axis=1) - 0.11, 0.0, 1.0)
        obs_96[:, 70:72] = obs_90[:, 75:77]  # roll, pitch
        obs_96[:, 72] = np.mean(obs_90[:, [69, 71, 73]], axis=1)
        obs_96[:, 73] = np.mean(obs_90[:, [70, 72, 74]], axis=1)
        obs_96[:, 74] = np.mean(obs_90[:, [69, 70]], axis=1)
        obs_96[:, 75] = np.mean(obs_90[:, [73, 74]], axis=1)
        obs_96[:, 76:79] = obs_90[:, 81:84]
        obs_96[:, 79:82] = obs_90[:, 84:87]

        self.hist_vx[:, 1:] = self.hist_vx[:, :-1]
        self.hist_vx[:, 0] = obs_90[:, 81]
        self.hist_wz[:, 1:] = self.hist_wz[:, :-1]
        self.hist_wz[:, 0] = obs_90[:, 83]
        self.hist_fz[:, 1:] = self.hist_fz[:, :-1]
        self.hist_fz[:, 0] = np.max(obs_90[:, 35:63], axis=1)
        obs_96[:, 82:86] = self.hist_vx
        obs_96[:, 86:90] = self.hist_wz
        obs_96[:, 90:94] = self.hist_fz
        obs_96[:, 94] = np.clip(obs_90[:, 87], 0.0, 1.0)
        obs_96[:, 95] = 0.0

        x = torch.clamp((torch.tensor(obs_96, dtype=torch.float32, device=self.device) - self.mean) * self.inv_std, -10.0, 10.0)
        for idx, (wt, bt) in enumerate(self.layers):
            x = F.linear(x, wt, bt)
            if idx < len(self.layers) - 1:
                x = F.elu(x)
        return torch.clamp(x, -1.0, 1.0).cpu().numpy()


class NewNavGruRunner:
    """Runs exported 90D `policy_nav_gru.json`."""

    def __init__(self, json_path: Path, device: torch.device) -> None:
        self.device = device
        art = json.loads(json_path.read_text(encoding="utf-8"))
        norm = art["manifest"]["normalizer"]
        w = art["weights"]
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
        self.inv_std = 1.0 / torch.sqrt(
            torch.tensor(norm["var"], dtype=torch.float32, device=device) + float(norm.get("eps", 1e-8))
        )
        enc_dim = len(w["layer_0_b"])
        hidden_size = len(w["layer_1_b_ih"]) // 3
        head_dim = len(w["layer_2_b"])
        act_dim = len(w["layer_3_b"])
        in_dim = len(w["layer_0_w"][0])

        self.model = UpperNavGruActorCritic(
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
    def act(self, obs_90: np.ndarray, dones: Optional[np.ndarray] = None) -> np.ndarray:
        N = obs_90.shape[0]
        if self.hidden is None or self.hidden.shape[1] != N:
            self.reset(N)
        assert self.hidden is not None
        if dones is not None and np.any(dones):
            mask = torch.tensor(dones, dtype=torch.bool, device=self.device)
            self.hidden[:, mask, :] = 0.0
        obs_t = torch.tensor(obs_90, dtype=torch.float32, device=self.device)
        obs_norm = torch.clamp((obs_t - self.mean) * self.inv_std, -10.0, 10.0)
        mean_t, self.hidden = self.model.forward_actor_step(obs_norm, self.hidden)
        return torch.clamp(mean_t, -1.0, 1.0).cpu().numpy()


def evaluate_upper_controller(
    name: str,
    kind: str,
    policy_path: Optional[Path],
    profile: UpperStressProfile,
    seed: int,
    num_envs: int = 8,
    nav_steps: int = 60,  # 6.0 s @ 10 Hz
) -> Dict[str, float]:
    env = CoupledUpperNavMujocoEnv(
        num_envs=num_envs,
        num_threads=min(8, num_envs),
        seed=seed,
        device="cuda",
        tof_dropout_prob=profile.tof_dropout_prob,
        max_nav_steps=nav_steps,
    )
    env.reset_envs(np.arange(num_envs, dtype=np.int32), randomize=True)
    env.base_env.model.geom_friction[:, 0] = 1.0 * profile.friction_scale
    env.base_env.kp_scale[:] = profile.kp_scale
    env.base_env.vin_nom[:] = profile.vin_nom

    rng = np.random.default_rng(seed + 100)
    runner: Any = None
    if kind == "old_mlp":
        assert policy_path is not None
        runner = OldNav96MlpRunner(policy_path, env.device)
        runner.reset(num_envs)
    elif kind == "new_gru":
        assert policy_path is not None
        runner = NewNavGruRunner(policy_path, env.device)
        runner.reset(num_envs)

    obs, _ = env.get_observations(add_noise=True)
    dones = np.zeros(num_envs, dtype=bool)
    goals = 0
    falls = 0
    stalls = 0
    stands = 0
    total_steps = 0
    progress_sum = 0.0
    min_z = 999.0

    for _ in range(nav_steps):
        if kind == "zero":
            # Raw action that decodes to vx=0.0, vy=0.0, wz=0.0
            act = np.zeros((num_envs, UPPER_ACT_DIM), dtype=np.float32)
            act[:, 0] = -0.10 / 0.35
        elif kind == "random":
            act = rng.uniform(-1.0, 1.0, size=(num_envs, UPPER_ACT_DIM)).astype(np.float32)
        elif kind == "old_mlp":
            act = runner.act(obs, env)
        elif kind == "new_gru":
            act = runner.act(obs, dones=dones)
        else:
            raise ValueError(f"Unknown kind: {kind}")

        obs, _, _, step_dones, info = env.step(act, apply_pushes=True, add_noise=True)
        dones = step_dones > 0.5
        goals += int(np.sum(info["goal_reached"]))
        falls += int(np.sum(info["fell"]))
        stalls += int(np.sum(info["stalled"]))
        stand_mask = (
            (info["base_z"] > 0.045)
            & (np.abs(info["roll"]) < 0.2618)
            & (np.abs(info["pitch"]) < 0.2618)
            & (info["contact_count"] >= 3)
        )
        stands += int(np.sum(stand_mask))
        progress_sum += float(np.sum(info["progress"]))
        min_z = min(min_z, float(np.min(info["base_z"])))
        total_steps += num_envs

    return {
        "goal_reach_pct": 100.0 * goals / max(1, num_envs),
        "mean_progress_m": progress_sum / max(1, num_envs),
        "stall_pct": 100.0 * stalls / max(1, total_steps),
        "standing_pct": 100.0 * stands / max(1, total_steps),
        "fall_pct": 100.0 * falls / max(1, num_envs),
        "min_z": min_z,
    }


def aggregate_seeds(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    keys = ["goal_reach_pct", "mean_progress_m", "stall_pct", "standing_pct", "fall_pct", "min_z"]
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 3)
        out[f"{k}_std"] = round(float(np.std(vals)), 3)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="10 Hz Upper-Brain A/B Benchmark")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--nav-steps", type=int, default=60)
    p.add_argument("--stress", action="store_true")
    p.add_argument("--out-dir", type=Path, default=WORKSPACE_ROOT / "artifacts" / "benchmarks")
    args = p.parse_args()

    profiles = STRESS_PROFILES if args.stress else [STRESS_PROFILES[0]]
    candidates: List[Tuple[str, str, Optional[Path]]] = [
        ("Zero_Cmd_Sanity", "zero", None),
        ("Random_Cmd_Sanity", "random", None),
    ]
    if OLD_NAV_PATH.exists():
        candidates.append(("Old_Nav_96D_MLP", "old_mlp", OLD_NAV_PATH))
    if NAV_GRU_OUT_ARTIFACT.exists():
        candidates.append(("New_Nav_90D_GRU", "new_gru", NAV_GRU_OUT_ARTIFACT))

    summary: List[Dict[str, Any]] = []
    md_lines = [
        "| Controller | Profile | Goal (%) | Progress (m) | Stall (%) | Standing (%) | Fall (%) | min_z (m) |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    t0 = time.perf_counter()
    for prof in profiles:
        for name, kind, path in candidates:
            seed_rows = [
                evaluate_upper_controller(
                    name=name,
                    kind=kind,
                    policy_path=path,
                    profile=prof,
                    seed=s,
                    num_envs=args.num_envs,
                    nav_steps=args.nav_steps,
                )
                for s in args.seeds
            ]
            agg = aggregate_seeds(seed_rows)
            agg["controller"] = name
            agg["profile"] = prof.name
            agg["seeds"] = args.seeds
            summary.append(agg)
            md_lines.append(
                f"| {name} | {prof.name} | "
                f"{agg['goal_reach_pct_mean']:.1f}±{agg['goal_reach_pct_std']:.1f} | "
                f"{agg['mean_progress_m_mean']:.3f}±{agg['mean_progress_m_std']:.3f} | "
                f"{agg['stall_pct_mean']:.1f}±{agg['stall_pct_std']:.1f} | "
                f"{agg['standing_pct_mean']:.1f}±{agg['standing_pct_std']:.1f} | "
                f"{agg['fall_pct_mean']:.1f}±{agg['fall_pct_std']:.1f} | "
                f"{agg['min_z_mean']:.3f} |\n"
            )

    md = "".join(md_lines)
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s\n" + md)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "upper_nav_ab_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "upper_nav_ab_report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
