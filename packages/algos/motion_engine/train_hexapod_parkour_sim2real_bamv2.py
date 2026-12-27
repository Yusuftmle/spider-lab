"""
Isolated Sim-to-Real BAM v2 Trainer & A/B Stress Evaluator (Non-Destructive)
==========================================================================
Warm-starts directly from the passing `TEST: PARKOUR` policies
(`policy_squeeze_test.json` and `policy_wallclimb_test.json`) and validates +
fine-tunes them under true passive STS3215 WiredWhite BAM v2 physics:

  - True STS3215 winding & back-EMF constants: kt=1.09 Nm/A, R=4.44 Ohm, ke=1.85 Vs/rad
    (w_noload ~ 6.49 rad/s @ 12 V, hard cap +-2.94 Nm; no legacy gear_scale bypass)
  - Stribeck + Coulomb + 4% gearbox load loss applied cleanly in actuator torque space
    (avoids MuJoCo WASM dof_frictionloss NaN on lightweight 16 g tibia links)
  - True 3S battery current-based voltage sag (V_eff = max(9.0, V_nom - R_batt * I_total))
  - UART/ESP32 action delay buffer (1-2 steps = 20-40 ms @ 50 Hz)
  - Per-update MuJoCo model randomization (torso mass +-12%, floor friction [0.35, 1.15])

Never modifies production/demo code or existing `policy_*.json` weights.
Exports exclusively to `policy_{task}_bamv2_test.json` and `bamv2_sim2real_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
from mujoco import rollout
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.tof_memory import (
    BatchedTofElevationMemory,
    compute_foothold_edge_roughness,
)
from packages.algos.motion_engine.train_hexapod_cad_rl import (
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
    DEFAULT_XML,
    DEFAULT_YAML,
    AsymmetricActorCritic,
    BatchedCadHexapodEnv,
    compute_cad_mirror_loss,
    euler_to_quat,
    export_cad_policy,
)
from packages.algos.motion_engine.train_hexapod_parkour_test import (
    ARTIFACTS_DIR,
    CAD_ASSETS_DIR,
    SCHEMA_PATH,
    BatchedParkourEnv,
    ParkourActorCritic,
    export_parkour_policy,
    run_eval_only,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.types import ObsTermSpec
from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    load_robot_spec,
    validate_policy_artifact,
)

ACTION_SCALE_DESCENT = 1.45

# BAM v3 (Proprioceptive Snag Reflex + Realistic -15deg ToF Rolling Memory + Phase-Warp)
BAMV3_ACTOR_DIM = 250   # 132 base + 54 joint_track_err_hist + 63 elevation_confidence + 1 last_phase_warp
BAMV3_ACT_DIM = 19      # 18 joint PD offsets + 1 phase_warp in [-1, 1]
PHASE_BASE_HZ = 1.85
PHASE_WARP_MIN = 0.50   # monotonic lower bound (0.925 Hz) -> prevents clock freeze exploit
PHASE_WARP_MAX = 1.50   # upper bound (2.775 Hz)
TRACK_ERR_CLIP = 1.50

_ACT19_SWAP_IDX = _LEG_SWAP_IDX + [18]
_ACT19_MIRROR_SIGNS = _CAD_MIRROR_SIGNS + [1.0]

HEXAPOD_BAMV3_OBS_SPEC: List[ObsTermSpec] = [
    ObsTermSpec(term="base_ang_vel", dim=3, scale=0.25, clip=5.0),
    ObsTermSpec(term="projected_gravity", dim=3),
    ObsTermSpec(term="command_vel", dim=3),
    ObsTermSpec(term="command_pose", dim=4),
    ObsTermSpec(term="joint_pos_rel", dim=18),
    ObsTermSpec(term="joint_vel", dim=18, scale=0.05),
    ObsTermSpec(term="last_action", dim=18),
    ObsTermSpec(
        term="gait_phase",
        dim=2,
        real_sensor={
            "type": "adaptive_phase_clock",
            "frequency_hz": PHASE_BASE_HZ,
            "phase_warp_min": PHASE_WARP_MIN,
            "phase_warp_max": PHASE_WARP_MAX,
        },
    ),
    ObsTermSpec(
        term="elevation_grid",
        dim=63,
        scale=2.0,
        clip=2.0,
        real_sensor={"type": "tof_multizone_vl53l8cx_rolling_mem", "grid": [9, 7], "pitch_deg": -15.0},
    ),
    ObsTermSpec(
        term="joint_track_err_hist",
        dim=54,
        scale=1.0,
        clip=TRACK_ERR_CLIP,
        real_sensor={"type": "sts3215_tracking_error_history", "history_len": 3, "rate_hz": 50},
    ),
    ObsTermSpec(
        term="elevation_confidence",
        dim=63,
        scale=1.0,
        clip=1.0,
        real_sensor={"type": "tof_memory_confidence", "grid": [9, 7]},
    ),
    ObsTermSpec(
        term="last_phase_warp",
        dim=1,
        scale=1.0,
        clip=1.0,
        real_sensor={"type": "adaptive_phase_warp_state"},
    ),
]

# True passive STS3215 12V electromechanical constants (WiredWhite 1:1 parity: kt <= ke)
KT_STS = 1.09          # N*m / A
R_WIND_STS = 4.44      # Ohm effective
KE_STS = 1.85          # V*s / rad -> w_noload = 12.0 / 1.85 = 6.49 rad/s
TORQUE_CAP_NM = 2.94   # 30 kg.cm @ 12 V
GEAR_LOSS_FRAC = 0.04  # 4% gearbox mesh loss under load
STRIBECK_VEL = 0.15    # rad/s Stribeck transition velocity
TANH_VEL_SCALE = 0.08  # rad/s smooth sign transition around zero speed
STS_KP_SCALE = 0.35    # Smooth STS3215 proportional band (~11-15 Nm/rad -> full PWM at ~12-15 deg)
STS_KD_SCALE = 0.25    # Smooth derivative damping (~0.45-0.55 Nm*s/rad + back-EMF)


def _init_bamv2_state(env: Any, num_envs: int) -> None:
    """Initializes shared BAM v2 delay buffer, battery, and Stribeck friction state."""
    env.action_buf = np.zeros((num_envs, 3, 18), dtype=np.float64)
    env.action_delay_steps = np.ones(num_envs, dtype=np.int32)
    env.r_batt = np.full(num_envs, 0.035, dtype=np.float64)
    env.f_coulomb = np.full(num_envs, 0.035, dtype=np.float64)
    env.f_stribeck = np.full(num_envs, 0.025, dtype=np.float64)
    env.last_batt_curr = np.full(num_envs, 0.50, dtype=np.float64)
    env.last_peak_tau = 0.0
    env.last_mean_tau = 0.0
    env.last_v_eff_min = 12.0


def _randomize_bamv2_params(env: Any, env_ids: np.ndarray, randomize: bool) -> None:
    """Randomizes or resets delay, 3S battery impedance, Stribeck friction, PD gains, and encoder bias."""
    if not hasattr(env, "action_buf"):
        return
    n = len(env_ids)
    env.action_buf[env_ids] = 0.0
    env.last_batt_curr[env_ids] = 0.50
    if randomize:
        env.action_delay_steps[env_ids] = env.rng.integers(1, 3, size=n, dtype=np.int32)
        env.vin_nom[env_ids] = env.rng.uniform(10.6, 12.6, size=n)
        env.r_batt[env_ids] = env.rng.uniform(0.025, 0.055, size=n)
        env.f_coulomb[env_ids] = env.rng.uniform(0.020, 0.055, size=n)
        env.f_stribeck[env_ids] = env.rng.uniform(0.015, 0.040, size=n)
        env.kp_scale[env_ids] = env.rng.uniform(0.85, 1.15, size=(n, 18))
        env.kd_scale[env_ids] = env.rng.uniform(0.85, 1.15, size=(n, 18))
        env.encoder_bias[env_ids] = env.rng.uniform(-0.018, 0.018, size=(n, 18))
    else:
        env.action_delay_steps[env_ids] = 1
        env.vin_nom[env_ids] = 12.0
        env.r_batt[env_ids] = 0.035
        env.f_coulomb[env_ids] = 0.035
        env.f_stribeck[env_ids] = 0.025
        env.kp_scale[env_ids] = 1.0
        env.kd_scale[env_ids] = 1.0
        env.encoder_bias[env_ids] = 0.0


def _init_bamv3_proprio_phase(env: Any, num_envs: int) -> None:
    """Initializes Proprioceptive Snag History (54D), Adaptive Phase-Warp clock, and foothold telemetry."""
    env.joint_track_err_hist = np.zeros((num_envs, 54), dtype=np.float32)
    env.prev_cmd_pd_target = np.zeros((num_envs, 18), dtype=np.float64)
    env.has_prev_cmd_pd_target = np.zeros(num_envs, dtype=bool)
    env.gait_phase_rad = np.zeros(num_envs, dtype=np.float64)
    env.last_phase_warp = np.zeros(num_envs, dtype=np.float32)
    env.last_edge_rough = np.zeros((num_envs, 6), dtype=np.float32)
    env.last_foot_clearance = np.zeros((num_envs, 6), dtype=np.float32)
    env.last_edge_foot_rate = 0.0
    env.last_snag_rate = 0.0
    env.last_phase_warp_std = 0.0


def _reset_bamv3_proprio_phase(env: Any, env_ids: np.ndarray) -> None:
    """Resets proprioceptive snag history and syncs adaptive phase clock to reset sim_time."""
    if not hasattr(env, "joint_track_err_hist") or len(env_ids) == 0:
        return
    env.joint_track_err_hist[env_ids] = 0.0
    env.prev_cmd_pd_target[env_ids] = env.default_pose[None, :]
    env.has_prev_cmd_pd_target[env_ids] = False
    env.gait_phase_rad[env_ids] = (2.0 * math.pi * PHASE_BASE_HZ * env.sim_time[env_ids]) % (2.0 * math.pi)
    env.last_phase_warp[env_ids] = 0.0
    env.last_edge_rough[env_ids] = 0.0
    env.last_foot_clearance[env_ids] = 0.0


def _update_bamv3_track_err_hist(env: Any, q_actual_meas: np.ndarray) -> np.ndarray:
    """Shifts 3-frame tracking error history (q_target_prev - q_actual) matching main.ts 1:1."""
    raw_err = np.where(
        env.has_prev_cmd_pd_target[:, None],
        env.prev_cmd_pd_target - q_actual_meas,
        0.0,
    )
    raw_err = np.where(np.isfinite(raw_err), raw_err, 0.0)
    err_now = np.clip(raw_err, -TRACK_ERR_CLIP, TRACK_ERR_CLIP).astype(np.float32)
    env.joint_track_err_hist[:, 18:54] = env.joint_track_err_hist[:, 0:36]
    env.joint_track_err_hist[:, 0:18] = err_now
    return err_now


def _advance_bamv3_phase(
    env: Any,
    warp_act: np.ndarray,
    cmd_active: np.ndarray,
    dt: float = 0.02,
) -> np.ndarray:
    """Advances monotonic adaptive gait phase clock within [PHASE_WARP_MIN, PHASE_WARP_MAX] * 1.85 Hz."""
    w_clip = np.clip(np.where(np.isfinite(warp_act), warp_act, 0.0), -1.0, 1.0)
    warp_mid = 0.5 * (PHASE_WARP_MIN + PHASE_WARP_MAX)
    warp_half = 0.5 * (PHASE_WARP_MAX - PHASE_WARP_MIN)
    freq_mult = np.clip(warp_mid + warp_half * w_clip, PHASE_WARP_MIN, PHASE_WARP_MAX)
    next_rad = (env.gait_phase_rad + 2.0 * math.pi * PHASE_BASE_HZ * freq_mult * dt) % (2.0 * math.pi)
    env.gait_phase_rad = np.where(cmd_active, next_rad, 0.0)
    env.last_phase_warp = np.where(cmd_active, w_clip, 0.0).astype(np.float32)
    return freq_mult


def compute_bamv3_mirror_loss(
    model: nn.Module,
    obs_norm_b: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    swap_idx_t: torch.Tensor,
    mirror_signs_t: torch.Tensor,
    act_swap_idx_t: torch.Tensor,
    act_mirror_signs_t: torch.Tensor,
) -> torch.Tensor:
    """Exact morphological Left<->Right mirror loss for 250D BAM v3 obs -> 19D action."""
    raw = obs_norm_b * obs_std_t + obs_mean_t
    raw_m = raw.clone()
    raw_m[:, 0] = -raw[:, 0]
    raw_m[:, 2] = -raw[:, 2]
    raw_m[:, 4] = -raw[:, 4]
    raw_m[:, 7] = -raw[:, 7]
    raw_m[:, 8] = -raw[:, 8]
    raw_m[:, 10] = raw[:, 11]
    raw_m[:, 11] = raw[:, 10]
    for start in (13, 31, 49, 132, 150, 168):
        seg = raw[:, start : start + 18]
        raw_m[:, start : start + 18] = seg[:, swap_idx_t] * mirror_signs_t
    cmd_active = torch.maximum(torch.maximum(raw[:, 6].abs(), raw[:, 7].abs()), raw[:, 8].abs()) >= 0.03
    raw_m[:, 67:69] = torch.where(cmd_active.unsqueeze(-1), -raw[:, 67:69], raw[:, 67:69])
    raw_m[:, 69:132] = raw[:, 69:132].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    raw_m[:, 186:249] = raw[:, 186:249].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    # raw_m[:, 249] (last_phase_warp) is invariant under Left<->Right + pi phase shift
    norm_m = torch.clamp((raw_m - obs_mean_t) / obs_std_t, -5.0, 5.0)
    act_orig = model(obs_norm_b)
    act_mirrored = model(norm_m)[:, act_swap_idx_t] * act_mirror_signs_t
    return torch.mean((act_orig - act_mirrored) ** 2)


def warmstart_expand_policy(
    model: nn.Module,
    actor_rms: RunningMeanStd,
    src_path: Path,
    expected_action_scale: float,
    device: torch.device,
) -> float:
    """
    Function-preserving warm-start from either a legacy 132D->18D policy or a 250D->19D policy
    into a 250D->19D actor. New input/output weights are zero-initialized so step 0 matches the
    source policy on all 18 joints and outputs 0.0 (1.0x nominal 1.85 Hz) for phase_warp.
    """
    art = json.loads(src_path.read_text(encoding="utf-8"))
    src_scale = float(art["manifest"]["action_spec"]["scale"])
    scale_ratio = src_scale / max(1e-6, expected_action_scale)
    w = art["weights"]
    w0 = torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device)
    b0 = torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device)
    w1 = torch.tensor(w["layer_1_w"], dtype=torch.float32, device=device)
    b1 = torch.tensor(w["layer_1_b"], dtype=torch.float32, device=device)
    w2 = torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device)
    b2 = torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device)

    src_in = int(w0.shape[1])
    src_out = int(w2.shape[0])
    sd = model.actor_net.state_dict()
    tgt_in = int(sd["0.weight"].shape[1])
    tgt_out = int(sd["4.weight"].shape[0])

    if src_in > tgt_in or src_out > tgt_out:
        raise ValueError(f"Cannot warm-start ({src_in}->{src_out}) into smaller ({tgt_in}->{tgt_out})")

    sd["0.weight"].zero_()
    sd["0.weight"][:, :src_in].copy_(w0)
    sd["0.bias"].copy_(b0)
    sd["2.weight"].copy_(w1)
    sd["2.bias"].copy_(b1)
    sd["4.weight"].zero_()
    sd["4.bias"].zero_()
    n_joint_copy = min(src_out, 18)
    sd["4.weight"][:n_joint_copy, :].copy_(w2[:n_joint_copy, :] * scale_ratio)
    sd["4.bias"][:n_joint_copy].copy_(b2[:n_joint_copy] * scale_ratio)
    if src_out >= 19 and tgt_out >= 19:
        sd["4.weight"][18, :].copy_(w2[18, :])
        sd["4.bias"][18].copy_(b2[18])

    norm = art["manifest"]["normalizer"]
    src_mean = np.array(norm["mean"], dtype=np.float64)
    src_var = np.maximum(np.array(norm["var"], dtype=np.float64), 1e-6)
    new_mean = np.zeros(tgt_in, dtype=np.float64)
    new_var = np.ones(tgt_in, dtype=np.float64)
    new_mean[:src_in] = src_mean[:src_in]
    new_var[:src_in] = src_var[:src_in]
    if src_in == 132 and tgt_in == BAMV3_ACTOR_DIM:
        new_mean[132:186] = 0.0
        new_var[132:186] = 0.09   # ~0.30 rad std for tracking error history
        new_mean[186:249] = 0.50
        new_var[186:249] = 0.25   # [0, 1] confidence range
        new_mean[249] = 0.0
        new_var[249] = 0.25       # [-1, 1] phase warp
    actor_rms.mean = new_mean
    actor_rms.var = new_var
    actor_rms.count = 120_000.0 if src_in == 132 else 400_000.0
    print(
        f"  [WARM-START] Loaded {src_path.name} ({src_in}D->{src_out}D => {tgt_in}D->{tgt_out}D, "
        f"scale {src_scale:.2f}->{expected_action_scale:.2f})",
        flush=True,
    )
    return src_scale


def export_bamv3_policy(
    model: nn.Module,
    obs_rms: RunningMeanStd,
    out_paths: List[Path],
    total_steps: int,
    slot: str,
    description: str,
    action_scale: float,
    kind: str = "perpetual",
) -> None:
    """Exports a schema-validated 250D->19D BAM v3 policy artifact with full Python<->Web parity."""
    sd = model.actor_net.state_dict()
    weights_dict: Dict[str, Any] = {
        "layer_0_w": sd["0.weight"].detach().cpu().numpy().tolist(),
        "layer_0_b": sd["0.bias"].detach().cpu().numpy().tolist(),
        "layer_1_w": sd["2.weight"].detach().cpu().numpy().tolist(),
        "layer_1_b": sd["2.bias"].detach().cpu().numpy().tolist(),
        "layer_2_w": sd["4.weight"].detach().cpu().numpy().tolist(),
        "layer_2_b": sd["4.bias"].detach().cpu().numpy().tolist(),
    }
    in_dim = int(sd["0.weight"].shape[1])
    h0_dim = int(sd["0.weight"].shape[0])
    h1_dim = int(sd["2.weight"].shape[0])
    out_dim = int(sd["4.weight"].shape[0])
    obs_spec_out = [
        {
            "term": t.term,
            "dim": t.dim,
            "scale": t.scale,
            "clip": t.clip,
            "real_sensor": dict(t.real_sensor) if t.real_sensor else None,
        }
        for t in HEXAPOD_BAMV3_OBS_SPEC
    ]
    robot_hash = compute_file_sha256(DEFAULT_YAML)
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": robot_hash,
        "kind": kind,
        "slot": slot,
        "description": f"{description} ({total_steps:,} steps)",
        "obs_spec": obs_spec_out,
        "action_spec": {"type": "pd_target_offset", "dim": out_dim, "scale": action_scale, "clip": 1.0},
        "normalizer": {"mean": obs_rms.mean.tolist(), "var": obs_rms.var.tolist(), "eps": 1e-8},
        "control": {"physics_dt": 0.005, "decimation": 4},
        "network": {
            "layers": [
                {"in_dim": in_dim, "out_dim": h0_dim, "type": "dense", "units": h0_dim, "act": "elu"},
                {"in_dim": h0_dim, "out_dim": h1_dim, "type": "dense", "units": h1_dim, "act": "elu"},
                {"in_dim": h1_dim, "out_dim": out_dim, "type": "dense", "units": out_dim, "act": "identity"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights_dict),
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    validate_policy_artifact(artifact, expected_robot_hash=robot_hash, schema_path=SCHEMA_PATH)
    text = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def load_policy_infer_meta(policy_path: Path):
    """Loads any 132D->18D or 250D->19D JSON policy and returns (infer_fn, scale, in_dim, out_dim)."""
    art = json.loads(policy_path.read_text(encoding="utf-8"))
    norm = art["manifest"]["normalizer"]
    mean = np.array(norm["mean"], dtype=np.float64)
    inv_std = 1.0 / np.sqrt(np.array(norm["var"], dtype=np.float64) + float(norm.get("eps", 1e-8)))
    scale = float(art["manifest"]["action_spec"]["scale"])
    W0, b0 = np.array(art["weights"]["layer_0_w"]), np.array(art["weights"]["layer_0_b"])
    W1, b1 = np.array(art["weights"]["layer_1_w"]), np.array(art["weights"]["layer_1_b"])
    W2, b2 = np.array(art["weights"]["layer_2_w"]), np.array(art["weights"]["layer_2_b"])
    in_dim = int(W0.shape[1])
    out_dim = int(W2.shape[0])

    def infer(obs: np.ndarray) -> np.ndarray:
        obs_in = obs[:, :in_dim] if obs.shape[-1] > in_dim else obs
        x = np.clip((obs_in - mean) * inv_std, -5.0, 5.0)
        x = x @ W0.T + b0
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        x = x @ W1.T + b1
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        return np.clip(x @ W2.T + b2, -1.0, 1.0)

    return infer, scale, in_dim, out_dim


def _randomize_model_dynamics_common(env: Any, enable: bool) -> None:
    """Applies or restores per-update MuJoCo torso mass (+-12%) and floor friction DR."""
    if enable:
        mass_scale = float(env.rng.uniform(0.88, 1.12))
        env.model.body_mass[env.torso_body_id] = env.nominal_body_mass * mass_scale
        env.model.geom_friction[0, 0] = float(env.rng.uniform(0.35, 1.15))
    else:
        env.model.body_mass[env.torso_body_id] = env.nominal_body_mass
        env.model.geom_friction[0] = env.nominal_floor_friction
    mujoco.mj_setConst(env.model, env.thread_datas[0])


def _step_physics_bamv2_common(
    env: Any,
    pd_targets: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, float, float, float]:
    """Executes 4x 200 Hz substeps with smooth STS3215 BAM v2 equations (shared by all tasks & web parity)."""
    N = env.num_envs
    ctrl_buf = np.zeros((N, 1, 18), dtype=np.float64)
    sens_last = None
    peak_tau = 0.0
    mean_tau_acc = 0.0
    min_veff = 12.8

    kp_real = env.kps[None, :] * STS_KP_SCALE * env.kp_scale
    kd_real = env.kds[None, :] * STS_KD_SCALE * env.kd_scale
    r_batt_col = env.r_batt[:, None]
    vin_nom_col = env.vin_nom[:, None]
    fc_col = env.f_coulomb[:, None]
    fs_col = env.f_stribeck[:, None]

    for _ in range(4):
        v_eff = np.maximum(9.0, vin_nom_col - r_batt_col * env.last_batt_curr[:, None])
        q = env.states[:, 8:26]
        qvel_j = env.states[:, 32:50]

        duty = np.clip((kp_real * (pd_targets - q) - kd_real * qvel_j) / TORQUE_CAP_NM, -1.0, 1.0)
        i_arm = (duty * v_eff - KE_STS * qvel_j) / R_WIND_STS
        env.last_batt_curr = np.sum(np.maximum(0.0, duty * i_arm), axis=-1) + 0.50
        tau_elec = KT_STS * i_arm

        tau_gear = GEAR_LOSS_FRAC * np.abs(tau_elec)
        tau_fric = (fc_col + fs_col * np.exp(-((qvel_j / STRIBECK_VEL) ** 2))) * np.tanh(qvel_j / TANH_VEL_SCALE)
        tau_net = tau_elec - np.sign(tau_elec) * np.minimum(np.abs(tau_elec), tau_gear) - tau_fric
        tau_out = np.clip(tau_net, -TORQUE_CAP_NM, TORQUE_CAP_NM)

        env.last_ctrl = tau_out
        ctrl_buf[:, 0, :] = tau_out

        if active_mask is None or np.any(active_mask):
            sub_tau = tau_out if active_mask is None else tau_out[active_mask]
            sub_veff = v_eff if active_mask is None else v_eff[active_mask]
            peak_tau = max(peak_tau, float(np.max(np.abs(sub_tau))))
            mean_tau_acc += float(np.mean(np.abs(sub_tau)))
            min_veff = min(min_veff, float(np.min(sub_veff)))

        st_out, sens_out = rollout.rollout(env.model, env.thread_datas, env.states, ctrl_buf)
        env.states = st_out[:, 0, :]
        sens_last = sens_out[:, 0, :]

    assert sens_last is not None
    return sens_last, peak_tau, mean_tau_acc / 4.0, min_veff


def build_cad_walk_bamv2_model(xml_path: Path) -> mujoco.MjModel:
    """Course-8-parity multi-terrain training arena for BAM v2 Walk:
    - Zone 1 (x=0.55..1.45): 14 dense staggered 18-38 mm rubble bricks (incl. stacked 32-38 mm center cluster)
    - Zone 2 (x=1.75..2.65): 40 cm internal-width corridor with 145 mm clear-height tunnel roof
    - Zone 3 (x=2.94..5.35): Course-8 stairs (24->48->72->96 mm) + 9 cm deep bridge gap (x=4.10..4.19) + stairs down
    """
    xml_text = xml_path.read_text(encoding="utf-8")
    obstacles_xml = """
    <!-- ZONE 1: Dense Multi-Height Rubble Patch (Course 8 parity: 18-38 mm relief) -->
    <geom name="rubble_b01" type="box" pos="0.60  0.14 0.011" size="0.060 0.045 0.011" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b02" type="box" pos="0.66 -0.15 0.012" size="0.060 0.045 0.012" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b03" type="box" pos="0.74 -0.01 0.013" size="0.065 0.050 0.013" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b04" type="box" pos="0.82  0.20 0.012" size="0.060 0.045 0.012" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b05" type="box" pos="0.88 -0.19 0.012" size="0.060 0.045 0.012" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b06" type="box" pos="0.96  0.05 0.016" size="0.065 0.055 0.016" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b07" type="box" pos="1.02 -0.09 0.014" size="0.060 0.050 0.014" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b08" type="box" pos="1.10  0.16 0.013" size="0.060 0.045 0.013" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b09" type="box" pos="1.18 -0.17 0.011" size="0.060 0.045 0.011" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b10" type="box" pos="1.24  0.02 0.018" size="0.065 0.050 0.018" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b11" type="box" pos="1.32 -0.06 0.012" size="0.055 0.045 0.012" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_b12" type="box" pos="1.38  0.12 0.010" size="0.055 0.045 0.010" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_stack_1" type="box" pos="0.79  0.01 0.019" size="0.048 0.036 0.019" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="rubble_stack_2" type="box" pos="1.12 -0.03 0.018" size="0.048 0.036 0.018" friction="1.35 0.01 0.001" contype="1" conaffinity="1"/>

    <!-- ZONE 2: 40 cm Low-Roof Squeeze Tunnel (145 mm inner clear height) -->
    <geom name="squeeze_wall_l" type="box" pos="2.20  0.220 0.090" size="0.46 0.020 0.090" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.04 0.001 0.0001"/>
    <geom name="squeeze_wall_r" type="box" pos="2.20 -0.220 0.090" size="0.46 0.020 0.090" rgba="0.45 0.50 0.56 1" contype="1" conaffinity="1" friction="0.04 0.001 0.0001"/>
    <geom name="tunnel_roof"    type="box" pos="2.20  0.000 0.160" size="0.46 0.240 0.015" rgba="0.35 0.42 0.50 0.65" contype="1" conaffinity="1" friction="0.08 0.002 0.0002"/>

    <!-- ZONE 3: Course-8 Stairs (24->96 mm) + 9 cm Deep Bridge Gap (x=4.10..4.19) -->
    <geom name="mini_stair_up_1"   type="box" pos="3.08 0.00 0.0120" size="0.14 0.44 0.0120" rgba="0.38 0.40 0.43 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_2"   type="box" pos="3.34 0.00 0.0240" size="0.14 0.44 0.0240" rgba="0.40 0.42 0.45 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_up_3"   type="box" pos="3.60 0.00 0.0360" size="0.14 0.44 0.0360" rgba="0.42 0.44 0.47 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_1"       type="box" pos="3.92 0.00 0.0480" size="0.18 0.45 0.0480" rgba="0.45 0.47 0.50 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_plat_2"       type="box" pos="4.37 0.00 0.0480" size="0.18 0.45 0.0480" rgba="0.45 0.47 0.50 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_1" type="box" pos="4.69 0.00 0.0360" size="0.14 0.44 0.0360" rgba="0.42 0.44 0.47 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_2" type="box" pos="4.95 0.00 0.0240" size="0.14 0.44 0.0240" rgba="0.40 0.42 0.45 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
    <geom name="mini_stair_down_3" type="box" pos="5.21 0.00 0.0120" size="0.14 0.44 0.0120" rgba="0.38 0.40 0.43 1" friction="1.4 0.01 0.001" contype="1" conaffinity="1"/>
  </worldbody>"""
    xml_text = xml_text.replace("</worldbody>", obstacles_xml)

    sensor_block = """
  <sensor>
    <framepos name="L1_pos" objtype="geom" objname="L1_foot"/>
    <framepos name="R1_pos" objtype="geom" objname="R1_foot"/>
    <framepos name="L2_pos" objtype="geom" objname="L2_foot"/>
    <framepos name="R2_pos" objtype="geom" objname="R2_foot"/>
    <framepos name="L3_pos" objtype="geom" objname="L3_foot"/>
    <framepos name="R3_pos" objtype="geom" objname="R3_foot"/>
    <framelinvel name="L1_vel" objtype="geom" objname="L1_foot"/>
    <framelinvel name="R1_vel" objtype="geom" objname="R1_foot"/>
    <framelinvel name="L2_vel" objtype="geom" objname="L2_foot"/>
    <framelinvel name="R2_vel" objtype="geom" objname="R2_foot"/>
    <framelinvel name="L3_vel" objtype="geom" objname="L3_foot"/>
    <framelinvel name="R3_vel" objtype="geom" objname="R3_foot"/>
  </sensor>
</mujoco>"""
    xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text)


class BatchedCadWalkBamV2Env(BatchedCadHexapodEnv):
    """
    Unified 1:1 CAD locomotion env upgraded with BAM v3 capabilities:
      - Course-8 parity terrain + STS3215 BAM v2 + 20-40 ms delay
      - Realistic dual -15deg VL53L8CX ToF cone + toroidal rolling odometry memory & cell confidence (63D)
      - Proprioceptive Snag Reflex: 3-frame joint tracking error history (54D)
      - Foothold Edge-Gradient (|grad z|) placement reward & Snag recovery shaping
      - Phase-Adaptive Gait (Phase-Warp 19th action) with fixed swing-phase alignment
    """

    def __init__(self, num_envs: int = 512, num_threads: int = 20, seed: int = 808):
        _init_bamv2_state(self, num_envs)
        _init_bamv3_proprio_phase(self, num_envs)
        super().__init__(DEFAULT_XML, DEFAULT_YAML, num_envs=num_envs, num_threads=num_threads, task_mode="unified")
        self.model = build_cad_walk_bamv2_model(DEFAULT_XML)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)

        slabs_list = []
        wall_list = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if self.model.geom_contype[gid] <= 0 or gname == "floor" or gname.startswith("tunnel_roof"):
                continue
            gx, gy, gz_pos = self.model.geom_pos[gid]
            hx, hy, hz = self.model.geom_size[gid]
            qw, qx, qy, qz = self.model.geom_quat[gid]
            gyaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if gname.startswith("squeeze_wall_"):
                wall_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
            elif gname.startswith(("mini_", "rubble_", "mantle_")):
                slabs_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), gyaw])
        self.rubble_slabs = np.array(slabs_list, dtype=np.float64) if slabs_list else np.zeros((0, 6), dtype=np.float64)
        self.wall_slabs = np.array(wall_list, dtype=np.float64) if wall_list else np.zeros((0, 6), dtype=np.float64)

        all_boxes = (
            np.concatenate([self.rubble_slabs, self.wall_slabs], axis=0)
            if (len(self.rubble_slabs) and len(self.wall_slabs))
            else (self.rubble_slabs if len(self.rubble_slabs) else self.wall_slabs)
        )
        self.tof_mem = BatchedTofElevationMemory(num_envs=num_envs, boxes=all_boxes, mem_n=128)
        self.rng = np.random.default_rng(seed)
        self.torso_body_id = 1 if self.model.nbody > 1 else 0
        self.nominal_body_mass = float(self.model.body_mass[self.torso_body_id])
        self.nominal_floor_friction = self.model.geom_friction[0].copy()
        self.reset_envs(np.arange(num_envs), randomize=True)

    def get_exact_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact physical box top-Z without +20mm inflation (matches MuJoCo & terrain.ts for edge gradients)."""
        z_out = np.zeros_like(x, dtype=np.float64)
        for cx, cy, hx, hy, top_z, yaw in self.rubble_slabs:
            dx = x - cx
            dy = y - cy
            if abs(yaw) < 1e-6:
                inside = (np.abs(dx) <= hx) & (np.abs(dy) <= hy)
            else:
                c, sn = math.cos(yaw), math.sin(yaw)
                lx = c * dx + sn * dy
                ly = -sn * dx + c * dy
                inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        super().reset_envs(env_ids, randomize=randomize)
        _randomize_bamv2_params(self, env_ids, randomize)
        n = len(env_ids)
        if n == 0:
            return
        if not randomize:
            _reset_bamv3_proprio_phase(self, env_ids)
            if hasattr(self, "tof_mem"):
                tx = self.states[env_ids, 1]
                ty = self.states[env_ids, 2]
                seed_z = self.get_exact_terrain_z(tx, ty)
                self.tof_mem.reset_envs(env_ids, tx, ty, self.sim_time[env_ids], seed_support_z=seed_z)
                self.tof_mem.update_from_front_tof_rays(
                    self.states[:, 1:4], self.states[:, 4:8], self.sim_time,
                    rng=self.rng, add_noise=False, cadence_randomize=False, env_ids=env_ids,
                )
            return

        # Structured Course-8 terrain + blind-turn edge-case curriculum
        u = self.rng.random(n)
        st = self.states[env_ids]
        cmds = self.commands[env_ids]

        sx = st[:, 1].copy()
        sy = st[:, 2].copy()
        yaw0 = np.zeros(n, dtype=np.float64)

        m_rubble = u < 0.24
        m_tunnel = (u >= 0.24) & (u < 0.39)
        m_stairs = (u >= 0.39) & (u < 0.64)
        m_gap = (u >= 0.64) & (u < 0.78)
        m_blind_turn = (u >= 0.78) & (u < 0.88)
        m_flat = u >= 0.88

        if np.any(m_rubble):
            nr = int(np.sum(m_rubble))
            sx[m_rubble] = self.rng.uniform(0.32, 1.25, size=nr)
            sy[m_rubble] = self.rng.uniform(-0.15, 0.15, size=nr)
            yaw0[m_rubble] = self.rng.uniform(-0.40, 0.40, size=nr)
            cmds[m_rubble, 0] = self.rng.uniform(0.18, 0.36, size=nr)
            cmds[m_rubble, 1] = self.rng.uniform(-0.06, 0.06, size=nr)
            cmds[m_rubble, 2] = self.rng.uniform(-0.25, 0.25, size=nr)
            cmds[m_rubble, 3] = self.rng.uniform(-0.005, 0.015, size=nr)
            cmds[m_rubble, 4:7] = 0.0

        if np.any(m_tunnel):
            nt = int(np.sum(m_tunnel))
            sx[m_tunnel] = self.rng.uniform(1.52, 2.40, size=nt)
            sy[m_tunnel] = self.rng.uniform(-0.04, 0.04, size=nt)
            yaw0[m_tunnel] = self.rng.uniform(-0.14, 0.14, size=nt)
            cmds[m_tunnel, 0] = self.rng.uniform(0.16, 0.32, size=nt)
            cmds[m_tunnel, 1] = self.rng.uniform(-0.02, 0.02, size=nt)
            cmds[m_tunnel, 2] = self.rng.uniform(-0.12, 0.12, size=nt)
            cmds[m_tunnel, 3] = self.rng.uniform(-0.024, -0.008, size=nt)
            cmds[m_tunnel, 4] = self.rng.uniform(0.55, 0.95, size=nt)
            cmds[m_tunnel, 5] = self.rng.uniform(0.55, 0.95, size=nt)
            cmds[m_tunnel, 6] = np.where(self.rng.random(nt) < 0.5, 1.0, 0.0)

        if np.any(m_stairs):
            ns = int(np.sum(m_stairs))
            side = self.rng.random(ns) < 0.70
            sx[m_stairs] = np.where(side, self.rng.uniform(2.74, 3.68, size=ns), self.rng.uniform(4.35, 5.02, size=ns))
            sy[m_stairs] = self.rng.uniform(-0.22, 0.22, size=ns)
            yaw0[m_stairs] = self.rng.uniform(-0.26, 0.26, size=ns)
            cmds[m_stairs, 0] = self.rng.uniform(0.16, 0.34, size=ns)
            cmds[m_stairs, 1] = self.rng.uniform(-0.04, 0.04, size=ns)
            cmds[m_stairs, 2] = self.rng.uniform(-0.18, 0.18, size=ns)
            cmds[m_stairs, 3] = self.rng.uniform(0.0, 0.018, size=ns)
            cmds[m_stairs, 4:6] = 0.0
            cmds[m_stairs, 6] = np.where(self.rng.random(ns) < 0.35, 4.0, 0.0)

        if np.any(m_gap):
            ng = int(np.sum(m_gap))
            sx[m_gap] = self.rng.uniform(3.68, 4.02, size=ng)
            sy[m_gap] = self.rng.uniform(-0.18, 0.18, size=ng)
            yaw0[m_gap] = self.rng.uniform(-0.18, 0.18, size=ng)
            cmds[m_gap, 0] = self.rng.uniform(0.18, 0.34, size=ng)
            cmds[m_gap, 1] = self.rng.uniform(-0.03, 0.03, size=ng)
            cmds[m_gap, 2] = self.rng.uniform(-0.12, 0.12, size=ng)
            cmds[m_gap, 3] = self.rng.uniform(0.0, 0.016, size=ng)
            cmds[m_gap, 4:6] = 0.0
            cmds[m_gap, 6] = np.where(self.rng.random(ng) < 0.30, 4.0, 0.0)

        if np.any(m_blind_turn):
            # Edge-case: spawn yawed 45..135 deg on rubble/stairs or strafing/reversing so ToF cells are unseen
            nb = int(np.sum(m_blind_turn))
            on_st = self.rng.random(nb) < 0.45
            sx[m_blind_turn] = np.where(on_st, self.rng.uniform(2.85, 3.60, size=nb), self.rng.uniform(0.38, 1.15, size=nb))
            sy[m_blind_turn] = self.rng.uniform(-0.14, 0.14, size=nb)
            turn_sign = self.rng.choice([-1.0, 1.0], size=nb)
            yaw0[m_blind_turn] = turn_sign * self.rng.uniform(0.75, 2.20, size=nb)
            cmds[m_blind_turn, 0] = self.rng.uniform(-0.14, 0.26, size=nb)
            cmds[m_blind_turn, 1] = self.rng.uniform(-0.12, 0.12, size=nb)
            cmds[m_blind_turn, 2] = -turn_sign * self.rng.uniform(0.45, 1.15, size=nb)
            cmds[m_blind_turn, 3] = 0.0
            cmds[m_blind_turn, 4:7] = 0.0

        if np.any(m_flat):
            nf = int(np.sum(m_flat))
            sx[m_flat] = self.rng.uniform(-2.0, -0.40, size=nf)
            sy[m_flat] = self.rng.uniform(-1.20, 1.20, size=nf)
            yaw0[m_flat] = self.rng.uniform(-math.pi, math.pi, size=nf)

        gz = np.maximum.reduce([
            self.get_exact_terrain_z(sx + dx, sy + dy)
            for dx in (-0.16, 0.0, 0.16)
            for dy in (-0.14, 0.0, 0.14)
        ])
        st[:, 1] = sx
        st[:, 2] = sy
        st[:, 3] = gz + 0.068 + self.rng.uniform(-0.002, 0.004, size=n)
        st[:, 4:8] = euler_to_quat(np.zeros(n), np.zeros(n), yaw0)
        st[:, 26:50] = 0.0
        self.states[env_ids] = st
        self.commands[env_ids] = cmds

        _reset_bamv3_proprio_phase(self, env_ids)
        if hasattr(self, "tof_mem"):
            seed_z = self.get_exact_terrain_z(sx, sy)
            self.tof_mem.reset_envs(env_ids, sx, sy, self.sim_time[env_ids], seed_support_z=seed_z)
            self.tof_mem.update_from_front_tof_rays(
                self.states[:, 1:4], self.states[:, 4:8], self.sim_time,
                rng=self.rng, add_noise=True, cadence_randomize=False, env_ids=env_ids,
            )

    def randomize_model_dynamics(self, enable: bool) -> None:
        _randomize_model_dynamics_common(self, enable)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Builds 250D BAM v3 actor obs (real -15deg ToF rolling memory + snag hist + phase warp) & 277D critic obs."""
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)

        vx_b = (qvel[:, 0] * cy + qvel[:, 1] * sy).astype(np.float32)
        vy_b = (-qvel[:, 0] * sy + qvel[:, 1] * cy).astype(np.float32)
        vz_b = qvel[:, 2].astype(np.float32)
        base_lin_vel = np.stack([vx_b, vy_b, vz_b], axis=-1)

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        base_ang_vel = qvel[:, 3:6].astype(np.float32)
        joint_pos_rel = (qpos[:, 7:25] + self.encoder_bias - self.default_pose[None, :]).astype(np.float32)
        joint_vel = qvel[:, 6:24].astype(np.float32)

        delta_elev, elev_conf = self.tof_mem.query_elevation_grid(
            qpos[:, 0:3],
            yaw,
            min_clamp=-0.22,
            max_clamp=0.35,
            rng=self.rng if add_noise else None,
            add_odom_drift=add_noise,
            mem_dropout_prob=0.025 if add_noise else 0.0,
        )
        # Match main.ts walk wall-isolation (>14 cm vertical corridor walls masked out of walk step reflex)
        tall_wall_mask = delta_elev > 0.14
        delta_elev = np.where(tall_wall_mask, np.float32(0.0), delta_elev)
        elev_conf = np.where(tall_wall_mask, np.float32(0.0), elev_conf)

        track_err_hist = self.joint_track_err_hist.copy()
        if add_noise:
            base_ang_vel += self.rng.normal(0.0, 0.035, size=(N, 3)).astype(np.float32)
            proj_grav += self.rng.normal(0.0, 0.010, size=(N, 3)).astype(np.float32)
            joint_pos_rel += self.rng.normal(0.0, 0.006, size=(N, 18)).astype(np.float32)
            joint_vel += self.rng.normal(0.0, 0.05, size=(N, 18)).astype(np.float32)
            track_err_hist = np.clip(
                track_err_hist + self.rng.normal(0.0, 0.006, size=(N, 54)).astype(np.float32),
                -TRACK_ERR_CLIP,
                TRACK_ERR_CLIP,
            )

        cmd_mag = np.maximum(
            np.maximum(np.abs(self.commands[:, 0]), np.abs(self.commands[:, 1])),
            np.abs(self.commands[:, 2]),
        )
        sin_p = np.where(cmd_mag < 0.03, 0.0, np.sin(self.gait_phase_rad)).astype(np.float32)
        cos_p = np.where(cmd_mag < 0.03, 1.0, np.cos(self.gait_phase_rad)).astype(np.float32)
        gait_phase = np.stack([sin_p, cos_p], axis=-1)

        actor_obs = np.zeros((N, BAMV3_ACTOR_DIM), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase
        actor_obs[:, 69:132] = np.clip(delta_elev * 2.0, -2.0, 2.0)
        actor_obs[:, 132:186] = np.clip(track_err_hist, -TRACK_ERR_CLIP, TRACK_ERR_CLIP)
        actor_obs[:, 186:249] = np.clip(elev_conf, 0.0, 1.0)
        actor_obs[:, 249] = np.clip(self.last_phase_warp, -1.0, 1.0)

        critic_priv = np.concatenate(
            [
                base_lin_vel,
                self.prev_contacts.astype(np.float32),
                self.foot_air_times,
                self.last_edge_rough,
                self.last_foot_clearance,
            ],
            axis=-1,
        )
        return actor_obs, np.concatenate([actor_obs, critic_priv], axis=-1)

    def compute_cad_reference_action(self) -> np.ndarray:
        """Delay-compensated 3D IK reference synced to adaptive gait_phase_rad."""
        N = self.num_envs
        qpos = self.states[:, 1:26]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy_b, sy_b = np.cos(yaw), np.sin(yaw)

        gx_w = qpos[:, 0:1] + cy_b[:, None] * self.grid_local_x[None, :] - sy_b[:, None] * self.grid_local_y[None, :]
        gy_w = qpos[:, 1:2] + sy_b[:, None] * self.grid_local_x[None, :] + cy_b[:, None] * self.grid_local_y[None, :]
        grid_z = self.get_exact_terrain_z(gx_w, gy_w)
        support_z = np.min(grid_z[:, self._ik_rear_mask], axis=-1)
        front_step_z = np.max(grid_z[:, self._ik_front_mask], axis=-1) - support_z

        vx = np.clip(self.commands[:, 0], -0.40, 0.42)
        vy = np.clip(self.commands[:, 1], -0.28, 0.28)
        wz = np.clip(self.commands[:, 2], -1.50, 1.50)
        mode = self.commands[:, 6]
        is_prowl = (mode > 0.5) & (mode < 1.5)
        is_threat = (mode > 1.5) & (mode < 2.5)
        is_climb_cmd = mode > 3.5

        alpha_l = np.clip(self.commands[:, 4:5], 0.0, 1.0)
        alpha_r = np.clip(self.commands[:, 5:6], 0.0, 1.0)
        max_alpha = np.maximum(alpha_l[:, 0], alpha_r[:, 0])
        alpha_leg = np.concatenate([alpha_l, alpha_r, alpha_l, alpha_r, alpha_l, alpha_r], axis=1)
        alpha_leg = np.maximum(alpha_leg, np.where(is_prowl, 0.65, 0.0)[:, None])
        is_low_profile = is_prowl | (max_alpha > 0.50) | (self.commands[:, 3] < -0.015)

        climbable_step_z = np.where((front_step_z >= 0.014) & (front_step_z <= 0.125) & (vx > 0.03), front_step_z, 0.0)
        climbable_step_z = np.where(is_climb_cmd & (vx > 0.03), np.maximum(climbable_step_z, 0.055), climbable_step_z)
        is_climb = (~is_low_profile) & (is_climb_cmd | (climbable_step_z > 0.014))

        stand_z = np.where(
            is_low_profile,
            np.clip(self.cad_stand_h * 0.80 - 0.008 * np.clip(-self.commands[:, 3] / 0.025, 0.0, 1.0), 0.042, 0.052),
            np.where(
                is_climb,
                np.maximum(0.078, self.cad_stand_h + np.minimum(0.024, np.maximum(climbable_step_z, 0.045) * 0.38)),
                np.clip(self.cad_stand_h + 0.010 * max_alpha - 0.012 * np.clip(-self.commands[:, 3] / 0.04, 0.0, 1.0), 0.045, 0.072),
            ),
        )
        step_height = np.where(is_low_profile, 0.024, np.where(is_climb, 0.056, 0.038))
        cmd_active = np.maximum(np.maximum(np.abs(vx), np.abs(vy)), np.abs(wz)) >= 0.03
        stride_half_dur = 0.34 / PHASE_BASE_HZ

        v_mag = np.hypot(vx, vy)
        dir_lx = np.where(v_mag > 0.02, vx / np.maximum(v_mag, 1e-6), 1.0)
        dir_ly = np.where(v_mag > 0.02, vy / np.maximum(v_mag, 1e-6), 0.0)
        dir_wx = cy_b * dir_lx - sy_b * dir_ly
        dir_wy = sy_b * dir_lx + cy_b * dir_ly

        r_target = self.cad_r_nom * (1.0 - 0.34 * alpha_leg)
        nom_x = self.cad_yaw_x[None, :] + r_target * self.cad_cos_by[None, :]
        nom_y = self.cad_yaw_y[None, :] + r_target * self.cad_sin_by[None, :]
        nom_y = np.where(self.cad_is_corner[None, :], nom_y - self.cad_side_sign[None, :] * 0.018 * alpha_leg, nom_y)

        wx_nom = qpos[:, 0:1] + cy_b[:, None] * nom_x - sy_b[:, None] * nom_y
        wy_nom = qpos[:, 1:2] + sy_b[:, None] * nom_x + cy_b[:, None] * nom_y

        def sample_step_only(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
            raw_z = self.get_exact_terrain_z(qx, qy)
            return np.where(raw_z - support_z[:, None] <= 0.122, raw_z, support_z[:, None])

        z_a1 = sample_step_only(wx_nom + dir_wx[:, None] * 0.06, wy_nom + dir_wy[:, None] * 0.06)
        z_a2 = sample_step_only(wx_nom + dir_wx[:, None] * 0.12, wy_nom + dir_wy[:, None] * 0.12)
        ahead_rise = np.maximum(z_a1, z_a2) - support_z[:, None]
        step_lift_mult = np.array([[1.20, 1.20, 1.00, 1.00, 0.90, 0.90]])
        leg_step_up = np.where(
            is_low_profile[:, None],
            0.0,
            np.maximum(
                climbable_step_z[:, None] * step_lift_mult,
                np.where((ahead_rise >= 0.012) & (ahead_rise <= 0.122) & cmd_active[:, None], ahead_rise * 1.25, 0.0),
            ),
        )
        leg_step_up = np.minimum(leg_step_up, 0.045)

        phase_base = self.gait_phase_rad / (2.0 * math.pi) + self.action_delay_steps * 0.02 * PHASE_BASE_HZ
        leg_phase = (phase_base[:, None] + self.leg_phase_offsets[None, :]) % 1.0
        in_swing = leg_phase >= 0.5
        u_st = leg_phase / 0.5
        u_sw = (leg_phase - 0.5) / 0.5
        sin_sw = np.sin(u_sw * math.pi)

        stride_alpha = np.where(in_swing, np.cos(u_sw * math.pi), -1.0 + 2.0 * u_st)
        stride_alpha = np.where(cmd_active[:, None], stride_alpha, 0.0)
        lift_z = np.where(in_swing, (step_height[:, None] + leg_step_up) * sin_sw, -0.002 * np.sin(u_st * math.pi))
        lift_z = np.where(cmd_active[:, None], lift_z, 0.0)
        extra_fwd_mult = np.array([[0.018, 0.018, 0.012, 0.012, 0.012, 0.012]])
        extra_fwd_x = np.where(in_swing & cmd_active[:, None] & (leg_step_up > 0.014), extra_fwd_mult * sin_sw, 0.0)

        v_foot_x = vx[:, None] - wz[:, None] * nom_y
        v_foot_y = vy[:, None] + wz[:, None] * nom_x
        off_x = -stride_alpha * v_foot_x * stride_half_dur + extra_fwd_x
        off_y = -stride_alpha * v_foot_y * stride_half_dur

        plan_x = nom_x + off_x
        plan_y = nom_y + off_y
        wx_foot = qpos[:, 0:1] + cy_b[:, None] * plan_x - sy_b[:, None] * plan_y
        wy_foot = qpos[:, 1:2] + sy_b[:, None] * plan_x + cy_b[:, None] * plan_y
        z_foot = self.get_exact_terrain_z(wx_foot, wy_foot)
        in_gap = cmd_active[:, None] & (support_z[:, None] > 0.045) & (z_foot < support_z[:, None] - 0.030)
        if np.any(in_gap):
            z_far1 = self.get_exact_terrain_z(wx_foot + dir_wx[:, None] * 0.065, wy_foot + dir_wy[:, None] * 0.065)
            z_far2 = self.get_exact_terrain_z(wx_foot + dir_wx[:, None] * 0.092, wy_foot + dir_wy[:, None] * 0.092)
            z_near = self.get_exact_terrain_z(wx_foot - dir_wx[:, None] * 0.050, wy_foot - dir_wy[:, None] * 0.050)
            can_far1 = in_gap & (z_far1 >= support_z[:, None] - 0.020)
            can_far2 = in_gap & (~can_far1) & (z_far2 >= support_z[:, None] - 0.020)
            can_near = in_gap & (~can_far1) & (~can_far2) & (z_near >= support_z[:, None] - 0.020)
            reach = np.where(can_far1, 0.065, np.where(can_far2, 0.092, np.where(can_near, -0.050, 0.0)))
            off_x = off_x + dir_lx[:, None] * reach
            off_y = off_y + dir_ly[:, None] * reach
            lift_z = lift_z + np.where((can_far1 | can_far2) & in_swing, 0.025 * sin_sw, 0.0)

        imu_dz = np.clip(nom_x * np.sin(pitch)[:, None] * 0.45 - nom_y * np.sin(roll)[:, None] * 0.45, -0.018, 0.018)
        threat_tilt = np.where(is_threat[:, None], -nom_x * 0.14, 0.0)

        fx_torso = nom_x + off_x
        fy_torso = nom_y + off_y
        fz_torso = -stand_z[:, None] + lift_z + imu_dz + threat_tilt + self.cad_foot_r

        dx = fx_torso - self.cad_yaw_x[None, :]
        dy = fy_torso - self.cad_yaw_y[None, :]
        px = dx * self.cad_cos_by[None, :] + dy * self.cad_sin_by[None, :]
        py = -dx * self.cad_sin_by[None, :] + dy * self.cad_cos_by[None, :]

        y_ik, h_ik, k_ik = self.solve_leg_ik_batched(px, py, fz_torso, self.cad_coxa, self.cad_femur, self.cad_tibia)
        q_target = np.empty((N, 18), dtype=np.float64)
        q_target[:, 0::3] = y_ik
        q_target[:, 1::3] = h_ik
        q_target[:, 2::3] = k_ik

        if np.any(is_threat):
            tm = is_threat[:, None]
            wave = np.sin(2.0 * math.pi * 1.6 * self.sim_time)[:, None]
            q_threat_l = np.concatenate([0.35 + 0.15 * wave, -0.95 + 0.18 * wave, 0.95 + 0.20 * np.cos(2.0 * math.pi * 1.6 * self.sim_time)[:, None]], axis=1)
            q_threat_r = np.concatenate([-0.35 - 0.15 * wave, -0.95 - 0.18 * wave, 0.95 + 0.20 * np.cos(2.0 * math.pi * 1.6 * self.sim_time)[:, None]], axis=1)
            q_target[:, 0:3] = np.where(tm, q_threat_l, q_target[:, 0:3])
            q_target[:, 3:6] = np.where(tm, q_threat_r, q_target[:, 3:6])

        act = (q_target - self.default_pose[None, :]) / self.action_scale
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def step(self, actions: np.ndarray, apply_pushes: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act_full = np.clip(actions, -1.0, 1.0).astype(np.float64)
        act = act_full[:, :18]
        warp_act = act_full[:, 18] if act_full.shape[1] >= 19 else np.zeros(N, dtype=np.float64)
        prev_warp = self.last_phase_warp.astype(np.float64).copy()

        cmd_pd_targets_now = self.default_pose[None, :] + act * self.action_scale

        self.action_buf[:, 1:, :] = self.action_buf[:, :-1, :]
        self.action_buf[:, 0, :] = act
        delayed_act = self.action_buf[np.arange(N), self.action_delay_steps]
        pd_targets = self.default_pose[None, :] + delayed_act * self.action_scale

        if apply_pushes:
            push_mask = (self.step_counts > 0) & (self.step_counts % 150 == 0)
            if np.any(push_mask):
                n_p = int(np.sum(push_mask))
                ang = self.rng.uniform(0.0, 2.0 * math.pi, size=n_p)
                mag = self.rng.uniform(0.25, 0.48, size=n_p)
                self.states[push_mask, 26] += mag * np.cos(ang)
                self.states[push_mask, 27] += mag * np.sin(ang)

        sens_last, step_peak_tau, step_mean_tau, min_veff = _step_physics_bamv2_common(self, pd_targets)
        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau
        self.last_v_eff_min = min_veff

        # Save commanded PD targets and update proprioceptive tracking error history (exact main.ts parity)
        self.prev_cmd_pd_target = cmd_pd_targets_now
        self.has_prev_cmd_pd_target[:] = True

        self.step_counts += 1
        self.sim_time += 0.02

        foot_x = sens_last[:, 0:18:3]
        foot_y = sens_last[:, 1:18:3]
        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
        foot_vz = sens_last[:, 20:36:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2
        ground_z = self.get_exact_terrain_z(foot_x, foot_y)
        contacts = foot_z < (ground_z + 0.017)

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = qvel[:, 0] * cy + qvel[:, 1] * sy
        vy_b = -qvel[:, 0] * sy + qvel[:, 1] * cy
        wz_b = qvel[:, 5]
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        torso_z = qpos[:, 2]

        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        mode = self.commands[:, 6]
        is_prowl = (mode > 0.5) & (mode < 1.5)
        is_threat = (mode > 1.5) & (mode < 2.5)
        is_climb = mode > 3.5

        alpha_l_c = np.clip(self.commands[:, 4], 0.0, 1.0)[:, None]
        alpha_r_c = np.clip(self.commands[:, 5], 0.0, 1.0)[:, None]
        max_alpha_c = np.maximum(alpha_l_c[:, 0], alpha_r_c[:, 0])
        is_low_profile = is_prowl | (max_alpha_c > 0.50) | (self.commands[:, 3] < -0.015)

        fwd_mask = (cmd_vx > 0.15) & (mode < 0.5)
        self.last_vx_b = float(np.mean(vx_b[fwd_mask])) if np.any(fwd_mask) else float(np.mean(vx_b))
        self.last_clearance = float(np.mean(foot_z - ground_z))
        cmd_active = np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03

        # Advance adaptive phase clock & update proprioceptive tracking error history
        _advance_bamv3_phase(self, warp_act, cmd_active, dt=0.02)
        err_now = _update_bamv3_track_err_hist(self, qpos[:, 7:25] + self.encoder_bias)

        # Update real -15deg ToF cone + rolling odometry memory
        self.tof_mem.update_from_front_tof_rays(
            qpos[:, 0:3],
            qpos[:, 3:7],
            self.sim_time,
            rng=self.rng,
            add_noise=True,
            ray_dropout_prob=0.05,
            cadence_randomize=True,
        )

        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(cmd_norm > 0.03, (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_norm, 1e-4), 0.0)
        r_lin = np.where(
            cmd_norm > 0.03,
            5.5 * np.exp(-err_lin / 0.04) + 3.5 * np.exp(-err_lin / 0.015) + 7.5 * np.clip(v_proj, -0.20, 0.42),
            np.where(~cmd_active, 1.5 * np.exp(-err_lin / 0.02), 2.4 * np.exp(-err_lin / 0.015) - 1.5 * np.minimum(err_lin, 0.5)),
        )

        err_yaw = (wz_b - cmd_wz) ** 2
        w_proj = wz_b * np.sign(cmd_wz)
        abs_wz = np.abs(cmd_wz)
        r_yaw = np.where(
            abs_wz > 0.03,
            4.2 * np.exp(-err_yaw / 0.06) + 2.6 * np.exp(-err_yaw / 0.015) + 1.8 * np.clip(np.minimum(w_proj, abs_wz), -0.4, 1.4),
            3.6 * np.exp(-err_yaw / 0.020) - 2.2 * np.minimum(err_yaw, 0.5),
        )

        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.28)
        r_air = np.sum(np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.06), (clamped_air - 0.06) * 2.4, 0.0), axis=-1)
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        p_slip = -0.15 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        support_z = np.percentile(ground_z, 60, axis=-1)
        eff_gz = np.maximum(ground_z, support_z[:, None] - 0.025)
        mean_gz = np.mean(eff_gz, axis=-1)
        step_diff = np.max(eff_gz, axis=-1) - np.min(eff_gz, axis=-1)

        # Look ahead in travel direction per foot for upcoming brick/stair risers
        v_mag = np.hypot(cmd_vx, cmd_vy)
        dir_lx = np.where(v_mag > 0.02, cmd_vx / np.maximum(v_mag, 1e-6), 1.0)
        dir_ly = np.where(v_mag > 0.02, cmd_vy / np.maximum(v_mag, 1e-6), 0.0)
        dir_wx = cy * dir_lx - sy * dir_ly
        dir_wy = sy * dir_lx + cy * dir_ly
        ground_z_ahead = self.get_exact_terrain_z(foot_x + dir_wx[:, None] * 0.065, foot_y + dir_wy[:, None] * 0.065)
        local_obst_z = np.maximum(ground_z, ground_z_ahead)
        foot_obst_rise = local_obst_z - support_z[:, None]

        # FIXED swing phase convention: matches compute_cad_reference_action (leg_phase >= 0.5 is swing!)
        phase_norm = (self.gait_phase_rad / (2.0 * math.pi))[:, None]
        leg_phase = (phase_norm + self.leg_phase_offsets[None, :]) % 1.0
        in_sw = (leg_phase >= 0.5) & cmd_active[:, None]
        u_sw = np.where(in_sw, (leg_phase - 0.5) / 0.5, 0.0)
        sin_sw = np.where(in_sw, np.sin(u_sw * math.pi), 0.0)
        rough_or_step = (~is_low_profile[:, None]) & (is_climb[:, None] | (foot_obst_rise > 0.012) | (step_diff[:, None] > 0.012))

        flat_or_low_h = np.where(is_low_profile[:, None], 0.024, 0.038)
        base_sw_z = np.where(rough_or_step, np.maximum(eff_gz, local_obst_z), eff_gz)
        swing_h = np.where(rough_or_step, np.minimum(0.062, 0.048 + 0.40 * np.maximum(0.0, foot_obst_rise)), flat_or_low_h)
        target_swing_z = base_sw_z + 0.011 + swing_h * sin_sw * cmd_active[:, None]
        r_clear = 2.20 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0012)

        # Foothold Edge-Gradient (|grad z|) placement reward & edge/brink avoidance
        edge_rough, _ = compute_foothold_edge_roughness(self.get_exact_terrain_z, foot_x, foot_y, delta=0.025)
        self.last_edge_rough = edge_rough.astype(np.float32)
        self.last_foot_clearance = (foot_z - ground_z).astype(np.float32)
        has_relief = (step_diff > 0.008) | (np.max(foot_obst_rise, axis=-1) > 0.008) | (qpos[:, 0] > 0.25)
        move_gate_fh = np.where(cmd_active, np.clip(v_proj / np.maximum(cmd_norm, 0.12), 0.15, 1.0), 0.0)
        flat_foothold_frac = np.mean(np.where(contacts & (edge_rough < 0.008), 1.0, 0.0), axis=-1)
        r_foothold = np.where(has_relief & cmd_active, move_gate_fh * 1.40 * flat_foothold_frac, 0.0)
        edge_pen_leg = np.clip((edge_rough - 0.010) / 0.028, 0.0, 1.5)
        p_edge_foot = -2.00 * np.mean(np.where(contacts, edge_pen_leg, 0.0), axis=-1)
        p_edge_td = -1.60 * np.mean(np.where(touchdown, edge_pen_leg, 0.0), axis=-1)
        self.last_edge_foot_rate = float(np.mean(np.where(contacts, (edge_rough > 0.012).astype(np.float32), 0.0)))

        # Proprioceptive Snag Reflex & Phase-Warp shaping
        abs_err = np.abs(err_now)
        leg_err = np.maximum(abs_err[:, 1::3], abs_err[:, 2::3])
        leg_qvel = np.maximum(np.abs(qvel[:, 7:24:3]), np.abs(qvel[:, 8:24:3]))
        snag_leg = in_sw & (~is_low_profile[:, None]) & (leg_err > 0.25) & (foot_obst_rise > 0.010)
        snag_stalled = snag_leg & (leg_qvel < 0.45)
        self.last_snag_rate = float(np.mean(np.any(snag_stalled, axis=-1)))
        self.last_phase_warp_std = float(np.std(warp_act))
        p_snag_stall = -1.20 * np.mean(np.where(snag_stalled, np.clip(leg_err, 0.0, 1.2), 0.0), axis=-1)
        r_snag_recover = 1.25 * np.mean(np.where(snag_leg, np.clip(foot_vz / 0.25, 0.0, 1.0), 0.0), axis=-1)
        any_snag = np.any(snag_leg, axis=-1)
        r_phase_adapt = np.where(any_snag, 0.40 * np.clip(-warp_act, 0.0, 1.0), -0.025 * (warp_act ** 2))
        p_phase_rate = -0.03 * ((warp_act - prev_warp) ** 2)

        p_stub = -1.30 * np.mean(
            np.where(in_sw & (~is_low_profile[:, None]) & (foot_obst_rise > 0.012) & (foot_z < local_obst_z + 0.016), 1.0, 0.0),
            axis=-1,
        )
        p_gap_drop = -2.00 * np.mean(
            np.where((support_z[:, None] > 0.055) & (foot_z < support_z[:, None] - 0.032), 1.0, 0.0),
            axis=-1,
        )
        p_tunnel = np.where(is_low_profile, -1.50 * np.maximum(0.0, (torso_z - support_z) - 0.088), 0.0)
        on_obst = (qpos[:, 0] > 0.25) & (cmd_vx > 0.12)
        r_prog = np.where(on_obst, 3.8 * np.clip(vx_b, -0.10, 0.36), 0.0)

        dfx = foot_x - qpos[:, 0:1]
        dfy = foot_y - qpos[:, 1:2]
        foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])
        is_left = np.array([[True, False, True, False, True, False]])
        alpha_leg = np.where(is_left, alpha_l_c, alpha_r_c)
        nom_lat = np.array([[0.107, 0.107, 0.197, 0.197, 0.107, 0.107]])
        sqz_lat = np.array([[0.075, 0.075, 0.142, 0.142, 0.075, 0.075]])
        target_lat = nom_lat - (nom_lat - sqz_lat) * alpha_leg
        r_lat = 2.00 * np.exp(-np.mean((foot_y_body - target_lat) ** 2, axis=-1) / 0.0012)

        # Gate fixed IK imitation down on obstacles so edge-gradient foothold selection dominates
        ref_act = self.compute_cad_reference_action()
        r_joint_opt = np.where(has_relief, 0.05, 0.25) * np.exp(-np.mean((act - ref_act) ** 2, axis=-1) / 0.08)

        target_h = mean_gz + np.where(
            is_low_profile,
            0.047,
            np.where(is_climb, 0.078, 0.059 + 0.010 * max_alpha_c),
        )
        r_height = 1.40 * np.exp(-((torso_z - target_h) ** 2) / 0.0005)
        r_upright = 1.60 * np.exp(-(gx ** 2 + gy ** 2) / 0.050)
        r_threat = np.where(
            is_threat,
            2.8 * np.exp(-((foot_z[:, 0] - (mean_gz + 0.115)) ** 2 + (foot_z[:, 1] - (mean_gz + 0.115)) ** 2) / 0.0020)
            + 1.6 * (-gz),
            0.0,
        )

        p_rate = -0.045 * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.020 * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_tau_budget = -0.03 * np.mean(np.maximum(0.0, np.abs(self.last_ctrl) - 2.45) ** 2, axis=-1)
        p_power = -0.006 * np.mean(np.abs(self.last_ctrl * qvel[:, 6:24]), axis=-1)
        r_stand = np.where((~cmd_active) & (~is_threat), 0.9 * np.exp(-(vx_b ** 2 + vy_b ** 2 + wz_b ** 2) / 0.02), 0.0)

        rewards = (
            r_lin + r_yaw + r_air + r_clear + r_foothold + r_snag_recover + r_phase_adapt
            + r_prog + r_lat + r_joint_opt + r_height + r_upright + r_threat + r_stand
            + p_edge_foot + p_edge_td + p_snag_stall + p_phase_rate
            + p_slip + p_stub + p_gap_drop + p_tunnel + p_rate + p_jerk + p_tau_budget + p_power
        ).astype(np.float32)

        min_ground_ref = mean_gz + np.where(is_low_profile, 0.015, 0.020)
        fell = (torso_z < min_ground_ref) | (gz > -0.38) | (~np.isfinite(torso_z))
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        self.last_terminated = fell.astype(np.float32)
        self.last_truncated = (timeout & (~fell)).astype(np.float32)
        rewards = np.where(fell, rewards - 5.0, rewards)

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)
        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        if apply_pushes:
            resample_ids = np.nonzero((self.step_counts > 0) & (self.step_counts % 150 == 0))[0]
            if len(resample_ids) > 0:
                self.sample_commands(resample_ids)

        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


def _eval_walk_zone(
    infer: Any,
    env: BatchedCadWalkBamV2Env,
    delay_steps: int,
    episodes: int,
    start_x: float,
    cmd: List[float],
    max_steps: int,
    pass_x: float,
    start_yaw: float = 0.0,
    turn_to_x: bool = False,
) -> Dict[str, Any]:
    env.reset_envs(np.arange(episodes), randomize=False)
    env.action_delay_steps[:] = delay_steps
    init_gz = float(env.get_exact_terrain_z(np.array([start_x]), np.array([0.0]))[0])
    for ei in range(episodes):
        env.states[ei, 1] = start_x
        env.states[ei, 2] = (ei % 3 - 1) * 0.015
        env.states[ei, 3] = init_gz + 0.064 + (ei % 3 - 1) * 0.002
        env.states[ei, 4:8] = euler_to_quat(np.array(0.0), np.array(0.0), np.array(start_yaw))
    env.commands[:] = np.array(cmd, dtype=np.float32)
    _reset_bamv3_proprio_phase(env, np.arange(episodes))
    env.tof_mem.reset_envs(
        np.arange(episodes),
        env.states[:, 1],
        env.states[:, 2],
        env.sim_time,
        seed_support_z=env.get_exact_terrain_z(env.states[:, 1], env.states[:, 2]),
    )
    env.tof_mem.update_from_front_tof_rays(
        env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
        rng=env.rng, add_noise=False, cadence_randomize=False,
    )

    peak_tau = 0.0
    min_veff = 12.0
    max_torso_z = 0.0
    mean_tau_list: List[float] = []
    vx_list: List[float] = []
    yaw_deg_list: List[float] = []
    clear_list: List[float] = []
    edge_foot_list: List[float] = []
    snag_list: List[float] = []
    warp_list: List[float] = []
    active = np.ones(episodes, dtype=bool)
    obs, _ = env.get_observations(add_noise=False)

    for _ in range(max_steps):
        if turn_to_x:
            w0, x0, y0, z0 = env.states[:, 4], env.states[:, 5], env.states[:, 6], env.states[:, 7]
            yaw_c = np.arctan2(2.0 * (w0 * z0 + x0 * y0), 1.0 - 2.0 * (y0 * y0 + z0 * z0))
            env.commands[:, 2] = np.clip(-1.6 * yaw_c, -0.95, 0.95).astype(np.float32)
            obs, _ = env.get_observations(add_noise=False)

        act_full = infer(obs).astype(np.float64)
        act = act_full[:, :18]
        warp_act = act_full[:, 18] if act_full.shape[1] >= 19 else np.zeros(episodes, dtype=np.float64)
        cmd_pd_now = env.default_pose[None, :] + act * env.action_scale

        env.action_buf[:, 1:, :] = env.action_buf[:, :-1, :]
        env.action_buf[:, 0, :] = act
        delayed_act = env.action_buf[np.arange(episodes), delay_steps]
        pd_targets = env.default_pose[None, :] + delayed_act * env.action_scale

        sens_last, step_peak, step_mean, step_veff = _step_physics_bamv2_common(env, pd_targets, active_mask=active)
        env.prev_cmd_pd_target = cmd_pd_now
        env.has_prev_cmd_pd_target[:] = True

        env.sim_time += 0.02
        env.prev_actions = act.astype(np.float32)
        cmd_active = np.maximum(np.maximum(np.abs(env.commands[:, 0]), np.abs(env.commands[:, 1])), np.abs(env.commands[:, 2])) > 0.03
        _advance_bamv3_phase(env, warp_act, cmd_active, dt=0.02)

        qpos = env.states[:, 1:26]
        qvel = env.states[:, 26:50]
        err_now = _update_bamv3_track_err_hist(env, qpos[:, 7:25])
        env.tof_mem.update_from_front_tof_rays(
            qpos[:, 0:3], qpos[:, 3:7], env.sim_time,
            rng=env.rng, add_noise=False, cadence_randomize=False,
        )

        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        gz = -(w * w - x * x - y * y + z * z)
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        vx_b = qvel[:, 0] * np.cos(yaw) + qvel[:, 1] * np.sin(yaw)

        if np.any(active):
            peak_tau = max(peak_tau, step_peak)
            min_veff = min(min_veff, step_veff)
            mean_tau_list.append(step_mean)
            fx = sens_last[:, 0:18:3]
            fy = sens_last[:, 1:18:3]
            fz = sens_last[:, 2:18:3]
            fgz = env.get_exact_terrain_z(fx, fy)
            fcon = fz < (fgz + 0.017)
            er, _ = compute_foothold_edge_roughness(env.get_exact_terrain_z, fx, fy, delta=0.025)
            clear_list.append(float(np.mean((fz - fgz)[active])))
            con_a = fcon[active]
            if np.any(con_a):
                edge_foot_list.append(float(np.mean((er[active][con_a] > 0.012).astype(np.float64))))
            leg_e = np.maximum(np.abs(err_now[active, 1::3]), np.abs(err_now[active, 2::3]))
            leg_qv = np.maximum(np.abs(qvel[active, 7:24:3]), np.abs(qvel[active, 8:24:3]))
            snag_list.append(float(np.mean(np.any((~fcon[active]) & (leg_e > 0.30) & (leg_qv < 0.45), axis=-1))))
            warp_list.append(float(np.mean(np.abs(warp_act[active]))))
            vx_list.append(float(np.mean(vx_b[active])))
            yaw_deg_list.append(float(np.mean(np.abs(np.rad2deg(yaw[active])))))
            max_torso_z = max(max_torso_z, float(np.max(qpos[active, 2])))
        g_under = env.get_exact_terrain_z(qpos[:, 0], qpos[:, 1])
        fell = (qpos[:, 2] < g_under + 0.015) | (gz > -0.45) | (~np.isfinite(qpos[:, 2]))
        active &= ~fell
        if not np.any(active):
            break
        obs, _ = env.get_observations(add_noise=False)

    end_x = float(np.mean(env.states[:, 1]))
    pass_rate = 100.0 * float(np.mean(active & (env.states[:, 1] >= pass_x)))
    return {
        "upright_pct": 100.0 * float(np.mean(active)),
        "pass_rate_pct": pass_rate,
        "end_x": end_x,
        "progress_m": end_x - start_x,
        "mean_vx": float(np.mean(vx_list)) if vx_list else 0.0,
        "mean_abs_yaw_deg": float(np.mean(yaw_deg_list)) if yaw_deg_list else 90.0,
        "mean_clear_cm": (float(np.mean(clear_list)) * 100.0) if clear_list else 0.0,
        "edge_foot_pct": (float(np.mean(edge_foot_list)) * 100.0) if edge_foot_list else 0.0,
        "snag_pct": (float(np.mean(snag_list)) * 100.0) if snag_list else 0.0,
        "mean_abs_warp": float(np.mean(warp_list)) if warp_list else 0.0,
        "max_torso_z": max_torso_z,
        "mean_tau": float(np.mean(mean_tau_list)) if mean_tau_list else 0.0,
        "peak_tau": peak_tau,
        "min_v_eff": min_veff,
    }


def run_eval_walk_bamv2(
    policy_path: Path,
    delay_steps: int = 1,
    episodes: int = 16,
    tag: str = "BAMv3",
) -> Dict[str, Any]:
    """Deterministic multi-terrain closed-loop benchmark under REAL -15deg ToF + rolling memory."""
    infer, scale, in_dim, out_dim = load_policy_infer_meta(policy_path)
    n_ep = min(episodes, 16)
    env = BatchedCadWalkBamV2Env(num_envs=n_ep, num_threads=16, seed=919)
    env.action_scale = scale
    env.randomize_model_dynamics(False)
    delay_ms = delay_steps * 20

    flat = _eval_walk_zone(infer, env, delay_steps, n_ep, -1.60, [0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 200, -0.75)
    rubble = _eval_walk_zone(infer, env, delay_steps, n_ep, 0.32, [0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 300, 1.35)
    stairs_gap = _eval_walk_zone(infer, env, delay_steps, n_ep, 2.82, [0.26, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 600, 4.30)
    tunnel = _eval_walk_zone(infer, env, delay_steps, n_ep, 1.52, [0.24, 0.0, 0.0, -0.018, 0.80, 0.80, 1.0], 350, 2.55)
    blind_turn = _eval_walk_zone(
        infer, env, delay_steps, n_ep, 0.35, [0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 360, 1.25,
        start_yaw=1.25, turn_to_x=True,
    )

    print(
        f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | WALK-FLAT  ] "
        f"Upright={flat['upright_pct']:5.1f}% | Vx={flat['mean_vx']:+.2f} m/s | Clear={flat['mean_clear_cm']:.1f}cm "
        f"| Yaw={flat['mean_abs_yaw_deg']:4.1f}deg | PeakTau={flat['peak_tau']:.2f}Nm",
        flush=True,
    )
    print(
        f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | WALK-RUBBLE] "
        f"Pass={rubble['pass_rate_pct']:5.1f}% | Upright={rubble['upright_pct']:5.1f}% | EndX={rubble['end_x']:.2f}m (+{rubble['progress_m']:.2f}m) "
        f"| EdgeFoot={rubble['edge_foot_pct']:4.1f}% | Snag={rubble['snag_pct']:4.1f}% | Warp={rubble['mean_abs_warp']:.2f}",
        flush=True,
    )
    print(
        f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | STAIR+GAP  ] "
        f"GapPass={stairs_gap['pass_rate_pct']:5.1f}% | Upright={stairs_gap['upright_pct']:5.1f}% | EndX={stairs_gap['end_x']:.2f}m (+{stairs_gap['progress_m']:.2f}m) "
        f"| EdgeFoot={stairs_gap['edge_foot_pct']:4.1f}% | Snag={stairs_gap['snag_pct']:4.1f}% | Warp={stairs_gap['mean_abs_warp']:.2f}",
        flush=True,
    )
    print(
        f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | TUNNEL-40CM] "
        f"Pass={tunnel['pass_rate_pct']:5.1f}% | Upright={tunnel['upright_pct']:5.1f}% | EndX={tunnel['end_x']:.2f}m "
        f"| MaxZ={tunnel['max_torso_z']*100:.1f}cm | Vx={tunnel['mean_vx']:+.2f} m/s",
        flush=True,
    )
    print(
        f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | BLIND-TURN ] "
        f"Pass={blind_turn['pass_rate_pct']:5.1f}% | Upright={blind_turn['upright_pct']:5.1f}% | EndX={blind_turn['end_x']:.2f}m (+{blind_turn['progress_m']:.2f}m) "
        f"| EdgeFoot={blind_turn['edge_foot_pct']:4.1f}% | Snag={blind_turn['snag_pct']:4.1f}%",
        flush=True,
    )
    return {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "upright_pct": flat["upright_pct"],
        "mean_vx": flat["mean_vx"],
        "mean_abs_yaw_deg": flat["mean_abs_yaw_deg"],
        "mean_clear_cm": flat["mean_clear_cm"],
        "mean_tau": flat["mean_tau"],
        "peak_tau": flat["peak_tau"],
        "min_v_eff": flat["min_v_eff"],
        "flat": flat,
        "rubble": rubble,
        "stairs_gap": stairs_gap,
        "tunnel": tunnel,
        "blind_turn": blind_turn,
    }


def _quick_eval_score(
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    eval_env: BatchedCadWalkBamV2Env,
    device: torch.device,
) -> Tuple[float, Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    def _det_infer(obs_np: np.ndarray) -> np.ndarray:
        n_obs = torch.tensor(actor_rms.normalize(obs_np), dtype=torch.float32, device=device)
        with torch.no_grad():
            return model(n_obs).cpu().numpy()

    flat = _eval_walk_zone(_det_infer, eval_env, 1, 4, -1.60, [0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 200, -0.75)
    rubble = _eval_walk_zone(_det_infer, eval_env, 1, 4, 0.32, [0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 300, 1.35)
    stairs_gap = _eval_walk_zone(_det_infer, eval_env, 1, 4, 2.82, [0.26, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 600, 4.30)
    tunnel = _eval_walk_zone(_det_infer, eval_env, 1, 4, 1.52, [0.24, 0.0, 0.0, -0.018, 0.80, 0.80, 1.0], 350, 2.55)
    blind_turn = _eval_walk_zone(
        _det_infer, eval_env, 1, 4, 0.35, [0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 360, 1.25,
        start_yaw=1.25, turn_to_x=True,
    )
    score = (
        3.0 * min(flat["mean_vx"], 0.32)
        + 2.0 * rubble["progress_m"] + 1.5 * (rubble["pass_rate_pct"] / 100.0)
        + 2.2 * stairs_gap["progress_m"] + 2.8 * (stairs_gap["pass_rate_pct"] / 100.0)
        + 2.0 * tunnel["progress_m"] + 1.5 * (tunnel["pass_rate_pct"] / 100.0)
        + 1.6 * blind_turn["progress_m"] + 1.4 * (blind_turn["pass_rate_pct"] / 100.0)
        - 0.025 * (rubble["edge_foot_pct"] + stairs_gap["edge_foot_pct"])
        + 2.0 * min(
            flat["upright_pct"], rubble["upright_pct"], stairs_gap["upright_pct"],
            tunnel["upright_pct"], blind_turn["upright_pct"],
        ) / 100.0
    )
    return float(score), flat, rubble, stairs_gap, tunnel, blind_turn


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_walk_bamv2(total_steps: int = 2_000_000, seed: int = 42, episodes_eval: int = 16) -> Dict[str, Any]:
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 32
    steps_per_update = num_envs * rollout_steps
    num_updates = max(8, total_steps // steps_per_update)
    critic_warmup_updates = 5

    out_paths = [
        CAD_ASSETS_DIR / "policy_walk_bamv2_test.json",
        ARTIFACTS_DIR / "policy_walk_bamv2_test.json",
    ]
    backup_132 = ARTIFACTS_DIR / "backups_bamv2_132d" / "policy_walk_bamv2_132d_baseline.json"
    if out_paths[0].exists() and not backup_132.exists():
        try:
            old_art = json.loads(out_paths[0].read_text(encoding="utf-8"))
            if len(old_art["manifest"]["normalizer"]["mean"]) == 132:
                backup_132.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_paths[0], backup_132)
        except Exception:
            pass

    src_path = out_paths[0] if out_paths[0].exists() else (CAD_ASSETS_DIR / "policy_walk.json")
    baseline_eval_path = backup_132 if backup_132.exists() else (CAD_ASSETS_DIR / "policy_walk.json")
    desc = (
        "1:1 CAD Hexapod BAM v3 Walk [Real -15deg ToF RollingMem + SnagErrHist(54D) + EdgeGrad + PhaseWarp(19D)]"
    )
    critic_dim = BAMV3_ACTOR_DIM + 27  # 277D

    print("=" * 96, flush=True)
    print(f"  SIM-TO-REAL BAM v3 TRAIN [WALK] | 250D->19D | Device={device} | Steps={num_updates * steps_per_update:,}", flush=True)
    print(f"  Warm-Start Source : {src_path}", flush=True)
    print(f"  A/B Baseline Ref  : {baseline_eval_path}", flush=True)
    print(f"  Isolated Output   : {out_paths[0]}", flush=True)
    print("=" * 96, flush=True)

    env = BatchedCadWalkBamV2Env(num_envs=num_envs, num_threads=20, seed=seed)
    eval_env = BatchedCadWalkBamV2Env(num_envs=4, num_threads=4, seed=919)
    eval_env.randomize_model_dynamics(False)
    model = AsymmetricActorCritic(BAMV3_ACTOR_DIM, critic_dim, BAMV3_ACT_DIM).to(device)
    actor_rms = RunningMeanStd(shape=(BAMV3_ACTOR_DIM,))
    critic_rms = RunningMeanStd(shape=(critic_dim,))

    warmstart_expand_policy(model, actor_rms, src_path, env.action_scale, device)
    model.logstd_min = -2.4
    model.logstd_max = -1.05
    with torch.no_grad():
        model.actor_logstd.data.fill_(-1.55)
        model.actor_logstd.data[0, 18] = -1.35  # encourage initial Phase-Warp exploration

    env.randomize_model_dynamics(True)
    env.reset_envs(np.arange(num_envs), randomize=True)

    optimizer = optim.Adam(
        [
            {"params": list(model.actor_net.parameters()) + [model.actor_logstd], "lr": 4.2e-4, "base_lr": 4.2e-4},
            {"params": list(model.critic_net.parameters()), "lr": 8.0e-4, "base_lr": 8.0e-4},
        ],
        eps=1e-5,
    )
    critic_opt = optim.Adam(model.critic_net.parameters(), lr=1.2e-3, eps=1e-5)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)
    act_swap_idx_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long, device=device)
    act_mirror_signs_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_eval_score = -1e9
    t0 = time.time()

    total_loop = critic_warmup_updates + num_updates
    for upd in range(1, total_loop + 1):
        is_warmup = upd <= critic_warmup_updates
        ppo_upd = max(1, upd - critic_warmup_updates)
        frac = 1.0 - (ppo_upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * max(0.20, frac)

        g_prog = (ppo_upd - 1) / max(1.0, float(num_updates))
        guidance_coef = max(0.0, 0.05 * (1.0 - 6.0 * g_prog))
        env.randomize_model_dynamics(True)

        ro_a = torch.zeros((rollout_steps, num_envs, BAMV3_ACTOR_DIM), dtype=torch.float32, device=device)
        ro_a_raw = np.empty((rollout_steps, num_envs, BAMV3_ACTOR_DIM), dtype=np.float32)
        ro_c = torch.zeros((rollout_steps, num_envs, critic_dim), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, BAMV3_ACT_DIM), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_trunc = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_ref = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            critic_rms.update(cur_c_obs)
            ro_a_raw[step] = cur_a_obs
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            if guidance_coef > 0.0:
                ro_ref[step] = torch.tensor(env.compute_cad_reference_action(), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy(), apply_pushes=True)
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            ro_trunc[step] = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        if not is_warmup:
            global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                r_t = ro_rew[t] + 0.99 * ro_val[t] * ro_trunc[t]
                delta = r_t + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, BAMV3_ACTOR_DIM)
        b_c = ro_c.reshape(-1, critic_dim)
        b_act = ro_act.reshape(-1, BAMV3_ACT_DIM)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        b_ref = ro_ref.reshape(-1, 18)

        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                if is_warmup:
                    v_pred = model.get_value(b_c[mb]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    critic_opt.step()
                else:
                    _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                    ratio = (new_lp - b_lp[mb]).exp()
                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    sym_loss = compute_bamv3_mirror_loss(
                        model, b_a[mb], obs_mean_t, obs_std_t,
                        swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t,
                    )
                    loss = pg_loss + 0.5 * v_loss - 0.0020 * ent.mean() + 2.5 * sym_loss
                    if guidance_coef > 0.0:
                        ref_loss = ((model(b_a[mb])[:, :18] - b_ref[mb]) ** 2).mean()
                        loss = loss + guidance_coef * 2.0 * ref_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    optimizer.step()

        if not is_warmup:
            actor_rms.update(ro_a_raw.reshape(-1, BAMV3_ACTOR_DIM))

        mean_rew = float(ro_rew.mean().item())
        sps = int(max(1, global_steps) / max(time.time() - t0, 1e-3))
        if is_warmup:
            print(
                f"  [Critic Warmup {upd}/{critic_warmup_updates}] Rew={mean_rew:+.3f} "
                f"| Edge={env.last_edge_foot_rate*100:4.1f}% | Snag={env.last_snag_rate*100:4.1f}% "
                f"| Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm",
                flush=True,
            )
        else:
            if ppo_upd % 6 == 0 or ppo_upd == num_updates:
                print(
                    f"  Upd {ppo_upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} "
                    f"| Vx={env.last_vx_b:+.2f} | Clear={env.last_clearance*100:.1f}cm "
                    f"| Edge={env.last_edge_foot_rate*100:4.1f}% | Snag={env.last_snag_rate*100:4.1f}% "
                    f"| WarpStd={env.last_phase_warp_std:.2f} | {sps:,} sps",
                    flush=True,
                )
            if ppo_upd % 12 == 0 or ppo_upd == num_updates:
                q_score, qf, qr, qsg, qt, qbt = _quick_eval_score(model, actor_rms, eval_env, device)
                print(
                    f"  [QUICK-EVAL @ Upd {ppo_upd:3d}] Score={q_score:.3f} | FlatVx={qf['mean_vx']:+.2f} "
                    f"| Rub={qr['end_x']:.2f}m({qr['pass_rate_pct']:.0f}%,E={qr['edge_foot_pct']:.0f}%) "
                    f"| Gap={qsg['end_x']:.2f}m({qsg['pass_rate_pct']:.0f}%,E={qsg['edge_foot_pct']:.0f}%) "
                    f"| Tun={qt['end_x']:.2f}m({qt['pass_rate_pct']:.0f}%) "
                    f"| Turn={qbt['end_x']:.2f}m({qbt['pass_rate_pct']:.0f}%)",
                    flush=True,
                )
                if q_score > best_eval_score:
                    best_eval_score = q_score
                    export_bamv3_policy(
                        model, actor_rms, out_paths, global_steps,
                        slot="walk_bamv2_test", description=desc,
                        action_scale=env.action_scale, kind="perpetual",
                    )

    if best_eval_score <= -1e8:
        export_bamv3_policy(
            model, actor_rms, out_paths, global_steps,
            slot="walk_bamv2_test", description=desc,
            action_scale=env.action_scale, kind="perpetual",
        )

    elapsed = time.time() - t0
    print(f"  [DONE BAMv3] WALK exported in {elapsed:.1f}s -> {out_paths[0]}", flush=True)
    ab_res: Dict[str, Any] = {
        "baseline_walk_bamv2_20ms": run_eval_walk_bamv2(baseline_eval_path, delay_steps=1, episodes=episodes_eval, tag="BASE_132D"),
        "baseline_walk_bamv2_40ms": run_eval_walk_bamv2(baseline_eval_path, delay_steps=2, episodes=episodes_eval, tag="BASE_132D"),
        "trained_walk_bamv2_20ms": run_eval_walk_bamv2(out_paths[0], delay_steps=1, episodes=episodes_eval, tag="NEW_BAMv3"),
        "trained_walk_bamv2_40ms": run_eval_walk_bamv2(out_paths[0], delay_steps=2, episodes=episodes_eval, tag="NEW_BAMv3"),
        "train_time_sec": round(elapsed, 2),
        "total_steps": global_steps,
        "output_path": str(out_paths[0]),
    }
    return ab_res


BAMV2_RIGHTING_KFS = np.array(
    [
        [-0.6335, -0.3474, 0.1768, 0.0464, -0.9981, -0.6727, 0.6369, -0.5674, 0.3663, -0.5009, 0.4963, -0.1887, 0.2154, -0.9605, -0.7807, -0.3131, -0.2827, -0.2567],
        [-0.2780, -0.5068, -0.2047, -0.8003, -0.3166, -0.8815, 0.4750, -0.1699, -0.6658, 0.5512, 0.3713, 0.6133, 0.5891, -0.0823, -0.2796, -0.1348, -0.7588, 0.0573],
        [-0.6645, -0.5611, -0.4842, 0.5936, 0.5728, 0.2008, -0.5422, 0.3815, 0.3369, -0.3998, 0.0735, 0.3307, 0.6052, -0.5367, 0.6982, -0.5487, -0.2280, 0.1553],
    ],
    dtype=np.float32,
)


class BatchedCadRightingBamV2Env(BatchedCadHexapodEnv):
    """Self-righting 1:1 CAD env upgraded with smooth STS3215 BAM v2 + 20-40 ms delay + mass DR."""

    def __init__(self, num_envs: int = 512, num_threads: int = 20, seed: int = 808):
        _init_bamv2_state(self, num_envs)
        super().__init__(DEFAULT_XML, DEFAULT_YAML, num_envs=num_envs, num_threads=num_threads, task_mode="righting")
        self.max_ep_steps = 200  # 4.0 s @ 50 Hz for physical STS3215 speed
        self.rng = np.random.default_rng(seed + 17)
        self.torso_body_id = 1 if self.model.nbody > 1 else 0
        self.nominal_body_mass = float(self.model.body_mass[self.torso_body_id])
        self.nominal_floor_friction = self.model.geom_friction[0].copy()
        self.reset_envs(np.arange(num_envs), randomize=True)

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True) -> None:
        super().reset_envs(env_ids, randomize=randomize)
        _randomize_bamv2_params(self, env_ids, randomize)

    def randomize_model_dynamics(self, enable: bool) -> None:
        _randomize_model_dynamics_common(self, enable)

    def compute_cad_reference_action(self) -> np.ndarray:
        """CEM-verified 0.45 Hz self-righting keyframe schedule tuned for real STS3215 BAM v2 motors."""
        qpos = self.states[:, 1:26]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        gz = -(w * w - x * x - y * y + z * z)
        cyc = self.sim_time % 2.2222
        ph = np.where(cyc < 0.85, 0, np.where(cyc < 1.70, 1, 2))
        act = BAMV2_RIGHTING_KFS[ph].copy()
        act[gz < -0.68] = 0.0
        return act

    def step(self, actions: np.ndarray, apply_pushes: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(actions, -1.0, 1.0).astype(np.float64)

        self.action_buf[:, 1:, :] = self.action_buf[:, :-1, :]
        self.action_buf[:, 0, :] = act
        delayed_act = self.action_buf[np.arange(N), self.action_delay_steps]
        pd_targets = self.default_pose[None, :] + delayed_act * self.action_scale

        _, step_peak_tau, step_mean_tau, min_veff = _step_physics_bamv2_common(self, pd_targets)
        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau
        self.last_v_eff_min = min_veff

        self.step_counts += 1
        self.sim_time += 0.02

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        gz = -(w * w - x * x - y * y + z * z)
        torso_z = qpos[:, 2]

        r_upright = 6.0 * (1.0 - gz) * 0.5
        r_roll_help = np.where(gz > 0.10, 1.0 * (np.abs(qvel[:, 3]) + np.abs(qvel[:, 4])) + 1.4 * np.maximum(0.0, 0.12 - torso_z), 0.0)
        r_height = np.where(gz < -0.5, 3.5 * np.exp(-((torso_z - 0.060) ** 2) / 0.0008), 0.0)
        r_stand = np.where((gz < -0.82) & (torso_z >= 0.045), 6.0 * np.exp(-np.mean((qpos[:, 7:25] - self.default_pose[None, :]) ** 2, axis=-1) / 0.25), 0.0)
        p_rate = -0.015 * np.mean((act - self.prev_actions) ** 2, axis=-1)
        rewards = (r_upright + r_roll_help + r_height + r_stand + p_rate).astype(np.float32)

        self.last_righted_rate = float(np.mean((gz < -0.80) & (torso_z >= 0.045)))
        fell = ~np.isfinite(torso_z)
        timeout = self.step_counts >= self.max_ep_steps
        dones = fell | timeout
        self.last_terminated = fell.astype(np.float32)
        self.last_truncated = (timeout & (~fell)).astype(np.float32)
        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)
        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)
        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


def run_eval_righting_bamv2(
    policy_path: Path,
    delay_steps: int = 1,
    episodes: int = 50,
    tag: str = "BAMv2",
) -> Dict[str, Any]:
    """Deterministic full-upside-down self-righting eval under nominal smooth BAM v2 + delay."""
    infer, scale = load_policy_infer(policy_path)
    env = BatchedCadRightingBamV2Env(num_envs=episodes, num_threads=16, seed=919)
    env.action_scale = scale
    env.randomize_model_dynamics(False)
    env.reset_envs(np.arange(episodes), randomize=False)
    env.action_delay_steps[:] = delay_steps

    rolls = np.pi + np.linspace(-0.35, 0.35, episodes)
    pitches = np.linspace(-0.20, 0.20, episodes)
    yaws = np.zeros(episodes)
    env.states[:, 1] = 0.0
    env.states[:, 2] = 0.0
    env.states[:, 3] = 0.075
    env.states[:, 4:8] = euler_to_quat(rolls, pitches, yaws)
    env.states[:, 8:26] = env.default_pose[None, :]
    env.states[:, 26:50] = 0.0

    peak_tau = 0.0
    min_veff = 12.0
    mean_tau_list: List[float] = []
    first_upright_step = np.full(episodes, -1, dtype=np.int32)
    obs, _ = env.get_observations(add_noise=False)

    for st_i in range(200):
        act = infer(obs).astype(np.float64)
        env.action_buf[:, 1:, :] = env.action_buf[:, :-1, :]
        env.action_buf[:, 0, :] = act
        delayed_act = env.action_buf[np.arange(episodes), delay_steps]
        pd_targets = env.default_pose[None, :] + delayed_act * env.action_scale

        _, step_peak, step_mean, step_veff = _step_physics_bamv2_common(env, pd_targets)
        peak_tau = max(peak_tau, step_peak)
        min_veff = min(min_veff, step_veff)
        mean_tau_list.append(step_mean)

        env.sim_time += 0.02
        env.prev_actions = act.astype(np.float32)

        qpos = env.states[:, 1:26]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        gz = -(w * w - x * x - y * y + z * z)
        up_now = (gz < -0.80) & (qpos[:, 2] >= 0.045)
        first_upright_step = np.where((first_upright_step < 0) & up_now, st_i + 1, first_upright_step)
        obs, _ = env.get_observations(add_noise=False)

    qpos = env.states[:, 1:26]
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    gz_end = -(w * w - x * x - y * y + z * z)
    righted_end = (gz_end < -0.80) & (qpos[:, 2] >= 0.045)
    righted_pct = 100.0 * float(np.mean(righted_end))
    valid_steps = first_upright_step[first_upright_step > 0]
    mean_flip_sec = float(np.mean(valid_steps) * 0.02) if len(valid_steps) > 0 else 4.0
    m_tau = float(np.mean(mean_tau_list)) if mean_tau_list else 0.0
    delay_ms = delay_steps * 20
    print(
        f"  [EVAL {tag}@{delay_ms}ms | RIGHTING] "
        f"Righted={righted_pct:5.1f}% ({int(np.sum(righted_end))}/{episodes}) "
        f"| FlipTime={mean_flip_sec:.2f}s | MeanTau={m_tau:.3f} Nm | PeakTau={peak_tau:.3f} Nm | MinV={min_veff:.2f}V",
        flush=True,
    )
    return {
        "righted_pct": righted_pct,
        "mean_flip_sec": round(mean_flip_sec, 2),
        "mean_tau": m_tau,
        "peak_tau": peak_tau,
        "min_v_eff": min_veff,
    }


def train_righting_bamv2(total_steps: int = 1_200_000, seed: int = 808, episodes_eval: int = 50) -> Dict[str, Any]:
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 64
    steps_per_update = num_envs * rollout_steps
    num_updates = max(8, total_steps // steps_per_update)

    src_path = CAD_ASSETS_DIR / "policy_righting.json"
    out_paths = [
        CAD_ASSETS_DIR / "policy_righting_bamv2_test.json",
        ARTIFACTS_DIR / "policy_righting_bamv2_test.json",
    ]
    print("=" * 92, flush=True)
    print(f"  SIM-TO-REAL BAM v2 TRAIN [RIGHTING] (Fresh CEM-Guided) | Device={device} | Steps={num_updates * steps_per_update:,}", flush=True)
    print(f"  A/B Baseline      : {src_path}", flush=True)
    print(f"  Isolated Output   : {out_paths[0]}", flush=True)
    print("=" * 92, flush=True)

    env = BatchedCadRightingBamV2Env(num_envs=num_envs, num_threads=20, seed=seed)
    model = AsymmetricActorCritic(132, 147, 18).to(device)
    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(147,))

    model.logstd_min = -2.4
    model.logstd_max = -0.35
    with torch.no_grad():
        model.actor_logstd.data.fill_(-0.65)

    env.randomize_model_dynamics(True)
    env.reset_envs(np.arange(num_envs), randomize=True)

    lr_base = 5.5e-4
    optimizer = optim.Adam(model.parameters(), lr=lr_base, eps=1e-5)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_score = -1e9
    t0 = time.time()

    min_save_upd = max(6, num_updates // 3)
    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_base * max(0.25, frac)

        g_prog = (upd - 1) / max(1.0, float(num_updates) * 0.65)
        guidance_coef = 2.80 * max(0.0, 1.0 - g_prog)
        env.randomize_model_dynamics(True)

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_c = torch.zeros((rollout_steps, num_envs, 147), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_trunc = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_ref = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            actor_rms.update(cur_a_obs)
            critic_rms.update(cur_c_obs)
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            if guidance_coef > 0.0:
                ro_ref[step] = torch.tensor(env.compute_cad_reference_action(), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy(), apply_pushes=False)
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            ro_trunc[step] = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                r_t = ro_rew[t] + 0.99 * ro_val[t] * ro_trunc[t]
                delta = r_t + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, 132)
        b_c = ro_c.reshape(-1, 147)
        b_act = ro_act.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        b_ref = ro_ref.reshape(-1, 18)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                ratio = (new_lp - b_lp[mb]).exp()
                pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.80, 1.20)).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean()
                if guidance_coef > 0.0:
                    loss = loss + guidance_coef * 14.0 * ((model(b_a[mb]) - b_ref[mb]) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                optimizer.step()

        mean_rew = float(ro_rew.mean().item())
        sps = int(max(1, global_steps) / max(time.time() - t0, 1e-3))
        if upd % 3 == 0 or upd == num_updates:
            print(
                f"  Upd {upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} "
                f"| Righted={env.last_righted_rate*100:4.0f}% | Guid={guidance_coef:.2f} "
                f"| Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | MinV={env.last_v_eff_min:.2f}V | {sps:,} sps",
                flush=True,
            )
        score = mean_rew + 12.0 * env.last_righted_rate
        if score > best_score and upd >= min_save_upd:
            best_score = score
            export_cad_policy(model, actor_rms, DEFAULT_YAML, out_paths, global_steps, slot="righting", action_scale=env.action_scale, kind="episodic")

    if best_score <= -1e8:
        export_cad_policy(model, actor_rms, DEFAULT_YAML, out_paths, global_steps, slot="righting", action_scale=env.action_scale, kind="episodic")

    elapsed = time.time() - t0
    print(f"  [DONE BAMv2] RIGHTING exported in {elapsed:.1f}s -> {out_paths[0]}", flush=True)
    ab_res: Dict[str, Any] = {
        "baseline_righting_bamv2_20ms": run_eval_righting_bamv2(src_path, delay_steps=1, episodes=episodes_eval, tag="BASE_BAMv2"),
        "baseline_righting_bamv2_40ms": run_eval_righting_bamv2(src_path, delay_steps=2, episodes=episodes_eval, tag="BASE_BAMv2"),
        "trained_righting_bamv2_20ms": run_eval_righting_bamv2(out_paths[0], delay_steps=1, episodes=episodes_eval, tag="NEW_BAMv2"),
        "trained_righting_bamv2_40ms": run_eval_righting_bamv2(out_paths[0], delay_steps=2, episodes=episodes_eval, tag="NEW_BAMv2"),
        "train_time_sec": round(elapsed, 2),
        "total_steps": global_steps,
        "output_path": str(out_paths[0]),
    }
    return ab_res


class BatchedParkourBamV2Env(BatchedParkourEnv):
    """
    Parkour rollout env upgraded with true STS3215 BAM v2 + 20-40 ms action delay + mass DR.
    When `use_bamv3=True` (default for `wallclimb`), also enables:
      - Realistic dual -15deg VL53L8CX ToF cone + rolling odometry memory & cell confidence (63D)
      - Proprioceptive Snag Reflex: 3-frame joint tracking error history (54D)
      - Foothold Edge-Gradient (|grad z|) placement reward & Snag recovery shaping
      - Phase-Adaptive Gait (Phase-Warp 19th action)
    """

    def __init__(
        self,
        task: str,
        num_envs: int = 512,
        num_threads: int = 20,
        seed: int = 808,
        use_bamv3: bool | None = None,
    ):
        _init_bamv2_state(self, num_envs)
        self.use_bamv3: bool = (task == "wallclimb") if use_bamv3 is None else bool(use_bamv3)
        if self.use_bamv3:
            _init_bamv3_proprio_phase(self, num_envs)
        self.stage2_focus: bool = False

        super().__init__(task=task, num_envs=num_envs, num_threads=num_threads, seed=seed)

        boxes_list = []
        if len(self.floor_slabs) > 0:
            boxes_list.append(self.floor_slabs)
        if len(self.wall_slabs) > 0:
            boxes_list.append(self.wall_slabs)
        all_boxes = np.concatenate(boxes_list, axis=0) if boxes_list else np.zeros((0, 5), dtype=np.float64)
        self.tof_mem = BatchedTofElevationMemory(num_envs=num_envs, boxes=all_boxes, mem_n=128)

        self.torso_body_id = 1 if self.model.nbody > 1 else 0
        self.nominal_body_mass = float(self.model.body_mass[self.torso_body_id])
        self.nominal_floor_friction = self.model.geom_friction[0].copy()
        self.reset_envs(np.arange(num_envs), randomize=True)

    def get_exact_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact physical ledge top-Z without +20mm inflation for edge-gradient calculation."""
        z_out = np.zeros_like(x, dtype=np.float64)
        for cx, cy, hx, hy, top_z in self.floor_slabs:
            inside = (np.abs(x - cx) <= hx) & (np.abs(y - cy) <= hy)
            z_out = np.where(inside, np.maximum(z_out, top_z), z_out)
        return z_out

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True, fixed_lane: int | None = None) -> None:
        prev_friction = self.model.geom_friction[0].copy()
        super().reset_envs(env_ids, randomize=randomize, fixed_lane=fixed_lane)
        self.model.geom_friction[0] = prev_friction
        _randomize_bamv2_params(self, env_ids, randomize)
        if self.use_bamv3 and len(env_ids) > 0:
            _reset_bamv3_proprio_phase(self, env_ids)
        if len(env_ids) > 0 and hasattr(self, "tof_mem"):
            tx = self.states[env_ids, 1]
            ty = self.states[env_ids, 2]
            seed_z = self.get_exact_terrain_z(tx, ty) if self.use_bamv3 else self.get_terrain_z(tx, ty)
            self.tof_mem.reset_envs(env_ids, tx, ty, self.sim_time[env_ids], seed_support_z=seed_z)
            self.tof_mem.update_from_front_tof_rays(
                self.states[:, 1:4], self.states[:, 4:8], self.sim_time,
                rng=self.rng, add_noise=randomize, cadence_randomize=False, env_ids=env_ids,
            )

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)

        vx_b = (qvel[:, 0] * cy + qvel[:, 1] * sy).astype(np.float32)
        vy_b = (-qvel[:, 0] * sy + qvel[:, 1] * cy).astype(np.float32)
        vz_b = qvel[:, 2].astype(np.float32)
        base_lin_vel = np.stack([vx_b, vy_b, vz_b], axis=-1)

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        base_ang_vel = qvel[:, 3:6].astype(np.float32)
        joint_pos_rel = (qpos[:, 7:25] + self.encoder_bias - self.default_pose[None, :]).astype(np.float32)
        joint_vel = qvel[:, 6:24].astype(np.float32)

        delta_elev, elev_conf = self.tof_mem.query_elevation_grid(
            qpos[:, 0:3],
            yaw,
            min_clamp=-0.22,
            max_clamp=0.35,
            rng=self.rng if add_noise else None,
            add_odom_drift=add_noise,
            mem_dropout_prob=0.025 if add_noise else 0.0,
        )
        if add_noise:
            base_ang_vel += self.rng.normal(0.0, 0.035, size=(N, 3)).astype(np.float32)
            proj_grav += self.rng.normal(0.0, 0.010, size=(N, 3)).astype(np.float32)
            joint_pos_rel += self.rng.normal(0.0, 0.006, size=(N, 18)).astype(np.float32)
            joint_vel += self.rng.normal(0.0, 0.05, size=(N, 18)).astype(np.float32)

        cmd_mag = np.maximum(
            np.maximum(np.abs(self.commands[:, 0]), np.abs(self.commands[:, 1])),
            np.abs(self.commands[:, 2]),
        )
        phase_rad = self.gait_phase_rad if self.use_bamv3 else (2.0 * math.pi * 1.85 * self.sim_time)
        sin_p = np.where(cmd_mag < 0.03, 0.0, np.sin(phase_rad)).astype(np.float32)
        cos_p = np.where(cmd_mag < 0.03, 1.0, np.cos(phase_rad)).astype(np.float32)
        gait_phase = np.stack([sin_p, cos_p], axis=-1)

        lane_hw = np.array([self.lane_meta[li].get("half_w", 1.0) for li in self.env_lane], dtype=np.float32)[:, None]
        lane_ch = np.array([self.lane_meta[li].get("ceil_h", self.lane_meta[li].get("h2", 0.0)) for li in self.env_lane], dtype=np.float32)[:, None]
        lane_yc = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane], dtype=np.float32)[:, None]
        rel_y_lane = (qpos[:, 1:2] - lane_yc).astype(np.float32)
        rel_x_start = qpos[:, 0:1].astype(np.float32)

        if not self.use_bamv3:
            actor_obs = np.zeros((N, 132), dtype=np.float32)
            actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
            actor_obs[:, 3:6] = proj_grav
            actor_obs[:, 6:13] = self.commands
            actor_obs[:, 13:31] = joint_pos_rel
            actor_obs[:, 31:49] = joint_vel * 0.05
            actor_obs[:, 49:67] = self.prev_actions
            actor_obs[:, 67:69] = gait_phase
            actor_obs[:, 69:132] = np.clip(delta_elev * 2.0, -2.0, 2.0)
            critic_priv = np.concatenate(
                [
                    base_lin_vel,
                    self.prev_contacts.astype(np.float32),
                    self.foot_air_times,
                    lane_hw,
                    lane_ch,
                    rel_y_lane,
                    rel_x_start,
                    qpos[:, 2:3].astype(np.float32),
                    np.clip(self.last_ctrl[:, :1], -3.0, 3.0).astype(np.float32),
                ],
                axis=-1,
            )
            return actor_obs, np.concatenate([actor_obs, critic_priv], axis=-1)

        track_err_hist = self.joint_track_err_hist.copy()
        if add_noise:
            track_err_hist = np.clip(
                track_err_hist + self.rng.normal(0.0, 0.006, size=(N, 54)).astype(np.float32),
                -TRACK_ERR_CLIP,
                TRACK_ERR_CLIP,
            )

        actor_obs = np.zeros((N, BAMV3_ACTOR_DIM), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase
        actor_obs[:, 69:132] = np.clip(delta_elev * 2.0, -2.0, 2.0)
        actor_obs[:, 132:186] = np.clip(track_err_hist, -TRACK_ERR_CLIP, TRACK_ERR_CLIP)
        actor_obs[:, 186:249] = np.clip(elev_conf, 0.0, 1.0)
        actor_obs[:, 249] = np.clip(self.last_phase_warp, -1.0, 1.0)

        critic_priv = np.concatenate(
            [
                base_lin_vel,
                self.prev_contacts.astype(np.float32),
                self.foot_air_times,
                lane_hw,
                lane_ch,
                rel_y_lane,
                rel_x_start,
                qpos[:, 2:3].astype(np.float32),
                np.clip(self.last_ctrl[:, :1], -3.0, 3.0).astype(np.float32),
                self.last_edge_rough,
            ],
            axis=-1,
        )
        return actor_obs, np.concatenate([actor_obs, critic_priv], axis=-1)

    def randomize_model_dynamics(self, enable: bool) -> None:
        _randomize_model_dynamics_common(self, enable)

    def _pick_lane_for_level(self, lvl: int) -> int:
        if not self.stage2_focus:
            return super()._pick_lane_for_level(lvl)
        u = self.rng.random()
        if self.task == "squeeze":
            if u < 0.05:
                return 0
            return int(self.rng.choice([2, 3, 4, 5], p=[0.22, 0.23, 0.35, 0.20]))
        if u < 0.05:
            return 0
        if lvl <= 1:
            return int(self.rng.choice([2, 3, 4, 5], p=[0.15, 0.35, 0.35, 0.15]))
        return int(self.rng.choice([2, 3, 4, 5, 6], p=[0.12, 0.25, 0.30, 0.18, 0.15]))

    def _step_physics_bamv2(
        self,
        pd_targets: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        return _step_physics_bamv2_common(self, pd_targets, active_mask)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act_full = np.clip(actions, -1.0, 1.0).astype(np.float64)
        act = act_full[:, :18]
        warp_act = act_full[:, 18] if (self.use_bamv3 and act_full.shape[1] >= 19) else np.zeros(N, dtype=np.float64)
        prev_warp = self.last_phase_warp.astype(np.float64).copy() if self.use_bamv3 else np.zeros(N, dtype=np.float64)
        cmd_pd_targets_now = self.default_pose[None, :] + act * self.action_scale

        # UART / ESP32 20-40 ms action delay ring shift
        self.action_buf[:, 1:, :] = self.action_buf[:, :-1, :]
        self.action_buf[:, 0, :] = act
        delayed_act = self.action_buf[np.arange(N), self.action_delay_steps]
        pd_targets = self.default_pose[None, :] + delayed_act * self.action_scale

        sens_last, step_peak_tau, step_mean_tau, min_veff = self._step_physics_bamv2(pd_targets)
        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau
        self.last_v_eff_min = min_veff

        if self.use_bamv3:
            self.prev_cmd_pd_target = cmd_pd_targets_now
            self.has_prev_cmd_pd_target[:] = True

        self.step_counts += 1
        self.sim_time += 0.02
        self.update_dynamic_commands()

        foot_x = sens_last[:, 0:18:3]
        foot_y = sens_last[:, 1:18:3]
        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
        foot_vz = sens_last[:, 20:36:3]
        knee_y = sens_last[:, 37:54:3]
        knee_z = sens_last[:, 38:54:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2

        ground_z = self.get_exact_terrain_z(foot_x, foot_y) if self.use_bamv3 else self.get_terrain_z(foot_x, foot_y)
        contacts = foot_z < (ground_z + 0.017)

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = qvel[:, 0] * cy + qvel[:, 1] * sy
        vy_b = -qvel[:, 0] * sy + qvel[:, 1] * cy
        wz_b = qvel[:, 5]
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        torso_x = qpos[:, 0]
        torso_y = qpos[:, 1]
        torso_z = qpos[:, 2]

        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        cmd_bh = self.commands[:, 3]
        cmd_al = self.commands[:, 4]
        cmd_ar = self.commands[:, 5]
        cmd_active = np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03

        err_now = np.zeros((N, 18), dtype=np.float32)
        if hasattr(self, "tof_mem"):
            self.tof_mem.update_from_front_tof_rays(
                qpos[:, 0:3],
                qpos[:, 3:7],
                self.sim_time,
                rng=self.rng,
                add_noise=True,
                ray_dropout_prob=0.05,
                cadence_randomize=True,
            )
        if self.use_bamv3:
            _advance_bamv3_phase(self, warp_act, cmd_active, dt=0.02)
            err_now = _update_bamv3_track_err_hist(self, qpos[:, 7:25] + self.encoder_bias)

        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(cmd_norm > 0.03, (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_norm, 1e-4), 0.0)
        r_lin = np.where(
            cmd_norm > 0.03,
            3.8 * np.exp(-err_lin / 0.05) + 2.4 * np.exp(-err_lin / 0.018) + 6.5 * np.clip(v_proj, -0.20, 0.40),
            1.6 * np.exp(-err_lin / 0.02),
        )
        err_yaw = (wz_b - cmd_wz) ** 2
        r_yaw = 2.6 * np.exp(-err_yaw / 0.04) - 0.8 * np.minimum(err_yaw, 0.5)

        quad_mask = (self.task == "squeeze") & (0.5 * (cmd_al + cmd_ar) > 0.50)
        leg_walk_mask = np.where(
            quad_mask[:, None],
            np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float64),
            np.ones((1, 6), dtype=np.float64),
        )

        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.25)
        r_air = np.sum(
            np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.05), (clamped_air - 0.05) * 1.8 * leg_walk_mask, 0.0),
            axis=-1,
        )
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        rad_scale = self.action_scale / 1.15
        rad_scale_sq = rad_scale * rad_scale
        p_slip = -0.18 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_rate = -0.04 * rad_scale_sq * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.015 * rad_scale_sq * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_tau_budget = -0.15 * np.mean(np.maximum(0.0, np.abs(self.last_ctrl) - 2.25) ** 2, axis=-1)
        p_tau_l2 = -0.008 * np.mean(self.last_ctrl ** 2, axis=-1)
        p_power = -0.008 * np.mean(np.abs(self.last_ctrl * qvel[:, 6:24]), axis=-1)

        dx_prog = torso_x - self.prev_torso_x
        self.prev_torso_x = torso_x.copy()
        self.max_x_reached = np.maximum(self.max_x_reached, torso_x)

        if self.task == "squeeze":
            yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
            hw_arr = np.array([self.lane_meta[li]["half_w"] for li in self.env_lane])
            ch_arr = np.array([self.lane_meta[li]["ceil_h"] for li in self.env_lane])
            xs_arr = np.array([self.lane_meta[li]["x_start"] for li in self.env_lane])
            xe_arr = np.array([self.lane_meta[li]["x_end"] for li in self.env_lane])
            cxs_arr = np.array([self.lane_meta[li]["ceil_x_start"] for li in self.env_lane])
            cxe_arr = np.array([self.lane_meta[li]["ceil_x_end"] for li in self.env_lane])
            is_open_arr = np.array([self.lane_meta[li]["is_open"] for li in self.env_lane])

            in_tun = (~is_open_arr) & (torso_x >= xs_arr - 0.25) & (torso_x <= xe_arr + 0.22)
            under_roof = (~is_open_arr) & (torso_x >= cxs_arr - 0.20) & (torso_x <= cxe_arr + 0.20)
            r_prog = np.where(~is_open_arr, 28.0 * np.clip(dx_prog, -0.02, 0.03), 0.0)
            y_err = torso_y - yc_arr
            r_center = np.where(~is_open_arr, 1.4 * np.exp(-(y_err ** 2) / 0.0020) - 2.0 * np.abs(y_err), 0.0)

            dfx = foot_x - torso_x[:, None]
            dfy = foot_y - torso_y[:, None]
            foot_x_body = dfx * cy[:, None] + dfy * sy[:, None]
            foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])

            a = np.clip(0.5 * (cmd_al + cmd_ar), 0.0, 1.0)[:, None]
            c = np.clip(-cmd_bh / 0.04, 0.0, 1.0)[:, None]
            move_gate = np.where(cmd_norm > 0.03, 0.35 + 0.65 * np.clip(v_proj / np.maximum(cmd_norm, 0.12), 0.0, 1.0), 1.0)
            tgt_fx = (
                (1.0 - a) * (1.0 - c) * self._nom_x_open[None, :]
                + a * (1.0 - c) * self._nom_x_quad[None, :]
                + (1.0 - a) * c * self._nom_x_low[None, :]
                + a * c * self._nom_x_quad[None, :]
            )
            tgt_fy_abs = np.abs(
                (1.0 - a) * (1.0 - c) * self._nom_y_open[None, :]
                + a * (1.0 - c) * self._nom_y_quad[None, :]
                + (1.0 - a) * c * self._nom_y_low[None, :]
                + a * c * self._nom_y_quad[None, :]
            )
            foot_err_sq = (foot_y_body - tgt_fy_abs) ** 2 + 0.5 * (foot_x_body - tgt_fx) ** 2
            active_foot_w = np.where(quad_mask[:, None], np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]]), np.ones((1, 6)))
            mean_foot_err = np.sum(foot_err_sq * active_foot_w, axis=-1) / np.sum(active_foot_w, axis=-1)
            r_foot_tuck = move_gate * 1.6 * np.exp(-mean_foot_err / 0.0014)

            q_l2r2 = qpos[:, 13:19]
            err_l2r2 = np.mean((q_l2r2 - self._l2r2_tuck_q[None, :]) ** 2, axis=-1)
            r_mid_tuck = np.where(a[:, 0] > 0.40, move_gate * a[:, 0] * 2.4 * np.exp(-err_l2r2 / 0.35), 0.0)

            has_walls = (~is_open_arr) & (hw_arr < 0.5)
            max_lat_extent = np.maximum(
                np.max(np.abs(knee_y - yc_arr[:, None]) + 0.014, axis=-1),
                np.max(np.abs(foot_y - yc_arr[:, None]) + 0.011, axis=-1),
            )
            wall_excess = np.maximum(0.0, max_lat_extent - (hw_arr - 0.006))
            p_wall_hit = np.where(in_tun & has_walls, -12.0 * wall_excess, 0.0)

            has_ceil = (~is_open_arr) & (ch_arr < 0.5)
            target_h = (1.0 - a[:, 0]) * (1.0 - c[:, 0]) * 0.059 + a[:, 0] * (1.0 - c[:, 0]) * 0.056 + (1.0 - a[:, 0]) * c[:, 0] * 0.034 + a[:, 0] * c[:, 0] * 0.034
            r_height = move_gate * 1.3 * np.exp(-((torso_z - target_h) ** 2) / 0.00030)
            max_top_z = np.maximum(torso_z + 0.037, np.max(knee_z + 0.014, axis=-1))
            ceil_excess = np.maximum(0.0, max_top_z - (ch_arr - 0.004))
            p_ceil_hit = np.where(under_roof & has_ceil, -14.0 * ceil_excess, 0.0)

            r_upright = 1.5 * np.exp(-(gx ** 2 + gy ** 2) / 0.035)
            swing_pts = np.where(~contacts & (foot_z > 0.014) & (foot_z < 0.048), active_foot_w, 0.0)
            r_swing = 0.8 * (np.sum(swing_pts, axis=-1) / np.sum(active_foot_w, axis=-1)) * cmd_active

            tunnel_done = (~is_open_arr) & (torso_x >= 1.14) & (~self.ep_success)
            self.ep_success = self.ep_success | tunnel_done
            r_done_bonus = np.where(tunnel_done, 18.0, 0.0)

            rewards = (
                r_lin + r_yaw + r_air + r_prog + r_center + r_foot_tuck + r_mid_tuck
                + r_height + r_upright + r_swing + r_done_bonus
                + p_wall_hit + p_ceil_hit + p_slip + p_rate + p_jerk + p_tau_budget + p_tau_l2 + p_power
            ).astype(np.float32)

            fell = (torso_z < 0.022) | (gz > -0.45) | (~np.isfinite(torso_z)) | ((~is_open_arr) & (np.abs(y_err) > 0.40))
            timeout = (self.step_counts >= self.max_ep_steps) | ((~is_open_arr) & (torso_x >= 1.28))
            dones = fell | timeout
            self.last_terminated = fell.astype(np.float32)
            self.last_truncated = (timeout & (~fell)).astype(np.float32)
            rewards = np.where(fell, rewards - 8.0, rewards)
            self.last_vx_b = float(np.mean(vx_b))

        else:
            yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
            h1_arr = np.array([self.lane_meta[li]["h1"] for li in self.env_lane])
            h2_arr = np.array([self.lane_meta[li]["h2"] for li in self.env_lane])
            is_flat_arr = np.array([self.lane_meta[li]["is_flat"] for li in self.env_lane])
            is_t2_arr = np.array([self.lane_meta[li]["is_twotier"] for li in self.env_lane])
            edge2_arr = np.array([self.lane_meta[li]["edge2_x"] for li in self.env_lane])

            target_edge_x = np.where(is_t2_arr & (torso_x >= 0.45), edge2_arr, 0.30)
            target_wall_h = np.where(is_t2_arr & (torso_x >= 0.45), h2_arr, h1_arr)
            climbing = (~is_flat_arr) & (torso_x >= 0.02) & (torso_x <= target_edge_x + 0.30)

            r_prog = np.where(~is_flat_arr, 38.0 * np.clip(dx_prog, -0.02, 0.045), 0.0)
            y_err = torso_y - yc_arr
            r_align = np.where(~is_flat_arr, 1.2 * np.exp(-(y_err ** 2) / 0.02) + 1.0 * np.cos(yaw), 0.0)
            on_top = (~is_flat_arr) & (torso_x >= 0.62) & (torso_z >= h2_arr + 0.030) & (gz < -0.68)
            move_gate_w = np.clip(vx_b / 0.10, 0.10, 1.0)

            front_fz = foot_z[:, 0:2]
            front_fx = foot_x[:, 0:2]
            front_reached = (front_fx >= target_edge_x[:, None] - 0.01) & (front_fz >= target_wall_h[:, None] - 0.006)
            approaching_wall = (~is_flat_arr) & (~on_top) & (torso_x >= target_edge_x - 0.30) & (torso_x <= target_edge_x + 0.14)
            front_lift_err = np.mean((front_fz - (target_wall_h[:, None] + 0.010)) ** 2, axis=-1)
            r_front_reach = np.where(approaching_wall, move_gate_w * 2.4 * np.exp(-front_lift_err / 0.0025), 0.0)
            r_front_hook = np.where((~is_flat_arr) & (~on_top), move_gate_w * 1.30 * np.sum(front_reached, axis=-1), 0.0)

            mid_on = (foot_x[:, 2:4] >= target_edge_x[:, None] - 0.01) & (foot_z[:, 2:4] >= target_wall_h[:, None] - 0.008)
            rear_on = (foot_x[:, 4:6] >= target_edge_x[:, None] - 0.01) & (foot_z[:, 4:6] >= target_wall_h[:, None] - 0.008)
            r_follow = np.where(
                (~is_flat_arr) & (~on_top),
                move_gate_w * (1.4 * np.sum(mid_on, axis=-1) + 1.8 * np.sum(rear_on, axis=-1)),
                0.0,
            )

            # BAM v3 Foothold Edge-Gradient + Proprioceptive Snag Recovery + Phase-Warp shaping
            r_foothold_wc = np.zeros(N, dtype=np.float64)
            p_edge_wc = np.zeros(N, dtype=np.float64)
            r_snag_wc = np.zeros(N, dtype=np.float64)
            r_phase_wc = np.zeros(N, dtype=np.float64)
            if self.use_bamv3:
                edge_rough, _ = compute_foothold_edge_roughness(self.get_exact_terrain_z, foot_x, foot_y, delta=0.025)
                self.last_edge_rough = edge_rough.astype(np.float32)
                self.last_edge_foot_rate = float(np.mean(np.where(contacts, (edge_rough > 0.012).astype(np.float32), 0.0)))
                solid_top = contacts & (foot_x >= target_edge_x[:, None] + 0.020) & (edge_rough < 0.008)
                r_foothold_wc = np.where(~is_flat_arr, move_gate_w * 1.6 * np.mean(solid_top.astype(np.float64), axis=-1), 0.0)
                edge_pen = np.clip((edge_rough - 0.012) / 0.035, 0.0, 1.5)
                p_edge_wc = -1.6 * np.mean(np.where(contacts, edge_pen, 0.0), axis=-1) - 1.2 * np.mean(np.where(touchdown, edge_pen, 0.0), axis=-1)

                abs_err = np.abs(err_now)
                leg_err = np.maximum(abs_err[:, 1::3], abs_err[:, 2::3])
                leg_qvel = np.maximum(np.abs(qvel[:, 7:24:3]), np.abs(qvel[:, 8:24:3]))
                snag_wc = climbing[:, None] & (~contacts) & (leg_err > 0.26)
                snag_stall_wc = snag_wc & (leg_qvel < 0.45)
                self.last_snag_rate = float(np.mean(np.any(snag_stall_wc, axis=-1)))
                self.last_phase_warp_std = float(np.std(warp_act))
                r_snag_wc = (
                    1.1 * np.mean(np.where(snag_wc, np.clip(foot_vz / 0.25, 0.0, 1.0), 0.0), axis=-1)
                    - 0.9 * np.mean(np.where(snag_stall_wc, np.clip(leg_err, 0.0, 1.2), 0.0), axis=-1)
                )
                r_phase_wc = (
                    np.where(climbing & (~on_top), 0.35 * np.clip(-warp_act, 0.0, 1.0), -0.025 * (warp_act ** 2))
                    - 0.03 * ((warp_act - prev_warp) ** 2)
                )

            u_ramp = np.clip((torso_x - (target_edge_x - 0.16)) / 0.38, 0.0, 1.0)
            desired_z = np.where(is_flat_arr, 0.060, (1.0 - u_ramp) * 0.072 + u_ramp * (target_wall_h + 0.060))
            r_height = 2.6 * np.exp(-((torso_z - desired_z) ** 2) / 0.0012)

            r_on_top = np.where(on_top, 5.5 + 2.5 * np.clip(vx_b / 0.25, 0.0, 1.2), 0.0)
            r_orient = np.where(
                climbing & (~on_top),
                2.0 * np.exp(-(gy ** 2) / 0.04) + 0.8 * np.clip(-gx, 0.0, 0.70),
                2.4 * np.exp(-(gx ** 2 + gy ** 2) / 0.04),
            )

            mantle_done = (~is_flat_arr) & (torso_x >= 0.68) & (torso_z >= h2_arr + 0.035) & (gz < -0.72) & (~self.ep_success)
            self.ep_success = self.ep_success | mantle_done
            r_done_bonus = np.where(mantle_done, 35.0, 0.0)

            rewards = (
                r_lin + r_yaw + r_air + r_prog + r_align + r_front_reach + r_front_hook + r_follow
                + r_foothold_wc + r_snag_wc + r_phase_wc + p_edge_wc
                + r_height + r_orient + r_on_top + r_done_bonus
                + p_slip + p_rate + p_jerk + p_tau_budget + p_tau_l2 + p_power
            ).astype(np.float32)

            on_flat_floor = (torso_x < 0.24) | is_flat_arr
            fell = (
                (on_flat_floor & (torso_z < 0.018))
                | (torso_z < 0.015)
                | (gz > -0.25)
                | (~np.isfinite(torso_z))
                | ((~is_flat_arr) & (np.abs(y_err) > 0.52))
            )
            timeout = self.step_counts >= self.max_ep_steps
            dones = fell | timeout
            self.last_terminated = fell.astype(np.float32)
            self.last_truncated = (timeout & (~fell)).astype(np.float32)
            rewards = np.where(fell, rewards - 8.0, rewards)
            self.last_vx_b = float(np.mean(vx_b))

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            for ei in done_ids:
                li = self.env_lane[ei]
                is_trivial = self.lane_meta[li].get("is_open", False) or self.lane_meta[li].get("is_flat", False)
                if not is_trivial:
                    ok = bool(self.ep_success[ei])
                    self._recent_outcomes.append(1.0 if ok else 0.0)
                    if ok:
                        self.curriculum_level[ei] = min(4, int(self.curriculum_level[ei]) + 1)
                    elif self.max_x_reached[ei] < 0.45:
                        self.curriculum_level[ei] = max(0, int(self.curriculum_level[ei]) - 1)
            if len(self._recent_outcomes) > 256:
                self._recent_outcomes = self._recent_outcomes[-256:]
            if self._recent_outcomes:
                self.last_pass_rate = float(np.mean(self._recent_outcomes))
            self.last_mean_level = float(np.mean(self.curriculum_level))
            self.reset_envs(done_ids, randomize=True)

        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


def warmstart_from_policy(
    model: ParkourActorCritic,
    actor_rms: RunningMeanStd,
    src_path: Path,
    expected_action_scale: float,
    device: torch.device,
) -> float:
    """Loads learned Parkour actor weights & RunningMeanStd directly from a verified JSON artifact."""
    art = json.loads(src_path.read_text(encoding="utf-8"))
    src_scale = float(art["manifest"]["action_spec"]["scale"])
    if abs(src_scale - expected_action_scale) > 1e-4:
        raise ValueError(f"{src_path.name} scale {src_scale} != expected {expected_action_scale}")
    w = art["weights"]
    sd = model.actor_net.state_dict()
    sd["0.weight"].copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device))
    sd["0.bias"].copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device))
    sd["2.weight"].copy_(torch.tensor(w["layer_1_w"], dtype=torch.float32, device=device))
    sd["2.bias"].copy_(torch.tensor(w["layer_1_b"], dtype=torch.float32, device=device))
    sd["4.weight"].copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device))
    sd["4.bias"].copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device))

    norm = art["manifest"]["normalizer"]
    actor_rms.mean = np.array(norm["mean"], dtype=np.float64)
    actor_rms.var = np.maximum(np.array(norm["var"], dtype=np.float64), 1e-6)
    actor_rms.count = 1_000_000.0
    print(f"  [WARM-START] Direct load {src_path.name} (scale={src_scale:.2f})", flush=True)
    return src_scale


def load_policy_infer(policy_path: Path):
    art = json.loads(policy_path.read_text(encoding="utf-8"))
    norm = art["manifest"]["normalizer"]
    mean = np.array(norm["mean"], dtype=np.float64)
    inv_std = 1.0 / np.sqrt(np.array(norm["var"], dtype=np.float64) + float(norm.get("eps", 1e-8)))
    scale = float(art["manifest"]["action_spec"]["scale"])
    W0, b0 = np.array(art["weights"]["layer_0_w"]), np.array(art["weights"]["layer_0_b"])
    W1, b1 = np.array(art["weights"]["layer_1_w"]), np.array(art["weights"]["layer_1_b"])
    W2, b2 = np.array(art["weights"]["layer_2_w"]), np.array(art["weights"]["layer_2_b"])

    def infer(obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - mean) * inv_std, -5.0, 5.0)
        x = x @ W0.T + b0
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        x = x @ W1.T + b1
        x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        return np.clip(x @ W2.T + b2, -1.0, 1.0)

    return infer, scale


def run_eval_bamv2(
    task: str,
    policy_path: Path,
    delay_steps: int = 1,
    episodes: int = 50,
    tag: str = "BAMv2",
) -> Dict[str, Any]:
    """Deterministic multi-lane benchmark under nominal WiredWhite STS3215 BAM v2 + delay (+ real -15deg ToF for wallclimb)."""
    infer, scale, in_dim, out_dim = load_policy_infer_meta(policy_path)
    use_v3 = (task == "wallclimb") or (in_dim >= BAMV3_ACTOR_DIM)
    env = BatchedParkourBamV2Env(task=task, num_envs=episodes, num_threads=16, seed=919, use_bamv3=use_v3)
    env.action_scale = scale
    env.randomize_model_dynamics(False)

    lanes_to_test = [2, 3, 4, 5, 6] if task == "wallclimb" else [2, 3, 4, 5]
    summary: Dict[str, Any] = {}
    delay_ms = delay_steps * 20

    for li in lanes_to_test:
        lane_name = env.lane_meta[li]["name"]
        env.reset_envs(np.arange(episodes), randomize=False, fixed_lane=li)
        env.action_delay_steps[:] = delay_steps
        for ei in range(episodes):
            env.states[ei, 2] += (ei % 5 - 2) * 0.008
        env.prev_torso_x[:] = env.states[:, 1]
        env.max_x_reached[:] = env.states[:, 1]
        env.tof_mem.reset_envs(
            np.arange(episodes),
            env.states[:, 1],
            env.states[:, 2],
            env.sim_time,
            seed_support_z=env.get_terrain_z(env.states[:, 1], env.states[:, 2]),
        )
        env.tof_mem.update_from_front_tof_rays(
            env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
            rng=env.rng, add_noise=False, cadence_randomize=False,
        )
        env.ep_success[:] = False
        if use_v3:
            _reset_bamv3_proprio_phase(env, np.arange(episodes))
        if hasattr(env, "tof_mem"):
            env.tof_mem.reset_envs(
                np.arange(episodes),
                env.states[:, 1],
                env.states[:, 2],
                env.sim_time,
                seed_support_z=(env.get_exact_terrain_z if use_v3 else env.get_terrain_z)(env.states[:, 1], env.states[:, 2]),
            )
            env.tof_mem.update_from_front_tof_rays(
                env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
                rng=env.rng, add_noise=False, cadence_randomize=False,
            )

        peak_tau = 0.0
        min_veff = 12.0
        mean_tau_list: List[float] = []
        vx_list: List[float] = []
        edge_list: List[float] = []
        warp_list: List[float] = []
        active = np.ones(episodes, dtype=bool)
        succeeded = np.zeros(episodes, dtype=bool)
        obs, _ = env.get_observations(add_noise=False)

        steps_eval = 340 if task == "squeeze" else 400
        for _ in range(steps_eval):
            act_full = infer(obs).astype(np.float64)
            act = act_full[:, :18]
            warp_act = act_full[:, 18] if (use_v3 and act_full.shape[1] >= 19) else np.zeros(episodes, dtype=np.float64)
            cmd_pd_now = env.default_pose[None, :] + act * env.action_scale

            env.action_buf[:, 1:, :] = env.action_buf[:, :-1, :]
            env.action_buf[:, 0, :] = act
            delayed_act = env.action_buf[np.arange(episodes), delay_steps]
            pd_targets = env.default_pose[None, :] + delayed_act * env.action_scale

            sens_last, step_peak, step_mean, step_veff = env._step_physics_bamv2(pd_targets, active_mask=active)
            if use_v3:
                env.prev_cmd_pd_target = cmd_pd_now
                env.has_prev_cmd_pd_target[:] = True

            env.sim_time += 0.02
            env.prev_actions = act.astype(np.float32)
            env.update_dynamic_commands()
            env.tof_mem.update_from_front_tof_rays(
                env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
                rng=env.rng, add_noise=False, cadence_randomize=False,
            )

            qpos = env.states[:, 1:26]
            qvel = env.states[:, 26:50]
            if use_v3:
                cmd_active = np.maximum(np.maximum(np.abs(env.commands[:, 0]), np.abs(env.commands[:, 1])), np.abs(env.commands[:, 2])) > 0.03
                _advance_bamv3_phase(env, warp_act, cmd_active, dt=0.02)
                _update_bamv3_track_err_hist(env, qpos[:, 7:25])
            if hasattr(env, "tof_mem"):
                env.tof_mem.update_from_front_tof_rays(
                    qpos[:, 0:3], qpos[:, 3:7], env.sim_time,
                    rng=env.rng, add_noise=False, cadence_randomize=False,
                )

            w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
            gz = -(w * w - x * x - y * y + z * z)
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            vx_b = qvel[:, 0] * np.cos(yaw) + qvel[:, 1] * np.sin(yaw)
            if np.any(active):
                peak_tau = max(peak_tau, step_peak)
                min_veff = min(min_veff, step_veff)
                mean_tau_list.append(step_mean)
                vx_list.append(float(np.mean(vx_b[active])))
                if use_v3:
                    fx = sens_last[:, 0:18:3]
                    fy = sens_last[:, 1:18:3]
                    fz = sens_last[:, 2:18:3]
                    fgz = env.get_exact_terrain_z(fx, fy)
                    fcon = fz < (fgz + 0.017)
                    er, _ = compute_foothold_edge_roughness(env.get_exact_terrain_z, fx, fy, delta=0.025)
                    con_a = fcon[active]
                    if np.any(con_a):
                        edge_list.append(float(np.mean((er[active][con_a] > 0.012).astype(np.float64))))
                    warp_list.append(float(np.mean(np.abs(warp_act[active]))))

            if task == "squeeze":
                done_now = (qpos[:, 0] >= 1.14) & (gz < -0.60)
                fell_now = (qpos[:, 2] < 0.020) | (gz > -0.45)
            else:
                h_tgt = env.lane_meta[li]["h2"]
                done_now = (qpos[:, 0] >= 0.68) & (qpos[:, 2] >= h_tgt + 0.032) & (gz < -0.65)
                fell_now = (gz > -0.25) | (qpos[:, 2] < 0.015)

            succeeded |= active & done_now
            active &= ~(done_now | fell_now)
            if not np.any(active):
                break
            obs, _ = env.get_observations(add_noise=False)

        pass_pct = 100.0 * float(np.mean(succeeded))
        m_tau = float(np.mean(mean_tau_list)) if mean_tau_list else 0.0
        m_vx = float(np.mean(vx_list)) if vx_list else 0.0
        edge_pct = (float(np.mean(edge_list)) * 100.0) if edge_list else 0.0
        m_warp = float(np.mean(warp_list)) if warp_list else 0.0
        extra_str = f" | EdgeFoot={edge_pct:4.1f}% | Warp={m_warp:.2f}" if use_v3 else ""
        print(
            f"  [EVAL {tag}@{delay_ms}ms ({in_dim}D->{out_dim}D) | {task.upper()} | {lane_name}] "
            f"Pass={pass_pct:5.1f}% ({int(np.sum(succeeded))}/{episodes}) "
            f"| PeakTau={peak_tau:.3f} Nm | MeanTau={m_tau:.3f} Nm | MinV={min_veff:.2f}V | Vx={m_vx:+.2f} m/s{extra_str}",
            flush=True,
        )
        summary[lane_name] = {
            "pass_pct": pass_pct,
            "edge_foot_pct": edge_pct,
            "mean_abs_warp": m_warp,
            "peak_tau": peak_tau,
            "mean_tau": m_tau,
            "min_v_eff": min_veff,
            "mean_vx": m_vx,
        }
    return summary


def mean_pass_rate(eval_summary: Dict[str, Any]) -> float:
    vals = [float(v["pass_pct"]) for v in eval_summary.values()]
    return float(np.mean(vals)) if vals else 0.0


def evaluate_ab_suite(task: str, base_path: Path, new_path: Path | None, episodes: int) -> Dict[str, Any]:
    print(f"\n--- A/B Evaluation [{task.upper()}] ({episodes} eps/lane) ---", flush=True)
    res: Dict[str, Any] = {}
    _, _, base_in, _ = load_policy_infer_meta(base_path)
    if base_in == 132 and task != "wallclimb":
        res["baseline_legacy_0ms"] = run_eval_only(task, base_path, episodes=episodes)
    res["baseline_bamv2_20ms"] = run_eval_bamv2(task, base_path, delay_steps=1, episodes=episodes, tag="BASE_132D")
    res["baseline_bamv2_40ms"] = run_eval_bamv2(task, base_path, delay_steps=2, episodes=episodes, tag="BASE_132D")
    if new_path and new_path.exists():
        _, _, new_in, _ = load_policy_infer_meta(new_path)
        res["trained_bamv2_20ms"] = run_eval_bamv2(task, new_path, delay_steps=1, episodes=episodes, tag="NEW_BAMv3" if new_in >= BAMV3_ACTOR_DIM else "NEW_BAMv2")
        res["trained_bamv2_40ms"] = run_eval_bamv2(task, new_path, delay_steps=2, episodes=episodes, tag="NEW_BAMv3" if new_in >= BAMV3_ACTOR_DIM else "NEW_BAMv2")
        if new_in == 132:
            res["trained_legacy_0ms"] = run_eval_only(task, new_path, episodes=episodes)
    return res


def train_bamv2(
    task: str,
    total_steps: int,
    seed: int = 808,
    episodes_eval: int = 50,
    resume_bamv2: bool = False,
) -> Dict[str, Any]:
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 64
    steps_per_update = num_envs * rollout_steps
    num_updates = max(8, total_steps // steps_per_update)
    critic_warmup_updates = 5

    use_v3 = task == "wallclimb"
    actor_dim = BAMV3_ACTOR_DIM if use_v3 else 132
    critic_dim = (BAMV3_ACTOR_DIM + 27) if use_v3 else 153
    act_dim = BAMV3_ACT_DIM if use_v3 else 18

    base_path = CAD_ASSETS_DIR / f"policy_{task}_test.json"
    if not base_path.exists():
        raise FileNotFoundError(f"Base policy not found: {base_path}")

    slot = f"{task}_bamv2_test"
    out_paths = [
        CAD_ASSETS_DIR / f"policy_{slot}.json",
        ARTIFACTS_DIR / f"policy_{slot}.json",
    ]
    backup_132 = ARTIFACTS_DIR / "backups_bamv2_132d" / f"policy_{task}_bamv2_132d_baseline.json"
    if use_v3 and out_paths[0].exists() and not backup_132.exists():
        try:
            old_art = json.loads(out_paths[0].read_text(encoding="utf-8"))
            if len(old_art["manifest"]["normalizer"]["mean"]) == 132:
                backup_132.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_paths[0], backup_132)
        except Exception:
            pass

    warmstart_path = out_paths[0] if ((resume_bamv2 or use_v3) and out_paths[0].exists()) else base_path
    ab_baseline_path = backup_132 if (use_v3 and backup_132.exists()) else base_path
    stage1_backup = ARTIFACTS_DIR / f"policy_{slot}_stage1_backup.json"
    stage1_baseline_mean: float | None = None
    if resume_bamv2 and out_paths[0].exists():
        stage1_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_paths[0], stage1_backup)
        report_path = ARTIFACTS_DIR / "bamv2_sim2real_report.json"
        if report_path.exists():
            try:
                prev_task_rep = json.loads(report_path.read_text(encoding="utf-8")).get("tasks", {}).get(task, {})
                if "trained_bamv2_20ms" in prev_task_rep and "trained_bamv2_40ms" in prev_task_rep:
                    stage1_baseline_mean = 0.5 * (
                        mean_pass_rate(prev_task_rep["trained_bamv2_20ms"])
                        + mean_pass_rate(prev_task_rep["trained_bamv2_40ms"])
                    )
            except Exception:
                stage1_baseline_mean = None
        if stage1_baseline_mean is None:
            s1_20 = run_eval_bamv2(task, stage1_backup, delay_steps=1, episodes=episodes_eval, tag="S1_BAK")
            s1_40 = run_eval_bamv2(task, stage1_backup, delay_steps=2, episodes=episodes_eval, tag="S1_BAK")
            stage1_baseline_mean = 0.5 * (mean_pass_rate(s1_20) + mean_pass_rate(s1_40))
        print(f"  [STAGE 1 BACKUP] Saved {stage1_backup} (mean pass={stage1_baseline_mean:.1f}%)", flush=True)

    desc = (
        f"1:1 CAD Hexapod Sim2Real BAM v3 ({task}) [Real -15deg ToF RollingMem + SnagErrHist(54D) + EdgeGrad + PhaseWarp(19D)]"
        if use_v3
        else f"1:1 CAD Hexapod Sim2Real BAM v2 ({task}) [kt=1.09,R=4.44,ke=1.85,Stribeck+20-40msDelay+MassDR]"
    )

    print("=" * 96, flush=True)
    print(
        f"  SIM-TO-REAL {'BAM v3' if use_v3 else 'BAM v2'} FINE-TUNE [{task.upper()}] | {actor_dim}D->{act_dim}D | Device={device} | Steps={num_updates * steps_per_update:,} "
        f"| Stage={'2 (Resume)' if resume_bamv2 else '1'}",
        flush=True,
    )
    print(f"  Warm-Start Source : {warmstart_path}", flush=True)
    print(f"  A/B Baseline Ref  : {ab_baseline_path}", flush=True)
    print(f"  Isolated Output   : {out_paths[0]}", flush=True)
    print("=" * 96, flush=True)

    env = BatchedParkourBamV2Env(task=task, num_envs=num_envs, num_threads=20, seed=seed, use_bamv3=use_v3)
    model = ParkourActorCritic(actor_dim=actor_dim, critic_dim=critic_dim, act_dim=act_dim, action_scale=env.action_scale).to(device)
    actor_rms = RunningMeanStd(shape=(actor_dim,))
    critic_rms = RunningMeanStd(shape=(critic_dim,))

    if use_v3:
        warmstart_expand_policy(model, actor_rms, warmstart_path, env.action_scale, device)
    else:
        warmstart_from_policy(model, actor_rms, warmstart_path, env.action_scale, device)
    shift = math.log(1.15 / max(1e-3, env.action_scale))
    model.logstd_max = (-1.25 if use_v3 else -1.45 + shift)
    with torch.no_grad():
        model.actor_logstd.data.fill_((-2.00 if resume_bamv2 else -1.85) + shift)
        if use_v3:
            model.actor_logstd.data[0, 18] = -1.35

    if resume_bamv2:
        env.stage2_focus = True
        env.curriculum_level[:] = 2 if task == "squeeze" else 1
    else:
        env.curriculum_level[:] = (np.arange(num_envs, dtype=np.int32) % 3) if use_v3 else 0
    env._recent_outcomes.clear()
    env.randomize_model_dynamics(True)
    env.reset_envs(np.arange(num_envs), randomize=True)

    rad_scale = env.action_scale / 1.15
    rad_scale_sq = rad_scale * rad_scale
    lr_actor_base = (3.8e-4 if resume_bamv2 else 5.0e-4) / rad_scale
    lr_critic_base = 7.5e-4 if resume_bamv2 else 9.0e-4
    optimizer = optim.Adam(
        [
            {"params": list(model.actor_net.parameters()) + [model.actor_logstd], "lr": lr_actor_base, "base_lr": lr_actor_base},
            {"params": list(model.critic_net.parameters()), "lr": lr_critic_base, "base_lr": lr_critic_base},
        ],
        eps=1e-5,
    )
    critic_opt = optim.Adam(model.critic_net.parameters(), lr=1.2e-3, eps=1e-5)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)
    act_swap_idx_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long, device=device)
    act_mirror_signs_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_score = -1e9
    t0 = time.time()

    total_loop = critic_warmup_updates + num_updates
    for upd in range(1, total_loop + 1):
        is_warmup = upd <= critic_warmup_updates
        ppo_upd = max(1, upd - critic_warmup_updates)
        frac = 1.0 - (ppo_upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * max(0.20, frac)

        env.randomize_model_dynamics(True)

        ro_a = torch.zeros((rollout_steps, num_envs, actor_dim), dtype=torch.float32, device=device)
        ro_a_raw = np.empty((rollout_steps, num_envs, actor_dim), dtype=np.float32)
        ro_c = torch.zeros((rollout_steps, num_envs, critic_dim), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, act_dim), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_trunc = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            critic_rms.update(cur_c_obs)
            ro_a_raw[step] = cur_a_obs
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy())
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            ro_trunc[step] = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        if not is_warmup:
            global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                r_t = ro_rew[t] + 0.99 * ro_val[t] * ro_trunc[t]
                delta = r_t + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, actor_dim)
        b_c = ro_c.reshape(-1, critic_dim)
        b_act = ro_act.reshape(-1, act_dim)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                if is_warmup:
                    v_pred = model.get_value(b_c[mb]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    critic_opt.step()
                else:
                    _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                    ratio = (new_lp - b_lp[mb]).exp()
                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    if use_v3:
                        sym_loss = compute_bamv3_mirror_loss(
                            model, b_a[mb], obs_mean_t, obs_std_t,
                            swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t,
                        )
                    else:
                        sym_loss = compute_cad_mirror_loss(model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t)
                    loss = pg_loss + 0.5 * v_loss - 0.0012 * ent.mean() + 3.5 * rad_scale_sq * sym_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    optimizer.step()

        if not is_warmup:
            actor_rms.update(ro_a_raw.reshape(-1, actor_dim))

        mean_rew = float(ro_rew.mean().item())
        sps = int(max(1, global_steps) / max(time.time() - t0, 1e-3))
        if is_warmup:
            print(
                f"  [Critic Warmup {upd}/{critic_warmup_updates}] Rew={mean_rew:+.3f} "
                f"| Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | MinV={env.last_v_eff_min:.2f}V",
                flush=True,
            )
        else:
            if ppo_upd % 3 == 0 or ppo_upd == num_updates:
                v3_str = f"| Edge={env.last_edge_foot_rate*100:4.1f}% | WarpStd={env.last_phase_warp_std:.2f} " if use_v3 else ""
                print(
                    f"  Upd {ppo_upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} "
                    f"| Pass={env.last_pass_rate*100:4.0f}% (Lvl={env.last_mean_level:.2f}) "
                    f"| Vx={env.last_vx_b:+.2f} {v3_str}| Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | {sps:,} sps",
                    flush=True,
                )
            score = mean_rew + 6.0 * env.last_pass_rate + 1.5 * env.last_mean_level
            min_upd = 6 if resume_bamv2 else 8
            if score > best_score and ppo_upd >= min_upd:
                best_score = score
                if use_v3:
                    export_bamv3_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)
                else:
                    export_parkour_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)

    if best_score <= -1e8:
        if use_v3:
            export_bamv3_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)
        else:
            export_parkour_policy(model, actor_rms, out_paths, global_steps, slot, desc, env.action_scale)

    elapsed = time.time() - t0
    print(f"  [DONE {'BAMv3' if use_v3 else 'BAMv2'}] {task.upper()} exported in {elapsed:.1f}s -> {out_paths[0]}", flush=True)
    ab_res = evaluate_ab_suite(task, ab_baseline_path, out_paths[0], episodes=episodes_eval)
    if resume_bamv2 and stage1_backup.exists() and stage1_baseline_mean is not None:
        stage2_mean = 0.5 * (
            mean_pass_rate(ab_res["trained_bamv2_20ms"]) + mean_pass_rate(ab_res["trained_bamv2_40ms"])
        )
        if stage2_mean < stage1_baseline_mean:
            print(
                f"  [ROLLBACK GUARD] Stage 2 ({stage2_mean:.1f}%) < Stage 1 ({stage1_baseline_mean:.1f}%). "
                f"Restoring Stage 1 backup -> {out_paths[0]}",
                flush=True,
            )
            for op in out_paths:
                op.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stage1_backup, op)
            ab_res = evaluate_ab_suite(task, ab_baseline_path, out_paths[0], episodes=episodes_eval)
            ab_res["kept_stage"] = "stage1_backup"
        else:
            ab_res["kept_stage"] = "stage2"
    ab_res["train_time_sec"] = round(elapsed, 2)
    ab_res["total_steps"] = global_steps
    ab_res["output_path"] = str(out_paths[0])
    return ab_res


def build_descent_rollout_model(xml_path: Path) -> Tuple[mujoco.MjModel, List[Dict[str, Any]]]:
    """Builds 6-lane multi-height rubble-slope & cliff descent arena for BAM v2 training."""
    xml_text = xml_path.read_text(encoding="utf-8")
    lane_defs = [
        ("flat", 0.00, 0.80, True),
        ("drop_65mm", 0.065, 0.80, False),
        ("drop_95mm", 0.095, 0.80, False),
        ("drop_135mm", 0.135, 0.80, False),
        ("rubble_cascade_18cm", 0.180, 1.48, False),
        ("mountain_scree_24cm", 0.240, 1.78, False),
    ]
    lane_meta: List[Dict[str, Any]] = []
    geom_lines: List[str] = []

    def add_box(name: str, cx: float, cy: float, hx: float, hy: float, h_top: float, roll: float = 0.0, pitch: float = 0.0, rgba: str = "0.46 0.48 0.54 1") -> None:
        hz = h_top * 0.5
        eul = f' euler="{roll:.4f} {pitch:.4f} 0"' if (abs(roll) > 1e-4 or abs(pitch) > 1e-4) else ""
        geom_lines.append(
            f'    <geom name="ledge_desc_{name}" type="box" pos="{cx:.3f} {cy:.3f} {hz:.4f}" '
            f'size="{hx:.3f} {hy:.3f} {hz:.4f}"{eul} contype="1" conaffinity="1" '
            f'friction="1.35 0.02 0.004" rgba="{rgba}"/>'
        )

    for idx, (name, h_start, x_end, is_flat) in enumerate(lane_defs):
        yc = float(idx * 3.0)
        lane_meta.append({"name": name, "y_center": yc, "h_start": h_start, "x_end": x_end, "is_flat": is_flat})
        if is_flat:
            continue
        if name in ("drop_65mm", "drop_95mm", "drop_135mm"):
            add_box(f"{name}_top", -0.05, yc, 0.40, 0.65, h_start)
        elif name == "rubble_cascade_18cm":
            add_box("cas_t1", -0.075, yc, 0.375, 0.65, 0.180, rgba="0.48 0.50 0.56 1")
            add_box("cas_t2", 0.510, yc, 0.210, 0.62, 0.120, roll=0.05, rgba="0.44 0.46 0.52 1")
            add_box("cas_t3", 0.930, yc, 0.210, 0.62, 0.058, roll=-0.05, rgba="0.40 0.42 0.48 1")
        else:
            # 24 cm enkaz mountain cascade with tilted and staggered left/right ledges
            add_box("mnt_summit", -0.085, yc, 0.365, 0.68, 0.240, rgba="0.50 0.52 0.58 1")
            add_box("mnt_t2", 0.480, yc, 0.200, 0.64, 0.175, roll=0.055, rgba="0.46 0.48 0.54 1")
            add_box("mnt_t3l", 0.880, yc + 0.19, 0.200, 0.28, 0.115, roll=-0.04, pitch=0.03, rgba="0.42 0.44 0.50 1")
            add_box("mnt_t3r", 0.880, yc - 0.19, 0.200, 0.28, 0.098, roll=0.04, pitch=-0.02, rgba="0.40 0.42 0.48 1")
            add_box("mnt_t4", 1.280, yc, 0.200, 0.64, 0.052, roll=-0.045, rgba="0.38 0.40 0.45 1")

    xml_text = xml_text.replace("</worldbody>", "\n".join(geom_lines) + "\n  </worldbody>")
    sensor_block = """
  <sensor>
    <framepos name="L1_pos" objtype="geom" objname="L1_foot"/>
    <framepos name="R1_pos" objtype="geom" objname="R1_foot"/>
    <framepos name="L2_pos" objtype="geom" objname="L2_foot"/>
    <framepos name="R2_pos" objtype="geom" objname="R2_foot"/>
    <framepos name="L3_pos" objtype="geom" objname="L3_foot"/>
    <framepos name="R3_pos" objtype="geom" objname="R3_foot"/>
    <framelinvel name="L1_vel" objtype="geom" objname="L1_foot"/>
    <framelinvel name="R1_vel" objtype="geom" objname="R1_foot"/>
    <framelinvel name="L2_vel" objtype="geom" objname="L2_foot"/>
    <framelinvel name="R2_vel" objtype="geom" objname="R2_foot"/>
    <framelinvel name="L3_vel" objtype="geom" objname="L3_foot"/>
    <framelinvel name="R3_vel" objtype="geom" objname="R3_foot"/>
    <framepos name="L1_knee_pos" objtype="body" objname="L1_knee_link"/>
    <framepos name="R1_knee_pos" objtype="body" objname="R1_knee_link"/>
    <framepos name="L2_knee_pos" objtype="body" objname="L2_knee_link"/>
    <framepos name="R2_knee_pos" objtype="body" objname="R2_knee_link"/>
    <framepos name="L3_knee_pos" objtype="body" objname="L3_knee_link"/>
    <framepos name="R3_knee_pos" objtype="body" objname="R3_knee_link"/>
  </sensor>
</mujoco>"""
    xml_text = xml_text.replace("</mujoco>", sensor_block)
    return mujoco.MjModel.from_xml_string(xml_text), lane_meta


class BatchedDescentBamV2Env:
    """BAM v2 minimum-damage descent & rubble mountain-slope specialist environment."""

    def __init__(self, num_envs: int = 512, num_threads: int = 20, seed: int = 808):
        self.task = "descent"
        self.num_envs = num_envs
        self.num_threads = num_threads
        self.robot_spec = load_robot_spec(DEFAULT_YAML)
        self.num_dof = 18
        self.action_scale = ACTION_SCALE_DESCENT

        self.model, self.lane_meta = build_descent_rollout_model(DEFAULT_XML)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)
        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)

        slabs_list = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if not gname.startswith("ledge_desc_"):
                continue
            gx, gy, gz_pos = self.model.geom_pos[gid]
            hx, hy, hz = self.model.geom_size[gid]
            qw, qx, qy, qz = self.model.geom_quat[gid]
            sinr = 2.0 * (qw * qx + qy * qz)
            cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
            roll_g = math.atan2(sinr, cosr)
            sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
            pitch_g = math.asin(sinp)
            slabs_list.append([gx, gy, hx, hy, max(0.0, gz_pos + hz), roll_g, pitch_g])
        self.floor_slabs = np.array(slabs_list, dtype=np.float64) if slabs_list else np.zeros((0, 7), dtype=np.float64)

        grid_x, grid_y = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = grid_x.reshape(-1)
        self.grid_local_y = grid_y.reshape(-1)
        self.rng = np.random.default_rng(seed + 31)

        self.states = np.zeros((num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(num_envs, dtype=np.float64)
        self.step_counts = np.zeros(num_envs, dtype=np.int32)
        self.max_ep_steps = 460

        self.env_lane = np.zeros(num_envs, dtype=np.int32)
        self.curriculum_level = np.ones(num_envs, dtype=np.int32)
        self.commands = np.zeros((num_envs, 7), dtype=np.float32)
        self.prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.prev_prev_actions = np.zeros((num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((num_envs, 6), dtype=bool)

        self.prev_torso_x = np.zeros(num_envs, dtype=np.float64)
        self.max_x_reached = np.zeros(num_envs, dtype=np.float64)
        self.ep_success = np.zeros(num_envs, dtype=bool)
        self.ep_max_drop_vz = np.zeros(num_envs, dtype=np.float64)
        self.ep_belly_scrapes = np.zeros(num_envs, dtype=np.int32)

        self.vin_nom = np.full(num_envs, 12.0, dtype=np.float64)
        self.kp_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((num_envs, 18), dtype=np.float64)
        _init_bamv2_state(self, num_envs)

        self.last_vx_b = 0.0
        self.last_pass_rate = 0.0
        self.last_mean_level = 1.0
        self.last_mean_shock_vz = 0.0
        self._recent_outcomes: List[float] = []

        self.torso_body_id = 1 if self.model.nbody > 1 else 0
        self.nominal_body_mass = float(self.model.body_mass[self.torso_body_id])
        self.nominal_floor_friction = self.model.geom_friction[0].copy()
        self.tof_mem = BatchedTofElevationMemory(num_envs=num_envs, boxes=self.floor_slabs[:, :5], mem_n=128)
        self.reset_envs(np.arange(num_envs), randomize=True)

    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        z_out = np.zeros_like(x, dtype=np.float64)
        for cx, cy, hx, hy, top_z, roll_g, pitch_g in self.floor_slabs:
            dx = x - cx
            dy = y - cy
            inside = (np.abs(dx) <= hx + 0.015) & (np.abs(dy) <= hy + 0.015)
            local_z = top_z + math.tan(roll_g) * dy - math.tan(pitch_g) * dx
            z_out = np.where(inside, np.maximum(z_out, np.maximum(0.0, local_z)), z_out)
        return z_out

    def _pick_lane_for_level(self, lvl: int) -> int:
        # Lanes: 0=flat, 1=drop_65mm, 2=drop_95mm, 3=drop_135mm, 4=rubble_cascade_18cm, 5=mountain_scree_24cm
        if lvl <= 0:
            return int(self.rng.choice([0, 1, 2], p=[0.10, 0.45, 0.45]))
        if lvl == 1:
            return int(self.rng.choice([1, 2, 3, 4], p=[0.20, 0.35, 0.25, 0.20]))
        return int(self.rng.choice([2, 3, 4, 5], p=[0.20, 0.25, 0.30, 0.25]))

    def update_dynamic_commands(self, env_ids: np.ndarray | None = None) -> None:
        ids = np.arange(self.num_envs) if env_ids is None else env_ids
        if len(ids) == 0:
            return
        for ei in ids:
            qw, qx, qy, qz = self.states[ei, 4:8]
            yaw_now = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            self.commands[ei, 0] = 0.28
            self.commands[ei, 1] = 0.0
            self.commands[ei, 2] = float(np.clip(-1.8 * yaw_now, -0.80, 0.80))
            self.commands[ei, 3] = 0.0
            self.commands[ei, 4] = 0.0
            self.commands[ei, 5] = 0.0
            self.commands[ei, 6] = 0.0

    def reset_envs(self, env_ids: np.ndarray, randomize: bool = True, fixed_lane: int | None = None) -> None:
        n = len(env_ids)
        if n == 0:
            return
        st = np.zeros((n, self.state_size), dtype=np.float64)
        for k, ei in enumerate(env_ids):
            li = fixed_lane if fixed_lane is not None else self._pick_lane_for_level(int(self.curriculum_level[ei]))
            self.env_lane[ei] = li
            lane = self.lane_meta[li]
            yc = lane["y_center"]
            sx = float(self.rng.uniform(0.02, 0.20)) if randomize else 0.08
            sy = yc + (float(self.rng.uniform(-0.10, 0.10)) if randomize else 0.0)
            syaw = float(self.rng.uniform(-0.22, 0.22)) if randomize else 0.0
            sz = lane["h_start"] + 0.062
            st[k, 1] = sx
            st[k, 2] = sy
            st[k, 3] = sz
            st[k, 4:8] = euler_to_quat(np.array(0.0), np.array(0.0), np.array(syaw))
            noise_q = self.rng.uniform(-0.03, 0.03, size=18) if randomize else 0.0
            st[k, 8:26] = self.default_pose + noise_q

        self.states[env_ids] = st
        self.sim_time[env_ids] = self.rng.uniform(0.0, 0.54, size=n) if randomize else 0.0
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True
        self.prev_torso_x[env_ids] = st[:, 1]
        self.max_x_reached[env_ids] = st[:, 1]
        self.ep_success[env_ids] = False
        self.ep_max_drop_vz[env_ids] = 0.0
        self.ep_belly_scrapes[env_ids] = 0
        _randomize_bamv2_params(self, env_ids, randomize)
        self.update_dynamic_commands(env_ids)
        if hasattr(self, "tof_mem"):
            tx = self.states[env_ids, 1]
            ty = self.states[env_ids, 2]
            seed_z = self.get_terrain_z(tx, ty)
            self.tof_mem.reset_envs(env_ids, tx, ty, self.sim_time[env_ids], seed_support_z=seed_z)
            self.tof_mem.update_from_front_tof_rays(
                self.states[:, 1:4], self.states[:, 4:8], self.sim_time,
                rng=self.rng, add_noise=randomize, cadence_randomize=False, env_ids=env_ids,
            )

    def randomize_model_dynamics(self, enable: bool) -> None:
        _randomize_model_dynamics_common(self, enable)

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        N = self.num_envs
        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)

        vx_b = (qvel[:, 0] * cy + qvel[:, 1] * sy).astype(np.float32)
        vy_b = (-qvel[:, 0] * sy + qvel[:, 1] * cy).astype(np.float32)
        vz_b = qvel[:, 2].astype(np.float32)
        base_lin_vel = np.stack([vx_b, vy_b, vz_b], axis=-1)

        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        proj_grav = np.stack([gx, gy, gz], axis=-1).astype(np.float32)

        base_ang_vel = qvel[:, 3:6].astype(np.float32)
        joint_pos_rel = (qpos[:, 7:25] + self.encoder_bias - self.default_pose[None, :]).astype(np.float32)
        joint_vel = qvel[:, 6:24].astype(np.float32)

        delta_elev, _ = self.tof_mem.query_elevation_grid(
            qpos[:, 0:3],
            yaw,
            min_clamp=-0.22,
            max_clamp=0.35,
            rng=self.rng if add_noise else None,
            add_odom_drift=add_noise,
            mem_dropout_prob=0.025 if add_noise else 0.0,
        )

        if add_noise:
            base_ang_vel += self.rng.normal(0.0, 0.035, size=(N, 3)).astype(np.float32)
            proj_grav += self.rng.normal(0.0, 0.010, size=(N, 3)).astype(np.float32)
            joint_pos_rel += self.rng.normal(0.0, 0.006, size=(N, 18)).astype(np.float32)
            joint_vel += self.rng.normal(0.0, 0.05, size=(N, 18)).astype(np.float32)

        phase_angle = 2.0 * math.pi * 1.85 * self.sim_time
        gait_phase = np.stack([np.sin(phase_angle), np.cos(phase_angle)], axis=-1).astype(np.float32)

        actor_obs = np.zeros((N, 132), dtype=np.float32)
        actor_obs[:, 0:3] = np.clip(base_ang_vel * 0.25, -5.0, 5.0)
        actor_obs[:, 3:6] = proj_grav
        actor_obs[:, 6:13] = self.commands
        actor_obs[:, 13:31] = joint_pos_rel
        actor_obs[:, 31:49] = joint_vel * 0.05
        actor_obs[:, 49:67] = self.prev_actions
        actor_obs[:, 67:69] = gait_phase
        actor_obs[:, 69:132] = np.clip(delta_elev * 2.0, -2.0, 2.0)

        lane_yc = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane], dtype=np.float32)[:, None]
        lane_xe = np.array([self.lane_meta[li]["x_end"] for li in self.env_lane], dtype=np.float32)[:, None]
        lane_hs = np.array([self.lane_meta[li]["h_start"] for li in self.env_lane], dtype=np.float32)[:, None]
        local_gz = self.get_terrain_z(qpos[:, 0:1], qpos[:, 1:2]).astype(np.float32)
        critic_priv = np.concatenate(
            [
                base_lin_vel,
                self.prev_contacts.astype(np.float32),
                self.foot_air_times,
                (qpos[:, 1:2] - lane_yc).astype(np.float32),
                qpos[:, 0:1].astype(np.float32),
                lane_xe,
                lane_hs,
                qpos[:, 2:3].astype(np.float32),
                local_gz,
            ],
            axis=-1,
        )
        return actor_obs, np.concatenate([actor_obs, critic_priv], axis=-1)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act = np.clip(actions, -1.0, 1.0).astype(np.float64)

        self.action_buf[:, 1:, :] = self.action_buf[:, :-1, :]
        self.action_buf[:, 0, :] = act
        delayed_act = self.action_buf[np.arange(N), self.action_delay_steps]
        pd_targets = self.default_pose[None, :] + delayed_act * self.action_scale

        sens_last, step_peak_tau, step_mean_tau, min_veff = _step_physics_bamv2_common(self, pd_targets)
        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau
        self.last_v_eff_min = min_veff

        self.step_counts += 1
        self.sim_time += 0.02
        self.update_dynamic_commands()
        self.tof_mem.update_from_front_tof_rays(
            self.states[:, 1:4],
            self.states[:, 4:8],
            self.sim_time,
            rng=self.rng,
            add_noise=True,
            ray_dropout_prob=0.05,
            cadence_randomize=True,
        )

        foot_x = sens_last[:, 0:18:3]
        foot_y = sens_last[:, 1:18:3]
        foot_z = sens_last[:, 2:18:3]
        foot_vx = sens_last[:, 18:36:3]
        foot_vy = sens_last[:, 19:36:3]
        foot_vz = sens_last[:, 20:36:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2
        ground_z = self.get_terrain_z(foot_x, foot_y)
        contacts = foot_z < (ground_z + 0.017)

        qpos = self.states[:, 1:26]
        qvel = self.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx_b = qvel[:, 0] * cy + qvel[:, 1] * sy
        vy_b = -qvel[:, 0] * sy + qvel[:, 1] * cy
        wz_b = qvel[:, 5]
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        torso_x = qpos[:, 0]
        torso_y = qpos[:, 1]
        torso_z = qpos[:, 2]

        down_vz = np.maximum(0.0, -qvel[:, 2])
        self.ep_max_drop_vz = np.maximum(self.ep_max_drop_vz, down_vz)

        yc_arr = np.array([self.lane_meta[li]["y_center"] for li in self.env_lane])
        xe_arr = np.array([self.lane_meta[li]["x_end"] for li in self.env_lane])
        is_flat_arr = np.array([self.lane_meta[li]["is_flat"] for li in self.env_lane])

        cmd_vx = self.commands[:, 0]
        err_lin = (vx_b - cmd_vx) ** 2 + vy_b ** 2
        r_lin = 3.2 * np.exp(-err_lin / 0.05) + 5.5 * np.clip(vx_b, -0.15, 0.36)
        r_yaw = 2.4 * np.exp(-((wz_b - self.commands[:, 2]) ** 2) / 0.04)
        dx_prog = torso_x - self.prev_torso_x
        self.prev_torso_x = torso_x.copy()
        self.max_x_reached = np.maximum(self.max_x_reached, torso_x)
        move_gate = np.clip(vx_b / 0.14, 0.20, 1.0)
        r_prog = 48.0 * np.clip(dx_prog, -0.02, 0.045)
        y_err = torso_y - yc_arr
        r_align = move_gate * (1.2 * np.exp(-(y_err ** 2) / 0.02) + 1.0 * np.cos(yaw))

        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.25)
        r_air = np.sum(np.where(touchdown & (clamped_air > 0.05), (clamped_air - 0.05) * 1.6, 0.0), axis=-1)
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        # Anti-shock landing & belly-scrape avoidance (keeps chassis & legs safe on steep drops)
        p_drop_shock = -3.8 * (np.maximum(0.0, down_vz - 0.35) ** 2)
        p_foot_impact = -1.5 * np.sum(np.where(touchdown, np.maximum(0.0, -foot_vz - 0.40) ** 2, 0.0), axis=-1)
        edge_z = np.maximum.reduce([self.get_terrain_z(torso_x + dx, torso_y) for dx in (-0.08, 0.0, 0.08)])
        belly_pen = np.maximum(0.0, (edge_z + 0.018) - torso_z)
        self.ep_belly_scrapes += (belly_pen > 0.012).astype(np.int32)
        p_belly_scrape = -9.0 * belly_pen

        front_z = np.mean(self.get_terrain_z(torso_x[:, None] + 0.14 * cy[:, None], torso_y[:, None] + 0.14 * sy[:, None]), axis=-1)
        rear_z = np.mean(self.get_terrain_z(torso_x[:, None] - 0.14 * cy[:, None], torso_y[:, None] - 0.14 * sy[:, None]), axis=-1)
        desired_gx = np.clip((rear_z - front_z) * 1.4, 0.0, 0.45)
        r_orient = move_gate * (2.2 * np.exp(-(gy ** 2) / 0.035) + 1.6 * np.exp(-((gx - desired_gx) ** 2) / 0.08))

        local_sup_z = np.mean(ground_z, axis=-1)
        r_height = move_gate * 2.4 * np.exp(-((torso_z - (local_sup_z + 0.056)) ** 2) / 0.0012)

        # Encourage smooth rear leg step-off rather than leaving rear legs hooked on top edge
        hs_arr = np.array([self.lane_meta[li]["h_start"] for li in self.env_lane])
        rear_excess = np.maximum(0.0, np.mean(ground_z[:, 4:6], axis=-1) - np.mean(ground_z[:, 0:2], axis=-1))
        rear_dropped = (hs_arr > 0.03) & (np.mean(ground_z[:, 4:6], axis=-1) < hs_arr * 0.5)
        r_rear_advance = np.where((rear_excess > 0.03) & (vx_b > 0.04), 2.2 * np.clip(vx_b / 0.18, 0.0, 1.2), 0.0) + np.where(rear_dropped & (~is_flat_arr), 1.4, 0.0)

        rad_scale = self.action_scale / 1.15
        rad_scale_sq = rad_scale * rad_scale
        p_slip = -0.15 * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_rate = -0.04 * rad_scale_sq * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.015 * rad_scale_sq * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_tau_budget = -0.12 * np.mean(np.maximum(0.0, np.abs(self.last_ctrl) - 2.25) ** 2, axis=-1)
        p_power = -0.008 * np.mean(np.abs(self.last_ctrl * qvel[:, 6:24]), axis=-1)

        desc_done = (~is_flat_arr) & (torso_x >= xe_arr) & (torso_z <= 0.095) & (gz < -0.72) & (~self.ep_success)
        soft_bonus = np.where(desc_done & (self.ep_max_drop_vz < 0.70), 12.0, 0.0)
        self.ep_success = self.ep_success | desc_done
        r_done_bonus = np.where(desc_done, 35.0, 0.0) + soft_bonus

        rewards = (
            r_lin + r_yaw + r_prog + r_align + r_air + r_orient + r_height + r_rear_advance + r_done_bonus
            + p_drop_shock + p_foot_impact + p_belly_scrape + p_slip + p_rate + p_jerk + p_tau_budget + p_power
        ).astype(np.float32)

        local_floor_z = self.get_terrain_z(torso_x, torso_y)
        min_safe_z = np.minimum(local_floor_z, np.mean(ground_z, axis=-1)) + 0.015
        fell = (torso_z < min_safe_z) | (gz > -0.35) | (~np.isfinite(torso_z)) | ((~is_flat_arr) & (np.abs(y_err) > 0.52))
        timeout = (self.step_counts >= self.max_ep_steps) | ((~is_flat_arr) & (torso_x >= xe_arr + 0.25))
        dones = fell | timeout
        self.last_terminated = fell.astype(np.float32)
        self.last_truncated = (timeout & (~fell)).astype(np.float32)
        rewards = np.where(fell, rewards - 8.0, rewards)
        self.last_vx_b = float(np.mean(vx_b))
        self.last_mean_shock_vz = float(np.mean(self.ep_max_drop_vz))

        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            for ei in done_ids:
                li = self.env_lane[ei]
                if not self.lane_meta[li]["is_flat"]:
                    ok = bool(self.ep_success[ei])
                    self._recent_outcomes.append(1.0 if ok else 0.0)
                    if ok:
                        self.curriculum_level[ei] = min(4, int(self.curriculum_level[ei]) + 1)
                    elif self.max_x_reached[ei] < 0.35:
                        self.curriculum_level[ei] = max(0, int(self.curriculum_level[ei]) - 1)
            if len(self._recent_outcomes) > 256:
                self._recent_outcomes = self._recent_outcomes[-256:]
            if self._recent_outcomes:
                self.last_pass_rate = float(np.mean(self._recent_outcomes))
            self.last_mean_level = float(np.mean(self.curriculum_level))
            self.reset_envs(done_ids, randomize=True)

        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


def _resolve_132d_walk_baseline() -> Path:
    """Returns a verified 132D->18D walk policy for 132D tasks (e.g. descent warm-start & A/B eval)."""
    candidates = [
        CAD_ASSETS_DIR / "policy_walk_bamv2_test.json",
        ARTIFACTS_DIR / "backups_bamv2_132d" / "policy_walk_bamv2_132d_baseline.json",
        CAD_ASSETS_DIR / "policy_walk.json",
    ]
    for p in candidates:
        if not p.exists():
            continue
        try:
            art = json.loads(p.read_text(encoding="utf-8"))
            if len(art["manifest"]["normalizer"]["mean"]) == 132 and int(art["manifest"]["action_spec"]["dim"]) == 18:
                return p
        except Exception:
            continue
    return CAD_ASSETS_DIR / "policy_walk.json"


def run_eval_descent_bamv2(
    policy_path: Path,
    delay_steps: int = 1,
    episodes: int = 50,
    tag: str = "BAMv2",
) -> Dict[str, Any]:
    """Deterministic 5-lane descent & 24cm mountain rubble cascade eval under smooth BAM v2 + delay."""
    infer, scale, in_dim, out_dim = load_policy_infer_meta(policy_path)
    if in_dim != 132 or out_dim != 18:
        raise ValueError(
            f"run_eval_descent_bamv2 expects a 132D->18D policy, got {policy_path.name} ({in_dim}D->{out_dim}D)"
        )
    env = BatchedDescentBamV2Env(num_envs=episodes, num_threads=16, seed=919)
    env.action_scale = scale
    env.randomize_model_dynamics(False)

    summary: Dict[str, Any] = {}
    delay_ms = delay_steps * 20
    for li in [1, 2, 3, 4, 5]:
        lane_name = env.lane_meta[li]["name"]
        xe_tgt = env.lane_meta[li]["x_end"]
        env.reset_envs(np.arange(episodes), randomize=False, fixed_lane=li)
        env.action_delay_steps[:] = delay_steps
        for ei in range(episodes):
            env.states[ei, 2] += (ei % 5 - 2) * 0.008
        env.prev_torso_x[:] = env.states[:, 1]
        env.max_x_reached[:] = env.states[:, 1]
        env.tof_mem.reset_envs(
            np.arange(episodes),
            env.states[:, 1],
            env.states[:, 2],
            env.sim_time,
            seed_support_z=env.get_terrain_z(env.states[:, 1], env.states[:, 2]),
        )
        env.tof_mem.update_from_front_tof_rays(
            env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
            rng=env.rng, add_noise=False, cadence_randomize=False,
        )

        peak_tau = 0.0
        min_veff = 12.0
        mean_tau_list: List[float] = []
        vx_list: List[float] = []
        max_drop_vz = np.zeros(episodes, dtype=np.float64)
        had_scrape = np.zeros(episodes, dtype=bool)
        active = np.ones(episodes, dtype=bool)
        succeeded = np.zeros(episodes, dtype=bool)
        obs, _ = env.get_observations(add_noise=False)

        eval_steps = 520 if li >= 4 else 420
        for _ in range(eval_steps):
            act = infer(obs).astype(np.float64)
            env.action_buf[:, 1:, :] = env.action_buf[:, :-1, :]
            env.action_buf[:, 0, :] = act
            delayed_act = env.action_buf[np.arange(episodes), delay_steps]
            pd_targets = env.default_pose[None, :] + delayed_act * env.action_scale

            _, step_peak, step_mean, step_veff = _step_physics_bamv2_common(env, pd_targets, active_mask=active)
            if np.any(active):
                peak_tau = max(peak_tau, step_peak)
                min_veff = min(min_veff, step_veff)
                mean_tau_list.append(step_mean)

            env.sim_time += 0.02
            env.prev_actions = act.astype(np.float32)
            env.update_dynamic_commands()
            env.tof_mem.update_from_front_tof_rays(
                env.states[:, 1:4], env.states[:, 4:8], env.sim_time,
                rng=env.rng, add_noise=False, cadence_randomize=False,
            )

            qpos = env.states[:, 1:26]
            qvel = env.states[:, 26:50]
            w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
            gz = -(w * w - x * x - y * y + z * z)
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            vx_b = qvel[:, 0] * np.cos(yaw) + qvel[:, 1] * np.sin(yaw)
            if np.any(active):
                vx_list.append(float(np.mean(vx_b[active])))
            max_drop_vz = np.where(active, np.maximum(max_drop_vz, np.maximum(0.0, -qvel[:, 2])), max_drop_vz)
            ez = np.maximum.reduce([env.get_terrain_z(qpos[:, 0] + dx, qpos[:, 1]) for dx in (-0.08, 0.0, 0.08)])
            had_scrape |= active & ((ez + 0.015) > qpos[:, 2])

            local_fz = env.get_terrain_z(qpos[:, 0], qpos[:, 1])
            done_now = (qpos[:, 0] >= xe_tgt) & (qpos[:, 2] <= 0.095) & (gz < -0.70)
            fell_now = (gz > -0.35) | (qpos[:, 2] < local_fz + 0.015)
            succeeded |= active & done_now
            active &= ~(done_now | fell_now)
            if not np.any(active):
                break
            obs, _ = env.get_observations(add_noise=False)

        pass_pct = 100.0 * float(np.mean(succeeded))
        m_tau = float(np.mean(mean_tau_list)) if mean_tau_list else 0.0
        m_vx = float(np.mean(vx_list)) if vx_list else 0.0
        m_vz = float(np.mean(max_drop_vz))
        scrape_pct = 100.0 * float(np.mean(had_scrape))
        print(
            f"  [EVAL {tag}@{delay_ms}ms | DESCENT | {lane_name}] "
            f"Pass={pass_pct:5.1f}% ({int(np.sum(succeeded))}/{episodes}) "
            f"| MaxDropVz={m_vz:.2f} m/s | Scrape={scrape_pct:4.0f}% | MeanTau={m_tau:.3f} Nm | MinV={min_veff:.2f}V | Vx={m_vx:+.2f} m/s",
            flush=True,
        )
        summary[lane_name] = {
            "pass_pct": pass_pct,
            "max_drop_vz": round(m_vz, 3),
            "belly_scrape_pct": round(scrape_pct, 1),
            "peak_tau": peak_tau,
            "mean_tau": m_tau,
            "min_v_eff": min_veff,
            "mean_vx": m_vx,
        }
    return summary


def train_descent_bamv2(total_steps: int = 2_500_000, seed: int = 808, episodes_eval: int = 50) -> Dict[str, Any]:
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 512
    rollout_steps = 64
    steps_per_update = num_envs * rollout_steps
    num_updates = max(8, total_steps // steps_per_update)
    critic_warmup_updates = 5

    base_path = _resolve_132d_walk_baseline()
    out_paths = [
        CAD_ASSETS_DIR / "policy_descent_bamv2_test.json",
        ARTIFACTS_DIR / "policy_descent_bamv2_test.json",
    ]
    desc = "1:1 CAD Hexapod Sim2Real BAM v2 Rubble-Slope Descent [kt=1.09,R=4.44,ke=1.85,SoftLanding+20-40msDelay]"

    print("=" * 92, flush=True)
    print(f"  SIM-TO-REAL BAM v2 TRAIN [DESCENT] | Device={device} | Steps={num_updates * steps_per_update:,}", flush=True)
    print(f"  Warm-Start Source : {base_path}", flush=True)
    print(f"  Isolated Output   : {out_paths[0]}", flush=True)
    print("=" * 92, flush=True)

    env = BatchedDescentBamV2Env(num_envs=num_envs, num_threads=20, seed=seed)
    model = ParkourActorCritic(actor_dim=132, critic_dim=153, act_dim=18, action_scale=env.action_scale).to(device)
    actor_rms = RunningMeanStd(shape=(132,))
    critic_rms = RunningMeanStd(shape=(153,))

    # Warm-start from BAM v2 walk policy & rescale final layer cleanly for 1.45 rad reach
    art = json.loads(base_path.read_text(encoding="utf-8"))
    src_scale = float(art["manifest"]["action_spec"]["scale"])
    w = art["weights"]
    sd = model.actor_net.state_dict()
    sd["0.weight"].copy_(torch.tensor(w["layer_0_w"], dtype=torch.float32, device=device))
    sd["0.bias"].copy_(torch.tensor(w["layer_0_b"], dtype=torch.float32, device=device))
    sd["2.weight"].copy_(torch.tensor(w["layer_1_w"], dtype=torch.float32, device=device))
    sd["2.bias"].copy_(torch.tensor(w["layer_1_b"], dtype=torch.float32, device=device))
    ratio_s = src_scale / env.action_scale
    sd["4.weight"].copy_(torch.tensor(w["layer_2_w"], dtype=torch.float32, device=device) * ratio_s)
    sd["4.bias"].copy_(torch.tensor(w["layer_2_b"], dtype=torch.float32, device=device) * ratio_s)
    norm = art["manifest"]["normalizer"]
    actor_rms.mean = np.array(norm["mean"], dtype=np.float64)
    actor_rms.var = np.maximum(np.array(norm["var"], dtype=np.float64), 1e-6)
    actor_rms.count = 1_000_000.0
    print(f"  [WARM-START] Rescaled {base_path.name} ({src_scale:.2f} -> {env.action_scale:.2f})", flush=True)

    shift = math.log(1.15 / max(1e-3, env.action_scale))
    model.logstd_max = -1.35 + shift
    with torch.no_grad():
        model.actor_logstd.data.fill_(-1.75 + shift)

    env.curriculum_level[:] = np.arange(num_envs, dtype=np.int32) % 3
    env.randomize_model_dynamics(True)
    env.reset_envs(np.arange(num_envs), randomize=True)

    rad_scale = env.action_scale / 1.15
    rad_scale_sq = rad_scale * rad_scale
    lr_actor_base = 5.5e-4 / rad_scale
    lr_critic_base = 9.0e-4
    optimizer = optim.Adam(
        [
            {"params": list(model.actor_net.parameters()) + [model.actor_logstd], "lr": lr_actor_base, "base_lr": lr_actor_base},
            {"params": list(model.critic_net.parameters()), "lr": lr_critic_base, "base_lr": lr_critic_base},
        ],
        eps=1e-5,
    )
    critic_opt = optim.Adam(model.critic_net.parameters(), lr=1.2e-3, eps=1e-5)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)
    global_steps = 0
    best_score = -1e9
    t0 = time.time()

    total_loop = critic_warmup_updates + num_updates
    for upd in range(1, total_loop + 1):
        is_warmup = upd <= critic_warmup_updates
        ppo_upd = max(1, upd - critic_warmup_updates)
        frac = 1.0 - (ppo_upd - 1) / max(1, num_updates)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * max(0.20, frac)
        env.randomize_model_dynamics(True)

        ro_a = torch.zeros((rollout_steps, num_envs, 132), dtype=torch.float32, device=device)
        ro_a_raw = np.empty((rollout_steps, num_envs, 132), dtype=np.float32)
        ro_c = torch.zeros((rollout_steps, num_envs, 153), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, 18), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_trunc = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

        for step in range(rollout_steps):
            critic_rms.update(cur_c_obs)
            ro_a_raw[step] = cur_a_obs
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)
            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy())
            ro_a[step] = na_t
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            ro_trunc[step] = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        if not is_warmup:
            global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew, device=device)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                r_t = ro_rew[t] + 0.99 * ro_val[t] * ro_trunc[t]
                delta = r_t + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, 132)
        b_c = ro_c.reshape(-1, 153)
        b_act = ro_act.reshape(-1, 18)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)
        inds = np.arange(b_a.shape[0])

        for _ in range(4):
            np.random.shuffle(inds)
            for s0 in range(0, b_a.shape[0], 1024):
                mb = inds[s0 : s0 + 1024]
                if is_warmup:
                    v_pred = model.get_value(b_c[mb]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    critic_opt.step()
                else:
                    _, new_lp, ent, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                    ratio = (new_lp - b_lp[mb]).exp()
                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    sym_loss = compute_cad_mirror_loss(model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t)
                    loss = pg_loss + 0.5 * v_loss - 0.0012 * ent.mean() + 3.5 * rad_scale_sq * sym_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.actor_net.parameters()) + [model.actor_logstd], 1.0)
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    optimizer.step()

        if not is_warmup:
            actor_rms.update(ro_a_raw.reshape(-1, 132))

        mean_rew = float(ro_rew.mean().item())
        sps = int(max(1, global_steps) / max(time.time() - t0, 1e-3))
        if is_warmup:
            print(
                f"  [Critic Warmup {upd}/{critic_warmup_updates}] Rew={mean_rew:+.3f} "
                f"| Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | MinV={env.last_v_eff_min:.2f}V",
                flush=True,
            )
        else:
            if ppo_upd % 3 == 0 or ppo_upd == num_updates:
                print(
                    f"  Upd {ppo_upd:3d}/{num_updates} | Steps={global_steps:9,d} | Rew={mean_rew:+.3f} "
                    f"| Pass={env.last_pass_rate*100:4.0f}% (Lvl={env.last_mean_level:.2f}) "
                    f"| ShockVz={env.last_mean_shock_vz:.2f} | Tau={env.last_mean_tau:.2f}/{env.last_peak_tau:.2f}Nm | {sps:,} sps",
                    flush=True,
                )
            score = mean_rew + 6.0 * env.last_pass_rate + 1.5 * env.last_mean_level
            if score > best_score and ppo_upd >= 8:
                best_score = score
                export_parkour_policy(model, actor_rms, out_paths, global_steps, "descent_bamv2_test", desc, env.action_scale)

    if best_score <= -1e8:
        export_parkour_policy(model, actor_rms, out_paths, global_steps, "descent_bamv2_test", desc, env.action_scale)

    elapsed = time.time() - t0
    print(f"  [DONE BAMv2] DESCENT exported in {elapsed:.1f}s -> {out_paths[0]}", flush=True)
    ab_res: Dict[str, Any] = {
        "baseline_descent_bamv2_20ms": run_eval_descent_bamv2(base_path, delay_steps=1, episodes=episodes_eval, tag="BASE_BAMv2"),
        "baseline_descent_bamv2_40ms": run_eval_descent_bamv2(base_path, delay_steps=2, episodes=episodes_eval, tag="BASE_BAMv2"),
        "trained_descent_bamv2_20ms": run_eval_descent_bamv2(out_paths[0], delay_steps=1, episodes=episodes_eval, tag="NEW_BAMv2"),
        "trained_descent_bamv2_40ms": run_eval_descent_bamv2(out_paths[0], delay_steps=2, episodes=episodes_eval, tag="NEW_BAMv2"),
        "train_time_sec": round(elapsed, 2),
        "total_steps": global_steps,
        "output_path": str(out_paths[0]),
    }
    return ab_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Sim-to-Real BAM v2 Trainer & A/B Benchmark")
    parser.add_argument("--task", choices=["walk", "righting", "descent", "squeeze", "wallclimb", "both", "all"], default="all")
    parser.add_argument("--walk-steps", type=int, default=1_800_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--righting-steps", type=int, default=1_200_000)
    parser.add_argument("--steps", type=int, default=2_500_000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume-bamv2", action="store_true")
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    report_path = ARTIFACTS_DIR / "bamv2_sim2real_report.json"
    existing_tasks: Dict[str, Any] = {}
    if report_path.exists():
        try:
            existing_tasks = dict(json.loads(report_path.read_text(encoding="utf-8")).get("tasks", {}))
        except Exception:
            existing_tasks = {}

    if args.task == "all":
        tasks = ["walk", "righting", "descent", "wallclimb", "squeeze"]
    elif args.task == "both":
        tasks = ["wallclimb", "squeeze"]
    else:
        tasks = [args.task]
    report: Dict[str, Any] = {"mode": "eval_only" if args.eval_only else "train_and_eval", "episodes": args.episodes, "tasks": existing_tasks}

    for tk in tasks:
        if tk == "descent":
            base_desc = _resolve_132d_walk_baseline()
            new_desc = CAD_ASSETS_DIR / "policy_descent_bamv2_test.json"
            if args.eval_only:
                d_res: Dict[str, Any] = {
                    "baseline_descent_bamv2_20ms": run_eval_descent_bamv2(base_desc, delay_steps=1, episodes=args.episodes, tag="BASE_BAMv2"),
                    "baseline_descent_bamv2_40ms": run_eval_descent_bamv2(base_desc, delay_steps=2, episodes=args.episodes, tag="BASE_BAMv2"),
                }
                if new_desc.exists():
                    d_res["trained_descent_bamv2_20ms"] = run_eval_descent_bamv2(new_desc, delay_steps=1, episodes=args.episodes, tag="NEW_BAMv2")
                    d_res["trained_descent_bamv2_40ms"] = run_eval_descent_bamv2(new_desc, delay_steps=2, episodes=args.episodes, tag="NEW_BAMv2")
                report["tasks"]["descent"] = d_res
            else:
                report["tasks"]["descent"] = train_descent_bamv2(total_steps=args.steps, seed=args.seed, episodes_eval=args.episodes)
            continue
        if tk == "walk":
            base_walk = CAD_ASSETS_DIR / "policy_walk.json"
            new_walk = CAD_ASSETS_DIR / "policy_walk_bamv2_test.json"
            if args.eval_only:
                w_res: Dict[str, Any] = {
                    "baseline_walk_bamv2_20ms": run_eval_walk_bamv2(base_walk, delay_steps=1, episodes=min(args.episodes, 32), tag="BASE_BAMv2"),
                    "baseline_walk_bamv2_40ms": run_eval_walk_bamv2(base_walk, delay_steps=2, episodes=min(args.episodes, 32), tag="BASE_BAMv2"),
                }
                if new_walk.exists():
                    w_res["trained_walk_bamv2_20ms"] = run_eval_walk_bamv2(new_walk, delay_steps=1, episodes=min(args.episodes, 32), tag="NEW_BAMv2")
                    w_res["trained_walk_bamv2_40ms"] = run_eval_walk_bamv2(new_walk, delay_steps=2, episodes=min(args.episodes, 32), tag="NEW_BAMv2")
                report["tasks"]["walk"] = w_res
            else:
                report["tasks"]["walk"] = train_walk_bamv2(total_steps=args.walk_steps, seed=args.seed, episodes_eval=min(args.episodes, 16))
            continue

        if tk == "righting":
            base_right = CAD_ASSETS_DIR / "policy_righting.json"
            new_right = CAD_ASSETS_DIR / "policy_righting_bamv2_test.json"
            if args.eval_only:
                r_res: Dict[str, Any] = {
                    "baseline_righting_bamv2_20ms": run_eval_righting_bamv2(base_right, delay_steps=1, episodes=args.episodes, tag="BASE_BAMv2"),
                    "baseline_righting_bamv2_40ms": run_eval_righting_bamv2(base_right, delay_steps=2, episodes=args.episodes, tag="BASE_BAMv2"),
                }
                if new_right.exists():
                    r_res["trained_righting_bamv2_20ms"] = run_eval_righting_bamv2(new_right, delay_steps=1, episodes=args.episodes, tag="NEW_BAMv2")
                    r_res["trained_righting_bamv2_40ms"] = run_eval_righting_bamv2(new_right, delay_steps=2, episodes=args.episodes, tag="NEW_BAMv2")
                report["tasks"]["righting"] = r_res
            else:
                report["tasks"]["righting"] = train_righting_bamv2(total_steps=args.righting_steps, seed=args.seed, episodes_eval=args.episodes)
            continue

        base_path = CAD_ASSETS_DIR / f"policy_{tk}_test.json"
        new_path = CAD_ASSETS_DIR / f"policy_{tk}_bamv2_test.json"
        if args.eval_only:
            report["tasks"][tk] = evaluate_ab_suite(tk, base_path, new_path if new_path.exists() else None, args.episodes)
        else:
            report["tasks"][tk] = train_bamv2(
                tk,
                total_steps=args.steps,
                seed=args.seed,
                episodes_eval=args.episodes,
                resume_bamv2=args.resume_bamv2,
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Sim-to-Real BAM v2 A/B report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
