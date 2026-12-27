"""
Unified Parkour Locomotion Trainer & Benchmark Suite — BAM v3 (253D -> 19D)
===========================================================================
Consolidates 4 separate locomotion specialists (`walk`, `wallclimb`, `squeeze`, `descent`)
into a single 253D -> 19D (`scale = 1.85`) policy (`policy_unified_bamv3_test.json`) so the
browser runtime needs ZERO lower-policy mode-switching heuristics for upright locomotion
(only `righting` stays separate on deterministic IMU inversion `gz > 0.20`).

Architecture & Pipeline:
  - Actor: `[512, 256, 128]` ELU MLP (`253D -> 19D`, `action_scale = 1.85` + `phase_warp`)
  - Critic: `[512, 256, 128]` ELU MLP (`253D + 28D = 281D` privileged terrain/contact/shock state)
  - GPU Sensor Engine (`TorchBatchedTofElevationMemory` + `GpuExactTerrainQuery`):
      * Dual -15° VL53L8CX 64-ray ToF cone + 128x128 toroidal rolling odometry memory + confidence
      * 3D Onboard Side/Ceiling ToF clearances (`[clear_left, clear_right, clear_ceil]`)
      * 5-point Foothold Edge-Roughness (`|∇z|` & step discontinuity) on GPU
  - 15-Lane Unified MuJoCo C++ Arena (`512` parallel envs):
      * Course-8 Gauntlet (flat, blind-turn, prowl/threat, rubble, 40cm tunnel, stairs 24->96mm + 9cm gap)
      * Narrow Slits (32/28/26 cm) & Low Overhang Ceilings (108/138 mm)
      * Vertical Walls (65/82/96/110 mm + 2-tier 105 mm)
      * Steep Ledge Drops (95/135 mm) & Rubble Scree Cascades (18/24 cm)
  - 2-Phase Multi-Teacher Distillation -> End-to-End Sim2Real PPO (20-40 ms BAM v2 delay)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
from mujoco import rollout
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.tof_memory_gpu import (
    GpuExactTerrainQuery,
    TorchBatchedTofElevationMemory,
)
from packages.algos.motion_engine.train_hexapod_cad_rl import (
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
    DEFAULT_XML,
    DEFAULT_YAML,
    euler_to_quat,
)
from packages.algos.motion_engine.train_hexapod_parkour_sim2real_bamv2 import (
    ARTIFACTS_DIR,
    BAMV3_ACT_DIM,
    CAD_ASSETS_DIR,
    HEXAPOD_BAMV3_OBS_SPEC,
    PHASE_BASE_HZ,
    PHASE_WARP_MAX,
    PHASE_WARP_MIN,
    SCHEMA_PATH,
    TRACK_ERR_CLIP,
    _ACT19_MIRROR_SIGNS,
    _ACT19_SWAP_IDX,
    _advance_bamv3_phase,
    _init_bamv2_state,
    _init_bamv3_proprio_phase,
    _randomize_bamv2_params,
    _reset_bamv3_proprio_phase,
    _step_physics_bamv2_common,
    _update_bamv3_track_err_hist,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.types import ObsTermSpec
from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    load_robot_spec,
    validate_policy_artifact,
)

UNIFIED_ACTOR_DIM = 253     # 250D BAM v3 + 3D tof_clearances [clear_left, clear_right, clear_ceil]
UNIFIED_ACT_DIM = 19        # 18 joint PD offsets + 1 phase_warp in [-1, 1]
UNIFIED_PRIV_DIM = 28
UNIFIED_CRITIC_DIM = UNIFIED_ACTOR_DIM + UNIFIED_PRIV_DIM
ACTION_SCALE_UNIFIED = 1.85 # Covers 99.8% of all 4 teachers with crisp walking precision

HEXAPOD_UNIFIED_BAMV3_OBS_SPEC: List[ObsTermSpec] = list(HEXAPOD_BAMV3_OBS_SPEC) + [
    ObsTermSpec(
        term="tof_clearances",
        dim=3,
        scale=1.0,
        clip=1.0,
        real_sensor={"type": "tof_side_and_ceil_fk_filtered", "channels": ["left", "right", "ceil"], "rate_hz": 25},
    )
]

# Zone IDs for per-env reward & teacher routing
ZONE_FLAT_TURN = 0
ZONE_PROWL_THREAT = 1
ZONE_RUBBLE = 2
ZONE_TUNNEL_40 = 3
ZONE_STAIRS_GAP = 4
ZONE_SQUEEZE = 5
ZONE_WALLCLIMB = 6
ZONE_DESCENT = 7


class UnifiedActorCritic(nn.Module):
    """High-capacity `[512, 256, 128]` ELU Actor-Critic compatible with `JsonMlpPolicyRunner`."""

    def __init__(
        self,
        actor_dim: int = UNIFIED_ACTOR_DIM,
        critic_dim: int = UNIFIED_CRITIC_DIM,
        act_dim: int = UNIFIED_ACT_DIM,
        hidden_dims: Tuple[int, int, int] = (512, 256, 128),
    ) -> None:
        super().__init__()
        h0, h1, h2 = hidden_dims
        self.hidden_dims = hidden_dims
        self.actor_dim = actor_dim
        self.act_dim = act_dim

        self.actor_net = nn.Sequential(
            nn.Linear(actor_dim, h0),
            nn.ELU(),
            nn.Linear(h0, h1),
            nn.ELU(),
            nn.Linear(h1, h2),
            nn.ELU(),
            nn.Linear(h2, act_dim),
        )
        self.squeeze_gate = nn.Linear(actor_dim, 1)
        self.squeeze_adapter = nn.Sequential(
            nn.Linear(actor_dim, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(critic_dim, h0),
            nn.ELU(),
            nn.Linear(h0, h1),
            nn.ELU(),
            nn.Linear(h1, h2),
            nn.ELU(),
            nn.Linear(h2, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.02)
        nn.init.orthogonal_(self.squeeze_gate.weight, gain=0.02)
        nn.init.constant_(self.squeeze_gate.bias, -3.5)
        nn.init.orthogonal_(self.squeeze_adapter[-1].weight, gain=0.02)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

        self.logstd_min = -3.20
        self.logstd_max = -1.80
        init_ls = torch.full((1, act_dim), -2.35)
        init_ls[0, -1] = -1.95
        self.actor_logstd = nn.Parameter(init_ls)

    def forward_with_gate(self, actor_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_out = self.actor_net(actor_obs)
        gate_logits = self.squeeze_gate(actor_obs).squeeze(-1)
        gate = torch.sigmoid(gate_logits).unsqueeze(-1)
        adapter_out = self.squeeze_adapter(actor_obs)
        return base_out + gate * adapter_out, gate_logits, adapter_out

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_gate(actor_obs)
        return out

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_obs)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.forward(actor_obs)
        std = torch.exp(torch.clamp(self.actor_logstd, self.logstd_min, self.logstd_max)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic_net(critic_obs).squeeze(-1)


class FrozenJsonTeacher(nn.Module):
    """Loads any exported JSON policy (`132D->18D` or `250D->19D`) onto GPU for fast batched distillation."""

    def __init__(self, json_path: Path, device: torch.device) -> None:
        super().__init__()
        art = json.loads(json_path.read_text(encoding="utf-8"))
        m = art["manifest"]
        w = art["weights"]
        self.in_dim = int(sum(t["dim"] for t in m["obs_spec"]))
        self.out_dim = int(m["action_spec"]["dim"])
        self.action_scale = float(m["action_spec"]["scale"])

        norm = m["normalizer"]
        self.register_buffer("obs_mean", torch.tensor(norm["mean"], dtype=torch.float32, device=device))
        self.register_buffer("obs_std", torch.sqrt(torch.tensor(norm["var"], dtype=torch.float32, device=device) + float(norm.get("eps", 1e-8))))

        layers: List[nn.Module] = []
        net_layers = m["network"]["layers"]
        for i, lspec in enumerate(net_layers):
            wi = torch.tensor(w[f"layer_{i}_w"], dtype=torch.float32, device=device)
            bi = torch.tensor(w[f"layer_{i}_b"], dtype=torch.float32, device=device)
            lin = nn.Linear(wi.shape[1], wi.shape[0], device=device)
            with torch.no_grad():
                lin.weight.copy_(wi)
                lin.bias.copy_(bi)
            layers.append(lin)
            act_name = str(lspec.get("act", "identity")).lower()
            if act_name == "elu":
                layers.append(nn.ELU())
            elif act_name == "relu":
                layers.append(nn.ReLU())
            elif act_name == "tanh":
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers).to(device)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def act_in_unified_scale(self, raw_obs: torch.Tensor, target_scale: float = ACTION_SCALE_UNIFIED) -> torch.Tensor:
        """Evaluates teacher on `raw_obs (B, in_dim)` and maps joint offsets to `target_scale` (`(B, 19)`)."""
        if raw_obs.shape[0] == 0:
            return torch.zeros((0, UNIFIED_ACT_DIM), dtype=torch.float32, device=self.obs_mean.device)
        norm_obs = torch.clamp((raw_obs - self.obs_mean) / self.obs_std, -5.0, 5.0)
        raw_act = torch.clamp(self.net(norm_obs), -1.0, 1.0)
        ratio = self.action_scale / max(1e-6, target_scale)
        out = torch.zeros((raw_obs.shape[0], UNIFIED_ACT_DIM), dtype=torch.float32, device=raw_obs.device)
        out[:, :18] = torch.clamp(raw_act[:, :18] * ratio, -1.0, 1.0)
        if self.out_dim >= 19:
            out[:, 18] = raw_act[:, 18]
        return out


def compute_unified_bamv3_mirror_loss(
    model: nn.Module,
    obs_norm_b: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    swap_idx_t: torch.Tensor,
    mirror_signs_t: torch.Tensor,
    act_swap_idx_t: torch.Tensor,
    act_mirror_signs_t: torch.Tensor,
) -> torch.Tensor:
    """Exact Left<->Right morphological mirror loss for 253D Unified BAM v3 -> 19D action."""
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
    raw_m[:, 67:69] = -raw[:, 67:69]
    raw_m[:, 69:132] = raw[:, 69:132].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    raw_m[:, 186:249] = raw[:, 186:249].view(-1, 9, 7).flip(dims=[2]).reshape(-1, 63)
    # raw_m[:, 249] (last_phase_warp) is invariant; raw_m[:, 250:252] swaps clear_left <-> clear_right
    raw_m[:, 250] = raw[:, 251]
    raw_m[:, 251] = raw[:, 250]
    raw_m[:, 252] = raw[:, 252]

    norm_m = torch.clamp((raw_m - obs_mean_t) / obs_std_t, -5.0, 5.0)
    act_orig = model(obs_norm_b)
    act_mirrored = model(norm_m)[:, act_swap_idx_t] * act_mirror_signs_t
    return torch.mean((act_orig - act_mirrored) ** 2)


def export_unified_bamv3_policy(
    model: UnifiedActorCritic,
    obs_rms: RunningMeanStd,
    yaml_path: Path,
    out_paths: List[Path],
    total_steps: int,
    action_scale: float = ACTION_SCALE_UNIFIED,
) -> Dict[str, Any]:
    """Exports the 4-layer `[512, 256, 128]` 253D->19D policy artifact and validates schema."""
    linear_layers = [m for m in model.actor_net if isinstance(m, nn.Linear)]
    weights_dict: Dict[str, Any] = {}
    net_spec_layers: List[Dict[str, Any]] = []
    for idx, lin in enumerate(linear_layers):
        is_last = idx == len(linear_layers) - 1
        w_np = lin.weight.detach().cpu().to(torch.float32).numpy()
        b_np = lin.bias.detach().cpu().to(torch.float32).numpy()
        weights_dict[f"layer_{idx}_w"] = w_np.tolist()
        weights_dict[f"layer_{idx}_b"] = b_np.tolist()
        net_spec_layers.append(
            {
                "in_dim": int(w_np.shape[1]),
                "out_dim": int(w_np.shape[0]),
                "type": "dense",
                "units": int(w_np.shape[0]),
                "act": "identity" if is_last else "elu",
            }
        )

    adapter_layers_cfg: List[Dict[str, Any]] = []
    weights_dict["adapter_gate_w"] = model.squeeze_gate.weight.detach().cpu().to(torch.float32).numpy().tolist()
    weights_dict["adapter_gate_b"] = model.squeeze_gate.bias.detach().cpu().to(torch.float32).numpy().tolist()
    ad_linears = [m for m in model.squeeze_adapter if isinstance(m, nn.Linear)]
    for idx, lin in enumerate(ad_linears):
        is_last = idx == len(ad_linears) - 1
        w_np = lin.weight.detach().cpu().to(torch.float32).numpy()
        b_np = lin.bias.detach().cpu().to(torch.float32).numpy()
        weights_dict[f"adapter_{idx}_w"] = w_np.tolist()
        weights_dict[f"adapter_{idx}_b"] = b_np.tolist()
        adapter_layers_cfg.append(
            {
                "type": "dense",
                "units": int(w_np.shape[0]),
                "act": "identity" if is_last else "elu",
            }
        )

    obs_spec_out = [
        {
            "term": t.term,
            "dim": t.dim,
            "scale": t.scale,
            "clip": t.clip,
            "real_sensor": dict(t.real_sensor) if t.real_sensor else None,
        }
        for t in HEXAPOD_UNIFIED_BAMV3_OBS_SPEC
    ]
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": compute_file_sha256(yaml_path),
        "kind": "perpetual",
        "slot": "unified_bamv3",
        "description": (
            f"Unified Parkour BAM v3 (253D->19D, [512,256,128], scale={action_scale:.2f}) — "
            f"Walk+Rubble+Stairs+Gap+Wallclimb+Squeeze+Descent ({total_steps:,} steps)"
        ),
        "obs_spec": obs_spec_out,
        "action_spec": {
            "type": "pd_target_offset",
            "dim": UNIFIED_ACT_DIM,
            "scale": float(action_scale),
            "clip": 1.0,
        },
        "normalizer": {
            "mean": obs_rms.mean.astype(np.float64).tolist(),
            "var": np.maximum(obs_rms.var.astype(np.float64), 1e-8).tolist(),
            "eps": 1e-8,
        },
        "control": {"physics_dt": 0.005, "decimation": 4},
        "network": {
            "layers": net_spec_layers,
            "residual_adapter": {
                "gate_act": "sigmoid",
                "layers": adapter_layers_cfg,
            },
        },
        "weights_sha256": compute_dict_sha256(weights_dict),
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    text = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    validate_policy_artifact(artifact, expected_robot_hash=manifest["robot_hash"], schema_path=SCHEMA_PATH)
    return artifact


def build_unified_parkour_model(
    xml_path: Path,
) -> Tuple[mujoco.MjModel, List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs the 15-lane Unified Parkour MjModel (`y = 0, 3, 6, ..., 42 m`):
      - Lane 0 (`y=0.0`): Course-8 Full Gauntlet (flat + rubble + 40cm/145mm tunnel + stairs 24->96mm + 9cm gap)
      - Lanes 1..5 (`y=3..15`): Squeeze specialist lanes (`slit_32cm`, `slit_28cm`, `slit_26cm`, `roof_108mm`, `comb_32w_138c`)
      - Lanes 6..10 (`y=18..30`): Wallclimb specialist lanes (`wc_65mm`, `wc_82mm`, `wc_96mm`, `wc_110mm`, `wc_2tier_105mm`)
      - Lanes 11..14 (`y=33..42`): Descent specialist lanes (`drop_95mm`, `drop_135mm`, `rubble_cascade_18cm`, `mountain_scree_24cm`)
    Returns `(model, lane_meta, terrain_slabs_8d, tof_boxes_6d, ceil_boxes_6d)`.
    """
    xml_text = xml_path.read_text(encoding="utf-8")
    geom_lines: List[str] = []
    lane_meta: List[Dict[str, Any]] = []
    terrain_slabs: List[List[float]] = []  # [cx, cy, hx, hy, top_z, yaw, roll, pitch]
    tof_boxes: List[List[float]] = []      # [cx, cy, hx, hy, top_z, yaw]
    ceil_boxes: List[List[float]] = []     # [cx, cy, hx, hy, bot_z, yaw]

    def add_floor_box(
        name: str,
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        top_z: float,
        yaw: float = 0.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        friction: str = "1.40 0.015 0.002",
        rgba: str = "0.45 0.48 0.54 1",
    ) -> None:
        hz = top_z * 0.5
        eul = f' euler="{roll:.4f} {pitch:.4f} {yaw:.4f}"' if (abs(roll) > 1e-5 or abs(pitch) > 1e-5 or abs(yaw) > 1e-5) else ""
        geom_lines.append(
            f'    <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {hz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {hz:.4f}"{eul} contype="1" conaffinity="1" friction="{friction}" rgba="{rgba}"/>'
        )
        terrain_slabs.append([cx, cy, hx, hy, top_z, yaw, roll, pitch])
        tof_boxes.append([cx, cy, hx, hy, top_z, yaw])

    def add_wall_box(name: str, cx: float, cy: float, hx: float, hy: float, top_z: float = 0.22) -> None:
        hz = top_z * 0.5
        geom_lines.append(
            f'    <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {hz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {hz:.4f}" contype="1" conaffinity="1" friction="0.03 0.001 0.0001" rgba="0.45 0.52 0.60 1"/>'
        )
        tof_boxes.append([cx, cy, hx, hy, top_z, 0.0])

    def add_ceil_box(name: str, cx: float, cy: float, hx: float, hy: float, bot_z: float, thick_hz: float = 0.020) -> None:
        cz = bot_z + thick_hz
        geom_lines.append(
            f'    <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {thick_hz:.4f}" contype="1" conaffinity="1" friction="0.03 0.001 0.0001" rgba="0.80 0.55 0.15 0.7"/>'
        )
        ceil_boxes.append([cx, cy, hx, hy, bot_z, 0.0])

    # --- LANE 0 (y = 0.0): Course-8 Full Gauntlet ---
    lane_meta.append({"name": "gauntlet_c8", "y_center": 0.0, "kind": "gauntlet", "half_w": 1.0, "ceil_h": 1.0, "h_ref": 0.0, "x_end": 5.35})
    rubble_defs = [
        ("rubble_b01", 0.60, 0.14, 0.060, 0.045, 0.022, 0.12),
        ("rubble_b02", 0.66, -0.15, 0.060, 0.045, 0.024, -0.18),
        ("rubble_b03", 0.74, -0.01, 0.065, 0.050, 0.026, 0.08),
        ("rubble_b04", 0.82, 0.20, 0.060, 0.045, 0.024, -0.10),
        ("rubble_b05", 0.88, -0.19, 0.060, 0.045, 0.024, 0.20),
        ("rubble_b06", 0.96, 0.05, 0.065, 0.055, 0.032, -0.14),
        ("rubble_b07", 1.02, -0.09, 0.060, 0.050, 0.028, 0.16),
        ("rubble_b08", 1.10, 0.16, 0.060, 0.045, 0.026, -0.12),
        ("rubble_b09", 1.18, -0.17, 0.060, 0.045, 0.022, 0.09),
        ("rubble_b10", 1.24, 0.02, 0.065, 0.050, 0.036, -0.08),
        ("rubble_b11", 1.32, -0.06, 0.055, 0.045, 0.024, 0.15),
        ("rubble_b12", 1.38, 0.12, 0.055, 0.045, 0.020, -0.11),
        ("rubble_stack_1", 0.79, 0.01, 0.048, 0.036, 0.038, 0.0),
        ("rubble_stack_2", 1.12, -0.03, 0.048, 0.036, 0.036, 0.0),
    ]
    for rname, rcx, rcy, rhx, rhy, rtop, ryaw in rubble_defs:
        add_floor_box(rname, rcx, rcy, rhx, rhy, rtop, yaw=ryaw, friction="1.35 0.01 0.001")

    add_wall_box("squeeze_wall_l", 2.20, 0.220, 0.46, 0.020, top_z=0.180)
    add_wall_box("squeeze_wall_r", 2.20, -0.220, 0.46, 0.020, top_z=0.180)
    add_ceil_box("tunnel_roof", 2.20, 0.000, 0.46, 0.240, bot_z=0.145, thick_hz=0.015)

    stairs_defs = [
        ("mini_stair_up_1", 3.08, 0.14, 0.44, 0.024),
        ("mini_stair_up_2", 3.34, 0.14, 0.44, 0.048),
        ("mini_stair_up_3", 3.60, 0.14, 0.44, 0.072),
        ("mini_plat_1", 3.92, 0.18, 0.45, 0.096),
        ("mini_plat_2", 4.37, 0.18, 0.45, 0.096),
        ("mini_stair_down_1", 4.69, 0.14, 0.44, 0.072),
        ("mini_stair_down_2", 4.95, 0.14, 0.44, 0.048),
        ("mini_stair_down_3", 5.21, 0.14, 0.44, 0.024),
    ]
    for sname, scx, shx, shy, stop in stairs_defs:
        add_floor_box(sname, scx, 0.0, shx, shy, stop, friction="1.40 0.01 0.001")

    # --- LANES 1..5: Squeeze Specialist Lanes (`y = 3, 6, 9, 12, 15`) ---
    squeeze_specs = [
        ("slit_32cm", 3.0, 0.320, 1.000),
        ("slit_28cm", 6.0, 0.280, 1.000),
        ("slit_26cm", 9.0, 0.260, 1.000),
        ("roof_108mm", 12.0, 1.400, 0.108),
        ("comb_32w_138c", 15.0, 0.320, 0.138),
    ]
    for sname, yc, width, ceil_h in squeeze_specs:
        lane_meta.append(
            {
                "name": sname,
                "y_center": yc,
                "kind": "squeeze",
                "half_w": width * 0.5,
                "ceil_h": ceil_h,
                "h_ref": 0.0,
                "x_start": 0.30,
                "x_end": 0.96,
            }
        )
        if width < 1.0:
            yw_off = width * 0.5 + 0.030
            add_wall_box(f"wall_{sname}_l", 0.630, yc + yw_off, 0.330, 0.030, top_z=0.220)
            add_wall_box(f"wall_{sname}_r", 0.630, yc - yw_off, 0.330, 0.030, top_z=0.220)
        if ceil_h < 0.5:
            ceil_hy = min(width * 0.5 + 0.060, 0.45)
            add_ceil_box(f"ceil_{sname}", 0.620, yc, 0.280, ceil_hy, bot_z=ceil_h, thick_hz=0.020)

    # --- LANES 6..10: Wallclimb Specialist Lanes (`y = 18, 21, 24, 27, 30`) ---
    wc_specs = [
        ("wc_65mm", 18.0, 0.065, 0.065),
        ("wc_82mm", 21.0, 0.082, 0.082),
        ("wc_96mm", 24.0, 0.096, 0.096),
        ("wc_110mm", 27.0, 0.110, 0.110),
        ("wc_2tier_105mm", 30.0, 0.055, 0.105),
    ]
    for wname, yc, h1, h2 in wc_specs:
        is_twotier = abs(h2 - h1) > 0.01
        lane_meta.append(
            {
                "name": wname,
                "y_center": yc,
                "kind": "wallclimb",
                "half_w": 0.65,
                "ceil_h": 1.0,
                "h_ref": h2,
                "h1": h1,
                "h2": h2,
                "is_twotier": is_twotier,
                "edge_x": 0.30,
                "edge2_x": 0.72 if is_twotier else 0.30,
                "x_end": 1.05 if not is_twotier else 1.25,
            }
        )
        if is_twotier:
            add_floor_box(f"ledge_{wname}_t1", 0.510, yc, 0.210, 0.650, h1, friction="1.45 0.02 0.004")
            add_floor_box(f"ledge_{wname}_t2", 1.660, yc, 0.940, 0.650, h2, friction="1.45 0.02 0.004")
        else:
            add_floor_box(f"ledge_{wname}", 1.450, yc, 1.150, 0.650, h1, friction="1.45 0.02 0.004")

    # --- LANES 11..14: Descent Specialist Lanes (`y = 33, 36, 39, 42`) ---
    desc_specs = [
        ("drop_95mm", 33.0, 0.095, 0.80),
        ("drop_135mm", 36.0, 0.135, 0.80),
        ("rubble_cascade_18cm", 39.0, 0.180, 1.48),
        ("mountain_scree_24cm", 42.0, 0.240, 1.78),
    ]
    for dname, yc, h_start, x_end in desc_specs:
        lane_meta.append(
            {
                "name": dname,
                "y_center": yc,
                "kind": "descent",
                "half_w": 0.65,
                "ceil_h": 1.0,
                "h_ref": h_start,
                "h_start": h_start,
                "x_end": x_end,
            }
        )
        if dname in ("drop_95mm", "drop_135mm"):
            add_floor_box(f"ledge_desc_{dname}", -0.05, yc, 0.40, 0.65, h_start, friction="1.35 0.02 0.004")
        elif dname == "rubble_cascade_18cm":
            add_floor_box("ledge_desc_cas1", -0.075, yc, 0.375, 0.65, 0.180)
            add_floor_box("ledge_desc_cas2", 0.510, yc, 0.210, 0.62, 0.120, roll=0.05)
            add_floor_box("ledge_desc_cas3", 0.930, yc, 0.210, 0.62, 0.058, roll=-0.05)
        else:
            add_floor_box("ledge_desc_mnt1", -0.085, yc, 0.365, 0.68, 0.240)
            add_floor_box("ledge_desc_mnt2", 0.480, yc, 0.200, 0.64, 0.175, roll=0.055)
            add_floor_box("ledge_desc_mnt3l", 0.880, yc + 0.19, 0.200, 0.28, 0.115, roll=-0.04, pitch=0.03)
            add_floor_box("ledge_desc_mnt3r", 0.880, yc - 0.19, 0.200, 0.28, 0.098, roll=0.04, pitch=-0.02)
            add_floor_box("ledge_desc_mnt4", 1.280, yc, 0.200, 0.64, 0.052, roll=-0.045)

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
    model = mujoco.MjModel.from_xml_string(xml_text)
    return (
        model,
        lane_meta,
        np.array(terrain_slabs, dtype=np.float32),
        np.array(tof_boxes, dtype=np.float32),
        np.array(ceil_boxes, dtype=np.float32),
    )


class BatchedUnifiedParkourBamV3Env:
    """
    Single-model vectorized MuJoCo + GPU ToF environment covering ALL upright parkour regimes
    (`walk`, `prowl/threat`, `rubble`, `tunnel`, `stairs+gap`, `squeeze`, `wallclimb`, `descent`).
    """

    def __init__(
        self,
        num_envs: int = 512,
        num_threads: int = 20,
        seed: int = 2026,
        device: str | torch.device = "cuda",
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_threads = int(num_threads)
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.robot_spec = load_robot_spec(DEFAULT_YAML)
        self.num_dof = 18
        self.action_scale = ACTION_SCALE_UNIFIED
        self.rng = np.random.default_rng(seed)

        self.model, self.lane_meta, terrain_slabs, tof_boxes, ceil_boxes = build_unified_parkour_model(DEFAULT_XML)
        self.thread_datas = [mujoco.MjData(self.model) for _ in range(self.num_threads)]
        self.state_size = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float64)
        self.leg_phase_offsets = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5], dtype=np.float64)
        self.kps = np.array([j.kp for j in self.robot_spec.joints], dtype=np.float64)
        self.kds = np.array([j.kd for j in self.robot_spec.joints], dtype=np.float64)
        self.effs = np.array([j.effort_max for j in self.robot_spec.joints], dtype=np.float64)
        self.joint_limits_low = np.array([j.limit[0] for j in self.robot_spec.joints], dtype=np.float64)
        self.joint_limits_high = np.array([j.limit[1] for j in self.robot_spec.joints], dtype=np.float64)

        self.terrain_gpu = GpuExactTerrainQuery(terrain_slabs, device=self.device)
        self.tof_mem = TorchBatchedTofElevationMemory(
            num_envs=self.num_envs,
            boxes=tof_boxes,
            ceilings=ceil_boxes,
            device=self.device,
            mem_n=128,
        )

        gx, gy = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x_t = torch.tensor(gx.reshape(-1), dtype=torch.float32, device=self.device)
        self.grid_local_y_t = torch.tensor(gy.reshape(-1), dtype=torch.float32, device=self.device)

        self.states = np.zeros((self.num_envs, self.state_size), dtype=np.float64)
        self.sim_time = np.zeros(self.num_envs, dtype=np.float64)
        self.step_counts = np.zeros(self.num_envs, dtype=np.int32)
        self.max_ep_steps = 440

        self.env_lane = np.zeros(self.num_envs, dtype=np.int32)
        self.env_zone = np.zeros(self.num_envs, dtype=np.int32)
        self.commands = np.zeros((self.num_envs, 7), dtype=np.float32)
        self.prev_actions = np.zeros((self.num_envs, 18), dtype=np.float32)
        self.prev_prev_actions = np.zeros((self.num_envs, 18), dtype=np.float32)
        self.last_ctrl = np.zeros((self.num_envs, 18), dtype=np.float64)
        self.foot_air_times = np.zeros((self.num_envs, 6), dtype=np.float32)
        self.prev_contacts = np.ones((self.num_envs, 6), dtype=bool)
        self.prev_torso_x = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_max_drop_vz = np.zeros(self.num_envs, dtype=np.float64)

        self.vin_nom = np.full(self.num_envs, 12.0, dtype=np.float64)
        self.kp_scale = np.ones((self.num_envs, 18), dtype=np.float64)
        self.kd_scale = np.ones((self.num_envs, 18), dtype=np.float64)
        self.encoder_bias = np.zeros((self.num_envs, 18), dtype=np.float64)
        _init_bamv2_state(self, self.num_envs)
        _init_bamv3_proprio_phase(self, self.num_envs)

        # Precompute per-lane metadata arrays for vectorized reward math
        self._lane_yc = np.array([m["y_center"] for m in self.lane_meta], dtype=np.float64)
        self._lane_hw = np.array([m["half_w"] for m in self.lane_meta], dtype=np.float64)
        self._lane_ch = np.array([m["ceil_h"] for m in self.lane_meta], dtype=np.float64)
        self._lane_href = np.array([m["h_ref"] for m in self.lane_meta], dtype=np.float64)
        self._lane_xend = np.array([m["x_end"] for m in self.lane_meta], dtype=np.float64)

        self.torso_body_id = 1 if self.model.nbody > 1 else 0
        self.nominal_body_mass = float(self.model.body_mass[self.torso_body_id])
        self.nominal_floor_friction = self.model.geom_friction[0].copy()

        self.last_tof_clearances = np.ones((self.num_envs, 3), dtype=np.float32)
        self.last_terminated = np.zeros(self.num_envs, dtype=np.float32)
        self.last_truncated = np.zeros(self.num_envs, dtype=np.float32)
        self.last_vx_b = 0.0
        self.reset_envs(np.arange(self.num_envs), randomize=True)

    def randomize_model_dynamics(self, enable: bool) -> None:
        if enable:
            self.model.body_mass[self.torso_body_id] = self.nominal_body_mass * float(self.rng.uniform(0.88, 1.12))
            self.model.geom_friction[0, 0] = float(self.rng.uniform(0.45, 1.25))
        else:
            self.model.body_mass[self.torso_body_id] = self.nominal_body_mass
            self.model.geom_friction[0] = self.nominal_floor_friction
        mujoco.mj_setConst(self.model, self.thread_datas[0])

    def _update_lane_heading_commands(self, env_ids: Optional[np.ndarray] = None) -> None:
        """Keeps corridor/wall/descent lanes steered straight down their Y-lane center (`command_pose` stays 0!)."""
        ids = np.arange(self.num_envs) if env_ids is None else env_ids
        if len(ids) == 0:
            return
        z_sub = self.env_zone[ids]
        guided = (z_sub == ZONE_SQUEEZE) | (z_sub == ZONE_WALLCLIMB) | (z_sub == ZONE_DESCENT) | (z_sub == ZONE_TUNNEL_40)
        if not np.any(guided):
            return
        g_ids = ids[guided]
        qpos = self.states[g_ids, 1:8]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw_now = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        yc = self._lane_yc[self.env_lane[g_ids]]
        y_err = qpos[:, 1] - yc
        gz_zone = self.env_zone[g_ids]
        self.commands[g_ids, 1] = np.where(gz_zone == ZONE_SQUEEZE, np.clip(-0.8 * y_err, -0.08, 0.08), 0.0).astype(np.float32)
        self.commands[g_ids, 2] = np.clip(-1.9 * yaw_now - 1.2 * y_err, -0.85, 0.85).astype(np.float32)

    def reset_envs(
        self,
        env_ids: np.ndarray,
        randomize: bool = True,
        fixed_zone: Optional[int] = None,
        fixed_lane: Optional[int] = None,
        fixed_sx: Optional[float] = None,
        fixed_cmd: Optional[List[float]] = None,
    ) -> None:
        n = len(env_ids)
        if n == 0:
            return
        st = np.zeros((n, self.state_size), dtype=np.float64)
        cmds = np.zeros((n, 7), dtype=np.float32)
        lanes = np.zeros(n, dtype=np.int32)
        zones = np.zeros(n, dtype=np.int32)
        sx = np.zeros(n, dtype=np.float64)
        sy = np.zeros(n, dtype=np.float64)
        yaw0 = np.zeros(n, dtype=np.float64)

        if fixed_lane is not None:
            lanes[:] = int(fixed_lane)
            zones[:] = int(fixed_zone if fixed_zone is not None else ZONE_FLAT_TURN)
            yc = self._lane_yc[lanes]
            sx[:] = float(fixed_sx if fixed_sx is not None else 0.0)
            sy[:] = yc
            if fixed_cmd is not None:
                cmds[:] = np.asarray(fixed_cmd, dtype=np.float32)[None, :]
        else:
            # Curriculum distribution tuned for Squeeze (slit_28cm / roof_108mm) + Tunnel retention
            u = self.rng.random(n)
            for k in range(n):
                uk = u[k]
                if uk < 0.07:
                    # Zone A: Flat omnidirectional + blind-turn recovery
                    zones[k] = ZONE_FLAT_TURN
                    lanes[k] = 0
                    if self.rng.random() < 0.45:
                        on_st = self.rng.random() < 0.45
                        sx[k] = self.rng.uniform(2.85, 3.60) if on_st else self.rng.uniform(0.38, 1.15)
                        sy[k] = self.rng.uniform(-0.14, 0.14)
                        ts = -1.0 if self.rng.random() < 0.5 else 1.0
                        yaw0[k] = ts * self.rng.uniform(0.75, 2.10)
                        cmds[k, 0] = self.rng.uniform(-0.12, 0.28)
                        cmds[k, 1] = self.rng.uniform(-0.10, 0.10)
                        cmds[k, 2] = -ts * self.rng.uniform(0.45, 1.15)
                    else:
                        sx[k] = self.rng.uniform(-2.20, -0.45)
                        sy[k] = self.rng.uniform(-1.10, 1.10)
                        yaw0[k] = self.rng.uniform(-math.pi, math.pi)
                        if self.rng.random() < 0.15:
                            cmds[k, :] = 0.0  # crisp stand-still lock
                        else:
                            cmds[k, 0] = self.rng.uniform(-0.22, 0.38)
                            cmds[k, 1] = self.rng.uniform(-0.16, 0.16)
                            cmds[k, 2] = self.rng.uniform(-0.95, 0.95)
                elif uk < 0.12:
                    # Manual UI skills (8%): `2: Prowl` (postureMode=1) and `3: Threat` (postureMode=2)
                    zones[k] = ZONE_PROWL_THREAT
                    lanes[k] = 0
                    sx[k] = self.rng.uniform(-2.20, -0.50)
                    sy[k] = self.rng.uniform(-1.00, 1.00)
                    yaw0[k] = self.rng.uniform(-math.pi, math.pi)
                    if self.rng.random() < 0.55:
                        cmds[k, 0] = self.rng.uniform(0.10, 0.28)
                        cmds[k, 2] = self.rng.uniform(-0.45, 0.45)
                        cmds[k, 3] = self.rng.uniform(-0.032, -0.018)
                        cmds[k, 6] = 1.0  # Prowl
                    else:
                        cmds[k, 0] = self.rng.uniform(-0.05, 0.12)
                        cmds[k, 2] = self.rng.uniform(-0.40, 0.40)
                        cmds[k, 3] = 0.025
                        cmds[k, 6] = 2.0  # Threat
                elif uk < 0.21:
                    # Zone B: Dense staggered rubble (autonomous command_pose = 0)
                    zones[k] = ZONE_RUBBLE
                    lanes[k] = 0
                    sx[k] = self.rng.uniform(0.32, 1.22)
                    sy[k] = self.rng.uniform(-0.15, 0.15)
                    yaw0[k] = self.rng.uniform(-0.35, 0.35)
                    cmds[k, 0] = self.rng.uniform(0.18, 0.36)
                    cmds[k, 1] = self.rng.uniform(-0.05, 0.05)
                    cmds[k, 2] = self.rng.uniform(-0.22, 0.22)
                elif uk < 0.31:
                    # Zone C1: Course-8 40 cm / 145 mm tunnel (autonomous command_pose = 0!)
                    zones[k] = ZONE_TUNNEL_40
                    lanes[k] = 0
                    sx[k] = self.rng.uniform(1.50, 2.30)
                    sy[k] = self.rng.uniform(-0.04, 0.04)
                    yaw0[k] = self.rng.uniform(-0.12, 0.12)
                    cmds[k, 0] = self.rng.uniform(0.20, 0.34)
                elif uk < 0.47:
                    # Zone C2: Course-8 Stairs 24->96 mm + 9 cm Bridge Gap + Stairs Down (command_pose = 0!)
                    zones[k] = ZONE_STAIRS_GAP
                    lanes[k] = 0
                    r_sg = self.rng.random()
                    if r_sg < 0.48:
                        sx[k] = self.rng.uniform(2.74, 3.68)
                    elif r_sg < 0.78:
                        sx[k] = self.rng.uniform(3.68, 4.04)
                    else:
                        sx[k] = self.rng.uniform(4.32, 5.00)
                    sy[k] = self.rng.uniform(-0.20, 0.20)
                    yaw0[k] = self.rng.uniform(-0.20, 0.20)
                    cmds[k, 0] = self.rng.uniform(0.20, 0.35)
                    cmds[k, 1] = self.rng.uniform(-0.03, 0.03)
                    cmds[k, 2] = self.rng.uniform(-0.16, 0.16)
                elif uk < 0.75:
                    # Zone E: Narrow Slits (32/28/26 cm) & Low Ceilings (108/138 mm) -> command_pose = 0!
                    zones[k] = ZONE_SQUEEZE
                    li = int(self.rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.44, 0.16, 0.18, 0.10]))
                    lanes[k] = li
                    sx[k] = self.rng.uniform(-0.18, 0.20)
                    sy[k] = self._lane_yc[li] + self.rng.uniform(-0.025, 0.025)
                    yaw0[k] = self.rng.uniform(-0.10, 0.10)
                    cmds[k, 0] = self.rng.uniform(0.24, 0.34)
                elif uk < 0.87:
                    # Zone D: Vertical Walls (65/82/96/110 mm + 2-tier 105 mm) -> command_pose = 0!
                    zones[k] = ZONE_WALLCLIMB
                    li = int(self.rng.choice([6, 7, 8, 9, 10], p=[0.16, 0.22, 0.26, 0.18, 0.18]))
                    lanes[k] = li
                    sx[k] = self.rng.uniform(-0.04, 0.14)
                    sy[k] = self._lane_yc[li] + self.rng.uniform(-0.12, 0.12)
                    yaw0[k] = self.rng.uniform(-0.14, 0.14)
                    cmds[k, 0] = self.rng.uniform(0.24, 0.35)
                else:
                    # Zone F: Steep Drops (95/135 mm) & Rubble Cascades (18/24 cm) -> command_pose = 0!
                    zones[k] = ZONE_DESCENT
                    li = int(self.rng.choice([11, 12, 13, 14], p=[0.24, 0.24, 0.26, 0.26]))
                    lanes[k] = li
                    sx[k] = self.rng.uniform(0.02, 0.20)
                    sy[k] = self._lane_yc[li] + self.rng.uniform(-0.10, 0.10)
                    yaw0[k] = self.rng.uniform(-0.18, 0.18)
                    cmds[k, 0] = self.rng.uniform(0.22, 0.32)

        # Compute footprint ground height on GPU so robot never spawns embedded in a step/ledge
        pts_x = np.stack([sx + dx for dx in (-0.15, 0.0, 0.15) for _ in (-0.13, 0.0, 0.13)], axis=0)
        pts_y = np.stack([sy + dy for _ in (-0.15, 0.0, 0.15) for dy in (-0.13, 0.0, 0.13)], axis=0)
        gz_foot = np.max(self.terrain_gpu.get_terrain_z(pts_x, pts_y), axis=0)

        st[:, 1] = sx
        st[:, 2] = sy
        st[:, 3] = gz_foot + 0.066 + (self.rng.uniform(-0.002, 0.004, size=n) if randomize else 0.0)
        st[:, 4:8] = euler_to_quat(np.zeros(n), np.zeros(n), yaw0)
        q_jit = self.rng.uniform(-0.03, 0.03, size=(n, 18)) if randomize else 0.0
        st[:, 8:26] = self.default_pose[None, :] + q_jit
        st[:, 26:50] = 0.0

        self.states[env_ids] = st
        self.env_lane[env_ids] = lanes
        self.env_zone[env_ids] = zones
        self.commands[env_ids] = cmds
        self.sim_time[env_ids] = self.rng.uniform(0.0, 0.54, size=n) if randomize else 0.0
        self.step_counts[env_ids] = 0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.last_ctrl[env_ids] = 0.0
        self.foot_air_times[env_ids] = 0.0
        self.prev_contacts[env_ids] = True
        self.prev_torso_x[env_ids] = sx
        self.ep_max_drop_vz[env_ids] = 0.0

        _randomize_bamv2_params(self, env_ids, randomize)
        _reset_bamv3_proprio_phase(self, env_ids)
        if fixed_cmd is None:
            self._update_lane_heading_commands(env_ids)

        seed_z = self.terrain_gpu.get_terrain_z(sx, sy)
        self.tof_mem.reset_envs(env_ids, sx, sy, self.sim_time[env_ids], seed_support_z=seed_z)
        self.tof_mem.update_from_front_tof_rays(
            self.states[:, 1:4],
            self.states[:, 4:8],
            self.sim_time,
            add_noise=randomize,
            cadence_randomize=False,
            env_ids=env_ids,
        )

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Builds 253D Unified BAM v3 actor obs + 281D privileged critic obs."""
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

        delta_elev_t, elev_conf_t = self.tof_mem.query_elevation_grid_torch(
            qpos[:, 0:3],
            yaw,
            min_clamp=-0.22,
            max_clamp=0.35,
            add_odom_drift=add_noise,
            mem_dropout_prob=0.025 if add_noise else 0.0,
        )
        # Mask vertical corridor walls (>16.5 cm) out of step-elevation grid; climbable walls (<=110 mm) stay 100% intact!
        self.last_raw_delta_elev_t = delta_elev_t
        self.last_raw_elev_conf_t = elev_conf_t
        tall_wall_mask = delta_elev_t > 0.165
        delta_elev = torch.where(tall_wall_mask, torch.zeros_like(delta_elev_t), delta_elev_t).cpu().numpy()
        elev_conf = torch.where(tall_wall_mask, torch.zeros_like(elev_conf_t), elev_conf_t).cpu().numpy()

        sup_gz = self.terrain_gpu.get_terrain_z(qpos[:, 0], qpos[:, 1])
        est_ground_z = np.maximum(0.0, qpos[:, 2] - 0.062)
        tof_clear = self.tof_mem.query_tof_clearances(qpos[:, 0:3], yaw, support_ground_z=est_ground_z, add_noise=add_noise)
        self.last_tof_clearances = tof_clear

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
        is_threat = self.commands[:, 6] > 1.5
        sin_p = np.where((cmd_mag < 0.03) & (~is_threat), 0.0, np.sin(self.gait_phase_rad)).astype(np.float32)
        cos_p = np.where((cmd_mag < 0.03) & (~is_threat), 1.0, np.cos(self.gait_phase_rad)).astype(np.float32)
        gait_phase = np.stack([sin_p, cos_p], axis=-1)

        actor_obs = np.zeros((N, UNIFIED_ACTOR_DIM), dtype=np.float32)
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
        actor_obs[:, 250:253] = np.clip(tof_clear, 0.02, 1.0)

        lane_yc = self._lane_yc[self.env_lane][:, None].astype(np.float32)
        lane_hw = self._lane_hw[self.env_lane][:, None].astype(np.float32)
        lane_ch = self._lane_ch[self.env_lane][:, None].astype(np.float32)
        lane_href = self._lane_href[self.env_lane][:, None].astype(np.float32)
        critic_priv = np.concatenate(
            [
                base_lin_vel,                                 # 3
                self.prev_contacts.astype(np.float32),        # 6
                self.foot_air_times,                          # 6
                self.last_edge_rough,                         # 6
                (qpos[:, 1:2] - lane_yc).astype(np.float32),  # 1
                lane_hw,                                      # 1
                lane_ch,                                      # 1
                lane_href,                                    # 1
                qpos[:, 2:3].astype(np.float32),              # 1
                sup_gz[:, None].astype(np.float32),           # 1
                self.ep_max_drop_vz[:, None].astype(np.float32),  # 1 -> total 28D
            ],
            axis=-1,
        )
        return actor_obs, np.concatenate([actor_obs, critic_priv], axis=-1)

    @torch.no_grad()
    def compute_multi_teacher_targets(
        self,
        cur_actor_obs_253: np.ndarray,
        teachers: Dict[str, FrozenJsonTeacher],
    ) -> torch.Tensor:
        """
        Computes `(N, 19)` multi-teacher reference actions in `ACTION_SCALE_UNIFIED = 2.80` space!
        Translates `prev_actions`, `command_pose`, and oracle `elevation_grid` (for 132D squeeze/descent
        teachers) into each teacher's exact native observation distribution while the student only sees
        autonomous `253D` sensor observations!
        """
        N = self.num_envs
        device = self.device
        obs_t = torch.as_tensor(cur_actor_obs_253, dtype=torch.float32, device=device)
        targets = torch.zeros((N, UNIFIED_ACT_DIM), dtype=torch.float32, device=device)

        qpos = self.states[:, 1:8]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        tx_t = torch.as_tensor(qpos[:, 0], dtype=torch.float32, device=device)
        ty_t = torch.as_tensor(qpos[:, 1], dtype=torch.float32, device=device)
        tz_t = torch.as_tensor(qpos[:, 2], dtype=torch.float32, device=device)
        cy_t = torch.as_tensor(np.cos(yaw), dtype=torch.float32, device=device)
        sy_t = torch.as_tensor(np.sin(yaw), dtype=torch.float32, device=device)

        # Oracle 63-pt grid on GPU for legacy 132D squeeze & descent teachers
        gx_w = tx_t[:, None] + cy_t[:, None] * self.grid_local_x_t[None, :] - sy_t[:, None] * self.grid_local_y_t[None, :]
        gy_w = ty_t[:, None] + sy_t[:, None] * self.grid_local_x_t[None, :] + cy_t[:, None] * self.grid_local_y_t[None, :]
        oracle_z = self.terrain_gpu.get_terrain_z_torch(gx_w, gy_w)
        oracle_elev_scaled = torch.clamp(((oracle_z - tz_t[:, None]) + 0.060) * 2.0, -2.0, 2.0)

        zones_t = torch.as_tensor(self.env_zone, dtype=torch.long, device=device)
        prev_u = obs_t[:, 49:67]  # student prev_actions in scale=2.80

        # 1. Walk teacher (`250D -> 19D`, scale=0.75): flat, prowl/threat, rubble, tunnel_40, stairs_gap
        m_walk = (
            (zones_t == ZONE_FLAT_TURN)
            | (zones_t == ZONE_PROWL_THREAT)
            | (zones_t == ZONE_RUBBLE)
            | (zones_t == ZONE_TUNNEL_40)
            | (zones_t == ZONE_STAIRS_GAP)
        )
        if bool(torch.any(m_walk)) and "walk" in teachers:
            tw = teachers["walk"]
            ow = obs_t[m_walk, :250].clone()
            ow[:, 49:67] = torch.clamp(prev_u[m_walk] * (ACTION_SCALE_UNIFIED / tw.action_scale), -1.0, 1.0)
            # Tunnel_40 teacher conditioning (`bodyHeight=-0.018`, `alphaL=alphaR=0.75`)
            sub_z = zones_t[m_walk]
            tun_m = sub_z == ZONE_TUNNEL_40
            if bool(torch.any(tun_m)):
                ow[tun_m, 9] = -0.018
                ow[tun_m, 10] = 0.75
                ow[tun_m, 11] = 0.75
                ow[tun_m, 12] = 1.0
            targets[m_walk] = tw.act_in_unified_scale(ow)

        # 2. Wallclimb teacher (`250D -> 19D`, scale=1.65) — receives unmasked raw ToF elevation + confidence!
        m_wc = zones_t == ZONE_WALLCLIMB
        if bool(torch.any(m_wc)) and "wallclimb" in teachers:
            twc = teachers["wallclimb"]
            owc = obs_t[m_wc, :250].clone()
            owc[:, 49:67] = torch.clamp(prev_u[m_wc] * (ACTION_SCALE_UNIFIED / twc.action_scale), -1.0, 1.0)
            owc[:, 69:132] = torch.clamp(self.last_raw_delta_elev_t[m_wc] * 2.0, -2.0, 2.0)
            owc[:, 186:249] = torch.clamp(self.last_raw_elev_conf_t[m_wc], 0.0, 1.0)
            owc[:, 9] = 0.06    # teacher's wallclimb bodyHeight conditioning
            owc[:, 10] = 0.0
            owc[:, 11] = 0.0
            owc[:, 12] = 4.0
            targets[m_wc] = twc.act_in_unified_scale(owc)

        # 3. Squeeze teacher (`132D -> 18D`, scale=3.30) — exact `train_hexapod_parkour_test.py:356-371` conditioning!
        m_sq = zones_t == ZONE_SQUEEZE
        if bool(torch.any(m_sq)) and "squeeze" in teachers:
            tsq = teachers["squeeze"]
            osq = obs_t[m_sq, :132].clone()
            osq[:, 49:67] = torch.clamp(prev_u[m_sq] * (ACTION_SCALE_UNIFIED / tsq.action_scale), -1.0, 1.0)
            osq[:, 69:132] = torch.clamp(oracle_elev_scaled[m_sq], -0.07, 0.70)
            tc_sq = obs_t[m_sq, 250:253]  # [clear_left, clear_right, clear_ceil] with 37-deg fwd cone lookahead!
            narrow_m = (torch.minimum(tc_sq[:, 0], tc_sq[:, 1]) < 0.34) | ((tc_sq[:, 0] + tc_sq[:, 1]) < 0.52)
            low_m = tc_sq[:, 2] < 0.18
            bh_sq = torch.clamp(-((0.155 - tc_sq[:, 2]) / 0.045) * 0.040, -0.040, -0.025)
            osq[:, 9] = torch.where(low_m, bh_sq, torch.zeros_like(tc_sq[:, 0]))
            osq[:, 10] = torch.where(narrow_m, torch.ones_like(tc_sq[:, 0]), torch.zeros_like(tc_sq[:, 0]))
            osq[:, 11] = torch.where(narrow_m, torch.ones_like(tc_sq[:, 0]), torch.zeros_like(tc_sq[:, 0]))
            osq[:, 12] = torch.where(low_m, torch.ones_like(tc_sq[:, 0]), torch.zeros_like(tc_sq[:, 0]))
            targets[m_sq] = tsq.act_in_unified_scale(osq)

        # 4. Descent teacher (`132D -> 18D`, scale=1.45)
        m_desc = zones_t == ZONE_DESCENT
        if bool(torch.any(m_desc)) and "descent" in teachers:
            td = teachers["descent"]
            od = obs_t[m_desc, :132].clone()
            od[:, 49:67] = torch.clamp(prev_u[m_desc] * (ACTION_SCALE_UNIFIED / td.action_scale), -1.0, 1.0)
            od[:, 69:132] = oracle_elev_scaled[m_desc]
            od[:, 9:13] = 0.0
            targets[m_desc] = td.act_in_unified_scale(od)

        return targets

    def step(self, actions: np.ndarray, apply_pushes: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = self.num_envs
        act_full = np.clip(actions, -1.0, 1.0).astype(np.float64)
        act = act_full[:, :18]
        warp_act = act_full[:, 18] if act_full.shape[1] >= 19 else np.zeros(N, dtype=np.float64)

        cmd_pd_targets_now = np.clip(
            self.default_pose[None, :] + act * self.action_scale,
            self.joint_limits_low[None, :],
            self.joint_limits_high[None, :],
        )

        # 20-40 ms BAM v2 UART delay ring
        self.action_buf[:, 1:, :] = self.action_buf[:, :-1, :]
        self.action_buf[:, 0, :] = act
        delayed_act = self.action_buf[np.arange(N), self.action_delay_steps]
        pd_targets = np.clip(
            self.default_pose[None, :] + delayed_act * self.action_scale,
            self.joint_limits_low[None, :],
            self.joint_limits_high[None, :],
        )

        if apply_pushes:
            push_mask = (
                (self.step_counts > 0)
                & (self.step_counts % 160 == 0)
                & ((self.env_zone == ZONE_FLAT_TURN) | (self.env_zone == ZONE_RUBBLE))
            )
            if np.any(push_mask):
                n_p = int(np.sum(push_mask))
                ang = self.rng.uniform(0.0, 2.0 * math.pi, size=n_p)
                mag = self.rng.uniform(0.22, 0.42, size=n_p)
                self.states[push_mask, 26] += mag * np.cos(ang)
                self.states[push_mask, 27] += mag * np.sin(ang)

        sens_last, step_peak_tau, step_mean_tau, min_veff = _step_physics_bamv2_common(self, pd_targets)
        self.last_peak_tau = step_peak_tau
        self.last_mean_tau = step_mean_tau
        self.last_v_eff_min = min_veff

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
        knee_y = sens_last[:, 37:54:3]
        knee_z = sens_last[:, 38:54:3]
        foot_speed_xy_sq = foot_vx ** 2 + foot_vy ** 2

        ground_z = self.terrain_gpu.get_terrain_z(foot_x, foot_y)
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

        cmd_vx = self.commands[:, 0]
        cmd_vy = self.commands[:, 1]
        cmd_wz = self.commands[:, 2]
        is_threat = self.commands[:, 6] > 1.5
        is_prowl = (self.commands[:, 6] > 0.5) & (self.commands[:, 6] < 1.5)
        cmd_active = np.maximum(np.maximum(np.abs(cmd_vx), np.abs(cmd_vy)), np.abs(cmd_wz)) > 0.03

        _advance_bamv3_phase(self, warp_act, cmd_active | is_threat, dt=0.02)
        err_now = _update_bamv3_track_err_hist(self, qpos[:, 7:25] + self.encoder_bias)
        self.tof_mem.update_from_front_tof_rays(
            qpos[:, 0:3],
            qpos[:, 3:7],
            self.sim_time,
            add_noise=True,
            ray_dropout_prob=0.05,
            cadence_randomize=True,
        )

        # --- Unified Task-Consistent Reward ---
        err_lin = (vx_b - cmd_vx) ** 2 + (vy_b - cmd_vy) ** 2
        cmd_norm = np.hypot(cmd_vx, cmd_vy)
        v_proj = np.where(cmd_norm > 0.03, (vx_b * cmd_vx + vy_b * cmd_vy) / np.maximum(cmd_norm, 1e-4), 0.0)
        r_lin = np.where(
            cmd_norm > 0.03,
            3.6 * np.exp(-err_lin / 0.05) + 2.2 * np.exp(-err_lin / 0.018) + 6.0 * np.clip(v_proj, -0.20, 0.40),
            2.2 * np.exp(-err_lin / 0.015),
        )
        err_yaw = (wz_b - cmd_wz) ** 2
        r_yaw = 2.4 * np.exp(-err_yaw / 0.045) - 0.6 * np.minimum(err_yaw, 0.5)

        dx_prog = torso_x - self.prev_torso_x
        self.prev_torso_x = torso_x.copy()
        lane_guided = (
            (self.env_zone == ZONE_RUBBLE)
            | (self.env_zone == ZONE_TUNNEL_40)
            | (self.env_zone == ZONE_STAIRS_GAP)
            | (self.env_zone == ZONE_SQUEEZE)
            | (self.env_zone == ZONE_WALLCLIMB)
            | (self.env_zone == ZONE_DESCENT)
        )
        prog_gain = np.where((self.env_zone == ZONE_SQUEEZE) | (self.env_zone == ZONE_TUNNEL_40), 42.0, 32.0)
        r_prog = np.where(lane_guided, prog_gain * np.clip(dx_prog, -0.02, 0.045), 0.0)

        # Air-time & tripod swing-phase clearance over upcoming risers (`r_clear` + `p_gap_drop` + `p_stub`)
        tc_left = self.last_tof_clearances[:, 0]
        tc_right = self.last_tof_clearances[:, 1]
        tc_ceil = self.last_tof_clearances[:, 2]
        narrow_squeeze = (self.env_zone == ZONE_SQUEEZE) & ((tc_left + tc_right) < 0.48)
        low_roof_active = (tc_ceil < 0.175) | is_prowl
        leg_mask = np.where(
            narrow_squeeze[:, None],
            np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float64),
            np.ones((1, 6), dtype=np.float64),
        )
        touchdown = contacts & (~self.prev_contacts)
        clamped_air = np.minimum(self.foot_air_times, 0.28)
        r_air = np.sum(
            np.where(touchdown & cmd_active[:, None] & (clamped_air > 0.055), (clamped_air - 0.055) * 2.2 * leg_mask, 0.0),
            axis=-1,
        )
        self.foot_air_times = np.where(contacts, 0.0, self.foot_air_times + 0.02)
        self.prev_contacts = contacts

        support_z = np.percentile(ground_z, 60, axis=-1)
        eff_gz = np.maximum(ground_z, support_z[:, None] - 0.025)
        step_diff = np.max(eff_gz, axis=-1) - np.min(eff_gz, axis=-1)
        dir_lx = np.where(cmd_norm > 0.02, cmd_vx / np.maximum(cmd_norm, 1e-6), 1.0)
        dir_ly = np.where(cmd_norm > 0.02, cmd_vy / np.maximum(cmd_norm, 1e-6), 0.0)
        dir_wx = cy * dir_lx - sy * dir_ly
        dir_wy = sy * dir_lx + cy * dir_ly
        ground_z_ahead = self.terrain_gpu.get_terrain_z(foot_x + dir_wx[:, None] * 0.068, foot_y + dir_wy[:, None] * 0.068)
        local_obst_z = np.maximum(ground_z, ground_z_ahead)
        foot_obst_rise = local_obst_z - support_z[:, None]

        phase_norm = (self.gait_phase_rad / (2.0 * math.pi))[:, None]
        leg_phase = (phase_norm + self.leg_phase_offsets[None, :]) % 1.0
        in_sw = (leg_phase >= 0.5) & cmd_active[:, None] & (leg_mask > 0.5)
        u_sw = np.where(in_sw, (leg_phase - 0.5) / 0.5, 0.0)
        sin_sw = np.where(in_sw, np.sin(u_sw * math.pi), 0.0)
        is_wall_zone = (self.env_zone == ZONE_WALLCLIMB)[:, None]
        rough_or_step = (~low_roof_active[:, None]) & (is_wall_zone | (foot_obst_rise > 0.012) | (step_diff[:, None] > 0.012))
        flat_or_low_h = np.where(low_roof_active[:, None], 0.024, 0.038)
        base_sw_z = np.where(rough_or_step, np.maximum(eff_gz, local_obst_z), eff_gz)
        swing_h = np.where(rough_or_step, np.minimum(0.072, 0.048 + 0.45 * np.maximum(0.0, foot_obst_rise)), flat_or_low_h)
        target_swing_z = base_sw_z + 0.011 + swing_h * sin_sw
        r_clear = np.where(
            self.env_zone == ZONE_DESCENT,
            0.80 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0020),
            2.10 * np.exp(-np.mean((foot_z - target_swing_z) ** 2, axis=-1) / 0.0014),
        )

        # Bridge gap rear/front foot anti-drop & riser anti-stub
        p_gap_drop = np.where(
            self.env_zone == ZONE_STAIRS_GAP,
            -2.10 * np.mean(np.where((support_z[:, None] > 0.055) & (foot_z < support_z[:, None] - 0.032), 1.0, 0.0), axis=-1),
            0.0,
        )
        p_stub = -1.20 * np.mean(
            np.where(in_sw & (~low_roof_active[:, None]) & (foot_obst_rise > 0.012) & (foot_z < local_obst_z + 0.015), 1.0, 0.0),
            axis=-1,
        )

        # Foothold edge-gradient safety on GPU (all obstacle zones)
        edge_rough, _ = self.terrain_gpu.compute_foothold_edge_roughness(foot_x, foot_y, delta=0.025)
        self.last_edge_rough = edge_rough.astype(np.float32)
        has_relief = (
            (self.env_zone == ZONE_RUBBLE)
            | (self.env_zone == ZONE_STAIRS_GAP)
            | (self.env_zone == ZONE_WALLCLIMB)
            | (self.env_zone == ZONE_DESCENT)
        )
        move_gate = np.clip(v_proj / 0.14, 0.15, 1.0)
        flat_foot_frac = np.mean(np.where(contacts & (edge_rough < 0.008), 1.0, 0.0), axis=-1)
        r_foothold = np.where(has_relief & cmd_active, move_gate * 1.45 * flat_foot_frac, 0.0)
        p_edge_foot = np.where(
            has_relief,
            -0.85 * np.sum(np.where(contacts & (edge_rough > 0.014), np.minimum(edge_rough, 0.09) * 12.0, 0.0), axis=-1),
            0.0,
        )

        # Snag reflex + adaptive phase-warp shaping
        abs_err = np.abs(err_now)
        leg_err = np.maximum(abs_err[:, 1::3], abs_err[:, 2::3])
        snag_leg = in_sw & (~low_roof_active[:, None]) & (leg_err > 0.26) & (foot_obst_rise > 0.010)
        r_snag_recover = 1.20 * np.mean(np.where(snag_leg, np.clip(foot_vz / 0.25, 0.0, 1.0), 0.0), axis=-1)
        any_snag = np.any(snag_leg, axis=-1) | ((np.max(abs_err, axis=-1) > 0.45) & cmd_active)
        r_phase_adapt = np.where(
            any_snag,
            0.40 * np.clip(-warp_act, 0.0, 1.0),
            -0.04 * (warp_act ** 2),
        )

        # Sensor-driven lateral spider folding (`r_lat`) + corridor-gated geometry safety (`p_squeeze_geom`)
        dfx = foot_x - qpos[:, 0:1]
        dfy = foot_y - qpos[:, 1:2]
        foot_y_body = np.abs(-dfx * sy[:, None] + dfy * cy[:, None])
        sq_al = np.clip((0.28 - tc_left) / 0.12, 0.0, 1.0)[:, None]
        sq_ar = np.clip((0.28 - tc_right) / 0.12, 0.0, 1.0)[:, None]
        is_left_leg = np.array([[True, False, True, False, True, False]])
        alpha_sens = np.where(is_left_leg, sq_al, sq_ar)
        nom_lat = np.array([[0.107, 0.107, 0.197, 0.197, 0.107, 0.107]])
        sqz_lat = np.array([[0.070, 0.070, 0.118, 0.118, 0.070, 0.070]])
        target_lat = nom_lat - (nom_lat - sqz_lat) * alpha_sens
        r_lat = np.where(
            (self.env_zone == ZONE_WALLCLIMB) | (self.env_zone == ZONE_DESCENT),
            0.0,
            1.60 * np.exp(-np.mean((foot_y_body - target_lat) ** 2, axis=-1) / 0.0016),
        )

        yc_env = self._lane_yc[self.env_lane]
        hw_env = self._lane_hw[self.env_lane]
        ch_env = self._lane_ch[self.env_lane]
        in_sqz_x = np.where(
            self.env_zone == ZONE_SQUEEZE,
            (torso_x >= 0.20) & (torso_x <= 1.02),
            (self.env_zone == ZONE_TUNNEL_40) & (torso_x >= 1.66) & (torso_x <= 2.72),
        )
        foot_span_viol = np.sum(np.maximum(0.0, np.abs(foot_y - yc_env[:, None]) - (hw_env[:, None] - 0.012)), axis=-1)
        knee_span_viol = np.sum(np.maximum(0.0, np.abs(knee_y - yc_env[:, None]) - (hw_env[:, None] - 0.010)), axis=-1)
        ceil_viol = np.maximum(0.0, (torso_z + 0.042) - ch_env) + np.max(np.maximum(0.0, knee_z - (ch_env[:, None] - 0.006)), axis=-1)
        p_squeeze_geom = np.where(
            in_sqz_x,
            -10.0 * (foot_span_viol + knee_span_viol) - 16.0 * np.where(ch_env < 0.5, ceil_viol, 0.0),
            0.0,
        )

        # 2) Wallclimb torso lift over ledge
        href_env = self._lane_href[self.env_lane]
        r_wall_lift = np.where(
            self.env_zone == ZONE_WALLCLIMB,
            move_gate * 4.0 * np.clip((torso_z - 0.060) / np.maximum(href_env, 0.05), 0.0, 1.25),
            0.0,
        )

        # 3) Descent shock & belly-scrape protection
        p_drop_shock = np.where(self.env_zone == ZONE_DESCENT, -3.5 * (np.maximum(0.0, down_vz - 0.35) ** 2), 0.0)
        local_floor_z = self.terrain_gpu.get_terrain_z(torso_x, torso_y)
        belly_pen = np.maximum(0.0, (local_floor_z + 0.020) - torso_z)
        p_belly = -8.5 * belly_pen

        # 4) Manual Prowl / Threat posture tracking & flat base height (gated by velocity when moving so standing still can't farm reward!)
        sup_mean_z = np.mean(ground_z, axis=-1)
        lin_gate = np.clip(v_proj / 0.12, 0.05, 1.0)
        yaw_gate = np.clip((wz_b * np.sign(cmd_wz)) / np.maximum(np.abs(cmd_wz), 0.05), 0.05, 1.0)
        vel_gate = np.where(cmd_active & (~is_threat), np.where(cmd_norm > 0.03, lin_gate, yaw_gate), 1.0)
        target_rel_h = np.where(
            low_roof_active,
            0.040,
            np.where(is_threat, 0.082, 0.061),
        )
        r_height = vel_gate * np.where(
            (self.env_zone == ZONE_WALLCLIMB) | (self.env_zone == ZONE_DESCENT),
            0.6 * np.exp(-((torso_z - (sup_mean_z + 0.058)) ** 2) / 0.0030),
            1.6 * np.exp(-((torso_z - (sup_mean_z + target_rel_h)) ** 2) / 0.0014),
        )
        r_upright = vel_gate * np.where(
            (self.env_zone == ZONE_WALLCLIMB) | (self.env_zone == ZONE_DESCENT) | is_threat,
            1.2 * np.clip(-gz, 0.0, 1.0),
            1.8 * np.exp(-(gx ** 2 + gy ** 2) / 0.06),
        )
        r_lat = r_lat * vel_gate

        # Smoothness & real STS3215 actuator budget (rl-locomotion-ci tuned; relaxed inside ZONE_SQUEEZE for tucked crawl)
        rad_scale = self.action_scale / 1.15
        rad_scale_sq = rad_scale * rad_scale
        sqz_relax = np.where(self.env_zone == ZONE_SQUEEZE, 0.35, 1.0)
        p_slip = -2.50 * sqz_relax * np.sum(np.where(contacts, foot_speed_xy_sq, 0.0), axis=-1)
        p_rate = -0.015 * rad_scale_sq * np.mean((act - self.prev_actions) ** 2, axis=-1)
        p_jerk = -0.006 * rad_scale_sq * np.mean((act - 2.0 * self.prev_actions + self.prev_prev_actions) ** 2, axis=-1)
        p_tau_budget = -0.60 * sqz_relax * np.mean(np.maximum(0.0, np.abs(self.last_ctrl) - 2.30) ** 2, axis=-1)
        p_power = -0.060 * sqz_relax * np.mean(np.abs(self.last_ctrl * qvel[:, 6:24]), axis=-1)
        p_stand = np.where((~cmd_active) & (~is_threat), -0.5 * np.mean(qvel[:, 6:24] ** 2, axis=-1), 0.0)

        rewards = (
            r_lin + r_yaw + r_prog + r_air + r_clear + r_foothold + r_snag_recover + r_phase_adapt + r_lat
            + r_wall_lift + r_height + r_upright
            + p_gap_drop + p_stub + p_edge_foot + p_squeeze_geom + p_drop_shock + p_belly
            + p_slip + p_rate + p_jerk + p_tau_budget + p_power + p_stand
        ).astype(np.float32)

        min_safe_z = np.minimum(local_floor_z, sup_mean_z) + 0.014
        lane_y_off = np.abs(torso_y - yc_env)
        out_of_lane = (self.env_lane > 0) & (lane_y_off > 0.62)
        fell = (torso_z < min_safe_z) | (gz > -0.32) | (~np.isfinite(torso_z)) | out_of_lane
        reached_lane_end = (self.env_lane > 0) & (torso_x >= self._lane_xend[self.env_lane] + 0.25)
        terminated = fell | reached_lane_end
        truncated = (self.step_counts >= self.max_ep_steps) & (~terminated)
        dones = terminated | truncated
        self.last_terminated = terminated.astype(np.float32)
        self.last_truncated = truncated.astype(np.float32)

        rewards = np.where(fell, rewards - 8.0, rewards)
        rewards = np.where(reached_lane_end & (~fell), rewards + 18.0, rewards)
        self.last_vx_b = float(np.mean(vx_b))
        self.last_edge_foot_rate = float(np.mean(np.where(contacts, edge_rough > 0.014, False)))
        self.last_phase_warp_std = float(np.std(warp_act))

        # Update prev_actions BEFORE reset_envs so newly reset envs start cleanly with zeros on frame 0!
        self.prev_prev_actions = self.prev_actions.copy()
        self.prev_actions = act.astype(np.float32)

        done_ids = np.nonzero(dones)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids, randomize=True)

        self._update_lane_heading_commands()
        a_obs, c_obs = self.get_observations(add_noise=True)
        return a_obs, c_obs, rewards, dones.astype(np.float32)


def load_specialist_teachers(device: torch.device) -> Dict[str, FrozenJsonTeacher]:
    """Loads the 4 existing trained specialists as frozen teachers for Phase-1 distillation."""
    mapping = {
        "walk": ARTIFACTS_DIR / "policy_walk_bamv2_test.json",
        "wallclimb": ARTIFACTS_DIR / "policy_wallclimb_bamv2_test.json",
        "squeeze": ARTIFACTS_DIR / "policy_squeeze_bamv2_test.json",
        "descent": ARTIFACTS_DIR / "policy_descent_bamv2_test.json",
    }
    teachers: Dict[str, FrozenJsonTeacher] = {}
    for name, path in mapping.items():
        if path.exists():
            teachers[name] = FrozenJsonTeacher(path, device=device)
    return teachers


def backup_existing_specialists() -> None:
    backup_dir = ARTIFACTS_DIR / "backups_specialists"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "policy_walk_bamv2_test.json",
        "policy_wallclimb_bamv2_test.json",
        "policy_squeeze_bamv2_test.json",
        "policy_descent_bamv2_test.json",
    ):
        src = ARTIFACTS_DIR / fname
        dst = backup_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


@torch.no_grad()
def evaluate_unified_suite(
    model: UnifiedActorCritic,
    actor_rms: RunningMeanStd,
    device: torch.device,
    episodes: int = 16,
    delay_steps: int = 1,
    eval_env: Optional[BatchedUnifiedParkourBamV3Env] = None,
    stress: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    Runs all 8 parkour scenarios IN PARALLEL in a single `(8 * episodes)` vectorized rollout
    using ONLY the single unified policy with ZERO mode switching and ZERO `command_pose` hints!
    When `stress=True`, enables Domain Randomization + sensor noise (sim-to-real stress eval).
    """
    model.eval()
    obs_mean = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
    obs_std = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)

    scenarios = [
        # (name, lane_idx, zone_id, start_x, pass_x, max_steps, cmd_vx)
        ("flat", 0, ZONE_FLAT_TURN, -1.80, -0.95, 220, 0.28),
        ("rubble", 0, ZONE_RUBBLE, 0.32, 1.44, 340, 0.28),
        ("tunnel_40cm", 0, ZONE_TUNNEL_40, 1.52, 2.68, 300, 0.28),
        ("stairs_gap", 0, ZONE_STAIRS_GAP, 2.82, 4.35, 560, 0.28),
        ("slit_28cm", 2, ZONE_SQUEEZE, -0.05, 1.02, 360, 0.28),
        ("roof_108mm", 4, ZONE_SQUEEZE, -0.05, 0.98, 340, 0.28),
        ("wall_96mm", 8, ZONE_WALLCLIMB, 0.02, 0.62, 340, 0.30),
        ("descent_scree_24cm", 14, ZONE_DESCENT, 0.08, 1.72, 440, 0.28),
    ]
    n_sc = len(scenarios)
    total_e = n_sc * episodes
    if eval_env is None or eval_env.num_envs != total_e:
        eval_env = BatchedUnifiedParkourBamV3Env(num_envs=total_e, num_threads=min(20, total_e), seed=777, device=device)
    eval_env.randomize_model_dynamics(stress)

    sc_max_steps = np.zeros(total_e, dtype=np.int32)
    sc_pass_x = np.zeros(total_e, dtype=np.float64)
    sc_cmd_vx = np.zeros(total_e, dtype=np.float32)

    for s_idx, (_, lane_idx, zone_id, start_x, pass_x, m_steps, cmd_vx) in enumerate(scenarios):
        ids = np.arange(s_idx * episodes, (s_idx + 1) * episodes)
        eval_env.reset_envs(
            ids,
            randomize=False,
            fixed_zone=zone_id,
            fixed_lane=lane_idx,
            fixed_sx=start_x,
            fixed_cmd=[cmd_vx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        if episodes > 1:
            eval_env.states[ids, 2] += np.linspace(-0.03, 0.03, episodes)
            eval_env.prev_torso_x[ids] = eval_env.states[ids, 1]
        sc_max_steps[ids] = m_steps
        sc_pass_x[ids] = pass_x
        sc_cmd_vx[ids] = cmd_vx

    seed_z = eval_env.terrain_gpu.get_terrain_z(eval_env.states[:, 1], eval_env.states[:, 2])
    eval_env.tof_mem.reset_envs(np.arange(total_e), eval_env.states[:, 1], eval_env.states[:, 2], eval_env.sim_time, seed_support_z=seed_z)
    eval_env.tof_mem.update_from_front_tof_rays(eval_env.states[:, 1:4], eval_env.states[:, 4:8], eval_env.sim_time, add_noise=stress)
    eval_env.action_delay_steps[:] = int(delay_steps)

    start_x_all = eval_env.states[:, 1].copy()
    max_x = start_x_all.copy()
    alive = np.ones(total_e, dtype=bool)
    vx_acc = np.zeros(total_e, dtype=np.float64)
    edge_acc = np.zeros(total_e, dtype=np.float64)
    slip_acc = np.zeros(total_e, dtype=np.float64)
    slip_steps = np.zeros(total_e, dtype=np.int32)
    energy_j = np.zeros(total_e, dtype=np.float64)
    peak_tau_env = np.zeros(total_e, dtype=np.float64)
    min_veff_env = np.full(total_e, 12.8, dtype=np.float64)
    active_steps = np.zeros(total_e, dtype=np.int32)
    prev_fx, prev_fy, prev_contacts = None, None, None
    robot_weight_n = float(np.sum(eval_env.model.body_mass)) * 9.81
    yc_all = eval_env._lane_yc[eval_env.env_lane]
    horizon = int(np.max(sc_max_steps))

    for step_t in range(horizon):
        in_window = step_t < sc_max_steps
        eval_env._update_lane_heading_commands()
        eval_env.commands[:, 0] = sc_cmd_vx
        eval_env.commands[:, 3:7] = 0.0  # strictly zero mode hints!

        a_obs, _ = eval_env.get_observations(add_noise=stress)
        na = torch.clamp((torch.tensor(a_obs, dtype=torch.float32, device=device) - obs_mean) / obs_std, -5.0, 5.0)
        act = torch.clamp(model(na), -1.0, 1.0).cpu().numpy()

        act18 = act[:, :18].astype(np.float64)
        warp = act[:, 18].astype(np.float64)
        cmd_pd = np.clip(
            eval_env.default_pose[None, :] + act18 * eval_env.action_scale,
            eval_env.joint_limits_low[None, :],
            eval_env.joint_limits_high[None, :],
        )
        eval_env.action_buf[:, 1:, :] = eval_env.action_buf[:, :-1, :]
        eval_env.action_buf[:, 0, :] = act18
        delayed = eval_env.action_buf[np.arange(total_e), eval_env.action_delay_steps]
        pd_targets = np.clip(
            eval_env.default_pose[None, :] + delayed * eval_env.action_scale,
            eval_env.joint_limits_low[None, :],
            eval_env.joint_limits_high[None, :],
        )
        sens, step_peak_tau, _, step_min_veff = _step_physics_bamv2_common(eval_env, pd_targets)

        eval_env.prev_cmd_pd_target = cmd_pd
        eval_env.has_prev_cmd_pd_target[:] = True
        eval_env.sim_time += 0.02
        eval_env.step_counts += 1

        qpos = eval_env.states[:, 1:26]
        qvel = eval_env.states[:, 26:50]
        w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        vx_b = qvel[:, 0] * np.cos(yaw) + qvel[:, 1] * np.sin(yaw)
        gz = -(w * w - x * x - y * y + z * z)

        _advance_bamv3_phase(eval_env, warp, np.ones(total_e, dtype=bool), dt=0.02)
        _update_bamv3_track_err_hist(eval_env, qpos[:, 7:25])
        eval_env.tof_mem.update_from_front_tof_rays(
            qpos[:, 0:3],
            qpos[:, 3:7],
            eval_env.sim_time,
            add_noise=stress,
            ray_dropout_prob=0.05,
            cadence_randomize=stress,
        )

        fx, fy, fz = sens[:, 0:18:3], sens[:, 1:18:3], sens[:, 2:18:3]
        gz_f = eval_env.terrain_gpu.get_terrain_z(fx, fy)
        contacts = fz < (gz_f + 0.017)
        er, _ = eval_env.terrain_gpu.compute_foothold_edge_roughness(fx, fy, delta=0.025)
        foot_edge_frac = np.mean(np.where(contacts, er > 0.014, False), axis=-1)

        eval_env.prev_actions = act18.astype(np.float32)
        local_floor_z = eval_env.terrain_gpu.get_terrain_z(qpos[:, 0], qpos[:, 1])
        sup_mean_z = np.mean(gz_f, axis=-1)
        min_safe_z = np.minimum(local_floor_z, sup_mean_z) + 0.014
        still_ok = (qpos[:, 2] >= min_safe_z) & np.isfinite(qpos[:, 2]) & (gz < -0.32) & (np.abs(qpos[:, 1] - yc_all) < 0.62)
        alive = np.where(in_window, alive & still_ok, alive)
        active_now = in_window & alive
        max_x = np.where(active_now, np.maximum(max_x, qpos[:, 0]), max_x)
        vx_acc += np.where(active_now, vx_b, 0.0)
        edge_acc += np.where(in_window, foot_edge_frac, 0.0)
        step_p = np.sum(np.abs(eval_env.last_ctrl * eval_env.states[:, 32:50]), axis=-1) * 0.02
        energy_j += np.where(active_now, step_p, 0.0)
        peak_tau_env = np.where(active_now, np.maximum(peak_tau_env, np.max(np.abs(eval_env.last_ctrl), axis=-1)), peak_tau_env)
        min_veff_env = np.where(active_now, np.minimum(min_veff_env, step_min_veff), min_veff_env)

        if prev_fx is not None and prev_contacts is not None:
            stance_both = contacts & prev_contacts
            foot_spd_cm_s = np.hypot(fx - prev_fx, fy - prev_fy) / 0.02 * 100.0
            has_stance = np.any(stance_both, axis=-1) & active_now
            mean_step_slip = np.sum(np.where(stance_both, foot_spd_cm_s, 0.0), axis=-1) / np.maximum(1, np.sum(stance_both, axis=-1))
            slip_acc += np.where(has_stance, mean_step_slip, 0.0)
            slip_steps += has_stance.astype(np.int32)
        prev_fx, prev_fy, prev_contacts = fx.copy(), fy.copy(), contacts.copy()
        active_steps += in_window.astype(np.int32)

    results: Dict[str, Dict[str, float]] = {}
    for s_idx, (sc_name, _, _, _, _, _, _) in enumerate(scenarios):
        sl = slice(s_idx * episodes, (s_idx + 1) * episodes)
        passed = alive[sl] & (max_x[sl] >= sc_pass_x[sl])
        denom = np.maximum(1, active_steps[sl])
        dist_m = np.maximum(0.05, max_x[sl] - start_x_all[sl])
        cot = energy_j[sl] / (robot_weight_n * dist_m)
        results[sc_name] = {
            "pass_pct": round(100.0 * float(np.mean(passed)), 2),
            "upright_pct": round(100.0 * float(np.mean(alive[sl])), 2),
            "mean_end_x": round(float(np.mean(max_x[sl])), 3),
            "mean_vx": round(float(np.mean(vx_acc[sl] / denom)), 3),
            "edge_foot_pct": round(100.0 * float(np.mean(edge_acc[sl] / denom)), 2),
            "foot_slip_cm_s": round(float(np.mean(slip_acc[sl] / np.maximum(1, slip_steps[sl]))), 2),
            "cost_of_transport": round(float(np.mean(cot)), 3),
            "peak_tau": round(float(np.max(peak_tau_env[sl])), 2),
            "min_v_eff": round(float(np.min(min_veff_env[sl])), 2),
        }

    model.train()
    return results


def train_unified_bamv3(
    total_steps: int = 4_000_000,
    seed: int = 2026,
    episodes_eval: int = 16,
    num_envs: int = 512,
    resume_pt: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backup_existing_specialists()

    env = BatchedUnifiedParkourBamV3Env(num_envs=num_envs, num_threads=20, seed=seed, device=device)
    teachers = load_specialist_teachers(device)
    print(
        f"[Unified BAM v3] Device={device} | Envs={num_envs} | Loaded teachers={list(teachers.keys())} | "
        f"Obs={UNIFIED_ACTOR_DIM}D -> Act={UNIFIED_ACT_DIM}D (scale={ACTION_SCALE_UNIFIED})",
        flush=True,
    )

    model = UnifiedActorCritic(UNIFIED_ACTOR_DIM, UNIFIED_CRITIC_DIM, UNIFIED_ACT_DIM, hidden_dims=(512, 256, 128)).to(device)
    actor_rms = RunningMeanStd(shape=(UNIFIED_ACTOR_DIM,))
    critic_rms = RunningMeanStd(shape=(UNIFIED_CRITIC_DIM,))
    is_resume = resume_pt is not None and Path(resume_pt).exists()
    if is_resume:
        ckpt = torch.load(resume_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        actor_rms.mean = np.array(ckpt["mean"], dtype=np.float64)
        actor_rms.var = np.array(ckpt["var"], dtype=np.float64)
        actor_rms.count = 100000.0
        for p in model.actor_net.parameters():
            p.requires_grad_(False)
        print(f"[Unified BAM v3] Resumed fine-tune from {resume_pt} (prev steps={ckpt.get('steps', 0)}, frozen base actor_net + trainable SqueezeAdapter)", flush=True)

    rollout_steps = 24
    steps_per_update = num_envs * rollout_steps
    num_updates = max(1, total_steps // steps_per_update)
    bc_warmup_updates = 0 if is_resume else (min(75, max(25, num_updates // 3)) if len(teachers) > 0 else 0)
    fast_eval_env = BatchedUnifiedParkourBamV3Env(num_envs=8 * 8, num_threads=16, seed=777, device=device)

    actor_lr = 4.0e-4 if is_resume else 1.2e-4
    logstd_lr = 5.0e-5 if is_resume else 1.0e-4
    actor_params = (
        list(model.squeeze_gate.parameters()) + list(model.squeeze_adapter.parameters())
        if is_resume
        else list(model.actor_net.parameters()) + list(model.squeeze_gate.parameters()) + list(model.squeeze_adapter.parameters())
    )
    actor_opt = optim.Adam(actor_params, lr=1.0e-3, eps=1e-5)
    critic_opt = optim.Adam(model.critic_net.parameters(), lr=6.0e-4, eps=1e-5)
    ppo_opt = optim.Adam(
        [
            {"params": actor_params, "lr": actor_lr, "base_lr": actor_lr},
            {"params": [model.actor_logstd], "lr": logstd_lr, "base_lr": logstd_lr},
            {"params": model.critic_net.parameters(), "lr": 3.5e-4, "base_lr": 3.5e-4},
        ],
        eps=1e-5,
    )

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)
    act_swap_idx_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long, device=device)
    act_mirror_signs_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32, device=device)

    out_paths = [
        ARTIFACTS_DIR / "policy_unified_bamv3_test.json",
        CAD_ASSETS_DIR / "policy_unified_bamv3_test.json",
    ]
    ckpt_path = ARTIFACTS_DIR / "policy_unified_bamv3_best.pt"

    cur_a_obs, cur_c_obs = env.get_observations(add_noise=True)
    critic_rms.update(cur_c_obs)

    # Pre-warm actor_rms with 15 rollouts under teachers BEFORE training weights so input normalization is rock-solid!
    if (not is_resume) and len(teachers) > 0:
        for _ in range(15):
            for _ in range(rollout_steps):
                actor_rms.update(cur_a_obs)
                critic_rms.update(cur_c_obs)
                t_act = env.compute_multi_teacher_targets(cur_a_obs, teachers)
                cur_a_obs, cur_c_obs, _, _ = env.step(t_act.cpu().numpy(), apply_pushes=False)
        actor_rms.var = np.maximum(actor_rms.var, 1e-4)

    global_steps = 0
    best_mean_pass = -1.0
    anchor_model = None
    if is_resume:
        import copy
        anchor_model = copy.deepcopy(model).eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        suite_init = evaluate_unified_suite(model, actor_rms, device, episodes=8, delay_steps=1, eval_env=fast_eval_env, stress=True)
        best_mean_pass = float(np.mean([v["pass_pct"] for v in suite_init.values()]))
        print(f"    >>> [RESUME BASELINE STRESS] MeanPass={best_mean_pass:.1f}%", flush=True)
    t0 = time.time()

    # --- Phase 1A: Pure Multi-Epoch Multi-Teacher DAgger/BC (frozen actor_rms) ---
    if bc_warmup_updates > 0:
        print(f"[Phase 1A] Running {bc_warmup_updates} Multi-Teacher DAgger/BC updates (4 epochs/upd, frozen obs_rms)...", flush=True)
        for w_upd in range(1, bc_warmup_updates + 1):
            lr_bc = 1.0e-3 * max(0.15, 1.0 - 0.85 * (w_upd / bc_warmup_updates))
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_bc

            ro_a = torch.zeros((rollout_steps, num_envs, UNIFIED_ACTOR_DIM), dtype=torch.float32, device=device)
            ro_c = torch.zeros((rollout_steps, num_envs, UNIFIED_CRITIC_DIM), dtype=torch.float32, device=device)
            ro_targ = torch.zeros((rollout_steps, num_envs, UNIFIED_ACT_DIM), dtype=torch.float32, device=device)
            ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
            ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
            ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)

            beta_teacher = max(0.15, 1.0 - 0.85 * (w_upd / bc_warmup_updates))
            for step in range(rollout_steps):
                critic_rms.update(cur_c_obs)
                na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
                nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
                t_act = env.compute_multi_teacher_targets(cur_a_obs, teachers)
                with torch.no_grad():
                    s_act = torch.clamp(model(na_t), -1.0, 1.0)
                    val_t = model.get_value(nc_t).squeeze(-1)
                    exec_act = beta_teacher * t_act + (1.0 - beta_teacher) * s_act

                next_a, next_c, rew_np, done_np = env.step(exec_act.cpu().numpy(), apply_pushes=False)
                ro_a[step] = na_t
                ro_c[step] = nc_t
                ro_targ[step] = t_act
                ro_val[step] = val_t
                trunc_t = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
                ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device) + 0.99 * val_t * trunc_t
                ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
                cur_a_obs, cur_c_obs = next_a, next_c

            with torch.no_grad():
                nv_last = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
                adv = torch.zeros_like(ro_rew)
                gae = 0.0
                for t in reversed(range(rollout_steps)):
                    nonterm = 1.0 - ro_done[t]
                    nv = nv_last if t == rollout_steps - 1 else ro_val[t + 1]
                    delta = ro_rew[t] + 0.99 * nv * nonterm - ro_val[t]
                    adv[t] = gae = delta + 0.99 * 0.95 * nonterm * gae
                ret = adv + ro_val

            b_a = ro_a.reshape(-1, UNIFIED_ACTOR_DIM)
            b_c = ro_c.reshape(-1, UNIFIED_CRITIC_DIM)
            b_t = ro_targ.reshape(-1, UNIFIED_ACT_DIM)
            b_ret = ret.reshape(-1)
            obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
            obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)

            bc_loss_val = 0.0
            for _ in range(4):
                perm = torch.randperm(b_a.shape[0], device=device)
                for s0 in range(0, b_a.shape[0], 1024):
                    mb = perm[s0 : s0 + 1024]
                    pred = model(b_a[mb])
                    bc_loss = torch.mean((pred - b_t[mb]) ** 2)
                    mir_loss = compute_unified_bamv3_mirror_loss(
                        model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t
                    )
                    actor_opt.zero_grad()
                    (bc_loss + 0.08 * mir_loss).backward()
                    nn.utils.clip_grad_norm_(actor_params, 1.0)
                    actor_opt.step()

                    v_pred = model.get_value(b_c[mb]).squeeze(-1)
                    v_loss = 0.5 * torch.mean((v_pred - b_ret[mb]) ** 2)
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
                    critic_opt.step()
                    bc_loss_val = float(bc_loss.item())

            if w_upd % 15 == 0 or w_upd == bc_warmup_updates:
                sps = int((w_upd * steps_per_update) / max(1e-3, time.time() - t0))
                print(f"  [Warmup {w_upd:2d}/{bc_warmup_updates}] BC_MSE={bc_loss_val:.5f} | Vx={env.last_vx_b:+.2f} | {sps:,} sps", flush=True)
        # Checkpoint & evaluate right after Phase 1A DAgger before PPO begins
        suite_bc = evaluate_unified_suite(model, actor_rms, device, episodes=8, delay_steps=1, eval_env=fast_eval_env)
        mean_bc = float(np.mean([v["pass_pct"] for v in suite_bc.values()]))
        summary_bc = " | ".join(f"{k}:{v['pass_pct']:.0f}%" for k, v in suite_bc.items())
        print(f"    >>> [POST-DAGGER EVAL] MeanPass={mean_bc:.1f}% ({summary_bc})", flush=True)
        best_mean_pass = mean_bc
        torch.save({"model": model.state_dict(), "mean": actor_rms.mean.copy(), "var": actor_rms.var.copy(), "steps": global_steps}, ckpt_path)
        export_unified_bamv3_policy(model, actor_rms, DEFAULT_YAML, out_paths, global_steps)

    # --- Phase 2: Gentle Sim2Real PPO Polish + Annealed Multi-Teacher Anchor ---
    t_ppo = time.time()
    for upd in range(1, num_updates + 1):
        prog = (upd - 1) / max(1.0, float(num_updates))
        lr_mult = max(0.20, 1.0 - 0.80 * prog)
        for pg in ppo_opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        # Maintain gentle teacher anchor: all-zones on fresh training; slit-teacher + frozen-anchor retention during fine-tune
        bc_coef = (
            (0.12 + 0.48 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog / 0.85))))
            if ((not is_resume) and len(teachers) > 0)
            else (3.5 * (1.0 - 0.3 * prog) if (is_resume and "squeeze" in teachers) else 0.0)
        )
        env.randomize_model_dynamics(True)

        ro_a = torch.zeros((rollout_steps, num_envs, UNIFIED_ACTOR_DIM), dtype=torch.float32, device=device)
        ro_a_raw = np.zeros((rollout_steps, num_envs, UNIFIED_ACTOR_DIM), dtype=np.float32) if not is_resume else None
        ro_c = torch.zeros((rollout_steps, num_envs, UNIFIED_CRITIC_DIM), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, num_envs, UNIFIED_ACT_DIM), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        ro_targ = torch.zeros((rollout_steps, num_envs, UNIFIED_ACT_DIM), dtype=torch.float32, device=device) if bc_coef > 0.0 else None
        ro_bc_mask = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=device) if (is_resume and bc_coef > 0.0) else None
        ro_slit_mask = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=device) if (is_resume and bc_coef > 0.0) else None

        for step in range(rollout_steps):
            critic_rms.update(cur_c_obs)
            na_t = torch.tensor(actor_rms.normalize(cur_a_obs), dtype=torch.float32, device=device)
            nc_t = torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)
            if ro_targ is not None:
                t_targets = env.compute_multi_teacher_targets(cur_a_obs, teachers)
                if ro_bc_mask is not None and anchor_model is not None:
                    with torch.no_grad():
                        anch_targets = torch.clamp(anchor_model(na_t), -1.0, 1.0)
                    slit_m = (env.env_zone == ZONE_SQUEEZE) & np.isin(env.env_lane, [1, 2, 3])
                    non_sqz_m = env.env_zone != ZONE_SQUEEZE
                    slit_t = torch.from_numpy(slit_m).to(device)
                    ro_targ[step] = torch.where(slit_t[:, None], t_targets, anch_targets)
                    ro_bc_mask[step] = torch.from_numpy(slit_m | non_sqz_m).to(device)
                    if ro_slit_mask is not None:
                        ro_slit_mask[step] = slit_t
                else:
                    ro_targ[step] = t_targets

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(na_t, nc_t)

            next_a, next_c, rew_np, done_np = env.step(act_t.cpu().numpy(), apply_pushes=True)
            ro_a[step] = na_t
            if ro_a_raw is not None:
                ro_a_raw[step] = cur_a_obs
            ro_c[step] = nc_t
            ro_act[step] = act_t
            ro_lp[step] = lp_t
            ro_val[step] = val_t
            trunc_t = torch.tensor(env.last_truncated, dtype=torch.float32, device=device)
            ro_rew[step] = torch.tensor(rew_np, dtype=torch.float32, device=device) + 0.99 * val_t * trunc_t
            ro_done[step] = torch.tensor(done_np, dtype=torch.float32, device=device)
            cur_a_obs, cur_c_obs = next_a, next_c

        global_steps += steps_per_update

        with torch.no_grad():
            next_val = model.get_value(torch.tensor(critic_rms.normalize(cur_c_obs), dtype=torch.float32, device=device)).squeeze(-1)
            adv = torch.zeros_like(ro_rew)
            lastgaelam = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                delta = ro_rew[t] + 0.99 * nv * nonterm - ro_val[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            ret = adv + ro_val

        b_a = ro_a.reshape(-1, UNIFIED_ACTOR_DIM)
        b_c = ro_c.reshape(-1, UNIFIED_CRITIC_DIM)
        b_act = ro_act.reshape(-1, UNIFIED_ACT_DIM)
        b_lp = ro_lp.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)
        b_targ = ro_targ.reshape(-1, UNIFIED_ACT_DIM) if ro_targ is not None else None
        b_bc_mask = ro_bc_mask.reshape(-1) if ro_bc_mask is not None else None
        b_slit_mask = ro_slit_mask.reshape(-1) if ro_slit_mask is not None else None

        obs_mean_t = torch.tensor(actor_rms.mean, dtype=torch.float32, device=device)
        obs_std_t = torch.tensor(np.sqrt(actor_rms.var + 1e-8), dtype=torch.float32, device=device)

        with torch.no_grad():
            y_pred = ro_val.reshape(-1)
            var_y = torch.var(b_ret)
            explained_var = float(1.0 - torch.var(b_ret - y_pred) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0
        kl_acc, clip_acc, mb_count = 0.0, 0.0, 0

        for _ in range(4):
            perm = torch.randperm(b_a.shape[0], device=device)
            for s0 in range(0, b_a.shape[0], 1536):
                mb = perm[s0 : s0 + 1536]
                _, new_lp, entropy, new_val = model.get_action_and_value(b_a[mb], b_c[mb], b_act[mb])
                logratio = new_lp - b_lp[mb]
                ratio = logratio.exp()

                with torch.no_grad():
                    kl_acc += float(((ratio - 1.0) - logratio).mean().item())
                    clip_acc += float(((ratio - 1.0).abs() > 0.20).float().mean().item())
                    mb_count += 1

                mb_adv = b_adv[mb]
                if b_slit_mask is not None:
                    # Do not let PPO policy gradient fight the tucked-leg squeeze teacher on slit lanes!
                    mb_adv = torch.where(b_slit_mask[mb], torch.zeros_like(mb_adv), mb_adv)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 0.80, 1.20)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                mir_loss = compute_unified_bamv3_mirror_loss(
                    model, b_a[mb], obs_mean_t, obs_std_t, swap_idx_t, mirror_signs_t, act_swap_idx_t, act_mirror_signs_t
                )

                pred_mean, gate_logits, ad_out = model.forward_with_gate(b_a[mb])
                oob_loss = 0.05 * torch.mean(torch.clamp(torch.abs(pred_mean) - 1.0, min=0.0) ** 2)
                loss = pg_loss + 0.5 * v_loss - 0.004 * entropy.mean() + 0.35 * mir_loss + oob_loss
                if b_targ is not None and bc_coef > 0.0:
                    if b_bc_mask is not None:
                        mb_mask = b_bc_mask[mb]
                        if torch.any(mb_mask):
                            mse_per_sample = ((pred_mean - b_targ[mb]) ** 2).mean(dim=-1)
                            if b_slit_mask is not None:
                                slit_mb = b_slit_mask[mb]
                                non_slit_mb = mb_mask & (~slit_mb)
                                w_bc = torch.where(slit_mb, torch.full_like(mse_per_sample, 2.5), torch.where(non_slit_mb, torch.ones_like(mse_per_sample), torch.zeros_like(mse_per_sample)))
                                loss = loss + bc_coef * (mse_per_sample * w_bc).sum() / torch.clamp(mb_mask.float().sum(), min=1.0)
                                raw_mb = b_a[mb] * obs_std_t + obs_mean_t
                                tc_lr_min = torch.minimum(raw_mb[:, 250], raw_mb[:, 251])
                                gate_target = (slit_mb & (tc_lr_min < 0.26)).float()
                                pos_w = torch.tensor([10.0], device=device)
                                gate_bce = nn.functional.binary_cross_entropy_with_logits(gate_logits[mb_mask], gate_target[mb_mask], pos_weight=pos_w)
                                loss = loss + 2.50 * gate_bce + 0.35 * (torch.sigmoid(gate_logits[non_slit_mb]) ** 2).mean() if torch.any(non_slit_mb) else loss + 2.50 * gate_bce
                            else:
                                loss = loss + bc_coef * mse_per_sample[mb_mask].mean()
                    else:
                        loss = loss + bc_coef * torch.mean((pred_mean - b_targ[mb]) ** 2)

                ppo_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.75)
                ppo_opt.step()

        if ro_a_raw is not None:
            actor_rms.update(ro_a_raw.reshape(-1, UNIFIED_ACTOR_DIM))
            actor_rms.var = np.maximum(actor_rms.var, 1e-4)

        if upd % 20 == 0 or upd == num_updates:
            sps = int(global_steps / max(1e-3, time.time() - t_ppo))
            mean_r = float(ro_rew.mean().item())
            mean_kl = kl_acc / max(1, mb_count)
            mean_clip = clip_acc / max(1, mb_count)
            print(
                f"  [PPO {upd:3d}/{num_updates} | {global_steps/1e6:.2f}M] R={mean_r:+.2f} | EV={explained_var:+.2f} "
                f"| KL={mean_kl:.4f} | Clip={mean_clip:.2f} | Vx={env.last_vx_b:+.2f} "
                f"| Edge={env.last_edge_foot_rate*100:4.1f}% | WarpStd={env.last_phase_warp_std:.2f} | BC={bc_coef:.2f} | {sps:,} sps",
                flush=True,
            )

        eval_every = 20 if is_resume else 65
        if upd % eval_every == 0 or upd == num_updates:
            suite_20 = evaluate_unified_suite(model, actor_rms, device, episodes=8, delay_steps=1, eval_env=fast_eval_env, stress=is_resume)
            mean_pass = float(np.mean([v["pass_pct"] for v in suite_20.values()]))
            summary = " | ".join(f"{k}:{v['pass_pct']:.0f}%" for k, v in suite_20.items())
            print(f"    >>> [EVAL @ {global_steps/1e6:.2f}M] MeanPass={mean_pass:.1f}% ({summary})", flush=True)
            if mean_pass >= best_mean_pass:
                best_mean_pass = mean_pass
                torch.save(
                    {
                        "model": model.state_dict(),
                        "mean": actor_rms.mean.copy(),
                        "var": actor_rms.var.copy(),
                        "steps": global_steps,
                    },
                    ckpt_path,
                )
                export_unified_bamv3_policy(model, actor_rms, DEFAULT_YAML, out_paths, global_steps)

    if ckpt_path.exists():
        best = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        actor_rms.mean = best["mean"]
        actor_rms.var = best["var"]
        export_unified_bamv3_policy(model, actor_rms, DEFAULT_YAML, out_paths, int(best["steps"]))

    total_elapsed = round(time.time() - t0, 2)
    eval_20ms = evaluate_unified_suite(model, actor_rms, device, episodes=episodes_eval, delay_steps=1)
    eval_40ms = evaluate_unified_suite(model, actor_rms, device, episodes=episodes_eval, delay_steps=2)

    report = {
        "policy": "policy_unified_bamv3_test.json",
        "obs_dim": UNIFIED_ACTOR_DIM,
        "act_dim": UNIFIED_ACT_DIM,
        "action_scale": ACTION_SCALE_UNIFIED,
        "hidden_dims": [512, 256, 128],
        "total_steps": global_steps,
        "train_time_sec": total_elapsed,
        "mean_sps": int(global_steps / max(1e-3, time.time() - t_ppo)),
        "eval_20ms": eval_20ms,
        "eval_40ms": eval_40ms,
    }
    report_path = ARTIFACTS_DIR / "unified_bamv3_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Unified BAM v3] Saved policy -> {out_paths[1]} and report -> {report_path} ({total_elapsed:.1f}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate Unified Parkour BAM v3 (253D -> 19D)")
    parser.add_argument("--steps", type=int, default=4_000_000)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--stress-eval", action="store_true", help="Enable sensor noise + domain randomization during eval")
    parser.add_argument("--resume", type=Path, default=None, help="Resume/fine-tune from an existing .pt checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval_only:
        pol_path = ARTIFACTS_DIR / "policy_unified_bamv3_test.json"
        if not pol_path.exists():
            raise FileNotFoundError(f"Unified policy not found at {pol_path}")
        art = json.loads(pol_path.read_text(encoding="utf-8"))
        m = art["manifest"]
        w = art["weights"]
        model = UnifiedActorCritic(UNIFIED_ACTOR_DIM, UNIFIED_CRITIC_DIM, UNIFIED_ACT_DIM, hidden_dims=(512, 256, 128)).to(device)
        lin_layers = [mod for mod in model.actor_net if isinstance(mod, nn.Linear)]
        ad_layers = [mod for mod in model.squeeze_adapter if isinstance(mod, nn.Linear)]
        with torch.no_grad():
            for idx, lin in enumerate(lin_layers):
                lin.weight.copy_(torch.tensor(w[f"layer_{idx}_w"], dtype=torch.float32, device=device))
                lin.bias.copy_(torch.tensor(w[f"layer_{idx}_b"], dtype=torch.float32, device=device))
            if "adapter_gate_w" in w:
                model.squeeze_gate.weight.copy_(torch.tensor(w["adapter_gate_w"], dtype=torch.float32, device=device))
                model.squeeze_gate.bias.copy_(torch.tensor(w["adapter_gate_b"], dtype=torch.float32, device=device))
                for idx, lin in enumerate(ad_layers):
                    lin.weight.copy_(torch.tensor(w[f"adapter_{idx}_w"], dtype=torch.float32, device=device))
                    lin.bias.copy_(torch.tensor(w[f"adapter_{idx}_b"], dtype=torch.float32, device=device))
        rms = RunningMeanStd(shape=(UNIFIED_ACTOR_DIM,))
        rms.mean = np.array(m["normalizer"]["mean"], dtype=np.float64)
        rms.var = np.array(m["normalizer"]["var"], dtype=np.float64)
        res20 = evaluate_unified_suite(model, rms, device, episodes=args.episodes, delay_steps=1, stress=args.stress_eval)
        res40 = evaluate_unified_suite(model, rms, device, episodes=args.episodes, delay_steps=2, stress=args.stress_eval)
        print(json.dumps({"stress_eval": args.stress_eval, "eval_20ms": res20, "eval_40ms": res40}, indent=2))
        return

    train_unified_bamv3(total_steps=args.steps, seed=args.seed, episodes_eval=args.episodes, num_envs=args.envs, resume_pt=args.resume)


if __name__ == "__main__":
    main()
