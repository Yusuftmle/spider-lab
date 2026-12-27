"""
Stage 2: Online DAgger + MTS + TBPTT GRU Student Distiller
==========================================================
Distills the frozen Privileged Oracle Teacher (`oracle_teacher_bamv2.pt`) into a
realistic-sensor GRU Student (`hidden_size=128`) using:
  - Online DAgger + Mixture of Teacher & Student (MTS, beta: 0.8 -> 0.0)
  - done-masked Truncated BPTT (T = 24 steps = 0.48s)
  - Realistic VL53L8CX 8x8 ToF noise + dropout (-1.0 sentinel + 64D validity mask)
  - Exports `artifacts/policies/policy_oracle_gru_test.json` (Schema + SHA256 sealed)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_hexapod_oracle_teacher import (
    DEFAULT_TEACHER_CKPT,
    ORACLE_OBS_DIM,
    OracleTeacherActorCritic,
    build_oracle_obs,
)
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    ACTION_SCALE_UNIFIED,
    ARTIFACTS_DIR,
    BatchedUnifiedParkourBamV3Env,
    DEFAULT_YAML,
    FrozenJsonTeacher,
    SCHEMA_PATH,
    UNIFIED_ACT_DIM,
)
from packages.algos.ppo.ppo import RunningMeanStd
from packages.core.validator import compute_dict_sha256, compute_file_sha256, validate_policy_artifact

# Student obs: proprio (69) + raw 9x7 ToF (63) + validity_mask (63) + side/ceil ToF (3) = 198D
STUDENT_OBS_DIM = 198
GRU_HIDDEN_SIZE = 128
DEFAULT_STUDENT_JSON = ARTIFACTS_DIR / "policies" / "policy_oracle_gru_test.json"


class StudentGruPolicy(nn.Module):
    """Encoder (Linear+ELU) -> GRU(128) -> MLP Head (Linear+ELU -> Linear)."""

    def __init__(
        self,
        obs_dim: int = STUDENT_OBS_DIM,
        enc_dim: int = 256,
        hidden_size: int = GRU_HIDDEN_SIZE,
        head_dim: int = 128,
        act_dim: int = UNIFIED_ACT_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.enc_dim = enc_dim
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.act_dim = act_dim

        self.fc_in = nn.Linear(obs_dim, enc_dim)
        self.gru = nn.GRU(enc_dim, hidden_size, batch_first=True)
        self.fc_mid = nn.Linear(hidden_size, head_dim)
        self.fc_out = nn.Linear(head_dim, act_dim)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.02)

    def forward_step(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step inference: x `(N, obs_dim)`, h `(1, N, H)` -> action `(N, act_dim)`, h_next `(1, N, H)`."""
        e = F.elu(self.fc_in(x)).unsqueeze(1)
        g, h_next = self.gru(e, h)
        mid = F.elu(self.fc_mid(g.squeeze(1)))
        return self.fc_out(mid), h_next

    def forward_seq(self, x_seq: torch.Tensor, h0: torch.Tensor, done_seq: torch.Tensor) -> torch.Tensor:
        """
        TBPTT sequence forward with per-step `done` hidden-state zeroing.
        x_seq: `(N, T, obs_dim)`, h0: `(1, N, H)`, done_seq: `(N, T)`
        """
        N, T, _ = x_seq.shape
        h = h0
        outs = []
        for t in range(T):
            e = F.elu(self.fc_in(x_seq[:, t, :])).unsqueeze(1)
            g, h = self.gru(e, h)
            mid = F.elu(self.fc_mid(g.squeeze(1)))
            outs.append(self.fc_out(mid))
            # Zero hidden state where episode ended
            mask = (1.0 - done_seq[:, t]).view(1, N, 1)
            h = h * mask
        return torch.stack(outs, dim=1)


@torch.no_grad()
def build_student_obs(
    env: BatchedUnifiedParkourBamV3Env,
    unified_obs_np: np.ndarray,
    add_sensor_noise: bool = True,
) -> torch.Tensor:
    """
    Extracts realistic sensor-only Student observation `(N, 198)` from `BatchedUnifiedParkourBamV3Env`:
      - `proprio` (69D)
      - `tof_9x7` (63D) + `validity_mask` (63D) with `-1.0` dropout sentinel (never `0.0`)
      - `side_ceil` (3D)
    """
    dev = env.device
    N = env.num_envs
    proprio = torch.from_numpy(unified_obs_np[:, :69]).to(dev, dtype=torch.float32)

    # Extract 63D front 9x7 ToF grid from unified_obs_np (indices 69..132)
    tof_raw = torch.from_numpy(unified_obs_np[:, 69:132]).to(dev, dtype=torch.float32)
    valid_mask = torch.ones((N, 63), dtype=torch.float32, device=dev)

    if add_sensor_noise:
        # Distance-scaled Gaussian noise + 8% random pixel dropout (-1.0 sentinel)
        noise = torch.randn_like(tof_raw) * (0.005 + 0.015 * torch.abs(tof_raw))
        tof_raw = tof_raw + noise
        drop = torch.rand((N, 63), device=dev) < 0.08
        valid_mask = torch.where(drop, torch.zeros_like(valid_mask), valid_mask)
        tof_raw = torch.where(drop, torch.full_like(tof_raw, -1.0), tof_raw)

    side_ceil = torch.from_numpy(unified_obs_np[:, 250:253]).to(dev, dtype=torch.float32)
    return torch.cat([proprio, tof_raw, valid_mask, side_ceil], dim=-1)


def export_student_gru_json(
    student: StudentGruPolicy,
    rms: RunningMeanStd,
    out_path: Path = DEFAULT_STUDENT_JSON,
    robot_hash: str | None = None,
) -> Path:
    if robot_hash is None:
        robot_hash = compute_file_sha256(DEFAULT_YAML)
    weights = {
        "layer_0_w": student.fc_in.weight.detach().cpu().numpy().tolist(),
        "layer_0_b": student.fc_in.bias.detach().cpu().numpy().tolist(),
        "layer_1_w_ih": student.gru.weight_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_w_hh": student.gru.weight_hh_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_ih": student.gru.bias_ih_l0.detach().cpu().numpy().tolist(),
        "layer_1_b_hh": student.gru.bias_hh_l0.detach().cpu().numpy().tolist(),
        "layer_2_w": student.fc_mid.weight.detach().cpu().numpy().tolist(),
        "layer_2_b": student.fc_mid.bias.detach().cpu().numpy().tolist(),
        "layer_3_w": student.fc_out.weight.detach().cpu().numpy().tolist(),
        "layer_3_b": student.fc_out.bias.detach().cpu().numpy().tolist(),
    }

    manifest = {
        "schema_version": 1,
        "robot": "hexapod_cad_compact",
        "robot_hash": robot_hash,
        "kind": "perpetual",
        "slot": "oracle_gru_test",
        "description": "Stage 2 Online DAgger + TBPTT GRU Student (isolated TEST: ORACLE GRU)",
        "obs_spec": [
            {"term": "proprio", "dim": 69},
            {"term": "tof_9x7_raw", "dim": 63},
            {"term": "tof_9x7_valid_mask", "dim": 63},
            {"term": "tof_clearances", "dim": 3},
        ],
        "action_spec": {
            "type": "pd_target_offset",
            "scale": ACTION_SCALE_UNIFIED,
            "clip": 1.0,
            "dim": UNIFIED_ACT_DIM,
        },
        "normalizer": {
            "mean": rms.mean.astype(float).tolist(),
            "var": rms.var.astype(float).tolist(),
            "eps": 1e-8,
        },
        "control": {"physics_dt": 0.005, "decimation": 4},
        "network": {
            "layers": [
                {"type": "dense", "units": student.enc_dim, "act": "elu"},
                {"type": "gru", "hidden_size": student.hidden_size, "gate_order": "rzn"},
                {"type": "dense", "units": student.head_dim, "act": "elu"},
                {"type": "dense", "units": student.act_dim, "act": "linear"},
            ]
        },
        "weights_sha256": compute_dict_sha256(weights),
    }

    artifact = {"manifest": manifest, "weights": weights}
    validate_policy_artifact(artifact, expected_robot_hash=robot_hash, schema_path=SCHEMA_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact), encoding="utf-8")
    print(f"[GRUStudent] Exported & validated -> {out_path}")
    return out_path


def distill_gru_student(
    teacher_ckpt: Path = DEFAULT_TEACHER_CKPT,
    json_teacher_path: Path | None = None,
    num_envs: int = 256,
    num_iters: int = 120,
    tbptt_len: int = 24,
    lr: float = 3e-4,
    out_path: Path = DEFAULT_STUDENT_JSON,
    device_str: str = "cuda",
) -> Path:
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    use_json_teacher = json_teacher_path is not None and json_teacher_path.exists()
    if use_json_teacher:
        teacher = FrozenJsonTeacher(json_teacher_path, device=device)
        print(f"[GRUStudent] Using FrozenJsonTeacher: {json_teacher_path}")
    else:
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        teacher = OracleTeacherActorCritic(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"]).to(device)
        teacher.load_state_dict(ckpt["model_state"])
        teacher.eval()
        t_mean = torch.from_numpy(ckpt["rms_mean"]).to(device, dtype=torch.float32)
        t_var = torch.from_numpy(ckpt["rms_var"]).to(device, dtype=torch.float32)

    env = BatchedUnifiedParkourBamV3Env(num_envs=num_envs, device=device)
    student = StudentGruPolicy().to(device)
    rms = RunningMeanStd(shape=(STUDENT_OBS_DIM,))
    optimizer = optim.Adam(student.parameters(), lr=lr, eps=1e-5)

    env.reset_envs(np.arange(num_envs))
    obs_raw, _ = env.get_observations(add_noise=True)
    h_rollout = torch.zeros((1, num_envs, GRU_HIDDEN_SIZE), device=device)

    print(f"[GRUStudent] Starting Stage 2 DAgger+TBPTT on {device} | envs={num_envs} | iters={num_iters}")
    t0 = time.time()

    for it in range(1, num_iters + 1):
        beta = max(0.0, 0.8 * (1.0 - it / max(1, int(0.75 * num_iters))))

        s_obs_seq = torch.zeros((num_envs, tbptt_len, STUDENT_OBS_DIM), device=device)
        t_act_seq = torch.zeros((num_envs, tbptt_len, UNIFIED_ACT_DIM), device=device)
        done_seq = torch.zeros((num_envs, tbptt_len), device=device)
        h0 = h_rollout.detach()

        for t in range(tbptt_len):
            s_obs = build_student_obs(env, obs_raw, add_sensor_noise=True)
            rms.update(s_obs.cpu().numpy())
            s_norm = torch.clamp(
                (s_obs - torch.from_numpy(rms.mean).to(device, dtype=torch.float32))
                / torch.sqrt(torch.from_numpy(rms.var).to(device, dtype=torch.float32) + 1e-8),
                -5.0,
                5.0,
            )
            s_obs_seq[:, t, :] = s_norm

            with torch.no_grad():
                if use_json_teacher:
                    u_obs = torch.from_numpy(obs_raw).to(device, dtype=torch.float32)
                    t_act = torch.clamp(teacher.act_in_unified_scale(u_obs), -1.0, 1.0)
                else:
                    o_obs = build_oracle_obs(env, obs_raw)
                    o_norm = torch.clamp((o_obs - t_mean) / torch.sqrt(t_var + 1e-8), -5.0, 5.0)
                    t_act = torch.clamp(teacher.forward_actor(o_norm), -1.0, 1.0)
                t_act_seq[:, t, :] = t_act

                s_act, h_rollout = student.forward_step(s_norm, h_rollout)
                s_act = torch.clamp(s_act, -1.0, 1.0)

                use_teacher = (torch.rand((num_envs, 1), device=device) < beta).float()
                exec_act = use_teacher * t_act + (1.0 - use_teacher) * s_act

            obs_raw, _, _, done_np = env.step(exec_act.cpu().numpy(), apply_pushes=True)
            done_t = torch.from_numpy(done_np.astype(np.float32)).to(device)
            done_seq[:, t] = done_t
            h_rollout = h_rollout * (1.0 - done_t).view(1, num_envs, 1)

        # TBPTT update
        pred_seq = student.forward_seq(s_obs_seq, h0, done_seq)
        loss = F.smooth_l1_loss(pred_seq, t_act_seq)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        if it % 10 == 0 or it == 1 or it == num_iters:
            print(f"[GRUStudent] iter={it:4d}/{num_iters} | beta={beta:.2f} | loss={float(loss.item()):.5f} | elapsed={time.time()-t0:.1f}s")

    return export_student_gru_json(student, rms, out_path=out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER_CKPT)
    parser.add_argument("--json-teacher", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--smoke", action="store_true", help="Quick 3-iter smoke run")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.smoke:
        distill_gru_student(teacher_ckpt=args.teacher, json_teacher_path=args.json_teacher, num_envs=32, num_iters=3, tbptt_len=12, device_str=args.device)
    else:
        distill_gru_student(teacher_ckpt=args.teacher, json_teacher_path=args.json_teacher, num_envs=args.num_envs, num_iters=args.iters, device_str=args.device)


if __name__ == "__main__":
    main()
