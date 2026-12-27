"""
Stage 1: Privileged Oracle Teacher Trainer (BAM v2, 19D Action Space)
=====================================================================
Trains a single privileged `[512, 256, 128]` ELU MLP Oracle Teacher from scratch
across the 15-lane unified MuJoCo C++ OpenMP parkour arena (`BatchedUnifiedParkourBamV3Env`),
using exact 3D scandots (ground + overhang ceiling), true body velocity, foot contacts,
and physics randomization parameters.

Output checkpoint: `artifacts/policies/oracle_teacher_bamv2.pt` (used by Stage 2 DAgger).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.motion_engine.train_hexapod_cad_rl import (
    _CAD_MIRROR_SIGNS,
    _LEG_SWAP_IDX,
)
from packages.algos.motion_engine.train_hexapod_parkour_sim2real_bamv2 import (
    _ACT19_MIRROR_SIGNS,
    _ACT19_SWAP_IDX,
)
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    ACTION_SCALE_UNIFIED,
    ARTIFACTS_DIR,
    BatchedUnifiedParkourBamV3Env,
    UNIFIED_ACT_DIM,
)
from packages.algos.ppo.ppo import RunningMeanStd

# Oracle obs:
#   proprio (base_ang_vel 3 + proj_grav 3 + cmd 7 + q_err 18 + dq 18 + prev_act 18 + gait_phase 2 = 69) + track_err_hist 54 = 123
#   + privileged physics (lin_vel 3 + foot_contact 6 + friction 1 + mass_scale 1 + delay_norm 1 = 12)
#   + privileged 3D scandots (11x7=77 ground + 11x3=33 ceiling + 3 side/ceil clearances = 113)
# Total = 248D
ORACLE_OBS_DIM = 248
DEFAULT_TEACHER_CKPT = ARTIFACTS_DIR / "policies" / "oracle_teacher_bamv2.pt"


class OracleTeacherActorCritic(nn.Module):
    """Privileged `[512, 256, 128]` ELU Actor-Critic for Stage 1."""

    def __init__(
        self,
        obs_dim: int = ORACLE_OBS_DIM,
        act_dim: int = UNIFIED_ACT_DIM,
        hidden_dims: Tuple[int, int, int] = (512, 256, 128),
    ) -> None:
        super().__init__()
        h0, h1, h2 = hidden_dims
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, h0),
            nn.ELU(),
            nn.Linear(h0, h1),
            nn.ELU(),
            nn.Linear(h1, h2),
            nn.ELU(),
            nn.Linear(h2, act_dim),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, h0),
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
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

        self.logstd_min = -3.20
        self.logstd_max = -1.80
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -2.30))

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_net(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_net(x)
        logstd = torch.clamp(self.actor_logstd, self.logstd_min, self.logstd_max)
        std = torch.exp(logstd).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_net(x).squeeze(-1)
        return action, logprob, entropy, value


def compute_oracle_mirror_loss(
    model: OracleTeacherActorCritic,
    obs_norm_b: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    swap_idx_t: torch.Tensor,
    mirror_signs_t: torch.Tensor,
    act_swap_idx_t: torch.Tensor,
    act_mirror_signs_t: torch.Tensor,
    foot_swap_t: torch.Tensor,
) -> torch.Tensor:
    """Left<->Right morphological mirror loss for 248D Oracle Teacher obs -> 19D action."""
    raw = obs_norm_b * obs_std_t + obs_mean_t
    raw_m = raw.clone()
    raw_m[:, 0] = -raw[:, 0]
    raw_m[:, 2] = -raw[:, 2]
    raw_m[:, 4] = -raw[:, 4]
    raw_m[:, 7] = -raw[:, 7]
    raw_m[:, 8] = -raw[:, 8]
    raw_m[:, 11] = -raw[:, 11]
    for start in (13, 31, 49, 69, 87, 105):
        seg = raw[:, start : start + 18]
        raw_m[:, start : start + 18] = seg[:, swap_idx_t] * mirror_signs_t
    cmd_mag = torch.maximum(
        torch.maximum(raw[:, 6].abs(), raw[:, 7].abs()),
        raw[:, 8].abs(),
    )
    phase_active = (cmd_mag >= 0.03) | (raw[:, 12] > 1.5)
    raw_m[:, 67:69] = torch.where(phase_active[:, None], -raw[:, 67:69], raw[:, 67:69])
    raw_m[:, 124] = -raw[:, 124]
    raw_m[:, 126:132] = raw[:, 126:132][:, foot_swap_t]
    raw_m[:, 135:212] = raw[:, 135:212].view(-1, 11, 7).flip(dims=[2]).reshape(-1, 77)
    raw_m[:, 212:245] = raw[:, 212:245].view(-1, 11, 3).flip(dims=[2]).reshape(-1, 33)
    raw_m[:, 245] = raw[:, 246]
    raw_m[:, 246] = raw[:, 245]

    norm_m = torch.clamp((raw_m - obs_mean_t) / obs_std_t, -5.0, 5.0)
    act_orig = model.forward_actor(obs_norm_b)
    act_mirrored = model.forward_actor(norm_m)[:, act_swap_idx_t] * act_mirror_signs_t
    return torch.mean((act_orig - act_mirrored) ** 2)


@torch.no_grad()
def build_oracle_obs(env: BatchedUnifiedParkourBamV3Env, unified_obs_np: np.ndarray) -> torch.Tensor:
    """
    Extracts clean privileged Oracle observation `(N, 248)` from `BatchedUnifiedParkourBamV3Env`:
      - `unified_obs_np[:, :69]` + `unified_obs_np[:, 132:186]` (clean proprioception + gait_phase + track_err_hist = 123D)
      - `priv_obs` (12D: lin_vel_b, foot_contacts, friction, mass, delay)
      - `scandots` (113D: 11x7 ground height relative to base_z + 11x3 ceiling clearance + 3 side/ceil)
    """
    dev = env.device
    N = env.num_envs
    proprio_base = torch.from_numpy(unified_obs_np[:, :69]).to(dev, dtype=torch.float32)
    track_err_hist = torch.from_numpy(unified_obs_np[:, 132:186]).to(dev, dtype=torch.float32)
    proprio = torch.cat([proprio_base, track_err_hist], dim=-1)

    qpos = env.states[:, 1:26]
    qvel = env.states[:, 26:50]
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = np.cos(yaw), np.sin(yaw)

    # Privileged physics (12D)
    vx_b = (qvel[:, 0] * cy + qvel[:, 1] * sy).astype(np.float32)
    vy_b = (-qvel[:, 0] * sy + qvel[:, 1] * cy).astype(np.float32)
    vz_b = qvel[:, 2].astype(np.float32)
    lin_vel = torch.from_numpy(np.stack([vx_b, vy_b, vz_b], axis=-1)).to(dev, dtype=torch.float32)
    foot_c = env.prev_contacts
    foot_c_t = torch.from_numpy(np.asarray(foot_c, dtype=np.float32)).to(dev)
    fric_val = float(env.model.geom_friction[0, 0])
    mass_val = float(env.model.body_mass[env.torso_body_id] / max(1e-6, env.nominal_body_mass))
    fric = torch.full((N, 1), fric_val, dtype=torch.float32, device=dev)
    mass_s = torch.full((N, 1), mass_val, dtype=torch.float32, device=dev)
    delay_s = torch.from_numpy(env.action_delay_steps.astype(np.float32) / 2.0).to(dev).unsqueeze(-1)
    priv = torch.cat([lin_vel, foot_c_t, fric, mass_s, delay_s], dim=-1)

    # Privileged 3D scandots (11x7 ground + 11x3 ceiling + 3 side/ceil = 113D)
    bx = torch.from_numpy(qpos[:, 0]).to(dev, dtype=torch.float32)
    by = torch.from_numpy(qpos[:, 1]).to(dev, dtype=torch.float32)
    bz = torch.from_numpy(qpos[:, 2]).to(dev, dtype=torch.float32)
    cy_t = torch.from_numpy(cy).to(dev, dtype=torch.float32)
    sy_t = torch.from_numpy(sy).to(dev, dtype=torch.float32)

    xs = torch.linspace(-0.20, 0.55, 11, device=dev)
    ys = torch.linspace(-0.24, 0.24, 7, device=dev)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    gx_f = gx.reshape(1, -1)
    gy_f = gy.reshape(1, -1)
    wx = bx[:, None] + cy_t[:, None] * gx_f - sy_t[:, None] * gy_f
    wy = by[:, None] + sy_t[:, None] * gx_f + cy_t[:, None] * gy_f
    gz = env.terrain_gpu.get_terrain_z_torch(wx, wy) - bz[:, None]
    ground_dots = torch.clamp(gz, -0.5, 0.5)

    # Ceiling clearance (11x3) from actual overhead ceiling geometry
    ys_c = torch.linspace(-0.16, 0.16, 3, device=dev)
    cgx, cgy = torch.meshgrid(xs, ys_c, indexing="ij")
    cgx_f = cgx.reshape(1, -1)
    cgy_f = cgy.reshape(1, -1)
    if getattr(env.tof_mem, "num_ceils", 0) > 0:
        cpx = bx[:, None] + cy_t[:, None] * cgx_f - sy_t[:, None] * cgy_f
        cpy = by[:, None] + sy_t[:, None] * cgx_f + cy_t[:, None] * cgy_f
        rx = cpx[:, :, None] - env.tof_mem.ceil_cx[None, None, :]
        ry = cpy[:, :, None] - env.tof_mem.ceil_cy[None, None, :]
        lox = env.tof_mem.ceil_cos[None, None, :] * rx + env.tof_mem.ceil_sin[None, None, :] * ry
        loy = -env.tof_mem.ceil_sin[None, None, :] * rx + env.tof_mem.ceil_cos[None, None, :] * ry
        under = (torch.abs(lox) <= env.tof_mem.ceil_hx[None, None, :]) & (torch.abs(loy) <= env.tof_mem.ceil_hy[None, None, :])
        rel_ceil = env.tof_mem.ceil_bot_z[None, None, :] - bz[:, None, None]
        cand_c = torch.where(under & (rel_ceil > 0.02), rel_ceil, torch.ones_like(lox))
        ceil_dots = torch.clamp(torch.amin(cand_c, dim=-1), 0.0, 1.0)
    else:
        ceil_dots = torch.ones((N, 33), dtype=torch.float32, device=dev)
    side_ceil = torch.from_numpy(unified_obs_np[:, -3:]).to(dev, dtype=torch.float32)

    return torch.cat([proprio, priv, ground_dots, ceil_dots, side_ceil], dim=-1)


def train_oracle_teacher(
    num_envs: int = 512,
    num_updates: int = 300,
    steps_per_update: int = 32,
    lr: float = 3e-4,
    save_path: Path = DEFAULT_TEACHER_CKPT,
    device_str: str = "cuda",
) -> Path:
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    env = BatchedUnifiedParkourBamV3Env(num_envs=num_envs, device=device)
    model = OracleTeacherActorCritic().to(device)
    rms = RunningMeanStd(shape=(ORACLE_OBS_DIM,))
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    env.randomize_model_dynamics(True)
    env.reset_envs(np.arange(num_envs))
    obs_raw, _ = env.get_observations(add_noise=False)
    obs = build_oracle_obs(env, obs_raw)

    swap_idx_t = torch.tensor(_LEG_SWAP_IDX, dtype=torch.long, device=device)
    mirror_signs_t = torch.tensor(_CAD_MIRROR_SIGNS, dtype=torch.float32, device=device)
    act_swap_idx_t = torch.tensor(_ACT19_SWAP_IDX, dtype=torch.long, device=device)
    act_mirror_signs_t = torch.tensor(_ACT19_MIRROR_SIGNS, dtype=torch.float32, device=device)
    foot_swap_t = torch.tensor([1, 0, 3, 2, 5, 4], dtype=torch.long, device=device)

    batch_size = num_envs * steps_per_update
    mb_size = max(512, batch_size // 4)
    gamma, gae_lambda = 0.99, 0.95
    clip_coef = 0.2

    print(f"[OracleTeacher] Starting Stage 1 PPO on {device} | envs={num_envs} | updates={num_updates}")
    t0 = time.time()

    for upd in range(1, num_updates + 1):
        env.randomize_model_dynamics(True)
        obs_buf = torch.zeros((steps_per_update, num_envs, ORACLE_OBS_DIM), device=device)
        act_buf = torch.zeros((steps_per_update, num_envs, UNIFIED_ACT_DIM), device=device)
        logp_buf = torch.zeros((steps_per_update, num_envs), device=device)
        rew_buf = torch.zeros((steps_per_update, num_envs), device=device)
        done_buf = torch.zeros((steps_per_update, num_envs), device=device)
        val_buf = torch.zeros((steps_per_update, num_envs), device=device)

        for t in range(steps_per_update):
            rms.update(obs.cpu().numpy())
            norm_obs = torch.clamp(
                (obs - torch.from_numpy(rms.mean).to(device, dtype=torch.float32))
                / torch.sqrt(torch.from_numpy(rms.var).to(device, dtype=torch.float32) + 1e-8),
                -5.0,
                5.0,
            )
            obs_buf[t] = norm_obs
            with torch.no_grad():
                action, logp, _, val = model.get_action_and_value(norm_obs)
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = val

            pre_step_counts = env.step_counts.copy()
            next_raw, _, rew_np, done_np = env.step(torch.clamp(action, -1.0, 1.0).cpu().numpy(), apply_pushes=True)
            trunc_np = ((pre_step_counts + 1) >= env.max_ep_steps) & (done_np > 0.5)
            rew_t = torch.from_numpy(rew_np).to(device, dtype=torch.float32)
            trunc_t = torch.from_numpy(trunc_np.astype(np.float32)).to(device)
            rew_buf[t] = rew_t + gamma * val * trunc_t
            done_buf[t] = torch.from_numpy(done_np.astype(np.float32)).to(device)
            obs = build_oracle_obs(env, next_raw)

        with torch.no_grad():
            next_norm = torch.clamp(
                (obs - torch.from_numpy(rms.mean).to(device, dtype=torch.float32))
                / torch.sqrt(torch.from_numpy(rms.var).to(device, dtype=torch.float32) + 1e-8),
                -5.0,
                5.0,
            )
            _, _, _, next_val = model.get_action_and_value(next_norm)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = 0.0
            for t in reversed(range(steps_per_update)):
                nt = 1.0 - done_buf[t]
                nv = next_val if t == steps_per_update - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nt - val_buf[t]
                last_gae = delta + gamma * gae_lambda * nt * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, ORACLE_OBS_DIM)
        b_act = act_buf.reshape(-1, UNIFIED_ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)

        obs_mean_t = torch.from_numpy(rms.mean).to(device, dtype=torch.float32)
        obs_std_t = torch.sqrt(torch.from_numpy(rms.var).to(device, dtype=torch.float32) + 1e-8)

        idxs = np.arange(batch_size)
        for _ in range(4):
            np.random.shuffle(idxs)
            for start in range(0, batch_size, mb_size):
                mb = idxs[start : start + mb_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                ).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                mir_loss = compute_oracle_mirror_loss(
                    model,
                    b_obs[mb],
                    obs_mean_t,
                    obs_std_t,
                    swap_idx_t,
                    mirror_signs_t,
                    act_swap_idx_t,
                    act_mirror_signs_t,
                    foot_swap_t,
                )
                loss = pg_loss + 0.5 * v_loss - 0.005 * entropy.mean() + 0.35 * mir_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        if upd % 10 == 0 or upd == 1 or upd == num_updates:
            mean_r = float(rew_buf.mean().item())
            print(f"[OracleTeacher] upd={upd:4d}/{num_updates} | mean_rew={mean_r:+.4f} | elapsed={time.time()-t0:.1f}s")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "rms_mean": rms.mean,
            "rms_var": rms.var,
            "obs_dim": ORACLE_OBS_DIM,
            "act_dim": UNIFIED_ACT_DIM,
            "action_scale": ACTION_SCALE_UNIFIED,
        },
        save_path,
    )
    print(f"[OracleTeacher] Saved Stage 1 checkpoint -> {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--smoke", action="store_true", help="Quick 3-update smoke run")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.smoke:
        train_oracle_teacher(num_envs=32, num_updates=3, steps_per_update=16, device_str=args.device)
    else:
        train_oracle_teacher(num_envs=args.num_envs, num_updates=args.updates, device_str=args.device)


if __name__ == "__main__":
    main()
