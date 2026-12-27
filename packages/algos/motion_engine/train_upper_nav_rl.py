"""
Hierarchical Upper-Brain RL Navigation Policy Trainer (10 Hz Strategic Brain)
==============================================================================
Cat-Morph Mini-Spider (1.35 kg, 18-DOF) için dondurulmuş 50 Hz Alt Beyin RL
(`policy_walk.json`) üzerinde çalışan, 96D algı + 4-kare zamansal bellek ile
tüm USAR kenar durumlarını (EC-1 .. EC-12) çözen 10 Hz Üst Beyin PPO eğitici.

Gözlem Vektörü (obs_nav, 96D):
  [0:63]  9x7 ToF Yükseklik Haritası ([-0.25, +0.40] m; basamak <=0.115m vs duvar >0.135m vs uçurum <-0.13m)
  [63:66] Yan & Tavan ToF Açıklıkları [clearLeft, clearRight, clearCeil] in [0.0, 1.0] m
  [66:70] Hedef & Kamera Vektörü [dist_norm (0..1), sin(yaw_err), cos(yaw_err), front_clearance_score]
  [70:76] Gövde Eğimi & Asimetrik Ayak Teması [roll, pitch, left_frac, right_frac, front_frac, rear_frac]
  [76:82] Anlık Hız & Önceki Komut [vx_b, vy_b, wz_b, prev_cmd_vx, prev_cmd_vy, prev_cmd_wz]
  [82:96] 4-Kare Zamansal Bellek (0.4s @ 10 Hz):
          [82:86] vx_b(t-1..t-4)
          [86:90] wz_b(t-1..t-4)
          [90:94] front_wall_z(t-1..t-4)
          [94:96] [stall_ema, escape_phase]

Eylem Vektörü (act_nav, 6D in [-1, +1] via tanh):
  a[0] -> cmd_vx  = 0.15 + 0.40 * a[0]   in [-0.25, +0.55] m/s
  a[1] -> cmd_vy  = 0.25 * a[1]          in [-0.25, +0.25] m/s
  a[2] -> cmd_wz  = 0.75 * a[2]          in [-0.75, +0.75] rad/s
  a[3] -> body_h  = -0.020 * (a[3] + 1)  in [-0.040, 0.000] m
  a[4] -> alphaL  = 0.50 * (a[4] + 1)    in [0.0, 1.0]
  a[5] -> alphaR  = 0.50 * (a[5] + 1)    in [0.0, 1.0]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.core.validator import (
    compute_dict_sha256,
    compute_file_sha256,
    validate_policy_artifact,
)

OBS_DIM = 96
CRITIC_EXTRA_DIM = 16
CRITIC_DIM = OBS_DIM + CRITIC_EXTRA_DIM  # 112D Asymmetric Critic
ACT_DIM = 6
NAV_DT = 0.10  # 10 Hz Upper Brain

# terrain.ts ile 1-1 aynı 9x7 yerel tarama ızgarası
_ROWS = np.linspace(-0.10, 0.30, 9, dtype=np.float64)
_COLS = np.linspace(-0.15, 0.15, 7, dtype=np.float64)
_GX, _GY = np.meshgrid(_ROWS, _COLS, indexing="ij")
GRID_LOCAL_X = _GX.reshape(-1)  # (63,)
GRID_LOCAL_Y = _GY.reshape(-1)  # (63,)

# Ön-orta bölge maskeleri (x in [+0.15, +0.30] -> rows 5..8, y in [-0.10, +0.10] -> cols 1..5)
_FRONT_CENTER_MASK = (GRID_LOCAL_X >= 0.14) & (np.abs(GRID_LOCAL_Y) <= 0.105)
_FRONT_LEFT_MASK = (GRID_LOCAL_X >= 0.14) & (GRID_LOCAL_Y > 0.02)
_FRONT_RIGHT_MASK = (GRID_LOCAL_X >= 0.14) & (GRID_LOCAL_Y < -0.02)
_FRONT_ALL_MASK = GRID_LOCAL_X >= 0.14
_NEAR_FRONT_MASK = (GRID_LOCAL_X >= 0.08) & (GRID_LOCAL_X <= 0.22) & (np.abs(GRID_LOCAL_Y) <= 0.105)
_FAR_FRONT_MASK = (GRID_LOCAL_X >= 0.24) & (np.abs(GRID_LOCAL_Y) <= 0.105)
_LEFT_EDGE_MASK = (GRID_LOCAL_Y >= 0.095) & (GRID_LOCAL_X >= 0.0)
_RIGHT_EDGE_MASK = (GRID_LOCAL_Y <= -0.095) & (GRID_LOCAL_X >= 0.0)


def decode_nav_action(raw_act: np.ndarray) -> np.ndarray:
    """[-1, +1]^6 tanh çıktısını fiziksel [cmd_vx, cmd_vy, cmd_wz, body_h, alphaL, alphaR] uzayına açar."""
    a = np.clip(raw_act, -1.0, 1.0)
    out = np.empty_like(a, dtype=np.float32)
    out[..., 0] = 0.15 + 0.40 * a[..., 0]
    out[..., 1] = 0.25 * a[..., 1]
    out[..., 2] = 0.75 * a[..., 2]
    out[..., 3] = -0.020 * (a[..., 3] + 1.0)
    out[..., 4] = 0.50 * (a[..., 4] + 1.0)
    out[..., 5] = 0.50 * (a[..., 5] + 1.0)
    return out


def encode_nav_action(phys_cmd: np.ndarray) -> np.ndarray:
    """Fiziksel [cmd_vx, cmd_vy, cmd_wz, body_h, alphaL, alphaR] vektörünü [-1, +1]^6 aksiyona kodlar."""
    enc = np.empty_like(phys_cmd, dtype=np.float32)
    enc[..., 0] = np.clip((phys_cmd[..., 0] - 0.15) / 0.40, -1.0, 1.0)
    enc[..., 1] = np.clip(phys_cmd[..., 1] / 0.25, -1.0, 1.0)
    enc[..., 2] = np.clip(phys_cmd[..., 2] / 0.75, -1.0, 1.0)
    enc[..., 3] = np.clip(-phys_cmd[..., 3] / 0.020 - 1.0, -1.0, 1.0)
    enc[..., 4] = np.clip(phys_cmd[..., 4] / 0.50 - 1.0, -1.0, 1.0)
    enc[..., 5] = np.clip(phys_cmd[..., 5] / 0.50 - 1.0, -1.0, 1.0)
    return enc


class RunningMeanStd:
    """Online gözlem normalizasyonu (Welford algoritması)."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-6)
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)


class AsymmetricUpperNavPolicy(nn.Module):
    """
    96 -> 128 (ELU) -> 128 (ELU) -> 6 (Tanh) Hiyerarşik Üst Beyin Politika Ağı.
    Asymmetric Critic: 112D (gözlem + ayrıcalıklı zemin/hedef durumu).
    """

    def __init__(self, actor_dim: int = OBS_DIM, critic_dim: int = CRITIC_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(actor_dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
            nn.Tanh(),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(critic_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.75))

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor_net(actor_obs)

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_obs)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_net(actor_obs)
        logstd = torch.clamp(self.actor_logstd.expand_as(mean), -3.2, -0.5)
        std = torch.exp(logstd)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic_net(critic_obs).squeeze(-1)
        return action, logprob, entropy, value


def topk_kth(vals: np.ndarray, k_from_top: int = 2) -> np.ndarray:
    """Gürültü / tek piksel dropout bağışıklığı için 2. en büyük değeri döndürür."""
    s = np.sort(vals, axis=-1)
    idx = max(0, vals.shape[-1] - k_from_top)
    return s[..., idx]


def botk_kth(vals: np.ndarray, k_from_bot: int = 2) -> np.ndarray:
    """Tek piksel boşluk gürültüsü bağışıklığı için 2. en düşük değeri döndürür."""
    s = np.sort(vals, axis=-1)
    idx = min(vals.shape[-1] - 1, k_from_bot - 1)
    return s[..., idx]


class VectorizedNavEdgeWorld:
    """
    12 Kenar Durumunu (EC-1 .. EC-12) içeren hızlı vektörize 10 Hz Üst Beyin ortamı.
    Her ortam N paralel robot üzerinde 2.5D duvarlar, U-koridor çıkmazları, çapraz köşeler,
    9 cm hendek boşlukları, dar menfezler, tırmanılabilir basamaklar, kaygan buz,
    uçurumlar ve gürültülü ToF algısını simüle eder.
    """

    def __init__(self, num_envs: int = 512, seed: int = 42):
        self.N = num_envs
        self.rng = np.random.default_rng(seed)
        self.max_steps = 80  # 8.0 s @ 10 Hz

        # Her ortamda en fazla 8 statik engel kutusu: [cx, cy, top_z, hx, hy]
        self.max_boxes = 8
        self.boxes = np.zeros((self.N, self.max_boxes, 5), dtype=np.float64)
        self.box_active = np.zeros((self.N, self.max_boxes), dtype=bool)
        # Çukur / hendekler: [cx, cy, hx, hy, bottom_z]
        self.max_pits = 2
        self.pits = np.zeros((self.N, self.max_pits, 5), dtype=np.float64)
        self.pit_active = np.zeros((self.N, self.max_pits), dtype=bool)
        # Tavan yüksekliği ve düşük sürtünme bölgesi
        self.ceil_zone = np.zeros((self.N, 4), dtype=np.float64)  # [x_min, x_max, y_half, ceil_z]
        self.friction = np.ones(self.N, dtype=np.float64)

        self.scenario = np.zeros(self.N, dtype=np.int64)
        self.pos = np.zeros((self.N, 3), dtype=np.float64)
        self.yaw = np.zeros(self.N, dtype=np.float64)
        self.vel_b = np.zeros((self.N, 3), dtype=np.float64)  # [vx_b, vy_b, wz_b]
        self.roll = np.zeros(self.N, dtype=np.float64)
        self.pitch = np.zeros(self.N, dtype=np.float64)
        self.target = np.zeros((self.N, 2), dtype=np.float64)

        self.prev_cmd = np.zeros((self.N, 6), dtype=np.float64)
        self.prev_cmd[:, 3] = -0.008
        self.hist_vx = np.zeros((self.N, 4), dtype=np.float64)
        self.hist_wz = np.zeros((self.N, 4), dtype=np.float64)
        self.hist_fz = np.zeros((self.N, 4), dtype=np.float64)
        self.stall_ema = np.zeros(self.N, dtype=np.float64)
        self.escape_phase = np.zeros(self.N, dtype=np.float64)
        self.turn_dir_bias = np.ones(self.N, dtype=np.float64)
        self.step_count = np.zeros(self.N, dtype=np.int64)
        self.prev_goal_dist = np.zeros(self.N, dtype=np.float64)
        self.stuck_force = np.zeros(self.N, dtype=np.float64)  # EC-7 zorunlu sıkışma bayrağı
        self.last_truncated = np.zeros(self.N, dtype=bool)
        self.last_final_c_obs = np.zeros((self.N, CRITIC_DIM), dtype=np.float32)

        self.reset_envs(np.arange(self.N))

    def _clear_env_geom(self, i: int) -> None:
        self.boxes[i] = 0.0
        self.box_active[i] = False
        self.pits[i] = 0.0
        self.pit_active[i] = False
        self.ceil_zone[i] = [0.0, 0.0, 0.0, 1.0]
        self.friction[i] = 1.0
        self.stuck_force[i] = 0.0

    def _set_box(self, i: int, slot: int, cx: float, cy: float, top_z: float, hx: float, hy: float) -> None:
        self.boxes[i, slot] = [cx, cy, top_z, hx + 0.015, hy + 0.015]
        self.box_active[i, slot] = True

    def _set_pit(self, i: int, slot: int, cx: float, cy: float, hx: float, hy: float, bottom_z: float) -> None:
        self.pits[i, slot] = [cx, cy, hx, hy, bottom_z]
        self.pit_active[i, slot] = True

    def reset_envs(self, ids: np.ndarray) -> None:
        r = self.rng
        for i in ids:
            self._clear_env_geom(i)
            ec = int(r.integers(1, 13))  # EC-1 .. EC-12 eşit ağırlıklı dağılım
            self.scenario[i] = ec
            self.pos[i] = [0.0, 0.0, 0.074]
            self.yaw[i] = float(r.uniform(-math.pi, math.pi) if (r.random() < 0.25 and ec in (1, 6, 8, 12)) else r.uniform(-0.30, 0.30))
            self.vel_b[i] = 0.0
            self.roll[i] = 0.0
            self.pitch[i] = 0.0
            self.prev_cmd[i] = [0.35, 0.0, 0.0, -0.008, 0.0, 0.0]
            self.hist_vx[i] = 0.0
            self.hist_wz[i] = 0.0
            self.hist_fz[i] = 0.0
            self.stall_ema[i] = 0.0
            self.escape_phase[i] = 0.0
            self.turn_dir_bias[i] = 1.0 if r.random() < 0.5 else -1.0
            self.step_count[i] = 0

            if ec == 1:
                # EC-1: Geçilemez Yüksek Duvar (0.16..0.38 m) düz veya L-köşe
                wx = float(r.uniform(0.30, 0.70))
                wy = float(r.uniform(-0.18, 0.18))
                wh = float(r.uniform(0.16, 0.38))
                hy = float(r.uniform(0.30, 0.55))
                self._set_box(i, 0, wx, wy, wh, 0.06, hy)
                if r.random() < 0.45:
                    side = 1.0 if r.random() < 0.5 else -1.0
                    self._set_box(i, 1, wx - 0.18, wy + side * (hy + 0.04), wh, 0.20, 0.06)
                self.target[i] = [wx + 1.2, float(r.uniform(-0.3, 0.3))]

            elif ec == 2:
                # EC-2: U-Koridor Çıkmaz Sokak (Geri Çıkış + 180° Dönüş)
                dx = float(r.uniform(0.18, 0.40))
                hw = float(r.uniform(0.18, 0.26))
                h = 0.28
                self._set_box(i, 0, dx, 0.0, h, 0.05, hw + 0.06)
                self._set_box(i, 1, dx - 0.30, hw, h, 0.32, 0.05)
                self._set_box(i, 2, dx - 0.30, -hw, h, 0.32, 0.05)
                self.stall_ema[i] = float(r.uniform(0.25, 0.65))
                self.target[i] = [dx + 1.1, 0.0]

            elif ec == 3:
                # EC-3: Çapraz Merdiven Köşesi + 9 cm Hendek Boşluğu (Screenshot sahnesi)
                yaw0 = float(r.choice([-1.0, 1.0]) * r.uniform(0.32, 0.68))
                self.yaw[i] = yaw0
                self.pos[i] = [0.0, float(r.uniform(-0.12, 0.12)), 0.119]
                self._set_box(i, 0, -0.15, 0.0, 0.045, 0.25, 0.35)
                self._set_box(i, 1, 0.10, 0.0, 0.095, 0.11, 0.35)
                self._set_pit(i, 0, 0.255, 0.0, 0.045, 0.35, -0.06)
                self._set_box(i, 2, 0.55, 0.0, 0.095, 0.25, 0.35)
                self.target[i] = [1.80, 0.0]

            elif ec == 4:
                # EC-4: Merdiven Kenarından Sarkma (y overhang, 1-2 ayak boşlukta)
                side = 1.0 if r.random() < 0.5 else -1.0
                self.pos[i] = [0.0, side * float(r.uniform(0.27, 0.34)), 0.145]
                self.yaw[i] = float(r.uniform(-0.20, 0.20))
                self._set_box(i, 0, 0.20, 0.0, 0.070, 0.35, 0.34)
                self._set_box(i, 1, 0.70, 0.0, 0.095, 0.22, 0.34)
                self.target[i] = [1.80, 0.0]

            elif ec == 5:
                # EC-5: Dar Tünel (0.26..0.32 m) + Düşük Tavan (0.14..0.18 m)
                w_half = float(r.uniform(0.132, 0.160))
                self._set_box(i, 0, 0.45, w_half + 0.04, 0.22, 0.55, 0.04)
                self._set_box(i, 1, 0.45, -(w_half + 0.04), 0.22, 0.55, 0.04)
                self.ceil_zone[i] = [0.05, 0.95, w_half, float(r.uniform(0.145, 0.185))]
                self.pos[i, 1] = float(r.uniform(-0.04, 0.04))
                self.target[i] = [1.60, 0.0]

            elif ec == 6:
                # EC-6: Tırmanılabilir Basamaklar (4.5 cm -> 10.5 cm) -> Durma, Düz Tırman!
                h1 = float(r.uniform(0.040, 0.065))
                h2 = float(r.uniform(0.075, 0.105))
                self._set_box(i, 0, 0.35, 0.0, h1, 0.14, 0.45)
                self._set_box(i, 1, 0.65, 0.0, h2, 0.20, 0.45)
                self._set_box(i, 2, 1.00, 0.0, h1, 0.18, 0.45)
                self.target[i] = [1.80, float(r.uniform(-0.10, 0.10))]

            elif ec == 7:
                # EC-7: Köşeye Takılma / Motor Stall (Temporal Memory Kurtarma)
                self._set_box(i, 0, 0.19, float(r.uniform(-0.08, 0.08)), 0.20, 0.06, 0.16)
                self.stuck_force[i] = 1.0
                self.stall_ema[i] = float(r.uniform(0.55, 0.85))
                self.escape_phase[i] = 0.85
                self.hist_vx[i] = 0.01
                self.prev_cmd[i, 0] = 0.40
                self.target[i] = [1.50, 0.0]

            elif ec == 8:
                # EC-8: Düşük Sürtünmeli Buz / Kaygan Enkaz
                self.friction[i] = float(r.uniform(0.18, 0.35))
                self._set_box(i, 0, 0.45, 0.08, 0.032, 0.12, 0.12)
                self._set_box(i, 1, 0.85, -0.09, 0.038, 0.12, 0.12)
                self.vel_b[i, 0] = 0.14
                self.prev_cmd[i, 0] = 0.44
                self.hist_vx[i] = 0.14
                self.roll[i] = float(r.choice([-1.0, 1.0]) * r.uniform(0.15, 0.22))
                self.target[i] = [1.80, float(r.uniform(-0.20, 0.20))]

            elif ec == 9:
                # EC-9: Derin Uçurum / Çukur (delta_z < -0.15 m, dur & dön!)
                px = float(r.uniform(0.55, 0.85))
                self._set_pit(i, 0, px, 0.0, 0.25, 0.36, -0.24)
                self.target[i] = [px + 1.2, float(r.uniform(-0.2, 0.2))]

            elif ec == 10:
                # EC-10: Yüksek Hızlı Seyir (0.52 m/s) İçinde Ani Duvar Belirmesi
                wx = float(r.uniform(0.24, 0.42))
                self._set_box(i, 0, wx, float(r.uniform(-0.06, 0.06)), 0.30, 0.06, 0.38)
                self.vel_b[i, 0] = float(r.uniform(0.45, 0.54))
                self.hist_vx[i] = self.vel_b[i, 0]
                self.prev_cmd[i, 0] = 0.52
                self.target[i] = [wx + 1.2, 0.0]

            elif ec == 11:
                # EC-11: Duvar Arkasında Termal Hedef (Görüş Kapalı -> Önce Etkin Çevre Dolumu)
                self._set_box(i, 0, 0.42, 0.0, 0.28, 0.06, 0.32)
                self.target[i] = [1.45, float(r.choice([-0.15, 0.15]))]

            else:
                # EC-12: Yoğun ToF Gürültüsü + %5 Piksel Dropout üzerinde Düz + Basamak + Yan Engel
                self._set_box(i, 0, 0.50, 0.0, float(r.uniform(0.04, 0.085)), 0.16, 0.45)
                self._set_box(i, 1, 0.85, float(r.choice([-0.24, 0.24])), 0.22, 0.12, 0.10)
                self.target[i] = [1.75, 0.0]

            self.prev_goal_dist[i] = float(math.hypot(self.target[i, 0] - self.pos[i, 0], self.target[i, 1] - self.pos[i, 1]))

    def query_height_batched(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """wx, wy shape (N, M) -> ground_z (N, M)."""
        z = np.zeros_like(wx, dtype=np.float64)
        for slot in range(self.max_boxes):
            act = self.box_active[:, slot]
            if not np.any(act):
                continue
            cx = self.boxes[:, slot, 0:1]
            cy = self.boxes[:, slot, 1:2]
            tz = self.boxes[:, slot, 2:3]
            hx = self.boxes[:, slot, 3:4]
            hy = self.boxes[:, slot, 4:5]
            inside = act[:, None] & (np.abs(wx - cx) <= hx) & (np.abs(wy - cy) <= hy)
            z = np.where(inside, np.maximum(z, tz), z)

        for slot in range(self.max_pits):
            act = self.pit_active[:, slot]
            if not np.any(act):
                continue
            cx = self.pits[:, slot, 0:1]
            cy = self.pits[:, slot, 1:2]
            hx = self.pits[:, slot, 2:3]
            hy = self.pits[:, slot, 3:4]
            bz = self.pits[:, slot, 4:5]
            inside = act[:, None] & (np.abs(wx - cx) <= hx) & (np.abs(wy - cy) <= hy)
            z = np.where(inside, bz, z)
        return z

    def _compute_side_ceil_tof(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sol, Sağ ve Tavan ToF açıklıklarını (0..1.0 m) hesaplar."""
        clear_l = np.ones(self.N, dtype=np.float64)
        clear_r = np.ones(self.N, dtype=np.float64)
        clear_c = np.ones(self.N, dtype=np.float64)

        cy = np.cos(self.yaw)
        sy = np.sin(self.yaw)
        d_probe = np.linspace(0.08, 0.55, 10)  # (10,)
        # Sol (+y_b)
        wx_l = self.pos[:, 0:1] - sy[:, None] * d_probe[None, :]
        wy_l = self.pos[:, 1:2] + cy[:, None] * d_probe[None, :]
        zl = self.query_height_batched(wx_l, wy_l) - (self.pos[:, 2:3] - 0.074)
        hit_l = zl > 0.10
        has_l = np.any(hit_l, axis=1)
        idx_l = np.argmax(hit_l, axis=1)
        clear_l = np.where(has_l, np.clip(d_probe[idx_l], 0.05, 1.0), 1.0)

        # Sağ (-y_b)
        wx_r = self.pos[:, 0:1] + sy[:, None] * d_probe[None, :]
        wy_r = self.pos[:, 1:2] - cy[:, None] * d_probe[None, :]
        zr = self.query_height_batched(wx_r, wy_r) - (self.pos[:, 2:3] - 0.074)
        hit_r = zr > 0.10
        has_r = np.any(hit_r, axis=1)
        idx_r = np.argmax(hit_r, axis=1)
        clear_r = np.where(has_r, np.clip(d_probe[idx_r], 0.05, 1.0), 1.0)

        # Tavan (ceil_zone)
        in_cz = (
            (self.pos[:, 0] >= self.ceil_zone[:, 0] - 0.15)
            & (self.pos[:, 0] <= self.ceil_zone[:, 1] + 0.05)
            & (np.abs(self.pos[:, 1]) <= self.ceil_zone[:, 2] + 0.10)
            & (self.ceil_zone[:, 3] < 0.90)
        )
        clear_c = np.where(in_cz, np.clip(self.ceil_zone[:, 3] - self.pos[:, 2], 0.04, 1.0), 1.0)
        return clear_l, clear_r, clear_c

    def get_observations(self, add_noise: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        N = self.N
        cy = np.cos(self.yaw)
        sy = np.sin(self.yaw)
        wx = self.pos[:, 0:1] + cy[:, None] * GRID_LOCAL_X[None, :] - sy[:, None] * GRID_LOCAL_Y[None, :]
        wy = self.pos[:, 1:2] + sy[:, None] * GRID_LOCAL_X[None, :] + cy[:, None] * GRID_LOCAL_Y[None, :]
        gz = self.query_height_batched(wx, wy)
        delta_z = (gz - self.pos[:, 2:3]) + 0.074

        if add_noise:
            sigma = np.where(self.scenario == 12, 0.015, 0.008)[:, None]
            delta_z = delta_z + self.rng.normal(0.0, sigma, size=delta_z.shape)
            drop_p = np.where(self.scenario == 12, 0.05, 0.015)[:, None]
            drop_mask = self.rng.random(size=delta_z.shape) < drop_p
            if np.any(drop_mask):
                noise_vals = self.rng.choice([-0.24, 0.0, 0.32], size=delta_z.shape, p=[0.25, 0.65, 0.10])
                delta_z = np.where(drop_mask, noise_vals, delta_z)
        elev_63 = np.clip(delta_z, -0.25, 0.40)

        clear_l, clear_r, clear_c = self._compute_side_ceil_tof()
        if add_noise:
            clear_l = np.clip(clear_l + self.rng.normal(0.0, 0.01, size=N), 0.02, 1.0)
            clear_r = np.clip(clear_r + self.rng.normal(0.0, 0.01, size=N), 0.02, 1.0)
            clear_c = np.clip(clear_c + self.rng.normal(0.0, 0.01, size=N), 0.02, 1.0)

        # Hedef & Görüş
        dx = self.target[:, 0] - self.pos[:, 0]
        dy = self.target[:, 1] - self.pos[:, 1]
        dist = np.hypot(dx, dy)
        world_bearing = np.arctan2(dy, dx)
        yaw_err = np.arctan2(np.sin(world_bearing - self.yaw), np.cos(world_bearing - self.yaw))

        front_z = elev_63[:, _FRONT_CENTER_MASK]
        front_wall_peak = topk_kth(front_z, 3)
        front_cliff_low = botk_kth(front_z, 3)
        front_clearance = np.clip(1.0 - np.maximum(front_wall_peak - 0.11, 0.0) * 3.5, 0.0, 1.0)
        front_clearance = np.minimum(front_clearance, np.clip(1.0 - np.maximum(-0.11 - front_cliff_low, 0.0) * 3.5, 0.0, 1.0))

        # 6 ayak temas tahmini [L1, R1, L2, R2, L3, R3]
        foot_lx = np.array([0.14, 0.14, 0.00, 0.00, -0.14, -0.14])
        foot_ly = np.array([0.13, -0.13, 0.15, -0.15, 0.13, -0.13])
        fwx = self.pos[:, 0:1] + cy[:, None] * foot_lx[None, :] - sy[:, None] * foot_ly[None, :]
        fwy = self.pos[:, 1:2] + sy[:, None] * foot_lx[None, :] + cy[:, None] * foot_ly[None, :]
        fz = self.query_height_batched(fwx, fwy)
        sup_z = self.pos[:, 2:3] - 0.074
        in_air = (fz - sup_z) < -0.055
        contacts = (~in_air).astype(np.float64)
        left_frac = np.mean(contacts[:, [0, 2, 4]], axis=1)
        right_frac = np.mean(contacts[:, [1, 3, 5]], axis=1)
        front_frac = np.mean(contacts[:, [0, 1]], axis=1)
        rear_frac = np.mean(contacts[:, [4, 5]], axis=1)

        obs = np.zeros((N, OBS_DIM), dtype=np.float32)
        obs[:, 0:63] = elev_63
        obs[:, 63] = clear_l
        obs[:, 64] = clear_r
        obs[:, 65] = clear_c
        obs[:, 66] = np.clip(dist / 3.0, 0.0, 1.0)
        obs[:, 67] = np.sin(yaw_err)
        obs[:, 68] = np.cos(yaw_err)
        obs[:, 69] = front_clearance
        obs[:, 70] = self.roll
        obs[:, 71] = self.pitch
        obs[:, 72] = left_frac
        obs[:, 73] = right_frac
        obs[:, 74] = front_frac
        obs[:, 75] = rear_frac
        obs[:, 76:79] = self.vel_b
        obs[:, 79:82] = self.prev_cmd[:, 0:3]
        obs[:, 82:86] = self.hist_vx
        obs[:, 86:90] = self.hist_wz
        obs[:, 90:94] = self.hist_fz
        obs[:, 94] = self.stall_ema
        obs[:, 95] = self.escape_phase

        # Critic için ayrıcalıklı özet
        c_obs = np.zeros((N, CRITIC_DIM), dtype=np.float32)
        c_obs[:, :OBS_DIM] = obs
        c_obs[:, OBS_DIM + 0] = front_wall_peak
        c_obs[:, OBS_DIM + 1] = front_cliff_low
        c_obs[:, OBS_DIM + 2] = self.friction
        c_obs[:, OBS_DIM + 3] = self.stuck_force
        c_obs[:, OBS_DIM + 4] = self.scenario / 12.0
        c_obs[:, OBS_DIM + 5] = topk_kth(elev_63[:, _FRONT_LEFT_MASK], 2)
        c_obs[:, OBS_DIM + 6] = topk_kth(elev_63[:, _FRONT_RIGHT_MASK], 2)
        c_obs[:, OBS_DIM + 7] = self.turn_dir_bias
        c_obs[:, OBS_DIM + 8] = np.mean(elev_63[:, _LEFT_EDGE_MASK], axis=1)
        c_obs[:, OBS_DIM + 9] = np.mean(elev_63[:, _RIGHT_EDGE_MASK], axis=1)

        info = {
            "elev_63": elev_63,
            "front_wall_peak": front_wall_peak,
            "front_cliff_low": front_cliff_low,
            "front_left_peak": topk_kth(elev_63[:, _FRONT_LEFT_MASK], 2),
            "front_right_peak": topk_kth(elev_63[:, _FRONT_RIGHT_MASK], 2),
            "left_edge_mean": np.mean(elev_63[:, _LEFT_EDGE_MASK], axis=1),
            "right_edge_mean": np.mean(elev_63[:, _RIGHT_EDGE_MASK], axis=1),
            "clear_l": clear_l,
            "clear_r": clear_r,
            "clear_c": clear_c,
            "left_frac": left_frac,
            "right_frac": right_frac,
            "yaw_err": yaw_err,
            "dist": dist,
        }
        return obs, c_obs, info

    def compute_expert_physical_commands(self, obs: np.ndarray, info: Dict[str, np.ndarray]) -> np.ndarray:
        """
        12 Kenar Durumu için temiz, deterministik öğretmen (Expert) stratejik 6D komutları üretir.
        Behavioral Cloning warm-start aşamasında politikaya doğru refleksleri hızla kazandırır.
        """
        N = self.N
        cmd = np.zeros((N, 6), dtype=np.float32)

        fw = info["front_wall_peak"]
        fc = info["front_cliff_low"]
        fl = info["front_left_peak"]
        fr = info["front_right_peak"]
        clear_l = info["clear_l"]
        clear_r = info["clear_r"]
        clear_c = info["clear_c"]
        l_frac = info["left_frac"]
        r_frac = info["right_frac"]
        yaw_err = info["yaw_err"]
        l_edge = info["left_edge_mean"]
        r_edge = info["right_edge_mean"]

        # Temel hedef yönelimi
        cmd_vx = np.clip(0.52 * np.cos(yaw_err), 0.15, 0.52)
        cmd_vy = np.zeros(N, dtype=np.float64)
        cmd_wz = np.clip(1.3 * yaw_err, -0.72, 0.72)
        body_h = np.full(N, -0.008, dtype=np.float64)
        alpha_l = np.zeros(N, dtype=np.float64)
        alpha_r = np.zeros(N, dtype=np.float64)

        # 1) Dar Tünel / Düşük Tavan (EC-5): yan bacakları topla & gövdeyi eğ
        narrow_l = clear_l < 0.25
        narrow_r = clear_r < 0.25
        alpha_l = np.where(narrow_l, np.clip((0.28 - clear_l) * 6.5, 0.50, 0.88), 0.0)
        alpha_r = np.where(narrow_r, np.clip((0.28 - clear_r) * 6.5, 0.50, 0.88), 0.0)
        in_corridor = narrow_l & narrow_r
        cmd_vx = np.where(in_corridor, np.minimum(cmd_vx, 0.36), cmd_vx)
        # Tünel merkezleme
        corr_err = np.where(in_corridor, clear_l - clear_r, 0.0)
        cmd_vy = np.where(in_corridor, np.clip(0.75 * corr_err, -0.12, 0.12), cmd_vy)
        cmd_wz = np.where(in_corridor, np.clip(1.4 * corr_err + 0.45 * yaw_err, -0.55, 0.55), cmd_wz)
        # Düşük tavan
        low_ceil = clear_c < 0.24
        body_h = np.where(low_ceil, np.clip(-0.036 + (clear_c - 0.08) * 0.12, -0.040, -0.022), body_h)

        # 2) Tırmanılabilir Basamak vs Yüksek Duvar (EC-6 vs EC-1/10/11)
        is_step = (fw >= 0.030) & (fw <= 0.118)
        cmd_vx = np.where(is_step, np.clip(0.45 - 0.5 * abs(yaw_err) * 0.2, 0.34, 0.48), cmd_vx)
        body_h = np.where(is_step, 0.0, body_h)

        # Merdiven kenarından sarkma / çapraz köşe (EC-3 & EC-4)
        left_overhang = (l_edge < -0.045) | (l_frac < 0.55)
        right_overhang = (r_edge < -0.045) | (r_frac < 0.55)
        edge_hazard = (left_overhang ^ right_overhang) & (fw <= 0.125)
        cmd_vx = np.where(edge_hazard, np.minimum(cmd_vx, 0.32), cmd_vx)
        cmd_vy = np.where(edge_hazard & right_overhang, 0.18, cmd_vy)
        cmd_vy = np.where(edge_hazard & left_overhang, -0.18, cmd_vy)
        cmd_wz = np.where(edge_hazard & right_overhang, np.clip(cmd_wz + 0.35, -0.75, 0.75), cmd_wz)
        cmd_wz = np.where(edge_hazard & left_overhang, np.clip(cmd_wz - 0.35, -0.75, 0.75), cmd_wz)

        # Kaygan zemin (EC-8): düşük sürtünme veya yalpalama
        slip_risk = (np.abs(self.roll) > 0.11) | (np.abs(self.pitch) > 0.15) | (
            ((self.prev_cmd[:, 0] - self.vel_b[:, 0]) > 0.16) & (fw < 0.11) & (~in_corridor)
        )
        cmd_vx = np.where(slip_risk, np.minimum(cmd_vx, 0.35), cmd_vx)
        body_h = np.where(slip_risk & (~low_ceil), np.minimum(body_h, -0.016), body_h)

        # 3) Derin Uçurum / Çukur (EC-9): acil geri fren & dön!
        # Köşedeki 9 cm hendek (-0.06 m civarı) <-0.135 m derin uçurum eşiğine girmez
        is_deep_cliff = fc < -0.135
        cmd_vx = np.where(is_deep_cliff, -0.18, cmd_vx)
        cliff_turn = np.where(
            np.abs(self.hist_wz[:, 0]) > 0.25,
            np.sign(self.hist_wz[:, 0]) * 0.72,
            np.where(clear_l >= clear_r, 0.72, -0.72),
        )
        cmd_wz = np.where(is_deep_cliff, cliff_turn, cmd_wz)
        cmd_vy = np.where(is_deep_cliff, 0.10 * np.sign(cliff_turn), cmd_vy)

        # 4) Geçilemez Yüksek Duvar (EC-1, EC-10, EC-11)
        is_wall = fw > 0.132
        near_wall = topk_kth(info["elev_63"][:, _NEAR_FRONT_MASK], 3) > 0.132
        dead_end = is_wall & (clear_l < 0.34) & (clear_r < 0.34)

        turn_side = np.where(
            np.abs(clear_l - clear_r) > 0.08,
            np.where(clear_l > clear_r, 1.0, -1.0),
            np.where(fl + 0.03 < fr, 1.0, -1.0),
        )
        # Histerezis: önceki dönüş yönünü koru
        turn_side = np.where(np.abs(self.hist_wz[:, 0]) > 0.25, np.sign(self.hist_wz[:, 0]), turn_side)

        cmd_vx = np.where(is_wall & (~dead_end), np.where(near_wall, -0.14, 0.02), cmd_vx)
        cmd_wz = np.where(is_wall & (~dead_end), 0.72 * turn_side, cmd_wz)
        cmd_vy = np.where(is_wall & (~dead_end), 0.12 * turn_side, cmd_vy)

        # 5) Çıkmaz Sokak veya Motor Sıkışması (EC-2 & EC-7)
        unjam = dead_end | (self.stall_ema > 0.52) | (self.escape_phase > 0.30)
        unjam_dir = np.where(np.abs(self.hist_wz[:, 0]) > 0.25, np.sign(self.hist_wz[:, 0]), self.turn_dir_bias)
        cmd_vx = np.where(unjam, -0.18, cmd_vx)
        cmd_vy = np.where(unjam, 0.08 * unjam_dir, cmd_vy)
        cmd_wz = np.where(unjam, 0.72 * unjam_dir, cmd_wz)
        alpha_l = np.where(unjam & (clear_l < 0.26), 0.65, alpha_l)
        alpha_r = np.where(unjam & (clear_r < 0.26), 0.65, alpha_r)

        cmd[:, 0] = cmd_vx
        cmd[:, 1] = cmd_vy
        cmd[:, 2] = cmd_wz
        cmd[:, 3] = body_h
        cmd[:, 4] = alpha_l
        cmd[:, 5] = alpha_r
        return cmd

    def step(self, phys_cmd: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """0.10 s (10 Hz) üst beyin adımı ilerletir ve tüm 12 EC ödüllerini hesaplar."""
        N = self.N
        self.step_count += 1
        vx_c = np.clip(phys_cmd[:, 0], -0.25, 0.55)
        vy_c = np.clip(phys_cmd[:, 1], -0.25, 0.25)
        wz_c = np.clip(phys_cmd[:, 2], -0.75, 0.75)
        bh_c = np.clip(phys_cmd[:, 3], -0.04, 0.0)
        al_c = np.clip(phys_cmd[:, 4], 0.0, 1.0)
        ar_c = np.clip(phys_cmd[:, 5], 0.0, 1.0)

        _, _, pre_info = self.get_observations(add_noise=False)
        fw = pre_info["front_wall_peak"]
        fc = pre_info["front_cliff_low"]
        clear_l = pre_info["clear_l"]
        clear_r = pre_info["clear_r"]
        clear_c = pre_info["clear_c"]
        l_frac = pre_info["left_frac"]
        r_frac = pre_info["right_frac"]

        # İlk derece dinamik + fiziksel kısıtlar
        lag = 0.55 * self.friction
        eff_vx_target = vx_c.copy()

        # Yüksek duvara ileri basarsa bloklanır & takılır
        wall_hit = (fw > 0.135) & (vx_c > 0.02)
        eff_vx_target = np.where(wall_hit, np.minimum(eff_vx_target, 0.0), eff_vx_target)

        # Dar tünelde bacak toplamazsa duvara takılıp yavaşlar
        pinch_l = (clear_l < 0.22) & (al_c < 0.40)
        pinch_r = (clear_r < 0.22) & (ar_c < 0.40)
        roof_hit = (clear_c < 0.16) & (bh_c > -0.015)
        corridor_jam = pinch_l | pinch_r | roof_hit
        eff_vx_target = np.where(corridor_jam & (vx_c > 0.0), 0.10 * vx_c, eff_vx_target)

        # EC-7 sıkışma simülasyonu (geri gitmeden çözülemez)
        if np.any(self.stuck_force > 0.5):
            still_stuck = (self.stuck_force > 0.5) & (vx_c > -0.05)
            eff_vx_target = np.where(still_stuck, 0.0, eff_vx_target)
            unstuck = (self.stuck_force > 0.5) & (vx_c <= -0.08)
            self.stuck_force = np.where(unstuck, 0.0, self.stuck_force)

        self.vel_b[:, 0] += lag * (eff_vx_target - self.vel_b[:, 0])
        self.vel_b[:, 1] += lag * (vy_c - self.vel_b[:, 1])
        self.vel_b[:, 2] += 0.65 * (wz_c - self.vel_b[:, 2])

        cy = np.cos(self.yaw)
        sy = np.sin(self.yaw)
        self.pos[:, 0] += (cy * self.vel_b[:, 0] - sy * self.vel_b[:, 1]) * NAV_DT
        self.pos[:, 1] += (sy * self.vel_b[:, 0] + cy * self.vel_b[:, 1]) * NAV_DT
        self.yaw = np.arctan2(np.sin(self.yaw + self.vel_b[:, 2] * NAV_DT), np.cos(self.yaw + self.vel_b[:, 2] * NAV_DT))

        # Zemin yüksekliğine oturma + hafif gövde eğim yanıtı
        gz_under = self.query_height_batched(self.pos[:, 0:1], self.pos[:, 1:2])[:, 0]
        cliff_fall = gz_under < -0.12
        self.pos[:, 2] = gz_under + 0.074 + 0.5 * bh_c
        slip_osc = np.where(self.friction < 0.5, 0.16 * np.sin(self.step_count * 1.3 + np.arange(N)), 0.0)
        self.roll = 0.25 * (l_frac - r_frac) + (0.12 * self.vel_b[:, 2] * (1.0 - self.friction)) + slip_osc
        self.pitch = np.where(wall_hit, 0.32, np.where(fw <= 0.115, 0.8 * fw, 0.0))

        # Zamansal bellek güncellemesi (0.10 s kayan pencere)
        self.hist_vx[:, 1:] = self.hist_vx[:, :-1]
        self.hist_vx[:, 0] = self.vel_b[:, 0]
        self.hist_wz[:, 1:] = self.hist_wz[:, :-1]
        self.hist_wz[:, 0] = self.vel_b[:, 2]
        self.hist_fz[:, 1:] = self.hist_fz[:, :-1]
        self.hist_fz[:, 0] = fw

        stalled_now = ((vx_c > 0.15) & (np.abs(self.vel_b[:, 0]) < 0.045)).astype(np.float64)
        self.stall_ema = 0.82 * self.stall_ema + 0.18 * stalled_now
        dead_end_now = (fw > 0.135) & (clear_l < 0.32) & (clear_r < 0.32)
        self.escape_phase = np.where((self.stall_ema > 0.52) | dead_end_now, 1.0, np.maximum(0.0, self.escape_phase - 0.12))

        # Ödül Fonksiyonu: R = r_progress + r_wall_avoid + r_climb_step + r_narrow_tuck + r_edge_recover + p_wall_stall + p_cliff + p_cmd_smooth
        new_dist = np.hypot(self.target[:, 0] - self.pos[:, 0], self.target[:, 1] - self.pos[:, 1])
        r_progress = 6.0 * (self.prev_goal_dist - new_dist)
        self.prev_goal_dist = new_dist

        # Duvar kaçınma vs tırmanma ayrımı
        p_wall_stall = np.where(wall_hit, -2.5 * np.maximum(vx_c, 0.0) - 0.8, 0.0)
        r_wall_avoid = np.where((fw > 0.135) & (vx_c <= 0.06) & (np.abs(wz_c) > 0.45), 1.4, 0.0)
        r_climb_step = np.where((fw >= 0.03) & (fw <= 0.118) & (self.vel_b[:, 0] > 0.25) & (bh_c > -0.015), 1.6, 0.0)

        # Dar tünel & alçak tavan ödülü
        r_narrow_tuck = np.where(pinch_l | pinch_r | roof_hit, -1.8, 0.0)
        r_narrow_tuck += np.where((clear_l < 0.25) & (al_c > 0.55), 0.7, 0.0)
        r_narrow_tuck += np.where((clear_r < 0.25) & (ar_c > 0.55), 0.7, 0.0)
        r_narrow_tuck += np.where((clear_c < 0.24) & (bh_c < -0.020), 0.8, 0.0)
        # Açık alanda bacakları gereksiz yere kapatma cezasını ekle
        open_space = (clear_l > 0.35) & (clear_r > 0.35) & (clear_c > 0.35) & (self.stall_ema < 0.4)
        r_narrow_tuck += np.where(open_space, -0.35 * (al_c + ar_c), 0.0)

        # Kenar sarması / 1-2 ayak boşta yengeç kurtarma
        right_out = (r_frac < 0.6) & (l_frac >= 0.8)
        left_out = (l_frac < 0.6) & (r_frac >= 0.8)
        r_edge_recover = np.where(right_out, np.where(vy_c > 0.08, 1.4, -1.2), 0.0)
        r_edge_recover += np.where(left_out, np.where(vy_c < -0.08, 1.4, -1.2), 0.0)

        # Çıkmaz / motor stall durumunda geri çıkma ödülü
        r_unjam = np.where((self.stall_ema > 0.52) | (self.stuck_force > 0.5), np.where(vx_c < -0.08, 1.5, -1.5), 0.0)

        # Kaygan zemin (EC-8) yüksek hız cezası
        p_slip = np.where((self.friction < 0.5) & (vx_c > 0.40), -2.5 * (vx_c - 0.36), 0.0)

        # Uçurum cezası & başarısı
        p_cliff = np.where(cliff_fall, -8.0, 0.0)
        cliff_ahead = fc < -0.135
        p_cliff += np.where(cliff_ahead & (vx_c > 0.05), -2.5, 0.0)
        p_cliff += np.where(cliff_ahead & (vx_c <= -0.05) & (np.abs(wz_c) > 0.45), 1.6, 0.0)

        # Komut yumuşatma (P_cmd_smooth)
        cmd_diff = np.array([vx_c, vy_c, wz_c, bh_c, al_c, ar_c]).T - self.prev_cmd
        p_cmd_smooth = -0.30 * np.sum(cmd_diff[:, :3] ** 2, axis=-1) - 0.08 * np.sum(cmd_diff[:, 3:] ** 2, axis=-1)

        rewards = (
            r_progress + r_wall_avoid + r_climb_step + r_narrow_tuck
            + r_edge_recover + r_unjam + p_wall_stall + p_slip + p_cliff + p_cmd_smooth
        ).astype(np.float32)

        self.prev_cmd = np.stack([vx_c, vy_c, wz_c, bh_c, al_c, ar_c], axis=-1)
        reached = new_dist < 0.25
        terminated = cliff_fall | reached
        truncated = (self.step_count >= self.max_steps) & (~terminated)
        dones = terminated | truncated
        self.last_truncated = truncated
        if np.any(truncated):
            _, self.last_final_c_obs, _ = self.get_observations(add_noise=False)
        if np.any(dones):
            self.reset_envs(np.nonzero(dones)[0])

        obs, c_obs, _ = self.get_observations(add_noise=True)
        return obs, c_obs, rewards, dones.astype(np.float32)


def export_nav_policy(
    model: AsymmetricUpperNavPolicy,
    actor_rms: RunningMeanStd,
    yaml_path: Path,
    out_paths: List[Path],
    total_steps: int,
) -> Dict:
    """Eğitilmiş 96D -> 128 -> 128 -> 6 Üst Beyin ağını PolicyArtifact v1 şemasına yazar."""
    weights_dict: Dict[str, list] = {}
    linear_layers = [m for m in model.actor_net if isinstance(m, nn.Linear)]
    for idx, layer in enumerate(linear_layers):
        weights_dict[f"layer_{idx}_w"] = layer.weight.detach().cpu().numpy().tolist()
        weights_dict[f"layer_{idx}_b"] = layer.bias.detach().cpu().numpy().tolist()

    robot_hash = compute_file_sha256(yaml_path)
    weights_sha = compute_dict_sha256(weights_dict)
    manifest = {
        "schema_version": 1,
        "robot": "hexapod_6leg",
        "robot_hash": robot_hash,
        "kind": "perpetual",
        "slot": "nav",
        "description": (
            f"Cat-Morph Mini-Spider 10Hz Hierarchical Upper-Brain RL Policy "
            f"(96D w/ 4-frame Temporal Memory -> 6D Strategic Cmds, {total_steps:,} steps)"
        ),
        "obs_spec": [
            {"term": "elevation_grid_nav", "dim": 63, "scale": 1.0, "clip": 0.40},
            {"term": "tof_side_ceil", "dim": 3, "scale": 1.0, "clip": 1.0},
            {"term": "target_and_clearance", "dim": 4, "scale": 1.0, "clip": 1.0},
            {"term": "posture_and_contacts", "dim": 6, "scale": 1.0, "clip": 1.0},
            {"term": "vel_and_prev_cmd", "dim": 6, "scale": 1.0, "clip": 1.0},
            {"term": "temporal_memory_4frame", "dim": 14, "scale": 1.0, "clip": 1.0},
        ],
        "action_spec": {
            "type": "pd_target_offset",
            "dim": 6,
            "scale": 1.0,
            "clip": 1.0,
        },
        "normalizer": {
            "mean": actor_rms.mean.tolist(),
            "var": actor_rms.var.tolist(),
            "eps": 1e-8,
        },
        "control": {
            "physics_dt": 0.02,
            "decimation": 5,
        },
        "network": {
            "layers": [
                {"in_dim": 96, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 128, "type": "dense", "units": 128, "act": "elu"},
                {"in_dim": 128, "out_dim": 6, "type": "dense", "units": 6, "act": "tanh"},
            ]
        },
        "weights_sha256": weights_sha,
    }
    artifact = {"manifest": manifest, "weights": weights_dict}
    schema_path = WORKSPACE_ROOT / "spec" / "schemas" / "policy_artifact.schema.json"
    validate_policy_artifact(artifact, schema_path=schema_path)

    json_str = json.dumps(artifact, indent=2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json_str, encoding="utf-8")
    return artifact


def run_mujoco_closed_loop_eval(model: AsymmetricUpperNavPolicy, actor_rms: RunningMeanStd, device: torch.device) -> None:
    """Eğitilen Upper-Brain RL ağını dondurulmuş 50 Hz `policy_walk.json` + C++ MuJoCo ile doğrular."""
    import mujoco
    import packages.algos.motion_engine.train_hexapod_pure_rl_5m as lower_tr

    walk_path = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod" / "policy_walk.json"
    if not walk_path.exists():
        print("  [MuJoCo Coupled Check] policy_walk.json bulunamadı, atlanıyor.")
        return

    with open(walk_path, "r", encoding="utf-8") as f:
        w_art = json.load(f)
    w_norm = w_art["manifest"]["normalizer"]
    w_mean = np.array(w_norm["mean"], dtype=np.float64)
    w_inv_std = 1.0 / np.sqrt(np.array(w_norm["var"], dtype=np.float64) + float(w_norm.get("eps", 1e-8)))
    w_weights = w_art["weights"]

    def walk_infer(obs_132: np.ndarray) -> np.ndarray:
        x = np.clip((obs_132 - w_mean) * w_inv_std, -5.0, 5.0)
        for li in range(3):
            W = np.array(w_weights[f"layer_{li}_w"], dtype=np.float64)
            b = np.array(w_weights[f"layer_{li}_b"], dtype=np.float64)
            x = x @ W.T + b
            if li < 2:
                x = np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        return np.clip(x, -1.0, 1.0)

    xml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "model.xml"
    yaml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "robot.yaml"
    env = lower_tr.BatchedHexapodRolloutEnv(xml_path, yaml_path, num_envs=1, num_threads=1)
    model.eval()

    cases = [
        ("MuJoCo EC-3 DiagCorner+Gap", 3.50, 0.0, 0.42, 6.0),
        ("MuJoCo EC-4 SideOverhang", 3.55, 0.30, 0.0, 5.0),
        ("MuJoCo EC-5 NarrowTunnel28cm", -1.75, 0.0, 0.0, 4.5),
        ("MuJoCo EC-6 Climb7cmStep", 5.85, 0.0, 0.0, 5.0),
    ]
    print("-" * 80, flush=True)
    for label, sx, sy, syaw, dur_s in cases:
        env.reset_envs(np.array([0], dtype=np.int64), randomize=False)
        d = env.thread_datas[0]
        mujoco.mj_setState(env.model, d, env.states[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        gz0 = float(env.get_terrain_z(np.array([sx]), np.array([sy]))[0])
        d.qpos[0], d.qpos[1], d.qpos[2] = sx, sy, gz0 + (0.075 if gz0 > 0.02 else 0.074)
        d.qpos[3:7] = [math.cos(syaw / 2.0), 0.0, 0.0, math.sin(syaw / 2.0)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(env.model, d)
        mujoco.mj_getState(env.model, d, env.states[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        env.prev_actions[0] = 0.0
        env.sim_time[0] = 0.0

        h_vx, h_wz, h_fz = np.zeros(4), np.zeros(4), np.zeros(4)
        stall_ema, esc_phase = 0.0, 0.0
        prev_cmd = np.array([0.40, 0.0, 0.0, -0.008, 0.0, 0.0], dtype=np.float32)
        target_x, target_y = sx + 1.80, 0.0
        steps_50hz = int(round(dur_s / 0.020))
        dones_flag = False
        alpha_sum = 0.0
        n_nav = 0

        for s_idx in range(steps_50hz):
            if s_idx % 5 == 0:
                tx, ty, tz = float(env.states[0, 1]), float(env.states[0, 2]), float(env.states[0, 3])
                qw, qx, qy, qz = env.states[0, 4:8]
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                cy_v, sy_v = math.cos(yaw), math.sin(yaw)
                wx_g = tx + cy_v * GRID_LOCAL_X - sy_v * GRID_LOCAL_Y
                wy_g = ty + sy_v * GRID_LOCAL_X + cy_v * GRID_LOCAL_Y
                gz_g = env.get_grid_terrain_z(wx_g, wy_g)
                el_63 = np.clip((gz_g - tz) + 0.074, -0.25, 0.40)

                # Yan ToF (tünel duvarları)
                cl, cr, cc = 1.0, 1.0, 1.0
                if -1.90 <= tx <= -0.45:
                    cl = max(0.05, 0.140 - ty)
                    cr = max(0.05, 0.140 + ty)
                    cc = 0.175 - tz
                dx_g, dy_g = target_x - tx, target_y - ty
                dist_g = math.hypot(dx_g, dy_g)
                y_err = math.atan2(math.sin(math.atan2(dy_g, dx_g) - yaw), math.cos(math.atan2(dy_g, dx_g) - yaw))
                vx_w, vy_w, wz_w = float(env.states[0, 26]), float(env.states[0, 27]), float(env.states[0, 31])
                vx_b = cy_v * vx_w + sy_v * vy_w
                vy_b = -sy_v * vx_w + cy_v * vy_w

                roll_r = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
                pitch_r = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                # Ayak temas fraksiyonu (6 ayaktan yere yakın olanlar)
                foot_lx = np.array([0.14, 0.14, 0.0, 0.0, -0.14, -0.14])
                foot_ly = np.array([0.13, -0.13, 0.15, -0.15, 0.13, -0.13])
                fz_ft = env.get_terrain_z(tx + cy_v * foot_lx - sy_v * foot_ly, ty + sy_v * foot_lx + cy_v * foot_ly)
                in_c = ((fz_ft - (tz - 0.074)) >= -0.055).astype(np.float32)

                h_vx[1:], h_vx[0] = h_vx[:-1].copy(), vx_b
                h_wz[1:], h_wz[0] = h_wz[:-1].copy(), wz_w
                fw_now = float(topk_kth(el_63[_FRONT_CENTER_MASK], 2))
                h_fz[1:], h_fz[0] = h_fz[:-1].copy(), fw_now
                stall_ema = 0.82 * stall_ema + 0.18 * (1.0 if (prev_cmd[0] > 0.15 and abs(vx_b) < 0.045) else 0.0)
                esc_phase = 1.0 if stall_ema > 0.55 else max(0.0, esc_phase - 0.12)

                front_z = el_63[_FRONT_CENTER_MASK]
                front_wall_peak = float(topk_kth(front_z, 3))
                front_cliff_low = float(botk_kth(front_z, 3))
                front_clearance = min(
                    float(np.clip(1.0 - max(front_wall_peak - 0.11, 0.0) * 3.5, 0.0, 1.0)),
                    float(np.clip(1.0 - max(-0.11 - front_cliff_low, 0.0) * 3.5, 0.0, 1.0)),
                )

                o_nav = np.zeros(OBS_DIM, dtype=np.float32)
                o_nav[0:63] = el_63
                o_nav[63:66] = [cl, cr, cc]
                o_nav[66:70] = [min(dist_g / 3.0, 1.0), math.sin(y_err), math.cos(y_err), front_clearance]
                o_nav[70:76] = [
                    roll_r, pitch_r,
                    float(np.mean(in_c[[0, 2, 4]])),
                    float(np.mean(in_c[[1, 3, 5]])),
                    float(np.mean(in_c[[0, 1]])),
                    float(np.mean(in_c[[4, 5]])),
                ]
                o_nav[76:82] = [vx_b, vy_b, wz_w, prev_cmd[0], prev_cmd[1], prev_cmd[2]]
                o_nav[82:86] = h_vx
                o_nav[86:90] = h_wz
                o_nav[90:94] = h_fz
                o_nav[94:96] = [stall_ema, esc_phase]

                with torch.no_grad():
                    na = torch.tensor(actor_rms.normalize(o_nav[None, :]), dtype=torch.float32, device=device)
                    raw_a = model(na).cpu().numpy()[0]
                prev_cmd = decode_nav_action(raw_a)
                alpha_sum += float(0.5 * (prev_cmd[4] + prev_cmd[5]))
                n_nav += 1

            env.commands[0, :6] = prev_cmd
            obs_l, _ = env.get_observations(add_noise=False)
            act_l = walk_infer(obs_l[0])[None, :]
            _, _, _, dn = env.step(act_l, apply_pushes=False)
            if bool(dn[0]):
                dones_flag = True
                break

        dx_tot = float(env.states[0, 1]) - sx
        print(
            f"  [{label}] dx={dx_tot:+.3f}m | end_y={float(env.states[0, 2]):+.3f}m | "
            f"avg_alpha={alpha_sum/max(1,n_nav):.2f} | fell={dones_flag}",
            flush=True,
        )
    model.train()


def train_upper_nav(bc_epochs: int = 45, ppo_updates: int = 85) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaml_path = WORKSPACE_ROOT / "robots" / "hexapod_6leg" / "robot.yaml"

    print("=" * 86, flush=True)
    print("  10 Hz HİYERARŞİK ÜST BEYİN RL NAVİGASYON AĞI (EC-1..EC-12 + 4-KARE BELLEK)", flush=True)
    print(f"  Cihaz: {device} | Ağ: 96 -> 128(ELU) -> 128(ELU) -> 6(Tanh) | 512 Paralel Ortam", flush=True)
    print("=" * 86, flush=True)

    env = VectorizedNavEdgeWorld(num_envs=512, seed=2026)
    model = AsymmetricUpperNavPolicy().to(device)
    actor_rms = RunningMeanStd(shape=(OBS_DIM,))
    critic_rms = RunningMeanStd(shape=(CRITIC_DIM,))

    # ------------------------------------------------------------------
    # AŞAMA A: Behavioral Cloning Warm-Start (12 Kenar Durumu Uzman Gösterisi)
    # ------------------------------------------------------------------
    print("  [Aşama A] 12 Kenar Durumu (EC-1..EC-12) Uzman Toplanıyor & BC Eğitimi...", flush=True)
    bc_obs_list, bc_act_list = [], []
    for _ in range(90):
        obs_np, c_obs_np, info = env.get_observations(add_noise=True)
        actor_rms.update(obs_np)
        critic_rms.update(c_obs_np)
        exp_cmd = env.compute_expert_physical_commands(obs_np, info)
        exp_act = encode_nav_action(exp_cmd)
        bc_obs_list.append(obs_np)
        bc_act_list.append(exp_act)
        # Karışık keşif adımı
        step_cmd = exp_cmd.copy()
        step_cmd[:, :3] += env.rng.normal(0.0, 0.04, size=(env.N, 3))
        env.step(step_cmd)

    bc_obs_all = actor_rms.normalize(np.concatenate(bc_obs_list, axis=0))
    bc_act_all = np.concatenate(bc_act_list, axis=0)
    bc_obs_t = torch.tensor(bc_obs_all, dtype=torch.float32, device=device)
    bc_act_t = torch.tensor(bc_act_all, dtype=torch.float32, device=device)

    bc_opt = optim.Adam(model.actor_net.parameters(), lr=1.5e-3)
    loss_fn = nn.SmoothL1Loss()
    n_samples = bc_obs_t.shape[0]
    bs = 1024
    t0 = time.time()
    for ep in range(1, bc_epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, n_samples, bs):
            idx = perm[st : st + bs]
            pred = model(bc_obs_t[idx])
            l = loss_fn(pred, bc_act_t[idx])
            bc_opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            bc_opt.step()
            ep_loss += float(l.item())
            n_b += 1
        if ep % 15 == 0 or ep == bc_epochs:
            print(f"    BC Epoch {ep:2d}/{bc_epochs} | SmoothL1 Loss: {ep_loss / max(1, n_b):.5f}", flush=True)

    # ------------------------------------------------------------------
    # AŞAMA B: Batched 12-EC PPO İnce Ayarı (Kapalı Döngü Ödül Optimizasyonu)
    # ------------------------------------------------------------------
    print("  [Aşama B] 12-Edge-Case Kapalı Döngü PPO Optimizasyonu Başlatılıyor...", flush=True)
    ppo_opt = optim.Adam(model.parameters(), lr=3.5e-4, eps=1e-5)
    rollout_steps = 32
    env.reset_envs(np.arange(env.N))
    cur_o, cur_co, cur_info = env.get_observations(add_noise=True)

    best_rew = -1e9
    out_paths = [
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod" / "policy_nav.json",
        WORKSPACE_ROOT / "artifacts" / "policies" / "hexapod_6leg" / "policy_nav.json",
        WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies" / "policy_hexapod_nav.json",
    ]
    total_nav_steps = 0

    for upd in range(1, ppo_updates + 1):
        frac = 1.0 - (upd - 1.0) / ppo_updates
        for pg in ppo_opt.param_groups:
            pg["lr"] = 3.5e-4 * max(0.15, frac)

        bc_anchor_coef = 0.85 * max(0.25, frac)
        ro_o = torch.zeros((rollout_steps, env.N, OBS_DIM), dtype=torch.float32, device=device)
        ro_co = torch.zeros((rollout_steps, env.N, CRITIC_DIM), dtype=torch.float32, device=device)
        ro_act = torch.zeros((rollout_steps, env.N, ACT_DIM), dtype=torch.float32, device=device)
        ro_exp = torch.zeros((rollout_steps, env.N, ACT_DIM), dtype=torch.float32, device=device)
        ro_lp = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_rew = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_done = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)
        ro_val = torch.zeros((rollout_steps, env.N), dtype=torch.float32, device=device)

        for st in range(rollout_steps):
            # BC sonrası RMS sabit veya çok yavaş güncelle (giriş dağılımı kaymasını önler)
            critic_rms.update(cur_co)
            no = actor_rms.normalize(cur_o)
            nco = critic_rms.normalize(cur_co)
            no_t = torch.tensor(no, dtype=torch.float32, device=device)
            nco_t = torch.tensor(nco, dtype=torch.float32, device=device)

            exp_act_np = encode_nav_action(env.compute_expert_physical_commands(cur_o, cur_info))
            ro_exp[st] = torch.tensor(exp_act_np, dtype=torch.float32, device=device)

            with torch.no_grad():
                act_t, lp_t, _, val_t = model.get_action_and_value(no_t, nco_t)

            phys_cmd = decode_nav_action(act_t.cpu().numpy())
            next_o, next_co, rew_np, done_np = env.step(phys_cmd)
            if np.any(env.last_truncated):
                trunc_ids = np.nonzero(env.last_truncated)[0]
                with torch.no_grad():
                    trunc_co_t = torch.tensor(
                        critic_rms.normalize(env.last_final_c_obs[trunc_ids]),
                        dtype=torch.float32,
                        device=device,
                    )
                    trunc_v = model.get_value(trunc_co_t).squeeze(-1).cpu().numpy()
                rew_np = rew_np.copy()
                rew_np[trunc_ids] += 0.98 * trunc_v
            _, _, next_info = env.get_observations(add_noise=False)

            ro_o[st] = no_t
            ro_co[st] = nco_t
            ro_act[st] = act_t
            ro_lp[st] = lp_t
            ro_val[st] = val_t
            ro_rew[st] = torch.tensor(rew_np, dtype=torch.float32, device=device)
            ro_done[st] = torch.tensor(done_np, dtype=torch.float32, device=device)
            cur_o, cur_co, cur_info = next_o, next_co, next_info

        total_nav_steps += rollout_steps * env.N

        with torch.no_grad():
            n_co_t = torch.tensor(critic_rms.normalize(cur_co), dtype=torch.float32, device=device)
            next_val = model.get_value(n_co_t).squeeze(-1)
            adv = torch.zeros_like(ro_rew)
            last_gae = 0.0
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - ro_done[t]
                nv = next_val if t == rollout_steps - 1 else ro_val[t + 1]
                delta = ro_rew[t] + 0.98 * nv * nonterm - ro_val[t]
                adv[t] = last_gae = delta + 0.98 * 0.95 * nonterm * last_gae
            ret = adv + ro_val

        b_o = ro_o.reshape(-1, OBS_DIM)
        b_co = ro_co.reshape(-1, CRITIC_DIM)
        b_act = ro_act.reshape(-1, ACT_DIM)
        b_exp = ro_exp.reshape(-1, ACT_DIM)
        b_lp = ro_lp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n_flat = b_o.shape[0]
        inds = np.arange(n_flat)
        for _ in range(4):
            np.random.shuffle(inds)
            for s in range(0, n_flat, 1024):
                mb = inds[s : s + 1024]
                _, new_lp, ent, new_val = model.get_action_and_value(b_o[mb], b_co[mb], b_act[mb])
                ratio = (new_lp - b_lp[mb]).exp()
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.85, 1.15)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                anchor_loss = loss_fn(model(b_o[mb]), b_exp[mb])

                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean() + bc_anchor_coef * anchor_loss
                ppo_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ppo_opt.step()

        mean_rew = float(ro_rew.mean().item())
        if upd % 15 == 0 or upd == ppo_updates:
            print(
                f"    PPO Update {upd:2d}/{ppo_updates} | Nav Adımı: {total_nav_steps:9,d} | "
                f"Ortalama Ödül: {mean_rew:+.3f} | Anchor: {bc_anchor_coef:.2f}",
                flush=True,
            )
        if mean_rew > best_rew and upd >= 15:
            best_rew = mean_rew
            export_nav_policy(model, actor_rms, yaml_path, out_paths, total_nav_steps)

    export_nav_policy(model, actor_rms, yaml_path, out_paths, total_nav_steps)
    print(f"  [EXPORT TAMAMLANDI] ({time.time() - t0:.1f}s) -> {out_paths[0]}", flush=True)
    run_mujoco_closed_loop_eval(model, actor_rms, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-epochs", type=int, default=45)
    parser.add_argument("--ppo-updates", type=int, default=85)
    args = parser.parse_args()
    train_upper_nav(bc_epochs=args.bc_epochs, ppo_updates=args.ppo_updates)
