"""
PyTorch Actor-Critic Sinir Ağı Modeli
Web PolicyPort (JsonMlpPolicyRunner) ile %100 uyumlu ağırlık formatı sağlar.
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple, Any
import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_units: int = 64,
        init_noise_std: float = 0.3,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # 1. Aktör (Politika Ağı) - 2 Katman ELU MLP
        self.actor_fc1 = nn.Linear(obs_dim, hidden_units)
        self.actor_fc2 = nn.Linear(hidden_units, action_dim)
        self.actor_act = nn.ELU()

        # Öğrenilebilir log_std (başlangıç std = 0.3, log_std ~= -1.2)
        self.log_std = nn.Parameter(torch.ones(action_dim) * math.log(init_noise_std))

        # 2. Kritik (Değer Ağı)
        self.critic_fc1 = nn.Linear(obs_dim, hidden_units)
        self.critic_fc2 = nn.Linear(hidden_units, 1)
        self.critic_act = nn.ELU()

        # Ortodoksal ilklendirme (Orthogonal initialization)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in [self.actor_fc1, self.actor_fc2, self.critic_fc1, self.critic_fc2]:
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
        # Çıktı katmanına küçük kazanç
        nn.init.orthogonal_(self.actor_fc2.weight, gain=0.01)

    def forward_actor(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aksiyon ortalaması (mean) ve standart sapmasını döner."""
        x = self.actor_act(self.actor_fc1(obs))
        mean = self.actor_fc2(x)
        # log_std'yi [-2.5, 0.0] aralığında sınırla (std: 0.082 - 1.0)
        clamped_log_std = torch.clamp(self.log_std, -2.5, 0.0)
        std = clamped_log_std.exp().expand_as(mean)
        return mean, std

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        """Durum değer tahminini (V) döner."""
        x = self.critic_act(self.critic_fc1(obs))
        value = self.critic_fc2(x)
        return value.squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.forward_actor(obs)
        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.forward_critic(obs)

        return action, log_prob, entropy, value

    def export_actor_weights(self) -> Dict[str, Any]:
        """
        Web JSON formatına uygun ağırlık sözlüğü döner:
        layer_0_w, layer_0_b, layer_1_w, layer_1_b
        """
        w0 = self.actor_fc1.weight.detach().cpu().numpy().tolist()
        b0 = self.actor_fc1.bias.detach().cpu().numpy().tolist()
        w1 = self.actor_fc2.weight.detach().cpu().numpy().tolist()
        b1 = self.actor_fc2.bias.detach().cpu().numpy().tolist()

        return {
            "layer_0_w": w0,
            "layer_0_b": b0,
            "layer_1_w": w1,
            "layer_1_b": b1,
        }
