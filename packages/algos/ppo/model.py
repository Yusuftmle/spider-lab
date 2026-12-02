"""
PyTorch Actor-Critic Sinir Ağı Modeli
Web PolicyPort (JsonMlpPolicyRunner) ile %100 uyumlu ağırlık formatı sağlar.
Keyfi derinlikte MLP (örneğin 128x128) ve DAgger ön-eğitim aktarımı (warm-start) destekler.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Any
import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_units: int | Sequence[int] = (128, 128),
        init_noise_std: float = 0.15,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        if isinstance(hidden_units, int):
            self.hidden_dims = [hidden_units]
        else:
            self.hidden_dims = list(hidden_units)

        # 1. Aktör (Politika Ağı) - ELU MLP
        actor_layers: List[nn.Module] = []
        in_d = obs_dim
        for h in self.hidden_dims:
            actor_layers.append(nn.Linear(in_d, h))
            actor_layers.append(nn.ELU())
            in_d = h
        actor_layers.append(nn.Linear(in_d, action_dim))
        self.actor = nn.Sequential(*actor_layers)

        # Öğrenilebilir log_std (başlangıç std = init_noise_std, std ~= 0.15, log_std ~= -1.90)
        self.log_std = nn.Parameter(torch.ones(action_dim) * math.log(init_noise_std))

        # 2. Kritik (Değer Ağı) - ELU MLP
        critic_layers: List[nn.Module] = []
        in_d = obs_dim
        for h in self.hidden_dims:
            critic_layers.append(nn.Linear(in_d, h))
            critic_layers.append(nn.ELU())
            in_d = h
        critic_layers.append(nn.Linear(in_d, 1))
        self.critic = nn.Sequential(*critic_layers)

        # Ortodoksal ilklendirme (Orthogonal initialization)
        self._init_weights()

    @property
    def actor_fc1(self) -> nn.Linear:
        """Geriye dönük uyumluluk için ilk katman."""
        linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        return linears[0]

    @property
    def actor_fc2(self) -> nn.Linear:
        """Geriye dönük uyumluluk için son katman."""
        linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        return linears[-1]

    def _init_weights(self) -> None:
        actor_linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        critic_linears = [m for m in self.critic if isinstance(m, nn.Linear)]

        for lin in actor_linears[:-1]:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2))
            nn.init.constant_(lin.bias, 0.0)
        nn.init.orthogonal_(actor_linears[-1].weight, gain=0.01)
        nn.init.constant_(actor_linears[-1].bias, 0.0)

        for lin in critic_linears[:-1]:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2))
            nn.init.constant_(lin.bias, 0.0)
        nn.init.orthogonal_(critic_linears[-1].weight, gain=1.0)
        nn.init.constant_(critic_linears[-1].bias, 0.0)

    def forward_actor(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aksiyon ortalaması (mean) ve standart sapmasını döner."""
        mean = self.actor(obs)
        # log_std'yi [-3.0, -0.7] aralığında sınırla (std: ~0.05 - 0.496)
        clamped_log_std = torch.clamp(self.log_std, -3.0, -0.7)
        std = clamped_log_std.exp().expand_as(mean)
        return mean, std

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        """Durum değer tahminini (V) döner."""
        value = self.critic(obs)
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

    def load_pretrained_dagger(self, artifact_or_weights: str | Path | dict) -> None:
        """
        DAgger tarafından eğitilmiş ağırlıkları doğrudan aktör ağına birebir aktarır.
        """
        if isinstance(artifact_or_weights, (str, Path)):
            p = Path(artifact_or_weights)
            if not p.exists():
                raise FileNotFoundError(f"DAgger artifact dosyası bulunamadı: {p}")
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            weights = data.get("weights", data)
        elif isinstance(artifact_or_weights, dict):
            weights = artifact_or_weights.get("weights", artifact_or_weights)
        else:
            raise TypeError(f"Desteklenmeyen ağırlık formatı: {type(artifact_or_weights)}")

        actor_linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        for i, lin in enumerate(actor_linears):
            w_key = f"layer_{i}_w"
            b_key = f"layer_{i}_b"
            if w_key not in weights or b_key not in weights:
                raise KeyError(f"DAgger artifact içinde beklenen {w_key} veya {b_key} anahtarı yok!")

            w_tensor = torch.tensor(weights[w_key], dtype=torch.float32)
            b_tensor = torch.tensor(weights[b_key], dtype=torch.float32)

            if lin.weight.shape != w_tensor.shape:
                raise ValueError(f"{w_key} boyut uyuşmazlığı: Model {lin.weight.shape}, Yüklenen {w_tensor.shape}")
            if lin.bias.shape != b_tensor.shape:
                raise ValueError(f"{b_key} boyut uyuşmazlığı: Model {lin.bias.shape}, Yüklenen {b_tensor.shape}")

            with torch.no_grad():
                lin.weight.copy_(w_tensor)
                lin.bias.copy_(b_tensor)

    def get_network_layers_spec(self) -> List[Dict[str, Any]]:
        """Web şeması için katman tanımlarını döner."""
        actor_linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        specs = []
        for i, lin in enumerate(actor_linears):
            is_last = (i == len(actor_linears) - 1)
            specs.append({
                "type": "dense",
                "units": lin.out_features,
                "act": "linear" if is_last else "elu",
            })
        return specs

    def export_actor_weights(self) -> Dict[str, Any]:
        """
        Web JSON formatına uygun ağırlık sözlüğü döner:
        layer_0_w, layer_0_b, layer_1_w, layer_1_b, layer_2_w, ...
        """
        actor_linears = [m for m in self.actor if isinstance(m, nn.Linear)]
        weights: Dict[str, Any] = {}
        for i, lin in enumerate(actor_linears):
            weights[f"layer_{i}_w"] = lin.weight.detach().cpu().numpy().tolist()
            weights[f"layer_{i}_b"] = lin.bias.detach().cpu().numpy().tolist()
        return weights
