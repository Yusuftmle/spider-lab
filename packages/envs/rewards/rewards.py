"""
Modüler Ödül Terimleri (Reward Terms)
Registry tabanlı, yapılandırılabilir ve bağımsız eklentiler.
"""

from __future__ import annotations
import math
from typing import Optional
from packages.core.types import StepContext
from packages.core.registry import REWARDS


@REWARDS.register("upright")
class Upright:
    """Robot gövdesinin dik kalmasını ödüllendirir (Z-up projeksiyonu)."""

    def __init__(self, weight: float = 0.5) -> None:
        self.name = "upright"
        self.weight = weight

    def __call__(self, ctx: StepContext) -> float:
        # projected_gravity[2] -1.0 ise robot tam diktir.
        # gz -1 ile 1 arasındadır. [-1, 0] aralığını [1, 0] ödülüne eşle.
        gz = ctx.state.projected_gravity[2]
        upright_metric = max(0.0, -gz)
        return self.weight * upright_metric


@REWARDS.register("action_rate")
class ActionRate:
    """Aksiyon değişim hızını (türevini) cezalandırarak yumuşak servo hareketi sağlar."""

    def __init__(self, weight: float = -0.01) -> None:
        self.name = "action_rate"
        self.weight = weight

    def __call__(self, ctx: StepContext) -> float:
        if ctx.prev_action is None:
            return 0.0
        diff_sq = sum((curr - prev) ** 2 for curr, prev in zip(ctx.action, ctx.prev_action))
        return self.weight * diff_sq


@REWARDS.register("energy")
class Energy:
    """Aşırı tork ve enerji harcamasını cezalandırır (servo koruma)."""

    def __init__(self, weight: float = -0.001) -> None:
        self.name = "energy"
        self.weight = weight

    def __call__(self, ctx: StepContext) -> float:
        # Aksiyon karesi üzerinden enerji tüketim vekili
        torque_sq = sum(a ** 2 for a in ctx.action)
        return self.weight * torque_sq


@REWARDS.register("alive")
class AliveReward:
    """Robot ayakta kaldığı her adım için sabit ödül."""

    def __init__(self, weight: float = 0.5) -> None:
        self.name = "alive"
        self.weight = weight

    def __call__(self, ctx: StepContext) -> float:
        return self.weight
