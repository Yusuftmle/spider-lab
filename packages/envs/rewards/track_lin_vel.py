"""
Doğrusal Hız Takip Ödülü (Track Linear Velocity)
"""

from __future__ import annotations
import math
from packages.core.types import StepContext
from packages.core.registry import REWARDS


@REWARDS.register("track_lin_vel")
class TrackLinVel:
    def __init__(self, weight: float = 2.0, sigma: float = 0.25, linear_weight: float = 2.0) -> None:
        self.name = "track_lin_vel"
        self.weight = weight
        self.sigma = sigma
        self.linear_weight = linear_weight

    def __call__(self, ctx: StepContext) -> float:
        cmd_vx = ctx.command.lin_vel_x
        cmd_vy = ctx.command.lin_vel_y
        actual_vx = ctx.state.base_lin_vel[0]
        actual_vy = ctx.state.base_lin_vel[1]

        # 1. Gaussian kernel (hassas hedef hız eşleşmesi)
        err_sq = (cmd_vx - actual_vx) ** 2 + (cmd_vy - actual_vy) ** 2
        exp_reward = math.exp(-err_sq / (self.sigma ** 2))

        # 2. Doğrusal ilerleme teşviki (Sıfır hızdaki sığ gradyanı çözer)
        # min(actual_vx, cmd_vx) ileri hızı hedefe kadar doğrudan ödüllendirir
        lin_bonus = min(actual_vx, cmd_vx) if cmd_vx > 0 else max(actual_vx, cmd_vx)

        return self.weight * exp_reward + self.linear_weight * lin_bonus
