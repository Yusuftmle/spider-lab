"""
Perturbasyon ve Domain Randomization Terimleri (Events)
"""

from __future__ import annotations
import random
from typing import Tuple, List, Optional
from packages.core.types import Array
from packages.core.protocols import PhysicsBackend
from packages.core.registry import EVENTS


@EVENTS.register("push")
class PushEvent:
    """Robot gövdesine rastgele aralıklarla itme kuvveti uygular."""

    def __init__(self, interval_s: Tuple[float, float] = (2.0, 5.0), max_vel: float = 0.6) -> None:
        self.interval_s = interval_s
        self.max_vel = max_vel
        self._next_push_step = 0

    def apply(self, backend: PhysicsBackend, step_count: int, dt: float = 0.02) -> None:
        if step_count >= self._next_push_step:
            # Rastgele kuvvet vektörü üret
            angle = random.uniform(0, 2 * 3.14159)
            magnitude = random.uniform(0.1, self.max_vel) * 20.0  # N cinsinden yaklaşık impuls
            force = [magnitude * math.cos(angle), magnitude * math.sin(angle), 0.0]
            backend.apply_external_force("torso", force, duration_s=dt)

            # Bir sonraki itme adımını belirle
            next_interval = random.uniform(self.interval_s[0], self.interval_s[1])
            self._next_push_step = step_count + int(next_interval / dt)
