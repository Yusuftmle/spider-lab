"""
Ayak Havada Kalma Süresi Ödülü (Feet Air Time Reward)
Ayakların yerde sürünmesini engelleyip, sırayla yerden havalanıp adım atmasını teşvik eder.
Rudin et al. (ANYmal / Legged Gym) standardına uygundur.
"""

from __future__ import annotations
from typing import List, Optional
import numpy as np
from packages.core.types import StepContext
from packages.core.registry import REWARDS


@REWARDS.register("feet_air_time")
class FeetAirTime:
    """
    Ayak yere ilk bastığı anda (first touchdown), havada kaldığı süre (air time)
    hedef süreden (örn. 0.15s) büyükse ödül verir.
    """

    def __init__(self, weight: float = 1.0, min_air_time_s: float = 0.12) -> None:
        self.name = "feet_air_time"
        self.weight = weight
        self.min_air_time_s = min_air_time_s
        self._air_times = [0.0] * 4
        self._prev_contacts = [True] * 4

    def reset(self) -> None:
        self._air_times = [0.0] * 4
        self._prev_contacts = [True] * 4

    def __call__(self, ctx: StepContext) -> float:
        dt = ctx.dt
        contacts = ctx.state.feet_contact
        num_feet = len(contacts)

        if len(self._air_times) != num_feet:
            self._air_times = [0.0] * num_feet
            self._prev_contacts = [True] * num_feet

        reward = 0.0

        for i in range(num_feet):
            is_contact = contacts[i]
            was_contact = self._prev_contacts[i]

            # Eğer ayak havadaysa süreyi artır
            if not is_contact:
                self._air_times[i] += dt
            else:
                # Ayak yeni yere bastıysa (touchdown) ve havada yeterince kaldıysa ödüllendir
                if not was_contact and self._air_times[i] > self.min_air_time_s:
                    reward += (self._air_times[i] - self.min_air_time_s)
                # Süreyi sıfırla
                self._air_times[i] = 0.0

            self._prev_contacts[i] = is_contact

        return self.weight * reward
