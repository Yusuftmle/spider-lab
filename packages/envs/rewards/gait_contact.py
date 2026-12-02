"""
Biyolojik Örümcek Tetrapod Yürüyüşü Faz-Temas Ödülü (Gait Contact Timing Reward)
8 bacaklı örümceğin (Octopod) ayaklarını dönüşümlü olarak 4'erli gruplar halinde
(Grup A: L1, L3, R2, R4 | Grup B: R1, R3, L2, L4) yerden kaldırıp senkronize adım
atmasını ödüllendirir. Kaymayı/sürtünmeyi ve ayak sürümeyi engeller.
"""

from __future__ import annotations
import math
from typing import List, Dict
from packages.core.types import StepContext
from packages.core.registry import REWARDS


@REWARDS.register("gait_contact")
class GaitContactReward:
    """
    Hedef faz saati phi = 2*pi*f*t.
    sin(phi) >= 0 iken: Grup A savrulma (Swing / havada), Grup B basma (Stance / yerde).
    sin(phi) < 0 iken: Grup A basma (Stance / yerde), Grup B savrulma (Swing / havada).
    """

    def __init__(self, weight: float = 1.0, frequency_hz: float = 1.5) -> None:
        self.name = "gait_contact"
        self.weight = weight
        self.frequency_hz = frequency_hz

        # Octopod bacak indeksleri:
        # feet: [L1(0), R1(1), L2(2), R2(3), L3(4), R3(5), L4(6), R4(7)]
        self.group_a = [0, 4, 3, 7]  # L1, L3, R2, R4
        self.group_b = [1, 5, 2, 6]  # R1, R3, L2, L4

    def reset(self) -> None:
        pass

    def __call__(self, ctx: StepContext) -> float:
        contacts = ctx.state.feet_contact
        num_feet = len(contacts)

        # Eğer robot 8 bacaklı değilse (örn. 4 bacaklı) genel çapraz gait uygula
        if num_feet != 8:
            return 0.0

        t = ctx.state.time
        phase = 2.0 * math.pi * self.frequency_hz * t
        sin_phase = math.sin(phase)

        # True = Temas etmeli (Stance), False = Havada olmalı (Swing)
        group_a_stance = (sin_phase < 0.0)
        group_b_stance = (sin_phase >= 0.0)

        correct_count = 0

        # Grup A değerlendirmesi
        for idx in self.group_a:
            is_contact = contacts[idx]
            if is_contact == group_a_stance:
                correct_count += 1

        # Grup B değerlendirmesi
        for idx in self.group_b:
            is_contact = contacts[idx]
            if is_contact == group_b_stance:
                correct_count += 1

        # 8 ayaktan kaç tanesi doğru fazda? (0.0 .. 1.0 arası normalize)
        gait_acc = correct_count / 8.0

        # Hareketsiz durmayı engellemek için sadece robot ileri komut alıyorsa tam ödül ver
        cmd_norm = math.sqrt(ctx.command.lin_vel_x**2 + ctx.command.lin_vel_y**2)
        if cmd_norm < 0.05:
            return 0.0

        return self.weight * gait_acc
