"""
Otonom Navigasyon ve Engelden Kaçınma Ödül Fonksiyonları
Extreme Parkour & Microduck standartlarında:
1. TargetProgress: Hedefe yaklaşmayı ödüllendirir (Delta dist).
2. TargetArrival: Hedefe varış bonusu (+10.0).
3. ObstacleCollision: Engelle çarpışma durumunda sert ceza (-15.0) ve sonlandırma.
4. ObstacleClearance: Engel yakın alanında (0.70m altı) itici potansiyel ceza.
5. LateralAgility: Ön sektörde engel varken örümceğin yan adımla (strafe) sıyrılmasını teşvik eder.
6. ActionSmoothness: Ani ivmelenme ve motor sarsıntısını cezalandırır.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class TargetProgressReward:
    """Hedefe olan mesafenin azalmasını ödüllendirir (+weight * delta_dist)."""

    def __init__(self, weight: float = 12.0) -> None:
        self.name = "target_progress"
        self.weight = weight

    def __call__(self, prev_dist: float, curr_dist: float) -> float:
        delta = prev_dist - curr_dist
        return self.weight * delta


class TargetArrivalReward:
    """Hedefe 0.35m yaklaşıldığında verilen tek seferlik varış ödülü."""

    def __init__(self, bonus: float = 10.0, threshold: float = 0.35) -> None:
        self.name = "target_arrival"
        self.bonus = bonus
        self.threshold = threshold

    def __call__(self, curr_dist: float) -> float:
        return self.bonus if curr_dist < self.threshold else 0.0


class ObstacleCollisionPenalty:
    """Robot gövdesi veya bacaklarının engele çarpması durumunda verilen sert ceza."""

    def __init__(self, penalty: float = -15.0) -> None:
        self.name = "obstacle_collision"
        self.penalty = penalty

    def __call__(self, is_collided: bool) -> float:
        return self.penalty if is_collided else 0.0


class ObstacleClearancePenalty:
    """Robot engellere tehlikeli biçimde yaklaştığında (safety_dist altı) yumuşak itici alan cezası."""

    def __init__(self, weight: float = -3.0, safety_dist: float = 0.70) -> None:
        self.name = "obstacle_clearance"
        self.weight = weight
        self.safety_dist = safety_dist

    def __call__(self, min_obstacle_dist: float) -> float:
        if min_obstacle_dist < self.safety_dist:
            # 0.70'den 0'a doğru yaklaştıkça artan ceza
            penetration = self.safety_dist - min_obstacle_dist
            return self.weight * penetration
        return 0.0


class LateralAgilityBonus:
    """
    Ön sektörde engel varken robotun sadece durmak veya geri gitmek yerine
    örümceklere özgü yanal yürüme (strafe) ile engelden sıyrılmasını teşvik eder.
    """

    def __init__(self, weight: float = 2.0, front_danger_dist: float = 0.85) -> None:
        self.name = "lateral_agility"
        self.weight = weight
        self.front_danger_dist = front_danger_dist

    def __call__(self, front_dist: float, abs_vy: float) -> float:
        if front_dist < self.front_danger_dist:
            # Ön sektör tıkalıyken yan adımı ödüllendir
            return self.weight * min(1.0, abs_vy * 3.0)
        return 0.0


class ActionSmoothnessPenalty:
    """Aksiyon değişim hızının karesini cezalandırır (-weight * ||a_t - a_{t-1}||^2)."""

    def __init__(self, weight: float = -0.02) -> None:
        self.name = "action_smoothness"
        self.weight = weight

    def __call__(self, curr_act: np.ndarray, prev_act: Optional[np.ndarray]) -> float:
        if prev_act is None:
            return 0.0
        diff_sq = float(np.sum((curr_act - prev_act) ** 2))
        return self.weight * diff_sq
