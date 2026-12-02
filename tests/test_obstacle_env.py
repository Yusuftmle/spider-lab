"""
Faz 2 Testleri: Engel ve Hedef Odaklı Çevre & Ödül Tasarımı Doğrulaması
"""

import math
from pathlib import Path
import numpy as np
import pytest

from packages.envs.obstacle_env import SpiderObstacleNavEnv
from packages.envs.rewards.navigation import (
    TargetProgressReward,
    TargetArrivalReward,
    ObstacleCollisionPenalty,
    ObstacleClearancePenalty,
    LateralAgilityBonus,
    ActionSmoothnessPenalty,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def test_navigation_reward_terms():
    # 1. Target Progress
    prog_rew = TargetProgressReward(weight=10.0)
    assert prog_rew(prev_dist=3.0, curr_dist=2.8) == pytest.approx(2.0)
    assert prog_rew(prev_dist=2.8, curr_dist=3.0) == pytest.approx(-2.0)

    # 2. Target Arrival
    arrival_rew = TargetArrivalReward(bonus=15.0, threshold=0.35)
    assert arrival_rew(curr_dist=0.30) == 15.0
    assert arrival_rew(curr_dist=0.40) == 0.0

    # 3. Collision Penalty
    collision_pen = ObstacleCollisionPenalty(penalty=-20.0)
    assert collision_pen(is_collided=True) == -20.0
    assert collision_pen(is_collided=False) == 0.0

    # 4. Clearance Penalty
    clearance_pen = ObstacleClearancePenalty(weight=-5.0, safety_dist=0.70)
    assert clearance_pen(min_obstacle_dist=0.50) == pytest.approx(-1.0)
    assert clearance_pen(min_obstacle_dist=0.80) == 0.0

    # 5. Lateral Agility
    lateral_bonus = LateralAgilityBonus(weight=3.0, front_danger_dist=0.80)
    # Ön sektörde engel varken yan hız ödülü
    assert lateral_bonus(front_dist=0.50, abs_vy=0.20) > 0.0
    # Yol açıkken lateral bonus tetiklenmez
    assert lateral_bonus(front_dist=1.50, abs_vy=0.20) == 0.0

    # 6. Smoothness Penalty
    smooth_pen = ActionSmoothnessPenalty(weight=-0.05)
    a1 = np.array([0.5, 0.0, 0.0])
    a2 = np.array([0.5, 0.2, 0.0])
    assert smooth_pen(a2, a1) == pytest.approx(-0.05 * 0.04)


def test_obstacle_env_lifecycle_and_shapes():
    env = SpiderObstacleNavEnv()
    obs = env.reset(seed=42)

    assert obs.shape == (23,), f"Beklenen obs shape (23,), Gelen: {obs.shape}"
    assert np.all(np.isfinite(obs)), "Gözlem vektöründe NaN veya Inf var!"

    # 16 Lidar ışını [0, 1.0] aralığında olmalı
    lidar_part = obs[0:16]
    assert np.all(lidar_part >= 0.0)
    assert np.all(lidar_part <= 1.05)

    # 5 Adım at
    action = np.array([0.5, 0.2, 0.1], dtype=np.float32)
    for _ in range(5):
        next_obs, rew, done, info = env.step(action)
        assert next_obs.shape == (23,)
        assert math.isfinite(rew)
        assert isinstance(done, bool)
        assert "reward_breakdown" in info
        assert "dist_to_target" in info
        assert "min_obs_dist" in info
        assert "is_collided" in info


def test_obstacle_env_collision_detection():
    env = SpiderObstacleNavEnv()
    env.reset(seed=42)

    # Robotu ilk engelin tam içine yerleştir (x=1.2, y=0.45)
    is_collided, dist = env._check_collision(1.2, 0.45)
    assert is_collided is True
    assert dist == 0.0

    # Robotu engellerden uzak güvenli bir noktaya yerleştir (x=0.0, y=0.0)
    is_collided_safe, dist_safe = env._check_collision(0.0, 0.0)
    assert is_collided_safe is False
    assert dist_safe > 0.50
