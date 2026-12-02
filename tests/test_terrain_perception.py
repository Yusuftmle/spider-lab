"""
Unit Tests for Procedural Terrain Generator and 2.5D Elevation Perception Grid
-----------------------------------------------------------------------------
Doğrulamalar:
1. Zemin kotu sorguları (düz zemin, merdiven, çukur/hendek, platform, iniş basamakları)
2. Merdiven (Delta z > 0) ile Çukur (Delta z < 0) matematiksel ayrımı
3. 9x7 = 63 noktalı ızgara şekli, sınırları ve bağıl yükseklik normalizasyonu
4. ObsBuilder 'elevation_grid' sözleşme uyumluluğu
"""

import math
import numpy as np
import pytest
from pathlib import Path

from packages.algos.motion_engine.terrain_generator import (
    ProceduralTerrainCourse,
    build_standard_usar_course,
)
from packages.envs.observations.builder import get_term_vector
from packages.core.types import State, Command, StepContext
from packages.core.validator import load_robot_spec


def test_terrain_height_queries():
    course = build_standard_usar_course()

    # 1. Başlangıç Düz Zemin
    z_flat = course.query_height(np.array([0.0]), np.array([0.0]))
    assert abs(z_flat[0]) < 1e-4

    # 2. Tırmanış Merdivenleri (Step 3: x=3.85, top_z=0.120)
    z_step3 = course.query_height(np.array([3.85]), np.array([0.0]))
    assert abs(z_step3[0] - 0.120) < 1e-3

    # 3. 2. Kat Platform 1 (x=5.30, top_z=0.300)
    z_plat1 = course.query_height(np.array([5.30]), np.array([0.0]))
    assert abs(z_plat1[0] - 0.300) < 1e-3

    # 4. TEHLİKELİ HENDEK / ÇUKUR YARIĞI (x=5.875, bottom_z=-0.10)
    z_pit = course.query_height(np.array([5.875]), np.array([0.0]))
    assert z_pit[0] <= -0.10

    # 5. Karşı Geçiş Platform 2 (x=6.40, top_z=0.300)
    z_plat2 = course.query_height(np.array([6.40]), np.array([0.0]))
    assert abs(z_plat2[0] - 0.300) < 1e-3

    # 6. İniş Merdivenleri (Step Down 3: x=7.55, top_z=0.120)
    z_down3 = course.query_height(np.array([7.55]), np.array([0.0]))
    assert abs(z_down3[0] - 0.120) < 1e-3


def test_stair_vs_pit_discrimination():
    """Robotun önündekinin çukur mu yoksa merdiven mi olduğunu kesin olarak ayırt ettiğini doğrula."""
    course = build_standard_usar_course()

    gx, gy = np.meshgrid(np.linspace(0.10, 0.90, 9), np.linspace(-0.30, 0.30, 7), indexing="ij")
    grid_x = gx.reshape(-1)
    grid_y = gy.reshape(-1)

    # Durum A: Merdiven Yaklaşımı (x=3.00, z_torso=0.22, yaw=0)
    torso_x_stair = 3.00
    torso_y_stair = 0.00
    torso_z_stair = 0.220
    yaw_stair = 0.0

    wx_s = torso_x_stair + np.cos(yaw_stair) * grid_x - np.sin(yaw_stair) * grid_y
    wy_s = torso_y_stair + np.sin(yaw_stair) * grid_x + np.cos(yaw_stair) * grid_y
    z_terrain_s = course.query_height(wx_s, wy_s)
    delta_z_stair = np.clip((z_terrain_s - torso_z_stair) + 0.220, -0.35, 0.35)

    # Merdivende en az birkaç nokta pozitif yükselti göstermeli (> +0.03m) ve HİÇBİRİ çukur (< -0.10m) olmamalı
    assert np.any(delta_z_stair > 0.03), "Merdiven yaklaşımında pozitif basamak tespit edilemedi!"
    assert not np.any(delta_z_stair < -0.10), "Merdiven yaklaşımında hatalı çukur sinyali üretildi!"

    # Durum B: Çukur / Hendek Yaklaşımı (x=5.60, z_torso=0.52, yaw=0)
    torso_x_pit = 5.60
    torso_y_pit = 0.00
    torso_z_pit = 0.520  # Platform 1 (+0.30m) üzerindeki robot
    yaw_pit = 0.0

    wx_p = torso_x_pit + np.cos(yaw_pit) * grid_x - np.sin(yaw_pit) * grid_y
    wy_p = torso_y_pit + np.sin(yaw_pit) * grid_x + np.cos(yaw_pit) * grid_y
    z_terrain_p = course.query_height(wx_p, wy_p)
    delta_z_pit = np.clip((z_terrain_p - torso_z_pit) + 0.220, -0.35, 0.35)

    # Çukurda noktalar kesinlikle negatif boşluğa düşmeli (< -0.15m)
    assert np.any(delta_z_pit < -0.15), "Çukur yaklaşımında derin boşluk sinyali tespit edilemedi!"


def test_obs_builder_elevation_grid_integration():
    """Observation builder'ın elevation_grid terimini hatasız bağladığını doğrula."""
    robot_spec = load_robot_spec(Path("robots/hexapod_6leg/robot.yaml"))

    test_grid = [0.05] * 63
    state = State(
        step_count=1,
        time=0.02,
        base_pos=np.zeros(3),
        base_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        base_lin_vel=np.zeros(3),
        base_ang_vel=np.zeros(3),
        projected_gravity=np.array([0.0, 0.0, -1.0]),
        joint_pos=np.zeros(18),
        joint_vel=np.zeros(18),
        feet_contact=np.ones(6, dtype=bool),
        extras={"elevation_grid": test_grid},
    )

    ctx = StepContext(
        state=state,
        prev_state=None,
        command=Command(lin_vel_x=0.3),
        action=np.zeros(18),
        prev_action=np.zeros(18),
        robot_spec=robot_spec,
        dt=0.02,
    )

    vec = get_term_vector("elevation_grid", ctx)
    assert len(vec) == 63
    assert vec == test_grid

    # Extras boş olduğunda sıfır vektörü dönmeli
    state_no_grid = State(
        step_count=1,
        time=0.02,
        base_pos=np.zeros(3),
        base_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        base_lin_vel=np.zeros(3),
        base_ang_vel=np.zeros(3),
        projected_gravity=np.array([0.0, 0.0, -1.0]),
        joint_pos=np.zeros(18),
        joint_vel=np.zeros(18),
        feet_contact=np.ones(6, dtype=bool),
    )
    ctx_no_grid = StepContext(
        state=state_no_grid,
        prev_state=None,
        command=Command(lin_vel_x=0.3),
        action=np.zeros(18),
        prev_action=np.zeros(18),
        robot_spec=robot_spec,
        dt=0.02,
    )
    vec_empty = get_term_vector("elevation_grid", ctx_no_grid)
    assert len(vec_empty) == 63
    assert all(v == 0.0 for v in vec_empty)
