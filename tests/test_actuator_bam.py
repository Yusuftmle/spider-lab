"""Tests for Hexapod BAM Actuator & Backlash Engine."""

import math
import numpy as np
import pytest

from packages.core.actuator_bam import BAMActuatorConfig, HexapodBAMActuatorGroup


def test_bam_actuator_wiredwhite_parity():
    """WiredWhite 29 Ekim 2026 hesaplamasıyla birebir örtüşmeyi test eder."""
    cfg = BAMActuatorConfig(
        nominal_voltage=12.0,
        voltage_sag_gain=0.012,
        kt=1.65,
        ke=0.72,
        r_wind=1.05,
        pwm_duty=0.85,
        friction_coulomb=0.035,
        friction_stribeck=0.025,
        stribeck_vel=0.15,
        gear_loss_factor=0.04,
        backlash_half_rad=0.014,
        effort_max=20.0,
    )
    bam = HexapodBAMActuatorGroup(num_dof=18, cfg=cfg)

    # 1. WiredWhite Çalışma Noktası Doğrulaması:
    # 6 bacaklı alternatif tripod yürüyüşünde 3 bacak yerdedir (N_stance = 3).
    # Bacak başına tepe tork ~3.20 Nm, toplam yük ~13.93 Nm.
    qpos = np.zeros(18, dtype=np.float32)
    qvel_speed = np.zeros(18, dtype=np.float32)
    targets = np.zeros(18, dtype=np.float32)
    kps = np.full(18, 30.0, dtype=np.float32)
    kds = np.full(18, 0.5, dtype=np.float32)

    # 3 basan bacağa (Tripod: bacak 0, 2, 4) ~3.2 Nm yük bindir
    # 3.2 Nm * 3 bacak * 1.45 ~ 13.93 Nm toplam yük
    stance_joints = [1, 7, 13] # 3 bacağın kalça eklemleri
    for j in stance_joints:
        targets[j] = 0.165
        qvel_speed[j] = 4.5

    # Birkaç adım ile dişli boşluğunu oturt
    for _ in range(5):
        torques_at_speed = bam.compute_control_torques(targets, qpos, qvel_speed, kps, kds)

    # Batarya gerilim çökmesi WiredWhite (%1.39) ile birebir örtüşmelidir
    assert 1.0 <= bam.last_voltage_sag_pct <= 2.0
    assert 11.70 <= bam.last_effective_voltage <= 11.90

    # 2. Hız altındaki azami net tork kapasitesi (Available Torque at 4.5 rad/s)
    # WiredWhite: Available net torque = 10.25 Nm
    # Eklem tam güç istediğinde bu tork sınırına kadar çıkabilmelidir
    targets_max = np.zeros(18, dtype=np.float32)
    targets_max[1] = 1.0 # 1. eklem tam güç talep eder
    torques_max = bam.compute_control_torques(targets_max, qpos, qvel_speed, kps, kds)
    
    assert 9.8 <= abs(torques_max[1]) <= 10.8

    # 3. Hız = 0 (Stall) durumunda PWM=0.85 ile net tork ~15.1 - 15.8 Nm olmalıdır
    targets_stall = np.zeros(18, dtype=np.float32)
    targets_stall[1] = 1.0
    qvel_zero = np.zeros(18, dtype=np.float32)
    torques_stall = bam.compute_control_torques(targets_stall, qpos, qvel_zero, kps, kds)
    assert 14.5 <= abs(torques_stall[1]) <= 16.5


def test_backlash_deadband_engagement():
    """Dişli yön değiştirirken dead-band içindeki tork söndürmesini test eder."""
    cfg = BAMActuatorConfig(backlash_half_rad=0.014)
    bam = HexapodBAMActuatorGroup(num_dof=18, cfg=cfg)

    qpos = np.zeros(18, dtype=np.float32)
    qvel = np.zeros(18, dtype=np.float32)
    bam.reset(qpos)

    # Tam temas halinde ileri bas
    targets_fwd = np.full(18, 0.5, dtype=np.float32)
    kps = np.full(18, 30.0, dtype=np.float32)
    kds = np.full(18, 0.5, dtype=np.float32)

    for _ in range(5):
        torques_fwd = bam.compute_control_torques(targets_fwd, qpos, qvel, kps, kds)
    assert torques_fwd[0] > 1.0

    # Ani yön değişimi: Bacak açısı henüz değişmeden ters komut verildiği ilk anda
    # histerezis boşluk penceresinde tork aktarımı sıfırlanmalıdır
    targets_rev = np.full(18, -0.5, dtype=np.float32)
    # Ters yönde ilk adımda dişli boşlukta serbest döner
    torques_inside_backlash = bam.compute_control_torques(targets_rev, qpos, qvel, kps, kds, dt=0.0001)

    assert abs(torques_inside_backlash[0]) < 0.01
