"""
Birim Testleri: Aktif Dusme Engelleme ve Zemin Arama Refleksi (HexapodFallPreventionReflex).
"""

import math
import numpy as np
import pytest

from packages.core.reflex_fall_prevention import HexapodFallPreventionReflex, FallPreventionConfig


def test_reflex_inactive_on_flat_ground():
    """Duz zeminde kucuk acilarda refleksin sifir mudahele ile nominal aksiyonu korudugunu dogrular."""
    reflex = HexapodFallPreventionReflex()
    nominal_act = np.zeros(18, dtype=np.float32)
    default_pose = np.array([0.0, -0.2, 0.2] * 6, dtype=np.float32)

    # Roll = 3 derece (0.05 rad), acisal hiz = 0
    quat_3deg = np.array([0.99965, 0.02617, 0.0, 0.0], dtype=np.float32)
    ang_vel = np.zeros(3, dtype=np.float32)
    contacts = [True] * 6

    action, info = reflex.update(quat_3deg, ang_vel, contacts, nominal_act, default_pose)

    assert info["is_active"] == 0.0
    assert info["blend_weight"] < 0.05
    assert np.allclose(action, nominal_act, atol=0.05)


def test_outrigger_brace_trigger_on_roll():
    """18 derece saga yatis durumunda sag bacaklarin disa acilip (payanda) devreye girdigini dogrular."""
    reflex = HexapodFallPreventionReflex()
    nominal_act = np.zeros(18, dtype=np.float32)
    default_pose = np.array([0.0, -0.2, 0.2] * 6, dtype=np.float32)

    # Roll = 18 derece (~0.314 rad) saga yatis
    half_angle = 18.0 * math.pi / 360.0
    quat_18deg = np.array([math.cos(half_angle), math.sin(half_angle), 0.0, 0.0], dtype=np.float32)
    ang_vel = np.array([1.5, 0.0, 0.0], dtype=np.float32) # Devrilme acisal hizi
    contacts = [True, True, True, True, True, True]

    # Bir kac adim ilerlet (yumusak gecis filtresi)
    for _ in range(10):
        action, info = reflex.update(quat_18deg, ang_vel, contacts, nominal_act, default_pose, dt=0.02)

    assert info["is_active"] == 1.0
    assert info["blend_weight"] > 0.80

    # Sag bacaklar (R1: 3,4,5 / R2: 9,10,11 / R3: 15,16,17)
    # Hip ve Knee eklemlerinde payanda ofseti olmali
    for hip_i, knee_i in [(4, 5), (10, 11), (16, 17)]:
        assert action[hip_i] > 0.20, f"Sag bacak hip eklemi disa acilmadi: {action[hip_i]}"
        assert action[knee_i] > 0.20, f"Sag bacak knee eklemi payanda olarak uzanmadi: {action[knee_i]}"


def test_blind_probing_extends_knee_when_unsupported():
    """Ayak basamaktan bosa ciktiginda CSIRO Weaver mantigiyla knee'nin kademeli zemin aradigini dogrular."""
    reflex = HexapodFallPreventionReflex()
    nominal_act = np.zeros(18, dtype=np.float32)
    default_pose = np.array([0.0, -0.2, 0.2] * 6, dtype=np.float32)

    # 16 derece yatis + R2 ayagi temas etmiyor
    half_angle = 16.0 * math.pi / 360.0
    quat_16deg = np.array([math.cos(half_angle), math.sin(half_angle), 0.0, 0.0], dtype=np.float32)
    ang_vel = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    contacts = [True, True, True, False, True, True] # R2 havada / boslukta

    # 15 adim arama yap
    for _ in range(15):
        action, info = reflex.update(quat_16deg, ang_vel, contacts, nominal_act, default_pose, dt=0.02)

    # R2 knee indeksi: 11
    assert reflex.probing_offsets[3] > 0.20, "R2 ayagi asagi zemin arama yapmadi"
    assert action[11] > 0.30


def test_joint_limits_strictly_respected_under_extreme_tilt():
    """Asiri 45 derece devrilme durumunda bile hedef eklem acilarinin sinirlari kesinlikle asmadigini dogrular."""
    reflex = HexapodFallPreventionReflex()
    # Nominal aksiyon da zaten sınıra yakın verilmiş olsun
    nominal_act = np.ones(18, dtype=np.float32) * 0.9
    default_pose = np.array([0.0, -0.2, 0.2] * 6, dtype=np.float32)

    # Roll = 45 derece
    half_angle = 45.0 * math.pi / 360.0
    quat_45deg = np.array([math.cos(half_angle), math.sin(half_angle), 0.0, 0.0], dtype=np.float32)
    ang_vel = np.array([3.0, 0.0, 0.0], dtype=np.float32)
    contacts = [False] * 6

    for _ in range(20):
        action, _ = reflex.update(quat_45deg, ang_vel, contacts, nominal_act, default_pose, dt=0.02)

    # Tum hedefleri mutlak aciya donustur ve robot.yaml limitleriyle kontrol et
    # yaw: [-0.6, 0.6], hip: [-0.8, 0.8], knee: [-0.5, 1.5]
    for leg_i in range(6):
        yaw_i = leg_i * 3
        hip_i = leg_i * 3 + 1
        knee_i = leg_i * 3 + 2

        target_yaw = default_pose[yaw_i] + action[yaw_i] * 0.50
        target_hip = default_pose[hip_i] + action[hip_i] * 0.50
        target_knee = default_pose[knee_i] + action[knee_i] * 0.50

        assert -0.601 <= target_yaw <= 0.601, f"Yaw limiti asildi: {target_yaw}"
        assert -0.801 <= target_hip <= 0.801, f"Hip limiti asildi: {target_hip}"
        assert -0.501 <= target_knee <= 1.501, f"Knee limiti asildi: {target_knee}"


def test_stilt_mode_activates_on_rubble_and_elevates_torso():
    """Moloz/engebe arazisine girildiginde Stilt modunun devreye girip hip ve knee'yi dikilmeye yonelttigini dogrular."""
    reflex = HexapodFallPreventionReflex()
    nominal_act = np.zeros(18, dtype=np.float32)
    default_pose = np.array([0.0, -0.2, 0.2] * 6, dtype=np.float32)

    quat_flat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ang_vel = np.zeros(3, dtype=np.float32)
    contacts = [True] * 6

    # Moloz arazisinde (is_rubble_terrain=True) 10 adim ilerlet
    for _ in range(15):
        action, info = reflex.update(
            quat_flat, ang_vel, contacts, nominal_act, default_pose, dt=0.02, is_rubble_terrain=True
        )

    assert reflex.is_stilt_active is True
    assert reflex.stilt_blend_weight > 0.70

    # Tum bacaklarin hip ve knee eklemlerinde yukari kalkma ve yere dikilme ofseti olmali
    for leg_i in range(6):
        hip_i = leg_i * 3 + 1
        knee_i = leg_i * 3 + 2
        assert action[hip_i] > 0.15, f"Leg {leg_i} hip dikilmedi: {action[hip_i]}"
        assert action[knee_i] > 0.20, f"Leg {leg_i} knee dikilmedi: {action[knee_i]}"


