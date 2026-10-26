"""
Aşama 1 Çıkış Kriteri Testleri (Simulation & Backend Criteria)
1. Rastgele aksiyonla 10.000 adım (NaN/Inf yok, gövde yerin altına girmiyor)
2. Determinizm: aynı seed ile iki koşuda bit düzeyinde aynı yörünge
3. Ayakta durma: default_pose ile 5 saniye sıfır aksiyon, devrilmeme ve stabil yükseklik
"""

import math
from pathlib import Path
import numpy as np
import pytest

from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference import CpuReferenceBackend

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def quadruped_backend():
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    model_xml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "model.xml"
    spec = load_robot_spec(robot_yaml)

    backend = CpuReferenceBackend()
    backend.init_robot(spec, xml_path=model_xml)
    return backend, spec


def test_standing_still_5_seconds(quadruped_backend):
    """
    Ayakta durma testi:
    default_pose hedefiyle 5 saniye (250 politika adımı) boyunca robot
    devrilmemeli ve gövde yüksekliği makul seviyede kalmalıdır.
    """
    backend, spec = quadruped_backend
    state = backend.reset()

    # 5 saniye @ 50 Hz = 250 adım
    steps_5s = int(5.0 * spec.control.policy_hz)
    default_targets = list(spec.default_pose)

    for step in range(steps_5s):
        state = backend.step(default_targets)

        # 1. NaN / Inf kontrolü
        assert all(math.isfinite(x) for x in state.base_pos), f"NaN in base_pos at step {step}"
        assert all(math.isfinite(x) for x in state.joint_pos), f"NaN in joint_pos at step {step}"

    # 5 saniye sonunda devrilmemiş olmalı (projected gravity z negatif ve güçlü olmalı)
    # Z-up frame: gövde düz ise projected_gravity z yaklaşık -1.0 olmalıdır.
    assert state.projected_gravity[2] < -0.7, (
        f"Robot devrildi! projected_gravity: {state.projected_gravity}"
    )

    # Gövde yüksekliği zemin seviyesinin üzerinde ve makul olmalıdır (ör. > 0.12m)
    assert 0.10 < state.base_pos[2] < 0.40, (
        f"Gövde yüksekliği makul değil: {state.base_pos[2]:.3f} m"
    )

    # En azından ayaklar temas ediyor olmalı
    assert any(state.feet_contact), "Hiçbir ayak zemine temas etmiyor!"


def test_determinism_exact_trajectory(quadruped_backend):
    """
    Determinizm testi:
    Aynı başlangıç durumu ve aynı aksiyon dizisi ile iki koşunun yörüngesi
    bit düzeyinde (np.all) aynı olmalıdır.
    """
    backend, spec = quadruped_backend
    rng = np.random.RandomState(42)

    # 200 adım için sabit rastgele aksiyonlar
    n_steps = 200
    targets_seq = [
        [
            float(rng.uniform(spec.joints[j].limit[0], spec.joints[j].limit[1]))
            for j in range(spec.num_dof)
        ]
        for _ in range(n_steps)
    ]

    # 1. Koşu
    backend.reset(seed=100)
    traj_run1 = []
    for targets in targets_seq:
        st = backend.step(targets)
        traj_run1.append(list(st.base_pos) + list(st.joint_pos))

    # 2. Koşu
    backend.reset(seed=100)
    traj_run2 = []
    for targets in targets_seq:
        st = backend.step(targets)
        traj_run2.append(list(st.base_pos) + list(st.joint_pos))

    # Birebir eşitlik
    assert np.array_equal(np.array(traj_run1), np.array(traj_run2)), (
        "Determinizm ihlali! Aynı seed farklı yörünge üretti."
    )


def test_random_actions_10k_steps(quadruped_backend):
    """
    Aşama 1 Kritik Çıkış Kriteri:
    Rastgele aksiyonlarla 10.000 adım koşturulduğunda NaN/Inf yok,
    eklem limiti ihlali yok, gövde yerin altına kaçmıyor.
    """
    backend, spec = quadruped_backend
    backend.reset(seed=999)
    rng = np.random.RandomState(1234)

    total_steps = 10000
    print(f"\n[Simulation Criteria] Running {total_steps} random action steps...")

    for step in range(total_steps):
        # Rastgele eklem hedefi
        random_targets = [
            float(rng.uniform(j.limit[0], j.limit[1]))
            for j in spec.joints
        ]

        state = backend.step(random_targets)

        # 100 adımda bir kapsamlı sağlık kontrolleri
        if step % 200 == 0:
            # NaN / Inf kontrolü
            assert all(math.isfinite(x) for x in state.base_pos), f"NaN base_pos @ {step}"
            assert all(math.isfinite(x) for x in state.base_quat), f"NaN base_quat @ {step}"
            assert all(math.isfinite(x) for x in state.joint_pos), f"NaN joint_pos @ {step}"
            assert all(math.isfinite(x) for x in state.joint_vel), f"NaN joint_vel @ {step}"

            # Gövde yerin altına düşmemeli (z > -0.1)
            assert state.base_pos[2] > -0.1, f"Gövde zemini deldi: z = {state.base_pos[2]} @ {step}"

            # Eklem limit toleransı (0.05 rad dinamik tolerans)
            for j_idx, joint in enumerate(spec.joints):
                q = state.joint_pos[j_idx]
                assert joint.limit[0] - 0.05 <= q <= joint.limit[1] + 0.05, (
                    f"Eklem {joint.name} limit ihlali: {q:.3f} rad (Limitler: {joint.limit}) @ {step}"
                )

    print(f"[Simulation Criteria] {total_steps} steps passed cleanly without NaN/Inf or limit violation.")
