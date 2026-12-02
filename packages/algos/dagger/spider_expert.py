"""
Biyolojik Örümcek Kinematik Yürüyüş Uzmanı (Biological Spider Gait Expert)
Doğadaki eklembacaklıların (Arthropoda / Lycosidae / Wolf Spider) Alternating
Tetrapod Gait yürüyüşünü eliptik yörünge ve faz-kilitli CPG ile modeller:
- Grup A: L1, R2, L3, R4 (Faz ofseti = 0.0)
- Grup B: R1, L2, R3, L4 (Faz ofseti = 0.5)

Hız: ~0.45 - 0.48 m/s ileri akıcı, estetik ve biyomimetik yürüyüş.
"""

from __future__ import annotations
import math
import numpy as np

from packages.core.types import State, Command, RobotSpec


class SpiderKinematicExpert:
    """
    Örümcek için matematiksel ve biyolojik referans hareket jeneratörü.
    Her bacak için (yaw, hip, knee) hedef açılarını eliptik adım eğrileriyle üretir.
    """

    def __init__(
        self,
        robot_spec: RobotSpec,
        frequency_hz: float = 2.2,
        yaw_amplitude: float = 0.38,
        hip_amplitude: float = 0.32,
        knee_lift_amplitude: float = 0.50,
        knee_push_amplitude: float = 0.25,
    ) -> None:
        self.robot_spec = robot_spec
        self.frequency_hz = frequency_hz
        self.yaw_amplitude = yaw_amplitude
        self.hip_amplitude = hip_amplitude
        self.knee_lift_amplitude = knee_lift_amplitude
        self.knee_push_amplitude = knee_push_amplitude

        self.num_dof = robot_spec.num_dof
        self.default_pose = np.array(robot_spec.default_pose, dtype=np.float32)

        # 8 bacak grubu indeksleri (Octopod)
        # Bacaklar: L1(0), R1(1), L2(2), R2(3), L3(4), R3(5), L4(6), R4(7)
        # Her bacak 3 eklemden oluşur: [yaw, hip, knee]
        self.offsets = [0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0]

    def get_expert_pd_targets(self, state: State, cmd: Command, sim_time: float) -> np.ndarray:
        """
        Anlık simülasyon zamanı ve kullanıcı hız komutuna göre
        biyolojik olarak mükemmel 24 eklem PD hedefini döndürür.
        """
        targets = np.copy(self.default_pose)
        vx = cmd.lin_vel_x
        yaw_cmd = cmd.ang_vel_yaw

        speed_factor = np.clip(vx / 0.45, -1.0, 1.0)
        if abs(speed_factor) < 0.05 and abs(yaw_cmd) < 0.05:
            return targets  # Dururken nominal duruş

        for k in range(8):
            phi = (self.frequency_hz * sim_time + self.offsets[k]) % 1.0
            is_right = (k % 2 == 1)
            yaw_sign = -1.0 if is_right else 1.0

            # phi in [0, 1):
            # [0.0, 0.5): Swing Fazı (ayak havada öne atılır)
            # [0.5, 1.0): Stance Fazı (ayak yerde gövdeyi öne iter)
            if phi < 0.5:
                s = phi / 0.5
                lift = math.sin(math.pi * s)
                sweep = (-1.0 + 2.0 * s) * speed_factor

                delta_knee = -lift * self.knee_lift_amplitude
                delta_hip = -lift * self.hip_amplitude * speed_factor
                delta_yaw = -yaw_sign * sweep * self.yaw_amplitude
            else:
                s = (phi - 0.5) / 0.5
                push = math.sin(math.pi * s)
                sweep = (1.0 - 2.0 * s) * speed_factor

                delta_knee = push * self.knee_push_amplitude
                delta_hip = push * self.hip_amplitude * speed_factor
                delta_yaw = yaw_sign * sweep * self.yaw_amplitude

            # Dönüş (Yaw Rate) katkısı
            if abs(yaw_cmd) > 0.05:
                side_dir = 1.0 if is_right else -1.0
                delta_yaw += yaw_cmd * 0.15 * side_dir

            base_idx = k * 3
            targets[base_idx + 0] += delta_yaw
            targets[base_idx + 1] += delta_hip
            targets[base_idx + 2] += delta_knee

        return targets

    def get_expert_action(self, state: State, cmd: Command, sim_time: float) -> np.ndarray:
        """
        Sözleşmeye uygun ham aksiyon vektörünü döndürür:
        pd_target = default_pose + action * action_scale (0.5)
        action = (pd_target - default_pose) / 0.5
        """
        pd_targets = self.get_expert_pd_targets(state, cmd, sim_time)
        action = (pd_targets - self.default_pose) / 0.5
        return np.clip(action, -1.0, 1.0)
