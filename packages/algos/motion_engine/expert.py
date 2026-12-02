"""
Spider Multi-Skill Motion & Kinematic Expert Engine
Microduck mimarisinden esinlenilmiş, 4 temel örümcek hareket ailesini sentezler:
1. 'walk' (Perpetual): Hızlı, dinamik tetrapod avcı yürüyüşü ve omni-directional kontrol
2. 'prowl' (Perpetual / Stance): Yere yapışık alçak pusu sürünüşü (Low clearance stealth crawl)
3. 'threat' (Episodic): Ön 2 bacağı havaya dikip sallayan tarantula savunma duruşu (Threat display)
4. 'self_righting' (Episodic): Sırtüstü devrilince bacakları gerip takla atarak düzelme refleksi
"""

from __future__ import annotations
import math
from typing import Dict, Optional, Tuple
import numpy as np

from packages.core.types import State, Command, RobotSpec


class SpiderMotionExpert:
    """4 temel hareketi matematiksel ve biyomekanik olarak üreten uzman kontrolcü."""

    def __init__(self, robot_spec: RobotSpec) -> None:
        self.robot_spec = robot_spec
        self.num_dof = robot_spec.num_dof
        self.default_pose = np.array(robot_spec.default_pose, dtype=np.float32)

        self.num_legs = self.num_dof // 3

        if self.num_legs == 6:
            # 6 Bacak Biyolojik Hexapod (Tripod Gait: L1-R2-L3 vs R1-L2-R3)
            # L1(0), R1(1), L2(2), R2(3), L3(4), R3(5)
            self.mount_angles = [
                math.radians(45.0),   # L1 (+45°)
                math.radians(-45.0),  # R1 (-45°)
                math.radians(90.0),   # L2 (+90°)
                math.radians(-90.0),  # R2 (-90°)
                math.radians(135.0),  # L3 (+135°)
                math.radians(-135.0), # R3 (-135°)
            ]
            # Tripod faz ofsetleri: Grup A [0, 3, 4] = 0.0, Grup B [1, 2, 5] = 0.5
            self.walk_offsets = [0.0, 0.5, 0.5, 0.0, 0.0, 0.5]
        else:
            # 8 Bacak: L1(0), R1(1), L2(2), R2(3), L3(4), R3(5), L4(6), R4(7)
            # Biyolojik radyal montaj acilari (radyan):
            self.mount_angles = [
                math.radians(45.0),   # L1 (+45°)
                math.radians(-45.0),  # R1 (-45°)
                math.radians(75.0),   # L2 (+75°)
                math.radians(-75.0),  # R2 (-75°)
                math.radians(105.0),  # L3 (+105°)
                math.radians(-105.0), # R3 (-105°)
                math.radians(135.0),  # L4 (+135°)
                math.radians(-135.0), # R4 (-135°)
            ]
            # Tetrapod faz ofsetleri (4 bacak basarken 4 bacak adimlar)
            self.walk_offsets = [0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0]

    def get_action_for_mode(
        self,
        mode: str,
        state: State,
        cmd: Command,
        sim_time: float,
        skill_time: float = 0.0,
        clear_left: float = 1.0,
        clear_right: float = 1.0,
        clear_ceil: float = 1.0,
        snag_flags=None,
        feet_contact=None,
    ) -> np.ndarray:
        """Belirtilen moda göre sözlesmeye uygun [-1, 1] ham aksiyonu üretir."""
        use_unified = mode in ("unified", "unified_walk") or (
            mode == "walk"
            and (
                clear_left < 0.99
                or clear_right < 0.99
                or clear_ceil < 0.99
                or snag_flags is not None
                or feet_contact is not None
            )
        )
        if use_unified:
            targets = self.compute_unified_tactical_targets(
                state,
                cmd,
                sim_time,
                clear_left=clear_left,
                clear_right=clear_right,
                clear_ceil=clear_ceil,
                snag_flags=snag_flags,
                feet_contact=feet_contact,
            )
        elif mode == "walk":
            targets = self._compute_walk_targets(state, cmd, sim_time)
        elif mode == "prowl":
            targets = self._compute_prowl_targets(state, cmd, sim_time)
        elif mode == "threat":
            targets = self._compute_threat_targets(state, cmd, skill_time)
        elif mode == "self_righting":
            targets = self._compute_righting_targets(state, skill_time)
        elif mode in ("climb", "mantle_climb"):
            targets = self.mantle_climb(state, cmd, sim_time, skill_time)
        elif mode == "inverted_walk":
            targets = self.inverted_walk(state, cmd, sim_time, clear_ceil=clear_ceil)
        else:
            targets = np.copy(self.default_pose)

        # Aksiyon ölçüm: action = (target - default_pose) / 0.5
        action = (targets - self.default_pose) / 0.5
        return np.clip(action, -1.0, 1.0)

    def snag_release_unjam(self, leg_idx: int, sim_time: float) -> np.ndarray:
        """Salınım (swing) fazında sıkışan bacağı 1-2 cm geri-aşağı çekip kalçayı burkarak kurtarır."""
        sign_side = 1.0 if (leg_idx % 2 == 0) else -1.0
        up_sign = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0)[leg_idx % 6] if self.num_legs == 6 else sign_side
        twist = float(np.sin(2.0 * np.pi * 6.0 * sim_time))
        # Geri-aşağı esneme + kalça burkma + orak ucu kurtarma açısı
        delta = np.array(
            [
                -0.18 * sign_side + 0.14 * twist,
                -up_sign * (0.20 - 0.10 * abs(twist)),
                -up_sign * 0.28,
            ],
            dtype=np.float32,
        )
        idx = leg_idx * 3
        return self.default_pose[idx : idx + 3] + delta

    def compute_unified_tactical_targets(
        self,
        state: State,
        cmd: Command,
        sim_time: float,
        clear_left: float = 1.0,
        clear_right: float = 1.0,
        clear_ceil: float = 1.0,
        snag_flags=None,
        feet_contact=None,
    ) -> np.ndarray:
        """Agile Walk + Asimetrik Kedi Sıkışması + 500 Hz Foot-Tap + Unjamming tek politikada."""
        targets = self._compute_walk_targets(state, cmd, sim_time)
        ceil_alpha = float(np.clip((0.15 - clear_ceil) / 0.06, 0.0, 1.0))
        alpha_l = max(ceil_alpha, float(np.clip((0.18 - clear_left) / 0.09, 0.0, 1.0)))
        alpha_r = max(ceil_alpha, float(np.clip((0.18 - clear_right) / 0.09, 0.0, 1.0)))

        for leg in range(self.num_legs):
            idx = leg * 3
            if snag_flags is not None and leg < len(snag_flags) and bool(snag_flags[leg]):
                targets[idx : idx + 3] = self.snag_release_unjam(leg, sim_time)
                continue

            is_left = leg % 2 == 0
            alpha = alpha_l if is_left else alpha_r
            sign_side = 1.0 if is_left else -1.0
            up_sign = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0)[leg % 6] if self.num_legs == 6 else sign_side
            row_bias = -1.0 if leg < 2 else (1.0 if leg >= self.num_legs - 2 else 0.0)

            if alpha > 0.01:
                # Dar alanda karın sürtmeden bacakları yanlardan gövdeye yaklaştıran dik dar duruş
                crouch_delta = np.array(
                    [
                        0.20 * sign_side * row_bias,
                        up_sign * 0.20,
                        -up_sign * 0.30,
                    ],
                    dtype=np.float32,
                )
                walk_delta = targets[idx : idx + 3] - self.default_pose[idx : idx + 3]
                # Dar alanda adım genliğini daraltarak çarpmayı önle
                scale = 1.0 - 0.45 * alpha
                targets[idx : idx + 3] = (
                    self.default_pose[idx : idx + 3] + scale * walk_delta + alpha * crouch_delta
                )

            # 500 Hz Foot-Tap erken basma uyumu: ayak teması erken gelirse diz fleksiyonunu yumuşat
            if feet_contact is not None and leg < len(feet_contact) and bool(feet_contact[leg]):
                targets[idx + 1] -= up_sign * 0.05
                targets[idx + 2] -= up_sign * 0.07

        return targets

    def mantle_climb(
        self,
        state: State,
        cmd: Command,
        sim_time: float,
        skill_time: float = 0.0,
    ) -> np.ndarray:
        """Yüksek basamak tutunma (High-Step Mantle Climb) uzman hedef açıları."""
        targets = self._compute_walk_targets(state, cmd, sim_time)
        freq = 1.85
        for leg in range(self.num_legs):
            idx = leg * 3
            fwd_sign = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)[leg % 6] if self.num_legs == 6 else (1.0 if leg % 2 == 0 else -1.0)
            up_sign = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0)[leg % 6] if self.num_legs == 6 else fwd_sign
            phase = (sim_time * freq + float(self.walk_offsets[leg])) % 1.0
            swing = max(0.0, float(np.sin(2.0 * np.pi * phase)))
            if leg < 2:
                # Ön bacaklar basamak üstüne uzanıp orak ucuyla kanca atar
                targets[idx] += 0.14 * fwd_sign
                targets[idx + 1] += up_sign * (0.28 + 0.18 * swing)
                targets[idx + 2] += up_sign * (0.24 - 0.12 * swing)
            else:
                # Orta ve arka bacaklar gövdeyi basamağa iter
                targets[idx + 1] -= up_sign * 0.16
                targets[idx + 2] -= up_sign * 0.18
        return targets

    def inverted_walk(
        self,
        state: State,
        cmd: Command,
        sim_time: float,
        clear_ceil: float = 1.0,
    ) -> np.ndarray:
        """Ters düşmüş veya zırhlı üst kapak üzerinde sürünerek ilerleyen uzman yürüyüşü."""
        targets = self._compute_walk_targets(state, cmd, sim_time)
        squeeze = float(np.clip((0.25 - clear_ceil) / 0.15, 0.0, 1.0))
        for leg in range(self.num_legs):
            idx = leg * 3
            sign_side = 1.0 if (leg % 2 == 0) else -1.0
            walk_delta = targets[idx : idx + 3] - self.default_pose[idx : idx + 3]
            # Femur/tibia yönünü ters çevirerek dorsal kapak üstünden zemini kavra
            targets[idx] = self.default_pose[idx] - 0.85 * walk_delta[0]
            targets[idx + 1] = self.default_pose[idx + 1] - (0.38 - 0.14 * squeeze) * sign_side - 0.7 * walk_delta[1]
            targets[idx + 2] = self.default_pose[idx + 2] + (0.42 - 0.14 * squeeze) * sign_side - 0.7 * walk_delta[2]
        return targets

    def _compute_walk_targets(self, state: State, cmd: Command, sim_time: float) -> np.ndarray:
        """Radyal Sprawl Omnidirectional Yürüyüşü (Durma, Geri, Dönüş, Yanal)."""
        targets = np.copy(self.default_pose)
        vx = cmd.lin_vel_x
        vy = cmd.lin_vel_y
        yaw_cmd = cmd.ang_vel_yaw

        if self.num_legs == 6:
            # 6 Bacak Hexapod Tripod: Radyal + Teğetsel Tam Omnidirectional Kinematik
            speed_factor = float(np.clip(vx / 0.42 if vx >= 0 else vx / 0.38, -1.0, 1.0))
            strafe_factor = float(np.clip(vy / 0.25, -1.0, 1.0))
            yaw_factor = float(np.clip(yaw_cmd / 0.60, -1.0, 1.0))

            lin_act = math.hypot(speed_factor, strafe_factor)
            activity = max(lin_act, abs(yaw_factor))
            if activity < 0.03:
                return targets

            freq = 2.2
            yaw_amp = 0.38
            lift_amp = 0.42 * min(1.0, activity * 1.5)

            up_signs = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0)
            for k in range(6):
                up_sign = up_signs[k]
                phi_mount = self.mount_angles[k]
                tangent_fwd = -1.0 if (k % 2 == 0) else 1.0
                tangent_side = math.cos(phi_mount)
                radial_side = math.sin(phi_mount)

                phi = (freq * sim_time + self.walk_offsets[k]) % 1.0

                lin_component = tangent_fwd * speed_factor + 1.35 * tangent_side * strafe_factor
                rot_component = 0.44 * yaw_factor
                combined_stride = float(np.clip(lin_component + rot_component, -1.0, 1.0))
                radial_stride = float(np.clip(radial_side * strafe_factor, -1.0, 1.0))

                if phi < 0.5:
                    s = phi / 0.5
                    lift = math.sin(math.pi * s)
                    stride = -1.0 + 2.0 * s
                    delta_yaw = stride * yaw_amp * combined_stride
                    delta_hip = up_sign * lift * lift_amp + stride * 0.11 * radial_stride
                    delta_knee = up_sign * lift * 0.30 - stride * 0.25 * radial_stride
                else:
                    s = (phi - 0.5) / 0.5
                    push = math.sin(math.pi * s)
                    stride = 1.0 - 2.0 * s
                    delta_yaw = stride * yaw_amp * combined_stride
                    delta_hip = -up_sign * push * 0.15 + stride * 0.11 * radial_stride
                    delta_knee = -up_sign * push * 0.15 - stride * 0.25 * radial_stride

                base_idx = k * 3
                targets[base_idx + 0] += delta_yaw
                targets[base_idx + 1] += delta_hip
                targets[base_idx + 2] += delta_knee

            return targets

        speed_factor = np.clip(vx / 0.45, -1.0, 1.0)
        strafe_factor = np.clip(vy / 0.25, -1.0, 1.0)
        yaw_factor = np.clip(yaw_cmd / 0.60, -1.0, 1.0)

        lin_act = math.hypot(speed_factor, strafe_factor)
        activity = max(lin_act, abs(yaw_factor))

        # 1. Duruş Durumu: Komut sıfırsa nominal duruşa kilitlenir, bacaklar çırpmaz
        if activity < 0.03:
            return targets

        freq = 1.5
        yaw_amp = 0.35
        lift_amp = 0.28 * min(1.0, activity * 1.5)

        for k in range(self.num_legs):
            phi_mount = self.mount_angles[k]
            tangent_fwd = -math.sin(phi_mount)
            tangent_side = math.cos(phi_mount)

            phi = (freq * sim_time + self.walk_offsets[k]) % 1.0

            # Yönsel doğrusal adım bileşeni
            lin_component = tangent_fwd * speed_factor + 1.45 * tangent_side * strafe_factor
            # Teğetsel açısal dönüş bileşeni (0.42 katsayısı 0.6 rad/s komutunu ~0.65 rad/s fiziksel hıza eşler)
            rot_component = 0.42 * yaw_factor

            combined_stride = float(np.clip(lin_component + rot_component, -1.0, 1.0))

            if phi < 0.5:
                # SWING FAZI: Bacağı kaldır ve sıfırla
                s = phi / 0.5
                lift = math.sin(math.pi * s)
                stride = (-1.0 + 2.0 * s)
                delta_yaw = stride * yaw_amp * combined_stride
                delta_hip = -lift * lift_amp
                delta_knee = -lift * 0.18
            else:
                # STANCE FAZI: Yere bas ve tork üret
                s = (phi - 0.5) / 0.5
                push = math.sin(math.pi * s)
                stride = (1.0 - 2.0 * s)
                delta_yaw = stride * yaw_amp * combined_stride
                delta_hip = push * 0.08
                delta_knee = push * 0.08

            base_idx = k * 3
            targets[base_idx + 0] += delta_yaw
            targets[base_idx + 1] += delta_hip
            targets[base_idx + 2] += delta_knee

        return targets

    def _compute_prowl_targets(self, state: State, cmd: Command, sim_time: float) -> np.ndarray:
        """Pusu / Yere Sifir Sürünme Modu: Alcak govde, genis yayvan durus."""
        targets = np.copy(self.default_pose)
        freq = 1.2
        speed = np.clip(cmd.lin_vel_x / 0.30, -1.0, 1.0)

        for k in range(self.num_legs):
            phi_mount = self.mount_angles[k]
            tangent_fwd = -math.sin(phi_mount)
            phi = (freq * sim_time + self.walk_offsets[k]) % 1.0

            # Pusu: Kalcalari yukari kaldir (hip -0.15), dizleri bukle (knee +0.35)
            prowl_hip_offset = -0.15
            prowl_knee_offset = 0.25

            if phi < 0.5:
                s = phi / 0.5
                lift = math.sin(math.pi * s)
                delta_yaw = (-1.0 + 2.0 * s) * 0.18 * tangent_fwd * speed
                delta_hip = prowl_hip_offset - lift * 0.15
                delta_knee = prowl_knee_offset - lift * 0.10
            else:
                s = (phi - 0.5) / 0.5
                push = math.sin(math.pi * s)
                delta_yaw = (1.0 - 2.0 * s) * 0.18 * tangent_fwd * speed
                delta_hip = prowl_hip_offset + push * 0.03
                delta_knee = prowl_knee_offset + push * 0.03

            base_idx = k * 3
            targets[base_idx + 0] += delta_yaw
            targets[base_idx + 1] += delta_hip
            targets[base_idx + 2] += delta_knee

        return targets

    def _compute_threat_targets(self, state: State, cmd: Command, skill_time: float) -> np.ndarray:
        """Tehdit Duruşu: Ön 2 bacak (L1, R1) havada titrer, arka bacaklar sağlam altlık oluşturur."""
        targets = np.copy(self.default_pose)

        # Ön 2 bacak (L1 = k:0, R1 = k:1) havaya dikilir
        wave = math.sin(6.0 * skill_time) * 0.18

        # L1 (Ön Sol)
        targets[0] = 0.32          # yaw dışa
        targets[1] = -0.75 + wave  # hip yukarı
        targets[2] = 0.35 - wave   # knee öne açılmış

        # R1 (Ön Sağ)
        targets[3] = -0.32
        targets[4] = -0.75 - wave
        targets[5] = 0.35 + wave

        # Kalan bacaklar ağırlığı dengelemek için yere sağlam oturur
        for k in range(2, self.num_legs):
            base_idx = k * 3
            targets[base_idx + 1] += 0.22  # Hip biraz yere basar
            targets[base_idx + 2] -= 0.18  # Knee bükülüp sağlam taban oluşturur

        return targets

    def _compute_righting_targets(self, state: State, skill_time: float) -> np.ndarray:
        """Sırtüstü devrilince kalkma (Self-Righting Roll): Bacakları ters çevirip tork uygular."""
        targets = np.copy(self.default_pose)

        # 3 Fazlı Sırtüstü Düzelme Döngüsü (1.5 saniye)
        t = skill_time % 1.5

        if t < 0.4:
            # Faz 1: Bacaklari govdeye dogru cek
            for k in range(self.num_legs):
                base_idx = k * 3
                targets[base_idx + 1] = -0.50  # Hip iceri
                targets[base_idx + 2] = -0.30  # Knee toplanmis
        elif t < 0.9:
            # Faz 2: Bir tarafa asimetrik guclu tekme (Govdeyi yana devirip duzelten tork)
            for k in range(0, self.num_legs, 2):  # Sol bacaklar
                base_idx = k * 3
                targets[base_idx + 1] = 0.40   # Yere itiş
                targets[base_idx + 2] = -0.70
        else:
            # Faz 3: Ayaklari acip govdeyi durusa gecir
            blend = (t - 0.9) / 0.6
            for k in range(self.num_legs):
                base_idx = k * 3
                targets[base_idx + 0] = self.default_pose[base_idx + 0] * blend
                targets[base_idx + 1] = self.default_pose[base_idx + 1] * blend
                targets[base_idx + 2] = self.default_pose[base_idx + 2] * blend

        return targets
