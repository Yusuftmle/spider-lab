"""
Aktif Dusme Engelleme ve Zemin Arama Refleks Katmani (HexapodFallPreventionReflex).

Boston Dynamics Spot ve CSIRO Weaver prensiplerine dayali 3 asamali guvenlik mimarisi:
1. Aktif Payanda Refleksi (Reactive Outrigger Brace):
   - Roll > 15 deg veya Roll Rate > 1.2 rad/s durumunda dusen taraftaki bacaklari disa acar,
     destek poligonunu genisletir ve CoM'u asagi ceker.
2. Uyumlu Suspansiyon (Compliant Landing & Damping):
   - Zemine temas aninda motor katsayilarini dinamik modüle eder (artirilmis kd sonumleme),
     carpma enerjisini emer ve robotun ziplamasini engeller.
3. CSIRO Weaver Zemin Arama (Blind Probing):
   - Bosluga basan veya basamaktan asagi bosa cikan bacak temas bulana kadar asagi uzanir,
     diger bacaklar govdeyi dengede kilitler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class FallPreventionConfig:
    """Refleks esik ve kazanc parametreleri."""
    roll_trigger_rad: float = 0.2618  # 15 derece
    roll_rate_trigger: float = 1.20   # rad/s
    pitch_trigger_rad: float = 0.3142 # 18 derece
    pitch_rate_trigger: float = 1.40  # rad/s
    recovery_exit_rad: float = 0.1222 # 7 derece (histerezis cikisi)

    # Payanda genleme genlikleri (eklem limitleri dahilinde)
    outrigger_hip_offset: float = 0.35   # hip acisini disa acar
    outrigger_knee_offset: float = 0.30  # dizi yere dogru uzatir
    squat_offset: float = 0.15           # agirlik merkezini dusurme

    # Uyumlu suspansiyon carpani
    damping_boost: float = 1.85          # Temas aninda kd carpani
    stiffness_soften: float = 0.70       # Temas aninda kp yumusatma

    # CSIRO Weaver zemin arama parametreleri
    probing_speed: float = 0.03          # Adim basi knee uzama hizi (rad/adim)
    probing_max_extension: float = 0.45  # Maksimum asagi uzanma limiti

    # 4. Örümceksi Basamak Tırmanış & Aşırma (Arachnid Mantle / Climbing Reflex)
    enable_climbing_mantle: bool = True
    climb_pitch_trigger_rad: float = 0.12  # ~7 derece burun kalkışı
    climb_front_reach_hip: float = -0.45   # Ön femur yukarı çeker (-pitch)
    climb_front_reach_knee: float = 0.55   # Ön tibia basamağın üstüne pençe atar (+knee)
    climb_rear_push_hip: float = 0.35      # Arka femur arkadan iter (+hip)
    climb_rear_push_knee: float = 0.25     # Arka tibia gövdeyi basamağın üstüne fırlatır

    # 5. Stilt (Yüksek Ayak) Enkaz Duruşu & Dikey Yoklama Modu (Science Robotics 2020/2021)
    enable_stilt_mode: bool = True
    stilt_hip_offset: float = 0.32        # Femuru aşağı dik konuma getirir (+hip)
    stilt_knee_offset: float = 0.40       # Tibiayı yere dik sütun yapar (+knee)
    stilt_yaw_narrowing: float = 0.16     # Duruş yarıçapını 82 cm -> 55 cm'ye daraltır
    vertical_probing_speed: float = 0.045
    vertical_probing_max_extension: float = 0.50

    # Eklem guvenlik limitleri (robot.yaml ile birebir kilitli)
    yaw_limits: Tuple[float, float] = (-0.60, 0.60)
    hip_limits: Tuple[float, float] = (-0.80, 0.80)
    knee_limits: Tuple[float, float] = (-0.50, 1.50)


class HexapodFallPreventionReflex:
    """BAM donanim limitleriyle uyumlu, tork siçramasiz aktif payanda ve tırmanış refleksi."""

    def __init__(self, config: Optional[FallPreventionConfig] = None):
        self.cfg = config or FallPreventionConfig()
        self.num_dof = 18
        self.blend_weight = 0.0  # Yumusak gecis filtresi [0.0, 1.0]
        self.climb_blend_weight = 0.0  # Tırmanış geçiş filtresi [0.0, 1.0]
        self.stilt_blend_weight = 0.0  # Stilt enkaz geçiş filtresi [0.0, 1.0]
        self.probing_offsets = np.zeros(6, dtype=np.float32) # Her ayak icin arama uzamasi
        self.is_active = False
        self.is_climbing = False
        self.is_stilt_active = False

    def update(
        self,
        base_quat: np.ndarray,
        base_ang_vel: np.ndarray,
        feet_contact: List[bool],
        nominal_action: np.ndarray,
        default_pose: np.ndarray,
        dt: float = 0.02,
        front_stumble: bool = False,
        front_obstacle_near: bool = False,
        is_rubble_terrain: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Girdi: IMU yonelimi, acisal hiz, ayak temaslari, nominal yuruyus aksiyonu ve tırmanış tetikleyicileri.
        Cikti: Refleksle harmanlanmis guvenli PD hedef ofsetleri ve kazanc modülasyonu.
        """
        # 1. Roll ve Pitch Açılarını Hesapla (Quaternion -> Euler)
        w, x, y, z = base_quat[0], base_quat[1], base_quat[2], base_quat[3]
        
        # Roll (X etrafinda yan yatis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Pitch (Y etrafinda one/arkaya yatis)
        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1.0:
            pitch = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch = math.asin(sinp)

        omega_x = float(base_ang_vel[0])
        omega_y = float(base_ang_vel[1])

        # 2. Tehlike Tespiti ve Histerezis
        roll_danger = abs(roll) > self.cfg.roll_trigger_rad or abs(omega_x) > self.cfg.roll_rate_trigger
        pitch_danger = abs(pitch) > self.cfg.pitch_trigger_rad or abs(omega_y) > self.cfg.pitch_rate_trigger

        if roll_danger or pitch_danger:
            self.is_active = True
            target_blend = 1.0
        elif abs(roll) < self.cfg.recovery_exit_rad and abs(pitch) < self.cfg.recovery_exit_rad:
            self.is_active = False
            target_blend = 0.0
        else:
            target_blend = self.blend_weight  # Mevcut seviyede kal

        # Yumusak gecis (Sarsintisiz devreye girme / cikma)
        blend_alpha = 1.0 - math.exp(-dt * 15.0)  # ~70 ms tepki suresi
        self.blend_weight = (1.0 - blend_alpha) * self.blend_weight + blend_alpha * target_blend

        reflex_offset = np.zeros(self.num_dof, dtype=np.float32)

        leg_indices = [
            (0, 1, 2),   # L1
            (3, 4, 5),   # R1
            (6, 7, 8),   # L2
            (9, 10, 11), # R2
            (12, 13, 14),# L3
            (15, 16, 17) # R3
        ]

        # 2.5 STILT (YÜKSEK AYAK) ENKAZ MODU (IMU eğimi veya harici zemin tespitinde tetiklenir)
        if self.cfg.enable_stilt_mode:
            stilt_triggered = is_rubble_terrain or front_obstacle_near or abs(pitch) > 0.08 or abs(roll) > 0.12
            self.is_stilt_active = stilt_triggered
            target_stilt = 1.0 if self.is_stilt_active else 0.0
            stilt_alpha = 1.0 - math.exp(-dt * 8.0)
            self.stilt_blend_weight = (1.0 - stilt_alpha) * self.stilt_blend_weight + stilt_alpha * target_stilt

            if self.stilt_blend_weight > 0.01:
                for leg_i in range(6):
                    yaw_i, hip_i, knee_i = leg_indices[leg_i]
                    reflex_offset[hip_i] += self.cfg.stilt_hip_offset * self.stilt_blend_weight
                    reflex_offset[knee_i] += self.cfg.stilt_knee_offset * self.stilt_blend_weight

                    if leg_i == 0: reflex_offset[yaw_i] -= self.cfg.stilt_yaw_narrowing * self.stilt_blend_weight
                    elif leg_i == 1: reflex_offset[yaw_i] += self.cfg.stilt_yaw_narrowing * self.stilt_blend_weight
                    elif leg_i == 4: reflex_offset[yaw_i] += self.cfg.stilt_yaw_narrowing * self.stilt_blend_weight
                    elif leg_i == 5: reflex_offset[yaw_i] -= self.cfg.stilt_yaw_narrowing * self.stilt_blend_weight

        # 3. Aktif Payanda Refleksi (Roll / Yan Devrilme Korumasi)
        if self.blend_weight > 0.01:
            falling_right = (roll > 0.0) or (omega_x > 0.0 and roll > -0.05)

            if falling_right:
                for leg_idx, (yaw_i, hip_i, knee_i) in enumerate([(3,4,5), (9,10,11), (15,16,17)]):
                    reflex_offset[hip_i] += self.cfg.outrigger_hip_offset * self.blend_weight
                    reflex_offset[knee_i] += self.cfg.outrigger_knee_offset * self.blend_weight
                for leg_idx, (yaw_i, hip_i, knee_i) in enumerate([(0,1,2), (6,7,8), (12,13,14)]):
                    reflex_offset[knee_i] -= self.cfg.squat_offset * 0.5 * self.blend_weight
            else:
                for leg_idx, (yaw_i, hip_i, knee_i) in enumerate([(0,1,2), (6,7,8), (12,13,14)]):
                    reflex_offset[hip_i] -= self.cfg.outrigger_hip_offset * self.blend_weight
                    reflex_offset[knee_i] += self.cfg.outrigger_knee_offset * self.blend_weight
                for leg_idx, (yaw_i, hip_i, knee_i) in enumerate([(3,4,5), (9,10,11), (15,16,17)]):
                    reflex_offset[knee_i] -= self.cfg.squat_offset * 0.5 * self.blend_weight

        # 4. CSIRO Weaver & Science Robotics Dikey Ayak Yoklama (Vertical Probing)
        for leg_i in range(6):
            has_contact = feet_contact[leg_i] if leg_i < len(feet_contact) else True
            yaw_i, hip_i, knee_i = leg_indices[leg_i]

            if not has_contact:
                probe_step = self.cfg.vertical_probing_speed * 1.5 if self.is_stilt_active else self.cfg.probing_speed
                self.probing_offsets[leg_i] = min(
                    self.cfg.vertical_probing_max_extension,
                    self.probing_offsets[leg_i] + probe_step
                )
                if self.is_stilt_active:
                    reflex_offset[yaw_i] *= 0.65
            else:
                self.probing_offsets[leg_i] = max(0.0, self.probing_offsets[leg_i] - self.cfg.probing_speed * 3.0)

            reflex_offset[knee_i] += self.probing_offsets[leg_i]

        # 5. Örümceksi Basamak Tırmanış & Gövde Aşırma Refleksi (Arachnid Mantle Reflex)
        if self.cfg.enable_climbing_mantle:
            climb_triggered = front_stumble or front_obstacle_near or (pitch > self.cfg.climb_pitch_trigger_rad)
            if climb_triggered and not roll_danger:
                self.is_climbing = True
                target_climb = 1.0
            else:
                self.is_climbing = False
                target_climb = 0.0

            climb_alpha = 1.0 - math.exp(-dt * 12.0)
            self.climb_blend_weight = (1.0 - climb_alpha) * self.climb_blend_weight + climb_alpha * target_climb

            if self.climb_blend_weight > 0.01:
                # Ön bacaklar (L1: 0,1,2 ve R1: 3,4,5): Uzanma ve basamağın üstüne pençe atma
                for yaw_i, hip_i, knee_i in [(0, 1, 2), (3, 4, 5)]:
                    reflex_offset[hip_i] += self.cfg.climb_front_reach_hip * self.climb_blend_weight
                    reflex_offset[knee_i] += self.cfg.climb_front_reach_knee * self.climb_blend_weight

                # Arka bacaklar (L3: 12,13,14 ve R3: 15,16,17): Gövdeyi arkadan yukarı ve ileri itme
                for yaw_i, hip_i, knee_i in [(12, 13, 14), (15, 16, 17)]:
                    reflex_offset[hip_i] += self.cfg.climb_rear_push_hip * self.climb_blend_weight
                    reflex_offset[knee_i] += self.cfg.climb_rear_push_knee * self.climb_blend_weight

        # 6. Nominal Aksiyon ile Refleksi Harmanla
        effective_action = nominal_action + reflex_offset

        # 7. Eklem Limitleri Korumasi (robot.yaml ile kilitli)
        # Hedef mutlak pozisyon: default_pose + action * 0.50
        # Buradaki target_pose'un fiziksel sinirlari asla asmadigindan emin oluyoruz
        for leg_i in range(6):
            yaw_i, hip_i, knee_i = leg_indices[leg_i]
            
            # Yaw
            cur_yaw = default_pose[yaw_i] + effective_action[yaw_i] * 0.50
            clamped_yaw = np.clip(cur_yaw, self.cfg.yaw_limits[0], self.cfg.yaw_limits[1])
            effective_action[yaw_i] = (clamped_yaw - default_pose[yaw_i]) / 0.50

            # Hip
            cur_hip = default_pose[hip_i] + effective_action[hip_i] * 0.50
            clamped_hip = np.clip(cur_hip, self.cfg.hip_limits[0], self.cfg.hip_limits[1])
            effective_action[hip_i] = (clamped_hip - default_pose[hip_i]) / 0.50

            # Knee
            cur_knee = default_pose[knee_i] + effective_action[knee_i] * 0.50
            clamped_knee = np.clip(cur_knee, self.cfg.knee_limits[0], self.cfg.knee_limits[1])
            effective_action[knee_i] = (clamped_knee - default_pose[knee_i]) / 0.50

        # Son guvenlik kirpmasi
        final_action = np.clip(effective_action, -1.0, 1.0)

        # Modülasyon bilgisi
        gain_mods = {
            "is_active": 1.0 if self.is_active else 0.0,
            "blend_weight": float(self.blend_weight),
            "climb_active": 1.0 if self.is_climbing else 0.0,
            "climb_blend": float(self.climb_blend_weight),
            "roll_deg": float(math.degrees(roll)),
            "pitch_deg": float(math.degrees(pitch)),
            "damping_boost": self.cfg.damping_boost if self.is_active else 1.0,
            "stiffness_soften": self.cfg.stiffness_soften if self.is_active else 1.0,
        }

        return final_action, gain_mods

        return final_action, gain_mods

