"""BAM Actuator & Backlash Dynamics Engine.

WiredWhite BAM (Brushless/Biomechanics Actuator Model) ve Microduck Backlash
histerezis dinamiğinin 18-DOF Hexapod için optimize edilmiş vektörize Python uygulaması.

Doğrulama: WiredWhite Calcs (Yusuf Temel, 29 Ekim 2026)
- 12V LiPo nominal gerilim & %1.39 voltaj çökmesi
- kt = 1.65 Nm/A, ke = 0.72 V*s/rad, Rwind = 1.05 Ohm
- Stribeck + Coulomb dişli sürtünme kayıpları
- Histerezis dişli boşluğu (backlash: ±0.8° dead-band)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class BAMActuatorConfig:
    """Hexapod için doğrulanmış elektromekanik BAM aktüatör parametreleri."""
    nominal_voltage: float = 12.0                # V (3S LiPo)
    voltage_sag_gain: float = 0.012              # V / (N*m) kablo ve batarya iç direnç katsayısı
    kt: float = 1.65                             # N*m / A çıkış mili tork sabiti
    ke: float = 0.72                             # V*s / rad ters-EMF sabiti
    r_wind: float = 1.05                         # Ohm sargı direnci
    pwm_duty: float = 0.85                       # PWM güç çevrimi komutu
    
    # Dişli kutusu sürtünme parametreleri (WiredWhite Stribeck modeli)
    friction_coulomb: float = 0.035              # N*m Coulomb kuru sürtünme tabanı
    friction_stribeck: float = 0.025             # N*m Stribeck tepe sürtünmesi
    stribeck_vel: float = 0.15                   # rad/s Stribeck geçiş hızı
    gear_loss_factor: float = 0.04               # %4 dişli kavrama mekanik kaybı
    
    # Dişli boşluğu (Backlash) parametreleri
    backlash_half_rad: float = 0.014             # rad (±0.8° mekanik dişli boşluğu)
    
    # Tork sınırları
    effort_max: float = 20.0                     # N*m azami donanımsal tork doyum sınırı
    voltage_floor_ratio: float = 0.75            # Bataryanın inebileceği taban voltaj katsayısı (9.0V)

    @classmethod
    def for_sts3215_mini(cls) -> "BAMActuatorConfig":
        """1.35 kg Cat-Morph Mini-Spider Feetech STS3215 12V Dual-UART aktüatör profili."""
        return cls(
            nominal_voltage=12.0,
            voltage_sag_gain=0.012,
            kt=1.35,
            ke=0.68,
            r_wind=1.10,
            pwm_duty=0.88,
            friction_coulomb=0.030,
            friction_stribeck=0.020,
            stribeck_vel=0.15,
            gear_loss_factor=0.04,
            backlash_half_rad=0.014,
            effort_max=14.0,
        )


class HexapodBAMActuatorGroup:
    """18 eklemin tamamı için eşzamanlı BAM tork ve histerezis dişli boşluğu motoru.
    
    Tüm hesaplamaları NumPy üzerinde tek döngüde yaparak RL eğitimini ve 50Hz/200Hz
    simülasyon döngüsünü milisaniyenin altında tutar.
    """

    def __init__(self, num_dof: int = 18, cfg: Optional[BAMActuatorConfig] = None):
        self.num_dof = num_dof
        self.cfg = cfg or BAMActuatorConfig()
        
        # Dişli boşluğu ve kontak histerezis iç durumları
        self.contact_face = np.ones(num_dof, dtype=np.float32)       # +1: pozitif diş yüzü, -1: negatif diş yüzü
        self.gap_traveled = np.full(num_dof, 2.0 * self.cfg.backlash_half_rad, dtype=np.float32) # Kat edilen boşluk
        self.prev_qmotor = np.zeros(num_dof, dtype=np.float32)
        self.initialized = False
        
        # Teşhis ve telemetri metrikleri
        self.last_effective_voltage = self.cfg.nominal_voltage
        self.last_voltage_sag_pct = 0.0
        self.last_friction_losses = np.zeros(num_dof, dtype=np.float32)
        self.last_joint_currents_amp = np.zeros(num_dof, dtype=np.float32)
        self.snag_flags = np.zeros(max(1, num_dof // 3), dtype=bool)

    def reset(self, initial_qpos: Optional[np.ndarray] = None) -> None:
        """Robot sıfırlandığında aktüatör durumlarını sıfırlar."""
        self.contact_face.fill(1.0)
        self.gap_traveled.fill(2.0 * self.cfg.backlash_half_rad)
        if initial_qpos is not None:
            self.prev_qmotor = np.array(initial_qpos[:self.num_dof], dtype=np.float32)
        else:
            self.prev_qmotor.fill(0.0)
        self.initialized = True
        self.last_effective_voltage = self.cfg.nominal_voltage
        self.last_voltage_sag_pct = 0.0
        self.last_friction_losses.fill(0.0)
        self.last_joint_currents_amp.fill(0.0)
        self.snag_flags.fill(False)

    def compute_control_torques(
        self,
        pd_targets: np.ndarray,
        qpos_motor: np.ndarray,
        qvel_motor: np.ndarray,
        kps: np.ndarray,
        kds: np.ndarray,
        dt: float = 0.005,
        feet_contact: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Hedef eklem açılarından BAM elektromekanik torkunu ve dişli boşluğunu hesaplar.
        
        Args:
            pd_targets: İstenen hedef açılar (18,)
            qpos_motor: MuJoCo motor qpos açıları (18,)
            qvel_motor: MuJoCo motor qvel hızları (18,)
            kps: Eklem yay sertlik katsayıları (18,)
            kds: Eklem sönümleme katsayıları (18,)
            dt: Fiziksel alt adım süresi (s) (Varsayılan 0.005s / 200 Hz)
            
        Returns:
            MuJoCo data.ctrl dizisine yazılacak net torklar (18,)
        """
        if not self.initialized:
            self.reset(qpos_motor)

        # 1. Enkoderin Gördüğü Çıkış Mili Açısı (Reading Through Backlash):
        # Enkoder çıkış milindedir; boşluk penceresi temas yüzüne göre ötelenir
        qpos_effective = qpos_motor + (self.contact_face * self.cfg.backlash_half_rad)
        
        # 2. İstenen Ham PD Torku:
        pos_err = pd_targets - qpos_effective
        raw_pd_torques = kps * pos_err - kds * qvel_motor
        
        # 3. Yüklü Batarya Veri Yolu Gerilimi (Voltage Sag):
        # Akım çekişi teorik PD hatasından değil, motorun fiziksel tork kapasitesiyle sınırlıdır
        physical_load_mag = np.minimum(np.abs(raw_pd_torques), self.cfg.effort_max)
        # Sadece yük altındaki basan bacakların (stance) çektiği toplam tork yükü
        total_torque_load = float(np.sum(physical_load_mag))
        v_eff = max(
            self.cfg.nominal_voltage * self.cfg.voltage_floor_ratio,
            self.cfg.nominal_voltage - self.cfg.voltage_sag_gain * total_torque_load,
        )
        self.last_effective_voltage = v_eff
        self.last_voltage_sag_pct = (
            (self.cfg.nominal_voltage - v_eff) / self.cfg.nominal_voltage
        ) * 100.0
        
        # 4. BAM Elektromekanik Hıza Bağlı Tork Sınırı:
        # v_motor = duty_pwm * v_eff
        # Ters-EMF sabiti (ke) hız arttıkça motora binen net voltajı düşürür: V_net = V_motor - ke * |qvel|
        v_motor = self.cfg.pwm_duty * v_eff
        speed_abs = np.abs(qvel_motor)
        v_net_available = np.maximum(0.0, v_motor - self.cfg.ke * speed_abs)
        tau_bam_available = (self.cfg.kt / self.cfg.r_wind) * v_net_available
        
        # 5. Dişli Kutusu Kayıpları (Stribeck + Coulomb + %4 Kavrama Kaybı):
        exponent = -((self.cfg.stribeck_vel / (speed_abs + 1e-4)) ** 2)
        tau_stribeck = self.cfg.friction_coulomb + self.cfg.friction_stribeck * np.exp(exponent)
        
        desired_mag = np.minimum(np.abs(raw_pd_torques), tau_bam_available)
        friction_losses = tau_stribeck + self.cfg.gear_loss_factor * desired_mag
        self.last_friction_losses[:] = friction_losses
        
        # 6. Çıkış Miline İletilen Net Fiziksel Tork:
        deliverable_mag = np.maximum(0.0, desired_mag - friction_losses)
        
        # 7. Dişli Kavrama Histerezis Modeli (Tooth Face Engagement Hysteresis):
        cmd_dir = np.sign(raw_pd_torques)
        cmd_dir[cmd_dir == 0] = self.contact_face[cmd_dir == 0]
        
        reversing = (cmd_dir != self.contact_face) & (np.abs(raw_pd_torques) > 0.05)
        
        # Boşluktayken yüksüz motor hızı: w_no_load ~ V_motor / ke
        no_load_speed = np.maximum(4.0, v_motor / self.cfg.ke)
        gap_increment = no_load_speed * dt
        full_gap = 2.0 * self.cfg.backlash_half_rad
        
        # Yön değiştiğinde kat edilen boşluk sıfırdan başlar ve boşluğu kapatır
        self.gap_traveled = np.where(
            reversing & (self.gap_traveled >= full_gap),
            0.0,
            self.gap_traveled + gap_increment
        )
        
        closed = self.gap_traveled >= full_gap
        self.contact_face = np.where(closed, cmd_dir, self.contact_face)
        self.gap_traveled = np.where(closed, full_gap, self.gap_traveled)
        
        # Boşluk kapanana kadar tork sıfırlanır, kapanınca %100 iletilir
        engagement = np.where(closed, 1.0, 0.0)
        
        net_torques = cmd_dir * deliverable_mag * engagement
        
        # Nihai donanımsal tork doygunluğu clamp'i
        np.clip(net_torques, -self.cfg.effort_max, self.cfg.effort_max, out=net_torques)

        # 8. 500 Hz Akım Telemetrisi & Swing-Fazı Snag (Takılma/Stall) Algılayıcısı
        self.last_joint_currents_amp[:] = net_torques / max(1e-3, self.cfg.kt)
        num_legs = len(self.snag_flags)
        for leg_idx in range(num_legs):
            in_swing = True if feet_contact is None else (not bool(feet_contact[leg_idx]))
            base_j = leg_idx * 3
            leg_torques = np.abs(net_torques[base_j : base_j + 3])
            leg_vels = np.abs(qvel_motor[base_j : base_j + 3])
            stalled = bool(np.any((leg_torques > 3.2) & (leg_vels < 0.35)))
            self.snag_flags[leg_idx] = in_swing and stalled

        return net_torques.astype(np.float32)
