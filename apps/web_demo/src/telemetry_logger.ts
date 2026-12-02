/**
 * SPIDER LAB - BAĞIMSIZ DERİN TELEMETRİ VE TANI SİSTEMİ
 * 
 * Robotun 3D çevreye takılma, boşa kürek çekme, kayma, gövde askıda kalma (high-centering)
 * ve 2 katmanlı sinir ağı (RGB/Termal Üst Beyin + 132D ToF Locomotion) kararlarını
 * bağımsız bir modül olarak loglar ve sunucuya aktarır.
 */

import type { RobotPhysicsState } from './physics';

export interface VisualNavDetail {
  thermal_detected: boolean;
  thermal_bearing_deg: number;
  thermal_dist_m: number;
  visual_avoid_steer: number;
  tof_left_m: number;
  tof_right_m: number;
  tof_ceil_m: number;
}

export interface TelemetrySnapshot {
  timestamp: number;
  sim_time: number;
  // 1. Robot 3D Kinematik Durumu
  robot: {
    pos: [number, number, number]; // [x, y, z] (metre)
    yaw_deg: number;
    pitch_deg: number;
    roll_deg: number;
    lin_vel: [number, number, number]; // [vx, vy, vz] (m/s)
    speed_ms: number;
    forward_speed_ms: number;
  };
  // 2. Takılma, Boşa Kürek ve Tutunma (Traction & Slip) Teşhisi
  traction: {
    commanded_vx: number;
    actual_vx: number;
    is_stuck: boolean; // Komut verildiği halde ilerleyememe
    is_slipping: boolean; // "Boşa kürek": Bacaklar basıyor ama gövde yerinde sayıyor
    is_high_centered: boolean; // Gövde molozlara veya zemine oturdu mu
    is_airborne: boolean; // Havada boşta sallanma
    feet_contact: boolean[]; // 6 Ayak zemin temas dizisi [FL, ML, RL, FR, MR, RR]
    contact_count: number;
    torso_clearance_cm: number;
  };
  // 3. Hedef Durumu
  target: {
    target_pos: [number, number] | null;
    dist_m: number;
    relative_angle_deg: number;
    reached: boolean;
  };
  // 4. Sinir Ağı (Hierarchical Brain) Kararları
  brain: {
    active_skill: string;
    vision_active: boolean;
    cmd_vx: number;
    cmd_vy: number;
    cmd_yaw: number;
    closest_obstacle_m: number;
    closest_obstacle_name: string;
    tunnel_entry_detected: boolean;
  };
  // 5. RGB + MLX90640 Termal & ToF Görsel Navigasyon Detayı
  visual_nav: VisualNavDetail;
}

export interface TelemetryConfig {
  dispatchIntervalMs?: number; // Varsayılan 300 ms (~3.3 Hz)
  sinkEndpoint?: string; // Varsayılan '/api/telemetry'
}

export class TelemetryLogger {
  private lastDispatchTime: number = 0;
  private readonly intervalMs: number;
  private readonly endpoint: string;
  private recentHistory: TelemetrySnapshot[] = [];
  private readonly maxHistory: number = 30;
  private inFlight: boolean = false;

  constructor(config: TelemetryConfig = {}) {
    this.intervalMs = config.dispatchIntervalMs ?? 1000;
    this.endpoint = config.sinkEndpoint ?? '/api/telemetry';
  }

  /**
   * Robotun tam fiziksel ve zihinsel durumunu kaydeder ve sunucuya iletir.
   */
  public record(
    st: RobotPhysicsState,
    ryaw: number,
    simTime: number,
    cmdVelX: number,
    cmdVelY: number,
    cmdYaw: number,
    visualNav: VisualNavDetail,
    targetSimPos: { x: number; y: number } | null,
    currentSkill: string,
    isVisionValid: boolean
  ): void {
    const now = performance.now();
    if (now - this.lastDispatchTime < this.intervalMs) return;
    this.lastDispatchTime = now;

    // 1. Roll / Pitch Açıları
    const q = st.baseQuat;
    const roll = Math.atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]));
    const pitch = Math.asin(Math.max(-1, Math.min(1, 2 * (q[0] * q[2] - q[3] * q[1]))));

    // 2. Hız ve İlerleme
    const speed = Math.hypot(st.baseLinVel[0], st.baseLinVel[1]);
    const forwardSpeed = st.baseLinVel[0] * Math.cos(ryaw) + st.baseLinVel[1] * Math.sin(ryaw);

    // 3. Takılma / Boşa Kürek / Askıda Kalma Analizi
    const contactCount = st.feetContact.filter(Boolean).length;
    const isStuck = cmdVelX > 0.15 && forwardSpeed < 0.04;
    // Boşa kürek: En az 3 ayak yere basıyor, motorlara ileri komutu gidiyor ama gövde ilerlemiyor
    const isSlipping = isStuck && contactCount >= 3;
    // Gövde askıda kalma (High-centered): Gövde yüksekliği nominal 14-16cm'nin altına inmişse
    const isHighCentered = st.basePos[2] < 0.11;
    const isAirborne = contactCount === 0 && st.basePos[2] > 0.18;

    // 4. Hedef Durumu
    let targetDist = 0;
    let relAngleDeg = 0;
    if (targetSimPos) {
      const dx = targetSimPos.x - st.basePos[0];
      const dy = targetSimPos.y - st.basePos[1];
      targetDist = Math.hypot(dx, dy);
      const targetHeading = Math.atan2(dy, dx);
      let dth = targetHeading - ryaw;
      while (dth > Math.PI) dth -= 2 * Math.PI;
      while (dth < -Math.PI) dth += 2 * Math.PI;
      relAngleDeg = (dth * 180) / Math.PI;
    }

    // 5. ToF & Termal Kamera Üst-Beyin Analizi
    const closestDist = Math.min(visualNav.tof_left_m, visualNav.tof_right_m, visualNav.tof_ceil_m);
    const closestName = visualNav.thermal_detected ? 'thermal_survivor' : (closestDist < 0.25 ? 'tunnel_wall' : 'open');
    const tunnelDetected = visualNav.tof_left_m < 0.20 && visualNav.tof_right_m < 0.20;

    const snapshot: TelemetrySnapshot = {
      timestamp: Date.now(),
      sim_time: Number(simTime.toFixed(2)),
      robot: {
        pos: [
          Number(st.basePos[0].toFixed(3)),
          Number(st.basePos[1].toFixed(3)),
          Number(st.basePos[2].toFixed(3)),
        ],
        yaw_deg: Number(((ryaw * 180) / Math.PI).toFixed(1)),
        pitch_deg: Number(((pitch * 180) / Math.PI).toFixed(1)),
        roll_deg: Number(((roll * 180) / Math.PI).toFixed(1)),
        lin_vel: [
          Number(st.baseLinVel[0].toFixed(3)),
          Number(st.baseLinVel[1].toFixed(3)),
          Number(st.baseLinVel[2].toFixed(3)),
        ],
        speed_ms: Number(speed.toFixed(3)),
        forward_speed_ms: Number(forwardSpeed.toFixed(3)),
      },
      traction: {
        commanded_vx: Number(cmdVelX.toFixed(2)),
        actual_vx: Number(forwardSpeed.toFixed(3)),
        is_stuck: isStuck,
        is_slipping: isSlipping,
        is_high_centered: isHighCentered,
        is_airborne: isAirborne,
        feet_contact: Array.from(st.feetContact),
        contact_count: contactCount,
        torso_clearance_cm: Number(((st.basePos[2] - 0.0) * 100).toFixed(1)),
      },
      target: {
        target_pos: targetSimPos ? [Number(targetSimPos.x.toFixed(2)), Number(targetSimPos.y.toFixed(2))] : null,
        dist_m: Number(targetDist.toFixed(2)),
        relative_angle_deg: Number(relAngleDeg.toFixed(1)),
        reached: targetDist <= 0.35,
      },
      brain: {
        active_skill: currentSkill,
        vision_active: isVisionValid,
        cmd_vx: Number(cmdVelX.toFixed(2)),
        cmd_vy: Number(cmdVelY.toFixed(2)),
        cmd_yaw: Number(cmdYaw.toFixed(2)),
        closest_obstacle_m: Number(closestDist.toFixed(2)),
        closest_obstacle_name: closestName,
        tunnel_entry_detected: tunnelDetected,
      },
      visual_nav: visualNav,
    };

    // Bellekte son geçmişi tut
    this.recentHistory.push(snapshot);
    if (this.recentHistory.length > this.maxHistory) {
      this.recentHistory.shift();
    }

    // Asenkron olarak sunucuya aktar (inFlight korumasıyla bağlantı birikmesini önler)
    if (!this.inFlight) {
      this.inFlight = true;
      fetch(this.endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(snapshot),
      })
        .catch(() => {})
        .finally(() => {
          this.inFlight = false;
        });
    }
  }

  public getHistory(): TelemetrySnapshot[] {
    return this.recentHistory;
  }
}

