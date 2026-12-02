/**
 * Aktif Dusme Engelleme ve Zemin Arama Refleksi (TypeScript Port)
 * Boston Dynamics Spot ve CSIRO Weaver prensipleri.
 */

export interface FallPreventionConfigTS {
  rollTriggerRad: number;
  rollRateTrigger: number;
  pitchTriggerRad: number;
  pitchRateTrigger: number;
  recoveryExitRad: number;
  outriggerHipOffset: number;
  outriggerKneeOffset: number;
  squatOffset: number;
  dampingBoost: number;
  stiffnessSoften: number;
  probingSpeed: number;
  probingMaxExtension: number;
  // Örümceksi Basamak Tırmanış & Gövde Aşırma (Arachnid Mantle)
  enableClimbingMantle: boolean;
  climbPitchTriggerRad: number;
  climbFrontReachHip: number;
  climbFrontReachKnee: number;
  climbRearPushHip: number;
  climbRearPushKnee: number;
  // 6. Stilt (Yüksek Ayak) Enkaz Duruşu & Dikey Yoklama Modu (Science Robotics 2020/2021)
  enableStiltMode: boolean;
  stiltHipOffset: number;
  stiltKneeOffset: number;
  stiltYawNarrowing: number;
  verticalProbingSpeed: number;
  verticalProbingMaxExtension: number;
  yawLimits: [number, number];
  hipLimits: [number, number];
  kneeLimits: [number, number];
}

export const DEFAULT_FALL_CONFIG: FallPreventionConfigTS = {
  rollTriggerRad: 0.2618, // 15 deg
  rollRateTrigger: 1.20,  // rad/s
  pitchTriggerRad: 0.3142,// 18 deg
  pitchRateTrigger: 1.40, // rad/s
  recoveryExitRad: 0.1222,// 7 deg
  outriggerHipOffset: 0.35,
  outriggerKneeOffset: 0.30,
  squatOffset: 0.15,
  dampingBoost: 1.85,
  stiffnessSoften: 0.70,
  probingSpeed: 0.03,
  probingMaxExtension: 0.45,
  enableClimbingMantle: true,
  climbPitchTriggerRad: 0.12,
  climbFrontReachHip: -0.45,
  climbFrontReachKnee: 0.55,
  climbRearPushHip: 0.35,
  climbRearPushKnee: 0.25,
  enableStiltMode: true,
  stiltHipOffset: 0.32,
  stiltKneeOffset: 0.40,
  stiltYawNarrowing: 0.16,
  verticalProbingSpeed: 0.045,
  verticalProbingMaxExtension: 0.50,
  yawLimits: [-0.60, 0.60],
  hipLimits: [-0.80, 0.80],
  kneeLimits: [-0.50, 1.50],
};

export class HexapodFallPreventionReflexTS {
  private cfg: FallPreventionConfigTS;
  public isActive: boolean = false;
  public isClimbing: boolean = false;
  public isStiltActive: boolean = false;
  public blendWeight: number = 0.0;
  public climbBlendWeight: number = 0.0;
  public stiltBlendWeight: number = 0.0;
  /** Climb/Crouch gibi kendi duruşuyla eğitilmiş becerilerde çift Stilt'i önlemek için false yapılır. */
  public stiltAllowed: boolean = true;
  public probingOffsets: Float32Array = new Float32Array(6);

  constructor(cfg: Partial<FallPreventionConfigTS> = {}) {
    this.cfg = { ...DEFAULT_FALL_CONFIG, ...cfg };
  }

  update(
    baseQuat: [number, number, number, number],
    baseAngVel: [number, number, number],
    feetContact: boolean[],
    nominalAction: Float32Array,
    defaultPose: Float32Array,
    dt: number = 0.02
  ): {
    action: Float32Array;
    isReflexActive: boolean;
    isClimbing: boolean;
    isStiltActive: boolean;
    stiltWeight: number;
    rollDeg: number;
  } {
    const [w, x, y, z] = baseQuat;

    // Roll
    const sinr_cosp = 2.0 * (w * x + y * z);
    const cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    const roll = Math.atan2(sinr_cosp, cosr_cosp);

    // Pitch
    const sinp = 2.0 * (w * y - z * x);
    const pitch = Math.abs(sinp) >= 1.0 ? Math.sign(sinp) * (Math.PI / 2.0) : Math.asin(sinp);

    const omegaX = baseAngVel[0];
    const omegaY = baseAngVel[1];

    const rollDanger = Math.abs(roll) > this.cfg.rollTriggerRad || Math.abs(omegaX) > this.cfg.rollRateTrigger;
    const pitchDanger = Math.abs(pitch) > this.cfg.pitchTriggerRad || Math.abs(omegaY) > this.cfg.pitchRateTrigger;

    let targetBlend = this.blendWeight;
    if (rollDanger || pitchDanger) {
      this.isActive = true;
      targetBlend = 1.0;
    } else if (Math.abs(roll) < this.cfg.recoveryExitRad && Math.abs(pitch) < this.cfg.recoveryExitRad) {
      this.isActive = false;
      targetBlend = 0.0;
    }

    const blendAlpha = 1.0 - Math.exp(-dt * 15.0);
    this.blendWeight = (1.0 - blendAlpha) * this.blendWeight + blendAlpha * targetBlend;

    const reflexOffset = new Float32Array(18);

    const legIndices = [
      [0, 1, 2],
      [3, 4, 5],
      [6, 7, 8],
      [9, 10, 11],
      [12, 13, 14],
      [15, 16, 17],
    ];

    // 1. SAF PROPRIOCEPTIVE STILT MODU (Yalnızca gerçek IMU eğimiyle tetiklenir, yapay orakıllar yok!)
    if (!this.stiltAllowed) {
      this.isStiltActive = false;
      this.stiltBlendWeight = 0.0;
    }
    if (this.cfg.enableStiltMode && this.stiltAllowed) {
      const stiltTriggered = Math.abs(pitch) > 0.12 || Math.abs(roll) > 0.15;
      this.isStiltActive = stiltTriggered;

      const targetStilt = this.isStiltActive ? 1.0 : 0.0;
      const stiltAlpha = 1.0 - Math.exp(-dt * 8.0);
      this.stiltBlendWeight = (1.0 - stiltAlpha) * this.stiltBlendWeight + stiltAlpha * targetStilt;

      if (this.stiltBlendWeight > 0.01) {
        for (let legI = 0; legI < 6; legI++) {
          const [y_i, h_i, k_i] = legIndices[legI];

          // Kalçayı (+hip) aşağı indirerek uyluğu yere dik açıyla çevir
          reflexOffset[h_i] += this.cfg.stiltHipOffset * this.stiltBlendWeight;
          // Dizi (+knee) kırarak kaval kemiğini yere dik sütun haline getir
          reflexOffset[k_i] += this.cfg.stiltKneeOffset * this.stiltBlendWeight;

          // Bacak açıklığını daralt (Duruş yarıçapını 82 cm -> 55 cm'ye çek):
          // L1, R1 (ön bacaklar) ve L3, R3 (arka bacaklar) içeri doğru toplanır
          if (legI === 0) reflexOffset[y_i] -= this.cfg.stiltYawNarrowing * this.stiltBlendWeight; // L1 içe
          if (legI === 1) reflexOffset[y_i] += this.cfg.stiltYawNarrowing * this.stiltBlendWeight; // R1 içe
          if (legI === 4) reflexOffset[y_i] += this.cfg.stiltYawNarrowing * this.stiltBlendWeight; // L3 içe
          if (legI === 5) reflexOffset[y_i] -= this.cfg.stiltYawNarrowing * this.stiltBlendWeight; // R3 içe
        }
      }
    }

    // 2. Aktif Payanda Refleksi (Roll / Yan Devrilme Koruması)
    if (this.blendWeight > 0.01) {
      const fallingRight = (roll > 0.0) || (omegaX > 0.0 && roll > -0.05);

      if (fallingRight) {
        // Sağ bacaklar R1(3,4,5), R2(9,10,11), R3(15,16,17) payanda aç
        for (const [, h_i, k_i] of [[3, 4, 5], [9, 10, 11], [15, 16, 17]]) {
          reflexOffset[h_i] += this.cfg.outriggerHipOffset * this.blendWeight;
          reflexOffset[k_i] += this.cfg.outriggerKneeOffset * this.blendWeight;
        }
        // Sol taraf CoM squat
        for (const [, , k_i] of [[0, 1, 2], [6, 7, 8], [12, 13, 14]]) {
          reflexOffset[k_i] -= this.cfg.squatOffset * 0.5 * this.blendWeight;
        }
      } else {
        // Sol bacaklar payanda aç
        for (const [, h_i, k_i] of [[0, 1, 2], [6, 7, 8], [12, 13, 14]]) {
          reflexOffset[h_i] -= this.cfg.outriggerHipOffset * this.blendWeight;
          reflexOffset[k_i] += this.cfg.outriggerKneeOffset * this.blendWeight;
        }
        // Sağ taraf CoM squat
        for (const [, , k_i] of [[3, 4, 5], [9, 10, 11], [15, 16, 17]]) {
          reflexOffset[k_i] -= this.cfg.squatOffset * 0.5 * this.blendWeight;
        }
      }
    }

    // 3. CSIRO Weaver & Science Robotics Dikey Ayak Yoklama Refleksi (Vertical Probing)
    // Bacak havada yana savrulurken taşa çarpıp takılmak yerine, dikey inişle taşın üst yüzeyine kilitlenir!
    for (let legI = 0; legI < 6; legI++) {
      const hasContact = feetContact[legI] ?? true;
      const [y_i, , k_i] = legIndices[legI];

      if (!hasContact) {
        const probeStep = this.isStiltActive
          ? this.cfg.verticalProbingSpeed * 1.5
          : this.cfg.probingSpeed;
        this.probingOffsets[legI] = Math.min(
          this.cfg.verticalProbingMaxExtension,
          this.probingOffsets[legI] + probeStep
        );
        // Stilt modundayken yana aşırı savrulmayı sönümle, dikey basışı koru
        if (this.isStiltActive) {
          reflexOffset[y_i] *= 0.65;
        }
      } else {
        // Zemine veya taşa basıldığı anda desteğe kilitlen
        this.probingOffsets[legI] = Math.max(0.0, this.probingOffsets[legI] - this.cfg.probingSpeed * 3.0);
      }
      reflexOffset[k_i] += this.probingOffsets[legI];
    }

    // 4. Örümceksi Basamak Tırmanış & Gövde Aşırma Refleksi (Arachnid Mantle)
    // Yalnızca gerçek IMU burun kalkışı (pitch > climbPitchTriggerRad) ile tetiklenir
    if (this.cfg.enableClimbingMantle) {
      const climbTriggered = pitch > this.cfg.climbPitchTriggerRad;
      if (climbTriggered && !rollDanger) {
        this.isClimbing = true;
      } else {
        this.isClimbing = false;
      }

      const targetClimb = this.isClimbing ? 1.0 : 0.0;
      const climbAlpha = 1.0 - Math.exp(-dt * 12.0);
      this.climbBlendWeight = (1.0 - climbAlpha) * this.climbBlendWeight + climbAlpha * targetClimb;

      if (this.climbBlendWeight > 0.01) {
        // Ön bacaklar (L1, R1): Basamağın üstüne uzan ve pençe at (+knee, -hip)
        for (const [, h_i, k_i] of [[0, 1, 2], [3, 4, 5]]) {
          reflexOffset[h_i] += this.cfg.climbFrontReachHip * this.climbBlendWeight;
          reflexOffset[k_i] += this.cfg.climbFrontReachKnee * this.climbBlendWeight;
        }
        // Arka bacaklar (L3, R3): Gövdeyi arkadan yukarı ve ileri fırlat (+hip, +knee)
        for (const [, h_i, k_i] of [[12, 13, 14], [15, 16, 17]]) {
          reflexOffset[h_i] += this.cfg.climbRearPushHip * this.climbBlendWeight;
          reflexOffset[k_i] += this.cfg.climbRearPushKnee * this.climbBlendWeight;
        }
      }
    }

    const outAction = new Float32Array(18);
    for (let i = 0; i < 18; i++) {
      outAction[i] = Math.max(-1.0, Math.min(1.0, nominalAction[i] + reflexOffset[i]));
    }

    // Joint limit koruması
    for (let legI = 0; legI < 6; legI++) {
      const [y_i, h_i, k_i] = legIndices[legI];

      // yaw
      const tYaw = defaultPose[y_i] + outAction[y_i] * 0.50;
      const cYaw = Math.max(this.cfg.yawLimits[0], Math.min(this.cfg.yawLimits[1], tYaw));
      outAction[y_i] = (cYaw - defaultPose[y_i]) / 0.50;

      // hip
      const tHip = defaultPose[h_i] + outAction[h_i] * 0.50;
      const cHip = Math.max(this.cfg.hipLimits[0], Math.min(this.cfg.hipLimits[1], tHip));
      outAction[h_i] = (cHip - defaultPose[h_i]) / 0.50;

      // knee
      const tKnee = defaultPose[k_i] + outAction[k_i] * 0.50;
      const cKnee = Math.max(this.cfg.kneeLimits[0], Math.min(this.cfg.kneeLimits[1], tKnee));
      outAction[k_i] = (cKnee - defaultPose[k_i]) / 0.50;
    }

    return {
      action: outAction,
      isReflexActive: this.isActive,
      isClimbing: this.isClimbing,
      isStiltActive: this.isStiltActive,
      stiltWeight: this.stiltBlendWeight,
      rollDeg: (roll * 180.0) / Math.PI,
    };
  }
}
