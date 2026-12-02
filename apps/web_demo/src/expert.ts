/**
 * Scripted Kinematic & Biomechanical Expert for Hexapod (6-Leg) & Octopod (8-Leg)
 * Supports all 4 Microduck-standard skill slots: 'walk', 'prowl', 'threat', 'righting'
 */

export interface TacticalPerceptionInput {
  clearLeft: number;             // Sol VL53L8CX mesafesi (m)
  clearRight: number;            // Sağ VL53L8CX mesafesi (m)
  clearCeil: number;             // Tavan VL53L8CX mesafesi (m)
  frontStepMaxZ: number;         // Ön 8x8 ToF maksimum basamak yüksekliği (m)
  isInverted: boolean;           // IMU gz > -0.25 (Sırtüstü durum)
  legSnagTimers?: Float32Array;  // 6 bacak için kalan Unjamming süresi (s)
  feetContact?: boolean[];       // 500 Hz Foot-Tap temas geri bildirimi
}

export class ScriptedKinematicExpert {
  private mountAngles8: number[] = [
    (45.0 * Math.PI) / 180,   // L1 (+45°)
    (-45.0 * Math.PI) / 180,  // R1 (-45°)
    (75.0 * Math.PI) / 180,   // L2 (+75°)
    (-75.0 * Math.PI) / 180,  // R2 (-75°)
    (105.0 * Math.PI) / 180,  // L3 (+105°)
    (-105.0 * Math.PI) / 180, // R3 (-105°)
    (135.0 * Math.PI) / 180,  // L4 (+135°)
    (-135.0 * Math.PI) / 180, // R4 (-135°)
  ];

  private walkOffsets8: number[] = [0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0];

  // MuJoCo Jacobian doğrulamalı bacak dikey kaldırma (+Z) işaretleri: [L1, R1, L2, R2, L3, R3]
  private readonly upSign6: number[] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0];

  /**
   * 8x8 VL53L8CX yan/tavan mesafelerinden sol ve sağ kanat için bağımsız [0, 1] kedi esneme katsayıları hesaplar.
   */
  public static computeSqueezeAlphas(perception?: TacticalPerceptionInput): { alphaL: number; alphaR: number } {
    if (!perception) return { alphaL: 0.0, alphaR: 0.0 };
    const clamp01 = (v: number) => Math.max(0.0, Math.min(1.0, v));
    const ceilMorph = clamp01((0.17 - perception.clearCeil) / 0.06);
    const leftSideMorph = clamp01((0.24 - perception.clearLeft) / 0.10);
    const rightSideMorph = clamp01((0.24 - perception.clearRight) / 0.10);
    return {
      alphaL: Math.max(ceilMorph, leftSideMorph),
      alphaR: Math.max(ceilMorph, rightSideMorph),
    };
  }

  computeSkillAction(
    skill: string,
    vx: number,
    vy: number,
    yawCmd: number,
    simTime: number,
    skillTime: number,
    numLegs: number = 6,
    perception?: TacticalPerceptionInput
  ): Float32Array {
    if (skill === 'prowl') {
      return this.computeProwlAction(vx, vy, yawCmd, simTime, numLegs);
    } else if (skill === 'climb') {
      return this.computeMantleClimbAction(vx, yawCmd, simTime, numLegs, perception);
    } else if (skill === 'threat') {
      return this.computeThreatAction(skillTime, numLegs);
    } else if (skill === 'righting') {
      return this.computeInvertedOrRightingAction(vx, vy, yawCmd, simTime, skillTime, numLegs, perception);
    }
    return this.computeUnifiedTacticalWalkAction(vx, vy, yawCmd, simTime, numLegs, perception);
  }

  /**
   * 1. Birleşik Ana Taktik Yürüyüş Politikası:
   *    Agile-Omni Walk (değişken frekans 1.6 -> 2.6 Hz) +
   *    Asymmetric Cat-Squeeze (sol/sağ ToF ile mod değiştirmeden bağımsız bacak katlama) +
   *    500 Hz Foot-Tap (erken temas / boşluk yoklama) +
   *    Snag-Release (swing stall akımında 1-2 cm geri-aşağı burkma ve yüksekten aşma)
   */
  computeUnifiedTacticalWalkAction(
    vx: number,
    vy: number,
    yawCmd: number,
    simTime: number,
    numLegs: number = 6,
    perception?: TacticalPerceptionInput
  ): Float32Array {
    const action = new Float32Array(numLegs * 3);

    const mountAngles = numLegs === 6 ? [
      (28.0 * Math.PI) / 180,   // L1 (+28° Gotik ön-ileri yönelim)
      (-28.0 * Math.PI) / 180,  // R1 (-28° Gotik ön-ileri yönelim)
      (78.0 * Math.PI) / 180,   // L2 (+78° Gövdeye yakın gotik kemer)
      (-78.0 * Math.PI) / 180,  // R2 (-78° Gövdeye yakın gotik kemer)
      (150.0 * Math.PI) / 180,  // L3 (+150° Arkaya itici kuyruk bacak)
      (-150.0 * Math.PI) / 180, // R3 (-150° Arkaya itici kuyruk bacak)
    ] : this.mountAngles8;

    const walkOffsets = numLegs === 6 ? [0.0, 0.5, 0.5, 0.0, 0.0, 0.5] : this.walkOffsets8;
    const excavOffsets = [0.0, 0.08, 0.50, 0.58, 0.0, 0.08];
    const speedMag = Math.hypot(vx, vy);
    // Çevik değişken adım frekansı: 1.85 Hz -> 2.90 Hz
    const freq = numLegs === 6 ? (1.85 + Math.min(1.0, speedMag / 0.65) * 1.05) : 1.5;

    const speedScale = numLegs === 6 ? (vx >= 0 ? 0.55 : 0.42) : 0.45;
    const speedFactor = Math.max(-1.0, Math.min(1.0, vx / speedScale));
    const strafeFactor = Math.max(-1.0, Math.min(1.0, vy / 0.30));
    const yawFactor = Math.max(-1.0, Math.min(1.0, yawCmd / 0.60));

    const linAct = Math.hypot(speedFactor, strafeFactor);
    const activity = Math.max(linAct, Math.abs(yawFactor));

    if (activity < 0.03) {
      return action;
    }

    const { alphaL, alphaR } = ScriptedKinematicExpert.computeSqueezeAlphas(perception);
    const stepH = perception?.frontStepMaxZ ?? 0.0;
    const excavGain =
      numLegs === 6 && alphaL < 0.25 && alphaR < 0.25
        ? Math.max(0.0, Math.min(1.0, (stepH - 0.014) / 0.032))
        : 0.0;
    const phaseBlend = 0.55 * excavGain;
    const maxActionRad = 0.50 + 0.50 * excavGain;
    const baseLiftOpen = 0.44 * Math.min(1.0, Math.max(0.45, activity * 1.4));

    for (let k = 0; k < numLegs; k++) {
      const isLeft = (k % 2 === 0);
      const sign = isLeft ? 1.0 : -1.0;
      const upSign = numLegs === 6 ? this.upSign6[k] : -1.0;
      const squeezeAlpha = isLeft ? alphaL : alphaR;

      const phiMount = mountAngles[k];
      const tangentFwd = isLeft ? -1.0 : 1.0;
      const tangentSide = Math.cos(phiMount);
      const radialSide = numLegs === 6 ? Math.sin(phiMount) : 0.0;

      const legOffset =
        numLegs === 6
          ? (1.0 - phaseBlend) * walkOffsets[k] + phaseBlend * excavOffsets[k]
          : walkOffsets[k];
      const phi = (freq * simTime + legOffset) % 1.0;

      const sideGain = numLegs === 6 ? 1.35 : 1.45;
      const rotGain = numLegs === 6 ? 0.45 : 0.42;
      const linComponent = tangentFwd * speedFactor + sideGain * tangentSide * strafeFactor;
      const rotComponent = rotGain * yawFactor;
      const combinedStride = Math.max(-1.0, Math.min(1.0, linComponent + rotComponent));
      const radialStride = Math.max(-1.0, Math.min(1.0, radialSide * strafeFactor));

      // Asimetrik Kedi Sıvılaşması: Duvar/tavan yaklaştıkça adım genişliği ve yüksekliği o kanatta kesintisiz daralır
      const yawAmpOpen = numLegs === 6 ? 0.44 : 0.35;
      const yawAmp = yawAmpOpen * (1.0 - 0.35 * squeezeAlpha);
      const liftAmp = ((k === 0 || k === 1) ? baseLiftOpen * 1.2 : baseLiftOpen) * (1.0 - 0.45 * squeezeAlpha);

      let deltaYaw = 0;
      let deltaHip = 0;
      let deltaKnee = 0;

      // Sıkışan Bacağı Kurtarma (Snag-Release / Unjamming) önceliği
      const snagT = perception?.legSnagTimers ? (perception.legSnagTimers[k] ?? 0) : 0;
      if (snagT > 0.001) {
        const strideSign = combinedStride >= 0 ? 1.0 : -1.0;
        if (snagT > 0.12) {
          // Faz A: Bacağı 1-2 cm geri-aşağı bırak ve kalçayı (coxa) hafif burk
          deltaYaw = -0.24 * strideSign + 0.16 * sign;
          deltaHip = -upSign * 0.18;
          deltaKnee = -upSign * 0.30;
        } else {
          // Faz B: Kurtarılan bacağı ekstra yükseğe kaldırıp yarığın üstünden aşır
          deltaYaw = 0.22 * strideSign;
          deltaHip = upSign * 0.62;
          deltaKnee = upSign * 0.45;
        }
      } else if (phi < 0.5) {
        // SWING + 500 Hz Foot-Tap
        const s = phi / 0.5;
        const inContact = perception?.feetContact ? (perception.feetContact[k] ?? false) : false;
        const earlyTouch = s >= 0.75 && inContact;

        const lift = earlyTouch ? 0.0 : Math.sin(Math.PI * s);
        const stride = -1.0 + 2.0 * s;
        deltaYaw = stride * yawAmp * combinedStride;
        deltaHip = upSign * lift * liftAmp + stride * 0.11 * radialStride * (1.0 - squeezeAlpha);
        deltaKnee = upSign * lift * (0.36 * (1.0 - 0.3 * squeezeAlpha)) - stride * 0.25 * radialStride * (1.0 - squeezeAlpha);

        if (excavGain > 0.01) {
          if (k === 0 || k === 1) {
            // Ön bacaklar (L1/R1): Ekskavatör bomu gibi yükseğe ve ileri uzan
            deltaHip += upSign * 0.42 * lift * excavGain;
            deltaKnee += upSign * 0.38 * lift * excavGain;
            deltaYaw += tangentFwd * 0.16 * s * excavGain;
          } else if (k === 2 || k === 3) {
            // Orta bacaklar (L2/R2): Basamak üstüne çıkış salınımı güçlendirmesi
            deltaHip += upSign * 0.32 * lift * excavGain;
          } else if (k === 4 || k === 5) {
            // Arka bacaklar (L3/R3): Takip basamak çıkışı kaldırması
            deltaHip += upSign * 0.30 * lift * excavGain;
          }
        }

        // Boşluk yoklama: Swing sonunda halen temas yoksa ayağı nazikçe zemine indir
        if (s > 0.85 && !inContact) {
          deltaHip -= upSign * 0.06;
        }
      } else {
        // STANCE (Geriye Çevik İtiş)
        const s = (phi - 0.5) / 0.5;
        const push = Math.sin(Math.PI * s);
        const stride = 1.0 - 2.0 * s;
        const pushAmp = 0.15;
        deltaYaw = stride * yawAmp * combinedStride;
        deltaHip = -upSign * push * pushAmp * (1.0 - 0.3 * squeezeAlpha) + stride * 0.11 * radialStride * (1.0 - squeezeAlpha);
        deltaKnee = -upSign * push * pushAmp - stride * 0.25 * radialStride * (1.0 - squeezeAlpha);

        if (excavGain > 0.01) {
          if (k === 0 || k === 1) {
            // Ön bacaklar (L1/R1): Pençe gibi bükülüp aşağı/geri çekerek gövdeyi basamağa çek
            deltaHip -= upSign * 0.22 * push * excavGain;
            deltaKnee -= upSign * 0.30 * push * excavGain;
          } else if (k === 2 || k === 3) {
            // Orta bacaklar (L2/R2): Gövdeyi yukarı kaldıran ekskavatör desteği
            deltaHip -= upSign * 0.36 * push * excavGain;
            deltaKnee -= upSign * 0.22 * push * excavGain;
          } else if (k === 4 || k === 5) {
            // Arka bacaklar (L3/R3): Gövdeyi yukarı ve ileri it
            deltaHip -= upSign * 0.24 * push * excavGain;
          }
        }
      }

      // Gerçek örümcek dar yarık / duvar yaslama bacak katlanması
      let tuckYawRad = 0.0;
      let tuckHipRad = 0.0;
      let tuckKneeRad = 0.0;
      if (numLegs === 6 && squeezeAlpha > 0.02) {
        tuckYawRad = [-0.22, 0.22, 0.0, 0.0, 0.22, -0.22][k] * squeezeAlpha;
        tuckHipRad = [0.0, 0.0, 0.18, -0.18, 0.0, 0.0][k] * squeezeAlpha;
        tuckKneeRad = [0.16, 0.16, -0.30, 0.30, -0.16, -0.16][k] * squeezeAlpha;
      }

      // main.ts scriptedScale = 1.00 ile uyumlu: düz zeminde max ±0.50 rad, ekskavatörde ±1.00 rad
      action[k * 3 + 0] = Math.max(-maxActionRad, Math.min(maxActionRad, deltaYaw + tuckYawRad));
      action[k * 3 + 1] = Math.max(-maxActionRad, Math.min(maxActionRad, deltaHip + tuckHipRad));
      action[k * 3 + 2] = Math.max(-maxActionRad, Math.min(maxActionRad, deltaKnee + tuckKneeRad));
    }

    return action;
  }

  /**
   * 2. High-Step Mantle Climb (Uzman Modül A):
   *    Ön bacakları (L1, R1) yüksek basamağın üzerine kanca gibi atıp, orta ve arka bacaklarla gövdeyi
   *    yukarı-ileri iterek karın kızağını basamak köşesinden kaydırır.
   */
  computeMantleClimbAction(
    vx: number,
    yawCmd: number,
    simTime: number,
    numLegs: number = 6,
    perception?: TacticalPerceptionInput
  ): Float32Array {
    return this.computeUnifiedTacticalWalkAction(
      vx !== 0 ? vx : 0.42,
      0.0,
      yawCmd,
      simTime,
      numLegs,
      {
        clearLeft: perception?.clearLeft ?? 1.0,
        clearRight: perception?.clearRight ?? 1.0,
        clearCeil: perception?.clearCeil ?? 1.0,
        frontStepMaxZ: Math.max(0.065, perception?.frontStepMaxZ ?? 0.065),
        isInverted: perception?.isInverted ?? false,
        legSnagTimers: perception?.legSnagTimers,
        feetContact: perception?.feetContact,
      }
    );
  }

  /**
   * 3. Çift-Yüzlü Sırtüstü Yürüyüş & 0.4 sn Kamçı Öz-Doğrulma (Uzman Modül B):
   *    - Tavan alçaksa (clearCeil < 0.22 m): Takla atmaya çalışıp tavana çarpmadan SİMETRİK SIRTÜSTÜ YÜRÜR!
   *    - Tavan açıksa (clearCeil >= 0.22 m): 0.4 saniyelik hızlı kamçı taklası ile düz döner.
   */
  computeInvertedOrRightingAction(
    vx: number,
    vy: number,
    yawCmd: number,
    simTime: number,
    skillTime: number,
    numLegs: number = 6,
    perception?: TacticalPerceptionInput
  ): Float32Array {
    if (perception && perception.isInverted && perception.clearCeil < 0.22) {
      // Sırtüstü Yürüyüş (Inverted Walk): Üst zırhlı sırt kızağı zeminde kalırken eklemler ters yöne bükülür
      const action = this.computeUnifiedTacticalWalkAction(vx, -vy, -yawCmd, simTime, numLegs, perception);
      for (let k = 0; k < numLegs; k++) {
        action[k * 3 + 1] = -action[k * 3 + 1];
        action[k * 3 + 2] = -action[k * 3 + 2];
      }
      return action;
    }

    // Açık Alanda 0.4 sn Hızlı Kamçı Doğrulması (Whip Righting)
    const action = new Float32Array(numLegs * 3);
    const t = skillTime % 0.6;
    if (t < 0.15) {
      for (let k = 0; k < numLegs; k++) {
        action[k * 3 + 0] = 0.0;
        action[k * 3 + 1] = -0.45;
        action[k * 3 + 2] = -0.35;
      }
    } else if (t < 0.40) {
      for (let k = 0; k < numLegs; k += 2) {
        action[k * 3 + 1] = 0.5;
        action[k * 3 + 2] = -0.5;
      }
      for (let k = 1; k < numLegs; k += 2) {
        action[k * 3 + 1] = -0.4;
        action[k * 3 + 2] = 0.3;
      }
    } else {
      const blend = (t - 0.40) / 0.20;
      for (let k = 0; k < numLegs; k++) {
        action[k * 3 + 0] = 0.0;
        action[k * 3 + 1] = (1.0 - blend) * 0.1;
        action[k * 3 + 2] = (1.0 - blend) * -0.1;
      }
    }
    return action;
  }

  /** Eski çağrılar için geriye dönük uyumlu wrapper. */
  computeCrouchAction(
    vx: number,
    vy: number,
    yawCmd: number,
    simTime: number,
    numLegs: number = 6
  ): Float32Array {
    return this.computeUnifiedTacticalWalkAction(vx, vy, yawCmd, simTime, numLegs, {
      clearLeft: 0.10,
      clearRight: 0.10,
      clearCeil: 0.12,
      frontStepMaxZ: 0.0,
      isInverted: false,
    });
  }

  computeWalkAction(
    vx: number,
    vy: number,
    yawCmd: number,
    simTime: number,
    numLegs: number = 6
  ): Float32Array {
    return this.computeUnifiedTacticalWalkAction(vx, vy, yawCmd, simTime, numLegs);
  }

  /**
   * 2. Prowl (Pusu / Yere Sıfır Sürünme Modu)
   */
  computeProwlAction(
    vx: number,
    _vy: number,
    yawCmd: number,
    simTime: number,
    numLegs: number = 6
  ): Float32Array {
    const action = new Float32Array(numLegs * 3);
    const mountAngles = numLegs === 6 ? [
      (45.0 * Math.PI) / 180,
      (-45.0 * Math.PI) / 180,
      (90.0 * Math.PI) / 180,
      (-90.0 * Math.PI) / 180,
      (135.0 * Math.PI) / 180,
      (-135.0 * Math.PI) / 180,
    ] : this.mountAngles8;
    const walkOffsets = numLegs === 6 ? [0.0, 0.5, 0.5, 0.0, 0.0, 0.5] : this.walkOffsets8;

    const freq = 1.2;
    const speed = Math.max(-1.0, Math.min(1.0, (vx !== 0 ? vx : 0.22) / 0.30));
    const yawFactor = Math.max(-1.0, Math.min(1.0, yawCmd / 0.60));
    const prowlHipOffset = -0.16;
    const prowlKneeOffset = 0.26;

    for (let k = 0; k < numLegs; k++) {
      const phiMount = mountAngles[k];
      const tangentFwd = -Math.sin(phiMount);
      const phi = (freq * simTime + walkOffsets[k]) % 1.0;
      const strideCmd = Math.max(-1.0, Math.min(1.0, tangentFwd * speed + 0.35 * yawFactor));

      let deltaYaw = 0;
      let deltaHip = prowlHipOffset;
      let deltaKnee = prowlKneeOffset;

      if (phi < 0.5) {
        const s = phi / 0.5;
        const lift = Math.sin(Math.PI * s);
        deltaYaw = (-1.0 + 2.0 * s) * 0.20 * strideCmd;
        deltaHip = prowlHipOffset - lift * 0.14;
        deltaKnee = prowlKneeOffset - lift * 0.10;
      } else {
        const s = (phi - 0.5) / 0.5;
        const push = Math.sin(Math.PI * s);
        deltaYaw = (1.0 - 2.0 * s) * 0.20 * strideCmd;
        deltaHip = prowlHipOffset + push * 0.04;
        deltaKnee = prowlKneeOffset + push * 0.04;
      }

      action[k * 3 + 0] = Math.max(-0.5, Math.min(0.5, deltaYaw));
      action[k * 3 + 1] = Math.max(-0.5, Math.min(0.5, deltaHip));
      action[k * 3 + 2] = Math.max(-0.5, Math.min(0.5, deltaKnee));
    }
    return action;
  }

  /**
   * 3. Threat (Tarantula Savunma Duruşu: Ön 2 bacak havada sallanır)
   */
  computeThreatAction(skillTime: number, numLegs: number = 6): Float32Array {
    const action = new Float32Array(numLegs * 3);
    const wave = Math.sin(6.0 * skillTime) * 0.18;

    // L1 (Ön Sol): default [0.0, -0.2, 0.2] -> target [0.32, -0.75 + wave, 0.35 - wave]
    action[0] = Math.max(-0.5, Math.min(0.5, 0.32 - 0.0));
    action[1] = Math.max(-0.5, Math.min(0.5, -0.75 + wave - (-0.2)));
    action[2] = Math.max(-0.5, Math.min(0.5, 0.35 - wave - 0.2));

    // R1 (Ön Sağ)
    action[3] = Math.max(-0.5, Math.min(0.5, -0.32 - 0.0));
    action[4] = Math.max(-0.5, Math.min(0.5, -0.75 - wave - (-0.2)));
    action[5] = Math.max(-0.5, Math.min(0.5, 0.35 + wave - 0.2));

    for (let k = 2; k < numLegs; k++) {
      action[k * 3 + 0] = 0.0;
      action[k * 3 + 1] = Math.max(-0.5, Math.min(0.5, 0.22));
      action[k * 3 + 2] = Math.max(-0.5, Math.min(0.5, -0.18));
    }
    return action;
  }

  /**
   * 4. Self-Righting (Sırtüstü Düşüşten Doğrulma Refleksi)
   */
  computeRightingAction(skillTime: number, numLegs: number = 6): Float32Array {
    const action = new Float32Array(numLegs * 3);
    const t = skillTime % 1.5;

    if (t < 0.4) {
      for (let k = 0; k < numLegs; k++) {
        action[k * 3 + 0] = 0.0;
        action[k * 3 + 1] = Math.max(-0.5, Math.min(0.5, -0.50 - (-0.2)));
        action[k * 3 + 2] = Math.max(-0.5, Math.min(0.5, -0.30 - 0.2));
      }
    } else if (t < 0.9) {
      for (let k = 0; k < numLegs; k += 2) {
        action[k * 3 + 1] = Math.max(-0.5, Math.min(0.5, 0.40 - (-0.2)));
        action[k * 3 + 2] = Math.max(-0.5, Math.min(0.5, -0.70 - 0.2));
      }
    } else {
      const blend = (t - 0.9) / 0.6;
      for (let k = 0; k < numLegs; k++) {
        action[k * 3 + 0] = 0.0;
        action[k * 3 + 1] = (1.0 - blend) * 0.1;
        action[k * 3 + 2] = (1.0 - blend) * -0.1;
      }
    }
    return action;
  }
}
