/**
 * Akıllı Sıkışma & Boşluk Kurtarma Refleksi (SmartSnagReflex)
 * =========================================================
 * İki farklı fiziksel takılma durumunu ayırt eder:
 *   1. Tek/izole bacak boşlukta veya basamak dudağında takılı (`contactCount >= 4` iken 1-2 bacak `AIR`):
 *      Tüm robotu geri çekmez (arka bacak boşluktayken geri gitmek çukura çeker); yalnızca takılı
 *      bacağa 320 ms lokal "kaldır-katla-öne at" PD ofseti uygular, diğer bacaklar tutunmaya devam eder.
 *   2. Ön bacaklar/gövde engele dayanıp servo takip hatası biriktiğinde (`maxTrackErr > 0.32 rad`):
 *      380 ms kısa bir geri adım (`vx = -0.18 m/s`) ve sıkışmayan yöne hafif dönüş uygular.
 */

export interface SnagReflexInput {
  dt: number;
  cmdVelX: number;
  vxBody: number;
  feetContact: readonly boolean[];
  jointTrackErr: ArrayLike<number>; // ilk 18 eleman: q_target_prev - q_actual
  disabled: boolean; // righting, airborneHeld, standby vs.
}

export interface SnagReflexOutput {
  mode: 'NONE' | 'LEG_UNHOOK' | 'MICRO_STEP_BACK';
  activeLegMask: number; // bitmask: bit k = 1 ise k bacağı lokal kurtarmada
  pdOffset: Float32Array; // 18 DOF lokal eklem ofseti (yalnızca LEG_UNHOOK modunda)
  overrideVx: number | null;
  overrideWz: number | null;
}

export class SmartSnagReflex {
  private stallTimer: number = 0.0;
  private cooldownTimer: number = 0.0;
  private mode: 'NONE' | 'LEG_UNHOOK' | 'MICRO_STEP_BACK' = 'NONE';
  private activeTimer: number = 0.0;
  private activeDuration: number = 0.32;
  private unhookMask: number = 0;
  private stepBackWz: number = 0.0;
  private readonly pdOffsetBuf: Float32Array = new Float32Array(18);

  public reset(): void {
    this.stallTimer = 0.0;
    this.cooldownTimer = 0.0;
    this.mode = 'NONE';
    this.activeTimer = 0.0;
    this.unhookMask = 0;
    this.stepBackWz = 0.0;
    this.pdOffsetBuf.fill(0);
  }

  public step(input: SnagReflexInput): SnagReflexOutput {
    const dt = Number.isFinite(input.dt) && input.dt > 0 ? input.dt : 0.02;
    this.pdOffsetBuf.fill(0);

    if (input.disabled || input.cmdVelX <= 0.14) {
      this.stallTimer = 0.0;
      if (input.disabled) {
        this.mode = 'NONE';
        this.activeTimer = 0.0;
        this.unhookMask = 0;
      }
      if (this.cooldownTimer > 0.0) {
        this.cooldownTimer = Math.max(0.0, this.cooldownTimer - dt);
      }
      return {
        mode: 'NONE',
        activeLegMask: 0,
        pdOffset: this.pdOffsetBuf,
        overrideVx: null,
        overrideWz: null,
      };
    }

    if (this.cooldownTimer > 0.0) {
      this.cooldownTimer = Math.max(0.0, this.cooldownTimer - dt);
    }

    // Aktif kurtarma penceresi çalışıyorsa uygula
    if (this.mode !== 'NONE') {
      this.activeTimer += dt;
      if (this.activeTimer >= this.activeDuration) {
        const finishedMode = this.mode;
        this.mode = 'NONE';
        this.activeTimer = 0.0;
        this.unhookMask = 0;
        this.stallTimer = 0.0;
        this.cooldownTimer = finishedMode === 'LEG_UNHOOK' ? 1.15 : 1.50;
      } else if (this.mode === 'LEG_UNHOOK') {
        const u = this.activeTimer / this.activeDuration; // 0..1
        // Faz 1 (0..0.5): hip yukarı (-0.45), knee içe katla (+0.42) -> dudaktan kurtar
        // Faz 2 (0.5..1.0): hip yukarıda (-0.25), yaw öne at (±0.22), knee açılmaya başla (+0.14)
        const inRetract = u < 0.5;
        const hipOff = inRetract ? -0.45 : -0.25;
        const kneeOff = inRetract ? 0.42 : 0.14;
        const yawMag = inRetract ? 0.0 : 0.22;
        for (let k = 0; k < 6; k++) {
          if ((this.unhookMask & (1 << k)) !== 0) {
            const yawSign = k % 2 === 0 ? 1.0 : -1.0; // Sol (+yaw) ileri, Sağ (-yaw) ileri
            this.pdOffsetBuf[k * 3 + 0] = yawSign * yawMag;
            this.pdOffsetBuf[k * 3 + 1] = hipOff;
            this.pdOffsetBuf[k * 3 + 2] = kneeOff;
          }
        }
        return {
          mode: 'LEG_UNHOOK',
          activeLegMask: this.unhookMask,
          pdOffset: this.pdOffsetBuf,
          overrideVx: null,
          overrideWz: null,
        };
      } else {
        for (let k = 0; k < 6; k++) {
          if ((this.unhookMask & (1 << k)) !== 0) {
            this.pdOffsetBuf[k * 3 + 1] = -0.28; // takılan bacağı hafif yukarı kaldır
            this.pdOffsetBuf[k * 3 + 2] = 0.24;  // dizi hafif topla
          }
        }
        return {
          mode: 'MICRO_STEP_BACK',
          activeLegMask: this.unhookMask,
          pdOffset: this.pdOffsetBuf,
          overrideVx: -0.22,
          overrideWz: this.stepBackWz,
        };
      }
    }

    // İlerleme hızı normal ise sıkışma sayacını hızlıca düşür
    if (Math.abs(input.vxBody) >= 0.055) {
      this.stallTimer = Math.max(0.0, this.stallTimer - dt * 2.5);
      return {
        mode: 'NONE',
        activeLegMask: 0,
        pdOffset: this.pdOffsetBuf,
        overrideVx: null,
        overrideWz: null,
      };
    }

    // İleri gitmek isterken takılı kaldı
    this.stallTimer += dt;
    if (this.cooldownTimer > 0.0 || this.stallTimer < 0.34) {
      return {
        mode: 'NONE',
        activeLegMask: 0,
        pdOffset: this.pdOffsetBuf,
        overrideVx: null,
        overrideWz: null,
      };
    }

    let contactCount = 0;
    let airMask = 0;
    let airCount = 0;
    for (let k = 0; k < 6; k++) {
      if (input.feetContact[k]) {
        contactCount++;
      } else {
        airMask |= 1 << k;
        airCount++;
      }
    }

    let maxErr = 0.0;
    let maxErrLeg = 0;
    let leftErr = 0.0;
    let rightErr = 0.0;
    for (let k = 0; k < 6; k++) {
      const e0 = Math.abs(input.jointTrackErr[k * 3 + 0] ?? 0.0);
      const e1 = Math.abs(input.jointTrackErr[k * 3 + 1] ?? 0.0);
      const e2 = Math.abs(input.jointTrackErr[k * 3 + 2] ?? 0.0);
      const legMax = Math.max(e0, e1, e2);
      if (legMax > maxErr) {
        maxErr = legMax;
        maxErrLeg = k;
      }
      if (k % 2 === 0) leftErr += legMax;
      else rightErr += legMax;
    }

    // Durum 1: 4-5 bacak yerdeyken 1-2 bacak havada/boşlukta asılı -> sadece o bacakları lokal kurtar
    if (contactCount >= 4 && airCount >= 1 && airCount <= 2) {
      this.mode = 'LEG_UNHOOK';
      this.activeTimer = 0.0;
      this.activeDuration = 0.32;
      this.unhookMask = airMask;
      this.stallTimer = 0.0;
      return this.step({ ...input, dt: 0.001 });
    }

    // Durum 2: Engele dayanıp takılı kaldıysa (eklem hatası > 0.14 rad veya 0.55s sıfır ilerleme) -> geri çekil + takılan bacağı hafif kaldır
    if ((this.stallTimer >= 0.38 && maxErr > 0.14) || this.stallTimer >= 0.55) {
      this.mode = 'MICRO_STEP_BACK';
      this.activeTimer = 0.0;
      this.activeDuration = 0.42;
      this.unhookMask = maxErr > 0.08 ? (1 << maxErrLeg) : 0;
      this.stepBackWz = leftErr > rightErr + 0.08 ? -0.55 : rightErr > leftErr + 0.08 ? 0.55 : 0.0;
      this.stallTimer = 0.0;
      return this.step({ ...input, dt: 0.001 });
    }

    return {
      mode: 'NONE',
      activeLegMask: 0,
      pdOffset: this.pdOffsetBuf,
      overrideVx: null,
      overrideWz: null,
    };
  }
}
