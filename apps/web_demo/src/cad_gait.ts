import type { RobotPhysicsState } from './physics';

export interface CadLegMeta {
  name: string;
  yaw_x_m: number;
  yaw_y_m: number;
  base_yaw_rad: number;
  side_sign: number;
}

export interface CadMeta {
  preset: 'compact' | 'pi5';
  chassis_length_mm: number;
  coxa_len_m: number;
  femur_len_m: number;
  tibia_len_m: number;
  foot_radius_m: number;
  stand_height_m: number;
  hip_pitch_deg?: number;
  knee_pitch_deg?: number;
  r_nominal_m?: number;
  nose_x_m: number;
  legs: CadLegMeta[];
}

export type JointLabMode = 'ik_walk' | 'auto_sweep' | 'manual';

export interface CadControlInput {
  cmdVelX: number;
  cmdVelY: number;
  cmdYaw: number;
  skill: 'walk' | 'prowl' | 'climb' | 'threat' | 'righting';
  tofMinFront: number;
  tofSideMin: number;
  airborneHeld: boolean;
  alphaL?: number;
  alphaR?: number;
  clearCeil?: number;
  supportZ?: number;
  frontStepMaxZ?: number;
  getTerrainHeight?: (wx: number, wy: number) => number;
}

const LEG_NAMES_DEFAULT = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3'];
const JOINT_TYPES = ['Yaw', 'Hip', 'Knee'];

export function getJointLabel(jointIdx: number): string {
  const legIdx = Math.floor(jointIdx / 3);
  const sub = jointIdx % 3;
  return `${LEG_NAMES_DEFAULT[legIdx] ?? `J${legIdx}`} ${JOINT_TYPES[sub] ?? ''}`;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Minimum-jerk quintic smoothstep (0 -> 1 with zero vel & accel at endpoints). */
export function quinticSmooth(u: number): number {
  const t = clamp(u, 0.0, 1.0);
  return t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
}

/** Asymmetric foot swing arc: crisp lift-off, gentle damped touchdown. */
export function swingLift(u: number): number {
  const t = clamp(u, 0.0, 1.0);
  const skewed = Math.pow(t, 0.78);
  return Math.sin(skewed * Math.PI);
}

/**
 * 1:1 uretim CAD bacak kinematigi (yaw -> +Z, hip -> +Y, knee -> +Y).
 * Hedef (px, py, pz) yaw_link kokune gore yerel metre cinsindendir (+X disari, +Z yukari).
 */
export function solveLegIK(
  px: number,
  py: number,
  pz: number,
  coxa: number,
  femur: number,
  tibia: number
): [number, number, number] {
  const yaw = clamp(Math.atan2(py, Math.max(0.02, px)), -0.76, 0.76);
  const rHoriz = Math.max(0.015, Math.hypot(px, py) - coxa);
  const minReach = Math.abs(tibia - femur) + 0.008;
  const maxReach = femur + tibia - 0.006;
  const d = clamp(Math.hypot(rHoriz, pz), minReach, maxReach);

  const alpha = Math.atan2(pz, rHoriz);
  const cosPhi = clamp((femur * femur + d * d - tibia * tibia) / (2.0 * femur * d), -1.0, 1.0);
  const phi = Math.acos(cosPhi);
  const hip = clamp(-(alpha + phi), -1.65, -0.15);

  const cosPsi = clamp((femur * femur + tibia * tibia - d * d) / (2.0 * femur * tibia), -1.0, 1.0);
  const psi = Math.acos(cosPsi);
  const knee = clamp(Math.PI - psi, 0.65, 2.35);

  return [yaw, hip, knee];
}

export class CadHexapodController {
  public readonly meta: CadMeta;
  public mode: JointLabMode = 'ik_walk';
  public manualTargets: Float32Array = new Float32Array(18);
  public activeSweepJoints: number[] = [];
  public sweepStatusLabel = 'Ready';

  private gaitPhase = 0.0;
  private sweepTime = 0.0;
  private idleTime = 0.0;
  private filteredVx = 0.0;
  private filteredYaw = 0.0;
  private smoothedTargets: Float32Array = new Float32Array(18);
  private initialized = false;

  constructor(meta: CadMeta) {
    this.meta = meta;
    this.resetToNominal();
  }

  public getNominalRadiusM(): number {
    if (typeof this.meta.r_nominal_m === 'number' && this.meta.r_nominal_m > 0.05) {
      return this.meta.r_nominal_m;
    }
    const hipRad = ((this.meta.hip_pitch_deg ?? 23.0) * Math.PI) / 180.0;
    const twRad = (((this.meta.hip_pitch_deg ?? 23.0) + (this.meta.knee_pitch_deg ?? -85.0)) * Math.PI) / 180.0;
    return (
      this.meta.coxa_len_m +
      this.meta.femur_len_m * Math.cos(hipRad) +
      this.meta.tibia_len_m * Math.cos(twRad)
    );
  }

  public getNominalPose(): Float32Array {
    const out = new Float32Array(18);
    // Standart hip / knee orumcek durusu
    const [y0, h0, k0] = this.solveStandAtHeight(this.meta.stand_height_m, 1.0);
    for (let i = 0; i < 6; i++) {
      out[i * 3 + 0] = y0;
      out[i * 3 + 1] = h0;
      out[i * 3 + 2] = k0;
    }
    return out;
  }

  public solveStandAtHeight(standHeightM: number, radialScale: number): [number, number, number] {
    const rNom = this.getNominalRadiusM() * radialScale;
    const pzCenter = -standHeightM + this.meta.foot_radius_m;
    return solveLegIK(rNom, 0.0, pzCenter, this.meta.coxa_len_m, this.meta.femur_len_m, this.meta.tibia_len_m);
  }

  public resetToNominal(): void {
    const nom = this.getNominalPose();
    this.manualTargets.set(nom);
    this.smoothedTargets.set(nom);
    this.gaitPhase = 0.0;
    this.sweepTime = 0.0;
    this.initialized = true;
  }

  public setManualFromCurrent(qposJoints: Float32Array): void {
    for (let i = 0; i < 18 && i < qposJoints.length; i++) {
      this.manualTargets[i] = qposJoints[i];
    }
  }

  public step(state: RobotPhysicsState, ctrl: CadControlInput, dt: number): Float32Array {
    if (!this.initialized) this.resetToNominal();
    const rawTarget = new Float32Array(18);

    if (ctrl.airborneHeld) {
      this.activeSweepJoints = [];
      this.sweepStatusLabel = 'Airborne (Soft Hang)';
      for (let i = 0; i < 6; i++) {
        rawTarget[i * 3 + 0] = 0.0;
        rawTarget[i * 3 + 1] = 0.55;
        rawTarget[i * 3 + 2] = 0.85;
      }
      return this.applySlew(rawTarget, dt, 10.0);
    }

    if (this.mode === 'manual') {
      this.activeSweepJoints = [];
      this.sweepStatusLabel = 'Manual 18-Joint Control';
      return this.applySlew(this.manualTargets, dt, 9.0);
    }

    if (this.mode === 'auto_sweep') {
      return this.stepAutoSweep(rawTarget, dt);
    }

    // --- 'ik_walk': Tam MuJoCo Fizik Tabanli Analitik 3D IK + Yetenekler ---
    this.activeSweepJoints = [];

    const q = state.baseQuat;
    const qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const roll = Math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy));
    const sinp = 2 * (qw * qy - qz * qx);
    const pitch = Math.abs(sinp) >= 1 ? Math.sign(sinp) * (Math.PI / 2) : Math.asin(sinp);
    const yaw = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    const cyB = Math.cos(yaw);
    const syB = Math.sin(yaw);

    // Ters donduyse veya talep 'righting' ise dinamik kendi kendini duzeltme
    if (Math.abs(roll) > 1.25 || ctrl.skill === 'righting') {
      this.sweepStatusLabel = 'Dynamic Recovery (Righting)';
      this.gaitPhase = (this.gaitPhase + dt * 2.2) % 1.0;
      const sidePush = roll >= 0 ? 1 : -1;
      for (let i = 0; i < 6; i++) {
        const leg = this.meta.legs[i];
        const whip = Math.sin(this.gaitPhase * Math.PI * 2 + (leg.side_sign > 0 ? 0 : Math.PI));
        if (leg.side_sign * sidePush > 0) {
          rawTarget[i * 3 + 0] = 0.25 * whip;
          rawTarget[i * 3 + 1] = -1.25;
          rawTarget[i * 3 + 2] = 0.45 + 0.35 * whip;
        } else {
          rawTarget[i * 3 + 0] = -0.35 * whip;
          rawTarget[i * 3 + 1] = 0.85;
          rawTarget[i * 3 + 2] = 1.95;
        }
      }
      return this.applySlew(rawTarget, dt, 11.0);
    }

    const vx = clamp(ctrl.cmdVelX, -0.45, 0.45);
    const vy = clamp(ctrl.cmdVelY, -0.28, 0.28);
    const yawRate = clamp(ctrl.cmdYaw, -1.6, 1.6);
    const speedMag = Math.hypot(vx, vy) + Math.abs(yawRate) * 0.14;

    // Smooth acceleration & turning rates for organic body banking / pitch
    const dtSafe = Math.max(0.002, Math.min(0.08, dt));
    const filterAlpha = 1.0 - Math.exp(-dtSafe * 5.5);
    this.filteredVx += (vx - this.filteredVx) * filterAlpha;
    this.filteredYaw += (yawRate - this.filteredYaw) * filterAlpha;
    const isIdle = speedMag <= 0.02 && ctrl.skill !== 'threat';
    if (isIdle) {
      this.idleTime += dtSafe;
    } else {
      this.idleTime = (this.idleTime + dtSafe * 0.25) % (Math.PI * 20);
    }
    const idleBreathZ = isIdle ? 0.0020 * Math.sin(this.idleTime * 1.85) : 0.0;
    const idleSwayX = isIdle ? 0.0012 * Math.sin(this.idleTime * 0.92 + 0.6) : 0.0;
    const idleSwayY = isIdle ? 0.0010 * Math.cos(this.idleTime * 0.74) : 0.0;
    const accelPitchFactor = clamp(this.filteredVx * 0.032, -0.012, 0.012);
    const turnBankFactor = clamp(this.filteredYaw * 0.009, -0.011, 0.011);

    const ceilCrouch = ctrl.clearCeil !== undefined ? clamp((0.185 - ctrl.clearCeil) / 0.065, 0.0, 1.0) : 0.0;
    const isProwl = ctrl.skill === 'prowl' || ceilCrouch > 0.35;
    const stepZRaw = ctrl.frontStepMaxZ ?? (ctrl.tofMinFront < 0.22 ? 0.055 : 0.0);
    const climbableStepZ = stepZRaw >= 0.018 && stepZRaw <= 0.125 && vx > 0.03 ? stepZRaw : 0.0;
    const isThreat = ctrl.skill === 'threat';

    const rNominal = this.getNominalRadiusM();
    const maxAlpha = Math.max(ctrl.alphaL ?? 0, ctrl.alphaR ?? 0);

    const isClimb = ctrl.skill === 'climb' || climbableStepZ > 0.018;
    const standZ = isProwl
      ? Math.max(0.045, this.meta.stand_height_m * (1.0 - 0.22 * Math.max(0.65, ceilCrouch)))
      : isClimb
        ? Math.max(0.078, this.meta.stand_height_m + Math.min(0.024, Math.max(climbableStepZ, 0.045) * 0.38))
        : clamp(this.meta.stand_height_m + 0.011 * maxAlpha - 0.018 * ceilCrouch, 0.045, 0.072);
    const stepHeight = isClimb ? 0.058 : isProwl ? 0.026 : 0.042 * (1.0 - 0.28 * ceilCrouch);
    const stepFreqHz = speedMag > 0.02 ? clamp(1.35 + speedMag * 1.45, 1.45, 2.35) : 0.0;
    const strideHalfDur = stepFreqHz > 0.01 ? 0.34 / stepFreqHz : 0.18;

    const vMag = Math.hypot(vx, vy);
    const dirLx = vMag > 0.02 ? vx / vMag : 1.0;
    const dirLy = vMag > 0.02 ? vy / vMag : 0.0;
    const dirWx = cyB * dirLx - syB * dirLy;
    const dirWy = syB * dirLx + cyB * dirLy;
    const supportZ = ctrl.supportZ ?? Math.max(0.0, state.basePos[2] - this.meta.stand_height_m);

    if (isThreat) {
      this.gaitPhase = (this.gaitPhase + dt * 1.6) % 1.0;
      this.sweepStatusLabel = 'Threat Stance (Front Defense)';
    } else if (stepFreqHz > 0.01) {
      this.gaitPhase = (this.gaitPhase + dt * stepFreqHz) % 1.0;
      this.sweepStatusLabel = isClimb ? 'High-Step Climb IK' : isProwl ? 'Low-Profile Prowl IK' : 'Tripod Gait IK';
    } else {
      this.gaitPhase = 0.0;
      this.sweepStatusLabel = 'Balanced Stance (IMU Leveling)';
    }

    for (let i = 0; i < 6; i++) {
      const leg = this.meta.legs[i];
      if (!leg) continue;

      if (isThreat && (i === 0 || i === 1)) {
        const wave = Math.sin(this.gaitPhase * Math.PI * 2 + i * 0.8);
        rawTarget[i * 3 + 0] = (i === 0 ? 0.35 : -0.35) + 0.15 * wave;
        rawTarget[i * 3 + 1] = -0.95 + 0.18 * wave;
        rawTarget[i * 3 + 2] = 0.95 + 0.20 * Math.cos(this.gaitPhase * Math.PI * 2);
        continue;
      }

      const rawAlpha =
        leg.side_sign > 0
          ? (ctrl.alphaL ?? (ctrl.tofSideMin < 0.24 ? 0.8 : 0.0))
          : (ctrl.alphaR ?? (ctrl.tofSideMin < 0.24 ? 0.8 : 0.0));
      const alphaLeg = clamp(Math.max(rawAlpha, isProwl ? 0.65 : 0.0), 0.0, 1.0);
      const rTarget = rNominal * (1.0 - 0.34 * alphaLeg);
      const isCorner = i !== 2 && i !== 3;

      const nomX = leg.yaw_x_m + rTarget * Math.cos(leg.base_yaw_rad);
      let nomY = leg.yaw_y_m + rTarget * Math.sin(leg.base_yaw_rad);
      if (isCorner && alphaLeg > 0.05) {
        nomY -= leg.side_sign * 0.018 * alphaLeg;
      }

      const isGroupB = i === 1 || i === 2 || i === 5;
      const legPhase = (this.gaitPhase + (isGroupB ? 0.5 : 0.0)) % 1.0;

      let legStepUp = climbableStepZ * (i < 2 ? 1.15 : i < 4 ? 0.95 : 0.85);
      if (ctrl.getTerrainHeight && stepFreqHz > 0.01) {
        const wxNom = state.basePos[0] + cyB * nomX - syB * nomY;
        const wyNom = state.basePos[1] + syB * nomX + cyB * nomY;
        const sampleStepOnly = (qx: number, qy: number): number => {
          const z = ctrl.getTerrainHeight!(qx, qy);
          return z - supportZ <= 0.122 ? z : supportZ;
        };
        const zA1 = sampleStepOnly(wxNom + dirWx * 0.07, wyNom + dirWy * 0.07);
        const zA2 = sampleStepOnly(wxNom + dirWx * 0.13, wyNom + dirWy * 0.13);
        const aheadRise = Math.max(zA1, zA2) - supportZ;
        if (aheadRise >= 0.014 && aheadRise <= 0.122) {
          legStepUp = Math.max(legStepUp, aheadRise * 1.18);
        }
      }

      let strideAlpha = 0.0;
      let liftZ = 0.0;
      let extraFwdX = 0.0;
      let inSwing = false;
      let sinU = 0.0;
      if (stepFreqHz > 0.01) {
        if (legPhase < 0.5) {
          const u = legPhase / 0.5;
          strideAlpha = -1.0 + 2.0 * u;
          liftZ = -0.003 * Math.sin(u * Math.PI);
        } else {
          inSwing = true;
          const u = (legPhase - 0.5) / 0.5;
          sinU = swingLift(u);
          strideAlpha = 1.0 - 2.0 * quinticSmooth(u);
          liftZ = (stepHeight + legStepUp) * sinU;
          if (legStepUp > 0.018) {
            extraFwdX = (i < 2 ? 0.018 : 0.012) * sinU;
          }
        }
      }

      const vFootX = vx - yawRate * nomY;
      const vFootY = vy + yawRate * nomX;
      let offX = -strideAlpha * vFootX * strideHalfDur + extraFwdX;
      let offY = -strideAlpha * vFootY * strideHalfDur;

      // Köprü boşluğu / hendek üzerine basmayı önle: hedef nokta boşluktaysa karşı tarafa uzan veya kenara bas
      if (ctrl.getTerrainHeight && stepFreqHz > 0.01) {
        const planX = nomX + offX;
        const planY = nomY + offY;
        const wxFoot = state.basePos[0] + cyB * planX - syB * planY;
        const wyFoot = state.basePos[1] + syB * planX + cyB * planY;
        const zFoot = ctrl.getTerrainHeight(wxFoot, wyFoot);
        if (zFoot < supportZ - 0.030) {
          const zFar = ctrl.getTerrainHeight(wxFoot + dirWx * 0.055, wyFoot + dirWy * 0.055);
          const zNear = ctrl.getTerrainHeight(wxFoot - dirWx * 0.045, wyFoot - dirWy * 0.045);
          if (zFar >= supportZ - 0.020) {
            offX += dirLx * 0.055;
            offY += dirLy * 0.055;
            if (inSwing) liftZ += 0.020 * sinU;
          } else if (zNear >= supportZ - 0.020) {
            offX -= dirLx * 0.045;
            offY -= dirLy * 0.045;
          }
        }
      }

      const imuDz = clamp(nomX * Math.sin(pitch) * 0.35 - nomY * Math.sin(roll) * 0.45, -0.018, 0.018);
      const threatTilt = isThreat ? -nomX * 0.14 : 0.0;
      const dynamicBodyDz = clamp(-nomX * accelPitchFactor + nomY * turnBankFactor, -0.008, 0.008);

      const fxTorso = nomX + offX + idleSwayX;
      const fyTorso = nomY + offY + idleSwayY;
      const fzTorsoCenter = -standZ + liftZ + imuDz + threatTilt + idleBreathZ + dynamicBodyDz + this.meta.foot_radius_m;

      const dx = fxTorso - leg.yaw_x_m;
      const dy = fyTorso - leg.yaw_y_m;
      const cy = Math.cos(leg.base_yaw_rad);
      const sy = Math.sin(leg.base_yaw_rad);
      const px = dx * cy + dy * sy;
      const py = -dx * sy + dy * cy;

      const [yAng, hAng, kAng] = solveLegIK(
        px,
        py,
        fzTorsoCenter,
        this.meta.coxa_len_m,
        this.meta.femur_len_m,
        this.meta.tibia_len_m
      );
      rawTarget[i * 3 + 0] = clamp(yAng, -0.55, 0.55);
      rawTarget[i * 3 + 1] = clamp(hAng, -1.65, -0.15);
      rawTarget[i * 3 + 2] = clamp(kAng, 0.65, 2.35);
    }

    return this.applySlew(rawTarget, dt, 14.0);
  }

  /**
   * 18 eklemin tamamini MuJoCo fizigini devirmeden sistematik olarak test eder.
   */
  private stepAutoSweep(rawTarget: Float32Array, dt: number): Float32Array {
    this.sweepTime = (this.sweepTime + dt) % 10.5;
    const t = this.sweepTime;
    const rNom = this.getNominalRadiusM();

    // Oncelikle tum bacaklari guvenli stand pozuna al
    const [y0, h0, k0] = this.solveStandAtHeight(this.meta.stand_height_m, 1.0);
    for (let i = 0; i < 6; i++) {
      rawTarget[i * 3 + 0] = y0;
      rawTarget[i * 3 + 1] = h0;
      rawTarget[i * 3 + 2] = k0;
    }

    if (t < 2.2) {
      // Faz 1: Tum 6 Yaw (Grup B havada veya alternating tripodYaw) + govde rotasyonu
      const phase = t / 2.2;
      const wave = Math.sin(phase * Math.PI * 2.0);
      this.activeSweepJoints = [0, 3, 6, 9, 12, 15];
      this.sweepStatusLabel = 'Auto-Sweep [1/3]: 6x Coxa Yaw Test (±32°)';
      // Altılı tripod hafif yukari-asagi degisimli yaw
      const groupBUp = phase >= 0.5;
      for (let i = 0; i < 6; i++) {
        const inB = i === 1 || i === 2 || i === 5;
        if (inB === groupBUp) {
          rawTarget[i * 3 + 0] = 0.52 * Math.sin((phase * 2.0) * Math.PI * 2.0);
          rawTarget[i * 3 + 1] = h0 - 0.35;
          rawTarget[i * 3 + 2] = k0 - 0.10;
        } else {
          rawTarget[i * 3 + 0] = -0.20 * wave;
        }
      }
    } else if (t < 4.5) {
      // Faz 2: 6 Hip + 6 Knee senkron squat/push-up (gercek yuk altinda tork testi)
      const phase = (t - 2.2) / 2.3;
      const pushHeight = 0.048 + 0.046 * (0.5 - 0.5 * Math.cos(phase * Math.PI * 2.0));
      this.activeSweepJoints = [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17];
      this.sweepStatusLabel = `Auto-Sweep [2/3]: 12x Hip+Knee Squat Under Load (${(pushHeight * 1000).toFixed(0)} mm)`;
      const [, hS, kS] = solveLegIK(
        rNom,
        0.0,
        -pushHeight + this.meta.foot_radius_m,
        this.meta.coxa_len_m,
        this.meta.femur_len_m,
        this.meta.tibia_len_m
      );
      for (let i = 0; i < 6; i++) {
        rawTarget[i * 3 + 1] = hS;
        rawTarget[i * 3 + 2] = kS;
      }
    } else {
      // Faz 3: Her bacak tek tek havaya kalkip Yaw -> Hip -> Knee tam salinim yapar
      const rem = t - 4.5;
      const legOrder = [0, 1, 2, 3, 4, 5];
      const legIdx = legOrder[Math.min(5, Math.floor(rem / 1.0))];
      const u = rem % 1.0; // 0..1 saniye bu bacak icin

      // 5 destek bacakla ağırlık merkezini hafif karsiya yasla (devrilmesiz denge!)
      const activeLeg = this.meta.legs[legIdx];
      for (let i = 0; i < 6; i++) {
        if (i === legIdx) continue;
        const dxSupport = clamp(-activeLeg.yaw_x_m * 0.14, -0.015, 0.015);
        const dySupport = clamp(-activeLeg.yaw_y_m * 0.25, -0.018, 0.018);
        const leg = this.meta.legs[i];
        const fx = leg.yaw_x_m + rNom * Math.cos(leg.base_yaw_rad) - dxSupport;
        const fy = leg.yaw_y_m + rNom * Math.sin(leg.base_yaw_rad) - dySupport;
        const dx = fx - leg.yaw_x_m;
        const dy = fy - leg.yaw_y_m;
        const px = dx * Math.cos(leg.base_yaw_rad) + dy * Math.sin(leg.base_yaw_rad);
        const py = -dx * Math.sin(leg.base_yaw_rad) + dy * Math.cos(leg.base_yaw_rad);
        const [ya, ha, ka] = solveLegIK(
          px,
          py,
          -this.meta.stand_height_m + this.meta.foot_radius_m,
          this.meta.coxa_len_m,
          this.meta.femur_len_m,
          this.meta.tibia_len_m
        );
        rawTarget[i * 3 + 0] = ya;
        rawTarget[i * 3 + 1] = ha;
        rawTarget[i * 3 + 2] = ka;
      }

      const env = Math.sin(Math.PI * clamp(u, 0.0, 1.0));
      const subWave = Math.sin(Math.PI * 2.0 * u);
      const yawEx = 0.55 * env * subWave;
      const hipEx = -1.05 * env - 0.28 * Math.sin(u * Math.PI * 4.0) * env;
      const kneeEx = 0.95 * (1.0 - env) + 0.55 * env + 0.45 * Math.cos(u * Math.PI * 4.0) * env;

      rawTarget[legIdx * 3 + 0] = yawEx;
      rawTarget[legIdx * 3 + 1] = h0 + (hipEx - h0) * env;
      rawTarget[legIdx * 3 + 2] = kneeEx;

      const subIdx = u < 0.34 ? 0 : u < 0.67 ? 1 : 2;
      this.activeSweepJoints = [legIdx * 3, legIdx * 3 + 1, legIdx * 3 + 2];
      this.sweepStatusLabel = `Auto-Sweep [3/3]: ${activeLeg.name} (${JOINT_TYPES[subIdx]} 3-Joint Swing)`;
    }

    return this.applySlew(rawTarget, dt, 10.0);
  }

  private applySlew(target: Float32Array, dt: number, maxRadPerSec: number): Float32Array {
    const maxDelta = maxRadPerSec * Math.max(0.002, dt);
    for (let i = 0; i < 18; i++) {
      const diff = target[i] - this.smoothedTargets[i];
      if (Math.abs(diff) <= maxDelta) {
        this.smoothedTargets[i] = target[i];
      } else {
        this.smoothedTargets[i] += Math.sign(diff) * maxDelta;
      }
    }
    return this.smoothedTargets;
  }
}
