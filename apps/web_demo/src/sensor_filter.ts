import {
  SQUEEZE_CROUCH_CONTRACT,
  sanitizeFinite,
} from '../../../packages/web/contracts/safety_switch_contract.ts';

export interface RawToFReading {
  clearLeft: number;
  clearRight: number;
  clearCeil: number;
  clearCeilAhead?: number;
}

export interface FilteredToFReading {
  clearLeft: number;
  clearRight: number;
  clearCeil: number;
  clearCeilAhead: number;
}

/**
 * General-purpose ToF sensor filter for all locomotion & parkour modes.
 * Uses a 3-sample temporal median filter + post-median temporal EMA + FK leg-swing outlier rejection
 * with bounded mask duration to reject 1-frame multipath/self-hit spikes without freezing indefinitely.
 */
export class ToFSensorFilter {
  private readonly histLeft: number[] = [];
  private readonly histRight: number[] = [];
  private readonly histCeil: number[] = [];
  private readonly histCeilAhead: number[] = [];
  private emaLeft: number | null = null;
  private emaRight: number | null = null;
  private emaCeil: number | null = null;
  private emaCeilAhead: number | null = null;
  private lastValidLeft = 1.0;
  private lastValidRight = 1.0;
  private lastUnmaskedLeft = 1.0;
  private lastUnmaskedRight = 1.0;
  private maskedTicksLeft = 0;
  private maskedTicksRight = 0;

  public reset(): void {
    this.histLeft.length = 0;
    this.histRight.length = 0;
    this.histCeil.length = 0;
    this.histCeilAhead.length = 0;
    this.emaLeft = null;
    this.emaRight = null;
    this.emaCeil = null;
    this.emaCeilAhead = null;
    this.lastValidLeft = 1.0;
    this.lastValidRight = 1.0;
    this.lastUnmaskedLeft = 1.0;
    this.lastUnmaskedRight = 1.0;
    this.maskedTicksLeft = 0;
    this.maskedTicksRight = 0;
  }

  private pushMedian(buf: number[], val: number): number {
    buf.push(val);
    if (buf.length > 3) buf.shift();
    if (buf.length === 1) return buf[0];
    if (buf.length === 2) return 0.5 * (buf[0] + buf[1]);
    const a = buf[0];
    const b = buf[1];
    const c = buf[2];
    return a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
  }

  private applyPostMedianEma(prev: number | null, med: number, fallback: number): number {
    const safeMed = sanitizeFinite(med, fallback);
    if (prev === null || !Number.isFinite(prev)) {
      return safeMed;
    }
    const alpha = SQUEEZE_CROUCH_CONTRACT.tofEmaAlpha;
    return prev + alpha * (safeMed - prev);
  }

  private maskLegSelfHit(
    rawDist: number,
    prevValid: number,
    prevAnchor: number,
    hasHistory: boolean,
    legSwingInward: boolean,
    maskedTicks: number
  ): { filtered: number; nextAnchor: number; nextMaskedTicks: number } {
    // Reject discontinuous jumps into the L1/L2 knee envelope (<0.14m) relative to the last unmasked ray
    // while passing gradual wall approaches (<= 0.09m step per tick) and unsticking after tofMaskMaxTicks.
    if (
      hasHistory &&
      legSwingInward &&
      maskedTicks < SQUEEZE_CROUCH_CONTRACT.tofMaskMaxTicks &&
      rawDist < 0.14 &&
      prevAnchor - rawDist > 0.09
    ) {
      return { filtered: prevValid, nextAnchor: prevAnchor, nextMaskedTicks: maskedTicks + 1 };
    }
    return { filtered: rawDist, nextAnchor: rawDist, nextMaskedTicks: 0 };
  }

  public filter(raw: RawToFReading, jointPos?: Float32Array | number[]): FilteredToFReading {
    // joints layout: L1(0..2), R1(3..5), L2(6..8), R2(9..11), L3(12..14), R3(15..17)
    // In model_cad_compact.xml, NEGATIVE hip angles (< -0.55 rad) lift the femur upward!
    const leftLegRaised =
      !!jointPos && jointPos.length >= 9 && (jointPos[1] < -0.55 || jointPos[7] < -0.55);
    const rightLegRaised =
      !!jointPos && jointPos.length >= 12 && (jointPos[4] < -0.55 || jointPos[10] < -0.55);

    const rawLeft = sanitizeFinite(raw.clearLeft, this.lastValidLeft);
    const rawRight = sanitizeFinite(raw.clearRight, this.lastValidRight);
    const rawCeil = sanitizeFinite(raw.clearCeil, this.emaCeil ?? 1.0);
    const rawCeilAhead = sanitizeFinite(
      raw.clearCeilAhead !== undefined ? raw.clearCeilAhead : rawCeil,
      rawCeil
    );

    const leftRes = this.maskLegSelfHit(
      rawLeft,
      this.lastValidLeft,
      this.lastUnmaskedLeft,
      this.histLeft.length > 0,
      leftLegRaised,
      this.maskedTicksLeft
    );
    const rightRes = this.maskLegSelfHit(
      rawRight,
      this.lastValidRight,
      this.lastUnmaskedRight,
      this.histRight.length > 0,
      rightLegRaised,
      this.maskedTicksRight
    );
    this.maskedTicksLeft = leftRes.nextMaskedTicks;
    this.maskedTicksRight = rightRes.nextMaskedTicks;
    this.lastUnmaskedLeft = leftRes.nextAnchor;
    this.lastUnmaskedRight = rightRes.nextAnchor;

    const medLeft = this.pushMedian(this.histLeft, leftRes.filtered);
    const medRight = this.pushMedian(this.histRight, rightRes.filtered);
    const clearLeft = this.applyPostMedianEma(this.emaLeft, medLeft, this.lastValidLeft);
    const clearRight = this.applyPostMedianEma(this.emaRight, medRight, this.lastValidRight);
    this.emaLeft = clearLeft;
    this.emaRight = clearRight;
    this.lastValidLeft = clearLeft;
    this.lastValidRight = clearRight;

    const medCeil = this.pushMedian(this.histCeil, rawCeil);
    const medCeilAhead = this.pushMedian(this.histCeilAhead, rawCeilAhead);
    const clearCeil = this.applyPostMedianEma(this.emaCeil, medCeil, 1.0);
    const clearCeilAhead = this.applyPostMedianEma(this.emaCeilAhead, medCeilAhead, clearCeil);
    this.emaCeil = clearCeil;
    this.emaCeilAhead = clearCeilAhead;

    return { clearLeft, clearRight, clearCeil, clearCeilAhead };
  }
}

/**
 * 3D FK-aware front-leg self-hit filter for 8x8 VL53L8CX ToF arrays.
 * Marks rays occluded by raised front L1/R1 legs with `-1.0` sentinel (never `0.0`)
 * and returns a companion binary validity mask.
 */
export function maskFrontLegSelfHits3D(
  rawRanges: Float32Array,
  jointPos?: Float32Array | number[]
): { ranges: Float32Array; validMask: Float32Array } {
  const n = rawRanges.length;
  const ranges = new Float32Array(rawRanges);
  const validMask = new Float32Array(n);
  validMask.fill(1.0);

  const l1Raised = !!jointPos && jointPos.length >= 3 && jointPos[1] < -0.55;
  const r1Raised = !!jointPos && jointPos.length >= 6 && jointPos[4] < -0.55;

  for (let i = 0; i < n; i++) {
    const r = ranges[i];
    if (!Number.isFinite(r) || r < 0.0) {
      ranges[i] = -1.0;
      validMask[i] = 0.0;
      continue;
    }
    const col = i % 8;
    if (r < 0.14 && ((l1Raised && col < 3) || (r1Raised && col >= 5))) {
      ranges[i] = -1.0;
      validMask[i] = 0.0;
    }
  }
  return { ranges, validMask };
}
