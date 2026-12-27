/**
 * Shared Safety, Skill-Switch & Camera Contract (Single Source of Truth)
 *
 * Units: SI (meters, radians, seconds, m/s, rad/s).
 * Frame: MuJoCo / Robot body frame (+X forward, +Y left, +Z up).
 * Mirrored in Rust: spider_rs/crates/spider_core/src/hygiene.rs
 */

export function sanitizeFinite(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

export function clampFinite(value: number, min: number, max: number, fallback: number): number {
  const safe = Number.isFinite(value) ? value : fallback;
  return safe < min ? min : safe > max ? max : safe;
}

export function clampDt(dt: number): number {
  return clampFinite(dt, CONTROL_TIMING.dtMinS, CONTROL_TIMING.dtMaxS, 0.02);
}

export const CONTROL_TIMING = {
  dtMinS: 0.001,
  dtMaxS: 0.05,
  upperHz: 10,
  lowerHz: 50,
  tofStaleAgeMs: 150,
  cameraStaleAgeMs: 200,
} as const;

export const SQUEEZE_CROUCH_CONTRACT = {
  // Schmitt trigger thresholds (meters)
  ceilEnterM: 0.175,
  ceilExitM: 0.235,
  slitWidthEnterM: 0.44,
  slitWidthExitM: 0.54,

  // Debounce (10 Hz ticks: 3 ticks = 300ms enter, 3 ticks = 300ms exit) & re-enter cooldown
  enterDebounceTicks: 3,
  exitDebounceTicks: 3,
  reenterCooldownS: 1.25,

  // Temporal EMA applied after 3-sample median on ToF clearance
  tofEmaAlpha: 0.35,
  // Max consecutive ticks a leg-masked ToF ray can hold last_valid before releasing
  tofMaskMaxTicks: 40,

  // Attitude & stance gating: lock crouch/squeeze triggers if tilted or airborne (tripod gait regularly has 2 feet down)
  maxPitchForCrouchRad: 0.28,
  maxRollForCrouchRad: 0.28,
  minStanceContacts: 1,

  // Single rate-limited target envelope for body height (no multi-layer step jumps)
  bodyHeightWalkM: 0.0,
  bodyHeightCrouchM: -0.028,
  bodyHeightMaxRateMps: 0.08,
  // Blend ramp duration for continuous crouch/squeeze weight (0.0 -> 1.0)
  blendRampS: 0.30,

  // Utility guardrail: abort crouch/squeeze if forward progress doesn't improve within window
  utilityWindowS: 1.5,
  utilityMinDeltaVx: 0.03,
  utilityMaxStallEma: 0.55,
} as const;

export const CAMERA_CONTRACT = {
  minDistance: 0.35,
  maxDistance: 8.0,
  maxPolarAngle: Math.PI / 2 - 0.03,
  terrainClearanceM: 0.14,
  chaseSmoothLambda: 7.5, // Frame-rate independent: alpha = 1 - exp(-lambda * dt)
  fpvNear: 0.025,
} as const;

export interface SwitchDecisionLogEntry {
  ts: number;
  state_from: string;
  state_to: string;
  reason_metric: string;
  tof_min: number;
  stall_ema: number;
  duration_ms: number;
  delta_vx: number;
}

export function formatSwitchLogLine(e: SwitchDecisionLogEntry): string {
  return (
    `[SWITCH] ts=${e.ts.toFixed(2)} ` +
    `${e.state_from}->${e.state_to} ` +
    `reason=${e.reason_metric} ` +
    `tof_min=${sanitizeFinite(e.tof_min, -1).toFixed(3)} ` +
    `stall_ema=${sanitizeFinite(e.stall_ema, 0).toFixed(3)} ` +
    `dur_ms=${Math.round(sanitizeFinite(e.duration_ms, 0))} ` +
    `dvx=${sanitizeFinite(e.delta_vx, 0).toFixed(3)}`
  );
}
