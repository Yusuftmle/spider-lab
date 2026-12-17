//! `#![no_std]` Status LED state machine for chassis / visor indicator.
//!
//! Priority order:
//! 1. `!healthy || thermal_latched` -> Red `FastBlink` (200 ms period)
//! 2. `degraded` (low voltage, fallen, stale sensor) -> Amber `Solid`
//! 3. `ControlMode::Relax` -> Blue `SlowBlink` (1000 ms period)
//! 4. `ramping` (soft init ramp) -> Green `SlowBlink` (1000 ms period)
//! 5. Healthy & ready -> Green `Solid`

use spider_proto::{ControlMode, HealthReport};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl LedColor {
    pub const OFF: Self = Self { r: 0, g: 0, b: 0 };
    pub const RED: Self = Self { r: 255, g: 0, b: 0 };
    pub const AMBER: Self = Self { r: 255, g: 140, b: 0 };
    pub const GREEN: Self = Self { r: 0, g: 255, b: 0 };
    pub const BLUE: Self = Self { r: 0, g: 100, b: 255 };
    pub const CYAN: Self = Self { r: 0, g: 220, b: 255 };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LedPattern {
    Solid,
    SlowBlink,
    FastBlink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedState {
    pub color: LedColor,
    pub pattern: LedPattern,
}

pub fn compute_led_state(health: &HealthReport, mode: ControlMode, ramping: bool) -> LedState {
    if !health.healthy || health.thermal_latched {
        LedState {
            color: LedColor::RED,
            pattern: LedPattern::FastBlink,
        }
    } else if health.degraded {
        LedState {
            color: LedColor::AMBER,
            pattern: LedPattern::Solid,
        }
    } else if matches!(mode, ControlMode::Wave) {
        LedState {
            color: LedColor::CYAN,
            pattern: LedPattern::SlowBlink,
        }
    } else if matches!(mode, ControlMode::Fold) {
        LedState {
            color: LedColor::BLUE,
            pattern: LedPattern::Solid,
        }
    } else if matches!(mode, ControlMode::Relax) {
        LedState {
            color: LedColor::BLUE,
            pattern: LedPattern::SlowBlink,
        }
    } else if ramping {
        LedState {
            color: LedColor::GREEN,
            pattern: LedPattern::SlowBlink,
        }
    } else {
        LedState {
            color: LedColor::GREEN,
            pattern: LedPattern::Solid,
        }
    }
}

pub fn led_output_at_ms(state: LedState, now_ms: u64) -> LedColor {
    match state.pattern {
        LedPattern::Solid => state.color,
        LedPattern::SlowBlink => {
            if (now_ms % 1000) < 500 {
                state.color
            } else {
                LedColor::OFF
            }
        }
        LedPattern::FastBlink => {
            if (now_ms % 200) < 100 {
                state.color
            } else {
                LedColor::OFF
            }
        }
    }
}

// ---------------------------------------------------------------------------
// F1 Visor Dual 3x3 WS2812B Eye Matrix Animation Engine (`#![no_std]`)
// ---------------------------------------------------------------------------

pub const VISOR_EYE_LEDS: usize = 9;
pub const VISOR_TOTAL_LEDS: usize = VISOR_EYE_LEDS * 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisorEyePattern {
    BootLoading,
    IdleLookAround,
    ActiveFocus,
    ThreatAlert,
    FaultBlink,
}

#[inline]
fn scale_color(c: LedColor, level: f32) -> LedColor {
    let k = level.clamp(0.0, 1.0);
    LedColor {
        r: ((c.r as f32) * k) as u8,
        g: ((c.g as f32) * k) as u8,
        b: ((c.b as f32) * k) as u8,
    }
}

pub fn compute_visor_pattern(
    health: &HealthReport,
    mode: ControlMode,
    ramping: bool,
    speed_norm: f32,
) -> VisorEyePattern {
    if !health.healthy || health.thermal_latched {
        VisorEyePattern::FaultBlink
    } else if ramping {
        VisorEyePattern::BootLoading
    } else if matches!(mode, ControlMode::Threat) {
        VisorEyePattern::ThreatAlert
    } else if speed_norm >= 0.08 {
        VisorEyePattern::ActiveFocus
    } else {
        VisorEyePattern::IdleLookAround
    }
}

/// Renders left and right 3x3 visor eye matrices (`row*3 + col`) matching the Web Simulator.
pub fn render_visor_eyes_at_ms(
    pattern: VisorEyePattern,
    now_ms: u64,
) -> ([LedColor; VISOR_EYE_LEDS], [LedColor; VISOR_EYE_LEDS]) {
    let mut left = [LedColor::OFF; VISOR_EYE_LEDS];
    let mut right = [LedColor::OFF; VISOR_EYE_LEDS];

    // Smooth triangle breathing wave [0.75..1.0]
    let b_phase = (now_ms % 2600) as f32 / 2600.0;
    let tri = if b_phase < 0.5 { b_phase * 2.0 } else { (1.0 - b_phase) * 2.0 };
    let breath = 0.75 + 0.25 * tri;

    // Natural eye blink every 3600 ms (220 ms closure)
    let blink_ms = now_ms % 3600;
    let blink_close = if blink_ms > 3380 {
        let p = (blink_ms - 3380) as f32 / 220.0;
        if p < 0.5 { p * 2.0 } else { (1.0 - p) * 2.0 }
    } else {
        0.0
    };

    // Idle left/right glance every 4800 ms
    let look_ms = now_ms % 4800;
    let look_col: f32 = if (800..2000).contains(&look_ms) {
        0.2
    } else if (2600..3800).contains(&look_ms) {
        1.8
    } else {
        1.0
    };

    for idx in 0..VISOR_EYE_LEDS {
        let row = idx / 3;
        let col = idx % 3;
        let col_f = col as f32;

        let color = match pattern {
            VisorEyePattern::BootLoading => {
                let sweep = ((now_ms % 1300) as f32 / 1300.0) * 3.4;
                let dist = (col_f - sweep).abs();
                let row_k = if row == 1 { 1.0 } else { 0.55 };
                let lvl = (1.0 - dist * 0.75).max(0.05) * row_k;
                scale_color(LedColor::CYAN, lvl)
            }
            VisorEyePattern::IdleLookAround => {
                let row_open = if row == 1 { 1.0 } else { (1.0 - blink_close * 1.35).max(0.0) };
                let col_focus = (1.0 - (col_f - look_col).abs() * 0.52).max(0.18);
                scale_color(LedColor::CYAN, row_open * col_focus * breath)
            }
            VisorEyePattern::ActiveFocus => {
                let row_open = if row == 1 { 1.0 } else { (1.0 - blink_close * 1.35).max(0.0) };
                let col_focus = (1.0 - (col_f - 1.0).abs() * 0.45).max(0.28);
                scale_color(LedColor::CYAN, row_open * col_focus)
            }
            VisorEyePattern::ThreatAlert => {
                let lvl = if row == 1 { 1.0 } else { 0.65 } * breath;
                scale_color(LedColor::RED, lvl)
            }
            VisorEyePattern::FaultBlink => {
                if (now_ms % 200) < 100 { LedColor::RED } else { LedColor::OFF }
            }
        };
        left[idx] = color;
        right[idx] = color;
    }

    (left, right)
}

/// Encodes left + right 3x3 eye matrices into a 54-byte WS2812B GRB daisy-chain buffer.
pub fn encode_visor_ws2812_grb(
    left: &[LedColor; VISOR_EYE_LEDS],
    right: &[LedColor; VISOR_EYE_LEDS],
) -> [u8; VISOR_TOTAL_LEDS * 3] {
    let mut buf = [0u8; VISOR_TOTAL_LEDS * 3];
    for (i, c) in left.iter().chain(right.iter()).enumerate() {
        buf[i * 3] = c.g;
        buf[i * 3 + 1] = c.r;
        buf[i * 3 + 2] = c.b;
    }
    buf
}

/// Top-lid dual diagnostic LED status codes (`SYS` + `WARN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagStatusCode {
    Ok,
    Booting,
    LinkLost,
    ThermalWarn,
    ServoWarn,
    BatteryLow,
    SensorFault,
    CriticalFault,
}

/// Maps robot health/boot/telemetry state to top-lid dual diagnostic LED status.
pub fn compute_diag_status(health: &HealthReport, booting: bool, comms_lost: bool) -> DiagStatusCode {
    if !health.healthy || health.fallen {
        DiagStatusCode::CriticalFault
    } else if health.thermal_latched {
        DiagStatusCode::ThermalWarn
    } else if health.low_voltage {
        DiagStatusCode::BatteryLow
    } else if health.degraded {
        DiagStatusCode::ServoWarn
    } else if health.sensor_stale {
        DiagStatusCode::SensorFault
    } else if comms_lost {
        DiagStatusCode::LinkLost
    } else if booting {
        DiagStatusCode::Booting
    } else {
        DiagStatusCode::Ok
    }
}

/// Renders the two top-lid diagnostic LEDs `[SYS, WARN]` at `now_ms`.
pub fn render_diag_leds_at_ms(status: DiagStatusCode, now_ms: u32) -> [LedColor; 2] {
    let phase = (now_ms % 2000) as f32 / 2000.0;
    let breath = 0.65 + 0.35 * (phase * core::f32::consts::TAU).sin().abs();
    let fast_on = (now_ms % 400) < 200;
    let slow_on = (now_ms % 1000) < 500;
    let double_pulse = matches!(now_ms % 1200, 0..=140 | 260..=400);

    match status {
        DiagStatusCode::Ok => [scale_color(LedColor::GREEN, breath), LedColor::OFF],
        DiagStatusCode::Booting => [
            if slow_on { LedColor::CYAN } else { scale_color(LedColor::CYAN, 0.25) },
            if !slow_on { LedColor::AMBER } else { LedColor::OFF },
        ],
        DiagStatusCode::LinkLost => [
            if slow_on { LedColor::BLUE } else { scale_color(LedColor::BLUE, 0.25) },
            if slow_on { LedColor::AMBER } else { LedColor::OFF },
        ],
        DiagStatusCode::ThermalWarn => [
            LedColor::GREEN,
            if double_pulse { LedColor::AMBER } else { LedColor::OFF },
        ],
        DiagStatusCode::ServoWarn => [
            LedColor::GREEN,
            if fast_on { LedColor::AMBER } else { LedColor::OFF },
        ],
        DiagStatusCode::BatteryLow => [
            scale_color(LedColor::GREEN, 0.5),
            if slow_on { LedColor::AMBER } else { LedColor::OFF },
        ],
        DiagStatusCode::SensorFault => [
            LedColor::GREEN,
            scale_color(LedColor::AMBER, breath),
        ],
        DiagStatusCode::CriticalFault => [
            if fast_on { LedColor::RED } else { LedColor::OFF },
            if fast_on { LedColor::AMBER } else { LedColor::RED },
        ],
    }
}

/// Encodes `[SYS, WARN]` diagnostic LEDs into a 6-byte WS2812B GRB buffer.
pub fn encode_diag_ws2812_grb(leds: &[LedColor; 2]) -> [u8; 6] {
    [leds[0].g, leds[0].r, leds[0].b, leds[1].g, leds[1].r, leds[1].b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn led_priority_and_blink_phases() {
        let mut h = HealthReport::default();
        h.sensor_stale = false;
        assert_eq!(
            compute_led_state(&h, ControlMode::Walk, false),
            LedState { color: LedColor::GREEN, pattern: LedPattern::Solid }
        );
        assert_eq!(
            compute_led_state(&h, ControlMode::Walk, true),
            LedState { color: LedColor::GREEN, pattern: LedPattern::SlowBlink }
        );
        assert_eq!(
            compute_led_state(&h, ControlMode::Relax, false),
            LedState { color: LedColor::BLUE, pattern: LedPattern::SlowBlink }
        );

        h.degraded = true;
        assert_eq!(
            compute_led_state(&h, ControlMode::Relax, false),
            LedState { color: LedColor::AMBER, pattern: LedPattern::Solid }
        );

        h.healthy = false;
        let fault_st = compute_led_state(&h, ControlMode::Walk, false);
        assert_eq!(fault_st.color, LedColor::RED);
        assert_eq!(fault_st.pattern, LedPattern::FastBlink);
        assert_eq!(led_output_at_ms(fault_st, 50), LedColor::RED);
        assert_eq!(led_output_at_ms(fault_st, 150), LedColor::OFF);
    }

    #[test]
    fn visor_eyes_blink_look_and_ws2812_encoding() {
        let mut h = HealthReport::default();
        h.healthy = true;
        assert_eq!(
            compute_visor_pattern(&h, ControlMode::Stand, true, 0.0),
            VisorEyePattern::BootLoading
        );
        assert_eq!(
            compute_visor_pattern(&h, ControlMode::Stand, false, 0.0),
            VisorEyePattern::IdleLookAround
        );
        assert_eq!(
            compute_visor_pattern(&h, ControlMode::Walk, false, 0.5),
            VisorEyePattern::ActiveFocus
        );
        assert_eq!(
            compute_visor_pattern(&h, ControlMode::Threat, false, 0.0),
            VisorEyePattern::ThreatAlert
        );

        // Idle glance left (t = 1200 ms): left column (col=0) brighter than right column (col=2)
        let (l_left, _) = render_visor_eyes_at_ms(VisorEyePattern::IdleLookAround, 1200);
        assert!(l_left[3].b > l_left[5].b);

        // Blink closure peak (t = 3490 ms): top row (idx=1) dims while middle row (idx=4) stays lit
        let (l_blink, r_blink) = render_visor_eyes_at_ms(VisorEyePattern::IdleLookAround, 3490);
        assert_eq!(l_blink[1].b, 0);
        assert!(l_blink[4].b > 0);

        let grb = encode_visor_ws2812_grb(&l_blink, &r_blink);
        assert_eq!(grb.len(), 54);
        assert_eq!(grb[4 * 3], l_blink[4].g);
        assert_eq!(grb[4 * 3 + 1], l_blink[4].r);
        assert_eq!(grb[4 * 3 + 2], l_blink[4].b);
    }

    #[test]
    fn diag_status_leds_behave_per_fault_class() {
        let mut h = HealthReport::default();
        h.healthy = true;
        h.sensor_stale = false;
        assert_eq!(compute_diag_status(&h, false, false), DiagStatusCode::Ok);
        let ok = render_diag_leds_at_ms(DiagStatusCode::Ok, 500);
        assert!(ok[0].g > 0 && ok[1] == LedColor::OFF);

        assert_eq!(compute_diag_status(&h, false, true), DiagStatusCode::LinkLost);
        let link = render_diag_leds_at_ms(DiagStatusCode::LinkLost, 100);
        assert!(link[0].b > 0 && link[1] == LedColor::AMBER);

        h.degraded = true;
        assert_eq!(compute_diag_status(&h, false, false), DiagStatusCode::ServoWarn);
        let warn_on = render_diag_leds_at_ms(DiagStatusCode::ServoWarn, 100);
        let warn_off = render_diag_leds_at_ms(DiagStatusCode::ServoWarn, 300);
        assert_eq!(warn_on[1], LedColor::AMBER);
        assert_eq!(warn_off[1], LedColor::OFF);

        h.thermal_latched = true;
        assert_eq!(compute_diag_status(&h, false, false), DiagStatusCode::ThermalWarn);
        let th_on = render_diag_leds_at_ms(DiagStatusCode::ThermalWarn, 300);
        let th_off = render_diag_leds_at_ms(DiagStatusCode::ThermalWarn, 600);
        assert_eq!(th_on[1], LedColor::AMBER);
        assert_eq!(th_off[1], LedColor::OFF);

        h.healthy = false;
        assert_eq!(compute_diag_status(&h, false, false), DiagStatusCode::CriticalFault);
        let buf = encode_diag_ws2812_grb(&render_diag_leds_at_ms(DiagStatusCode::CriticalFault, 50));
        assert_eq!(buf.len(), 6);
    }
}
