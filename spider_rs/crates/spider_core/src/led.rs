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
}
