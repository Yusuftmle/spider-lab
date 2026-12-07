//! Multi-source command authority arbitration + deadman timeout.
//!
//! Priority: `LocalGamepad (3) > OperatorCli (2) > RemoteWs (1) > AutonomousNav (0)`.
//! A higher-priority source preempts immediately; lower-priority sources resume
//! only after the higher source's deadman expires.

use spider_proto::{AuthoritySource, CommandIntent, ControlMode};

#[derive(Debug, Clone, Copy)]
pub struct CommandArbiter {
    deadman_ms: u64,
    active_intent: CommandIntent,
    active_at_ms: u64,
    has_ever_received: bool,
    deadman_tripped: bool,
}

impl CommandArbiter {
    pub const fn new(deadman_ms: u64) -> Self {
        Self {
            deadman_ms,
            active_intent: CommandIntent {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Stand,
                source: AuthoritySource::OperatorCli,
            },
            active_at_ms: 0,
            has_ever_received: false,
            deadman_tripped: false,
        }
    }

    /// Submits a candidate command. Returns `true` if accepted (higher/equal priority or higher expired).
    pub fn submit(&mut self, intent: CommandIntent, now_ms: u64) -> bool {
        if !intent.vx.is_finite() || !intent.vy.is_finite() || !intent.wz.is_finite() {
            return false;
        }
        let active_expired =
            !self.has_ever_received || now_ms.saturating_sub(self.active_at_ms) > self.deadman_ms;
        if active_expired || intent.source >= self.active_intent.source {
            self.active_intent = intent;
            self.active_at_ms = now_ms;
            self.has_ever_received = true;
            self.deadman_tripped = false;
            true
        } else {
            false
        }
    }

    /// Evaluates the effective command at `now_ms`. If deadman expired, zeroes velocity
    /// while preserving `Stand` / `Relax` posture mode.
    pub fn evaluate(&mut self, now_ms: u64) -> (CommandIntent, bool) {
        if !self.has_ever_received {
            return (self.active_intent, false);
        }
        let age = now_ms.saturating_sub(self.active_at_ms);
        if age > self.deadman_ms {
            self.deadman_tripped = true;
            let mut safe = self.active_intent;
            safe.vx = 0.0;
            safe.vy = 0.0;
            safe.wz = 0.0;
            (safe, true)
        } else {
            (self.active_intent, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_authority_preempts_and_deadman_releases() {
        let mut arb = CommandArbiter::new(500);
        let ws = CommandIntent {
            vx: 0.3,
            vy: 0.0,
            wz: 0.0,
            mode: ControlMode::Walk,
            source: AuthoritySource::RemoteWs,
        };
        let gp = CommandIntent {
            vx: -0.2,
            vy: 0.0,
            wz: 0.4,
            mode: ControlMode::Walk,
            source: AuthoritySource::LocalGamepad,
        };

        assert!(arb.submit(ws, 100));
        assert!(arb.submit(gp, 200));
        // Lower priority WS is rejected while Gamepad is alive
        assert!(!arb.submit(ws, 300));
        let (eff, tripped) = arb.evaluate(350);
        assert!(!tripped);
        assert_eq!(eff.source, AuthoritySource::LocalGamepad);

        // After 500ms deadman expires (>700ms), velocity zeroes and WS can take over
        let (eff_dead, tripped_dead) = arb.evaluate(750);
        assert!(tripped_dead);
        assert_eq!(eff_dead.vx, 0.0);
        assert!(arb.submit(ws, 760));
    }
}
