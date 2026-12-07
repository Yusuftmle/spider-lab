//! `#![no_std]` zero-heap flight recorder (`BlackboxRing`) and rate-limited `EventRing`.

use spider_proto::{BlackboxSample, ControlMode, EventKind, EventRecord, LogLevel, NUM_DOF};

pub struct EventRing<const N: usize> {
    buf: [EventRecord; N],
    head: usize,
    len: usize,
    seq: u32,
    dropped: u32,
    rate_limit_ms: u64,
}

impl<const N: usize> EventRing<N> {
    pub const fn new(rate_limit_ms: u64) -> Self {
        let empty = EventRecord {
            seq: 0,
            t_ms: 0,
            level: LogLevel::Info,
            kind: EventKind::Boot,
            detail_code: 0,
            suppressed: 0,
        };
        Self {
            buf: [empty; N],
            head: 0,
            len: 0,
            seq: 0,
            dropped: 0,
            rate_limit_ms,
        }
    }

    /// Records an event. Deduplicates identical `EventKind` within `rate_limit_ms`
    /// by incrementing `suppressed` on the latest matching record so fault storms
    /// never evict the original root cause.
    pub fn record(&mut self, t_ms: u64, level: LogLevel, kind: EventKind, detail_code: u16) {
        if N == 0 {
            return;
        }
        // Scan existing entries backwards for rate-limited duplicate
        for offset in 0..self.len {
            let idx = (self.head + N - 1 - offset) % N;
            if self.buf[idx].kind == kind && self.buf[idx].detail_code == detail_code {
                if t_ms.saturating_sub(self.buf[idx].t_ms) < self.rate_limit_ms {
                    self.buf[idx].suppressed = self.buf[idx].suppressed.saturating_add(1);
                    return;
                }
                break;
            }
        }

        self.seq = self.seq.wrapping_add(1);
        if self.len == N {
            self.dropped = self.dropped.saturating_add(1);
        } else {
            self.len += 1;
        }
        self.buf[self.head] = EventRecord {
            seq: self.seq,
            t_ms,
            level,
            kind,
            detail_code,
            suppressed: 0,
        };
        self.head = (self.head + 1) % N;
    }

    pub fn dropped(&self) -> u32 {
        self.dropped
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn copy_ordered(&self, out: &mut [EventRecord]) -> usize {
        let count = self.len.min(out.len());
        let start = (self.head + N - self.len) % N;
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            *dst = self.buf[(start + i) % N];
        }
        count
    }
}

pub struct BlackboxRing<const N: usize> {
    buf: [BlackboxSample; N],
    head: usize,
    len: usize,
    dropped_frames: u32,
    frozen: bool,
}

impl<const N: usize> BlackboxRing<N> {
    pub const fn new() -> Self {
        let empty = BlackboxSample {
            seq: 0,
            t_ms: 0,
            bus_voltage_v: 0.0,
            hottest_servo_c: 0.0,
            mode: ControlMode::Stand,
            fallen: false,
            degraded: false,
            joint_pos: [0.0; NUM_DOF],
            joint_targets: [0.0; NUM_DOF],
        };
        Self {
            buf: [empty; N],
            head: 0,
            len: 0,
            dropped_frames: 0,
            frozen: false,
        }
    }

    pub fn push(&mut self, sample: BlackboxSample) {
        if N == 0 || self.frozen {
            return;
        }
        if self.len == N {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        } else {
            self.len += 1;
        }
        self.buf[self.head] = sample;
        self.head = (self.head + 1) % N;
    }

    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    pub fn unfreeze(&mut self) {
        self.frozen = false;
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub fn dropped_frames(&self) -> u32 {
        self.dropped_frames
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn copy_ordered(&self, out: &mut [BlackboxSample]) -> usize {
        let count = self.len.min(out.len());
        let start = (self.head + N - self.len) % N;
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            *dst = self.buf[(start + i) % N];
        }
        count
    }
}

impl<const N: usize> Default for BlackboxRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_ring_rate_limits_fault_storm_without_evicting_root_cause() {
        let mut ring: EventRing<8> = EventRing::new(5000);
        ring.record(100, LogLevel::Info, EventKind::Boot, 1);
        for i in 0..200u64 {
            ring.record(200 + i * 20, LogLevel::Error, EventKind::BusError, 7);
        }
        let mut out = [EventRecord {
            seq: 0,
            t_ms: 0,
            level: LogLevel::Info,
            kind: EventKind::Boot,
            detail_code: 0,
            suppressed: 0,
        }; 8];
        let n = ring.copy_ordered(&mut out);
        assert_eq!(n, 2); // Boot + 1 deduplicated BusError
        assert_eq!(out[0].kind, EventKind::Boot);
        assert_eq!(out[1].kind, EventKind::BusError);
        assert_eq!(out[1].suppressed, 199);
        assert_eq!(ring.dropped(), 0);
    }

    #[test]
    fn blackbox_ring_drops_oldest_and_freezes_on_incident() {
        let mut bb: BlackboxRing<250> = BlackboxRing::new();
        for seq in 1..=300u32 {
            bb.push(BlackboxSample {
                seq,
                t_ms: (seq as u64) * 20,
                bus_voltage_v: 12.0,
                hottest_servo_c: 35.0,
                mode: ControlMode::Walk,
                fallen: false,
                degraded: false,
                joint_pos: [0.0; NUM_DOF],
                joint_targets: [0.0; NUM_DOF],
            });
        }
        assert_eq!(bb.len(), 250);
        assert_eq!(bb.dropped_frames(), 50);

        bb.freeze();
        bb.push(BlackboxSample {
            seq: 999,
            t_ms: 9999,
            bus_voltage_v: 0.0,
            hottest_servo_c: 99.0,
            mode: ControlMode::Relax,
            fallen: true,
            degraded: true,
            joint_pos: [0.0; NUM_DOF],
            joint_targets: [0.0; NUM_DOF],
        });
        let mut out = [BlackboxSample {
            seq: 0,
            t_ms: 0,
            bus_voltage_v: 0.0,
            hottest_servo_c: 0.0,
            mode: ControlMode::Stand,
            fallen: false,
            degraded: false,
            joint_pos: [0.0; NUM_DOF],
            joint_targets: [0.0; NUM_DOF],
        }; 250];
        let n = bb.copy_ordered(&mut out);
        assert_eq!(n, 250);
        assert_eq!(out[0].seq, 51);
        assert_eq!(out[249].seq, 300);
    }
}
