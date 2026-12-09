//! `#![no_std]` zero-heap multi-skill `PolicyBank` for plug-and-play RL skills.
//!
//! Adding a new RL skill (`Prowl`, `Threat`, `Climb`) only requires packing its `.spol`
//! and calling `bank.register(SkillSlot::Prowl, runner)`.

use spider_proto::ControlMode;

use crate::policy::PolicyRunner;

pub const MAX_SKILL_SLOTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum SkillSlot {
    Walk = 0,
    Prowl = 1,
    Threat = 2,
    Climb = 3,
}

impl SkillSlot {
    pub const fn from_control_mode(mode: ControlMode) -> Option<Self> {
        match mode {
            ControlMode::Walk => Some(Self::Walk),
            ControlMode::Prowl => Some(Self::Prowl),
            ControlMode::Threat => Some(Self::Threat),
            ControlMode::Climb => Some(Self::Climb),
            ControlMode::Stand | ControlMode::Relax | ControlMode::Wave | ControlMode::Fold => None,
        }
    }
}

pub struct PolicyBank<'a> {
    slots: [Option<PolicyRunner<'a>>; MAX_SKILL_SLOTS],
    active_slot: Option<SkillSlot>,
}

impl<'a> Default for PolicyBank<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> PolicyBank<'a> {
    pub const fn new() -> Self {
        Self {
            slots: [None, None, None, None],
            active_slot: None,
        }
    }

    pub fn register(&mut self, slot: SkillSlot, mut runner: PolicyRunner<'a>) {
        runner.reset();
        self.slots[slot as usize] = Some(runner);
    }

    pub fn has_any(&self) -> bool {
        self.slots.iter().any(|s| s.is_some())
    }

    pub fn reset_all(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            s.reset();
        }
    }

    pub fn active_name_bytes(&self) -> [u8; 24] {
        if let Some(slot) = self.active_slot {
            if let Some(r) = &self.slots[slot as usize] {
                return r.name_bytes();
            }
        }
        for r in self.slots.iter().flatten() {
            return r.name_bytes();
        }
        [
            b'n', b'o', b'n', b'e', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]
    }

    /// Selects the skill for `mode` (falling back to `SkillSlot::Walk` if unregistered).
    /// Automatically calls `reset()` when switching between slots.
    pub fn select_for_mode(&mut self, mode: ControlMode) -> Option<&mut PolicyRunner<'a>> {
        let req = SkillSlot::from_control_mode(mode)?;
        let resolved = if self.slots[req as usize].is_some() {
            req
        } else if self.slots[SkillSlot::Walk as usize].is_some() {
            SkillSlot::Walk
        } else {
            return None;
        };

        if self.active_slot != Some(resolved) {
            if let Some(r) = &mut self.slots[resolved as usize] {
                r.reset();
            }
            self.active_slot = Some(resolved);
        }
        self.slots[resolved as usize].as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use sha2::{Digest, Sha256};
    use std::vec::Vec;

    fn dummy_spol(name: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&2u32.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        payload.extend_from_slice(&0.5_f32.to_le_bytes());
        payload.extend_from_slice(&1.0_f32.to_le_bytes());
        payload.extend_from_slice(&50.0_f32.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes());
        let mut n = [0u8; 24];
        let c = name.len().min(24);
        n[..c].copy_from_slice(&name[..c]);
        payload.extend_from_slice(&n);
        for _ in 0..2 {
            payload.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        for _ in 0..2 {
            payload.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        payload.push(0);
        payload.push(0);
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        for f in [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0] {
            payload.extend_from_slice(&f.to_le_bytes());
        }
        let mut h = Sha256::new();
        h.update(&payload);
        let mut out = Vec::new();
        out.extend_from_slice(&crate::policy::SPOL_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&h.finalize());
        out.extend_from_slice(&[0u8; 32]);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn policy_bank_switches_skills_and_falls_back_to_walk() {
        let walk_b = dummy_spol(b"walk");
        let prowl_b = dummy_spol(b"prowl");
        let mut bank = PolicyBank::new();
        bank.register(SkillSlot::Walk, PolicyRunner::from_spol_bytes(&walk_b, None).unwrap());
        bank.register(SkillSlot::Prowl, PolicyRunner::from_spol_bytes(&prowl_b, None).unwrap());

        assert!(bank.select_for_mode(ControlMode::Stand).is_none());
        let r_prowl = bank.select_for_mode(ControlMode::Prowl).unwrap();
        assert_eq!(&r_prowl.name_bytes()[..5], b"prowl");

        // Unregistered Climb safely falls back to Walk
        let r_fb = bank.select_for_mode(ControlMode::Climb).unwrap();
        assert_eq!(&r_fb.name_bytes()[..4], b"walk");
    }
}
