//! Zero-allocation `#![no_std]` binary policy runner (`.spol` v1) supporting Dense + GRU (`rzn`).
//!
//! Matches PyTorch & `packages/web/policy-port/json_mlp.ts` to `< 1e-5` max abs diff:
//! - Normalization: `((obs[i] - mean[i]) * inv_std[i]).clamp(-5.0, 5.0)`
//! - Dense activations: `Linear`, `Elu`, `Relu`, `Tanh`
//! - GRU (`rzn` gate order): `r = sig(ih_r + hh_r)`, `z = sig(ih_z + hh_z)`,
//!   `n = tanh(ih_n + r * hh_n)`, `h_new = (1 - z) * n + z * h`
//! - Action clip: `a.clamp(-action_clip, action_clip)`

use sha2::{Digest, Sha256};

pub const SPOL_MAGIC: [u8; 6] = *b"SPOL\x00\x01";
pub const SPOL_HEADER_LEN: usize = 120;
pub const MAX_OBS_DIM: usize = 256;
pub const MAX_LAYER_WIDTH: usize = 256;
pub const MAX_GRU_HIDDEN: usize = 192;
pub const MAX_LAYERS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    TooShort,
    BadMagic,
    Sha256Mismatch,
    RobotHashMismatch,
    InvalidDimension,
    TooManyLayers,
    WidthExceeded,
    UnsupportedLayerKind(u8),
    UnsupportedActivation(u8),
    NonFinite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Activation {
    Linear = 0,
    Elu = 1,
    Relu = 2,
    Tanh = 3,
}

impl Activation {
    pub fn from_u8(v: u8) -> Result<Self, PolicyError> {
        match v {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Elu),
            2 => Ok(Self::Relu),
            3 => Ok(Self::Tanh),
            other => Err(PolicyError::UnsupportedActivation(other)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum LayerDesc<'a> {
    Dense {
        in_dim: usize,
        out_dim: usize,
        act: Activation,
        w_bytes: &'a [u8],
        b_bytes: &'a [u8],
    },
    Gru {
        in_dim: usize,
        hidden: usize,
        w_ih_bytes: &'a [u8],
        w_hh_bytes: &'a [u8],
        b_ih_bytes: &'a [u8],
        b_hh_bytes: &'a [u8],
    },
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, PolicyError> {
    let s = bytes.get(off..off + 4).ok_or(PolicyError::TooShort)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32, PolicyError> {
    let s = bytes.get(off..off + 4).ok_or(PolicyError::TooShort)?;
    let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
    if !v.is_finite() {
        return Err(PolicyError::NonFinite);
    }
    Ok(v)
}

#[inline]
fn f32_at(bytes: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + libm::expf(-x))
    } else {
        let e = libm::expf(x);
        e / (1.0 + e)
    }
}

pub struct PolicyRunner<'a> {
    obs_dim: usize,
    action_dim: usize,
    action_scale: f32,
    action_clip: f32,
    control_hz: f32,
    name: [u8; 24],
    mean_bytes: &'a [u8],
    inv_std_bytes: &'a [u8],
    layers: [Option<LayerDesc<'a>>; MAX_LAYERS],
    num_layers: usize,
    // Pre-allocated zero-heap scratch buffers
    buf_a: [f32; MAX_LAYER_WIDTH],
    buf_b: [f32; MAX_LAYER_WIDTH],
    gru_hidden: [f32; MAX_GRU_HIDDEN],
    gate_ih: [f32; 3 * MAX_GRU_HIDDEN],
    gate_hh: [f32; 3 * MAX_GRU_HIDDEN],
}

impl<'a> PolicyRunner<'a> {
    pub fn from_spol_bytes(
        bytes: &'a [u8],
        expected_robot_hash: Option<&[u8; 32]>,
    ) -> Result<Self, PolicyError> {
        if bytes.len() < SPOL_HEADER_LEN {
            return Err(PolicyError::TooShort);
        }
        if bytes[0..6] != SPOL_MAGIC {
            return Err(PolicyError::BadMagic);
        }
        let expected_sha = &bytes[8..40];
        let mut hasher = Sha256::new();
        hasher.update(&bytes[72..]);
        let computed = hasher.finalize();
        if computed.as_slice() != expected_sha {
            return Err(PolicyError::Sha256Mismatch);
        }

        if let Some(exp_rh) = expected_robot_hash {
            if &bytes[40..72] != exp_rh.as_slice() {
                return Err(PolicyError::RobotHashMismatch);
            }
        }

        let obs_dim = read_u32_le(bytes, 72)? as usize;
        let action_dim = read_u32_le(bytes, 76)? as usize;
        let action_scale = read_f32_le(bytes, 80)?;
        let action_clip = read_f32_le(bytes, 84)?;
        let control_hz = read_f32_le(bytes, 88)?;
        let num_layers = read_u32_le(bytes, 92)? as usize;

        if obs_dim == 0 || obs_dim > MAX_OBS_DIM || action_dim == 0 || action_dim > MAX_LAYER_WIDTH {
            return Err(PolicyError::InvalidDimension);
        }
        if !action_clip.is_finite() || action_clip <= 0.0 || !control_hz.is_finite() || control_hz <= 0.0 {
            return Err(PolicyError::InvalidDimension);
        }
        if num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(PolicyError::TooManyLayers);
        }

        let mut name = [0u8; 24];
        name.copy_from_slice(&bytes[96..120]);

        let mut off = SPOL_HEADER_LEN;
        let norm_bytes_len = obs_dim * 4;
        let mean_bytes = bytes.get(off..off + norm_bytes_len).ok_or(PolicyError::TooShort)?;
        off += norm_bytes_len;
        let inv_std_bytes = bytes.get(off..off + norm_bytes_len).ok_or(PolicyError::TooShort)?;
        off += norm_bytes_len;

        for i in 0..obs_dim {
            if !f32_at(mean_bytes, i).is_finite() || !f32_at(inv_std_bytes, i).is_finite() {
                return Err(PolicyError::NonFinite);
            }
        }

        let mut layers: [Option<LayerDesc<'a>>; MAX_LAYERS] = [None; MAX_LAYERS];
        let mut expected_in = obs_dim;

        for slot in layers.iter_mut().take(num_layers) {
            let hdr = bytes.get(off..off + 12).ok_or(PolicyError::TooShort)?;
            off += 12;
            let kind = hdr[0];
            let act = Activation::from_u8(hdr[1])?;
            let in_dim = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let out_dim = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;

            if in_dim != expected_in || out_dim == 0 {
                return Err(PolicyError::InvalidDimension);
            }
            if out_dim > MAX_LAYER_WIDTH {
                return Err(PolicyError::WidthExceeded);
            }

            match kind {
                0 => {
                    let w_len = out_dim * in_dim * 4;
                    let b_len = out_dim * 4;
                    let w_bytes = bytes.get(off..off + w_len).ok_or(PolicyError::TooShort)?;
                    off += w_len;
                    let b_bytes = bytes.get(off..off + b_len).ok_or(PolicyError::TooShort)?;
                    off += b_len;
                    *slot = Some(LayerDesc::Dense {
                        in_dim,
                        out_dim,
                        act,
                        w_bytes,
                        b_bytes,
                    });
                }
                1 => {
                    if out_dim > MAX_GRU_HIDDEN {
                        return Err(PolicyError::WidthExceeded);
                    }
                    let three_h = 3 * out_dim;
                    let w_ih_len = three_h * in_dim * 4;
                    let w_hh_len = three_h * out_dim * 4;
                    let b_len = three_h * 4;
                    let w_ih_bytes = bytes.get(off..off + w_ih_len).ok_or(PolicyError::TooShort)?;
                    off += w_ih_len;
                    let w_hh_bytes = bytes.get(off..off + w_hh_len).ok_or(PolicyError::TooShort)?;
                    off += w_hh_len;
                    let b_ih_bytes = bytes.get(off..off + b_len).ok_or(PolicyError::TooShort)?;
                    off += b_len;
                    let b_hh_bytes = bytes.get(off..off + b_len).ok_or(PolicyError::TooShort)?;
                    off += b_len;
                    *slot = Some(LayerDesc::Gru {
                        in_dim,
                        hidden: out_dim,
                        w_ih_bytes,
                        w_hh_bytes,
                        b_ih_bytes,
                        b_hh_bytes,
                    });
                }
                other => return Err(PolicyError::UnsupportedLayerKind(other)),
            }
            expected_in = out_dim;
        }

        if expected_in != action_dim {
            return Err(PolicyError::InvalidDimension);
        }

        Ok(Self {
            obs_dim,
            action_dim,
            action_scale,
            action_clip,
            control_hz,
            name,
            mean_bytes,
            inv_std_bytes,
            layers,
            num_layers,
            buf_a: [0.0; MAX_LAYER_WIDTH],
            buf_b: [0.0; MAX_LAYER_WIDTH],
            gru_hidden: [0.0; MAX_GRU_HIDDEN],
            gate_ih: [0.0; 3 * MAX_GRU_HIDDEN],
            gate_hh: [0.0; 3 * MAX_GRU_HIDDEN],
        })
    }

    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    pub fn action_scale(&self) -> f32 {
        self.action_scale
    }

    pub fn control_hz(&self) -> f32 {
        self.control_hz
    }

    pub fn name_bytes(&self) -> [u8; 24] {
        self.name
    }

    pub fn reset(&mut self) {
        self.gru_hidden.fill(0.0);
    }

    pub fn forward(&mut self, obs: &[f32], out_action: &mut [f32]) -> Result<(), PolicyError> {
        if obs.len() != self.obs_dim || out_action.len() != self.action_dim {
            return Err(PolicyError::InvalidDimension);
        }

        for i in 0..self.obs_dim {
            let x = obs[i];
            if !x.is_finite() {
                return Err(PolicyError::NonFinite);
            }
            let m = f32_at(self.mean_bytes, i);
            let s = f32_at(self.inv_std_bytes, i);
            self.buf_a[i] = ((x - m) * s).clamp(-5.0, 5.0);
        }

        let mut use_a_as_input = true;
        let mut cur_dim = self.obs_dim;

        for l_idx in 0..self.num_layers {
            let layer = self.layers[l_idx].expect("layer exists");
            let (in_slice, out_slice) = if use_a_as_input {
                (&self.buf_a[..cur_dim], &mut self.buf_b[..])
            } else {
                (&self.buf_b[..cur_dim], &mut self.buf_a[..])
            };

            match layer {
                LayerDesc::Dense {
                    in_dim,
                    out_dim,
                    act,
                    w_bytes,
                    b_bytes,
                } => {
                    for i in 0..out_dim {
                        let mut dot = f32_at(b_bytes, i);
                        let row_base = i * in_dim;
                        for (j, &x_j) in in_slice.iter().enumerate() {
                            dot += f32_at(w_bytes, row_base + j) * x_j;
                        }
                        out_slice[i] = match act {
                            Activation::Linear => dot,
                            Activation::Elu => {
                                if dot > 0.0 {
                                    dot
                                } else {
                                    libm::expf(dot) - 1.0
                                }
                            }
                            Activation::Relu => {
                                if dot > 0.0 {
                                    dot
                                } else {
                                    0.0
                                }
                            }
                            Activation::Tanh => libm::tanhf(dot),
                        };
                    }
                    cur_dim = out_dim;
                }
                LayerDesc::Gru {
                    in_dim,
                    hidden,
                    w_ih_bytes,
                    w_hh_bytes,
                    b_ih_bytes,
                    b_hh_bytes,
                } => {
                    let three_h = 3 * hidden;
                    for k in 0..three_h {
                        let mut s_ih = f32_at(b_ih_bytes, k);
                        let ih_base = k * in_dim;
                        for (j, &x_j) in in_slice.iter().enumerate() {
                            s_ih += f32_at(w_ih_bytes, ih_base + j) * x_j;
                        }
                        self.gate_ih[k] = s_ih;

                        let mut s_hh = f32_at(b_hh_bytes, k);
                        let hh_base = k * hidden;
                        for j in 0..hidden {
                            s_hh += f32_at(w_hh_bytes, hh_base + j) * self.gru_hidden[j];
                        }
                        self.gate_hh[k] = s_hh;
                    }

                    for i in 0..hidden {
                        let r = sigmoid(self.gate_ih[i] + self.gate_hh[i]);
                        let z = sigmoid(self.gate_ih[hidden + i] + self.gate_hh[hidden + i]);
                        let n = libm::tanhf(
                            self.gate_ih[2 * hidden + i] + r * self.gate_hh[2 * hidden + i],
                        );
                        let h_new = (1.0 - z) * n + z * self.gru_hidden[i];
                        self.gru_hidden[i] = h_new;
                        out_slice[i] = h_new;
                    }
                    cur_dim = hidden;
                }
            }
            use_a_as_input = !use_a_as_input;
        }

        let final_buf = if use_a_as_input {
            &self.buf_a[..self.action_dim]
        } else {
            &self.buf_b[..self.action_dim]
        };
        for i in 0..self.action_dim {
            let a = final_buf[i];
            if !a.is_finite() {
                return Err(PolicyError::NonFinite);
            }
            out_action[i] = a.clamp(-self.action_clip, self.action_clip);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    fn build_test_spol(
        obs_dim: u32,
        action_dim: u32,
        layers: &[(u8, u8, u32, u32, &[f32])],
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&obs_dim.to_le_bytes());
        payload.extend_from_slice(&action_dim.to_le_bytes());
        payload.extend_from_slice(&0.75_f32.to_le_bytes());
        payload.extend_from_slice(&1.0_f32.to_le_bytes());
        payload.extend_from_slice(&50.0_f32.to_le_bytes());
        payload.extend_from_slice(&(layers.len() as u32).to_le_bytes());
        let mut name = [0u8; 24];
        name[..4].copy_from_slice(b"test");
        payload.extend_from_slice(&name);
        for _ in 0..obs_dim {
            payload.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        for _ in 0..obs_dim {
            payload.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        for &(kind, act, in_d, out_d, floats) in layers {
            payload.push(kind);
            payload.push(act);
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&in_d.to_le_bytes());
            payload.extend_from_slice(&out_d.to_le_bytes());
            for &f in floats {
                payload.extend_from_slice(&f.to_le_bytes());
            }
        }
        let mut hasher = Sha256::new();
        hasher.update(&payload);
        let sha = hasher.finalize();

        let mut out = Vec::new();
        out.extend_from_slice(&SPOL_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&sha);
        out.extend_from_slice(&[0u8; 32]);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn spol_rejects_tampered_bytes_and_computes_elu() {
        // Dense: 2 -> 2 (ELU), w=[[2,0],[-1,0]], b=[0,0]
        let mut spol = build_test_spol(2, 2, &[(0, 1, 2, 2, &[2.0, 0.0, -1.0, 0.0, 0.0, 0.0])]);
        let mut runner = PolicyRunner::from_spol_bytes(&spol, None).unwrap();
        let mut act = [0.0f32; 2];
        runner.forward(&[1.0, 0.0], &mut act).unwrap();
        assert!((act[0] - 1.0).abs() < 1e-6); // clipped 2.0 -> 1.0
        assert!((act[1] - (libm::expf(-1.0) - 1.0)).abs() < 1e-6);

        // Tamper one payload byte -> must fail Sha256Mismatch
        let last = spol.len() - 1;
        spol[last] ^= 0x01;
        assert_eq!(
            PolicyRunner::from_spol_bytes(&spol, None).err(),
            Some(PolicyError::Sha256Mismatch)
        );
    }
}
