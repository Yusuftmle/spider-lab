//! Pure-Rust JSON-MLP PolicyRunner matching ADR-0003 Golden Parity (< 1e-5) + optional `--features onnx`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error("reading policy {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("parsing policy JSON: {0}")]
    Parse(String),
    #[error("robot_hash mismatch! artifact={got}, expected={expected}")]
    RobotHashMismatch { expected: String, got: String },
    #[error("weights_sha256 mismatch! artifact={got}, expected={expected}")]
    WeightsHashMismatch { expected: String, got: String },
    #[error("missing weights key: {0}")]
    MissingWeight(String),
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("non-finite observation or weight detected")]
    NonFinite,
}

fn format_python_float(v: f64, out: &mut String) -> Result<(), String> {
    if !v.is_finite() {
        return Err("non-finite float cannot be serialized to strict JSON".into());
    }
    if v.is_sign_negative() {
        out.push('-');
    }
    let abs_v = v.abs();
    if abs_v == 0.0 {
        out.push_str("0.0");
        return Ok(());
    }
    let sci = format!("{abs_v:e}");
    let (mantissa, exp_str) = sci
        .split_once('e')
        .ok_or_else(|| format!("unexpected scientific float format: {sci}"))?;
    let exp: i32 = exp_str
        .parse()
        .map_err(|e| format!("exponent parse error for {sci}: {e}"))?;
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    let decpt = exp + 1;
    if decpt <= -4 || decpt > 16 {
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let exp_abs = exp.unsigned_abs();
        if digits.len() == 1 {
            let _ = write!(out, "{digits}e{exp_sign}{exp_abs:02}");
        } else {
            let (first, rest) = digits.split_at(1);
            let _ = write!(out, "{first}.{rest}e{exp_sign}{exp_abs:02}");
        }
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if (decpt as usize) < digits.len() {
        let (int_part, frac_part) = digits.split_at(decpt as usize);
        out.push_str(int_part);
        out.push('.');
        out.push_str(frac_part);
    } else {
        out.push_str(&digits);
        for _ in 0..((decpt as usize) - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    }
    Ok(())
}

fn write_python_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7e => out.push(c),
            c => {
                let code = c as u32;
                if code <= 0xffff {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let n = code - 0x10000;
                    let hi = 0xd800 + (n >> 10);
                    let lo = 0xdc00 + (n & 0x3ff);
                    let _ = write!(out, "\\u{hi:04x}\\u{lo:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn write_canonical_python_json(value: &serde_json::Value, out: &mut String) -> Result<(), String> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                let _ = write!(out, "{u}");
            } else if let Some(i) = n.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(f) = n.as_f64() {
                format_python_float(f, out)?;
            } else {
                return Err(format!("unsupported JSON number: {n}"));
            }
        }
        serde_json::Value::String(s) => write_python_json_string(s, out),
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_python_json(item, out)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            for (idx, k) in keys.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_python_json_string(k, out);
                out.push(':');
                let v = map.get(*k).expect("key exists in map");
                write_canonical_python_json(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serializes `value` identically to Python `json.dumps(value, sort_keys=True, separators=(",", ":"))`.
pub fn to_canonical_python_json(value: &serde_json::Value) -> Result<String, String> {
    let mut out = String::new();
    write_canonical_python_json(value, &mut out)?;
    Ok(out)
}

/// Computes `sha256:<hex>` matching Python `packages.core.validator.compute_dict_sha256`.
pub fn canonical_json_sha256(value: &serde_json::Value) -> Result<String, String> {
    let serialized = to_canonical_python_json(value)?;
    let mut hasher = Sha256::new();
    hasher.update(serialized.as_bytes());
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

#[derive(Debug, Clone, Deserialize)]
pub struct ObsTermSpec {
    pub term: String,
    pub dim: usize,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub clip: Option<f64>,
    #[serde(default)]
    pub real_sensor: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ActionSpec {
    #[serde(rename = "type")]
    pub kind: String,
    pub scale: f64,
    pub clip: f64,
    pub dim: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NormalizerSpec {
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
    #[serde(default = "default_eps")]
    pub eps: f64,
}

fn default_eps() -> f64 {
    1e-8
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyControlSpec {
    pub physics_dt: f64,
    pub decimation: usize,
}

impl PolicyControlSpec {
    pub fn policy_hz(&self) -> f64 {
        1.0 / (self.physics_dt * (self.decimation as f64))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LayerSpec {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub units: Option<usize>,
    pub in_dim: Option<usize>,
    pub out_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub act: String,
}

fn default_act() -> String {
    "linear".to_owned()
}

#[derive(Debug, Clone, Deserialize)]
pub struct NetworkSpec {
    pub layers: Vec<LayerSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyManifest {
    pub schema_version: u32,
    pub robot: String,
    pub robot_hash: String,
    pub obs_spec: Vec<ObsTermSpec>,
    pub action_spec: ActionSpec,
    pub normalizer: NormalizerSpec,
    pub control: PolicyControlSpec,
    pub network: NetworkSpec,
    pub weights_sha256: String,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub slot: Option<String>,
    #[serde(default)]
    pub duration_s: Option<f64>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyArtifact {
    pub manifest: PolicyManifest,
    pub weights: BTreeMap<String, serde_json::Value>,
}

impl PolicyArtifact {
    pub fn from_file(path: &Path) -> Result<Self, PolicyError> {
        let raw = std::fs::read_to_string(path).map_err(|source| PolicyError::Io {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|e| PolicyError::Parse(e.to_string()))
    }

    pub fn obs_len(&self) -> usize {
        self.manifest.obs_spec.iter().map(|t| t.dim).sum()
    }

    pub fn action_len(&self) -> usize {
        self.manifest.action_spec.dim
    }

    pub fn verify_weights_hash(&self) -> Result<(), PolicyError> {
        let mut weights_map = serde_json::Map::new();
        for (k, v) in &self.weights {
            weights_map.insert(k.clone(), v.clone());
        }
        let computed = canonical_json_sha256(&serde_json::Value::Object(weights_map))
            .map_err(|e| PolicyError::Parse(format!("canonical weights hash error: {e}")))?;
        if self.manifest.weights_sha256 != computed {
            return Err(PolicyError::WeightsHashMismatch {
                expected: computed,
                got: self.manifest.weights_sha256.clone(),
            });
        }
        Ok(())
    }

    pub fn validate(&self, expected_robot_hash: &str) -> Result<(), PolicyError> {
        if self.manifest.robot_hash != expected_robot_hash {
            return Err(PolicyError::RobotHashMismatch {
                expected: expected_robot_hash.to_owned(),
                got: self.manifest.robot_hash.clone(),
            });
        }
        self.verify_weights_hash()?;
        if self.manifest.obs_spec.is_empty() {
            return Err(PolicyError::Parse("obs_spec cannot be empty".into()));
        }
        if !self.manifest.action_spec.clip.is_finite() || self.manifest.action_spec.clip <= 0.0 {
            return Err(PolicyError::Parse("action_spec.clip must be finite and > 0".into()));
        }
        if !self.manifest.action_spec.scale.is_finite() {
            return Err(PolicyError::Parse("action_spec.scale must be finite".into()));
        }
        if !self.manifest.normalizer.eps.is_finite() || self.manifest.normalizer.eps < 0.0 {
            return Err(PolicyError::Parse("normalizer.eps must be finite and >= 0".into()));
        }
        let obs_len = self.obs_len();
        if self.manifest.normalizer.mean.len() != obs_len {
            return Err(PolicyError::DimensionMismatch {
                expected: obs_len,
                got: self.manifest.normalizer.mean.len(),
            });
        }
        if self.manifest.normalizer.var.len() != obs_len {
            return Err(PolicyError::DimensionMismatch {
                expected: obs_len,
                got: self.manifest.normalizer.var.len(),
            });
        }
        if self.manifest.normalizer.mean.iter().any(|v| !v.is_finite())
            || self
                .manifest
                .normalizer
                .var
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(PolicyError::NonFinite);
        }
        Ok(())
    }
}

pub trait PolicyRunner: Send {
    fn obs_len(&self) -> usize;
    fn action_len(&self) -> usize;
    fn action_scale(&self) -> f64;
    fn forward(&mut self, obs: &[f32]) -> Result<Vec<f32>, PolicyError>;
    fn reset(&mut self);
}

#[derive(Debug, Clone)]
struct CompiledLayer {
    w: Vec<Vec<f64>>,
    b: Vec<f64>,
    act: String,
}

#[derive(Debug, Clone)]
pub struct JsonMlpRunner {
    obs_dim: usize,
    action_dim: usize,
    action_scale_val: f64,
    action_clip: f64,
    mean: Vec<f64>,
    inv_std: Vec<f64>,
    layers: Vec<CompiledLayer>,
}

impl JsonMlpRunner {
    pub fn from_artifact(
        artifact: &PolicyArtifact,
        expected_robot_hash: Option<&str>,
    ) -> Result<Self, PolicyError> {
        if let Some(expected) = expected_robot_hash {
            artifact.validate(expected)?;
        }
        let obs_dim = artifact.obs_len();
        let action_dim = artifact.action_len();
        let eps = artifact.manifest.normalizer.eps;
        let mean = artifact.manifest.normalizer.mean.clone();
        let inv_std: Vec<f64> = artifact
            .manifest
            .normalizer
            .var
            .iter()
            .map(|&v| 1.0 / (v + eps).sqrt())
            .collect();

        let mut layers = Vec::with_capacity(artifact.manifest.network.layers.len());
        let mut expected_in = obs_dim;

        for (idx, lspec) in artifact.manifest.network.layers.iter().enumerate() {
            let w_key = format!("layer_{idx}_w");
            let b_key = format!("layer_{idx}_b");
            let w_val = artifact
                .weights
                .get(&w_key)
                .ok_or_else(|| PolicyError::MissingWeight(w_key.clone()))?;
            let b_val = artifact
                .weights
                .get(&b_key)
                .ok_or_else(|| PolicyError::MissingWeight(b_key.clone()))?;

            let w: Vec<Vec<f64>> = serde_json::from_value(w_val.clone())
                .map_err(|e| PolicyError::Parse(format!("{w_key}: {e}")))?;
            let b: Vec<f64> = serde_json::from_value(b_val.clone())
                .map_err(|e| PolicyError::Parse(format!("{b_key}: {e}")))?;

            if w.len() != b.len() {
                return Err(PolicyError::DimensionMismatch {
                    expected: b.len(),
                    got: w.len(),
                });
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(PolicyError::NonFinite);
            }
            for row in &w {
                if row.len() != expected_in {
                    return Err(PolicyError::DimensionMismatch {
                        expected: expected_in,
                        got: row.len(),
                    });
                }
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(PolicyError::NonFinite);
                }
            }
            let act = lspec.act.to_lowercase();
            match act.as_str() {
                "elu" | "relu" | "tanh" | "linear" | "identity" => {}
                _ => {
                    return Err(PolicyError::Parse(format!(
                        "unsupported activation '{act}' in layer {idx}"
                    )));
                }
            }
            expected_in = b.len();
            layers.push(CompiledLayer { w, b, act });
        }

        if expected_in != action_dim {
            return Err(PolicyError::DimensionMismatch {
                expected: action_dim,
                got: expected_in,
            });
        }

        Ok(Self {
            obs_dim,
            action_dim,
            action_scale_val: artifact.manifest.action_spec.scale,
            action_clip: artifact.manifest.action_spec.clip,
            mean,
            inv_std,
            layers,
        })
    }

    pub fn normalize(&self, obs: &[f32]) -> Result<Vec<f64>, PolicyError> {
        if obs.len() != self.obs_dim {
            return Err(PolicyError::DimensionMismatch {
                expected: self.obs_dim,
                got: obs.len(),
            });
        }
        let mut out = Vec::with_capacity(self.obs_dim);
        for i in 0..self.obs_dim {
            let x = obs[i] as f64;
            if !x.is_finite() {
                return Err(PolicyError::NonFinite);
            }
            let m = self.mean.get(i).copied().unwrap_or(0.0);
            let s = self.inv_std.get(i).copied().unwrap_or(1.0);
            out.push(((x - m) * s).clamp(-5.0, 5.0));
        }
        Ok(out)
    }
}

impl PolicyRunner for JsonMlpRunner {
    fn obs_len(&self) -> usize {
        self.obs_dim
    }

    fn action_len(&self) -> usize {
        self.action_dim
    }

    fn action_scale(&self) -> f64 {
        self.action_scale_val
    }

    fn forward(&mut self, obs: &[f32]) -> Result<Vec<f32>, PolicyError> {
        let mut current = self.normalize(obs)?;
        for layer in &self.layers {
            let mut next = Vec::with_capacity(layer.b.len());
            for (i, row) in layer.w.iter().enumerate() {
                let mut dot = layer.b[i];
                for (j, &w_ij) in row.iter().enumerate() {
                    dot += w_ij * current[j];
                }
                let val = match layer.act.as_str() {
                    "elu" => {
                        if dot > 0.0 {
                            dot
                        } else {
                            dot.exp_m1()
                        }
                    }
                    "relu" => dot.max(0.0),
                    "tanh" => dot.tanh(),
                    _ => dot,
                };
                next.push(val);
            }
            current = next;
        }
        Ok(current
            .into_iter()
            .map(|a| (a.clamp(-self.action_clip, self.action_clip)) as f32)
            .collect())
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_mlp_runner_rejects_hash_mismatch() {
        let art: PolicyArtifact = serde_json::from_value(json!({
            "manifest": {
                "schema_version": 1,
                "robot": "test_bot",
                "robot_hash": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "obs_spec": [{"term": "base_ang_vel", "dim": 3}],
                "action_spec": {"type": "pd_target_offset", "scale": 0.35, "clip": 1.0, "dim": 2},
                "normalizer": {"mean": [0.0, 0.0, 0.0], "var": [1.0, 1.0, 1.0], "eps": 1e-8},
                "control": {"physics_dt": 0.005, "decimation": 4},
                "network": {"layers": [{"type": "dense", "units": 2, "act": "linear"}]},
                "weights_sha256": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
            },
            "weights": {
                "layer_0_w": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "layer_0_b": [0.0, 0.0]
            }
        }))
        .unwrap();

        let err = JsonMlpRunner::from_artifact(
            &art,
            Some("sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"),
        )
        .unwrap_err();
        assert!(matches!(err, PolicyError::RobotHashMismatch { .. }));
    }

    #[test]
    fn json_mlp_elu_and_clip_match_reference() {
        let art: PolicyArtifact = serde_json::from_value(json!({
            "manifest": {
                "schema_version": 1,
                "robot": "test_bot",
                "robot_hash": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "obs_spec": [{"term": "base_ang_vel", "dim": 3}],
                "action_spec": {"type": "pd_target_offset", "scale": 0.5, "clip": 1.0, "dim": 2},
                "normalizer": {"mean": [0.0, 0.0, 0.0], "var": [1.0, 1.0, 1.0], "eps": 1e-8},
                "control": {"physics_dt": 0.005, "decimation": 4},
                "network": {"layers": [
                    {"type": "dense", "units": 2, "act": "elu"},
                    {"type": "dense", "units": 2, "act": "linear"}
                ]},
                "weights_sha256": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
            },
            "weights": {
                "layer_0_w": [[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
                "layer_0_b": [0.0, 0.0],
                "layer_1_w": [[1.0, 0.0], [0.0, 1.0]],
                "layer_1_b": [0.0, 0.0]
            }
        }))
        .unwrap();

        let mut runner = JsonMlpRunner::from_artifact(&art, None).unwrap();
        let out = runner.forward(&[1.0, 0.0, 0.0]).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-6); // clipped from 2.0 -> 1.0
        let expected_elu_neg1 = (-1.0_f64).exp_m1() as f32;
        assert!((out[1] - expected_elu_neg1).abs() < 1e-6);
    }

    #[test]
    fn json_mlp_rejects_unknown_activation_and_invalid_clip() {
        let bad_act: PolicyArtifact = serde_json::from_value(json!({
            "manifest": {
                "schema_version": 1,
                "robot": "test_bot",
                "robot_hash": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "obs_spec": [{"term": "base_ang_vel", "dim": 3}],
                "action_spec": {"type": "pd_target_offset", "scale": 0.5, "clip": 1.0, "dim": 2},
                "normalizer": {"mean": [0.0, 0.0, 0.0], "var": [1.0, 1.0, 1.0], "eps": 1e-8},
                "control": {"physics_dt": 0.005, "decimation": 4},
                "network": {"layers": [{"type": "dense", "units": 2, "act": "swish"}]},
                "weights_sha256": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
            },
            "weights": {
                "layer_0_w": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "layer_0_b": [0.0, 0.0]
            }
        }))
        .unwrap();
        assert!(matches!(
            JsonMlpRunner::from_artifact(&bad_act, None),
            Err(PolicyError::Parse(_))
        ));
    }

    #[test]
    fn canonical_json_matches_python_float_and_escape_rules() {
        let val = json!({
            "z": 1,
            "a": [0.0, -0.0, 50.0, 1e-4, 9.999999999999999e-5, 1e-5, 4.746147780343435e-9, 1e15, 1e16, 1.5e16],
            "m": "a\x7fbü"
        });
        let canon = to_canonical_python_json(&val).unwrap();
        assert_eq!(
            canon,
            r#"{"a":[0.0,-0.0,50.0,0.0001,9.999999999999999e-05,1e-05,4.746147780343435e-09,1000000000000000.0,1e+16,1.5e+16],"m":"a\u007fb\u00fc","z":1}"#
        );
    }

    #[test]
    fn policy_validate_rejects_tampered_weights() {
        let weights_val = json!({
            "layer_0_w": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "layer_0_b": [0.0, 0.0]
        });
        let good_w_sha = canonical_json_sha256(&weights_val).unwrap();
        let robot_hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
        let mut art: PolicyArtifact = serde_json::from_value(json!({
            "manifest": {
                "schema_version": 1,
                "robot": "test_bot",
                "robot_hash": robot_hash,
                "obs_spec": [{"term": "base_ang_vel", "dim": 3}],
                "action_spec": {"type": "pd_target_offset", "scale": 0.5, "clip": 1.0, "dim": 2},
                "normalizer": {"mean": [0.0, 0.0, 0.0], "var": [1.0, 1.0, 1.0], "eps": 1e-8},
                "control": {"physics_dt": 0.005, "decimation": 4},
                "network": {"layers": [{"type": "dense", "units": 2, "act": "linear"}]},
                "weights_sha256": good_w_sha
            },
            "weights": weights_val
        }))
        .unwrap();

        art.validate(robot_hash).unwrap();
        art.weights.insert("layer_0_b".into(), json!([0.5, 0.0]));
        let err = art.validate(robot_hash).unwrap_err();
        assert!(matches!(err, PolicyError::WeightsHashMismatch { .. }));
    }
}
