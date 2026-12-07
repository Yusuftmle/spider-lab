use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command as StdCommand, ExitCode};

use clap::{Parser, Subcommand};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use spider_core::PolicyRunner;
use spider_core::policy::{Activation, SPOL_MAGIC};

#[derive(Parser, Debug)]
#[command(name = "xtask", about = "Spider-Lab Rust workspace tooling")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Convert a policy JSON artifact (Dense or GRU) into compact .spol binary
    PackPolicy {
        #[arg(long = "in")]
        input: PathBuf,
        #[arg(long = "out")]
        output: PathBuf,
        #[arg(long)]
        name: Option<String>,
    },
    /// Verify < 1e-5 parity between .spol PolicyRunner and Python/PyTorch reference outputs
    ParityCheck {
        #[arg(long)]
        spol: PathBuf,
        #[arg(long)]
        ref_json: PathBuf,
    },
    /// Run cargo test and clippy across the host workspace
    Check,
}

#[derive(Deserialize)]
struct ObsTerm {
    dim: usize,
}

#[derive(Deserialize)]
struct ActionSpec {
    scale: f32,
    clip: f32,
    dim: usize,
}

#[derive(Deserialize)]
struct NormalizerSpec {
    mean: Vec<f32>,
    var: Vec<f32>,
    #[serde(default = "default_eps")]
    eps: f32,
}

fn default_eps() -> f32 {
    1e-8
}

#[derive(Deserialize)]
struct ControlSpec {
    physics_dt: f32,
    decimation: usize,
}

#[derive(Deserialize)]
struct LayerSpec {
    #[serde(rename = "type", default = "default_dense")]
    kind: String,
    #[serde(default = "default_linear")]
    act: String,
}

fn default_dense() -> String {
    "dense".to_owned()
}
fn default_linear() -> String {
    "linear".to_owned()
}

#[derive(Deserialize)]
struct NetworkSpec {
    layers: Vec<LayerSpec>,
}

#[derive(Deserialize)]
struct PolicyManifest {
    robot_hash: String,
    obs_spec: Vec<ObsTerm>,
    action_spec: ActionSpec,
    normalizer: NormalizerSpec,
    control: ControlSpec,
    network: NetworkSpec,
}

#[derive(Deserialize)]
struct PolicyArtifactJson {
    manifest: PolicyManifest,
    weights: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct ParityRef {
    observations: Vec<Vec<f32>>,
    actions: Vec<Vec<f32>>,
    #[serde(default)]
    reset_before_indices: Vec<usize>,
}

fn parse_sha256_32(s: &str) -> [u8; 32] {
    let hex_part = s.strip_prefix("sha256:").unwrap_or(s);
    if hex_part.len() == 64 {
        if let Ok(bytes) = hex::decode(hex_part) {
            if bytes.len() == 32 {
                let mut out = [0u8; 32];
                out.copy_from_slice(&bytes);
                return out;
            }
        }
    }
    [0u8; 32]
}

fn parse_act(s: &str) -> Result<Activation, String> {
    match s.to_lowercase().as_str() {
        "linear" | "identity" | "none" => Ok(Activation::Linear),
        "elu" => Ok(Activation::Elu),
        "relu" => Ok(Activation::Relu),
        "tanh" => Ok(Activation::Tanh),
        other => Err(format!("unsupported activation '{other}'")),
    }
}

fn pack_policy(input: &PathBuf, output: &PathBuf, name_override: Option<String>) -> Result<(), String> {
    let raw = std::fs::read_to_string(input).map_err(|e| format!("read {}: {e}", input.display()))?;
    let art: PolicyArtifactJson =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", input.display()))?;

    let obs_dim: usize = art.manifest.obs_spec.iter().map(|t| t.dim).sum();
    let action_dim = art.manifest.action_spec.dim;
    let control_hz = 1.0_f32 / (art.manifest.control.physics_dt * (art.manifest.control.decimation as f32));
    if art.manifest.normalizer.mean.len() != obs_dim || art.manifest.normalizer.var.len() != obs_dim {
        return Err("normalizer mean/var length mismatch with obs_dim".into());
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(&(obs_dim as u32).to_le_bytes());
    payload.extend_from_slice(&(action_dim as u32).to_le_bytes());
    payload.extend_from_slice(&art.manifest.action_spec.scale.to_le_bytes());
    payload.extend_from_slice(&art.manifest.action_spec.clip.to_le_bytes());
    payload.extend_from_slice(&control_hz.to_le_bytes());
    payload.extend_from_slice(&(art.manifest.network.layers.len() as u32).to_le_bytes());

    let stem = name_override.unwrap_or_else(|| {
        input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("policy")
            .to_owned()
    });
    let mut name_buf = [0u8; 24];
    let stem_bytes = stem.as_bytes();
    let copy_len = stem_bytes.len().min(24);
    name_buf[..copy_len].copy_from_slice(&stem_bytes[..copy_len]);
    payload.extend_from_slice(&name_buf);

    for &m in &art.manifest.normalizer.mean {
        payload.extend_from_slice(&m.to_le_bytes());
    }
    for &v in &art.manifest.normalizer.var {
        let inv_std = 1.0_f32 / (v + art.manifest.normalizer.eps).sqrt();
        payload.extend_from_slice(&inv_std.to_le_bytes());
    }

    let mut expected_in = obs_dim;
    for (idx, layer) in art.manifest.network.layers.iter().enumerate() {
        match layer.kind.to_lowercase().as_str() {
            "dense" => {
                let w_val = art
                    .weights
                    .get(&format!("layer_{idx}_w"))
                    .ok_or_else(|| format!("missing layer_{idx}_w"))?;
                let b_val = art
                    .weights
                    .get(&format!("layer_{idx}_b"))
                    .ok_or_else(|| format!("missing layer_{idx}_b"))?;
                let w: Vec<Vec<f32>> = serde_json::from_value(w_val.clone()).map_err(|e| e.to_string())?;
                let b: Vec<f32> = serde_json::from_value(b_val.clone()).map_err(|e| e.to_string())?;
                let out_dim = b.len();
                if w.len() != out_dim || w.iter().any(|r| r.len() != expected_in) {
                    return Err(format!("layer {idx} dense shape mismatch"));
                }
                let act = parse_act(&layer.act)?;
                payload.push(0u8);
                payload.push(act as u8);
                payload.extend_from_slice(&0u16.to_le_bytes());
                payload.extend_from_slice(&(expected_in as u32).to_le_bytes());
                payload.extend_from_slice(&(out_dim as u32).to_le_bytes());
                for row in &w {
                    for &f in row {
                        payload.extend_from_slice(&f.to_le_bytes());
                    }
                }
                for &f in &b {
                    payload.extend_from_slice(&f.to_le_bytes());
                }
                expected_in = out_dim;
            }
            "gru" => {
                let w_ih: Vec<Vec<f32>> = serde_json::from_value(
                    art.weights
                        .get(&format!("layer_{idx}_w_ih"))
                        .ok_or_else(|| format!("missing layer_{idx}_w_ih"))?
                        .clone(),
                )
                .map_err(|e| e.to_string())?;
                let w_hh: Vec<Vec<f32>> = serde_json::from_value(
                    art.weights
                        .get(&format!("layer_{idx}_w_hh"))
                        .ok_or_else(|| format!("missing layer_{idx}_w_hh"))?
                        .clone(),
                )
                .map_err(|e| e.to_string())?;
                let b_ih: Vec<f32> = serde_json::from_value(
                    art.weights
                        .get(&format!("layer_{idx}_b_ih"))
                        .ok_or_else(|| format!("missing layer_{idx}_b_ih"))?
                        .clone(),
                )
                .map_err(|e| e.to_string())?;
                let b_hh: Vec<f32> = serde_json::from_value(
                    art.weights
                        .get(&format!("layer_{idx}_b_hh"))
                        .ok_or_else(|| format!("missing layer_{idx}_b_hh"))?
                        .clone(),
                )
                .map_err(|e| e.to_string())?;

                let hidden = b_ih.len() / 3;
                if w_ih.len() != 3 * hidden || w_hh.len() != 3 * hidden || b_hh.len() != 3 * hidden {
                    return Err(format!("layer {idx} GRU shape mismatch"));
                }
                payload.push(1u8);
                payload.push(Activation::Tanh as u8);
                payload.extend_from_slice(&0u16.to_le_bytes());
                payload.extend_from_slice(&(expected_in as u32).to_le_bytes());
                payload.extend_from_slice(&(hidden as u32).to_le_bytes());
                for row in &w_ih {
                    if row.len() != expected_in {
                        return Err(format!("layer {idx} w_ih row len != {expected_in}"));
                    }
                    for &f in row {
                        payload.extend_from_slice(&f.to_le_bytes());
                    }
                }
                for row in &w_hh {
                    if row.len() != hidden {
                        return Err(format!("layer {idx} w_hh row len != {hidden}"));
                    }
                    for &f in row {
                        payload.extend_from_slice(&f.to_le_bytes());
                    }
                }
                for &f in &b_ih {
                    payload.extend_from_slice(&f.to_le_bytes());
                }
                for &f in &b_hh {
                    payload.extend_from_slice(&f.to_le_bytes());
                }
                expected_in = hidden;
            }
            other => return Err(format!("unsupported layer kind '{other}'")),
        }
    }

    if expected_in != action_dim {
        return Err(format!("final layer out_dim {expected_in} != action_dim {action_dim}"));
    }

    let mut hasher = Sha256::new();
    hasher.update(&payload);
    let sha = hasher.finalize();
    let robot_hash = parse_sha256_32(&art.manifest.robot_hash);

    let mut out = Vec::with_capacity(120 + payload.len());
    out.extend_from_slice(&SPOL_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&sha);
    out.extend_from_slice(&robot_hash);
    out.extend_from_slice(&payload);

    // Self-verify via spider_core before writing
    let _runner = PolicyRunner::from_spol_bytes(&out, None)
        .map_err(|e| format!("self-verify failed: {e:?}"))?;

    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(output, &out).map_err(|e| format!("write {}: {e}", output.display()))?;
    println!(
        "[PACK OK] {} -> {} ({:.2} KB, obs={}, act={}, hz={:.1})",
        input.display(),
        output.display(),
        (out.len() as f64) / 1024.0,
        obs_dim,
        action_dim,
        control_hz
    );
    Ok(())
}

fn parity_check(spol: &PathBuf, ref_json: &PathBuf) -> Result<(), String> {
    let bytes = std::fs::read(spol).map_err(|e| e.to_string())?;
    let mut runner = PolicyRunner::from_spol_bytes(&bytes, None).map_err(|e| format!("{e:?}"))?;
    let ref_raw = std::fs::read_to_string(ref_json).map_err(|e| e.to_string())?;
    let ref_data: ParityRef = serde_json::from_str(&ref_raw).map_err(|e| e.to_string())?;
    if ref_data.observations.len() != ref_data.actions.len() || ref_data.observations.is_empty() {
        return Err("invalid parity reference lengths".into());
    }

    let mut act_buf = vec![0.0f32; runner.action_dim()];
    let mut max_diff = 0.0f32;
    for (idx, (obs, exp)) in ref_data
        .observations
        .iter()
        .zip(ref_data.actions.iter())
        .enumerate()
    {
        if ref_data.reset_before_indices.contains(&idx) {
            runner.reset();
        }
        runner
            .forward(obs, &mut act_buf)
            .map_err(|e| format!("step {idx}: {e:?}"))?;
        for (a, e) in act_buf.iter().zip(exp.iter()) {
            let d = (a - e).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }

    println!(
        "[PARITY] {} vs {} | samples={} | max_abs_diff={:.3e}",
        spol.display(),
        ref_json.display(),
        ref_data.observations.len(),
        max_diff
    );
    if !max_diff.is_finite() || max_diff >= 1e-5 {
        return Err(format!("PARITY FAILED: max_abs_diff={max_diff:.3e} >= 1e-5"));
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::PackPolicy { input, output, name } => pack_policy(&input, &output, name),
        Cmd::ParityCheck { spol, ref_json } => parity_check(&spol, &ref_json),
        Cmd::Check => {
            let t = StdCommand::new("cargo")
                .args(["test", "--workspace"])
                .status()
                .map_err(|e| e.to_string());
            match t {
                Ok(st) if st.success() => {
                    let c = StdCommand::new("cargo")
                        .args(["clippy", "--workspace", "--all-targets"])
                        .status()
                        .map_err(|e| e.to_string());
                    match c {
                        Ok(cs) if cs.success() => Ok(()),
                        Ok(cs) => Err(format!("clippy exited with {cs}")),
                        Err(e) => Err(e),
                    }
                }
                Ok(st) => Err(format!("cargo test exited with {st}")),
                Err(e) => Err(e),
            }
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[ERROR] {e}");
            ExitCode::from(2)
        }
    }
}
