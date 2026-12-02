//! `robotctl` — Sealed bundle verification, Rust Golden Parity checker, and live `robotd` control CLI.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use proto::{
    ActionResult, Call, ControlMode, Endpoint, Id, LoadPolicyParams, Request, Response,
    SetCommandParams, transport::connect,
};
use robot_core::{JsonMlpRunner, PolicyArtifact, PolicyRunner, SealedBundle};
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Parser, Debug)]
#[command(name = "robotctl", about = "Spider-Lab Rust Robot Control & Verification CLI")]
struct Cli {
    #[arg(long, global = true, default_value = "127.0.0.1:9101")]
    addr: String,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Offline 5-gate verification of a sealed robot release bundle
    Verify {
        #[arg(long)]
        bundle: PathBuf,
    },
    /// Run JsonMlpRunner over a Python parity payload JSON and print {"actions": ...}
    ParityCheck {
        #[arg(long)]
        payload: PathBuf,
    },
    /// Query robot.get_health from a running robotd
    Status,
    /// Power actuators and move to robot.yaml default_pose
    Init,
    /// Cut torque safely (soft relax)
    Relax,
    /// Send a velocity twist command
    Move {
        #[arg(long, default_value_t = 0.0)]
        vx: f64,
        #[arg(long, default_value_t = 0.0)]
        vy: f64,
        #[arg(long, default_value_t = 0.0)]
        wz: f64,
        #[arg(long, default_value = "walk")]
        mode: String,
    },
    /// Hot-swap a policy JSON at runtime (still hash-verified!)
    PolicySwap {
        #[arg(long, default_value = "walk")]
        slot: String,
        #[arg(long)]
        path: PathBuf,
    },
}

#[derive(Deserialize)]
struct ParityPayload {
    artifact: PolicyArtifact,
    observations: Vec<Vec<f32>>,
}

fn parse_control_mode(raw: &str) -> Result<ControlMode, String> {
    serde_json::from_value::<ControlMode>(serde_json::Value::String(raw.to_owned())).map_err(|_| {
        format!(
            "invalid control mode '{raw}': expected one of walk, prowl, threat, climb, stand, relax"
        )
    })
}

fn validate_finite_twist(vx: f64, vy: f64, wz: f64) -> Result<(), String> {
    if !vx.is_finite() || !vy.is_finite() || !wz.is_finite() {
        return Err(format!(
            "non-finite velocity command rejected: vx={vx}, vy={vy}, wz={wz}"
        ));
    }
    Ok(())
}

fn eval_rpc_exit_code(resp: &Response, check_action_accepted: bool) -> ExitCode {
    if resp.error.is_some() {
        return ExitCode::from(2);
    }
    if check_action_accepted {
        if let Some(res_val) = &resp.result {
            if let Ok(act) = serde_json::from_value::<ActionResult>(res_val.clone()) {
                if !act.accepted {
                    return ExitCode::from(2);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

async fn send_rpc(addr: &str, call: &Call) -> Result<Response, String> {
    let ep = Endpoint::parse(addr).map_err(|e| e.to_string())?;
    let stream = connect(&ep).await.map_err(|e| e.to_string())?;
    let (r, mut w) = tokio::io::split(stream);
    let req = Request::call(Id::Number(1), call);
    let line = format!("{}\n", serde_json::to_string(&req).unwrap());
    w.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
    w.flush().await.map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(r);
    let mut resp_line = String::new();
    reader.read_line(&mut resp_line).await.map_err(|e| e.to_string())?;
    serde_json::from_str::<Response>(resp_line.trim()).map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Verify { bundle } => match SealedBundle::load(&bundle) {
            Ok(b) => {
                println!("[PASS] Gate 1: Schema & Blueprint ({})", b.robot_spec.name);
                println!("[PASS] Gate 2: DfAM & Material ({} parts, {} plates)", b.seal.parts.len(), b.seal.plates.len());
                println!("[PASS] Gate 3: 1:1 MuJoCo + BAM Physics (all_passed=true)");
                println!("[PASS] Gate 4: Manual, BOM & {} Images", b.seal.manual.images.len());
                println!("[PASS] Gate 5: Policy & Golden Parity (robot_hash={})", b.robot_hash);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("[FAIL] {e}");
                ExitCode::from(2)
            }
        },
        Command::ParityCheck { payload } => {
            let raw = match std::fs::read_to_string(&payload) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("reading payload: {e}");
                    return ExitCode::from(1);
                }
            };
            let data: ParityPayload = match serde_json::from_str(&raw) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("parsing payload: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut runner = match JsonMlpRunner::from_artifact(&data.artifact, None) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("compiling policy: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut actions = Vec::with_capacity(data.observations.len());
            for obs in &data.observations {
                match runner.forward(obs) {
                    Ok(a) => actions.push(a),
                    Err(e) => {
                        eprintln!("forward failed: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            println!("{}", serde_json::json!({"actions": actions}));
            ExitCode::SUCCESS
        }
        Command::Status => match send_rpc(&cli.addr, &Call::GetHealth).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                eval_rpc_exit_code(&resp, false)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Command::Init => match send_rpc(&cli.addr, &Call::InitServos).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                eval_rpc_exit_code(&resp, true)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Command::Relax => match send_rpc(&cli.addr, &Call::Relax).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                eval_rpc_exit_code(&resp, true)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Command::Move { vx, vy, wz, mode } => {
            if let Err(e) = validate_finite_twist(vx, vy, wz) {
                eprintln!("Error: {e}");
                return ExitCode::from(2);
            }
            let parsed_mode = match parse_control_mode(&mode) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return ExitCode::from(2);
                }
            };
            let call = Call::SetCommand(SetCommandParams {
                vx,
                vy,
                wz,
                mode: parsed_mode,
            });
            match send_rpc(&cli.addr, &call).await {
                Ok(resp) => {
                    println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                    eval_rpc_exit_code(&resp, true)
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(3)
                }
            }
        }
        Command::PolicySwap { slot, path } => {
            let call = Call::LoadPolicy(LoadPolicyParams {
                slot,
                path: path.display().to_string(),
            });
            match send_rpc(&cli.addr, &call).await {
                Ok(resp) => {
                    println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                    eval_rpc_exit_code(&resp, true)
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(3)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::{RpcError, code};

    #[test]
    fn parse_control_mode_accepts_valid_and_rejects_invalid_fail_closed() {
        assert_eq!(parse_control_mode("walk").unwrap(), ControlMode::Walk);
        assert_eq!(parse_control_mode("prowl").unwrap(), ControlMode::Prowl);
        assert_eq!(parse_control_mode("threat").unwrap(), ControlMode::Threat);
        assert_eq!(parse_control_mode("climb").unwrap(), ControlMode::Climb);
        assert_eq!(parse_control_mode("stand").unwrap(), ControlMode::Stand);
        assert_eq!(parse_control_mode("relax").unwrap(), ControlMode::Relax);

        assert!(parse_control_mode("fly").is_err());
        assert!(parse_control_mode("Walk").is_err());
        assert!(parse_control_mode("").is_err());
    }

    #[test]
    fn twist_and_rpc_exit_codes_fail_closed() {
        validate_finite_twist(0.2, -0.1, 0.3).unwrap();
        assert!(validate_finite_twist(f64::NAN, 0.0, 0.0).is_err());
        assert!(validate_finite_twist(0.0, f64::INFINITY, 0.0).is_err());

        let err_resp = Response::err(Some(Id::Number(1)), RpcError::new(code::INVALID_PARAMS, "bad"));
        assert_eq!(eval_rpc_exit_code(&err_resp, false), ExitCode::from(2));

        let rejected = Response::ok(
            Some(Id::Number(2)),
            &ActionResult {
                accepted: false,
                message: "bus write failed".into(),
            },
        );
        assert_eq!(eval_rpc_exit_code(&rejected, true), ExitCode::from(2));

        let ok = Response::ok(
            Some(Id::Number(3)),
            &ActionResult {
                accepted: true,
                message: "ok".into(),
            },
        );
        assert_eq!(eval_rpc_exit_code(&ok, true), ExitCode::SUCCESS);
    }
}
