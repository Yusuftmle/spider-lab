//! `spider_ctl` — Unified operator CLI for `spider_sim` and `firmware_esp32s3` (over Wi-Fi/TCP).

use std::io::{BufRead, BufReader as StdBufReader, Write};
use std::net::TcpStream as StdTcpStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use sha2::{Digest, Sha256};
use spider_core::PolicyRunner;
use spider_proto::rpc::{ActionResult, CalibZerosResult, Call, Id, Request, Response};
use spider_proto::{
    AuthoritySource, BlackboxSample, CommandIntent, ControlMode, EventRecord, HealthReport,
    TelemetryFrame,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[derive(Parser, Debug)]
#[command(name = "spider-ctl", about = "Spider-Lab Robot Control CLI")]
struct Cli {
    /// Target robot address (spider_sim 127.0.0.1:9201 or ESP32-S3 IP:9201)
    #[arg(long, global = true, default_value = "127.0.0.1:9201")]
    addr: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Query robot.health (exits non-zero if unhealthy or unreachable)
    Health,
    /// Power on servos and smoothly ramp to default_pose
    Init,
    /// Disable servo torque safely
    Relax,
    /// Send a velocity command
    Move {
        #[arg(long, default_value_t = 0.0)]
        vx: f32,
        #[arg(long, default_value_t = 0.0)]
        vy: f32,
        #[arg(long, default_value_t = 0.0)]
        wz: f32,
        #[arg(long, default_value = "walk")]
        mode: String,
    },
    /// Stream live telemetry from robot.subscribe
    Monitor {
        #[arg(long, default_value_t = 50)]
        count: usize,
    },
    /// Benchmark PolicyRunner::forward latency in microseconds
    Bench {
        #[arg(long)]
        spol: PathBuf,
        #[arg(long, default_value_t = 1000)]
        iters: usize,
    },
    /// Fetch rate-limited EventRing logs from robot
    Logs,
    /// Dump 5-second (250-tick) RAM Blackbox flight recorder
    Blackbox {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Capture current Relax pose as 18-servo zero_ticks
    CalibZeros,
    /// Upload a firmware .bin image over Wi-Fi TCP OTA (:9202) with SHA-256 verification
    OtaUpload {
        #[arg(long, default_value = "192.168.71.1:9202")]
        ota_addr: String,
        #[arg(long)]
        bin: PathBuf,
    },
}

fn upload_ota_bytes(ota_addr: &str, bytes: &[u8]) -> Result<String, String> {
    let sha = hex::encode(Sha256::digest(bytes));
    let mut stream = StdTcpStream::connect(ota_addr).map_err(|e| format!("{ota_addr}: {e}"))?;
    let header = serde_json::json!({"size": bytes.len(), "sha256": sha});
    writeln!(stream, "{header}").map_err(|e| e.to_string())?;
    stream.write_all(bytes).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut reader = StdBufReader::new(stream);
    let mut reply = String::new();
    reader.read_line(&mut reply).map_err(|e| e.to_string())?;
    let trimmed = reply.trim().to_owned();
    if trimmed.starts_with("OK:") {
        Ok(trimmed)
    } else {
        Err(trimmed)
    }
}

fn parse_mode(raw: &str) -> Result<ControlMode, String> {
    serde_json::from_value::<ControlMode>(serde_json::Value::String(raw.to_owned()))
        .map_err(|_| format!("invalid mode '{raw}': expected walk|prowl|threat|climb|stand|relax"))
}

async fn send_rpc(addr: &str, call: &Call) -> Result<Response, String> {
    let stream = TcpStream::connect(addr).await.map_err(|e| format!("{addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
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
        Cmd::Health => match send_rpc(&cli.addr, &Call::Health).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                if resp.error.is_some() {
                    return ExitCode::from(2);
                }
                if let Some(val) = resp.result {
                    if let Ok(h) = serde_json::from_value::<HealthReport>(val) {
                        if !h.healthy {
                            return ExitCode::from(2);
                        }
                    }
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("[UNREACHABLE] {e}");
                ExitCode::from(3)
            }
        },
        Cmd::Init => match send_rpc(&cli.addr, &Call::Init).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                if let Some(v) = resp.result {
                    if let Ok(a) = serde_json::from_value::<ActionResult>(v) {
                        return if a.accepted { ExitCode::SUCCESS } else { ExitCode::from(2) };
                    }
                }
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Cmd::Relax => match send_rpc(&cli.addr, &Call::Relax).await {
            Ok(resp) => {
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Cmd::Move { vx, vy, wz, mode } => {
            if !vx.is_finite() || !vy.is_finite() || !wz.is_finite() {
                eprintln!("non-finite velocity rejected");
                return ExitCode::from(2);
            }
            let mode = match parse_mode(&mode) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let call = Call::SetCommand(CommandIntent {
                vx,
                vy,
                wz,
                mode,
                source: AuthoritySource::OperatorCli,
            });
            match send_rpc(&cli.addr, &call).await {
                Ok(resp) => {
                    println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                    if resp.error.is_none() {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(2)
                    }
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(3)
                }
            }
        }
        Cmd::Monitor { count } => {
            let stream = match TcpStream::connect(&cli.addr).await {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Connect {}: {e}", cli.addr);
                    return ExitCode::from(3);
                }
            };
            let (r, mut w) = tokio::io::split(stream);
            let sub = Request::call(Id::Number(1), &Call::Subscribe);
            let _ = w.write_all(format!("{}\n", serde_json::to_string(&sub).unwrap()).as_bytes()).await;
            let mut reader = BufReader::new(r);
            let mut line = String::new();
            let mut seen = 0;
            while seen < count {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if let Ok(req) = serde_json::from_str::<Request>(line.trim()) {
                            if let Some(p) = req.params {
                                if let Ok(tel) = serde_json::from_value::<TelemetryFrame>(p) {
                                    seen += 1;
                                    println!(
                                        "seq={:<5} mode={:?} hz={:.1} V={:.2} maxC={:.1} healthy={} degraded={} fallen={}",
                                        tel.seq, tel.mode, tel.loop_hz, tel.bus_voltage_v, tel.hottest_servo_c, tel.healthy, tel.degraded, tel.fallen
                                    );
                                }
                            }
                        }
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Cmd::Bench { spol, iters } => {
            let bytes = match std::fs::read(&spol) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("Read {}: {e}", spol.display());
                    return ExitCode::from(2);
                }
            };
            let mut runner = match PolicyRunner::from_spol_bytes(&bytes, None) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Load .spol: {e:?}");
                    return ExitCode::from(2);
                }
            };
            let obs = vec![0.05f32; runner.obs_dim()];
            let mut act = vec![0.0f32; runner.action_dim()];
            let t0 = Instant::now();
            for _ in 0..iters {
                runner.forward(&obs, &mut act).unwrap();
            }
            let elapsed = t0.elapsed();
            let us_per_step = elapsed.as_secs_f64() * 1e6 / (iters as f64);
            println!(
                "[BENCH] {} | obs={} act={} | {} iters in {:.2} ms | {:.2} us/inference",
                spol.display(),
                runner.obs_dim(),
                runner.action_dim(),
                iters,
                elapsed.as_secs_f64() * 1000.0,
                us_per_step
            );
            ExitCode::SUCCESS
        }
        Cmd::Logs => match send_rpc(&cli.addr, &Call::Logs).await {
            Ok(resp) => {
                if let Some(ref val) = resp.result
                    && let Ok(events) = serde_json::from_value::<Vec<EventRecord>>(val.clone())
                {
                    for ev in &events {
                        println!(
                            "[#{:<3} {:>7}ms] {:?} {:?} code={} suppressed={}",
                            ev.seq, ev.t_ms, ev.level, ev.kind, ev.detail_code, ev.suppressed
                        );
                    }
                    return ExitCode::SUCCESS;
                }
                println!("{}", serde_json::to_string_pretty(&resp).unwrap());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Cmd::Blackbox { out } => match send_rpc(&cli.addr, &Call::Blackbox).await {
            Ok(resp) => {
                if let Some(val) = resp.result
                    && let Ok(samples) = serde_json::from_value::<Vec<BlackboxSample>>(val)
                {
                    if let Some(path) = out {
                        let mut body = String::new();
                        for s in &samples {
                            body.push_str(&serde_json::to_string(s).unwrap());
                            body.push('\n');
                        }
                        if let Err(e) = std::fs::write(&path, body) {
                            eprintln!("Write {}: {e}", path.display());
                            return ExitCode::from(2);
                        }
                        println!("[BLACKBOX] wrote {} samples -> {}", samples.len(), path.display());
                    } else {
                        println!("[BLACKBOX] {} samples captured", samples.len());
                    }
                    return ExitCode::SUCCESS;
                }
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Cmd::CalibZeros => match send_rpc(&cli.addr, &Call::CalibZeros).await {
            Ok(resp) => {
                if let Some(val) = resp.result
                    && let Ok(c) = serde_json::from_value::<CalibZerosResult>(val)
                {
                    println!("{}", serde_json::to_string_pretty(&c).unwrap());
                    return if c.accepted { ExitCode::SUCCESS } else { ExitCode::from(2) };
                }
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::from(3)
            }
        },
        Cmd::OtaUpload { ota_addr, bin } => match std::fs::read(&bin) {
            Ok(bytes) => match upload_ota_bytes(&ota_addr, &bytes) {
                Ok(msg) => {
                    println!("[OTA OK] {msg}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("[OTA FAILED] {e}");
                    ExitCode::from(2)
                }
            },
            Err(e) => {
                eprintln!("Read {}: {e}", bin.display());
                ExitCode::from(2)
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    #[test]
    fn ota_upload_streams_sha256_and_handles_ok_and_error() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let srv = std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().flatten().take(2).enumerate() {
                let mut s = stream;
                let mut r = StdBufReader::new(s.try_clone().unwrap());
                let mut hdr = String::new();
                r.read_line(&mut hdr).unwrap();
                let v: serde_json::Value = serde_json::from_str(hdr.trim()).unwrap();
                let sz = v["size"].as_u64().unwrap() as usize;
                let mut payload = vec![0u8; sz];
                r.read_exact(&mut payload).unwrap();
                if idx == 0 {
                    writeln!(s, "OK: rebooting").unwrap();
                } else {
                    writeln!(s, "ERR: sha256 mismatch").unwrap();
                }
            }
        });

        let ok = upload_ota_bytes(&addr, b"firmware-bin-payload").unwrap();
        assert_eq!(ok, "OK: rebooting");
        let err = upload_ota_bytes(&addr, b"tampered-payload").unwrap_err();
        assert!(err.contains("sha256 mismatch"));
        srv.join().unwrap();
    }
}
