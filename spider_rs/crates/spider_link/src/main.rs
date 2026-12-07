//! `spider_link` — WebSocket & Real-Time Digital Twin Mirroring Gateway.
//!
//! Bridges Web Demo / Browser UI (`ws://127.0.0.1:9203`) to either:
//! - TCP robot endpoint (`--robot-addr 127.0.0.1:9201` for `spider_sim` or ESP32-S3 Wi-Fi)
//! - USB-CDC serial port (`--usb COM5 --baud 921600` for direct physical ESP32-S3 tether)
//! Optionally mirrors every incoming 50 Hz `TelemetryFrame` (`joint_pos` + `imu_quat`)
//! into MuJoCo (`--mirror-mujoco 127.0.0.1:9205`) so physical leg motion moves the sim 1:1.

use std::io::{BufRead, BufReader as StdBufReader, Write};
use std::net::TcpStream as StdTcpStream;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use spider_proto::rpc::{ActionResult, Call, Id, Request, Response, RpcError, code};
use spider_proto::{AuthoritySource, CommandIntent, ControlMode, TelemetryFrame};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc};
use tokio_tungstenite::tungstenite::Message;

#[derive(Parser, Debug)]
#[command(name = "spider-link", about = "WebSocket + USB Digital Twin Gateway")]
struct Args {
    /// Upstream robot TCP endpoint (spider_sim or ESP32-S3 Wi-Fi)
    #[arg(long, default_value = "127.0.0.1:9201")]
    robot_addr: String,

    /// Optional USB-CDC serial port (e.g. COM5 on Windows) instead of TCP
    #[arg(long)]
    usb: Option<String>,

    /// USB-CDC serial baudrate
    #[arg(long, default_value_t = 921_600)]
    baud: u32,

    /// Optional MuJoCo bridge TCP endpoint (e.g. 127.0.0.1:9205) for 1:1 hardware->sim mirroring
    #[arg(long)]
    mirror_mujoco: Option<String>,

    /// WebSocket listen address for Web Demo UI
    #[arg(long, default_value = "127.0.0.1:9203")]
    ws_listen: String,

    /// Optional directory for bounded rotating JSONL flight logs (max 5 MB x 4 files)
    #[arg(long)]
    record: Option<std::path::PathBuf>,
}

struct RotatingJsonlWriter {
    dir: std::path::PathBuf,
    file: std::fs::File,
    bytes_written: u64,
    max_bytes: u64,
    max_files: usize,
    index: usize,
}

impl RotatingJsonlWriter {
    fn open(dir: std::path::PathBuf, max_bytes: u64, max_files: usize) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("flight_0.jsonl");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Self {
            dir,
            file,
            bytes_written: 0,
            max_bytes,
            max_files: max_files.max(1),
            index: 0,
        })
    }

    fn write_line(&mut self, line: &str) -> std::io::Result<()> {
        if self.bytes_written >= self.max_bytes {
            self.index = (self.index + 1) % self.max_files;
            let next_path = self.dir.join(format!("flight_{}.jsonl", self.index));
            let _ = self.file.flush();
            self.file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(next_path)?;
            self.bytes_written = 0;
        }
        writeln!(self.file, "{line}")?;
        self.bytes_written += (line.len() as u64) + 1;
        Ok(())
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortCmd {
    vx: f32,
    vy: f32,
    wz: f32,
    #[serde(default)]
    mode: ControlMode,
}

fn parse_ws_command(raw: &str) -> Result<(CommandIntent, Option<Response>), Response> {
    let val: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| Response::err(None, RpcError::new(code::PARSE_ERROR, e.to_string())))?;
    let obj = val
        .as_object()
        .ok_or_else(|| Response::err(None, RpcError::new(code::INVALID_REQUEST, "expected object")))?;

    if obj.contains_key("jsonrpc") || obj.contains_key("method") {
        let req: Request = serde_json::from_value(val)
            .map_err(|e| Response::err(None, RpcError::new(code::INVALID_REQUEST, e.to_string())))?;
        let id = req.id.clone();
        match req.as_call() {
            Ok(Call::SetCommand(mut cmd)) => {
                cmd.source = AuthoritySource::RemoteWs;
                let ack = id.map(|req_id| {
                    Response::ok(
                        Some(req_id),
                        &ActionResult {
                            accepted: true,
                            message: "command updated".into(),
                        },
                    )
                });
                Ok((cmd, ack))
            }
            Ok(_) => Err(Response::err(
                id,
                RpcError::new(code::METHOD_NOT_FOUND, "ws only accepts robot.set_command"),
            )),
            Err(e) => Err(Response::err(id, e)),
        }
    } else {
        let sc: ShortCmd = serde_json::from_value(val)
            .map_err(|e| Response::err(None, RpcError::new(code::INVALID_PARAMS, e.to_string())))?;
        if !sc.vx.is_finite() || !sc.vy.is_finite() || !sc.wz.is_finite() {
            return Err(Response::err(
                None,
                RpcError::new(code::INVALID_PARAMS, "non-finite velocity"),
            ));
        }
        Ok((
            CommandIntent {
                vx: sc.vx,
                vy: sc.vy,
                wz: sc.wz,
                mode: sc.mode,
                source: AuthoritySource::RemoteWs,
            },
            None,
        ))
    }
}

fn forward_to_mujoco_mirror(
    mirror_tx: &Option<mpsc::Sender<TelemetryFrame>>,
    trimmed_line: &str,
) {
    if let Some(tx) = mirror_tx
        && let Ok(req) = serde_json::from_str::<Request>(trimmed_line)
        && let Some(params) = req.params
        && let Ok(tel) = serde_json::from_value::<TelemetryFrame>(params)
    {
        let _ = tx.try_send(tel);
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let listener = match TcpListener::bind(&args.ws_listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Bind {} failed: {e}", args.ws_listen);
            return ExitCode::from(1);
        }
    };

    let (cmd_tx, mut cmd_rx) = mpsc::channel::<CommandIntent>(64);
    let (tel_tx, _) = broadcast::channel::<String>(128);

    if let Some(rec_dir) = args.record.clone() {
        let mut rx = tel_tx.subscribe();
        std::thread::spawn(move || {
            if let Ok(mut writer) = RotatingJsonlWriter::open(rec_dir, 5 * 1024 * 1024, 4) {
                while let Ok(line) = rx.blocking_recv() {
                    let _ = writer.write_line(&line);
                }
            }
        });
    }

    // Optional MuJoCo 1:1 mirror worker
    let mirror_tx = args.mirror_mujoco.as_ref().map(|mj_addr| {
        let addr = mj_addr.clone();
        let (tx, mut rx) = mpsc::channel::<TelemetryFrame>(8);
        std::thread::spawn(move || {
            let mut stream: Option<StdTcpStream> = None;
            while let Some(tel) = rx.blocking_recv() {
                // Drain to latest frame so mirror never lags behind physical hardware
                let mut latest = tel;
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                if stream.is_none() {
                    stream = StdTcpStream::connect(&addr).ok();
                }
                if let Some(s) = &mut stream {
                    let payload = serde_json::json!({
                        "op": "mirror_pose",
                        "joint_pos": latest.joint_pos.as_slice(),
                        "imu_quat": latest.imu_quat.as_slice(),
                    });
                    if writeln!(s, "{payload}").is_err() {
                        stream = None;
                        continue;
                    }
                    let mut resp = String::new();
                    let mut r = StdBufReader::new(s.try_clone().unwrap());
                    if r.read_line(&mut resp).is_err() {
                        stream = None;
                    }
                }
            }
        });
        tx
    });

    if let Some(usb_port) = args.usb.clone() {
        // USB-CDC Serial Bridge (ESP32-S3 physical tether)
        let baud = args.baud;
        let t_tx = tel_tx.clone();
        let m_tx = mirror_tx.clone();
        std::thread::spawn(move || {
            let port = match serialport::new(&usb_port, baud)
                .timeout(Duration::from_millis(50))
                .open()
            {
                Ok(p) => p,
                Err(e) => {
                    tracing::error!(port = %usb_port, error = %e, "Failed opening USB serial port");
                    return;
                }
            };
            let mut writer = port.try_clone().expect("clone serial");
            let mut reader = StdBufReader::new(port);

            std::thread::spawn(move || {
                while let Some(cmd) = cmd_rx.blocking_recv() {
                    let req = Request::notify_call(&Call::SetCommand(cmd));
                    let _ = writeln!(writer, "{}", serde_json::to_string(&req).unwrap());
                }
            });

            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => std::thread::sleep(Duration::from_millis(5)),
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.contains("robot.telemetry") {
                            forward_to_mujoco_mirror(&m_tx, trimmed);
                            let _ = t_tx.send(trimmed.to_owned());
                        }
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
        });
    } else {
        // TCP Telemetry subscriber + Command forwarder
        let addr_tel = args.robot_addr.clone();
        let t_tx = tel_tx.clone();
        let m_tx = mirror_tx.clone();
        tokio::spawn(async move {
            loop {
                if let Ok(stream) = TcpStream::connect(&addr_tel).await {
                    let (r, mut w) = tokio::io::split(stream);
                    let sub = Request::call(Id::Number(1), &Call::Subscribe);
                    let _ = w
                        .write_all(format!("{}\n", serde_json::to_string(&sub).unwrap()).as_bytes())
                        .await;
                    let mut reader = BufReader::new(r);
                    let mut line = String::new();
                    loop {
                        line.clear();
                        match reader.read_line(&mut line).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let trimmed = line.trim();
                                if trimmed.contains("robot.telemetry") {
                                    forward_to_mujoco_mirror(&m_tx, trimmed);
                                    let _ = t_tx.send(trimmed.to_owned());
                                }
                            }
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        });

        let addr_cmd = args.robot_addr.clone();
        tokio::spawn(async move {
            let mut upstream: Option<TcpStream> = None;
            while let Some(cmd) = cmd_rx.recv().await {
                if upstream.is_none() {
                    upstream = TcpStream::connect(&addr_cmd).await.ok();
                }
                if let Some(s) = &mut upstream {
                    let req = Request::notify_call(&Call::SetCommand(cmd));
                    let line = format!("{}\n", serde_json::to_string(&req).unwrap());
                    if s.write_all(line.as_bytes()).await.is_err() {
                        upstream = None;
                    }
                }
            }
        });
    }

    tracing::info!(ws_listen = %args.ws_listen, usb = ?args.usb, mirror = ?args.mirror_mujoco, "spider_link ready");
    let shared_tx = Arc::new(cmd_tx);
    loop {
        if let Ok((stream, _)) = listener.accept().await {
            let c_tx = shared_tx.clone();
            let mut t_rx = tel_tx.subscribe();
            tokio::spawn(async move {
                if let Ok(ws) = tokio_tungstenite::accept_async(stream).await {
                    let (mut ws_w, mut ws_r) = ws.split();
                    loop {
                        tokio::select! {
                            msg = ws_r.next() => match msg {
                                Some(Ok(Message::Text(txt))) => {
                                    match parse_ws_command(txt.as_ref()) {
                                        Ok((cmd, ack)) => {
                                            let _ = c_tx.send(cmd).await;
                                            if let Some(a) = ack {
                                                let _ = ws_w.send(Message::Text(serde_json::to_string(&a).unwrap())).await;
                                            }
                                        }
                                        Err(e) => {
                                            let _ = ws_w.send(Message::Text(serde_json::to_string(&e).unwrap())).await;
                                        }
                                    }
                                }
                                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                                _ => {}
                            },
                            tel = t_rx.recv() => match tel {
                                Ok(line) => {
                                    if ws_w.send(Message::Text(line)).await.is_err() {
                                        return;
                                    }
                                }
                                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(broadcast::error::RecvError::Closed) => return,
                            }
                        }
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_tags_remote_authority_and_rejects_unknown_fields() {
        let (cmd, _) = parse_ws_command(r#"{"vx":0.2,"vy":0.0,"wz":0.0,"mode":"walk"}"#).unwrap();
        assert_eq!(cmd.source, AuthoritySource::RemoteWs);
        assert!(parse_ws_command(r#"{"vx":0.2,"vy":0.0,"wz":0.0,"typo":1}"#).is_err());
    }

    #[test]
    fn rotating_jsonl_writer_rolls_over_and_wraps() {
        let dir = std::env::temp_dir().join("spider_link_rot_test");
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = RotatingJsonlWriter::open(dir.clone(), 20, 2).unwrap();
        w.write_line("12345678901234567890").unwrap(); // 21 bytes -> next write rotates to flight_1
        w.write_line("second_file_line").unwrap();
        assert!(dir.join("flight_0.jsonl").exists());
        assert!(dir.join("flight_1.jsonl").exists());
        drop(w);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
