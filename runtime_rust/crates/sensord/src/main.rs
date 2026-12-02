//! `sensord` — Isolated IMU (MPU6050), ToF (VL53L5CX/L8CX) & Thermal (MLX90640) daemon.
//!
//! Runs in its own OS process so I2C/SPI sensor stalls or crashes stay completely isolated
//! from `robotd`'s 50 Hz motor control loop.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use proto::{
    ActionResult, Call, Endpoint, HelloResult, Notification, Request, Response, RpcError,
    SensorFrame, code, monotonic_ns,
    transport::{IpcListener, IpcStream},
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::broadcast;

#[derive(Parser, Debug)]
#[command(name = "sensord", about = "Isolated IMU / ToF / Thermal sensor daemon")]
struct Args {
    /// Listen endpoint (e.g. 127.0.0.1:9102 or /run/sensord.sock)
    #[arg(long, default_value = "127.0.0.1:9102")]
    listen: String,

    /// Publish synthetic IMU + 8x8 ToF + thermal frames (for simulation & offline dev)
    #[arg(long)]
    fake: bool,

    /// Publish rate in Hz
    #[arg(long, default_value_t = 50)]
    hz: u32,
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
    let ep = match Endpoint::parse(&args.listen) {
        Ok(ep) => ep,
        Err(e) => {
            eprintln!("Invalid endpoint: {e}");
            return ExitCode::from(1);
        }
    };
    let listener = match IpcListener::bind(&ep).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Bind failed: {e}");
            return ExitCode::from(1);
        }
    };

    tracing::info!(listen = %args.listen, fake = args.fake, hz = args.hz, "sensord ready");
    let (tx, _) = broadcast::channel::<SensorFrame>(64);

    {
        let tx = tx.clone();
        let hz = args.hz.max(1);
        let fake = args.fake;
        tokio::spawn(async move {
            let period = Duration::from_secs_f64(1.0 / (hz as f64));
            let started = Instant::now();
            let mut seq: u64 = 0;
            loop {
                seq += 1;
                let t = started.elapsed().as_secs_f64();
                let frame = if fake {
                    let pitch_osc = 0.015 * (t * 1.8).sin();
                    let tof_grid = (0..64)
                        .map(|i| 450 + (((i % 8) as i16) * 40))
                        .collect::<Vec<_>>();
                    SensorFrame {
                        seq,
                        t_ns: monotonic_ns(),
                        imu_quat: [1.0, 0.0, pitch_osc * 0.5, 0.0],
                        imu_gyro: [0.0, 0.02 * (t * 2.0).cos(), 0.0],
                        projected_gravity: [pitch_osc, 0.0, -1.0],
                        tof_grid_mm: Some(tof_grid),
                        thermal_max_c: Some(29.4),
                        stale: false,
                    }
                } else {
                    // Hardware driver hook (I2C MPU6050 + TCA9548A + VL53L5CX on Linux/Pi5)
                    SensorFrame {
                        seq,
                        t_ns: monotonic_ns(),
                        imu_quat: [1.0, 0.0, 0.0, 0.0],
                        imu_gyro: [0.0, 0.0, 0.0],
                        projected_gravity: [0.0, 0.0, -1.0],
                        tof_grid_mm: None,
                        thermal_max_c: None,
                        stale: true,
                    }
                };
                let _ = tx.send(frame);
                tokio::time::sleep(period).await;
            }
        });
    }

    loop {
        match listener.accept().await {
            Ok(stream) => {
                let rx = tx.subscribe();
                tokio::spawn(async move {
                    serve_subscriber(stream, rx).await;
                });
            }
            Err(e) => {
                tracing::warn!(error = %e, "sensord accept error");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

async fn write_line<W: tokio::io::AsyncWrite + Unpin, T: serde::Serialize>(
    w: &mut W,
    val: &T,
) -> std::io::Result<()> {
    let s = format!("{}\n", serde_json::to_string(val).unwrap());
    w.write_all(s.as_bytes()).await?;
    w.flush().await
}

async fn serve_subscriber(stream: IpcStream, mut rx: broadcast::Receiver<SensorFrame>) {
    let (r, mut w) = tokio::io::split(stream);
    let mut reader = BufReader::new(r);
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let req: Request = match serde_json::from_str(line.trim()) {
            Ok(r) => r,
            Err(e) => {
                let _ = write_line(&mut w, &Response::err(None, RpcError::new(code::PARSE_ERROR, e.to_string()))).await;
                continue;
            }
        };
        let id = req.id.clone();
        match req.as_call() {
            Ok(Call::Hello(_)) => {
                let res = HelloResult {
                    service: "sensord".into(),
                    api_version: proto::API_VERSION,
                    robot_id: "sensor-bus".into(),
                    robot_hash: "sha256:0000000000000000000000000000000000000000000000000000000000000000".into(),
                };
                let _ = write_line(&mut w, &Response::ok(id, &res)).await;
            }
            Ok(Call::Subscribe) => {
                let _ = write_line(
                    &mut w,
                    &Response::ok(
                        id,
                        &ActionResult {
                            accepted: true,
                            message: "subscribed to sensor.frame".into(),
                        },
                    ),
                )
                .await;
                loop {
                    match rx.recv().await {
                        Ok(frame) => {
                            let note = Request::notify(&Notification::SensorFrame(frame));
                            if write_line(&mut w, &note).await.is_err() {
                                return;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => return,
                    }
                }
            }
            Ok(_) => {
                let _ = write_line(
                    &mut w,
                    &Response::err(id, RpcError::new(code::METHOD_NOT_FOUND, "sensord serves hello and robot.subscribe")),
                )
                .await;
            }
            Err(err) => {
                let _ = write_line(&mut w, &Response::err(id, err)).await;
            }
        }
    }
}
