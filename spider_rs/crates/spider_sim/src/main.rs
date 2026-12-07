//! `spider_sim` — Host 50 Hz simulator running the exact `spider_core::HexapodController`
//! over either `MockSimBus` or `MujocoBridgeBus` (`apps/mujoco_rust_bridge.py`).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use spider_core::controller::SensorSample;
use spider_core::sts3215::{ActuatorBus, BusError, BusFeedback};
use spider_core::{
    DEFAULT_POSE_RAD, HexapodController, MockSimBus, NUM_DOF, POLICY_DT_S, PolicyRunner,
    SafetyConfig, SkillSlot,
};
use spider_proto::rpc::{
    ActionResult, CalibZerosResult, Call, Request, Response, RpcError, SafeToRestartResult, code,
};
use spider_proto::{
    BlackboxSample, CommandIntent, ControlMode, EventKind, EventRecord, HealthReport, LogLevel,
    TelemetryFrame,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
use tokio::net::{TcpListener, TcpStream as AsyncTcpStream};
use tokio::sync::{broadcast, mpsc};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BusKind {
    Mock,
    Mujoco,
}

#[derive(Parser, Debug)]
#[command(name = "spider_sim", about = "50 Hz Hexapod Host Simulator")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:9201")]
    listen: String,
    #[arg(long, value_enum, default_value = "mock")]
    bus: BusKind,
    #[arg(long, default_value = "127.0.0.1:9205")]
    mujoco_addr: String,
    #[arg(long)]
    policy: Option<PathBuf>,
    #[arg(long)]
    prowl: Option<PathBuf>,
    #[arg(long)]
    threat: Option<PathBuf>,
    #[arg(long)]
    climb: Option<PathBuf>,
    #[arg(long)]
    nav_policy: Option<PathBuf>,
}

#[derive(Deserialize)]
struct MujocoState {
    joint_pos: [f32; NUM_DOF],
    joint_vel: [f32; NUM_DOF],
    imu_quat: [f32; 4],
    gyro: [f32; 3],
    projected_gravity: [f32; 3],
}

enum SimBus {
    Mock(MockSimBus),
    Mujoco(MujocoBridgeBus),
}

impl SimBus {
    fn latest_sensor(&self, t_s: f32) -> SensorSample {
        match self {
            SimBus::Mock(_) => SensorSample {
                imu_quat: [1.0, 0.0, 0.0, 0.0],
                gyro: [0.0, 0.01 * (t_s * 1.5).cos(), 0.0],
                projected_gravity: [0.0, 0.0, -1.0],
                elevation_grid: [0.0; 63],
                raw_tof: None,
                valid: true,
            },
            SimBus::Mujoco(m) => SensorSample {
                imu_quat: m.last_quat,
                gyro: m.last_gyro,
                projected_gravity: m.last_grav,
                elevation_grid: [0.0; 63],
                raw_tof: None,
                valid: m.has_state,
            },
        }
    }
}

impl ActuatorBus for SimBus {
    fn name(&self) -> &'static str {
        match self {
            SimBus::Mock(m) => m.name(),
            SimBus::Mujoco(m) => m.name(),
        }
    }
    fn read_fast(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        match self {
            SimBus::Mock(m) => m.read_fast(out),
            SimBus::Mujoco(m) => m.read_fast(out),
        }
    }
    fn read_slow(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        match self {
            SimBus::Mock(m) => m.read_slow(out),
            SimBus::Mujoco(m) => m.read_slow(out),
        }
    }
    fn write_positions(&mut self, targets_rad: &[f32; NUM_DOF]) -> Result<(), BusError> {
        match self {
            SimBus::Mock(m) => m.write_positions(targets_rad),
            SimBus::Mujoco(m) => m.write_positions(targets_rad),
        }
    }
    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        match self {
            SimBus::Mock(m) => m.set_torque(enabled),
            SimBus::Mujoco(m) => m.set_torque(enabled),
        }
    }
}

struct MujocoBridgeBus {
    writer: TcpStream,
    reader: BufReader<TcpStream>,
    torque_enabled: bool,
    last_pos: [f32; NUM_DOF],
    last_vel: [f32; NUM_DOF],
    last_quat: [f32; 4],
    last_gyro: [f32; 3],
    last_grav: [f32; 3],
    has_state: bool,
}

impl MujocoBridgeBus {
    fn connect(addr: &str) -> Result<Self, String> {
        let stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = stream.set_nodelay(true);
        let reader_stream = stream.try_clone().map_err(|e| e.to_string())?;
        let mut bus = Self {
            writer: stream,
            reader: BufReader::new(reader_stream),
            torque_enabled: false,
            last_pos: DEFAULT_POSE_RAD,
            last_vel: [0.0; NUM_DOF],
            last_quat: [1.0, 0.0, 0.0, 0.0],
            last_gyro: [0.0; 3],
            last_grav: [0.0, 0.0, -1.0],
            has_state: false,
        };
        bus.rpc_op(r#"{"op":"reset"}"#)
            .map_err(|e| format!("mujoco reset failed: {e:?}"))?;
        Ok(bus)
    }

    fn rpc_op(&mut self, json_line: &str) -> Result<(), BusError> {
        self.writer
            .write_all(format!("{json_line}\n").as_bytes())
            .map_err(|_| BusError::IoError {
                bus: spider_core::UartBusId::Left,
            })?;
        let _ = self.writer.flush();
        let mut resp = String::new();
        self.reader
            .read_line(&mut resp)
            .map_err(|_| BusError::Timeout {
                bus: spider_core::UartBusId::Left,
                servo_id: 0,
            })?;
        let st: MujocoState = serde_json::from_str(resp.trim()).map_err(|_| BusError::MalformedPacket {
            bus: spider_core::UartBusId::Left,
        })?;
        self.last_pos = st.joint_pos;
        self.last_vel = st.joint_vel;
        self.last_quat = st.imu_quat;
        self.last_gyro = st.gyro;
        self.last_grav = st.projected_gravity;
        self.has_state = true;
        Ok(())
    }
}

impl ActuatorBus for MujocoBridgeBus {
    fn name(&self) -> &'static str {
        "MujocoBridgeBus"
    }
    fn read_fast(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        if !self.has_state {
            self.rpc_op(r#"{"op":"state"}"#)?;
        }
        out.joint_pos = self.last_pos;
        out.joint_vel = self.last_vel;
        Ok(())
    }
    fn read_slow(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        out.bus_voltage_v = 12.0;
        out.temperatures_c = [32.0; NUM_DOF];
        out.currents_a = [0.3; NUM_DOF];
        Ok(())
    }
    fn write_positions(&mut self, targets_rad: &[f32; NUM_DOF]) -> Result<(), BusError> {
        if !self.torque_enabled {
            return Ok(());
        }
        let payload = serde_json::json!({"op": "step", "targets": targets_rad.as_slice()});
        self.rpc_op(&payload.to_string())
    }
    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        self.torque_enabled = enabled;
        Ok(())
    }
}

enum CtrlMsg {
    Init(tokio::sync::oneshot::Sender<Result<(), String>>),
    Relax(tokio::sync::oneshot::Sender<Result<(), String>>),
    CalibZeros(tokio::sync::oneshot::Sender<Result<[u16; NUM_DOF], String>>),
    Logs(tokio::sync::oneshot::Sender<Vec<EventRecord>>),
    Blackbox(tokio::sync::oneshot::Sender<Vec<BlackboxSample>>),
    Command(CommandIntent),
}

struct SharedState {
    health: ArcSwap<HealthReport>,
    telemetry: ArcSwap<Option<TelemetryFrame>>,
    telemetry_tx: broadcast::Sender<TelemetryFrame>,
    safe_to_restart: AtomicBool,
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
    let read_opt = |p: &Option<PathBuf>| -> Result<Option<Vec<u8>>, String> {
        match p {
            Some(path) => std::fs::read(path)
                .map(Some)
                .map_err(|e| format!("Failed reading {}: {e}", path.display())),
            None => Ok(None),
        }
    };
    let policy_bytes = match read_opt(&args.policy) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let prowl_bytes = read_opt(&args.prowl).unwrap_or(None);
    let threat_bytes = read_opt(&args.threat).unwrap_or(None);
    let climb_bytes = read_opt(&args.climb).unwrap_or(None);
    let nav_bytes = read_opt(&args.nav_policy).unwrap_or(None);

    let bus = match args.bus {
        BusKind::Mock => SimBus::Mock(MockSimBus::default()),
        BusKind::Mujoco => match MujocoBridgeBus::connect(&args.mujoco_addr) {
            Ok(b) => SimBus::Mujoco(b),
            Err(e) => {
                eprintln!("Failed connecting to MuJoCo bridge: {e}");
                return ExitCode::from(2);
            }
        },
    };

    let listener = match TcpListener::bind(&args.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Bind failed on {}: {e}", args.listen);
            return ExitCode::from(1);
        }
    };

    let (tel_tx, _) = broadcast::channel(128);
    let shared = Arc::new(SharedState {
        health: ArcSwap::from_pointee(HealthReport::default()),
        telemetry: ArcSwap::from_pointee(None),
        telemetry_tx: tel_tx,
        safe_to_restart: AtomicBool::new(true),
    });

    let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<CtrlMsg>(64);

    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("spider-sim-50hz".to_owned())
            .spawn(move || {
                let mut ctrl = HexapodController::new(bus, SafetyConfig::default(), 500);
                if let Some(b) = policy_bytes.as_deref() {
                    ctrl.register_skill(SkillSlot::Walk, PolicyRunner::from_spol_bytes(b, None).expect("valid walk .spol"));
                }
                if let Some(b) = prowl_bytes.as_deref() {
                    ctrl.register_skill(SkillSlot::Prowl, PolicyRunner::from_spol_bytes(b, None).expect("valid prowl .spol"));
                }
                if let Some(b) = threat_bytes.as_deref() {
                    ctrl.register_skill(SkillSlot::Threat, PolicyRunner::from_spol_bytes(b, None).expect("valid threat .spol"));
                }
                if let Some(b) = climb_bytes.as_deref() {
                    ctrl.register_skill(SkillSlot::Climb, PolicyRunner::from_spol_bytes(b, None).expect("valid climb .spol"));
                }
                if let Some(b) = nav_bytes.as_deref() {
                    ctrl.set_nav_policy(PolicyRunner::from_spol_bytes(b, None).expect("valid nav .spol"));
                    ctrl.set_nav_enabled(true);
                }

                let period = Duration::from_secs_f32(POLICY_DT_S);
                let started = Instant::now();
                let mut next_tick = started + period;
                let mut window_start = started;
                let mut window_ticks: u32 = 0;
                let mut measured_hz = 50.0_f32;

                loop {
                    let now = Instant::now();
                    let now_ms = now.duration_since(started).as_millis() as u64;

                    while let Ok(msg) = ctrl_rx.try_recv() {
                        match msg {
                            CtrlMsg::Init(tx) => {
                                let r = ctrl.init_servos().map_err(|e| format!("{e:?}"));
                                let _ = tx.send(r);
                            }
                            CtrlMsg::Relax(tx) => {
                                let r = ctrl.relax().map_err(|e| format!("{e:?}"));
                                let _ = tx.send(r);
                            }
                            CtrlMsg::CalibZeros(tx) => {
                                let r = ctrl.calib_zeros(now_ms).map_err(|e| format!("{e:?}"));
                                let _ = tx.send(r);
                            }
                            CtrlMsg::Logs(tx) => {
                                let mut buf = vec![
                                    EventRecord {
                                        seq: 0,
                                        t_ms: 0,
                                        level: LogLevel::Info,
                                        kind: EventKind::Boot,
                                        detail_code: 0,
                                        suppressed: 0,
                                    };
                                    64
                                ];
                                let n = ctrl.copy_events(&mut buf);
                                buf.truncate(n);
                                let _ = tx.send(buf);
                            }
                            CtrlMsg::Blackbox(tx) => {
                                let mut buf = vec![
                                    BlackboxSample {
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
                                    250
                                ];
                                let n = ctrl.copy_blackbox(&mut buf);
                                buf.truncate(n);
                                let _ = tx.send(buf);
                            }
                            CtrlMsg::Command(cmd) => {
                                ctrl.submit_command(cmd, now_ms);
                            }
                        }
                    }

                    let sensor = ctrl.bus_mut().latest_sensor((now_ms as f32) * 0.001);
                    let (tel, health) = ctrl.step(&sensor, now_ms, measured_hz);

                    let safe = matches!(tel.mode, ControlMode::Stand | ControlMode::Relax);
                    sh.safe_to_restart.store(safe, Ordering::Relaxed);
                    sh.health.store(Arc::new(health));
                    sh.telemetry.store(Arc::new(Some(tel)));
                    let _ = sh.telemetry_tx.send(tel);

                    window_ticks += 1;
                    let w_elapsed = window_start.elapsed().as_secs_f32();
                    if w_elapsed >= 1.0 {
                        measured_hz = (window_ticks as f32) / w_elapsed;
                        window_ticks = 0;
                        window_start = Instant::now();
                    }

                    // Monotonic Skip deadline scheduler (no drift, no burst)
                    let after = Instant::now();
                    if next_tick > after {
                        std::thread::sleep(next_tick - after);
                        next_tick += period;
                    } else {
                        next_tick = after + period;
                    }
                }
            })
            .expect("spawn 50Hz thread");
    }

    tracing::info!(listen = %args.listen, "spider_sim ready");
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let _ = stream.set_nodelay(true);
                let sh = shared.clone();
                let tx = ctrl_tx.clone();
                tokio::spawn(async move {
                    handle_client(stream, sh, tx).await;
                });
            }
            Err(e) => {
                tracing::warn!(error = %e, "accept error");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

async fn write_line<W: tokio::io::AsyncWrite + Unpin, T: serde::Serialize>(
    w: &mut W,
    msg: &T,
) -> std::io::Result<()> {
    let s = format!("{}\n", serde_json::to_string(msg).unwrap());
    w.write_all(s.as_bytes()).await?;
    w.flush().await
}

async fn handle_client(
    stream: AsyncTcpStream,
    shared: Arc<SharedState>,
    ctrl_tx: mpsc::Sender<CtrlMsg>,
) {
    let (r, mut w) = tokio::io::split(stream);
    let mut reader = AsyncBufReader::new(r);
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let _ = write_line(&mut w, &Response::err(None, RpcError::new(code::PARSE_ERROR, e.to_string()))).await;
                continue;
            }
        };
        let id = req.id.clone();
        match req.as_call() {
            Err(err) => {
                let _ = write_line(&mut w, &Response::err(id, err)).await;
            }
            Ok(Call::Health) => {
                let h = shared.health.load();
                let _ = write_line(&mut w, &Response::ok(id, h.as_ref())).await;
            }
            Ok(Call::State) => {
                let st = shared.telemetry.load();
                let _ = write_line(&mut w, &Response::ok(id, st.as_ref())).await;
            }
            Ok(Call::SafeToRestart) => {
                let safe = shared.safe_to_restart.load(Ordering::Relaxed);
                let _ = write_line(
                    &mut w,
                    &Response::ok(
                        id,
                        &SafeToRestartResult {
                            safe,
                            reason: if safe { "standing/relaxed".into() } else { "robot moving".into() },
                        },
                    ),
                )
                .await;
            }
            Ok(Call::SetCommand(cmd)) => {
                let _ = ctrl_tx.send(CtrlMsg::Command(cmd)).await;
                if id.is_some() {
                    let _ = write_line(
                        &mut w,
                        &Response::ok(
                            id,
                            &ActionResult {
                                accepted: true,
                                message: "command updated".into(),
                            },
                        ),
                    )
                    .await;
                }
            }
            Ok(Call::Init) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(CtrlMsg::Init(tx)).await;
                let msg = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(()))) => ActionResult {
                        accepted: true,
                        message: "torque enabled, ramping to default_pose".into(),
                    },
                    Ok(Ok(Err(e))) => ActionResult { accepted: false, message: e },
                    _ => ActionResult {
                        accepted: false,
                        message: "init timeout".into(),
                    },
                };
                let _ = write_line(&mut w, &Response::ok(id, &msg)).await;
            }
            Ok(Call::Relax) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(CtrlMsg::Relax(tx)).await;
                let msg = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(()))) => ActionResult {
                        accepted: true,
                        message: "torque disabled".into(),
                    },
                    Ok(Ok(Err(e))) => ActionResult { accepted: false, message: e },
                    _ => ActionResult {
                        accepted: false,
                        message: "relax timeout".into(),
                    },
                };
                let _ = write_line(&mut w, &Response::ok(id, &msg)).await;
            }
            Ok(Call::Logs) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(CtrlMsg::Logs(tx)).await;
                let events = tokio::time::timeout(Duration::from_millis(500), rx)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default();
                let _ = write_line(&mut w, &Response::ok(id, &events)).await;
            }
            Ok(Call::Blackbox) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(CtrlMsg::Blackbox(tx)).await;
                let samples = tokio::time::timeout(Duration::from_millis(500), rx)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default();
                let _ = write_line(&mut w, &Response::ok(id, &samples)).await;
            }
            Ok(Call::CalibZeros) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(CtrlMsg::CalibZeros(tx)).await;
                let res = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(zero_ticks))) => CalibZerosResult {
                        accepted: true,
                        zero_ticks,
                        message: "calibrated 18 servo zeros".into(),
                    },
                    Ok(Ok(Err(e))) => CalibZerosResult {
                        accepted: false,
                        zero_ticks: [2048; NUM_DOF],
                        message: e,
                    },
                    _ => CalibZerosResult {
                        accepted: false,
                        zero_ticks: [2048; NUM_DOF],
                        message: "calib timeout".into(),
                    },
                };
                let _ = write_line(&mut w, &Response::ok(id, &res)).await;
            }
            Ok(Call::CalibTof) => {
                let _ = write_line(
                    &mut w,
                    &Response::ok(
                        id,
                        &ActionResult {
                            accepted: true,
                            message: "ToF baseline noted".into(),
                        },
                    ),
                )
                .await;
            }
            Ok(Call::Subscribe) => {
                let _ = write_line(
                    &mut w,
                    &Response::ok(
                        id,
                        &ActionResult {
                            accepted: true,
                            message: "subscribed".into(),
                        },
                    ),
                )
                .await;
                let mut rx = shared.telemetry_tx.subscribe();
                loop {
                    match rx.recv().await {
                        Ok(frame) => {
                            if write_line(&mut w, &Request::notify_telemetry(&frame))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => return,
                    }
                }
            }
        }
    }
}
