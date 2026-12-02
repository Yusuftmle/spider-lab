//! `robotd` — 50 Hz Motor Control, SealedBundle Boot Gate & Safety Authority.
//!
//! Only this process owns `ActuatorBus` (wrapped inside `SafetyGuard`).
//! Subscribes asynchronously to `sensord` so a frozen or crashed sensor daemon marks
//! `sensor_stale = true` without ever blocking or crashing the 50 Hz motor loop.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use clap::{Parser, ValueEnum};
use proto::{
    ActionResult, Call, ControlMode, Endpoint, HealthResult, HelloResult, Id, Notification,
    Request, Response, RpcError, SensorFrame, SetCommandParams, TelemetryFrame, code, monotonic_ns,
    transport::{IpcListener, IpcStream, connect},
};
use robot_core::{
    ActuatorBus, Esp32BridgeBus, JsonMlpRunner, MockSimBus, ObservationInput, PolicyArtifact,
    PolicyRunner, SafetyConfig, SafetyGuard, SealedBundle, Sts3215Bus, build_observation_vector,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{broadcast, mpsc};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BusKind {
    Sim,
    Sts3215,
    Esp32,
}

#[derive(Parser, Debug)]
#[command(name = "robotd", about = "50 Hz Robot Control Daemon")]
struct Args {
    /// Path to sealed bundle release directory (must contain bundle.seal.json)
    #[arg(long)]
    bundle: PathBuf,

    /// IPC listen endpoint (e.g. 127.0.0.1:9101 on Windows or /run/robotd.sock on Linux)
    #[arg(long, default_value = "127.0.0.1:9101")]
    listen: String,

    /// Optional sensord endpoint to subscribe for sensor.frame notifications
    #[arg(long, default_value = "127.0.0.1:9102")]
    sensor_addr: String,

    /// Actuator bus backend
    #[arg(long, value_enum, default_value = "sim")]
    bus: BusKind,

    /// Serial port path for esp32 or left STS3215 UART
    #[arg(long, default_value = "/dev/ttyACM0")]
    port_left: String,

    /// Serial port path for right STS3215 UART
    #[arg(long, default_value = "/dev/ttyACM1")]
    port_right: String,

    /// Serial baudrate
    #[arg(long, default_value_t = 1_000_000)]
    baud: u32,
}

#[derive(Debug, Clone)]
struct StampedCommand {
    params: SetCommandParams,
    at: Instant,
}

#[derive(Debug, Clone)]
struct LatestSensor {
    frame: SensorFrame,
    received_at: Instant,
}

enum ControlMsg {
    InitServos(tokio::sync::oneshot::Sender<Result<(), String>>),
    Relax(tokio::sync::oneshot::Sender<Result<(), String>>),
    LoadPolicy {
        slot: String,
        path: PathBuf,
        reply: tokio::sync::oneshot::Sender<Result<(), String>>,
    },
}

struct SharedState {
    robot_id: String,
    robot_hash: String,
    bus_backend: String,
    healthy: AtomicBool,
    degraded: AtomicBool,
    sensor_stale: AtomicBool,
    achieved_hz_bits: AtomicU64,
    bus_voltage_bits: AtomicU64,
    policy_slot: ArcSwap<String>,
    reason: ArcSwap<Option<String>>,
    latest_telemetry: ArcSwap<Option<TelemetryFrame>>,
    telemetry_tx: broadcast::Sender<TelemetryFrame>,
    cmd_slot: ArcSwap<StampedCommand>,
    sensor_slot: ArcSwap<LatestSensor>,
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

    // FAIL-CLOSED BOOT GATE: refuse to start or power actuators if seal/hash/physics fails
    let bundle = match SealedBundle::load(&args.bundle) {
        Ok(b) => b,
        Err(e) => {
            tracing::error!(error = %e, bundle = %args.bundle.display(), "BOOT GATE REFUSED");
            eprintln!("[BOOT_GATE_REFUSED] {e}");
            return ExitCode::from(2);
        }
    };

    let walk_artifact = match bundle.policies.get("walk").or_else(|| bundle.policies.values().next()) {
        Some(a) => a.clone(),
        None => {
            eprintln!("[BOOT_GATE_REFUSED] no policy found in sealed bundle");
            return ExitCode::from(2);
        }
    };

    let runner = match JsonMlpRunner::from_artifact(&walk_artifact, Some(&bundle.robot_hash)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[BOOT_GATE_REFUSED] failed compiling policy: {e}");
            return ExitCode::from(2);
        }
    };

    let bus: Box<dyn ActuatorBus> = match args.bus {
        BusKind::Sim => Box::new(MockSimBus::from_robot_spec(&bundle.robot_spec)),
        BusKind::Sts3215 => {
            let mut ports = HashMap::new();
            ports.insert("uart1_left".to_owned(), args.port_left.clone());
            ports.insert("uart2_right".to_owned(), args.port_right.clone());
            let mut b = Sts3215Bus::from_robot_spec(&bundle.robot_spec, ports, args.baud);
            if let Err(e) = b.connect() {
                eprintln!("[BOOT_GATE_REFUSED] STS3215 bus connect failed: {e}");
                return ExitCode::from(3);
            }
            Box::new(b)
        }
        BusKind::Esp32 => {
            let mut b = Esp32BridgeBus::from_robot_spec(&bundle.robot_spec, &args.port_left, args.baud);
            if let Err(e) = b.connect() {
                eprintln!("[BOOT_GATE_REFUSED] ESP32 bridge connect failed: {e}");
                return ExitCode::from(3);
            }
            Box::new(b)
        }
    };

    let endpoint = match Endpoint::parse(&args.listen) {
        Ok(ep) => ep,
        Err(e) => {
            eprintln!("Invalid listen endpoint: {e}");
            return ExitCode::from(1);
        }
    };
    let listener = match IpcListener::bind(&endpoint).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed binding {}: {e}", args.listen);
            return ExitCode::from(1);
        }
    };

    let (telemetry_tx, _) = broadcast::channel(128);
    let shared = Arc::new(SharedState {
        robot_id: bundle.robot_spec.name.clone(),
        robot_hash: bundle.robot_hash.clone(),
        bus_backend: bus.name().to_owned(),
        healthy: AtomicBool::new(true),
        degraded: AtomicBool::new(false),
        sensor_stale: AtomicBool::new(true),
        achieved_hz_bits: AtomicU64::new(0.0_f64.to_bits()),
        bus_voltage_bits: AtomicU64::new(12.0_f64.to_bits()),
        policy_slot: ArcSwap::from_pointee("walk".to_owned()),
        reason: ArcSwap::from_pointee(None),
        latest_telemetry: ArcSwap::from_pointee(None),
        telemetry_tx,
        cmd_slot: ArcSwap::from_pointee(StampedCommand {
            params: SetCommandParams {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Stand,
            },
            at: Instant::now() - Duration::from_secs(10),
        }),
        sensor_slot: ArcSwap::from_pointee(LatestSensor {
            frame: SensorFrame {
                seq: 0,
                t_ns: 0,
                imu_quat: [1.0, 0.0, 0.0, 0.0],
                imu_gyro: [0.0, 0.0, 0.0],
                projected_gravity: [0.0, 0.0, -1.0],
                tof_grid_mm: None,
                thermal_max_c: None,
                stale: true,
            },
            received_at: Instant::now() - Duration::from_secs(10),
        }),
    });

    tracing::info!(
        robot = %bundle.robot_spec.name,
        dof = bundle.robot_spec.num_dof(),
        hz = bundle.robot_spec.control.policy_hz(),
        bus = bus.name(),
        listen = %args.listen,
        "robotd sealed boot gate PASSED"
    );

    // Isolated sensor subscriber task
    if let Ok(sensor_ep) = Endpoint::parse(&args.sensor_addr) {
        let sh = shared.clone();
        tokio::spawn(async move {
            sensor_subscriber_loop(sensor_ep, sh).await;
        });
    }

    let (ctrl_tx, ctrl_rx) = mpsc::channel::<ControlMsg>(32);

    // Deterministic 50 Hz control thread
    {
        let sh = shared.clone();
        let spec = bundle.robot_spec.clone();
        let hash = bundle.robot_hash.clone();
        std::thread::Builder::new()
            .name("robotd-50hz".to_owned())
            .spawn(move || control_loop(bus, spec, hash, walk_artifact, runner, sh, ctrl_rx))
            .expect("spawn robotd control thread");
    }

    loop {
        match listener.accept().await {
            Ok(stream) => {
                let sh = shared.clone();
                let tx = ctrl_tx.clone();
                tokio::spawn(async move {
                    handle_client(stream, sh, tx).await;
                });
            }
            Err(e) => {
                tracing::warn!(error = %e, "accept error");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

async fn sensor_subscriber_loop(ep: Endpoint, shared: Arc<SharedState>) {
    loop {
        match connect(&ep).await {
            Ok(stream) => {
                let (r, mut w) = tokio::io::split(stream);
                let sub = Request::call(Id::Number(1), &Call::Subscribe);
                if let Ok(line) = serde_json::to_string(&sub) {
                    let _ = w.write_all(format!("{line}\n").as_bytes()).await;
                }
                let mut reader = BufReader::new(r);
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if let Ok(req) = serde_json::from_str::<Request>(buf.trim()) {
                                if let Ok(Notification::SensorFrame(frame)) = req.as_notification() {
                                    shared.sensor_slot.store(Arc::new(LatestSensor {
                                        frame,
                                        received_at: Instant::now(),
                                    }));
                                }
                            }
                        }
                    }
                }
            }
            Err(_) => {}
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[derive(Debug, Default, Clone)]
struct LoopFaultState {
    bus_fault: Option<String>,
    safety_fault: Option<String>,
    policy_fault: Option<String>,
    loop_slow_fault: Option<String>,
    sensor_stale: bool,
}

impl LoopFaultState {
    fn is_healthy(&self) -> bool {
        self.bus_fault.is_none()
            && self.safety_fault.is_none()
            && self.loop_slow_fault.is_none()
    }

    fn is_degraded(&self) -> bool {
        self.sensor_stale
            || self.policy_fault.is_some()
            || self.safety_fault.is_some()
    }

    fn reason(&self) -> Option<String> {
        self.bus_fault
            .clone()
            .or_else(|| self.safety_fault.clone())
            .or_else(|| self.policy_fault.clone())
            .or_else(|| self.loop_slow_fault.clone())
    }

    fn sync_to(&self, shared: &SharedState) {
        shared
            .sensor_stale
            .store(self.sensor_stale, Ordering::Relaxed);
        shared.healthy.store(self.is_healthy(), Ordering::Relaxed);
        shared.degraded.store(self.is_degraded(), Ordering::Relaxed);
        shared.reason.store(Arc::new(self.reason()));
    }
}

fn update_rate_fault(
    faults: &mut LoopFaultState,
    shared: &SharedState,
    measured_hz: f64,
    target_hz: f64,
) {
    shared
        .achieved_hz_bits
        .store(measured_hz.to_bits(), Ordering::Relaxed);
    if measured_hz < target_hz * 0.70 {
        faults.loop_slow_fault = Some(format!(
            "control_loop_slow ({measured_hz:.1} Hz < {target_hz:.1} Hz)"
        ));
    } else {
        faults.loop_slow_fault = None;
    }
    faults.sync_to(shared);
}

#[allow(clippy::too_many_arguments)]
fn step_control_tick(
    safety: &mut SafetyGuard,
    robot_spec: &robot_core::RobotSpec,
    robot_hash: &str,
    active_artifact: &PolicyArtifact,
    runner: &mut JsonMlpRunner,
    shared: &SharedState,
    faults: &mut LoopFaultState,
    last_action: &mut [f64],
    seq: &mut u64,
    window_ticks: &mut u64,
    window_start: &mut Instant,
    started: Instant,
    tick_start: Instant,
    period: Duration,
    hz: f64,
) {
    let sensor = shared.sensor_slot.load();
    let sensor_age = tick_start.duration_since(sensor.received_at);
    let stale = sensor.frame.stale || sensor_age > Duration::from_millis(250);
    faults.sensor_stale = stale;
    faults.policy_fault = None;
    faults.safety_fault = None;

    let grav = if stale {
        [0.0, 0.0, -1.0]
    } else {
        sensor.frame.projected_gravity
    };
    let gyro = if stale {
        [0.0, 0.0, 0.0]
    } else {
        sensor.frame.imu_gyro
    };
    safety.observe_imu(grav, period);
    if safety.fallen() {
        faults.safety_fault = Some("safety_fault: fallen".to_owned());
    }

    let fb = match safety.read_feedback() {
        Ok(f) => f,
        Err(e) => {
            faults.bus_fault = Some(format!("bus_read_error: {e}"));
            *window_ticks += 1;
            let elapsed_w = window_start.elapsed().as_secs_f64();
            if elapsed_w >= 1.0 {
                let measured_hz = (*window_ticks as f64) / elapsed_w;
                update_rate_fault(faults, shared, measured_hz, hz);
                *window_ticks = 0;
                *window_start = Instant::now();
            } else {
                faults.sync_to(shared);
            }
            return;
        }
    };
    shared
        .bus_voltage_bits
        .store(fb.bus_voltage_v.to_bits(), Ordering::Relaxed);

    let stamped = shared.cmd_slot.load();
    let (gated_cmd, deadman_limit) =
        safety.gate_command(stamped.params.clone(), tick_start.duration_since(stamped.at));

    let obs_input = ObservationInput {
        base_ang_vel: gyro,
        projected_gravity: grav,
        cmd_vel: [gated_cmd.vx, gated_cmd.vy, gated_cmd.wz],
        cmd_pose: [0.0, 0.0, 0.0, 0.0],
        joint_pos: fb.joint_pos.clone(),
        joint_vel: fb.joint_vel.clone(),
        last_action: last_action.to_vec(),
        time_s: started.elapsed().as_secs_f64(),
        elevation_grid: None,
    };

    let mut goals = robot_spec.default_pose.clone();
    if !stale && !safety.fallen() && !matches!(gated_cmd.mode, ControlMode::Stand | ControlMode::Relax) {
        match build_observation_vector(
            &active_artifact.manifest.obs_spec,
            &robot_spec.default_pose,
            &obs_input,
        ) {
            Ok(obs_vec) => match runner.forward(&obs_vec) {
                Ok(act) => {
                    if act.len() != goals.len() {
                        faults.policy_fault = Some(format!(
                            "policy_action_dim_mismatch: expected {}, got {}",
                            goals.len(),
                            act.len()
                        ));
                    } else {
                        let scale = runner.action_scale();
                        for i in 0..goals.len() {
                            let a = act[i] as f64;
                            last_action[i] = a;
                            goals[i] = robot_spec.default_pose[i] + a * scale;
                        }
                    }
                }
                Err(e) => {
                    faults.policy_fault = Some(format!("policy_forward_error: {e}"));
                    tracing::warn!(error = %e, "policy forward failed; holding default_pose");
                }
            },
            Err(e) => {
                faults.policy_fault = Some(format!("obs_error: {e}"));
                tracing::warn!(error = %e, "observation build failed; holding default_pose");
            }
        }
    }

    match safety.apply(&goals, fb.bus_voltage_v, gated_cmd.mode) {
        Ok(mut verdict) => {
            faults.bus_fault = None;
            if let Some(d_lim) = deadman_limit {
                verdict.limits.push(d_lim);
            }
            let mut s_faults: Vec<&str> = Vec::new();
            if verdict.fallen || verdict.limits.iter().any(|l| l == "fallen") {
                s_faults.push("fallen");
            }
            if verdict.limits.iter().any(|l| l == "not_finite") {
                s_faults.push("not_finite");
            }
            if verdict.limits.iter().any(|l| l == "low_voltage") {
                s_faults.push("low_voltage");
            }
            if !s_faults.is_empty() {
                faults.safety_fault = Some(format!("safety_fault: {}", s_faults.join(",")));
            }

            *seq += 1;
            *window_ticks += 1;
            let elapsed_w = window_start.elapsed().as_secs_f64();
            if elapsed_w >= 1.0 {
                let measured_hz = (*window_ticks as f64) / elapsed_w;
                update_rate_fault(faults, shared, measured_hz, hz);
                *window_ticks = 0;
                *window_start = Instant::now();
            } else {
                faults.sync_to(shared);
            }

            let loop_hz = f64::from_bits(shared.achieved_hz_bits.load(Ordering::Relaxed));
            let frame = TelemetryFrame {
                seq: *seq,
                t_ns: monotonic_ns(),
                robot_id: robot_spec.name.clone(),
                robot_hash: robot_hash.to_owned(),
                mode: gated_cmd.mode,
                healthy: faults.is_healthy(),
                bus_voltage_v: fb.bus_voltage_v,
                joint_pos: fb.joint_pos,
                joint_targets: verdict.targets_written,
                sensor_stale: stale,
                safety_limits: verdict.limits,
                loop_hz,
            };
            shared.latest_telemetry.store(Arc::new(Some(frame.clone())));
            let _ = shared.telemetry_tx.send(frame);
        }
        Err(e) => {
            faults.bus_fault = Some(format!("bus_write_error: {e}"));
            tracing::error!(error = %e, "actuator bus write failed");
            *window_ticks += 1;
            let elapsed_w = window_start.elapsed().as_secs_f64();
            if elapsed_w >= 1.0 {
                let measured_hz = (*window_ticks as f64) / elapsed_w;
                update_rate_fault(faults, shared, measured_hz, hz);
                *window_ticks = 0;
                *window_start = Instant::now();
            } else {
                faults.sync_to(shared);
            }
        }
    }
}

fn control_loop(
    bus: Box<dyn ActuatorBus>,
    robot_spec: robot_core::RobotSpec,
    robot_hash: String,
    mut active_artifact: PolicyArtifact,
    mut runner: JsonMlpRunner,
    shared: Arc<SharedState>,
    mut ctrl_rx: mpsc::Receiver<ControlMsg>,
) {
    let hz = robot_spec.control.policy_hz();
    let period = Duration::from_secs_f64(1.0 / hz.max(1.0));
    let mut safety = SafetyGuard::new(bus, robot_spec.clone(), SafetyConfig::default());
    let mut last_action = vec![0.0_f64; robot_spec.num_dof()];
    let mut seq: u64 = 0;
    let started = Instant::now();
    let mut window_start = Instant::now();
    let mut window_ticks: u64 = 0;
    let mut faults = LoopFaultState::default();

    loop {
        let tick_start = Instant::now();

        while let Ok(msg) = ctrl_rx.try_recv() {
            match msg {
                ControlMsg::InitServos(reply) => {
                    let res = safety.init_servos().map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
                ControlMsg::Relax(reply) => {
                    let res = safety.soft_relax().map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
                ControlMsg::LoadPolicy { slot, path, reply } => {
                    let res = (|| -> Result<(), String> {
                        let art = PolicyArtifact::from_file(&path).map_err(|e| e.to_string())?;
                        let art_hz = art.manifest.control.policy_hz();
                        if (art_hz - hz).abs() > 1e-3 {
                            return Err(format!("policy_hz {art_hz} != robot control hz {hz}"));
                        }
                        let next_runner = JsonMlpRunner::from_artifact(&art, Some(&robot_hash))
                            .map_err(|e| e.to_string())?;
                        if next_runner.action_len() != robot_spec.num_dof() {
                            return Err(format!(
                                "action_len {} != num_dof {}",
                                next_runner.action_len(),
                                robot_spec.num_dof()
                            ));
                        }
                        let dry_input = ObservationInput {
                            base_ang_vel: [0.0; 3],
                            projected_gravity: [0.0, 0.0, -1.0],
                            cmd_vel: [0.0; 3],
                            cmd_pose: [0.0; 4],
                            joint_pos: robot_spec.default_pose.clone(),
                            joint_vel: vec![0.0; robot_spec.num_dof()],
                            last_action: vec![0.0; robot_spec.num_dof()],
                            time_s: 0.0,
                            elevation_grid: None,
                        };
                        build_observation_vector(
                            &art.manifest.obs_spec,
                            &robot_spec.default_pose,
                            &dry_input,
                        )
                        .map_err(|e| e.to_string())?;
                        active_artifact = art;
                        runner = next_runner;
                        shared.policy_slot.store(Arc::new(slot));
                        Ok(())
                    })();
                    let _ = reply.send(res);
                }
            }
        }

        step_control_tick(
            &mut safety,
            &robot_spec,
            &robot_hash,
            &active_artifact,
            &mut runner,
            &shared,
            &mut faults,
            &mut last_action,
            &mut seq,
            &mut window_ticks,
            &mut window_start,
            started,
            tick_start,
            period,
            hz,
        );

        let spent = tick_start.elapsed();
        if spent < period {
            std::thread::sleep(period - spent);
        }
    }
}

async fn write_json_line<W: tokio::io::AsyncWrite + Unpin, T: serde::Serialize>(
    w: &mut W,
    msg: &T,
) -> std::io::Result<()> {
    let line = format!("{}\n", serde_json::to_string(msg).unwrap());
    w.write_all(line.as_bytes()).await?;
    w.flush().await
}

async fn handle_client(stream: IpcStream, shared: Arc<SharedState>, ctrl_tx: mpsc::Sender<ControlMsg>) {
    let (r, mut w) = tokio::io::split(stream);
    let mut reader = BufReader::new(r);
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
                let _ = write_json_line(&mut w, &Response::err(None, RpcError::new(code::PARSE_ERROR, e.to_string()))).await;
                continue;
            }
        };
        let id = req.id.clone();
        match req.as_call() {
            Err(err) => {
                let _ = write_json_line(&mut w, &Response::err(id, err)).await;
            }
            Ok(Call::Hello(_)) => {
                let res = HelloResult {
                    service: "robotd".into(),
                    api_version: proto::API_VERSION,
                    robot_id: shared.robot_id.clone(),
                    robot_hash: shared.robot_hash.clone(),
                };
                let _ = write_json_line(&mut w, &Response::ok(id, &res)).await;
            }
            Ok(Call::GetHealth) => {
                let res = HealthResult {
                    healthy: shared.healthy.load(Ordering::Relaxed),
                    degraded: shared.degraded.load(Ordering::Relaxed),
                    robot_id: shared.robot_id.clone(),
                    robot_hash: shared.robot_hash.clone(),
                    bus_backend: shared.bus_backend.clone(),
                    loop_hz: f64::from_bits(shared.achieved_hz_bits.load(Ordering::Relaxed)),
                    sensor_stale: shared.sensor_stale.load(Ordering::Relaxed),
                    bus_voltage_v: f64::from_bits(shared.bus_voltage_bits.load(Ordering::Relaxed)),
                    policy_slot: shared.policy_slot.load().as_ref().clone(),
                    reason: shared.reason.load().as_ref().clone(),
                };
                let _ = write_json_line(&mut w, &Response::ok(id, &res)).await;
            }
            Ok(Call::SetCommand(params)) => {
                shared.cmd_slot.store(Arc::new(StampedCommand {
                    params,
                    at: Instant::now(),
                }));
                if id.is_some() {
                    let _ = write_json_line(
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
            Ok(Call::InitServos) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(ControlMsg::InitServos(tx)).await;
                let msg = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(()))) => ActionResult {
                        accepted: true,
                        message: "servos initialized at default_pose".into(),
                    },
                    Ok(Ok(Err(e))) => ActionResult {
                        accepted: false,
                        message: e,
                    },
                    Ok(Err(e)) => ActionResult {
                        accepted: false,
                        message: e.to_string(),
                    },
                    Err(_) => ActionResult {
                        accepted: false,
                        message: "control loop timeout waiting for init_servos".into(),
                    },
                };
                let _ = write_json_line(&mut w, &Response::ok(id, &msg)).await;
            }
            Ok(Call::Relax) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx.send(ControlMsg::Relax(tx)).await;
                let msg = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(()))) => ActionResult {
                        accepted: true,
                        message: "torque disabled (relaxed)".into(),
                    },
                    Ok(Ok(Err(e))) => ActionResult {
                        accepted: false,
                        message: e,
                    },
                    Ok(Err(e)) => ActionResult {
                        accepted: false,
                        message: e.to_string(),
                    },
                    Err(_) => ActionResult {
                        accepted: false,
                        message: "control loop timeout waiting for relax".into(),
                    },
                };
                let _ = write_json_line(&mut w, &Response::ok(id, &msg)).await;
            }
            Ok(Call::LoadPolicy(p)) => {
                let (tx, rx) = tokio::sync::oneshot::channel();
                let _ = ctrl_tx
                    .send(ControlMsg::LoadPolicy {
                        slot: p.slot,
                        path: PathBuf::from(p.path),
                        reply: tx,
                    })
                    .await;
                let resp = match tokio::time::timeout(Duration::from_millis(500), rx).await {
                    Ok(Ok(Ok(()))) => Response::ok(
                        id,
                        &ActionResult {
                            accepted: true,
                            message: "policy swapped".into(),
                        },
                    ),
                    Ok(Ok(Err(e))) => Response::err(id, RpcError::new(code::BOOT_GATE_REFUSED, e)),
                    Ok(Err(e)) => Response::err(id, RpcError::new(code::INTERNAL_ERROR, e.to_string())),
                    Err(_) => Response::err(
                        id,
                        RpcError::new(code::INTERNAL_ERROR, "control loop timeout waiting for load_policy"),
                    ),
                };
                let _ = write_json_line(&mut w, &resp).await;
            }
            Ok(Call::GetState) => {
                let st = shared.latest_telemetry.load();
                let _ = write_json_line(&mut w, &Response::ok(id, &st.as_ref())).await;
            }
            Ok(Call::Subscribe) => {
                let _ = write_json_line(
                    &mut w,
                    &Response::ok(
                        id,
                        &ActionResult {
                            accepted: true,
                            message: "subscribed to robot.telemetry".into(),
                        },
                    ),
                )
                .await;
                let mut rx = shared.telemetry_tx.subscribe();
                loop {
                    match rx.recv().await {
                        Ok(frame) => {
                            let note = Request::notify(&Notification::Telemetry(frame));
                            if write_json_line(&mut w, &note).await.is_err() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use robot_core::bundle::{ControlSpec, FrameSpec, JointSpec, RobotSpec};
    use robot_core::bus::{BusError, BusFeedback};
    use robot_core::policy::canonical_json_sha256;

    struct FailingWriteBus {
        num_dof: usize,
        fail_write: bool,
        voltage_v: f64,
        pos: Vec<f64>,
    }

    impl ActuatorBus for FailingWriteBus {
        fn name(&self) -> &str {
            "FailingWriteBus"
        }

        fn num_joints(&self) -> usize {
            self.num_dof
        }

        fn init_servos(&mut self, default_pose: &[f64]) -> Result<(), BusError> {
            self.pos = default_pose.to_vec();
            Ok(())
        }

        fn set_torque(&mut self, _enabled: bool) -> Result<(), BusError> {
            Ok(())
        }

        fn sync_read(&mut self) -> Result<BusFeedback, BusError> {
            Ok(BusFeedback {
                joint_pos: self.pos.clone(),
                joint_vel: vec![0.0; self.num_dof],
                bus_voltage_v: self.voltage_v,
                currents_a: vec![0.1; self.num_dof],
                temperatures_c: vec![30.0; self.num_dof],
            })
        }

        fn sync_write(&mut self, goal_positions_rad: &[f64]) -> Result<(), BusError> {
            if self.fail_write {
                return Err(BusError::Io {
                    port: "mock_uart".into(),
                    detail: "write timeout".into(),
                });
            }
            self.pos = goal_positions_rad.to_vec();
            Ok(())
        }

        fn relax(&mut self) -> Result<(), BusError> {
            Ok(())
        }
    }

    fn test_robot_spec() -> RobotSpec {
        RobotSpec {
            name: "test_bot".into(),
            schema_version: 1,
            units: "SI".into(),
            frame: FrameSpec {
                up: "+Z".into(),
                forward: "+X".into(),
            },
            joints: vec![
                JointSpec {
                    name: "j0".into(),
                    limit: [-1.0, 1.0],
                    kp: 30.0,
                    kd: 1.5,
                    effort_max: 2.94,
                    bus: None,
                    actuator_model: None,
                    servo_id: Some(1),
                    zero_tick: Some(2048),
                    direction: 1,
                },
                JointSpec {
                    name: "j1".into(),
                    limit: [-1.0, 1.0],
                    kp: 30.0,
                    kd: 1.5,
                    effort_max: 2.94,
                    bus: None,
                    actuator_model: None,
                    servo_id: Some(2),
                    zero_tick: Some(2048),
                    direction: 1,
                },
            ],
            default_pose: vec![0.0, 0.0],
            feet: vec!["f0".into()],
            control: ControlSpec {
                physics_dt: 0.005,
                decimation: 4,
            },
        }
    }

    fn test_policy(robot_hash: &str, obs_term: &str, obs_dim: usize) -> PolicyArtifact {
        let weights_val = serde_json::json!({
            "layer_0_w": [vec![0.0; obs_dim], vec![0.0; obs_dim]],
            "layer_0_b": [0.0, 0.0]
        });
        let w_sha = canonical_json_sha256(&weights_val).unwrap();
        serde_json::from_value(serde_json::json!({
            "manifest": {
                "schema_version": 1,
                "robot": "test_bot",
                "robot_hash": robot_hash,
                "obs_spec": [{"term": obs_term, "dim": obs_dim}],
                "action_spec": {"type": "pd_target_offset", "scale": 0.35, "clip": 1.0, "dim": 2},
                "normalizer": {"mean": vec![0.0; obs_dim], "var": vec![1.0; obs_dim], "eps": 1e-8},
                "control": {"physics_dt": 0.005, "decimation": 4},
                "network": {"layers": [{"type": "dense", "units": 2, "act": "linear"}]},
                "weights_sha256": w_sha
            },
            "weights": weights_val
        }))
        .unwrap()
    }

    fn make_shared(spec: &RobotSpec, hash: &str, mode: ControlMode, grav: [f64; 3]) -> Arc<SharedState> {
        let (telemetry_tx, _) = broadcast::channel(16);
        Arc::new(SharedState {
            robot_id: spec.name.clone(),
            robot_hash: hash.to_owned(),
            bus_backend: "FailingWriteBus".into(),
            healthy: AtomicBool::new(true),
            degraded: AtomicBool::new(false),
            sensor_stale: AtomicBool::new(false),
            achieved_hz_bits: AtomicU64::new(50.0_f64.to_bits()),
            bus_voltage_bits: AtomicU64::new(12.0_f64.to_bits()),
            policy_slot: ArcSwap::from_pointee("walk".into()),
            reason: ArcSwap::from_pointee(None),
            latest_telemetry: ArcSwap::from_pointee(None),
            telemetry_tx,
            cmd_slot: ArcSwap::from_pointee(StampedCommand {
                params: SetCommandParams {
                    vx: 0.2,
                    vy: 0.0,
                    wz: 0.0,
                    mode,
                },
                at: Instant::now(),
            }),
            sensor_slot: ArcSwap::from_pointee(LatestSensor {
                frame: SensorFrame {
                    seq: 1,
                    t_ns: 1,
                    imu_quat: [1.0, 0.0, 0.0, 0.0],
                    imu_gyro: [0.0, 0.0, 0.0],
                    projected_gravity: grav,
                    tof_grid_mm: None,
                    thermal_max_c: None,
                    stale: false,
                },
                received_at: Instant::now(),
            }),
        })
    }

    #[test]
    fn bus_write_failure_marks_unhealthy_and_rate_check_does_not_mask_it() {
        let spec = test_robot_spec();
        let hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
        let art = test_policy(hash, "joint_pos_rel", 2);
        let mut runner = JsonMlpRunner::from_artifact(&art, Some(hash)).unwrap();
        let bus = Box::new(FailingWriteBus {
            num_dof: 2,
            fail_write: true,
            voltage_v: 12.0,
            pos: vec![0.0, 0.0],
        });
        let mut safety = SafetyGuard::new(bus, spec.clone(), SafetyConfig::default());
        let shared = make_shared(&spec, hash, ControlMode::Walk, [0.0, 0.0, -1.0]);
        let mut faults = LoopFaultState::default();
        let mut last_action = vec![0.0, 0.0];
        let mut seq = 0;
        let mut window_ticks = 0;
        let mut window_start = Instant::now() - Duration::from_secs(2);
        let started = Instant::now();

        step_control_tick(
            &mut safety,
            &spec,
            hash,
            &art,
            &mut runner,
            &shared,
            &mut faults,
            &mut last_action,
            &mut seq,
            &mut window_ticks,
            &mut window_start,
            started,
            Instant::now(),
            Duration::from_millis(20),
            50.0,
        );

        assert!(!shared.healthy.load(Ordering::Relaxed));
        let reason = shared.reason.load().as_ref().clone().unwrap_or_default();
        assert!(reason.contains("bus_write_error"), "reason={reason}");

        // Even when measured_hz >= 50 * 0.70, active bus fault MUST NOT be masked!
        update_rate_fault(&mut faults, &shared, 50.0, 50.0);
        assert!(!shared.healthy.load(Ordering::Relaxed));
        let reason_after = shared.reason.load().as_ref().clone().unwrap_or_default();
        assert!(reason_after.contains("bus_write_error"), "reason={reason_after}");
    }

    #[test]
    fn obs_error_sets_degraded_and_records_reason() {
        let spec = test_robot_spec();
        let hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
        // Policy expects dim=3 for joint_pos_rel while robot has 2 DOF -> obs build error!
        let art = test_policy(hash, "joint_pos_rel", 3);
        let mut runner = JsonMlpRunner::from_artifact(&art, Some(hash)).unwrap();
        let bus = Box::new(FailingWriteBus {
            num_dof: 2,
            fail_write: false,
            voltage_v: 12.0,
            pos: vec![0.0, 0.0],
        });
        let mut safety = SafetyGuard::new(bus, spec.clone(), SafetyConfig::default());
        let shared = make_shared(&spec, hash, ControlMode::Walk, [0.0, 0.0, -1.0]);
        let mut faults = LoopFaultState::default();
        let mut last_action = vec![0.0, 0.0];
        let mut seq = 0;
        let mut window_ticks = 49;
        let mut window_start = Instant::now() - Duration::from_secs(1);
        let started = Instant::now();

        step_control_tick(
            &mut safety,
            &spec,
            hash,
            &art,
            &mut runner,
            &shared,
            &mut faults,
            &mut last_action,
            &mut seq,
            &mut window_ticks,
            &mut window_start,
            started,
            Instant::now(),
            Duration::from_millis(20),
            50.0,
        );

        assert!(shared.degraded.load(Ordering::Relaxed));
        let reason = shared.reason.load().as_ref().clone().unwrap_or_default();
        assert!(reason.contains("obs_error"), "reason={reason}");
    }

    #[test]
    fn policy_forward_error_sets_degraded_and_records_reason() {
        let spec = test_robot_spec();
        let hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
        let art = test_policy(hash, "joint_pos_rel", 2);
        let mut runner = JsonMlpRunner::from_artifact(&art, Some(hash)).unwrap();
        let bus = Box::new(FailingWriteBus {
            num_dof: 2,
            fail_write: false,
            voltage_v: 12.0,
            pos: vec![f64::NAN, 0.0], // triggers NonFinite inside runner.forward
        });
        let mut safety = SafetyGuard::new(bus, spec.clone(), SafetyConfig::default());
        let shared = make_shared(&spec, hash, ControlMode::Walk, [0.0, 0.0, -1.0]);
        let mut faults = LoopFaultState::default();
        let mut last_action = vec![0.0, 0.0];
        let mut seq = 0;
        let mut window_ticks = 49;
        let mut window_start = Instant::now() - Duration::from_secs(1);
        let started = Instant::now();

        step_control_tick(
            &mut safety,
            &spec,
            hash,
            &art,
            &mut runner,
            &shared,
            &mut faults,
            &mut last_action,
            &mut seq,
            &mut window_ticks,
            &mut window_start,
            started,
            Instant::now(),
            Duration::from_millis(20),
            50.0,
        );

        assert!(shared.degraded.load(Ordering::Relaxed));
        let reason = shared.reason.load().as_ref().clone().unwrap_or_default();
        assert!(reason.contains("policy_forward_error"), "reason={reason}");
    }

    #[test]
    fn safety_fault_is_not_masked_by_good_loop_rate() {
        let spec = test_robot_spec();
        let hash = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
        let art = test_policy(hash, "joint_pos_rel", 2);
        let mut runner = JsonMlpRunner::from_artifact(&art, Some(hash)).unwrap();
        let bus = Box::new(FailingWriteBus {
            num_dof: 2,
            fail_write: false,
            voltage_v: 8.5, // below SafetyConfig::default().min_voltage_v (9.6V)
            pos: vec![0.0, 0.0],
        });
        let mut safety = SafetyGuard::new(bus, spec.clone(), SafetyConfig::default());
        let shared = make_shared(&spec, hash, ControlMode::Stand, [0.0, 0.0, -1.0]);
        let mut faults = LoopFaultState::default();
        let mut last_action = vec![0.0, 0.0];
        let mut seq = 0;
        let mut window_ticks = 49;
        let mut window_start = Instant::now() - Duration::from_secs(1);
        let started = Instant::now();

        step_control_tick(
            &mut safety,
            &spec,
            hash,
            &art,
            &mut runner,
            &shared,
            &mut faults,
            &mut last_action,
            &mut seq,
            &mut window_ticks,
            &mut window_start,
            started,
            Instant::now(),
            Duration::from_millis(20),
            50.0,
        );

        assert!(!shared.healthy.load(Ordering::Relaxed));
        assert!(shared.degraded.load(Ordering::Relaxed));
        let reason = shared.reason.load().as_ref().clone().unwrap_or_default();
        assert!(reason.contains("safety_fault: low_voltage"), "reason={reason}");
    }
}
