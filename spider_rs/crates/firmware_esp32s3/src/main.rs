//! `firmware_esp32s3` — Dual-Core ESP32-S3 Firmware (No Linux).
//!
//! - Core 0: 50 Hz `HexapodController` + `Sts3215Bus` (UART1 Left + UART2 Right @ 1 Mbps) + I2C MPU6050
//!   (zero heap allocation on normal ticks; zero USB/Flash blocking on Core 0).
//! - Core 1: Wi-Fi AP + TCP JSON-RPC (`:9201`), USB-CDC 50 Hz telemetry streamer, NVS `zero_ticks`, A/B OTA gate.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use esp_idf_hal::delay::BLOCK;
use esp_idf_hal::gpio::{AnyIOPin, PinDriver};
use esp_idf_hal::i2c::{I2cConfig, I2cDriver};
use esp_idf_hal::ledc::{LedcDriver, LedcTimerDriver, config::TimerConfig};
use esp_idf_hal::peripherals::Peripherals;
use esp_idf_hal::uart::{UartConfig, UartDriver};
use esp_idf_hal::units::Hertz;
use esp_idf_svc::eventloop::EspSystemEventLoop;
use esp_idf_svc::nvs::{EspDefaultNvsPartition, EspNvs, NvsDefault};
use esp_idf_svc::ota::EspOta;
use esp_idf_svc::wifi::{AccessPointConfiguration, BlockingWifi, Configuration, EspWifi};
use sha2::{Digest, Sha256};
use spider_core::controller::SensorSample;
use spider_core::sts3215::{BusError, HalfDuplexUart};
use spider_core::{
    HexapodController, ImuFilter, NUM_DOF, PolicyRunner, SafetyConfig, SkillSlot, Sts3215Bus,
    UartBusId, compute_led_state, led_output_at_ms,
};
use spider_proto::{
    AuthoritySource, BlackboxSample, CommandIntent, ControlMode, EventKind, EventRecord,
    HealthReport, LogLevel, ResetReason, TelemetryFrame,
};

struct TcpRpcReq {
    id: Option<i64>,
    method: String,
    params: Option<CommandIntent>,
}

fn extract_json_str<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let pos = s.find(&pat)? + pat.len();
    let rest = s[pos..].trim_start().strip_prefix(':')?.trim_start();
    let inner = rest.strip_prefix('"')?;
    let end = inner.find('"')?;
    Some(&inner[..end])
}

fn extract_json_num_str<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let pos = s.find(&pat)? + pat.len();
    let rest = s[pos..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E')
        .unwrap_or(rest.len());
    if end == 0 { None } else { Some(&rest[..end]) }
}

fn parse_tcp_rpc_req(trimmed: &str) -> Option<TcpRpcReq> {
    let method = extract_json_str(trimmed, "method")?.to_owned();
    let id = extract_json_num_str(trimmed, "id").and_then(|v| v.parse::<i64>().ok());
    let params = if method == "robot.set_command" {
        let vx = extract_json_num_str(trimmed, "vx").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let vy = extract_json_num_str(trimmed, "vy").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let wz = extract_json_num_str(trimmed, "wz").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        if !vx.is_finite() || !vy.is_finite() || !wz.is_finite() {
            return None;
        }
        let mode = match extract_json_str(trimmed, "mode").unwrap_or("walk") {
            "prowl" => ControlMode::Prowl,
            "threat" => ControlMode::Threat,
            "climb" => ControlMode::Climb,
            "stand" => ControlMode::Stand,
            "relax" => ControlMode::Relax,
            "wave" => ControlMode::Wave,
            "fold" => ControlMode::Fold,
            _ => ControlMode::Walk,
        };
        let source = match extract_json_str(trimmed, "source").unwrap_or("operator_cli") {
            "local_gamepad" => AuthoritySource::LocalGamepad,
            "remote_ws" => AuthoritySource::RemoteWs,
            "autonomous_nav" => AuthoritySource::AutonomousNav,
            _ => AuthoritySource::OperatorCli,
        };
        Some(CommandIntent { vx, vy, wz, mode, source })
    } else {
        None
    };
    Some(TcpRpcReq { id, method, params })
}

static POLICY_WALK_SPOL: &[u8] = include_bytes!("../../../policies/policy_walk.spol");

struct EspHalfDuplexUart<'d> {
    bus_id: UartBusId,
    driver: UartDriver<'d>,
}

impl<'d> HalfDuplexUart for EspHalfDuplexUart<'d> {
    fn bus_id(&self) -> UartBusId {
        self.bus_id
    }

    fn flush_rx(&mut self) {
        let _ = self.driver.clear_rx();
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.driver
            .write(data)
            .map_err(|_| BusError::IoError { bus: self.bus_id })?;
        self.driver
            .wait_tx_done(BLOCK)
            .map_err(|_| BusError::IoError { bus: self.bus_id })?;
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8], timeout_ms: u32) -> Result<(), BusError> {
        let ticks = timeout_ms.max(1);
        let mut read_total = 0;
        while read_total < buf.len() {
            let n = self
                .driver
                .read(&mut buf[read_total..], ticks)
                .map_err(|_| BusError::Timeout {
                    bus: self.bus_id,
                    servo_id: 0,
                })?;
            if n == 0 {
                return Err(BusError::Timeout {
                    bus: self.bus_id,
                    servo_id: 0,
                });
            }
            read_total += n;
        }
        Ok(())
    }
}

struct SharedBridge {
    health: Mutex<HealthReport>,
    telemetry: Mutex<Option<TelemetryFrame>>,
    events: Mutex<Vec<EventRecord>>,
    blackbox: Mutex<Vec<BlackboxSample>>,
    calib_result: Mutex<Option<Result<[u16; NUM_DOF], String>>>,
    pending_cmd: Mutex<Option<CommandIntent>>,
    ramping: AtomicBool,
    init_req: AtomicBool,
    relax_req: AtomicBool,
    calib_req: AtomicBool,
    logs_req: AtomicBool,
    blackbox_req: AtomicBool,
}

fn read_reset_reason() -> ResetReason {
    let raw = unsafe { esp_idf_svc::sys::esp_reset_reason() };
    match raw {
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_POWERON => ResetReason::PowerOn,
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_BROWNOUT => ResetReason::Brownout,
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_TASK_WDT
        | esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_INT_WDT
        | esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_WDT => ResetReason::Watchdog,
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_PANIC => ResetReason::Panic,
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_SW => ResetReason::Software,
        _ => ResetReason::Unknown,
    }
}

fn init_mpu6050(i2c: &mut I2cDriver<'_>) {
    let _ = i2c.write(0x68, &[0x6B, 0x00], 20);
    let _ = i2c.write(0x68, &[0x1A, 0x03], 20);
}

fn load_nvs_zero_ticks(nvs: &EspNvs<NvsDefault>) -> Option<[u16; NUM_DOF]> {
    let mut raw = [0u8; NUM_DOF * 2];
    if let Ok(Some(bytes)) = nvs.get_raw("zero_ticks", &mut raw) {
        if bytes.len() == NUM_DOF * 2 {
            let mut ticks = [2048u16; NUM_DOF];
            for i in 0..NUM_DOF {
                ticks[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            }
            return Some(ticks);
        }
    }
    None
}

fn save_nvs_zero_ticks(nvs: &mut EspNvs<NvsDefault>, ticks: &[u16; NUM_DOF]) -> Result<(), String> {
    let mut raw = [0u8; NUM_DOF * 2];
    for (i, &t) in ticks.iter().enumerate() {
        let b = t.to_le_bytes();
        raw[i * 2] = b[0];
        raw[i * 2 + 1] = b[1];
    }
    nvs.set_raw("zero_ticks", &raw)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

fn main() {
    esp_idf_svc::sys::link_patches();
    esp_idf_svc::log::EspLogger::initialize_default();

    let peripherals = Peripherals::take().expect("peripherals");
    let sys_loop = EspSystemEventLoop::take().expect("sysloop");
    let nvs_part = EspDefaultNvsPartition::take().expect("nvs");
    let mut nvs_store = EspNvs::new(nvs_part.clone(), "spider", true).expect("nvs ns");

    let mut wifi = BlockingWifi::wrap(
        EspWifi::new(peripherals.modem, sys_loop.clone(), Some(nvs_part)).expect("wifi"),
        sys_loop,
    )
    .expect("blocking wifi");

    let ap_cfg = Configuration::AccessPoint(AccessPointConfiguration {
        ssid: "SpiderLab-Hexapod".try_into().unwrap(),
        password: "spiderlab18dof".try_into().unwrap(),
        channel: 6,
        max_connections: 4,
        ..Default::default()
    });
    wifi.set_configuration(&ap_cfg).expect("wifi cfg");
    wifi.start().expect("wifi start");
    log::info!("Wi-Fi AP 'SpiderLab-Hexapod' started on 192.168.71.1:9201");

    let uart_cfg = UartConfig::new().baudrate(Hertz(1_000_000));
    let uart_left_drv = UartDriver::new(
        peripherals.uart1,
        peripherals.pins.gpio17,
        peripherals.pins.gpio18,
        Option::<AnyIOPin>::None,
        Option::<AnyIOPin>::None,
        &uart_cfg,
    )
    .expect("uart1");
    let uart_right_drv = UartDriver::new(
        peripherals.uart2,
        peripherals.pins.gpio15,
        peripherals.pins.gpio16,
        Option::<AnyIOPin>::None,
        Option::<AnyIOPin>::None,
        &uart_cfg,
    )
    .expect("uart2");

    let i2c_cfg = I2cConfig::new().baudrate(Hertz(400_000));
    let mut i2c = I2cDriver::new(
        peripherals.i2c0,
        peripherals.pins.gpio8,
        peripherals.pins.gpio9,
        &i2c_cfg,
    )
    .expect("i2c0");
    init_mpu6050(&mut i2c);
    let mut imu_filter = ImuFilter::default();
    let mut i2c_err_streak: u8 = 0;

    let mut bus = Sts3215Bus::new(
        EspHalfDuplexUart {
            bus_id: UartBusId::Left,
            driver: uart_left_drv,
        },
        EspHalfDuplexUart {
            bus_id: UartBusId::Right,
            driver: uart_right_drv,
        },
        4,
    );
    let _ = bus.verify_and_configure();
    if let Some(saved_zeros) = load_nvs_zero_ticks(&nvs_store) {
        bus.set_zero_ticks(saved_zeros);
        log::info!("Loaded calibrated zero_ticks from NVS");
    }

    let reset_reason = read_reset_reason();
    log::warn!("Boot reset_reason={:?}", reset_reason);

    let shared = Arc::new(SharedBridge {
        health: Mutex::new(HealthReport::default()),
        telemetry: Mutex::new(None),
        events: Mutex::new(Vec::new()),
        blackbox: Mutex::new(Vec::new()),
        calib_result: Mutex::new(None),
        pending_cmd: Mutex::new(None),
        ramping: AtomicBool::new(false),
        init_req: AtomicBool::new(false),
        relax_req: AtomicBool::new(false),
        calib_req: AtomicBool::new(false),
        logs_req: AtomicBool::new(false),
        blackbox_req: AtomicBool::new(false),
    });

    // Core 1: TCP JSON-RPC server (:9201)
    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("rpc-net".into())
            .stack_size(8192)
            .spawn(move || rpc_server_loop(sh))
            .expect("spawn rpc thread");
    }

    // Core 1: Fail-closed Wi-Fi TCP OTA server (:9202)
    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("ota-srv".into())
            .stack_size(8192)
            .spawn(move || ota_server_loop(sh))
            .expect("spawn ota thread");
    }

    // Core 1: Zero-install Mobile Web Remote (:80)
    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("web-ui".into())
            .stack_size(8192)
            .spawn(move || web_ui_server_loop(sh))
            .expect("spawn web-ui thread");
    }

    // Core 1: Status LED (GPIO48) + Tachikoma Piezo Chirp (GPIO14) + USB-CDC 50 Hz telemetry streamer
    let mut status_led = PinDriver::output(peripherals.pins.gpio48).ok();
    let timer_drv = LedcTimerDriver::new(
        peripherals.ledc.timer0,
        &TimerConfig::default().frequency(Hertz(1000)),
    )
    .ok();
    let mut buzzer: Option<LedcDriver<'static>> = timer_drv.and_then(|t| {
        let leaked = Box::leak(Box::new(t));
        LedcDriver::new(peripherals.ledc.channel0, leaked, peripherals.pins.gpio14).ok()
    });
    play_tone(&mut buzzer, 880, 60);
    play_tone(&mut buzzer, 1175, 60);
    play_tone(&mut buzzer, 1568, 70);
    {
        let sh = shared.clone();
        let led_start = Instant::now();
        let mut prev_mode = ControlMode::Stand;
        let mut last_low_v_beep_ms: u64 = 0;
        std::thread::Builder::new()
            .name("usb-led".into())
            .stack_size(6144)
            .spawn(move || loop {
                let now_ms = led_start.elapsed().as_millis() as u64;
                let health = *sh.health.lock().unwrap();
                let tel_opt = *sh.telemetry.lock().unwrap();
                let mode = tel_opt.map(|t| t.mode).unwrap_or(ControlMode::Stand);
                if mode != prev_mode {
                    prev_mode = mode;
                    match mode {
                        ControlMode::Wave => {
                            play_tone(&mut buzzer, 1319, 50);
                            play_tone(&mut buzzer, 1760, 70);
                        }
                        ControlMode::Fold | ControlMode::Relax => play_tone(&mut buzzer, 784, 50),
                        _ => play_tone(&mut buzzer, 1047, 40),
                    }
                }
                if health.low_voltage && now_ms.saturating_sub(last_low_v_beep_ms) >= 5000 {
                    last_low_v_beep_ms = now_ms;
                    play_tone(&mut buzzer, 660, 45);
                    std::thread::sleep(Duration::from_millis(40));
                    play_tone(&mut buzzer, 660, 45);
                }
                if let Some(pin) = status_led.as_mut() {
                    let st = compute_led_state(&health, mode, sh.ramping.load(Ordering::Relaxed));
                    let col = led_output_at_ms(st, now_ms);
                    let on = col.r > 0 || col.g > 0 || col.b > 0;
                    if on {
                        let _ = pin.set_high();
                    } else {
                        let _ = pin.set_low();
                    }
                }
                if let Some(tel) = tel_opt {
                    if let Ok(line) = serde_json::to_string(&serde_json::json!({
                        "jsonrpc": "2.0",
                        "method": "robot.telemetry",
                        "params": tel
                    })) {
                        println!("{line}");
                    }
                }
                std::thread::sleep(Duration::from_millis(20));
            })
            .expect("spawn usb+led thread");
    }

    // Core 1: Bidirectional USB-CDC command receiver (works without Wi-Fi!)
    {
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("usb-rx".into())
            .stack_size(6144)
            .spawn(move || {
                let stdin = std::io::stdin();
                let mut reader = BufReader::new(stdin.lock());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 {
                    if let Some(resp) = dispatch_rpc_line(line.trim(), &sh) {
                        println!("{resp}");
                    }
                    line.clear();
                }
            })
            .expect("spawn usb-rx thread");
    }

    // Core 0: Deterministic 50 Hz control loop (zero heap alloc / zero USB or Flash I/O on normal ticks)
    let runner = PolicyRunner::from_spol_bytes(POLICY_WALK_SPOL, None).expect("valid embedded .spol");
    let mut ctrl = HexapodController::with_reset_reason(bus, SafetyConfig::default(), 500, reset_reason);
    ctrl.register_skill(SkillSlot::Walk, runner);
    // To add a new RL skill: ctrl.register_skill(SkillSlot::Prowl, PolicyRunner::from_spol_bytes(include_bytes!("..."), None).unwrap());

    let period = Duration::from_millis(20);
    let started = Instant::now();
    let mut next_tick = started + period;
    let mut healthy_streak: u32 = 0;
    let mut ota_confirmed = false;

    loop {
        let now = Instant::now();
        let now_ms = now.duration_since(started).as_millis() as u64;

        if shared.init_req.swap(false, Ordering::SeqCst) {
            let _ = ctrl.init_servos();
        }
        if shared.relax_req.swap(false, Ordering::SeqCst) {
            let _ = ctrl.relax();
        }
        if shared.calib_req.swap(false, Ordering::SeqCst) {
            let res = match ctrl.calib_zeros(now_ms) {
                Ok(ticks) => {
                    ctrl.bus_mut().set_zero_ticks(ticks);
                    match save_nvs_zero_ticks(&mut nvs_store, &ticks) {
                        Ok(()) => Ok(ticks),
                        Err(e) => Err(e),
                    }
                }
                Err(e) => Err(format!("{e:?}")),
            };
            *shared.calib_result.lock().unwrap() = Some(res);
        }
        if let Some(cmd) = shared.pending_cmd.lock().unwrap().take() {
            ctrl.submit_command(cmd, now_ms);
        }

        let mut imu_buf = [0u8; 14];
        let sensor = if i2c.write_read(0x68, &[0x3B], &mut imu_buf, 10).is_ok() {
            i2c_err_streak = 0;
            let ax = (i16::from_be_bytes([imu_buf[0], imu_buf[1]]) as f32) * (9.81 / 16384.0);
            let ay = (i16::from_be_bytes([imu_buf[2], imu_buf[3]]) as f32) * (9.81 / 16384.0);
            let az = (i16::from_be_bytes([imu_buf[4], imu_buf[5]]) as f32) * (9.81 / 16384.0);
            let gx = (i16::from_be_bytes([imu_buf[8], imu_buf[9]]) as f32) * (core::f32::consts::PI / (180.0 * 131.0));
            let gy = (i16::from_be_bytes([imu_buf[10], imu_buf[11]]) as f32) * (core::f32::consts::PI / (180.0 * 131.0));
            let gz = (i16::from_be_bytes([imu_buf[12], imu_buf[13]]) as f32) * (core::f32::consts::PI / (180.0 * 131.0));
            let (imu_quat, projected_gravity) = imu_filter.update([gx, gy, gz], [ax, ay, az], 0.02);
            SensorSample {
                imu_quat,
                gyro: [gx, gy, gz],
                projected_gravity,
                elevation_grid: [0.0; 63],
                raw_tof: None,
                valid: true,
            }
        } else {
            i2c_err_streak = i2c_err_streak.saturating_add(1);
            if i2c_err_streak >= 5 {
                i2c_err_streak = 0;
                init_mpu6050(&mut i2c);
            }
            SensorSample::default()
        };
        let (tel, health) = ctrl.step(&sensor, now_ms, 50.0);

        if !ota_confirmed {
            if health.healthy {
                healthy_streak += 1;
                if healthy_streak >= 50 {
                    unsafe {
                        let _ = esp_idf_svc::sys::esp_ota_mark_app_valid_cancel_rollback();
                    }
                    ota_confirmed = true;
                    log::info!("A/B OTA health gate PASSED (50 healthy ticks); image confirmed.");
                }
            } else {
                healthy_streak = 0;
            }
        }

        *shared.health.lock().unwrap() = health;
        *shared.telemetry.lock().unwrap() = Some(tel);

        // Snapshot logs/blackbox ONLY on explicit RPC demand
        if shared.logs_req.swap(false, Ordering::SeqCst) {
            let mut ev_buf = [EventRecord {
                seq: 0,
                t_ms: 0,
                level: LogLevel::Info,
                kind: EventKind::Boot,
                detail_code: 0,
                suppressed: 0,
            }; 64];
            let n_ev = ctrl.copy_events(&mut ev_buf);
            *shared.events.lock().unwrap() = ev_buf[..n_ev].to_vec();
        }
        if shared.blackbox_req.swap(false, Ordering::SeqCst) {
            let mut bb_buf = [BlackboxSample {
                seq: 0,
                t_ms: 0,
                bus_voltage_v: 0.0,
                hottest_servo_c: 0.0,
                mode: ControlMode::Stand,
                fallen: false,
                degraded: false,
                joint_pos: [0.0; NUM_DOF],
                joint_targets: [0.0; NUM_DOF],
            }; 250];
            let n_bb = ctrl.copy_blackbox(&mut bb_buf);
            *shared.blackbox.lock().unwrap() = bb_buf[..n_bb].to_vec();
        }

        let after = Instant::now();
        if next_tick > after {
            std::thread::sleep(next_tick - after);
            next_tick += period;
        } else {
            next_tick = after + period;
        }
    }
}

fn play_tone(buzzer: &mut Option<LedcDriver<'static>>, freq_hz: u32, ms: u64) {
    if let Some(drv) = buzzer.as_mut() {
        unsafe {
            esp_idf_svc::sys::ledc_set_freq(
                esp_idf_svc::sys::ledc_mode_t_LEDC_LOW_SPEED_MODE,
                esp_idf_svc::sys::ledc_timer_t_LEDC_TIMER_0,
                freq_hz,
            );
        }
        let max_duty = drv.get_max_duty();
        let _ = drv.set_duty(max_duty / 4);
        std::thread::sleep(Duration::from_millis(ms));
        let _ = drv.set_duty(0);
    }
}

const WEB_UI_HTML: &str = r#"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no"><title>Spider-Lab Remote</title><style>body{margin:0;background:#11151c;color:#e6edf3;font-family:system-ui,sans-serif;text-align:center;padding:12px}h2{margin:4px 0 8px;color:#58d1eb}.bar{display:flex;justify-content:center;gap:12px;font-size:13px;background:#1b222c;padding:8px;border-radius:10px;margin-bottom:12px}#pad{width:190px;height:190px;margin:0 auto 12px;border-radius:50%;background:#1b222c;border:2px solid #2d3846;position:relative;touch-action:none}#dot{width:46px;height:46px;border-radius:50%;background:#d4a24c;position:absolute;left:72px;top:72px;pointer-events:none}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;max-width:360px;margin:0 auto}button{padding:11px 6px;border:0;border-radius:8px;background:#232c38;color:#fff;font-weight:600;font-size:13px}button.warn{background:#9b2c2c}button.ok{background:#1f6f54}</style></head><body><h2>Spider-Lab</h2><div class="bar"><span id="st">...</span><span id="bat">-- V</span><span id="tmp">-- C</span></div><div id="pad"><div id="dot"></div></div><div class="grid"><button class="ok" onclick="p('/api/init')">Init</button><button onclick="m('stand')">Stand</button><button onclick="m('walk')">Walk</button><button onclick="m('prowl')">Prowl</button><button onclick="m('threat')">Threat</button><button onclick="m('wave')">Wave</button><button onclick="m('fold')">Fold</button><button class="warn" onclick="p('/api/relax')">Relax</button></div><script>let md='stand',vx=0,vy=0,wz=0;const pad=document.getElementById('pad'),dot=document.getElementById('dot');function p(u,b){fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:b?JSON.stringify(b):'{}'}).catch(()=>{})}function m(x){md=x;p('/api/cmd',{vx,vy,wz,mode:md})}function mv(e){const r=pad.getBoundingClientRect(),t=e.touches?e.touches[0]:e,dx=(t.clientX-r.left-95)/70,dy=(t.clientY-r.top-95)/70,l=Math.hypot(dx,dy),s=l>1?1/l:1;vx=+(Math.max(-1,Math.min(1,-dy*s))*0.45).toFixed(2);wz=+(Math.max(-1,Math.min(1,-dx*s))*0.7).toFixed(2);dot.style.left=(72+dx*s*65)+'px';dot.style.top=(72+dy*s*65)+'px';if(md=='stand')md='walk';p('/api/cmd',{vx,vy:0,wz,mode:md})}let dn=0;pad.onpointerdown=e=>{dn=1;pad.setPointerCapture(e.pointerId);mv(e)};pad.onpointermove=e=>{if(dn)mv(e)};pad.onpointerup=()=>{dn=0;vx=0;wz=0;dot.style.left='72px';dot.style.top='72px';p('/api/cmd',{vx:0,vy:0,wz:0,mode:md})};setInterval(()=>fetch('/api/status').then(r=>r.json()).then(d=>{st.textContent=(d.mode||'--').toUpperCase()+(d.healthy?' OK':' FAULT');bat.textContent=(d.v||0).toFixed(1)+' V';tmp.textContent=(d.t||0).toFixed(0)+' C'}).catch(()=>{}),400);</script></body></html>"#;

fn web_ui_server_loop(shared: Arc<SharedBridge>) {
    let listener = match TcpListener::bind("0.0.0.0:80") {
        Ok(l) => l,
        Err(_) => return,
    };
    for stream in listener.incoming().flatten() {
        let sh = shared.clone();
        std::thread::spawn(move || handle_web_client(stream, sh));
    }
}

fn handle_web_client(mut stream: TcpStream, shared: Arc<SharedBridge>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let mut buf = [0u8; 2048];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first = req.lines().next().unwrap_or("");
    let body = req.split("\r\n\r\n").nth(1).unwrap_or("");

    let (status, ctype, resp_body) = if first.starts_with("GET / ") || first.starts_with("GET /index") {
        ("200 OK", "text/html; charset=utf-8", WEB_UI_HTML.to_string())
    } else if first.starts_with("GET /api/status") {
        let h = *shared.health.lock().unwrap();
        let t = *shared.telemetry.lock().unwrap();
        let mode = t.map(|x| x.mode).unwrap_or(ControlMode::Stand);
        let j = serde_json::json!({
            "mode": mode,
            "healthy": h.healthy,
            "degraded": h.degraded,
            "v": h.bus_voltage_v,
            "t": h.hottest_servo_c,
        });
        ("200 OK", "application/json", j.to_string())
    } else if first.starts_with("POST /api/init") {
        shared.init_req.store(true, Ordering::SeqCst);
        ("200 OK", "application/json", "{\"ok\":true}".to_string())
    } else if first.starts_with("POST /api/relax") {
        shared.relax_req.store(true, Ordering::SeqCst);
        ("200 OK", "application/json", "{\"ok\":true}".to_string())
    } else if first.starts_with("POST /api/cmd") {
        let vx = extract_json_num_str(body, "vx").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let vy = extract_json_num_str(body, "vy").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let wz = extract_json_num_str(body, "wz").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let mode = match extract_json_str(body, "mode").unwrap_or("stand") {
            "walk" => ControlMode::Walk,
            "prowl" => ControlMode::Prowl,
            "threat" => ControlMode::Threat,
            "climb" => ControlMode::Climb,
            "wave" => ControlMode::Wave,
            "fold" => ControlMode::Fold,
            "relax" => ControlMode::Relax,
            _ => ControlMode::Stand,
        };
        if vx.is_finite() && vy.is_finite() && wz.is_finite() {
            *shared.pending_cmd.lock().unwrap() = Some(CommandIntent {
                vx,
                vy,
                wz,
                mode,
                source: AuthoritySource::RemoteWs,
            });
        }
        ("200 OK", "application/json", "{\"ok\":true}".to_string())
    } else {
        ("404 Not Found", "text/plain", "not found".to_string())
    };

    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp_body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(resp_body.as_bytes());
}

fn rpc_server_loop(shared: Arc<SharedBridge>) {
    let listener = TcpListener::bind("0.0.0.0:9201").expect("bind 9201");
    for stream in listener.incoming().flatten() {
        let sh = shared.clone();
        std::thread::spawn(move || handle_tcp_client(stream, sh));
    }
}

fn ota_server_loop(shared: Arc<SharedBridge>) {
    let listener = TcpListener::bind("0.0.0.0:9202").expect("bind 9202");
    for stream in listener.incoming().flatten() {
        handle_ota_client(stream, &shared);
    }
}

fn handle_ota_client(mut stream: TcpStream, shared: &Arc<SharedBridge>) {
    let mode = shared
        .telemetry
        .lock()
        .unwrap()
        .map(|t| t.mode)
        .unwrap_or(ControlMode::Stand);
    if !matches!(mode, ControlMode::Stand | ControlMode::Relax) {
        let _ = writeln!(stream, "ERR: robot must be in Stand or Relax before OTA");
        return;
    }

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut header = String::new();
    if reader.read_line(&mut header).unwrap_or(0) == 0 {
        return;
    }
    let size = extract_json_num_str(header.trim(), "size")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let expected_sha = match extract_json_str(header.trim(), "sha256") {
        Some(s) if s.len() == 64 => s.to_ascii_lowercase(),
        _ => {
            let _ = writeln!(stream, "ERR: invalid sha256 header");
            return;
        }
    };
    if size == 0 || size > 0x1E0000 {
        let _ = writeln!(stream, "ERR: invalid OTA image size {size}");
        return;
    }

    let mut ota = match EspOta::new() {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(stream, "ERR: EspOta::new failed: {e:?}");
            return;
        }
    };
    let mut update = match ota.initiate_update() {
        Ok(u) => u,
        Err(e) => {
            let _ = writeln!(stream, "ERR: initiate_update failed: {e:?}");
            return;
        }
    };

    let mut hasher = Sha256::new();
    let mut remaining = size;
    let mut buf = [0u8; 4096];
    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        match reader.read(&mut buf[..to_read]) {
            Ok(0) | Err(_) => {
                let _ = update.abort();
                let _ = writeln!(stream, "ERR: truncated OTA stream");
                return;
            }
            Ok(n) => {
                hasher.update(&buf[..n]);
                if let Err(e) = update.write(&buf[..n]) {
                    let _ = update.abort();
                    let _ = writeln!(stream, "ERR: flash write failed: {e:?}");
                    return;
                }
                remaining -= n;
            }
        }
    }

    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected_sha {
        let _ = update.abort();
        let _ = writeln!(stream, "ERR: sha256 mismatch");
        return;
    }

    if let Err(e) = update.complete() {
        let _ = writeln!(stream, "ERR: ota complete failed: {e:?}");
        return;
    }
    let _ = writeln!(stream, "OK: rebooting");
    let _ = stream.flush();
    std::thread::sleep(Duration::from_millis(200));
    esp_idf_hal::reset::restart();
}

fn dispatch_rpc_line(trimmed: &str, shared: &Arc<SharedBridge>) -> Option<String> {
    if trimmed.is_empty() {
        return None;
    }
    let req = parse_tcp_rpc_req(trimmed)?;
    let id = req.id;
    let resp = match req.method.as_str() {
        "robot.health" => {
            let h = *shared.health.lock().unwrap();
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": h})
        }
        "robot.state" => {
            let st = *shared.telemetry.lock().unwrap();
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": st})
        }
        "robot.init" => {
            shared.init_req.store(true, Ordering::SeqCst);
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": true, "message": "init queued"}})
        }
        "robot.relax" => {
            shared.relax_req.store(true, Ordering::SeqCst);
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": true, "message": "relax queued"}})
        }
        "robot.logs" => {
            shared.logs_req.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(25));
            let ev = shared.events.lock().unwrap().clone();
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": ev})
        }
        "robot.blackbox" => {
            shared.blackbox_req.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(25));
            let bb = shared.blackbox.lock().unwrap().clone();
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": bb})
        }
        "robot.calib_zeros" => {
            *shared.calib_result.lock().unwrap() = None;
            shared.calib_req.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(30));
            let fallback = [2048u16; NUM_DOF];
            match shared.calib_result.lock().unwrap().take() {
                Some(Ok(zero_ticks)) => serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": true, "zero_ticks": zero_ticks, "message": "saved to NVS"}}),
                Some(Err(e)) => serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": false, "zero_ticks": fallback, "message": e}}),
                None => serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": false, "zero_ticks": fallback, "message": "calib timeout"}}),
            }
        }
        "robot.set_command" => {
            if let Some(cmd) = req.params {
                *shared.pending_cmd.lock().unwrap() = Some(cmd);
            }
            id?;
            serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {"accepted": true, "message": "ok"}})
        }
        _ => serde_json::json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "unknown method"}}),
    };
    Some(resp.to_string())
}

fn handle_tcp_client(mut stream: TcpStream, shared: Arc<SharedBridge>) {
    let reader_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(reader_stream);
    let mut line = String::new();

    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if let Some(resp) = dispatch_rpc_line(line.trim(), &shared) {
            if writeln!(stream, "{resp}").is_err() {
                return;
            }
        }
        line.clear();
    }
}
