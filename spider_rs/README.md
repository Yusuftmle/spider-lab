# `spider_rs` — Linux-Free 18-DOF Hexapod Rust Stack (ESP32-S3 + Windows Host)

`spider_rs` is a standalone, Microduck-inspired Rust workspace with **zero Linux/systemd dependency**.  
One shared `#![no_std]`, zero-heap-allocation control core (`spider_core`) runs identically on **ESP32-S3** (Wi-Fi + Dual-UART STS3215 + A/B OTA) and on **Windows Host** (1:1 MuJoCo simulation, USB Digital Twin mirroring, CLI, and parity/latency tooling).

> [!WARNING]
> **Compiled for Silicon, Not Yet Physically Flashed:**
> - **Verified:** `spider_proto`, `spider_core` (`#![no_std]`), `spider_sim`, `spider_link`, `spider_ctl`, and `xtask` pass **28/28** unit tests, `< 1e-6` policy parity, and closed-loop 1:1 MuJoCo simulation (`49.99 Hz`). `firmware_esp32s3` (`xtensa-esp32s3-espidf`, `esp-idf v5.3.2`) compiles cleanly to a **`1,973,984 byte` (~1.88 MB)** release ELF.
> - **Unverified on Hardware:** The ELF has **not yet been flashed** to a physical ESP32-S3 board or run against live STS3215 / MPU6050 / VL53L8CX / GPIO48 LED hardware. Note that `1,973,984 bytes` is close to a standard `0x1E0000` (`1,966,080 byte`) OTA slot — verify `.bin` size (`espflash save-image` / `ota-upload`) and partition table sizing during first flash; VL53L8CX ST ULD I2C read hook awaits physical sensor bring-up.

---

## Architecture

```mermaid
flowchart TB
    subgraph Host["Windows Host (Sim, Control, Recording)"]
        CTL["spider-ctl\nhealth · init · relax · move\nlogs · blackbox · calib-zeros · bench"]
        LINK["spider-link\nWebSocket (:9203) · --usb COMx\n--mirror-mujoco · --record dir/"]
        SIM["spider-sim (:9201)\n50 Hz Skip Scheduler\nMockSimBus | MujocoBridgeBus"]
        MJ["apps/mujoco_rust_bridge.py\n1:1 PD MuJoCo (:9205) + mirror_pose"]
    end

    subgraph Core["Shared #![no_std] Core (Zero Heap Alloc on 50 Hz Path)"]
        CORE["spider_core\nSTS3215 Codec · Dense+GRU .spol · ToF/IMU/Foot Filters\nSafetyGuard · SlewRateLimiter · Thermal Latch\nCommandArbiter · PoseRamp · BlackboxRing · EventRing"]
    end

    subgraph MCU["ESP32-S3 Firmware (No Linux)"]
        C0["Core 0 — 50 Hz RT Loop\nDual-UART STS3215 (1 Mbps)\nI2C MPU6050 (DLPF + Recovery)"]
        C1["Core 1 — Wi-Fi SoftAP + USB-CDC\nTCP JSON-RPC (:9201) + 50 Hz Telemetry\nA/B OTA 50-Tick Health Gate"]
    end

    CORE --> SIM
    CORE --> C0
    SIM <--> MJ
    LINK <-->|"TCP / USB-CDC"| C1
    LINK <-->|"mirror_pose"| MJ
    CTL <-->|"TCP :9201"| SIM
    CTL <-->|"TCP :9201"| C1
```

---

## Workspace Crates

| Crate | Target | Role |
|---|---|---|
| [`spider_proto`](crates/spider_proto/src/lib.rs) | `#![no_std]` + `std` | Shared `CommandIntent`, `AuthoritySource`, `HealthReport`, `TelemetryFrame`, `EventRecord`, `BlackboxSample`, JSON-RPC 2.0 NDJSON |
| [`spider_core`](crates/spider_core/src/lib.rs) | `#![no_std]` | Real STS3215 Protocol 1.0 (`PING`, `READ_DATA`, `SYNC_WRITE`), Dense + GRU `.spol` runner, ToF/IMU/Foot filters, `SafetyGuard`, `SlewRateLimiter`, `CommandArbiter`, `PoseRamp`, `BlackboxRing`, `EventRing` |
| [`spider_sim`](crates/spider_sim/src/main.rs) | Windows Host | Runs `HexapodController` at 50 Hz (`Skip` cadence) over `MockSimBus` or `MujocoBridgeBus` |
| [`spider_link`](crates/spider_link/src/main.rs) | Windows Host | WebSocket (`:9203`), `--usb COMx` serial bridge, `--mirror-mujoco` 1:1 pose sync, `--record` rotating JSONL (`5 MB × 4`) |
| [`spider_ctl`](crates/spider_ctl/src/main.rs) | Windows Host | Operator CLI (`health`, `init`, `relax`, `move`, `monitor`, `logs`, `blackbox`, `calib-zeros`, `bench`) |
| [`xtask`](crates/xtask/src/main.rs) | Windows Host | `.spol` binary packer (`pack-policy`), `< 1e-5` parity verifier (`parity-check`), `check` |
| [`firmware_esp32s3`](crates/firmware_esp32s3/src/main.rs) | ESP32-S3 (`xtensa`) | Core 0 50 Hz Dual-UART + MPU6050 DLPF/recovery; Core 1 Wi-Fi AP + USB-CDC + A/B OTA health gate |

---

## Built-In Hardware Protection & Observability

- **STS3215 Fail-Closed Bus Codec:** Strict header/checksum validation, sign-magnitude velocity decoding, 1 Hz voltage/temperature/current reads — never falls back to stale positions on timeout or checksum mismatch.
- **Sensor Filtering (`#![no_std]`):**
  - `ToFSensorFilter`: 3-sample Median-3 + `hip < -0.55 rad` / `14 cm` leg self-hit mask + VL53L8CX `target_status` (`5`/`9`) validation.
  - `ImuFilter` + `ImuStalenessTracker` (500 ms freeze detection) + MPU6050 42 Hz hardware DLPF & 5-error I2C recovery.
  - `FootContactEstimator`: 50 Hz smoothed 6-foot contact estimation from real servo currents and tracking error.
- **Actuator & Power Safety:**
  - `SlewRateLimiter` (`0.25 rad/tick` max jump) synced to measured pose on `init` / `driving` edges.
  - Thermal derating (`60–75 °C` linear down to `0.4`) + hysteresis cutoff (`>= 75 °C` forces `Relax`, requires `<= 65 °C` + `init` to clear).
  - `SafetyGuard` separates release health (`healthy`) from board/environment state (`degraded` for low voltage, fall, or stale sensor).
  - Authority arbitration: `LocalGamepad > OperatorCli > RemoteWs > AutonomousNav` with 500 ms deadman.
- **Zero-Blocking Blackbox, LED & Plug-and-Play Skills:**
  - Rate-limited `EventRing<64>` deduplicates 50 Hz fault storms (`suppressed` counter) without evicting root causes.
  - `BlackboxRing<250>` records the last 5 seconds at 50 Hz in RAM and freezes on critical faults.
  - `led.rs` drives chassis status patterns (Red fast-blink fault, Amber degraded, Blue slow-blink `Relax`, Green slow-blink ramp, Green solid ready) via `GPIO48` on Core 1.
  - `PolicyBank` (`Walk`, `Prowl`, `Threat`, `Climb`) lets you register new `.spol` RL skills in one line (`register_skill` / `spider_sim --prowl ...`) with automatic `reset()` and safe fallback to `Walk`.
  - Bidirectional USB-CDC (`usb-rx` + `usb-led`) shares the exact same JSON-RPC handler as Wi-Fi `:9201` so full control works over USB without Wi-Fi.
  - **10 Hz Autonomous Upper-Nav GRU Loop:** `build_obs_nav_90` runs every 5th 50 Hz tick (`10 Hz`) inside `SpiderController` (`AuthoritySource::AutonomousNav`), feeding `(vx, vy, wz)` velocity commands into the lower locomotion policy (`spider_sim --nav-policy <path.spol>`), with instant preemption when operator/gamepad authority takes over.
  - **Fail-Closed Wi-Fi TCP OTA:** Core 1 `ota-srv` listens on `0.0.0.0:9202`, requires `Stand` or `Relax` mode before flashing, streams chunks into `EspOta` with running `Sha256` verification, aborts on digest mismatch or truncation, and triggers `esp_idf_hal::reset::restart()` via `spider-ctl ota-upload --ota-addr <ip:9202> --bin <path.bin>`.
  - `esp_reset_reason()` reports `PowerOn` / `Brownout` / `Watchdog` / `Panic` on boot.

---

## Verified Metrics

| Check | Result |
|---|---|
| Strict `#![no_std]` (`spider_proto`, `spider_core`) | `cargo check --no-default-features` **PASS** |
| Workspace unit tests (`cargo test --workspace`) | **28 / 28 PASS** |
| `firmware_esp32s3` (`xtensa-esp32s3-espidf` release) | **PASS** — `1,973,984 byte` (~1.88 MB) ELF (`esp-idf v5.3.2` + `141.25 KB` `policy_walk.spol`) |
| `policy_walk.spol` (141.25 KB, 132D Dense) | Parity `max_abs_diff = 8.345e-7`, **40.70 µs / inference** |
| `policy_nav_gru.spol` (585.89 KB, 90D GRU) | Parity `max_abs_diff = 7.525e-7`, **171.94 µs / inference** |
| Closed-loop MuJoCo (`spider_sim --bus mujoco`) | `49.99 Hz`, `0` bus errors, `vx=0.5` walked `+0.90 m` in `3 s` |

---

## Quick Start

```powershell
# 1. Verify #![no_std] + all workspace tests
cargo check --no-default-features -p spider_proto -p spider_core
cargo test --workspace

# 2. Pack JSON policy -> .spol & verify < 1e-5 parity
cargo run -p xtask -- pack-policy --in ../apps/web_demo/public/assets/hexapod_cad/policy_walk.json --out policies/policy_walk.spol --name walk_132d
cargo run -p xtask -- parity-check --spol policies/policy_walk.spol --ref-json policies/ref_walk_132d.json

# 3. Benchmark inference latency
cargo run --release -p spider_ctl -- bench --spol policies/policy_walk.spol --iters 5000

# 4. Run 1:1 closed-loop MuJoCo simulation
python ../apps/mujoco_rust_bridge.py --port 9205
cargo run --release -p spider_sim -- --bus mujoco --mujoco-addr 127.0.0.1:9205 --policy policies/policy_walk.spol
cargo run --release -p spider_ctl -- init
cargo run --release -p spider_ctl -- move --vx 0.5 --mode walk
cargo run --release -p spider_ctl -- logs
cargo run --release -p spider_ctl -- blackbox --out flight_5s.jsonl

# 5. USB-CDC 1:1 hardware -> MuJoCo mirroring + bounded flight recording
cargo run --release -p spider_link -- --usb COM5 --mirror-mujoco 127.0.0.1:9205 --record ./flight_logs
```

### Flashing ESP32-S3 (Windows Host)

> [!TIP]
> On Windows, `crates/firmware_esp32s3/.cargo/config.toml` sets `target-dir = "C:/t"` to avoid `esp-idf-sys` `MAX_PATH` build errors. Requires Visual Studio 2022 C++ Build Tools (`VCTools`) and `espup install --targets esp32s3`.

```powershell
# Load Xtensa env vars (from C:\Users\<you>\export-esp.ps1), then build & flash:
cd spider_rs/crates/firmware_esp32s3
cargo +esp build --release
espflash flash --monitor C:\t\xtensa-esp32s3-espidf\release\firmware_esp32s3
```

---

## Physical Hardware Bring-Up Best Practices (Before Powering 18 Servos)

Software safety (`SlewRateLimiter`, thermal derating/latch, `EventRing`, `BlackboxRing`) cannot prevent electrical fires or brownouts from poor wiring. Follow these rules on the physical build:

1. **Power Isolation & Protection:**
   - Feed the ESP32-S3 + sensors through a **dedicated Buck regulator** off the battery, never from an unbuffered servo power rail.
   - Install a **main fuse** right at the LiPo positive lead and a **physical E-Stop switch** that cuts servo bus power while keeping ESP32 logic/telemetry alive.
   - Place **low-ESR bulk capacitors** (`>= 470 µF`) and **TVS diodes** at servo distribution hubs; use **star grounding** back to a single negative node.
2. **STS3215 Dual-UART Wiring:**
   - **Never daisy-chain power** across all 18 servos on thin wires — branch thick silicone power trunks (`16–18 AWG` main, `20 AWG` leg) in parallel while daisy-chaining data.
   - Twist each 1 Mbps UART data wire with a ground reference and cross power trunks at `90°`.
3. **Sensors & Calibration:**
   - Mount the **MPU6050** on a medium-durometer elastomeric/TPU pad (not rigid bare plastic or soft sponge) to reject leg-impact vibration rectification.
   - For **VL53L8CX**, keep cover-glass air gap `< 0.5 mm` with a **matte-black physical baffle** between Tx and Rx windows, and run crosstalk calibration after final assembly.
4. **3D-Printed Mechanical Reliability:**
   - Use **fine-stranded silicone wire** with intentional **service loops** across every hip/knee joint; never cinch zip ties tight right behind a connector.
   - Use **heat-set brass inserts** or nylock nuts — **never apply standard anaerobic Loctite to PLA/PETG/ABS** (it chemically cracks thermoplastics).
5. **Cheapest First Bench Test:**
   - Before assembling all 6 legs, test **1 leg (3 servos) + ESP32-S3 + 3S LiPo + MPU6050 + VL53L8CX** on the bench to verify zero ESP32 brownout resets (`last_reset_reason == power_on`) and zero ToF visor crosstalk.
