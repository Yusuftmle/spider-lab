<div align="center">

<img src="docs/media/spider_lab_blender_showcase.gif" alt="Spider Lab 1:1 Stealth Brutalism CAD — Blender 5.3 Cycles OptiX Showcase" width="600" />

# 🕷️ Spider Lab — 18-DOF Hexapod Simulation & CAD-to-RL Workflow

**From Parametric CAD & BAM Electromechanical Physics to Hierarchical Multi-Skill RL, Zero-Server MuJoCo WASM Browser Simulation, and a Fail-Closed Rust Runtime.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-emerald.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript Sim2Web](https://img.shields.io/badge/TypeScript-Sim2Web-3178C6?logo=typescript&logoColor=white)](packages/web/)
[![Rust 1.89](https://img.shields.io/badge/Rust-1.89%20Runtime-000000?logo=rust&logoColor=white)](runtime_rust/)
[![MuJoCo 3.17 WASM](https://img.shields.io/badge/MuJoCo-3.17%20WASM-orange)](apps/web_demo/)
[![Three.js 0.186](https://img.shields.io/badge/Three.js-0.186-black?logo=threedotjs&logoColor=white)](apps/web_demo/)
[![Contract-First](https://img.shields.io/badge/Architecture-5--Gate%20Fail--Closed-0284c7)](docs/adr/0004-fail-closed-cad-to-rust-bundle.md)

[Assembly Booklet](#-illustrated-lego-style-assembly--wiring-guide) ·
[3D Web Infrastructure](#-3d-interactive-web-infrastructure-appsweb_demo) ·
[System Architecture](#️-end-to-end-system-architecture) ·
[CAD & 5-Gate Pipeline](#-hardware-morphologies-parametric-cad--5-gate-fail-closed-pipeline) ·
[FEA Structural Strength](#️-structural-strength--calculix-fea-verification-fdm-petg) ·
[Locomotion & BAM v3](#-hierarchical-locomotion-bam-v3-physics--reactive-reflex-stack) ·
[Rust Runtime](#-fail-closed-rust-hardware-runtime-runtime_rust) ·
[Benchmarks](#-verified-benchmarks--golden-parity) ·
[Quick Start](#-quick-start--developer-workflows)

</div>

---

> [!WARNING]
> **Simulation-Only / Not Physically Verified:** All CAD assemblies, STL/STEP files, electronics layouts, and RL policies in this repository have been verified **digitally in simulation only**—they have **not yet been physically 3D-printed, assembled, or hardware-tested**.
>
> **3D Printing Settings Not Finalized:** Printer-specific dimensional tolerances, fit clearances, structural stress fillets, and slicer profiles have **not** been tuned or verified on a real 3D printer yet. Always inspect clearances and calibrate tolerances before sending any STL to a printer.

## 🎯 Executive Overview

**Spider Lab** is a contract-first hexapod simulation and CAD-to-RL workflow built around four connected modules:

1. **3D Interactive Browser Infrastructure ([apps/web_demo/](apps/web_demo/))** — A zero-server **MuJoCo 3.17 WASM + Three.js** physics simulator running 1:1 **Stealth Brutalism** CAD geometries directly in the browser, complete with an **18-Joint Servo Lab**, live **VL53L8CX ToF & 2D SLAM + A\*** HUD, **8 USAR/parkour arenas**, an interactive **Presentation Deck**, an **Executive BOM** viewer, an **Interactive Engineering Guide**, a **Car-Mechanic-Style 3D CAD Teardown & Assembly Inspector** (`cad_mechanic.html`, **81 interactive parts**), and the **MINI-04** 4-legged companion simulator (`mini04.html`).
2. **Single-Blueprint CAD-to-Sim Pipeline ([cad/](cad/), [robots/bundles/](robots/bundles/))** — A single `blueprint.yaml` drives watertight STLs, `180×180 mm` / `220×220 mm` print-bed layouts, 1:1 MuJoCo XMLs, BOM CSVs, and LEGO-style illustrated assembly manuals, all enforced by **ADR 0004's 5 fail-closed contract gates**.
3. **Hierarchical Multi-Skill RL, BAM v3 & Reactive Reflexes ([packages/](packages/))** — A 10 Hz high-level ToF/vision navigator paired with 50 Hz specialist skills (`walk`, `wallclimb`, `squeeze`, `descent`, `righting`, `prowl`, `threat`), realistic **BAM v3** actuator/backlash/voltage-sag physics, a live **Weight-Space Surgery Lab**, and a 5-stage reactive fall-prevention & climbing reflex stack.
4. **Fail-Closed Rust Runtimes ([spider_rs/](spider_rs/) & [runtime_rust/](runtime_rust/))** — A standalone, Linux-free **`#![no_std]` ESP32-S3 + Windows Host stack ([spider_rs/](spider_rs/))** featuring real STS3215 Protocol 1.0 I/O, Dense + GRU `.spol` inference, ToF/IMU/foot filters, slew-rate & thermal hysteresis protection, rate-limited blackbox logging, USB-CDC 1:1 MuJoCo mirroring, and ESP32-S3 Wi-Fi + A/B OTA, alongside the original `runtime_rust/` daemon workspace.

---

## 📖 Illustrated LEGO-Style Assembly & Wiring Guide

Every printable component follows the **Stealth Brutalism** industrial design language (`#363D48` matte carbon + `#222730` dark anodized gunmetal rings, crisp `45°` chamfers, flush rear `KCD1-101` power switch + `USB-C` access, tool-less `14_LIPO_SNAP_DOOR`), built around solder-free M3 nut pockets, internal color-coded power/UART/I2C wire channels, `Ø14 mm` coxa flex-cable pockets, and snap-fit femur spine wire bridges. *(Digitally verified in CAD & CalculiX FEA; physical 3D-print tolerance calibration is pending.)*

- 📖 Full Assembly & Wiring Manual: [docs/ASSEMBLY_GUIDE.md](docs/ASSEMBLY_GUIDE.md) ([Bundle Edition](robots/bundles/hexapod_compact/release/manual/KURULUM_KITAPCIGI.md)) · Bill of Materials: [BOM.csv](robots/bundles/hexapod_compact/release/manual/BOM.csv)

<div align="center">
<img src="cad/renders/compact_exploded_internals.png" alt="Full Robot and Exploded Internals — Stealth Brutalism 1:1 CAD" width="820" />
</div>

<br />

| 1:1 CAD Hero (Stealth Brutalism) | Front Visor & 3×3 LED Eyes | 3-DOF Leg Clamshell |
| :---: | :---: | :---: |
| <img src="cad/renders/compact_hero_3_4.png" alt="Stealth Brutalism 1:1 CAD Hero" width="275" /> | <img src="cad/renders/compact_front_visor.png" alt="Front Visor and 3x3 LED Eyes" width="275" /> | <img src="cad/renders/compact_leg_detail.png" alt="3-DOF Leg Clamshell" width="275" /> |

---

## 🌐 3D Interactive Web Infrastructure (`apps/web_demo/`)

The browser runtime is a full engineering cockpit—not a passive viewer. Every joint angle, foot contact, LiDAR/ToF ray, and neural network forward pass executes client-side with **zero backend dependencies**, using direct client-side MLP inference (plus an optional Two-Brain Parkour orchestrator, snag reflex, and experimental weight-space lab).

### Stealth Brutalism CAD Motion Showcase (Blender 5.3 Cycles OptiX)

Rendered directly from `apps/web_demo/public/assets/hexapod_cad/hexapod_cad_compact.glb` (`960×540`, Cycles OptiX, 32 samples, world-pinned IK gait verified at `0.000 mm` max IK error and `5.65 mm` min belly clearance):

| Front Visor Boot-Up & 3×3 LED Eyes | World-Pinned Tripod Gait Walk |
| :---: | :---: |
| <img src="docs/media/stealth_shot1_visor_boot.png" alt="Stealth Brutalism Front Visor Boot-Up" width="380" /> | <img src="docs/media/stealth_shot2_tripod_walk.png" alt="World-Pinned Tripod Gait Walk" width="380" /> |
| **Rear `KCD1-101` Switch & `USB-C` Orbit** | **Hero 3/4 Stance & R1 Salute** |
| <img src="docs/media/stealth_shot3_rear_kcd1_orbit.png" alt="Rear KCD1-101 Switch and USB-C Orbit" width="380" /> | <img src="docs/media/stealth_shot4_hero_salute.png" alt="Hero 3/4 Stance and R1 Salute" width="380" /> |

### Six Bundled Interactive Web Interfaces

| Route | Source | Purpose |
| :--- | :--- | :--- |
| `/` | [index.html](apps/web_demo/index.html) | **1:1 CAD MuJoCo WASM + Three.js Physics & Policy Simulator** with live 50 Hz telemetry & control |
| `/cad_mechanic.html` | [cad_mechanic.html](apps/web_demo/cad_mechanic.html) | **3D CAD Mechanic Teardown & Motion Inspector** (**81 interactive parts**, dependency checks & X-ray view) |
| `/mini04.html` | [mini04.html](apps/web_demo/mini04.html) | **MINI-04 Companion Simulator** — cute 4-legged `MG90S` desktop quadruped |
| `/presentation.html` | [presentation.html](apps/web_demo/presentation.html) | **Interactive Engineering Presentation Deck** with clickable hardware hotspots & animated system flows |
| `/summary.html` | [summary.html](apps/web_demo/summary.html) | **Executive Summary & Hardware BOM Viewer** |
| `/webinar.html` | [webinar.html](apps/web_demo/webinar.html) | **Interactive Engineering Guide** |

### Interactive Simulator Modes & Live Diagnostics

| Mode / Shortcut | Subsystem | Description |
| :--- | :--- | :--- |
| **RL Policy** | `JsonMlpPolicyRunner` | Direct client-side MLP policy inference with SHA-256 artifact integrity verification |
| **Inverse Kinematics** | `CadHexapodController` | Analytical 1:1 CAD tripod gait controller for instant live A/B comparison against RL policies |
| **18-Joint Sim `[J]`** | Servo Telemetry Lab | Real-time 18-servo angle & STS3215 torque inspector (max ~`2.94 N·m`), `Walk IK` / `Auto-Sweep` / `Manual` sliders, and total servo load bar |
| **ToF `[F]`** | Dual VL53L8CX Visuals | Live ToF laser frustum & 63-cell (`9×7`) 2.5D terrain elevation heightmap overlay |
| **Map `[G]`** | `OnboardTofMazeMapper` | Live `5 cm` 2D onboard ToF occupancy map (SLAM) & **A\*** path planner (`FREE` / `WALL` / `A*` / `ToF`) |
| **PARKOUR `[K]`** | Two-Brain Orchestrator | Autonomous mode switching across `NORMAL`, `NARROW_SLIT`, `LOW_WIDE_CRAWL`, `WALL_MANTLE`, `DESCENT_DROP`, plus inverted `righting` |
| **BAM** | BAM v3 Sim-to-Real | Toggles BAM v3 (`250D → 19D` Walk & Wallclimb) with `20 ms` latency & battery voltage-sag physics |
| **WSP** | **Weight-Space Surgery Lab** | Experimental runtime surgery (`off` / `surgical` / `boost`) directly on MLP weight matrices (`W0, b0, W1, b1, W2, b2`) for L/R output symmetrization, corridor centering, proactive stall braking, ceiling crouch activation, and Jacobian-locked tripod clearance—without retraining |

### Eight Interactive 3D USAR & Parkour Arenas

| ID | Arena Name | Primary Challenge |
| :--- | :--- | :--- |
| `0` | **Full Obstacle & Bridge Course** (`mini_spider_gauntlet`) | End-to-end multi-terrain gauntlet combining bridges, steps, and clutter |
| `1` | **Narrow Corridor & S-Maze** (`narrow_squeeze_maze`) | Lateral squeeze & tight cornering under ToF wall-clearance constraints |
| `2` | **Rubble & Step Climb** (`micro_rubble_climb`) | Unstructured debris traversal & step-climbing torque validation |
| `3` | **Flip & Recovery Arena** (`inverted_recovery_arena`) | Upside-down drop & autonomous `self_righting` recovery |
| `4` | **Closed Labyrinth** (`zero_exit_labyrinth`) | Onboard 2D SLAM exploration & dead-end escape behavior |
| `5` | **U-Dead-End Zigzag Maze** (`dead_end_u_maze`) | Stall detection (`stallEma`), A\* replanning, and U-turn recovery |
| `6` | **Parkour Showcase** (`parkour_showcase`) | `28 cm` narrow slit + `9.5 cm` vertical wall mantle |
| `7` | **Rubble Mountain Slope Descent** (`rubble_slope_descent`) | `24 cm` cascade descent with active pitch/roll stabilization |

### Interactive Keyboard & Disturbance Controls

| Key(s) | Action |
| :--- | :--- |
| `W` / `S` / `A` / `D` or Arrow Keys + `Q` / `E` | Omnidirectional velocity & yaw steering ($V_x$, $V_y$, $\omega_z$) |
| `1` – `5` | Trigger pure RL skills: `1` Walk, `2` Prowl, `3` Threat, `4` Righting, `5` Climb |
| `T` / `M` | Instant A/B toggle between `RL Policy` and `Inverse Kinematics` |
| `I` / `B` / `P` | Disturbance tests: `I` benchmark lateral push, `B` throw heavy physics ball, `P` air-drop impulse recovery |
| `J` / `F` / `G` / `K` | Toggle `18-Joint Sim`, `ToF` laser frustum, `2D SLAM Map`, and `PARKOUR` two-brain mode |
| `R` / `Space` / `V` | `R` reset simulation, `Space` pause/resume, `V` reset camera view |

**Live 50 Hz Telemetry & Contacts HUD:** Continuously streams Physics FPS, forward/lateral velocity ($V_x$, $V_y$), yaw rate ($\omega_z$), base height ($Z$), a live Peak Torque ($\tau$) chart, 6-leg tripod contact indicators (`L1–R3`), a `1.5 Hz` gait phase clock, and a real-time stance timeline.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TB
    SSOT["Single Source of Truth<br/>(robots/bundles/*/blueprint.yaml &amp; spec/schemas/*.json)"]
    SSOT --> CAD["5-Gate Fail-Closed Pipeline<br/>(build123d CAD -&gt; DfAM/Bed-Fit -&gt; MuJoCo+BAM -&gt; Manual/BOM -&gt; bundle.seal.json)"]
    SSOT --> TRAIN["RL &amp; Imitation Training<br/>(PPO / Curriculum DAgger / MultiSkillTrainer / VisionNavigationTrainer)"]
    TRAIN --> EXPORT["JSON MLP Policy Export<br/>(weights + SHA-256 integrity seal)"]

    CAD --> WEB["Browser 3D Simulator<br/>(apps/web_demo: MuJoCo WASM + Three.js)"]
    EXPORT --> WEB

    CAD --> DESKTOP["Native Desktop R&amp;D Simulator<br/>(apps/desktop_sim: OpenGL MuJoCo + Dear PyGui HUD + FPV + LiDAR)"]
    EXPORT --> DESKTOP

    CAD --> RUST["Fail-Closed Rust Hardware Runtime<br/>(runtime_rust: robotd + sensord + linkd + robotctl)"]
    EXPORT --> RUST
```

- **Single Source of Truth:** Every joint limit, PD gain, link length, sensor bus, and RL contract is declared once in `blueprint.yaml` / `robot.yaml` and validated against strict JSON Schemas (`spec/schemas/`).
- **Sim2Web Golden Parity:** Python and TypeScript/Node.js inference outputs match within **$2.42 \times 10^{-6}$** max absolute error across 1,000 samples (strictly below the $10^{-5}$ gate).
- **Native Desktop R&D Console ([apps/desktop_sim/](apps/desktop_sim/)):** Hardware-accelerated OpenGL MuJoCo + Dear PyGui cyberpunk HUD featuring 6 live skill buttons, First-Person View (FPV) Spider-Eye camera, 16-ray LiDAR, and Red Waypoint Orb tracking.

---

## 🔩 Hardware Morphologies, Parametric CAD & 5-Gate Fail-Closed Pipeline

> [!IMPORTANT]
> **Digital Verification Only:** The CAD parts, print plates, and BOMs below pass all automated digital BRep, DfAM, and MuJoCo physics gates, but **have not been physically printed or bench-tested yet**. Printer-specific tolerances and slicer settings are not finalized.

### Hexapod Blueprint Specifications

| Platform | DOF | Chassis (`L×W×H`) | Link Lengths (`Coxa/Femur/Tibia`) | Compute & Power | Actuators & Sensors | Print Bed & Materials |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **[hexapod_compact](robots/bundles/hexapod_compact/blueprint.yaml)** | 18 | `180×128×40.8 mm` (`180.0×129.6×38.9 mm` lower hull) | `54 / 70 / 92 mm` | ESP32-S3 DevKitC-1 · 3S `1500 mAh` LiPo (`1904.9 g` est.) | 18× STS3215 12V Dual-UART (`2.94 N·m`), `6× VL53L8CX ToF` in live web sim (`2×` front in v1 blueprint), MPU6050, MLX90640 Thermal, OV2640 Cam, TCA9548A Mux | `180×180 mm` bed · PETG + TPU 95A feet |
| **[hexapod_pi5](robots/bundles/hexapod_pi5/blueprint.yaml)** | 18 | `206×161×40.8 mm` | `55 / 82 / 100 mm` | Raspberry Pi 5 + Active Cooler · 3S `2200 mAh` LiPo | 18× STS3215 12V Dual-UART (`2.94 N·m`), `6× VL53L8CX ToF` in live web sim (`2×` front in v1 blueprint), MPU6050, MLX90640 Thermal, RPi Wide Cam, TCA9548A Mux | `220×220 mm` bed · PETG + TPU 95A feet |

*Legacy simulation-only MJCF archetypes ([octopod_8leg](robots/octopod_8leg/robot.yaml) 24-DOF and [quadruped_8dof](robots/quadruped_8dof/robot.yaml) 8-DOF) also remain in the repository for schema and Curriculum DAgger regression tests.*

### Stealth Brutalism Design Language & 4-Gate Mechanical CI

- **Industrial Design Language:** `#363D48` matte carbon shell + `#222730` dark anodized gunmetal rings, `45°` structural chamfers, flush rear `KCD1-101` power switch + `USB-C` panel access, tool-less `14_LIPO_SNAP_DOOR`, rear-down `02_VISOR_POD` (`2.57%` overhang), and `03B_BUS_SHELF` (`2.30%` overhang).
- **4-Gate Mechanical CI (Compact Edition):**
  - **Watertight & Bed Fit:** `16/16` watertight STLs, all plates within `180×180 mm` bed bounds (`min_z = 0.0 mm`).
  - **Fastener Engagement:** `97.4%–100.0%` fastener wall engagement across clamshells and brass insert bosses.
  - **Clash & Kinematics:** `0.00 mm³` static interference, `0` ghost pushrods.
  - **100% BOM Parity (`1904.9 g` est. total mass):** `4× M3×25`, `12× M3×40`, `18× M3×45`, `12× M3×22`, `6× M3×16`, `48` DIN 934 M3 nuts, `29` brass heat-set inserts (`4× M3` + `25× M2.5`), `97` M2.5 screws, `12` M2 screws.

### CAD Hardware Visual Gallery

| 1:1 CAD Hero | Front Visor & 3×3 LEDs | Exploded Internals | Leg Clamshell Mechanism |
| :---: | :---: | :---: | :---: |
| <img src="cad/renders/compact_hero_3_4.png" alt="Compact Hero" width="210" /> | <img src="cad/renders/compact_front_visor.png" alt="Front Visor and 3x3 LEDs" width="210" /> | <img src="cad/renders/compact_exploded_internals.png" alt="Exploded Internals" width="210" /> | <img src="cad/renders/compact_leg_detail.png" alt="Leg Detail" width="210" /> |

<details>
<summary><b>📖 Print Plates, Wiring Schematic & 18-Servo ID Map (Click to Expand)</b></summary>
<br />

| 04 · 180×180 mm Print Plates | 05 · Power & GPIO Wiring | 06 · 18-Servo ID Map |
| :---: | :---: | :---: |
| <img src="docs/media/manual_en_04_print_plates.png" alt="Manual 04" width="260" /> | <img src="docs/media/manual_en_05_wiring_diagram.png" alt="Manual 05" width="260" /> | <img src="docs/media/manual_en_06_servo_id_map.png" alt="Manual 06" width="260" /> |

</details>

### 5-Layer Fail-Closed Contract Gates ([ADR 0004](docs/adr/0004-fail-closed-cad-to-rust-bundle.md))

No CAD bundle can be sealed or deployed to hardware unless all five gates pass sequentially:

1. **Gate 1 — Blueprint Schema & Material Contracts:** Validates against `robot_blueprint.schema.json` (`additionalProperties: false`); rejects structural `PLA`, RF-blocking `PETG-CF` on antenna lids, and non-nozzle-multiple wall thicknesses.
2. **Gate 2 — DfAM & Print-Bed Fit:** Verifies BRep `5.80 mm` M3 nut pockets, `20.50 mm` passive horn bearings, internal wire channels, watertight STLs, `Z_min = 0.0`, and strict `180×180 mm` / `220×220 mm` bed bounds.
3. **Gate 3 — 1:1 MuJoCo + BAM Physics:** Enforces static tilt $\le 2.5^\circ$, `2.94 N·m` torque limit, `22 mm` step-climb clearance, `200`-pose self-collision check, and `12.0 V → 10.2 V` voltage-sag survival.
4. **Gate 4 — Assembly Manual & BOM Integrity:** Verifies `KURULUM_KITAPCIGI.html`, `.md`, `BOM.csv`, and every referenced render image exist on disk.
5. **Gate 5 — Golden Parity & Cryptographic Seal:** Enforces `< 1e-5` Python/JS/Rust inference parity and seals all artifact hashes into `bundle.seal.json`.

---

## 🛡️ Structural Strength — CalculiX FEA Verification (FDM PETG)

Linear-static finite-element verification executed with **CalculiX `ccx 2.20`** and **Gmsh `4.13.1`** using quadratic **`C3D10` tetrahedra** (`0.0%` force equilibrium error across all load cases). Conservative isotropic FDM PETG properties: **`E = 2100 MPa`**, **`ν = 0.38`**, **`ρ = 1270 kg/m³`**, and conservative yield limit **`30 MPa`**.

### Before → After Reinforcement Results

| Part | Load Case | Peak Stress (Before → After) | Max Deflection (Before → After) | Safety Factor (Before → After) | Basis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`11_TIBIA_L`** | `25 N` Y | `88.97 → 19.53 MPa` | `4.88 → 0.74 mm` | **`0.67 → 3.07`** | 2-half shared |
| **`11_TIBIA_L`** | `50 N` Y | `161.88 → 28.70 MPa` | `9.68 → 1.47 mm` | **`0.37 → 2.09`** | 2-half shared |
| **`08_FEMUR_L`** | `25 N` Y | `38.94 → 22.91 MPa` | `1.89 → 1.51 mm` | **`1.54 → 2.62`** | 2-half shared |
| **`06_COXA_BOT`** | `25 N` Z | `49.35 → 17.35 MPa` | `1.49 → 0.52 mm` | **`1.22 → 3.46`** | 2-half shared |
| **`01_CH_LOWER`** | `50 N` Z | **`6.65 MPa`** | **`0.23 mm`** | **`4.51`** | Single piece |

### Verified CalculiX Von Mises Contour Plots

| `11_TIBIA_L` — `25 N` Y (After) | `08_FEMUR_L` — `25 N` Y (After) |
| :---: | :---: |
| <img src="docs/media/fea_tibia_25n_after.png" alt="CalculiX FEA Contour — 11_TIBIA_L 25N Y After" width="390" /> | <img src="docs/media/fea_femur_25n_after.png" alt="CalculiX FEA Contour — 08_FEMUR_L 25N Y After" width="390" /> |
| **`06_COXA_BOT` — `25 N` Z (After)** | **`01_CH_LOWER` — `50 N` Z (Single Piece)** |
| <img src="docs/media/fea_coxa_25n_after.png" alt="CalculiX FEA Contour — 06_COXA_BOT 25N Z After" width="390" /> | <img src="docs/media/fea_chassis_50n.png" alt="CalculiX FEA Contour — 01_CH_LOWER 50N Z" width="390" /> |

> *Note: Peak stress numbers in the table are evaluated from full `C3D10` solver extrema (used for conservative SF calculations). Contour plot color bars (`8.22`, `19.0`, `10.9`, `4.99 MPa`) use element-averaged shading scales so bulk load paths remain legible.* *(Digital FEA only; anisotropic FDM layer adhesion must still be confirmed on physical prints.)*

---

## 🧠 Hierarchical Locomotion, BAM v3 Physics & Reactive Reflex Stack

### Two-Brain Hierarchical Architecture
- **10 Hz High-Level Navigator (`policy_nav`, `96D → 6D`):** Fuses front/lateral ToF clearances, the `63`-cell (`9×7`) elevation heightmap, IMU telemetry, and stall EMA into omnidirectional velocity ($V_x, V_y, \omega_z$) and body-posture commands (`body_height`, `pitch`, `roll`).
- **50 Hz Low-Level Specialist Skills:** Modular policies for `walk`, `wallclimb`, `squeeze`, `descent`, and `righting` (plus the unified `86D` shared-contract `walk`, `prowl`, `threat`, and `self_righting` skill suite in [apps/train_skills/train_all.py](apps/train_skills/train_all.py)).

### Solving 2M-Step PPO Collapse with Curriculum DAgger
Pure PPO in high-DOF legged spaces (24-DOF Octopod) frequently collapses into a *"stand still and don't fall"* local minimum under uncoordinated exploration noise. By training a `128×128 ELU` policy with **stratified, balanced Curriculum DAgger** against a kinematic tetrapod expert, Spider Lab recovers full omnidirectional velocity tracking and high-impact disturbance rejection.

### BAM v3 Electromechanical Actuator & Backlash Engine ([packages/core/actuator_bam.py](packages/core/actuator_bam.py))
Joint torques in training and simulation pass through a vectorized electromechanical model (`BAMActuatorConfig` default and `for_sts3215_mini()` profiles), calibrated 1:1 against the **[WiredWhite 18-DOF Hexapod Servo Torque, BAM Dynamics & Power Distribution Calculator](https://wiredwhite.com/calcs/18-dof-hexapod-servo-torque-bam-dynamics-power-distribution-calculator/)** (verified in [tests/test_actuator_bam.py](tests/test_actuator_bam.py) and documented in [docs/implementation/12-hardware-powertrain-and-cad-constraints.md](docs/implementation/12-hardware-powertrain-and-cad-constraints.md) & [docs/implementation/13-bam-actuator-fall-prevention-and-vision-navigation.md](docs/implementation/13-bam-actuator-fall-prevention-and-vision-navigation.md)):
- **Battery & Voltage Sag:** `12.0 V` nominal 3S LiPo (`9.0 V` floor), `0.012 V/(N·m)` bus sag gain.
- **Motor Constants:** `kt = 1.65 N·m/A`, `ke = 0.72 V·s/rad`, `R_wind = 1.05 Ω` in the default profile (`kt = 1.35 N·m/A`, `ke = 0.68 V·s/rad`, `R_wind = 1.10 Ω` in `for_sts3215_mini()`).
- **Gearbox & Backlash:** Coulomb (`0.035 N·m`) + Stribeck (`0.025 N·m`) friction, `4%` gear mesh loss, and `±0.8°` (`0.014 rad`) mechanical backlash dead-band hysteresis.

### 5-Stage Reactive Fall-Prevention & Climbing Reflexes ([packages/core/reflex_fall_prevention.py](packages/core/reflex_fall_prevention.py))
1. **Reactive Outrigger Brace:** Triggers at Roll $> 15^\circ$ or Roll Rate $> 1.2\text{ rad/s}$, widening the support polygon and lowering CoM.
2. **Compliant Landing & Damping:** Dynamically scales joint damping (`1.85× kd`) and softens stiffness (`0.70× kp`) on impact to absorb energy without bouncing.
3. **CSIRO Weaver Blind Probing:** Extends legs downward when stepping off ledges until ground contact is re-established.
4. **Arachnid Mantle / Climbing Reflex:** Activates at `~7°` nose-up pitch, pitching front femurs up to hook ledges while rear legs drive forward.
5. **Stilt Rubble Stance & Vertical Probing:** Narrows stance radius from `82 cm` to `55 cm` with vertical column probing for dense rubble corridors.

---

## 🦀 Fail-Closed Rust Hardware Runtime (`spider_rs/` & `runtime_rust/`)

### Linux-Free ESP32-S3 + Windows Host Stack ([spider_rs/](spider_rs/))
A standalone, Microduck-inspired Rust workspace with **zero Linux/systemd dependency**, where one shared `#![no_std]`, zero-heap-allocation control core (`spider_core`) drives both **ESP32-S3** and **Windows 1:1 MuJoCo simulation**:
- **Real Bus & Sensor Stack:** Feetech STS3215 Protocol 1.0 (`PING`, `READ_DATA`, `SYNC_WRITE`, sign-magnitude velocity, 1 Hz voltage/temp/current), `ToFSensorFilter` (Median-3 + `hip < -0.55 rad` / `14 cm` self-hit mask + VL53L8CX `target_status`), `ImuFilter` + staleness tracker, and `FootContactEstimator`.
- **Hardware Protection, LED, USB-CDC & Personality:** `SlewRateLimiter`, `60–75 °C` thermal derating + `<= 65 °C` hysteresis latch + 5 s thermal auto-relax, `led.rs` status patterns (`GPIO48`), plug-and-play `PolicyBank` (`Walk`/`Prowl`/`Threat`/`Climb`), `Wave` & `Fold` gestures, `0.3 Hz` idle breathing + ToF curiosity, `GPIO14` LEDC piezo chirp, 10 Hz autonomous Nav GRU (`build_obs_nav_90`, `--nav-policy`) with operator preemption, bidirectional USB-CDC RPC, rate-limited `EventRing<64>`, 5 s RAM `BlackboxRing<250>`, `esp_reset_reason()` diagnostics, and rotating JSONL recording (`spider_link --record`).
- **Mobile Web Remote, USB-CDC Mirroring & Wi-Fi TCP OTA:** Core 1 serves a zero-install mobile web remote on `:80` (`GET /`, `/api/status`, `POST /api/cmd`), alongside `spider_link --usb COMx --mirror-mujoco`, `:9201` JSON-RPC, and `:9202` SHA-256 verified `EspOta` (`spider-ctl ota-upload`) with a 50-tick OTA health gate.
- **Verified Metrics:** Strict `#![no_std]` check passing; **31/31** workspace unit tests passing; `firmware_esp32s3` (`xtensa-esp32s3-espidf`) release ELF compiled (`2,007,912 bytes` / `~1.91 MB`, `esp-idf v5.3.2` + `141.25 KB` `policy_walk.spol`); `policy_walk.spol` (`141.25 KB`, **40.70 µs/inf**, parity `8.345e-7`) & `policy_nav_gru.spol` (`585.89 KB`, **171.94 µs/inf**, parity `7.525e-7`); closed-loop MuJoCo `vx=0.5` walked `+0.90 m` in `3 s` at `49.99 Hz`.
- **Hardware Bring-Up Warning:** Firmware is compiled to Xtensa silicon ELF, **not yet physically flashed** to an ESP32-S3 board. See [spider_rs/README.md](spider_rs/README.md) for quick-start commands and mandatory physical power/wiring/sensor best practices (isolated Buck, star ground, fuse + E-stop, silicone service loops, ToF optical baffle, 1-leg bench test).

### Legacy 3-Process Daemon Workspace ([runtime_rust/](runtime_rust/))
Written in **Rust 1.89 (Edition 2024)**, splitting authority across 6 workspace crates (`robotd`, `sensord`, `linkd`, `robotctl`, `robot_core`, `proto`) over strict JSON-RPC 2.0 NDJSON.

---

## 📊 Verified Benchmarks & Golden Parity

> [!NOTE]
> The velocity tracking and $1.4\text{ m/s}$ push-recovery tables below are from the **legacy 24-DOF Octopod Curriculum DAgger** suite (`robots/octopod_8leg/`). The newer **18-DOF 1:1 CAD Hexapod** policies are evaluated interactively across the 8 USAR/parkour arenas in `apps/web_demo/`.

- **Sim2Web Golden Parity:** Verified **$2.42 \times 10^{-6}$** max absolute error between Python and TypeScript/Node.js inference across 1,000 samples (tolerance $< 10^{-5}$).

### Legacy 24-DOF Octopod — Nominal Velocity Tracking (5-Seed Deterministic)

| Scenario | Target $[V_x, V_y, \omega_z]$ | Measured | Tracking % | Base $Z$ | Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Stop** | $[0.00, 0.00, 0.00]$ | $0.000\text{ m/s}$ | 100.0% | $0.141\text{ m}$ | ✅ Pass |
| **Turn Left (CCW)** | $[0.00, 0.00, +0.60]$ | $+0.697\text{ rad/s}$ | 116.2% | $0.145\text{ m}$ | ✅ Pass |
| **Turn Right (CW)** | $[0.00, 0.00, -0.60]$ | $-0.691\text{ rad/s}$ | 115.2% | $0.145\text{ m}$ | ✅ Pass |
| **Reverse** | $[-0.25, 0.00, 0.00]$ | $-0.276\text{ m/s}$ | 110.4% | $0.144\text{ m}$ | ✅ Pass |
| **Strafe Left / Right** | $[0.00, \pm 0.25, 0.00]$ | $\pm 0.233\text{ m/s}$ | 93.3% | $0.148\text{ m}$ | ✅ Pass |
| **Forward** | $[+0.45, 0.00, 0.00]$ | $+0.409\text{ m/s}$ | 90.8% | $0.147\text{ m}$ | ✅ Pass |

### Legacy 24-DOF Octopod — 4-State $1.4\text{ m/s}$ Push Recovery (5-Seed)

| State | Impulse Direction | Impact $V$ | $+400\text{ ms } V$ | Max Tilt | Min $Z$ | Fall Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Standing** | $+45^\circ$ Diagonal | $1.400\text{ m/s}$ | $0.004\text{ m/s}$ | $0.6^\circ$ | $0.142\text{ m}$ | **0.0%** |
| **Walking Forward** | $+180^\circ$ Head-on | $1.111\text{ m/s}$ | $0.508\text{ m/s}$ | $8.3^\circ$ | $0.134\text{ m}$ | **0.0%** |
| **Walking Reverse** | $+0^\circ$ Rear | $1.064\text{ m/s}$ | $0.317\text{ m/s}$ | $5.7^\circ$ | $0.133\text{ m}$ | **0.0%** |
| **Lateral Strafe** | $-90^\circ$ Side | $1.238\text{ m/s}$ | $0.561\text{ m/s}$ | $5.1^\circ$ | $0.124\text{ m}$ | **0.0%** |

---

## 🚀 Quick Start & Developer Workflows

### 0. Prerequisites & Isolated Environments (No `.env` / API Keys Required)
This project runs **100% locally**—no `.env` file, cloud service, or external API keys are required. Use isolated environments so dependencies never bloat your system Python:

- **Browser 3D Simulator Only (Lightweight):** Requires **Node.js 20+** only—zero Python, PyTorch, or CAD packages needed.
- **Python RL, Tests & Desktop Sim (Isolated `.venv`):**
  ```bash
  python -m venv .venv
  # Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
  pip install -e ".[dev,gpu]"
  # Optional (only for apps/desktop_sim): pip install dearpygui rich
  ```
  *(Or with [uv](https://docs.astral.sh/uv/): `uv sync --extra dev --extra gpu`)*
- **Parametric CAD Rebuild (Optional, Isolated `uv` Env):** Heavy OpenCASCADE/VTK CAD dependencies are **only** needed if you regenerate STLs/bundles, and can be run ephemerally without polluting `.venv`:
  ```bash
  uv run --with build123d --with trimesh --with vtk --with mujoco --with pyyaml --with jsonschema --with numpy --no-project python -m apps.robot_cli build --robot hexapod_compact
  ```
- **Rust Runtime (Optional):** Requires **Rust 1.89+** (`cargo test` inside `runtime_rust/`).

### 1. Launch the 3D Interactive Web Simulator
```bash
npm --prefix apps/web_demo install
npm run web:dev
```
Once Vite starts, open:
- `http://localhost:5173/` — 3D MuJoCo WASM + Three.js Simulator
- `http://localhost:5173/cad_mechanic.html` — Interactive 3D CAD Teardown (**81 interactive parts**), Dependency Check & Live Joint Motion Inspector
- `http://localhost:5173/mini04.html` — **MINI-04** Cute 4-Legged `MG90S` Companion Simulator
- `http://localhost:5173/presentation.html` — Interactive Engineering Presentation Deck
- `http://localhost:5173/summary.html` — Executive Summary & Hardware BOM
- `http://localhost:5173/webinar.html` — Interactive Engineering Guide

### 2. Launch the Native Desktop R&D Simulator (OpenGL MuJoCo + Dear PyGui HUD)
```bash
python -m apps.desktop_sim.main
# or on Windows:
.\run_desktop.bat
```

### 3. Unified CAD-to-Rust CLI (`apps.robot_cli`)
```bash
python -m apps.robot_cli scaffold --name my_hexapod --archetype hexapod
python -m apps.robot_cli build --robot hexapod_compact
python -m apps.robot_cli verify --robot hexapod_compact
python -m apps.robot_cli train --robot hexapod_compact --total-steps 50000
python -m apps.robot_cli run-rust --robot hexapod_compact --bus sim
```

### 4. Multi-Skill RL Training & Verification Suite
```bash
python -m apps.train_skills.train_all
pytest
npm run test:parity
```

---

## 📁 Repository Layout

```text
spider-robot/
├── apps/
│   ├── web_demo/          # 3D MuJoCo WASM + Three.js simulator, Deck, Summary & Interactive Guide
│   ├── desktop_sim/       # Native OpenGL MuJoCo + Dear PyGui HUD, FPV Cam & LiDAR
│   ├── robot_cli/         # Unified CAD-to-Rust scaffold/build/verify/train/run-rust CLI
│   ├── train_cli/         # PPO & Curriculum DAgger training CLI
│   ├── train_skills/      # Shared 86D multi-skill training pipeline
│   └── train_vision/      # Vision & ToF navigation trainer
├── packages/
│   ├── core/              # Contract validators, BAM v3 actuator, 5-stage reflexes, telemetry
│   ├── algos/             # PPO, DAgger, Motion Engine, Vision Navigator
│   ├── envs/              # Vectorized MuJoCo & obstacle environments, rewards, observations
│   ├── export/            # Python -> JSON MLP policy exporter
│   ├── platform/          # 5-gate fail-closed bundle builder & cryptographic sealer
│   └── web/               # TypeScript MLP port, Weight-Space Surgery, checksum & parity
├── robots/
│   ├── bundles/           # hexapod_compact & hexapod_pi5 blueprints + sealed releases
│   ├── generator/         # Parametric MJCF / XML generator
│   ├── hexapod_6leg/      # 18-DOF hexapod specs
│   ├── octopod_8leg/      # 24-DOF octopod specs
│   └── quadruped_8dof/    # 8-DOF quadruped specs
├── cad/                   # Parametric build123d archetypes, electronics, STLs, renders & manuals
├── spider_rs/             # Linux-free ESP32-S3 + Windows Host Rust stack (spider_core, spider_sim, spider_link, spider_ctl, firmware_esp32s3)
├── runtime_rust/          # Legacy 6-crate daemon workspace (robotd, sensord, linkd, robotctl)
├── spec/schemas/          # Strict JSON Schemas (blueprint, policy, bundle, IPC, robot, experiment)
├── docs/                  # Architecture Decision Records (ADR 0001–0004), notes & live media
└── tests/                 # Unit, contract-gate, BAM v3, reflex & parity test suites
```

---

## 🙏 Acknowledgements & References

- **[WiredWhite](https://wiredwhite.com/)** — **[18-DOF Hexapod Servo Torque, BAM Dynamics & Power Distribution Calculator](https://wiredwhite.com/calcs/18-dof-hexapod-servo-torque-bam-dynamics-power-distribution-calculator/):** Used as our electromechanical powertrain sizing and Sim-to-Real calibration reference (3S LiPo voltage sag, Back-EMF torque ceiling, Stribeck gearbox friction, and STS3215 thermal/torque margins). Referenced and implemented across:
  - **Actuator Model & Parity Verification:** [packages/core/actuator_bam.py](packages/core/actuator_bam.py) and [tests/test_actuator_bam.py](tests/test_actuator_bam.py) (`test_bam_actuator_wiredwhite_parity`)
  - **RL Sim-to-Real Training (BAM v2):** [packages/algos/motion_engine/train_hexapod_parkour_sim2real_bamv2.py](packages/algos/motion_engine/train_hexapod_parkour_sim2real_bamv2.py)
  - **Browser Sim2Web Physics & Powertrain Telemetry:** [apps/web_demo/src/physics.ts](apps/web_demo/src/physics.ts), [apps/web_demo/src/presentation.ts](apps/web_demo/src/presentation.ts), and [apps/web_demo/webinar.html](apps/web_demo/webinar.html)
  - **Powertrain & CAD Constraint Calculations:** [docs/implementation/12-hardware-powertrain-and-cad-constraints.md](docs/implementation/12-hardware-powertrain-and-cad-constraints.md) and [docs/implementation/13-bam-actuator-fall-prevention-and-vision-navigation.md](docs/implementation/13-bam-actuator-fall-prevention-and-vision-navigation.md)
- **[Microduck](https://github.com/apirrone/microduck):** Inspired the isolated 3-process Rust runtime architecture (`robotd` / `sensord` / `linkd`), the shared multi-skill observation contract, and the backlash hysteresis modeling in our Sim-to-Real actuator stack.

---

## 📄 License

Distributed under the **MIT License** — see [LICENSE](LICENSE) for details.  
*(Note: The Rust workspace crates under [runtime_rust/](runtime_rust/) specify `Apache-2.0` in [runtime_rust/Cargo.toml](runtime_rust/Cargo.toml).)*

<div align="center">

If you find **Spider Lab** useful for your robotics, RL, or Sim2Web work, consider giving it a ⭐ **Star**!

</div>
