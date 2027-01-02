# 🛠️ HEXAPOD_COMPACT — 1:1 CAD Assembly & Wiring Manual

**180 × 128 mm Main Chassis · Coxa 54 / Femur 70 / Tibia 92 mm · ~1.93 kg Assembled Mass · 18-DOF STS3215**

> [!WARNING]
> **Simulation-Only / Not Physically Verified:** All parts, tolerances, electronics clearances, and physics checks in this manual are **digitally verified in BRep CAD and MuJoCo simulation only**. They have **not yet been physically 3D-printed, assembled, or bench-tested**. Printer-specific tolerances, stress fillets, and slicer profiles are not finalized—always test-fit `Plate_00_Test_Kuponu.stl` before printing the full chassis.

**Recommended Filament & Print Profile (Digital Target):**
- **Structural Chassis & Legs:** `PETG` (`0.4 mm` nozzle, `0.20 mm` layer height, `4–5` perimeters, `35–40%` Gyroid infill, `20–40%` fan). **Do NOT use PLA** (heat/creep risk under servo load).
- **RF Top Lid (`04_CH_TOP_LID`):** Non-carbon `PETG` only (avoid `PETG-CF` so ESP32-S3 Wi-Fi/BLE RF is not attenuated).
- **Flexible Feet & Skid Rails:** `TPU 95A`.

---

## 📦 Section 1 — Full Hexapod & 15 Modular Print Parts (Support-Free `Z_min = 0`)

<div align="center">
<img src="media/manual_en_01_overview.png" alt="Full Hexapod and 15 Modular Print Parts" width="860" />
</div>

| Part Code | Qty | Material | Dimensions (`L×W×H` mm) | Unit Mass | Engineering Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `00_TEST_COUPON` | `0×` | `PETG` | `66.0×48.0×12.0` | `31.8 g` | 25-min calibration test coupon (print this first!) |
| `01_CH_LOWER` | `1×` | `PETG` | `180.0×122.8×39.2` | `235.5 g` | Lower chassis tub (yaw pockets, wire channels, USB-C & switch cutouts) |
| `02_VISOR_POD` | `1×` | `PETG` | `33.2×63.2×16.0` | `19.3 g` | Slide-in front sensor cartridge (`2× VL53L8CX`, `OV2640`, `18× WS2812B-2020`, `940 nm` IR-pass acrylic) |
| `03_BRAIN_SLED` | `1×` | `PETG` | `96.0×52.8×5.0` | `14.8 g` | Insulated lower electronics sled (`ESP32-S3`, `UBEC`, `Mux`, `IMU`) |
| `03B_BUS_SHELF` | `1×` | `PETG` | `38.0×46.0×12.8` | `5.8 g` | Upper shelf for `Waveshare Bus Adapter (A)` (`28×37 mm` hole pattern) |
| `04_CH_TOP_LID` | `1×` | `PETG` | `180.0×122.8×23.4` | `101.6 g` | Non-carbon `PETG` quick-release top lid (`4× M3×10`), front forehead `MLX90640` + side/ceiling ToF windows |
| `05_SKID_RAILS` | `1×` | `TPU 95A` | `86.0×49.6×3.4` | `5.3 g` | Bottom dovetail belly skid rails |
| `06_COXA_BOT` | `6×` | `PETG` | `62.5×33.9×21.6` | `13.5 g` | Lower coxa shell (`Ø20.5 mm Passive_Horn` bearing + `M3` nut pocket) |
| `07_COXA_TOP` | `6×` | `PETG` | `62.5×33.9×21.6` | `14.4 g` | Upper coxa shell (`Ø14 mm` flex cable pocket + `0°` alignment notch) |
| `08_FEMUR_L` | `6×` | `PETG` | `78.0×36.4×21.6` | `14.1 g` | Left femur shell with dorsal `6.5×5.0 mm` cable channel |
| `09_FEMUR_R` | `6×` | `PETG` | `78.0×36.4×24.1` | `13.9 g` | Right femur shell (`5.80 mm` M3 nut pockets + dovetail locks) |
| `10_FEMUR_SPINE_SNAP` | `6×` | `PETG` | `41.5×38.0×5.9` | `6.3 g` | Tool-free snap-fit femur cable cover |
| `11_TIBIA_L` | `6×` | `PETG` | `102.5×30.4×21.6` | `14.7 g` | Left tibia shell (`12 mm` hex foot tip) |
| `12_TIBIA_R` | `6×` | `PETG` | `102.5×30.4×21.6` | `13.5 g` | Right tibia shell (`Passive_Horn` seat + `M3` nut pocket) |
| `13_FOOT_TPU_CLAW` | `6×` | `TPU 95A` | `16.6×15.2×23.4` | `1.8 g` | Conical 3-claw TPU grip boot |

---

## 🧾 Section 2 — Complete Bill of Materials ([BOM.csv](../robots/bundles/hexapod_compact/release/manual/BOM.csv))

> [!NOTE]
> Hardware CAD mounts **`5× VL53L8CX` ToF** sensors (`2×` front in `02_VISOR_POD`, `2×` side + `1×` ceiling in `04_CH_TOP_LID`) via `TCA9548A (0x70)` channels `0–4`. The interactive 3D web simulator (`apps/web_demo/`) adds a 6th rear ToF sensor for 360° maze/parkour navigation.

| Category | Component | Qty | Specification / Notes | Mounting Location |
| :--- | :--- | :---: | :--- | :--- |
| **Filament** | `PETG` | `625.2 g` | `0.4 mm` nozzle, `4–5` walls, `35%` Gyroid (No PLA) | `Plate_00` .. `Plate_03` |
| **Filament** | `TPU 95A` | `10.9 g` | Flexible high-grip claw feet & skid rails | `Plate_04` |
| **Actuators** | `Feetech STS3215` (12V, `30 kg·cm`) | `18` | `0–4095` ticks, zero center = `2048` | Yaw, Hip & Knee joints |
| **Mechanical** | `Passive_Horn_01` Idler Disc | `12` | `Ø20.0 × 3.1 mm` | Yaw & Knee opposite walls |
| **Fasteners** | `M3×10 mm` Socket Head Cap Screw | `4` | Top lid retention | `04_CH_TOP_LID` |
| **Fasteners** | `M3×40 mm` Socket Head Cap Screw | `12` | Dual-shell Coxa clamp bolts (`2×` per leg) | `06_COXA_BOT` + `07_COXA_TOP` |
| **Fasteners** | `M3×45 mm` Socket Head Cap Screw | `18` | Dual-shell Femur clamp bolts (`3×` per leg) | `08_FEMUR_L` + `09_FEMUR_R` |
| **Fasteners** | `M3×22 mm` Socket Head Cap Screw | `12` | Dual-shell Tibia clamp bolts (`2×` per leg) | `11_TIBIA_L` + `12_TIBIA_R` |
| **Fasteners** | `M3×16 mm` Socket Head Cap Screw | `6` | Axial TPU claw retention screw (with M3 nut) | `13_FOOT_TPU_CLAW` |
| **Fasteners** | `DIN 934 M3` Hex Nut | `52` | `5.80 mm` press-fit pockets (includes `6×` foot-tip nuts) | Legs, foot tips & chassis corners |
| **Fasteners** | `M2.5` Screw | `97` | `72×` servo horns + `25×` insert mounts | Horns, `01_CH_LOWER`, `02_VISOR_POD`, `03/03B` |
| **Fasteners** | `M2` Screw | `12` | `2×` ESP32, `4×` UBEC, `2×` IMU, `2×` Mux, `2×` USB-C flange | `03_BRAIN_SLED` & rear USB-C flange |
| **Fasteners** | Brass Heat-Set Inserts (`M3` & `M2.5`) | `29` | `4× M3×5×4` + `25× M2.5×4×3.5` (soldering iron required) | `01_CH_LOWER`, `02_VISOR_POD`, `03_BRAIN_SLED`, `03B_BUS_SHELF` |
| **Compute** | `ESP32-S3-DevKitC-1` (`N16R8`) | `1` | Main MCU (no native DVP port; `GPIO 33–37` Octal PSRAM) | `03_BRAIN_SLED` |
| **Bus** | `Waveshare Bus Servo Adapter (A)` | `1` | **1 shared half-duplex UART bus** (two 3-pin headers are parallel) | `03B_BUS_SHELF` |
| **Power** | `3S 1500mAh LiPo ≥25C–35C` (`XT60`) | `1` | Main 12V battery pack (minimum `25C–35C` discharge rating) | `01_CH_LOWER` battery bay |
| **Power** | `Velcro` Battery Straps | `2` | Vibration-safe LiPo retention | `01_CH_LOWER` battery bay |
| **Power** | `KCD1` Rocker Switch (`19×13 mm`) | `1` | External emergency power cutoff | `01_CH_LOWER` rear wall |
| **Power** | `UBEC 5V 3A` Step-Down | `1` | Isolated 5V rail (keep total load `< 2.0 A`; LED brightness `≤ 30%`) | `03_BRAIN_SLED` |
| **Optics/LED** | `WS2812B-2020` Addressable LED | `18` | Cap brightness **`≤ 30%`** to protect `UBEC 5V 3A` | `02_VISOR_POD` front strip |
| **Optics/LED** | `940 nm` IR-Pass Acrylic (`f1_front_glass`) | `1` | Transparent to `VL53L8CX` 940 nm laser | `02_VISOR_POD` front window |
| **Cabling/Seal** | `USB-C` Panel Extension Cable | `1` | Routes rear panel port to `ESP32-S3` UART USB-C | `01_CH_LOWER` rear wall |
| **Cabling/Seal** | `TPU` Gasket Strip | `1` | Flexible port / seam gasket | `01_CH_LOWER` / rear port |
| **Sensors** | `ST VL53L8CX` 8×8 Multizone ToF | `5` (CAD) / `6` (sim) | `0x29` via `TCA9548A (0x70)` channels `0–4` | `02_VISOR_POD` (`2×` front) + `04_CH_TOP_LID` (`2×` side, `1×` ceiling) |
| **Sensors** | `GY-521 MPU-6050` 6-DOF IMU | `1` | `i2c_main` (`0x68`) | `03_BRAIN_SLED` |
| **Sensors** | `MLX90640` 32×24 Thermal Camera | `1` | `0x33` (I2C) — **front forehead mount** | `04_CH_TOP_LID` (NOT `02_VISOR_POD`) |
| **Sensors** | `OV2640` RGB Camera | `1` | `0x30` (SCCB/I2C) / DVP *(requires ESP32-CAM or DVP board)* | `02_VISOR_POD` center |
| **Sensors** | `TCA9548A` 8-Channel I2C Mux | `1` | `i2c_main` (`0x70`), ch`0–4` → `5× VL53L8CX` | `03_BRAIN_SLED` |

---

## 🖨️ Section 3 — Universal `180×180 mm` Print Plates (`cad/print_plates/`)

<div align="center">
<img src="media/manual_en_04_print_plates.png" alt="Universal 180x180 mm Print Plates" width="860" />
</div>

> [!TIP]
> **First-Print Rule:** Print **`Plate_00_Test_Kuponu.stl`** (`~15 g`, ~25 min) first and test-fit an `M3` nut, one `STS3215` servo, and horn holes before printing the remaining plates.

| Plate File | Copies | Material | Footprint (`mm`) | Included Parts |
| :--- | :---: | :---: | :---: | :--- |
| `Plate_00_Test_Kuponu.stl` | `1×` | `PETG` | `66.0 × 48.0 × 12.0` | `00_TEST_COUPON` |
| `Plate_01_Govde_AnaTekne.stl` | `1×` | `PETG` | `122.8 × 180.0 × 39.2` | `01_CH_LOWER` |
| `Plate_02_Kapak_Vizor_Kizak_A.stl` | `1×` | `PETG` | `161.5 × 180.0 × 23.4` | `04_CH_TOP_LID`, `02_VISOR_POD` |
| `Plate_02_Kapak_Vizor_Kizak_B.stl` | `1×` | `PETG` | `139.5 × 52.8 × 12.8` | `03_BRAIN_SLED`, `03B_BUS_SHELF` |
| `Plate_03_1x_Bacak_Seti.stl` | `6×` | `PETG` | `161.5 × 155.2 × 24.1` | `06_COXA_BOT`, `07_COXA_TOP`, `08_FEMUR_L`, `09_FEMUR_R`, `10_FEMUR_SPINE_SNAP`, `11_TIBIA_L`, `12_TIBIA_R` |
| `Plate_04_TPU_Ayak_ve_Kizak.stl` | `1×` | `TPU 95A` | `174.5 × 70.3 × 23.4` | `05_SKID_RAILS`, `13_FOOT_TPU_CLAW` (`#1–#6`) |

---

## 🔩 Section 4 — Step-by-Step Hybrid Assembly & Wiring

### Step 1 — Pre-ID Servos (`2048` Zero Tick), Install Brass Inserts & M3 Nuts

<div align="center">
<img src="media/manual_en_02_chassis_wiring.png" alt="Step 1 Chassis Electronics and Wiring" width="860" />
</div>

1. **Assign Servo IDs (`1–18`) & Center to `2048`:** Connect each `STS3215` servo individually to the `Waveshare Bus Servo Adapter` before assembly, assign its ID (`1–18`), and command it to **`2048` (`0°` center)**.
2. **Install `29×` Brass Heat-Set Inserts (Soldering Iron Required) + Press `M3` Hex Nuts:** Melt **`4× M3`** and **`16× M2.5`** inserts into `01_CH_LOWER` (`4` lid corners, `12` yaw mounts, `4` sled mounts), **`2× M2.5`** into `02_VISOR_POD`, **`3× M2.5`** into `03_BRAIN_SLED`, and **`4× M2.5`** into `03B_BUS_SHELF`. Press `DIN 934 M3` nuts into the `5.80 mm` hex pockets on the legs and foot tips (`52×` total nuts).
3. **Install 6 Yaw Servos:** Seat the 6 yaw servos into `01_CH_LOWER` with left-side connectors facing the `CH1-L` corridor and right-side connectors facing `CH2-R`. Note the **`L1/R1` inward Yaw mechanical stop is `-10°` (`-0.17 rad`)** so the front coxa clears `02_VISOR_POD`.
4. **Install Battery & Rear Switch:** Secure the **`3S 1500mAh ≥25C–35C LiPo`** with `2× Velcro` straps under the lower bay and route the `XT60` lead through the rear `SW/XT60` cutout to the `KCD1` switch.

### Step 2 — Complete Electrical, Power Isolation & I2C / UART Architecture

<div align="center">
<img src="media/manual_en_05_wiring_diagram.png" alt="Complete Electrical, Power and GPIO Wiring Guide" width="860" />
</div>

> [!CAUTION]
> **Power Rail Smoke-Test & Load Budget Rule:** Never power `STS3215` servos from the `ESP32-S3` `5V` pin. Verify `UBEC` output is **`5.0 V ± 0.1 V`** and `Waveshare Bus Adapter` receives **`11.1–12.6 V`** before plugging in the MCU. Share common `GND` only. **Cap `18× WS2812B-2020` LED brightness at `≤ 30%`** so total 5V load on the `UBEC 5V 3A` stays safely under **`2.0 A`**.

> [!IMPORTANT]
> **Waveshare Single Shared Half-Duplex UART Bus:** The two 3-pin servo headers on `Waveshare Bus Servo Adapter (A)` are **wired in parallel on ONE shared half-duplex UART bus** (`GPIO 17 TX / 18 RX`, `1 Mbps`). They are **NOT** independent `UART1`/`UART2` channels—do not assign duplicate servo IDs across left and right legs!

| Wire Color | Bus / Rail | Origin | Embedded Channel & GPIO | Destination |
| :--- | :--- | :--- | :--- | :--- |
| 🔵 **Blue** | `CH1-L` (Shared UART — left branch) | `Bus Adapter` 3-pin (parallel) | `01_CH_LOWER` Left Corridor (`GPIO 17 TX / 18 RX`) | Left leg servos (`L1, L2, L3`, IDs `1–3, 7–9, 13–15`) |
| 🟡 **Gold** | `CH2-R` (Shared UART — right branch) | `Bus Adapter` 3-pin (parallel) | `01_CH_LOWER` Right Corridor (`GPIO 17 TX / 18 RX`) | Right leg servos (`R1, R2, R3`, IDs `4–6, 10–12, 16–18`) |
| 🔴 **Red / Black** | `12V + 5V Power` | `LiPo XT60` → `KCD1` | Rear power tunnel → Lower side rail | `12V → Bus Adapter` + `UBEC → 5V MCU (< 2.0 A)` |
| 🟢 **Green** | `I2C + Camera` | `02_VISOR_POD` + `04_CH_TOP_LID` | Center tunnel (`GPIO 8 SDA / 9 SCL`) | `TCA9548A (0x70)` → `5× VL53L8CX`, `MLX90640`, `MPU6050`, `OV2640` |

**Exact I2C Address Map (`GPIO 8 SDA / GPIO 9 SCL`):**

| Device | I2C Address | Bus / Channel | Physical Location |
| :--- | :---: | :--- | :--- |
| `TCA9548A` 8-Channel Mux | **`0x70`** | Direct `i2c_main` | `03_BRAIN_SLED` |
| `5× VL53L8CX` 8×8 ToF | **`0x29`** | `TCA9548A` **channels `0–4`** | `02_VISOR_POD` (`2×` front) + `04_CH_TOP_LID` (`2×` side, `1×` ceiling) |
| `MLX90640` Thermal Camera | **`0x33`** | Direct / mux | **`04_CH_TOP_LID` front forehead** *(NOT `02_VISOR_POD`)* |
| `MPU-6050` 6-DOF IMU | **`0x68`** | Direct `i2c_main` | `03_BRAIN_SLED` |
| `OV2640` RGB Camera (SCCB) | **`0x30`** | SCCB / DVP | `02_VISOR_POD` center *(standard `ESP32-S3-DevKitC-1 N16R8` has no DVP socket)* |

1. **Populate `03_BRAIN_SLED` (`M2` / `M2.5`):** Mount `ESP32-S3` (route its UART USB-C port to the rear panel with the `USB-C` extension cable; avoid Octal PSRAM pins `GPIO 33–37`), `UBEC 5V`, `MPU-6050 (0x68)`, and `TCA9548A (0x70)`, then slide the sled into the chassis rails.
2. **Mount `03B_BUS_SHELF`:** Secure the `Waveshare Bus Servo Adapter (A)` above the brain sled with `4× M2.5` (`TX-TX`, `RX-RX`, `GND`, `1 Mbps` single shared half-duplex bus).
3. **Slide In `02_VISOR_POD`:** Seat `2× VL53L8CX`, `OV2640`, `18× WS2812B-2020`, and the `940 nm` IR-pass acrylic (`f1_front_glass`) inside `02_VISOR_POD` and slide the cartridge down into the front dovetail slot. Mount **`MLX90640 (0x33)` on the front forehead of `04_CH_TOP_LID`**.
4. **Per-Leg 3-Servo Daisy-Chain:** Route each leg cable from the chassis corridor into the Yaw servo, leave slack inside the **`Ø14 mm` Coxa flex-cable loop** (for `L1/R1 -10°..+30°` / `L2/L3 ±30°` Yaw & Hip travel), pass through the Hip servo into the dorsal Femur channel under `10_FEMUR_SPINE_SNAP`, and terminate at the Knee servo.

### Step 3 — Clamshell 3-DOF Leg Assembly (`Coxa`, `Femur`, `Tibia + Claw`)

<div align="center">
<img src="media/manual_en_03_leg_assembly.png" alt="Step 3 Clamshell 3-DOF Leg Assembly" width="860" />
</div>

1. **Coxa (`06_COXA_BOT` + `07_COXA_TOP`):** Seat `Passive_Horn_01` into the lower bearing pocket, coil the servo lead through the `Ø14 mm` flex-cable pocket, align the `0°` index notch, and fasten with **`2× M3×40`** + `M3` nuts.
2. **Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Press `M3` nuts into the `5.80 mm` pockets on `09_FEMUR_R`, clamp the clamshell around the knee servo with **`3× M3×45`**, route the wire along the dorsal channel, and snap `10_FEMUR_SPINE_SNAP` down.
3. **Tibia & TPU Claw (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** Fasten the tibia halves over `Passive_Horn_01` with **`2× M3×22`** + `M3` nuts, slide `13_FOOT_TPU_CLAW` onto the `12 mm` hex tip, and lock axially with **`1× M3×16`** + `M3` nut.

### Step 4 — Servo ID Assignment, Zero-Tick Calibration (`2048`) & Top Lid Closure (`4× M3×10`)

<div align="center">
<img src="media/manual_en_06_servo_id_map.png" alt="18-Servo ID Shared Half-Duplex UART Bus and Zero-Tick Map" width="860" />
</div>

- Seat `04_CH_TOP_LID` (non-carbon `PETG`, with `MLX90640` in the front forehead) onto the alignment tabs and fasten with `4× M3×10`. Flashing firmware uses the rear `USB-C` extension port without removing the lid.
- **Mechanical Yaw Stop Note:** Enforce the **`L1/R1` inward Yaw limit at `-10°` (`-0.17 rad`)** in firmware/control software (mirrored sign for `R1`) so front coxae never hit `02_VISOR_POD`. The table below reflects the physical branch routing (`uart1_left` / `uart2_right` labels share **one single parallel half-duplex UART bus** on the Waveshare adapter).

| Joint | Servo ID | Bus | Actuator | Zero Tick | Sign | Joint Limit (rad) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `L1_yaw` | `1` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `L1_hip` | `2` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `L1_knee` | `3` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |
| `R1_yaw` | `4` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `R1_hip` | `5` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `R1_knee` | `6` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |
| `L2_yaw` | `7` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `L2_hip` | `8` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `L2_knee` | `9` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |
| `R2_yaw` | `10` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `R2_hip` | `11` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `R2_knee` | `12` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |
| `L3_yaw` | `13` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `L3_hip` | `14` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `L3_knee` | `15` | `uart1_left` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |
| `R3_yaw` | `16` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-0.78 .. 0.78` |
| `R3_hip` | `17` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-1.75 .. 1.75` |
| `R3_knee` | `18` | `uart2_right` | `STS3215_12V` | `2048` | `+1` | `-2.25 .. 2.45` |

---

## ✅ Section 5 — Digital BRep & 1:1 MuJoCo Physics Verification Summary

- **BRep Internal Clearances:** Minimum pairwise PCB gap **`2.0 mm`**, `Bus Adapter ↔ Top Lid` **`3.8 mm`**.
- **Test 1 — Static Balance & CoM:** Mass `1.876 kg`, static tilt **`0.0°`**, static torque **`1.033 N·m`** (`PASS`).
- **Test 2 — Actuator Torque & `12V → 10.2V` Sag Walk:** Forward distance `0.371 m`, turn `54.4°`, step climb **`+0.019 m`**, peak torque **`2.94 N·m`** (`PASS`).
- **Test 3 — Drop & Impact Damping:** `60 mm` drop max tilt `0.0°`, impact recovery **`0.04°`** (`PASS`).
- **Test 4 — Dynamic Self-Collision (`200` Poses):** Colliding link pairs **`0`** (`PASS`).
