# Hardware & CAD Refinements (Post-Webinar / Pre-Print Checklist)

## 1. External Ports & Waterproof TPU Covers
- **ESP32-S3 (2× USB-C):** Expand rear chassis port window (`cad/parts.py`) to fit both USB-C connectors + plug housings, and add a removable **TPU waterproof USB-C plug/cover**.
- **Waveshare Bus Servo Adapter (A):** Add optional external access/cover if needed for its USB-C / 12V barrel jack inside the upper canopy.
- **KCD1 Power Switch:** Add a **TPU waterproof boot/cover** over the rear switch cutout.

## 2. Remaining 3D Wiring Harnesses (`cad/components.py`)
- **2× Side ToF (`VL53L8CX`)** → `TCA9548A` I2C cables
- **1× Rear ToF (`VL53L8CX`)** → `TCA9548A` I2C cable
- **MLX90640 Thermal Camera** → `TCA9548A` I2C cable
- **OV2640 RGB Camera** → `ESP32-S3` data cable

## 3. Rain / Mud Sealing & Mechanical Clearances (`cad/parts.py`)
- **Top-Lid Side Skirt (`dome_w`):** Narrow slightly (`~86 mm` / `Y = ±43 mm`) so `04_CH_TOP` stays `1.5–2 mm` clear of rotating mid-leg gold rings and horn screws.
- **IP54/IP65 Field Sealing:** Add `2 mm` TPU/silicone gasket groove between `01_CH_LOWER` and `04_CH_TOP`, close side cooling vents, and add clear acrylic/glass recesses behind front/side/rear/top ToF & camera windows.

## 4. Practical Assembly & Field Ergonomics
- **LiPo Balance Plug (`JST-XH`):** Add a side retention clip so the 4-pin balance lead never gets pinched by the lid or legs.
- **ESP32-S3 `BOOT / RESET` & Status LED:** Add a small pin-access hole / light-pipe in `04_CH_TOP` to reset or check status without unbolting the lid.
- **IMU Vibration Isolation:** Add `1–2 mm` foam/rubber pad allowance under `BNO085/MPU6050` with clear X/Y/Z axis arrow marking.
- **Quick LiPo Swap:** Consider rear/side slide-out or thumb-screw access so the 3S LiPo can be swapped without removing `03_BRAIN_SLED`.
- **Servo Cable Strain Relief:** Add zip-tie / notch strain-relief points at coxa/femur exits for full `±45°` leg travel.

## 5. Future Multi-Robot Swarm (Software)
- **ESP-NOW / Wi-Fi Mesh:** Share `(pose, SLAM obstacle cells, thermal detections)` across multiple ESP32-S3 units; keep 50 Hz BAM v2 Lower Brain unchanged.
