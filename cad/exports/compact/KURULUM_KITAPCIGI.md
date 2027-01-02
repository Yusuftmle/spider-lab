# 🛠️ SPIDER-LAB MINI-HEXAPOD (COMPACT) RESİMLİ LEGO KURULUM KİTAPÇIĞI

> **Gövde / Bacak Ölçüsü:** `180 × 128 mm` ana şasi · `Coxa 54 / Femur 70 / Tibia 92 mm` · Toplam montajlı kütlesi **`~1904.9 g`**
> **Yazıcı & Filament:** Yapısal parçalar **`Düz PETG`** · RF Üst Kapak **`Düz PETG`** · Esnek parçalar **`TPU 95A`** (`05_SKID_RAILS` ve `13_FOOT_TPU_CLAW`, nozul `0.4 mm`, katman `0.20 mm`, **`4–5 duvar`**, **`%35–40 Gyroid`**). **Yapısal PLA kullanılmaz!**

---

## 📦 BÖLÜM 1: Bütün Robot vs. Ayrı Baskı Parçaları (Z=0 Desteksiz)

![Bütün Hal ve Ayrı Baskı Parçaları](manual_images/compact_manual_00_full_vs_parts.png)

| Parça Kodu | Adet | Malzeme | Boyut (mm) | Tek Parça (g) | Görevi / İşaret |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `00_TEST_COUPON` | `0×` | Düz PETG | `66.0×48.0×12.0` | `31.8 g` | 25 dk kalibrasyon test kuponu (ilk bunu bas!) |
| `01_CH_LOWER` | `1×` | Düz PETG | `180.0×129.6×38.9` | `218.3 g` | Ana alt tekne (`Yaw/Hip` yuvaları, kablo kanalları, USB-C, anahtar) |
| `02_VISOR_POD` | `1×` | Düz PETG | `33.6×64.8×17.0` | `28.9 g` | Tak-çıkar ön sensör kartuşu (`2× ToF` + `OV2640` + `18× WS2812B` + `940 nm IR-pass cam`) |
| `03_BRAIN_SLED` | `1×` | Düz PETG | `96.5×52.5×7.4` | `15.8 g` | Altı tam kapalı yalıtımlı kızak (`ESP32-S3/Pi5`, `UBEC`, `Mux`, `IMU`) |
| `03B_BUS_SHELF` | `1×` | Düz PETG | `34.5×46.0×11.8` | `5.4 g` | Üst `Waveshare Bus Servo Adapter (A)` rafı |
| `04_CH_TOP_LID` | `1×` | Düz PETG | `180.0×120.9×23.4` | `94.7 g` | `Düz PETG` `4× M3` RF-dostu üst kapak (ön alında `MLX90640`, yan/tavan `ToF`) |
| `05_SKID_RAILS` | `1×` | TPU 95A | `86.0×56.2×3.7` | `5.1 g` | Alt kırlangıç kızak rayları |
| `06_COXA_BOT` | `6×` | Düz PETG | `62.5×36.4×21.55` | `12.0 g` | Alt Coxa kapağı (`Ø20.5 Passive_Horn` yatağı + `M3` somun) |
| `07_COXA_TOP` | `6×` | Düz PETG | `62.5×36.4×21.55` | `12.9 g` | Üst Coxa kapağı (`Ø14 mm` kablo esneme cebi + `0°` çentik) |
| `08_FEMUR_L` | `6×` | Düz PETG | `78.0×36.4×21.55` | `13.7 g` | Sol Femur/Üst Bacak kapağı (dorsal `6.5×5.0` kablo oluklu) |
| `09_FEMUR_R` | `6×` | Düz PETG | `78.0×36.4×24.05` | `13.5 g` | Sağ Femur/Üst Bacak kapağı (`5.80 mm` somun cepleri + trapez kilit) |
| `10_FEMUR_SPINE_SNAP` | `6×` | Düz PETG | `41.5×37.1×7.2` | `5.9 g` | Vidasız çıtçıt kablo kapağı |
| `11_TIBIA_L` | `6×` | Düz PETG | `102.5×30.4×21.55` | `14.1 g` | Sol Tibia/Alt Bacak kabuk şaftı (`12 mm` altıgen uç) |
| `12_TIBIA_R` | `6×` | Düz PETG | `102.5×30.4×21.55` | `12.7 g` | Sağ Tibia/Alt Bacak kabuk şaftı (`Passive_Horn` yatağı + `M3` somun) |
| `13_FOOT_TPU_CLAW` | `6×` | TPU 95A | `14.8×14.8×23.0` | `2.2 g` | Konik `3`-tırnak TPU pençe pabuç (**top ayak yok!**) |
| `14_LIPO_SNAP_DOOR` | `1×` | Düz PETG | `89.6×39.6×3.9` | `13.1 g` | 14_LIPO_SNAP_DOOR |

## 🧾 BÖLÜM 1B: Eksiksiz Malzeme Listesi (`BOM.csv` Özeti)

| Kategori | Bileşen | Adet / Miktar | Teknik Özellik | Montaj Yeri |
| :--- | :--- | :---: | :--- | :--- |
| Filament | Düz PETG (Karbonsuz) (Gövde, Kapak, Bacaklar) | **601.8 g** | 0.4mm nozul, 4-5 duvar, %35 Gyroid, PLA YASAK | Plate_00..03 |
| Filament | TPU 95A (Ayak & Alt Kızaklar) | **12.4 g** | 0.4mm nozul, esnek taban | Plate_04 |
| Aktüatör | Feetech/Waveshare STS3215 12V 30kg.cm | **18** | 0-4095 tick, sıfır=2048 | Her bacak eklemleri |
| Mekanik | Passive_Horn_01 Karşı Yatak Diski | **12** | Ø20.0 × 3.1 mm | Yaw & Knee karşı duvar |
| Bağlantı | M3×25 mm İmbus Cıvata | **4** | Üst kapak kilidi (4× M3 pirinç insert) | 04_CH_TOP_LID |
| Bağlantı | M3×40 mm İmbus Cıvata | **12** | Coxa çift kapak kilidi | 06_COXA_BOT + 07_COXA_TOP |
| Bağlantı | M3×45 mm İmbus Cıvata | **18** | Femur/Üst bacak çift kapak kilidi | 08_FEMUR_L + 09_FEMUR_R |
| Bağlantı | M3×22 mm İmbus Cıvata | **12** | Tibia/Alt bacak çift kapak kilidi | 11_TIBIA_L + 12_TIBIA_R |
| Bağlantı | M3×16 mm İmbus Cıvata | **6** | Ayak ucu eksenel kilit (somunlu) | 13_FOOT_TPU_CLAW |
| Bağlantı | DIN 934 M3 Altıgen Somun | **48** | 5.80 mm basma cebi (42 bacak + 6 ayak ucu) | Bacak ve ayak ucu cepleri |
| Bağlantı | M2.5 Vida (Horn + Insert) | **97** | 72× aktif horn + 3× M2.5×12 raf + 22× gövde/kızak/vizör/Waveshare | Horn, 01_CH_LOWER, 02_VISOR_POD, 03/03B |
| Bağlantı | M2 Vida | **12** | ESP32 (2), UBEC (4), IMU (2), Mux (2), USB-C (2) | 03_BRAIN_SLED & arka USB-C flanş |
| Bağlantı | Pirinç Heat-Set Insert (M3 & M2.5) | **29** | 4× M3×5×4 + 25× M2.5×4×3.5 (havya gerekir) | 01_CH_LOWER, 02_VISOR_POD, 03_BRAIN_SLED, 03B_BUS_SHELF |
| Elektronik | ESP32-S3-DevKitC-1 N16R8 (YD-ESP32-S3) | **1** | Ana beyin (standart DevKitC-1 N16R8'de DVP yok) | 03_BRAIN_SLED |
| Elektronik | Waveshare Bus Servo Adapter (A) | **1** | 1 paylaşılan half-duplex UART (2× 3-pin paralel) | 03B_BUS_SHELF |
| Güç | 3S 1500mAh LiPo XT60 (≥25C–35C) | **1** | 3S 1500mAh ≥25C–35C ana batarya paketi | 01_CH_LOWER pil cebi |
| Güç | Velcro Pil Kayışı | **2** | 3S LiPo titreşimsiz sabitleme | 01_CH_LOWER pil cebi |
| Güç | KCD1 Harici Güç Anahtarı (19×13 mm) | **1** | Acil dıştan kapatma | 01_CH_LOWER arka duvar |
| Güç | XT60 Konnektör + Kablo Çifti | **1** | 12V ana güç hattı | Arka XT60 tüneli |
| Optik/LED | WS2812B-2020 Adreslenebilir LED | **18** | 5V, parlaklık ≤ %30 (UBEC toplam < 2.0 A) | 02_VISOR_POD ön şerit |
| Optik/LED | 940 nm IR-Pass Akrilik Cam (f1_front_glass) | **1** | VL53L8CX lazer geçişine uygun koyu cam | 02_VISOR_POD ön pencere |
| Kablo/Conta | USB-C Panel Uzatma Kablosu | **1** | Arka erişim → ESP32-S3 UART portu | 01_CH_LOWER arka duvar |
| Kablo/Conta | TPU Conta / Sızdırmazlık Şeridi | **1** | USB-C / şasi kenar contası | 01_CH_LOWER / arka port |
| Sensör/Güç | ST VL53L8CX 8x8 ToF | **5** | i2c_mux (0x29 @ TCA9548A 0x70 ch0–4) | 02_VISOR_POD (2× ön) + 04_CH_TOP_LID (2× yan, 1× tavan) |
| Sensör/Güç | GY-521 MPU-6050 6-DOF IMU | **1** | i2c_main (0x68) | 03_BRAIN_SLED |
| Sensör/Güç | TCA9548A 8-Kanal I2C Çoklayıcı | **1** | i2c_main (0x70, 8-kanal mux) | 03_BRAIN_SLED |
| Sensör/Güç | UBEC 5V 3A Step-Down Regülatör | **1** | 5V ray (yük ≤ 2.0 A, LED ≤ %30) | 03_BRAIN_SLED |
| Sensör/Güç | MLX90640 32x24 Termal Kamera | **1** | i2c_mux/main (0x33) | 04_CH_TOP_LID ön alnı (vizör içinde değil) |
| Sensör/Güç | OV2640 / ESP32-CAM DVP/SPI Kamera | **1** | i2c SCCB (0x30) / DVP | 02_VISOR_POD merkez |

## 🖨️ BÖLÜM 2: Evrensel Yazıcı Baskı Tablaları (`print_plates/`)

![180x180 Baskı Tablaları](manual_images/compact_manual_01_print_plates_map.png)

> **İlk Kural:** Önce yalnızca **`Plate_00_Test_Kuponu.stl`** basıp (`~15 g`, ~25 dk) elindeki `M3` somunu, bir adet servoyu ve horn deliklerini test et! Tam oturuyorsa diğer tablaları bas.

| Tabla Dosyası | Kaç Kez Basılacak? | Malzeme | Alan (mm) | İçindekiler |
| :--- | :---: | :--- | :---: | :--- |
| `Plate_00_Test_Kuponu.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `66.0 × 48.0 × 12.0` | 00_TEST_COUPON |
| `Plate_01_Govde_AnaTekne.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `129.6 × 180.0 × 38.9` | 01_CH_LOWER |
| `Plate_02_Kapak_Vizor_Kizak_A.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `160.0 × 180.0 × 23.4` | 04_CH_TOP_LID, 02_VISOR_POD |
| `Plate_02_Kapak_Vizor_Kizak_B.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `136.5 × 97.6 × 11.8` | 03_BRAIN_SLED, 03B_BUS_SHELF, 14_LIPO_SNAP_DOOR |
| `Plate_03_1x_Bacak_Seti.stl` | **`6×`** | Duz PETG (Karbonsuz!) | `161.5 × 156.8 × 24.1` | 06_COXA_BOT, 07_COXA_TOP, 08_FEMUR_L, 09_FEMUR_R, 10_FEMUR_SPINE_SNAP, 11_TIBIA_L, 12_TIBIA_R |
| `Plate_04_TPU_Ayak_ve_Kizak.stl` | **`1×`** | TPU 95A | `167.2 × 76.5 × 23.0` | 05_SKID_RAILS, 13_FOOT_TPU_CLAW#1, 13_FOOT_TPU_CLAW#2, 13_FOOT_TPU_CLAW#3, 13_FOOT_TPU_CLAW#4, 13_FOOT_TPU_CLAW#5, 13_FOOT_TPU_CLAW#6 |

---

## 🔩 ADIM 1: `M3` Somunları Bastır & Gövde Servolarını ID'leyip Tak

![Alt Gövde Elektronik ve Kablo Kanalları](manual_images/compact_manual_02_chassis_electronics_wiring.png)

1. **Servolara ID Yaz:** Montajdan önce tüm servoları `Bus Servo Adapter` ile bilgisayara tek tek bağlayıp ID ata ve hepsini **`2048` (`0°` orta nokta)** konumuna getir!
2. **`29×` Pirinç Heat-Set Insert & `M3` Somun:** `01_CH_LOWER` (`4× M3` kapak + `12× M2.5` yaw + `4× M2.5` kızak), `02_VISOR_POD` (`2× M2.5`), `03_BRAIN_SLED` (`3× M2.5`) ve `03B_BUS_SHELF` (`4× M2.5`) yuvalarına havya ile pirinç insert yerleştir. Bacak ve ayak ucundaki `5.80 mm` ceplere `DIN 934 M3` somunları bastır (`48×` toplam somun: 42 bacak + 6 ayak ucu).
3. **Gövde Servolarını Tak:** Sol servolar `CH1-L`, sağ servolar `CH2-R` orta koridora bakacak şekilde yerleştir (`L1/R1` içe Yaw mekanik limiti **`-10°`** — `02_VISOR_POD`'a çarpmaması için).
4. **Alt Tarafa LiPo + KCD1 Anahtar:** `3S 1500mAh ≥25C–35C LiPo` için `2× Velcro` kayışı geçirip bağla; `XT60` ucunu arka şalter/sigorta boşluğundan (`SW/XT60`) çek.

---

## 🔌 ADIM 2: Kablo Kanalları (`CH1-L`, `CH2-R`, `Güç`, `I²C`) & Kızak Montajı

![Ön Vizor ve Elektronik Kızak](manual_images/compact_manual_03_visor_and_brain_sled.png)

> ⚠️ **UART / UBEC / I²C Mimari Notları:**
> - **`Waveshare Bus Servo Adapter (A)`:** İki adet 3-pin çıkışı **paralel bağlı tek paylaşılan half-duplex UART hattıdır** (bağımsız `UART1`/`UART2` değildir!). Sol/sağ bacak kabloları fiziksel ayrım için iki kanala dağılır.
> - **`UBEC 5V 3A` Yük Bütçesi:** `18× WS2812B-2020` LED parlaklığını **`≤ %30`** ile sınırla; böylece toplam 5V yükü güvenle **`< 2.0 A`** altında kalır.
> - **`I²C` Adres Haritası:** `TCA9548A (0x70)` kanal `0–4` → **`5× VL53L8CX (0x29)`**, **`MLX90640 (0x33)`** (`04_CH_TOP_LID` ön alnı), **`MPU6050 (0x68)`**, **`OV2640 (0x30)`** *(not: standart `ESP32-S3-DevKitC-1 N16R8` kartında DVP kamera soketi yoktur; `GPIO 33–37` Octal PSRAM'a ayrılıdır)*.

| Kablo Rengi | Hat Adı | Başlangıç | Geçtiği Gömülü Kanal | Bitiş Noktası |
| :--- | :--- | :--- | :--- | :--- |
| 🔵 **Mavi** | `CH1-L` (Paylaşılan UART — sol kol) | `Bus Adapter` 3-pin (paralel) | `01_CH_LOWER` **Sol kanal (`CH1-L`)** | Sol bacak servoları (`L1–L3`) |
| 🟡 **Sarı** | `CH2-R` (Paylaşılan UART — sağ kol) | `Bus Adapter` 3-pin (paralel) | `01_CH_LOWER` **Sağ kanal (`CH2-R`)** | Sağ bacak servoları (`R1–R3`) |
| 🔴 **Kırmızı/Siyah** | `12V + 5V Güç` | `LiPo XT60` → KCD1 Şalter | Arka güç tüneli → Alt kat yan | Direkt `12V → Bus Adapter` + `UBEC → 5V Kontrolcü (<2.0A)` |
| 🟢 **Yeşil** | `I²C + Kam` | `02_VISOR_POD` + `04_CH_TOP_LID` | Merkez tünel (`GPIO 8 SDA / 9 SCL`) | `TCA9548A (0x70)` ch0–4 → `5× VL53L8CX (0x29)`, `MLX90640 (0x33)`, `MPU6050 (0x68)`, `OV2640 (0x30)` |

1. **`03_BRAIN_SLED` Kartları (`M2` / `M2.5`):** Kontrolcü (`USB-C` arka uzatma kablosuyla arka pencereye bağlanır), `UBEC 5V`, `MPU-6050 (0x68)` ve `TCA9548A (0x70)` yalıtımlı kızağa takılır ve raylara oturtulur.
2. **`03B_BUS_SHELF` Rafı:** `Waveshare Bus Servo Adapter (A)` (`28×37 mm` delikler) üzerine `4× M2.5` ile bağlanır (`TX-TX, RX-RX, GND`, tek paylaşılan half-duplex UART!).
3. **`02_VISOR_POD` Ön Kartuş:** `2× VL53L8CX`, `OV2640`, `18× WS2812B-2020` ve `940 nm IR-pass` camı takıp ön kırlangıç raydan kilitle (**`MLX90640` `04_CH_TOP_LID` ön alnına takılır**).

---

## 🦾 ADIM 3: LEGO İki-Yarım Kapaklı Bacak Montajı

![Bacak Patlatılmış LEGO Montaj](manual_images/compact_manual_04_leg_clamshell_exploded.png)

1. **Kök / Coxa (`06_COXA_BOT` + `07_COXA_TOP`):** `Passive_Horn_01`'i alt yuvaya oturt, kabloyu esneme cebinden geçir ve `2× M3×40 mm` + `M3` somun ile sık (**`0°` çentiklere dikkat!** `L1/R1` içe Yaw limiti `-10°`).
2. **Üst Bacak / Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Sağ kapaktaki `5.80 mm` somun ceplerine `M3` somunları bastır, `3× M3×45 mm` cıvatayla kilitle ve kablo çıtçıt kapağını tak.
3. **Alt Bacak & Pençe (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** `Passive_Horn_01` üstünde `2× M3×22 mm` + `M3` somun ile kapat; TPU pençe botunu altıgen uca geçirip ucundan tek `M3×16 mm` cıvata + `M3` somun ile sabitle.

---

## 🧭 ADIM 4: Son Kontrol, Servo ID Haritası & Kapağı Kapat (`4× M3×25`)

![Üstten Kablo ve Servo ID Haritası](manual_images/compact_manual_05_wiring_and_servo_id_map.png)

* **`04_CH_TOP_LID`:** `Düz PETG` kapağı trapez hizalama dişleri üzerinden oturtup **`4× M3×25 mm`** vidayla kapat (`01_CH_LOWER` köşelerindeki `4× M3` pirinç heat-set insert'lere girer). Kod atarken kapağı açmana gerek kalmaz — arka **`USB-C`** penceresini kullan!

---

## ✅ BÖLÜM 3: Doğrulanmış `1:1` CAD BRep & MuJoCo Fizik Test Karnesi

* **BRep İç Açıklıklar:** En yakın iki kart arası **`2.6 mm`**, `Bus Adapter ↔ Tavan` **`1.6 mm`**.
* **Test 1 — Statik Denge & CoM:** Kütle `1.876 kg`, ayakta eğim **`0.0°`**, statik tork **`1.033 Nm`** (`GEÇTİ`).
* **Test 2 — Aktüatör Tork & `12V → 10.2V` Yürüyüş:** Düz yol `0.371 m`, dönüş `54.4°`, basamak yükselmesi **`+0.019 m`**, tepe tork **`2.94 Nm`** (`GEÇTİ`).
* **Test 3 — Düşüş & Darbe Sönümleme:** `60 mm` düşüş max eğim `0.0°`, darbe toparlanması **`0.04°`** (`GEÇTİ`).
* **Test 4 — Dinamik Self-Collision (`200` Eklem Pozu):** Çakışan link çifti sayısı **`0`** (`GEÇTİ`).
