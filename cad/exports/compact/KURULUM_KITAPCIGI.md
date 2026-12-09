# 🛠️ SPIDER-LAB MINI-HEXAPOD (COMPACT) RESİMLİ LEGO KURULUM KİTAPÇIĞI

> **Gövde / Bacak Ölçüsü:** `180 × 128 mm` ana şasi · `Coxa 54 / Femur 70 / Tibia 92 mm` · Toplam montajlı kütlesi **`~1917.2 g`**
> **Yazıcı & Filament:** Yapısal parçalar **`Düz PETG`** · RF Üst Kapak **`Düz PETG`** · Esnek parçalar **`TPU 95A`** (`05_SKID_RAILS` ve `13_FOOT_TPU_CLAW`, nozul `0.4 mm`, katman `0.20 mm`, **`4–5 duvar`**, **`%35–40 Gyroid`**). **Yapısal PLA kullanılmaz!**

---

## 📦 BÖLÜM 1: Bütün Robot vs. Ayrı Baskı Parçaları (Z=0 Desteksiz)

![Bütün Hal ve Ayrı Baskı Parçaları](manual_images/compact_manual_00_full_vs_parts.png)

| Parça Kodu | Adet | Malzeme | Boyut (mm) | Tek Parça (g) | Görevi / İşaret |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `00_TEST_COUPON` | `0×` | Düz PETG | `66.0×48.0×12.0` | `31.8 g` | 25 dk kalibrasyon test kuponu (ilk bunu bas!) |
| `01_CH_LOWER` | `1×` | Düz PETG | `180.0×122.83×39.2` | `217.5 g` | Ana alt tekne (`Yaw/Hip` yuvaları, kablo kanalları, USB-C, anahtar) |
| `02_VISOR_POD` | `1×` | Düz PETG | `33.6×68.0×19.67` | `28.6 g` | Tak-çıkar ön sensör kartuşu (`ToF` + `MLX90640` + `OV2640`) |
| `03_BRAIN_SLED` | `1×` | Düz PETG | `96.0×52.8×5.0` | `14.0 g` | Altı tam kapalı yalıtımlı kızak (`ESP32-S3/Pi5`, `UBEC`, `Mux`, `IMU`) |
| `03B_BUS_SHELF` | `1×` | Düz PETG | `38.0×46.0×12.3` | `5.8 g` | Üst `Waveshare Bus Servo Adapter (A)` rafı |
| `04_CH_TOP_LID` | `1×` | Düz PETG | `180.0×122.83×23.4` | `93.9 g` | `Düz PETG` `4× M3` hızlı açılır RF-dostu üst kapak |
| `05_SKID_RAILS` | `1×` | TPU 95A | `86.0×49.6×3.7` | `5.1 g` | Alt kırlangıç kızak rayları |
| `06_COXA_BOT` | `6×` | Düz PETG | `62.5×33.94×21.55` | `13.5 g` | Alt Coxa kapağı (`Ø20.5 Passive_Horn` yatağı + `M3` somun) |
| `07_COXA_TOP` | `6×` | Düz PETG | `62.5×33.94×21.55` | `14.4 g` | Üst Coxa kapağı (`Ø14 mm` kablo esneme cebi + `0°` çentik) |
| `08_FEMUR_L` | `6×` | Düz PETG | `78.0×36.4×21.55` | `13.9 g` | Sol Femur/Üst Bacak kapağı (dorsal `6.5×5.0` kablo oluklu) |
| `09_FEMUR_R` | `6×` | Düz PETG | `78.0×36.4×24.05` | `13.7 g` | Sağ Femur/Üst Bacak kapağı (`5.80 mm` somun cepleri + trapez kilit) |
| `10_FEMUR_SPINE_SNAP` | `6×` | Düz PETG | `41.5×38.0×5.95` | `6.5 g` | Vidasız çıtçıt kablo kapağı |
| `11_TIBIA_L` | `6×` | Düz PETG | `102.5×30.39×21.55` | `15.2 g` | Sol Tibia/Alt Bacak kabuk şaftı (`12 mm` altıgen uç) |
| `12_TIBIA_R` | `6×` | Düz PETG | `102.5×30.39×21.55` | `13.8 g` | Sağ Tibia/Alt Bacak kabuk şaftı (`Passive_Horn` yatağı + `M3` somun) |
| `13_FOOT_TPU_CLAW` | `6×` | TPU 95A | `16.63×15.2×23.4` | `1.8 g` | Konik `3`-tırnak TPU pençe pabuç (**top ayak yok!**) |

## 🧾 BÖLÜM 1B: Eksiksiz Malzeme Listesi (`BOM.csv` Özeti)

| Kategori | Bileşen | Adet / Miktar | Teknik Özellik | Montaj Yeri |
| :--- | :--- | :---: | :--- | :--- |
| Filament | Düz PETG (Karbonsuz) (Gövde, Kapak, Bacaklar) | **615.9 g** | 0.4mm nozul, 4-5 duvar, %35 Gyroid, PLA YASAK | Plate_00..03 |
| Filament | TPU 95A (Ayak & Alt Kızaklar) | **10.8 g** | 0.4mm nozul, esnek taban | Plate_04 |
| Aktüatör | Feetech/Waveshare STS3215 12V 30kg.cm | **18** | 0-4095 tick, sıfır=2048 | Her bacak eklemleri |
| Mekanik | Passive_Horn_01 Karşı Yatak Diski | **12** | Ø20.0 × 3.1 mm | Yaw & Knee karşı duvar |
| Bağlantı | M3×10 mm İmbus Cıvata | **28** | Üst kapak + bacak birleşimi | 04_CH_TOP_LID / Bacaklar |
| Bağlantı | M3×40 mm İmbus Cıvata | **18** | Femur/Üst bacak çift kapak kilidi | 08_FEMUR_L + 09_FEMUR_R |
| Bağlantı | M3×12 mm İmbus Cıvata | **6** | Ayak ucu eksenel kilit | 13_FOOT_TPU_CLAW |
| Bağlantı | DIN 934 M3 Altıgen Somun | **46** | 5.80 mm havyasız basma cebi | Tüm somun cepleri |
| Bağlantı | M2.5×8 mm Vida | **84** | Servo horn + kart kuleleri | Horn & 03_BRAIN_SLED |
| Elektronik | ESP32-S3-DevKitC-1 N16R8 (YD-ESP32-S3) | **1** | Ana beyin kontrolcü | 03_BRAIN_SLED |
| Elektronik | Waveshare Bus Servo Adapter (A) | **1** | Çift UART seri servo sürücü | 03B_BUS_SHELF |
| Güç | 3S 1500mAh LiPo XT60 | **1** | Ana batarya paketi | 01_CH_LOWER pil cebi |
| Güç | KCD1 Harici Güç Anahtarı (19×13 mm) | **1** | Acil dıştan kapatma | 01_CH_LOWER arka duvar |
| Güç | XT60 Konnektör + Kablo Çifti | **1** | 12V ana güç hattı | Arka XT60 tüneli |
| Sensör/Güç | ST VL53L8CX 8x8 ToF | **2** | I2C / SPI | 02_VISOR_POD / Kızak |
| Sensör/Güç | GY-521 MPU-6050 6-DOF IMU | **1** | I2C / SPI | 02_VISOR_POD / Kızak |
| Sensör/Güç | TCA9548A 8-Kanal I2C Çoklayıcı | **1** | I2C / SPI | 02_VISOR_POD / Kızak |
| Sensör/Güç | UBEC 5V 3A Step-Down Regülatör | **1** | I2C / SPI | 02_VISOR_POD / Kızak |
| Sensör/Güç | MLX90640 32x24 Termal Kamera | **1** | I2C / SPI | 02_VISOR_POD / Kızak |
| Sensör/Güç | OV2640 / ESP32-CAM DVP/SPI Kamera | **1** | I2C / SPI | 02_VISOR_POD / Kızak |

## 🖨️ BÖLÜM 2: Evrensel Yazıcı Baskı Tablaları (`print_plates/`)

![180x180 Baskı Tablaları](manual_images/compact_manual_01_print_plates_map.png)

> **İlk Kural:** Önce yalnızca **`Plate_00_Test_Kuponu.stl`** basıp (`~15 g`, ~25 dk) elindeki `M3` somunu, bir adet servoyu ve horn deliklerini test et! Tam oturuyorsa diğer tablaları bas.

| Tabla Dosyası | Kaç Kez Basılacak? | Malzeme | Alan (mm) | İçindekiler |
| :--- | :---: | :--- | :---: | :--- |
| `Plate_00_Test_Kuponu.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `66.0 × 48.0 × 12.0` | 00_TEST_COUPON |
| `Plate_01_Govde_AnaTekne.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `122.8 × 180.0 × 39.2` | 01_CH_LOWER |
| `Plate_02_Kapak_Vizor_Kizak_A.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `161.9 × 180.0 × 23.4` | 04_CH_TOP_LID, 02_VISOR_POD |
| `Plate_02_Kapak_Vizor_Kizak_B.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `139.5 × 52.8 × 12.3` | 03_BRAIN_SLED, 03B_BUS_SHELF |
| `Plate_03_1x_Bacak_Seti.stl` | **`6×`** | Duz PETG (Karbonsuz!) | `161.5 × 155.2 × 24.1` | 06_COXA_BOT, 07_COXA_TOP, 08_FEMUR_L, 09_FEMUR_R, 10_FEMUR_SPINE_SNAP, 11_TIBIA_L, 12_TIBIA_R |
| `Plate_04_TPU_Ayak_ve_Kizak.stl` | **`1×`** | TPU 95A | `174.5 × 70.3 × 23.4` | 05_SKID_RAILS, 13_FOOT_TPU_CLAW#1, 13_FOOT_TPU_CLAW#2, 13_FOOT_TPU_CLAW#3, 13_FOOT_TPU_CLAW#4, 13_FOOT_TPU_CLAW#5, 13_FOOT_TPU_CLAW#6 |

---

## 🔩 ADIM 1: `M3` Somunları Bastır & Gövde Servolarını ID'leyip Tak

![Alt Gövde Elektronik ve Kablo Kanalları](manual_images/compact_manual_02_chassis_electronics_wiring.png)

1. **Servolara ID Yaz:** Montajdan önce tüm servoları `Bus Servo Adapter` ile bilgisayara tek tek bağlayıp ID ata ve hepsini **`2048` (`0°` orta nokta)** konumuna getir!
2. **`M3` Altıgen Somunları Yerleştir (`4` köşe):** `01_CH_LOWER` üst flanşındaki **`5.80 mm` altıgen ceplere** elinle `M3` somunlarını bastır (havya gerekmez).
3. **Gövde Servolarını Tak:** Sol servolar `CH1-L`, sağ servolar `CH2-R` orta koridora bakacak şekilde yerleştir.
4. **Alt Tarafa LiPo + KCD1 Anahtar:** Pil yuvasından `Velcro` kayışı geçirip pili bağla; `XT60` ucunu arka şalter/sigorta boşluğundan (`SW/XT60`) çek.

---

## 🔌 ADIM 2: Kablo Kanalları (`CH1-L`, `CH2-R`, `Güç`, `I²C`) & Kızak Montajı

![Ön Vizor ve Elektronik Kızak](manual_images/compact_manual_03_visor_and_brain_sled.png)

| Kablo Rengi | Hat Adı | Başlangıç | Geçtiği Gömülü Kanal | Bitiş Noktası |
| :--- | :--- | :--- | :--- | :--- |
| 🔵 **Mavi** | `CH1-L` (UART-1) | `Bus Adapter UART-L` | `01_CH_LOWER` **Sol kanal (`CH1-L`)** | Sol bacak servoları |
| 🟡 **Sarı** | `CH2-R` (UART-2) | `Bus Adapter UART-R` | `01_CH_LOWER` **Sağ kanal (`CH2-R`)** | Sağ bacak servoları |
| 🔴 **Kırmızı/Siyah** | `12V + 5V Güç` | `LiPo XT60` → KCD1 Şalter | Arka güç tüneli → Alt kat yan | Direkt `12V → Bus Adapter` + `UBEC → 5V Kontrolcü` |
| 🟢 **Yeşil** | `I²C + Kam` | `02_VISOR_POD` (`ToF`, `MLX`) | Kartuş arkası merkez tünel | `TCA9548A` Çoklayıcı → Kontrolcü SDA/SCL |

1. **`03_BRAIN_SLED` Kartları (`M2.5×8 mm`):** Kontrolcü (`USB-C` ucu arka pencereye bakar!), `UBEC 5V`, `MPU-6050` ve `TCA9548A`'yı yalıtımlı kızağın üstüne tak ve kızağı raylara oturt.
2. **`03B_BUS_SHELF` Rafı:** `Waveshare Bus Servo Adapter (A)` (`28×37 mm` delikler) üzerine bağlanır (`TX-TX, RX-RX, GND`!).
3. **`02_VISOR_POD` Ön Kartuş:** Sensörleri yuvaya geçir, ön kırlangıç raydan aşağı sürüp kilitle.

---

## 🦾 ADIM 3: LEGO İki-Yarım Kapaklı Bacak Montajı

![Bacak Patlatılmış LEGO Montaj](manual_images/compact_manual_04_leg_clamshell_exploded.png)

1. **Kök / Coxa (`06_COXA_BOT` + `07_COXA_TOP`):** `Passive_Horn_01`'i alt yuvaya oturt, kabloyu esneme cebinden geçir ve `2× M3` ile sık (**`0°` çentiklere dikkat!**).
2. **Üst Bacak / Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Sağ kapaktaki `5.80 mm` somun ceplerine `M3` somunları bastır, `3× M3×40 mm` cıvatayla kilitle ve kablo çıtçıt kapağını tak.
3. **Alt Bacak & Pençe (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** `Passive_Horn_01` üstünde `2× M3` ile kapat; TPU pençe botunu altıgen uca geçirip ucundan tek `M3×12` vidayla sabitle.

---

## 🧭 ADIM 4: Son Kontrol, Servo ID Haritası & Kapağı Kapat (`4× M3×10`)

![Üstten Kablo ve Servo ID Haritası](manual_images/compact_manual_05_wiring_and_servo_id_map.png)

* **`04_CH_TOP_LID`:** `Düz PETG` kapağı trapez hizalama dişleri üzerinden oturtup **`4× M3×10 mm`** vidayla kapat. Kod atarken kapağı açmana gerek kalmaz — arka **`USB-C`** penceresini kullan!

---

## ✅ BÖLÜM 3: Doğrulanmış `1:1` CAD BRep & MuJoCo Fizik Test Karnesi

* **BRep İç Açıklıklar:** En yakın iki kart arası **`3.5 mm`**, `Bus Adapter ↔ Tavan` **`1.7 mm`**.
* **Test 1 — Statik Denge & CoM:** Kütle `1.876 kg`, ayakta eğim **`0.0°`**, statik tork **`1.033 Nm`** (`GEÇTİ`).
* **Test 2 — Aktüatör Tork & `12V → 10.2V` Yürüyüş:** Düz yol `0.371 m`, dönüş `54.4°`, basamak yükselmesi **`+0.019 m`**, tepe tork **`2.94 Nm`** (`GEÇTİ`).
* **Test 3 — Düşüş & Darbe Sönümleme:** `60 mm` düşüş max eğim `0.0°`, darbe toparlanması **`0.04°`** (`GEÇTİ`).
* **Test 4 — Dinamik Self-Collision (`200` Eklem Pozu):** Çakışan link çifti sayısı **`0`** (`GEÇTİ`).
