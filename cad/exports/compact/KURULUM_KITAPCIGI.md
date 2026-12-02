# 🛠️ SPIDER-LAB MINI-HEXAPOD (COMPACT) RESİMLİ LEGO KURULUM KİTAPÇIĞI

> **Gövde / Bacak Ölçüsü:** `180 × 128 mm` ana şasi · `Coxa 54 / Femur 70 / Tibia 92 mm` · Toplam montajlı kütlesi **`~1927.3 g`**
> **Yazıcı & Filament:** Karbonsuz **Düz PETG** (ana parçalar, nozul `0.4 mm`, katman `0.20 mm`, **`4–5 duvar`**, **`%35–40 Gyroid`**, fan `%20–40`) + **`TPU 95A`** (`05_SKID_RAILS` ve `13_FOOT_TPU_CLAW`). **PLA kullanılmaz!**

---

## 📦 BÖLÜM 1: Bütün Robot vs. Ayrı Baskı Parçaları (15 Tekil STL, Z=0 Desteksiz)

![Bütün Hal ve Ayrı Baskı Parçaları](manual_images/compact_manual_00_full_vs_parts.png)

![LEGO Parça Görsel Rehberi](manual_images/lego_manual_overview_v2_1794806348749.jpg)

| Parça Kodu | Adet | Malzeme | Boyut (mm) | Tek Parça (g) | Görevi / İşaret |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `00_TEST_COUPON` | `0×` | Düz PETG | `66.0×48.0×12.0` | `31.8 g` | 25 dk kalibrasyon test kuponu (ilk bunu bas!) |
| `01_CH_LOWER` | `1×` | Düz PETG | `180.0×122.83×39.2` | `235.5 g` | Ana alt tekne (`L1..R3` Yaw yuvaları, `CH1-L/R`, USB-C, anahtar) |
| `02_VISOR_POD` | `1×` | Düz PETG | `33.2×63.2×16.0` | `19.3 g` | Tak-çıkar ön sensör kartuşu (`ToF` + `MLX90640` + `OV2640`) |
| `03_BRAIN_SLED` | `1×` | Düz PETG | `96.0×52.8×5.0` | `14.8 g` | Altı tam kapalı yalıtımlı kızak (`ESP32-S3`, `UBEC`, `Mux`, `IMU`) |
| `03B_BUS_SHELF` | `1×` | Düz PETG | `38.0×46.0×12.75` | `5.8 g` | Yaw üstü `Waveshare Bus Adapter (A)` (`28×37 mm` delikli) rafı |
| `04_CH_TOP_LID` | `1×` | Düz PETG | `180.0×122.83×23.4` | `101.6 g` | Karbonsuz PETG `4× M3` hızlı açılır üst kapak |
| `05_SKID_RAILS` | `1×` | TPU 95A | `86.0×49.6×3.4` | `5.3 g` | Alt kırlangıç kızak rayları |
| `06_COXA_BOT` | `6×` | Düz PETG | `62.5×33.94×21.55` | `13.5 g` | Alt Coxa kapağı (`Ø20.5 Passive_Horn` yatağı + `M3` somun) |
| `07_COXA_TOP` | `6×` | Düz PETG | `62.5×33.94×21.55` | `14.4 g` | Üst Coxa kapağı (`Ø14 mm` kablo esneme cebi + `0°` çentik) |
| `08_FEMUR_L` | `6×` | Düz PETG | `78.0×36.4×21.55` | `14.1 g` | Sol Femur kapağı (dorsal `6.5×5.0` kablo oluklu) |
| `09_FEMUR_R` | `6×` | Düz PETG | `78.0×36.4×24.05` | `13.9 g` | Sağ Femur kapağı (`5.80 mm` somun cepleri + trapez kilit) |
| `10_FEMUR_SPINE_SNAP` | `6×` | Düz PETG | `41.5×38.0×5.9` | `6.3 g` | Vidasız çıtçıt kablo kapağı |
| `11_TIBIA_L` | `6×` | Düz PETG | `102.5×30.39×21.55` | `14.7 g` | Sol Tibia kabuk şaftı (`12 mm` altıgen uç) |
| `12_TIBIA_R` | `6×` | Düz PETG | `102.5×30.39×21.55` | `13.5 g` | Sağ Tibia kabuk şaftı (`Passive_Horn` yatağı + `M3` somun) |
| `13_FOOT_TPU_CLAW` | `6×` | TPU 95A | `16.63×15.2×23.4` | `1.8 g` | Konik `3`-tırnak TPU pençe pabuç (**top ayak yok!**) |

## 🖨️ BÖLÜM 2: `180×180 mm` Her Yazıcıya Hazır Baskı Tablaları (`print_plates/`)

![180x180 Baskı Tablaları](manual_images/compact_manual_01_print_plates_map.png)

> **İlk Kural:** Önce yalnızca **`Plate_00_Test_Kuponu.stl`** basıp (`~15 g`, ~25 dk) elindeki `M3` somunu, bir adet `ST3215` servoyu ve horn deliklerini test et! Tam oturuyorsa diğer tablaları bas.

| Tabla Dosyası | Kaç Kez Basılacak? | Malzeme | Alan (mm) | İçindekiler |
| :--- | :---: | :--- | :---: | :--- |
| `Plate_00_Test_Kuponu.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `66.0 × 48.0 × 12.0` | 00_TEST_COUPON |
| `Plate_01_Govde_AnaTekne.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `122.8 × 180.0 × 39.2` | 01_CH_LOWER |
| `Plate_02_Kapak_Vizor_Kizak_A.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `161.5 × 180.0 × 23.4` | 04_CH_TOP_LID, 02_VISOR_POD |
| `Plate_02_Kapak_Vizor_Kizak_B.stl` | **`1×`** | Duz PETG (Karbonsuz!) | `139.5 × 52.8 × 12.8` | 03_BRAIN_SLED, 03B_BUS_SHELF |
| `Plate_03_1x_Bacak_Seti.stl` | **`6×`** | Duz PETG (Karbonsuz!) | `161.5 × 155.2 × 24.1` | 06_COXA_BOT, 07_COXA_TOP, 08_FEMUR_L, 09_FEMUR_R, 10_FEMUR_SPINE_SNAP, 11_TIBIA_L, 12_TIBIA_R |
| `Plate_04_TPU_Ayak_ve_Kizak.stl` | **`1×`** | TPU 95A | `174.5 × 70.3 × 23.4` | 05_SKID_RAILS, 13_FOOT_TPU_CLAW#1, 13_FOOT_TPU_CLAW#2, 13_FOOT_TPU_CLAW#3, 13_FOOT_TPU_CLAW#4, 13_FOOT_TPU_CLAW#5, 13_FOOT_TPU_CLAW#6 |

---

## 🔩 ADIM 1: `M3` Somunları Bastır & `6× Yaw` Servolarını ID'leyip Tak

![Alt Gövde Elektronik ve Kablo Kanalları](manual_images/compact_manual_02_chassis_electronics_wiring.png)

![LEGO Gövde & Kablolama İllüstrasyonu](manual_images/lego_manual_chassis_wiring_v3_1794806372058.jpg)

1. **Servolara ID Yaz (`1..18`):** Montajdan önce tüm servoları `Bus Servo Adapter` ile bilgisayara tek tek bağlayıp `ID 01..18` ata ve hepsini **`2048` (`0°` orta nokta)** konumuna getir!
2. **`M3` Altıgen Somunları Yerleştir (`4` köşe):** `01_CH_LOWER` üst flanşındaki `4` adet **`5.80 mm` altıgen cebe** elinle `M3` somunlarını bastır (havya gerekmez).
3. **`Yaw` Servolarını Tak (`ID 01, 04, 07` Sol | `ID 10, 13, 16` Sağ):** Yukarıdan `6` yuvaya düşür. **Dikkat:** Ön (`L1/R1`) ve arka (`L3/R3`) servolar enine oturur; kablo çıkışları (`-X` kuyruğu) gövde merkezindeki **`25.1 mm`** orta koridora bakar! Orta (`L2/R2`) servoların arka ucu arkaya bakar.
4. **Alt Tarafa `3S 1500mAh LiPo` + KCD1 Anahtar:** Pil yuvasından `Velcro` cırt-cırt kayışı geçirip pili bağla; `XT60` ucunu arka şalter/sigorta boşluğundan (`SW/XT60`) çek.

---

## 🔌 ADIM 2: Kablo Kanalları (`CH1-L`, `CH2-R`, `Güç`, `I²C`) & Kızak Montajı

![Ön Vizor ve Elektronik Kızak](manual_images/compact_manual_03_visor_and_brain_sled.png)

| Kablo Rengi | Hat Adı | Başlangıç | Geçtiği Gömülü Kanal | Bitiş Noktası |
| :--- | :--- | :--- | :--- | :--- |
| 🔵 **Mavi** | `CH1-L` (UART-1) | `Bus Adapter UART-L` | `01_CH_LOWER` **Sol kanal (`CH1-L`)** + zip köprüleri | `L1 (ID 01-02-03)`, `L2 (ID 04-05-06)`, `L3 (ID 07-08-09)` |
| 🟡 **Sarı** | `CH2-R` (UART-2) | `Bus Adapter UART-R` | `01_CH_LOWER` **Sağ kanal (`CH2-R`)** + zip köprüleri | `R1 (ID 10-11-12)`, `R2 (ID 13-14-15)`, `R3 (ID 16-17-18)` |
| 🔴 **Kırmızı/Siyah** | `12V + 5V Güç` | `3S LiPo XT60` → KCD1 Şalter | Arka güç tüneli → Alt kat yan | Direkt `12V → Bus Adapter` + `UBEC → 5V ESP32-S3` |
| 🟢 **Yeşil** | `I²C + Kam` | `02_VISOR_POD` (`2× ToF`, `MLX`) | Kartuş arkası `14×10 mm` merkez tünel | `TCA9548A` Çoklayıcı → `ESP32-S3` SDA/SCL |

1. **`03_BRAIN_SLED` Kartları (`M2.5×8 mm`):** `ESP32-S3` (`USB-C` ucu arka pencereye bakar!), `UBEC 5V`, `MPU-6050` ve `TCA9548A`'yı yalıtımlı kızağın üstüne tak ve kızağı LiPo üstündeki raylara oturt.
2. **`03B_BUS_SHELF` Rafı:** `Waveshare Bus Servo Adapter (A)` (`28×37 mm` delikler) üzerine bağlanır, `ESP32` üstündeki `Yaw`-üstü rafa takılır (`TX-TX, RX-RX, GND`!).
3. **`02_VISOR_POD` Ön Kartuş:** Masada `VL53L5CX/L8CX` + varsa `MLX90640` / `OV2640` sensörlerini yuvaya geçir, ön kırlangıç raydan aşağı sürüp kilitle.

---

## 🦾 ADIM 3: LEGO İki-Yarım Kapaklı Bacak Montajı (`×6` Tekrar)

![Bacak Patlatılmış LEGO Montaj](manual_images/compact_manual_04_leg_clamshell_exploded.png)

![LEGO Bacak & Kablo Adımları](manual_images/lego_manual_leg_assembly_v2_1794806381387.jpg)

1. **Coxa (`06_COXA_BOT` + `07_COXA_TOP`):** `Passive_Horn_01`'i alt yuvaya oturt. `Hip STS3215` servoyu araya koyup **kablo fişini `Ø14 mm` Yaw-Coxa esneme halkası cebinden** geçir, iki kapağı `2× M3` vida (+ alt somun cebi) ile sık; `Yaw` üst/alt hornuna `4× M2.5 + M3` ile bağla (**`0°` çentiklere dikkat!**).
2. **Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Sağ kapaktaki `3` somun cebine `M3` somunları bastır. `Knee STS3215` servoyu araya yerleştir, `3× M3×40 mm` cıvatayla kilitle (`Hip` hornuna `4× M2.5` bağla). `Knee` kablosunu üst oluktan geçirip **`10_FEMUR_SPINE_SNAP`** kapağını vidasız üstten **"tık"** diye bastır.
3. **Tibia & Pençe (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** `Knee` karşısına `Passive_Horn_01` oturtup iki yarım Tibia'yı `2× M3` ile birleştir (`4× M2.5` ile Knee hornuna bağla). `13_FOOT_TPU_CLAW` botunu altıgen uca geçirip ucundan tek `M3×12` vidayla sabitle.

---

## 🧭 ADIM 4: Son Kontrol, Servo ID Haritası & Kapağı Kapat (`4× M3×10`)

![Üstten Kablo ve Servo ID Haritası](manual_images/compact_manual_05_wiring_and_servo_id_map.png)

| Bacak | Yön | `Yaw ID` | `Hip ID` | `Knee ID` | Veri Hattı |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **L1** | Ön Sol (`+24°`) | `01` | `02` | `03` | 🔵 `CH1-L` |
| **L2** | Orta Sol (`+90°`) | `04` | `05` | `06` | 🔵 `CH1-L` |
| **L3** | Arka Sol (`+156°`) | `07` | `08` | `09` | 🔵 `CH1-L` |
| **R1** | Ön Sağ (`-24°`) | `10` | `11` | `12` | 🟡 `CH2-R` |
| **R2** | Orta Sağ (`-90°`) | `13` | `14` | `15` | 🟡 `CH2-R` |
| **R3** | Arka Sağ (`-156°`) | `16` | `17` | `18` | 🟡 `CH2-R` |

* **`04_CH_TOP_LID`:** Düz PETG kapağı trapez hizalama dişleri üzerinden oturtup **`4× M3×10 mm`** vidayla kapat. Kod atarken kapağı açmana gerek kalmaz — arka **`USB-C`** penceresini kullan!

---

## ✅ BÖLÜM 3: Doğrulanmış `1:1` CAD BRep & MuJoCo Fizik Test Karnesi

* **BRep İç Açıklıklar:** `L1↔R1` arka fiş koridoru **`25.1 mm`**, `L3↔R3` **`25.1 mm`**, en yakın iki kart arası **`2.0 mm`**, `Bus Adapter ↔ Tavan` **`3.8 mm`**, ön sensör ↔ L1 **`7.01 mm`**.
* **Test 1 — Statik Denge & CoM:** Kütle `1.876 kg`, ayakta eğim **`0.0°`**, statik tork **`1.033 Nm`** (`GEÇTİ`).
* **Test 2 — Gerçek `ST3215 (2.94 Nm)` + `12V → 10.2V` Yürüyüş & Basamak:** Düz yol `0.371 m`, dönüş `54.4°`, zayıf pilde `22 mm` basamak yükselmesi **`+0.019 m`**, tepe tork **`2.94 Nm`** ≤ `2.94 Nm`, en düşük bus voltajı **`9.62 V`** (`GEÇTİ`).
* **Test 3 — Düşüş & Darbe Sönümleme:** `60 mm` düşüş max eğim `0.0°`, `0.90 m/s` yanal darbe toparlanması **`0.04°`**, kayma `0.03 m` (`GEÇTİ`).
* **Test 4 — Dinamik Self-Collision (`200` Eklem Pozu):** Çakışan link çifti sayısı **`0`** (`GEÇTİ`).
