# 16 - Gerçek Donanım CAD, BOM, Güç Dağıtımı ve İletişim Spesifikasyonu

**Modül Kodu:** `DOCS-IMPL-16-HARDWARE-CAD-BOM`  
**Durum:** Aktif Parametrik CAD & Prototip Referansı (`cad/`)  
**İlişkili Dosyalar:** [`robots/hexapod_6leg/model.xml`](../../robots/hexapod_6leg/model.xml), [`robots/hexapod_6leg/robot.yaml`](../../robots/hexapod_6leg/robot.yaml), [`cad/config.py`](../../cad/config.py), [`cad/build_hexapod.py`](../../cad/build_hexapod.py)

---

## 1. Simülasyon (`1.34 kg` RL Sözleşmesi) ile Gerçek CAD Arasındaki Köprü

Mevcut eğitilmiş yürüyüş ve navigasyon beyinleri (`artifacts/policies/policy_hexapod_*.json`) **SHA-256 robot sözleşmesi** (`robot.yaml` hash: `93dc08e4...`) ile kriptografik olarak doğrulandığı için, eğitim dosyaları olan `robots/hexapod_6leg/robot.yaml` ve `model.xml` referans RL modeli olarak korunur.

Ancak gerçek dünyada fiziksel montaja geçerken simülasyonda basitleştirilen 4 kritik fiziksel gerçek CAD aşamasında çözülmüştür:

| Kalem | Simülasyon (`model.xml` / `robot.yaml`) | Gerçek Donanım CAD Gerçeği (`cad/`) | Neden Değişti? |
| :--- | :--- | :--- | :--- |
| **Servo Zarfı & Boyut** | Soyut kapsül bacaklar (`coxa 23.4`, `thigh 68`, `calf 91.2 mm`) | **Coxa `56 mm` / Femur `96 mm` / Tibia `120 mm`** | Gerçek Feetech `STS3215` gövdesi `45.4 × 24.8 × 39.6 mm` (horn dahil); ±45° yaw hareketinde `>= 7.1 mm` boşluk için Coxa 56 mm seçildi. |
| **Toplam Kütle** | `1.34 kg` (ideal kütle) | **`1877 g` (~`1.88 kg`)** (`compact`) / **`2041 g` (~`2.04 kg`)** (`pi5`) | 18× `STS3215` tek başına `18 × 55 g = 0.99 kg` tutar; 3S LiPo (`~190 g`) + %35 gyroid baskı + vida/sertifika ile ölçülen gerçek toplam kütlelerdir. |
| **Tepe Tork Kapasitesi** | `effort_max: 12.0–14.0 Nm` (ideal sim limiti) | **STS3215-12V: `30 kg·cm ≈ 2.94 Nm`** stall tork | Gerçek servoların stall torku ~2.94 Nm'dir; 1.85 kg kütlede 3 ayaklı dinamik tripod yükünde `~1.31 Nm` talep oluşur (**`~2.24×` güvenlik marjı**). |
| **Ayak Ucu Geometrisi** | `model.xml` `r = 12 mm` küre (`renderer.ts` eskiden `r=21.5mm` çiziyordu) | **`Ø15 mm` dar tırtıklı TPU konik pabuç + 3 tırnak** | Küre top ayak yerine kaymaz TPU uç + mekanik tırnak kullanılır; web önizlemesi de buna uyumlu güncellendi. |

---

## 2. Seçilebilir Parametrik Beyin Konfigürasyonları (`cad/config.py`)

`cad/build_hexapod.py` betiği tek parametre (`BRAIN_PRESET`) ile iki farklı gövde genişliğini otomatik üretir:

1. **`compact` (Önerilen Çevik Mini-Örümcek — `204 × 139 × 49 mm` Ana Gövde, Tam BBox `365 × 456 × 133 mm`):**
   * **Kontrolcü:** Tek kart **`ESP32-S3-DevKitC-1 (N16R8)`** (`~62.7 × 25.4 mm`) **veya** **`Raspberry Pi Zero 2 W`** (`65 × 30 mm`).
   * **Neden iyi?** Gövde ince kalır, alt-üst beyin (~`140 KB` walk MLP + `116 KB` nav MLP) ESP32-S3'te tek kartta çalışır; fansızdır, toz/moloz çekmez.
   * **Gamepad notu:** `ESP32-S3` yalnızca **BLE** destekler (Bluetooth Classic yoktur); PS4/PS5/Xbox kolu için ya BLE destekli gamepad ya da Wi-Fi/laptop köprüsü kullanılır. `Pi Zero 2 W` seçilirse PS/Xbox Bluetooth Classic + Python doğrudan çalışır.
2. **`pi5` (Tam Güçlü Linux/Kamera/YOLO Modu — `208 × 165 × 56 mm` Ana Gövde, Tam BBox `369 × 482 × 133 mm`):**
   * **Kontrolcü:** **`Raspberry Pi 5`** (`85 × 56 mm`, Active Cooler `+13.7 mm` yükseklik) + **`Waveshare Bus Servo Adapter (A)`** (`42 × 33 mm`).
   * **Güç Gereksinimi:** Pi 5 için mutlaka **`5V / 5A` yüksek akımlı izole BEC** ve servo ani yük çökmelerini sönümleyen **low-ESR bulk kapasitör (`2200–4700 µF / 25V`)** şarttır.

---

## 3. Ana Malzeme Listesi (BOM — `compact` Prototip Bazlı)

| # | Bileşen | Adet | Ölçü / Spesifikasyon | Not |
| :--- | :--- | :---: | :--- | :--- |
| 1 | **Akıllı Seri Bus Servo** | **18** | Feetech **STS3215 / ST3215 (12V, 30 kg·cm)** | 18 × 55 g = **990 g**. Çift taraflı `Ø20 mm` horn diski + `M2.5` vida seti dahildir. |
| 2 | **Ana Kontrolcü** | **1** | `ESP32-S3-N16R8` **veya** `RPi Zero 2 W` / `Pi 5` | İlk prototipte kızaklı modüler plaka üstünde değiştirilebilir. |
| 3 | **Çok Bölgeli ToF Sensör** | **2–5** | **ST VL53L8CX** (`13 × 23 × 3 mm` breakout) | Ön `±20° yaw / -15° pitch` için 2 adet zorunlu; yanlar/arka opsiyonel. |
| 4 | **I²C Adres Çoklayıcı** | **1** | **TCA9548A** (8 kanallı I²C mux) | Tüm VL53L8CX sensörleri varsayılan `0x29` adresindedir; çakışmayı önler. |
| 5 | **IMU (Atalet Sensörü)** | **1** | **BNO085** / MPU-6050 / ICM-42688 | Gövde ağırlık merkezine (`CoM`) yakın sabitlenir. |
| 6 | **Kamera & Termal (Opsiyonel)**| **1+1**| `RPi Camera Module 3 Wide` (`25×24×12.4 mm`) + `MLX90640` (`25.7×17.7×16 mm`) | Ön sensör vizöründe yuvaları hazırdır. |
| 7 | **Batarya** | **1** | **3S 11.1V (12.6V dolu) 2200mAh LiPo**, XT60/XT30 | Alt hızlı-çıkarılabilir kızak yuvasında (`~190 g`). |
| 8 | **Güç Dağıtım & BEC** | **1** | 12V Direkt Servo Bus + **`5V / 3A` (ESP32/Zero) veya `5V / 5A` (Pi 5) Step-Down BEC** + Ana Sigorta (`15A`) + Anahtar | Servo duraksamalarında MCU resetini engellemek için izole güç hattı şarttır. |
| 9 | **Mekanik Bağlantı & Rulman** | Set | `M2.5` / `M3` **Pirinç Heat-Set Insert**, İmbus Civata, Altın Anodize Hex Standoff (`M3 × 37 mm`), **TPU 95A** ayak uçları | 3D baskı için ana şasi `PETG-CF` / `PA12-CF` / `ASA`; ayaklar `TPU 95A`. |

---

## 4. Elektromekanik Tork ve Güvenlik Doğrulaması (`STS3215-12V`)

* **Toplam Kütle ($m$):** `1.85 kg` (`W = 18.15 N`)
* **Alternatif Tripod Duruş ($N_{\text{stance}} = 3$):** Bacak başına statik dikey kuvvet $F_z = 6.05\text{ N}$
* **Dinamik Darbe Katsayısı ($k_{\text{dyn}} = 1.60$):** $F_{\text{peak}} = 9.68\text{ N}$
* **Nominal Duruş Yatay Moment Kolu ($L_{\text{reach}}$):** `0.138 m` (`138 mm`, Coxa 56 + Femur 96 + Tibia 120 bükülü duruş)
* **Gerekli Tepe Eklem Torku:** $\tau_{\text{req}} = 9.68\text{ N} \times 0.138\text{ m} = \mathbf{1.34\text{ N}\cdot\text{m}}$
* **STS3215-12V Stall Torku:** $\mathbf{2.94\text{ N}\cdot\text{m}}$ ($30\text{ kg}\cdot\text{cm}$)
* **Sonuç:** Dinamik 3 bacak darbesinde **`2.19×`**, statik 3 bacak duruşunda **`4.39×`** tork rezervi vardır (**GÜVENLİ**).

---

## 5. Kablo ve Arayüz Topolojisi

1. **Çift UART Servo Veriyolu (`1.000.000 baud`):** Sol 3 bacak (`9× STS3215`) tek papatya zinciriyle (`daisy-chain`), Sağ 3 bacak (`9× STS3215`) ikinci hat üzerinden beslenir; Coxa ve Femur kanallarının içinden **ezilmesiz kıvrılma payıyla** geçer.
2. **Sensör Veri Yolu (`I²C 400 kHz / 1 MHz`):** Ön, yan ve arka `VL53L8CX` modülleri + `MLX90640` doğrudan gövde içi `TCA9548A` çoklayıcıya bağlanır.
3. **Anten Yerleşimi:** Şasi üst kapağı karbon fiber kesim yapılacaksa RF penceresi `FR4` / `PETG` bırakılır (karbon fiber 2.4 GHz sinyali perdeler).
