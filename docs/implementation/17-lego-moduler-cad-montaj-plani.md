# 17 - LEGO Tarzı Modüler 3D Baskı, Datasheet-Doğrulamalı CAD & Resimli Kurulum Kitapçığı Planı

**Modül Kodu:** `DOCS-IMPL-17-LEGO-MODULAR-CAD`  
**Hedef Preset:** Birincil `compact` (datasheet düzeltmeli **`~172 × 122 mm`**, `ESP32-S3-DevKitC-1 N16R8`, `54/70/92 mm`) — parametrik olarak `pi5` presetini de destekler  
**Durum:** Onay Bekleyen Master Uygulama Planı (`cad/`)  
**İlişkili Dosyalar:** [`cad/config.py`](../../cad/config.py), [`cad/components.py`](../../cad/components.py), [`cad/parts.py`](../../cad/parts.py), [`cad/build_hexapod.py`](../../cad/build_hexapod.py), [`cad/assets/STS3215_03a.step`](../../cad/assets/STS3215_03a.step), [`cad/assets/Passive_Horn_01.step`](../../cad/assets/Passive_Horn_01.step)

---

## 0. İnternet Datasheet Ölçü Denetimi & Zorunlu Düzeltmeler

| Bileşen | Eski CAD Ölçüsü | Gerçek Datasheet / STEP Ölçüsü | Planda Yapılan Revizyon |
| :--- | :--- | :--- | :--- |
| **`STS3215 / ST3215` & `Passive_Horn_01`** | `45.4 × 24.8 × 39.6 mm`, `±4.95 mm` (`Ø14 PCD`) | ✅ `45.22×24.72×35 mm` + STEP `(-4.95, ±4.95)` `M2.5` + `Ø20×3.1 mm` | Doğru; karşı kapaklara `Ø20.4 × 3.3 mm` `Passive_Horn_01` yuvası eklenir. |
| **`L1↔R1` & `L3↔R3` Arka Fiş** | `yaw_fr_y = 37.5 mm` (`7.0 mm` orta aralık!) | Servo başı min `9–10 mm` soket çıkışı | `yaw_fr_y → 46.5 mm` (`~122 mm` gövde eni) → **`25.1 mm` arka fiş koridoru**. |
| **`ESP32-S3-DevKitC-1`** | `55.0 × 28.0 × 11.0 mm` | Espressif `62.74×25.4 mm` / Klon `YD-ESP32-S3` `57.2–63×28 mm` | Kızak yuvası **`70.0 × 30.0 × 12.0 mm`** (+ USB-C payı). |
| **Sürücü + UBEC + Mux + IMU** | Hayali tek `26 × 22 mm` kutu | `Bus Adapter (A)` `42×33` (`37×28` M2.5 delikli), `UBEC` `25×20×7`, `TCA9548A` `30.6×17.6`, `MPU-6050` `21×16` | İç hazne **`96 × 56 mm`** + `Yaw` üstü (`Z > 20.5 mm`, `~130×84 mm` boş hacim) çift katlı kızak düzeni. |
| **Ön Sensörler** | `13×20` ToF, `25.7×16` MLX, Pi CSI cam | `Pololu VL53L8CX` `13×23` / `Pimoroni` `19×19`; `Waveshare MLX` `28×16` / `Adafruit` `25.7×17.7`; Pi CSI cam ESP32'ye uymaz | `02_VISOR_POD` **`20×24`** ToF, **`29×19`** MLX ve **`OV2640`** yuvası + `172 mm` boy (`yaw_fr_x = 64 mm`). |
| **`3S 1500mAh LiPo`** | `75 × 35 × 21 mm`, iç tavan `41.5 mm` | Gerçek piller `68–76 × 33–35 × 21–29 mm` (+ `XT60`) | Pil cebi `90 × 36 × 26 mm` + kubbe toplam iç yükseklik **`~49 mm`**. |

---

## 1. Servo Kalitesi & Türkiye Bütçe / Tedarik Planı (`2026`)

* **18 × `Feetech STS3215` / `Waveshare ST3215` (`12V`, `30 kg·cm`) ile Devam:**
  * Aynı **12-bit temassız manyetik enkoder (`4096` adım / `360°`, aşınmasız)**, seri papatya zinciri ve konum/tork/sıcaklık geri bildirimi (`Direnc.net` / `Robot Sepeti` `~1.678–1.913 TL`).
  * `SC15` (`15 kg·cm`, `4.8–8.4V`, `210°` potansiyometreli) veya `MG996R` (geri bildirimsiz PWM) torku düşürür ve kablolamayı bozar.
* **2026 Türkiye Gümrük & Aşamalı Alım (`1 USD ≈ 50,36 TL`):**
  * `7 Ocak 2026` kararıyla `30 Euro` yurtdışı muafiyeti kalktığından bireysel AliExpress siparişinde `%60` vergi + ithalat prosedürü çıkar; TR içi alım tercih edilir.
  1. **1 Bacak Test Kiti (`~$115–$130`):** Önce `3 × ST3215` + `ESP32-S3` + 1 bacak baskısı doğrulanır.
  2. **Paket A Çekirdek Şasi (`~$785–$850` / `~39.5–43 bin TL`):** Kalan `15× ST3215`, `Bus Adapter (A)`, `MPU-6050`, `TCA9548A`, `3S 1500mAh LiPo`, `UBEC 5V 3A`, filament/vida ve isteğe bağlı `2× VL53L5CX/L8CX`. `MLX90640` termal kamera sonradan `02_VISOR_POD` içine eklenebilir.

---

## 2. Revize Boyutlu (`172 × 122 mm`) İki Ayrı CAD Çıktısı & 13 Modüler Parça

### Çıktı Modu 1: Robotun Bütün Montajlı Hali (`cad/exports/<preset>/assembly/`)
* `hexapod_<preset>_assembly.step` & `hexapod_<preset>_assembly.glb` + Web Demo `1:1` paketi.
* Tüm parçalar, 18× servo, `Passive_Horn_01`, gerçek ölçülü elektronikler ve **renkli 3D kablo demetleri** montajlı gösterilir.

### Çıktı Modu 2: 3D Baskı İçin Her Parça Ayrı `Z = 0` Zemininde (`print_parts/` + `print_plates/`)
Her STL/STEP kendi XY merkezine (`(0,0)`) alınır ve en geniş düz yüzeyi **`Z_min = 0.00 mm`** düzlemine yatırılarak desteksiz basıma hazır exported edilir:

| Kod & Dosya Adı | Adet | Malzeme | Vida, DfAM & Soket Özeti | Kablo Kanalı & Görevi |
| :--- | :---: | :--- | :--- | :--- |
| **`00_TEST_COUPON`** | `1` | `PETG` | **15 g / 25 dk mini kalibrasyon parçası:** `5.80 mm` M3 somun, `Ø4.2` insert, servo cebi ve geçme testi | Tüm gövdeyi basmadan önce yazıcı toleransını sıfır israfla doğrular |
| **`01_CH_LOWER`** | `1` | `PETG`/`ASA` | `2.4 mm` duvar (`0.4` katı), `0.45 mm` alt Elephant's Foot pahı, 6× üstten `Yaw` yuvası (soğutma yarıklı), **`5.80 mm` M3 somun/insert cebi**, trapez hizalama dişleri (kırılan Z-pim yok!), USB-C + güç anahtarı penceresi | `Yaw` arkası `9 mm` dual-JST cep (`L1↔R1` `25.1 mm`), Sol (`CH1-L`) ve Sağ (`CH2-R`) gömülü kanallar, `zip-tie` köprüleri, altta `90×36×26 mm` `3S LiPo` yuvası + arka XT60 dock |
| **`02_VISOR_POD`** | `1` | `PETG`/`ASA` | Ön kırlangıç kızağa sürülüp `2× M3×10` ile kilitlenir (`20×24` ToF + `29×19` MLX + `OV2640`) | Arkasında doğrudan `14 × 10 mm` yumuşak dudaklı I²C/kamera tüneli |
| **`03_BRAIN_SLED`** | `1` | `PETG`/`ASA` | Altı tamamen kapalı **LiPo–ESP pin kısa devre kalkanı**, entegre `M2.5` kuleler (`ESP32-S3 70×30`, `Bus Adapter 42×33` @ `37×28`, `UBEC 26×21`, `TCA9548A 31×18`, `MPU6050 21×16`) | Üstünde kabartmalı `▲ FWD`, `UART-L`, `UART-R`, `I2C`, `5V` işaretleri |
| **`04_CH_TOP_LID`** | `1` | **Karbonsuz `PETG`** | `1.5 mm` çevre lamba-zıvana + **4× üstten `M3×10` vida**, `0.45 mm` alt pah | **Asla CF basılmaz** (`2.4 GHz` Wi-Fi/BLE Faraday kafesi olmasın) |
| **`05_SKID_RAILS`** | `2` | `TPU 95A` | Kırlangıç kızak rayı + uçtan `M3` kilit vidası | Alt darbe & sürtünme koruması |
| **`06_COXA_BOT` + `07_COXA_TOP`** | `6 + 6` | `PETG`/`ASA` | Çift kesme + `Passive_Horn_01` (`Ø20.4×3.3`) + `0°` kalibrasyon çentiği; kırılan Z-pim yerine trapez geçme + `2× M3` omuz sıkması (plastik ezilmez) | İç duvarda **`Ø14 mm` Yaw-Hip bükülmesiz kablo esneme cebi** + gizli kanal |
| **`08_FEMUR_L` + `09_FEMUR_R`** | `6 + 6` | `PETG`/`ASA` | Düz yatık katman yönü (`Z=0`), yatay deliklerde `Teardrop`, entegre tam boy köprü omuzları + `3× M3×40` sıkma | Üst kenarda `6.5 × 5.0 mm` boydan boya **dorsal kablo kanalı** |
| **`10_FEMUR_SPINE_SNAP`** | `6` | `PETG` | Vidasız çıtçıt tırnaklarla üst kanalı kapatır | `Knee` kablosunu görünmez kilitler; üstten tırnakla açılıp servis edilir |
| **`11_TIBIA_L` + `12_TIBIA_R`** | `6 + 6` | `PETG`/`ASA` | İki düz simetrik yarım kabuk (`Knee` horn + `Passive_Horn_01` yuvası + `0°` çentik), `2× M3` | Alt ucu `12 mm` altıgen anti-dönüş bayonet |
| **`13_FOOT_TPU_CLAW`** | `6` | `TPU 95A` | Altıgen şaft ucuna geçer + tabandan tek `M3 × 12` kilit vidası | Küre top ayak yok; dar konik `Ø14 → Ø5.6 mm` pabuç + `3` entegre pençe |

* **Not (Malzeme Seçimi):** Sıradan **PLA** kullanılmaz (servo ısısında `55–70 °C` ve vida yükünde sünme/*creep* yapar). En sorunsuz, pirinç nozulu aşındırmayan ve ekonomik filament düz **`PETG`** (veya **`ASA`**)'dır; **`PETG-CF`** sertleştirilmiş çelik nozul gerektirir ve yalnızca bacak kolları için opsiyoneldir.
* **Hazır `180×180 mm` Evrensel Baskı Tablaları (`print_plates/`):** `Plate_00_Test_Kuponu.stl`, `Plate_01_Govde_AnaTekne.stl`, `Plate_02_Kapak_Vizor_Kizak.stl`, `Plate_03_Bacak_Seti.stl`, `Plate_04_TPU_Ayak_ve_Kizak.stl`.

---

## 3. Kablo Güzergahı ve Renk Kodlu Bağlantı Şeması

* **Mavi Hat (`CH1-L`):** `UART-L` → `01_CH_LOWER` sol oluk → `L1 (ID 01-02-03)`, `L2 (ID 04-05-06)`, `L3 (ID 07-08-09)` *(dal başı ~16 cm)*
* **Sarı Hat (`CH2-R`):** `UART-R` → `01_CH_LOWER` sağ oluk → `R1 (ID 10-11-12)`, `R2 (ID 13-14-15)`, `R3 (ID 16-17-18)`
* **Yeşil Hat (`I²C + Kam`):** `02_VISOR_POD` → orta tünel → `TCA9548A` → `ESP32-S3`
* **Kırmızı/Siyah Hat (`Güç`):** `3S LiPo (XT60)` → şalter/15A sigorta → `12V` Servo Bus Adaptörü + `5V UBEC` (`ESP32-S3`)

---

## 4. Resimli Kurulum Kitapçığı Planı (`VTK CAD` + `image-generator` İkili Hat)

Çıktılar: **`cad/exports/<preset>/KURULUM_KITAPCIGI.html`** (kart tasarımlı, PDF yazdırılabilir görsel rehber) + **`KURULUM_KITAPCIGI.md`**.

1. **VTK Gerçek CAD Şemaları (`cad/manual_generator.py`):**
   - `manual_00_full_vs_parts.png`, `manual_01_print_plates_map.png`, `manual_02_chassis_electronics_wiring.png`, `manual_03_visor_and_brain_sled.png`, `manual_04_leg_clamshell_exploded.png`, `manual_05_wiring_and_servo_id_map.png`.
2. **`image-generator` Görsel Kitapçık İllüstrasyonları:**
   - VTK CAD teknik görselleri referans verilerek adım numaralı, renkli kablo/vida oklarıyla süslü montaj illüstrasyonları üretilir ve her adımda **Parça Listesi + Vida/Somun Listesi + Kablo Rengi/Yönü + Poka-Yoke Uyarı Kutusu** ile HTML/MD kitapçığa yerleştirilir.

---

## 5. Uygulama & Doğrulama Kapısı (4'lü Fizik Testi Dahil)

1. **`cad/config.py` & `cad/components.py`:** `172 × 122 mm` datasheet-doğrulamalı ölçüler (`wall = 2.4 mm`), tüm ayrı elektronik proxy'ler, `Passive_Horn_01.step`, `sts3215_cable_keepout()` ve `PrintFitSpec` (`5.80 mm` M3 somun / `0.45 mm` Elephant's Foot / *teardrop*).
2. **`cad/parts.py` & `cad/build_hexapod.py` & `cad/manual_generator.py`:** `00_TEST_COUPON` + ayrı `assembly/`, `print_parts/` (`min_z == 0.0`, `is_watertight == True`), `print_plates/` (`≤ 180×180 mm`), eski `tpu_claw_foot.*` temizliği, BRep sert kontrolleri (`L1↔R1 >= 22 mm`, `servo_rear_plug_clearance >= 8 mm`, elektronikler ↔ kapak `>= 1.5 mm`), VTK + `image-generator` resimli `KURULUM_KITAPCIGI.html/.md`.
3. **`cad/verify_cad_physics.py` — 4'lü Gerçek `1:1` CAD Fizik, Tork & Çarpışma Paketi:**
   * **Ağırlık, CoM & Denge:** Tüm gerçek kütlelerle MuJoCo 3.17 statik oturuş doğrulaması (`maxTilt < 2°`).
   * **Gerçek `ST3215` Tork & Voltaj (`2.94 Nm`, `12V → 10V` BAM):** Düz yürüyüş, pivot ve basamak tırmanışında `stall` olmadan tork rezervi ölçümü.
   * **Sürtünme, Zıplama & Darbe:** Yanal darbe itmesi + basamak inişinde sekme/kayma kararlılık testi.
   * **Dinamik Self-Collision (`mesh` collider):** Tüm eklem limit taramalarında `0` bacak-bacak ve bacak-gövde çarpışması.
4. **Otomatik Regresyon Testleri:** `tests/test_cad_modular.py` + `pytest -q` + `cad.export_web_skin` + `verify_cad_physics.mjs` + `verify_reload_stability.mjs` + `npm --prefix apps/web_demo run build` sıfır hata.
