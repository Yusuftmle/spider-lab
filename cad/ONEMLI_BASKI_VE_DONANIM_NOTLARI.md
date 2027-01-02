# CAD Üretim, Filament, DfAM ve Donanım Tedarik Notları (ÖNEMLİ REFERANS)

> **Bu dosya `cad/` içindeki tüm tasarım kararlarının kalıcı mühendislik belleğidir.** Baskıya girmeden, yeni parça eklemeden veya sipariş vermeden önce mutlaka bu kurallar esas alınır.

---

## 1. Filament Seçimi ve Yazıcı Ayarları (Ekonomik & Sorunsuz Reçete)

### 🏆 Önerilen Standart 2'li Reçete
1. **Ana Gövde, Üst Kapak, Kızak ve Bacaklar → Karbonsuz Düz `PETG` (`Sunlu / Porima / eSUN`, 1 kg):**
   * Robotun toplam baskı kütlesi ~`480–520 g` olduğundan tek `1 kg` rulo rahatlıkla yeter (TR fiyatı ~`500–900 TL`).
   * **Neden `PLA / PLA+` YASAK?** `PLA` ~`55–60 °C` altında yumuşar ve sürekli vida basıncı altında **sünme (*creep*)** yapar. `STS3215` servolar yük altında `55–70 °C`'ye çıktığından PLA eklem yuvaları zamanla salar. *(PLA yalnızca 25 dakikalık `00_TEST_COUPON` ön denemesinde kullanılabilir.)*
   * **Neden Üst Kapak (`04_CH_TOP_LID`) Asla `PETG-CF` Basılmamalı?** Karbon lifler **2.4 GHz Wi-Fi / BLE sinyalini zayıflatır (*Faraday kafesi*)** ve karbon tozu iletkendir (çıplak `ESP32-S3` lehim bacaklarına kısa devre riski oluşturur). Ayrıca `PETG-CF` (`~900–1.550 TL`) **sertleştirilmiş çelik nozul** gerektirir (pirinç nozulu 1 makarada aşındırır).
   * **Neden `ASA / ABS` Başlangıçta Zorunlu Değil?** Dış ortam / UV için harika olsa da açık yazıcılarda köşe kalkması (*warping*) ve koku/gaz yapar; kapalı kabin şartı vardır.
2. **Ayak Uçları & Alt Kızaklar → `TPU 95A` (`~45–60 g` ihtiyaç):**
   * Sadece `13_FOOT_TPU_CLAW` (`×6`) ve `05_SKID_RAILS` (`×2`) içindir. Tam makara almak istenmezse bu STL'ler dışarıdan küçük gramajla bastırılabilir (geçici testte PETG ayak + kaydırmaz kauçuk makaron da çalışır; top ayak kullanılmaz).

### ⚙️ 3D Baskıcıya Verilecek Altın Dilimleyici (*Slicer*) Ayarları
* **Nozul / Katman:** `0.4 mm` standart pirinç nozul (`wall_mm = 2.4 / 3.2 mm` nozulun tam katı!), `0.20 mm` katman yüksekliği
* **Duvar Sayısı:** **`4–5 duvar` (Perimeters)** — robotikte dayanımı iç dolgu değil duvar sayısı belirler
* **İç Dolgu:** **`%35–40 Gyroid` veya `3D Honeycomb`** *(Grid dolgu seçilmez)*
* **Fan (Soğutma):** PETG için düşük **`%20–40`** *(katmanların birbirine güçlü kaynaması için)*
* **Destek (Support):** **KAPALI** (`Print` klasöründeki her STL `Z_min = 0.0` düz sırtına yatırılmıştır).

---

## 2. Hayat Kurtaran Robotik DfAM Kuralları (CAD içine Gömülü)

1. **Çift Kesme (*Double Shear*) + `Passive_Horn_01`:** Her döner eklem iki yan duvardan kavranır; karşı duvarlarda `Passive_Horn_01.step` (`Ø20.4 × 3.3 mm` cep) + `M3` merkez vidası ve sıkma altında plastiği ezmeyen tam boy sert omuzlar bulunur.
2. **Z-Ekseni Plastik Pim Yasağı:** Katman arası çekmeye dayanamayıp kırılan dikey `+Z` plastik pimler kullanılmaz; yerine geniş **`45°` trapez kilit dişi + `M3` cıvata ekseni** uygulanır.
3. **Fil Ayağı (*Elephant's Foot*) Pahı:** Tüm `Z = 0` temas tabanlarında **`0.45 mm × 45°` pah** vardır (yuvarlak *fillet* kullanılmaz); baskı kırlangıçları kazımadan geçer.
4. **Yatay Deliklerde `45°` Damla (*Teardrop*):** Baskı tablasına paralel açılan deliklerin üstü sarkıp ovalleşmesin diye tepe açısı `45°` damla profillidir.
5. **Hibrit `M3` Somun + Pirinç Insert Bağlantısı (havya gerekir!):**
   * **DIN 934 `M3` Altıgen Somun Cebi (`52×`):** Düz kenarlar arası **`5.80 mm`** (`5.50 mm + 0.30 mm` FDM büzülme payı) × `2.70 mm` derinlik (bacak ve `6×` ayak ucu somunu dahil).
   * **Pirinç Heat-Set Insert (`29×` — havya gerekir):** Gövde (`4× M3` üst kapak, `12× M2.5` yaw, `4× M2.5` kızak), vizör (`2× M2.5`), kızak rafı (`3× M2.5`) ve `Waveshare` (`4× M2.5`) yuvalarında **`Ø4.20 × 5.50 mm`** (`M3×5×4`) ve **`Ø3.50 mm`** (`M2.5×4×3.5`) pirinç burç kullanılır.
   * Tüm burç çevre duvarları **`>= 2.4 mm`**.
6. **Isı, Kısa Devre, Sıfırlama & Acil Kapatma:**
   * `STS3215` yuvalarında **soğutma hava yarıkları**.
   * Alt `3S LiPo` ile üst `ESP32-S3` pinleri arasında tam kapalı plastik **yalıtım tablası (`03_BRAIN_SLED`)**.
   * Kapak açmadan yazılım atmak için yan/arka **`USB-C` erişim penceresi** ve ters düşmede tek hamlelik **harici güç anahtarı (`19 × 13 mm` KCD1)** yuvası.
   * Horn vidalaması için her mafsalda **`0°` mekanik hizalama çentiği**.
7. **25 Dakikalık İlk Test Kuponu (`00_TEST_COUPON.stl`):** Gövdeyi basmadan önce ~`15 g` filamentle bu parçayı basıp `M3` somunu, servo cebini ve kırlangıç geçmeyi doğrulayın.

---

## 3. Datasheet Doğrulamalı Gerçek Parça Ölçüleri & 2026 TR Tedarik Notu

* **Servo (`STS3215 / ST3215`, 12V, `30 kg·cm`, 12-bit manyetik enkoder):** `45.4 × 24.8 × 39.6 mm` (horn dahil), `4× M2.5` @ `(±4.95, ±4.95 mm)` (`Ø14 mm` PCD) + merkez `M3`. Arka dual-JST soketi için min `9.5 mm` çıkış cebi gerekir; karşı `L1↔R1` ve `L3↔R3` arası `>= 25 mm` bırakılmıştır.
* **`ESP32-S3-DevKitC-1 N16R8` (`YD-ESP32-S3`):** Gerçek boy `62.74 × 25.4 mm` / klon `57.2–63 × 28 mm` → Kızak yuvası **`70.0 × 30.0 × 12.0 mm`**.
* **`Waveshare Bus Servo Adapter (A)`:** `42.0 × 33.0 × 10.0 mm` (`M2.5` delikleri `37 × 28 mm`) — `Yaw` üstü rafta.
* **`UBEC 5V 3A` (`26×21×8`), `TCA9548A` (`31×18×4`), `MPU-6050 GY-521` (`21×16×4`)**.
* **`5× VL53L8CX` (`2×` ön vizör + `2×` yan + `1×` tavan, `20×24 mm` uyumlu cep)**, **`MLX90640` (`04_CH_TOP_LID` ön alnında — `02_VISOR_POD` içinde değil!, `29×19 mm` cep)**, **`OV2640` (`02_VISOR_POD` merkez; uyarı: standart `ESP32-S3-DevKitC-1 N16R8`'de DVP soketi yoktur, `GPIO 33–37` Octal PSRAM'a ayrılıdır)**.
* **`3S 1500mAh ≥25C–35C LiPo XT60`:** `68–76 × 33–35 × 21–29 mm` → Pil cebi **`90 × 36 × 26 mm`** (`2× Velcro` pil kayışı ile sabitlenir).
* **Düzeltilmiş Bağlantı & Tamamlayıcı BOM:**
  * `M3×10`: **`4×`** (üst kapak) · `M3×40`: **`12×`** (Coxa) · `M3×45`: **`18×`** (Femur) · `M3×22`: **`12×`** (Tibia) · `M3×16`: **`6×`** (ayak ucu eksenel)
  * `DIN 934 M3` somun: **`52×`** (`6×` ayak ucu dahil) · `M2.5`: **`97×`** (`72` horn + `25` insert) · `M2`: **`12×`** (`2` ESP32, `4` UBEC, `2` IMU, `2` Mux, `2` USB-C flanş)
  * Pirinç heat-set insert: **`29×`** (`4× M3` + `25× M2.5`) · **`18× WS2812B-2020`** LED · **`1× 940 nm IR-pass` akrilik (`f1_front_glass`)** · **`1× USB-C` panel uzatma** · **`1× TPU` conta** · **`2× Velcro` pil kayışı**.

---

## 4. Elektrik, Paylaşılan UART & I²C Mimarisi

* **`Waveshare Bus Servo Adapter (A)`:** İki adet 3-pin servo çıkışı **paralel bağlı tek paylaşılan half-duplex UART hattıdır** (bağımsız `UART1` / `UART2` değildir!). `L1–L3` ve `R1–R3` aynı hatta olduğundan tüm `18` servonun ID'si benzersiz olmalıdır.
* **`I²C` Adres Haritası (`GPIO 8 SDA / GPIO 9 SCL`):**
  * **`TCA9548A (0x70)`** kanal **`0–4`** → **`5× VL53L8CX (0x29)`**
  * **`MLX90640 (0x33)`** (`04_CH_TOP_LID` ön alnı)
  * **`MPU6050 (0x68)`** (`03_BRAIN_SLED`)
  * **`OV2640 (0x30)`** (SCCB/I²C — `02_VISOR_POD` merkez; standart `DevKitC-1 N16R8`'de DVP soketi yoktur)
* **`UBEC 5V 3A` Yük Bütçesi:** `18× WS2812B-2020` LED parlaklığını **`≤ %30`** ile sınırlayın; böylece toplam 5V yükü güvenle **`< 2.0 A`** altında kalır.
* **Mekanik Yaw Limiti:** `L1/R1` içe Yaw hareketi **`-10°`** ile sınırlandırılmalıdır (`02_VISOR_POD`'a çarpmaması için).
* **Türkiye 2026 Gümrük & Alım Stratejisi:** `7 Ocak 2026` Resmî Gazete kararıyla `30 Euro` yurtdışı bireysel muafiyeti kaldırıldığından AliExpress/Çin siparişlerinde `%60` vergi + ithalat prosedürü doğar; parçaları TR içi tedarikçilerden (`Direnc.net`, `Robot Sepeti`, `Robocombo`, `Robotistan`, `Motorobit`, `f1depo`; `VL53L5CX/L8CX` için `e-komponent`, `Kompent`, `Mouser/RS TR`) almak ve önce **`3 × ST3215` + `ESP32-S3` (1 bacak testi)** ile başlayıp doğrulamadan 15 servo daha almamak önerilir.
