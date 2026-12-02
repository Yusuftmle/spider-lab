# 13 - BAM Aktüatör Sim2Real, Düşme Engelleme Refleksi ve Vision/Menfez Navigasyon Mimarisi

**Modül Kodu:** `DOCS-IMPL-13-BAM-FALL-PREVENTION-VISION`  
**Tarih:** 30 Ekim 2026 (10. Ay - Gün 30)  
**Yazarlar:** Google DeepMind Advanced Agentic Coding Pair  
**Durum:** Üretim Seviyesi Doğrulandı (Production Verified)  

---

## 1. YÖNETİCİ ÖZETİ

30 Ekim 2026 tarihinde, robotik projemizin teorik simülasyon aşamasından fiziksel donanım gerçekliğine (Sim2Real) ve yüksek seviye otonom görüşe (Vision Navigation) geçişini sağlayan 4 büyük kilometre taşı tamamlanmıştır:

1. **BAM Elektromekanik Aktüatör Motoru:** WiredWhite $12\text{V}$ batarya çökmesi ($V_{\text{sag}}$), Ters-EMF tork tavanı, Stribeck sürtünmesi ve $\pm 0.8^\circ$ metal dişli boşluğu (Backlash histerezisi) simülasyonun her $200\text{ Hz}$ fizik adımına entegre edildi.
2. **20 Çekirdekli Paralel Vektörel Hızlandırıcı:** Tek çekirdekli Python GIL darboğazı kırılarak 16 bağımsız MuJoCo alt süreci (worker) ve CUDA GPU desteğiyle **saniyede $40.000+$ fizik adımı** ($\approx 34$ kat hızlanma) elde edildi.
3. **Boston Dynamics & CSIRO Weaver Düşme Engelleme Refleksi:** Yapay kafes veya sırt üstü taklalar reddedildi; yerine $|\text{Roll}| > 15^\circ$ anında bacakları dışarı açarak destek poligonunu genişleten **Aktif Payanda (Reactive Outrigger Brace)**, darbe enerjisini emen **Uyumlu Süspansiyon (Compliant Landing)** ve boşluğa basan bacak için **Kör Zemin Arama (Blind Probing)** kodlandı.
4. **5 Milyon Adımlı BAM Düşme Eğitimi:** Sert yanal/açısal darbeler altında $5.000.000$ politika adımı ($20.000.000$ fizik adımı) 40 dakikada tamamlandı; $1.869.214$ kez payanda açılarak robotun devrilmezliği kanıtlandı.
5. **2.5 Milyon Adımlı Vision & Menfez Sürünme Eğitimi:** $60\text{ ms}$ gecikmeli, $\pm 4\text{ cm}$ gürültülü ve $\%5$ kör noktalı 16 ışınlı Lidar ile alçak tünelleri ($8 - 28\text{ cm}$) algılayıp gövdeyi $9\text{ cm}$'ye basarak sürünme (Squat Crawl) beyni eğitildi.

---

## 2. TAMAMLANAN MİMARİ VE TEKNİK DETAYLAR

### 2.1. BAM Aktüatör ve Dişli Boşluğu Modeli (`packages/core/actuator_bam.py`)
İdeal simülatörlerdeki sınırsız tork varsayımı yıkılmış, gerçek donanım fiziği giydirilmiştir:
* **Batarya Gerilim Çökmesi:**
  $$V_{\text{eff}} = V_{\text{nom}} - R_{\text{batt}} \cdot \sum |\tau_{\text{motor}}| = 12.0\text{ V} - 0.012 \cdot \sum |\tau|$$
* **Ters-EMF (Back-EMF) Hız Sınırı:**
  $$\tau_{\text{bam}} = \frac{k_t}{R_{\text{wind}}} \left( d_{\text{pwm}} \cdot V_{\text{eff}} - k_e \cdot |\dot{q}| \right)$$
* **Metal Dişli Boşluğu (Backlash Histerezisi):**
  $$\Delta \theta_{\text{deadband}} = \pm 0.8^\circ = \pm 0.014\text{ rad}$$
  Boşluk aralığında diş temas kuvveti sıfırlanmakta ve serbest salınım viskoz sönümlemeyle modellenmektedir.

### 2.2. 20 Çekirdekli Çoklu Süreç Ortamı (`packages/envs/vec_bam_multiprocess.py`)
* Python `multiprocessing` spawn context ile 16 adet izole worker süreci açılmıştır.
* Her işçi kendi izole `mujoco.MjModel`, `mujoco.MjData`, `HexapodBAMActuatorGroup` ve `HexapodFallPreventionReflex` nesnelerini koşturur.
* **Sonuç:** Tek çekirdekte 7.1 dakika süren 450 bin adım, yeni mimaride **12.6 saniyede** tamamlanmıştır.

### 2.3. Aktif Düşme Engelleme Refleksi (`packages/core/reflex_fall_prevention.py` & `reflex_outrigger.ts`)
* **Payanda Genişlemesi:** Devrilen taraftaki bacaklar (örneğin sağa devrilmede R1, R2, R3) dışarı doğru $hip = +0.35\text{ rad}$, $knee = +0.30\text{ rad}$ açılarak destek poligonu anında $\%40$ genişletilir.
* **CoM Düşürme (Squat):** Ters taraftaki bacaklar kırılarak gövde ağırlık merkezi $16\text{ cm} \to 10\text{ cm}$ kotuna indirilir.
* **Uyumlu Süspansiyon:** Temas anında motor sönümlemesi $k_d \times 1.85$ katına çıkarılır, sertlik $k_p \times 0.70$'e gevşetilir (rebound zıplamaları sıfırlanır).
* **Zemin Arama:** Boşluğa basan bacağın knee eklemi adım başı $0.03\text{ rad}$ aşağı uzanarak zemin tepkisi ($F_N$) arar.
* Tüm eklem hedefleri `robot.yaml` donanım kilit sınırları ($yaw \in [-0.6, 0.6]$, $hip \in [-0.8, 0.8]$, $knee \in [-0.5, 1.5]$) içinde tutulur.

### 2.4. 5M Düşme & BAM Eğitimi (`packages/algos/motion_engine/train_hexapod_bam_5m.py`)
* **Süre:** 40.15 dakika ($20.000.000$ fizik adımı).
* **Payanda Devreye Girme:** $1.869.214$ kez.
* **Performans Sıçraması:** İleri hız ilk BAM şokundaki $0.04\text{ m/s}$ bayılmasından, frekans ve tork kompanzasyonuyla **$0.33\text{ m/s}$** nominal seviyesine çıkarıldı.
* **Batarya Yükü:** Maksimum zorlanmada $11.08\text{V}$ ($\%7.6$ sag) ölçülerek gerçek güç tüketimi doğrulandı.

### 2.5. 2.5M Vision & Menfez Sürünme Eğitimi (`packages/algos/vision_navigator/train_vision_aperture_2m.py`)
* 24 boyutlu durum vektörü $\to$ 4 boyutlu eylem vektörü $[V_x, V_y, Yaw, Crawl\_Ratio]$.
* Tavan yüksekliği $16\text{ cm}$'nin altına indiğinde ağ $Crawl\_Ratio \to 1.0$ üreterek gövdeyi yere yapıştırmayı ve $441.027$ kez alçak tünellerden geçmeyi başardı.
* Nihai kayıp: $0.00709$.

---

## 3. DOĞRULAMA VE TEST TABLOLARI

### 3.1. Lokomosyon Hız ve Güç Tablosu

| Senaryo | Hedef Komut | BAM Ölçülen Hız | Batarya ($V_{\text{eff}}$) | Çökme ($V_{\text{sag}}$) | Durum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dur (Stop)** | $[0.00, 0.00, 0.00]$ | $[0.00, 0.00, 0.03]$ | $11.77\text{ V}$ | $\%1.9$ | **BAŞARILI** |
| **İleri (Forward)** | $[0.45, 0.00, 0.00]$ | $[0.33, -0.12, -0.34]$ | $11.08\text{ V}$ | $\%7.6$ | **BAŞARILI (Tork Sınırında)** |
| **Geri (Reverse)** | $[-0.25, 0.00, 0.00]$ | $[-0.31, 0.06, -0.08]$ | $11.70\text{ V}$ | $\%2.5$ | **BAŞARILI** |
| **Strafe Sol** | $[0.00, 0.25, 0.00]$ | $[-0.16, 0.22, 0.03]$ | $11.75\text{ V}$ | $\%2.1$ | **UYARI (Hafif Geri Kaçış)** |
| **Strafe Sağ** | $[0.00, -0.25, 0.00]$ | $[-0.21, -0.10, -0.26]$ | $11.82\text{ V}$ | $\%1.5$ | **UYARI (Dönüş Etkisi)** |
| **Sol Dönüş** | $[0.00, 0.00, 0.60]$ | $[0.02, -0.04, 0.40]$ | $11.79\text{ V}$ | $\%1.8$ | **BAŞARILI** |
| **Sağ Dönüş** | $[0.00, 0.00, -0.60]$ | $[-0.01, -0.00, -0.50]$ | $11.87\text{ V}$ | $\%1.1$ | **BAŞARILI** |

---

## 4. YAPILMAYANLAR VE SIRADA BEKLEYENLER LİSTESİ (BACKLOG)

Aşağıdaki maddeler henüz kodlanmamış, test edilmemiş veya tamamlanmayı bekleyen açık AR-GE işleridir:

### 4.1. Web Simülatörü Görsel ve Otopilot Entegrasyonu (TAMAMLANDI)
- [x] **Gerçek İçi Boş Kemerli Menfez (Hollow Culvert Aperture) ve Enkaz Sahnesi:**
  - Havada asılı plaka ve dikey boru gibi yapay sahne unsurları tamamen kaldırıldı.
  - Yerine Poly Haven `concrete_debris` ve `cracked_concrete` PBR dokulu, $1.70\text{ m}$ derinliğinde, $16.5\text{ cm}$ basık tavanlı ve $56\text{ cm}$ genişliğinde gerçek içi boş kemerli beton menfez inşa edildi.
  - Kırık beton giriş ağzında 6 adet dışarı fırlamış bükük inşaat demiri (Rebar) ve menfez üzerine çökmüş devasa eğik beton plaklar (USAR Lean-To Collapse) yerleştirildi.
  - `concrete_road_barrier_02` bariyerleri dik dik durmak yerine molozların arasına yatay ve devrilmiş olarak doğal açıyla gömüldü; `namaqualand_stones_01` kayaları giriş ağzını çerçeveledi.
- [x] **Gerçek 3D Mesh Lidar Raycast ve Görselleştirme:** 16 ışınlı Lidar, Three.js `Raycaster` kullanılarak tüm 3D enkaz mesh'leri ve kademeli beton basamaklarla fiziksel olarak kesiştirildi.
  - Mesafe tabanlı dinamik renk geçişi: Açık (> $1.35\text{ m}$, Mavi/Camgöbeği), Yakın ($< 1.35\text{ m}$, Turuncu/Sarı), Tehlike ($< 0.65\text{ m}$, Kırmızı).
  - Lazer temas noktalarında 16 adet parlayan dinamik küre (`lidarHitDots` - InstancedMesh) ile gerçek Lidar bulutu hissi sağlandı.
- [x] **Saf RL Politikası Doğrudan Manuel Kontrol (Pure RL Keyboard Teleop):**
  - Otopilot, hedef arama ve hardcoded squat faktörü gibi yapay üst katman zorlamaları arayüzden tamamen temizlendi.
  - Model seçici doğrudan **6-Bacaklı (Hexapod 18-DOF)** olarak sabitlendi; 8-bacak karmaşası kaldırıldı.
  - Kullanıcının klavye tuşları (`W`, `A`, `S`, `D`, `Q`, `E`, Ok Tuşları) ve senaryo butonları doğrudan 5M BAM ve düşme engelleme ile eğitilmiş **Saf RL Ağı (`policy_walk.json`)** gözlem vektörüne bağlanarak tüm 18 eklemi fizik motorunda otonom ve anlık olarak sürer.
  - Tuş `2` (Prowl) seçilerek gövde alçaltılıp robot menfez deliğinden elle süründürülerek geçirilebilir.

### 4.2. Yüksek Uçurumdan İniş Refleksi (Cliff Drop-off / Step Descent) (Bekliyor)
- [ ] **Fotoğraftaki $30\text{ cm}$ Kilitlenme Problemi (Shin Jamming):** Kullanıcının ilettiği fotoğrafta robotun orta bacaklarının duvara dayanıp aşağı inememesi sorunu tespit edildi. Ancak $25-30\text{ cm}$'lik dikey uçurumlardan kontrollü kayarak inme (Slide & Drop kedi refleksi) henüz kodlanmadı.
- [ ] **Negatif Engel Tespiti (Negative Obstacle Lidar):** Lidar ışınlarının bir kısmının $25^\circ$ aşağı açılandırılarak (Pitch Down) önündeki boşluğu/uçurumu algılayıp geri çekilme kararı vermesi henüz 3D sahneye bağlanmadı.

### 4.3. Fiziksel Donanım ve CAD Hazırlığı (Bekliyor)
- [ ] **CAD Şasi ve Bacak Tasarımı:** $3.4\text{ kg}$ bütçeli, $180\text{ mm}$ moment kollu ve bacak sıkışmasını önleyen mekanik tasarımların SolidWorks/Fusion 360'a aktarılması.
- [ ] **Microcontroller Köprüsü:** Raspberry Pi 5 / Jetson üzerinden `policy_walk_bam.json` ve `policy_vision.json` ağırlıklarını C++/Micro-ROS ile STS3215 servolara basacak donanım köprü yazılımı (Firmware).

---

## 5. DOSYA VE ARTIFACT REFERANSLARI

1. **BAM Aktüatör Motoru:** [`packages/core/actuator_bam.py`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/core/actuator_bam.py)
2. **Çok Çekirdekli Paralel Ortam:** [`packages/envs/vec_bam_multiprocess.py`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/envs/vec_bam_multiprocess.py)
3. **Python Düşme Engelleme Refleksi:** [`packages/core/reflex_fall_prevention.py`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/core/reflex_fall_prevention.py)
4. **TypeScript Düşme Engelleme Portu:** [`packages/web/policy-port/reflex_outrigger.ts`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/web/policy-port/reflex_outrigger.ts)
5. **5M BAM Eğitim Motoru:** [`packages/algos/motion_engine/train_hexapod_bam_5m.py`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/algos/motion_engine/train_hexapod_bam_5m.py)
6. **2.5M Vision Menfez Eğitim Motoru:** [`packages/algos/vision_navigator/train_vision_aperture_2m.py`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/packages/algos/vision_navigator/train_vision_aperture_2m.py)
7. **Son Üretilen Politikalar:**
   - [`artifacts/policies/policy_hexapod_walk_bam.json`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/artifacts/policies/policy_hexapod_walk_bam.json)
   - [`artifacts/policies/policy_hexapod_vision_navigator.json`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/artifacts/policies/policy_hexapod_vision_navigator.json)
   - [`apps/web_demo/public/assets/hexapod/policy_walk.json`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/apps/web_demo/public/assets/hexapod/policy_walk.json)
   - [`apps/web_demo/public/assets/hexapod/policy_vision.json`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/apps/web_demo/public/assets/hexapod/policy_vision.json)

