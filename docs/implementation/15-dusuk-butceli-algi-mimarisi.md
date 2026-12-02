# 📑 FAZ 15: DÜŞÜK BÜTÇELİ "GÖZ" MİMARİSİ — ToF Derinlik + 2.5D Kot Haritası + Algılı Lokomosyon

**Tarih:** 8 Kasım 2026
**Durum:** Öneri / tasarım (henüz kod yazılmadı)
**Kısıtlar:** Bütçe sınırlı, robot 3.4 kg, SBC = Raspberry Pi 5 (Jetson yok), %100 PPO (DAgger yok), sim ↔ web ↔ gerçek donanım paritesi şart.

---

## 1. Şu Anki Durumun Dürüst Teşhisi

Şu anki "LiDAR" gerçek bir sensör modeli değil:

| Özellik | Şu anki durum (`main.ts` → `renderer.getLidarIntersections`) | Sorun |
| :--- | :--- | :--- |
| Kaynak | Three.js görsel mesh'ine raycast | Fizik motoru değil, görsel sahne. Python eğitiminde aynısı yok |
| Geometri | 16 ışın, 160° yatay **düz düzlem**, 3 m | Yere bakmıyor → çukur, basamak, aşağı iniş **görünmüyor** |
| Gürültü | Yok (milimetrik, gecikmesiz) | Gerçek hiçbir sensör böyle değil |
| Kullanım | Sadece `policy_vision` (yön seçimi) | Bacak beyni (`walk` / `climb`) önünü **hiç bilmiyor** |
| Donanım karşılığı | BOM'da tanımlı değil | Gerçek robotta çalıştıracak bir şey yok |

Sonuç: Robotun bacakları %100 kör (proprioceptive). Bu enkaz için literatürde geçerli bir başlangıç (Lee 2020), ama 12+ cm basamak, çukur ve merdivende kör politika ancak çarpıp hissederek ilerleyebilir. Algılı politikalar burada belirgin şekilde daha iyi (Miki 2022, Agarwal 2022).

---

## 2. Literatür Taraması — Ne Alıyoruz, Ne Almıyoruz

| Çalışma | Sensör / Donanım | Bizim için alınacak fikir | Almayacağımız şey |
| :--- | :--- | :--- | :--- |
| **Lee et al., Science Robotics 2020** — *Learning Quadrupedal Locomotion over Challenging Terrain* | Sadece propriosepsiyon | Kör taban politika = **güvenlik yedeği**. Sensör körleşince buna düşülecek | — |
| **Miki et al., Science Robotics 2022** — *Learning Robust Perceptive Locomotion in the Wild* | LiDAR/derinlik → kot haritası + propriosepsiyon | ⭐ **Belief encoder + kapı (gate):** Harita güvenilmezse (toz, yansıma) politika otomatik olarak propriosepsiyona yaslanıyor. Asıl alacağımız fikir bu | Pahalı LiDAR + GPU harita |
| **Rudin et al., CoRL 2021** — *Learning to Walk in Minutes (legged_gym)* | Sim'de "scan dots" (robot etrafında ızgara kot örnekleri) | ⭐ Politikaya ham görüntü değil, **sabit ızgarada kot örnekleri** vermek. Ucuz, hızlı, sim-to-real dostu. Ayrıca **arazi grid müfredatı** | — |
| **Agarwal et al., CoRL 2022** — *Legged Locomotion in Challenging Terrains using Egocentric Vision* | Tek ucuz derinlik kamerası, düşük maliyetli A1 | Ucuz tek sensörle merdiven/basamak çıkılabileceğinin kanıtı. **Hafıza (GRU)** ile ayağın altını önceden görüp hatırlama | Teacher→student DAgger damıtma (bizim kuralımızla çelişiyor, aşağıya bakın) |
| **Cheng et al., ICRA 2024** — *Extreme Parkour* / **Zhuang et al., CoRL 2023** — *Robot Parkour Learning* | Tek ön derinlik kamerası | Derinlik gürültüsü modeli (delik, bulanıklık, gecikme) ile sim-to-real | Agresif parkur (bizim donanıma uymaz) |
| **Loquercio et al., ICRA 2023** — *Cross-Modal Supervision* | RGB kamera | Gerçek yürüyüşte ayak temaslarından **kendi kendine etiketleme**. Faz 6 için ileri fikir | Şimdilik kapsam dışı |
| **Fankhauser et al., RA-L 2018** — *Probabilistic Terrain Mapping* / **Miki et al., IROS 2022** — *elevation_mapping_cupy* | Robot-merkezli 2.5D kot haritası | ⭐ Haritayı **varyans (güven)** ile tutmak, odometri kaymasını kabul etmek | GPU sürümü (Pi 5'te gerek yok, bizim harita küçük) |
| **Kottege et al. (CSIRO Weaver hexapod)** | Hokuyo LiDAR | 6 bacaklıda adım yüksekliği eşiği (≈11 cm) ile geçilebilir/engel ayrımı | Pahalı Hokuyo |
| **Kumar et al., RSS 2021** — *RMA* | Propriosepsiyon geçmişi | Kör yedek için kısa geçmiş penceresi (sonraki iyileştirme) | — |

> [!NOTE]
> **DAgger kuralı hakkında dürüst not:** Literatürdeki algılı politikaların çoğu (Miki, Agarwal, Cheng) "öğretmen → öğrenci" damıtması kullanıyor. Bu, eski "hile" kodlarımız gibi gerçek dışı bilgi sızdırmaz; öğrenci yalnızca robotta gerçekten olan sensörü görür. Yine de kuralımıza uymak için birinci yol olarak **zaten kullandığımız Asymmetric Actor-Critic**'i öneriyorum: kritik (critic) kusursuz kot bilgisini görür, aktör (actor) yalnızca gürültülü sensör haritasını. Bu da %100 PPO. Öğrenme yavaş kalırsa damıtmayı açıp açmamaya sen karar verirsin (bkz. Bölüm 10).

---

## 3. Sensör Seçimi — Bütçe Kademeleri

> [!IMPORTANT]
> Fiyatlar yaklaşık piyasa aralıklarıdır, satıcıya göre değişir. Raspberry Pi 5 ve IMU zaten BOM'da varsayılıyor (12 numaralı doküman: "SBC + Lidar + Güç Kartı = 0.42 kg").

### Kademe A — Minimum ⭐ (önerilen başlangıç) — ≈ \$30–50
| Parça | Adet | Neden | Yaklaşık fiyat |
| :--- | :---: | :--- | :--- |
| **ST VL53L5CX** 8×8 çok bölgeli ToF (breakout) | 2 | 64 bölge × 2 = 128 derinlik ölçümü, 45°×45° görüş alanı, 8×8 modda ≈15 Hz, I²C, birkaç gram. Sim'de birebir modellemesi kolay (128 ışın) | \$15–25 / adet |
| Kablo, 3D baskı sensör yuvası | — | 30–40° aşağı eğik montaj | ~\$5 |

### Kademe B — Önerilen tam paket — Kademe A + ≈ \$40
| Parça | Neden | Yaklaşık fiyat |
| :--- | :--- | :--- |
| Raspberry Pi Camera Module 3 (Wide) | Operatör görüntüsü + insan tespiti (YOLO-nano, Pi 5 CPU'da düşük FPS) | ~\$35 |
| **HLK-LD2410** 24 GHz mmWave varlık radarı | Arama-kurtarma: hareketsiz ama nefes alan insanı birkaç metrede algılar. Toz ve karanlıktan etkilenmez | ~\$3–6 |

### Kademe C — İleride yükseltme (şimdi gerekmez)
| Parça | Ne zaman | Yaklaşık fiyat |
| :--- | :--- | :--- |
| Arducam ToF Camera (Pi, 240×180 yoğun derinlik) | 128 nokta yetmezse ara seçenek | ~\$30–40 |
| Luxonis OAK-D Lite (stereo, derinliği kendi çipinde hesaplar) | Daha uzun menzil, gün ışığı | ~\$150 |
| MLX90640 32×24 termal | Karanlık/dumanda insan tespiti | ~\$50–70 |
| LD06 / LD19 2D LiDAR | Global harita / SLAM gerekirse | ~\$70–100 |

**Jetson'a gerek yok:** 128 noktalık harita ve küçük MLP, Pi 5 CPU'da rahatça 50 Hz döner. Bu tek başına ≈\$250+ tasarruf.

### Montaj Geometrisi (hesaplandı)
Sensör gövdede yerden ≈0.22 m yükseklikte, merkez ekseni 35° aşağı eğik, dikey yarı-açı 22.5°:

$$d_{\text{yakın}} = \frac{0.22}{\tan(57.5^\circ)} \approx 0.14\text{ m}, \qquad d_{\text{uzak}} = \frac{0.22}{\tan(12.5^\circ)} \approx 0.99\text{ m}$$

Yani zeminde **0.14 m – 1.0 m** önü görür. İki sensör ±20° yaw ile yan yana takılırsa yanal kapsama ≈ ±0.45 m olur. 0.3 m/s hızda bu ≈3 saniyelik ileri görüş demek. Hexapod için fazlasıyla yeterli.

---

## 4. Genel Mimari

```mermaid
flowchart LR
    subgraph S["Sensörler (≈ $30–90)"]
        T1["ToF-L 8x8"]
        T2["ToF-R 8x8"]
        IMU["IMU"]
        SV["18 Servo: konum / yük / akım"]
        CAM["Kamera (B)"]
        RAD["mmWave LD2410 (B)"]
    end

    T1 --> SF["Kendi bacağını filtrele (FK maskesi)"]
    T2 --> SF
    IMU --> ODO["Bacak + IMU odometrisi"]
    SV --> ODO
    SV --> FC["Ayak temas kotları"]

    SF --> EM["Robot-merkezli 2.5D Kot Haritası 1.2 x 0.8 m, 5 cm hücre, varyanslı"]
    ODO --> EM
    FC --> EM

    EM --> HS["Kot örnekleri 9x7 + güven maskesi"]
    HS --> GATE["Güven kapısı (Miki 2022)"]
    GATE --> POL["Algılı Lokomosyon PPO (walk / climb)"]
    SV --> POL
    IMU --> POL

    EM --> CM["Geçilebilirlik maliyet haritası"]
    CM --> PL["A* + Pure Pursuit"]
    PL -->|"vx, vy, wz"| POL

    CAM --> DET["İnsan tespiti YOLO-nano"]
    RAD --> DET
    DET --> OP["Operatör / hedef noktası"]
    OP --> PL
```

### 4.1. Katmanlar

1. **Sürücü + kendi bacağını filtreleme:** ToF ışınları robotun kendi bacaklarına çarpar (gerçekte de öyle). İleri kinematikle bacak kapsülleri hesaplanır, bu ışınlar atılır. Bu filtre sim'de de aynı şekilde uygulanır.
2. **Robot-merkezli 2.5D kot haritası** (Fankhauser 2018'in sadeleştirilmiş hali):
   - Izgara: x ∈ [−0.2, 1.0] m, y ∈ [−0.4, 0.4] m, 5 cm hücre → 24×16 = 384 hücre.
   - Her hücre: `(yükseklik, varyans, son_güncelleme_zamanı)`. Yeni ölçüm Kalman benzeri füzyonla eklenir. Eski hücrelerin varyansı zamanla büyür.
   - **Hafıza:** Robot ilerledikçe harita odometriyle kaydırılır. Böylece sensörün göremediği **gövdenin altı ve arka bacak bölgesi** daha önce görülen veriden dolar (Agarwal 2022'deki GRU hafızasının açık/yorumlanabilir karşılığı).
   - **Ayak temasından bedava ölçüm:** Bir ayak yere bastığında FK'den ayak kotu bilinir; o hücre düşük varyansla güncellenir. Ekstra sensör maliyeti sıfır.
3. **Politika girdisi:** 9 (ileri 0.1–0.9 m) × 7 (yanal −0.3–0.3 m) = 63 kot örneği (gövdeye göre, ±0.30 m kırpılmış) + 63 güven değeri. Aktör gözlemi 69 → **195 boyut**. İstenirse 126 → 32 küçük kodlayıcı MLP.
4. **Güven kapısı:** Eğitimde rastgele bölümlerde sensör kapatılır, toz patlaması, bölge kaybı ve gecikme simüle edilir. Politika "güven düşükse haritayı yok say, ayaklarınla hisset" davranışını öğrenir. Ayrı bir kural kodu yok; davranış PPO ile öğreniliyor.
5. **Navigasyon:** Şimdiki 16 ışınlı `policy_vision` yerine **klasik A\*** (maliyet: eğim, >11 cm basamak = engel, çukur = engel) + pure pursuit. Eğitim gerektirmez, açıklanabilir, Pi 5'te milisaniyeler sürer. Kısıtlı bütçe ve güvenilirlik için RL navigasyondan daha mantıklı.
6. **Kurban tespiti (USAR):** mmWave varlık + kamera YOLO. Lokomosyondan tamamen bağımsız, sadece hedef noktası üretir.

---

## 5. Simülasyon Tarafı — Eğitimi Bozmadan Nasıl Kurarız

### 5.1. Kritik ön koşul: Arazi çeşitliliği
Şu an `BatchedHexapodRightingEnv` ve climb ortamı **sabit 10 moloz bloğu** kullanıyor. Arazi sabitse politika haritayı ezberler, sensör hiçbir katkı yapmaz ve "algılı" politika kör politikadan farksız çıkar.

`mujoco.rollout` tüm ortamlar için **tek model** paylaştığı için çözüm legged_gym (Rudin 2021) yöntemi:
- Büyük bir **hfield (yükseklik alanı)** üzerinde örneğin 8×8 adet 2×2 m'lik yama: basamak (5–16 cm), merdiven, çukur/boşluk, rastgele moloz, eğim.
- Her ortam rastgele bir yamada doğar. Zorluk müfredatı satır satır artar.
- `get_terrain_z` bu hfield dizisinden okur → kritik için **kusursuz kot**, sensör simülasyonu için hızlı ışın izleme.

### 5.2. ToF sensör modeli (ilk varsayımlar, gerçek veriyle kalibre edilecek)
| Parametre | Başlangıç değeri |
| :--- | :--- |
| Bölge sayısı / görüş alanı | 8×8, 45°×45° (sensör başına) |
| Güncelleme | 15 Hz (her 3 politika adımında bir) |
| Gecikme | 60–90 ms (rastgele) |
| Menzil | 0.02–2.0 m (iç mekan, temkinli) |
| Gürültü | σ = 0.01 m + 0.03·d |
| Bölge kaybı | %5–10 (rastgele), toz bölümlerinde %40'a kadar |
| Aykırı değer | %1 olasılıkla rastgele kısa ölçüm (çoklu yansıma) |
| Montaj hatası | ±2° eğim, ±1 cm konum (domain randomization) |

### 5.3. Işın izleme performansı
- **Seçenek 1 (önerilen):** hfield üzerinde vektörize numpy ışın yürütme (ray-marching). 512 ortam × 128 ışın, 15 Hz'de çalışır, eğitim hızını çok düşürmez.
- **Seçenek 2 (parite doğrulaması):** MJCF'e 128 `site` + `rangefinder` sensörü eklemek. `rollout` C++ içinde hesaplar ve bacak çarpmalarını da gerçekçi yakalar. Ama her fizik alt adımında (200 Hz) çalıştığı için maliyetli olabilir; **önce ölçülmeli**.
- Küçük bir parite testi: aynı durumda Seçenek 1 ile Seçenek 2'nin mesafe farkı < 1 cm olmalı.

### 5.4. Eğitim düzeni (%100 PPO)
- **Aktör:** 69 propriosepsiyon + 126 gürültülü harita (Pi 5'te gerçekten olan bilgi).
- **Kritik:** Aktör girdisi + kusursuz kot ızgarası + temaslar (sadece eğitimde, robota gitmez).
- Mevcut kör `climb` politikası warm-start: harita girdilerinin ağırlıkları sıfır başlatılır. Böylece politika ilk anda kör politika gibi davranır ve haritayı kademeli olarak kullanmayı öğrenir.

---

## 6. Web Demo Paritesi
- Three.js 16 ışınlı sahte LiDAR **kontrol döngüsünden çıkarılır**, yalnızca debug görselleştirmesi olarak kalabilir.
- Aynı ToF modeli TypeScript'e taşınır: MuJoCo WASM hfield/geom üzerinden aynı 128 ışın + aynı gürültü tohumu (seed).
- Görselleştirme: ToF konileri + renkli kot haritası katmanı + güven ısı haritası.
- Parite testi: aynı durum + aynı seed → Python ve TS haritası hücre bazında < 1 cm farklı olmalı.

---

## 7. Gerçek Donanım Gerçekleri ve Riskler

> [!WARNING]
> - **Gün ışığı:** ToF kızılötesi çalışır. Güneş altında menzil ciddi düşer. İç mekan/enkaz içi için uygun, açık alanda Kademe C (stereo) gerekir.
> - **Toz/duman:** Sahte yakın ölçümler üretir. Varyans + güven kapısı bunun için var. Kör yedek politika her zaman çalışır durumda kalmalı.
> - **Siyah/parlak/cam yüzeyler:** Ölçüm kaybı olur. Sim'deki bölge kaybı oranı bunu kapsamalı.
> - **Odometri kayması:** Bacak kayması haritayı kaydırır. Harita bilinçli olarak **küçük ve yerel** (1.2 m) tutuluyor. Global SLAM v1 kapsamında değil.
> - **I²C bant genişliği:** İki VL53L5CX aynı adreste başlar. Birinin adresi açılışta değiştirilmeli ya da ayrı I²C hatları kullanılmalı. 8×8 @15 Hz için hızlı mod (400 kHz–1 MHz) gerekir.

---

## 8. Uygulama Yol Haritası (Gatekeeper Kabul Kriterleriyle)

| Faz | İş | Kabul kriteri (geçmezse sonraki faza geçilmez) |
| :--- | :--- | :--- |
| **15.0** | Sahte LiDAR'ı kontrol döngüsünden çıkar, sensör spesifikasyonunu dondur | Mevcut 5/5 benchmark bozulmadan geçiyor |
| **15.1** | hfield arazi grid müfredatı (basamak, merdiven, çukur, moloz) | Kör politika kolay yamalarda ≥%80, zor yamalarda belirgin şekilde düşük (algının fark yaratacağı alan var) |
| **15.2** | ToF sensör modeli (numpy) + rangefinder parite testi | Parite farkı < 1 cm; eğitim hızı düşüşü < %30 |
| **15.3** | Robot-merkezli kot haritası + bacak odometrisi + ayak teması füzyonu | Bilinen arazide harita RMS hatası < 2 cm (gürültüsüz), < 4 cm (gürültülü) |
| **15.4** | Algılı `climb` PPO (asymmetric actor-critic, warm-start) | Yeni benchmark: **12 cm basamak + 15 cm çukur + 3 basamak merdiven** → kör politika kalıyor, algılı geçiyor |
| **15.5** | Körleşme testi (sensör kapalı / %40 toz) | Algılı politika sensörsüz modda kör politikadan **kötü değil** (güven kapısı çalışıyor) |
| **15.6** | Web parite: TS sensör + harita + görselleştirme | Python ↔ TS hücre farkı < 1 cm, `npm run build` 0 hata |
| **15.7** | Donanım: 2× VL53L5CX → Pi 5, gerçek log kaydı | Gecikme ölçüldü; gerçek gürültü profili sim modeline geri işlendi |
| **15.8** | A\* navigasyon + (B) kurban tespiti | Hedefe engel etrafından otonom varış; mmWave ile insan varlığı 2 m'de tespit |

---

## 9. Neden Bu Mimari?
- **Ucuz:** Çekirdek algı ≈\$30–50, Jetson'a gerek yok.
- **Sim-to-real dostu:** Ham görüntü yerine 63 kot örneği → sim ile gerçek arasındaki görsel fark sorunu (renk, doku, ışık) baştan yok.
- **Güvenli:** Sensör ölürse robot kör politikaya düşer; bugünkü yetenekler kaybolmaz.
- **Yorumlanabilir:** Kot haritası ekranda görülür, hata ayıklaması kolay.
- **Kuralımıza uygun:** %100 PPO, sahte bilgi yok; aktör yalnızca robotta gerçekten olan sensörü görür.

---

## 10. Senin Kararını Bekleyen Noktalar
1. **Bütçe kademesi:** A (yalnızca 2× ToF) mı, B (+kamera +mmWave) mi?
2. **Damıtma kuralı:** Asymmetric PPO yavaş öğrenirse öğretmen→öğrenci damıtmaya izin var mı, yoksa kesinlikle yalnızca PPO mu?
3. **Navigasyon:** Klasik A\* (önerilen) mi, yoksa RL navigasyonu kot haritasıyla yeniden mi eğitelim?
4. **Başlangıç:** Faz 15.0 + 15.1'den (arazi grid müfredatı) başlayalım mı? Algının işe yaradığını kanıtlamanın ön koşulu bu.

