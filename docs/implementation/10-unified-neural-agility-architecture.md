# 10. Bütünleşik Nöral Çeviklik Beyni Mimarisi
**Doküman ID:** `IMPL-DOC-010`  
**Kapsam:** Çoklu Yetenek Yöneticisi (Multi-Skill Switcher), Hiyerarşik Görsel Parkur Koordinasyonu ve Sıfır Gecikmeli Web Yürütücü

---

## 1. Mimari Vizyon: Monolitik Ağ Yerine Modüler Beyin

Tüm yetenekleri (yürüyüş, yan adımlama, tırmanma, zıplama, engelden kaçış) tek bir devasa yapay zeka ağına yüklemeye çalışmak literatürde felaketle sonuçlanır (Catastrophic Forgetting - model yeni bir şey öğrenirken eskisini bozar).

Bunun yerine endüstri standardı (**Microduck & ETH Zurich ANYmal Parkour**) hiyerarşik bir **MoE (Mixture of Experts / Çoklu Uzman Beyin)** yaklaşımı kullanır:

```
                                [ KULLANICI / OTONOM GÖREV ]
                                (Hedef Koordinat / Klavye / Parkur)
                                             │
                                             ▼
                        ┌──────────────────────────────────────────┐
                        │       YÜKSEK SEVİYE PARKUR PİLOTU        │
                        │       (Vision Navigator / 10-20 Hz)      │
                        │  - 16-Işın Lidar & Derinlik Algılama     │
                        │  - Hedef Açı Hatası ve Engel Uzaklığı    │
                        │  - Çıktı: [Vx, Vy, Yaw, Mod Seçimi]      │
                        └────────────────────┬─────────────────────┘
                                             │
                                             ▼
                        ┌──────────────────────────────────────────┐
                        │      YETENEK YÖNETİCİSİ (Skill Arbiter)  │
                        │  - Hangi motor programı aktif?           │
                        │  - Pürüzsüz Geçiş İnterpolasyonu         │
                        └───────┬──────────────────────────┬───────┘
                                │                          │
          ┌─────────────────────┴───────┐   ┌──────────────┴──────────────────┐
          ▼                             ▼   ▼                                 ▼
   [ Skill 1: Walk ]             [ Skill 2: Strafe ]  [ Skill 3: Jump ]  [ Skill 4: Recover ]
   (Tetrapod Koşu)               (Laterigrade Yan)    (Hidrolik Zıplama) (Düşüşten Kalkış)
          │                             │                    │                 │
          └─────────────────────────────┼────────────────────┴─────────────────┘
                                        │
                                        ▼  (24 Eklem Hedef Açısı q_target)
                        ┌──────────────────────────────────────────┐
                        │        REFLEKS & PD MOTOR KATMANI        │
                        │        (MuJoCo Physics / 50-200 Hz)      │
                        │  - Asimetrik Tork Sınırlama              │
                        │  - Ayak Darbe Sönümleme                  │
                        └──────────────────────────────────────────┘
```

---

## 2. Pürüzsüz Yetenek Geçişi (Smooth Skill Blending)

Bir yetenekten diğerine (örneğin Yürüyüşten Yan Adımlamaya veya Tehdit Duruşuna) geçerken motorlarda mekanik şok ve titreme oluşmasını engellemek için Cosine S-Curve interpolasyonu uygulanır:

$$\alpha(t) = \frac{1 - \cos(\pi \cdot \tau)}{2}, \quad \tau = \frac{t - t_{\text{switch}}}{T_{\text{blend}}}$$
$$q_{\text{target}}(t) = (1 - \alpha(t)) \cdot q_{\text{skill\_old}} + \alpha(t) \cdot q_{\text{skill\_new}}$$

Geçiş süresi $T_{\text{blend}} \approx 100\text{ ms}$ (yaklaşık 5 fizik adımı) olarak ayarlandığında, robot hiç sendelemeden yürüyüş stilini anında dönüştürür.

---

## 3. Web Tabanlı Yürütücü (JSON-MLP / Web Worker Execution)

Eğitilen tüm modeller ADR-0001 sözleşmesine uygun olarak tek tip hafif JSON artifact (`.json`) formatında dışa aktarılır:
- Sıfır harici C++/Python kütüphane bağımlılığı.
- Web Worker içinde ayrı thread'de çalıştırılarak ana UI render hızını (60 - 120 FPS) asla yavaşlatmaz.
- SIMD Float32Array matris çarpımlarıyla çıkarım gecikmesi (inference latency) **$< 0.15\text{ ms}$** seviyesindedir.

---

## 4. 10 Dokümanlık Uygulama Yol Haritası Özeti

| No | Doküman | Ana Hedef | Çıktı / Modül |
| :--- | :--- | :--- | :--- |
| **01** | `01-spider-anatomy-hydraulic-biomechanics.md` | Biyolojik kütle ve hidrolik açıcı modeli | Güncellenmiş `model.xml` |
| **02** | `02-forward-locomotion-tetrapod-metachronal.md` | 4-4 Tetrapod ve Metakronal dalga yürüyüşü | Eliptik CPG Yürüyüş Uzmanı |
| **03** | `03-lateral-sideways-locomotion-thomisidae.md` | Yengeç örümceği yan yürüyüşü (Strafe) | Omnidirectional Hız Ayrıştırıcı |
| **04** | `04-agility-yaw-zero-radius-turning.md` | Sıfır yarıçaplı yerinde dönüş | Diferansiyel Adımlama Motoru |
| **05** | `05-terrain-adaptation-suspension-kinematics.md` | Engebeli arazi ve merdiven adaptasyonu | Sanal Empedans Süspansiyonu |
| **06** | `06-dynamic-jumping-salticidae-propulsion.md` | Salticidae hidrolik mancınık sıçraması | Patlayıcı Zıplama Yeteneği |
| **07** | `07-vertical-climbing-wall-adhesion-scopulae.md` | Scopula mikro-yapışması ve dikey tırmanış | Duvar Temas Kısıtlayıcısı |
| **08** | `08-high-scale-rl-training-pipeline-10m.md` | 10M+ adım GPU vektörize eğitim hattı | Isaac Gym / GPU RL Scripti |
| **09** | `09-whole-body-reflexes-push-recovery-righting.md` | İtme kurtarma ve ters düşüşten doğrulma | Acil Durum Refleks Kontrolörü |
| **10** | `10-unified-neural-agility-architecture.md` | Hiyerarşik MoE beyni ve web entegrasyonu | Tam Entegre Web Simülatörü |
