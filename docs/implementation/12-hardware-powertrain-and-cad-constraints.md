# 12 - Donanım Güç Aktarım Doğrulaması (BAM Powertrain) ve CAD Tasarım Kısıtları

> **Güncelleme Notu (Kasım 2026):** Aşağıdaki `3.4 kg` / `150-160 mm` bacak hesapları projenin ilk büyük şasi aşamasına ait tarihsel doğrulamadır. Aktif **Mini-Spider (`hexapod_6leg`)** + **Feetech STS3215 (`2.94 Nm`, `1.85 kg`)** gerçek CAD ölçüleri, BOM listesi ve güncel tork doğrulaması için lütfen **[`16-gercek-donanim-cad-bom-spesifikasyonu.md`](16-gercek-donanim-cad-bom-spesifikasyonu.md)** ve **[`cad/`](../../cad/)** dizinini referans alın.

**Modül Kodu:** `DOCS-IMPL-12-HARDWARE-CAD-CONSTRAINTS`  
**Tarih:** 29 Ekim 2026  
**Doğrulama Kaynağı:** WiredWhite Calcs — Multi-Legged Robot BAM Servo Actuator & Battery Voltage Sag Calculator (Yusuf Temel, 29 Ekim 2026)  
**Durum:** Resmi Donanım Spesifikasyonu (Verified SAFE)  

---

## 1. YÖNETİCİ ÖZETİ VE DOĞRULAMA DURUMU

6 bacaklı (18-DOF) Kentsel Arama-Kurtarma Hexapod'umuzun $3.4\text{ kg}$ kütle ve $180\text{ mm}$ bacak açıklığı geometrisi altındaki tork ihtiyacı, batarya gerilim çökmesi (voltage sag) ve hız altındaki net tork kapasitesi fiziksel elektromekanik denklemlerle doğrulanmıştır.

Sistem Durumu: **SAFE (Compliant Suspension & Push Recovery Ready)**  
Tork Güvenlik Marjı: **$3.20\times$ (Rezerv Kapasite)**  
Batarya Gerilim Çökmesi: **$\%1.39$ (Sıfır Reset Riski)**  

---

## 2. GİRDİ PARAMETRELERİ VE ÇALIŞMA NOKTASI

### 2.1. Yürüyüş ve Geometri
* **Bacak Sayısı ($N_{\text{legs}}$):** 6 bacak
* **Duruş Görev Faktörü (Duty Factor):** $0.50$ (Alternatif Tripod: Aynı anda ortalama 3 bacak yerde)
* **Robot Toplam Kütlesi ($m_{\text{robot}}$):** $3.4\text{ kg}$
* **Yatay Kalça-Ayak Açıklığı ($L_{\text{reach}}$):** $0.18\text{ m}$ ($180\text{ mm}$)
* **Dinamik Darbe Katsayısı ($k_{\text{dyn}}$):** $1.60$

### 2.2. Batarya ve Aktüatör (Servo Motor)
* **Nominal Batarya Gerilimi ($V_{\text{nom}}$):** $12.0\text{ V}$ (3S LiPo)
* **Tesisat Gerilim Düşüm Katsayısı ($R_{\text{batt}}$):** $0.012\text{ V/(N}\cdot\text{m)}$
* **Çıkış Mili Tork Sabiti ($k_t$):** $1.65\text{ N}\cdot\text{m/A}$
* **Motor Sargı Direnci ($R_{\text{wind}}$):** $1.05\text{ }\Omega$
* **Çıkış Mili Ters-EMF Sabiti ($k_e$):** $0.72\text{ V}\cdot\text{s/rad}$
* **Eklem Açısal Hızı ($\dot{q}$):** $4.50\text{ rad/s}$ ($\sim 258^\circ/\text{sn}$)
* **PWM Görev Komutu ($d_{\text{pwm}}$):** $0.85$ ($\%85$ güç çevrimi)

---

## 3. ELEKTROMEKANİK HESAPLAMA SONUÇLARI

| Metrik | Formül / Yöntem | Hesaplanan Değer | Güvenlik Yorumu |
| :--- | :--- | :---: | :--- |
| **Bacak Başına Tepe Tork** | $\tau_{\text{req}} = \frac{m \cdot g}{N_{\text{stance}}} \cdot k_{\text{dyn}} \cdot L_{\text{reach}}$ | **$3.202\text{ N}\cdot\text{m}$** | Tripod fazında bacak başına statik+dinamik tepe yük |
| **Toplam Anlık Robot Torku** | $\tau_{\text{total}} = N_{\text{stance}} \cdot \tau_{\text{req}} \cdot 1.45$ | **$13.929\text{ N}\cdot\text{m}$** | 6 bacak eşzamanlı eklem yükü |
| **Yüklü Veri Yolu Gerilimi** | $V_{\text{eff}} = V_{\text{nom}} - R_{\text{batt}} \cdot \tau_{\text{total}}$ | **$11.833\text{ V}$** | Batarya voltajı $11.8\text{V}$ üzerinde kalır |
| **Gerilim Çökmesi (Sag %)** | $V_{\text{sag}} = \frac{V_{\text{nom}} - V_{\text{eff}}}{V_{\text{nom}}} \cdot 100$ | **$\%1.39$** | Bilgisayar/servolar için **Brownout riski sıfır** |
| **Stall Torku (Gerilim Sınırlı)**| $\tau_{\text{stall}} = \frac{V_{\text{eff}} \cdot k_t}{R_{\text{wind}}}$ | **$18.594\text{ N}\cdot\text{m}$** | MuJoCo `ctrlrange="20.0"` ile tam uyumlu |
| **Hız Altında Net Tork** | $\tau_{\text{net}} = \tau_{\text{BAM}} - \tau_{\text{friction}}$ | **$10.250\text{ N}\cdot\text{m}$** | $4.5\text{ rad/s}$ yüksek hızda dahi elde edilen tork |
| **Dişli & Sürtünme Kaybı** | Stribeck + $\%4$ katsayılı Coulomb | **$0.464\text{ N}\cdot\text{m}$** | Dişli kutusu kayıpları |
| **Tork Güvenlik Marjı** | $\text{Margin} = \frac{\tau_{\text{net}}}{\tau_{\text{req}}}$ | **$3.201\times$** | **SAFE: Enkaz tırmanışı ve darbe absorpsiyonu hazır** |

---

## 4. CAD TASARIM VE MEKANİK MODELLEME KISITLARI

CAD ortamında (SolidWorks, Fusion 360, Onshape vb.) yapılacak tasarımda aşağıdaki 5 altın kurala zorunlu olarak uyulacaktır:

```
                            [3S LiPo 12V BATARYA (350g)]
                                  (En Alt Tabanda)
                                         |
     [ŞASİ MERKEZİ] <------- CoM Yüksekliği: z = 160 mm -------> [YER DÜZLEMİ]
           |
     Coxa Segmenti (45 mm)
           |
     Femur Segmenti (150 mm)
           |
     Tibia Segmenti (160 mm) ---------> [TOPLAM YATAY AÇIKLIK: L_reach <= 180 mm]
           |
     Kauçuk Ayak Pabuç (TPU)
```

### 4.1. Kural 1: Bacak Uzunluğu ve Yatay Moment Kolu
* Bacak linkleri nominal tripod basış açısında ($hip = +0.45\text{ rad}, knee = -0.90\text{ rad}$) kalça ekseninden yere basan ayak ucuna kadar **en fazla $180\text{ mm}$** yatay mesafe oluşturmalıdır.
* Bacak link uzunlukları:
  - **Coxa (Yaw):** $40 - 50\text{ mm}$
  - **Femur (Hip):** $140 - 155\text{ mm}$
  - **Tibia (Knee):** $150 - 165\text{ mm}$

### 4.2. Kural 2: Kütle ve Malzeme Dağılım Bütçesi
CAD modelindeki malzeme atamaları toplam ağırlığı $3.4\text{ kg}$ sınırında tutmalıdır:
* 18x Akıllı Servo (örn. ST3215 / STS3215 / Dynamixel XM): $18 \times 60\text{ g} = \mathbf{1.08\text{ kg}}$
* 3S 3000mAh LiPo Batarya: $\mathbf{0.35\text{ kg}}$
* SBC (Raspberry Pi 5 / Jetson Orin Nano) + Lidar + Güç Kartı: $\mathbf{0.42\text{ kg}}$
* Karbon Fiber / Alüminyum Şasi Plakaları: $\mathbf{0.45\text{ kg}}$
* 3D Baskı Bacak Parçaları (PETG / PA-CF) + Rulmanlar + Vidalar: $\mathbf{1.10\text{ kg}}$
* **Maksimum İzin Verilen CAD Montaj Kütlesi:** **$3.40\text{ kg}$**

### 4.3. Kural 3: Ağırlık Merkezi (CoM) Optimizasyonu
* LiPo batarya, ana gövde plakasının altına asılı batarya kızağında yer almalıdır.
* Ağırlık merkezi (Center of Mass), şasinin geometrik merkezinde ve zemin kotundan yaklaşık $z = 150 - 165\text{ mm}$ yükseklikte konumlanmalıdır.

### 4.4. Kural 4: Mekanik Sıkışma (Self-Collision) Engeli
Bacak eklemleri aşağıdaki kinematik hareket serbestliğine sahip olmalı, parçalar birbirine çarparak açıyı kısıtlamamalıdır:
* **Yaw (Coxa):** $\pm 45^\circ$
* **Hip (Femur):** $-45^\circ$ ila $+75^\circ$
* **Knee (Tibia):** $-125^\circ$ ila $+15^\circ$ (Derin bükülme ve tırmanış açılımı)

---

*Bu spesifikasyon, projenin sonraki aşamalarında yürütülecek CAD modelleme, 3D baskı ve fiziksel montaj süreçlerinin değişmez referans belgesidir.*

