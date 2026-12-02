# 08. Yüksek Ölçekli RL ve İmitasyon Eğitim Mimarisi (10M+ Adım)
**Doküman ID:** `IMPL-DOC-008`  
**Kapsam:** 10M+ Paralel Simülasyon, GPU Vektörizasyonu, Alan Rastgeleleştirme (Domain Randomization) ve Müfredatlı Öğrenme

---

## 1. Neden 250K Adım Yetmedi de 10M+ Adım Gerekiyor?

Kullanıcımızın en kritik tespiti:
> *"250 bin adım yetmemiş, 10M gibi bir rakamla eğitmezsek gerçekten örümcek gibi atik yürümeyecek."*

### Matematiksel Gerçeklik (Arama Uzayının Boyutu):
- Bir örümcek robotun **24 bağımsız eklemi** vardır.
- Her eklem her adımda sürekli tork alır. Gözlem uzayı **87 boyutludur**.
- 250 bin adım, tek bir simülasyon ortamında sadece **$250{,}000 \times 0.02\text{ s} = 5{,}000\text{ saniye} \approx 1.3\text{ saat}$** fiziksel deneyime eşittir. Bir bebeğin yürümeyi 1 saatte öğrenmesi imkansızdır.
- Modern robotik standardı (**ETH Zurich ANYmal, Unitree, Boston Dynamics**):
  - **4096 veya 8192 paralel simülasyon ortamı** (GPU Vectorized Environment).
  - Her biri $2{,}500$ adım atarak toplamda **10 ila 20 Milyon adım ($10\text{M} - 20\text{M}$ steps)** veriyi sadece 15-20 dakikada toplar.
  - Bu, robotun sanal ortamda **yıllarca süren yürüyüş, takla, sendeleyip düşme ve toparlanma tecrübesi** kazanması demektir.

---

## 2. Eğitim Mimarisi: GPU Vektörize PPO + DAgger Hibrit Hattı

```
┌──────────────────────────────────────────────────────────────┐
│           GPU VEKTÖRİZE PARALEL SİMÜLASYON (Isaac/MuJoCo)    │
│           Env 0   │   Env 1   │   Env 2   │ ... │  Env 4095  │
└──────────────────────────────┬───────────────────────────────┘
                               │
               (4096 x 87D Durum Gözlem Matrisi)
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│         ASİMETRİK AKTÖR-KRİTİK (Asymmetric Actor-Critic)     │
│                                                              │
│  KRİTİK (Öğretmen):       AKTÖR (Öğrenci Politikası):        │
│  - Tam zemin bilgisi      - Sadece bacak açıları ve IMU      │
│  - Sürtünme katsayıları   - Lidar ışınları                   │
│  - Değer Fonksiyonu V(s)  - Eylem Dağılımı π(a|s)            │
└──────────────────────────────┬───────────────────────────────┘
                               │
            (Gradient Backprop: Clip PPO + KL Penalty)
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│      ONNX / TORCH SCRIPT ──► JSON-MLP DÖNÜŞTÜRÜCÜ            │
│                 (Web Worker / WASM İnference)                │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Alan Rastgeleleştirme (Domain Randomization)

Robotun sadece simülasyondaki kusursuz zemin değerlerini ezberlemesini önlemek için her adımda parametreler rastgele gürültüyle (noise) bozulur:

| Parametre | Nominal Değer | Rastgele Aralık (Uniform Noise) |
| :--- | :--- | :--- |
| **Gövde Kütlesi** | $4.0\text{ kg}$ | $[3.2\text{ kg}, 4.8\text{ kg}]$ |
| **Zemin Sürtünmesi ($\mu$)** | $1.2$ | $[0.4, 2.0]$ (Buzdan asfalta) |
| **Motor Kazançları ($K_p, K_d$)** | $50.0 / 1.5$ | $[\pm 20\%]$ motor güç farkı |
| **Sensör Gecikmesi (Latency)** | $0\text{ ms}$ | $[0\text{ ms}, 40\text{ ms}]$ |
| **Darbe İmpulsu (Push Force)** | $0\text{ N}$ | Her 4 saniyede bir $20 - 45\text{ N}$ ani itme |

---

## 4. Çok Seviyeli Müfredat (Curriculum Learning)

Robot 10M adım boyunca 4 zorluk seviyesinden geçirilir:
1. **Aşama 1 (0 - 2M Adım): Düz Zemin Denge & İleri Yürüyüş:**
   - Düşmeden 4-4 tetrapod yürüyüşünü stabilize etme.
2. **Aşama 2 (2M - 5M Adım): Yanal Hız ve Dönüş (Omnidirectional Strafe & Yaw):**
   - Rastgele $[V_x, V_y, \omega]$ komutlarına anında yanıt verme.
3. **Aşama 3 (5M - 8M Adım): Engebeli Zemin ve Basamaklar:**
   - Perlin gürültülü yükseklik haritası (Heightfield), çukurlar ve kayalar.
4. **Aşama 4 (8M - 10M+ Adım): Dış Darbe Dayanıklılığı ve Engellerden Kaçış:**
   - Rastgele sütunlar, itme kuvvetleri ve zemin kaymaları.
