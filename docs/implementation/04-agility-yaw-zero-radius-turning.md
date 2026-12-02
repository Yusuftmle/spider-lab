# 04. Çeviklik ve Dönüş Kinematiği: Sıfır-Yarıçaplı Pivot ve Drift Kontrolü
**Doküman ID:** `IMPL-DOC-004`  
**Kapsam:** Diferansiyel Tork Dağılımı, Sıfır Yarıçaplı (In-Place) Dönüş ve Açısal Moment Korunumu

---

## 1. Örümceklerin Dönüş Üstünlüğü: Zero-Radius In-Place Turning

Tekerlekli araçlar veya dört ayaklı robotlar dönerken geniş bir dönüş yarıçapına (turning radius) ihtiyaç duyar veya adımları bocalayarak kayar (slip). 

Sekiz bacaklı dairesel simetriye sahip bir örümcek ise:
- Ağırlık merkezini $(X, Y) = (0, 0)$ noktasında **milimetrik olarak sabit tutarak**,
- Yerinde **sıfır yarıçaplı (Zero-Radius Turn)** fırıldak gibi dönebilir.
- Açısal dönüş hızı $\omega_{\text{yaw}} \ge 2.5\text{ rad/s}$ ($> 140^\circ/\text{s}$) seviyesine ulaşabilir.

```
                         [ SAĞA DÖNÜŞ DİNAMİĞİ ]
                                    
               Sol Bacaklar (L1-L4):        Sağ Bacaklar (R1-R4):
               - İLERİ YÖNLÜ İTİŞ           - GERİ YÖNLÜ ÇEKİŞ
               - Faz Açısı: +A              - Faz Açısı: -A
                     ▲                            ▼
                     │                            │
                     └─────────► [ GÖVDE ] ◄──────┘
                            (Saat Yönünde Tork)
```

---

## 2. Diferansiyel Bacak Adımlama Matrisi (Differential Stride Scaling)

Robotun gövde açısal hızı $\omega_{\text{yaw}}$ istendiğinde, sol ve sağ bacakların adım genliği $S_i$ diferansiyel olarak ölçeklenir:

$$S_{\text{left}, i} = S_x + \frac{W_{\text{body}}}{2} \cdot \omega_{\text{yaw}}$$
$$S_{\text{right}, i} = S_x - \frac{W_{\text{body}}}{2} \cdot \omega_{\text{yaw}}$$

Burada:
- $W_{\text{body}}$: Efektif gövde genişliği ($\approx 0.35\text{ m}$).
- Eğer $S_x = 0$ ise (ileri hız yok):
  - Sol bacaklar: $+ \frac{W_{\text{body}}}{2} \omega_{\text{yaw}}$ (Tam ileri iter)
  - Sağ bacaklar: $- \frac{W_{\text{body}}}{2} \omega_{\text{yaw}}$ (Tam geri çeker)
  - Sonuç: Gövde yerinden oynamadan anında kendi ekseninde döner.

---

## 3. Radyal Teğet Açısı Matrisi (Tangential Tangent Alignment)

Dairesel simetride bacakların eksenleri gövde merkezinden dışarı doğru açıldığı için, her bacağın Coxa-Yaw açısına saf teğetsel dönüş bileşeni eklenmelidir:

$$\Delta q_{\text{yaw}, i} = \text{sign}(\text{side}_i) \cdot K_{\text{pivot}} \cdot \omega_{\text{yaw}} \cdot \cos(\phi_i)$$

| Bacak | Radyal Açısı ($\alpha_i$) | Sağa Dönüşte Adım Yönü | Sola Dönüşte Adım Yönü |
| :--- | :--- | :--- | :--- |
| **L1** (Ön Sol) | $+45^\circ$ | İleri ve Sağa Teğet | Geri ve Sola Teğet |
| **L2** (Sol) | $+75^\circ$ | İleri Teğet | Geri Teğet |
| **L3** (Sol) | $+105^\circ$ | Geri ve Sağa Teğet | İleri ve Sola Teğet |
| **L4** (Arka Sol) | $+135^\circ$ | Geri ve Dışa Teğet | İleri ve İçe Teğet |
| **R1** (Ön Sağ) | $-45^\circ$ | Geri ve Sağa Teğet | İleri ve Sola Teğet |
| **R2** (Sağ) | $-75^\circ$ | Geri Teğet | İleri Teğet |
| **R3** (Sağ) | $-105^\circ$ | İleri ve Sağa Teğet | Geri ve Sola Teğet |
| **R4** (Arka Sağ) | $-135^\circ$ | İleri ve Dışa Teğet | Geri ve İçe Teğet |

---

## 4. Kayma ve Sürtünme Optimizasyonu (Coulomb Friction Cones)

Zeminde gereksiz pati çekmeyi (wheel-spin) ve aşınmayı önlemek için basma fazındaki her ayağın yer reaksiyon kuvveti (Ground Reaction Force - GRF), Coulomb sürtünme konisi sınırları içinde tutulmalıdır:

$$\sqrt{F_{x, i}^2 + F_{y, i}^2} \le \mu_{\text{friction}} \cdot F_{z, i}$$

- Simülasyonumuzda zemin sürtünmesi $\mu = 1.2$ olarak kalibre edilmiştir.
- 4 ayak aynı anda bastığı için her bir ayağa ortalama $m \cdot g / 4 \approx 10\text{ N}$ dikey kuvvet düşer; bu da maksimum $12\text{ N}$ teğetsel sürtünme payı sağlar.
