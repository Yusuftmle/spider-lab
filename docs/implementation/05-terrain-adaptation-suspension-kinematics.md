# 05. Arazi Adaptasyonu ve Bacak Süspansiyon Kinematiği
**Doküman ID:** `IMPL-DOC-005`  
**Kapsam:** Engebeli Zemin, Merdivenler, Basamak Aşma ve Adaptif Empedans Kontrolü

---

## 1. Düz Zeminden Çıkış: Neden Biyolojik Süspansiyon Gerekli?

Sadece düz zemin varsayımıyla çalışan robotlar, zeminde $3\text{ cm}$'lik bir tümsek veya çukurla karşılaştıklarında:
- Ayak havada erken çarpar (Early Impact) ve gövdeye sert bir şok iletir.
- Veya ayak çukurun içine boşa basar (Lost Contact), robot tek tarafına yatarak dengesini kaybeder.

Gerçek örümcekler taşlık arazide, çalıların üstünde ve kayalıklarda yürürken gövdelerini **sanki bir cayro-stabilizatör (steadicam) üzerindeymiş gibi yatayda pürüzsüz** tutarlar. Bacaklar zeminin yüksekliğine göre bağımsız uzayıp kısalır.

---

## 2. Sanal Empedans ve Yay-Sönümleyici Modeli (Virtual Impedance Control)

Her bacak, ucu sanal bir yay ve amortisör ile donatılmış dinamik bir süspansiyon olarak modellenir:

$$F_{z, i} = K_p \cdot (Z_{\text{target}, i} - Z_{\text{actual}, i}) + K_d \cdot (\dot{Z}_{\text{target}, i} - \dot{Z}_{\text{actual}, i})$$

### İki Aşamalı Temas Algılama (Contact Transition Logic):
1. **Swing Phase (Arama / Search):**
   - Ayak aşağı doğru inerken zemin temas sensörü (`feetContact[i]`) sıfırdır.
   - Bacak yumuşak empedansla ($K_p = 30\text{ N/m}$) iner.
2. **Contact Detected (Tutunma / Latch):**
   - Ayak zemine değdiği anda (`feetContact[i] == true`), temas yüksekliği $Z_{\text{ground}, i}$ anlık olarak dondurulur.
   - Bacak sert süspansiyon moduna ($K_p = 120\text{ N/m}, K_d = 8\text{ Ns/m}$) geçerek gövdenin yükünü sırtlar.

---

## 3. Gövde Oryantasyon Dengeleme (Roll/Pitch Plane Fitting)

Temas halindeki 4 ila 8 ayağın zemin temas noktaları $(X_i, Y_i, Z_i)$ bilindiğinde, zeminin ortalama eğim düzlemi En Küçük Kareler (Least Squares Plane Fitting) ile hesaplanır:

$$\vec{n}_{\text{terrain}} = \arg\min_{\vec{n}} \sum_{i \in \text{contact}} (\vec{n} \cdot \vec{p}_i - d)^2$$

Düzlem normali $\vec{n} = [n_x, n_y, n_z]^T$ elde edildikten sonra:
- **Gövde Pitch Düzeltmesi:** $\theta_{\text{pitch}} = \arctan2(n_x, n_z)$
- **Gövde Roll Düzeltmesi:** $\theta_{\text{roll}} = \arctan2(-n_y, n_z)$

Gövde, zemin eğimine paralel olacak şekilde otomatik olarak eğilir. Bu sayede yokuş çıkarken veya merdiven tırmanırken devrilme açısı (tip-over threshold) daima maksimumda kalır.

---

## 4. Merdiven ve Basamak Aşma Kinematiği (Step Negotiation)

Örümcek bir basamak veya kaya ile karşılaştığında:
1. **Ön İki Bacak (L1, R1):** Birer mekanik duyarga (feeler/antenna) gibi davranır; adım yüksekliği $H_{\text{clearance}}$ iki katına çıkarılır ($0.06\text{ m} \to 0.12\text{ m}$).
2. **Arka Bacaklar (L4, R4):** Gövdeyi yukarı doğru iterek tırmanış açısı kazandırır.
3. Ayaklar basamağın üst kenarına bastığı anda gövde ağırlık merkezi öne aktarılır.
