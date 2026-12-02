# 03. Yan Yürüyüş Kinematiği: Yengeç Örümceği (Thomisidae) Laterigrade Modeli
**Doküman ID:** `IMPL-DOC-003`  
**Kapsam:** Holonomik Omnidirectional Strafe Hareketi, Asimetrik İtme-Çekme Dinamiği ve Bacak Koordinasyonu

---

## 1. Yengeç Örümcekleri (Thomisidae) ve Laterigrade Yürüyüş Nedir?

Çoğu kara omurgalısı (ve robot köpekler) yan yürürken bacaklarını çaprazlamak zorunda kalır ve hızları %70 oranında düşer. Oysa **Yengeç Örümcekleri (*Thomisidae*) ve Avcı Örümcekler (*Sparassidae*)** bacak anatomilerini yatay düzlemde ($X-Y$ ekseninde) $180^\circ$ yayarak:
- Gövdelerini **hiçbir yöne döndürmeden (Sıfır Yaw Değişimi)**
- Tıpkı bir FPS oyunundaki `A` ve `D` tuşları gibi **sağa veya sola doğru, ileri koşu hızlarıyla neredeyse aynı süratte ($0.35 - 0.45\text{ m/s}$)** koşabilirler.

Bu yürüyüş tipine literatürde **Laterigrade Locomotion (Yanal Adımlama)** denir.

```
                           [ GÖVDE: YÖN DEĞİŞMEZ ]
                                     ▲
                             İleri:  │ Vx = 0
                                     │
                 ◄───────────────────┼───────────────────►
                  Sol Strafe (-Vy)   │   Sağ Strafe (+Vy)
                                     │
           [ Sol Bacaklar: ÇEKME ]   │   [ Sağ Bacaklar: İTME ]
           - Coxa: Gövdeye çeker     │   - Coxa: Dışa doğru açılır
           - Thigh: Alçak profil     │   - Thigh: Zemini iter
```

---

## 2. Asimetrik İtme-Çekme Mekanizması (Push-Pull Dynamics)

Yan yürüyüş sırasında gövdenin sağındaki ve solundaki bacaklar aynı hareketi yapmaz; **zıt ve asimetrik** görev üstlenirler:

1. **Öncü Bacak Grubu (Leading Legs - Gidilen Yöndeki Bacaklar):**
   - Havada dışarı doğru geniş açıyla uzanır (Reach-out).
   - Yere bastığı anda kancalarını takarak gövdeyi kendine doğru **çeker (Pulling force)**.
   - Coxa-Yaw açısı gövde merkezine doğru daralır.

2. **Takipçi Bacak Grubu (Trailing Legs - Karşı Taraftaki Bacaklar):**
   - Gövdenin altına toplanır.
   - Zemine basarken hidrolik olarak dizini açarak gövdeyi uzağa doğru **iter (Pushing force)**.
   - Coxa-Yaw açısı dışa doğru genişler.

---

## 3. Holonomik Hareket Eşitlikleri (Omnidirectional Vector Decomposition)

Kullanıcıdan gelen hız komutu $[V_x, V_y, \omega_{\text{yaw}}]$ keyfi bir vektör olduğunda, $i$. bacağın ayak ucunun alması gereken yerel teğetsel hız vektörü:

$$\vec{v}_{\text{foot}, i} = \begin{bmatrix} V_x \\ V_y \end{bmatrix} + \omega_{\text{yaw}} \cdot \begin{bmatrix} -r_{y, i} \\ r_{x, i} \end{bmatrix}$$

Burada:
- $\vec{r}_i = [r_{x, i}, r_{y, i}]^T$: $i$. bacağın kalça kökünün (coxa) gövde ağırlık merkezine göre konumu.
- Bacak açısı $\theta_i$ (radyal yerleşim):
  - $\text{L1}: +45^\circ, \quad \text{L2}: +75^\circ, \quad \text{L3}: +105^\circ, \quad \text{L4}: +135^\circ$
  - $\text{R1}: -45^\circ, \quad \text{R2}: -75^\circ, \quad \text{R3}: -105^\circ, \quad \text{R4}: -135^\circ$

### Bacak Eksenine İzdüşüm (Radial & Tangential Stroke):
Her bacağın kendi yerel koordinat sistemine göre adım genlikleri:

$$S_{\text{parallel}, i} = \vec{v}_{\text{foot}, i} \cdot \hat{u}_{\text{forward}, i}$$
$$S_{\text{perpendicular}, i} = \vec{v}_{\text{foot}, i} \cdot \hat{u}_{\text{lateral}, i}$$

Bu ayrıştırma sayesinde örümcek:
- Dümdüz ileri yürüyebilir ($V_x > 0, V_y = 0$).
- Dümdüz yan kayabilir ($V_x = 0, V_y \neq 0$).
- Çapraz yürürken aynı anda kendi ekseni etrafında dönebilir ($V_x, V_y, \omega \neq 0$).

---

## 4. Uygulama ve Entegrasyon
1. `SpiderKinematicExpert` sınıfına `cmd.lin_vel_y` parametresini eklemek.
2. 8 bacağın Coxa-Yaw eklemlerine lateral itme-çekme faz çarpanı matrisini tanımlamak.
3. Web demo kontrollerine `Q` ve `E` tuşları (veya sol/sağ oklar) ile tam lateral strafe desteği kazandırmak.
