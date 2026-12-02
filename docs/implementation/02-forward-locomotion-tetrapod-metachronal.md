# 02. İleri Yürüyüş Kinematiği: Alternating Tetrapod ve Metakronal Dalga
**Doküman ID:** `IMPL-DOC-002`  
**Kapsam:** 8 Bacak Koordinasyonu, Faz Matrisi, Görev Katsayısı (Duty Factor) ve Eliptik Ayak Yörüngesi

---

## 1. Yürüyüş Biyomekaniği: Neden 8 Bacak Dört Bacak Gibi Yürümez?

Dört ayaklı memeliler (köpek, çita) koşarken troting veya gallop yaparken gövdelerini havaya fırlatır (balistik uçuş fazı). Oysa örümcekler avcı ve pusu ustasıdır; gövdeleri daima yere çok yakın (**alçak ağırlık merkezi - CoM $\approx 0.12 - 0.16\text{ m}$**) kalmalı ve en az 4 ayak daima zeminle temas halinde olmalıdır.

### İki Temel Yürüyüş Modu:

1. **Alternating Tetrapod Gait (Hızlı ve Çevik Koşu - 1.8 ila 3.5 Hz):**
   - Ayaklar iki eşit 4'lü gruba bölünür:
     - **Grup A:** $\text{L1}, \text{R2}, \text{L3}, \text{R4}$ (Faz $\phi = 0^\circ$)
     - **Grup B:** $\text{R1}, \text{L2}, \text{R3}, \text{L4}$ (Faz $\phi = 180^\circ$)
   - Grup A yerdeyken (Stance Phase), Grup B havada adım atar (Swing Phase).
   - Bu sayede gövde daima 4 köşeli geniş bir destek çokgeni (support polygon) içinde kalarak sıfır devrilme riskiyle koşar.

2. **Metachronal Wave Gait (Engebeli Arazi ve Yavaş Gezinme - 0.8 ila 1.5 Hz):**
   - Bacakların birbirine çarpmasını engellemek için adımlar arkadan öne doğru dalgalanır:
     $$\text{L4} \to \text{L3} \to \text{L2} \to \text{L1} \quad \text{ve} \quad \text{R4} \to \text{R3} \to \text{R2} \to \text{R1}$$
   - Dalga tipi faz gecikmesi: $\Delta\phi = \frac{2\pi}{8} = 45^\circ$.

---

## 2. Eliptik Ayak Ucu Yörüngesi (Foot Trajectory Kinematics)

Biyolojik örümceğin ayak ucu kartezyen uzayda düz bir çizgi değil, asimetrik bir **eliptik sikloid eğrisi** çizer:

$$X_{\text{foot}}(\phi) = -S_x \cdot \cos(\phi)$$
$$Z_{\text{foot}}(\phi) = \begin{cases} 
H_{\text{clearance}} \cdot \sin(\phi) & \text{eğer } \sin(\phi) > 0 \quad (\text{Salınım / Swing}) \\
0 & \text{eğer } \sin(\phi) \le 0 \quad (\text{Basma / Stance}) 
\end{cases}$$

Burada:
- $S_x$: Adım uzunluğu (Stride Length $\approx 0.12 - 0.22\text{ m}$).
- $H_{\text{clearance}}$: Adım kaldırma yüksekliği ($\approx 0.04 - 0.08\text{ m}$).
- $\phi(t) = (2\pi f \cdot t + \phi_{\text{leg}}) \pmod{2\pi}$: Anlık bacak faz açısı.

---

## 3. Görev Katsayısı (Duty Factor - $\beta$)

Biyolojik örümceklerde görev katsayısı ($\beta = \frac{T_{\text{stance}}}{T_{\text{stride}}}$) hız ile ters orantılıdır:

| Hız Rejimi | Frekans ($f$) | Duty Factor ($\beta$) | Dinamik Kararlılık Marjı |
| :--- | :--- | :--- | :--- |
| **Prowl (Pusu/Yavaş)** | $0.8 - 1.2\text{ Hz}$ | $0.70 - 0.75$ | Statik Kararlı (6-7 ayak yerde) |
| **Nominal Walk** | $1.5 - 2.0\text{ Hz}$ | $0.60 - 0.65$ | Yarı-Dinamik (4-5 ayak yerde) |
| **Sprinting (Av Saldırısı)** | $2.5 - 3.5\text{ Hz}$ | $0.50 - 0.52$ | Dinamik Tetrapod (Tam 4 ayak yerde) |

---

## 4. Robotik Eklem Açılarına Ters Kinematik (IK) Dönüşümü

Kartezyen $(X, Y, Z)_{\text{foot}}$ koordinatından 3 eklem açısına dönüşüm:

$$q_{\text{yaw}} = \arctan2(Y_{\text{foot}}, X_{\text{foot}}) - \alpha_0$$
$$D_{\text{planar}} = \sqrt{X_{\text{foot}}^2 + Y_{\text{foot}}^2} - L_{\text{coxa}}$$
$$q_{\text{hip}} = \arctan2(Z_{\text{foot}}, D_{\text{planar}}) + \arccos\left(\frac{L_{\text{thigh}}^2 + D_{\text{spatial}}^2 - L_{\text{calf}}^2}{2 L_{\text{thigh}} D_{\text{spatial}}}\right)$$
$$q_{\text{knee}} = \pi - \arccos\left(\frac{L_{\text{thigh}}^2 + L_{\text{calf}}^2 - D_{\text{spatial}}^2}{2 L_{\text{thigh}} L_{\text{calf}}}\right)$$

Bu matematiksel model, örümceğin zemini kaydırmadan pürüzsüz ve biyolojik bir akışla $0.45\text{ m/s}$ üzerine çıkmasını sağlar.
