# 06. Dinamik Sıçrama ve Zıplama Kinematiği: Salticidae Hidrolik Mancınık Modeli
**Doküman ID:** `IMPL-DOC-006`  
**Kapsam:** Zıplayan Örümcek (*Salticidae*) Biyomekaniği, Ani Hidrolik Patlama, Uçuş Balistiği ve İniş Şok Emicisi

---

## 1. Zıplayan Örümcekler (Salticidae) Nasıl Uçar?

Zıplayan örümcekler (*Salticidae*) böcekler dünyasının en çevik avcılarıdır. Kendi vücut uzunluklarının **15 ila 25 katı** mesafeye havada süzülerek hedeflerinin tam üstüne inerler.

Biyolojik sırları:
1. **Kasla Değil, Sıvı Patlamasıyla (Hydraulic Impulse):**
   Memelilerin bacak kasları bacağı iterken kademeli hızlanır. Zıplayan örümcek ise prosomasındaki kasları önceden sıkarak hemolenf sıvısını yüksek basınca ($> 65\text{ kPa}$) kilitler. Bacaklarını aniden serbest bıraktığında sıvı arka bacaklara hücum eder ve bacaklar bir **mancınık gibi $15 - 20\text{ ms}$ içinde tam uzamaya ulaşır.**
2. **Arka Bacak Odaklı İtiş (Leg IV Propulsion):**
   Sıçrama itişinin %85'i arka iki bacak (L4 ve R4) tarafından üretilir. Ön ve orta bacaklar ise açıyı ve kalkış doğrultusunu (pitch/yaw) yönlendirir.
3. **İpek Emniyet Halatı (Silk Dragline):**
   Örümcek havalanırken arkasından tek bir ipek lifi salar. Bu lif hem havada takla atmasını engeller (aerodinamik cayro stabilizatör) hem de hedefini ıskalarsa uçurumdan düşmesini önleyen bir kement işlevi görür.

---

## 2. Kalkış Aşamaları ve Fırlatma Fazı (Takeoff Phase Breakdown)

Zıplama hareketi 4 kesikli fazdan oluşur:

```
[ 1. CROUCH (Pusu / Sıkışma) ]  ──►  [ 2. IMPULSE (Patlayıcı İtiş) ]
Gövde Z = 0.06m (Yere yapışma)       Arka bacaklar tork tavanı (25 Nm)
Bacaklar gövde altına bükülür        Δt = 40 ms, Kalkış açısı = 35°-45°
             │                                        │
             ▼                                        ▼
[ 4. IMPACT (Yumuşak İniş) ]   ◄──  [ 3. BALLISTIC (Uçuş / Havalanma) ]
8 ayak açık süspansiyon              Serbest parabolik yörünge
Gövde darbeyi sönümler               Bacaklar iniş pozisyonunu alır
```

---

## 3. Balistik Uçuş ve Kalkış Eşitlikleri

Hedeflenen bir mesafe $D_{\text{jump}}$ ve yükseklik farkı $\Delta Z$ için gereken kalkış hızı ($V_0$) ve açısı ($\theta_0$):

$$D_{\text{jump}} = \frac{V_0^2 \cdot \sin(2\theta_0)}{g}$$
$$V_0 = \sqrt{\frac{g \cdot D_{\text{jump}}}{\sin(2\theta_0)}}$$

Örnek Değerler:
- $D_{\text{jump}} = 1.0\text{ m}$, $\theta_0 = 40^\circ \implies V_0 \approx 3.15\text{ m/s}$.
- MuJoCo simülasyonunda 4 kg gövde için gereken anlık dikey itme impulsu:
  $$J_z = m \cdot V_0 \cdot \sin(\theta_0) = 4.0 \times 3.15 \times \sin(40^\circ) \approx 8.1\text{ N}\cdot\text{s}$$

---

## 4. İniş ve Darbe Sönümleme (Shock Absorption)

Yere iniş anında gövdenin zemine çarpıp parçalanmasını veya sekmesini önlemek için:
- 8 bacak havada dışarı doğru açılarak geniş bir şok emici koni oluşturur.
- Ayak teması anında diz eklemleri kademeli olarak direnç gösterir:
  $$\tau_{\text{knee}} = -D_{\text{landing}} \cdot \dot{q}_{\text{knee}}$$
- Gövde yere $0.08\text{ m}$ mesafeye kadar esneyerek darbeyi absorbe eder ve hemen ardından nominal yürüyüş yüksekliğine ($0.15\text{ m}$) geri doğrulur.
