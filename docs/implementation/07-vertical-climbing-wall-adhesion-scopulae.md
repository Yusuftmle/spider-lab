# 07. Dikey Tırmanma ve Duvara Tutunma: Scopula Kıl Demetleri ve Mikro-Yapışma
**Doküman ID:** `IMPL-DOC-007`  
**Kapsam:** Dikey Yüzeyler, Cam Tırmanışı, Van der Waals Yapışması, Peeling Açısı ve Yerçekimine Karşı Tork Dengesi

---

## 1. Biyolojik Gerçeklik: Örümcekler Duvara Nasıl Tutunur?

Örümcekler dikey duvarlara ve tavanlara tutunurken vantuz veya kimyasal yapışkan kullanmazlar. Ayak uçlarında (**tarsus**) milyonlarca mikroskobik kıl demetinden oluşan **Scopulae (tekil: Scopula)** ve claw tufts bulunur.

### Moleküler Yapışma Prensibi:
- Her bir seta kılı, uçlarında yüz milyonlarca nanometre boyutunda yassı uca (**setules**) ayrılır.
- Bu nanouçlar yüzeyin atomlarına o kadar yaklaşır ki atomlar arası **Van der Waals elektrostatik çekim kuvveti** devreye girer.
- Tek bir kılın kuvveti mikronewton seviyesindedir; ancak milyonlarca uç birleştiğinde örümcek kendi ağırlığının **170 katı kadar** tutunma kuvveti üretebilir!

---

## 2. Peeling ve Serbest Bırakma Açısı (Directional Detachment)

Eğer yapışma çift taraflı (sabit) olsaydı, örümcek ayağını duvardan çekip adım atamazdı.
- **Tutunma (Adhesion):** Ayak yüzeye doğru bastırılıp geriye doğru çekildiğinde (shear load) tüycükler yüzeye yatar ve yapışma kuvveti maksimuma ulaşır.
- **Ayrılma (Peeling):** Bacak yukarı doğru $\approx 30^\circ - 45^\circ$ açıyla kaldırıldığında tüycükler bir koli bandının uçtan soyulması gibi sıfır dirençle yüzeyden ayrılır.

---

## 3. Dikey Duvarda Denge ve Yerçekimi Momenti (Overturning Moment)

Dikey bir duvarda tırmanan robotta yerçekimi gövdeyi duvardan geriye doğru döndürmeye (peel-off moment) çalışır:

$$M_{\text{peel}} = m \cdot g \cdot D_{\text{CoM-wall}}$$

Burada:
- $D_{\text{CoM-wall}}$: Ağırlık merkezinin duvara olan dik uzaklığı.
- **Biyolojik Çözüm (Alçak Gövde):** Örümcek duvara göğsünü neredeyse yapıştırır ($D < 0.05\text{ m}$), böylece devirici moment sıfıra yaklaşır.

```
                  │ DUVAR (Dikey Yüzey)
                  │
   [ ÖN AYAKLAR ] │  ◄── ÇEKME KUVVETİ (Tension): Duvara çeker
                  │      (Van der Waals yapışması gerekir)
                  │
     [ GÖVDE ]    │  CoM (Ağırlık Merkezi) duvara çok yakın
                  │      mg (Yerçekimi aşağı çeker)
                  │
   [ ARKA AYAKLAR]│  ──► İTME KUVVETİ (Compression): Duvara yaslanır
                  │      (Normal temas kuvveti ile sürtünme)
                  │
```

### Bacak Görev Dağılımı:
- **Ön İki Bacak Çifti (L1, R1, L2, R2):** **Çekme (Tension)** modunda çalışır. Gövdenin duvardan geriye düşmesini engeller.
- **Arka İki Bacak Çifti (L3, R3, L4, R4):** **İtme (Compression & Strut)** modunda çalışır. Gövdeyi yukarı doğru iter.

---

## 4. Robotik Simülasyon Uygulaması (MuJoCo Adhesion Modeling)
MuJoCo'da dikey tırmanış:
1. Ayak uçlarına (`foot_geom`) temas anında aktifleşen tek yönlü yapışma kuvveti (unilateral sticky contact constraint / `solref`, `solimp`) tanımlanır.
2. Ayak sadece geriye doğru büküldüğünde temas korunur; yukarı kaldırıldığında yapışma çözülür.
3. Duvar eğimi $0^\circ \to 45^\circ \to 90^\circ$ olacak şekilde müfredat (curriculum) ile eğitilir.
