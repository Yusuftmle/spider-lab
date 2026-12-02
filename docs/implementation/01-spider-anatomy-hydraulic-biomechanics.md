# 01. Örümcek Anatomisi ve Hidrolik-Müsküler Biyomekanik Motoru
**Doküman ID:** `IMPL-DOC-001`  
**Kapsam:** 8 Bacaklı Eklembacaklı Morfolojisi, Hemolenf Hidrolik Basınç Dinamiği ve Robotik Mafsal Modeli

---

## 1. Biyolojik Gerçeklik: Spiders Do Not Have Extensor Muscles!

Gerçek bir örümceği (*Lycosidae*, *Theraphosidae*, *Salticidae*) köpeklerden veya böceklerden ayıran en radikal biyomekanik özellik:
> **Örümceklerin bacaklarının en kritik iki mafsalında (Femur-Patella ve Tibia-Metatarsus) hiçbir açıcı (extensor) kas bulunmaz!**

Örümcek bacağını geri bükmek (flexion) için güçlü kaslar kullanırken, bacağını ileri doğru uzatmak (extension) ve yere basıp kendini fırlatmak için **sefalotoraks (prosoma) içindeki hemolenf sıvısını 40 - 65 kPa basınca ulaştıran biyolojik bir hidrolik pompa** kullanır.

```
                  [ PROSOMA (Gövde Pompası) ]
                  Hemolenf Basıncı: 5 - 65 kPa
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       [ Coxa - Trochanter ]          [ Femur - Patella ]
       (Antagonistik Kaslar)          (HİDROLİK UZAMA)
       - Yaw: Sağa/Sola Dönüş         - Pasif Elastik Membran
       - Hip: Yukarı/Aşağı Kaldırma   - Hidrolik Basınçla Açılma
                                               │
                                               ▼
                                      [ Tibia - Metatarsus ]
                                      (HİDROLİK UZAMA + TARSUS)
                                      - Yere İtiş ve Pençe Teması
```

### Biyolojik Avantajı:
1. **Aşırı Düşük Distal Kütle ve Ataletsel Hafiflik:**
   Ağır kas motorları gövdeye yakın (proksimal) toplandığı için bacağın uç kısımları (tibia, metatarsus, tarsus) tüy gibi hafiftir. Bu sayede bacak salınım fazında (swing phase) inanılmaz bir çeviklikle hızlanır ve yön değiştirir.
2. **Ani Patlayıcı Güç (Power Multiplication):**
   Kaslar yavaş kasılsa bile prosomadaki sıvı basıncı biriktirilip serbest bırakıldığında, örümcek kendi boyunun 10-20 katı mesafeye mikrosaniyeler içinde sıçrayabilir.

---

## 2. 8 Bacaklı Eklem Anatomisi ve Kinematik Zincir

Gerçek bir örümcek bacağı 7 segmentten oluşur:
1. **Coxa (Kalça Kökü):** Gövdeye radyal bağlanır (Yaw ekseni $\pm 35^\circ$).
2. **Trochanter (Uyluk Bileziği):** Coxa ile femur arasındaki kilit mafsal.
3. **Femur (Uyluk):** En uzun ve güçlü segment (Hip Pitch ekseni $\pm 45^\circ$).
4. **Patella (Diz Kapağı):** Hidrolik açılmanın başladığı pivot.
5. **Tibia (Kaval Kemiği):** Yere doğru alçalan ana bacak segmenti.
6. **Metatarsus (Bilek):** Hidrolik uzamayla yere temas açısını ayarlayan segment.
7. **Tarsus (Ayak Ucu & Pençeler):** Mikroskobik scopula tüycükleri ve çift tırnak.

### Robotik Sadeleştirme: 3-DOF Eşdeğer Kinematik Modeli
Robotik simülasyonda 7 serbestlik derecesi kontrol karmaşıklığını ve aktüatör gecikmesini artırdığı için biyomekanik literatür (ETH Zurich, Harvard Microrobotics) 3 ana sanal ekleme indirger:
- **Joint 1: Coxa-Yaw ($q_{\text{yaw}}$):** Gövde düzleminde yatay tarama (Horizontal Sweep).
- **Joint 2: Hip-Pitch ($q_{\text{hip}}$):** Bacağı yukarı kaldırma ve gövde yüksekliği (Vertical Elevation).
- **Joint 3: Knee-Hydraulic ($q_{\text{knee}}$):** Patella + Tibia + Metatarsus birleşik uzaması (Radial Extension & Push).

Toplam Eklem Sayısı: $8 \times 3 = 24$ Aktif Aktüatör.

---

## 3. Dinamik Basınç ve Yay-Sönümleyici (Spring-Loaded Inverted Pendulum - SLIP) Eşitliği

Biyolojik bacağın hidrolik karakteristiği standart bir elektrik motorundan farklıdır. Hidrolik sıvı sıkıştırılamaz, ancak kütikül zarı elastiktir:

$$\tau_{\text{knee}} = \underbrace{K_{\text{hydro}} \cdot P_{\text{hemolymph}}(t)}_{\text{Hidrolik İtiş Momenti}} - \underbrace{K_{\text{flexor}} \cdot (q - q_0)}_{\text{Bükücü Kas Torku}} - \underbrace{D_{\text{fluid}} \cdot \dot{q}}_{\text{Viskoz Sıvı Sönümü}}$$

Burada:
- $P_{\text{hemolymph}}(t) \ge 0$: Daima bacağı açmaya zorlayan pozitif sıvı basıncı.
- Robotik simülasyonumuzda bu durum, asimetrik PD limitleri ve tek yönlü tork doygunluğu (unilateral torque saturation) ile modellenir.

---

## 4. Uygulama Adımları (Next Steps)
1. `model.xml` dosyasındaki kütle dağılımını biyolojik oranlara güncellemek:
   - Torso kütlesi: %65
   - Coxa + Thigh kütlesi: %25
   - Calf (Alt bacak) kütlesi: Sadece %10 (düşük eylemsizlik).
2. Aktüatör dinamiklerine asimetrik hidrolik uzama katsayısı eklemek.
