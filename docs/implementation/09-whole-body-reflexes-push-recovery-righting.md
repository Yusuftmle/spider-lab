# 09. Tüm Gövde Refleksleri, Darbe Kurtarma ve Ters Düşüşten Doğrulma
**Doküman ID:** `IMPL-DOC-009`  
**Kapsam:** İtme Kurtarma (Push Recovery), Tökezleme Refleksi (Trip Reflex) ve Sırtüstü Ters Dönüşten Doğrulma (Self-Righting Tumble)

---

## 1. Neden Refleks Katmanı Şart?

Yüksek seviyeli sinir ağları genel stratejiyi yönetir; ancak robota yandan bir futbol topu veya ayak tekmesi gibi ani bir darbe ($F_{\text{push}} \ge 40\text{ N}$) geldiğinde, gecikmeli bir sinir ağının düşünmeye vakti yoktur ($< 10\text{ ms}$).

Biyolojide bu görev omurilik düzeyindeki **otonom refleks yayları (spinal reflex loops)** tarafından üstlenilir.

---

## 2. İtme Kurtarma Refleksi (Push Recovery & Capture Point)

Robot sert bir darbe aldığında gövdenin doğrusal ivmesi aniden fırlar. Robotun devrilmemesi için ayağını nereye basması gerektiğini hesaplayan **Yakalama Noktası (Capture Point - CP)** eşitliği:

$$\vec{r}_{\text{capture}} = \vec{r}_{\text{CoM}} + \frac{\vec{v}_{\text{CoM}}}{\omega_0}$$

Burada:
- $\omega_0 = \sqrt{\frac{g}{Z_{\text{CoM}}}}$: Doğal sarkaç frekansı.
- Eğer darbe sağdan gelmişse ($\vec{v}_{\text{CoM}}$ sola doğru fırlamışsa):
  - Sol bacaklar normal adım boyunu beklemeden **anında dışarı doğru $0.25\text{ m}$ açılarak bir payanda (brace) oluşturur**.
  - Sağ bacaklar yere sertçe basıp gövdeyi sağa doğru iterek momentumu sıfırlar.

```
                           [ ANİ İTME KUVVETİ ──► ]
                                   ┌─────┐
                                   │ CoM │
                                   └─────┘
                                  /       \
                                 /         \
              [ Normal Basış ]  /           \  [ PAYANDA AYAĞI (BRACE) ]
                                               Aşırı dışarı açılır
                                               Devrilmeyi anında durdurur
```

---

## 3. Tökezleme Refleksi (Obstacle Stumble / Trip Reflex)

Salınım fazındaki bir bacak havada ilerlerken beklenmedik bir taşa veya basamağa çarptığında:
1. Eklem açısal hızı aniden sıfırlanır veya motor torku limitine vurur.
2. **Refleks Tepkisi:**
   - İleri itiş anında durdurulur.
   - Bacak anında $0.10\text{ m}$ yukarı geri çekilir (High Retract).
   - Engelin üzerinden aşarak bir adım öteye yeniden basar (Elevated Step-Over).

---

## 4. Sırtüstü Düştüğünde Ters Takla ile Doğrulma (Self-Righting Tumble)

Eğer robot uçurumdan düşer veya sert bir darbeyle sırtüstü kapaklanırsa (`baseQuat` z ekseninin aşağı baktığını gösterir: $g_z > 0$):

### 3 Fazlı Doğrulma Dizisi (Autonomous Righting Sequence):
1. **Faz 1: Bacakları Toplama (Tuck):**
   - 8 bacağın tamamı gövde üstüne doğru kıvrılır (moment of inertia minimuma indirilir).
2. **Faz 2: Asimetrik İtiş (Asymmetric Kick):**
   - Gövdenin sol tarafındaki 4 bacak tam güçle zemine doğru açılarak gövdeyi sağ tarafa doğru devirir.
3. **Faz 3: Ayakları Açma ve Duruşa Geçme (Extend & Catch):**
   - Gövde yana doğru $90^\circ$ devrildiği anda sağ bacaklar yere temas eder ve robot 8 ayağının üzerine yaylanarak kalkar.
