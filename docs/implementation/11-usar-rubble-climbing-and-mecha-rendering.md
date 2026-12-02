# 11 - USAR Enkaz Tırmanışı, Kademeli Tabliyeler ve Meka Görselleştirme Mimarisi

**Modül Kodu:** `DOCS-IMPL-11-USAR-CLIMBING`  
**Tarih:** 29 Ekim 2026  
**İlgili Modüller:** [`robots/hexapod_6leg/model.xml`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/robots/hexapod_6leg/model.xml), [`apps/web_demo/src/renderer.ts`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/apps/web_demo/src/renderer.ts), [`apps/web_demo/src/expert.ts`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/apps/web_demo/src/expert.ts), [`apps/web_demo/src/main.ts`](file:///c:/Users/hucks/OneDrive/Desktop/spider-robot/apps/web_demo/src/main.ts)  

---

## 1. MİMARİ HEDEF

Bu doküman, 6 bacaklı (18-DOF) biyomekanik Hexapod'un Kentsel Arama-Kurtarma (USAR) senaryolarında çökmüş bina tabliyelerini (`pancake collapse`), moloz kümelerini ve donatılı kolonları aşabilmesi için geliştirilen fiziksel ve görsel entegrasyon kurallarını tanımlar.

---

## 2. KADEMELİ TABLİYE VE DERİN TEMEL GEOMETRİSİ

### 2.1. Yüzey Normali Terslenmesi Koruması
MuJoCo temas çözücüsünde, zemin seviyesinde ($z=0$) duran çok ince kutular ayağın altına girdiğinde ve ayak derin penetrasyon yaptığında temas çerçevesi ters dönebilir (`con.frame[2] > 0`). Bu durum bacağın tabliyenin altına çekilmesine ve robotun takılmasına neden olur.

Çözüm olarak tüm tabliyeler ve molozlar gömülü temel kuralına (`z_bot = -0.30m`) bağlanmıştır:
$$\text{sz} = \frac{z_{\text{top}} - z_{\text{bot}}}{2} = \frac{z_{\text{top}} + 0.30}{2}$$
$$\text{pos}_z = z_{\text{top}} - \text{sz} = \frac{z_{\text{top}} - 0.30}{2}$$

Bu sayede kutunun alt yüzeyi yerin $30\text{ cm}$ altında kalır ve robotun temas ettiği tek yüzey daima kesin olarak yukarı bakan $+Z$ tavan yüzeyi olur.

### 2.2. Basamak Kot Dağılımı (6 Kademeli Enkaz Merdiveni)
Hexapod'un gövde açıklığı $52\text{ cm}$ ve femur uzunluğu $15\text{ cm}$ olduğu için, ardışık basamaklar arasındaki rıht farkı $\le 4.5\text{ cm}$ tutulmuştur:

| İsim | SimX (m) | Genişlik / Derinlik (m) | $z_{\text{top}}$ (m) | Rıht Yüksekliği ($\Delta z$) |
| :--- | :---: | :---: | :---: | :---: |
| `slab_step1` | $2.15$ | $0.44 \times 1.70$ | $+0.035$ | $3.5\text{ cm}$ |
| `slab_step2` | $2.45$ | $0.44 \times 1.70$ | $+0.075$ | $4.0\text{ cm}$ |
| `slab_step3` | $2.75$ | $0.44 \times 1.70$ | $+0.120$ | $4.5\text{ cm}$ |
| `slab_step4` | $3.05$ | $0.44 \times 1.70$ | $+0.170$ | $5.0\text{ cm}$ |
| `slab_step5` | $3.35$ | $0.44 \times 1.70$ | $+0.225$ | $5.5\text{ cm}$ |
| `slab_step6` | $3.65$ | $0.44 \times 1.70$ | $+0.280$ | $5.5\text{ cm}$ |
| `slab_floor2`| $4.20$ | $0.90 \times 1.90$ | $+0.300$ | $2.0\text{ cm}$ (2. Kat Platformu) |

---

## 3. THREE.JS VE MUJOCO DİNAMİK SENKRONİZASYONU

Three.js görsel katmanında ilkel kutuların fizik motorundaki katı cisimlerle birebir örtüşmesi için dönüşüm izomorfizmi uygulanır:

$$\mathbf{p}_{\text{three}} = \begin{bmatrix} -y_{\text{mj}} \\ z_{\text{mj}} \\ x_{\text{mj}} \end{bmatrix}, \quad \mathbf{R}_{\text{three}} = \mathbf{P} \mathbf{R}_{\text{mj}} \mathbf{P}^T$$

Burada $\mathbf{P} = \begin{bmatrix} 0 & -1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}$ temel permütasyon matrisidir.

```typescript
// renderer.ts içindeki birebir eşleme:
const boxGeo = new THREE.BoxGeometry(sy * 2, sz * 2, sx * 2);
const slab = new THREE.Mesh(boxGeo, obMats.mats[boxIdx % 3]);
slab.setRotationFromMatrix(rot);
slab.position.set(-simY, simZ, simX); // simZ = fiziksel MuJoCo merkezi
```

Bu matematiksel dönüşüm sayesinde Three.js görsel kutusunun üst yüzeyi $simZ + sz = z_{\text{top}}$ olur; MuJoCo temas yüzeyiyle $0.0\text{ mm}$ sıfır hata ile çakışır.

---

## 4. YÜKSEK ENKAZ AŞMA (HIGH-CLEARANCE SWING) KİNEMATİĞİ

Düz zemin yürüyüşündeki $\text{liftAmp} = 0.28$ değeri, basamak rıhtlarında ($4-5\text{ cm}$) bacağın basamağın dikey duvarına toslamasına yol açıyordu.

Geliştirilen tırmanış kinematik kuralları:
1. **Dinamik Savurma (Swing):** Taban kaldırma $\text{baseLift} = 0.42$'ye yükseltildi.
2. **Ön Bacak Açılımı (Front Reach):** L1 ve R1 ön bacaklarının kaldırma katsayısı $\%125$ yapıldı (`baseLift * 1.25`), diz açısı `deltaKnee = -lift * 0.35` ile içe bükülüp basamağın tavanına doğru uzatıldı.
3. **Arka Bacak Dikey İtişi (Stance Push):** L3 ve R3 arka bacakları basma fazında gövdeyi yukarı sürmek için `pushForce = 0.15` dikey kuvvet üretir.
4. **Tırmanış Hız Kilidi:** Robot $x > 1.8\text{ m}$ tırmanış bölgesine girdiğinde asgari ileri hız komutu $v_x \ge 0.36\text{ m/s}$ olarak korunur.

