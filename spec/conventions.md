# Spider Robot Conventions & Contracts

Bu doküman, simülasyon (Python/MuJoCo/Warp) ve web (TypeScript/Three.js) ortamları arasındaki ortak koordinat, veri yapısı ve sıra kurallarını tanımlar.

---

## 1. Koordinat Sistemleri ve Eksenler

| Sistem | Yukarı (Up) | İleri (Forward) | Sağ/Sol (Lateral) | Handedness |
| :--- | :--- | :--- | :--- | :--- |
| **Simülasyon (MuJoCo/Warp)** | `+Z` | `+X` | `+Y` (Sol), `-Y` (Sağ) | Sağ-el (Right-handed) |
| **Görselleştirme (Three.js)** | `+Y` | `+Z` veya `-Z` (Kamera/Model) | `+X` (Sağ) | Sağ-el (Right-handed) |

### Sim2Web Eksen Dönüşümü
Three.js ortamında simülasyondan gelen durum verileri (position, linear velocity vb.) yalnızca görsel adaptörde dönüştürülür:
```typescript
// MuJoCo [x, y, z] -> Three.js [x_vis, y_vis, z_vis]
// Sim: Z-up, X-fwd, Y-left
// Web: Y-up, Z-fwd/back, X-right
const x_vis = -sim_y;
const y_vis = sim_z;
const z_vis = sim_x;
```

---

## 2. Quaternion Temsili

- **MuJoCo / MJX**: `[w, x, y, z]` (Scalar-first)
- **Three.js**: `[x, y, z, w]` (Scalar-last)
- **Kural**: Ağ ve spec seviyesinde quaternion aktarımı daima `[w, x, y, z]` olarak kabul edilir. Three.js adaptörü `new THREE.Quaternion(x, y, z, w)` çağrırken sıralamayı açıkça çevirir.

---

## 3. Birimler (SI)

- **Mesafe / Konum**: Metre ($m$)
- **Açı / Eklem Konumu**: Radyan ($rad$)
- **Hız**: $m/s$ ve $rad/s$
- **Kuvvet / Tork**: Newton ($N$) ve Newton-metre ($N\cdot m$)
- **Zaman**: Saniye ($s$)
- **Kütle**: Kilogram ($kg$)

---

## 4. Eklem ve Serbestlik Derecesi (Joint Ordering)

1. **Tek Doğruluk Kaynağı**: Eklem sırası **yalnızca** `robot.yaml` içindeki `joints` listesinin sırasıdır.
2. **Kural**: Tüm gözlem vektörleri (`joint_pos_rel`, `joint_vel`), aksiyon çıktıları ve PD hedef vektörleri bu sırayı birebir takip etmek zorundadır.
3. **Örnek (Quadruped 8-DOF)**:
   - Index 0: `FL_hip` (Front-Left Hip)
   - Index 1: `FL_knee` (Front-Left Knee)
   - Index 2: `FR_hip` (Front-Right Hip)
   - Index 3: `FR_knee` (Front-Right Knee)
   - Index 4: `RL_hip` (Rear-Left Hip)
   - Index 5: `RL_knee` (Rear-Left Knee)
   - Index 6: `RR_hip` (Rear-Right Hip)
   - Index 7: `RR_knee` (Rear-Right Knee)

---

## 5. Zaman Adımları ve Frekanslar

- **Physics Step ($dt_{physics}$)**: Genellikle `0.005 s` ($200\text{ Hz}$).
- **Decimation ($N$)**: Genellikle `4`.
- **Policy Control Step ($dt_{policy}$)**: $dt_{physics} \times N = 0.020 s$ ($50\text{ Hz}$).
- **Tarayıcı Accumulator Kuralı**:
  - Web render döngüsü `requestAnimationFrame` ($60\text{ Hz}$ / $120\text{ Hz}$ / değişken) ile çalışır.
  - Sabit zaman adımlı akümülatör (fixed timestep accumulator) kullanılır.
  - Maksimum substep sınırı: 4 adım (Spiral of death önleme).
  - Sekme arka plana geçtiğinde (`visibilitychange`) simülasyon duraklatılır (pause).

---

## 6. Gözlem ve Aksiyon Sözleşmesi

- **Gözlem Normalizasyonu**:
  $$x_{norm} = \text{clip}\left(\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, -5.0, 5.0\right)$$
  Buradaki $\mu$, $\sigma^2$ ve $\epsilon$ değerleri doğrudan artifact `normalizer` objesinden okunur.
- **Aksiyon Hedefi**:
  $$q_{target} = q_{default} + a \times \text{action\_scale}$$
  $a \in [-1.0, 1.0]$ sınırına kırpılır (clamped).
