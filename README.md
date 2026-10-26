# Spider Robot / Spider Lab (v2)

Sözleşme-Öncelikli (Contract-First), Modüler ve Sim2Web Uyumlu Robotik RL Mimarisi.

---

## 🎯 Temel Felsefe
1. **Tek Doğruluk Kaynağı (Single Source of Truth)**: Robotun eklemleri, limitleri, PD kazançları ve kontrol frekansları sadece `robots/<robot>/robot.yaml` içinde tanımlanır.
2. **Ports & Adapters**: Fizik motoru (`PhysicsBackend`), sinir ağı çıkarım motoru (`PolicyRunner`) ve görselleştirici arayüzlerle ayrılmıştır.
3. **Train/Serve Skew Önleme**:
   - `robot_hash`: Web ortamı yalnızca robot spesifikasyon hash'i ile birebir uyuşan modelleri yükler.
   - `weights_sha256`: Ağırlık bütünlüğü doğrulanır.
   - `obs_spec`: Gözlem vektörü manifest sırası ve ölçekleriyle dinamik olarak kurulur.
4. **Golden Parity**: Python ve TypeScript çıkarım sonuçları $10^{-5}$ mutlak hata toleransı altındadır.

---

## 📂 Dizin Yapısı

```
spider-robot/
├── spec/                          # Tek doğruluk kaynağı
│   ├── schemas/                   # JSON Schema: robot, policy_artifact, experiment
│   └── conventions.md             # Eksenler, quaternion, SI birimleri, eklem sırası
├── robots/
│   └── quadruped_8dof/
│       ├── robot.yaml             # Eklem limitleri, kp/kd, default pose
│       └── model.xml              # MuJoCo MJCF model
├── packages/
│   ├── core/                      # Saf Python arayüzleri, protokoller, Registry
│   ├── backends/
│   │   └── cpu_reference/         # Deterministik referans fizik backend
│   ├── envs/                      # Ödül, sonlandırma ve gözlem terimleri
│   ├── export/                    # Manifest üretimi ve JSON dışa aktarma
│   └── web/                       # TypeScript arayüzleri ve JsonMlpPolicyRunner
├── configs/                       # Deney konfigürasyonları (YAML)
├── tests/                         # Schema, Registry ve Golden Parity testleri
├── docs/adr/                      # Mimari Karar Kayıtları (ADR)
└── .github/workflows/ci.yml       # Otomatik CI doğrulama hattı
```

---

## 🚀 Testleri Çalıştırma

### Python Testleri
```bash
pytest tests/test_schemas.py tests/test_registry.py -v
```

### Golden Parity Testi (Python vs Node.js / JS Inference)
```bash
pytest tests/test_parity.py -v -s
```
