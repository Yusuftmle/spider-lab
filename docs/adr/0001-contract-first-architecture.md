# ADR 0001: Sözleşme-Öncelikli (Contract-First) Mimari

## Durum
Kabul Edildi

## Bağlam
Simülasyonda eğitilen robotik modellerin (RL politikalarının) tarayıcı ortamında çalıştırılmasında en sık karşılaşılan hata türü **train/serve skew** (eğitim ve sunum uyumsuzluğu) problemidir. Bu problem:
- Eklem indis sıralamasının simülasyon ve görselleştirici arasında farklı olması,
- Koordinat ekseni ve quaternion gösterimlerinin karışması,
- Gözlem normalizasyonu (ortalama, varyans) ve ölçekleme katsayılarının manuel kopyalanırken bozulması,
- Robot fizik parametreleri (kp, kd, kütle, limit) değiştikçe web tarafının güncellenmemesi
sebepleriyle politikanın web üzerinde kasılmasına, dengesini kaybetmesine veya patlamasına yol açar.

## Karar
Tüm sistem **Sözleşme-Öncelikli (Contract-First)** bir yaklaşımla inşa edilecektir:
1. `robot.yaml`, robotun eklem sırası, limitleri ve PD kazançları için **tek doğruluk kaynağı (Single Source of Truth)** olacaktır.
2. Politika web'e yalnızca **doğrulanabilir manifest + checksum** içeren bir artifact olarak aktarılacaktır.
3. Web çalışma zamanı, artifact'ın `robot_hash` değerini doğrulamadan politikayı yüklemeyi kesin olarak reddedecektir.
4. Python ve TypeScript arasındaki tüm veri transferi JSON Schema tarafından denetlenecektir.

## Sonuçlar
- **Artılar**: Sessiz bozulmalar (silent degradation) tamamen engellenir. Uyumsuz modeller hemen hata verir.
- **Eksiler**: Model dışa aktarma (export) aşamasında manifest oluşturma ve doğrulama ek adımları gerektirir.
