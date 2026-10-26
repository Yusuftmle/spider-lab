# ADR 0003: Politik Doğrulama ve Parity (Eşdeğerlik) Testleri

## Durum
Kabul Edildi

## Bağlam
Python'da PyTorch/JAX ile hesaplanan bir sinir ağı ileri geçişi (forward pass), tarayıcıda TypeScript veya ONNX Runtime Web ile çalıştırıldığında kayan nokta (floating point) hassasiyeti ve matris çarpım kütüphaneleri farkından dolayı ufak sapmalar gösterebilir. Daha kötüsü, aktivasyon fonksiyonu (ELU/ReLU) ya da normalizasyon sıralaması yanlış kurgulanırsa robot tarayıcıda hemen yere yığılır.

## Karar
1. **Golden Parity Test**: Dışa aktarılan her politika artifact'ı için sentetik 1000 gözlem vektörü hem Python referansında hem de TypeScript/JS motorunda koşturulur. Maksimum mutlak fark (L-infinity error) $10^{-5}$ toleransının altında olmak zorundadır.
2. **SHA256 Checksum**:
   - `robot_hash`: `robot.yaml` içeriğinin SHA-256 özeti. Web tarafı sadece bu hash eşleşirse politikayı çalıştırır.
   - `weights_sha256`: Ağırlık tensörlerinin SHA-256 özeti. İndirilen modelin bozulmadığını garanti eder.

## Sonuçlar
- **Artılar**: CI aşamasında otomatik yakalanan parity hataları sayesinde canlı demoda "neden çalışmıyor" stresi yaşanmaz.
