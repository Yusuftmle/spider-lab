# ADR 0002: Ports and Adapters (Hexagonal Mimari)

## Durum
Kabul Edildi

## Bağlam
Fizik motorları (MuJoCo, MuJoCo MJX, NVIDIA Warp, Rapier, CPU Reference) ve web inference kütüphaneleri (Saf JS-MLP, ONNX Runtime Web, WebGPU) hızla evrilmektedir. Çekirdek RL ve kontrol döngülerinin belirli bir kütüphaneye sıkı sıkıya bağlanması, motor değişikliklerinde tüm kod tabanının yeniden yazılmasını gerektirir.

## Karar
1. **Python tarafında**: `PhysicsBackend` bir protokol (interface) olarak tanımlanır. Çekirdek ortam (`core`) fizik motorunu bilmez; `step` ve `reset` metodları üzerinden haberleşir.
2. **Web tarafında**: `PhysicsPort` ve `PolicyPort` arayüzleri kullanılır. MuJoCo WASM, Rapier veya Three.js bu portları implemente eden adaptörlerdir.
3. **Eklenti Mimarisi**: Tüm ödül, gözlem, sonlandırma ve perturbasyon terimleri bağımsız eklentiler (plugins) olarak `Registry` üzerinden dinamik olarak bağlanır.

## Sonuçlar
- **Artılar**: GPU olmayan makinelerde deterministik `cpu_reference` ile test yapılabilir; Colab veya RTX GPU'da MJX/Warp devreye sokulabilir. Çekirdek mantık hiç değişmez.
- **Eksiler**: Katmanlar arası küçük bir soyutlama maliyeti.
