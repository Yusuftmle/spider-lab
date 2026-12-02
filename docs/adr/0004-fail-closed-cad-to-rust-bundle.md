# ADR 0004: Fail-Closed CAD-to-Rust Unified Robot Bundle

## Durum
Kabul Edildi

## Bağlam
Önceki adımlarda (ADR 0001–0003) RL eğitimi ile Web Demo arasındaki `robot.yaml` / `policy.json` parity sözleşmesi kurulmuştu; ancak:
1. CAD üretimi (`cad/`), fizik doğrulaması (`verify_cad_physics.py`), kurulum kitapçığı/BOM (`manual_generator.py`), RL politikası (`apps/train_cli`) ve gerçek donanım kontrolü birbirinden kopuk çalışıyordu.
2. Parça geometrisinde unutulan bir `5.80 mm` M3 somun cebi, eksik `Passive_Horn_01` yatağı, RF kapakta yanlışlıkla seçilen `PETG-CF`, `180×180 mm` tablayı aşan STL veya güncel olmayan bir `PHYSICS_REPORT.json` sessizce geçebiliyordu.
3. Yeni bir robot morfolojisi (ör. `quadruped`, `biped`, farklı ölçülerde `hexapod`) eklendiğinde donanım/CAD/RL/kontrol yazılımı tek merkezden değiştirilemiyordu.

## Karar
1. **Tek Giriş Blueprint (`robots/bundles/<id>/blueprint.yaml`)**: Morfoloji arketipi, donanım katalog bileşenleri, CAD ölçüleri, filament atamaları, DfAM gereksinimleri, fizik kapıları ve RL sözleşmesi tek şemada (`robot_blueprint.schema.json`, `additionalProperties: false`) tanımlanır.
2. **5 Katmanlı Fail-Closed Sözleşme Kapısı**:
   - **Kapı 1 (Blueprint & Katalog & Malzeme)**: Eksik alan, uyumsuz sensör/kontrolcü, yük taşıyan parçada `PLA`, RF kapakta `PETG-CF` veya nozul katı olmayan duvar kalınlığı `BlueprintSchemaError` / `MaterialContractError` ile anında durdurulur.
   - **Kapı 2 (DfAM & 180×180 Tabla)**: Her parça BRep düzeyinde zorunlu cep/kanal hacim eksiltmesi ve STL watertight + `Z_min = 0.0` + tabla sınırı testinden geçer (`DfamContractError` / `PlateOverflowError`).
   - **Kapı 3 (1:1 MuJoCo + BAM Fizik)**: Güncel `model.xml` hash'ine bağlı 4 aşamalı tork/darbe/200-poz çarpışma raporu `all_passed == true` olmadan mühür atılamaz (`PhysicsGateError`).
   - **Kapı 4 (Kitapçık & BOM Bütünlüğü)**: `KURULUM_KITAPCIGI.html`, `.md`, `BOM.csv` ve referans edilen her görsel diskte mevcut olmalıdır (`BundleSealError`).
   - **Kapı 5 (Golden Parity & Mühür)**: Python/JS/Rust çıkarım farkı `< 1e-5` ve tüm çıktıların SHA-256 özeti `bundle.seal.json` içinde mühürlenir (`ParityGateError` / `BundleSealError`).
3. **`microduck` Tarzı 3'lü İzole Rust Servis Mimarisi (`runtime_rust/`)**:
   - `robotd` (50 Hz motor ve güvenlik otoritesi — yalnızca bu süreç `ActuatorBus`'a dokunur), `sensord` (izole IMU/ToF/Termal), `linkd` (Web/Gamepad/Ajan ağ geçidi) ve `robotctl` (teşhis ve doğrulama CLI'ı).
   - İletişim JSON-RPC 2.0 NDJSON + `#[serde(deny_unknown_fields)]` ile fail-closed çalışır (Linux/Pi5'te Unix Socket, Windows/geliştirmede TCP loopback).
   - `robotd` açılışta `bundle.seal.json` ve `robot_hash` mührünü doğrulamadan motorlara güç vermez (`BootGateError`).

## Sonuçlar
- Yeni bir robot yapmak yalnızca yeni bir `blueprint.yaml` + gerekiyorsa bir `cad/archetypes/` modülü eklemeye indirgenir; Rust kontrol çekirdeği kod değişikliği olmadan yeni robotun eklem sayısını, limitlerini ve politikasını yükler.
- Unutulan herhangi bir mekanik veya yazılımsal sözleşme baskı ve motor komutu öncesinde yakalanır.
