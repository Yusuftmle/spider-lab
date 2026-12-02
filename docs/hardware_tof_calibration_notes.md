# VL53L8CX + STS3215 Fiziksel Kalibrasyon Notları (Sim-to-Real)

`apps/web_demo/src/sensor_filter.ts` içindeki enkoder açısı + 14 cm mesafe eşiği + Median-3 filtresi simülasyonda doğrulandı (`apps/web_demo/tests/sensor_filter.test.mjs`). Fiziksel donanım (ESP32-S3 + STS3215 + VL53L8CX) masaya konduğunda aşağıdaki 3 ince ayar kontrol edilmelidir:

1. **Zamanlama Kayması (Sync / Gecikme):**
   - Seri porttan STS3215 enkoder açısı okuma ile I2C/SPI üzerinden VL53L8CX verisi gelmesi arasında 15–30 ms fark olabilir.
   - Bacak hızlı kalkarken ToF bacağı enkoder eşiğinden 1 kare önce/sonra görebilir.
   - **Çözüm:** Açı eşiğini (`-0.55 rad`) biraz daha erken/güvenli bir değere çekmek veya maskeyi 1 kare daha uzun tutmak (hysteresis/hold).

2. **Kızılötesi Saçılma (Mixed Pixels):**
   - Gerçek ToF ışını ince bir lazer değil, koni şeklindedir. Parlak PLA/PETG veya metal yüzey koni kenarına girdiğinde bacak (`0.08 m`) ile duvar (`0.50 m`) arasında ara değer (`~0.18 m`) üretebilir.
   - **Çözüm:** Bacakların üst yüzeyini mat siyah basmak/kaplamak ve VL53L8CX'in döndürdüğü `target_status` (geçerli ölçüm) bayrağını kontrol etmek.

3. **Dişli Boşluğu (Backlash) ve Montaj Payı:**
   - 3B baskı toleransları ve servo dişli boşluğu nedeniyle bacak simülasyondan 1–2 cm farklı konumda durabilir.
   - **Çözüm:** Fiziksel montaj sonrası bacağı elle kaldırarak `14 cm` mesafe sınırını gerçek sensör çıktısına göre bir kez kalibre etmek.
