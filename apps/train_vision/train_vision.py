"""
Vision Navigator CLI Training Script
Extreme Parkour / ANYmal standardında otonom görme ve engel aşma beynini eğitir.
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.vision_navigator.trainer import VisionNavigationTrainer


def main():
    print("\n" + "=" * 65)
    print("  [SPIDER LAB] VISION & OBSTACLE AVOIDANCE NAVIGATOR TRAINER")
    print("  (Standard: Extreme Parkour & ANYmal High-Level Pilot)")
    print("=" * 65)

    robot_yaml = WORKSPACE_ROOT / "robots" / "octopod_8leg" / "robot.yaml"
    out_dir = WORKSPACE_ROOT / "artifacts" / "policies"
    web_dir = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies"
    out_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    trainer = VisionNavigationTrainer(robot_yaml)

    t0 = time.time()
    trainer.train(epochs=50, batch_size=128, lr=3e-3)
    train_time = time.time() - t0

    # Dışa aktar
    art_path = out_dir / "policy_vision.json"
    web_path = web_dir / "policy_vision.json"

    trainer.export_artifact(art_path)
    trainer.export_artifact(web_path)

    print("\n" + "=" * 65)
    print(f"Vizyon Katmanı Başarıyla Eğitildi ve Dışa Aktarıldı! ({train_time:.1f}s)")
    print(f"Çıktı Yolu: {web_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
