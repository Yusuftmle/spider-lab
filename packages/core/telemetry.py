"""
Spider Robot & Hexapod Ar-Ge Telemetri ve Veri Kayıt Motoru.

Eğitim sırasında motor torkları, batarya voltaj çökmesi (voltage sag),
düşme oranları, hız ve kayıp (loss) metriklerini CSV ve JSON formatında
kaydederek hem bilimsel denetim hem de After Effects HUD / görselleştirme hattına
doğrudan veri besler.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrainingTelemetryLogger:
    """Yüksek hızlı, diske flush destekli CSV & JSON telemetri kaydedici."""

    DEFAULT_HEADERS = [
        "step",
        "elapsed_sec",
        "fps",
        "loss",
        "sag_pct",
        "v_eff",
        "avg_vx",
        "roll_deg_avg",
        "total_falls",
        "total_reflex_triggers",
        "stumble_count",
        "progress_pct",
    ]

    def __init__(self, run_name: str, output_dir: Optional[Path] = None, headers: Optional[List[str]] = None):
        if output_dir is None:
            workspace_root = Path(__file__).resolve().parent.parent.parent
            output_dir = workspace_root / "artifacts" / "telemetry"

        output_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir
        self.run_name = run_name
        self.headers = headers or self.DEFAULT_HEADERS

        self.csv_path = output_dir / f"{run_name}.csv"
        self.summary_path = output_dir / f"{run_name}_summary.json"

        self._file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.headers)
        self._file.flush()

        self.record_count = 0
        self.start_time = time.time()
        self.history: List[Dict[str, Any]] = []

    def log(self, metrics: Dict[str, Any]) -> None:
        """Tek bir telemetri satırı kaydeder ve diske yazar."""
        row = [metrics.get(h, 0.0) for h in self.headers]
        self._writer.writerow(row)
        self._file.flush()
        self.record_count += 1
        self.history.append(metrics)

    def close(self, extra_summary: Optional[Dict[str, Any]] = None) -> Path:
        """Dosyayı kapatır ve özet JSON raporunu oluşturur."""
        if not self._file.closed:
            self._file.close()

        total_time = time.time() - self.start_time
        summary = {
            "run_name": self.run_name,
            "total_records": self.record_count,
            "total_elapsed_sec": round(total_time, 2),
            "csv_file": str(self.csv_path),
        }

        if self.history:
            first = self.history[0]
            last = self.history[-1]
            summary["initial_loss"] = first.get("loss")
            summary["final_loss"] = last.get("loss")
            summary["max_sag_pct"] = max([r.get("sag_pct", 0) for r in self.history])
            summary["min_v_eff"] = min([r.get("v_eff", 12.0) for r in self.history])
            summary["final_falls"] = last.get("total_falls", 0)
            summary["final_reflexes"] = last.get("total_reflex_triggers", 0)

        if extra_summary:
            summary.update(extra_summary)

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return self.csv_path

