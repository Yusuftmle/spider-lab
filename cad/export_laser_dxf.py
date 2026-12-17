"""
1:1 Lazer Kesim DXF Uretici (Fume Pleksi / PMMA Optik Pencereler)
-----------------------------------------------------------------
Tum olculer milimetre (mm, 1:1) cinsindendir.
Lazer kesim kerf payi (~0.10-0.15 mm) ve 3D baski buzulesmesi (~0.15-0.20 mm)
edge-case senaryolari icin her pencere 3 tolerans varyanti ile uretilir:
  - NOMINAL (-0.20 mm): FDM baski yuvasina rahat oturan birincil kesim
  - EXACT   (1:1)     : Kerf kompanzasyonlu lazer kesiciler / siki gecme icin
  - LOOSE   (-0.40 mm): Dar/sismis baskilar icin ekstra bosluklu yedek

Katmanlar:
  - CUT            (Renk 1 = Kirmizi): Lazer kesim hatti
  - INFO_NO_CUT    (Renk 4 = Camgobegi): Etiket/olcu bilgisi (kesilmez)

Kullanim:
  python -m cad.export_laser_dxf
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class WindowSpec:
    slug: str
    title: str
    exact_w_mm: float
    exact_h_mm: float
    corner_r_mm: float
    qty: int


# cad/parts.py icindeki birebir optik cerceve acikliklari
WINDOWS: Tuple[WindowSpec, ...] = (
    WindowSpec("01_f1_visor_glass", "F1 On Vizor Cam (1.5-2mm Koyu Fume PMMA)", 55.4, 23.4, 3.2, 1),
    WindowSpec("02_top_tof_window", "Ust Tavan ToF Penceresi (1.5-2mm Fume PMMA)", 9.2, 12.2, 0.4, 1),
    WindowSpec("03_side_tof_window", "Yan ToF Penceresi x2 (1.5-2mm Fume PMMA)", 13.0, 5.2, 0.4, 2),
    WindowSpec("04_diag_led_diffuser", "Ust Ikaz LED Difuzor x2 (1.5-2mm Sut/Fume PMMA)", 4.8, 3.4, 0.3, 2),
)

FIT_OFFSETS: Tuple[Tuple[str, float], ...] = (
    ("NOMINAL", -0.20),
    ("EXACT", 0.00),
    ("LOOSE", -0.40),
)


class _DxfWriter:
    """Minimal, her lazer yaziliminda (LightBurn, CorelDRAW, RDWorks, AutoCAD) acilan R12 ASCII DXF."""

    def __init__(self) -> None:
        self._entities: List[str] = []

    def add_line(self, x1: float, y1: float, x2: float, y2: float, layer: str = "CUT") -> None:
        self._entities.append(
            f"  0\nLINE\n  8\n{layer}\n"
            f" 10\n{x1:.4f}\n 20\n{y1:.4f}\n 30\n0.0\n"
            f" 11\n{x2:.4f}\n 21\n{y2:.4f}\n 31\n0.0"
        )

    def add_arc(self, cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, layer: str = "CUT") -> None:
        self._entities.append(
            f"  0\nARC\n  8\n{layer}\n"
            f" 10\n{cx:.4f}\n 20\n{cy:.4f}\n 30\n0.0\n"
            f" 40\n{r:.4f}\n 50\n{a0_deg:.4f}\n 51\n{a1_deg:.4f}"
        )

    def add_text(self, x: float, y: float, text: str, height: float = 2.0, layer: str = "INFO_NO_CUT") -> None:
        self._entities.append(
            f"  0\nTEXT\n  8\n{layer}\n"
            f" 10\n{x:.4f}\n 20\n{y:.4f}\n 30\n0.0\n"
            f" 40\n{height:.4f}\n  1\n{text}"
        )

    def add_rounded_rect(self, cx: float, cy: float, w: float, h: float, r: float, layer: str = "CUT") -> None:
        hw, hh = w / 2.0, h / 2.0
        r = max(0.0, min(r, hw - 0.05, hh - 0.05))
        if r <= 0.01:
            self.add_line(cx - hw, cy - hh, cx + hw, cy - hh, layer)
            self.add_line(cx + hw, cy - hh, cx + hw, cy + hh, layer)
            self.add_line(cx + hw, cy + hh, cx - hw, cy + hh, layer)
            self.add_line(cx - hw, cy + hh, cx - hw, cy - hh, layer)
            return
        # 4 kenar cizgisi + 4 kose yayi (saat yonunun tersine kapali kontur)
        self.add_line(cx - hw + r, cy - hh, cx + hw - r, cy - hh, layer)
        self.add_arc(cx + hw - r, cy - hh + r, r, 270.0, 360.0, layer)
        self.add_line(cx + hw, cy - hh + r, cx + hw, cy + hh - r, layer)
        self.add_arc(cx + hw - r, cy + hh - r, r, 0.0, 90.0, layer)
        self.add_line(cx + hw - r, cy + hh, cx - hw + r, cy + hh, layer)
        self.add_arc(cx - hw + r, cy + hh - r, r, 90.0, 180.0, layer)
        self.add_line(cx - hw, cy + hh - r, cx - hw, cy - hh + r, layer)
        self.add_arc(cx - hw + r, cy - hh + r, r, 180.0, 270.0, layer)

    def to_dxf_string(self) -> str:
        header = (
            "  0\nSECTION\n  2\nHEADER\n"
            "  9\n$INSUNITS\n 70\n4\n"  # 4 = Millimeters
            "  9\n$MEASUREMENT\n 70\n1\n"  # 1 = Metric
            "  0\nENDSEC\n"
            "  0\nSECTION\n  2\nTABLES\n"
            "  0\nTABLE\n  2\nLAYER\n 70\n2\n"
            "  0\nLAYER\n  2\nCUT\n 70\n0\n 62\n1\n  6\nCONTINUOUS\n"
            "  0\nLAYER\n  2\nINFO_NO_CUT\n 70\n0\n 62\n4\n  6\nCONTINUOUS\n"
            "  0\nENDTAB\n  0\nENDSEC\n"
            "  0\nSECTION\n  2\nENTITIES\n"
        )
        footer = "  0\nENDSEC\n  0\nEOF\n"
        return header + "\n".join(self._entities) + "\n" + footer


def export_all_laser_dxf(out_dir: Path | None = None) -> List[Path]:
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "outputs" / "laser_cut_dxf"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # 1. Her parca icin ayri DXF (3 tolerans varyanti yan yana)
    for spec in WINDOWS:
        dxf = _DxfWriter()
        cursor_x = 0.0
        dxf.add_text(0.0, spec.exact_h_mm / 2.0 + 6.0, f"{spec.title} (1:1 mm)", height=2.2)
        for fit_name, delta in FIT_OFFSETS:
            w = round(spec.exact_w_mm + delta, 2)
            h = round(spec.exact_h_mm + delta, 2)
            r = max(0.2, round(spec.corner_r_mm + delta * 0.5, 2))
            for q in range(spec.qty):
                cx = cursor_x + w / 2.0
                dxf.add_rounded_rect(cx, 0.0, w, h, r, layer="CUT")
                if q == 0:
                    dxf.add_text(cursor_x, -h / 2.0 - 4.0, f"{fit_name} {w:.1f}x{h:.1f} R{r:.1f}", height=1.6)
                cursor_x += w + 4.0
            cursor_x += 3.0
        p = out_dir / f"{spec.slug}.dxf"
        p.write_text(dxf.to_dxf_string(), encoding="ascii")
        written.append(p)

    # 2. Tek plaka (Tabelaciya gonderilecek hepsi-bir-arada paket: NOMINAL + yedek EXACT)
    nested = _DxfWriter()
    nested.add_text(0.0, 68.0, "SPIDER-LAB LASER CUT PACK (1.5-2mm Koyu Fume PMMA, 1:1 mm)", height=2.4)
    y_cursor = 48.0
    for fit_name, delta in (("NOMINAL", -0.20), ("EXACT", 0.00)):
        x_cursor = 0.0
        row_max_h = 0.0
        nested.add_text(0.0, y_cursor + 14.5, f"SET: {fit_name} ({delta:+.2f} mm)", height=1.8)
        for spec in WINDOWS:
            w = round(spec.exact_w_mm + delta, 2)
            h = round(spec.exact_h_mm + delta, 2)
            r = max(0.2, round(spec.corner_r_mm + delta * 0.5, 2))
            row_max_h = max(row_max_h, h)
            for _ in range(spec.qty):
                nested.add_rounded_rect(x_cursor + w / 2.0, y_cursor, w, h, r, layer="CUT")
                x_cursor += w + 4.0
        y_cursor -= max(28.0, row_max_h + 10.0)

    nested_path = out_dir / "00_ALL_WINDOWS_NESTED_SHEET.dxf"
    nested_path.write_text(nested.to_dxf_string(), encoding="ascii")
    written.append(nested_path)
    return written


if __name__ == "__main__":
    files = export_all_laser_dxf()
    for f in files:
        print(f"EXPORTED {f}")
