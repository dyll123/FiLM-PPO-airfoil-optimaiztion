"""Run a case-specific few-shot weight scan and compare it with NSGA-II.

This script fixes the target Cl and area bounds to one of the meta-test cases
    used in Table 7, sweeps the objective preference weights for few-shot
adaptation, and plots the resulting adapted RL Pareto front against the
same-case NSGA-II Pareto front recorded in
    results/table7_few_shot_vs_traditional_details.json.

Example:
    python scripts/run_case_fewshot_weight_scan.py --case 3
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TEXT = "#222222"
GRID = "#D9D9D9"
GREEN = "#138A36"
RED = "#D64B4B"
FEW_SHOT_DEFAULT_ADAPTATION_STEPS = (250, 500, 1000, 2000, 5000)
FIG11_STYLE = {
    "Few-shot adapted RL": ("triangle", GREEN),
    "NSGA-II": ("square", RED),
}
FIG11_METHODS = ("Few-shot adapted RL", "NSGA-II")
FIG11_LEGEND = (
    ("Few-shot adapted RL", "triangle", GREEN),
    ("NSGA-II", "square", RED),
)
AREA_SATURATION_EPS = 1.0e-8


@dataclass
class CaseCondition:
    target_cl: float
    ld_ratio: float
    area: float
    area_min_ratio: float
    area_max_ratio: float
    name: str


def safe_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def stem_float(value: float) -> str:
    text = "{:g}".format(float(value))
    return text.replace("-", "m").replace(".", "p")


def to_serializable(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {str(key): to_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(value) for value in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj


def tuple_dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and (a[0] > b[0] or a[1] > b[1])


def nondominated_points(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    finite = [point for point in points if all(math.isfinite(value) for value in point)]
    front = [
        point
        for point in finite
        if not any(other is not point and tuple_dominates(other, point) for other in finite)
    ]
    unique = []
    seen = set()
    for point in sorted(front):
        key = (round(point[0], 10), round(point[1], 10))
        if key not in seen:
            seen.add(key)
            unique.append(point)
    return unique


def hypervolume_2d(points: Sequence[tuple[float, float]], reference: tuple[float, float]) -> float:
    front = [
        point for point in nondominated_points(points)
        if point[0] > reference[0] and point[1] > reference[1]
    ]
    hv = 0.0
    previous_ld = float(reference[0])
    for ld_value, q_area in sorted(front, key=lambda point: point[0]):
        hv += max(0.0, ld_value - previous_ld) * max(0.0, q_area - reference[1])
        previous_ld = max(previous_ld, ld_value)
    return float(hv)


def coverage_rate(source: Sequence[tuple[float, float]], target: Sequence[tuple[float, float]]) -> float:
    if not target:
        return 0.0
    return float(sum(any(tuple_dominates(src, tgt) for src in source) for tgt in target) / len(target))


def write_fig11_source(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Method", "Source", "L/D", "q_area"])
        writer.writeheader()
        writer.writerows(rows)


def read_records_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def area_saturation_index(q_area: float) -> float:
    gap = max(50.0 - float(q_area), AREA_SATURATION_EPS)
    return math.log10(50.0 / gap)


def saturation_plot_rows(rows: Sequence[dict]) -> list[dict]:
    out = []
    for row in rows:
        q_area = safe_float(row.get("q_area"))
        ld_value = safe_float(row.get("L/D"))
        if not math.isfinite(q_area) or not math.isfinite(ld_value):
            continue
        gap = max(0.0, 50.0 - q_area)
        out.append(
            {
                "Method": row.get("Method"),
                "Source": row.get("Source", ""),
                "L/D": ld_value,
                "q_area": q_area,
                "Area gap": gap,
                "Area saturation index": area_saturation_index(q_area),
            }
        )
    return out


def write_fig11_saturation_source(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["Method", "Source", "L/D", "q_area", "Area gap", "Area saturation index"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scale_fn(domain: tuple[float, float], pixels: tuple[float, float]):
    d0, d1 = domain
    p0, p1 = pixels
    if d1 == d0:
        return lambda value: (p0 + p1) / 2.0
    return lambda value: p0 + (value - d0) / (d1 - d0) * (p1 - p0)


def triangle_points(cx: float, cy: float, size: float) -> list[tuple[float, float]]:
    return [(cx, cy - 1.25 * size), (cx - 1.15 * size, cy + size), (cx + 1.15 * size, cy + size)]


def marker_svg(x: float, y: float, marker: str, color: str, size: float = 8.0) -> str:
    if marker == "square":
        return (
            f'<rect x="{x - size:.2f}" y="{y - size:.2f}" width="{2 * size:.2f}" '
            f'height="{2 * size:.2f}" fill="{color}" fill-opacity="0.82" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )
    pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in triangle_points(x, y, size))
    return f'<polygon points="{pts}" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="1.5"/>'


def line_svg(points: Sequence[tuple[float, float]], color: str, width: float = 2.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width:.2f}" '
        'stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>'
    )


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def get_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_marker(draw, x: float, y: float, marker: str, color: str, size: float) -> None:
    fill = hex_to_rgb(color)
    if marker == "square":
        draw.rectangle((x - size, y - size, x + size, y + size), fill=fill, outline=fill)
        return
    draw.polygon(triangle_points(x, y, size), fill=fill, outline=fill)


def draw_fig11_png(
    path: Path,
    rows: Sequence[dict],
    title: str,
    domain: tuple[float, float, float, float],
) -> None:
    from PIL import Image, ImageDraw

    width, height = 1360, 760
    left, top, plot_w, plot_h = 115, 82, 1060, 500
    x_min, x_max, y_min, y_max = domain
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = get_font(25, True)
    label_font = get_font(22)
    tick_font = get_font(17)
    note_font = get_font(17)

    draw.rectangle((left, top, left + plot_w, top + plot_h), outline=hex_to_rgb(TEXT), width=2)
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        draw.line((px, top, px, top + plot_h), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((px, top + plot_h + 30), str(xtick), fill=TEXT, font=tick_font, anchor="mm")
    for ytick in range(int(y_min), int(y_max) + 1, 5):
        py = sy(float(ytick))
        draw.line((left, py, left + plot_w, py), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((left - 12, py), str(ytick), fill=TEXT, font=tick_font, anchor="rm")

    for method in FIG11_METHODS:
        marker, color = FIG11_STYLE[method]
        method_rows = sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["q_area"]))) for row in method_rows]
        if len(points) >= 2:
            draw.line(points, fill=hex_to_rgb(color) + (200,), width=3)
        for x, y in points:
            draw_marker(draw, x, y, marker, color, 7.5)

    draw.text((left + plot_w / 2, top - 35), title, fill=TEXT, font=title_font, anchor="mm")
    draw.text((left + plot_w / 2, top + plot_h + 70), "Lift-to-drag ratio L/D", fill=TEXT, font=label_font, anchor="mm")
    draw.text((left - 70, top - 24), "q_area", fill=TEXT, font=label_font, anchor="mm")

    lx, ly = 815, 615
    draw.rectangle((lx, ly, lx + 405, ly + 64), outline=hex_to_rgb(TEXT), fill="white", width=1)
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        draw_marker(draw, lx + 22, yy - 5, marker, color, 6.0)
        draw.text((lx + 45, yy), label, fill=TEXT, font=note_font, anchor="lm")
    image.save(path)


def draw_fig11_saturation_png(
    path: Path,
    rows: Sequence[dict],
    title: str,
    domain: tuple[float, float, float, float],
) -> None:
    from PIL import Image, ImageDraw

    width, height = 1360, 760
    left, top, plot_w, plot_h = 115, 82, 1060, 500
    x_min, x_max, y_min, y_max = domain
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = get_font(25, True)
    label_font = get_font(22)
    tick_font = get_font(17)
    note_font = get_font(16)

    draw.rectangle((left, top, left + plot_w, top + plot_h), outline=hex_to_rgb(TEXT), width=2)
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        draw.line((px, top, px, top + plot_h), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((px, top + plot_h + 30), str(xtick), fill=TEXT, font=tick_font, anchor="mm")
    tick_count = int(round((y_max - y_min) / 0.5)) + 1
    for i in range(tick_count):
        ytick = y_min + 0.5 * i
        py = sy(float(ytick))
        draw.line((left, py, left + plot_w, py), fill=hex_to_rgb(GRID) + (255,), width=1)
        label = f"{ytick:.1f}".rstrip("0").rstrip(".")
        draw.text((left - 12, py), label, fill=TEXT, font=tick_font, anchor="rm")

    for method in FIG11_METHODS:
        marker, color = FIG11_STYLE[method]
        method_rows = sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))
        points = [
            (sx(safe_float(row["L/D"])), sy(safe_float(row["Area saturation index"])))
            for row in method_rows
        ]
        if len(points) >= 2:
            draw.line(points, fill=hex_to_rgb(color) + (200,), width=3)
        for x, y in points:
            draw_marker(draw, x, y, marker, color, 7.5)

    note = "S_area = log10(50 / max(50 - q_area, 1e-8)); larger means closer to q_area=50."
    draw.text((left + plot_w / 2, top - 47), title, fill=TEXT, font=title_font, anchor="mm")
    draw.text((left + plot_w / 2, top - 18), note, fill=TEXT, font=note_font, anchor="mm")
    draw.text((left + plot_w / 2, top + plot_h + 70), "Lift-to-drag ratio L/D", fill=TEXT, font=label_font, anchor="mm")
    draw.text((left - 70, top - 24), "S_area", fill=TEXT, font=label_font, anchor="mm")

    lx, ly = 815, 615
    draw.rectangle((lx, ly, lx + 405, ly + 64), outline=hex_to_rgb(TEXT), fill="white", width=1)
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        draw_marker(draw, lx + 22, yy - 5, marker, color, 6.0)
        draw.text((lx + 45, yy), label, fill=TEXT, font=note_font, anchor="lm")
    image.save(path)


def write_fig11(
    path: Path,
    png_path: Path,
    rows: Sequence[dict],
    title: str = "Pareto front comparison in the L/D-q_area objective space",
) -> None:
    finite = [
        row for row in rows
        if safe_float(row.get("L/D")) == safe_float(row.get("L/D"))
        and safe_float(row.get("q_area")) == safe_float(row.get("q_area"))
    ]
    if not finite:
        raise ValueError("No finite rows available for plotting.")

    x_values = [safe_float(row["L/D"]) for row in finite]
    y_values = [safe_float(row["q_area"]) for row in finite]
    x_min = math.floor((min(x_values) - 1.0) / 5.0) * 5.0
    x_max = math.ceil((max(x_values) + 1.0) / 5.0) * 5.0
    y_min = math.floor((min(y_values) - 2.0) / 5.0) * 5.0
    y_max = math.ceil((max(y_values) + 1.0) / 5.0) * 5.0

    width, height = 1360, 760
    left, top, plot_w, plot_h = 115, 82, 1060, 500
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.title{font-size:25px;font-weight:700}.label{font-size:22px}.tick{font-size:17px}.note{font-size:17px}</style>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#222" stroke-width="1.5"/>',
    ]
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_h}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{top + plot_h + 30}" text-anchor="middle" class="tick">{xtick}</text>')
    for ytick in range(int(y_min), int(y_max) + 1, 5):
        py = sy(float(ytick))
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + plot_w}" y2="{py:.2f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{py + 5:.1f}" text-anchor="end" class="tick">{ytick}</text>')
    for method in FIG11_METHODS:
        marker, color = FIG11_STYLE[method]
        method_rows = sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["q_area"]))) for row in method_rows]
        if len(points) >= 2:
            parts.append(line_svg(points, color, 2.2))
        for x, y in points:
            parts.append(marker_svg(x, y, marker, color, 7.5))
    parts.append(f'<text x="{left + plot_w / 2}" y="{top - 35}" text-anchor="middle" class="title">{html.escape(title)}</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top + plot_h + 70}" text-anchor="middle" class="label">Lift-to-drag ratio L/D</text>')
    parts.append(f'<text x="{left - 70}" y="{top - 24}" text-anchor="middle" class="label">q_area</text>')

    lx, ly = 815, 615
    parts.append(f'<rect x="{lx}" y="{ly}" width="405" height="64" fill="white" stroke="#222" stroke-width="1.2"/>')
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        parts.append(marker_svg(lx + 22, yy - 5, marker, color, 6.0))
        parts.append(f'<text x="{lx + 45}" y="{yy}" class="note">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    draw_fig11_png(png_path, rows, title, (x_min, x_max, y_min, y_max))


def write_fig11_saturation(
    path: Path,
    png_path: Path,
    rows: Sequence[dict],
    title: str = "Pareto comparison with area saturation index",
) -> None:
    finite = [
        row for row in rows
        if math.isfinite(safe_float(row.get("L/D")))
        and math.isfinite(safe_float(row.get("Area saturation index")))
    ]
    if not finite:
        raise ValueError("No finite rows available for plotting.")

    x_values = [safe_float(row["L/D"]) for row in finite]
    y_values = [safe_float(row["Area saturation index"]) for row in finite]
    x_min = math.floor((min(x_values) - 1.0) / 5.0) * 5.0
    x_max = math.ceil((max(x_values) + 1.0) / 5.0) * 5.0
    y_min = math.floor((min(y_values) - 0.2) * 2.0) / 2.0
    y_max = math.ceil((max(y_values) + 0.2) * 2.0) / 2.0

    width, height = 1360, 760
    left, top, plot_w, plot_h = 115, 82, 1060, 500
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.title{font-size:25px;font-weight:700}.label{font-size:22px}.tick{font-size:17px}.note{font-size:16px}</style>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#222" stroke-width="1.5"/>',
    ]
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_h}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{top + plot_h + 30}" text-anchor="middle" class="tick">{xtick}</text>')
    tick_count = int(round((y_max - y_min) / 0.5)) + 1
    for i in range(tick_count):
        ytick = y_min + 0.5 * i
        py = sy(float(ytick))
        label = f"{ytick:.1f}".rstrip("0").rstrip(".")
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + plot_w}" y2="{py:.2f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{py + 5:.1f}" text-anchor="end" class="tick">{label}</text>')
    for method in FIG11_METHODS:
        marker, color = FIG11_STYLE[method]
        method_rows = sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))
        points = [
            (sx(safe_float(row["L/D"])), sy(safe_float(row["Area saturation index"])))
            for row in method_rows
        ]
        if len(points) >= 2:
            parts.append(line_svg(points, color, 2.2))
        for x, y in points:
            parts.append(marker_svg(x, y, marker, color, 7.5))
    note = "S_area = log10(50 / max(50 - q_area, 1e-8)); larger means closer to q_area=50."
    parts.append(f'<text x="{left + plot_w / 2}" y="{top - 47}" text-anchor="middle" class="title">{html.escape(title)}</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top - 18}" text-anchor="middle" class="note">{html.escape(note)}</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top + plot_h + 70}" text-anchor="middle" class="label">Lift-to-drag ratio L/D</text>')
    parts.append(f'<text x="{left - 70}" y="{top - 24}" text-anchor="middle" class="label">S_area</text>')

    lx, ly = 815, 615
    parts.append(f'<rect x="{lx}" y="{ly}" width="405" height="64" fill="white" stroke="#222" stroke-width="1.2"/>')
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        parts.append(marker_svg(lx + 22, yy - 5, marker, color, 6.0))
        parts.append(f'<text x="{lx + 45}" y="{yy}" class="note">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    draw_fig11_saturation_png(png_path, rows, title, (x_min, x_max, y_min, y_max))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run few-shot weight scan for one Table 7 case and compare with same-case NSGA-II."
    )
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=[round(0.30 + 0.05 * i, 2) for i in range(13)],
        help="L/D weights to scan. Area weight is 1 - L/D weight.",
    )
    parser.add_argument(
        "--adaptation-steps",
        type=int,
        nargs="*",
        default=list(FEW_SHOT_DEFAULT_ADAPTATION_STEPS),
    )
    parser.add_argument("--model-path", default="models/ppo_airfoil_conditional_film")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--features-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument(
        "--few-shot-trainable-mode",
        choices=["film-only", "film-head", "policy-tail", "policy-all"],
        default="film-head",
        help="Trainable parameter subset for few-shot adaptation.",
    )
    parser.add_argument("--few-shot-learning-rate", type=float, default=1e-5)
    parser.add_argument("--few-shot-clip-range", type=float, default=0.05)
    parser.add_argument("--few-shot-n-steps", type=int, default=250)
    parser.add_argument("--few-shot-batch-size", type=int, default=125)
    parser.add_argument("--few-shot-eval-rollouts", type=int, default=32)
    parser.add_argument("--few-shot-validation-rollouts", type=int, default=4)
    parser.add_argument("--few-shot-eval-random-start", action="store_true")
    parser.add_argument(
        "--few-shot-reward-mode",
        choices=["weighted-sum", "weighted_sum", "constrained-ld"],
        default="weighted-sum",
        help="Reward used during few-shot PPO adaptation.",
    )
    parser.add_argument(
        "--few-shot-q-area-floor",
        type=float,
        default=49.0,
        help="q_area threshold for constrained-ld few-shot reward and selection consistency.",
    )
    parser.add_argument("--few-shot-action-scale", type=float, default=0.005)
    parser.add_argument("--few-shot-random-start", action="store_true")
    parser.add_argument("--few-shot-reset-noise-scale", type=float, default=0.0)
    parser.add_argument(
        "--few-shot-eval-reset-noise-scale",
        type=float,
        default=None,
        help="Reset-noise scale for stochastic evaluation rollouts. Defaults to the training reset-noise scale.",
    )
    parser.add_argument("--few-shot-restarts", type=int, default=1)
    parser.add_argument("--few-shot-restart-seed", type=int, default=None)
    parser.add_argument(
        "--output-stem",
        default="",
        help="Optional output stem. Defaults to case{n}_fewshot_weight_scan_vs_nsga2, with suffixes for non-default modes.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Reuse saved case scan front CSVs and only regenerate figure/table outputs.",
    )
    return parser.parse_args()


def load_case_condition(results_dir: Path, case_index: int, condition_type=CaseCondition):
    details_path = results_dir / "table7_few_shot_vs_traditional_details.json"
    if not details_path.exists():
        details_path = results_dir / "table6_few_shot_vs_traditional_details.json"
    with details_path.open("r", encoding="utf-8") as handle:
        details = json.load(handle)

    item = details["traditional_details"][case_index - 1]
    condition = item["condition"]
    return condition_type(
        target_cl=float(condition["target_cl"]),
        ld_ratio=float(condition["ld_ratio"]),
        area=float(condition["area"]),
        area_min_ratio=float(condition["area_min_ratio"]),
        area_max_ratio=float(condition["area_max_ratio"]),
        name=str(condition["name"]),
    )


def load_case_nsga_front(results_dir: Path, case_index: int) -> list[dict]:
    details_path = results_dir / "table7_few_shot_vs_traditional_details.json"
    if not details_path.exists():
        details_path = results_dir / "table6_few_shot_vs_traditional_details.json"
    with details_path.open("r", encoding="utf-8") as handle:
        details = json.load(handle)
    return [
        {**row, "method": "NSGA-II", "source": "case{}_nsga2".format(case_index)}
        for row in details["traditional_details"][case_index - 1]["outputs"]["NSGA-II"]["pareto_front"]
    ]


def collect_case_scan_candidates(benchmark: dict, conditions: Sequence[EpisodeCondition]) -> list[dict]:
    candidates: list[dict] = []
    for weight_index, (condition, task) in enumerate(zip(conditions, benchmark["tasks"])):
        zero_run = task.get("zero_shot_candidate") or {
            "protocol": "zero_shot",
            "adaptation_steps": 0,
            "result": task.get("zero_shot"),
            "validation_score": task.get("zero_shot_validation_score"),
        }
        zero_record = collect_adaptation_checkpoint_record(
            zero_run,
            condition,
            weight_index,
            "zero_shot_step_0000",
        )
        if zero_record:
            candidates.append(zero_record)

        for run in task.get("few_shot", []):
            steps = int(run.get("adaptation_steps", 0))
            restart_index = int(run.get("restart_index", 0))
            record = collect_adaptation_checkpoint_record(
                run,
                condition,
                weight_index,
                "few_shot_r{:02d}_step_{:04d}".format(restart_index + 1, steps),
            )
            if record:
                record["restart_index"] = restart_index
                record["restart_seed"] = run.get("restart_seed")
                candidates.append(record)
    return candidates


def write_records_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "source",
        "weight_index",
        "condition_name",
        "target_cl",
        "ld_weight",
        "area_weight",
        "restart_index",
        "restart_seed",
        "adaptation_steps",
        "ld_mean",
        "q_area",
        "cl_cruise",
        "area",
        "cl_error_rel",
        "is_feasible_gate",
        "validation_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(to_serializable(rows))


def objective_points(rows: Sequence[dict]) -> list[tuple[float, float]]:
    points = []
    for row in rows:
        ld_value = safe_float(row.get("ld_mean"))
        q_area = safe_float(row.get("q_area"))
        if ld_value == ld_value and q_area == q_area:
            points.append((ld_value, q_area))
    return points


def write_metrics(path: Path, case_index: int, condition: EpisodeCondition, few_front: Sequence[dict], nsga_front: Sequence[dict]) -> None:
    few_points = objective_points(few_front)
    nsga_points = objective_points(nsga_front)
    all_points = few_points + nsga_points
    reference = (
        min(point[0] for point in all_points) - 0.5,
        min(point[1] for point in all_points) - 0.5,
    )
    nsga_hv = hypervolume_2d(nsga_points, reference)
    rows = []
    for method, points, other_points in [
        ("Few-shot adapted RL", few_points, nsga_points),
        ("NSGA-II", nsga_points, few_points),
    ]:
        hv = hypervolume_2d(points, reference)
        rows.append(
            {
                "Case": "Case {}".format(case_index),
                "Method": method,
                "target_cl": float(condition.target_cl),
                "Front size": len(points),
                "HV": hv,
                "HV/NSGA-II": hv / nsga_hv if nsga_hv > 0 else None,
                "Covers other": coverage_rate(points, other_points),
                "Covered by other": coverage_rate(other_points, points),
                "Best L/D": max(point[0] for point in points),
                "Best q_area": max(point[1] for point in points),
                "Reference L/D": reference[0],
                "Reference q_area": reference[1],
            }
        )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(few_front: Sequence[dict], nsga_front: Sequence[dict]) -> list[dict]:
    rows = []
    for method, front in [("Few-shot adapted RL", few_front), ("NSGA-II", nsga_front)]:
        for row in front:
            rows.append(
                {
                    "Method": method,
                    "Source": row.get("source", ""),
                    "L/D": safe_float(row.get("ld_mean")),
                    "q_area": safe_float(row.get("q_area")),
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    results_dir = (PROJECT_ROOT / args.results_dir).resolve()
    out_dir = results_dir / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    default_stem = "case{}_fewshot_weight_scan_vs_nsga2".format(args.case)
    if str(args.few_shot_trainable_mode) != "film-head":
        default_stem += "_{}".format(str(args.few_shot_trainable_mode).replace("-", "_"))
    normalized_reward_mode = str(args.few_shot_reward_mode).replace("_", "-")
    if normalized_reward_mode != "weighted-sum":
        default_stem += "_{}".format(normalized_reward_mode.replace("-", "_"))
    if abs(float(args.few_shot_action_scale) - 0.005) > 1.0e-12:
        default_stem += "_as{}".format(stem_float(args.few_shot_action_scale))
    if bool(args.few_shot_random_start):
        default_stem += "_random_start"
    if float(args.few_shot_reset_noise_scale) > 0.0:
        default_stem += "_noise{}".format(stem_float(args.few_shot_reset_noise_scale))
    if int(args.few_shot_restarts) != 1:
        default_stem += "_r{}".format(int(args.few_shot_restarts))
    if int(args.few_shot_eval_rollouts) != 32:
        default_stem += "_eval{}".format(int(args.few_shot_eval_rollouts))
    stem = str(args.output_stem or default_stem)

    base_condition = load_case_condition(results_dir, args.case)
    if args.render_only:
        few_front = read_records_csv(results_dir / "{}_few_shot_pareto_front.csv".format(stem))
        nsga_path = results_dir / "{}_nsga2_pareto_front.csv".format(stem)
        nsga_front = read_records_csv(nsga_path) if nsga_path.exists() else load_case_nsga_front(results_dir, args.case)
    else:
        global collect_adaptation_checkpoint_record
        from stable_baselines3 import PPO

        from post_train_analysis import (
            collect_adaptation_checkpoint_record as _collect_adaptation_checkpoint_record,
            extract_nondominated_front,
            make_weight_condition,
        )
        from src.optimization.multi_objective_env import EpisodeCondition
        from train_rl import (
            build_film_policy_kwargs,
            make_env,
            run_few_shot_adaptation_benchmark,
        )

        collect_adaptation_checkpoint_record = _collect_adaptation_checkpoint_record
        base_condition = load_case_condition(results_dir, args.case, EpisodeCondition)
        model_path = PROJECT_ROOT / args.model_path
        if not model_path.exists() and not Path(str(model_path) + ".zip").exists():
            raise FileNotFoundError("Trained model not found: {}".format(model_path))

        scan_conditions = [
            make_weight_condition(base_condition, weight_index, ld_weight)
            for weight_index, ld_weight in enumerate(args.weights)
        ]

        analysis_env = make_env(condition_pool=[base_condition], sample_condition_on_reset=False, training=False)
        film_policy_kwargs = build_film_policy_kwargs(
            analysis_env,
            features_dim=int(args.features_dim),
            hidden_dim=int(args.hidden_dim),
            pi_vf_hidden=(128, 128),
        )
        model = PPO.load(str(model_path))

        benchmark = run_few_shot_adaptation_benchmark(
            pretrained_model_path=str(model_path),
            pretrained_model=model,
            test_conditions=scan_conditions,
            film_policy_kwargs=film_policy_kwargs,
            adaptation_steps=args.adaptation_steps,
            scratch_steps=0,
            checkpoint_dir=str(PROJECT_ROOT / "models" / stem),
            include_from_scratch=False,
            few_shot_learning_rate=float(args.few_shot_learning_rate),
            few_shot_clip_range=float(args.few_shot_clip_range),
            few_shot_n_steps=int(args.few_shot_n_steps),
            few_shot_batch_size=int(args.few_shot_batch_size),
            few_shot_eval_rollouts=int(args.few_shot_eval_rollouts),
            few_shot_validation_rollouts=int(args.few_shot_validation_rollouts),
            few_shot_eval_random_start=bool(args.few_shot_eval_random_start),
            few_shot_trainable_mode=str(args.few_shot_trainable_mode),
            few_shot_reward_mode=str(args.few_shot_reward_mode),
            few_shot_q_area_floor=float(args.few_shot_q_area_floor),
            few_shot_action_scale=float(args.few_shot_action_scale),
            few_shot_random_start=bool(args.few_shot_random_start),
            few_shot_reset_noise_scale=float(args.few_shot_reset_noise_scale),
            few_shot_eval_reset_noise_scale=args.few_shot_eval_reset_noise_scale,
            few_shot_restarts=int(args.few_shot_restarts),
            few_shot_restart_seed=args.few_shot_restart_seed,
        )
        candidates = collect_case_scan_candidates(benchmark, scan_conditions)
        few_front = extract_nondominated_front(candidates)
        nsga_front = load_case_nsga_front(results_dir, args.case)

        with (results_dir / "{}.json".format(stem)).open("w", encoding="utf-8") as handle:
            json.dump(
                to_serializable(
                    {
                        "case": args.case,
                        "base_condition": asdict(base_condition),
                        "weights": [float(weight) for weight in args.weights],
                        "adaptation_steps": [int(step) for step in args.adaptation_steps],
                        "benchmark": benchmark,
                        "candidates": candidates,
                        "few_shot_pareto_front": few_front,
                        "nsga2_pareto_front": nsga_front,
                    }
                ),
                handle,
                ensure_ascii=False,
                indent=2,
            )

        write_records_csv(results_dir / "{}_candidates.csv".format(stem), candidates)
        write_records_csv(results_dir / "{}_few_shot_pareto_front.csv".format(stem), few_front)
        write_records_csv(results_dir / "{}_nsga2_pareto_front.csv".format(stem), nsga_front)
    write_metrics(out_dir / "{}_metrics.csv".format(stem), args.case, base_condition, few_front, nsga_front)

    rows = plot_rows(few_front, nsga_front)
    write_fig11_source(out_dir / "{}_source.csv".format(stem), rows)
    write_fig11(
        out_dir / "{}.svg".format(stem),
        out_dir / "{}.png".format(stem),
        rows,
        "Case {} few-shot weight scan versus NSGA-II (target Cl={:.6f})".format(args.case, base_condition.target_cl),
    )
    saturation_rows = saturation_plot_rows(rows)
    write_fig11_saturation_source(out_dir / "{}_saturation_index_source.csv".format(stem), saturation_rows)
    write_fig11_saturation(
        out_dir / "{}_saturation_index.svg".format(stem),
        out_dir / "{}_saturation_index.png".format(stem),
        saturation_rows,
        "Case {} Pareto comparison with area saturation index".format(args.case),
    )
    fig12_stem = "fig12_{}".format(stem)
    write_fig11_saturation_source(out_dir / "{}_saturation_index_source.csv".format(fig12_stem), saturation_rows)
    write_fig11_saturation(
        out_dir / "{}_saturation_index.svg".format(fig12_stem),
        out_dir / "{}_saturation_index.png".format(fig12_stem),
        saturation_rows,
        "Case {} Pareto comparison with area saturation index".format(args.case),
    )

    if not args.render_only:
        print("Saved:", results_dir / "{}.json".format(stem))
        print("Saved:", results_dir / "{}_candidates.csv".format(stem))
        print("Saved:", results_dir / "{}_few_shot_pareto_front.csv".format(stem))
    print("Saved:", out_dir / "{}_metrics.csv".format(stem))
    print("Saved:", out_dir / "{}.png".format(stem))
    print("Saved:", out_dir / "{}_saturation_index.png".format(stem))
    print("Saved:", out_dir / "{}_saturation_index.png".format(fig12_stem))


if __name__ == "__main__":
    main()
