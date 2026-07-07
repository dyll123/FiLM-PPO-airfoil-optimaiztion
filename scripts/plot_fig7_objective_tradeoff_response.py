"""Plot Fig. 7 from the RL objective-weight scan.

Input:
    results/conditional_policy_evaluation.json
    results/rl_weight_scan_candidates.json
    results/pareto_sampling_summary.json

Outputs:
    results/paper_figures/fig7_objective_tradeoff_response.svg
    results/paper_figures/fig7_objective_tradeoff_response.png
    results/paper_figures/fig7_objective_tradeoff_response_source.csv

The same figure is also written to fig7_conditional_response.* so the manuscript
Figure 7 file name points to the current objective trade-off version.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Callable, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "paper_figures"

BLUE = "#0B57E3"
LIGHT_BLUE = "#A7B3FF"
ORANGE = "#D97706"
GREEN = "#138A36"
GRAY = "#707070"
LIGHT_GRAY = "#D9D9D9"
TEXT = "#222222"


def finite_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def load_summary(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def reported_design(run: dict) -> dict:
    return run.get("reported_best_design") or run.get("best_feasible_design") or run.get("best_reward_design") or {}


def load_condition_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    rows = []
    for item in data:
        condition = item.get("condition", {})
        designs = [reported_design(run) for run in item.get("runs", [])]
        designs = [design for design in designs if design]
        if not designs:
            continue
        rows.append(
            {
                "condition": condition.get("name", ""),
                "target_cl": finite_float(condition.get("target_cl")),
                "achieved_cl": mean(finite_float(design.get("cl_cruise")) for design in designs),
                "abs_cl_error": mean(abs(finite_float(design.get("cl_error_rel"))) for design in designs),
            }
        )
    return rows


def load_reported_best_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    rows = []
    for item in data:
        source = str(item.get("source", ""))
        if "reported_best" not in source:
            continue
        condition = item.get("condition", {}) or {}
        rows.append(
            {
                "source": source,
                "weight_index": int(item.get("weight_index", 0)),
                "ld_weight": finite_float(item.get("ld_weight", condition.get("ld_ratio"))),
                "area_weight": finite_float(item.get("area_weight", condition.get("area"))),
                "target_cl": finite_float(item.get("target_cl", condition.get("target_cl"))),
                "area_min_ratio": finite_float(condition.get("area_min_ratio")),
                "area_max_ratio": finite_float(condition.get("area_max_ratio")),
                "ld_mean": finite_float(item.get("ld_mean")),
                "q_area": finite_float(item.get("q_area")),
                "cl_error_rel": finite_float(item.get("cl_error_rel")),
                "reward": finite_float(item.get("reward"), -1e9),
                "weighted_sum": finite_float(item.get("weighted_sum")),
                "gate_total": finite_float(item.get("gate_total")),
                "is_feasible_gate": bool(item.get("is_feasible_gate", False)),
            }
        )
    return rows


def group_mean(rows: Sequence[dict], key: str, value: str) -> list[tuple[float, float]]:
    grouped: dict[float, list[float]] = {}
    for row in rows:
        grouped.setdefault(float(row[key]), []).append(float(row[value]))
    return [(x, mean(grouped[x])) for x in sorted(grouped)]


def select_best_by_weight(rows: Sequence[dict]) -> list[dict]:
    grouped: dict[float, list[dict]] = {}
    for row in rows:
        grouped.setdefault(float(row["ld_weight"]), []).append(row)

    selected = []
    for weight in sorted(grouped):
        candidates = [row for row in grouped[weight] if row["is_feasible_gate"]]
        if not candidates:
            candidates = grouped[weight]
        best = max(candidates, key=lambda row: float(row["reward"]))
        item = dict(best)
        item["selected_best"] = True
        item["reported_best_count"] = len(grouped[weight])
        item["feasible_reported_best_count"] = sum(1 for row in grouped[weight] if row["is_feasible_gate"])
        selected.append(item)
    return selected


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def stats_by_weight(rows: Sequence[dict], value_key: str) -> list[dict]:
    grouped: dict[float, list[float]] = {}
    for row in rows:
        grouped.setdefault(float(row["ld_weight"]), []).append(float(row[value_key]))
    stats = []
    for weight in sorted(grouped):
        values = grouped[weight]
        stats.append(
            {
                "ld_weight": weight,
                "area_weight": 1.0 - weight,
                "p10": percentile(values, 0.10),
                "p50": median(values),
                "p90": percentile(values, 0.90),
            }
        )
    return stats


def metric_domain(stats: Sequence[dict], selected: Sequence[dict], selected_key: str, min_span: float = 6.0) -> tuple[float, float]:
    values = []
    for item in stats:
        values.extend([float(item["p10"]), float(item["p50"]), float(item["p90"])])
    values.extend(float(row[selected_key]) for row in selected)
    finite = [value for value in values if value == value]
    if not finite:
        return (0.0, max(1.0, min_span))
    lo, hi = min(finite), max(finite)
    span = max(hi - lo, min_span)
    pad = span * 0.10
    return lo - pad, hi + pad


def nice_ticks(domain: tuple[float, float], target_count: int = 5) -> list[float]:
    lo, hi = domain
    span = max(hi - lo, 1e-9)
    raw_step = span / max(target_count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(candidate * magnitude for candidate in (1, 2, 2.5, 5, 10) if candidate * magnitude >= raw_step)
    start = math.ceil(lo / step) * step
    ticks = []
    value = start
    while value <= hi + 1e-9:
        ticks.append(round(value, 8))
        value += step
    if len(ticks) < 2:
        ticks = [lo, (lo + hi) / 2.0, hi]
    return ticks


def save_source_csv(path: Path, rows: Sequence[dict], selected: Sequence[dict]) -> None:
    selected_keys = {(row["ld_weight"], row["source"]) for row in selected}
    fields = [
        "source",
        "weight_index",
        "ld_weight",
        "area_weight",
        "target_cl",
        "area_min_ratio",
        "area_max_ratio",
        "ld_mean",
        "q_area",
        "cl_error_rel",
        "reward",
        "weighted_sum",
        "gate_total",
        "is_feasible_gate",
        "selected_best",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {field: row.get(field, "") for field in fields}
            out["selected_best"] = (row["ld_weight"], row["source"]) in selected_keys
            writer.writerow(out)


def scale_fn(domain: tuple[float, float], pixels: tuple[float, float]) -> Callable[[float], float]:
    d0, d1 = domain
    p0, p1 = pixels
    return lambda value: p0 + (value - d0) / (d1 - d0) * (p1 - p0)


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    named = {
        "white": "#FFFFFF",
        "black": "#000000",
        "none": "#000000",
    }
    color = named.get(color.lower(), color)
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{max(0, min(255, value)):02X}" for value in rgb)


def mix(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return rgb_to_hex(
        (
            round(r1 + (r2 - r1) * t),
            round(g1 + (g2 - g1) * t),
            round(b1 + (b2 - b1) * t),
        )
    )


def weight_color(weight: float) -> str:
    weight = max(0.0, min(1.0, float(weight)))
    if weight <= 0.5:
        return mix(GREEN, ORANGE, weight / 0.5)
    return mix(ORANGE, BLUE, (weight - 0.5) / 0.5)


def circle(cx: float, cy: float, r: float, fill: str, stroke: str = "none", opacity: float = 1.0, width: float = 1.2) -> str:
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width:.2f}" opacity="{opacity:.3f}"/>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.4, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{width:.2f}"{dash_attr}/>'
    )


def polyline(points: Sequence[tuple[float, float]], stroke: str, width: float = 2.6, dash: str = "") -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{coords}" fill="none" stroke="{stroke}" stroke-width="{width:.2f}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'


def polygon(points: Sequence[tuple[float, float]], fill: str, opacity: float = 1.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polygon points="{coords}" fill="{fill}" opacity="{opacity:.3f}"/>'


def panel_axes(
    x: float,
    y: float,
    w: float,
    h: float,
    x_ticks: Sequence[float],
    y_ticks: Sequence[float],
    sx: Callable[[float], float],
    sy: Callable[[float], float],
    x_label: str,
    y_label: str,
    panel_label: str,
    title: str,
    x_format: Callable[[float], str] = lambda value: f"{value:g}",
    y_format: Callable[[float], str] = lambda value: f"{value:g}",
) -> str:
    parts = []
    if panel_label:
        parts.append(f'<text x="{x:.2f}" y="{y - 28:.2f}" class="panel">{panel_label}</text>')
    if title:
        parts.append(f'<text x="{x + 32:.2f}" y="{y - 28:.2f}" class="panel-title">{title}</text>')
    for tick in x_ticks:
        px = sx(tick)
        parts.append(line(px, y, px, y + h, LIGHT_GRAY, 1.0))
        parts.append(f'<text x="{px:.2f}" y="{y + h + 34:.2f}" text-anchor="middle" class="tick">{x_format(tick)}</text>')
    for tick in y_ticks:
        py = sy(tick)
        parts.append(line(x, py, x + w, py, LIGHT_GRAY, 1.0))
        parts.append(f'<text x="{x - 14:.2f}" y="{py + 5:.2f}" text-anchor="end" class="tick">{y_format(tick)}</text>')
    parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="none" stroke="#222" stroke-width="1.8"/>')
    parts.append(f'<text x="{x + w / 2:.2f}" y="{y + h + 70:.2f}" text-anchor="middle" class="label">{x_label}</text>')
    parts.append(
        f'<text x="{x - 72:.2f}" y="{y + h / 2:.2f}" transform="rotate(-90 {x - 72:.2f} {y + h / 2:.2f})" '
        f'text-anchor="middle" class="label">{y_label}</text>'
    )
    return "\n".join(parts)


def jitter_for_source(row: dict, magnitude: float) -> float:
    source = str(row.get("source", ""))
    if source == "deterministic_reported_best":
        return 0.0
    suffix = source.rsplit("_", 1)[-1]
    try:
        index = int(suffix)
    except Exception:
        index = row.get("weight_index", 0)
    return ((index % 7) - 3) / 3.0 * magnitude


def jitter_for_condition(row: dict, magnitude: float) -> float:
    text = str(row.get("condition", ""))
    if "_w0.40" in text:
        weight_offset = -0.36
    elif "_w0.80" in text:
        weight_offset = 0.36
    else:
        weight_offset = 0.0
    area_offset = -0.16 if "_a0.975" in text else 0.16
    return magnitude * (weight_offset + area_offset)


def write_svg(path: Path, rows: Sequence[dict], selected: Sequence[dict], condition_rows: Sequence[dict], summary: dict) -> None:
    width, height = 1560, 690
    top = 78
    panel_w, panel_h = 360, 330
    gap = 105
    x0 = 135
    panels = [(x0, top), (x0 + panel_w + gap, top), (x0 + 2 * (panel_w + gap), top)]

    ld_stats = stats_by_weight(rows, "ld_mean")
    q_stats = stats_by_weight(rows, "q_area")
    q_stats_by_area = sorted(q_stats, key=lambda item: float(item["area_weight"]))
    selected_by_ld_weight = sorted(selected, key=lambda row: float(row["ld_weight"]))
    selected_by_area_weight = sorted(selected, key=lambda row: float(row["area_weight"]))
    ld_domain = metric_domain(ld_stats, selected_by_ld_weight, "ld_mean", min_span=8.0)
    q_domain = metric_domain(q_stats, selected_by_area_weight, "q_area", min_span=6.0)
    ld_ticks = nice_ticks(ld_domain, target_count=6)
    q_ticks = nice_ticks(q_domain)

    a_sx = scale_fn((0.715, 0.792), (panels[0][0], panels[0][0] + panel_w))
    a_sy = scale_fn((0.705, 0.802), (panels[0][1] + panel_h, panels[0][1]))
    b_sx = scale_fn((-0.02, 1.02), (panels[1][0], panels[1][0] + panel_w))
    b_sy = scale_fn(ld_domain, (panels[1][1] + panel_h, panels[1][1]))
    c_sx = scale_fn((-0.02, 1.02), (panels[2][0], panels[2][0] + panel_w))
    c_sy = scale_fn(q_domain, (panels[2][1] + panel_h, panels[2][1]))

    base = summary.get("base_condition", {})
    target_cl = finite_float(base.get("target_cl"), finite_float(rows[0]["target_cl"] if rows else 0.0))
    area_min = finite_float(base.get("area_min_ratio"), finite_float(rows[0]["area_min_ratio"] if rows else 0.0))
    area_max = finite_float(base.get("area_max_ratio"), finite_float(rows[0]["area_max_ratio"] if rows else 0.0))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f"""<style>
text {{ font-family: Arial, Helvetica, sans-serif; fill: {TEXT}; }}
.title {{ font-size: 33px; font-weight: 700; }}
.subtitle {{ font-size: 18px; }}
.panel {{ font-size: 26px; font-weight: 700; }}
.panel-title {{ font-size: 22px; font-weight: 600; }}
.label {{ font-size: 25px; }}
.tick {{ font-size: 20px; }}
.note {{ font-size: 18px; }}
.subcaption {{ font-size: 21px; font-weight: 600; }}
</style>""",
    ]

    target_values = sorted({float(row["target_cl"]) for row in condition_rows})
    parts.append(panel_axes(*panels[0], panel_w, panel_h, target_values, [0.72, 0.75, 0.78, 0.80], a_sx, a_sy, "Target Cl", "Achieved Cl", "", "", x_format=lambda value: f"{value:.3f}", y_format=lambda value: f"{value:.2f}"))
    parts.append(panel_axes(*panels[1], panel_w, panel_h, [0, 0.25, 0.5, 0.75, 1.0], ld_ticks, b_sx, b_sy, "L/D weight", "Mean L/D", "", "", x_format=lambda value: f"{value:.2g}", y_format=lambda value: f"{value:.0f}"))
    parts.append(panel_axes(*panels[2], panel_w, panel_h, [0, 0.25, 0.5, 0.75, 1.0], q_ticks, c_sx, c_sy, "Area weight", "q_area", "", "", x_format=lambda value: f"{value:.2g}", y_format=lambda value: f"{value:.0f}"))
    subcaption_y = top + panel_h + 118
    parts.append(f'<text x="{panels[0][0] + panel_w / 2:.2f}" y="{subcaption_y:.2f}" text-anchor="middle" class="subcaption">(a)</text>')
    parts.append(f'<text x="{panels[1][0] + panel_w / 2:.2f}" y="{subcaption_y:.2f}" text-anchor="middle" class="subcaption">(b)</text>')
    parts.append(f'<text x="{panels[2][0] + panel_w / 2:.2f}" y="{subcaption_y:.2f}" text-anchor="middle" class="subcaption">(c)</text>')

    # Panel A: target-lift tracking from the condition-pool evaluation.
    parts.append(line(a_sx(0.715), a_sy(0.715), a_sx(0.792), a_sy(0.792), "#222", 2.0, "8 7"))
    for row in condition_rows:
        parts.append(
            circle(
                a_sx(row["target_cl"] + jitter_for_condition(row, 0.003)),
                a_sy(row["achieved_cl"]),
                4.1,
                LIGHT_BLUE,
                BLUE,
                0.55,
            )
        )
    for x, y in group_mean(condition_rows, "target_cl", "achieved_cl"):
        parts.append(circle(a_sx(x), a_sy(y), 7.3, BLUE, "white", 1.0, 1.2))
    mae = mean(float(row["abs_cl_error"]) for row in condition_rows)
    parts.append(f'<rect x="{panels[0][0] + 12}" y="{panels[0][1] + 12}" width="244" height="32" fill="white" opacity="0.88"/>')
    parts.append(f'<text x="{panels[0][0] + 18}" y="{panels[0][1] + 35}" class="note">Mean |rel. Cl error| = {mae * 100:.2f}%</text>')

    # Panel B: group-level L/D response.
    band_b = [(b_sx(item["ld_weight"]), b_sy(item["p90"])) for item in ld_stats]
    band_b += [(b_sx(item["ld_weight"]), b_sy(item["p10"])) for item in reversed(ld_stats)]
    parts.append(polygon(band_b, LIGHT_BLUE, 0.32))
    parts.append(polyline([(b_sx(item["ld_weight"]), b_sy(item["p50"])) for item in ld_stats], BLUE, 3.2))

    # Panel C: group-level area response as the area preference increases.
    band_c = [(c_sx(item["area_weight"]), c_sy(item["p90"])) for item in q_stats_by_area]
    band_c += [(c_sx(item["area_weight"]), c_sy(item["p10"])) for item in reversed(q_stats_by_area)]
    parts.append(polygon(band_c, "#BDE8C1", 0.40))
    parts.append(polyline([(c_sx(item["area_weight"]), c_sy(item["p50"])) for item in q_stats_by_area], GREEN, 3.2))

    # Legend and compact color key.
    lx, ly = 465, 608
    parts.append(f'<rect x="{lx}" y="{ly}" width="630" height="46" fill="white" stroke="#222" stroke-width="1.4"/>')
    parts.append(f'<rect x="{lx + 20}" y="{ly + 14}" width="44" height="20" fill="{LIGHT_BLUE}" opacity="0.42"/>')
    parts.append(f'<text x="{lx + 75}" y="{ly + 31}" class="note">10-90% range</text>')
    parts.append(line(lx + 295, ly + 24, lx + 340, ly + 24, BLUE, 3.2))
    parts.append(f'<text x="{lx + 352}" y="{ly + 31}" class="note">median response</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def draw_png_with_cairosvg(path: Path, svg_path: Path) -> bool:
    try:
        import cairosvg  # type: ignore
    except Exception:
        return False
    cairosvg.svg2png(url=str(svg_path), write_to=str(path), output_width=1560, output_height=690)
    return True


def draw_png_with_pillow(path: Path, rows: Sequence[dict], selected: Sequence[dict], condition_rows: Sequence[dict], summary: dict) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        print(f"Pillow unavailable; PNG skipped ({exc})")
        return False

    width, height = 1560, 690
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")

    def font(size: int, bold: bool = False):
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

    def text(x: float, y: float, value: str, size_font, anchor: str | None = None):
        kwargs = {"fill": TEXT, "font": size_font}
        if anchor:
            kwargs["anchor"] = anchor
        draw.text((x, y), value, **kwargs)

    def draw_polyline(points: Sequence[tuple[float, float]], fill: str, width: int = 3, dash: bool = False):
        if not points:
            return
        if not dash:
            draw.line(points, fill=fill, width=width, joint="curve")
            return
        for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
            dx, dy = x2 - x1, y2 - y1
            length = (dx * dx + dy * dy) ** 0.5
            if length <= 0:
                continue
            ux, uy = dx / length, dy / length
            pos, on = 0.0, True
            while pos < length:
                step = 8.0 if on else 6.0
                end = min(pos + step, length)
                if on:
                    draw.line((x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end), fill=fill, width=width)
                pos = end
                on = not on

    def draw_circle(cx: float, cy: float, r: float, fill: str, outline: str | None = None, opacity: int = 255, width_line: int = 1):
        fill_rgb = hex_to_rgb(fill) + (opacity,)
        outline_rgba = None if outline is None else hex_to_rgb(outline) + (255,)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill_rgb, outline=outline_rgba, width=width_line)

    panel_font, panel_title_font = font(26, True), font(22, True)
    label_font, tick_font, note_font, subcaption_font = font(25), font(20), font(18), font(21, True)
    top, panel_w, panel_h, gap, x0 = 78, 360, 330, 105, 135
    panels = [(x0, top), (x0 + panel_w + gap, top), (x0 + 2 * (panel_w + gap), top)]

    ld_stats = stats_by_weight(rows, "ld_mean")
    q_stats = stats_by_weight(rows, "q_area")
    q_stats_by_area = sorted(q_stats, key=lambda item: float(item["area_weight"]))
    selected_by_ld_weight = sorted(selected, key=lambda row: float(row["ld_weight"]))
    selected_by_area_weight = sorted(selected, key=lambda row: float(row["area_weight"]))
    ld_domain = metric_domain(ld_stats, selected_by_ld_weight, "ld_mean", min_span=8.0)
    q_domain = metric_domain(q_stats, selected_by_area_weight, "q_area", min_span=6.0)
    ld_ticks = nice_ticks(ld_domain, target_count=6)
    q_ticks = nice_ticks(q_domain)

    a_sx = scale_fn((0.715, 0.792), (panels[0][0], panels[0][0] + panel_w))
    a_sy = scale_fn((0.705, 0.802), (panels[0][1] + panel_h, panels[0][1]))
    b_sx = scale_fn((-0.02, 1.02), (panels[1][0], panels[1][0] + panel_w))
    b_sy = scale_fn(ld_domain, (panels[1][1] + panel_h, panels[1][1]))
    c_sx = scale_fn((-0.02, 1.02), (panels[2][0], panels[2][0] + panel_w))
    c_sy = scale_fn(q_domain, (panels[2][1] + panel_h, panels[2][1]))

    base = summary.get("base_condition", {})
    target_cl = finite_float(base.get("target_cl"), finite_float(rows[0]["target_cl"] if rows else 0.0))
    area_min = finite_float(base.get("area_min_ratio"), finite_float(rows[0]["area_min_ratio"] if rows else 0.0))
    area_max = finite_float(base.get("area_max_ratio"), finite_float(rows[0]["area_max_ratio"] if rows else 0.0))

    def axes(x, y, title, panel, x_ticks, y_ticks, sx, sy, x_label, y_label, xf, yf):
        if panel:
            text(x, y - 42, panel, panel_font)
        if title:
            text(x + 32, y - 38, title, panel_title_font)
        for tick in x_ticks:
            px = sx(tick)
            draw.line((px, y, px, y + panel_h), fill=LIGHT_GRAY, width=1)
            text(px, y + panel_h + 18, xf(tick), tick_font, "ma")
        for tick in y_ticks:
            py = sy(tick)
            draw.line((x, py, x + panel_w, py), fill=LIGHT_GRAY, width=1)
            text(x - 14, py, yf(tick), tick_font, "rm")
        draw.rectangle((x, y, x + panel_w, y + panel_h), outline=TEXT, width=2)
        text(x + panel_w / 2, y + panel_h + 58, x_label, label_font, "mm")
        label_img = Image.new("RGBA", (260, 44), (255, 255, 255, 0))
        label_draw = ImageDraw.Draw(label_img)
        label_draw.text((130, 22), y_label, fill=TEXT, font=label_font, anchor="mm")
        rotated = label_img.rotate(90, expand=True)
        image.paste(rotated, (int(x - 102), int(y + panel_h / 2 - 130)), rotated)

    target_values = sorted({float(row["target_cl"]) for row in condition_rows})
    axes(*panels[0], "", "", target_values, [0.72, 0.75, 0.78, 0.80], a_sx, a_sy, "Target Cl", "Achieved Cl", lambda v: f"{v:.3f}", lambda v: f"{v:.2f}")
    axes(*panels[1], "", "", [0, 0.25, 0.5, 0.75, 1.0], ld_ticks, b_sx, b_sy, "L/D weight", "Mean L/D", lambda v: f"{v:.2g}", lambda v: f"{v:.0f}")
    axes(*panels[2], "", "", [0, 0.25, 0.5, 0.75, 1.0], q_ticks, c_sx, c_sy, "Area weight", "q_area", lambda v: f"{v:.2g}", lambda v: f"{v:.0f}")
    subcaption_y = top + panel_h + 100
    text(panels[0][0] + panel_w / 2, subcaption_y, "(a)", subcaption_font, "ma")
    text(panels[1][0] + panel_w / 2, subcaption_y, "(b)", subcaption_font, "ma")
    text(panels[2][0] + panel_w / 2, subcaption_y, "(c)", subcaption_font, "ma")

    draw_polyline([(a_sx(0.715), a_sy(0.715)), (a_sx(0.792), a_sy(0.792))], TEXT, width=2)
    for row in condition_rows:
        px = a_sx(row["target_cl"] + jitter_for_condition(row, 0.003))
        py = a_sy(row["achieved_cl"])
        draw_circle(px, py, 4.1, LIGHT_BLUE, BLUE, 140, 1)
    for x, y in group_mean(condition_rows, "target_cl", "achieved_cl"):
        draw_circle(a_sx(x), a_sy(y), 7.3, BLUE, "white", 255, 2)
    mae = mean(float(row["abs_cl_error"]) for row in condition_rows)
    draw.rectangle((panels[0][0] + 12, panels[0][1] + 12, panels[0][0] + 256, panels[0][1] + 44), fill=(255, 255, 255, 225))
    text(panels[0][0] + 18, panels[0][1] + 16, f"Mean |rel. Cl error| = {mae * 100:.2f}%", note_font)

    band_b = [(b_sx(item["ld_weight"]), b_sy(item["p90"])) for item in ld_stats]
    band_b += [(b_sx(item["ld_weight"]), b_sy(item["p10"])) for item in reversed(ld_stats)]
    draw.polygon(band_b, fill=hex_to_rgb(LIGHT_BLUE) + (82,))
    draw_polyline([(b_sx(item["ld_weight"]), b_sy(item["p50"])) for item in ld_stats], BLUE, width=3)

    band_c = [(c_sx(item["area_weight"]), c_sy(item["p90"])) for item in q_stats_by_area]
    band_c += [(c_sx(item["area_weight"]), c_sy(item["p10"])) for item in reversed(q_stats_by_area)]
    draw.polygon(band_c, fill=hex_to_rgb("#BDE8C1") + (105,))
    draw_polyline([(c_sx(item["area_weight"]), c_sy(item["p50"])) for item in q_stats_by_area], GREEN, width=3)
    lx, ly = 465, 608
    draw.rectangle((lx, ly, lx + 630, ly + 46), fill=(255, 255, 255, 245), outline=TEXT, width=1)
    draw.rectangle((lx + 20, ly + 14, lx + 64, ly + 34), fill=hex_to_rgb(LIGHT_BLUE) + (105,))
    text(lx + 75, ly + 13, "10-90% range", note_font)
    draw.line((lx + 295, ly + 24, lx + 340, ly + 24), fill=BLUE, width=3)
    text(lx + 352, ly + 13, "median response", note_font)

    image.save(path)
    return True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_reported_best_rows(RESULTS_DIR / "rl_weight_scan_candidates.json")
    if not rows:
        raise ValueError("No reported-best rows found in rl_weight_scan_candidates.json")
    condition_rows = load_condition_rows(RESULTS_DIR / "conditional_policy_evaluation.json")
    if not condition_rows:
        raise ValueError("No target-tracking rows found in conditional_policy_evaluation.json")
    selected = select_best_by_weight(rows)
    summary = load_summary(RESULTS_DIR / "pareto_sampling_summary.json")

    output_stems = ["fig7_objective_tradeoff_response", "fig7_conditional_response"]
    for stem in output_stems:
        svg_path = OUT_DIR / f"{stem}.svg"
        png_path = OUT_DIR / f"{stem}.png"
        source_path = OUT_DIR / f"{stem}_source.csv"
        write_svg(svg_path, rows, selected, condition_rows, summary)
        if not draw_png_with_cairosvg(png_path, svg_path):
            draw_png_with_pillow(png_path, rows, selected, condition_rows, summary)
        save_source_csv(source_path, rows, selected)
        print(f"Saved: {svg_path}")
        print(f"Saved: {png_path}")
        print(f"Saved: {source_path}")

    print(f"Reported-best rollouts: {len(rows)}")
    print(f"Selected best designs: {len(selected)}")
    print("Selection rule: highest reward among feasible reported-best designs for each L/D weight.")
    for row in selected:
        print(
            f"w={row['ld_weight']:.1f}, area_w={row['area_weight']:.1f}, "
            f"L/D={row['ld_mean']:.2f}, q_area={row['q_area']:.2f}, "
            f"|Cl err|={abs(row['cl_error_rel']) * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
