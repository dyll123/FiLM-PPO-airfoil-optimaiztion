"""Create Table 6, Fig. 10 and Fig. 11 from few-shot adaptation results.

Inputs:
    results/few_shot_adaptation_benchmark.json

Outputs:
    results/paper_figures/table6_few_shot_adaptation_results.{csv,md,svg,png}
    results/paper_figures/fig10_few_shot_adaptation_episode_return_curves.{svg,png}
    results/paper_figures/fig10_few_shot_adaptation_episode_return_curves_source.csv
    results/paper_figures/fig11_airfoil_geometry_adaptation.{svg,png}
    results/paper_figures/fig11_airfoil_geometry_adaptation_source.csv
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "paper_figures"


def load_selection_helpers():
    path = ROOT / "src" / "optimization" / "selection.py"
    spec = importlib.util.spec_from_file_location("airfoil_selection_helpers", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load selection helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_selection = load_selection_helpers()
best_design_from_result = _selection.best_design_from_result
constrained_ld_selection_components = _selection.constrained_ld_selection_components

BLUE = "#0B57E3"
LIGHT_BLUE = "#A7B3FF"
ORANGE = "#D97706"
GREEN = "#138A36"
BASELINE_BLUE = "#5E6AD2"
GRAY = "#707070"
LIGHT_GRAY = "#D9D9D9"
TEXT = "#222222"
BEST_DESIGN_FIELDS = ("best_feasible_design", "best_reward_design", "reported_best_design", "final_objectives")
NEG_INF = -1.0e300


@dataclass(frozen=True)
class Checkpoint:
    protocol: str
    steps: int
    run: dict
    selected: str
    validation_score: float
    design: dict
    design_source: str
    episode_reward: float
    design_score: float

    @property
    def checkpoint_label(self) -> str:
        return "0" if self.protocol == "Zero-shot" else str(self.steps)


def safe_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def fmt(value: object, digits: int = 3) -> str:
    value = safe_float(value)
    return "-" if math.isnan(value) else f"{value:.{digits}f}"


def fmt_optional(value: object, digits: int = 3) -> str:
    return "" if value in ("", None) else fmt(value, digits)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def best_design_from_run(run: dict) -> tuple[dict, str]:
    design, source, _metrics = best_design_from_result(run)
    if design:
        return design, source
    for field in BEST_DESIGN_FIELDS:
        design = run.get(field)
        if isinstance(design, dict) and design:
            return design, field
    return {}, ""


def design_score_from_design(design: dict) -> float:
    return safe_float(design.get("reward"), safe_float(design.get("reward_unclipped")))


def make_checkpoint(protocol: str, steps: int, run: dict, selected: str = "", validation_score: float = float("nan")) -> Checkpoint:
    design, source = best_design_from_run(run)
    return Checkpoint(
        protocol=protocol,
        steps=steps,
        run=run,
        selected=selected,
        validation_score=validation_score,
        design=design,
        design_source=source,
        episode_reward=safe_float(run.get("episode_reward")),
        design_score=design_score_from_design(design),
    )


def moving_average(values: Sequence[float], window: int) -> list[float]:
    if window <= 1:
        return [float(value) for value in values]
    out: list[float] = []
    total = 0.0
    queue: list[float] = []
    for value in values:
        value = float(value)
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.pop(0)
        if len(queue) == window:
            out.append(total / window)
    return out


def protocol_sort_key(protocol: str, steps: int) -> tuple[int, int]:
    if protocol == "Zero-shot":
        return (0, 0)
    if protocol.startswith("Few-shot"):
        return (1, int(steps))
    return (2, int(steps))


def checkpoint_rank_value(checkpoint: Checkpoint) -> float:
    return safe_float(constrained_ld_selection_components(checkpoint.design).get("selection_score"), NEG_INF)


def row_rank_value(row: dict) -> float:
    design = dict(row.get("Design") or {})
    if not design:
        design = {
            "ld_mean": row.get("L/D"),
            "q_area": row.get("q_area"),
            "cl_error_rel": safe_float(row.get("Cl error (%)"), 1e9) / 100.0,
            "is_feasible_gate": bool(row.get("Feasible", False)),
            "reward": row.get("Best design score"),
        }
    return safe_float(constrained_ld_selection_components(design).get("selection_score"), NEG_INF)


def table_row_from_best_so_far(
    *,
    case: str,
    condition: dict,
    budget_checkpoint: Checkpoint,
    source_checkpoint: Checkpoint,
) -> dict:
    design = source_checkpoint.design
    return {
        "Case": case,
        "Protocol": budget_checkpoint.protocol,
        "Steps": budget_checkpoint.steps,
        "Best ckpt": source_checkpoint.checkpoint_label,
        "Selected": budget_checkpoint.selected,
        "Episode training return": source_checkpoint.episode_reward,
        "Best design score": source_checkpoint.design_score,
        "L/D": safe_float(design.get("ld_mean")),
        "q_area": safe_float(design.get("q_area")),
        "Cl error (%)": abs(safe_float(design.get("cl_error_rel"), 0.0)) * 100.0,
        "Budget episode training return": budget_checkpoint.episode_reward,
        "Budget validation score": budget_checkpoint.validation_score,
        "Best ckpt validation score": source_checkpoint.validation_score,
        "Design source": source_checkpoint.design_source,
        "Feasible": bool(design.get("is_feasible_gate", False)),
        "Design": design,
        "Condition": condition,
    }


def collect_cases(data: dict) -> tuple[list[dict], list[dict]]:
    table_rows: list[dict] = []
    case_rows: list[dict] = []
    for case_idx, task in enumerate(data.get("tasks", []), start=1):
        case = f"Case {case_idx}"
        condition = task.get("condition", {})
        selected_protocol = str(task.get("selected_checkpoint_protocol") or "")
        selected_steps = int(task.get("selected_checkpoint_steps", task.get("best_few_shot_steps", 0)) or 0)
        case_rows.append(
            {
                "Case": case,
                "Condition": condition.get("name", ""),
                "Target Cl": fmt(condition.get("target_cl"), 6),
                "L/D weight": fmt(condition.get("ld_ratio"), 2),
                "Area weight": fmt(condition.get("area"), 2),
                "Area range": f"{fmt(condition.get('area_min_ratio'), 3)}-{fmt(condition.get('area_max_ratio'), 3)}",
                "Selected few-shot step": selected_steps,
            }
        )
        checkpoints: list[Checkpoint] = []
        zero_validation_score = safe_float(
            (task.get("zero_shot_candidate") or {}).get("validation_score"),
            safe_float(task.get("zero_shot_validation_score")),
        )
        checkpoints.append(
            make_checkpoint(
                "Zero-shot",
                0,
                task.get("zero_shot", {}),
                "*" if selected_protocol == "zero_shot" or selected_steps == 0 else "",
                zero_validation_score,
            )
        )
        for item in task.get("few_shot", []):
            steps = int(item.get("adaptation_steps", 0))
            selected = "*" if bool(item.get("is_selected_checkpoint", False)) else ""
            if not selected and selected_protocol in {"", "few_shot"}:
                selected = "*" if bool(item.get("is_validation_best", False)) or steps == selected_steps else ""
            checkpoints.append(
                make_checkpoint(
                    f"Few-shot {steps}",
                    steps,
                    item.get("result", {}),
                    selected,
                    safe_float(item.get("validation_score")),
                )
            )
        scratch = task.get("from_scratch", {})
        checkpoints.append(
            make_checkpoint(
                f"From-scratch {int(scratch.get('training_steps', 0))}",
                int(scratch.get("training_steps", 0)),
                scratch.get("result", {}),
            )
        )

        running_best: Checkpoint | None = None
        for checkpoint in sorted(checkpoints, key=lambda item: protocol_sort_key(item.protocol, item.steps)):
            is_zero_or_few_shot = checkpoint.protocol == "Zero-shot" or checkpoint.protocol.startswith("Few-shot")
            if is_zero_or_few_shot:
                if running_best is None or checkpoint_rank_value(checkpoint) > checkpoint_rank_value(running_best):
                    running_best = checkpoint
                table_rows.append(
                    table_row_from_best_so_far(
                        case=case,
                        condition=condition,
                        budget_checkpoint=checkpoint,
                        source_checkpoint=running_best,
                    )
                )
            else:
                table_rows.append(
                    table_row_from_best_so_far(
                        case=case,
                        condition=condition,
                        budget_checkpoint=checkpoint,
                        source_checkpoint=checkpoint,
                    )
                )
    return table_rows, case_rows


def mean_finite(values: Sequence[object]) -> float:
    finite = [safe_float(value) for value in values if not math.isnan(safe_float(value))]
    return sum(finite) / len(finite) if finite else float("nan")


def best_episode_summary(task: dict, max_steps: int | None = None) -> dict:
    history = task.get("few_shot_episode_history") or []
    if max_steps is not None:
        history = [row for row in history if int(safe_float(row.get("adaptation_steps"), 0)) <= max_steps]
    valid = [row for row in history if not math.isnan(safe_float(row.get("reward")))]
    if valid:
        best = max(valid, key=lambda row: safe_float(row.get("reward"), NEG_INF))
        return {
            "Best episode": int(best.get("episode", 0)),
            "Best step": int(best.get("adaptation_steps", 0)),
                "Best episode training return": safe_float(best.get("reward")),
                "Mean episode training return": mean_finite([row.get("reward") for row in valid]),
        }

    candidates = []
    for item in task.get("few_shot", []):
        if max_steps is not None and int(item.get("adaptation_steps", 0)) > max_steps:
            continue
        candidates.append(
            {
                "Best episode": "",
                "Best step": int(item.get("adaptation_steps", 0)),
                "Best episode training return": safe_float(item.get("best_episode_reward")),
                "Mean episode training return": safe_float(item.get("mean_episode_reward")),
            }
        )
    return max(candidates, key=lambda row: safe_float(row.get("Best episode training return"), NEG_INF)) if candidates else {}


def table6_summary_rows(data: dict, table_rows: Sequence[dict]) -> list[dict]:
    rows: list[dict] = []
    for case_idx, task in enumerate(data.get("tasks", []), start=1):
        case = f"Case {case_idx}"
        case_rows = [row for row in table_rows if row["Case"] == case]
        zero = next((row for row in case_rows if row["Protocol"] == "Zero-shot"), {})
        few_rows = [row for row in case_rows if row["Protocol"].startswith("Few-shot")]
        scratch = next((row for row in case_rows if row["Protocol"].startswith("From-scratch")), {})
        best_design = max(few_rows, key=row_rank_value) if few_rows else {}
        few_300_rows = [row for row in few_rows if int(safe_float(row.get("Steps"), 0)) <= 300]
        best_300_design = max(few_300_rows, key=row_rank_value) if few_300_rows else {}
        best_ep = best_episode_summary(task)
        best_ep_300 = best_episode_summary(task, max_steps=300)

        def result_row(method: str, row: dict, hist_episode: object = "", hist_step: object = "", hist_reward: object = "", eval_return: object | None = None) -> dict:
            return {
                "Case": case,
                "Method": method,
                "Eval episode return": safe_float(eval_return) if eval_return is not None else safe_float(row.get("Episode training return")),
                "Best hist. ep.": hist_episode,
                "Best hist. step": hist_step,
                "Best hist. episode return": hist_reward,
                "Design ckpt": row.get("Best ckpt", row.get("Steps", "")),
                "Design score": row.get("Best design score", float("nan")),
                "L/D": row.get("L/D", float("nan")),
                "q_area": row.get("q_area", float("nan")),
                "Cl error (%)": row.get("Cl error (%)", float("nan")),
            }

        rows.append(result_row("Zero-shot", zero))
        rows.append(
            result_row(
                "Few-shot <=300",
                best_300_design,
                best_ep_300.get("Best episode", ""),
                best_ep_300.get("Best step", ""),
                best_ep_300.get("Best episode training return", ""),
                eval_return=best_ep_300.get("Best episode training return"),
            )
        )
        rows.append(result_row("Best few-shot", best_design, best_ep.get("Best episode", ""), best_ep.get("Best step", ""), best_ep.get("Best episode training return", "")))
        rows.append(result_row("From-scratch 5000", scratch))
    return rows


def write_table_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = [
        "Case",
        "Method",
        "Eval episode return",
        "Best hist. ep.",
        "Best hist. step",
        "Best hist. episode return",
        "Design ckpt",
        "Design score",
        "L/D",
        "q_area",
        "Cl error (%)",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ["Eval episode return", "Design score", "L/D", "q_area"]:
                out[key] = fmt(out.get(key), 3)
            out["Best hist. episode return"] = fmt_optional(out.get("Best hist. episode return"), 3)
            out["Cl error (%)"] = fmt(out.get("Cl error (%)"), 2)
            writer.writerow({field: out.get(field, "") for field in fields})


def write_case_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = ["Case", "Condition", "Target Cl", "L/D weight", "Area weight", "Area range", "Selected few-shot step"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_table_md(path: Path, rows: Sequence[dict]) -> None:
    columns = ["Case", "Method", "Eval return", "Hist. ep.", "Hist. step", "Hist. return", "Design ckpt", "Design score", "L/D", "q_area", "Cl error (%)"]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        values = [
            row["Case"],
            row["Method"],
            fmt(row["Eval episode return"], 3),
            str(row.get("Best hist. ep.", "")),
            str(row.get("Best hist. step", "")),
            fmt_optional(row.get("Best hist. episode return", ""), 3),
            str(row.get("Design ckpt", "")),
            fmt(row["Design score"], 3),
            fmt(row["L/D"], 3),
            fmt(row["q_area"], 3),
            fmt(row["Cl error (%)"], 2),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    lines.append("*Eval return is the comparable checkpoint episode training return except for Few-shot <=300, where it reports the best history return within 300 adaptation steps. Design metrics use the best checkpoint selected by Cl feasibility, q_area >= 49, then L/D within the stated budget.*")
    path.write_text("\n".join(lines), encoding="utf-8")


def scale_fn(domain: tuple[float, float], pixels: tuple[float, float]) -> Callable[[float], float]:
    d0, d1 = domain
    p0, p1 = pixels
    return lambda value: p0 + (value - d0) / (d1 - d0) * (p1 - p0)


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    named = {"white": "#FFFFFF", "black": "#000000"}
    color = named.get(color.lower(), color).lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.3, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width:.2f}"{dash_attr}/>'


def circle(cx: float, cy: float, r: float, fill: str, stroke: str = "none", width: float = 1.2, opacity: float = 1.0) -> str:
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{width:.2f}" opacity="{opacity:.3f}"/>'


def polyline(points: Sequence[tuple[float, float]], stroke: str, width: float = 2.0, dash: str = "", opacity: float = 1.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    opacity_attr = f' stroke-opacity="{opacity:.3f}"' if opacity < 1.0 else ""
    return f'<polyline points="{coords}" fill="none" stroke="{stroke}" stroke-width="{width:.2f}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}{opacity_attr}/>'


def polygon(points: Sequence[tuple[float, float]], fill: str, opacity: float = 1.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polygon points="{coords}" fill="{fill}" opacity="{opacity:.3f}"/>'


def draw_png_from_svg_like(path: Path, width: int, height: int, draw_func):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        print(f"Pillow unavailable; PNG skipped ({exc})")
        return False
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

    draw_func(image, draw, font)
    image.save(path)
    return True


def draw_rotated_text(image, text_value: str, center: tuple[float, float], font, angle: int = 90) -> None:
    from PIL import Image, ImageDraw

    bbox = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), text_value, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tile = Image.new("RGBA", (text_w + 10, text_h + 10), (255, 255, 255, 0))
    tile_draw = ImageDraw.Draw(tile)
    tile_draw.text((5 - bbox[0], 5 - bbox[1]), text_value, fill=TEXT, font=font)
    rotated = tile.rotate(angle, expand=True)
    x = int(center[0] - rotated.width / 2)
    y = int(center[1] - rotated.height / 2)
    image.paste(rotated, (x, y), rotated)


def write_table_svg(path: Path, png_path: Path, rows: Sequence[dict]) -> None:
    columns = ["Case", "Method", "Eval return", "Hist. ep.", "Hist. step", "Hist. return", "Design ckpt", "Design score", "L/D", "q_area", "Cl error (%)"]
    widths = [66, 150, 108, 86, 95, 110, 104, 112, 84, 86, 116]
    left, top = 50, 54
    row_h, header_h = 32, 38
    table_w = sum(widths)
    height = top + header_h + len(rows) * row_h + 66
    width = 1225
    x_positions = [left]
    for w in widths[:-1]:
        x_positions.append(x_positions[-1] + w)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.h{font-size:14px;font-weight:700}.b{font-size:14px}.n{font-size:13px}</style>',
        f'<rect x="{left}" y="{top}" width="{table_w}" height="{header_h}" fill="#F2F4F7"/>',
    ]
    for x, col in zip(x_positions, columns):
        parts.append(f'<text class="h" x="{x + 7}" y="{top + 24}">{col}</text>')
    for i, row in enumerate(rows):
        y = top + header_h + i * row_h
        fill = "#FFFFFF" if i % 2 == 0 else "#FAFAFA"
        if row.get("Method") == "Best few-shot":
            fill = "#EFF6FF"
        parts.append(f'<rect x="{left}" y="{y}" width="{table_w}" height="{row_h}" fill="{fill}"/>')
        values = [
            row["Case"],
            row["Method"],
            fmt(row["Eval episode return"], 3),
            str(row.get("Best hist. ep.", "")),
            str(row.get("Best hist. step", "")),
            fmt_optional(row.get("Best hist. episode return", ""), 3),
            str(row.get("Design ckpt", "")),
            fmt(row["Design score"], 3),
            fmt(row["L/D"], 3),
            fmt(row["q_area"], 3),
            fmt(row["Cl error (%)"], 2),
        ]
        for x, val in zip(x_positions, values):
            parts.append(f'<text class="b" x="{x + 7}" y="{y + 23}">{val}</text>')
        if i in {2, 5, 8}:
            parts.append(line(left, y + row_h, left + table_w, y + row_h, "#9AA4B2", 1.4))
    for i in range(len(rows) + 2):
        y = top + header_h + i * row_h
        if i == 0:
            y = top
        parts.append(line(left, y, left + table_w, y, "#D0D5DD", 1.0))
    x = left
    for w in widths + [0]:
        parts.append(line(x, top, x, top + header_h + len(rows) * row_h, "#D0D5DD", 1.0))
        x += w
    parts.append(f'<text class="n" x="{left}" y="{height - 24}">Eval return: checkpoint return except Few-shot &lt;=300, which uses best history return within 300 steps. Design metrics: best checkpoint within budget.</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")

    def png_draw(image, draw, font):
        h_font, b_font, n_font = font(14, True), font(14), font(13)
        draw.rectangle((left, top, left + table_w, top + header_h), fill=hex_to_rgb("#F2F4F7") + (255,))
        for x, col in zip(x_positions, columns):
            draw.text((x + 7, top + 10), col, fill=TEXT, font=h_font)
        for i, row in enumerate(rows):
            y = top + header_h + i * row_h
            fill = "#FFFFFF" if i % 2 == 0 else "#FAFAFA"
            if row.get("Method") == "Best few-shot":
                fill = "#EFF6FF"
            draw.rectangle((left, y, left + table_w, y + row_h), fill=hex_to_rgb(fill) + (255,))
            values = [
                row["Case"],
                row["Method"],
                fmt(row["Eval episode return"], 3),
                str(row.get("Best hist. ep.", "")),
                str(row.get("Best hist. step", "")),
                fmt_optional(row.get("Best hist. episode return", ""), 3),
                str(row.get("Design ckpt", "")),
                fmt(row["Design score"], 3),
                fmt(row["L/D"], 3),
                fmt(row["q_area"], 3),
                fmt(row["Cl error (%)"], 2),
            ]
            for x, val in zip(x_positions, values):
                draw.text((x + 7, y + 10), val, fill=TEXT, font=b_font)
            if i in {2, 5, 8}:
                draw.line((left, y + row_h, left + table_w, y + row_h), fill=hex_to_rgb("#9AA4B2") + (255,), width=2)
        for i in range(len(rows) + 2):
            y = top + header_h + i * row_h
            if i == 0:
                y = top
            draw.line((left, y, left + table_w, y), fill=hex_to_rgb("#D0D5DD") + (255,), width=1)
        x = left
        for w in widths + [0]:
            draw.line((x, top, x, top + header_h + len(rows) * row_h), fill=hex_to_rgb("#D0D5DD") + (255,), width=1)
            x += w
        draw.text((left, height - 38), "Eval return: checkpoint return except Few-shot <=300, which uses best history return within 300 steps. Design metrics: best checkpoint within budget.", fill=TEXT, font=n_font)

    draw_png_from_svg_like(png_path, width, height, png_draw)


def bernstein(n: int, i: int, x: float) -> float:
    return math.comb(n, i) * x**i * (1.0 - x) ** (n - i)


def cst_surface(x: float, weights: Sequence[float]) -> float:
    class_fn = math.sqrt(max(x, 0.0)) * (1.0 - x)
    shape_fn = sum(float(w) * bernstein(len(weights) - 1, i, x) for i, w in enumerate(weights))
    return class_fn * shape_fn


def cst_airfoil(upper: Sequence[float], lower: Sequence[float], n_points: int = 181) -> tuple[list[float], list[float]]:
    xs = [0.5 * (1.0 - math.cos(math.pi * i / (n_points - 1))) for i in range(n_points)]
    yu = [cst_surface(x, upper) for x in xs]
    yl = [cst_surface(x, lower) for x in xs]
    return list(reversed(xs)) + xs[1:], list(reversed(yu)) + yl[1:]


def get_weights(design: dict) -> tuple[list[float], list[float]]:
    upper = design.get("upper_weights")
    lower = design.get("lower_weights")
    if upper is not None and lower is not None:
        return [float(x) for x in upper], [float(x) for x in lower]
    params = [float(x) for x in design.get("params", [])]
    half = len(params) // 2
    return params[:half], params[half:]


def best_few_shot_design_row(rows: Sequence[dict], case: str) -> dict:
    few = [row for row in rows if row["Case"] == case and row["Protocol"].startswith("Few-shot")]
    return max(few, key=row_rank_value)


def geometry_records(rows: Sequence[dict]) -> list[dict]:
    records = []
    for case in sorted({row["Case"] for row in rows}):
        protocols = [
            ("Zero-shot", next(row for row in rows if row["Case"] == case and row["Protocol"] == "Zero-shot")),
            ("Best few-shot", best_few_shot_design_row(rows, case)),
            ("From-scratch 5000", next(row for row in rows if row["Case"] == case and row["Protocol"].startswith("From-scratch"))),
        ]
        for label, row in protocols:
            upper, lower = get_weights(row["Design"])
            xs, ys = cst_airfoil(upper, lower)
            records.append(
                {
                    "case": case,
                    "label": label,
                    "protocol": row["Protocol"],
                    "steps": row["Steps"],
                    "best_checkpoint": row.get("Best ckpt", row["Steps"]),
                    "x": xs,
                    "y": ys,
                }
            )
    return records


def write_fig11_source(path: Path, records: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "label", "protocol", "steps", "best_checkpoint", "point_index", "x", "y"])
        for record in records:
            for idx, (x, y) in enumerate(zip(record["x"], record["y"])):
                writer.writerow([record["case"], record["label"], record["protocol"], record["steps"], record["best_checkpoint"], idx, f"{x:.8f}", f"{y:.8f}"])


def write_fig11(path: Path, png_path: Path, records: Sequence[dict]) -> None:
    width, height = 1380, 710
    panel_w, panel_h = 500, 175
    panels = {"Case 1": (135, 70), "Case 2": (760, 70), "Case 3": (135, 345), "Case 4": (760, 345)}
    styles = {
        "Zero-shot": (BASELINE_BLUE, "7 5", 2.0),
        "Best few-shot": (GREEN, "", 2.6),
        "From-scratch 5000": (GRAY, "11 4 3 4", 2.1),
    }
    all_y = [value for record in records for value in record["y"]]
    y_min, y_max = min(all_y) - 0.015, max(all_y) + 0.015
    y_min, y_max = min(y_min, -0.18), max(y_max, 0.18)

    def points_for(record, left, top):
        sx = scale_fn((-0.02, 1.02), (left, left + panel_w))
        sy = scale_fn((y_min, y_max), (top + panel_h, top))
        return [(sx(x), sy(y)) for x, y in zip(record["x"], record["y"])]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:17px}.label{font-size:21px}.sub{font-size:20px;font-weight:700}.note{font-size:17px}</style>',
    ]
    for case, (left, top) in panels.items():
        sx = scale_fn((-0.02, 1.02), (left, left + panel_w))
        sy = scale_fn((y_min, y_max), (top + panel_h, top))
        parts.append(f'<rect x="{left}" y="{top}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#222" stroke-width="1.5"/>')
        for xtick in [0, 0.5, 1.0]:
            px = sx(xtick)
            parts.append(line(px, top, px, top + panel_h, LIGHT_GRAY, 1.0))
            parts.append(f'<text x="{px:.1f}" y="{top + panel_h + 26}" text-anchor="middle" class="tick">{xtick:g}</text>')
        for ytick in [-0.1, 0, 0.1]:
            py = sy(ytick)
            parts.append(line(left, py, left + panel_w, py, LIGHT_GRAY, 1.0))
            parts.append(f'<text x="{left - 12}" y="{py + 5:.1f}" text-anchor="end" class="tick">{ytick:g}</text>')
        for record in records:
            if record["case"] != case:
                continue
            color, dash, lw = styles[record["label"]]
            parts.append(polyline(points_for(record, left, top), color, lw, dash))
        parts.append(f'<text x="{left + panel_w / 2}" y="{top + panel_h + 70}" text-anchor="middle" class="sub">({chr(96 + int(case.split()[1]))})</text>')
        parts.append(f'<text x="{left + panel_w / 2}" y="{top + panel_h + 49}" text-anchor="middle" class="label">x/c</text>')
        parts.append(f'<text x="{left - 68}" y="{top + panel_h / 2}" transform="rotate(-90 {left - 68},{top + panel_h / 2})" text-anchor="middle" class="label">y/c</text>')
    lx, ly = 415, 650
    offset = 0
    for label in ["Zero-shot", "Best few-shot", "From-scratch 5000"]:
        color, dash, lw = styles[label]
        parts.append(line(lx + offset, ly + 21, lx + offset + 42, ly + 21, color, lw, dash))
        parts.append(f'<text x="{lx + offset + 54}" y="{ly + 27}" class="note">{label}</text>')
        offset += 175 if label != "Best few-shot" else 190
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")

    def png_draw(image, draw, font):
        tick_font, label_font, sub_font, note_font = font(17), font(21), font(20, True), font(17)
        def draw_text(x, y, text_value, fnt, anchor=None):
            kwargs = {"fill": TEXT, "font": fnt}
            if anchor:
                kwargs["anchor"] = anchor
            draw.text((x, y), text_value, **kwargs)
        for case, (left, top) in panels.items():
            sx = scale_fn((-0.02, 1.02), (left, left + panel_w))
            sy = scale_fn((y_min, y_max), (top + panel_h, top))
            draw.rectangle((left, top, left + panel_w, top + panel_h), outline=TEXT, width=2)
            for xtick in [0, 0.5, 1.0]:
                px = sx(xtick)
                draw.line((px, top, px, top + panel_h), fill=LIGHT_GRAY, width=1)
                draw_text(px, top + panel_h + 11, f"{xtick:g}", tick_font, "ma")
            for ytick in [-0.1, 0, 0.1]:
                py = sy(ytick)
                draw.line((left, py, left + panel_w, py), fill=LIGHT_GRAY, width=1)
                draw_text(left - 12, py, f"{ytick:g}", tick_font, "rm")
            for record in records:
                if record["case"] != case:
                    continue
                color, dash, lw = styles[record["label"]]
                pts = points_for(record, left, top)
                draw.line(pts, fill=color, width=max(1, int(round(lw))))
            draw_text(left + panel_w / 2, top + panel_h + 49, f"({chr(96 + int(case.split()[1]))})", sub_font, "ma")
            draw_text(left + panel_w / 2, top + panel_h + 28, "x/c", label_font, "ma")
            draw_rotated_text(image, "y/c", (left - 68, top + panel_h / 2), label_font, 90)
        lx, ly = 415, 650
        offset = 0
        for label in ["Zero-shot", "Best few-shot", "From-scratch 5000"]:
            color, _dash, lw = styles[label]
            draw.line((lx + offset, ly + 21, lx + offset + 42, ly + 21), fill=color, width=max(1, int(round(lw))))
            draw_text(lx + offset + 54, ly + 10, label, note_font)
            offset += 175 if label != "Best few-shot" else 190

    draw_png_from_svg_like(png_path, width, height, png_draw)


def fig10_checkpoint_rows(rows: Sequence[dict]) -> list[dict]:
    out = []
    for row in rows:
        if row["Protocol"] == "Zero-shot" or row["Protocol"].startswith("Few-shot"):
            reward = row["Budget episode training return"]
            out.append(
                {
                    "Series": row["Case"],
                    "Source": "checkpoint_eval",
                    "Episode": "",
                    "Steps": row["Steps"],
                    "Episode training return": reward,
                    "Best-so-far episode training return": row["Episode training return"],
                    "Best design score": row["Best design score"],
                    "Best ckpt": row["Best ckpt"],
                    "Selected": bool(row.get("Selected")),
                }
            )
    return out


def fig10_episode_history_rows(data: dict) -> list[dict]:
    out: list[dict] = []
    for case_idx, task in enumerate(data.get("tasks", []), start=1):
        case = f"Case {case_idx}"
        history = task.get("few_shot_episode_history")
        if history is None:
            runs = task.get("few_shot", [])
            history = []
            for run in runs:
                history.extend(run.get("increment_episode_history") or run.get("episode_history") or [])
        if not history:
            continue

        selected_steps = int(task.get("selected_checkpoint_steps", task.get("best_few_shot_steps", 0)) or 0)
        selected_protocol = str(task.get("selected_checkpoint_protocol") or "")
        running_best = NEG_INF
        case_rows: list[dict] = []
        for item in sorted(history, key=lambda row: int(row.get("episode", 0))):
            reward = safe_float(item.get("reward"))
            if math.isnan(reward):
                continue
            running_best = max(running_best, reward)
            case_rows.append(
                {
                    "Series": case,
                    "Source": "episode_history",
                    "Episode": int(item.get("episode", len(case_rows) + 1)),
                    "Steps": int(item.get("adaptation_steps", 0)),
                    "Episode training return": reward,
                    "Best-so-far episode training return": running_best,
                    "Best design score": "",
                    "Best ckpt": selected_steps,
                    "Selected": False,
                }
            )
        if selected_steps > 0 and selected_protocol != "zero_shot" and case_rows:
            selected_row = min(case_rows, key=lambda row: abs(int(row["Steps"]) - selected_steps))
            selected_row["Selected"] = True
        out.extend(case_rows)
    return out


def fig10_episode_history_rows_from_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []

    grouped: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("protocol", "")).lower() not in {"", "few_shot", "few-shot"}:
                continue
            case = row.get("case") or row.get("Case")
            if not case:
                continue
            grouped.setdefault(case, []).append(row)

    out: list[dict] = []
    for case in sorted(grouped, key=lambda value: int(str(value).split()[1])):
        rows = sorted(grouped[case], key=lambda row: int(safe_float(row.get("episode"), 0)))
        if not rows:
            continue
        selected_steps = int(safe_float(rows[0].get("selected_checkpoint_steps"), rows[0].get("best_few_shot_steps", 0)))
        selected_protocol = str(rows[0].get("selected_checkpoint_protocol", ""))
        running_best = NEG_INF
        case_rows: list[dict] = []
        for row in rows:
            reward = safe_float(row.get("reward"))
            if math.isnan(reward):
                continue
            steps = int(safe_float(row.get("adaptation_steps"), 0))
            running_best = max(running_best, reward)
            case_rows.append(
                {
                    "Series": case,
                    "Source": "episode_history_csv",
                    "Episode": int(safe_float(row.get("episode"), len(case_rows) + 1)),
                    "Steps": steps,
                    "Episode training return": reward,
                    "Best-so-far episode training return": running_best,
                    "Best design score": "",
                    "Best ckpt": selected_steps,
                    "Selected": False,
                }
            )
        if selected_steps > 0 and selected_protocol != "zero_shot" and case_rows:
            selected_row = min(case_rows, key=lambda row: abs(int(row["Steps"]) - selected_steps))
            selected_row["Selected"] = True
        out.extend(case_rows)
    return out


def fig10_rows_from_benchmark(data: dict, table_rows: Sequence[dict]) -> list[dict]:
    csv_rows = fig10_episode_history_rows_from_csv(RESULTS_DIR / "few_shot_adaptation_episode_history.csv")
    if csv_rows:
        return csv_rows
    episode_rows = fig10_episode_history_rows(data)
    return episode_rows if episode_rows else fig10_checkpoint_rows(table_rows)


def write_fig10_source(path: Path, fig_rows: Sequence[dict]) -> None:
    fields = ["Series", "Source", "Episode", "Steps", "Episode training return", "Best-so-far episode training return", "Best design score", "Best ckpt", "Selected"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in fig_rows:
            out = dict(row)
            for key in ["Episode training return", "Best-so-far episode training return", "Best design score"]:
                if out.get(key) != "":
                    out[key] = fmt(out[key], 6)
            writer.writerow({field: out.get(field, "") for field in fields})


def write_fig10(path: Path, png_path: Path, fig_rows: Sequence[dict]) -> None:
    case_names = sorted({row["Series"] for row in fig_rows}, key=lambda value: int(value.split()[1]))
    step_values = sorted({int(row["Steps"]) for row in fig_rows})
    best_rewards = [safe_float(row.get("Best-so-far episode training return")) for row in fig_rows if not math.isnan(safe_float(row.get("Best-so-far episode training return")))]
    if not best_rewards:
        raise ValueError("No finite adaptation returns found for Fig. 10")

    width, height = 1380, 720
    left, top = 125, 78
    plot_w, plot_h = 1115, 455
    y_tick_step = 0.5
    y_min = math.floor((min(best_rewards) - 0.05) / y_tick_step) * y_tick_step
    y_max = math.ceil((max(best_rewards) + 0.05) / y_tick_step) * y_tick_step
    if y_max <= y_min:
        y_max = y_min + y_tick_step
    y_ticks = []
    tick = y_min
    while tick <= y_max + 1e-9:
        y_ticks.append(round(tick, 3))
        tick += y_tick_step

    def fmt_axis_tick(value: float) -> str:
        return f"{int(round(value))}" if abs(value - round(value)) < 1e-9 else f"{value:.1f}"

    x_min = 0
    x_max = max(5000, max(step_values))
    if x_max <= x_min:
        x_max = x_min + 1
    xticks = [tick for tick in [0, 250, 500, 1000, 2000, 5000] if x_min <= tick <= x_max]
    if x_max not in xticks:
        xticks.append(x_max)
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    inset_x_max = min(300, x_max)
    inset_left, inset_top, inset_w, inset_h = 735, 290, 420, 190
    inset_rows = [row for row in fig_rows if int(row["Steps"]) <= inset_x_max]
    inset_y_min = y_min
    inset_y_max = y_max
    inset_xticks = [tick for tick in [0, 100, 200, 300] if tick <= inset_x_max]
    inset_yticks = y_ticks
    inset_sx = scale_fn((0, inset_x_max), (inset_left, inset_left + inset_w))
    inset_sy = scale_fn((inset_y_min, inset_y_max), (inset_top + inset_h, inset_top))
    case_colors = {
        "Case 1": "#5E6AD2",
        "Case 2": "#6BAED6",
        "Case 3": "#7BC67B",
        "Case 4": "#D97706",
    }

    def rows_for_series(series: str) -> list[dict]:
        return sorted(
            [row for row in fig_rows if row["Series"] == series],
            key=lambda row: (int(row["Steps"]), int(row.get("Episode") or 0)),
        )

    def points_for_series(series: str, key: str) -> list[tuple[float, float]]:
        return scaled_points_for_series(series, key, sx, sy)

    def scaled_points_for_series(series: str, key: str, x_scale: Callable[[float], float], y_scale: Callable[[float], float], max_steps: int | None = None) -> list[tuple[float, float]]:
        points = []
        for row in rows_for_series(series):
            steps = int(row["Steps"])
            if max_steps is not None and steps > max_steps:
                continue
            value = safe_float(row.get(key))
            if not math.isnan(value):
                points.append((x_scale(steps), y_scale(value)))
        return points

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:17px}.label{font-size:22px}.note{font-size:17px}</style>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#222" stroke-width="1.5"/>',
    ]
    for xtick in xticks:
        px = sx(xtick)
        parts.append(line(px, top, px, top + plot_h, LIGHT_GRAY, 1.0))
        parts.append(f'<text x="{px:.1f}" y="{top + plot_h + 28}" text-anchor="middle" class="tick">{xtick}</text>')
    for ytick in y_ticks:
        py = sy(ytick)
        parts.append(line(left, py, left + plot_w, py, LIGHT_GRAY, 1.0))
        parts.append(f'<text x="{left - 12}" y="{py + 5:.1f}" text-anchor="end" class="tick">{fmt_axis_tick(ytick)}</text>')
    for case in case_names:
        color = case_colors.get(case, GRAY)
        best_points = points_for_series(case, "Best-so-far episode training return")
        if len(best_points) >= 2:
            parts.append(polyline(best_points, color, 4.2))
        if best_points:
            parts.append(circle(best_points[-1][0], best_points[-1][1], 5.3, color, "white", 1.5))
    parts.append(f'<rect x="{inset_left}" y="{inset_top}" width="{inset_w}" height="{inset_h}" fill="white" opacity="0.965" stroke="#222" stroke-width="1.2"/>')
    for xtick in inset_xticks:
        px = inset_sx(xtick)
        parts.append(line(px, inset_top, px, inset_top + inset_h, LIGHT_GRAY, 0.8))
        parts.append(f'<text x="{px:.1f}" y="{inset_top + inset_h + 20}" text-anchor="middle" class="tick">{xtick}</text>')
    for ytick in inset_yticks:
        py = inset_sy(ytick)
        parts.append(line(inset_left, py, inset_left + inset_w, py, LIGHT_GRAY, 0.8))
        parts.append(f'<text x="{inset_left - 8}" y="{py + 5:.1f}" text-anchor="end" class="tick">{fmt_axis_tick(ytick)}</text>')
    for case in case_names:
        color = case_colors.get(case, GRAY)
        inset_points = scaled_points_for_series(case, "Best-so-far episode training return", inset_sx, inset_sy, inset_x_max)
        if len(inset_points) >= 2:
            parts.append(polyline(inset_points, color, 3.0))
    parts.append(f'<text x="{inset_left + 12}" y="{inset_top - 8}" class="note">0-{inset_x_max} steps</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top + plot_h + 66}" text-anchor="middle" class="label">Adaptation steps</text>')
    parts.append(f'<text x="{left - 78}" y="{top + plot_h / 2}" transform="rotate(-90 {left - 78},{top + plot_h / 2})" text-anchor="middle" class="label">Best-so-far episode training return</text>')
    lx, ly = 360, 625
    parts.append(f'<rect x="{lx}" y="{ly}" width="660" height="42" fill="white" stroke="#222" stroke-width="1.0"/>')
    offset = 26
    for case in case_names:
        color = case_colors.get(case, GRAY)
        parts.append(line(lx + offset, ly + 21, lx + offset + 42, ly + 21, color, 4.0))
        parts.append(f'<text x="{lx + offset + 54}" y="{ly + 27}" class="note">{case}</text>')
        offset += 155
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")

    def png_draw(image, draw, font):
        tick_font, label_font, note_font = font(17), font(22), font(17)
        def text(x, y, value, fnt, anchor=None):
            kwargs = {"fill": TEXT, "font": fnt}
            if anchor:
                kwargs["anchor"] = anchor
            draw.text((x, y), value, **kwargs)

        draw.rectangle((left, top, left + plot_w, top + plot_h), outline=TEXT, width=2)
        for xtick in xticks:
            px = sx(xtick)
            draw.line((px, top, px, top + plot_h), fill=LIGHT_GRAY, width=1)
            text(px, top + plot_h + 12, str(xtick), tick_font, "ma")
        for ytick in y_ticks:
            py = sy(ytick)
            draw.line((left, py, left + plot_w, py), fill=LIGHT_GRAY, width=1)
            text(left - 12, py, fmt_axis_tick(ytick), tick_font, "rm")
        for case in case_names:
            color = case_colors.get(case, GRAY)
            best_points = points_for_series(case, "Best-so-far episode training return")
            if len(best_points) >= 2:
                draw.line(best_points, fill=hex_to_rgb(color) + (255,), width=5)
            if best_points:
                px, py = best_points[-1]
                draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=hex_to_rgb(color) + (255,), outline=(255, 255, 255, 255), width=2)
        draw.rectangle((inset_left, inset_top, inset_left + inset_w, inset_top + inset_h), fill=(255, 255, 255, 245), outline=TEXT, width=1)
        for xtick in inset_xticks:
            px = inset_sx(xtick)
            draw.line((px, inset_top, px, inset_top + inset_h), fill=LIGHT_GRAY, width=1)
            text(px, inset_top + inset_h + 7, str(xtick), tick_font, "ma")
        for ytick in inset_yticks:
            py = inset_sy(ytick)
            draw.line((inset_left, py, inset_left + inset_w, py), fill=LIGHT_GRAY, width=1)
            text(inset_left - 8, py, fmt_axis_tick(ytick), tick_font, "rm")
        for case in case_names:
            color = case_colors.get(case, GRAY)
            inset_points = scaled_points_for_series(case, "Best-so-far episode training return", inset_sx, inset_sy, inset_x_max)
            if len(inset_points) >= 2:
                draw.line(inset_points, fill=hex_to_rgb(color) + (255,), width=3)
        text(inset_left + 12, inset_top - 26, f"0-{inset_x_max} steps", note_font)
        text(left + plot_w / 2, top + plot_h + 44, "Adaptation steps", label_font, "ma")
        draw_rotated_text(image, "Best-so-far episode training return", (left - 78, top + plot_h / 2), label_font, 90)

        lx, ly = 360, 625
        draw.rectangle((lx, ly, lx + 660, ly + 42), fill=(255, 255, 255, 245), outline=TEXT, width=1)
        offset = 26
        for case in case_names:
            color = case_colors.get(case, GRAY)
            draw.line((lx + offset, ly + 21, lx + offset + 42, ly + 21), fill=hex_to_rgb(color) + (255,), width=5)
            text(lx + offset + 54, ly + 10, case, note_font)
            offset += 155

    draw_png_from_svg_like(png_path, width, height, png_draw)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_json(RESULTS_DIR / "few_shot_adaptation_benchmark.json")
    table_rows, case_rows = collect_cases(data)
    summary_rows = table6_summary_rows(data, table_rows)

    write_table_csv(OUT_DIR / "table6_few_shot_adaptation_results.csv", summary_rows)
    write_case_csv(OUT_DIR / "table6_few_shot_case_definitions.csv", case_rows)
    write_table_md(OUT_DIR / "table6_few_shot_adaptation_results.md", summary_rows)
    write_table_svg(OUT_DIR / "table6_few_shot_adaptation_results.svg", OUT_DIR / "table6_few_shot_adaptation_results.png", summary_rows)

    fig10_rows = fig10_rows_from_benchmark(data, table_rows)
    write_fig10_source(OUT_DIR / "fig10_few_shot_adaptation_episode_return_curves_source.csv", fig10_rows)
    write_fig10(OUT_DIR / "fig10_few_shot_adaptation_episode_return_curves.svg", OUT_DIR / "fig10_few_shot_adaptation_episode_return_curves.png", fig10_rows)

    records = geometry_records(table_rows)
    write_fig11_source(OUT_DIR / "fig11_airfoil_geometry_adaptation_source.csv", records)
    write_fig11(OUT_DIR / "fig11_airfoil_geometry_adaptation.svg", OUT_DIR / "fig11_airfoil_geometry_adaptation.png", records)

    for name in [
        "table6_few_shot_adaptation_results.csv",
        "table6_few_shot_adaptation_results.md",
        "table6_few_shot_adaptation_results.svg",
        "table6_few_shot_adaptation_results.png",
        "fig10_few_shot_adaptation_episode_return_curves.svg",
        "fig10_few_shot_adaptation_episode_return_curves.png",
        "fig11_airfoil_geometry_adaptation.svg",
        "fig11_airfoil_geometry_adaptation.png",
    ]:
        print(f"Saved: {OUT_DIR / name}")

    print(f"Cases: {len(case_rows)}")
    print(f"Table summary rows: {len(summary_rows)}")
    print(f"Milestone rows used for Fig. 11: {len(table_rows)}")
    for row in case_rows:
        print(f"{row['Case']}: {row['Condition']}, selected few-shot step={row['Selected few-shot step']}")


if __name__ == "__main__":
    main()
