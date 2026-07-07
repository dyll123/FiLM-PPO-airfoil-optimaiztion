"""Create Table 7, Table 8 and Fig. 12 for the paper.

Inputs:
results/paper_figures/table6_few_shot_adaptation_results.csv
results/table7_few_shot_vs_traditional_details.json
    results/pareto_quality_metrics.json
    results/pareto_sampling_summary.json
    results/*pareto_front.csv

Outputs:
results/paper_figures/table7_few_shot_vs_traditional.{csv,md,svg,png}
results/paper_figures/table8_pareto_quality_metrics.{csv,md,svg,png}
results/paper_figures/fig12_pareto_front_comparison.{csv,svg,png}
"""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Callable, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "paper_figures"

TEXT = "#222222"
GRID = "#D9D9D9"
HEADER_BG = "#F2F4F7"
ALT_BG = "#FAFAFA"
GREEN = "#138A36"
RED = "#D64B4B"
ORANGE = "#D97706"

TABLE7_METHODS = ("Pure RL", "Few-shot adapted RL", "Hybrid RL", "NSGA-II")
FIG11_METHODS = ("Few-shot adapted RL", "NSGA-II")
FIG11_STYLE = {
    "Few-shot adapted RL": ("triangle", GREEN),
    "NSGA-II": ("square", RED),
}
FIG11_LEGEND = (
    ("Few-shot adapted RL", "triangle", GREEN),
    ("NSGA-II", "square", RED),
)

TABLE6_FIELDS = ["Case", "Type", "Method", "Budget", "Best ckpt", "Design score", "Cl", "L/D", "Area", "Cl error (%)", "Feasible"]
TABLE7_FIELDS = [
    "Method",
    "Front size",
    "Unique pts",
    "Feasible pts",
    "HV",
    "HV/NSGA-II",
    "Covers NSGA-II",
    "Best L/D",
    "Best q_area",
    "Budget",
]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def fmt(value: object, digits: int = 3) -> str:
    value = safe_float(value)
    return "-" if math.isnan(value) else f"{value:.{digits}f}"


def fmt_percent(value: object, digits: int = 1) -> str:
    value = safe_float(value)
    return "-" if math.isnan(value) else f"{100.0 * value:.{digits}f}%"


def normalize_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def condition_type(name: str) -> str:
    if name.startswith("interp"):
        return "Interpolation"
    if name.startswith("shift"):
        return "Shift"
    if name.startswith("extrap"):
        return "Extrapolation"
    return "Unseen"


def best_checkpoint_label(value: object) -> str:
    text = str(value).strip()
    return "Zero-shot" if text in {"0", "0.0"} else text


def condition_names_from_details(details: dict) -> dict[str, str]:
    names = {}
    for item in details.get("traditional_details", []):
        case = str(item.get("case", ""))
        condition = item.get("condition", {})
        names[case] = str(condition.get("name", ""))
    return names


def table6_design_from_result(result: dict) -> dict:
    if "ld_mean" in result and "q_area" in result:
        return dict(result)
    for key in ("best_feasible_design", "best_reward_design", "reported_best_design", "final_objectives"):
        design = result.get(key)
        if isinstance(design, dict) and design:
            return dict(design)
    return {}


def design_score(design: dict) -> float:
    score = safe_float(design.get("reward"), safe_float(design.get("weighted_sum")))
    if math.isfinite(score):
        return score
    ld_weight = safe_float(design.get("ld_weight"))
    area_weight = safe_float(design.get("area_weight"))
    ld_normalized = safe_float(design.get("ld_normalized"))
    q_area = safe_float(design.get("q_area"))
    gate = safe_float(design.get("gate_total"), 1.0)
    if all(math.isfinite(value) for value in [ld_weight, area_weight, ld_normalized, q_area, gate]):
        return gate * (ld_weight * ld_normalized + area_weight * q_area)
    return float("nan")


def best_design_score_few_shot_rows(details: dict) -> dict[str, dict]:
    benchmark_path = RESULTS_DIR / "few_shot_adaptation_benchmark.json"
    if not benchmark_path.exists():
        return {}
    benchmark = load_json(benchmark_path)
    condition_names = condition_names_from_details(details)
    rows: dict[str, dict] = {}
    for idx, task in enumerate(benchmark.get("tasks", []), start=1):
        case = f"Case {idx}"
        candidates = []
        for run in task.get("few_shot", []):
            result = run.get("result") or {}
            design = table6_design_from_result(result)
            if not design:
                continue
            score = design_score(design)
            candidates.append(
                (
                    safe_float(score, -1e300),
                    safe_float(result.get("episode_reward"), -1e300),
                    safe_float(run.get("validation_score"), -1e300),
                    safe_float(design.get("ld_mean"), -1e300),
                    safe_float(design.get("q_area"), -1e300),
                    -int(run.get("adaptation_steps", 0)),
                    run,
                    design,
                )
            )
        if not candidates:
            continue
        score, _reward, _validation, _ld, _q, _neg_steps, run, design = max(candidates, key=lambda item: item[:6])
        condition_name = condition_names.get(case, str((task.get("condition") or {}).get("name", "")))
        steps = int(run.get("adaptation_steps", 0))
        rows[case] = {
            "Case": case,
            "Type": condition_type(condition_name),
            "Method": "Few-shot FiLM-PPO",
            "Budget": f"{steps} steps",
            "Best ckpt": str(steps),
            "Design score": fmt(score, 3),
            "Cl": fmt(design.get("cl_cruise"), 4),
            "L/D": fmt(design.get("ld_mean"), 3),
            "Area": fmt(design.get("area"), 5),
            "q_area": fmt(design.get("q_area"), 3),
            "Cl error (%)": fmt(abs(safe_float(design.get("cl_error_rel"), 0.0)) * 100.0, 2),
            "Feasible": str(bool(design.get("is_feasible_gate", False))),
        }
    return rows


def traditional_design_lookup(details: dict) -> dict[tuple[str, str], dict]:
    lookup: dict[tuple[str, str], dict] = {}
    for item in details.get("traditional_details", []):
        case = str(item.get("case", ""))
        for method, output in (item.get("outputs") or {}).items():
            summary = output.get("summary") or {}
            candidates = list(output.get("pareto_front") or [])
            if candidates:
                design = dict(
                    max(
                        candidates,
                        key=lambda row: (
                            safe_float(design_score(row), -1e300),
                            safe_float(row.get("ld_mean"), -1e300),
                            safe_float(row.get("q_area"), -1e300),
                        ),
                    )
                )
            else:
                design = dict(summary.get("best_design") or {})
            if "cl_cruise" not in design and summary.get("cl") is not None:
                design["cl_cruise"] = summary.get("cl")
            lookup[(case, method)] = design
    return lookup


def build_table6_rows() -> list[dict]:
    details_path = RESULTS_DIR / "table7_few_shot_vs_traditional_details.json"
    if not details_path.exists():
        details_path = RESULTS_DIR / "table6_few_shot_vs_traditional_details.json"
    details = load_json(details_path)
    selected_few_shot = best_design_score_few_shot_rows(details)
    traditional_designs = traditional_design_lookup(details)
    traditional_by_case: dict[str, list[dict]] = {}

    for row in details.get("table_rows", []):
        method = str(row.get("Method", ""))
        if "FiLM-PPO" in method:
            continue
        traditional_by_case.setdefault(str(row.get("Case", "")), []).append(row)

    rows: list[dict] = []
    for case in sorted(selected_few_shot, key=lambda value: int(value.split()[1])):
        few = selected_few_shot[case]
        rows.append(few)
        for old in traditional_by_case.get(case, []):
            method = str(old.get("Method", ""))
            design = traditional_designs.get((case, method), {})
            rows.append(
                {
                    "Case": case,
                    "Type": old.get("Type", few.get("Type", "")),
                    "Method": method,
                    "Budget": old.get("Budget", ""),
                    "Best ckpt": "-",
                    "Design score": fmt(design_score(design), 3),
                    "Cl": fmt(design.get("cl_cruise"), 4),
                    "L/D": fmt(design.get("ld_mean"), 3),
                    "Area": fmt(design.get("area"), 5),
                    "q_area": fmt(design.get("q_area"), 3),
                    "Cl error (%)": fmt(abs(safe_float(design.get("cl_error_rel"), 0.0)) * 100.0, 2),
                    "Feasible": old.get("Feasible", ""),
                }
            )
    return rows


def objective_point(row: dict) -> tuple[float, float]:
    return (
        safe_float(row.get("ld_mean"), safe_float(row.get("L/D"))),
        safe_float(row.get("q_area")),
    )


def dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and (a[0] > b[0] or a[1] > b[1])


def unique_points(rows: Sequence[dict]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    seen = set()
    for row in rows:
        point = objective_point(row)
        if not all(math.isfinite(v) for v in point):
            continue
        key = (round(point[0], 10), round(point[1], 10))
        if key not in seen:
            seen.add(key)
            out.append(point)
    return out


def nondominated_front(rows: Sequence[dict]) -> list[dict]:
    feasible = [row for row in rows if feasible_count([row]) > 0]
    out = []
    for row in feasible:
        point = objective_point(row)
        if not all(math.isfinite(v) for v in point):
            continue
        if not any(other is not row and dominates(objective_point(other), point) for other in feasible):
            out.append(row)

    unique = []
    seen = set()
    for row in sorted(out, key=lambda item: objective_point(item)):
        point = objective_point(row)
        key = (round(point[0], 10), round(point[1], 10))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def hypervolume_2d(points: Sequence[tuple[float, float]], reference: tuple[float, float]) -> float:
    front = [
        point for point in unique_points([{"ld_mean": p[0], "q_area": p[1]} for p in points])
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
    return float(sum(any(dominates(src, tgt) for src in source) for tgt in target) / len(target))


def feasible_count(rows: Sequence[dict]) -> int:
    count = 0
    for row in rows:
        if "is_feasible_gate" in row:
            count += int(normalize_bool(row.get("is_feasible_gate")))
        elif "is_feasible" in row:
            count += int(normalize_bool(row.get("is_feasible")))
        elif safe_float(row.get("constraint_violation"), 0.0) <= 1.0e-12:
            count += 1
    return count


def few_shot_budget_counts() -> tuple[int, int]:
    scan_path = RESULTS_DIR / "rl_few_shot_adapted_weight_scan.json"
    if not scan_path.exists():
        return 0, 0
    scan = load_json(scan_path)
    candidates = scan.get("candidates") or []
    if candidates:
        zero_count = sum(1 for row in candidates if int(safe_float(row.get("adaptation_steps"), -1)) == 0)
        few_count = sum(1 for row in candidates if int(safe_float(row.get("adaptation_steps"), 0)) > 0)
        return int(zero_count), int(few_count)

    task_count = len(scan.get("benchmark", {}).get("tasks", []))
    step_count = len(scan.get("adaptation_steps", []))
    return int(task_count), int(task_count * step_count)


def method_budget(method: str, summary: dict, nsga_summary: dict) -> str:
    zero_count, few_count = few_shot_budget_counts()
    checkpoint_count = zero_count + few_count
    if method == "Pure RL":
        return f"{int(summary.get('candidate_count', 0))} evals"
    if method == "Few-shot adapted RL":
        return f"{zero_count} zero-shot + {few_count} ckpts"
    if method == "Hybrid RL":
        total = int(summary.get("candidate_count", 0)) + checkpoint_count
        return f"{total} evals"
    if method == "NSGA-II":
        return f"{int(nsga_summary.get('function_evaluations', 0))} evals"
    return "-"


def design_from_run(run: dict) -> dict:
    result = run.get("result") or run
    if "ld_mean" in result and "q_area" in result:
        return dict(result)
    for key in ("best_feasible_design", "best_reward_design", "reported_best_design", "final_objectives"):
        design = result.get(key)
        if isinstance(design, dict) and design:
            return dict(design)
    return {}


def checkpoint_candidate_from_run(task: dict, run: dict, weight_index: int, source: str) -> dict:
    design = design_from_run(run or {})
    if not design:
        return {}
    condition = task.get("condition", {})
    design.update(
        {
            "method": "Few-shot adapted RL",
            "source": source,
            "weight_index": weight_index,
            "ld_weight": condition.get("ld_ratio"),
            "area_weight": condition.get("area"),
            "condition_name": condition.get("name"),
            "target_cl": condition.get("target_cl"),
            "adaptation_steps": int((run or {}).get("adaptation_steps", 0)),
            "validation_score": safe_float((run or {}).get("validation_score")),
            "is_validation_best": bool((run or {}).get("is_validation_best", False)),
            "is_selected_checkpoint": bool((run or {}).get("is_selected_checkpoint", False)),
            "adaptation_protocol": (run or {}).get("protocol", "few_shot"),
            "checkpoint_path": (run or {}).get("checkpoint_path"),
        }
    )
    return design


def history_candidate_from_task(task: dict, weight_index: int) -> dict:
    run = task.get("selected_checkpoint") or task.get("best_few_shot")
    row = checkpoint_candidate_from_run(task, run or {}, weight_index, "recorded_history_best")
    if row:
        row.update(
            {
                "is_validation_best": True,
                "is_selected_checkpoint": True,
                "checkpoint_path": task.get("selected_checkpoint_path") or (run or {}).get("checkpoint_path"),
            }
        )
    return row


def zero_shot_candidate_from_task(task: dict, weight_index: int) -> dict:
    run = task.get("zero_shot_candidate") or {"protocol": "zero_shot", "adaptation_steps": 0, "result": task.get("zero_shot")}
    row = checkpoint_candidate_from_run(task, run, weight_index, "zero_shot_step_0000")
    if not row:
        return {}
    row.update(
        {
            "adaptation_steps": 0,
            "validation_score": safe_float((run or {}).get("validation_score"), safe_float(task.get("zero_shot_validation_score"))),
            "adaptation_protocol": "zero_shot",
            "checkpoint_path": (run or {}).get("checkpoint_path", ""),
        }
    )
    return row


def few_shot_checkpoint_candidates_from_task(task: dict, weight_index: int) -> list[dict]:
    rows = []
    zero = zero_shot_candidate_from_task(task, weight_index)
    if zero:
        rows.append(zero)
    for run in task.get("few_shot", []):
        steps = int(run.get("adaptation_steps", 0))
        row = checkpoint_candidate_from_run(task, run, weight_index, f"few_shot_step_{steps:04d}")
        if row:
            rows.append(row)
    return rows


def recorded_few_shot_history_candidates() -> list[dict]:
    scan_path = RESULTS_DIR / "rl_few_shot_adapted_weight_scan.json"
    if scan_path.exists():
        scan = load_json(scan_path)
        candidates = [dict(row) for row in scan.get("candidates", [])]
        if candidates:
            return candidates

        reconstructed = []
        for weight_index, task in enumerate(scan.get("benchmark", {}).get("tasks", [])):
            reconstructed.extend(few_shot_checkpoint_candidates_from_task(task, weight_index))
        if reconstructed:
            return reconstructed

        selected = [dict(row) for row in scan.get("selected_candidates", [])]
        if selected:
            return selected

    csv_path = RESULTS_DIR / "rl_few_shot_adapted_candidates.csv"
    return read_csv(csv_path) if csv_path.exists() else []


def recorded_few_shot_adaptation_candidates() -> list[dict]:
    return recorded_few_shot_history_candidates()


def traditional_details_path() -> Path | None:
    for name in ("table7_few_shot_vs_traditional_details.json", "table6_few_shot_vs_traditional_details.json"):
        path = RESULTS_DIR / name
        if path.exists():
            return path
    return None


def traditional_method_front(method: str) -> list[dict]:
    path = traditional_details_path()
    if path is None:
        return []
    details = load_json(path)
    rows: list[dict] = []
    for item in details.get("traditional_details", []):
        case = str(item.get("case", ""))
        condition = item.get("condition") or {}
        output = (item.get("outputs") or {}).get(method, {})
        for row in output.get("pareto_front") or []:
            candidate = dict(row)
            candidate.setdefault("method", method)
            candidate.setdefault("source", "traditional_details")
            candidate.setdefault("case", case)
            candidate.setdefault("condition_name", condition.get("name", ""))
            rows.append(candidate)
    return nondominated_front(rows)


def method_fronts_for_fig11() -> dict[str, list[dict]]:
    pure = read_csv(RESULTS_DIR / "rl_weight_scan_pareto_front.csv")
    few_history = nondominated_front(recorded_few_shot_adaptation_candidates())
    nsga = read_csv(RESULTS_DIR / "nsga2_pareto_front.csv")
    if not nsga:
        nsga = traditional_method_front("NSGA-II")
    hybrid = nondominated_front(list(pure) + list(few_history))
    return {
        "Pure RL": pure,
        "Few-shot adapted RL": few_history,
        "Hybrid RL": hybrid,
        "NSGA-II": nsga,
    }


def build_table7_rows() -> list[dict]:
    metrics = load_json(RESULTS_DIR / "pareto_quality_metrics.json")
    summary = load_json(RESULTS_DIR / "pareto_sampling_summary.json")
    nsga_path = RESULTS_DIR / "nsga2_baseline.json"
    nsga = load_json(nsga_path).get("summary", {}) if nsga_path.exists() else {}
    if not nsga:
        path = traditional_details_path()
        if path is not None:
            details = load_json(path)
            nsga = {"function_evaluations": details.get("settings", {}).get("sobol_evaluations", 0)}
    fronts = method_fronts_for_fig11()
    baseline = metrics.get("reference_points", {}).get("baseline", {})
    reference = (safe_float(baseline.get("ld_mean")), safe_float(baseline.get("q_area")))
    nsga_hv = hypervolume_2d(unique_points(fronts["NSGA-II"]), reference)
    nsga_points = unique_points(fronts["NSGA-II"])

    rows: list[dict] = []
    for method in TABLE7_METHODS:
        front = fronts[method]
        points = unique_points(front)
        hv = hypervolume_2d(points, reference)
        rows.append(
            {
                "Method": method,
                "Front size": str(len(front)),
                "Unique pts": str(len(points)),
                "Feasible pts": str(feasible_count(front)),
                "HV": fmt(hv, 2),
                "HV/NSGA-II": fmt(hv / nsga_hv if nsga_hv > 0 else float("nan"), 3),
                "Covers NSGA-II": fmt_percent(coverage_rate(points, nsga_points), 1) if method != "NSGA-II" else "-",
                "Best L/D": fmt(max((objective_point(row)[0] for row in front), default=float("nan")), 3),
                "Best q_area": fmt(max((objective_point(row)[1] for row in front), default=float("nan")), 3),
                "Budget": method_budget(method, summary, nsga),
            }
        )
    return rows


def table_svg(path: Path, png_path: Path, rows: Sequence[dict], fields: Sequence[str], title: str, widths: Sequence[int]) -> None:
    row_h = 42
    header_h = 50
    title_h = 48
    margin = 28
    width = int(sum(widths) + margin * 2)
    height = int(title_h + header_h + row_h * len(rows) + margin * 2)
    x0 = margin
    y0 = margin + title_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.title{font-size:24px;font-weight:700}.head{font-size:16px;font-weight:700}.cell{font-size:15px}</style>',
        f'<text x="{width / 2:.1f}" y="{margin + 22}" text-anchor="middle" class="title">{html.escape(title)}</text>',
    ]
    y = y0
    x = x0
    for field, col_w in zip(fields, widths):
        parts.append(f'<rect x="{x}" y="{y}" width="{col_w}" height="{header_h}" fill="{HEADER_BG}" stroke="#333" stroke-width="1"/>')
        parts.append(f'<text x="{x + col_w / 2:.1f}" y="{y + 31}" text-anchor="middle" class="head">{html.escape(field)}</text>')
        x += col_w
    for i, row in enumerate(rows):
        y = y0 + header_h + i * row_h
        x = x0
        bg = ALT_BG if i % 2 else "white"
        for field, col_w in zip(fields, widths):
            parts.append(f'<rect x="{x}" y="{y}" width="{col_w}" height="{row_h}" fill="{bg}" stroke="#DDD" stroke-width="1"/>')
            value = html.escape(str(row.get(field, "")))
            parts.append(f'<text x="{x + col_w / 2:.1f}" y="{y + 26}" text-anchor="middle" class="cell">{value}</text>')
            x += col_w
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")

    draw_table_png(png_path, rows, fields, title, widths, width, height, margin, title_h, header_h, row_h)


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


def draw_table_png(
    path: Path,
    rows: Sequence[dict],
    fields: Sequence[str],
    title: str,
    widths: Sequence[int],
    width: int,
    height: int,
    margin: int,
    title_h: int,
    header_h: int,
    row_h: int,
) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = get_font(24, True)
    head_font = get_font(16, True)
    cell_font = get_font(15)
    draw.text((width / 2, margin + 6), title, fill=TEXT, font=title_font, anchor="ma")
    y0 = margin + title_h
    x0 = margin
    x = x0
    for field, col_w in zip(fields, widths):
        draw.rectangle((x, y0, x + col_w, y0 + header_h), fill=hex_to_rgb(HEADER_BG) + (255,), outline=TEXT)
        draw.text((x + col_w / 2, y0 + header_h / 2), field, fill=TEXT, font=head_font, anchor="mm")
        x += col_w
    for i, row in enumerate(rows):
        y = y0 + header_h + i * row_h
        x = x0
        bg = hex_to_rgb(ALT_BG) + (255,) if i % 2 else (255, 255, 255, 255)
        for field, col_w in zip(fields, widths):
            draw.rectangle((x, y, x + col_w, y + row_h), fill=bg, outline=(221, 221, 221, 255))
            draw.text((x + col_w / 2, y + row_h / 2), str(row.get(field, "")), fill=TEXT, font=cell_font, anchor="mm")
            x += col_w
    image.save(path)


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def scale_fn(domain: tuple[float, float], pixels: tuple[float, float]) -> Callable[[float], float]:
    d0, d1 = domain
    p0, p1 = pixels
    if d1 == d0:
        return lambda value: (p0 + p1) / 2.0
    return lambda value: p0 + (value - d0) / (d1 - d0) * (p1 - p0)


def marker_svg(x: float, y: float, marker: str, color: str, size: float = 8.0) -> str:
    if marker == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size:.2f}" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="1.5"/>'
    if marker == "square":
        return f'<rect x="{x - size:.2f}" y="{y - size:.2f}" width="{2 * size:.2f}" height="{2 * size:.2f}" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="1.5"/>'
    if marker == "triangle":
        pts = [(x, y - 1.25 * size), (x - 1.15 * size, y + size), (x + 1.15 * size, y + size)]
        return '<polygon points="' + " ".join(f"{px:.2f},{py:.2f}" for px, py in pts) + f'" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="1.5"/>'
    return star_svg(x, y, size * 1.7, color)


def star_points(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    points = []
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = radius if i % 2 == 0 else radius * 0.43
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return points


def star_svg(cx: float, cy: float, radius: float, color: str) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in star_points(cx, cy, radius))
    return f'<polygon points="{pts}" fill="{color}" stroke="#111" stroke-width="1.5"/>'


def line_svg(points: Sequence[tuple[float, float]], color: str, width: float = 2.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>'


def fig11_records() -> list[dict]:
    fronts = method_fronts_for_fig11()
    records = []
    for method in FIG11_METHODS:
        seen = set()
        for row in fronts[method]:
            point = objective_point(row)
            key = (round(point[0], 10), round(point[1], 10))
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "Method": method,
                    "Source": row.get("source", ""),
                    "L/D": point[0],
                    "q_area": point[1],
                }
            )
    return records


def write_fig11_source(path: Path, rows: Sequence[dict]) -> None:
    write_csv(path, rows, ["Method", "Source", "L/D", "q_area"])


def write_fig11(
    path: Path,
    png_path: Path,
    rows: Sequence[dict],
    title: str = "",
) -> None:
    width, height = 1360, 760
    left, top = 115, 82
    plot_w, plot_h = 1060, 500
    finite = [row for row in rows if math.isfinite(safe_float(row.get("L/D"))) and math.isfinite(safe_float(row.get("q_area")))]
    x_values = [safe_float(row["L/D"]) for row in finite]
    y_values = [safe_float(row["q_area"]) for row in finite]
    x_min = math.floor((min(x_values) - 1.0) / 5.0) * 5.0
    x_max = math.ceil((max(x_values) + 1.0) / 5.0) * 5.0
    y_min = math.floor((min(y_values) - 2.0) / 5.0) * 5.0
    y_max = math.ceil((max(y_values) + 1.0) / 5.0) * 5.0
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    style = FIG11_STYLE

    def method_rows(method: str) -> list[dict]:
        return sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))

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
        marker, color = style[method]
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["q_area"]))) for row in method_rows(method)]
        if len(points) >= 2:
            parts.append(line_svg(points, color, 2.2))
        for x, y in points:
            parts.append(marker_svg(x, y, marker, color, 7.5))
    if title:
        parts.append(f'<text x="{left + plot_w / 2}" y="{top - 35}" text-anchor="middle" class="title">{html.escape(title)}</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top + plot_h + 70}" text-anchor="middle" class="label">Lift-to-drag ratio L/D</text>')
    parts.append(f'<text x="{left - 76}" y="{top + plot_h / 2}" transform="rotate(-90 {left - 76},{top + plot_h / 2})" text-anchor="middle" class="label">Area satisfaction score q_area</text>')

    lx, ly = 815, 615
    parts.append(f'<rect x="{lx}" y="{ly}" width="405" height="64" fill="white" stroke="#222" stroke-width="1.2"/>')
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        parts.append(marker_svg(lx + 22, yy - 5, marker, color, 6.0))
        parts.append(f'<text x="{lx + 45}" y="{yy}" class="note">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    draw_fig11_png(png_path, rows, style, (width, height), (left, top, plot_w, plot_h), (x_min, x_max, y_min, y_max), title)


def fig11_casewise_records(table6_rows: Sequence[dict]) -> list[dict]:
    records = []
    for row in table6_rows:
        method = row.get("Method", "")
        if method == "Few-shot FiLM-PPO":
            label = "Few-shot adapted RL"
        elif method == "NSGA-II":
            label = "NSGA-II"
        else:
            continue
        records.append(
            {
                "Method": label,
                "Source": row.get("Case", ""),
                "L/D": safe_float(row.get("L/D")),
                "q_area": safe_float(row.get("q_area")),
            }
        )
    return records


def area_saturation_index(q_area: object, eps: float = 1.0e-4) -> float:
    gap = max(50.0 - safe_float(q_area), eps)
    return math.log10(50.0 / gap)


def fig11_index_records(rows: Sequence[dict]) -> list[dict]:
    out = []
    for row in rows:
        q_area = safe_float(row.get("q_area"))
        if not math.isfinite(q_area):
            continue
        out.append(
            {
                "Method": row.get("Method"),
                "Source": row.get("Source", ""),
                "L/D": safe_float(row.get("L/D")),
                "q_area": q_area,
                "Area gap": max(0.0, 50.0 - q_area),
                "Area saturation index": area_saturation_index(q_area),
            }
        )
    return out


def write_fig11_index_source(path: Path, rows: Sequence[dict]) -> None:
    formatted = []
    for row in rows:
        formatted.append(
            {
                "Method": row.get("Method"),
                "Source": row.get("Source", ""),
                "L/D": fmt(row.get("L/D"), 8),
                "q_area": fmt(row.get("q_area"), 8),
                "Area gap": fmt(row.get("Area gap"), 8),
                "Area saturation index": fmt(row.get("Area saturation index"), 8),
            }
        )
    write_csv(path, formatted, ["Method", "Source", "L/D", "q_area", "Area gap", "Area saturation index"])


def write_fig11_index(path: Path, png_path: Path, rows: Sequence[dict]) -> None:
    width, height = 1360, 760
    left, top = 115, 82
    plot_w, plot_h = 1060, 500
    finite = [
        row for row in rows
        if math.isfinite(safe_float(row.get("L/D"))) and math.isfinite(safe_float(row.get("Area saturation index")))
    ]
    x_values = [safe_float(row["L/D"]) for row in finite]
    y_values = [safe_float(row["Area saturation index"]) for row in finite]
    x_min = math.floor((min(x_values) - 1.0) / 5.0) * 5.0
    x_max = math.ceil((max(x_values) + 1.0) / 5.0) * 5.0
    y_min = max(0.0, math.floor((min(y_values) - 0.2) * 2.0) / 2.0)
    y_max = math.ceil((max(y_values) + 0.2) * 2.0) / 2.0
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    style = FIG11_STYLE

    def method_rows(method: str) -> list[dict]:
        return sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))

    y_ticks = [y_min + 0.5 * i for i in range(int(round((y_max - y_min) / 0.5)) + 1)]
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
    for ytick in y_ticks:
        py = sy(float(ytick))
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + plot_w}" y2="{py:.2f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{py + 5:.1f}" text-anchor="end" class="tick">{ytick:.1f}</text>')
    for method in FIG11_METHODS:
        marker, color = style[method]
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["Area saturation index"]))) for row in method_rows(method)]
        if len(points) >= 2:
            parts.append(line_svg(points, color, 2.2))
        for x, y in points:
            parts.append(marker_svg(x, y, marker, color, 7.5))
    parts.append(f'<text x="{left + plot_w / 2}" y="{top - 35}" text-anchor="middle" class="title">Pareto comparison with area saturation index</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top + plot_h + 70}" text-anchor="middle" class="label">Lift-to-drag ratio L/D</text>')
    parts.append(f'<text x="{left - 78}" y="{top + plot_h / 2}" transform="rotate(-90 {left - 78},{top + plot_h / 2})" text-anchor="middle" class="label">Area saturation index</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{top - 8}" text-anchor="middle" class="note">Index = log10(50 / max(50 - q_area, 1e-4)); larger values are closer to q_area saturation.</text>')

    lx, ly = 815, 615
    parts.append(f'<rect x="{lx}" y="{ly}" width="405" height="64" fill="white" stroke="#222" stroke-width="1.2"/>')
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 24 + i * 24
        parts.append(marker_svg(lx + 22, yy - 5, marker, color, 6.0))
        parts.append(f'<text x="{lx + 45}" y="{yy}" class="note">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    draw_fig11_index_png(png_path, rows, style, (width, height), (left, top, plot_w, plot_h), (x_min, x_max, y_min, y_max))


def draw_fig11_index_png(
    path: Path,
    rows: Sequence[dict],
    style: dict,
    canvas: tuple[int, int],
    plot: tuple[int, int, int, int],
    domains: tuple[float, float, float, float],
) -> None:
    from PIL import Image, ImageDraw

    width, height = canvas
    left, top, plot_w, plot_h = plot
    x_min, x_max, y_min, y_max = domains
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = get_font(25, True)
    label_font = get_font(22)
    tick_font = get_font(17)
    note_font = get_font(17)
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))
    y_ticks = [y_min + 0.5 * i for i in range(int(round((y_max - y_min) / 0.5)) + 1)]

    draw.rectangle((left, top, left + plot_w, top + plot_h), outline=TEXT, width=2)
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        draw.line((px, top, px, top + plot_h), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((px, top + plot_h + 14), str(xtick), fill=TEXT, font=tick_font, anchor="ma")
    for ytick in y_ticks:
        py = sy(float(ytick))
        draw.line((left, py, left + plot_w, py), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((left - 12, py), f"{ytick:.1f}", fill=TEXT, font=tick_font, anchor="rm")

    def method_rows(method: str) -> list[dict]:
        return sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))

    for method in FIG11_METHODS:
        marker, color = style[method]
        rgb = hex_to_rgb(color) + (220,)
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["Area saturation index"]))) for row in method_rows(method)]
        if len(points) >= 2:
            draw.line(points, fill=rgb, width=3, joint="curve")
        for x, y in points:
            draw_marker(draw, x, y, marker, color, 8)
    draw.text((left + plot_w / 2, top - 58), "Pareto comparison with area saturation index", fill=TEXT, font=title_font, anchor="ma")
    draw.text((left + plot_w / 2, top + plot_h + 48), "Lift-to-drag ratio L/D", fill=TEXT, font=label_font, anchor="ma")
    draw_rotated_text(image, "Area saturation index", (left - 78, top + plot_h / 2), label_font, 90)
    draw.text((left + plot_w / 2, top - 24), "Index = log10(50 / max(50 - q_area, 1e-4)); larger values are closer to q_area saturation.", fill=TEXT, font=note_font, anchor="ma")
    lx, ly = 815, 615
    draw.rectangle((lx, ly, lx + 405, ly + 64), fill=(255, 255, 255, 245), outline=TEXT, width=1)
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 19 + i * 24
        draw_marker(draw, lx + 22, yy, marker, color, 7)
        draw.text((lx + 45, yy - 10), label, fill=TEXT, font=note_font)
    image.save(path)


def draw_fig11_png(
    path: Path,
    rows: Sequence[dict],
    style: dict,
    canvas: tuple[int, int],
    plot: tuple[int, int, int, int],
    domains: tuple[float, float, float, float],
    title: str = "Pareto front comparison in the L/D-q_area objective space",
) -> None:
    from PIL import Image, ImageDraw

    width, height = canvas
    left, top, plot_w, plot_h = plot
    x_min, x_max, y_min, y_max = domains
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = get_font(25, True)
    label_font = get_font(22)
    tick_font = get_font(17)
    note_font = get_font(17)
    sx = scale_fn((x_min, x_max), (left, left + plot_w))
    sy = scale_fn((y_min, y_max), (top + plot_h, top))

    draw.rectangle((left, top, left + plot_w, top + plot_h), outline=TEXT, width=2)
    for xtick in range(int(x_min), int(x_max) + 1, 5):
        px = sx(float(xtick))
        draw.line((px, top, px, top + plot_h), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((px, top + plot_h + 14), str(xtick), fill=TEXT, font=tick_font, anchor="ma")
    for ytick in range(int(y_min), int(y_max) + 1, 5):
        py = sy(float(ytick))
        draw.line((left, py, left + plot_w, py), fill=hex_to_rgb(GRID) + (255,), width=1)
        draw.text((left - 12, py), str(ytick), fill=TEXT, font=tick_font, anchor="rm")

    def method_rows(method: str) -> list[dict]:
        return sorted([row for row in rows if row["Method"] == method], key=lambda row: safe_float(row["L/D"]))

    for method in FIG11_METHODS:
        marker, color = style[method]
        rgb = hex_to_rgb(color) + (220,)
        points = [(sx(safe_float(row["L/D"])), sy(safe_float(row["q_area"]))) for row in method_rows(method)]
        if len(points) >= 2:
            draw.line(points, fill=rgb, width=3, joint="curve")
        for x, y in points:
            draw_marker(draw, x, y, marker, color, 8)
    if title:
        draw.text((left + plot_w / 2, top - 58), title, fill=TEXT, font=title_font, anchor="ma")
    draw.text((left + plot_w / 2, top + plot_h + 48), "Lift-to-drag ratio L/D", fill=TEXT, font=label_font, anchor="ma")
    draw_rotated_text(image, "Area satisfaction score q_area", (left - 76, top + plot_h / 2), label_font, 90)
    lx, ly = 815, 615
    draw.rectangle((lx, ly, lx + 405, ly + 64), fill=(255, 255, 255, 245), outline=TEXT, width=1)
    for i, (label, marker, color) in enumerate(FIG11_LEGEND):
        yy = ly + 19 + i * 24
        draw_marker(draw, lx + 22, yy, marker, color, 7)
        draw.text((lx + 45, yy - 10), label, fill=TEXT, font=note_font)
    image.save(path)


def draw_marker(draw, x: float, y: float, marker: str, color: str, size: float) -> None:
    rgb = hex_to_rgb(color) + (220,)
    outline = hex_to_rgb(color) + (255,)
    if marker == "circle":
        draw.ellipse((x - size, y - size, x + size, y + size), fill=rgb, outline=outline, width=2)
    elif marker == "square":
        draw.rectangle((x - size, y - size, x + size, y + size), fill=rgb, outline=outline, width=2)
    elif marker == "triangle":
        pts = [(x, y - 1.25 * size), (x - 1.15 * size, y + size), (x + 1.15 * size, y + size)]
        draw.polygon(pts, fill=rgb, outline=outline)
        draw.line(pts + [pts[0]], fill=outline, width=2)
    else:
        draw_star(draw, x, y, size * 1.9, color)


def draw_star(draw, x: float, y: float, radius: float, color: str) -> None:
    pts = star_points(x, y, radius)
    draw.polygon(pts, fill=hex_to_rgb(color) + (240,), outline=(17, 17, 17, 255))
    draw.line(pts + [pts[0]], fill=(17, 17, 17, 255), width=2)


def draw_rotated_text(image, text_value: str, center: tuple[float, float], font, angle: int = 90) -> None:
    from PIL import Image, ImageDraw

    bbox = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), text_value, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tile = Image.new("RGBA", (text_w + 12, text_h + 12), (255, 255, 255, 0))
    tile_draw = ImageDraw.Draw(tile)
    tile_draw.text((6 - bbox[0], 6 - bbox[1]), text_value, fill=TEXT, font=font)
    rotated = tile.rotate(angle, expand=True)
    x = int(center[0] - rotated.width / 2)
    y = int(center[1] - rotated.height / 2)
    image.paste(rotated, (x, y), rotated)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    table6_rows = build_table6_rows()
    write_csv(OUT_DIR / "table7_few_shot_vs_traditional.csv", table6_rows, TABLE6_FIELDS)
    write_markdown(OUT_DIR / "table7_few_shot_vs_traditional.md", table6_rows, TABLE6_FIELDS)
    table_svg(
        OUT_DIR / "table7_few_shot_vs_traditional.svg",
        OUT_DIR / "table7_few_shot_vs_traditional.png",
        table6_rows,
        TABLE6_FIELDS,
        "Table 7. Few-shot adaptation and traditional baseline comparison",
        [80, 128, 170, 116, 80, 108, 72, 82, 82, 112, 74],
    )

    table7_rows = build_table7_rows()
    write_csv(OUT_DIR / "table8_pareto_quality_metrics.csv", table7_rows, TABLE7_FIELDS)
    write_markdown(OUT_DIR / "table8_pareto_quality_metrics.md", table7_rows, TABLE7_FIELDS)
    table_svg(
        OUT_DIR / "table8_pareto_quality_metrics.svg",
        OUT_DIR / "table8_pareto_quality_metrics.png",
        table7_rows,
        TABLE7_FIELDS,
        "Table 8. Pareto quality metrics",
        [185, 95, 95, 105, 92, 105, 125, 100, 105, 215],
    )

    fig11_rows = fig11_records()
    write_fig11_source(OUT_DIR / "fig12_pareto_front_comparison_source.csv", fig11_rows)
    write_fig11(
        OUT_DIR / "fig12_pareto_front_comparison.svg",
        OUT_DIR / "fig12_pareto_front_comparison.png",
        fig11_rows,
    )
    fig11_casewise_rows = fig11_casewise_records(table6_rows)
    write_fig11_source(OUT_DIR / "fig12_casewise_fewshot_vs_nsga2_source.csv", fig11_casewise_rows)
    write_fig11(
        OUT_DIR / "fig12_casewise_fewshot_vs_nsga2.svg",
        OUT_DIR / "fig12_casewise_fewshot_vs_nsga2.png",
        fig11_casewise_rows,
        "Case-wise Few-shot adaptation versus NSGA-II",
    )
    fig11_index_rows = fig11_index_records(fig11_rows)
    write_fig11_index_source(OUT_DIR / "fig12_pareto_front_saturation_index_source.csv", fig11_index_rows)
    write_fig11_index(
        OUT_DIR / "fig12_pareto_front_saturation_index.svg",
        OUT_DIR / "fig12_pareto_front_saturation_index.png",
        fig11_index_rows,
    )

    for name in [
        "table7_few_shot_vs_traditional.csv",
        "table7_few_shot_vs_traditional.md",
        "table7_few_shot_vs_traditional.svg",
        "table7_few_shot_vs_traditional.png",
        "table8_pareto_quality_metrics.csv",
        "table8_pareto_quality_metrics.md",
        "table8_pareto_quality_metrics.svg",
        "table8_pareto_quality_metrics.png",
        "fig12_pareto_front_comparison_source.csv",
        "fig12_pareto_front_comparison.svg",
        "fig12_pareto_front_comparison.png",
        "fig12_casewise_fewshot_vs_nsga2_source.csv",
        "fig12_casewise_fewshot_vs_nsga2.svg",
        "fig12_casewise_fewshot_vs_nsga2.png",
        "fig12_pareto_front_saturation_index_source.csv",
        "fig12_pareto_front_saturation_index.svg",
        "fig12_pareto_front_saturation_index.png",
    ]:
        print(f"Saved: {OUT_DIR / name}")


if __name__ == "__main__":
    main()
