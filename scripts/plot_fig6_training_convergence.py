"""Plot Fig. 6: training convergence of the conditional PPO-FiLM optimizer.

Input:
    results/training_history.json

Outputs:
    results/paper_figures/fig6_training_convergence.svg
    results/paper_figures/fig6_training_convergence.png
    results/paper_figures/fig6_training_convergence_source.csv

The figure shows the raw episode-return range and a 500-episode rolling mean.
Mean-value annotations are text only; no horizontal helper lines are drawn.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "paper_figures"

RAW_LINE = "#A7B3FF"
RAW_FILL = "#DCE3FF"
TREND_LINE = "#0B57E3"
TEXT = "#222222"
GRID = "#D9D9D9"


def mean(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float("nan")
    return sum(finite) / len(finite)


def moving_average(values: Sequence[float], window: int) -> list[float]:
    if window <= 1:
        return [float(value) for value in values]

    out: list[float] = []
    running = 0.0
    queue: list[float] = []
    for value in values:
        value = float(value)
        queue.append(value)
        running += value
        if len(queue) > window:
            running -= queue.pop(0)
        out.append(running / len(queue))
    return out


def minmax_bins(values: Sequence[float], n_bins: int) -> list[tuple[int, int, float, float]]:
    """Return episode-index bins as start, end, min, max."""
    if not values:
        return []
    n = len(values)
    n_bins = min(n_bins, n)
    bins: list[tuple[int, int, float, float]] = []
    for b in range(n_bins):
        start = int(round(b * n / n_bins))
        end = int(round((b + 1) * n / n_bins))
        end = max(end, start + 1)
        segment = values[start:end]
        bins.append((start + 1, end, min(segment), max(segment)))
    return bins


def finite_range(values: Iterable[float]) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0.0, 1.0
    lo, hi = min(finite), max(finite)
    pad = 0.08 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return lo - pad, hi + pad


def polyline(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def save_source_csv(
    path: Path,
    raw_returns: Sequence[float],
    trend: Sequence[float],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "episode_training_return", "rolling_mean_500"])
        for i, episode_return in enumerate(raw_returns, start=1):
            writer.writerow([i, f"{episode_return:.8g}", f"{trend[i - 1]:.8g}"])


def write_svg(
    path: Path,
    rewards: Sequence[float],
    trend: Sequence[float],
    reward_bins: Sequence[tuple[int, int, float, float]],
    first100: float,
    last100: float,
) -> None:
    width, height = 1400, 720
    left, right, top, bottom = 125, 60, 35, 105
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = 1, len(rewards)
    y_min, y_max = finite_range([*rewards, *trend])
    y_min = min(25.0, y_min)
    y_max = max(75.0, y_max)

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    x_ticks = [1, 5000, 10000, 15000, 20000, 25000, 30000]
    y_ticks = [30, 40, 50, 60, 70]

    grid = []
    for x in x_ticks:
        if x > len(rewards):
            continue
        grid.append(f'<line x1="{sx(x):.2f}" y1="{sy(y_min):.2f}" x2="{sx(x):.2f}" y2="{sy(y_max):.2f}" class="grid"/>')
        label = "1" if x == 1 else f"{x:,}"
        grid.append(f'<text x="{sx(x):.2f}" y="{height - 62}" text-anchor="middle" class="tick">{label}</text>')
    for y in y_ticks:
        grid.append(f'<line x1="{sx(x_min):.2f}" y1="{sy(y):.2f}" x2="{sx(x_max):.2f}" y2="{sy(y):.2f}" class="grid"/>')
        grid.append(f'<text x="{left - 20}" y="{sy(y) + 5:.2f}" text-anchor="end" class="tick">{y}</text>')

    band_path = []
    for start, end, _lo, hi in reward_bins:
        x = 0.5 * (start + end)
        band_path.append((sx(x), sy(hi)))
    for start, end, lo, _hi in reversed(reward_bins):
        x = 0.5 * (start + end)
        band_path.append((sx(x), sy(lo)))
    band_svg = (
        f'<polygon points="{polyline(band_path)}" fill="{RAW_FILL}" stroke="{RAW_LINE}" '
        'stroke-width="1.2" opacity="0.78"/>'
        if band_path
        else ""
    )

    trend_points = [(sx(i), sy(value)) for i, value in enumerate(trend, start=1)]
    delta_pct = (last100 - first100) / abs(first100) * 100.0 if first100 else 0.0

    legend_x, legend_y, legend_w, legend_h = left + 30, top + 26, 340, 96
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    text {{ font-family: Arial, Helvetica, sans-serif; fill: {TEXT}; }}
    .label {{ font-size: 28px; }}
    .tick {{ font-size: 23px; }}
    .note {{ font-size: 24px; }}
    .legend {{ font-size: 23px; }}
    .grid {{ stroke: {GRID}; stroke-width: 1.4; }}
    .axis {{ stroke: #222; stroke-width: 2.2; fill: none; }}
  </style>
  <rect width="100%" height="100%" fill="white"/>
  {''.join(grid)}
  <rect x="{sx(x_min):.2f}" y="{sy(y_max):.2f}" width="{plot_w:.2f}" height="{plot_h:.2f}" class="axis"/>
  {band_svg}
  <polyline points="{polyline(trend_points)}" fill="none" stroke="{TREND_LINE}" stroke-width="5.0" stroke-linejoin="round" stroke-linecap="round"/>
  <rect x="{legend_x}" y="{legend_y}" width="{legend_w}" height="{legend_h}" fill="white" stroke="#222" stroke-width="1.8"/>
  <rect x="{legend_x + 30}" y="{legend_y + 25}" width="70" height="20" fill="{RAW_FILL}" stroke="{RAW_LINE}" stroke-width="1.5" opacity="0.78"/>
  <text x="{legend_x + 120}" y="{legend_y + 42}" class="legend">Raw reward range</text>
  <line x1="{legend_x + 30}" y1="{legend_y + 72}" x2="{legend_x + 100}" y2="{legend_y + 72}" stroke="{TREND_LINE}" stroke-width="5"/>
  <text x="{legend_x + 120}" y="{legend_y + 80}" class="legend">Rolling mean (500)</text>
  <text x="{sx(1850):.2f}" y="{sy(first100) - 8:.2f}" class="note">First 100 mean: {first100:.2f}</text>
  <text x="{sx(len(rewards) - 8900):.2f}" y="{sy(last100) - 14:.2f}" class="note">Last 100 mean: {last100:.2f} (+{delta_pct:.1f}%)</text>
  <text x="{left + plot_w / 2:.2f}" y="{height - 18}" text-anchor="middle" class="label">Episode</text>
  <text x="38" y="{top + plot_h / 2:.2f}" transform="rotate(-90 38 {top + plot_h / 2:.2f})" text-anchor="middle" class="label">Episode reward</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def draw_png_with_pillow(
    path: Path,
    rewards: Sequence[float],
    trend: Sequence[float],
    reward_bins: Sequence[tuple[int, int, float, float]],
    first100: float,
    last100: float,
) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        print(f"Pillow unavailable; PNG preview skipped ({exc})")
        return False

    width, height = 1400, 720
    left, right, top, bottom = 125, 60, 35, 105
    plot_w, plot_h = width - left - right, height - top - bottom
    x_min, x_max = 1, len(rewards)
    y_min, y_max = finite_range([*rewards, *trend])
    y_min = min(25.0, y_min)
    y_max = max(75.0, y_max)

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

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

    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    label_font = font(28)
    tick_font = font(23)
    note_font = font(24)
    legend_font = font(23)

    for x in [1, 5000, 10000, 15000, 20000, 25000, 30000]:
        if x > len(rewards):
            continue
        px = sx(x)
        draw.line((px, sy(y_min), px, sy(y_max)), fill=GRID, width=1)
        label = "1" if x == 1 else f"{x:,}"
        draw.text((px, height - 62), label, fill=TEXT, font=tick_font, anchor="ma")
    for y in [30, 40, 50, 60, 70]:
        py = sy(y)
        draw.line((sx(x_min), py, sx(x_max), py), fill=GRID, width=1)
        draw.text((left - 20, py), str(y), fill=TEXT, font=tick_font, anchor="rm")
    draw.rectangle((sx(x_min), sy(y_max), sx(x_max), sy(y_min)), outline=TEXT, width=2)

    band_points = []
    for start, end, _lo, hi in reward_bins:
        band_points.append((sx(0.5 * (start + end)), sy(hi)))
    for start, end, lo, _hi in reversed(reward_bins):
        band_points.append((sx(0.5 * (start + end)), sy(lo)))
    if band_points:
        draw.polygon(band_points, fill=(220, 227, 255, 190), outline=(167, 179, 255, 210))

    trend_points = [(sx(i), sy(value)) for i, value in enumerate(trend, start=1)]
    if len(trend_points) > 1:
        draw.line(trend_points, fill=TREND_LINE, width=5, joint="curve")

    legend_x, legend_y, legend_w, legend_h = left + 30, top + 26, 340, 96
    draw.rectangle((legend_x, legend_y, legend_x + legend_w, legend_y + legend_h), fill="white", outline=TEXT, width=2)
    draw.rectangle((legend_x + 30, legend_y + 25, legend_x + 100, legend_y + 45), fill=(220, 227, 255, 190), outline=RAW_LINE, width=1)
    draw.text((legend_x + 120, legend_y + 19), "Raw reward range", fill=TEXT, font=legend_font)
    draw.line((legend_x + 30, legend_y + 72, legend_x + 100, legend_y + 72), fill=TREND_LINE, width=5)
    draw.text((legend_x + 120, legend_y + 58), "Rolling mean (500)", fill=TEXT, font=legend_font)

    delta_pct = (last100 - first100) / abs(first100) * 100.0 if first100 else 0.0
    draw.text((sx(1850), sy(first100) - 30), f"First 100 mean: {first100:.2f}", fill=TEXT, font=note_font)
    draw.text((sx(len(rewards) - 8900), sy(last100) - 36), f"Last 100 mean: {last100:.2f} (+{delta_pct:.1f}%)", fill=TEXT, font=note_font)

    draw.text((left + plot_w / 2, height - 20), "Episode", fill=TEXT, font=label_font, anchor="mm")
    y_label = Image.new("RGBA", (300, 48), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_label)
    y_draw.text((150, 24), "Episode reward", fill=TEXT, font=label_font, anchor="mm")
    image.alpha_composite(y_label.rotate(90, expand=True), (14, int(top + plot_h / 2 - 150)))

    image.convert("RGB").save(path)
    return True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / "training_history.json"
    with history_path.open("r", encoding="utf-8") as handle:
        history = json.load(handle)

    rewards = [float(value) for value in history.get("episode_rewards", []) if math.isfinite(float(value))]
    if not rewards:
        raise ValueError(f"No finite episode_rewards found in {history_path}")

    window = 500
    trend = moving_average(rewards, window)
    reward_bins = minmax_bins(rewards, n_bins=1100)
    first100 = mean(rewards[: min(100, len(rewards))])
    last100 = mean(rewards[-min(100, len(rewards)) :])

    svg_path = OUT_DIR / "fig6_training_convergence.svg"
    png_path = OUT_DIR / "fig6_training_convergence.png"
    source_path = OUT_DIR / "fig6_training_convergence_source.csv"
    write_svg(svg_path, rewards, trend, reward_bins, first100, last100)
    png_saved = draw_png_with_pillow(png_path, rewards, trend, reward_bins, first100, last100)
    save_source_csv(source_path, rewards, trend)

    print(f"Saved: {svg_path}")
    if png_saved:
        print(f"Saved: {png_path}")
    print(f"Saved: {source_path}")
    print(f"Episodes: {len(rewards)}")
    print(f"First 100 mean: {first100:.4f}")
    print(f"Last 100 mean: {last100:.4f}")


if __name__ == "__main__":
    main()
