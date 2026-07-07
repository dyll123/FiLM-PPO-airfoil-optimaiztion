"""Plot Fig. 2: baseline NACA 2412 airfoil and its CST-fitted geometry.

The manuscript describes Fig. 2 as a comparison between the baseline NACA 2412
airfoil and the geometry obtained after mapping it into the 14-variable CST
space. This script follows the same setup used by the optimization environment:
6th-order CST, with seven weights for the upper surface and seven for the lower
surface.

The script has no required third-party dependencies. If matplotlib is available,
it saves PNG/PDF/SVG. Otherwise it still saves a publication-scaled SVG.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "paper_figures"
BASELINE_LINE = "#5E6AD2"
BASELINE_FILL = "#A7B3FF"
CST_LINE = "#138A36"
CST_FILL = "#7BC67B"


def naca2412_surfaces(n_points: int = 241) -> tuple[list[float], list[float], list[float]]:
    """Return x, upper y, and lower y for the NACA 2412 baseline airfoil.

    The y-coordinate formulation matches the CST fitting routine in
    src/optimization/multi_objective_env.py.
    """
    m, p, t = 0.02, 0.4, 0.12
    x_values: list[float] = []
    upper: list[float] = []
    lower: list[float] = []

    for i in range(n_points):
        beta = math.pi * i / (n_points - 1)
        x = 0.5 * (1.0 - math.cos(beta))
        yt = 5.0 * t * (
            0.2969 * math.sqrt(max(x, 1e-8))
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
        if x < p:
            yc = m / p**2 * (2.0 * p * x - x**2)
            dyc_dx = 2.0 * m / p**2 * (p - x)
        else:
            yc = m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2)
            dyc_dx = 2.0 * m / (1.0 - p) ** 2 * (p - x)

        theta = math.atan(dyc_dx)
        x_values.append(x)
        upper.append(yc + yt * math.cos(theta))
        lower.append(yc - yt * math.cos(theta))

    return x_values, upper, lower


def class_function(x: float) -> float:
    x_clipped = min(max(x, 0.0), 1.0)
    return math.sqrt(x_clipped) * (1.0 - x_clipped)


def bernstein_row(x: float, order: int) -> list[float]:
    return [math.comb(order, i) * x**i * (1.0 - x) ** (order - i) for i in range(order + 1)]


def cst_row(x: float, order: int) -> list[float]:
    c = class_function(x)
    return [c * value for value in bernstein_row(x, order)]


def solve_linear_system(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve a small dense system with Gaussian elimination and pivoting."""
    n = len(rhs)
    a = [list(row) + [float(rhs[i])] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("singular least-squares normal matrix")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]

        pivot_value = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= pivot_value

        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                a[row][j] -= factor * a[col][j]

    return [a[i][n] for i in range(n)]


def fit_surface_cst(x_values: Sequence[float], y_values: Sequence[float], order: int = 6) -> list[float]:
    """Fit CST weights with least squares using the normal equations."""
    size = order + 1
    normal = [[0.0 for _ in range(size)] for _ in range(size)]
    rhs = [0.0 for _ in range(size)]

    for x, y in zip(x_values, y_values):
        row = cst_row(x, order)
        for i in range(size):
            rhs[i] += row[i] * y
            for j in range(size):
                normal[i][j] += row[i] * row[j]

    return solve_linear_system(normal, rhs)


def cst_surface(x_values: Sequence[float], weights: Sequence[float]) -> list[float]:
    order = len(weights) - 1
    fitted: list[float] = []
    for x in x_values:
        row = cst_row(x, order)
        fitted.append(sum(weight * value for weight, value in zip(weights, row)))
    return fitted


def closed_coords(x_values: Sequence[float], upper: Sequence[float], lower: Sequence[float]) -> list[tuple[float, float]]:
    upper_coords = list(zip(reversed(x_values), reversed(upper)))
    lower_coords = list(zip(x_values[1:], lower[1:]))
    return upper_coords + lower_coords


def rmse(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)) / len(a))


def save_weights_csv(path: Path, upper_weights: Sequence[float], lower_weights: Sequence[float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["surface", "index", "weight"])
        for i, weight in enumerate(upper_weights):
            writer.writerow(["upper", i, f"{weight:.12g}"])
        for i, weight in enumerate(lower_weights):
            writer.writerow(["lower", i, f"{weight:.12g}"])


def write_svg(
    path: Path,
    x_values: Sequence[float],
    naca_coords: Sequence[tuple[float, float]],
    cst_coords: Sequence[tuple[float, float]],
    upper_residual: Sequence[float],
    lower_residual: Sequence[float],
    rmse_upper: float,
    rmse_lower: float,
) -> None:
    width, height = 1500, 700
    left, top = 110, 45
    plot_w, plot_h = 930, 340
    side_panel_x, side_panel_y = 1085, 50
    side_panel_w, side_panel_h = 380, 330
    side_x = side_panel_x + 30
    side_y = side_panel_y + 42
    residual_top = 505
    residual_h = 105
    x_min, x_max = -0.02, 1.02
    y_min, y_max = -0.09, 0.09
    residual_limit = max(0.5, 1.12 * max(abs(value * 1000.0) for value in [*upper_residual, *lower_residual]))
    residual_min, residual_max = -residual_limit, residual_limit

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    def sry(y: float) -> float:
        return residual_top + (residual_max - y) / (residual_max - residual_min) * residual_h

    def polyline(points: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)

    def polygon(points: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)

    def residual_line(values: Sequence[float]) -> str:
        return " ".join(f"{sx(x):.2f},{sry(value * 1000.0):.2f}" for x, value in zip(x_values, values))

    def sci(value: float) -> str:
        return f"{value:.2e}"

    grid = []
    for i in range(6):
        x = i / 5
        grid.append(f'<line x1="{sx(x):.2f}" y1="{sy(y_min):.2f}" x2="{sx(x):.2f}" y2="{sy(y_max):.2f}" class="grid"/>')
        grid.append(f'<text x="{sx(x):.2f}" y="{top + plot_h + 36}" text-anchor="middle" class="tick">{x:.1f}</text>')
    for y in [-0.08, -0.04, 0.0, 0.04, 0.08]:
        grid.append(f'<line x1="{sx(x_min):.2f}" y1="{sy(y):.2f}" x2="{sx(x_max):.2f}" y2="{sy(y):.2f}" class="grid"/>')
        grid.append(f'<text x="{left - 18}" y="{sy(y) + 5:.2f}" text-anchor="end" class="tick">{y:.2f}</text>')

    residual_grid = []
    for i in range(6):
        x = i / 5
        residual_grid.append(
            f'<line x1="{sx(x):.2f}" y1="{sry(residual_min):.2f}" x2="{sx(x):.2f}" y2="{sry(residual_max):.2f}" class="grid"/>'
        )
        residual_grid.append(f'<text x="{sx(x):.2f}" y="{residual_top + residual_h + 35}" text-anchor="middle" class="tick">{x:.1f}</text>')
    for y in [-residual_limit, 0.0, residual_limit]:
        residual_grid.append(
            f'<line x1="{sx(x_min):.2f}" y1="{sry(y):.2f}" x2="{sx(x_max):.2f}" y2="{sry(y):.2f}" class="grid"/>'
        )
        residual_grid.append(f'<text x="{left - 18}" y="{sry(y) + 5:.2f}" text-anchor="end" class="tick">{y:.1f}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    text {{ font-family: Times New Roman, Times, serif; fill: #222; }}
    .tick {{ font-size: 23px; }}
    .label {{ font-size: 29px; }}
    .legend {{ font-size: 27px; }}
    .note {{ font-size: 25px; }}
    .note-title {{ font-size: 27px; font-weight: bold; }}
    .grid {{ stroke: #d9d9d9; stroke-width: 1.3; }}
    .axis {{ stroke: #222; stroke-width: 2; }}
  </style>
  <rect width="100%" height="100%" fill="white"/>
  {''.join(grid)}
  <line x1="{sx(x_min):.2f}" y1="{sy(0.0):.2f}" x2="{sx(x_max):.2f}" y2="{sy(0.0):.2f}" class="axis"/>
  <rect x="{sx(x_min):.2f}" y="{sy(y_max):.2f}" width="{plot_w:.2f}" height="{plot_h:.2f}" fill="none" class="axis"/>
  <polygon points="{polygon(naca_coords)}" fill="{BASELINE_FILL}" fill-opacity="0.28"/>
  <polygon points="{polygon(cst_coords)}" fill="{CST_FILL}" fill-opacity="0.18"/>
  <polyline points="{polyline(naca_coords)}" fill="none" stroke="{BASELINE_LINE}" stroke-width="4.2"/>
  <polyline points="{polyline(cst_coords)}" fill="none" stroke="{CST_LINE}" stroke-width="3.8" stroke-dasharray="16 10"/>
  <text x="{left + plot_w / 2:.2f}" y="{top + plot_h + 72}" text-anchor="middle" class="label">x/c</text>
  <text x="34" y="{top + plot_h / 2:.2f}" transform="rotate(-90 34 {top + plot_h / 2:.2f})" text-anchor="middle" class="label">y/c</text>
  <rect x="{side_panel_x}" y="{side_panel_y}" width="{side_panel_w}" height="{side_panel_h}" fill="white" stroke="#222" stroke-width="2.2"/>
  <text x="{side_x}" y="{side_y}" class="note-title">Geometry</text>
  <rect x="{side_x}" y="{side_y + 38}" width="86" height="26" fill="{BASELINE_FILL}" fill-opacity="0.28" stroke="{BASELINE_LINE}" stroke-width="3"/>
  <line x1="{side_x}" y1="{side_y + 51}" x2="{side_x + 86}" y2="{side_y + 51}" stroke="{BASELINE_LINE}" stroke-width="4.2"/>
  <text x="{side_x + 106}" y="{side_y + 60}" class="legend">NACA 2412</text>
  <rect x="{side_x}" y="{side_y + 90}" width="86" height="26" fill="{CST_FILL}" fill-opacity="0.18" stroke="{CST_LINE}" stroke-width="3"/>
  <line x1="{side_x}" y1="{side_y + 103}" x2="{side_x + 86}" y2="{side_y + 103}" stroke="{CST_LINE}" stroke-width="3.8" stroke-dasharray="16 10"/>
  <text x="{side_x + 106}" y="{side_y + 112}" class="legend">CST fit</text>
  <line x1="{side_x}" y1="{side_y + 146}" x2="{side_x + side_panel_w - 65}" y2="{side_y + 146}" stroke="#d6d6d6" stroke-width="1.5"/>
  <text x="{side_x}" y="{side_y + 186}" class="note-title">Interior RMSE</text>
  <text x="{side_x}" y="{side_y + 224}" class="note">Upper: {sci(rmse_upper)}</text>
  <text x="{side_x}" y="{side_y + 260}" class="note">Lower: {sci(rmse_lower)}</text>
  {''.join(residual_grid)}
  <rect x="{sx(x_min):.2f}" y="{sry(residual_max):.2f}" width="{plot_w:.2f}" height="{residual_h:.2f}" fill="none" class="axis"/>
  <polyline points="{residual_line(upper_residual)}" fill="none" stroke="{BASELINE_LINE}" stroke-width="3.0"/>
  <polyline points="{residual_line(lower_residual)}" fill="none" stroke="{CST_LINE}" stroke-width="3.0" stroke-dasharray="12 8"/>
  <text x="{left + plot_w / 2:.2f}" y="{height - 20}" text-anchor="middle" class="label">x/c</text>
  <text x="36" y="{residual_top + residual_h / 2:.2f}" transform="rotate(-90 36 {residual_top + residual_h / 2:.2f})" text-anchor="middle" class="label">Residual x10^3</text>
  <text x="{left}" y="{residual_top - 17}" class="note">CST - NACA fitting residual</text>
  <line x1="{left + 650}" y1="{residual_top - 18}" x2="{left + 725}" y2="{residual_top - 18}" stroke="{BASELINE_LINE}" stroke-width="3.0"/>
  <text x="{left + 742}" y="{residual_top - 10}" class="note">upper</text>
  <line x1="{left + 810}" y1="{residual_top - 18}" x2="{left + 885}" y2="{residual_top - 18}" stroke="{CST_LINE}" stroke-width="3.0" stroke-dasharray="12 8"/>
  <text x="{left + 902}" y="{residual_top - 10}" class="note">lower</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def try_save_matplotlib(
    x_values: Sequence[float],
    naca_coords: Sequence[tuple[float, float]],
    cst_coords: Sequence[tuple[float, float]],
    upper_residual: Sequence[float],
    lower_residual: Sequence[float],
    rmse_upper: float,
    rmse_lower: float,
) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable; SVG fallback was saved only ({exc})")
        return []

    naca_x, naca_y = zip(*naca_coords)
    cst_x, cst_y = zip(*cst_coords)
    upper_residual_scaled = [value * 1000.0 for value in upper_residual]
    lower_residual_scaled = [value * 1000.0 for value in lower_residual]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax, residual_ax) = plt.subplots(
        2,
        1,
        figsize=(7.6, 4.4),
        gridspec_kw={"height_ratios": [3.0, 1.0]},
        constrained_layout=True,
    )
    ax.fill(naca_x, naca_y, color=BASELINE_FILL, alpha=0.28, label="NACA 2412 baseline")
    ax.plot(naca_x, naca_y, color=BASELINE_LINE, linewidth=2.0)
    ax.fill(cst_x, cst_y, color=CST_FILL, alpha=0.18, label="CST-fitted geometry")
    ax.plot(cst_x, cst_y, color=CST_LINE, linewidth=1.8, linestyle="--")
    ax.set_xlabel(r"$x/c$")
    ax.set_ylabel(r"$y/c$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.09, 0.09)
    ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.text(
        1.02,
        0.48,
        f"Interior RMSE\nUpper: {rmse_upper:.2e}\nLower: {rmse_lower:.2e}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
    )

    residual_ax.axhline(0.0, color="#777777", linewidth=0.8)
    residual_ax.plot(x_values, upper_residual_scaled, color=BASELINE_LINE, linewidth=1.2, label="upper")
    residual_ax.plot(
        x_values,
        lower_residual_scaled,
        color=CST_LINE,
        linewidth=1.2,
        linestyle="--",
        label="lower",
    )
    residual_ax.set_xlim(-0.02, 1.02)
    residual_ax.set_xlabel(r"$x/c$")
    residual_ax.set_ylabel(r"Residual $\times 10^3$")
    residual_ax.grid(True, color="#d9d9d9", linewidth=0.5, alpha=0.8)
    residual_ax.legend(loc="upper right", frameon=False, fontsize=8)

    paths = [
        OUT_DIR / "fig2_naca2412_cst_fit.png",
        OUT_DIR / "fig2_naca2412_cst_fit.pdf",
    ]
    fig.savefig(paths[0], dpi=600, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    x, naca_upper, naca_lower = naca2412_surfaces()
    upper_weights = fit_surface_cst(x, naca_upper, order=6)
    lower_weights = fit_surface_cst(x, naca_lower, order=6)
    cst_upper = cst_surface(x, upper_weights)
    cst_lower = cst_surface(x, lower_weights)

    naca_coords = closed_coords(x, naca_upper, naca_lower)
    cst_coords = closed_coords(x, cst_upper, cst_lower)
    upper_residual = [fit - ref for fit, ref in zip(cst_upper, naca_upper)]
    lower_residual = [fit - ref for fit, ref in zip(cst_lower, naca_lower)]
    interior = slice(1, -1)
    rmse_upper = rmse(naca_upper[interior], cst_upper[interior])
    rmse_lower = rmse(naca_lower[interior], cst_lower[interior])

    svg_path = OUT_DIR / "fig2_naca2412_cst_fit.svg"
    weights_path = OUT_DIR / "fig2_naca2412_cst_fit_weights.csv"
    write_svg(svg_path, x, naca_coords, cst_coords, upper_residual, lower_residual, rmse_upper, rmse_lower)
    save_weights_csv(weights_path, upper_weights, lower_weights)
    saved_paths = [svg_path, weights_path] + try_save_matplotlib(
        x,
        naca_coords,
        cst_coords,
        upper_residual,
        lower_residual,
        rmse_upper,
        rmse_lower,
    )

    for path in saved_paths:
        print(f"Saved: {path}")
    print("Upper CST weights:", "[" + ", ".join(f"{w:.8f}" for w in upper_weights) + "]")
    print("Lower CST weights:", "[" + ", ".join(f"{w:.8f}" for w in lower_weights) + "]")
    print(f"Interior RMSE upper/lower: {rmse_upper:.6e}, {rmse_lower:.6e}")


if __name__ == "__main__":
    main()
