"""
XFOIL Interface - Production Grade (extended with coordinate-based analysis)

This version preserves the original NACA-parameter workflow and adds
`analyze_coords(...)` so arbitrary airfoil coordinates (e.g. CST-generated)
can be evaluated directly with XFOIL.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np


def _ensure_te_to_upper_le_lower(coords: np.ndarray) -> np.ndarray:
    """Return coordinates ordered TE(upper) -> LE -> TE(lower) for XFOIL LOAD."""
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    if len(arr) < 10:
        raise ValueError("coords must contain at least 10 points")

    # If already closed, drop repeated final point for XFOIL friendliness.
    if np.linalg.norm(arr[0] - arr[-1]) < 1e-10:
        arr = arr[:-1]

    # Split by leading-edge index (minimum x).
    le_idx = int(np.argmin(arr[:, 0]))
    upper = arr[: le_idx + 1]
    lower = arr[le_idx:]

    # Heuristic: if first point is not near TE, reorder from an open upper/lower pair.
    if not (upper[0, 0] > 0.8 and lower[-1, 0] > 0.8):
        x = arr[:, 0]
        y = arr[:, 1]
        sort_idx = np.argsort(x)
        xs = x[sort_idx]
        ys = y[sort_idx]
        # Build simple upper/lower split by duplicate x buckets.
        uniq = np.unique(np.round(xs, 8))
        xu, yu, xl, yl = [], [], [], []
        for ux in uniq:
            mask = np.isclose(xs, ux, atol=1e-8)
            yv = ys[mask]
            xu.append(float(ux)); yu.append(float(np.max(yv)))
            xl.append(float(ux)); yl.append(float(np.min(yv)))
        upper = np.column_stack([xu, yu])[::-1]
        lower = np.column_stack([xl, yl])[1:]
        arr = np.vstack([upper, lower])
        return arr

    return arr


def _coords_to_equivalent_mpt(coords: np.ndarray) -> Tuple[float, float, float]:
    """Estimate equivalent NACA-like (m, p, t) from arbitrary airfoil coordinates."""
    arr = _ensure_te_to_upper_le_lower(coords)
    le_idx = int(np.argmin(arr[:, 0]))
    upper = arr[: le_idx + 1][::-1]  # LE->TE in ascending x-ish
    lower = arr[le_idx:]

    # Interpolate upper/lower onto common x grid.
    xg = np.linspace(0.0, 1.0, 301)
    xu, yu = upper[:, 0], upper[:, 1]
    xl, yl = lower[:, 0], lower[:, 1]

    # Guard against slight non-monotonicity.
    u_idx = np.argsort(xu)
    l_idx = np.argsort(xl)
    xu, yu = xu[u_idx], yu[u_idx]
    xl, yl = xl[l_idx], yl[l_idx]

    yu_i = np.interp(xg, xu, yu)
    yl_i = np.interp(xg, xl, yl)
    yc = 0.5 * (yu_i + yl_i)
    thickness = yu_i - yl_i

    t = float(np.max(thickness))
    m = float(np.max(yc))
    p = float(xg[int(np.argmax(yc))]) if m > 1e-10 else 0.4

    t = float(np.clip(t, 0.01, 0.40))
    m = float(np.clip(m, 0.0, 0.20))
    p = float(np.clip(p, 0.05, 0.95))
    return m, p, t


class XFOILAnalyzer:
    """
    XFOIL CFD analyzer for airfoil performance.

    Features:
    - Automatic XFOIL detection
    - Explicit, opt-in surrogate fallback for development only
    - Polar sweep capability
    - Coordinate-based analysis for arbitrary airfoils
    """

    def __init__(self, xfoil_path: str = "xfoil", timeout: int = 30, allow_surrogate: bool = False):
        self.xfoil_path = xfoil_path
        self.timeout = timeout
        self.allow_surrogate = bool(allow_surrogate)
        self.available = self._check_available()

    def _check_available(self) -> bool:
        try:
            subprocess.run([self.xfoil_path], input=b"QUIT\n", capture_output=True, timeout=5)
            return True
        except Exception:
            return False

    def analyze(
        self,
        m: float,
        p: float,
        t: float,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
    ) -> Dict:
        """Analyze a NACA airfoil parameterized by (m, p, t)."""
        if self.available:
            return self._run_xfoil_naca(m, p, t, alpha, reynolds, mach)
        if self.allow_surrogate:
            return self._surrogate(m, p, t, alpha, reynolds)
        raise RuntimeError("XFOIL is unavailable and surrogate fallback is disabled")

    def analyze_coords(
        self,
        coords: np.ndarray,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
    ) -> Dict:
        """Analyze arbitrary airfoil coordinates with XFOIL LOAD or surrogate fallback."""
        coords = _ensure_te_to_upper_le_lower(coords)
        if self.available:
            return self._run_xfoil_coords(coords, alpha, reynolds, mach)
        if self.allow_surrogate:
            m, p, t = _coords_to_equivalent_mpt(coords)
            result = self._surrogate(m, p, t, alpha, reynolds)
            result["source"] = "surrogate(coords)"
            return result
        raise RuntimeError("XFOIL is unavailable and surrogate fallback is disabled")

    def _run_xfoil_naca(self, m, p, t, alpha, reynolds, mach) -> Dict:
        m_int = int(round(m * 100))
        p_int = int(round(p * 10))
        t_int = int(round(t * 100))
        naca = f"{m_int}{p_int}{t_int:02d}"

        with tempfile.TemporaryDirectory() as tmpdir:
            polar_file = os.path.join(tmpdir, "polar.txt")
            commands = f"""
NACA {naca}
PANE
OPER
VISC {reynolds:.0f}
MACH {mach}
ITER
150
PACC
{polar_file}

ALFA {alpha}

QUIT
"""
            try:
                subprocess.run(
                    [self.xfoil_path],
                    input=commands.encode(),
                    capture_output=True,
                    timeout=self.timeout,
                )
                return self._parse_polar(polar_file, alpha)
            except Exception:
                if self.allow_surrogate:
                    return self._surrogate(m, p, t, alpha, reynolds)
                raise

    def _run_xfoil_coords(self, coords: np.ndarray, alpha: float, reynolds: float, mach: float) -> Dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            coord_file = os.path.join(tmpdir, "airfoil.dat")
            polar_file = os.path.join(tmpdir, "polar.txt")

            with open(coord_file, "w", encoding="utf-8") as f:
                f.write("CST_AIRFOIL\n")
                for x, y in coords:
                    f.write(f"{x:.10f} {y:.10f}\n")

            commands = f"""
LOAD {coord_file}
CST_AIRFOIL
PANE
OPER
VISC {reynolds:.0f}
MACH {mach}
ITER
150
PACC
{polar_file}

ALFA {alpha}

QUIT
"""
            try:
                subprocess.run(
                    [self.xfoil_path],
                    input=commands.encode(),
                    capture_output=True,
                    timeout=self.timeout,
                )
                result = self._parse_polar(polar_file, alpha)
                result["source"] = "XFOIL(coords)"
                return result
            except Exception:
                if self.allow_surrogate:
                    m, p, t = _coords_to_equivalent_mpt(coords)
                    result = self._surrogate(m, p, t, alpha, reynolds)
                    result["source"] = "surrogate(coords)"
                    return result
                raise

    def _parse_polar(self, filename: str, alpha: float) -> Dict:
        try:
            if not os.path.exists(filename):
                raise FileNotFoundError
            with open(filename, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        a = float(parts[0])
                        if abs(a - alpha) < 0.15:
                            cl = float(parts[1])
                            cd = float(parts[2])
                            cm = float(parts[4]) if len(parts) > 4 else 0.0
                            return {
                                "Cl": cl,
                                "Cd": cd,
                                "Cm": cm,
                                "L/D": cl / (cd + 1e-8),
                                "source": "XFOIL",
                                "converged": True,
                            }
                    except ValueError:
                        continue
            raise ValueError("No valid data found")
        except Exception:
            if self.allow_surrogate:
                return self._surrogate(0.02, 0.4, 0.12, alpha, 1e6)
            raise

    def _surrogate(self, m: float, p: float, t: float, alpha: float, reynolds: float) -> Dict:
        cl_alpha = 2 * np.pi * (1 + 0.77 * t)
        alpha_zl = -1.15 * m * 100
        cl = cl_alpha * np.radians(alpha - alpha_zl)
        if alpha > 10 + 4 * t / max(0.12, 1e-8):
            cl *= np.exp(-0.15 * (alpha - 10 - 4 * t / max(0.12, 1e-8)))
        cl = np.clip(cl, -0.5, 1.8)

        cf = 0.074 / (reynolds ** 0.2)
        cd = 2 * cf * (1 + 2 * t + 60 * t**4)
        cd += cl**2 / (np.pi * 6 * 0.95)
        cd += 0.001 * (m / 0.01) ** 2
        cd = max(cd, 0.005)
        cm = -0.025 - 0.1 * m
        return {
            "Cl": float(cl),
            "Cd": float(cd),
            "Cm": float(cm),
            "L/D": float(cl / cd),
            "source": "surrogate",
            "converged": True,
        }

    def polar_sweep(self, m: float, p: float, t: float, alphas: Optional[List[float]] = None, reynolds: float = 1e6) -> Dict[str, List]:
        if alphas is None:
            alphas = list(np.arange(-4, 16, 1))
        results = {"alpha": [], "Cl": [], "Cd": [], "L/D": [], "source": []}
        for alpha in alphas:
            data = self.analyze(m, p, t, alpha, reynolds)
            results["alpha"].append(alpha)
            results["Cl"].append(data["Cl"])
            results["Cd"].append(data["Cd"])
            results["L/D"].append(data["L/D"])
            results["source"].append(data["source"])
        return results


_analyzer: Optional[XFOILAnalyzer] = None


def get_analyzer() -> XFOILAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = XFOILAnalyzer()
    return _analyzer


def quick_analysis(m, p, t, alpha=4.0, re=1e6):
    analyzer = get_analyzer()
    result = analyzer.analyze(m, p, t, alpha, re)
    return result["Cl"], result["Cd"], result["L/D"]


if __name__ == "__main__":
    analyzer = XFOILAnalyzer()
    print(f"XFOIL available: {analyzer.available}")
    result = analyzer.analyze(0.02, 0.4, 0.12, alpha=4.0)
    print(result)
