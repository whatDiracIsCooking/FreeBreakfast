"""The artifact's measure over a system's loop tables: two joint smooth fits.

Issue #4354. A rotation (type-II) artifact of the conventional QD-NEVPT2 depends
on the reference pair's mixing angle and not on the distance from the point, so
on two loops around a CASSCF intersection it leaves the same residual on both,
which no smooth function of position absorbs. Over every loop of a tables
directory (`driver.py tables`' `loop<r>.csv`), fitted jointly, QD beside CASSCF:

- **the sum**, S0 + S1, a cubic polynomial in the plane's (x, y);
- **the gap**, S1 - S0, a cone with a free apex: sqrt(D^2 + C^2), D and C each
  a quadratic in (x, y) (the diagonal difference and the coupling, up to a
  rotation between them), by nonlinear least squares from a set of starts.

The misfit of a fit on a loop is its largest absolute residual there, Eh. The
artifact's measure is the QD misfit on the smallest loop over the CASSCF's.

    uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/systems/fit.py TABLES_DIR [TABLES_DIR ...]

prints, per directory, each loop's four misfits a fit and the ratios, as JSON.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

SEEDS = 20  # random starts of the cone fit, beside its rotated linear cones
TURNS = 12


def loops(tables):
    """(radius, x, y, columns) of each loop<r>.csv in `tables`, smallest first;
    x and y in Angstrom on the plane."""
    out = []
    for path in sorted(Path(tables).glob("loop*.csv")):
        radius = float(path.stem[len("loop") :])
        rows = list(csv.DictReader(path.open()))
        th = np.radians([float(r["theta_deg"]) for r in rows])
        cols = {
            k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "label"
        }
        out.append((radius, radius * np.cos(th), radius * np.sin(th), cols))
    return sorted(out, key=lambda o: o[0])


def monomials(x, y, degree):
    return np.column_stack(
        [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    )


def sum_fit(x, y, s):
    """Residuals of the cubic least-squares fit of s."""
    a = monomials(x, y, 3)
    c, *_ = np.linalg.lstsq(a, s - s.mean(), rcond=None)
    return s - s.mean() - a @ c


def gap_fit(x, y, gap, big):
    """Residuals of the best cone sqrt(D^2 + C^2), D and C quadratic, over the
    starts: linear cones turned through TURNS angles at `big`'s mean gap, and
    SEEDS random ones."""
    q = monomials(x, y, 2)  # 1, y, y^2, x, xy, x^2

    def f(p):
        return np.sqrt((q @ p[:6]) ** 2 + (q @ p[6:]) ** 2) - gap

    amp = big.mean()
    starts = []
    for ang in np.linspace(0, math.pi, TURNS, endpoint=False):
        p0 = np.zeros(12)
        p0[3], p0[1] = amp * math.cos(ang), amp * math.sin(ang)
        p0[9], p0[7] = -amp * math.sin(ang), amp * math.cos(ang)
        starts.append(p0)
    rng = np.random.default_rng(4354)
    starts += [rng.standard_normal(12) * gap.max() for _ in range(SEEDS)]
    best = None
    for p0 in starts:
        r = least_squares(f, p0, xtol=1e-15, ftol=1e-15, gtol=1e-15, x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    return best.fun


def measure(tables):
    ls = loops(tables)
    if len(ls) < 2:
        raise SystemExit(f"{tables}: two loops needed, found {len(ls)}")
    # The plane scaled to the largest radius, for the fits' conditioning.
    scale = ls[-1][0]
    x = np.concatenate([lp[1] for lp in ls]) / scale
    y = np.concatenate([lp[2] for lp in ls]) / scale
    bounds = np.cumsum([0] + [len(lp[1]) for lp in ls])
    out = {"loops": [lp[0] for lp in ls]}
    for kind in ("cas", "qd"):
        col = {k: np.concatenate([lp[3][k] for lp in ls]) for k in ls[0][3]}
        s = col[f"e_{kind}0"] + col[f"e_{kind}1"]
        gap = col[f"gap_{kind}"]
        big = ls[-1][3][f"gap_{kind}"]
        for name, res in (("sum", sum_fit(x, y, s)), ("gap", gap_fit(x, y, gap, big))):
            out[f"{name}_{kind}"] = [
                float(np.abs(res[a:b]).max())
                for a, b in zip(bounds[:-1], bounds[1:], strict=True)
            ]
    for name in ("sum", "gap"):
        out[f"{name}_ratio_small"] = out[f"{name}_qd"][0] / out[f"{name}_cas"][0]
    return out


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(json.dumps({d: measure(d) for d in sys.argv[1:]}, indent=1))


if __name__ == "__main__":
    main()
