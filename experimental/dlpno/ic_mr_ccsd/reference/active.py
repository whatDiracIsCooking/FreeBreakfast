#!/usr/bin/env python3
"""The active-space goldens (#6315): `tests/active.rs`' arrays.

For a seeded random singlet of each of CAS(2,2), (4,4) and (6,4), writes
under `data/active/<case>/`, float64, Fortran order:

- `ci`: the vector, (alpha, beta) strings in PySCF's order;
- `gamma1` to `gamma4`: `rdm.py`'s normal-ordered density matrices, axes
  p1, q1, ..., pn, qn;
- `gamma5_x`, for (6,4): Gamma5 is 8 MB there, and zero at the others, so it
  is contracted over its last five axes with `x`, a seeded unit vector of
  those axes, the last axis fastest;
- `w0` to `w4`: seeded random coefficients, `gamma`'s axes, with no symmetry;
- `operator`: `terms/heff.py`'s matrix of them over the determinants, the
  alpha string fastest.

Everything is `experimental/ic_mr_ccsd`'s; nothing is copied out of it. From
the worktree root:

    uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/active.py [--check]

`--check` writes nothing and compares with what is committed.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "active"
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))
sys.path.insert(0, str(HERE.parents[2] / "ic_mr_ccsd"))

import common  # noqa: E402  (mp2's, which sets the thread counts first)
import numpy as np  # noqa: E402
import rdm  # noqa: E402
import space  # noqa: E402
from terms import heff  # noqa: E402

SEED = 6315
CHECK_TOL = 1e-12
# name: (active orbitals, electrons by spin).
CASES = {"cas22": (2, (1, 1)), "cas44": (4, (2, 2)), "cas64": (4, (3, 3))}


def singlet(name: str) -> np.ndarray:
    """The case's CI vector, (alpha strings, beta strings)."""
    return space.random_singlet(*CASES[name], np.random.default_rng(SEED))


def arrays(name: str) -> dict:
    """The case's arrays by file name."""
    na, nelec = CASES[name]
    rng = np.random.default_rng(SEED + 1)
    ci = singlet(name)
    out = {"ci": ci}
    for n in range(1, 5):
        out[f"gamma{n}"] = rdm.rdm(ci, nelec, n, True)
    if sum(nelec) >= 5:
        x = rng.standard_normal(na**5)
        x /= np.linalg.norm(x)
        out["x"] = x
        out["gamma5_x"] = rdm.rdm(ci, nelec, 5, True).reshape(na**5, na**5) @ x
        out["gamma5_x"] = out["gamma5_x"].reshape((na,) * 5)
    w = {n: rng.standard_normal((na,) * (2 * n)) for n in range(5)}
    out |= {f"w{n}": np.atleast_1d(w[n]) for n in w}
    matrix = heff.ActiveOperator(w, na, nelec).matrix()
    alpha_fastest = np.arange(ci.size).reshape(ci.shape).ravel(order="F")
    out["operator"] = matrix[np.ix_(alpha_fastest, alpha_fastest)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    for name in CASES:
        worst = 0.0
        for key, array in arrays(name).items():
            if check:
                miss = abs(np.load(DATA / name / f"{key}.npy") - array).max()
                worst = max(worst, miss / max(1.0, abs(array).max()))
            else:
                common.save(f"{name}/{key}", array, DATA)
        print(f"{name}: " + (f"{worst:.1e} from the committed" if check else "written"))
        if worst > CHECK_TOL:
            sys.exit(f"{name}: over {CHECK_TOL}")


if __name__ == "__main__":
    main()
