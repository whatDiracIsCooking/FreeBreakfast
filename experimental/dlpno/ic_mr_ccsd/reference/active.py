#!/usr/bin/env python3
"""The active-space goldens: `tests/active.rs`' arrays (#6315) and
`tests/basis.rs`' (#6318).

**The density matrices.** For a seeded random singlet of each of CAS(2,2),
(4,4) and (6,4), writes under `data/active/<case>/`, float64, Fortran order:

- `ci`: the vector, (alpha, beta) strings in PySCF's order;
- `gamma1` to `gamma4`: `rdm.py`'s normal-ordered density matrices, axes
  p1, q1, ..., pn, qn;
- `gamma5_x`, for (6,4): Gamma5 is 8 MB there, and zero at the others, so it
  is contracted over its last five axes with `x`, a seeded unit vector of
  those axes, the last axis fastest;
- `w0` to `w4`: seeded random coefficients, `gamma`'s axes, with no symmetry;
- `operator`: `terms/heff.py`'s matrix of them over the determinants, the
  alpha string fastest.

**The metric.** For the same singlets, the CI vectors of `h2o_sym` and
`h2o_str`, and `cas44_weak`, `metric.basis(..., gno=True, scale=2.0)` at
eta = 1e-4, over two core and two virtual orbitals, written under `data/basis/`:

- `<case>_s.npy.gz`: `metric.raw_metric`, its blocks in the order of
  `metric.PAIRS` one after another, each column-major over the bra's axes and
  then the ket's;
- `<case>_xx.npy.gz`: X X^T, the same blocks of it;
- `<case>_xdx.npy.gz`: X d X^T, d `solve.denominators` over a seeded random F;
- `cas44_weak_ci.npy`: `cas44`'s vector with one orbital made nearly full and
  one nearly empty, so that singles are cut. Where every single is kept the
  doubles' normal order changes nothing;
- `basis.json`: F, d's sum over each class; the least relative gap between two
  kept eigenvalues of one block, by class; and at (3, active, 5) orbitals the
  kept counts and the eigenvalues on either side of the cut.

Everything is `experimental/ic_mr_ccsd`'s; nothing is copied out of it. From
the worktree root:

    uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/active.py [--check]

`--check` writes nothing and compares with what is committed.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "active"
BASIS = HERE / "data" / "basis"
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))
sys.path.insert(0, str(HERE.parents[2] / "ic_mr_ccsd"))

import common  # noqa: E402  (mp2's, which sets the thread counts first)
import metric  # noqa: E402
import numpy as np  # noqa: E402
import operators  # noqa: E402
import rdm  # noqa: E402
import solve  # noqa: E402
import space  # noqa: E402
from pyscf.fci import cistring  # noqa: E402
from terms import heff  # noqa: E402

SEED = 6315
CHECK_TOL = 1e-12
# name: (active orbitals, electrons by spin).
CASES = {"cas22": (2, (1, 1)), "cas44": (4, (2, 2)), "cas64": (4, (3, 3))}
WATER = ("h2o_sym", "h2o_str")
WEAK = "cas44_weak"
ETA = 1e-4
# What the kept counts are counted over: core and virtual orbitals.
COUNTED = (3, 5)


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


def weak() -> np.ndarray:
    """`cas44`'s vector, each hole in the first orbital and each electron in
    the last times 0.08: a function of the occupations, so still a singlet."""
    ci = singlet("cas44")
    n = CASES["cas44"][0]
    strings = np.array(cistring.make_strings(range(n), CASES["cas44"][1][0]))
    away = (1 - (strings & 1)) + (strings >> (n - 1) & 1)
    ci = ci * 0.08 ** (away[:, None] + away[None, :])
    return ci / np.linalg.norm(ci)


def blocks(matrix, sp) -> np.ndarray:
    """The blocks `metric.PAIRS` of a function of (bra, ket), row-major label
    by row-major label, one after another and column-major."""
    out = []
    for bra, ket in metric.PAIRS:
        shape = (*operators.shape(sp, bra), *operators.shape(sp, ket))
        out.append(np.asarray(matrix(bra, ket)).reshape(shape).ravel(order="F"))
    return np.concatenate(out)


def edges(spectrum: np.ndarray) -> list:
    """The largest eigenvalue not kept and the least kept, None for none."""
    low, high = (spectrum[x] for x in (spectrum <= 2 * ETA, spectrum > 2 * ETA))
    return [
        float(low.max()) if low.size else None,
        float(high.min()) if high.size else None,
    ]


def metric_arrays(name: str) -> tuple[dict, dict]:
    """The case's arrays by file name, and its part of `basis.json`."""
    if name in WATER:
        ci, nelec, na = np.load(HERE / "data" / name / "ci.npy"), (2, 2), 4
    elif name == WEAK:
        ci, (na, nelec) = weak(), CASES["cas44"]
    else:
        (na, nelec), ci = CASES[name], singlet(name)
    nc, nv = 2, 2
    m = nc + na + nv
    h, g = space.random_integrals(m, np.random.default_rng(SEED + 2))
    state = {"nc": nc, "na": na, "nv": nv, "nelec": nelec, "h": h, "g": g}
    equations = solve.Determinants(state, gno=True, scale=2.0)
    basis = equations.basis(ci, ETA)
    d = solve.denominators(state, equations, ci, basis)
    raw = metric.raw_metric(basis.space, basis.space.embed(ci))
    x = basis.matrix().toarray()
    sizes = metric.sizes(basis.space)
    start = dict(zip(sizes, np.cumsum([0, *sizes.values()]), strict=False))

    def part(matrix):
        rows = {cls: slice(start[cls], start[cls] + sizes[cls]) for cls in sizes}
        return blocks(lambda bra, ket: matrix[rows[bra], rows[ket]], basis.space)

    out = {
        f"{name}_s": blocks(lambda bra, ket: raw[bra, ket], basis.space),
        f"{name}_xx": part(x @ x.T),
        f"{name}_xdx": part((x * d) @ x.T),
    }
    gaps = dict.fromkeys(sizes, 1.0)
    for block in basis.blocks:
        for cls, values in block.spectra.items():
            kept = values[values > 2 * ETA]
            gap = np.diff(kept) / kept[1:]
            gaps[cls] = float(min(gaps[cls], *gap)) if gap.size else gaps[cls]
    whole = metric.orthogonalise(
        types.SimpleNamespace(nc=COUNTED[0], na=na, nv=COUNTED[1]),
        raw,
        ETA,
        rdm.rdm(ci, nelec, 1, ordered=False),
        2.0,
    )
    return out, {
        "fock": solve.fock(state, ci).tolist(),
        "sums": {cls: float(d[at].sum()) for cls, at in basis.slices.items()},
        "gaps": gaps,
        "kept": whole.kept,
        "edges": {cls: edges(values) for cls, values in whole.spectra.items()},
    }


def pack(array: np.ndarray) -> bytes:
    """`array` as a gzipped .npy, the same bytes at every run."""
    file = io.BytesIO()
    np.save(file, array)
    return gzip.compress(file.getvalue(), mtime=0)


def basis_goldens(check: bool) -> None:
    """Writes `data/basis/`, or compares it with what is made."""
    BASIS.mkdir(parents=True, exist_ok=True)
    made = {name: metric_arrays(name) for name in (*CASES, WEAK, *WATER)}
    header = {name: x[1] for name, x in made.items()}
    path = BASIS / "basis.json"
    if not check:
        path.write_text(json.dumps(header, indent=1) + "\n")
        common.save(f"{WEAK}_ci", weak(), BASIS)
    committed = json.loads(path.read_text())
    for name, (arrays, new) in made.items():
        old, worst = committed[name], 0.0
        if new["kept"] != old["kept"]:
            sys.exit(f"{name}: the kept counts are not the committed ones")
        for key, array in arrays.items():
            file = BASIS / f"{key}.npy.gz"
            if not check:
                file.write_bytes(pack(array))
            was = np.load(io.BytesIO(gzip.decompress(file.read_bytes())))
            worst = max(worst, abs(was - array).max() / max(1.0, abs(array).max()))
        print(f"{name}: the metric, {worst:.1e} from the committed")
        if worst > 1e-9:
            sys.exit(f"{name}: over 1e-9")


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
    basis_goldens(check)


if __name__ == "__main__":
    main()
