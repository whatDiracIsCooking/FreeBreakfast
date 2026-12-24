#!/usr/bin/env python3
"""The canonical Hessian and frequencies of a larger molecule, by hand once
(#6600): `hessian.py`'s difference with every column the geometry gives for
nothing left out. For butane, which `dlpno_ccsd_hessian_study` is read
against. **Not a gate**: no test reads what this writes, and `hessian.py
--check` does not regenerate it.

`hessian.py` differences each of the 3N coordinates at four points. Here

- a translation's column is zero, and a rotation's is the gradient turned;
- every operation of the geometry's point group, found among the eight sign
  changes of the axes, carries a displaced gradient to the image's;
- so a coordinate is displaced only while its images add a direction none of
  those span, and only one way when an operation reverses it;
- the difference is the plain one at +-1e-3 bohr. The stiffest and the softest
  of the displaced coordinates by the DF-RHF Hessian's diagonal are done at
  four points too, and what that moves the frequencies by is printed and kept.

The Hessian is the least-squares solution of `H D = R` over those columns, so
its translation sum rule is imposed and measures only the fit; its asymmetry
is a measure of its error still.

The gradient is `hessian.py`'s, from the same equations of
`ccsd_gradient_dense.py`, with the orbital response's matrix built whole
instead of a column at a time and the check in the other gauge left out. The
amplitudes and the multipliers stop at that script's own bars. `--compare`
computes the named committed molecules this way and prints the distance from
their goldens. From the worktree root:

    OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ccsd_hessian/reference/symmetric.py \\
        [--workers 1] [--compare h2o ...] [butane]
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import multiprocessing
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent


def _load(name: str, path: pathlib.Path):
    """The module at `path` as `name`: `../../mp2_hessian`'s is a `hessian`
    too."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# First: it sets the thread counts before numpy loads, and finds the rest.
canonical = _load("ccsd_hessian_reference", HERE / "hessian.py")

import ccsd_dense  # noqa: E402
import ccsd_gradient_dense as dense  # noqa: E402
import common  # noqa: E402
import gradients  # noqa: E402
import numpy as np  # noqa: E402

mp2_hessian = canonical.mp2_hessian
STEP = canonical.STEP
CONV_TOL = 1e-11  # the CCSD energy's change, hartree
CONV_TOL_NORMT = 1e-10  # the amplitudes' change, as a norm
CONV_TOL_LAMBDA = 1e-11  # the multipliers' change, its largest element
SAME = 1e-9  # bohr, an atom's image against the atom it falls on
SPANNED = 1e-6  # the part of a unit vector outside a span
SETTINGS = {
    "steps": list(mp2_hessian.STEPS),  # the second at `four_point`'s alone
    "scf_conv_tol": mp2_hessian.CONV_TOL,
    "scf_conv_tol_grad": mp2_hessian.STAGES[-1],
    "conv_tol": CONV_TOL,
    "conv_tol_normt": CONV_TOL_NORMT,
    "conv_tol_lambda": CONV_TOL_LAMBDA,
}

_einsum = canonical._einsum


def einsum(*args, optimize=True, **kwargs):
    """`hessian.py`'s, with the two-operand contractions through BLAS too."""
    if isinstance(optimize, bool):
        optimize = ("optimal", 2**27)
    return _einsum(*args, optimize=optimize, **kwargs)


np.einsum = einsum  # what the dense scripts call


# ---------------------------------------------------------------------------
# One gradient


def response(sy, d, g3):
    """`dense.response`'s relaxed densities, its matrix
    `(e_a - e_i) + 4 (ai|bj) - (ab|ij) - (aj|bi)` built at once."""
    e, b, n, no = sy.e, sy.b, sy.n, sy.nocc
    f, a, o, v = slice(0, sy.nf), sy.act, sy.occ, sy.vir
    nv = n - no
    ft = dense.gfock(sy, d, g3)
    asym = ft - ft.T
    dz = np.zeros((n, n))
    if sy.nf:
        dz[f, a] = -asym[f, a] / (e[f][:, None] - e[None, a])
        dz[a, f] = dz[f, a].T
    ell = -asym[v, o] - 2.0 * dense.g_of(sy, dz)[v, o]
    bvo = b[:, v, o]
    m = 4 * np.einsum("Qai,Qbj->aibj", bvo, bvo)
    m -= np.einsum("Qab,Qij->aibj", b[:, v, v], b[:, o, o])
    m -= np.einsum("Qaj,Qbi->aibj", bvo, bvo)
    m = m.reshape(nv * no, nv * no)
    m[np.diag_indices(nv * no)] += (e[v][:, None] - e[None, o]).ravel()
    dz[v, o] = np.linalg.solve(m, ell.ravel()).reshape(nv, no)
    dz[o, v] = dz[v, o].T
    occ = np.zeros(n)
    occ[o] = 1.0
    w = (
        0.5 * (ft + ft.T)
        + 0.5 * (e[:, None] + e[None, :]) * dz
        + (occ[:, None] + occ[None, :]) * dense.g_of(sy, dz)
    )
    return d + dz, g3 + dense.separable(sy, dz), w


def total_gradient(sy, drel, g3rel, w):
    """`dense.gradient_terms`' total, 3N numbers."""
    ints, c = sy.ints, sy.c
    dao, wao = c @ drel @ c.T, c @ w @ c.T
    s0 = -0.5 * g3rel
    store = np.einsum("QP,Qpq->Ppq", sy.K, s0)
    gam = -2.0 * np.einsum("Ppq,mp,nq->Pmn", store, c, c)
    x0 = np.einsum("Qpq,Rpq->QR", s0, sy.b)
    wk = 0.5 * sy.K.T @ (x0 + x0.T) @ sy.K
    out = np.array(ints.vnn1, dtype=float).ravel()
    for x in range(out.size):
        h1, s1, t1, m1 = ints.first(x)
        out[x] += np.sum(dao * h1) - np.sum(wao * s1)
        out[x] += np.sum(gam * t1) + np.sum(wk * m1)
    return out


def correlation_gradient(task: tuple[str, int | None, int]):
    """dE_corr/dx of `name`, 3N numbers, `coordinate` moved by `offset`
    steps, and the seconds it took."""
    name, coordinate, offset = task
    ccsd_dense.ENERGY_TOLERANCE = CONV_TOL
    ccsd_dense.AMPLITUDE_TOLERANCE = CONV_TOL_NORMT
    dense.LAMBDA_TOL = CONV_TOL_LAMBDA
    density = mp2_hessian.reference_density(name)
    start = time.perf_counter()
    entry = common.molecule(name)
    displacement = np.zeros(3 * len(entry["atoms"]))
    if coordinate is not None:
        displacement[coordinate] = offset * STEP
    mf = mp2_hessian.converge(gradients.moved(entry, displacement), density)
    sy = dense.System(mf, gradients.frozen_count(entry))
    t1, t2, *_ = ccsd_dense.solve(sy.b, sy.e, sy.nocc, sy.nf)
    l1, l2, _ = dense.solve_lambda(sy, t1, t2)
    q = dense.equations(sy, t1, t2, l1, l2)
    total = total_gradient(sy, *response(sy, q["d"], q["g3"]))
    scf = mf.nuc_grad_method()
    assert scf.auxbasis_response  # the metric's and the fit's derivatives
    gradient = total - scf.kernel().ravel()
    return gradient.tolist(), time.perf_counter() - start


# ---------------------------------------------------------------------------
# What the geometry gives


def operations(entry: dict) -> list[np.ndarray]:
    """The point group's operations among the axes' eight sign changes about
    the centroid, the identity first, each as the 3N x 3N matrix that carries
    a displacement, or a gradient, to its image's."""
    symbols = [s for s, _ in entry["atoms"]]
    r = np.array([x for _, x in entry["atoms"]])
    r = r - r.mean(axis=0)
    out = []
    for signs in itertools.product((1.0, -1.0), repeat=3):
        matrix = np.zeros((r.size, r.size))
        for a, image in enumerate(r * signs):
            on = [
                b
                for b in range(len(r))
                if symbols[b] == symbols[a] and np.abs(r[b] - image).max() < SAME
            ]
            if not on:
                break
            matrix[3 * on[0] : 3 * on[0] + 3, 3 * a : 3 * a + 3] = np.diag(signs)
        else:
            out.append(matrix)
    return out


def exact_columns(entry: dict, gradient: np.ndarray):
    """The translations and the rotations as unit displacements, and H times
    each: zero, and the gradient turned the same way."""
    r = np.array([x for _, x in entry["atoms"]])
    r = r - r.mean(axis=0)
    g = gradient.reshape(-1, 3)
    d, h = [], []
    for axis in np.eye(3):
        d.append(np.tile(axis, len(r)))
        h.append(np.zeros(r.size))
        d.append(np.cross(axis, r).ravel())
        h.append(np.cross(axis, g).ravel())
    norms = [np.linalg.norm(x) for x in d]
    assert min(norms) > SPANNED
    return (
        np.array([x / n for x, n in zip(d, norms, strict=True)]).T,
        np.array([x / n for x, n in zip(h, norms, strict=True)]).T,
    )


def reversal(ops, coordinate: int):
    """The operation that turns the displacement round, or `None`."""
    return next((p for p in ops if p[coordinate, coordinate] == -1.0), None)


def outside(basis: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the part of `vectors` outside `basis`'."""
    left = vectors - basis @ (basis.T @ vectors)
    u, s, _ = np.linalg.svd(left, full_matrices=False)
    return u[:, s > SPANNED]


def displaced_coordinates(entry: dict, ops) -> list[int]:
    """The coordinates whose images, with the exact columns, span all 3N:
    each time the one that adds the most directions a gradient, and of
    equals the one furthest outside what is spanned."""
    n = 3 * len(entry["atoms"])
    exact, _ = exact_columns(entry, np.zeros(n))
    basis = outside(np.zeros((n, 0)), exact)
    chosen: list[int] = []
    while basis.shape[1] < n:
        best = None
        for c in range(n):
            images = np.array([p[:, c] for p in ops]).T
            new = outside(basis, images)
            left = np.linalg.norm(images - basis @ (basis.T @ images))
            cost = 1 if reversal(ops, c) is not None else 2
            key = (new.shape[1] / cost, round(left / len(ops), 6), -c)
            if best is None or key > best[0]:
                best = (key, c, new)
        chosen.append(best[1])
        basis = np.hstack([basis, best[2]])
    return chosen


def rebuild(entry: dict, ops, reference: np.ndarray, columns: dict[int, np.ndarray]):
    """H from the differenced `columns`, their images and the exact ones, and
    the smallest singular value of the displacements."""
    d, h = exact_columns(entry, reference)
    d, h = [d], [h]
    for c, column in columns.items():
        d.append(np.array([p[:, c] for p in ops]).T)
        h.append(np.array([p @ column for p in ops]).T)
    d, h = np.hstack(d), np.hstack(h)
    solution, _, rank, values = np.linalg.lstsq(d.T, h.T, rcond=None)
    assert rank == len(d)
    return solution.T, float(values[-1])


# ---------------------------------------------------------------------------
# The run


def scf_diagonal(name: str) -> np.ndarray:
    """The DF-RHF Hessian's diagonal."""
    mf = mp2_hessian.converge(common.molecule(name))
    method = mf.Hessian()
    method.auxbasis_response = 2
    square = np.asarray(method.kernel())
    n = 3 * mf.mol.natm
    return np.diag(square.transpose(0, 2, 1, 3).reshape(n, n)).copy()


def plan(entry: dict, ops, chosen: list[int], four: list[int]):
    """The points `(coordinate, offset)`: the reference, `chosen` at one
    step, then `four`'s at two."""
    out = [(None, 0)]
    for offset, coordinates in ((1, chosen), (2, four)):
        for c in coordinates:
            out.append((c, offset))
            if reversal(ops, c) is None:
                out.append((c, -offset))
    return out


def run(pool, name: str, data: pathlib.Path) -> dict:
    """The Hessian of `name`, written with its frequencies under `data`."""
    start = time.perf_counter()
    entry = common.molecule(name)
    ops = operations(entry)
    chosen = displaced_coordinates(entry, ops)
    diagonal = pool.apply(scf_diagonal, (name,))
    four = sorted({max(chosen, key=diagonal.item), min(chosen, key=diagonal.item)})
    points = plan(entry, ops, chosen, four)
    print(
        f"{name}: {len(ops)} operations; coordinates {chosen}, at four points"
        f" {four}: {len(points)} gradients",
        flush=True,
    )
    partial = data / "hessian" / f"{name}.partial.json"
    done: dict[str, list[float]] = {}
    if partial.exists():
        kept = common.load_json(partial.name, partial.parent)
        assert kept["settings"] == SETTINGS, f"{partial}: another run's settings"
        done = kept["gradients"]
    left = [p for p in points if f"{p[0]} {p[1]}" not in done]
    tasks = [(name, *point) for point in left]
    results = pool.imap(correlation_gradient, tasks, 1)
    for point, (gradient, seconds) in zip(left, results, strict=True):
        done[f"{point[0]} {point[1]}"] = gradient
        kept = {"settings": SETTINGS, "gradients": done}
        common.write_json(partial.name, kept, partial.parent)
        print(
            f"  {len(done)} of {len(points)}  {seconds:.1f} s,"
            f" {(time.perf_counter() - start) / 60:.1f} min in",
            flush=True,
        )

    reference = np.array(done["None 0"])

    def half_difference(c: int, offset: int) -> np.ndarray:
        plus = np.array(done[f"{c} {offset}"])
        back = reversal(ops, c)
        minus = np.array(done[f"{c} {-offset}"]) if back is None else back @ plus
        return (plus - minus) / (2 * offset * STEP)

    columns = {c: half_difference(c, 1) for c in chosen}
    better = {
        c: (4 * columns[c] - half_difference(c, 2)) / 3 if c in four else columns[c]
        for c in chosen
    }
    h, smallest = rebuild(entry, ops, reference, columns)
    h_four, _ = rebuild(entry, ops, reference, better)
    asymmetry = float(np.abs(h - h.T).max())
    n = len(h)
    sum_rule = max(float(np.abs(m.reshape(-1, 3, n).sum(0)).max()) for m in (h, h.T))
    truncation = float(np.abs(h - h_four).max())
    invariance = max(float(np.abs(p @ reference - reference).max()) for p in ops)
    print(
        f"{name}: max |H| {np.abs(h).max():.6f}  asymmetry {asymmetry:.1e}  four"
        f" points on {four} move it {truncation:.1e}  the gradient under the"
        f" operations {invariance:.1e}  smallest singular value {smallest:.2f}",
        flush=True,
    )
    assert asymmetry < canonical.GUARD, name

    def write(matrix, root: pathlib.Path) -> dict:
        golden = {
            "name": name,
            "gate": False,
            "gradients": len(points),
            **SETTINGS,
            "asymmetry": asymmetry,
            "sum_rule": sum_rule,
            "four_point": {"coordinates": four, "moves_hessian": truncation},
            "gradient": reference.tolist(),
            "hessian": matrix.tolist(),
        }
        common.write_json(f"hessian/{name}.json", golden, root)
        pool.apply(canonical.write_frequencies, (name, root))
        return common.load_json(f"frequencies/{name}.json", root)

    with tempfile.TemporaryDirectory() as tmp:
        fine = write(h_four, pathlib.Path(tmp))
    out = write(h, data)
    moved = np.abs(np.array(fine["total"]) - out["total"]).max()
    out["gate"], out["four_points_move"] = False, float(moved)
    common.write_json(f"frequencies/{name}.json", out, data)
    partial.unlink()
    print(
        f"{name}: four points on {four} move a frequency {moved:.1e} cm^-1"
        f"  ({(time.perf_counter() - start) / 60:.1f} min)",
        flush=True,
    )
    return {"hessian": h, "total": np.array(out["total"]), "gradient": reference}


def compare(pool, name: str) -> None:
    """`name` this way against its committed golden."""
    with tempfile.TemporaryDirectory() as tmp:
        got = run(pool, name, pathlib.Path(tmp))
    want = {
        **common.load_json(f"frequencies/{name}.json", canonical.DATA),
        **common.load_json(f"hessian/{name}.json", canonical.DATA),
    }
    apart = {k: float(np.abs(v - np.array(want[k])).max()) for k, v in got.items()}
    print(
        f"--compare {name}: Hessian {apart['hessian']:.1e} Eh/bohr^2, gradient"
        f" {apart['gradient']:.1e} Eh/bohr, frequencies {apart['total']:.1e} cm^-1",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compute committed molecules this way and compare",
    )
    parser.add_argument("--workers", type=int, default=1, help="processes")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if not args.compare and set(args.names) & set(canonical.NAMES):
        parser.error("hessian.py writes that golden; --compare holds it")
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for name in args.names:
            if args.compare:
                compare(pool, name)
            else:
                run(pool, name, canonical.DATA)


if __name__ == "__main__":
    main()
