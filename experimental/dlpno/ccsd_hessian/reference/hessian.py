#!/usr/bin/env python3
"""The canonical goldens of the DLPNO-CCSD Hessian (#6574).

Writes, for h2o and h2o_dimer of `../../mp2/reference/data/molecules.json`
(or, with `--check`, computes them again and compares):

- `data/hessian/<name>.json`: the `3N x 3N` nuclear Hessian of the canonical
  frozen-core DF-CCSD **correlation** energy over cc-pVDZ-JKFIT, what the
  DLPNO Hessian is at zero thresholds, and the gradient at the molecule's own
  geometry;
- `data/frequencies/<name>.json`: the harmonic frequencies of PySCF's DF-RHF
  Hessian alone and with that matrix added.

`data/README.md` has the layouts.

Each column is the four-point central difference of the correlation energy's
gradient: the dense analytic DF-CCSD gradient of
`steps/tests/data/ccsd_gradient_dense.py` less PySCF's DF-RHF gradient at the
same SCF. The step, the stencil, the staged SCF and the bars are
`../../mp2_hessian/reference/hessian.py`'s, imported, and so are the
frequencies, `frequencies.py`'s beside it. The CCSD and its multipliers stop
tighter than the dense script's own runs, since the difference divides their
error by the step. No Rust of this repository enters.

The matrix is written as differenced, not symmetrized: its asymmetry and its
translation sum rule, both held under `GUARD`, are measures of its error and
go into the file.

Each SCF starts from the reference geometry's density, each CCSD from its own
MP2 amplitudes and the multipliers from the amplitudes, as
`../../ccsd_gradient/reference/gradients.py` starts them. The gradients are
independent, one process each of a pool of `--workers`, one BLAS thread a
worker. The run prints an estimate from the first one and keeps every
finished gradient in `data/hessian/<name>.partial.json`: a stopped run
started again goes on from there, and the file goes when the golden is
written. From the worktree root, both molecules or the named ones:

    OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ccsd_hessian/reference/hessian.py \\
        [--workers 2] [--check] [name ...]
"""

from __future__ import annotations

import argparse
import multiprocessing
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
# Before this script's own directory, whose `hessian` it is itself.
sys.path.insert(0, str(HERE.parents[1] / "mp2_hessian" / "reference"))

# First: it sets the thread counts before numpy loads, and finds the rest.
import hessian as mp2_hessian  # noqa: E402  # isort: skip
import ccsd_dense  # noqa: E402
import ccsd_gradient_dense as dense  # noqa: E402
import common  # noqa: E402
import frequencies as mp2_frequencies  # noqa: E402
import gradients  # noqa: E402
import numpy as np  # noqa: E402

DATA = HERE / "data"
NAMES = mp2_hessian.NAMES
STEP, OFFSETS, WEIGHTS = mp2_hessian.STEPS[0], mp2_hessian.OFFSETS, mp2_hessian.WEIGHTS
GUARD, CHECK_TOL = mp2_hessian.GUARD, mp2_hessian.CHECK_TOL

CONV_TOL = 1e-12  # the CCSD energy's change, hartree
CONV_TOL_NORMT = 1e-11  # the amplitudes' change, as a norm
CONV_TOL_LAMBDA = 1e-12  # the multipliers' change, its largest element
SETTINGS = {
    "steps": list(mp2_hessian.STEPS),
    "scf_conv_tol": mp2_hessian.CONV_TOL,
    "scf_conv_tol_grad": mp2_hessian.STAGES[-1],
    "conv_tol": CONV_TOL,
    "conv_tol_normt": CONV_TOL_NORMT,
    "conv_tol_lambda": CONV_TOL_LAMBDA,
}
# The gradient at the reference geometry against `../../ccsd_gradient`'s
# golden, a difference of energies: that one's own error, hartree/bohr.
GRADIENT_BAR = 1e-9
REFERENCE = "reference"  # the task that is not displaced

_einsum = np.einsum


def einsum(*args, optimize=False, **kwargs):
    """NumPy's, with its choice of path free to make an intermediate of up
    to 1 GiB. `optimize=True` alone makes none larger than the largest
    operand, which leaves the dense scripts' ladder one loop over seven
    indices: 25 s a contraction on h2o_dimer, 0.02 s with `(ac|bd)` made
    first."""
    if optimize is True:
        optimize = ("optimal", 2**27)
    return _einsum(*args, optimize=optimize, **kwargs)


np.einsum = einsum  # what the dense scripts call


def correlation_gradient(task: tuple[str, str]) -> tuple[list[float], float]:
    """dE_corr/dx of `name`, `3N` numbers, at `point`, `"<coordinate>
    <offset>"` in the step or `REFERENCE`, and the seconds it took."""
    ccsd_dense.ENERGY_TOLERANCE = CONV_TOL
    ccsd_dense.AMPLITUDE_TOLERANCE = CONV_TOL_NORMT
    dense.LAMBDA_TOL = CONV_TOL_LAMBDA
    name, point = task
    density = mp2_hessian.reference_density(name)
    start = time.perf_counter()
    entry = common.molecule(name)
    displacement = np.zeros(3 * len(entry["atoms"]))
    if point != REFERENCE:
        coordinate, offset = map(int, point.split())
        displacement[coordinate] = offset * STEP
    mf = mp2_hessian.converge(gradients.moved(entry, displacement), density)
    system = dense.System(mf, gradients.frozen_count(entry))
    cc, _ = dense.amplitudes(system)
    l1, l2, _ = dense.solve_lambda(system, cc.t1, cc.t2)
    q = dense.equations(system, cc.t1, cc.t2, l1, l2)
    relaxed = dense.response(system, q["d"], q["g3"])
    _, total, _ = dense.gradient_terms(system, relaxed)
    scf = mf.nuc_grad_method()
    assert scf.auxbasis_response  # the metric's and the fit's derivatives
    return (total - scf.kernel()).ravel().tolist(), time.perf_counter() - start


def correlation_gradients(pool, name: str, workers: int, partial: pathlib.Path):
    """The gradient at every point of `name` by `correlation_gradient`'s
    `point`, the finished ones read from `partial` and each new one added."""
    n = 3 * len(common.molecule(name)["atoms"])
    points = [REFERENCE] + [f"{y} {offset}" for y in range(n) for offset in OFFSETS]
    done: dict[str, list[float]] = {}
    if partial.exists():
        kept = common.load_json(partial.name, partial.parent)
        assert kept["settings"] == SETTINGS, f"{partial}: another run's settings"
        done = kept["gradients"]
        print(f"{name}: {len(done)} of {len(points)} gradients from {partial.name}")
    left = [point for point in points if point not in done]
    tasks = [(name, point) for point in left]
    results = pool.imap(correlation_gradient, tasks, 1)
    for k, (point, (gradient, seconds)) in enumerate(zip(left, results, strict=True)):
        if k == 0:
            print(
                f"{name}: one gradient {seconds:.1f} s; {len(left)} on {workers}"
                f" workers, about {seconds * len(left) / workers / 60:.1f} min",
                flush=True,
            )
        done[point] = gradient
        kept = {"settings": SETTINGS, "gradients": done}
        common.write_json(partial.name, kept, partial.parent)
    return done


def write_hessian(pool, name: str, data: pathlib.Path, workers: int) -> None:
    """The golden of `name`: row x, column y is d/dy of dE_corr/dx."""
    start = time.perf_counter()
    partial = data / "hessian" / f"{name}.partial.json"
    done = correlation_gradients(pool, name, workers, partial)
    reference = np.array(done[REFERENCE])
    n = reference.size
    g = np.array([[done[f"{y} {offset}"] for offset in OFFSETS] for y in range(n)])
    h = np.einsum("o,yox->xy", WEIGHTS, g) / STEP
    asymmetry = float(np.abs(h - h.T).max())
    # A translation of every atom, on either index.
    sum_rule = max(float(np.abs(m.reshape(-1, 3, n).sum(0)).max()) for m in (h, h.T))
    plain = (g[:, 2] - g[:, 1]).T / (2 * STEP)
    want = common.load_json(
        f"gradient/{name}.json",
        HERE.parents[1] / "ccsd_gradient" / "reference" / "data",
    )["gradient"]
    apart = float(np.abs(reference - want).max())
    print(
        f"{name:10s} {n:2d} coordinates  max |H| {np.abs(h).max():.6f}  asymmetry"
        f" {asymmetry:.1e}  sum rule {sum_rule:.1e}  from the plain difference"
        f" {np.abs(h - plain).max():.1e}  gradient {apart:.1e}"
        f"  ({time.perf_counter() - start:.1f} s)",
        flush=True,
    )
    assert max(asymmetry, sum_rule) < GUARD, name
    assert apart < GRADIENT_BAR, name
    golden = {
        "name": name,
        **SETTINGS,
        "asymmetry": asymmetry,
        "sum_rule": sum_rule,
        "gradient": reference.tolist(),
        "hessian": h.tolist(),
    }
    common.write_json(f"hessian/{name}.json", golden, data)
    partial.unlink()


def write_frequencies(name: str, data: pathlib.Path) -> None:
    """`frequencies.py`'s golden with `data`'s correlation Hessian."""
    mp2_hessian.DATA = data
    golden = mp2_frequencies.frequencies(name)
    common.write_json(f"frequencies/{name}.json", golden, data)


def write_all(names: list[str], data: pathlib.Path, workers: int) -> None:
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for name in names:
            write_hessian(pool, name, data, workers)
            pool.apply(write_frequencies, (name, data))


def check(names: list[str], workers: int) -> int:
    """Regenerate `names` into a temporary directory and compare them with
    the committed files: the matrices, the gradients and the measures at
    `CHECK_TOL` absolute, the frequencies at `frequencies.py`'s bar, the
    settings exactly."""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(names, fresh, workers)
        for file in [f"{kind}/{n}.json" for n in names for kind in KINDS]:
            got, want = (common.load_json(file, root) for root in (fresh, DATA))
            bars = KINDS[file.split("/")[0]]
            exact = want.keys() - bars.keys()
            same = got.keys() == want.keys() and all(got[k] == want[k] for k in exact)
            line = [] if same else ["the settings differ"]
            for key, bar in bars.items():
                error = float(np.abs(np.array(got[key]) - want[key]).max())
                same &= error <= bar
                line.append(f"{key} {error:.1e}, bar {bar:.0e}")
            failures += not same
            print(f"--check {file}: {'; '.join(line)}: {'ok' if same else 'FAIL'}")
    return int(failures > 0)


# What `check` holds to a bar, by file; the rest is held exactly.
KINDS = {
    "hessian": dict.fromkeys(
        ("hessian", "gradient", "asymmetry", "sum_rule"), CHECK_TOL
    ),
    "frequencies": dict.fromkeys(("rhf", "total"), mp2_frequencies.CHECK_TOL),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="processes, each on OMP_NUM_THREADS threads (default: 2, on 1)",
    )
    parser.add_argument("names", nargs="*", help=f"of {', '.join(NAMES)}")
    args = parser.parse_args()
    names = args.names or list(NAMES)
    if unknown := set(names) - set(NAMES):
        parser.error(f"not one of {', '.join(NAMES)}: {', '.join(unknown)}")
    start = time.perf_counter()
    status = 0
    if args.check:
        status = check(names, args.workers)
    else:
        write_all(names, DATA, args.workers)
    print(f"hessian.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
