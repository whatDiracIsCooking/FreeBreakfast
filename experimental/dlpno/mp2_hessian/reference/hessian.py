#!/usr/bin/env python3
"""The canonical Hessian goldens of the DLPNO-MP2 Hessian (#6093).

Writes `data/hessian/<name>.json` (or, with `--check`, computes them again
and compares), for h2o and h2o_dimer of
`../../mp2/reference/data/molecules.json`: the `3N x 3N` nuclear Hessian of
the canonical frozen-core DF-MP2 **correlation** energy, what the DLPNO
Hessian is at zero thresholds. `data/README.md` has the layout.

Each column is the Richardson central difference, over `STEPS`, of the
correlation energy's gradient: the dense analytic DF-MP2 gradient of
`steps/tests/data/mp2_hessian_dense.py` less PySCF's DF-RHF gradient at the
same SCF. That script's `gradient` is its `State` and `state_gradient` of an
SCF it converges over its own copy of a basis; the two are imported here and
given this tree's SCF, over `../../mp2/reference/common.py`'s molecule, so
both gradients share it. No Rust of this repository enters.

The matrix is written as differenced, not symmetrized: its asymmetry and its
translation sum rule, both held under `GUARD`, are measures of its error and
go into the file.

Each SCF starts from the reference geometry's density. The points are
independent, one process each of a pool of `--workers`, one BLAS thread a
worker. From the worktree root:

    OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2_hessian/reference/hessian.py \\
        [--workers 2] [--check]
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import os
import pathlib
import sys
import time

# Every BLAS on the one count, before `common` defaults them to two each.
_threads = os.environ.setdefault("OMP_NUM_THREADS", "1")
for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, _threads)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))
sys.path.insert(0, str(HERE.parents[1] / "mp2_gradient" / "reference"))
sys.path.insert(0, str(HERE.parents[3] / "steps" / "tests" / "data"))

import common  # noqa: E402
import gradients  # noqa: E402
import mp2_hessian_dense as dense  # noqa: E402
import numpy as np  # noqa: E402

DATA = HERE / "data"
NAMES = ("h2o", "h2o_dimer")

STEPS = (1e-3, 2e-3)  # bohr
OFFSETS = (-2, -1, 1, 2)  # of STEPS[0]
WEIGHTS = (1 / 12, -8 / 12, 8 / 12, -1 / 12)  # over STEPS[0]

CONV_TOL = 1e-12
# The orbital gradient's norm at each restart of the DIIS, as `gradients.py`
# restarts it, one step further: a gradient's error enters over h.
STAGES = (1e-5, 1e-8, 1e-11)
# The bar of the asymmetry and of the sum rule, hartree/bohr^2.
GUARD = 1e-7
# --check's bar: the SCF's tolerance over the step.
CHECK_TOL = 1e-8


def converge(entry: dict, dm0=None):
    """The DF-RHF of `entry` from the density `dm0`."""
    from pyscf import scf

    tree = common._tree_mole("", entry, common.BASIS_FILE)
    aux = common._tree_mole("", entry, common.AUX_BASIS_FILE)
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    mf.conv_tol = CONV_TOL
    for conv_tol_grad in STAGES:
        mf.conv_tol_grad = conv_tol_grad
        mf.kernel(dm0=dm0)
        dm0 = mf.make_rdm1()
    assert mf.converged
    return mf


@functools.cache
def reference_density(name: str) -> np.ndarray:
    """The density of `name` at its own geometry, once a process."""
    return converge(common.molecule(name)).make_rdm1()


def correlation_gradient(task: tuple[str, int, int]) -> np.ndarray:
    """dE_corr/dx of `name`, `3N` numbers, with `coordinate` moved by
    `offset` of the smaller step."""
    name, coordinate, offset = task
    entry = common.molecule(name)
    displacement = np.zeros(3 * len(entry["atoms"]))
    displacement[coordinate] = offset * STEPS[0]
    mf = converge(gradients.moved(entry, displacement), reference_density(name))
    total = dense.state_gradient(dense.State(mf, gradients.frozen_count(entry)))
    return (total - mf.nuc_grad_method().kernel()).ravel()


def hessian(pool, name: str) -> dict:
    """The golden of `name`: row x, column y is d/dy of dE_corr/dx."""
    start = time.perf_counter()
    n = 3 * len(common.molecule(name)["atoms"])
    tasks = [(name, y, offset) for y in range(n) for offset in OFFSETS]
    g = np.array(pool.map(correlation_gradient, tasks, 1)).reshape(n, 4, n)
    h = np.einsum("o,yox->xy", WEIGHTS, g) / STEPS[0]
    asymmetry = float(np.abs(h - h.T).max())
    # A translation of every atom, on either index.
    sum_rule = max(float(np.abs(m.reshape(-1, 3, n).sum(0)).max()) for m in (h, h.T))
    plain = (g[:, 2] - g[:, 1]).T / (2 * STEPS[0])
    print(
        f"{name:10s} {n:2d} coordinates  max |H| {np.abs(h).max():.6f}  asymmetry"
        f" {asymmetry:.1e}  sum rule {sum_rule:.1e}  from the plain difference"
        f" {np.abs(h - plain).max():.1e}  ({time.perf_counter() - start:.1f} s)",
        flush=True,
    )
    assert max(asymmetry, sum_rule) < GUARD, name
    return {
        "name": name,
        "steps": list(STEPS),
        "conv_tol": CONV_TOL,
        "conv_tol_grad": STAGES[-1],
        "asymmetry": asymmetry,
        "sum_rule": sum_rule,
        "hessian": h.tolist(),
    }


def check(goldens: dict[str, dict]) -> int:
    """`goldens` against the committed files: the matrices at `CHECK_TOL`
    absolute, the settings exactly."""
    status = 0
    for name, got in goldens.items():
        want = common.load_json(f"hessian/{name}.json", DATA)
        error = float(np.abs(np.array(got["hessian"]) - want["hessian"]).max())
        same = got.keys() == want.keys() and all(
            got[key] == want[key]
            for key in ("name", "steps", "conv_tol", "conv_tol_grad")
        )
        ok = same and error <= CHECK_TOL
        status |= not ok
        print(
            f"--check {name:10s} {error:.1e}, bar {CHECK_TOL:.0e}"
            f"{'' if same else ', settings differ'}: {'ok' if ok else 'FAIL'}"
        )
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="compute again and compare with data/",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="processes, each on OMP_NUM_THREADS threads (default: 2, on 1)",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        goldens = {name: hessian(pool, name) for name in NAMES}
    status = 0
    if args.check:
        status = check(goldens)
    else:
        for name, value in goldens.items():
            common.write_json(f"hessian/{name}.json", value, DATA)
    print(f"hessian.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
