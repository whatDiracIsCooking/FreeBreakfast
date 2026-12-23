#!/usr/bin/env python3
"""The finite-difference goldens of the DLPNO-MP2 gradient (#5752).

Writes, under `data/` (or, with `--check`, under a temporary directory it
then compares with `data/`), from the molecules of
`../../mp2/reference/data/molecules.json`:

- `gradient/<name>.json`, for h2o, h2o_dimer and butane: the nuclear
  gradient of the canonical frozen-core DF-MP2 correlation energy, every
  Cartesian coordinate by the four-point central difference at `STEP`, and
  the four energies of each;
- `scf/`: the converged SCF of the three at their own geometries, and of
  h2o_dimer and butane at `±h` and `±2h` along four seeded unit
  directions, in the layout of `../../mp2/reference/data`
  (`molecules.json` and `molecules/<point>/`), and `directions.json`.

`data/README.md` has each file's layout.

The energy is what `../../mp2/reference/molecules.py` runs, over the same
two sets: DF-RHF over cc-pVDZ-JKFIT, then PySCF's `DFMP2` with the 1s cores
frozen. The reference is a difference of that energy and of nothing else,
so it rests on no analytic gradient. The correlation energy is not
stationary in the orbitals, so its error is linear in the SCF's residual,
about a hundredth of it: the orbital gradient is converged to
`CONV_TOL_GRAD`, below what `CONV_TOL` on the energy alone gives.

Each SCF starts from the reference geometry's density and stops
at the same thresholds. The points are independent, one process each of a
pool of `--workers`; one BLAS thread a worker is the fastest. Two
minutes on two cores, from the worktree root:

    OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2_gradient/reference/gradients.py \\
        [--workers 2] [--check]
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import os
import pathlib
import sys
import tempfile
import time

# Every BLAS on the one count, before `common` defaults them to two each: two
# spinning threads a worker cost several times the run on a loaded box.
_threads = os.environ.setdefault("OMP_NUM_THREADS", "1")
for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, _threads)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))

import common  # noqa: E402
import molecules  # noqa: E402
import numpy as np  # noqa: E402

DATA = HERE / "data"
GRADIENTS = ("h2o", "h2o_dimer", "butane")
DISPLACED = ("h2o_dimer", "butane")
SEED = 5752
DIRECTIONS = 4

STEP = 5e-3  # bohr
OFFSETS = (-2, -1, 1, 2)  # of STEP
WEIGHTS = (1 / 12, -8 / 12, 8 / 12, -1 / 12)  # over STEP

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
# The orbital gradient's norm at each restart of the DIIS. One run to
# CONV_TOL_GRAD stalls near butane's rounding floor (31 to 37 cycles); a
# fresh subspace at each stage takes about 20 in all.
STAGES = (1e-5, 1e-8, CONV_TOL_GRAD)
# --check's bar: the SCF's tolerance over the step.
CHECK_TOL = 1e-9
# The least gap, hartree, between the highest core and the lowest valence
# orbital energy: the 1s of C and O lie 10 below.
CORE_GAP = 5.0


def moved(entry: dict, displacement: np.ndarray) -> dict:
    """`entry` of a `molecules.json` with `displacement` (`3 A + k`, bohr)
    added to its positions."""
    atoms = [
        [symbol, [float(v) for v in np.asarray(r) + displacement[3 * a : 3 * a + 3]]]
        for a, (symbol, r) in enumerate(entry["atoms"])
    ]
    return {**entry, "atoms": atoms}


def frozen_count(entry: dict) -> int:
    return sum(1 for s, _ in entry["atoms"] if s in molecules.FROZEN_ELEMENTS)


def solve(entry: dict, dm0=None):
    """`(tree, aux, mf, e_corr)` of `entry`: its converged DF-RHF, from the
    density `dm0`, and its frozen-core DF-MP2 correlation energy."""
    from pyscf import scf
    from pyscf.mp.dfmp2 import DFMP2

    tree = common._tree_mole("", entry, common.BASIS_FILE)
    aux = common._tree_mole("", entry, common.AUX_BASIS_FILE)
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    mf.conv_tol = CONV_TOL
    for conv_tol_grad in STAGES:
        mf.conv_tol_grad = conv_tol_grad
        mf.kernel(dm0=dm0)
        dm0 = mf.make_rdm1()
    assert mf.converged
    mp2 = DFMP2(mf, frozen=frozen_count(entry))
    mp2.kernel()
    return tree, aux, mf, float(mp2.e_corr)


@functools.cache
def reference_density(name: str) -> np.ndarray:
    """The density of `name` at its own geometry, once a process."""
    return solve(common.molecule(name))[2].make_rdm1()


def coordinate_energy(task: tuple[str, int, int]) -> float:
    """E_corr of `name` with `coordinate` moved by `offset` steps."""
    name, coordinate, offset = task
    entry = common.molecule(name)
    displacement = np.zeros(3 * len(entry["atoms"]))
    displacement[coordinate] = offset * STEP
    return solve(moved(entry, displacement), reference_density(name))[3]


def point_name(name: str, direction: int, offset: int) -> str:
    """`<name>_d<direction>_<m|p><steps>`."""
    return f"{name}_d{direction}_{'m' if offset < 0 else 'p'}{abs(offset)}"


def scf_point(task: tuple[str, str, dict, pathlib.Path]) -> str:
    """One SCF golden into `scf/molecules/<point>/`. Neither
    the signs nor the order of the orbitals are matched to the reference's:
    they are PySCF's, ascending in energy."""
    name, point, entry, data = task
    tree, aux, mf, e_corr = solve(entry, reference_density(name))
    n_occ, n_frozen = tree.mol.nelectron // 2, frozen_count(entry)
    eps = np.asarray(mf.mo_energy)
    assert np.all(np.diff(eps) >= 0) and mf.mo_occ[:n_occ].min() == 2, point
    assert eps[n_frozen] - eps[n_frozen - 1] > CORE_GAP, point
    folder = f"scf/molecules/{point}"
    arrays = {
        "s": tree.to_tree(tree.mol.intor("int1e_ovlp")),
        "c": tree.coefficients_to_tree(mf.mo_coeff),
        "mo_energy": eps,
    }
    for key, array in arrays.items():
        common.save(f"{folder}/{key}", array, data)
    common.write_json(
        f"{folder}/golden.json",
        {
            "name": point,
            "nao": tree.nao,
            "nmo": eps.size,
            "naux": aux.nao,
            "n_frozen": n_frozen,
            "n_occupied": n_occ,
            "shapes": {key: list(array.shape) for key, array in arrays.items()},
            "e_rhf": float(mf.e_tot),
            "e_nuc": float(tree.mol.energy_nuc()),
            "e_corr_df_mp2": e_corr,
            "conv_tol": CONV_TOL,
        },
        data,
    )
    return point


def directions(name: str) -> np.ndarray:
    """`DIRECTIONS` unit vectors in the `3N` coordinates of `name`, normal
    variates from `[SEED, 3N]`, normalized."""
    n = 3 * len(common.molecule(name)["atoms"])
    v = np.random.default_rng([SEED, n]).standard_normal((DIRECTIONS, n))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def write_gradients(pool, data: pathlib.Path) -> None:
    for name in GRADIENTS:
        start = time.perf_counter()
        n = 3 * len(common.molecule(name)["atoms"])
        tasks = [(name, x, offset) for x in range(n) for offset in OFFSETS]
        energies = np.array(pool.map(coordinate_energy, tasks, 1)).reshape(n, -1)
        gradient = energies @ np.array(WEIGHTS) / STEP
        common.write_json(
            f"gradient/{name}.json",
            {
                "name": name,
                "step": STEP,
                "conv_tol": CONV_TOL,
                "conv_tol_grad": CONV_TOL_GRAD,
                "e_corr_df_mp2": energies.tolist(),
                "gradient": gradient.tolist(),
            },
            data,
        )
        total = np.abs(gradient.reshape(-1, 3).sum(axis=0)).max()
        print(
            f"{name:10s} {n:2d} coordinates  max |g| {np.abs(gradient).max():.6f}"
            f"  sum rule {total:.1e}  ({time.perf_counter() - start:.1f} s)",
            flush=True,
        )


def write_scf(pool, data: pathlib.Path) -> None:
    table = common.load_json("molecules.json")
    along = {name: directions(name) for name in DISPLACED}
    points = {f"{name}_ref": (name, common.molecule(name)) for name in GRADIENTS}
    for name, vectors in along.items():
        entry = common.molecule(name)
        for k, v in enumerate(vectors):
            for offset in OFFSETS:
                at = moved(entry, offset * STEP * v)
                points[point_name(name, k, offset)] = (name, at)
    table |= {
        "order": list(points),
        "molecules": {point: entry for point, (_, entry) in points.items()},
    }
    common.write_json("scf/molecules.json", table, data)
    common.write_json(
        "scf/directions.json",
        {
            "seed": SEED,
            "step": STEP,
            "molecules": {name: v.tolist() for name, v in along.items()},
        },
        data,
    )
    start = time.perf_counter()
    tasks = [(name, point, entry, data) for point, (name, entry) in points.items()]
    done = pool.map(scf_point, tasks, 1)
    print(f"{len(done)} SCF goldens  ({time.perf_counter() - start:.1f} s)")


def write_all(data: pathlib.Path, workers: int) -> None:
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        write_gradients(pool, data)
        write_scf(pool, data)


def array_difference(rel: pathlib.Path, got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference, a coefficient array's columns each up to a
    sign, which nothing here fixes."""
    if rel.name == "c.npy":
        got = got * np.where(np.sum(got * want, axis=0) < 0, -1.0, 1.0)
    return float(np.max(np.abs(got - want)))


def check(workers: int) -> int:
    """Regenerate every file into a temporary directory and compare it with
    the committed one at `CHECK_TOL` absolute."""
    failures: list[str] = []
    worst: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh, workers)
        files, committed = (
            sorted(
                p.relative_to(root)
                for folder in ("gradient", "scf")
                for p in (root / folder).rglob("*")
                if p.is_file()
            )
            for root in (fresh, DATA)
        )
        if files != committed:
            failures.append(f"file lists differ: {set(files) ^ set(committed)}")
        for rel in sorted(set(files) & set(committed)):
            if rel.suffix == ".npy":
                got, want = np.load(fresh / rel), np.load(DATA / rel)
                if got.shape != want.shape:
                    failures.append(f"{rel}: shape {got.shape} != {want.shape}")
                    continue
                error = array_difference(rel, got, want)
                worst[rel.name] = max(worst.get(rel.name, 0.0), error)
                if error > CHECK_TOL:
                    failures.append(f"{rel}: max |Δ| {error:.2e}")
            else:
                got, want = (common.load_json(str(rel), root) for root in (fresh, DATA))
                molecules._compare(got, want, str(rel), failures)
                if "gradient" in got:
                    pair = [np.array(x["gradient"]) for x in (got, want)]
                    error = float(np.max(np.abs(pair[0] - pair[1])))
                    worst["gradient"] = max(worst.get("gradient", 0.0), error)
    print(f"--check: {len(files)} files, bar {CHECK_TOL:.0e}, largest differences")
    for key, error in worst.items():
        print(f"  {key:14s} {error:.2e}")
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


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
    args = parser.parse_args()
    start = time.perf_counter()
    status = 0
    if args.check:
        status = check(args.workers)
    else:
        write_all(DATA, args.workers)
    print(f"gradients.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
