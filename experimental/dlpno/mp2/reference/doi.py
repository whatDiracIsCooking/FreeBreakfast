#!/usr/bin/env python3
"""The AO values' and the differential overlap integrals' golden (#5527).

For `h2o` and `butane` writes under `data/doi/<name>/` (or, with `--check`,
under a temporary directory it then compares with `data/`):

- `points.npy`: `N_AO` seeded random points, `N_AO × 3`, bohr, uniform in
  the molecule's bounding box widened by `MARGIN` bohr on every side;
- `ao.npy`: PySCF's `eval_gto("GTOval_sph")` at those points, `N_AO ×
  nao`, the AO axis carried to the tree's order and normalization
  (`TreeMole.to_tree`).

For `butane` also, a DOI on a quadrature of its own (`doi_points.npy`,
`N_DOI × 3`, uniform in the same box, and `doi_weights.npy`, `N_DOI`, the
box's volume over `N_DOI` times a uniform factor in [0.5, 1.5)) and two
seeded random coefficient sets in the tree's AOs (`x.npy`, `nao × NX`, and
`y.npy`, `nao × NY`, standard normal): `doi.npy`, `NX × NY`,

    DOI_lm = sqrt( Σ_k w_k X_l(r_k)² Y_m(r_k)² ),

with `X_l(r_k) = Σ_μ φ_μ(r_k) x_μl` over the tree's AO values at the
points, by numpy. The Rust test integrates on the same points and weights.
`golden.json` is the header: the seed and the arrays' shapes. From the
worktree root:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2/reference/doi.py [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time

import common
import numpy as np

NAMES = ("h2o", "butane")
SEED = 5527
MARGIN = 2.0
N_AO = 200
N_DOI = 1000
NX, NY = 6, 10
# --check's bar, relative to each array's largest magnitude: a rerun is the
# same libcint and numpy arithmetic on the same seeded inputs.
CHECK_TOL = 1e-13


def box_points(atoms: list, n: int, rng: np.random.Generator) -> tuple:
    """`n` uniform points in `atoms`' bounding box widened by `MARGIN`, and
    the box's volume."""
    xyz = np.array([position for _, position in atoms])
    low, high = xyz.min(axis=0) - MARGIN, xyz.max(axis=0) + MARGIN
    return low + (high - low) * rng.random((n, 3)), float(np.prod(high - low))


def generate(name: str, data: pathlib.Path) -> str:
    start = time.perf_counter()
    rng = np.random.default_rng([SEED, NAMES.index(name)])
    tree = common.mole(name)
    atoms = common.molecule(name)["atoms"]
    folder = f"doi/{name}"
    shapes = {}

    def save(key: str, array: np.ndarray) -> None:
        common.save(f"{folder}/{key}", array, data)
        shapes[key] = list(array.shape)

    points, _ = box_points(atoms, N_AO, rng)
    ao = tree.to_tree(tree.mol.eval_gto("GTOval_sph", points), axes=(1,))
    save("points", points)
    save("ao", ao)
    line = f"{name:7s} AO values {ao.shape}"

    if name == "butane":
        doi_points, volume = box_points(atoms, N_DOI, rng)
        weights = volume / N_DOI * rng.uniform(0.5, 1.5, N_DOI)
        x = rng.standard_normal((tree.nao, NX))
        y = rng.standard_normal((tree.nao, NY))
        phi = tree.to_tree(tree.mol.eval_gto("GTOval_sph", doi_points), axes=(1,))
        big_x, big_y = phi @ x, phi @ y
        doi = np.sqrt(np.einsum("k,kl,km->lm", weights, big_x**2, big_y**2))
        save("doi_points", doi_points)
        save("doi_weights", weights)
        save("x", x)
        save("y", y)
        save("doi", doi)
        line += f"  DOI {doi.shape} in [{doi.min():.3e}, {doi.max():.3e}]"

    common.write_json(
        f"{folder}/golden.json",
        {"name": name, "seed": SEED, "margin": MARGIN, "shapes": shapes},
        data,
    )
    return f"{line}  ({time.perf_counter() - start:.1f} s)"


def write_all(data: pathlib.Path) -> None:
    for name in NAMES:
        print(generate(name, data), flush=True)


def check() -> int:
    """Regenerate into a temporary directory and compare every file with
    the committed one."""
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh)
        files, committed = (
            sorted(p.relative_to(root) for p in (root / "doi").rglob("*"))
            for root in (fresh, common.DATA)
        )
        if files != committed:
            failures.append(f"file lists differ: {set(files) ^ set(committed)}")
        for rel in files:
            if rel.suffix == ".npy":
                got, want = np.load(fresh / rel), np.load(common.DATA / rel)
                if got.shape != want.shape:
                    failures.append(f"{rel}: shape {got.shape} != {want.shape}")
                    continue
                error = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
                print(f"--check: {rel} max |Δ| / max |want| {error:.2e}")
                if error > CHECK_TOL:
                    failures.append(f"{rel}: relative {error:.2e}")
            elif rel.suffix == ".json":
                got = common.load_json(str(rel), fresh)
                if got != common.load_json(str(rel)):
                    failures.append(f"{rel}: header differs")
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
    args = parser.parse_args()
    start = time.perf_counter()
    status = check() if args.check else (write_all(common.DATA) or 0)
    print(f"doi.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
