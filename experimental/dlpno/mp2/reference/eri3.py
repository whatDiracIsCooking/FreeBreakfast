"""The three-index Coulomb integrals `(μν|K)` of water, PySCF's golden for
`tests/eri3.rs` (#5524).

Writes, under `data/eri3/` (or, with `--check`, under a temporary
directory it compares with the committed one):

- `h2o.npy`: PySCF's `int3c2e` for `h2o` in the tree's cc-pVDZ and
  cc-pVDZ-JKFIT, `nao × nao × naux` (24 × 24 × 116), column-major, every
  axis carried to the tree's AO order and normalization
  (`common.TreeMole.to_tree`).

Run from the worktree root on two threads:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \
        experimental/dlpno/mp2/reference/eri3.py [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

import common
import numpy as np

# --check's bar: a rerun is the same libcint call, so only its rounding
# (a few ulps of elements at most about 30) can differ.
CHECK_TOL = 1e-13

NAME = "h2o"


def eri3(name: str):
    """`(μν|K)` of molecule `name`, `nao × nao × naux`, in the tree's AO
    order and normalization on all three axes."""
    from pyscf.df import incore

    tree = common.mole(name)
    aux = common.aux_mole(name)
    raw = incore.aux_e2(tree.mol, aux.mol, intor="int3c2e", aosym="s1")
    raw = np.asarray(raw).reshape(tree.nao, tree.nao, aux.nao)
    return aux.to_tree(tree.to_tree(raw, axes=(0, 1)), axes=(2,))


def write_all(data: pathlib.Path) -> list[pathlib.Path]:
    """Every file this generator writes, under `data`."""
    return [common.save(f"eri3/{NAME}", eri3(NAME), data)]


def check() -> int:
    """Regenerate into a temporary directory and compare with `data/` at
    `CHECK_TOL` absolute."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        failures = []
        for path in write_all(fresh):
            rel = path.relative_to(fresh)
            got, want = np.load(path), np.load(common.DATA / rel)
            if got.shape != want.shape:
                failures.append(f"{rel}: shape {got.shape} != {want.shape}")
                continue
            error = float(np.max(np.abs(got - want)))
            print(f"--check: {rel} max |Δ| {error:.2e}, bar {CHECK_TOL:.0e}")
            if error > CHECK_TOL:
                failures.append(f"{rel}: max |Δ| {error:.2e}")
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
    if args.check:
        return check()
    for path in write_all(common.DATA):
        print(f"wrote {path} {np.load(path).shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
