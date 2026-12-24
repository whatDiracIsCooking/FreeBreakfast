#!/usr/bin/env python3
"""The fitted J and K of a complex two-component density (#6165): PySCF's
GHF `get_jk` under `density_fit`.

Writes, under `data/spinor_jk/`, for water and HBr in contracted cc-pVDZ
fitted in cc-pVDZ-JKFIT and HI in contracted x2c-SVPall-2c fitted in its
acCD set (`CASES`), each case's `n` the orbital count and every matrix in
the tree's AO order and normalization:

- `<case>_d_re.npy`, `<case>_d_im.npy`: the density `D = C C^dagger`,
  `2n x 2n`, alpha functions then beta, `C` a seeded `2n x n` matrix of
  complex normal entries: Hermitian, of rank `n`, with no spin or
  time-reversal symmetry;
- `<case>_j.npy`: J's alpha-alpha block, `n x n`. Asserted here: J's
  beta-beta block is the same, the others zero, and all of it real;
- `<case>_k_re.npy`, `<case>_k_im.npy`: K, `2n x 2n`.

A tree function is `d` times PySCF's (`common.py`), so a density's
coefficients carry to PySCF times `d d` (`density_to_pyscf`), where
`TreeMole.from_tree`, a matrix element's inverse map, divides.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spinor_jk.py
"""

from __future__ import annotations

import sys
import time
from functools import partial

import common
import numpy as np
from pyscf import scf

CASES = (("water", "cc-pVDZ"), ("hbr", "cc-pVDZ"), ("hi", "x2c-SVPall-2c"))
SEED = 6165


def blocks(tree: common.TreeMole, matrix: np.ndarray, carry) -> np.ndarray:
    """`carry` applied to each `n x n` spin block of the two-component
    `matrix`."""
    n = tree.nao
    out = np.empty_like(matrix)
    for s in (slice(0, n), slice(n, 2 * n)):
        for t in (slice(0, n), slice(n, 2 * n)):
            out[s, t] = carry(matrix[s, t])
    return out


def density_to_pyscf(tree: common.TreeMole, density: np.ndarray) -> np.ndarray:
    """The tree's `n x n` density block over PySCF's functions."""
    out = np.empty_like(density)
    out[np.ix_(tree.order, tree.order)] = density * np.outer(tree.norms, tree.norms)
    return out


def main() -> int:
    rng = np.random.default_rng(SEED)
    for name, basis in CASES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=basis)
        n = tree.nao
        c = rng.standard_normal((2 * n, n)) + 1j * rng.standard_normal((2 * n, n))
        density = c @ c.conj().T
        density = (density + density.conj().T) / 2

        mf = scf.GHF(tree.mol).density_fit(auxbasis=common.aux_basis(name, basis))
        d = blocks(tree, density, partial(density_to_pyscf, tree))
        j, k = mf.get_jk(tree.mol, d, hermi=1)
        assert mf.with_df.auxmol.nao == common.aux(name, basis).nao
        j, k = (blocks(tree, x, tree.to_tree) for x in (j, k))
        assert np.array_equal(j[:n, :n], j[n:, n:])
        assert not j[:n, n:].any() and not j[n:, :n].any()
        assert np.abs(j.imag).max() <= 1e-13 * np.abs(j.real).max()

        stem = f"spinor_jk/{tree.case}"
        common.save(f"{stem}_d_re", density.real)
        common.save(f"{stem}_d_im", density.imag)
        common.save(f"{stem}_j", j.real[:n, :n])
        common.save(f"{stem}_k_re", k.real)
        common.save(f"{stem}_k_im", k.imag)
        naux = mf.with_df.auxmol.nao
        seconds = time.perf_counter() - start
        print(f"{tree.case}: n {n}, naux {naux}, {seconds:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
