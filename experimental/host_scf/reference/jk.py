#!/usr/bin/env python3
"""The fitted Coulomb and exchange matrices (#5659): PySCF's `df.DF.get_jk`.

Writes, under `data/jk/`, for each molecule of `molecules.json` and each of
`DENSITIES` seeded random symmetric densities `i` (uniform in [-1, 1) and
symmetrized, so not positive: the coupled-perturbed solver's and the
open-shell milestone's densities are not):

- `<name>_d<i>.npy`: the density, in the tree's AO order and
  normalization, column-major `nao x nao`;
- `<name>_j<i>.npy`, `<name>_k<i>.npy`: `J_mn = sum (mn|P) (P|Q)^-1
  (Q|ls) D_ls` and `K_mn = sum (ml|P) (P|Q)^-1 (Q|sn) D_ls` of that
  density, the molecule in cc-pVDZ fitted in cc-pVDZ-JKFIT, both the tree's
  documents, carried to the tree.

**The density goes the other way from a matrix element.** A tree function
is `d` times PySCF's (`common.py`), so a matrix element carries to the tree
times `d d` (`TreeMole.to_tree`) and a density's coefficients, which
multiply the functions, carry to PySCF times `d d` as well
(`pyscf_density`): `TreeMole.from_tree`, which divides, is the inverse of
`to_tree`, right for a matrix element and wrong for a density: through it
J and K move by 3e-7 to 2.6e-6 of their largest element here, past the
bar a hundredfold.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/jk.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import df

DENSITIES = 2
SEED = 5659


def pyscf_density(tree: common.TreeMole, density: np.ndarray) -> np.ndarray:
    """The tree's density as PySCF's: the same one-particle density over
    PySCF's functions, `D_p[order i, order j] = d_i d_j D_t[i, j]`."""
    out = np.empty_like(density)
    out[np.ix_(tree.order, tree.order)] = density * np.outer(tree.norms, tree.norms)
    return out


def main() -> int:
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        fit = df.DF(tree.mol, auxbasis=aux.mol.basis)
        fit.build()
        # The fit's own auxmol is the tree's JKFIT in the tree's order.
        assert fit.auxmol.nao == aux.nao
        assert np.array_equal(aux.order, np.arange(aux.nao))
        for i in range(DENSITIES):
            a = rng.uniform(-1.0, 1.0, (tree.nao, tree.nao))
            density = (a + a.T) / 2
            j, k = fit.get_jk(pyscf_density(tree, density), hermi=1)
            common.save(f"jk/{name}_d{i}", density)
            common.save(f"jk/{name}_j{i}", tree.to_tree(j))
            common.save(f"jk/{name}_k{i}", tree.to_tree(k))
        print(f"{name:13s} nao {tree.nao:3d}  naux {aux.nao:4d}")
    print(f"jk.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
