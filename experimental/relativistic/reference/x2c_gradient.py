#!/usr/bin/env python3
"""PySCF's spin-free X2C core-Hamiltonian gradient on water (#5456).

A third program's number for `notes/x2c_gradient.md`, not gated (check (a)
of `tests/x2c_gradient.rs`, against a central difference, is the gate).
Writes, under `data/x2c_gradient/`, in the tree's AO order and
normalization:

- `water_density.npy`: the X2C-RHF density of water in contracted
  cc-pVDZ (`scf.RHF(mol).sfx2c1e()`, `conv_tol` 1e-11), carried so that
  `sum D_tree h_tree = sum D_pyscf h_pyscf` (each element divided by its
  two AOs' contraction norms) and rounded to 1e-10, so a rerun writes
  the same bytes;
- `water_gradient.npy`: `sum_mn D_mn dh_mn/dR_Ak`, `3 n_atom` at
  `3 A + k`, of that density, from `pyscf.x2c.sfx2c1e_grad`'s
  `hcore_grad_generator` (PySCF's default `xuncontract`, as the tree's
  `x2c_core_hamiltonian`), its derivative matrices carried to the tree
  (`common.TreeMole.to_tree`).

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/x2c_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import sfx2c1e_grad

    assert float(param.LIGHT_SPEED) == common.light_speed()
    start = time.perf_counter()
    tree = common.mole("water", "contracted")
    mf = scf.RHF(tree.mol).sfx2c1e()
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    density = mf.make_rdm1()
    # The tree's density: D_tree[i, j] = D[order i, order j] / (d_i d_j).
    d_tree = density[np.ix_(tree.order, tree.order)] / np.outer(tree.norms, tree.norms)
    d_tree = np.round(d_tree, 10)
    hcore_deriv = sfx2c1e_grad.hcore_grad_generator(mf.with_x2c, tree.mol)
    gradient = []
    for atom in range(tree.mol.natm):
        derivative = tree.to_tree(hcore_deriv(atom))
        gradient += [float(np.sum(d_tree * derivative[k])) for k in range(3)]
    common.save("x2c_gradient/water_density", d_tree)
    common.save("x2c_gradient/water_gradient", np.array(gradient))
    print(
        f"water: nao {tree.nao}, max |g| {np.max(np.abs(gradient)):.6e}, "
        f"{time.perf_counter() - start:.2f} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
