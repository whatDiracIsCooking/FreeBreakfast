#!/usr/bin/env python3
"""The DLU gradient's not-gated comparison (#5458).

Writes, under `data/dlu_gradient/`, for each of water, H2S and HBr of
`molecules.json` in contracted cc-pVDZ:

- `<molecule>_density.npy`: PySCF's converged spin-free X2C RHF density
  (`scf.RHF(mol).sfx2c1e()`, `approx` `1e`, `conv_tol` 1e-11), carried to
  the tree's AO order and normalization as a density (each AO axis divided
  by the contraction norm, so `Σ D ⊙ h` is the same number on both sides),
  rounded to 1e-10;
- `summary.json`: per molecule, the molecular X2C core Hamiltonian's
  gradient with response at that density, `Σ D ⊙ ∂h_X2C`
  (`x2c.sfx2c1e_grad.hcore_grad_generator`), `3 n_atom` numbers at
  `3 A + k`, rounded to 1e-9. The seconds PySCF took for it are printed,
  not written, so a rerun regenerates every file byte for byte.

`tests/dlu_gradient.rs` prints the DLU gradient at the same density
against this one: the approximation's size in a gradient
(`notes/dlu_gradient.md`; not gated). From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/dlu_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

MOLECULES = ("water", "h2s", "hbr")


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import sfx2c1e_grad

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        tree = common.mole(name, "contracted")
        mol = tree.mol
        mf = scf.RHF(mol).sfx2c1e()
        mf.conv_tol = 1e-11
        mf.kernel()
        assert mf.converged
        dm = mf.make_rdm1()
        start = time.perf_counter()
        deriv = sfx2c1e_grad.hcore_grad_generator(mf.with_x2c, mol)
        gradient = np.concatenate(
            [np.einsum("xij,ij->x", deriv(a), dm) for a in range(mol.natm)]
        )
        seconds = time.perf_counter() - start
        # A density pairs with h, so its AO axes take 1/d where h's take d.
        density = np.take(np.take(dm, tree.order, axis=0), tree.order, axis=1)
        # Rounded to 1e-10, well inside the SCF's convergence, so the BLAS
        # threads' rounding does not reach the file.
        density = np.round(density / np.outer(tree.norms, tree.norms), 10) + 0.0
        common.save(f"dlu_gradient/{name}_density", density)
        summary[name] = {
            "x2c_gradient": [round(float(g), 9) for g in gradient],
        }
        print(f"{name}: nao {tree.nao}, X2C hcore gradient {seconds:.2f} s", flush=True)
    common.write_json("dlu_gradient/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
