#!/usr/bin/env python3
"""The one-electron integrals, the X2C and the atom-diagonal decouplings on
the 6th row (#6167).

Writes, under `data/heavy6/`, for TlH and AuH of `molecules.json` in
x2c-SVPall (point nuclei), in the tree's AO order and normalization
(`common.TreeMole.to_tree`):

- `<uncontracted case>_pvp.npy`: `int1e_pnucp` and the three components of
  `int1e_pnucxp` over the uncontracted set, the lower triangle
  `(mu, nu <= mu)` of each at `mu (mu + 1) / 2 + nu`, `N (N + 1) / 2 x 4`
  (the first is symmetric, the others antisymmetric, checked here);
- `<contracted case>_x2c_h.npy`, `_atomic_x_h.npy`, `_dlu_h.npy` and
  `_density.npy`, and `summary.json`: `heavy.py`'s quantities, one for one
  (its header), which `notes/heavy6.md` continues the tables of.

The SCFs' `conv_tol` is 1e-9 hartree, not `heavy.py`'s 1e-11: the total
energy is 2e4 hartree, whose own last digits are 4e-12 and whose sums' are
more. Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/heavy6.py
"""

from __future__ import annotations

import sys
import time

import common
import dlu
import numpy as np
from heavy import condition

BASIS = "x2c-SVPall"
HEAVY = {"tlh": "tl", "auh": "au"}
CONV_TOL = 1e-9


def packed(matrix: np.ndarray, sign: float) -> np.ndarray:
    """The lower triangle, row by row, of a matrix that is `sign` times its
    transpose."""
    assert abs(matrix - sign * matrix.T).max() <= 1e-13 * abs(matrix).max()
    return matrix[np.tril_indices(len(matrix))]


def rhf(mol, hcore: np.ndarray):
    """The converged RHF over `hcore`."""
    from pyscf import scf

    mf = scf.RHF(mol)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = 1e-6
    mf.get_hcore = lambda *_: hcore
    mf.kernel()
    assert mf.converged
    return mf


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import sfx2c1e_grad

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name, heavy_atom in HEAVY.items():
        start = time.perf_counter()
        unc = common.mole(name, "uncontracted", basis=BASIS)
        operators = [(unc.mol.intor("int1e_pnucp"), 1.0)] + [
            (component, -1.0) for component in unc.mol.intor("int1e_pnucxp", comp=3)
        ]
        integrals = np.column_stack(
            [packed(unc.to_tree(matrix), sign) for matrix, sign in operators]
        )
        common.save(f"heavy6/{unc.case}_pvp", integrals)

        tree = common.mole(name, "contracted", basis=BASIS)
        mol = tree.mol
        x2c = scf.RHF(mol).sfx2c1e()
        atomic = scf.RHF(mol).sfx2c1e()
        atomic.with_x2c.approx = "atom1e"
        molecular = x2c.get_hcore()
        hcores = {"atomic_x": atomic.get_hcore(), "dlu": dlu.dlu_hcore(mol)}
        reference = rhf(mol, molecular)
        e_x2c = float(reference.e_tot)
        e_nr = float(rhf(mol, scf.RHF(mol).get_hcore()).e_tot)
        tree_molecular = tree.to_tree(molecular)
        common.save(f"heavy6/{tree.case}_x2c_h", tree_molecular)
        entry = {
            "cond_s_uncontracted": condition(unc.mol),
            f"cond_s_uncontracted_{heavy_atom}": condition(
                common.mole(heavy_atom, "uncontracted", basis=BASIS).mol
            ),
            "nao_contracted": tree.nao,
            "nao_uncontracted": unc.nao,
            "rhf_energy_nonrelativistic": round(e_nr, 7),
            "rhf_energy_x2c": round(e_x2c, 7),
            "relativistic_shift": round(e_x2c - e_nr, 7),
        }
        for label, h in hcores.items():
            common.save(f"heavy6/{tree.case}_{label}_h", tree.to_tree(h))
            gap = float(np.abs(tree.to_tree(h) - tree_molecular).max())
            entry[f"{label}_max_difference"] = gap
            entry[f"{label}_max_difference_relative"] = gap / float(
                np.abs(tree_molecular).max()
            )
            energy = float(rhf(mol, h).e_tot)
            entry[f"rhf_energy_{label}_minus_x2c"] = round(energy - e_x2c, 8)
        dm = reference.make_rdm1()
        deriv = sfx2c1e_grad.hcore_grad_generator(x2c.with_x2c, mol)
        gradient = np.concatenate(
            [np.einsum("xij,ij->x", deriv(a), dm) for a in range(mol.natm)]
        )
        entry["x2c_gradient"] = [round(float(g), 9) for g in gradient]
        # A density pairs with h, so its AO axes take 1/d where h's take d.
        density = np.take(np.take(dm, tree.order, axis=0), tree.order, axis=1)
        density = np.round(density / np.outer(tree.norms, tree.norms), 10) + 0.0
        common.save(f"heavy6/{tree.case}_density", density)
        summary[name] = entry
        print(f"{name}: {time.perf_counter() - start:.2f} s", flush=True)
        for key, value in entry.items():
            print(f"  {key}: {value}")
    common.write_json("heavy6/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
