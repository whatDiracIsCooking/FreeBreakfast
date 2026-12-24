#!/usr/bin/env python3
"""The DF-RHF nuclear Hessian (#6058): PySCF's, with the fitting set's
response in full (`auxbasis_response = 2`).

Writes `data/rhf_hessian/<name>.npy` for each closed-shell molecule of
`molecules.json`, cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's
documents): `d2E/dR dR'`, `3 natoms x 3 natoms` at `(3 A + i, 3 B + j)`,
hartree/bohr^2, at an SCF converged as `rhf.py`'s.

Prints, for water, the largest element of its distance from the central
difference of PySCF's own gradient, the golden's own error. Nothing
run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/rhf_hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import rhf

# The step of the printed difference, bohr.
STEP = 1e-3


def nuclear_hessian(tree, aux) -> np.ndarray:
    """`d2E/dR dR'`, `3 natoms x 3 natoms`, of the DF-RHF."""
    mf = rhf.mean_field(tree, aux)
    mf.kernel()
    assert mf.converged
    method = mf.Hessian()
    method.auxbasis_response = 2
    n = 3 * tree.mol.natm
    return np.asarray(method.kernel()).transpose(0, 2, 1, 3).reshape(n, n)


def difference(name: str) -> np.ndarray:
    """The five-point central difference of PySCF's gradient."""
    tree, aux = common.mole(name), common.aux_mole(name)
    at = tree.mol.atom_coords()
    rows = []
    for x in range(at.size):
        row = 0.0
        for steps, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            moved = at.copy()
            moved[divmod(x, 3)] += steps * STEP
            for mole in (tree.mol, aux.mol):
                mole.set_geom_(moved, unit="Bohr")
            mf = rhf.mean_field(tree, aux)
            mf.kernel()
            method = mf.nuc_grad_method()
            method.auxbasis_response = True
            row = row + weight * method.kernel().ravel() / (12 * STEP)
        rows.append(row)
    return np.array(rows)


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        hessian = nuclear_hessian(common.mole(name), common.aux_mole(name))
        common.save(f"rhf_hessian/{name}", hessian)
        asymmetry = np.abs(hessian - hessian.T).max()
        print(f"{name:13s} |H| {np.linalg.norm(hessian):.10f} asym {asymmetry:.1e}")
        if name == "water":
            error = np.abs(hessian - difference(name)).max()
            print(f"{name:13s} from the difference of PySCF's gradient {error:.1e}")
    print(f"rhf_hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
