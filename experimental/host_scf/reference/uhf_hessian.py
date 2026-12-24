#!/usr/bin/env python3
"""The DF-UHF nuclear Hessian (#6278): PySCF's, with the fitting set's
response in full (`auxbasis_response = 2`).

Writes `data/uhf_hessian/<name>.npy` for each open-shell molecule of
`molecules.json`: `d2E/dR dR'`, `3 natoms x 3 natoms` at
`(3 A + i, 3 B + j)`, hartree/bohr^2, at `uhf.py`'s stable vacuum SCF,
converged here to `rhf.py`'s orbital gradient of 1e-10.

Prints, for each, the largest element of its distance from the central
difference of PySCF's own gradient, the golden's own error. Nothing
run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/uhf_hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import rhf
import uhf

# The step of the printed difference, bohr.
STEP = 1e-3


def mean_field(tree, aux):
    """The stable DF-UHF, converged for a derivative."""
    mf = uhf.converged(tree, aux)
    mf.conv_tol_grad = rhf.CONV_TOL_GRAD
    mf.kernel(mf.make_rdm1())
    assert mf.converged, tree.name
    return mf


def nuclear_hessian(tree, aux) -> np.ndarray:
    """`d2E/dR dR'`, `3 natoms x 3 natoms`, of the DF-UHF."""
    method = mean_field(tree, aux).Hessian()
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
            method = mean_field(tree, aux).nuc_grad_method()
            method.auxbasis_response = True
            row = row + weight * method.kernel().ravel() / (12 * STEP)
        rows.append(row)
    return np.array(rows)


def main() -> int:
    start = time.perf_counter()
    for name in common.open_shell_names():
        hessian = nuclear_hessian(common.mole(name), common.aux_mole(name))
        common.save(f"uhf_hessian/{name}", hessian)
        asymmetry = np.abs(hessian - hessian.T).max()
        error = np.abs(hessian - difference(name)).max()
        print(
            f"{name:10s} |H| {np.linalg.norm(hessian):.10f} asym {asymmetry:.1e} "
            f"from the difference of PySCF's gradient {error:.1e}"
        )
    print(f"uhf_hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
