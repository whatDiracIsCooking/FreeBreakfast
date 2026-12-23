#!/usr/bin/env python3
"""The DF-RHF nuclear gradient (#5678): PySCF's, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/rhf_gradient/<name>.npy` for each closed-shell molecule of
`molecules.json`, cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's
documents): `dE/dR`, `3 x natoms` column-major, so `3 A + k` in order,
hartree/bohr, at an SCF converged as `rhf.py`'s.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/rhf_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import rhf
from pyscf import scf


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree, aux = common.mole(name), common.aux_mole(name)
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf.conv_tol, mf.conv_tol_grad = rhf.CONV_TOL, rhf.CONV_TOL_GRAD
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, name
        method = mf.nuc_grad_method()
        method.auxbasis_response = True
        gradient = method.kernel()
        common.save(f"rhf_gradient/{name}", gradient.T)
        print(f"{name:13s} |g| {np.linalg.norm(gradient):.10f}")
    print(f"rhf_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
