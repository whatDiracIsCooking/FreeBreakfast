#!/usr/bin/env python3
"""The embedded DF-RHF nuclear gradient (#5679): PySCF's `qmmm` gradient,
with the fitting set's response (`auxbasis_response = True`).

Writes `data/hook_gradient/<name>.npy` for each closed-shell molecule of
`molecules.json` in the point charges `hook.py` wrote to
`data/hook/<name>.json`, held fixed: `dE/dR` on the molecule's nuclei, `3 x
natoms` column-major, hartree/bohr, at an SCF converged as `hook.py`'s.

Nothing run-dependent is written. From the worktree root, after `hook.py`:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/hook_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import hook
import numpy as np
from pyscf import qmmm, scf


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree, aux = common.mole(name), common.aux_mole(name)
        golden = common.load_json(f"hook/{name}.json")
        coords = np.array([c["position"] for c in golden["charges"]])
        charges = np.array([c["charge"] for c in golden["charges"]])
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf = qmmm.mm_charge(mf, coords, charges, unit="Bohr")
        mf.conv_tol, mf.conv_tol_grad = hook.CONV_TOL, hook.CONV_TOL_GRAD
        mf.max_cycle = hook.MAX_CYCLE
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, name
        method = mf.nuc_grad_method()
        method.auxbasis_response = True
        gradient = method.kernel()
        common.save(f"hook_gradient/{name}", gradient.T)
        print(f"{name:13s} |g| {np.linalg.norm(gradient):.10f}")
    print(f"hook_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
