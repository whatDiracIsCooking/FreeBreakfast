#!/usr/bin/env python3
"""The closed-shell DF-RHF (#5661): PySCF's `scf.RHF(mol).density_fit`.

Writes, under `data/rhf/`, for each molecule of `molecules.json`, the
molecule in cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's documents):

- `<name>_d.npy`: the converged density `D = 2 C_occ C_occ^T`, carried to
  the tree's AO order and normalization (`TreeMole.density_to_tree`),
  column-major `nao x nao`;
- `<name>_mo_energy.npy`: the orbital energies, ascending, hartree;
- `<name>.json`: the total energy (`energy`, hartree, nuclear repulsion
  included), the nuclear repulsion (`nuclear_repulsion`), the occupied
  count (`occupied`) and the iterations PySCF took (`cycles`), for the PR.

PySCF converges to `conv_tol` 1e-12 in the energy and `conv_tol_grad`
1e-10 in the orbital gradient, so its side stops at a commutator well under
the tree's 1e-9 and the golden's own error is below either bar. Its start
is its own (MINAO); a converged point does not depend on it.

Nothing run-dependent is written (the cycle count is PySCF's, the same on
a rerun), so a rerun regenerates every file byte for byte. From the
worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/rhf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import scf

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf.conv_tol = CONV_TOL
        mf.conv_tol_grad = CONV_TOL_GRAD
        mf.verbose = 0
        energy = mf.kernel()
        assert mf.converged, name
        assert mf.with_df.auxmol.nao == aux.nao
        occupied = int(np.count_nonzero(mf.mo_occ))
        assert np.all(mf.mo_occ[:occupied] == 2.0), name
        common.save(f"rhf/{name}_d", tree.density_to_tree(mf.make_rdm1()))
        common.save(f"rhf/{name}_mo_energy", mf.mo_energy)
        common.write_json(
            f"rhf/{name}.json",
            {
                "energy": float(energy),
                "nuclear_repulsion": float(mf.energy_nuc()),
                "occupied": occupied,
                "cycles": int(mf.cycles),
            },
        )
        print(f"{name:13s} nao {tree.nao:3d}  E {energy:.12f}  {mf.cycles} cycles")
    print(f"rhf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
