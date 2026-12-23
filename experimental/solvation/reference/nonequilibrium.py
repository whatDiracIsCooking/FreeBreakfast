#!/usr/bin/env python3
"""The solvent's share of a TDA excitation (#5675).

PySCF has no state-specific non-equilibrium energy; what it has is the
linear-response one: `mf.TDA()` on a PCM SCF adds the response of a second
`PCM` at ε = 1.78 (`solvent/_attach_solvent.py`, `_for_tdscf`). For the
transition density `T` of a singlet that adds `T : K∞ : T` to the excitation
energy, which is the second difference of `vertical` along `T`.

Writes, for formaldehyde in water and each method, under
`data/nonequilibrium/`: `<method>.json`, for the lowest states of the A
matrix, diagonalized densely, the excitation energy (`omega`) and that term
(`solvent`, `<X|A|X>` with the solvent less without it), hartree; and
`<method>_t.npy`, their symmetrized transition densities
`sqrt(2) sum_ia X_ia (C_a C_i + C_i C_a)/2` in the tree's order and
normalization, one after another. Nothing run-dependent is written. From the
worktree root:

    uv run --group tools python experimental/solvation/reference/nonequilibrium.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf.tdscf import rhf as tdscf_rhf

import scf as solvated_scf

NAME = "formaldehyde"
STATES = 4


def main() -> int:
    start = time.perf_counter()
    solvent, epsilon = common.SOLVENTS[0]
    for key, method in common.METHODS:
        tree, mf = solvated_scf.solvated(NAME, method, epsilon)
        td = mf.TDA()
        assert td.with_solvent.eps == 1.78, td.with_solvent.eps
        # The same orbitals and energies without the solvent's response.
        bare = mf.undo_solvent().TDA()
        with_solvent, _ = tdscf_rhf._gen_tda_operation(td)
        without, _ = tdscf_rhf._gen_tda_operation(bare)
        occ = mf.mo_occ > 0
        orbo, orbv = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
        nocc, nvir = orbo.shape[1], orbv.shape[1]
        unit = np.eye(nocc * nvir)
        full, vacuum = with_solvent(unit), without(unit)
        omegas, vectors = np.linalg.eigh((full + full.T) / 2)
        rows, densities = [], []
        for omega, x in zip(omegas[:STATES], vectors.T, strict=False):
            share = x @ (full - vacuum) @ x
            x = x.reshape(nocc, nvir)
            t = np.sqrt(2.0) * orbo @ x @ orbv.T
            densities.append(tree.density_to_tree((t + t.T) / 2))
            rows.append({"omega": float(omega), "solvent": float(share)})
            print(f"{key:7s} omega {omega:.8f}  solvent {share:.10f}")
        common.write_json(f"nonequilibrium/{key}.json", {"states": rows})
        common.save(f"nonequilibrium/{key}_t", np.stack(densities, axis=-1))
    print(f"nonequilibrium.py ({solvent}): {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
