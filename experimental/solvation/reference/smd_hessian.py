#!/usr/bin/env python3
"""The total nuclear Hessian of the DF-RHF in SMD (#6405): PySCF's
`scf.RHF(mol).density_fit().SMD().Hessian()`, with the fitting set's response
in full (`auxbasis_response = 2`): water and formaldehyde in water, H2S in
toluene.

Writes `data/smd_hessian/<name>_<solvent>.json`, `3 natoms x 3 natoms` rows
in hartree/bohr^2, the coordinate `3 A + k`, at `smd.py`'s SCF:
`electrostatic`, the total less `G_CDS`'s part; `cds`, that part, which PySCF
takes as the two-point difference of its gradient at 1e-4 bohr; and
`cds_error`, the largest element of `cds` less the five-point difference of
the same gradient at the same step. Nothing run-dependent is written. From the
worktree root:

    uv run --group tools python \\
        experimental/solvation/reference/smd_hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf.solvent.hessian.smd import get_cds
from pyscf.solvent.smd import SMD, get_cds_legacy
from smd import solvated
from total_hessian import nuclear_hessian

CASES = [("water", "water"), ("formaldehyde", "water"), ("h2s", "toluene")]
# `get_cds`' own step, bohr. At 1e-3 the five points are themselves 5.6e-9 off
# on h2s, as much as the two at 1e-4.
STEP = 1e-4


def five_point(mol, solvent: str) -> np.ndarray:
    """The five-point difference of `get_cds_legacy`'s gradient."""
    at = mol.atom_coords()
    rows = []
    for x in range(at.size):
        row = 0.0
        for steps, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            moved = at.copy()
            moved[divmod(x, 3)] += steps * STEP
            there = mol.copy().set_geom_(moved, unit="Bohr")
            gradient = get_cds_legacy(SMD(there, solvent=solvent))[1]
            row = row + weight * gradient.ravel() / (12 * STEP)
        rows.append(row)
    return np.array(rows)


def main() -> int:
    start = time.perf_counter()
    for name, solvent in CASES:
        tree, mf = solvated(name, solvent)
        total = nuclear_hessian(mf)
        n = len(total)
        cds = np.asarray(get_cds(mf.with_solvent)).transpose(0, 2, 1, 3).reshape(n, n)
        error = np.abs(cds - five_point(tree.mol, solvent)).max()
        out = {
            "electrostatic": (total - cds).tolist(),
            "cds": cds.tolist(),
            "cds_error": float(error),
        }
        common.write_json(f"smd_hessian/{name}_{solvent}.json", out)
        print(
            f"{name:13s} {solvent:8s} |H| {np.abs(total).max():.6f}"
            f"  G_CDS {np.abs(cds).max():.2e}, {error:.1e} off,"
            f" skew {np.abs(total - total.T).max():.1e}",
            flush=True,
        )
    print(f"smd_hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
