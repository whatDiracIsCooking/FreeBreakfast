#!/usr/bin/env python3
"""The total nuclear Hessian of the solvated DF-RHF (#6396): PySCF's
`scf.RHF(mol).density_fit().PCM().Hessian()`, with the fitting set's response
in full (`auxbasis_response = 2`).

Writes `data/total_hessian/<name>.json`: per case (C-PCM and IEF-PCM in water,
IEF-PCM in toluene) the `3 natoms x 3 natoms` rows, hartree/bohr^2, the
coordinate `3 A + k`, at `scf.py`'s SCF.

Prints, for water in IEF-PCM, the largest element of its distance from the
central difference of PySCF's own gradient, the golden's own error. Nothing
run-dependent is written. From the worktree root:

    uv run --group tools python \\
        experimental/solvation/reference/total_hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

import scf

CASES = [("cpcm", "water"), ("iefpcm", "water"), ("iefpcm", "toluene")]
# The step of the printed difference, bohr.
STEP = 1e-3


def nuclear_hessian(mf) -> np.ndarray:
    """`d2E/dR dR'`, `3 natoms x 3 natoms`, of the converged `mf`."""
    method = mf.Hessian()
    method.auxbasis_response = 2
    n = 3 * mf.mol.natm
    return np.asarray(method.kernel()).transpose(0, 2, 1, 3).reshape(n, n)


def difference(mf) -> np.ndarray:
    """The five-point central difference of PySCF's gradient, from `mf`."""
    at, start = mf.mol.atom_coords(), mf.make_rdm1()
    rows = []
    for x in range(at.size):
        row = 0.0
        for steps, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            moved = at.copy()
            moved[divmod(x, 3)] += steps * STEP
            there = mf.copy().reset(mf.mol.copy().set_geom_(moved, unit="Bohr"))
            there.kernel(dm0=start)
            assert there.converged
            method = there.nuc_grad_method()
            method.auxbasis_response = True
            row = row + weight * method.kernel().ravel() / (12 * STEP)
        rows.append(row)
    return np.array(rows)


def main() -> int:
    start = time.perf_counter()
    methods, solvents = dict(common.METHODS), dict(common.SOLVENTS)
    for name in common.molecule_names():
        out = {}
        for key, solvent in CASES:
            case = f"{key}_{solvent}"
            _, mf = scf.solvated(name, methods[key], solvents[solvent])
            h = nuclear_hessian(mf)
            out[case] = [[float(x) for x in row] for row in h]
            skew = np.abs(h - h.T).max()
            shift = np.abs(h.reshape(len(h), -1, 3).sum(1)).max()
            print(
                f"{name:13s} {case:14s} |H| {np.abs(h).max():.6f} "
                f"skew {skew:.1e} translation {shift:.1e}"
            )
            if (name, case) == ("water", "iefpcm_water"):
                error = np.abs(h - difference(mf)).max()
                print(f"{name:13s} from the difference of its gradient {error:.1e}")
        common.write_json(f"total_hessian/{name}.json", out)
    print(f"total_hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
