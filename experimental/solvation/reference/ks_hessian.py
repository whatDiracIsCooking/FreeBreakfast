#!/usr/bin/env python3
"""The nuclear Hessian of the solvated DF-RKS with the grid held (#6411):
PySCF's analytic one, IEF-PCM in water.

`pyscf.hessian.rks` leaves the semilocal grid's response out (the grid
crate's `reference_ks_response.py` says where), so this is the reference of
`GridResponse::Fixed` alone, the cavity's response and the fitting set's in
it. The coupled-perturbed solver is that generator's, restarted on its true
residual.

Writes `data/ks_hessian/<name>.json`: per functional (`pbe`, `b3lyp`) the
`3 natoms x 3 natoms` rows, hartree/bohr^2, the coordinate `3 A + k`, at
`ks.py`'s SCF. Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/ks_hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import ks
import numpy as np
import reference_ks_response

FUNCTIONALS = ["pbe", "b3lyp"]


def main() -> int:
    start = time.perf_counter()
    reference_ks_response.start()
    for name in common.molecule_names():
        out = {}
        for functional in FUNCTIONALS:
            method = ks.solvated(name, functional, "IEF-PCM").Hessian()
            assert method.auxbasis_response == 2 and not method.grid_response
            method.max_cycle = 200
            n = 3 * method.mol.natm
            h = np.asarray(method.kernel()).transpose(0, 2, 1, 3).reshape(n, n)
            out[functional] = [[float(x) for x in row] for row in h]
            print(
                f"{name:13s} {functional:6s} |H| {np.abs(h).max():.6f}  "
                f"skew {np.abs(h - h.T).max():.1e}  "
                f"{time.perf_counter() - start:.0f} s",
                flush=True,
            )
        common.write_json(f"ks_hessian/{name}.json", out)
    print(f"ks_hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
