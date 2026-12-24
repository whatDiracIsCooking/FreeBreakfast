#!/usr/bin/env python3
"""The second derivative of G at a fixed density (#5916):
`pyscf.solvent.hessian.pcm`'s `analytical_hess_nuc + analytical_hess_qv +
analytical_hess_solver` at each case's converged solvated density,
`scf.py`'s `data/scf/<name>_<case>_d.npy`.

Writes `data/hessian/<name>.json`: per case the `3 natoms x 3 natoms` rows,
hartree/bohr^2, the coordinate `3 A + k`. Nothing run-dependent is written.
From the worktree root, after `scf.py`:

    uv run --group tools python experimental/solvation/reference/hessian.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf.solvent.hessian.pcm import (
    analytical_hess_nuc,
    analytical_hess_qv,
    analytical_hess_solver,
)

PIECES = (analytical_hess_nuc, analytical_hess_qv, analytical_hess_solver)


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        size = 3 * tree.mol.natm
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                d = np.load(common.DATA / f"scf/{name}_{case}_d.npy")
                model = common.pcm(tree.mol, method, epsilon)
                d = tree.density_to_pyscf(d)
                # natm x natm x 3 x 3.
                h = sum(piece(model, d) for piece in PIECES)
                h = h.transpose(0, 2, 1, 3).reshape(size, size)
                out[case] = [[float(x) for x in row] for row in h]
                skew = np.abs(h - h.T).max()
                shift = np.abs(h.reshape(size, -1, 3).sum(1)).max()
                print(
                    f"{name:13s} {case:14s} |h| {np.abs(h).max():.6f} "
                    f"skew {skew:.1e} translation {shift:.1e}"
                )
        common.write_json(f"hessian/{name}.json", out)
    print(f"hessian.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
