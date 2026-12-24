#!/usr/bin/env python3
"""The nuclear derivative of the solvent's Fock term (#5918):
`pyscf.solvent.hessian.pcm.analytical_grad_vmat` at each case's converged
solvated density, `scf.py`'s `data/scf/<name>_<case>_d.npy`.

Writes `data/fock_derivative/<name>_<case>.npy`: `nao (nao + 1)/2 x 3 natoms`,
each coordinate's symmetric matrix packed as its lower triangle, the pair
`nu <= mu` at `mu (mu + 1)/2 + nu`, in the tree's AO order and normalization.
Nothing run-dependent is written. From the worktree root, after `scf.py`:

    uv run --group tools python experimental/solvation/reference/fock_derivative.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf.solvent.hessian.pcm import analytical_grad_vmat


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        lower = np.tril_indices(tree.nao)
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                d = np.load(common.DATA / f"scf/{name}_{case}_d.npy")
                model = common.pcm(tree.mol, method, epsilon)
                f = analytical_grad_vmat(model, tree.density_to_pyscf(d))
                f = tree.to_tree(f.reshape(-1, tree.nao, tree.nao))
                skew = np.abs(f - f.transpose(0, 2, 1)).max()
                common.save(
                    f"fock_derivative/{name}_{case}", f[:, lower[0], lower[1]].T
                )
                print(
                    f"{name:13s} {case:14s} |f| {np.abs(f).max():.6f} skew {skew:.1e}"
                )
    print(f"fock_derivative.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
