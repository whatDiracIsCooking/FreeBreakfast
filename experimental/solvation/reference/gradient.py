#!/usr/bin/env python3
"""The solvent term of the nuclear gradient (#5673):
`pyscf.solvent.pcm.PCM.grad` (`grad_qv + grad_nuc + grad_solver`) at each
case's converged solvated density, `scf.py`'s `data/scf/<name>_<case>_d.npy`.

Writes `data/gradient/<name>.json`: per case the `natoms x 3` rows,
hartree/bohr. Nothing run-dependent is written. From the worktree root,
after `scf.py`:

    uv run --group tools python experimental/solvation/reference/gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                d = np.load(common.DATA / f"scf/{name}_{case}_d.npy")
                model = common.pcm(tree.mol, method, epsilon)
                gradient = model.grad(tree.density_to_pyscf(d))
                out[case] = [[float(x) for x in row] for row in gradient]
                print(f"{name:13s} {case:14s} |g| {np.linalg.norm(gradient):.8f}")
        common.write_json(f"gradient/{name}.json", out)
    print(f"gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
