#!/usr/bin/env python3
"""The total nuclear gradient of the solvated DF-RHF (#5681): PySCF's
`scf.RHF(mol).density_fit().PCM().nuc_grad_method()`, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/total_gradient/<name>.json`: per case (`<method>_<solvent>`) the
`natoms x 3` rows of `dE/dR`, hartree/bohr, at `scf.py`'s SCF. Nothing
run-dependent is written. From the worktree root:

    uv run --group tools python \\
        experimental/solvation/reference/total_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

import scf


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                _, mf = scf.solvated(name, method, epsilon)
                gradient = mf.nuc_grad_method()
                gradient.auxbasis_response = True
                total = gradient.kernel()
                out[case] = [[float(x) for x in row] for row in total]
                print(f"{name:13s} {case:14s} |g| {np.linalg.norm(total):.8f}")
        common.write_json(f"total_gradient/{name}.json", out)
    print(f"total_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
