#!/usr/bin/env python3
"""The total nuclear gradient of the solvated DF-UHF (#5920): PySCF's
`scf.UHF(mol).density_fit().PCM().nuc_grad_method()`, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/uhf_gradient/<name>.json` for each of host_scf's two open-shell
molecules: per case (`<method>_<solvent>`) the `natoms x 3` rows of `dE/dR`,
hartree/bohr, at `uhf.py`'s SCF. Nothing run-dependent is written. From the
worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/solvation/reference/uhf_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import uhf


def main() -> int:
    start = time.perf_counter()
    for name in common.host.open_shell_names():
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                mf, _ = uhf.solvated(name, method, epsilon)
                gradient = mf.nuc_grad_method()
                gradient.auxbasis_response = True
                total = gradient.kernel()
                out[case] = [[float(x) for x in row] for row in total]
                print(
                    f"{name:10s} {case:14s} |g| {np.linalg.norm(total):.8f}", flush=True
                )
        common.write_json(f"uhf_gradient/{name}.json", out)
    print(f"uhf_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
