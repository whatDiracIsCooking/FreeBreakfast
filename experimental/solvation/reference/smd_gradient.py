#!/usr/bin/env python3
"""The total nuclear gradient of the DF-RHF in SMD (#6397): PySCF's
`scf.RHF(mol).density_fit().SMD().nuc_grad_method()`, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/smd_gradient/<name>.json`: per solvent the `natoms x 3` rows of
`dE/dR`, hartree/bohr, `G_CDS`'s among them, at `smd.py`'s SCF. Nothing
run-dependent is written. From the worktree root:

    uv run --group tools python \\
        experimental/solvation/reference/smd_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from smd import SOLVENTS, solvated


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for solvent in SOLVENTS:
            _, mf = solvated(name, solvent)
            gradient = mf.nuc_grad_method()
            gradient.auxbasis_response = True
            total = gradient.kernel()
            out[solvent] = [[float(x) for x in row] for row in total]
            print(f"{name:13s} {solvent:8s} |g| {np.linalg.norm(total):.8f}")
        common.write_json(f"smd_gradient/{name}.json", out)
    print(f"smd_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
