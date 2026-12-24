#!/usr/bin/env python3
"""The nuclear gradient of the solvated DF-RKS (#6406): PySCF's, with the
grid's and the fitting set's responses (`grid_response` and
`auxbasis_response`).

Writes `data/ks_gradient/<name>.json`: per case (`<functional>_iefpcm_water`,
and for water `<functional>_cpcm_water`) the `natoms x 3` rows of `dE/dR`,
hartree/bohr, at `ks.py`'s SCF. Nothing run-dependent is written. From the
worktree root:

    uv run --group tools python experimental/solvation/reference/ks_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import ks
import numpy as np


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        methods = [m for m in ks.METHODS if m[0] == "iefpcm" or name == "water"]
        for functional in ks.FUNCTIONALS:
            for key, method in methods:
                gradient = ks.solvated(name, functional, method).nuc_grad_method()
                gradient.grid_response = True
                gradient.auxbasis_response = True
                total = gradient.kernel()
                case = f"{functional}_{key}_water"
                out[case] = [[float(x) for x in row] for row in total]
                print(
                    f"{name:13s} {case:22s} |g| {np.abs(total).max():.8f}  "
                    f"sum {np.abs(total.sum(axis=0)).max():.1e}",
                    flush=True,
                )
        common.write_json(f"ks_gradient/{name}.json", out)
    print(f"ks_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
