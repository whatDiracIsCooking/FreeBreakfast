#!/usr/bin/env python3
"""The static polarizability of the solvated DF-RKS (#6407), IEF-PCM in
water.

Writes `data/ks_response/<name>.json`: per functional the 3 x 3
polarizability, atomic units, at `ks.py`'s converged SCF, with the solvent's
response at the static dielectric constant (`static`,
`equilibrium_solvation = True`) and at PySCF's optical one, 1.78 (`optical`),
the cavity's equations rebuilt there as `_for_tdscf` does. The equations and
their dense solve are `response.py`'s.

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/ks_response.py
"""

from __future__ import annotations

import sys
import time

import common
import ks
from response import polarizability

OPTICAL = 1.78


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for functional in ks.FUNCTIONALS:
            mf = ks.solvated(name, functional, "IEF-PCM")
            mf.with_solvent.equilibrium_solvation = True
            out[functional] = {}
            for key, epsilon in [("static", ks.WATER), ("optical", OPTICAL)]:
                mf.with_solvent.reset()
                mf.with_solvent.eps = epsilon
                mf.with_solvent.build()
                alpha, residual = polarizability(mf)
                out[functional][key] = [[float(x) for x in row] for row in alpha]
                print(
                    f"{name:13s} {functional:8s} {key:8s} mean "
                    f"{alpha.trace() / 3:.6f}  res {residual:.1e}",
                    flush=True,
                )
        common.write_json(f"ks_response/{name}.json", out)
    print(f"ks_response.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
