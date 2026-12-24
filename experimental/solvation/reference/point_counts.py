#!/usr/bin/env python3
"""The solvated DF-RHF at 110, 194 and 590 points a sphere (#5907): PySCF's,
as `scf.py`'s at 302.

Writes `data/point_counts/<name>.json` for each of host_scf's molecules: per
case (`<method>_<solvent>_<points>`, C-PCM and IEF-PCM) the total energy,
`G` (`solvation`), the dipole moment (atomic units, about the origin), the
kept points of the surface and PySCF's iterations.

Converged as `scf.py`'s. Nothing run-dependent is written. From the worktree
root:

    uv run --group tools python experimental/solvation/reference/point_counts.py
"""

from __future__ import annotations

import sys
import time

import common

import scf as solvated_scf

# PySCF's `lebedev_order` by its point count.
ORDERS = {110: 17, 194: 23, 590: 41}
METHODS = [case for case in common.METHODS if case[0] in ("cpcm", "iefpcm")]


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for key, method in METHODS:
            for solvent, epsilon in common.SOLVENTS:
                for points, order in ORDERS.items():
                    case = f"{key}_{solvent}_{points}"
                    _, mf = solvated_scf.solvated(name, method, epsilon, order)
                    dipole = mf.dip_moment(unit="AU", verbose=0)
                    out[case] = {
                        "energy": float(mf.e_tot),
                        "solvation": float(mf.scf_summary["e_solvent"]),
                        "dipole": [float(x) for x in dipole],
                        "points": len(mf.with_solvent.surface["grid_coords"]),
                        "cycles": int(mf.cycles),
                    }
                    print(f"{name:13s} {case:20s} E {mf.e_tot:.10f}  {mf.cycles}")
        common.write_json(f"point_counts/{name}.json", out)
    print(f"point_counts.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
