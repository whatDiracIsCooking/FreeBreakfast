#!/usr/bin/env python3
"""The cavity surface of each molecule (#5666): `pyscf.solvent.pcm`'s
`gen_surface`, through `PCM.build`.

Writes, under `data/surface/`, `<name>_<n>.npy` for each of host_scf's
molecules at n = 302 points a sphere (PySCF's default) and n = 50 (the size
the matrices' whole goldens are at): one row per kept point in PySCF's
order, the columns x, y, z, the three of the normal, F, A, ζ
(`charge_exp`), R and the owning atom's index. Nothing run-dependent is
written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/surface.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        mol = common.mole(name).mol
        for points in (common.SPHERE_POINTS, 50):
            s = common.pcm(mol, points=points).surface
            owners = np.concatenate(
                [np.full(b - a, i) for i, (a, b) in enumerate(s["gslice_by_atom"])]
            )
            common.save(
                f"surface/{name}_{points}",
                np.column_stack(
                    [
                        s["grid_coords"],
                        s["norm_vec"],
                        s["switch_fun"],
                        s["area"],
                        s["charge_exp"],
                        s["R_vdw"],
                        owners,
                    ]
                ),
            )
            print(f"{name:13s} {points:3d}: {owners.size} points")
    print(f"surface.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
