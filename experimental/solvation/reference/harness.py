#!/usr/bin/env python3
"""The solvents, and each cavity's point count and area (#5665).

Writes, under `data/`:

- `solvents.json`: the solvents every case runs in, `name` and `epsilon`;
- `harness.json`: for each of host_scf's molecules, the kept surface points
  (`points`), the total area in bohr^2 (`area`) and the points under the
  switching function (`switched`) of `pyscf.solvent.pcm.PCM`'s default
  surface; and under `at_scale`, for `tests/data/gly5.xyz` and `gly10.xyz`,
  the kept points alone at 110, 194 and 302 a sphere (#5896).

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/harness.py
"""

from __future__ import annotations

import sys
import time

import common
from pyscf import gto
from pyscf.solvent.pcm import PCM, gen_surface, modified_Bondi

GEOMETRIES = common.host.ROOT / "tests" / "data"
LARGE = ("gly5", "gly10")
COUNTS = (110, 194, 302)


def large_mole(name: str):
    """`tests/data/<name>.xyz` at the tree's Bohr radius, in the smallest
    basis: only the surface is read off it."""
    lines = (GEOMETRIES / f"{name}.xyz").read_text().splitlines()[2:]
    atoms = []
    for line in filter(str.strip, lines):
        symbol, *position = line.split()[:4]
        atoms.append(
            (symbol, [float(x) / common.host.ANGSTROM_PER_BOHR for x in position])
        )
    return gto.M(atom=atoms, unit="Bohr", basis="sto-3g", verbose=0)


def kept(name: str) -> dict:
    """The kept points at each count, by `gen_surface` over `PCM`'s own
    radii: `PCM.build` would also form K, gigabytes at gly10."""
    mol = large_mole(name)
    radii = PCM(mol).vdw_scale * modified_Bondi
    return {
        str(n): int(gen_surface(mol, ng=n, rad=radii)["switch_fun"].size)
        for n in COUNTS
    }


def main() -> int:
    start = time.perf_counter()
    common.write_json(
        "solvents.json",
        {"solvents": [{"name": n, "epsilon": e} for n, e in common.SOLVENTS]},
    )
    out = {}
    for name in common.molecule_names():
        surface = common.pcm(common.mole(name).mol).surface
        switching = surface["switch_fun"]
        out[name] = {
            "points": int(switching.size),
            "area": float(surface["area"].sum()),
            "switched": int((switching < 1.0).sum()),
        }
        print(f"{name:13s} {out[name]}")
    out["at_scale"] = {name: kept(name) for name in LARGE}
    print(f"at scale      {out['at_scale']}")
    common.write_json("harness.json", out)
    print(f"harness.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
