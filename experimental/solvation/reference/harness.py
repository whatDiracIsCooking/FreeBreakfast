#!/usr/bin/env python3
"""The solvents, and each cavity's point count and area (#5665).

Writes, under `data/`:

- `solvents.json`: the solvents every case runs in, `name` and `epsilon`;
- `harness.json`: for each of host_scf's molecules, the kept surface points
  (`points`), the total area in bohr^2 (`area`) and the points under the
  switching function (`switched`) of `pyscf.solvent.pcm.PCM`'s default
  surface.

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/harness.py
"""

from __future__ import annotations

import sys
import time

import common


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
    common.write_json("harness.json", out)
    print(f"harness.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
