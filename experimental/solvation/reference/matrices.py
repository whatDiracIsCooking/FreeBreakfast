#!/usr/bin/env python3
"""S, D and A, and K and R of each method (#5667): `pyscf.solvent.pcm`'s
`get_D_S` and `PCM.build`.

Writes, under `data/matrices/`, for each of host_scf's molecules:

- at 50 points a sphere, whole: `<name>_s`, `<name>_d` (n x n), and per
  method with a double layer and solvent `<name>_<method>_<solvent>_k`;
  per solvent `<name>_<solvent>_r`, R of IEF-PCM and SS(V)PE alike (C-PCM's
  K is S and its R is -f times the identity);
- at PySCF's 302, where one matrix passes the repository's file limit,
  every matrix's products with one seeded vector x on each side:
  `<name>_302_products`, n rows, the columns x, then `M x` and `M^T x` of S,
  D and each case's K and R in the order `<name>_302.json` lists.

`a` is the surface golden's area column. Nothing run-dependent is written.
From the worktree root:

    uv run --group tools python experimental/solvation/reference/matrices.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    start = time.perf_counter()
    layered = [m for m in common.METHODS if m[0] != "cpcm"]
    for index, name in enumerate(common.molecule_names()):
        mol = common.mole(name).mol
        small = common.pcm(mol, points=50)._intermediates
        common.save(f"matrices/{name}_s", small["S"])
        common.save(f"matrices/{name}_d", small["D"])
        full = common.pcm(mol)._intermediates
        order, matrices = ["s", "d"], [full["S"], full["D"]]
        for solvent, epsilon in common.SOLVENTS:
            for key, method in layered:
                part = common.pcm(mol, method, epsilon, 50)._intermediates
                common.save(f"matrices/{name}_{key}_{solvent}_k", part["K"])
                common.save(f"matrices/{name}_{solvent}_r", part["R"])
            for key, method in common.METHODS:
                part = common.pcm(mol, method, epsilon)._intermediates
                order += [f"{key}_{solvent}_k", f"{key}_{solvent}_r"]
                matrices += [part["K"], part["R"]]
        n = full["S"].shape[0]
        x = np.random.default_rng([5667, index]).uniform(-1.0, 1.0, n)
        columns = [x]
        for m in matrices:
            columns += [m @ x, m.T @ x]
        common.save(f"matrices/{name}_302_products", np.column_stack(columns))
        common.write_json(f"matrices/{name}_302.json", {"order": order})
        print(f"{name:13s} {small['S'].shape[0]} and {n} points")
    print(f"matrices.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
