#!/usr/bin/env python3
"""The charges and the solvation free energy at fixed densities (#5669):
`pyscf.solvent.pcm.PCM._get_vind`.

Three densities per molecule: `esp.py`'s two seeded random ones, read back
from `data/esp/`, and the vacuum DF-RHF's, host_scf's committed
`data/rhf/<name>_d.npy`. Writes, under `data/energy/`:

- `<name>_<method>_<solvent>_q`: n x 6, for each density in that order the
  charges `q` and the symmetrized `q_sym`;
- `<name>.json`: each case's three energies, hartree.

Nothing run-dependent is written. From the worktree root, after `esp.py`:

    uv run --group tools python experimental/solvation/reference/energy.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        seeded = np.load(common.DATA / f"esp/{name}_d.npy")
        vacuum = np.load(common.host.DATA / f"rhf/{name}_d.npy")
        densities = [seeded[:, :, 0], seeded[:, :, 1], vacuum]
        energies = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                model = common.pcm(tree.mol, method, epsilon)
                columns, values = [], []
                for d in densities:
                    energy, _ = model._get_vind(tree.density_to_pyscf(d))
                    columns += [
                        model._intermediates["q"],
                        model._intermediates["q_sym"],
                    ]
                    values.append(float(energy))
                case = f"{key}_{solvent}"
                common.save(f"energy/{name}_{case}_q", np.column_stack(columns))
                energies[case] = values
                print(f"{name:13s} {case:14s} G(vacuum RHF) {values[2]:.10f}")
        common.write_json(f"energy/{name}.json", energies)
    print(f"energy.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
