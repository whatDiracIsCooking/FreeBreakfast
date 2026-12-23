#!/usr/bin/env python3
"""The surface potential of a density and the Fock term of surface charges
(#5668): `pyscf.solvent.pcm.PCM`'s `v_grids_n`, `_get_v` and `_get_vmat`.

Writes, under `data/esp/`, for each of host_scf's molecules on PySCF's
default surface (n points), in the tree's AO order and normalization:

- `<name>_d`: two seeded random symmetric densities, `nao x nao x 2`,
  uniform in [-1, 1) and symmetrized, the tree's;
- `<name>_v`: `n x 3`, the nuclei's potential and the total one,
  nuclei minus electrons, of each density;
- `<name>_q`: two seeded random charge vectors, `n x 2`;
- `<name>_f`: their Fock terms, `nao x nao x 2`, PySCF's sign.

`energy.py` reads the densities back. Nothing run-dependent is written.
From the worktree root:

    uv run --group tools python experimental/solvation/reference/esp.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np


def main() -> int:
    start = time.perf_counter()
    for index, name in enumerate(common.molecule_names()):
        tree = common.mole(name)
        model = common.pcm(tree.mol)
        rng = np.random.default_rng([5668, index])
        d = rng.uniform(-1.0, 1.0, (2, tree.nao, tree.nao))
        d = 0.5 * (d + d.transpose(0, 2, 1))
        electrons = model._get_v(tree.density_to_pyscf(d))
        nuclei = model.v_grids_n
        q = rng.uniform(-1.0, 1.0, (2, nuclei.size))
        f = tree.to_tree(model._get_vmat(q))
        common.save(f"esp/{name}_d", d.transpose(1, 2, 0))
        common.save(
            f"esp/{name}_v", np.column_stack([nuclei, *(nuclei - v for v in electrons)])
        )
        common.save(f"esp/{name}_q", q.T)
        common.save(f"esp/{name}_f", f.transpose(1, 2, 0))
        print(f"{name:13s} nao {tree.nao}, {nuclei.size} points")
    print(f"esp.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
