#!/usr/bin/env python3
"""The attenuated integrals under erf(omega r) / r (#6526): PySCF's
`int3c2e` and `int2c2e` inside `with_range_coulomb(omega)`.

Writes, under `data/attenuated/`, for water in cc-pVDZ and cc-pVDZ-JKFIT
and each omega of `OMEGAS` (`w030` is 0.3):

- `water_<w>_eri3.npy`: `(mu nu|P)` in the tree's AO order and
  normalization, packed as `three_center.py` packs the Coulomb one;
- `water_<w>_metric.npy`: `(P|Q)`, the full `naux x naux` matrix.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/attenuated.py
"""

from __future__ import annotations

import sys

import common
from three_center import tensor

# wB97X's and CAM-B3LYP's.
OMEGAS = (0.3, 0.33)
MOLECULE = "water"


def main() -> int:
    tree = common.mole(MOLECULE)
    aux = common.aux_mole(MOLECULE)
    for omega in OMEGAS:
        stem = f"attenuated/{MOLECULE}_w{round(100 * omega):03d}"
        # `int3c2e` over two molecules runs on their sum, whose environment
        # is the first's: its omega.
        with tree.mol.with_range_coulomb(omega):
            common.save(f"{stem}_eri3", tensor(tree, aux))
        with aux.mol.with_range_coulomb(omega):
            common.save(f"{stem}_metric", aux.to_tree(aux.mol.intor("int2c2e")))
        print(f"{MOLECULE} omega {omega}: nao {tree.nao}  naux {aux.nao}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
