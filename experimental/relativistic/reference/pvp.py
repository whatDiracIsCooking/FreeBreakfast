#!/usr/bin/env python3
"""The pVp references (#5448): PySCF's `int1e_pnucp` and `int1e_pnucxp`.

Writes, under `data/pvp/`, for water, H2S, HBr and formaldehyde in cc-pVDZ
contracted and uncontracted, in the tree's AO order and normalization:

- `<name>_<contraction>_pvp.npy`: `int1e_pnucp`, `Σ_a <∂_a μ| V |∂_a ν>`, n × n;
- `<name>_<contraction>_pvxp_{x,y,z}.npy`: the three components of
  `int1e_pnucxp`, `<∇μ| V ×∇ν>`, each n × n,

which `tests/pvp.rs` holds `fb_relativistic::pvp`'s folds of its nine
matrices to. On each it first settles PySCF's convention against the nine
components themselves, `int1e_ipnucip` (`G_ab = <∂_a μ| V |∂_b ν>`, at
`3 a + b`): `pnucp = G_xx + G_yy + G_zz` and `pnucxp_x = G_yz - G_zy`
and cyclic, no factor of i and no sign (`notes/pvp.md`), and stops if
either does not hold to rounding.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/pvp.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

MOLECULES = ("water", "h2s", "hbr", "formaldehyde")

# (pV×p)_x = G_yz - G_zy, and cyclic.
CROSS = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}

# The convention check's bar, of each matrix's largest element: PySCF's
# own rounding, the two routes being different libcint integrals.
CONVENTION_BAR = 1e-12


def convention(mol, pvp: np.ndarray, pvxp: np.ndarray) -> float:
    """The largest relative difference between PySCF's folded operators and
    the folds of its nine components; raises past `CONVENTION_BAR`."""
    g = mol.intor("int1e_ipnucip", comp=9).reshape(3, 3, mol.nao, mol.nao)
    worst = abs(pvp - np.einsum("aaij->ij", g)).max() / abs(pvp).max()
    for c, (a, b) in enumerate(CROSS.values()):
        d = g[a, b] - g[b, a]
        worst = max(worst, abs(pvxp[c] - d).max() / abs(pvxp[c]).max())
    if worst > CONVENTION_BAR:
        raise RuntimeError(f"PySCF's convention is not the folds': {worst:e}")
    return float(worst)


def main() -> int:
    start = time.perf_counter()
    for name in MOLECULES:
        for contraction in common.CONTRACTIONS:
            tree = common.mole(name, contraction)
            pvp = tree.mol.intor("int1e_pnucp")
            pvxp = tree.mol.intor("int1e_pnucxp", comp=3)
            worst = convention(tree.mol, pvp, pvxp)
            stem = f"pvp/{name}_{contraction}"
            common.save(f"{stem}_pvp", tree.to_tree(pvp))
            for c, axis in enumerate(CROSS):
                common.save(f"{stem}_pvxp_{axis}", tree.to_tree(pvxp[c]))
            print(f"{name:13s} {contraction:12s} nao {tree.nao:3d}  folds {worst:.1e}")
    print(f"pvp.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
