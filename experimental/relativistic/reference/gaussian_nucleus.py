#!/usr/bin/env python3
"""The Gaussian-nucleus references (#5636): PySCF's `int1e_nuc`,
`int1e_pnucp` and `int1e_pnucxp` with `mol.nucmod = 'G'`.

Writes, under `data/gaussian_nucleus/`, for HBr and HI in x2c-SVPall
contracted and uncontracted, in the tree's AO order and normalization:

- `<case>_v.npy`: `int1e_nuc`, n × n;
- `<case>_pvp.npy`: `int1e_pnucp`, n × n;
- `<case>_pvxp_{x,y,z}.npy`: the three components of `int1e_pnucxp`;
- `zeta.json`: each element's Visscher–Dyall exponent, PySCF's
  `gto.mole.dyall_nuc_mod`, and the mass number it is from,

which `tests/gaussian_nucleus.rs` holds `fb_relativistic::gaussian_nucleus`
to. On each case it first checks that PySCF's `int1e_pnucxp` honours the
nuclear model: against `-Σ_C Z_C int1e_prinvxp` at each nucleus under
`with_rinv_zeta(ζ_C)`, and that `int1e_pnucp` and `int1e_pnucxp` are the
folds of `int1e_ipnucip` (`notes/pvp.md`), raising past rounding. It prints
the size of the effect, Gaussian against point, on V and p·Vp, overall and
on the heavy atom's largest s-s elements (`notes/gaussian_nucleus.md`).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/gaussian_nucleus.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

MOLECULES = ("hbr", "hi")
BASIS = "x2c-SVPall"

# (pV×p)_x = G_yz - G_zy, and cyclic.
CROSS = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}

# The cross-checks' bar, of each matrix's largest element: PySCF's own
# rounding, the routes being different libcint integrals.
CHECK_BAR = 1e-12


def relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(a - b).max() / abs(b).max())


def checks(mol, pvp: np.ndarray, pvxp: np.ndarray) -> float:
    """The largest relative difference of PySCF's Gaussian-nucleus
    operators from the other routes to them; raises past `CHECK_BAR`."""
    from pyscf import gto

    g = mol.intor("int1e_ipnucip", comp=9).reshape(3, 3, mol.nao, mol.nao)
    worst = relative(pvp, np.einsum("aaij->ij", g))
    for c, (a, b) in enumerate(CROSS.values()):
        worst = max(worst, relative(pvxp[c], g[a, b] - g[b, a]))
    rinv = np.zeros_like(pvxp)
    for atom in range(mol.natm):
        z = mol.atom_charge(atom)
        zeta = gto.mole.dyall_nuc_mod(z)
        with mol.with_rinv_zeta(zeta), mol.with_rinv_at_nucleus(atom):
            rinv -= z * mol.intor("int1e_prinvxp", comp=3)
    worst = max(worst, relative(pvxp, rinv))
    if worst > CHECK_BAR:
        raise RuntimeError(f"PySCF's Gaussian-nucleus routes disagree: {worst:e}")
    return worst


def heavy_ss(tree, matrix: np.ndarray) -> np.ndarray:
    """The heavy atom's s-s block of `matrix` (PySCF's order)."""
    mol = tree.mol
    heavy = max(range(mol.natm), key=mol.atom_charge)
    rows = []
    for b in range(mol.nbas):
        if mol.bas_atom(b) == heavy and mol.bas_angular(b) == 0:
            rows.append(int(mol.ao_loc[b]))
    return matrix[np.ix_(rows, rows)]


def effect(tree, point: np.ndarray, gauss: np.ndarray) -> str:
    """The Gaussian nucleus's change of `point`: of the largest element,
    and on the heavy atom's largest s-s element, absolute and relative."""
    p, g = heavy_ss(tree, point), heavy_ss(tree, gauss)
    k = np.unravel_index(abs(p).argmax(), p.shape)
    return (
        f"overall {relative(gauss, point):.2e}  "
        f"s-s max {p[k]:+.6e} -> {g[k]:+.6e} ({(g[k] - p[k]) / p[k]:+.2e})"
    )


def main() -> int:
    from pyscf import gto

    start = time.perf_counter()
    zetas = {}
    for name in MOLECULES:
        for contraction in common.CONTRACTIONS:
            tree = common.mole(name, contraction, basis=BASIS, nucmod="G")
            point = common.mole(name, contraction, basis=BASIS)
            mol = tree.mol
            for atom in range(mol.natm):
                z = int(mol.atom_charge(atom))
                zetas[mol.atom_pure_symbol(atom)] = {
                    "mass_number": int(gto.mole.elements.ISOTOPE_MAIN[z]),
                    "zeta": gto.mole.dyall_nuc_mod(z),
                }
            v = mol.intor("int1e_nuc")
            pvp = mol.intor("int1e_pnucp")
            pvxp = mol.intor("int1e_pnucxp", comp=3)
            worst = checks(mol, pvp, pvxp)
            stem = f"gaussian_nucleus/{tree.case}"
            common.save(f"{stem}_v", tree.to_tree(v))
            common.save(f"{stem}_pvp", tree.to_tree(pvp))
            for c, axis in enumerate(CROSS):
                common.save(f"{stem}_pvxp_{axis}", tree.to_tree(pvxp[c]))
            print(f"{tree.case:28s} nao {tree.nao:3d}  routes {worst:.1e}")
            print(f"  V    {effect(tree, point.mol.intor('int1e_nuc'), v)}")
            print(f"  p.Vp {effect(tree, point.mol.intor('int1e_pnucp'), pvp)}")
            pxp = point.mol.intor("int1e_pnucxp", comp=3)
            print(f"  pVxp overall {relative(pvxp, pxp):.2e}")
    common.write_json("gaussian_nucleus/zeta.json", zetas)
    print(f"gaussian_nucleus.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
