#!/usr/bin/env python3
"""The spin-free X2C core Hamiltonians with Gaussian nuclei (#5646):
PySCF's `sfx2c1e` with `mol.nucmod = 'G'`.

Writes, under `data/gaussian_nucleus_x2c/`, for HBr and HI in
x2c-SVPall, in the tree's AO order and normalization
(`common.TreeMole.to_tree`):

- `<case>_h.npy`, contracted and uncontracted: `sfx2c1e`'s `get_hcore`
  (`approx` `1e`), contracted with the default `xuncontract`, uncontracted
  with it off (nothing to contract), which `tests/gaussian_nucleus_x2c.rs`
  holds `x2c::x2c_parts_gaussian` to;
- `<case>_atomic_x_h.npy`, `<case>_dlu_h.npy`, contracted: the
  atom-diagonal decouplings, `approx = 'atom1e'` and `reference/dlu.py`'s
  `dlu_hcore` (R the atoms' own too), under the Gaussian nucleus, which
  the test holds `dlu::dlu_parts_gaussian` to;
- `summary.json`: per molecule, the contracted set's RHF total energies,
  nonrelativistic and X2C, with point and with Gaussian nuclei, the
  relativistic shift `E_X2C − E_NR` under each and its finite-nucleus
  change, and the X2C RHF's lowest (1s) orbital energy under each
  (`notes/gaussian_nucleus.md`; not gated).

Each case first checks that the nuclear model reaches every integral the
X2C reads: the decontracted molecule PySCF builds and each atom it cuts
from it carry `nucmod` Gaussian, and their `int1e_nuc` differs from the
point charge's. Nothing run-dependent is written (the energies rounded to
1e-9 hartree, inside the SCF's convergence), so a rerun regenerates every
file byte for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/gaussian_nucleus_x2c.py
"""

from __future__ import annotations

import sys
import time

import common
import dlu
import numpy as np

MOLECULES = ("hbr", "hi")
BASIS = "x2c-SVPall"


def check_model(mol) -> None:
    """Raise unless the X2C's decontracted molecule and its atoms carry
    the Gaussian nucleus."""
    from pyscf import gto, scf
    from pyscf.x2c import x2c

    xmol, _ = scf.RHF(mol).sfx2c1e().with_x2c.get_xmol(mol)
    pieces = [xmol, *x2c._atoms_in_mole(xmol).values()]
    for piece in pieces:
        if not (piece._atm[:, gto.NUC_MOD_OF] == gto.NUC_GAUSS).all():
            raise RuntimeError("a piece of the X2C lost the Gaussian nucleus")
        point = piece.copy()
        point._atm = piece._atm.copy()
        point._atm[:, gto.NUC_MOD_OF] = gto.NUC_POINT
        if np.array_equal(piece.intor("int1e_nuc"), point.intor("int1e_nuc")):
            raise RuntimeError("int1e_nuc does not see the Gaussian nucleus")


def rhf(mol, x2c: bool) -> tuple[float, float]:
    """The RHF total energy and lowest orbital energy, X2C or not."""
    from pyscf import scf

    mf = scf.RHF(mol)
    if x2c:
        mf = mf.sfx2c1e()
    mf.conv_tol = 1e-11
    energy = float(mf.kernel())
    assert mf.converged
    return round(energy, 9), round(float(mf.mo_energy[0]), 9)


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        entry = {}
        for contraction in common.CONTRACTIONS:
            tree = common.mole(name, contraction, basis=BASIS, nucmod="G")
            mol = tree.mol
            check_model(mol)
            mf = scf.RHF(mol).sfx2c1e()
            if contraction == "uncontracted":
                mf.with_x2c.xuncontract = False
            stem = f"gaussian_nucleus_x2c/{tree.case}"
            common.save(f"{stem}_h", tree.to_tree(mf.get_hcore()))
            entry[f"nao_{contraction}"] = tree.nao
            if contraction != "contracted":
                continue
            atomic = scf.RHF(mol).sfx2c1e()
            atomic.with_x2c.approx = "atom1e"
            common.save(f"{stem}_atomic_x_h", tree.to_tree(atomic.get_hcore()))
            common.save(f"{stem}_dlu_h", tree.to_tree(dlu.dlu_hcore(mol)))
            point = common.mole(name, contraction, basis=BASIS).mol
            for label, m in (("point", point), ("gaussian", mol)):
                e_nr, _ = rhf(m, x2c=False)
                e_x2c, e_1s = rhf(m, x2c=True)
                entry[f"rhf_energy_nonrelativistic_{label}"] = e_nr
                entry[f"rhf_energy_x2c_{label}"] = e_x2c
                entry[f"rhf_shift_{label}"] = round(e_x2c - e_nr, 9)
                entry[f"orbital_energy_1s_x2c_{label}"] = e_1s
            for key in ("rhf_energy_x2c", "rhf_shift", "orbital_energy_1s_x2c"):
                entry[f"{key}_gaussian_minus_point"] = round(
                    entry[f"{key}_gaussian"] - entry[f"{key}_point"], 9
                )
        summary[name] = entry
        seconds = time.perf_counter() - start
        print(
            f"{name}: nao {entry['nao_contracted']}/{entry['nao_uncontracted']}, "
            f"shift {entry['rhf_shift_point']:.6f} -> "
            f"{entry['rhf_shift_gaussian']:.6f} Eh "
            f"({entry['rhf_shift_gaussian_minus_point']:+.6f}), "
            f"1s {entry['orbital_energy_1s_x2c_point']:.6f} -> "
            f"{entry['orbital_energy_1s_x2c_gaussian']:.6f} "
            f"({entry['orbital_energy_1s_x2c_gaussian_minus_point']:+.6f}), "
            f"{seconds:.2f} s",
            flush=True,
        )
    common.write_json("gaussian_nucleus_x2c/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
