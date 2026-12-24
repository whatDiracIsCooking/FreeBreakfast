#!/usr/bin/env python3
"""The atom-diagonal X2C decouplings' references (#5455).

Writes, under `data/dlu/`, for each of water, H2S and HBr of
`molecules.json` in contracted cc-pVDZ, in the tree's AO order and
normalization (`common.TreeMole.to_tree`):

- `<molecule>_atomic_x_h.npy`: PySCF's spin-free X2C core Hamiltonian with
  `with_x2c.approx = "atom1e"` (`scf.RHF(mol).sfx2c1e()`, default
  `xuncontract`): X block-diagonal by atom, each block the X2C of the
  atom alone (`sfx2c1e._atomic_1e_x`), R from the molecule's S̃ built with
  that X (`x2c._get_hcore_fw`), contracted back by `Cᵀ h C`. This is the
  tree's `Decoupling::AtomicX`, which `tests/dlu.rs` holds to it;
- `<molecule>_dlu_h.npy`: the same with R block-diagonal too, each block
  the atom's own (`x2c._get_r` of the atom's S and S̃), written here with
  PySCF's own helpers since PySCF has no such option: the tree's
  `Decoupling::Dlu`, a second formulation of the same equations;
- `<atom>_x2c-svpall-2c_contracted_{atomic_x,dlu}_h.npy`: the two for Au
  and Tl in x2c-SVPall-2c, whose uncontracted p sets are all but dependent
  (cond(S) of 1e12; #6427);
- `summary.json`: per molecule, `cond(S)` of the uncontracted set (the
  bar's scale), the largest element of each variant's core Hamiltonian
  minus the molecular X2C's (`approx` `1e`), absolute and relative to the
  molecular one's largest element, and the RHF total energies over the
  three core Hamiltonians and each variant's difference from the
  molecular one: the approximation's size (`notes/dlu.md`; not gated).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte (the energies are rounded to 1e-9 hartree, well inside the SCF's
convergence). From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/dlu.py
"""

from __future__ import annotations

import sys
import time
from functools import reduce

import common
import numpy as np

MOLECULES = ("water", "h2s", "hbr")
HEAVY_ATOMS = ("au", "tl")
HEAVY_SET = "x2c-SVPall-2c"


def dlu_hcore(mol) -> np.ndarray:
    """The Dlu core Hamiltonian of `mol`, contracted as `sfx2c1e` does."""
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import sfx2c1e, x2c

    c = float(param.LIGHT_SPEED)
    helper = scf.RHF(mol).sfx2c1e().with_x2c
    xmol, contr_coeff = helper.get_xmol(mol)
    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = sfx2c1e._atomic_1e_x(xmol)
    r_atom = {}
    for symbol, atom in x2c._atoms_in_mole(xmol).items():
        t1 = atom.intor_symmetric("int1e_kin")
        s1 = atom.intor_symmetric("int1e_ovlp")
        v1 = atom.intor_symmetric("int1e_nuc")
        w1 = atom.intor_symmetric("int1e_pnucp")
        x1 = x2c._x2c1e_xmatrix(t1, v1, w1, s1, c)
        r_atom[symbol] = x2c._get_r(
            s1, s1 + reduce(np.dot, (x1.T, t1, x1)) * (0.5 / c**2)
        )
    r = np.zeros_like(s)
    slices = xmol.offset_nr_by_atom()
    for ia in range(xmol.natm):
        p0, p1 = slices[ia, 2:]
        r[p0:p1, p0:p1] = r_atom[xmol.atom_symbol(ia)]
    tx = t @ x
    h_fw = v + tx + tx.T - x.T @ tx + reduce(np.dot, (x.T, w, x)) * (0.25 / c**2)
    h = reduce(np.dot, (r.T, h_fw, r))
    return reduce(np.dot, (contr_coeff.T, h, contr_coeff))


def atomic_x_hcore(mol) -> np.ndarray:
    """PySCF's `approx = 'atom1e'` core Hamiltonian of `mol`."""
    from pyscf import scf

    mf = scf.RHF(mol).sfx2c1e()
    mf.with_x2c.approx = "atom1e"
    return mf.get_hcore()


def rhf_energy(mol, hcore: np.ndarray) -> float:
    from pyscf import scf

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.get_hcore = lambda *_: hcore
    energy = float(mf.kernel())
    assert mf.converged
    return round(energy, 9)


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted")
        mol = tree.mol
        unc = common.mole(name, "uncontracted").mol
        eigenvalues = np.linalg.eigvalsh(unc.intor_symmetric("int1e_ovlp"))
        molecular = scf.RHF(mol).sfx2c1e().get_hcore()
        hcores = {"atomic_x": atomic_x_hcore(mol), "dlu": dlu_hcore(mol)}
        e_x2c = rhf_energy(mol, molecular)
        entry = {
            "cond_s_uncontracted": float(eigenvalues[-1] / eigenvalues[0]),
            "nao_contracted": tree.nao,
            "nao_uncontracted": unc.nao,
            "rhf_energy_x2c": e_x2c,
        }
        for label, h in hcores.items():
            common.save(f"dlu/{name}_{label}_h", tree.to_tree(h))
            # The difference in the tree's normalization, as the tests see it.
            tree_molecular = tree.to_tree(molecular)
            gap = float(np.abs(tree.to_tree(h) - tree_molecular).max())
            energy = rhf_energy(mol, h)
            entry[f"{label}_max_difference"] = gap
            entry[f"{label}_max_difference_relative"] = gap / float(
                np.abs(tree_molecular).max()
            )
            entry[f"rhf_energy_{label}"] = energy
            entry[f"rhf_energy_{label}_minus_x2c"] = round(energy - e_x2c, 9)
        summary[name] = entry
        seconds = time.perf_counter() - start
        print(
            f"{name}: nao {tree.nao}/{unc.nao}, "
            f"atom1e − 1e {entry['atomic_x_max_difference']:.3e} "
            f"({entry['rhf_energy_atomic_x_minus_x2c']:.3e} Eh), "
            f"dlu − 1e {entry['dlu_max_difference']:.3e} "
            f"({entry['rhf_energy_dlu_minus_x2c']:.3e} Eh), {seconds:.2f} s",
            flush=True,
        )
    for name in HEAVY_ATOMS:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", HEAVY_SET)
        for label, hcore in (("atomic_x", atomic_x_hcore), ("dlu", dlu_hcore)):
            common.save(f"dlu/{tree.case}_{label}_h", tree.to_tree(hcore(tree.mol)))
        print(
            f"{name}: nao {tree.nao}, {time.perf_counter() - start:.2f} s", flush=True
        )
    common.write_json("dlu/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
