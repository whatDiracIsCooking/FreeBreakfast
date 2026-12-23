#!/usr/bin/env python3
"""The picture-changed spin-orbit operator's references (#5460).

Writes, under `data/x2c_soc/`, in the tree's AO order and normalization
(`common.TreeMole.to_tree`):

- `<molecule>_h{x,y,z}.npy`, for water, H2S and HBr in contracted cc-pVDZ:
  the unscaled `h^k = Cᵀ Rᵀ Xᵀ (pV×p)_k X R C / 2c²`, evaluated in numpy
  from PySCF's own pieces: the decontracted molecule and `C` of
  `sfx2c1e`'s helper (`get_xmol`, default `xuncontract`), `X` from
  `x2c._x2c1e_xmatrix`, `R` from `x2c._get_r(S, S + Xᵀ T X / 2c²)`, and
  `int1e_pnucxp`. The same formula as `src/x2c_soc.rs`, by decision: it
  proves the plumbing (ordering, contraction, X and R), not the physics;
- `br_mo_4p.npy`: the Br atom's three 4p orbitals (AO rows, tree
  normalization) from a spherically averaged spin-free X2C atomic SCF in
  contracted cc-pVDZ, for the ²P splitting estimate `tests/x2c_soc.rs`
  prints (not gated);
- `summary.json`: the 4p level's energy and occupation, the SCF energy,
  and the ²P splitting estimate `3ζ/2` under Breit–Pauli, X2C and
  X2C + SNSO, evaluated here in numpy, in contracted cc-pVDZ (the test's
  numbers, a cross-check) and in the uncontracted set (the basis's share
  of the gap to experiment; `notes/x2c_soc.md`).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte (the orbitals' phase is fixed and their coefficients rounded to
1e-8). From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/x2c_soc.py
"""

from __future__ import annotations

import sys
import time
from functools import reduce

import common
import numpy as np

MOLECULES = ("water", "h2s", "hbr")


def picture_changed(mol, snso: bool = False) -> np.ndarray:
    """`(3, n, n)`: the operator of `mol`, contracted; `snso` scales each
    decontracted element by Boettger's `1 − √(Q(l) Q(l') / (Z Z'))`
    first (here only for the not-gated ²P numbers)."""
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import x2c

    c = float(param.LIGHT_SPEED)
    helper = scf.RHF(mol).sfx2c1e().with_x2c
    xmol, contr_coeff = helper.get_xmol(mol)
    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = x2c._x2c1e_xmatrix(t, v, w, s, c)
    r = x2c._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / c**2))
    xr = (x @ r).T  # (X R)ᵀ
    g = xmol.intor("int1e_pnucxp")
    h = np.array([xr @ gk @ xr.T for gk in g])
    if snso:
        ell = np.zeros(xmol.nao)
        z = np.zeros(xmol.nao)
        for b in range(xmol.nbas):
            sl = slice(xmol.ao_loc[b], xmol.ao_loc[b + 1])
            ell[sl] = xmol.bas_angular(b)
            z[sl] = xmol.atom_charge(xmol.bas_atom(b))
        q = ell * (ell + 1) * (2 * ell + 1) / 3
        h = h * (1 - np.sqrt(np.outer(q, q) / np.outer(z, z)))
    return np.array([contr_coeff.T @ hk @ contr_coeff for hk in h]) * (0.5 / c**2)


def br_4p(tree) -> tuple[np.ndarray, dict]:
    """The Br atom's three 4p orbitals, tree rows: the highest occupied p
    level of PySCF's spherically averaged atomic SCF
    (`atom_hf.AtomSphAverageRHF`, fractional occupation, one radial
    function for the three m) over the spin-free X2C core Hamiltonian,
    each column one pure m (x, y, z). The coefficients are rounded to
    1e-8, well inside the SCF's convergence, so a rerun writes the same
    bytes."""
    from pyscf import scf
    from pyscf.scf import atom_hf

    mol = tree.mol
    hcore = scf.RHF(mol).sfx2c1e().get_hcore()
    mf = atom_hf.AtomSphAverageRHF(mol)
    mf.get_hcore = lambda *_: hcore
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    p_aos = [
        i
        for b in range(mol.nbas)
        if mol.bas_angular(b) == 1
        for i in range(mol.ao_loc[b], mol.ao_loc[b + 1])
    ]
    s = mol.intor_symmetric("int1e_ovlp")
    occupied_p = [
        k
        for k in range(mol.nao)
        if mf.mo_occ[k] > 0
        and np.abs(mf.mo_coeff[:, k]).max() == np.abs(mf.mo_coeff[p_aos, k]).max()
    ]
    top = max(mf.mo_energy[k] for k in occupied_p)
    picked = [k for k in occupied_p if abs(mf.mo_energy[k] - top) < 1e-8]
    assert len(picked) == 3, picked
    columns = []
    for k in picked:
        c = mf.mo_coeff[:, k].copy()
        assert abs(c @ s @ c - 1) < 1e-10
        if c[np.argmax(np.abs(c))] < 0:
            c = -c
        columns.append(c)
    # Order by the m each column carries (x, y, z), PySCF's p order.
    columns.sort(key=lambda c: int(np.argmax(np.abs(c))) % 3)
    c = np.round(np.array(columns).T, 8)
    c_tree = np.take(c, tree.order, axis=0) / tree.norms[:, None]
    info = {
        "mo_energy": round(float(top), 6),
        "mo_occ": round(float(mf.mo_occ[picked[0]]), 9),
        "scf_energy": round(float(mf.e_tot), 8),
    }
    return c, c_tree, info


def splittings(mol, c: np.ndarray) -> dict:
    """The ²P splitting estimate `3ζ/2` (cm⁻¹) of the 4p orbitals `c`
    (PySCF's AO rows) under each operator, `ζ = √(Σ_k ‖Cᵀ h^k C‖² / 6)`."""
    from pyscf.data.nist import HARTREE2WAVENUMBER
    from pyscf.lib import param

    bp = mol.intor("int1e_pnucxp") * (0.5 / float(param.LIGHT_SPEED) ** 2)
    out = {}
    for label, h in (
        ("breit_pauli", bp),
        ("x2c", picture_changed(mol)),
        ("x2c_snso", picture_changed(mol, snso=True)),
    ):
        zeta = np.sqrt(sum(np.sum((c.T @ hk @ c) ** 2) for hk in h) / 6)
        out[label] = round(float(1.5 * zeta * HARTREE2WAVENUMBER), 2)
    return out


def main() -> int:
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted")
        h = picture_changed(tree.mol)
        for k, axis in enumerate("xyz"):
            hk = tree.to_tree(h[k])
            assert np.abs(hk + hk.T).max() <= 1e-13 * np.abs(hk).max()
            common.save(f"x2c_soc/{name}_h{axis}", hk)
        print(
            f"{name}: nao {tree.nao}, largest |h^k| {np.abs(h).max():.3e}, "
            f"{time.perf_counter() - start:.2f} s",
            flush=True,
        )
    for contraction in common.CONTRACTIONS:
        start = time.perf_counter()
        tree = common.mole("br", contraction)
        c, c_tree, info = br_4p(tree)
        if contraction == "contracted":
            common.save("x2c_soc/br_mo_4p", c_tree)
        info["splitting_cm"] = splittings(tree.mol, c)
        summary[f"br_{contraction}"] = info
        print(
            f"br {contraction}: 4p {info}, {time.perf_counter() - start:.2f} s",
            flush=True,
        )
    common.write_json("x2c_soc/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
