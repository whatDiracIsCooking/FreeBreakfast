#!/usr/bin/env python3
"""The atomic spin-free two-electron picture-change correction (#5651).

`ΔG`, the folded spin-free Dirac–Coulomb two-electron Fock matrix minus
the untransformed two-component one, typed from `notes/amf_x2c.md`'s
formulas independently of `src/amf_x2c.rs`: numpy over libcint's
integrals on PySCF's decontracted atom (`sfx2c1e`'s `get_xmol`) and
PySCF's own one-electron `X` (`x2c._x2c1e_xmatrix`) and
`R` (`x2c._get_r`), contracted with PySCF's `contr_coeff`. The integrals,
chemists' notation, each a bra shell pair at a time (`shls_slice`):

- `(μν|λσ)`, `int2e`;
- `G = (∇μ·∇ν|λσ)`, the trace over `a = b` of `int2e_ipvip1` (comp 9);
- `H = (∇μ·∇ν|∇λ·∇σ)`, the trace over `a = b`, `c = d` of
  `int2e_ipvip1ipvip2` (comp 81) (`scalar2e.trace`).

Writes under `data/amf_x2c/`, in the tree's AO order and normalization:

- for O, S, Br (contracted cc-pVDZ, the density the baked SAD stamp
  `data/sad/cc-pVDZ/<Z>.npy`, read as the Rust side reads it) and I
  (contracted x2c-SVPall, which carries no stamp: the density PySCF's
  `atom_hf.AtomSphAverageRHF`, the model the stamps are, rounded to 1e-10
  and written as `<case>_density.npy`): `<case>_delta_g.npy` and
  `<case>_two_component.npy` (`J[D] − ½K[D]`, the bar's scale);
- `summary.json`: per case the largest elements and the time, and the
  not-gated energies of Br⁻ (uncontracted cc-pVDZ) and I⁻ (uncontracted
  x2c-SVPall): the one-electron X2C RHF, that plus `½⟨D, ΔG⟩` at its
  density, and (Br⁻ only) PySCF's four-component Dirac–Coulomb DHF.

Nothing run-dependent is written but the times in the printed lines. From
the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/amf_x2c.py
"""

from __future__ import annotations

import sys
import time
from functools import reduce

import common
import numpy as np
from scalar2e import trace

# (name, basis set, whether the density is the baked stamp).
ATOMS = (
    ("o", "cc-pVDZ", True),
    ("s", "cc-pVDZ", True),
    ("br", "cc-pVDZ", True),
    ("i", "x2c-SVPall", False),
)
# The not-gated energies: the closed-shell anions, and whether PySCF's DHF
# is run. I⁻'s DHF in uncontracted x2c-SVPall converges, from the `minao`,
# `atom` and `1e` guesses alike, near −4658.6 hartree, some 2450 above the
# spin-free X2C RHF in the same set (`notes/amf_x2c.md`): not a usable
# number, so not run.
ANIONS = (("br", "cc-pVDZ", True), ("i", "x2c-SVPall", False))


def decoupling(mol, c: float):
    """PySCF's decontracted atom, its contraction `C` (decontracted rows),
    and the one-electron `X` and `R` over it."""
    from pyscf import scf
    from pyscf.x2c import x2c

    helper = scf.RHF(mol).sfx2c1e().with_x2c
    xmol, contr = helper.get_xmol(mol)
    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = x2c._x2c1e_xmatrix(t, v, w, s, c)
    r = x2c._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / c**2))
    return xmol, contr, x, r


def delta_g(mol, d_pyscf: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """`ΔG` and `J[D] − ½K[D]` over `mol`'s (contracted) AOs, PySCF's order
    and normalization, at the spin-summed density `d_pyscf` over them."""
    xmol, contr, x, r = decoupling(mol, c)
    q = 0.25 / c**2
    d = contr @ d_pyscf @ contr.T
    d_ll = r @ d @ r.T
    d_ls = d_ll @ x.T
    d_ss = x @ d_ll @ x.T
    n, nbas, loc = xmol.nao, xmol.nbas, xmol.ao_loc_nr()
    j_d, k_d, j_ll, k_ll = (np.zeros((n, n)) for _ in range(4))
    j_g, jbra_g, k_ls, j_h, k_h = (np.zeros((n, n)) for _ in range(5))
    for i in range(nbas):
        for jj in range(nbas):
            bra = slice(loc[i], loc[i + 1])
            ket = slice(loc[jj], loc[jj + 1])
            shls = (i, i + 1, jj, jj + 1, 0, nbas, 0, nbas)
            eri = xmol.intor("int2e", shls_slice=shls)
            g = trace("ss_ll", xmol.intor("int2e_ipvip1", comp=9, shls_slice=shls))
            h = trace(
                "ss_ss", xmol.intor("int2e_ipvip1ipvip2", comp=81, shls_slice=shls)
            )
            # J_μν = Σ_λσ (μν|λσ) A_λσ;  K_μσ = Σ_νλ (μν|λσ) A_νλ.
            j_d[bra, ket] += np.einsum("mnls,ls->mn", eri, d)
            k_d[bra] += np.einsum("mnls,nl->ms", eri, d[ket])
            j_ll[bra, ket] += np.einsum("mnls,ls->mn", eri, d_ll)
            k_ll[bra] += np.einsum("mnls,nl->ms", eri, d_ll[ket])
            # The small pair is the bra (μν) of G.
            j_g[bra, ket] += np.einsum("mnls,ls->mn", g, d_ll)
            jbra_g += np.einsum("mnls,mn->ls", g, d_ss[bra, ket])
            # K^LS_μν = Σ_κλ (μκ|∇λ·∇ν) D^LS_κλ, (μκ|∇λ·∇ν) = G[λ, ν, μ, κ].
            k_ls[:, ket] += np.einsum("lnmk,kl->mn", g, d_ls[:, bra])
            j_h[bra, ket] += np.einsum("mnls,ls->mn", h, d_ss)
            k_h[bra] += np.einsum("mnls,nl->ms", h, d_ss[ket])
    f_ll = j_ll + q * jbra_g - 0.5 * k_ll
    f_ss = q * j_g + q * q * j_h - 0.5 * q * q * k_h
    f_ls = -0.5 * q * k_ls
    f_sl = f_ls.T
    folded = r.T @ (f_ll + f_ls @ x + x.T @ f_sl + x.T @ f_ss @ x) @ r
    two = j_d - 0.5 * k_d
    return contr.T @ (folded - two) @ contr, contr.T @ two @ contr


def atomic_density(tree) -> np.ndarray:
    """PySCF's spherically averaged nonrelativistic atomic RHF density
    (fractional occupations), PySCF's order and normalization, rounded."""
    from pyscf.scf import atom_hf

    mf = atom_hf.AtomSphAverageRHF(tree.mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return np.round(mf.make_rdm1(), 10)


def density_to_tree(tree, d: np.ndarray) -> np.ndarray:
    """A density (contravariant on both axes) carried to the tree."""
    out = d[np.ix_(tree.order, tree.order)]
    return out / np.outer(tree.norms, tree.norms)


def density_from_tree(tree, d: np.ndarray) -> np.ndarray:
    inverse = np.argsort(tree.order)
    out = d * np.outer(tree.norms, tree.norms)
    return out[np.ix_(inverse, inverse)]


def anion(name: str, basis: str, c: float, run_dhf: bool) -> dict:
    """The not-gated energies of the closed-shell anion (uncontracted)."""
    from pyscf import scf

    tree = common.mole(name, "uncontracted", basis=basis)
    mol = tree.mol
    mol.charge, mol.spin = -1, 0
    mol.build()
    out = {}
    start = time.perf_counter()
    mf = scf.RHF(mol).sfx2c1e()
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    d = mf.make_rdm1()
    dg, _ = delta_g(mol, d, c)
    correction = 0.5 * float(np.einsum("ij,ij->", d, dg))
    out["x2c_1e_rhf"] = round(float(mf.e_tot), 6)
    out["half_d_delta_g"] = round(correction, 6)
    out["x2c_1e_rhf_plus_half_d_delta_g"] = round(float(mf.e_tot) + correction, 6)
    out["x2c_seconds"] = round(time.perf_counter() - start, 1)
    out["nao"] = int(mol.nao)
    if not run_dhf:
        return out
    start = time.perf_counter()
    dhf = scf.DHF(mol)
    dhf.conv_tol = 1e-9
    dhf.kernel()
    assert dhf.converged
    out["dhf"] = round(float(dhf.e_tot), 6)
    out["dhf_seconds"] = round(time.perf_counter() - start, 1)
    return out


def main() -> int:
    from pyscf.lib import param

    c = common.light_speed()
    assert float(param.LIGHT_SPEED) == c
    summary = {}
    for name, basis, stamped in ATOMS:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=basis)
        if stamped:
            z = int(tree.mol.atom_charge(0))
            d_tree = np.load(common.ROOT / "data" / "sad" / basis / f"{z:03d}.npy")
            d_pyscf = density_from_tree(tree, d_tree)
        else:
            d_pyscf = atomic_density(tree)
            d_tree = density_to_tree(tree, d_pyscf)
            common.save(f"amf_x2c/{tree.case}_density", d_tree)
        dg, two = delta_g(tree.mol, d_pyscf, c)
        dg, two = tree.to_tree(dg), tree.to_tree(two)
        assert np.abs(dg - dg.T).max() <= 1e-12 * np.abs(two).max()
        common.save(f"amf_x2c/{tree.case}_delta_g", dg)
        common.save(f"amf_x2c/{tree.case}_two_component", two)
        seconds = time.perf_counter() - start
        summary[tree.case] = {
            "nao": tree.nao,
            "largest_delta_g": float(f"{np.abs(dg).max():.6e}"),
            "largest_two_component": float(f"{np.abs(two).max():.6e}"),
            "half_d_delta_g": float(f"{0.5 * np.sum(d_tree * dg):.6e}"),
        }
        print(f"{tree.case}: {summary[tree.case]}, {seconds:.1f} s", flush=True)
    for name, basis, run_dhf in ANIONS:
        key = f"{name}_anion_{basis.lower()}_uncontracted"
        summary[key] = anion(name, basis, c, run_dhf)
        print(f"{key}: {summary[key]}", flush=True)
    for value in summary.values():
        value.pop("x2c_seconds", None)
        value.pop("dhf_seconds", None)
    common.write_json("amf_x2c/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
