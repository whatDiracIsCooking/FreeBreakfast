#!/usr/bin/env python3
"""The picture-changed dipole and field-gradient references (#5650).

Writes, under `data/property/`, for HBr in cc-pVDZ and in x2c-SVPall and
HI in x2c-SVPall, contracted, in the tree's AO order and normalization
(`common.TreeMole.to_tree`):

- `<case>_<way>_dipole_{x,y,z}.npy`: the picture-changed dipole
  `Cᵀ Rᵀ (O + Xᵀ (p·O p) X / 4c²) R C`, `O = (r − O)_c` about
  `pvp_property.ORIGIN`, evaluated in numpy over PySCF's decontracted
  molecule and `C` (`sfx2c1e`'s `get_xmol`, default `xuncontract`), as
  `reference/x2c_soc.py` takes them;
- `<case>_<way>_efg_{xx,xy,xz,yy,yz,zz}.npy`: the same of the field
  gradient `∂_c ∂_d 1/|r − C|` at the halogen (atom 0), delta term
  included, and `<case>_<way>_efg_delta.npy` of `δ(r − C)`;
- `<case>_density_{x2c,nr}.npy`: the RHF density over the molecular X2C
  core Hamiltonian (`scf.RHF(mol).sfx2c1e()`) and the nonrelativistic
  one, carried to the tree so that `Σ D O` is basis-independent
  (`D_tree = D[order, order] / (d_i d_j)`), rounded to 1e-7, inside
  the SCF's orbital-gradient convergence (1e-9);
- `summary.json`: the table of `notes/property.md` evaluated here in numpy
  (the test prints its own beside it), and the largest difference of
  PySCF's own `picture_change` dipole from this file's molecular one.

`<way>` is `x2c` (the molecular `X` of `x2c._x2c1e_xmatrix`, `R` of
`x2c._get_r(S, S + Xᵀ T X / 2c²)`) or `dlu` (`X` atom-diagonal,
`sfx2c1e._atomic_1e_x`, and `R` atom-diagonal, each block the atom's own,
as `reference/dlu.py` builds it).

The integrals over the decontracted molecule are #5644's references'
(`reference/pvp_property.py`): `p·r_c p` the scalar part of
`int1e_sprsp`, the large field gradient by parts from `int1e_ipiprinv`
and `int1e_iprinvip`; the small one the same by parts from
`int1e_ipipprinvp` and `int1e_ipprinvpip`
(`Σ_a <∂_c ∂_d ∂_a μ| 1/r |∂_a ν>` and `Σ_a <∂_c ∂_a μ| 1/r |∂_d ∂_a ν>`),
checked here by its trace, `−4π Σ_a ∂_a μ(C) ∂_a ν(C)`; the delta
integrals are the functions evaluated at `C`.

Every operator file is the same bytes on a rerun. The densities (and
the table over them) are the SCF's, converged to an orbital gradient of
1e-9 and rounded to 1e-7: a rerun can move an element across a rounding
boundary, so their bytes, and the table's last digit, can differ.
From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/property.py
"""

from __future__ import annotations

import sys
import time
from functools import reduce

import common
import numpy as np
import pvp_property

CASES = (("hbr", "cc-pVDZ"), ("hbr", "x2c-SVPall"), ("hi", "x2c-SVPall"))
AXES = "xyz"
PAIRS = pvp_property.PAIRS
ORIGIN = np.array(pvp_property.ORIGIN)

# The small field gradient's trace at the nucleus against the delta
# integral, of the largest diagonal element: libcint's cancellation at a
# tight s pair's own centre (`notes/pvp_property.md`, "The small trace at
# a nucleus").
TRACE_BAR = 1e-7


def decouplings(xmol, c: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`{"x2c": (X, R), "dlu": (X, R)}` over the decontracted molecule."""
    from pyscf.x2c import sfx2c1e, x2c

    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = x2c._x2c1e_xmatrix(t, v, w, s, c)
    r = x2c._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / c**2))
    x_atom = sfx2c1e._atomic_1e_x(xmol)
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
    r_dlu = np.zeros_like(s)
    slices = xmol.offset_nr_by_atom()
    for ia in range(xmol.natm):
        p0, p1 = slices[ia, 2:]
        r_dlu[p0:p1, p0:p1] = r_atom[xmol.atom_symbol(ia)]
    return {"x2c": (x, r), "dlu": (x_atom, r_dlu)}


def operators(xmol, at) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float]:
    """Each operator's `(O, p·O p)` over `xmol`, PySCF's order: `dipole_<c>`
    about `ORIGIN`, `efg_<cd>` at `at`, and `efg_delta`; and the small
    trace check's relative error."""
    n = xmol.nao
    with xmol.with_common_origin(ORIGIN):
        r = xmol.intor("int1e_r", comp=3)
    pvp_r, _ = pvp_property.dipole(xmol)
    large = pvp_property.field_gradient(xmol, at)
    with xmol.with_rinv_origin(at):
        bra = xmol.intor("int1e_ipipprinvp", comp=9).reshape(3, 3, n, n)
        ket = xmol.intor("int1e_ipprinvpip", comp=9).reshape(3, 3, n, n)
    small = bra + bra.transpose(0, 1, 3, 2) + ket + ket.transpose(1, 0, 2, 3)
    values = xmol.eval_gto("GTOval_sph_deriv1", np.array([at]))[:, 0, :]
    large_delta = np.outer(values[0], values[0])
    small_delta = sum(np.outer(values[a], values[a]) for a in (1, 2, 3))
    trace = np.einsum("ccij->ij", small)
    worst = abs(trace + 4 * np.pi * small_delta).max() / max(
        abs(small[c, c]).max() for c in range(3)
    )
    if worst > TRACE_BAR:
        raise RuntimeError(f"the small field gradient's trace is off: {worst:e}")
    out = {f"dipole_{AXES[k]}": (r[k], pvp_r[k]) for k in range(3)}
    for c, d in PAIRS:
        out[f"efg_{AXES[c]}{AXES[d]}"] = (large[c, d], small[c, d])
    out["efg_delta"] = (large_delta, small_delta)
    return out, float(worst)


def picture_changed(o, pop, x, r, contr, c: float) -> np.ndarray:
    """`Cᵀ Rᵀ (O + Xᵀ (p·O p) X / 4c²) R C`."""
    inner = o + reduce(np.dot, (x.T, pop, x)) * (0.25 / c**2)
    return reduce(np.dot, (contr.T, r.T, inner, r, contr))


def density(mol, relativistic: bool) -> np.ndarray:
    from pyscf import scf

    mf = scf.RHF(mol)
    if relativistic:
        mf = mf.sfx2c1e()
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    return mf.make_rdm1()


def tree_density(tree, dm: np.ndarray) -> np.ndarray:
    """`dm` carried so that `Σ D_tree O_tree = Σ D O`, rounded to 1e-7."""
    out = dm[np.ix_(tree.order, tree.order)] / np.outer(tree.norms, tree.norms)
    return np.round(out, 7)


def observables(mol, dm, ops: dict, at) -> dict:
    """The dipole moment (a.u., about `ORIGIN`, nuclei included) and the
    halogen's traceless field gradient's largest principal component
    (a.u., the other nuclei included) of `dm` over the contracted `ops`."""
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    mu = [
        -np.einsum("ij,ji->", dm, ops[f"dipole_{a}"])
        + float(charges @ (coords[:, k] - ORIGIN[k]))
        for k, a in enumerate(AXES)
    ]
    v = np.zeros((3, 3))
    for c, d in PAIRS:
        v[c, d] = v[d, c] = -np.einsum("ij,ji->", dm, ops[f"efg_{AXES[c]}{AXES[d]}"])
    v -= np.eye(3) * np.trace(v) / 3
    for b in range(mol.natm):
        rb = coords[b] - at
        dist = np.linalg.norm(rb)
        if dist > 0:
            v += charges[b] * (3 * np.outer(rb, rb) - dist**2 * np.eye(3)) / dist**5
    eig = np.linalg.eigvalsh(v)
    return {
        "dipole": round(float(np.linalg.norm(mu)), 8),
        "efg_principal": round(float(eig[np.argmax(abs(eig))]), 6),
    }


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param

    c = float(param.LIGHT_SPEED)
    assert c == common.light_speed()
    summary = {}
    for name, basis in CASES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=basis)
        mol = tree.mol
        stem = f"property/{tree.case}"
        helper = scf.RHF(mol).sfx2c1e().with_x2c
        xmol, contr = helper.get_xmol(mol)
        at = mol.atom_coord(0)
        ops, worst_trace = operators(xmol, at)
        contracted = {}
        for way, (x, r) in decouplings(xmol, c).items():
            contracted[way] = {}
            for label, (o, pop) in ops.items():
                m = picture_changed(o, pop, x, r, contr, c)
                assert abs(m - m.T).max() <= 1e-12 * abs(m).max(), label
                contracted[way][label] = m
                common.save(f"{stem}_{way}_{label}", tree.to_tree(m))
        contracted["bare"] = {
            label: contr.T @ o @ contr for label, (o, _) in ops.items()
        }
        # PySCF's own picture change of the dipole, its default (molecular) X.
        own = helper.picture_change(
            (
                np.array([ops[f"dipole_{a}"][0] for a in AXES]),
                np.array([ops[f"dipole_{a}"][1] for a in AXES]) * (0.25 / c**2),
            )
        )
        ours = np.array([contracted["x2c"][f"dipole_{a}"] for a in AXES])
        own_gap = float(abs(own - ours).max() / abs(ours).max())
        # The table over the rounded densities and the tree's operators,
        # as the test reads them.
        dm_x2c = tree_density(tree, density(mol, relativistic=True))
        dm_nr = tree_density(tree, density(mol, relativistic=False))
        common.save(f"{stem}_density_x2c", dm_x2c)
        common.save(f"{stem}_density_nr", dm_nr)
        ops_tree = {
            way: {label: tree.to_tree(m) for label, m in by_label.items()}
            for way, by_label in contracted.items()
        }
        summary[tree.case] = {
            "untransformed": observables(mol, dm_x2c, ops_tree["bare"], at),
            "x2c": observables(mol, dm_x2c, ops_tree["x2c"], at),
            "dlu": observables(mol, dm_x2c, ops_tree["dlu"], at),
            "nonrelativistic": observables(mol, dm_nr, ops_tree["bare"], at),
            "pyscf_picture_change_dipole_relative": float(f"{own_gap:.1e}"),
        }
        print(
            f"{tree.case}: nao {tree.nao}/{xmol.nao}, small trace {worst_trace:.1e}, "
            f"PySCF picture_change {own_gap:.1e}, {summary[tree.case]}, "
            f"{time.perf_counter() - start:.2f} s",
            flush=True,
        )
    common.write_json("property/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
