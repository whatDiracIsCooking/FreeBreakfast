#!/usr/bin/env python3
"""Write fb-grid's Kohn-Sham goldens (experimental/grid/tests/data/ks*).

For water and formaldehyde (`reference.py`'s geometries) in the tree's
cc-pVDZ, read from `data/basis/cc-pVDZ.json` as `reference.basis_shells`
reads it and handed to PySCF as an explicit basis (never its builtin
cc-pVDZ), every value here is in the **tree's AO order and normalisation**:

- the AO values and their first and second Cartesian derivatives
  (`eval_ao`, `deriv=2`) at `N_POINTS` strided points of the level-1 grid;
- a density matrix D per molecule, the converged RKS/PBE one, with
  trace(D S);
- rho, its gradient and sigma = |grad rho|^2 from that D at those points,
  and for `TAU_MOLECULES` the kinetic-energy density tau there (`eval_rho`'s,
  with its 1/2);
- E_xc and the V_xc matrix (`numint.nr_rks`) at that D for `lda,vwn`
  (Slater + VWN5) and `pbe,pbe` on the SSF grid (`becke_scheme =
  gen_grid.stratmann`, as `reference.py`'s `ssf` golden builds it) at
  levels 1 and 3, with the electron count the grid integrates;
- the xc gradient with the grid response at that D, both functionals at
  level 1 (`grad.rks.get_vxc_full_response`, the `grid_response=True`
  path), under SSF: at PySCF 2.14.0 `grids_response_becke` carries the
  SSF cell function and its derivative (`get_smooth_function_derivative`'s
  `stratmann` branch), so the scheme the energies use is the scheme the
  gradient uses. Per atom: the weight-derivative part and the total xc
  contribution.

**From PySCF's AOs to the tree's.** fb-basis takes the BSE coefficients
over unit-normalised primitives and never renormalises the contraction
(`ShellStamp::primitive_normalized`); PySCF renormalises each contracted
function to unit norm. Both use the same unit-normalised real solid
harmonics, m = -l..l (p as x, y, z), shell by shell in document order, a
general contraction one shell per column. So the tree's AO mu is PySCF's
times one scalar per shell, s = sqrt(c^T S_prim c), the norm of the
un-renormalised contraction: values and derivatives scale by s, D by
1 / (s s^T), V_xc by s s^T. The script checks that conversion against its
own closed-form evaluation of every shell (`closed_form_ao`: fb-basis'
primitive normalisation times `fb_basis::solid_harmonic_block`'s
Schlegel-Frisch harmonics, G-normalised), all ten derivative components,
to `AO_BAR` relative.

**Cutoffs.** PySCF screens in five places, and four are set here to
`TINY`, the smallest value each takes, which no AO value or density on
these grids reaches: the AO value cutoff `grids.cutoff` (default 1e-15),
the density's pair screening `ni.cutoff` (default 1e-13), the AO mask
`get_vxc_full_response` builds (`gen_grid.make_mask`, whose default
cutoff, 1e-15, is bound at definition; wrapped here to pass `TINY`), and
libxc's sigma threshold (`xc_func_set_sigma_threshold`). The grid builds
no AO mask (`non0tab = None`). The fifth, libxc's density threshold (a
point with rho below it contributes nothing), cannot be turned off:
libxc 7.0.0's PBE returns NaN for rho at or below about 1e-27, so it is
`DENS_THRESHOLD`, from the libxc default of 1e-15. Each energy records
the points under it and a bound on the E_xc they drop,
sum_g w_g 2.273 C_x rho_g^(4/3) (Lieb-Oxford over Slater exchange).
`dense_exc_difference` and `dense_vxc_difference` are `nr_rks`' E_xc and
V_xc against dense numpy ones from unscreened AOs on the same points (the
latter relative to V_xc's largest element): the screening PySCF keeps,
measured.

    uv run --group tools python tools/grid/reference_ks.py          # write
    uv run --group tools python tools/grid/reference_ks.py --check  # compare

`--check` regenerates every `ks*` file but `reference_ks_scf.py`'s
`ks_scf*`, `reference_ks_breadth.py`'s `ks_breadth*`,
`reference_ks_response.py`'s `ks_response*`, `reference_ks_excited.py`'s
`ks_excited*` and `grid_ks_cubic_reference`'s `ks_cubic*` into a temporary
directory and compares it with the committed one at 1e-12 relative
(`reference.py`'s comparison). The SCF is not rerun: D is read back from the
committed `ks_<name>_dm.npy`, and in write mode everything is computed from
the D the script has just written and read back, so both modes take one
path.
experimental/grid/tests/data/README.md documents every file.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import sys
import tempfile

import numpy as np
import pyscf
import reference
from pyscf import dft, gto
from pyscf.data import elements
from pyscf.dft import gen_grid, libxc, numint, radi
from pyscf.grad import rks as rks_grad

OUT = reference.OUT
PREFIX = "ks"
MOLECULES = ["water", "formaldehyde"]
FUNCTIONALS = {"lda_vwn": "lda,vwn", "pbe": "pbe,pbe"}
XC_LEVELS = [1, 3]
GRAD_LEVEL = 1
POINT_LEVEL = 1
N_POINTS = 200
TAU_MOLECULES = ["water"]
SCF_LEVEL = 3
SCF_CONV_TOL = 1e-12

# The smallest cutoff each PySCF and libxc screen is set to: positive, and
# below every AO value and density on these grids.
TINY = 1e-300
# libxc's density threshold: three decades above the density at which
# libxc 7.0.0's PBE turns NaN (about 1e-27); LDA is finite to TINY.
DENS_THRESHOLD = 1e-24
# The Lieb-Oxford factor, and Slater's C_x = (3/4)(3/pi)^(1/3): the bound
# |e_xc| <= LIEB_OXFORD C_x rho^(4/3) on what the threshold drops.
LIEB_OXFORD = 2.273
C_X = 0.75 * (3.0 / math.pi) ** (1.0 / 3.0)

# The bar on the closed-form AO check (relative to the larger of the two
# values and the component's largest over the points and the shell), the
# bar on the conversion of trace(D S), and the bar on sum_A dE_xc/dR_A,
# which the full grid response makes zero (absolute, hartree/bohr).
AO_BAR = 1e-13
TRACE_BAR = 1e-10
TRANSLATION_BAR = 1e-10
# The central difference that checks the gradient: its step (bohr) and its
# bar (absolute), the difference's own h^2 error far below it.
FD_STEP = 1e-4
FD_BAR = 1e-7

DERIVATIVES = ["", "x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz"]

LIBXC = ctypes.CDLL(
    str(pathlib.Path(pyscf.__file__).parent / "lib" / "deps" / "lib" / "libxc.so")
)
for _setter in (LIBXC.xc_func_set_dens_threshold, LIBXC.xc_func_set_sigma_threshold):
    _setter.argtypes = [ctypes.c_void_p, ctypes.c_double]


def register_functionals(
    functionals: dict[str, str] = FUNCTIONALS, threshold: float = DENS_THRESHOLD
) -> dict[str, str]:
    """Each functional, re-registered with libxc's density threshold at
    `threshold` and its sigma threshold at TINY; returns name -> the
    custom xc code (lower case: a `dft.RKS` lower-cases its `xc` in places)."""

    def callback(xc, objs, spin):
        for func in objs.values():
            LIBXC.xc_func_set_dens_threshold(func, threshold)
            LIBXC.xc_func_set_sigma_threshold(func, TINY)

    codes = {}
    for name, code in functionals.items():
        custom = f"fb_ks_{name}"
        libxc.register_custom_functional_(custom, code, callback=callback)
        codes[name] = custom
    return codes


# ---- The basis --------------------------------------------------------------


def tree_shells(charges=(1, 6, 8)) -> dict[int, list]:
    document = json.loads(reference.BASIS_JSON.read_text())
    return {z: reference.basis_shells(document, z) for z in charges}


def contraction_norm(l_val: int, exps: np.ndarray, coefs: np.ndarray) -> float:
    """sqrt(c^T S c) over unit-normalised primitives of momentum l."""
    a = np.add.outer(exps, exps)
    s = (2.0 * np.sqrt(np.outer(exps, exps)) / a) ** (l_val + 1.5)
    return float(np.sqrt(coefs @ s @ coefs))


def pyscf_molecule(name: str, shells: dict) -> tuple[gto.Mole, list]:
    """`tree_molecule` of one of `reference.py`'s molecules."""
    return tree_molecule(name, *reference.MOLECULES[name](), shells)


def tree_molecule(
    name: str, z, xyz, shells: dict, spin: int = 0
) -> tuple[gto.Mole, list]:
    """The molecule in the tree's basis, each BSE column its own shell, and
    the tree's shells in AO order: (atom, l, exps, coefs, s, first AO).
    `spin` is N_alpha - N_beta."""
    basis = {
        elements.ELEMENTS[q]: [
            [l_val, *([float(e), float(c)] for e, c in zip(ex, co, strict=True))]
            for l_val, ex, co in shells[q]
        ]
        for q in set(z)
    }
    atoms = [[elements.ELEMENTS[q], tuple(r)] for q, r in zip(z, xyz, strict=True)]
    mol = gto.Mole()
    mol.build(atom=atoms, unit="Bohr", basis=basis, cart=False, spin=spin, verbose=0)
    layout = []
    first = 0
    for atom, q in enumerate(z):
        for l_val, ex, co in shells[q]:
            layout.append((atom, l_val, ex, co, contraction_norm(l_val, ex, co), first))
            first += 2 * l_val + 1
    if first != mol.nao:
        raise SystemExit(f"{name}: the tree has {first} AOs, PySCF {mol.nao}")
    return mol, layout


def ao_scale(layout: list) -> np.ndarray:
    return np.concatenate([np.full(2 * s[1] + 1, s[4]) for s in layout])


# ---- The closed-form AOs ----------------------------------------------------


def cartesian_powers(l_val: int) -> list[tuple[int, int, int]]:
    return [
        (a, b, l_val - a - b)
        for a in range(l_val, -1, -1)
        for b in range(l_val - a, -1, -1)
    ]


def double_factorial_odd(n: int) -> float:
    return float(math.prod(range(n, 0, -2))) if n > 0 else 1.0


def solid_harmonic_block(l_val: int) -> np.ndarray:
    """fb_basis::solid_harmonic_block: (ncart, 2l+1), G-normalised columns."""
    powers = cartesian_powers(l_val)
    block = np.zeros((len(powers), 2 * l_val + 1))
    if l_val <= 1:
        return np.eye(len(powers))
    for col in range(2 * l_val + 1):
        m = col - l_val
        ma = abs(m)
        pre = (1.0 / (2.0**l_val * math.factorial(l_val))) * math.sqrt(
            2.0
            * math.factorial(l_val + ma)
            * math.factorial(l_val - ma)
            / (2.0 if m == 0 else 1.0)
        )
        v0 = 0 if m >= 0 else 1
        for t in range((l_val - ma) // 2 + 1):
            for u in range(t + 1):
                for two_v in range(v0, ma + 1, 2):
                    lx, ly, lz = (
                        2 * t + ma - 2 * u - two_v,
                        2 * u + two_v,
                        l_val - 2 * t - ma,
                    )
                    if min(lx, ly, lz) < 0:
                        continue
                    sign = -1.0 if (t + (two_v - v0) // 2) % 2 else 1.0
                    term = (
                        sign
                        * 0.25**t
                        * math.comb(l_val, t)
                        * math.comb(l_val - t, ma + t)
                        * math.comb(t, u)
                        * math.comb(ma, two_v)
                    )
                    block[powers.index((lx, ly, lz)), col] += pre * term
    for col in range(block.shape[1]):
        g = 0.0
        for i, p in enumerate(powers):
            for j, q in enumerate(powers):
                s = [p[k] + q[k] for k in range(3)]
                if all(x % 2 == 0 for x in s):
                    g += (
                        block[i, col]
                        * block[j, col]
                        * math.prod(double_factorial_odd(x - 1) for x in s)
                    )
        block[:, col] /= math.sqrt(g)
    return block


def axis_factor(t: int, n: int, a: float, x: np.ndarray) -> np.ndarray:
    """d^n/dx^n [x^t exp(-a x^2)] / exp(-a x^2), n = 0, 1, 2."""

    def p(k):
        return x**k if k >= 0 else np.zeros_like(x)

    if n == 0:
        return p(t)
    if n == 1:
        return t * p(t - 1) - 2.0 * a * p(t + 1)
    return (
        t * (t - 1) * p(t - 2) - 2.0 * a * (2 * t + 1) * p(t) + 4.0 * a * a * p(t + 2)
    )


ORDERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
ORDERS += [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]


def closed_form_ao(shell: tuple, center: np.ndarray, points: np.ndarray) -> np.ndarray:
    """One tree shell's AOs and derivatives: (10, points, 2l+1).

    phi_m = sum_k c_k (2a_k/pi)^(3/4) (4a_k)^(l/2) exp(-a_k r^2)
            sum_cart B[cart, m] x^t y^u z^v,
    fb-basis' `primitive_normalized` scale times `SolidHarmonics`' sqrt((2l-1)!!)
    folded together, B `solid_harmonic_block`."""
    _, l_val, exps, coefs, _, _ = shell
    d = points - center
    block = solid_harmonic_block(l_val)
    powers = cartesian_powers(l_val)
    out = np.zeros((10, len(points), 2 * l_val + 1))
    for a, c in zip(exps, coefs, strict=True):
        norm = c * (2.0 * a / math.pi) ** 0.75 * (4.0 * a) ** (l_val / 2.0)
        g = np.exp(-a * np.sum(d * d, axis=1))
        for k, order in enumerate(ORDERS):
            cart = np.stack(
                [
                    math.prod(
                        axis_factor(pw[i], order[i], a, d[:, i]) for i in range(3)
                    )
                    for pw in powers
                ],
                axis=1,
            )
            out[k] += norm * (g[:, None] * cart) @ block
    return out


def check_ao(name: str, mol: gto.Mole, layout: list, ao: np.ndarray, points) -> float:
    """The worst relative difference of the converted AOs from closed form."""
    worst = 0.0
    for shell in layout:
        atom, l_val, first = shell[0], shell[1], shell[5]
        mine = closed_form_ao(shell, mol.atom_coord(atom), points)
        theirs = ao[:, :, first : first + 2 * l_val + 1]
        for k in range(10):
            scale = max(np.abs(mine[k]).max(), np.abs(theirs[k]).max())
            bar = np.maximum(np.maximum(np.abs(mine[k]), np.abs(theirs[k])), scale)
            worst = max(worst, float((np.abs(mine[k] - theirs[k]) / bar).max()))
    if not worst <= AO_BAR:
        raise SystemExit(f"{name}: converted eval_ao is off closed form by {worst!r}")
    return worst


# ---- The grids --------------------------------------------------------------


def ssf_grids(mol: gto.Mole, level: int) -> dft.Grids:
    """PySCF's grid under SSF at `level`, every scheme passed by name, no
    padding, no AO mask, the AO cutoff at TINY."""
    grids = dft.Grids(mol)
    grids.level = level
    grids.radi_method = radi.treutler_ahlrichs
    grids.prune = gen_grid.nwchem_prune
    grids.radii_adjust = radi.treutler_atomic_radii_adjust
    grids.atomic_radii = radi.BRAGG_RADII
    grids.becke_scheme = gen_grid.stratmann
    grids.alignment = 0
    grids.cutoff = TINY
    grids.build(with_non0tab=False)
    return grids


def numint_tiny() -> numint.NumInt:
    ni = numint.NumInt()
    ni.cutoff = TINY
    return ni


def strided_points(mol: gto.Mole) -> tuple[np.ndarray, int]:
    """N_POINTS points of the level-1 grid in `reference.molecular_grid`'s
    order (atoms in input order, unsorted), every `stride`-th from the first."""
    coords, _ = reference.molecular_grid(mol, POINT_LEVEL)
    points = np.vstack(coords)
    stride = len(points) // N_POINTS
    return np.ascontiguousarray(points[::stride][:N_POINTS]), stride


# ---- The goldens -------------------------------------------------------------


def converge_dm(mol: gto.Mole, scale: np.ndarray) -> np.ndarray:
    mf = dft.RKS(mol)
    mf.xc = "pbe,pbe"
    mf.grids = ssf_grids(mol, SCF_LEVEL)
    mf.conv_tol = SCF_CONV_TOL
    mf.kernel()
    if not mf.converged:
        raise SystemExit("the RKS/PBE SCF did not converge")
    return mf.make_rdm1() / np.outer(scale, scale)


def make_mask_tiny(mol, coords, **kwargs):
    """`gen_grid.make_mask` with its AO cutoff at TINY."""
    kwargs["cutoff"] = TINY
    return MAKE_MASK(mol, coords, **kwargs)


MAKE_MASK = gen_grid.make_mask


def xc_gradient(mol, level, code, dm, xctype):
    """The weight part and the total xc gradient per atom, (natm, 3) each."""
    grids = ssf_grids(mol, level)
    ni = numint_tiny()
    rks_grad.gen_grid.make_mask = make_mask_tiny
    try:
        excsum, vxc = rks_grad.get_vxc_full_response(ni, mol, grids, code, dm)
    finally:
        rks_grad.gen_grid.make_mask = MAKE_MASK
    total = excsum.copy()
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        total[atom] += 2.0 * np.einsum("xij,ij->x", vxc[:, p0:p1], dm[p0:p1])
    weight = np.zeros((mol.natm, 3))
    deriv = 0 if xctype == "LDA" else 1
    for coords, _, weight1 in rks_grad.grids_response_cc(grids):
        ao = numint.eval_ao(mol, coords, deriv=deriv, cutoff=TINY)
        rho = numint.eval_rho(mol, ao, dm, xctype=xctype)
        exc = ni.eval_xc_eff(code, rho, 1, xctype=xctype)[0]
        rho0 = rho if xctype == "LDA" else rho[0]
        weight += np.einsum("r,r,nxr->nx", exc, rho0, weight1)
    return weight, total


def exc_at(mol, level, code, dm) -> float:
    return numint_tiny().nr_rks(mol, ssf_grids(mol, level), code, dm)[1]


def finite_difference(mol, level, code, dm, atom, axis) -> float:
    """dE_xc/dR at fixed D (over PySCF's AOs, which move with the atom)."""
    out = []
    for sign in (1.0, -1.0):
        coords = mol.atom_coords().copy()
        coords[atom, axis] += sign * FD_STEP
        moved = mol.set_geom_(coords, unit="Bohr", inplace=False)
        out.append(exc_at(moved, level, code, dm))
    return (out[0] - out[1]) / (2.0 * FD_STEP)


def write_molecule(out: pathlib.Path, name: str, shells, codes, dm_dir) -> dict:
    mol, layout = pyscf_molecule(name, shells)
    scale = ao_scale(layout)
    z = [int(q) for q in mol.atom_charges()]
    xyz = mol.atom_coords()

    dm_file = f"{PREFIX}_{name}_dm.npy"
    if dm_dir is None:
        np.save(out / dm_file, converge_dm(mol, scale))
        dm_tree = np.load(out / dm_file)
    else:
        dm_tree = np.load(dm_dir / dm_file)
        np.save(out / dm_file, dm_tree)
    dm = dm_tree * np.outer(scale, scale)  # over PySCF's AOs
    s_tree = mol.intor("int1e_ovlp") * np.outer(scale, scale)
    trace = float(np.einsum("ij,ji->", dm_tree, s_tree))
    if abs(trace - sum(z)) > TRACE_BAR:
        raise SystemExit(f"{name}: trace(D S) = {trace!r}")

    points, stride = strided_points(mol)
    ao = numint.eval_ao(mol, points, deriv=2, cutoff=TINY) * scale
    ao_worst = check_ao(name, mol, layout, ao, points)
    rho = numint.eval_rho(mol, ao[:4] / scale, dm, xctype="GGA")
    sigma = np.sum(rho[1:4] ** 2, axis=0)
    rho_table = np.vstack([rho, sigma]).T
    files = {
        "points": (f"{PREFIX}_{name}_points.npy", points),
        "ao": (f"{PREFIX}_{name}_ao.npy", np.ascontiguousarray(ao)),
        "rho": (f"{PREFIX}_{name}_rho.npy", rho_table),
    }
    tau_row = {}
    if name in TAU_MOLECULES:
        # Rows rho, its gradient, tau: no Laplacian.
        rows = numint.eval_rho(mol, ao[:4] / scale, dm, xctype="MGGA", with_lapl=False)
        tau = rows[4]
        files["tau"] = (f"{PREFIX}_{name}_tau.npy", tau)
        tau_row = {"tau_file": files["tau"][0], "tau_shape": list(tau.shape)}

    energies = []
    for fname, code in codes.items():
        for level in XC_LEVELS:
            grids = ssf_grids(mol, level)
            nelec, exc, vxc = numint_tiny().nr_rks(mol, grids, code, dm)
            v_tree = vxc * np.outer(scale, scale)
            # The dense check: unscreened AOs, rho and V by numpy.
            xctype = libxc.xc_type(code)
            deriv = 0 if xctype == "LDA" else 1
            aog = numint.eval_ao(mol, grids.coords, deriv=deriv, cutoff=TINY)
            r = numint.eval_rho(mol, aog, dm, xctype=xctype)
            e, v = numint_tiny().eval_xc_eff(code, r, 1, xctype=xctype)[:2]
            r0 = r if xctype == "LDA" else r[0]
            dense = float(np.dot(grids.weights * e, r0))
            wv = grids.weights * v
            if xctype == "LDA":
                half = aog * (0.5 * wv[0])[:, None]
                ao0 = aog
            else:
                half = aog[0] * (0.5 * wv[0])[:, None]
                half += np.einsum("xgi,xg->gi", aog[1:4], wv[1:4])
                ao0 = aog[0]
            v_dense = ao0.T @ half
            v_dense += v_dense.T
            v_dense_diff = float(np.abs(v_dense - vxc).max() / np.abs(vxc).max())
            below = r0 < DENS_THRESHOLD
            dropped = LIEB_OXFORD * C_X * grids.weights[below] @ r0[below] ** (4 / 3)
            file = f"{PREFIX}_{name}_vxc_{fname}_level{level}.npy"
            files[f"vxc_{fname}_{level}"] = (file, v_tree)
            energies.append(
                {
                    "functional": fname,
                    "xc_code": FUNCTIONALS[fname],
                    "level": level,
                    "n_points": int(grids.weights.size),
                    "electrons": float(nelec),
                    "exc": float(exc),
                    "dense_exc_difference": dense - float(exc),
                    "dense_vxc_difference": v_dense_diff,
                    "below_threshold_points": int(below.sum()),
                    "below_threshold_bound": float(dropped),
                    "file": file,
                    "shape": list(v_tree.shape),
                }
            )

    gradients = []
    for fname, code in codes.items():
        xctype = libxc.xc_type(code)
        weight, total = xc_gradient(mol, GRAD_LEVEL, code, dm, xctype)
        translation = float(np.abs(total.sum(axis=0)).max())
        if not translation <= TRANSLATION_BAR:
            raise SystemExit(f"{name} {fname}: sum_A dE/dR_A = {translation!r}")
        atom, axis = 0, 2
        fd = finite_difference(mol, GRAD_LEVEL, code, dm, atom, axis)
        fd_error = fd - float(total[atom, axis])
        if not abs(fd_error) <= FD_BAR:
            raise SystemExit(f"{name} {fname}: central difference off by {fd_error!r}")
        table = np.hstack([weight, total])
        file = f"{PREFIX}_{name}_grad_{fname}.npy"
        files[f"grad_{fname}"] = (file, table)
        gradients.append(
            {
                "functional": fname,
                "xc_code": FUNCTIONALS[fname],
                "level": GRAD_LEVEL,
                "file": file,
                "shape": list(table.shape),
                "translation": translation,
                "fd_atom": atom,
                "fd_axis": axis,
                "fd_error": fd_error,
            }
        )

    for file, array in files.values():
        np.save(out / file, array)
    return {
        "name": name,
        **reference.geometry(z, xyz),
        "nao": int(mol.nao),
        "shells": [
            {"atom": s[0], "l": s[1], "first_ao": s[5], "norm": s[4]} for s in layout
        ],
        "trace_ds": trace,
        "dm_file": dm_file,
        "dm_shape": list(dm_tree.shape),
        "points_file": files["points"][0],
        "points_shape": list(points.shape),
        "point_stride": stride,
        "ao_file": files["ao"][0],
        "ao_shape": list(ao.shape),
        "ao_closed_form_worst": ao_worst,
        "rho_file": files["rho"][0],
        "rho_shape": list(rho_table.shape),
        **tau_row,
        "energies": energies,
        "gradients": gradients,
    }


def write_all(out: pathlib.Path, dm_dir: pathlib.Path | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shells = tree_shells()
    codes = register_functionals()
    cases = [write_molecule(out, name, shells, codes, dm_dir) for name in MOLECULES]
    reference.write_json(
        out / f"{PREFIX}.json",
        {
            "pyscf_version": pyscf.__version__,
            "libxc_version": libxc.libxc_version(),
            "basis_file": "data/basis/cc-pVDZ.json",
            "becke_scheme": "gen_grid.stratmann",
            "gradient_scheme": "gen_grid.stratmann",
            "point_level": POINT_LEVEL,
            "xc_levels": XC_LEVELS,
            "grad_level": GRAD_LEVEL,
            "scf": {"xc_code": "pbe,pbe", "level": SCF_LEVEL, "conv_tol": SCF_CONV_TOL},
            "functionals": FUNCTIONALS,
            "derivatives": DERIVATIVES,
            "rho_columns": ["rho", "drho_dx", "drho_dy", "drho_dz", "sigma"],
            "grad_columns": [
                "weight_x",
                "weight_y",
                "weight_z",
                "xc_x",
                "xc_y",
                "xc_z",
            ],
            "cutoffs": {
                "grids.cutoff": TINY,
                "ni.cutoff": TINY,
                "non0tab": None,
                "make_mask_cutoff": TINY,
                "libxc_density_threshold": DENS_THRESHOLD,
                "libxc_sigma_threshold": TINY,
                "lieb_oxford": LIEB_OXFORD,
            },
            "bars": {
                "ao": AO_BAR,
                "trace_ds": TRACE_BAR,
                "translation": TRANSLATION_BAR,
                "fd_step": FD_STEP,
                "fd": FD_BAR,
            },
            "cases": cases,
        },
    )


# ---- --check -----------------------------------------------------------------


def check() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh, OUT)
        wanted = {p.name for p in fresh.iterdir()}
        # Those generators' files are not compared here.
        have = {p.name for p in OUT.iterdir() if p.name.startswith(PREFIX)}
        others = ("ks_scf", "ks_breadth", "ks_response", "ks_excited", "ks_cubic")
        have = {n for n in have if not n.startswith(others)}
        diffs = [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a = json.loads((fresh / name).read_text())
                b = json.loads((OUT / name).read_text())
                diffs += reference.same_json(a, b, name)
            else:
                a, b = np.load(fresh / name), np.load(OUT / name)
                diffs += reference.same_npy(a, b, name)
    for d in diffs:
        print(d)
    print(f"{len(wanted)} files, {len(diffs)} difference(s)")
    return 1 if diffs else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory from the committed D and compare",
    )
    args = parser.parse_args()
    if args.check:
        return check()
    write_all(OUT, None)
    print(f"wrote the {PREFIX}* files in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
