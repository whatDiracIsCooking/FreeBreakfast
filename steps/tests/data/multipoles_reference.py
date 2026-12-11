"""The multipole moments of `tests/device/multipoles_device.rs`: PySCF's DF-RHF
of water in cc-pVDZ over cc-pVDZ-JKFIT at the geometry of the committed
run `runs/h2o_ccpvdz` (`runs/h2o_ccpvdz.xyz`), and at its converged
density D the dipole, quadrupole and octupole about the fixed origin
`ORIGIN` (bohr), in atomic units, raw Cartesian, each order's components
in `fb_integrals_host::r_moment::components`' lexicographic order (x, y,
z; xx, xy, xz, yy, yz, zz; xxx, ..., zzz):

    electronic_e = -sum_{mu nu} D_{mu nu} <mu| (r - O)^e |nu>
    nuclear_e    =  sum_A Z_A (R_A - O)^e
    total_e      =  electronic_e + nuclear_e

over PySCF's `int1e_r`, `int1e_rr` and `int1e_rrr` at the common origin O.
The traceless quadrupole is Buckingham's, (3 Q_ab - delta_ab tr Q) / 2 of
the total. Each moment is a trace of D with a matrix, so it is invariant
under the AO normalization, and PySCF's own (which renormalizes every
contraction, `molecule.py`) gives the same numbers as the tree's.

**What the test's bar reads.** The moments are first order in the
density's error. For a closed shell an orbital rotation kappa_ai moves
the MO-basis density by 2 kappa_ai in each of the (a, i) and (i, a)
blocks, so a moment moves by 4 sum_ai kappa_ai M'_ai, M' = C^T M C, at
most 4 |kappa| |M'_vo|_F. A converged SCF's rotation away from the exact
solution is kappa = M_H^-1 F_vo, M_H the real singlet orbital Hessian
A + B (the stability check's M; the RHF Hessian is 4 M_H against the
gradient 4 F_vo), so |kappa| <= |F_vo|_F / lambda_min. Each case records
`lambda_min`, M_H's lowest eigenvalue dense (`orbital_hessian_reference.py`'s
`dense_m`); `f_vo`, the reference's own |F_vo|_F (PySCF's gradient is
2 F_vo); and per component `vo_norm`, |M'_vo|_F, and `abs_sum`,
sum |D_{mu nu} M_{mu nu}|, the scale of the contraction's rounding.

**The guards**, asserted before the file is written: the total dipole is
PySCF's `dip_moment` (origin-free for a neutral molecule) to 1e-10, and
the quadrupole about O is the one about the coordinate origin carried
over by the shift theorem, Q_ab(O) = Q_ab(0) - O_a mu_b(0) - O_b mu_a(0)
+ O_a O_b q, q the total charge, to 1e-10 of its largest component.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/multipoles_reference.py

Both sets are the BSE JSON documents the binary compiles in, read through
`molecule.py`. The SCF is at `conv_tol` 1e-12 and `conv_tol_grad` 1e-10.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib, scf

HERE = Path(__file__).resolve().parent
MOLECULE = HERE / "molecule.py"
ORBITAL_HESSIAN = HERE / "orbital_hessian_reference.py"
OUT = HERE / "multipoles.json"
COMMAND = (
    "OMP_NUM_THREADS=4 uv run --frozen --group tools python "
    "steps/tests/data/multipoles_reference.py"
)
# A fixed origin off every symmetry element of the molecule, so no
# component vanishes by symmetry about it, bohr.
ORIGIN = (0.3, -0.2, 0.5)
ORDERS = (1, 2, 3)
INTEGRALS = {1: "int1e_r", 2: "int1e_rr", 3: "int1e_rrr"}


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def components(order: int) -> list[tuple[int, int, int]]:
    """The powers (e_x, e_y, e_z) of total degree `order`, lexicographic:
    `fb_integrals_host::r_moment::components`."""
    return [
        (x, y, order - x - y)
        for x in range(order, -1, -1)
        for y in range(order - x, -1, -1)
    ]


def label(power: tuple[int, int, int]) -> str:
    """`[1, 1, 0]` as `"xy"`."""
    return "".join(axis * n for axis, n in zip("xyz", power, strict=True))


def matrices(mol, origin, order: int) -> list[np.ndarray]:
    """<mu| (r - O)^e |nu> for each power e of `components(order)`, from
    PySCF's Cartesian tensor of `order` axes."""
    with mol.with_common_orig(origin):
        tensor = mol.intor(INTEGRALS[order]).reshape((3,) * order + (mol.nao, mol.nao))
    out = []
    for power in components(order):
        axes = tuple(k for k in range(3) for _ in range(power[k]))
        out.append(tensor[axes])
    return out


def nuclear(mol, origin, power) -> float:
    """sum_A Z_A (R_A - O)^e."""
    r = mol.atom_coords() - np.asarray(origin)
    return float(np.sum(mol.atom_charges() * np.prod(r ** np.asarray(power), axis=1)))


def moments(mol, dm, origin, order: int) -> dict:
    """The three parts of each component at `order` about `origin`."""
    mats = matrices(mol, origin, order)
    electronic = [-float(np.einsum("ij,ji->", dm, m)) for m in mats]
    nuclear_part = [nuclear(mol, origin, p) for p in components(order)]
    return {
        "components": [label(p) for p in components(order)],
        "electronic": electronic,
        "nuclear": nuclear_part,
        "total": [e + n for e, n in zip(electronic, nuclear_part, strict=True)],
        "matrices": mats,
    }


def case_of(name: str, xyz: Path) -> dict:
    """One molecule's record."""
    ref = module("molecule_reference", MOLECULE)
    hessian = module("orbital_hessian_reference", ORBITAL_HESSIAN)
    basis, aux = "cc-pvdz", "cc-pvdz-jkfit"
    mol, auxmol, _, _ = ref.named(xyz, basis, aux)
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    c = mf.mo_coeff
    nocc = int((mf.mo_occ > 0).sum())
    f_vo = float(np.linalg.norm(mf.get_grad(c, mf.mo_occ)) / 2)
    lambda_min = float(np.linalg.eigvalsh(hessian.dense_m(mf, nocc, False))[0])

    orders = {}
    for order in ORDERS:
        m = moments(mol, dm, ORIGIN, order)
        mats = m.pop("matrices")
        m["vo_norm"] = [
            float(np.linalg.norm((c.T @ a @ c)[nocc:, :nocc])) for a in mats
        ]
        m["abs_sum"] = [float(np.abs(dm * a).sum()) for a in mats]
        orders[str(order)] = m

    # Guard: the dipole is PySCF's own.
    dip = mf.dip_moment(mol, dm, unit="AU", verbose=0)
    off = np.abs(np.asarray(orders["1"]["total"]) - dip).max()
    assert off < 1e-10, f"the dipole is PySCF's dip_moment: {off:.1e}"
    # Guard: the quadrupole about O is the one about 0, shifted.
    zero = (0.0, 0.0, 0.0)
    mu0, q0 = moments(mol, dm, zero, 1)["total"], moments(mol, dm, zero, 2)["total"]
    charge = float(mol.atom_charges().sum() - mol.nelectron)
    o = np.asarray(ORIGIN)
    shifted = []
    for k, (a, b) in enumerate([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]):
        shifted.append(q0[k] - o[a] * mu0[b] - o[b] * mu0[a] + o[a] * o[b] * charge)
    q = np.asarray(orders["2"]["total"])
    off = np.abs(q - shifted).max() / np.abs(q).max()
    assert off < 1e-10, f"the quadrupole obeys the shift theorem: {off:.1e}"

    full = np.zeros((3, 3))
    for k, (a, b) in enumerate([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]):
        full[a, b] = full[b, a] = q[k]
    theta = (3 * full - np.trace(full) * np.eye(3)) / 2
    traceless = [
        float(theta[a, b]) for a, b in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    ]

    print(
        f"{name}: E {mf.e_tot:.12f}, nao {mol.nao}, |F_vo| {f_vo:.2e}, "
        f"lambda_min {lambda_min:.6f}, dipole {orders['1']['total']}"
    )
    return {
        "name": name,
        "xyz": str(xyz.relative_to(HERE)),
        "basis": basis,
        "aux_basis": aux,
        "nao": int(mol.nao),
        "n_occ": nocc,
        "energy": float(mf.e_tot),
        "f_vo": f_vo,
        "lambda_min": lambda_min,
        "orders": orders,
        "traceless_quadrupole": traceless,
    }


def main() -> None:
    cases = [case_of("h2o_ccpvdz", HERE / "runs" / "h2o_ccpvdz.xyz")]
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad 1e-10) "
        "over this tree's data/basis and data/aux_basis files: the electronic, nuclear "
        "and total multipole moments through the octupole about `origin` (bohr), "
        "atomic units, raw Cartesian, components lexicographic; Buckingham's traceless "
        "quadrupole of the total; and per component the bar's inputs, |C^T M C|_vo and "
        "sum |D M|, with the reference's |F_vo| and the orbital Hessian's lowest "
        "eigenvalue (hartree)",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "origin": list(ORIGIN),
        "cases": {c["name"]: c for c in cases},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
