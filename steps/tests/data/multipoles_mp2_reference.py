"""The MP2 record of `tests/device/multipoles_mp2_device.rs`: PySCF's relaxed
DF-MP2 density of water in cc-pVDZ over cc-pVDZ-JKFIT, every electron
correlated, at `mp2_gradient_reference.py`'s skew geometry (the committed
run `runs/h2o_skew_ccpvdz`'s), and its dipole, quadrupole and octupole
about `multipoles_reference.py`'s fixed origin, in that script's form:

    electronic_e = -sum_{mu nu} (D + P)_{mu nu} <mu| (r - O)^e |nu>
    nuclear_e    =  sum_A Z_A (R_A - O)^e
    total_e      =  electronic_e + nuclear_e

D the DF-RHF density and P the relaxed correction, built exactly as
`mp2_gradient_reference.py` builds its `relaxed` array: `DFRMP2` over the
SCF's own fit, its CPHF at `cphf_tol` 1e-12 with the Krylov floor lowered
(`docs/mp2_gradient.md`, "The bars"). The SCF is at `conv_tol` 1e-12 and
`conv_tol_grad` 1e-10. A moment is a trace, so PySCF's normalization gives
the tree's numbers.

**What the test's bar reads**, per component: `vo_norm`, |C^T M C|_vo
(the SCF density's rotation term, as `multipoles.json`'s); `abs_m`,
sum |M_{mu nu}| in the tree's normalization (PySCF's times d_mu d_nu,
`molecule.py`), against which an elementwise bound on the density's error
is first order in the moment; and `abs_sum`, sum |(D + P) M|, the
contraction's rounding. Per case: `f_vo`, the reference's |F_vo|_F, and
`lambda_min`, the orbital Hessian's lowest eigenvalue, the operator the
Z-vector solves with.

**The guards**, asserted before the file is written: P is the committed
`mp2_gradient_h2o_ccpvdz_relaxed.npy` (in the tree's normalization) to
1e-9 of its largest element; the total dipole is `mp2_gradient.json`'s
`dipole.relaxed` (origin-free for a neutral molecule) to 1e-9; and the
quadrupole about O is the one about the coordinate origin carried over by
the shift theorem to 1e-10 of its largest component.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/multipoles_mp2_reference.py
"""

from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib
from pyscf.mp import dfmp2_native

HERE = Path(__file__).resolve().parent
OUT = HERE / "multipoles_mp2.json"
COMMAND = (
    "OMP_NUM_THREADS=4 uv run --frozen --group tools python "
    "steps/tests/data/multipoles_mp2_reference.py"
)
ORDERS = (1, 2, 3)
QUADRUPOLE = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    gradient = module("mp2_gradient_reference", HERE / "mp2_gradient_reference.py")
    multipoles = module("multipoles_reference", HERE / "multipoles_reference.py")
    hessian = module("orbital_hessian_reference", HERE / "orbital_hessian_reference.py")
    norms = module("molecule_reference", HERE / "molecule.py").contraction_norms
    origin = multipoles.ORIGIN
    case = next(c for c in gradient.CASES if c["name"] == "h2o_ccpvdz")
    assert case["frozen"] == 0

    mf, pt = gradient.solve(case, case["atoms"])
    mol = mf.mol
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    _, aux, aux_name = gradient.bases(case)
    native = dfmp2_native.DFRMP2(mf, auxbasis=aux)
    native.verbose = 0
    native.cphf_tol = gradient.CPHF_TOL
    native.kernel()
    assert abs(native.e_corr - pt.e_corr) < 1e-10, "one fit, one energy"
    krylov = lib.krylov
    lib.krylov = functools.partial(krylov, lindep=gradient.KRYLOV_LINDEP)
    try:
        p_mo = native.make_rdm1(relaxed=True, ao_repr=False)
    finally:
        lib.krylov = krylov
    p_mo[:nocc, :nocc] -= 2.0 * np.eye(nocc)
    c = mf.mo_coeff
    p = c @ p_mo @ c.T
    dm = mf.make_rdm1() + p

    orbital, _, _ = gradient.bases(case)
    d = np.array([n for symbol, _ in case["atoms"] for n in norms(orbital[symbol])])
    dd = np.outer(d, d)
    # Guard: P is the relaxed array the MP2 gradient's tests read.
    committed = np.load(HERE / f"mp2_gradient_{case['name']}_relaxed.npy")
    off = np.abs(p / dd - committed).max() / np.abs(committed).max()
    assert off < 1e-9, f"P is mp2_gradient's relaxed array: {off:.1e}"

    f_vo = float(np.linalg.norm(mf.get_grad(c, mf.mo_occ)) / 2)
    lambda_min = float(np.linalg.eigvalsh(hessian.dense_m(mf, nocc, False))[0])
    orders = {}
    for order in ORDERS:
        m = multipoles.moments(mol, dm, origin, order)
        mats = m.pop("matrices")
        m["vo_norm"] = [
            float(np.linalg.norm((c.T @ a @ c)[nocc:, :nocc])) for a in mats
        ]
        m["abs_m"] = [float(np.abs(a * dd).sum()) for a in mats]
        m["abs_sum"] = [float(np.abs(dm * a).sum()) for a in mats]
        orders[str(order)] = m

    # Guard: the dipole is mp2_gradient.json's relaxed one.
    reference = json.loads((HERE / "mp2_gradient.json").read_text())
    relaxed = next(r for r in reference["cases"] if r["name"] == case["name"])
    off = np.abs(np.asarray(orders["1"]["total"]) - relaxed["dipole"]["relaxed"]).max()
    assert off < 1e-9, f"the dipole is mp2_gradient.json's relaxed one: {off:.1e}"
    # Guard: the quadrupole about O is the one about 0, shifted.
    zero = (0.0, 0.0, 0.0)
    mu0 = multipoles.moments(mol, dm, zero, 1)["total"]
    q0 = multipoles.moments(mol, dm, zero, 2)["total"]
    charge = float(mol.atom_charges().sum() - mol.nelectron)
    o = np.asarray(origin)
    shifted = [
        q0[k] - o[a] * mu0[b] - o[b] * mu0[a] + o[a] * o[b] * charge
        for k, (a, b) in enumerate(QUADRUPOLE)
    ]
    q = np.asarray(orders["2"]["total"])
    off = np.abs(q - shifted).max() / np.abs(q).max()
    assert off < 1e-10, f"the quadrupole obeys the shift theorem: {off:.1e}"

    print(
        f"{case['name']}: E {mf.e_tot + pt.e_corr:.12f}, nao {mol.nao}, "
        f"|F_vo| {f_vo:.2e}, lambda_min {lambda_min:.6f}, "
        f"dipole {orders['1']['total']}"
    )
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad 1e-10) "
        "and DFRMP2's relaxed density over the SCF's fit (cphf_tol 1e-12, the Krylov "
        "floor lowered), over this tree's data/basis and data/aux_basis files: the "
        "electronic, nuclear and total multipole moments of D + P through the "
        "octupole about `origin` (bohr), atomic units, raw Cartesian, components "
        "lexicographic; per component the bar's inputs, |C^T M C|_vo, sum |M| in the "
        "tree's normalization and sum |(D + P) M|, with the reference's |F_vo| and the "
        "orbital Hessian's lowest eigenvalue (hartree)",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "origin": list(origin),
        "cases": {
            "h2o_skew_ccpvdz": {
                "reference_case": case["name"],
                "basis": case["basis"],
                "aux_basis": aux_name,
                "nao": int(mol.nao),
                "n_occ": nocc,
                "f_vo": f_vo,
                "lambda_min": lambda_min,
                "orders": orders,
            }
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
