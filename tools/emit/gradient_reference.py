#!/usr/bin/env python3
"""Write the reference data the DF-RHF gradient's device cases read,
integrals/host/tests/data/gradient.json: fb-integrals-host's
`tests/gradient.rs` (the one-electron terms), fb-integrals'
`tests/gradient_device.rs` (Coulomb and exchange) and fb-steps'
`steps/tests/device/gradient_device.rs` (the total).

Everything runs over this tree's own basis files, `data/basis/*.json` for the
orbitals and `data/aux_basis/*.json` for the fitting sets, handed to PySCF as
explicit shells (not its library's copies), spherical throughout. Every
gradient is n_atom x 3, G[A][k] = dE/dR_Ak in hartree/bohr, atoms in the
order written:

- `df_rhf`: PySCF's DF-RHF gradient (`df.grad.rhf`, auxbasis response on),
  total and each term, for H2O and NH4+ in cc-pVDZ / cc-pVDZ-JKFIT, a
  distorted H2O in the same, H2O in cc-pVTZ / cc-pVTZ-JKFIT and H2O in
  cc-pVDZ / cc-pVDZ-acCD-6-6 (the set `free-breakfast-accd` writes, so
  regenerate this after regenerating it), and a skew ZnH2 in cc-pVTZ /
  cc-pVTZ-acCD-6-6, the first case with g orbitals (on Zn) and aux shells
  at l = 7 and 8 (Zn's in that set).

The C++ tree's file (`cpp-final:test/gtest/data/gradient/gradient.json`) also
held libcint's derivative integrals against fixed matrices, the
integral-direct RHF gradient and two optimized minima; no Rust test reads
them, and this script no longer writes them (the tag's
`cpp-final:tools/emit/gradient_reference.py` does).

Each Coulomb and exchange term is checked here against a fourth-order central
difference of its energy at the fixed density (step 1e-3 bohr), and each
full gradient's terms against PySCF's own total. BLAS and OpenMP are pinned to
one thread, and nothing run-dependent (date, host) is written, so a rerun
regenerates the file byte for byte.

    UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools \\
        tools/emit/gradient_reference.py

writes integrals/host/tests/data/gradient.json. Re-run it to regenerate;
the file is never hand-edited.
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, so every reduction runs in one
# order and the output is reproducible bit for bit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json  # noqa: E402
import pathlib  # noqa: E402

import numpy  # noqa: E402
import pyscf  # noqa: E402
from df_reference import libcint_version  # noqa: E402
from pyscf import df, gto, lib, scf  # noqa: E402
from scf_reference import AMMONIUM, BASES, WATER, pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "integrals" / "host" / "tests" / "data" / "gradient.json"

# Each fitting set's file under data/aux_basis (pyscf_basis reads from
# data/basis, hence the relative path), by this tree's builtin name.
AUX_FILES = {
    "cc-pvdz-jkfit": "../aux_basis/cc-pVDZ-JKFIT.json",
    "cc-pvtz-jkfit": "../aux_basis/cc-pVTZ-JKFIT.json",
    "cc-pvdz-accd-6-6": "../aux_basis/cc-pVDZ-acCD-6-6.json",
    "cc-pvtz-accd-6-6": "../aux_basis/cc-pVTZ-acCD-6-6.json",
}

# Water far from its minimum: one bond stretched to 2.25 bohr, the other
# compressed to 1.67, the angle opened to 115 degrees, in no symmetry plane,
# so no gradient component is near zero. Bohr.
WATER_DISTORTED = [
    ("O", (0.1, -0.05, 0.02)),
    ("H", (2.2, 0.45, -0.6)),
    ("H", (-1.1, 0.5, -1.0)),
]

# ZnH2 bent to 171 degrees, its bonds 2.98 and 2.93 bohr (the minimum's are
# 2.89), Zn off the origin and the molecule on no axis or plane, so no
# gradient component is near zero (the least is 4e-4 hartree/bohr): the
# linear molecule's x and y components, and Zn's whole row, vanish by
# symmetry, and with them the sign of every term in them. Closed shell
# (Zn 3d10 4s2), internally stable. Bohr.
ZINC_HYDRIDE_SKEW = [
    ("Zn", (0.04, -0.06, 0.03)),
    ("H", (0.70, 0.95, 2.76)),
    ("H", (-0.55, -0.62, -2.78)),
]


DF_RHF_CASES = [
    {
        "name": "h2o_ccpvdz",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": 0,
    },
    {
        "name": "nh4_ccpvdz",
        "atoms": AMMONIUM,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": 1,
    },
    {
        "name": "h2o_distorted_ccpvdz",
        "atoms": WATER_DISTORTED,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": 0,
    },
    {
        "name": "h2o_ccpvtz",
        "atoms": WATER,
        "basis": "cc-pvtz",
        "aux_basis": "cc-pvtz-jkfit",
        "charge": 0,
    },
    {
        "name": "h2o_ccpvdz_accd",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-accd-6-6",
        "charge": 0,
    },
    {
        "name": "znh2_ccpvtz_accd",
        "atoms": ZINC_HYDRIDE_SKEW,
        "basis": "cc-pvtz",
        "aux_basis": "cc-pvtz-accd-6-6",
        "charge": 0,
    },
]

# The finite-difference check: fourth-order central difference at this step
# (bohr), and the agreement it must reach, relative to max(1, max |G|).
FD_STEP = 1e-3
FD_TOLERANCE = 1e-7

COMMAND = (
    "UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools "
    "tools/emit/gradient_reference.py"
)


def molecules(case: dict, coords: numpy.ndarray | None = None):
    """The orbital molecule of one case and its fitting molecule (None for
    an orbital-only case), at coords (bohr, n_atom x 3) if given."""
    symbols = [symbol for symbol, _ in case["atoms"]]
    if coords is None:
        coords = numpy.array([coord for _, coord in case["atoms"]])
    mol = gto.M(
        atom=[[s, tuple(r)] for s, r in zip(symbols, coords, strict=True)],
        unit="Bohr",
        basis=pyscf_basis(BASES[case["basis"]], set(symbols)),
        charge=case.get("charge", 0),
        cart=False,
        verbose=0,
    )
    if "aux_basis" not in case:
        return mol, None
    aux = pyscf_basis(AUX_FILES[case["aux_basis"]], set(symbols))
    return mol, df.addons.make_auxmol(mol, aux)


def atoms_out(mol: gto.Mole) -> list[dict]:
    return [
        {
            "symbol": mol.atom_pure_symbol(a),
            "z": int(mol.atom_charge(a)),
            "coord": [float(x) for x in mol.atom_coord(a)],
        }
        for a in range(mol.natm)
    ]


def rows(gradient: numpy.ndarray) -> list[list[float]]:
    return [[float(x) for x in row] for row in gradient]


def bra(m: gto.Mole, ip: numpy.ndarray, matrix: numpy.ndarray) -> numpy.ndarray:
    """sum matrix_m... d/dR of the integral, the derivative on the first index
    only: ip is libcint's ip1 (nabla on that index, -d/dR of its centre), and
    matrix is indexed alike."""
    out = numpy.zeros((m.natm, 3))
    for a, (_, _, p0, p1) in enumerate(m.aoslice_by_atom()):
        out[a] = -numpy.tensordot(ip[:, p0:p1], matrix[p0:p1], axes=matrix.ndim)
    return out


def one_electron(mol: gto.Mole, matrix: numpy.ndarray) -> dict:
    """sum_mn M_mn dX_mn/dR for the overlap, kinetic and nuclear attraction,
    M symmetric, so each derivative on n equals the one on m."""
    potential_operator = numpy.zeros((mol.natm, 3))
    for a in range(mol.natm):
        with mol.with_rinv_at_nucleus(a):
            iprinv = mol.intor("int1e_iprinv")
        # d/dR_A of <m| -Z_A / |r - A| |n> = -Z_A (<nabla m|..|n> + <m|..|nabla n>)
        potential_operator[a] = (
            -2.0 * mol.atom_charge(a) * numpy.einsum("xmn,mn->x", iprinv, matrix)
        )
    potential_functions = 2.0 * bra(mol, mol.intor("int1e_ipnuc"), matrix)
    return {
        "overlap": 2.0 * bra(mol, mol.intor("int1e_ipovlp"), matrix),
        "kinetic": 2.0 * bra(mol, mol.intor("int1e_ipkin"), matrix),
        "potential": {
            "functions": potential_functions,
            "operator": potential_operator,
            "total": potential_functions + potential_operator,
        },
    }


def two_electron(mol: gto.Mole, density: numpy.ndarray) -> dict:
    """dE_J and dE_K, E_J = 1/2 sum D_ab D_cd (ab|cd) and E_K = 1/2 sum D_ab
    D_cd (ac|bd): each derivative on the four functions alike, so 4 x the
    first's, unscreened."""
    ip = mol.intor("int2e_ip1", aosym="s1")
    vj = numpy.einsum("xabcd,cd->xab", ip, density)
    vk = numpy.einsum("xacbd,cd->xab", ip, density)
    return {
        "coulomb": 2.0 * bra(mol, vj, density),
        "exchange": 2.0 * bra(mol, vk, density),
    }


def metric(auxmol: gto.Mole, w: numpy.ndarray) -> numpy.ndarray:
    """sum_PQ W_PQ d(P|Q)/dR, W symmetric."""
    return 2.0 * bra(auxmol, auxmol.intor("int2c2e_ip1"), w)


def three_center(mol: gto.Mole, auxmol: gto.Mole, gamma: numpy.ndarray) -> dict:
    """sum_mnP Gamma_mnP d(mn|P)/dR, Gamma symmetric in m and n: the orbital
    functions' term (int3c2e_ip1, both of them) and the aux one's (ip2)."""
    assert numpy.array_equal(gamma, gamma.transpose(1, 0, 2))
    ip1 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip1_sph", aosym="s1", comp=3)
    ip2 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip2_sph", aosym="s1", comp=3)
    orbital = 2.0 * bra(mol, ip1, gamma)
    aux = bra(auxmol, ip2.transpose(0, 3, 1, 2), gamma.transpose(2, 0, 1))
    return {"orbital": orbital, "aux": aux, "total": orbital + aux}


def df_two_electron(mol: gto.Mole, auxmol: gto.Mole, density: numpy.ndarray):
    """The density-fitted dE_J and dE_K of two_electron's E_J and E_K, at
    fixed density, and those energies.

    With B = (mn|P), M = (P|Q) and X = M^-1 B (P fitted):
      E_J = 1/2 sum D_mn B_mnP X_lsP D_ls: Gamma = D (x) d, W = -1/2 d d^T,
        d = M^-1 B.D;
      E_K = 1/2 sum D_ml D_ns B_mnP X_lsP: Gamma_mnP = sum D_ml X_lsP D_sn,
        W = -1/2 Y, Y_PQ = sum_mn X_mnP Gamma_mnQ;
    each dE = sum Gamma dB + sum W dM.
    """
    b = df.incore.aux_e2(mol, auxmol, "int3c2e_sph", aosym="s1")
    m = auxmol.intor("int2c2e")
    x = numpy.linalg.solve(m, b.reshape(-1, auxmol.nao).T).T.reshape(b.shape)
    d = numpy.einsum("mnP,mn->P", x, density)
    gamma_j = numpy.einsum("mn,P->mnP", density, d)
    gamma_k = numpy.einsum("ml,lsP,sn->mnP", density, x, density, optimize=True)
    gamma_k = 0.5 * (gamma_k + gamma_k.transpose(1, 0, 2))
    y = numpy.einsum("mnP,mnQ->PQ", x, gamma_k, optimize=True)
    gradients = {
        "coulomb": three_center(mol, auxmol, gamma_j)["total"]
        + metric(auxmol, -0.5 * numpy.outer(d, d)),
        "exchange": three_center(mol, auxmol, gamma_k)["total"]
        + metric(auxmol, -0.5 * 0.5 * (y + y.T)),
    }
    energies = {
        "coulomb": 0.5 * numpy.einsum("mnP,mn,P->", b, density, d),
        "exchange": 0.5 * numpy.einsum("mnP,mnP->", b, gamma_k),
    }
    return gradients, energies


def finite_difference(case: dict, energy) -> numpy.ndarray:
    """Fourth-order central difference of energy(mol, auxmol) over every
    nuclear coordinate, the matrices it closes over held fixed."""
    coords = numpy.array([coord for _, coord in case["atoms"]])
    out = numpy.zeros(coords.shape)
    for a in range(coords.shape[0]):
        for k in range(3):
            values = {}
            for s in (-2, -1, 1, 2):
                moved = coords.copy()
                moved[a, k] += s * FD_STEP
                values[s] = energy(*molecules(case, moved))
            out[a, k] = (8.0 * (values[1] - values[-1]) - (values[2] - values[-2])) / (
                12.0 * FD_STEP
            )
    return out


def check_fd(name: str, analytic: numpy.ndarray, case: dict, energy) -> None:
    numeric = finite_difference(case, energy)
    error = numpy.abs(analytic - numeric).max()
    scale = max(1.0, numpy.abs(analytic).max())
    assert error < FD_TOLERANCE * scale, (case["name"], name, error)


def check_translation(name: str, gradient: numpy.ndarray) -> None:
    drift = numpy.abs(gradient.sum(axis=0)).max()
    assert drift < 1e-9 * max(1.0, numpy.abs(gradient).max()), (name, drift)


def converged(mf: scf.hf.SCF, dm0: numpy.ndarray | None = None) -> scf.hf.SCF:
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel(dm0)
    assert mf.converged
    return mf


def df_rhf(mol: gto.Mole, auxmol: gto.Mole, dm0=None) -> scf.hf.SCF:
    """PySCF's converged DF-RHF over exactly auxmol's fitting functions."""
    mf = converged(scf.RHF(mol).density_fit(auxbasis=auxmol._basis), dm0)
    used = mf.with_df.auxmol
    assert numpy.array_equal(used._bas, auxmol._bas)
    assert numpy.array_equal(used._env, auxmol._env)
    return mf


def gradient_case(case: dict, density_fitted: bool) -> dict:
    """One full RHF gradient: PySCF's total, and each term at its density,
    each checked by finite difference at fixed matrices, their sum against the
    total."""
    mol, auxmol = molecules(case)
    mf = df_rhf(mol, auxmol) if density_fitted else converged(scf.RHF(mol))
    mf_grad = mf.nuc_grad_method()
    if density_fitted:
        assert mf_grad.auxbasis_response
    total = mf_grad.kernel()
    density = mf.make_rdm1()
    weighted = mf_grad.make_rdm1e()
    one = one_electron(mol, density)
    if density_fitted:
        two, energies = df_two_electron(mol, auxmol, density)
        check_fd(
            "coulomb",
            two["coulomb"],
            case,
            lambda m, a: df_two_electron(m, a, density)[1]["coulomb"],
        )
        check_fd(
            "exchange",
            two["exchange"],
            case,
            lambda m, a: df_two_electron(m, a, density)[1]["exchange"],
        )
        vj, vk = mf.get_jk(mol, density)
        e_j = 0.5 * numpy.sum(density * vj)
        e_k = 0.5 * numpy.sum(density * vk)
        assert abs(e_j - energies["coulomb"]) < 1e-10 * abs(e_j)
        assert abs(e_k - energies["exchange"]) < 1e-10 * abs(e_k)
    else:
        two = two_electron(mol, density)
    terms = {
        "kinetic": one["kinetic"],
        "potential": one["potential"]["total"],
        "overlap": -one_electron(mol, weighted)["overlap"],
        "coulomb": two["coulomb"],
        "exchange": -0.5 * two["exchange"],
        "nuclear_repulsion": mf_grad.grad_nuc(),
    }
    summed = sum(terms.values())
    assert numpy.abs(summed - total).max() < 1e-9, numpy.abs(summed - total).max()
    for key, value in terms.items():
        check_translation(key, value)
    check_translation("total", total)
    out = {
        "name": case["name"],
        "basis": case["basis"],
        "aux_basis": case.get("aux_basis"),
        "charge": case["charge"],
        "atoms": atoms_out(mol),
        "nao": int(mol.nao),
        "electrons": int(mol.nelectron),
        "energy": float(mf.e_tot),
        "total": rows(total),
        "terms": {key: rows(value) for key, value in terms.items()},
    }
    if density_fitted:
        out["naux"] = int(auxmol.nao)
    return out


def main() -> None:
    lib.num_threads(1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "description": "PySCF/libcint nuclear-gradient references over this "
        "tree's data/basis and data/aux_basis files, spherical. Every "
        "gradient is n_atom x 3 rows, dE/dR in hartree/bohr, in atoms order; "
        "coordinates in bohr, energies in hartree",
        "provenance": {
            "pyscf": pyscf.__version__,
            "libcint": libcint_version(),
            "numpy": numpy.__version__,
            "threads": 1,
            "command": COMMAND,
        },
        "df_rhf": [gradient_case(case, True) for case in DF_RHF_CASES],
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
