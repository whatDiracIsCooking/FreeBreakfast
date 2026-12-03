"""PySCF's DF-RHF dipole derivatives and IR intensities, for fb-steps'
`hessian_device` test (`docs/hessian.md`, "Intensities"). A port of
`cpp-final:tools/emit/dipole_derivative_reference.py`'s `rhf` cases onto
this directory's reference helpers.

At PySCF's converged DF-RHF orbitals (`conv_tol` 1e-12, `conv_tol_grad`
1e-10) and its CPHF solved column by column to 1e-12
(`hessian_response_reference.py`'s `column_mo1`, auxbasis response 2), the
dipole derivative about the origin, the electrons' charge -1 and the
nuclei's Z_A, for x = 3 A + k,

    dmu_c/dx = Z_A delta_kc - tr(D mu_c^x) - tr(D^x mu_c),
    D^x      = 2 (C1^x C_o^T + C_o C1^x^T),

C1^x = C U^x PySCF's mo1 (its occupied block -S^x_oo / 2), mu_c^x the
dipole integrals' derivative from libcint's `int1e_irp`. Before it writes,
it checks each case against a central difference of PySCF's own DF-RHF
dipole (h = 1e-3 bohr, each a converged SCF) within 1e-5 e, the
difference's h^2 truncation and the SCF's convergence over 2h, and against
the sum rule (a neutral molecule's dipole does not move under a
translation) within 1e-8 e, the CPHF's tolerance.

Cases, in cc-pVDZ / cc-pVDZ-JKFIT over the BSE documents the binary
compiles in (`molecule.py`):

- `h2o`, `h2co`: `hessian_response_reference.py`'s skew water and skew
  formaldehyde;
- `h2o_minimum`: water at PySCF's DF-RHF minimum, its atoms read from
  `frequencies.json` so the two fixtures share one geometry, for which the
  harmonic frequencies of PySCF's Hessian (`thermo.harmonic_analysis` at
  `COMMON_ISOTOPE_MASSES`, the Hessian `hess_elec` at the same mo1 plus
  `hess_nuc`, symmetrized) and the IR intensities are written too:

      I_q = K |SUM_x L_qx dmu/dx|^2,   K = N_A e^2 / (12 eps_0 c^2 m_u),

  L `harmonic_analysis`'s `norm_mode` (each unit mass-weighted eigenvector
  over sqrt(m_A / Da)), so dmu/dQ is in e / Da^1/2, and K = 974.88 km/mol
  per (e / Da^1/2)^2 from CODATA 2018's values, as
  `fb_core::constants::KM_PER_MOL_PER_E2_DALTON` takes them. (PySCF's own
  `prop.infrared` is in pyscf-properties, not in the `tools` group; this is
  its formula.)

The dipole derivative depends on neither the functions' normalization nor
the orbitals' signs. `dipole_derivative.json` holds, per case, the atoms
(bohr), the sets, the dipole (e bohr), the dipole derivative as 3 n_atom
rows x of three components, its central difference, and for the minimum
the frequencies (cm^-1) and intensities (km/mol). BLAS and OpenMP are
pinned to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    uv run --group tools python steps/tests/data/dipole_derivative_reference.py
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import functools  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.data import elements  # noqa: E402
from pyscf.hessian import thermo  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "dipole_derivative.json"
FD_STEP = 1e-3
FD_TOLERANCE = 1e-5
SUM_RULE_TOLERANCE = 1e-8
# CODATA 2018: the Avogadro constant (mol^-1), the vacuum permittivity
# (F / m), the speed of light (m / s), the elementary charge (C) and the
# dalton (kg); km / mol per (e / Da^1/2)^2.
AVOGADRO = 6.02214076e23
EPSILON_0 = 8.8541878128e-12
LIGHT_SPEED = 299792458.0
ELEMENTARY_CHARGE = 1.602176634e-19
DALTON = 1.66053906660e-27
KM_PER_MOL = (
    AVOGADRO
    * ELEMENTARY_CHARGE
    * ELEMENTARY_CHARGE
    / (12.0 * EPSILON_0 * LIGHT_SPEED * LIGHT_SPEED * DALTON)
    / 1000.0
)


def load(name: str):
    """The script `name`.py beside this one, as a module."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def df_rhf(ref, atoms: list, response):
    """The molecule and its converged DF-RHF, as the Hessian's references
    converge it."""
    symbols = sorted({symbol for symbol, _ in atoms})
    bases = []
    for spec, directory in [
        (response.BASIS, "basis"),
        (response.AUX_BASIS, "aux_basis"),
    ]:
        doc = ref.bse_document(spec, directory)
        bases.append({s: ref.basis_from_bse(doc, s) for s in symbols})
    mol = gto.M(atom=atoms, basis=bases[0], unit="Bohr", cart=False, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=bases[1])
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.conv_tol_cpscf = response.CPHF_TOLERANCE
    mf.kernel()
    assert mf.converged
    return mol, mf


def dipole(mf) -> np.ndarray:
    """The SCF dipole about the origin (e bohr), electrons -1, nuclei Z."""
    mol = mf.mol
    electronic = -np.einsum("cmn,nm->c", mol.intor("int1e_r", comp=3), mf.make_rdm1())
    return electronic + mol.atom_charges() @ mol.atom_coords()


def explicit(mol, density: np.ndarray) -> np.ndarray:
    """SUM D d mu_c / dR_{A,k}, (3 n_atom, 3), from int1e_irp: <m| r_c
    nabla_k |n> at 3 c + k, nabla minus the derivative by n's centre."""
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    g = np.zeros((mol.natm, 3, 3))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        g[a] -= np.einsum("cknm,mn->kc", irp[:, :, :, p0:p1], density[p0:p1])
        g[a] -= np.einsum("ckmn,mn->kc", irp[:, :, :, p0:p1], density[:, p0:p1])
    return g.reshape(3 * mol.natm, 3)


def dipole_derivative(mf, mo1) -> np.ndarray:
    """dmu_c / dx, (3 n_atom, 3), from PySCF's mo1 (per atom, (3, nao,
    nocc) in the AO basis)."""
    mol = mf.mol
    nocc = int((mf.mo_occ > 0).sum())
    c_occ = mf.mo_coeff[:, :nocc]
    mu = mol.intor("int1e_r", comp=3)
    out = -explicit(mol, mf.make_rdm1())
    for x in range(3 * mol.natm):
        a, k = divmod(x, 3)
        c1 = mo1[a][k]
        d1 = 2.0 * (c1 @ c_occ.T + c_occ @ c1.T)
        out[x] -= np.einsum("cmn,nm->c", mu, d1)
        out[x, k] += mol.atom_charge(a)
    return out


def finite_difference(ref, response, atoms: list) -> np.ndarray:
    symbols = [s for s, _ in atoms]
    coords = np.array([c for _, c in atoms], dtype=float)
    out = np.zeros((coords.size, 3))
    for x in range(coords.size):
        values = []
        for sign in (1.0, -1.0):
            shifted = coords.copy()
            shifted.reshape(-1)[x] += sign * FD_STEP
            moved = list(zip(symbols, map(tuple, shifted), strict=True))
            values.append(dipole(df_rhf(ref, moved, response)[1]))
        out[x] = (values[0] - values[1]) / (2 * FD_STEP)
    return out


def case(ref, response, name: str, atoms: list, minimum: bool) -> dict:
    mol, mf = df_rhf(ref, atoms, response)
    hobj = mf.Hessian()
    h1ao = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
    mo1, mo_e1, _ = response.column_mo1(mf, h1ao, response.overlap_derivatives(mol))
    analytic = dipole_derivative(mf, mo1)
    fd = finite_difference(ref, response, atoms)
    err = np.abs(fd - analytic).max()
    assert err < FD_TOLERANCE, (name, "fd", err)
    drift = np.abs(analytic.reshape(mol.natm, 3, 3).sum(axis=0)).max()
    assert drift < SUM_RULE_TOLERANCE, (name, "sum rule", drift)
    print(
        f"{name}: max |dmu/dx| {np.abs(analytic).max():.4f}, |FD| {err:.1e}, "
        f"sum rule {drift:.1e}"
    )
    out = {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": response.BASIS,
        "aux_basis": response.AUX_BASIS,
        "charge": 0,
        "multiplicity": 1,
        "dipole": [float(v) for v in dipole(mf)],
        "dipole_derivative": analytic.tolist(),
        "finite_difference": fd.tolist(),
    }
    if minimum:
        eps, c, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
        hessian = (
            hobj.hess_elec(eps, c, occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao)
            + hobj.hess_nuc()
        )
        hessian = 0.5 * (hessian + hessian.transpose(1, 0, 3, 2))
        mass = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in mol.atom_charges()])
        modes = thermo.harmonic_analysis(mol, hessian, imaginary_freq=False, mass=mass)
        norm_mode = modes["norm_mode"].reshape(-1, 3 * mol.natm)
        dq = norm_mode @ analytic
        out["frequencies"] = [float(f) for f in modes["freq_wavenumber"]]
        out["intensities"] = [float(i) for i in KM_PER_MOL * (dq**2).sum(axis=1)]
        print(f"  frequencies {out['frequencies']}, intensities {out['intensities']}")
    return out


def main() -> None:
    lib.num_threads(1)
    ref = load("molecule")
    response = load("hessian_response_reference")
    lib.krylov = functools.partial(lib.krylov, lindep=response.KRYLOV_LINDEP)
    frequencies = json.loads((HERE / "frequencies.json").read_text())
    entry = next(c for c in frequencies["cases"] if c["name"] == "h2o")
    minimum = [(elements.ELEMENTS[a["z"]], tuple(a["bohr"])) for a in entry["atoms"]]
    cases = [(c["name"], c["atoms"], False) for c in response.CASES]
    cases.append(("h2o_minimum", minimum, True))
    doc = {
        "description": "PySCF's DF-RHF dipole derivatives (electrons -1, nuclei "
        "Z, origin 0, e), 3 n_atom rows x = 3 A + k of three components, from "
        "its CPHF solved column by column to 1e-12, with their central "
        "differences, and at the minimum the harmonic frequencies (cm^-1) and "
        "IR intensities (km/mol)",
        "km_per_mol": KM_PER_MOL,
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": 1,
            "command": "uv run --group tools python "
            "steps/tests/data/dipole_derivative_reference.py",
        },
        "cases": [case(ref, response, *c) for c in cases],
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
