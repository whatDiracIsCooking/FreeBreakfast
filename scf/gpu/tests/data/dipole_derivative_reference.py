"""PySCF's DF-RHF dipole, quadrupole and octupole derivatives and IR
intensities, for fb-scf's `cphf_device` and fb-steps' `hessian_device`
tests (`docs/hessian.md`, "Intensities"). A port of
`cpp-final:tools/emit/dipole_derivative_reference.py`'s `rhf` cases onto
fb-steps' reference helpers (`steps/tests/data/molecule.py`) and this
directory's `hessian_response_reference.py`; moved here from
`steps/tests/data/` (#4398).

At PySCF's converged DF-RHF orbitals (`conv_tol` 1e-12, `conv_tol_grad`
1e-10) and its CPHF solved column by column to 1e-12
(`hessian_response_reference.py`'s `column_mo1`, auxbasis response 2), the
dipole derivative about the origin, the electrons' charge -1 and the
nuclei's Z_A, for x = 3 A + k,

    dmu_c/dx = Z_A delta_kc - tr(D mu_c^x) - tr(D^x mu_c),
    D^x      = 2 (C1^x C_o^T + C_o C1^x^T),

C1^x = C U^x PySCF's mo1 (its occupied block -S^x_oo / 2), mu_c^x the
dipole integrals' derivative from libcint's `int1e_irp`. The quadrupole's
and the octupole's are the same at orders 2 and 3, raw Cartesian, each
Cartesian power e of the order in lexicographic order (xx, xy, xz, yy, yz,
zz; xxx, ...; `fb_integrals_host::r_moment::components`'), their moment
integrals from `int1e_rr` and `int1e_rrr`, the nuclei's term
`Z_A e_k R_A^(e - 1_k)` and the integrals' derivative `SUM D dM_e/dx` a
five-point central difference of `SUM D M_e` with atom A's functions moved
(libcint has no `int1e_irrrp`), at h = 1e-3 bohr: exact for the pairs on
one atom, whose moment is a polynomial of degree at most 3 in R_A, and
for the others off by h^4/30 of their fifth derivative. The difference is
guarded by the dipole's: at order 1 it is held to `int1e_irp`'s within
1e-10 e. Before it writes,
it checks each case against a central difference of PySCF's own DF-RHF
dipole (h = 1e-3 bohr, each a converged SCF) within 1e-5 e, the
difference's h^2 truncation and the SCF's convergence over 2h, and against
the sum rule (a neutral molecule's dipole does not move under a
translation) within 1e-8 e, the CPHF's tolerance; and each higher order
likewise, its sum rule `SUM_A dM_e/dR_Ak = e_k M_(e - 1_k)`, the order
below's total moment, within the same 1e-8.

The static polarizability about the same origin, in bohr^3,

    alpha_cd = 4 mu_c,vo . Z^d,   M Z^d = mu_d,vo,

M the CPHF's matrix below, built whole and solved directly, so the
reference carries no solver's tolerance. Before it writes, it checks each
case's alpha against a central difference of PySCF's own DF-RHF dipole
in a uniform field (h + F_c r_c in the core Hamiltonian, F = 1e-4
atomic units, each a converged SCF) within 1e-5 bohr^3: the difference's
F^2 / 6 truncation through the second hyperpolarizability, about 1e3
atomic units for these molecules, 2e-6, and the SCF's convergence over
2F.

For the device's bar on the higher orders, which read U at first order,
each case records `moment_vo_norms`, per order the largest Frobenius norm
of a component's `C_v^T M_e C_o`, and `lambda_min`, the smallest
eigenvalue of the CPHF's matrix M, `(M U)_ai = (e_a - e_i) U_ai + [C_v^T
G(D_U) C_o]_ai` with `D_U = 2 (C_v U C_o^T + C_o U^T C_v^T)` and `G = J -
K / 2` over the fit, built column by column.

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

The derivatives depend on neither the functions' normalization nor the
orbitals' signs. `dipole_derivative.json` holds, per case, the atoms
(bohr), the sets, the dipole (e bohr) and the quadrupole (e bohr^2), the
dipole derivative as 3 n_atom rows x of three components, its central
difference, the quadrupole's and the octupole's as rows of six and ten
with theirs, `moment_vo_norms`, `lambda_min`, the `polarizability` as three rows of
three and its `field_difference`, and for the minimum
the frequencies (cm^-1) and intensities (km/mol). BLAS and OpenMP are
pinned to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    uv run --group tools python scf/gpu/tests/data/dipole_derivative_reference.py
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
# fb-steps' reference helpers and its `frequencies.json`.
STEPS = HERE.parents[3] / "steps" / "tests" / "data"
FD_STEP = 1e-3
# The five-point difference of the moment integrals' derivative, bohr, and
# its guard against int1e_irp at order 1, e.
STENCIL_STEP = 1e-3
STENCIL_TOLERANCE = 1e-10
FD_TOLERANCE = 1e-5
# The uniform field of the polarizability's guard, atomic units.
FIELD_STEP = 1e-4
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


def load(name: str, directory: Path = HERE):
    """The script `name`.py in `directory`, beside this one by default, as a module."""
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def df_rhf(ref, atoms: list, response, run: bool = True):
    """The molecule and its converged DF-RHF, as the Hessian's references
    converge it; not yet run unless `run`."""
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
    if run:
        mf.kernel()
        assert mf.converged
    return mol, mf


def dipole(mf) -> np.ndarray:
    """The SCF dipole about the origin (e bohr), electrons -1, nuclei Z."""
    mol = mf.mol
    electronic = -np.einsum("cmn,nm->c", mol.intor("int1e_r", comp=3), mf.make_rdm1())
    return electronic + mol.atom_charges() @ mol.atom_coords()


def powers(order: int) -> list:
    """The Cartesian powers of total degree `order`, lexicographic."""
    return [
        (x, y, order - x - y)
        for x in range(order, -1, -1)
        for y in range(order - x, -1, -1)
    ]


def moment_integrals(mol, order: int) -> np.ndarray:
    """<m| r^e |n> about the origin for each power e of `order`, (n_c, nao,
    nao), picked from int1e_r, int1e_rr or int1e_rrr."""
    name = {1: "int1e_r", 2: "int1e_rr", 3: "int1e_rrr"}[order]
    full = mol.intor(name, comp=3**order)
    picked = []
    for e in powers(order):
        axes = [q for q in range(3) for _ in range(e[q])]
        picked.append(full[sum(a * 3 ** (order - 1 - i) for i, a in enumerate(axes))])
    return np.array(picked)


def moment(mf, order: int) -> np.ndarray:
    """The SCF's moments of `order` about the origin (e bohr^order),
    electrons -1, nuclei Z, one a power."""
    mol = mf.mol
    electronic = -np.einsum("cmn,nm->c", moment_integrals(mol, order), mf.make_rdm1())
    nuclei = list(zip(mol.atom_charges(), mol.atom_coords(), strict=True))
    nuclear = [
        sum(z * np.prod(r**e) for z, r in nuclei) for e in map(np.array, powers(order))
    ]
    return electronic + np.array(nuclear)


def explicit_difference(mol, density: np.ndarray, order: int) -> np.ndarray:
    """SUM D dM_e / dR_{A,k}, (3 n_atom, n_c): a five-point central
    difference of SUM D M_e with atom A's functions moved along k."""
    coords = mol.atom_coords()
    out = np.zeros((3 * mol.natm, len(powers(order))))
    for x in range(3 * mol.natm):
        values = []
        for step in (-2, -1, 1, 2):
            moved = coords.copy()
            moved.reshape(-1)[x] += step * STENCIL_STEP
            m = mol.set_geom_(moved, unit="Bohr", inplace=False)
            values.append(np.einsum("cmn,nm->c", moment_integrals(m, order), density))
        stencil = values[0] - 8 * values[1] + 8 * values[2] - values[3]
        out[x] = stencil / (12 * STENCIL_STEP)
    return out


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


def higher_derivative(mf, mo1, order: int) -> np.ndarray:
    """dM_e / dx, (3 n_atom, n_c), at `order` 2 or 3, from PySCF's mo1."""
    mol = mf.mol
    nocc = int((mf.mo_occ > 0).sum())
    c_occ = mf.mo_coeff[:, :nocc]
    m = moment_integrals(mol, order)
    out = -explicit_difference(mol, mf.make_rdm1(), order)
    for x in range(3 * mol.natm):
        a, k = divmod(x, 3)
        c1 = mo1[a][k]
        d1 = 2.0 * (c1 @ c_occ.T + c_occ @ c1.T)
        out[x] -= np.einsum("cmn,nm->c", m, d1)
        r = mol.atom_coord(a)
        for c, e in enumerate(powers(order)):
            if e[k]:
                lowered = np.array(e) - np.eye(3, dtype=int)[k]
                out[x, c] += mol.atom_charge(a) * e[k] * np.prod(r**lowered)
    return out


def sum_rule(derivative: np.ndarray, order: int, below: np.ndarray, natm: int) -> float:
    """The largest |SUM_A dM_e/dR_Ak - e_k M_(e - 1_k)|, `below` the order
    below's total moments (none at order 1: a neutral molecule's charge)."""
    sums = derivative.reshape(natm, 3, -1).sum(axis=0)
    lower = powers(order - 1) if order > 1 else []
    worst = 0.0
    for k in range(3):
        for c, e in enumerate(powers(order)):
            want = 0.0
            if e[k] and order > 1:
                lowered = tuple(np.array(e) - np.eye(3, dtype=int)[k])
                want = e[k] * below[lower.index(lowered)]
            worst = max(worst, abs(sums[k, c] - want))
    return worst


def cphf_matrix(mf) -> np.ndarray:
    """The CPHF's matrix M, (n_vir n_occ)^2 over the rotations a n_occ + i,
    built column by column through the fit's J and K."""
    nocc = int((mf.mo_occ > 0).sum())
    c_o, c_v = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    eps = mf.mo_energy
    nvir = c_v.shape[1]
    gap = (eps[nocc:, None] - eps[None, :nocc]).reshape(-1)
    dms = []
    for col in range(nvir * nocc):
        u = np.zeros(nvir * nocc)
        u[col] = 1.0
        u = u.reshape(nvir, nocc)
        half = c_v @ u @ c_o.T
        dms.append(2.0 * (half + half.T))
    vj, vk = mf.get_jk(mf.mol, np.array(dms))
    m = np.array(
        [(c_v.T @ (j - 0.5 * k) @ c_o).reshape(-1) for j, k in zip(vj, vk, strict=True)]
    ).T + np.diag(gap)
    assert np.abs(m - m.T).max() < 1e-10
    return 0.5 * (m + m.T)


def polarizability(mf, m: np.ndarray) -> np.ndarray:
    """alpha_cd = 4 mu_c,vo . M^-1 mu_d,vo, (3, 3), bohr^3."""
    nocc = int((mf.mo_occ > 0).sum())
    c_o, c_v = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    mu = np.array(
        [(c_v.T @ r @ c_o).reshape(-1) for r in mf.mol.intor("int1e_r", comp=3)]
    )
    return 4.0 * mu @ np.linalg.solve(m, mu.T)


def field_difference(ref, response, atoms: list) -> np.ndarray:
    """The central difference of the DF-RHF dipole in a uniform field,
    d mu_d / d F_c at (c, d), each SCF converged as `df_rhf`'s."""
    out = np.zeros((3, 3))
    for c in range(3):
        values = []
        for sign in (1.0, -1.0):
            mol, mf = df_rhf(ref, atoms, response, run=False)
            hcore = mf.get_hcore() + sign * FIELD_STEP * mol.intor("int1e_r", comp=3)[c]
            mf.get_hcore = lambda *_, h=hcore: h
            mf.kernel()
            assert mf.converged
            values.append(dipole(mf))
        out[c] = (values[0] - values[1]) / (2 * FIELD_STEP)
    return out


def finite_difference(ref, response, atoms: list) -> list:
    """The central differences of the moments at orders 1 to 3, each (3
    n_atom, n_c)."""
    symbols = [s for s, _ in atoms]
    coords = np.array([c for _, c in atoms], dtype=float)
    out = [np.zeros((coords.size, len(powers(order)))) for order in (1, 2, 3)]
    for x in range(coords.size):
        values = []
        for sign in (1.0, -1.0):
            shifted = coords.copy()
            shifted.reshape(-1)[x] += sign * FD_STEP
            moved = list(zip(symbols, map(tuple, shifted), strict=True))
            mf = df_rhf(ref, moved, response)[1]
            values.append([moment(mf, order) for order in (1, 2, 3)])
        for order in range(3):
            out[order][x] = (values[0][order] - values[1][order]) / (2 * FD_STEP)
    return out


def case(ref, response, name: str, atoms: list, minimum: bool) -> dict:
    mol, mf = df_rhf(ref, atoms, response)
    hobj = mf.Hessian()
    h1ao = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
    mo1, mo_e1, _ = response.column_mo1(mf, h1ao, response.overlap_derivatives(mol))
    analytic = dipole_derivative(mf, mo1)
    density = mf.make_rdm1()
    stencil = np.abs(explicit_difference(mol, density, 1) - explicit(mol, density))
    assert stencil.max() < STENCIL_TOLERANCE, (name, "stencil", stencil.max())
    higher = [higher_derivative(mf, mo1, order) for order in (2, 3)]
    fds = finite_difference(ref, response, atoms)
    fd = fds[0]
    below = [None, dipole(mf), moment(mf, 2)]
    for order, derivative in enumerate([analytic, *higher], start=1):
        err = np.abs(fds[order - 1] - derivative).max()
        assert err < FD_TOLERANCE, (name, order, "fd", err)
        drift = sum_rule(derivative, order, below[order - 1], mol.natm)
        assert drift < SUM_RULE_TOLERANCE, (name, order, "sum rule", drift)
        print(
            f"{name} order {order}: max |dM/dx| {np.abs(derivative).max():.4f}, "
            f"|FD| {err:.1e}, sum rule {drift:.1e}"
        )
    nocc = int((mf.mo_occ > 0).sum())
    c_o, c_v = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    vo_norms = [
        float(max(np.linalg.norm(c_v.T @ m @ c_o) for m in moment_integrals(mol, o)))
        for o in (1, 2, 3)
    ]
    m = cphf_matrix(mf)
    smallest = float(np.linalg.eigvalsh(m).min())
    print(
        f"  stencil {stencil.max():.1e}, |M_vo| {vo_norms}, lambda_min {smallest:.4f}"
    )
    alpha = polarizability(mf, m)
    field = field_difference(ref, response, atoms)
    err = np.abs(field - alpha).max()
    assert err < FD_TOLERANCE, (name, "polarizability", err)
    print(f"  polarizability diagonal {np.diag(alpha)}, |field difference| {err:.1e}")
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
        "quadrupole": [float(v) for v in moment(mf, 2)],
        "quadrupole_derivative": higher[0].tolist(),
        "quadrupole_finite_difference": fds[1].tolist(),
        "octupole_derivative": higher[1].tolist(),
        "octupole_finite_difference": fds[2].tolist(),
        "moment_vo_norms": vo_norms,
        "lambda_min": smallest,
        "polarizability": alpha.tolist(),
        "field_difference": field.tolist(),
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
    ref = load("molecule", STEPS)
    response = load("hessian_response_reference")
    lib.krylov = functools.partial(lib.krylov, lindep=response.KRYLOV_LINDEP)
    frequencies = json.loads((STEPS / "frequencies.json").read_text())
    entry = next(c for c in frequencies["cases"] if c["name"] == "h2o")
    minimum = [(elements.ELEMENTS[a["z"]], tuple(a["bohr"])) for a in entry["atoms"]]
    cases = [(c["name"], c["atoms"], False) for c in response.CASES]
    cases.append(("h2o_minimum", minimum, True))
    doc = {
        "description": "PySCF's DF-RHF dipole, quadrupole and octupole "
        "derivatives (electrons -1, nuclei Z, origin 0, raw Cartesian, atomic "
        "units), 3 n_atom rows x = 3 A + k of 3, 6 and 10 components, from "
        "its CPHF solved column by column to 1e-12, with their central "
        "differences, the moments' largest vo-block norms and the CPHF "
        "matrix's smallest eigenvalue, the static polarizability (bohr^3) "
        "with its finite-field difference, and at the minimum the harmonic "
        "frequencies (cm^-1) and IR intensities (km/mol)",
        "km_per_mol": KM_PER_MOL,
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": 1,
            "command": "uv run --group tools python "
            "scf/gpu/tests/data/dipole_derivative_reference.py",
        },
        "cases": [case(ref, response, *c) for c in cases],
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
