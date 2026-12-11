"""PySCF's DF-MP2 gradient references, written to mp2_gradient.json and its
.npy files for `tests/host/mp2_gradient_host.rs` and the device cases of the
DF-MP2 gradient. Generated once and committed: no test recomputes a finite
difference.

The cases are `mp2_reference.py`'s first four (`docs/mp2.md`, "The bars"),
each a DF-RHF (`scf.RHF(mol).density_fit(auxbasis=...)`) followed by
`mp.dfmp2.DFMP2` over the SCF's own fit, `frozen` the lowest occupied
orbitals left out. The orbital and fitting sets are this tree's BSE JSON
(`data/basis`, `data/aux_basis`), read by `tools/emit/scf_reference.py`'s
`pyscf_basis`. The SCF is converged to `conv_tol` 1e-12 Eh and
`conv_tol_grad` 1e-10. Geometries are bohr.

Geometries. A gradient case sits where symmetry forces no component to
zero, where the molecule allows one:

- `h2o_ccpvdz`, `h2o_ccpvdz_fc`: `tools/emit/df_reference.py`'s skew water
  (C1), not `mp2.json`'s C2v one.
- `nh4_ccpvdz`: a skew ammonium (C1), not `mp2.json`'s tetrahedron, whose
  nitrogen carries no force.
- `co_ccpvtz`: `mp2.json`'s own geometry, which lies along no axis. A
  diatomic's two forces are equal, opposite and along the bond wherever it
  is put.

So a case's central energies are those of its own geometry. What ties this
generator to the energy references is `energy_reference`: the same
`energies` function at `mp2.json`'s geometry of the case, which the host
test holds within 1e-9 Eh of `mp2.json`.

Per case the file carries:

- `scf_energy`, `e_os`, `e_ss`, `e_corr`: the central point's, hartree.
- `gradient_h1`, `gradient_h2`: the central differences of the total
  energy E_scf + E_corr at h = 1e-3 and 2e-3 bohr, `n_atom` rows of 3,
  hartree/bohr. `gradient`: their Richardson combination,
  (4 g(h) - g(2h)) / 3. Every displaced SCF starts from the central
  density.
- `energy_reference`: the energies at `mp2.json`'s geometry (above).
- `truncation`: the evidence that the two plain differences part by their
  second-order truncation and nothing else. On the component where they
  part most (`atom`, `axis`), the central differences at `SCAN_STEPS`
  (`differences`), the ratios of their successive gaps (`ratios`, 4 for a
  pure h^2 term), and `third_derivative`, the third derivative the gap
  implies: g(2h) - g(h) = (h2^2 - h1^2) / 6 times it, 5e-7 bohr^2 times
  it at these steps. The host test's bar is that expression at
  4 Eh/bohr^3, 2e-6 hartree/bohr; the cases measure 0.89 (water), 0.21
  (ammonium) and 2.12 (carbon monoxide's triple bond).
- `dipole`: a check of the relaxed density, below.
- `mo_energy`, `nao`, `naux`, `nocc`, `frozen`, and the `.npy` names.

The densities are `mp.dfmp2_native.DFRMP2`'s, built at the SCF above with
`auxbasis` the SCF's own fitting set, so the pair amplitudes, the
Lagrangian and (through `mf.get_veff`, the DF SCF's) the CPHF's response
all run over the one fit; its correlation energy is asserted equal to
`DFMP2`'s within 1e-10 Eh. Its `make_rdm1_unrelaxed()` and
`make_rdm1_relaxed()` return, in the canonical MO basis, the TOTAL
spin-summed one-particle density: 2 on the diagonal of the occupied block
(the frozen orbitals among them) plus the MP2 correction. This script
subtracts that SCF part and writes the CORRECTION alone:

    P_mo  = make_rdm1_*(ao_repr=False) - diag(2 for i < nocc, else 0)
    P_ao  = C P_mo C^T          (C PySCF's mo_coeff; PySCF's ao_repr=True)
    P     = P_ao / (d d^T)      (the tree's normalization, below)

- `<name>_unrelaxed`: the unrelaxed correction. In the MO basis its
  occupied-occupied block is -2 sum t~ t over the active pairs (zero in
  every frozen row and column), its virtual-virtual block +2 sum t~ t, and
  its occupied-virtual block zero. Spin-summed: the trace of each block
  counts electrons, -n and +n.
- `<name>_relaxed`: the relaxed correction, the unrelaxed one plus the
  orbital relaxation: the z-vector in the virtual-occupied block, half in
  each triangle, and with a frozen core the frozen-active block,
  L_fi / (eps_f - eps_i), half in each triangle. It is the density whose
  contraction with a one-electron perturbation is the MP2 correction to
  that first-order property. The z-vector is solved to 1e-12 with the
  Krylov solver's `lindep` lowered so that tolerance decides: at PySCF's
  default the solve stops near 1e-7, and the dipole check below saw it.
- `<name>_c`: the orbitals, nao x nao, ascending in energy, in the tree's
  normalization. The total density is 2 C_o C_o^T over the first `nocc`
  columns plus a correction; the MO-basis correction is
  C^-1 P C^-T = C^T S P S C.

Each is symmetric, nao x nao, '<f8' Fortran order, in the tree's AO order
(PySCF's: atoms, then the document's shells, then m as PySCF orders a
spherical shell) and the tree's normalization: free_breakfast never
renormalizes a contraction while PySCF rescales each to 1, so a tree
function is PySCF's times its contraction's norm d (`molecule.py`), an
orbital coefficient PySCF's divided by d, and a density element PySCF's
divided by d_mu d_nu. Both corrections are traceless against the overlap,
tr(P S) = 0.

Checked before anything is written:

- the corrections' tr(P S), under 1e-10, and their symmetry;
- the unrelaxed correction's occupied-virtual block, zero;
- the relaxed density against a property: the dipole -tr(P_total r) plus
  the nuclei's against the central difference (Richardson, fields 1e-3 and
  2e-3 a.u.) of the total energy in a uniform field, within 1e-7 a.u.
  (`dipole.relaxed` and `dipole.finite_field` in the file).

What the installed PySCF has not: an analytic DF-MP2 gradient.
`mp.dfmp2.DFMP2.Gradients` is `NotImplemented` and
`mp.dfmp2_native.DFRMP2.nuc_grad_method` raises `NotImplementedError`
(2.14.0); `grad.mp2` is the conventional MP2's over four-center integrals,
a different approximation. The script asks both and prints what it finds;
where one exists it prints its difference from the Richardson value, as
diagnosis and never as a reference.

Usage (from the checkout root; PySCF is in the `tools` dependency group;
`--jobs` cases run at once, each on `OMP_NUM_THREADS` threads):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/mp2_gradient_reference.py --jobs 3

`--time` instead times one displaced energy of the largest case and prints
the set's estimate, `2 x 2 x 3 n_atom` energies a case.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import multiprocessing
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.mp import dfmp2, dfmp2_native  # noqa: E402
from scf_reference import AMMONIUM, CARBON_MONOXIDE, WATER, pyscf_basis  # noqa: E402

OUT = HERE / "mp2_gradient.json"

# Orbital set: (its data/basis file, the fitting set's name as fb-steps
# resolves it, its file relative to data/basis). `mp2_reference.py`'s.
BASES = {
    "cc-pvdz": ("cc-pVDZ.json", "cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json"),
    "cc-pvtz": ("cc-pVTZ.json", "cc-pvtz-jkfit", "../aux_basis/cc-pVTZ-JKFIT.json"),
}

# tools/emit/df_reference.py's skew water.
SKEW_WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
# The tetrahedron of `AMMONIUM` with every atom moved off it.
SKEW_AMMONIUM = [
    ("N", (0.03, -0.02, 0.05)),
    ("H", (1.15, 1.02, 1.12)),
    ("H", (-1.08, -1.13, 1.05)),
    ("H", (-1.12, 1.07, -1.16)),
    ("H", (1.04, -1.18, -1.09)),
]

# `energy_atoms` is mp2.json's geometry of the case of the same name.
CASES = [
    {
        "name": "h2o_ccpvdz",
        "geometry": "skew (C1): tools/emit/df_reference.py's water",
        "atoms": SKEW_WATER,
        "energy_atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 0,
    },
    {
        "name": "h2o_ccpvdz_fc",
        "geometry": "skew (C1): tools/emit/df_reference.py's water",
        "atoms": SKEW_WATER,
        "energy_atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 1,
    },
    {
        "name": "nh4_ccpvdz",
        "geometry": "skew (C1): the tetrahedron with every atom moved off it",
        "atoms": SKEW_AMMONIUM,
        "energy_atoms": AMMONIUM,
        "basis": "cc-pvdz",
        "charge": 1,
        "frozen": 0,
    },
    {
        "name": "co_ccpvtz",
        "geometry": "mp2.json's, along no axis; a diatomic allows no more",
        "atoms": CARBON_MONOXIDE,
        "energy_atoms": CARBON_MONOXIDE,
        "basis": "cc-pvtz",
        "charge": 0,
        "frozen": 2,
    },
]

STEPS = (1e-3, 2e-3)  # bohr
SCAN_STEPS = (5e-4, 1e-3, 2e-3, 4e-3)  # bohr, `truncation`'s
FIELDS = (1e-3, 2e-3)  # a.u.
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
CPHF_TOL = 1e-12
# PySCF's Krylov solver stops once a new direction's squared norm is under
# `lindep`, 1e-13 by default, whatever `tol` asks; lowered so `tol` decides
# (`hessian_response_reference.py`'s).
KRYLOV_LINDEP = 1e-30
# A conv_tol of 1e-12 Eh sits at the rounding of a 1e2 Eh energy, so a
# cycle's energy change can miss it for a while after the commutator has
# converged.
MAX_CYCLE = 200
TRACE_BAR = 1e-10
DIPOLE_BAR = 1e-7


def molecule_reference():
    """`molecule.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", HERE / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy beside this script; its file name."""
    path = HERE / f"{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def bases(case: dict) -> tuple[dict, dict, str]:
    """The case's orbital and fitting sets in PySCF's form, and the
    fitting set's name."""
    orbital_file, aux_name, aux_file = BASES[case["basis"]]
    symbols = {symbol for symbol, _ in case["atoms"]}
    return pyscf_basis(orbital_file, symbols), pyscf_basis(aux_file, symbols), aux_name


def solve(case: dict, atoms: list, dm0=None, field=None):
    """The converged DF-RHF and its DF-MP2 over the same fit at `atoms`,
    the SCF started from `dm0` and, with `field`, in that uniform field
    (h += field . r, the origin at zero)."""
    orbital, aux, _ = bases(case)
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=orbital,
        charge=case["charge"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=aux)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = MAX_CYCLE
    if field is not None:
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            r = mol.intor_symmetric("int1e_r", comp=3)
        h = scf.hf.get_hcore(mol) + np.einsum("k,kmn->mn", np.asarray(field), r)
        mf.get_hcore = lambda *args: h
    mf.kernel(dm0=dm0)
    assert mf.converged, case["name"]
    pt = dfmp2.DFMP2(mf, frozen=case["frozen"] or None)
    assert pt.with_df is mf.with_df, "the MP2 fits with the SCF's own set"
    pt.kernel()
    return mf, pt


def total(case: dict, atoms: list, dm0, field=None) -> float:
    """E_scf + E_corr at `atoms`."""
    mf, pt = solve(case, atoms, dm0, field)
    return float(mf.e_tot + pt.e_corr)


def energies(mf, pt) -> dict:
    return {
        "scf_energy": float(mf.e_tot),
        "e_os": float(pt.e_corr_os),
        "e_ss": float(pt.e_corr_ss),
        "e_corr": float(pt.e_corr),
    }


def displaced(atoms: list, atom: int, axis: int, step: float) -> list:
    out = [(symbol, list(coord)) for symbol, coord in atoms]
    out[atom][1][axis] += step
    return out


def central_difference(case: dict, dm0, step: float) -> np.ndarray:
    """The total energy's central difference at `step`, n_atom x 3."""
    atoms = case["atoms"]
    gradient = np.zeros((len(atoms), 3))
    for atom in range(len(atoms)):
        for axis in range(3):
            plus = total(case, displaced(atoms, atom, axis, step), dm0)
            minus = total(case, displaced(atoms, atom, axis, -step), dm0)
            gradient[atom, axis] = (plus - minus) / (2.0 * step)
    return gradient


def truncation(case: dict, dm0, fine: np.ndarray, coarse: np.ndarray) -> dict:
    """The scan over `SCAN_STEPS` of the component where the plain
    differences part most, and the third derivative their gap implies."""
    gap = np.abs(coarse - fine)
    atom, axis = (int(i) for i in np.unravel_index(gap.argmax(), gap.shape))
    atoms = case["atoms"]
    scan = []
    for step in SCAN_STEPS:
        plus = total(case, displaced(atoms, atom, axis, step), dm0)
        minus = total(case, displaced(atoms, atom, axis, -step), dm0)
        scan.append((plus - minus) / (2.0 * step))
    gaps = np.diff(scan)
    return {
        "atom": atom,
        "axis": axis,
        "steps": list(SCAN_STEPS),
        "differences": scan,
        "ratios": (gaps[1:] / gaps[:-1]).tolist(),
        "third_derivative": float(gap.max() * 6.0 / (STEPS[1] ** 2 - STEPS[0] ** 2)),
    }


def richardson(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """The fourth-order value of central differences at h and 2h."""
    return (4.0 * fine - coarse) / 3.0


def finite_field_dipole(case: dict, dm0) -> np.ndarray:
    """-dE/dF of the electronic total energy, by Richardson over `FIELDS`:
    the electrons' part of the dipole, the nuclei's term left out of E."""
    out = []
    for strength in FIELDS:
        row = np.zeros(3)
        for axis in range(3):
            field = np.zeros(3)
            field[axis] = strength
            plus = total(case, case["atoms"], dm0, field)
            minus = total(case, case["atoms"], dm0, -field)
            row[axis] = -(plus - minus) / (2.0 * strength)
        out.append(row)
    return richardson(out[0], out[1])


def analytic_gradient(mf, pt, native) -> np.ndarray | None:
    """The installed PySCF's analytic DF-MP2 gradient over the one fit, or
    None with the reason printed."""
    for label, method in [
        ("mp.dfmp2.DFMP2", pt),
        ("mp.dfmp2_native.DFRMP2", native),
    ]:
        try:
            gradients = method.nuc_grad_method()
        except (NotImplementedError, TypeError) as error:
            print(f"  {label}.nuc_grad_method: {type(error).__name__}")
            continue
        return np.asarray(gradients.kernel())
    return None


def densities(case: dict, mf, pt) -> tuple[dict, dict, object]:
    """The case's density files and its dipole check; the native object."""
    mol = mf.mol
    name = case["name"]
    _, aux, _ = bases(case)
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    native = dfmp2_native.DFRMP2(mf, frozen=case["frozen"] or None, auxbasis=aux)
    native.verbose = 0
    native.cphf_tol = CPHF_TOL
    native.kernel()
    assert abs(native.e_corr - pt.e_corr) < 1e-10, "one fit, one energy"

    c = mf.mo_coeff
    s = mf.get_ovlp()
    scf_part = np.zeros_like(c)
    scf_part[:nocc, :nocc] = 2.0 * np.eye(nocc)
    corrections = {}
    krylov = lib.krylov
    for kind, relaxed in [("unrelaxed", False), ("relaxed", True)]:
        lib.krylov = functools.partial(krylov, lindep=KRYLOV_LINDEP)
        try:
            p_mo = native.make_rdm1(relaxed=relaxed, ao_repr=False) - scf_part
        finally:
            lib.krylov = krylov
        assert np.abs(p_mo - p_mo.T).max() < 1e-12, kind
        assert abs(np.trace(p_mo)) < TRACE_BAR, kind
        if not relaxed:
            assert np.abs(p_mo[:nocc, nocc:]).max() == 0.0
            frozen = case["frozen"]
            assert np.abs(p_mo[:frozen]).max(initial=0.0) == 0.0
        p_ao = c @ p_mo @ c.T
        assert abs(np.einsum("mn,nm->", p_ao, s)) < TRACE_BAR, kind
        corrections[kind] = p_ao

    # The relaxed density against the finite-field dipole.
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    nuclear = np.einsum("a,ak->k", mol.atom_charges(), mol.atom_coords())
    hf = mf.make_rdm1()

    def dipole(p_total: np.ndarray) -> np.ndarray:
        return nuclear - np.einsum("kmn,nm->k", r, p_total)

    finite = nuclear + finite_field_dipole(case, hf)
    relaxed_dipole = dipole(hf + corrections["relaxed"])
    unrelaxed_dipole = dipole(hf + corrections["unrelaxed"])
    error = float(np.abs(relaxed_dipole - finite).max())
    print(f"  {name}: relaxed dipole against the finite field {error:.1e}")
    assert error < DIPOLE_BAR, name

    # The tree's normalization: a function is PySCF's times d.
    orbital, _, _ = bases(case)
    norms = molecule_reference().contraction_norms
    d = np.array([n for symbol, _ in case["atoms"] for n in norms(orbital[symbol])])
    assert d.size == mol.nao
    files = {
        "c": save(f"mp2_gradient_{name}_c", c / d[:, None]),
        "unrelaxed": save(
            f"mp2_gradient_{name}_unrelaxed", corrections["unrelaxed"] / np.outer(d, d)
        ),
        "relaxed": save(
            f"mp2_gradient_{name}_relaxed", corrections["relaxed"] / np.outer(d, d)
        ),
    }
    check = {
        "relaxed": relaxed_dipole.tolist(),
        "unrelaxed": unrelaxed_dipole.tolist(),
        "scf": dipole(hf).tolist(),
        "finite_field": finite.tolist(),
    }
    return files, check, native


def reference(case: dict) -> dict:
    start = time.monotonic()
    name = case["name"]
    _, _, aux_name = bases(case)
    mf, pt = solve(case, case["atoms"])
    dm0 = mf.make_rdm1()
    if case["energy_atoms"] is case["atoms"]:
        energy_reference = energies(mf, pt)
    else:
        energy_reference = energies(*solve(case, case["energy_atoms"]))
    energy_reference["atoms"] = [
        {"symbol": s, "coord": list(c)} for s, c in case["energy_atoms"]
    ]
    files, dipole, native = densities(case, mf, pt)
    fine, coarse = (central_difference(case, dm0, step) for step in STEPS)
    gradient = richardson(fine, coarse)
    print(
        f"  {name}: Richardson sum per axis {gradient.sum(axis=0)}, "
        f"plain differences apart by {np.abs(fine - coarse).max():.2e}"
    )
    scan = truncation(case, dm0, fine, coarse)
    print(
        f"  {name}: third derivative {scan['third_derivative']:.2f} Eh/bohr^3, "
        f"gap ratios {scan['ratios']}"
    )
    analytic = analytic_gradient(mf, pt, native)
    if analytic is None:
        print(f"  {name}: no analytic DF-MP2 gradient in PySCF {pyscf.__version__}")
    else:
        print(
            f"  {name}: analytic against Richardson "
            f"{np.abs(analytic - gradient).max():.2e}"
        )
    print(f"  {name}: {time.monotonic() - start:.0f} s", flush=True)
    return {
        "name": name,
        "geometry": case["geometry"],
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in case["atoms"]],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "frozen": case["frozen"],
        "nao": int(mf.mol.nao),
        "naux": int(mf.with_df.get_naoaux()),
        "nocc": int(np.count_nonzero(mf.mo_occ > 0)),
        **energies(mf, pt),
        "mo_energy": mf.mo_energy.tolist(),
        "gradient": gradient.tolist(),
        "gradient_h1": fine.tolist(),
        "gradient_h2": coarse.tolist(),
        "energy_reference": energy_reference,
        "truncation": scan,
        "dipole": dipole,
        **files,
    }


def time_one() -> None:
    """One displaced energy of the largest case, and the set's estimate."""
    case = CASES[-1]
    mf, _ = solve(case, case["atoms"])
    start = time.monotonic()
    total(case, displaced(case["atoms"], 0, 0, STEPS[0]), mf.make_rdm1())
    one = time.monotonic() - start
    count = sum(2 * 2 * 3 * len(c["atoms"]) for c in CASES)
    print(
        f"one displaced energy of {case['name']}: {one:.2f} s; the set's "
        f"{count} displaced energies under {one * count:.0f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=1, help="cases run at once")
    parser.add_argument("--time", action="store_true", help="time one energy and exit")
    args = parser.parse_args()
    if args.time:
        time_one()
        return
    start = time.monotonic()
    if args.jobs > 1:
        with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
            cases = pool.map(reference, CASES, chunksize=1)
    else:
        cases = [reference(c) for c in CASES]
    document = {
        "pyscf": pyscf.__version__,
        "units": "hartree, bohr, hartree/bohr",
        "steps": list(STEPS),
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "densities": (
            "MP2 corrections alone (the SCF's 2 C_o C_o^T subtracted), "
            "spin-summed, AO basis, the tree's order and normalization; "
            "mp2_gradient_reference.py's docstring has each array"
        ),
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
