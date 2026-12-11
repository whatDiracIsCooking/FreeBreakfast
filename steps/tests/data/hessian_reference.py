"""PySCF's DF-RHF nuclear Hessian, whole and by term, for fb-steps'
`hessian_device` test (`docs/hessian.md`, "What a run writes", "The
bars"): `pyscf.df.hessian.rhf` (auxbasis response 2) over the same fitting
set, at PySCF's converged DF-RHF orbitals, split as `hessian.json`'s
`terms` split it:

    one_electron       _partial_hess_ejk's e1
    nuclear_repulsion  hess_nuc
    coulomb            _partial_hess_ejk's ej
    exchange           _partial_hess_ejk's -ek
    response           hess_elec - partial_hess_elec

and `total`, their sum. The CPHF behind `hess_elec` is solved one column at
a time to 1e-12 through `scf.cphf.solve` and the same response function,
as `hessian_response_reference.py` solves it (its `column_mo1`, loaded by
path): PySCF's block Krylov solve stalls near 1e-7 in the residual. Before
it writes, it checks:

- `partial_hess_elec` is e1 + ej - ek within 1e-12 of its largest element
  (the two calls sum in their own orders);
- the total against PySCF's unmodified `Hessian().kernel()`, to what its
  stalled solve reaches (1e-6 of its largest element);
- the translational sum rule of the total, of ej and of ek, each within
  1e-8 of the largest element of the case's terms, where the round-off
  lives (the Coulomb term's, a few hartree/bohr², over a total of tenths),
  and the ZnH2 case's within 2e-7 of it: its sums cancel to round-off
  through the fit's solves, and cc-pVTZ-acCD-6-6's metric on it is
  conditioned at 3.5e7, against cc-pVDZ- and cc-pVTZ-JKFIT's 2.5e6 on the
  water. Its Coulomb term drifts by 5e-8 of that element with Zn's aux
  shells cut at l = 4, 6 or 8 alike, so the drift is the conditioning's,
  not the high shells' integrals.

Cases, over the BSE documents the binary compiles in (`molecule.py`), the
SCF at `conv_tol` 1e-12 and `conv_tol_grad` 1e-10 (PySCF's default
`conv_tol_grad`, 1e-6, leaves the orbitals about 3e-8 off):

- `h2o`: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
  cc-pVDZ-JKFIT;
- `h2co`: `tools/emit/rhf_hessian_reference.py`'s skew formaldehyde in the
  same sets;
- `h2o_tz`: the skew water in cc-pVTZ / cc-pVTZ-JKFIT, f shells on the
  oxygen and g in its fitting set;
- `znh2_tz`: `tools/emit/gradient_reference.py`'s skew ZnH2 (bent to 171
  degrees, on no axis or plane) in cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on
  the zinc and l = 7 and 8 in its fitting set.

The Hessian is an energy's second derivative, so it does not depend on the
functions' normalization. Each case writes '<f8' Fortran-order .npy files,
`hessian_<name>_<term>` for the total and each term, `3 n_atom x 3 n_atom`,
element (x, y) at x 3 n_atom + y of the flat data, x = 3 A + k;
`hessian.json` names them and carries the atoms (bohr), the sets, nao,
naux, nocc and the energy. BLAS and OpenMP are pinned to one thread, so a
rerun writes the same bytes: on eight, PySCF's loops sum in a run's own
order, and every file moved by up to 1e-10 of its largest element.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    uv run --group tools python steps/tests/data/hessian_reference.py
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, so every reduction runs in one
# order and the output is reproducible bit for bit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import functools  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.df.hessian import rhf as df_hessian  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "hessian.json"

# Bohr: hessian_response_reference.py's, and gradient_reference.py's
# ZINC_HYDRIDE_SKEW.
WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
FORMALDEHYDE = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.12, 0.08, 2.31)),
    ("H", (1.78, 0.25, -1.02)),
    ("H", (-1.69, -0.37, -1.18)),
]
ZINC_HYDRIDE = [
    ("Zn", (0.04, -0.06, 0.03)),
    ("H", (0.70, 0.95, 2.76)),
    ("H", (-0.55, -0.62, -2.78)),
]
CASES = [
    {"name": "h2o", "atoms": WATER, "basis": "cc-pvdz", "aux": "cc-pvdz-jkfit"},
    {"name": "h2co", "atoms": FORMALDEHYDE, "basis": "cc-pvdz", "aux": "cc-pvdz-jkfit"},
    {"name": "h2o_tz", "atoms": WATER, "basis": "cc-pvtz", "aux": "cc-pvtz-jkfit"},
    {
        "name": "znh2_tz",
        "atoms": ZINC_HYDRIDE,
        "basis": "cc-pvtz",
        "aux": "cc-pvtz-accd-6-6",
        "sum_rule": 2e-7,
    },
]
# The total against PySCF's own kernel, of its largest element: its block
# Krylov stalls near 1e-7 in U.
STALLED_TOLERANCE = 1e-6
# The translational sum rule, of the largest element of the case's terms;
# a case's "sum_rule" replaces it.
SUM_RULE_TOLERANCE = 1e-8


def load(name: str, directory: Path = HERE):
    """`<name>.py`, in `directory`, beside this script by default, as a module."""
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy beside this script, its flat data
    row-major in `array`; its file name."""
    path = HERE / f"{name}.npy"
    np.save(path, np.asfortranarray(array.T, dtype="<f8"), allow_pickle=False)
    return path.name


def sum_rule(h: np.ndarray, n_atom: int) -> float:
    """The largest |sum_A H[3 A + k][y]|."""
    return float(np.abs(h.reshape(n_atom, 3, -1).sum(axis=0)).max())


def case(ref, response_ref, spec: dict) -> dict:
    name, atoms = spec["name"], spec["atoms"]
    symbols = sorted({symbol for symbol, _ in atoms})
    mols = []
    for set_name, directory in [(spec["basis"], "basis"), (spec["aux"], "aux_basis")]:
        doc = ref.bse_document(set_name, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0))
    mol, auxmol = mols
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.conv_tol_cpscf = response_ref.CPHF_TOLERANCE
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    hobj = mf.Hessian()
    assert isinstance(hobj, df_hessian.Hessian)
    assert hobj.auxbasis_response == 2
    hobj.max_cycle = 200
    eps, coeff, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    flat = response_ref.flat

    h1ao = hobj.make_h1(coeff, occ)
    sx = response_ref.overlap_derivatives(mol)
    mo1, mo_e1, _ = response_ref.column_mo1(mf, h1ao, sx)
    explicit = hobj.partial_hess_elec(eps, coeff, occ)
    e1, ej, ek = df_hessian._partial_hess_ejk(hobj, eps, coeff, occ)
    split = np.abs(e1 + ej - ek - explicit).max()
    assert split < 1e-12 * np.abs(explicit).max(), (name, split)
    elec = hobj.hess_elec(eps, coeff, occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao)
    nuclear = hobj.hess_nuc()
    terms = {
        "one_electron": flat(e1),
        "nuclear_repulsion": flat(nuclear),
        "coulomb": flat(ej),
        "exchange": flat(-ek),
        "response": flat(elec - explicit),
    }
    total = flat(elec + nuclear)
    n_atom = mol.natm
    largest = np.abs(total).max()
    stalled = np.abs(flat(hobj.kernel()) - total).max()
    assert stalled < STALLED_TOLERANCE * largest, (name, "kernel", stalled)
    scale = max(np.abs(h).max() for h in terms.values())
    tolerance = spec.get("sum_rule", SUM_RULE_TOLERANCE)
    for what, h in [
        ("total", total),
        ("coulomb", terms["coulomb"]),
        ("exchange", terms["exchange"]),
    ]:
        drift = sum_rule(h, n_atom)
        assert drift < tolerance * scale, (name, what, drift)
    print(
        f"{name}: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, max |H| "
        f"{largest:.4f}, against PySCF's kernel {stalled:.1e}, sum rule "
        f"{sum_rule(total, n_atom):.1e}, asymmetry {np.abs(total - total.T).max():.1e}"
    )
    return {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": spec["basis"],
        "aux_basis": spec["aux"],
        "charge": 0,
        "multiplicity": 1,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "energy": float(mf.e_tot),
        "total": save(f"hessian_{name}_total", total),
        **{term: save(f"hessian_{name}_{term}", h) for term, h in terms.items()},
    }


def main() -> None:
    ref = load("molecule")
    response_ref = load(
        "hessian_response_reference", HERE.parents[2] / "scf" / "gpu" / "tests" / "data"
    )
    lib.num_threads(1)
    lib.krylov = functools.partial(lib.krylov, lindep=response_ref.KRYLOV_LINDEP)
    doc = {"cases": [case(ref, response_ref, c) for c in CASES]}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
