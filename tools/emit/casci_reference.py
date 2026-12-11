#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/casci.json: PySCF's density-fitted CASCI over
its own density-fitted SCF, the reference `fb_mcscf::casci`'s tests and the
`[casci]` step's read (docs/casscf.md, "The bars").

Each case is a molecule of `examples/` (fb-mcscf's copy of its XYZ file under
`mcscf/gpu/tests/data/`, read in bohr through
`steps/tests/data/molecule.py`, the tree's CODATA 2018 Bohr radius), in
this tree's own orbital and aux basis files (data/basis/,
data/aux_basis/), the same approximation the step computes:

- **The SCF** is PySCF's density-fitted RHF, or ROHF at a multiplicity
  above 1, over the case's aux set, at `conv_tol` 1e-12 and `conv_tol_grad`
  1e-9, its energy recorded beside the roots.
- **The active space** is named by index as the step names it: `ncas`,
  `nelecas` and, where the case gives it, `active`, the orbitals' 0-based
  indices put in place by `sort_mo(active, base=0)`; else the frontier
  orbitals, the ncas above the (N - nelecas) / 2 lowest. N_alpha - N_beta is
  the molecule's 2S.
- **The integrals** are `mcscf.CASCI`'s over the SCF's fit
  (`density_fit(with_df=mf.with_df)`): E_core, h_eff and (tu|vw), the core's
  J and K fitted as the active integrals are, as `EriManager::active_space`
  builds them.
- **The roots** are a dense diagonalization of the active-space
  Hamiltonian over every determinant of the M_s = S sector
  (`fci.direct_spin1.pspace` at the whole space), each eigenvector's <S^2>
  by `fci.spin_square`; the lowest `nroots` of spin S are recorded, so no
  root a Davidson skipped can be written out. The script refuses a case
  whose recorded roots are not separated from their neighbours by 1e-4
  hartree, since a root of a degenerate level has no unique 1-RDM.

Per root: the total energy (hartree, nuclear repulsion and the core
included), <S^2>, and the natural occupations, the spin-summed 1-RDM's
eigenvalues, descending, which do not depend on the active orbitals' signs.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casci_reference.py

Re-run it to regenerate; the file is never hand-edited. A rerun agrees to
threaded rounding, not byte for byte.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy
import pyscf
from pyscf import ao2mo, fci, mcscf, scf
from pyscf.fci import cistring

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "casci.json"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casci_reference.py"
)

# The example's water, CAS(4,4) over the frontier orbitals, three singlets;
# and the doublet cation over ROHF, CAS(3,4) with its active orbitals named,
# not contiguous (orbital 6 left out), the singly occupied orbital 4 among
# them, two doublets.
CASES = [
    {
        "name": "h2o_ccpvdz",
        "xyz": "water.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 4,
        "nelecas": 4,
        "active": None,
        "nroots": 3,
    },
    {
        "name": "h2o_cation_ccpvdz",
        "xyz": "water_cation.xyz",
        "charge": 1,
        "multiplicity": 2,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 4,
        "nelecas": 3,
        "active": [3, 4, 5, 7],
        "nroots": 2,
    },
]
SCF_CONV_TOL = 1e-12
SCF_CONV_TOL_GRAD = 1e-9
# The least gap between a recorded root and its neighbours, hartree.
LEAST_GAP = 1e-4


def molecule_module():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scf_of(case: dict, molecule):
    """The case's DF-RHF or DF-ROHF over its aux set, converged."""
    mol, aux, _, _ = molecule.named(
        DATA / case["xyz"], case["basis"], case["aux_basis"]
    )
    mol.charge = case["charge"]
    mol.spin = case["multiplicity"] - 1
    mol.build()
    mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
    mf = mf.density_fit(auxbasis=aux._basis)
    mf.conv_tol = SCF_CONV_TOL
    mf.conv_tol_grad = SCF_CONV_TOL_GRAD
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{case['name']}: the SCF did not converge")
    return mf


def roots(case: dict, mf) -> tuple[float, list[dict]]:
    """The case's lowest roots of spin S over the fitted active space."""
    ncas, nelecas = case["ncas"], case["nelecas"]
    two_s = case["multiplicity"] - 1
    nelec = ((nelecas + two_s) // 2, (nelecas - two_s) // 2)
    mc = mcscf.CASCI(mf, ncas, nelec).density_fit(with_df=mf.with_df)
    mo = mf.mo_coeff
    if case["active"] is not None:
        mo = mc.sort_mo(case["active"], base=0)
    h1, e_core = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    na = cistring.num_strings(ncas, nelec[0])
    nb = cistring.num_strings(ncas, nelec[1])
    dim = na * nb
    addr, h = fci.direct_spin1.pspace(h1, h2, ncas, nelec, np=dim)
    if len(addr) != dim:
        raise SystemExit(f"{case['name']}: pspace kept {len(addr)} of {dim}")
    values, vectors = numpy.linalg.eigh(h)
    target = 0.25 * two_s * (two_s + 2)
    kept = []
    for k, value in enumerate(values):
        civec = numpy.zeros(dim)
        civec[addr] = vectors[:, k]
        civec = civec.reshape(na, nb)
        s2, _ = fci.spin_square(civec, ncas, nelec)
        if abs(s2 - target) > 1e-6:
            continue
        gamma = fci.direct_spin1.make_rdm1(civec, ncas, nelec)
        occupations = numpy.sort(numpy.linalg.eigvalsh(gamma))[::-1]
        kept.append(
            {
                "energy": float(value + e_core),
                "spin_square": float(s2),
                "natural_occupations": [float(x) for x in occupations],
            }
        )
    nroots = case["nroots"]
    if len(kept) <= nroots:
        raise SystemExit(f"{case['name']}: {len(kept)} roots of spin S")
    energies = [r["energy"] for r in kept[: nroots + 1]]
    gaps = numpy.diff(energies)
    if gaps.min() < LEAST_GAP:
        raise SystemExit(f"{case['name']}: roots {energies} are within {LEAST_GAP}")
    return float(mf.e_tot), kept[:nroots]


def main() -> None:
    molecule = molecule_module()
    out = []
    for case in CASES:
        mf = scf_of(case, molecule)
        scf_energy, recorded = roots(case, mf)
        out.append({**case, "scf_energy": scf_energy, "roots": recorded})
        print(case["name"], scf_energy, [r["energy"] for r in recorded])
    document = {
        "description": __doc__.split("\n\n")[0],
        "command": COMMAND,
        "pyscf": pyscf.__version__,
        "scf_conv_tol": SCF_CONV_TOL,
        "scf_conv_tol_grad": SCF_CONV_TOL_GRAD,
        "cases": out,
    }
    OUT.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
