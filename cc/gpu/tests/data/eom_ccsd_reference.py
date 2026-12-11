"""PySCF's EOM-CCSD singlet excitation energies of the `eom` step's cases,
written to eom_ccsd.json (moved from `steps/tests/data/` by #3676, whose
recorded `generator` still names that path). Generated once and
committed; `tests/pytest/test_eom_ccsd_reference.py` guards it.

The cases (`docs/eom_ccsd.md`, "The bars"), each loading its SCF, in the
step's cases, from `fb-steps`' committed run directory (`runs/<run>`) the file
names:

- `h2o_ccpvdz`: the run directory `h2o_ccpvdz`'s water in cc-pVDZ over
  cc-pVDZ-JKFIT, every electron correlated (`[ccsd] frozen_core = false`),
  `ccsd.json`'s case of the same name;
- `h2co_ccpvdz_fc`: the run directory `h2co_skew_ccpvdz`'s formaldehyde
  (`tools/emit/rhf_hessian_reference.py`'s `FORMALDEHYDE_SKEW`, in no
  symmetry plane) in the same sets, its two 1s cores frozen (`[ccsd]
  frozen_core = true`, the default).

Each case is `ccsd_reference.py`'s DF-RHF (`conv_tol` 1e-12 Eh,
`conv_tol_grad` 1e-10, here with up to 200 cycles) and `RCCSD` over
**the same fit** (its `ccsd` and `fitted_eris`), the amplitudes converged to
an energy change under 1e-11 Eh and an amplitude update's norm under
1e-10, then PySCF's `eom_rccsd.EOMEESinglet` over those integrals, its
Davidson at `conv_tol` 1e-10 (the change of each root's ω, Eh, between
iterations), the lowest `ROOTS` roots ascending. Nothing else is
approximated. The orbital and fitting sets are this tree's BSE JSON,
read by `tools/emit/scf_reference.py`'s `pyscf_basis`. Geometries are
bohr.

Per case the file carries:

- `run`: the run directory the step's case loads its SCF from; `atoms`,
  `basis`, `aux_basis`, `charge`, `frozen` (the lowest occupied orbitals
  left out), `nao`, `naux`, `nocc`, `nvir` (the active counts);
- `config`: the `[ccsd]` and `[eom]` keys the step's case sets
  (`docs/eom_ccsd.md`, "Config": `[eom] tolerance` 1e-9 beside `[ccsd]
  amplitude_tolerance` 1e-10, at which the tree's ω is held to these
  within 1e-8 Eh);
- `scf_energy`: the DF-RHF energy, hartree; the guard holds it within
  1e-9 Eh of the run directory's `scf.json`;
- `e_corr`: the CCSD correlation energy; `e_total`: `scf_energy +
  e_corr`; the guard holds the water's within 1e-10 Eh of `ccsd.json`'s;
- `omega`: the lowest `ROOTS` singlet excitation energies, Eh, ascending;
- `ccsd_convergence`: the CCSD's cycles, last energy change and last
  amplitude update's norm; `eom_converged`: each root's flag, all true.

Beside the cases, `inputs` holds the SHA-256 of each file the cases read
(the orbital and fitting sets, the run directories' XYZ files), which the
guard recomputes: a changed input fails it until this script is rerun.
Each case's wall time is printed, not written.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        cc/gpu/tests/data/eom_ccsd_reference.py [--case NAME]

`--case` runs one case and writes nothing, to time it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
# `fb-steps`' committed run directories, whose XYZ files the cases read.
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
sys.path.insert(0, str(ROOT / "tools" / "emit"))
# `mp2_reference.py`, fb-mp2's.
sys.path.insert(0, str(ROOT / "mp2" / "gpu" / "tests" / "data"))
# `ccsd_reference.py`, beside this script (#3645).
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from ccsd_reference import ENERGY_TOL, ccsd, fitted_eris  # noqa: E402
from mp2_reference import BASES  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.cc import eom_rccsd  # noqa: E402
from rhf_hessian_reference import FORMALDEHYDE_SKEW  # noqa: E402
from scf_reference import WATER, pyscf_basis  # noqa: E402

OUT = HERE / "eom_ccsd.json"

# The singlet roots a case asks for.
ROOTS = 4
# The amplitudes' stop on the last update's norm: `[ccsd]
# amplitude_tolerance` of the step's cases, since ω is first order in it.
AMPLITUDE_TOL = 1e-10
# PySCF's Davidson stop, the change of each ω between iterations, Eh.
DAVIDSON_TOL = 1e-10
# The step's `[eom] tolerance` in the cases, a residual 2-norm at ‖R‖ = 1.
EOM_TOLERANCE = 1e-9

CASES = [
    {
        "name": "h2o_ccpvdz",
        "run": "h2o_ccpvdz",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 0,
        "frozen_core": False,
    },
    {
        "name": "h2co_ccpvdz_fc",
        "run": "h2co_skew_ccpvdz",
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 2,
        "frozen_core": True,
    },
]


def inputs() -> dict:
    """The SHA-256 of every file the cases read, by its path from the
    checkout root."""
    paths = set()
    for case in CASES:
        orbital_file, _, aux_file = BASES[case["basis"]]
        for name in (orbital_file, aux_file):
            paths.add((ROOT / "data" / "basis" / name).resolve())
        paths.add(RUNS / f"{case['run']}.xyz")
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }


def rhf(case: dict):
    """The case's DF-RHF, `ccsd_reference.rhf`'s with 200 cycles: the skew
    formaldehyde's takes more than PySCF's default 50 to its 1e-10."""
    orbital_file, _, aux_file = BASES[case["basis"]]
    symbols = {symbol for symbol, _ in case["atoms"]}
    mol = gto.M(
        atom=case["atoms"],
        unit="Bohr",
        basis=pyscf_basis(orbital_file, symbols),
        charge=case["charge"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=pyscf_basis(aux_file, symbols))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, case["name"]
    return mf


def eom(mycc) -> tuple[list, list]:
    """PySCF's `EOMEESinglet` over `mycc`'s fitted integrals: the lowest
    `ROOTS` ω, ascending, and each root's converged flag."""
    eris = fitted_eris(mycc)
    # EOM's diagonal builds its intermediates with no eris: hand it these.
    mycc.ao2mo = lambda *_, **__: eris
    solver = eom_rccsd.EOMEESinglet(mycc)
    solver.conv_tol = DAVIDSON_TOL
    solver.max_cycle = 200
    solver.max_space = 40
    solver.verbose = 0
    omega, _ = solver.kernel(nroots=ROOTS, eris=eris)
    order = np.argsort(omega)
    converged = [bool(solver.converged[k]) for k in order]
    assert all(converged), "PySCF's EOM-EE did not converge"
    return [float(omega[k]) for k in order], converged


def reference(case: dict) -> dict:
    mf = rhf(case)
    mycc, convergence = ccsd(mf, case["frozen"], ENERGY_TOL, AMPLITUDE_TOL)
    omega, converged = eom(mycc)
    _, aux_name, _ = BASES[case["basis"]]
    return {
        "name": case["name"],
        "run": case["run"],
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in case["atoms"]],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "frozen": case["frozen"],
        "nao": int(mf.mol.nao),
        "naux": int(mf.with_df.get_naoaux()),
        "nocc": int(mycc.nocc),
        "nvir": int(mycc.nmo - mycc.nocc),
        "config": {
            "ccsd": {
                "frozen_core": case["frozen_core"],
                "amplitude_tolerance": AMPLITUDE_TOL,
            },
            "eom": {"roots": ROOTS, "tolerance": EOM_TOLERANCE},
        },
        "scf_energy": float(mf.e_tot),
        "e_corr": float(mycc.e_corr),
        "e_total": float(mf.e_tot + mycc.e_corr),
        "omega": omega,
        "ccsd_convergence": convergence,
        "eom_converged": converged,
    }


def timed(case: dict) -> dict:
    """`reference(case)`, its line printed with its wall time."""
    start = time.perf_counter()
    c = reference(case)
    seconds = time.perf_counter() - start
    v = c["ccsd_convergence"]
    print(
        f"{c['name']:15} E_scf {c['scf_energy']:.12f}  E_ccsd {c['e_corr']:.12f}"
        f"  cycles {v['cycles']}  dE {v['energy_change']:.1e}"
        f"  norm(dt) {v['amplitude_change']:.1e}  {seconds:.1f} s\n"
        f"{'':15} omega {' '.join(f'{w:.10f}' for w in c['omega'])}",
        flush=True,
    )
    return c


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="run this case alone, writing nothing")
    args = parser.parse_args()
    if args.case:
        timed(next(c for c in CASES if c["name"] == args.case))
        return
    cases = [timed(case) for case in CASES]
    OUT.write_text(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "generator": "cc/gpu/tests/data/eom_ccsd_reference.py",
                "roots": ROOTS,
                "davidson_tolerance": DAVIDSON_TOL,
                "inputs": inputs(),
                "cases": cases,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
