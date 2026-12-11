"""PySCF's DF-CCSD energy references of the `ccsd` step's cases, written to
ccsd.json. Generated once and committed; `fb-steps`'
`tests/host/ccsd_reference_host.rs` guards it. Moved from
`steps/tests/data/` with its first converting reader, `fb-cc`'s
`tests/ccsd_device.rs` (#3645); `fb-steps`' generators that import it
(`ccsd_gradient_reference.py`, `eom_ccsd_reference.py`) find it here.

The cases are `mp2_reference.py`'s first four (`docs/mp2.md`, "The bars"):
water in cc-pVDZ with every electron and with its core frozen, the
ammonium cation, and carbon monoxide in cc-pVTZ with both cores frozen,
at `mp2.json`'s geometries, charges, sets and frozen counts. Each loads
its SCF, in the step's cases, from the MP2 case's committed run directory
(`fb-steps`' `steps/tests/data/runs/<run>`), which the file names.

Each case is a DF-RHF (`scf.RHF(mol).density_fit(auxbasis=...)`, converged
to `conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-10) followed by PySCF's
`cc.rccsd.RCCSD` over **the same fit**: its integrals are
(pq|rs) = sum_Q B_Q,pq B_Q,rs over the active orbitals, B the SCF's own
`with_df` three-index tensor transformed to the MO basis, handed to the
solver in place of its `ao2mo` (as `experimental/ccsd/reference/
ccsd_reference.py` hands it a run's MO store). Nothing else is
approximated; `cc.dfccsd` is not used. The amplitudes are converged to an
energy change under 1e-11 Eh and an amplitude change (the norm of the last
update) under 1e-9, each printed and recorded, and asserted before the
file is written. The orbital and fitting sets are this tree's BSE JSON
(`data/basis`, `data/aux_basis`), read by `tools/emit/scf_reference.py`'s
`pyscf_basis`. Geometries are bohr.

Per case the file carries:

- `scf_energy`: the DF-RHF energy, hartree; the guard holds it within
  1e-9 Eh of the run directory's `scf.json` and of `mp2.json`.
- `e_mp2`: the MP2 correlation energy of the starting amplitudes, the
  solver's `emp2` over the same integrals and frozen count; the guard
  holds it within 1e-9 Eh of `mp2.json`'s `e_corr`.
- `e_corr`: the CCSD correlation energy; `e_total`: `scf_energy + e_corr`.
- `frozen`: the lowest occupied orbitals left out; `nocc`, `nvir`: the
  active counts; `nao`, `naux`.
- `t1_norm`, `t2_norm`: the Frobenius norms of the converged t1 (`nocc ×
  nvir`) and t2 (`nocc × nocc × nvir × nvir`), PySCF's spin-adapted
  closed-shell amplitudes.
- `convergence`: the cycles, the last energy change and the last amplitude
  update's norm. Each case's wall time is printed, not written.

`rhf` and `ccsd` take a geometry and the tolerances, so a finite-difference
generator (#3172) calls them at displaced points. Usage (from the checkout
root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        cc/gpu/tests/data/ccsd_reference.py [--case NAME]

`--case` runs one case and writes nothing, to time it.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
# `mp2_reference.py`, fb-mp2's.
sys.path.insert(0, str(ROOT / "mp2" / "gpu" / "tests" / "data"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from mp2_reference import BASES  # noqa: E402
from mp2_reference import CASES as MP2_CASES  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.cc import rccsd  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

OUT = HERE / "ccsd.json"

# The MP2 energy's first four cases, each with the run directory its SCF
# is loaded from: the frozen-core water shares the all-electron one's.
RUNS = {
    "h2o_ccpvdz": "h2o_ccpvdz",
    "h2o_ccpvdz_fc": "h2o_ccpvdz",
    "nh4_ccpvdz": "nh4_ccpvdz",
    "co_ccpvtz": "co_ccpvtz",
}
CASES = [c for c in MP2_CASES if c["name"] in RUNS]

# The amplitudes' stops: the energy's last change, Eh, and the norm of the
# last amplitude update.
ENERGY_TOL = 1e-11
AMPLITUDE_TOL = 1e-9

_CYCLE = re.compile(r"cycle = (\d+) .* dE = (\S+)\s+norm\(t1,t2\) = (\S+)")


def rhf(
    case: dict, atoms: list | None = None, conv_tol=1e-12, conv_tol_grad=1e-10, dm0=None
):
    """The case's DF-RHF at `atoms` (bohr; the case's own by default)."""
    orbital_file, _, aux_file = BASES[case["basis"]]
    atoms = case["atoms"] if atoms is None else atoms
    symbols = {symbol for symbol, _ in atoms}
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=pyscf_basis(orbital_file, symbols),
        charge=case["charge"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=pyscf_basis(aux_file, symbols))
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.kernel(dm0)
    assert mf.converged, case["name"]
    return mf


def fitted_eris(mycc) -> rccsd._ChemistsERIs:
    """The active orbitals' (pq|rs) = sum_Q B_Q,pq B_Q,rs over the SCF's own
    fit, in the blocks `rccsd.RCCSD` reads."""
    eris = rccsd._ChemistsERIs()
    eris._common_init_(mycc)
    c = eris.mo_coeff
    nocc = eris.nocc
    with_df = mycc._scf.with_df
    b = np.concatenate(
        [
            np.einsum("Lpq,pi,qj->Lij", lib.unpack_tril(block), c, c, optimize=True)
            for block in with_df.loop()
        ]
    )
    o, v = slice(0, nocc), slice(nocc, None)

    def pair(x, y, z, w):
        return np.einsum("Qij,Qkl->ijkl", b[:, x, y], b[:, z, w], optimize=True)

    eris.oooo = pair(o, o, o, o)
    eris.ovoo = pair(o, v, o, o)
    eris.oovv = pair(o, o, v, v)
    eris.ovvo = pair(o, v, v, o)
    eris.ovov = pair(o, v, o, v)
    eris.ovvv = pair(o, v, v, v)
    eris.vvvv = pair(v, v, v, v)
    return eris


def ccsd(mf, frozen: int, conv_tol=ENERGY_TOL, conv_tol_normt=AMPLITUDE_TOL):
    """PySCF's RCCSD over `mf`'s own fit, its lowest `frozen` orbitals left
    out; the solver and its convergence (cycles, last dE, last update)."""
    mycc = rccsd.RCCSD(mf, frozen=frozen or None)
    mycc.conv_tol = conv_tol
    mycc.conv_tol_normt = conv_tol_normt
    mycc.max_cycle = 200
    mycc.verbose = lib.logger.INFO
    mycc.stdout = io.StringIO()
    mycc.kernel(eris=fitted_eris(mycc))
    cycles = _CYCLE.findall(mycc.stdout.getvalue())
    mycc.stdout = sys.stdout
    mycc.verbose = 0
    assert mycc.converged and cycles, "PySCF's RCCSD did not converge"
    last = cycles[-1]
    convergence = {
        "cycles": int(last[0]),
        "energy_change": float(last[1]),
        "amplitude_change": float(last[2]),
    }
    assert abs(convergence["energy_change"]) < conv_tol, convergence
    assert convergence["amplitude_change"] < conv_tol_normt, convergence
    return mycc, convergence


def reference(case: dict) -> dict:
    mf = rhf(case)
    mycc, convergence = ccsd(mf, case["frozen"])
    _, aux_name, _ = BASES[case["basis"]]
    return {
        "name": case["name"],
        "run": RUNS[case["name"]],
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in case["atoms"]],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "frozen": case["frozen"],
        "nao": int(mf.mol.nao),
        "naux": int(mf.with_df.get_naoaux()),
        "nocc": int(mycc.nocc),
        "nvir": int(mycc.nmo - mycc.nocc),
        "scf_energy": float(mf.e_tot),
        "e_mp2": float(mycc.emp2),
        "e_corr": float(mycc.e_corr),
        "e_total": float(mf.e_tot + mycc.e_corr),
        "t1_norm": float(np.linalg.norm(mycc.t1)),
        "t2_norm": float(np.linalg.norm(mycc.t2)),
        "convergence": convergence,
    }


def timed(case: dict) -> dict:
    """`reference(case)`, its line printed with its wall time."""
    start = time.perf_counter()
    c = reference(case)
    seconds = time.perf_counter() - start
    v = c["convergence"]
    print(
        f"{c['name']:14} E_scf {c['scf_energy']:.12f}  E_mp2 {c['e_mp2']:.12f}"
        f"  E_ccsd {c['e_corr']:.12f}  cycles {v['cycles']}"
        f"  dE {v['energy_change']:.1e}  norm(dt) {v['amplitude_change']:.1e}"
        f"  {seconds:.1f} s",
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
        json.dumps({"pyscf": pyscf.__version__, "cases": cases}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
