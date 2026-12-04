"""PySCF's DF-MP2 references of `tests/mp2_device.rs`, written to mp2.json.

Each case is a DF-RHF (`scf.RHF(mol).density_fit(auxbasis=...)`, converged
to 1e-12 Eh) followed by `mp.dfmp2.DFMP2` over the SCF's own fit, as
`calculation = "mp2"` is, with `frozen` the lowest occupied orbitals left
out (water's 1 and CO's 2 are the chemical cores, `[mp2] frozen_core =
true`'s; `h2o_ccpcvdz_ae` is the all-electron core-valence case, cc-pCVDZ
over cc-pCVDZ-acCD-6-6, `frozen_core = false`). The orbital and fitting
sets are this tree's BSE JSON (`data/basis`, `data/aux_basis`), read by
`tools/emit/scf_reference.py`'s `pyscf_basis`, so both codes see the same
contractions. Geometries are bohr. Usage (from the checkout root; PySCF is
in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/mp2_reference.py
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import pyscf  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.mp import dfmp2  # noqa: E402
from scf_reference import AMMONIUM, CARBON_MONOXIDE, WATER, pyscf_basis  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "mp2.json"

# Orbital set: (its data/basis file, the fitting set's name as fb-steps
# resolves it, its file relative to data/basis).
BASES = {
    "cc-pvdz": ("cc-pVDZ.json", "cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json"),
    "cc-pvtz": ("cc-pVTZ.json", "cc-pvtz-jkfit", "../aux_basis/cc-pVTZ-JKFIT.json"),
    "cc-pcvdz": (
        "cc-pCVDZ.json",
        "cc-pcvdz-accd-6-6",
        "../aux_basis/cc-pCVDZ-acCD-6-6.json",
    ),
}

CASES = [
    {
        "name": "h2o_ccpvdz",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 0,
    },
    {
        "name": "h2o_ccpvdz_fc",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 1,
    },
    {
        "name": "nh4_ccpvdz",
        "atoms": AMMONIUM,
        "basis": "cc-pvdz",
        "charge": 1,
        "frozen": 0,
    },
    {
        "name": "co_ccpvtz",
        "atoms": CARBON_MONOXIDE,
        "basis": "cc-pvtz",
        "charge": 0,
        "frozen": 2,
    },
    {
        "name": "h2o_ccpcvdz_ae",
        "atoms": WATER,
        "basis": "cc-pcvdz",
        "charge": 0,
        "frozen": 0,
    },
]


def reference(case: dict) -> dict:
    orbital_file, aux_name, aux_file = BASES[case["basis"]]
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
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged, case["name"]
    pt = dfmp2.DFMP2(mf, frozen=case["frozen"] or None)
    assert pt.with_df is mf.with_df, "the MP2 fits with the SCF's own set"
    pt.kernel()
    return {
        "name": case["name"],
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in case["atoms"]],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "frozen": case["frozen"],
        "naux": int(mf.with_df.get_naoaux()),
        "scf_energy": float(mf.e_tot),
        "e_os": float(pt.e_corr_os),
        "e_ss": float(pt.e_corr_ss),
        "e_corr": float(pt.e_corr),
    }


def main() -> None:
    cases = [reference(c) for c in CASES]
    for c in cases:
        print(f"{c['name']:16} E_scf {c['scf_energy']:.12f}  E_corr {c['e_corr']:.12f}")
    OUT.write_text(
        json.dumps({"pyscf": pyscf.__version__, "cases": cases}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
