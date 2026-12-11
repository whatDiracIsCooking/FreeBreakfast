"""The g-orbital DF-RHF energy of `tests/device/chain_device.rs`: PySCF's DF-RHF
of linear ZnH2 (Zn-H 1.53 Angstrom), cc-pVTZ, whose Zn carries a g shell,
over `def2-universal-jkfit-l8.json`, written here: the carried
def2-universal-JKFIT's H and Zn, and on Zn one single-primitive shell more
at each of l = 7 and l = 8, so the fit reaches the top of the three-center
kernels' aux ladder and every `ssperi3<la, lb, lP>` class up to `(gg|8)`
launches. The two exponents sit near cc-pVTZ's Zn g exponent (4.11), so
the shells are compact and the metric well conditioned. The set is read by
path (`resolve_basis` takes a path), never by name.

`conv_tol` 1e-12, `conv_tol_grad` 1e-9, internally stable, as
`df_rohf_reference.py`'s; the total energy and nuclear repulsion, hartree,
in `znh2_g.json`, keyed as `df_rohf.json`'s cases. Coordinates in bohr, at
CODATA 2018's Bohr radius (`molecule.py`); the energy is invariant under
the contraction normalization `molecule.py` describes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --frozen \\
        --group tools python steps/tests/data/znh2_g_reference.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf

HERE = Path(__file__).resolve().parent
MOLECULE = HERE / "molecule.py"
AUX = HERE / "def2-universal-jkfit-l8.json"
OUT = HERE / "znh2_g.json"
COMMAND = (
    "OMP_NUM_THREADS=16 UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --frozen "
    "--group tools python steps/tests/data/znh2_g_reference.py"
)

# Zn-H, Angstrom.
BOND = 1.53
# The shells added to Zn: (l, exponent).
EXTRA = [(7, 3.5), (8, 3.0)]


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def aux_document(ref) -> dict:
    """def2-universal-JKFIT's H and Zn, with `EXTRA` on Zn."""
    doc = ref.bse_document("def2-universal-jkfit", "aux_basis")
    elements = {z: doc["elements"][z] for z in ("1", "30")}
    elements["30"] = {
        **elements["30"],
        "electron_shells": elements["30"]["electron_shells"]
        + [
            {
                "function_type": "gto_spherical",
                "region": "",
                "angular_momentum": [ell],
                "exponents": [repr(a)],
                "coefficients": [["1.0"]],
            }
            for ell, a in EXTRA
        ],
    }
    return {
        **{k: v for k, v in doc.items() if k != "elements"},
        "name": "def2-universal-JKFIT-l8",
        "names": ["def2-universal-JKFIT-l8"],
        "description": "def2-universal-JKFIT's H and Zn, and on Zn one "
        "primitive each at l = 7 (3.5) and l = 8 (3.0): "
        "steps/tests/data/znh2_g_reference.py",
        "revision_description": "Written by steps/tests/data/znh2_g_reference.py",
        "elements": elements,
    }


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    aux_doc = aux_document(ref)
    AUX.write_text(json.dumps(aux_doc, indent=1) + "\n")
    z = BOND / ref.ANGSTROM_PER_BOHR
    case = {
        "name": "znh2_ccpvtz",
        "basis": "cc-pvtz",
        "aux_basis": AUX.name,
        "charge": 0,
        "spin": 0,
        "multiplicity": 1,
        "atoms": [
            {"symbol": "Zn", "z": 30, "coord": [0.0, 0.0, 0.0]},
            {"symbol": "H", "z": 1, "coord": [0.0, 0.0, z]},
            {"symbol": "H", "z": 1, "coord": [0.0, 0.0, -z]},
        ],
    }
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({s for s, _ in atoms})
    orb_doc = ref.bse_document(case["basis"], "basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(orb_doc, s) for s in symbols},
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    auxbasis = {s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise SystemExit("not converged, nothing written")
    _, stable = mf.stability(return_status=True)[0:3:2]
    assert stable, "not internally stable"
    auxmol = mf.with_df.auxmol
    assert max(mol.bas_angular(i) for i in range(mol.nbas)) == 4
    assert max(auxmol.bas_angular(i) for i in range(auxmol.nbas)) == 8
    print(f"{case['name']}: E {mf.e_tot:.12f}, nao {mol.nao}, naux {auxmol.nao}")
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad "
        "1e-9, internally stable) of linear ZnH2 in this tree's cc-pVTZ (g on "
        "Zn) over def2-universal-jkfit-l8.json (l = 8 on Zn): total energy and "
        "nuclear repulsion (hartree); coordinates in bohr",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "case": {
            **case,
            "nao": int(mol.nao),
            "naux": int(auxmol.nao),
            "electrons": int(mol.nelectron),
            "energy": float(mf.e_tot),
            "nuclear_repulsion": float(mol.energy_nuc()),
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
