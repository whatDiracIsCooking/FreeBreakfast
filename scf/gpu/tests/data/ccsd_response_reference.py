"""The DF-CCSD gradient's relaxation, written to ccsd_response.json for
fb-scf's `tests/cphf_device.rs` (z) and fb-steps'
`tests/device/ccsd_response_device.rs` (`docs/ccsd_gradient.md`, "The
Z-vector", "The relaxed densities and W"). Generated once and committed:
no test recomputes it (`docs/testing.md`, "Reference data"). Moved from
`steps/tests/data/` with its first converting reader (#3783); the
committed file's `generator` still names that path, which this script
writes as this one.

`ccsd_gradient_terms.json`, the dense check's, sits on the skewed water,
whose SCF has no committed run directory, and keeps z in the MO basis
alone, where each orbital's sign is the solver's. This file evaluates the
same equations, `ccsd_gradient_dense.py`'s own functions called as they
are, at `ccsd_gradient.json`'s water, the geometry of the run directory
`h2o_ccpvdz` the device cases load: the DF-RHF to `conv_tol` 1e-12 Eh
(`conv_tol_grad` 1e-11), the amplitudes by `ccsd_dense.solve`, Λ by the
page's Jacobi with DIIS to an update of 1e-11, D and Γ3 by the page's
equations, then the Z-vector by a dense solve of `M z = ℓ`, D_rel and W.

Per case, every array in the AO basis, `nao` rows of `nao`, symmetric, in
the tree's AO order and normalization (an element is PySCF's divided by
d_mu d_nu, d the contraction's norm, `molecule.py`), so free of the
orbitals' signs:

- `z`: z's block, `C_vir z C_occᵀ + C_occ zᵀ C_virᵀ`;
- `relaxed`: the relaxed density's correction, `C (D_rel − D_HF) Cᵀ`,
  `D_HF = 2 O`;
- `energy_weighted`: W, `C W Cᵀ`, the SCF's part included;
- `stationarity`: the largest element of `F^L − F^Lᵀ` over every block,
  and `w_against_relaxed`, of `W − ½ (F^L + F^Lᵀ)`; each checked under
  1e-9 before anything is written.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        scf/gpu/tests/data/ccsd_response_reference.py
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
# `ccsd_gradient_dense.py` and `molecule.py`, fb-steps' (#3783 moved this
# generator to fb-scf).
STEPS_DATA = ROOT / "steps" / "tests" / "data"
sys.path.insert(0, str(STEPS_DATA))
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import ccsd_gradient_dense as dense  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402

OUT = HERE / "ccsd_response.json"
# fb-cc's (#3677).
GEOMETRIES = ROOT / "cc" / "gpu" / "tests" / "data" / "ccsd_gradient.json"
CASES = [("h2o_ccpvdz", 0), ("h2o_ccpvdz_fc", 1)]
STATIONARITY_BAR = 1e-9


def contraction_norms():
    """`molecule.py`'s `contraction_norms`, beside this script."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", STEPS_DATA / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.contraction_norms


def case(name: str, frozen: int, atoms: list) -> dict:
    start = time.monotonic()
    sy = dense.System(dense.converge(atoms), frozen, derivatives=False)
    cc, _ = dense.amplitudes(sy)
    l1, l2, _ = dense.solve_lambda(sy, cc.t1, cc.t2)
    q = dense.equations(sy, cc.t1, cc.t2, l1, l2)
    rs = dense.response(sy, q["d"], q["g3"])
    assert rs["stationarity"] < STATIONARITY_BAR, (name, rs["stationarity"])
    assert rs["w_against_relaxed"] < STATIONARITY_BAR, (name, rs["w_against_relaxed"])

    c, n, no = sy.c, sy.n, sy.nocc
    zz = np.zeros((n, n))
    zz[no:, :no] = rs["z"]
    zz[:no, no:] = rs["z"].T
    drel = rs["drel"].copy()
    drel[:no, :no] -= 2.0 * np.eye(no)
    orbital, _, _ = dense.gradient_reference.bases({**dense.CASE, "atoms": atoms})
    norms = contraction_norms()
    d = np.array([x for s, _ in atoms for x in norms(orbital[s])])
    assert d.size == sy.mf.mol.nao
    scale = np.outer(d, d)

    def ao(x):
        return ((c @ x @ c.T) / scale).tolist()

    print(
        f"  {name}: |z| {np.linalg.norm(rs['z']):.6f}, F^L − F^Lᵀ "
        f"{rs['stationarity']:.1e}, W − ½(F^L + F^Lᵀ) "
        f"{rs['w_against_relaxed']:.1e}, {time.monotonic() - start:.0f} s",
        flush=True,
    )
    return {
        "name": name,
        "frozen": frozen,
        "nao": int(sy.mf.mol.nao),
        "nocc": no,
        "scf_energy": float(sy.mf.e_tot),
        "stationarity": rs["stationarity"],
        "w_against_relaxed": rs["w_against_relaxed"],
        "z": ao(zz),
        "relaxed": ao(drel),
        "energy_weighted": ao(rs["w"]),
    }


def main() -> None:
    start = time.monotonic()
    geometries = {
        c["name"]: [(a["symbol"], tuple(a["coord"])) for a in c["atoms"]]
        for c in json.loads(GEOMETRIES.read_text())["cases"]
    }
    cases = [case(name, frozen, geometries[name]) for name, frozen in CASES]
    document = {
        "generator": "scf/gpu/tests/data/ccsd_response_reference.py",
        "pyscf": pyscf.__version__,
        "geometry": "ccsd_gradient.json's, bohr",
        "conv_tol": dense.CONV_TOL,
        "conv_tol_grad": dense.CONV_TOL_GRAD,
        "lambda_tol": dense.LAMBDA_TOL,
        "basis": "cc-pVDZ",
        "aux_basis": "cc-pVDZ-JKFIT",
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
