"""The dynamically weighted DF-CASSCF of H2CO, CAS(4,3), two singlets,
cc-pVDZ over cc-pVDZ-JKFIT, at beta = 3 and 10 Eh^-1, the reference
fb-mcscf's dynamically weighted loop (`tests/device/dw_solve_device.rs`) is held
to.

The weights are Deskevich, Nesbitt and Werner's (J. Chem. Phys. 120, 7281
(2004)), fb_mcscf::dynamic_weights':

    w_r = sech^2(beta (E_r - E_0)) / sum_s sech^2(beta (E_s - E_0))

E_0 the lowest root's energy. PySCF has no dynamically weighted method, so
this script reaches the same fixed point by other code: PySCF's
density-fitted fixed-weight `state_average_`, wrapped in an outer loop
that sets the weights from `e_states` and restarts from the last orbitals
and CI, until the weights move by under 1e-10. The start is
`casscf_df.json`'s `h2co_ccpvdz_sa2` orbitals (`casscf_start.json`'s
`.npy`, the exact RHF's frontier orbitals), which the Rust test starts
from too, read back into PySCF's AO order and normalization.

Each inner solve is mc1step at conv_tol 1e-12 and conv_tol_grad 1e-9,
with the CI and the augmented Hessian tightened as
`cpp-final:tools/emit/casscf_reference.py` tightens them, then polished
by `tools/emit/casscf_gradient_reference.py`'s Newton steps (PySCF's
exact orbital Hessian, the CI re-solved densely, |g| under 1e-10), whose
roots are `casscf_df.json`'s at 1e-13 at the fixed weights it carries:
mc1step alone stalls near |g| 1e-8 at unequal weights, each root's
energy first order in |g|. The CASSCF is over that script's fitted
`_scf` too. The file records, per beta, each root's energy, the weights
the last solve was made at, the weighted energy, |g| (the tree's, twice
PySCF's) and the outer iterations; a run takes about a minute.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/dw_casscf_reference.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import mcscf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "dw_casscf.json"
CASE = "h2co_ccpvdz_sa2"
AUX_BASIS = "cc-pvdz-jkfit"
BETAS = [3.0, 10.0]
# The outer loop stops when no weight moves by more than this.
WEIGHTS_MOVE = 1e-10
OUTER_CYCLES = 60
# mc1step's tolerances, before the polish.
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-9
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/dw_casscf_reference.py"
)


def load(name: str, path: Path):
    """A sibling script, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weights(beta: float, energies) -> np.ndarray:
    """The dynamic weights of `energies` at `beta`."""
    e = np.asarray(energies)
    s = 1.0 / np.cosh(beta * (e - e.min())) ** 2
    return s / s.sum()


def casscf(mf, ncas, nelecas, w, auxbasis):
    """PySCF's density-fitted CASSCF at fixed weights `w`, singlets."""
    mc = mcscf.CASSCF(mf, ncas, nelecas).density_fit(auxbasis=auxbasis)
    mc.conv_tol = CONV_TOL
    mc.conv_tol_grad = CONV_TOL_GRAD
    mc.max_cycle_macro = 100
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.conv_tol_residual = 1e-10
    mc.ah_start_tol = 1e-12
    mc.ah_conv_tol = 1e-14
    mc.verbose = 0
    mc.fix_spin_(ss=0)
    return mc.state_average_(list(w))


def solve(gradient_reference, mc, mo, ci, w):
    """mc1step from (mo, ci) at the weights `w`, then
    `casscf_gradient_reference.py`'s polish: Newton steps over PySCF's
    exact orbital Hessian, the CI re-solved densely, to its |g|. mc1step
    alone stalls near |g| 1e-8 at unequal weights, and each root's energy
    is first order in |g|. The polished orbitals, the mc1step's CI (the
    next start's), each root's energy and |g|."""
    mc.kernel(mo, ci)
    mo = gradient_reference.polish(CASE, mc, mc.mo_coeff, list(w))
    energies, _, _, g, _ = gradient_reference.derivatives(mc, mo, list(w))
    return mo, mc.ci, energies, float(np.linalg.norm(g))


def main() -> None:
    casscf_reference = load("casscf_reference", ROOT / "tools/emit/casscf_reference.py")
    gradient_reference = load(
        "casscf_gradient_reference", ROOT / "tools/emit/casscf_gradient_reference.py"
    )
    ref = casscf_reference.molecule_reference()
    fixture = {
        c["name"]: c for c in json.loads((DATA / "casscf_df.json").read_text())["cases"]
    }
    case = fixture[CASE]
    start = json.loads((DATA / "casscf_start.json").read_text())["cases"][CASE]
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({s for s, _ in atoms})
    doc = ref.bse_document(case["basis"], "basis")
    basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
    mol = ref.gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
    aux_doc = ref.bse_document(AUX_BASIS, "aux_basis")
    auxbasis = {s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    norms = np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])

    # The committed start, back in PySCF's rows and normalization.
    tree = np.load(DATA / start["c"])
    rows = casscf_reference.tree_rows(mol, atoms, basis)
    mo0 = np.empty_like(tree)
    mo0[rows, :] = tree * norms[:, None]
    # The CASSCF's _scf an unrun DF-RHF over the same fit, carrying the
    # start, as casscf_gradient_reference.py builds it.
    mf = gradient_reference.fitted_scf(mol, auxbasis, mo0)
    ncas, nelecas = case["ncas"], case["nelecas"]

    out = {
        "description": (
            "Dynamically weighted DF-CASSCF of casscf_df.json's h2co_ccpvdz_sa2 "
            "(CAS(4,3), two singlets, cc-pVDZ over cc-pVDZ-JKFIT) from its "
            "casscf_start.json orbitals: PySCF's fixed-weight state_average_ "
            "(mc1step at conv_tol 1e-12 and conv_tol_grad 1e-9, then "
            "casscf_gradient_reference.py's Newton polish to |g| under 1e-10) in "
            "an outer loop "
            "setting w_r = sech^2(beta (E_r - E_0)) / sum_s sech^2(beta "
            "(E_s - E_0)) from e_states until no weight moves by 1e-10"
        ),
        "case": CASE,
        "aux_basis": AUX_BASIS,
        "provenance": COMMAND,
        "cases": [],
    }
    for beta in BETAS:
        w = np.full(2, 0.5)
        mo, ci = mo0, None
        for outer in range(1, OUTER_CYCLES + 1):
            mc = casscf(mf, ncas, nelecas, w, auxbasis)
            mo, ci, energies, norm = solve(gradient_reference, mc, mo, ci, w)
            new = weights(beta, energies)
            move = float(np.abs(new - w).max())
            print(
                f"beta {beta}: outer {outer}: E {energies} w {w.tolist()} "
                f"move {move:.2e} |g| {norm:.2e}"
            )
            if move < WEIGHTS_MOVE:
                break
            w = new
        else:
            raise AssertionError(f"beta {beta}: the weights did not settle")
        out["cases"].append(
            {
                "beta": beta,
                "energies": [float(e) for e in energies],
                "weights": [float(x) for x in w],
                "energy": float(np.dot(w, energies)),
                "gradient_norm": norm,
                "outer_iterations": outer,
            }
        )
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
