"""PySCF's DF-CCSD gradient references, written to ccsd_gradient.json for
`fb-steps`' `tests/host/ccsd_gradient_reference_host.rs` and the DF-CCSD
gradient's device cases (moved from `steps/tests/data/` by #3677).
Generated once and committed: no test recomputes a finite difference
(`docs/testing.md`, "Reference data").

The cases are `ccsd_reference.py`'s four, at `ccsd.json`'s geometries,
sets, charges and frozen counts, so a case's central energies are that
file's and its SCF is the committed run directory's: water in cc-pVDZ
with every electron and with its core frozen, the ammonium cation, and
carbon monoxide in cc-pVTZ with both cores frozen. Each energy is that
generator's: a DF-RHF (`ccsd_reference.rhf`) followed by PySCF's
`cc.rccsd.RCCSD` over the SCF's own fit (`ccsd_reference.ccsd`, its
integrals (pq|rs) = sum_Q B_Q,pq B_Q,rs), here converged tighter, as
`experimental/ccsd/reference/ccsd_reference.py --gradient` does: the SCF
to `conv_tol` 1e-13 Eh (`conv_tol_grad` 1e-10), the amplitudes to an
energy change under 1e-12 Eh and an update under 1e-10. Every displaced
SCF starts from the central density. Geometries are bohr.

The water and the ammonium sit on their symmetric geometries, so some
components are zero by symmetry (water's x, the nitrogen's); they are
differenced like the rest, the set being cheap enough whole (below).

Per case the file carries:

- `scf_energy`, `e_corr`, `e_total`: the central point's, hartree, at
  this file's tolerances; the guard holds `e_total` within 1e-9 Eh of
  `ccsd.json`'s, that file's bar.
- `gradient_h1`, `gradient_h2`: the central differences of the total
  energy E_scf + E_corr at h = 1e-3 and 2e-3 bohr, `n_atom` rows of 3,
  hartree/bohr. `gradient`: their Richardson combination,
  (4 g(h) - g(2h)) / 3.
- `third_derivative`: where the two plain differences part most
  (`atom`, `axis`), the third derivative their gap implies,
  g(2h) - g(h) = (h2^2 - h1^2) / 6 f''' (`docs/mp2_gradient.md`,
  "The bars": 2e-6 hartree/bohr is that expression at 4 Eh/bohr^3).
- `l1_norm`, `l2_norm`: the Frobenius norms of PySCF's converged Λ
  (`RCCSD.solve_lambda` over the same fitted integrals, `rccsd_lambda`'s
  closed-shell l1, `nocc x nvir`, and l2, `nocc x nocc x nvir x nvir`),
  stopped at an update under 1e-10; `lambda_cycles` its iterations.
- `unrelaxed`: the unrelaxed CCSD one-particle density's correction,
  `make_rdm1(with_mf=False)`, spin-summed: the CCSD density less the
  SCF's 2 on the occupied diagonal, zero in every frozen row and column.
  Unlike the MP2 one its occupied-virtual block is not zero (t1 and l1
  carry it). In the AO basis, `nao` rows of `nao`, symmetric, in the
  tree's AO order (PySCF's) and normalization: free_breakfast never
  renormalizes a contraction while PySCF rescales each to 1, so a density
  element is PySCF's divided by d_mu d_nu, d the contraction's norm
  (`molecule.py`). It is traceless against the overlap, tr(P S) = 0.
- `convergence`: the central CCSD's cycles, last energy change and last
  update.
- `nao`, `naux`, `nocc`, `nvir`: the active counts, as `ccsd.json`'s.

Checked before anything is written: each case's central `e_total`
within 1e-9 Eh of `ccsd.json`'s; the density correction's symmetry (1e-12)
and its traces, in the MO basis and against the overlap (1e-10); the
Richardson gradient's sum over atoms per axis under 1e-8; the plain
differences within 2e-6 hartree/bohr of each other.

PySCF's own `grad.ccsd` is no reference: it contracts the exact
four-center integrals' derivatives, which on water is 3.2e-5
hartree/bohr off the fitted gradient (`experimental/ccsd`'s README). It
is not called.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        cc/gpu/tests/data/ccsd_gradient_reference.py

`--time` instead times one displaced energy of each case and prints the
set's estimate, `2 x 2 x 3 n_atom` energies a case.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
sys.path.insert(0, str(HERE))
# `molecule.py`, fb-steps' (#3677 moved this generator to fb-cc).
STEPS_DATA = ROOT / "steps" / "tests" / "data"

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from ccsd_reference import BASES, CASES, ccsd, fitted_eris, rhf  # noqa: E402
from pyscf import lib  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

OUT = HERE / "ccsd_gradient.json"
ENERGIES = HERE / "ccsd.json"

STEPS = (1e-3, 2e-3)  # bohr
SCF_TOL = 1e-13
SCF_TOL_GRAD = 1e-10
CC_ENERGY_TOL = 1e-12
CC_AMPLITUDE_TOL = 1e-10
LAMBDA_TOL = 1e-10
# The bars checked before writing (the guard's).
ENERGY_BAR = 1e-9
STEP_GAP_BAR = 2e-6
TRANSLATION_BAR = 1e-8
TRACE_BAR = 1e-10

_LAMBDA_CYCLE = re.compile(r"cycle = (\d+)\s+norm\(lambda1,lambda2\) = (\S+)")


def contraction_norms():
    """`molecule.py`'s `contraction_norms`, beside this script."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", STEPS_DATA / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.contraction_norms


def solve(case: dict, atoms: list | None = None, dm0=None):
    """The case's DF-RHF and RCCSD at `atoms`, at this file's tolerances."""
    mf = rhf(case, atoms, conv_tol=SCF_TOL, conv_tol_grad=SCF_TOL_GRAD, dm0=dm0)
    mycc, convergence = ccsd(
        mf, case["frozen"], conv_tol=CC_ENERGY_TOL, conv_tol_normt=CC_AMPLITUDE_TOL
    )
    return mf, mycc, convergence


def total(case: dict, atoms: list, dm0) -> float:
    """E_scf + E_corr at `atoms`."""
    mf, mycc, _ = solve(case, atoms, dm0)
    return float(mf.e_tot + mycc.e_corr)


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


def lambda_and_density(case: dict, mf, mycc) -> dict:
    """PySCF's Λ over the same fitted integrals and the unrelaxed density's
    correction in the AO basis, the tree's normalization."""
    mycc.conv_tol_normt = LAMBDA_TOL
    mycc.verbose = lib.logger.INFO
    mycc.stdout = io.StringIO()
    l1, l2 = mycc.solve_lambda(eris=fitted_eris(mycc))
    cycles = _LAMBDA_CYCLE.findall(mycc.stdout.getvalue())
    mycc.stdout = sys.stdout
    mycc.verbose = 0
    assert mycc.converged_lambda and cycles, "PySCF's Λ did not converge"
    assert float(cycles[-1][1]) < LAMBDA_TOL, cycles[-1]

    p_mo = mycc.make_rdm1(l1=l1, l2=l2, with_mf=False)
    assert np.abs(p_mo - p_mo.T).max() < 1e-12, case["name"]
    assert abs(np.trace(p_mo)) < TRACE_BAR, case["name"]
    frozen = case["frozen"]
    assert np.abs(p_mo[:frozen]).max(initial=0.0) == 0.0, case["name"]
    c = mf.mo_coeff
    p_ao = c @ p_mo @ c.T
    trace = float(np.einsum("mn,nm->", p_ao, mf.get_ovlp()))
    assert abs(trace) < TRACE_BAR, (case["name"], trace)

    orbital_file, _, _ = BASES[case["basis"]]
    symbols = {symbol for symbol, _ in case["atoms"]}
    orbital = pyscf_basis(orbital_file, symbols)
    norms = contraction_norms()
    d = np.array([n for symbol, _ in case["atoms"] for n in norms(orbital[symbol])])
    assert d.size == mf.mol.nao
    return {
        "l1_norm": float(np.linalg.norm(l1)),
        "l2_norm": float(np.linalg.norm(l2)),
        "lambda_cycles": int(cycles[-1][0]),
        "unrelaxed": (p_ao / np.outer(d, d)).tolist(),
    }


def reference(case: dict, energies: dict) -> dict:
    start = time.monotonic()
    name = case["name"]
    mf, mycc, convergence = solve(case)
    e_total = float(mf.e_tot + mycc.e_corr)
    gap = abs(e_total - energies[name]["e_total"])
    print(f"  {name}: central E {e_total:.12f}, {gap:.1e} Eh from ccsd.json")
    assert gap < ENERGY_BAR, (name, gap)
    intermediates = lambda_and_density(case, mf, mycc)

    dm0 = mf.make_rdm1()
    fine, coarse = (central_difference(case, dm0, step) for step in STEPS)
    gradient = (4.0 * fine - coarse) / 3.0
    sums = gradient.sum(axis=0)
    steps_apart = np.abs(fine - coarse)
    atom, axis = (int(i) for i in np.unravel_index(steps_apart.argmax(), fine.shape))
    third = float(steps_apart.max() * 6.0 / (STEPS[1] ** 2 - STEPS[0] ** 2))
    seconds = time.monotonic() - start
    print(
        f"  {name}: Richardson sum per axis {sums}, plain differences apart by "
        f"{steps_apart.max():.2e} (third derivative {third:.2f} Eh/bohr^3), "
        f"Λ norms {intermediates['l1_norm']:.6f} {intermediates['l2_norm']:.6f}, "
        f"{seconds:.0f} s",
        flush=True,
    )
    assert np.abs(sums).max() < TRANSLATION_BAR, (name, sums)
    assert steps_apart.max() < STEP_GAP_BAR, (name, steps_apart.max())

    _, aux_name, _ = BASES[case["basis"]]
    return {
        "name": name,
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
        "e_corr": float(mycc.e_corr),
        "e_total": e_total,
        "convergence": convergence,
        "gradient": gradient.tolist(),
        "gradient_h1": fine.tolist(),
        "gradient_h2": coarse.tolist(),
        "third_derivative": {"atom": atom, "axis": axis, "value": third},
        **intermediates,
    }


def time_one() -> None:
    """One displaced energy of each case, and the set's estimate."""
    estimate = 0.0
    for case in CASES:
        mf, _, _ = solve(case)
        start = time.monotonic()
        total(case, displaced(case["atoms"], 0, 0, STEPS[0]), mf.make_rdm1())
        one = time.monotonic() - start
        count = 2 * 2 * 3 * len(case["atoms"])
        estimate += one * count
        print(f"{case['name']}: one displaced energy {one:.2f} s, {count} of them")
    print(f"the set's displaced energies: about {estimate:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time", action="store_true", help="time one energy and exit")
    args = parser.parse_args()
    if args.time:
        time_one()
        return
    start = time.monotonic()
    energies = {c["name"]: c for c in json.loads(ENERGIES.read_text())["cases"]}
    cases = [reference(case, energies) for case in CASES]
    document = {
        "pyscf": pyscf.__version__,
        "units": "hartree, bohr, hartree/bohr",
        "steps": list(STEPS),
        "conv_tol": SCF_TOL,
        "conv_tol_grad": SCF_TOL_GRAD,
        "cc_conv_tol": CC_ENERGY_TOL,
        "cc_conv_tol_normt": CC_AMPLITUDE_TOL,
        "lambda_tol": LAMBDA_TOL,
        "density": (
            "the unrelaxed CCSD correction alone (make_rdm1(with_mf=False)), "
            "spin-summed, AO basis, the tree's order and normalization"
        ),
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
