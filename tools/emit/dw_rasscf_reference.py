#!/usr/bin/env python3
"""The dynamically weighted DF RASSCF of `rasscf_df.json`'s
`nh3_str2_631g_ras121_sa2` (ammonia, two N-H bonds stretched, 6-31G over
cc-pVDZ-JKFIT, ras [1, 2, 1] at one hole and one electron, two singlets)
at beta = 3 Eh^-1: `mcscf/gpu/tests/data/dw_rasscf_df.json`, the reference fb-mcscf's
dynamically weighted loop over a restricted space
(`tests/device/dw_solve_ras_device.rs`) is held to (docs/rasscf.md,
"Dynamic weights", "The references" and "The bars").

The weights are fb_mcscf::dynamic_weights', `dw_casscf_reference.weights`:

    w_r = sech^2(beta (E_r - E_0)) / sum_s sech^2(beta (E_s - E_0))

PySCF has no RAS and no dynamic weights, so this reaches the same fixed
point by other code: `tools/emit/rasscf_reference.py`'s fixed-weight route
(DF `mcscf.CASSCF` over the masked solver and the RAS pairs, then Newton
steps on the CI-relaxed Hessian to ||g|| under 1e-10) in
`tools/emit/dw_casscf_reference.py`'s outer loop: set the weights from
the roots' energies and restart from the last orbitals, until no weight
moves by 1e-10.

**The guard** refuses to write a fixed point, naming the case, the beta
and the failing quantity:

- **The multi-start check**: the outer loop from three starts, equal
  weights at the SCF's orbitals (the candidate); the fixed-weight minimum
  the route reaches from the SCF's orbitals at the candidate's weights;
  and the weights of the CI at the SCF's orbitals, there, the route the
  tree's loop takes. Each must settle, and their ends must agree within
  1e-7 hartree on every root's energy and 1e-6 on every weight (the
  bars the fixed point is held to), or it refuses naming the spread.
- **The fixed-weight guard** at the final weights: the candidate's end
  passes `rasscf_reference.guard` (||g|| under 1e-8, the symmetrized
  relaxed Hessian's least eigenvalue above 1e-3 Eh, its asymmetry under
  1e-5), and `rasscf_reference.minimum` at the final weights (its route
  from the SCF's orbitals, guard, uniqueness check, limits binding, CI
  gap, own DF-CASSCF check) passes with its roots within 1e-7 hartree of
  the candidate's.

No stronger beta is written: at 8, 6 and 5 the case has more than one
fixed point (docs/rasscf.md, "The references"). `--check-guard` runs the
planted case instead: beta = 10, two dynamically weighted fixed points,
which the multi-start check must refuse naming the spread, in about six
minutes.

The file records each root's energy, the weights the last solve
was made at, the weighted energy, ||g|| (the tree's convention), the
outer iterations, the guard's quantities and the checks. Hartree.

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/dw_rasscf_reference.py

from the repo root writes mcscf/gpu/tests/data/dw_rasscf_df.json. Re-run
it to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy
import pyscf
import rasscf_reference as ras
from casscf_reference import tree_rows
from dw_casscf_reference import weights

OUT = ras.ROOT / "mcscf" / "gpu" / "tests" / "data" / "dw_rasscf_df.json"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/dw_rasscf_reference.py"
)
CASE = "nh3_str2_631g_ras121_sa2"
BETA = 3.0
# The planted case: two fixed points (docs/rasscf.md, "The references").
PLANTED = 10.0
# The outer loop stops when no weight moves by more than this.
WEIGHTS_MOVE = 1e-10
OUTER_CYCLES = 80
# The multi-start check: the ends' spread, the bars the fixed point is
# held to (docs/rasscf.md, "The bars").
SPREAD_ENERGY = 1e-7
SPREAD_WEIGHTS = 1e-6


def fixed_point(case: ras.Case, beta: float, w, mo, start: str):
    """The outer loop from the weights `w` and the orbitals `mo`: the route
    at the held weights from the last orbitals, the weights reset from its
    roots, until none moves by WEIGHTS_MOVE. The weights the last solve
    was made at, its roots' energies, g and the relaxed Hessian there, and
    the outer iterations."""
    name = f"{case.spec['name']} beta {beta} from {start}"
    w = numpy.asarray(w, dtype=float)
    for outer in range(1, OUTER_CYCLES + 1):
        case.weights = [float(x) for x in w]
        mo, g, relaxed, steps = ras.route(case, mo)
        energies, _ = ras.roots_at(case, mo)
        new = weights(beta, energies)
        move = float(numpy.abs(new - w).max())
        print(
            f"{name}: outer {outer}: E {energies} w {w.tolist()} "
            f"move {move:.2e} ||g|| {numpy.linalg.norm(g):.2e} ({steps} Newton)",
            flush=True,
        )
        if move < WEIGHTS_MOVE:
            return w, numpy.asarray(energies), g, relaxed, outer
        w = new
    raise ras.Refused(f"{name}: no fixed point written: the weights did not settle")


def spread(name: str, ends: dict) -> dict:
    """The ends' largest spread in a root's energy and in a weight; a
    Refused naming both when either is past its bar."""
    energies = numpy.array([e for _, e in ends.values()])
    ws = numpy.array([w for w, _ in ends.values()])
    de = float((energies.max(axis=0) - energies.min(axis=0)).max())
    dw = float((ws.max(axis=0) - ws.min(axis=0)).max())
    if de > SPREAD_ENERGY or dw > SPREAD_WEIGHTS:
        listed = "; ".join(
            f"{start}: w {w.tolist()} E {e.tolist()}" for start, (w, e) in ends.items()
        )
        raise ras.Refused(
            f"{name}: no fixed point written: the outer loop's ends spread "
            f"{de:.3e} hartree in a root's energy and {dw:.3e} in a weight, "
            f"above {SPREAD_ENERGY:.0e} and {SPREAD_WEIGHTS:.0e} ({listed})"
        )
    return {"energy": de, "weights": dw}


def at_beta(case: ras.Case, beta: float, rows) -> dict:
    """The fixed point at `beta` under the whole guard."""
    name = f"{case.spec['name']} beta {beta}"
    began = time.monotonic()
    scf = case.mf.mo_coeff
    n = len(case.weights)
    w, energies, g, relaxed, outer = fixed_point(
        case, beta, numpy.full(n, 1.0 / n), scf, "equal weights"
    )
    ends = {"equal weights": (w, energies)}
    iterations = {"equal weights": outer}
    # The fixed-weight minimum at the candidate's weights, from the SCF's
    # orbitals: a second minimum there is the cheapest way to a second
    # fixed point, so it goes first.
    case.weights = [float(x) for x in w]
    minimum_mo, _, _, _ = ras.route(case)
    start = "the fixed-weight minimum"
    end = fixed_point(case, beta, w, minimum_mo, start)
    ends[start], iterations[start] = (end[0], end[1]), end[4]
    spread(name, ends)
    # The tree's route: the weights of the CI at the SCF's orbitals.
    case.weights = [1.0 / n] * n
    at_scf, _ = ras.roots_at(case, scf)
    start = "the SCF's CI weights"
    end = fixed_point(case, beta, weights(beta, at_scf), scf, start)
    ends[start], iterations[start] = (end[0], end[1]), end[4]
    multi_start = {**spread(name, ends), "outer_iterations": iterations}

    quantities = ras.guard(name, g, relaxed)
    # The fixed-weight minimum at the final weights, from the SCF's
    # orbitals, under rasscf_reference.py's whole guard.
    case.weights = [float(x) for x in w]
    minimum = ras.minimum(case, rows)
    again = [r["energy"] for r in minimum["roots"]]
    fixed_weight = float(numpy.abs(numpy.subtract(energies, again)).max())
    if fixed_weight > ras.UNIQUE:
        raise ras.Refused(
            f"{name}: no fixed point written: the fixed-weight minimum at its "
            f"weights is {fixed_weight:.3e} from it, above {ras.UNIQUE:.0e}"
        )
    function = float(numpy.abs(weights(beta, energies) - w).max())
    print(
        f"{name}: E {energies.tolist()} at w {w.tolist()} after {outer} outer "
        f"iterations, ||g|| {quantities['gradient_norm']:.2e}, least "
        f"eigenvalue {quantities['least_eigenvalue']:.4e} Eh, multi-start "
        f"spread {multi_start['energy']:.1e} Eh and {multi_start['weights']:.1e}, "
        f"fixed-weight minimum {fixed_weight:.1e} away, "
        f"{time.monotonic() - began:.0f} s",
        flush=True,
    )
    return {
        "beta": beta,
        "energies": [float(e) for e in energies],
        "weights": [float(x) for x in w],
        "energy": float(numpy.dot(w, energies)),
        "gradient_norm": quantities["gradient_norm"],
        "relaxed_least_eigenvalue": quantities["least_eigenvalue"],
        "relaxed_asymmetry": quantities["asymmetry"],
        "outer_iterations": outer,
        "casscf_energy": minimum["casscf_energy"],
        "ci_gap": minimum["ci_gap"],
        "checks": {
            "weights_function": function,
            "multi_start": multi_start,
            "fixed_weight": fixed_weight,
            "own_casscf": minimum["checks"]["own_casscf"],
            "unique": minimum["checks"]["unique"],
        },
    }


def check_guard(case: ras.Case, rows) -> None:
    """The planted beta = 10, which the multi-start check must refuse
    naming the spread."""
    began = time.monotonic()
    try:
        at_beta(case, PLANTED, rows)
    except ras.Refused as refused:
        print(f"refused: {refused} ({time.monotonic() - began:.0f} s)", flush=True)
        assert "spread" in str(refused), "refused, but not for the spread"
        return
    raise AssertionError(f"the guard wrote beta {PLANTED}, two fixed points")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--check-guard",
        action="store_true",
        help="run the planted beta = 10 through the guard instead of generating",
    )
    args = parser.parse_args()
    began = time.monotonic()
    molecule = ras.molecule_module()
    spec = next(s for s in ras.CASES if s["name"] == CASE)
    case = ras.Case(spec, molecule)
    rows = tree_rows(case.mol, case.atoms, case.basis)
    if args.check_guard:
        check_guard(case, rows)
        return
    document = {
        "description": (
            "Dynamically weighted DF RASSCF of rasscf_df.json's "
            f"{CASE}: tools/emit/rasscf_reference.py's fixed-weight route in "
            "an outer loop setting w_r = sech^2(beta (E_r - E_0)) / sum_s "
            "sech^2(beta (E_s - E_0)) from the roots' energies and restarting "
            "from the last orbitals until no weight moves by 1e-10, from three "
            "starts that must agree, the fixed-weight minimum at the final "
            "weights guarded as rasscf_reference.py guards its minima. Hartree"
        ),
        "case": CASE,
        "aux_basis": ras.AUX_BASIS,
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "bars": {
            "weights_move": WEIGHTS_MOVE,
            "spread_energy": SPREAD_ENERGY,
            "spread_weights": SPREAD_WEIGHTS,
            "minimum_gradient": ras.MINIMUM_GRAD,
            "least_eigenvalue": ras.LEAST_EIGENVALUE,
            "asymmetry": ras.ASYMMETRY,
            "own_casscf": ras.OWN_CASSCF,
            "unique": ras.UNIQUE,
            "unique_converged": ras.UNIQUE_CONVERGED,
        },
        "cases": [at_beta(case, BETA, rows)],
    }
    OUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ras.ROOT)} in {time.monotonic() - began:.0f} s")


if __name__ == "__main__":
    main()
