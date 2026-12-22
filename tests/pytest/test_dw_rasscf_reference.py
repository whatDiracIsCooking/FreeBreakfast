"""tools/emit/dw_rasscf_reference.py and
mcscf/gpu/tests/data/dw_rasscf_df.json (#3479, docs/rasscf.md "Dynamic
weights", "The references" and "The bars"): the dynamically weighted DF
RASSCF of rasscf_df.json's two-singlet ammonia at beta = 3 Eh^-1, held
with the standard library alone to its case, its recorded bars and
checks, its guard (the outer loop's three starts and the fixed-weight
guard at the final weights), and its weights the weight function of its
energies; and, slow and with the `tools` group's PySCF, the guard
refusing its planted beta = 10, two fixed points (docs/rasscf.md, "Why
not water").
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
GENERATOR = ROOT / "tools" / "emit" / "dw_rasscf_reference.py"
REFERENCE = json.loads((DATA / "dw_rasscf_df.json").read_text())
FIXED = {
    c["name"]: c for c in json.loads((DATA / "rasscf_df.json").read_text())["cases"]
}

# The generator's bars: rasscf_reference.py's guard and uniqueness check,
# and the outer loop's stop.
BARS = {
    "weights_move": 1e-10,
    "spread_energy": 1e-7,
    "spread_weights": 1e-6,
    "minimum_gradient": 1e-8,
    "least_eigenvalue": 1e-3,
    "asymmetry": 1e-5,
    "own_casscf": 1e-9,
    "unique": 1e-7,
    "unique_converged": 3,
}
# --check-guard's timeout (docs/testing.md, "Slow cases").
SECONDS = 1200
# The weights against the function of the stored energies: the loop's
# stop, 1e-10, over the sums' rounding.
FUNCTION = 1e-9


def weights(beta: float, energies: list[float]) -> list[float]:
    """fb_mcscf::dynamic_weights' w_r = sech^2(beta (E_r - E_0)) normalized."""
    low = min(energies)
    s = [1.0 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / math.fsum(s) for x in s]


def test_the_reference_records_its_generator_case_and_bars():
    assert GENERATOR.is_file()
    assert "tools/emit/dw_rasscf_reference.py" in REFERENCE["provenance"]["command"]
    assert REFERENCE["bars"] == BARS
    # The fixed-weight two-singlet case, whose start the loop takes.
    case = FIXED[REFERENCE["case"]]
    assert case["weights"] == [0.5, 0.5] and "minimum" in case
    assert REFERENCE["aux_basis"] == case["aux_basis"]
    # beta = 3 alone: at 8, 6 and 5 the case has more than one fixed point
    # (docs/rasscf.md, "The references").
    assert [c["beta"] for c in REFERENCE["cases"]] == [3.0]


def test_each_fixed_point_is_its_weight_function_and_their_sum():
    for point in REFERENCE["cases"]:
        energies, w = point["energies"], point["weights"]
        assert len(energies) == len(w) == 2 and energies == sorted(energies)
        assert abs(math.fsum(w) - 1) < 1e-15
        off = max(
            abs(a - b) for a, b in zip(w, weights(point["beta"], energies), strict=True)
        )
        assert off < FUNCTION, point["beta"]
        assert (
            abs(
                math.fsum(x * e for x, e in zip(w, energies, strict=True))
                - point["energy"]
            )
            < 1e-12
        )
        # The lower root weighs more.
        assert w[0] > w[1]


def test_each_fixed_point_passed_its_guard_at_its_final_weights():
    for point in REFERENCE["cases"]:
        beta = point["beta"]
        assert point["gradient_norm"] <= BARS["minimum_gradient"], beta
        assert point["relaxed_least_eigenvalue"] > BARS["least_eigenvalue"], beta
        assert point["relaxed_asymmetry"] <= BARS["asymmetry"], beta
        checks = point["checks"]
        assert checks["weights_function"] < BARS["weights_move"], beta
        multi_start = checks["multi_start"]
        assert multi_start["energy"] <= BARS["spread_energy"], beta
        assert multi_start["weights"] <= BARS["spread_weights"], beta
        assert len(multi_start["outer_iterations"]) == 3, beta
        assert checks["fixed_weight"] <= BARS["unique"], beta
        assert checks["own_casscf"] <= BARS["own_casscf"], beta
        unique = checks["unique"]
        assert unique["spread"] <= BARS["unique"], beta
        assert unique["converged"] >= BARS["unique_converged"], beta


@pytest.mark.slow
def test_the_planted_two_fixed_points_are_refused_naming_the_spread():
    """`--check-guard`: beta = 10, whose outer loop reaches one fixed point
    from equal weights and another from the fixed-weight minimum at its
    weights, which the multi-start check refuses naming the spread."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    run = rerun(
        GENERATOR, "--check-guard", seconds=SECONDS, capture_output=True, text=True
    )
    assert (
        "refused: nh3_str2_631g_ras121_sa2 beta 10.0: no fixed point written"
        in run.stdout
    )
    assert "the outer loop's ends spread" in run.stdout
