"""mcscf/gpu/tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json, the
dynamically weighted QD-NEVPT2 Hessian's directional references (#3343):
the file held to its generator's schema, and every ladder recomputed from
its recorded gradients and judged again, with the standard library alone.
The generator runs the `free-breakfast` binary on a card, so no test here
reruns it.

Per variant: R0's weights are the sech^2 weights of its CASSCF energies,
the CASSCF converged at R0 and at every point, the guard's root and
active-space overlaps over 0.99. Per quantity and direction: the stencil
at h, h/2 and h/4 over the eight recorded gradients is the recorded
ladder, the noise floor 20 sigma_g (gain(h/2) + gain(h/4)) with sigma_g
the RMS of the recorded restarts' differences, every judged ratio in
(12.8, 19.2), every unjudged ladder settled, every error estimate under
5e-7 hartree/bohr^2; the full Hessian symmetric within its bars; and at
beta ~ 0 the H . v #3342's equal-weight golden's H v within the two bars.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
MRPT = ROOT / "mrpt" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
REF = json.loads(
    (DATA / "nevpt2_hessian_dw" / "h2co_skew_ccpvdz_sa3_dw.json").read_text()
)
GOLDENS = json.loads((MRPT / "qd_nevpt2" / "qd_nevpt2.json").read_text())
(GOLDEN,) = [c for c in GOLDENS["cases"] if c["name"] == REF["molecule"]]
FIXED = json.loads((DATA / "nevpt2_hessian" / "h2co_skew_ccpvdz_sa3.json").read_text())

ERROR_BAR = 5e-7
WINDOW = (12.8, 19.2)
FLOOR_FACTOR = 20.0
OFFSETS = (-2.0, -1.0, 1.0, 2.0)
WEIGHTS = (1 / 12, -8 / 12, 8 / 12, -1 / 12)
CASES = {c["variant"]: c for c in REF["cases"]}
# The rungs are ~1 and the gradients ~1e-2 over s ~ 1e-4: numpy's sums and
# these differ by rounding over s.
RECOMPUTE = 1e-9
ENTRIES = [
    (name, q, d)
    for name, c in CASES.items()
    for q in c["quantities"]
    for d in q["directions"]
]
IDS = [f"{n}-{q['scheme']}{q['state']}-d{d['direction']}" for n, q, d in ENTRIES]


def sech2_weights(beta: float, energies: list) -> list:
    low = min(energies)
    s = [1 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / sum(s) for x in s]


def gain(s: float) -> float:
    return math.sqrt(sum(w * w for w in WEIGHTS)) / s


def test_the_file_records_its_generator():
    provenance = REF["provenance"]
    assert "tools/emit/dw_qd_nevpt2_hessian_reference.py" in provenance["command"]
    assert (EMIT / "dw_qd_nevpt2_hessian_reference.py").is_file()
    assert provenance["card"] and provenance["revision"]
    assert REF["failures"] == []
    assert sorted(CASES) == ["dw", "full", "zero"]


def test_the_molecule_is_the_dynamically_weighted_golden():
    assert REF["molecule"] == "h2co_skew_ccpvdz_sa3_dw"
    assert REF["atoms"] == GOLDEN["atoms_bohr"] == FIXED["atoms"]
    assert (REF["basis"], REF["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert (REF["ncas"], REF["nelecas"], REF["nroots"]) == (3, 4, 3)
    assert CASES["dw"]["beta"] == CASES["full"]["beta"] == 3.0
    assert 0 < CASES["zero"]["beta"] <= 1e-9
    assert REF["steps"]["sc"] == FIXED["steps"]["sc"]["h"]
    assert sorted(REF["steps"]) == ["pc", "sc"]
    for c, h in REF["steps"].items():
        assert 0 < h <= 1e-2
        assert REF["ladders"][c] == [h, h / 2, h / 4]
        assert REF["displacements"][c] == sorted(
            {o * s for s in REF["ladders"][c] for o in OFFSETS}
        )
    assert REF["ratio_window"] == list(WINDOW)
    assert (REF["floor_factor"], REF["error_bar"]) == (FLOOR_FACTOR, ERROR_BAR)


def test_the_directions_are_orthonormal():
    n = 3 * len(REF["atoms"])
    dw = CASES["dw"]["directions"]
    assert len(dw) == 6 and all(len(v) == n for v in dw)
    for i, a in enumerate(dw):
        for j, b in enumerate(dw):
            dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
            assert abs(dot - (i == j)) < 1e-12
    assert CASES["zero"]["directions"] == dw[:1]
    eye = [[float(i == j) for j in range(n)] for i in range(n)]
    assert CASES["full"]["directions"] == eye


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_point_is_a_converged_guarded_fixed_point(name):
    case = CASES[name]
    energies, weights = case["casscf_energies"], case["weights"]
    assert energies == sorted(energies)
    for w, want in zip(weights, sech2_weights(case["beta"], energies), strict=True):
        assert abs(w - want) < 1e-9
    assert case["gradient_norm"] < REF["conv_tol_grad"]
    guard = case["guard"]
    assert guard["root_match"] > 0.99 and guard["active_overlap"] > 0.99
    assert guard["gradient_norm"] < REF["conv_tol_grad"]
    assert case["checks"]["self_overlap"] < 1e-8
    assert f"dynamic_weights_beta = {case['beta']!r}" in case["config"]
    assert f"response_tolerance = {REF['response_tolerance']!r}" in case["config"]
    for state in case["states"].values():
        assert max(state["response_residuals"]) <= REF["response_tolerance"]


def test_r0_is_the_golden_at_beta_3():
    for got, want in zip(CASES["dw"]["weights"], GOLDEN["weights"], strict=True):
        assert abs(got - want) < 1e-7
    assert 0.0 <= CASES["dw"]["checks"]["golden_weights"] < 1e-7


@pytest.mark.parametrize(("name", "quantity", "along"), ENTRIES, ids=IDS)
def test_each_ladder_is_its_gradients_stencil_and_settles(name, quantity, along):
    scheme = quantity["scheme"]
    h = quantity["step"]
    assert h == REF["steps"][scheme]
    points = dict(zip(REF["displacements"][scheme], along["points"], strict=True))
    noise = quantity["noise"]
    spread = [x for d in noise["differences"] for x in d]
    sigma = math.sqrt(math.fsum(x * x for x in spread) / len(spread))
    assert sigma == pytest.approx(noise["sigma_g"], rel=1e-9)
    floor = FLOOR_FACTOR * sigma * (gain(h / 2) + gain(h / 4))
    assert floor == pytest.approx(noise["floor"], rel=1e-9)
    n = len(along["hessian_direction"])
    for k, s in enumerate(REF["ladders"][scheme]):
        for i in range(n):
            want = (
                math.fsum(
                    w * points[o * s][i] for o, w in zip(OFFSETS, WEIGHTS, strict=True)
                )
                / s
            )
            assert abs(along["ladder"][k][i] - want) < RECOMPUTE
    assert along["hessian_direction"] == along["ladder"][-1]
    for i in range(n):
        coarse, middle, fine = (along["ladder"][k][i] for k in range(3))
        upper, lower = coarse - middle, middle - fine
        estimate, ratio = along["error_estimate"][i], along["ratios"][i]
        assert estimate < ERROR_BAR
        if abs(lower) <= floor:
            assert ratio is None and estimate == noise["floor"]
            assert abs(upper) < WINDOW[1] * floor
        else:
            assert ratio == pytest.approx(upper / lower, rel=1e-6)
            assert WINDOW[0] < ratio < WINDOW[1]
            assert estimate == pytest.approx(abs(lower), rel=1e-6)
    assert along["failures"] == []


def test_the_full_hessian_is_symmetric_within_its_bars():
    checks = CASES["full"]["checks"]
    (entry,) = CASES["full"]["quantities"]
    assert (entry["scheme"], entry["state"]) == ("pc", 0)
    columns = [d["hessian_direction"] for d in entry["directions"]]
    bars = [d["error_estimate"] for d in entry["directions"]]
    n = len(columns)
    for i in range(n):
        for j in range(n):
            # Column j is H e_j, so H[i][j] = columns[j][i].
            hij, hji = columns[j][i], columns[i][j]
            allowed = max(bars[j][i], bars[i][j])
            assert abs(hij - hji) <= allowed
            assert checks["hessian"][i][j] == pytest.approx(
                0.5 * (hij + hji), abs=1e-15
            )
            assert checks["bar"][i][j] == allowed
    assert checks["translation"] < 1e-6


def test_beta_zero_is_the_equal_weight_golden():
    zero = CASES["zero"]
    (entry,) = zero["quantities"]
    (along,) = entry["directions"]
    (state,) = [s for s in FIXED["sc"]["states"] if s["state"] == 0]
    assert (entry["scheme"], entry["state"]) == ("sc", 0)
    v = zero["directions"][0]
    for i, got in enumerate(along["hessian_direction"]):
        want = math.fsum(x * y for x, y in zip(state["hessian"][i], v, strict=True))
        bar = math.fsum(b * abs(y) for b, y in zip(state["bar"][i], v, strict=True))
        assert abs(got - want) <= along["error_estimate"][i] + bar
    golden = zero["checks"]["golden"]
    assert golden["passes"] and golden["worst_ratio"] <= 1.0
    assert golden["golden"] == "nevpt2_hessian/h2co_skew_ccpvdz_sa3.json"


def test_every_estimate_is_under_the_bar():
    worst = max(c["checks"]["error_estimate"] for c in CASES.values())
    assert worst < ERROR_BAR
