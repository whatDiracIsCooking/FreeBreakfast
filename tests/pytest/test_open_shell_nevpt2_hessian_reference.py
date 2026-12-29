"""mcscf/gpu/tests/data/nevpt2_hessian_open_shell/h2o_skew_cation_sto3g.json,
the doublet's NEVPT2 Hessian references (#4157): the file's bytes pinned,
the file held to its generator's schema, and every ladder recomputed from
its recorded gradients and judged again, with the standard library alone.
The generator runs the `free-breakfast` binary on a card, so no test here
reruns it.

Per variant: the skew water cation of #3335's references, R0's weights
equal, the CASSCF converged at R0 and at every point, the guard's root and
active-space overlaps over 0.99 and every point's coupled orbital-CI
Hessian's least eigenvalue over its STABLE_CURVATURE (a minimum, #3712).
Per quantity and direction: the stencil at h, h/2 and h/4 over the eight
recorded gradients is the recorded ladder, the noise floor 20 sigma_g
(gain(h/2) + gain(h/4)) with sigma_g the RMS of the recorded restarts'
differences, every judged ratio in (12.8, 19.2), every unjudged ladder
settled, every error estimate under 5e-7 hartree/bohr^2; and each
one-root Hessian symmetric within its bars.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
MRPT = ROOT / "mrpt" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
FILE = DATA / "nevpt2_hessian_open_shell" / "h2o_skew_cation_sto3g.json"
REF = json.loads(FILE.read_text())
GOLDENS = json.loads((MRPT / "qd_nevpt2" / "qd_nevpt2_open_shell.json").read_text())
(GOLDEN,) = [c for c in GOLDENS["cases"] if c["name"] == REF["molecule"]]
GRADIENTS = json.loads(
    (
        MRPT / "nevpt2_gradient_open_shell" / "nevpt2_gradient_open_shell.json"
    ).read_text()
)

# The generator's bytes, by their SHA-256's first 64 bits: a regeneration
# moves it, and the PR that regenerates says why.
SHA256 = "44eb3a1a1b8b9b42"
ERROR_BAR = 5e-7
WINDOW = (12.8, 19.2)
FLOOR_FACTOR = 20.0
STABLE_CURVATURE = 1e-4
OFFSETS = (-2.0, -1.0, 1.0, 2.0)
WEIGHTS = (1 / 12, -8 / 12, 8 / 12, -1 / 12)
CASES = {c["variant"]: c for c in REF["cases"]}
# The rungs are ~1 and the gradients ~1e-1 over s ~ 1e-3: numpy's sums and
# these differ by rounding over s.
RECOMPUTE = 1e-9
ENTRIES = [
    (name, q, d)
    for name, c in CASES.items()
    for q in c["quantities"]
    for d in q["directions"]
]
IDS = [f"{n}-{q['scheme']}{q['state']}-d{d['direction']}" for n, q, d in ENTRIES]


def gain(s: float) -> float:
    return math.sqrt(sum(w * w for w in WEIGHTS)) / s


def test_the_bytes_are_the_generators():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest()[:16] == SHA256


def test_the_file_records_its_generator():
    provenance = REF["provenance"]
    assert "tools/emit/open_shell_nevpt2_hessian_reference.py" in provenance["command"]
    assert (EMIT / "open_shell_nevpt2_hessian_reference.py").is_file()
    assert provenance["card"] and provenance["revision"]
    assert provenance["backend"] == "CUDA"
    assert REF["failures"] == []
    assert sorted(CASES) == ["qd", "ss"]
    for case in CASES.values():
        assert case["config"].startswith('output = "fbf_output"')


def test_the_molecule_is_the_doublet_of_the_gradients_references():
    assert REF["molecule"] == "h2o_skew_cation_sto3g_sa3"
    assert REF["atoms"] == GOLDEN["atoms_bohr"] == GRADIENTS["atoms"]
    assert (REF["charge"], REF["multiplicity"]) == (1, 2)
    assert (REF["basis"], REF["aux_basis"]) == ("sto-3g", "cc-pvdz-jkfit")
    assert (REF["ncas"], REF["nelecas"]) == (4, [3, 2])
    assert REF["nelecas"] == GRADIENTS["nelecas"] == GOLDEN["nelecas_alpha_beta"]
    assert (CASES["ss"]["nroots"], CASES["qd"]["nroots"]) == (1, 3)
    assert not CASES["ss"]["quasi_degenerate"] and CASES["qd"]["quasi_degenerate"]
    assert sorted(REF["steps"]) == ["qd", "ss"]
    assert REF["steps"]["qd"] < REF["steps"]["ss"]
    for c, h in REF["steps"].items():
        assert 0 < h <= 1e-2
        assert REF["ladders"][c] == [h, h / 2, h / 4]
        assert REF["displacements"][c] == sorted(
            {o * s for s in REF["ladders"][c] for o in OFFSETS}
        )
    assert REF["ratio_window"] == list(WINDOW)
    assert (REF["floor_factor"], REF["error_bar"]) == (FLOOR_FACTOR, ERROR_BAR)
    assert REF["stable_curvature"] == STABLE_CURVATURE


def test_the_directions():
    n = 3 * len(REF["atoms"])
    qd = CASES["qd"]["directions"]
    assert len(qd) == 6 and all(len(v) == n for v in qd)
    for i, a in enumerate(qd):
        for j, b in enumerate(qd):
            dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
            assert abs(dot - (i == j)) < 1e-12
    eye = [[float(i == j) for j in range(n)] for i in range(n)]
    assert CASES["ss"]["directions"] == eye
    quantities = {
        name: sorted((q["scheme"], q["state"]) for q in c["quantities"])
        for name, c in CASES.items()
    }
    assert quantities["ss"] == [("pc", 0), ("sc", 0)]
    assert quantities["qd"] == [(c, k) for c in ("pc", "sc") for k in range(3)]


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_point_is_a_converged_guarded_minimum(name):
    case = CASES[name]
    energies, weights = case["casscf_energies"], case["weights"]
    assert energies == sorted(energies)
    assert weights == [1 / len(energies)] * len(energies)
    assert case["gradient_norm"] < REF["conv_tol_grad"]
    guard = case["guard"]
    assert guard["root_match"] > 0.99 and guard["active_overlap"] > 0.99
    assert guard["gradient_norm"] < REF["conv_tol_grad"]
    assert guard["curvature"] > STABLE_CURVATURE
    checks = case["checks"]
    assert checks["self_overlap"] < 1e-8
    assert max(checks["r0"]["directional"].values()) < GRADIENTS["error_bar"]
    if case["quasi_degenerate"]:
        assert checks["r0"]["golden_energies"] < 1e-7
    assert "charge = 1\nmultiplicity = 2\n" in case["config"]
    assert f"response_tolerance = {REF['response_tolerance']!r}" in case["config"]
    for state in case["states"].values():
        assert state["response_residual"] <= REF["response_tolerance"]


@pytest.mark.parametrize(("name", "quantity", "along"), ENTRIES, ids=IDS)
def test_each_ladder_is_its_gradients_stencil_and_settles(name, quantity, along):
    h = quantity["step"]
    assert h == REF["steps"][name]
    points = dict(zip(REF["displacements"][name], along["points"], strict=True))
    noise = quantity["noise"]
    spread = [x for d in noise["differences"] for x in d]
    sigma = math.sqrt(math.fsum(x * x for x in spread) / len(spread))
    assert sigma == pytest.approx(noise["sigma_g"], rel=1e-9)
    floor = FLOOR_FACTOR * sigma * (gain(h / 2) + gain(h / 4))
    assert floor == pytest.approx(noise["floor"], rel=1e-9)
    n = len(along["hessian_direction"])
    for k, s in enumerate(REF["ladders"][name]):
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


@pytest.mark.parametrize("scheme", ["sc", "pc"])
def test_each_one_root_hessian_is_symmetric_within_its_bars(scheme):
    (entry,) = [q for q in CASES["ss"]["quantities"] if q["scheme"] == scheme]
    checks = entry["symmetry"]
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


def test_every_estimate_is_under_the_bar():
    worst = max(c["checks"]["error_estimate"] for c in CASES.values())
    assert worst < ERROR_BAR
