"""mcscf/gpu/tests/data/nevpt2_hessian_uniform/, the uniform PC-QD-NEVPT2
Hessian's directional references (#4882): each file's bytes pinned, each
held to its generator's schema, and every ladder recomputed from its
recorded gradients and judged again, with the standard library alone.
The generators (`dw_qd_nevpt2_hessian_reference.py --uniform`,
`open_shell_nevpt2_hessian_reference.py --uniform`) run the
`free-breakfast` binary on a card, so no test here reruns them.

Per case: the uniform space, PC alone, every QD state K = 0, 1, 2 along
six seeded orthonormal directions; R0's weights equal or the sech^2
weights at beta = 3, the CASSCF converged at R0 and at every point, the
guard's root and active-space overlaps over 0.99 (and the cation's every
point a coupled-Hessian minimum); R0's QD energies the uniform golden's
within 1e-7. Per quantity and direction: the stencil at h, h/2 and h/4
over the eight recorded gradients is the recorded ladder, the noise floor
20 sigma_g (gain(h/2) + gain(h/4)) with sigma_g the RMS of the recorded
restarts' differences, every judged ratio in (12.8, 19.2), every unjudged
ladder settled, every error estimate under 5e-7 hartree/bohr^2.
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
UNIFORM = json.loads(
    (MRPT / "qd_nevpt2_uniform" / "qd_nevpt2_uniform.json").read_text()
)
ENERGIES = {c["name"]: c["eigenvalues"] for c in UNIFORM["cases"]}

# Each file: its generator, the first 64 bits of its bytes' SHA-256 (a
# regeneration moves it, and the PR that regenerates says why), its
# golden molecule, its variants and each variant's beta (None: equal
# weights) and golden case.
FILES = {
    "h2co_skew_ccpvdz_sa3.json": {
        "generator": "dw_qd_nevpt2_hessian_reference.py",
        "sha256": "44a88acc1e4480e1",
        "golden": ("qd_nevpt2/qd_nevpt2.json", "h2co_skew_ccpvdz_sa3"),
        "variants": {
            "equal": (None, "h2co_skew_ccpvdz_sa3"),
            "beta3": (3.0, "h2co_skew_ccpvdz_sa3_dw"),
        },
        "space": ((0, 1), 3, 4),
    },
    "h2o_skew_cation_sto3g_sa3.json": {
        "generator": "open_shell_nevpt2_hessian_reference.py",
        "sha256": "62b3f2dbc83bce4b",
        "golden": ("qd_nevpt2/qd_nevpt2_open_shell.json", "h2o_skew_cation_sto3g_sa3"),
        "variants": {"uniform": (None, "h2o_skew_cation_sto3g_sa3")},
        "space": ((1, 2), 4, [3, 2]),
    },
}
ERROR_BAR = 5e-7
WINDOW = (12.8, 19.2)
FLOOR_FACTOR = 20.0
STABLE_CURVATURE = 1e-4
GOLDEN_ENERGIES = 1e-7
OFFSETS = (-2.0, -1.0, 1.0, 2.0)
WEIGHTS = (1 / 12, -8 / 12, 8 / 12, -1 / 12)
# The rungs are ~1 and the gradients ~1e-1 over s ~ 1e-4: numpy's sums and
# these differ by rounding over s.
RECOMPUTE = 1e-9
REFS = {
    name: json.loads((DATA / "nevpt2_hessian_uniform" / name).read_text())
    for name in FILES
}
ENTRIES = [
    (name, c["variant"], q, d)
    for name, ref in REFS.items()
    for c in ref["cases"]
    for q in c["quantities"]
    for d in q["directions"]
]
IDS = [f"{n[:4]}-{v}-pc{q['state']}-d{d['direction']}" for n, v, q, d in ENTRIES]


def gain(s: float) -> float:
    return math.sqrt(sum(w * w for w in WEIGHTS)) / s


def sech2_weights(beta: float, energies: list) -> list:
    low = min(energies)
    s = [1 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / sum(s) for x in s]


def golden_of(name: str) -> dict:
    path, case = FILES[name]["golden"]
    goldens = json.loads((MRPT / path).read_text())
    (golden,) = [c for c in goldens["cases"] if c["name"] == case]
    return golden


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_bytes_are_the_generators(name):
    path = DATA / "nevpt2_hessian_uniform" / name
    assert hashlib.sha256(path.read_bytes()).hexdigest()[:16] == FILES[name]["sha256"]


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_file_records_its_generator(name):
    ref, want = REFS[name], FILES[name]
    provenance = ref["provenance"]
    assert f"tools/emit/{want['generator']} --uniform" in provenance["command"]
    assert (EMIT / want["generator"]).is_file()
    assert provenance["card"] and provenance["revision"]
    assert provenance["backend"] == "CUDA"
    assert ref["failures"] == []
    assert ref["perturbers"] == "uniform"
    assert sorted(c["variant"] for c in ref["cases"]) == sorted(want["variants"])


@pytest.mark.parametrize("name", sorted(FILES))
def test_the_molecule_is_the_goldens(name):
    ref, want = REFS[name], FILES[name]
    golden = golden_of(name)
    assert ref["molecule"] == want["golden"][1]
    assert ref["atoms"] == golden["atoms_bohr"]
    (charge, multiplicity), ncas, nelecas = want["space"]
    assert (ref.get("charge", 0), ref.get("multiplicity", 1)) == (charge, multiplicity)
    assert (ref["ncas"], ref["nelecas"]) == (ncas, nelecas)
    (key,) = ref["steps"]
    h = ref["steps"][key]
    assert 0 < h <= 1e-2
    assert ref["ladders"][key] == [h, h / 2, h / 4]
    assert ref["displacements"][key] == sorted(
        {o * s for s in ref["ladders"][key] for o in OFFSETS}
    )
    assert ref["ratio_window"] == list(WINDOW)
    assert (ref["floor_factor"], ref["error_bar"]) == (FLOOR_FACTOR, ERROR_BAR)
    n = 3 * len(ref["atoms"])
    for case in ref["cases"]:
        v = case["directions"]
        assert len(v) == 6 and all(len(x) == n for x in v)
        for i, a in enumerate(v):
            for j, b in enumerate(v):
                dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
                assert abs(dot - (i == j)) < 1e-12
        got = sorted((q["scheme"], q["state"]) for q in case["quantities"])
        assert got == [("pc", k) for k in range(3)]


@pytest.mark.parametrize("name", sorted(FILES))
def test_every_point_is_a_converged_guarded_uniform_point(name):
    ref = REFS[name]
    for case in ref["cases"]:
        beta, golden = FILES[name]["variants"][case["variant"]]
        energies, weights = case["casscf_energies"], case["weights"]
        assert energies == sorted(energies)
        want = [1 / 3] * 3 if beta is None else sech2_weights(beta, energies)
        for w, x in zip(weights, want, strict=True):
            assert abs(w - x) < 1e-9
        config = case["config"]
        assert 'perturbers = "uniform"' in config and 'contraction = "pc"' in config
        # Every state from one run at fixed weights; the binary takes
        # `roots` at fixed weights alone, so at beta = 3 a run a state.
        roots = "roots = [0, 1, 2]" if beta is None else "root = 0"
        assert roots in config and "frozen_core" not in config
        assert ("dynamic_weights_beta" in config) == (beta is not None)
        assert f"response_tolerance = {ref['response_tolerance']!r}" in config
        assert case["gradient_norm"] < ref["conv_tol_grad"]
        guard = case["guard"]
        assert guard["root_match"] > 0.99 and guard["active_overlap"] > 0.99
        assert guard["gradient_norm"] < ref["conv_tol_grad"]
        if "curvature" in guard:
            assert guard["curvature"] > STABLE_CURVATURE
        checks = case["checks"]
        assert checks["self_overlap"] < 1e-8
        r0 = checks.get("r0", checks)
        assert r0["golden_energies"] < GOLDEN_ENERGIES
        assert max(r0["directional"].values()) < 1e-6
        for state in case["states"].values():
            for a, b in zip(state["eigenvalues"], ENERGIES[golden], strict=True):
                assert abs(a - b) < GOLDEN_ENERGIES
            residuals = state.get("response_residuals") or [state["response_residual"]]
            assert max(residuals) <= ref["response_tolerance"]


@pytest.mark.parametrize(("name", "variant", "quantity", "along"), ENTRIES, ids=IDS)
def test_each_ladder_is_its_gradients_stencil_and_settles(
    name, variant, quantity, along
):
    ref = REFS[name]
    (key,) = ref["steps"]
    h = quantity["step"]
    assert h == ref["steps"][key]
    points = dict(zip(ref["displacements"][key], along["points"], strict=True))
    noise = quantity["noise"]
    spread = [x for d in noise["differences"] for x in d]
    sigma = math.sqrt(math.fsum(x * x for x in spread) / len(spread))
    assert sigma == pytest.approx(noise["sigma_g"], rel=1e-9)
    floor = FLOOR_FACTOR * sigma * (gain(h / 2) + gain(h / 4))
    assert floor == pytest.approx(noise["floor"], rel=1e-9)
    n = len(along["hessian_direction"])
    for k, s in enumerate(ref["ladders"][key]):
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
