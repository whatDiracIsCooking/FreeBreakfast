"""mcscf/gpu/tests/data/dw_qd_nevpt2/dw_qd_nevpt2.json, the dynamically
weighted QD-NEVPT2 gradient's and coupling's references (#3310): the file
held to its generator's schema and recorded checks with the standard
library alone. The generator runs the `free-breakfast` binary on a card,
so no test here reruns it.

Per beta: R0's weights are the sech^2 weights of its CASSCF energies, the
CASSCF converged to 1e-10 at R0 and at every point, each root and QD
state matched along the stencil; at beta = 3 the weights and SC's and
PC's QD energies are qd_nevpt2.json's dynamically weighted golden's at
1e-7. Each directional gradient and coupling carries its three-point
value, its five-point value at 2h and an error estimate |five(h) -
five(2h)| + 1e-10 / h under 1e-6; the overlap coupling is antisymmetric
and each QD gradient is its Hellmann-Feynman form, both within 1e-6.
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
REF = json.loads((DATA / "dw_qd_nevpt2" / "dw_qd_nevpt2.json").read_text())
GOLDENS = json.loads((MRPT / "qd_nevpt2" / "qd_nevpt2.json").read_text())
(GOLDEN,) = [c for c in GOLDENS["cases"] if c["name"] == REF["molecule"]]

BETAS = [3.0, 10.0]
ERROR_BAR = 1e-6
NOISE = 1e-10
GOLDEN_BAR = 1e-7
CONV_TOL_GRAD = 1e-10
# The CASSCF's weights against its energies' sech^2 ones.
WEIGHTS = 1e-9
KEYS = {"directional", "three_point", "five_point_2h", "error_estimate"}
CASES = REF["cases"]
IDS = [f"beta{c['beta']:g}" for c in CASES]


def sech2_weights(beta: float, energies: list) -> list:
    low = min(energies)
    s = [1 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / sum(s) for x in s]


def test_the_file_records_its_generator():
    provenance = REF["provenance"]
    assert "tools/emit/dw_qd_nevpt2_derivative_reference.py" in provenance["command"]
    assert (EMIT / "dw_qd_nevpt2_derivative_reference.py").is_file()
    assert provenance["card"] and provenance["revision"]
    assert [c["beta"] for c in CASES] == BETAS


def test_the_molecule_is_the_dynamically_weighted_golden():
    assert REF["molecule"] == "h2co_skew_ccpvdz_sa3_dw"
    assert REF["atoms"] == GOLDEN["atoms_bohr"]
    assert (REF["basis"], REF["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert (REF["ncas"], REF["nelecas"], REF["nroots"]) == (3, 4, 3)
    assert GOLDEN["dynamic_weights_beta"] == BETAS[0]
    assert REF["brute_force_pt2"] is None


def test_the_direction_is_a_rigid_free_unit_vector():
    d = REF["direction"]
    xyz = [r for _, r in REF["atoms"]]
    assert len(d) == len(xyz) and all(len(r) == 3 for r in d)
    assert abs(sum(x * x for r in d for x in r) - 1) < 1e-12
    centroid = [sum(r[k] for r in xyz) / len(xyz) for k in range(3)]
    for k in range(3):
        assert abs(sum(r[k] for r in d)) < 1e-12
    for i, j in ((1, 2), (2, 0), (0, 1)):
        # The angular momentum of d about the centroid, component k.
        torque = sum(
            (r[i] - centroid[i]) * v[j] - (r[j] - centroid[j]) * v[i]
            for r, v in zip(xyz, d, strict=True)
        )
        assert abs(torque) < 1e-12
    assert REF["points"] == [-4, -2, -1, 1, 2, 4]
    assert 0 < REF["step"] <= 5e-3
    assert (REF["noise"], REF["error_bar"]) == (NOISE, ERROR_BAR)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_every_point_is_a_converged_fixed_point(case):
    beta = case["beta"]
    for point in [case, *case["displaced"]]:
        energies, weights = point["casscf_energies"], point["weights"]
        assert len(energies) == len(weights) == REF["nroots"]
        assert energies == sorted(energies)
        assert abs(sum(weights) - 1) < 1e-12
        for w, want in zip(weights, sech2_weights(beta, energies), strict=True):
            assert abs(w - want) < WEIGHTS
        assert point["gradient_norm"] < CONV_TOL_GRAD
    assert [p["k"] for p in case["displaced"]] == REF["points"]
    for p in case["displaced"]:
        assert p["root_match"] > 0.99
        assert p["state_match"]["sc"] > 0.99 and p["state_match"]["pc"] > 0.99
    for c in ("sc", "pc"):
        assert f"dynamic_weights_beta = {beta!r}" in case["configs"][c]
        assert f'contraction = "{c}"' in case["configs"][c]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_r0s_qd_states_are_an_eigensystem(case):
    n = REF["nroots"]
    for c in ("sc", "pc"):
        heff, energies, vectors = (case[c][k] for k in ("heff", "energies", "vectors"))
        assert energies == sorted(energies)
        for i in range(n):
            for j in range(n):
                assert heff[i][j] == heff[j][i]
                dot = sum(a * b for a, b in zip(vectors[i], vectors[j], strict=True))
                assert abs(dot - (i == j)) < 1e-12
        for k in range(n):
            for i in range(n):
                hv = sum(heff[i][j] * vectors[k][j] for j in range(n))
                assert abs(hv - energies[k] * vectors[k][i]) < 1e-10
    assert case["sc"]["dropped"] is None
    assert len(case["pc"]["dropped"]) == n


def test_r0_is_the_golden_at_beta_3():
    (case,) = [c for c in CASES if c["beta"] == GOLDEN["dynamic_weights_beta"]]
    for got, want in zip(case["weights"], GOLDEN["weights"], strict=True):
        assert abs(got - want) < GOLDEN_BAR
    for c in ("sc", "pc"):
        for got, want in zip(
            case[c]["energies"], GOLDEN[c]["eigenvalues"], strict=True
        ):
            assert abs(got - want) < GOLDEN_BAR
    for key, miss in case["checks"]["golden"].items():
        assert 0.0 <= miss < GOLDEN_BAR, key


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_differences_are_within_their_bar(case):
    n = REF["nroots"]
    floor = NOISE / REF["step"]
    for c in ("sc", "pc"):
        gradient = case[c]["gradient"]
        heff, overlap = case[c]["heff_coupling"], case[c]["overlap_coupling"]
        assert [g["state"] for g in gradient] == list(range(n))
        pairs = [(p, q) for p in range(n) for q in range(p + 1, n)]
        assert [(h["bra"], h["ket"]) for h in heff] == pairs
        ordered = [(p, q) for p in range(n) for q in range(n) if p != q]
        assert [(o["bra"], o["ket"]) for o in overlap] == ordered
        for r in gradient + heff + overlap:
            assert KEYS <= set(r)
            want = abs(r["directional"] - r["five_point_2h"]) + floor
            assert r["error_estimate"] == pytest.approx(want, abs=1e-15)
            assert r["error_estimate"] < ERROR_BAR
        for g in gradient:
            assert abs(g["directional"] - g["hellmann_feynman"]) < ERROR_BAR
        by_pair = {(o["bra"], o["ket"]): o["directional"] for o in overlap}
        for p, q in pairs:
            assert abs(by_pair[p, q] + by_pair[q, p]) < ERROR_BAR
        for key in ("hellmann_feynman", "antisymmetry"):
            assert 0.0 <= case["checks"][f"{c}_{key}"] < ERROR_BAR
    assert 0.0 <= case["checks"]["self_overlap"] < 1e-8
    assert case["checks"]["error_estimate"] < ERROR_BAR
