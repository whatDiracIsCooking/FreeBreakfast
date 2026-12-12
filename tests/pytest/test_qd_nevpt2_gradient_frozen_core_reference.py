"""mcscf/gpu/tests/data/qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json,
the frozen-core QD-NEVPT2 gradient's reference (#3794): the file held to its
generator's schema and recorded checks with the standard library alone. The
generator (`tools/emit/dw_qd_nevpt2_derivative_reference.py --case
frozen_core`) runs the `free-breakfast` binary on a card, so no test here
reruns it.

The skew H2CO SA-3 of `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3`, CAS(4,3),
equal weights, `[nevpt2] frozen_core = true` (the C and O 1s): R0's SC and
PC QD energies `qd_nevpt2_frozen_core.json`'s at 1e-7, the CASSCF
converged to 1e-10 at R0 and at every point, each root and H_eff state
matched along the stencil. Each directional gradient carries its
three-point value, its five-point value at 2h and an error estimate
|five(h) - five(2h)| + 1e-10 / h under 1e-6; each state's gradient is its
Hellmann-Feynman form and the overlap coupling is antisymmetric, both
within 1e-6.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
REF = json.loads(
    (DATA / "qd_nevpt2_gradient" / "h2co_skew_ccpvdz_sa3_frozen_core.json").read_text()
)
GOLDENS = json.loads((DATA / "qd_nevpt2" / "qd_nevpt2.json").read_text())
(GOLDEN,) = [c for c in GOLDENS["cases"] if c["name"] == REF["molecule"]]
FROZEN = json.loads(
    (DATA / "qd_nevpt2_gradient" / "qd_nevpt2_frozen_core.json").read_text()
)
(FROZEN_CASE,) = [c for c in FROZEN["cases"] if c["name"] == REF["molecule"]]
(FROZEN_GOLDEN,) = [v for v in FROZEN_CASE["variants"] if v["frozen_core"] == "auto"]

ERROR_BAR = 1e-6
GOLDEN_BAR = 1e-7
NOISE = 1e-10
CONV_TOL_GRAD = 1e-10
KEYS = {"directional", "three_point", "five_point_2h", "error_estimate"}
(CASE,) = REF["cases"]


def test_the_file_records_its_generator():
    provenance = REF["provenance"]
    command = provenance["command"]
    assert "tools/emit/dw_qd_nevpt2_derivative_reference.py" in command
    assert command.endswith("--case frozen_core")
    assert (EMIT / "dw_qd_nevpt2_derivative_reference.py").is_file()
    assert provenance["card"] and provenance["revision"]


def test_the_molecule_is_the_golden_with_its_core_frozen():
    assert REF["molecule"] == "h2co_skew_ccpvdz_sa3"
    assert REF["atoms"] == GOLDEN["atoms_bohr"]
    assert (REF["basis"], REF["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert (REF["ncas"], REF["nelecas"], REF["nroots"]) == (3, 4, 3)
    assert (CASE["frozen_core"], CASE["n_frozen"]) == (True, 2)
    assert FROZEN_GOLDEN["n_frozen"] == CASE["n_frozen"]
    assert REF["brute_force_pt2"] is None
    for c in ("sc", "pc"):
        assert "frozen_core = true" in CASE["configs"][c]
        assert "quasi_degenerate = true" in CASE["configs"][c]
        assert f'contraction = "{c}"' in CASE["configs"][c]


def test_the_direction_is_a_rigid_free_unit_vector():
    d = REF["direction"]
    xyz = [r for _, r in REF["atoms"]]
    assert len(d) == len(xyz) and all(len(r) == 3 for r in d)
    assert abs(sum(x * x for r in d for x in r) - 1) < 1e-12
    centroid = [sum(r[k] for r in xyz) / len(xyz) for k in range(3)]
    for k in range(3):
        assert abs(sum(r[k] for r in d)) < 1e-12
    for i, j in ((1, 2), (2, 0), (0, 1)):
        torque = sum(
            (r[i] - centroid[i]) * v[j] - (r[j] - centroid[j]) * v[i]
            for r, v in zip(xyz, d, strict=True)
        )
        assert abs(torque) < 1e-12
    assert REF["points"] == [-4, -2, -1, 1, 2, 4]
    assert 0 < REF["step"] <= 5e-3
    assert (REF["noise"], REF["error_bar"]) == (NOISE, ERROR_BAR)


def test_every_point_is_a_converged_fixed_point_at_equal_weights():
    for point in [CASE, *CASE["displaced"]]:
        energies, weights = point["casscf_energies"], point["weights"]
        assert len(energies) == len(weights) == REF["nroots"]
        assert energies == sorted(energies)
        assert all(abs(w - 1 / 3) < 1e-15 for w in weights)
        assert point["gradient_norm"] < CONV_TOL_GRAD
    assert [p["k"] for p in CASE["displaced"]] == REF["points"]
    for p in CASE["displaced"]:
        assert p["root_match"] > 0.99
        assert p["state_match"]["sc"] > 0.99 and p["state_match"]["pc"] > 0.99


def test_r0s_qd_states_are_an_eigensystem():
    n = REF["nroots"]
    for c in ("sc", "pc"):
        heff, energies, vectors = (CASE[c][k] for k in ("heff", "energies", "vectors"))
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
    assert CASE["sc"]["dropped"] is None
    assert len(CASE["pc"]["dropped"]) == n


def test_r0_is_the_frozen_core_golden():
    for c in ("sc", "pc"):
        for got, want in zip(
            CASE[c]["energies"], FROZEN_GOLDEN[c]["eigenvalues"], strict=True
        ):
            assert abs(got - want) < GOLDEN_BAR
    for key, miss in CASE["checks"]["golden"].items():
        assert 0.0 <= miss < GOLDEN_BAR, key


@pytest.mark.parametrize("c", ["sc", "pc"])
def test_the_differences_are_within_their_bar(c):
    n = REF["nroots"]
    floor = NOISE / REF["step"]
    gradient = CASE[c]["gradient"]
    heff, overlap = CASE[c]["heff_coupling"], CASE[c]["overlap_coupling"]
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
        assert 0.0 <= CASE["checks"][f"{c}_{key}"] < ERROR_BAR
    assert 0.0 <= CASE["checks"]["self_overlap"] < 1e-8
    assert CASE["checks"]["error_estimate"] < ERROR_BAR
