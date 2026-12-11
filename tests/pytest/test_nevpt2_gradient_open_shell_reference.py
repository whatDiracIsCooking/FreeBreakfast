"""mcscf/gpu/tests/data/nevpt2_gradient_open_shell/
nevpt2_gradient_open_shell.json, the open-shell doublet's NEVPT2 gradient
references (#3761): the file held to its generator's schema and recorded
checks with the standard library alone. The generator
(`tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell`) runs
the `free-breakfast` binary on a card, so no test here reruns it.

The skew water cation of `qd_nevpt2_open_shell.json`'s
`h2o_skew_cation_sto3g_sa3`, CAS(5,4) at N_alpha = 3, N_beta = 2: SS over
one root and QD over the golden's SA-3 at equal weights, its weights and
SC's and PC's QD energies the golden's at 1e-7 at R0, SC and PC each,
the CASSCF converged to 1e-10 at R0 and at every point,
each root (and under QD each H_eff state) matched along the stencil. Each
directional gradient carries its three-point value, its five-point value
at 2h and an error estimate |five(h) - five(2h)| + 1e-10 / h under 1e-6;
under QD each state's gradient is its Hellmann-Feynman form and the
overlap coupling is antisymmetric, both within 1e-6.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
REF = json.loads(
    (
        DATA / "nevpt2_gradient_open_shell" / "nevpt2_gradient_open_shell.json"
    ).read_text()
)
GOLDENS = json.loads((DATA / "qd_nevpt2" / "qd_nevpt2_open_shell.json").read_text())
(GOLDEN,) = [c for c in GOLDENS["cases"] if c["name"] == REF["molecule"]]

ERROR_BAR = 1e-6
GOLDEN_BAR = 1e-7
NOISE = 1e-10
CONV_TOL_GRAD = 1e-10
KEYS = {"directional", "three_point", "five_point_2h", "error_estimate"}
CASES = REF["cases"]
IDS = [c["variant"] for c in CASES]


def test_the_file_records_its_generator():
    provenance = REF["provenance"]
    assert provenance["command"].endswith(
        "tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell"
    )
    assert (EMIT / "dw_qd_nevpt2_derivative_reference.py").is_file()
    assert provenance["card"] and provenance["revision"]
    assert [(c["variant"], c["nroots"]) for c in CASES] == [("ss", 1), ("qd", 3)]


def test_the_molecule_is_the_open_shell_golden():
    assert REF["molecule"] == "h2o_skew_cation_sto3g_sa3"
    assert REF["atoms"] == GOLDEN["atoms_bohr"]
    assert (REF["charge"], REF["multiplicity"]) == (1, 2)
    assert (REF["basis"], REF["aux_basis"]) == ("sto-3g", "cc-pvdz-jkfit")
    assert REF["ncas"] == GOLDEN["ncas"] == 4
    assert REF["nelecas"] == GOLDEN["nelecas_alpha_beta"] == [3, 2]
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
    n = case["nroots"]
    for point in [case, *case["displaced"]]:
        energies, weights = point["casscf_energies"], point["weights"]
        assert len(energies) == len(weights) == n
        assert energies == sorted(energies)
        assert all(abs(w - 1 / n) < 1e-12 for w in weights)
        assert point["gradient_norm"] < CONV_TOL_GRAD
    assert [p["k"] for p in case["displaced"]] == REF["points"]
    for p in case["displaced"]:
        assert p["root_match"] > 0.99
        if n > 1:
            assert p["state_match"]["sc"] > 0.99 and p["state_match"]["pc"] > 0.99
        else:
            assert "state_match" not in p
    qd = "true" if n > 1 else "false"
    for c in ("sc", "pc"):
        config = case["configs"][c]
        assert "charge = 1\nmultiplicity = 2\n" in config
        assert f"nroots = {n}\n" in config and "dynamic_weights_beta" not in config
        assert f"quasi_degenerate = {qd}\n" in config
        assert f'contraction = "{c}"' in config


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_r0s_states(case):
    n = case["nroots"]
    for c in ("sc", "pc"):
        energies = case[c]["energies"]
        assert len(energies) == n and energies == sorted(energies)
        if n == 1:
            assert set(case[c]) == {"energies", "dropped", "gradient"}
            continue
        heff, vectors = case[c]["heff"], case[c]["vectors"]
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
    if n == 1:
        assert "golden" not in case["checks"]
        return
    assert GOLDEN["nroots"] == n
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
    n = case["nroots"]
    floor = NOISE / REF["step"]
    for c in ("sc", "pc"):
        gradient = case[c]["gradient"]
        assert [g["state"] for g in gradient] == list(range(n))
        couplings = []
        if n > 1:
            heff, overlap = case[c]["heff_coupling"], case[c]["overlap_coupling"]
            pairs = [(p, q) for p in range(n) for q in range(p + 1, n)]
            assert [(h["bra"], h["ket"]) for h in heff] == pairs
            ordered = [(p, q) for p in range(n) for q in range(n) if p != q]
            assert [(o["bra"], o["ket"]) for o in overlap] == ordered
            couplings = heff + overlap
            for g in gradient:
                assert abs(g["directional"] - g["hellmann_feynman"]) < ERROR_BAR
            by_pair = {(o["bra"], o["ket"]): o["directional"] for o in overlap}
            for p, q in pairs:
                assert abs(by_pair[p, q] + by_pair[q, p]) < ERROR_BAR
            for key in ("hellmann_feynman", "antisymmetry"):
                assert 0.0 <= case["checks"][f"{c}_{key}"] < ERROR_BAR
        for r in gradient + couplings:
            assert KEYS <= set(r)
            want = abs(r["directional"] - r["five_point_2h"]) + floor
            assert r["error_estimate"] == pytest.approx(want, abs=1e-15)
            assert r["error_estimate"] < ERROR_BAR
    assert 0.0 <= case["checks"]["self_overlap"] < 1e-8
    assert case["checks"]["error_estimate"] < ERROR_BAR
