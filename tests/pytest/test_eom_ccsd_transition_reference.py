"""cc/gpu/tests/data/eom_ccsd_transition.json, the EOM-CCSD oscillator
strengths' generated references (`eom_ccsd_transition_reference.py`,
#3482): the file held to its inputs, the SHA-256 of each file it read
recomputed, each root's f to its moments, each degenerate group's sum to
its roots', each check the generator made to the issue's bars, with the
standard library alone; and, where PySCF is installed, to the generator's
own cases and constants. Nothing here recomputes an energy; the PySCF run
is the generator's, by hand.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CC_DATA = ROOT / "cc" / "gpu" / "tests" / "data"
REFERENCE = json.loads((CC_DATA / "eom_ccsd_transition.json").read_text())
# #3482's acceptance: the dense block's ω against PySCF's `EOMEESinglet`,
# and on H2 its ω and f against the FCI's.
BARS = {
    "h2o_sto3g_fc": {"omega_against_pyscf": 1e-8},
    "h2_ccpvdz": {"omega_against_fci": 1e-9, "strength_against_fci": 1e-8},
}


def test_the_inputs_are_the_files_it_read():
    assert (
        REFERENCE["generator"] == "cc/gpu/tests/data/eom_ccsd_transition_reference.py"
    )
    for path, digest in REFERENCE["inputs"].items():
        found = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        assert found == digest, f"{path} changed: rerun the generator"


def test_each_check_is_under_the_issues_bar():
    assert [c["name"] for c in REFERENCE["cases"]] == list(BARS)
    for case in REFERENCE["cases"]:
        name = case["name"]
        for key, bar in BARS[name].items():
            assert case["bars"][key] == bar, (name, key)
        assert set(case["found"]) == set(case["bars"]), name
        for key, bar in case["bars"].items():
            assert case["found"][key] < bar, (name, key)


def test_each_case_converged_and_states_its_config():
    roots = REFERENCE["roots"]
    assert REFERENCE["dipole_origin"] == [0.0, 0.0, 0.0]
    for case in REFERENCE["cases"]:
        name = case["name"]
        config = case["config"]
        assert config["eom"] == {
            "roots": roots,
            "tolerance": 1e-9,
            "properties": True,
        }, name
        assert config["ccsd"]["amplitude_tolerance"] == 1e-10, name
        assert config["ccsd"]["frozen_core"] == (case["frozen"] > 0), name
        assert config["ccsd_lambda"] == {"tolerance": 1e-10}, name
        v = case["ccsd_convergence"]
        assert abs(v["energy_change"]) < 1e-11, name
        assert v["amplitude_change"] < config["ccsd"]["amplitude_tolerance"], name
        assert abs(case["e_total"] - case["scf_energy"] - case["e_corr"]) < 1e-12


def test_each_strength_is_its_moments():
    roots = REFERENCE["roots"]
    for case in REFERENCE["cases"]:
        name = case["name"]
        omega = [r["omega"] for r in case["roots"]]
        assert len(omega) == roots and omega == sorted(omega) and omega[0] > 0, name
        for r in case["roots"]:
            moments = sum(a * b for a, b in zip(r["m0k"], r["mk0"], strict=True))
            assert abs(r["strength"] - 2 / 3 * r["omega"] * moments) < 1e-14, name


def test_the_groups_are_the_degenerate_roots():
    degenerate = REFERENCE["degenerate"]
    for case in REFERENCE["cases"]:
        name = case["name"]
        roots = case["roots"]
        flat = [k for g in case["groups"] for k in g["roots"]]
        assert flat == list(range(len(roots))), name
        for g in case["groups"]:
            ks = g["roots"]
            assert ks == list(range(ks[0], ks[-1] + 1)), name
            for a, b in itertools.pairwise(ks):
                assert roots[b]["omega"] - roots[a]["omega"] < degenerate, name
            total = sum(roots[k]["strength"] for k in ks)
            assert abs(g["strength"] - total) < 1e-14, name
        for g, h in zip(case["groups"], case["groups"][1:], strict=False):
            gap = roots[h["roots"][0]]["omega"] - roots[g["roots"][-1]]["omega"]
            assert gap >= degenerate, name


def test_h2_is_the_fcis():
    (h2,) = [c for c in REFERENCE["cases"] if c["name"] == "h2_ccpvdz"]
    fci = h2["fci"]
    for r, w in zip(h2["roots"], fci["omega"], strict=True):
        assert abs(r["omega"] - w) < BARS["h2_ccpvdz"]["omega_against_fci"]
    for g in h2["groups"]:
        theirs = sum(fci["strength"][k] for k in g["roots"])
        assert abs(g["strength"] - theirs) < BARS["h2_ccpvdz"]["strength_against_fci"]


def test_the_file_is_the_generators():
    pytest.importorskip("numpy", reason="the generator needs numpy")
    pytest.importorskip("pyscf", reason="the generator needs the tools group's PySCF")
    sys.path.insert(0, str(CC_DATA))
    import eom_ccsd_transition_reference as generator

    assert REFERENCE["roots"] == generator.ROOTS
    assert REFERENCE["degenerate"] == generator.DEGENERATE
    assert REFERENCE["davidson_tolerance"] == generator.DAVIDSON_TOL
    assert REFERENCE["inputs"] == generator.inputs()
    assert len(REFERENCE["cases"]) == len(generator.CASES)
    for ours, theirs in zip(REFERENCE["cases"], generator.CASES, strict=True):
        for key in ("name", "basis", "charge", "frozen"):
            assert ours[key] == theirs[key], (ours["name"], key)
        atoms = [{"symbol": s, "coord": list(c)} for s, c in theirs["atoms"]]
        assert ours["atoms"] == atoms, ours["name"]
        assert ours["config"]["ccsd"]["frozen_core"] == theirs["frozen_core"]
        assert ours["aux_basis"] == generator.BASES[theirs["basis"]][1]
