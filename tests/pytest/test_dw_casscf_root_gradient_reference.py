"""mcscf/gpu/tests/data/dw_qd_nevpt2/dw_casscf_root_gradients.json, each
dynamically weighted CASSCF root's d . grad E_s (#4229): the file held to
its generator's schema and to its source, `dw_qd_nevpt2.json`, with the
standard library alone. The file is a pure function of its source's
committed root energies, so each value is taken again here from them and
must be the file's to rounding: the five-point difference at h, the
three-point one, the five-point one at 2h, and the estimate |five(h) -
five(2h)| + noise / h, each under the source's error bar; the roots
matched along the stencil (|S_II| over 0.99), and R0's weights the sech^2
weights of its energies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "dw_qd_nevpt2"
REF = json.loads((DATA / "dw_casscf_root_gradients.json").read_text())
SOURCE = json.loads((DATA / "dw_qd_nevpt2.json").read_text())
CASES = REF["cases"]
IDS = [f"beta{c['beta']:g}" for c in CASES]
# The roots' match along the stencil, and R0's weights against its
# energies' sech^2 ones.
MATCH = 0.99
WEIGHTS = 1e-9


def test_the_file_records_its_source_and_generator():
    assert REF["source"] == "mcscf/gpu/tests/data/dw_qd_nevpt2/dw_qd_nevpt2.json"
    assert "dw_casscf_root_gradient_reference.py" in REF["provenance"]["command"]
    for key in ("direction", "step", "noise", "error_bar", "nroots", "ncas", "nelecas"):
        assert REF[key] == SOURCE[key], key
    atoms = [[a["symbol"], a["coord"]] for a in REF["atoms"]]
    assert atoms == SOURCE["atoms"]
    assert [c["beta"] for c in CASES] == [c["beta"] for c in SOURCE["cases"]]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_each_root_is_the_difference_of_its_sources_energies(case):
    (source,) = [c for c in SOURCE["cases"] if c["beta"] == case["beta"]]
    assert case["casscf_energies"] == source["casscf_energies"]
    series = {p["k"]: p["casscf_energies"] for p in source["displaced"]}
    h, noise = REF["step"], REF["noise"]
    assert len(case["gradient"]) == REF["nroots"]
    for s, got in enumerate(case["gradient"]):
        e = {k: v[s] for k, v in series.items()}
        five = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * h)
        three = (e[1] - e[-1]) / (2 * h)
        coarse = (e[-4] - 8 * e[-2] + 8 * e[2] - e[4]) / (24 * h)
        estimate = abs(five - coarse) + noise / h
        assert got["root"] == s
        for key, want in [
            ("directional", five),
            ("three_point", three),
            ("five_point_2h", coarse),
            ("error_estimate", estimate),
        ]:
            assert math.isclose(got[key], want, rel_tol=1e-12, abs_tol=1e-15), key
        assert got["error_estimate"] <= REF["error_bar"]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_roots_are_matched_and_weighted_by_their_energies(case):
    assert case["root_match"] > MATCH
    energies = case["casscf_energies"]
    low = min(energies)
    s = [1 / math.cosh(case["beta"] * (e - low)) ** 2 for e in energies]
    for w, want in zip(case["weights"], [x / sum(s) for x in s], strict=True):
        assert abs(w - want) <= WEIGHTS
