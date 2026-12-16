"""cc/gpu/tests/data/eom_ccsd_terms.json, the dense check of
`docs/eom_ccsd.md` (`eom_ccsd_dense.py`, #3480): each case's found values
under the bars the record states, its tie to the committed run whose SCF
the device cases load and to `ccsd_gradient.json`'s CCSD energy, and the
stored root's biorthonormality, with the standard library alone. Nothing
here recomputes an equation.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CC_DATA = ROOT / "cc" / "gpu" / "tests" / "data"
TERMS = json.loads((CC_DATA / "eom_ccsd_terms.json").read_text())
DATA = ROOT / "steps" / "tests" / "data"
RUN = DATA / "runs" / "h2o_ccpvdz"
# Both SCFs and both CCSDs stop at 1e-12 and 1e-11 Eh: ten times that.
ENERGY_BAR = 1e-9


def case(name: str) -> dict:
    (found,) = [c for c in TERMS["cases"] if c["name"] == name]
    return found


def flat(x) -> list[float]:
    return [y for z in x for y in flat(z)] if isinstance(x, list) else [x]


def test_every_case_met_its_bars():
    assert TERMS["generator"] == "cc/gpu/tests/data/eom_ccsd_dense.py"
    assert [c["name"] for c in TERMS["cases"]] == [
        "h2o_ccpvdz",
        "h2o_ccpvdz_fc",
        "h2_ccpvdz",
    ]
    for c in TERMS["cases"]:
        assert c["found"], c["name"]
        for key, value in c["found"].items():
            assert value < TERMS["bars"][key], (c["name"], key, value)


def test_the_water_is_the_loaded_runs():
    scf = json.loads((RUN / "scf.json").read_text())
    gradient = json.loads(
        (ROOT / "cc" / "gpu" / "tests" / "data" / "ccsd_gradient.json").read_text()
    )
    (ccsd,) = [c for c in gradient["cases"] if c["name"] == "h2o_ccpvdz"]
    for name in ("h2o_ccpvdz", "h2o_ccpvdz_fc"):
        assert abs(case(name)["scf_energy"] - scf["energy"]) < ENERGY_BAR, name
    water = case("h2o_ccpvdz")
    assert abs(water["ccsd_correlation_energy"] - ccsd["e_corr"]) < ENERGY_BAR


def test_the_roots_ascend_and_the_stored_pair_is_biorthonormal():
    for c in TERMS["cases"]:
        omega = c["omega"]
        assert omega == sorted(omega) and omega[0] > 0, c["name"]
    root = case("h2o_ccpvdz_fc")["arrays"]["root"]
    pairing = sum(
        a * b for a, b in zip(flat(root["l1"]), flat(root["r1"]), strict=True)
    )
    pairing += sum(
        a * b for a, b in zip(flat(root["l2"]), flat(root["r2"]), strict=True)
    )
    assert abs(pairing - 1.0) < 1e-12
    assert root["omega"] == case("h2o_ccpvdz_fc")["omega"][0]
