"""steps/tests/data/rohf_stability.json, the ROHF orbital Hessian's
generated reference (`rohf_stability_reference.py`, #2513), and the
ROHF -> UHF check's beside it (#2990): its generator
and stops, its tie to the committed runs whose SCF the device case loads,
and the bar's quantities, with the standard library alone. Nothing here
recomputes a Hessian.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "steps" / "tests" / "data"
REFERENCE = json.loads((DATA / "rohf_stability.json").read_text())
CASES = {"h2o_cation_ccpvdz": (1, 2, 5, 4), "ch2_ccpvdz": (0, 3, 5, 3)}
# The fixtures' SCF and PySCF's stop at 1e-12 Eh.
ENERGY_BAR = 1e-9


def test_the_file_records_its_generator_and_stops():
    assert "rohf_stability_reference.py" in REFERENCE["provenance"]["command"]
    assert REFERENCE["conv_tol"] == 1e-12
    assert REFERENCE["conv_tol_grad"] == 1e-10
    assert set(REFERENCE["cases"]) == set(CASES)


def test_each_case_is_its_loaded_run():
    for name, (charge, multiplicity, n_alpha, n_beta) in CASES.items():
        case = REFERENCE["cases"][name]
        assert (case["charge"], case["multiplicity"]) == (charge, multiplicity)
        assert (case["n_alpha"], case["n_beta"]) == (n_alpha, n_beta)
        assert (case["basis"], case["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
        toml = (DATA / "runs" / f"{name}.toml").read_text()
        assert (
            f"charge = {charge}\n" in toml
            and f"multiplicity = {multiplicity}\n" in toml
        )
        scf = json.loads((DATA / "runs" / name / "scf.json").read_text())
        assert (scf["n_alpha"], scf["n_beta"]) == (n_alpha, n_beta)
        assert abs(scf["energy"] - case["energy"]) < ENERGY_BAR


def test_the_bars_quantities_are_recorded():
    for name, case in REFERENCE["cases"].items():
        n, a, b = case["nao"], case["n_alpha"], case["n_beta"]
        assert case["rotations"] == (n - b) * b + (n - a) * (a - b), name
        assert case["uhf_rotations"] == (n - a) * a + (n - b) * b, name
        for kind in ("rohf", "uhf"):
            lowest = case[kind]
            values = lowest["eigenvalues"]
            assert len(values) == len(lowest["gaps"]) == 3, (name, kind)
            assert values == sorted(values), (name, kind)
            assert 0 < values[0] < lowest["largest"], f"{name}, {kind}: stable"
            assert all(g > 0 for g in lowest["gaps"]), (name, kind)
