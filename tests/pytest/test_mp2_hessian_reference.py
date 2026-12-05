"""steps/tests/data/mp2_hessian.json, the DF-MP2 Hessian's generated
references (`mp2_hessian_reference.py`, #2624): its shape, its keys and the
bars its generator recorded, with the standard library alone. Nothing here
recomputes a difference.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "steps" / "tests" / "data"
REFERENCE = json.loads((DATA / "mp2_hessian.json").read_text())
GRADIENT = {
    c["name"]: c for c in json.loads((DATA / "mp2_gradient.json").read_text())["cases"]
}

# The issue's bars, by analysis (the generator's docstring).
BARS = {
    "gradient_minus_json": 1e-7,
    "unrelaxed_minus_json": 1e-8,
    "hessian_plain_gap": 1e-5,
    "asymmetry": 2e-7,
    "sum_rule": 2e-7,
}
DENSITY_CASES = {"h2o_ccpvdz", "h2o_ccpvdz_fc"}
CASES = REFERENCE["cases"]


def shape(value) -> tuple:
    out = []
    while isinstance(value, list):
        out.append(len(value))
        value = value[0]
    return tuple(out)


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    major = raw[6]
    width = 2 if major == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def test_the_file_records_its_generator_and_bars():
    assert REFERENCE["bars"] == BARS
    assert REFERENCE["steps"] == [1e-3, 2e-3]
    assert "mp2_hessian_reference.py" in REFERENCE["command"]
    assert REFERENCE["conv_tol"] == 1e-12
    assert REFERENCE["km_per_mol"] == pytest.approx(974.88, abs=0.01)


def test_the_cases_are_the_gradient_references():
    assert [c["name"] for c in CASES] == list(GRADIENT)
    for case in CASES:
        ref = GRADIENT[case["name"]]
        for key in ("atoms", "basis", "aux_basis", "charge", "frozen", "nao"):
            assert case[key] == ref[key], (case["name"], key)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_each_case_has_its_shapes(case):
    natm = len(case["atoms"])
    n = 3 * natm
    assert shape(case["gradient"]) == (natm, 3)
    assert shape(case["dipole"]) == (3,)
    for key in ("hessian", "hessian_h1", "hessian_h2"):
        assert shape(case[key]) == (n, n), key
    for key in ("dipole_derivative", "dipole_derivative_h1", "dipole_derivative_h2"):
        assert shape(case[key]) == (n, 3), key
    modes = n - 5 if natm == 2 else n - 6
    assert len(case["frequencies"]) == modes
    assert len(case["intensities"]) == modes
    assert case["frequencies"] == sorted(case["frequencies"])
    assert all(i >= 0.0 for i in case["intensities"])
    if case["name"] in DENSITY_CASES:
        header = npy_header(DATA / case["unrelaxed_derivative"])
        assert header["descr"] == "<f8"
        assert header["fortran_order"] is True
        assert header["shape"] == (case["nao"], case["nao"], n)
    else:
        assert "unrelaxed_derivative" not in case


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_each_case_met_the_bars(case):
    found = case["found"]
    for key, bar in BARS.items():
        if key == "unrelaxed_minus_json" and case["name"] not in DENSITY_CASES:
            assert key not in found
            continue
        assert 0.0 <= found[key] < bar, (key, found[key], bar)
    # The Richardson combination is the one the file says it is.
    for row, fine, coarse in zip(
        case["hessian"], case["hessian_h1"], case["hessian_h2"], strict=True
    ):
        for h, f, c in zip(row, fine, coarse, strict=True):
            assert h == pytest.approx((4.0 * f - c) / 3.0, abs=1e-12)
