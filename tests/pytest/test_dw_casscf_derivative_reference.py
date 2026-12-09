"""mcscf/gpu/tests/data/dw_casscf_derivatives.json and its .npy orbitals,
the dynamically weighted gradient's and coupling's references (#3079):
the file held to its generator's schema and recorded checks with the
standard library alone, and (slow, the `tools` group) the generator rerun
against the committed file.

Per beta: the R0 fixed point's weights are the sech^2 weights of its
energies, its CI normalized and signed by casscf_nac.json's rule, mc1step
and mc2step agreeing to 1e-9; each directional gradient and coupling
carries its three-point value and an error estimate |five - three| +
1e-10 / step under 1e-6, and the coupling is antisymmetric.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
DW = json.loads((DATA / "dw_casscf_derivatives.json").read_text())
NAC = json.loads((DATA / "casscf_nac.json").read_text())

BETAS = [3.0, 10.0]
# The generator's own asserted bars.
CHECKS = {
    "two_start": 1e-9,
    "gradient_error": 1e-6,
    "coupling_error": 1e-6,
    "antisymmetry": 1e-6,
    "displaced_gradient_norm": 1e-10,
}
NOISE = 1e-10
# A regeneration's bars: energies as casscf_nac.json's, the derivatives
# the error estimates' bar.
ENERGY_BAR = 1e-9
DERIVATIVE_BAR = 1e-6
ESTIMATE_KEYS = {"directional", "three_point", "error_estimate"}


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def sech2_weights(beta: float, energies: list) -> list:
    low = min(energies)
    s = [1 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / sum(s) for x in s]


def test_the_file_records_its_generator():
    command = DW["provenance"]["command"]
    assert "tools/emit/dw_casscf_derivative_reference.py" in command
    assert (EMIT / "dw_casscf_derivative_reference.py").is_file()
    assert [c["beta"] for c in DW["cases"]] == BETAS


def test_the_molecule_is_the_skew_formaldehyde():
    (skew,) = [c for c in NAC["cases"] if c["name"] == "h2co_skew_ccpvdz_sa3"]
    assert DW["atoms"] == skew["atoms"]
    assert DW["basis"] == "cc-pvdz"
    assert DW["aux_basis"]["file"] == "data/aux_basis/cc-pVDZ-JKFIT.json"
    assert (ROOT / DW["aux_basis"]["file"]).is_file()
    assert (DW["ncore"], DW["ncas"], DW["nelecas"]) == (6, 3, 4)
    assert 2 * DW["ncore"] + DW["nelecas"] == DW["electrons"]
    d = DW["direction"]
    assert len(d) == len(DW["atoms"]) and all(len(r) == 3 for r in d)
    assert abs(sum(x * x for r in d for x in r) - 1) < 1e-12
    assert 0 < DW["step"] <= 5e-3


@pytest.mark.parametrize("case", DW["cases"], ids=lambda c: f"beta{c['beta']:g}")
def test_the_fixed_point_is_its_own_weights(case):
    energies, weights = case["energies"], case["weights"]
    assert len(energies) == len(weights) == len(case["ci"]) == 2
    assert energies[0] < energies[1]
    assert abs(sum(weights) - 1) < 1e-14
    for w, want in zip(weights, sech2_weights(case["beta"], energies), strict=True):
        assert abs(w - want) < 1e-9
    weighted = sum(w * e for w, e in zip(weights, energies, strict=True))
    assert case["energy"] == pytest.approx(weighted, abs=1e-12)
    assert case["gradient_norm"] < 1e-10
    for key, bar in CHECKS.items():
        assert 0.0 <= case["checks"][key] < bar, (key, case["checks"][key])
    ncas, nel = DW["ncas"], DW["nelecas"]
    shape = (math.comb(ncas, nel // 2), math.comb(ncas, nel // 2))
    for vector in case["ci"]:
        assert (len(vector), len(vector[0])) == shape
        flat = [x for row in vector for x in row]
        assert abs(sum(x * x for x in flat) - 1) < 1e-10
        top = max(abs(x) for x in flat)
        assert next(x for x in flat if abs(x) >= top - 1e-8) > 0
    assert case["arrays"] == {"c": f"dw_casscf_derivatives_beta{case['beta']:g}_c.npy"}
    header = npy_header(DATA / case["arrays"]["c"])
    assert header["descr"] == "<f8" and header["fortran_order"] is True
    assert header["shape"] == (DW["nao"], DW["nmo"])


@pytest.mark.parametrize("case", DW["cases"], ids=lambda c: f"beta{c['beta']:g}")
def test_the_differences_are_within_their_bar(case):
    floor = NOISE / DW["step"]
    records = case["gradient"] + case["couplings"]
    assert [g["root"] for g in case["gradient"]] == [0, 1]
    assert [(c["bra"], c["ket"]) for c in case["couplings"]] == [(0, 1), (1, 0)]
    for r in records:
        assert ESTIMATE_KEYS <= set(r)
        assert r["error_estimate"] < 1e-6
        want = abs(r["directional"] - r["three_point"]) + floor
        assert r["error_estimate"] == pytest.approx(want, abs=1e-15)
    for c in case["couplings"]:
        gap = case["energies"][c["ket"]] - case["energies"][c["bra"]]
        assert abs(c["energy_gap"] - gap) < 1e-12
    (a, b) = case["couplings"]
    antisymmetry = abs(a["directional"] + b["directional"])
    assert antisymmetry <= case["checks"]["antisymmetry"] + 1e-15
    assert [p["k"] for p in case["displaced"]] == [-2, -1, 1, 2]
    for p in case["displaced"]:
        assert p["gradient_norm"] < 1e-10
        assert len(p["energies"]) == len(p["weights"]) == 2
        for w, want in zip(
            p["weights"], sech2_weights(case["beta"], p["energies"]), strict=True
        ):
            assert abs(w - want) < 1e-9


@pytest.mark.slow
def test_the_generator_reproduces_the_file(tmp_path):
    """The generator rerun (minutes at eight threads) against the committed
    file: the R0 energies and weights, each directional gradient and
    coupling."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    subprocess.run(
        [
            sys.executable,
            str(EMIT / "dw_casscf_derivative_reference.py"),
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=ROOT,
    )
    fresh = json.loads((tmp_path / "dw_casscf_derivatives.json").read_text())
    found = {"energy": 0.0, "derivative": 0.0}
    for old, new in zip(DW["cases"], fresh["cases"], strict=True):
        assert old["beta"] == new["beta"]
        for key in ("energies", "weights"):
            for x, y in zip(old[key], new[key], strict=True):
                found["energy"] = max(found["energy"], abs(x - y))
        for key in ("gradient", "couplings"):
            for x, y in zip(old[key], new[key], strict=True):
                miss = abs(x["directional"] - y["directional"])
                found["derivative"] = max(found["derivative"], miss)
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_BAR
    assert found["derivative"] < DERIVATIVE_BAR
