"""mcscf/gpu/tests/data/casscf_nac.json and its .npy orbitals, the
fixed-weight coupling's references (#3080): the file held to its
generator's schema, case list and recorded checks with the standard
library alone, and (slow, the `tools` group) the generator rerun against
the committed file.

Equal weights carry PySCF's couplings: every ordered pair once, d_IJ =
-d_JI and h_IJ = h_JI, the pieces add up (h = Hellmann-Feynman +
Lagrange, d = etf + csf = h / (E_J - E_I) + csf), the CSF-free coupling
sums to ~0 over atoms, and the RDMs and multipliers are laid out as the
README says. The unequal-weight case carries each pair's directional
coupling by the overlaps' difference, each error estimate under 1e-6.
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
NAC = json.loads((DATA / "casscf_nac.json").read_text())
VECTORS = ("total", "etf", "csf", "h", "hellmann_feynman", "lagrange")

# name: weights
CASES = {
    "h2co_ccpvdz_sa2": [0.5, 0.5],
    "h2co_skew_ccpvdz_sa3": [1 / 3, 1 / 3, 1 / 3],
    "h2co_skew_ccpvdz_sa3_unequal": [0.5, 0.3, 0.2],
}
# The generator's own asserted bars.
EQUAL_CHECKS = {
    "rerun": 1e-9,
    "antisymmetry": 1e-8,
    "pieces": 1e-10,
    "etf_translation": 1e-8,
    "finite_difference": 1e-6,
}
UNEQUAL_CHECKS = {"error_estimate": 1e-6, "antisymmetry": 1e-6}
# A regeneration's bars: the Lagrange solve at conv_rtol 1e-12 and the
# states polished to |g| < 1e-10 (the issue's 1e-8 bohr^-1), energies as
# casscf_gradient.json's.
COUPLING_BAR = 1e-8
ENERGY_BAR = 1e-9


def by_pair(case: dict) -> dict:
    return {(c["bra"], c["ket"]): c for c in case["couplings"]}


def assert_close(got: list, want: list, tol: float, what: str) -> None:
    for g, w in zip(got, want, strict=True):
        for x, y in zip(g, w, strict=True):
            assert abs(x - y) < tol, (what, x, y)


def combine(a: list, b: list, scale: float = 1.0) -> list:
    return [
        [x + scale * y for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def test_the_file_records_its_generator():
    assert "tools/emit/casscf_nac_reference.py" in NAC["provenance"]["command"]
    assert (EMIT / "casscf_nac_reference.py").is_file()
    assert [c["name"] for c in NAC["cases"]] == list(CASES)


@pytest.mark.parametrize("case", NAC["cases"], ids=lambda c: c["name"])
def test_each_case_has_its_shape(case):
    weights = CASES[case["name"]]
    n = len(weights)
    assert case["weights"] == pytest.approx(weights, abs=1e-15)
    assert case["basis"] == "cc-pvdz"
    assert case["aux_basis"]["file"] == "data/aux_basis/cc-pVDZ-JKFIT.json"
    assert (ROOT / case["aux_basis"]["file"]).is_file()
    assert (case["ncore"], case["ncas"], case["nelecas"]) == (6, 3, 4)
    assert len(case["atoms"]) == 4
    assert len(case["energies"]) == len(case["ci"]) == n
    weighted = sum(w * e for w, e in zip(weights, case["energies"], strict=True))
    assert case["energy"] == pytest.approx(weighted, abs=1e-12)
    assert sorted(by_pair(case)) == [
        (i, j) for i in range(n) for j in range(n) if i != j
    ]
    ncas, nel = case["ncas"], case["nelecas"]
    shape = (math.comb(ncas, nel - nel // 2), math.comb(ncas, nel // 2))
    assert 2 * case["ncore"] + nel == case["electrons"]
    for vector in case["ci"]:
        assert (len(vector), len(vector[0])) == shape
        flat = [x for row in vector for x in row]
        assert abs(sum(x * x for x in flat) - 1) < 1e-10
        top = max(abs(x) for x in flat)
        assert next(x for x in flat if abs(x) >= top - 1e-8) > 0
    for c in case["couplings"]:
        gap = case["energies"][c["ket"]] - case["energies"][c["bra"]]
        assert abs(c["energy_gap"] - gap) < 1e-12


EQUAL = [c for c in NAC["cases"] if not c["name"].endswith("_unequal")]
UNEQUAL = [c for c in NAC["cases"] if c["name"].endswith("_unequal")]


@pytest.mark.parametrize("case", EQUAL, ids=lambda c: c["name"])
def test_equal_weight_couplings_are_antisymmetric_and_add_up(case):
    assert len(set(case["weights"])) == 1
    for key, bar in EQUAL_CHECKS.items():
        assert 0.0 <= case["checks"][key] < bar, (key, case["checks"][key])
    natm = len(case["atoms"])
    pairs = by_pair(case)
    for (i, j), c in pairs.items():
        what = f"{case['name']}({i},{j})"
        for key in VECTORS:
            assert len(c[key]) == natm, what
            assert all(len(r) == 3 for r in c[key]), what
        t = pairs[(j, i)]
        assert_close(c["total"], [[-x for x in r] for r in t["total"]], 1e-8, what)
        assert_close(c["h"], t["h"], 1e-8, what)
        assert_close(combine(c["hellmann_feynman"], c["lagrange"]), c["h"], 1e-10, what)
        assert_close(combine(c["etf"], c["csf"]), c["total"], 1e-10, what)
        ratio = [[x / c["energy_gap"] for x in r] for r in c["h"]]
        assert_close(combine(ratio, c["csf"]), c["total"], 1e-8, what)
        for k in range(3):
            assert abs(sum(r[k] for r in c["etf"])) < 1e-8, what


@pytest.mark.parametrize("case", EQUAL, ids=lambda c: c["name"])
def test_equal_weight_layout_matches_the_readme(case):
    ncore, ncas, nmo = case["ncore"], case["ncas"], case["nmo"]
    nocc = ncore + ncas
    expected = [(p, q) for p in range(ncore, nocc) for q in range(ncore)]
    expected += [(p, q) for p in range(nocc, nmo) for q in range(nocc)]
    assert [tuple(pq) for pq in case["pairs"]] == expected
    shape = (len(case["ci"][0]), len(case["ci"][0][0]))
    assert "arrays" not in case
    for c in case["couplings"]:
        rdm = c["rdm"]
        assert len(rdm["trans_1"]) == ncas and len(rdm["sym_1"]) == ncas
        assert len(rdm["trans_2"]) == len(rdm["sym_2"]) == ncas**4
        for p in range(ncas):
            for q in range(ncas):
                sym = 0.5 * (rdm["trans_1"][p][q] + rdm["trans_1"][q][p])
                assert abs(rdm["sym_1"][p][q] - sym) < 1e-14
        assert len(c["b"]["orbital"]) == len(case["pairs"])
        assert len(c["z"]["orbital"]) == len(case["pairs"])
        assert len(c["z"]["ci"]) == len(case["ci"])
        assert c["z"]["residual"] < 1e-9
        assert c["b"]["ci_norm"] < 1e-8
        for zc in c["z"]["ci"]:
            assert (len(zc), len(zc[0])) == shape


@pytest.mark.parametrize("case", UNEQUAL, ids=lambda c: c["name"])
def test_unequal_weight_differences_are_within_their_bar(case):
    assert len(set(case["weights"])) == len(case["weights"])
    for key, bar in UNEQUAL_CHECKS.items():
        assert 0.0 <= case["checks"][key] < bar, (key, case["checks"][key])
    d = case["direction"]
    assert len(d) == len(case["atoms"]) and all(len(r) == 3 for r in d)
    assert abs(sum(x * x for r in d for x in r) - 1) < 1e-12
    assert 0 < case["step"] <= 5e-3
    pairs = by_pair(case)
    for (i, j), c in pairs.items():
        assert set(c) == {
            "bra",
            "ket",
            "energy_gap",
            "directional",
            "three_point",
            "error_estimate",
        }
        assert c["error_estimate"] < UNEQUAL_CHECKS["error_estimate"]
        assert c["error_estimate"] == pytest.approx(
            abs(c["directional"] - c["three_point"]), abs=1e-15
        )
        antisymmetry = abs(c["directional"] + pairs[(j, i)]["directional"])
        assert antisymmetry <= case["checks"]["antisymmetry"] + 1e-15
    assert case["arrays"] == {"c": f"casscf_nac_{case['name']}_c.npy"}
    header = npy_header(DATA / case["arrays"]["c"])
    assert header["descr"] == "<f8" and header["fortran_order"] is True
    assert header["shape"] == (case["nao"], case["nmo"])


def worst(a, b) -> float:
    if isinstance(a, list):
        return max((worst(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    return abs(a - b)


@pytest.mark.slow
def test_the_generator_reproduces_the_file(tmp_path):
    """The generator rerun (minutes at eight threads) against the committed
    file: energies, every equal-weight coupling vector, and the
    unequal-weight directional couplings."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    subprocess.run(
        [sys.executable, str(EMIT / "casscf_nac_reference.py"), "--out", str(tmp_path)],
        check=True,
        cwd=ROOT,
    )
    fresh = json.loads((tmp_path / "casscf_nac.json").read_text())
    found = {"energy": 0.0, "coupling": 0.0}
    for old, new in zip(NAC["cases"], fresh["cases"], strict=True):
        assert old["name"] == new["name"]
        found["energy"] = max(found["energy"], worst(old["energies"], new["energies"]))
        for a, b in zip(old["couplings"], new["couplings"], strict=True):
            assert (a["bra"], a["ket"]) == (b["bra"], b["ket"])
            keys = VECTORS if "total" in a else ("directional",)
            for key in keys:
                found["coupling"] = max(found["coupling"], worst(a[key], b[key]))
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_BAR
    assert found["coupling"] < COUPLING_BAR
