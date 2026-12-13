"""mcscf/gpu/tests/data/casscf_gradient.json and casscf_stretched.json, the
CASSCF gradient's fixed-weight references (#3078): each file held to its
generator's schema, case list and recorded checks with the standard
library alone, and (slow, the `tools` group) each generator rerun against
the committed file at the bars of docs/casscf_gradient.md, "The bars".
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
GRADIENT = json.loads((DATA / "casscf_gradient.json").read_text())
STRETCHED = json.loads((DATA / "casscf_stretched.json").read_text())

# name: (atoms, ncore, ncas, nelecas, weights)
GRADIENT_CASES = {
    "h2o_ccpvdz": (3, 3, 4, 4, [1.0]),
    "h2o_skew_ccpvdz": (3, 3, 4, 4, [1.0]),
    "h2co_ccpvdz_sa2": (4, 6, 3, 4, [0.5, 0.5]),
    "ch2_ccpvdz_rohf": (3, 1, 6, 6, [1.0]),
}
STRETCHED_CASES = {
    "h2o_631g_sa2_unequal": [0.7, 0.3],
    "h2o_631g_sa3": [1 / 3, 1 / 3, 1 / 3],
    "h2o_631g_sa3_unequal": [0.5, 0.3, 0.2],
}
PARTS = {"kinetic", "potential", "overlap", "two_electron", "nuclear_repulsion"}
RESPONSES = {"hamiltonian", "orbital", "ci"}
# The generators' own asserted bars.
GRADIENT_CHECKS = {
    "rerun": 1e-9,
    "parts_residual": 1e-10,
    "translation": 1e-8,
    "mc1step_mc2step": 1e-9,
    "finite_difference": 1e-7,
}
STRETCHED_FD = 1e-8
# A regeneration's bars: PySCF's solves polished to |g| < 1e-10, the
# gradient first order in what is left; z in magnitude (an orbital's sign is
# free), the Z-vector's bar.
ENERGY_BAR = 1e-9
GRADIENT_BAR = 1e-8
Z_BAR = 1e-7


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
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def test_the_files_record_their_generators():
    for doc, script in [
        (GRADIENT, "casscf_gradient_reference.py"),
        (STRETCHED, "casscf_stretched_reference.py"),
    ]:
        assert f"tools/emit/{script}" in doc["provenance"]["command"]
        assert (EMIT / script).is_file()
    assert [c["name"] for c in GRADIENT["cases"]] == list(GRADIENT_CASES)
    assert [c["name"] for c in STRETCHED["cases"]] == list(STRETCHED_CASES)


@pytest.mark.parametrize("case", GRADIENT["cases"], ids=lambda c: c["name"])
def test_each_gradient_case_has_its_shape(case):
    natm, ncore, ncas, nelecas, weights = GRADIENT_CASES[case["name"]]
    assert (case["ncore"], case["ncas"], case["nelecas"]) == (ncore, ncas, nelecas)
    assert case["weights"] == weights
    assert case["basis"] == "cc-pvdz"
    assert case["aux_basis"]["file"] == "data/aux_basis/cc-pVDZ-JKFIT.json"
    assert len(case["atoms"]) == natm
    assert len(case["energies"]) == len(case["roots"]) == len(weights)
    weighted = sum(w * e for w, e in zip(weights, case["energies"], strict=True))
    assert case["energy"] == pytest.approx(weighted, abs=1e-12)
    assert len(case["ci"]) == len(weights)
    for key, bar in GRADIENT_CHECKS.items():
        assert 0.0 <= case["checks"][key] < bar, (key, case["checks"][key])
    sa = len(weights) > 1
    assert ("pairs" in case) == sa
    for root in case["roots"]:
        assert shape(root["total"]) == (natm, 3)
        assert set(root["parts"]) == PARTS
        for k in range(3):
            total = sum(row[k] for row in root["total"])
            assert abs(total) < GRADIENT_CHECKS["translation"]
        for a in range(natm):
            for k in range(3):
                parts = sum(p[a][k] for p in root["parts"].values())
                assert parts == pytest.approx(root["total"][a][k], abs=1e-10)
        assert ("z" in root) == sa and ("responses" in root) == sa
        if sa:
            assert set(root["responses"]) == RESPONSES
            assert len(root["z"]["orbital"]) == len(case["pairs"])
            assert all(p > q for p, q in case["pairs"])
            assert [shape(z) for z in root["z"]["ci"]] == [shape(c) for c in case["ci"]]
            assert root["z"]["residual"] < 1e-9
            assert root["z"]["ci_overlap"] < 1e-9


@pytest.mark.parametrize("case", STRETCHED["cases"], ids=lambda c: c["name"])
def test_each_stretched_case_has_its_arrays(case):
    weights = STRETCHED_CASES[case["name"]]
    nroots = len(weights)
    assert case["weights"] == pytest.approx(weights, abs=1e-15)
    assert (case["basis"], case["aux_basis"]) == ("6-31g", "cc-pvdz-jkfit")
    assert (case["ncore"], case["ncas"], case["nelecas"]) == (3, 4, [2, 2])
    unequal = case["name"].endswith("_unequal")
    assert case["equal_weights"] is not unequal
    assert case["checks"]["polish_gradient"] < 1e-12
    assert case["descent"]["least_eigenvalue"] > 1e-3
    ndet, nmo = case["na"] * case["nb"], case["nmo"]
    want = {"c": (case["nao"], nmo), "ci": (ndet, nroots)}
    for r in range(nroots):
        want[f"root{r}_z_orb"] = (nmo, nmo)
        want[f"root{r}_z_ci"] = (ndet, nroots)
        if unequal:
            want[f"root{r}_z_theta"] = (nroots, nroots)
    assert set(case["arrays"]) == set(want)
    for key, file in case["arrays"].items():
        assert file == f"casscf_stretched_{case['name']}_{key}.npy"
        header = npy_header(DATA / file)
        assert header["descr"] == "<f8" and header["fortran_order"] is True
        assert header["shape"] == want[key], key
    assert len(case["roots"]) == nroots
    for root in case["roots"]:
        assert shape(root["gradient"]) == (3, 3)
        assert root["gradient_vs_fd"] < STRETCHED_FD
        assert ("gradient_projected_vs_fd" in root) == unequal
    if case["name"] == "h2o_631g_sa3_unequal":
        # Theta is load-bearing at three roots: projected out, z misses.
        assert all(r["gradient_projected_vs_fd"] > 1e-3 for r in case["roots"])


def worst(a, b) -> float:
    if isinstance(a, list):
        return max((worst(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    return abs(a - b)


def worst_magnitude(a, b) -> float:
    if isinstance(a, list):
        return max(
            (worst_magnitude(x, y) for x, y in zip(a, b, strict=True)), default=0.0
        )
    return abs(abs(a) - abs(b))


@pytest.mark.slow
def test_the_generators_reproduce_the_files(tmp_path):
    """Both generators rerun (about two minutes at eight threads) against
    the committed files: energies, gradients, and z in magnitude."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    import numpy

    out = tmp_path / "casscf_gradient.json"
    for script, target, extra in [
        ("casscf_gradient_reference.py", out, []),
        ("casscf_stretched_reference.py", tmp_path, ["--part", "gradient"]),
    ]:
        # About three times the pair's 155 s alone (186 s on 2026-12-13);
        # the night's miss was an uncapped worker beside it, fixed by the
        # workers' one thread a pool, not by this limit (#3910).
        rerun(EMIT / script, "--out", target, *extra, seconds=480)
    found = {"energy": 0.0, "gradient": 0.0, "z": 0.0}
    fresh = json.loads(out.read_text())
    for old, new in zip(GRADIENT["cases"], fresh["cases"], strict=True):
        found["energy"] = max(found["energy"], worst(old["energies"], new["energies"]))
        for a, b in zip(old["roots"], new["roots"], strict=True):
            found["gradient"] = max(found["gradient"], worst(a["total"], b["total"]))
            for part in PARTS:
                found["gradient"] = max(
                    found["gradient"], worst(a["parts"][part], b["parts"][part])
                )
            if "z" in a:
                for key in ("orbital", "ci"):
                    found["z"] = max(
                        found["z"], worst_magnitude(a["z"][key], b["z"][key])
                    )
    fresh = json.loads((tmp_path / "casscf_stretched.json").read_text())
    for old, new in zip(STRETCHED["cases"], fresh["cases"], strict=True):
        found["energy"] = max(found["energy"], worst(old["energies"], new["energies"]))
        for a, b in zip(old["roots"], new["roots"], strict=True):
            found["gradient"] = max(
                found["gradient"], worst(a["gradient"], b["gradient"])
            )
        for key, file in old["arrays"].items():
            if "_z_" in key:
                committed = numpy.load(DATA / file)
                regenerated = numpy.load(tmp_path / new["arrays"][key])
                miss = numpy.abs(numpy.abs(committed) - numpy.abs(regenerated)).max()
                found["z"] = max(found["z"], float(miss))
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_BAR
    assert found["gradient"] < GRADIENT_BAR
    assert found["z"] < Z_BAR
