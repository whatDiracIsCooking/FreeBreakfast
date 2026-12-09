"""mcscf/gpu/tests/data/dw_casscf_hessian.json, the dynamically weighted
Hessian's references (#3101): the file held to its generator's schema and
recorded checks with the standard library alone, and (slow, the `tools`
group) the generator rerun against the committed file.

Per beta: the fixed point is dw_casscf_derivatives.json's (energies and
weights to 1e-9, the weights the sech^2 of the energies); along each of
two unit directions, the first the source file's, each root's H_I . d
carries its three-point value and the error estimate max |five - three|
under 1e-7 hartree/bohr^2, and sums to zero over the atoms.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
DW = json.loads((DATA / "dw_casscf_hessian.json").read_text())
SOURCE = json.loads((DATA / "dw_casscf_derivatives.json").read_text())

BETAS = [3.0, 10.0]
ERROR_BAR = 1e-7
# The generator's own asserted bars; gradient_guard is the largest miss
# over the source's estimate.
CHECKS = {
    "start": 1e-9,
    "gradient_guard": 1.0,
    "r0_residual": 1e-10,
    "displaced_residual": 1e-10,
    "error_estimate": ERROR_BAR,
}
# H_I . d sums to zero over the atoms (translation) to its estimate's order.
TRANSLATION_BAR = 1e-7
# A regeneration's bars: energies as the source's, H . d the estimates' bar.
ENERGY_BAR = 1e-9
HESSIAN_BAR = 1e-7


def sech2_weights(beta: float, energies: list) -> list:
    low = min(energies)
    s = [1 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    return [x / sum(s) for x in s]


def test_the_file_records_its_generator():
    assert "tools/emit/dw_casscf_hessian_reference.py" in DW["provenance"]["command"]
    assert (EMIT / "dw_casscf_hessian_reference.py").is_file()
    assert DW["from"] == "dw_casscf_derivatives.json"
    assert [c["beta"] for c in DW["cases"]] == BETAS
    for key in ("atoms", "basis", "aux_basis", "ncore", "ncas", "nelecas"):
        assert DW[key] == SOURCE[key], key
    assert DW["error_bar"] == ERROR_BAR
    assert 0 < DW["step"] <= 1e-3


@pytest.mark.parametrize("case", DW["cases"], ids=lambda c: f"beta{c['beta']:g}")
def test_the_fixed_point_is_the_source_files(case):
    (source,) = [c for c in SOURCE["cases"] if c["beta"] == case["beta"]]
    energies, weights = case["energies"], case["weights"]
    assert len(energies) == len(weights) == 2
    for key in ("energies", "weights"):
        for x, y in zip(case[key], source[key], strict=True):
            assert abs(x - y) < 1e-9, key
    for w, want in zip(weights, sech2_weights(case["beta"], energies), strict=True):
        assert abs(w - want) < 1e-12
    for key, bar in CHECKS.items():
        assert 0.0 <= case["checks"][key] < bar, (key, case["checks"][key])
    n_atom = len(DW["atoms"])
    assert len(case["gradient"]) == 2
    for g in case["gradient"]:
        assert len(g) == n_atom and all(len(r) == 3 for r in g)
    # The guard, recomputed: d . grad E_I against the source's difference.
    d = [x for r in SOURCE["direction"] for x in r]
    for g, want in zip(case["gradient"], source["gradient"], strict=True):
        slope = sum(a * b for a, b in zip(d, [x for r in g for x in r], strict=True))
        assert abs(slope - want["directional"]) < want["error_estimate"]


@pytest.mark.parametrize("case", DW["cases"], ids=lambda c: f"beta{c['beta']:g}")
def test_the_differences_are_within_their_bar(case):
    n_atom = len(DW["atoms"])
    found = case["directions"]
    assert len(found) == 2
    assert found[0]["direction"] == SOURCE["direction"]
    assert found[0]["direction"] != found[1]["direction"]
    worst = 0.0
    for entry in found:
        d = entry["direction"]
        assert len(d) == n_atom and all(len(r) == 3 for r in d)
        assert abs(sum(x * x for r in d for x in r) - 1) < 1e-12
        assert [r["root"] for r in entry["roots"]] == [0, 1]
        for r in entry["roots"]:
            five = [x for row in r["hessian_direction"] for x in row]
            three = [x for row in r["three_point"] for x in row]
            assert len(five) == len(three) == 3 * n_atom
            gap = max(abs(a - b) for a, b in zip(five, three, strict=True))
            assert r["error_estimate"] == pytest.approx(gap, abs=1e-15)
            assert r["error_estimate"] < ERROR_BAR
            worst = max(worst, r["error_estimate"])
            for axis in range(3):
                total = sum(row[axis] for row in r["hessian_direction"])
                assert abs(total) < TRANSLATION_BAR
    assert case["checks"]["error_estimate"] == worst


@pytest.mark.slow
def test_the_generator_reproduces_the_file(tmp_path):
    """The generator rerun (tens of minutes at eight threads) against the
    committed file: the energies, weights and each H_I . d."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    subprocess.run(
        [
            sys.executable,
            str(EMIT / "dw_casscf_hessian_reference.py"),
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=ROOT,
    )
    fresh = json.loads((tmp_path / "dw_casscf_hessian.json").read_text())
    found = {"energy": 0.0, "hessian": 0.0}
    for old, new in zip(DW["cases"], fresh["cases"], strict=True):
        assert old["beta"] == new["beta"]
        for key in ("energies", "weights"):
            for x, y in zip(old[key], new[key], strict=True):
                found["energy"] = max(found["energy"], abs(x - y))
        for a, b in zip(old["directions"], new["directions"], strict=True):
            for x, y in zip(a["roots"], b["roots"], strict=True):
                for u, v in zip(
                    x["hessian_direction"], y["hessian_direction"], strict=True
                ):
                    for p, q in zip(u, v, strict=True):
                        found["hessian"] = max(found["hessian"], abs(p - q))
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_BAR
    assert found["hessian"] < HESSIAN_BAR
