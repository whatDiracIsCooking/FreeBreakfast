"""mcscf/gpu/tests/data/casscf_dipole_relaxed.json, the stretched water's
relaxed dipole by a difference of each root's energy in the field (#3382):
the file held to its generator's schema and recorded checks with the
standard library alone, and (slow, the `tools` group) the generator rerun
against the committed file.

Per case: R0 is casscf_hessian.json's (its energies to 1e-9); per root the
dipole is `nuclear` less the five-point difference of `field_energies` over
h and 2h, `coarse` the same over 2h and 4h, and each component's error
estimate |dipole - coarse| / 15 is under 1e-7 e.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
DOC = json.loads((DATA / "casscf_dipole_relaxed.json").read_text())

NAMES = ["h2o_631g", "h2o_631g_sa3_unequal", "h2o_631g_sa3_mixed"]
OFFSETS = [-4, -2, -1, 1, 2, 4]
ERROR_BAR = 1e-7
ENERGY_AGREEMENT = 1e-9


def test_the_file_records_its_generator():
    command = DOC["provenance"]["command"]
    assert "tools/emit/casscf_dipole_derivative_reference.py" in command
    assert command.endswith("--relaxed")
    assert (EMIT / "casscf_dipole_derivative_reference.py").is_file()
    assert [c["name"] for c in DOC["cases"]] == NAMES
    assert DOC["error_bar"] == ERROR_BAR
    assert DOC["offsets"] == OFFSETS
    assert 0 < DOC["field_step"] < 1e-3
    assert 0 < DOC["energy_gradient"] <= 1e-12


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda c: c["name"])
def test_r0_is_the_hessian_fixtures(case):
    stem, name = case["r0_from"].split(":")
    assert (stem, name) == ("casscf_hessian.json", case["name"])
    fixture = json.loads((DATA / stem).read_text())
    (want,) = [c for c in fixture["cases"] if c["name"] == name]
    assert len(case["energies"]) == len(case["weights"]) == len(case["roots"])
    for x, y in zip(case["energies"], want["energies"], strict=True):
        assert abs(x - y) < ENERGY_AGREEMENT
    assert case["weights"] == pytest.approx(want["weights"], abs=1e-15)
    assert case["eliminated_pairs"] == want["eliminated_pairs"]
    assert 0.0 <= case["checks"]["r0_energies"] < ENERGY_AGREEMENT
    nuclear = [sum(a["z"] * a["coord"][c] for a in case["atoms"]) for c in range(3)]
    assert case["nuclear"] == pytest.approx(nuclear, abs=1e-12)


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda c: c["name"])
def test_each_root_is_its_difference_within_its_bar(case):
    h = DOC["field_step"]
    assert [r["root"] for r in case["roots"]] == list(range(len(case["weights"])))
    for root, energy in zip(case["roots"], case["energies"], strict=True):
        assert root["energy"] == energy
        field = root["field_energies"]
        assert len(field) == 3 and all(len(row) == len(OFFSETS) for row in field)
        worst = 0.0
        for c in range(3):
            e = dict(zip(OFFSETS, field[c], strict=True))
            # Every field point's energy is near R0's: the field is small.
            assert all(abs(v - energy) < 1e-3 for v in e.values())

            def five(k, e=e):
                return (e[-2 * k] - 8 * e[-k] + 8 * e[k] - e[2 * k]) / (12 * k * h)

            fine = case["nuclear"][c] - five(1)
            coarse = case["nuclear"][c] - five(2)
            assert root["dipole"][c] == pytest.approx(fine, abs=1e-9)
            assert root["coarse"][c] == pytest.approx(coarse, abs=1e-9)
            gap = abs(root["dipole"][c] - root["coarse"][c]) / 15
            assert root["error_estimate"][c] == pytest.approx(gap, abs=1e-15)
            assert root["error_estimate"][c] < ERROR_BAR
            worst = max(worst, root["error_estimate"][c])
        assert root["max_error_estimate"] == worst


@pytest.mark.slow
def test_the_generator_reproduces_the_file(tmp_path):
    """The generator rerun (seconds at eight threads) against the committed
    file: the energies to 1e-9 hartree, each dipole to 1e-7 e."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    subprocess.run(
        [
            sys.executable,
            str(EMIT / "casscf_dipole_derivative_reference.py"),
            "--relaxed",
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=ROOT,
        # The generator's own setting: unbounded, its small matrices' BLAS
        # threads swamp the box.
        env={**os.environ, "OMP_NUM_THREADS": "8"},
    )
    fresh = json.loads((tmp_path / "casscf_dipole_relaxed.json").read_text())
    found = {"energy": 0.0, "dipole": 0.0}
    for old, new in zip(DOC["cases"], fresh["cases"], strict=True):
        assert old["name"] == new["name"]
        for x, y in zip(old["energies"], new["energies"], strict=True):
            found["energy"] = max(found["energy"], abs(x - y))
        for a, b in zip(old["roots"], new["roots"], strict=True):
            for p, q in zip(a["dipole"], b["dipole"], strict=True):
                found["dipole"] = max(found["dipole"], abs(p - q))
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_AGREEMENT
    assert found["dipole"] < ERROR_BAR
