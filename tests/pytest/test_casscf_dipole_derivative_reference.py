"""mcscf/gpu/tests/data/casscf_dipole_derivative.json, the fixed-weight
DF-CASSCF dipole derivative's references (#3114): the file held to its
generator's schema and recorded checks with the standard library alone
(the skew H2CO at dynamic weights, beta = 3 and 10, among them: #3298),
and (slow, the `tools` group) one case of each gradient's machinery
rerun against the committed file (#3572). The whole regeneration, about
an hour at eight threads, is the generator's own command, run by hand.

Per case: R0 is the Hessian fixture's (its energies to 1e-9); per root the
dipole derivative is 3 n_atom x 3, each element's error estimate is
|dipole_derivative - coarse| / 15 and under 1e-7 e, and the sum over atoms
per axis, less the charge times the identity, is under 1e-7 e. The
state-specific water carries its harmonic analysis: three internal modes
(two imaginary, written negative: the stretched water is no minimum), each
intensity K |L_q . d mu / dx|^2 in km/mol.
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
DOC = json.loads((DATA / "casscf_dipole_derivative.json").read_text())

NAMES = [
    "h2co_ccpvdz",
    "h2co_ccpvdz_sa2",
    "h2o_631g",
    "h2o_631g_sa3_unequal",
    "h2o_631g_sa3_mixed",
    "h2o_631g_sa3",
    "h2co_skew_ccpvdz_dw2_beta3",
    "h2co_skew_ccpvdz_dw2_beta10",
]
ERROR_BAR = 1e-7
ENERGY_AGREEMENT = 1e-9
# The slow guard's cases: the cheapest of each gradient's machinery, PySCF's
# (H2CO, about 330 s: SA-2 is no cheaper), the fixture's exact one (the
# stretched water with its harmonic analysis, seconds) and the prototype's
# dynamic loop (the skew H2CO, about 360 s). The three equal weights' water
# alone is 50 minutes; every case together over an hour.
RERUN = ["h2co_ccpvdz", "h2o_631g", "h2co_skew_ccpvdz_dw2_beta3"]
# docs/hessian.md, "Intensities": km/mol per (e / sqrt(Da))^2.
KM_PER_MOL = 974.88


def test_the_file_records_its_generator():
    command = DOC["provenance"]["command"]
    assert "tools/emit/casscf_dipole_derivative_reference.py" in command
    assert (EMIT / "casscf_dipole_derivative_reference.py").is_file()
    assert [c["name"] for c in DOC["cases"]] == NAMES
    assert DOC["error_bar"] == ERROR_BAR
    assert DOC["offsets"] == [-4, -2, -1, 1, 2, 4]
    assert 0 < DOC["field_step"] < 1e-3
    assert DOC["km_per_mol"] == pytest.approx(KM_PER_MOL, abs=0.01)


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda c: c["name"])
def test_r0_is_the_hessian_fixtures(case):
    stem, name = case["r0_from"].split(":")
    name = case["name"] if "beta" in case else name
    fixture = json.loads((DATA / stem).read_text())
    if "beta" in case:
        # The dynamic weights' R0 is dw_casscf_hessian.json's, by beta.
        assert name == case["name"]
        (want,) = [c for c in fixture["cases"] if c["beta"] == case["beta"]]
        assert case["r0_from"] == f"{stem}:beta{case['beta']:g}"
        weight_bar = ENERGY_AGREEMENT
        assert case["checks"]["field_residual"] < 1e-10
        assert case["checks"]["field_weights"] < 1e-10
    else:
        assert name == case["name"]
        (want,) = [c for c in fixture["cases"] if c["name"] == name]
        weight_bar = 1e-15
    assert len(case["energies"]) == len(case["weights"]) == len(case["roots"])
    for x, y in zip(case["energies"], want["energies"], strict=True):
        assert abs(x - y) < ENERGY_AGREEMENT
    assert case["weights"] == pytest.approx(want["weights"], abs=weight_bar)
    assert 0.0 <= case["checks"]["r0_energies"] < ENERGY_AGREEMENT
    assert 0.0 <= case["checks"]["dipole_integrals"] < 1e-9


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda c: c["name"])
def test_each_root_is_within_its_bars(case):
    n = 3 * len(case["atoms"])
    charges = [a["z"] for a in case["atoms"]]
    assert [r["root"] for r in case["roots"]] == list(range(len(case["weights"])))
    for root, energy in zip(case["roots"], case["energies"], strict=True):
        assert root["energy"] == energy
        fine, coarse = root["dipole_derivative"], root["coarse"]
        estimate = root["error_estimate"]
        for m in (fine, coarse, estimate):
            assert len(m) == n and all(len(row) == 3 for row in m)
        worst = 0.0
        for x in range(n):
            for c in range(3):
                gap = abs(fine[x][c] - coarse[x][c]) / 15
                assert estimate[x][c] == pytest.approx(gap, abs=1e-15)
                assert estimate[x][c] < ERROR_BAR
                worst = max(worst, estimate[x][c])
        assert root["max_error_estimate"] == worst
        # The sum over atoms per axis, less the charge times the identity.
        total_charge = sum(charges) - sum(case["nelecas"]) - 2 * case["ncore"]
        assert total_charge == case["charge"]
        translation = 0.0
        for k in range(3):
            for c in range(3):
                total = sum(fine[3 * a + k][c] for a in range(len(charges)))
                want = case["charge"] if k == c else 0.0
                translation = max(translation, abs(total - want))
        assert translation < ERROR_BAR
        assert root["translation"] == pytest.approx(translation, abs=1e-12)


def test_the_state_specific_water_carries_its_intensities():
    (case,) = [c for c in DOC["cases"] if c["name"] == "h2o_631g"]
    harmonic = case["harmonic"]
    assert harmonic["hessian_from"] == "casscf_hessian_h2o_631g_root0_hessian.npy"
    assert (DATA / harmonic["hessian_from"]).is_file()
    assert len(harmonic["masses"]) == len(case["atoms"])
    assert len(harmonic["frequencies"]) == len(harmonic["intensities"]) == 3
    assert harmonic["frequencies"] == sorted(harmonic["frequencies"])
    # The stretched water is no stationary point: two of its modes are
    # imaginary, written negative as the harmonic analysis writes them.
    assert all(f != 0 for f in harmonic["frequencies"])
    assert all(i >= 0 for i in harmonic["intensities"])
    for other in DOC["cases"]:
        if other is not case:
            assert "harmonic" not in other


def test_the_rerun_checks_each_machinery():
    # `gradient`'s first word names the machinery: pyscf, exact or dynamic.
    machinery = {c["name"]: c["gradient"].split()[0] for c in DOC["cases"]}
    assert sorted(machinery[n] for n in RERUN) == sorted(set(machinery.values()))
    assert len(RERUN) == 3


@pytest.mark.slow
def test_the_generator_reproduces_the_file(tmp_path):
    """RERUN's cases regenerated (about twelve minutes at eight threads)
    against the committed file: the energies to 1e-9 hartree, each dipole
    derivative to 1e-7 e. A rerun agrees to threaded rounding, not byte
    for byte."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    only = [arg for name in RERUN for arg in ("--only", name)]
    subprocess.run(
        [
            sys.executable,
            str(EMIT / "casscf_dipole_derivative_reference.py"),
            *only,
            "--out",
            str(tmp_path),
        ],
        check=True,
        cwd=ROOT,
        # The generator's own setting: unbounded, its small matrices' BLAS
        # threads swamp the box (#3396).
        env={**os.environ, "OMP_NUM_THREADS": "8"},
    )
    fresh = json.loads((tmp_path / "casscf_dipole_derivative.json").read_text())
    committed = [c for c in DOC["cases"] if c["name"] in RERUN]
    assert [c["name"] for c in fresh["cases"]] == [c["name"] for c in committed]
    found = {"energy": 0.0, "dipole_derivative": 0.0}
    for old, new in zip(committed, fresh["cases"], strict=True):
        for x, y in zip(old["energies"], new["energies"], strict=True):
            found["energy"] = max(found["energy"], abs(x - y))
        for a, b in zip(old["roots"], new["roots"], strict=True):
            for u, v in zip(
                a["dipole_derivative"], b["dipole_derivative"], strict=True
            ):
                for p, q in zip(u, v, strict=True):
                    found["dipole_derivative"] = max(
                        found["dipole_derivative"], abs(p - q)
                    )
    print(f"regeneration's largest differences: {found}")
    assert found["energy"] < ENERGY_AGREEMENT
    assert found["dipole_derivative"] < ERROR_BAR
