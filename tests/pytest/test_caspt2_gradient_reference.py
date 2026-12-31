"""mrpt/gpu/tests/data/caspt2_gradient/, the CASPT2 gradient's references
(docs/caspt2_gradient.md): each file held to its generator's schema and
bars with the standard library alone; and one component of one case made
again (slow).

The generator, `tools/emit/caspt2_gradient_reference.py`, differences the
`fbf` binary's `[caspt2]` energy, so it needs a card. No pytest case takes
one on its own (docs/testing.md, "Beside the cargo half"): the slow case
runs where BINARY names a release `fbf`, under the card's lock, and is a
skip by its reason elsewhere, the nightly among them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
GENERATOR = ROOT / "tools" / "emit" / "caspt2_gradient_reference.py"
BINARY = "FB_REFERENCE_BINARY"

STEP = 2.5e-3
POINTS = [-4, -2, -1, 1, 2, 4]
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
NOISE = 1e-10
CONV_TOL_GRAD = 1e-10
# The coupled solve's stop (docs/caspt2.md, "The coupled solve").
RESIDUAL = 1e-8
GOLDEN = 1e-7
# The least denominator a method may have, clear of an intruder's pole.
POLE = 0.02
# A sum of the committed doubles, taken again.
ROUNDING = 1e-12

# Each file: its atoms' count, its weights, the NEVPT2 gradient's file whose
# R0 and CASSCF it takes (none, the skew H2CO's R0 alone), and each method's
# lines of `[caspt2]`.
XMS = 'multistate = "xms"\nshift = 0.2'
FILES = {
    "h2o_skew_ccpvdz": (
        3,
        [1.0],
        "single_state_h2o_skew_ccpvdz",
        {
            "ss": "",
            "frozen_core": "frozen_core = true",
            "shift": "shift = 0.2",
            "imaginary_shift": "imaginary_shift = 0.2",
        },
    ),
    "h2co_skew_ccpvdz_sa3": (
        4,
        [1 / 3, 1 / 3, 1 / 3],
        "h2co_skew_ccpvdz_sa3",
        {"ss": "", "xms_shift": XMS},
    ),
    "h2co_skew_ccpvdz_sa3_w532": (
        4,
        [0.5, 0.3, 0.2],
        None,
        {"ss": "", "xms_shift": XMS},
    ),
}


def load(name: str) -> dict:
    return json.loads((DATA / "caspt2_gradient" / f"{name}.json").read_text())


def nevpt2(name: str) -> dict:
    return json.loads((DATA / "qd_nevpt2_gradient" / f"{name}.json").read_text())


def entries(document: dict) -> dict:
    return {"casscf": document["casscf"], **document["methods"]}


def test_the_directory_holds_the_cases_alone():
    found = {p.stem for p in (DATA / "caspt2_gradient").iterdir()}
    assert found == set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_each_file_names_its_generator_and_its_case(name: str):
    document = load(name)
    n_atoms, weights, geometry, methods = FILES[name]
    provenance = document["provenance"]
    assert f"tools/emit/{GENERATOR.name}" in provenance["command"]
    assert provenance["card"] and provenance["revision"]
    assert provenance["backend"] in ("CUDA", "HIP")
    assert len(provenance["binary_sha256"]) == 64
    source = nevpt2(geometry or "h2co_skew_ccpvdz_sa3")
    assert document["atoms"] == source["atoms"]
    assert len(document["atoms"]) == n_atoms
    assert (document["basis"], document["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert document["weights"] == pytest.approx(weights, abs=ROUNDING)
    assert (document["step"], document["points"]) == (STEP, POINTS)
    bars = (document["error_bar"], document["translation_bar"])
    assert bars == (ERROR_BAR, TRANSLATION)
    assert list(document["methods"]) == list(methods)
    for method, line in methods.items():
        config = document["methods"][method]["config"]
        head, own = config.split("[caspt2]\n")
        assert own.strip() == line
        assert f"conv_tol_grad = {CONV_TOL_GRAD!r}\n" in head


@pytest.mark.parametrize("name", FILES)
def test_every_point_converged_and_the_noise_is_under_its_bound(name: str):
    document = load(name)
    assert 0 < document["max_gradient_norm"] < CONV_TOL_GRAD
    for entry in document["methods"].values():
        assert 0 < entry["max_residual"] <= RESIDUAL
        assert entry["least_denominator"] >= POLE
    noise = document["noise"]
    assert noise["bound"] == NOISE
    assert set(noise["measured"]) == set(entries(document))
    assert all(0 <= x <= NOISE for x in noise["measured"].values())


def five_point(energies: list, spacing: int) -> float:
    at = dict(zip(POINTS, energies, strict=True))
    one, two = spacing, 2 * spacing
    return (at[-two] - 8 * at[-one] + 8 * at[one] - at[two]) / (12 * spacing * STEP)


@pytest.mark.parametrize("name", FILES)
def test_each_gradient_is_its_energies_difference_within_its_bars(name: str):
    document = load(name)
    n_atoms, n_states = len(document["atoms"]), len(document["weights"])
    for method, entry in entries(document).items():
        assert entry["energies"] == sorted(entry["energies"])
        assert len(entry["energies"]) == len(entry["gradient"]) == n_states
        apart = 0.0
        for state in range(n_states):
            gradient = entry["gradient"][state]
            assert [len(row) for row in gradient] == [3] * n_atoms
            for atom in range(n_atoms):
                for axis in range(3):
                    energies = [e[state] for e in entry["displaced"][atom][axis]]
                    fine, coarse = five_point(energies, 1), five_point(energies, 2)
                    at = f"{method} state {state} atom {atom} axis {axis}"
                    assert abs(gradient[atom][axis] - fine) < ROUNDING, at
                    committed = entry["five_point_2h"][state][atom][axis]
                    assert abs(committed - coarse) < ROUNDING, at
                    estimate = entry["error_estimate"][state][atom][axis]
                    want = abs(fine - coarse) + NOISE / STEP
                    assert abs(estimate - want) < ROUNDING, at
                    assert estimate <= ERROR_BAR, at
                    apart = max(apart, abs(fine - coarse))
            for axis in range(3):
                total = sum(row[axis] for row in gradient)
                assert abs(total - entry["translation"][state][axis]) < ROUNDING
                assert abs(total) <= TRANSLATION, f"{method} state {state} axis {axis}"
        assert abs(apart - entry["max_disagreement"]) < ROUNDING


@pytest.mark.parametrize("name", [n for n, f in FILES.items() if f[2]])
def test_the_casscfs_are_the_goldens(name: str):
    """The CASSCF differenced beside the energy is PySCF's: its energies
    and analytic gradients in the NEVPT2 gradient's file, at its geometry
    and weights."""
    document = load(name)
    geometry = FILES[name][2]
    casscf, golden = document["casscf"], nevpt2(geometry)["reference"]
    assert casscf["energies"] == pytest.approx(golden["casscf_energies"], abs=GOLDEN)
    for got, want in zip(casscf["gradient"], golden["casscf_gradient"], strict=True):
        for a, b in zip(got, want, strict=True):
            assert a == pytest.approx(b, abs=ERROR_BAR)


@pytest.mark.slow
def test_one_component_made_again_is_the_committed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The generator's `--check` on the water: one component of its
    all-electron energy within its error estimate, R0's energy with it."""
    pytest.importorskip("pyscf", reason="PySCF: the tools group (uv sync)")
    binary = os.environ.get(BINARY)
    if not binary:
        pytest.skip(f"{BINARY} names no release fbf to run on a card")
    monkeypatch.syspath_prepend(GENERATOR.parent)
    spec = importlib.util.spec_from_file_location(GENERATOR.stem, GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, GENERATOR.stem, generator)
    spec.loader.exec_module(generator)
    (water, *_) = generator.cases()
    runs = generator.Runs(Path(binary), tmp_path)
    path = DATA / "caspt2_gradient" / f"{water.name}.json"
    assert generator.check(water, path, runs) < 1
