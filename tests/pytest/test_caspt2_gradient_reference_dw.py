"""mrpt/gpu/tests/data/caspt2_gradient_dw/, the CASPT2 gradient's
references at dynamic weights, of XDW and RMS and of a doublet
(docs/caspt2_gradient.md): each file held to its generator's schema and
bars, and to the committed CASSCF and CASPT2 of its point, with the
standard library alone; and one component of one case made again (slow).

The generator, `tools/emit/caspt2_gradient_reference_dw.py`, differences
the `fbf` binary's `[caspt2]` energy, so it needs a card. No pytest case
takes one on its own (docs/testing.md, "Beside the cargo half"): the slow
case runs where BINARY names a release `fbf`, under the card's lock, and is
a skip by its reason elsewhere, the nightly among them.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
OUT = DATA / "caspt2_gradient_dw"
GENERATOR = ROOT / "tools" / "emit" / "caspt2_gradient_reference_dw.py"
DW_ROOTS = ROOT / "mcscf/gpu/tests/data/dw_qd_nevpt2/dw_casscf_root_gradients.json"
BINARY = "FB_REFERENCE_BINARY"

# The step (bohr) and the bound on an energy's noise (hartree) of each file:
# the doublet's average's own, its energies strongly anharmonic (the
# generator's docstring).
STEP = 2.5e-3
POINTS = [-4, -2, -1, 1, 2, 4]
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
NOISE = 1e-10
OWN = {"h2o_skew_cation_sto3g_sa3": (STEP / 16, NOISE / 10)}
CONV_TOL_GRAD = 1e-11
# The coupled solve's stop (docs/caspt2.md, "The coupled solve").
RESIDUAL = 1e-8
OVERLAP = 0.95
# An energy at R0 against another run's (docs/caspt2.md, "The bars").
SAME = 1e-8
# A sum of the committed doubles, taken again.
ROUNDING = 1e-12

FORMS = {
    "ss": "",
    "xms": 'multistate = "xms"\nshift = 0.2',
    "xdw": 'multistate = "xdw"\nzeta = 50.0\nshift = 0.2',
    "rms": 'multistate = "rms"\nshift = 0.2',
}
# Each file: its atoms' count, roots, methods, and the reference of
# `caspt2_point/` whose CASSCF it is (none, the doublet's one root).
FILES = {
    "h2co_skew_ccpvdz_sa3": (4, 3, ["xdw", "rms"], "sa3_equal"),
    "h2co_skew_ccpvdz_sa3_dw": (4, 3, ["xms", "xdw", "rms", "ss"], "sa3_dynamic"),
    "h2o_skew_cation_sto3g": (3, 1, ["ss"], None),
    "h2o_skew_cation_sto3g_sa3": (3, 3, ["xms"], "doublet_sa3"),
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def load(name: str) -> dict:
    return read(OUT / f"{name}.json")


def entries(document: dict) -> dict:
    return {"casscf": document["casscf"], **document["methods"]}


def step_and_noise(name: str) -> tuple[float, float]:
    return OWN.get(name, (STEP, NOISE))


def atoms_of(name: str) -> list:
    """The case's R0, the NEVPT2 references' (bohr)."""
    if name.startswith("h2co"):
        return read(DATA / "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json")["atoms"]
    opened = read(DATA / "qd_nevpt2/qd_nevpt2_open_shell.json")["cases"]
    (case,) = (c for c in opened if c["name"] == "h2o_skew_cation_sto3g_sa3")
    return [{"symbol": s, "coord": at} for s, at in case["atoms_bohr"]]


def test_the_directory_holds_the_cases_alone():
    assert {p.stem for p in OUT.iterdir()} == set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_each_file_names_its_generator_and_its_case(name: str):
    document = load(name)
    n_atoms, roots, methods, _ = FILES[name]
    provenance = document["provenance"]
    assert f"tools/emit/{GENERATOR.name}" in provenance["command"]
    assert provenance["card"] and provenance["revision"]
    assert provenance["backend"] in ("CUDA", "HIP")
    assert len(provenance["binary_sha256"]) == 64
    assert document["atoms"] == atoms_of(name)
    assert len(document["atoms"]) == n_atoms
    h2co = name.startswith("h2co")
    assert document["basis"] == ("cc-pvdz" if h2co else "sto-3g")
    assert (document["charge"], document["multiplicity"]) == (
        (0, 1) if h2co else (1, 2)
    )
    assert document["aux_basis"] == "cc-pvdz-jkfit"
    assert (document["step"], document["points"]) == (step_and_noise(name)[0], POINTS)
    bars = (document["error_bar"], document["translation_bar"])
    assert bars == (ERROR_BAR, TRANSLATION)
    assert len(document["weights"]) == roots
    if not name.endswith("_dw"):
        assert document["weights"] == pytest.approx([1 / roots] * roots, abs=ROUNDING)
    assert list(document["methods"]) == methods
    for method in methods:
        head, own = document["methods"][method]["config"].split("[caspt2]\n")
        assert own.strip() == FORMS[method]
        assert f"conv_tol_grad = {CONV_TOL_GRAD!r}\n" in head
        assert ("dynamic_weights_beta = 3.0\n" in head) == name.endswith("_dw")


@pytest.mark.parametrize("name", FILES)
def test_every_point_converged_and_the_noise_is_under_its_bound(name: str):
    document = load(name)
    assert 0 < document["max_gradient_norm"] < CONV_TOL_GRAD
    for entry in document["methods"].values():
        assert 0 < entry["max_residual"] <= RESIDUAL
    noise, bound = document["noise"], step_and_noise(name)[1]
    assert noise["bound"] == bound
    assert set(noise["measured"]) == set(entries(document))
    assert all(0 <= x <= bound for x in noise["measured"].values())


def five_point(energies: list, spacing: int, step: float) -> float:
    at = dict(zip(POINTS, energies, strict=True))
    one, two = spacing, 2 * spacing
    return (at[-two] - 8 * at[-one] + 8 * at[one] - at[two]) / (12 * spacing * step)


@pytest.mark.parametrize("name", FILES)
def test_each_gradient_is_its_energies_difference_within_its_bars(name: str):
    document = load(name)
    n_atoms, n_states = len(document["atoms"]), len(document["weights"])
    step, noise = step_and_noise(name)
    for method, entry in entries(document).items():
        assert len(entry["energies"]) == len(entry["gradient"]) == n_states
        for state in range(n_states):
            gradient = entry["gradient"][state]
            assert [len(row) for row in gradient] == [3] * n_atoms
            for atom in range(n_atoms):
                for axis in range(3):
                    energies = [e[state] for e in entry["displaced"][atom][axis]]
                    fine, coarse = (five_point(energies, k, step) for k in (1, 2))
                    at = f"{method} state {state} atom {atom} axis {axis}"
                    assert abs(gradient[atom][axis] - fine) < ROUNDING, at
                    committed = entry["five_point_2h"][state][atom][axis]
                    assert abs(committed - coarse) < ROUNDING, at
                    estimate = entry["error_estimate"][state][atom][axis]
                    want = abs(fine - coarse) + noise / step
                    assert abs(estimate - want) < ROUNDING, at
                    assert estimate <= ERROR_BAR, at
            for axis in range(3):
                total = sum(row[axis] for row in gradient)
                assert abs(total - entry["translation"][state][axis]) < ROUNDING
                assert abs(total) <= TRANSLATION, f"{method} state {state} axis {axis}"


@pytest.mark.parametrize("name", FILES)
def test_no_two_states_can_swap_along_a_stencil(name: str):
    """No energy moves by half the least gap at any point, so the order
    names the states, and every point's active space is R0's."""
    assert OVERLAP < load(name)["least_active_overlap"] <= 1.05
    for method, entry in entries(load(name)).items():
        r0 = entry["energies"]
        assert r0 == sorted(r0), method
        moves = max(
            abs(e - at)
            for axes in entry["displaced"]
            for points in axes
            for energies in points
            for e, at in zip(energies, r0, strict=True)
        )
        assert abs(moves - entry["largest_move"]) < ROUNDING
        if len(r0) > 1:
            gap = min(b - a for a, b in itertools.pairwise(r0))
            assert abs(gap - entry["least_gap"]) < ROUNDING
            assert moves < gap / 2, method


@pytest.mark.parametrize("name", [n for n, f in FILES.items() if f[3]])
def test_r0_is_the_harness_points(name: str):
    """R0's CASSCF, weights and XMS energies are `caspt2_point/`'s."""
    document, point = load(name), FILES[name][3]
    roots = read(DATA / f"caspt2_point/{point}/caspt2.json")["roots"]
    want = [root["reference_energy"] for root in roots]
    assert document["casscf"]["energies"] == pytest.approx(want, abs=SAME)
    xms = read(DATA / f"caspt2_point/{point}_xms/caspt2.json")
    assert xms["shift"] == 0.2
    states = xms["multistate"]
    assert document["weights"] == pytest.approx(states["weights"], abs=SAME)
    if "xms" in document["methods"]:
        got = document["methods"]["xms"]["energies"]
        assert got == pytest.approx(states["energies"], abs=SAME)


def test_the_equal_weight_casscf_gradient_is_the_golden():
    """Each root's CASSCF gradient, differenced beside the energies, is
    PySCF's analytic one."""
    golden = read(DATA / "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json")["reference"]
    got = load("h2co_skew_ccpvdz_sa3")["casscf"]["gradient"]
    for ours, theirs in zip(got, golden["casscf_gradient"], strict=True):
        for a, b in zip(ours, theirs, strict=True):
            assert a == pytest.approx(b, abs=ERROR_BAR)


def test_the_dynamic_casscf_gradient_is_the_committed_directional_one():
    """Each dynamically weighted root's along that file's displacement,
    within its own error bar."""
    golden = read(DW_ROOTS)
    document = load("h2co_skew_ccpvdz_sa3_dw")
    assert golden["atoms"] == document["atoms"]
    (case,) = (c for c in golden["cases"] if c["beta"] == 3.0)
    for root in case["gradient"]:
        ours = document["casscf"]["gradient"][root["root"]]
        along = sum(
            g * d
            for row, step in zip(ours, golden["direction"], strict=True)
            for g, d in zip(row, step, strict=True)
        )
        assert along == pytest.approx(root["directional"], abs=golden["error_bar"])


@pytest.mark.slow
def test_one_component_made_again_is_the_committed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The generator's `--check` on the dynamic average: one component of
    its XMS energies within its error estimate, R0's energies with it."""
    pytest.importorskip("pyscf", reason="PySCF: the tools group (uv sync)")
    binary = os.environ.get(BINARY)
    if not binary:
        pytest.skip(f"{BINARY} names no release fbf to run on a card")
    monkeypatch.syspath_prepend(GENERATOR.parent)
    spec = importlib.util.spec_from_file_location(GENERATOR.stem, GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, GENERATOR.stem, generator)
    spec.loader.exec_module(generator)
    (case,) = (c for c in generator.cases() if c.name == "h2co_skew_ccpvdz_sa3_dw")
    runs = generator.Runs(Path(binary), tmp_path)
    assert generator.check(case, OUT / f"{case.name}.json", runs) < 1
