"""mrpt/gpu/tests/data/caspt2_nac_dw/, the CASPT2 coupling's references'
second set (docs/caspt2_gradient.md, "The coupling"): dynamic weights, XDW,
RMS and a doublet, each file held to its generator's schema and bars with
the standard library alone; and one component of one case made again
(slow).

The generator, `tools/emit/caspt2_nac_reference_dw.py`, drives the
`fbf` binary, so it needs a card. No pytest case takes one on its own
(docs/testing.md, "Beside the cargo half"): the slow case runs where BINARY
names a release `fbf`, under the card's lock, and is a skip by its reason
elsewhere, the nightly among them.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
OUT = DATA / "caspt2_nac_dw"
GENERATOR = ROOT / "tools" / "emit" / "caspt2_nac_reference_dw.py"
BINARY = "FB_REFERENCE_BINARY"

# bohr; the doublets' is half of it.
STEP = 2.5e-3
DOUBLETS = "h2o_skew_cation_ccpvdz_sa3_xms"
POINTS = [-4, -2, -1, 1, 2, 4]
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
NOISE = 1e-10
CONV_TOL_GRAD = 1e-11
MATCH = 0.99
# The coupled solve's stop (docs/caspt2.md, "The coupled solve").
RESIDUAL = 1e-8
# A sum of the committed doubles, taken again.
ROUNDING = 1e-12
# A state's energy against `caspt2_point/`'s of the same config, the
# energy's own bar (docs/caspt2.md, "The bars").
ENERGY = 1e-8
# The CASSCF's dynamic weights against its energies' sech^2 ones.
WEIGHTS = 1e-9
BETA = 3.0
N = 3
PAIRS = [(0, 1), (0, 2), (1, 2)]
XMS = 'multistate = "xms"\n'
XDW = 'multistate = "xdw"\nzeta = 50.0\n'
H2CO = ("cc-pvdz", 0, 1)
CATION = ("cc-pvdz", 1, 2)
# Each file: its basis, charge and multiplicity, its `[caspt2]` lines before
# the shift's, whether its weights are dynamic, and `caspt2_point/`'s run of
# the same config, where there is one.
FILES = {
    "h2co_skew_ccpvdz_sa3_dw_xms": (H2CO, XMS, True, "sa3_dynamic_xms"),
    "h2co_skew_ccpvdz_sa3_xdw": (H2CO, XDW, False, None),
    "h2co_skew_ccpvdz_sa3_dw_xdw": (H2CO, XDW, True, None),
    "h2co_skew_ccpvdz_sa3_rms": (H2CO, 'multistate = "rms"\n', False, None),
    DOUBLETS: (CATION, XMS, False, None),
}
# Each coupling: the displaced matrix and the sign under a swap of the pair.
COUPLINGS = {"heff_coupling": ("heff", 1), "rotation_coupling": ("rotation", -1)}


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text())


def step_of(name: str) -> float:
    return STEP / 2 if name == DOUBLETS else STEP


def geometry(name: str) -> list:
    """The case's golden's atoms, (symbol, bohr)."""
    if name.startswith("h2co"):
        path = DATA / "qd_nevpt2_gradient" / "h2co_skew_ccpvdz_sa3.json"
        return [
            [a["symbol"], a["coord"]] for a in json.loads(path.read_text())["atoms"]
        ]
    goldens = json.loads((DATA / "qd_nevpt2" / "qd_nevpt2_open_shell.json").read_text())
    (case,) = [c for c in goldens["cases"] if c["name"] == "h2o_skew_cation_sto3g_sa3"]
    return case["atoms_bohr"]


def test_the_directory_holds_the_cases_alone():
    assert {p.name for p in OUT.iterdir()} == {f"{name}.json" for name in FILES}


@pytest.mark.parametrize("name", FILES)
def test_each_file_names_its_generator_and_its_case(name: str):
    document = load(name)
    (basis, charge, multiplicity), own, dynamic, _ = FILES[name]
    provenance = document["provenance"]
    assert f"tools/emit/{GENERATOR.name}" in provenance["command"]
    assert provenance["backend"] in ("CUDA", "HIP")
    assert provenance["card"] and provenance["revision"]
    assert len(provenance["binary_sha256"]) == 64
    assert document["molecule"] == name
    assert [[a["symbol"], a["coord"]] for a in document["atoms"]] == geometry(name)
    assert (document["basis"], document["aux_basis"]) == (basis, "cc-pvdz-jkfit")
    assert (document["charge"], document["multiplicity"]) == (charge, multiplicity)
    head, tail = document["config"].split("[caspt2]\n")
    assert tail == own + "shift = 0.2\n"
    assert f"conv_tol_grad = {CONV_TOL_GRAD!r}\n" in head
    assert (f"dynamic_weights_beta = {BETA!r}\n" in head) == dynamic
    energies = document["casscf_energies"]
    shares = [
        1 / math.cosh(BETA * (e - energies[0])) ** 2 if dynamic else 1.0
        for e in energies
    ]
    want = [x / sum(shares) for x in shares]
    assert document["weights"] == pytest.approx(want, abs=WEIGHTS)


@pytest.mark.parametrize("name", FILES)
def test_every_point_converged_and_named_its_states(name: str):
    document = load(name)
    assert (document["step"], document["points"]) == (step_of(name), POINTS)
    bars = [document[k] for k in ("error_bar", "translation_bar", "noise_bound")]
    assert bars == [ERROR_BAR, TRANSLATION, NOISE]
    assert 0 < document["max_gradient_norm"] < CONV_TOL_GRAD
    assert 0 < document["max_residual"] <= RESIDUAL
    assert MATCH < document["least_match"] <= 1 + ROUNDING
    checks = document["checks"]
    for key in ("heff_noise", "rotation_noise"):
        assert 0 <= checks[key] <= NOISE
    assert 0 <= checks["hellmann_feynman"] <= ERROR_BAR


@pytest.mark.parametrize("name", FILES)
def test_the_matrices_at_r0_are_the_runs(name: str):
    """U and H_eff's eigenvectors R orthogonal, H_eff R = R E, and E and U
    `caspt2_point/`'s where it has the config."""
    document = load(name)
    u, h, r = (document[k] for k in ("rotation", "heff", "vectors"))
    energies = document["energies"]
    assert energies == sorted(energies)
    for m in (u, r):
        for i, j in itertools.product(range(N), repeat=2):
            dot = sum(m[k][i] * m[k][j] for k in range(N))
            assert dot == pytest.approx(float(i == j), abs=ROUNDING)
    for i, k in itertools.product(range(N), repeat=2):
        product = sum(h[i][j] * r[j][k] for j in range(N))
        assert product == pytest.approx(r[i][k] * energies[k], abs=ROUNDING * 1e2)
    point = FILES[name][3]
    if point is not None:
        run = json.loads((DATA / "caspt2_point" / point / "caspt2.json").read_text())
        want = run["multistate"]["energies"]
        assert energies == pytest.approx(want, abs=ENERGY)


def difference(matrices: list, spacing: int, step: float) -> list:
    """The five-point central difference of `matrices`, one a point."""
    at = dict(zip(POINTS, matrices, strict=True))
    one, two = spacing, 2 * spacing
    return [
        [
            (at[-two][i][j] - 8 * at[-one][i][j] + 8 * at[one][i][j] - at[two][i][j])
            / (12 * spacing * step)
            for j in range(N)
        ]
        for i in range(N)
    ]


def element(document: dict, key: str, derivative: list, pair: tuple) -> float:
    """h_PQ or (U^T dU)_PQ of a derivative, R0's basis the file's."""
    p, q = pair
    if key == "rotation_coupling":
        basis = document["rotation"]
        return sum(basis[i][p] * derivative[i][q] for i in range(N))
    basis = document["vectors"]
    return sum(
        basis[i][p] * derivative[i][j] * basis[j][q] for i in range(N) for j in range(N)
    )


@pytest.mark.parametrize("key", COUPLINGS)
@pytest.mark.parametrize("name", FILES)
def test_each_coupling_is_its_matrix_difference_within_its_bars(name: str, key: str):
    document, step = load(name), step_of(name)
    matrix, swap = COUPLINGS[key]
    assert [(e["bra"], e["ket"]) for e in document[key]] == PAIRS
    atoms = range(len(document["atoms"]))
    for entry, pair in zip(document[key], PAIRS, strict=True):
        totals = [0.0] * 3
        for atom, axis in itertools.product(atoms, range(3)):
            matrices = document["displaced"][atom][axis][matrix]
            fine, coarse = (difference(matrices, s, step) for s in (1, 2))
            at = f"{key} {pair} atom {atom} axis {axis}"
            value = element(document, key, fine, pair)
            twice = element(document, key, coarse, pair)
            assert abs(entry["value"][atom][axis] - value) < ROUNDING, at
            assert abs(entry["five_point_2h"][atom][axis] - twice) < ROUNDING, at
            estimate = entry["error_estimate"][atom][axis]
            want = abs(value - twice) + NOISE / step
            assert abs(estimate - want) < ROUNDING, at
            assert estimate <= ERROR_BAR, at
            other = element(document, key, fine, pair[::-1])
            assert abs(value - swap * other) <= ERROR_BAR, at
            totals[axis] += value
        assert max(map(abs, totals)) <= TRANSLATION, (key, pair, totals)


def largest(document: dict, key: str, pair: tuple) -> float:
    entry = document[key][PAIRS.index(pair)]
    return max(abs(x) for row in entry["value"] for x in row)


def test_the_doublets_first_state_couples_to_neither_other():
    """The planar cation's first state is of the other reflection; the pair
    (1, 2) is the case's."""
    document = load(DOUBLETS)
    for key in COUPLINGS:
        assert largest(document, key, (0, 1)) < ERROR_BAR
        assert largest(document, key, (0, 2)) < ERROR_BAR
        assert largest(document, key, (1, 2)) > 1e-3


@pytest.mark.parametrize(
    "pair",
    [("xdw", "rms"), ("dw_xdw", "dw_xms")],
    ids=["equal weights", "dynamic weights"],
)
def test_two_forms_share_u_and_not_h_eff(pair: tuple):
    one, other = (load(f"h2co_skew_ccpvdz_sa3_{name}") for name in pair)
    for a, b in zip(one["rotation_coupling"], other["rotation_coupling"], strict=True):
        for x, y in zip(a["value"], b["value"], strict=True):
            assert x == pytest.approx(y, abs=ERROR_BAR)
    apart = [
        abs(abs(x) - abs(y))
        for a, b in zip(one["heff_coupling"], other["heff_coupling"], strict=True)
        for s, t in zip(a["value"], b["value"], strict=True)
        for x, y in zip(s, t, strict=True)
    ]
    assert max(apart) > 1e-5


@pytest.mark.slow
def test_one_component_made_again_is_the_committed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The generator's `--check` at dynamic weights: h_PQ and (U^T dU)_IJ of
    one pair and component, each within its error estimate."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    binary = os.environ.get(BINARY)
    if not binary:
        pytest.skip(f"{BINARY} names no release fbf to run on a card")
    monkeypatch.syspath_prepend(GENERATOR.parent)
    spec = importlib.util.spec_from_file_location(GENERATOR.stem, GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, GENERATOR.stem, generator)
    spec.loader.exec_module(generator)
    first = sys.modules["caspt2_nac_reference"]
    (case, *_) = generator.CASES
    runs = generator.Runs(Path(binary), tmp_path)
    assert first.check(case, OUT / f"{case['name']}.json", runs) < 1
