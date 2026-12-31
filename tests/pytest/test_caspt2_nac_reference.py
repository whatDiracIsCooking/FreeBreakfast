"""mrpt/gpu/tests/data/caspt2_nac/, the CASPT2 coupling's references
(docs/caspt2_gradient.md, "The coupling"): the differences' file and the PT2
transition density held to their generator's schema and bars with the
standard library alone; and (`slow`, the `tools` group) the density made
again by `tools/emit/caspt2_nac_reference.py` from its committed inputs.
The differences need a card: `test_caspt2_nac_difference.py` makes one of
them again.
"""

from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
OUT = DATA / "caspt2_nac"
EMIT = ROOT / "tools" / "emit" / "caspt2_nac_reference.py"
CASE = "h2co_skew_ccpvdz_sa3"
DENSITY = "pt2_transition_density"
DENSITY_CASE = "h2o_skew_631g_cas44_sa3"
DOCUMENT = json.loads((OUT / f"{CASE}.json").read_text())
MANIFEST = json.loads((OUT / DENSITY / f"{DENSITY}.json").read_text())

STEP = 2.5e-3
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
# A 3 x 3 orthogonal matrix against its transpose, and H_eff's eigenpairs.
UNITARY = 1e-12
N = 3
ATOMS = 4
PAIRS = [(0, 1), (0, 2), (1, 2)]
# Each coupling: the displaced matrix, R0's basis and the sign under a swap
# of the pair.
COUPLINGS = {
    "heff_coupling": ("heff", "vectors", 1),
    "rotation_coupling": ("rotation", "rotation", -1),
}
DENSITY_TOLERANCES = {
    "e0_determinants": 1e-12,
    "h0_symmetry": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "reference_energy": 1e-10,
    "coupled_residual": 1e-11,
    "outside": 1e-12,
    "rotation": 1e-10,
    "active_rotation": 1e-10,
}
# A rerun from the committed inputs: the same arithmetic over the same
# arrays, so the coupled solve's residual (1e-11) and the rounding apart.
RERUN_BAR = 1e-10


def difference(matrices: list, spacing: int) -> list:
    """The five-point central difference of `matrices`, one a point."""
    at = dict(zip(POINTS, matrices, strict=True))
    one, two = spacing, 2 * spacing
    return [
        [
            (at[-two][i][j] - 8 * at[-one][i][j] + 8 * at[one][i][j] - at[two][i][j])
            / (12 * spacing * STEP)
            for j in range(N)
        ]
        for i in range(N)
    ]


def element(key: str, derivative: list, p: int, q: int) -> float:
    """h_PQ or (U^T dU)_PQ of a derivative, R0's basis the file's."""
    basis = DOCUMENT[COUPLINGS[key][1]]
    if key == "rotation_coupling":
        return sum(basis[i][p] * derivative[i][q] for i in range(N))
    return sum(
        basis[i][p] * derivative[i][j] * basis[j][q] for i in range(N) for j in range(N)
    )


def test_the_directory_holds_the_cases_alone():
    assert {p.name for p in OUT.iterdir()} == {f"{CASE}.json", DENSITY}
    assert {p.name for p in (OUT / DENSITY).iterdir()} == {
        f"{DENSITY}.json",
        DENSITY_CASE,
    }
    assert {p.stem for p in (OUT / DENSITY / DENSITY_CASE).iterdir()} == {
        "h1",
        "b",
        "ci",
        "pt2_density",
    }


def test_the_file_names_its_generator_and_its_case():
    provenance = DOCUMENT["provenance"]
    assert f"tools/emit/{EMIT.name}" in provenance["command"]
    assert provenance["backend"] in ("CUDA", "HIP")
    assert provenance["card"] and provenance["revision"]
    assert len(provenance["binary_sha256"]) == 64
    source = json.loads((DATA / "qd_nevpt2_gradient" / f"{CASE}.json").read_text())
    assert DOCUMENT["atoms"] == source["atoms"]
    assert (DOCUMENT["basis"], DOCUMENT["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert DOCUMENT["weights"] == pytest.approx([1 / N] * N, abs=ROUNDING)
    assert (DOCUMENT["step"], DOCUMENT["points"]) == (STEP, POINTS)
    bars = [DOCUMENT[k] for k in ("error_bar", "translation_bar", "noise_bound")]
    assert bars == [ERROR_BAR, TRANSLATION, NOISE]
    head, own = DOCUMENT["config"].split("[caspt2]\n")
    assert own == 'multistate = "xms"\nshift = 0.2\n'
    assert f"conv_tol_grad = {CONV_TOL_GRAD!r}\n" in head


def test_every_point_converged_and_named_its_states():
    assert 0 < DOCUMENT["max_gradient_norm"] < CONV_TOL_GRAD
    assert 0 < DOCUMENT["max_residual"] <= RESIDUAL
    assert MATCH < DOCUMENT["least_match"] <= 1
    checks = DOCUMENT["checks"]
    for key in ("heff_noise", "rotation_noise"):
        assert 0 <= checks[key] <= NOISE
    assert 0 <= checks["hellmann_feynman"] <= ERROR_BAR


def test_the_matrices_at_r0_are_columns_over_the_rotated_states():
    """U orthogonal, each column's largest component positive, and H_eff
    times R's columns its eigenvalues times them."""
    u, h, r = (DOCUMENT[k] for k in ("rotation", "heff", "vectors"))
    energies = DOCUMENT["energies"]
    assert energies == sorted(energies)
    for m in (u, r):
        for i, j in itertools.product(range(N), repeat=2):
            dot = sum(m[k][i] * m[k][j] for k in range(N))
            assert dot == pytest.approx(float(i == j), abs=UNITARY)
        for j in range(N):
            assert max((m[k][j] for k in range(N)), key=abs) > 0
    for i, k in itertools.product(range(N), repeat=2):
        product = sum(h[i][j] * r[j][k] for j in range(N))
        assert product == pytest.approx(r[i][k] * energies[k], abs=ROUNDING * 1e2)


@pytest.mark.parametrize("key", COUPLINGS)
def test_each_coupling_is_its_matrix_difference_within_its_bars(key: str):
    matrix, _, swap = COUPLINGS[key]
    entries = DOCUMENT[key]
    assert [(e["bra"], e["ket"]) for e in entries] == PAIRS
    totals = {pair: [0.0] * 3 for pair in PAIRS}
    for atom, axis in itertools.product(range(ATOMS), range(3)):
        matrices = DOCUMENT["displaced"][atom][axis][matrix]
        assert len(matrices) == len(POINTS)
        fine, coarse = difference(matrices, 1), difference(matrices, 2)
        for entry, (p, q) in zip(entries, PAIRS, strict=True):
            at = f"{key} {(p, q)} atom {atom} axis {axis}"
            value = element(key, fine, p, q)
            twice = element(key, coarse, p, q)
            assert abs(entry["value"][atom][axis] - value) < ROUNDING, at
            assert abs(entry["five_point_2h"][atom][axis] - twice) < ROUNDING, at
            estimate = entry["error_estimate"][atom][axis]
            want = abs(value - twice) + NOISE / STEP
            assert abs(estimate - want) < ROUNDING, at
            assert estimate <= ERROR_BAR, at
            other = element(key, fine, q, p)
            assert abs(value - swap * other) <= ERROR_BAR, at
            totals[p, q][axis] += value
    for pair, total in totals.items():
        assert max(map(abs, total)) <= TRANSLATION, (key, pair, total)


def test_the_density_manifest_records_its_generator_and_gates():
    command = MANIFEST["provenance"]["command"]
    assert f"tools/emit/{EMIT.name} --pt2-density" in command
    assert MANIFEST["tolerances"] == DENSITY_TOLERANCES
    assert list(MANIFEST["cases"]) == [DENSITY_CASE]
    record = MANIFEST["cases"][DENSITY_CASE]
    assert set(record["checks"]) == set(DENSITY_TOLERANCES)
    for key, bar in DENSITY_TOLERANCES.items():
        assert record["checks"][key] < bar, key
    assert record["weights"] == pytest.approx([1 / N] * N, abs=ROUNDING)
    # Every ordered pair, M = N too, has something to compare.
    assert min(map(min, record["largest"])) > 1e-3


def npy_header(name: str) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = (OUT / DENSITY / DENSITY_CASE / f"{name}.npy").read_bytes()
    assert raw[:8] == b"\x93NUMPY\x01\x00", name
    length = int.from_bytes(raw[8:10], "little")
    return ast.literal_eval(raw[10 : 10 + length].decode("latin1"))


def test_the_density_arrays_have_the_readme_layouts():
    record = MANIFEST["cases"][DENSITY_CASE]
    nmo = record["ncore"] + record["nact"] + record["nvirt"]
    n = record["nroots"]
    shapes = {
        "h1": (nmo, nmo),
        "b": (record["naux"], nmo, nmo),
        "ci": (n, 6, 6),
        "pt2_density": (n, n, nmo, nmo),
    }
    for name, shape in shapes.items():
        header = npy_header(name)
        assert header["shape"] == shape, name
        assert (header["descr"], header["fortran_order"]) == ("<f8", True), name


def test_the_density_is_zero_outside_its_three_blocks():
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    record = MANIFEST["cases"][DENSITY_CASE]
    density = numpy.load(OUT / DENSITY / DENSITY_CASE / "pt2_density.npy").copy()
    core = slice(0, record["ncore"])
    act = slice(record["ncore"], record["ncore"] + record["nact"])
    virt = slice(act.stop, None)
    for x, y in ((act, core), (virt, act), (virt, core)):
        assert numpy.abs(density[:, :, x, y]).max() > 1e-3
        density[:, :, x, y] = 0.0
    assert numpy.abs(density).max() < DENSITY_TOLERANCES["outside"]


@pytest.mark.slow
def test_the_generator_reproduces_the_density(tmp_path: Path):
    """The density from its committed inputs, every gate of the oracle's
    three passes and of the turned active orbitals' among them (about a
    minute)."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--pt2-density", "--committed", "--out", tmp_path, seconds=180)
    fresh = numpy.load(tmp_path / DENSITY_CASE / "pt2_density.npy")
    want = numpy.load(OUT / DENSITY / DENSITY_CASE / "pt2_density.npy")
    miss = float(numpy.abs(fresh - want).max())
    print(f"regeneration's largest difference: {miss:.1e}")
    assert miss < RERUN_BAR
