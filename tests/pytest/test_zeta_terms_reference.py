"""mcscf/gpu/tests/data/zeta_terms.json, the zeta term's references
(#4067): the file held to its generator's schema and bars with the standard
library alone, and (slow, the `tools` group) the generator rerun against the
committed file.

At casscf_hessian.json's h2o_631g_sa2 and h2o_631g_sa3, every pair's Theta a
parameter, a seeded zeta and three columns Lambda in fb-mcscf's operator
layout at `Every`, and the mixed differences of T = sum_{r<s} zeta_sr
<c_s|H|c_r>: lxy (n x n), lxl and its three restrictions (n x 3), lxx and
its two (3 x 3), each element with its error estimate under a tenth of the
device tests' 1e-7 hartree/bohr^2.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
REFERENCE = json.loads((DATA / "zeta_terms.json").read_text())
FIXTURE = json.loads((DATA / "casscf_hessian.json").read_text())

CASES = ("h2o_631g_sa2", "h2o_631g_sa3")
SEED = 3352
# The device tests' bar, and the generator's on each estimate.
BAR = 1e-7
ESTIMATE_BAR = BAR / 10
COLUMNS = 3
# The entries over the coordinates (n x k, or n x n) and over the columns.
LXL = ("lxl", "lxl_orbital", "lxl_ci", "lxl_theta")
LXX = ("lxx", "lxx_orbital", "lxx_ci")
# A regeneration: the same arithmetic on the same machine's libraries, the
# differences' rounding apart.
REGENERATION = 1e-9


def case(name: str) -> dict:
    return next(c for c in FIXTURE["cases"] if c["name"] == name)


def size(name: str) -> tuple[int, int, int]:
    """The roots, the operator's column length at `Every` (the packed
    pairs, each root's determinants, a Theta per pair) and the
    coordinates."""
    c = case(name)
    m, nc, o = c["nmo"], c["ncore"], c["ncore"] + c["ncas"]
    nr = len(c["weights"])
    pairs = sum(m - (nc if q < nc else o) for q in range(o))
    width = pairs + nr * c["na"] * c["nb"] + nr * (nr - 1) // 2
    return nr, width, 3 * len(c["atoms"])


def worst_gap(a: list, b: list) -> float:
    """The largest |a - b| over two equal-shaped lists of numbers or rows."""
    if isinstance(a, float):
        return abs(a - b)
    return max((worst_gap(x, y) for x, y in zip(a, b, strict=True)), default=0.0)


def test_the_reference_holds_its_schema():
    assert "casscf_hessian_prototype.py --zeta" in REFERENCE["provenance"]["command"]
    assert (EMIT / "casscf_hessian_prototype.py").is_file()
    assert REFERENCE["seed"] == SEED
    assert REFERENCE["estimate_bar"] == ESTIMATE_BAR
    assert REFERENCE["bar"] == BAR
    assert tuple(REFERENCE["cases"]) == CASES
    for name, entry in REFERENCE["cases"].items():
        nr, width, n = size(name)
        assert len(entry["zeta"]) == nr * (nr - 1) // 2, name
        assert all(abs(z) <= 0.5 for z in entry["zeta"]), name
        assert isinstance(entry["t"], float), name
        assert [len(c) for c in entry["columns"]] == [width] * COLUMNS, name
        # The packed pairs and the Theta slots as drawn, up to 0.1; the CI
        # rows projected, so not bounded by the draw.
        pairs = width - nr * (nr - 1) // 2 - nr * case(name)["na"] * case(name)["nb"]
        for c in entry["columns"]:
            drawn = c[:pairs] + c[width - nr * (nr - 1) // 2 :]
            assert max(abs(x) for x in drawn) <= 0.1, name
        shapes = {"lxy": (n, n)}
        shapes |= dict.fromkeys(LXL, (n, COLUMNS))
        shapes |= dict.fromkeys(LXX, (COLUMNS, COLUMNS))
        assert set(shapes) | {"zeta", "t", "columns"} == set(entry), name
        for key, (rows, columns) in shapes.items():
            for part in ("value", "estimate"):
                table = entry[key][part]
                assert len(table) == rows, (name, key)
                assert all(len(row) == columns for row in table), (name, key)


def test_every_estimate_is_under_its_bar():
    for name, entry in REFERENCE["cases"].items():
        for key in ("lxy", *LXL, *LXX):
            worst = max(max(row) for row in entry[key]["estimate"])
            assert worst <= ESTIMATE_BAR, (name, key, worst)


def test_lxy_and_lxx_are_symmetric_within_their_estimates():
    for name, entry in REFERENCE["cases"].items():
        for key in ("lxy", "lxx"):
            v, e = entry[key]["value"], entry[key]["estimate"]
            for i, row in enumerate(v):
                for j, x in enumerate(row):
                    gap = abs(x - v[j][i])
                    assert gap <= 2 * max(e[i][j], e[j][i]), (name, key, i, j, gap)


def test_lxy_sums_to_zero_over_the_atoms():
    """T at fixed parameters is invariant to a translation along the
    Lowdin path: each column of lxy sums to zero over the atoms, per axis,
    within the sum of the summed elements' estimates."""
    for name, entry in REFERENCE["cases"].items():
        v, e = entry["lxy"]["value"], entry["lxy"]["estimate"]
        atoms = len(v) // 3
        for y in range(len(v)):
            for k in range(3):
                total = sum(v[3 * a + k][y] for a in range(atoms))
                bound = sum(e[3 * a + k][y] for a in range(atoms))
                assert abs(total) <= bound, (name, y, k, total, bound)


@pytest.mark.slow
def test_the_generator_writes_the_committed_reference(tmp_path):
    """The generator rerun (about ten seconds) against the committed file:
    zeta, Lambda (seeded, the CI parts by a projector, so any basis of the
    singlets gives them) and every difference."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    out = tmp_path / "zeta_terms.json"
    rerun(EMIT / "casscf_hessian_prototype.py", "--zeta", out, seconds=120)
    fresh = json.loads(out.read_text())
    worst = 0.0
    for name, old in REFERENCE["cases"].items():
        new = fresh["cases"][name]
        worst = max(worst, worst_gap(old["zeta"], new["zeta"]))
        worst = max(worst, worst_gap(old["t"], new["t"]))
        worst = max(worst, worst_gap(old["columns"], new["columns"]))
        for key in ("lxy", *LXL, *LXX):
            worst = max(worst, worst_gap(old[key]["value"], new[key]["value"]))
    print(f"regeneration's largest difference: {worst:.2e}")
    assert worst < REGENERATION
