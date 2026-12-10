"""mcscf/gpu/tests/data/sa_terms_one_root.json, the z terms' reference at
one root (#3347): the file held to its generator's schema and bars with the
standard library alone, and (slow, the `tools` group) the generator rerun
against the committed file.

At casscf_hessian.json's one-root water, a seeded Z and three columns
Lambda in fb-mcscf's operator layout, and the mixed differences of Z . g:
l_ab (n x n), l_ax (n x 3) and third (3 x 3), each element with its error
estimate under a tenth of the device test's 1e-7 hartree/bohr^2.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
REFERENCE = json.loads((DATA / "sa_terms_one_root.json").read_text())
FIXTURE = json.loads((DATA / "casscf_hessian.json").read_text())

# The device test's bar, and the generator's on each estimate.
BAR = 1e-7
ESTIMATE_BAR = BAR / 10
COLUMNS = 3
# L_AB and the third term are symmetric, and Z . g is invariant to a
# translation: L_AB sums to zero over the atoms, each to its estimates.
SYMMETRY = 1e-8
SUM_RULE = 1e-8
# A regeneration: the same arithmetic on the same machine's libraries, the
# differences' rounding apart.
REGENERATION = 1e-9


def case() -> dict:
    return next(c for c in FIXTURE["cases"] if c["name"] == REFERENCE["case"])


def size() -> tuple[int, int]:
    """The operator's column length at one root and the coordinates."""
    c = case()
    m, nc, o = c["nmo"], c["ncore"], c["ncore"] + c["ncas"]
    pairs = sum(m - (nc if q < nc else o) for q in range(o))
    return pairs + c["na"] * c["nb"], 3 * len(c["atoms"])


def test_the_reference_holds_its_shapes_and_estimates():
    assert "casscf_hessian_prototype.py --z-terms" in REFERENCE["provenance"]["command"]
    assert (EMIT / "casscf_hessian_prototype.py").is_file()
    assert case()["weights"] == [1.0]
    assert REFERENCE["estimate_bar"] == ESTIMATE_BAR
    width, n = size()
    assert len(REFERENCE["z"]) == width
    assert [len(c) for c in REFERENCE["lambda"]] == [width] * COLUMNS
    shapes = {"l_ab": (n, n), "l_ax": (n, COLUMNS), "third": (COLUMNS, COLUMNS)}
    for key, (rows, columns) in shapes.items():
        for part in ("value", "estimate"):
            table = REFERENCE[key][part]
            assert len(table) == rows, key
            assert all(len(row) == columns for row in table), key
        worst = max(max(row) for row in REFERENCE[key]["estimate"])
        assert worst <= ESTIMATE_BAR, (key, worst)
    for key in ("l_ab", "third"):
        v = REFERENCE[key]["value"]
        for i, row in enumerate(v):
            for j, x in enumerate(row):
                assert abs(x - v[j][i]) < SYMMETRY, (key, i, j)
    l_ab = REFERENCE["l_ab"]["value"]
    for y in range(n):
        for k in range(3):
            total = sum(l_ab[3 * a + k][y] for a in range(n // 3))
            assert abs(total) < SUM_RULE, (y, k, total)
    assert abs(REFERENCE["energy_off_fixture"]) < 1e-10


@pytest.mark.slow
def test_the_generator_writes_the_committed_reference(tmp_path):
    """The generator rerun (about ten seconds) against the committed file:
    Z, Lambda (seeded, the CI parts by a projector, so any basis of the
    singlets gives them) and every difference."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    out = tmp_path / "sa_terms_one_root.json"
    subprocess.run(
        [
            sys.executable,
            str(EMIT / "casscf_hessian_prototype.py"),
            "--z-terms",
            str(out),
        ],
        check=True,
        cwd=ROOT,
    )
    fresh = json.loads(out.read_text())
    worst = 0.0
    for old, new in zip(
        [REFERENCE["z"], *REFERENCE["lambda"]],
        [fresh["z"], *fresh["lambda"]],
        strict=True,
    ):
        for x, y in zip(old, new, strict=True):
            worst = max(worst, abs(x - y))
    for key in ("l_ab", "l_ax", "third"):
        for old, new in zip(REFERENCE[key]["value"], fresh[key]["value"], strict=True):
            for x, y in zip(old, new, strict=True):
                worst = max(worst, abs(x - y))
    print(f"regeneration's largest difference: {worst:.2e}")
    assert worst < REGENERATION
