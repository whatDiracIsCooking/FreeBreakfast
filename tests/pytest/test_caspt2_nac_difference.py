"""The CASPT2 coupling's differences (mrpt/gpu/tests/data/caspt2_nac/) and
their generator, `tools/emit/caspt2_nac_reference.py`: the signs it carries
a displaced point's U and H_eff into, and its refusal of a point whose
overlaps leave them open; and its `--check` (`slow`), h_PQ and (U^T dU)_IJ
of one pair and one component made again, each within its committed error
estimate.

The second runs the `fbf` binary, so it needs a card, and no pytest case
takes one on its own (docs/testing.md, "Beside the cargo half"): it runs
where BINARY names a release `fbf`, under the card's lock, and is a skip by its
reason elsewhere, the nightly among them. It is no module of the weekly's
generator leg, which takes no skip; the density's rerun, which needs no
card, is, in `test_caspt2_nac_reference.py`.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "emit" / "caspt2_nac_reference.py"
BINARY = "FB_REFERENCE_BINARY"


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    monkeypatch.syspath_prepend(GENERATOR.parent)
    spec = importlib.util.spec_from_file_location(GENERATOR.stem, GENERATOR)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, GENERATOR.stem, module)
    spec.loader.exec_module(module)
    return module


# Two roots, their rotation and H_eff over the rotated states, and a point
# of the same states: its second root and first rotated state of the other
# sign.
COS, SIN = 0.8, 0.6
R0 = {"ncore": 0, "rotation": [[COS, -SIN], [SIN, COS]]}
HEFF = [[-1.0, 0.1], [0.1, -0.5]]
POINT = {
    "rotation": [[-COS, -SIN], [SIN, -COS]],
    "heff": [[-1.0, -0.1], [-0.1, -0.5]],
    "energies": [-1.02, -0.48],
}


def align(generator, monkeypatch: pytest.MonkeyPatch, overlap: list) -> dict:
    """`aligned` of POINT at the roots' `overlap`."""
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    monkeypatch.setattr(generator, "overlaps", lambda *_: numpy.array(overlap))
    arrays = [
        {k: numpy.array(v) if isinstance(v, list) else v for k, v in p.items()}
        for p in (R0, POINT)
    ]
    return generator.aligned({"name": "two roots"}, *arrays, "k")


def test_a_point_is_carried_into_r0s_signs(generator, monkeypatch):
    found = align(generator, monkeypatch, [[1.0, 0.0], [0.0, -1.0]])
    assert found["rotation"].tolist() == R0["rotation"]
    assert found["heff"].tolist() == HEFF


# A root turned into the other, and overlaps whose diagonal is clear of zero
# and under MATCH; the third keeps each root and turns the rotated states.
@pytest.mark.parametrize(
    "overlap",
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.9, 0.4], [-0.4, -0.9]],
        [[0.995, -0.3], [0.3, -0.995]],
    ],
)
def test_a_point_of_ambiguous_signs_is_refused(generator, monkeypatch, overlap):
    with pytest.raises(SystemExit, match="ambiguous signs"):
        align(generator, monkeypatch, overlap)


@pytest.mark.slow
def test_one_component_made_again_is_the_committed_one(generator, tmp_path: Path):
    binary = os.environ.get(BINARY)
    if not binary:
        pytest.skip(f"{BINARY} names no release fbf to run on a card")
    (case,) = generator.CASES
    runs = generator.Runs(Path(binary), tmp_path)
    assert generator.check(case, generator.OUT / f"{case['name']}.json", runs) < 1
