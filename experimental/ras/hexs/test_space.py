"""The checks of `space.py` (#5775), with no molecule: `HexsFCI` against
the dense oracle at seeded random integrals, `min_holes = 0` against
`RasSpace`, the dimensions against a determinant count, the refusals.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_space.py

from the repository root.
"""

from __future__ import annotations

import numpy
import pytest
from raspt2 import states as raspt2_states

from hexs import space

rasci = raspt2_states.rasci
SEED = 5775
NELEC = (3, 3)
NROOTS = 4
# Two diagonalizations: the acceptance's bar.
ROOTS = 1e-10
SPECS = {
    "hexs_140": {"ras": [1, 4, 0], "max_holes": 1, "max_electrons": 0, "min_holes": 1},
    "ground_140": {
        "ras": [1, 4, 0],
        "max_holes": 1,
        "max_electrons": 0,
        "min_holes": 0,
    },
    "dexs_140": {"ras": [1, 4, 0], "max_holes": 2, "max_electrons": 0, "min_holes": 2},
    "hexs_231": {"ras": [2, 3, 1], "max_holes": 2, "max_electrons": 1, "min_holes": 1},
}


def integrals(norb: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Seeded random h and (pq|rs) with the integrals' eightfold symmetry."""
    rng = numpy.random.default_rng(SEED + norb)
    h = rng.standard_normal((norb, norb))
    g = rng.standard_normal((norb,) * 4)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    return h + h.T, g / 8


def solver(spec: dict) -> space.HexsFCI:
    return space.HexsFCI(
        spec["ras"], spec["max_holes"], spec["max_electrons"], spec["min_holes"]
    )


@pytest.mark.parametrize("name", SPECS)
def test_roots_are_the_dense_ones(name):
    """The lowest four roots against the oracle's, each vector exactly zero
    outside the space."""
    spec = SPECS[name]
    norb = sum(spec["ras"])
    h, g = integrals(norb)
    energies, vectors = solver(spec).kernel(h, g, norb, NELEC, nroots=NROOTS)
    holes = spec["min_holes"], spec["max_holes"]
    exact, _ = rasci.dense(h, g, norb, NELEC, spec["ras"], holes, spec["max_electrons"])
    miss = numpy.abs(numpy.array(energies) - exact[:NROOTS]).max()
    print(f"{name}: {len(exact)} singlets, roots {energies}, miss {miss:.1e}")
    assert miss < ROOTS
    outside = numpy.ones(vectors[0].size, dtype=bool)
    outside[space.members(norb, NELEC, spec)] = False
    assert outside.any()
    for c in vectors:
        assert numpy.all(c.reshape(-1)[outside] == 0.0)


@pytest.mark.parametrize("name", SPECS)
def test_dimension_is_the_count(name):
    """The blocks tile the determinants the definition keeps, each once."""
    spec = SPECS[name]
    norb = sum(spec["ras"])
    s = solver(spec).space(norb, NELEC)
    kept = space.members(norb, NELEC, spec)
    print(f"{name}: {s.dimension} determinants, {len(s.blocks)} blocks")
    assert s.dimension == len(kept)
    assert numpy.array_equal(numpy.sort(s.elements), kept)
    for first, a, b in s.blocks:
        ia, ib, _ = s.determinants[first]
        assert [ia, ib] == [s.alpha.classes[a][2], s.beta.classes[b][2]]


@pytest.mark.parametrize("name", SPECS)
def test_no_lower_limit_is_ras_space(name):
    """`min_holes = 0` is `RasSpace`: blocks, dimension, element order."""
    spec = SPECS[name]
    norb = sum(spec["ras"])
    limits = spec["ras"], spec["max_holes"], spec["max_electrons"]
    ours = space.HexsSpace(norb, NELEC, *limits)
    theirs = rasci.RasSpace(norb, NELEC, *limits)
    assert ours.blocks == theirs.blocks
    assert ours.extended_blocks == theirs.extended_blocks
    assert ours.determinants == theirs.determinants
    assert ours.dimension == theirs.dimension
    assert numpy.array_equal(ours.elements, theirs.elements)


def test_refuses_min_above_max():
    with pytest.raises(ValueError, match="above max_holes"):
        space.HexsSpace(5, NELEC, [1, 4, 0], 1, 0, 2)


def test_refuses_min_with_no_ras1():
    with pytest.raises(ValueError, match="n1 = 0"):
        space.HexsSpace(5, NELEC, [0, 5, 0], 1, 0, 1)


def test_refuses_min_above_what_ras1_holds():
    """Six electrons in five orbitals leave at most two holes in one."""
    with pytest.raises(ValueError, match="holes RAS1 can hold"):
        space.HexsSpace(5, NELEC, [1, 4, 0], 3, 0, 3)


def test_refuses_a_negative_min():
    with pytest.raises(ValueError, match="negative"):
        space.HexsSpace(5, NELEC, [1, 4, 0], 1, 0, -1)
