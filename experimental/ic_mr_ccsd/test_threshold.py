"""`threshold.py`'s committed scans: complete, invariant to rotations, and
what they say of the cut; a cheap part of them made again."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metric  # noqa: E402
import solve  # noqa: E402
import states  # noqa: E402
import threshold  # noqa: E402

SCAN, STRETCH = threshold.load("scan"), threshold.load("stretch")
ROWS = [row for rows in (*SCAN.values(), *STRETCH.values()) for row in rows]


def test_every_entry():
    """Every eta and every point is there, and a row says whether it
    converged: |R~| under 1e-10 if it did."""
    for name in threshold.SCANNED:
        assert [r["eta"] for r in SCAN[name]] == list(threshold.ETAS)
    keys = [f"{e:.0e}" for e in threshold.STRETCH_ETAS]
    keys += [f"gno {e:.0e}" for e in threshold.SHIFTED_STRETCH]
    assert list(STRETCH) == keys
    for rows in STRETCH.values():
        assert [r["x"] for r in rows] == list(threshold.STRETCH)
    for row in ROWS:
        assert row["size"] == sum(row["kept"].values())
        assert row["converged"] == (row["residual"] is not None and row["macro"] < 50)
        if row["converged"]:
            assert row["residual"] < 1e-10
            assert row["least_kept"] > row["eta"]


def test_rotations():
    """At every eta each rotation keeps as many functions per class and
    changes the energy by less than 1e-7."""
    worst = 0.0
    for name in threshold.SCANNED:
        for row in SCAN[name]:
            assert row["converged"]
            for kind in threshold.KINDS:
                turned = row["rotations"][kind]
                assert turned["converged"] and turned["kept_same"]
                worst = max(worst, abs(turned["change"]))
    print(f"at most {worst:.1e}")
    assert worst < 1e-7


def largest_jump(key: str) -> float:
    return max(abs(s[3]) for s in threshold.steps(STRETCH[key]))


def test_the_recommendation():
    """Along the stretch the largest jump at 1e-5 is under 3e-5 hartree, and
    three times that or more at every other eta: at 1e-4 where functions are
    cut, from 1e-6 on at constant kept counts. The shifted cut is the same
    at 1e-4, its own scale."""
    jumps = {key: largest_jump(key) for key in STRETCH}
    print({k: f"{v:.1e}" for k, v in jumps.items()})
    good = ("1e-05", "gno 1e-04")
    assert max(jumps[k] for k in good) < 3e-5
    assert min(v for k, v in jumps.items() if k not in good) > 8e-5


def test_what_it_says(capsys):
    """`--summary` runs over the committed files."""
    threshold.summary()
    out = capsys.readouterr().out
    with capsys.disabled():
        print("\n" + out)
    assert "where kept counts change" in out


@pytest.mark.parametrize("eta", [1e-2, 1e-6])
def test_scan_again(eta):
    """LiH's rows made again: the energy to 1e-9, the counts equal."""
    name = "lih_str_631g_cas22"
    old = SCAN[name][threshold.ETAS.index(eta)]
    new = threshold.scan(name, eta)
    assert new["kept"] == old["kept"]
    assert abs(new["energy"] - old["energy"]) <= 1e-9


def test_stretch_again():
    """The equilibrium point at the default made again: 1e-8, the counts
    equal. It builds the case (30 s) if the cache has none."""
    old = STRETCH["1e-06"][threshold.STRETCH.index(1.0)]
    state = states.load(threshold._stretched(1.0))
    new = threshold.fields(solve.icmrccsd(state, eta=1e-6), 1e-6)
    print(f"{new['energy']:.10f}, {new['energy'] - old['energy']:.1e}")
    assert new["kept"] == old["kept"]
    assert abs(state["e_fci"] - old["e_fci"]) <= 1e-8
    assert abs(new["energy"] - old["energy"]) <= 1e-8


def test_steps():
    """`steps` gives a jump's size on a curve that is linear but for it, and
    `plateaus` the run of equal energies."""
    rows = [
        {
            "x": x,
            "energy": 0.1 * x + (0.5 if x > 3 else 0.0),
            "e_fci": 0.0,
            "kept": x > 3,
        }
        for x in range(7)
    ]
    found = {s[0]: s for s in threshold.steps(rows)}
    assert found[3][2] and found[3][3] == pytest.approx(0.5)
    assert not found[1][2] and found[1][3] == pytest.approx(0.0)
    energies = (0.0, 1e-7, 1.0, 1.0, 1.0)
    rows = [
        {"eta": 10.0**-n, "energy": e, "converged": True}
        for n, e in enumerate(energies)
    ]
    assert threshold.plateaus(rows) == [(1.0, 0.1), (1e-2, 1e-4)]


def test_shifted_cut():
    """The `SHIFTED` cut is over 2 and the normal-ordered doubles: `fields`
    reads the same functions as kept."""
    state = states.load(threshold.SHIFTED_CASE)
    space = states.space(state)
    c = space.embed(state["ci"])
    basis = metric.basis(space, c, 1e-5, **threshold.SHIFTED)
    count = sum((numpy.array(v) > 2e-5).sum() for v in basis.spectra.values())
    assert count == basis.size
