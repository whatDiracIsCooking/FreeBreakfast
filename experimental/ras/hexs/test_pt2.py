"""The checks of `pt2.py` (#5781): the projector and its two sides on a
small system with seeded vectors, and the recorded passes over every state.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_pt2.py

from the repository root. `results/pt2/<case>.json` is what `python -m
hexs.pt2` wrote, minutes a root; the cases here read it, and
`test_recorded_pass` makes one pass of each variant again.
"""

from __future__ import annotations

import functools

import numpy
import pytest
from raspt2 import internal, multistate, oracle

from hexs import pt2, space, states

caspt2 = pt2.caspt2
SEED = 5781
# Two sums over the same functions in another order.
ROUNDING = 1e-12
# The difference of the two variants against the refilling functions' own
# E2, the couplings between classes off (the issue's bar).
ACCOUNTED = 1e-10
# The oracle's own gates (`raspt2/test_oracle.py`'s).
E0 = 1e-10
GATES = {
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
    "e0_determinants": E0,
}
# The small system's limits: one hole exactly; one or two, where a function
# has determinants on both sides; no lower limit.
LIMITS = {"hexs": (1, 1), "mixed": (2, 1), "ground": (1, 0)}


@functools.cache
def small(key: str) -> dict:
    """Water's orbitals cut to its two core, five active and two virtual
    ones, with a seeded random vector of the space `LIMITS[key]` gives."""
    max_holes, min_holes = LIMITS[key]
    state = states.load("h2o_631g_hexs114")
    n = state["ncore"] + state["nact"] + 2
    limits = {"max_holes": max_holes, "min_holes": min_holes}
    state = state | limits
    kept = space.HexsSpace(5, (3, 3), state["ras"], max_holes, 0, min_holes).elements
    c = numpy.zeros(100)
    c[kept] = numpy.random.default_rng(SEED).standard_normal(kept.size)
    c = (c / numpy.linalg.norm(c)).reshape(10, 10)
    state |= {
        "h": state["h"][:n, :n],
        "b": state["b"][:, :n, :n],
        "mo": state["mo"][:, :n],
        "elements": kept,
        "cis": [c],
        "energies": [0.0],
        "weights": [1.0],
    }
    state["cis_ras"] = [states.extract(state, c)]
    return pt2.root(state, 0)


@functools.cache
def small_pass(key: str, variant: str) -> dict:
    return pt2.pt2(small(key), variant)


def test_subspaces():
    """The active Fock is block-diagonal wherever a limit binds: at the
    DEXS root too, whose upper limits alone do not."""
    for name in pt2.CASES:
        assert oracle.subspaces(states.load(name)) == [1, 4, 0], name
    assert oracle.subspaces(states.load("h2o_631g_hexs114_cas")) == [5]


def test_keep_is_the_oracle():
    """ "keep" is `raspt2.oracle.oracle` on the state, every number."""
    state = small("hexs")
    direct = oracle.oracle(state, "block")
    ours = small_pass("hexs", "keep")
    assert oracle.record(ours) == oracle.record(direct)
    for key in ("s_raw", "h_raw"):
        assert (ours[key] != direct[key]).nnz == 0
    assert numpy.array_equal(ours["v_raw"], direct["v_raw"])


def test_no_lower_limit():
    """At `min_holes = 0` nothing refills: the variants are equal exactly,
    here and at the ground partners; the wrap is gone after the call."""
    assert oracle.record(small_pass("ground", "keep")) == oracle.record(
        small_pass("ground", "project")
    )
    assert caspt2.Space.__name__ == "Space" and caspt2.apply_h.__name__ == "apply_h"


@pytest.mark.parametrize("key", LIMITS)
def test_two_sides_span_the_class(key):
    """The two projectors sum to the identity on each class's determinants
    exactly; the two parts' metric ranks sum to at least the class's (and to
    it where the vector has one hole count); and the wrapped passes' S and
    right-hand side are the parts' own, by the other route."""
    state = small(key)
    built = internal.sector(state)
    parts = pt2.classes(state, built)
    hc0 = numpy.asarray(
        built["hc0"][
            built["rows_all"] // built["space"].n, built["rows_all"] % built["space"].n
        ]
    ).ravel()
    slices = small_pass(key, "keep")["slices"]
    split = 0
    for name, p in parts.items():
        assert (p["keep"] + p["refill"] != p["all"]).nnz == 0, name
        assert abs(p["keep"].T @ p["refill"]).sum() == 0.0
        rank = {
            side: caspt2.blockwise(
                (phi.T @ phi).tocsr(),
                lambda blk: (caspt2.kept_basis(blk), numpy.zeros(0)),
            )[0].shape[1]
            for side, phi in p.items()
        }
        print(f"{key} {name}: ranks {rank}")
        assert rank["keep"] + rank["refill"] >= rank["all"]
        if state["min_holes"] == state["max_holes"]:
            assert rank["keep"] + rank["refill"] == rank["all"]
        norms = [numpy.asarray(p[x].power(2).sum(axis=0)) for x in ("keep", "refill")]
        split += int(((norms[0] > 0) & (norms[1] > 0)).sum())
        for side, variant in (("all", "keep"), ("keep", "project")):
            result, part = small_pass(key, variant), slices[name]
            s = p[side].T @ p[side]
            assert abs(s - result["s_raw"][part, part]).max() < ROUNDING
            v = p[side].T @ hc0
            assert numpy.abs(v - result["v_raw"][part]).max(initial=0.0) < ROUNDING
    print(f"{key}: {split} functions with determinants on both sides")
    # A function of a vector with one hole count has one too.
    assert (split > 0) == (key == "mixed")


def test_projected_h0():
    """H0 over the projected functions by another route: F as a matrix
    applied to `classes`' columns, against the wrapped pass."""
    state = small("mixed")
    built = internal.sector(state)
    sp, rows = built["space"], built["rows_all"]
    result = small_pass("mixed", "project")
    f_a, f_b = sp.one_body(result["fock"])
    parts = pt2.classes(state, built)
    phi = numpy.hstack([p["keep"].toarray() for p in parts.values()])
    out = numpy.empty_like(phi)
    for k, x in enumerate(phi.T):
        c = numpy.zeros(sp.shape)
        c[rows // sp.n, rows % sp.n] = x
        out[:, k] = (f_a @ c + (f_b @ c.T).T)[rows // sp.n, rows % sp.n]
    miss = numpy.abs(phi.T @ out - result["h_raw"].toarray()).max()
    print(f"H0 over the projected functions: miss {miss:.1e}")
    assert miss < 1e-11


def test_uncoupled_difference():
    """With no coupling between classes, "keep" less "project" is the
    refilling functions' own E2, each class and shift; and in the mixed
    space, where a function is one sum of both parts, it is not."""
    passes = {v: small_pass("hexs", v)["solutions"] for v in pt2.VARIANTS}
    mixed = {v: small_pass("mixed", v)["solutions"] for v in pt2.VARIANTS}

    def miss(p):
        return max(
            abs(
                p["keep"][s]["uncoupled"][c]
                - p["project"][s]["uncoupled"][c]
                - p["refill"][s]["uncoupled"][c]
            )
            for s in pt2.SHIFTS
            for c in caspt2.CLASSES
        )

    print(f"uncoupled miss: one hole count {miss(passes):.1e}, mixed {miss(mixed):.1e}")
    assert miss(passes) < ACCOUNTED
    assert miss(mixed) > ACCOUNTED


def test_coupled_difference(monkeypatch):
    """What couples a refilling function to a hole-keeping one is the
    Fock's RAS1 rows against the core and the virtuals: with f_{i,1s} and
    f_{1s,a} zeroed the coupled difference too is the refilling functions'
    own E2; with them it is not."""

    def left(passes, s):
        e = [passes[v]["solutions"][s]["total"] for v in pt2.VARIANTS]
        return abs(e[0] - e[1] - e[2])

    state = small("hexs")
    plain, one_s = caspt2.fock, state["ncore"]
    active = range(one_s, one_s + state["nact"])
    outer = [p for p in range(state["h"].shape[0]) if p not in active]

    def cut(h, b, d):
        f = plain(h, b, d)
        f[one_s, outer] = f[outer, one_s] = 0.0
        return f

    whole = {v: small_pass("hexs", v) for v in pt2.VARIANTS}
    monkeypatch.setattr(caspt2, "fock", cut)
    without = {v: pt2.pt2(state, v) for v in pt2.VARIANTS}
    for s in pt2.SHIFTS:
        print(f"coupled {s}: {left(whole, s):.1e}, no 1s row {left(without, s):.1e}")
        assert left(without, s) < ACCOUNTED
        assert left(whole, s) > ACCOUNTED


@pytest.mark.parametrize("variant", ("keep", "project"))
def test_multistate_context(variant):
    """`projected` around `raspt2.multistate` over one state is `pt2`."""
    state = small("hexs")
    with pt2.projected(state, variant):
        one = multistate.multistate(
            state, "block", {"xms": multistate.FORMS["xms"]}, weights=[1.0]
        )
    alone = small_pass("hexs", variant)
    for s in pt2.SHIFTS:
        got = one["forms"]["xms"]["shifts"][s]["heff"][0][0]
        assert abs(got - alone["e_ref"] - alone["solutions"][s]["corrected"]) < 1e-12


@pytest.mark.parametrize("name", pt2.CASES)
def test_recorded(name):
    """Over every root of every state: the oracle's gates under each
    variant, the two variants' uncoupled difference accounted for, and at
    the ground partners no difference."""
    out = pt2.stored(name)
    state = states.load(name)
    assert [e["root"] for e in out["roots"]] == list(range(len(state["cis"])))
    for e in out["roots"]:
        assert abs(e["energy"] - state["energies"][e["root"]]) < 1e-9
        for variant, entry in e["variants"].items():
            checks = entry["checks"]
            assert checks["zero_shift_bitwise"]
            assert checks["cas_projection"] == 0.0
            for key, bar in GATES.items():
                assert checks[key] < bar, (e["root"], variant, key, checks[key])
            solution = entry["solutions"]["none"]
            for c in caspt2.CLASSES:
                d = entry["denominators"][c]
                assert d["kept"] == solution["kept"][c]
                assert d["least"] == solution["least_denominator"][c]
        if state["min_holes"] == 0:
            assert (
                e["variants"]["keep"]["solutions"]
                == (e["variants"]["project"]["solutions"])
            )
            assert set(e["keep_minus_project"].values()) == {0.0}
            continue
        for s, entry in e["refill"].items():
            assert entry["uncoupled_miss"] < ACCOUNTED, (e["root"], s)
        print(
            f"{name} {e['root']}: coupled {e['keep_minus_project']['none']:.3e}, "
            f"refilling functions alone {e['refill']['none']['alone']:.3e}, uncoupled "
            f"{e['refill']['none']['uncoupled']:.3e}, miss "
            f"{e['refill']['none']['uncoupled_miss']:.1e}"
        )


def test_recorded_pass():
    """Water's DEXS root through "keep" and "project" again, against the
    file."""
    one = pt2.root(states.load("h2o_631g_hexs114_dexs"), 0)
    recorded = pt2.stored("h2o_631g_hexs114_dexs")["roots"][0]["variants"]
    for variant in ("keep", "project"):
        got = oracle.record(pt2.pt2(one, variant))["solutions"]
        for s in pt2.SHIFTS:
            want = recorded[variant]["solutions"][s]
            assert got[s]["kept"] == want["kept"]
            assert abs(got[s]["corrected"] - want["corrected"]) < 1e-10
