"""`states.py`'s cases against PySCF, `space.py` and each other."""

from __future__ import annotations

import functools
import pathlib
import sys

import numpy
import pytest
from pyscf.fci import addons, cistring, direct_spin1

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import space as sp  # noqa: E402
import states  # noqa: E402

# (nfrozen, nc, na, nv, active electrons) of every case.
COUNTS = {
    "h2o_631g_cas22": (1, 3, 2, 7, 2),
    "h2o_631g_cas44": (1, 2, 4, 6, 4),
    "h2o_631g_cas44_random": (1, 2, 4, 6, 4),
    "h2o_631g_cas00": (1, 4, 0, 8, 0),
    "h2o_631g_cas21": (1, 3, 1, 8, 2),
    "h2o_631g_cas01": (1, 4, 1, 7, 0),
    "h2o_631g_cas42": (1, 2, 2, 8, 4),
    "heh2_sto3g_cas22": (0, 1, 2, 0, 2),
    "h2_str_631gss_cas22": (0, 0, 2, 8, 2),
    "lih_str_631g_cas22": (0, 1, 2, 8, 2),
    "h2_631g_cas00": (0, 1, 0, 3, 0),
    "lih_h2_far": (0, 2, 2, 11, 2),
}
COUNTS |= {"h4_trapezoid": (0, 1, 2, 5, 2)}
OF_CURVE = {
    "h2o_stretch": (1, 2, 4, 6, 4),
    "lih": (0, 1, 2, 8, 2),
    "h4": (0, 1, 2, 5, 2),
    "h4_broken": (0, 1, 2, 5, 2),
    "n2": (2, 2, 6, 0, 6),
}
COUNTS |= {case: OF_CURVE[c] for c, xs in states.CURVES.items() for case in xs.values()}
SPANS = ("heh2_sto3g_cas22", "h2_str_631gss_cas22")

load = functools.lru_cache(maxsize=4)(states.load)


@functools.cache
def spaces(*counts):
    return sp.Space(*counts)


def space(name):
    state = load(name)
    return spaces(state["nc"], state["na"], state["nv"], state["nelec"])


def active_problem(state: dict) -> tuple:
    """The active orbitals' h with the core's field, their g, and the core's
    energy with e_const: PySCF's CASCI over the case's own integrals."""
    h, g, nc = state["h"], state["g"], state["nc"]
    c, a = slice(0, nc), slice(nc, nc + state["na"])
    field = h + 2 * numpy.einsum("pqii->pq", g[:, :, c, c])
    field = field - numpy.einsum("piiq->pq", g[:, c, c, :])
    e_core = state["e_const"] + numpy.trace(h[c, c]) + numpy.trace(field[c, c])
    return field[a, a], g[a, a, a, a], e_core


@pytest.mark.parametrize("name", states.CASES)
def test_reference(name):
    """The case has the shape its row says; <0|H|0> by `apply_h` is E_ref,
    PySCF's over all the orbitals, and, where the reference is a CAS root,
    the CASCI's lowest singlet: 1e-10."""
    state = load(name)
    got = tuple(state[k] for k in ("nfrozen", "nc", "na", "nv"))
    assert (*got, sum(state["nelec"])) == COUNTS[name]
    assert abs(numpy.linalg.norm(state["ci"]) - 1.0) <= 1e-12
    c0 = space(name).embed(state["ci"])
    e = numpy.vdot(c0, space(name).apply_h(c0, state["h"], state["g"]))
    miss = abs(e + state["e_const"] - state["e_ref"])
    h1, h2, e_core = active_problem(state)
    root = 0.0
    if state["na"]:
        solver = addons.fix_spin_(direct_spin1.FCI(), shift=2.0, ss=0)
        solver.conv_tol, solver.verbose = 1e-14, 0
        e, _ = solver.kernel(h1, h2, state["na"], state["nelec"])
        root = e_core + float(e) - state["e_ref"]
    print(f"{name}: <0|H|0> miss {miss:.1e}, E_CASCI - E_ref {root:.1e}")
    assert miss <= 1e-10
    if name == "h2o_631g_cas44_random":
        assert root < -1e-4, "the random reference is a root"
    else:
        assert abs(root) <= 1e-10


@pytest.mark.parametrize("name", states.CASES)
def test_fci(name):
    """<FCI|H|FCI> by `apply_h` at PySCF's vector is E_FCI: 1e-9."""
    state = load(name)
    c = state["fci"]
    assert abs(numpy.linalg.norm(c) - 1.0) <= 1e-12
    e = numpy.vdot(c, space(name).apply_h(c, state["h"], state["g"]))
    miss = abs(e + state["e_const"] - state["e_fci"])
    overlap = abs(numpy.vdot(c, space(name).embed(state["ci"])))
    print(f"{name}: miss {miss:.1e}, |<0|FCI>| {overlap:.4f}")
    assert miss <= 1e-9
    assert state["e_fci"] < state["e_ref"]


def test_far_pair():
    """Both energies of the pair are its fragments' sums: 1e-9."""
    pair, parts = load("lih_h2_far"), states.FRAGMENTS["lih_h2_far"]
    for key in ("e_ref", "e_fci"):
        miss = pair[key] - sum(load(p)[key] for p in parts)
        print(f"{key}: {miss:.2e}")
        assert abs(miss) <= 1e-9


@pytest.mark.parametrize("name", ["h2o_631g_cas21", "h2o_631g_cas01", "h2o_631g_cas42"])
def test_same_determinant(name):
    """The repartitioned cases are `h2o_631g_cas00`'s determinant, bitwise."""
    state, closed = load(name), load("h2o_631g_cas00")
    for key in ("h", "g", "e_const", "e_ref", "e_fci"):
        assert numpy.array_equal(state[key], closed[key]), key
    ours = space(name).embed(state["ci"])
    assert numpy.array_equal(ours, space("h2o_631g_cas00").embed(closed["ci"]))


def reflected_ci(state: dict) -> numpy.ndarray:
    """An H4 case's CI vector over the active orbitals that the reflection
    exchanging the two H2 keeps, the odd one first (the square's own point
    group has its axes elsewhere)."""
    mo, a = state["mo"], slice(state["nc"], state["nc"] + 2)
    # Every AO is an s function: the reflection exchanges the two halves.
    r = numpy.linalg.inv(mo)[a] @ numpy.roll(mo, len(mo) // 2, axis=0)[:, a]
    parity, u = numpy.linalg.eigh(0.5 * (r + r.T))
    assert abs(parity - [-1, 1]).max() <= 1e-8
    return addons.transform_ci(state["ci"], state["nelec"], u)


def test_two_h4_solutions():
    """The symmetric CAS(2,2) is two closed shells over the reflection's
    orbitals at every ratio, equal at the square: one state all along. The
    broken one is lower but at the square; FCI is the same: 1e-9."""
    for ratio in states.CURVES["h4"]:
        symmetric = load(states.CURVES["h4"][ratio])
        broken = load(states.CURVES["h4_broken"][ratio])
        assert abs(symmetric["e_fci"] - broken["e_fci"]) <= 1e-9
        assert (broken["e_ref"] < symmetric["e_ref"]) == (ratio < 1.0)
        ci = reflected_ci(symmetric)
        assert max(abs(ci[0, 1]), abs(ci[1, 0])) <= 1e-7
        assert ci[0, 0] * ci[1, 1] < 0
    assert abs(ci[0, 0] + ci[1, 1]) <= 1e-7


def singlets(m: int, n: int) -> int:
    """The singlets of 2n electrons in m orbitals (Weyl's formula)."""
    count = cistring.num_strings
    return count(m + 1, n) * count(m + 1, n + 1) // (m + 1)


@pytest.mark.parametrize("name", SPANS)
def test_two_electron_limits(name):
    """The CAS and one and two excitations of the reference out of it span
    every singlet, so the relaxed energy is FCI's: two electrons and no core,
    or two holes and no virtual. The FCI root is the lowest singlet."""
    state, where = load(name), space(name)
    m, n = where.m, where.alpha.strings[0].bit_count()
    assert (n, state["nc"]) == (1, 0) or (m - n, state["nv"]) == (1, 0)
    c0 = where.embed(state["ci"])
    # The generators out of the CAS: core to active, core or active to virtual.
    up = [(p, q) for p in (*where.a, *where.v) for q in (*where.c, *where.a)]
    up = [(p, q) for p, q in up if p in where.v or q in where.c]
    # The active ones too, inside: Sir, Sr and Si carry a pair of them.
    inner = up + [(p, q) for p in where.a for q in where.a]
    vectors = []
    for p, q in up:
        vectors.append(where.apply(p, q, c0))
        vectors += [where.apply(p, q, where.apply(*x, c0)) for x in inner]
    rng = numpy.random.default_rng(5804)
    vectors += [
        where.embed(sp.random_singlet(where.na, where.nelec, rng)) for _ in range(9)
    ]
    rank = numpy.linalg.matrix_rank(numpy.array([v.ravel() for v in vectors]), 1e-8)
    print(f"{name}: rank {rank}, singlets {singlets(m, n)} of {where.size}")
    assert rank == singlets(m, n)
    units = numpy.eye(where.size).reshape(-1, *where.shape)
    dense = numpy.array(
        [where.apply_h(e, state["h"], state["g"]).ravel() for e in units]
    )
    values, roots = numpy.linalg.eigh(dense)
    overlap = abs(roots.T @ state["fci"].ravel())
    assert abs(values[overlap.argmax()] + state["e_const"] - state["e_fci"]) <= 1e-9
    assert overlap.argmax() == 0 and overlap.max() > 1 - 1e-9


@pytest.mark.parametrize("name", states.CASES)
def test_reload_is_bitwise(name):
    """Two loads give equal keys, types and bits."""
    one, two = states.load(name), states.load(name)
    assert one.keys() == two.keys()
    for key, value in one.items():
        assert type(value) is type(two[key]), key
        assert numpy.array_equal(value, two[key]), key


def test_build_and_save_reload_bitwise(tmp_path, monkeypatch):
    """What `build` gives is what `load` then reads, bit for bit."""
    monkeypatch.setattr(states, "CACHE", tmp_path)
    built = states.build("heh2_sto3g_cas22")
    states.save(built)
    read = states.load("heh2_sto3g_cas22")
    assert built.keys() == read.keys()
    for key, value in built.items():
        assert numpy.array_equal(value, read[key]), key
    assert [p.name for p in tmp_path.iterdir()] == ["heh2_sto3g_cas22.npz"]


def test_unknown_case():
    with pytest.raises(KeyError, match="not one of"):
        states.load("h2o")
