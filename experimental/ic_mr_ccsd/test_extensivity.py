"""`metric.py`'s `gno` and `extensivity.py`: the shifted doubles' defining
properties in determinants, that they change no operator where the cut keeps
the same functions, and where they do."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest
from scipy import sparse

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extensivity as ex  # noqa: E402
import metric  # noqa: E402
import operators as op  # noqa: E402
import rdm  # noqa: E402
import space as sp  # noqa: E402
import states  # noqa: E402

SEED = 5819
SMALL = ((2, 3, 3), (2, 2))
WIDE = ((2, 4, 2), (3, 3))
BOTH = pytest.mark.parametrize("dims", [SMALL, WIDE], ids=["233", "cas64"])
PARTNER = {"Sir": "ia", "Si": "it", "Sr": "at"}


def case(dims, seed: int = 0) -> tuple:
    """The space, a random singlet ci, its state, and the active gamma."""
    space = sp.Space(*dims[0], dims[1])
    ci = sp.random_singlet(space.na, space.nelec, numpy.random.default_rng(SEED + seed))
    return space, ci, space.embed(ci), rdm.rdm(ci, space.nelec, 1, ordered=False)


def cumulant(ci, nelec) -> numpy.ndarray:
    """lambda2[p,q,r,s] = Gamma2 - gamma_pq gamma_rs + gamma_ps gamma_rq / 2."""
    one = rdm.rdm(ci, nelec, 1, ordered=True)
    two = rdm.rdm(ci, nelec, 2, ordered=True)
    exchange = numpy.einsum("ps,rq->pqrs", one, one)
    return two - numpy.einsum("pq,rs->pqrs", one, one) + 0.5 * exchange


def shifted(space, cls: str, c, gamma):
    """The class's shifted functions, (determinants, labels), from the plain
    ones and its partner's: `gno_shift` at every external label."""
    double = op.functions(space, cls, c)
    single = op.functions(space, PARTNER[cls], c)
    g = metric.gno_shift(cls, gamma)
    external = op.shape(space, cls)[:2] if cls == "Sir" else op.shape(space, cls)[:1]
    return double + single @ sparse.kron(sparse.identity(numpy.prod(external)), g)


@BOTH
def test_defining_properties(dims):
    """<0|e~|0> = 0 and <0|E_xy e~|0> has no one-body contraction left, for
    every x and y of all m orbitals: 1e-12. What is left is zero for `Sir`
    and the two-body cumulant for `Sr` and `Si`; a plain double has more."""
    space, ci, c, gamma = case(dims)
    cum = cumulant(ci, space.nelec)
    assert abs(cum).max() > 0.01
    # <0|E_wr e~|0> of the partner's own externals, over (w, the double's).
    left = {
        "Sir": numpy.zeros((1, 2, space.na, space.na)),
        "Sr": cum,
        "Si": -cum.transpose(1, 0, 2, 3),
    }
    # Si's hole: E_iw e~^{tu}_{iv} is less lambda2[t, w, u, v].
    for cls, want in left.items():
        plain, ours = op.functions(space, cls, c), shifted(space, cls, c, gamma)
        assert abs(c.ravel() @ ours).max() <= 1e-12
        shape = op.shape(space, cls)
        size = dict.fromkeys(("left", "plain", "other"), 0.0)
        for x in range(space.m):
            for y in range(space.m):
                bra = space.apply(y, x, c).ravel()
                got = (bra @ ours).reshape(shape)
                rest = numpy.zeros(shape)
                # The bra that takes the partner single's externals back.
                if cls == "Sir" and x in space.c and y in space.v:
                    rest[x, y - space.v[0]] = want[0]
                elif cls == "Sr" and x in space.a and y in space.v:
                    rest[y - space.v[0]] = want[x - space.nc]
                elif cls == "Si" and x in space.c and y in space.a:
                    rest[x] = want[y - space.nc]
                assert abs(got - rest).max() <= 1e-12, (cls, x, y)
                size["left"] = max(size["left"], abs(got).max())
                size["plain"] = max(size["plain"], abs(bra @ plain).max())
        print(f"{cls}: left {size['left']:.2f}, plain {size['plain']:.2f}")
        assert size["plain"] > 0.1
        assert (size["left"] > 0.01) == (cls != "Sir")


@pytest.mark.parametrize("nelec", [(0, 0), (1, 1)], ids=str)
def test_one_determinant(nelec):
    """The whole formula, over every orbital: on one closed determinant
    <0|e~|0> and <0|E_xy e~|0> are zero for every e^{pr}_{qs}, and at a
    random singlet <0|e~|0> is, and `gno_shift` is its three rows: 1e-12."""
    space = sp.Space(1, 1 if nelec[0] else 2, 1, nelec)
    c = space.embed(numpy.ones((1, 1)))
    check_formula(space, c, zero=True)
    space, _, c, _ = case(((1, 3, 1), (1, 1)), 1)
    check_formula(space, c, zero=False)


def check_formula(space, c, zero: bool) -> None:
    every = range(space.m)
    e = space.expand(c, every, every)
    gamma = numpy.einsum("ab,pqab->pq", c, e)
    tilde = e - gamma[..., None, None] * c
    one = numpy.eye(space.m)
    singles = {}
    for p, q, r, s in numpy.ndindex((space.m,) * 4):
        tau = space.apply(p, q, e[r, s]) - one[q, r] * e[p, s]
        taken = -gamma[p, q] * tilde[r, s] - gamma[r, s] * tilde[p, q]
        taken += 0.5 * (gamma[p, s] * tilde[r, q] + gamma[r, q] * tilde[p, s])
        out = tau + taken - numpy.vdot(c, tau) * c
        assert abs(numpy.vdot(c, out)) <= 1e-12
        if zero:
            assert abs(numpy.einsum("xyab,ab->xy", e, out)).max() <= 1e-12
        singles[p, q, r, s] = taken, float(numpy.vdot(c, tau))
    # The classes' (upper, lower) labels of the note's table.
    table = {
        "Sijrs": ["rs,ij"],
        "Sijr": ["tr,ij"],
        "Srsi": ["rs,it"],
        "Srs": ["rs,tu"],
        "Sij": ["tu,ij"],
        "Sir": ["rt,iu", "tr,iu"],
        "Sr": ["ru,tv"],
        "Si": ["tu,iv"],
    }
    start = dict.fromkeys("ij", 0) | dict.fromkeys("rs", space.nc + space.na)
    start |= dict.fromkeys("tuv", space.nc)
    active = gamma[space.nc : space.nc + space.na, space.nc : space.nc + space.na]
    for cls, forms in table.items():
        partner = functions = None
        if cls in PARTNER:
            partner = metric.gno_shift(cls, active)
            functions = op.functions(space, PARTNER[cls], c).toarray()
            size = 1 if cls == "Sir" else space.na
        for x, label in enumerate(numpy.ndindex(op.shape(space, cls))):
            named = dict(zip(op.LABELS[cls], label, strict=True))
            upper, lower = forms[named.pop("k", 0)].split(",")
            (p, r), (q, s) = ([start[z] + named[z] for z in w] for w in (upper, lower))
            taken, constant = singles[p, q, r, s]
            want = numpy.zeros(space.size)
            if cls in PARTNER:
                outer, inner = divmod(x, partner.shape[1])
                rows = slice(outer * size, (outer + 1) * size)
                want = functions[:, rows] @ partner[:, inner]
            assert abs(constant) <= 1e-13
            assert abs(taken.ravel() - want).max() <= 1e-12, (cls, label)


@BOTH
def test_same_operators(dims):
    """Where both cuts keep the same functions the kept operators are the
    same, off the reference too: X X^T, the raw amplitudes of a residual's
    step, to 1e-11 of itself; and X is orthonormal in the plain metric."""
    space, _, c, _ = case(dims, 2)
    plain, gno = metric.basis(space, c), metric.basis(space, c, gno=True)
    assert plain.kept == gno.kept
    a, b = plain.matrix(), gno.matrix()
    for cls in op.CLASSES:
        x, y = a[:, plain.slices[cls]], b[:, gno.slices[cls]]
        if x.shape[1]:
            whole = x @ x.T
            assert abs(whole - y @ y.T).max() <= 1e-11 * abs(whole).max()
        assert abs(plain.spectra[cls] - gno.spectra[cls]).max(initial=0.0) <= 1e-12
    for block in gno.blocks:
        k = block.x.shape[1]
        assert abs(block.x.T @ block.s @ block.x - numpy.eye(k)).max(initial=0) <= 1e-10
    # The scales the cut is relative to are not.
    print({k: (round(plain.largest[k], 2), round(gno.largest[k], 2)) for k in PARTNER})
    assert gno.largest["Sir"] < plain.largest["Sir"] - 1.0
    amps = gno.to_raw(numpy.random.default_rng(SEED).standard_normal(gno.size))
    assert abs(gno.to_raw(gno.project(amps))["Sr"] - amps["Sr"]).max() <= 1e-9


def pieces(count: int) -> dict:
    """`count` copies far apart of one core, two active orbitals with two
    electrons in them, and one virtual."""
    rng = numpy.random.default_rng(SEED + 3)
    h, g = sp.random_integrals(4, rng)
    ci = sp.random_singlet(2, (1, 1), rng)
    one = {"name": "x", "nc": 1, "na": 2, "nv": 1, "nelec": (1, 1)}
    one |= {"h": h, "g": g, "ci": ci, "e_const": 0.5, "e_fci": 0.0}
    space = sp.Space(1, 2, 1, (1, 1))
    c = space.embed(ci)
    one["e_ref"] = 0.5 + float(numpy.vdot(c, space.apply_h(c, h, g)))
    out = one
    for _ in range(count - 1):
        out = ex.noninteracting(out, one)
    return out


def test_noninteracting():
    """The product's <0|H|0> is the sum, and its gamma block diagonal."""
    state = pieces(2)
    space = sp.Space(state["nc"], state["na"], state["nv"], state["nelec"])
    c = space.embed(state["ci"])
    e = numpy.vdot(c, space.apply_h(c, state["h"], state["g"])) + state["e_const"]
    assert abs(e - state["e_ref"]) <= 1e-12
    one = rdm.rdm(state["ci"], state["nelec"], 1, ordered=False)
    assert abs(one[:2, 2:]).max() <= 1e-14
    assert abs(one[:2, :2] - one[2:, 2:]).max() <= 1e-14


def test_scale_of_the_cut():
    """The largest eigenvalue a double's cut is relative to, of one, two and
    three pieces far apart: the plain one grows with each, the shifted one
    not after the second, which adds the pairs across."""
    found = {}
    for n in (1, 2, 3):
        state = pieces(n)
        counts = (min(state["nc"], 2), state["na"], min(state["nv"], 2))
        space = sp.Space(*counts, state["nelec"])
        c = space.embed(state["ci"])
        for gno in (False, True):
            found[n, gno] = metric.basis(space, c, gno=gno).largest
    for cls in PARTNER:
        plain, gno = ([found[n, x][cls] for n in (1, 2, 3)] for x in (False, True))
        print(cls, numpy.round(plain, 3), numpy.round(gno, 3))
        assert plain[2] - plain[1] > 3.0
        assert abs(gno[2] - gno[1]) <= 1e-10


def stretched(small: float, spectators: int) -> tuple:
    """Two electrons in two orbitals, the second's amplitude `small`, and
    `spectators` far pairs of no such orbital, one virtual on each: the
    space and the reference."""
    rng = numpy.random.default_rng(SEED + 4)
    zero = {"h": numpy.zeros((3, 3)), "g": numpy.zeros((3,) * 4), "name": "x"}
    zero |= {"nc": 0, "na": 2, "nv": 1, "nelec": (1, 1)}
    zero |= dict.fromkeys(("e_const", "e_ref", "e_fci"), 0.0)
    state = zero | {"ci": numpy.diag([numpy.sqrt(1.0 - small**2), -small])}
    other = zero | {"ci": sp.random_singlet(2, (1, 1), rng)}
    for _ in range(spectators):
        state = ex.noninteracting(state, other)
    space = sp.Space(0, state["na"], min(state["nv"], 2), state["nelec"])
    return space, space.embed(state["ci"])


def test_the_cut_moves():
    """An active orbital of occupation 2e-5, far over the singles' cut:
    with one far pair both schemes keep the same functions, with two the
    plain one drops some that the shifted one keeps."""
    kept = {}
    for n in (1, 2):
        space, c = stretched(3e-3, n)
        both = [metric.basis(space, c, gno=x) for x in (False, True)]
        assert both[0].kept["at"] == space.na * space.nv
        kept[n] = [b.kept["Sr"] for b in both]
        print(f"{n} far: Sr kept {kept[n]}, scales {[b.largest['Sr'] for b in both]}")
    assert kept[1][0] == kept[1][1]
    assert kept[2][0] < kept[2][1]


def test_dropped_single():
    """An active orbital of occupation 2e-7, its single dropped: the
    operators differ, by little."""
    space, c = stretched(3e-4, 1)
    plain, gno = (metric.basis(space, c, gno=x) for x in (False, True))
    assert plain.kept == gno.kept
    assert plain.kept["at"] == (space.na - 1) * space.nv
    x, y = (b.matrix()[:, b.slices["Sr"]] for b in (plain, gno))
    whole = x @ x.T
    miss = abs(whole - y @ y.T).max() / abs(whole).max()
    print(f"X X^T differs by a relative {miss:.1e}")
    assert 1e-6 < miss < 1e-2


@pytest.mark.parametrize("name", ex.PAIRS)
def test_committed(name):
    """What the committed energies say. At the default cut both forms give
    one energy, additive to 1e-10; and the shifted doubles with an absolute
    cut are additive at every eta. A dropped single makes the plain ones
    fail, and neither relative cut is safe at 0.1."""
    rows = {(r["order"], r["scheme"], r["eta"]): r for r in ex.load(name)}
    assert list(rows) == ex.cases(name)
    assert all(r["converged"] for r in rows.values())
    parts = ex.PAIRS[name]
    for (order, scheme, eta), row in rows.items():
        if eta == ex.ETAS[0]:
            plain = rows[order, "plain", eta]
            assert row["kept"] == plain["kept"]
            for a, b in zip(row["energies"], plain["energies"], strict=True):
                assert abs(a - b) <= 1e-10
            assert abs(row["error"]) <= 1e-10
        if scheme == "gno, absolute":
            assert abs(row["error"]) <= 1e-10
        # Two electrons, or two holes and no virtual: a part's FCI energy.
        if order == "exact" and eta == ex.ETAS[0]:
            for part, e in zip(parts, row["energies"][1:], strict=True):
                if part != "lih_str_631g_cas22":
                    assert abs(e - states.load(part)["e_fci"]) <= 1e-9
    for scheme in ("plain", "gno") if name == "lih_h2_far" else ("plain",):
        assert abs(rows["exact", scheme, 0.1]["error"]) > 5e-10


def test_measured_again():
    """The smallest pair, every row afresh: 1e-9."""
    name = "heh2+heh2"
    for case, row in zip(ex.cases(name), ex.load(name), strict=True):
        new = ex.measure(name, *case)
        assert new["converged"] and new["kept"] == row["kept"]
        for a, b in zip(new["energies"], row["energies"], strict=True):
            assert abs(a - b) <= 1e-9
