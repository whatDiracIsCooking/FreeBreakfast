"""`metric.py` against caspt2_reference's functions and the metric over
every label, at random CAS vectors."""

from __future__ import annotations

import functools
import math
import pathlib
import sys
import time

import numpy
import pytest
from pyscf.fci import addons
from scipy import linalg, sparse

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import metric  # noqa: E402
import operators as op  # noqa: E402
import space as sp  # noqa: E402

SEED = 5808
# (nc, na, nv) and the active electrons; the second is h2o_631g_cas44's.
SMALL = ((2, 3, 3), (2, 2))
WATER = ((2, 4, 6), (2, 2))
BOTH = pytest.mark.parametrize("dims", [SMALL, WATER], ids=["233", "h2o_cas44"])


@functools.lru_cache(maxsize=2)
def case(dims):
    """The space, its reference, the active vector, every function
    (determinants, raw positions), and the metric over every label."""
    space = sp.Space(*dims[0], dims[1])
    rng = numpy.random.default_rng(SEED)
    ci = sp.random_singlet(space.na, space.nelec, rng)
    c = space.embed(ci)
    phi = sparse.hstack([op.functions(space, x, c) for x in op.CLASSES], format="csc")
    return space, c, ci, phi, (phi.T @ phi).tocsr()


def class_slices(space) -> dict:
    out, start = {}, 0
    for cls in op.CLASSES:
        size = math.prod(op.shape(space, cls))
        out[cls] = slice(start, start + size)
        start += size
    return out


def peak(matrix) -> float:
    return float(abs(matrix).max()) if min(matrix.shape) else 0.0


def externals(space) -> list:
    """Each raw position's external labels, as sorted cores and virtuals."""
    out = []
    for cls in op.CLASSES:
        for label in numpy.ndindex(op.shape(space, cls)):
            named = list(zip(op.LABELS[cls], label, strict=True))
            out.append(
                tuple(
                    tuple(sorted(x for letter, x in named if letter in kind))
                    for kind in ("ij", "ars")
                )
            )
    return out


@BOTH
def test_against_caspt2_reference(dims):
    """Each doubles class's raw metric is that of caspt2_reference's
    functions, the delta term taken off `Sr`'s: 1e-12."""
    import caspt2_reference as theirs  # 40 s: it imports block2

    (nc, na, nv), nelec = dims
    space, c, ci, _, _ = case(dims)
    them = theirs.Space(nc, na, nv, nelec)
    c0 = theirs.embed(them, ci, nc, na, nelec)
    ranges = {"c": space.c, "a": space.a, "v": space.v}
    singles = {
        (p, q): them.apply(p, q, c0) for p in range(space.m) for q in range(space.m)
    }
    # Our metric, over every label, from the blocks.
    ours = numpy.zeros((sum(metric.sizes(space).values()),) * 2)
    for b in metric.basis(space, c).blocks:
        for raw in b.raw:
            ours[numpy.ix_(raw, raw)] = b.s
    for cls in op.DOUBLES:
        rows, cols, data = [], [], []
        count = 0
        for label, (outer, inner) in theirs.functions(cls, ranges):
            (p, q), (r, s) = [tuple(label[k] for k in pair) for pair in (outer, inner)]
            tau = them.apply(p, q, singles[(r, s)])
            if cls == "Sr" and q == r:
                tau = tau - singles[(p, s)]
            at, value = theirs.flat(tau, them.n)
            rows.append(at)
            cols.append(numpy.full(at.size, count))
            data.append(value)
            count += 1
        phi = sparse.csc_matrix(
            (
                numpy.concatenate(data),
                (numpy.concatenate(rows), numpy.concatenate(cols)),
            ),
            shape=(them.n**2, count),
        )
        s = (phi.T @ phi).toarray()
        part = class_slices(space)[cls]
        miss = peak(ours[part, part] - s)
        print(f"{cls}: {count} labels, largest {peak(s):.2f}, miss {miss:.2e}")
        assert peak(s) > 0.1
        assert miss <= 1e-12


@BOTH
def test_external_labels(dims):
    """The metric over every label is exactly zero between different sets
    of external labels, and the blocks are all of the rest: 1e-13."""
    space, c, _, _, s = case(dims)
    names = externals(space)
    found = s.tocoo()
    found.eliminate_zeros()
    assert all(names[x] == names[y] for x, y in zip(found.row, found.col, strict=True))
    whole = s.toarray()
    seen = numpy.zeros(len(names), dtype=int)
    for b in metric.basis(space, c).blocks:
        for raw, core, virtual in zip(b.raw, b.core, b.virtual, strict=True):
            assert {names[x] for x in raw} == {
                (tuple(sorted(core)), tuple(sorted(virtual)))
            }
            assert peak(whole[numpy.ix_(raw, raw)] - b.s) <= 1e-13
            whole[numpy.ix_(raw, raw)] = 0.0
            seen[raw] += 1
    assert (seen == 1).all()
    assert not whole.any()


@BOTH
def test_orthonormal(dims):
    """X^T S X = 1, and each kept single is orthogonal to every kept
    double, by the functions themselves: 1e-8."""
    space, c, _, phi, _ = case(dims)
    b = metric.basis(space, c)
    x = b.matrix()
    assert x.shape == (phi.shape[1], b.size)
    q = phi @ x
    overlap = (q.T @ q).toarray()
    singles = slice(0, b.slices["at"].stop)
    doubles = slice(singles.stop, b.size)
    miss = peak(overlap - numpy.eye(b.size))
    mixed = peak(overlap[singles, doubles])
    print(f"kept {b.kept}: miss {miss:.2e}, singles with doubles {mixed:.2e}")
    assert miss <= 1e-8
    assert mixed <= 1e-8
    # The spectra are the class's, every label once, and the cut's.
    for cls in op.CLASSES:
        values = b.spectra[cls]
        assert values.size == math.prod(op.shape(space, cls))
        cut = b.eta * b.largest[cls]
        assert (values > cut).sum() == b.kept[cls]
        kept, dropped = values[values > cut], values[values <= cut]
        print(
            f"{cls}: least kept {kept.min(initial=numpy.inf):.2e}, "
            f"most cut {dropped.max(initial=0):.2e}"
        )


@pytest.mark.parametrize("eta", [1e-6, 0.2])
@BOTH
def test_rotation(dims, eta):
    """Under a rotation of the active orbitals, the vector carried along,
    and of the core and the virtual ones, the kept counts are unchanged
    and the projectors onto the kept span differ by less than 1e-7. At the
    large cut a cut per external tuple would fail."""
    space, c, ci, phi, s = case(dims)
    rng = numpy.random.default_rng(SEED + 1)

    def rotation(n):
        k = rng.uniform(-1.0, 1.0, (n, n))
        return linalg.expm(k - k.T)

    core, active, virtual = (rotation(n) for n in (space.nc, space.na, space.nv))
    turn = dict.fromkeys("ij", core) | dict.fromkeys("tuv", active)
    turn |= dict.fromkeys("ars", virtual) | {"k": numpy.eye(2)}
    # The new labels' functions in the old ones': phi @ r.
    r = sparse.block_diag(
        [
            sparse.csr_matrix(
                functools.reduce(numpy.kron, [turn[x] for x in op.LABELS[cls]])
            )
            for cls in op.CLASSES
        ],
        format="csr",
    )
    turned = addons.transform_ci_for_orbital_rotation(ci, space.na, space.nelec, active)
    new_c = space.embed(turned)
    new_phi = sparse.hstack([op.functions(space, x, new_c) for x in op.CLASSES])
    assert peak((new_phi.T @ new_phi) - r.T @ s @ r) <= 1e-12

    old, new = metric.basis(space, c, eta), metric.basis(space, new_c, eta)
    assert new.kept == old.kept
    q = (phi @ old.matrix()).tocsc()
    turned_q = (phi @ (r @ new.matrix())).tocsc()
    for cls, part in old.slices.items():
        a, b = q[:, part], turned_q[:, part]
        # Equal ranks: the projectors' difference is the larger sine.
        sines = [
            numpy.linalg.norm((x - y @ (y.T @ x)).toarray(), 2) if x.shape[1] else 0.0
            for x, y in ((live(a, b)), (live(b, a)))
        ]
        print(f"{cls}: kept {old.kept[cls]}, projectors differ by {max(sines):.2e}")
        assert max(sines) <= 1e-7


def live(a, b):
    """Two sets of columns over the rows either has."""
    rows = numpy.unique(numpy.concatenate([a.indices, b.indices]))
    return a.tocsr()[rows], b.tocsr()[rows]


@BOTH
def test_maps(dims):
    """`to_raw`, `to_orthogonal` and `project` are X t, X^T R and X^T S t
    by the functions, raw amplitudes swap-symmetric; `project` inverts
    `to_raw`: 1e-8."""
    space, c, _, phi, _ = case(dims)
    b = metric.basis(space, c)
    rng = numpy.random.default_rng(SEED + 2)
    t = rng.standard_normal(b.size)
    amps = b.to_raw(t)
    assert tuple(amps) == op.CLASSES
    even = op.symmetrize(amps)
    assert all(numpy.array_equal(even[cls], amps[cls]) for cls in op.CLASSES)
    q = phi @ b.matrix()
    state = op.apply_t(space, amps, c)
    assert abs(state.ravel() - q @ t).max() <= 1e-10
    assert abs(b.project(amps) - t).max() <= 1e-8
    x = rng.standard_normal(space.shape)
    raw = op.project_t(space, c, x)
    assert abs(b.to_orthogonal(raw) - q.T @ x.ravel()).max() <= 1e-10
    some = {
        cls: rng.standard_normal(op.shape(space, cls)) for cls in ("at", "Sr", "Srs")
    }
    want = q.T @ op.apply_t(space, some, c).ravel()
    assert abs(b.project(some) - want).max() <= 1e-10
    with pytest.raises(ValueError, match="Sr"):
        b.project({"Sr": numpy.zeros((1, 1))})


@pytest.mark.parametrize("dims", [SMALL], ids=["233"])
def test_redundant(dims):
    """The note's identities: the doubles' traces that are a single's
    multiple have nothing left in the kept doubles, 1e-9."""
    space, c, _, _, _ = case(dims)
    b = metric.basis(space, c)
    same = numpy.arange(space.na)
    for double, single in (("Sir", "ia"), ("Si", "it"), ("Sr", "at")):
        t = numpy.zeros(op.shape(space, double))
        if double == "Sir":
            t[:, :, 0, same, same] = 1.0
        else:
            t[:, :, same, same] = 1.0
        out = b.project({double: t})
        assert numpy.linalg.norm(out[b.slices[single]]) > 0.1
        assert numpy.linalg.norm(out[b.slices[double]]) <= 1e-9


def ccsd_count(occupied: int, virtual: int) -> int:
    n = occupied * virtual
    return n + n * (n + 1) // 2


@pytest.mark.parametrize(
    ("dims", "only"),
    [
        (((3, 0, 4), (0, 0)), {"ia", "Sijrs"}),
        (((2, 1, 4), (1, 1)), {"ia", "at", "Sijrs", "Srsi", "Srs"}),
        (((1, 2, 4), (2, 2)), {"ia", "at", "Sijrs", "Srsi", "Srs"}),
        (((3, 2, 2), (0, 0)), {"ia", "it", "Sijrs", "Sijr", "Sij"}),
    ],
    ids=str,
)
def test_one_csf(dims, only):
    """No active orbital, all full, all empty: the note's classes are
    kept and the counts are closed-shell CCSD's."""
    (nc, na, nv), nelec = dims
    space = sp.Space(nc, na, nv, nelec)
    b = metric.basis(space, space.embed(numpy.ones((1, 1))))
    print(b.kept)
    assert {cls for cls, n in b.kept.items() if n} == only
    full = na if nelec[0] else 0
    assert b.size == ccsd_count(nc + full, nv + na - full)


@pytest.mark.parametrize(
    "dims",
    [
        ((0, 3, 2), (1, 1)),
        ((2, 3, 0), (2, 2)),
        ((0, 3, 0), (1, 1)),
        ((1, 3, 1), (1, 1)),
    ],
    ids=str,
)
def test_absent_orbitals(dims):
    """No core, no virtual, neither, and one of each (no i != j): still
    orthonormal, 1e-8; an absent kind's classes keep nothing."""
    space = sp.Space(*dims[0], dims[1])
    rng = numpy.random.default_rng(SEED + 3)
    c = space.embed(sp.random_singlet(space.na, space.nelec, rng))
    b = metric.basis(space, c)
    phi = sparse.hstack([op.functions(space, x, c) for x in op.CLASSES], format="csc")
    q = phi @ b.matrix()
    print(b.kept)
    assert peak((q.T @ q).toarray() - numpy.eye(b.size)) <= 1e-8
    # The kept count is the functions' rank: nothing is near the cut.
    s = (phi.T @ phi).toarray()
    assert b.size == (numpy.linalg.eigvalsh(s) > 1e-8).sum() if s.size else b.size == 0


@pytest.mark.parametrize(
    "dims", [WATER, ((4, 6, 0), (3, 3)), ((2, 6, 2), (3, 3))], ids=str
)
def test_time(dims):
    """Not gated: the basis's time, first and after (the representatives'
    space is kept)."""
    space = sp.Space(*dims[0], dims[1])
    c = space.embed(
        sp.random_singlet(space.na, space.nelec, numpy.random.default_rng(SEED))
    )
    metric._small_space.cache_clear()
    for what in ("first", "again"):
        start = time.perf_counter()
        raw = metric.raw_metric(space, c)
        middle = time.perf_counter()
        b = metric.orthogonalise(space, raw)
        end = time.perf_counter()
        print(f"{what}: metric {middle - start:.3f} s, scheme {end - middle:.3f} s")
    print(b.kept)
    assert b.size
