"""`contracted.py` against the determinant oracle: its four equations at
random vectors, and the relaxed solve, end to end."""

from __future__ import annotations

import functools
import pathlib
import sys
import time

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import contracted
import metric
import operators as op
import solve
import space as sp
import states
from terms import residual

SEED = 5821
CASES = ["h2o_631g_cas22", "lih_str_631g_cas22", "h2o_631g_cas00", "h2o_631g_cas44"]
load = functools.cache(states.load)


@pytest.fixture
def active_only(monkeypatch):
    """No string with a core or a virtual orbital, so no determinant outside
    the CAS, can be made."""
    init = sp.Strings.__init__

    def guarded(self, nc, na, nv, *args, **kwargs):
        if nc or nv:
            raise AssertionError(f"strings over ({nc}, {na}, {nv})")
        init(self, nc, na, nv, *args, **kwargs)

    # What an earlier test made is not to be had from a cache.
    metric._small_space.cache_clear()
    monkeypatch.setattr(sp.Strings, "__init__", guarded)


def test_guard(active_only):
    """The guard stops the oracle, at its first determinant."""
    state = load("lih_str_631g_cas22")
    with pytest.raises(AssertionError, match="strings over"):
        solve.Determinants(state, 1)
    with pytest.raises(AssertionError, match="strings over"):
        metric._small_space((1, 2, 2), (1, 1))


def random_state(dims: tuple, nelec: tuple, rng) -> dict:
    nc, na, nv = dims
    h, g = sp.random_integrals(sum(dims), rng)
    ci = sp.random_singlet(na, nelec, rng) if na else numpy.ones((1, 1))
    return {
        "nc": nc,
        "na": na,
        "nv": nv,
        "nelec": nelec,
        "h": h,
        "g": g,
        "ci": ci,
        "e_const": 0.0,
    }


def close(made, exact) -> float:
    """The miss over the norm, at most 1e-10; two zeros agree."""
    miss, norm = numpy.linalg.norm(made - exact), numpy.linalg.norm(exact)
    assert miss <= 1e-10 * norm
    return miss / norm if norm else 0.0


@pytest.mark.parametrize(
    ("dims", "nelec"),
    [((2, 4, 3), (3, 3)), ((3, 2, 4), (1, 1)), ((2, 0, 3), (0, 0))],
    ids=["cas64", "cas22", "cas00"],
)
@pytest.mark.parametrize("order", [1, 2])
def test_equations(dims, nelec, order):
    """The metric, the residual, the energy and H_eff are the oracle's, 1e-10
    of the norm, at two vectors and two sets of amplitudes of one object (it
    keeps what the first of each made). Six electrons in four orbitals have
    the rank-5 terms."""
    rng = numpy.random.default_rng(SEED)
    state = random_state(dims, nelec, rng)
    ours, oracle = contracted.Contracted(state, order), solve.Determinants(state, order)
    space, worst = (
        oracle.space,
        {"metric": 0.0, "residual": 0.0, "energy": 0.0, "heff": 0.0},
    )

    def check(what: str, made, exact) -> None:
        worst[what] = max(worst[what], close(made, exact))

    for _ in range(2):
        ci = random_state(dims, nelec, rng)["ci"]
        exact = metric.raw_metric(space, space.embed(ci))
        for pair, made in contracted.raw_metric(ours.space, ci).items():
            check("metric", made.ravel(), exact[pair].ravel())
        for _ in range(2):
            amps = op.symmetrize(
                {c: rng.uniform(-0.1, 0.1, op.shape(space, c)) for c in op.CLASSES}
            )
            made, exact = ours.residual(amps, ci), oracle.residual(amps, ci)
            assert list(made) == list(op.CLASSES)
            for cls in op.CLASSES:
                check("residual", made[cls], exact[cls])
            check("energy", ours.energy(amps, ci), oracle.energy(amps, ci))
            check("heff", ours.heff(amps), oracle.heff(amps))
    print(f"order {order}:", *(f"{k} {x:.1e}" for k, x in worst.items()))


def test_order_is_checked():
    """The lists end at order 2, and one order is every equation's."""
    for order in (3, None, (2, 1)):
        with pytest.raises(ValueError, match="the lists have"):
            contracted.Contracted(load("lih_str_631g_cas22"), order)


@functools.cache
def oracle_solve(name: str, order: int) -> dict:
    return timed(solve.icmrccsd, name, order)


def timed(run, name: str, order: int) -> dict:
    start = time.perf_counter()
    out = run(load(name), order)
    print(
        f"{run.__module__} {name} order {order}: E {out['energy']:.10f}, "
        f"{len(out['macro'])} macro-iterations, {out['iterations']} updates, "
        f"|R| {out['history'][-1]:.1e}, {time.perf_counter() - start:.1f} s"
    )
    assert out["converged"]
    return out


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name", CASES)
def test_relaxed(name, order, request):
    """The relaxed energy is `solve.icmrccsd`'s at the same order and eta:
    1e-8, by the same kept counts and as many macro-iterations, with no
    determinant outside the CAS."""
    exact = oracle_solve(name, order)
    request.getfixturevalue("active_only")
    out = timed(contracted.icmrccsd, name, order)
    print(f"miss {out['energy'] - exact['energy']:.2e}, kept {out['kept']}")
    assert abs(out["energy"] - exact["energy"]) <= 1e-8
    assert out["kept"] == exact["kept"]
    assert len(out["macro"]) == len(exact["macro"])


def main() -> None:
    """The seconds of one residual evaluation at each case's own vector: in
    determinants, factored (at a new vector, then with that kept) and term by
    term, each after a first one."""
    print(f"{'':20} order  determinants  factored new  again  by terms")
    for name in CASES:
        state = load(name)
        rng = numpy.random.default_rng(SEED)
        for order in (1, 2):
            ours = contracted.Contracted(state, order)
            exact = solve.Determinants(state, order)
            space = exact.space
            amps = op.symmetrize(
                {c: rng.uniform(-0.01, 0.01, op.shape(space, c)) for c in op.CLASSES}
            )

            def by_terms(amps, ci, at=ours):
                residual.raw_residual(at.space, ci, at.h, at.g, amps, at.order)

            seconds = []
            for call, vectors in (
                (exact.residual, (1, 1)),
                (ours.residual, (1, -1, -1)),
                (by_terms, (1, 1)),
            ):
                for sign in vectors:
                    start = time.perf_counter()
                    call(amps, sign * state["ci"])
                    seconds.append(time.perf_counter() - start)
            row = (seconds[1], seconds[3], seconds[4], seconds[6])
            print(f"{name:20} {order:5}  " + "  ".join(f"{s:.4f}" for s in row))


if __name__ == "__main__":
    main()
