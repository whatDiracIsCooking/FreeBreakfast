"""The checks of `metrics.py` (#5479): each class's metric S and
right-hand side b from RDMs at a RAS reference against the oracle's
explicit blocks, the kept counts, and the state average's transition
right-hand sides both orders.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_metrics.py

from the repository root. Each case runs once (`metrics.case`: an oracle
pass a root, 30 to 95 s), and the run writes `results/metrics/<case>.json`:
the committed numbers are this run's.
"""

from __future__ import annotations

import functools

import numpy
import pytest

from raspt2 import metrics

# S from RDMs against the oracle's metric, and b against its V, relative
# to the block's largest element: the same sums in another order
# (docs/caspt2.md's bar for S).
METRIC = 1e-10
RHS = 1e-10
# The transition right-hand sides against the oracle's Phi^T H|J>.
TRANSITION = 1e-10
SINGLE = [n for n in metrics.CASES if not n.endswith("_sa2")]
PAIR = next(n for n in metrics.CASES if n.endswith("_sa2"))


@functools.cache
def result(name: str) -> dict:
    """One case through `metrics.case`, written to results/metrics/."""
    out = metrics.case(name)
    metrics.write(out)
    return out


def classes(name: str):
    """Every (root, class, entry) of a case."""
    for root, entries in enumerate(result(name)["roots"]):
        for cls, entry in entries.items():
            yield root, cls, entry


@pytest.mark.parametrize("name", metrics.CASES)
def test_metric(name):
    """Each class's S from RDMs is the oracle's metric block."""
    worst = {(r, c): e["metric"] for r, c, e in classes(name)}
    print(name, "metric", max(worst.values()))
    bad = {k: v for k, v in worst.items() if not v <= METRIC}
    assert not bad, bad


@pytest.mark.parametrize("name", metrics.CASES)
def test_rhs(name):
    """Each class's b from RDMs is the oracle's V."""
    worst = {(r, c): e["rhs"] for r, c, e in classes(name)}
    print(name, "rhs", max(worst.values()))
    bad = {k: v for k, v in worst.items() if not v <= RHS}
    assert not bad, bad


@pytest.mark.parametrize("name", metrics.CASES)
def test_kept(name):
    """Each class's kept count from S's eigenvalues at the oracle's floor
    is the oracle's."""
    counts = {(r, c): (e["kept"], e["oracle_kept"]) for r, c, e in classes(name)}
    print(name, "kept", {k: v[0] for k, v in counts.items()})
    bad = {k: v for k, v in counts.items() if v[0] != v[1]}
    assert not bad, bad


@pytest.mark.parametrize("order", ["0<-1", "1<-0"])
def test_transition_rhs(order):
    """<Omega_t(I)|H|J> from the transition RDMs is the oracle's
    Phi_I^T H|J> on the SA pair."""
    entries = result(PAIR)["transitions"][order]
    worst = {c: e["rhs"] for c, e in entries.items()}
    print(PAIR, order, "transition rhs", max(worst.values()))
    bad = {k: v for k, v in worst.items() if not v <= TRANSITION}
    assert not bad, bad
    # Not vacuous: an active-labelled class carries a nonzero transition.
    assert max(e["rhs_largest"] for e in entries.values()) > 1e-6


def test_planted_relabel():
    """The planted negative: Sr's metric without the (t, u) relabel misses
    the oracle's, so the relabel the check rests on is seen."""
    entry = result(SINGLE[0])["roots"][0]["Sr"]
    assert entry["metric"] <= METRIC
    unrelabelled = result(SINGLE[0])["planted"]["Sr_unrelabelled"]
    print("planted Sr unrelabelled", unrelabelled)
    assert unrelabelled > 1e-3


def test_sijrs_constant():
    """Sijrs's raw metric is 4 on a function's own label at distinct
    externals, -2 on its exchange, with no RDM in it."""
    dims = {"c": 2, "a": 1, "v": 2}
    s = metrics.raw_metric("Sijrs", None, dims, 1.0).reshape((2, 2, 2, 2) * 2)
    assert s[0, 1, 0, 1, 0, 1, 0, 1] == 4.0
    assert s[0, 1, 0, 1, 0, 1, 1, 0] == -2.0
    assert numpy.array_equal(s, s.reshape(16, 16).T.reshape(s.shape))


@pytest.mark.parametrize("name", metrics.CASES)
def test_planted_reach0(name):
    """The planted negative: S and b from RDMs confined to the space itself
    (reach 0) miss the oracle's in a class whose metric reads dm2 or dm3,
    so the comparison sees the extended space."""
    out = result(name)["planted"]
    worst = max(out["reach0_metric"].values())
    print(
        name, "planted reach 0: metric", worst, "rhs", max(out["reach0_rhs"].values())
    )
    assert worst > 1e-6
