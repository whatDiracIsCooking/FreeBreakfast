"""`cost.py`: its contraction orders' values against `wick.evaluate`'s, its
committed results, and the count's growth with the virtual space."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import contracted  # noqa: E402
import cost  # noqa: E402
import operators as op  # noqa: E402
import wick  # noqa: E402
from terms import lists, residual  # noqa: E402


def committed(name: str) -> dict:
    return json.loads((cost.RESULTS / name).read_text())


@pytest.mark.parametrize("order", [1, 2])
def test_every_term(order):
    """Each term by its best order, g as two B, is `wick.evaluate`'s of that
    term alone, 1e-10 of its norm; the shared partial products counted on the
    way are the committed ones."""
    arrays = cost.Arrays()
    seen = dict(terms=0, worst=0.0)

    def check(term, free, value):
        exact = wick.evaluate([term], arrays.tensors, arrays.rdms, cost.SMALL, free)
        norm = numpy.linalg.norm(exact)
        assert norm > 0, term
        miss = numpy.linalg.norm(value - exact) / norm
        assert miss <= 1e-10, term
        seen["terms"] += 1
        seen["worst"] = max(seen["worst"], miss)

    made = cost.intermediates(order, arrays, check)
    print(f"order {order}: {seen['terms']} terms, worst {seen['worst']:.1e}")
    assert seen["terms"] == sum(map(len, residual.load(order).values()))
    assert made == committed("model.json")[str(order)]["intermediates"]


@pytest.mark.parametrize("order", [1, 2])
def test_committed(order):
    """The committed powers and RDM tables are the lists'."""
    data = committed("model.json")[str(order)]
    made = cost.powers(order)
    assert data["powers"] == made
    assert data["degrees"] == cost.degrees(made["all"])
    assert data["ranks"] == cost.ranks(order)
    for rank, table in data["contracted"].items():
        assert table == cost.contracted_rdms(order, int(rank))
    print(f"order {order}: leading", {c: next(iter(p)) for c, p in made.items()})
    print(f"  terms by growth {data['degrees']}, by rank {data['ranks']['all']}")


def test_known_orders():
    """The particle ladder forms (ra|sb) first and is c2 v4; a ring of two B
    with a double goes through the auxiliary label."""
    free = wick.labels("Sijrs")
    ladder = wick.Term.parse("1 g[r,A1,s,A2] t_Sijrs[i,j,A1,A2]")
    steps, powers = cost.best_order(*cost.shape(cost.split(ladder), free))
    assert steps[0] == (0, 1) and powers == ("v4 x1", "c2 v4")
    ring = wick.Term.parse("1 g[r,A1,s,I1] t_ia[i,A1] t_ia[j,I1]")
    # t_ia[j,I1] is only a shape here.
    _, powers = cost.best_order(*cost.shape(cost.split(ring), free))
    assert max(map(cost.growth, powers)) == (5, 0)


def test_no_full_high_rank():
    """No term of the residual needs an RDM over rank 5. At order 1, h and g
    alone leave of the rank-4 one at most six active labels; at order 2 no
    fixed tensor does that to the rank-5 one, and a product of the term's
    tensors always does, itself of at most six."""
    data = committed("model.json")
    actives = {}
    for order in ("1", "2"):
        assert max(map(int, data[order]["ranks"]["all"])) == 3 + int(order)
        for rank, table in data[order]["contracted"].items():
            fixed = [cost.growth(k.split("-> ")[1])[1] for k in table["fixed"]]
            dressed = [
                int(x[1:]) for k in table["dressed"] for x in k.split() if x != "by"
            ]
            actives[order, rank] = min(fixed), max(fixed), max(dressed)
    print(actives)
    assert actives["1", "4"][1] <= 6
    assert actives["2", "5"][0] == 7
    assert max(x[2] for x in actives.values()) <= 6


@pytest.mark.parametrize("nv", [200, 1000, 5000])
def test_count_slope(nv):
    """The count of `contracted.py`'s multiplications at order 1 tends to the
    model's leading virtual power: with r the next-lower power's share over
    the leading one's, its local exponent is r under it, to r^2."""
    model = max(cost.virtuals(p) for p in committed("model.json")["1"]["powers"]["all"])
    counts = cost.by_virtuals(lists.Sizes(3, 2, nv, (1, 1)), 1)
    assert max(counts) == model == 4
    r = counts[model - 1] / counts[model]
    found = cost.exponent(counts)
    print(f"nv {nv}: exponent {found:.4f}, r {r:.4f}")
    assert abs(model - found - r) <= r * r


def test_time_table():
    """The committed times are whole, their multiplications are the plans',
    and the slopes and the acceptance line are those of the raw times. The
    times themselves are held to nothing: the acceptance is not met."""
    data = committed("time.json")
    assert [r["basis"] for r in data["water"]] == list(cost.WATER)
    assert [r["nv"] for r in data["random"]] == list(cost.VIRTUALS)
    assert [r["nv"] for r in data["leading_alone"]] == list(cost.FAR)
    for row in data["water"] + data["random"]:
        counts = cost.by_virtuals(lists.Sizes(3, 2, row["nv"], (1, 1)), 1)
        parts = row["by_virtual_power"]
        assert {int(k): p["multiplications"] for k, p in parts.items()} == counts
        assert 0 < sum(p["seconds"] for p in parts.values()) < row["seconds"]
    made = cost.summary(data)
    assert {k: data[k] for k in made} == made
    print(json.dumps(made, indent=1))


def test_counted_products():
    """`regrouped`'s products are those `contracted.py` makes."""
    state = cost.random_state(4)
    ours = contracted.Contracted(state, 1)
    rng = numpy.random.default_rng(cost.SEED)
    amps = op.symmetrize(
        {c: rng.normal(size=op.shape(ours.space, c)) for c in op.CLASSES}
    )
    counted = cost.regrouped(lists.Sizes(3, 2, 4, (1, 1)), 1)
    row = cost.timed(state, amps, repeats=1)["by_virtual_power"]
    assert sum(r["products"] for r in row.values()) == sum(counted["every"].values())
    calls = []
    plain = wick._contract
    ours.residual(amps, state["ci"])
    try:
        wick._contract = lambda *a: calls.append(1) or plain(*a)
        ours.residual(amps, state["ci"])
    finally:
        wick._contract = plain
    assert len(calls) == sum(counted["every"].values())
