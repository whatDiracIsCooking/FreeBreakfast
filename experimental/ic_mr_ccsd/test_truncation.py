"""`truncation.py`: the committed tables of every case at every pair of
orders, and a part of them made again."""

from __future__ import annotations

import functools
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import truncation  # noqa: E402
from truncation import NAMES, PAIRS, TERMINATING  # noqa: E402

read = functools.cache(truncation.read)
EVERY = pytest.mark.parametrize("name", NAMES)


@EVERY
def test_complete(name):
    """A row for every pair, each converged or marked with its residual."""
    table = read(name)
    assert [tuple(entry["order"]) for entry in table["pairs"]] == PAIRS
    assert table["exact"]["converged"]
    for entry in table["pairs"]:
        if entry["converged"]:
            # `converged` is |R~| < 1e-10; the table rounds it to two digits.
            assert entry["residual"] <= 1e-10 and not entry["complex"]
            miss = entry["energy"] - table["exact"]["energy"]
            assert abs(miss - entry["exact"]) < 1e-11
        else:
            print(f"{name} {entry['order']}: |R| {entry['residual']}")
            assert "residual" in entry


@EVERY
def test_terminating(name):
    """At (8, 4) the energy is the exact one, 1e-9, and at that solution the
    series, nothing left out of it, has ended by then."""
    table = read(name)
    last = table["pairs"][-1]
    print(f"{name}: E - E_exact {last['exact']:.1e}, ends {table['ends']}")
    assert tuple(last["order"]) == TERMINATING and last["converged"]
    assert abs(last["exact"]) <= 1e-9
    assert table["ends"]["residual"] <= TERMINATING[0]
    assert table["ends"]["energy"] <= TERMINATING[1]


def test_verdict():
    """The least pairs under 1e-4 and under 1e-5 hartree on every case, as
    the README states them."""
    tables = [read(name) for name in NAMES]
    truncation.show(tables)
    found = truncation.verdict(tables)
    assert [found[bar][0] for bar in (1e-4, 1e-5)] == [(2, 2), (3, 2)]
    # No lower order of either kind will do, whatever the other's.
    largest = {pair: miss for pair, (miss, _) in truncation.worst(tables).items()}
    assert all(largest[r, e] >= 1e-4 for r, e in PAIRS if r < 2 or e < 2)
    assert all(largest[r, e] >= 1e-5 for r, e in PAIRS if r < 3 or e < 2)


@pytest.mark.parametrize(
    "name, pairs",
    [
        ("lih_str_631g_cas22", PAIRS),
        ("h2o_631g_cas22", [(1, 1), (2, 2), (2, 4), TERMINATING]),
    ],
)
def test_again(name, pairs):
    """Made anew the energies are the committed ones, 1e-9."""
    new, old = truncation.table(name, pairs), read(name)
    rows = {tuple(entry["order"]): entry for entry in old["pairs"]}
    assert abs(new["exact"]["energy"] - old["exact"]["energy"]) <= 1e-9
    for entry in new["pairs"]:
        other = rows[tuple(entry["order"])]
        assert entry["converged"] == other["converged"]
        assert entry["kept"] == other["kept"]
        assert abs(entry["energy"] - other["energy"]) <= 1e-9
