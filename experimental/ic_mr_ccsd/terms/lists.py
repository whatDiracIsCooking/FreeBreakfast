#!/usr/bin/env python3
"""What every module of `terms/` shares: the committed term lists, their
census, and their evaluation from (space, ci, h, g, amps).

A list file holds named blocks of `wick.Term`s of one kind. It is written
as JSON, one term a line, and gzipped where that is over `MAX_BYTES`;
either way the same terms give the same bytes.
"""

from __future__ import annotations

import gzip
import json
import pathlib
from typing import NamedTuple

import numpy
import operators
import rdm
import wick

DATA = pathlib.Path(__file__).resolve().parent / "data"
MAX_BYTES = 500_000

# Every (class, k) an operator is generated for, k None but for Sir.
OPERATORS = tuple(
    (cls, k) for cls in operators.CLASSES for k in ((0, 1) if cls == "Sir" else (None,))
)


def key(cls: str, k: int | None = None) -> str:
    """An operator's name in a block's: `Sir0` and `Sir1` for Sir's two."""
    return cls if k is None else f"{cls}{k}"


def cluster() -> wick.Expression:
    """T, all eleven classes. A commutator with the whole of it merges what
    one class pair at a time leaves in both its orders."""
    out = wick.Expression()
    for cls in operators.CLASSES:
        out += wick.cluster(cls)
    return out


# ---------------------------------------------------------------- the files


def write(name: str, blocks: dict, directory: pathlib.Path = DATA) -> pathlib.Path:
    """`blocks`, name -> list of terms, as <name>.json or <name>.json.gz;
    the other of the two is removed."""
    kinds = {t.kind for terms in blocks.values() for t in terms}
    if len(kinds) > 1:
        raise ValueError("a file is over RDMs or over operators, not both")
    body = ",\n".join(
        f"{json.dumps(block)}:["
        + ",".join("\n" + json.dumps(str(t)) for t in terms)
        + "]"
        for block, terms in blocks.items()
    )
    kind = kinds.pop() if kinds else "gamma"
    data = f'{{"kind":"{kind}","blocks":{{\n{body}\n}}}}\n'.encode()
    plain = directory / f"{name}.json"
    packed = directory / f"{name}.json.gz"
    path, other = (plain, packed) if len(data) <= MAX_BYTES else (packed, plain)
    path.write_bytes(data if path is plain else gzip.compress(data, mtime=0))
    other.unlink(missing_ok=True)
    return path


def read(name: str, directory: pathlib.Path = DATA) -> dict:
    """`write`'s blocks again."""
    plain = directory / f"{name}.json"
    if plain.exists():
        data = plain.read_bytes()
    else:
        data = gzip.decompress((directory / f"{name}.json.gz").read_bytes())
    data = json.loads(data)
    operator = data["kind"] == "e"
    return {
        block: [wick.Term.parse(t, operator) for t in terms]
        for block, terms in data["blocks"].items()
    }


# --------------------------------------------------------------- the census


def census(terms: list) -> dict:
    """`terms` the count, `rank` the highest of an RDM or an operator, and
    `core`, `active`, `virtual` each the most labels of that space in one
    term: its power in the term's naive cost, one loop over every label."""
    out = {"terms": len(terms), "rank": 0, "core": 0, "active": 0, "virtual": 0}
    for t in terms:
        parts = (*t.deltas, *(ls for _, ls in t.tensors), *t.pairs)
        used = {x for ls in parts for x in ls if not x[0].isdigit()}
        # Two labels under a delta are one loop.
        used -= {q for p, q in t.deltas if p != q}
        spaces = [wick.space_of(x) for x in used]
        out["rank"] = max(out["rank"], t.rank)
        for name in ("core", "active", "virtual"):
            out[name] = max(out[name], spaces.count(name[0]))
    return out


def print_census(blocks: dict) -> None:
    """One line a block, and one of the whole."""
    columns = ("terms", "rank", "core", "active", "virtual")
    print(f"{'':16}" + "".join(f"{x:>9}" for x in columns))
    whole = {"all": [t for terms in blocks.values() for t in terms]}
    for name, terms in {**blocks, **whole}.items():
        row = census(terms)
        print(f"{name:16}" + "".join(f"{row[x]:9d}" for x in columns))


# ----------------------------------------------------------- the evaluation


class Sizes(NamedTuple):
    """The counts of a `space.Space` with no determinant made. Everything in
    `terms/` that takes a `space` takes either."""

    nc: int
    na: int
    nv: int
    nelec: tuple[int, int]


class _Ordered:
    """rank -> Gamma_rank of a vector, built when first asked for."""

    def __init__(self, ci: numpy.ndarray, nelec: tuple[int, int]):
        self.ci, self.nelec = ci, nelec

    def __getitem__(self, rank: int) -> numpy.ndarray:
        return rdm.rdm(self.ci, self.nelec, rank, ordered=True)


class Inputs:
    """What a list is evaluated from: the space's counts, the active vector
    `ci`, h, g over the m orbitals and the raw `amps`, the swap-symmetric
    classes symmetrised (`operators.symmetrize`; ValueError if not). A class
    not in `amps` is zero. h, g and amps may be left out where no term has
    them."""

    def __init__(self, space, ci, h=None, g=None, amps: dict | None = None):
        self.space, self.electrons = space, sum(space.nelec)
        self.rdms = _Ordered(ci, space.nelec)
        self.tensors = {} if h is None else {"h": h, "g": g}
        for cls, t in (amps or {}).items():
            if numpy.shape(t) != operators.shape(space, cls):
                raise ValueError(f"{cls}: the shape {numpy.shape(t)}")
            self.tensors[f"t_{cls}"] = t

    def _present(self, terms: list) -> list:
        """The terms not zero for want of an amplitude or of electrons: a
        rank past the count is zero, on RDMs and as an operator."""
        return [
            t
            for t in terms
            if t.rank <= self.electrons
            and all(n in self.tensors or n[:2] != "t_" for n, _ in t.tensors)
        ]

    def evaluate(self, terms: list, free=()) -> numpy.ndarray:
        """A list over RDMs, as an array over the labels `free`."""
        return wick.evaluate(
            self._present(terms), self.tensors, self.rdms, self.space, free
        )

    def operator(self, terms: list, free=()) -> dict:
        """A list over active operators: `wick.evaluate_operator`'s dict,
        without the ranks past the electron count, zero on every state."""
        return wick.evaluate_operator(
            self._present(terms), self.tensors, self.space, free
        )
