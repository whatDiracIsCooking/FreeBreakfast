#!/usr/bin/env python3
"""The RDMs RASPT2 and the dipoles read over a space with a lower limit on
RAS1's holes, and how far the extended space must reach (#5777).

`raspt2.rdm` evaluates each product with every intermediate projected onto
the space at the upper limits + `reach`. Under `min_holes` an intermediate
also leaves downward: a generator that refills RAS1 takes a determinant at
`min_holes` to `min_holes - 1`. `Space` here takes a reach (up, down), and
P is the projector onto

    min_holes - down <= h <= max_holes + up,   e <= max_electrons + up

(the lower limit stops at 0). The products and their layouts are
`raspt2.rdm._products`', `docs/caspt2.md`'s:

    <b| E_pq E_rs E_tu F |c> = (P E_qp b) . P E_rs P E_tu P F c

Only the intermediates are projected, never b or c. For a transition
density b may lie in another space than c: `trans_rdms`' `bra` is b's
`Space`, and the reach is counted from c's limits. A product of k
generators has k - 1 intermediates, and the m-th from the ket holds the
determinants within m replacements of c's space and k - m of b's:

- b and c in one space: each is within min(m, k - m), so both reaches are
  floor(k / 2): 0 for dm1, 1 for dm2 and dm3, 2 for a product of four;
- b in the ground space (`min_holes` = 0): b bounds nothing from below, so
  the downward reach is k - 1, the upward one floor(k / 2) as before.

The whole f counts as one generator, so dm2f, dm3f and dm4f have k = 2, 3
and 4. The block-diagonal f' (`raspt2.rdm._block_diagonal`) moves nothing
between the subspaces and does not count. A reach also stops where the
determinants do: down at `min_holes`, up at the most holes and electrons
the orbitals take. `least` is this rule and `reach.json` the measurement.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.rdm

from the repository root writes `results/rdm/reach.json` (every density's
least reach and its miss at every reach) and `results/rdm/dimensions.json`
(the ladder).
"""

from __future__ import annotations

import itertools
import json
import pathlib
import time

import numpy
from pyscf.fci import cistring
from raspt2 import rdm as ras_rdm
from scipy import sparse

from hexs import space as hexs_space

rasci = ras_rdm.rasci
RESULTS = pathlib.Path(__file__).resolve().parent / "results" / "rdm"
SEED = 5777
NAMES = ras_rdm.NAMES
# The acceptance's bars, on the largest element's absolute miss between
# normalised vectors.
EXACT = 1e-12
PLANTED = 1e-6
# Generators in each product, and whether f is one more.
GENERATORS = {
    "dm1": (1, False),
    "dm2": (2, False),
    "dm3": (3, False),
    "dm2f": (1, True),
    "dm3f": (2, True),
    "dm4f": (3, True),
}
NELEC = (3, 3)
# (ras, max_holes, max_electrons, min_holes) at NELEC: the issue's three,
# and one whose lower limit is deep enough that no downward reach stops
# at zero holes.
SPECS = {
    "hexs_140": ([1, 4, 0], 1, 0, 1),
    "dexs_140": ([1, 4, 0], 2, 0, 2),
    "hexs_231": ([2, 3, 1], 2, 1, 1),
    "three_231": ([2, 3, 1], 3, 1, 3),
}


class Space(ras_rdm.Space):
    """`raspt2.rdm.Space` with a lower limit: E_pq on the space and on its
    extended spaces at a reach (up, down)."""

    def __init__(self, norb, nelec, ras, max_holes, max_electrons, min_holes=0):
        super().__init__(norb, nelec, ras, max_holes, max_electrons)
        self.min_holes = min_holes
        self.base = hexs_space.HexsSpace(
            norb, self.nelec, ras, max_holes, max_electrons, min_holes
        )

    @classmethod
    def of(cls, state: dict) -> Space:
        """A state's space; `min_holes` is 0 where the state has none."""
        return cls(
            state["nact"],
            state["nelecas"],
            state["ras"],
            state["max_holes"],
            state["max_electrons"],
            state.get("min_holes", 0),
        )

    def reached(self, reach: tuple[int, int]) -> tuple:
        """The extended space at `reach` = (up, down), its E_pq in its own
        block order, and the space's determinants' positions in it."""
        up, down = reach
        low = max(self.min_holes - down, 0)
        if (up, low) not in self._reached:
            h, e = self.limits
            ras = hexs_space.HexsSpace(
                self.norb, self.nelec, self.ras, h + up, e + up, low
            )
            elements = ras.elements
            position = {int(k): i for i, k in enumerate(elements)}
            base = numpy.array([position[int(k)] for k in self.base.elements])
            gens = [g[elements][:, elements].tocsr() for g in self.full]
            self._reached[up, low] = ras, gens, base
        return self._reached[up, low]

    def trans_rdms(self, b, c, reach, f=None, bra: Space | None = None) -> dict:
        """<b| E_pq ... |c>, c a vector of this space and b one of `bra`'s
        (this space where it is not given), in block order, every
        intermediate projected onto this space at `reach` = (up, down)."""
        if bra is None:
            return super().trans_rdms(b, c, reach, f)
        ras, gens, base = self.reached(reach)
        # b need not lie in the extended space. It sits in rows of its own
        # below it, which a generator writes and none reads, so its
        # determinants are never an intermediate.
        rows, n = bra.base.elements, ras.dimension
        empty = sparse.csr_matrix((n + len(rows), len(rows)))
        gens = [
            sparse.hstack(
                [sparse.vstack([g, whole[rows][:, ras.elements]]), empty]
            ).tocsr()
            for g, whole in zip(gens, self.full, strict=True)
        ]
        left, ket = numpy.zeros((2, n + len(rows)))
        left[n:], ket[base] = b, c
        return ras_rdm._products(gens, left, ket, f)

    def rdms(self, c, f, reach) -> dict:
        """dm1, dm2, dm3, dm2f, dm3f and dm4f of one vector of the space,
        every intermediate at `reach` = (up, down)."""
        return self.trans_rdms(c, c, reach, f)

    def reference(self, b, c, f=None, bra: Space | None = None) -> dict:
        """The same products over the whole CAS sector, no projector."""
        left = (bra or self).base.full(b).ravel()
        return ras_rdm._products(self.full, left, self.base.full(c).ravel(), f)

    def room(self) -> tuple[int, int]:
        """How far up and down a determinant can lie from the limits."""
        n1, _, n3 = self.ras
        h, e = self.limits
        holes = hexs_space.most_holes(self.norb, self.nelec, n1)
        electrons = sum(min(n3, n) for n in self.nelec)
        return max(holes - h, electrons - e, 0), self.min_holes


def least(name: str, space: Space, ground_bra=False, block=False) -> tuple[int, int]:
    """The rule: the least (up, down) at which `name` is exact for a ket of
    `space` and a bra of the same space or, with `ground_bra`, of the space
    at the same upper limits and no lower one; `block` for f'."""
    k, focked = GENERATORS[name]
    k += focked and not block
    up, down = space.room()
    return min(k // 2, up), min(k - 1 if ground_bra else k // 2, down)


# The measurement.


def spaces(name: str) -> tuple[Space, Space]:
    """A spec's space, and the ground space: the same upper limits and no
    lower one."""
    ras, holes, electrons, low = SPECS[name]
    norb = sum(ras)
    return (
        Space(norb, NELEC, ras, holes, electrons, low),
        Space(norb, NELEC, ras, holes, electrons),
    )


def random_vector(space: Space, seed: int = SEED) -> numpy.ndarray:
    """A seeded normalised vector of the space, in block order."""
    x = numpy.random.default_rng(seed).standard_normal(space.base.dimension)
    return x / numpy.linalg.norm(x)


def miss(x: dict, y: dict) -> dict:
    """Each density's largest absolute miss."""
    return {k: float(numpy.abs(x[k] - y[k]).max()) for k in x}


def grid(space: Space) -> list[tuple[int, int]]:
    """Every reach whose extended space differs: up and down to the room."""
    up, down = space.room()
    return list(itertools.product(range(up + 1), range(down + 1)))


def least_measured(misses: dict) -> tuple[int, int] | None:
    """The one reach the exact ones are all at or above, from {(up, down):
    miss}; None where there is no such reach."""
    exact = {r for r, m in misses.items() if m < EXACT}
    low = min(u for u, _ in exact), min(d for _, d in exact)
    above = {r for r in misses if r[0] >= low[0] and r[1] >= low[1]}
    return low if exact == above else None


def evaluate(name: str) -> dict:
    """One spec: per bra (the space's own vector or the ground space's) and
    f, each density's miss at every reach and its least reach."""
    space, ground = spaces(name)
    c, b = random_vector(space), random_vector(ground, SEED + 1)
    whole = ras_rdm.random_fock(space.norb, SEED)
    focks = {"f": whole, "f_block": ras_rdm._block_diagonal(whole, space.ras)}
    out = {}
    for kind, left, bra in (("same", c, None), ("ground_bra", b, ground)):
        for fname, f in focks.items():
            want = space.reference(left, c, f, bra)
            misses = {
                r: miss(space.trans_rdms(left, c, r, f, bra), want) for r in grid(space)
            }
            entry = {}
            for k in NAMES:
                if fname == "f_block" and not GENERATORS[k][1]:
                    continue  # no f in it
                per = {r: m[k] for r, m in misses.items()}
                entry[k] = {
                    "least": least_measured(per),
                    "largest_element": float(numpy.abs(want[k]).max()),
                    "miss": {f"{u},{d}": m for (u, d), m in per.items()},
                }
            out[f"{kind}/{fname}"] = entry
    return out


# The counts.


def _count(norb, nelec, ras, holes, electrons, low) -> dict:
    """`raspt2.rdm._count` with the lower limit `low`."""
    ca, cb = (ras_rdm._class_counts(norb, n, ras, holes, electrons) for n in nelec)
    pairs = [
        (a, b)
        for a in ca
        for b in cb
        if low <= a[0] + b[0] <= holes and a[1] + b[1] <= electrons
    ]
    return {
        "dimension": sum(ca[a] * cb[b] for a, b in pairs),
        "alpha_strings": sum(ca[a] for a in {a for a, _ in pairs}),
        "beta_strings": sum(cb[b] for b in {b for _, b in pairs}),
    }


def _limits(spec) -> dict:
    """The name and the limits (holes, electrons, low) of every space
    `dimensions` counts: the unprojected RAS space's at +0, +1 and +2, and
    the projected one's at every reach up to (2, min_holes). The projected
    one at down = `min_holes` is the unprojected one at the same up."""
    _, holes, electrons, low = spec
    out = {f"ras+{u}": (holes + u, electrons + u, 0) for u in range(3)}
    for u, d in itertools.product(range(3), range(low + 1)):
        out[f"{u},{d}"] = (holes + u, electrons + u, low - d)
    return out


def dimensions(spec, nelec) -> dict:
    """The space of `spec` = (ras, max_holes, max_electrons, min_holes) and
    its extended spaces at each reach, beside the unprojected RAS space and
    its own, counted with no vector built."""
    ras, holes, electrons, low = spec
    out = {"ras": list(ras), "max_holes": holes, "max_electrons": electrons}
    out |= {"min_holes": low, "nelec": list(nelec)}
    for name, limits in _limits(spec).items():
        out[name] = _count(sum(ras), nelec, ras, *limits)
    return out


def brute_force(spec, nelec) -> dict:
    """`dimensions`' counts by filtering every determinant of the CAS."""
    ras = spec[0]
    norb = sum(ras)
    (ha, ea), (hb, eb) = (
        numpy.array(
            [
                rasci.string_class(int(s), ras)
                for s in cistring.make_strings(range(norb), n)
            ]
        ).T
        for n in nelec
    )
    h, e = numpy.add.outer(ha, hb), numpy.add.outer(ea, eb)
    out = {}
    for name, (holes, electrons, low) in _limits(spec).items():
        keep = (low <= h) & (h <= holes) & (e <= electrons)
        out[name] = {
            "dimension": int(keep.sum()),
            "alpha_strings": int(keep.any(axis=1).sum()),
            "beta_strings": int(keep.any(axis=0).sum()),
        }
    return out


def ladder(rungs=None) -> list:
    """Every (spec, nelec) counted: `raspt2.rdm.LADDER`'s RAS2 and RAS3
    with one and two orbitals in RAS1, each of its limits (max_holes no
    more than the 2 n1 there are), min_holes 1 and 2. Each spin fills RAS1
    and half of RAS2, which is `LADDER`'s half filling where n1 = n3."""
    out = []
    for (_, n2, n3), n1, k in itertools.product(
        rungs or ras_rdm.LADDER, (1, 2), ras_rdm.LIMITS
    ):
        ras, holes = [n1, n2, n3], min(k, 2 * n1)
        filled = n1 + n2 // 2
        for low in range(1, min(holes, 2) + 1):
            out.append(((ras, holes, k, low), (filled, filled)))
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    reach = {}
    for name, (ras, holes, electrons, low) in SPECS.items():
        reach[name] = {
            "ras": ras,
            "max_holes": holes,
            "max_electrons": electrons,
            "min_holes": low,
            "nelec": NELEC,
        } | evaluate(name)
        for label in ("same/f", "same/f_block", "ground_bra/f", "ground_bra/f_block"):
            row = ", ".join(f"{k} {v['least']}" for k, v in reach[name][label].items())
            print(f"{name} {label}: {row}", flush=True)
    (RESULTS / "reach.json").write_text(json.dumps(reach, indent=1) + "\n")
    counted = [dimensions(spec, nelec) for spec, nelec in ladder()]
    (RESULTS / "dimensions.json").write_text(json.dumps(counted, indent=1) + "\n")
    for d in counted:
        sizes = ", ".join(
            f"({k}) {v['dimension']}" for k, v in d.items() if isinstance(v, dict)
        )
        print(
            f"{d['ras']} {d['min_holes']}..{d['max_holes']}/{d['max_electrons']}: "
            f"{sizes}",
            flush=True,
        )
    print(f"total {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
