"""The HEXS space: a RAS space with a lower limit on RAS1's holes (#5775).

A spec here is `docs/rasscf.md`'s (`ras`, `max_holes`, `max_electrons`)
plus `min_holes`, a lower limit on RAS1's holes, alpha and beta together,
0 when it is not given: a determinant is in the space when

    min_holes <= h_alpha + h_beta <= max_holes
    e_alpha + e_beta <= max_electrons

HEXS is `min_holes = 1`, DEXS `min_holes = 2`.

- `HexsSpace` is `rasci_reference.RasSpace` with the blocks under the
  lower limit taken out: the same string sets, the same block order, the
  same `mask`, `full` and `dimension`. At `min_holes = 0` it is `RasSpace`
  exactly.
- `HexsFCI` is `rasci_reference.RasFCI` over that space: the roots of
  P H~ P at the sector's spin, the sigma masked to the space.
- `dense(h1, eri, norb, nelec, spec)` is the oracle: H over the whole CAS
  sector element by element (`direct_spin1.pspace`), the rows and columns
  of the determinants the definition keeps, diagonalized.

A lower limit takes blocks away and changes no string set. A string of
fewer holes than `min_holes` still pairs with one of more, and the
extended space (`rdm.py`, #5777) reads the strings of the blocks left out.
`extended_blocks` stays `RasSpace`'s, every block at the upper limits plus
one with no lower limit, which holds the space's own one-replacement
neighbours in both directions.
"""

from __future__ import annotations

import numpy
from pyscf.fci import cistring, direct_spin1, spin_op
from raspt2 import states as _raspt2_states

rasci = _raspt2_states.rasci  # tools/emit, on the path raspt2.states sets
KEYS = ("ras", "max_holes", "max_electrons")


def most_holes(norb: int, nelec: tuple[int, int], n1: int) -> int:
    """The most holes RAS1 can hold, alpha and beta together
    (`docs/rasscf.md`, "The spec refuses")."""
    return sum(min(n1, norb - n) for n in nelec)


def check_min_holes(norb, nelec, ras, max_holes: int, min_holes: int) -> None:
    """The refusals a lower limit adds, each a `ValueError` naming the
    key."""
    n1 = ras[0]
    if min_holes < 0:
        raise ValueError(f"min_holes = {min_holes} is negative")
    if min_holes > 0 and n1 == 0:
        raise ValueError(f"min_holes = {min_holes} is given with n1 = 0")
    if min_holes > max_holes:
        raise ValueError(f"min_holes = {min_holes} is above max_holes = {max_holes}")
    most = most_holes(norb, nelec, n1)
    if min_holes > most:
        raise ValueError(
            f"min_holes = {min_holes} is above the {most} holes RAS1 can hold"
        )


class HexsSpace(rasci.RasSpace):
    """The determinant space of `ras` at the upper limits and the lower
    limit `min_holes`, over `direct_spin1`'s layout."""

    def __init__(self, norb, nelec, ras, max_holes, max_electrons, min_holes=0):
        check_min_holes(norb, nelec, ras, max_holes, min_holes)
        super().__init__(norb, nelec, ras, max_holes, max_electrons)
        self.min_holes = min_holes
        kept, determinants, first = [], [], 0
        for start, a, b in self.blocks:
            ha, _, _, ca = self.alpha.classes[a]
            hb, _, _, cb = self.beta.classes[b]
            if ha + hb >= min_holes:
                kept.append([first, a, b])
                determinants += self.determinants[start : start + ca * cb]
                first += ca * cb
        self.blocks, self.determinants = kept, determinants
        self.elements = numpy.array([d[2] for d in determinants], dtype=int)


class HexsFCI(rasci.RasFCI):
    """`rasci_reference.RasFCI` over a `HexsSpace`."""

    def __init__(self, ras, max_holes, max_electrons, min_holes=0, mol=None):
        super().__init__(ras, max_holes, max_electrons, mol)
        self.min_holes = min_holes

    def space(self, norb, nelec) -> HexsSpace:
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        return HexsSpace(
            norb, nelec, self.ras, self.max_holes, self.max_electrons, self.min_holes
        )


def members(norb: int, nelec: tuple[int, int], spec: dict) -> numpy.ndarray:
    """The flattened `direct_spin1` elements the definition keeps, ascending,
    counted determinant by determinant with no string class."""
    n1, n2, _ = spec["ras"]
    low, high = (1 << n1) - 1, ~((1 << (n1 + n2)) - 1)
    sa, sb = ([int(s) for s in cistring.make_strings(range(norb), n)] for n in nelec)
    out = []
    for ia, a in enumerate(sa):
        for ib, b in enumerate(sb):
            holes = 2 * n1 - (a & low).bit_count() - (b & low).bit_count()
            electrons = (a & high).bit_count() + (b & high).bit_count()
            if (
                spec.get("min_holes", 0) <= holes <= spec["max_holes"]
                and electrons <= spec["max_electrons"]
            ):
                out.append(ia * len(sb) + ib)
    return numpy.array(out, dtype=int)


def dense(h1, eri, norb, nelec, spec) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Every root of P H P at the sector's spin, ascending, and their
    vectors in the full layout (one a row)."""
    shape = tuple(int(cistring.num_strings(norb, n)) for n in nelec)
    size = shape[0] * shape[1]
    address, h = direct_spin1.pspace(h1, eri, norb, nelec, np=size)
    order = numpy.argsort(address)
    keep = members(norb, nelec, spec)
    h = h[numpy.ix_(order, order)][numpy.ix_(keep, keep)]
    e, v = numpy.linalg.eigh(h)
    full = numpy.zeros((len(e), size))
    full[:, keep] = v.T
    target = rasci.target_s2(nelec)
    spins = [
        float(numpy.vdot(c, spin_op.contract_ss(c.reshape(shape), norb, nelec)))
        for c in full
    ]
    same = numpy.abs(numpy.array(spins) - target) < rasci.SPIN
    return e[same], full[same].reshape(-1, *shape)
