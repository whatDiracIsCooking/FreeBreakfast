#!/usr/bin/env python3
"""The RDMs CASPT2 reads, in the RAS block layout, with every intermediate
confined to an extended space, and how far that space must reach (#5477).

`docs/rasscf.md`, "The extended space", shows <b|E E|c> is complete over
the space at limits `max_holes + 1`, `max_electrons + 1`. CASPT2 reads
longer products (`docs/caspt2.md`, "Conventions and layouts"): dm3 =
<E E E> and dm4f = <E E E F>, F = sum_wx f_wx E_wx. Each product here is
evaluated as

    <b| E_pq E_rs E_tu F |c> = (P E_qp b) . P E_rs P E_tu P F c

with P the projector onto the space at the limits + `reach` and every
vector held in that space's block order (`rasci_reference.RasSpace`). The
two outer generators each act on a vector of the space, so dm1, dm2, dm3,
dm2f, dm3f and the transition dm1 to dm3 are exact at `reach = 1`. F c is
in the +1 space and E_tu F c leaves it, so dm4f with the whole f needs
`reach = 2`; with the block-diagonal f' (f zeroed between RAS1, RAS2 and
RAS3) F' c stays in the space and `reach = 1` is enough again.

The reference is the same products over the whole CAS sector on the
embedded vector, plain operator products with no projector, and dm1 to
dm3 also by PySCF's `fci.rdm.make_dm123`.

`dimensions(spec, nelec)` counts, with no vector built, the space, the +1
and +2 spaces and the CAS, and each one's strings, from the classes'
binomial counts and `rasci_reference.blocks`' rule; `brute_force` is the
same count over every determinant.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.rdm

from the repository root writes `results/rdm/dimensions.json` (the
prototype's cases and the ladder) and `results/rdm/reach.json` (every
case's largest miss at each reach).
"""

from __future__ import annotations

import itertools
import json
import math
import time

import numpy
from pyscf.fci import cistring, spin_op
from pyscf.fci import rdm as fci_rdm
from scipy import sparse

from raspt2 import states

rasci = states.rasci
RESULTS = states.HERE / "results" / "rdm"
# The seed of the random Focks and of the RASCI's random vector.
SEED = 5477
# The ladder `dimensions.json` counts: ras at half filling, each at 1, 2
# and 3 holes and electrons.
LADDER = [[2, 2, 2], [4, 4, 4], [6, 4, 6], [8, 4, 8], [10, 2, 10]]
LIMITS = [1, 2, 3]
NAMES = ("dm1", "dm2", "dm3", "dm2f", "dm3f", "dm4f")


def _generators(norb: int, nelec) -> list[sparse.csr_matrix]:
    """E_pq = a+_pa a_qa + a+_pb a_qb over `direct_spin1`'s full layout,
    alpha-major, one sparse matrix per pq (index p * norb + q)."""
    na, nb = nelec
    link_a = cistring.gen_linkstr_index(range(norb), na)
    link_b = cistring.gen_linkstr_index(range(norb), nb)
    sa, sb = link_a.shape[0], link_b.shape[0]
    rows = [[] for _ in range(norb * norb)]
    cols = [[] for _ in range(norb * norb)]
    vals = [[] for _ in range(norb * norb)]
    beta = numpy.arange(sb)
    for source, row in enumerate(link_a):
        for p, q, target, sign in row:
            k = p * norb + q
            rows[k].append(target * sb + beta)
            cols[k].append(source * sb + beta)
            vals[k].append(numpy.full(sb, float(sign)))
    alpha = numpy.arange(sa) * sb
    for source, row in enumerate(link_b):
        for p, q, target, sign in row:
            k = p * norb + q
            rows[k].append(alpha + target)
            cols[k].append(alpha + source)
            vals[k].append(numpy.full(sa, float(sign)))
    size = sa * sb
    return [
        sparse.csr_matrix(
            (numpy.concatenate(v), (numpy.concatenate(r), numpy.concatenate(c))),
            shape=(size, size),
        )
        for r, c, v in zip(rows, cols, vals, strict=True)
    ]


def _products(e: list, bra: numpy.ndarray, ket: numpy.ndarray, f) -> dict:
    """The six products between `bra` and `ket` over the basis `e` acts in,
    every intermediate in it: dm1 to dm3, and with `f` dm2f to dm4f."""
    n = math.isqrt(len(e))
    left = numpy.array([g.T @ bra for g in e])  # (E_qp b)[pq], n^2 x dim
    right = numpy.array([g @ ket for g in e]).T  # (E_tu c)[tu], dim x n^2
    out = {"dm1": (left @ ket).reshape(n, n)}
    out["dm2"] = (left @ right).reshape((n,) * 4)
    dm3 = numpy.empty((n * n,) * 3)
    for rs, g in enumerate(e):
        dm3[:, rs, :] = left @ (g @ right)
    out["dm3"] = dm3.reshape((n,) * 6)
    if f is None:
        return out
    fket = sum(f.reshape(-1)[wx] * (g @ ket) for wx, g in enumerate(e))
    out["dm2f"] = (left @ fket).reshape(n, n)
    dm3f = numpy.empty((n * n, n * n))
    dm4f = numpy.empty((n * n,) * 3)
    fright = numpy.array([g @ fket for g in e]).T
    for rs, g in enumerate(e):
        dm3f[:, rs] = left @ (g @ fket)
        dm4f[:, rs, :] = left @ (g @ fright)
    out["dm3f"] = dm3f.reshape((n,) * 4)
    out["dm4f"] = dm4f.reshape((n,) * 6)
    return out


class Space:
    """A RAS space in block order (`rasci_reference.RasSpace`), and E_pq
    on it and on its extended spaces at limits + `reach`."""

    def __init__(self, norb: int, nelec, ras, max_holes: int, max_electrons: int):
        self.norb, self.nelec = norb, tuple(nelec)
        self.ras = list(ras)
        self.limits = (max_holes, max_electrons)
        self.base = rasci.RasSpace(norb, self.nelec, ras, max_holes, max_electrons)
        self.full = _generators(norb, self.nelec)
        self._reached: dict[int, tuple] = {}

    @classmethod
    def of(cls, state: dict) -> Space:
        """A `states.load` state's space."""
        return cls(
            state["nact"],
            state["nelecas"],
            state["ras"],
            state["max_holes"],
            state["max_electrons"],
        )

    def reached(self, reach: int) -> tuple:
        """The space at limits + `reach`, its E_pq in its own block order,
        and each of the space's determinants' position in that order."""
        if reach not in self._reached:
            h, e = self.limits
            ras = rasci.RasSpace(self.norb, self.nelec, self.ras, h + reach, e + reach)
            elements = ras.elements
            position = {int(k): i for i, k in enumerate(elements)}
            base = numpy.array([position[int(k)] for k in self.base.elements])
            gens = [g[elements][:, elements].tocsr() for g in self.full]
            self._reached[reach] = ras, gens, base
        return self._reached[reach]

    def trans_rdms(self, b, c, reach: int, f=None) -> dict:
        """<b| E_pq ... |c> between two vectors of the space in block
        order, every intermediate projected onto the space at limits +
        `reach`: dm1, dm2, dm3, and with `f` (active, n x n) dm2f, dm3f,
        dm4f, `docs/caspt2.md`'s layouts."""
        ras, gens, base = self.reached(reach)
        bra = numpy.zeros(ras.dimension)
        ket = numpy.zeros(ras.dimension)
        bra[base], ket[base] = b, c
        return _products(gens, bra, ket, f)

    def rdms(self, c, f, reach: int) -> dict:
        """dm1, dm2, dm3, dm2f, dm3f and dm4f of one vector of the space in
        block order, every intermediate at limits + `reach`."""
        return self.trans_rdms(c, c, reach, f)

    def reference(self, b, c, f=None) -> dict:
        """The same products over the whole CAS sector on the embedded
        vectors: plain operator products, no projector."""
        return _products(
            self.full, self.base.full(b).ravel(), self.base.full(c).ravel(), f
        )

    def pyscf_dm123(self, b, c) -> dict:
        """dm1 to dm3 by PySCF's `make_dm123` on the embedded vectors, its
        raw generator-product forms. Its dm1 is <b|E_qp|c>, the transpose
        (`direct_spin1.trans_rdm1`'s order), so it is transposed here; its
        dm2 and dm3 are the products as they stand."""
        dm = fci_rdm.make_dm123(
            "FCI3pdm_kern_sf",
            self.base.full(b),
            self.base.full(c),
            self.norb,
            self.nelec,
        )
        return {"dm1": dm[0].T, "dm2": dm[1], "dm3": dm[2]}


def _block_diagonal(f: numpy.ndarray, ras) -> numpy.ndarray:
    """f' = f zeroed between RAS1, RAS2 and RAS3."""
    label = numpy.repeat(numpy.arange(3), ras)
    return numpy.where(label[:, None] == label[None, :], f, 0.0)


def random_fock(n: int, seed: int = SEED) -> numpy.ndarray:
    """A seeded symmetric active f, every element of order 1."""
    x = numpy.random.default_rng(seed).standard_normal((n, n))
    return 0.5 * (x + x.T)


def random_vector(state: dict, seed: int = SEED) -> numpy.ndarray:
    """The state's root plus RANDOM_CI times a seeded random singlet of its
    space, normalised, in block order: `states.random_vector`'s recipe,
    with the singlet the projection of a seeded Gaussian onto S^2's null
    space, so it does not hang on which basis `eigh` returns for it. S^2
    keeps every orbital's occupation, so it commutes with the mask."""
    ras = states.space(state)
    shape, n, nelec = state["shape"], state["nact"], state["nelecas"]
    size = int(numpy.prod(shape))
    s2 = numpy.empty((size, size))
    for k in range(size):
        unit = numpy.zeros(size)
        unit[k] = 1.0
        s2[:, k] = spin_op.contract_ss(unit.reshape(shape), n, nelec).ravel()
    values, v = numpy.linalg.eigh(0.5 * (s2 + s2.T))
    null = v[:, numpy.abs(values) < 1e-10]
    x = numpy.random.default_rng(seed).standard_normal(size)
    noise = ras.mask((null @ (null.T @ x)).reshape(shape))
    c = state["cis"][0] + states.RANDOM_CI * noise / numpy.linalg.norm(noise)
    return states.extract(state, c / numpy.linalg.norm(c))


def miss(x: dict, y: dict) -> dict:
    """Each RDM's largest miss relative to the largest element of `y`."""
    return {
        k: float(numpy.abs(x[k] - y[k]).max() / numpy.abs(y[k]).max())
        for k in x
        if k in y
    }


# The counts.


def _class_counts(norb: int, n: int, ras, holes: int, elec: int) -> dict:
    """The number of strings of `n` electrons in each class (h, e) with h <=
    `holes` and e <= `elec`, from binomials."""
    n1, n2, n3 = ras
    out = {}
    for h in range(min(holes, n1) + 1):
        for e in range(min(elec, n3) + 1):
            middle = n - (n1 - h) - e
            count = math.comb(n1, n1 - h) * math.comb(n3, e)
            count *= math.comb(n2, middle) if 0 <= middle <= n2 else 0
            if count:
                out[(h, e)] = count
    return out


def _count(norb, nelec, ras, holes, elec) -> dict:
    """The space at limits (holes, elec): its dimension over
    `rasci_reference.blocks`' rule, and the strings of each spin its
    blocks use."""
    ca = _class_counts(norb, nelec[0], ras, holes, elec)
    cb = _class_counts(norb, nelec[1], ras, holes, elec)
    dim, used_a, used_b = 0, set(), set()
    for (ha, ea), na in ca.items():
        for (hb, eb), nb in cb.items():
            if ha + hb <= holes and ea + eb <= elec:
                dim += na * nb
                used_a.add((ha, ea))
                used_b.add((hb, eb))
    return {
        "dimension": dim,
        "alpha_strings": sum(ca[k] for k in used_a),
        "beta_strings": sum(cb[k] for k in used_b),
    }


def dimensions(spec, nelec) -> dict:
    """The space of `spec` = (ras, max_holes, max_electrons), its +1 and
    +2 spaces and the CAS: each one's dimension and string counts, counted
    with no vector built."""
    ras, holes, elec = spec
    norb = sum(ras)
    out = {"ras": list(ras), "max_holes": holes, "max_electrons": elec}
    out["nelec"] = list(nelec)
    for name, r in (("space", 0), ("plus1", 1), ("plus2", 2)):
        out[name] = _count(norb, nelec, ras, holes + r, elec + r)
    out["cas"] = _count(norb, nelec, ras, 2 * ras[0], 2 * ras[2])
    out["plus2_over_plus1"] = out["plus2"]["dimension"] / out["plus1"]["dimension"]
    return out


def brute_force(spec, nelec) -> dict:
    """`dimensions` by filtering every determinant of the CAS sector."""
    ras, holes, elec = spec
    norb = sum(ras)
    classes = []
    for n in nelec:
        strings = cistring.make_strings(range(norb), n)
        classes.append(numpy.array([rasci.string_class(int(s), ras) for s in strings]))
    (ha, ea), (hb, eb) = (c.T for c in classes)
    out = {}
    for name, r in (("space", 0), ("plus1", 1), ("plus2", 2), ("cas", None)):
        if r is None:
            h, e = 2 * ras[0], 2 * ras[2]
        else:
            h, e = holes + r, elec + r
        dim, used_a, used_b = 0, numpy.zeros(len(ha), bool), numpy.zeros(len(hb), bool)
        for i in range(len(ha)):
            keep = (ha[i] + hb <= h) & (ea[i] + eb <= e)
            dim += int(keep.sum())
            used_a[i] = keep.any()
            used_b |= keep
        out[name] = {
            "dimension": dim,
            "alpha_strings": int(used_a.sum()),
            "beta_strings": int(used_b.sum()),
        }
    return out


def ladder() -> list:
    """Every spec `dimensions.json` counts: the ladder at half filling."""
    out = []
    for ras, k in itertools.product(LADDER, LIMITS):
        half = sum(ras) // 2
        out.append(((ras, k, k), (half, sum(ras) - half)))
    return out


# The runs.

PAIRS = {
    "nh3_str2_631g_ras121": [(0, 0)],
    "nh3_str2_631g_ras121_sa2": [(0, 0), (1, 1), (0, 1), (1, 0)],
    "nh3_cation_631g_ras112": [(0, 0)],
    "h2o_631g_ras222": [(0, 0)],
    "nh3_str2_631g_ras121_random": [(0, 0)],
}


def vectors(state: dict) -> list:
    """The state's roots in block order, and for the RASCI its random
    vector."""
    out = list(state["cis_ras"])
    if state["kind"] == "rasci":
        out.append(random_vector(state))
    return out


def evaluate(name: str) -> dict:
    """Every miss of one state: per vector pair, each reach's RDMs against
    the full sector, with the state's own f_tu, a random f and the
    block-diagonal f', and f = 1's identity."""
    state = states.load(name)
    space = Space.of(state)
    n, nc = state["nact"], state["ncore"]
    focks = {
        "state": state["fock"][nc : nc + n, nc : nc + n],
        "random": random_fock(n),
    }
    cs = vectors(state)
    pairs = PAIRS.get(name, [(0, 0)])
    if state["kind"] == "rasci":
        pairs = pairs + [(1, 1)]
    out = {}
    for i, j in pairs:
        label = f"{i}{j}"
        b, c = cs[i], cs[j]
        entry = {"pyscf": miss(space.pyscf_dm123(b, c), space.reference(b, c))}
        for fname, f in focks.items():
            fb = _block_diagonal(f, state["ras"])
            whole, block = space.reference(b, c, f), space.reference(b, c, fb)
            for reach in (0, 1, 2):
                entry[f"reach{reach}_{fname}"] = miss(
                    space.trans_rdms(b, c, reach, f), whole
                )
                entry[f"reach{reach}_{fname}_block"] = miss(
                    space.trans_rdms(b, c, reach, fb), block
                )
        one = space.trans_rdms(b, c, 1, numpy.eye(n))
        entry["f_one"] = miss(
            {"dm4f": one["dm4f"]}, {"dm4f": sum(state["nelecas"]) * one["dm3"]}
        )
        out[label] = entry
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cases = []
    for name in PAIRS:
        state = states.load(name)
        spec = (state["ras"], state["max_holes"], state["max_electrons"])
        cases.append({"case": name} | dimensions(spec, state["nelecas"]))
    counted = [dimensions(spec, nelec) for spec, nelec in ladder()]
    document = {"cases": cases, "ladder": counted}
    (RESULTS / "dimensions.json").write_text(json.dumps(document, indent=1) + "\n")
    for d in counted:
        print(
            f"{d['ras']} {d['max_holes']}/{d['max_electrons']}: space "
            f"{d['space']['dimension']}, +1 {d['plus1']['dimension']}, +2 "
            f"{d['plus2']['dimension']}, CAS {d['cas']['dimension']}, +2/+1 "
            f"{d['plus2_over_plus1']:.3f}",
            flush=True,
        )
    reach = {}
    for name in PAIRS:
        t = time.perf_counter()
        reach[name] = evaluate(name)
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
        for label, entry in reach[name].items():
            for key, m in entry.items():
                worst = ", ".join(f"{k} {v:.1e}" for k, v in m.items())
                print(f"  {label} {key}: {worst}", flush=True)
    (RESULTS / "reach.json").write_text(json.dumps(reach, indent=1) + "\n")
    print(f"total {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
