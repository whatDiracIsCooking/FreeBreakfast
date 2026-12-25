#!/usr/bin/env python3
"""The RASCI reference: a masked `fci.direct_spin1`, and the fixture
`ci/gpu/tests/data/ras_direct_spin1.json` `fb-ci`'s restricted-space tests
read (docs/rasscf.md, "The space" and "The references").

PySCF has no RAS, so the restriction is a projector. Over
`fci.direct_spin1`'s layout (alpha-major over `cistring`'s unrestricted
strings), P keeps the determinants with at most `max_holes` holes in RAS1
and at most `max_electrons` electrons in RAS3, alpha and beta together, the
active orbitals in the order RAS1, RAS2, RAS3 (`ras = [n1, n2, n3]`).
`RasFCI` builds P H~ P dense, H~ = H + lambda (S^2 - S(S+1)) the tree's
penalty (lambda = 1 hartree, `fb_ci::solver`'s), one column a unit vector
of the space through `direct_spin1.contract_2e` and `spin_op.contract_ss`,
and diagonalizes it by `numpy.linalg.eigh`. Its roots are the lowest of
the sector's spin, S = |N_alpha - N_beta| / 2, each energy <H> (the Ritz
value less its penalty) with E_core. A root whose residual
||(P H~ P - E) c||, recomputed through `contract_2e` and `contract_ss`, is
above 1e-10 (dense `eigh`'s rounding at a few thousand determinants) is
refused. It is a `direct_spin1.FCISolver`, so `make_rdm1`, `make_rdm12`
and `spin_square` are PySCF's over the full layout, and its `contract_2e`
and `make_hdiag` are P's, so `mcscf` can drive it as an `fcisolver`.

**The fixture.** Each case names one of `direct_spin1.json`'s cases, whose
integrals (E_core, h_eff, (tu|vw)) it is over, and carries:

- the spec: `ras`, `max_holes`, `max_electrons`, N_alpha, N_beta and the
  target <S^2>;
- each spin's string set as `fb_ci::strings::StringSet::restricted` builds
  it for this space and its extended one, at the limits
  min(max_holes + 1, n1) and min(max_electrons + 1, n3): `strings`, the
  bit patterns (bit k for active orbital k) by class, the classes
  ascending in (holes, electrons) with holes major and lexical (ascending
  integer) order within one, and `classes`, `[holes, electrons, first,
  count]` each;
- `blocks` and `extended_blocks`, `[first, alpha class, beta class]`
  each, the allowed class pairs at the limits and at one more of each,
  alpha class major, as `fb_ci::strings::Space::new` lays them out;
- `determinants`, `[I_alpha, I_beta, element]` in block order, the two
  addresses into the sets above and `element` the determinant's index in
  `direct_spin1`'s full layout;
- every vector in the full layout, alpha-major, zero outside the space:
  `hdiag`, diag(H) (`make_hdiag`, no E_core); three seeded vectors of the
  space, normalized, `vectors`, and their `sigmas`, P H c with no E_core
  and no penalty; and the `roots`, each its `energy` (E_core included),
  `s2`, `vector`, `sigma` (P H c as above, so energy = E_core + <c|sigma>)
  and `degenerate` (within 1e-6 hartree of a neighbour);
- `state_average`: `roots` and `weights`, and the weighted
  `make_rdm12`'s spin-summed `rdm1` and `rdm2`, dm2[p, q, r, s] =
  <p+ r+ s q>, n^4 row-major, never over part of a degenerate level.

`lower_limit` is the same spaces with at least `min_holes` = 1 hole in
RAS1, alpha and beta together, over every case with a RAS1 (a core-hole
space, docs/rasscf.md "The space"): `case`, the case whose integrals, spec
and electrons it takes, `min_holes`, `dimension` and `energies`, as many
roots as the case stores, E_core included. They are `dense`'s, a second
route: H over the whole sector element by element (`direct_spin1.pspace`),
the rows and columns of the determinants the definition keeps, counted one
by one, diagonalized with no penalty between S^2's eigenvectors of the
sector's spin.

Arrays are `{"shape", "values"}`, row-major.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/rasci_reference.py

from the repo root writes ci/gpu/tests/data/ras_direct_spin1.json. Re-run
it to regenerate; the file is never hand-edited. A rerun agrees to
threaded rounding, not byte for byte.
"""

from __future__ import annotations

import json
import pathlib

import numpy
import pyscf
from pyscf.fci import cistring, direct_spin1, spin_op

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "ci" / "gpu" / "tests" / "data"
SOURCE = DATA / "direct_spin1.json"
OUT = DATA / "ras_direct_spin1.json"
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/rasci_reference.py"
)

# lambda, fb_ci::solver's PENALTY, in hartree.
PENALTY = 1.0
# The residual bar: dense eigh's rounding at a few thousand determinants.
RESIDUAL = 1e-10
# A root whose <S^2> is the sector's spin; the penalty splits the others by
# at least 2 lambda in S(S+1), so this only separates exact eigenvectors.
SPIN = 1e-6
# Two roots this close are one level, and a state average does not split it.
DEGENERATE = 1e-6

# (name, direct_spin1.json case, (N_alpha, N_beta), ras, max_holes,
# max_electrons, nroots, state-average weights over the lowest roots).
CASES = [
    # A singlet with all three spaces.
    ("h2o_631g_ras222_h2e2", "h2o_631g_cas66", (3, 3), [2, 2, 2], 2, 2, 3,
     [0.5, 0.3, 0.2]),
    # N_alpha != N_beta: a doublet.
    ("n2_ccpvdz_ras222_doublet", "n2_ccpvdz_cas66", (3, 2), [2, 2, 2], 2, 1, 3,
     [0.6, 0.4]),
    # A triplet in M_s = 1.
    ("h2o_631g_ras132_triplet", "h2o_631g_cas66", (4, 2), [1, 3, 2], 1, 1, 3,
     [0.5, 0.5]),
    # An empty RAS1.
    ("n2_ccpvdz_ras033", "n2_ccpvdz_cas66", (3, 3), [0, 3, 3], 0, 2, 3,
     [0.5, 0.5]),
    # An empty RAS3.
    ("ch2o_sto3g_ras220", "ch2o_sto3g_cas44", (2, 2), [2, 2, 0], 1, 0, 3,
     [0.7, 0.3]),
]  # fmt: skip


def string_class(s: int, ras: list[int]) -> tuple[int, int]:
    """(holes in RAS1, electrons in RAS3) of the bit pattern `s`."""
    n1, n2, n3 = ras
    holes = n1 - bin(s & ((1 << n1) - 1)).count("1")
    electrons = bin(s >> (n1 + n2) & ((1 << n3) - 1)).count("1")
    return holes, electrons


class StringSet:
    """One spin's strings at one string's limits, `StringSet::restricted`'s
    order: by class, (holes, electrons) ascending with holes major, and
    ascending integer (lexical) order within a class."""

    def __init__(self, norb: int, nelec: int, ras: list[int], holes: int, elec: int):
        everything = [int(s) for s in cistring.make_strings(range(norb), nelec)]
        keyed = sorted(
            (string_class(s, ras), s)
            for s in everything
            if string_class(s, ras)[0] <= holes and string_class(s, ras)[1] <= elec
        )
        self.strings = [s for _, s in keyed]
        self.classes: list[list[int]] = []
        for i, (key, _) in enumerate(keyed):
            if not self.classes or tuple(self.classes[-1][:2]) != key:
                self.classes.append([key[0], key[1], i, 0])
            self.classes[-1][3] += 1
        # Each string's address in cistring's unrestricted order.
        self.cas_address = [
            int(cistring.str2addr(norb, nelec, s)) for s in self.strings
        ]


def blocks(alpha: StringSet, beta: StringSet, holes: int, elec: int) -> list:
    """`Space::new`'s blocks: `[first, alpha class, beta class]`."""
    out, first = [], 0
    for a, (ha, ea, _, na) in enumerate(alpha.classes):
        for b, (hb, eb, _, nb) in enumerate(beta.classes):
            if ha + hb <= holes and ea + eb <= elec:
                out.append([first, a, b])
                first += na * nb
    return out


class RasSpace:
    """The determinant space of `ras` at the two limits, over
    `direct_spin1`'s layout."""

    def __init__(self, norb, nelec, ras, max_holes, max_electrons):
        n1, n2, n3 = ras
        if n1 + n2 + n3 != norb:
            raise ValueError(f"ras {ras} does not split {norb} orbitals")
        na, nb = nelec
        self.ras = list(ras)
        self.max_holes, self.max_electrons = max_holes, max_electrons
        string_holes = min(max_holes + 1, n1)
        string_elec = min(max_electrons + 1, n3)
        self.alpha = StringSet(norb, na, ras, string_holes, string_elec)
        self.beta = StringSet(norb, nb, ras, string_holes, string_elec)
        self.blocks = blocks(self.alpha, self.beta, max_holes, max_electrons)
        self.extended_blocks = blocks(
            self.alpha, self.beta, max_holes + 1, max_electrons + 1
        )
        self.shape = (
            int(cistring.num_strings(norb, na)),
            int(cistring.num_strings(norb, nb)),
        )
        self.determinants = []
        for _, a, b in self.blocks:
            _, _, fa, ca = self.alpha.classes[a]
            _, _, fb, cb = self.beta.classes[b]
            for ia in range(fa, fa + ca):
                for ib in range(fb, fb + cb):
                    element = (
                        self.alpha.cas_address[ia] * self.shape[1]
                        + self.beta.cas_address[ib]
                    )
                    self.determinants.append([ia, ib, element])
        self.elements = numpy.array([d[2] for d in self.determinants], dtype=int)
        self._check(norb, nelec)

    def _check(self, norb, nelec):
        """The block order holds exactly the determinants that meet the
        limits, each once: the layout checked against the definition."""
        sa = cistring.make_strings(range(norb), nelec[0])
        sb = cistring.make_strings(range(norb), nelec[1])
        meets = []
        for ia, a in enumerate(sa):
            ha, ea = string_class(int(a), self.ras)
            for ib, b in enumerate(sb):
                hb, eb = string_class(int(b), self.ras)
                if ha + hb <= self.max_holes and ea + eb <= self.max_electrons:
                    meets.append(ia * len(sb) + ib)
        if sorted(self.elements.tolist()) != meets:
            raise AssertionError("the blocks do not tile the restricted space")

    @property
    def dimension(self) -> int:
        return len(self.determinants)

    def mask(self, c: numpy.ndarray) -> numpy.ndarray:
        """P c in the full layout."""
        out = numpy.zeros(self.shape[0] * self.shape[1])
        out[self.elements] = numpy.asarray(c).reshape(-1)[self.elements]
        return out.reshape(self.shape)

    def full(self, x: numpy.ndarray) -> numpy.ndarray:
        """The space's coefficients `x`, in block order, in the full layout."""
        out = numpy.zeros(self.shape[0] * self.shape[1])
        out[self.elements] = x
        return out.reshape(self.shape)


def target_s2(nelec) -> float:
    s = abs(nelec[0] - nelec[1]) / 2
    return s * (s + 1)


class RasFCI(direct_spin1.FCISolver):
    """`fci.direct_spin1` masked to a restricted active space: the roots of
    P H~ P by dense `eigh`, the lowest `nroots` of the sector's spin."""

    def __init__(self, ras, max_holes, max_electrons, mol=None):
        super().__init__(mol)
        self.ras = list(ras)
        self.max_holes = max_holes
        self.max_electrons = max_electrons
        self.penalty = PENALTY

    def space(self, norb, nelec) -> RasSpace:
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        return RasSpace(norb, nelec, self.ras, self.max_holes, self.max_electrons)

    def penalized(self, h2e, c, norb, nelec):
        """(H + lambda (S^2 - S(S+1))) c over the full layout, `h2e` absorbed."""
        hc = direct_spin1.contract_2e(h2e, c, norb, nelec)
        ss = spin_op.contract_ss(c, norb, nelec)
        return hc + self.penalty * (ss - target_s2(nelec) * c)

    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None, **kwargs):
        """P H P c, `eri` absorbed, over the full layout."""
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        space = self.space(norb, nelec)
        c = space.mask(fcivec)
        return space.mask(direct_spin1.contract_2e(eri, c, norb, nelec)).reshape(
            numpy.shape(fcivec)
        )

    def make_hdiag(self, h1e, eri, norb, nelec, compress=False):
        """diag(H) on the space; outside it, far above every root, so a
        preconditioned update never enters it."""
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        space = self.space(norb, nelec)
        hdiag = direct_spin1.make_hdiag(h1e, eri, norb, nelec).reshape(-1)
        out = numpy.full_like(hdiag, 1e8)
        out[space.elements] = hdiag[space.elements]
        return out

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, nroots=None, **kwargs):
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        nroots = self.nroots if nroots is None else nroots
        space = self.space(norb, nelec)
        h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
        dim = space.dimension
        h = numpy.empty((dim, dim))
        s2 = numpy.empty((dim, dim))
        for j in range(dim):
            unit = numpy.zeros(dim)
            unit[j] = 1.0
            c = space.full(unit)
            h[:, j] = direct_spin1.contract_2e(h2e, c, norb, nelec).reshape(-1)[
                space.elements
            ]
            s2[:, j] = spin_op.contract_ss(c, norb, nelec).reshape(-1)[space.elements]
        target = target_s2(nelec)
        h = 0.5 * (h + h.T)
        s2 = 0.5 * (s2 + s2.T)
        theta, v = numpy.linalg.eigh(h + self.penalty * (s2 - target * numpy.eye(dim)))
        spins = numpy.einsum("ik,ij,jk->k", v, s2, v)
        keep = numpy.flatnonzero(numpy.abs(spins - target) < SPIN)[:nroots]
        if len(keep) < nroots:
            raise ValueError(
                f"the space holds {len(keep)} roots of <S^2> = {target}, not {nroots}"
            )
        energies, vectors = [], []
        for k in keep:
            c = space.full(v[:, k])
            r = space.mask(self.penalized(h2e, c, norb, nelec)) - theta[k] * c
            residual = numpy.linalg.norm(r)
            if residual > RESIDUAL:
                raise AssertionError(
                    f"root {k}: residual {residual:.3e} above {RESIDUAL:.0e}"
                )
            energies.append(theta[k] - self.penalty * (spins[k] - target) + ecore)
            vectors.append(c)
        self.converged = [True] * nroots if nroots > 1 else True
        if nroots == 1:
            self.eci, self.ci = energies[0], vectors[0]
        else:
            self.eci, self.ci = energies, vectors
        return self.eci, self.ci


def dense(h1, eri, norb, nelec, ras, holes: tuple[int, int], elec: int):
    """Every root of P H P at the sector's spin, ascending, with no E_core,
    and the dimension of P, the determinants of `holes[0]` to `holes[1]`
    holes in RAS1 and at most `elec` electrons in RAS3."""
    strings = [cistring.make_strings(range(norb), n) for n in nelec]
    shape = tuple(len(s) for s in strings)
    classes = [[string_class(int(s), ras) for s in spin] for spin in strings]
    keep = [
        ia * shape[1] + ib
        for ia, (ha, ea) in enumerate(classes[0])
        for ib, (hb, eb) in enumerate(classes[1])
        if holes[0] <= ha + hb <= holes[1] and ea + eb <= elec
    ]
    size = shape[0] * shape[1]
    address, h = direct_spin1.pspace(h1, eri, norb, nelec, np=size)
    order = numpy.argsort(address)
    h = h[numpy.ix_(order, order)][numpy.ix_(keep, keep)]
    unit = numpy.zeros((len(keep), size))
    unit[range(len(keep)), keep] = 1.0
    s2 = numpy.array(
        [
            spin_op.contract_ss(c.reshape(shape), norb, nelec).reshape(-1)[keep]
            for c in unit
        ]
    )
    # S^2 keeps every occupation, so it commutes with P. Its eigenvectors of
    # the sector's spin first, then H between them: a root degenerate with
    # one of another spin, which N2 has, is not lost to a mixture.
    spins, v = numpy.linalg.eigh(0.5 * (s2 + s2.T))
    v = v[:, numpy.abs(spins - target_s2(nelec)) < SPIN]
    return numpy.linalg.eigvalsh(v.T @ h @ v), len(keep)


def lower_limit_case(spec, sources: dict) -> dict:
    """The lowest roots of `spec`'s space with one hole at least in RAS1."""
    name, source, nelec, ras, holes, elec, nroots, _ = spec
    src = sources[source]
    h1 = numpy.array(src["h1"]["values"]).reshape(src["h1"]["shape"])
    eri = numpy.array(src["eri"]["values"]).reshape(src["eri"]["shape"])
    n = src["n_orbitals"]
    energies, dimension = dense(h1, eri, n, nelec, ras, (1, holes), elec)
    if len(energies) < nroots:
        raise ValueError(f"{name}: {len(energies)} roots with a hole, not {nroots}")
    return {
        "case": name,
        "min_holes": 1,
        "dimension": dimension,
        "energies": [float(e + src["e_core"]) for e in energies[:nroots]],
    }


def array(a) -> dict:
    a = numpy.asarray(a)
    return {"shape": list(a.shape), "values": [float(x) for x in a.reshape(-1)]}


def sigma(space, h2e, c, norb, nelec) -> numpy.ndarray:
    """P H c, no E_core and no penalty, in the full layout."""
    return space.mask(direct_spin1.contract_2e(h2e, c, norb, nelec))


def ras_case(spec, sources: dict, seed: int) -> dict:
    name, source, nelec, ras, holes, elec, nroots, weights = spec
    src = sources[source]
    n = src["n_orbitals"]
    h1 = numpy.array(src["h1"]["values"]).reshape(src["h1"]["shape"])
    eri = numpy.array(src["eri"]["values"]).reshape(src["eri"]["shape"])
    e_core = src["e_core"]
    solver = RasFCI(ras, holes, elec)
    solver.nroots = nroots
    energies, roots = solver.kernel(h1, eri, n, nelec, ecore=e_core)
    space = solver.space(n, nelec)
    h2e = direct_spin1.absorb_h1e(h1, eri, n, nelec, 0.5)
    hdiag = space.mask(direct_spin1.make_hdiag(h1, eri, n, nelec))

    rng = numpy.random.default_rng(seed)
    vectors, sigmas = [], []
    for _ in range(3):
        x = rng.standard_normal(space.dimension)
        c = space.full(x / numpy.linalg.norm(x))
        vectors.append(c)
        sigmas.append(sigma(space, h2e, c, n, nelec))

    stored = []
    for k, (e, c) in enumerate(zip(energies, roots, strict=True)):
        s = sigma(space, h2e, c, n, nelec)
        if abs(e_core + float(numpy.vdot(c, s)) - e) > 1e-12:
            raise AssertionError(f"{name} root {k}: E is not <c|sigma>")
        near = [abs(e - f) < DEGENERATE for j, f in enumerate(energies) if j != k]
        stored.append(
            {
                "energy": float(e),
                "s2": float(solver.spin_square(c, n, nelec)[0]),
                "degenerate": any(near),
                "vector": array(c),
                "sigma": array(s),
            }
        )
    averaged = list(range(len(weights)))
    last = len(weights) - 1
    if last + 1 < nroots and energies[last + 1] - energies[last] < DEGENERATE:
        raise AssertionError(f"{name}: the state average splits a degenerate level")
    rdm1 = numpy.zeros((n, n))
    rdm2 = numpy.zeros((n, n, n, n))
    for w, k in zip(weights, averaged, strict=True):
        d1, d2 = solver.make_rdm12(roots[k], n, nelec)
        rdm1 += w * d1
        rdm2 += w * d2

    return {
        "name": name,
        "integrals": source,
        "n_orbitals": n,
        "n_alpha": nelec[0],
        "n_beta": nelec[1],
        "ras": list(ras),
        "max_holes": holes,
        "max_electrons": elec,
        "target_s2": target_s2(nelec),
        "penalty": PENALTY,
        "dimension": space.dimension,
        "alpha": {"strings": space.alpha.strings, "classes": space.alpha.classes},
        "beta": {"strings": space.beta.strings, "classes": space.beta.classes},
        "blocks": space.blocks,
        "extended_blocks": space.extended_blocks,
        "determinants": space.determinants,
        "hdiag": array(hdiag),
        "vectors": [array(c) for c in vectors],
        "sigmas": [array(s) for s in sigmas],
        "roots": stored,
        "state_average": {
            "roots": averaged,
            "weights": list(weights),
            "rdm1": array(rdm1),
            "rdm2": array(rdm2),
        },
    }


def main() -> None:
    sources = {c["name"]: c for c in json.loads(SOURCE.read_text())["cases"]}
    document = {
        "description": (
            "fci.direct_spin1 masked to a restricted active space, over the "
            "integrals of direct_spin1.json's named cases; the layout and "
            "arrays as tools/emit/rasci_reference.py's docstring describes"
        ),
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "residual_bar": RESIDUAL,
        "cases": [ras_case(spec, sources, seed) for seed, spec in enumerate(CASES)],
        "lower_limit": [lower_limit_case(s, sources) for s in CASES if s[3][0] > 0],
    }
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    for case in document["cases"]:
        print(
            f"{case['name']}: {case['dimension']} determinants, "
            f"{len(case['blocks'])} blocks, roots "
            + ", ".join(f"{r['energy']:.10f}" for r in case["roots"])
        )
    for case in document["lower_limit"]:
        print(
            f"{case['case']}, one hole at least: {case['dimension']} determinants, "
            "roots " + ", ".join(f"{e:.10f}" for e in case["energies"])
        )
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
