#!/usr/bin/env python3
"""The off-root oracle: every class's blocks between two roots, as plain
inner products in the active space.

For a pair of roots (M, M') and a class with an internal operator, this forms
the vectors mu|M> and nu|M'> explicitly with PySCF's FCI creation and
annihilation operators, spin-summed as `checks/offroot.py` does for Sijr, and
returns, in `pc_metrics`' layout (row-major d x d, row mu, column nu):

- the metric S^(M,M') = <M| mu^+ nu |M'>;
- where the class has one, the one-body metric S1^(M,M') = <M| mu^+ nu1 |M'>;
- the Gram block A^(M,M') = <M| mu^+ H_act nu |M'>;
- the commutator form K^(M,M') = <M| mu^+ [H_act, nu] |M'>, which on an
  eigenvector M' is A^(M,M') - E_M' S^(M,M') (note, eq. (A)).

H_act is the active Hamiltonian the case's blocks hold,
sum h1e_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr E_ps), with
h1e = `blocks["h1e"]` and (pr|qs) = `blocks["h2e"][p, q, r, s]` (PySCF
nevpt2's h2e). Its zero is not the case's: `active_energies` are its own
eigenvalues. Sijrs has no internal operator and is not here.

The operators, decided by matching `pc_metrics` (S, S1) and `pc_dyall` (K)
on a root of both of `test_oracle.py`'s cases (no other choice was needed:
each matched as first derived). A tuple's function is E_t nu |M'>; nu is
the active part of the class's excitation (`pc_operators`), and the spins
of the external indices make the channel, so S = sum_channel <mu M|nu M'>
with mu the same operator at the row's labels. Index order is the
layout's: the row (p, q, r) of a d = n^3 class is mu_pqr, its column
(a, b, c) nu_abc. Products apply right to left, and E_pq is spin-summed,
sum_s a^+_ps a_qs.

| class | d     | index     | nu (channel)            | nu1 (S1, n1)  | dN |
|-------|-------|-----------|-------------------------|---------------|----|
| Sr    | n^3   | (p, q, r) | a_qs E_pr (s)           | a_as (n)      | -1 |
| Si    | n^3   | (p, q, r) | a^+_qs E_pr (s)         | a^+_as (n)    | +1 |
| Sijr  | n     | p         | a^+_ps (s)              | none          | +1 |
| Srsi  | n     | p         | a_ps (s)                | none          | -1 |
| Srs   | n^2   | (p, q)    | a_ps a_qt (s, t)        | none          | -2 |
| Sij   | n^2   | (p, q)    | a^+_ps a^+_qt (s, t)    | none          | +2 |
| Sir   | 2 n^2 | (x, p, q) | x=0: d_st E_pq,         | d_st (1)      |  0 |
|       |       |           | x=1: -a^+_pt a_qs (s,t) |               |    |

Sir's two blocks are `pc_metrics`' two spin couplings: x = 0 the functions
E_ri E_pq, x = 1 E_pi E_rq (r the virtual, i the core hole; p created after
the hole is made, which keeps a delta term out of the cross block, as
`pc_metrics` has it), channel (s, t) the spins of r and of the hole, d_st
the Kronecker delta. S1's single column is the one-body function E_ri.
`pc_dyall`'s Sir blocks (2 a12, -a12, -a12, a13) are this basis's K too.

`pair_blocks(case, key, bra, ket)` is the entry point, over a
`states.load` case or over `random_case(seed)`, which carries a seeded
random active Hamiltonian (4 orbitals, 4 electrons), its two lowest
singlet roots as dense eigenvectors and their transition RDMs in
`states.py`'s layout, so a check needs no molecule.

Run from the repository root, on the host:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_oracle.py
"""

from __future__ import annotations

import dataclasses
import itertools
import pathlib
import sys
import types

import numpy
from pyscf import fci
from pyscf.fci import addons, direct_spin1, spin_op

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import states  # noqa: E402

ref = states.ref

#: The classes with an internal operator, in `CLASSES`' order.
KEYS = ("Sr", "Si", "Sijr", "Srsi", "Srs", "Sij", "Sir")
SPINS = (0, 1)
RANDOM_SHAPE = (4, (2, 2))


@dataclasses.dataclass
class Blocks:
    """One class's blocks for the pair (bra M, ket M'), `pc_metrics`'
    layout; `s1` is None where the class has no one-body metric."""

    s: numpy.ndarray
    s1: numpy.ndarray | None
    a: numpy.ndarray
    k: numpy.ndarray


# ------------------------------------------------------------ the operators


def _valid(norb: int, nelec: tuple[int, int]) -> bool:
    return all(0 <= x <= norb for x in nelec)


def _cre(c, norb, nelec, p, s):
    """a^+_{p,s} c, with its sector; None when the sector does not exist."""
    out = (nelec[0] + 1, nelec[1]) if s == 0 else (nelec[0], nelec[1] + 1)
    if c is None or not _valid(norb, out):
        return None, out
    f = addons.cre_a if s == 0 else addons.cre_b
    return f(c, norb, nelec, p), out


def _des(c, norb, nelec, p, s):
    """a_{p,s} c, with its sector; None when the sector does not exist."""
    out = (nelec[0] - 1, nelec[1]) if s == 0 else (nelec[0], nelec[1] - 1)
    if c is None or not _valid(norb, out):
        return None, out
    f = addons.des_a if s == 0 else addons.des_b
    return f(c, norb, nelec, p), out


def _excite(c, norb, nelec, p, q):
    """E_pq c, spin-summed."""
    total = numpy.zeros_like(c)
    for s in SPINS:
        x, mid = _des(c, norb, nelec, q, s)
        x, _ = _cre(x, norb, mid, p, s)
        if x is not None:
            total = total + x
    return total


def _sector_zero(norb, nelec):
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    return numpy.zeros((na, nb))


def class_vectors(key: str, c, norb: int, nelec) -> dict:
    """The class's internal functions on c: per channel, (sector, array of
    shape (d, na, nb)) in the layout's row order; a channel whose sector
    does not exist is left out."""
    n = norb
    out = {}
    if key in ("Sr", "Si"):
        op = _des if key == "Sr" else _cre
        epr = {(p, r): _excite(c, n, nelec, p, r) for p in range(n) for r in range(n)}
        for s in SPINS:
            rows, sector = [], None
            for p, q, r in itertools.product(range(n), repeat=3):
                x, sector = op(epr[p, r], n, nelec, q, s)
                rows.append(x)
            if rows[0] is not None:
                out[(s,)] = (sector, numpy.stack(rows))
    elif key in ("Sijr", "Srsi"):
        op = _cre if key == "Sijr" else _des
        for s in SPINS:
            rows = [op(c, n, nelec, p, s) for p in range(n)]
            if rows[0][0] is not None:
                out[(s,)] = (rows[0][1], numpy.stack([x for x, _ in rows]))
    elif key in ("Srs", "Sij"):
        op = _des if key == "Srs" else _cre
        for s, t in itertools.product(SPINS, repeat=2):
            rows, sector = [], None
            for p, q in itertools.product(range(n), repeat=2):
                x, mid = op(c, n, nelec, q, t)
                x, sector = op(x, n, mid, p, s)
                rows.append(x)
            if rows[0] is not None:
                out[(s, t)] = (sector, numpy.stack(rows))
    elif key == "Sir":
        epq = [
            _excite(c, n, nelec, p, q) for p, q in itertools.product(range(n), repeat=2)
        ]
        for s, t in itertools.product(SPINS, repeat=2):
            first, sector = [], None
            for p, q in itertools.product(range(n), repeat=2):
                x, mid = _des(c, n, nelec, q, s)
                x, sector = _cre(x, n, mid, p, t)
                first.append(x)
            if first[0] is None:
                continue
            second = -numpy.stack(first)
            zero = numpy.zeros_like(second)
            block0 = numpy.stack(epq) if s == t else zero
            out[(s, t)] = (sector, numpy.concatenate([block0, second]))
    else:
        raise KeyError(key)
    return out


def one_body_vectors(key: str, c, norb: int, nelec) -> dict | None:
    """The class's one-body functions nu1 on c, per channel, as
    `class_vectors` returns them; None where the class has none."""
    n = norb
    if key in ("Sr", "Si"):
        op = _des if key == "Sr" else _cre
        out = {}
        for s in SPINS:
            rows = [op(c, n, nelec, a, s) for a in range(n)]
            if rows[0][0] is not None:
                out[(s,)] = (rows[0][1], numpy.stack([x for x, _ in rows]))
        return out
    if key == "Sir":
        return {(s, s): (tuple(nelec), c[None]) for s in SPINS}
    return None


# ------------------------------------------------------------- the Hamiltonian


def active_eri(case) -> numpy.ndarray:
    """(pq|rs) from the case's `h2e`, (pr|qs) at [p, q, r, s]."""
    return case.state.blocks["h2e"].transpose(0, 2, 1, 3)


def apply_h(case, c, nelec) -> numpy.ndarray:
    """H_act c in c's sector."""
    h1e, eri = case.state.blocks["h1e"], active_eri(case)
    n = h1e.shape[0]
    if sum(nelec) == 0:
        return numpy.zeros_like(c)
    h2 = direct_spin1.absorb_h1e(h1e, eri, n, nelec, 0.5)
    return direct_spin1.contract_2e(h2, c, n, nelec).reshape(c.shape)


def active_energies(case) -> numpy.ndarray:
    """<M|H_act|M> per root."""
    nelec = tuple(case.state.casci.nelecas)
    return numpy.array(
        [float(numpy.vdot(c, apply_h(case, c, nelec))) for c in case.state.ci]
    )


def root_residual(case) -> float:
    """The largest |(H_act - E_M) M| over the roots: how far A - E S is
    from the commutator form."""
    nelec = tuple(case.state.casci.nelecas)
    e = active_energies(case)
    return max(
        float(numpy.abs(apply_h(case, c, nelec) - x * c).max())
        for c, x in zip(case.state.ci, e, strict=True)
    )


# ---------------------------------------------------------------- the blocks


def _gram(bra: dict, ket: dict, d_bra: int, d_ket: int) -> numpy.ndarray:
    out = numpy.zeros((d_bra, d_ket))
    for ch, (sector, x) in bra.items():
        if ch in ket:
            y = ket[ch][1]
            assert ket[ch][0] == sector, (ch, sector, ket[ch][0])
            out += x.reshape(len(x), -1) @ y.reshape(len(y), -1).T
    return out


def _apply_h_all(case, vectors: dict) -> dict:
    return {
        ch: (sector, numpy.stack([apply_h(case, x, sector) for x in xs]))
        for ch, (sector, xs) in vectors.items()
    }


def pair_blocks(case, key: str, bra: int, ket: int) -> Blocks:
    """Class `key`'s S, S1, A and K between roots bra (M) and ket (M') of
    the case, as plain inner products."""
    ci = case.state.ci
    norb = case.state.casci.ncas
    nelec = tuple(case.state.casci.nelecas)
    mu = class_vectors(key, ci[bra], norb, nelec)
    nu = class_vectors(key, ci[ket], norb, nelec)
    d = next(iter(mu.values()))[1].shape[0]
    s = _gram(mu, nu, d, d)
    a = _gram(mu, _apply_h_all(case, nu), d, d)
    # [H, nu] M' = H (nu M') - nu (H M'), the second from H M' directly.
    h_ket = apply_h(case, ci[ket], nelec)
    nu_h = class_vectors(key, h_ket, norb, nelec)
    k = a - _gram(mu, nu_h, d, d)
    nu1 = one_body_vectors(key, ci[ket], norb, nelec)
    s1 = None
    if nu1 is not None:
        n1 = next(iter(nu1.values()))[1].shape[0]
        s1 = _gram(mu, nu1, d, n1)
    return Blocks(s=s, s1=s1, a=a, k=k)


def all_blocks(case, key: str) -> dict:
    """`pair_blocks` for every ordered pair of the case's roots."""
    n = len(case.state.ci)
    return {
        (i, j): pair_blocks(case, key, i, j)
        for i, j in itertools.product(range(n), repeat=2)
    }


def stacked(case, key: str, part: str = "a") -> numpy.ndarray:
    """The class's matrix over every root, compound index (M mu), from the
    blocks named by `part` (a, s or k)."""
    n = len(case.state.ci)
    rows = [
        numpy.hstack([getattr(pair_blocks(case, key, i, j), part) for j in range(n)])
        for i in range(n)
    ]
    return numpy.vstack(rows)


# ------------------------------------------------------------ a random case


def random_case(seed: int = 7, nroots: int = 2):
    """A seeded random active Hamiltonian on 4 orbitals and 4 electrons and
    its `nroots` lowest singlet roots, dense eigenvectors of the full
    determinant matrix, as a `states.Case` without a full space: the
    `State`'s blocks carry `h1e` and `h2e` alone, `energies` are H_act's
    eigenvalues and `rdms` every ordered pair's transition RDMs (dm1, dm2,
    dm3, f3ca, f3ac, bra I) from the generator's `transition_rdms`."""
    norb, nelec = RANDOM_SHAPE
    rng = numpy.random.default_rng(seed)
    h1 = rng.standard_normal((norb, norb))
    h1 = h1 + h1.T
    chol = 0.4 * rng.standard_normal((6, norb, norb))
    chol = chol + chol.transpose(0, 2, 1)
    eri = numpy.einsum("xpq,xrs->pqrs", chol, chol)
    h2 = direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    dim = na * nb
    ham = numpy.empty((dim, dim))
    for col in range(dim):
        unit = numpy.zeros(dim)
        unit[col] = 1.0
        ham[:, col] = direct_spin1.contract_2e(
            h2, unit.reshape(na, nb), norb, nelec
        ).ravel()
    values, vectors = numpy.linalg.eigh(0.5 * (ham + ham.T))
    roots, energies = [], []
    for value, vec in zip(values, vectors.T, strict=True):
        c = vec.reshape(na, nb)
        if abs(spin_op.spin_square(c, norb, nelec)[0]) < 1e-8:
            roots.append(c)
            energies.append(value)
        if len(roots) == nroots:
            break
    casci = types.SimpleNamespace(ncore=0, ncas=norb, nelecas=nelec)
    state = ref.State(
        name=f"random_{norb}o{sum(nelec)}e_seed{seed}",
        record={},
        casci=casci,
        mo=None,
        mo_energy=None,
        ci=roots,
        energies=numpy.array(energies),
        weights=[1.0 / nroots] * nroots,
        blocks={"h1e": h1, "h2e": eri.transpose(0, 2, 1, 3)},
    )
    rdms, _, _ = ref.transition_rdms(state)
    return states.Case(state, rdms, {})
