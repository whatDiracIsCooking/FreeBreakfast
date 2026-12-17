#!/usr/bin/env python3
"""The off-root Dyall blocks of Srs, Sij and Sir, over dm3.

For a pair of roots (M, M') and the pair's transition RDMs d (bra M, ket
M': `states.py`'s `rdms[M, M']`, `make_dm123`'s order), each builder returns

    K^(M,M') = <M| mu^+ [H_act, nu] |M'>

in `pc_dyall`'s layout (row mu, column nu, the operators of `oracle.py`'s
table). On a root (d a state's own RDMs, overlap 1) it is `pc_dyall`'s
matrix; off it (overlap 0) it is the block the oracle forms as inner
products. The energies enter only through S: A^(M,M') = K^(M,M') +
E_M' S^(M,M').

Each builder is PySCF's einsum (`pyscf.mrpt.nevpt2`'s `make_a7`,
`make_hdm1`, `make_hdm2`, `make_hdm3`, `make_a9`, `make_a12`, `make_a13`)
held as the device port's rows, `ROWS` below, which are
`mcscf/gpu/src/nevpt2/intermediates.rs`'s rows of the same name string for
string. Audited against the note's three questions (section 7):

- **Index symmetry.** No row of `Rm2`, `Rm3`, `A7`, `Dm2b`, `Hdm2`,
  `Hdm3`, `A9`, `A12` or `A13` uses a transposition symmetry of its RDM:
  each reads dm1, dm2 and dm3 in `make_dm123`'s index order, which a
  transition RDM keeps. No row had to change. (The integrals' own
  symmetries, which a real active Hamiltonian has, are not at issue.)
- **Constant terms.** A row whose operands are all Kronecker deltas reads
  no RDM and carries <M|M'>, so it is scaled by the overlap s and is zero
  off the root. There are three, all in the metrics' intermediates:
  `Hdm1` row 1 (`2 delta`) and `Hdm2` rows 6 and 7 (`-2 delta delta`,
  `4 delta delta`). They reach `Hdm3` and `A9` only through `Built(Hdm1)`
  and `Built(Hdm2)`, so the overlap switch on those two rows is the whole
  off-root change; `make_hdm1`'s and `make_hdm2`'s, which the generator's
  `hdm1` and `hdm2` already carry. Every delta row of `Hdm3` and `A13`
  also reads an RDM (dm1 or dm2) and stays.
- **Orientation.** None of these classes reads f3ca or f3ac; the one
  orientation is the pair's: d with bra M gives K^(M,M'), and
  K^(M',M) comes from `rdms[M', M]`, not from a transpose.

Sir is `pc_dyall`'s 2 x 2 block layout of the two spin couplings,
(2 a12, -a12; -a12, a13), x = 0 the functions E_ri E_pq and x = 1 E_pi E_rq.

`test_dyall_dm3.py` checks each block against `oracle.pair_blocks` in both
orders of every pair, the Hermiticity of A, and `pc_dyall` on a root.

Run from the repository root, on the host:

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_dyall_dm3.py
"""

from __future__ import annotations

import numpy

#: The operands a row can read: the pair's RDMs, the active integrals
#: (`blocks["h1e"]`, `blocks["h2e"]`), the Kronecker delta, and an
#: intermediate built before it (`("built", name)`).
DM = ("dm1", "dm2", "dm3")
DELTA = "delta"

#: Each intermediate's rows, (subscripts, operands, factor), in
#: `intermediates.rs`' order (its rows are PySCF's calls in order).
ROWS: dict[str, tuple] = {
    "Hdm1": (
        ("ij->ij", (DELTA,), 2.0),
        ("ji->ij", ("dm1",), -1.0),
    ),
    "Rm2": (
        ("iljk->ijkl", ("dm2",), 1.0),
        ("ik,jl->ijkl", ("dm1", DELTA), -1.0),
    ),
    "Rm3": (
        ("injmkl->ijklmn", ("dm3",), 1.0),
        ("jn,imkl->ijklmn", (DELTA, "dm2"), -1.0),
        ("km,ijln->ijklmn", (DELTA, ("built", "Rm2")), -1.0),
        ("kn,ijml->ijklmn", (DELTA, ("built", "Rm2")), -1.0),
    ),
    "A7": (
        ("bi,pqia->pqab", ("h1e", ("built", "Rm2")), -1.0),
        ("ai,pqbi->pqab", ("h1e", ("built", "Rm2")), -1.0),
        ("kbij,pqkija->pqab", ("h2e", ("built", "Rm3")), -1.0),
        ("kaij,pqkibj->pqab", ("h2e", ("built", "Rm3")), -1.0),
        ("baij,pqij->pqab", ("h2e", ("built", "Rm2")), -1.0),
    ),
    "Dm2b": (
        ("ikjl->ijkl", ("dm2",), 1.0),
        ("jk,il->ijkl", (DELTA, "dm1"), -1.0),
    ),
    "Hdm2": (
        ("klij->ijkl", (("built", "Dm2b"),), 1.0),
        ("il,kj->ijkl", (DELTA, "dm1"), 1.0),
        ("jk,li->ijkl", (DELTA, "dm1"), 1.0),
        ("ik,lj->ijkl", (DELTA, "dm1"), -2.0),
        ("jl,ki->ijkl", (DELTA, "dm1"), -2.0),
        ("il,jk->ijkl", (DELTA, DELTA), -2.0),
        ("ik,jl->ijkl", (DELTA, DELTA), 4.0),
    ),
    "Hdm3": (
        ("pb,qrac->pqrabc", (DELTA, ("built", "Hdm2")), -1.0),
        ("br,pqac->pqrabc", (DELTA, ("built", "Hdm2")), -1.0),
        ("bq,prac->pqrabc", (DELTA, ("built", "Hdm2")), 2.0),
        ("ap,bqcr->pqrabc", (DELTA, "dm2"), 2.0),
        ("ap,cr,bq->pqrabc", (DELTA, DELTA, "dm1"), -4.0),
        ("cr,bqap->pqrabc", (DELTA, "dm2"), 2.0),
        ("bqapcr->pqrabc", ("dm3",), -1.0),
        ("ar,pc,bq->pqrabc", (DELTA, DELTA, "dm1"), 2.0),
        ("ar,bqcp->pqrabc", (DELTA, "dm2"), -1.0),
    ),
    "A9": (
        ("ib,pqai->pqab", ("h1e", ("built", "Hdm2")), 1.0),
        ("ijib,pqaj->pqab", ("h2e", ("built", "Hdm2")), 2.0),
        ("ijjb,pqai->pqab", ("h2e", ("built", "Hdm2")), -1.0),
        ("ijkb,pkqaij->pqab", ("h2e", ("built", "Hdm3")), -1.0),
        ("ia,pqib->pqab", ("h1e", ("built", "Hdm2")), 1.0),
        ("ijja,pqib->pqab", ("h2e", ("built", "Hdm2")), -1.0),
        ("ijba,pqji->pqab", ("h2e", ("built", "Hdm2")), -1.0),
        ("ijia,pqjb->pqab", ("h2e", ("built", "Hdm2")), 2.0),
        ("ijka,pqkjbi->pqab", ("h2e", ("built", "Hdm3")), -1.0),
    ),
    "A12": (
        ("ia,qpib->pqab", ("h1e", "dm2"), 1.0),
        ("bi,qpai->pqab", ("h1e", "dm2"), -1.0),
        ("ijka,qpjbik->pqab", ("h2e", "dm3"), 1.0),
        ("kbij,qpajki->pqab", ("h2e", "dm3"), -1.0),
        ("bjka,qpjk->pqab", ("h2e", "dm2"), -1.0),
        ("jbij,qpai->pqab", ("h2e", "dm2"), 1.0),
    ),
    "A13": (
        ("ia,qbip->pqab", ("h1e", "dm2"), -1.0),
        ("pa,qb->pqab", ("h1e", "dm1"), 2.0),
        ("bi,qiap->pqab", ("h1e", "dm2"), 1.0),
        ("pa,bi,qi->pqab", (DELTA, "h1e", "dm1"), -2.0),
        ("ijka,qbjpik->pqab", ("h2e", "dm3"), -1.0),
        ("kbij,qjapki->pqab", ("h2e", "dm3"), 1.0),
        ("blma,qmlp->pqab", ("h2e", "dm2"), 1.0),
        ("kpma,qbkm->pqab", ("h2e", "dm2"), 2.0),
        ("bpma,qm->pqab", ("h2e", "dm1"), -2.0),
        ("lbkl,qkap->pqab", ("h2e", "dm2"), -1.0),
        ("ap,mbkl,qlmk->pqab", (DELTA, "h2e", "dm2"), -2.0),
        ("ap,lbkl,qk->pqab", (DELTA, "h2e", "dm1"), 2.0),
    ),
}


def constant(operands: tuple) -> bool:
    """A row that reads neither an RDM nor an intermediate built from one:
    all its operands are deltas, so it carries the pair's overlap."""
    return all(x == DELTA for x in operands)


class Builder:
    """The intermediates of one pair: its RDMs d (bra M), the overlap s
    <M|M'> (1 on a root, 0 off it) and the active integrals, each built
    once, on demand, from `ROWS`."""

    def __init__(self, blk: dict, d: dict, s: float) -> None:
        n = d["dm1"].shape[0]
        self.s = float(s)
        self.leaves = {
            "h1e": blk["h1e"],
            "h2e": blk["h2e"],
            DELTA: numpy.eye(n),
            **{k: d[k] for k in DM},
        }
        self.built: dict[str, numpy.ndarray] = {}

    def operand(self, x) -> numpy.ndarray:
        if isinstance(x, tuple):
            return self[x[1]]
        return self.leaves[x]

    def __getitem__(self, name: str) -> numpy.ndarray:
        if name not in self.built:
            total = None
            for subscripts, operands, factor in ROWS[name]:
                scale = factor * (self.s if constant(operands) else 1.0)
                term = scale * numpy.einsum(
                    subscripts, *(self.operand(x) for x in operands)
                )
                total = term if total is None else total + term
            self.built[name] = total
        return self.built[name]


def srs(blk: dict, d: dict) -> numpy.ndarray:
    """Srs's K^(M,M'), n^2 x n^2: `make_a7`'s a7, which has no constant
    term (Rm2 and Rm3 read an RDM in every row)."""
    n = d["dm1"].shape[0]
    return Builder(blk, d, 0.0)["A7"].reshape(n * n, n * n)


def sij(blk: dict, d: dict, s: float) -> numpy.ndarray:
    """Sij's K^(M,M'), n^2 x n^2: `make_a9` over Hdm2 and Hdm3, the
    overlap s scaling Hdm1's and Hdm2's constant rows (0 off a root)."""
    n = d["dm1"].shape[0]
    return Builder(blk, d, s)["A9"].reshape(n * n, n * n)


def sir(blk: dict, d: dict) -> numpy.ndarray:
    """Sir's K^(M,M'), 2 n^2 x 2 n^2: (2 a12, -a12; -a12, a13), as
    `pc_dyall` lays the two spin couplings out. Neither a12 nor a13 has a
    constant term."""
    n = d["dm1"].shape[0]
    b = Builder(blk, d, 0.0)
    a12, a13 = b["A12"], b["A13"]
    blocks = numpy.zeros((2, n, n, 2, n, n))
    blocks[0, :, :, 0] = 2.0 * a12
    blocks[0, :, :, 1] = -a12
    blocks[1, :, :, 0] = -a12
    blocks[1, :, :, 1] = a13
    return blocks.reshape(2 * n * n, 2 * n * n)


KEYS = ("Srs", "Sij", "Sir")


def dyall_blocks(blk: dict, d: dict, s: float) -> dict[str, numpy.ndarray]:
    """The three classes' K^(M,M') over the pair's RDMs d (bra M) and their
    overlap s, keyed as `pc_dyall`."""
    return {"Srs": srs(blk, d), "Sij": sij(blk, d, s), "Sir": sir(blk, d)}
