#!/usr/bin/env python3
"""The off-root Dyall blocks of Sr and Si, the two that read f3ca and f3ac.

For a pair of roots (M, M') and the class's internal functions nu (`oracle.py`'s
table: Sr a_qs E_pr, Si a^+_qs E_pr), this returns the commutator form

    K^(M,M') = <M| mu^+ [H_act, nu] |M'>

in `pc_dyall`'s layout (row-major n^3 x n^3, row (p, q, r), column (a, b, c)),
from the pair's own transition RDMs as `states.py` holds them: `case.rdms[M, M']`,
bra M, dm1 in dm2's convention, dm2 and dm3 `make_dm123`'s raw order, and f3ca
and f3ac the pair's transition 4-RDM contracted with `h2e` as the generator's
`F3CA` and `F3AC` give them. Sr is PySCF's `make_a16`, Si its `make_a22`, row for
row with `mcscf/gpu/src/nevpt2/intermediates.rs`'s `Intermediate::A16` and
`Intermediate::A22`, the slice-adds (`diag_a16`, `diag_a22a`, `diag_a22b`)
included where those rows say they come.

What a transition changes, by the note's section 7 three questions:

- Index symmetry: no row of either builder uses a transposition symmetry of
  an RDM. Each einsum reads dm3, dm2 or f3 in the index order the operator
  string gives it, and the only symmetry they lean on is the integrals'
  (h1e real symmetric, (pq|rs) with its eight-fold symmetry), which holds
  for any pair. So every row is kept as written.
- Constant terms: neither builder has a term that reads no RDM (the lowest
  is a22's dm2 rows), so none carries <M|M'> and none is dropped.
- Orientation: K^(M,M') reads the (M, M') pair's f3ca and f3ac and
  K^(M',M) the (M', M) pair's; neither is formed from the other by a
  transpose (between a bra and a ket they are not each other's transposes).

So no row of `Intermediate::A16` or `Intermediate::A22` has to change for
the device port to build an off-root block: it needs only the pair's own
transition dm2, dm3, f3ca and f3ac. `test_dyall_f3.py` is the evidence: every
pair against `oracle.pair_blocks`, the stacked A's Hermiticity, and the root
against `pc_dyall`.

Run from the repository root, on the host:

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_dyall_f3.py
"""

from __future__ import annotations

import numpy

#: The classes this module builds.
KEYS = ("Sr", "Si")


def _ein(spec: str, *ops) -> numpy.ndarray:
    return numpy.einsum(spec, *ops, optimize=True)


def make_a16(h1e: numpy.ndarray, h2e: numpy.ndarray, d: dict) -> numpy.ndarray:
    """Sr's K^(M,M') as (p, q, r, a, b, c), over the (M, M') pair's
    transition RDMs d (bra M). PySCF's `make_a16` row for row; each line's
    comment is its row of `Intermediate::A16`."""
    dm3, f3ca, f3ac = d["dm3"], d["f3ca"], d["f3ac"]
    n = dm3.shape[0]
    a16 = -_ein("ib,rpqiac->pqrabc", h1e, dm3)  # row 1
    a16 += _ein("ia,rpqbic->pqrabc", h1e, dm3)  # row 2
    a16 -= _ein("ci,rpqbai->pqrabc", h1e, dm3)  # row 3
    a16 -= f3ca.transpose(1, 4, 0, 2, 5, 3)  # row 4, "abcdef->beacfd"
    a16 -= _ein("kbia,rpqcki->pqrabc", h2e, dm3)  # row 5
    a16 -= _ein("kbaj,rpqjkc->pqrabc", h2e, dm3)  # row 6
    a16 += _ein("cbij,rpqjai->pqrabc", h2e, dm3)  # row 7
    fdm2 = _ein("kbij,rpajki->prab", h2e, dm3)  # diag_a16
    for i in range(n):
        a16[:, i, :, :, :, i] += fdm2
    a16 += f3ac.transpose(1, 2, 0, 4, 3, 5)  # row 8, "abcdef->bcaedf"
    a16 -= f3ca.transpose(1, 2, 0, 4, 3, 5)  # row 9, "abcdef->bcaedf"
    a16 += _ein("jbij,rpqiac->pqrabc", h2e, dm3)  # row 10
    a16 -= _ein("cjka,rpqbjk->pqrabc", h2e, dm3)  # row 11
    a16 += _ein("jcij,rpqbai->pqrabc", h2e, dm3)  # row 12
    return a16


def make_a22(h1e: numpy.ndarray, h2e: numpy.ndarray, d: dict) -> numpy.ndarray:
    """Si's K^(M,M') as (i, j, k, a, b, c), over the (M, M') pair's
    transition RDMs d (bra M). PySCF's `make_a22` row for row; each line's
    comment is its row of `Intermediate::A22`."""
    dm2, dm3, f3ca, f3ac = d["dm2"], d["dm3"], d["f3ca"], d["f3ac"]
    n = dm3.shape[0]
    a22 = -_ein("pb,kipjac->ijkabc", h1e, dm3)  # row 1
    a22 -= _ein("pa,kibjpc->ijkabc", h1e, dm3)  # row 2
    a22 += _ein("cp,kibjap->ijkabc", h1e, dm3)  # row 3
    a22 += _ein("cqra,kibjqr->ijkabc", h2e, dm3)  # row 4
    a22 -= _ein("qcpq,kibjap->ijkabc", h2e, dm3)  # row 5
    a22 -= f3ac.transpose(1, 5, 0, 2, 4, 3)  # row 6, "abcdef->bfaced"
    fdm2 = _ein("pqrb,kiqcpr->ikbc", h2e, dm3)  # diag_a22a
    for i in range(n):
        a22[:, i, :, i, :, :] -= fdm2
    a22 -= _ein("pqab,kiqjpc->ijkabc", h2e, dm3)  # row 7
    a22 += _ein("pcrb,kiajpr->ijkabc", h2e, dm3)  # row 8
    a22 += _ein("cqrb,kiqjar->ijkabc", h2e, dm3)  # row 9
    a22 -= f3ac.transpose(1, 3, 0, 4, 2, 5)  # row 10, "abcdef->bdaecf"
    a22 += f3ca.transpose(1, 3, 0, 4, 2, 5)  # row 11, "abcdef->bdaecf"
    a22 += 2.0 * _ein("jb,kiac->ijkabc", h1e, dm2)  # row 12
    a22 += 2.0 * _ein("pjrb,kiprac->ijkabc", h2e, dm3)  # row 13
    fdm2 = _ein("pa,kipc->ikac", h1e, dm2)  # diag_a22b
    fdm2 -= _ein("cp,kiap->ikac", h1e, dm2)
    fdm2 -= _ein("cqra,kiqr->ikac", h2e, dm2)
    fdm2 += _ein("qcpq,kiap->ikac", h2e, dm2)
    fdm2 += _ein("pqra,kiqcpr->ikac", h2e, dm3)
    fdm2 -= _ein("rcpq,kiaqrp->ikac", h2e, dm3)
    for i in range(n):
        a22[:, i, :, :, i, :] += 2.0 * fdm2
    return a22


def dyall_f3(blk: dict, d: dict) -> dict[str, numpy.ndarray]:
    """Sr's and Si's K^(M,M') in `pc_dyall`'s layout (n^3 x n^3), from the
    case's blocks (`h1e`, `h2e`) and the (M, M') pair's transition RDMs d
    (`case.rdms[M, M']`); at M = M' it is `pc_dyall`'s own."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    n = h1e.shape[0]
    return {
        "Sr": make_a16(h1e, h2e, d).reshape(n**3, n**3),
        "Si": make_a22(h1e, h2e, d).reshape(n**3, n**3),
    }
