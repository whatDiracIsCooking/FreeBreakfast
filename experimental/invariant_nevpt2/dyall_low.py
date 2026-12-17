#!/usr/bin/env python3
"""The off-root Dyall blocks of Sijr and Srsi, from a pair's transition RDMs.

For roots (M, M') and the pair's transition RDMs d (bra M, ket M', as
`states.py` holds them in `case.rdms[M, M']`: dm1[p, q] = <M|E_pq|M'>,
dm2[p, q, r, s] = <M|E_pq E_rs|M'>, `make_dm123`'s order), these return
K^(M,M') = <M| mu^+ [H_act, nu] |M'> in `pc_dyall`'s layout (n x n, row mu
= p, column nu = a; the operators are `oracle.py`'s table: Sijr's
nu = a^+_as, Srsi's nu = a_as, spin-summed). H_act is the case's active
Hamiltonian, h1e = `blk["h1e"]` and (pr|qs) = `blk["h2e"][p, q, r, s]`.

Each is PySCF's einsum (`make_a3`, `make_k27`, and `make_hdm1` inside
`make_a3`) made safe for a transition: every term reads the RDM in the
orientation above and uses no index symmetry a transition RDM lacks (it
maps (M, M') to (M', M)), and every term that reads no RDM carries
<M|M'> and is scaled by `overlap` (1 on a root, 0 off it).

Rows, numbered as `Intermediate::A3`'s, `Intermediate::K27`'s and
`Intermediate::Hdm1`'s in `mcscf/gpu/src/nevpt2/intermediates.rs`:

- `Hdm1` row 1, ("ij->ij", [Delta], 2.0): the overlap term, scaled by
  `overlap`. Row 2, ("ji->ij", [Dm1], -1.0), unchanged.
- `A3` row 1 changes: ("ia,ip->pa", [H1e, Built(Hdm1)], 1.0) becomes
  ("ia,pi->pa", [H1e, Built(Hdm1)], 1.0). [H^(1), a^+_as] = sum_i h_ia
  a^+_is, so the row reads <M| a_ps a^+_is |M'> = Hdm1[p, i]; as coded it
  reads Hdm1[i, p], which equals it only where dm1 is symmetric (a root).
  Off a root the coded row is wrong in every orientation and transpose
  (note, sections 13 and 14; `checks/offroot.py`). Rows 2 and 3 are
  unchanged: they read dm1[i, k] and dm2[j, p, i, k] in transition order.
- `K27`: no row changes; all three read dm1[p, *] and dm2[p, k, i, j] in
  transition order, and none is a constant term. Confirmed against the
  oracle by `test_dyall_low.py`.

On a root, `pc_dyall`'s Sijr and Srsi are these with overlap 1 (row 1 of
`A3` agrees either way there, since dm1 is symmetric).
"""

from __future__ import annotations

import numpy

#: The classes this module builds.
KEYS = ("Sijr", "Srsi")


def hdm1(dm1: numpy.ndarray, overlap: float) -> numpy.ndarray:
    """<M| a_ps a^+_qs |M'> summed over s: 2 overlap delta - dm1^T
    (`make_hdm1` with its constant scaled by the overlap)."""
    return 2.0 * overlap * numpy.eye(dm1.shape[0]) - dm1.T


def a3(blk: dict, d: dict, overlap: float) -> numpy.ndarray:
    """Sijr's K^(M,M'): `make_a3` with row 1 as "ia,pi->pa" and `hdm1`'s
    constant scaled by `overlap`."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2 = d["dm1"], d["dm2"]
    delta = numpy.eye(dm1.shape[0])
    return (
        numpy.einsum("ia,pi->pa", h1e, hdm1(dm1, overlap))
        + 2.0 * numpy.einsum("ijka,pj,ik->pa", h2e, delta, dm1)
        - numpy.einsum("ijka,jpik->pa", h2e, dm2)
    )


def k27(blk: dict, d: dict) -> numpy.ndarray:
    """Srsi's K^(M,M'): `make_k27` as written (no constant term, no
    index symmetry used)."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2 = d["dm1"], d["dm2"]
    return (
        -numpy.einsum("ai,pi->pa", h1e, dm1)
        - numpy.einsum("iajk,pkij->pa", h2e, dm2)
        + numpy.einsum("iaji,pj->pa", h2e, dm1)
    )


def dyall_low(blk: dict, d: dict, overlap: float) -> dict[str, numpy.ndarray]:
    """Sijr's and Srsi's K^(M,M') over the pair's transition RDMs d (bra
    M), `pc_dyall`'s layout; `overlap` is <M|M'>."""
    return {"Sijr": a3(blk, d, overlap), "Srsi": k27(blk, d)}
