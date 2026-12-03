"""The retired Python acCD generator's method, kept as the independent
implementation `fb_stamps::accd`'s two references are computed with
(`accd_reference.py`, the uncontracted pivots; `accd_contraction_reference.py`,
the contraction). It is no generator: `tools/stamps`' `free-breakfast-accd`
writes `data/aux_basis/`'s acCD sets (#2141). What it was, a command line
and a set writer around this, lives at the tag `cpp-final:tools/atomic_cd`.

Unscreened and unpruned, as the references take it: every pair of an
element's distinct (l, exponent) primitives is a candidate, at each target l
the Gaunt rule couples it to, with Lehtola's Eq. 16 effective exponent
(J. Chem. Theory Comput. 17, 6886 (2021)); per l a pivoted Cholesky of the
closed-form unit-diagonal Coulomb metric sech(ln(a/b)/2)^(l+1/2) picks the
pivots; and, when asked, the pivots are SVD-contracted against the atom's own
orbital products (J. Chem. Theory Comput. 19, 6242 (2023)): the right
singular vectors of J = (mu nu|P) V^-1/2 with s^2 >= the contraction
threshold, one general contraction per l, over normalized primitives.
`fb_stamps::accd`'s module doc has the same method at length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyscf import df

from tools.atomic_cd import eri_quartet

# two candidate exponents closer than this (relative) are one candidate
_DUPLICATE_RTOL = 1e-12
# V_l eigenvalues below this (relative to the largest) are dropped from V^-1/2
_METRIC_RCOND = 1e-14

_ORIGIN = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class AuxShell:
    """One auxiliary shell of angular momentum ell: ``coefficients[f][k]`` is
    function f's coefficient on the normalized primitive r^ell
    exp(-exponents[k] r^2)."""

    ell: int
    exponents: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]


def primitives(element: str, basis) -> list[tuple[int, float]]:
    """`element`'s orbital basis fully uncontracted: its distinct (ell,
    exponent) primitives, sorted."""
    mol = eri_quartet.build_mol([(element, _ORIGIN)], basis)
    return sorted(
        {
            (mol.bas_angular(ib), float(e))
            for ib in range(mol.nbas)
            for e in mol.bas_exp(ib)
        }
    )


def effective_exponent(target_l: int, combined_l: int, zeta: float) -> float:
    """Lehtola's Eq. 16: the exponent of the pure GTO r^target_l
    exp(-zeta_eff r^2) whose <r> matches that of r^combined_l exp(-zeta r^2)."""
    log_scale = (
        math.lgamma(target_l + 2)
        + math.lgamma(combined_l + 1.5)
        - math.lgamma(combined_l + 2)
        - math.lgamma(target_l + 1.5)
    )
    return math.exp(2.0 * log_scale) * zeta


def candidates(prims: list[tuple[int, float]], target_l: int) -> np.ndarray:
    """Every distinct candidate exponent at `target_l`, ascending: one
    zeta_eff per unordered pair of `prims` the Gaunt rule couples to it."""
    exponents: list[float] = []
    for i, (la, a) in enumerate(prims):
        for lb, b in prims[i:]:
            if not abs(la - lb) <= target_l <= la + lb:
                continue
            if (la + lb - target_l) % 2 != 0:
                continue
            exponents.append(effective_exponent(target_l, la + lb, a + b))
    exponents.sort()
    distinct: list[float] = []
    for e in exponents:
        if not distinct or e - distinct[-1] > _DUPLICATE_RTOL * e:
            distinct.append(e)
    return np.asarray(distinct)


def coulomb_metric(ell: int, exponents: np.ndarray) -> np.ndarray:
    """The unit-diagonal Coulomb metric of same-center pure-`ell` Gaussians,
    sech(ln(a/b)/2)^(ell+1/2), through the log-exponents."""
    t = np.log(exponents)
    return np.cosh(0.5 * (t[:, None] - t[None, :])) ** -(ell + 0.5)


def pivoted_cholesky(m: np.ndarray, threshold: float) -> list[int]:
    """The pivots, in pivot order, of a pivoted Cholesky of the symmetric PSD
    `m`, stopping once every diagonal residual is below `threshold`; a
    pivot's own residual is set to zero, so rounding never picks it twice."""
    n = m.shape[0]
    d = m.diagonal().copy()
    vectors = np.empty((n, n))
    pivots: list[int] = []
    for j in range(n):
        pivot = int(np.argmax(d))
        if d[pivot] < threshold:
            break
        col = m[pivot] - vectors[:j, pivot] @ vectors[:j]
        col *= 1.0 / math.sqrt(d[pivot])
        d -= col * col
        d[pivot] = 0.0
        vectors[j] = col
        pivots.append(pivot)
    return pivots


def to_pyscf_basis(aux_shells: dict[int, list[AuxShell]]) -> list:
    """`aux_shells` in PySCF's internal basis format, one coefficient column
    per contracted function."""
    return [
        [
            s.ell,
            *(
                [e, *(row[k] for row in s.coefficients)]
                for k, e in enumerate(s.exponents)
            ),
        ]
        for shells in aux_shells.values()
        for s in shells
    ]


def _inverse_sqrt(v: np.ndarray) -> np.ndarray:
    w, u = np.linalg.eigh(v)
    keep = w > _METRIC_RCOND * w.max()
    return (u[:, keep] / np.sqrt(w[keep])) @ u[:, keep].T


def contract(
    element: str, basis, aux_shells: dict[int, list[AuxShell]], threshold: float
) -> dict[int, list[AuxShell]]:
    """The uncontracted `aux_shells` contracted against `element`'s own
    orbital `basis`: per l, one general contraction, one function per
    singular value s of J with s^2 >= `threshold`, largest first; an l with
    none is dropped. `_inverse_sqrt` is looked up at call time, so a
    reference may replace it."""
    mol = eri_quartet.build_mol([(element, _ORIGIN)], basis)
    auxmol = df.make_auxmol(mol, to_pyscf_basis(aux_shells))
    # unique pairs (ij|P), i >= j; W sums over ALL pairs, so weight ij and ji
    three = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s2ij")
    i, j = np.tril_indices(mol.nao)
    three[i != j] *= np.sqrt(2.0)
    metric = auxmol.intor("int2c2e")
    contracted: dict[int, list[AuxShell]] = {}
    for ell in sorted(aux_shells):
        shells = [ib for ib in range(auxmol.nbas) if auxmol.bas_angular(ib) == ell]
        first = auxmol.ao_loc[shells]
        exponents = tuple(float(auxmol.bas_exp(ib)[0]) for ib in shells)
        v_isqrt = _inverse_sqrt(metric[np.ix_(first, first)])
        _u, s, vt = np.linalg.svd(three[:, first] @ v_isqrt, full_matrices=False)
        keep = s * s >= threshold
        if not keep.any():
            continue
        coefficients = (v_isqrt @ vt[keep].T).T
        contracted[ell] = [
            AuxShell(ell, exponents, tuple(tuple(map(float, c)) for c in coefficients))
        ]
    return contracted


def aux_shells(
    element: str,
    basis,
    threshold: float,
    max_l: int | None = None,
    contract_threshold: float | None = None,
) -> tuple[dict[int, list[AuxShell]], dict[int, int]]:
    """One `element`'s acCD shells from its orbital `basis` (a PySCF shell
    list, `eri_quartet.basis_from_bse`'s): per target l through `max_l`
    (default 2 l_obs) the pivots at `threshold`, one-primitive shells
    tightest first, then, unless `contract_threshold` is None, `contract`.
    Returns the shells by l and each l's candidate count."""
    prims = primitives(element, basis)
    top = max_l if max_l is not None else 2 * max(ell for ell, _e in prims)
    shells: dict[int, list[AuxShell]] = {}
    counts: dict[int, int] = {}
    for target_l in range(top + 1):
        exponents = candidates(prims, target_l)
        if exponents.size == 0:
            continue
        pivots = pivoted_cholesky(coulomb_metric(target_l, exponents), threshold)
        shells[target_l] = [
            AuxShell(target_l, (float(e),), ((1.0,),))
            for e in sorted(exponents[pivots], reverse=True)
        ]
        counts[target_l] = int(exponents.size)
    if contract_threshold is not None:
        shells = contract(element, basis, shells, contract_threshold)
    return shells, counts
