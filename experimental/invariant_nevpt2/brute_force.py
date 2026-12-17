#!/usr/bin/env python3
"""The uniform PC-QD-NEVPT2 in the full determinant space: the reference
every RDM-level piece of the prototype is checked against.

It is the generator's `pc_brute_force` (`tools/emit/qd_nevpt2_reference.py`)
with one change, the note's section 3 (Eqs. `bloch` and `heff-op`): the span
of a class's external tuple t is taken over the class's operators
(`pc_operators`) applied to *every* model-space vector, not to the ket alone.
Per class and tuple, the union's functions are orthonormalized (singular
values squared at or below `pc_cut(n d)` of the largest dropped, n vectors by
d operators), the Dyall Hamiltonian is applied explicitly, and the
first-order equation is solved for every vector at once in that one space.

It takes a *frame*: an n x n orthogonal W, whose columns are the model-space
vectors |N> = sum_M |M> W_MN over the CASCI roots |M>. The model-space Dyall
Hamiltonian h = <M|H_D|N> is then not diagonal, and the equation is the
Sylvester equation

    (Q^T H_D Q) X - X h = -Q^T V |frame>,   C = (Q^T V |frame>)^T X,

with H_eff = W^T diag(E) W + (C + C^T) / 2. Q is orthogonal to the CAS
determinants, so Q^T V |N> = Q^T H |N>, which is what the cached space holds.

`whole_space` is the same solve in the span of every E_pq|M> and
E_pq E_rs|M> with the CAS determinants projected out (`checks/uniform.py`'s
space). Each generator has one external occupation pattern, and H_D keeps
the pattern, so that space splits into one block per pattern (per class and
tuple), each cut on its own; it differs from `brute_force` only in where the
cut falls.

Run from the repository root, on the host, it prints each case's H_eff:

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/brute_force.py [--only <case>]

`test_brute_force.py` is its checks.
"""

from __future__ import annotations

import argparse
import time

import numpy
import scipy.linalg
import scipy.sparse
import states
from pyscf import fci

ref = states.ref


def frame_vectors(space: dict, frame: numpy.ndarray) -> tuple:
    """The frame's model-space vectors, H on them and H_D on them, each
    (n, ndet), and the model-space Dyall Hamiltonian h = <M|H_D|N>."""
    n = len(space["roots"])
    if frame.shape != (n, n) or not numpy.allclose(frame.T @ frame, numpy.eye(n)):
        raise ValueError(f"the frame is not an orthogonal {n} x {n} matrix")
    nmo, nelec, h_dyall = space["nmo"], space["nelec"], space["h_dyall"]
    roots = numpy.stack([r.ravel() for r in space["roots"]])
    vec = frame.T @ roots
    hv = frame.T @ numpy.stack([x.ravel() for x in space["hv"]])
    hdv = numpy.stack(
        [
            fci.direct_spin1.contract_2e(
                h_dyall, r.reshape(space["na"], space["nb"]), nmo, nelec
            ).ravel()
            for r in vec
        ]
    )
    return vec, hv, vec @ hdv.T


def orthonormal(phi: numpy.ndarray) -> numpy.ndarray | None:
    """An orthonormal basis of phi's columns: singular values squared at or
    below pc_cut(columns) of the largest dropped; None if phi is zero."""
    u, sigma, _ = numpy.linalg.svd(phi, full_matrices=False)
    if sigma[0] == 0.0:
        return None
    kept = (sigma / sigma[0]) ** 2 > ref.pc_cut(phi.shape[1])
    return u[:, kept]


def dyall_on(space: dict, q: numpy.ndarray) -> numpy.ndarray:
    """H_D applied to each column of q, explicitly."""
    nmo, nelec, na, nb = space["nmo"], space["nelec"], space["na"], space["nb"]
    return numpy.stack(
        [
            fci.direct_spin1.contract_2e(
                space["h_dyall"], col.reshape(na, nb), nmo, nelec
            ).ravel()
            for col in q.T
        ],
        axis=1,
    )


def sylvester(a: numpy.ndarray, h: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray:
    """C = b^T X with a X - X h = -b: every frame vector's coupling in one
    space, C[M, N] = <M|V|Psi_N^(1)>."""
    return b.T @ scipy.linalg.solve_sylvester(a, -h, -b)


def heff(state: ref.State, frame: numpy.ndarray, c: numpy.ndarray) -> numpy.ndarray:
    """W^T diag(E) W + (C + C^T) / 2."""
    return frame.T @ numpy.diag(state.energies) @ frame + (c + c.T) / 2


def brute_force(
    state: ref.State,
    space: dict,
    frame: numpy.ndarray | None = None,
    span: str = "union",
) -> dict:
    """Every class's coupling matrix in the explicit uniform first-order
    space, in a frame (the roots' own when None).

    `span` "union" takes each tuple's span over every frame vector and
    solves the Sylvester equation in it; "ket" takes it over the ket's
    own functions alone and solves each ket against its own h_NN, which in
    the roots' frame is `pc_brute_force`'s arithmetic.

    Returns `couplings` (n, n, class) with C[M, N, k] = <M|V|Psi_N^(1)>_k,
    their sum `c`, `heff`, `h` (the model-space Dyall block), `tuples` (the
    tuples solved) and `dim` (the kept dimension, summed over tuples)."""
    if span not in ("union", "ket"):
        raise ValueError(f"span is 'union' or 'ket', not {span!r}")
    n = len(state.ci)
    frame = numpy.eye(n) if frame is None else numpy.asarray(frame, dtype=float)
    vec, hv, h = frame_vectors(space, frame)
    casci = state.casci
    nmo, nelec, na, nb = space["nmo"], space["nelec"], space["na"], space["nb"]
    ea, eb = ref.excitation_operators(nmo, nelec)

    def apply(pq, x):
        p, q = pq
        return ea[p, q] @ x + x @ eb[p, q].T

    operators = ref.pc_operators(casci.ncore, casci.ncas, nmo)
    inner = [{} for _ in range(n)]
    couplings = numpy.zeros((n, n, ref.NCLASS))
    tuples = dim = 0
    for k, key in enumerate(ref.CLASSES):
        for _, ops, _ in operators[key]:
            functions = []
            for m in range(n):
                x = vec[m].reshape(na, nb)
                for _, pq in ops:
                    if pq not in inner[m]:
                        inner[m][pq] = apply(pq, x)
                functions.append(
                    numpy.stack(
                        [apply(outer, inner[m][pq]).ravel() for outer, pq in ops],
                        axis=1,
                    )
                )
            if span == "union":
                q = orthonormal(numpy.concatenate(functions, axis=1))
                if q is None:
                    continue
                b = q.T @ hv.T
                couplings[:, :, k] += sylvester(q.T @ dyall_on(space, q), h, b)
                dim += q.shape[1]
            else:
                for m in range(n):
                    q = orthonormal(functions[m])
                    if q is None:
                        continue
                    b = q.T @ hv.T
                    a = q.T @ dyall_on(space, q) - h[m, m] * numpy.eye(q.shape[1])
                    couplings[:, m, k] -= b.T @ numpy.linalg.solve(a, b[:, m])
                    dim += q.shape[1]
            tuples += 1
    c = couplings.sum(axis=2)
    return {
        "couplings": couplings,
        "c": c,
        "heff": heff(state, frame, c),
        "h": h,
        "tuples": tuples,
        "dim": dim,
    }


def whole_space(
    state: ref.State, space: dict, frame: numpy.ndarray | None = None
) -> dict:
    """The uniform solve in the span of every E_pq|N> and E_pq E_rs|N> over
    the frame's vectors, the CAS determinants projected out, one block per
    external occupation pattern (each generator lies in exactly one), each
    cut at pc_cut(its generator count). Returns `couplings` per class (by
    the pattern's holes and particles), `c`, `heff`, `blocks` and `dim`."""
    n = len(state.ci)
    frame = numpy.eye(n) if frame is None else numpy.asarray(frame, dtype=float)
    vec, hv, h = frame_vectors(space, frame)
    nmo, nelec, na, nb = space["nmo"], space["nelec"], space["na"], space["nb"]
    ea, eb = ref.excitation_operators(nmo, nelec)
    ea = [[scipy.sparse.csr_array(ea[p, q]) for q in range(nmo)] for p in range(nmo)]
    eb = [[scipy.sparse.csr_array(eb[p, q]) for q in range(nmo)] for p in range(nmo)]

    def apply(p, q, x):  # E_pq x = E^a_pq x + x (E^b_pq)^T
        return ea[p][q] @ x + (eb[p][q] @ x.T).T

    key = space["key"].ravel()
    internal = ((space["holes"] == 0) & (space["parts"] == 0)).ravel()
    holes, parts = space["holes"].ravel(), space["parts"].ravel()
    pattern, inverse = numpy.unique(key, return_inverse=True)
    order = numpy.argsort(inverse, kind="stable")
    bounds = numpy.searchsorted(inverse[order], numpy.arange(len(pattern) + 1))
    dets = [order[bounds[g] : bounds[g + 1]] for g in range(len(pattern))]
    generators = [[] for _ in pattern]

    def collect(x):
        flat = x.ravel()
        nz = numpy.flatnonzero(flat)
        if not len(nz) or internal[nz[0]]:
            assert internal[nz].all(), "a generator leaves the CAS partly"
            return
        g = inverse[nz[0]]
        assert (inverse[nz] == g).all(), "a generator spans two patterns"
        generators[g].append(flat[dets[g]])

    pairs = [(p, q) for p in range(nmo) for q in range(nmo)]
    for m in range(n):
        x = vec[m].reshape(na, nb)
        for p, q in pairs:
            single = apply(p, q, x)
            collect(single)
            if not single.any():
                continue
            for r, s in pairs:
                collect(apply(r, s, single))

    kinds = {v: k for k, v in enumerate(ref.KINDS.values())}
    couplings = numpy.zeros((n, n, ref.NCLASS))
    dim = blocks = 0
    for g, gens in enumerate(generators):
        if not gens:
            continue
        q_local = orthonormal(numpy.stack(gens, axis=1))
        if q_local is None:
            continue
        rows = dets[g]
        q = numpy.zeros((len(key), q_local.shape[1]))
        q[rows] = q_local
        a = q_local.T @ dyall_on(space, q)[rows]
        b = q_local.T @ hv[:, rows].T
        k = kinds[(int(holes[rows[0]]), int(parts[rows[0]]))]
        couplings[:, :, k] += sylvester(a, h, b)
        dim += q_local.shape[1]
        blocks += 1
    c = couplings.sum(axis=2)
    return {
        "couplings": couplings,
        "c": c,
        "heff": heff(state, frame, c),
        "blocks": blocks,
        "dim": dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.CASES)
    args = parser.parse_args()
    numpy.set_printoptions(precision=10, linewidth=120)
    for name in [args.only] if args.only else states.CASES:
        case = states.load(name)
        start = time.perf_counter()
        out = brute_force(case.state, case.space)
        seconds = time.perf_counter() - start
        print(
            f"{name}: {out['tuples']} tuples, union dimension {out['dim']}, "
            f"{seconds:.1f} s",
            flush=True,
        )
        print("  H_eff =", out["heff"], sep="\n")
        print("  eigenvalues =", numpy.linalg.eigvalsh(out["heff"]))


if __name__ == "__main__":
    main()
