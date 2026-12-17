#!/usr/bin/env python3
"""The uniform PC-{,QD-}NEVPT2 energy from RDMs: the block solve and the
effective Hamiltonian (note, section 3.2, Eqs. `bigblocks` to `spectral`).

Per class with an active index, the pairs' blocks (`pc_metrics`' S and S1
over the pair's transition RDMs, and K^(M,M') from `dyall_low.py`,
`dyall_dm3.py` and `dyall_f3.py`) are stacked over the compound index
(M mu) into the n d x n d metric S and the matrix

    A = K + S (h x 1_d),   A_{M mu, M' nu} = K^(M,M') + sum_L S^(M,L) h_{L M'},

h the model-space Hamiltonian (diag(E) in the roots' own frame, where this
is the note's A = K + S E). `pc_solve` symmetrises both, cuts S at
`pc_cut(n d)` of its largest eigenvalue and solves the one pencil
A U = S U omega. Each bra's right-hand side stacks, over the roots M' of
the span, `pc_y`'s inputs over the pairs' transition metrics:
b^N_{t, M' mu} = (S^(M',N) x_t + S1^(M',N) h1_t)_mu, beta^N = U^T b^N. Then

    C_MN = -c sum_t sum_lambda beta^M_{t lambda} beta^N_{t lambda}
           / (omega_lambda + Delta_t - E_N)

(`pc_pair` with lambda = omega - E_N, so Sijr's and Srsi's exchange pairing
is the generator's), and H_eff = h + (C + C^T) / 2.

With a full (non-diagonal) h, the frame-covariant form (note, Eq. `frame`),
the denominator is the resolvent (D 1 - h)^-1: C = V C' V^T with h = V e V^T
and C' the formula above over beta' = V^T beta and the energies e. With h
diagonal V is 1 and nothing is rotated.

Sijrs has no active index: its S is 1_n, its right-hand side is diagonal in
the roots and does not depend on them, so its C is one number times 1_n in
any frame (`sijrs_energy`), which is the generator's SC Sijrs.

`block=True` restricts every matrix and vector to the block M' = N, one
solve per ket over its own d x d block cut at `pc_cut(d)`: the conventional
theory, the generator's `pc_qd`.

The refusals are the generator's, per class: a metric with no positive
eigenvalue (the class is skipped, as `pc_qd` skips it) and `pc_intruder`'s
rule per ket over the ket's own beta and denominators (recorded, the
coupling kept, as `pc_qd` keeps it). `intruder` replaces that rule (#4330's
pole check that skips a mode with beta at round-off).

`effective_hamiltonian(state, rdms)` is the entry point; `pair_blocks`
gives one pair's S, S1 and K per class. Run from the repository root, on
the host, it prints each case's uniform and conventional H_eff:

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/uniform.py [--only <case>]

`test_uniform.py` is its checks.
"""

from __future__ import annotations

import argparse
import itertools
import time

import dyall_dm3
import dyall_f3
import dyall_low
import numpy
import states

ref = states.ref

#: The classes with an active index, in the generator's order.
KEYS = tuple(k for k in ref.CLASSES if k != "Sijrs")


def pair_blocks(blk: dict, d: dict, overlap: float) -> dict:
    """Per class with an active index, (S, S1, K) for one pair (bra M, ket
    M') from its transition RDMs d = `rdms[M, M']` and overlap <M|M'>, in
    `pc_metrics`' layout; S1 is None where the class has none."""
    metrics = ref.pc_metrics(blk, d, overlap)
    k = (
        dyall_low.dyall_low(blk, d, overlap)
        | dyall_dm3.dyall_blocks(blk, d, overlap)
        | dyall_f3.dyall_f3(blk, d)
    )
    return {key: (*metrics[key], k[key]) for key in KEYS}


def all_pair_blocks(blk: dict, rdms: dict, n: int) -> dict:
    """`pair_blocks` for every ordered pair (M, M'), overlap delta_MM' (the
    vectors of any orthonormal frame)."""
    return {
        (i, j): pair_blocks(blk, rdms[i, j], 1.0 if i == j else 0.0)
        for i, j in itertools.product(range(n), repeat=2)
    }


def sijrs_energy(blk: dict, d: dict) -> float:
    """Sijrs's coupling, the same for every root and zero between two: the
    generator's SC Sijrs, -sum_t T_t / Delta_t, from any root's own RDMs d
    (it reads none of them)."""
    norms = ref.class_norms(blk, d, 1.0)["Sijrs"]
    gap = ref.class_hams(blk, d)["Sijrs"][1]
    return ref.coupling(norms, None, None, gap, False)


def _stack(pairs: dict, key: str, part: int, rows, cols) -> numpy.ndarray:
    return numpy.vstack(
        [numpy.hstack([pairs[m, mp][key][part] for mp in cols]) for m in rows]
    )


def effective_hamiltonian(
    state: ref.State,
    rdms: dict,
    h: numpy.ndarray | None = None,
    block: bool = False,
    pairs: dict | None = None,
    intruder=ref.pc_intruder,
) -> dict:
    """The uniform (or, with `block`, the conventional) PC-QD-NEVPT2 over
    the frame whose ordered pairs' transition RDMs are `rdms` (bra first,
    `states.py`'s layout) and whose model-space Hamiltonian is h
    (default diag(state.energies), the roots' own frame).

    `pairs` is `all_pair_blocks`' result, if the caller has it. `intruder`
    is called as `pc_intruder(y_ket, omega - e_N, gap, dim)`.

    Returns `couplings` (n, n, class) with C[M, N, k] the class's
    <M|V|Psi_N^(1)> (row bra, column ket), their sum `c`, `h`, `heff`
    = h + (C + C^T) / 2, its `eigenvalues` and `eigenvectors` (each column
    signed so its largest component is positive), `refusals` (dicts of
    class, root (h's eigenvector, the ket) and reason) and `report`, per
    class a list of solves (one, or one per ket with `block`), each with
    the span's roots, its dimension, the dropped and kept counts, the
    metric's eigenvalues `sigma` (ascending, symmetrised S), the smallest
    kept over the largest dropped (`gap`), and `omega`."""
    blk = state.blocks
    n = len(state.ci)
    h = numpy.diag(state.energies) if h is None else numpy.asarray(h, dtype=float)
    if h.shape != (n, n) or not numpy.allclose(h, h.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"h is not a symmetric {n} x {n} matrix")
    diagonal = not numpy.any(h - numpy.diag(numpy.diag(h)))
    if block and not diagonal:
        raise ValueError("the block switch needs h diagonal (an eigen frame)")
    if diagonal:
        e, v = numpy.diag(h).copy(), numpy.eye(n)
    else:
        e, v = numpy.linalg.eigh(h)
    if pairs is None:
        pairs = all_pair_blocks(blk, rdms, n)
    tuples = ref.pc_tuples(blk)
    groups = (
        [((j,), (j,)) for j in range(n)]
        if block
        else [(tuple(range(n)), tuple(range(n)))]
    )
    couplings = numpy.zeros((n, n, ref.NCLASS))
    refusals, report = [], {}
    for key in KEYS:
        k = ref.CLASSES_INDEX[key]
        x, h1, gap, pairing = tuples[key]
        report[key] = []
        for span, kets in groups:
            s = _stack(pairs, key, 0, span, span)
            a = _stack(pairs, key, 2, span, span)
            a += s @ numpy.kron(
                h[numpy.ix_(span, span)], numpy.eye(len(a) // len(span))
            )
            solve = ref.pc_solve(s, a)
            dim = s.shape[0]
            sigma = numpy.linalg.eigvalsh(0.5 * (s + s.T))
            entry = {"roots": span, "dim": dim, "sigma": sigma}
            report[key].append(entry)
            if solve is None:
                refusals += [
                    {"class": key, "root": j, "reason": "no positive eigenvalue"}
                    for j in kets
                ]
                continue
            omega, u = solve["lambda"], solve["u"]
            entry |= {
                "dropped": solve["dropped"],
                "kept": dim - solve["dropped"],
                "gap": solve["gap"],
                "omega": omega,
            }
            # y[M] = beta^M over the tuples: (nt, kept), the bra M's
            # right-hand side stacked over the span's roots.
            y = []
            for m in range(n):
                s_col = _stack(pairs, key, 0, span, (m,))
                s1_col = None if h1 is None else _stack(pairs, key, 1, span, (m,))
                y.append(ref.pc_y(x, h1, s_col, s1_col, u))
            y = numpy.einsum("mta,mn->nta", numpy.stack(y), v)
            part = numpy.zeros((n, n))
            for j in kets:
                lam = omega - e[j]
                reason = intruder(y[j], lam, gap, dim)
                if reason is not None:
                    refusals.append({"class": key, "root": j, "reason": reason})
                for i in range(n):
                    part[i, j] = ref.pc_pair(y[i], y[j], lam, gap, pairing)
            couplings[:, :, k] += v @ part @ v.T
    sijrs = ref.CLASSES_INDEX["Sijrs"]
    couplings[:, :, sijrs] = sijrs_energy(blk, rdms[0, 0]) * numpy.eye(n)
    c = couplings.sum(axis=2)
    heff = h + 0.5 * (c + c.T)
    values, vectors = numpy.linalg.eigh(heff)
    for col in range(n):
        if vectors[numpy.argmax(numpy.abs(vectors[:, col])), col] < 0:
            vectors[:, col] *= -1
    return {
        "couplings": couplings,
        "c": c,
        "h": h,
        "heff": heff,
        "eigenvalues": values,
        "eigenvectors": vectors,
        "refusals": refusals,
        "report": report,
    }


def rotate_rdms(rdms: dict, w: numpy.ndarray) -> dict:
    """The transition RDMs of the frame |N> = sum_M |M> W_MN: each is
    bilinear in its bra and ket, so d'(I, J) = sum W_MI W_M'J d(M, M')."""
    n = w.shape[0]
    out = {}
    for i, j in itertools.product(range(n), repeat=2):
        out[i, j] = {
            name: sum(
                w[m, i] * w[mp, j] * rdms[m, mp][name]
                for m, mp in itertools.product(range(n), repeat=2)
            )
            for name in rdms[0, 0]
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.CASES)
    args = parser.parse_args()
    numpy.set_printoptions(precision=10, linewidth=120)
    for name in [args.only] if args.only else states.CASES:
        case = states.load(name)
        for label, block in (("uniform", False), ("conventional", True)):
            start = time.perf_counter()
            out = effective_hamiltonian(case.state, case.rdms, block=block)
            seconds = time.perf_counter() - start
            kept = ", ".join(
                f"{key} {sum(r['kept'] for r in out['report'][key])}"
                f"/{sum(r['dim'] for r in out['report'][key])}"
                for key in KEYS
            )
            print(f"{name}, {label}: {seconds:.1f} s; kept {kept}", flush=True)
            print("  H_eff =", out["heff"], sep="\n")
            print("  eigenvalues =", out["eigenvalues"])
            print("  refusals =", out["refusals"] or "none")


if __name__ == "__main__":
    main()
