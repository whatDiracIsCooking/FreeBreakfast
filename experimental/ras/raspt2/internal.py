#!/usr/bin/env python3
"""The internal space of a RAS reference, and what omitting it costs.

For a CAS reference every excitation within the active space stays in the
CAS sector and belongs to P0 + P_K. For a RAS reference E_tu|0> and
E_tu E_vw|0> have components in the CAS sector outside the RAS space,
P_I = P_CAS - P_RAS, the **internal space**, and so has H|0>. The note's
RASPT2 (`note/raspt2.md`, "The definition") omits it. This measures it, on
`states.py`'s states and both of `oracle.py`'s active Focks, in two spans:

- `"uncontracted"`: every determinant of the CAS sector outside the RAS
  space;
- `"contracted"`: the span of (1 - P_RAS) E_tu|0> and
  (1 - P_RAS) E_tu E_vw|0> (t, u, v, w active), its metric cut as the
  oracle cuts a class's (`caspt2_reference.kept_basis`, block by block).

Everything is in the oracle's own determinants (`caspt2_reference.Space`,
at most two core holes and two virtual electrons), so the eight classes'
functions, F and H are the ones `oracle.oracle` builds: `sector(state)`
lays out |0>, H|0> (`caspt2_reference.apply_h`), the class functions in the
oracle's order (`caspt2_reference.functions`) and the internal space, once
a state; `evaluate(state, active_fock)` takes one oracle pass at that Fock
(its S, H0, V and E0) and adds the internal space to it:

- H0 = P F P on the internal space, its denominators (the eigenvalues of
  F - E0 there) and its uncoupled second-order energy -sum v^2 / d;
- the coupling block <Phi_P|F|I> between the eight classes and the
  internal space (through f_it, f_ta and f_ia; F on the internal space
  leaves the CAS sector only by a core hole or an occupied virtual), its
  largest element per class in the kept bases;
- the coupled total over the extended space (the eight classes plus the
  internal space, the couplings included), against the omitted total (the
  eight classes alone), and with the coupling block zeroed.

`evaluate` returns the omitted and the included totals per span, which is
what `outside.py` (#5482) reads on its own references. `case(name)` runs one
state through both Focks and writes `results/internal/<case>.json`.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.internal [--only <case>]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy
from pyscf import fci
from scipy import sparse

from raspt2 import oracle, states

caspt2 = oracle.caspt2

RESULTS = states.HERE / "results" / "internal"
SPANS = ("uncontracted", "contracted")
# A denominator under this (hartree) counts as an intruder.
INTRUDER = 0.05


def _flat_of(c, n: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A sparse state's (flat index, value) pairs (`caspt2_reference.flat`),
    stored zeros dropped."""
    idx, val = caspt2.flat(c, n)
    keep = val != 0.0
    return idx[keep], val[keep]


def _gather(c, rows: numpy.ndarray, cols: numpy.ndarray) -> numpy.ndarray:
    """A sparse state's values at the (alpha, beta) pairs `rows`, `cols`."""
    if rows.size == 0:
        return numpy.zeros(0)
    return numpy.asarray(sparse.csr_matrix(c)[rows, cols]).ravel()


def _sector_map(space, nc: int, na: int, nelec) -> numpy.ndarray:
    """Each element of the `direct_spin1` full layout (n_alpha strings,
    n_beta strings, flattened) as its flat index in `space` (alpha * n +
    beta), the correlated core doubly occupied: a bijection onto the CAS
    sector."""
    core = (1 << nc) - 1
    act_a, act_b = (
        numpy.array(
            [
                spin.index[core | (int(x) << nc)]
                for x in fci.cistring.make_strings(range(na), k)
            ]
        )
        for spin, k in zip((space.alpha, space.beta), nelec, strict=True)
    )
    return (act_a[:, None] * space.n + act_b[None, :]).ravel()


def _restricted(rows_all: numpy.ndarray, idx: numpy.ndarray, val: numpy.ndarray):
    """The pairs of (idx, val) on `rows_all`, as positions in it."""
    if rows_all.size == 0:
        return numpy.zeros(0, dtype=int), numpy.zeros(0)
    pos = numpy.minimum(numpy.searchsorted(rows_all, idx), rows_all.size - 1)
    keep = rows_all[pos] == idx
    return pos[keep], val[keep]


def _columns(rows_all: numpy.ndarray, cols) -> sparse.csc_matrix:
    """Flat vectors as the columns of a sparse matrix over `rows_all`."""
    r, c, v = [numpy.zeros(0, dtype=int)], [numpy.zeros(0, dtype=int)], [numpy.zeros(0)]
    for k, (idx, val) in enumerate(cols):
        pos, kept = _restricted(rows_all, idx, val)
        r.append(pos)
        c.append(numpy.full(pos.size, k))
        v.append(kept)
    return sparse.csc_matrix(
        (numpy.concatenate(v), (numpy.concatenate(r), numpy.concatenate(c))),
        shape=(rows_all.size, len(cols)),
    )


def sector(state: dict) -> dict:
    """The Fock-independent half, once a state: the oracle's determinant
    space, |0>, H|0>, the eight classes' functions (the oracle's order,
    projected off the CAS sector as it projects them), the internal
    determinants (the CAS sector outside the RAS space, in `direct_spin1`'s
    full-layout order), the contracted functions over them, and the checks
    that need no Fock."""
    nc_all, na, nf = state["ncore"], state["nact"], state["nfrozen"]
    h, b = state["h"], state["b"]
    nmo = h.shape[0]
    nc, nv, m = nc_all - nf, nmo - nc_all - na, nmo - nf
    nelec = tuple(state["nelecas"])
    space = caspt2.Space(nc, na, nv, nelec)
    n = space.n
    c0 = caspt2.embed(space, state["ci"], nc, na, nelec)

    # H over the correlated orbitals, the frozen ones as a field (the
    # oracle's heff, h' and g).
    fz, corr = slice(0, nf), slice(nf, nmo)
    heff = h + (
        2 * numpy.einsum("Qpq,Qkk->pq", b, b[:, fz, fz])
        - numpy.einsum("Qpk,Qkq->pq", b[:, :, fz], b[:, fz, :])
    )
    bc = b[:, corr, corr]
    g = numpy.einsum("Qpq,Qrs->pqrs", bc, bc, optimize=True)
    hprime = heff[corr, corr] - 0.5 * numpy.einsum("prrq->pq", g)
    singles, hc0 = caspt2.apply_h(space, c0, hprime, g)

    # The CAS sector, the RAS space in it, and the internal determinants.
    cas_flat = _sector_map(space, nc, na, nelec)
    outside = numpy.ones(cas_flat.size, dtype=bool)
    outside[state["elements"]] = False
    internal = cas_flat[outside]
    ras_flat = numpy.sort(cas_flat[state["elements"]])
    in_rows, in_cols = internal // n, internal % n
    cas_sorted = numpy.sort(cas_flat)

    # The class functions, the oracle's (`caspt2_reference.oracle`'s loop).
    ranges = {"c": range(nc), "a": range(nc, nc + na), "v": range(nc + na, m)}
    phis = []
    for name in caspt2.CLASSES:
        for label, (op_out, op_in) in caspt2.functions(name, ranges):
            (p, q), (r, s) = [(label[x], label[y]) for x, y in (op_out, op_in)]
            idx, val = _flat_of(space.apply(p, q, singles[(r, s)]), n)
            off = ~numpy.isin(idx, cas_sorted)
            phis.append((idx[off], val[off]))
    rows_all = numpy.unique(
        numpy.concatenate([i for i, _ in phis] + [numpy.zeros(0, int)])
    )
    phi_m = _columns(rows_all, phis)

    # The contracted functions: (1 - P_RAS) E_tu|0> and
    # (1 - P_RAS) E_tu E_vw|0>, over the whole determinant space first.
    act = range(nc, nc + na)
    raw = [singles[(t, u)] for t in act for u in act]
    raw += [
        space.apply(t, u, singles[(v, w)])
        for t in act
        for u in act
        for v in act
        for w in act
    ]
    ras_projection, outside_sector, cols = 0.0, 0.0, []
    for x in raw:
        idx, val = _flat_of(x, n)
        on_ras = numpy.isin(idx, ras_flat)
        val = val.copy()
        val[on_ras] = val[on_ras] - val[on_ras]  # (1 - P_RAS): x - P_RAS x
        ras_projection = max(
            ras_projection, float(numpy.abs(val[on_ras]).max(initial=0.0))
        )
        off = ~numpy.isin(idx, cas_sorted)
        outside_sector = max(
            outside_sector, float(numpy.abs(val[off]).max(initial=0.0))
        )
        cols.append(_gather(x, in_rows, in_cols))
    chi = numpy.array(cols).T if internal.size else numpy.zeros((0, len(raw)))
    metric = chi.T @ chi
    if internal.size:
        x_kept, _ = caspt2.blockwise(
            sparse.csr_matrix(metric),
            lambda blk: (caspt2.kept_basis(blk), numpy.zeros(0)),
        )
        q_contracted = chi @ x_kept.toarray()
    else:
        q_contracted = numpy.zeros((0, 0))

    # (1 - P_RAS) P_sector H|0> two ways: H applied to |0> and read on each
    # internal determinant, and H applied to each internal determinant and
    # read on |0> (<0|H|D>).
    v_internal = _gather(hc0, in_rows, in_cols)
    other_order = numpy.zeros(internal.size)
    for k, (ra, rb) in enumerate(zip(in_rows, in_cols, strict=True)):
        d = sparse.csr_matrix(([1.0], ([ra], [rb])), shape=space.shape)
        other_order[k] = float(
            c0.multiply(caspt2.apply_h(space, d, hprime, g)[1]).sum()
        )
    return {
        "space": space,
        "c0": c0,
        "hc0": hc0,
        "nfrozen": nf,
        "corr": corr,
        "phi_m": phi_m,
        "rows_all": rows_all,
        "internal": internal,
        "q": {"uncontracted": numpy.eye(internal.size), "contracted": q_contracted},
        "v_internal": v_internal,
        "checks": {
            "dimension": {
                "cas_sector": int(cas_flat.size),
                "ras": int(state["elements"].size),
                "uncontracted": int(internal.size),
                "contracted": int(q_contracted.shape[1]),
                "contracted_functions": len(raw),
            },
            "contracted_ras_projection": ras_projection,
            "contracted_outside_sector": outside_sector,
            "rhs_norm_squared": float(v_internal @ v_internal),
            "rhs_norm_squared_other_order": float(other_order @ other_order),
            "rhs_other_order_miss": float(
                numpy.abs(v_internal - other_order).max(initial=0.0)
            ),
        },
    }


def _fock_on(space, fc: numpy.ndarray, transpose: bool):
    """F in determinants as (alpha, beta) matrices: F C = f_a C + C f_b^T,
    or its transpose F^T C = f_a^T C + C f_b."""
    f_a, f_b = space.one_body(fc)
    if transpose:
        return lambda c: f_a.T @ c + c @ f_b
    return lambda c: f_a @ c + c @ f_b.T


def _spectrum(a: numpy.ndarray, v: numpy.ndarray) -> dict:
    """A span's H0 - E0 (orthonormal basis), its right-hand side: the
    eigenvectors, the denominators and the uncoupled energy."""
    if a.shape[0] == 0:
        return {"u": numpy.zeros((0, 0)), "d": numpy.zeros(0), "e2": 0.0}
    d, u = numpy.linalg.eigh(0.5 * (a + a.T))
    vt = u.T @ v
    return {"u": u, "d": d, "e2": float(-(vt**2 / d).sum())}


def evaluate(
    state: dict, active_fock: str = "whole", built: dict | None = None
) -> dict:
    """The internal space at one Fock: one `oracle.oracle` pass at
    `active_fock` (the Fock of the roots' average density, as `oracle.case`
    takes it) and the internal space added to it in each span. `built` is
    `sector(state)`, made here when None. Returns "omitted" (the eight
    classes' coupled total, unshifted) and per span "included" (the
    extended space's coupled total) beside the rest of the numbers."""
    built = sector(state) if built is None else built
    result = oracle.oracle(
        state, active_fock, fock_density=oracle.average_density(state)
    )
    f, e0 = result["fock"], result["e0"]
    nf, corr = built["nfrozen"], built["corr"]
    f_frozen = 2.0 * float(numpy.trace(f[:nf, :nf]))
    space, internal = built["space"], built["internal"]
    n = space.n

    # The eight classes as the oracle solves them (its own functions).
    s_raw, slices = result["s_raw"], result["slices"]
    a_raw = (result["h_raw"] - e0 * s_raw).tocsr()
    a_raw.sum_duplicates()
    a_raw.sort_indices()
    basis = caspt2.class_bases(a_raw, s_raw, slices)
    t_all, big = basis["t_all"], basis["big"].tocsr()
    v_classes = t_all.T @ result["v_raw"]
    d_classes = numpy.concatenate(basis["denominators"])
    amp, _ = caspt2.coupled(big, -v_classes, d_classes)
    omitted = float(v_classes @ amp)

    # F on each internal determinant, both orders: F|D> read on the
    # internal space and on the classes' functions, and F^T|D>.
    fc = f[corr, corr]
    apply_f, apply_ft = _fock_on(space, fc, False), _fock_on(space, fc, True)
    in_rows, in_cols = internal // n, internal % n
    f_ii = numpy.zeros((internal.size, internal.size))
    ft_ii = numpy.zeros_like(f_ii)
    c_cols, ct_cols = [], []
    for k, (ra, rb) in enumerate(zip(in_rows, in_cols, strict=True)):
        d = sparse.csr_matrix(([1.0], ([ra], [rb])), shape=space.shape)
        fd, ftd = apply_f(d), apply_ft(d)
        f_ii[:, k] = _gather(fd, in_rows, in_cols)
        ft_ii[:, k] = _gather(ftd, in_rows, in_cols)
        c_cols.append(_flat_of(fd, n))
        ct_cols.append(_flat_of(ftd, n))
    phi_t = built["phi_m"].T.tocsr()
    c_raw = (phi_t @ _columns(built["rows_all"], c_cols)).toarray()
    ct_raw = (phi_t @ _columns(built["rows_all"], ct_cols)).toarray()
    h_ii = f_ii + f_frozen * numpy.eye(internal.size)
    peak = max(
        caspt2.peak(result["h_raw"]),
        float(numpy.abs(h_ii).max(initial=0.0)),
        float(numpy.abs(c_raw).max(initial=0.0)),
    )
    asymmetry = max(
        result["checks"]["h0_symmetry"],
        float(numpy.abs(f_ii - ft_ii.T).max(initial=0.0)),
        float(numpy.abs(c_raw - ct_raw).max(initial=0.0)),
    )
    h_ii = 0.5 * (h_ii + h_ii.T)
    coupling_raw = 0.5 * (c_raw + ct_raw)

    out = {
        "e0": e0,
        "omitted": omitted,
        "omitted_oracle": result["solutions"]["none"]["total"],
        "least_denominator_classes": float(numpy.abs(d_classes).min(initial=numpy.inf)),
        "h0_asymmetry": asymmetry,
        "h0_peak": peak,
        "h0_asymmetry_relative": asymmetry / peak if peak else 0.0,
        "spans": {},
    }
    kept = [b.shape[1] for b in basis["bases"]]
    edges = numpy.cumsum([0, *kept])
    for span in SPANS:
        q = built["q"][span]
        k_i = q.shape[1]
        a_i = q.T @ (h_ii - e0 * numpy.eye(internal.size)) @ q
        v_i = q.T @ built["v_internal"]
        spec = _spectrum(a_i, v_i)
        w = q @ spec["u"]
        d_i = spec["d"]
        entry = {
            "dimension": int(k_i),
            "rhs_norm": float(numpy.linalg.norm(v_i)),
            "e2_internal": spec["e2"],
            "least_denominator": float(numpy.abs(d_i).min()) if k_i else None,
            "intruders": int((numpy.abs(d_i) < INTRUDER).sum()),
        }
        if k_i == 0:
            entry |= {
                "included": omitted,
                "difference": 0.0,
                "zeroed": omitted,
                "zeroed_miss": 0.0,
                "coupling_max": 0.0,
                "coupling_max_by_class": dict.fromkeys(slices, 0.0),
            }
            out["spans"][span] = entry
            continue
        coupling = t_all.T @ (coupling_raw @ w)
        block_i = w.T @ (h_ii - e0 * numpy.eye(internal.size)) @ w
        block_i = 0.5 * (block_i + block_i.T)
        v_ext = numpy.concatenate([v_classes, w.T @ built["v_internal"]])
        diag = numpy.concatenate([d_classes, d_i])
        totals = {}
        for key, cpl in (
            ("included", coupling),
            ("zeroed", numpy.zeros_like(coupling)),
        ):
            ext = sparse.bmat(
                [[big, sparse.csr_matrix(cpl)], [sparse.csr_matrix(cpl.T), block_i]]
            ).tocsr()
            amp, residual = caspt2.coupled(ext, -v_ext, diag)
            totals[key] = float(v_ext @ amp)
            totals[f"{key}_residual"] = residual
        entry |= {
            "included": totals["included"],
            "difference": totals["included"] - omitted,
            "zeroed": totals["zeroed"],
            "zeroed_miss": totals["zeroed"] - (omitted + spec["e2"]),
            "coupled_residual": max(
                totals["included_residual"], totals["zeroed_residual"]
            ),
            "coupling_max": float(numpy.abs(coupling).max(initial=0.0)),
            "coupling_max_by_class": {
                name: float(
                    numpy.abs(coupling[edges[j] : edges[j + 1]]).max(initial=0.0)
                )
                for j, name in enumerate(slices)
            },
        }
        out["spans"][span] = entry
    return out


def case(name: str) -> dict:
    """One state through both Focks; the dict `results/internal/<name>.json`
    holds."""
    state = states.load(name)
    start = time.perf_counter()
    built = sector(state)
    seconds = time.perf_counter() - start
    out = {
        "case": name,
        "kind": state["kind"],
        "ras": state["ras"],
        "max_holes": state["max_holes"],
        "max_electrons": state["max_electrons"],
        "intruder": INTRUDER,
        "sector_seconds": seconds,
        "checks": built["checks"],
        "rhs_norm": float(numpy.linalg.norm(built["v_internal"])),
        "fock": {},
    }
    for active_fock in oracle.ACTIVE_FOCKS:
        start = time.perf_counter()
        entry = evaluate(state, active_fock, built)
        entry["seconds"] = time.perf_counter() - start
        out["fock"][active_fock] = entry
        spans = ", ".join(
            f"{s} {e['included']:.10f} (dim {e['dimension']})"
            for s, e in entry["spans"].items()
        )
        print(
            f"{name} ({active_fock}): omitted {entry['omitted']:.10f}, {spans}, "
            f"in {entry['seconds']:.1f} s",
            flush=True,
        )
    return out


def write(out: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{out['case']}.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(states.ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.CASES)
    args = parser.parse_args()
    for name in [args.only] if args.only else list(states.CASES):
        write(case(name))


if __name__ == "__main__":
    main()
