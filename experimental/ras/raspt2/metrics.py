#!/usr/bin/env python3
"""The classes' metrics and right-hand sides from RDMs at a RAS reference
(#5479): the RDM-level half of the embedding argument.

`fb_mcscf::caspt2` takes each class's metric S and right-hand side
b_t = <Omega_t|H|0> from PC-NEVPT2's RDM expressions (docs/caspt2.md, "The
classes"). Here those expressions are evaluated at a RAS reference with
the RDMs of `rdm.py` (block order, `reach = 1`, exact there for dm1 to
dm3) and set beside the oracle's explicit blocks, `caspt2_reference.oracle`
called on the embedded vector (`oracle.py`): its `s_raw` and `v_raw`, over
the raw functions E_pq E_rs|0> of `caspt2_reference.CLASSES` in its label
order.

**What is imported.** S, S1 and the per-tuple slab rows are
`tools/emit/qd_nevpt2_reference.py`'s `pc_metrics` and `pc_tuples`, and
b_t = S x_t + S1 h1_t its `pc_y` at U = 1; none is rewritten. Their RDMs
are docs/caspt2.md's generator products, dm1[p, q] = <E_pq> (qd_nevpt2
transposes `make_dm123`'s dm1 into that order before it calls them), so
`rdm.py`'s dicts go in as they stand; at a transition (bra I, ket J) they
are <I|E_pq ...|J> and the overlap is <I|J> = 0.

**Written here once**, the two conversions:

- `integrals(state)`: the slab blocks `pc_tuples` reads, under
  `qd_nevpt2_reference.integral_blocks`' names, from the state's h and
  fitted B rather than a PySCF CASCI object (h1eff = h + sum_i [2 (pq|ii)
  - (pi|iq)], the core's field);
- `raw_metric` and `raw_rhs`: PC's per-tuple S and b in the oracle's raw
  labels. At a tuple of distinct externals the oracle's direct block is
  S_d = c S (c = 2 for Sijr and Srsi, 4 for Sijrs' constant, 1 for the
  rest) and a like pair's exchange block S_x (-S for Sijr and Srsi, S P
  for Srs and Sij, P the swap of the two active labels, -2 for Sijrs;
  `fb_mcscf::caspt2::classes`, "The ± coordinates"); Sr's and Si's oracle
  (t, u, v) is PC's (u, t, v), every other class's labels PC's own
  (`caspt2_fixture.rs`'s `relabel`). The raw right-hand side is S_raw
  times H|0>'s coefficients: Sijr's and Srsi's 2 b_t - b_t', t' the
  exchange partner; Srs's and Sij's b_t' (PC's tuple (r, s) is the
  oracle's (s, r); the raw labels count each function twice, PC's weight
  1/2); Sijrs's 4 (ri|sj) - 2 (si|rj) times
  the overlap; the unpaired classes' b_t relabelled.

**The kept count** (the uncoupled, SC-free check a metric alone allows):
each class's metric from RDMs cut by the oracle's own rule,
`caspt2_reference.kept_basis` over each connected block (`blockwise`), set
beside the oracle's kept count.

**Not here, by decision** (the issue's scope): the Fock blocks A and the
couplings from RDMs. No host implementation of them exists, and writing
one would be writing the tree's class formulas twice; the port tests the
device code against the oracle at an embedded RAS vector.

`case(name)` runs one state and writes `results/metrics/<case>.json`: per
class the largest miss of S and of b relative to the oracle's largest
element, both kept counts, and for a state average the transition
right-hand sides <Omega_t(I)|H|J> (from `trans_rdms`) against the
oracle's Phi_I^T H|J> (`others`), both orders.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.metrics [--only <case>]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy
from scipy import sparse

from raspt2 import oracle, rdm, states

caspt2 = states.caspt2
import qd_nevpt2_reference as qd  # noqa: E402  (tools/emit, on the path states sets)

RESULTS = states.HERE / "results" / "metrics"
# The cases the issue's bars name: the state-specific root, the doublet,
# the RASCI and the seeded random vector; and the state average, whose
# transition right-hand sides are checked both orders.
CASES = (
    "nh3_str2_631g_ras121",
    "nh3_cation_631g_ras112",
    "h2o_631g_ras222",
    "nh3_str2_631g_ras121_random",
    "nh3_str2_631g_ras121_sa2",
)
# dm1 to dm3 are exact at limits + 1 (rdm.py, "reach").
REACH = 1
# A transition block whose largest is at or under this fraction of the
# pair's largest is a zero by the roots' orthogonality (Sijrs's), its miss
# taken relative to the pair's largest.
ZERO_BLOCK = 1e-12


def integrals(state: dict) -> dict:
    """The integral blocks `pc_metrics` and `pc_tuples` read, under
    `qd_nevpt2_reference.integral_blocks`' names, from the state's h and
    fitted B: ppaa (pq|tu), papa (pt|qu), pacv (pt|ia), cvcv (ia|jb), h1eff
    the core's field on h."""
    nc, na = state["ncore"], state["nact"]
    nmo = state["h"].shape[0]
    c, a, v = slice(0, nc), slice(nc, nc + na), slice(nc + na, nmo)
    b = state["b"]
    g = numpy.einsum("Qpq,Qrs->pqrs", b, b, optimize=True)
    h1eff = (
        state["h"]
        + 2.0 * numpy.einsum("pqii->pq", g[:, :, c, c])
        - numpy.einsum("piiq->pq", g[:, c, c, :])
    )
    ppaa, papa = g[:, :, a, a], g[:, a, :, a]
    pacv, cvcv = g[:, a, c, v], g[c, v, c, v]
    h2e_v_sr = ppaa[v, a].transpose(0, 2, 1, 3)
    e = numpy.diag(state["fock"])
    return {
        "h1e": h1eff[a, a],
        "e_core": e[c].copy(),
        "e_virt": e[v].copy(),
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
        "_h2e_v_Sr": h2e_v_sr,
        "_h2e_v_Si": ppaa[a, c].transpose(0, 2, 1, 3),
        "_cvcv": cvcv,
        "_h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
        "_h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
        "_h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
        "_h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
        "_h2e_v1_Sir": ppaa[v, c].transpose(0, 2, 1, 3),
        "_h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
    }


def dms(state: dict, bra: int, ket: int) -> dict:
    """dm1, dm2, dm3 between roots `bra` and `ket` of the state, by
    `rdm.Space.trans_rdms` over its block-order vectors at REACH."""
    space = rdm.Space.of(state)
    cis = state["cis_ras"]
    return space.trans_rdms(cis[bra], cis[ket], REACH)


def _relabelled(s: numpy.ndarray, n: int) -> numpy.ndarray:
    """Sr's and Si's PC S (p, q, r) x (a, b, c) over the oracle's (t, u, v)
    = PC's (u, t, v)."""
    return s.reshape((n,) * 6).transpose(1, 0, 2, 4, 3, 5).reshape(n**3, n**3)


def _paired(eye_like, eye_other, sd, sx) -> numpy.ndarray:
    """A paired class's raw metric over labels (like, like, other, active),
    Sijr's (i, j, r, t) and Srsi's (r, s, i, t): the direct block `sd`
    where both like labels agree, the exchange block `sx` where they are
    swapped, each over the active label."""
    direct = numpy.einsum("iI,jJ,rR,tT->ijrtIJRT", eye_like, eye_like, eye_other, sd)
    swap = numpy.einsum("iJ,jI,rR,tT->ijrtIJRT", eye_like, eye_like, eye_other, sx)
    out = direct + swap
    d = int(numpy.sqrt(out.size))
    return out.reshape(d, d)


def raw_metric(
    name: str, s: numpy.ndarray, dims: dict, overlap: float
) -> numpy.ndarray:
    """A class's metric in the oracle's raw labels (`caspt2.label_shape`,
    row-major) from PC's per-tuple S (`pc_metrics`' first; Sijrs's the
    overlap)."""
    nc, na, nv = dims["c"], dims["a"], dims["v"]
    ic, iv = numpy.eye(nc), numpy.eye(nv)
    if name == "Sr":
        return numpy.kron(iv, _relabelled(s, na))
    if name == "Si":
        return numpy.kron(ic, _relabelled(s, na))
    if name == "Sir":
        return numpy.kron(numpy.eye(nc * nv), s)
    if name == "Sijr":
        return _paired(ic, iv, 2.0 * s, -s)
    if name == "Srsi":
        return _paired(iv, ic, 2.0 * s, -s)
    if name in ("Srs", "Sij"):
        eye = iv if name == "Srs" else ic
        s4 = s.reshape((na,) * 4)
        direct = numpy.einsum("rR,sS,tuTU->rstuRSTU", eye, eye, s4)
        swap = numpy.einsum("rS,sR,tuUT->rstuRSTU", eye, eye, s4)
        d = (eye.shape[0] * na) ** 2
        return (direct + swap).reshape(d, d)
    if name == "Sijrs":
        same = numpy.einsum("iI,jJ,rR,sS->ijrsIJRS", ic, ic, iv, iv)
        both = numpy.einsum("iJ,jI,rS,sR->ijrsIJRS", ic, ic, iv, iv)
        like = numpy.einsum("iI,jJ,rS,sR->ijrsIJRS", ic, ic, iv, iv)
        core = numpy.einsum("iJ,jI,rR,sS->ijrsIJRS", ic, ic, iv, iv)
        d = (nc * nv) ** 2
        return (overlap * (4.0 * (same + both) - 2.0 * (like + core))).reshape(d, d)
    raise ValueError(name)


def raw_rhs(name: str, b: numpy.ndarray, dims: dict) -> numpy.ndarray:
    """A class's right-hand side in the oracle's raw labels, flattened
    row-major, from PC's per-tuple b (tuples in `pc_tuples`' order, rows
    over its basis); Sijrs's `b` is its raw label array already."""
    nc, na, nv = dims["c"], dims["a"], dims["v"]
    if name == "Sr":
        return b.reshape(nv, na, na, na).transpose(0, 2, 1, 3).ravel()
    if name == "Si":
        return b.reshape(nc, na, na, na).transpose(0, 2, 1, 3).ravel()
    if name == "Sir":
        return b.reshape(nv, nc, 2, na, na).transpose(1, 0, 2, 3, 4).ravel()
    if name == "Sijr":
        x = b.reshape(nv, nc, nc, na)  # (r, j, i, t)
        return (2.0 * x - x.transpose(0, 2, 1, 3)).transpose(2, 1, 0, 3).ravel()
    if name == "Srsi":
        x = b.reshape(nv, nv, nc, na)  # (r, s, i, t)
        return (2.0 * x - x.transpose(1, 0, 2, 3)).ravel()
    if name in ("Srs", "Sij"):
        m = nv if name == "Srs" else nc
        # PC's tuple (r, s) is the oracle's (s, r): b_t' at t.
        return b.reshape(m, m, na, na).transpose(1, 0, 2, 3).ravel()
    if name == "Sijrs":
        return b.ravel()
    raise ValueError(name)


def classes(state: dict, d: dict, overlap: float, blk: dict | None = None) -> dict:
    """Every class's raw metric and raw right-hand side over the RDMs `d`
    of one pair (bra, ket) and their overlap: {"metric": {name: S},
    "rhs": {name: b}}, the oracle's raw labels."""
    blk = integrals(state) if blk is None else blk
    nmo = state["h"].shape[0]
    dims = {"c": state["ncore"], "a": state["nact"]}
    dims["v"] = nmo - dims["c"] - dims["a"]
    pc = qd.pc_metrics(blk, d, overlap)
    tuples = qd.pc_tuples(blk)
    out = {"metric": {}, "rhs": {}}
    for name in caspt2.CLASSES:
        if name == "Sijrs":
            g = blk["_cvcv"]  # (i, r, j, s) = (ri|sj)
            direct = g.transpose(0, 2, 1, 3)  # (i, j, r, s)
            b = overlap * (4.0 * direct - 2.0 * direct.transpose(0, 1, 3, 2))
            out["metric"][name] = raw_metric(name, None, dims, overlap)
            out["rhs"][name] = raw_rhs(name, b, dims)
            continue
        s, s1 = pc[name]
        x, h1, _, _ = tuples[name]
        b = qd.pc_y(x, h1, s, s1, numpy.eye(s.shape[0]))
        out["metric"][name] = raw_metric(name, s, dims, overlap)
        out["rhs"][name] = raw_rhs(name, b, dims)
    return out


def kept(s: numpy.ndarray) -> int:
    """The kept count of a raw metric by the oracle's rule: each connected
    block cut at PC-NEVPT2's floor (`caspt2_reference.kept_basis`)."""
    if s.shape[0] == 0:
        return 0
    x, _ = caspt2.blockwise(
        sparse.csr_matrix(s), lambda blk: (caspt2.kept_basis(blk), numpy.zeros(0))
    )
    return int(x.shape[1])


def relative(x: numpy.ndarray, y: numpy.ndarray) -> float:
    """|x - y|'s largest over y's largest magnitude (0 where y is 0)."""
    top = float(numpy.abs(y).max(initial=0.0))
    worst = float(numpy.abs(x - y).max(initial=0.0))
    return worst / top if top > 0.0 else worst


def compare(mine: dict, result: dict) -> dict:
    """Per class, S's and b's miss against the oracle's s_raw and v_raw
    blocks relative to their largest, and both kept counts."""
    out = {}
    for name, part in result["slices"].items():
        s_oracle = result["s_raw"][part, part].toarray()
        v_oracle = result["v_raw"][part]
        out[name] = {
            "functions": int(part.stop - part.start),
            "metric": relative(mine["metric"][name], s_oracle),
            "rhs": relative(mine["rhs"][name], v_oracle),
            "metric_largest": float(numpy.abs(s_oracle).max(initial=0.0)),
            "rhs_largest": float(numpy.abs(v_oracle).max(initial=0.0)),
            "kept": kept(mine["metric"][name]),
            "oracle_kept": result["solutions"]["none"]["kept"][name],
        }
    return out


def transition(state: dict, result: dict, bra: int, ket: int, blk: dict) -> dict:
    """Per class, the transition right-hand side <Omega_t(bra)|H|ket> from
    the transition RDMs (bra, ket) at overlap 0 against the oracle's
    Phi_bra^T H|ket> (`result` the pass on root `bra` with `others` the
    ket), relative to the block's largest; a block the roots' orthogonality
    zeroes (Sijrs's, <I|J> times integrals: round-off in the oracle, at or
    under ZERO_BLOCK of the pair's largest) relative to the pair's largest
    over every class instead, `scale` saying which."""
    mine = classes(state, dms(state, bra, ket), 0.0, blk)
    phi_h = result["others"][0]["phi_h"]
    pair = float(numpy.abs(phi_h).max())
    out = {}
    for name, part in result["slices"].items():
        own = float(numpy.abs(phi_h[part]).max(initial=0.0))
        scale = "own" if own > ZERO_BLOCK * pair else "pair"
        worst = float(numpy.abs(mine["rhs"][name] - phi_h[part]).max(initial=0.0))
        out[name] = {
            "rhs": worst / (own if scale == "own" else pair),
            "rhs_largest": own,
            "scale": scale,
        }
    return out


def planted(state: dict, result: dict, blk: dict) -> dict:
    """The negatives the checks must see, on root 0: Sr's metric without
    the (t, u) relabel, and every class's S and b from RDMs at reach 0
    (the space itself, which drops what E_pq leaves it by), each class's
    miss against the oracle's."""
    d = dms(state, 0, 0)
    s, _ = qd.pc_metrics(blk, d, 1.0)["Sr"]
    nv = state["h"].shape[0] - state["ncore"] - state["nact"]
    part = result["slices"]["Sr"]
    out = {
        "Sr_unrelabelled": relative(
            numpy.kron(numpy.eye(nv), s), result["s_raw"][part, part].toarray()
        )
    }
    space = rdm.Space.of(state)
    c = state["cis_ras"][0]
    short = compare(classes(state, space.trans_rdms(c, c, 0), 1.0, blk), result)
    out["reach0_metric"] = {k: v["metric"] for k, v in short.items()}
    out["reach0_rhs"] = {k: v["rhs"] for k, v in short.items()}
    return out


def passes(state: dict) -> list:
    """The oracle passes a state needs: each root's, with the other root
    as `others` for a pair."""
    d = oracle.average_density(state)
    nroots = len(state["cis"])
    out = []
    for root in range(nroots):
        root_state = dict(state, ci=state["cis"][root])
        others = tuple(state["cis"][k] for k in range(nroots) if k != root)
        out.append(oracle.oracle(root_state, "whole", fock_density=d, others=others))
    return out


def case(name: str) -> dict:
    """One state: its roots' metrics and right-hand sides against the
    oracle's, and for a pair the transitions both orders; the dict
    `results/metrics/<name>.json` holds."""
    state = states.load(name)
    blk = integrals(state)
    out = {"case": name, "kind": state["kind"], "reach": REACH, "roots": []}
    start = time.perf_counter()
    results = passes(state)
    out["oracle_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    for root, result in enumerate(results):
        mine = classes(state, dms(state, root, root), 1.0, blk)
        out["roots"].append(compare(mine, result))
    out["planted"] = planted(state, results[0], blk)
    if len(results) == 2:
        out["transitions"] = {
            "0<-1": transition(state, results[0], 0, 1, blk),
            "1<-0": transition(state, results[1], 1, 0, blk),
        }
    out["rdm_seconds"] = time.perf_counter() - start
    return out


def largest(out: dict) -> dict:
    """A case's largest misses over its roots and classes."""
    roots = out["roots"]
    worst = {
        "metric": max(c["metric"] for r in roots for c in r.values()),
        "rhs": max(c["rhs"] for r in roots for c in r.values()),
        "kept_equal": all(
            c["kept"] == c["oracle_kept"] for r in roots for c in r.values()
        ),
    }
    if "transitions" in out:
        worst["transition_rhs"] = max(
            c["rhs"] for t in out["transitions"].values() for c in t.values()
        )
    return worst


def write(out: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{out['case']}.json"
    path.write_text(
        json.dumps(out | {"largest": largest(out)}, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    for name in [args.only] if args.only else list(CASES):
        out = case(name)
        write(out)
        print(
            f"{name}: {largest(out)} (oracle {out['oracle_seconds']:.0f} s)", flush=True
        )


if __name__ == "__main__":
    main()
