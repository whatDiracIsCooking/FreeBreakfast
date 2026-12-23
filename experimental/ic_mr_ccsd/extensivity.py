#!/usr/bin/env python3
"""Size consistency: E(pair) - E(A) - E(B) with the plain doubles and with
the generalised-normal-ordered ones (`metric.basis`'s `gno`).

**The two schemes are one.** The shifted double is tau_d + sum_s tau_s G_sd,
s its partner single's labels at the same external orbitals
(`metric.gno_shift`), and nothing else. So with every single in the space

    sum_s t_s tau_s + sum_d t_d (tau_d + sum_s tau_s G_sd)
        = sum_s (t_s + sum_d G_sd t_d) tau_s + sum_d t_d tau_d,

an invertible change of the raw amplitudes of the same T, an identity of
operators: e^T, Hbar and its commutator series cut at any order are the
same on every state, |0> or not. The sequential scheme then picks the same
operators too. Its doubles are orthogonal to the singles, so with every
single kept (S11^+ S11 = 1) the shift drops out:

    S22~ = S22 - S21 S11^+ S12    is unchanged by S12 -> S12 + S11 G,
    -S11^+ (S12 + S11 G) X2 + G X2 = -S11^+ S12 X2.

**What is left to differ is the cut**, in two ways.

- The scale. A double is dropped under eta times the largest eigenvalue of
  its class's S22, before the projection. The plain S22 has the disconnected
  part, gamma_tu gamma_vw <0|tau_s^+ tau_s|0> of Sir and its like, whose
  largest eigenvalue grows with every occupied active orbital, wherever it
  is (by 10 each in Sir). The shifted one has the connected part alone,
  which a far fragment does not raise once there are two. Either also rises
  where the pair has two core or two virtual orbitals and a part one.
- A dropped single, of an active natural orbital nearly empty or nearly
  full: X then differs by the part of G X2 along it. With a far spectator
  pair the plain double has that single times gamma_tu left in it, which no
  projection takes off.

**Either scheme is size-consistent where every single is kept and the cut
keeps the same functions in the pair as in its parts.**
For |0> = |0_A 0_B> and H = H_A + H_B, T = T_A + T_B solves every equation:
Hbar is Hbar_A + Hbar_B at any order, and a function that excites both
fragments is orthogonal to that sum on |0> when each factor is orthogonal to
its fragment's |0>. The projection off the singles leaves a spectator pair
as E_tu - gamma_tu, which is. S22~ has no element between the pairs of A and
those of B, so no kept operator is a mixture of a fragment's own and others.
The shifted doubles need no single for this, and with an absolute cut a
fragment keeps the same functions alone and in a pair: exact at any eta.

Run as a script it writes `results/extensivity/<pair>.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy
import solve
import states
from space import Strings

RESULTS = pathlib.Path(__file__).resolve().parent / "results" / "extensivity"
# Name to the parts; `lih_h2_far` is `states.py`'s, at 100 angstrom, and the
# others `noninteracting`.
PAIRS = {
    "lih_h2_far": states.FRAGMENTS["lih_h2_far"],
    "heh2+heh2": ("heh2_sto3g_cas22",) * 2,
    "heh2+heh2+heh2": ("heh2_sto3g_cas22",) * 3,
    "h2+h2": ("h2_str_631gss_cas22",) * 2,
    "heh2+h2": ("heh2_sto3g_cas22", "h2_str_631gss_cas22"),
}
# The absolute cut is eta times this, the singles' largest eigenvalue at a
# doubly occupied orbital.
SCALE = 2.0
SCHEMES = {
    "plain": {},
    "gno": {"gno": True},
    "plain, absolute": {"scale": SCALE},
    "gno, absolute": {"gno": True, "scale": SCALE},
}
ORDERS = {"1": 1, "2": 2, "exact": None}
ETAS = (1e-6, 1e-3, 1e-2, 1e-1)


def noninteracting(first: dict, second: dict) -> dict:
    """The case of two others at an infinite distance: every integral
    between them zero, both active spaces in one, the CI vector the
    product's. It has what a solve reads (`h`, `g`, `ci`, `e_const`, the
    counts), and e_ref and e_fci as the sums."""
    a, b = first, second
    counts = {k: a[k] + b[k] for k in ("nc", "na", "nv")}
    m = sum(counts.values())
    places = []
    for own, start in ((a, (0, 0, 0)), (b, (a["nc"], a["na"], a["nv"]))):
        at, base = [], 0
        for k, first_of in zip(("nc", "na", "nv"), start, strict=True):
            at += range(base + first_of, base + first_of + own[k])
            base += counts[k]
        places.append(numpy.array(at, dtype=int))
    h, g = numpy.zeros((m, m)), numpy.zeros((m,) * 4)
    for own, at in zip((a, b), places, strict=True):
        h[numpy.ix_(at, at)] = own["h"]
        g[numpy.ix_(at, at, at, at)] = own["g"]
    out = counts | {
        "name": f"{a['name']}+{b['name']}",
        "nfrozen": 0,
        "nelec": tuple(x + y for x, y in zip(a["nelec"], b["nelec"], strict=True)),
        "h": h,
        "g": g,
    }
    out |= {k: a[k] + b[k] for k in ("e_const", "e_ref", "e_fci")}
    return out | {"ci": _product(a, b)}


def _product(a: dict, b: dict) -> numpy.ndarray:
    """The two active vectors' product, a's orbitals the lower; its overall
    sign is not kept."""
    na = a["na"] + b["na"]
    rows = []
    for spin in (0, 1):
        ours, theirs = (Strings(0, x["na"], 0, x["nelec"][spin]) for x in (a, b))
        whole = Strings(0, na, 0, a["nelec"][spin] + b["nelec"][spin])
        at = [
            [whole.index[s | t << a["na"]] for t in theirs.strings]
            for s in ours.strings
        ]
        rows.append((numpy.array(at), whole.n))
    (up, size_up), (down, size_down) = rows
    out = numpy.zeros((size_up, size_down))
    value = numpy.einsum("ij,kl->ikjl", a["ci"], b["ci"])
    out[up[:, :, None, None], down[None, None, :, :]] = value
    return out


def pair(name: str) -> tuple[dict, list]:
    """The whole's case and its parts'."""
    parts = [states.load(x) for x in PAIRS[name]]
    if name in states.CASES:
        return states.load(name), parts
    whole = parts[0]
    for other in parts[1:]:
        whole = noninteracting(whole, other)
    return whole, parts


def measure(name: str, order: str, scheme: str, eta: float) -> dict:
    """The relaxed energies of the whole and of its parts, `error` the
    whole's less theirs, `kept` the operators of each, the whole's first."""
    whole, parts = pair(name)
    done = {}
    for state in (whole, *parts):
        if state["name"] not in done:
            equations = solve.Determinants(state, ORDERS[order], **SCHEMES[scheme])
            done[state["name"]] = solve.icmrccsd(state, eta=eta, equations=equations)
    out = [done[state["name"]] for state in (whole, *parts)]
    return {
        "order": order,
        "scheme": scheme,
        "eta": eta,
        "converged": all(x["converged"] for x in out),
        "energies": [round(x["energy"], 11) for x in out],
        "error": float(f"{out[0]['energy'] - sum(x['energy'] for x in out[1:]):.1e}"),
        "kept": [sum(x["kept"].values()) for x in out],
    }


def cases(name: str) -> list:
    """What is run on a pair: both forms at every order at the default eta,
    and every scheme at the exact order at each eta."""
    first = [(o, s, ETAS[0]) for o in ORDERS for s in ("plain", "gno")]
    return first + [
        x for x in (("exact", s, e) for e in ETAS for s in SCHEMES) if x not in first
    ]


def load(name: str) -> list:
    """The committed rows of a pair."""
    return json.loads((RESULTS / f"{name}.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=PAIRS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else PAIRS:
        rows = []
        for case in cases(name):
            start = time.perf_counter()
            row = measure(name, *case)
            rows.append(row)
            print(
                f"{name:15} {row['order']:5} {row['scheme']:15} {row['eta']:.0e} "
                f"error {row['error']:9.1e} kept {row['kept']} converged "
                f"{row['converged']} {time.perf_counter() - start:.1f} s",
                flush=True,
            )
        body = ",\n".join(json.dumps(row) for row in rows)
        (RESULTS / f"{name}.json").write_text(f"[\n{body}\n]\n")


if __name__ == "__main__":
    main()
