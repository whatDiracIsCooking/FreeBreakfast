#!/usr/bin/env python3
"""`dyall_low.py`'s Sijr and Srsi blocks against the oracle (`oracle.py`).

One run, on the seeded random active Hamiltonian (`oracle.random_case`,
4 orbitals, 4 electrons, two singlet roots) and on `h6_631g_sa2`'s roots:

- K^(M,M') equals the oracle's for every ordered pair, both orders, to 1e-10;
- K^(M,M') + E_M' S^(M,M') equals the transpose of K^(M',M) + E_M S^(M',M)
  to 1e-10 (S from `pc_metrics` over the pair's RDMs, E the roots' active
  energies), checked over the whole stacked matrix;
- on a root, the builder equals `pc_dyall` to 1e-12.

It also prints, without a bar, the largest off-root |K| (so a match is not
zero against zero) and `make_a3` as coded against the oracle off-root.

Run from the repository root, on the host:

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_dyall_low.py
"""

from __future__ import annotations

import time

import dyall_low
import numpy
import oracle
import states

ref = oracle.ref
BARS = {"K vs oracle": 1e-10, "A Hermitian": 1e-10, "K vs pc_dyall on root": 1e-12}


def check(case) -> tuple[dict, dict]:
    """Every bar's largest miss over the case's pairs, and the unbarred
    figures."""
    blk = case.state.blocks
    n = len(case.state.ci)
    energies = oracle.active_energies(case)
    worst = dict.fromkeys(BARS, 0.0)
    info = {"off-root |K|": 0.0, "A3 as coded vs oracle off root": 0.0}
    for key in dyall_low.KEYS:
        k, s = {}, {}
        for i in range(n):
            for j in range(n):
                on = i == j
                ov = 1.0 if on else 0.0
                d = case.rdms[i, j]
                k[i, j] = dyall_low.dyall_low(blk, d, ov)[key]
                s[i, j] = ref.pc_metrics(blk, d, ov)[key][0]
                want = oracle.pair_blocks(case, key, i, j).k
                miss = numpy.abs(k[i, j] - want).max()
                worst["K vs oracle"] = max(worst["K vs oracle"], miss)
                if on:
                    miss = numpy.abs(k[i, j] - ref.pc_dyall(blk, d)[key]).max()
                    worst["K vs pc_dyall on root"] = max(
                        worst["K vs pc_dyall on root"], miss
                    )
                else:
                    info["off-root |K|"] = max(
                        info["off-root |K|"], numpy.abs(want).max()
                    )
                    if key == "Sijr":
                        h1 = ref.nevpt2.make_hdm1(d["dm1"]) - 2.0 * numpy.eye(
                            d["dm1"].shape[0]
                        )
                        coded = ref.nevpt2.make_a3(
                            blk["h1e"], blk["h2e"], d["dm1"], d["dm2"], h1
                        )
                        info["A3 as coded vs oracle off root"] = max(
                            info["A3 as coded vs oracle off root"],
                            numpy.abs(coded - want).max(),
                        )
        a = numpy.block(
            [[k[i, j] + energies[j] * s[i, j] for j in range(n)] for i in range(n)]
        )
        worst["A Hermitian"] = max(worst["A Hermitian"], numpy.abs(a - a.T).max())
    return worst, info


def main() -> None:
    failed = []
    for make in (oracle.random_case, lambda: states.load("h6_631g_sa2")):
        start = time.perf_counter()
        case = make()
        worst, info = check(case)
        seconds = time.perf_counter() - start
        name = case.state.name
        print(
            f"{name}: {len(case.state.ci)} roots, CAS({sum(case.state.casci.nelecas)},"
            f"{case.state.casci.ncas}), {seconds:.1f} s"
        )
        for label, value in worst.items():
            verdict = "ok" if value < BARS[label] else "FAIL"
            print(f"  {label:32s} {value:.1e}  (bar {BARS[label]:.0e}) {verdict}")
            if not value < BARS[label]:
                failed.append((name, label, value))
        for label, value in info.items():
            print(f"  {label:32s} {value:.1e}  (no bar)")
    if failed:
        raise SystemExit(f"over a bar: {failed}")
    print("every bar met")


if __name__ == "__main__":
    main()
