#!/usr/bin/env python3
"""`dyall_dm3.py`'s off-root Dyall blocks (Srs, Sij, Sir) against the oracle.

One run, on a seeded random active Hamiltonian (`oracle.random_case`: 4
orbitals, 4 electrons, two singlet roots) and on `h6_631g_sa2`'s roots:

- K^(M,M') equals `oracle.pair_blocks`' K for every ordered pair, so both
  orders of each pair, to 1e-10;
- K^(M,M') + E_M' S^(M,M') equals the transpose of K^(M',M) + E_M S^(M',M)
  to 1e-10, with S from `pc_metrics` over the pair's transition RDMs
  (overlap 0 off the root) and E the roots' active energies
  (`oracle.active_energies`): the Hermiticity of A, which needs no oracle;
- on a root, the builder returns `pc_dyall`'s matrix to 1e-12.

It prints the largest off-root |K| so that a match is not zero against
zero.

Run from the repository root, on the host:

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_dyall_dm3.py
"""

from __future__ import annotations

import itertools
import time

import dyall_dm3
import numpy
import oracle
import states

ref = oracle.ref
BARS = {"K vs oracle": 1e-10, "A Hermiticity": 1e-10, "K vs pc_dyall on root": 1e-12}


def check(case) -> tuple[dict, float]:
    """Every bar's largest miss over the three classes and every pair, and
    the largest off-root |K|."""
    blk = case.state.blocks
    n = len(case.state.ci)
    energies = oracle.active_energies(case)
    worst = dict.fromkeys(BARS, 0.0)
    size = 0.0
    pairs = list(itertools.product(range(n), repeat=2))
    k = {
        p: dyall_dm3.dyall_blocks(blk, case.rdms[p], float(p[0] == p[1])) for p in pairs
    }
    s = {p: ref.pc_metrics(blk, case.rdms[p], float(p[0] == p[1])) for p in pairs}
    for key in dyall_dm3.KEYS:
        for i, j in pairs:
            got = k[i, j][key]
            want = oracle.pair_blocks(case, key, i, j).k
            worst["K vs oracle"] = max(
                worst["K vs oracle"], numpy.abs(got - want).max()
            )
            a_ij = got + energies[j] * s[i, j][key][0]
            a_ji = k[j, i][key] + energies[i] * s[j, i][key][0]
            worst["A Hermiticity"] = max(
                worst["A Hermiticity"], numpy.abs(a_ij - a_ji.T).max()
            )
            if i == j:
                root = ref.pc_dyall(blk, case.rdms[i, i])[key]
                worst["K vs pc_dyall on root"] = max(
                    worst["K vs pc_dyall on root"], numpy.abs(got - root).max()
                )
            else:
                size = max(size, float(numpy.abs(got).max()))
    return {x: float(v) for x, v in worst.items()}, size


def main() -> None:
    failed = []
    for make in (oracle.random_case, lambda: states.load("h6_631g_sa2")):
        start = time.perf_counter()
        case = make()
        worst, size = check(case)
        seconds = time.perf_counter() - start
        name = case.state.name
        print(
            f"{name}: {len(case.state.ci)} roots, CAS({sum(case.state.casci.nelecas)},"
            f"{case.state.casci.ncas}), {seconds:.1f} s; largest off-root |K| "
            f"{size:.2f}"
        )
        for label, value in worst.items():
            bar = BARS[label]
            verdict = "ok" if value < bar else "FAIL"
            print(f"  {label:24s} {value:.1e}  (bar {bar:.0e}) {verdict}")
            if not value < bar:
                failed.append((name, label, value))
    if failed:
        raise SystemExit(f"over a bar: {failed}")
    print("every bar met")


if __name__ == "__main__":
    main()
