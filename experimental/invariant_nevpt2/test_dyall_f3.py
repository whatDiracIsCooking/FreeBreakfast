#!/usr/bin/env python3
"""`dyall_f3.py`'s off-root Sr and Si blocks against the oracle.

One run, on the seeded random active Hamiltonian (`oracle.random_case`, 4
orbitals, 4 electrons, two singlet roots) and on `h6_631g_sa2`'s roots, for
Sr and Si:

- K^(M,M') equals `oracle.pair_blocks`' K for every ordered pair, so both
  orders of each off-root pair, to 1e-10;
- the block matrix is Hermitian: K^(M,M') + E_M' S^(M,M') equals the
  transpose of K^(M',M) + E_M S^(M',M), to 1e-10, with S from `pc_metrics`
  over the pair's transition RDMs (overlap 0 off the root) and E the
  roots' active energies (`oracle.active_energies`; a constant shift of
  them cancels, as S^(M',M) = S^(M,M')^T);
- on a root (M = M') K equals `pc_dyall`'s matrix, to 1e-12.

It also prints the largest off-root |K| (so a match is not zero against
zero) and how far the off-root K is from its own transpose's pair, without
the energies (no bar; it shows the check has teeth).

Run from the repository root, on the host:

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_dyall_f3.py
"""

from __future__ import annotations

import itertools
import time

import dyall_f3
import numpy
import oracle
import states

ref = oracle.ref
BARS = {"K vs oracle": 1e-10, "A Hermiticity": 1e-10, "K on root vs pc_dyall": 1e-12}


def check(case) -> tuple[dict, dict]:
    """Each bar's largest miss over Sr and Si and the case's pairs; with
    the unbarred sizes."""
    blk = case.state.blocks
    n = len(case.state.ci)
    energies = oracle.active_energies(case)
    worst = dict.fromkeys(BARS, 0.0)
    size = {"off-root |K|": 0.0, "off-root asymmetry": 0.0}
    k, s = {}, {}
    for i, j in itertools.product(range(n), repeat=2):
        d = case.rdms[i, j]
        built = dyall_f3.dyall_f3(blk, d)
        metrics = ref.pc_metrics(blk, d, 1.0 if i == j else 0.0)
        on_root = ref.pc_dyall(blk, d) if i == j else None
        for key in dyall_f3.KEYS:
            k[key, i, j] = built[key]
            s[key, i, j] = metrics[key][0]
            want = oracle.pair_blocks(case, key, i, j).k
            miss = numpy.abs(built[key] - want).max()
            worst["K vs oracle"] = max(worst["K vs oracle"], miss)
            if on_root is not None:
                miss = numpy.abs(built[key] - on_root[key]).max()
                worst["K on root vs pc_dyall"] = max(
                    worst["K on root vs pc_dyall"], miss
                )
            else:
                size["off-root |K|"] = max(
                    size["off-root |K|"], numpy.abs(built[key]).max()
                )
    for key in dyall_f3.KEYS:
        for i, j in itertools.product(range(n), repeat=2):
            a = k[key, i, j] + energies[j] * s[key, i, j]
            a_t = k[key, j, i] + energies[i] * s[key, j, i]
            miss = numpy.abs(a - a_t.T).max()
            worst["A Hermiticity"] = max(worst["A Hermiticity"], miss)
            if i != j:
                size["off-root asymmetry"] = max(
                    size["off-root asymmetry"],
                    numpy.abs(k[key, i, j] - k[key, j, i].T).max(),
                )
    return worst, size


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
            f"{size['off-root |K|']:.2f}, |K - K'^T| without the energies "
            f"{size['off-root asymmetry']:.2f}"
        )
        for label, bar in BARS.items():
            value = worst[label]
            verdict = "ok" if value < bar else "FAIL"
            print(f"  {label:24s} {value:.1e}  (bar {bar:.0e})  {verdict}")
            if not value < bar:
                failed.append((name, label, value))
    if failed:
        raise SystemExit(f"over a bar: {failed}")
    print("every bar met")


if __name__ == "__main__":
    main()
