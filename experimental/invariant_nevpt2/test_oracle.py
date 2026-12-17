#!/usr/bin/env python3
"""The off-root oracle (`oracle.py`) against the generator's builders.

One run, on a seeded random active Hamiltonian (4 orbitals, 4 electrons,
two singlet roots) and on `h6_631g_sa2`'s roots, every class with an
internal operator:

- on a root (M = M'): S and S1 equal `pc_metrics` over the root's RDMs, and
  K equals `pc_dyall`, to 1e-10;
- off a root: S and S1 equal `pc_metrics` over the pair's transition RDMs
  (bra M) with overlap 0, to 1e-10;
- the stacked Gram matrix A over both roots is symmetric to 1e-10.

It also prints, without a bar of its own, how far K is from A - E_M' S (the
roots' eigenvector residual), the sizes of the off-root blocks (so that a
match is not zero against zero), and `A3` with row 1 as "ia,pi->pa"
against the oracle's off-root Sijr K, the note's section 14 result.

Run from the repository root, on the host:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/test_oracle.py
"""

from __future__ import annotations

import time

import numpy
import oracle
import states

ref = oracle.ref
BAR = 1e-10


def a3_fixed(blk: dict, d: dict) -> numpy.ndarray:
    """`make_a3` off-root with row 1 as "ia,pi->pa" and hdm1's constant
    dropped (`checks/offroot.py`)."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2 = d["dm1"], d["dm2"]
    delta = numpy.eye(dm1.shape[0])
    return (
        numpy.einsum("ia,pi->pa", h1e, -dm1.T)
        + 2.0 * numpy.einsum("ijka,pj,ik->pa", h2e, delta, dm1)
        - numpy.einsum("ijka,jpik->pa", h2e, dm2)
    )


def check(case) -> dict:
    """Every bar's largest miss over the case's classes and pairs."""
    blk = case.state.blocks
    n = len(case.state.ci)
    energies = oracle.active_energies(case)
    worst = {
        "S on root": 0.0,
        "S1 on root": 0.0,
        "K on root": 0.0,
        "S off root": 0.0,
        "S1 off root": 0.0,
        "A stacked asymmetry": 0.0,
        "K vs A - E S": 0.0,
        "A3 fixed vs K off root": 0.0,
    }
    size = {"S off root": 0.0, "K off root": 0.0}

    def bump(name, value):
        worst[name] = max(worst[name], float(value))

    for key in oracle.KEYS:
        blocks = oracle.all_blocks(case, key)
        for (i, j), b in blocks.items():
            on = i == j
            s, s1 = ref.pc_metrics(blk, case.rdms[i, j], 1.0 if on else 0.0)[key]
            where = "on root" if on else "off root"
            bump(f"S {where}", numpy.abs(b.s - s).max())
            assert (b.s1 is None) == (s1 is None), key
            if s1 is not None:
                bump(f"S1 {where}", numpy.abs(b.s1 - s1).max())
            bump("K vs A - E S", numpy.abs(b.k - (b.a - energies[j] * b.s)).max())
            if on:
                k = ref.pc_dyall(blk, case.rdms[i, i])[key]
                bump("K on root", numpy.abs(b.k - k).max())
            else:
                size["S off root"] = max(size["S off root"], numpy.abs(b.s).max())
                size["K off root"] = max(size["K off root"], numpy.abs(b.k).max())
                if key == "Sijr":
                    bump(
                        "A3 fixed vs K off root",
                        numpy.abs(a3_fixed(blk, case.rdms[i, j]) - b.k).max(),
                    )
        a = numpy.block([[blocks[i, j].a for j in range(n)] for i in range(n)])
        bump("A stacked asymmetry", numpy.abs(a - a.T).max())
    return worst, size, oracle.root_residual(case)


BARRED = (
    "S on root",
    "S1 on root",
    "K on root",
    "S off root",
    "S1 off root",
    "A stacked asymmetry",
)


def main() -> None:
    failed = []
    for make in (oracle.random_case, lambda: states.load("h6_631g_sa2")):
        start = time.perf_counter()
        case = make()
        worst, size, residual = check(case)
        seconds = time.perf_counter() - start
        name = case.state.name
        print(
            f"{name}: {len(case.state.ci)} roots, CAS({sum(case.state.casci.nelecas)},"
            f"{case.state.casci.ncas}), {seconds:.1f} s; root residual "
            f"{residual:.1e}; largest off-root |S| {size['S off root']:.2f}, "
            f"|K| {size['K off root']:.2f}"
        )
        for label, value in worst.items():
            barred = label in BARRED
            verdict = ("ok" if value < BAR else "FAIL") if barred else "(no bar)"
            print(f"  {label:24s} {value:.1e}  {verdict}")
            if barred and not value < BAR:
                failed.append((name, label, value))
    if failed:
        raise SystemExit(f"over the {BAR:.0e} bar: {failed}")
    print(f"every bar under {BAR:.0e}")


if __name__ == "__main__":
    main()
