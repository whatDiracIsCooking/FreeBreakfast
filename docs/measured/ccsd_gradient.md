# The DF-CCSD gradient: what was measured

The measurements of the DF-CCSD gradient, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`ccsd_gradient.md`](../ccsd_gradient.md) carried it on
2026-12-22 at e8ad0741f, its card, commit and its run's date named in
it where the page named them.

## What a run measured

Benzene (`tests/data/benzene.xyz`) and naphthalene in cc-pVDZ over
cc-pVDZ-JKFIT with the core frozen, at `examples/ccsd_gradient.toml`'s
tolerances (`[scf]` 1e-12 and 1e-10, `[ccsd]` 1e-11 and 1e-9, Λ 1e-9,
the Z-vector 1e-10), every other key at its default, `[gradient] terms =
true`; the release binary at e3827c86 (#3180's merge; built from the same
tree before its rebase past an unrelated `mcscf` commit), one run each,
on one A100-PCIE-40GB (card 1 of the box, `devices = [0]`, CUDA 13.0)
beside an EPYC 7H12 at the default host threads, the card to itself, on
2026-12-09. Naphthalene is
[`ccsd.md`](ccsd.md), "Measured"'s idealized acene at two rings: regular
hexagons with C–C 1.40 Å, C–H 1.09 Å, planar. Times are each step's
`run` from `timing.json`; the timings are recorded and held to no bar.

| | Benzene | Naphthalene |
|---|---|---|
| Frozen / active occupied / virtual; nao / naux | 6 / 15 / 93; 114 / 558 | 10 / 24 / 146; 180 / 884 |
| `ccsd`'s grant; its blocks | the default, 2 GiB; dress 558, ladder 15, residual 15 | the default, 2 GiB; dress 884, ladder 24, residual 24 |
| `ccsd_lambda`'s density batch; `ccsd_density`'s | 558; 558 aux rows | 602; 792 aux rows |
| `mo_store` | 0.023 s | 0.078 s |
| `ccsd`: iterations; time | 18; 1.341 s | 24; 8.723 s |
| `ccsd_lambda`: iterations; time | 15; 1.749 s | 20; **13.531 s** |
| `ccsd_density` | 0.127 s | 0.541 s |
| `ccsd_response`: sweeps; time | 10; 0.074 s | 14; 0.444 s |
| `df_gradient` under `[ccsd]` | 0.205 s | 0.433 s |
| `ccsd_gradient` | 0.073 s | 0.124 s |
| The steps' sum; execute mode after the SCF; unattributed | 3.592 s; 3.593 s; 0.02 % | 23.875 s; 23.876 s; 0.004 % |
| Execute mode, the SCF included | 3.888 s | 24.291 s |
| The plan: device; host heap | 1.18 GiB, `ccsd_lambda`'s 822 MiB of scratch the most; 637 MiB | 4.75 GiB, `ccsd_lambda`'s 3.65 GiB the most; 2.71 GiB |
| E_corr | −0.822590748372 Eh | −1.347205155944 Eh |
| The identity; `max \|F^g − F^gᵀ\|` | 7.4e-13 Eh; 4.6e-12 | 1.5e-12 Eh; 1.5e-12 |
| The Z-vector's true residual | 6.1e-11 | 3.9e-11 |
| The sum over atoms, the largest axis; the terms against the total | 3.0e-13; 1.8e-15 | 5.2e-12; 3.6e-15 |
| `max \|dE/dR\|` | 9.07e-3 hartree/bohr | 3.75e-2 hartree/bohr |

What the rows say:

- **The chain is its two iterations.** `ccsd` and `ccsd_lambda` are
  86 % of benzene's chain and 93 % of naphthalene's; the density, the
  Z-vector, the derivative integrals and the sum together take 0.48 s
  and 1.54 s.
- **A Λ iteration costs about twice an amplitude one**: 0.67 s against
  0.36 s on naphthalene (0.11 s against 0.08 s on benzene), and Λ takes
  about as many, so `ccsd_lambda` is the largest step. Of its 13.5 s,
  its `rows` scope is 4.8 s (2.7 s of it blocked on the device) and its
  `download` 1.3 s, where `ccsd`'s `rows` is 0.27 s of 8.7 s.
- **The steps account for the wall time**: each run's steps sum to its
  execute mode after the SCF within 0.02 %, the chain running one step
  at a time.

**Tetracene is the largest acene the card's plan holds through the
chain, and `ccsd_lambda`'s bytes bound it**, from the dry budget
(`--budget-only`) at these settings: tetracene plans 27.89 GiB of the
35.05 GiB cap, `ccsd_lambda`'s 26.17 GiB of scratch the most (`ccsd`'s
20.30 GiB, `ccsd_density`'s 8.38 GiB). Pentacene plans 57.60 GiB,
`ccsd_lambda`'s 56.42 GiB, and is refused; at `[ccsd] diis_space` 4,
43.17 GiB and 41.99 GiB, still refused. Λ holds λ2 and u beside t2 and
the amplitudes' DIIS ring's size in its own, so it reaches the cap one
acene before the energy does.

**Tetracene's gradient was not run.** Under the default grant then,
`ccsd_lambda` takes its own least, 11.96 GB, which leaves the density
phase's Γ̃3 batches one aux row wide, 1536 batches each Λ iteration;
`ccsd` converged in 25 iterations and 164 s, and Λ then ran 22 minutes
without closing its first iteration, and was stopped. It is #3224's
default-grant problem in another phase (the comment there). A grant of
12 GB is the least `[ccsd] mem_per_gpu` the plan takes (8 and 10 GB are
refused, naming `ccsd_lambda`'s least) and 18 GB plans 33.51 GiB; those
runs were not taken.

**Since #3224 the default grant holds the density phase's batches of 128
aux rows** where a step's least holds fewer. From the dry budget at these
settings, tetracene's `ccsd_lambda` takes 12.47 GB, and it and
`ccsd_density` batch 128 of the 1536 rows; the chain plans 28.36 GiB of
the 35.05 GiB cap, `ccsd_lambda`'s 26.64 GiB of scratch the most
(`ccsd`'s 20.88 GiB, `ccsd_density`'s 8.85 GiB). Benzene's and
naphthalene's plans are unchanged. The gradient at the new default was
not run.

**Since #3256 Λ's g is summed on gpu0** ("Λ"). Naphthalene at the settings
above, one A100 (card 0, the card held alone), the release binary, one run
each before and after, `ccsd_lambda`'s rows from `timing.json`:

| | Before | After |
|---|---|---|
| `ccsd_lambda`'s `run`, 20 iterations | 13.60 s | 10.90 s |
| A turn; an update, each the mean | 585.8 ms; 87.3 ms | 500.8 ms; 37.2 ms |
| `ccsd_lambda`'s step heap, no longer holding `t̄^lad` or the gathered rows | 858.01 MiB | 670.61 MiB |
| Under `sync_stages`: the host's gather and sum; gpu0's sum | 39.9 + 41.7 ms; — | —; 1.6 ms |
| Under `sync_stages`: the update's g upload; its host time outside its stages, the measure's | 10.9 ms; 76.0 ms | gone; 23.6 ms |

The host's measure now reads the update itself, with no division, and
λ's norms are the same to their twelve printed digits and the gradient
to 8.5e-13 hartree/bohr.

**Since #3264 g1's upload is read with the update's** on one GPU ("Λ").
Naphthalene as above, one A100 (card 1, the card held alone), the release
binary, one run each, `ccsd_lambda`'s rows from `timing.json`:

| | Before | After |
|---|---|---|
| `ccsd_lambda`'s `run`, 20 iterations | 10.80 s | 10.82 s |
| A turn; an update, each the mean | 495.4 ms; 37.5 ms | 497.0 ms; 37.1 ms |
| A turn's host waits; its `sum`'s; an update's | 29; 1; 1 | 28; 0; 1 |

The turn's 1.6 ms is the run's noise: its `density` stage, which the
change does not touch, moved 1.4 ms. λ's norms are the same to their
twelve printed digits and the gradient to 4.9e-13 hartree/bohr, the two
processes' SCFs already apart.
