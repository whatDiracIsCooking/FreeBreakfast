# dlpno/ccsdt — closed-shell DLPNO-CCSDT energies, on the host

Milestone 125's prototype: the closed-shell, frozen-core DLPNO-CCSDT
correlation energy, singles, doubles and triples relaxed together, in plain
Rust over `../ccsd` (`fb-dlpno-ccsd`) and `../mp2` (`fb-dlpno-mp2`).
`../README.md`, "What CCSDT adds", is the method's digest. In progress.

**Decided.** The method is complete: every term of the triples residual is
kept, so it is CCSDT and not CCSDT-n or CC3. The perturbative (T0) energy
only screens and sorts triples, corrects for truncated triples natural
orbitals (TNOs) and starts the iteration. T1 and T2 live where `../ccsd`
has them; the T3 of ijk, and every integral of its residual, live in the
triple's TNOs. cc-pVDZ with cc-pVDZ-JKFIT on `../mp2`'s molecules. Out: open
shells, (Q), gradients, a linear-scaling SCF.

No DLPNO-CCSDT program is available, so the gates are (1) zero thresholds
equal canonical DF-CCSDT over the same fitting set, and (2) each residual
term equals the dense oracle, `dense`, in seeded random complete bases, one
of its own for each triple.

A cargo package of its own outside the workspace (`fb-dlpno-ccsdt`), so
neither gate builds it: no GPU, no kernel library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, this package's and its neighbours';
they need no Python.

## The modules

`src/lib.rs` declares every module of the milestone, each a file with one
line until its issue lands; then it has its own code, its test and its
`notes/<module>.md`.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `thresholds` | `CcsdtThresholds`: ccsd's thresholds and the eight of the triples, the defaults and `zero()` | `tests/thresholds.rs` | #6233 |
| `goldens` | canonical DF-CCSDT, DF-CCSD and DF-(T) energies of `h2o`, `h2o_dimer`, `h2o_dimer_60` and propane, and `h2o`'s amplitudes | the energy expression at the amplitudes, the CCSD energy against `../ccsd`'s, `--check` | #6234 |
| `dense` | the oracle: the equations, each named term a function (`notes/equations.md`), the solve and the (T0) energy | the residuals at PySCF's amplitudes, covariance, the goldens' energies | #6237, #6242 |
| `triples` | the triples list, each triple's domain and its TNOs | the dense density in complete spaces, orthonormality, nesting | #6236 |
| `overlaps` | the triples' spaces against each other's, the pairs' and the singles', and amplitudes carried between them | the dense overlaps; explicit sums | #6239 |
| `blocks` | a triple's fitted three-index integrals in its TNOs | the oracle's four-index integrals; a direct fit | #6241 |
| `dress` | a triple's blocks and Fock matrix dressed by the singles | ccsd's oracle's `dress` | #6244 |
| `t0` | the (T0) energy, the triples it drops, the strong and weak ones, `ΔE_TNO` | the oracle's (T0) energy; the classes a partition; the separated dimer | #6252 |
| `source_particle` | the doubles contracted over a particle | the oracle's term | #6245 |
| `source_hole` | the doubles contracted over a hole | the oracle's term | #6247 |
| `pairs_coupling` | the one-index terms and the hole–hole ladder | the oracle's terms | #6248 |
| `ladder` | the particle–particle ladder | the oracle's term | #6249 |
| `ring` | the particle–hole terms | the oracle's term | #6250 |
| `quadratic` | the triples' own part of the two source intermediates | the oracle's term | #6251 |
| `feedback` | the triples in the singles and doubles residuals | the oracle's terms | #6253 |
| `energy` | the pipeline end to end | canonical DF-CCSDT at zero thresholds | #6254 |
| `store` | the triples' blocks and iteration history under a memory cap | the same residual to the bit at any cap | #6255 |

## The thresholds

`thresholds::CcsdtThresholds::default()`; the ones not listed are ccsd's
(its README, "The thresholds"). The defaults are Jiang, Schaefer and
Turney's (`../README.md`, "The papers").

| Threshold | Default | What it cuts |
|---|---|---|
| `t_cut_do_triples` | 1e-2 | an LMO's PAO domain in a triple |
| `t_cut_mkn_triples` | 1e-2 | an LMO's fitting domain in a triple |
| `t_cut_tno_pre` | 1e-7 | the TNOs of the screening (T0) energy |
| `t_cut_triples` | 1e-7 Eh | a triple below it is dropped, its screening energy kept |
| `t_cut_tno` | 1e-9 | the TNOs of the accurate (T0) energy |
| `strong_fraction` | 0.9 | the share of the (T0) energy the strong triples cover |
| `tno_strong_scale`, `tno_weak_scale` | 10, 100 | the iterated TNOs' cutoff, × `t_cut_tno` |

`zero()` sets every cutoff to 0 and keeps the scales and the fraction.

## The goldens

Canonical DF-CCSDT (PySCF 2.14, `reference/ccsdt.py`) for `h2o`, `h2o_dimer`,
`h2o_dimer_60` and **propane, in butane's place**: one iteration of butane
(13 LMOs, 89 virtuals) had not finished after 24 minutes and held 5 GB on the
shared 4-core, 15 GB box, so the whole run would have passed the 4-hour limit
set for it. `goldens::load(name)` reads the energies and
`goldens::molecule(name)` the molecule with its SCF golden, propane's from
this crate's own `reference/data/`. `reference/data/README.md` has the rest.

## Scaling

All-trans n-alkanes at the defaults (#6257), one run each and one process a
molecule, on the cloud box: 4 cores (Xeon, 2.1 GHz), 4 rayon threads, 16.9 GB,
no GPU, release, nothing else running. The seconds are of that box, not a
benchmark, and nothing here is gated. From this directory, for each molecule
and then for the tables:

```bash
cargo run --release --locked --bin dlpno_ccsdt_scaling -- run octane --rows rows.txt
cargo run --release --locked --bin dlpno_ccsdt_scaling -- table --rows rows.txt
```

C3 is here because it is the one with a canonical DF-CCSDT number: its energy
is the end-to-end test's (`tests/energy.rs`), 99.892% of canonical. There is
no canonical CCSDT for C4 or C8. **C12's iterations were not run:** its run
stopped after the (T0) energies (`--count`), so its column has counts, stage
times and sizes, and no CCSDT energy. The geometry is from mp2's
`reference/alkanes.py`.

| Energies (Eh) | C3 | C4 | C8 |
|---|---|---|---|
| AOs | 82 | 106 | 202 |
| E_corr | −0.50839080 | −0.66911466 | −1.31217198 |
| E_strong | −0.50801595 | −0.66825396 | −1.30908905 |
| E_weak | 0 | −2.78e-4 | −1.36e-3 |
| ΔE_PNO | −3.17e-4 | −4.96e-4 | −1.22e-3 |
| ΔE_crude | 0 | 0 | −3.03e-4 |
| ΔE_DIP | 0 | 0 | 0 |
| ΔE_TNO | −5.81e-5 | −8.72e-5 | −1.99e-4 |
| ΔE_screened | 0 | 0 | −5.67e-7 |
| E(CCSD), the same run | −0.49443953 | −0.65010501 | −1.27296957 |
| E(T0) | −0.01266937 | −0.01732841 | −0.03591988 |
| updates | 15 | 16 | 17 |

| Triples | C3 | C4 | C8 | C12 |
|---|---|---|---|---|
| listed | 210 | 442 | 1394 | 2322 |
| dropped | 0 | 0 | 12 | 12 |
| strong | 91 | 146 | 375 | 608 |
| weak | 119 | 296 | 1007 | 1702 |
| TNOs, strong | 42.7 | 44.4 | 47.3 | 48.3 |
| TNOs, weak | 37.9 | 36.3 | 35.8 | 35.7 |
| PAOs a triple | 82 | 105 | 155 | 167 |
| fitting functions a triple | 221 | 256 | 320 | 334 |

**Does the number of kept triples grow linearly? Yes, from C4 on.** 442, 1382,
2310: four more carbons add 940 and then 928. The exponent from C4 to C8 is
still 1.77, because the line does not pass through the origin; from C8 to C12
it is 1.32. The TNOs a triple are level. Its PAOs and fitting functions
still grow, slowly by C12.

| Wall seconds | C3 | C4 | C8 | C12 |
|---|---|---|---|---|
| CCSD | 3.3 | 6.8 | 40.2 | 90.2 |
| the list and (T0) | 4.6 | 12.0 | 134.1 | 274.4 |
| held blocks | 0.9 | 2.6 | 22.8 | not run |
| iterations | 323.5 | 865.1 | 4896.6 | not run |
| — singles and doubles | 2.1 | 4.4 | 18.5 | |
| — the pairs' parts | 0.7 | 1.6 | 8.4 | |
| — T3 intermediates | 8.9 | 22.1 | 97.7 | |
| — the loop over triples | 300.3 | 812.6 | 4753.8 | |
| — update | 11.1 | 23.6 | 15.3 | |
| **total** | **332.4** | **886.6** | **5093.7** | |
| one residual | 20.2 | 50.9 | 272.0 | |
| (SCF, not in the total) | 0.3 | 0.6 | 6.4 | 28.3 |

The loop over triples by term, in thread seconds a residual, with its share
of the loop:

| Term | C3 | C4 | C8 |
|---|---|---|---|
| `pairs_coupling` | 28.80 (39%) | 81.66 (43%) | 428.03 (41%) |
| `ring` | 14.46 (20%) | 35.88 (19%) | 188.63 (18%) |
| `ladder` | 15.98 (22%) | 34.76 (19%) | 156.52 (15%) |
| `source_particle` | 7.27 (10%) | 18.69 (10%) | 120.81 (12%) |
| `rebuild` | 0 | 0 | 44.39 (4%) |
| `source_hole` | 2.32 (3%) | 6.23 (3%) | 44.18 (4%) |
| `feedback` | 1.82 (2%) | 3.87 (2%) | 15.70 (2%) |
| `doubles` | 0.43 (1%) | 1.50 (1%) | 15.28 (1%) |
| `dress` | 0.98 (1%) | 2.56 (1%) | 15.15 (1%) |
| `quadratic` | 1.21 (2%) | 2.43 (1%) | 9.73 (1%) |
| `symmetrize` | 0.07 (0%) | 0.15 (0%) | 0.58 (0%) |

**Which term dominates an iteration? `pairs_coupling`,** about two fifths of
the loop at every length; the ring and the ladder are another third or more.
The loop itself is 93% to 97% of the iterations, and the iterations are 96%
to 98% of the run: CCSD and (T0) together are 3% of octane.

| GB (1e9 bytes) | C3 | C4 | C8 | C12 |
|---|---|---|---|---|
| CCSD's arrays | 0.261 | 0.509 | 1.829 | 3.741 |
| the triples' blocks, all of them | 0.933 | 2.371 | 11.004 | 20.330 |
| the blocks held | 0.933 | 2.371 | 5.971 | |
| the blocks, the most at once | 0.933 | 2.371 | 6.008 | |
| T3 | 0.116 | 0.233 | 0.739 | 1.257 |
| the DIIS history | 1.856 | 3.733 | 2.970 | |
| the process at its largest | 3.703 | 7.492 | 12.359 | |
| triples whose blocks are held / rebuilt | 210 / 0 | 442 / 0 | 665 / 717 | |
| T3 vectors in the history | 8 | 8 | 2 | |

The caps are `Limits::default()`'s, a half and a quarter of the memory free
when the blocks are made.

**How much of the time is rebuilding blocks? 4% of octane,** where `store`
rebuilds 717 of 1382 triples in every residual, and nothing at C3 and C4,
whose blocks all fit. The history is the other large user: it is down to 2
T3 vectors at C8, which took 17 updates.

k in N_AO^k between one length and the next:

| | C3 to C4 | C4 to C8 | C8 to C12 |
|---|---|---|---|
| kept triples | 2.90 | 1.77 | 1.32 |
| strong triples | 1.84 | 1.46 | 1.24 |
| **total time** | 3.82 | **2.71** | |
| one residual | 3.60 | 2.60 | |
| a triple's share of a residual | 0.76 | 0.89 | |
| the list and (T0) | 3.70 | 3.74 | 1.84 |
| all blocks, bytes | 3.63 | 2.38 | 1.58 |
| T3, bytes | 2.73 | 1.79 | 1.36 |

**Read.** Octane is not yet in the linear regime. A residual's 2.60 is 1.77
for more triples and most of the rest for dearer ones, whose domains still
grow.

**C12, an estimate:** a residual of about 490 s, which is octane's times the
kept triples (1.67), 5% for the larger domains (a guess), and the rebuilding
of the four fifths of the blocks that would not fit. At 18 to 21 residuals that is
2.4 to 2.9 hours, past the hour set for it, so it was skipped.

## Accuracy

One run each on the cloud box, 4 cores and 4 rayon threads, 15 GB, no GPU,
release, one run at a time (#6256). The seconds are wall time past the orbitals
and no benchmark. Nothing here is gated. Energies in hartree, no counterpoise.
The program is `src/bin/dlpno_ccsdt_study.rs`: one invocation a row, then
`tables`. `notes/study.md` has every command and how the errors are split.

- **tight**: `t_cut_pno=1e-7 t_cut_tno=1e-10`
- **tighter**: `t_cut_pairs=1e-5 t_cut_pno=3.33e-8 t_cut_do=5e-3
  t_cut_do_triples=5e-3 t_cut_tno=1e-10`, the pairs of `../ccsd`'s Tight preset

### Propane, one threshold at a time

Canonical DF-CCSDT is −0.5089407985 Eh. Every other threshold is at its
default. "of it, CCSD" is the error of the same run's E(CCSD).

| t_cut_tno | E_corr (Eh) | Recovery | E − canonical | of it, CCSD | E_weak | ΔE_PNO | ΔE_TNO | ΔE_screened | Triples strong / weak / dropped | TNOs strong / weak | Updates | Seconds | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-8 | −0.50841621 | 99.897% | 5.25e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −1.75e-4 | 0.00e0 | 91 / 119 / 0 | 35.5 / 26.5 | 15 | 124 | 2.3 |
| 1e-9 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 319 | 4.1 |
| 1e-10 | −0.50836656 | 99.887% | 5.74e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −2.10e-5 | 0.00e0 | 91 / 119 / 0 | 48.4 / 46.0 | 15 | 606 | 6.4 |

| tno_strong_scale / tno_weak_scale | E_corr (Eh) | Recovery | E − canonical | of it, CCSD | E_weak | ΔE_PNO | ΔE_TNO | ΔE_screened | Triples strong / weak / dropped | TNOs strong / weak | Updates | Seconds | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 / 100 | −0.50843478 | 99.901% | 5.06e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −1.11e-4 | 0.00e0 | 91 / 119 / 0 | 35.5 / 37.9 | 15 | 203 | 3.2 |
| 10 / 100 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 319 | 4.1 |
| 1 / 100 | −0.50837009 | 99.888% | 5.71e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −3.43e-5 | 0.00e0 | 91 / 119 / 0 | 48.4 / 37.9 | 15 | 466 | 4.8 |
| 10 / 10 | −0.50837671 | 99.889% | 5.64e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −3.43e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 46.0 | 15 | 514 | 5.5 |
| 10 / 1 | −0.50836855 | 99.888% | 5.72e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −2.38e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 51.9 | 15 | 638 | 6.0 |
| 1 / 1 | −0.50834776 | 99.883% | 5.93e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | 0.00e0 | 0.00e0 | 91 / 119 / 0 | 48.4 / 51.9 | 15 | 863† | 6.6 |

† Its time overlapped another build on the box and is too long by an unknown
amount.

**Read.** The energy moves away from the golden as the TNOs grow. `ΔE_TNO` is a
(T0) estimate and gives back too much: at the defaults it is −5.8e-5, and
widening the iterated TNOs (`1 / 1`) shows that 1.5e-5 was missing. The
4.3e-5 too much is of the other sign than the rest of the error and hides a part
of it. A looser cutoff looking better here is that cancellation and no
accuracy.

| t_cut_triples | E_corr (Eh) | Recovery | E − canonical | of it, CCSD | E_weak | ΔE_PNO | ΔE_TNO | ΔE_screened | Triples strong / weak / dropped | TNOs strong / weak | Updates | Seconds | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-5 | −0.50833640 | 99.881% | 6.04e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.23e-5 | −3.65e-4 | 77 / 63 / 70 | 43.3 / 38.7 | 15 | 219 | 3.2 |
| 1e-6 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 299 | 4.3 |
| 1e-7 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 319 | 4.1 |
| 1e-8 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 307 | 3.9 |

**Read.** Propane is too small to say much: nothing is dropped at the default,
nor at ten times it. At 1e-5 a third of the triples go. Their screening
energies, −3.65e-4, make up for all but 5.4e-5 of them.

| t_cut_pno | E_corr (Eh) | Recovery | E − canonical | of it, CCSD | E_weak | ΔE_PNO | ΔE_TNO | ΔE_screened | Triples strong / weak / dropped | TNOs strong / weak | Updates | Seconds | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | −0.50806656 | 99.828% | 8.74e-4 | 7.24e-4 | 0.00e0 | −8.11e-4 | −5.16e-5 | 0.00e0 | 89 / 121 / 0 | 39.3 / 33.9 | 15 | 232 | 3.1 |
| 3.33e-7 | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 319 | 4.1 |
| 1e-7 | −0.50865280 | 99.943% | 2.88e-4 | 2.83e-4 | 0.00e0 | −1.12e-4 | −5.21e-5 | 0.00e0 | 92 / 118 / 0 | 45.0 / 40.9 | 16 | 493 | 4.7 |

| all together | E_corr (Eh) | Recovery | E − canonical | of it, CCSD | E_weak | ΔE_PNO | ΔE_TNO | ΔE_screened | Triples strong / weak / dropped | TNOs strong / weak | Updates | Seconds | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| defaults | −0.50839080 | 99.892% | 5.50e-4 | 5.02e-4 | 0.00e0 | −3.17e-4 | −5.81e-5 | 0.00e0 | 91 / 119 / 0 | 42.7 / 37.9 | 15 | 319 | 4.1 |
| tight | −0.50862900 | 99.939% | 3.12e-4 | 2.83e-4 | 0.00e0 | −1.12e-4 | −1.83e-5 | 0.00e0 | 92 / 118 / 0 | 51.6 / 50.6 | 16 | 816 | 7.4 |
| tighter | −0.50884134 | 99.980% | 9.95e-5 | 1.08e-4 | 0.00e0 | −3.57e-5 | −1.34e-5 | 0.00e0 | 92 / 118 / 0 | 54.2 / 54.0 | 16 | 1187 | 8.3 |

**Read.** The PNO cutoff is the one that matters: it holds the CCSD error, which
is nearly all of the total. Tightening it to 1e-7 halves the error for half as
much time again. Tighter TNOs cost more and gain nothing until CCSD's error is
gone.

### What CCSDT is for: δ = E(CCSDT) − E(CCSD(T))

The canonical numbers are the goldens'. The last two columns are the (T0) energy
of this program with nothing truncated, in the LMOs, and what (T0) leaves out of
(T) by dropping the off-diagonal `F_ij`: no threshold brings that back.

| Molecule | Canonical E(CCSDT) | E(CCSD) | E((T)) | δ | E(T0), nothing truncated | E(T0) − E((T)) |
|---|---|---|---|---|---|---|
| h2o | −0.2144554140 | −0.2112575469 | −0.0030360525 | −0.0001618 | −0.0029205151 | 1.16e-4 |
| h2o_dimer | −0.4309979338 | −0.4242654568 | −0.0064132207 | −0.0003193 | −0.0061632417 | 2.50e-4 |
| h2o_dimer_60 | −0.4289103466 | −0.4225146687 | −0.0060720535 | −0.0003236 | −0.0058409809 | 2.31e-4 |
| propane | −0.5089407985 | −0.4949411642 | −0.0131725119 | −0.0008271 | −0.0127909512 | 3.82e-4 |

DLPNO's δ has its own (T0) energy as the (T), both sides with their corrections.

| Molecule | Thresholds | δ, DLPNO | δ, canonical | Error of δ | from (T0) for (T) | from truncation | that / \|δ\| | Error of E(CCSDT) | that / \|δ\| |
|---|---|---|---|---|---|---|---|---|---|
| h2o | defaults | −0.0002753 | −0.0001618 | −1.13e-4 | −1.16e-4 | 2.09e-6 | 0.01 | 7.13e-5 | 0.44 |
| h2o | tight | −0.0002768 | −0.0001618 | −1.15e-4 | −1.16e-4 | 5.38e-7 | 0.00 | 2.01e-5 | 0.12 |
| h2o | tighter | −0.0002773 | −0.0001618 | −1.15e-4 | −1.16e-4 | 5.40e-8 | 0.00 | 5.40e-6 | 0.03 |
| h2o_dimer | defaults | −0.0005585 | −0.0003193 | −2.39e-4 | −2.50e-4 | 1.08e-5 | 0.03 | 2.43e-4 | 0.76 |
| h2o_dimer | tight | −0.0005558 | −0.0003193 | −2.37e-4 | −2.50e-4 | 1.35e-5 | 0.04 | 1.83e-4 | 0.57 |
| h2o_dimer | tighter | −0.0005706 | −0.0003193 | −2.51e-4 | −2.50e-4 | −1.37e-6 | 0.00 | 6.97e-5 | 0.22 |
| h2o_dimer_60 | defaults | −0.0005505 | −0.0003236 | −2.27e-4 | −2.31e-4 | 4.18e-6 | 0.01 | 1.43e-4 | 0.44 |
| h2o_dimer_60 | tight | −0.0005536 | −0.0003236 | −2.30e-4 | −2.31e-4 | 1.08e-6 | 0.00 | 4.02e-5 | 0.12 |
| h2o_dimer_60 | tighter | −0.0005546 | −0.0003236 | −2.31e-4 | −2.31e-4 | 1.07e-7 | 0.00 | 1.08e-5 | 0.03 |
| propane | defaults | −0.0012819 | −0.0008271 | −4.55e-4 | −3.82e-4 | −7.32e-5 | 0.09 | 5.50e-4 | 0.66 |
| propane | tight | −0.0012365 | −0.0008271 | −4.09e-4 | −3.82e-4 | −2.78e-5 | 0.03 | 3.12e-4 | 0.38 |
| propane | tighter | −0.0012331 | −0.0008271 | −4.06e-4 | −3.82e-4 | −2.44e-5 | 0.03 | 9.95e-5 | 0.12 |

**Is the truncation error smaller than δ?** Yes at the defaults and at the two
tighter sets, and by how much depends on what is asked for. Looser is not safe:
propane at `t_cut_pno` = 1e-6 is off by 8.7e-4, more than its δ.

- **E(CCSDT) itself**: at the defaults the error is 0.44 to 0.76 of δ, so
  the total energy hardly resolves what CCSDT adds to CCSD(T). At `tighter` it
  is 0.03 to 0.22. Nearly all of this error is CCSD's.
- **δ, as a difference within one run**: CCSD's error cancels and truncation
  leaves 0.01 to 0.09 of δ at the defaults, at most 0.03 at `tighter`.
- **But this program's own δ is wrong by 49 to 79% of δ at any threshold**,
  because it has (T0) where (T) belongs. That is not truncation, and tighter
  cutoffs do not touch it. δ from this program needs an iterative (T), which it
  does not have, or a canonical one beside it. E(CCSDT) does not suffer: (T0)
  enters it only through `ΔE_TNO` and `ΔE_screened`.

The dimer's interaction energy, correlation part. The dimer is two rigid copies
of `h2o`, and `h2o_dimer_60` the same two 60 bohr apart, so either difference is
at the monomer's geometry.

| Dimer less | Thresholds | E(CCSDT) part, canonical | Error | δ's part, canonical | Error | of it, truncation |
|---|---|---|---|---|---|---|
| 2 `h2o` | defaults | −2.09e-3 | 1.00e-4 | 4.37e-6 | −1.23e-5 | 6.57e-6 |
| 2 `h2o` | tight | −2.09e-3 | 1.43e-4 | 4.37e-6 | −6.52e-6 | 1.24e-5 |
| 2 `h2o` | tighter | −2.09e-3 | 5.89e-5 | 4.37e-6 | −2.04e-5 | −1.48e-6 |
| `h2o_dimer_60` | defaults | −2.09e-3 | 1.00e-4 | 4.37e-6 | −1.23e-5 | 6.57e-6 |
| `h2o_dimer_60` | tight | −2.09e-3 | 1.43e-4 | 4.37e-6 | −6.52e-6 | 1.24e-5 |
| `h2o_dimer_60` | tighter | −2.09e-3 | 5.89e-5 | 4.37e-6 | −2.04e-5 | −1.48e-6 |

**Here the answer is no.** CCSDT adds 4.4e-6 Eh to CCSD(T)'s −2.09e-3, less
than 0.003 kcal/mol, and the error of the interaction energy is 1.0e-4 at the
defaults and 5.9e-5 at `tighter`, 23 and 13 times that. `tight` is worse than
the defaults: it mends the monomers more than the dimer. δ's own part is off by
2.8 times its size at the defaults and 4.7 times at `tighter`; without the (T0)
error it would be 1.5 times and a third.

### Where the error is

| Molecule | Thresholds | E − canonical | CCSD | triples | dropped triples' ΔE |
|---|---|---|---|---|---|
| h2o | defaults | 7.13e-5 | 7.03e-5 | 1.00e-6 | 0.00e0 |
| h2o | tight | 2.01e-5 | 2.42e-5 | −4.08e-6 | 0.00e0 |
| h2o | tighter | 5.40e-6 | 1.01e-5 | −4.72e-6 | 0.00e0 |
| h2o_dimer | defaults | 2.43e-4 | 2.11e-4 | 3.15e-5 | 0.00e0 |
| h2o_dimer | tight | 1.83e-4 | 1.61e-4 | 2.17e-5 | 0.00e0 |
| h2o_dimer | tighter | 6.97e-5 | 7.21e-5 | −2.41e-6 | 0.00e0 |
| h2o_dimer_60 | defaults | 1.43e-4 | 1.41e-4 | 2.01e-6 | 0.00e0 |
| h2o_dimer_60 | tight | 4.02e-5 | 4.83e-5 | −8.16e-6 | 0.00e0 |
| h2o_dimer_60 | tighter | 1.08e-5 | 2.03e-5 | −9.45e-6 | 0.00e0 |
| propane | defaults | 5.50e-4 | 5.02e-4 | 4.84e-5 | 0.00e0 |
| propane | tight | 3.12e-4 | 2.83e-4 | 2.85e-5 | 0.00e0 |
| propane | tighter | 9.95e-5 | 1.08e-4 | −8.42e-6 | 0.00e0 |

"triples" is E(CCSDT) − E(CCSD) against the canonical one. The same question for
the (T0) energy, where every TNO can be kept:

| (T0) energy of | defaults | error | from the TNOs | from the domains and the doubles | nothing truncated |
|---|---|---|---|---|---|
| h2o | −0.00292160 | −1.09e-6 | 0.00e0 | −1.09e-6 | −0.00292052 |
| h2o_dimer | −0.00614251 | 2.07e-5 | 5.42e-6 | 1.53e-5 | −0.00616324 |
| h2o_dimer_60 | −0.00584315 | −2.17e-6 | 0.00e0 | −2.17e-6 | −0.00584098 |
| propane | −0.01266937 | 1.22e-4 | 3.93e-5 | 8.23e-5 | −0.01279095 |

**Read**, for propane at the defaults, 5.50e-4 in all:

- **CCSD, 5.02e-4**: 91%, `../ccsd`'s own error, close to half of which goes at
  `t_cut_pno` = 1e-7.
- **The iterated TNOs, −4.3e-5**: what `ΔE_TNO` gives back too much.
- **The rest of the triples, 9.1e-5**: the accurate TNOs, the domains and the
  truncated doubles the triples are made from. For the (T0) energy the last two
  are twice the TNOs.
- **The screening, 0**: no triple is dropped.

## Conventions

mp2's and ccsd's (their READMEs, "Conventions"): atomic units, column-major
arrays, the tree's AO order, occupied indices over the valence LMOs,
Mulliken integrals `(pq|rs)`. A triple is stored at i ≤ j ≤ k, its
amplitudes `t_ijk^abc` with a on i, b on j and c on k, unchanged when the
three (orbital, virtual) pairs are permuted together.

## Dependencies

Fixed by #6233 for the whole milestone: `fb-dlpno-ccsd` and `fb-dlpno-mp2`
by path and the crates they take. `Cargo.lock` is ccsd's with this package
added.
