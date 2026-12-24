# dlpno/ccsd — closed-shell DLPNO-CCSD energies, on the host

Milestone 112's prototype: the closed-shell DLPNO-CCSD correlation energy
of paper II (Riplinger, Pinski, Becker, Valeev, Neese, J. Chem. Phys. 144,
024109 (2016)), energies only, in plain Rust over `../mp2`'s machinery
(`fb-dlpno-mp2`: sparse maps, PAOs, the local fit, PNOs). `../README.md`
is the methods' digest.

**The method, decided.** Frozen core, Foster–Boys LMOs, cc-pVDZ with
cc-pVDZ-JKFIT, as mp2. Paper II's two passes class the pairs: a crude and
a fine semicanonical local MP2 (SC-LMP2) sort them into strong pairs,
solved by CCSD, weak pairs, kept at their SC-LMP2 energy, and dropped
ones. Each strong pair's doubles live in its PNOs and each LMO's singles in
its diagonal pair's PNOs at a tighter cutoff. The residual is the
T1-dressed density-fitted one (`notes/equations.md`): with the singles
folded into the three-index integrals and the Fock matrix, the doubles
equations keep their CCD form.

No DLPNO reference program is available, so the gates are (1) zero
thresholds equal canonical DF-CCSD over the same fitting set
(`reference/ccsd.py`'s goldens) and (2) each piece in the PNO bases against
the dense oracle, `dense`, in seeded random bases.

A cargo package of its own outside the workspace (`fb-dlpno-ccsd`), so
neither gate builds it: no GPU, no kernel library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The suite is about 8 minutes on 4 cores, butane at zero thresholds most of it.
It reads only committed files, this crate's `reference/data/` and
mp2's; it needs no Python. `reference/data/README.md` has the goldens'
layout, how each integral class was checked to be fitted, and the commands
that regenerate or check them.

## The modules

`src/lib.rs` declares every module of the milestone; each issue fills its
own file, its test, its `notes/<module>.md` and its row here.

| Module | What | Checked by |
|---|---|---|
| `thresholds` | `CcsdThresholds`: mp2's thresholds and the five of the pair classes and singles spaces, the defaults and `zero()` | every later test uses it (#5731) |
| `goldens` | the canonical frozen-core DF-CCSD energies of mp2's six molecules, and `h2o`'s and `h2o_dimer`'s amplitudes | `tests/goldens.rs`: shapes against headers and the SCF goldens, the energy expression at the amplitudes (#5731) |
| `linalg` | what mp2's `linalg` lacks: a Cholesky factor applied one side at a time, a product split over the rayon pool | `tests/linalg.rs`, each against its defining identity (#5731) |
| `dense` | the oracle: T1-dressed DF-CCSD over dense arrays in any orthonormal orbitals, each named term a function (`notes/equations.md`) | `tests/dense.rs`: the goldens' energies in canonical and localized orbitals, the residual at PySCF's amplitudes, covariance (#5733) |
| `transform_vv` | the sparse `(μ̃ ν̃\|K)` and `(i j\|K)`, packed per aux shell | `tests/transform_vv.rs`, against the dense transformation (#5734) |
| `pairs` | the crude and fine SC-LMP2 passes: strong, weak and dropped pairs, with the fine pass's state | `tests/pairs.rs`: dense pair energies at zero thresholds, the separated dimer, the classes a partition at random thresholds (#5735) |
| `pno_integrals` | each pair's fitted `B` blocks in its PNOs, the singles spaces, the overlaps between spaces | `tests/pno_integrals.rs`, against the oracle's four-index integrals in seeded random bases (#5736) |
| `dress` | a pair's blocks and Fock matrix dressed by the singles | `tests/dress.rs`, against the oracle's `dress` (#5737) |
| `r2_fock` | the doubles residual's exchange integral, one-index terms and hole–hole ladder | `tests/r2_fock.rs`, against the oracle's `fock_term` (#5738) |
| `r2_ladder` | the particle–particle ladder | `tests/r2_ladder.rs`, against the oracle's `ladder_term` (#5739) |
| `r2_ring` | the two ring terms | `tests/r2_ring.rs`, against the oracle's `ring_term` (#5740) |
| `r1` | the singles residual | `tests/r1.rs`, against the oracle's `singles_residual` (#5741) |
| `energy` | the pipeline end to end: the amplitude iterations and the energy's parts | `tests/energy.rs`: zero thresholds equal canonical DF-CCSD, octane's recovery at the defaults, the separated dimer's gap (#5742) |

## The thresholds

`thresholds::CcsdThresholds::default()`; the ones not listed are mp2's
(`../README.md`, "The maps and their thresholds").

| Threshold | Default | What it cuts |
|---|---|---|
| `t_cut_pno` | 3.33e-7 | a pair's PNOs, by occupation |
| `t_cut_pairs` | 1e-4 Eh | strong (CCSD) from weak (SC-LMP2) pairs, by pair energy |
| `t_cut_pairs_mp2` | `t_cut_pairs`/10 | below it a pair leaves after the crude pass, at its crude energy |
| `t_cut_pre` | `t_cut_pairs`/100 | the dipole prescreening |
| `singles_pno_scale` | 0.03 | LMO i's singles space: pair ii's PNOs at this × `t_cut_pno` |
| `crude_do_scale` | 2 | the crude pass's `t_cut_do`, × the fine one |
| `crude_mkn_scale` | 100 | the crude pass's `t_cut_mkn`, × the fine one |

`t_cut_pairs_mp2` is **this prototype's choice**: the paper's text
available to us does not state it. #5743 sweeps it.

## The goldens

Canonical frozen-core DF-CCSD over cc-pVDZ-JKFIT, on mp2's molecules
(`reference/ccsd.py`, PySCF 2.14; octane's run is 19 minutes on the 4-core
cloud box):

| Name | LMOs / virtuals | E_corr DF-CCSD (Eh) |
|---|---|---|
| `h2o` | 4 / 19 | −0.2112575469 |
| `h2o_dimer` | 8 / 38 | −0.4242654568 |
| `h2o_dimer_30` | 8 / 38 | −0.4225116038 |
| `h2o_dimer_60` | 8 / 38 | −0.4225146687 |
| `butane` | 13 / 89 | −0.6508819405 |
| `octane` | 25 / 169 | −1.2748739407 |

At the default thresholds octane recovers 99.85% of its canonical energy
(`notes/energy.md`). `tests/energy.rs`' band for it,
99.7% to 100.1%, is an estimate: paper II reports 99.91% on average.

## Sweeps and scaling

One run each on the cloud box, 4 cores and 4 rayon threads, no GPU, release,
nothing else running (#5743); seconds are of that box, not a benchmark.
Nothing here is gated. Energies in hartree.

### Octane, one threshold at a time

`cargo run --release --locked --bin dlpno_ccsd_sweeps`: canonical DF-CCSD is
−1.2748739407 Eh; every other threshold is at its default. The seconds leave
out the SCF and the orbitals, which no threshold enters.

| t_cut_pno | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | −1.27218459 | 99.789% | 2.69e-3 | −1.36e-3 | −2.92e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 16.4 / 5.3 | 34.5 | 30.3 |
| 3.33e-7 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 1e-7 | −1.27361322 | 99.901% | 1.26e-3 | −1.36e-3 | −4.48e-4 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 29.0 / 10.8 | 46.8 | 50.1 |
| 1e-8 | −1.27435289 | 99.959% | 5.21e-4 | −1.36e-3 | −5.18e-5 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 45.7 / 23.8 | 59.7 | 90.8 |
| 1e-9 | −1.27447894 | 99.969% | 3.95e-4 | −1.36e-3 | −5.55e-6 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 63.9 / 47.8 | 75.0 | 178.9 |

**Read.** The PNO cutoff holds most of the error: at 1e-8 the
default's 1.90e-3 is down to 5.2e-4, for 2.5 times the time. `ΔE_PNO` corrects
the pair energies' truncation and not that of the couplings between pairs, so
what is left falls more slowly than `ΔE_PNO` does.

| t_cut_pairs | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | −1.26923613 | 99.558% | 5.64e-3 | −6.89e-2 | −3.78e-4 | −1.66e-3 | 0.00e0 | 73 / 117 / 135 / 0 | 26.8 / 18.9 | 40.5 | 29.4 |
| 1e-4 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 1e-5 | −1.27306149 | 99.858% | 1.81e-3 | −2.93e-4 | −1.33e-3 | −1.37e-5 | 0.00e0 | 237 / 61 / 27 / 0 | 19.0 / 3.4 | 40.5 | 47.1 |
| 1e-6 | −1.27310996 | 99.862% | 1.76e-3 | −1.41e-5 | −1.38e-3 | 0.00e0 | 0.00e0 | 298 / 27 / 0 / 0 | 15.8 / 0.1 | 40.5 | 53.7 |

**Read.** 1e-4 is where this stops mattering: tighter gains 1.4e-4 at most.
At 1e-3 more than half of the correlated pairs go to MP2 and the error
triples.

| t_cut_pairs_mp2 / t_cut_pairs | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | −1.27330057 | 99.877% | 1.57e-3 | 0.00e0 | −1.22e-3 | −1.66e-3 | 0.00e0 | 190 / 0 / 135 / 0 | 21.9 / 0.0 | 40.5 | 31.1 |
| 0.1 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 0.01 | −1.27293592 | 99.848% | 1.94e-3 | −1.65e-3 | −1.22e-3 | −1.37e-5 | 0.00e0 | 190 / 108 / 27 / 0 | 21.9 / 5.0 | 40.5 | 45.5 |

**Read.** This prototype's own choice, and the result hardly sees it: 3e-5 Eh
between 0.1 and 0.01. At 1 no pair is weak and the energy is nearer canonical
only because the crude energies, over smaller domains, overbind.

| t_cut_do | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | −1.27191337 | 99.768% | 2.96e-3 | −1.36e-3 | −1.21e-3 | −2.86e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 39.8 | 33.1 |
| 0.01 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 5e-3 | −1.27307151 | 99.859% | 1.80e-3 | −1.36e-3 | −1.22e-3 | −3.05e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.6 | 40.6 |

**Read.** Twice as loose costs 1.1e-3, twice as tight gains 1.0e-4: the default
is on the flat part.

| t_cut_mkn | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | −1.27309214 | 99.860% | 1.78e-3 | −1.36e-3 | −1.23e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.8 / 7.1 | 35.3 | 27.8 |
| 1e-3 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 1e-4 | −1.27296715 | 99.850% | 1.91e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 41.8 | 44.8 |

**Read.** The fitting domains are converged at the default: ten times tighter
moves the energy by 2.4e-6. The crude pass's cutoff stays at its own 0.1 here;
at 1 no atom reaches it, every fitting domain is empty, and `correlate` is an
error (`tests/pairs.rs`).

| singles_pno_scale | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | −1.27288469 | 99.844% | 1.99e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 24.2 | 32.8 |
| 0.03 | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| 1e-3 | −1.27301433 | 99.854% | 1.86e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 58.7 | 40.4 |

**Read.** The larger singles spaces matter little here, 1.3e-4 over the whole
range; the tightest adds a tenth to the time.

| preset | E_corr (Eh) | Recovery | E − canonical | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Strong / weak / dropped / prescreened | PNOs strong / weak | Singles | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Loose | −1.26747972 | 99.420% | 7.39e-3 | −6.88e-2 | −2.80e-3 | −1.62e-3 | 0.00e0 | 73 / 117 / 135 / 0 | 19.0 / 8.1 | 28.2 | 20.8 |
| Normal | −1.27296957 | 99.851% | 1.90e-3 | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 190 / 47 / 88 / 0 | 21.9 / 7.1 | 40.5 | 36.8 |
| Tight | −1.27434593 | 99.959% | 5.28e-4 | −2.94e-4 | −1.90e-4 | −1.39e-5 | 0.00e0 | 237 / 61 / 27 / 0 | 32.7 / 6.9 | 52.8 | 81.1 |

**Read.** Loose is wrong by 7.4e-3, most of it the pairs it leaves to MP2; Tight
reaches the accuracy of `t_cut_pno` = 1e-8 in a little less time.

### All-trans n-alkanes at the defaults

`cargo run --release --locked --bin dlpno_ccsd_scaling`. C12's and C16's
geometries come from mp2's `reference/alkanes.py` (`molecules.json`, which it
writes first; the binary runs its own SCF and needs nothing else). Their
canonical DF-CCSD is past an hour on the box and was not run.

| Alkane | AOs | E_corr (Eh) | Canonical (Eh) | Recovery | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | Iterations |
|---|---|---|---|---|---|---|---|---|---|
| C4 | 106 | −0.65010501 | −0.65088194 | 99.881% | −2.78e-4 | −4.96e-4 | 0.00e0 | 0.00e0 | 15 |
| C8 | 202 | −1.27296957 | −1.27487394 | 99.851% | −1.36e-3 | −1.22e-3 | −3.03e-4 | 0.00e0 | 15 |
| C12 | 298 | −1.89561677 | not run | — | −2.42e-3 | −1.94e-3 | −6.60e-4 | −1.16e-6 | 15 |
| C16 | 394 | −2.51826032 | not run | — | −3.48e-3 | −2.65e-3 | −1.02e-3 | −3.90e-6 | 16 |

| Alkane | Strong | Weak | Dropped | Prescreened | PNOs strong / weak | Singles | PAOs / pair | Aux / pair |
|---|---|---|---|---|---|---|---|---|
| C4 | 82 | 9 | 0 | 0 | 22.5 / 7.4 | 38.7 | 101 | 407 |
| C8 | 190 | 47 | 88 | 0 | 21.9 / 7.1 | 40.5 | 140 | 495 |
| C12 | 298 | 83 | 290 | 32 | 21.8 / 7.2 | 41.9 | 150 | 564 |
| C16 | 406 | 119 | 506 | 194 | 21.7 / 7.2 | 42.4 | 155 | 587 |

**Read.** Each four carbons add 108 strong pairs and about 36 weak ones: the kept
pairs are linear from C4 on, and the PNOs per pair do not grow. The domains
still do, slowly, and the dropped and prescreened pairs take the quadratic
rest.

| Alkane | orbitals | pairs | transform | blocks | iterations | total | (SCF) |
|---|---|---|---|---|---|---|---|
| C4 | 0.36 | 1.89 | 0.82 | 1.18 | 4.89 | **9.15** | 0.80 |
| C8 | 1.66 | 12.50 | 5.98 | 7.81 | 16.60 | **44.55** | 7.10 |
| C12 | 4.44 | 43.97 | 21.28 | 17.84 | 33.32 | **120.84** | 31.68 |
| C16 | 10.27 | 89.26 | 45.12 | 24.13 | 50.68 | **219.45** | 82.52 |

**Read.** The iterations are not the bottleneck past C8. At C16 the two
SC-LMP2 passes are 41% of the time and the transformation 21%, and neither
is linear yet: a pair's PAO and fitting domains still grow at these lengths.

| Alkane (GB) | `(i μ̃\|K)` | `(μ̃ ν̃\|K)` | `(i j\|K)` | pair blocks | metric factors | overlaps | doubles |
|---|---|---|---|---|---|---|---|
| C4 | 0.006 | 0.023 | 0.000 | 0.319 | 0.137 | 0.024 | 0.000 |
| C8 | 0.034 | 0.160 | 0.002 | 1.011 | 0.515 | 0.106 | 0.001 |
| C12 | 0.070 | 0.513 | 0.004 | 1.882 | 1.075 | 0.196 | 0.001 |
| C16 | 0.108 | 1.038 | 0.006 | 2.722 | 1.599 | 0.286 | 0.002 |

**Read.** The pair blocks with their metric factors are 4.3 GB of C16's 5.8,
and linear past C8. `(μ̃ ν̃|K)` grows faster than anything else stored and is
dropped once the blocks are made.

| Wall time ~ N_AO^k | k, fitted over C8 and up | k, the last two alone |
|---|---|---|
| total | 2.40 | 2.14 |
| one iteration | 1.59 | 1.27 |

**Read.** The total is between quadratic and cubic and one iteration below
quadratic. An exponent from two lengths and one run each is rough: an earlier
run of the same code gave 2.43 and 1.72 in the last column.

## Conventions

mp2's (its README, "Conventions"): atomic units, column-major arrays, the
tree's AO order, occupied indices over the valence LMOs. Amplitudes are the
spin-adapted closed-shell ones, `t_ij^ab = t_ji^ba`, a with i and b with j;
integrals are in Mulliken order, `(pq|rs)`.

## Dependencies

Fixed by #5731 for the whole milestone: `fb-dlpno-mp2` by path and the
crates it takes. `Cargo.lock` is mp2's with this package added.

## The close-out (#5744)

### What held

| Gate | Bar | Result | Test |
|---|---|---|---|
| Zero thresholds against canonical DF-CCSD | 1e-8 Eh | h2o 6.9e-10, h2o_dimer 6.8e-11, butane 1.2e-10 | `tests/energy.rs` |
| The dense oracle against the same, canonical orbitals and LMOs | 1e-8 Eh | at most 6.9e-10 | `tests/dense.rs` |
| Every dressed block and residual term in the pairs' own random bases against the oracle | 1e-10 | at most 5.8e-14 | `tests/dress.rs`, `tests/r2_*.rs`, `tests/r1.rs` |
| Pair energies at zero thresholds against a dense evaluation | 1e-10 Eh | 1.9e-15 | `tests/pairs.rs` |
| The separated dimer's gap at the defaults against the canonical one | 1e-7 Eh | 1.2e-8 | `tests/energy.rs` |
| Octane at the defaults | 99.7% to 100.1%, an estimate | 99.85% | `tests/energy.rs` |

**Bars restated during the run.** One. #5734's truncated transformation is
held to mp2's 1e-12 against the reference **cut by the same maps**, not
against the plain dense one, as mp2's own test has it.

**Decisions made without the user**, each reversible:

- `t_cut_pairs_mp2 = t_cut_pairs / 10`, which the paper's text available to us
  does not state (#5731); "Sweeps and scaling" has what it costs.
- A strong pair must pass `t_cut_pairs` in the crude and in the fine pass; a
  diagonal pair is always strong (#5735).
- A weak pair's energy is its SC-LMP2 energy in the whole PAO domain, so
  `ΔE_PNO` counts strong pairs only (#5735).
- A pair's blocks store `B_kl` only for l an end of the pair; no term reads
  the rest of #5736's square (#5736).
- `(ki|ac)` is in the target pair's PNOs, not pair ik's. With the other choice
  butane recovers 98.99% instead of 99.88% and every complete-basis test still
  passes, so `tests/energy.rs`' octane band is the only gate that sees it
  (#5740, `notes/r2_ring.md`).

**A defect the sweeps found (#5743).** With `t_cut_mkn` at 1e-2 and the crude
pass at 100 times that, no atom reached the crude cutoff: every fitting domain
was empty, every off-diagonal pair was dropped at an energy of zero, and the
run ended without an error at 56% recovery. An LMO with an empty PAO or fitting domain is
now an error (`tests/pairs.rs`).

**What was not built.**

- Integrals between two pairs' PNOs, `(ki|ac)` with a in PNO(ij) and c in
  PNO(kj), which would remove the largest projection error left in the ring
  term (`notes/r2_ring.md`).
- Shared intermediates: `ring_term` forms `t_il S K_kl` again for every j,
  about half of its products, and it is the largest term of an octane
  iteration by flop count.
- A linear-scaling start: the orbitals, the pair stage and the
  transformation, not the iterations, take most of C16's time ("Sweeps and
  scaling").

### The port plan

A DLPNO-CCSD energy step over the DF-RHF (`docs/step.md`). The host holds the
sparse maps and the batch bookkeeping, integer work; the card does per-pair
dense products and factorizations, whose sizes differ from pair to pair: the
**ragged batch**, blocks grouped by size, each group one strided launch.

| Stage | Where | On the card it is | What it needs that the tree lacks |
|---|---|---|---|
| orbitals, PAOs, DOIs | card | localization, `gemm`, AO values on a grid | a Foster–Boys criterion, the AO-on-grid kernel |
| maps, domains, prescreening, lists | host | — | nothing |
| `(i μ̃\|K)`, `(μ̃ ν̃\|K)`, `(i j\|K)` | card | three-center launches over lists, then ragged `gemm` | an **unfitted, list-restricted** entry to the three-center kernels: `EriManager` returns the globally fitted B |
| the two SC-LMP2 passes, PNOs | card | per pair Cholesky and solve (metric), symmetric eigenproblems (PAO domain, pair density), `gemm` | batched Cholesky and `trsm`; a batched `syevd` past `jacobi`'s 64 |
| blocks, overlaps | card | the same Cholesky and solve, ragged `gemm` | the same |
| dressing, ladder, exchange part | card, dealt by pair | ragged `gemm` | nothing past the ragged batch |
| pair-coupling terms | card | many `gemm`s of about 20 × 20, stacked over k and l | nothing past the ragged batch |
| DIIS, the energy's sums | card, host | `fb-recipes`' DIIS ring | nothing |

**Memory.** "Sweeps and scaling" has each stored quantity at octane and at
C16. The pair blocks with their metric factors are most of it, and a residual
pass reads each pair's once, so past a card's grant they stage from the host
pair by pair. `(μ̃ ν̃|K)` is second and need not be held at all: it is made one
aux shell at a time and read only by the blocks. The overlaps are read by
every coupling term and stay resident.

**The order**, each an issue outside this milestone, labelled `cc`:

1. [#5949](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5949), the design of record, docs/dlpno_ccsd.md, a DLPNO-CCSD energy step over the DF-RHF.
2. [#5950](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5950), ragged batches: a size-grouping planner, batched gemm over it, batched Cholesky and triangular solve.
3. [#5951](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5951), the host half: sparse maps, domains, prescreening and the pair lists.
4. [#5952](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5952), Foster–Boys LMOs, PAOs and differential overlaps on the card.
5. [#5954](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5954), the sparse three-index transformations on the card, unfitted and list-restricted.
6. [#5955](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5955), the pair stage: two SC-LMP2 passes, the PNOs and the pair classes.
7. [#5957](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5957), each pair's fitted blocks, the singles spaces and the overlaps, held or staged.
8. [#5958](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5958), the T1 dressing and the particle–particle ladder on the card.
9. [#5959](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5959), the pair-coupling terms on the card: one-index, hole–hole, ring and singles.
10. [#5960](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5960), the DLPNO-CCSD solve and its step.

### What (T) needs

A DLPNO-(T) over triples ijk builds, for each, a domain from its three pairs,
its TNOs from their densities, and `W` from integrals in that space. From this
crate it reads:

- the converged `t2` of the strong pairs and `t1`, in their spaces;
- the weak pairs' SC-LMP2 amplitudes, since a triple with a weak pair in it can
  still count;
- `Bases`: the pairs, each pair's space over its PAOs and its energies, the
  overlaps, and `Space::overlap` for one with a TNO space;
- `Pairs`: the class of each pair, to prescreen the triples, with the domains
  and maps behind it;
- readers of the unfitted integrals over **any** list, not the pair blocks: a
  triple's domain is the union of three pairs', so `(i μ̃|K)`
  (`Pairs::transformed`), `(μ̃ ν̃|K)` and `(i j|K)` (`PairIntegrals`), which
  `correlate` drops, and the metric (`Orbitals`).

So `energy::converge` returns the state beside the energy (#6197), with the
whole `Equations`, whose `bases` are above, since the gradient reads the rest:

```rust
pub struct Converged {
    pub energy: Energy,
    pub pairs: Pairs,
    pub like: PairIntegrals,
    pub equations: Equations,
    pub amplitudes: Amplitudes,
}

pub fn converge(orbitals: &Orbitals, thresholds: &CcsdThresholds) -> Result<Converged>;
```
