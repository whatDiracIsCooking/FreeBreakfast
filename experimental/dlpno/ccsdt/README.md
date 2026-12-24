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
this crate's own `reference/data/`. Propane's run is not finished: it has
its SCF golden and no DF-CCSDT energies yet. `reference/data/README.md` has the rest.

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
