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

## Conventions

mp2's (its README, "Conventions"): atomic units, column-major arrays, the
tree's AO order, occupied indices over the valence LMOs. Amplitudes are the
spin-adapted closed-shell ones, `t_ij^ab = t_ji^ba`, a with i and b with j;
integrals are in Mulliken order, `(pq|rs)`.

## Dependencies

Fixed by #5731 for the whole milestone: `fb-dlpno-mp2` by path and the
crates it takes. `Cargo.lock` is mp2's with this package added.
