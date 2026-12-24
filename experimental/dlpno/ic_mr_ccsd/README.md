# dlpno/ic_mr_ccsd — local internally contracted multireference CCSD, on the host

Milestone 127's prototype: the energy of one singlet over a CASSCF
reference, the reference's CI vector relaxed, in plain Rust over `../ccsd`
(`fb-dlpno-ccsd`) and `../mp2` (`fb-dlpno-mp2`). `../README.md`, "What a
multireference adds", is the method's digest. In progress.

**Decided.** The method is the icMRCCSD
[`../../ic_mr_ccsd`](../../ic_mr_ccsd/README.md) recommends (its
`note/ic_mr_ccsd.md` and `note/verdict.md`), with one difference: the terms
with no active label are complete closed-shell CCSD, not cut at the second
commutator. That closed-shell part is `../ccsd`'s own code; the terms with an
active label are made dense, from generated term lists, for the LMOs near the
active space alone. At most four active orbitals, frozen core, cc-pVDZ-JKFIT.
Out: open shells, several states, triples, gradients.

No local icMRCCSD program or number was found, so the gates are (1) zero
thresholds equal the dense method over the same fitting set, (2) the residual
in complete spaces equals the dense one at random inputs, and (3) the
truncated active part equals the complete one, projected.

A cargo package of its own outside the workspace (`fb-dlpno-ic-mr-ccsd`), so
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
| `thresholds` | `MrThresholds`: ccsd's thresholds, the region's and the metric's, the defaults and `zero()` | `tests/thresholds.rs` | #6310 |
| `goldens` | the DF-CASSCF orbitals and CI vectors of nine cases (`reference/data/README.md`), and their reader | `tests/goldens.rs`: shapes, orthonormality; the generator's `--check` | #6312 |
| `plan` | the generated equations as data, and their reader | the generator's own `--check` against `contracted.py` | #6313 |
| `execute` | the plan run over dense tensors, under a memory cap | committed arrays at random tensors; capped against whole | #6316, #6320 |
| `active` | the active density matrices to rank 5, an operator on the CI vector and its right root | `rdm.py`'s and `terms/heff.py`'s arrays | #6315 |
| `basis` | the metric, its cut, and the maps to and from orthogonal amplitudes | `metric.py`'s blocks and kept counts | #6318 |
| `reference` | the local orbitals of a CASSCF and the closed-shell part of the energy | the reference energy; the dense closed-shell CCSD | #6319 |
| `region` | the LMOs near the active space, one virtual space for them, and their integrals | the dense integrals, rotated; a direct fit | #6321 |
| `first_order` | each LMO's pair energy with the active space, and the region it chooses | the dense first-order energies; nesting | #6322 |
| `spaces` | the natural orbitals of every class with a virtual label | the dense densities; orthonormality, nesting | #6324 |
| `residual` | the closed-shell and the active part together, in the natural orbitals | the dense residual; the complete one, projected | #6325 |
| `effective` | the energy and the effective Hamiltonian of the CAS | the dense ones at random amplitudes | #6323 |
| `solve` | the amplitudes and the relaxed CI vector | the dense energies and kept counts | #6326 |
| `energy` | the pipeline end to end | the dense method at zero thresholds; `dlpno_ccsd` with no active space | #6327 |

The dense method they are held to is `reference/closed.py` and
`reference/dense.py` (#6317), over `../../ic_mr_ccsd`; `notes/method.md` says
which equations it solves, how far they were checked, and its energies.

## The thresholds

`thresholds::MrThresholds::default()`; the ones not listed are ccsd's (its
README, "The thresholds").

| Threshold | Default | What it cuts |
|---|---|---|
| `ccsd.mp2.t_cut_pno` | 1e-7 | every natural-orbital space, by occupation (ccsd's own default is 3.33e-7) |
| `ccsd.singles_pno_scale` | 0.03 | the one-virtual spaces V(i), V(A) and V(ij), × `t_cut_pno` |
| `t_cut_active` | 1e-4 Eh | an LMO whose first-order pair energy with the active space is below it stays out of the region |
| `eta` | 1e-4 | the metric's cut: a function is kept over 2η, absolute, over the shifted doubles |

`zero()` sets every local cutoff to 0. It keeps the scales, `s_cut` and
`eta`: the metric's cut is part of the method, not a local truncation.

## Accuracy

`src/bin/mr_sweeps.rs` (#6328), against the dense method's relaxed energies:
E_corr −0.5370187628 hartree in `butadiene`, CAS(4,4), −0.3838075687 in `butene`
and −0.5892631356 in `hexene`, both CAS(2,2). One threshold moves, every other is at
its default. Energies in hartree; recovery is of E_corr. Nothing here is gated.
`notes/sweeps.md` has the counts of each run and how the edge is measured.

```bash
RAYON_NUM_THREADS=4 cargo run --release --locked --bin mr_sweeps -- <case> <sweep>
```

The seconds leave out the orbitals. The box is a 4-core cloud box, no GPU, 4 rayon
threads, one run each, **other work on it throughout** (load average 5 to 10): the
same `butadiene` run took 106 to 323 s, so they order nothing. The longest
invocation took 18 minutes.

**The defaults are kept**, by the rows of 1e-7, 0.03, 1e-4 and 1e-4 below.

### `butadiene`, one threshold at a time

| t_cut_pno | E_corr | Recovery | E − dense | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | −0.53648624 | 99.901% | 5.33e-4 | −0.3236427 | −0.2119912 | −1.29e-4 | −5.70e-4 | −1.54e-4 | 0.00e0 | 0.00e0 | 0.00e0 | 33 | 200 |
| 1e-7 | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 210 |
| 1e-8 | −0.53693160 | 99.984% | 8.72e-5 | −0.3244656 | −0.2123287 | −1.29e-4 | −6.57e-6 | −1.80e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 325 |
| 1e-9 | −0.53697229 | 99.991% | 4.65e-5 | −0.3244780 | −0.2123648 | −1.29e-4 | −5.18e-7 | −9.33e-8 | 0.00e0 | 0.00e0 | 0.00e0 | 37 | 332 |

**Read.** 1e-7 has 1.9e-4 left, for 5.3e-4 at 1e-6. 1e-8 halves it, with 1.6 times the
amplitudes; that is Tight's.

| singles_pno_scale | E_corr | Recovery | E − dense | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | −0.53673080 | 99.946% | 2.88e-4 | −0.3243509 | −0.2121545 | −1.29e-4 | −7.21e-5 | −2.44e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 33 | 276 |
| 0.1 | −0.53680947 | 99.961% | 2.09e-4 | −0.3243456 | −0.2122429 | −1.29e-4 | −7.21e-5 | −1.99e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 33 | 291 |
| 0.03 | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 286 |
| 0.01 | −0.53683171 | 99.965% | 1.87e-4 | −0.3243465 | −0.2122647 | −1.29e-4 | −7.21e-5 | −1.95e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 242 |

**Read.** The scale is V(ij)'s too. From 1 to 0.03 it is worth 9.5e-5, from there to
0.01 5.7e-6.

| t_cut_pairs | E_corr | Recovery | E − dense | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | −0.53555257 | 99.727% | 1.47e-3 | −0.3117812 | −0.2122037 | −1.14e-2 | −2.75e-5 | −1.96e-5 | −1.29e-4 | 0.00e0 | 0.00e0 | 34 | 273 |
| 1e-4 | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 323 |
| 1e-5 | −0.53685421 | 99.969% | 1.65e-4 | −0.3244970 | −0.2122600 | 0.00e0 | −7.77e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 200 |

**Read.** 1e-3 leaves half of the pairs to MP2 and costs 1.3e-3. 1e-5 makes every pair
strong and gains 2.8e-5.

| t_cut_do | E_corr | Recovery | E − dense | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | −0.53680827 | 99.961% | 2.10e-4 | −0.3243286 | −0.2122592 | −1.29e-4 | −7.20e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 132 |
| 0.01 | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 131 |
| 5e-3 | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 139 |

**Read.** The domains cost nothing here: at 1e-2 they are whole already, as far as
the energy shows. The preset moves it as ccsd's does.

### The region

`t_cut_active` in `butene` (11 LMOs) and `hexene` (17). The fifth column is the
error of the region alone, against every LMO in it (0) at the same other cutoffs.

`butene`:

| t_cut_active | E_corr | Recovery | E − dense | E − every LMO's | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | −0.38356020 | 99.936% | 2.47e-4 | 0.00e0 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 19 |
| 1e-6 | −0.38356020 | 99.936% | 2.47e-4 | 0.00e0 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 18 |
| 1e-5 | −0.38356020 | 99.936% | 2.47e-4 | 0.00e0 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 18 |
| 3e-5 | −0.38356020 | 99.936% | 2.47e-4 | 0.00e0 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 20 |
| 1e-4 | −0.38356020 | 99.936% | 2.47e-4 | 0.00e0 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 21 |
| 3e-4 | −0.38369280 | 99.970% | 1.15e-4 | −1.33e-4 | −0.3188637 | −0.0639378 | −2.74e-4 | −3.95e-5 | −5.40e-6 | 0.00e0 | 0.00e0 | −5.72e-4 | 29 | 15 |
| 1e-3 | −0.38357315 | 99.939% | 2.34e-4 | −1.30e-5 | −0.3193027 | −0.0589765 | −2.74e-4 | −3.95e-5 | −3.23e-6 | 0.00e0 | 0.00e0 | −4.98e-3 | 27 | 14 |

`hexene`:

| t_cut_active | E_corr | Recovery | E − dense | E − every LMO's | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | −0.58870355 | 99.905% | 5.60e-4 | 0.00e0 | −0.5229842 | −0.0648923 | −6.58e-4 | −9.17e-5 | −1.13e-5 | −6.57e-5 | 0.00e0 | 0.00e0 | 33 | 60 |
| 1e-6 | −0.58870355 | 99.905% | 5.60e-4 | 0.00e0 | −0.5229842 | −0.0648923 | −6.58e-4 | −9.17e-5 | −1.13e-5 | −6.57e-5 | 0.00e0 | 0.00e0 | 33 | 61 |
| 1e-5 | −0.58870725 | 99.906% | 5.56e-4 | −3.70e-6 | −0.5229912 | −0.0648651 | −6.58e-4 | −9.17e-5 | −1.07e-5 | −6.57e-5 | 0.00e0 | −2.46e-5 | 32 | 51 |
| 3e-5 | −0.58872157 | 99.908% | 5.42e-4 | −1.80e-5 | −0.5230157 | −0.0647229 | −6.58e-4 | −9.17e-5 | −8.47e-6 | −6.57e-5 | 0.00e0 | −1.59e-4 | 32 | 41 |
| 1e-4 | −0.58872157 | 99.908% | 5.42e-4 | −1.80e-5 | −0.5230157 | −0.0647229 | −6.58e-4 | −9.17e-5 | −8.47e-6 | −6.57e-5 | 0.00e0 | −1.59e-4 | 32 | 42 |
| 3e-4 | −0.58883678 | 99.928% | 4.26e-4 | −1.33e-4 | −0.5231163 | −0.0641506 | −6.58e-4 | −9.17e-5 | −6.07e-6 | −6.57e-5 | 0.00e0 | −7.48e-4 | 29 | 37 |
| 1e-3 | −0.58872915 | 99.909% | 5.34e-4 | −2.56e-5 | −0.5235646 | −0.0591459 | −6.58e-4 | −9.17e-5 | −3.46e-6 | −6.57e-5 | 0.00e0 | −5.20e-3 | 27 | 31 |

**Read.** At the default R is 11 LMOs of either molecule and costs `hexene` −1.8e-5; at
3e-4 it is −1.3e-4 in both. The error is of the other sign than the rest, so the
one to the dense method is smaller at 3e-4 and is no reason for it. Nor is the
small one at 1e-3, a cancellation:

| | LMOs in R | ΔE_active | E(R) − E(every LMO) | of it the outer pairs' active part | the rest |
|---|---|---|---|---|---|
| `butene`, 1e-3 | 5 of 11 | −4.98e-3 | −1.30e-5 | −4.58e-4 | 4.46e-4 |
| `butene`, 3e-4 | 8 of 11 | −5.72e-4 | −1.33e-4 | −1.53e-4 | 2.08e-5 |
| `hexene`, 1e-3 | 5 of 17 | −5.20e-3 | −2.56e-5 | −4.67e-4 | 4.42e-4 |
| `hexene`, 3e-4 | 8 of 17 | −7.48e-4 | −1.33e-4 | −1.76e-4 | 4.30e-5 |
| `hexene`, 1e-4 | 11 of 17 | −1.59e-4 | −1.80e-5 | −4.83e-5 | 3.03e-5 |
| `hexene`, 1e-5 | 14 of 17 | −2.46e-5 | −3.70e-6 | −9.65e-6 | 5.94e-6 |

**A pair with an end outside R takes no active part.** That is most of the error at
3e-4 and at 1e-4. At the default it is −4.8e-5 in `hexene`, under the 1e-4 at which
it was to be put right. The rest is what the outer LMOs' active classes do past
`ΔE_active`, of the other sign.

### The presets

ccsd's multiples: `t_cut_pno` × 10, 1, 0.1; `t_cut_do` × 2, 1, 0.5; `t_cut_pairs`
× 10, 1, 0.1; and `t_cut_active` as `t_cut_pairs`. Normal is the defaults.

| Case | Preset | E_corr | Recovery | E − dense | E_CCSD | E_active | E_weak | ΔE_PNO, strong | ΔE_PNO, active | ΔE_crude | ΔE_DIP | ΔE_active | Updates | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `butadiene` | Loose | −0.53533738 | 99.687% | 1.68e-3 | −0.3114911 | −0.2119455 | −1.14e-2 | −2.26e-4 | −1.54e-4 | −1.29e-4 | 0.00e0 | 0.00e0 | 33 | 105 |
| `butadiene` | Normal | −0.53682598 | 99.964% | 1.93e-4 | −0.3243464 | −0.2122590 | −1.29e-4 | −7.21e-5 | −1.96e-5 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 106 |
| `butadiene` | Tight | −0.53696543 | 99.990% | 5.33e-5 | −0.3246254 | −0.2123305 | 0.00e0 | −7.67e-6 | −1.80e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 34 | 119 |
| `butene` | Loose | −0.38135135 | 99.360% | 2.46e-3 | −0.3061514 | −0.0588917 | −1.09e-2 | −1.37e-4 | −2.26e-5 | −2.75e-4 | 0.00e0 | −4.98e-3 | 25 | 10 |
| `butene` | Normal | −0.38356020 | 99.936% | 2.47e-4 | −0.3187426 | −0.0644966 | −2.74e-4 | −3.95e-5 | −7.24e-6 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 20 |
| `butene` | Tight | −0.38375486 | 99.986% | 5.27e-5 | −0.3192155 | −0.0645341 | 0.00e0 | −4.54e-6 | −6.65e-7 | 0.00e0 | 0.00e0 | 0.00e0 | 32 | 24 |
| `hexene` | Loose | −0.58459789 | 99.208% | 4.67e-3 | −0.4965669 | −0.0590496 | −2.28e-2 | −2.43e-4 | −2.40e-5 | −7.24e-4 | 0.00e0 | −5.20e-3 | 26 | 23 |
| `hexene` | Normal | −0.58872157 | 99.908% | 5.42e-4 | −0.5230157 | −0.0647229 | −6.58e-4 | −9.17e-5 | −8.47e-6 | −6.57e-5 | 0.00e0 | −1.59e-4 | 32 | 62 |
| `hexene` | Tight | −0.58912216 | 99.976% | 1.41e-4 | −0.5240854 | −0.0649315 | −6.64e-5 | −1.30e-5 | −1.30e-6 | 0.00e0 | 0.00e0 | −2.46e-5 | 33 | 93 |

**Read.** Tight is within 1.5e-4 and at least 99.976%, with about a
quarter of Normal's error. Loose is wrong by 1.7e-3 to 4.7e-3; in `butadiene` 1.3e-3 of its
1.5e-3 over Normal are the pairs it leaves to MP2.

## Curves

Not measured yet (#6329).

## Scaling

Not measured yet (#6330).

## Conventions

mp2's and ccsd's (their READMEs, "Conventions"): atomic units, column-major
arrays, the tree's AO order, Mulliken integrals `(pq|rs)`. i, j are LMOs, t,
u, v, w active orbitals, r, s virtual ones; the classes are named as
`../../ic_mr_ccsd` names them.

## Dependencies

`Cargo.toml` fixes the whole milestone's set, so a later module edits neither
it nor `Cargo.lock`. It is ccsd's, with `fb-host-scf` for the generalised
Fock matrix and `flate2` for the gzipped plan. None links `wwr-sys` or a
kernel library.
