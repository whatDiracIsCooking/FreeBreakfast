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

Of what it is for: ethylene twisted and a double bond pulled, against the dense
method, which is this pipeline at zero thresholds (`notes/curves.md`, with every
setting's counts). Errors in microhartree, local less dense, every solve
converged but where marked. Defaults, and tight: `t_cut_pno` 1e-8,
`t_cut_active` 1e-5, every other cutoff at its default, so not the preset above. **Free**: every choice made anew at each point. **Held**:
the region, the pairs' classes and every space's size the same along the curve,
at the most any point of the free run has.

| Ethylene, cc-pVDZ | Defaults, free | held | Tight, free | held | DLPNO-CCSD, defaults |
|---|---|---|---|---|---|
| 0° | 57.7 | 32.9 | 23.5 | 10.0 | 4,253 |
| 10° | 57.1 | 32.4 | 17.1 | 9.9 | 4,294 |
| 20° | 52.7 | 29.8 | 10.9 | 9.4 | 4,407 |
| 30° | 47.5 | 28.5 | 10.8 | 6.4 | 4,642 |
| 40° | 38.9 | 26.7 | 4.9 | 3.8 | 5,052 |
| 50° | 35.6 | 24.6 | 4.2 | 3.3 | 5,719 |
| 60° | 30.9 | 23.6 | 6.2 | 2.5 | 6,928 |
| 70° | 17.0 | 12.8 | 4.5 | 3.1 | 9,389 |
| 80° | 14.8 | 13.6 | 6.2 | 2.1 | 15,394 |
| 90° | 37.9 | 13.8 | 34.4 | 3.0 | 103,855 |

| 1-Butene, 6-31G, bond × | Defaults, free | held | Tight, free | held | DLPNO-CCSD, defaults |
|---|---|---|---|---|---|
| 1.00 | 247.4 | 194.6 | 116.8 | 76.7 | 3,063 |
| 1.15 | 261.6 | 174.4 | 138.0 | 68.1 | 4,820 |
| 1.30 | 238.9 | 165.5 | 132.1 | 63.9 | 7,285 |
| 1.45 | 240.5 | 159.1 | 137.8 | 61.8 | 10,284 |
| 1.60 | 249.5 | 179.9 | 138.4 | 77.3 | 13,514 |
| 1.75 | 66.8 | 171.0 | 112.3 | 62.6 | 14,077 |
| 1.90 | 15.1 | 183.3 | 102.7 | 61.2 | 12,165 |
| 2.05 | −52.8 | 195.6 | 102.6 | 59.2 | 7,924 |
| 2.20 | −189.7 | 223.8 | 98.2 | 65.7 | not converged |

A **jump** is a step less the mean of the two beside it, as
`../../ic_mr_ccsd/note/verdict.md` has it, where the metric cut's own is 25 on
water's stretch. The dense method keeps the same functions at every point of a
curve, so none of these is the metric's.

| | Mean | Spread | Largest step | Largest jump | Made by | Under 25 |
|---|---|---|---|---|---|---|
| Ethylene, defaults, free | 39.0 | 42.9 | 23.1 | 10.6, 60° to 70° | `t_cut_mkn` in part | yes |
| held | 23.9 | 20.1 | 10.8 | 10.8, 60° to 70° | `t_cut_mkn` in part | yes |
| tight, free | 12.3 | 30.2 | 28.2 | 11.6, 70° to 80° | `t_cut_pno`, at 90° | yes |
| held | 5.3 | 7.9 | 2.9 | 1.8, 70° to 80° | | yes |
| Butene, defaults, free | 119.7 | 451.4 | 182.7 | **161.3**, 1.60 to 1.75 | `t_cut_active` | **no** |
| held | 183.0 | 64.7 | 28.3 | **28.4**, 1.45 to 1.60 | `t_cut_mkn` | **no** |
| tight, free | 119.9 | 40.2 | 26.2 | 21.6, 1.60 to 1.75 | `t_cut_mkn` | yes |
| held | 66.3 | 18.0 | 15.5 | 24.0, 1.45 to 1.60 | `t_cut_mkn` | yes |

- **At the defaults the region can jump.** Between 1.60 and 1.75 two of butene's
  11 LMOs leave it and their first-order energy, −0.36 millihartree, takes the
  place of the solve's: 0.16 millihartree too low there and 0.46 at 2.20. At `t_cut_active` 1e-5 none leaves. A curve is
  to hold the region, or be tight in it.
- **The largest jump that holding does not remove is the fitting domain's.**
  With `t_cut_mkn` at 0 butene's held jumps are 3.5 at the defaults and 1.7
  tight. Nothing holds the domains along a curve yet.
- **Ethylene's last step, 80° to 90°, is 23 at the defaults and 28 tight**, and
  as the end of the curve it has no jump. At 90° the symmetry leaves orbitals of
  W(A) no first-order occupation (`notes/spaces.md`); held, the step is under 1.
- **DLPNO-CCSD on the RHF orbitals** is 4 to 104 millihartree off on the twist and
  3 to 14 on the stretch, where it finds no solution at 2.20.

The box: 4 shared cloud cores, no GPU, 15 GB, two threads, other runs beside it.
A point took 7 to 14 s (ethylene) and 25 to 65 s (butene) at the defaults, all of
it 71 minutes:

```bash
cargo run --release --locked --bin mr_curve -- [ethylene_twist | butene_stretch]
```

The dense energies were compared with `reference/dense.py`'s at five of the 19
points, 0°, 10° and 80°, and 1.00 and 2.20: within 2.7e-11 hartree.

## Scaling

`src/bin/mr_scaling.rs` (#6330): all-trans 1-alkenes C4, C6, C8 and C12 in cc-pVDZ,
CAS(2,2), at the defaults, and beside each `dlpno_ccsd` at the same thresholds on
the n-alkane of as many carbons. The binary's first lines say how to make the
orbitals, which are not committed.

```bash
RAYON_NUM_THREADS=4 cargo run --release --locked --bin mr_scaling -- [--dir <directory>] <carbons>
```

One run a length, a process each, on a 4-core cloud box (Xeon, 2.10 GHz, 16 GB, no
GPU), 4 rayon threads, nothing else running: the load average of 2.7 to 3.1 as
each began is the build's or the run's before it. Seconds are of that box, not a
benchmark. No dense energy was made at these sizes, so nothing here is an error.

### The region

| | LMOs | R | n_R | Aux of R | Strong | Weak | Dropped | Prescreened |
|---|---|---|---|---|---|---|---|---|
| C4 | 11 | 11 | 79 | 464 | 60 | 6 | 0 | 0 |
| C6 | 17 | 11 | 119 | 627 | 114 | 21 | 18 | 0 |
| C8 | 23 | 11 | 158 | 627 | 168 | 40 | 68 | 0 |
| C12 | 35 | 11 | 167 | 627 | 276 | 76 | 255 | 23 |

**Read.** R is 11 LMOs from C4 on and its fitting functions are 627 from C6 on. n_R is
the last to stop: it is every virtual orbital to C6, all but one at C8, and 167 of
239 at C12. C8 to C12 adds 9, so it has nearly stopped and is not shown to have.
The strong pairs are linear, 27 a carbon.

| | PNO(ij) | PNO(ij), weak | V(i) | V(A) | V(ij) | W(i) | W(A) |
|---|---|---|---|---|---|---|---|
| C4 | 28.3 (37) | 10.0 (14) | 43.2 (57) | 56.0 (56) | 48.4 (66) | 31.1 (40) | 38.0 (38) |
| C6 | 28.5 (39) | 10.3 (15) | 46.4 (63) | 56.0 (56) | 52.2 (74) | 31.5 (40) | 38.0 (38) |
| C8 | 28.7 (40) | 10.5 (16) | 47.2 (63) | 56.0 (56) | 52.2 (75) | 31.5 (40) | 38.0 (38) |
| C12 | 28.7 (40) | 10.7 (16) | 49.0 (63) | 56.0 (56) | 52.3 (75) | 31.5 (40) | 38.0 (38) |

**Read.** The spaces do not grow with the length: V(A) and W(A) are the same from C4,
the rest from C6 or C8, but for V(i)'s mean.

### The energy

Hartree.

| | AOs | `⟨0\|H\|0⟩` | E_corr | E_CCSD | E_active | E_weak | ΔE_PNO | ΔE_crude | ΔE_DIP | ΔE_active | `\|⟨c\|c⁰⟩\|` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 96 | −156.1403686 | −0.5929016 | −0.4829474 | −0.1096305 | −1.8e-4 | −1.4e-4 | 0.0e0 | 0.0e0 | 0.0e0 | 0.999223 |
| C6 | 144 | −234.2130502 | −0.9045327 | −0.7935985 | −0.1097350 | −5.9e-4 | −2.8e-4 | −9.2e-5 | 0.0e0 | −2.4e-4 | 0.999224 |
| C8 | 192 | −312.2855071 | −1.2161313 | −1.1043475 | −0.1097511 | −1.1e-3 | −4.1e-4 | −2.4e-4 | 0.0e0 | −2.5e-4 | 0.999224 |
| C12 | 288 | −468.4303551 | −1.8391675 | −1.7256877 | −0.1097558 | −2.2e-3 | −6.9e-4 | −5.9e-4 | −7.0e-7 | −2.6e-4 | 0.999224 |

**Read.** E_active moves by 1.0e-4 from C4 to C6, by 1.6e-5 to C8 and by 4.7e-6 to C12, and
ΔE_active and c's overlap have settled too. The rest grows with the chain, the
closed-shell part's corrections among them.

### Seconds

| | Macro-iterations | Evaluations | closed-shell part | active part | the rest | active part's share |
|---|---|---|---|---|---|---|
| C4 | 7 | 40 | 0.22 | 0.70 | 0.12 | 67% |
| C6 | 7 | 39 | 0.60 | 4.29 | 0.05 | 87% |
| C8 | 7 | 39 | 1.25 | 11.90 | 0.10 | 90% |
| C12 | 7 | 39 | 2.13 | 12.61 | 0.09 | 85% |

**Read.** The active part is most of an iteration at every length: 67% at C4, 90% at C8
and 85% at C12, where it has nearly stopped (11.9 to 12.6 s) and the closed-shell
part grows on. C4 has the whole program and the others the capped one, which
makes the integrals again in every evaluation. "The rest" is the
fixed nodes at each c, H_eff and DIIS.

| | reference | pairs | first order | spaces | region | transform | blocks | programs | iterations | total |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0.52 | 1.52 | 2.20 | 0.04 | 0.75 | 0.71 | 0.72 | 1.44 | 41.73 | **49.6** |
| C6 | 1.38 | 4.07 | 12.08 | 0.06 | 1.69 | 1.90 | 2.62 | 3.95 | 192.41 | **220.2** |
| C8 | 3.79 | 12.14 | 36.25 | 0.09 | 4.00 | 4.89 | 6.69 | 5.14 | 516.70 | **589.7** |
| C12 | 11.11 | 32.48 | 72.17 | 0.08 | 6.16 | 14.56 | 13.28 | 4.46 | 578.20 | **732.5** |

**Read.** From C8 to C12 the total goes as N_AO^0.5, one evaluation's closed-shell part as
N^1.3 and all before the iterations as N^1.9. The last includes the first order,
N^1.7 and half of it, which has not stopped growing: that it is made in the
domains does not make it constant to C12. Fitted over C6 to C12 the total is
N^1.7, but no one power fits a part that grows as n_R^3.6 (C6 to C8) and then
stops. Two lengths and one run each make these rough.

| | Strong pairs | PNOs of one | pairs | transform | blocks | an evaluation | the alkane's updates | the alkane's total |
|---|---|---|---|---|---|---|---|---|
| C4 | 60 / 82 | 28.3 / 29.0 | 1.52 / 1.61 | 0.71 / 0.69 | 0.72 / 0.92 | 0.22 / 0.34 | 15 | 9.0 |
| C6 | 114 / 136 | 28.5 / 29.1 | 4.07 / 5.07 | 1.90 / 2.43 | 2.62 / 3.44 | 0.60 / 0.82 | 16 | 25.5 |
| C8 | 168 / 190 | 28.7 / 29.0 | 12.14 / 10.84 | 4.89 / 5.05 | 6.69 / 5.99 | 1.25 / 1.18 | 16 | 43.2 |
| C12 | 276 / 298 | 28.7 / 29.0 | 32.48 / 33.42 | 14.56 / 14.87 | 13.28 / 13.25 | 2.13 / 2.23 | 17 | 105.6 |

**Read.** ccsd's part costs what ccsd on the alkane costs: an evaluation 0.6 to 0.7 of
the alkane's at C4 and C6, which has two more LMOs, and within 6% at C8 and C12; the
pairs, the transformation and the blocks within 12% from C8. But there are 39 or 40
evaluations for the alkane's 16 to 18, as c is relaxed, and the active part is on
top, so the whole is 5.5 times the alkane's run at C4, 14 at C8 and 7 at C12.

### Work

What the active part does in an evaluation of the residual, from its program at the region's
sizes (`Program::work`), a multiplication and an addition counted as two flops. The
binary prints this table too; here it was made after the runs, at their
sizes.

| | n_R | Aux of R | nodes | matrix products | flops | flops a product |
|---|---|---|---|---|---|---|
| C4 | 79 | 464 | 2342 | 16634 | 7.00e10 | 4.2e6 |
| C6 | 119 | 627 | 2378 | 16670 | 4.36e11 | 2.6e7 |
| C8 | 158 | 627 | 2378 | 16670 | 1.23e12 | 7.4e7 |
| C12 | 167 | 627 | 2378 | 16670 | 1.51e12 | 9.0e7 |

**Read.** The number of products is the plan's and does not change with the length; what a
product does grows with n_R. The mean hides how uneven they are: from C6 on, making
`[vv|vv]` again from B in every evaluation is about half of the flops (3.6e11 of 6.9e11
multiplications at (10, 2, 150), `notes/execute.md`), and a product that is made in
slabs of 32 orbitals is counted once. Over the time above it is 100 to 120 Gflop/s
on the four cores.

### Memory

| | `(i μ̃\|K)` | `(μ̃ ν̃\|K)` | `(i j\|K)` | pair blocks | overlaps | amplitudes | B of R | R's overlaps | active, fixed | active, peak | process, peak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0.004 | 0.017 | 0.000 | 0.384 | 0.021 | 0.001 | 0.031 | 0.007 | 0.890 | 1.453 | 2.31 |
| C6 | 0.013 | 0.058 | 0.001 | 1.033 | 0.072 | 0.001 | 0.087 | 0.012 | 0.645 | 1.469 | 3.85 |
| C8 | 0.029 | 0.138 | 0.002 | 1.770 | 0.146 | 0.002 | 0.147 | 0.016 | 1.291 | 2.784 | 6.87 |
| C12 | 0.067 | 0.463 | 0.004 | 3.486 | 0.303 | 0.002 | 0.163 | 0.017 | 1.484 | 3.235 | 9.86 |

**Read.** The active part stops with n_R, at 3.2 GB. The pair blocks grow as N^1.7 from C8
to C12, where they are the largest. "Active, fixed" is partly in "active, peak", and
`(μ̃ ν̃|K)` and `(i j|K)` are dropped before the iterations. The process's peak is 0.4 GB (C4)
to 2.6 GB (C12) over the sum of the others; the fixed arrays not in "active, peak" are
some of that, and the rest was not traced. Nothing longer than C12 was run.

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
