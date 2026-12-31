# Testing: what was measured

The measurements [`testing.md`](../testing.md)'s gates, budgets and the
steps' test rule rest on, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as the page carried it on 2026-12-22 at 384cd1c9,
its card named in it; from "The nightly's timeouts" on, at ef5122343.

## The method binaries' budget

`METHOD_BINARY_BUDGET`'s 200 s holds `fb-mcscf`'s device binary with
about 15 s to spare: the 2026-12-13 night's debug seconds sum to 185 s
over its gate-set cases as "Slow cases" read them after #3919, and to
226 s as it read them before.

## A core push

A push that changes `core/gpu/` re-tests every crate that links: about
700 s on the gfx1200 (2026-12-14), the reason it is exempt from the push
gate's 300 s.

## The move list

Measured 2026-12-11 over main at `d7496039`, before the moves, with the
seconds from one tier-4 run of `fb-steps`' selection on the RTX 3080 (CUDA,
`FREE_BREAKFAST_FAST_TESTS=1`, the dev profile as main had it, one test
thread, the card's lock held; #3610's baseline), 681 cases passed. A file
with 0.0 s holds slow cases alone. The files that were over the rule,
slowest first, each with its outcome as `doc_check/tests/step_tests.rs`'s
`KEPT` and `STAYS` read at the milestone's close. *Converted* is a file
whose extra chain runs went to the crate's tests, its one chain run a
target kept; *moved*, a file or its direct-call cases gone whole to the
crate; *STAYS*, a file the check reads for direct calls alone, with its
reason; *KEPT*, a file still over the rule, with the issue that clears it.
Rule 3 (2026-12-12) deferred a conversion that needed a new harness or
generator for under about 5 s of gate time, each to one issue outside the
milestone (the "measured too small to pay" rows):

| File | s | Cases (slow) | Chain runs by target | Direct calls | Loads | Outcome |
|---|---|---|---|---|---|---|
| `qd_nevpt2_gradient_device` | 96.8 | 6 (0) | casscf_gradient ×5, nevpt2 ×1 | - | 3 | converted to fb-mcscf, one chain run kept (#3794, #3795) |
| `hessian_device` | 35.4 | 12 (2) | gradient ×1, hessian_response ×7, scf.stability ×1 | - | 6 | converted, partly: the CPHF's default against a tight solve (#3807) and the skew water's quadrupole and octupole derivatives with `dipole_derivative.json` (#4398) to fb-scf's `cphf_device`; STAYS: measured too small to pay (~0.75 s on the gfx1200 after them, under the 2 s line: the frequencies and the first-order Fock matrix), fixture cost an fb-scf probe over `EriManager::hessian`, `fb_integrals_host::df_hessian` and `fb_scf::hessian_response` (#3807) |
| `nevpt2_gradient_device` | 31.4 | 5 (0) | casscf_gradient ×3, nevpt2 ×1 | - | 10 | converted to fb-mcscf, one chain run kept (#3663, #3792) |
| `ccsd_gradient_device` | 27.1 | 9 (0) | ccsd_df_gradient ×6 | - | 11 | STAYS: its sum is `fb_integrals_host::df_gradient`'s (#3668); three cases measured too small to pay (0.91 s on the gfx1200, 2026-12-17; the carbon monoxide a slow case) (#3823) |
| `mp2_hessian_device` | 23.6 | 12 (5) | mp2_df_hessian ×1, mp2_hessian ×6 | - | 23 | STAYS: measured too small to pay (~0 s since #4103: its reference cases past the chain run are slow cases), fixture cost committed U^x and an fb-mp2 harness (#3831, #3873) |
| `nevpt2_device` | 23.6 | 7 (0) | casci ×3, casscf ×3 | - | 6 | converted to fb-mcscf (#3606) |
| `casscf_hessian_device` | 20.4 | 8 (4) | df_hessian ×1, casscf_hessian_response ×2 | fb_mcscf ×8 (bare) | 6 | converted, partly: its averages with z to fb-mcscf's `casscf_hessian_roots_device` (#3889), its body to `fb_mcscf::df_hessian::body` (#3886); STAYS for the stretched water's state-specific chain run and the state-averaged one, the partly equal average's root 0, whose every root's numbers are fb-mcscf's since its case carries z (#3894), and E_xy with the run width, a slow case, for the step's width at the least `[eri] mem_per_gpu` and its round trip, the width's arithmetic fb-mcscf's (#3875) |
| `nevpt2_qd_device` | 16.3 | 4 (0) | casscf ×4 | - | 3 | converted to fb-mcscf (#3606) |
| `eri_host` | 11.8 | 15 (0) | - | fb_integrals ×4 (bare) | 1 | moved: its direct-call cases to fb-integrals' host binary (#3608) |
| `gradient_device` | 11.7 | 8 (1) | gradient ×6, hessian_response ×2 | - | 2 | STAYS: its subject is the SCF itself, beside the gradient's one chain run (#3640) |
| `ccsd_lambda_device` | 11.4 | 6 (0) | ccsd_lambda ×5 | - | 3 | converted to fb-cc (#3677) |
| `mp2_gradient_device` | 11.0 | 9 (0) | mp2_gradient ×5 | - | 9 | converted to fb-mp2 (#3681) |
| `mp2_device` | 9.4 | 12 (0) | mp2 ×2, mp2_pairs ×5 | - | 5 | converted to fb-mp2 (#3650, #3651) |
| `ccsd_response_device` | 8.4 | 4 (0) | ccsd_density ×1, ccsd_response ×2 | - | 11 | STAYS: its z is fb-scf's (#3783); D_rel and W measured too small to pay (0.36 s on the gfx1200, 2026-12-17) (#3800) |
| `eri_device` | 6.9 | 8 (0) | scf ×3 | - | 0 | STAYS: measured too small to pay (0.84 s on the gfx1200, 2026-12-17), fixture cost a J/K harness at a committed C (#3833) |
| `chain_device` | 6.8 | 25 (6) | scf ×20, stability ×1 | - | 7 | STAYS: its subject is the SCF itself (#3640) |
| `df_cubic_device` | 6.7 | 3 (0) | df_cubic ×2 | - | 5 | converted, partly: its probe, its fit part against the Hessian's difference and the difference's generator to fb-integrals' `rhf_cubic_fit_device` over `EriManager::rhf_cubic_fit` (#3818); one chain run kept, E1's fit terms against the reference and the step's width at the least `[eri] mem_per_gpu` |
| `casscf_device` | 6.7 | 4 (1) | casscf ×3 | - | 6 | converted to fb-mcscf (#3627) |
| `eom_device` | 6.2 | 3 (0) | ccsd ×3 | - | 3 | STAYS: its solve is fb-cc's (#3676), formaldehyde converted there; the water's chain run stays |
| `hessian_response_device` | 5.3 | 5 (0) | hessian_response ×4 | - | 4 | converted to fb-scf (#3605, #3671) |
| `ccsd_density_device` | 4.9 | 5 (0) | ccsd_density ×3 | - | 7 | converted to fb-cc (#3678) |
| `runs_device` | 4.6 | 15 (1) | scf ×15 | - | 4 | STAYS: the guards of fb-steps' own run directories |
| `one_electron_cubic_device` | 4.3 | 2 (0) | one_electron_cubic ×2 | - | 1 | within the rule as the check reads it: a milestone-3 chain test, no direct call |
| `ccsd_device` | 4.2 | 8 (0) | ccsd ×5 | - | 2 | STAYS: its iteration is fb-cc's (#3645); carbon monoxide's MO store 2.2 MiB and still an ERI (decision 6) |
| `casci_device` | 4.0 | 3 (0) | casci ×2 | - | 3 | converted to fb-mcscf (#3627) |
| `casscf_gradient_device` | 3.0 | 5 (2) | casscf_gradient ×4 | - | 4 | STAYS: its sum is `fb_integrals_host::df_gradient`'s (#3668, #3682); three cases measured too small to pay (1.15 s on the gfx1200, 2026-12-17: the SA-2 formaldehyde; the other two slow cases) (#3812) |
| `stability_device` | 2.7 | 9 (1) | scf ×1, stability ×7 | - | 4 | STAYS: its check is fb-scf's (#3738); its cases over it measured too small to pay (1.67 s on the gfx1200, 2026-12-17) (#3789); gly10's C 4.2 MiB and still an ERI (decision 6) |
| `cubic_device` | 2.3 | 3 (2) | cubic ×1, cubic_response ×2 | - | 5 | STAYS: measured too small to pay (~0 s, slow cases) (#3631, #3846) |
| `conventional_device` | 2.2 | 4 (0) | scf ×3 | - | 2 | STAYS: its subject is the SCF itself (#3640) |
| `open_localization_device` | 2.2 | 8 (0) | localization ×8 | - | 5 | STAYS: measured too small to pay (0.37 s on the gfx1200, 2026-12-17, its three gate cases), fixture cost an fb-localization generator for the open shells (#3838, #3869) |
| `casscf_nac_device` | 1.8 | 3 (2) | casscf_nac ×3 | - | 3 | converted to fb-mcscf (#3657) |
| `guess_orbitals_device` | 1.3 | 2 (0) | scf ×2 | - | 1 | STAYS: its subject is the SCF itself (#3640) |
| `rohf_device` | 1.3 | 5 (0) | scf ×3 | - | 3 | STAYS: its subject is the SCF itself (#3640) |
| `scf_limits_device` | 1.1 | 4 (0) | scf ×3 | - | 1 | STAYS: its subject is the SCF itself (#3640) |
| `one_electron_hessian_device` | 1.0 | 2 (0) | one_electron_hessian ×2 | - | 3 | within the rule as the check reads it: a milestone-3 chain test, no direct call |
| `eom_right_device` | 1.0 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_left_device` | 0.8 | 1 (0) | - | fb_cc ×5 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_first_order_device` | 0.7 | 1 (0) | - | fb_cc ×1 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_mixed_ladder_device` | 0.6 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_transition_device` | 0.6 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `steps_device` | 0.6 | 6 (1) | scf ×3 | - | 0 | converted to fb-scf: benzene's X (#3737) |
| `rohf_ediis_device` | 0.6 | 2 (0) | scf ×2 | - | 2 | STAYS: its subject is the SCF itself (#3640) |
| `recorded_device` | 0.4 | 3 (1) | scf ×3 | - | 5 | STAYS: the recorded references, a wrapper facility |
| `casscf_dw_gradient_device` | 0.0 | 4 (4) | casscf_gradient ×2, casscf_nac ×2 | - | 3 | STAYS: measured too small to pay (~0 s, slow cases), fixture cost a dynamically weighted harness arm (#3683, #3878) |
| `casscf_dw_hessian_device` | 0.0 | 3 (3) | df_hessian ×1 | fb_mcscf ×2 (bare) | 9 | converted, partly: its λ₀ controls, the file's direct calls, to fb-mcscf's `casscf_dw_hessian_device` and `casscf_dw_qd_nevpt2_device` (#4396, #4397); STAYS for its chain runs, every case slow (~0 s), the Hessian's sum at each β, the corrections-off control, the walk a root at a time under the cap and the QD case's (#3883) |

Within the rule, with their seconds: `examples` 86.1, `cubic_files_device` 16.8, `step_tables_host` 12.2, `casscf_gradient_files_device` 10.5, `write_host` 9.8, `scf_files_device` 7.0, `mp2_hessian_amplitudes_device` 6.8, `steps_host` 6.5, `multipoles_host` 5.9, `mp2_df_hessian_device` 5.6, `hessian_files_device` 5.2, `cubic_response_device` 5.2, `mp2_hessian_response_device` 5.0, `explicit_orbital_hessian_device` 4.7, `eri_files_device` 4.6, `gradient_files_device` 4.5, `hessian_host` 3.7, `scf_files_host` 3.6, `hessian_response_files_device` 3.4, `mp2_hessian_scopes_device` 3.4, `hessian_shell_device` 3.0, `step_files_host` 3.0, `stability_host` 2.2, `write_device` 2.0, `multipoles_device` 2.0, `orthogonalizer_metric_files_device` 2.0, `rohf_unwritten_device` 1.7, `one_electron_gradient_device` 1.7, `mp2_hessian_host` 1.7, `localization_files_device` 1.7, `casscf_gradient_host` 1.5, `nevpt2_gradient_host` 1.3, `schwarz_device` 1.3, `multipoles_mp2_device` 1.3, `step_files_device` 1.3, `df_gradient_device` 1.2, `guess_device` 1.2, `nevpt2_host` 1.1, `ccsd_host` 1.1, `mp2_host` 1.1, `ccsd_lambda_host` 1.0, `mp2_density_device` 1.0, `gradient_gpus` 0.9, `mp2_gradient_steps_host` 0.8, `orbital_signs_device` 0.8, `mp2_phase_scopes_device` 0.8, `eom_host` 0.8, `host_waits_device` 0.8, `localization_device` 0.8, `chain_host` 0.8, `mp2_df_hessian_host` 0.7, `guess_files_host` 0.6, `mp2_gradient_scopes_device` 0.6, `leak_device` 0.6, `core_hamiltonian_files_device` 0.6, `mp2_density_host` 0.6, `conventional_host` 0.5, `mp2_hessian_amplitudes_host` 0.5, `casscf_hessian_host` 0.4, `ccsd_density_host` 0.4, `chain_vram` 0.4, `ccsd_scopes_device` 0.4, `ccsd_gradient_host` 0.4, `controls_device` 0.3, `casscf_host` 0.2, `mp2_hessian_response_host` 0.2, `casci_host` 0.2, `ccsd_response_host` 0.2, `gradient_files_host` 0.1, `casscf_nac_host` 0.1, `cubic_reference_guard` 0.0, `ccsd_gradient_reference_host` 0.0, `ccsd_reference_host` 0.0, `clique_threads` 0.0, `mp2_gradient_host` 0.0, `steps_threads` -.

By outcome, of the 45: 15 converted (8 to fb-mcscf, 2 each to fb-cc,
fb-mp2 and fb-scf, 1 to fb-integrals: `df_cubic_device`'s probe and fit
part, #3818), 6 moved (`eri_host`'s cases to fb-integrals, the five EOM
phase files to fb-cc), 2 within the rule as the check reads it (the
one-electron Hessian's and cubic's milestone-3 chain tests), no `KEPT`
and 22 `STAYS`. In `STAYS` besides, files that were within the rule: `examples`,
the end-to-end level; `leak_device`, a wrapper facility; the refactor's
chain tests (2026-12-08) `mp2_df_hessian_device`, `cubic_response_device`,
`explicit_orbital_hessian_device` and `one_electron_gradient_device`; and
`mp2_hessian_amplitudes_device` and `mp2_hessian_response_device`, measured
too small to pay (#3831, #3873).

What each common selection was to save, estimated before the moves: a file moved to a crate the selection
also tests still runs in it, so it saves only the seconds of files whose
new crate it does not select (Crates lists `fb-steps` and the files' new
crates among those it selects, by `devtools/test.py`'s selector).

| Selection | Crates | fb-steps s today | after the moves | saved |
|---|---|---|---|---|
| fb-steps alone | fb-steps | 705 | 287 | 418 |
| fb-mcscf and fb-steps | fb-mcscf fb-steps | 705 | 491 | 214 |
| fb-cc and fb-steps | fb-cc fb-steps | 705 | 353 | 352 |
| fb-scf and its dependents | fb-scf fb-steps | 705 | 372 | 333 |

**Re-measured at the milestone's close** (2026-12-12, #3609): four push
gates on the RTX 3080 (CUDA, `FREE_BREAKFAST_FAST_TESTS=1`, the card's
lock held, `--no-cache`, `-j 6`, the box's 1-minute load under 2.1
throughout). Each push was one scratch commit touching one file, read
first through `--dry-run`:

| Push | Selects | Test run | Build | Slowest binaries |
|---|---|---|---|---|
| docs only | none (`fb-doc-check`, CI's) | - | - | - |
| steps only | fb-steps | 202 s | 34 s | fb-steps' device 176 s, host 15 s |
| an `fb-cc` change | fb-cc, fb-steps | 192 s | 7 s | fb-steps' device 156 s, host 15 s |
| an `fb-mcscf` change | fb-mcscf, fb-steps | 505 s | 27 s | fb-mcscf's device 328 s, fb-steps' device 145 s |

Against the 300 s budget, the steps-only and `fb-cc` pushes are under it
and an `fb-mcscf` push is not. fb-mcscf's own device binary is over the
budget on its own, its NEVPT2 files about 260 s of its 328 s (#3895).
Before the milestone, fb-steps' selection ran 779 s at opt-level 0 and
539 s at 1 (#3610), and a method PR's push 480 to 1080 s. The opt-level
bought 240 s of that 779. The fold (#3613) took 123 binaries to 6, which
removed the 74 s of process start and listing and all but 9 links of
fb-steps' test build. The moves and conversions took fb-steps' test
seconds from 705 to about 200.

For #3613: the run took 779 s against 705 s of libtest's `finished in`
over 123 binaries, so process start and listing are 74 s (9%), 0.6 s a
binary. `fb-steps`' test build (`cargo test --no-run -p fb-steps`)
took 1449 s after a touch of `steps/src/lib.rs` and 735 s after one of
`scf/gpu/src/lib.rs`, against 348 s from clean, the same session with
other agents compiling on the box (#3610's summary): a link of every
binary, which no cache answers, at about 12 s each.

**The last forty gates' selections** (#3535 to #3619, each PR's files
replayed through the selector by `devtools/step_tests.py selections`):
16 selected `fb-mcscf` and `fb-steps`, 8 `fb-steps` alone, 5 `fb-cc` and
`fb-steps`, 2 `fb-ci`, `fb-mcscf` and `fb-steps`, and 9 nothing (7 touched
no workspace path, 2 only `docs/`). `docs/` selected `fb-doc-check` alone
in all 31 that touched it, as "Gates" says; the PR bodies that blamed a
`docs/` edit for selecting every crate that links (#3538, #3542, #3578,
#3580) selected `fb-steps` or `fb-mcscf` and `fb-steps` by their crate
edits. Every one of the 31 that ran tier 4 selected `fb-steps`.

## The nightly's timeouts

pytest-timeout's 1,200 s a case: the slowest case that is no generator
rerun was `test_emit_defaults.py`'s 511 s, the night of 2026-12-09.

`--no-fail-fast` (#4317): on 2026-12-16 one `fb-mcscf` failure left
`fb-mp2` to `fb-steps` unrun, 1,295 cases counted of about 2,250.

A test binary's two-hour deadline: the slowest binary of the last finished
night was `fb-steps`' `stability_device`, 1,356 s on 2026-12-09.

## The generator reruns

Unbounded, the reruns held the nights from 2026-12-10 for ten hours and
more (#3900). One rerun, the Hessian part's first case, takes 15 s at
eight threads; unbounded alone it did not finish in 300 s, and eight
unbounded at once did not finish in 340 s.

`test_casscf_hessian_reference.py`'s arrays once missed 1e-8 of each one's
own largest at four threads (1.3e-8) and met it at eight (9.8e-9), before
each was held at 1e-8 of its root's Hessian's largest (#3907).

A rerun, its three OpenBLAS pools at eight threads: 1,450% CPU measured.

A case that runs PySCF in its worker, before the pools were set to one
there, took every core a pool (70 threads on the box's 24 cores): on the
night of 2026-12-13 `test_rasci_reference.py`'s FCI cases took 107 to 167
s against under a second alone, and the CASSCF gradient's rerun, beside
them, missed its 480 s, 186 s alone (#3910); under a by-hand `-n 8`,
beside each other, 112 to 173 s (#3916).

The reruns' times (#3900), one after the other through the runner at four
threads a pool (this box, 2026-12-13, load 4 to 17 beside other sessions,
`-p no:xdist`), and the timeouts set from them and from each generator's
own time alone at eight threads where it was longer (the CASSCF Hessian's
237 s, the gradient's two generators' 155 s, the dynamically weighted
Hessian's 580 s, the frozen core's 135 s and the RASSCF guard's 338 s,
that one on a box at load 30):

| Test module | Generator (its part) | Seconds |
|---|---|---|
| `test_dw_casscf_derivative_reference.py` | `dw_casscf_derivative_reference.py` | 881 |
| `test_dw_casscf_hessian_reference.py` | `dw_casscf_hessian_reference.py` | 513 |
| `test_casscf_dipole_derivative_reference.py` | `casscf_dipole_derivative_reference.py`, three cases | 472 |
| `test_casscf_hessian_reference.py` | `casscf_stretched_reference.py`, `--part hessian --part directional` | 225 |
| `test_casscf_gradient_reference.py` | `casscf_gradient_reference.py`, then `casscf_stretched_reference.py --part gradient` | 138 |
| `test_casscf_nac_reference.py` | `casscf_nac_reference.py` | 123 |
| `test_nevpt2_gradient_reference.py` | `nevpt2_gradient_reference.py`, the frozen core | 59 |
| `test_rasscf_reference.py` | `rasscf_reference.py --check-guard` | 38 |
| `test_dw_rasscf_reference.py` | `dw_rasscf_reference.py --check-guard` | 354 (2026-12-22, its own run at two threads, not in the sum) |
| `test_nevpt2_reference.py`, two cases | `nevpt2_reference.py --only`, one case each | 13, 17 |
| `test_qd_nevpt2_reference.py`, two cases | `qd_nevpt2_reference.py --only`, one case each | 15, 15 |
| `test_qd_nevpt2_uniform_reference.py` | `qd_nevpt2_uniform_reference.py --only`, one case | 40 (2026-12-22, its own run at seven threads, not in the sum) |
| `test_casscf_dipole_relaxed_reference.py` | `casscf_dipole_derivative_reference.py --relaxed` | 9 |
| `test_sa_terms_one_root_reference.py` | `casscf_hessian_prototype.py --z-terms` | 5 |

Together 2,524 s at four threads a pool, 42 minutes, at 5.6 cores on
average (233 CPU-minutes).

The store of their passes (#7673, 2026-12-31, a GH200, aarch64, 64 cores,
no other box): the nightly's pytest phase, the whole suite under
`python_half` with eight workers, 3,617 s with the store empty, and 488 s
right after with it. The first ran 25 reruns, 3,617 s of case time, one
after the other the whole phase; the second answered 24 of them, 2 s
together, and ran the one that fails there (#7722), which is never stored.
What is left of the phase is the kernel emitters' cases, 193 s the slowest.

## The mutant rounds

**The first round** (2026-12-03, this box, eight threads), every link-free
crate with a mutant, 6,456 mutants: six at a9907081 (#2298), 1,752 in 43
minutes, and `fb-stamps` and `fb-integrals-host` at afa863c5 (#2430),
4,704 in 2 hours 37 minutes:

| Crate | Mutants | Caught | Missed | Timeout | Unviable | Kill rate | Wall |
|---|---|---|---|---|---|---|---|
| `fb-kernel-abi` | 17 | 8 | 1 | 0 | 8 | 0.889 | 8 s |
| `fb-tools-stamps` | 49 | 39 | 3 | 0 | 7 | 0.929 | 37 s |
| `fb-core` | 241 | 147 | 35 | 1 | 58 | 0.803 | 2 min |
| `fb-io` | 348 | 289 | 33 | 9 | 17 | 0.873 | 8.5 min |
| `fb-basis` | 548 | 492 | 27 | 0 | 29 | 0.948 | 5.5 min |
| `fb-doc-check` | 549 | 398 | 104 | 36 | 11 | 0.740 | 26 min |
| `fb-stamps` | 1,739 | 1,615 | 77 | 0 | 47 | 0.954 | 25 min |
| `fb-integrals-host` | 2,965 | 2,862 | 83 | 0 | 20 | 0.972 | 2 h 12 min |

`fb-device-check` has none. The whole round is some three hours and twenty
minutes of eight threads, 0.6 to 2.8 s a mutant, so it fits the weekly
beside memcheck.

**The prune and its second round** (#2309, this box, eight threads): a
fresh round of the six crates that had changed since, at f62906e4 (the
`fb-stamps` and `fb-integrals-host` rounds at afa863c5 standing, their
sources unchanged), read by `testing.md`'s "Redundancy". The round again over the
pruned tree, every crate, caught every mutant it caught before, and the
prune then met the coverage floors: an inline `#[cfg(test)]` module's
lines count toward its crate's coverage (`testing.md`'s "Coverage"), so deleting
a covered unit test lowers the crate's percentage though no line of its
code is lost. `fb-basis` and `fb-core` fell under their floors that way
and kept their tests (pruned since, once their unit tests were moved
into files and their floors measured over code alone: `fb-core`'s 2 by
#2470, `fb-basis`'s 16 by #4472), `fb-doc-check` and `fb-stamps` each lost a line
only a deleted case reached and kept those cases (`fb-stamps` one more, its
floor), so 32 tests and 6 debug
contracts went:

| Crate | Tests before | Tests the round ran | Tests kept | Kill rate before | Kill rate after |
|---|---|---|---|---|---|
| `fb-kernel-abi` | 14 | 12 | 12 | 0.889 | 0.889 |
| `fb-tools-stamps` | 11 | 11 | 11 | 1.000 | 1.000 |
| `fb-core` | 42 | 40 | 42 | 0.837 | 0.837 |
| `fb-io` | 71 | 62 | 62 | 0.885 | 0.885 |
| `fb-basis` | 66 | 49 | 65 | 0.948 | 0.948 |
| `fb-doc-check` | 146 | 144 | 146 | 0.740 | 0.740 |
| `fb-stamps` | 44 | 29 | 32 | 0.954 | 0.954 |
| `fb-integrals-host` | 70 | 63 | 63 | 0.972 | 0.972 |

The tests counted are the round's, doc-tests included; a test kept that
the round did not run can only add kills. The round over
`fb-integrals-host` first found 0.971: `l_max`'s two constant mutants had
been killed only by the Boys-order trip case the prune deleted, so an
ordinary case of `l_max` replaced it, and `shells.rs` alone, mutated
again, caught all 248 it caught before.

## Coverage

The slow cases counted (#4451): at 08839468f on this box's RTX 3080, four
build jobs, tier 4 ran 1553 cases in 4521 s (375 s fast-only the night
before) and tiers 1 to 3 536 in 172 s, the total 97.5 % against 94.8 %, an
hour more of the night.

A child that aborts counts (#4471): at fc220d380 in this box's container
(`--crate fb-basis`, tiers 1 to 3 alone, no card), fb-basis went from 1270
to 1298 of 1359 lines (93.5 % to 95.5 %): the 28 lines of its
`check_or_abort` branches its children reach.

The floors: the first are a run at f77766e9 (#2301, the same card),
which is the baseline below rounded down in every row but `fb-diis`'s:
#2409's EDIIS at ROHF took it from 62/65 to 85/97, 87.6 %. Every floor
was set again from the run at c74f57d6 (#2862), the first to count each
line once with the lines' exclusions left out; none fell.

**The baseline** (#2295, at 75a14e14 with the run's tooling of the time,
llvm-cov's own counts with no line left out, 2026-12-03, this box's RTX
3080, eight build jobs): tiers 1 to 3 passed 424 cases in 43 s, tier 4 386
in 193 s, and 13 tier-5 cases did not run (one device visible).
`fb-device-check`'s library target is empty (its checks are its tests), so
it has no line to count.

| Crate | Covered | Lines | Line coverage |
|---|---|---|---|
| `fb-basis` | 1232 | 1268 | 97.2 % |
| `fb-core` | 512 | 547 | 93.6 % |
| `fb-core-gpu` | 2632 | 2941 | 89.5 % |
| `fb-device-check` | 0 | 0 | - |
| `fb-diis` | 62 | 65 | 95.4 % |
| `fb-doc-check` | 989 | 1014 | 97.5 % |
| `fb-integrals` | 5152 | 5272 | 97.7 % |
| `fb-integrals-host` | 2558 | 2572 | 99.5 % |
| `fb-integrals-sys` | 387 | 396 | 97.7 % |
| `fb-io` | 658 | 692 | 95.1 % |
| `fb-kernel-abi` | 170 | 174 | 97.7 % |
| `fb-localization-sys` | 53 | 56 | 94.6 % |
| `fb-recipes-sys` | 5 | 5 | 100.0 % |
| `fb-stamps` | 1602 | 1643 | 97.5 % |
| `fb-steps` | 6201 | 6429 | 96.5 % |
| `fb-tools-stamps` | 320 | 337 | 95.0 % |
| **total** | 22,533 | 23,411 | **96.2 %** |

## The weekly's legs

Memcheck's `--force-synchronization-limit 1024` (#3943, the 3080,
2026-12-16): unbounded, `fb-mcscf`'s
`nevpt2_qd_hessian_product_device::the_qd_product_is_symmetric_and_its_weight_slot_the_difference`
grew the tool's device memory from 0.7 to 4.6 GiB and its host memory to
10 GiB in its 139 s alone, against 0.5 GiB for the case without the tool;
run 184th in its binary, beside the 3 GiB the cases before it had left, it
took the card past 9 GiB and memcheck tracked none of the binary's
launches from then on (38,820 internal errors in that case's first
minute). With a sync forced every 1024 launches the case holds 0.6 GiB of
device memory and 0.6 GiB of host memory throughout, in 110 s, and the
whole binary's 298 cases ran in 1,429 s, at most 2.3 GiB on the device and
0.9 GiB on the host, with no internal error. 64 measured the same.

The Miri leg's budget cases, timed case by case (2026-12-03): 30 of the
budget's cases run and four are ignored under Miri: three over 60 s
interpreted, and one that forgets a tenant on purpose. The whole leg then
took 905 s (290 cases run, 94 ignored, no finding).

Memcheck over tier 4: on the 3080 (2026-12-03), before `fb-steps` was
timed, the wrapped crates' test binaries took 130 s for `fb-core-gpu` and
the three binding crates and about 8 minutes for `fb-integrals`' 26 cases,
40 to 90 s for each device case that reaches a new kernel family, and
`fb-steps` was left out on an estimate of an hour or more. Timed (#2405,
the 3080, 2026-12-03, one binary a process under the leg's flags and
`FREE_BREAKFAST_FAST_TESTS`, each capped at 10 minutes), its 54 test
binaries took 1,092 s together, none near the cap and none with a memcheck
error: `df_hessian_device` 244 s, `hessian_device` 145 s,
`gradient_device` 90 s, `chain_device` 88 s, `jk_derivative_device` 84 s,
`examples` (the 24 example calculations) 76 s, `hessian_files_device` 61
s, `df_gradient_device` 42 s, `conventional_device` 40 s, and the other 45
under 30 s each, 18 of them host-only and under 6 s. So the crate is
wrapped whole, and `MEMCHECK_LEFT_OUT` and `MEMCHECK_SKIPS` are empty. The
whole leg, its self-check, every tier-4 crate's test binaries and
doc-tests and the listing of what it did not wrap, ran in 1,749 s, 29
minutes on the card (446 cases, 0 errors; 13 cases unwrapped, all
`tier5_`).

The week, as the page summed it: memcheck's 29 minutes beside the ASan
leg's five, the property leg's two, the Miri leg's eight (#3922) and the
mutant round's three hours and twenty, about four hours.

The generator leg (#7673): not timed as a leg. Its reruns are the nightly's,
about 3,000 s of serial work by its records of 2026-12-28 (the RTX 3080's
box), and 3,617 s on a GH200 ("The generator reruns", above). Its 1 h 30
deadline is 1.8 times the first and 1.5 times the second. It was made from
memcheck's 2 h to 1 h (2.06 times its 1,749 s, its binaries built by the
heavy leg before it) and ASan's 1 h to 30 min (6 times its 300 s).

The coverage leg (#7674, 2026-12-30): not timed as a leg when it joined
the week. Its run was the nightly's until then: 4,693 s of tests at
08839468f ("Coverage", above: tier 4 4,521 s, tiers 1 to 3 172 s, the RTX
3080, four build jobs), and by the nightly records of 2026-12-28 (the same
card) a second unskipped tier 4, instrumented, is reckoned at 20,000 s or
more, the figure the move was decided on. The leg's 7 h deadline is 1.26
times that. The deadlines it was made from: the week's own 15 h to 19 h
and the unit's backstop 16 h to 20 h, memcheck 3 h to 2 h (4.1 times its
1,749 s), ASan 1.5 h to 1 h (12 times its 300 s), the properties 1 h to 30
min (15 times their two minutes) and the mutant round 7 h to 6 h (1.8
times its three hours and twenty).

ASan over tier 4: on the 3080 (2026-12-03) the leg ran every tier-4 crate,
`fb-steps` included, in about 300 s (402 cases, the slow ones returning at
once; 290 s and 301 s in two runs), after its two self-checks;
`fb-core-gpu`'s 98 cases took 17 s.

Miri, until #3922: the leg ran every link-free crate but
`fb-tools-stamps`, each case over 60 s interpreted ignored under Miri by
hand (#2449, 764 s on 2026-12-03); the first timer week (2026-12-13)
showed why a hand-kept ignore cannot hold it: a scan of the tree's sources
added to `fb-doc-check` without the mark, `copied_helpers`'
`a_helper_is_written_once`, ran from 15:34 until the leg's deadline killed
it 81 minutes later, and the crates after it never ran.

Miri since #3922: timed in the container (2026-12-13, beside the weekly's
mutant round, `-j 6`), the leg's commands one by one: the self-check 11 s;
`fb-core`'s test binaries 279 s, 264 s of it `pack_properties`' six cases
at `PROPTEST_CASES=16`, every other binary under 5 s; the budget's unit
cases 48 s (30 run, 5 ignored) and `budget_properties` 84 s; 422 s in all.
The whole leg by `weekly_miri`, its listings included, then took 453 s (63
cases run, 12 ignored under Miri or for want of a card, 691 not run and
listed, no finding), so its deadline is 30 minutes, four times that.

## fb-mcscf before fb-mrpt

`fb-mcscf`'s gate set by side, before NEVPT2 and CASPT2 leave it for
`fb-mrpt` (#7196): main at `3979b6477`, 2026-12-29, one run on the
**gfx1200** (HIP, the `hip` preset) under the card's lock, as the push
gate runs the crate (`cargo test --locked -p fb-mcscf --no-fail-fast --
--test-threads=1 --include-ignored --skip tier5_`,
`FREE_BREAKFAST_FAST_TESTS=1`, the dev profile, one device visible), each
case timed by `devtools/case_runner.py`. The run after the move is
compared on this same card, never the 3080. The host's load average was
9.5 at the start (another worktree's build) and 2.7 at the end, so the
host-side seconds are noisy and the counts are the evidence.

A case *moves* when the file that holds it names `fb_mcscf::nevpt2` or
`fb_mcscf::caspt2`, by grep and not by the file's name, and for a unit
test or a doc-test when its file lies under `src/nevpt2` or `src/caspt2`;
every other case *stays*. *Through common* counts, among the staying, the
cases of a file that names neither path but uses a `tests/common` module
that does, itself or through another (`nevpt2_cubic`, `water`, `pass`,
`qd_point`, `reference_point`, `point_lagrangian`,
`point_casscf_hessian`): 73 of the device binary's 78 such files are
named `nevpt2_*`.

| Test binary | Stays | s | of them through common | s | Moves | s | Ignored | Binary, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `device` | 416 | 51.1 | 227 | 7.9 | 475 | 78.1 | 0 | 129.2 |
| `host` | 30 | 0.2 | 0 | 0.0 | 49 | 2.2 | 0 | 2.4 |
| `nevpt2_cubic_assembly` | 1 | 0.0 | 1 | 0.0 | 1 | 0.0 | 0 | 0.0 |
| `nevpt2_cubic_one_root` | 0 | 0.0 | 0 | 0.0 | 1 | 0.0 | 0 | 0.0 |
| `nevpt2_cubic_one_root_casscf` | 0 | 0.0 | 0 | 0.0 | 1 | 0.0 | 0 | 0.0 |
| `nevpt2_cubic_parts` | 0 | 0.0 | 0 | 0.0 | 7 | 0.0 | 0 | 0.0 |
| the unit tests | 29 | 0.0 | 0 | 0.0 | 54 | 2.4 | 0 | 2.4 |
| the doc-tests | 40 | | 0 | | 182 | | 0 | 5.3 |
| **total** | 516 | 51.3 | 228 | 7.9 | 770 | 82.7 | 0 | 139.3 |

All 1,286 cases ran and passed: none is ignored on either side, and the
crate has no tier-5 case for one visible device to skip. A slow case
returns at once under the fast switch and is counted as run, which is
why the four `nevpt2_cubic_*` binaries take no time. A doc-test is not
timed by case, so its binary's 5.3 s is not split. The slowest case is a
staying one, `df_cubic_k2_sa_device`'s
`k2_first_order_values_are_the_harness_g_xy_a`, 3.5 s.

## The push selections after fb-mrpt

The two selections the split made (#7202), main at `e8453f2b6` (the move,
#7199, the shared test layer, #7201, and the fixtures, #7200),
2026-12-29, one run each on the **RTX 3080** (CUDA, the `default` preset)
under the card's lock, as the push gate runs a selection (`cargo test
--locked --no-fail-fast -p <each crate> -- --test-threads=1
--include-ignored --skip tier5_`, `FREE_BREAKFAST_FAST_TESTS=1`, the dev
profile, one device visible), each case timed by
`devtools/case_runner.py`. **The card is not the baseline's**: the
gfx1200 was the HIP nightly's for the whole of the day's window, so
against "fb-mcscf before fb-mrpt" the counts compare and the seconds do
not. A selection is the crates one changed crate selects
([`testing.md`](../testing.md), "Gates"), and its seconds are its own
run's, start to end, which is what the gate's `tier 4: ok (Ns run)` and
its 300 s read; a binary's are libtest's `finished in`.

| Crate | Test binary | Cases | A PT2 push, s | A CASSCF push, s |
|---|---|---:|---:|---:|
| `fb-mcscf` | `device` | 181 | | 31.6 |
| | `host` | 30 | | 0.2 |
| | the unit tests | 29 | | 0.0 |
| | the doc-tests | 40 | | 0.2 |
| | **the crate** | 280 | | 32.1 |
| `fb-mrpt` | `device` | 710 | 82.8 | 82.6 |
| | `host` | 49 | 2.2 | 2.2 |
| | the four `nevpt2_cubic_*` | 11 | 0.0 | 0.0 |
| | the unit tests | 54 | 1.8 | 1.7 |
| | the doc-tests | 182 | 0.6 | 0.6 |
| | **the crate** | 1,006 | 87.4 | 87.2 |
| `fb-steps` | `device` | 545 | 65.6 | 65.8 |
| | `host` | 284 | 22.3 | 22.5 |
| | `budgeted_peak`, `chain_vram`, `leak_device` | 4 | 0.8 | 0.8 |
| | the unit tests | 65 | 7.5 | 7.6 |
| | the doc-tests | 51 | 4.4 | 4.3 |
| | **the crate** | 949 | 100.7 | 101.1 |
| **the binaries' sum** | | | 188.1 | 220.3 |
| **the run** | | | 195 | 229 |

A PT2 push, one that changes `fb-mrpt`, selects `fb-mrpt` and `fb-steps`:
1,955 cases, 195 s. A CASSCF push, one that changes `fb-mcscf`, selects
those two and `fb-mcscf`: 2,235 cases, 229 s, the slowest selection of
the three crates and 71 s under the gate's 300 s. Every case of both runs
passed and none was ignored. The host's load average was 9.2 falling to
3.2 over the first run (its own build had just ended) and about 3 through
the second; the two crates both runs hold agree to 0.4 s.

`fb-mcscf` and `fb-mrpt` together hold 1,286 cases, the baseline's count
for `fb-mcscf` alone. `fb-mrpt` holds the 770 the baseline counted as
moving and 236 more, 235 of the `device` binary's and one of
`nevpt2_cubic_assembly`'s: files that name neither moved path and reach
NEVPT2 through `tests/common`, the baseline's *through common* column
(228, counted by module and not by file). The slowest cases are
`fb-steps`' `casscf_cubic_device::the_planned_cubic_is_the_harnesss_and_round_trips`,
4.3 s, and `fb-mcscf`'s
`df_cubic_z_terms_device::the_z_terms_at_one_root_but_a_xy_zeta_are_the_harness_arrays`,
3.0 s.

## The leak case's free memory

The probe behind the leak case's CUDA reading (#7220), main at
`e1659c50f` with the reading added, 2026-12-29, one run of
`steps/tests/leak_device.rs`' two cases (`--include-ignored
--test-threads=1`) on the **GH200 480GB** (97.9 GiB, CUDA, aarch64)
under the card's lock (`with_gpu_card cuda`), `nvidia-smi` showing 0 MiB
used and no compute process before it. `fb_core_gpu::device::memory(0)`'s
free bytes after the first complete pass and after the fourth:

| Chain | First pass | Last pass | Fall |
|---|---|---|---|
| Clean (water, STO-3G over STO-3G) | 100,856,954,880 | 100,856,954,880 | 0 |
| Planted (4 MiB forgotten a pass) | 100,877,926,400 | 100,865,343,488 | 12,582,912 |

The planted fall is the three later passes' 4 MiB each, exactly; the
clean chain's is within the driver's 2 MiB granularity, so the reading
joined the check at that bar.

On a card with another tenant that reading fails with no leak: the
**RTX 3080** (10 GiB, CUDA) carries about 700 MiB of one no compute
process accounts for, and a push gate's clean chain, under the card's
lock at `24602dcb3`, read 9,350,479,872 then 9,313,648,640, a fall of
35.12 MiB with the budget's live bytes and the resident set flat. The
check left it for the reading below.

## The leak case's own device memory

NVML's figure for the case's own process
(`nvidia-smi --query-compute-apps=pid,used_memory`, the row of the
process's id, whole MiB), 2026-12-29, one run of
`steps/tests/leak_device.rs` (`--include-ignored --test-threads=1`, the
slow cases run) on the **RTX 3080** in the devcontainer, driver
580.126.20, under the card's lock, `nvidia-smi` showing 703 MiB used by
the other tenant before it. Bytes after the first complete pass and
after the fourth:

| Chain | First pass | Last pass | Growth |
|---|---|---|---|
| Planted (4 MiB forgotten a pass) | 232,783,872 | 245,366,784 | 12,582,912 |
| Clean (water, STO-3G over STO-3G) | 497,025,024 | 497,025,024 | 0 |
| CASSCF, NEVPT2's gradient | 497,025,024 | 497,025,024 | 0 |
| CCSD's gradient | 497,025,024 | 497,025,024 | 0 |
| The SCF's gradient and Hessian | 943,718,400 | 943,718,400 | 0 |

The driver lists the process under the id the container sees, so the
row is found by `std::process::id`.

## The QD cubic harness cases

The cases of `fb-mrpt`'s `device` binary that no night had reached
(#7659), run once each on 2026-12-30 and 31 at `e7d876f8d` on the
**GH200** (NVIDIA GH200 480GB, CUDA, driver 580.126.20, aarch64), not the
RTX 3080 the nightly's records are from. HIP was not run. About a fifth of
the card's memory was in use by others as each hold began. Each hold of the
card, under its lock, was

```bash
cargo test --locked -j 8 --target-dir target/cuda -p fb-mrpt --test device -- \
  --include-ignored --test-threads=1 --skip tier5 --nocapture <modules>
```

with `FB_RUST_BUILD_DIR` the worktree's `build-cuda`, `OMP_NUM_THREADS=8`,
`FREE_BREAKFAST_FAST_TESTS` unset and libtest's `--report-time`. A hold was
cut at its limit, 1,800 s at most, and what it had not reached ran in a
last hold with a limit for each group. Five cases were cut, one failed,
and 109 modules were not held; "The rest of the list", below, has those
and the later runs of the cut and the failed. Three of the cut or failed cases (`unequal_lx_device`, the unequal
SC response, the unequal invariant's energies) ran with a stack sampler
preloaded, 10 samples a CPU second.

`Point` is what the harness prints for `Point::equal`, `unequal`,
`dynamic` or the doublets' point, blank where the case prints none. "Card
idle" is the share of `nvidia-smi`'s 2 s readings at 0 % utilization while
the case ran, blank where none was taken.

| Family | Modules | Cases | Cut | Finished cases, s | Cut cases, s | `Point`, s (prints) |
|---|---:|---:|---:|---:|---:|---:|
| equal weights | 13 | 36 | 0 | 1,883.1 |  | 35.6 (12) |
| unequal weights | 14 | 42 | 3 | 578.9 | over 2,359 | 43.4 (15) |
| dynamic weights | 14 | 40 | 0 | 1,540.3 |  | 63.3 (14) |
| SA-3 of doublets | 11 | 33 | 0 | 125.6 |  | 11.6 (10) |
| shares, source, solve, response | 8 | 15 | 2 | 1,796.8 | over 600 | 26.3 (9) |
| **All** | 60 | 166 | 5 | 5,924.8 | over 2,959 | 180.2 (60) |

The slow cases, those of a second or more:

| Module, less `nevpt2_cubic_qd_` | Case | s | `Point`, s | Card idle |
|---|---|---|---:|---:|
| `response_device` | `the_qd_response_meets_the_committed_responses_and_the_energies_at_equal_weights_pc` | 1,600.2 |  | 0 % |
| `unequal_invariant_device` | `the_casscf_side_and_its_cas_share_close_by_group_along_the_totals_rows_sc_and_pc` | over 1,459, cut at the hold's limit | 2.7 |  |
| `equal_multiplier_term_device` | `the_qd_multiplier_term_and_its_zeta_share_close_at_equal_weights_sc_and_pc` | 970.7 |  |  |
| `dynamic_driver_device` | `the_dynamic_qd_response_meets_the_committed_responses_and_the_energies_sc` | 636.0 | 18.5 | 0 % |
| `unequal_invariant_device` | `the_qd_body_meets_the_energies_at_unequal_weights_sc_and_pc` | over 600, cut at the hold's limit | 3.2 |  |
| `unequal_invariant_n_device` | `the_n_side_meets_the_harnesss_e_corr_and_phi_sc_and_pc` | over 300, cut at the hold's limit | 3.4 |  |
| `response_device` | `the_qd_response_meets_the_committed_responses_and_the_energies_at_unequal_weights_pc` | over 300, cut at the hold's limit |  |  |
| `response_device` | `the_qd_response_meets_the_committed_responses_and_the_energies_at_unequal_weights_sc` | over 300, cut at the hold's limit |  |  |
| `dynamic_casscf_device` | `the_qd_casscf_side_is_the_whole_paths_at_dynamic_weights_sc` | 215.3 | 3.4 | 0 % |
| `dynamic_b_shares_device` | `the_qd_dynamic_shares_are_their_terms_differences_and_hold_the_guard` | 196.7 | 3.4 | 68 % |
| `equal_b_shares_device` | `the_qd_equal_shares_are_their_terms_differences_and_hold_the_guard` | 194.1 | 2.9 |  |
| `unequal_b_shares_device` | `the_qd_unequal_shares_are_their_terms_differences_and_hold_the_guard` | 184.8 | 2.7 |  |
| `equal_share_device` | `the_mixtures_theta_rows_are_the_shares_difference_along_v` | 181.5 |  |  |
| `dynamic_b_device` | `the_qd_dynamic_lagrangian_gradient_is_the_difference_at_the_check_geometries` | 174.1 | 4.0 | 85 % |
| `equal_b_device` | `the_qd_lagrangian_gradient_is_the_difference_at_the_check_geometries` | 171.9 | 3.5 |  |
| `equal_responses_device` | `the_qd_equal_operator_is_the_hessian_and_the_solve_holds` | 136.4 | 2.9 |  |
| `unequal_b_device` | `the_qd_lagrangian_gradient_is_the_difference_at_the_check_geometries` | 133.7 | 3.3 |  |
| `dynamic_multiplier_device` | `the_qd_dynamic_terms_hold_their_guard` | 79.0 | 3.4 | 77 % |
| `unequal_multiplier_device` | `the_qd_unequal_terms_hold_their_guard` | 78.6 | 3.3 | 85 % |
| `equal_multiplier_device` | `the_qd_equal_terms_hold_their_guard` | 78.2 | 2.9 |  |
| `dynamic_scalars_device` | `the_qd_dynamic_scalars_hold_their_guard` | 50.7 | 3.4 | 92 % |
| `dynamic_couplings_device` | `the_qd_dynamic_couplings_are_the_numerators` | 44.1 | 3.4 | 77 % |
| `source_device` | `qd_source_is_qd_equal_b_sc_and_pc` | 43.2 | 2.8 | 0 % |
| `source_device` | `qd_source_is_qd_unequal_b_sc_and_pc` | 42.7 | 2.6 | 5 % |
| `n_share_device` | `qd_n_share_is_the_harnesss_n_part_sc_and_pc` | 41.0 | 2.7 | 0 % |
| `dynamic_third_device` | `the_qd_dynamic_terms_at_the_point_hold_the_guard` | 40.2 | 3.4 | 80 % |
| `unequal_third_device` | `the_qd_unequal_terms_at_the_point_hold_the_guard` | 39.1 | 2.7 | 95 % |
| `equal_third_device` | `the_qd_equal_terms_at_the_point_hold_the_guard` | 39.0 | 2.8 | 84 % |
| `doublet_multiplier_device` | `the_qd_doublet_terms_hold_their_guard` | 34.9 | 1.1 | 88 % |
| `dynamic_responses_device` | `the_qd_dynamic_operator_is_the_hessian_and_the_solve_holds` | 30.2 | 3.4 | 40 % |
| `coupling_share_device` | `a_couplings_share_is_the_polarization_of_its_states_mixtures` | 29.8 | 3.4 | 27 % |
| `unequal_responses_device` | `the_qd_unequal_operator_is_the_hessian_and_the_solve_holds` | 28.9 | 2.7 | 29 % |
| `dynamic_straight_device` | `qd_dynamic_straight_thirds_are_the_difference_of_the_raw_hessian` | 22.7 | 3.4 | 8 % |
| `equal_couplings_device` | `the_qd_equal_couplings_are_the_numerators` | 22.5 | 2.9 |  |
| `unequal_couplings_device` | `the_qd_unequal_couplings_are_the_numerators` | 22.2 | 2.6 |  |
| `unequal_straight_device` | `qd_unequal_straight_thirds_are_the_difference_of_the_raw_hessian` | 22.0 | 2.7 | 0 % |
| `equal_straight_device` | `qd_equal_straight_thirds_are_the_difference_of_the_raw_hessian` | 21.5 | 2.8 | 9 % |
| `unequal_lx_device` | `the_qd_lagrangian_gradient_is_the_difference_term_by_term` | failed at its first PC bar after 21.3, #7737; its length untimed | 3.3 | 90 % |
| `equal_skeleton_device` | `the_qd_equal_functionals_at_the_point_hold_the_guard` | 19.9 | 3.5 | 90 % |
| `dynamic_skeleton_device` | `the_qd_dynamic_functionals_at_the_point_hold_the_guard` | 19.8 | 3.4 | 100 % |
| `doublet_b_device` | `the_qd_doublet_lagrangian_gradient_is_the_difference_at_the_check_geometries` | 19.7 | 1.7 | 80 % |
| `dynamic_point_device` | `the_qd_dynamic_point_is_stationary_and_its_tangents_are_the_difference` | 19.2 | 3.4 | 90 % |
| `doublet_b_shares_device` | `the_qd_doublet_shares_are_their_terms_differences_and_hold_the_guard` | 19.1 | 1.1 | 67 % |
| `unequal_skeleton_device` | `the_qd_unequal_functionals_at_the_point_hold_the_guard` | 19.0 | 2.7 | 80 % |
| `equal_point_device` | `the_qd_equal_point_is_stationary_and_its_tangents_are_the_difference` | 18.8 | 2.9 |  |
| `unequal_point_device` | `the_qd_unequal_point_is_stationary_and_its_tangents_are_the_difference` | 18.6 | 2.7 | 100 % |
| `equal_share_device` | `the_equal_points_share_is_symmetric_the_roots_response_at_one_hot_and_moves` | 17.6 | 2.9 |  |
| `weight_rows_device` | `the_weights_rows_are_the_harnesss_and_the_solve_holds_over_them_sc` | 16.9 | 3.4 | 25 % |
| `doublet_responses_device` | `the_qd_doublet_operator_is_the_hessian_and_the_solve_holds` | 13.8 | 1.1 | 86 % |
| `doublet_straight_device` | `qd_doublet_straight_thirds_are_the_difference_of_the_raw_hessian` | 10.6 | 1.1 | 0 % |
| `dynamic_zc_device` | `the_qd_dynamic_closed_form_at_the_point_is_the_lagrangians` | 8.7 | 3.4 | 75 % |
| `equal_zc_device` | `the_qd_equal_closed_form_at_the_point_is_the_lagrangians` | 8.1 | 2.8 | 100 % |
| `unequal_zc_device` | `the_qd_unequal_closed_form_at_the_point_is_the_lagrangians` | 8.0 | 2.7 | 100 % |
| `doublet_couplings_device` | `the_qd_doublet_couplings_are_the_numerators` | 6.8 | 1.1 | 25 % |
| `pairs_share_device` | `qd_pairs_share_is_the_harnesss_pairs_part_sc_and_pc` | 5.8 | 2.7 | 33 % |
| `doublet_third_device` | `the_qd_doublet_terms_at_the_point_hold_the_guard` | 5.3 | 1.1 | 33 % |
| `solve_device` | `the_qd_solve_at_equal_weights_is_the_harnesss_with_zeta_sc_and_pc` | 5.1 | 3.4 | 0 % |
| `doublet_skeleton_device` | `the_qd_doublet_functionals_at_the_point_hold_the_guard` | 5.1 | 1.1 | 67 % |
| `doublet_point_device` | `the_qd_doublet_point_is_a_stationary_minimum_and_its_tangents_are_the_difference` | 5.1 |  | 100 % |
| `n_share_device` | `qd_rho_share_is_the_harnesss_rho_part_sc_and_pc` | 4.6 | 2.7 |  |
| `solve_device` | `the_qd_solve_at_unequal_weights_is_the_harnesss_sc_and_pc` | 4.3 | 2.6 |  |
| `doublet_zc_device` | `the_qd_doublet_closed_form_at_the_point_is_the_lagrangians` | 4.0 | 1.1 |  |
| `dynamic_total_device` | `the_qd_dynamic_total_guard_holds` | 3.4 | 3.4 |  |
| `z_share_device` | `qd_z_share_is_the_harnesss_z_part_sc_and_pc` | 3.1 |  |  |
| `equal_total_device` | `the_qd_equal_total_guard_holds` | 2.8 | 2.8 |  |
| `unequal_total_device` | `the_qd_unequal_total_guard_holds` | 2.7 | 2.7 |  |
| `doublet_total_device` | `the_qd_doublet_total_guard_holds` | 1.1 | 1.1 |  |

The rest:

| Module, less `nevpt2_cubic_qd_` | Case | s |
|---|---|---:|
| `equal_b_device` | `the_qd_equal_b_guard_fails_on_a_changed_point` | 0.017 |
| `equal_b_shares_device` | `the_qd_equal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input` | 0.035 |
| `equal_couplings_device` | `the_qd_equal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `equal_multiplier_device` | `the_committed_qd_equal_terms_hold_and_the_guard_fails_on_a_changed_input` | 0.008 |
| `equal_point_device` | `the_qd_equal_guard_fails_on_a_changed_input` | 0.057 |
| `equal_responses_device` | `the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input` | 0.035 |
| `equal_skeleton_device` | `the_qd_equal_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.003 |
| `equal_straight_device` | `the_qd_equal_straight_guard_fails_on_a_changed_point` | 0.000 |
| `equal_third_device` | `the_qd_equal_third_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `equal_total_device` | `the_committed_qd_equal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input` | 0.019 |
| `equal_zc_device` | `the_qd_equal_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.032 |
| `unequal_b_device` | `the_qd_unequal_b_guard_fails_on_a_changed_point` | 0.016 |
| `unequal_b_shares_device` | `the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input` | 0.036 |
| `unequal_couplings_device` | `the_qd_unequal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `unequal_invariant_n_device` | `the_committed_n_adjoint_holds_and_the_guard_fails_on_a_changed_point` | 0.003 |
| `unequal_lx_device` | `the_qd_unequal_lx_guard_fails_on_a_changed_term` | 0.005 |
| `unequal_multiplier_device` | `the_committed_qd_unequal_terms_hold_and_the_guard_fails_on_a_changed_input` | 0.008 |
| `unequal_point_device` | `the_qd_unequal_guard_fails_on_a_changed_input` | 0.057 |
| `unequal_point_device` | `writes_the_start` | 0.000 |
| `unequal_responses_device` | `the_committed_qd_unequal_responses_hold_and_the_guard_fails_on_a_changed_input` | 0.035 |
| `unequal_skeleton_device` | `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.003 |
| `unequal_straight_device` | `the_qd_unequal_straight_guard_fails_on_a_changed_point` | 0.000 |
| `unequal_third_device` | `the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `unequal_total_device` | `the_committed_qd_unequal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input` | 0.019 |
| `unequal_zc_device` | `the_qd_unequal_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.032 |
| `dynamic_b_device` | `the_qd_dynamic_b_guard_fails_on_a_changed_point` | 0.017 |
| `dynamic_b_shares_device` | `the_qd_dynamic_shares_sum_to_b_and_the_guard_fails_on_a_changed_input` | 0.043 |
| `dynamic_couplings_device` | `appends_the_row` | 0.000 |
| `dynamic_couplings_device` | `the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.005 |
| `dynamic_multiplier_device` | `the_committed_qd_dynamic_terms_hold_and_the_guard_fails_on_a_changed_input` | 0.008 |
| `dynamic_point_device` | `the_qd_dynamic_guard_fails_on_a_changed_input` | 0.058 |
| `dynamic_responses_device` | `the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input` | 0.035 |
| `dynamic_scalars_device` | `the_qd_dynamic_scalars_guard_fails_on_a_changed_point` | 0.010 |
| `dynamic_skeleton_device` | `the_qd_dynamic_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.003 |
| `dynamic_straight_device` | `the_qd_dynamic_straight_guard_fails_on_a_changed_point` | 0.001 |
| `dynamic_third_device` | `the_qd_dynamic_third_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `dynamic_total_device` | `appends_the_row` | 0.000 |
| `dynamic_total_device` | `the_committed_qd_dynamic_total_meets_the_reference_and_the_guard_fails_on_a_changed_input` | 0.020 |
| `dynamic_zc_device` | `the_qd_dynamic_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.032 |
| `doublet_b_device` | `the_qd_doublet_b_guard_fails_on_a_changed_point` | 0.008 |
| `doublet_b_shares_device` | `the_qd_doublet_shares_sum_to_b_and_the_guard_fails_on_a_changed_input` | 0.003 |
| `doublet_couplings_device` | `the_qd_doublet_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `doublet_multiplier_device` | `the_committed_qd_doublet_terms_hold_and_the_guard_fails_on_a_changed_input` | 0.001 |
| `doublet_point_device` | `the_qd_doublet_guard_fails_on_a_changed_input` | 0.008 |
| `doublet_responses_device` | `the_committed_qd_doublet_responses_hold_and_the_guard_fails_on_a_changed_input` | 0.003 |
| `doublet_skeleton_device` | `the_qd_doublet_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.003 |
| `doublet_straight_device` | `the_qd_doublet_straight_guard_fails_on_a_changed_point` | 0.000 |
| `doublet_third_device` | `the_qd_doublet_third_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `doublet_total_device` | `the_committed_qd_doublet_total_meets_the_reference_and_the_guard_fails_on_a_changed_input` | 0.008 |
| `doublet_zc_device` | `the_qd_doublet_committed_ladder_holds_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `n_share_device` | `qd_n_share_packs_the_products_rows` | 0.014 |
| `pairs_share_device` | `qd_pairs_share_is_linear_in_p` | 0.037 |

Every module of these but the shares, source, solve and response ones and
`equal_multiplier_term`, `equal_share`, `unequal_invariant`,
`unequal_invariant_n`, `dynamic_casscf` and `dynamic_driver` also holds a
`writes_the_difference_references`, which returns at once without
`FB_WRITE_FD_REFERENCES`, 0.0 s. `unequal_invariant_n_device`'s was not
reached.

Where the long cases' seconds go, from what they print:

- `equal_multiplier_term_device`: the probe 697.2 s, four CASSCF-side calls
  of which the two whole ones are 187.1 and 186.3 s; the rest, 273.5 s, is
  nearly all g's second differences.
- `unequal_invariant_device` by group: the CASSCF side 626.3 s (four calls
  of 156 s), g's second differences done by 1,066.8 s, then over 390 s in
  the k = 3 differences, one host thread busy and the card at 0 %.
- `unequal_invariant_device`'s energies: the CASSCF side 313.6 s (two calls
  of 155 s), cut in what follows.
- `response_device` at equal weights: the plan 1,595.1 s.
  `dynamic_driver_device`: the plan 616.2 s.
- The `multiplier_device` guards at the skew H2CO: 75.3 to 75.6 s of 78 to
  79 s is the guard's one pair.
- The `skeleton_device` guards at the skew H2CO: 16.0 s of 19 to 20 s is one
  geometry's functionals.

**The point is not where the time is.** The audit's reading was that the
points reconverge per case and that SC and PC pay for the point twice. The
points do converge again in each case, at 1.1 to 4.0 s: 180 s of the 5,925 s
finished, 3 %, and less with the cut cases counted. Most cases take SC and
PC over one point already.

What the time is instead: the CASSCF side called again on inputs another
case holds, g's second differences, and host work with the card idle. In
`unequal_lx_device`'s samples 47 % are in `fb_core::dense::jacobi`, the
polar factor of the 186 x 186 aux metric on one host thread, `fb-core`
built at opt-level 0. That call timed alone on synthetic matrices, seconds:

| Matrix | opt-level 0 | opt-level 3 |
|---|---:|---:|
| Identity plus 1e-4, symmetric | 1.33 | 0.06 |
| Identity plus 1e-14 noise, 1e-14 asymmetric (the sweep cap) | 14.7 | 0.67 |

### The rest of the list

The 109 modules no hold above had reached, and the cut and failed cases
still in the tree, run once each on 2026-12-31 at `281f7f22d` on the same
**GH200** (CUDA, driver 580.126.20), under the card's lock; HIP was not
run. The test binary was built first (`cargo test --locked -p fb-mrpt
--test device --no-run`) and copied, and each module ran as a process of
its own from `mrpt/gpu`, limited to 600 s:

```bash
RUSTC_BOOTSTRAP=1 OMP_NUM_THREADS=10 <the copy> --include-ignored \
  --test-threads=1 --nocapture -Z unstable-options --report-time \
  --exact <the module's cases>
```

with `FREE_BREAKFAST_FAST_TESTS`, `FREE_BREAKFAST_HEAVY_TESTS` and
`FB_WRITE_FD_REFERENCES` unset. Four holds; about 27 GB of the card's 480 was in
use by others as each began. The modules' cases are the binary's own
`--list`. **All 362 passed, in 475 s.** None of them is a heavy case.

| Family | Modules | Cases | s | SC and PC points, s (prints) |
|---|---:|---:|---:|---:|
| the rest of `nevpt2_cubic_*` | 14 | 35 | 65.9 | 20.5 (14) |
| `nevpt2_device` to `nevpt2_open_shell` | 17 | 50 | 57.8 |  |
| `nevpt2_pc_*` | 21 | 60 | 70.7 |  |
| `nevpt2_qd_a*` to `_hvp_*` | 11 | 67 | 79.0 |  |
| `nevpt2_qd_l*` to `_uniform_*` | 20 | 78 | 111.5 |  |
| `nevpt2_point_*`, `_r*` to `_z*`, two more | 26 | 72 | 90.2 |  |
| **All** | 109 | 362 | 475.1 | 20.5 (14) |

The cases of the first table that were cut or failed:

| Module, less `nevpt2_cubic_qd_` | Case | s |
|---|---|---|
| `unequal_lx_device` | `the_qd_lagrangian_gradient_is_the_difference_term_by_term` | 13.9, passed (#7737) |
| `unequal_invariant_n_device` | `the_n_side_meets_the_harnesss_e_corr_and_phi_sc_and_pc` | over 600, cut at its limit |
| `unequal_invariant_device` | `the_qd_body_meets_the_energies_at_unequal_weights_sc_and_pc` | over 600, cut at its limit |
| `unequal_invariant_n_device` | `writes_the_difference_references` | 0.0, run with no card |

Listed cases that are no longer in the binary, so have no later time:

- `nevpt2_cubic_qd_{equal,unequal,dynamic,doublet}_b_device`'s slow case
  each: folded into its `_b_shares_device` (#7739).
- `nevpt2_cubic_qd_equal_multiplier_term_device`'s slow case: folded into
  `nevpt2_cubic_qd_body_casscf_device` (#7742).
- `nevpt2_cubic_qd_unequal_invariant_device`'s case by group: folded into
  `nevpt2_cubic_qd_body_casscf_parts_device` (#7685).
- `nevpt2_cubic_qd_response_device`'s unequal SC and PC cases: removed
  (#7741). Its equal PC case is heavy, so it was not run again; the first
  table's 1,600.2 s is its time.
- `nevpt2_nac_antisymmetry_device`'s
  `sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_pc`:
  removed as a duplicate (#7672), of the 358 cases the 109 modules had.

The first table's other rows were not run again. #7738, #7739 and #7740
changed the work behind some of them, so their seconds are `e7d876f8d`'s.

The cases of a second or more:

| Module | Case | s |
|---|---|---:|
| `nevpt2_qd_uniform_gradient_device` | `psb3_at_its_intersection_is_the_reference` | 19.9 |
| `nevpt2_pc_couplings_second_device` | `a_kets_second_tangent_with_its_bras_matches_the_difference_of_its_first` | 14.1 |
| `root_path_three_roots_device` | `each_of_three_roots_path_hessian_is_the_scalars_second_difference` | 12.9 |
| `nevpt2_line_step_device` | `the_pair_walks_products_are_the_same_at_a_shorter_step` | 11.5 |
| `nevpt2_streamed_device` | `every_walk_over_streamed_cv_and_vc_is_the_resident_walk` | 9.6 |
| `nevpt2_pc_second_span_device` | `the_kept_spans_rotation_at_second_order_matches_the_difference` | 9.2 |
| `nevpt2_cubic_straight_device` | `straight_thirds_are_the_difference_of_the_hessian_product` | 9.1 |
| `nevpt2_nac_antisymmetry_device` | `sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_sc_and_pc` | 8.5 |
| `nevpt2_cubic_solve_device` | `the_solve_is_the_harnesss_dense_solve_sc_and_pc` | 8.1 |
| `nevpt2_line_step_device` | `each_sc_class_products_are_the_same_at_half_the_step` | 7.7 |
| `nevpt2_sc_empty_nh3_device` | `the_a2_coordinates_populate_the_goldens_empty_perturbers` | 7.4 |
| `nevpt2_cubic_source_device` | `source_is_the_harnesss_b_sc_and_pc` | 6.9 |
| `nevpt2_qd_second_device` | `the_second_tangent_matches_the_differences` | 6.7 |
| `nevpt2_cubic_zc_response_device` | `zc_response_is_the_harnesss_zcx_sc_and_pc` | 6.3 |
| `nevpt2_pc_qd_degenerate_weight_slot_device` | `the_degenerate_pairs_weight_slot_is_the_products_other_way_round` | 6.1 |
| `nevpt2_sc_second_device` | `each_classs_second_tangent_matches_the_differences` | 5.9 |
| `nevpt2_cubic_responses_device` | `the_operator_is_the_hessian_and_the_solve_holds` | 5.7 |
| `nevpt2_qd_hessian_product_device` | `the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs` | 5.3 |
| `nevpt2_qd_pc_uniform_hessian_product_device` | `the_uniform_qd_product_is_symmetric_and_the_difference_of_its_gradient` | 5.2 |
| `nevpt2_qd_pc_cubic_product_device` | `the_qd_pc_whole_lines_second_tangent_matches_the_differences` | 5.1 |
| `nevpt2_qd_lagrangian_device` | `a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_sc_and_pc` | 5.0 |
| `nevpt2_qd_adjoint_tangent_device` | `the_qd_adjoint_tangent_is_linear_in_w_and_one_root_is_the_single_states` | 4.9 |
| `nevpt2_qd_uniform_tangent_device` | `the_uniform_qd_body_is_the_difference_of_the_uniform_adjoint` | 4.8 |
| `nevpt2_qd_lagrangian_device` | `a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_pc` | 4.8 |
| `nevpt2_uniform_hvp_device` | `the_kept_spans_rotation_is_symmetric_and_the_second_difference_at_a_raised_floor` | 4.3 |
| `nevpt2_nac_device` | `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_pc` | 4.2 |
| `nevpt2_nac_device` | `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_sc_and_pc` | 4.1 |
| `nevpt2_qd_coupling_hessian_product_fd_device` | `at_a_couplings_w_the_qd_pc_product_is_the_difference_of_the_adjoint` | 4.1 |
| `nevpt2_sc_hvp_device` | `each_classs_product_matches_the_difference_of_its_bars` | 4.1 |
| `nevpt2_cubic_skeleton_second_device` | `k2_over_every_coordinate_is_the_single_builds_and_the_rotations_difference` | 4.0 |
| `nevpt2_uniform_hvp_frame_device` | `at_a_turning_frame_every_classs_uniform_product_is_symmetric_and_the_second_difference` | 3.9 |
| `nevpt2_qd_device` | `dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses` | 3.9 |
| `nevpt2_uniform_hvp_device` | `at_the_cation_every_classs_uniform_product_is_symmetric_and_the_second_difference` | 3.8 |
| `nevpt2_uniform_hvp_device` | `every_classs_uniform_product_is_symmetric_and_the_second_difference` | 3.8 |
| `nevpt2_qd_hessian_product_device` | `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` | 3.8 |
| `nevpt2_cubic_total_device` | `the_totals_guard_holds` | 3.7 |
| `nevpt2_cubic_third_nr_own_device` | `the_own_terms_at_the_points_hold_the_guard` | 3.6 |
| `nevpt2_cubic_third_nr_device` | `the_nr_terms_at_the_points_hold_the_guard` | 3.6 |
| `nevpt2_cubic_third_device` | `the_terms_at_the_points_hold_the_guard` | 3.6 |
| `nevpt2_qd_uniform_lifts_device` | `the_null_block_rises_as_half_t_squared_l` | 3.5 |
| `nevpt2_qd_coupling_hessian_product_fd_device` | `at_a_couplings_w_the_qd_product_is_the_difference_of_the_adjoint` | 3.4 |
| `nevpt2_qd_uniform_point_device` | `psb3_at_its_intersection_is_the_reference` | 3.4 |
| `nevpt2_qd_coupling_device` | `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc` | 3.4 |
| `nevpt2_cubic_z_share_device` | `z_share_is_the_harnesss_b_z_sc_and_pc` | 3.3 |
| `nevpt2_uniform_hvp_device` | `at_floor_0_the_kept_spans_rotation_is_the_product_without_it` | 3.3 |
| `nevpt2_qd_uniform_hvp_device` | `the_uniform_product_moving_the_rdms_is_symmetric_and_the_second_difference` | 3.3 |
| `nevpt2_cubic_skeleton_device` | `the_functionals_at_the_point_hold_the_guard` | 3.2 |
| `nevpt2_cubic_zc_device` | `the_closed_form_at_the_point_is_the_lagrangians` | 3.1 |
| `nevpt2_pc_hessian_product_chunks_device` | `every_qd_chunk_reads_one_store` | 3.1 |
| `nevpt2_qd_sc_cubic_weight_device` | `the_qd_whole_lines_weight_slot_matches_the_differences` | 2.9 |
| `nevpt2_pc_qd_product_symmetry_device` | `the_qd_pc_product_is_symmetric_at_unequal_weights_and_a_thin_kept` | 2.9 |
| `nevpt2_qd_uniform_hvp_device` | `at_the_cation_the_uniform_product_is_symmetric_and_the_second_difference` | 2.8 |
| `nevpt2_qd_uniform_hvp_device` | `the_uniform_product_is_symmetric_and_the_second_difference` | 2.8 |
| `nevpt2_line_step_device` | `each_pc_class_products_are_the_same_at_half_the_step` | 2.8 |
| `nevpt2_qd_pc_cubic_weight_device` | `the_qd_pc_whole_lines_weight_slot_matches_the_differences` | 2.7 |
| `nevpt2_sc_nh3_rows_device` | `nh3_sc_hessians_a1_rows_match_the_golden_and_its_a1_a2_block_is_zero` | 2.7 |
| `nevpt2_qd_lagrangian_dynamic_device` | `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_pc` | 2.5 |
| `nevpt2_pc_qd_second_device` | `the_pc_pair_walks_second_tangent_matches_the_difference_of_its_first` | 2.5 |
| `nevpt2_qd_hvp_empty_device` | `the_pooled_product_is_the_vec_products_to_the_bit` | 2.5 |
| `nevpt2_streamed_bars_device` | `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs` | 2.4 |
| `nevpt2_qd_lagrangian_dynamic_device` | `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_sc_and_pc` | 2.3 |
| `nevpt2_qd_adjoint_device` | `pc_at_two_seeds_it_is_two_one_seed_calls` | 2.3 |
| `nevpt2_qd_functional_device` | `at_two_seeds_it_is_two_one_seed_calls` | 2.3 |
| `nevpt2_pc_second_device` | `each_classs_second_tangent_matches_the_differences` | 2.3 |
| `nevpt2_pc_hessian_product_device` | `pcs_product_is_the_difference_of_its_adjoint_and_symmetric` | 2.2 |
| `nevpt2_qd_pc_hessian_product_fd_device` | `the_qd_pc_product_is_the_difference_of_the_adjoint` | 2.2 |
| `nevpt2_qd_adjoint_device` | `at_two_seeds_it_is_two_one_seed_calls` | 2.2 |
| `nevpt2_qd_partner_weight_device` | `at_the_symmetric_point_the_weight_slot_is_the_difference_with_partners_in_play` | 2.2 |
| `nevpt2_qd_coupling_device` | `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc` | 2.1 |
| `nevpt2_qd_hessian_product_fd_device` | `the_qd_product_is_the_difference_of_the_adjoint` | 2.0 |
| `nevpt2_pc_couplings_hvp_device` | `a_kets_product_with_its_bra_matches_the_difference_of_its_bars` | 2.0 |
| `nevpt2_qd_lagrangian_dynamic_stationarity_device` | `the_dynamic_qd_lagrangian_is_stationary_with_the_weights_moving_sc_and_pc` | 1.9 |
| `nevpt2_qd_device` | `dynamically_weighted_states_at_beta_3_are_the_differences` | 1.9 |
| `zvector_woodbury_device` | `reaches_the_gap_scaled_bar_past_the_roots_z_vectors` | 1.9 |
| `nevpt2_pc_hvp_walk_device` | `the_kept_spans_rotation_matches_the_difference_at_a_raised_floor` | 1.9 |
| `nevpt2_qd_uniform_hvp_device` | `along_one_direction_the_uniform_product_is_the_second_difference` | 1.8 |
| `nevpt2_qd_hvp_empty_device` | `the_product_is_linear_in_w` | 1.8 |
| `nevpt2_qd_device` | `every_pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` | 1.8 |
| `nevpt2_pc_hessian_product_chunks_device` | `every_chunk_reads_one_store` | 1.8 |
| `nevpt2_qd_device` | `skew_formaldehyde_sa3_states_are_the_richardson_values` | 1.8 |
| `nevpt2_qd_device` | `frozen_core_states_are_the_differences` | 1.7 |
| `nevpt2_qd_sc_cubic_weight_device` | `the_qd_ci_lines_weight_slot_matches_the_differences` | 1.7 |
| `nevpt2_qd_sc_cubic_product_device` | `the_qd_ci_lines_second_tangent_matches_the_differences` | 1.7 |
| `nevpt2_qd_uniform_adjoint_device` | `uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots` | 1.7 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_at_beta_3_couples_as_the_reference` | 1.7 |
| `nevpt2_qd_pc_cubic_product_device` | `the_qd_pc_ci_lines_second_tangent_matches_the_differences` | 1.7 |
| `nevpt2_qd_lagrangian_stationarity_device` | `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc` | 1.7 |
| `nevpt2_sc_hvp_empty_device` | `the_qd_walk_at_one_root_scores_its_partners_as_the_one_state_walk` | 1.6 |
| `nevpt2_qd_pc_cubic_weight_device` | `the_qd_pc_ci_lines_weight_slot_matches_the_differences` | 1.6 |
| `nevpt2_hessian_product_device` | `the_product_on_the_sphere_is_the_rayleigh_functionals_hessian` | 1.6 |
| `nevpt2_qd_hvp_device` | `the_products_match_the_difference_of_the_bars_and_are_symmetric` | 1.5 |
| `nevpt2_sc_hvp_device` | `each_classs_product_is_symmetric` | 1.5 |
| `nevpt2_qd_sc_cubic_product_device` | `the_qd_whole_lines_second_tangent_matches_the_differences` | 1.5 |
| `nevpt2_pc_device` | `eight_classes_are_block2s_whole_and_in_batches_of_three` | 1.4 |
| `nevpt2_qd_adjoint_device` | `pc_couplings_bars_match_the_difference_along_the_shared_fields_and_each_root` | 1.4 |
| `nevpt2_pc_qd_hvp_device` | `at_one_root_and_unit_weight_it_is_the_class_product` | 1.4 |
| `nevpt2_qd_hvp_device` | `at_one_root_and_unit_weight_it_is_class_energies_hvp` | 1.4 |
| `nevpt2_qd_lagrangian_stationarity_device` | `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc` | 1.4 |
| `nevpt2_pc_qd_hvp_device` | `the_products_match_the_difference_of_the_bars_and_are_symmetric` | 1.3 |
| `nevpt2_uniform_hvp_device` | `at_floor_0_the_kept_spans_rotation_is_the_product_without_it_at_three_classes` | 1.3 |
| `nevpt2_lambda_host_device` | `lambda_on_the_host_by_row_runs_is_lambda_whole_on_gpu0` | 1.3 |
| `nevpt2_qd_device` | `every_sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` | 1.3 |
| `nevpt2_streamed_bars_device` | `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs_frozen_1` | 1.3 |
| `nevpt2_pc_adjoint_device` | `each_class_in_batches_of_three_is_itself_whole` | 1.3 |
| `nevpt2_sc_device` | `eight_classes_are_pyscfs_whole_and_in_batches_of_three` | 1.3 |
| `nevpt2_pc_uniform_lift_device` | `the_null_block_rises_as_half_t_squared_l` | 1.3 |
| `nevpt2_sc_adjoint_device` | `each_class_in_batches_of_three_is_itself_whole` | 1.2 |
| `nevpt2_qd_device` | `the_diagonal_then_each_pair_is_the_whole_call` | 1.2 |
| `nevpt2_qd_hvp_device` | `with_no_empty_tuple_the_partnered_call_is_the_call` | 1.2 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_at_beta_3_is_the_reference` | 1.2 |
| `nevpt2_pc_cubic_product_device` | `the_ci_lines_second_tangent_matches_the_differences` | 1.2 |
| `nevpt2_qd_hvp_device` | `the_product_is_linear_in_w` | 1.2 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_at_equal_weights_has_the_references_gradient` | 1.2 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_at_equal_weights_couples_as_the_reference` | 1.1 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_with_a_frozen_core_is_the_reference` | 1.1 |
| `nevpt2_integrals_device` | `h2e_and_every_slab_are_the_goldens_whole_and_in_batches` | 1.1 |
| `nevpt2_pc_adjoint_device` | `the_fixed_walk_at_its_own_multipliers_is_the_reverse` | 1.1 |
| `nevpt2_qd_uniform_gradient_device` | `h2co_with_a_frozen_core_couples_as_the_reference` | 1.1 |
| `nevpt2_hessian_product_device` | `the_adjoints_tangent_is_the_difference_of_the_adjoint` | 1.1 |
| `nevpt2_sc_hvp_empty_device` | `a_proportional_partner_is_accepted_and_a_generic_one_scored` | 1.1 |
| `nevpt2_pc_qd_lift_device` | `a_thin_kept_ket_is_refused_naming_its_state` | 1.1 |
| `nevpt2_uniform_adjoint_device` | `every_classs_uniform_bars_are_the_five_point_difference_of_its_couplings` | 1.1 |
| `nevpt2_qd_device` | `the_uniform_solves_block_restriction_is_pc_effective_hamiltonian` | 1.1 |
| `nevpt2_qd_device` | `weighted_formaldehyde_sa2_states_are_the_richardson_values` | 1.1 |
| `nevpt2_qd_uniform_adjoint_device` | `at_h8_uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots` | 1.0 |
| `nevpt2_gradient_device` | `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` | 1.0 |
| `nevpt2_qd_adjoint_device` | `the_streamed_qd_adjoint_onto_lambda_by_rows_is_the_all_host_ones_at_four_splits` | 1.0 |
| `nevpt2_pc_qd_hvp_device` | `the_product_is_linear_in_w` | 1.0 |
| `nevpt2_qd_hessian_product_device` | `along_w_alone_the_qd_product_is_the_difference` | 1.0 |

The rest:

| Module | Case | s |
|---|---|---:|
| `nevpt2_cubic_responses_device` | `the_committed_responses_hold_and_the_guard_fails_on_a_changed_input` | 0.012 |
| `nevpt2_cubic_rotation_device` | `the_rotation_terms_at_one_root_are_the_pairings_third_derivative` | 0.271 |
| `nevpt2_cubic_rotation_device` | `the_rotation_terms_over_two_roots_are_the_pairings_third_derivative` | 0.019 |
| `nevpt2_cubic_skeleton_device` | `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.008 |
| `nevpt2_cubic_skeleton_second_device` | `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference` | 0.817 |
| `nevpt2_cubic_straight_device` | `the_guard_fails_on_a_changed_point` | 0.000 |
| `nevpt2_cubic_third_device` | `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `nevpt2_cubic_third_nr_device` | `the_nr_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `nevpt2_cubic_third_nr_own_device` | `the_own_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.001 |
| `nevpt2_cubic_total_device` | `every_sets_arrays_are_visible_and_named_and_guarded` | 0.505 |
| `nevpt2_cubic_total_device` | `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input` | 0.013 |
| `nevpt2_cubic_zc_device` | `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point` | 0.008 |
| `nevpt2_cubic_zc_response_device` | `a_planted_degenerate_pair_is_refused_under_each_contraction` | 0.000 |
| `nevpt2_device` | `formaldehyde_frozen_core_is_pyscfs_and_block2s` | 0.702 |
| `nevpt2_device` | `over_the_casci_sc_is_pyscfs_and_pc_block2s` | 0.107 |
| `nevpt2_device` | `pc_over_the_casscf_is_block2s` | 0.098 |
| `nevpt2_device` | `sc_over_the_casscf_is_pyscfs` | 0.098 |
| `nevpt2_device` | `water_frozen_core_is_pyscfs_and_block2s` | 0.247 |
| `nevpt2_device` | `water_sc_and_pc_are_pyscfs_and_block2s` | 0.248 |
| `nevpt2_dyall_offroot_derivatives_device` | `every_class_tangent_is_the_difference_and_its_adjoint_the_transpose` | 0.318 |
| `nevpt2_dyall_offroot_device` | `a25_has_no_transition_form` | 0.243 |
| `nevpt2_dyall_offroot_device` | `every_class_is_the_inner_products_over_every_ordered_pair` | 0.261 |
| `nevpt2_gradient_device` | `formaldehyde_s_casscf_reaches_its_committed_point` | 0.809 |
| `nevpt2_gradient_device` | `water_sc_and_pc_gradients_are_the_richardson_values` | 0.467 |
| `nevpt2_gradient_device` | `water_sc_and_pc_gradients_with_a_frozen_core_are_the_richardson_values` | 0.460 |
| `nevpt2_hessian_product_device` | `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts` | 0.743 |
| `nevpt2_hessian_tangents_device` | `fs_off_diagonal_blocks_are_stationary_along_the_tangent` | 0.484 |
| `nevpt2_integrals_adjoint_device` | `each_adjoint_is_its_forwards_dual` | 0.358 |
| `nevpt2_integrals_adjoint_device` | `every_adjoint_onto_one_lambda_is_the_sum_of_each_alone` | 0.049 |
| `nevpt2_integrals_adjoint_device` | `every_slab_adjoint_in_batches_of_three_is_the_slab_whole` | 0.055 |
| `nevpt2_integrals_mo_blocks_device` | `the_blocks_are_b_carried_to_the_orbitals_with_and_without_a_frozen_core` | 0.392 |
| `nevpt2_lagrangian_device` | `the_gates_six_blocks_are_under_1e_8_sc_and_pc` | 0.646 |
| `nevpt2_lagrangian_device` | `the_summed_fields_are_e_corrs_and_phis_sc_and_pc` | 0.317 |
| `nevpt2_lagrangian_device` | `the_zvectors_residual_is_under_the_response_tolerance_sc_and_pc` | 0.316 |
| `nevpt2_lagrangian_device` | `with_the_gate_off_z_c_halved_is_not_refused_and_the_log_says_so_sc_and_pc` | 0.318 |
| `nevpt2_lagrangian_device` | `z_c_halved_is_refused_naming_the_core_core_block_sc_and_pc` | 0.318 |
| `nevpt2_lagrangian_stationarity_device` | `the_lagrangian_is_stationary_along_the_orbitals_and_the_ci_sc_and_pc` | 0.683 |
| `nevpt2_lambda_target_device` | `each_adjoint_onto_the_block_bars_is_onto_the_whole_lambda_and_its_forwards_dual` | 0.499 |
| `nevpt2_lambda_target_device` | `every_walk_onto_the_block_bars_by_rows_is_onto_the_whole_lambda` | 0.733 |
| `nevpt2_line_step_device` | `a_one_function_class_keeps_its_form_where_the_rungs_move_its_count` | 0.458 |
| `nevpt2_nac_device` | `a_malformed_t_or_ket_set_is_an_invalid_config_error` | 0.303 |
| `nevpt2_nac_device` | `an_antisymmetric_t_is_the_brute_forces_sum_and_a_batch_is_the_whole_walk` | 0.307 |
| `nevpt2_nac_device` | `each_ordered_pair_is_the_brute_force_and_zero_off_its_blocks_sc_and_pc` | 0.358 |
| `nevpt2_nac_device` | `uniform_a_malformed_t_h_or_pair_set_is_an_invalid_config_error` | 0.035 |
| `nevpt2_nac_device` | `uniform_each_pair_and_an_antisymmetric_t_are_the_union_brute_force` | 0.513 |
| `nevpt2_open_shell_device` | `the_doublets_qd_energies_and_states_are_the_goldens` | 0.423 |
| `nevpt2_open_shell_device` | `the_doublets_sc_and_pc_are_pyscfs_and_block2s` | 0.176 |
| `nevpt2_open_shell_device` | `the_triplets_qd_energies_and_states_are_the_goldens` | 0.174 |
| `nevpt2_open_shell_device` | `the_triplets_sc_and_pc_are_pyscfs_and_block2s` | 0.122 |
| `nevpt2_pc_adjoint_device` | `an_inactive_pair_at_equal_orbital_energies_takes_no_rotation` | 0.541 |
| `nevpt2_pc_adjoint_device` | `each_classs_bars_match_the_difference_of_its_energy` | 0.164 |
| `nevpt2_pc_adjoint_device` | `the_energys_refusals_come_back_unchanged` | 0.097 |
| `nevpt2_pc_adjoint_device` | `the_whole_calls_bars_match_the_difference_of_the_energy` | 0.650 |
| `nevpt2_pc_couplings_walk_device` | `at_the_own_walks_multipliers_it_is_the_couplings_adjoint` | 0.495 |
| `nevpt2_pc_cubic_product_device` | `the_whole_lines_second_tangent_matches_the_differences` | 0.935 |
| `nevpt2_pc_device` | `a_zeroed_states_rdms_are_refused_naming_sr` | 0.297 |
| `nevpt2_pc_device` | `an_active_rotation_gives_every_class_back` | 0.748 |
| `nevpt2_pc_device` | `eight_classes_cut_the_qd_goldens_dropped_counts` | 0.695 |
| `nevpt2_pc_device` | `poles_are_refused_and_signs_are_not` | 0.048 |
| `nevpt2_pc_held_pool_device` | `the_pooled_report_is_the_vec_report_to_the_bit` | 0.398 |
| `nevpt2_pc_hvp_device` | `each_classs_product_is_symmetric` | 0.696 |
| `nevpt2_pc_hvp_device` | `each_classs_product_matches_the_difference_of_its_bars` | 0.667 |
| `nevpt2_pc_hvp_turning_device` | `the_kept_spans_rotation_is_symmetric_and_the_second_difference_along_turning_lines` | 0.654 |
| `nevpt2_pc_hvp_walk_device` | `sir_sr_and_si_match_the_difference_of_their_bars` | 0.917 |
| `nevpt2_pc_hvp_walk_device` | `the_whole_walk_is_symmetric` | 0.735 |
| `nevpt2_pc_hvp_walk_device` | `the_whole_walks_curvature_matches_the_second_difference` | 0.788 |
| `nevpt2_pc_lift_device` | `a_breaking_direction_lifts_sirs_null_modes` | 0.417 |
| `nevpt2_pc_lift_device` | `the_symmetric_direction_lifts_nothing` | 0.140 |
| `nevpt2_pc_qd_hvp_device` | `at_root_0_and_unit_weight_it_is_the_class_product` | 0.589 |
| `nevpt2_pc_qd_lift_device` | `a_block_is_refused_exactly_when_both_directions_pass` | 0.000 |
| `nevpt2_pc_qd_lift_device` | `a_block_past_the_bar_in_several_classes_names_the_first` | 0.000 |
| `nevpt2_pc_qd_lift_device` | `at_one_root_it_is_the_one_state_lift` | 0.000 |
| `nevpt2_pc_qd_lift_device` | `on_ket_zero_alone_it_is_the_one_state_lift` | 0.000 |
| `nevpt2_pc_qd_lift_device` | `the_overlap_matches_its_closed_form` | 0.000 |
| `nevpt2_pc_qd_lift_device` | `the_symmetric_direction_lifts_nothing_on_any_ket` | 0.000 |
| `nevpt2_pc_uniform_lift_device` | `at_one_root_it_is_class_lift` | 0.483 |
| `nevpt2_pc_uniform_lift_device` | `the_doublets_spin_null_modes_do_not_lift` | 0.217 |
| `nevpt2_qd_adjoint_device` | `at_one_root_and_unit_weight_it_is_class_energies_adjoint` | 0.389 |
| `nevpt2_qd_adjoint_device` | `pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint` | 0.331 |
| `nevpt2_qd_adjoint_device` | `the_couplings_bars_match_the_difference_of_the_functional` | 0.342 |
| `nevpt2_qd_device` | `a_frozen_core_leaves_the_diagonals_sr_and_srs` | 0.609 |
| `nevpt2_qd_device` | `a_malformed_pair_set_is_an_invalid_config_error` | 0.050 |
| `nevpt2_qd_device` | `a_pc_state_with_zeroed_rdms_is_refused_naming_sr_and_the_state` | 0.088 |
| `nevpt2_qd_device` | `doublet_one_root_sc_and_pc_are_the_differences` | 0.487 |
| `nevpt2_qd_device` | `doublet_sa3_states_are_the_differences` | 0.950 |
| `nevpt2_qd_device` | `doublet_sa3_states_are_the_differences_pc` | 0.442 |
| `nevpt2_qd_device` | `frozen_core_states_are_the_differences_pc` | 0.806 |
| `nevpt2_qd_device` | `h6_sa2_states_are_the_richardson_values` | 0.541 |
| `nevpt2_qd_device` | `h8_ring_sa3_states_are_the_richardson_values` | 0.942 |
| `nevpt2_qd_device` | `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` | 0.863 |
| `nevpt2_qd_device` | `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` | 0.624 |
| `nevpt2_qd_device` | `the_dynamically_weighted_qd_energies_and_states_are_the_goldens` | 0.196 |
| `nevpt2_qd_device` | `the_h8_rings_qd_energies_and_states_are_the_goldens` | 0.139 |
| `nevpt2_qd_device` | `the_skew_formaldehydes_qd_energies_and_states_are_the_goldens` | 0.197 |
| `nevpt2_qd_device` | `the_uniform_eigenvalues_hold_under_a_rotation_of_two_roots` | 0.252 |
| `nevpt2_qd_device` | `the_uniform_heff_is_the_generators` | 0.819 |
| `nevpt2_qd_device` | `the_uniform_steps_trace_holds_under_a_turn_of_two_roots` | 0.150 |
| `nevpt2_qd_functional_device` | `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` | 0.894 |
| `nevpt2_qd_functional_device` | `each_weight_bar_is_the_difference_of_e_w_in_that_weight` | 0.549 |
| `nevpt2_qd_functional_device` | `pc_bars_match_the_difference_of_e_w_along_the_integrals_and_each_root` | 0.552 |
| `nevpt2_qd_functional_device` | `sc_bars_match_the_difference_of_e_w_with_and_without_a_frozen_core` | 0.557 |
| `nevpt2_qd_hessian_tangents_device` | `at_one_root_the_qd_tangent_is_the_single_state_one` | 0.447 |
| `nevpt2_qd_hessian_tangents_device` | `defining_conditions_at_equal_weights` | 0.190 |
| `nevpt2_qd_hessian_tangents_device` | `defining_conditions_at_unequal_weights` | 0.667 |
| `nevpt2_qd_hessian_tangents_device` | `kappa_oo_takes_the_weight_slot` | 0.684 |
| `nevpt2_qd_hessian_tangents_device` | `refusals` | 0.000 |
| `nevpt2_qd_hvp_empty_device` | `the_rays_limit_through_the_couplings_matches_the_second_difference` | 0.651 |
| `nevpt2_qd_lagrangian_device` | `a_zero_extra_is_no_extra_but_the_gate_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `at_one_root_it_is_the_single_state_lagrangian_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `at_one_root_it_is_the_single_state_lagrangian_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `at_one_root_the_gate_is_the_single_states` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc` | 0.968 |
| `nevpt2_qd_lagrangian_device` | `the_coupled_solve_is_the_block_solves_pc` | 0.001 |
| `nevpt2_qd_lagrangian_device` | `the_coupled_solve_is_the_block_solves_sc_and_pc` | 0.001 |
| `nevpt2_qd_lagrangian_device` | `the_coupled_solve_refuses_a_start_dynamic_weights_and_rotations_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_folded_solve_is_the_sum_of_its_two_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_folded_solve_is_the_sum_of_its_two_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_gate_holds_at_every_qd_state_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_gate_holds_at_every_qd_state_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_outputs_are_linear_in_w_pc` | 0.001 |
| `nevpt2_qd_lagrangian_device` | `the_outputs_are_linear_in_w_sc_and_pc` | 0.002 |
| `nevpt2_qd_lagrangian_device` | `the_qd_zvectors_residual_is_under_the_tolerance_pc` | 0.000 |
| `nevpt2_qd_lagrangian_device` | `the_qd_zvectors_residual_is_under_the_tolerance_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `from_its_own_lambda_the_dynamic_call_takes_no_product_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `from_its_own_lambda_the_dynamic_call_takes_no_product_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `q_and_u_each_sum_to_zero_at_beta_3_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `q_and_u_each_sum_to_zero_at_beta_3_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `the_folded_solve_is_the_sum_of_its_two_at_beta_3_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `the_folded_solve_is_the_sum_of_its_two_at_beta_3_sc_and_pc` | 0.000 |
| `nevpt2_qd_lagrangian_dynamic_device` | `the_transposed_solves_u_is_the_casscf_gradients` | 0.000 |
| `nevpt2_qd_pairs_device` | `each_reversed_pair_is_the_directly_built_one` | 0.290 |
| `nevpt2_qd_tangent_uniform_device` | `the_uniform_tangent_is_the_central_difference` | 0.323 |
| `nevpt2_qd_uniform_gradient_device` | `the_water_cation_couples_as_the_reference` | 0.630 |
| `nevpt2_qd_uniform_gradient_device` | `the_water_cation_is_the_reference` | 0.682 |
| `nevpt2_qd_uniform_lifts_device` | `the_cations_quintet_modes_do_not_lift_along_its_spin` | 0.415 |
| `nevpt2_qd_uniform_point_device` | `h2co_at_beta_3_is_the_reference` | 0.519 |
| `nevpt2_qd_uniform_point_device` | `h2co_at_equal_weights_is_the_reference` | 0.176 |
| `nevpt2_qd_uniform_point_device` | `h2co_with_a_frozen_core_is_the_reference` | 0.174 |
| `nevpt2_qd_uniform_point_device` | `the_water_cation_is_the_reference` | 0.113 |
| `nevpt2_point_casscf_hessian_device` | `the_points_casscf_hessian_is_the_goldens` | 0.850 |
| `nevpt2_point_lagrangian_device` | `nh3_sc_gradient_at_the_point_matches_the_golden` | 0.562 |
| `nevpt2_reference_point_device` | `the_reference_points_tangents_hold` | 0.700 |
| `nevpt2_reference_point_hcn_device` | `hcn_sto3gs_point_is_canonical_and_takes_its_tangents` | 0.765 |
| `nevpt2_reversed_f3_device` | `the_tangent_is_the_central_difference_and_the_adjoint_its_transpose` | 0.272 |
| `nevpt2_sc_adjoint_device` | `each_classs_bars_match_the_difference_of_its_energy` | 0.611 |
| `nevpt2_sc_adjoint_device` | `the_whole_calls_bars_match_the_difference_of_the_energy` | 0.469 |
| `nevpt2_sc_cubic_product_device` | `the_ci_lines_second_tangent_matches_the_differences` | 0.996 |
| `nevpt2_sc_cubic_product_device` | `the_whole_lines_second_tangent_matches_the_differences` | 0.645 |
| `nevpt2_sc_device` | `the_footprint_bounds_the_peak_and_the_budget_gives_the_whole_runs_energies` | 0.167 |
| `nevpt2_sc_hvp_device` | `the_whole_walk_is_symmetric_and_matches_the_second_difference` | 0.647 |
| `nevpt2_sc_hvp_empty_device` | `the_qd_walk_at_one_root_takes_the_rays_limit_as_the_one_state_walk` | 0.434 |
| `nevpt2_sc_hvp_empty_device` | `the_rays_limit_matches_the_second_difference` | 0.355 |
| `nevpt2_sc_hvp_empty_device` | `with_no_empty_perturber_a_partner_changes_nothing` | 0.611 |
| `nevpt2_streamed_bars_device` | `a_run_wider_than_its_slot_is_refused_naming_the_cap` | 0.404 |
| `nevpt2_tangent_device` | `at_one_root_the_state_averages_tangent_is_the_single_states` | 0.479 |
| `nevpt2_tangent_device` | `each_outputs_tangent_matches_the_difference_of_the_value` | 0.159 |
| `nevpt2_tangent_device` | `each_state_averages_tangent_matches_the_difference_of_the_value` | 0.160 |
| `nevpt2_tangent_device` | `the_tangent_is_linear_in_the_direction` | 0.156 |
| `nevpt2_tangent_device` | `the_value_is_the_builders_and_its_f_blocks_are_the_hosts` | 0.171 |
| `nevpt2_tangent_device` | `the_weight_tangent_is_the_difference_in_the_weights` | 0.159 |
| `nevpt2_uniform_adjoint_device` | `at_one_root_make_and_make_transition_move_alike_along_h` | 0.358 |
| `nevpt2_uniform_adjoint_device` | `at_one_root_the_uniform_couplings_are_the_conventional_class_energies` | 0.096 |
| `nevpt2_uniform_adjoint_device` | `at_one_root_the_uniform_reverse_is_the_conventional_one_to_its_metrics_conditioning` | 0.258 |
| `nevpt2_uniform_hvp_device` | `at_one_root_the_uniform_walk_is_the_class_energy` | 0.826 |
| `nevpt2_uniform_hvp_device` | `the_uniform_product_refuses_what_it_does_not_take` | 0.180 |
| `nevpt2_uniform_hvp_frame_device` | `a_degenerate_pair_the_frame_turns_between_is_refused` | 0.401 |
| `nevpt2_uniform_pair_fold_device` | `the_uniform_pair_folds_tangent_is_the_five_point_stencil` | 0.397 |
| `nevpt2_uniform_properties_device` | `a_roots_state_specific_energy_is_at_or_above_its_uniform_one` | 0.477 |
| `nevpt2_uniform_properties_device` | `the_union_metric_keeps_at_least_each_roots_modes` | 0.212 |
| `nevpt2_uniform_properties_device` | `two_non_interacting_fragments_are_separable` | 0.061 |
| `nevpt2_weight_tangents_device` | `the_weight_tangent_is_the_difference_of_the_weights` | 0.000 |
| `nevpt2_zc` | `off_the_floor_each_inactive_pair_is_one_division_and_nothing_else_is_written` | 0.000 |
| `nevpt2_zc` | `under_the_gap_floor_a_pair_is_refused_zeroed_or_divided_by_its_a` | 0.000 |
| `nevpt2_zc_device` | `each_inactive_pair_of_phi_cancels_its_a_at_the_canonical_point` | 0.499 |
| `nevpt2_zc_device` | `phis_adjoint_in_aux_batches_is_the_whole_ones_at_one_and_three_roots` | 0.182 |
| `nevpt2_zc_device` | `phis_adjoint_matches_the_difference_of_phi_at_one_and_three_roots` | 0.183 |
| `zvector_woodbury_device` | `the_ceiling_refuses_what_the_refinements_do_not_reduce` | 0.000 |
| `zvector_woodbury_device` | `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors` | 0.000 |

A `writes_the_difference_references` returns at once without
`FB_WRITE_FD_REFERENCES`, 0.0 s, in each of these 55 modules:

`nevpt2_cubic_responses_device`, `nevpt2_cubic_rotation_device`,
`nevpt2_cubic_skeleton_device`, `nevpt2_cubic_straight_device`,
`nevpt2_cubic_third_device`, `nevpt2_cubic_third_nr_device`,
`nevpt2_cubic_third_nr_own_device`, `nevpt2_cubic_total_device`,
`nevpt2_cubic_zc_device`, `nevpt2_hessian_product_device`,
`nevpt2_hessian_tangents_device`, `nevpt2_lagrangian_stationarity_device`,
`nevpt2_pc_adjoint_device`, `nevpt2_pc_couplings_hvp_device`,
`nevpt2_pc_couplings_second_device`, `nevpt2_pc_cubic_product_device`,
`nevpt2_pc_hessian_product_device`, `nevpt2_pc_hvp_device`,
`nevpt2_pc_hvp_turning_device`, `nevpt2_pc_hvp_walk_device`,
`nevpt2_pc_qd_hvp_device`, `nevpt2_pc_qd_second_device`,
`nevpt2_pc_second_device`, `nevpt2_pc_second_span_device`,
`nevpt2_qd_adjoint_device`, `nevpt2_qd_coupling_device`,
`nevpt2_qd_coupling_hessian_product_fd_device`,
`nevpt2_qd_functional_device`, `nevpt2_qd_hessian_product_device`,
`nevpt2_qd_hessian_product_fd_device`, `nevpt2_qd_hvp_device`,
`nevpt2_qd_hvp_empty_device`,
`nevpt2_qd_lagrangian_dynamic_stationarity_device`,
`nevpt2_qd_lagrangian_stationarity_device`,
`nevpt2_qd_partner_weight_device`, `nevpt2_qd_pc_cubic_product_device`,
`nevpt2_qd_pc_cubic_weight_device`,
`nevpt2_qd_pc_hessian_product_fd_device`,
`nevpt2_qd_pc_uniform_hessian_product_device`,
`nevpt2_qd_sc_cubic_product_device`, `nevpt2_qd_sc_cubic_weight_device`,
`nevpt2_qd_second_device`, `nevpt2_qd_uniform_hvp_device`,
`nevpt2_reference_point_device`, `nevpt2_sc_adjoint_device`,
`nevpt2_sc_cubic_product_device`, `nevpt2_sc_empty_nh3_device`,
`nevpt2_sc_hvp_device`, `nevpt2_sc_hvp_empty_device`,
`nevpt2_sc_second_device`, `nevpt2_tangent_device`,
`nevpt2_uniform_hvp_frame_device`, `nevpt2_weight_tangents_device`,
`nevpt2_zc_device`, `root_path_three_roots_device`.

**The tail holds no time worth a change of its own**: its longest case is
19.9 s, four pass 10 s, and all of it is a third of the longest case of the
first table. The one-root cubic modules' SC and PC points are 20.5 s of
their 65.9 s, a larger share than the QD points' 3 %, and still 20.5 s.

What is left over 300 s in the list is the two cut cases and the heavy one.
From what the two print:

- `unequal_invariant_n_device`: SC done at 371.6 s, 358.5 s of it the
  library's `functional` call, and PC's the same call again, cut inside it.
- `unequal_invariant_device`: the CASSCF side 289.5 s, two calls of 143 s,
  then SC's `functional`, cut inside it, with PC's to come.
