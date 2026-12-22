# Testing: what was measured

The measurements [`testing.md`](../testing.md)'s gates, budgets and the
steps' test rule rest on, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as the page carried it on 2026-12-22 at 384cd1c9,
its card named in it.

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
