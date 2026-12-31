# The NEVPT2 gradient and coupling: what was measured

The measurements of [`nevpt2_gradient.md`](../nevpt2_gradient.md),
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold"). Each entry is as the page carried it
on 2026-12-22 at 05405577c, its card, commit and its run's date named in
it where the page named them.

## Steps, the dynamically weighted QD state

Each miss in hartree/bohr against the bar max(1e-6, twice the reference's
error estimate), 1e-6 on every row; `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s
`dynamically_weighted_states_at_beta_3_are_the_differences` and
`dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses`,
one CUDA run on an RTX A6000. The fixed-weight formula's own
miss, the control's column, is what the reference cannot record: it needs
the analytic gradient. That column is the fixed-weight Z-vector's (#4251),
one CUDA run on an RTX 3080; the case holds each miss past its bar.

| #3310's case, β | Contraction | State | d · ∇E_K against the reference | q and u dropped |
|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0 | 6.0e-11 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 1 | 1.3e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 2 | 1.6e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0 | 3.8e-11 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 1 | 3.5e-9 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 2 | 2.8e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0 | 8.4e-10 | 9.8e-5 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 1 | 1.6e-9 | 3.8e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 2 | 1.3e-9 | 1.2e-3 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0 | 1.5e-9 | 1.5e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 1 | 4.8e-9 | 3.2e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 2 | 1.3e-9 | 2.0e-3 |

## Steps, the dynamically weighted coupling

Each miss against #3310's five-point
value, the bar max(1e-6, twice its error estimate), 1e-6 on every row, at
the sign s_P s_Q read off d^NEV + d^CAS;
measured by `steps/tests/device/qd_nevpt2_nac_device.rs`'s dynamic cases
through the step, one CUDA run on an RTX A6000, before #3859 moved them
to `mrpt/gpu/tests/device/nevpt2_coupling_device.rs`:

| #3310's case, β | Contraction | Pair | d · h_PQ against the reference | d · (d^NEV + d^CAS) |
|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0, 1 | 2.3e-11 | 8.3e-11 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0, 2 | 2.9e-12 | 1.0e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 1, 2 | 2.5e-11 | 3.3e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0, 1 | 4.7e-11 | 3.2e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0, 2 | 5.2e-11 | 8.0e-11 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 1, 2 | 1.9e-10 | 1.1e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0, 1 | 1.7e-9 | 1.1e-8 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0, 2 | 1.2e-9 | 3.8e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 1, 2 | 4.6e-10 | 2.5e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0, 1 | 1.6e-10 | 8.5e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0, 2 | 2.8e-11 | 2.0e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 1, 2 | 8.1e-10 | 6.1e-9 |

## What it holds

Over
c5adacc2 (#3803), PC, cc-pVDZ / cc-pVDZ-JKFIT, `--budget-only` on the
RTX 3080, in GiB, the strings and sigmas (at most 1 MiB) left out:

| Group | Decapentaene CAS(10,10), one root | QD, two roots | Its coupling | L-RSB SA(2)-CAS(12,12), QD state 1 | Its coupling |
|---|---|---|---|---|---|
| AOs, aux | 200, 976 | | | 530, 2578 | |
| The active-space integrals | 0.109 | 0.109 | 0.109 | 1.061 | 1.061 |
| The RDMs, the Fock matrices, H's store | 0.098 | 0.098 | 0.098 | 0.395 | 0.395 |
| H̃'s response | 0.077 | 0.078 | 0.078 | 0.425 | 0.425 |
| h and B over every orbital, `n_aux n_mo²` | 0.291 | 0.291 | 0.291 | 5.400 | 5.400 |
| The sums' h̄, Λ and X, Λ `n_aux n_mo²` | 0.291 | 0.291 | 0.291 | 5.400 | 5.400 |
| The Lagrangian's | 1.176 | 1.918 | 1.918 | 15.979 | 15.979 |
| of it the builders' arrays; their bars | 0.117; 0.117 | 0.177; 0.162 | 0.177; 0.162 | 1.964; 1.920 | 1.964; 1.920 |
| of it the one scratch, the most of: | 0.759 | 1.392 | 1.392 | 10.795 | 10.795 |
| the adjoint's (Λ's copy, `n_aux n_mo²`, and the RDM tiles) | 0.530 | 1.392 | 1.392 | 5.931 | 5.931 |
| the walk's (`WALK_BYTES`) | 0.759 | 0.883 | 0.883 | 1.000 | 1.000 |
| z^c's (two `n_aux n_mo²` products) | 0.582 | 0.582 | 0.582 | 10.795 | 10.795 |
| A coupling's | | | 0.138 | | 0.268 |
| **Device** | **2.042** | **2.785** | **2.924** | **28.660** | **28.929** |
| Pinned: B's host end; the Lagrangian's (Λ's way down); the rest | 0.291; 0.308; 0.077 | 0.291; 0.311; 0.077 | 0.291; 0.311; 0.082 | 5.395; 5.580; 0.751 | 5.395; 5.580; 0.816 |

Over #3942, L-RSB's SA(2) at QD state 1, `--budget-only` on the RTX 3080,
in GiB: at CAS(12,12) the Lagrangian's one scratch is the adjoint's,
1.976 (the hand-off's RDM tile beside the walk's), z^c's 0.582 and the
source's 0.002, so the Lagrangian's is 7.160 and the device 19.841
(gradient) and 20.109 (coupling); pinned 7.329 and 7.393, the
Lagrangian's host end 1.182. At CAS(6,6) the device is 16.510 and 16.534
and pinned 6.688 and 6.692, from 25.796, 25.820, 11.086 and 11.089.
Over #4064, B on its host end alone, the device is 14.445 (gradient) and
14.714 (coupling) at CAS(12,12) and 11.114 and 11.139 at CAS(6,6), each
5.396 under #3942's, the group "h over every orbital" 0.004 and the
Lagrangian's unchanged (B's batches ride in its scratch); pinned
unchanged, B's host end 5.395. Over #4066, Λ on the host, the device is
9.050 (gradient) and 9.318 (coupling) at CAS(12,12) and 5.719 and 5.743
at CAS(6,6), each 5.395 under #4064's, the group "the sums' h̄ and X"
0.004 and the Lagrangian's unchanged (Λ's row runs ride in its scratch and
host end); pinned unchanged. Over #4110, the builders' B_cv, B_vc and B_cc
off gpu0 (`Spans::streamed`), the device is 7.378 (gradient) and 7.646
(coupling) at CAS(12,12) and 3.907 and 3.931 at CAS(6,6), 1.672 and 1.812
under #4066's: the Lagrangian's arrays 1.964 to 0.379 and their bars 1.920
to 1.774 at CAS(12,12), its adjoint's share 1.976 to 1.535, and the walk's
stage 0.500 beside them; pinned 0.250 more, the stage's end and the core
runs' rows (7.579 and 7.643, 6.938 and 6.942). Over #4098, the walk's
bars on B_cv and B_vc onto Λ's host rows through the stage, it is 6.438
(gradient) and 6.706 (coupling) at CAS(12,12) and 2.906 and 2.931 at
CAS(6,6), 0.940 and 1.001 under #4110's: the Lagrangian's bars 1.774 to
0.334 at CAS(12,12), the walk's stage 0.500 to 1.000; pinned 0.250 more,
the bars' end (7.829 and 7.893, 7.188 and 7.192). No `n_aux n_core
n_virt` run is on gpu0. Over #4140, the hand-off's tile in the walk's
room after it, it is 5.947 (gradient) and 6.216 (coupling) at
CAS(12,12) and 2.899 and 2.923 at CAS(6,6), 0.491 and 0.007 under
#4098's: the adjoint's share of the one scratch 1.535 to 1.045 at
CAS(12,12) (the two pairs' bars, 0.045, beside the walk's 1.000, where
the 0.512 tile sat beside both) and 1.008 to 1.001 at CAS(6,6); pinned
unchanged. By group, in GiB, on the RTX 3080 (cards read):

| Group | CAS(6,6) gradient | Its coupling | CAS(12,12) gradient | Its coupling |
|---|---|---|---|---|
| The active-space integrals | 0.307 | 0.307 | 1.061 | 1.061 |
| The RDMs and Fock matrices; H's store; H̃'s response | 0.012; 0.089; 0.001 | 0.012; 0.089; 0.001 | 0.080; 0.315; 0.425 | 0.080; 0.315; 0.425 |
| h over every orbital; the sums' h̄ and X | 0.004; 0.004 | 0.004; 0.004 | 0.004; 0.004 | 0.004; 0.004 |
| The Lagrangian's | 2.482 | 2.482 | 4.057 | 4.057 |
| of it the builders' arrays; their bars; the walk's stage | 0.076; 0.075; 1.000 | 0.076; 0.075; 1.000 | 0.379; 0.334; 1.000 | 0.379; 0.334; 1.000 |
| of it the one scratch, the most of: the adjoint's; the walk's; the source's; z^c's | 1.001; 1.000; 0.002; 0.502 | 1.001; 1.000; 0.002; 0.502 | 1.045; 1.000; 0.002; 0.582 | 1.045; 1.000; 0.002; 0.582 |
| A coupling's | | 0.024 | | 0.268 |
| **Device** | **2.899** | **2.923** | **5.947** | **6.216** |
| Pinned: B's host end; the Lagrangian's (Λ's way down and the stage's two ends); H̃'s response; host ends; a coupling's | 5.395; 1.572; 0.158; 0.063 | 5.395; 1.572; 0.158; 0.063; 0.004 | 5.395; 1.682; 0.613; 0.138 | 5.395; 1.682; 0.613; 0.138; 0.065 |
| **Pinned** | **7.188** | **7.192** | **7.829** | **7.893** |

The plan's device total, the outputs, the scratch and the BLAS workspace
with no rows of B resident, is 4.14 and 4.16 GiB at CAS(6,6) and 7.21 and
7.50 at CAS(12,12) (from #4098's 4.15, 4.17, 7.70 and 8.00, and #4110's
5.15, 5.17, 8.65 and 8.94). On the RTX 3080 at its default cap (the free
memory less the 4 GiB margin, 4.89 GiB read) CAS(6,6) is accepted and
CAS(12,12) refused; at `[resources] device_cap_mib = 8000`, the cap that
leaves the derivative's kernel stack its room ([`memory.md`](../memory.md),
"Caps and margins"), every case is accepted, the rest of the cap going to
rows of B ("Batched only"): 568 of 2578 rows for the CAS(12,12) gradient
and 292 for its coupling, which #4098's 8.00 refused; the gfx1200's
16 GiB, about 11.9 by the same margin, accepts every case.

Before #3941 decapentaene declared 11.0 and 20.6 GiB ("What a run
measured"), the RDM adjoints' tile at every determinant. Past it, what
grows with the molecule is `n_aux n_mo²`: B, Λ, Λ's copy in the
adjoint's scratch and z^c's two products, and their host ends, 0.29 GiB
a copy on decapentaene and 5.4 GiB on L-RSB, each now on the host or
batched under the cap (#3942 to #4098). The `n_act⁶` arrays and the walk are under 2 GiB each.

## The bars, PC's thin kept modes

Measured on the gfx1200 in one run of each row (a probe script re-running
the release binary, outside the tree; R0 the
golden's geometry, its restarts from ±1e-2 bohr along two seeded
directions):

| Varied | PC state 1, restart σ_g (max) | repeat over one SCF and CASSCF |
|---|---|---|
| none: `conv_tol_grad` 1e-11, `response_tolerance` 3e-12 | 1.8e-11 (7.8e-11) | 2.3e-11; PC states 0 and 2, 3.5e-13 and 3.2e-13; SC state 1, 3.8e-13 |
| `conv_tol_grad` 1e-12 | 1.2e-11 (5.0e-11) | |
| `response_tolerance` 3e-11; 3e-10 | 1.6e-11 (7.4e-11); 2.0e-11 (1.1e-10) | |
| the cut raised to 1e-12 … 1e-8 of the largest (a probe build) | | 1.8e-11 to 5.8e-11 |
| the cut raised to 2e-8, 1e-7, 1e-6, dropping Sijr's 1.27e-8 mode | | 1.2e-13, 2.2e-13, 2.3e-13 |

## What a run measured

The three steps' wall time by stage, with the peak device memory against
the declared footprint (#3338), on [`nevpt2.md`](nevpt2.md)'s "Measured"
systems: the SC and PC gradient of one root, a QD state's at fixed and at
dynamic weights, and a QD coupling with its pieces apart. Each column is
one run of the release binary, `sync_stages = true`, on one RTX A6000
(card 0 of a 2× RTX A6000 VM, 48 GiB, CUDA 13.0, driver 580.196.11), the
card's two locks held, nothing else on it, at 7aa65fb2 (#3337's branch
before its merge as PR #3847, over #3336, #3335 and #3768's) with a measurement patch beside it: stage
scopes, each a `Scope::end` over gpu0's stream, around the functional's
builders forward, the class walks backwards, the builders backwards and
inside it `rdm3_adjoint`, QD's `trans_rdm3_adjoint` inside the walk, the
orbital source, z^c and Φ, the Z-vector and the gate in `lagrangian`, and
in `nevpt2_response` the per-root Z-vectors, E\[W\]'s forward, D^PT2's walk
and the coupling's two piece solves (the patch is on the PR, not
committed). The configs are cc-pVDZ / cc-pVDZ-JKFIT, `[resources]` and
`[eri]` the defaults, every electron correlated:

| Case | AOs, aux | core, active, virtual | Reference |
|---|---|---|---|
| Water (`examples/water.xyz`), one root | 24, 116 | 3, CAS(4,4) `[2, 3, 5, 6]`, 17 | `[casscf]`, `conv_tol_grad` 1e-8 |
| Skew water (`examples/water_cs.xyz`), QD state 0, the coupling ⟨0\|∂1⟩ | 24, 116 | 3, CAS(4,4) frontier, 17 | `[casscf]` of two roots, equal weights or `dynamic_weights_beta = 3`, `conv_tol_grad` 1e-8 |
| Decapentaene (`tests/data/decapentaene.xyz`), its π | 200, 976 | 31, CAS(10,10) `[31..=37, 42, 46, 47]`, 159 | `[casscf]`, one root or two as water's, `conv_tol_grad` default |
| gly5 (`tests/data/gly5.xyz`), one root | 379, 1861 | 77, CAS(6,6) frontier, 296 | `[casscf]`, `conv_tol_grad` default |

Each time is the stage's total over the step, in ms (`timing.json`'s
rows); a stage the case does not run is blank, and `nevpt2_response`'s
run holds up to 0.4 s no scope covers (reads, M = Cᵀ ȳ, a coupling's
own J/K passes):

| Water, skew water | SS SC | SS PC | QD SC | QD PC | DW SC | DW PC | NAC SC | NAC PC |
|---|---|---|---|---|---|---|---|---|
| The reference: `casscf`'s run | 229.9 | 226.4 | 514.0 | 516.6 | 434.0 | 433.2 | 513.8 | 509.4 |
| H̃'s point: h, B over every pair, F, the Hessian | 5.7 | 5.7 | 5.7 | 5.7 | 5.6 | 5.7 | 5.6 | 5.7 |
| With dynamic weights: one Z-vector a root |  |  |  |  | 488.1 | 488.5 |  |  |
| QD: E\[W\]'s builders and walk forward, H_eff |  |  | 61.1 | 66.7 | 61.4 | 66.6 | 61.1 | 66.4 |
| The functional's builders forward | 1.8 | 1.8 | 2.9 | 3.0 | 3.0 | 3.0 | 2.9 | 2.9 |
| The class walks backwards | 72.0 | 71.4 | 233.8 | 147.9 | 234.3 | 148.1 | 239.0 | 152.3 |
| The RDM adjoints: `rdm3_adjoint`, QD's `trans_rdm3_adjoint` | 1.8 | 1.6 | 3.6 | 3.6 | 3.6 | 3.6 | 3.6 | 3.5 |
| The builders backwards, the rest | 1.6 | 1.6 | 1.8 | 1.8 | 1.8 | 1.9 | 1.8 | 1.8 |
| The orbital source twice, z^c and Φ | 1.6 | 1.5 | 1.6 | 1.6 | 1.7 | 1.6 | 1.6 | 1.6 |
| The Lagrangian's Z-vector | 178.7 | 178.7 | 362.9 | 365.0 | 395.7 | 402.1 | 345.3 | 350.7 |
| The symmetry gate | 22.0 | 21.6 | 21.9 | 22.2 | 21.7 | 22.7 | 25.3 | 25.6 |
| A coupling: D^PT2's walk |  |  |  |  |  |  | 47.3 | 56.4 |
| A coupling: d^CAS's and d^PT2's solves |  |  |  |  |  |  | 639.2 | 636.6 |
| **`nevpt2_response`'s run** | **291.8** | **288.9** | **711.0** | **629.2** | **1232.6** | **1156.1** | **1392.1** | **1319.1** |
| **The derivative pass**, `casscf_df_gradient`'s run | **70.9** | **70.6** | **71.4** | **71.0** | **71.1** | **71.1** | **107.5** | **109.1** |
| `casscf_gradient`'s or `nevpt2_nac`'s host sum | 4.9 | 5.2 | 4.8 | 4.8 | 5.0 | 4.8 | 15.2 | 15.0 |
| **The three steps** | **367.6** | **364.7** | **787.2** | **704.9** | **1308.7** | **1231.9** | **1514.9** | **1443.1** |
| Device peak; declared, MiB | 1048; 134 | 1044; 135 | 1204; 135 | 1204; 136 | 1202; 135 | 1044; 136 | 1204; 135 | 1204; 136 |

| Decapentaene, gly5 | SS SC | SS PC | QD SC | QD PC | DW SC | DW PC | NAC SC | NAC PC | gly5 SC | gly5 PC |
|---|---|---|---|---|---|---|---|---|---|---|
| The reference: `casscf`'s run | 3325 | 3338 | 4835 | 4846 | 6848 | 6852 | 4847 | 4891 | 133763 | 133607 |
| H̃'s point: h, B over every pair, F, the Hessian | 379 | 380 | 402 | 402 | 402 | 403 | 404 | 403 | 3205 | 3175 |
| With dynamic weights: one Z-vector a root |  |  |  |  | 11446 | 11454 |  |  |  |  |
| QD: E\[W\]'s builders and walk forward, H_eff |  |  | 5603 | 6688 | 5631 | 6695 | 5631 | 6696 |  |  |
| The functional's builders forward | 1119 | 1122 | 4068 | 4093 | 4092 | 4092 | 4092 | 4092 | 98 | 98 |
| The class walks backwards | 1960 | 2913 | 5939 | 5789 | 5962 | 5798 | 50943 | 50485 | 19975 | 23189 |
| The RDM adjoints: `rdm3_adjoint`, QD's `trans_rdm3_adjoint` | 2506 | 2518 | 6329 | 6294 | 6352 | 6293 | 6354 | 6295 | 173 | 173 |
| The builders backwards, the rest | 12 | 12 | 32 | 32 | 32 | 32 | 32 | 32 | 70 | 70 |
| The orbital source twice, z^c and Φ | 462 | 463 | 467 | 466 | 467 | 467 | 468 | 468 | 4737 | 4717 |
| The Lagrangian's Z-vector | 8021 | 8067 | 15388 | 14672 | 14335 | 14533 | 17438 | 16195 | 38777 | 38626 |
| The symmetry gate | 961 | 964 | 1087 | 1089 | 1050 | 1050 | 1230 | 1232 | 5312 | 5311 |
| A coupling: D^PT2's walk |  |  |  |  |  |  | 5377 | 6106 |  |  |
| A coupling: d^CAS's and d^PT2's solves |  |  |  |  |  |  | 18367 | 18497 |  |  |
| **`nevpt2_response`'s run** | **15464** | **16481** | **39585** | **39795** | **50001** | **51046** | **110753** | **110913** | **72597** | **75589** |
| **The derivative pass**, `casscf_df_gradient`'s run | **1701** | **1716** | **1821** | **1795** | **1806** | **1796** | **3822** | **4057** | **16436** | **16372** |
| `casscf_gradient`'s or `nevpt2_nac`'s host sum | 141 | 140 | 139 | 138 | 138 | 142 | 425 | 428 | 407 | 409 |
| **The three steps** | **17306** | **18337** | **41545** | **41728** | **51945** | **52984** | **115000** | **115398** | **89440** | **92370** |
| Device peak; declared, MiB | 13608; 12534 | 13608; 12534 | 23520; 22446 | 23520; 22446 | 23590; 22518 | 23590; 22518 | 23664; 22589 | 23664; 22589 | 13414; 12329 | 13414; 12329 |

The peak is `nvidia-smi`'s used memory on the card, sampled every 100 ms
over the run; declared is the run's budget total on gpu0 (`budget.txt`).
The peak is the declaration plus 0.9 to 1.1 GiB in every run, the CUDA
context and the loaded kernel modules, the derivative kernels' among
them, which nothing budgets: nothing the three steps allocate goes past
its layout. `nevpt2_response`'s own scratch is 3.6 to 4.1 MiB on water,
11.0 GiB on decapentaene's one root and 20.6 GiB (20.8 GiB with the
coupling) on its two, and 9.9 GiB on gly5; since #3941's tile cap
decapentaene's PC declares 2.0, 2.8 and 2.9 GiB ("What it holds").

- **The Z-vector is every size's largest stage**: 61 % of water's
  `nevpt2_response`, 52 % of decapentaene's and 53 % of gly5's at one
  root, each product a J/K pass of the manager's (15 products on
  decapentaene, 0.53 s each; 34 on gly5, 1.1 s each). With dynamic
  weights the roots' own Z-vectors cost about as much again (11.4 s on
  decapentaene's two roots), and a coupling's two piece solves 18.4 s.
- **The RDM adjoints are a CAS(10,10)'s cost**: `rdm3_adjoint` is 2.5 s
  of decapentaene's one root, 16 %, about twice `rdm3`'s forward 1.4 s
  ([`nevpt2.md`](nevpt2.md), "Measured"), and the two roots' and the
  pair's 6.3 s with QD; on gly5's CAS(6,6) they are 0.2 s.
- **The class walks backwards are a molecule's cost**: 20 s of gly5's
  SC, 28 % of its response, against the energy's 4.9 s walk forward, so
  the walk backwards is about four forwards.
- **The coupling's walk backwards was decapentaene's outlier, Sijrs at
  a zero weight** (#3802): h_PQ's QD walk at W^PQ took 51 s against a QD
  state's 5.9 s over the same pairs on the A6000, 4.5 s of it blocked
  in its 86 syncs. Sijrs runs backwards once, at tr W̄, and tr W^PQ = R_P · R_Q is
  exactly 0 at two roots. Its P = g ⊙ θ / D² is a 1 × 1 batched gemm at
  α = that weight, and cuBLAS makes α = 0 one `cudaMemset2DAsync` a batch,
  n_core² n_virt² = 24 295 041 host launches that no sync counts (an
  `nsys` run's). Every Sijrs bar is the weight's multiple, so at a zero
  weight the walk now forms the norm and the energy and adds no bars. The
  rest of the walk is a QD state's. On the RTX 3080 (10 GiB, CUDA 13.0,
  driver 580.126.20, its lock held, no other compute process on it), the
  release binary of one tree with the skip switched off and on, one run
  each, `sync_stages = true`, the configs above with `[nac] pieces =
  true`. The scopes (`qd walk backwards` and its children, `slab` a slab
  formed) are committed. Times in ms, syncs the host waits:

| Decapentaene coupling ⟨0\|∂1⟩ | SC before | SC after | PC before | PC after |
|---|---|---|---|---|
| The walk backwards; its syncs | 32 295; 83 | 8 016; 83 | 31 371; 191 | 7 373; 191 |
| Each root's kets forward (SC), 2: slabs, syncs | 1 085: 18, 18 | 1 089: 18, 18 | | |
| Each ordered pair's norm walk (SC), 2: slabs, syncs | 2 368: 22, 28 | 2 382: 22, 28 | | |
| Each root's own walk (SC), 2: slabs, syncs | 4 359: 22, 32 | 4 397: 22, 32 | | |
| Each ket with its bra beside it (PC), 2: slabs, syncs | | | 6 331: 18, 186 | 6 340: 18, 186 |
| Sijrs at tr W̄ = 0: one slab, 5 syncs | 24 472 | 134 | 25 022 | 1 014 |
| **`nevpt2_response`'s run** | **98 577** | **74 990** | **99 404** | **74 093** |

The pairs' slabs are formed per entry, 11 an ordered pair under SC, but
at two roots the pairs are 2.4 s of the walk, and a QD state's walk is
8.2 s (SC, the same tree before the fix). Sijrs's 1.0 s under PC after
the fix is the hand-off's `trans_rdm3_adjoint`, queued on the stream and
waited for at Sijrs's first read. The coupling's results are the same to
the CASSCF's run-to-run convergence: d_PQ within 1.3e-6 (SC) and 4.5e-11
(PC) of its largest 0.33 bohr⁻¹, up to the phase that the runs choose.
Water's coupling walk is a QD state's. Any other α = 0 batched gemm costs
the same; the wrapper's fix is #4010.

- **The derivative pass is one pass over the extra adjoint**, as the
  design has it: 1.7 s on decapentaene, 16.4 s on gly5, the same with QD
  and dynamic weights, and three passes with `pieces = true` (3.8 s on
  decapentaene).
- **gly5's QD, dynamically weighted and coupling cases were not run**:
  its two-root SA-CASSCF over the frontier CAS(6,6) does not converge
  ([`nevpt2.md`](nevpt2.md), "Measured"), and its one-root CASSCF is
  134 s of the 230 s run before the gradient begins. Their costs scale as
  decapentaene's do from its one root.

## The carried step's start over four points

Decapentaene SA2-CAS(10,10), QD states 0 and 1 and their coupling, 0.5 fs a
step, the trajectory `experimental/step_trajectory/trajectory.py` makes
(seed 7119), on a GH200 480GB, one run each, 2026-12-31, over 260cd77aa. Step 40 of the two-point
trajectory from two, three and four of its points, each gradient and
coupling against `cold` at that geometry (bars 1e-6 hartree/bohr and 1e-6
relative):

| Start | Macro | J/K passes | Products: state 0, state 1, h_PQ | All | First ‖g‖ | First residuals | Max ∣Δg∣ | Coupling | Steps' runs, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two points | 4 | 75 | 10, 10, 11 | 31 | 1.2e-2 | 2.8e-3, 2.8e-3, 2.1e-3 | 5.5e-8 | 5.8e-8 | 4.05 |
| Three points | 4 | 73 | 8, 8, 9 | 25 | 3.0e-3 | 5.4e-4, 6.6e-4, 6.0e-4 | 6.7e-8 | 9.6e-8 | 3.85 |
| Four points | 4 | 77 | 6, 7, 8 | 21 | 1.1e-3 | 2.5e-4, 2.5e-4, 2.4e-4 | 9.5e-8 | 8.6e-8 | 3.78 |

The two trajectories, the second from four points at every step from the
fourth, so each start is fed its own answers:

| Steps 4 to 40 | Macro | J/K passes | Products | Steps' runs, s | The active orbitals' turn from answer to answer, radians |
|---|---:|---:|---:|---:|---:|
| Two points | 156 | 3087 | 1291 | 154.7 | 4.3e-5 growing to 4.5e-4 |
| Four points | 141 | 2703 | 976 | 143.9 | 2.0e-6 to 4.1e-6, no growth |

The two end 2.9e-7 bohr apart, their total energies within 1.1e-8 hartree
throughout.

## The carried step at a response tolerance of 1e-5

`experimental/step_redundancy/`'s `step` on decapentaene SA2-CAS(10,10),
its symmetry gate off, at `[casscf] response_tolerance` 1e-5, against its
`cold` (1e-10), on a GH200 480GB, one run each, 2026-12-31, at b39f63ad4.
The 1e-6 column is the same step on an RTX 3080 against that run's own
`cold`; the two `cold` runs agree to 3.8e-12 in the gradients and 2.1e-11
relative in the coupling.

| | Bar | 1e-5, GH200 | 1e-6, RTX 3080 |
|---|---|---:|---:|
| Gradient, state 0, largest error, hartree/bohr | 1e-6 | 1.50e-6 | 1.46e-7 |
| Gradient, state 1, largest error, hartree/bohr | 1e-6 | 2.43e-7 | 3.69e-8 |
| Coupling, largest error over its largest element | 1e-6 | 1.36e-6 | 8.21e-8 |
| Z-vector products: state 0, state 1, coupling | | 4, 5, 5 | 6, 7, 7 |

`cold` takes 17 products for each of the three. The three Z-vectors end at
unreduced residuals of 5.74e-6, 4.53e-6 and 8.53e-7, the first two under
1e-5 and the coupling's under its gap-scaled 1.65e-6.

## The states' overlap across a step at CAS(12,12)

`qd::state_overlaps` over `followed_overlaps` on seeded vectors, two roots
of 853776 determinants (924 strings a spin), gly5 in cc-pVDZ (379 AOs, 74
core orbitals), the release build on one RTX 3080 under the card's lock,
one run, 2026-12-31, at #7760's change: **0.123 s an overlap**, and
0.029 s for both points' S^½ C (0.065 s at the process's first call). On
decapentaene SA2-CAS(10,10) the overlap is 0.009 s and both points'
S^½ C 0.016 s; `experimental/step_state_overlap/`'s host evaluation of
the two is 0.10 s.
