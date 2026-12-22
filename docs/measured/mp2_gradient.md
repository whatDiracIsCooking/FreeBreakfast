# DF-MP2 gradient: what was measured

The measurements of [`mp2_gradient.md`](../mp2_gradient.md)'s steps and
its Z-vector's pass, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as the page carried it on 2026-12-22 at 45ead1b38,
its card and its run's date named in it.

## What a run measured

gly5 and gly10 in cc-pVDZ / cc-pVDZ-JKFIT, `[mp2]` with `[gradient]`
with `sync_stages = true` and the core frozen, the release binary on the
RTX 3080 (sm_86, 10 GB, `devices = [0]`) and 4 host threads, one run
each, on 2026-12-05; not held to a bar. `[eri]` at its defaults; `[scf]`
loosened to stop after 4 iterations (`energy_tolerance` 0.3 and 0.6,
`commutator_tolerance` 10), since the steps' cost depends on the sizes
and on B, not on how far the SCF converged. Times are each step's `run`
from `timing.json` and its share of execute mode's 28.09 s and
461.12 s; the steps run one at a time on the one card. Bytes are the
plan's, from `budget.txt`: a step's `Output` on the host and its scratch
on the device. The lambda passes, the transforms and pass two are tenants
of the ERI buffer, `eri`'s, which also holds the resident rows of B.
`steps/tests/device/mp2_gradient_scopes_device.rs` holds the scopes' rows.
The table predates the stages of `fb-mp2`'s pair and density phases
(`rows`, `pairs` and `energies`; `rows`, `pairs`, `amplitudes`, `gamma`,
`densities` and `download`), which now split `mp2`'s and `mp2_density`'s
rows by GPU (#2667); `steps/tests/device/mp2_phase_scopes_device.rs` holds them.

**gly10's row predates the order of `mp2` and `mp2_density`.** When it
was made nothing ordered the two steps, so their scratch, 1.98 GiB and
1.99 GiB, each cut from `[mp2] mem_per_gpu`'s 2 GiB, sat side by side
([`memory.md`](../memory.md), "Step scratch"), and the plan at the
defaults was refused: 5.32 GiB on the device against the card's default
cap of 4.91 GiB. gly10's row is therefore at `[mp2] mem_per_gpu =
1.5 GiB`, with 367 of B's 3606 rows resident; the host held 18.86 GiB,
far under its cap. With `mp2_density` reading `mp2` (#2666) the two
packed at one offset, 1.99 GiB of device scratch, and gly10 budgeted at
the defaults; #2740 then dropped `mp2` from the chain, so
`mp2_density`'s scratch was the one phase's, and #2910 plans it again
after `mp2_density`, its pair phase's scratch charged but no walk run
("Steps"). gly5 is at the defaults, 1511
of its 1861 rows resident. Both rows predate #2740: `mp2`'s is the pass
it dropped.

| | gly5 | gly10 |
|---|---|---|
| Atoms; nao / naux | 38; 379 / 1861 | 73; 734 / 3606 |
| Frozen / active occupied / virtual | 21 / 59 / 299 | 41 / 114 / 579 |
| Pair and density blocks; B_ia | 32 and 40; resident | 19 and 4; streamed |
| Z-vector sweeps | 21 | 22 |
| Execute mode | 28.09 s | 461.12 s |

| Step | gly5 | | | gly10 | | | gly10's plan: host; device |
|---|---|---|---|---|---|---|---|
| `eri` | 1.02 s | 3.6 % | | 10.23 s | 2.2 % | | 6.53 GiB, B's rows off the card; 1.11 GiB of `Output`, the ERI buffer, 319 MiB of scratch and the 757 MiB remainder of resident rows |
| `scf`, 4 turns; a turn's `contract` | 1.52 s; 0.36 s | 5.4 % | | 11.97 s; 2.94 s | 2.6 % | | 8.23 MiB; 8.23 MiB of `Output` and 116 MiB of scratch |
| `mp2_pairs` | 0.24 s | 0.9 % | | 3.75 s | 0.8 % | | 1.77 GiB; none of its own |
| `mp2` | 1.51 s | 5.4 % | | 37.17 s | 8.1 % | | 203 KiB; 1.49 GiB of scratch |
| `mp2_density` | 6.73 s | 24.0 % | | 178.89 s | **38.8 %** | | 1.85 GiB; 1.33 GiB of scratch |
| `mp2_lagrangian` | 1.87 s | 6.6 % | | 26.85 s | 5.8 % | | 1.79 GiB; 17 MiB of scratch |
| `mp2_response` | 10.46 s | **37.2 %** | | 142.95 s | **31.0 %** | | 13 MiB; 34 MiB of scratch |
| `df_gradient` under `[mp2]` | 4.43 s | 15.8 % | | 48.93 s | 10.6 % | | 6.21 GiB; 303 MiB of scratch |
| `mp2_gradient` | 0.72 s | 2.6 % | | 4.10 s | 0.9 % | | 1.71 KiB and 4.11 MiB pinned; none |
| The RHF gradient's `df_gradient`, beside it | 1.49 s | | | 11.86 s | | | |

The RHF row is `[scf]` with `[gradient]` on the same card: gly5's a run
of this binary under the same config, gly10's
[`gradient.md`](gradient.md), "The batch's width" (after, 1600 rows
resident). gly5's host bytes are about an eighth of gly10's (2.52 GiB in
all) and its device scratch is the two MP2 phases' 2 GiB grants, 2.91 GiB
packed.

Each step's scopes, gly5 then gly10:

| Step, scope | gly5 | gly10 |
|---|---|---|
| `mp2_lagrangian`: `transpose`, Γ on the host | 0.02 s | 0.15 s |
| `lambda occupied`, Λ° | 0.21 s | 3.71 s |
| `lambda virtual`, Λᵛ | 0.60 s | 8.96 s |
| `projections`, the four Y on the host | 0.03 s | 0.24 s |
| `separable`, P⁰_AO up, its `build_jk` (`contract` 1.00 s, 13.80 s) and ℓ's part down | 1.00 s | 13.80 s |
| `mp2_response`: `solve`, its J/K passes (`contract` ×22, ×23) | 10.01 s | 136.98 s |
| `assembly`, z's block's pass, P_AO and W | 0.45 s | 5.97 s |
| MP2's `df_gradient`: `densities`, D̄ and D_rel up, `C D̄` | 0.00 s | 0.00 s |
| `transforms`, S⁰'s first term and T | 1.56 s | 21.75 s |
| `gamma`, −2 Γ into S⁰ on the host | 0.02 s | 0.14 s |
| `fit` (`trsm` 0.60 s, 7.78 s; `product` 0.55 s, 6.85 s) | 1.32 s | 15.87 s |
| `coulomb`, d, d_rel and Wᴶ | 0.10 s | 2.04 s |
| `pass two` (`gamma` 0.25 s, 3.83 s; `launches` 1.07 s, 4.68 s) | 1.41 s | 9.09 s |
| `mp2_gradient`: `one-electron terms`, since #3930 the `one_electron_gradient` step's run, beside the DF pass | 0.70 s | 4.05 s |
| `mp2_gradient`: `metric terms` | 0.02 s | 0.05 s |

What the tables say:

- **The two largest shares are the density phase and the Z-vector**,
  together 61 % of gly5 and 70 % of gly10. The density phase grows the
  faster, as `o² v² n_aux`: from 24.0 % to 38.8 %.
- **The density phase runs at the card's fp64 rate.** Its gemms at gly10
  are about 6.8e13 flops, two `o² v² n_aux` products (V and Γ) and the
  densities' `o² v³`, in 178.9 s: 0.38 TFLOP/s, the rate the prototype's
  pair phase reached on this card ([`mp2.md`](mp2.md), "Measured"). Only fewer flops move it. The `I ≥ J` walk
  does not: P_ij needs each row's tiles together, so it would form V's
  tiles again ("The decisions", #2664). The pair energies are now taken
  from its rows rather than from a second pass over the same `(ia|jb)`,
  which drops `mp2`'s 8.1 % (#2740; its scratch, dropped with it, is
  charged again since #2910, "Steps").
- **The Z-vector's pass cost twice the SCF's.** 23 passes of 5.95 s at
  gly10 against the SCF turn's 2.94 s, 1.26× at gly5; the CPHF's density
  is a left factor against C_occ, not one factor against itself. Where
  the extra went, and the fold that took half of it, are the next table
  (#2665); fp32 passes for the early sweeps (#2752) are the table after it.
- **MP2's `df_gradient` is 4.1× the RHF gradient's `df_gradient` at
  gly10**, 3.0× at gly5, and the extra is the store's width: the two
  transforms (44.5 % of the step at gly10) and the fit, over
  `n_occ n_mo` columns against `n_occ²`.
- **The separable part's one dense `build_jk`** is 13.80 s at gly10,
  4.7× the SCF's pass, K over a dense density.

The density phase's stages inside `fb-mp2` are not in these rows: the
table predates them (#2667).

**The Z-vector's pass, before and after its K was folded (#2665).** The
same configuration, the release binary on the same card, one run each
on 2026-12-05 before and after, `[mp2]` at its defaults at gly10 too;
the stages are the pass's `trace` scopes, which `timing.json` keeps,
each summed over the solve's passes and divided by them. The pass over
`D = L C_oᵀ + C_o Lᵀ` (`Density::Shared`) half-transforms B twice a
batch, `X_Q = B_Q C_o` and `Y_Q = B_Q L`, where the SCF's over `2 C Cᵀ`
does once; that second half-transform is the one the SCF does not make.
Its K was then two gemms, `Y Xᵀ + X Yᵀ`, `4 n_ao² n_occ` flops a row
against the SCF syrk's `n_ao² n_occ`. A pass with no
`Density::Occupied` now adds `Y Xᵀ` alone, one gemm, and every
symmetric term at half its weight, and adds each sum to its transpose
once its batches are done (`build_jk`, "The contractions"), so K is
`2 n_ao² n_occ` and the rest of the pass is unchanged:

| A solve's pass, mean | gly5 before | gly5 after | gly10 before | gly10 after |
|---|---|---|---|---|
| `rows of B` | 0.022 s | 0.022 s | 0.92 s | 0.97 s |
| `shared half-transform`, `X_Q` | 0.120 s | 0.122 s | 1.50 s | 1.48 s |
| `half-transform`, `Y_Q` | 0.120 s | 0.122 s | 1.50 s | 1.48 s |
| `K` | **0.206 s** | **0.105 s** | **2.98 s** | **1.47 s** |
| `J` | 0.005 s | 0.005 s | 0.03 s | 0.03 s |
| `contract`, the pass | 0.473 s | 0.376 s | 6.92 s | 5.43 s |
| The SCF turn's `contract` | 0.372 s | 0.372 s | 4.22 s | 4.54 s |
| The pass against the SCF's | 1.27× | 1.01× | 1.64× | 1.20× |
| Sweeps; true residual | 21; 9.07e-11 | 21; 9.07e-11 | 22; 5.33e-11 | 22; 5.33e-11 |
| `mp2_response`'s `run` | 10.90 s | 8.65 s | 166.12 s | **130.52 s** |
| Execute mode | 28.96 s | 26.93 s | 506.91 s | 470.91 s |

The gradient printed the same to its seven digits in each pair. gly10's
rows here are at `[mp2]`'s defaults, so B's resident rows differ from
the table above's 1.5 GiB row and the SCF turn is 4.2 s, not 2.94 s.
K now runs at the half-transforms' cost; what is left of the gap to the
SCF's turn is `X_Q`, which is the same every pass of a solve: keeping
it across the sweeps, `n_ao n_occ n_aux` doubles (3.3 GB at gly10),
would take it out, and with `[eri] fp32_copy` the early sweeps are fp32 (#2752, below).

**The Z-vector's early sweeps in fp32 (#2752).** gly10 as the table
above, `[mp2]` at its defaults, the release binary on the RTX 3080, one
run each on 2026-12-05: before on main after #2665 and #2740, after with
`[eri] fp32_copy = true` and the bound at 1e-7 ‖ℓ‖ ("The Z-vector").
The key also makes the SCF's first turns fp32 and holds fewer of B's rows
resident, its copy at 12 bytes an element, which every fp64 pass pays:

| gly10 | Before | After |
|---|---|---|
| B's rows resident | 782 of 3606 | 519 of 3606 |
| Sweeps, fp32 + fp64; J/K passes | 0 + 22; 23 | 15 + 8; 25 (the restart's one more) |
| The restart: the recurrence's \|r\| / \|ℓ\|; the true one | | 7.9e-8; 8.0e-7 |
| True residual | 5.33e-11 | 7.50e-11 |
| `solve`'s `contract`, all its passes | 145.67 s | 67.85 s |
| `mp2_response`'s `run` | **152.10 s** | **73.70 s** |
| Execute mode | 450.37 s | 372.16 s |

The two runs' SCFs stop at 4 and 11 turns of the loosened `[scf]` (the
mixed loop converges only on an fp64 turn), so their orbitals, z and
gradients differ by that, not by the solve. **The bound sits under the
fp32 floor on purpose.** On gly5, one run each on the same card, the
restart's true `‖r‖ / ‖ℓ‖` followed the recurrence's down to a floor of
about 1e-6 (9.3e-6 at a bound of 1e-5, 1.6e-6 at 1e-7), while
`mp2_response` took 6.39 s, 5.43 s and 4.46 s at bounds of 1e-3, 1e-5
and 1e-7: the fp32 recurrence keeps falling past the floor, and the
sweeps it spends there cost a few percent of an fp64 one each, while
every decade the restart starts lower saves fp64 sweeps. A bound past
the floor costs those cheap sweeps; one above it costs fp64 sweeps.
