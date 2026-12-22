# DF-MP2 Hessian: what was measured

The measurements of [`mp2_hessian.md`](../mp2_hessian.md)'s steps, its
amplitudes' batch, fit and pass two, and its CPHF, append-only and not
spec ([`documentation.md`](../documentation.md), "What a comment and a
page hold"). Each entry is as the page carried it on 2026-12-22 at
835d83cc0, its card and its run's date named in it.

## What a run measured

`[mp2]` with `[hessian]` as it is on main at 7c3dca27, before the
dipole derivative's field columns (#2636): glycine, gly3 and gly5 in
cc-pVDZ / cc-pVDZ-JKFIT, the core frozen, `[hessian] terms = true` and
`sync_stages = true`, every other key at its default (the SCF converged
at its defaults, the CPHF at this chain's 1e-10), `[resources]` at
`host_task_threads = 4` and `host_compute_threads = 4`. The CUDA release
binary on the RTX 3080 (sm_86, 10 GB), `devices = [0]`, the card held
whole, one run each on 2026-12-05; not held to a bar. Times are each
step's `run` from `timing.json` and its share of execute mode's; the
steps' rows are those
`steps/tests/device/mp2_hessian_scopes_device.rs` holds. Bytes are the plan's,
from `budget.txt`, at 7c3dca27: #2666 has since packed `mp2`'s and
`mp2_density`'s scratch at one offset. gly5 is `tests/data/gly5.xyz`; glycine and gly3
are built from it: its first residue, or first three, and the
C-terminal OH of its fifth residue translated by the difference of the
two residues' carbonyl carbons (the odd residues share an orientation).
The DF-RHF Hessian beside each is `[scf]` with `[hessian]` on the same
binary, card and geometry at its defaults ([`hessian.md`](hessian.md),
"What a run measured", has gly5's, 267 s).

| | glycine | gly3 | gly5, an estimate |
|---|---|---|---|
| Atoms; nao / naux | 10; 95 / 465 | 24; 237 / 1163 | 38; 379 / 1861 |
| Frozen / active occupied / virtual | 5 / 15 / 75 | 13 / 37 / 187 | 21 / 59 / 299 |
| `mp2_hessian_amplitudes`' batch; its phase | 1 of 10 atoms; resident, blocks of 15, 30 perturbations a pass | 3 of 10 atoms; resident, blocks of 2, 1 perturbation a pass | 38 of 1 atom, at the settings below |
| CPHF sweeps; Z-vector sweeps | 21; 18 | 24; 20 | 25; not reached |
| Estimate | 9.6 s, its one batch the run | about 620 s, glycine's scopes scaled | about 8,600 s, its first batch times 38 |
| Execute mode | 9.56 s | 1189.45 s | not run |
| The DF-RHF Hessian, execute | 2.59 s | 35.76 s | 267 s |

| Step | glycine | | gly3 | | gly3's plan: host; device |
|---|---|---|---|---|---|
| `hessian_shell`, `scf`, `mo_store` | 0.27 s | 2.8 % | 2.32 s | 0.2 % | 0.41 GiB; the ERI buffer 1.74 GiB |
| The gradient's chain, `mp2_pairs` to `mp2_gradient` | 0.22 s | 2.3 % | 4.67 s | 0.4 % | 0.72 GiB, MP2's `df_gradient`'s 554 MiB the most; `mp2_density`'s 488 MiB of scratch |
| `hessian_response` | 1.86 s | 19.4 % | 46.68 s | 3.9 % | 128 MiB; 229 MiB of scratch |
| `mp2_df_hessian`, since `df_hessian` and `one_electron_hessian` over MP2 (#3954) | 1.88 s | 19.7 % | 32.79 s | 2.8 % | 365 KiB; 54 MiB of scratch |
| `mp2_hessian_amplitudes` | 4.15 s | **43.4 %** | 1091.87 s | **91.8 %** | **4.32 GiB**; **2.20 GiB** of scratch, cut from `[mp2] mem_per_gpu`'s 2 GiB |
| `mp2_hessian_response` | 0.87 s | 9.1 % | 11.64 s | 1.0 % | 369 MiB; 158 MiB of scratch |
| `hessian` (then `mp2_hessian`) | 0.001 s | 0.0 % | 0.003 s | 0.0 % | 163 KiB; 1.1 MiB of scratch |

gly3's plan holds 5.94 GiB of heap and 2.25 GiB pinned on the host, and
4.70 GiB on the device of the defaulted cap's 4.90 GiB, its scratch
packed to 2.58 GiB; glycine's, 394 MiB and 988 MiB.

The four steps' scopes, glycine then gly3; a count is how often the scope
closed, once a batch or once a coordinate. #2636 and #2741, merged
since, add the amplitudes' `the field's first-order amplitudes` (the
field's K^F, response phase and Y) and MP2's `hessian`'s `dipole
derivative`, which these runs do not have:

| Step, scope | glycine | gly3 |
|---|---|---|
| `hessian_response`: `derivative J/K` | 0.34 s | 2.73 s |
| `response`, G(D_S^x) and the CPHF (`G of the response density` 4.18 s at gly3) | 1.51 s | 43.95 s |
| `mp2_df_hessian` (since #3954 `one_electron_hessian`'s and the sum's `metric terms`): `one-electron and metric terms` | 0.03 s | 0.21 s |
| `three-center and cross terms`: the explicit pass; the cross terms | 0.35 s; 1.50 s | 3.78 s; 28.77 s |
| `mp2_hessian_amplitudes`: `first-order B_ia`, B^[x] and the rotations, a batch | 0.52 s ×1 | 21.60 s ×3 |
| **`response phase`**, a batch | 1.46 s ×1 | **992.86 s ×3** |
| `metric response`, a coordinate | 0.11 s ×30 | 4.52 s ×72 |
| `first-order Y` | 0.20 s ×30 | 10.93 s ×72 |
| `fit` (`trsm` 0.16 s, 11.92 s; `product` 0.12 s, 11.08 s) | 0.41 s ×30 | 31.45 s ×72 |
| `pass two` (`launches` 1.28 s, 22.73 s) | 1.37 s ×30 | 29.66 s ×72 |
| `metric` | 0.06 s ×30 | 0.67 s ×72 |
| `mp2_hessian_response`: `store of Γ against the derivative integrals` | 0.40 s | 3.03 s |
| `derivative J/K at P` | 0.40 s | 5.86 s |
| `products`, the stacks on gpu0 | 0.01 s | 0.06 s |
| `terms`, the pairwise traces on the host | 0.07 s | 2.68 s |
| `hessian` (then `mp2_hessian`): `sum and symmetrize`; `harmonic analysis` | 0.00 s; 0.00 s | 0.00 s; 0.00 s |

**gly5 is an estimate, and does not plan on this card at the
defaults** (#2746). `mp2_hessian_response`'s derivative J/K at P's two
factors of 379 columns needs 5,197,167,504 bytes of the ERI buffer for a
run of one atom, past `[eri] mem_per_gpu`'s 2 GiB; at that buffer the
plan's 8.60 GiB passes the defaulted cap of 4.89 GiB. Its run was set
to `[eri] mem_per_gpu = 5200000000`, `[mp2] mem_per_gpu = 950000000` and
`[resources] device_cap_mib = 8900` (8.45 GiB planned), and stopped at
600 s, its first batch of the amplitudes' loop timed by its scopes'
profiler ranges (the same sources, built with `fb-core-gpu`'s `tx`
feature, under `nsys`): the SCF's loop 10.3 s; `hessian_response`'s
derivative J/K 13.9 s and its CPHF, one batch of 38 atoms, 361.9 s in 25
sweeps; then the amplitudes' first batch, one atom, `first-order B_ia`
6.9 s and `response phase` 189.5 s, 63 s a coordinate. 38 such batches,
about 4 s a coordinate of fit and pass two, and the explicit and
response parts at gly3's scaled put the run near 8,600 s, past the hour:
gly3 is the full run.

**gly3 after #2743**, the batch chosen by the phase's tasks
(`mp2_hessian_amplitudes`' doc): the same config, binary and card at
fe4d5f7a plus #2743, one run. The amplitudes' batch is 12 of 2 atoms and
its phase resident in blocks of 14, 6 perturbations a pass: 36 tasks
over the batches where the widest batch's phase took 1,368. The Hessian
is the run above's to 1.8e-11 hartree/bohr², its largest element 0.968.

| gly3 | Before, 7c3dca27 | After #2743 |
|---|---|---|
| Execute mode | 1189.45 s | 311.38 s |
| `mp2_hessian_amplitudes` | 1091.87 s, 91.8 % | 219.60 s, 70.5 % |
| `first-order B_ia` | 21.60 s ×3 | 23.62 s ×12 |
| **`response phase`** | **992.86 s ×3**, 13.8 s a coordinate | **122.86 s ×12**, 1.71 s a coordinate |
| Its plan, host heap; pinned scratch | 4.32 GiB; 1.92 GiB | 1.29 GiB; 641 MiB |

**gly3 after #2745**, the amplitudes' fit on gpu0 with its weight as one
`n_aux²` product (`mp2_hessian_amplitudes`' doc): the same config, card
and batch at 505cb319 plus #2745, one run. The Hessian is #2743's run's
to 1.7e-11 hartree/bohr².

| gly3, a scope's total over 72 coordinates | After #2743 | After #2745 |
|---|---|---|
| Execute mode | 311.38 s | 291.64 s |
| `fit` | 29.24 s: `upload` 4.51 s, `trsm` 10.87 s, `product` 10.09 s, `download` 3.71 s | 12.97 s: `upload` 1.27 s, `product` 7.64 s, `trsm` 3.17 s, `download` 0.68 s |
| `pass two` | 27.87 s: `launches` 21.50 s, `gamma` 5.67 s | 29.73 s: `launches` 22.74 s, `gamma` 6.26 s |

The fit was its flops, the card's fp64 at 73 to 78 % of peak in its
solves and its product: six blocks of `n_act n_vir` columns solved and
three multiplied a coordinate, where B and Γ, three of the six, are
every coordinate's. Folded, it solves one block and two `n_aux²`
squares and multiplies two blocks, 2.3× fewer flops. Batching the
coordinates' columns, the issue's first lever, would not have cut them,
and pass two's launches are `ssgeri3`'s evaluation of the derivative
integrals against each coordinate's own Γ, one accumulated term a
launch: a batch of densities a launch is a kernel's change, left.

**An `ssgeri3` over several densities, its bound** (#2773): a prototype
of FelizJueves' per-thread low-stack spherical form taking `n_dens`
densities, each element's nine derivative sums formed once and added
into `9 n_dens` accumulators, each weighted from its own `M[d]` block
(the unrolled classes taken low-stack). Standalone nvcc 13.0 `sm_86`
and hipcc 7.2.4 `gfx1200`, at 1 and 6 densities: every kernel today
already holds 255 registers on `sm_86` (254 at (pd|f)) and 8 waves a
SIMD on `gfx1200`, so a density's accumulators move no occupancy, only
stack. The six-density kernel's stack against today's, `sm_86` /
`gfx1200`: (ss|f) 712 → 672 B / 952 → 784 B, (sd|d) 6,000 → 2,112 B /
5,464 → 2,592 B, (pp|d) 7,208 → 2,688 B / 5,700 → 3,888 B, (pd|f)
3,472 → 4,928 B / 3,376 → 5,072 B, (dd|f) 5,152 → 6,560 B / 5,168 →
7,808 B. On the RTX 3080, holding the card, one run: 60,000 cells of
synthetic records (one to four bra records and one aux record a cell),
six densities by six launches of today's kernel against one launch of
the six-density one, the terms agreeing to 1.5e-14 of the largest:

| Class | 6 launches | 1 launch, 6 densities | Ratio |
|---|---|---|---|
| (ss\|f) | 6.45 ms | 2.78 ms | 0.43 |
| (sd\|d) | 40.35 ms | 13.58 ms | 0.34 |
| (pp\|d) | 64.61 ms | 22.32 ms | 0.35 |
| (pd\|f) | 287.52 ms | 131.90 ms | 0.46 |
| (dd\|f) | 831.41 ms | 215.01 ms | 0.26 |

So the lever pays: gly3's `launches`, 22.74 s, would fall to about 6
to 10 s at a batch of six coordinates, 13 to 17 s of execute mode's
291.64 s, the `gamma` gemms unmoved.

**gly3 after #2780**, that kernel built: FelizJueves'
`build_geri3_kernel(..., max_dens=6)` takes any `n_dens` from 1 to 6 a
launch, `ssgeri3_d6` over the derivatives' 135 classes beside
`ssgeri3`, the launcher's `n_dens` choosing between them; the
amplitudes keep each coordinate's `L⁻ᵀ Γ^(x)` in its slab of the batch's
R^x and run pass two once a batch, `EriManager::three_center` over the
batch's stores, each a density of its own Γ, six a launch, each Γ a slab
of the ERI buffer's batch, so a batch is a sixth as wide. The same
config, binary profile and card, the CUDA release binary at 2e08763c
plus #2780, one run on 2026-12-05; before is #2745's run above. The
Hessian is #2745's run's to 3.3e-11 hartree/bohr² of 0.968. Execute
mode, 241.86 s, is not the comparison: the tree under it moved by #2744
and others since (`hessian_response` 8.68 s here), so the row is pass
two's own.

| gly3, a scope's total | After #2745, a coordinate a pass | After #2780, a batch a pass |
|---|---|---|
| `pass two` | 29.73 s ×72 | **14.98 s ×12** |
| its `launches` | 22.74 s, 72 passes' | **7.89 s**, 36 batches of six densities |
| its `gamma` | 6.26 s | 6.28 s |
| its `rows` | 0.73 s | 0.79 s |

The launches took 0.35 of their time, inside the bound's 6 to 10 s; the
`gamma` gemms are the same flops, now in three batches a pass. The
largest stack in the library is now `ssgeri3_d6<4,4,8>`'s, 29,728 B on
`sm_86` against `ssgeri3<4,4,8>`'s 24,496 B, under the RTX 3080's 41,120
B bar of its 4 GiB device margin (#2473); a run reserves it only once it
launches a (gg|8) class, and the kernel stack is not budgeted (#1854).

Since #2746 the derivative J/K at P takes P's factors' columns in blocks,
its least one column of each, so gly5's ERI buffer is the 2 GiB default
(2.02 GiB planned, against 4.84 GiB before). `--budget-only` on the RTX
3080 at the defaults, 2026-12-05: `memory budget: REFUSED`, `total 5.11
GiB` against `cap used 4.86 GiB`, the rest the scratch packed at 2.93 GiB
(`hessian_response` and `mp2_density` its lower bound, 2.79 GiB, and
`mp2_hessian_amplitudes` 2.59 GiB, cut from `[mp2] mem_per_gpu`). With
`[mp2] mem_per_gpu = 1700000000` alone, no ERI or cap key: `memory
budget: accepted`, `total 4.87 GiB`, `cap used 4.87 GiB`.

After #2741 and #2745 the same run, at bbeacd90 on 2026-12-05, is still
refused: `total 5.11 GiB` against `cap used 4.93 GiB`, `mp2_density`
1.98 GiB and `mp2_hessian_amplitudes` 2.68 GiB of the scratch's 2.93
GiB. With `[mp2] mem_per_gpu = 1930702600`, 1.80 GiB, the value the
refusal now names ("Config"; #2757 planned it again at that grant
itself, until #2909), the plan is accepted, `total 4.91 GiB` of `cap
used 4.91 GiB`, the scratch packed at 2.71 GiB (`mp2_density` 1.77 GiB,
`mp2_hessian_amplitudes` 2.49 GiB), the ERI buffer unmoved at 2.02 GiB.

**gly3's CPHF over the explicit orbital Hessian** (#2744): the same
config, card and `[resources]`, the CUDA release binary at 587e310b
(after #2743 and #2665), one run a column on 2026-12-05; before at the
defaults then, the products the MO store's, and after with `[scf.response]
explicit_orbital_hessian = true`, the path its unset default now takes
here, the 350 MB triangle and the 262 MB store well inside the host cap.
Both stop in 24 sweeps at a largest true residual of 1.00e-10, and their
Hessians agree within 2.3e-11 hartree/bohr² of 0.968, their dipole
derivatives within 1.5e-13 e.

| gly3 at 587e310b | Before, the MO store's products | After, the triangle's |
|---|---|---|
| Execute mode | 310.32 s | 276.74 s |
| `hessian_response` | 45.45 s | 8.76 s |
| `orbital Hessian`, the triangle's build, once | | 1.36 s |
| **`cphf`**, 24 sweeps and the closing product | **42.24 s** | **4.17 s** |
| its `G of the response density`, the whole stacks' fitted pass | 3.03 s | 3.04 s |

The sweeps themselves go from 39.2 s to 1.1 s, 35×, by the count's 42
less the triangle's stream ([`hessian.md`](../hessian.md), "The explicit
orbital Hessian"); what is left of `cphf` is G(D^x)'s fitted pass over
the whole stacks, which no store forms.

What the tables say:

- **The amplitudes' response phase is the run**: 83.5 % of gly3, and 84 %
  of gly5's estimate. Its width is what moved it: glycine's phase took
  all 30 perturbations a pass in blocks of 15 occupied, 0.049 s a
  coordinate; gly3's, one a pass in blocks of 2, 13.8 s. The batch was
  cut first, the most atoms whose `B̃^x` fits `[mp2] mem_per_gpu`, and
  the phase got what was left. A task of the phase recomputes every row
  of the zeroth-order amplitudes, shared by its pass's perturbations, so
  #2743 takes the batch whose phases make the fewest tasks, the wider on
  a tie: gly3's phase
  is then 122.9 s, 8.1× less, and the run 3.8× shorter; the extra
  batches' `first-order B_ia` cost 2.0 s. gly5 at the defaults is not
  moved by it: its widest batch, two atoms with the phase streamed, is
  already its fewest tasks, 1,121, the phase there wanting its flops cut
  (#2664) or more of the card.
- **The estimates.** Glycine's one batch is its run. gly3's, from
  glycine's scopes scaled by their orders (the response phase by
  `n_act² n_vir² n_aux` a coordinate), was about 620 s against the
  measured 1189 s, within a factor of two; the scope it missed is the
  response phase, 332 s against 993 s, since the scaling held the phase's
  width and gly3's is narrower. gly5's estimate is from its own first
  batch, at its own narrower phase.
- **The CPHF was second**: 43.4 s at gly3 in 24 sweeps, 358 s at gly5 in
  25, against the DF-RHF Hessian's 15 and 16 at its 1e-6. Over the
  explicit orbital Hessian, this chain's default where the host holds
  it since #2744, gly3's `cphf` is 4.17 s and its build 1.36 s; gly5's
  2.29 GB triangle was not run under this chain.
- **Third is the amplitudes' per-coordinate fit** of Γ^(x), 31.4 s at
  gly3, with `pass two` at 29.7 s beside it: each coordinate fits and
  contracts alone. #2745 cut the fit to 13.0 s by its flops; #2780 cut
  pass two to 15.0 s, a batch's coordinates sharing its launches.
- **The response part's pairwise traces do not show.** The `terms`
  scope, `O(n_coord² n_mo²)` on the step's thread, is 2.68 s at gly3,
  0.2 % of the run; by that order about 17 s at gly5. Moving them to
  gpu0's BLAS is not yet worth it.
- **The MP2 Hessian against the DF-RHF Hessian**: 3.7× at glycine and 33×
  at gly3. "The decisions"' cost, about `3 n_atom` times the MP2-specific
  part of a gradient, would be 72 × gly3's gradient chain of 4.67 s,
  336 s; the amplitudes' loop is 1092 s, 234×, the response phase's
  narrow width again.
