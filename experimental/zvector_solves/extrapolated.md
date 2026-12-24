# The carried start extrapolated over two points, 2 λ₁′ − λ₀′ (#5414)

`src/extrapolated.rs` and the `extrapolated` binary. The points are
#4853's (`path.md`): x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2, each a converged
SA-CASSCF carried from k − 1's. At each point there are three physical
columns: root 0's g_0 and root 1's g_1, each with no CI rows, and the
coupling's g^(01) at `nac::tolerance`. They stand in for the step's three
solves, the two states' Lagrangians and their coupling. The NEVPT2 rows
are built inside one call, so the harness cannot reach them (the
README's "The harness"). At SA(2), g_0 = −g_1 to `conv_tol_grad`, so
those two columns take the same counts. Every row runs in one process on
one H̃:

- **cold, 1e-10**: `BlockTenants::solve` from zero at 1e-10, H̃'s response
  at `response_tolerance_for(1e-10)`. The first column's call runs the
  point's probe. These are the reference λ the bars are measured against.
- H̃'s response then goes to `response_tolerance_for(1e-6)`, the carried
  step's (#4969). Each column is solved at 1e-6 (the coupling at
  `nac::tolerance(1e-6, E_1 − E_0)`). ρ is the one H̃ already holds, so no
  row below probes ("ρ carried as today"):
  - **cold, 1e-6**: from zero;
  - **carried** (k ≥ 1): the production start (#4966, #4983),
    λ₀ = T_{k−1→k}(λ_{k−1}), handed to `BlockTenants::solve`'s `start`;
  - **extrapolated** (k = 2): λ₀ = 2 T_{k−1→k}(λ_{k−1}) − T_{k−2→k}(λ_{k−2}).
    Each earlier point's λ goes straight to this geometry by
    `path::transport`: S at x_k, the MO overlap of the two frames, the
    roots' signs, and for the coupling's column s_0 s_1 too.

λ_j is the carried row's final λ at point j, and the cold 1e-6 λ at
j = 0. That is what a trajectory at 1e-6 would have written. At k = 1 there
is only one earlier point, so the extrapolated start would be the carried
one. ‖r₀‖ / ‖b‖ is the harness's `unreduced` at λ₀. That product is not
counted in the row's costs. "Products of H̃" is the solve's own count,
the same counter the step's log reports. The J/K passes count every
product, the start's r₀ and each refinement's residual included.

**The bars.** Each row's unreduced residual must be at or under its
column's tolerance, which is the solve's own stop. Each row's λ must be
within 2 t / ρ of the cold 1e-10 λ (`carried.md`'s bar, with t the row's
tolerance and ρ the probe's). Water and decapentaene are gated. L-RSB's
lines are printed, not gated.

## The run

One process on one NVIDIA H100 PCIe 80 GB (x86, driver 580.196.11,
preset `cuda`). The card's lock was held for the whole process
(`with_gpu_card cuda`), and when it was taken the card had 0 MiB used.
Wall time was 478 s. HIP was not run, and no tier-4 gate covers
`experimental/`. The command, from the repository root (`--scratch` must
be absolute: the CASSCF runs resolve it against their config's directory):

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/extrapolated \
  --lrsb <main>/.temp/nevpt2/rsb/sim/md_step --scratch <absolute dir>'
```

`lrsb_carried.toml`'s `input` is the workstation's absolute path. Where
it names no directory, the binary takes the run beside x₀,
`<dir>/../261213/02_energy/out`.

All 135 `acceptance:` lines were ok. On the 90 gated lines (water and
decapentaene) the worst residual was 0.572 of the tolerance and the worst
‖λ − λ_cold‖ was 0.111 of 2 t / ρ. On L-RSB's 45 lines they were 0.670 and
0.177.

## k = 2, products of H̃ a solve at 1e-6 (H100 PCIe (x86))

| Case | Column | Cold | Carried | Extrapolated | J/K passes (cold / carried / extrapolated) |
|---|---|---|---|---|---|
| skew water SA(3)-CAS(4,4) | g_0, no CI rows | 12 | 8 | 6 | 26 / 20 / 16 |
| skew water SA(3)-CAS(4,4) | g_1, no CI rows | 11 | 8 | 7 | 24 / 20 / 18 |
| skew water SA(3)-CAS(4,4) | coupling g^(01) | 12 | 9 | 6 | 26 / 22 / 16 |
| decapentaene SA(2)-CAS(10,10) | g_0, no CI rows | 11 | 8 | 6 | 24 / 20 / 16 |
| decapentaene SA(2)-CAS(10,10) | g_1, no CI rows | 11 | 8 | 6 | 24 / 20 / 16 |
| decapentaene SA(2)-CAS(10,10) | coupling g^(01) | 12 | 9 | 7 | 26 / 22 / 18 |
| L-RSB SA(2)-CAS(12,12), one MD step | g_0, no CI rows | 24 | 18 | 11 | 50 / 40 / 26 |
| L-RSB SA(2)-CAS(12,12), one MD step | g_1, no CI rows | 24 | 18 | 11 | 50 / 40 / 26 |
| L-RSB SA(2)-CAS(12,12), one MD step | coupling g^(01) | 33 | 24 | 19 | 68 / 52 / 42 |

On L-RSB the three solves sum to 81 products and 33.2 s cold, 60 products
and 26.9 s carried, and 41 products and 18.5 s extrapolated. The carried
row's 18, 18 and 24 are close to the production step's 20, 20 and 23
(#4983).

## The verdict

- **Extrapolated: a win on this path, −19 products (−32 %) on L-RSB's three
  solves against carried, 60 → 41, 26.9 → 18.5 s.** It leaves
  ‖r₀‖ / ‖b‖ at 2.8e-3 to 3.4e-3 on L-RSB against carried's 5.5e-2 to
  6.0e-2, which is 1.2 to 1.3 decades of the solve's 1e-6. Both rows meet
  the same bars: the residual at or under t, and λ within 2 t / ρ of the
  cold 1e-10 λ. The extrapolated row's ‖λ − λ_cold‖ (1.7e-6 on g_0 and g_1,
  8.2e-8 on the coupling) is the same size as the carried row's (1.1e-6,
  1.2e-7) and the cold 1e-6 row's (1.8e-6, 5.0e-8).
- **Bounded by the path.** x_k is a constant-velocity straight line, so
  the extrapolation's error is exactly what the frames' change leaves.
  Along a real trajectory λ(t) curves, and 2 λ₁′ − λ₀′ is off by about
  λ̈ Δt². The saving of 5 to 7 products a solve is therefore an upper bound
  until a curved path is measured: "On a Verlet path" below (#5982)
  does, and keeps −16 of the −19. `carried.md`'s residual-correction
  form of the same start (its "second order" row) saved 10 to 11 products
  a column at 1e-10. At 1e-6 there is less of the solve left to save, and
  this row saves 5 to 7.
- **The gradients' 1e-6 bar is not measured here.** The harness has no
  derivative pass. Its stand-in is the λ bar above: a solve that stops at
  residual t is within t / μ_min of the exact λ, whatever it started
  from. So the extrapolated start meets the same error bound as the
  carried start, whose gradients and coupling #4969 measured on L-RSB
  within 1e-6 at this tolerance.

## On a Verlet path (#5982)

The straight line above is the extrapolation's best case. Here x₂ is one
position-Verlet step instead, so λ(t) curves:

x₂ = 2 x₁ − x₀ + a(x₁) Δt²,  a = −∇E₁ / m,  Δt = 0.5 fs.

∇E₁ is root 1's PC-QD-NEVPT2 gradient at x₁ (`[gradient] root = 1`), in
hartree/bohr. The masses are the tree's `ISOTOPE_MASSES` in daltons, times
`ELECTRON_MASSES_PER_DALTON`. Δt is 20.670687 atomic time units. a Δt² is
in bohr, and x₂ is written in Ångström. [`verlet.py`](verlet.py) writes
x₂ (stdlib only):

```bash
python experimental/zvector_solves/verlet.py --x0 <x0.xyz> --x1 <x1.xyz> \
  --gradient <run>/gradient.npy --out <dir>/<case>_x2.xyz
```

The gradient runs, one `free-breakfast` run each (release, under
`with_gpu_card cuda`, not timed):

- **L-RSB.** `md_step/lrsb_carried.toml` (its `input` this machine's path
  to `261213/02_energy/out`, x₁ `lrsb_md.xyz`) with `[gradient] root = 1`,
  at the carried step's Z-vector settings
  (`../step_tolerances/carried_step.toml`): `response_tolerance = 1e-6`
  and `symmetry_gate = false`. Its gradient is within 2.1e-8 hartree/bohr
  of the default's (#4969), which moves x₂ by under 1e-8 bohr. The run
  gave max |dE/dR| 2.073e-2 and rms 4.250e-3 hartree/bohr, at QD state 1's
  mix [0.043, 0.957]. x₀ is `261213/LRSB_S1_trans.xyz`, the harness's x₀.
- **Decapentaene**, built as the harness builds its path. A CASSCF at x₀
  (`tests/data/decapentaene.xyz`, the π CAS(10,10)
  `[31..=37, 42, 46, 47]`) comes first. Then x₁
  (`../step_redundancy/moved.xyz`) is carried from it (`start = "input"`),
  with `[nevpt2]` PC-QD and `[gradient] root = 1`, at the same Z-vector
  settings. That run gave max |dE/dR| 1.190e-1 and rms 3.933e-2
  hartree/bohr. x₁ − x₀ is one carbon moved 0.02 bohr, not an MD step, so
  this x₂ is the same Verlet construction on a made-up velocity. It
  curves more than L-RSB's path does.

The binary prints the curvature the step adds:

| Case | \|x₂ − (2 x₁ − x₀)\| = \|a\| Δt² | \|x₁ − x₀\| | Ratio |
|---|---|---|---|
| decapentaene | 5.965e-3 Å (1.127e-2 bohr) | 1.058e-2 Å | 0.564 |
| L-RSB | 3.344e-3 Å (6.319e-3 bohr) | 8.436e-2 Å | 0.0396 |

### The rows

These are `extrapolated`'s rows at k = 2, with one more:
**coupled, extrapolated λ₀**. It is `coupled_carried`'s solve (#5415) from
the extrapolated row's λ₀: r₀ = b + A λ₀ by one `apply_coupled`, then
`coupled::solve` of A Δ = −r₀ to the column's stop, and λ = λ₀ + Δ. Its
products are of the coupled operator, a J/K pass and two sigmas a root
with no inner CI solve, r₀'s among them. So seconds and J/K passes
compare across the rows, and products compare only within a kind. Its
preconditioner is built outside the row's costs, as in `coupled_carried`.
The history is the one above: λ_j is the carried row's λ (the cold 1e-6
one at j = 0). The bars are the ones above too.

### The run

One process on one NVIDIA H100 PCIe 80 GB (x86, driver 580.196.11, preset
`cuda`, the release binary at 4205a62db). It ran through the milestone's
`quiet-run.sh`, which holds the box exclusive and the card's lock
(`with_gpu_card cuda`) for the whole process. The card had 0 MiB used at
the start. The loadavg was 1.73 1.98 1.59 at the start and 1.00 1.26 1.39
at the end. Wall time was 475 s. HIP was not run. From the repository
root (`--scratch` must be absolute, as above):

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/extrapolated \
  --lrsb <md_step> --verlet <dir with decapentaene_x2.xyz, lrsb_x2.xyz> \
  --scratch <absolute dir>'
```

`<md_step>` holds a link to `lrsb_md.xyz` and a copy of
`lrsb_carried.toml` whose `input` names this machine's path, beside a
`261213` link (`coupled_carried.md`'s layout). With `--verlet`, water is
not run: it has no gradient run of its own.

All 102 `acceptance:` lines were ok. On decapentaene's 51 gated lines the
worst residual was 0.776 of the tolerance and the worst ‖λ − λ_cold‖ was
0.412 of 2 t / ρ (both on the coupled row). On L-RSB's 51 lines they were
0.872 and 0.240.

### k = 2 on the Verlet path, products a solve at 1e-6 (H100 PCIe (x86))

| Case | Column | Cold | Carried | Extrapolated | Coupled, extrapolated λ₀ (coupled products) | J/K passes (cold / carried / extrapolated / coupled) |
|---|---|---|---|---|---|---|
| decapentaene SA(2)-CAS(10,10) | g_0, no CI rows | 11 | 8 | 7 | 20 | 24 / 20 / 18 / 40 |
| decapentaene SA(2)-CAS(10,10) | g_1, no CI rows | 11 | 8 | 7 | 20 | 24 / 20 / 18 / 40 |
| decapentaene SA(2)-CAS(10,10) | coupling g^(01) | 12 | 9 | 9 | 25 | 26 / 22 / 22 / 50 |
| L-RSB SA(2)-CAS(12,12), one MD step | g_0, no CI rows | 24 | 18 | 12 | 23 | 50 / 40 / 28 / 46 |
| L-RSB SA(2)-CAS(12,12), one MD step | g_1, no CI rows | 24 | 18 | 12 | 23 | 50 / 40 / 28 / 46 |
| L-RSB SA(2)-CAS(12,12), one MD step | coupling g^(01) | 33 | 24 | 20 | 33 | 68 / 52 / 44 / 66 |

The three columns' sums:

| Case | Row | Products | J/K passes | Seconds | Straight line (above) |
|---|---|---|---|---|---|
| decapentaene | cold, 1e-6 | 34 | 74 | 1.12 | 34 |
| decapentaene | carried | 25 | 62 | 0.93 | 25 |
| decapentaene | extrapolated | 23 | 58 | 0.87 | 19 |
| decapentaene | coupled, extrapolated λ₀ | 65 coupled | 130 | 0.69 | |
| L-RSB | cold, 1e-6 | 81 | 168 | 32.10 | 81, 33.2 s |
| L-RSB | carried | 60 | 132 | 25.51 | 60, 26.9 s |
| L-RSB | extrapolated | 44 | 100 | 19.43 | 41, 18.5 s |
| L-RSB | coupled, extrapolated λ₀ | 79 coupled | 158 | 19.90 | |

‖r₀‖ / ‖b‖ on L-RSB is 4.9e-3 (g_0, g_1) and 4.0e-3 (coupling) from the
extrapolated start, against 5.4e-2 and 5.7e-2 carried. On the straight
line it was 3.4e-3 and 2.8e-3. On decapentaene it is 1.1e-2 and 1.2e-2,
against 2.5e-2 and 2.7e-2 carried.

#### L-RSB, k = 2 on the Verlet path

| Column | Variant | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 62 | 20 | 4606 | 126 | 5704 | 25.07 | 0.375 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1572 | 50 | 1996 | 9.42 | 0.477 | 0.174 |
| g_0, no CI rows | carried | 5.390e-2 | 18 | 0 | 1271 | 40 | 1632 | 7.83 | 0.557 | 0.111 |
| g_0, no CI rows | extrapolated | 4.853e-3 | 12 | 0 | 887 | 28 | 1144 | 5.38 | 0.593 | 0.236 |
| g_0, no CI rows | coupled, extrapolated λ₀ | 4.853e-3 | 23 | 0 | 92 | 46 | 257 | 5.74 | 0.867 | 0.240 |
| g_1, no CI rows | cold, 1e-10 | 1 | 42 | 0 | 3116 | 86 | 3854 | 16.94 | 0.375 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1572 | 50 | 1996 | 9.55 | 0.477 | 0.174 |
| g_1, no CI rows | carried | 5.390e-2 | 18 | 0 | 1271 | 40 | 1632 | 7.68 | 0.557 | 0.111 |
| g_1, no CI rows | extrapolated | 4.853e-3 | 12 | 0 | 887 | 28 | 1144 | 5.49 | 0.593 | 0.236 |
| g_1, no CI rows | coupled, extrapolated λ₀ | 4.853e-3 | 23 | 0 | 92 | 46 | 257 | 5.81 | 0.867 | 0.240 |
| coupling g^(01) | cold, 1e-10 | 1 | 48 | 0 | 3477 | 98 | 4326 | 18.96 | 0.523 | |
| coupling g^(01) | cold, 1e-6 | 1 | 33 | 0 | 2062 | 68 | 2623 | 13.13 | 0.294 | 0.074 |
| coupling g^(01) | carried | 5.729e-2 | 24 | 0 | 1631 | 52 | 2090 | 9.99 | 0.647 | 0.183 |
| coupling g^(01) | extrapolated | 3.954e-3 | 20 | 0 | 1382 | 44 | 1764 | 8.56 | 0.490 | 0.104 |
| coupling g^(01) | coupled, extrapolated λ₀ | 3.954e-3 | 33 | 0 | 132 | 66 | 367 | 8.35 | 0.872 | 0.233 |

#### decapentaene, k = 2 on the Verlet path

| Column | Variant | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 29 | 11 | 2154 | 60 | 2953 | 1.00 | 0.140 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 734 | 24 | 1029 | 0.37 | 0.179 | 0.022 |
| g_0, no CI rows | carried | 2.470e-2 | 8 | 0 | 591 | 20 | 840 | 0.30 | 0.413 | 0.088 |
| g_0, no CI rows | extrapolated | 1.066e-2 | 7 | 0 | 528 | 18 | 757 | 0.27 | 0.566 | 0.078 |
| g_0, no CI rows | coupled, extrapolated λ₀ | 1.066e-2 | 20 | 0 | 80 | 40 | 224 | 0.21 | 0.769 | 0.214 |
| g_1, no CI rows | cold, 1e-10 | 1 | 18 | 0 | 1341 | 38 | 1836 | 0.64 | 0.140 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 734 | 24 | 1029 | 0.37 | 0.179 | 0.022 |
| g_1, no CI rows | carried | 2.470e-2 | 8 | 0 | 592 | 20 | 842 | 0.30 | 0.413 | 0.088 |
| g_1, no CI rows | extrapolated | 1.066e-2 | 7 | 0 | 528 | 18 | 757 | 0.27 | 0.566 | 0.078 |
| g_1, no CI rows | coupled, extrapolated λ₀ | 1.066e-2 | 20 | 0 | 80 | 40 | 224 | 0.21 | 0.769 | 0.214 |
| coupling g^(01) | cold, 1e-10 | 1 | 19 | 0 | 1383 | 40 | 1899 | 0.66 | 0.143 | |
| coupling g^(01) | cold, 1e-6 | 1 | 12 | 0 | 782 | 26 | 1100 | 0.39 | 0.208 | 0.022 |
| coupling g^(01) | carried | 2.675e-2 | 9 | 0 | 652 | 22 | 933 | 0.33 | 0.434 | 0.098 |
| coupling g^(01) | extrapolated | 1.236e-2 | 9 | 0 | 660 | 22 | 943 | 0.33 | 0.373 | 0.085 |
| coupling g^(01) | coupled, extrapolated λ₀ | 1.236e-2 | 25 | 0 | 100 | 50 | 279 | 0.26 | 0.776 | 0.412 |

### The verdict on the curved path

- **Extrapolated: still a win, port it (#6076).** On L-RSB the three
  solves take 60 → 44 products of H̃ and 25.51 → 19.43 s against carried.
  That is −16 products (−27 %) and −6.1 s. On the straight line it was
  60 → 41, 26.9 → 18.5 s. The curvature costs 3 products of the 19 and
  leaves ‖r₀‖ / ‖b‖ 11 to 15 times under carried's. On decapentaene,
  whose made-up velocity makes |a| Δt² 0.56 of the step, the saving
  shrinks to 25 → 23 (the coupling column saves none). It is still not
  negative. Both rows meet the same bars, so the gradients' 1e-6 argument
  above holds unchanged.
- **The two levers do not stack on L-RSB.** The coupled PCG from the
  extrapolated λ₀ takes 19.90 s against the block solve's 19.43 s from
  the same start: +0.47 s, with 79 coupled products and 158 J/K passes
  against 44 products of H̃ and 100 passes. A better start shortens both
  solves by about as much, so the coupled PCG's cheaper products no longer
  pay for its extra J/K passes once the start is good. On decapentaene
  (0.69 s against 0.87 s) the coupled row is faster, but sigmas are cheap
  at 63504 determinants, and that does not carry to L-RSB's 853776.
  #5418's projection of the two as alternatives stands. Take the
  extrapolated start in the block solve.

The per-point tables follow. Water's are in the run's output only.

## decapentaene SA(2)-CAS(10,10)

### k = 0

CASSCF 6 macro iterations, |g| 5.5e-8, 2.1 s; 6829 pairs, 63504 determinants a root; H̃'s build 17 J/K passes, 0.06 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 28 | 11 | 2065 | 58 | 2831 | 1.25 | 0.133 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 10 | 0 | 667 | 22 | 938 | 0.41 | 0.433 | 0.052 |
| g_1, no CI rows | cold, 1e-10 | 1 | 17 | 0 | 1254 | 36 | 1713 | 0.78 | 0.133 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 10 | 0 | 667 | 22 | 938 | 0.38 | 0.433 | 0.052 |
| coupling g^(01) | cold, 1e-10 | 1 | 18 | 0 | 1298 | 38 | 1776 | 0.82 | 0.162 | |
| coupling g^(01) | cold, 1e-6 | 1 | 11 | 0 | 715 | 24 | 1005 | 0.37 | 0.330 | 0.036 |

### k = 1

CASSCF 4 macro iterations, |g| 4.9e-8, 1.6 s; 6829 pairs, 63504 determinants a root; H̃'s build 17 J/K passes, 0.06 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 28 | 11 | 2062 | 58 | 2803 | 1.02 | 0.397 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 724 | 24 | 1009 | 0.37 | 0.137 | 0.013 |
| g_0, no CI rows | carried | 2.592e-2 | 8 | 0 | 572 | 20 | 818 | 0.32 | 0.525 | 0.111 |
| g_1, no CI rows | cold, 1e-10 | 1 | 17 | 0 | 1255 | 36 | 1701 | 0.62 | 0.397 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 723 | 24 | 1007 | 0.39 | 0.137 | 0.013 |
| g_1, no CI rows | carried | 2.592e-2 | 8 | 0 | 574 | 20 | 822 | 0.32 | 0.525 | 0.111 |
| coupling g^(01) | cold, 1e-10 | 1 | 18 | 0 | 1306 | 38 | 1778 | 0.66 | 0.392 | |
| coupling g^(01) | cold, 1e-6 | 1 | 11 | 0 | 709 | 24 | 987 | 0.42 | 0.486 | 0.062 |
| coupling g^(01) | carried | 2.672e-2 | 9 | 0 | 637 | 22 | 907 | 0.37 | 0.479 | 0.062 |

### k = 2

CASSCF 5 macro iterations, |g| 3.9e-9, 1.8 s; 6829 pairs, 63504 determinants a root; H̃'s build 17 J/K passes, 0.06 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 29 | 11 | 2122 | 60 | 2892 | 1.13 | 0.141 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 721 | 24 | 1007 | 0.40 | 0.177 | 0.022 |
| g_0, no CI rows | carried | 2.496e-2 | 8 | 0 | 578 | 20 | 832 | 0.31 | 0.572 | 0.089 |
| g_0, no CI rows | extrapolated | 1.758e-3 | 6 | 0 | 446 | 16 | 648 | 0.25 | 0.546 | 0.094 |
| g_1, no CI rows | cold, 1e-10 | 1 | 18 | 0 | 1326 | 38 | 1808 | 0.69 | 0.141 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 11 | 0 | 721 | 24 | 1007 | 0.42 | 0.177 | 0.022 |
| g_1, no CI rows | carried | 2.496e-2 | 8 | 0 | 578 | 20 | 832 | 0.34 | 0.572 | 0.089 |
| g_1, no CI rows | extrapolated | 1.758e-3 | 6 | 0 | 446 | 16 | 648 | 0.29 | 0.546 | 0.094 |
| coupling g^(01) | cold, 1e-10 | 1 | 19 | 0 | 1362 | 40 | 1867 | 0.72 | 0.137 | |
| coupling g^(01) | cold, 1e-6 | 1 | 12 | 0 | 765 | 26 | 1070 | 0.41 | 0.206 | 0.022 |
| coupling g^(01) | carried | 2.557e-2 | 9 | 0 | 639 | 22 | 913 | 0.35 | 0.540 | 0.071 |
| coupling g^(01) | extrapolated | 1.592e-3 | 7 | 0 | 515 | 18 | 737 | 0.30 | 0.548 | 0.083 |

## L-RSB SA(2)-CAS(12,12), one MD step

### k = 0

CASSCF 2 macro iterations, |g| 6.6e-9, 9.4 s; 43713 pairs, 853776 determinants a root; H̃'s build 35 J/K passes, 1.79 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 62 | 20 | 4617 | 126 | 5728 | 25.50 | 0.358 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1575 | 50 | 1996 | 10.04 | 0.476 | 0.171 |
| g_1, no CI rows | cold, 1e-10 | 1 | 42 | 0 | 3128 | 86 | 3878 | 17.29 | 0.358 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1575 | 50 | 1996 | 9.65 | 0.476 | 0.171 |
| coupling g^(01) | cold, 1e-10 | 1 | 48 | 0 | 3486 | 98 | 4328 | 19.33 | 0.569 | |
| coupling g^(01) | cold, 1e-6 | 1 | 33 | 0 | 2075 | 68 | 2639 | 12.89 | 0.309 | 0.075 |

### k = 1

CASSCF 5 macro iterations, |g| 1.9e-8, 24.9 s; 43713 pairs, 853776 determinants a root; H̃'s build 35 J/K passes, 1.80 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 62 | 20 | 4566 | 126 | 5660 | 26.02 | 0.364 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1558 | 50 | 1964 | 10.29 | 0.474 | 0.175 |
| g_0, no CI rows | carried | 5.505e-2 | 18 | 0 | 1255 | 40 | 1602 | 7.98 | 0.600 | 0.125 |
| g_1, no CI rows | cold, 1e-10 | 1 | 42 | 0 | 3095 | 86 | 3832 | 17.60 | 0.364 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1558 | 50 | 1964 | 9.73 | 0.474 | 0.175 |
| g_1, no CI rows | carried | 5.505e-2 | 18 | 0 | 1255 | 40 | 1602 | 7.92 | 0.600 | 0.125 |
| coupling g^(01) | cold, 1e-10 | 1 | 48 | 0 | 3468 | 98 | 4298 | 20.22 | 0.528 | |
| coupling g^(01) | cold, 1e-6 | 1 | 33 | 0 | 2051 | 68 | 2595 | 13.24 | 0.301 | 0.074 |
| coupling g^(01) | carried | 5.970e-2 | 25 | 0 | 1673 | 54 | 2135 | 10.58 | 0.537 | 0.123 |

### k = 2

CASSCF 5 macro iterations, |g| 1.9e-8, 25.5 s; 43713 pairs, 853776 determinants a root; H̃'s build 35 J/K passes, 1.78 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_0, no CI rows | cold, 1e-10 | 1 | 62 | 20 | 4585 | 126 | 5682 | 27.01 | 0.372 | |
| g_0, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1561 | 50 | 1974 | 9.94 | 0.477 | 0.171 |
| g_0, no CI rows | carried | 5.521e-2 | 18 | 0 | 1263 | 40 | 1618 | 8.12 | 0.562 | 0.108 |
| g_0, no CI rows | extrapolated | 3.401e-3 | 11 | 0 | 811 | 26 | 1045 | 5.19 | 0.570 | 0.159 |
| g_1, no CI rows | cold, 1e-10 | 1 | 42 | 0 | 3105 | 86 | 3840 | 17.77 | 0.372 | |
| g_1, no CI rows | cold, 1e-6 | 1 | 24 | 0 | 1561 | 50 | 1974 | 9.85 | 0.477 | 0.171 |
| g_1, no CI rows | carried | 5.521e-2 | 18 | 0 | 1263 | 40 | 1618 | 8.21 | 0.562 | 0.108 |
| g_1, no CI rows | extrapolated | 3.401e-3 | 11 | 0 | 811 | 26 | 1045 | 5.12 | 0.570 | 0.159 |
| coupling g^(01) | cold, 1e-10 | 1 | 48 | 0 | 3468 | 98 | 4302 | 20.30 | 0.526 | |
| coupling g^(01) | cold, 1e-6 | 1 | 33 | 0 | 2057 | 68 | 2613 | 13.45 | 0.292 | 0.072 |
| coupling g^(01) | carried | 5.991e-2 | 24 | 0 | 1627 | 52 | 2082 | 10.53 | 0.670 | 0.177 |
| coupling g^(01) | extrapolated | 2.800e-3 | 19 | 0 | 1320 | 42 | 1691 | 8.22 | 0.546 | 0.119 |
