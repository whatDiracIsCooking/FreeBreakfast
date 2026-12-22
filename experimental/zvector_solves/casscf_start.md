# Extrapolated CASSCF starts at point 2 of a step (#4859)

`src/casscf_start.rs` and the `casscf_start` binary (the README's
"Extrapolated CASSCF starts"). Over `path::points`' three points
x_k = x₀ + k (x₁ − x₀), the state-averaged CASSCF at k = 2 is converged
from three starts, each through `fb_steps::run` with `[casscf] start =
"input"`:

- **carried**: point 1's orbitals and CI, today's start (`points`' own
  k = 2 run);
- **extrapolated orbitals**: C = orth(2 C₁′ − C₀′) in point 2's overlap
  S₂, with point 1's CI;
- **extrapolated orbitals and CI**: the same C, and each root's
  2 c₁′ − s_r c₀′, orthonormalized over the roots by Löwdin.

**The frame.** C_k′ is C_k rotated into F, point 1's orbitals carried into
S₂ block by block as the `casscf` step carries a file. No C₂ is read,
because a real start would not have it. The MO overlap is U_k = C_kᵀ S₂ F.
The core and the virtuals are rotated by U_k's polar factor within their
blocks, since a rotation inside either block is redundant. The active block
takes only the permutation and signs of each of F's orbitals' largest
|U_k|, so point 1's order is kept, and C_k's CI follows with each
determinant's phase. In this run every active match was the identity with
positive signs. The roots' signs s_r did flip: water's root 1, and both of
L-RSB's roots (c₀′ᵀc₁′ < 0). The difference is carried into S₂ the same
way, so the step's own Löwdin carry of the file is the identity to
rounding.

**The counts.** The first ‖g‖ and the first macro iteration's Davidson
iterations come from `fb_mcscf::solve`'s first macro line. The response
sigmas are the CI response's, its solves' plus H′c's, summed over the
steps. "Davidson (accepted)" sums the Davidson iterations that the
accepted, unconverged iterations report. The converging iteration does not
report its count. The J/K passes are `casscf.json`'s `jk_passes`. The
seconds are the whole `fb_steps::run`, including its SCF and B.

## The run

One process on the H100 (CUDA, preset `cuda`) under the card's lock. The
lock was taken with no other process on the card. The binary is built by
`cargo build --locked --release` in `experimental/zvector_solves`. HIP was
not run.

```
casscf_start --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>
```
### skew water SA(3)-CAS(4,4)

Active matches, k = 0: [0, 1, 2, 3] signs [1.0, 1.0, 1.0, 1.0]; k = 1: [0, 1, 2, 3] signs [1.0, 1.0, 1.0, 1.0]. Root signs c₀′ᵀc₁′: [1.0, -1.0, 1.0]. ‖Cᵀ S₂ C − 1‖_max 4.44e-15.

| Point, start | First ‖g‖ | First Davidson | Macro iterations | J/K passes | Response sigmas | Davidson (accepted) | Seconds | E_SA | E_SA − carried |
|---|---|---|---|---|---|---|---|---|---|
| k = 0, as spec'd | 6.942e-1 | 4 | 8 | 104 | 746 | 57 | 0.6 | -75.816286291613 |  |
| k = 1, carried | 1.280e-2 | 7 | 4 | 48 | 466 | 21 | 0.1 | -75.816292600138 |  |
| k = 2, carried | 1.281e-2 | 7 | 4 | 44 | 402 | 21 | 0.1 | -75.816311486041 | +0.00e0 |
| k = 2, extrapolated orbitals | 3.488e-4 | 7 | 3 | 37 | 377 | 14 | 0.2 | -75.816311486041 | +4.26e-14 |
| k = 2, extrapolated orbitals and CI | 3.488e-4 | 5 | 3 | 37 | 373 | 12 | 0.2 | -75.816311486041 | +1.71e-13 |

### decapentaene SA(2)-CAS(10,10)

Active matches, k = 0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] signs [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; k = 1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] signs [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]. Root signs c₀′ᵀc₁′: [1.0, 1.0]. ‖Cᵀ S₂ C − 1‖_max 5.68e-14.

| Point, start | First ‖g‖ | First Davidson | Macro iterations | J/K passes | Response sigmas | Davidson (accepted) | Seconds | E_SA | E_SA − carried |
|---|---|---|---|---|---|---|---|---|---|
| k = 0, as spec'd | 2.117e-1 | 69 | 6 | 113 | 1080 | 253 | 3.4 | -385.648356932974 |  |
| k = 1, carried | 2.082e-2 | 58 | 4 | 71 | 769 | 167 | 1.2 | -385.647508635206 |  |
| k = 2, carried | 2.095e-2 | 58 | 5 | 91 | 926 | 236 | 1.3 | -385.646350299446 | +0.00e0 |
| k = 2, extrapolated orbitals | 5.649e-4 | 58 | 3 | 49 | 540 | 123 | 1.1 | -385.646350299451 | -4.89e-12 |
| k = 2, extrapolated orbitals and CI | 5.647e-4 | 27 | 3 | 49 | 540 | 86 | 0.9 | -385.646350299449 | -2.39e-12 |

### L-RSB SA(2)-CAS(12,12), one MD step

Active matches, k = 0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] signs [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; k = 1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] signs [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]. Root signs c₀′ᵀc₁′: [-1.0, -1.0]. ‖Cᵀ S₂ C − 1‖_max 1.41e-13.

| Point, start | First ‖g‖ | First Davidson | Macro iterations | J/K passes | Response sigmas | Davidson (accepted) | Seconds | E_SA | E_SA − carried |
|---|---|---|---|---|---|---|---|---|---|
| k = 0, as spec'd | 9.456e-8 | 1 | 2 | 47 | 389 | 1 | 6.7 | -984.128851020648 |  |
| k = 1, carried | 7.865e-2 | 44 | 5 | 195 | 2164 | 178 | 20.7 | -984.126125999021 |  |
| k = 2, carried | 7.854e-2 | 45 | 5 | 195 | 2176 | 179 | 24.4 | -984.120066652187 | +0.00e0 |
| k = 2, extrapolated orbitals | 2.971e-3 | 43 | 4 | 147 | 1614 | 154 | 16.3 | -984.120066652179 | +8.19e-12 |
| k = 2, extrapolated orbitals and CI | 2.971e-3 | 18 | 4 | 147 | 1618 | 128 | 16.1 | -984.120066652183 | +4.55e-12 |


## Acceptance lines

```
acceptance: skew water SA(3)-CAS(4,4) / k = 2: ‖Cᵀ S₂ C − 1‖_max 4.441e-15 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / carried: |g| 4.127e-9 <= conv_tol_grad 1e-8: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / carried: |E_SA − E_SA(carried)| 0.000e0 <= 1e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / extrapolated orbitals: |g| 1.841e-9 <= conv_tol_grad 1e-8: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / extrapolated orbitals: |E_SA − E_SA(carried)| 4.263e-14 <= 1e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / extrapolated orbitals and CI: |g| 1.765e-9 <= conv_tol_grad 1e-8: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / extrapolated orbitals and CI: |E_SA − E_SA(carried)| 1.705e-13 <= 1e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2: ‖Cᵀ S₂ C − 1‖_max 5.684e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / carried: |g| 4.020e-9 <= conv_tol_grad 1e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / carried: |E_SA − E_SA(carried)| 0.000e0 <= 1e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / extrapolated orbitals: |g| 9.358e-8 <= conv_tol_grad 1e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / extrapolated orbitals: |E_SA − E_SA(carried)| 4.889e-12 <= 1e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / extrapolated orbitals and CI: |g| 8.905e-8 <= conv_tol_grad 1e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / extrapolated orbitals and CI: |E_SA − E_SA(carried)| 2.387e-12 <= 1e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2: ‖Cᵀ S₂ C − 1‖_max 1.410e-13 <= 1e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / carried: |g| 1.867e-8 <= conv_tol_grad 1e-7: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / carried: |E_SA − E_SA(carried)| 0.000e0 <= 1e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / extrapolated orbitals: |g| 9.925e-9 <= conv_tol_grad 1e-7: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / extrapolated orbitals: |E_SA − E_SA(carried)| 8.185e-12 <= 1e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / extrapolated orbitals and CI: |g| 1.014e-8 <= conv_tol_grad 1e-7: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / extrapolated orbitals and CI: |E_SA − E_SA(carried)| 4.547e-12 <= 1e-10: ok (not gated)
```

## What it says

- **Every start reaches one stationary point.** On water and decapentaene
  (gated), each start converges at `conv_tol_grad`. Its state-averaged
  energy is within 5e-12 hartree of the carried start's, against the
  1e-10 bar. L-RSB (not gated) agrees within 8e-12.
- **The extrapolated orbitals start 26 to 37 times closer.** The first ‖g‖
  falls from 1.28e-2 to 3.49e-4 on water, from 2.10e-2 to 5.65e-4 on
  decapentaene and from 7.85e-2 to 2.97e-3 on L-RSB. Each case then needs
  one or two fewer macro iterations: 4 → 3 on water, 5 → 3 on
  decapentaene and 5 → 4 on L-RSB.
- **On L-RSB that is 24.4 → 16.1 s at k = 2.** The J/K passes go 195 → 147
  and the response sigmas 2176 → 1618, a 25 % cut in both. The carried
  start's 24.4 s is above k = 1's 20.7 s for the same 5 macro
  iterations, with the same counts. This run does not explain that gap,
  so the counts are the comparison to carry.
- **The extrapolated CI cuts only the first CI.** The first macro
  iteration's Davidson iterations fall 43 → 18 on L-RSB and 58 → 27 on
  decapentaene. The macro iterations, the J/K passes and the response
  sigmas stay the same, about 0.2 s. The orbitals carry the whole of the
  gain.
- The CASSCF and its point were 23 s of the step's ledger (#4809). The
  extrapolated orbitals save one L-RSB macro iteration and 48 J/K passes,
  about 8 s at k = 2 here. Starting from two earlier points costs nothing
  the dynamics does not already hold: the last two steps' orbitals and
  CI, and S at the new geometry.
