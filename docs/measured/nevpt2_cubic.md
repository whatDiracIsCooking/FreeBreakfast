# The NEVPT2 cubic: what was measured

The measurements of [`nevpt2_cubic.md`](../nevpt2_cubic.md),
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold").

## SC's near-null perturbers at the unequal-weight QD point

The skew H₂CO SA-3 point of the cubic harness (weights (0.5, 0.3, 0.2),
state P = 2), SC, along the harness's seed 56074 at the displaced point
R = 2⁻¹² d, scanned over s from −3e-4 to +3e-4 bohr at 1e-5, on a
GH200, 2026-12-24 (#6096).

- The deepest core's Si function is near-null in every root: N = 7.35e-8,
  4.09e-8 and 3.03e-7, N″ = 7.12, 4.75 and 2.20, so w = 1.44e-4,
  1.31e-4 and 5.2e-4 bohr. Every other core's N″/N is at least 400
  times smaller.
- Its amplitude c ≈ −0.0475 has c″ up to −6.1e4 at s ≈ +5e-5; its
  transition norms T̄ are smooth (T̄″ constant to four digits).
- E_corr″ carries a bump of A ≈ 8e-4, about 3e-4 bohr wide, all of it in
  Σ_{I≠J} W_IJ C_IJ and nearly all in Si's couplings; every state's own
  class energy is smooth, and PC's E_corr″ is a smooth ramp.
- The five-point difference of L along the seed misses L_x by 5.6e-8,
  2.7e-8 and 1.3e-8 hartree at t = 2⁻¹¹, 2⁻¹² and 2⁻¹³, the stencil
  across the feature; at 2⁻¹⁴, 2t = 1.22e-4 is under the least w and the
  term is 3e-10 hartree, 3e-8 of the largest term.
- Not the cause: the 1e-14 cut (25614 kept at every point, the bump
  unchanged at 1e-10), the smallest |Δ + H/N| (0.370), the one-function η
  (⟨Y,Y⟩ = 4.0), and the canonical orbitals (the least core gap 6.65e-3,
  virtual 3.84e-3, both linear across the scan).
- Along seed 56071, #5986's other direction, SC's E_corr difference
  misses its share by 2.8e-8, 9.7e-9, 2.1e-9 and 2.9e-10 hartree at
  t = 2⁻¹¹, 2⁻¹², 2⁻¹⁴ and 2⁻¹⁵: its w is under 2t = 1.22e-4 at 2⁻¹⁴,
  and the check takes 2⁻¹⁵ (1.3e-8 of the term's largest share).

## The SC-QD cubic at unequal weights, by step

`examples/qd_nevpt2_cubic.toml` (skew H₂CO, cc-pVDZ / cc-pVDZ-JKFIT,
CAS(4,3) at (0.5, 0.3, 0.2), state 2), the debug binary on an RTX 3080,
2026-12-26 (#5251), one run, 815.9 s of execute. The steps not named take
under 0.5 s each.

| Step | Seconds |
|---|---|
| `nevpt2_cubic_response` | 738.4 |
| `nevpt2_hessian_response` | 48.4 |
| `df_hessian` | 15.8 |
| `df_cubic` | 7.6 |
| `nevpt2_eigenvector_response` | 1.9 |
| `nevpt2_cubic_skeleton` | 1.5 |
| `nevpt2_hessian_skeleton` | 1.2 |

- 718.3 s of the response are `qd_body`'s parts and 14.2 s its Hessian
  product: the shifted kets are 149.8 s, the second pairs 133.7 s, the
  derivative J/K 64.8 s and the rotated 55.7 s, the second kets 57.7 s and
  the shifted pairs 49.1 s.
- The total misses the directional reference by 5.7e-9 and 1.9e-8 on its
  two rows, bars 5.2e-5 and 5.0e-5; without `term_eigen` by 14.9 bars.
- `df_cubic`'s k = 3 is off the harness's `qd_unequal_skeleton_relaxed_sc`
  rows by 8.4e-7 and 1.4e-6, bars 3.9e-5 and 5.5e-5. `qd_response` with
  those rows in its place misses by the same (8.2e-7 and 1.4e-6, #7168),
  so that miss is the rows' own difference error.

The run again with the product's step at an eighth of the smallest
‖x‖ / ‖ẋ‖, not a 64th (2026-12-26, #7181, 809.7 s for the case):

| | a 64th | an eighth |
|---|---|---|
| The sum over the atoms, hartree/bohr³ | 3.06e-8 | 3.62e-9 |
| The total's miss, row 0 | 5.7e-9 | 4.4e-9 |
| row 1 | 1.9e-8 | 1.8e-8 |

- The two totals differ by at most 2.19e-8, on a largest element of 3.75.
  That is inside the wider step's rounding bound and says nothing else:
  the kept perturber of least norm, N = 5.7e-8, is known to 2.0e-9 of
  itself, `product`'s largest element is 1.73e3, and `sc_hvp`'s bound
  multiplies their product, 3.5e-6, by 97 to 180 at a 64th and by 35 to 39
  at an eighth.
- So no total is committed: the bar that bound gives at an eighth, 1.2e-4,
  is wider than the directional check's 5.2e-5.

## The SC-QD cubic at equal weights, by step

`examples/qd_nevpt2_equal_cubic.toml`, the same molecule, sets and state
at equal weights, the debug binary on an RTX 3080, 2026-12-26 (#5252), one
run, 864.1 s of execute. The steps not named take under 0.4 s each.

| Step | Seconds |
|---|---|
| `nevpt2_cubic_response` | 787.4 |
| `nevpt2_hessian_response` | 46.2 |
| `df_hessian` | 16.1 |
| `df_cubic` | 8.8 |
| `nevpt2_eigenvector_response` | 2.0 |
| `nevpt2_cubic_skeleton` | 1.4 |
| `nevpt2_hessian_skeleton` | 1.2 |
| `casscf_hessian_response` | 0.5 |

- The total misses the directional reference by 3.4e-7 and 4.3e-8 on its
  two rows, bars 2.2e-4 and 2.1e-4. Without ζ's third share it misses by
  57.0 and 44.7 bars, without ζ^A's term by 20.9 and 3.8, without
  `term_eigen` by 6.8 and 11.9.
- max |ζ^A| is 0.299, the harness's.
- `df_cubic`'s k = 3 without ζ in its density misses
  `qd_equal_skeleton_relaxed_sc` by 100 to 664 bars; with it, by at most
  0.52 of one.
- **The sum over the atoms is 2.4e-6 hartree/bohr³, over the 1e-7 the
  unequal point meets** (3.1e-8). An earlier run at the same inputs gave
  4.0e-6, and one at a response tolerance of 3e-12, not 1e-10, 3.0e-6. The
  total itself moves by up to 3.3e-6 between them, so no total is
  committed.
- **It is round-off of the SC product's seven-point stencil**, in 𝔞^C's ẏ.
  A translation's twelve products sum to 3.7e-6 there, where the product
  along their summed tangent is 1.4e-9: no term is missing. The sum is
  3.3e-5 at a sixteenth of `line_step`'s step, 4.4e-6 at the step itself
  in the same run and 7.0e-7 at four times it, as round-off falls and
  truncation would not. Nearly all of it is in the state's own block, W_22.
- Neither the CP residual nor κ_oo carries it: at the tighter tolerance
  the residual falls 35 times and the sum by a quarter, and κ_oo's own
  sum is 8e-11, under the unequal point's 2.2e-10. Which perturber does
  is not shown.
- **At a step of an eighth of the smallest ‖x‖ / ‖ẋ‖, not a 64th**
  (2026-12-26, #7181, 862.1 s of execute), the sum is 5.5e-7, 4.4 times
  less and still over 1e-7. `sc_hvp`'s bound falls by 2.7 to 4.7 between
  the two. The total misses by 1.0e-7 and 5.0e-8.
- That is the residual left, and it stays printed. A step of half the
  ratio gives 𝔞^C's sum 5 times less again, but its outer rungs can take a
  group through zero, and at the unequal weights it gives 3 times more.
  Arithmetic past double precision in the product would do it, which is not
  worth it: the total misses its reference by under a thousandth of its
  bar.

## The SC-QD cubic of a doublet

State 2 of the skew water cation's SA-3 of doublets at equal weights,
STO-3G / cc-pVDZ-JKFIT, CAS(5,4), over the six in-plane coordinates, the
debug test binary on an RTX 3080, 2026-12-26 (#5256), one run: 272.0 s for
the chain.

- The total misses the directional reference by 2.1e-8 and 1.2e-8 on its
  two rows, bars 1.1e-4 and 1.2e-4.
- The sum over the atoms is 7.0e-9 hartree/bohr³, under the 1e-7 that the
  equal-weight H₂CO point exceeds. The harness's narrowest near-null width
  w along its triples is 1.1e-2 bohr here and 2.7e-3 there.
- max |ζ^A| is 0.253, and the CP residual 5.6e-11.

The cation's three cubics before and after the product's step went from a
64th to an eighth of the smallest ‖x‖ / ‖ẋ‖ (2026-12-26, #7181), one run
each; one root's are SC's and PC's at its own point:

| | Sum over the atoms, a 64th | an eighth | The total moves by |
|---|---|---|---|
| One root, SC | 3.3e-7 | 1.6e-8 | 4.6e-7 |
| One root, PC | 1.1e-7 | 9.3e-9 | 1.4e-7 |
| The QD state, SC | 5.9e-9 | 6.6e-10 | 2.8e-9 |

## The PC-QD cubic, by step

`examples/qd_nevpt2_pc_cubic.toml` and `examples/qd_nevpt2_pc_equal_cubic.toml`,
the SC examples' twins at `pc_floor` 1e-10, the debug binary on an RTX 3080,
2026-12-26 (#5253), one run each on a box three other builds shared. The
steps not named take under 0.5 s each.

| Step | Unequal, s | Equal, s |
|---|---|---|
| `nevpt2_cubic_response` | 1731.4 | 1779.2 |
| `nevpt2_hessian_response` | 138.4 | 138.4 |
| `df_hessian` | 16.2 | 16.2 |
| `df_cubic` | 7.7 | 8.0 |
| `nevpt2_eigenvector_response` | 1.6 | 1.7 |
| `nevpt2_cubic_skeleton` | 1.4 | 1.4 |
| `nevpt2_hessian_skeleton` | 1.2 | 1.3 |
| The execute | 1898.8 | 1947.3 |

- At the unequal weights the total misses the directional reference by
  1.8e-10 and 1.0e-8 on its two rows, bars 4.6e-4 and 4.4e-4, the
  reference's own error nearly all of them. `term_eigen` is 4.2e-5 and
  8.9e-4 there, 0.09 and 2.0 of those bars, so the total cannot show its
  absence; its own check, bar 1.1e-6, misses by 834 bars without it.
- At the equal ones it misses by 7.7e-10 and 1.8e-10, bars 5.6e-5 and
  5.4e-5. Without ζ's third share it misses by 380 and 303 bars, without
  ζ^A's term by 126 and 30, without `term_eigen` by 74 and 98. max |ζ^A| is
  0.615, the harness's.
- PC's allowance at the unequal weights, over the largest element 2.54:
  ε / kept 3.0e-8 at the least kept 7.5e-9 (ket 1's Srs), the η term
  1.3e-10; at the equal ones, over 3.36, 3.5e-9 at 6.4e-8 and 5.4e-11.
- The refusals' margins: kept 7.5e-9 and 6.4e-8 over 1e-10, t* 198 and
  209 bohr over 1e-3.
- **The sum over the atoms is 1.8e-7 hartree/bohr³ at the unequal
  weights**, over the 1e-7 the SC twin meets there, and 8.2e-9 at the equal
  ones, where SC's is 2.4e-6. Why PC's is the larger at the unequal ones is
  not shown. Both runs took the product's step at a 64th of the smallest
  ‖x‖ / ‖ẋ‖, which is now an eighth (#7181); neither is run again, so the
  unequal one's sum stays printed. No total is committed at either: ε / kept
  is past the 1e-9 it would be held to.
- At C2v formaldehyde (STO-3G / cc-pVDZ-JKFIT, CAS(4,3), two roots at
  (0.6, 0.4), state 0) the cubic runs in 292 s, no product line's own lift
  refusing it, its sum over the atoms 1.9e-9.

## The SC-QD cubic at dynamic weights, by step

`examples/qd_nevpt2_dw_cubic.toml`, the same molecule, sets and state at
β = 3 (converged weights 0.489, 0.406, 0.106), the debug binary on an RTX
3080, 2026-12-26 (#5254), one run, 1015.2 s of execute, other builds
on the box. The steps not named take under 0.4 s each.

| Step | Seconds |
|---|---|
| `nevpt2_cubic_response` | 732.1 |
| `casscf_cubic_roots` | 197.3 |
| `nevpt2_hessian_response` | 54.8 |
| `df_hessian` | 17.2 |
| `df_cubic` | 7.8 |
| `nevpt2_eigenvector_response` | 2.0 |
| `nevpt2_cubic_skeleton` | 1.4 |
| `nevpt2_hessian_skeleton` | 1.2 |
| `casscf_hessian_response` | 0.5 |

- The total misses the directional reference by 4.2e-8, 5.4e-8 and 5.5e-8
  on its three rows, bars 9.9e-5, 9.6e-5 and 1.1e-5. Without `term_eigen`
  it misses by 7.4, 10.3 and 1048 bars; without the W‴ term the third row,
  the one that sees it, misses by 202.
- The sum over the atoms is 2.6e-9 hartree/bohr³, under 1e-7.
- max |μ^A| is 0.306, max |Θ^A| 0.881 and max |z^c,A| 0.312; the
  divisions' rates φ 0.176, χ 0.294 and θ 0.253.

With the weights' derivatives at zero (the control, 1015.4 s) against the
fixed-weight cubic at the control's converged weights, started from its
CASSCF (802.1 s), in the test binary the same day:

| | Largest element | Difference |
|---|---|---|
| The total | 3.98 | 1.035e-8 |
| `multiplier_zc` | 37.3 | 7.9e-9 |
| E_ρ's three, `z_terms`, `multiplier_z`, `term_eigen` | 60.6 | 9.0e-10 |
| `product`, `rotation`, `skeleton_second` | 3.7e3 | 2.1e-7 |

- The dynamic-only terms, `dynamic_cross` and `dynamic_third`, are zero.
- **The total's difference is over the 1e-8 the bar first was**, by 3.5 %,
  a number with no derivation. The bar is now the two runs' summed
  `residual_estimate`, 3.34e-8 and 1.43e-8, so 4.77e-8: each is the page's
  estimate, not a bound, of one solve's error ([`nevpt2_cubic.md`](../nevpt2_cubic.md),
  "The residuals"), and two solves differ by at most the sum of theirs.
- The difference is largest in the large terms the two runs share, which
  cancel in the total, not in those the dynamic path forms itself.

## The PC-QD cubic at dynamic weights, by step

`examples/qd_nevpt2_pc_dw_cubic.toml`, the section above's SC twin at
`pc_floor` 1e-10 (β = 3, the same converged weights), the debug binary on an
RTX 3080, 2026-12-29 (#5258), one run in the test binary, 2095.3 s of
execute, other builds on the box. The steps not named take under 0.5 s
each.

| Step | Seconds |
|---|---|
| `nevpt2_cubic_response` | 1706.5 |
| `casscf_cubic_roots` | 189.5 |
| `nevpt2_hessian_response` | 169.7 |
| `df_hessian` | 17.3 |
| `df_cubic` | 7.1 |
| `nevpt2_eigenvector_response` | 1.6 |
| `nevpt2_cubic_skeleton` | 1.4 |
| `nevpt2_hessian_skeleton` | 1.1 |
| `casscf_hessian_response` | 0.5 |

- The total misses the directional reference by 3.2e-9, 1.5e-8 and 7.4e-9
  on its three rows, bars 8.1e-4, 7.9e-4 and 8.8e-5. Without `term_eigen`
  it misses by 2.3, 1.2 and 322 bars; without the W‴ term the third row
  misses by 25.9.
- PC's allowance over the largest element 2.67: ε / kept 5.2e-8 at the
  least kept 4.2e-9 (ket 1's), the η term 1.7e-10. The refusals' margins:
  kept 4.2e-9 over 1e-10, t* 159 bohr over 1e-3.
- max |μ^A| is 0.225, max |Θ^A| 0.975 and max |z^c,A| 0.346; the
  divisions' rates φ 0.194, χ 0.420 and θ 0.253.
- **The sum over the atoms is 1.3e-7 hartree/bohr³**, over the 1e-7 the SC
  twin meets, so the case prints it and does not hold it, as the
  fixed-weight twin's. `product` leaves 1.4e-7 of its largest 961 and
  `skeleton_second` 8.0e-8 of 3.4e3, the two stencilled terms; `rotation`
  leaves 2.1e-9 and every other term under 5e-10, `dynamic_cross` and
  `dynamic_third` 1.2e-11 at most. Why the two terms' round-off is the
  larger under PC is not shown.

## Every example on one card

2026-12-29 (#5259), one run of each NEVPT2 cubic example with the CUDA
release `fbf` binary on one RTX 3080 (sm_86, 10 GB), each
under the card's lock with no other process on the card, other builds
on the box during some. The binary is 8de869ffb's but for the last column, the
dynamically weighted PC-QD example, which is 9927e55ca's, the commit that
built it. The examples ran as committed there, in a copy of `examples/`:
`[resources]` and `[eri]` at their defaults (`devices = [0]`,
`mem_per_gpu` unset), `sync_stages` off, `[cubic] terms = true`. The
times are each step's `run` from `timing.json` and are held to no bar.
The one-root columns are `nevpt2_cubic.toml` and `nevpt2_pc_cubic.toml`
(skew water, 6-31G, CAS(4,4), 3 atoms); the QD ones the sections above's
skew H₂CO (cc-pVDZ, CAS(4,3), three roots, state 2, 4 atoms):
`qd_nevpt2_cubic.toml`, `qd_nevpt2_equal_cubic.toml`,
`qd_nevpt2_dw_cubic.toml` and their `pc` twins. Every example fits the
card.

| Step, s | One root, SC | One root, PC | SC-QD, unequal | SC-QD, equal | SC-QD, dynamic | PC-QD, unequal | PC-QD, equal | PC-QD, dynamic |
|---|---|---|---|---|---|---|---|---|
| `nevpt2_cubic_response` | 80.1 | 91.1 | 616.0 | 653.9 | 604.4 | 1562.1 | 1598.9 | 1548.3 |
| `casscf_cubic_roots` | — | — | — | — | 183.1 | — | — | 182.4 |
| `nevpt2_hessian_response` | 1.4 | 1.7 | 33.7 | 35.1 | 41.5 | 124.4 | 124.7 | 155.8 |
| `df_hessian` | 0.1 | 0.1 | 15.4 | 16.3 | 17.0 | 15.3 | 15.3 | 16.4 |
| `df_cubic` | 1.4 | 1.4 | 6.8 | 7.0 | 6.3 | 6.7 | 7.0 | 6.4 |
| `nevpt2_eigenvector_response` | — | — | 1.2 | 1.2 | 1.2 | 1.0 | 1.0 | 1.1 |
| `nevpt2_cubic_skeleton` | 0.1 | 0.1 | 0.9 | 0.9 | 0.8 | 0.9 | 0.9 | 0.9 |
| `nevpt2_hessian_skeleton` | 0.0 | 0.0 | 1.1 | 1.0 | 1.0 | 1.1 | 1.1 | 1.1 |
| `casscf_hessian_response` | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 |
| The execute | 84.0 | 95.2 | 675.8 | 716.2 | 856.2 | 1712.4 | 1749.8 | 1913.2 |

Every other step takes under 0.3 s. `nevpt2_cubic_response` by its
scopes, the last four rows those under `parts`:

| `nevpt2_cubic_response`, s | One root, SC | One root, PC | SC-QD, unequal | SC-QD, equal | SC-QD, dynamic | PC-QD, unequal | PC-QD, equal | PC-QD, dynamic |
|---|---|---|---|---|---|---|---|---|
| `product`, the Hessian's along each t_A | 1.0 | 1.3 | 8.0 | 8.4 | 8.0 | 24.4 | 24.2 | 24.5 |
| `solve` | 0.3 | 0.3 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| `parts` | 78.6 | 89.5 | 607.0 | 644.4 | 595.1 | 1536.6 | 1573.7 | 1522.5 |
| The class walks' scopes: the product's lines | 36.4 | 1.0 | 355.8 | 349.2 | 345.3 | 1287.1 | 1281.5 | 1271.1 |
| Their share of the step | 45 % | 1 % | 58 % | 53 % | 57 % | 82 % | 80 % | 82 % |
| The CASSCF side's and k = 2's scopes | 24.0 | 24.2 | 216.1 | 255.3 | 214.0 | 213.2 | 251.0 | 214.7 |
| In no scope | 18.3 | 64.3 | 35.1 | 39.9 | 35.7 | 36.3 | 41.2 | 36.8 |

- **The product's lines have no scope of their own.** Their row is the
  sum of the scopes the class walks open under `parts`, which but for
  one base pass only N‴'s lines run there, so it is a lower bound: the
  lines' builders and pairings are in no scope. One root's PC walks open
  none, so its 1 % is no measure; its lines are at most `parts` less the
  CASSCF side's scopes, 65.3 s, 72 % of the step, where SC's are at most
  54.6 s, 68 %.
- **SC-QD's lines** at the unequal weights: `ket shifted` 115.4 s (864
  calls), `pair second` 105.5 s (864), `ket second` 45.3 s (432), `pair
  shifted` 38.1 s (864), `qd walk backwards` 13.9 s (1,152), the
  reads 22.7 s. One root's
  SC: `rung walk` 30.1 s (17,010).
- **PC-QD's lines** are 3.6 times SC-QD's: `ket second` 892.0 s and `ket
  product` 358.6 s at the unequal weights, the bars' second tangent and
  their first; the passes, `qd walk backwards`, are 23.7 s.
- **The CASSCF side** is the same under SC and PC: `jk derivative`
  64.1 s (492 calls), `rotated jk derivative` 55.8 s (156), `cross terms`
  23.6 s, `explicit pass` 19.0 s, `r gauge` 15.9 s at the unequal weights.
  At equal weights these scopes take 39 s more.
- **Dynamic weights** add `casscf_cubic_roots`, 183 s, 174 s of it the
  three roots' `response`, and leave `nevpt2_cubic_response` where it was.
- The debug binary's 815.9 s, 864.1 s and 1015.2 s of execute above
  (SC-QD) are 675.8 s, 716.2 s and 856.2 s here, and PC-QD's 1898.8 s,
  1947.3 s and 2095.3 s are 1712.4 s, 1749.8 s and 1913.2 s: the time is
  the card's and its syncs' (`parts` is blocked 372 s of 607 s at the
  SC-QD unequal weights), not the host's.

The peak against each step's `mem_budget`. The charge is `budget.txt`'s
`total` on device 0 and a step's scratch its line of `scratch device 0`;
the peak is the process's `used_memory` from `nvidia-smi`, sampled every
100 ms, and the host peak the child's `ru_maxrss`:

| MiB | One root, SC | One root, PC | SC-QD, unequal | SC-QD, equal | SC-QD, dynamic | PC-QD, unequal | PC-QD, equal | PC-QD, dynamic |
|---|---|---|---|---|---|---|---|---|
| The budget's device charge, `total` | 189 | 195 | 1188 | 1219 | 1188 | 1188 | 1219 | 1188 |
| `nevpt2_cubic_response`'s scratch, the packed peak | 60 | 65 | 1055 | 1075 | 1055 | 1055 | 1075 | 1055 |
| `casscf_cubic_roots`'s scratch | — | — | — | — | 556 | — | — | 556 |
| `nevpt2_hessian_response`'s scratch | 12 | 14 | 130 | 130 | 130 | 136 | 136 | 136 |
| `df_cubic`'s scratch | 12 | 12 | 92 | 92 | 92 | 92 | 92 | 92 |
| `nevpt2_cubic_skeleton`'s scratch | 5 | 5 | 45 | 45 | 45 | 45 | 45 | 45 |
| `df_hessian`'s scratch | 3 | 3 | 18 | 18 | 18 | 18 | 18 | 18 |
| The process's peak on the card | 1482 | 1488 | 2936 | 2962 | 2936 | 2938 | 2964 | 2940 |
| Host charge, pinned + heap | 9 | 10 | 144 | 146 | 208 | 146 | 148 | 211 |
| Host resident set, its peak | 529 | 533 | 686 | 687 | 752 | 687 | 689 | 754 |

- `nevpt2_cubic_response`'s scratch is the packed scratch of every run,
  and the charge is it plus the 128 MiB BLAS workspace and the outputs.
- The peak is 1.3 GiB over the charge at one root and 1.7 GiB at a QD
  state: the context, the handles and the derivative kernels' stack,
  which [`memory.md`](../memory.md), "Caps and margins", leaves to the
  device margin. The largest peak, 2964 MiB, is 29 % of the card.

The sum over the atoms on each index, `cubic.json`'s `sum_rule`, in
hartree/bohr³, each run at the product's step of an eighth (#7181):

| | One root, SC | One root, PC | SC-QD, unequal | SC-QD, equal | SC-QD, dynamic | PC-QD, unequal | PC-QD, equal | PC-QD, dynamic |
|---|---|---|---|---|---|---|---|---|
| The sum | 1.1e-11 | 1.1e-11 | 4.6e-9 | 3.4e-7 | 4.5e-9 | 4.9e-8 | 1.3e-9 | 1.1e-7 |
| The largest element | 0.144 | 0.144 | 3.75 | 3.40 | 4.00 | 2.54 | 3.36 | 2.67 |

- **Three sums are a known residual with no derived bar**, printed and
  not held: SC-QD's at equal weights, 3.4e-7 here and 5.5e-7 in the debug
  binary above; PC-QD's at dynamic weights, 1.1e-7 here and 1.3e-7 in the
  debug test binary; and PC-QD's at unequal weights, 1.8e-7 in the debug
  binary at a 64th and 4.9e-8 here at an eighth, the first run of it at
  that step. The first two are round-off of the stencilled terms (above),
  which the build profile moves by as much as its size, so 4.9e-8 does
  not show the unequal PC-QD sum held under 1e-7.
- No QD cubic has run under HIP.

## The converged point's share

Skew H₃⁺ (`nevpt2_hessian_light/h3p_skew_631g_sa2.toml`: 6-31G /
cc-pVDZ-JKFIT, CAS(2,2)) at three fixed weights, SC, the debug binary on a
GH200, 2026-12-31 (#7747), one run each, about 90 s a chain. No run of this
table has a dynamic weight. Each total against the same point's at the smallest
‖g‖; "solves" is `residual_estimate` with the solves' share alone at
‖A⁻¹‖ = 20, "whole" the estimate of [`nevpt2_cubic.md`](../nevpt2_cubic.md),
"The residuals", at the 1/ρ measured where it is given and at 20
elsewhere, computed from the looser run's own numbers.

| Weights, state | 1/ρ | ‖g‖ | τ | Largest difference | Solves | Whole |
|---|---:|---:|---:|---:|---:|---:|
| 0.964, 0.0354, 6.4e-4; 2 | 40.7 | 8.9e-14, the same start again | 9e-12 | 1.2e-9 | 5.9e-9 | 1.6e-8 |
| | | 8.8e-14 | 4.7e-9 | 2.7e-7 | 3.0e-6 | 6.1e-6 |
| | | 3.4e-10 | 1.7e-11 | 1.8e-6 | 2.3e-7 | 3.5e-6 |
| | | 3.2e-8 | 8.8e-12 | 6.2e-5 | 2.0e-5 | 3.3e-4 |
| the same; 0 | 40.7 | 3.4e-10 | 4.5e-11 | 1.3e-9 | 9.1e-9 | 3.5e-8 |
| 0.5, 0.3, 0.2; 2 | | 1.1e-9 | 1.4e-14 | 1.9e-6 | 4.2e-7 | 4.5e-6 |

- The difference follows ‖g‖, not τ: at ‖g‖ 8.8e-14 a τ five hundred times
  looser stays eleven times under the solves' share.
- It is between 1.9e3 and 5.3e3 times ‖g‖ over the first weights' runs at
  state 2, whichever way g points, and 3.7 times at state 0.
- The weight is not it: at a least weight of 0.2 the solves' share is
  short by 4.5 times too.
- In the first weights' Hessians the same ‖g‖ of 3.4e-10 shows 6.3e-8.
- The identity at W′ = W″ = W‴ = 0 at the first weights, β = 3's converged
  ones, the control at ‖g‖ 6.4e-11 and the fixed run at 1.3e-12: the total
  2.2e-7 apart on 21.9, `multiplier_z` 1.0e-7 and `multiplier_zc` 5.2e-8,
  the other terms the dynamic path forms under 6.2e-9; the two solves'
  shares sum to 5.1e-8, the two estimates to 7.0e-7.

At dynamic weights, β = 3, on the same card and day (#7772), one run each
from the SCF: the default `conv_tol_grad` against 1e-11, whose ‖g‖ is
under 1e-11. "Held" is ‖Σ_r (w_r(E) − w_r) g_r‖, "without" S at ‖g‖
alone.

| Roots, state; span | 1/ρ | ‖g‖ | Held | Largest difference, of | Without | Whole |
|---|---:|---:|---:|---:|---:|---:|
| 2, 1; Cartesians | 40.1 | 2.5e-10 | 2.7e-9 | 1.4e-6, 4.6 | 2.8e-7 | 3.3e-6 |
| 2, 1; two Cartesians | 40.1 | 2.5e-10 | 2.7e-9 | 1.2e-6, 1.4 | 1.3e-7 | 1.5e-6 |
| 3, 2; Cartesians | 41.0 | 3.6e-10 | 3.9e-9 | **1.43e-4**, 69 | 1.2e-5 | 1.39e-4 |

- The default run's held weights are 5.4e-9 off the energies' own at two
  roots, those of the 1e-11 run 1.5e-10.
- Over a span of two Cartesians max\|E\| is the span's, and the whole
  estimate is 1.3 times the difference.
- At three roots, the least weight 6.4e-4, the whole estimate is 3 % short,
  and the two runs' sum, 1.41e-4, 1 %: S is an estimate, not a bound.
