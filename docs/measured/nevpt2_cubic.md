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
