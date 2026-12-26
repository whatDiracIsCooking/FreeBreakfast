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
