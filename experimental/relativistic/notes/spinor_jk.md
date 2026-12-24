# `spinor_jk`: the fitted J and K of a complex two-component density (#6165)

`src/spinor_jk.rs`: `jk(&Fit, d) -> (J, K)`, all three `2n × 2n` complex
(`faer::c64`), column-major, all alpha functions then all beta, over
`fb_host_scf::jk`'s real `coulomb` and `exchange`.

```text
J_st = δ_st Σ_R B_R tr[B_R (D_aa + D_bb)]
K_st = Σ_R B_R D_st B_R
F    = h + J − K,   E₂ = ½ Re tr[D (J − K)],   D = C f C†
```

- **`K`'s index order is `D`'s**: block `(s, t)` from block `(s, t)`,
  nothing transposed or conjugated. A build that transposed `D` would give
  `Kᵀ = K*`, Hermitian too, 17 to 21 % off in its largest element at the
  reference's densities.
- **The cost** is one `coulomb` and six `exchange`s (real and imaginary
  parts of the `aa`, `bb` and `ba` blocks; `K_ab = K_ba†`).
- **Only the lower triangle of `D` is read**, as `linalg::eigh_hermitian`
  does; both results are exactly Hermitian.

## The checks

Water and HBr in cc-pVDZ (cc-pVDZ-JKFIT) and HI in x2c-SVPall-2c (its acCD
set). The reference is PySCF's GHF `get_jk` under `density_fit`
(`reference/spinor_jk.py`) at a seeded random `D = C C†` of rank `n`.
Errors are of the largest element, or of the value for the last column.

| Case | n | naux | κ(P\|Q) | J | K | closed-shell pair | `⟨D₁, K[D₂]⟩ − ⟨D₂, K[D₁]⟩` |
|------|---|------|--------|---|---|-------------------|------------------------------|
| bar | | | | 1e-10 | 1e-10 | 1e-13 | 1e-12 |
| water | 24 | 116 | 2.4e6 | 3.1e-14 | 1.4e-13 | 0 | 1.6e-15 |
| HBr | 32 | 194 | 5.8e7 | 4.6e-15 | 3.4e-15 | 0 | 2.3e-15 |
| HI | 55 | 248 | 1.6e3 | 6.3e-15 | 4.2e-15 | 0 | 8.9e-15 |

The closed-shell pair is `host_scf::jk`'s at `D = 1 ⊗ D_sf / 2` (`J`, and
`K / 2` in each spin block), equal to the bit: a factor of 1/2 does not
round.

## Runs

The cloud container. `reference/spinor_jk.py` 1.0 s on two threads, a rerun
byte for byte the same. The test 35 s in debug on two threads, nearly all
of it the three fits, which the tests share; one `jk` call is 0.03 s or
less.
