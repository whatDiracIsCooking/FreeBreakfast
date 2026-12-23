# pvp_hessian — second nuclear derivatives of `⟨∂ₐμ|V|∂_bν⟩`, contracted (#5638)

## What was built

`src/pvp_hessian.rs`, two functions and a constant:

- `pvp_hessian(basis, charges, m) -> Vec<f64>`:
  `H_AB = Σ_μν M_μν ∂²(p·Vp)_μν / ∂R_A ∂R_B`, `3 n_atom × 3 n_atom`,
  `(3A + k, 3B + l)` at `(3A + k) 3 n_atom + 3B + l`, symmetric.
- `pvxp_hessian(basis, charges, [Option<&[f64]>; 3]) -> Vec<f64>`: the
  same for `Σ_c M^c ⊙ (pV×p)_c`, the triple in one pass (`None` for a
  component left out), as `pvxp_gradient`.
- `MAX_MOMENTUM` (8): a pair asks the Boys function for `la + lb + 4`,
  `(MAX_ORDER − 4) / 2`, asserted by each function's `#[debug_requires]`.

Arguments as `pvp_gradient`'s: any real `M` (only its symmetric part
reaches `p·Vp`, its antisymmetric part `pV×p`), one charge per atom moving
with it, the basis placed `primitive_normalized()`.

## The derivation

`G_ab(μ, ν) = Σ_C −Z_C ⟨∂_a μ|1/|r − C||∂_b ν⟩`, `p·Vp = Σ_a G_aa`,
`(pV×p)_x = G_yz − G_zy` and cyclic. Each term of nucleus `C` is
`I(A, B, C) = f(A − C, B − C)`, `A`, `B` the bra's and ket's centres.

**Centre derivatives.** Moving a centre is minus the function's
derivative, `∂/∂A_k μ = −∂_k μ`, so every second centre derivative has two
minus signs:

```text
∂²I/∂A_k∂A_l = ⟨∂_k∂_l∂_a μ|V|∂_b ν⟩
∂²I/∂A_k∂B_l = ⟨∂_k∂_a μ|V|∂_l∂_b ν⟩
∂²I/∂B_k∂B_l = ⟨∂_a μ|V|∂_k∂_l∂_b ν⟩
```

On one axis the bra carries up to three derivatives (the operator's and
two centres'), the ket up to three, at most four together. The `n`-th
derivative of `x^i e^(−αx²)` is a sum over powers `i − n, i − n + 2, …,
i + n`, built by applying `p x^(p−1) − 2α x^(p+1)` `n` times; so each
axis's Hermite expansion `E^(ij)_t` is run to `la + 3`, `lb + 3`, and read
off as the tables `T^(na, nb)_(ij)t = Σ c_i c_j E^(i+oi, j+oj)_t`. The
Cartesian pair is then `2π/p e^(−μ|A−B|²) Σ_tuv T_x T_y T_z R_tuv(p, P − C)`
with `R` to `t + u + v ≤ la + lb + 4`: two Hermite powers past
`pvp_gradient`'s.

**The contraction** (`experimental/one_electron_hessians`'
`potential_hessian`): per primitive pair, `M`'s shell block on the
Cartesian functions (the solid harmonics' nonzeros) is contracted with
the tables into 21 cubes `X_tuv`, one per distinct second derivative
(bra-bra `k ≤ l`: 6, bra-ket every `k, l`: 9, ket-ket `k ≤ l`: 6); each
nucleus then costs its `R_tuv` and up to 21 dot products, giving the
symmetric `6 × 6` `F` (bra rows 0..3, ket rows 3..6) of that term.

**The nucleus by translation.** `∂/∂C = −(∂/∂A + ∂/∂B)` on each term.
Writing `aa`, `ab`, `bb` for `F`'s blocks and `S = aa + ab + abᵀ + bb`:

| Centres | Moving coordinate | Blocks added |
|---------|-------------------|--------------|
| A, B, C three atoms | A, B, C | AA `aa`, BB `bb`, AB `ab`, AC `−(aa + ab)`, BC `−(abᵀ + bb)`, CC `S` (and transposes) |
| C on A's atom | `B − C` | BB `+bb`, BC `−bb`, CC `+bb` |
| C on B's atom | `A − C` | AA `+aa`, AC `−aa`, CC `+aa` |
| A, B on one atom, C apart | `A − C` | AA `+S`, AC `−S`, CC `+S` |
| one atom | none | skipped |

Each row is written in the coordinates that actually move, so no block is
a difference of larger ones (the one-centre S terms, ~1e6 times `H`, never
enter a cancellation), and each block's rows sum to zero over the atoms:
the translation sum rule term by term. Every block lands at `(x, y)` and
`(y, x)`, so `H = Hᵀ` by construction; the test still checks both, which
guard the scatter.

## The bar and the errors

`tests/pvp_hessian.rs`, water and H2S in uncontracted cc-pVDZ, seeded
(ChaCha8, seed 5638) random `M` in `[−1, 1)`, symmetric for `p·Vp`, three
antisymmetric for `pV×p`. Each column `3A + k` against
`D = (4 D(h) − D(2h)) / 3`, `D(h) = (g(+h) − g(−h)) / 2h`, `g` the
gradient (`pvp_gradient`, `pvxp_gradient` with the same triple) at the
geometry with atom `A`'s `k` moved, `h = 1e-3` bohr. Relative to each
Hessian's largest element:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| vs the difference | 1e-7 | 5.8e-8 (H2S, `p·Vp`); water `p·Vp` 1.2e-9, `pV×p` 4.3e-12 (water), 1.4e-11 (H2S) |
| `H = Hᵀ` | 1e-10 | 3.4e-16 (H2S, `pV×p`) |
| `Σ_B H_AB = 0` | 1e-10 | 6.8e-16 (water, `p·Vp`) |

`max |H|`: water 9.35e3 (`p·Vp`), 2.18e2 (`pV×p`); H2S 3.54e4, 2.51e2.

**The two parts of the bar.** Truncation: one Richardson level leaves
`−h⁴ g⁽⁵⁾ / 30`. Rounding: an error `ε` in each gradient reaches `D` as at
most `(4/3 · 2/2h + 1/3 · 2/4h) ε = 1.5 ε / h`. The test measures `ε` as
the change of the gradient under a rigid translation of the molecule
(`(0.31, −0.17, 0.23)` bohr; zero in exact arithmetic) and prints
`1.5 ε / h` of `max |H|`:

| Case | `ε` (abs.) | `1.5 ε / h` of `max |H|` | seen |
|------|-----------|-------------------------|------|
| water `p·Vp` | 4.4e-8 | 7.0e-9 | 1.2e-9 |
| water `pV×p` | 4.1e-12 | 2.8e-11 | 4.3e-12 |
| H2S `p·Vp` | 3.6e-7 | 1.5e-8 | 5.8e-8 |
| H2S `pV×p` | 1.6e-11 | 9.6e-11 | 1.4e-11 |

The truncation part was read off two diagnostic runs at other steps (not
the acceptance run, which is the one at `h = 1e-3` above): `pV×p` on
water went 4.3e-12 → 5.9e-11 from `h = 1e-3` to `2e-3` (×14, the `h⁴`
×16), so truncation-limited there, ~4e-12 at `1e-3`. `p·Vp` on H2S went
5.8e-8 at `1e-3`, 4.2e-9 at `2e-3` and 1.5e-8 at `5e-4`: not monotone in
`h`, so rounding-limited, and its truncation at `1e-3` is below
`4.2e-9 / 16 ≈ 3e-10`. Its 5.8e-8 is the gradient's rounding over `h`,
about four times the one translation sample's `1.5e-8`: the gradient's
rounding there is ~1.4e-6 absolute (5.8e-8 × 3.54e4 × `h` / 1.5), from
`pvp_gradient`'s sums
(S's tightest primitives, `p·Vp` elements up to 1.9e9,
`notes/pvp_gradient.md`), not from this module. The bar holds, with a
margin of 1.7 on H2S `p·Vp`; a tighter check of that case would need a
quieter reference than the plain gradient (the moving terms alone, as
`tests/pvp_gradient.rs` contracts them), named below as an idea.

## Runs

On the cloud container (4 cores, no GPU), debug, `-j 2`,
`RAYON_NUM_THREADS=2`:

- `cargo test --locked --test pvp_hessian`: 8.7 s for the one test. The
  two analytic Hessians take 0.39 s (water) and 0.63 s (H2S); each case's
  difference is `3 n_atom × 4` geometries, two gradients each, plus the
  translation probe: water 3.2 s, H2S 5.5 s the whole case (the bar was 10
  minutes).
- No Python: the check is the crate's own gradient.

## Decisions

- **The Boys function** is `src/pvp/boys.rs` compiled a third time, by
  `#[path = "pvp"]` with `#[allow(clippy::duplicate_mod)]`, as
  `pvp_gradient` does: `pvp`'s `mod boys` is private and `pvp.rs` is
  another issue's (#5636) in this round. The Hermite expansion, the
  Hermite Coulomb recursion and `cartesian_weights` are copied from
  `pvp_gradient`, private there; `derivative` generalises its table of
  first and second derivatives to any order by recursion.
- **The API** mirrors `pvp_gradient`'s: two functions by operator, the
  Hessian as a dense row-major `3 n_atom` square (symmetric, so either
  order).
- **Symmetry and the sum rule are by construction**, the nucleus's
  blocks written in the moving coordinates (the table above), and the
  test's 1e-10 bars are what guard the scatter.
- **Only uncontracted cc-pVDZ** is checked, as the issue's acceptance
  names; the contracted basis is the same code over another `BasisSet`.

## Ideas, not done

- A quieter reference for H2S `p·Vp`: difference only the gradient's
  terms holding the moved atom (needs a per-nucleus or masked
  `pvp_gradient`), which would take the check from rounding-limited
  (5.8e-8) towards the truncation's ~3e-10.
