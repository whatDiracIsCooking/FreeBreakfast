# dlu_hessian — the DLU core Hamiltonian's nuclear Hessian, no response (#5647)

`src/dlu_hessian.rs` is the second nuclear derivative of `E = Σ D_μν h_μν`
for `dlu`'s `Decoupling::Dlu` (`notes/dlu.md`), over the contracted
functions. As in `notes/dlu_gradient.md`, with `D_u = P D Pᵀ` and
`G = R D_u Rᵀ`,

```
E = Σ G ⊙ V + Σ (X G + G Xᵀ − X G Xᵀ) ⊙ T + Σ (X G Xᵀ / 4c²) ⊙ W
```

and every weight is a constant of the geometry, so

```
∂²E = Σ G ⊙ ∂²V + Σ (X G + G Xᵀ − X G Xᵀ) ⊙ ∂²T + Σ (X G Xᵀ / 4c²) ⊙ ∂²W
```

three contractions of second-derivative integrals over the uncontracted
basis and nothing else: no response, no eigenproblem, `S` does not enter.

**The weights do not depend on the geometry (verified).** In `dlu_parts`
each element's `X` and `R` come from `atomic::atomic_x2c(z, shells, c, ..)`,
the element's own uncontracted shells and nucleus alone, expanded into
its AO block (`AtomBlock`); `Decoupling::Dlu`'s `R` is the block-diagonal
of those blocks, so its renormalization uses only atomic blocks, never the
molecule's `S` or `S̃`. The contraction `P` (`x2c::uncontraction`) is the
stamp's coefficients, also geometry-free. Only `V`, `T`, `W` over the
primitives (which move with their atoms) change. No missing term was
found, and the difference check below (8.4e-12 at worst) agrees.

## What was built

One function:

- `dlu_hessian(parts, molecule, c, d) -> Result<Vec<f64>>`: the symmetric
  `3 n_atom × 3 n_atom` `Σ D ⊙ ∂²h`, `(3A + k, 3B + l)` at
  `(3A + k) 3 n_atom + 3B + l`, the layout of `pvp_hessian` and
  `experimental/one_electron_hessians`. Arguments as `dlu_gradient`'s:
  `parts` from `dlu::dlu_parts(.., Decoupling::Dlu)`, `d` any real
  `n × n`. `Decoupling::AtomicX` is refused with `Error::config`.

The three integrals: `fb_one_electron_hessians::potential_hessian` (the
nuclei moving with their atoms) and `kinetic_hessian`, now a path
dependency (this issue's one `Cargo.toml`/`Cargo.lock` edit), and
`pvp_hessian::pvp_hessian` (#5638) for `W`, each at the molecule's point
charges on `parts.uncontraction.basis` (primitive-normalized, as the
forward integrals). Both of that crate's functions are general in the
matrix (any real `nao_sphe²`, symmetrized) and the basis, so nothing was
adapted. `overlap_hessian` is not used: `S` does not enter the DLU's `h`.

## The checks and the bars

`tests/dlu_hessian.rs`, water, H2S and HBr in contracted cc-pVDZ, at a
seeded (ChaCha8, seed 5647) random symmetric `D` in `[−1, 1)`. Each
column `3B + l` against a central difference of `dlu_gradient` (its own
`dlu_parts` at the displaced geometry), step 1e-3 bohr, one Richardson
level (truncation `O(h⁴)`), all relative to the Hessian's largest element:

| Check | Bar | water | H2S | HBr |
|-------|-----|-------|-----|-----|
| `H − Hᵀ` | 1e-10 | 1.4e-16 | 1.9e-15 | 5.6e-15 |
| vs the difference of the gradient | 1e-6 | 9.6e-13 | 2.1e-12 | 8.4e-12 |
| `Σ_B H_{A,B} = 0` | 1e-9 | 4.2e-15 | 1.4e-14 | 9.6e-13 |
| largest element | | 38.9 | 30.1 | 34.1 |
| n, N | | 24, 40 | 28, 55 | 32, 84 |

The bar's analysis (the issue's): the difference's `O(h⁴)` truncation and
the gradient's ~1e-10 rounding over `2h` are about 1e-7; the error seen is
four to five orders under it, as `dlu_gradient`'s was against its forward
difference. HBr's sum rule is the largest because Br's one-centre terms
are the largest and cancel across the blocks.

**One atom** (`one_atom_hessian_is_zero`, Br in contracted cc-pVDZ, the
same seeded `D`): max `|H|` is 4.2e-14 of `h`'s largest element (619),
bar 1e-10. `kinetic_hessian` and `pvp_hessian` skip a one-atom system
exactly; `potential_hessian` counts one-atom pairs and leaves rounding.

`atomic_x_is_refused`: `Decoupling::AtomicX` returns the config error.

## Runs

The cloud container (4 cores shared with sibling agents),
`RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, one run each.

| | water | H2S | HBr |
|---|---|---|---|
| debug: `dlu_hessian` | 151 ms | 282 ms | 573 ms |
| debug: the difference (`4 × 3 n_atom` gradients, each with its `dlu_parts`) | 2.70 s (36) | 4.33 s (36) | 5.82 s (24) |
| release: `dlu_parts` | 2.2 ms | 4.5 ms | 6.1 ms |
| release: `dlu_hessian` | 7.9 ms | 17.4 ms | 28.4 ms |
| release: the difference of the gradient | 197 ms | 323 ms | 364 ms |

`cargo test --locked --test dlu_hessian`: 14.3 s debug for the three
tests (HBr's evaluation 6.5 s, against the 10-minute bar), 0.97 s
release. In release the analytic Hessian takes 13–25 times less than the
four-gradient central difference it is checked against (25× water, 19×
H2S, 13× HBr): one Hessian costs about 1.4 (water), 1.9 (H2S) and 1.9
(HBr) of the difference's gradient evaluations (each `dlu_parts` plus
`dlu_gradient`, 5.5, 9.0 and 15.1 ms on average), against the `4 × 3 n_atom`
the difference needs. Not profiled.

## Decisions

- **The API** mirrors `dlu_gradient`: one function over `DluParts`,
  `molecule` for the point charges and `c` for `1/4c²`; `AtomicX` a
  runtime error, as there.
- **The weights are copied** from `dlu_gradient.rs`'s private `weights`
  (a dozen lines): that file is not this issue's, and the alternative,
  making it public there, is outside the partition.
- **Point nuclei only.** `DluParts` does not record its nucleus, and
  `dlu::dlu_parts_gaussian` (#5646) builds `V` and `W` over Gaussian
  charges; the Hessian (like `dlu_gradient`) contracts point-charge
  second derivatives, so it is the Hessian of `dlu_parts`' Hamiltonian
  only. A Gaussian-nucleus Hessian would need `gaussian_nucleus`'s second
  derivatives: not in this issue.
- **The column check is by `dlu_gradient`**, the analytic gradient, as
  the issue asks; `dlu_gradient`'s own check against the forward energy
  stays its test's.
