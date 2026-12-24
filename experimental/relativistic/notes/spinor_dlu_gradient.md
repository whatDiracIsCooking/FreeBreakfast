# spinor_dlu_gradient — the two-component DLU's nuclear gradient (#6176)

`src/spinor_dlu_gradient.rs` is the nuclear gradient of `E = Re tr(D h)` for
`spinor_dlu`'s core Hamiltonian, `D` a complex `2n × 2n` density over the
contracted functions. It is `dlu_gradient` with every matrix two-component:
`X_A` and `R_A` are the isolated atom's and do not move, so no eigenproblem
is differentiated.

`spinor_dlu_gradient(parts, molecule, c, d)` returns `3 n_atom` numbers at
`3A + k`. The bare and the screened operator have the same one, since the
X2C-AMFI blocks do not depend on the geometry. Gaussian nuclei are refused:
the derivative integrals are the point charges' (`SpinorDlu` carries its
`model` for this).

## The contractions

`G = R P D Pᵀ R†`, `Q = X G X† / 4c²`, all `2N × 2N`:

```
∂E = Re tr[G ∂V] + Re tr[(X G + G X† − X G X†) ∂T] + Re tr[Q ∂W]
```

V, T and `p·Vp` are `1 ⊗` a real symmetric matrix, so each takes the real
part of its weight's spin trace. For W's other part, with
`tr[Q (i σ_k ⊗ B)] = Σ_μν B_μν i Σ_st (σ_k)_st Q_ts(ν, μ)`, the real matrix
`(pV×p)_k` is contracted with is

```
M^x(μ, ν) = −Im (Q_ab + Q_ba)(ν, μ)
M^y(μ, ν) =  Re (Q_ba − Q_ab)(ν, μ)
M^z(μ, ν) = −Im (Q_aa − Q_bb)(ν, μ)
```

One pass each of `potential_en_gradient`, `kinetic_gradient`,
`pvp_gradient` and `pvxp_gradient` over the uncontracted set. There is no
factor 1/2 here: W's term is `i σ_k`, not the crate's `(i/2) σ_k ⊗ h^k`.

## The checks and the bars

`tests/spinor_dlu_gradient.rs`, at seeded random Hermitian densities with
parts in `[−1, 1)`, relative to the gradient's largest element (17 to 24
hartree/bohr). Water, H2S and HBr are in contracted cc-pVDZ, HI in contracted
x2c-SVPall-2c. The difference is central at 1e-3 bohr with one Richardson
level, and rebuilds the Hamiltonian, the atomic densities and the screening
at every geometry.

| Check | Bar | water | H2S | HBr | HI |
|-------|-----|-------|-----|-----|----|
| vs the difference, bare | 1e-7 | 5.0e-12 | 2.0e-11 | 1.0e-10 | 2.2e-10 |
| vs the difference, screened | 1e-7 | 3.7e-12 | 2.0e-11 | 3.2e-11 | 1.7e-10 |
| `Σ_A g_A = 0` | 1e-10 | 4.4e-16 | 1.5e-15 | 5.9e-14 | 1.1e-13 |
| the screening at a geometry 0.1 bohr away | 1e-13 | 0 | 0 | 0 | 0 |
| `pV×p = 0`, `D = 1 ⊗ D_sf/2`: vs `dlu_gradient` | 1e-11 | 0 | 1.1e-16 | 1.1e-17 | 0 |

The differences do see the spin-orbit term: with `pvxp_gradient` left out
they fail at 3.7e-5 (water) and 8.7e-6 (HBr). At these densities that is its
share of the gradient.

`spinor_dlu` now solves each isolated atom at the origin rather than at its
place in the molecule, so `X_A` and `R_A` are the same bits at every geometry
and a difference sees none of their rounding.

## Runs

The cloud container, debug, `RAYON_NUM_THREADS=2`. The gradient given the
parts: water 23 ms, H2S 33 ms, HBr 81 ms, HI 0.19 s. The test file takes
23 s, 21 s of it HI's difference (24 Hamiltonians, atomic SCFs and
screenings). No reference data: every check is an identity or a difference.
