# soc_sa_adjoint — the whole nuclear gradient of a coupling or a level over SA-CASSCF orbitals (#6177, #6180)

`src/soc_sa_adjoint.rs`'s `gradient(scalar, point, core, multipliers)` is all
`3 n_atom` numbers of `dX/dR` for `X` a coupling `s_IJ` or a level set's trace,
from one Z-vector solve. It is the transpose of `soc_sa_tangent`
(`notes/soc_sa_tangent.md`), at the same points (`notes/sa_harness.md`).

## What was built

- `gradient` takes the core Hamiltonian: `CoreHamiltonian::Nonrelativistic`,
  `T + V`, is one line over `soc_adjoint::Adjoint::gradient`;
  `CoreHamiltonian::Dlu` is below, "The DLU core Hamiltonian". The right-hand
  sides, the explicit term and the contraction do not know which orbitals they
  are over (`notes/soc_adjoint.md`); only the solve does.
- The solve is `reference/sa_response.py --adjoint` (`notes/sa_response.md`): it
  reads this side's right-hand sides and returns three arrays per target.
- `reference/data/soc_sa_adjoint/`, `nr` (`dlu` below): `<m>_nr_rhs.json`, and
  `<m>_nr_<target>_{density,overlap,generator}.npy` for 16 targets a molecule
  (two pairs and six level sets, under `pnucxp` and `amfi`).

To regenerate, in `experimental/relativistic`:

```
FB_SOC_SA_ADJOINT_WRITE=1 cargo test --locked --test soc_sa_adjoint
python reference/sa_response.py --adjoint
```

## The derivation

The tangent is

    dX/dt = e · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt.

The responses solve `M (κ, dc) = −∂(stationarity)/∂t`, `M` symmetric and
independent of the direction, so one solve `M (λ, z) = s` serves every
direction:

    s_orb = g + 2 (F[w] − F[w]ᵀ),    s_I = (1 − c_I c_Iᵀ) r_I,

`F[w]` the generalized Fock matrix of `Σ_I w_I (γ^I, Γ^I)`. Then

    dX/dR = e + ⟨C P Cᵀ, ∂T + ∂V⟩ + ⟨C W Cᵀ, ∂S⟩ + generator.

`s_orb` is over core-active, core-external and active-external rotations.
`g`'s active-active block is not zero but redundant with the `r_I`
(`notes/soc_sa_tangent.md`), and is dropped; the generator checks that it is.

## The checks

`tests/soc_sa_adjoint.rs`, the 2 `nr` tests. Each number is the largest over the 16
targets.

| Check | Bar | formaldehyde | thioformaldehyde |
|-------|-----|---|---|
| (b) `⟨∇X, d⟩` vs the tangent, 3 directions, the couplings | 1e-8 | 3.0e-13 | 2.3e-12 |
| (b) the same, the level sets | 1e-8 | 1.4e-11 | 2.0e-11 |
| `Σ_A g_A`, of the largest `g` | 1e-8 | 1.7e-12 | 2.3e-12 |
| `Σ_A R_A × g_A`, of the largest `g` | 1e-8 | 3.0e-11 | 1.6e-11 |
| vs the differenced totals, not gated | — | 2.1e-8 | 1.3e-7 |

The solves (`--adjoint --check`): residual 3.0e-15 (bar 1e-11), `g`'s redundancy
9.4e-17 (1e-10), transposed against forward 2.0e-12 (1e-9).

**The committed right-hand sides** are recomputed and held to the JSON at 1e-9
of the target's largest orbital or CI element. An array that vanishes by
symmetry holds noise and gets no scale of its own. Rounding does not reach the
bar: with the CI vectors and orbitals perturbed by 4 machine epsilons at most
(scratch), the right-hand sides move 1.4e-11 at most, a level's (its vectors divide by the
level splittings), and a coupling's 4.0e-15. Planted faults: 1e-6 of one
element of the JSON fails this check, and of one density element fails (b), at
4.3e-5.

**The rotation among the states of one spin is not exercised by these tests.**
The points are C2v, and S₀ and S₁, and T₁ and T₂, are of different symmetries,
so `r_I` along the other state of its spin is noise. The off-symmetry trial in
`notes/soc_sa_tangent.md` covers the forward formula, the scratch check below
the transposed solve, neither committed.

Times (debug, 2 threads, a shared cloud container): the four tests 6.4 s, one
after another; `--adjoint` 49 s over both Hamiltonians, most of it
thioformaldehyde's.

## The DLU core Hamiltonian

`gradient` at `CoreHamiltonian::Dlu(&parts)`, with the X2C-AMFI operator
(`Operator::X2c`, `Decoupling::Dlu`, unscaled; the atoms' two-electron blocks do
not move), at the harness's `dlu` points. Three places change:

- the solve's matrix, `sa_response`'s at the DLU core matrix;
- `⟨C P Cᵀ, ∂h⟩`, `dlu_gradient` in place of `∂T + ∂V`;
- the operator's own derivative, in `e`.

`soc_sa_tangent` is unchanged and takes no core argument: the core Hamiltonian
reaches the tangent through the responses alone. `sa_response.py` already took
the matrix and its directional derivative, so it is unchanged too.

`<m>_dlu_rhs.json` and its 48 arrays are 8 targets a molecule. Two more tests,
errors of each target's own largest:

| Check | Bar | formaldehyde | thioformaldehyde |
|-------|-----|---|---|
| (a) the tangent vs the differenced totals, the couplings | 1e-6 | 4.7e-11 | 2.8e-10 |
| (a) the same, the level sets | 1e-6 | 3.0e-8 | 9.4e-8 |
| (b) `⟨∇X, d⟩` vs the tangent, the couplings | 1e-8 | 5.3e-11 | 2.7e-10 |
| (b) the same, the level sets | 1e-8 | 6.7e-9 | 6.8e-9 |
| `Σ_A g_A`; `Σ_A R_A × g_A` | 1e-8 | 3.7e-12; 2.4e-11 | 1.9e-12; 1.5e-11 |
| the couplings vs committed, relative | 1e-8 | 2.0e-14 | 2.1e-14 |
| the levels vs committed, hartree | 1e-9 | 1.4e-14 | 0.0 |

**Check (b) on the lowest level is near its bar, and the error is the
reference's.** `sa_response`'s forward responses take the DLU matrix's derivative
as a difference (steps 2e-3 and 1e-3 bohr, one Richardson level); the adjoint
takes `dlu_gradient`. The disagreement is 3.0e-11 and 5.4e-11 hartree/bohr, large
only beside that level's small tangents, 4.5e-3 and 7.9e-3. Differencing
`⟨C P Cᵀ, h⟩` of that level at other steps (scratch): the committed pair is off
the limit by up to 4.6e-11 (formaldehyde) and 4.5e-11 (thioformaldehyde), the
larger steps (4e-3, 2e-3) by 3.2e-11 and 7.4e-12, the smaller (1e-3, 5e-4) by
2.2e-11 and 3.6e-10. It does not fall with the step, so it is rounding.

**The nonrelativistic path is bitwise the same**: the 32 `nr` gradients (12
numbers each) and their 96 tangents, printed as bits before and after the
argument was added, are identical, and the `nr` files did not change.

**A planted fault**: `T + V` in place of the DLU core, the multipliers kept,
fails (b) for every target, by 5.0e-5 at least.

### Thioformaldehyde's coupling gradient under the two Hamiltonians

`dSOC/dR`, cm⁻¹/bohr, contracted cc-pVDZ. `nr` is over `T + V`, `dlu` over the
DLU core with the X2C-AMFI operator, so orbitals and operator both change;
`amfi` is the nonrelativistic operator with the same kind of two-electron term.

| | (S₀, T₁) `nr` `pnucxp` | `nr` `amfi` | `dlu` `x2c_amfi` | (S₁, T₂) `nr` `pnucxp` | `nr` `amfi` | `dlu` `x2c_amfi` |
|---|---|---|---|---|---|---|
| SOC, cm⁻¹ | 215.15 | 171.27 | 168.73 | 204.49 | 164.68 | 162.18 |
| C x | -14.56 | -13.34 | -13.04 | -21.67 | -16.95 | -16.61 |
| C y | -5.65 | -5.17 | -5.06 | -8.40 | -6.57 | -6.44 |
| C z | -12.14 | -11.12 | -10.87 | -18.07 | -14.13 | -13.85 |
| S x | 8.92 | 8.94 | 8.71 | 21.34 | 16.69 | 16.38 |
| S y | 3.46 | 3.47 | 3.38 | 8.28 | 6.47 | 6.35 |
| S z | 7.43 | 7.45 | 7.27 | 17.79 | 13.91 | 13.66 |
| H1 x | 3.34 | 2.61 | 2.57 | 0.59 | 0.48 | 0.46 |
| H1 y | -0.69 | -0.56 | -0.55 | -1.40 | -1.16 | -1.14 |
| H1 z | 2.56 | 2.00 | 1.96 | 0.31 | 0.25 | 0.23 |
| H2 x | 2.30 | 1.79 | 1.76 | -0.26 | -0.22 | -0.23 |
| H2 y | 2.87 | 2.27 | 2.23 | 1.52 | 1.26 | 1.23 |
| H2 z | 2.15 | 1.67 | 1.64 | -0.03 | -0.03 | -0.04 |

From `amfi` to `x2c_amfi` the coupling falls by 1.5 % for both pairs and the
gradient's norm by 2.3 % and 1.9 %, no component moving by more than
0.34 cm⁻¹/bohr. Leaving out the two-electron term (`pnucxp`) matters far more.

## Onto the workspace's Z-vector

`fb-mcscf` (`mcscf/gpu/src/`) already solves this system for one spin
(`docs/casscf_gradient.md`; `docs/nevpt2_gradient.md`, "The Z-vector's
right-hand sides"). Its sign is `A λ = −b`, so its `z_o` is `−λ` here. Its
nearest existing user is `nevpt2/lagrangian.rs`, `Tenants::qd_lagrangian`: a
scalar with raw orbital, CI and mix parts, as `X` has.

| Here | There |
|------|-------|
| `g`, its core-active, core-external, active-external pairs | `b_o`, packed in `orbital_pairs.rs`' `Pairs` order (`p > q`, column-major). `qd_lagrangian`'s `extra` adds such a vector |
| `2 (F[w] − F[w]ᵀ)` | the mix's gradient: `mix = w` in `gradient.rs`, `Tenants::lagrangian`; `g^ρ` in `qd_lagrangian` |
| `r_I` off **every** state of its spin | `b_c,I`, `BlockTenants::solve` in `zvector.rs` (`Tenants::solve` there takes an orbital right-hand side alone) |
| `r_I` along the other state of its spin | no unknown at equal weights (`zvector.rs`, `rotating_pairs`). In closed form, `ζ_JI = −τ_JI / (E_J − E_I)`, `τ_JI = ⟨c_J, r_I⟩ − ⟨c_I, r_J⟩`: `gradient.rs`, `Tenants::root_pairs`. Its orbital part `Σ ζ g^(JI)` joins `b_o` (`nac.rs`, `transition_gradient`) |
| the same, at unequal weights | the rotation rows `b_Θ = τ` of `BlockTenants::solve` |
| `M`, dense, orbital and CI rows | `relaxed_hessian.rs`, `RelaxedHessian`: `H̃ = H − H_oc H_cc⁻¹ H_co`; or unreduced, `coupled.rs`, `Tenants::solve` |
| density, overlap, generator | `gradient.rs`, `Tenants::with_adjoint` at (`mix = w`, pairs `ζ`; `z_o`, `z_c`, `Θ`): one D, W, store and derivative pass |
| the reorthonormalization in `e` | the caller's, or `with_adjoint`'s `MoAdjoint { x }`, which adds `½ C sym(x) Cᵀ` to W |
| the operator's own derivative in `e` | none: `soc_integral_gradient`'s, added on the host |

**This map was checked in numbers** (scratch, not committed): the right column's
algebra written out in numpy, with the states' projector and `ζ` taken one spin
at a time and `H̃` reduced over both, against `sa_response`'s transposed solve at
three random right-hand sides of all parts. Density, overlap and generator agree
to 5.4e-14 of their largest at formaldehyde's C2v point and 1.7e-13 at the
off-symmetry geometry, `|ζ|` up to 38 and 64 in the two. It checks the algebra,
not the workspace's code, which was read and not run.

### What it lacks for an average over two spins

1. **A second CI sector in the operator.** `RelaxedHessian::new` takes one
   `(alpha, beta)` pair of string sets, one sigma and response, one penalty and
   one root length. H becomes the one at `γ̄`, `Γ̄` summed over both spins, and
   `H̃ = H − Σ_S H_oc,S H_cc,S⁻¹ H_co,S`, a CI response per spin.
2. **The same in the solves and their right-hand sides.** `BlockTenants::solve`
   and `coupled.rs` hold `roots × full` CI rows of one length; `rotating_pairs`
   and `root_pairs` run over every pair of roots, and must run within a spin.
   States of different spin have no `ζ` and no `Θ`, even at equal weights: the
   spin-free Hamiltonian does not couple them.
3. **The densities of the derivative pass.** `gradient.rs`' `assemble` builds
   `γ̄`, `Γ̄`, the mix's and `z_c`'s from its one `(sets, roots, weights)`. It has
   to sum over sectors or take them ready made. After that sum, D, W, the store
   and the integrals do not see spin.
4. **Its contracts on weights.** Weights must sum to 1, here over both spins, not
   in each. `omega_of` takes a mix summing to 1 or 0: a coupling's is 0 and a
   single level's 1, but the trace of a degenerate pair of levels sums to 2, so
   pass its mean and double.
5. **The optimizer.** `solve.rs`, `Tenants::solve`, and the `[casscf]` config
   average over the roots of the molecule's one spin (`docs/casscf.md`), so there
   are no such orbitals to respond yet. This comes first.

The layout is no obstacle: RDMs are spin-summed on both sides, and a triplet is
its own `(N_α, N_β)` string sets. The workspace is density fitted and these
points are not, so a port needs its own reference numbers.

For #5973, the gradient over CASCI in RHF orbitals, this means the partials and
the explicit term can be written once, over whatever orbitals the point holds.
What must grow is the solve, by items 1 to 4, and the orbitals, by item 5.
