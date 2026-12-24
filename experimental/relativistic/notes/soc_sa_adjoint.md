# soc_sa_adjoint — the whole nuclear gradient of a coupling or a level over SA-CASSCF orbitals (#6177)

`src/soc_sa_adjoint.rs`'s `gradient(scalar, point, multipliers)` is all
`3 n_atom` numbers of `dX/dR` for `X` a coupling `s_IJ` or a level set's trace,
from one Z-vector solve. It is the transpose of `soc_sa_tangent`
(`notes/soc_sa_tangent.md`), at the same points (`notes/sa_harness.md`).

## What was built

- `gradient` is one line over `soc_adjoint::Adjoint::gradient`. The right-hand
  sides, the explicit term and the contraction do not know which orbitals they
  are over (`notes/soc_adjoint.md`); only the solve does.
- The solve is `reference/sa_response.py --adjoint` (`notes/sa_response.md`): it
  reads this side's right-hand sides and returns three arrays per target.
- `reference/data/soc_sa_adjoint/`: `<m>_nr_rhs.json`, and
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

`tests/soc_sa_adjoint.rs`, 2 tests. Each number is the largest over the 16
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
bar: with the CI vectors and orbitals perturbed by 4 machine epsilons at most (scratch), the
right-hand sides move 1.4e-11 at most, a level's (its vectors divide by the
level splittings), and a coupling's 4.0e-15. Planted faults: 1e-6 of one
element of the JSON fails this check, and of one density element fails (b), at
4.3e-5.

**The rotation among the states of one spin is not exercised by these tests.**
The points are C2v, and S₀ and S₁, and T₁ and T₂, are of different symmetries,
so `r_I` along the other state of its spin is noise. The off-symmetry trial in
`notes/soc_sa_tangent.md` covers the forward formula, the scratch check below
the transposed solve, neither committed.

Times (debug, 2 threads, a shared cloud container): the tests 6.0 s, `--adjoint`
25 s, almost all of it thioformaldehyde's.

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
