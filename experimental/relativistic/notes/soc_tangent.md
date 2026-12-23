# soc_tangent — the total derivative of a spin-orbit coupling along a nuclear direction (#5649)

`src/soc_tangent.rs` assembles `d s_IJ/dt` along `R(t) = R₀ + t d` by the
chain rule. `s_IJ = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²` is `soc_partials`'
coupling, the square of the harness's `SOC_IJ`. Every piece has passed its
own check. The partials are #5642's, the integral term #5641's, and the
responses #5643's (`notes/soc_harness.md`, whose conventions this
module follows). It solves nothing: `U` and `dc/dt` are inputs.

## What was built

- `symmetric_gradient(pair, orbitals, nao, h_ao, overlap) -> Vec<f64>`:
  `∂s/∂σ` for `C → C (1 + σ)`, σ symmetric. It returns the symmetric
  `nmo × nmo` `g^σ` with `d s = ½ Σ g^σ_pq σ_pq`. `pair` is the
  `Coupling` at `orbitals` and `h_ao`. `overlap` is the metric with
  `Cᵀ S C = 1`, a `#[debug_requires]` to 1e-8. `nmo = nao`.
- `Point { basis, molecule, light_speed, operator, h_ao, orbitals, ncore }`
  is the point. `operator` is `soc_integral_gradient::Operator`, for the
  integral term, and `h_ao` the same operator's AO triple, for the
  partials.
- `Tangent::new(&point, bra, ket) -> Result<Tangent>`: everything that
  does not depend on a direction. That is the `Coupling`'s three
  partials, the integral term's gradient over the atoms, and the
  reorthonormalization's gradient over the atoms. It makes one
  `soc_integral_gradient` and one `overlap_gradient` call.
  `Tangent::value()` is `s_IJ`. `Tangent::fixed_gradient()` is the
  integral and reorthonormalization gradients summed, `3 n_atom` at
  `3 A + k`: the part of the nuclear gradient no response enters, kept
  for #5653's adjoint.
- `Tangent::along(direction, &Response { u, ci }) -> Terms`: the four
  terms along one direction (`integral`, `rotation`,
  `reorthonormalization`, `ci: [f64; 2]`), and `Terms::total()`.

## The derivation

```
d s_IJ/dt = Σ_k ⟨P^k, dh^k/dt⟩ + ⟨∂s/∂C, dC/dt⟩ + ⟨∂s/∂c_I, dc_I/dt⟩ + ⟨∂s/∂c_J, dc_J/dt⟩
```

`P^k = ∂s/∂h^k_μν` is `Coupling::operator_gradient`, and the first term
is `d · soc_integral_gradient(operator, .., P)`. The CI terms are
`Coupling::ci_gradient` dotted with the harness's `dc/dt`, in the same
fixed determinant basis.

**The orbital term.** `dC/dt = C U` with `U + Uᵀ = −Cᵀ S^t C`. The AO
basis moves with the atoms, so `C(t)` stays orthonormal in `S(t)` and
not in `S(0)`. So `U` is not antisymmetric, and the rotation
`C exp(κ)` of `orbital_gradient` does not cover it. Split
`U = A + σ`, `A = (U − Uᵀ)/2` and `σ = (U + Uᵀ)/2 = −½ Cᵀ S^t C`. To
first order `C (1 + tU) = C (1 + tA)(1 + tσ)`, and the two parts add:

- `A` is a rotation. `orbital_gradient`'s `g` gives `½ ⟨g, A⟩`.
- `σ` is the reorthonormalization: what Löwdin's symmetric
  orthonormalization of the moved functions does at first order. It is
  fixed by the overlap's derivative alone, and no response enters it.

**The general orbital partial.** For any `C → C (1 + tM)` the
`Coupling`'s `v_k = Σ_μν h^k_μν (C_a D C_aᵀ)_μν` moves only through the
active columns `C_a = C E_a`. With `P^k = γ_k C_a D C_aᵀ` and `C⁻¹ = Cᵀ S`
(`C` square and `S`-orthonormal), `δC_a = C M E_a = C M C⁻¹ C_a`, so

```
δP^k = C M C⁻¹ P^k + P^k C⁻ᵀ Mᵀ Cᵀ,
d s  = Σ_k ⟨h^k, δP^k⟩ = Σ_pq G_pq M_pq,
G    = Cᵀ X S C,   X = Σ_k (h^k P^kᵀ + h^kᵀ P^k).
```

On an antisymmetric `M = κ` this is `½ ⟨G − Gᵀ, κ⟩`, and `G − Gᵀ` is
`orbital_gradient`'s `g`. On a symmetric `M = σ` it is
`½ ⟨G + Gᵀ, σ⟩`, so `g^σ = G + Gᵀ`. The public `P^k` and `S` are
enough: the `Coupling`'s density and weights stay private.

**The reorthonormalization as a gradient.** With
`⟨g^σ, Cᵀ S^t C⟩ = ⟨C g^σ Cᵀ, S^t⟩` and `S^t = Σ_A d_A ∂S/∂R_A`,

```
½ ⟨g^σ, −½ Cᵀ S^t C⟩ = d · (−¼ overlap_gradient(basis, C g^σ Cᵀ)).
```

So `S^t` is never formed, and the term is a gradient over the atoms
like the integral term. An adjoint gets it without a direction or a
solve. The symmetric part of the committed `U` is not read. The term is
computed from the overlap, and the harness holds `U + Uᵀ + Cᵀ S^t C` to
1.3e-13, so the two agree.

## The checks and the bars

`tests/soc_tangent.rs`, 3 tests.

**`symmetric_gradient` at seeded random inputs** (ChaCha8 seed 5649).
There are 10 AOs, 2 inactive, (4, 4) active and 4 virtual. `S = V Λ Vᵀ`
with `Λ` in `[0.5, 2)`, and `C = V Λ^(−1/2) O` (V, O Gram–Schmidt
orthonormal), so `Cᵀ S C = 1` with `S ≠ 1`. The triple `h^k` is random
antisymmetric. The vectors are normalized ones of the (3, 1) and (2, 2)
sectors. There are two pairs: (2,2)–(3,1) through the flip (the swap
path) and (3,1)–(3,1) through the difference. `½ ⟨g^σ, σ⟩` at a seeded
symmetric σ is held against the central difference of `Coupling::value`
under `C (1 + tσ)`, t = 1e-4, with one Richardson level. The bar is
**1e-8** relative, as for #5642's orbital check. `s` is a quartic in t,
so the Richardson stencil is exact and only rounding is left,
≈ ε s / t ≈ 1e-12. Also held: `g^σ` is exactly symmetric, and
`G − Gᵀ`, built from the same `P^k` by the same algebra, equals
`orbital_gradient` to 1e-12 of its largest element.

| pair | s_IJ | directional | error (bar 1e-8) | G − Gᵀ vs g (bar 1e-12) |
| --- | --- | --- | --- | --- |
| random (2,2)–(3,1) flip | 1.93e-1 | 2.60e-1 | 3.1e-12 | 5.8e-16 |
| random (3,1)–(3,1) difference | 2.32e-2 | −1.10e-1 | 3.3e-12 | 3.5e-16 |

**The tangent at the harness's point.** The point is formaldehyde and
thioformaldehyde, contracted cc-pVDZ, CASCI(4,3), `C` =
`<m>_mo_coeff`, and the harness's states. The operators are
`soc::breit_pauli` at the bare charges with `Operator::BreitPauli { effective: &[] }`
(the harness's `pnucxp`), and `amfi::operator` with `Operator::Amfi`
(`amfi`). The pairs are (S₀, T₁) = (`singlet0`, `triplet0`) and
(S₁, T₂) = (`singlet1`, `triplet1`). The directions are the three
`<m>_directions` columns, with the responses `<m>_d<k>_u` and
`<m>_d<k>_dci_<state>`. The harness writes `SOC_IJ = √s_IJ`, so the
check takes `d SOC/dt = (d s/dt) / (2 SOC)`. It is held against
`<m>_d<k>_<op>_dsoc`, with the error the largest over the three
directions relative to the largest of the three totals. The bar is
**1e-6**: the harness's own consistency bar, to which its responses are
held (the differenced `c_I(t)` reached 6.3e-8 of its largest), and it
dominates the totals' own ~1e-8. As a precondition, `√(Tangent::value())`
is held to the committed `<m>_<op>_soc`, 1e-8 relative.

| molecule | operator | pair | SOC (hartree) | SOC vs committed | largest total (hartree/bohr) | error (bar 1e-6) |
| --- | --- | --- | --- | --- | --- | --- |
| formaldehyde | pnucxp | (S₀, T₁) | 3.634e-4 | 1.3e-15 | 8.61e-5 | 9.6e-10 |
| formaldehyde | pnucxp | (S₁, T₂) | 3.206e-4 | 1.7e-16 | 1.20e-4 | 4.6e-9 |
| formaldehyde | amfi | (S₀, T₁) | 2.173e-4 | 2.6e-15 | 6.01e-5 | 5.6e-10 |
| formaldehyde | amfi | (S₁, T₂) | 2.043e-4 | 2.7e-16 | 7.35e-5 | 4.8e-9 |
| thioformaldehyde | pnucxp | (S₀, T₁) | 8.221e-4 | 6.6e-16 | 6.07e-5 | 1.45e-8 |
| thioformaldehyde | pnucxp | (S₁, T₂) | 8.386e-4 | 0.0 | 9.44e-5 | 7.1e-9 |
| thioformaldehyde | amfi | (S₀, T₁) | 6.494e-4 | 3.3e-16 | 5.40e-5 | 1.26e-8 |
| thioformaldehyde | amfi | (S₁, T₂) | 6.748e-4 | 0.0 | 7.30e-5 | 7.1e-9 |

The largest error is 1.45e-8 (thioformaldehyde, pnucxp, (S₀, T₁)), 69×
under the bar. It is the size of the harness's response error. The
differenced `c_I(t)` agreed with `dc/dt` to 6.3e-8 of its largest, and
the CI term is the largest single term on thioformaldehyde's d2.

**Every term matters.** The test prints the four terms of `d s/dt` along
each direction. No one of them is negligible at this bar. The
reorthonormalization term alone is 1.2e-9 to 3.7e-8 in `d s/dt`. For
formaldehyde pnucxp (S₀, T₁) d0 it is 7.3e-9, which is 1.0e-5 in
`d SOC/dt` against a largest total of 8.6e-5: dropping it would miss by
0.12 relative, 10⁵× over the bar. `triplet1`'s CI term is ~1e-33, since
its response vanishes by symmetry (`notes/soc_harness.md`).

Not gated, as the issue says: each of the three lines against its own
difference. The picture-changed operator's total derivative is not here
either. Its integral term is #5641's, `Operator::X2c`, which `Point`
takes, but no harness total exists for it.

## Times

Debug (`cargo test --locked`), 2 threads, the cloud container shared with
sibling runs, one run: the random test 0.004 s, formaldehyde 3.4 s
(`Tangent::new` 0.64–0.90 s a pair and operator, mostly the
`pvxp_gradient` of the integral term), thioformaldehyde 5.5 s
(1.1–1.3 s a pair). The test binary takes 8.9 s against the 1 minute bar.
