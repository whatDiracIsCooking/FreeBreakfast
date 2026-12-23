# soc_partials — a spin-orbit coupling's partial derivatives (#5642)

`src/soc_partials.rs` differentiates the gauge-invariant coupling of two
multiplets I, J,

```
s_IJ(C, c_I, c_J; h^k) = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²        (soc::norms, squared)
```

with respect to an orbital rotation, to the two high-spin CI vectors and
to the AO operator triple. A phased matrix element is never differentiated.

## What was built

- `Coupling::new(orbitals, nao, ncore, h_ao, bra, ket)`: `orbitals` is all
  of `C`, column-major `nao × nmo`, the active ones the `bra.norb()`
  columns after the first `ncore`; `h_ao` the AO triple; `bra`, `ket` the
  high-spin `spin_rdm::CiVector`s of I and J. A pair of one sector couples
  through the spin difference (zero for two singlets), a pair whose
  sectors differ by one α→β flip through the spin flip, in either order
  (`s_IJ = s_JI`; the higher spin is put on the bra internally), and any
  other pair is zero with zero partials.
- `Coupling::value()`: `s_IJ`, the squared norm of `soc::block` itself.
- `Coupling::orbital_gradient()`: the antisymmetric `nmo × nmo` `g`,
  `g_pq = ∂s_IJ/∂κ_pq` for `C → C exp(κ)` at κ = 0 with κ_qp = −κ_pq, so
  `d s = Σ_{p>q} g_pq κ_pq = ½ Σ_pq g_pq κ_pq`. The active-active,
  active-inactive and active-virtual blocks are filled; inactive-inactive,
  virtual-virtual and inactive-virtual are zeros, returned.
- `Coupling::ci_gradient()`: `[∂s/∂c_I, ∂s/∂c_J]` in the order given, each
  in `CiVector::coefficients`' layout, the vector itself not projected out.
- `Coupling::operator_gradient()`: `P^k = ∂s/∂h^k_μν`, `nao × nao` each,
  the triple `soc_integral_gradient` contracts. Not antisymmetrized.
- `sigma(op, w, ket)` and `sigma_transpose(op, w, bra)`, with
  `SpinOperator::{Difference, Flip}`: `Σ_pq w_pq O_pq |ket⟩` and its
  transpose's action, `O_pq = E^α_pq − E^β_pq` or `a†_pα a_qβ`, in
  `spin_rdm`'s strings and signs.

## The formulas

With `h^k = C_aᵀ h^k_AO C_a` and `D` the pair's high-spin density
(`spin_rdm::spin_densities(..).difference` or `spin_flip_density`, bra I),
`v_k = Σ_pq h^k_pq D_pq`. `soc::block`'s element is
`⟨S' M'; 1 m | S M⟩ a_m`, `|a_0|² = λ² v_z²`, `|a_±1|² = λ² (v_x² + v_y²)/2`,
and for each fixed `m` the squared Clebsch–Gordan coefficients sum over
`M, M'` to `(2S + 1)/3` (S the bra's spin). So

```
s_IJ = w Σ_k v_k²
w = (S + 1)(2S + 1) / (12 S)    S_I = S_J = S > 0   (λ = 1 / (2 ⟨S S; 1 0 | S S⟩), ⟨…⟩² = S/(S+1))
w = (2S + 1) / 6                S_I = S_J + 1 = S    (λ = −1/√2)
```

and with `γ_k = 2 w v_k`:

- **Operator**: `v_k = Σ_μν h^k_μν (C_a D C_aᵀ)_μν`, so `P^k = γ_k C_a D C_aᵀ`.
- **Orbital**: `C' = C U`, `H^k = Cᵀ h^k C` (all MOs), `D̃` = `D` in the
  active block of an `nmo × nmo` zero. `dH = Uᵀ H U` at first order is
  `κᵀ H + H κ`, so with `W = Σ_k γ_k H^k` the derivative over independent
  entries is `G = W D̃ᵀ + Wᵀ D̃` (nonzero only in active columns) and on the
  antisymmetric κ `g = G − Gᵀ`. No antisymmetry of `h` is assumed.
- **CI**: `v_k = ⟨c_I| Ô[h^k] |c_J⟩`, `Ô[w] = Σ_pq w_pq O_pq`, linear in
  `w`; with `w = Σ_k γ_k h^k`, `∂s/∂c_I = Ô[w] c_J` (`sigma`) and
  `∂s/∂c_J = Ô[w]ᵀ c_I` (`sigma_transpose`).

The closed form is used only by the partials; `value()` is the block's
norm, so the differences of it below check the form as well. Two unit
tests hold the pieces directly: `closed_form_matches_the_block` (the form
against `soc::block` for S up to 2, both operators, both orders, and the
zero pairs; 1e-13) and `sigma_contracts_to_spin_rdm_densities`
(`⟨bra| sigma |⟩` and `⟨ket| sigma_transpose |⟩` against `Σ w ⊙ D` of
`spin_rdm`'s densities; 1e-13).

## The checks and the bars

`tests/soc_partials.rs`. Each partial is contracted with a seeded
(ChaCha8) direction and held against a central difference of
`Coupling::value` along it, relative to the directional derivative:

- orbital, `C exp(tκ)` (κ antisymmetric, entries in `[−1, 1)`, the
  exponential by its Taylor series): `D(t) = (s(t) − s(−t))/2t`, t = 1e-4,
  one Richardson level `(4 D(t/2) − D(t))/3`. Bar **1e-8**: the
  truncation is O(t⁴) ≈ 1e-16 times the fifth derivative's scale, and the
  rounding of `s` over t is ≈ ε s / t ≈ 1e-12 relative where `s` and its
  derivative are of a size, as they are here.
- CI (`c + t δc`) and operator (`h + t δh`, δh antisymmetric): `s` is a
  quadratic in each, so the three-point stencil at t = 1e-4 is exact and
  only rounding is left, ≈ ε_s s / (2t |ds|) with ε_s the relative
  rounding of `s` (a few 1e-16). Bar **1e-11**.

Inputs:

- **Seeded random** (seed 5642): Gram–Schmidt orthonormal `C`, 10 AOs
  (2 inactive, (4, 4) active, 4 virtual); normalized vectors of a
  triplet-like (3, 1) sector (two) and a singlet-like (2, 2) sector; a
  random antisymmetric AO triple. Two pairs: (3,1)–(2,2) through the flip,
  (3,1)–(3,1) through the difference. No stationarity is used.
- **Formaldehyde** (seed 5643; `reference/data/spin_states/`, cc-pVDZ
  contracted, CASCI(4,3)): the committed S₀ (`singlet0`), T₁ (`triplet0`)
  and T₂ (`triplet1`) vectors, the committed Breit–Pauli triple
  `pnucxp_h{k}_ao`, and `C` the committed active orbitals completed
  S-orthonormally (`X = 1 − C_a C_aᵀ S`, then `X U Λ^(−1/2)` over the
  35 nonzero eigenvalues of `Xᵀ S X`; the first 6 taken as inactive, the
  other 29 as virtual; `|Cᵀ S C − 1|` = 5.4e-14). The full RHF orbitals are
  not committed, and the check is an identity in `C`, so any complement
  serves. Pairs (S₀, T₁) through the flip, given in that order (the swap
  path), and (T₁, T₂) through the difference.

## Results

Relative error of each directional derivative (one run):

| input, pair | s_IJ | orbital | c_I | c_J | h^k |
| --- | --- | --- | --- | --- | --- |
| random (3,1)–(2,2) flip | 1.46e-1 | 3.9e-12 | 1.0e-12 | 3.9e-14 | 2.6e-12 |
| random (3,1)–(3,1) difference | 1.14e-1 | 2.1e-11 | 6.3e-13 | 1.8e-12 | 3.5e-12 |
| formaldehyde (S₀, T₁) flip | 1.32e-7 | 2.9e-12 | 2.7e-12 | 1.6e-12 | 7.5e-15 |
| formaldehyde (T₁, T₂) difference | 1.95e-7 | 6.4e-12 | 2.6e-13 | 3.6e-12 | 2.2e-15 |

Bars 1e-8 (orbital) and 1e-11 (the rest). The largest exact-stencil
error, 3.6e-12 (formaldehyde c_J, whose directional derivative 6.1e-8 is
a third of `s`), is the rounding estimate's size: `3 ε_s / 2e-4` at
ε_s ≈ 2.5e-16.

## Times

Debug, the cloud container, one run: the random test 0.014 s, the
formaldehyde test 0.23 s (each check under 0.07 s); the bar is 1 minute
per check.
