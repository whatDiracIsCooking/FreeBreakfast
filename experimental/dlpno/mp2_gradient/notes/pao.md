# pao — the adjoints of the PAO projector and of a fixed-rank domain (#5756)

`src/pao.rs`, checked by `tests/pao.rs`. It reverses `../mp2/src/pao.rs`
(`../../mp2/notes/pao.md`); `sym(A) = (A + Aᵀ)/2`, and `X̄` is X's adjoint.

## The surface

- `PaosAdjoint { coefficients, overlap, fock }`: `P̄̃`, `S̄̃`, `F̄̃`, each
  `nao × nao`. The pair stage accumulates the last two, the transformation's
  adjoint the first.
- `ReferenceAdjoint { c_occ, s, f_ao }`: `C̄_occ` (core columns first, so it
  splits at `nao · n_core`), `S̄`, `F̄_ao`.
- `projector_adjoint(paos, s, c_occ, f_ao, bar, out)`.
- `domain_adjoint(paos, domain, T̄, ε̄, out)`: the complete Jacobian
  transpose of `Paos::domain_at_rank`.
- `invariant_domain_adjoint(paos, domain, T̄, φ̄, out) -> asymmetry`: the
  route with no energy denominator.

Both domain routes take the forward's own `Domain` (its T fixes the signs),
gather its block from `paos` and scatter into the redundant matrices.

## The projector

`P̃ = P₀ N`, `P₀ = 1 − C Cᵀ S`, `N_μ = (p₀ᵀ S p₀)^{-1/2}`, C not assumed
orthonormal:

    P̄̃ += 2 S P̃ sym(S̄̃) + 2 F P̃ sym(F̄̃),  S̄ += P̃ S̄̃ P̃ᵀ,  F̄_ao += P̃ F̄̃ P̃ᵀ
    g_μ = p̄_μᵀ p_μ,  p̄₀_μ = N_μ (p̄_μ − g_μ S p_μ),  S̄ −= ½ Σ_μ g_μ p_μ p_μᵀ
    C̄ −= P̄₀ S C + S P̄₀ᵀ C,  S̄ −= sym(C Cᵀ P̄₀)

## The domain

`S̃_D = V s Vᵀ`, k the kept and x the dropped eigenvectors, and
`T = V_k R`. Let `φ = Tᵀ F̃_D T`, the whole Fock block, `diag(ε)` at the
reference. Any change of T is then

    dT = −½ T (Tᵀ dS̃ T) + T Ω + V_x [V_xᵀ dS̃ V_k / (s_k − s_x)] R,

Ω antisymmetric: which orthonormal basis of the span. With
`M = T̄ + 2 F̃_D T φ̄`,

    F̄̃_D += T φ̄ Tᵀ
    S̄̃_D += −½ T sym(Tᵀ M) Tᵀ + sym(V_x [V_xᵀ M Rᵀ / (s_k − s_x)] V_kᵀ)

for any `φ̄` that makes `Tᵀ M` symmetric, so that Ω drops out. The two
routes are two ways to have one:

- **Complete.** `ε̄` is `φ̄`'s diagonal, and the rediagonalization gives the
  rest, `φ̄_ab = ½ [(TᵀT̄)_ab − (TᵀT̄)_ba] / (ε_b − ε_a)`. This is the whole
  derivative for any `T̄`, `ε̄`.
- **Invariant.** The caller's energy fixes the off-diagonal of `φ̄` itself.

A `1/(s_a − s_b)` between two kept directions appears in neither: that
rotation is part of Ω. The forward's Löwdin step is the identity in exact
arithmetic and is not differentiated.

## What the caller provides

The complete route is not usable where two of a domain's energies are
degenerate, which symmetry makes exact, and near a degeneracy it divides
two small numbers. The energy is smooth there: it does not care which PAOs
of a degenerate set it is given. So the pair stage (#5762) should take the
invariant route, as the digest does for the PNOs, and must then give

- `T̄` at fixed φ, all of it: from the carry `k = Tᵀ K T`,
  `K T k̄ᵀ + Kᵀ T k̄`, and from `Q = T d`, `Q̄ dᵀ`;
- `φ̄` **whole**, the energy's partial in the matrix `φ`, not `diag(ε̄)`.

Every place the pair stage uses ε is `φ` read at its diagonal value. With
the PAO amplitudes T^ij in `K + φ T^ij + T^ij φ − (F_ii + F_jj) T^ij = 0`
and `λ_ab = T̄^ij_ab / Δ_ab`, `T̄^ij = 2 (T̃ D̄ + D̄ T̃)`:

| Where ε enters | Into `φ̄` | Its diagonal, the digest's `ε̄` |
|---|---|---|
| the semicanonical PAO energy in `ΔE_PNO` | `D[T^ij]` | `D[T^ij]_aa` |
| the PNO Fock block `f = dᵀ φ d` | `d f̄ dᵀ` | `(d f̄ dᵀ)_aa` |
| the amplitudes behind the pair density | `−sym(λ T^ijᵀ + λᵀ T^ij)` | `−Σ_b (w_ab + w_ba)` |

(`d̄ += 2 diag(ε) d f̄` stays as the digest has it.) So the pair stage needs
λ, or `T̄^ij`, where a chain that returns only `ε̄` has summed it away.

The returned **asymmetry**, `max |Tᵀ M − Mᵀ T| / 2` over the largest element
of `Tᵀ M`'s two terms, is the check that nothing is missing: rounding for an
invariant energy, and 3.3e-3 or more in the tests when `φ̄`'s diagonal alone
is given. In the pair stage it can be no smaller than the residual's
tolerance leaves it. The caller asserts it.

## Decided

- **Errors.** `s_k − s_x` across the rank at or below `1e-12 s_max` is
  `Error::numerical` in both routes; `ε_b − ε_a` at or below
  `1e-12 max |ε|` one in the complete route. Each names the domain's atoms,
  and nothing has been accumulated. The energies' floor catches an exact
  tie, not every degeneracy: a kept direction near `s_cut` amplifies the
  energies' rounding by `s_max / s`, so a symmetric pair can come out split
  by far more than 1e-12 and pass. That is a reason to use the invariant
  route, not to raise the floor.
- **`s^{-1/2}`.** T's columns grow as the smallest kept `s^{-1/2}`
  (`../../mp2/notes/transform.md`, #5606), and the adjoint carries T and R
  and no further power of it.

## Checked by

`tests/pao.rs`, 40 seeded cases each, a central difference along a unit
direction in one argument, relative to that argument's adjoint's largest
element:

| Check | Bar | Worst seen |
|---|---|---|
| projector, step 1e-4: `C_occ`, S, `F_ao` | 1e-6 | 9.5e-8, 1.8e-9, 3.4e-11 |
| complete domain, step 1e-8: `S̃_D`, `F̃_D` | 1e-5 | 9.0e-7, 1.5e-8 |
| invariant domain, every energy in an exact pair, step 1e-8: `S̃_D`, `F̃_D` | 1e-5 | 1.7e-8, 3.7e-9 |
| its asymmetry | 1e-9 | 3.2e-15 |
| the two routes at separated energies | 1e-9 | 4.6e-14 |

The invariant cases' energy is the semicanonical pair energy plus a term
linear in the amplitudes, so the table's first and third rows are both in
it; the middle one is the pair stage's to check.

**The domain's step.** The issue names 1e-4 for the step and plants an
overlap gap of 1e-4 across the rank: at that step the span turns by order
one and there is no derivative to see. A step h turns the span by
`h / gap_s`, and that turns the energies' eigenvectors by up to
`h / (gap_s gap_ε)`, 1e6 h here, not the issue's 1e2. The error falls as h²,
as truncation does and a wrong term would not, so the step is 1e-8 and the
bar is unchanged:

| Step | complete `S̃_D` | complete `F̃_D` | invariant `S̃_D` | invariant `F̃_D` |
|---|---|---|---|---|
| 1e-4 | 3.6 | 3.2 | 3.3e-1 | 6.9e-4 |
| 1e-5 | 13 | 1.7e-2 | 3.4e-3 | 6.9e-6 |
| 1e-6 | 9.1e-3 | 1.5e-4 | 3.4e-5 | 6.9e-8 |
| 1e-7 | 9.1e-5 | 1.5e-6 | 3.4e-7 | 8.1e-10 |
| 1e-8 | 9.0e-7 | 1.5e-8 | 1.7e-8 | 3.7e-9 |
| 1e-9 | 2.4e-7 | 6.7e-8 | 3.0e-7 | 2.5e-8 |

A finite difference of a frozen energy needs `h ≪ s_k − s_x` in every
domain for the same reason.
