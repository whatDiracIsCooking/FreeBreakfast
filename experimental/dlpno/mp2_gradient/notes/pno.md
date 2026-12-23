# pno — a pair's PNO stage backwards

`src/pno.rs`, checked by `tests/pno_chain.rs` (#5754, the closed-form half)
and `tests/pno_eigen.rs` (#5755, the eigenvectors'). The method is
`../../README.md`, "The gradient", "The PNOs"; the forward functions are
`../../mp2/notes/pno.md`'s.

## The pieces

`Input` is what a pair's PNO stage is a function of: K, ε, `F_ii`, `F_jj`
in its quasi-canonical PAOs, and the pair (i = j takes the forward code's
`1 / (1 + δ_ij)`). Every function adds to an `InputAdjoint` (`K̄`, `φ̄`,
`F̄_ii`, `F̄_jj`) and a `PnoAdjoint` (`d̄` and `f̄`), φ being the PAO Fock
block and f the PNO one:

- `exchange`, from the adjoint `X̄` of `dᵀ K d`: `K̄ += d X̄ dᵀ`,
  `d̄ += K d X̄ᵀ + Kᵀ d X̄`.
- `pair_energy`, the semicanonical pair energy in the PNOs at given
  `(d, e)`. It is stationary in its own amplitudes, as the Hylleraas
  functional of one uncoupled pair, so its partials are that functional's:
  `2T̃` for `dᵀ K d`, `D[T]` for the Fock block, `−⟨T̃, T⟩` for `F_ii` and
  `F_jj` each.
- `correction`, `ΔE_PNO`: the same partials in the PAOs, less
  `pair_energy`'s.
- `density`, from a symmetric `D̄`: `T̄ = 2 (T̃ D̄ + D̄ T̃)`, using that the
  map `T → T̃` is self-adjoint, then through `T = −K / Δ`:
  `λ = T̄ / Δ`, `K̄ −= λ`, `φ̄ −= sym(λ Tᵀ + λᵀ T)` and `F̄_ii`,
  `F̄_jj += ⟨λ, T⟩`.

## The eigenvectors

`d = U W` at a fixed count: U the kept eigenvectors of D, W the
recanonicalization, X the dropped ones. A change moves `d` by
`X M W + d Z`, `M_xa = u_xᵀ dD u_a / (n_a − n_x)` the kept space's rotation
and Z the antisymmetric one among the kept PNOs. With `f = dᵀ φ d`,
`Z_ab = df_ab / (e_b − e_a)` and `de_a = df_aa`, where `df` counts `dφ` and
the kept space's rotation both.

- `subspace`: `D̄ = sym(X [Xᵀ d̄ Wᵀ]_xa / (n_a − n_x) Uᵀ)`. It
  rediagonalizes D for U and X, and W is `Uᵀ d`, so neither a sign nor a
  rotation inside a degenerate kept pair matters.
- `absorb_fock`: `f̄` through `f`, `d̄ += 2 φ d f̄`,
  `φ̄ += d f̄ dᵀ`, `f̄ ← 0`.
- `canonical`: Z's and e's adjoint is an `f̄`, off the diagonal
  `½ (dᵀ d̄ − d̄ᵀ d)_ab / (e_b − e_a)` and `ē` on it; `absorb_fock` and
  `subspace` then carry it to `φ̄` and `D̄`.

**What an energy calls** is `absorb_fock` with the whole `f̄`, then
`subspace` alone. An energy that is unchanged when K, the overlaps and `f`
rotate with the PNOs has no other dependence on Z, so after `absorb_fock`
`dᵀ d̄` is symmetric and `canonical` would add nothing.

In the pair stage, for one pair: a `PnoAdjoint` of `T_Dᵀ Q̄` and the
Hylleraas `virtual_fock`; `exchange` with the Hylleraas `K̄`; `correction`;
`absorb_fock`; the symmetry check on `d̄`; `subspace`; `density`. The
`InputAdjoint`'s K̄ then goes through the carry `Tᵀ K T`, and its `φ̄` to
the domain.

## Decisions

- **`φ̄` is the whole PAO block**, `ε̄` its diagonal (`energies()`): every ε
  here is `φ = diag(ε)` read at its diagonal, and with the whole adjoint the
  domain's rediagonalization needs no `1 / (ε_a − ε_b)`
  (`pao::invariant_domain_adjoint`).
- **`f̄` is the whole block**, `ē` its diagonal: the partial with respect to
  the forward code's `e` is the diagonal, and the eigenvectors' response
  needs the rest. `residual::PairPartials::virtual_fock` has the same
  layout, so the pair stage starts a `PnoAdjoint` from it.
- **For i = j both `F̄_ii` and `F̄_jj` are filled**, as the forward functions
  take two arguments; the caller adds both to the one element.
- **`subspace` and `canonical` return their adjoints**, D being made and
  used up inside the stage; the others add to theirs.
- **A gap at or below 1e-10 of the largest occupation is
  `Error::numerical`** naming the pair and both occupations, and so is
  `canonical`'s `e_b − e_a` against the largest PAO energy. At or below, not
  below, so that a zero density is an error too.
- **`canonical` is for the tests**: it shows the two functions are the whole
  Jacobian, and that an energy does not need it.

## What the tests show

The closed-form half: 100 seeded pairs a test (n in 5..=60, one in four diagonal), step 1e-4 along
unit directions, each input alone; the error over that adjoint's largest
element, bar 1e-6. Worst:

| Forward function | K | ε | φ | `F_ii`, `F_jj` | d | e |
|---|---|---|---|---|---|---|
| D | 2.3e-11 | 1.9e-9 | 3.9e-10 | 2.2e-8 | | |
| `dᵀ K d` | 4.4e-11 | | | | 3.4e-11 | |
| `ε_ij[PNO]` | | | | | 7.2e-9 | 1.4e-8 |
| `ΔE_PNO` | 4.2e-8 | 1.8e-9 | 1.9e-9 | 2.9e-7 | 3.2e-8 | 1.6e-8 |

The PNO count is drawn from 1 to n − 1: at n the correction is identically
zero and so is its derivative. φ is moved along whole symmetric matrices:
the forward at `diag(ε) + h V = W e Wᵀ` is the forward functions' in the
basis W.

The eigenvectors: 100 seeded D = `Q diag(n) Qᵀ` a test, n in 5..=20, the
largest occupation 1 and the gap at the cut exactly 1e-2 (wider only when
one PNO is kept), PNO energies at least 1e-2 apart, five-point central
difference at step 1e-4 but where said, bar 1e-6:

| Check | D | ε | φ |
|---|---|---|---|
| `subspace` + `canonical`, random `d̄`, `ē` (step 1e-5) | 7.3e-10 | 2.2e-9 | 1.6e-8 |
| `subspace` alone, a function of `d dᵀ` | 2.0e-8 | | |
| `absorb_fock`, `subspace`: `ε_ij[PNO]` at fixed K | 1.1e-8 | 3.0e-10 | 1.3e-8 |

For that last energy `dᵀ d̄` is symmetric to 1.1e-15 of `d̄`, the route
through `canonical` gives the same `D̄` to 2.7e-14, and dropping the
off-diagonal of `f̄` is wrong by up to 2.5 times `D̄`'s largest element.
`ΔE_PNO` of a whole pair, D following K, ε and the Fock elements, at each
pair's widest gap (no PNO at all in one pair of ten) and with PNO energies
as close as they fall: 3.8e-11 in K, 9.5e-10 in ε, 1.9e-9 in φ, 3.1e-10 in
`F_ii`, `F_jj`.

**The stencil.** The kept space expands in `h / gap`, so a two-point
difference truncates at `(h / gap)²`, 1e-4 at h = 1e-4, not at h² over the
gap. The canonical PNOs turn with the Fock block of that space besides, and
expand in `h Δε / (gap_n gap_e)`, 0.5 there where both gaps are 1e-2 and the
PAO energies 5 apart: hence their smaller step. The worst error in D:

| h | 4e-4 | 2e-4 | 1e-4 | 5e-5 | 2.5e-5 | 1e-5 |
|---|---|---|---|---|---|---|
| `subspace`, two-point | 1.1e-3 | 2.9e-4 | 7.2e-5 | 1.8e-5 | 4.5e-6 | 7.2e-7 |
| `subspace`, five-point | 5.1e-6 | 3.2e-7 | 2.0e-8 | 1.2e-9 | 1.3e-10 | 4.7e-10 |
| both functions, two-point | 7.1e-3 | 1.7e-3 | 4.3e-4 | 1.1e-4 | 2.7e-5 | 4.3e-6 |
| both functions, five-point | 9.5e-4 | 5.3e-5 | 3.2e-6 | 2.0e-7 | 1.2e-8 | 7.3e-10 |

A factor of 4 per halving at second order and 16 at fourth, down to the
rounding: all of it is the stencil's, and a wrong term would stay.
