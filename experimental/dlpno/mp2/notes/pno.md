# pno — a pair's PNOs and the truncation correction

`src/pno.rs` (#5528), checked by `tests/pno.rs`. The digest's "The spaces"
and "The pipeline" (`../../README.md`) are the method; this is what the
module decided.

## Input and layout

Pair ij arrives in its domain's quasi-canonical non-redundant PAOs
(`pao::Domain`): the exchange block `K^ij_μ̃ν̃ = (i μ̃|j ν̃)`, column-major
`n × n` (`K[μ̃ + ν̃ n]`), not symmetric for i ≠ j, with `K^ji = K^ijᵀ`;
the PAO energies ε (the domain's, so the PAO Fock is `diag(ε)`); `F_ii`,
`F_jj`; and whether `i == j`. Pairs are i ≤ j.

## The pieces

- `amplitudes(k, ε, F_ii, F_jj)`: paper I's Eq. 18,
  `T_μ̃ν̃ = −K_μ̃ν̃ / (ε_μ̃ + ε_ν̃ − F_ii − F_jj)`. The same function makes
  the PNO amplitudes from `dᵀ K d` and the PNO energies.
- `contravariant(t, n, diagonal)`: `T̃ = (4T − 2Tᵀ) / (1 + δ_ij)`.
- `pair_energy(k, t, n, diagonal)`: Eq. 14, `ε_ij = Σ K T̃`. Summed over
  i ≤ j it is the MP2 correlation energy: an off-diagonal pair carries
  both ij and ji, hence the 4 and 2 and no factor ½.
- `pair_density(t, n, diagonal)`: `D = T̃ᵀ T + T̃ Tᵀ`, ORCA's
  normalization (decided by the issue), which fixes what `t_cut_pno` =
  1e-8 means. It is positive semidefinite: with `a = Tx`, `b = Tᵀx`,
  `xᵀDx = 4(|a|² + |b|²) − 4 a·b ≥ 2(|a|² + |b|²)` for i ≠ j (scaled by
  ½ for i = j, where `T̃ = T` and `D = 2T²`), so a full-rank T gives a
  positive definite D. The two products are summed and symmetrized to the
  bit.
- `Pnos::new(density, ε, t_cut_pno)`: diagonalize D, keep the natural
  orbitals of occupation `≥ t_cut_pno`, then **recanonicalize**:
  diagonalize `Uᵀ diag(ε) U` over the kept U, so `d = U W` and the PNOs
  carry their own energies, ascending. `Pnos::occupations` (kept) and
  `Pnos::dropped` are each descending; after the rotation they name the
  space, not a column of `d`.
- `Pnos::exchange(k)`: `dᵀ K d`. `Pnos::pair_energy` is the semicanonical
  pair energy in the PNOs, and `Pnos::correction(k, ε_ij[PAO], …)` is
  `ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]`.
- `pair(k, ε, F_ii, F_jj, diagonal, t_cut_pno)`: all of it for one pair,
  returning the PNOs, `dᵀ K d` (the residual's input), `ε_ij[PAO]` and
  `ΔE_PNO(ij)`. This is what `energy` (#5534) calls per pair.

## At a given count (#5750)

`Pnos::at_count(density, ε, count)` and `pair_at_count(k, ε, F_ii, F_jj,
diagonal, count)` keep the natural orbitals of the `count` largest
occupations, whatever their values: the map a gradient differentiates,
with the discrete choice frozen. Eigenvalues ascend, so a cutoff keeps a
suffix of them and is itself a count; `Pnos::new` and `pair` are that count
handed to the same body, and the two agree to the bit (`tests/pno.rs`, 200
seeded pairs at four cutoffs, one of them above every occupation). A count
that splits a degenerate pair of occupations is taken as given: which of
the two is kept is then the eigensolver's choice, and the caller's to
avoid.

## Decisions

- **A zero cutoff keeps every natural orbital**, a rounding-negative
  occupation included, so `Thresholds::zero()` gives n_pno = n whatever
  the rank of D; any positive cutoff keeps exactly the occupations `≥` it.
- **Recanonicalization is required, not cosmetic.** The semicanonical
  pair energy is invariant to a rotation of the virtuals only when the
  Fock block stays diagonal in the rotated basis; the natural orbitals
  themselves do not diagonalize it. With the rediagonalization,
  `ΔE_PNO` at a zero cutoff is zero to rounding.
- **Precondition**: every denominator is positive (`2 min ε > F_ii +
  F_jj`), a `debug_requires`; a real domain's virtual energies are
  positive and `F_ii` negative.

## What the tests show

200 seeded pairs per test, n uniform in 5..=60, `K` uniform in ±0.1,
ε uniform in (0.05, 5), `F_ii` in (−2, −0.3); one pair in four diagonal
(K symmetric, `F_jj = F_ii`). The bar is 1e-12 throughout (`O(n u)` for
orthogonal factors of a backward-stable eigensolver, about 1e-14 at
n = 60). Measured worst cases:

| Check | Worst |
|---|---|
| zero cutoff: `|ΔE_PNO| / |ε_ij|` | 5.5e-15 |
| zero cutoff: `max |dᵀd − 1|` | 8.4e-15 |
| any cutoff (1e-8, and one between two drawn occupations): `max |dᵀd − 1|` | 9.8e-15 |
| any cutoff: `max |dᵀ diag(ε) d − diag(e)| / max ε` | 3.6e-15 |

Also checked: occupations non-negative and descending, kept `≥` the
cutoff and dropped below it, and the split where it was drawn; the pair
ji (`Kᵀ`, `F_ii ↔ F_jj`) has ij's pair energy and density; for i = j, T
is symmetric to the bit and D equals `2T²` and commutes with T to 1e-12
relative; a 1×1 block's pair energy is `−2K²/Δ` (i ≠ j) or `−K²/Δ`
(i = j) to 4 ulp.

Not gated (the issue): that `ΔE_PNO` shrinks monotonically as the cutoff
falls. Pair by pair it need not, since dropping a natural orbital and
recanonicalizing the rest changes the kept PNOs' energies, and so their
amplitudes, as well as removing one.
