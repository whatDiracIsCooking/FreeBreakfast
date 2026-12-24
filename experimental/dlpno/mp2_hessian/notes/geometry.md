# geometry — the four integrals along a direction

`src/geometry.rs` (#6104), checked by `tests/geometry.rs`:
`X^v = Σ_x v_x ∂X/∂x` of `frozen::Integrals`' four integrals, as matrices
contracted with nothing. `explicit_gradient` in `../../mp2_gradient` is the
same derivatives contracted.

## The surface

`IntegralsTangent::new(&integrals, origin, v)`, `origin` being
`Frozen::origin`, gives

| Field | Layout | From |
|---|---|---|
| `overlap` | `nao × nao` | `one_electron_derivative::overlap_derivative_into`, an atom at a time |
| `dipoles` | x, y, z, `nao × nao` each | formed here |
| `metric` | the packed triangle, `lower_index(K, L)` | `df_metric_hessian::metric_derivative_into`, once |
| `eri` | `lower_index(μ, ν) * naux + K`, `ν <= μ` | `host_scf`'s `three_center_derivative::derivative_into`, a coordinate at a time |

Neither packed field carries a factor off the diagonal: each is that
layout's elements differentiated. `Σ Γ (μν|K)^v`, over the packed elements
once each, is therefore Γ's gradient paired with v, Γ being `FrozenAdjoint`'s,
which holds both orders already.

## The dipoles

`fb-integrals-host` contracts the moments' first derivative
(`moment_gradient`) and has no matrix of it, and is a workspace crate, so
the matrices are formed here. A primitive pair's `⟨a|(r − O)_c|b⟩` is a
product over the axes of `s_ij`, axis c's replaced by
`m_ij = s_i(j+1) + (B − O) s_ij`. Along v, with `∂` the derivative by the
bra's centre, `∂f_i = 2a f_(i+1) − i f_(i−1)`,

    s^v = (v_A − v_B) ∂s,    m^v = (v_A − v_B) ∂m + v_B s:

moving both centres together leaves an overlap alone and adds that motion
times s to a moment about a fixed origin. So one derivative an axis is
formed, not two a coordinate, and the direction's whole matrix costs a few
dipole matrices whatever N is. No pair is screened.

## Decisions

- **A shell pair is formed once and mirrored**, so each dipole matrix is
  symmetric to the bit, as the other fields are.
- **The metric's derivative by the bra's centre is antisymmetric**
  (`(K|L)` depends on the centres' difference), which gives
  `(K|L)^v = Σ_k (v_K − v_L)_k M¹_k[K, L]`, `v_K` the velocity of K's atom.
- **`(μν|K)^v` is stored**, `(nao (nao + 1) / 2) × naux` doubles and as
  much again while it is formed: 23 MB on butane. The forward code's tensor
  is computed where it is read.
- **A coordinate v does not move is skipped** in the three-centre loop,
  the dear one.

## Results

Largest element of an error, atomic units, over h2o and h2o_dimer; host only.

| Field | (a): the four-point difference at 1e-3 bohr, bar 1e-9 | (b): contracted, relative, bar 1e-11 | A translation, bar 1e-11 |
|---|---|---|---|
| overlap | 5.0e-13 | 1.3e-15 | 0 |
| dipoles | 4.2e-12 | 6.1e-15 | 1.5e-15, S taken off the component along it |
| metric | 6.8e-12 | 2.0e-15 | 0 |
| `(μν\|K)` | 2.2e-12 | 5.8e-15 | 4.4e-16 |
