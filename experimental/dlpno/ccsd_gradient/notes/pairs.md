# pairs — the pair stage, backwards

`src/pairs.rs`, checked by `tests/pairs.rs` (#6225). The method is
`../../README.md`, "The CCSD gradient"; the forward is `frozen.md`'s pair
stage, and `../../mp2_gradient/notes/pairs.md` the MP2 one this extends.

## The surface

`pairs_adjoint(frozen, inputs, like, stage, multipliers, response) ->
Result<PairsAdjoint>`: `stage` is `pair_stage(frozen, inputs, like, ..)`,
`multipliers` `lambda::solve` of its equations at its amplitudes. The result
is what `orbitals::orbitals_adjoint` takes: `source` (`SourceAdjoint`, the
three integral sets and the metric), `paos` (`S̃̄`, `F̃̄`; `coefficients` zero)
and `fock` (`F̄_ij`, symmetric), with one `PairDiagnostics` a pair.

`Response` is what may be left out, for the study: `pno` (`pno::Response`,
the pairs' PNOs and the singles spaces each) and `weak`, the weak pairs'
multipliers. The default leaves nothing out.

## The order

1. `residual::Point::adjoint` at λ. Its sink takes each undressed set as it
   is made: a strong pair's gets the energy's `B̄_kc`
   (`energy::pair_energy_adjoint`, whose overlaps go beside it), and
   `blocks::blocks_adjoint` takes it to the integral sets, the metric and
   its space's `Q̄`. No set outlives its call.
2. The slabs the Coulomb vector read: `blocks::slab_adjoint`, no fit.
3. `spaces::orbitals_adjoint`, once: every overlap's and Fock block's adjoint
   to `Q̄`, `S̃̄` and `F̃̄`. Now every `Q̄` is whole.
4. Per pair: `pno::pair_adjoint`, a diagonal one with its LMO's singles
   space, a weak one with its multiplier; `pao::invariant_domain_adjoint`
   from `T̄_D` and the whole `φ̄`; `local_fit::exchange_block_adjoint` from `K̄`.

`F̄_ij` is the residual's, each weak pair's `−⟨λ_w, t_w⟩` on `F_ii` and on
`F_jj`, and what `pair_adjoint` returns for them, symmetrized at the end.

## Decisions

- **A loose solve is refused.** `dᵀ d̄` over a pair's PNOs and over a singles
  space, and a domain's rotation, are symmetric at converged t and λ alone;
  above `mp2_gradient::pairs::ASYMMETRY`, 1e-8 relative, the call is
  `Error::numerical`, naming the pair. At 1e-5 in either residual
  h2o_dimer's first pair has 3.6e-6 (t) and 1.1e-6 (λ).
- **M's asymmetry has the same bound**, though it is rounding at any t and λ:
  it is about the code and not the solve.
- **A response that is off loosens only what it breaks.** Without a weak
  pair's multiplier that pair's `dᵀ d̄` is not symmetric, nor its domain's
  rotation; without a PNO response the domain's rotation is not, and `dᵀ d̄`
  still is. The checks that do not apply are skipped, their numbers returned.
- **One accumulator a task**, as in `residual` and in the MP2 stage, over the
  sets and then over the pairs: a rerun on as many threads is the same to
  the bit.

## Results

One seeded direction an input, the others held; the four-point difference at
1e-4, 1e-5 for the metric, both residuals at 1e-12; relative error, bar 1e-6.
In brackets with both spaces' PNO response off:

| | h2o_dimer, defaults | h2o_dimer, `t_cut_pairs` 1e-3 | butane, defaults |
|---|---|---|---|
| `(i μ̃\|K)` | 2.2e-10 (1.1e-2) | 2.8e-10 (3.8e-2) | 2.3e-9 (9.5e-3) |
| `(μ̃ ν̃\|K)` | 1.5e-10 | 3.1e-10 | 6.3e-10 |
| `(i j\|K)` | 5.4e-10 | 1.7e-10 | 1.2e-9 |
| `S̃` | 2.9e-11 (6.4e-4) | 1.5e-11 (4.4e-4) | 2.2e-10 (1.2e-3) |
| `F̃` | 3.7e-10 (5.7e-2) | 6.1e-10 (4.8e-2) | 3.4e-9 (4.5e-3) |
| `F_ij` | 2.9e-10 (8.6e-5) | 7.2e-10 (2.9e-4) | 3.5e-10 (5.5e-4) |
| metric | 4.6e-11 (1.0e-3) | 1.9e-11 (7.4e-4) | 1.7e-9 (2.4e-3) |
| antisymmetric part of `dᵀ d̄` | 9.5e-13 | 9.6e-13 | 1.8e-12 |
| of `d_iᵀ d̄_i`, the singles spaces' | 2.2e-11 | 3.2e-11 | 1.6e-11 |
| of a domain's rotation | 8.3e-13 | 1.0e-12 | 5.9e-13 |
| of M | 3.9e-16 | 3.7e-16 | 5.6e-16 |
| smallest `n_a − n_x`, pairs | 3.9e-8 | 5.3e-8 | 2.5e-8 |
| singles spaces | 5.9e-9 | 5.9e-9 | 1.4e-9 |

The PNOs are not made from `(μ̃ ν̃|K)` or `(i j|K)`, so those two do not see
the response at all; on butane every other input misses the bar without it.

Without the weak pairs' multipliers:

| | h2o_dimer, defaults | h2o_dimer, `t_cut_pairs` 1e-3 | butane, defaults |
|---|---|---|---|
| `(i μ̃\|K)` | 6.0e-4 | 9.0e-3 | 3.2e-4 |
| `S̃` | 1.0e-5 | 1.3e-4 | 1.7e-7 |
| `F̃` | 1.3e-4 | 5.2e-3 | 4.9e-5 |
| `F_ij` | 1.4e-4 | 2.6e-3 | 1.2e-4 |
| metric | 3.2e-5 | 9.0e-5 | 1.1e-4 |

Only butane's `S̃` direction would pass the bar without them.

Butane's case is 28 pair stages, some eight minutes on two threads of a 4-core
cloud box other work was running on.
