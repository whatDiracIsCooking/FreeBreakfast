# residual — the whole residual, backwards

`src/residual.rs`, checked by `tests/residual.rs` (#6221). It holds no
equation of its own: `../../README.md`, "The CCSD gradient", "The residual
backwards", is `own_terms`', `fock`'s, `ring`'s, `singles`' and `dress`'
together, in the order the forward's two passes leave.

## The two passes

`Equations::residual` dresses every pair and takes its parts, then couples
them. `Point::new` is that first pass at one t, kept: it does not depend on
the multipliers, so the Λ iterations make it once. Backwards:

1. every strong pair's `Λ_p` through `fock_term` and `ring_term`, every
   `λ_i` through the singles residual, onto every pair's parts; then
   `hole_fock_adjoint`, once, over the sum.
2. every pair, weak ones too, dressed again: its parts, its own terms, then
   the dressing, whose `t̄_k^a` goes through the carries and whose `j̄` into one
   `X̄`. Every LMO's second set the same way, its `F̃̄_ai` being `λ_i` and the
   rest zero. `coulomb_adjoint` last, `X̄` being whole.

Each pass is one accumulator a task over every n-th set, n the pool's
threads, summed in order: a rerun on as many threads is the same to the bit.

## The two calls

| | `transpose` | `adjoint` |
|---|---|---|
| `Jᵀ λ`, a weak pair's `t̄` in it | yes | yes, to rounding |
| the overlaps, every space's `f̄`, `F̄_ij`, the slabs of `X` | | returned |
| each undressed set's `B̄` and `j̄` | | to the sink |

**The sink** is `Fn(&mut S, Set, BlocksAdjoint, &[f64])` over one state a
task, the last argument the unfitted X behind that set's `j`: what
`blocks::blocks_adjoint` takes beside the source and the space. The set is
dropped when it returns, so no more than a set a task is alive; every
undressed adjoint together would be the size of the blocks (4.3 GB on C16 by
#6221's count). What the caller adds before unfitting, the energy's `B̄_kc`,
it adds there.

## Decisions

- **`Point` is a type and the two are its methods**, where #6221 wrote
  functions of `(equations, t, λ)`: it saves the iterations a third of a
  residual each.
- **F̄_ij is not symmetrized here**, nor any `f̄`: other terms add to both
  first, and `spaces::orbitals_adjoint` takes `sym(f̄)`.
- **A diagonal pair's `t̄_ii` is not symmetrized** either; the Λ equations
  take its symmetric part.
- **A task that meets `f_cut` above zero returns `fock_term_adjoint`'s
  error.**

## Results

`⟨λ, dR⟩` at seeded t (elements to 0.05) and λ (to 1) along one random
direction an input, against the four-point difference of
`Equations::residual`; relative to the derivative, bar 1e-9:

| | the seeded system | h2o, zero thresholds | h2o_dimer, `t_cut_pairs` 1e-3 |
|---|---|---|---|
| `t1` | 2.3e-14 | 1.1e-12 | 1.4e-13 |
| `t2`, strong and weak apart | 1.1e-13 | 6.2e-15 | 1.7e-13 |
| the undressed blocks, pairs' and second sets' apart | 1.6e-13 | 1.2e-12 | 3.5e-13 |
| `F_ij` | 1.8e-13 | 3.1e-13 | 2.1e-13 |
| the slabs of X | 5.0e-13 | 1.9e-12 | 5.9e-14 |
| the overlaps, three kinds apart | 8.1e-13 | 5.4e-13 | 4.7e-12 |
| the spaces' Fock blocks | 8.7e-13 | 3.0e-12 | 8.6e-14 |

The difference is exact: no input enters with a power above four, kept apart
as they are there. `transpose` is `adjoint`'s amplitudes within 1e-13 of the
largest element.

Time beside one residual's, at converged amplitudes and the default
thresholds, `f_cut` 0, host, 2 threads of a 4-core cloud box other work was
running on, the middle of three:

| | residual | `Point::new` | `transpose` | `adjoint` |
|---|---|---|---|---|
| h2o_dimer | 0.045 s | 0.020 s | 0.13 s | 0.21 s |
| butane | 0.72 s | 0.24 s | 1.7 s | 2.7 s |

So an iteration of Λ is two to three residuals.
