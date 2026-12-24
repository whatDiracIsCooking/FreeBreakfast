# dress — the T1 dressing and its Coulomb vector, backwards

`src/dress.rs`, checked by `tests/dress.rs` on the undressed blocks of
`tests/common/`'s seeded system (#6203). It reverses `../../ccsd/src/dress.rs`
(`../../ccsd/notes/dress.md`); the equations are `../../README.md`, "The CCSD
gradient", "The dressing backwards".

## The surface

| Forward | Reverse | From, to |
|---|---|---|
| `dress` | `dress_adjoint` | B̃̄, F̃̄ to `t̄_k^a` in the pair's space and `j̄`, and to B̄, F̄ |
| `fitted_coulomb` | `fitted_coulomb_adjoint` | one pair's `j̄` into `X̄` |
| `coulomb` | `coulomb_adjoint` | `X̄` to each LMO's `t̄` and its slab's adjoint |

`dress_adjoint` returns `t̄` and `j̄` and adds the undressed blocks' and Fock
blocks' adjoints to its `Option`, `j̄` to their `BlocksAdjoint::coulomb`. The order for a
caller: every pair and every second set through the first two, `X̄` summed
over them all, then `coulomb_adjoint` once. `t̄_k^a` goes on through
`spaces::singles_in_pair_adjoint` or `singles_in_single_adjoint`.

## Decisions

- **The dressed set is an argument**, not made again: its caller has it, the
  adjoints it passes having come from it. `B̃_ke`, `F̃_ke` and `F̃_kc = F'_kc`
  are read from it, and `F'_ac = F̃_ac + Σ_k t_k^a F'_kc` is step 3 undone, so
  no line of the mean field is written a second time. W, V and j are formed
  again; a dressed set does not hold them.
- **The undressed Fock blocks are no argument**: the dressing is linear in
  them.
- **No shortcut at zero singles.** `t̄` is not zero there, and neither is `X̄`.
- **`F̄_kc` and `F̄_ae` are given back too**, of blocks that are zero before
  the dressing: `adjoint::FockAdjoint` says nothing reads them.
- **`None` is the Λ iterations' path**, `t̄` and `j̄` to the bit. It leaves out
  four of the seven products of `naux n² n_occ` size: V, and the three into
  B̄ of that size.

## Results

Four-point stencil at a step of 1/8, each array moved alone, every pair of the
system with an orbital and every LMO's second set, at seeded singles and X up
to 0.05, at either one zero, and at both zero, where the forward returns its
arguments. The largest error over `Σ |x̄ v|`, bar 1e-10, rounding over the step
(the dressing is cubic in the singles):

| | B, five blocks | F, four | t | X |
|---|---|---|---|---|
| singles or X not zero | 5.4e-16 | 4.5e-14 | 2.3e-15 | 9.7e-15 |
| both zero | 3.5e-16 | 5.7e-15 | 2.6e-15 | 2.5e-15 |

`coulomb`: t 2.4e-16, the slabs 5.4e-16.
