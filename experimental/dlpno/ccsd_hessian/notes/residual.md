# residual — the whole residual to first order, both ways

`src/residual.rs`, checked by `tests/residual.rs` (#6590). It holds one
equation of its own, the metric's share of `X̄^v`; the rest is `own_terms`,
`fock`, `ring`, `ring_adjoint`, `singles`, `dress` and `spaces`, in the order
of `../../ccsd_gradient/notes/residual.md`. The method is `../../README.md`,
"The CCSD Hessian", "The residual to first order, both ways".

## The surface

| | What | Made |
|---|---|---|
| `Point::new(equations, t)` | the residual's first pass, every set dressed | once a t |
| `point.residual_tangent(t_v, inputs_v)` | `R^v`; with `None` for the inputs, `J t_v` | once a product |
| `point.reverse(λ)` | a `Reverse`: the reverse pass at λ, kept; `value()` is `Point::adjoint`'s | once a λ |
| `point.along(t_v, inputs_v)` | an `Along`: the first pass's tangent | once a direction |
| `reverse.transpose_tangent(along, λ_v)` | `(Jᵀ λ)^v`; with `None` for λ, `(Jᵀ)^v λ` | |
| `reverse.adjoint_tangent(along, λ_v, state, sink)` | that and every input's adjoint's tangent | |

`InputsTangent` is what the pair stage gives: `blocks::blocks_tangent` of
every pair's set and every LMO's, `spaces::overlaps_tangent`, `F_ij^v` and the
slabs'. `t_v` has a weak pair's doubles as well, so

- the first-order amplitudes' right-hand side is `residual_tangent` with
  `t_w^v` alone in `t_v`, and every input; their operator is the same call
  with the weak pairs' at zero and `None`;
- the multipliers' source is `transpose_tangent` with `None`, plus the
  energy's.

**The sink** is `Fn(&mut S, Set, [BlocksAdjoint; 2], [&[f64]; 2])`: a set's
undressed `[B̄, B̄^v]`, `[j̄, j̄^v]` in their `coulomb`, and `[X, X^v]`, which are
`blocks::blocks_adjoint_tangent`'s arguments but for the source and the space.
The two are the caller's to add the energy's to.

## The Coulomb vector

`blocks_tangent` returns no `j^v`, X^v being made here:
`fitted_coulomb_tangent` gives it, L's share in it. Backwards the metric has
a share too:

    X̄^v = Σ 2 L⁻ᵀ (j̄^v − L^vᵀ L⁻ᵀ j̄),

one sum over every set, whole before `coulomb_adjoint_tangent` takes it with
`X̄`. The sink's `j̄^v` is before this step, as `blocks_adjoint_tangent` has its
own.

## Decisions

- **The zero-order reverse is the tangent's code** along λ alone, from no
  adjoints: the reverse is linear in λ, so its derivative there is itself. It
  is `ccsd_gradient`'s to 1e-13, every array of it.
- **`Point` keeps every dressed set and `Reverse` every set's adjoints**, the
  dressed and the undressed: one and two copies of the blocks, for all the
  directions. What moves with the direction is made a set at a time and
  dropped, so `Along` has the pairs' parts and no block, and the reverse
  dresses `B̃^v` again.
- **The own terms are `residual_tangent`'s alone** and `along` leaves them
  out: the reverse does not read them.
- **`own_terms`' two carries are not replaced by `MovingBases`'**: that owns
  its arrays, and each call would copy both of its arguments in.

## Results

Four-point differences at 2.5e-3 at seeded t and λ; the largest error over
the array's largest element, `R^v`'s and the reverse's, bar 1e-7:

| moved | the seeded system | h2o, zero thresholds | h2o_dimer, `t_cut_pairs` 1e-3 |
|---|---|---|---|
| `t_i` | 5.8e-13, 5.1e-13 | 5.3e-12, 1.3e-11 | 5.6e-12, 2.8e-11 |
| `t_ij`, strong | 3.6e-13, 7.6e-13 | 6.4e-13, 6.9e-12 | 5.9e-13, 6.0e-12 |
| `t_ij`, weak | 3.8e-12, 9.5e-12 | none | 2.9e-12, 2.8e-11 |
| λ | 1.9e-13 | 5.2e-12 | 3.2e-12 |
| the blocks, pairs' and LMOs' apart | 1.7e-13, 1.9e-13 | 2.5e-12, 3.6e-12 | 1.3e-12, 4.8e-12 |
| every set's L | 6.7e-12, 1.2e-11 | 1.3e-10, 1.5e-10 | 3.4e-11, 7.9e-11 |
| the overlaps, three kinds apart | 1.2e-12, 8.9e-13 | 5.6e-11, 1.3e-9 | 4.7e-11, 1.5e-9 |
| the spaces' Fock blocks | 3.0e-13, 2.4e-13 | 2.4e-12, 2.9e-12 | 3.3e-12, 2.6e-12 |
| `F_ij` | 3.3e-13, 5.7e-13 | 3.1e-12, 4.1e-12 | 3.5e-12, 8.5e-12 |
| the slabs of X | 5.3e-13, 5.9e-13 | 4.3e-12, 7.4e-12 | 8.1e-12, 8.8e-12 |
| all | 1.4e-10, 8.9e-10 | 6.4e-11, 1.8e-10 | 1.4e-10, 5.4e-10 |

**Through the fit**, the seeded system with its integrals, metric, orbitals,
`S̃`, `F̃`, `F_ij`, t and λ all moving, the inputs' tangents from `blocks` and
`spaces` and the sink's sets through `blocks_adjoint_tangent`: 3.6e-11 and
1.6e-10. The K frame there is the symmetric one, whose `L^v` is no triangle.
`⟨λ, J x⟩ = ⟨Jᵀ λ, x⟩` to 3e-16 of itself.

L is moved by `L N`, N a lower triangle of norm about one. Elements moved in
proportion to L's own, which its condition number multiplies, left the
stencil's truncation at 1.1e-7 on the dimer.

Taken out by hand, each fails: L's share of `X̄^v` by 1.4 of the largest
element, `F_ij^v` by 1, the zero-order ring adjoints, their tangents in their
place, by 0.36.

Time on h2o_dimer in the table's setting, host, 2 threads of a 4-core cloud
box other work was running on, the middle of three: the residual 23 ms,
`Point::new` 14 ms, `J x` 49 ms, `reverse` 0.19 s, `along` and
`adjoint_tangent` 0.2 s. So `J x` is two residuals, and the tangent of the
reverse costs what the reverse does here.
