# pairs_adjoint — the pair stage backwards, to first order

`src/pairs_adjoint.rs`, checked by `tests/pairs_adjoint.rs` (#6596). It has no
equation of its own: it is `../../ccsd_gradient/src/pairs.rs`'s steps in their
order, each its module's tangent. The method is `../../README.md`, "The CCSD
Hessian", "The pair stage backwards, to first order".

## The surface

| | What | Made |
|---|---|---|
| `Point::new(frozen, inputs, like, stage, multipliers)` | the reverse pass at rest, down to every space's `S̄`, `f̄` and `Q̄` | once a reference |
| `point.tangent(inputs_v, stage_v, (reverse, along), multipliers_v, response)` | a `PairsAdjoint`, each field its derivative | once a direction |
| `MultipliersTangent { lambda: Option<&Amplitudes>, weak }` | `λ^v`; `(&solved).into()` of `lambda::solve`'s answer | |

One direction, end to end:

    stage_v  = pair_stage_tangent(.., inputs_v)
    t_v      = amplitudes::solve(residual_point, stage_v.inputs(), &stage_v.weak_exchange, ..)
    along    = residual_point.along(&t_v.t, Some(stage_v.inputs()))
    λ_v      = lambda::solve(reverse, along, &multipliers.weak, ..)
    out      = point.tangent(inputs_v, stage_v, (reverse, along), (&λ_v).into(), Response::default())

`residual_point`, its `reverse` at λ and `point` are the reference's, for every
direction. **The interchange** has `lambda: None` and
`weak = lambda::weak_tangent(reverse, along, &multipliers.weak, &source.t2)`,
`source` being `lambda::source`'s, and adds
`Σ ⟨s_i, t_i^x⟩ + Σ_{p strong} ⟨s_p, t_p^x⟩`.

## The steps

| Step | From |
|---|---|
| the residual at `[λ, λ^v]`, a set at a time | `Reverse::adjoint_tangent` |
| the strong pairs' energy into the set's `[B̄, B̄^v]` and the overlaps | `energy::pair_energy_adjoint_tangent` |
| the set through its fit: the integrals, the metric, `Q̄^v` | `blocks::blocks_adjoint_tangent` |
| the Coulomb vector's slabs | `blocks::slab_adjoint_tangent` |
| the overlaps and Fock blocks: `Q̄^v` whole, `S̃̄^v`, `F̃̄^v` | `spaces::orbitals_adjoint_tangent` |
| a pair's chain, both cuts, its own energy and multiplier | `pno::pair_adjoint_tangent` |
| its domain, its exchange block | `mp2_hessian`'s `domain_adjoint`, `local_fit` |

## Decisions

- **The multipliers' tangent is an argument**, no solve is inside, so one
  function serves `hessian_vector` and `interchange`.
- **The antisymmetric parts are errors above 1e-6**, `mp2_hessian`'s bound and
  its reasons, each over the larger of the tangent's own terms and the
  gradient's. At `λ^v` left out nothing makes them vanish and they are only
  reported: the domains' and the cuts' tangents have no turn within what is
  kept, forwards as backwards, so the pairing holds with no symmetry
  (check (c)).
- **The dropped pairs are not here.** `pairs_adjoint` has none either:
  `crude`'s pass is over the orbital stage's inputs and is added to that
  stage's adjoint, in `hessian_vector`.
- **The answer is the gradient's `PairsAdjoint`**, as `lambda::solve`'s is its
  `Multipliers`; its diagnostics are the tangents'.

## Results

h2o_dimer, t and λ solved again to 1e-12 at every displaced point, the steps
`pair_stage.md`'s. The largest error of any of the seven adjoints over its
largest element, bar 1e-7:

| moved | defaults | `t_cut_pairs` 1e-3 |
|---|---|---|
| `(i μ̃\|K)` | 3.8e-8 | 3.0e-8 |
| `(μ̃ ν̃\|K)` | 1.3e-8 | 4.6e-9 |
| `(i j\|K)` | 1.4e-8 | 4.6e-9 |
| S̃ | 1.1e-9 | 1.1e-9 |
| F̃ | 5.3e-8 | 5.3e-8 |
| `F_ij` | 9.8e-9 | 1.5e-8 |
| the metric | 1.1e-8 | 1.1e-8 |
| all | 3.7e-9 | 3.4e-9 |
| the nuclei | 7.1e-9 | 9.5e-9 |

Left out of the tangent, along all the inputs and along the nuclei:

| | defaults | 1e-3 |
|---|---|---|
| the pairs' PNO response | 5.8e-2, 0.72 | 5.8e-2, 0.70 |
| the singles spaces' | 7.0e-3, 6.1e-2 | 5.4e-3, 8.4e-2 |
| the weak pairs' multipliers' | 2.0e-4, 2.0e-3 | 2.4e-3, 3.2e-3 |

The antisymmetric parts, the worst of every direction, bar 1e-8: over the PNOs
3.9e-12, over the singles spaces 4.1e-11, the domains' 3.9e-12, the fitted
sets' 6.6e-16. With `λ^v`'s doubles set to zero every direction is refused.

`⟨a, H b⟩ = ⟨b, H a⟩` to 3.5e-12, a along all the inputs and b the nuclei; and
the pass at `λ^v = 0` with the sources' `⟨s^b, t^a⟩`, more than the whole there,
is `⟨a, H b⟩` to 8.6e-12.

Planted, each refused at the first direction: the slabs' adjoints at rest left
out of the Coulomb vector's (0.033 over a singles space), `t^v` left out of the
energy's part (0.17 over a pair's PNOs).

The check takes 7 minutes, host, 2 threads: 72 displaced points, each two
solves and a reverse pass.
