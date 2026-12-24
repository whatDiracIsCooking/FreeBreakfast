# pair_stage — the pair stage to first order, up to the residual's inputs

`src/pair_stage.rs`, checked by `tests/pair_stage.rs` (#6593). It has no
equation of its own but the weak pairs' `E_weak^v`; the rest is
`../../mp2_hessian`'s `domain` and `local_fit`, and `pno`, `spaces` and
`blocks` here, in the order of `../../ccsd_gradient/src/frozen.rs`'
`pair_stage`. The method is `../../README.md`, "The CCSD Hessian", "The spaces
to first order".

## The surface

`pair_stage_tangent(frozen, inputs, like, stage, inputs_v) ->
Result<PairStageTangent>`. `inputs_v` is a `PairInputsTangent { mp2, like }`:
the MP2 pair stage's five and `(μ̃ ν̃|K)^v` with `(i j|K)^v`. Its `slabs(inputs)`
and `source(&slabs)` are the `source_v` of `blocks`' functions.

| Field | What | Read by |
|---|---|---|
| `pairs[p]` | `domain`, `fit`, `fitted` (`K^v`), `input` (`k^v`, `φ^v`, `F_ii^v`, `F_jj^v`), `spaces` (the density's tangent and both cuts) | the adjoint's tangent |
| `orbitals` | `Q^v` of every space | the same |
| `overlaps` | `S^{x,y,v}`, every whole `f^v` | the residual |
| `blocks`, `single_blocks` | `B^v` and `L^v` of the pairs' and the LMOs' sets | the residual |
| `lmo_fock`, `slabs` | `F_ij^v`, the singles' `(i c\|K)^v` | the residual |
| `weak_exchange` | a weak pair's `(dᵀ k d)^v`, empty for a strong one | `t_w^v` |
| `e_weak`, `delta_e_pno` | `E_weak^v` and `ΔE_PNO^v` | the energy's derivative |

`inputs()` is the `residual::InputsTangent`. `j^v` is not here, X being the
amplitudes'.

## Decisions

- **`E_weak^v` is `pao_energy`'s partials along the pair's input**, as
  `mp2_hessian::pno::correction_tangent` has `ΔE_PNO^v` from `correction`'s: no
  kept space is in it.
- **Nothing of the stage's solution is read**, so `Point::unsolved` will do.
- **`F_ij^v` and `Q^v` are copies** of `inputs_v`'s and the cuts': the result
  is whole without its arguments, and small beside the blocks.

## The comparison

The spaces' bases are not the forward's, so what is differenced is what the
frame drops out of, over the reference's PAO overlaps S̃: `S̃ Q k Qᵀ S̃`, the same
of f and of every overlap. The blocks turn in K as well: each is multiplied over
K with the same set's `(k c|K)`, virtual indices on two seeded vectors `Qᵀ S̃ w`.
`E_weak` and `ΔE_PNO` are one kind, the error over the larger of the two:
`ΔE_PNO^v` is 1e-6 to 1e-5 Eh here, a difference of energies whose rounding over
the step is up to 3e-12, so of itself it is met to 1e-6 at worst. The pairing
sees it with no difference.

## Results

h2o_dimer, 9 weak pairs of 36 at the defaults, 7 of 27 at `t_cut_pairs` 1e-3.
The largest error of any kind over its largest element, bar 1e-7; and the
pairing with `pairs_adjoint` at the converged t and λ, relative, bar 1e-8:

| moved | step | defaults | 1e-3 | pairing, both |
|---|---|---|---|---|
| `(i μ̃\|K)` | 1e-4 | 2.3e-8 | 2.3e-8 | 2.3e-15 |
| `(μ̃ ν̃\|K)` | 1e-4 | 5.0e-11 | 5.0e-9 | 3.2e-15 |
| `(i j\|K)` | 1e-4 | 7.9e-11 | 8.0e-12 | 6.7e-16 |
| S̃ | 1e-3 | 2.7e-8 | 3.4e-9 | 5.1e-14 |
| F̃ | 2e-3 | 4.2e-8 | 4.2e-8 | 8.7e-15 |
| `F_ij` | 1e-2 | 6.5e-9 | 6.4e-9 | 1.9e-15 |
| the metric | 6e-5 | 6.0e-8 | 6.0e-8 | 1.1e-14 |
| all | 1e-4 | 9.7e-9 | 1.1e-8 | 5.5e-15 |
| the nuclei, a seeded displacement | 1e-3 bohr | 6.2e-8 | 1.2e-8 | |

Each step is where the stencil's truncation, h⁴, and the rounding, 1/h over
the smallest occupation gap, meet: at three times the slabs' 1e-4 the first is
4.8e-7, at a third the second is 1.3e-7.

The pairing holds t's coefficients still in the moving spaces and lets a weak
pair's move by its own equation:
`E_weak^v + ΔE_PNO^v + ∂E_CCSD + ⟨λ, R^v⟩`.

Taken out by hand, each fails every test: `φ^v` in `E_weak^v` (energies off by
1.9e-2 and 7.5e-2, the pairing by 5e-4 and 3e-2), the singles spaces' `Q^v` (2.9),
their share of the slabs (0.44, the pairing 1.6e-6), `T_D^v` in the cuts (3.0).
