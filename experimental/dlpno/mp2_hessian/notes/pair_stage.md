# pair_stage — the pair stage to first order

`src/pair_stage.rs`, checked by `tests/pair_stage.rs` (#6112). The method is
`../../README.md`, "The Hessian", "The frames" and "The forward tangents";
what is differentiated is `../../mp2_gradient/notes/frozen.md`'s
`pair_stage`.

`pair_stage_tangent(frozen, inputs, stage, inputs_v)`, per pair in the
forward's order:

    domain_tangent               T_D^v, φ^v
    PairFit, exchange_block_…    K^v
    here                         k^v = T_Dᵀ (K^v T_D + K T_D^v) + T_D^vᵀ K T_D
    amplitudes_tangent           t^v, D^v
    pnos_tangent                 d^v, f^v, (dᵀ k d)^v
    here                         Q^v = T_D^v d + T_D d^v
    correction_tangent           ΔE_PNO^v

then over every pair's partners
`S^v = Q^pᵀ (S̃^v Q^q + S̃ Q^{q,v}) + Q^{p,v}ᵀ S̃ Q^q`, `solve_tangent` and
`energy_tangent`.

## The surface

- `PairInputsTangent`: `slabs`, one array an LMO in its slab's layout;
  `pao_overlap` and `pao_fock`, `S̃^v` and `F̃^v`; `fock`, `F_ij^v`; `metric`,
  the packed `V^v`. `P̃^v` is not among them: the pair stage does not read
  `P̃`.
- `PairStageTangent`: per pair a `PairStateTangent` (the domain's tangent and
  cut, the fit with its factor, `K^v`, the PNO stage's input tangent, the
  semicanonical amplitudes and density, the PNOs' tangent and cut, `Q^v`),
  the equations' tangent, `T^v`, and the two energies' derivatives. It owns
  everything.

## Decisions

- **The first-order residual is converged to the forward's 1e-13**, not a
  fraction of the right-hand side: for a unit direction the two are of one
  size.
- **`K^v`, `f^v`, `T^v` and `Q^v` are in the transported frames**, not the
  derivatives of the stage's own bases, and only what the frame drops out of
  can be differenced.
- **`PairFit` is made once a direction**, kept for the way back. It does not
  depend on v; a pair's is `n_aux² + 2 n_aux n_pao` numbers.

## What the tests show

The harness's reference points, one seeded direction in each input alone, of
those an orbital stage can make. The four-point difference of `pair_stage`,
error over the largest element of the tangent over all pairs, the worst of
the five directions, bar 1e-6; `dE` against `pairs_adjoint`'s pairing, bar
1e-8:

| Point | `Q T Qᵀ` | `Q f Qᵀ` | `K` | E | pairing |
|---|---|---|---|---|---|
| h2o, zero | 4.8e-10 | 1.6e-9 | 1.1e-10 | 1.1e-10 | 4.4e-15 |
| h2o, defaults (nothing dropped) | 4.8e-10 | 1.6e-9 | 1.1e-10 | 1.1e-10 | 4.4e-15 |
| h2o_dimer, zero | 4.2e-10 | 1.9e-9 | 1.2e-10 | 2.7e-10 | 2.5e-14 |
| h2o_dimer, defaults | 6.8e-9 | 7.7e-8 | 1.3e-10 | 2.9e-10 | 2.6e-15 |
| butane, defaults | 1.0e-7 | 6.3e-7 | 3.5e-10 | 2.2e-9 | 6.2e-13 |

**The reference's rounding is what limits it**, not its truncation: a
displaced stage's PNOs carry the rounding of D over the occupation gap, 1e-9
to 7e-9 on butane, and the difference divides that by h. Two choices keep it
below the bar.

- *`Q T Qᵀ` and `Q f Qᵀ` are compared as `S̃ Q T Qᵀ S̃`*, S̃ the reference's
  at every step. Element by element over the redundant PAOs Q is as large as
  `s^{-½}`, over a thousand, along a domain's near-null combinations, and the
  bare `Q T Qᵀ` errs by 2.9e-4 on butane along the slabs, at any occupation
  gap: 9.2e-5 at `t_cut_pno` = 1e-5, whose gaps are 1e-5. `S̃ Q` is at most
  one and of Q's rank.
- *Each input takes the widest step its truncation allows.* Butane at the
  defaults, `Q f Qᵀ`:

| Input | h = 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|
| slabs | 1.2e-6 | **1.0e-7** | |
| `S̃` | 2.2e-6 | **2.2e-7** | |
| `F̃` | 1.2e-5 | **6.3e-7** | |
| `F_ij` | 2.2e-5 | 2.3e-6 | **3.1e-7** |
| metric | **5.6e-7** | 3.1e-5 | |

The metric's 3.1e-5 at 1e-4 is truncation, K itself being off by 1.9e-6.
