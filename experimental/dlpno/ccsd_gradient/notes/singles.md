# singles — the singles residual, backwards

`src/singles.rs`, checked by `tests/singles.rs` on the seeded system (#6213).
The method is `../../README.md`, "The CCSD gradient", "The residual
backwards"; the forward is `../../ccsd/notes/r1.md`'s.

## Two steps, last first

1. `singles_residual_adjoint`, for each LMO i, from `λ_i`: `S^{i,p}ᵀ λ_i` into
   i's column of every pair p whose list holds i, `λ_i r_pᵀ` into `S̄^{i,p}`,
   and `λ_i` itself into `F̃̄_ai`.
2. `parts_adjoint`, for each pair once every LMO is in, through the forward's
   `M^K_d = Σ_c B_kc u^e_dc`, made again, and its adjoint
   `M̄_d = Σ_a B̃_ad ρ_a − Σ_m B̃_em r̄[d, m]`, `ρ = r̄[:, i]`. Both ends of an
   off-diagonal pair, i = e and k the other; a diagonal pair has one.

## Which array each term is in

- **`F̃̄_ai` belongs to the second dressed set**, LMO i's: the diagonal pair's
  blocks in i's singles space. That set has nothing else in its adjoint, and
  end 0 alone; pair ii's own set, in its PNOs, has no `F̃̄_ae` at all.
- **The singles are not read here.** They are in the dressed blocks, and
  their adjoints come out of the dressing: a pair's `t_k` through `S^{k,p}`
  (`spaces::singles_in_pair_adjoint`), the second set's through `S^{i,k}`
  (`spaces::singles_in_single_adjoint`). The two never meet the same overlap.
- **`B̃_em` is `eo`**, the one term of the residual that reads it.

`fock::PairOut` is what the second step writes on, its `with_ov` as there.

## The cost

A pair and an end: the forward has one product of `X n²` for M, two of `X n²`
and `X n n_occ`. The reverse has M and those two again for `M̄`, the two outer
products for `B̃̄_vv` and `B̃̄_em`, and `ū`; with `with_ov` one more. None is of
the size of the ladder's.

## Results

Four-point stencil at 1/8, each array moved alone, bar 1e-10:

| | |
|---|---|
| an LMO's residual, in the parts, `F̃_ai`, the overlaps | 8.8e-15, 6.9e-16, 2.6e-15 |
| one pair's parts, in the blocks, the Fock blocks, the doubles | 5.9e-16, 1.2e-15, 4.3e-16 |
| the two composed, in the doubles, the blocks, the Fock blocks, the overlaps | 7.7e-15, 6.7e-15, 7.7e-15, 5.3e-14 |
