# r2_ladder — the particle–particle ladder

`src/r2_ladder.rs` (#5739), checked by `tests/r2_ladder.rs`:
`Σ_cd t_ij^cd (ac|bd)~`, all four indices in PNO(ij), over the pair's own
fitting domain. No other pair enters.

## The contraction

Per pair, n PNOs and X fitting functions:

1. `Y^K_ad = Σ_c B̃^K_ac t_ij^cd`: `2 X n³` operations;
2. `Σ_Kd Y^K_ad B̃^K_bd`: `2 X n³`.

Through `(ac|bd)` it would be `2 X n⁴` to make the integral, once an
iteration because the singles dress it, and `2 n⁴` to contract. The factor
`n / 2` is about 11 at octane's 22 PNOs, so the integral is never formed.
The memory is `Y`, the size of `B_vv`.

## Results

Relative error of the worst pair, random `t1`, `t2` to 0.05 (bar 1e-10):
h2o_dimer 2.8e-14, butane 6.0e-14 in random bases, 5.6e-14 and 1.2e-13 with
every basis the canonical virtuals.
