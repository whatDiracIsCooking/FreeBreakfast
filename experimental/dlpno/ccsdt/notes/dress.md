# dress — the singles folded into a triple's blocks

`src/dress.rs` (#6244), checked by `tests/dress.rs`. The equations and the
order of the steps are `../../ccsd/notes/dress.md`'s, whose `dress` takes the
blocks of any number of ends; this module gives it the triple's inputs.

- **The singles** of every l of the triple's list, carried from their own
  spaces into the TNOs (`Overlaps::singles_in`). What of t_l lies outside the
  TNOs is dropped, as for a pair.
- **The Coulomb part** is `X_K = Σ_mc (m c|K) t_m^c` over every LMO of the
  molecule (ccsd's `coulomb`), one vector an iteration for the pairs and the
  triples alike. A triple applies its own `L⁻¹` to it, over its fitting
  domain.
- **The rest** is `B̃ = X B Yᵀ` and `F̃ = X F' Yᵀ` for each block, `oo`, `eo`
  and `vo` with three ends instead of two.

`(lc|md)` needs no dressing: `ov` comes back as it went in. Zero singles
return every block unchanged to the bit, so a caller need not ask.

The largest step is the same as a pair's, `2 naux n² n_occ` operations.

## Results

h2o_dimer at zero thresholds, seeded random `t1` up to 0.05, 112 triples and
every singles space each in its own random complete basis, against
`dense::dress`, the largest error of a triple relative to the norm (bar
1e-10):

| four-index products `Bᵀ B` | Fock blocks |
|---|---|
| 7.2e-13 | 2.1e-13 |
