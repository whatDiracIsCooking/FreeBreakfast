# ladder — the particle–particle ladder

`src/ladder.rs` (#6249), checked by `tests/ladder.rs`: `notes/equations.md`'s
`pp`. `S` leaves one contraction for each pair of particles, the ½ gone:

    Σ_de V^ab_de t_ijk^dec + Σ_de V^ac_de t_ijk^dbe + Σ_de V^bc_de t_ijk^ade

    V^ab_de = (ad|be)~ + Σ_lm (ld|me) t_lm^ab

Everything is in the triple's own TNOs, over its own fitting domain and list;
no other triple enters. `Π` is left to the caller.

## The contraction

n TNOs, X fitting functions, n_occ orbitals in the list. V is the same for the
three, so t is laid out once with the two contracted indices first and the
three free ones, 3n columns, side by side.

1. `(ad|be)~ = Σ_K B̃_ad B̃_be`: `2 X n⁴` operations;
2. against the 3n columns: `6 n⁵`;
3. `(ld|me) = Σ_K B_ld B_me`: `2 X n_occ² n²`;
4. against the same columns: `6 n_occ² n³`, then with `t_lm^ab`: `6 n_occ² n³`.

ccsd's ladder never forms its integral. Here that would cost `12 X n⁴` for the
three pairs, so forming it is cheaper while 3n < 5X, and n < X here. The second
part of V is not added to it: that alone is `2 n_occ² n⁴`, n/6 times step 4.

## The slab

`(ad|be)~` is 8 n⁴ bytes, 6.5 MB at 30 TNOs and 104 MB at 60. It is made for a
few e at a time, all a, b and d, and each e is contracted and dropped. A slab
holds as many e as fit in 32 MB, at least one: 128 MB for four threads, 1% of
the 15 GB box. Up to 45 TNOs that is the whole integral in one piece; at 60
it is 18 e.

The width costs little. One thread, random blocks, 13 orbitals in the list,
the best of three calls on a busy 4-core cloud box, so only the ratios mean
something:

| n | X | one e | 4 | 16 | all |
|---|---|---|---|---|---|
| 20 | 250 | 6.8 ms | 5.7 ms | 5.4 ms | 5.2 ms |
| 30 | 300 | 38 ms | 26 ms | 25 ms | 23 ms |
| 45 | 400 | 0.20 s | 0.17 s | 0.18 s | 0.15 s |
| 60 | 500 | 0.68 s | 0.79 s | 0.73 s | 0.70 s |

(`cargo test --locked --test ladder -- --ignored --nocapture`.)

## Results

Relative error of the worst triple, random amplitudes to 0.05, zero thresholds
(bar 1e-10):

| | canonical virtuals | random bases |
|---|---|---|
| h2o | 2.2e-14 | 1.2e-14 |
| h2o_dimer | 1.7e-14 | 8.8e-15 |

Slabs of 1, 5 and more e than there are, on an iik, an ikk and an ijk of
h2o_dimer: equal to the whole to the bit (bar 1e-13).
