# quadratic — the T3 · T2 terms

`src/quadratic.rs` (#6251), checked by `tests/quadratic.rs`: `S` of
`notes/equations.md`'s `quadratic`, the T3 part of the two source
intermediates,

    −Σ_d V^ab_d,j t_ik^dc − Σ_l V^a_l,ij t_lk^bc
    V^ab_d,j = Σ_lme (ld|me) t̃_mjl^eba      V^a_l,ij = Σ_mde (ld|me) t̃_mij^ead

`Π` is the caller's. Each V sums over a triple that is not the target, so
`intermediates` makes them once an iteration from every triple, and
`quadratic_term` reads them for one target.

## Making them

`t̃` treats its first pair apart, and that pair is m's in both. `(ld|me)` is
taken in PNO(lm), whose exchange integral it is, weak pairs too, and carried
into the triple's TNOs before the contraction rather than T3 into PNO(lm):
the same number, n³ for each l instead of n⁴.

- **Hole**, one open virtual, a of i. `Σ_ed (ld|me) t̃_mij^ead` is a vector v
  over the triple's TNOs, and `Q_mij v` its coefficients over the redundant
  PAOs. In that one basis the sum over m is a plain sum: no common space, no
  truncation. The reader applies `Q_ijkᵀ S̃`. Kept for each pair in both
  orders and every l.
- **Particle**, three open virtuals, all of j's: d and a both come from the
  triples `mjl`, and only j is common to them. It is kept in j's singles
  space.

One rayon task a pair and one a j, each adding its triples in the list's
order: the result has the same bits at any thread count.

Storage, doubles: `n_lmo · nao` for each ordered pair, and `n_j³` for each LMO.
Both are a small part of the T3: the water dimer's are 0.2 MB and 0.6 MB.

## Reading them

For the end q that is j, `V^ab_d,q` has a and b carried into the target's
TNOs. d stays in q's singles space, where the doubles `t_pr^dc` are carried
from PNO(pr) directly, with no second projection through the TNOs. The hole
term takes `t_lk` from the triple's `Doubles`.

## The singles space of j

Projecting V into it is the one truncation here that could matter. No solver
exists yet, so the test takes the term's first-order energy (`notes/ring.md`,
"The spaces"; the same amplitudes) with j's singles space and with the whole
virtual space in its place, on `h2o_dimer`:

| TNO cutoffs | singles spaces (19 to 24) | whole space (38) | apart, of the (T0) energy |
|---|---|---|---|
| defaults | 1.473961e-4 Eh | 1.494428e-4 | 3.3e-4 |
| defaults × 10 | 1.460647e-4 | 1.477530e-4 | 2.7e-4 |

2.0e-6 Eh, 0.03% of the triples energy where #6251 sets the limit at 1%, so
the singles space stays. The term itself is 1.499095e-4 Eh with nothing
truncated, 2.4% of the (T0) energy.

## Results

The largest relative error of a triple's block, seeded random amplitudes, bar
1e-10:

| | canonical virtuals | random bases |
|---|---|---|
| h2o | 5.4e-14 | 2.1e-14 |
| h2o_dimer | 4.4e-14 | 1.9e-14 |
