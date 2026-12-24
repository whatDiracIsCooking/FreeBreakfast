# ring — the triples' particle–hole terms

`src/ring.rs` (#6250), checked by `tests/ring.rs`: `S` of
`notes/equations.md`'s `ring` for one triple, in its TNOs. `Π` is the
caller's.

    ¼ Σ_ld X_ladi t̃_ljk^dbc − ½ Σ_ld Y_laid t_jlk^dbc − Σ_ld Y_lbid t_jlk^dac

## Regrouped

`S` runs over six orders of (a,i), (b,j), (c,k). Fix which end p is the
hole's i, and call the other two q and r, their virtuals b and c. The two
orders with that p give, from the first two contractions,

    Σ_ld [ X_ladp t_lqr^dbc − ½ (X_ladp + Y_lapd) (t_lqr^bdc + t_lqr^cbd) ]

With `Z = ½ (X + Y)`, `X = 2Z − Y`, and `t̃^dbc = 2 t^dbc − t^bdc − t^cbd` this
is `Z t̃ − Y t`. The third contraction, of the same two orders, is Y on the
other two virtuals. So one end's part is

    Σ_ld [ Z_ladp t̃_lqr^dbc − Y_lapd t_lqr^dbc − Y_lbpd t_lqr^adc − Y_lcpd t_lqr^abd ]

and `S[ring]` is its sum over the three ends, with no factor. One T3 is read
for each (p, l), not three. The Coulomb-like integral drops out of Z:

    Z_ladp = (ld|ap)~ + Σ_me [ (ld|me) u_mp^ea − (md|le) t_mp^ea ]
    Y_lapd = (lp|ad)~ − Σ_me (md|le) t_pm^ea

A triple with two equal orbitals has that end twice, and its loop runs twice:
the block is the whole `S`.

## The spaces

Every index is in the target triple's TNOs, d and the pair (m, e) of the
quadratic parts too. `(ld|me)` over the list comes from the triple's `ov`
block, once for the three ends. A `t_lqr` that is not kept is zero.

**d is projected, settled by #6254.** d belongs to `t_lqr`'s own TNOs and could
stay there, with `(lp|ad)~`, `(ld|ap)~` made for a in one triple's space and d
in another's. #6250's rule is to do that if it moves `h2o_dimer` by more than
1e-5 Eh at the defaults. Before there was a solver,
`what_projecting_the_summed_virtual_moves`, run by hand, measures the
first-order energy of the term: the oracle's CCSD singles and doubles and
their (T0) triples, projected into the default spaces, and
`δE = 2 Σ_{i≤j≤k} (2 − δ_ij − δ_jk) Σ δR t̂`, what a change of the residual does
to a (T0)-like energy. In the whole virtual space the term is worth
−8.64492e-3 Eh, against a (T0) energy of −6.163e-3.

| TNO cutoffs | d projected (Eh) | d not (Eh) | apart | off the whole space: projected | not |
|---|---|---|---|---|---|
| defaults × 0.1 | −8.642363e-3 | −8.634737e-3 | 7.6e-6 | 2.6e-6 | 1.02e-5 |
| defaults | −8.636528e-3 | −8.626471e-3 | 1.01e-5 | 8.4e-6 | 1.84e-5 |
| defaults × 10 | −8.593928e-3 | −8.579087e-3 | 1.48e-5 | 5.1e-5 | 6.6e-5 |

At first order the rule is met: the two are 1.01e-5 Eh apart, which says to
leave d in `ljk`'s TNOs. The projected route was kept all the same,
because it is the nearer one to the whole space's value, 8.4e-6 Eh against
1.84e-5. That is one molecule at one set of amplitudes, and errors of opposite
sign may cancel in it, so no test asserts it. At converged amplitudes the two
routes are 5.4e-6 Eh apart, inside the rule, so d stays projected
(`energy.md`, "The two space choices, at converged amplitudes"). The other route needs a set of mixed `(ac|K)` blocks for each of
the triples read.

## The cost

With N = n n_occ: `(ld|me)` is `N² naux`, made once, and the quadratic parts
`3 N² n` for each end. Then for each (p, l) one T3 carried, `3 n⁴`, and four
products of n⁴. The last part is the largest, `21 n_occ n⁴` for a triple.

## Results

The largest relative error of a triple's block, seeded random amplitudes, bar
1e-10:

| | canonical virtuals | random bases |
|---|---|---|
| h2o | 1.1e-14 | 6.0e-15 |
| h2o_dimer | 9.6e-15 | 5.0e-15 |
