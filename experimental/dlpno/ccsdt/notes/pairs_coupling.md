# pairs_coupling — the one-index terms and the hole–hole ladder

`src/pairs_coupling.rs` (#6248), checked by `tests/pairs_coupling.rs`:
`notes/equations.md`'s `fock` and `hh`, the two terms that read other
triples' T3 through one or two occupied sums.

`S` adds each of them up from six permutations that are equal two by two, so
the ½ goes and three contractions are left, for ijk:

    fock   Σ_d A_ad t_ijk^dbc + Σ_d A_bd t_ijk^adc + Σ_d A_cd t_ijk^abd
           − Σ_l G_li t_ljk^abc − Σ_l G_lj t_ilk^abc − Σ_l G_lk t_ijl^abc
    hh     Σ_lm W_lm,ij t_lmk^abc + Σ_lm W_lm,jk t_ilm^abc + Σ_lm W_lm,ik t_ljm^abc

This holds as it stands for i = j and j = k. `Π` is not applied; the caller
does it once, to the sum of all the terms.

## Where each piece is made

| Quantity | Space and fitting domain |
|---|---|
| `F̃_ad`, `F̃_li`, `(li\|mj)~`, `Σ_de t_ij^de (ld\|me)` | the triple's |
| the T2 part of `A`, `FockParts::particle` | PNO(kl), carried into the triple's TNOs |
| the T2 part of `G`, `r2_fock::hole_fock` | a pair's; one `n_lmo × n_lmo` matrix |
| `t_ljk`, `t_lmk` | the TNOs of the triple that stores them, carried |

`FockParts` and `hole_fock` are the ones ccsd makes each iteration for its own
doubles. l and m run over the triple's list, and so do the pairs kl of `A`.

`W_lm,ij` is made in the TNOs and not taken from pair ij's `FockParts::w`:
that one stops at pair ij's list, which lacks an l paired with k alone.

## One carrying a triple

A stored triple is read in up to six orders, and by more than one of the sums.
All of them share one overlap and one target, so the coefficients (`−G_li`,
`W_lm,ij`, ...) are collected first, by the triple that stores the amplitude
and the order it is read in. The orders are summed in that triple's own space,
n³ each, and the sum is carried once, three products. `term` does this for `fock` and
`hh` together; `fock_term` and `hh_term` are the two alone.

An off-diagonal `G_li` below `f_cut` is skipped, ccsd's rule, and so is any
`W_lm,ij` below it. A triple whose every coefficient is skipped is not
carried. At `f_cut` 0 nothing is skipped.

## What survives `f_cut` on butane

442 triples at the defaults, over their SC-LMP2 doubles, without singles.
Counted over kept triples:

| | elements | over 1e-5 (`f_cut`) | over 1e-4 | over 1e-3 |
|---|---|---|---|---|
| `W_lm`, all three pairs of ends | 222768 | 170616 | 91721 | 31879 |
| `G_li`, l ≠ i | 15756 | 15756 | | |

| triples carried, `fock` and `hh` together | |
|---|---|
| one for each element, `f_cut` on | 186372 |
| merged, nothing skipped | 91962 |
| merged, `f_cut` on | 78096 |

So merging the orders saves more than the screening does: the screening drops
23% of the `W` elements but 15% of the triples. The 78096 are 4.6 times the
17082 triples one orbital away. The first row counts a triple's own elements,
which need no carrying; the other two do not.

## Results

Relative error of the worst triple, random amplitudes to 0.05, zero thresholds
(bar 1e-10):

| | `fock` | `hh` | `term` |
|---|---|---|---|
| h2o, canonical virtuals | 1.0e-14 | 1.7e-15 | 8.1e-15 |
| h2o, random bases | 5.5e-15 | 8.0e-16 | 4.4e-15 |
| h2o_dimer, canonical virtuals | 7.4e-15 | 2.4e-15 | 6.5e-15 |
| h2o_dimer, random bases | 3.8e-15 | 1.2e-15 | 3.4e-15 |

h2o_dimer at the defaults, truncated TNOs, against one `carried3` an element
above the cutoff: 6.3e-16 at `f_cut` 1e-5 (4059 elements skipped) and 3.6e-16
at 1e-3 (16320).
