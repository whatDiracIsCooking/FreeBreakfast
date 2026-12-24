# overlaps — the spaces against each other, and amplitudes carried between them

`src/overlaps.rs` (#6239), checked by `tests/overlaps.rs`. A triple's
residual is formed in its own TNOs and reads amplitudes that live elsewhere:
the doubles and singles of its occupied list, and other triples' T3.

`Overlaps::new(paos, bases, triples, spaces)` borrows the PAOs, `../ccsd`'s
`Bases`, the `Triples` and one `Space` per triple. It computes only lists.

## The lists

- `occ[t]`: every l with a kept pair to i, j or k, sorted. The ends are in
  it, since every diagonal pair is kept; `ends[t]` is where.
- `one_replaced(t, end)`: the kept `ljk`, `ilk` or `ijl`.
- `two_replaced(t, kept)`: for `kept` 2 the kept `lmk`, l and m in either
  order; for 0 and 1 the same with i or j the orbital that stays.
- `of_pair[p]`: the triples that have p as ij, jk or ik.

Searching l and m over the list alone misses nothing: a kept `ljk` or `lmk`
has its pairs with the orbitals that stay kept, so its l and m are in the
list. A triple that is not listed, by the pairs or because the screening
dropped it from `Triples`, is in none of them.

## The overlaps

`Target` holds `S̃ Q` of one space, all redundant PAOs by n. Its overlap with
any other space, a triple's, a pair's or a singles', picks that one's PAOs
from the rows and is one product:

    S = Q_toᵀ S̃ Q_other,    n × n_other,   n_PAO n n_other operations.

**None is stored.** The issue has the ones an orbital apart stored. Carrying
a T3 takes 3 n⁴ after an overlap of n_PAO n², so the overlap is `n_PAO / 3n²`
of it. On butane at the defaults, over a tenth of the triples at the strong
ones' TNOs (1739 moves of one orbital, one thread, a busy box, so the ratios
alone mean something): 0.05 s of overlaps, 0.17 s of reading in order and
2.2 s of carrying. Every triple's doubles took 0.13 s, their overlaps
included. Storing would save about 2% for some 140 MB.

## The amplitudes

`t_ijk^abc` is stored once, i ≤ j ≤ k, at `a + n (b + n c)`, a on i. For the
orbitals `[l, m, n]` in any order, a is on l, b on m and c on n in every
result:

- `ordered(t3, lmos)`: in the space of the triple that stores it, with that
  triple's position;
- `carried3(t3, lmos, to)`: all three indices in `to`'s space. A triple into
  its own space is its amplitude to the bit, with no product;
- `None` for a triple that is not kept, and for l = m = n.

With two orbitals equal, `Triples::find` returns one of two orders. Both are
right because t_iik is unchanged when a and b are exchanged. The residual
has this symmetry and so must a guess.

`carried(x, dims, maps)` is the product behind them, for an array of any
rank with a map, or none, on each index. One index a step goes through its
map and to the last place, so the order is back after the last. What needs
some indices only, or a different space on each, takes `ordered` and then
`carried`, with the maps from one `Target` a space.

**The contravariant** `t̃^abc = 2 t^abc − t^bac − t^cba` does not have t's
symmetry: only b and c, with their orbitals, exchange freely. So `ordered`
and `carried3` are for t, never for a stored t̃. Take t in the order wanted
and combine then (`dense::spin_summed` of the block): `t̃_ljk` is the
combination of `t_ljk`, l first, whatever order the store has. The
combination mixes the indices, so it comes after the carrying only when all
three went into one space, and before it otherwise.

`doubles_in(t, to, t2)` is every `t_lm^ab` with l and m in t's list, zero
where lm is not kept, both orientations: `a + n (b + n (m + n_occ l))`. All
of them, not just those with an end: `source_particle` sums `(ld|mj)~
t_lm^ab` over both. `of(l)` is a on l by (b, m), the order of a block `ov`'s
(c, k), so `Σ_mb t_lm^ab B_mb` is one product. `spin_summed()` is
`u_lm^ab = 2 t_lm^ab − t_lm^ba`.

`singles_in(t, to, t1)` is `t_l^a` at `a + n l`.

An index over an empty space carries to zeros.

## Who calls what

| Module | Calls |
|---|---|
| `dress` | `singles_in` |
| `source_particle`, `source_hole` | `doubles_in`, `ends` |
| `pairs_coupling` | `carried3` over `one_replaced` and `two_replaced`; `Target::overlap` with a pair's space for `A_ad` |
| `ring` | `carried3` over `one_replaced`, then t̃; `ordered` and `carried` for d left in `ljk`'s space |
| `quadratic` | `ordered`, t̃, then `carried` with a map per index; `Target::new` of a pair's or a singles space; `of_pair` |
| `feedback` | `Target::overlap` with each pair's and singles space, transposed to carry out |

## Results

`h2o_dimer`, largest absolute error (bar 1e-12):

| | |
|---|---|
| overlaps, dense `aᵀ S b`, random complete | 2.7e-15 |
| the same at the defaults | 8.5e-15 |
| 880 T3 blocks there and back, complete | 4.1e-14 |
| 512 ordered `t_lmn` in another triple's space, complete | 7.7e-15 |
| doubles and singles of the list, complete | 2.3e-15 |
| 18 explicit sums at the defaults (ijk, iik, ikk, six orders), relative | 1.6e-14 |
| the same with maps on one, two or no index, relative | 3.1e-15 |

The lists equal the search, with every triple and with a fifth of them
dropped. Sums over the triples and the three ends, at the defaults:

| | triples | one orbital away | two | longest list |
|---|---|---|---|---|
| h2o_dimer | 112 | 2632 | 21168 | 8 |
| butane | 442 | 17082 | 222768 | 13 |

`hh` reads the `two` column, thirteen times what `ring` reads on butane.
