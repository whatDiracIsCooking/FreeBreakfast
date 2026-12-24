# blocks — a triple's fitted integrals

`src/blocks.rs` (#6241), checked by `tests/blocks.rs`: every integral of a
triple's residual, in the triple's TNOs.

## One struct for two and three ends

`../ccsd`'s `Blocks<E>` holds the blocks of E ends: `PairBlocks` is
`Blocks<2>` and `TripleBlocks` is `Blocks<3>`. `Source::blocks` and
`FockBlocks::scf` take either, so nothing here is a copy; `blocks` hands them
the triple's orbitals, space, list and fitting domain. The pair code's
operations did not change.

B = L⁻¹ (K|pq) over the triple's fitting domain, `V = L Lᵀ` its metric block,
K fastest. e is an end (0, 1, 2 for i, j, k), l a position in the triple's
occupied list (`Overlaps::occ`), a and c its TNOs:

| Block | Element | At |
|---|---|---|
| `ov` | `B_lc` | `K + naux (c + n l)` |
| `oo` | `B_le` | `K + naux (l + n_occ e)` |
| `eo` | `B_el` | `K + naux (l + n_occ e)` |
| `vv` | `B_ac` | `K + naux (a + n c)` |
| `vo` | `B_ae` | `K + naux (a + n e)` |

The first index is the creation operator's, which only dressing tells apart.
`pair` is the three LMOs and `ends` their positions in the list. With i = j
an end is there twice, as in a diagonal pair: every loop over the ends stays
one loop.

`B_lm` with neither index an end is in no term. The Fock blocks are `F_le`,
`F_lc` (zero before dressing), `F_ac` and `F_ae` (zero).

## The integrals cover a triple

An integral the sparse maps lack counts as zero, so what a triple needs has
to be in them. Its three pairs are kept, so LMO i's extended domains hold j's
and k's at the pairs' cutoffs, and the triple's are no larger
(`notes/triples.md`). A K of the triple is in one of its LMOs' fitting
domains, so that LMO's extended PAO domain, which holds the whole triple's, is
in `L(K→μ̃)`. The test checks every triple of butane at the defaults. An l of
the list that is paired with one end only may lack some K or c, as in a pair.

## Results

| | largest error, bar 1e-10 |
|---|---|
| h2o_dimer, 112 triples in random complete bases, `Bᵀ B` of every two blocks | 9.7e-14 |
| the same, the Fock blocks | 9.8e-15 |
| butane at the defaults, `B` against a direct fit: iik, ikk, ijk | 7.8e-15, 9.5e-15, 1.3e-14 |

The direct fit takes the dense `(μν|K)`, no sparse map, and `V⁻¹` on one side.

At the defaults, in the strong triples' TNOs, a butane triple's blocks with
their metric factor are 6.5 MB on average and 11.2 MB at most, 2.9 GB for the
442. `blocks` makes one triple's; who keeps them is `energy`'s and `store`'s.

## The fixture of the residual terms

`tests/common/mod.rs` is what each term's test compares in. `Setting` is a
molecule at zero thresholds, every space a random complete basis of its own or
the oracle's, with seeded random T1, T2 and T3 (the T3 with its symmetry and
no totally symmetric part), as the modules store them, and the oracle's
dressed integrals cut into each triple's blocks. A test here writes a
one-index term with them, `Σ_d F̃_ad t_ijk^dbc − Σ_l F̃_li t_ljk^abc`, and
finds the dense one to 1.7e-14 relative.
