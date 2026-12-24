# source_hole — the doubles contracted over a hole

`src/source_hole.rs` (#6247), checked by `tests/source_hole.rs`:
`equations.md`'s `source_hole` for one triple, without the T3 part of `W`,
which is `quadratic`'s (#6251).

    −S Σ_l W^al_ij t_lk^bc

    W^al_ij = (ai|lj)~ + Σ_d F̃_ld t_ij^ad
              + Σ_md [ (md|lj)~ u_mi^da − (mj|ld)~ t_mi^da − (mi|ld)~ t_jm^da ]
              + Σ_de (ad|le)~ t_ij^de

`source_hole_term(blocks, fock, doubles)` takes the triple's dressed blocks
and Fock blocks and its list's doubles in its TNOs
(`Overlaps::doubles_in`). It returns the block `a + n (b + n c)`, i ≤ j ≤ k,
with `S` applied and **without `Π`**, as `source_particle` does. l and m run
over the triple's list; a, d and e are its TNOs.

`F̃_ld` is in this term and in no other of the triples residual.
`source_particle` has none.

## Regrouped

`W` has two ends in order, so a triple makes six, and each meets one
`t_lk^bc`. No integral with three virtuals is ever formed.

- **The Coulomb form** keeps K, with `source_particle`'s bracket:

      (ai|lj)~ + Σ_md (md|lj)~ u_mi^da = Σ_K [ B̃_ai + Σ_md B_md u_mi^da ] B̃_lj

- **The two exchange-like pieces** take `(ld|mj)~` of one end each,
  `source_particle`'s `hole_exchange`: `(mj|ld)~` with `t_im^ad`, a on i, and
  `(mi|ld)~` with `t_mj^ad`, a on m.
- **The ladder-like piece** goes through `Σ_e B_le t_ij^de`, then K and d
  together against `B̃_ad`. Forming `(ad|le)~` as `source_particle` does would
  cost o X n³.

## The cost

Multiplications for one triple: n TNOs, X fitting functions, o orbitals in
the list. A product is `rows × inner × columns`.

| Step | Products | Total |
|---|---|---|
| `Σ_e B_le t_ij^de` | 6o of `X × n × n` | 6 o X n² |
| against `B̃_ad` | 6 of `n × Xn × o` | 6 o X n² |
| the bracket | 3 of `X × on × n` | 3 o X n² |
| against `B̃_lj` | 6 of `n × X × o` | 6 o X n |
| `(ld\|mj)~` | 3 of `o × X × on` | 3 o² X n |
| against `t_im`, `t_mj` | 12 of `n × on × o` | 12 o² n² |
| `F̃_ld` | 6 of `n × n × o` | 6 o n² |
| `W` against `t_lk` | 6 of `n² × o × n` | 6 o n³ |

About 15 o X n² against `source_particle`'s o X n³ and more. The bracket and
`(ld|mj)~` are made in both terms rather than passed between them. That
repeats 3 o X n (n + o), a small part of `source_particle`.

In memory, beside the arguments: `B̃_ad` once more with a last, X n²; the
ladder's half, o X n; `t_le` for the three ends, 3 o n²; one product, n³.

## Results

Relative error of the worst triple, `t1`, `t2` random to 0.05 (bar 1e-10):

| | every basis the canonical virtuals | random bases |
|---|---|---|
| h2o | 2.1e-14 | 7.6e-15 |
| h2o_dimer, 112 triples | 2.3e-14 | 1.0e-14 |

The Fock blocks are the oracle's dressed by random singles, so `F̃_ld` is not
zero and its part is checked.
