# source_particle — the doubles contracted over a particle

`src/source_particle.rs` (#6245), checked by `tests/source_particle.rs`:
`equations.md`'s `source_particle` for one triple, without the T3 part of
`W`, which is `quadratic`'s (#6251).

    S Σ_d W^ab_dj t_ik^dc

    W^ab_dj = (ad|bj)~
              + Σ_le [ (le|ad)~ u_lj^eb − (ld|ae)~ t_lj^eb − (ld|be)~ t_jl^ea ]
              + Σ_lm (ld|mj)~ t_lm^ab

`source_particle_term(blocks, doubles)` takes the triple's dressed blocks
and its list's doubles in its TNOs (`Overlaps::doubles_in`), and nothing
else. It returns the block `a + n (b + n c)`, i ≤ j ≤ k, with `S` applied and
**without `Π`**: whoever sums the terms applies `dense::remove_symmetric` once.
`S` is all six orders even when two of the ends are the same orbital.

**Everything is in the triple's TNOs**, d and e too. The issue has what
projecting d costs: 7e-8 Eh on `h2o` at a cutoff of 1e-7.

## Regrouped

`W` has one end, j. So a triple makes three of them, and each meets two
doubles, `t_ik^dc` and `t_ki^da` with a and c exchanged.

- **The Coulomb form** keeps K:

      (ad|bj)~ + Σ_le (le|ad)~ u_lj^eb = Σ_K B̃_ad [ B̃_bj + Σ_le B_le u_lj^eb ]

  The bracket is `screened`, one `naux × n` matrix an end. `source_hole` has
  the same one.
- **The two exchange-like pieces** read the same integral, `(ld|xe)~`, with x
  the creation index: a in the first and b in the second. It depends on no
  end. So it is made once per l for the triple, not once per end as the issue
  has it, and one product contracts it with the six `t_lj` and `t_jl` of the
  three ends. The n³ integrals of one l are in memory at a time.
- **The last piece** sums l and m together over `(ld|mj)~`, `hole_exchange`,
  which `source_hole` also has.

## The cost

Multiplications for one triple: n TNOs, X fitting functions, o orbitals in
the list. A product is `rows × inner × columns`.

| Step | Products | Total |
|---|---|---|
| `(ld\|xe)~` | o of `n × X × n²` | o X n³ |
| against `t_lj`, `t_jl` | o of `n² × n × 6n` | 6 o n⁴ |
| the Coulomb form | 3 of `n² × X × n` | 3 X n³ |
| the bracket | 3 of `X × on × n` | 3 o X n² |
| `(ld\|mj)~` | 3 of `o × X × on` | 3 o² X n |
| against `t_lm` | 3 of `n × o² × n²` | 3 o² n³ |
| `W` against `t_ik` | 6 of `n² × n × n` | 6 n⁴ |

`(ld|xe)~` leads while X > 6n, and its contraction beyond. Keeping K there
instead, `Σ_e B̃_ae t_lj^eb` first, would cost o X n³ twice over for every end.

In memory: 6 n³ for the exchange-like sums, 3 n³ for `W`, n³ for the
integrals of one l, 6 n³ for one l's product, o² n² for u.

## Results

Relative error of the worst triple, `t1`, `t2` random to 0.05 (bar 1e-10):

| | every basis the canonical virtuals | random bases |
|---|---|---|
| h2o | 3.3e-14 | 1.2e-14 |
| h2o_dimer, 112 triples | 2.9e-14 | 1.2e-14 |

In complete spaces no choice of space can show, so this checks the
contractions and not the truncation.
