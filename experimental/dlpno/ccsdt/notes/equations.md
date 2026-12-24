# equations — the triples of closed-shell CCSDT, T1-dressed and density-fitted

What `src/dense.rs` evaluates (#6237) and every TNO-basis module is checked
against. The notation, the dressing and the singles' and doubles' own
equations are `../../ccsd/notes/equations.md`'s. Orbitals are orthonormal and
otherwise arbitrary: i to o occupied, a to h virtual, and no Fock block is
assumed diagonal.

The source is PySCF 2.14, `pyscf/cc/rccsdt.py` (`intermediates_t1t2`,
`intermediates_t3`) and `pyscf/cc/rccsdt_highm.py` (`intermediates_t3_add_t3`,
`compute_r3`). Its integrals are in physicists' order, `⟨pq|rs⟩ = (pr|qs)`;
here they are in chemists'.

## The amplitudes

`t_ijk^abc` has a on i, b on j and c on k, and does not change when the three
(orbital, virtual) pairs are permuted together. Any part of it that is
totally symmetric in abc at fixed ijk belongs to no closed-shell state, so it
is kept out:

    Σ_P t_ijk^P(abc) = 0

At i = j = k the amplitude is totally symmetric by the first property and so
zero by the second: i = j = k is not a triple.

    u_ij^ab   = 2 t_ij^ab − t_ij^ba
    t̃_ijk^abc = 2 t_ijk^abc − t_ijk^bac − t_ijk^cba        PySCF's "P3_201"

`t̃` is `dense::spin_summed`. It treats the first pair, (a, i), apart from the
other two: only `t̃_ijk^abc = t̃_ikj^acb` is left of the symmetry.

## The residual

A tilde on an integral is ccsd's T1 dressing; `(ld|me)` needs none. In a
dressed pair the first index is the creation operator's, so `(ld|ae)~` and
`(ld|ea)~` differ.

    R_ijk^abc = Π S [ source_particle + source_hole + fock + pp + hh + ring
                      + quadratic ]

    S x_ijk^abc = the sum of x over the six simultaneous permutations of
                  (a,i), (b,j), (c,k), with no factor
    Π x_ijk^abc = x_ijk^abc − (1/6) Σ_P x_ijk^P(abc)

It is zero at the solution. `S` and `Π` are linear and commute, so each term
may be assembled on its own. **Every public term function returns `Π S` of
the expression below**, and `triples_residual` is their sum;
`dense::assembled` is `Π S`, `symmetrized` is `S`, `remove_symmetric` is `Π`.
PySCF adds R over `ε_i + ε_j + ε_k − ε_a − ε_b − ε_c`, so its sign is ours.

An expression inside `S` is not unique: any simultaneous permutation of its
pairs gives the same term. Two implementations are to be compared after `S`,
and after `Π` if either applies it.

**`source_particle`**: `Σ_d W^ab_dj t_ik^dc`

    W^ab_dj = (ad|bj)~
              + Σ_le [ (le|ad)~ u_lj^eb − (ld|ae)~ t_lj^eb − (ld|be)~ t_jl^ea ]
              + Σ_lm (ld|mj)~ t_lm^ab

**`source_hole`**: `−Σ_l W^al_ij t_lk^bc`

    W^al_ij = (ai|lj)~ + Σ_d F̃_ld t_ij^ad
              + Σ_md [ (md|lj)~ u_mi^da − (mj|ld)~ t_mi^da − (mi|ld)~ t_jm^da ]
              + Σ_de (ad|le)~ t_ij^de

`F̃_ld` is here and nowhere else in the triples residual. PySCF writes the
exchange-like pieces of both with `u` and halves; `u/2 + t^ba/2 = t^ab`
gathers them into the one `t` above.

**`fock`**: `½ Σ_d A_ad t_ijk^dbc − ½ Σ_l G_li t_ljk^abc`, with ccsd's

    A_ad = F̃_ad − Σ_ekl u_kl^ae (le|kd)
    G_li = F̃_li + Σ_cdk u_ki^cd (ld|kc)

**`pp`**: `½ Σ_de V^ab_de t_ijk^dec`

    V^ab_de = (ad|be)~ + Σ_lm (ld|me) t_lm^ab

**`hh`**: `½ Σ_lm W_lm,ij t_lmk^abc`, with ccsd's

    W_lm,ij = (li|mj)~ + Σ_de t_ij^de (ld|me)

**`ring`**: `¼ Σ_ld X_ladi t̃_ljk^dbc − ½ Σ_ld Y_laid t_jlk^dbc − Σ_ld Y_lbid t_jlk^dac`

    X_ladi = 2 (ld|ai)~ − (li|ad)~ + Σ_me [ 2 (ld|me) − (md|le) ] u_mi^ea
    Y_laid = (li|ad)~ − Σ_me (md|le) t_im^ea

In the last contraction `t_jlk^dac` has d on j and a on l. The doubles
residual has the same X and Y with half their T2 parts: PySCF's `W_ovvo` and
`W_ovov` are made for the doubles and get the T2 part a second time in
`intermediates_t3`, before `compute_r3` reads them.

**`quadratic`**: the T3 parts of the two source intermediates, contracted as
the rest of them are,

    −Σ_d [ Σ_lme (ld|me) t̃_mjl^eba ] t_ik^dc − Σ_l [ Σ_mde (ld|me) t̃_mij^ead ] t_lk^bc

a function of its own because a module of its own builds it (#6251).

Nothing is dropped: this is CCSDT, not CCSDT-n or CC3. The ½ of `fock`, `pp`
and `hh`, and one ½ of the ¼, undo what `S` counts twice: `t_ijk^dbc` and
`t̃_ljk^dbc` do not change when the two untouched pairs are swapped, nor do
`V` and `W` when their own two are.
Each term is covariant under separate rotations of the occupied and of the
virtual orbitals.

## The code

A contraction is one matrix product, with its index letters written out:
`contract(("li", g), ("abcljk", t3), "abcijk")` is `Σ_l G_li t_ljk^abc`. The
first letter of a label is the fastest index, a to h run over the virtuals
and i to o over the occupied orbitals.

## Results

`tests/dense.rs`:

| Check | Largest error | Bar |
|---|---|---|
| `h2o`'s residual at the golden amplitudes, max norm | 6.7e-12 | 1e-7 |
| each term in rotated orbitals, `h2o` and `h2o_dimer`, relative | 3.5e-15 | 1e-10 |
| a term's change under a simultaneous permutation, relative | 4.3e-16 | 1e-12 |
| a term's totally symmetric part, relative | 1.7e-16 | 1e-12 |

At those amplitudes the terms' largest elements run from 9.1e-5 (`quadratic`)
to 1.8e-2 (`source_hole`), so the first check sees each of them. It sees only
their sum: once, by hand, each term was also compared with PySCF's own
functions run on that term's intermediates alone, on `h2o` at random
amplitudes and a random Fock matrix, and agreed to 8e-16 relative.
