# feedback — the triples in the singles and doubles residuals

`src/feedback.rs` (#6253), checked by `tests/feedback.rs`: `equations.md`'s
`feedback`, a triple at a time. T3 has no term of its own in the energy, so
this is the only way it reaches it.

## By triple

`parts` forms everything in the triple's TNOs and carries only the open
virtuals out, by the transposed overlap. A triple stands for every order of
its orbitals, six or, with two equal, three. For the order (p, q, r) of its
ends, first index first:

    r_p^a      += ½ Σ_bc (qb|rc) t̂_pqr^abc
    Q_qr^ab    += ½ Σ_c F̃_pc t̃_pqr^cab
    Q_qr^ab    += Σ_cd (bc|pd)~ t̃_pqr^dac
    Q_qj^ab    −= Σ_c (rj|pc)~ t̃_pqr^cab        every j of the list

    R_ij = Q_ij + Q_jiᵀ

- `Q_ij` has i an end of the triple. In the first two doubles terms j is one
  too. In the last it is any LMO of the triple's list, and b is still a
  virtual of the triple, on its r. So a triple adds to pairs it does not
  contain.
- `Q_ij` goes to the stored pair as it is for i < j, transposed for i > j,
  and both ways for i = j. That is the exchange of (a, i) and (b, j), applied
  once.
- `(bc|pd)~` is made once an end, `n_aux n³`; everything after it is `n⁴` or
  less. `B_rj` with r the creation index is the block `eo`.
- No other triple's T3 is read.

**Weak pairs** keep their semicanonical doubles, so they take no part.
`strong` is the flag per kept pair, and their residual may stay empty.

**The spaces.** `r_p` goes into p's singles space and each `R_ij` into the
pair's PNOs. A pair that is not kept has no space and no residual.

## The sum

`Parts::add_to` adds one triple's parts to the residuals. The parts are made
in parallel and added in the triples' order, so the residual has the same bits
at any number of threads. A triple's parts are up to `3 n_occ` blocks of a
pair's size; a driver short of memory makes and adds them a fixed number of
triples at a time, which changes no bit either.

## Results

Relative to the worst orbital's or pair's norm, bar 1e-10:

| | singles | doubles |
|---|---|---|
| `h2o`, the oracle's basis / random ones | 2.9e-14 / 1.6e-14 | 2.8e-14 / 1.5e-14 |
| `h2o_dimer`, the same | 2.4e-14 / 1.1e-14 | 2.2e-14 / 1.1e-14 |
