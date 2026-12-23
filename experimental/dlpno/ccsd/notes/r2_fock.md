# r2_fock — the driving term, the one-index terms, the hole–hole ladder

`src/r2_fock.rs` (#5738), checked by `tests/r2_fock.rs`:
`notes/equations.md`'s `fock`, for one pair in its PNOs.

    (ai|bj)~ + P[Σ_c t_ij^ac A_bc − Σ_k t_ik^ab G_kj] + Σ_kl t_kl^ab W_kl,ij

## Two steps

A pair's dressed blocks are its largest arrays, so `parts` reads them once
and keeps `n²`, `n_occ²` and `n_occ` numbers; `fock_term` then reads every
pair's parts.

| Quantity | Space and fitting domain |
|---|---|
| `(ai\|bj)~`, `F̃_ac`, `F̃_kj`, `(ki\|lj)~`, `Σ_cd t_ij^cd (kc\|ld)` | pair ij's |
| `M_kl[b, c] = Σ_d u_kl^bd (kc\|ld)`, the T2 part of A | made in PNO(kl), carried by `S^{ij,kl}` |
| `Σ_cd u_lj^cd (kd\|lc)`, the T2 part of G | pair lj's; a number per k, no space to carry |
| `t_ik`, `t_kj`, `t_kl` | carried by `S^{ij,·}` |

The integrals of the T2 parts are exchange integrals of the pair whose
amplitude they meet, so they are taken in the PNOs built for that pair.
`G − F̃` is one `n_lmo × n_lmo` matrix, `hole_fock`.

All the amplitudes carried into ij's space for one kl share the two overlaps,
so `fock_term` first sums their coefficients (`W_kl,ij`, `−G_lj` when k = i,
`−G_ki` when l = j, and the same of `t_lk`) and carries one matrix a pair.
Pairs kl run over the pair's neighbours, k and l both in its list.

An off-diagonal `G_kj` below `f_cut` is skipped, mp2's rule for `F_kj`, on
the whole coupling and not on its bare part. At `f_cut` it saves no overlap
here: the hole–hole ladder needs the same one.

## Results

Relative error of the worst pair, random `t1`, `t2` to 0.05 (bar 1e-10):
h2o_dimer 9.0e-15, butane 2.3e-14 in random bases, 1.7e-14 and 4.5e-14 with
every basis the canonical virtuals.
