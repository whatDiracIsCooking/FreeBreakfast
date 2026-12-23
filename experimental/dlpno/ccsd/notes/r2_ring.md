# r2_ring — the particle–hole contractions

`src/r2_ring.rs` (#5740), checked by `tests/r2_ring.rs`:
`notes/equations.md`'s `ring`, for one pair in its PNOs.

    P[−½ Σ_kc t_kj^bc C_ai,kc − Σ_kc t_ki^bc C_aj,kc + ½ Σ_kc u_jk^bc D_ai,kc]

## Regrouped

The exchange integral `(ki|ac)~` is in C and in D, `D ∋ −(ac|ki)~`. With
`u_jk^bc = 2 t_jk^bc − t_kj^bc` the `t_kj^bc` halves cancel, and what is
linear in the doubles is

    P[ Σ_kc (ai|kc)~ u_jk^bc − Σ_kc (ki|ac)~ t_kj^cb − Σ_kc (kj|ac)~ t_ik^cb ]

(c on k in the second term, on i in the third). The quadratic part, with
`Q_ab = Σ_klcd t_li^ad (kd|lc) t_kj^bc`, is

    ½ Q_ab + Q_ba + ½ Σ_klcd u_il^ad L_ldkc u_jk^bc

because `Q_ij^ab = Q_ji^ba`, and the last sum has the same symmetry.

## Which space holds which integral

In complete spaces no choice matters and no test of this module can see
one. At the default thresholds it decides the result.

- **`(ki|ac)~` in the pair's own PNOs, for every k** (`exchange_part`).
  At k = i it is `(ii|ac)`, the hole's Coulomb field on a particle, the
  largest integral of the term, and a and c are both orbitals of ij. In
  PNO(ik), where `D_ai,kc` as a whole seems to belong, that integral would be
  in PNO(ii), which lacks the functions that correlate i with j. The
  amplitudes are carried into ij's space.
- **`(ai|kc)~` in PNO(ik)** (`parts`): a on i and c on k, an exchange-type
  pair density of ik, long-ranged in i–k.
- **`(kc|ld)` in PNO(kl)**, the pair's exchange integral, with the
  amplitudes on both sides carried to it.

Butane at the defaults, everything else fixed (E − canonical, hartree;
2.16e-3 is `(ki|ac)` split as C and D have it):

| `(ki\|ac)~` of C | `(ac\|ki)~` of D | E − canonical | recovery |
|---|---|---|---|
| PNO(ik) | PNO(ik) | +6.57e-3 | 98.990% |
| PNO(ij) | PNO(ik) | +2.16e-3 | 99.668% |
| PNO(ij) | PNO(ij) | +7.77e-4 | 99.881% |

What is left of the exchange part's error, 3.6e-4 Eh by first-order
estimate at the exact amplitudes, is c on k projected into PNO(ij). An
integral with a in PNO(ij) and c in PNO(kj) would not project at all; it is
not built.

## The cost

`exchange_part` makes `(k e|ac)~` for both ends, `2 X n_occ n²`, and then
`4 n_occ n³`: the integral over one end is small enough to form, unlike the
ladder's. The quadratic part is the only double sum over occupied
orbitals: eight products of `n × n` matrices per (k, l), l summed first at
fixed k.

## Results

Relative error of the worst pair, random `t1`, `t2` to 0.05 (bar 1e-10):
h2o_dimer 6.2e-15, butane 1.8e-14 in random bases, 1.3e-14 and 3.6e-14 with
every basis the canonical virtuals.
