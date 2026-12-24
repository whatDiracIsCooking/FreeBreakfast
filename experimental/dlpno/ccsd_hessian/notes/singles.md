# singles — the singles residual to first order

`src/singles.rs`, checked by `tests/singles.rs` on the seeded system (#6586).
The method is `../../README.md`, "The CCSD Hessian", "The residual to first
order, both ways"; what is differentiated is `../../ccsd/notes/r1.md`'s two
steps and `../../ccsd_gradient/notes/singles.md`'s.

## The steps

| | Tangent of | |
|---|---|---|
| `parts_tangent` | `r1::parts` | the product rule |
| `singles_residual_tangent` | `r1::singles_residual` | itself of the tangents, and `Σ_p S^{i,p,v} r_p` |
| `singles_residual_adjoint_tangent` | `singles_residual_adjoint` | itself at `λ_i^v`, `S^{i,p,v}ᵀ λ_i` and `λ_i r_p^vᵀ` |
| `parts_adjoint_tangent` | `parts_adjoint` | the product rule |

An argument is given with its tangent as in `own_terms.md`.

## Decisions

- **`M^K_a = Σ_c B_kc u_ik^ac` is made once a pair's end, with its tangent**
  (`End`), and both directions read it with the orientation of u, `B̃_im` and
  `F̃_kc`.
- **`F̃_ai` enters and leaves alone.** It is the second dressed set's, so
  `f_vo_v` is that set's `F̃_ai^v`, and backwards its tangent is `λ_i^v`.
- **`parts_adjoint_tangent` reads the parts' adjoint and its tangent**, as
  `fock`'s: a caller holds the adjoint at the point, from
  `singles_residual_adjoint` at λ, for all its directions.

## Results

Eight-point stencil at 1/8, exact to degree eight, over the largest element of
the output array; each input array moved alone, then all together. Bar 1e-10.
Every LMO, and every pair with an orbital; backwards the multiplier moves too.

| | alone | together |
|---|---|---|
| an LMO's residual, in the parts, `F̃_ai`, the overlaps | 1.4e-13 | 6.4e-16 |
| the same backwards | 2.9e-15 | 1.6e-15 |
| one pair's parts, in the blocks, the Fock blocks, t | 9.6e-15 | 9.8e-16 |
| the same backwards | 7.1e-15 | 1.5e-15 |
| the two composed | 2.0e-13 | 1.7e-15 |
| the two composed, backwards | 2.8e-14 | 3.6e-15 |

What `with_ov` and the overlaps' accumulator leave out changes nothing else,
to the bit. Two mistakes were planted by hand and taken out: `S^{i,p,v}ᵀ λ_i`
left out, and `−Σ_m B̃_im r̄_m` left out of `M̄`; each fails its step's test and
the composed one.
