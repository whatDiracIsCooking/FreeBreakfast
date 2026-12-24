# hessian — the whole matrix, and the harmonic frequencies

`src/hessian.rs`, checked by `tests/hessian.rs` (#6598).

`hessian(&reference)` is `hessian_vector` along each of the `3N` coordinates
over one `HessianReference`, so the gradient's pass, the residual's adjoint and
the second derivatives' matrices are made once. `hessian_of(&molecule,
&thresholds)` captures the choices and makes the reference first. `ΔE_DIP` and
the SCF energy are left out.

The result is `mp2_hessian`'s `Hessian`: `columns` as they came, `matrix` their
symmetrized mean, `asymmetry` the largest of `H − Hᵀ`. `frequencies(&molecule,
&scf, &matrix)` is `mp2_hessian`'s too: the DF-RHF Hessian added, the
translations and the rotations projected out. `../../mp2_hessian/notes/hessian.md`
is their account.

## Decisions

- **The directions run one after another**, each on the whole pool, as
  `mp2_hessian`'s: a direction's stages are parallel, and each holds its own
  `(μν|K)^v` and `Γ^v`.
- **`hessian` takes the reference**, so that a caller has its timings, and the
  interchanged Hessian the same zero-order work.

## Results

The largest element of a difference, hartree/bohr²; frequencies in cm⁻¹.

| | against the canonical golden, bar 1e-7 | frequencies, bar 0.1 | asymmetry of the columns |
|---|---|---|---|
| h2o, zero thresholds | 1.9e-9 (largest element 3.0e-2) | 1.3e-4 | 6.3e-12 |
| h2o_dimer, zero thresholds | 1.9e-9 (2.8e-2) | 1.0e-3 | 1.2e-11 |
| h2o_dimer, defaults | | | 1.1e-11, bar 1e-8 |

The errors are the size of the golden's own asymmetry, 1.4e-9 and 2.1e-9
(`goldens.md`). The three cases take 35 minutes on two threads of a shared
4-core cloud host.

**Planted**: a coordinate's direction not cleared before the next turns h2o red,
at 2.1e-2.
