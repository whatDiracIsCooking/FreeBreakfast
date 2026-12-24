# reference/data — the canonical Hessian and frequency goldens

Written by `reference/hessian.py` (#6574), read by
`fb_dlpno_ccsd_hessian::goldens`. The molecules are
`../../../mp2/reference/data/molecules.json`'s, over the tree's cc-pVDZ and
cc-pVDZ-JKFIT; atomic units; a coordinate is `3 A + k` for atom A and axis k.

## `hessian/<name>.json` — h2o, h2o_dimer

- `hessian`: `3N` rows of `3N`, hartree/bohr²: row x, column y is
  `∂²E_corr/∂x∂y` of the canonical frozen-core DF-CCSD **correlation**
  energy, y the coordinate that was displaced. As differenced, not
  symmetrized;
- `gradient`: `3N` numbers, hartree/bohr, the analytic gradient that is
  differenced at the molecule's own geometry;
- `steps`: the two steps of the four-point difference, bohr;
- `scf_conv_tol`, `scf_conv_tol_grad`: each SCF's, on the energy and on the
  orbital gradient's norm;
- `conv_tol`, `conv_tol_normt`: each CCSD's, on the energy and on the
  amplitudes' change as a norm; `conv_tol_lambda`: the multipliers', on the
  largest element of their change;
- `asymmetry`: `max |H − Hᵀ|`; `sum_rule`: the largest element of either
  index summed over the atoms. The generator refuses a matrix with either at
  1e-7 or above, and a gradient 1e-9 or more from
  `../../../ccsd_gradient/reference/data/gradient`'s.

What is differenced is the dense DF-CCSD gradient of
`steps/tests/data/ccsd_gradient_dense.py`, in NumPy over PySCF's integrals,
less PySCF's DF-RHF gradient at the same SCF.

| | largest element | asymmetry | sum rule | gradient against its golden |
|---|---|---|---|---|
| h2o | 3.0e-2 | 1.4e-9 | 2.0e-9 | 5.9e-11 |
| h2o_dimer | 2.8e-2 | 2.1e-9 | 2.3e-9 | 7.9e-11 |

## `frequencies/<name>.json` — h2o, h2o_dimer

Harmonic wavenumbers in cm⁻¹, ascending, an imaginary one negative, by
`../../../mp2_hessian/reference/frequencies.py`'s function on these Hessians:
`rhf`, PySCF's DF-RHF Hessian's; `total`, that plus `hessian/<name>.json`'s
matrix, symmetrized; `masses`, each atom's in daltons.
`../../../mp2_hessian/reference/data/README.md` has the layout, and why
neither geometry is a stationary point.

## butane, not a gate

`hessian/butane.json` and `frequencies/butane.json` are by hand once (#6600),
by `reference/symmetric.py`, for `dlpno_ccsd_hessian_study` to be read
against. No test reads them and `hessian.py --check` does not make them again.
The layouts are the ones above, with `"gate": false` and

- `gradients`: how many were computed, 28 where `hessian.py` would take 169;
- `four_point`: the two coordinates done at both steps, and the most that
  moves an element; every other is the plain difference at the first step;
- `four_points_move`, in the frequencies' file: the same of a frequency, cm⁻¹.

The rest of the matrix is from the point group, C2h, and from the translations
and rotations, by least squares, so `sum_rule` is imposed and measures only
that fit. What is known of the matrix's error:

| | butane | h2o, against its golden | h2o_dimer, against its golden |
|---|---|---|---|
| Hessian, Eh/bohr² | asymmetry 4.7e-9; four points 1.3e-8 | 8.7e-9 | 1.6e-8 |
| gradient, Eh/bohr | 3.3e-11 from `../../../ccsd_gradient`'s golden | 1.9e-13 | 1.6e-12 |
| frequencies, cm⁻¹ | four points 3.0e-5 | 2.5e-5 | 7.1e-4 |

The last two columns are `symmetric.py --compare`'s. Butane took 80 minutes
with one worker of one thread, beside other jobs.

## Regenerating

From the worktree root, 26 minutes with one worker of one thread (`--workers`). A stopped run started again goes
on from `hessian/<name>.partial.json`. `--check` computes everything again
into a temporary directory and compares: the matrix, the gradient and the two
measures at 1e-8 absolute, the frequencies at 1e-4 cm⁻¹, the settings
exactly.

```bash
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/ccsd_hessian/reference/hessian.py
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/ccsd_hessian/reference/hessian.py --check
```
