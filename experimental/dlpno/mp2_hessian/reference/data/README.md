# reference/data — the canonical Hessian goldens and frequencies

`hessian/` is written by `reference/hessian.py` (#6093), read by
`fb_dlpno_mp2_hessian::harness`. The molecules are
`../../../mp2/reference/data/molecules.json`'s, over the tree's cc-pVDZ and
cc-pVDZ-JKFIT; atomic units; a coordinate is `3 A + k` for atom A and axis
k.

## `hessian/<name>.json` — h2o, h2o_dimer

- `hessian`: `3N` rows of `3N`, hartree/bohr²: row x, column y is
  `∂²E_corr/∂x∂y` of the canonical frozen-core DF-MP2 **correlation**
  energy, y the coordinate that was displaced. As differenced, not
  symmetrized;
- `steps`: the two steps of the Richardson central difference, bohr;
- `conv_tol`, `conv_tol_grad`: each SCF's, on the energy and on the orbital
  gradient's norm;
- `asymmetry`: `max |H − Hᵀ|`; `sum_rule`: the largest element of either
  index summed over the atoms. The generator refuses a matrix with either
  at 1e-7 or above.

What is differenced is an analytic gradient: the dense DF-MP2 one of
`steps/tests/data/mp2_hessian_dense.py`, in NumPy over PySCF's integrals,
less PySCF's DF-RHF gradient at the same SCF.

| | largest element | asymmetry | sum rule |
|---|---|---|---|
| h2o | 3.4e-2 | 1.1e-10 | 8.2e-11 |
| h2o_dimer | 3.1e-2 | 7.8e-10 | 1.2e-9 |

## `frequencies/<name>.json` — h2o, h2o_dimer

Written by `reference/frequencies.py` (#6118), read by `tests/hessian.rs`:
harmonic wavenumbers in cm⁻¹, ascending, an imaginary one negative, of
`pyscf.hessian.thermo.harmonic_analysis` with the translations and rotations
projected out.

- `rhf`: PySCF's DF-RHF Hessian's, over an SCF converged as above, with the
  fitting set's response in full (`auxbasis_response = 2`);
- `total`: that plus `hessian/<name>.json`'s matrix, symmetrized;
- `masses`: each atom's, in daltons, of PySCF's `COMMON_ISOTOPE_MASSES`, the
  most abundant isotopes', which are `Molecule::masses`.

Neither geometry is a stationary point of either energy. The dimer's total
has three imaginary frequencies: MP2 wants its O–H bonds longer, so they are
under compression, and a compressed bond has a negative curvature across
itself. Both Hessians obey `H (e × r) = e × g`, what a rotation gives where
the gradient g is not zero, to 2.2e-7 hartree/bohr at worst.

## Regenerating

From the worktree root; ten minutes on two cores of a loaded 4-core host,
one process each (`--workers`). `--check` computes both again and compares
them with these at 1e-8 absolute.

```bash
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/mp2_hessian/reference/hessian.py
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/mp2_hessian/reference/hessian.py --check
```

`frequencies.py` takes the correlation Hessians as committed, half a minute;
its `--check` is at 1e-4 cm⁻¹.

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2_hessian/reference/frequencies.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2_hessian/reference/frequencies.py --check
```
