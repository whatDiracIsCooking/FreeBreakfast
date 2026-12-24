# reference/data — the finite-difference goldens

Written by `reference/gradients.py` (#6198), read by
`fb_dlpno_ccsd_gradient::goldens`. The molecules are
`../../../mp2/reference/data/molecules.json`'s, over the tree's cc-pVDZ and
cc-pVDZ-JKFIT; atomic units; a coordinate is `3 A + k` for atom A and axis
k. The energy is the canonical frozen-core DF-CCSD correlation energy
(PySCF's `cc.CCSD` on a density-fitted SCF), converged to 1e-11 in the
energy and 1e-9 in the amplitudes, of a DF-RHF converged to 1e-12 in the
energy and 1e-10 in the orbital gradient's norm. The derivative is the
four-point central difference at h = 5e-3 bohr,

    f' = (f(−2h) − 8 f(−h) + 8 f(h) − f(2h)) / 12h,

four values always in that order.

## `gradient/<name>.json` — h2o, h2o_dimer, butane

- `gradient`: `∂E_corr/∂x`, `3N` numbers, the correlation energy's alone;
- `e_corr_df_ccsd`: the four energies of each coordinate;
- `e_corr_reference`: the energy at the molecule's own geometry;
- `n_valence`, `n_virtual`, `naux`: `../../../ccsd`'s dimensions;
- `analytic`, h2o's only: the same gradient from
  `steps/tests/data/ccsd_gradient_dense.py`'s analytic equations, its total
  less PySCF's DF-RHF gradient;
- `name`, `step` (h), `scf_conv_tol`, `scf_conv_tol_grad`, `conv_tol`,
  `conv_tol_normt`.

## Regenerating

From the worktree root, all three or the named ones, one process an energy
(`--workers`). `--check` regenerates into a temporary directory and compares
with these at 1e-8 absolute. A stopped run goes on by coordinate from
`gradient/<name>.partial.json`, which is not committed.

```bash
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/ccsd_gradient/reference/gradients.py
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/ccsd_gradient/reference/gradients.py --check h2o
```
