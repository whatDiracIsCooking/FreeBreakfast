# reference/data — the finite-difference goldens

Written by `reference/gradients.py` (#5752), read by
`fb_dlpno_mp2_gradient::harness`. The molecules are
`../../../mp2/reference/data/molecules.json`'s, over the tree's cc-pVDZ and
cc-pVDZ-JKFIT; atomic units; a coordinate is `3 A + k` for atom A and axis
k. Every derivative is the four-point central difference at h = 5e-3 bohr,

    f' = (f(−2h) − 8 f(−h) + 8 f(h) − f(2h)) / 12h,

four values always in that order. The energy is the canonical frozen-core
DF-MP2 correlation energy (PySCF's `DFMP2`) of a DF-RHF converged to 1e-12
in the energy and 1e-10 in the orbital gradient's norm.

## `gradient/<name>.json` — h2o, h2o_dimer, butane

- `gradient`: `∂E_corr/∂x`, `3N` numbers, the correlation energy's alone;
- `e_corr_df_mp2`: the four energies of each coordinate;
- `name`, `step` (h), `conv_tol`, `conv_tol_grad`.

## `scf/`

Converged SCFs, one point each: h2o, h2o_dimer and butane at their own
geometries, and the last two at the stencil's four points along each of four
directions.

- `directions.json`: `seed`, `step` (h) and, under `molecules`, four unit
  vectors a molecule in its `3N` coordinates: normal variates of numpy's
  `default_rng([seed, 3N])`, normalized.
- `molecules.json` and `molecules/<point>/`: the layout of
  `../../../mp2/reference/data`, so `fb_dlpno_mp2::molecules` reads both:
  the point's SCF, `e_corr_df_mp2` its canonical correlation energy.

A point is `<name>_ref`, the molecule's own geometry, or
`<name>_d<direction>_<m|p><steps>`: `butane_d2_m1` is butane at −h along
direction 2. `../../../mp2`'s golden of the same molecule stops at 1e-10 in
the energy, where `F[D]` and `S C ε Cᵀ S` still differ by up to 4e-7 and
E_corr by 1e-8; `<name>_ref` is converged as the displaced points are.

**The orbitals' signs are not fixed**, unlike `../../../mp2`'s: C's columns
are PySCF's, ascending in energy, and neither side matches them to the
reference geometry's in sign or order. What carries from one point to the
next is the span of the core columns (the first `n_frozen`) and of the
valence ones (up to `n_occupied`); a reader must depend on nothing more.
The two never mix: the 1s energies lie over 9 hartree below the valence.

## Regenerating

From the worktree root; two minutes on two cores, one process each
(`--workers`). `--check` regenerates every file into a temporary directory
and compares it with these at 1e-9 absolute, C's columns up to a sign.

```bash
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/mp2_gradient/reference/gradients.py
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/mp2_gradient/reference/gradients.py --check
```
