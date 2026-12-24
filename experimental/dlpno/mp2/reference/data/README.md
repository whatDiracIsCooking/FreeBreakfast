# reference/data — the goldens

Written by the generators beside `data/` (`reference/<module>.py`), read
by `fb_dlpno_mp2::molecules` and the tests. Every array is a float64
`.npy` in Fortran (column-major) order, AO axes in the tree's order and
normalization (`reference/common.py`). A generator writes nothing
run-dependent, so a rerun reproduces its files; each file is under 3 MB.

## `molecules.json`, `molecules/` — `reference/molecules.py` (#5522)

- `molecules.json`: the milestone's molecules (`order`), each its atoms
  (symbol, position in bohr), charge and multiplicity, and the two sets'
  names (`basis`, `aux_basis`). The one table both sides read. An entry with
  a `basis` of its own is read in that one (`../../../ic_mr_ccsd`'s table).
- `molecules/<name>/golden.json`: the header: `nao`, `nmo`, `naux`,
  `n_frozen`, `n_occupied`, each array's `shapes`, `e_rhf`, `e_nuc`,
  `e_corr_df_mp2` (canonical frozen-core DF-MP2 over cc-pVDZ-JKFIT) and the
  SCF's `conv_tol` and `conv_tol_grad`.
- `molecules/<name>/s.npy`: the AO overlap, `nao × nao`.
- `molecules/<name>/c.npy`: the DF-RHF orbitals, `nao × nmo`, core,
  valence, virtual; each column's largest element positive.
- `molecules/<name>/mo_energy.npy`: their energies, `nmo`, ascending.

Regenerate, or check a fresh run against these at 1e-9 absolute (a few
seconds), from the worktree root:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/molecules.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/molecules.py --check
```

A later generator adds its own section and its own `<module>/` directory.
