# reference/data — the goldens

Read by `fb_dlpno_ic_mr_ccsd::goldens` and the tests. Every array is a
float64 `.npy` in Fortran (column-major) order, AO rows in the tree's order
and normalization (`../../../mp2/reference/common.py`). A later generator
adds its own section and its own files.

## `molecules.json`, `<case>/reference.json`, `c.npy`, `ci.npy` — `reference/references.py` (#6312)

- `molecules.json`: the cases (`order`), each its atoms (symbol, position in
  bohr), its orbital `basis`, charge and multiplicity, and the one fitting
  set, cc-pVDZ-JKFIT.
- `<case>/reference.json`: `nao`, `nmo`, `naux`; the orbitals of each class,
  `n_frozen`, `n_core`, `n_active`, `n_virtual`; `n_active_electrons`; the
  arrays' `shapes`; `e_ref`, `⟨0|H|0⟩` with the nuclear repulsion `e_nuc`,
  hartree; `gradient_tol`, the orbital gradient's norm the optimizer stopped
  under.
- `<case>/c.npy`: the orbitals, `nao × nmo`: frozen, core, active, virtual.
- `<case>/ci.npy`: the normalised CI vector over PySCF's (alpha, beta)
  strings of the active orbitals; `[[1]]` where none is active.

| Case | Basis, CAS | (frozen, core, active, virtual) | `E_ref`, hartree | Natural occupations | Least curvature |
|---|---|---|---|---|---|
| `h2o_sym`, 1.02 times the equilibrium O–H | 6-31G, (4,4) | (1, 2, 4, 6) | −76.0378428628 | 1.977 1.973 0.025 0.025 | 0.021 |
| `h2o_str`, 1.9 times | 6-31G, (4,4) | (1, 2, 4, 6) | −75.8235355680 | 1.665 1.625 0.377 0.332 | 0.064 |
| `h2o_cas00`, at equilibrium | 6-31G, (0,0) | (1, 4, 0, 8) | −75.9839712687 | | |
| `ethylene_90`, twisted by 90° | cc-pVDZ, (2,2) | (2, 5, 2, 39) | −77.9479556287 | 1.000 1.000 | 0.513 |
| `butadiene`, s-trans | cc-pVDZ, (4,4) | (4, 9, 4, 69) | −154.9861328614 | 1.935 1.887 0.117 0.061 | 0.038 |
| `butene`, all-trans 1-butene | 6-31G, (2,2) | (4, 11, 2, 35) | −156.0697368863 | 1.903 0.097 | 0.055 |
| `hexene`, all-trans 1-hexene | 6-31G, (2,2) | (6, 17, 2, 53) | −234.1045256574 | 1.903 0.097 | 0.055 |
| `ethylene_h2o_60`, 60 bohr apart | 6-31G, (2,2) | (3, 9, 2, 25) | −154.0174900374 | 1.902 0.098 | 0.056 |
| `ethylene`, the dimer's | 6-31G, (2,2) | (2, 5, 2, 17) | −78.0335187047 | 1.902 0.098 | 0.056 |

The curvature is the orbital Hessian's least eigenvalue at the fixed CI
vector, hartree: positive, so each case is a minimum of the orbitals, not
`../../../../ic_mr_ccsd`'s saddle `h2o_631g_cas44`. Of the small ones
`h2o_sym`'s and `h2o_str`'s are the dense Hessian's to 1e-8. In every
planar hydrocarbon the active orbitals are the π ones.

**The program** is PySCF 2.14: `RHF(...).density_fit` over the carried set,
its `CASSCF` with the spin fixed, then Newton steps in the orbitals, the CI
problem solved densely before each, to a gradient of 1e-8. Asserted for
every case before it is written:

- the generalised Fock matrix's inactive–virtual block is below 1e-6 (the
  largest is 1.0e-9), and so is the orbital gradient's norm (9.2e-9);
- the least curvature is above 1e-3 hartree;
- `e_ref` equals `⟨0|H|0⟩` over integrals the generator fits itself, to
  1e-9 hartree, so no two-electron integral is an exact one;
- `h2o_sym` and `h2o_str` have the energies of the same points of
  `experimental/ic_mr_ccsd/results/benchmark/h2o_stretch.json`, to 1e-9.

The inactive orbitals and the virtual ones diagonalize the generalised Fock
matrix, the frozen being the lowest; the active ones are the optimizer's.
Two runs agree in the energy, not in C, whose active orbitals and degenerate
pairs may turn.

**Size consistency.** `ethylene_h2o_60` is `ethylene` and the water of
`h2o_cas00`, same geometries and orientations, moved 60 bohr along x, so the
parts apart need no case of their own. Its `E_ref` is 6.4e-8 hartree below
their sum, before any correlation: compare two methods' differences, not one
difference with zero.

The geometries of the hydrocarbons are idealised: C=C 1.34 Å, C–C 1.50 Å
beside a double bond, 1.46 Å between two and 1.53 Å elsewhere, C–H 1.09 Å,
angles 120° at a doubly bonded carbon and tetrahedral at any other.

Regenerate, or check the energies of a fresh run against these at 1e-9
hartree, from the worktree root; case names after the options restrict
either to those, and `--out DIR` writes elsewhere:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/references.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/references.py --check
```

`butadiene` is the slowest, a few minutes.

## `basis/` — `reference/active.py` (#6318)

The metric and its orthogonal operators of `../../../../ic_mr_ccsd/metric.py`,
η = 1e-4, doubles normal-ordered, the cut absolute, for the three singlets of
`active/`, `cas44_weak`, `h2o_sym` and `h2o_str`. The generator's docstring
says what each file is. `cas44_weak` is the one that loses singles to the cut.

```bash
uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/active.py [--check]
```
