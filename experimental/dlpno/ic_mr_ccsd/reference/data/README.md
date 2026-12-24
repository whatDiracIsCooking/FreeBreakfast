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

**The scaling run's molecules** (#6330), `CHAINS` in the generator, are not
here: 1.9 MB of orbitals for one run of `src/bin/mr_scaling.rs`, whose first
lines say how to make them. They are the same files of the all-trans
1-alkenes in cc-pVDZ, CAS(2,2), and of the n-alkanes with as many carbons,
which are mp2's geometries and DF-RHF.

| Case | (frozen, core, active, virtual) | `E_ref`, hartree | Natural occupations | Least curvature |
|---|---|---|---|---|
| `alkene_c4` | (4, 11, 2, 79) | −156.1403686492 | 1.912 0.088 | 0.040 |
| `alkene_c6` | (6, 17, 2, 119) | −234.2130501515 | 1.912 0.088 | 0.040 |
| `alkene_c8` | (8, 23, 2, 159) | −312.2855070805 | 1.912 0.088 | 0.040 |
| `alkene_c12` | (12, 35, 2, 239) | −468.4303551226 | 1.912 0.088 | 0.040 |

## `curves/` — `reference/references.py --curves`, `reference/dense.py --curves` (#6329)

The points of `../../src/bin/mr_curve.rs`, in the files of the section above,
their own `molecules.json` with them: `ethylene_twist_<degrees>`, 0 to 90 by
10, cc-pVDZ, and `butene_stretch_<hundredths>`, the double bond at 1.00 to
2.20 times its length by 0.15, 6-31G; CAS(2,2). Each point starts from the
orbitals of the one before it, and the generator asserts that the active and
the occupied spaces of the two have no singular value of their overlap below
0.9 (the least is 0.9004, from 1.00 to 1.15) and that the two ends that are
cases above, `ethylene_90` and `butene`, have their energies to 1e-9.
With an active orbital exchanged for its neighbour the overlap is at most 0.05.

| Ethylene | `E_ref`, hartree | Occupations | | Butene | `E_ref`, hartree | Occupations |
|---|---|---|---|---|---|---|
| 0° | −78.0671107886 | 1.912 0.088 | | 1.00 | −156.0697368863 | 1.903 0.097 |
| 10° | −78.0650441622 | 1.910 0.090 | | 1.15 | −156.0410245203 | 1.825 0.175 |
| 20° | −78.0588731866 | 1.906 0.094 | | 1.30 | −155.9836522096 | 1.712 0.288 |
| 30° | −78.0486923949 | 1.897 0.103 | | 1.45 | −155.9248874019 | 1.573 0.427 |
| 40° | −78.0346901642 | 1.882 0.118 | | 1.60 | −155.8726982241 | 1.435 0.565 |
| 50° | −78.0172172856 | 1.857 0.143 | | 1.75 | −155.8280449179 | 1.317 0.683 |
| 60° | −77.9969594064 | 1.809 0.191 | | 1.90 | −155.7900809169 | 1.226 0.774 |
| 70° | −77.9754270320 | 1.709 0.291 | | 2.05 | −155.7577744412 | 1.161 0.839 |
| 80° | −77.9563842058 | 1.472 0.528 | | 2.20 | −155.7301807234 | 1.114 0.886 |
| 90° | −77.9479556287 | 1.000 1.000 | | | | |

`dense.json` has `relaxed` of `<case>/dense.json` below for a few points,
ethylene's 0°, 10° and 80° and butene's 1.00 and 2.20, solved from no
amplitudes at the CASSCF's c, so `iterations` counts them all.
`mr_curve` makes the others' dense energies itself, at zero thresholds, and
compares these with its own first.

All the references take a minute. A dense energy takes 5 to 23 minutes, and
`dense.py --curves` makes the named points alone, or every one that the table
has not:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/references.py --curves [--check]
OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/dense.py --curves [point ...]
```

## `basis/` — `reference/active.py` (#6318)

The metric and its orthogonal operators of `../../../../ic_mr_ccsd/metric.py`,
η = 1e-4, doubles normal-ordered, the cut absolute, for the three singlets of
`active/`, `cas44_weak`, `h2o_sym` and `h2o_str`. The generator's docstring
says what each file is. `cas44_weak` is the one that loses singles to the cut.

```bash
uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/active.py [--check]
```

## `<case>/dense.json`, `h2o_sym/random/`, `ethylene_90/densities/` — `reference/dense.py` (#6317)

The dense method the local one converges to (`../../notes/method.md`), over
the orbitals above. Energies in hartree.

- `order` and `eta`: the commutator's, 2, and the metric's.
- `closed_shell_ccsd`: the CCSD of the core and virtual orbitals alone, at the
  CASSCF's generalised Fock matrix: its `correlation` energy, `iterations`.
- `fixed`, at the CASSCF's own c, and `relaxed`, each with
  - `energy`, the total one, and `correlation`, that less `e_ref`;
  - `closed_shell` and `active`, the correlation energy's two parts;
  - `kept`, the functions the metric's cut keeps, by class;
  - `overlap`, |⟨c|c⁰⟩|, c⁰ the CASSCF's;
  - `iterations`, amplitude updates, and `macro_iterations`; the relaxed solve
    starts from the fixed one, so both count what it adds.
- `seconds`, wherever they stand, are of a shared 4-core cloud box, one to two
  threads: an order of magnitude, no benchmark.
- `first_order`: by class, the energy −Σ R̃²/d of the first-order amplitudes,
  R̃ the orthogonal residual at no amplitudes and d the solver's denominators,
  over Foster–Boys core orbitals. `Sijrs`' is the whole closed-shell one.
- `random_energy`, `h2o_sym` alone: the total energy at `random/`.

`h2o_sym/random/` is one seeded random point, not a solution: `ci`, a singlet;
the raw amplitudes `t_<class>`; the raw residual `r_<class>` there, both parts
in it; and `heff`, over the CAS determinants, without the constant (the nuclear
repulsion and the frozen core's own energy) that `random_energy` has. A class's axes are `../../notes/plan.md`'s, so `t_Sijrs` is
half of the closed-shell `t_ij^rs`. `heff[row, column]` numbers a determinant
β string fastest; for a singlet's equal spins α fastest is the same matrix.

`ethylene_90/densities/` (#6324) is `<1|E_rr'|1>` of the amplitudes of
`first_order`, by class, `[r, r', key]`: one density an LMO (`Srsi`, `Sir`),
a pair i ≤ j at i + j (j + 1)/2 (`Sijrs`, `Sijr`) or one in all (`Srs`, `Sr`).
`Sir`'s has `ia`'s and the pair (i, i)'s in it, `Sr`'s `at`'s and `Srs`'. r
and r' are the case's own virtual orbitals, `c.npy`'s. `lmos` has the
Foster–Boys orbitals, a column each over its core ones. So another program
turns its densities by the overlap of its virtual orbitals with `c.npy`'s and
finds each LMO by its overlap, whose sign does not matter.

Regenerate, or check against determinants, PySCF and the committed files, from
the worktree root (by default `--check` runs the water cases and
`ethylene_90`):

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/dense.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ic_mr_ccsd/reference/dense.py --check
```

The arrays belong to the committed `c.npy`: made again after new orbitals, the
energies stay and the arrays do not.
