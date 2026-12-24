# reference/data — the DF-CCSDT goldens

Written by `reference/ccsdt.py` (#6234), read by `fb_dlpno_ccsdt::goldens`.
One directory for each of `h2o`, `h2o_dimer`, `h2o_dimer_60` and `propane`
(whose run is not finished: it has its SCF golden and no `golden.json` yet):

- `<name>/golden.json`: `n_valence`, `n_virtual`, `naux`; the canonical
  frozen-core correlation energies over cc-pVDZ-JKFIT, `e_corr_df_ccsdt`,
  `e_corr_df_ccsd` and `e_corr_df_t` (the (T) correction alone, at the CCSD
  amplitudes); the solver's tolerances; the `shapes` of the arrays beside it
  (empty where there are none); and the run's `seconds`, `threads` and
  `peak_memory_gb`, on a shared box, so rough.
- `<name>/t1.npy`, `t2.npy`, `t3.npy`, for `h2o`: the converged closed-shell
  amplitudes `t1[i, a]`, `t2[i, j, a, b]` and `t3[ijk, a, b, c]`, ijk over
  i ≤ j ≤ k with k fastest (`goldens::triple_index`), float64, Fortran
  order, in the canonical valence and virtual orbitals of the SCF golden.
  The dimer's T3 is 53 MB and is not stored.

And propane's SCF golden, which mp2 does not have: `molecules.json` (its
geometry, all-trans like mp2's alkanes) and `molecules/propane/`, in mp2's
layout, written by mp2's own functions. `goldens::molecule(name)` gives any
of the four from the directory that has it.

**Propane, not butane.** Butane (13 valence orbitals, 89 virtuals) was tried
first, on 3 threads of the 4-core, 15 GB cloud box beside other jobs: 24
minutes into its first iteration it was not done, at 5 GB, so its 15 or so
iterations would have passed 7 hours. Propane has 10 valence orbitals and 69
virtuals.

**The program** is PySCF 2.14's `cc.rccsdt.RCCSDT`, stopped at 1e-10 in the
energy and 1e-8 in the norm of the amplitudes' step (1e-10 for `h2o`, whose
amplitudes are stored). Three things are set by hand:

- **The problem.** The orbitals are the committed ones, the Fock matrix is
  `diag(ε)`, and every `(pq|rs)` is `Σ_K B^K_pq B^K_rs` with ccsd's
  generator's `B = L⁻¹ (P|pq)`. PySCF transforms no integral of the CCSDT.
  E(CCSD) and E((T)) come from `dfccsd` and `ccsd_t`, whose integrals are
  compared with the same B class by class (1e-9), and E(CCSD) must equal
  ccsd's golden to 1e-9.
- **DIIS.** PySCF drops the eigenvalues of the error overlaps below an
  absolute 1e-14, which from a step of 1e-7 on is all of them, and the
  iteration then wanders at a few 1e-8. The overlaps are scaled first; it
  then converges to 1e-10 and below.
- **The T3 ladder** is contracted as matrix products over one stored W;
  PySCF's einsum permutes the `v⁴` W for each ijk. It is asserted equal to
  PySCF's on seeded amplitudes every run.

**T3 has no totally symmetric part**: `Σ_P t_ijk^P(abc) = 0`. The energy and
the T1 and T2 residuals do not depend on that part, and PySCF projects it
out of every update, so the T3 residual is zero at these amplitudes only
after the same projection.

Regenerate, or check a fresh `h2o` and `h2o_dimer` against these (1e-9 in
the energies, 1e-7 in the amplitudes), from the worktree root:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ccsdt/reference/ccsdt.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ccsdt/reference/ccsdt.py --check
```

Molecule names after the options restrict either to those. `--checkpoint DIR`
saves the amplitudes after every iteration and goes on from them;
`--molecule` rewrites propane's geometry and SCF golden, after which its
`golden.json` is stale.
