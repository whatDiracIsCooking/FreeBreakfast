# reference/data — the DF-CCSD goldens

Written by `reference/ccsd.py` (#5731), read by
`fb_dlpno_ccsd::goldens`. One directory per molecule of
`../../../mp2/reference/data/molecules.json`:

- `<name>/golden.json`: `n_valence`, `n_virtual`, `naux`,
  `e_corr_df_ccsd` (the canonical frozen-core DF-CCSD correlation energy
  over cc-pVDZ-JKFIT), `e_corr_df_mp2` (the DF-MP2 energy of the same
  integrals), the solver's tolerances and the `shapes` of the arrays
  beside it (empty where there are none).
- `<name>/t1.npy`, `t2.npy`, for `h2o` and `h2o_dimer`: the converged
  closed-shell amplitudes `t1[i, a]`, `t2[i, j, a, b]`, float64, Fortran
  order, in the canonical valence and virtual orbitals of mp2's golden
  (its `c.npy`, its order and signs).

**The program** is PySCF 2.14's `cc.CCSD` on a density-fitted SCF object
(`pyscf.cc.dfccsd.RCCSD`), stopped at 1e-10 in the energy and 1e-8 in the
amplitudes' norm. Two things are set by hand so that Rust and PySCF hold
the same problem to the last digit: the orbitals are the committed ones
(no SCF is run), and the Fock matrix is `diag(ε)` of the committed
energies. PySCF would rebuild F from C, whose occupied–virtual block is the
committed SCF's own convergence error.

**Every integral class is fitted with the SCF's set**, checked each run:
the generator builds `B = L⁻¹ (P|pq)` over the carried cc-pVDZ-JKFIT
itself and compares `oooo`, `ovoo`, `ovov`, `oovv`, `ovvo` in full, and
`ovvv` and `vvvv` over 200 sampled virtual pairs, with PySCF's; the largest
difference it accepts is 1e-9, and the runs print about 1e-13. The aux
function count is asserted against the carried set's.

**The ladder** is contracted by the generator from the same `vvL`, held in
memory; PySCF's own rereads it from disk in slivers, minutes per iteration
at octane's size. It is asserted equal to PySCF's on seeded amplitudes for
every molecule of at most 100 virtuals (all but octane).

Regenerate, or check a fresh run against these (1e-9 in the energies, 1e-7
in the amplitudes), from the worktree root:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ccsd/reference/ccsd.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/ccsd/reference/ccsd.py --check
```

Molecule names after the options restrict either to those.
