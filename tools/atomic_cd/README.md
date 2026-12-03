# `tools/atomic_cd/`

What is left of the Python acCD generator: the PySCF side of the checks on
the acCD sets it used to write. **The generator is Rust now**:
`fb_stamps::accd` (`stamps/src/accd.rs`, its module doc the method at
length) computes one element's set, and `tools/stamps`' `free-breakfast-accd`
writes every element of an orbital set as one BSE document
(`data/aux_basis/README.md`, "Regenerating", has the commands; `README.md`'s
`fb_tools_stamps` row, the options). The Python modules that generated
(`cli.py`, `aux_set.py`, `compact.py`, `contract.py`, `cholesky.py` and
`eri_quartet.py`'s pairs and screen) were retired by #2141; the tag
`cpp-final:tools/atomic_cd` keeps them. The method they ran is kept, as an
independent reference for `fb_stamps::accd`'s tests, in
`tools/emit/accd_method.py`.

| Module | What it does |
|---|---|
| `eri_quartet` | `build_mol`, a PySCF Mole over a basis; `basis_from_bse`, one element's shells out of a BSE document (an orbital set of `data/basis/` or an acCD set of `data/aux_basis/`); `PackedSymmetric`, a packed symmetric matrix. The integral references under `integrals/host/tests/data/` read `data/basis/` through `basis_from_bse` too. |
| `df_check` | How well an aux set fits: the one-centre ERI error over one atom, and E(DF-RHF) - E(RHF) for CO and CH4. |

## Tests

`tests/pytest/test_atomic_cd.py` checks the committed `*-acCD-6-6` sets
against PySCF: each covers its orbital set and stops at i, with carbon's
function count `data/aux_basis/README.md`'s; each l's functions are
Coulomb-orthogonal (PySCF's `int2c2e`, 2e-8); the contraction problem is one
block per (l, m), the same for every m; and cc-pVDZ-acCD-6-6 fits CO and CH4
within 1e-4 Eh. It skips without the `tools` group (and so on the push gate):

```sh
uv run --group tools pytest -rs tests/pytest/test_atomic_cd.py
```

## How good is it

Measured with the retired Python tool at its own defaults (1e-7 Cholesky,
1e-5 contraction, no cap), before the `*-acCD-6-6` setting became the
default; the `*-acCD-6-6` sets' own measurements are in
`data/aux_basis/README.md`.

C/H/O with cc-pVTZ, functions per C atom; dE is E(DF-RHF) - E(RHF):

| Aux set | C functions | one-centre error | dE CO (Eh) | dE CH4 (Eh) |
|---|---|---|---|---|
| default (contracted) | 190 | 3.8e-6 | +1.1e-7 | +2.6e-7 |
| `--no-contract` | 309 | 7.2e-5 | +2.4e-7 | +3.2e-7 |
| cc-pVTZ-JKFIT | 79 | 1.6e-2 | +1.3e-4 | -1.9e-6 |

So the default sets are about JKFIT's size at cc-pVDZ (71 functions on C
against 70) and 2.4x at cc-pVTZ, and on CO one order (cc-pVDZ) to three
orders (cc-pVTZ) more accurate. That is the unbiased-basis trade the aCD
papers describe: no method-specific fitting, tunable accuracy, more
functions as the orbital basis grows. At cc-pVDZ the CO error floors near 3e-5 at any threshold --
the one-centre-product limit, since no one-centre function exactly
represents a two-centre orbital product. Generation is under a second even
for cc-pV5Z (0.7 s, ~600 MB); its `--df-check` at 5Z was a minute, nearly all
of it PySCF's conventional reference RHF.

**Pruning trades integrals for energies.** On C/cc-pVTZ (uncontracted),
`--prune-l` raised the one-centre ERI error ~170x while moving the DF-RHF
energies by under 1e-6 Eh at l_inc = 1 (about 1e-5 at l_inc = 0). That is Eq. 9 working as designed for HF and
MP2, but integrals involving virtual products -- a CASSCF orbital Hessian,
CCSD's particle-particle terms -- have not been checked.

**Capping at g costs integrals, not much energy.** On Fe/cc-pVDZ
`--max-l 4` drops the l = 5, 6 functions that f x f products need: the
one-centre ERI error goes from 1.1e-6 to 1.1e-2. DF-RHF barely notices: on
the Zn atom dE is +7.6e-6 Eh either way, on ZnH2 (r = 1.535 A) +1.9e-5
uncapped against +6.0e-5 capped.

## Things that were derived or decided here, not copied

- **The acCD metric is a closed form.** For same-centre normalized
  r^l exp(-a r^2) Y_lm, (a|b)/sqrt((a|a)(b|b)) = sech(ln(a/b)/2)^(l+1/2): a
  function of log-exponent spacing alone. It matches PySCF's `int2c2e` to
  1e-15 at l = 0 and 3e-13 at l = 10, where it is the more accurate.
- **Cholesky vectors are not coefficients.** A vector holds Coulomb
  overlaps (phi_k|psi_J); the basis is the pivots. An earlier version wrote
  the vectors as contractions: it fit the isolated atom 10-100x better and
  CO ~10^4x worse (5e-3 Eh). An atom-only check cannot see this, which is
  why `df_check` runs molecules.
- **Eq. 16 is kept on measurement**: against plain a+b exponents it was as
  good or better on CO/CH4 from cc-pVDZ to cc-pVQZ and a tie at cc-pV5Z.
- **Contraction's per-l block structure was checked, not assumed**: W
  couples only equal (l, m) (off-block ~5e-12 relative) and every m gives
  the same block (5e-13), so one component per l is exact.
- **The ERIs use full eight-fold symmetry**: packed lower triangle of the
  unique-pair matrix (`eri_quartet.PackedSymmetric`), read only through a
  diagonal, a row gather and lower-row blocks.

## Not done

- **The acCD-6-6 sets were measured on DF-RHF energies only** (CO, CH4,
  H2O; `data/aux_basis/README.md`), and the `--max-l 6` cap on cc-pVTZ's
  and aug-cc-pVTZ's Sc-Zn not at all.
- **Small bases can starve H.** In 6-31G and 6-31G* H has only s, so its set
  is s only and H-X bond products fit to ~1e-4-1e-3 Eh; nothing at l = 1 is a
  candidate. Those two were not carried.
- **Tested on C, H, O and (DF-RHF energy only) Zn.** The other heavy
  elements were generated but not measured, and ECP bases (pruning's l_occ
  assumes all-electron) and correlated or CASSCF energies are open.

## References

1. N. H. F. Beebe and J. Linderberg, "Simplifications in the generation and
   transformation of two-electron integrals in molecular calculations",
   *Int. J. Quantum Chem.* **12**, 683 (1977). -- Cholesky decomposition of
   the ERI matrix; the bound the pivoted Cholesky relies on.
2. H. Koch, A. Sanchez de Meras and T. B. Pedersen, "Reduced scaling in
   electronic structure calculations using Cholesky decompositions",
   *J. Chem. Phys.* **118**, 9481 (2003), doi:10.1063/1.1578621. -- Full
   molecular CD; arbitrary accuracy, but molecule-specific.
3. F. Aquilante, R. Lindh and T. B. Pedersen, "Unbiased auxiliary basis sets
   for accurate two-electron integral approximations", *J. Chem. Phys.*
   **127**, 114107 (2007), doi:10.1063/1.2777146. -- Atomic CD as an
   auxiliary basis.
4. F. Aquilante, L. Gagliardi, T. B. Pedersen and R. Lindh, "Atomic
   Cholesky decompositions: a route to unbiased auxiliary basis sets for
   density fitting approximation with tunable accuracy and efficiency",
   *J. Chem. Phys.* **130**, 154107 (2009), doi:10.1063/1.3116784. -- aCD
   and acCD.
5. S. Lehtola, "Straightforward and accurate automatic auxiliary basis set
   generation for molecular calculations with atomic orbital basis sets",
   *J. Chem. Theory Comput.* **17**, 6886 (2021), arXiv:2106.11081. -- The
   procedure `fb_stamps::accd` follows (the screen, `--screen`, was not ported): primitive
   pair candidates, Eq. 16 effective exponents, unit-normalized metric.
6. S. Lehtola, "Automatic generation of accurate and cost-efficient
   auxiliary basis sets", *J. Chem. Theory Comput.* **19**, 6242 (2023),
   arXiv:2306.11039. -- SVD contraction (`contract`) and Eq. 9 pruning
   (`fb_stamps::accd`'s `prune_l`).
7. M. Kallay, "A systematic way for the cost reduction of density fitting
   methods", *J. Chem. Phys.* **141**, 244113 (2014),
   doi:10.1063/1.4905005. -- Natural auxiliary functions, the SVD behind
   `contract`.
8. B. I. Dunlap, "Robust and variational fitting: removing the four-center
   integrals from center stage in quantum chemistry", *J. Mol. Struct.
   THEOCHEM* **529**, 37 (2000), doi:10.1016/S0166-1280(00)00528-5. --
   Coulomb-metric fitting errors are second order, why energies tolerate
   what integrals do not.
9. R. Yang, A. P. Rendell and M. J. Frisch, "Automatically generated
   Coulomb fitting basis sets: design and accuracy for systems containing H
   to Kr", *J. Chem. Phys.* **127**, 074102 (2007). -- The l_occ ranges
   Eq. 9 uses.
10. G. L. Stoychev, A. A. Auer and F. Neese, "Automatic generation of
    auxiliary basis sets", *J. Chem. Theory Comput.* **13**, 554 (2017),
    doi:10.1021/acs.jctc.6b01041. -- AutoAux, the main alternative.
11. F. Weigend, "A fully direct RI-HF algorithm: implementation, optimised
    auxiliary basis sets, demonstration of accuracy and efficiency",
    *Phys. Chem. Chem. Phys.* **4**, 4285 (2002), doi:10.1039/B204199P. --
    The JKFIT sets in `data/aux_basis/` that the table above compares
    against.
