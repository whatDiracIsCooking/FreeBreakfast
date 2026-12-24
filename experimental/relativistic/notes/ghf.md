# `ghf`: the two-component SCF (#6172)

`src/ghf.rs`: `ghf(core, s, &Fit, nuclear_repulsion, occupations, guess,
&options) -> Ghf`, a general Hartree-Fock over complex spinors with any
Hermitian core Hamiltonian, `F = h + J − K` of `D = C f C†`, `J` and `K`
`spinor_jk`'s. `Ghf` has the energy, spinors, spinor energies, occupations,
`D`, `F` and `energy_weighted_density()`, `W = C f ε C†`.

- **Occupations** go by position in ascending energy: `aufbau(electrons)`, or
  `averaged_shell(core, shell, electrons)`: Br `(30, 6, 5)`, I `(48, 6, 5)`,
  Tl `(80, 6, 1)`. The energy at fractional occupations is the functional of
  the averaged density, no state's.
- **The guess** is `1 ⊗ D / 2` of the spin-free RHF, or of the SAD density for
  an open-shell atom, which the RHF refuses. `Scf::fit` is the RHF's fit:
  passing it on saves the second three-centre tensor, nearly all the time.

## The checks

Water, HBr and Br in cc-pVDZ (cc-pVDZ-JKFIT), HI and TlH in x2c-SVPall-2c
(its acCD set), point nuclei, tolerance 1e-9. The reference is PySCF's
`scf.GHF(mol).x2c1e().density_fit()` (`reference/ghf.py`). Hartree.

| Check | Bar | water | HBr | HI | Br, 5/6 | TlH, no bar |
|-------|-----|-------|-----|----|---------|-------------|
| energy vs PySCF | 1e-8 | 1.5e-11 | 4.1e-12 | 2.0e-9 | 9.5e-11 | 2.6e-6 |
| worst spinor energy vs PySCF | 1e-6 | 1.3e-10 | 1.1e-10 | 4.7e-8 | 1.7e-10 | 3.1e-3 |
| of them, occupied | | 1.3e-10 | 1.1e-10 | 1.3e-9 | 1.7e-10 | 3.0e-6 |
| spin-free core vs `host_scf::rhf`, from SAD | 1e-9 | 5.7e-14 | 8.2e-12 | 2.4e-11 | | |
| Kramers pairs, all spinors | 1e-8 | 2.1e-14 | 3.3e-13 | 2.4e-10 | 4.0e-13 | 5.9e-8 |
| Fock builds | | 11 | 12 | 13 | 9 | 15 |

- **HI's 2.0e-9 is the core Hamiltonian's**, a few 1e-12 of its largest
  element (`notes/spinor_x2c.md`). Measured before #6171's correction of the
  eigenvectors, when it was 4.1e-9: `tr(D Δh)` was all of it, and the
  two-electron energies differed by 2e-13. Its worst spinors are the core
  virtuals at 854 to 1060 hartree.
- **TlH** is that at a set whose `h` is good to 1e-5 (`notes/spinor_x2c.md`,
  "TlH"). PySCF's `h` is 1.2e-5 off its own time reversal, and its pairs split
  by up to 4.4e-3 in the core virtuals at 6.6e3 to 9.7e3 hartree, where the
  3.1e-3 is too. Here the occupied pairs are within 8.0e-12, the 5.9e-8 a core
  virtual's.

## No Kramers restriction is needed

From a time-reversal-even guess the density stays so: its odd part is at most
3.4e-9 at convergence (HI). A guess with 0.6 of the density in alpha loses the
polarization by itself and reaches the same energy within 4.3e-11, its pairs
within 2.3e-9 (17 to 20 builds). These are closed shells with a wide gap; a
molecule whose HF solution breaks the symmetry would break it here too.

## Numerics

Two choices past `host_scf::rhf`'s, each from a failure:

- **The overlap is scaled to a unit diagonal before its eigenvalue floor**
  (1e-10, `host_scf`'s). The tree does not renormalize a contraction, and the
  2c set's norms are far from 1: HI's S has an eigenvalue of 5.6e-8 that is no
  linear dependence (with the functions normalized `cond(S)` is 1.5e4). The
  canonical orthogonalizer of the bare S put HI's core virtuals 1.7e-6 off
  PySCF, over the bar; scaled, 5.0e-8. The kept space is the same unless a
  direction is dropped.
- **`X† F X` is made exactly Hermitian.** The core is Hermitian to rounding,
  which `X` amplifies into a constant part of the residual: 2.1e-9 for Tl, over
  the default tolerance. With it gone the residual's floor is 5e-12 for Tl and
  2e-12 for I, so 1e-10, the gradient's, is within reach.

In the reference, PySCF's DIIS drops directions under an absolute 1e-14 and
stalls near convergence: 81 cycles for HI, TlH unconverged after 100; with the
residuals scaled by 1e4, 21 and 38.

## I and Tl averaged over the p shell

From the SAD density at 1e-10 in x2c-SVPall-2c, no reference:

| Atom | E | p1/2 | p3/2 | builds | SCF |
|------|---|------|------|--------|-----|
| I | −7113.21895768 | −0.372324 | −0.329551 | 11 | 0.5 s |
| Tl | −20269.64603695 | −0.022994 | 0.007375 | 14 | 9.5 s |

(The p levels are the spinors 49 to 54 and 81 to 86; Tl's hold 1/6 electron
each.)

## Runs

The cloud container, two threads, other jobs beside. `reference/ghf.py` 62 s
to 68 s for the five cases (TlH 44 s and 52 s of it), a rerun byte for byte
the same. The test 27 s to 51 s in debug, nearly all of it HI's fit. TlH, 94
functions and 494 fitting functions: the fit, `h` and the RHF 276 s and
319 s, the 15 builds of the GHF 3.0 s and 6.7 s. `cargo test --locked --test
ghf -- --ignored --nocapture` prints TlH and the two atoms.
