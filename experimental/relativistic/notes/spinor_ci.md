# `spinor_ci`: a small configuration interaction over spinors (#6173)

`src/spinor_ci.rs`, in two steps:

- `active_space(&Fit, h, E_nuc, core_spinors, active) -> ActiveSpace`: the
  core's energy, its Fock matrix over the `m` active spinors (`spinor_jk`),
  and `(pq|rs) = Σ_R b_R,pq b_R,rs` from `Fit::coefficients()`.
- `spinor_ci(&ActiveSpace, electrons) -> Result<SpinorCi>`: every
  determinant, the dense Hermitian Hamiltonian by Slater's and Condon's
  rules, all its total energies and vectors. `SpinorCi::levels(tolerance)`
  groups the energies into degenerate sets.

A two-component matrix is `2n × 2n` column-major, alpha functions then beta;
a set of spinors is its columns, `2n` rows each, orthonormal in the overlap,
as an SCF's coefficients are. Any electron count from 0 to `m` runs, `m` up
to 12: five in six for a halogen, one in six for Tl's 6p, one in two for
Au's 6s.

The energies are of states, where `ghf`'s at fractional occupations is of an
averaged density. The orbitals are the caller's and are not optimized for any
state. The tolerance of `levels` is the orbitals', not the
diagonalization's: the reference's GHF, stopped at a gradient of 1e-6, breaks
the Kramers pairs of its odd-electron levels by up to 2.0e-7 hartree.

## The checks

HBr in cc-pVDZ (cc-pVDZ-JKFIT), 32 core spinors and 6 active, π⁴σ*⁰, from
PySCF's GHF over its two-component X2C core Hamiltonian, and a seeded
unitary of the six (`reference/spinor_ci.py`). The reference builds the
64 × 64 Fock-space Hamiltonian from Jordan-Wigner matrices; PySCF's
`fci_dhf_slow` agrees with it to 1e-10, asserted there, and its two active
sets agree to 8.0e-15 hartree.

| Check, hartree | Bar | Largest |
|----------------|-----|---------|
| 4 electrons in 6, the GHF's spinors and the rotated ones | 1e-10 | 8.6e-12 |
| the same, 0 to 6 electrons | 1e-10 | 8.6e-12 |
| 5 in 6 against `E(6)` less the filled set's Fock eigenvalues | 1e-10 | 4.5e-13 |
| spin-free: `spin_states`' 6 singlets and 3 triplets, each triplet 3 times | 1e-10 | 8.2e-12 |
| one electron's vectors against the core Fock matrix | 1e-12 | 1.8e-13 |

The first, second and fourth are nearly all the core's energy, 7.3e-12 of
2.6e3 hartree (the 0-electron level), common to every level. The spin-free
reference is `spin_states.lowest`'s solver over the fitted integrals: the
energies committed with `spin_states` are over the exact ones.

## Runs

The cloud container. `reference/spinor_ci.py` 1.9 s, a rerun byte for byte
the same. The test 0.3 s in debug on two threads.
