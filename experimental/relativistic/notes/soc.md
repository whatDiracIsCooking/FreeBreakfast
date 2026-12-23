# soc — one-electron spin-orbit matrix elements between CAS states (#5457)

## What was built

`src/soc.rs`, on the host: the `[soc]` step's algebra.

- `active(h_ao, c, nao)`: `Cᵀ h^k C` for the three AO matrices. Core
  orbitals are left out on purpose. A closed shell adds nothing to a rank-1
  spin operator, so only the active block enters.
- `block(h, bra, ket, density)`: the `(2S+1) × (2S'+1)` block
  `⟨I,S,M| H^SO |J,S',M'⟩` of one state pair, from its high-spin density.
  For S' = S the density is `Density::Difference`
  (`spin_rdm::spin_densities(..).difference`). For S' = S − 1 it is
  `Density::Flip` (`spin_rdm::spin_flip_density`). The arguments are
  multiplicities 2S + 1, so a half-integer S needs no special type.
- `matrix(h, multiplicity, density)`: the Hermitian matrix over every
  sublevel. `density(i, j)` is called only for the pairs that need one.
  An S' = S + 1 block is filled as the conjugate transpose of its partner.
  Two singlets, and spins that differ by more than one, give zero.
- `norms(hso, multiplicity)`: `SOC_IJ = √(Σ_{M,M'} |H^SO|²)`.
- `breit_pauli(basis, charges, c)`: the first real input,
  `h^k = (α²/2) (pV×p)_k` from `pvp`.
- `nuclear_charges(molecule, effective)`: the charges for it. They are
  bare, except that an `effective` table of `(Z, Z_eff)` replaces any
  element it lists. No table is shipped.

Every operator triple is the caller's: AMFI (#5459) and the X2C picture
change (#5460) hand their own three real antisymmetric AO matrices to
`active`, then `matrix`.

## The algebra

This is the operator and the sublevel phase of `notes/spin_states.md`.
With `T_{+1} = −T^+/√2`, `T_0 = T^z`, `T_{−1} = T^-/√2`, Wigner–Eckart
gives the element as `⟨S' M'; 1 m | S M⟩ a_m`, with `m = M − M'` and

    a_0  = i Σ h^z R,   a_+1 = −(i/√2) Σ (h^x − i h^y) R,   a_−1 = (i/√2) Σ (h^x + i h^y) R.

The reduced density R is read off the high-spin element:

- `R = ½ difference / ⟨S S; 1 0 | S S⟩` for S' = S;
- `R = −flip / (√2 ⟨S−1 S−1; 1 1 | S S⟩)` for S' = S − 1.

These are `notes/spin_rdm.md`'s relations. They were derived there but not
yet checked. The seeded-random test below checks them, and they needed no
change. The Clebsch–Gordan coefficients come from Racah's formula, for any
S. Two unit tests hold them: six tabulated values (Condon–Shortley phase),
and the orthonormality of the `j1 ⊗ 1` coupling for j1 up to 3, to 1e-14.

The Breit–Pauli factor follows from
`H_SO = (α²/2) Σ_A Z_A (r_A × p)/r_A³ · s = (α²/2) ((∇V) × p) · s`
together with `(∇V) × p = i pV×p`. So `h^k = (α²/2) pV×p_k` fills the
slot's `i Σ_k h^k T^k` with no further sign. This is PySCF's
`int1e_pnucxp` times α²/2, and the generator's `pnucxp` operator is that
product (`notes/spin_states.md`, "The operator slot").

## The checks and the run (the cloud container)

`tests/soc.rs` reads the generator's CI vectors and computes the densities
with `spin_rdm`. It builds the 8 × 8 matrix over singlet0, singlet1,
triplet0 (M = 1, 0, −1) and triplet1 (M = 1, 0, −1), and holds it against
the generator's brute force. That brute force uses Jordan–Wigner operators
in the full Fock space and no Clebsch–Gordan coefficient.

| Check | Bar | Largest |
|-------|-----|---------|
| seeded random `h`: every element, absolute | 1e-12 | 6.7e-16 (formaldehyde) |
| seeded random `h`: SOC_IJ, absolute | 1e-12 | 6.7e-16 (formaldehyde) |
| `active` vs the generator's `Cᵀ h C`, relative | 1e-12 | 5.6e-16 |
| Breit–Pauli AO `h^k` vs `(α²/2) int1e_pnucxp`, relative | 1e-10 | 4.8e-15 (formaldehyde, y) |
| Breit–Pauli 8 × 8 matrix, relative to its largest element | 1e-10 | 3.2e-13 (formaldehyde) |
| Breit–Pauli SOC_IJ, relative to the largest | 1e-10 | 3.6e-13 (formaldehyde) |

A phase error was planted to check that the test can fail: the sign of
`a_−1` was flipped, and both tests failed. The whole test takes 0.34 s
(debug). The generator run with `pnucxp` added takes 2.6 s, and `--check`
takes 2.1 s.

## The couplings (not gated)

The Breit–Pauli one-electron operator with bare charges, CASCI(4,3) in
RHF orbitals, cc-pVDZ. triplet0 is ³(nπ*) (T₁) and triplet1 is ³(ππ*)
(T₂). This is seen from the couplings themselves: S₁ = ¹(nπ*) does not
couple to T₁.

| SOC (cm⁻¹) | formaldehyde | thioformaldehyde | S/O ratio |
|------------|--------------|------------------|-----------|
| (S₀, T₁) | 79.76 | 180.42 | 2.26 |
| (S₁, T₁) | 0.0000 | 0.0000 | — |
| (S₁, T₂) | 70.35 | 184.06 | 2.62 |
| (S₀, T₂) | 0.0000 | 0.0000 | — |
| (T₁, T₂) | 97.04 | 254.32 | 2.62 |

Hartree is converted to cm⁻¹ at 219474.6313702. Both SOC(S₁, T₁) and
SOC(S₀, T₂) vanish below 1e-4 cm⁻¹. The molecules are planar (C₂ᵥ), so
these zeros are exact by symmetry: El-Sayed's rule. ¹(nπ*) and ³(nπ*) share
one spatial configuration, and S₀ and ³(ππ*) share the symmetry A₁, which
no rotation component carries. The random operator of #5450 left 0.05 for
the first, and the real operator removes it.

The sulfur/oxygen ratio is 2.3 to 2.6. That is far below Z⁴ scaling, as it
should be for a valence coupling: the n and π orbitals are only partly on
the heavy atom, and the ratio of the atoms' valence ⟨r⁻³⟩ ζ is what enters.

**Literature.** No published value was verified in this run: the container
has no access to the papers. Expected: the two-electron spin-orbit terms
screen the one-electron operator, so these bare-charge numbers should
exceed the full Breit–Pauli or mean-field couplings by some tens of percent,
more for oxygen than for sulfur. The comparison in the same states is the
AMFI module's (#5459), which feeds its own triple through this same
`matrix`. It is named there as a follow-up, not done here.
