# `ghf_gradient`: the two-component SCF's nuclear gradient (#6179)

`src/ghf_gradient.rs`: `ghf_gradient(molecule, basis, aux, &SpinorDlu, c,
&Fit, &Ghf) -> GhfGradient`, the total gradient of `ghf`'s energy over
`spinor_dlu`'s core Hamiltonian, and its four terms. The bare and the
screened Hamiltonian share the function: the screening depends on no
geometry. `two_electron_gradient(basis, aux, &Fit, density)` is the fitted
`½ Re tr[D (J − K)]`'s alone, at any Hermitian density.

```
dE/dR = Re tr(D ∂h) − Re tr(W ∂S) + Σ Γ_μν,P ∂(μν|P) + Σ Ω_PQ ∂(P|Q) + ∂E_nuc
```

- **`W` is `D F D`**, `rhf_gradient`'s form, not `Ghf`'s `C f ε C†`. At whole
  occupations they are one matrix, but `C` and `ε` come one diagonalization
  after `D`. With `C f ε C†` the overlap term was 5e-11 hartree/bohr off
  `rhf_gradient`'s for formaldehyde, 1.7e-9 of the gradient; with `D F D`
  1e-13.
- **Coulomb** sees the real part of the spin trace `D_aa + D_bb`:
  `rhf_gradient`'s terms at that density.
- **Exchange** is `−½ Σ_PQ (P|Q)⁻¹ Σ_st tr(D_st A_P D_st† A_Q)`. With
  `D_st = X + iY` and the fitting coefficients `C_P`,
  `Γ_P = −Σ_st (X C_P Xᵀ + Y C_P Yᵀ)` and `Ω_PQ = −½ Σ Γ_P C_Q`. The cross
  part of `X` and `Y` is imaginary and cancels against `P ↔ Q`.
- The two `Γ` are added before `contract_gamma`, so the three-centre
  derivatives, nearly all the time of a heavy atom, are met once.
- Fractional occupations are refused, and so are Gaussian nuclei
  (`spinor_dlu_gradient`'s). Open-shell determinants are not refused, and not
  tested.

## The checks and the bars

`tests/ghf_gradient.rs`. Water, H2S and formaldehyde in cc-pVDZ, HBr and HI in
x2c-SVPall-2c with its acCD set, the SCF at 1e-10. Relative to the gradient's
largest element, bare / screened where there are two.

| Check | Bar | formaldehyde | HBr | HI |
|-------|-----|--------------|-----|----|
| vs the difference of `ghf`'s energy | 1e-6 | 4.0e-8 / 3.9e-8 | 1.6e-7 / 1.5e-7 | 3.9e-7 / 5.3e-7 |
| the largest element, hartree/bohr | | 2.96e-2 / 2.96e-2 | 3.76e-3 / 3.80e-3 | 1.94e-3 / 2.05e-3 |
| `Σ g_A` | 1e-8 | 4e-13 | 7e-12 | 4e-11 |
| `Σ R_A × g_A` | 1e-8 | 6e-13 | 3.7e-9 | 3.2e-7, see below |

| Check | Bar | water | formaldehyde | HBr (cc-pVDZ) |
|-------|-----|-------|--------------|-----|
| spin-free core vs `rhf_gradient` with `dlu_gradient` | 1e-9 | 1.1e-12 | 2.1e-12 | 1.0e-11 |

The two-electron part at a seeded random Hermitian density, against
`spinor_jk`'s energy (bar 1e-7): water 2.8e-11, H2S 7.2e-11.

**The difference's step.** HI's largest element is 1.9e-3, so the bar asks
1.9e-9 hartree/bohr of an energy of 7114 hartree. At one fit, the converged
energy scatters over 8e-11 hartree with the guess (HBr's over 2e-11), and at
the usual 1e-3 bohr that alone would be 1e-7. The seven-point stencil at 0.04
bohr serves formaldehyde and HBr, but multiplies the scatter by up to 46: HI's
bare case passed at 3.1e-7 and its screened one failed at 1.09e-6, on the same
fits. HI has the nine-point stencil at 0.12 bohr, a factor of 17, and a
truncation of some 5e-10. A diatomic's heavy atom is not moved: its
differences are H's, reversed, as the energy depends on the difference of the
positions only.

## HI's rotation sum

Relative to its largest element, HI's rotation sum misses 1e-8: it is 6.2e-10
hartree. The test holds it to 1e-8 hartree. The gradient is not what is off:

- It is the same at every SCF tolerance from 1e-9 to 3e-12.
- It is the Hamiltonian's. An atom's `X` and `R` commute with rotations, so
  between two shells of one l they are `a + b L·σ`. `spinor_dlu` solves the
  atom as one matrix, and rounding breaks that form: by 2.6e-7 in `X` and
  6.8e-7 in `R` for I, 2.4e-9 and 3.5e-8 for Br (absolute, largest elements
  29 and 4.7 for I). The energy then depends on the orientation of the
  molecule, and the gradient reports it.
- With the heavy atom's `X` and `R` projected onto that form (by hand, not in
  the tree) the sum is 2.2e-14 for HI and 2.8e-14 for HBr, from 6.2e-10 and
  1.4e-11. HI's energy moves by 5e-10 hartree and its gradient by up to
  2.3e-10 hartree/bohr.

Solving the atom per κ, as `atomic` does per l, would give the form exactly.

## Bond lengths by the gradient

`dE/dr` along the bond at three distances, each the last ones' prediction of
its zero, then the zero of the parabola through them. x2c-SVPall-2c, point
nuclei, Hartree-Fock.

| Molecule | Hamiltonian | r_e (bohr) | r_e (Å) | k (hartree/bohr²) |
|----------|-------------|-----|-----|-----|
| HI | bare | 3.0290 | 1.6029 | 0.2251 |
| HI | screened | 3.0284 | 1.6025 | 0.2255 |
| TlH | bare | 3.5159 | 1.8605 | 0.0818 |
| TlH | screened | 3.5203 | 1.8629 | 0.0817 |

TlH's points are 3.534166, 3.527696 and 3.517938 bohr. Its bond is soft, so
an error of 1e-5 hartree/bohr is 1e-4 bohr. The slope integrated between the
points gives the energy differences to 1.3e-8 hartree, the trapezoid's own
error (1.2e-8).

The three-point energy fit beside these is #6178's (`notes/spinor_heavy.md`).

## Runs

The cloud container, debug, `RAYON_NUM_THREADS=2`. The default cases take 170
s to 483 s by what runs beside; HBr's and formaldehyde's differences are
nearly all of it. HI's case is ignored, 25 fits of 40 s to 77 s: 27 minutes
beside other jobs. One gradient: formaldehyde 0.4 s, HBr 16 s to 18 s, HI 60
s; TlH 10 to 17 minutes, and 6 to 8 for its fit, so its bond length takes
about two hours. No reference data: every check is an identity or a
difference. `cargo test --locked --test ghf_gradient -- --ignored --nocapture`
prints HI and the bond lengths.
