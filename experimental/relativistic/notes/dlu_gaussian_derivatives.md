# dlu_gaussian_derivatives — the DLU gradient and Hessian with Gaussian nuclei (#6175)

## Does anyone need this?

Not for a geometry or a force constant, for elements through I. On HBr and
HI (x2c-SVPall, DLU DF-RHF, each nuclear model at its own converged
density):

| | HBr | HI |
|---|---|---|
| `E`, Gaussian − point (hartree) | +1.609e-2 | +1.784e-1 |
| `dE/dR`, Gaussian − point (hartree/bohr) | +1.15e-6 | +2.96e-6 |
| force constant `d²E/dR²` (hartree/bohr²) | 0.28414 | 0.21952 |
| its change, Gaussian − point | −8.3e-7 (−2.9e-6 relative) | −9.2e-7 (−4.2e-6 relative) |
| so the bond length changes by, `−Δg/k` | −4.0e-6 bohr | −1.35e-5 bohr |
| and the harmonic wavenumber by | −0.004 of 2747 cm⁻¹ | −0.005 of 2409 cm⁻¹ |

The energy's change is large and nearly all the atom's own: it does not
depend on where the other atom is. The gradient's is below a ~1e-5
hartree/bohr tolerance, and on HI it is the size of what the DLU itself
costs the gradient there (3.3e-6, `notes/heavy.md`).

**A port that has the Gaussian Hamiltonian still does not need these
integrals.** Nearly all of the change above comes through the density. At a
held density (PySCF's X2C one) the core Hamiltonian's derivatives barely
move, and putting the *point* charges' V and `p·Vp` derivatives under the
Gaussian Hamiltonian's `X` and `R` costs no more:

| At a held `D`, along the bond | HBr | HI |
|---|---|---|
| `Σ D ∂h`, Gaussian − point | +7.8e-9 | +7.2e-9 |
| the same, point integrals' error | −8.7e-9 | −1.0e-8 |
| `Σ D ∂²h`, Gaussian − point | −5.3e-8 | +3.7e-8 |
| the same, point integrals' error | +5.8e-8 | −5.0e-8 |

(of 13.5 and 15.7 hartree/bohr, −5.1 and −4.9 hartree/bohr²). So the finite
nucleus belongs in the forward Hamiltonian, where a total or a core orbital
energy wants it, and the point charges' derivative kernels may stay: the
gradient is then wrong by about 1e-8 hartree/bohr. The exact ones cost a
port one exponent and one factor per nucleus (`pvp_gradient`'s
`coulomb_exponent`), if it wants a gradient consistent to rounding.

Not measured: anything heavier than I (`gaussian_nucleus::mass_number`
carries no Tl or Au), where the effect will be larger; a density other than
closed-shell RHF's; a property at the nucleus, which is another question.

## The nuclei's own repulsion: keep the point formula

Two normalized Gaussian charges repel by `Z_A Z_B erf(sqrt(μ) R) / R`,
`μ = ζ_A ζ_B / (ζ_A + ζ_B)`: the points' value but for a relative
`erfc(sqrt(μ) R)`. At the bond that is **10^(−6.77e8)** in HBr (R 2.673
bohr) and **10^(−6.81e8)** in HI (3.041 bohr): an exponent of hundreds of
millions, not a small number. It reaches a double's rounding only where
`sqrt(μ) R` is under about 5.9, R under 4.0e-4 (HBr) and 4.5e-4 bohr (HI). The
energy, the gradient and the Hessian of the point repulsion are exact for
any molecule. `nuclear_repulsion_energy` here gives the points' value to
within the test's 1e-15.

## What was built

- **One entry each.** `DluParts` has a new field,
  `nuclei: Option<Vec<GaussianCharge>>`, `None` from `dlu_parts` and the
  charges from `dlu_parts_gaussian`. `dlu_gradient` and `dlu_hessian` read
  it; their formulas and signatures are as they were, with V's and
  `W = p·Vp`'s derivatives from `gaussian_nucleus_gradient` and
  `gaussian_nucleus_hessian` when it is set. An atom's `X` and `R` are its
  own atom's with its ζ fixed, so they still do not move.
- `src/dlu_gaussian_derivatives.rs`: that choice (`nuclear_gradient`,
  `nuclear_hessian`, `pub(crate)`), and the two classical functions,
  `nuclear_repulsion_energy(nuclei)` and `log10_repulsion_change(a, b)`.
- `dlu::dlu_parts_charges(.., nuclei)`: `dlu_parts_gaussian` at the
  caller's widths, for the point limit.

**The point path is bitwise the same.** `h`, `dlu_gradient` and
`dlu_hessian` at a seeded random `D`, on water and H2S (cc-pVDZ) and HBr and
HI (x2c-SVPall), written out before and after the change: 191 952 bytes,
identical, on one rayon thread. On two threads `dlu_hessian`'s last bits
change from run to run, before this change too:
`experimental/one_electron_hessians` sums its tasks by rayon's
`fold`/`reduce`, in the order the work was stolen (up to 2.8e-14 absolute on
HI). `h` and the gradient were identical on two threads as well.

## The bars and the errors

`tests/dlu_gaussian_derivatives.rs`, HBr and HI in contracted x2c-SVPall,
seeded random symmetric `D` in `[−1, 1)`, relative to the largest element:

| Check | Bar | HBr | HI |
|-------|-----|-----|----|
| gradient vs the central difference of `Σ D ⊙ h` | 1e-7 | 1.4e-10 | 1.1e-10 |
| Hessian vs the central difference of the gradient | 1e-6 | 1.1e-12 | 1.0e-12 |
| gradient at ζ × 1e12 vs the point one | 1e-10 | 2.9e-14 | 4.3e-14 |
| Hessian at ζ × 1e12 vs the point one | 1e-10 | 3.3e-12 | 2.0e-12 |
| `H = Hᵀ` | 1e-10 | 0 | 0 |
| `Σ_A g_A = 0` | 1e-9 | 6.3e-17 | 1.9e-16 |
| `Σ_B H_AB = 0` | 1e-9 | 0 | 0 |
| `erf(sqrt(μ) R) / R` vs I's s functions in a wide charge | 1e-14 | | 1.7e-16 |

Both sides of each difference build their own `dlu_parts_gaussian`, step
1e-3 bohr, one Richardson level. Point integrals in the Gaussian ones'
place would be off by 1.9e-7 and 1.2e-7 (gradient), 6.5e-8 and 8.2e-8
(Hessian) at these `D`: the gradient's bar sees the model by itself, the
Hessian's bar would not, and the error seen, 1e-12, does.

The point limit is the whole path's, the atoms' X2C at ζ × 1e12 included.
`pvp_hessian`'s cancellation on tight one-atom pairs, and
`potential_hessian`'s (`notes/gaussian_nucleus_hessian.md`, 7.4e-9 on HI
uncontracted at a random matrix), do not show here: the weights are
`G = R P D Pᵀ Rᵀ` of a contracted `D`, and `W`'s carry `1/4c²`.

**The effect's own errors.** `dE/dR` is `rhf_gradient`'s terms with
`dlu_gradient` in place of its T and V, the SCF at a 1e-10 commutator;
`d²E/dR²` its central difference at 0.02 and 0.04 bohr, one Richardson level.
The same difference of the energies gives `Δ(dE/dR)` as +1.145e-6 and
+2.962e-6, against +1.146e-6 and +2.963e-6.

## Runs

On the cloud container (4 cores shared with sibling agents), 2 threads:
`cargo test --locked --test dlu_gaussian_derivatives`, 4 to 5 s for the four
tests that run. The fifth, `the_effect_on_the_bond` (the first table above:
20 SCFs and gradients over the acCD fitting set), is ignored by default and
took 462 s and, on a busier machine, 814 s:

```
cargo test --locked --test dlu_gaussian_derivatives effect_on -- --ignored --nocapture
```

No Python: the held density is `reference/heavy.py`'s, committed.
