# hessian — the whole matrix, and the harmonic frequencies

`src/hessian.rs`, checked by `tests/hessian.rs` (#6118).

## The matrix

`hessian(&molecule, &thresholds)` captures the frozen choices at the
geometry and forms `H e_y` for each of the `3N` coordinates by
`hessian_vector`, over one `HessianReference`. `Hessian::at(&reference)` is
the same for a reference at hand: choices that no threshold gives, or a
reference whose timings and terms the caller also reads. `ΔE_DIP` and the
SCF energy are left out, as every stage leaves them out.

| Field | What |
|---|---|
| `columns` | `H e_y` one after another, as they came |
| `matrix` | `(H + Hᵀ) / 2`, the Hessian: what `frequencies` takes |
| `asymmetry` | `max` of `H − Hᵀ` over the columns |


## The frequencies

`frequencies(&molecule, &reference, &correlation)` adds the DF-RHF Hessian
(`host_scf`'s `rhf_hessian` at the converged `reference`, its
coupled-perturbed equations at `gradient::Z_TOLERANCE`, 1e-10) to a
correlation energy's and hands the sum to `harmonic(&molecule, &hessian)`,
which any Cartesian Hessian may be given: a caller comparing several
correlation Hessians of one molecule adds the SCF's once.

With M the atoms' masses (`Molecule::masses`, the most abundant isotopes'),
the wavenumbers are the roots of

    Bᵀ M^(−½) H M^(−½) B,

B an orthonormal basis of the complement of the six rigid motions
`√m_A e_k` and `√m_A (e_k × r_A)`, r about the centre of mass. An
eigenvalue λ in hartree/(bohr² Da) is `sign(λ) √(|λ| m_e / Da)` hartree,
times 219474.6 in cm⁻¹. A linear molecule loses one rotation, by
`fb_recipes::harmonic`'s rule: 3N − 5 come back.

**Away from a stationary point** the six are still what is projected. A
translation is a null vector of H anywhere, but a rotation gives

    H (e × r) = e × g,

g the gradient, so H is not zero on the rotations and couples them to the
rest; both parts are dropped. The frequencies then depend on this choice of
projection, and are compared only with those made by the same one: PySCF's
`harmonic_analysis` projects the same space. Both molecules here
are such points: the total has their O–H bonds compressed, and the dimer's
three imaginary frequencies are that compression.

## Decisions

- **The directions run one after another**, each on the whole pool: a
  direction holds its own `(μν|K)^v` and `Γ^v`, and its stages are already
  parallel.
- **The columns are kept beside the matrix.** The forward-over-reverse form
  is not symmetric term by term, so what `asymmetry` measures is every term
  at once; another form of the same matrix (`interchange`) is compared
  before either is symmetrized.
- **The complement's basis, not a projector.** `P H P` would leave six zero
  eigenvalues to pick out among real modes as low as 59 cm⁻¹. B is the null
  space of `Q Qᵀ`, whose eigenvalues are exactly 0 and 1, and nothing is
  picked. `fb_recipes::harmonic`, on the GPU, saves the second eigensolve
  instead.
- **The masses are the table's**, `ISOTOPE_MASSES`, copied from PySCF's
  `COMMON_ISOTOPE_MASSES`. PySCF's `atom_mass_list` without the average gives
  the mass numbers, 1 and 16, which is 15 cm⁻¹ on a stretch: the golden
  passes the table's.

## Results

Host only. The largest element of a difference, hartree/bohr², bar 1e-7:

| | against the canonical golden | asymmetry of the columns |
|---|---|---|
| h2o, zero thresholds | 1.0e-10 (largest element 3.4e-2) | 8.1e-13 |
| h2o_dimer, zero thresholds | 7.7e-10 (3.1e-2) | 9.8e-12 |
| h2o_dimer, defaults | | 9.2e-12 |

The errors are no larger than the golden's own asymmetry, 1.1e-10 and
7.8e-10 (`reference/data/README.md`). h2o's frequencies with the zero-threshold
Hessian are within 1.3e-4 cm⁻¹ of the golden's.

Largest error over the modes against `reference/frequencies.py`,
the correlation Hessian being the canonical golden on both sides, bar
1e-2 cm⁻¹:

| | DF-RHF alone | with the correlation |
|---|---|---|
| h2o, 3 modes | 1.3e-4 | 1.3e-4 |
| h2o_dimer, 12 modes | 1.0e-3 | 1.0e-3 |

A diatomic with a planted spring, along and across the bond, gives
`√(k/μ)` to 1e-12 whatever is across.
