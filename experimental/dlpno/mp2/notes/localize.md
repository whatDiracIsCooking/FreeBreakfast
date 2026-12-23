# localize — Foster–Boys LMOs of the valence occupied orbitals

`src/localize.rs` (#5525), checked by `tests/localize.rs`. The digest's
"The spaces" and "The pipeline", step 1 (`../../README.md`), is the method;
this is what the module decided.

## The surface

- `charge_center(molecule)`: `Σ_A Z_A R_A / Σ_A Z_A`, bohr, the origin.
- `dipole_integrals(basis, origin)`: `fb_integrals_host::r_moment`'s
  `moment_into` at order 1, three column-major `nao × nao` matrices x, y, z.
- `localize(dipoles, nao, c_occ, energies, origin, &Options)`: `c_occ` is the
  valence block alone (`Golden::valence()`), so the frozen core is never
  mixed in; `energies` its canonical ε. Returns `Localized`: `unitary` (U),
  `coefficients` (`C_loc = C_occ U`), `centroids` (`⟨i|r|i⟩`, absolute: the
  origin added back, so a later step's distances need no origin), `fock`
  (`Uᵀ diag(ε) U`, symmetrized), the `origin` and the `sweeps` taken;
  `functional()` is `Σ_i |R_i − O|²`.
- `Options { tolerance: 1e-10, max_sweeps: 1000, start: Start::Canonical }`
  by default; `Start::Random(seed)` is the Löwdin orthonormalization
  `A (AᵀA)^{-1/2}` of an `n × n` matrix of uniform draws in `[-1, 1)` from
  an `XorShiftRng`: orthogonal and seeded (not Haar-distributed, which the
  test does not need); `Start::Given(&u)` is the caller's own orthogonal
  matrix (a `debug_requires`, to 1e-10). Not converging within `max_sweeps`
  is an `Error::numerical`.
- `localize_from_fock(dipoles, nao, c_occ, f_ao, origin, &Options)` (#5750):
  the same sweeps, and `fock` as `C_locᵀ F_ao C_loc`, symmetrized, so the
  orbitals need not be canonical. Nor need they be orthonormal: the
  functional is maximized over `C_loc = C_occ U`, U orthogonal, whatever
  `C_occ` is, which lets a finite difference move every argument alone.
  With `F_ao = S C ε Cᵀ S` it gives `localize`'s U, LMOs and centroids to
  the bit and its `F_ij` to 6.4e-15, 1.7e-14 and 1.0e-14 of the largest
  element on `h2o`, `h2o_dimer` and `butane` (bar 1e-12).

The functional depends on the origin only by a constant over a fixed span
(`Σ_i R_i` is the trace of the dipole in the occupied space), so the origin
changes no LMO; the centre of charge is the issue's choice.

## The sweep

The dipoles are carried to the start orbitals once (`D^x = Cᵀ M^x C`) and
then rotated in place, rows and columns i and j, with U's columns. For a
pair (i, j) rotated by θ, `i' = cos θ i + sin θ j`, `j' = −sin θ i +
cos θ j`, the functional is

`L(θ) = const + P cos 4θ + Q sin 4θ`,

`P = Σ_x [¼ (D^x_ii − D^x_jj)² − (D^x_ij)²]`,
`Q = Σ_x D^x_ij (D^x_ii − D^x_jj)`,

so its maximum is at `θ = ¼ atan2(Q, P)`, in `(−π/4, π/4]`. Each pair is
rotated at that angle in every sweep (i < j, column order); a sweep whose
largest `|θ|` is below `tolerance` ends the run. A pair at a saddle
(`Q = 0`, `P < 0`, as the canonical orbitals of a symmetric molecule can be)
takes `θ = π/4`, so the canonical start is not stuck there. The centroids
are recomputed from `C_loc` and the AO dipoles at the end, not read off the
rotated `D`.

## Stationarity

`Q_ij` is the Boys gradient of the issue. Near the maximum `θ ≈ Q / (4P)`
and `P ≤ ¼ Σ_x (D^x_ii − D^x_jj)² = ¼ |R_i − R_j|²`, so after a sweep
whose angles are all below τ

`|Q_ij| ≲ 4 P |θ| ≤ |R_i − R_j|² τ`.

The factor is the squared centroid separation: at most 2.4, 39.7 and 88.4 bohr²
on water, the dimer and butane (PySCF's LMOs, the same maximum), so τ =
1e-10 gives under 1e-8, the issue's bar.
The run lands below it:

| Molecule | n | Sweeps | Boys `Σ\|R_i − O\|²`, bohr² | max `\|Q_ij\|` | `\|UᵀU − 1\|` | `\|C_locᵀSC_loc − 1\|` | projector | Fock |
|---|---|---|---|---|---|---|---|---|
| `h2o` | 4 | 16 | 2.5398102543 | 3.3e-11 | 1.1e-15 | 2.2e-15 | 7.8e-16 | 5.9e-15 |
| `h2o_dimer` | 8 | 21 | 65.4566958681 | 5.2e-12 | 1.3e-15 | 1.4e-14 | 1.0e-15 | 1.6e-14 |
| `butane` | 13 | 11 | 143.7703556292 | 6.4e-12 | 1.7e-15 | 5.6e-15 | 1.3e-15 | 7.3e-15 |

(`cargo test --test localize -- --nocapture`; "Fock" is `max |F −
C_locᵀ S C ε Cᵀ S C_loc|`, the canonical Fock in the LMOs.)

## A tighter tolerance (#5750)

`Options::tolerance` goes to 1e-12 and below: the angle is a ratio of two
quantities of the pair's own dipoles, so its rounding floor is that of
`Q / 4P`, and 1e-15 still converges on all three. At 1e-12, from three
starts: the canonical orbitals; the LMOs turned by 1e-3 rad in every
plane; and the LMOs' own U over a C whose every element has moved by up to
1e-4, so not orthonormal.

| Molecule | Sweeps | max `\|Q_ij\|` | turned start: max `\|ΔC_loc\|` | moved C: max `\|ΔC_loc\|` |
|---|---|---|---|---|
| `h2o` | 20 / 18 / 16 | 1.5e-13 / 1.0e-13 / 2.7e-13 | 4.9e-14 | 2.6e-4 |
| `h2o_dimer` | 24 / 17 / 18 | 1.1e-13 / 1.1e-13 / 7.3e-14 | 3.8e-13 | 6.3e-4 |
| `butane` | 13 / 9 / 9 | 1.6e-14 / 1.8e-13 / 2.1e-14 | 2.8e-14 | 3.3e-4 |

Convergence is linear, not quadratic: a start 1e-3 from the maximum still
takes 16 to 18 sweeps on the waters. A start beside a maximum turns by
small angles only, so it comes back to the same LMOs in the same order and
with the same signs, which is what a frozen map needs of a displaced
geometry.

## Two starts on butane

From the canonical start and the seeds 5525 and 105 butane's functional is
143.770355629250, 143.770355629250 and 143.770355629251: 5.7e-15 relative
between the two seeds, against the 1e-8 bar.

## PySCF's `lo.Boys` (not gated)

Over the same orbitals (the goldens' C carried to PySCF by
`common.py`'s `coefficients_from_tree`), the functional evaluated about the
same origin with `int1e_r`, `conv_tol = 1e-12`:

| Molecule | this module | `lo.Boys`, default (atomic) start | `lo.Boys`, canonical start | `lo.Boys`, five `ortho_group` starts |
|---|---|---|---|---|
| `h2o` | 2.5398102543 | 1.1576990216 | 1.1576990216 | 2.5398102543 (all five) |
| `h2o_dimer` | 65.4566958681 | 64.2104096358 | 63.0950478916 | 65.4566958681 (all five) |
| `butane` | 143.7703556292 | 133.6446359991 | 143.7703556292 | 143.7703556293 (four), 138.5303923234 (one) |

From random starts PySCF reaches this module's value to the printed 1e-10
on all three. Its default start, and on the waters its canonical one,
stop at lower stationary points: the canonical orbitals of a symmetric
molecule are a saddle of the functional, and PySCF's second-order solver
does not leave it, where a Jacobi pair at a saddle takes the full π/4
rotation. One of PySCF's random starts on butane also stopped lower
(138.53), so "unique up to permutation" holds of the maximum, not of every
stationary point; this module's two seeded starts both reach the maximum.
The script is a scratch check, not a generator: no golden is written.
