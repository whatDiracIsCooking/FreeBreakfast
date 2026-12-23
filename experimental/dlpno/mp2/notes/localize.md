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
  test does not need). Not converging within `max_sweeps` is an
  `Error::numerical`.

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
The sweeps converge quadratically at the end, so the run lands far below:

| Molecule | n | Sweeps | Boys `Σ\|R_i − O\|²`, bohr² | max `\|Q_ij\|` | `\|UᵀU − 1\|` | `\|C_locᵀSC_loc − 1\|` | projector | Fock |
|---|---|---|---|---|---|---|---|---|
| `h2o` | 4 | 16 | 2.5398102543 | 3.3e-11 | 1.1e-15 | 2.2e-15 | 7.8e-16 | 5.9e-15 |
| `h2o_dimer` | 8 | 21 | 65.4566958681 | 5.2e-12 | 1.3e-15 | 1.4e-14 | 1.0e-15 | 1.6e-14 |
| `butane` | 13 | 11 | 143.7703556292 | 6.4e-12 | 1.7e-15 | 5.6e-15 | 1.3e-15 | 7.3e-15 |

(`cargo test --test localize -- --nocapture`; "Fock" is `max |F −
C_locᵀ S C ε Cᵀ S C_loc|`, the canonical Fock in the LMOs.)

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
