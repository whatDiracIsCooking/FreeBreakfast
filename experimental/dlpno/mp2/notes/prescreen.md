# prescreen — the dipole pair estimate, its collinear bound, the pair list

`src/prescreen.rs` (#5532), checked by `tests/prescreen.rs`; the golden is
`reference/prescreen.py`'s. Paper I, "Electron pair prescreening", in the
digest's words (`../../README.md`, step 4 of "The pipeline").

## The surface

- `Lmos { coefficients, centroids, fock }`: the LMOs as plain arrays
  (`nao × n`, `R_i`, `F_ii`), borrowed.
- `orbitals(lmos, dipole, paos, doi, natoms, thresholds) -> Vec<Orbital>`:
  each LMO's prescreening domain, `L(i→μ̃)` at `t_cut_do_pre` from the
  `DOI(i, μ̃)` matrix (`nao × n`, column i the orbital's) closed under
  atoms (`SparseMap::from_dense(..).contract(paos.atoms, natoms)`), its
  quasi-canonical non-redundant PAOs from `Paos::domain` at `s_cut`, and
  the transition dipoles `d_iμ̃ = Lᵢᵀ M P̃_D T` from the AO dipole matrices
  `moment_into(basis, origin, 1, ..)` writes. The origin does not matter:
  every PAO is orthogonal to every occupied orbital.
- `Orbital { centroid, fock, dipoles, energies }`: all the estimate reads,
  public, so the seeded tests build one directly.
- `dipole_energy(i, j)` (Eq. 17) and `collinear_bound(i, j)`, both
  negative or zero, hartree.
- `pair_list(orbitals, doi_ij, thresholds) -> PairList { map, delta_e_dip }`.

## Decisions

- **Both orderings counted.** `ε^DIP_ij`'s prefactor `−4` is the
  semicanonical closed-shell pair energy `Σ_ab K(2T − Tᵀ)` with the exchange
  term `(ib|ja)` (zero for distant orbitals) dropped, summed over `ij` and
  `ji`; so `ΔE_DIP` is the sum over the dropped pairs `i < j`, and the
  golden writes each intermolecular pair the same way (`2 Σ K(2T − Tᵀ)`).
- **The bound rule keeps at equality**: a pair is kept when `|bound| ≥
  t_cut_pre`, dropped when below. The issue's "exceeds" and this differ only
  at equality, and this way `Thresholds::zero()` keeps every pair, an
  orbital with no dipoles among them, and `ΔE_DIP = 0`. The DOI rule is
  strict, `DOI(i, j) > t_cut_do_ij`, as every map's `from_dense` is.
- **Coincident centroids** have no estimate (`R = 0`): `dipole_energy` and
  `collinear_bound` require distinct centroids (a `debug_requires`), and
  `pair_list` keeps such a pair.
- **Sequential, dense per pair.** Each pair's sum is `k_i × k_j` terms; at
  octane's 33 LMOs (528 pairs) and domains of about 100 PAOs that is about
  5e6 terms, milliseconds, so no rayon and no factorization.
- **The test's DOIs are planted.** `doi` (#5527) is not merged; the golden
  test asks for full domains (`t_cut_do_pre = 0`), which a `DOI(i, μ̃)`
  of ones gives exactly.

## The golden

`reference/prescreen.py`, for `h2o_dimer_30` and `h2o_dimer_60`: PySCF's
Boys LMOs of the valence orbitals of the committed SCF (conv_tol 1e-12),
their centroids and `F_ii`, and each of the 16 intermolecular pairs'
semicanonical MP2 energy in the full canonical virtual space over dense DF
integrals. The 30/60 bohr ratio of the sum is 66, the dispersion's R⁻⁶
(64). `--check` regenerates bitwise on this box.

## The checks

| Check | Bar | Seen |
|---|---|---|
| Eq. 17 against the brute force through `(iμ̃|jν̃)`, 400 seeded pairs | 1e-12 relative | 1.2e-15 |
| `|bound| ≥ |ε^DIP|`, the same pairs | exact | holds; largest ratio 0.475 |
| collinear dipoles reach the bound | 1e-14 relative | holds |
| `ΔE_DIP` vs the golden, 30 bohr | < 25% | 0.95% |
| the error's fall, 30 → 60 bohr | ≥ 1.7 | 2.08 |
| a planted `DOI(i, j)` keeps a dropped pair, `ΔE_DIP` loses exactly its ε | rounding | holds |
| every pair of a seeded set by its rule (15 by DOI, 10 by bound, 20 dropped) | exact | holds |
| zero thresholds: every pair, `ΔE_DIP = 0` | exact | holds |

The 30-bohr error is far under the bar (the issue: report it, do not
tighten). The fall is 2.08 against the multipole argument's 2: the first
neglected term, dipole–quadrupole, is one power of 1/R down.
