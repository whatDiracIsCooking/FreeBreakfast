# state_interaction — the spin-orbit states over every sublevel (#5648)

`src/state_interaction.rs` builds `H = diag(E_I) + H^SO` over every
sublevel `|I, M_S⟩` of a set of spin-free states, from their spin-free
energies `E_I` and multiplicities and an `H^SO` over the sublevels
(`soc::matrix`'s, by Wigner–Eckart from `spin_rdm`'s high-spin
densities), and diagonalizes it with `linalg::eigh_hermitian`:

- `StateInteraction::new(energies, multiplicities, hso)`: the states in
  any multiplicities, mixed, doublets included; `hso` column-major in
  `soc::matrix`'s order (state order, each state's `M` from `S` down).
- `.levels()`: the eigenvalues, ascending, total (hartree).
- `.vectors()`: column-major `dim × dim`, column `k` for level `k`.
- `.weights()`: column-major `states × dim`, `Σ_M |U[(I,M), k]|²`, the
  level's composition over the spin-free multiplets.
- `p_splitting(levels)`: an atom's `E(²P½) − E(²P3/2)` from its six
  levels, the mean of the upper two less the mean of the lower four.

**Rounding.** The totals reach 6900 hartree (I), where one ulp is 9.1e-13.
The matrix diagonalized is `H − E_min`, `E_min` the lowest spin-free
energy, which is added back to each level. One molecule's energies lie
within a factor two of each other, so each `E_I − E_min` is exact
(Sterbenz) and, with `H^SO = 0`, the levels are the energies bit for bit
(checked).

**The doublets.** `soc`'s Wigner–Eckart path (#5457) was already written
for any S on doubled arguments (Racah's formula, `bra = ket = 2` takes the
`Difference` branch with `⟨½ ½; 1 0 | ½ ½⟩ = 1/√3`): the atoms' doublet
matrices match the brute force with no code change. `src/soc.rs`'s doc
now says so and names this test as the one that holds S = ½.

## The check (`tests/state_interaction.rs`)

Every case #5639 wrote a sublevel matrix for (formaldehyde,
thioformaldehyde, and the ten Br, I, HBr, HI stems), under both of its
operators (`random`, the seeded random active triple; `pnucxp`, the
one-electron Breit–Pauli one), each from the generator's committed
`<case>_<op>_h{x,y,z}_active`. The AO-to-active transform and pVp are
`tests/soc.rs`'s and `tests/pvp.rs`'s checks, not repeated here.

| Check | Bar | Largest |
|-------|-----|---------|
| `diag(E_I) + soc::matrix` vs `<case>_<op>_so_matrix`, every element, absolute | 1e-10 | 3.5e-13 |
| levels vs `<case>_<op>_so_levels`, absolute | 1e-10 | 9.1e-13 |
| Kramers: Br, I, each level pair | 1e-12 | 0 |
| `hso = 0`: levels = the energies, each 2S + 1 times | exact | exact |
| each level's weights sum to one | 1e-12 | (passed) |

The matrix is compared element by element: both sides take the sublevels
in the generator's Condon–Shortley phase (`notes/spin_states.md`,
"Sublevels"), so no phase matrix is left between them. The bar analysis:
`soc`'s 1e-12 an element times the dimension (≤ 9) is 9e-12, and the
eigenproblem's rounding is a few ε times the shifted matrix's norm
(≤ 4 hartree under `random`), ~1e-15, plus the ulp of the total, 9.1e-13
at I. The largest seen are those: 3.5e-13 is the carbonyls' `random`
matrix (ε of the O(1) couplings at 114 hartree diagonals), 9.1e-13 is
one ulp of HI's total. Kramers' 0: the two members of a pair are
degenerate to ~1e-17 in the shifted problem and round to the same total.

Time: the test file runs in 0.03 s in debug (bar 10 s).

## The levels under `pnucxp` (one-electron Breit–Pauli, bare charges)

Sizes, not a bar. Every Hamiltonian is nonrelativistic in
nonrelativistic orbitals, and the operator is the bare one-electron one,
with no two-electron (screening) part and no picture change.

**The atoms' ²P splitting**, `E(²P½) − E(²P3/2)` (cm⁻¹), ²P3/2 lower
(inverted p⁵), the same as `notes/spin_states.md`'s `3ζ/2` to the print:

| Atom, set | splitting (cm⁻¹) | experiment |
|-----------|------------------|------------|
| Br, cc-pVDZ contracted | 3535.32 | 3685 |
| Br, cc-pVDZ uncontracted | 3552.77 | 3685 |
| Br, x2c-SVPall contracted | 4289.52 | 3685 |
| Br, x2c-SVPall uncontracted | 3560.58 | 3685 |
| I, x2c-SVPall contracted | 10821.98 | 7603 |
| I, x2c-SVPall uncontracted | 6736.68 | 7603 |

x2c-SVPall's contracted sets are fit to a relativistic atom and distort a
nonrelativistic valence p (`notes/spin_states.md`); the uncontracted sets
are the ones to read.

**Formaldehyde and thioformaldehyde** (cc-pVDZ, CASCI(4,3), the four
states `singlet0, singlet1, triplet0, triplet1`), levels above the lowest
(cm⁻¹):

| Case | levels − lowest (cm⁻¹) |
|------|------------------------|
| formaldehyde | 0, 38004.2, 38004.2, 38004.7, 42337.4, 50311.3, 50311.3, 50311.5 |
| thioformaldehyde | 0, 19281.5, 19281.5, 19287.0, 21617.5, 27802.7, 27802.7, 27804.4 |

Each triplet's zero-field splitting, its three levels (those with the
most weight on it, ≥ 0.999) above the lowest of them (cm⁻¹). The
one-electron operator has no first-order element inside a triplet of
real orbitals; the splitting is second order, through the other states:

| Case, triplet | sublevels (cm⁻¹) |
|---------------|------------------|
| formaldehyde `triplet0` (³A″, n→π*) | 0, 0.0000, 0.5500 |
| formaldehyde `triplet1` | 0, 0.0000, 0.2382 |
| thioformaldehyde `triplet0` (³A″, n→π*) | 0, 0.0000, 5.4847 |
| thioformaldehyde `triplet1` | 0, 0.0000, 1.6836 |

(The two lower sublevels agree to the print. Spin–spin coupling is left
out: this is the spin–orbit part alone, in a four-state space.)

**HBr and HI**, the ³Π multiplet and ¹Π: nine levels above the X¹Σ⁺
lowest (cm⁻¹), with each level's total weight on the two ³Π states:

| Case | levels − lowest (cm⁻¹) |
|------|------------------------|
| `hbr_contracted` | 0, 56751.9 ×2, 57692.3 ×2, 59094.2, 59117.8, 63867.1 ×2 |
| `hbr_uncontracted` | 0, 56832.1 ×2, 57776.0 ×2, 59188.7, 59213.4, 63934.5 ×2 |
| `hbr_x2c-svpall_contracted` | 0, 57853.8 ×2, 58955.1 ×2, 60696.5, 60732.9, 65588.8 ×2 |
| `hbr_x2c-svpall_uncontracted` | 0, 57157.4 ×2, 58105.0 ×2, 59520.9, 59548.1, 64303.6 ×2 |
| `hi_x2c-svpall_contracted` | 0, 47111.1 ×2, 49454.0 ×2, 54308.6, 54577.7, 61022.3 ×2 |
| `hi_x2c-svpall_uncontracted` | 0, 43584.3 ×2, 45194.2 ×2, 48088.7, 48222.8, 53734.0 ×2 |

The Hund's-case-(c) pattern: ³Π₂ (×2, weight 1.0000 on ³Π), ³Π₁ (×2,
³Π weight 0.96 in HBr, 0.92 in HI uncontracted: it mixes with ¹Π₁),
³Π₀⁻ and ³Π₀⁺ (the 0⁺ mixing slightly with X¹Σ⁺), and ¹Π₁ (×2, carrying
the rest of ³Π₁'s weight). The ³Π spread Ω = 2 to the 0⁺ level: HBr
2366 cm⁻¹ (cc-pVDZ contracted), 2391 (x2c-SVPall uncontracted); HI
4638.5 (uncontracted). No experiment is quoted for these: they are vertical
CASCI(4,3) states at the reference geometry.
