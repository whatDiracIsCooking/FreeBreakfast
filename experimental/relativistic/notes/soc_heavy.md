# soc_heavy — the heavy-atom spin-orbit table (#5652)

The measurement milestone 103 named and could not make (README, "What
was not done"): AMFI's screening through `soc` for Br and HBr, and whether
Boettger's Br 4p factor screens too much or too little. No new module:
`tests/soc_heavy.rs` builds every operator and runs it through
`soc::matrix` and `state_interaction` in #5639's states;
`reference/soc_heavy.py` writes the AMFI references and the full
molecular mean field of HBr and HI, to size the one-centre approximation.

## The cases and the operators

#5639's CASCI states (`notes/spin_states.md`), read from
`reference/data/spin_states/`, nonrelativistic CASCI in nonrelativistic
orbitals: Br (cc-pVDZ, x2c-SVPall) and I (x2c-SVPall), CASCI(5,3) over
the valence p in spherically averaged orbitals, the three ²P states; HBr
(cc-pVDZ, x2c-SVPall) and HI (x2c-SVPall), CASCI(4,3) in the RHF
orbitals, X¹Σ⁺, ¹Π and ³Π. Each contracted and uncontracted: 12 cases.

| key | operator |
|-----|----------|
| `bp` | one-electron Breit–Pauli, bare charges, `soc::breit_pauli` |
| `amfi` | Breit–Pauli AMFI, `amfi::operator` |
| `x2c` | the X2C picture-changed one-electron operator, `x2c_soc(.., Source::Atomic(Decoupling::Dlu), Scaling::Bare)` |
| `x2c_snso` | the same, `Scaling::Snso` (Boettger) |
| `x2c_amfi` | X2C-AMFI, `x2c_amfi::operator` |
| `x2c_gauss`, `x2c_snso_gauss`, `x2c_amfi_gauss` | the last three with every nucleus a Gaussian charge (`gaussian_nucleus`, #5646) |

**The decoupling.** Every X2C row takes the atom-diagonal `X` and `R`
(`Decoupling::Dlu`), the one `x2c_amfi::operator` takes, so the three X2C
rows differ by their two-electron part alone. On an atom it is the
molecular X2C exactly; in HBr the DLU one-electron Hamiltonian is within
7.5e-7 of the molecular one (`notes/dlu.md`).

**The Gaussian rows** are assembled in the test from the crate's public
pieces: `dlu_parts_gaussian` for `X`, `R`; `gaussian_nucleus::components`
folded by `pvp::pvxp` for `pV×p`; `atomic_x2c(.., Nucleus::Gaussian)` for
each block's `X`, `R`, `ζ` of `gaussian_nucleus::zeta`. The same code
run with point nuclei (`dlu_parts`, `pvp::components`) is held to the
library functions (below), so the Gaussian rows differ from the point
ones by the nucleus alone. The Breit–Pauli rows have no Gaussian variant
(the issue's "the last three").

**The two-electron blocks** come from one `so2e::one_center` array per
(element, set) over the element's primitives, which are the same in both
contractions: at the atom's SAD density `D` (`fb_stamps::sad_density`,
the baked stamp in contracted cc-pVDZ, computed otherwise, as the
operators take it), `G^k = (α²/2) [J − 3/2 (K1 + K2)]^k [P D Pᵀ]`, then
`Pᵀ G P` (the AMFI block) and `Pᵀ (XR)ᵀ G XR P` (the X2C-AMFI block,
point and Gaussian). Three arrays in all (Br in cc-pVDZ, N 77; Br in
x2c-SVPall, N 74; I, N 105, 2.9 GB), built one at a time (`SERIAL`).

**The reduced coupling (X¹Σ⁺, ³Π)** is
`√(SOC(X, ³Πx)² + SOC(X, ³Πy)²)`, `SOC_IJ` of `soc::norms`, over both ³Π
components.

## The checks, the bars and the largest seen

One run, `cargo test --locked --test soc_heavy` (debug).

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `bp` AO triple vs `spin_states`' `<case>_pnucxp_h?_ao` (PySCF's `int1e_pnucxp` × α²/2), HBr and HI, six cases, of the triple's largest element | 1e-8 | 3.1e-13 (`hbr_uncontracted`) |
| `amfi::operator` vs `soc_heavy.py`'s one-centre restriction of the full mean field, six cases, of the largest | 1e-8 | 3.1e-13 (`hbr_uncontracted`) |
| the point assembly vs `x2c_soc`, unscaled and SNSO, all 12 cases, of the largest | 1e-12 | 0 (bit for bit) |
| the assembled AMFI vs `amfi::operator`, six hydride cases | 1e-12 | 2.1e-16 |
| the assembled X2C-AMFI vs `x2c_amfi::operator`, `hbr_contracted` | 1e-12 | 0 |
| the atoms: `p_splitting` of `state_interaction`'s levels vs `3ζ/2`, ζ = `√(Σ_k ‖h^k_active‖²_F / 6)`, every operator, six cases (48), relative | 1e-8 | 2.4e-11 (`i_x2c-svpall_uncontracted`, `x2c_gauss`) |
| the atoms: each Kramers pair, hartree | 1e-12 | 0 |

The AO bar is #5459's (the generator's rerun of the same integrals). The
AMFI references were computed from PySCF's own atomic SCF densities
outside contracted cc-pVDZ, and still agree to 3.1e-13: PySCF's
`AtomSphAverageRHF` and `fb_stamps`' SCF are the same model, and where
both exist (contracted cc-pVDZ) PySCF's density is 3.8e-10 (Br) and
4.4e-9 (H) from the baked stamp, which the two-electron block (a fraction
of the triple's largest element, which is one-electron) carries far under
the bar. The `3ζ/2` bar: for one configuration of a pure-m p triplet the
²P splitting is exactly `3ζ/2` (`notes/x2c_soc.md`), so the error is the
eigenproblem's rounding over the total energies (one ulp of I's 6900
hartree is 9.1e-13 hartree, 2e-11 of I's 0.025-hartree splitting): 2.4e-11
is that ulp. Kramers: the two members round to the same total.

`soc_heavy.py`'s own checks: the `get_jk` mean field (`int2e_p1vxp1`,
`aosym='s2kl'`, never the stored tensor) against `amfi.py`'s committed
einsum over the stored tensor (`data/amfi/br_atomic_h2e.npy`, Br in
contracted cc-pVDZ at the stamp), 7.0e-16 of its largest (bar 1e-12);
every AMFI triple antisymmetric to 1e-12. A rerun writes every file byte
for byte (below).

## The table (not gated)

**The ²P splitting**, `E(²P½) − E(²P3/2)`, cm⁻¹ (experiment: Br 3685,
I 7603):

| Atom, set | `bp` | `amfi` | `x2c` | `x2c_snso` | `x2c_amfi` | `x2c_gauss` | `x2c_snso_gauss` | `x2c_amfi_gauss` |
|---|---|---|---|---|---|---|---|---|
| Br, cc-pVDZ contracted | 3535.32 | 3188.89 | 3347.40 | 3156.12 | 3010.93 | 3347.39 | 3156.11 | 3010.92 |
| Br, cc-pVDZ uncontracted | 3552.77 | 3204.93 | 3363.90 | 3171.68 | 3026.06 | 3363.89 | 3171.67 | 3026.05 |
| Br, x2c-SVPall contracted | 4289.52 | 3892.32 | 4032.98 | 3802.52 | 3649.17 | 4032.97 | 3802.51 | 3649.16 |
| Br, x2c-SVPall uncontracted | 3560.58 | 3210.71 | 3377.85 | 3184.83 | 3038.03 | 3377.84 | 3184.82 | 3038.02 |
| I, x2c-SVPall contracted | 10821.98 | 10185.04 | 9223.36 | 8875.31 | 8638.48 | 9223.25 | 8875.21 | 8638.38 |
| I, x2c-SVPall uncontracted | 6736.68 | 6292.56 | 5970.54 | 5745.24 | 5554.61 | 5970.49 | 5745.19 | 5554.57 |

The `bp` column is `notes/state_interaction.md`'s, to the print. As
there, x2c-SVPall's contracted sets are fit to a relativistic atom and
distort the nonrelativistic valence p these states are built in; the
uncontracted rows are the ones to read (and Br's two uncontracted rows
agree within 0.4 %).

**HBr and HI.** The reduced coupling (X¹Σ⁺, ³Π) and the ³Π spread (Ω = 2
to 0⁺), cm⁻¹; `full MF` is the full molecular mean field
(`soc_heavy.py`, `summary.json`), Breit–Pauli frame:

| Case | `bp` | `amfi` | full MF | `x2c` | `x2c_snso` | `x2c_amfi` | `x2c_amfi_gauss` |
|---|---|---|---|---|---|---|---|
| HBr cc-pVDZ c, X–³Π | 1179.98 | 1051.58 | 1066.59 | 1117.15 | 1052.57 | 992.08 | 992.08 |
| ³Π spread | 2365.9 | 2131.6 | 2132.1 | 2239.0 | 2109.8 | 2011.7 | 2011.7 |
| HBr cc-pVDZ u, X–³Π | 1209.90 | 1079.16 | 1094.11 | 1145.40 | 1079.30 | 1018.08 | 1018.08 |
| ³Π spread | 2381.3 | 2145.7 | 2146.2 | 2253.5 | 2123.5 | 2024.9 | 2024.9 |
| HBr x2c-SVPall c, X–³Π | 1485.71 | 1335.49 | 1350.54 | 1396.67 | 1316.22 | 1251.12 | 1251.12 |
| ³Π spread | 2879.1 | 2609.0 | 2609.7 | 2705.0 | 2548.6 | 2444.4 | 2444.4 |
| HBr x2c-SVPall u, X–³Π | 1272.85 | 1135.88 | 1150.64 | 1207.34 | 1137.70 | 1073.99 | 1073.98 |
| ³Π spread | 2390.7 | 2153.0 | 2153.6 | 2266.8 | 2135.8 | 2036.1 | 2036.1 |
| HI x2c-SVPall c, X–³Π | 3822.34 | 3586.84 | 3600.51 | 3256.29 | 3134.30 | 3039.18 | 3039.14 |
| ³Π spread | 7466.6 | 7011.8 | 7013.6 | 6331.8 | 6086.2 | 5918.0 | 5918.0 |
| HI x2c-SVPall u, X–³Π | 2539.58 | 2361.47 | 2375.12 | 2249.88 | 2165.48 | 2082.39 | 2082.37 |
| ³Π spread | 4638.5 | 4323.8 | 4325.2 | 4098.0 | 3939.7 | 3805.1 | 3805.1 |

The Rust `amfi` column equals the generator's to the printed digit. The
nine levels of every case and operator are in the test's output
(`TABLE` lines) and, for `bp`, `amfi` and the full mean field, in
`reference/data/soc_heavy/summary.json`. Every case keeps #5639's
Hund's-case-(c) pattern under every operator: ³Π₂ ×2, ³Π₁ ×2, 0⁻, 0⁺,
¹Π₁ ×2.

## What the numbers answer

**How much the two-electron terms screen.** The fraction of the
one-electron coupling the atomic mean field removes, uncontracted sets
(the contracted ones agree within a point):

| | Breit–Pauli frame (`amfi` / `bp`) | X2C frame (`x2c_amfi` / `x2c`) |
|---|---|---|
| Br ²P | 9.8 % | 10.0–10.1 % |
| HBr X–³Π | 10.8 % | 11.0–11.1 % |
| I ²P | 6.6 % | 7.0 % |
| HI X–³Π | 7.0 % | 7.4 % |

beside oxygen's 36–40 % and sulfur's 20–21 % (`notes/amfi.md`): the
screening keeps falling with Z, about as `1/Z` (Br 10 % at Z = 35, I 7 % at
53; `10 % × 35/53 = 6.6 %`). The picture change itself matters more at I
than the screening: `x2c` is 5.3 % below `bp` for Br (uncontracted
cc-pVDZ) and 11.4 % below for I. **The one-centre approximation**: AMFI's
X–³Π coupling is 1.1–1.4 % below the full molecular mean field's in HBr
and 0.4–0.6 % below in HI, and the ³Π spread within 0.5–1.8 cm⁻¹
(0.03 %): the one-centre blocks carry the screening, as for
thioformaldehyde (0.2–0.6 %).

**SNSO against X2C-AMFI, the same orbitals.** SNSO under-screens. On an
atom the valence p's matrix elements are all p–p on one centre, so SNSO
scales the X2C splitting by exactly `1 − Q(1)/Z = 1 − 2/Z` (Br 0.9429,
3171.68/3363.90 = 0.94286; I 0.9623), where the mean field gives 0.8996
(Br) and 0.9303 (I). Matching X2C-AMFI would take `Q(p) = 3.5` at Br and
3.7 at I, not Boettger's 2: SNSO removes 5.7 % at Br and 3.8 % at I where
the mean field removes 10.0 % and 7.0 %, so it keeps 4.8 % (Br) and 3.4 %
(I) of splitting too much. The same in the hydrides, every set: SNSO removes 5.8 % (HBr) and
3.7–3.8 % (HI) against X2C-AMFI's 10.4–11.2 % and 6.7–7.4 %. This answers milestone 103's question:
Boettger's Br 4p factor, `1 − 2/35`, screens too little, by about half,
against the mean field in the same orbitals and set. (A one-configuration
measurement over nonrelativistic orbitals, not a refit; the refitted
`Q(l)` of the literature are not verified here.)

**What the finite nucleus changes.** Nothing measurable for the valence:
the Gaussian nucleus lowers the splittings by 0.01 cm⁻¹ at Br (3e-6
relative) and 0.05 cm⁻¹ at I (uncontracted; 0.11 contracted, 1.2e-5), the
hydrides' couplings by at most 0.04 cm⁻¹, and the ³Π spreads by under
0.1 cm⁻¹: four to five orders below the screening. A p shell has no
density at the nucleus, so `pV×p`'s change inside the nuclear radius
(about 1e-4 bohr) barely touches it.

**Which operator the `[soc]` port (#5543, #5544) should default to for a
5th-row atom: X2C-AMFI, with point nuclei.** At I the picture change
(−11 %) is larger than the screening (−7 %) and neither can be left out:
Breit–Pauli AMFI is 13 % above X2C-AMFI for I's splitting (6292.6 against
5554.6), 6 % for Br; SNSO costs nothing beyond the one-electron X2C but
recovers only half of the mean field's screening; the Gaussian nucleus
changes the fifth digit and is not needed for valence spin-orbit
coupling. X2C-AMFI costs one atomic `so2e` per element (I: 13 s for its
array in this debug build), so its blocks belong baked per (element,
basis) beside the SAD stamps, as the AMFI blocks do (`notes/amfi.md`,
`notes/x2c_amfi.md`). For the light elements, where the picture change is
1 % (sulfur), AMFI stays enough.

**Against experiment (not gated).** The uncontracted rows' X2C-AMFI
splittings are 18 % (Br, 3026–3038) and 27 % (I, 5554.6) below
experiment, and the bare `bp` rows are closest (Br 3.6 %, I 11 % low): an
error cancellation, not a merit. A CASCI(5,3) in nonrelativistic orbitals
and a double-zeta set misses the p shell's relaxation under spin-orbit
coupling (the contraction of p½ toward the nucleus, which raises the
splitting and grows with Z) and the correlation of the open shell;
milestone 103 said the same of its estimate. The comparison between
operators in the same states is what the table is for.

## Run times

One run each, the cloud container (4 cores shared with two sibling
agents), 2 PySCF threads.

- `OMP_NUM_THREADS=2 uv run --group tools python
  experimental/relativistic/reference/soc_heavy.py`: 102.3 s in all (the
  final script; 103 and 114 s wall for its two runs). Per case, its
  `spin_states.build_case` with the AMFI blocks, then the full mean field:
  HBr cc-pVDZ contracted 22.7 + 24.0 s (Br's contracted `int2e_p1vxp1`
  block 19.6 s: cc-pVDZ's long contractions), uncontracted 5.6 + 4.6 s;
  HBr x2c-SVPall 1.1 + 0.9 s and 5.1 + 4.3 s; HI 2.5 + 2.8 s and
  15.9 + 12.6 s. The files: 18 AO matrices and `summary.json`, 756 KB, the
  largest 100 KB (HI uncontracted, 112 × 112). The atomic blocks run on
  one OpenMP thread: on two, `get_jk`'s reductions moved HI's uncontracted
  AMFI triple by one ulp between runs (6e-19 of its largest); on one, two
  consecutive runs wrote every file byte for byte (`diff -r`).
- `cargo test --locked --test soc_heavy` (debug): 157.0 s for the two
  tests on two threads. The blocks: Br cc-pVDZ 9.8 s (its `so2e` 3.8 s),
  Br x2c-SVPall 8.3 s (3.1 s), I 35.3 s (13.2 s); H under 0.2 s; 53.8 s
  in all. `amfi::operator` per hydride case: 5.8–25.6 s (HI uncontracted
  the longest), the times including the wait for `SERIAL`.

## Follow-ups

- Bake the X2C-AMFI blocks per (element, basis) beside the SAD stamps: the
  port's job (`notes/x2c_amfi.md` already names it); this table is the
  case for X2C-AMFI as the 5th-row default of #5543/#5544.
- A refit of SNSO's `Q(p)` against X2C-AMFI (3.5 at Br, 3.7 at I here)
  over more elements and relativistic orbitals: an idea, not needed by any
  bar.
