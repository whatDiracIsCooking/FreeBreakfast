# relativistic — spin-free X2C and spin-orbit coupling, on the host

The relativistic milestones' prototypes (103 and 107): the spin-free
exact two-component (X2C) one-electron Hamiltonian, its diagonal local
unitary (DLU) approximation and their nuclear gradients and the DLU's
Hessian, a Gaussian nucleus, the spin-orbit couplings (one- and
two-electron, atomic mean-field, and under the X2C picture change), the
spin-orbit states and the nuclear gradient of a coupling and of a level,
the picture-changed dipole and field gradient, and the atomic spin-free
two-electron picture-change correction. Plain Rust over the rebuild's device-free crates
(`fb-core`, `fb-basis`, `fb-io`, `fb-integrals-host`, `fb-stamps`), with
faer for the dense eigenproblems: no GPU, no kernel library, no CMake
target. Every module is checked against a committed PySCF reference.

A cargo package of its own outside the workspace (`fb-relativistic`), so
neither gate builds it. It is developed in the `gpu-combined` cloud
environment (`devtools/gpu-combined.sh`), which carries cargo and PySCF.

## The verdict (#5461, #5655)

Every prototype met its bar or, where a bar as written could not be met,
the note says why and what holds instead; the measurements below say what
ports. Milestone 103's verdict: the DLU core Hamiltonian and its
response-free gradient, the atomic X2C and AMFI blocks as per-element
stamps, and a `[soc]` step whose default operator is AMFI. Milestone
107's adds the DLU's Hessian, a Gaussian nuclear model, the spin-orbit
states, X2C-AMFI as the `[soc]` operator under the relativistic core
Hamiltonian, the nuclear gradient of a coupling and of a level, and the
picture-changed field gradient; the two-electron scalar correction is
not ported. Every number in this section is quoted from the module's
`notes/<module>.md`; none is new. Times are the cloud container's (4
cores shared with sibling agents, no GPU, PySCF on 2 threads), `cargo
test` in debug unless marked.

### The prototypes, their checks and their errors

| Module | The check | Bar | Largest seen | Time |
|--------|-----------|-----|--------------|------|
| [`pvp`](notes/pvp.md) | `p·Vp` and each `pV×p` vs `int1e_pnucp` / `int1e_pnucxp`, of the largest element | 1e-10 | 7.3e-16 (`p·Vp`), 4.9e-13 (`pV×p`, formaldehyde uncontracted) | 2.7 s; `pvp.py` 0.5 s |
| [`pvp_gradient`](notes/pvp_gradient.md) | vs a central difference of `pvp` (the moved atom's terms), of the largest element | 1e-7 | 1.6e-10 (H2S uncontracted) | 8–10 s |
| [`atomic`](notes/atomic.md) | `h_X2C` vs `sfx2c1e`, of the largest element; S, T, V, W | 1e-8; 1e-10 | 2.1e-15 (O); 4.4e-16 | 0.3 s |
| [`x2c`](notes/x2c.md) | `h` (contracted) vs `sfx2c1e`; at `c × 1e4` vs `T + V` | 1e-8; 1e-7 | 5.1e-13 (water); 1.5e-10 (HBr) | 5.3 s |
| [`x2c_gradient`](notes/x2c_gradient.md) | (a) vs a central difference of `⟨D, h⟩`; (b) the adjoints' dot-product test | 1e-7; 1e-8 | 7.9e-11 (H2S); 1.9e-9 (H2S) | 28–42 s |
| [`dlu`](notes/dlu.md) | `AtomicX` vs PySCF's `atom1e`; `Dlu` vs `reference/dlu.py` | 1e-8 | 3.0e-14 (H2S); 6.4e-15 (HBr) | 1.9 s |
| [`dlu_gradient`](notes/dlu_gradient.md) | vs a central difference of the DLU `h`, of the largest element | 1e-7 | 3.3e-11 (HBr) | 8.1 s; 0.56 s release |
| [`spin_states`](notes/spin_states.md) | the brute-force generator's own checks (⟨S²⟩, Hermiticity, rotation invariance, …); the committed files vs a recomputation | 1e-12–1e-13; 1e-9 | 1.3e-14 (the orbitals' orthonormality); 1.1e-12 | 2–5 s a run |
| [`spin_rdm`](notes/spin_rdm.md) | every density vs the brute force, absolute | 1e-12 | 2.8e-17 (seeded CAS(6,6)) | under 0.01 s |
| [`soc`](notes/soc.md) | the 8 × 8 `H^SO`: seeded random `h`, absolute; Breit–Pauli, of the largest element | 1e-12; 1e-10 | 6.7e-16; 3.2e-13 (formaldehyde) | 0.34 s |
| [`so2e`](notes/so2e.md) | `int2e_p1vxp1` and its J, K1, K2, of the largest element | 1e-10 | 9.0e-15 (Br, K2) | Br array 0.27 s, 0.08 s release; PySCF's Br 24.9 s |
| [`amfi`](notes/amfi.md) | the block at a random and at the stamp density; `H^SO` through `soc` | 1e-10; 1e-8 | 5.9e-15 (Br); 2.2e-13 (formaldehyde) | 1.6 s |
| [`x2c_soc`](notes/x2c_soc.md) | unscaled `h^k` vs numpy from PySCF's `X`, `R`; at `c × 100` vs Breit–Pauli | 1e-8; 1e-3 and `max T_μμ / c²` | 6.9e-14 (H2S); 9.3e-7 (H2S) | 3.4 s |
| [`rhf`](notes/rhf.md) (`experimental/host_scf`'s) | DF-RHF energy and density over `T + V`, X2C, `AtomicX`, `Dlu` vs PySCF's | 1e-8 hartree; 1e-6 | 1.2e-10; 6.7e-10 (H2S) | 2.3 s |
| **Milestone 107** | | | | |
| [`gaussian_nucleus`](notes/gaussian_nucleus.md) | V, `p·Vp`, `pV×p` vs `int1e_nuc`, `int1e_pnucp`, `int1e_pnucxp` under `nucmod = 'G'`, of the largest element; the point limit at ζ × 1e12 | 1e-10; 1e-12 | 7.2e-16 (V, HI uncontracted), 6.0e-16 (`p·Vp`), 2.6e-13 (`pV×p`, HI uncontracted); 1.1e-14 | 2.8 s; `gaussian_nucleus.py` 0.4 s |
| its X2C and DLU (#5646, [`atomic`](notes/atomic.md)) | atomic V, W vs the recurrence; `x2c_parts_gaussian` `h` vs `sfx2c1e` (`nucmod = 'G'`); `dlu_parts_gaussian` `Dlu`, `AtomicX`; one atom | 1e-10; 1e-8; 1e-8; 1e-12 | 1.5e-16 (Br, V); 2.0e-13 (HI); 3.0e-14, 6.6e-14 (HI); 9.1e-14 (I, `Dlu` contracted) | 4.5 s |
| [`heavy`](notes/heavy.md) (no module) | molecular X2C, `AtomicX`, `Dlu` on HBr and HI in x2c-SVPall; `dlu_gradient` vs the difference | 1e-8; 1e-7 | 1.7e-12 (HI, X2C); 6.7e-11 (HBr) | 26.2 s; 0.71 s release |
| [`pvp_hessian`](notes/pvp_hessian.md) | vs the difference of `pvp_gradient`; `H = Hᵀ`; `Σ_B H_AB = 0` | 1e-7; 1e-10; 1e-10 | 5.8e-8 (H2S, `p·Vp`, rounding-limited); 3.4e-16; 6.8e-16 | 8.7 s |
| [`dlu_hessian`](notes/dlu_hessian.md) | vs the difference of `dlu_gradient`; `H − Hᵀ`; `Σ_B H_{A,B} = 0` | 1e-6; 1e-10; 1e-9 | 8.4e-12 (HBr); 5.6e-15; 9.6e-13 | 14.3 s; 0.97 s release |
| [`spin_states`](notes/spin_states.md) (#5639) | ⟨S²⟩; Kramers; the ²P splitting vs 3ζ/2; the committed files vs a recomputation | 1e-12; 1e-10; 1e-8; 1e-9 | 8.9e-16; 3.9e-13; 2.8e-13; 9.1e-13 | 23.4 s a write |
| [`state_interaction`](notes/state_interaction.md) | `diag(E_I) + soc::matrix` vs `so_matrix`, absolute; the levels; Kramers | 1e-10; 1e-10; 1e-12 | 3.5e-13; 9.1e-13; 0 | 0.03 s |
| [`x2c_amfi`](notes/x2c_amfi.md) | the O, S, Br, I blocks vs numpy; at `c × 100` vs `amfi::block`; thioformaldehyde's `H^SO` | 1e-8; 1e-3 and `max T/c²`; 1e-8 | 2.6e-14 (S); 1.1e-5 (I, `max T/c²` 1.6e-2); 1.5e-13 | 72.7 s; `x2c_amfi.py` 8.99 s |
| [`soc_heavy`](notes/soc_heavy.md) (no module) | `bp` AO triple vs PySCF; `amfi::operator` vs the full mean field's one-centre restriction; the atoms' splitting vs 3ζ/2, every operator | 1e-8; 1e-8; 1e-8 | 3.1e-13; 3.1e-13; 2.4e-11 (`i_x2c-svpall_uncontracted`, `x2c_gauss`) | 157.0 s; `soc_heavy.py` 102.3 s |
| [`soc_integral_gradient`](notes/soc_integral_gradient.md) | vs a central difference of `Σ_k ⟨P^k, h^k(R)⟩`; `Σ_A g_A` | 1e-7; 1e-10 | 6.3e-9 (HBr, SNSO); 1.8e-15 | 88.5 s; 7.5 s release |
| [`soc_partials`](notes/soc_partials.md) | orbital partial vs a difference; CI and operator partials | 1e-8; 1e-11 | 2.1e-11; 3.6e-12 (formaldehyde `c_J`) | 0.23 s |
| [`soc_harness`](notes/soc_harness.md) (no module) | differenced `C(t)` vs `C U`; `c_I(t)` vs `dc_I/dt`; the Richardson total's error | 1e-6; 1e-6; 1e-8 | 3.7e-9; 6.3e-8; 6.5e-10 (`dsoc`), 1.4e-9 (`dlevels`) | 73.4 s a write |
| [`soc_tangent`](notes/soc_tangent.md) | `symmetric_gradient` vs a difference; the tangent vs the harness's totals | 1e-8; 1e-6 | 3.3e-12; 1.45e-8 (thioformaldehyde, pnucxp, (S₀, T₁)) | 8.9 s |
| [`soc_adjoint`](notes/soc_adjoint.md) | (b) vs the tangent; (a) vs the harness's difference; the rotation sum rule | 1e-8; 1e-6; 1e-8 | 3.0e-12; 1.5e-8; 5.2e-11 | 39.5 s; `--adjoint` 66.5 s |
| [`pvp_property`](notes/pvp_property.md) | `p·r_c p` vs `int1e_sprsp`; the large EFG vs PySCF; the small EFG vs the second difference, seeded point / heavy nucleus | 1e-10; 1e-10; 1e-6 / the test's estimate | 2.0e-15; 7.4e-12; 7.4e-8 / 8.3e-6 (HI uncontracted, its bar 1.3e-4) | 144.7 s |
| [`property`](notes/property.md) | molecular `X`, `R` vs numpy; DLU vs the atom-diagonal build; the limit, `1/c²` extrapolated out | 1e-8; 1e-8; 1e-7 | 7.6e-11; 1.9e-13; 2.3e-10 | 7.6 s; `property.py` 11 s |
| [`scalar2e`](notes/scalar2e.md) | the three classes and their J, J^bra, K vs PySCF, of the largest element | 1e-10 | 8.1e-14 (S's `(SS\|LL)` J) | 19.3 s; PySCF's I 197.5 s |
| [`amf_x2c`](notes/amf_x2c.md) | `ΔG` vs numpy; the rate `c × 10` over `c × 100` | 1e-8; 100 ± 5 | 2.4e-13 (I); 99.964 (S) | I 60.0 s |
| its molecule (#5654) | `Δ` vs the assembly; `E[h+Δ] − E[h]` over `⟨D, Δ⟩` | 1e-12; 1 ± 0.05 | 2.4e-13 (HI); 0.999991 (water) | 1 min 49 s |

The relativistic shift these are for (`notes/x2c.md`, RHF in contracted
cc-pVDZ): −0.048663 hartree for water, −0.960149 for H2S and −24.656749
for HBr.

### The approximations' sizes

**Atom-diagonal decoupling against the molecular X2C** (`notes/dlu.md`,
`notes/dlu_gradient.md`; contracted cc-pVDZ, energies from a PySCF RHF
over each core Hamiltonian, gradients the core Hamiltonian's part at the
X2C density):

| Molecule | max \|Δh\| relative, `AtomicX` | `Dlu` | ΔE `AtomicX` | ΔE `Dlu` | max \|Δg\| `Dlu` (relative) |
|----------|------|------|------|------|------|
| water | 9.1e-8 | 1.8e-6 | −6.1e-7 | +1.75e-5 | 1.21e-5 (2.0e-6) |
| H2S | 1.9e-7 | 4.9e-7 | +8.4e-8 | +2.79e-5 | 3.73e-6 (5.3e-7) |
| HBr | 7.4e-7 | 7.5e-7 | +1.0e-6 | +3.07e-5 | 2.69e-7 (2.6e-8) |

(hartree, hartree/bohr. Computed by `experimental/host_scf`'s DF-RHF over
the crate's own core Hamiltonians, the shifts and both ΔE columns are the
same to 1e-7 hartree: `notes/rhf.md`.) `AtomicX` (PySCF's `atom1e`) keeps the molecular
energy to about a microhartree, `Dlu` to 20–30 microhartree: 1e-6 of HBr's
shift, 4e-4 of water's. The DLU gradient's error is at a ~1e-5
hartree/bohr gradient tolerance for water and well under it for H2S and
HBr. On one atom both are the molecular X2C exactly (to 6.4e-15).

**Timing of the two gradients** (`notes/dlu_gradient.md`, release, like
for like: `dlu_parts` + `dlu_gradient` against `x2c_gradient`): H2S
6.4–7.9 ms against 12.7–15.5 ms over five runs; in one run water 6.7 ms
against 8.0 ms and HBr 10.0 ms against 32.0 ms. The gap grows with the
uncontracted size `N` (40, 55, 84).

**AMFI against the full mean field** (`notes/amfi.md`, CASCI(4,3) in RHF
orbitals, cc-pVDZ, SOC in cm⁻¹): AMFI is within 1.3–1.8 % of the full
molecular mean field in formaldehyde and within 0.2–0.6 % in
thioformaldehyde, and the heavy atom's own block carries almost all of the
screening.

**One-electron only against screened spin-orbit** (`notes/soc.md`,
`notes/amfi.md`, `notes/x2c_soc.md`):

| SOC (cm⁻¹) | one-electron, bare charges | AMFI | full mean field | X2C picture change | X2C + SNSO |
|------------|------|------|------|------|------|
| formaldehyde (S₀, T₁) | 79.76 | 47.69 | 48.32 | — | — |
| formaldehyde (S₁, T₂) | 70.35 | 44.84 | 44.09 | — | — |
| thioformaldehyde (S₀, T₁) | 180.42 | 142.54 | 143.33 | 178.69 | 155.91 |
| thioformaldehyde (S₁, T₂) | 184.06 | 148.09 | 147.75 | — | — |

The two-electron terms remove 36–40 % of the one-electron coupling in
formaldehyde and 20–21 % in thioformaldehyde. SNSO removes 13 % on top of
the picture change's 1 % for thioformaldehyde's (S₀, T₁), short of AMFI's
21 %. The one literature value found (EOM-EE-CCSD with SOMF,
arXiv:2612.05313, Table 4; a different method, basis and geometry) is 61.41
and 51.48 cm⁻¹ for formaldehyde's two pairs, which puts the one-electron
values 30 % and 37 % high, about what the mean field removes. For Br's ²P
splitting (`notes/x2c_soc.md`, a one-configuration estimate, experiment
3685 cm⁻¹) the uncontracted set gives 3886.4 (Breit–Pauli), 3648.3 (X2C)
and 3439.8 (X2C + SNSO): the right size and ordering, not a test of SNSO.

The rest of this section is milestone 107's.

**The DLU on the heavy elements** (`notes/heavy.md`; contracted
x2c-SVPall, point nuclei, as the cc-pVDZ table above):

| Molecule | relativistic RHF shift | max \|Δh\| `AtomicX` (relative) | `Dlu` (relative) | ΔE `AtomicX` | ΔE `Dlu` | max \|Δg\| `Dlu` (relative) |
|----------|------|------|------|------|------|------|
| HBr | −46.334818 | 3.02e-4 (3.6e-7) | 3.02e-4 (3.6e-7) | −6.6e-8 | +2.78e-5 | 1.41e-7 (1.4e-8) |
| HI | −387.509274 | 1.15e-3 (7.8e-7) | 1.16e-3 (7.8e-7) | −1.32e-6 | +2.73e-5 | 3.34e-6 (2.9e-7) |

`Dlu` keeps the energy to 28 microhartree on both, 7e-8 of HI's shift.
The DLU gradient's error grows from HBr to HI, 1.4e-7 to 3.3e-6
hartree/bohr, so cc-pVDZ's trend (water 1.21e-5, H2S 3.73e-6, HBr 2.69e-7)
does not continue to I; still under a ~1e-5 hartree/bohr gradient
tolerance by a factor 3. **Not explained** (#5637). In release the DLU
pair took 15.8 ms against `x2c_gradient`'s 28.2 ms (HBr, N 81) and
31.6 ms against 70.9 ms (HI, N 112). The DLU Hessian
(`notes/dlu_hessian.md`, release) took 7.9, 17.4 and 28.4 ms for water,
H2S and HBr, 13–25 times less than the four-gradient central difference
it is checked against.

**The finite nucleus** (`notes/gaussian_nucleus.md`; Gaussian against
point). On the integrals, `max |Gaussian − point| / max |point|` of the
uncontracted sets: V 8.0e-4 (HBr) and 1.1e-2 (HI), `p·Vp` 9.5e-7 and
1.7e-4; contraction hides most of it (V 7.6e-6 and 4.6e-5 contracted).
On the energies, RHF in contracted x2c-SVPall, hartree:

| | HBr | HI |
|---|---|---|
| E, X2C, Gaussian − point | +0.016090 | +0.178405 |
| 1s orbital energy, X2C, Gaussian − point | +0.007103 | +0.076461 |

And on the valence spin-orbit coupling nothing measurable
(`notes/soc_heavy.md`): the splittings move by 0.01 cm⁻¹ at Br (3e-6
relative) and 0.05 cm⁻¹ at I (uncontracted; 0.11 contracted, 1.2e-5),
four to five orders below the screening.

**The heavy-atom spin-orbit table** (`notes/soc_heavy.md`; #5639's CASCI
states in nonrelativistic orbitals, uncontracted sets, cm⁻¹; every
operator in every case is in the note, and the Gaussian columns differ
in the fifth digit):

| | `bp` | `amfi` | full MF | `x2c` | `x2c_snso` | `x2c_amfi` | experiment |
|---|---|---|---|---|---|---|---|
| Br ²P, cc-pVDZ | 3552.77 | 3204.93 | | 3363.90 | 3171.68 | 3026.06 | 3685 |
| I ²P, x2c-SVPall | 6736.68 | 6292.56 | | 5970.54 | 5745.24 | 5554.61 | 7603 |
| HBr cc-pVDZ, X–³Π | 1209.90 | 1079.16 | 1094.11 | 1145.40 | 1079.30 | 1018.08 | |
| HI x2c-SVPall, X–³Π | 2539.58 | 2361.47 | 2375.12 | 2249.88 | 2165.48 | 2082.39 | |

The mean field removes 9.8 % (Br) and 6.6 % (I) of the one-electron
coupling in the Breit–Pauli frame, 10.0–10.1 % and 7.0 % in the X2C frame,
falling about as `1/Z` from oxygen's 36–40 % and sulfur's 20–21 %. The
picture change itself matters more at I than the screening: `x2c` is
5.3 % below `bp` for Br and 11.4 % below for I. AMFI's X–³Π coupling is
1.1–1.4 % below the full molecular mean field's in HBr and 0.4–0.6 % below
in HI. **SNSO under-screens**: on an atom it scales the X2C splitting by
exactly `1 − 2/Z`, removing 5.7 % at Br and 3.8 % at I where the mean
field removes 10.0 % and 7.0 %, so Boettger's Br 4p factor, milestone
103's open question, screens too little, by about half. Against
experiment the X2C-AMFI splittings are 18 % (Br) and 27 % (I) low: a
CASCI(5,3) in nonrelativistic orbitals and a double-zeta set miss the p
shell's relaxation under spin-orbit coupling; the comparison between
operators in the same states is what the table is for. The spin-orbit
levels themselves (`notes/state_interaction.md`) keep Hund's case (c):
the ³Π spread Ω = 2 to the 0⁺ level is 2366 cm⁻¹ for HBr (cc-pVDZ
contracted, bare Breit–Pauli) and 4638.5 for HI (uncontracted).

**The gradient of a coupling or a level by the adjoint**
(`notes/soc_adjoint.md`): one Z-vector solve per scalar against one
response per coordinate; with 4 atoms and 16 scalars per molecule the
16 adjoint solves took 3.9 s (formaldehyde) and 4.1 s
(thioformaldehyde), where 12 coordinates' forward responses would take
about 21 s and 56 s. Every term of the tangent matters
(`notes/soc_tangent.md`): dropping the reorthonormalization alone would
miss by 0.12 relative.

**The property picture change** (`notes/property.md`; RHF X2C densities,
contracted sets, `|μ|` and the halogen's largest principal EFG component,
a.u.):

| Case | dipole: untransformed / X2C / DLU | EFG: untransformed / X2C / DLU |
|------|------|------|
| HBr cc-pVDZ | 0.43538767 / 0.43538857 / 0.43538908 | 5.781228 / 5.626478 / 5.626483 |
| HBr x2c-SVPall | 0.42033622 / 0.42033709 / 0.42033699 | 7.762830 / 7.532114 / 7.532133 |
| HI x2c-SVPall | 0.25406439 / 0.25406490 / 0.25406547 | 11.805803 / 10.915881 / 10.915793 |

The dipole's picture-change error is ~1e-6 a.u.; the EFG's is not, the
untransformed operator overestimating by 2.75 % (HBr cc-pVDZ), 3.06 %
(HBr x2c-SVPall) and 8.15 % (HI). DLU against molecular X2C: at most
6e-7 a.u. on the dipole and 8.8e-5 (HI) on the EFG, two to four orders
under the picture-change error.

**The two-electron scalar picture change** (`notes/amf_x2c.md`;
contracted sets, RHF, hartree; the consistent shift is
`E[h + Δ] − ½⟨D_Δ, Δ⟩ − E[h]`, since `E[h + Δ]` counts the correction's
energy twice):

| | HBr, cc-pVDZ | HBr, x2c-SVPall | HI, x2c-SVPall |
|---|---|---|---|
| one-electron relativistic shift, `E_X2C − E_NR` | −24.656749 | −46.334818 | −387.509274 |
| consistent picture-change shift | −0.396343 | −0.441972 | −1.747701 |
| bond `r_min`'s shift under `h + Δ` (bohr), consistent energy | −1.06e-4 | −2.1e-5 | −6.8e-5 |

Four orders above the DLU error (0.40 hartree at Br against 30 µEh),
1.6 % (cc-pVDZ) or 1.0 % (x2c-SVPall) of the one-electron shift at Br and
0.45 % at I, and an atomic constant: HBr's shift equals Br's
`½⟨D, ΔG⟩` at the stamp (−0.396). It does not move a bond: 2–11e-5 bohr,
within what the three-point fit resolves. For Br⁻ (uncontracted cc-pVDZ)
the first-order correction moves the X2C energy 0.442 of the 0.523
hartree to the four-component DHF; 0.081 remains.

### The port plan

| Piece | Destination | Waits on | Issue |
|-------|-------------|----------|-------|
| `⟨∂ₐμ\|V\|∂_bν⟩`, `p·Vp`, `pV×p` (`pvp`) | a module of `fb-integrals-host` | — | #5536 |
| their nuclear derivatives (`pvp_gradient`) | a module of `fb-integrals-host` | #5536 | #5540 |
| the atomic X2C per l (`atomic`) | a module of `fb-stamps`, computed when asked | — | #5537 |
| one-centre spin-orbit integrals and the AMFI blocks (`so2e`, `amfi::block`) | modules of `fb-stamps`, baked under `data/amfi/` beside `data/sad/` | — | #5538 |
| the DLU core Hamiltonian (`dlu`, `Decoupling::Dlu`) | `[core_hamiltonian] relativistic = "dlu"` in `fb-steps` | #5536, #5537 | #5541 |
| its gradient (`dlu_gradient`): **the DLU gradient** | the one-electron gradient step in `fb-steps` | #5540, #5541 | #5542 |
| the spin-difference and spin-flip densities (`spin_rdm`) | a host module of `fb-ci` | — | #5539 |
| the `[soc]` step: Breit–Pauli and AMFI (`soc`, `amfi::operator`) | a step of `fb-steps` | #5536, #5538, #5539 | #5543 |
| the X2C picture-changed operator with SNSO (`x2c_soc`) | a `[soc]` operator | #5541, #5543 | #5544 |
| **Milestone 107** | | | |
| the Gaussian nucleus (`gaussian_nucleus`, `atomic::Nucleus::Gaussian`, `dlu_parts_gaussian`) | a nuclear-model option of `fb-integrals-host`'s V and nine and of `fb-stamps`' atomic X2C, `[core_hamiltonian] nucleus = "gaussian"` | #5536, #5537, #5541 | [#5968](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5968) |
| the DLU Hessian (`dlu_hessian`, with `pvp_hessian`'s `p·Vp`) | the one-electron Hessian step in `fb-steps`, `p·Vp`'s second derivatives a module of `fb-integrals-host` | #5540, #5542 | [#5969](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5969) |
| state interaction and the spin-orbit levels (`state_interaction`) | the `[soc]` step | #5543 | [#5970](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5970) |
| X2C-AMFI (`x2c_amfi`) and its stamp | a `[soc]` operator, the default under `relativistic = "dlu"`; its blocks baked by `fb-stamps` under `data/x2c_amfi/` beside `data/amfi/` | #5537, #5538, #5544 | [#5971](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5971) |
| the picture-changed field gradient (`pvp_property::field_gradient`, `property`) | its integrals a module of `fb-integrals-host`; a `[field_gradient]` property step in `fb-steps` | #5536, #5541 | [#5972](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5972) |
| a coupling's and a level's nuclear gradient (`soc_partials`, `soc_integral_gradient`, `soc_tangent`, `soc_adjoint`) | a `[soc]` gradient over the CASCI in RHF orbitals, its response by `fb-scf`'s `cphf`, `fb-ci`'s sigma and RDMs and `fb-mcscf`'s `gradient` pass | #5540, #5543, #5970 | [#5973](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5973) |

**DLU or the response gradient: the DLU.** The DLU gradient is the exact
gradient of its own energy with no eigenproblem differentiated; its
energy is within 3.07e-5 hartree of the molecular X2C's and its gradient
within 1.21e-5 hartree/bohr on these molecules, the error shrinking as
the heavy atom dominates (HBr 2.69e-7); it took about half the response
gradient's time for H2S (and 10.0 ms against 32.0 ms for HBr), and the gap
grows with `N`.
Milestone 107 kept it: on HBr and HI in x2c-SVPall the energy stays
within 2.78e-5 and 2.73e-5 hartree, but the gradient's error grows from
HBr to HI, 1.41e-7 to 3.34e-6 hartree/bohr, so the trend does not
continue to I (not explained, `notes/heavy.md`); still under a ~1e-5
hartree/bohr gradient tolerance by a factor 3, at 31.6 ms against
70.9 ms (HI, release).
And the forward DLU needs no molecular eigenproblem at all, only each
element's small per-l ones, which `fb-stamps` already solves for its
atomic SCF. So the core Hamiltonian step offers `Dlu` alone. Not filed,
and kept here: the molecular X2C (`x2c`), `AtomicX` (PySCF's `atom1e`,
whose molecular `R` has no response-free gradient) and the response
gradient (`x2c_gradient`). If one is ever ported, `x2c`'s forward
decoupling is exposed from that module rather than copied, as
`x2c_gradient` copies it here.

The cleanups the milestone noted and did not file are folded into the
ports they touch: #5536 and #5540 use `fb-integrals-host`'s own Boys and
Hermite recurrences, so `pvp`'s symlinked Boys source and
`pvp_gradient`'s second copies go; #5537 solves the atomic decoupling in
`x2c`'s `(C_L, C_S − C_L)` variables rather than the literal
`X = C_S C_L⁻¹` `atomic::x2c_block` keeps; #5538 uses `fb_stamps::one_center`'s
`radial` directly rather than `so2e`'s copy; and the AMFI blocks are baked
under `data/` by #5538, which `amfi` left to the port.

**Milestone 107's pieces.**

- **The Gaussian nucleus: ported as an option, default point (#5968).**
  It costs nothing (the point charge's pass with `p → q`) and moves what
  reads the core: the X2C energy by +0.016090 hartree (HBr) and +0.178405
  (HI), the 1s orbital energy by +0.007103 and +0.076461. It changes the
  valence spin-orbit coupling in the fifth digit, so the `[soc]` step
  keeps point nuclei. Its derivatives are not built (`notes/gaussian_nucleus.md`,
  `notes/dlu_hessian.md`), so a gradient or a Hessian with it is refused.
- **The DLU Hessian: ported (#5969).** Second-derivative integrals only,
  no response, checked to 8.4e-12 against the difference of the gradient,
  and in release 13–25 times cheaper than that difference. It carries
  `p·Vp`'s Hessian with it; `pV×p`'s (`pvxp_hessian`) is not filed, since
  no step needs a spin-orbit Hessian.
- **The spin-orbit states: ported (#5970)**, doublets included, the
  matrix shifted by its lowest energy so the levels keep every digit at
  6900 hartree.
- **X2C-AMFI: ported, and the `[soc]` default under the relativistic core
  Hamiltonian (#5971).** #5652's table: at I the picture change (−11 %)
  is larger than the screening (−7 %) and neither can be left out;
  Breit–Pauli AMFI is 13 % above X2C-AMFI for I's splitting, SNSO
  recovers only half of the mean field's screening, and the Gaussian
  nucleus is not needed. With `[core_hamiltonian] relativistic = "dlu"`
  the default is `x2c_amfi`, its one-electron term the same DLU picture
  change; without it, the nonrelativistic core Hamiltonian keeps
  #5543's `amfi`, which is enough where the picture change is 1 % (sulfur).
  The blocks are baked per (element, basis) beside `data/amfi/` and
  computed when asked for a basis read by path, which is how a 5th-row
  atom arrives (no carried set has one).
- **The gradient of a coupling and of a level: ported over the CASCI in
  RHF orbitals (#5973)**, the Lagrangian the prototype checked (3.0e-12
  against the tangent, 1.5e-8 against the harness's difference), with its
  response moved from the generator's numpy to the workspace: `fb-scf`'s
  `cphf` for the CPHF Z-vector, `fb-ci`'s sigma and transition RDMs for
  each state's CI Z-vector, and `fb-mcscf`'s `gradient` pass for the
  two-electron derivative. Operators `breit_pauli` and `amfi` only (the
  AMFI blocks do not move); the X2C operators' integral term is checked
  (6.3e-9, HBr) but their total derivative is not, so they are refused
  there.
- **The picture-changed properties: the field gradient ported (#5972),
  the dipole not.** The untransformed EFG operator is 2.75 % to 8.15 % off
  at the halogen, the dipole's picture-change error ~1e-6 a.u.; the DLU
  is within 8.8e-5 a.u. of the molecular X2C's EFG. The workspace has no
  field-gradient property, so the port is a new property step with its
  integrals; `[multipoles]` stays untransformed.
- **The two-electron scalar correction: not filed** (#5654's answer). Its
  consistent shift is −0.396343 hartree for HBr and −1.747701 for HI, but
  it is an atomic constant: it does not move a bond (2–11e-5 bohr), and
  for structures and valence energies it is a constant.
  It earns a per-element stamp beside the AMFI blocks only for what reads
  absolute energies or the core against a four-component reference, and
  nothing in the workspace does. When something does, the stamp is
  `amf_x2c::block` at the SAD density, and a port that adds `Δ` to `h`
  subtracts `½⟨D, Δ⟩` from the energy. `amf_x2c` and `scalar2e` stay here.

Not filed, and kept here, beside milestone 103's: `pvxp_hessian`; the
picture-changed dipole; the molecular-X2C `Decoupled` path of `property`
(as `x2c` itself); the two-electron scalar correction (`scalar2e`,
`amf_x2c`); and the references with no module (`heavy`, `soc_heavy`,
`soc_harness`, #5639's `spin_states` cases), which the port issues move
under `tests/data/` as their checks need. The cleanups go with the ports
as milestone 103's did: #5968 and #5972 run #5536's pass rather than
`gaussian_nucleus`' and `pvp_property`'s copies of `pvp`'s private
recurrences; #5969 uses `fb-integrals-host`'s Boys function and its own
`v_potential_en_hessian` and `t_kinetic_hessian` rather than `pvp_hessian`'s
third Boys copy and `experimental/one_electron_hessians`; and #5971
takes #5538's `so2e` port rather than another copy of the radial
integrals.

### What was not done, and stays out

- **The two-electron picture change beyond its spin-free Coulomb part**:
  `amf_x2c` is amfX2C restricted to the spin-free Dirac–Coulomb
  interaction, one decoupling per atom, at a fixed atomic density; no
  Gaunt or Breit term. The four-component comparisons it named gave no
  molecular energy: HBr's DHF in uncontracted cc-pVDZ did not converge,
  HI's had not converged after 612 s, and I⁻'s in uncontracted x2c-SVPall
  converges near −4658.6 hartree, which is not a Dirac–Hartree–Fock energy
  of iodine (`notes/amf_x2c.md`; not investigated).
- **Finite nuclei beyond the energy**: the Gaussian nucleus reaches V, the
  nine, the atomic blocks and the X2C and DLU `h`; no derivative of its
  integrals is built, so `dlu_gradient` and `dlu_hessian` are the point
  nucleus's. No other nuclear model.
- **Property operators beyond the dipole and the field gradient**
  (hyperfine, the g-tensor), the spin-dependent part of the picture
  change of a property, and any property gradient.
- **DKH**: no Douglas–Kroll–Hess Hamiltonian of any order.
- **The 6th row**: a 6th-row atom brings f shells into a relativistic
  set, past the l to which `pvp_gradient` was checked against PySCF.
- Measured and not explained, or not met, inside the round and named in
  its notes: the DLU gradient's error growing from HBr to HI (1.41e-7 to
  3.34e-6 hartree/bohr, `notes/heavy.md`); `pvp_hessian`'s H2S `p·Vp`
  check, rounding-limited at 5.8e-8 against its 1e-7 (a quieter reference
  differencing only the moved atom's terms is the idea); PySCF's CASCI
  gradient missing the adjoint's `dE_I` by 7.9e-6 of the largest, its
  CPHF's floor (`notes/soc_adjoint.md`); the harness's Richardson total
  against its unextrapolated value, 2.8e-4 relative against a 1e-6 bar,
  the quantity's own anharmonicity (`notes/soc_harness.md`); and
  `property`'s raw `c × 1e4` limit, 2.4e-7 on HI's EFG delta against
  1e-7, the physical `1/c²` term (`notes/property.md`).
- Ideas, not needed by any bar: a refit of SNSO's `Q(p)` against
  X2C-AMFI (3.5 at Br, 3.7 at I here) over more elements and relativistic
  orbitals; `so2e::one_center` contracting at the density as it forms the
  integrals, where it now holds I's 2.9 GB array; the spin–spin part of a
  triplet's zero-field splitting; the X2C operators' total `[soc]`
  gradient and the gradient over the state-averaged CASSCF (the same
  right-hand sides into `fb-mcscf`'s `zvector`); and a literature value
  for thioformaldehyde.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files under `reference/data/`; they need no
Python. The references are regenerated from the worktree root, one at a
time, on two threads:

```bash
uv sync --frozen --group tools
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/molecules.py
```

and `uv run ruff check` / `uv run ruff format --check` over `reference/`.
A generator writes nothing run-dependent, so a rerun reproduces its files
byte for byte.

## The modules

`src/lib.rs` and `Cargo.toml` (with `Cargo.lock`) are fixed for each
round by its first issue (#5447 for milestone 103, #5635 for milestone
107, #6161 for milestone 122): every module below is declared, and every
dependency a module may use is already there. A module's issue fills its
own `src/<module>.rs`, writes its `notes/<module>.md`, and adds its
generator and test; it touches neither of those files.

| Module | What | Notes |
|--------|------|-------|
| `linalg` | `eigh`, `eigh_generalized(A, S)`, `inverse_sqrt`, `sqrt` and `unpack_lower`: thin faer wrappers on column-major `&[f64]`; `eigh_hermitian` on `&[c64]` (#5635) | below |
| `molecules` | The fixed molecules, the three sets (`BasisName`: cc-pVDZ, x2c-SVPall, x2c-SVPall-2c) contracted and uncontracted, each one's fitting set (`TestMolecule::aux_in`), and the reference readers | below |
| `pvp` | The scalar pVp integrals `<∇μ\|V\|∇ν>` | [notes/pvp.md](notes/pvp.md) |
| `pvp_gradient` | pVp's nuclear derivative | [notes/pvp_gradient.md](notes/pvp_gradient.md) |
| `atomic` | The atomic X2C blocks | [notes/atomic.md](notes/atomic.md) |
| `x2c` | Spin-free one-electron X2C | [notes/x2c.md](notes/x2c.md) |
| `x2c_gradient` | Its nuclear gradient | [notes/x2c_gradient.md](notes/x2c_gradient.md) |
| `dlu` | The diagonal local unitary approximation | [notes/dlu.md](notes/dlu.md) |
| `dlu_gradient` | Its nuclear gradient | [notes/dlu_gradient.md](notes/dlu_gradient.md) |
| `spin_rdm` | The spin densities the couplings contract with | [notes/spin_rdm.md](notes/spin_rdm.md) |
| `soc` | One-electron spin-orbit coupling | [notes/soc.md](notes/soc.md) |
| `so2e` | The two-electron spin-orbit terms | [notes/so2e.md](notes/so2e.md) |
| `amfi` | Atomic mean-field spin-orbit integrals | [notes/amfi.md](notes/amfi.md) |
| `x2c_soc` | Spin-orbit coupling under the X2C picture change | [notes/x2c_soc.md](notes/x2c_soc.md) |

Milestone 107's round, declared by #5635. The verdict above is drawn from
both rounds' notes:

| Module | What | Issue | Notes |
|--------|------|-------|-------|
| `gaussian_nucleus` | V and the nine `⟨∂ₐμ\|V\|∂_bν⟩` for a Gaussian nuclear charge distribution; then in the atomic blocks and the X2C and DLU core Hamiltonians | #5636, #5646 | [notes/gaussian_nucleus.md](notes/gaussian_nucleus.md), [notes/atomic.md](notes/atomic.md) |
| `pvp_hessian` | Second nuclear derivatives of `⟨∂ₐμ\|V\|∂_bν⟩`, `p·Vp` and `pV×p`, contracted with a matrix | #5638 | [notes/pvp_hessian.md](notes/pvp_hessian.md) |
| `dlu_hessian` | The DLU core Hamiltonian's nuclear Hessian, no response | #5647 | [notes/dlu_hessian.md](notes/dlu_hessian.md) |
| `state_interaction` | `H_spin-free + H^SO` over every sublevel, the spin-orbit states and their splittings | #5648 | [notes/state_interaction.md](notes/state_interaction.md) |
| `x2c_amfi` | The atomic two-electron spin-orbit mean field under the X2C picture change | #5640 | [notes/x2c_amfi.md](notes/x2c_amfi.md) |
| `soc_integral_gradient` | A coupling's integral-derivative term at fixed densities | #5641 | [notes/soc_integral_gradient.md](notes/soc_integral_gradient.md) |
| `soc_partials` | A coupling's partial derivatives by an orbital rotation and by the CI vectors | #5642 | [notes/soc_partials.md](notes/soc_partials.md) |
| `soc_tangent` | A coupling's total derivative along a nuclear direction | #5649 | [notes/soc_tangent.md](notes/soc_tangent.md) |
| `soc_adjoint` | The nuclear gradient of a coupling and of a spin-orbit level, one Z-vector solve each | #5653 | [notes/soc_adjoint.md](notes/soc_adjoint.md) |
| `pvp_property` | The small-component property integrals `⟨∂ₐμ\|r_c\|∂_bν⟩` and `⟨∂ₐμ\|EFG_cd(C)\|∂_bν⟩` | #5644 | [notes/pvp_property.md](notes/pvp_property.md) |
| `property` | The dipole and the EFG under the X2C and DLU picture change | #5650 | [notes/property.md](notes/property.md) |
| `scalar2e` | One-centre scalar small-component two-electron integrals of an atom | #5645 | [notes/scalar2e.md](notes/scalar2e.md) |
| `amf_x2c` | The atomic spin-free two-electron picture-change correction (amfX2C-style), one atom's block, then in a molecule | #5651, #5654 | [notes/amf_x2c.md](notes/amf_x2c.md) |

Four of the round's issues built no module and are notes beside its
references: `heavy` (#5637, [notes/heavy.md](notes/heavy.md)),
`spin_states`' new cases (#5639, [notes/spin_states.md](notes/spin_states.md)),
`soc_harness` (#5643, [notes/soc_harness.md](notes/soc_harness.md)) and
`soc_heavy` (#5652, [notes/soc_heavy.md](notes/soc_heavy.md)).

The round's heavy elements stop at the 5th row (I): a 6th-row atom brings
f shells into a relativistic set, past the l to which `pvp_gradient` was
checked against PySCF (d, on Br), so none is in the round.

Milestone 122's round, declared by #6161, goes to the 6th row (TlH, AuH,
Tl, Au) and to two components; the verdict above does not cover it yet:

| Module | What | Issue | Notes |
|--------|------|-------|-------|
| `spinor_x2c` | The two-component one-electron X2C core Hamiltonian with spin-orbit coupling, point and Gaussian nuclei | #6164 | not yet landed |
| `spinor_dlu` | The two-component X2C decoupled atom by atom, with the X2C-AMFI screening | #6171 | not yet landed |
| `spinor_dlu_gradient` | The nuclear gradient of the two-component DLU core Hamiltonian at a complex density | #6176 | not yet landed |
| `spinor_jk` | The fitted Coulomb and exchange matrices of a complex two-component density | #6165 | not yet landed |
| `ghf` | The two-component SCF over a complex core Hamiltonian, with fractional occupations | #6172 | not yet landed |
| `ghf_gradient` | The nuclear gradient of the two-component SCF | #6179 | not yet landed |
| `spinor_ci` | A small configuration interaction over spinors | #6173 | not yet landed |
| `soc_sa_tangent` | A coupling's and a level's derivative along a direction, over SA-CASSCF orbitals | #6174 | not yet landed |
| `soc_sa_adjoint` | The nuclear gradient of a coupling or a level over SA-CASSCF orbitals, one Z-vector solve each | #6177 | not yet landed |
| `gaussian_nucleus_gradient` | First nuclear derivatives of V and p·Vp for Gaussian nuclei, contracted with a matrix | #6169 | not yet landed |
| `gaussian_nucleus_hessian` | Second nuclear derivatives of V and p·Vp for Gaussian nuclei, contracted with a matrix | #6170 | not yet landed |
| `dlu_gaussian_derivatives` | The DLU gradient and Hessian with Gaussian nuclei | #6175 | not yet landed |

## The molecules and the harness

`reference/data/molecules.json` is the one table both sides read: water,
H2S, HBr, HI, TlH, AuH, formaldehyde and thioformaldehyde at experimental
equilibria (Huber and Herzberg's r_e for HI, 1.60916 Å, TlH, 1.8702 Å, and
AuH, 1.52385 Å, the last two as the NIST WebBook tabulates them), turned by
one fixed rotation and shifted so no atom lies on an axis or a coordinate
plane, and the atoms O and S (triplets) and Br, I, Tl and Au (doublets) at
the origin. Bohr, with each
entry's charge and multiplicity, in `order`; `sets` says which molecules
each basis set runs.

A case has two axes. The set (`molecules::BasisName`, `common.mole`'s
`basis=`): **cc-pVDZ** as `data/basis/cc-pVDZ.json` carries it (milestone
103's eight molecules; it stops at Kr), **x2c-SVPall** (#5635; HBr, HI, I,
and from #6161 TlH, AuH, Tl and Au) and **x2c-SVPall-2c** (#6161; the same
and Br), which adds p and d primitives and functions to x2c-SVPall and is
contracted for two-component use. Both are the Basis Set Exchange's
documents for H, Br, I, Au and Tl only, in `reference/data/basis/`, fetched
with `tools/basis/bse_download.py x2c-SVPall x2c-SVPall-2c --elements
H,Br,I,Au,Tl` (the container reached BSE, so no bundled copy was used).
Their d and f shells are `gto_spherical`, their s and p plain `gto`, so
`fb_io::basis` reads them; they are read by path
(`fb_io::basis::read_basis`), never added to `data/basis/`, and so come
back unnamed and have no SAD stamps. The highest l is d on Br and I, f on
Au and Tl. Functions, contracted / uncontracted:

| | HBr | HI | TlH | AuH |
|---|---|---|---|---|
| x2c-SVPall | 37 / 81 | 41 / 112 | 67 / 189 | 71 / 191 |
| x2c-SVPall-2c | 43 / 102 | 55 / 147 | 94 / 240 | 98 / 242 |

The form
(`Contraction`): the document's shells (`contracted`) or the same set
uncontracted (`uncontracted`: every distinct exponent of each l its own
one-primitive shell of coefficient 1, l ascending, tightest first).
`TestMolecule::basis_in(set, contraction)` places a molecule in a case,
`basis(contraction)` in cc-pVDZ as before; a case's reference files are
`<name>_<contraction>` in cc-pVDZ and `<name>_<set>_<contraction>` in the
others, the set lowercased (`hi_x2c-svpall-2c_contracted`;
`TestMolecule::case`, `TreeMole.case`).
`reference/data/constants.json` is PySCF's speed of light,
`LIGHT_SPEED`, which every test reads.

**The fitting sets**, for J and K, are one per orbital set, whichever its
form: the carried cc-pVDZ-JKFIT for cc-pVDZ (it has no g shell, so Br's
3d exchange is 0.67 hartree off in it: `notes/rhf.md`'s
def2-universal-JKFIT is the better one for HBr), and for the x2c sets the
generated acCD documents `reference/data/basis/<set>-acCD.json`,
`fb_stamps::accd::contracted_shells` of the contracted set at a candidate
threshold of 1e-6 and a contraction threshold of 1e-4. Both sides read the
one document: `TestMolecule::aux_in(set)` in Rust, `common.aux(name,
basis)` (a `TreeMole`) and `common.aux_basis(name, basis)` (for PySCF's
`density_fit(auxbasis=...)`) in Python. They hold 15 functions on H and,
in x2c-SVPall and x2c-SVPall-2c, 170 and 181 on Br, 186 and 233 on I, 392
and 504 on Au, 358 and 479 on Tl, through l = 4 on Br and I and 6 on Au and
Tl. After a change of an orbital document, in this order:

```bash
cargo test --locked --test harness -- --ignored write_fitting_sets
OMP_NUM_THREADS=2 uv run --group tools reference/molecules.py
```

`tests/harness.rs` is what proves the map from PySCF to the tree: S, T and
V of every case from `fb-integrals-host` against PySCF's `int1e_ovlp`,
`int1e_kin` and `int1e_nuc` through `reference/common.py`, contracted and
uncontracted, within 1e-10 of each matrix's largest element. At #5447 the
largest error was 2.4e-15 (formaldehyde's contracted V); the uncontracted
sets' worst was below that. At #5635 x2c-SVPall's largest was 1.1e-15
(I's contracted V; HI uncontracted, n = 112, 7.8e-16), so the tight I
exponents (s to 2.0e6) cost no digits. At #6161 the 6th row's and the 2c
set's largest was 4.1e-14 (AuH's uncontracted V in x2c-SVPall-2c, n = 242).

It holds each generated fitting set's `(P|Q)` to PySCF's `int2c2e` at the
same bar: the largest error is 8.0e-11 (TlH, x2c-SVPall-2c). An acCD
function is a contraction whose terms cancel (their magnitudes sum to up to
4.5e6 times the integral on Au), which puts either side's double-precision
rounding just under the bar. **One class of elements is not held to `int2c2e`**: the s functions
of two different atoms, where libcint's own primitives are good to only
7e-14 relative and PySCF's contracted elements are off by up to 5.9e-10
(AuH) from the closed form summed in extended precision; that closed form
is the committed reference there (`molecules.py`'s `fitting_metric`), and
the crate agrees with it to about 3e-12. A fitted PySCF energy carries the same
noise. The harness also checks that every fitting metric has a Cholesky
factor, that the committed fitting sets are what `fb_stamps::accd`
generates, and that both x2c sets are within `pvp`, `pvp_gradient` and
`pvp_hessian`'s `MAX_MOMENTUM` (9, 8 and 8) and `host_scf`'s orbital and
auxiliary limits (4 and 8).

`linalg`'s unit tests hold `eigh_generalized` on a seeded random symmetric
A and positive-definite S at n = 50 to `‖A C − S C ε‖_F ≤ 1e-12 ‖A‖_F` and
`‖Cᵀ S C − 1‖_F ≤ 1e-12` (2.8e-15 and 1.5e-14 at #5447), and
`eigh_hermitian` on a seeded random Hermitian A at n = 48 to
`‖A C − C ε‖_F ≤ 1e-12 ‖A‖_F` and `‖C† C − 1‖_F ≤ 1e-12` (2.9e-15 and
1.4e-14 at #5635).

## Adding a module's reference and test

1. **The generator** is `reference/<module>.py`. It starts with
   `import common` (the script's directory is on `sys.path` when it is run
   by path; `common` pins BLAS and OpenMP to two threads before numpy
   loads, a caller's `OMP_NUM_THREADS` winning), then for each molecule it
   needs:

   ```python
   tree = common.mole("hi", "uncontracted", basis="x2c-SVPall")
   # TreeMole: .mol, .order, .norms, .case ("hi_x2c-svpall_uncontracted")
   h = some_pyscf_quantity(tree.mol)  # PySCF's AO order and norms
   common.save(f"<module>/{tree.case}_h", tree.to_tree(h))
   ```

   `common.mole` builds PySCF's `Mole` from `molecules.json` over the
   tree's basis file for `basis` (`common.BASES`: `cc-pVDZ`, the default,
   `x2c-SVPall` or `x2c-SVPall-2c`; never PySCF's builtin set of the name, whose
   contractions can differ), spherical, in bohr, with the entry's charge
   and spin; `kwargs` go to `gto.M`. `common.molecule_names(basis)` is
   the molecules a set runs. `TreeMole.to_tree(array, axes=...)` carries
   each AO axis (default: the last two) to the tree's order and
   normalization, `from_tree` back, for a tree quantity PySCF must read.
   `common.save` writes column-major float64 under `reference/data/`,
   `common.write_json` a sorted JSON beside it; `common.light_speed()` is
   the c to use. Keep the data small: pre-commit's large-file limit is
   3 MB a file, and each module's own subdirectory of `reference/data/`
   holds its files. Print each run's time, for the PR.
2. **The test** is `tests/<module>.rs` (or unit tests in the module). It
   reads the same molecule with `fb_relativistic::molecules::load(name)`,
   places it with `.basis_in(BasisName::X2cSvpAll, Contraction::Uncontracted)`
   (or `.basis(contraction)` for cc-pVDZ; primitive normalized, as
   `fb-integrals-host` takes it), reads the reference with
   `molecules::read_reference(&format!("<module>/{}_h", test.case(set, contraction)))`
   (an `NpyArray`, data column-major) and `molecules::light_speed()` for c,
   and holds the module's result to its issue's bar. `linalg::unpack_lower`
   turns a host integral's packed triangle into the full matrix.
3. **The notes**, `notes/<module>.md`, the module's account: what was
   built, the bar and the largest error seen, and the run times.

## The conventions `common.py` settles

- **AO order**: atom by atom, each atom's shells in the document's order,
  one shell per coefficient column, each shell's `2l + 1` real solid
  harmonics `m = -l..l` (p as x, y, z), which is PySCF's order within a
  shell. PySCF sorts an atom's shells by l; cc-pVDZ's and the x2c
  sets' documents already are, so for these sets the map is the identity, but
  `common.mole` finds it shell by shell rather than assuming it.
- **Normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives; an uncontracted
  shell has `d = 1`. cc-pVDZ's published contractions are normalized to
  within 5e-7, which the harness's 1e-10 bar still resolves;
  x2c-SVPall's are not normalized at all (`|d − 1|` up to 0.75 on I, 0.41
  on Br), so its harness cases are what show the `d` scaling right.
- **Units**: bohr and hartree; c is PySCF's `LIGHT_SPEED`, 137.03599967994.
