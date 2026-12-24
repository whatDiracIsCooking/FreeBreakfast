# relativistic — spin-free X2C and spin-orbit coupling, on the host

The relativistic milestones' prototypes (103, 107 and 122): the spin-free
exact two-component (X2C) one-electron Hamiltonian, its diagonal local
unitary (DLU) approximation and their nuclear gradients and the DLU's
Hessian, a Gaussian nucleus, the spin-orbit couplings (one- and
two-electron, atomic mean-field, and under the X2C picture change), the
spin-orbit states and the nuclear gradient of a coupling and of a level,
the picture-changed dipole and field gradient, the atomic spin-free
two-electron picture-change correction, spin-orbit coupling in a
two-component SCF, and the couplings' gradient over orbitals shared by
singlets and triplets. Plain Rust over the rebuild's device-free crates
(`fb-core`, `fb-basis`, `fb-io`, `fb-integrals-host`, `fb-stamps`), with
faer for the dense eigenproblems: no GPU, no kernel library, no CMake
target. Every module is checked against a committed PySCF reference.

A cargo package of its own outside the workspace (`fb-relativistic`), so
neither gate builds it. It is developed in the `gpu-combined` cloud
environment (`devtools/gpu-combined.sh`), which carries cargo and PySCF.

## The verdict (#5461, #5655, #6181)

Every prototype met its bar or, where a bar as written could not be met,
the note says why and what holds instead; the measurements below say what
ports. Milestone 103's verdict: the DLU core Hamiltonian and its
response-free gradient, the atomic X2C and AMFI blocks as per-element
stamps, and a `[soc]` step whose default operator is AMFI. Milestone
107's adds the DLU's Hessian, a Gaussian nuclear model, the spin-orbit
states, X2C-AMFI as the `[soc]` operator under the relativistic core
Hamiltonian, the nuclear gradient of a coupling and of a level, and the
picture-changed field gradient; the two-electron scalar correction is
not ported. Milestone 122's is in [its own section](#milestone-122-what-is-new):
it adds the CASSCF averaged over two spins with its couplings' gradient and
the two-component SCF with its gradient, and needs no port for the Gaussian
nucleus' derivatives. Every number in this section is quoted from the module's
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
| **Milestone 122** | | | | |
| [`spinor_x2c`](notes/spinor_x2c.md) | two-component `h` vs PySCF's `GHF.x2c1e`; `pV×p = 0` vs `x2c`; time reversal | 1e-8; 1e-10; 1e-12 | 2.1e-12 (HI, Gaussian); 3.5e-11 (HI, Gaussian); 1.1e-15 | 5 s |
| [`spinor_dlu`](notes/spinor_dlu.md) | `h` vs numpy from PySCF's atoms, bare; screened; time reversal | 1e-8; 1e-8; 1e-12 | 3.1e-12 (HI); 7.0e-15 (HBr); 4.6e-16 | 3 s |
| [`spinor_dlu_gradient`](notes/spinor_dlu_gradient.md) | vs a central difference, bare or screened; spin-free vs `dlu_gradient` | 1e-7; 1e-11 | 2.2e-10 (HI); 1.1e-16 | 23 s |
| [`spinor_jk`](notes/spinor_jk.md) | fitted J and K of a complex density vs PySCF; a closed-shell pair vs `host_scf` | 1e-10; 1e-13 | 1.4e-13 (water, K); 0 | 35 s |
| [`ghf`](notes/ghf.md) | the energy vs PySCF's GHF; the worst spinor energy; Kramers pairs | 1e-8; 1e-6; 1e-8 hartree | 2.0e-9 (HI); 4.7e-8 (HI); 2.4e-10 | 27–51 s |
| the same on TlH | the energy vs PySCF | none | 2.6e-6: the set's conditioning, not the SCF's | by hand |
| [`ghf_gradient`](notes/ghf_gradient.md) | vs a difference of the energy; spin-free core vs `rhf_gradient`; two-electron part at a random density | 1e-6; 1e-9; 1e-7 | 5.3e-7 (HI); 1.0e-11; 7.2e-11 | 170–483 s; HI by hand, 27 min |
| its sum rules | translation; rotation, formaldehyde and HBr, of the largest element | 1e-8 | 4e-11; 3.7e-9 | |
| its rotation sum on HI | in hartree, **not** of the largest element, where it misses 1e-8 at 3.2e-7: rounding in `spinor_dlu`'s atom solve, not the gradient | 1e-8 hartree | 6.2e-10 hartree | by hand |
| [`spinor_ci`](notes/spinor_ci.md) | every level vs a Fock-space matrix, HBr | 1e-10 hartree | 8.6e-12 | 0.3 s |
| [`spinor_heavy`](notes/spinor_heavy.md) (no module) | vs PySCF's GHF: the ²P splittings of Br and I; of Tl; HBr's energies; its spinor energies | 0.5 cm⁻¹; 0.5 cm⁻¹; 1e-8; 1e-6 hartree | 5.4e-4; 4.6e-2; 7.7e-10; 1.7e-8 | 102–155 s; Tl by hand, 13 min |
| its HI, TlH, AuH | the energies vs PySCF | none | 5.5e-8; 8.9e-5; 1.1e-4: over the molecular decoupling, a different amount at each distance | by hand, 52 min |
| [`sa_harness`](notes/sa_harness.md) (no module) | SA-CASSCF points over two singlets and two triplets: the gradient's norm; the differenced `dE_I/dt` vs PySCF's | 1e-10; 1e-6 | 2.2e-13; 1.0e-8 | 206 s a write |
| [`sa_response`](notes/sa_response.md) (no module) | the forward responses vs the harness, `dC/dt`, `dc_I/dt`, `dE_I/dt`; transposed vs forward | 1e-6; 1e-9 | 1.1e-10, 4.5e-10, 4.5e-8; 1.4e-11 | 160 s a write |
| [`soc_sa_tangent`](notes/soc_sa_tangent.md) | (a) vs the harness' totals: couplings; levels | 1e-6 | 3.4e-10; 1.0e-8 | 2.7 s |
| [`soc_sa_adjoint`](notes/soc_sa_adjoint.md) | (b) vs the tangent, `T + V`; the rotation sum rule | 1e-8 | 2.0e-11; 3.0e-11 | 6.4 s with the next; `--adjoint` 49 s |
| its DLU core and X2C-AMFI (#6180) | (a) the tangent vs the totals; (b) vs the tangent | 1e-6; 1e-8 | 9.4e-8; 6.8e-9 (the lowest level; the couplings 2.7e-10) | |
| [`gaussian_nucleus_gradient`](notes/gaussian_nucleus_gradient.md) | V and `p·Vp` vs a central difference; the point limit | 1e-7; 1e-11 | 5.3e-10; 4.8e-15 | 10.2 s |
| [`gaussian_nucleus_hessian`](notes/gaussian_nucleus_hessian.md) | vs the second difference; the point limit | 1e-6; 1e-10 | 5.4e-9; 6.4e-13 (both HBr) | 53 s |
| [`dlu_gaussian_derivatives`](notes/dlu_gaussian_derivatives.md) | the DLU gradient; its Hessian; both vs a difference | 1e-7; 1e-6 | 1.4e-10; 1.1e-12 (both HBr) | 4–5 s |
| [`heavy6`](notes/heavy6.md) (no module) | TlH, AuH: `p·Vp`, `pV×p`; `x2c`, `dlu`; `dlu_gradient` vs the difference | 1e-10; 1e-8; 1e-7 | 1.3e-12; 6.5e-12; 3.7e-10 | 149 s |
| [`so2e`](notes/so2e.md)'s `contract` (#6163) | vs `one_center`; a synthetic atom with f shells vs PySCF | 1e-13; 1e-10 | 3.9e-15; 2.3e-15 | I 39.5 s → 0.75 s, 3.5 GB → 17 MB |
| [`x2c_amfi`](notes/x2c_amfi.md) on Au and Tl (#6168) | the blocks vs numpy | 1e-8 | 7.1e-10 (Au); 3.3e-10 (Tl) | 1.2 s, 1.0 s a block |
| [`x2c`](notes/x2c.md), [`dlu`](notes/dlu.md) on Au and Tl (#6427) | molecular X2C; `AtomicX`; `Dlu`, vs PySCF | 1e-8 | 1.4e-9; 3.3e-12; 1.5e-12 | |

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
tolerance by a factor 3. #6167 explains it: HBr's is a cancellation
([below](#milestone-122-what-is-new)). In release the DLU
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
shell's relaxation under spin-orbit coupling (#6178 bears it out,
[below](#milestone-122-what-is-new)); the comparison between operators in
the same states is what the table is for. The spin-orbit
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

### Milestone 122: what is new

Three things: spin-orbit coupling inside the SCF, the couplings' gradient
over orbitals shared by singlets and triplets, and the reach to the 6th row
and to a finite nucleus' derivatives. The decisions, each with its number:

| Question | Answer |
|----------|--------|
| Is spin-orbit coupling in the SCF worth a port, and from which element on? | **Yes** (#6668, #6670 and #6671). For the ²P splitting from Br, the lightest tested; for a closed-shell bond from the 6th row (`notes/spinor_heavy.md`) |
| Which contraction does it need? | x2c-SVPall-2c, used contracted: uncontracting it moves the SCF's splittings from 3738.2 to 3750.1 cm⁻¹ (Br), 7736.2 to 7807.4 (I) and 7711.7 to 7553.5 (Tl). The spin-free x2c-SVPall contraction was not run (`notes/spinor_heavy.md`) |
| Is the couplings' gradient over shared orbitals ready to port? | **Yes**, in three steps (#6462 to #6464): `fb-mcscf` has the solve for one spin and needs a CI sector a spin |
| Do the X2C operators get a `[soc]` gradient? | **Yes**, X2C-AMFI under the DLU: its total derivative is now checked |
| Do the Gaussian nucleus' derivatives matter? | **No** for a geometry or a frequency through I: 1.35e-5 bohr and 0.005 cm⁻¹ on HI (`notes/dlu_gaussian_derivatives.md`). No port of their own |
| How far into the 6th row does the DLU gradient hold? | To Tl. Plan with 1e-5 hartree/bohr for HBr, HI and TlH, and **5e-5 for AuH**, past a 1e-5 tolerance (`notes/heavy6.md`) |

**Spin-orbit coupling in the SCF** (`spinor_x2c`, `spinor_dlu`, `spinor_jk`,
`ghf`, `spinor_ci`, `ghf_gradient`). A general Hartree–Fock over complex
spinors, on the two-component X2C Hamiltonian decoupled atom by atom and
screened by the X2C-AMFI blocks.

- **No Kramers restriction is needed** for closed shells with a wide gap:
  from an even guess the density's time-reversal-odd part is at most
  3.4e-9, and a polarized guess reaches the same energy within 4.3e-11
  hartree (`notes/ghf.md`).
- **The cost over an RHF** is one Coulomb and six exchange builds an
  iteration (`notes/spinor_jk.md`). On TlH, 94 functions, the 15 Fock builds
  took 3.0–6.7 s beside 276–319 s for the fit, `h` and the RHF, in debug
  (`notes/ghf.md`).
- **The atom-by-atom decoupling** moves an element of `h` by at most
  4.6e-4 (HBr), 1.2e-3 (HI) and 4.5e-3 hartree (TlH)
  (`notes/spinor_dlu.md`).
- **Its gradient is exact for its energy** to 5.3e-7 of the largest element
  (HI), bare or screened. Followed to zero in x2c-SVPall-2c, it puts r_e at
  3.0290 bohr bare and 3.0284 screened for HI (1.6029 and 1.6025 Å), and at
  3.5159 and 3.5203 for TlH (1.8605 and 1.8629 Å)
  (`notes/ghf_gradient.md`). The energy fits below give 3.0289 and 3.0282,
  3.5158 and 3.5219 (`notes/spinor_heavy.md`): bare the same to 1e-4 bohr,
  screened not for TlH. The likely source is the screening's density, the
  nonrelativistic SAD in `tests/ghf_gradient.rs` and the atom's own spin-free
  X2C run in the fits: the first screens too little in the contracted 2c set
  (3.6 % against 4.6 % for Tl 6p, `notes/x2c_amfi.md`). Not tested by
  exchanging the two.
- **The Hamiltonian is not quite rotation invariant.** An atom's `X` and `R`
  should be `a + b L·σ` between two shells of one l. `spinor_dlu` solves the
  atom as one matrix, and rounding leaves I's off that by 2.6e-7 and 6.8e-7.
  HI's energy then depends on its orientation, by 6.2e-10 hartree in the
  gradient's rotation sum; with `X` and `R` projected it is 2.2e-14
  (`notes/ghf_gradient.md`).

**The first order against the SCF** (`notes/spinor_heavy.md`; the ²P
splitting, cm⁻¹, screened, x2c-SVPall-2c uncontracted, the first order in
spin-free X2C orbitals):

| | first order | SCF | experiment |
|---|---|---|---|
| Br | 3279.2 | 3750.1 | 3685.24 |
| I | 6664.2 | 7807.4 | 7603.15 |
| Tl | 4855.6 | 7553.5 | 7792.7 |

The first order is 11 %, 12 % and 38 % low; the SCF is within 2 %, 3 % and
3 %, with no correlation and double-zeta sets, so the agreement is no bar.
**Most of what the first order misses is not higher order.** It is the
orbitals' response, linear in the coupling, which a first order with response
would carry. What is left for the SCF alone is 2 %, 5 % and 20 % of the
first-order splitting for Br, I and Tl. In uncontracted cc-pVDZ, Br's
two numbers are 18.9 and 17.5 cm⁻¹ above the milestone's trial: the error of
a fitting set made for the contracted functions. I's are within 2.9 of it.

**Closed-shell hydrides**, x2c-SVPall-2c contracted, screened, against the
spin-free X2C (the cubic through four energies 0.05 bohr apart; PySCF's
numbers, over the molecule's decoupling):

| | HBr | HI | AuH | TlH |
|---|---|---|---|---|
| r_e, bohr | 2.6552 | 3.0282 | 2.9359 | 3.5219 |
| Δr_e, bohr | +0.0008 | +0.0049 | −0.0233 | −0.0534 |
| Δk | −0.3 % | −1.6 % | +0.3 % | +2.7 % |
| energy lowering, hartree | 0.04444 | 1.10475 | 17.84871 | 21.56031 |
| atom by atom, its error in r_e, bohr | 4.3e-5 | 8.3e-5 | −2.3e-4 | 8.9e-5 |
| atom by atom, its error in the energy, hartree | 2.8e-5 | 2.7e-5 | 9.6e-6 | 9.9e-6 |

The first order gives a closed shell none of this. The lowering is nearly all
the core's. **For a heavy molecule's geometry the atom-by-atom decoupling is
the one to use**: its error is at least fourteen times below what coupling does
to the same r_e or k (five times for AuH's k), and an atom's `X` and `R` are
the same at every distance. The crate's molecular energies are off PySCF's
by up to 8.9e-5 (TlH) and 1.1e-4 hartree (AuH), differently at each
distance, which puts TlH's k at 0.0581 for 0.0816. The likely cause is
rounding at `cond(S)` = 4e12; it was not isolated (#6665).

**The orbitals matter before any of that** (`notes/x2c_amfi.md`, the
one-electron X2C splitting `(2l + 1) ζ / 2`, cm⁻¹). The second round's table
used nonrelativistic ones:

| Shell | nonrelativistic orbitals | spin-free X2C orbitals | the mean field removes, nonrelativistic / X2C orbitals |
|-------|------|------|------|
| Br 4p, x2c-SVPall uncontracted | 3377.9 | 3651.9 | 10.1 % / 9.7 % |
| I 5p, x2c-SVPall uncontracted | 5970.5 | 7247.2 | 7.0 % / 6.4 % |
| Tl 6p, x2c-SVPall-2c uncontracted | 3328.1 | 5274.6 | 5.3 % / 4.3 % |
| Tl 6p, contracted | 8935.2 | 5294.0 | 4.4 % / 3.6 % |
| Au 5d, x2c-SVPall-2c uncontracted | 13465.6 | 14032.2 | 17.6 % / 16.9 % |
| Au 5d, contracted | 17653.1 | 14212.4 | 16.1 % / 15.6 % |

(At a nonrelativistic density.) **To first order**, then: relativistic
orbitals are not optional in the 6th row (+58 % on Tl), and with them the
contracted 2c set agrees with the uncontracted one (5294.0 against 5274.6),
where nonrelativistic orbitals in it are far off (8935.2). The p
shells' screening keeps falling with Z, a little slower than 1/Z; a d
shell's does not follow it. In the contracted 2c set the blocks want an X2C
density: a nonrelativistic one screens 1 to 2 points too little.

**Couplings over shared orbitals** (`soc_sa_tangent`, `soc_sa_adjoint`).
SA-CASSCF(4,3) over two singlets and two triplets of formaldehyde and
thioformaldehyde. One Z-vector solve gives the whole gradient of a coupling
or a level, as over the CASCI in RHF orbitals. The scalar's own pieces do not
know which orbitals they are over; only the solve changes. The core
Hamiltonian enters by the solve and by its derivative alone, so the DLU's
takes the place of `∂T + ∂V`. On thioformaldehyde, AMFI over `T + V` against
X2C-AMFI over the DLU (`notes/soc_sa_adjoint.md`):

| | (S₀, T₁), `T + V` | DLU | (S₁, T₂), `T + V` | DLU |
|---|---|---|---|---|
| coupling, cm⁻¹ | 171.27 | 168.73 | 164.68 | 162.18 |
| `dSOC/dR`, C along x, cm⁻¹/bohr | −13.34 | −13.04 | −16.95 | −16.61 |

The coupling falls by 1.5 % and the gradient's norm by 2.3 % and 1.9 %; the
missing two-electron term matters far more (215.15 and 204.49 cm⁻¹ without
it). `notes/soc_sa_adjoint.md` maps the solve onto `fb-mcscf`'s Z-vector
term by term and lists the five things that lacks for two spins.

**The DLU in the 6th row** (`notes/heavy6.md`; contracted x2c-SVPall, as the
HBr and HI table above):

| Molecule | relativistic RHF shift | ΔE `Dlu` | max \|Δg\| `Dlu` at r_e | \|Δg\| to plan with |
|----------|------|------|------|------|
| HBr | −46.334818 | +2.78e-5 | 1.41e-7 | 1e-5 |
| HI | −387.509274 | +2.73e-5 | 3.34e-6 | 1e-5 |
| TlH | −3928.671089 | +9.0e-6 | 6.1e-8 | 1e-5 |
| AuH | −3481.601087 | +7.2e-6 | 3.47e-5 | 5e-5 |

This settles the second round's open question. The error does not follow Z.
It is the slope of the decoupling's energy error along the bond, and that
passes through zero close to HBr's and TlH's bond lengths: 0.3 bohr either
side of r_e HBr's is 1e-5, as large as HI's. So the small numbers at r_e are
cancellations. AuH's is not near a zero.

**The Gaussian nucleus' derivatives** (`notes/dlu_gaussian_derivatives.md`;
Gaussian less point, each at its own SCF density):

| | HBr | HI |
|---|---|---|
| energy, hartree | +1.609e-2 | +1.784e-1 |
| gradient along the bond, hartree/bohr | +1.15e-6 | +2.96e-6 |
| bond length, bohr | −4.0e-6 | −1.35e-5 |
| harmonic wavenumber, cm⁻¹ | −0.004 | −0.005 |

The energy's change is the atom's own. Nearly all of the gradient's comes
through the density: with the Gaussian Hamiltonian and the *point* charges'
derivative integrals it is wrong by 1.0e-8 hartree/bohr (HI). The nuclear
repulsion keeps the point formula, exact for any molecule.

**Gold and thallium cost the X2C digits, and got them back**
(`notes/x2c.md`, `notes/x2c_amfi.md`). Their uncontracted p sets are all but
dependent, `cond(S)` 6.6e12 (Au) and 4.2e12 (Tl), and `R` formed as a product
of dense matrices put the molecular `h` 2.6e-7 and 9.8e-8 of its largest
element off PySCF, past the 1e-8 bar. In S's eigenbasis it is 1.4e-9 and
6.0e-10, and the X2C-AMFI blocks 7.1e-10 and 3.3e-10 (from 7.8e-8 and
2.5e-8). #6168 found it and mended the atomic blocks; the molecule's modules
were #6427, filed and fixed inside the milestone. #5537 has to form `R` so.

**The full suite on the merged tree**: `cargo test --locked` passes 175 tests,
none failed, 12 ignored, in 399 s on 4 cores in debug, after a build of 35 s.
Clippy with `-D warnings` and `cargo fmt --check` are clean. The 12 ignored
are run by hand (long cases, a note's measurements, the writer of the fitting
sets) and were not part of that run.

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
| **Milestone 122** | | | |
| a CASSCF averaged over several spins (`sa_harness`) | `fb-mcscf`'s optimizer, a second CI sector; `[casscf]` | — | [#6462](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6462) |
| its Z-vector and gradient (`sa_response`, `soc_sa_adjoint`'s map) | `fb-mcscf`'s `relaxed_hessian`, `zvector` and `gradient`, a sector a spin | #6462 | [#6463](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6463) |
| couplings, levels and their gradient over it, with the X2C-AMFI operator (`soc_sa_tangent`, `soc_sa_adjoint`) | the `[soc]` step and its gradient | #5542, #5971, #5973, #6463 | [#6464](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6464) |
| the two-component DLU core Hamiltonian, screened by the X2C-AMFI blocks (`spinor_dlu`) | `fb-stamps`' two-component `X`, `R` an element; the core Hamiltonian's step in `fb-steps` | #5536, #5537, #5541, #5971 | [#6668](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6668) |
| the two-component SCF (`ghf`, `spinor_jk`) | a `[ghf]` step over `fb-scf`, closed shells | #6668 | [#6670](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6670) |
| its nuclear gradient (`ghf_gradient`, `spinor_dlu_gradient`) | the gradient steps under `[ghf]` | #5540, #5542, #6668, #6670 | [#6671](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/6671) |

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
continue to I (`notes/heavy6.md` says why); still under a ~1e-5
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
  keeps point nuclei. Its derivatives were not built then, so #5968 refuses
  a gradient or a Hessian with it; milestone 122 built them.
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
  (6.3e-9, HBr, `notes/soc_integral_gradient.md`) but their total derivative
  was not, so they are refused there; milestone 122 checked X2C-AMFI's.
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

**Milestone 122's pieces.**

- **The CASSCF over several spins and its couplings' gradient: ported**
  (#6462 to #6464), in the order of what blocks what. There are no
  orbitals shared by singlets and triplets in the workspace, so the
  optimizer comes first; then the Z-vector and the gradient's densities take
  a CI sector a spin; then `[soc]` reads the states. #5973 stays as it is,
  over the CASCI in RHF orbitals: the scalar's pieces are written once there.
- **The X2C-AMFI operator's gradient: with #6464**, and #5973 need no longer
  refuse it once #5542 and #5971 are in (a comment there says so). Checked
  to 9.4e-8 against the differenced totals and 6.8e-9 against the tangent
  (`notes/soc_sa_adjoint.md`).
- **The two-component SCF and its gradient: ported** (#6668, #6670 and #6671), for
  the bonds of the 6th row: −0.0233 bohr in AuH and −0.0534 in TlH, against
  +0.0049 in HI (`notes/spinor_heavy.md`). The port is of closed shells; the
  atoms' splittings, which argue for it from Br on, need fractional
  occupations and `spinor_ci`, and those stay here. Two things to do
  otherwise than the prototype:
  - solve `spinor_dlu`'s atom per κ, or project `X` and `R` onto
    `a + b L·σ`, so that the energy does not depend on the molecule's
    orientation (`notes/ghf_gradient.md`);
  - take the screening at an X2C density in a contracted 2c set, where the
    nonrelativistic SAD of #5971's blocks removes 3.6 % of Tl 6p's splitting
    for 4.6 % (`notes/x2c_amfi.md`).
- **The Gaussian nucleus' derivatives: no port of their own.** They are worth
  1.35e-5 bohr on HI's bond (`notes/dlu_gaussian_derivatives.md`). When
  #5540's and #5969's passes exist, one exponent and one factor a nucleus
  makes them exact, so #5968 then lifts its refusal rather than keep it (a
  comment there says so).
- **The DLU to the 6th row: nothing to add.** #5541 and #5542 stand; their
  error on AuH, 5e-5 hartree/bohr, is documented, not mended
  (`notes/heavy6.md`). `AtomicX`'s, 1.12e-5 there, would cost the molecule's
  `R` and its response.
- **The atomic X2C (#5537): `R` in S's eigenbasis**, as `atomic` forms it
  since #6168, not as a product of dense matrices (`notes/x2c_amfi.md`).
- **The AMFI blocks (#5538): over `so2e::contract`**, not `one_center`: for I
  0.75 s and 17 MB against 39.5 s and 3.5 GB, the same to 3.9e-15
  (`notes/so2e.md`).

Not filed, and kept here: `spinor_x2c` (the molecular decoupling, what
`spinor_dlu` is measured against); `spinor_ci`; and the references with no
module (`sa_harness`, `sa_response`, `heavy6`), which move under
`tests/data/` as the ports need.

### What was not done, and stays out

- **The two-electron picture change beyond its spin-free Coulomb part**:
  `amf_x2c` is amfX2C restricted to the spin-free Dirac–Coulomb
  interaction, one decoupling per atom, at a fixed atomic density; no
  Gaunt or Breit term. The four-component comparisons it named gave no
  molecular energy: HBr's DHF in uncontracted cc-pVDZ did not converge,
  HI's had not converged after 612 s, and I⁻'s in uncontracted x2c-SVPall
  converges near −4658.6 hartree, which is not a Dirac–Hartree–Fock energy
  of iodine (`notes/amf_x2c.md`; not investigated).
- **Finite nuclei**: the Gaussian model alone, its derivatives of V and
  `p·Vp` but not `pV×p`'s. Nothing heavier than I was measured:
  `gaussian_nucleus::mass_number` has no Au or Tl
  (`notes/dlu_gaussian_derivatives.md`).
- **Property operators beyond the dipole and the field gradient**
  (hyperfine, the g-tensor), the spin-dependent part of the picture
  change of a property, and any property gradient.
- **DKH**: no Douglas–Kroll–Hess Hamiltonian of any order.
- **Intersystem crossing in [`experimental/aims`](../aims/README.md)**: the
  consumer of the shared-orbital couplings and their gradient. It runs one
  spin's states with the nonadiabatic coupling between them; hops between
  singlets and triplets by `s_IJ` are its own work, and it needs #6464 for
  a real molecule.
- **Two components past the SCF**: no CASSCF or correlation over spinors
  beyond the small CI, whose orbitals are the caller's; no two-component
  Hessian; no SCF gradient with Gaussian nuclei or fractional occupations
  (`notes/ghf_gradient.md`); no open-shell molecule (fractional occupations
  are an atom's average, and their energy is no state's, `notes/ghf.md`).
- **The first order with orbital response**, which would recover much of what
  the first order misses (`notes/spinor_heavy.md`): not built, so not ported.
- **The 6th row beyond Tl and Au**, and any bond of theirs but to H
  (`notes/heavy6.md`). `fb_stamps::sad_density` does not converge for Tl
  over the uncontracted 2c set (`notes/spinor_dlu.md`).
- Measured and not explained, or not met, inside the round and named in
  its notes: `pvp_hessian`'s H2S `p·Vp`
  check, rounding-limited at 5.8e-8 against its 1e-7 (a quieter reference
  differencing only the moved atom's terms is the idea); PySCF's CASCI
  gradient missing the adjoint's `dE_I` by 7.9e-6 of the largest, its
  CPHF's floor (`notes/soc_adjoint.md`); the harness's Richardson total
  against its unextrapolated value, 2.8e-4 relative against a 1e-6 bar,
  the quantity's own anharmonicity (`notes/soc_harness.md`); and
  `property`'s raw `c × 1e4` limit, 2.4e-7 on HI's EFG delta against
  1e-7, the physical `1/c²` term (`notes/property.md`).
- From milestone 122: the crate's molecular two-component decoupling is not
  smooth in the distance for TlH and AuH, its cause not isolated (#6665);
  `host_scf`'s contracted three-centre integrals take 12 min for Tl where the
  uncontracted take 18 s (#6666); Br's fitted splittings have no
  exact-integral run beside them in the crate
  (`notes/spinor_heavy.md`); TlH's two-component `h` is 4.5e-9 of its largest
  element from PySCF's, some 1e-5 hartree, which the 2c set's `cond(S)` of
  4.2e12 sets for both programs, so its SCF energy has no bar
  (`notes/spinor_x2c.md`, `notes/ghf.md`); the rotation between two states
  of one spin is zero by symmetry at the committed shared-orbital points,
  and was tried only off them, uncommitted (`notes/soc_sa_tangent.md`);
  `sa_harness.py --check` can miss its 1e-9 on another processor, by
  2.0e-8 on energy totals (`notes/sa_harness.md`); and uncontracted
  `p·Vp` Hessians lose digits to cancellation, 1.5e-10 on HBr
  (`notes/gaussian_nucleus_hessian.md`).
- Ideas, not needed by any bar: a refit of SNSO's `Q(p)` against
  X2C-AMFI (3.5 at Br, 3.7 at I here) over more elements and relativistic
  orbitals; the spin–spin part of a triplet's zero-field splitting; and a
  literature value for thioformaldehyde.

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

That round's heavy elements stop at the 5th row (I), before the f shells
of a relativistic 6th-row set.

Milestone 122's round, declared by #6161, goes to the 6th row (TlH, AuH,
Tl, Au) and to two components:

| Module | What | Issue | Notes |
|--------|------|-------|-------|
| `spinor_x2c` | The two-component one-electron X2C core Hamiltonian with spin-orbit coupling, point and Gaussian nuclei | #6164 | [notes/spinor_x2c.md](notes/spinor_x2c.md) |
| `spinor_dlu` | The two-component X2C decoupled atom by atom, with the X2C-AMFI screening | #6171 | [notes/spinor_dlu.md](notes/spinor_dlu.md) |
| `spinor_dlu_gradient` | The nuclear gradient of the two-component DLU core Hamiltonian at a complex density | #6176 | [notes/spinor_dlu_gradient.md](notes/spinor_dlu_gradient.md) |
| `spinor_jk` | The fitted Coulomb and exchange matrices of a complex two-component density | #6165 | [notes/spinor_jk.md](notes/spinor_jk.md) |
| `ghf` | The two-component SCF over a complex core Hamiltonian, with fractional occupations | #6172 | [notes/ghf.md](notes/ghf.md) |
| `ghf_gradient` | The nuclear gradient of the two-component SCF | #6179 | [notes/ghf_gradient.md](notes/ghf_gradient.md) |
| `spinor_ci` | A small configuration interaction over spinors | #6173 | [notes/spinor_ci.md](notes/spinor_ci.md) |
| `soc_sa_tangent` | A coupling's and a level's derivative along a direction, over SA-CASSCF orbitals | #6174 | [notes/soc_sa_tangent.md](notes/soc_sa_tangent.md) |
| `soc_sa_adjoint` | The nuclear gradient of a coupling or a level over SA-CASSCF orbitals, one Z-vector solve each; then under the DLU core Hamiltonian with X2C-AMFI | #6177, #6180 | [notes/soc_sa_adjoint.md](notes/soc_sa_adjoint.md) |
| `gaussian_nucleus_gradient` | First nuclear derivatives of V and p·Vp for Gaussian nuclei, contracted with a matrix | #6169 | [notes/gaussian_nucleus_gradient.md](notes/gaussian_nucleus_gradient.md) |
| `gaussian_nucleus_hessian` | Second nuclear derivatives of V and p·Vp for Gaussian nuclei, contracted with a matrix | #6170 | [notes/gaussian_nucleus_hessian.md](notes/gaussian_nucleus_hessian.md) |
| `dlu_gaussian_derivatives` | The DLU gradient and Hessian with Gaussian nuclei | #6175 | [notes/dlu_gaussian_derivatives.md](notes/dlu_gaussian_derivatives.md) |

Its other issues built no module. `sa_harness` (#6162,
[notes/sa_harness.md](notes/sa_harness.md)), `sa_response` (#6166,
[notes/sa_response.md](notes/sa_response.md)), `heavy6` (#6167,
[notes/heavy6.md](notes/heavy6.md)) and `spinor_heavy` (#6178,
[notes/spinor_heavy.md](notes/spinor_heavy.md)) are notes beside its
references. `so2e`'s `contract` (#6163), `x2c_amfi` on
Au and Tl (#6168) and `R` in S's eigenbasis in `x2c`, `dlu` and
`x2c_gradient` (#6427) are changes to the modules above, in their notes.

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
