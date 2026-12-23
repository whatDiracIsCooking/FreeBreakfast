# amf_x2c — the atomic spin-free two-electron picture-change correction (#5651)

`src/amf_x2c.rs`: for one atom, the spin-free Dirac–Coulomb two-electron
Fock matrix at the atom's density, folded to two components with the
atom's one-electron X2C decoupling, minus the untransformed two-component
one. After Knecht, Repisky, Jensen and Saue's amfX2C (J. Chem. Phys. 157,
114106 (2022)), restricted to the spin-free Coulomb interaction and to one
decoupling per atom. No SCF, no Gaunt or Breit term: the density is given
and the one-electron `X` and `R` of `atomic::atomic_x2c` are used.

## The factors, from the modified Dirac equation

Written out here before the code, and typed from this section twice:
once in `src/amf_x2c.rs`, once in `reference/amf_x2c.py`.

**The basis.** In the atom's uncontracted primitives `χ_μ` (real solid
harmonic Gaussians), the large component of a 4-spinor is `Σ_μ χ_μ c^L_μ`
and the small one `Σ_μ (σ·p / 2c) χ_μ c^S_μ` (the modified Dirac
equation, restricted kinetic balance), which is the basis `atomic` and
PySCF's `x2c` solve in: metric `[[S, 0], [0, T/2c²]]`. The one-electron
decoupling gives, per positive-energy orbital, `c^L = R c` and
`c^S = X c^L = X R c`, `c` the two-component coefficients.

**The densities.** For the spin-summed two-component density
`D = Σ_i n_i c_i c_iᵀ` (over the uncontracted primitives; `D = P D_c Pᵀ`
of the contracted functions' `D_c`, `P` the contraction):

```text
D^LL = R D Rᵀ,    D^SL = X D^LL = (D^LS)ᵀ,    D^SS = X D^LL Xᵀ
```

`D^LS = Σ_i n_i c^L_i c^Sᵀ_i = D^LL Xᵀ`.

**The overlap densities.** `σ·p = −i σ·∇`, so for two small functions of
the same spin, `((σ·p/2c) χ_μ)† (σ·p/2c) χ_ν = (1/4c²) [∇χ_μ·∇χ_ν +
i σ·(∇χ_μ × ∇χ_ν)]` (Dirac's identity). **Spin-free** drops every term of
the operator carrying a σ, on either electron, so a small pair is
`q ∇χ_μ·∇χ_ν`, `q = 1/(4c²)`, and the Coulomb interaction of a large and a
small pair is `q (∇μ·∇ν | λσ)`, of two small pairs `q² (∇μ·∇ν | ∇λ·∇σ)`
(the σσ product of the two electrons' cross terms is a spin-dependent
operator, dropped with the rest, though its exchange would leave a scalar
part). A large and a small function never share a component, so there is
no `(LS| ` overlap density: Dirac–Coulomb exchange between the L and S
blocks is `(LL|SS)`, never `(SL|SL)`.

**The integrals**, chemists' notation, over the primitives:

```text
(μν|λσ)                         ordinary ERI         (LL|LL)
G_μνλσ = (∇μ·∇ν | λσ)           scalar2e::Class::SsLl  (SS|LL)
H_μνλσ = (∇μ·∇ν | ∇λ·∇σ)        scalar2e::Class::SsSs  (SS|SS)
```

and the contractions `J[A]_μν = Σ_λσ (μν|λσ) A_λσ`,
`K[A]_μν = Σ_κλ (μκ|λν) A_κλ` (likewise `J_G`, `K_G`, `J_H`, `K_H` with
`G`, `H` in place of the ERI, `G`'s first pair the small one), and
`J^bra_G[A]_λσ = Σ_μν A_μν G_μνλσ`.

**The Fock blocks.** A closed-shell spin-free density is `½ D^XY δ_st` in
each spin block, so the two-electron Fock matrix is `J − ½ K` block by
block, over the modified basis:

```text
F^LL = J[D^LL] + q J^bra_G[D^SS] − ½ K[D^LL]
F^SS = q J_G[D^LL] + q² J_H[D^SS] − ½ q² K_H[D^SS]
F^LS_μν = −½ q Σ_κλ (μκ | ∇λ·∇ν) D^LS_κλ = −½ q Σ_κλ G_λνμκ D^LS_κλ
F^SL = (F^LS)ᵀ
```

`F^LS` is a `K` of `G` with the small pair second: by `G`'s symmetry in
each pair, `Σ_κλ G_λνμκ D^LS_κλ = Σ_κλ G_νλκμ (D^SL)_λκ = K_G[D^SL]_νμ`,
so `F^LS = −½ q K_G[D^SL]ᵀ` and `F^SL = −½ q K_G[D^SL]`.

**The fold** is the one-electron X2C's, `U = [R; X R]` (`c^4c = U c`):

```text
G^4c→2c = Rᵀ ( F^LL + F^LS X + Xᵀ F^SL + Xᵀ F^SS X ) R
ΔG      = Pᵀ ( G^4c→2c − (J[D] − ½ K[D]) ) P
```

over the contracted functions. As `c → ∞`, `X → 1`, `R = 1 + O(c⁻²)`,
`F^LS`, `F^SS = O(c⁻²)` and `F^LL → J[D] − ½K[D]`, so `ΔG = O(c⁻²)`.
`ΔG` is symmetric for a symmetric `D`; for a spherically averaged `D`
(block-diagonal in l and m, the same for each m), `X`, `R` and every
density above are too, so `ΔG` is block-diagonal in l.

`½ ⟨D_c, ΔG⟩` is the first-order energy of the picture change: the
four-component two-electron energy `½ tr(Γ^4c F^4c)` at `Γ^4c = U D Uᵀ`
is `½ ⟨D, G^4c→2c⟩`.

## What was built

`amf_x2c::block(z, shells, density, c) -> Result<Vec<f64>>`: `shells` one
atom's contracted shells, primitive-normalized (as `fb-integrals-host` and
`amfi::block` take them), on one centre; `density` the spin-summed
two-component density over their spherical functions, `n × n`
column-major (the SAD stamp, as `amfi::block` takes it); returns `ΔG`,
`n × n` column-major, hartree.

The uncontracted primitives are the contracted shells' distinct
`(l, exponent)` pairs, l ascending, tightest first
(`molecules::uncontracted`'s order), and `P` their document coefficients.
`X` and `R` are `atomic::atomic_x2c`'s (`Nucleus::Point`), `G` and `H`
`scalar2e::contract`'s (three calls: at `D^LL`, `D^SS` and `D^SL`, each
used for the classes it needs). **The ordinary ERIs are the module's
own**: `fb_stamps::one_center` is crate-private and `scalar2e`'s
projection helpers are private to that file, both outside this issue's
files, so `Poly`, `radial` and the plain angular-times-radial quartet are
copied (a third copy, after `so2e` and `scalar2e`); a port takes
`fb_stamps::one_center` directly. `J` and `K` of both `D^LL` and `D` come
from one pass over the quartets, no `n⁴` array held.

## The reference and the bars

`reference/amf_x2c.py` types the formulas above in numpy from this note:
PySCF's decontracted atom and contraction (`sfx2c1e`'s `get_xmol`), `X`
from `x2c._x2c1e_xmatrix`, `R` from `x2c._get_r`, and libcint's `int2e`,
`int2e_ipvip1` and `int2e_ipvip1ipvip2` (traced as in `scalar2e.py`) a
bra shell pair at a time, contracted as they come; `F^LS` is formed
straight from `(μκ|∇λ·∇ν) = G[λ, ν, μ, κ]`, not by the symmetry the Rust
side uses. Written under `data/amf_x2c/` (80 kB): per case `ΔG` and
`J[D] − ½K[D]` (the bar's scale), and `summary.json`.

The densities: O, S, Br in contracted cc-pVDZ use the baked SAD stamp
(`data/sad/cc-pVDZ/<Z>.npy`, which the Rust side reads through
`fb_io::sad`: the same bytes). I in contracted x2c-SVPall has no stamp (the
set is read by path, unnamed), so the generator runs PySCF's
`atom_hf.AtomSphAverageRHF` (the stamps' model: spherically averaged,
fractional occupations, nonrelativistic), rounds it to 1e-10 and commits it
as `i_x2c-svpall_contracted_density.npy`, which both sides then read.

`tests/amf_x2c.rs`, every number relative to the largest element of
`J[D] − ½K[D]`, one run each:

| Check | Bar | O | S | Br | I |
|-------|-----|---|---|----|---|
| `ΔG` vs numpy | 1e-8 | 4.2e-15 | 2.3e-15 | 5.6e-15 | 2.4e-13 |
| symmetry | 1e-12 | 2.4e-17 | 1.0e-17 | 1.3e-16 | 9.6e-17 |
| off-l blocks | 1e-12 | 4.2e-21 | 7.4e-20 | 5.1e-20 | 2.3e-19 |
| largest `\|ΔG\|` (hartree) | | 3.11e-3 | 2.71e-2 | 2.83e-1 | 1.21 |
| largest `\|J − K/2\|` | | 11.1 | 35.8 | 122.2 | 238.9 |
| `½ ⟨D, ΔG⟩` (hartree) | | −3.37e-3 | −3.31e-2 | −0.396 | −1.744 |

The 1e-8 bar is the atomic eigenproblem's conditioning, as `x2c_soc`'s:
`ε · cond(S)` of the uncontracted l blocks (`data/atomic/cond.json`: O
231, S 575, Br 835) is under 2e-13, and `ΔG` passes through `X`, `R` and
four products; I's 2.4e-13 is that size.

**The limit and its rate** (O and S; `c` PySCF's): `max |ΔG|` at
`c × 10` over `c × 100` is 99.991 (O) and 99.964 (S), bar 100 ± 5; at
`c × 1e4`, 2.8e-12 (O) and 7.8e-12 (S) of `max |J − K/2|`, bar 1e-7.

## Not gated: the energies of Br⁻ and I⁻

`summary.json`, uncontracted sets, point nuclei, PySCF 2.14: the
one-electron spin-free X2C RHF, then `E_1eX2C + ½⟨D, ΔG⟩` at its density
(first order, no SCF in the corrected operator), and PySCF's
four-component Dirac–Coulomb DHF (with `(SS|SS)`).

| hartree | n | X2C-1e RHF | `½⟨D, ΔG⟩` | corrected | DHF |
|---------|---|------------|------------|-----------|-----|
| Br⁻, cc-pVDZ | 77 | −2604.468619 | −0.442289 | −2604.910909 | −2604.991625 |
| I⁻, x2c-SVPall | 105 | −7112.429148 | −1.751126 | −7114.180274 | — |

For Br⁻ the correction moves the X2C energy 0.442 of the 0.523 hartree to
DHF; 0.081 remains. That is a size, not a bar: DHF carries spin-orbit
coupling (second order for a closed shell, but not small at Z = 35 in the
core), the full four-component relaxation the first-order estimate omits,
and the spin-dependent two-electron terms the spin-free interaction drops.

I⁻'s DHF is not reported: in uncontracted x2c-SVPall PySCF's DHF converges
near −4658.6 hartree (−4658.647372 from the `atom` guess, 264 s;
−4658.676402 from `1e`, 720 s; the default's −4658.647365), some 2450
hartree above the spin-free X2C RHF in the same set, which is not a
Dirac–Hartree–Fock energy of iodine; not investigated here (the set, built
for X2C, may lack what restricted kinetic balance needs). So the generator
does not run it.

## Run times

Cloud container, 2 threads, one run each, `cargo test` in debug:

- `block`: O 0.78 s, S 2.1 s, Br 17.2 s (sharing cores with the limit
  test), **I 60.0 s** (alone in its test, the generator running beside
  it), under the issue's 5 minutes; the limit test (six O and S blocks)
  within the 24.3 s of the light-atom run. The whole test file 174 s in
  the full `cargo test`, which runs every file at once.
- The generator: O 0.6 s, S 3.1 s, Br 40.6 s, I 162.7 s; Br⁻ X2C 55.9 s
  and DHF 31.9 s, I⁻ X2C 151.9 s and DHF 199.7 s (since dropped); the
  whole 10 min 47 s.

# The molecule's correction (#5654)

## What was built

`amf_x2c::correction(basis, molecule, c) -> Result<Vec<f64>>`: over
`basis`'s AOs, each atom's `block` at the atom's SAD density on its
diagonal block, zero between atoms, `nao × nao` column-major, hartree,
symmetric: `amfi::operator`'s layout and density
(`fb_stamps::sad_density`, the baked `fb_io::sad` stamp in a compiled-in
set), one block per distinct element. It is a fixed, density-independent
one-electron term, added to a one-electron X2C or DLU `h`.
`amf_x2c::correction_at(basis, molecule, density, c)` is the same at a
given guess density (its atom diagonal blocks), which `correction` calls:
the x2c-SVPall cases need it, since that set carries no baked stamp and
the tree's own atomic SCF is not PySCF's to 1e-12.

**The energy counts twice.** `Δ` in `h` gives the right Fock term (the
derivative of the picture-change energy `½⟨D, ΔG[D]⟩` at the atoms'
densities), but `E[h + Δ]` counts `⟨D, Δ⟩`, twice that energy. So the
summary carries, beside the issue's `E[h + Δ] − E[h]`, the consistent
shift `E[h + Δ] − ½⟨D_Δ, Δ⟩ − E[h]` (`D_Δ` the corrected SCF's density),
exactly half to six figures. A port that adds `Δ` to `h` subtracts
`½⟨D, Δ⟩` from the energy, as amfX2C does with its fixed terms.

## The reference and the bars

`reference/amf_x2c_molecule.py` assembles `Δ` in numpy from #5651's
committed atom blocks (O, S, Br in contracted cc-pVDZ, I in contracted
x2c-SVPall) and, where none is committed, `amf_x2c.delta_g` of the atom
(H in both sets, Br in x2c-SVPall) at the same model density: the baked
stamp in cc-pVDZ, PySCF's spherically averaged atomic RHF
(`amf_x2c.atomic_density`, rounded to 1e-10) in x2c-SVPall, committed as
the molecule's `<case>_guess_density.npy`. Then PySCF's RHF over
`sfx2c1e`'s `h` and over `h + Δ` (`from_tree`), and its X2C density.
Written under `data/amf_x2c_molecule/` (148 kB).

`tests/amf_x2c_molecule.rs`, one run each (`correction` in cc-pVDZ,
`correction_at` at the committed guess in x2c-SVPall); the assembly bar
is relative to the atoms' largest `|J[D] − ½K[D]|`, #5651's scale:

| Case | n | `\|Δ\|` | `\|J − K/2\|` | vs assembly (bar 1e-12) | `⟨D, Δ⟩` | `E[h+Δ] − E[h]` | ratio (bar 1 ± 0.05) |
|------|---|--------|--------------|-------------------------|----------|-----------------|-------|
| water, cc-pVDZ | 24 | 3.11e-3 | 11.1 | 4.2e-15 | −6.715795e-3 | −6.715854e-3 | 0.999991 |
| H2S, cc-pVDZ | 28 | 2.71e-2 | 35.8 | 2.3e-15 | −6.622656e-2 | −6.622686e-2 | 0.999995 |
| HBr, cc-pVDZ | 32 | 0.283 | 122.2 | 4.9e-15 | −0.7926868 | −0.7926886 | 0.999998 |
| HBr, x2c-SVPall | 37 | 0.440 | 169.7 | 4.1e-15 | −0.8839438 | −0.8839474 | 0.999996 |
| HI, x2c-SVPall | 41 | 1.21 | 238.9 | 2.4e-13 | −3.495402 | −3.495410 | 0.999998 |

The assembly errors are #5651's Rust-against-numpy block errors (I's
2.4e-13 is its `ε · cond` size), the assembly itself adding none. The
ratio's departure from 1 is second order in `Δ`: the SCF's relaxation
under `Δ`, a few µEh against a shift of 3.5 Eh at HI.

## Not gated: how large, and does it move a bond

`summary.json`, contracted sets, RHF, hartree:

| | HBr, cc-pVDZ | HBr, x2c-SVPall | HI, x2c-SVPall |
|---|---|---|---|
| one-electron relativistic shift, `E_X2C − E_NR` | −24.656749 | −46.334818 | −387.509274 |
| DLU error, `E_DLU − E_X2C` (milestone 103) | 3.07e-5 | — | — |
| consistent picture-change shift | −0.396343 | −0.441972 | −1.747701 |
| bond `r_min`, X2C (bohr) | 2.659005 | 2.653286 | 3.022600 |
| its shift under `h + Δ`, consistent energy | −1.06e-4 | −2.1e-5 | −6.8e-5 |
| its shift under `h + Δ`, `E[h + Δ]` as is | −2.13e-4 | −4.3e-5 | −1.39e-4 |

Water's and H2S's consistent shifts are −3.358e-3 and −3.311e-2. The
two-electron scalar picture-change error is four orders above the DLU
error (0.40 hartree at Br against 30 µEh) and 1.6 % (cc-pVDZ) or 1.0 % (x2c-SVPall) of the
one-electron relativistic shift at Br, 0.45 % at I (water's 6.9 %, H2S's
3.4 %: the ratio falls with Z). It is an atomic
constant: HBr's consistent shift equals Br's `½⟨D, ΔG⟩` at the stamp
(−0.396, #5651's table) to the three figures that table gives. It does
not move a bond: the three-point fits (`r0 ± 0.02` bohr about the
table's geometry) shift `r_min` by 2–11e-5 bohr (under 6e-5 Å), within
what a three-point fit 0.014 bohr off the minimum resolves.

**So**: it earns a port as a per-element stamp beside the AMFI blocks
only for what reads absolute energies and the core (total energies
against a four-component reference, core-level properties): one
`n_A × n_A` block per element at the SAD density, density-independent,
as cheap to bake as the AMFI blocks. For structures and valence energies
it is a constant and need not be ported.

## Not gated: the four-component comparison

Neither DHF the issue names gave an energy. HBr's in uncontracted
cc-pVDZ does not converge, wandering near −2110 to −2115 hartree, some
490 above the X2C RHF in the same set (−2604.999743), from the `minao`
guess (50 cycles), the `atom` guess (100 cycles) and with a 0.5 level
shift (68 cycles, 400 s), though Br⁻'s in the same set converges (#5651,
−2604.991625). HI's in uncontracted x2c-SVPall had not converged after
612 s on two threads, timed first as the issue asks, and I⁻'s in that
set converges to no DHF energy of iodine (#5651): dropped, not
investigated. What is kept, HBr in uncontracted cc-pVDZ (84 functions,
`Δ` at the atoms' own spherically averaged densities in that set):
X2C RHF −2604.999743, over `h + Δ` −2605.835924, consistent
−2605.417755. HI's uncontracted sizes are not given either: PySCF's
spherically averaged atomic RHF there, the uncontracted `Δ`'s density,
does not converge.

## Run times

Cloud container, 2 threads, one run each:

- The whole `cargo test --locked` 8 min 1 s (91 passed, 0 ignored).
- `tests/amf_x2c_molecule.rs` alone, debug, its five tests at once:
  water 6.5 s, H2S 40.8 s, HBr 86.7 s, HBr x2c-SVPall 86.8 s, HI 108.3 s
  (the cores shared among the five); 1 min 49 s with the build.
- The generator: 83 s, under the issue's 15 minutes (the contracted
  cases 36 s, HBr x2c-SVPall's Br block 33 s of it; the bond fits 5 s;
  HBr's uncontracted X2C 42 s). The DHF trials, outside it: HI 612 s
  (stopped), HBr 50 + 100 + 68 cycles.
