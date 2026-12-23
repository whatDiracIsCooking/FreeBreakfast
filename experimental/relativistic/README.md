# relativistic — spin-free X2C and spin-orbit coupling, on the host

The relativistic milestone's prototypes (milestone 103): the spin-free
exact two-component (X2C) one-electron Hamiltonian, its diagonal local
unitary (DLU) approximation and their nuclear gradients, and the
spin-orbit couplings (one- and two-electron, atomic mean-field, and under
the X2C picture change). Plain Rust over the rebuild's device-free crates
(`fb-core`, `fb-basis`, `fb-io`, `fb-integrals-host`, `fb-stamps`), with
faer for the dense eigenproblems: no GPU, no kernel library, no CMake
target. Every module is checked against a committed PySCF reference.

A cargo package of its own outside the workspace (`fb-relativistic`), so
neither gate builds it. It is developed in the `gpu-combined` cloud
environment (`devtools/gpu-combined.sh`), which carries cargo and PySCF.

## The verdict (#5461)

Every prototype met its bar, and the measurements below say what ports:
the DLU core Hamiltonian and its response-free gradient, the atomic X2C
and AMFI blocks as per-element stamps, and a `[soc]` step whose default
operator is AMFI. Every number in this section is quoted from the module's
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

**DLU or the response gradient: the DLU.** The DLU gradient is the exact
gradient of its own energy with no eigenproblem differentiated; its
energy is within 3.07e-5 hartree of the molecular X2C's and its gradient
within 1.21e-5 hartree/bohr on these molecules, the error shrinking as
the heavy atom dominates (HBr 2.69e-7); it took about half the response
gradient's time for H2S (and 10.0 ms against 32.0 ms for HBr), and the gap
grows with `N`.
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

### What was not done, and stays out

- **The spin-free two-electron picture change** (amfX2C and its kind): the
  X2C here is one-electron; the two-electron interaction is left in the
  nonrelativistic picture.
- **Finite nuclei**: every nucleus is a point charge.
- **Property operators** under the picture change (multipoles, hyperfine,
  the g-tensor): only the Hamiltonian and the spin-orbit operator are
  transformed.
- **DKH**: no Douglas–Kroll–Hess Hamiltonian of any order.
- Not done inside the milestone and named in its notes: AMFI's screening
  through `soc` for HBr and Br, which needs states the generator does not
  have (only the Br atomic block is checked, `notes/amfi.md`); a
  literature value for thioformaldehyde; and whether Boettger's Br 4p
  factor screens too much or too little (`notes/x2c_soc.md`), which needs
  a relativistic basis and `so2e` in the same orbitals.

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
107): every module below is declared, and every dependency a module may
use is already there. A module's issue fills its own `src/<module>.rs`,
writes its `notes/<module>.md`, and adds its generator and test; it
touches neither of those files.

| Module | What | Notes |
|--------|------|-------|
| `linalg` | `eigh`, `eigh_generalized(A, S)`, `inverse_sqrt`, `sqrt` and `unpack_lower`: thin faer wrappers on column-major `&[f64]`; `eigh_hermitian` on `&[c64]` (#5635) | below |
| `molecules` | The fixed molecules, the two sets (`BasisName`: cc-pVDZ, x2c-SVPall) contracted and uncontracted, and the reference readers | below |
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

Every module of milestone 103 has landed; the verdict above is drawn from
their notes. Milestone 107's round, declared by #5635, each an empty file
until its issue lands:

| Module | What | Issue | Notes |
|--------|------|-------|-------|
| `gaussian_nucleus` | V and the nine `⟨∂ₐμ\|V\|∂_bν⟩` for a Gaussian nuclear charge distribution; then in the atomic blocks and the X2C and DLU core Hamiltonians | #5636, #5646 | not yet landed |
| `pvp_hessian` | Second nuclear derivatives of `⟨∂ₐμ\|V\|∂_bν⟩`, `p·Vp` and `pV×p`, contracted with a matrix | #5638 | not yet landed |
| `dlu_hessian` | The DLU core Hamiltonian's nuclear Hessian, no response | #5647 | not yet landed |
| `state_interaction` | `H_spin-free + H^SO` over every sublevel, the spin-orbit states and their splittings | #5648 | not yet landed |
| `x2c_amfi` | The atomic two-electron spin-orbit mean field under the X2C picture change | #5640 | not yet landed |
| `soc_integral_gradient` | A coupling's integral-derivative term at fixed densities | #5641 | not yet landed |
| `soc_partials` | A coupling's partial derivatives by an orbital rotation and by the CI vectors | #5642 | not yet landed |
| `soc_tangent` | A coupling's total derivative along a nuclear direction | #5649 | not yet landed |
| `soc_adjoint` | The nuclear gradient of a coupling and of a spin-orbit level, one Z-vector solve each | #5653 | not yet landed |
| `pvp_property` | The small-component property integrals `⟨∂ₐμ\|r_c\|∂_bν⟩` and `⟨∂ₐμ\|EFG_cd(C)\|∂_bν⟩` | #5644 | not yet landed |
| `property` | The dipole and the EFG under the X2C and DLU picture change | #5650 | not yet landed |
| `scalar2e` | One-centre scalar small-component two-electron integrals of an atom | #5645 | not yet landed |
| `amf_x2c` | The atomic spin-free two-electron picture-change correction (amfX2C-style), one atom's block, then in a molecule | #5651, #5654 | not yet landed |

The round's heavy elements stop at the 5th row (I): a 6th-row atom brings
f shells into a relativistic set, past the l to which `pvp_gradient` was
checked against PySCF (d, on Br), so none is in the round.

## The molecules and the harness

`reference/data/molecules.json` is the one table both sides read: water,
H2S, HBr, HI, formaldehyde and thioformaldehyde at experimental equilibria
(HI's r_e 1.60916 Å, Huber and Herzberg), turned by one fixed rotation and
shifted so no atom lies on an axis or a coordinate plane, and the atoms O
and S (triplets) and Br and I (doublets) at the origin. Bohr, with each
entry's charge and multiplicity, in `order`; `sets` says which molecules
each basis set runs.

A case has two axes. The set (`molecules::BasisName`, `common.mole`'s
`basis=`): **cc-pVDZ** as `data/basis/cc-pVDZ.json` carries it (milestone
103's eight molecules; it stops at Kr), and **x2c-SVPall** (HBr, HI and I,
#5635), `reference/data/basis/x2c-SVPall.json`: the Basis Set Exchange's
document for H, Br and I only, fetched with `tools/basis/bse_download.py
x2c-SVPall --elements H,Br,I` (the container reached BSE, so PySCF's
bundled copy was not used). Its d shells are `gto_spherical`, its s and p
plain `gto`, so `fb_io::basis` reads it; it is read by path
(`fb_io::basis::read_basis`), never added to `data/basis/`, and so comes
back unnamed and has no SAD stamps. Its highest l on I is d. The form
(`Contraction`): the document's shells (`contracted`) or the same set
uncontracted (`uncontracted`: every distinct exponent of each l its own
one-primitive shell of coefficient 1, l ascending, tightest first).
`TestMolecule::basis_in(set, contraction)` places a molecule in a case,
`basis(contraction)` in cc-pVDZ as before; a case's reference files are
`<name>_<contraction>` in cc-pVDZ and `<name>_x2c-svpall_<contraction>` in
x2c-SVPall (`TestMolecule::case`, `TreeMole.case`).
`reference/data/constants.json` is PySCF's speed of light,
`LIGHT_SPEED`, which every test reads.

`tests/harness.rs` is what proves the map from PySCF to the tree: S, T and
V of every case from `fb-integrals-host` against PySCF's `int1e_ovlp`,
`int1e_kin` and `int1e_nuc` through `reference/common.py`, contracted and
uncontracted, within 1e-10 of each matrix's largest element. At #5447 the
largest error was 2.4e-15 (formaldehyde's contracted V); the uncontracted
sets' worst was below that. At #5635 x2c-SVPall's largest was 1.1e-15
(I's contracted V; HI uncontracted, n = 112, 7.8e-16), so the tight I
exponents (s to 2.0e6) cost no digits. The harness also asserts that
x2c-SVPall's l_max on I (2) is within `pvp::MAX_MOMENTUM` (10) and
`pvp_gradient::MAX_MOMENTUM` (9).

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
   or `x2c-SVPall`; never PySCF's builtin set of the name, whose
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
  shell. PySCF sorts an atom's shells by l; cc-pVDZ's and x2c-SVPall's
  documents already are, so for these sets the map is the identity, but
  `common.mole` finds it shell by shell rather than assuming it.
- **Normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives; an uncontracted
  shell has `d = 1`. cc-pVDZ's published contractions are normalized to
  within 5e-7, which the harness's 1e-10 bar still resolves;
  x2c-SVPall's are not normalized at all (`|d − 1|` up to 0.75 on I, 0.41
  on Br), so its harness cases are what show the `d` scaling right.
- **Units**: bohr and hartree; c is PySCF's `LIGHT_SPEED`, 137.03599967994.
