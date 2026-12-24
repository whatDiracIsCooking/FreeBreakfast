# x2c_amfi — the atomic two-electron spin-orbit mean field under the X2C picture change (#5640, #6168)

`src/x2c_amfi.rs` replaces Boettger's SNSO scaling in `x2c_soc` with the
atomic mean field itself, carried through the same spin-free X2C
decoupling as the one-electron term. Milestone 103 found SNSO removing
13 % of thioformaldehyde's SOC(S₀, T₁) where AMFI removes 21 %.

## What was built

- `block(z, shells, density, c) -> Result<[Vec<f64>; 3]>`: one atom of
  charge `z` over its contracted `shells` (a basis document's
  `ShellStamp`s, as `BasisStamp::shells_for` gives them), at its
  spin-summed `density` over those shells' primitive-normalized spherical
  functions (a SAD stamp's layout). Over the atom's uncontracted primitives
  (`x2c::uncontraction` of a one-atom molecule at the origin, so `P` and
  the primitive order are `x2c_soc`'s and `dlu`'s),

  ```
  D_prim = P D Pᵀ
  G^k    = amfi::block(primitives, D_prim, c)      = (α²/2) [J − 3/2 K1 − 3/2 K2]^k
  h2e^k  = Pᵀ Rᵀ Xᵀ G^k X R P
  ```

  `X`, `R` of `atomic::atomic_x2c(z, …, c, Nucleus::Point)`, expanded to
  the primitives. Three real antisymmetric `n × n` matrices, column-major,
  hartree.
- `operator(stamp, molecule, c) -> Result<[Vec<f64>; 3]>`: the one-electron
  `x2c_soc(stamp, molecule, c, Source::Atomic(Decoupling::Dlu),
  Scaling::Bare).contracted()` plus, on each atom's diagonal block, its
  element's `block` at the atom's SAD density (`fb_stamps::sad_density`,
  the baked `fb_io::sad` stamp for a compiled-in set), zero between atoms:
  `amfi::operator`'s layout, what `soc::active` takes. One block per
  element.

`x2c_soc.rs` and `amfi.rs` are read, not edited.

## The definition, and why this fold

The four-component Dirac–Coulomb spin-orbit interaction lives in the
small-small block: the one-electron `(σ·p) V (σ·p)` and, for the
electrons, the same operator with the electronic potential in place of the
nuclear one. The spin-free X2C maps the small component onto the large one
by `X` and renormalizes by `R`; `x2c_soc` carries the one-electron
`i σ·(pV×p)/4c²` through that map as `Rᵀ Xᵀ (pV×p)_k X R / 2c²`. Here the
two-electron Breit–Pauli mean field `J − 3/2 K1 − 3/2 K2` (`amfi`'s
weights, same-orbit and other-orbit together) stands where `(pV×p)_k`
stands, under the same `1/2c²`, so the fold is `Rᵀ Xᵀ (amfi block) X R`.
The issue writes this as `G = 4c² × (block)`, `h2e = Rᵀ Xᵀ G X R / 4c²`:
the two factors cancel, and the code applies neither. As `X, R → 1` it is
`amfi::block`, which the limit test holds.

What this is not: no four-component Gaunt or Coulomb reference is built,
the other-orbit term is folded like the same-orbit one (strictly it is a
large-small exchange), the atom's `X` and `R` are those of the bare point
nucleus, and the density is the nonrelativistic SAD stamp expanded to the
primitives, not a picture-changed density.

The one-electron term uses the atom-diagonal decoupling with the atom's own
`R` (`Decoupling::Dlu`), the decoupling each block uses, so the operator is
one picture change throughout and depends on no geometry beyond the
one-electron integrals.

## The checks, the bars and the largest seen

`tests/x2c_amfi.rs`, against `reference/x2c_amfi.py`: the same definition
in numpy from PySCF's own pieces, the isolated atom's `X` and `R` from
`sfx2c1e`'s decontracted molecule (`x2c._atoms_in_mole`,
`x2c._x2c1e_xmatrix`, `x2c._get_r`, as `dlu.py` takes them),
the contraction `C` of `get_xmol`, and libcint's `int2e_p1vxp1` over the
primitives, built one bra shell at a time (Au and Tl at most 120 functions
of the second index at a time, so 2.3 GB at the peak).

| Check | Bar | Largest seen |
|---|---|---|
| O block, random D / stamp (cc-pVDZ, n 14, N 26) | 1e-8 of the largest | 1.7e-14 / 1.8e-14 |
| S block, random D / stamp (cc-pVDZ, n 18, N 41) | 1e-8 | 2.6e-14 / 2.3e-14 |
| Br block, random D / stamp (cc-pVDZ, n 27, N 77) | 1e-8 | 7.6e-15 / 1.0e-14 |
| I block, random D (x2c-SVPall, n 36, N 105) | 1e-8 | 1.2e-14 |
| Au block, random D (x2c-SVPall-2c, n 93, N 235) | 1e-8 | 7.1e-10 |
| Tl block, random D (x2c-SVPall-2c, n 89, N 233) | 1e-8 | 3.3e-10 |
| Au / Tl block at the atomic density: a radial number per pair of shells of one l times `(r × ∇)_k` | 1e-12 of the largest | 7.3e-15 / 6.1e-14 |
| antisymmetry of each block | 1e-8 | 2.6e-13 (Tl) |
| c × 100 vs `amfi::block`, O (stamp) | 1e-3 and `max T/c²` = 9.4e-5 | 1.1e-7 |
| c × 100, S (stamp) | 1e-3 and 8.9e-4 | 5.8e-7 |
| c × 100, Br (stamp) | 1e-3 and 5.1e-3 | 3.2e-6 |
| c × 100, I (random D) | 1e-3 and 1.6e-2 | 1.1e-5 |
| thioformaldehyde AO triple | 1e-8 | 2.7e-14 |
| thioformaldehyde 8 × 8 `H^SO` | 1e-8 | 1.5e-13 |
| thioformaldehyde SOC_IJ | 1e-8 | 1.1e-13 |

The 1e-8 bar is `x2c_soc`'s (#5460): the atomic eigenproblem's
conditioning, far from binding up to iodine, since one atom's `X` and `R` are
the same in both codes to rounding. The limit's bar is #5460's too: the
picture change's leading term, `max_μ T_μμ / c²` of the atom's uncontracted
set at that c. I has no baked SAD stamp in a carried set, so its block is
checked at the seeded random symmetric D only; the definition is linear in
D, so this checks it as fully.

## Gold and thallium (#6168)

**The conditioning.** Here the eigenproblem does bind. The uncontracted p
sets are all but dependent, `cond(S)` 6.6e12 (Au) and 4.2e12 (Tl), and
`atomic::x2c_block` formed `R = S^{−1/2} (…)^{−1/2} S^{1/2}` as a product of
dense matrices: the blocks were 7.8e-8 (Au) and 2.5e-8 (Tl) from the
reference, past the bar. A one-off computation of `X R` in double-double
arithmetic (32 digits), at the same `G^k`, put the loss in the crate:

| Block's distance from the 32-digit `X R`'s | Au | Tl |
|---|---|---|
| the reference (PySCF's `X`, `R`) | 4.3e-12 | 5.7e-12 |
| the crate, `R` as the dense product | 7.8e-8 | 2.5e-8 |
| the crate, `R` in S's eigenbasis (now) | 7.1e-10 | 3.3e-10 |

PySCF scales in S's eigenbasis, and `x2c_block` now does too. The lighter
atoms do not move (above). What is left is `X`'s own.

**The density** of the structure check is `fb_stamps::sad_density`'s over the
contracted set (no stamp is baked for it), converged in 2.3 s (Au) and 0.8 s
(Tl). Its fill is Madelung's, so Au is 5d⁹ 6s², not the ground state's
5d¹⁰ 6s¹; the mean field of the valence does not notice (below).

**What the mean field removes** of the valence shell's one-electron X2C
coupling (`reference/x2c_amfi.py`'s `screening`, `screening.json`; not gated).
Both terms are a number times the angular momentum matrices in the shell, so
the fraction is `−h2e / h1`. The orbitals and densities are PySCF's
spherically averaged atomic SCF, nonrelativistic or over the spin-free X2C
core Hamiltonian. The splitting is `(2l + 1) ζ / 2` of the one-electron term:

| Shell, set | orbitals | splitting, cm⁻¹ | removed, nonrelativistic density | removed, X2C density |
|---|---|---|---|---|
| Br 4p, x2c-SVPall uncontracted | nonrelativistic | 3377.9 | 10.1 % | 10.2 % |
| | spin-free X2C | 3651.9 | 9.7 % | 9.9 % |
| I 5p, x2c-SVPall uncontracted | nonrelativistic | 5970.5 | 7.0 % | 7.2 % |
| | spin-free X2C | 7247.2 | 6.4 % | 6.6 % |
| Tl 6p, x2c-SVPall-2c uncontracted | nonrelativistic | 3328.1 | **5.3 %** | 5.7 % |
| | spin-free X2C | 5274.6 | 4.3 % | 4.7 % |
| Tl 6p, contracted | nonrelativistic | 8935.2 | 4.4 % | 5.4 % |
| | spin-free X2C | 5294.0 | 3.6 % | 4.6 % |
| Au 5d, x2c-SVPall-2c uncontracted | nonrelativistic | 13465.6 | **17.6 %** | 18.4 % |
| | spin-free X2C | 14032.2 | 16.9 % | 17.6 % |
| Au 5d, contracted | nonrelativistic | 17653.1 | 16.1 % | 18.1 % |
| | spin-free X2C | 14212.4 | 15.6 % | 17.6 % |

The first row of Br and of I is `notes/soc_heavy.md`'s (3377.85 and
5970.54 cm⁻¹, 10.1 % and 7.0 %), by another route.

- **The p shells keep falling with Z**, 10.1, 7.0 and 5.3 % for Br, I and Tl
  in the same nonrelativistic orbitals: a little slower than `1/Z`, which
  from Br gives 6.6 and 4.4 %.
- **Au's 5d does not continue them**: 17.6 %, three times Tl's 6p. A d shell
  reaches the nucleus less, so more of its coupling comes from where the
  other electrons screen.
- **Relativistic orbitals lower the fraction by 0.3 to 1.0 points**, and raise
  Tl's coupling itself by 58 %.
- **The density**: `operator` takes the nonrelativistic one. In the contracted
  sets, which are made for a relativistic atom, it is distorted and screens
  1 to 2 points less (Tl 6p 3.6 against 4.6 %, Au 5d 15.6 against 17.6 % in
  X2C orbitals); uncontracted the difference is 0.4 to 0.8. With an X2C
  density, in X2C orbitals, the two contractions agree within 0.1 point. A user of the
  contracted 2c set who wants the last percent passes `block` an X2C density.
- **Au's fill**: the 5d⁹ 6s² density against 5d¹⁰ 6s¹ moves the fraction by
  0.005 points or less.

## Thioformaldehyde's coupling

SOC(S₀, T₁) of `spin_states`' CASCI(4,3) in contracted cc-pVDZ, cm⁻¹, beside
milestone 103's row (`notes/x2c_soc.md`, `notes/amfi.md`):

| Operator | SOC(S₀, T₁) | removed from its one-electron term |
|---|---|---|
| one-electron Breit–Pauli | 180.42 | |
| AMFI (Breit–Pauli) | 142.54 | 21.0 % |
| X2C picture-changed, molecular | 178.69 | |
| X2C picture-changed, atom-diagonal (DLU) | 178.69 | |
| X2C + SNSO | 155.91 | 12.7 % |
| **X2C-AMFI** | **141.00** | **21.1 %** |

(S₁, T₂) 146.49 and (T₁, T₂) 202.58 under X2C-AMFI (AMFI 148.09 and
204.80); the El-Sayed-forbidden pairs stay zero. The DLU one-electron term
equals the molecular one to the printed digit (178.691, `summary.json`).
The picture-changed mean field removes the same fraction as the
Breit–Pauli one, as it should at Z = 16, where the picture change moves
the one-electron coupling by 1 %; SNSO's `Q(l)/Z` model underestimates it
by 8 points for S.

## Run times

One run each, the cloud container, 2 threads.

- Generator (`OMP_NUM_THREADS=2 uv run --group tools python
  reference/x2c_amfi.py`): O 0.04 s, S 0.13 s, Br 1.45 s, I 3.97 s (both
  densities of an atom in one integral pass), thioformaldehyde 3.39 s
  (CASCI and all three operators); 8.99 s in all. I needed no trimming.
- `cargo test --locked --test x2c_amfi` (debug): O 0.1 s, S 0.5 s, Br 6.2–6.6
  s, I 23.1 s a block (bar: 2 minutes); thioformaldehyde's operator
  0.94 s; the file 72.7 s. Since #6163 the mean field is `so2e::contract`,
  which holds no `3 N⁴` array: Br 0.4–0.5 s, I 0.9 s, the file 5.9 s
  (`notes/so2e.md`).

- #6168's run of the generator: 1039 s in all, sharing the machine, Au's
  reference 344 s and Tl's 198 s (other runs 221 to 338 s), `screening`
  454 s, 2.3 GB at the peak. Two runs wrote both atoms' files byte for byte.
  The test: Au 1.2 s and Tl 1.0 s a block in debug, the file 7 s, 0.1 GB at
  the peak. No thinned set was needed.

## Follow-ups

- `x2c.rs` and `dlu.rs`'s own `R` (the molecular X2C and `AtomicX`) are still
  the dense product. Over the contracted 2c set, whose `h_X2C` has elements
  up to 3.7e3 hartree, an element is at most this far from PySCF's: molecular
  8.8e-4 (Au) and 3.6e-4 (Tl), `AtomicX` 5.5e-4 and 1.1e-3, and `Dlu`, which
  takes `x2c_block`'s `R`, 4.7e-6 and 2.2e-6.

- Bake the X2C-AMFI blocks per (element, basis) beside the SAD stamps, as
  for AMFI: the port's job.
