# x2c_amfi — the atomic two-electron spin-orbit mean field under the X2C picture change (#5640)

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
primitives, built one bra shell at a time.

| Check | Bar | Largest seen |
|---|---|---|
| O block, random D / stamp (cc-pVDZ, n 14, N 26) | 1e-8 of the largest | 1.7e-14 / 1.8e-14 |
| S block, random D / stamp (cc-pVDZ, n 18, N 41) | 1e-8 | 2.6e-14 / 2.3e-14 |
| Br block, random D / stamp (cc-pVDZ, n 27, N 77) | 1e-8 | 7.1e-15 / 1.0e-14 |
| I block, random D (x2c-SVPall, n 36, N 105) | 1e-8 | 1.2e-14 |
| antisymmetry of each block | 1e-8 | 3.5e-16 |
| c × 100 vs `amfi::block`, O (stamp) | 1e-3 and `max T/c²` = 9.4e-5 | 1.1e-7 |
| c × 100, S (stamp) | 1e-3 and 8.9e-4 | 5.8e-7 |
| c × 100, Br (stamp) | 1e-3 and 5.1e-3 | 3.2e-6 |
| c × 100, I (random D) | 1e-3 and 1.6e-2 | 1.1e-5 |
| thioformaldehyde AO triple | 1e-8 | 2.7e-14 |
| thioformaldehyde 8 × 8 `H^SO` | 1e-8 | 1.5e-13 |
| thioformaldehyde SOC_IJ | 1e-8 | 1.1e-13 |

The 1e-8 bar is `x2c_soc`'s (#5460): the atomic eigenproblem's
conditioning, here far from binding, since one atom's `X` and `R` are the
same in both codes to rounding. The limit's bar is #5460's too: the
picture change's leading term, `max_μ T_μμ / c²` of the atom's uncontracted
set at that c. I has no baked SAD stamp in a carried set, so its block is
checked at the seeded random symmetric D only; the definition is linear in
D, so this checks it as fully.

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
  0.94 s; the file 72.7 s.

An I block holds `so2e`'s full `3 N⁴` array while it is built (N = 105,
2.9 GB); the test builds its blocks one at a time.

## Follow-ups

- Bake the X2C-AMFI blocks per (element, basis) beside the SAD stamps, as
  for AMFI: the port's job.
- `so2e::one_center` stores the whole `3 N⁴` array; a contraction at the
  density as the integrals are formed would take an atom past I's 2.9 GB
  (an idea, not needed by any bar here).
