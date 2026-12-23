# amfi — the atomic mean-field spin-orbit operator (#5459)

`src/amfi.rs`, on the host. It takes the two-electron Breit–Pauli
spin-orbit terms and screens them into a one-electron operator, with one
block per element, built from the free atom's own density. Only one-centre
integrals are kept.

## What was built

- `block(shells, density, c) -> [Vec<f64>; 3]`: one atom's two-electron
  block, `n_A × n_A` three times over (the shape of a SAD stamp, times
  three), column-major, in hartree:

  ```text
  h_2e^k = (α²/2) [ J^k[D] − 3/2 K1^k[D] − 3/2 K2^k[D] ],   α = 1/c
  ```

  `J`, `K1` and `K2` are `so2e`'s contractions of PySCF's `int2e_p1vxp1`
  (`notes/so2e.md`). `D` is the atom's spin-summed density. The block is
  real antisymmetric for a symmetric `D`.
- `operator(basis, molecule, c) -> Result<[Vec<f64>; 3]>`: the molecule's
  three AO matrices, which `soc::active` and then `soc::matrix` consume. It
  is `soc::breit_pauli` with the bare charges (the one-electron `(α²/2)
  pV×p` over the whole molecule), plus each atom's `block` on its diagonal,
  zero between atoms. One block is computed per distinct element. `D` is
  `fb_stamps::sad_density` with `fb_io::sad::builtin_sad_density` as its
  lookup: for a compiled-in basis such as cc-pVDZ, that is the baked stamp,
  the free atom's spherically averaged RHF density with fractional
  occupations. Nothing is baked under `data/`; that is the port's job.

## The convention

`soc::breit_pauli` is `(α²/2) ∫ V (∇μ × ∇ν)_k`, where `V = −Σ Z/r` is the
nuclear attraction (`int1e_pnucxp`, `notes/pvp.md`). The Breit–Pauli
two-electron term has the same form, with `V` replaced by the electrons'
`+1/r₁₂`. The spin-same-orbit and spin-other-orbit factors
(`s_i + 2 s_j`) give the exchange weight 3/2. For a closed-shell
(spin-summed) density, the spin-orbit mean field (Hess, Marian, Wahlgren
and Gropen 1996; Neese 2005) is therefore

```text
h_SOMF^k = (α²/2) [ pV×p_k + Σ_λσ D_λσ ( (μν|g^k|λσ) − 3/2 (μλ|g^k|σν) − 3/2 (σν|g^k|μλ) ) ]
```

with `(μν|g^k|λσ) = ((∇μ × ∇ν)_k | λσ)`, the element `[k, μ, ν, λ, σ]` of
`int2e_p1vxp1`. (As remembered, not checked here: PySCF's
`pyscf-properties` g-tensor code forms the same three contractions, as
`vj − 1.5 vk`. That package is not installed in this environment.) `J` has the opposite sign to the nuclear term, so it screens. The run
confirms this: every coupling falls (below). With the wrong sign, every
coupling would grow. The AMFI operator fills the slot's
`H^SO = i Σ_k h^k T^k` (`notes/spin_states.md`) with no further factor, as
`pnucxp` does.

## The reference and the bars

`reference/amfi.py` writes `data/amfi/`. For O, S and Br in contracted
cc-pVDZ it takes `int2e_p1vxp1` on the isolated atom, carried to the
tree's order and normalization, and forms `h_2e` in numpy at two densities:

- a seeded (5459) random symmetric `D` (`<atom>_random_density`,
  `<atom>_random_h2e`);
- the tree's atomic density (`<atom>_atomic_h2e`). This `D` is the baked
  stamp `data/sad/cc-pVDZ/<Z>.npy`, which the generator reads as is. The
  Rust side reads the same bytes through `fb_io::sad`, so the check does
  not compare two atomic SCFs.

Each `h_2e` is `n × n × 3`, with the component last. The generator asserts
antisymmetry to 1e-12. The script also registers `operator` in
`spin_states.py`'s slot as `amfi`. That operator is `(α²/2) int1e_pnucxp`
plus the blocks, each block built from the `int2e_p1vxp1` shell slice with
all four indices on that atom of the molecule, at the element's stamp. The
brute force writes `<case>_amfi_*` for formaldehyde and thioformaldehyde.

`tests/amfi.rs`:

| Check | Bar | Largest |
|-------|-----|---------|
| block at the random D, relative to the largest element (O, S, Br) | 1e-10 | 4.5e-15 (Br, y) |
| block at the atomic D (the stamp), relative | 1e-10 | 5.9e-15 (Br, x) |
| block antisymmetry, relative | 1e-10 | 9.1e-16 |
| AMFI AO triple vs the generator's, relative | 1e-8 | 7.6e-15 (formaldehyde, y) |
| 8 × 8 H^SO through `soc`, relative to its largest element | 1e-8 | 2.2e-13 (formaldehyde) |
| every SOC_IJ, relative to the largest SOC | 1e-8 | 1.7e-13 (formaldehyde, S₀–T₂) |

The H^SO error comes from the generator's rerun. The kept #5450 CI vectors
and orbitals agree with the rerun's to about 1e-12. A planted error was
used to check that the test can fail: K2's weight was set to 1.4 instead
of 1.5, and all three tests failed.

Times on the cloud container, 2 threads:

- The Rust Br block takes 0.36 s in the debug test build. The whole
  `tests/amfi.rs` takes 1.6 s, including both molecules' `operator`
  (0.15 s and 0.40 s).
- PySCF's `int2e_p1vxp1` takes 0.04 to 0.06 s for O, 1.1 to 1.5 s for S
  and 18 to 23 s for Br. The whole `amfi.py` run takes 35 to 46 s, nearly
  all of it Br and the screening section's full molecular integrals.
- A rerun of `amfi.py` writes the same bytes (checked with `cmp`).
- `spin_states.py` takes 2.7 s with `amfi` added, and `--check` takes
  2.6 s.

## The couplings and the screening (not gated)

The setup is the same as `notes/soc.md`: CASCI(4,3) in RHF orbitals,
cc-pVDZ, bare charges in the one-electron term. T₁ is ³(nπ*) (`triplet0`)
and T₂ is ³(ππ*) (`triplet1`). SOC is in cm⁻¹, from `data/amfi/screening.json`
(rounded to 1e-4 cm⁻¹). The ratio in parentheses is SOC with the operator
divided by SOC with the one-electron term alone.

| formaldehyde | (S₀, T₁) | (S₁, T₂) | (T₁, T₂) |
|---|---|---|---|
| one-electron only | 79.76 | 70.35 | 97.04 |
| AMFI | 47.69 (0.598) | 44.84 (0.637) | 61.98 (0.639) |
| AMFI, O blocks only | 50.95 (0.639) | 43.58 (0.619) | 60.05 (0.619) |
| AMFI, C blocks only | 76.50 (0.959) | 71.61 (1.018) | 98.97 (1.020) |
| AMFI, H blocks only | 79.76 (1.000) | 70.35 (1.000) | 97.04 (1.000) |
| full molecular mean field | 48.32 (0.606) | 44.09 (0.627) | 60.89 (0.627) |

| thioformaldehyde | (S₀, T₁) | (S₁, T₂) | (T₁, T₂) |
|---|---|---|---|
| one-electron only | 180.42 | 184.06 | 254.32 |
| AMFI | 142.54 (0.790) | 148.09 (0.805) | 204.80 (0.805) |
| AMFI, S blocks only | 144.22 (0.799) | 147.57 (0.802) | 203.94 (0.802) |
| AMFI, C blocks only | 178.74 (0.991) | 184.57 (1.003) | 255.18 (1.003) |
| AMFI, H blocks only | 180.42 (1.000) | 184.06 (1.000) | 254.32 (1.000) |
| full molecular mean field | 143.33 (0.794) | 147.75 (0.803) | 204.25 (0.803) |

(S₁, T₁) and (S₀, T₂) stay below 1e-4 cm⁻¹ under every operator. They are
zero by symmetry (El-Sayed), as in `notes/soc.md`.

- **The screening.** In formaldehyde the two-electron terms remove 36–40 %
  of the one-electron coupling. That is inside the expected 30–60 % for
  light elements. In thioformaldehyde they remove 20–21 %, which is below
  that range. This fits a second-row heavy atom: the screening fraction
  falls as Z grows, because the nuclear term grows faster (about as
  Z ⟨r⁻³⟩) than the electrons' shielding of it.
- **Per element.** The heavy atom's own block accounts for almost all of
  the screening (O: 0.62–0.64; S: 0.80). The hydrogen block is too small to
  show at this precision. The carbon block moves each coupling by a few
  per cent, and can move it either way. SOC_IJ is the norm over the
  sublevel components, so the elements' contributions do not add; carbon's
  screening of its own component can raise the norm slightly.
- **The atomic approximation's size.** The full molecular mean field uses
  every centre, the molecular RHF density and the same 3/2 exchange
  weights, all in PySCF. AMFI is within 1.3–1.8 % of it in formaldehyde and
  within 0.2–0.6 % in thioformaldehyde. That is the usual size of the
  one-centre approximation.

**Literature (the follow-up #5457 left).** One comparison was found, with a
different method, basis and geometry, so it is a sanity check, not a
match. Zhang, Zhao, Chang, Fang and Li, "Spin-orbit state interaction
within spin-adapted time-dependent density functional theory including
spin-conserving and spin-flip excitations" (arXiv:2612.05313, Table 4),
quote EOM-EE-CCSD with the SOMF operator (from Kotaru et al.) for
formaldehyde at a ωB97XD/TZVP geometry:

- GS/³nπ*: 61.41 cm⁻¹;
- ¹nπ*/³ππ*: 51.48 cm⁻¹;
- 0 for the two symmetry-forbidden pairs.

The mean-field values here, CASCI(4,3) in cc-pVDZ, are 47.7 and 44.8: 22 %
and 13 % below. Both the 3-orbital active space and the double-zeta basis
are known to underestimate these couplings. The one-electron-only values,
79.8 and 70.4, are 30 % and 37 % above the screened literature values.
That is the size of the two-electron screening seen above, so the
literature supports the one-electron numbers being too large by about the
amount the mean field removes. No published one-electron-only value for
these molecules was found, and no literature value for thioformaldehyde
was reached.

## Follow-ups

- Bake the AMFI blocks per (element, basis) under `data/`, beside the SAD
  stamps: the port's job, as the issue says.
- The screening for Br (HBr) through `soc` needs states the generator does
  not have. Only the Br atomic block is checked.
