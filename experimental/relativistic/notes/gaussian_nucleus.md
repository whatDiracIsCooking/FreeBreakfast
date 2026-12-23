# gaussian_nucleus — V and the nine `⟨∂ₐμ|V|∂_bν⟩` for a Gaussian nucleus (#5636)

## What was built

`src/gaussian_nucleus.rs`:

- `GaussianCharge { charge: PointCharge, zeta }`: a nucleus as the
  normalized charge `Z (ζ/π)^{3/2} exp(−ζ r²)`.
- `zeta(mass)`: Visscher and Dyall's exponent (At. Data Nucl. Data Tables
  67, 207 (1997)), `ζ = 3 / (2 r²)`, `r = (0.836 A^{1/3} + 0.570)` fm over
  `BOHR_IN_FM` = 52917.7249, PySCF's `gto.mole.dyall_nuc_mod` (what
  `nucmod = 'G'` uses), in the same order of operations.
- `mass_number(z)`: `A` of the round's elements, PySCF's `ISOTOPE_MAIN`:
  H 1, C 12, O 16, S 32, Br 79, I 127; `None` for any other.
- `nuclei(molecule)`: the molecule's nuclei as Gaussian charges, an error
  for an element with no carried mass number.
- `potential(basis, charges)`: V, column-major `n × n` (PySCF's
  `int1e_nuc` under `nucmod = 'G'`).
- `components(basis, charges)`: the nine `G_ab`, laid out as
  `pvp::components`' and folded by `pvp::pvp` and `pvp::pvxp` into `p·Vp`
  and `pV×p`. A slice of one charge gives that nucleus's term.

The Coulomb potential of a pair's Hermite Gaussian `Λ_tuv(p, P)` in the
normalized Gaussian at C is
`2π/p · sqrt(ζ/(p + ζ)) · R_tuv(q, P − C)`, with `q = pζ/(p + ζ)`: the
point charge's `2π/p R_tuv(p, P − C)` with the Boys argument's and the
recurrence's exponent `p → q` and a factor `sqrt(q/p)`. So both entry
points are `pvp`'s pass run with each charge's ζ. The nuclei's derivative
is not here (`pvp_gradient`'s Gaussian counterpart is not built).

**The one change to `src/pvp.rs`.** The pass behind `pvp::components`
became `pub(crate) fn pass<const K>(basis, charges, zeta, derivatives)`:
`zeta: Option<&[f64]>`, `None` the point charges (exactly the old
arithmetic) and `Some` one exponent per charge; and `derivatives`, the
`(a, b)` pairs to compute, `NINE` for the nine, `(UNDIFFERENTIATED,
UNDIFFERENTIATED)` (axis 3, which no table of a derivative is taken for)
for V itself, because the nine's pass already holds V's undifferentiated
`E` tables and V needed nothing else. The inner loop's `(c / 3, c % 3)`
became a walk over `derivatives`, so the nine's arithmetic is unchanged.
`pvp::components(basis, charges)` is `pass(basis, charges, None, NINE)`,
signatures as before. Its results were checked bit for bit before and
after the change: every bit of the nine matrices of water and H2S
(cc-pVDZ) and HBr and HI (x2c-SVPall), contracted and uncontracted, the
same (2 026 080 bytes, `cmp` identical; a throwaway test, not committed).

## PySCF honours the nuclear model

`reference/gaussian_nucleus.py` checks, on each case, that PySCF's
`int1e_pnucxp` under `nucmod = 'G'` equals `−Σ_C Z_C int1e_prinvxp` at
each nucleus under `with_rinv_zeta(ζ_C)` (largest 7.3e-16 of the largest
element, HI contracted), and that `int1e_pnucp` and `int1e_pnucxp` are the
folds of `int1e_ipnucip` (`notes/pvp.md`'s convention); it raises past
1e-12. So the references are PySCF's `int1e_nuc`, `int1e_pnucp` and
`int1e_pnucxp` directly.

## The bar and the errors

`tests/gaussian_nucleus.rs`, relative to each matrix's largest element,
HBr and HI in x2c-SVPall, contracted and uncontracted:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| V vs `int1e_nuc` (`nucmod = 'G'`) | 1e-10 | 7.2e-16 (HI uncontracted) |
| `p·Vp` vs `int1e_pnucp` | 1e-10 | 6.0e-16 (HBr uncontracted) |
| `pV×p` vs `int1e_pnucxp`, each component | 1e-10 | 2.6e-13 (HI uncontracted, y and z) |
| the point limit: V and the nine at ζ × 1e12 vs the point charges' V (`fb-integrals-host`) and `pvp::components` | 1e-12 | 1.1e-14 (HI uncontracted, V) |
| `zeta(mass_number(Z))` vs `dyall_nuc_mod` (H, Br, I), relative | 1e-14 | 0 (bit for bit) |

The bar against PySCF is `pvp`'s (#5448): the rounding of the same
recurrences. `pV×p` is again the largest, for `notes/pvp.md`'s reason: a
difference of components whose elements are up to a few hundred times its
own largest (HI uncontracted's tight s and p, to 2e6). The point limit's
bar is the shift of `q` from `p`, `p/ζ`, under 1e-13 at the tightest pair
(`p` ≈ 4e6, ζ × 1e12 ≈ 1.8e20); what is seen is rounding, the erf
saturated at every pair.

The exponents (bohr⁻²): H 2.1248e9, Br 2.4305e8, I 1.8444e8
(`reference/data/gaussian_nucleus/zeta.json`).

## The size of the effect

Gaussian against point (`reference/gaussian_nucleus.py`'s print), on the
heavy atom's largest s-s element (its tightest s with itself) and on the
whole matrix (`max |Gaussian − point| / max |point|`):

| Case | V s-s max, point → Gaussian | relative | `p·Vp` s-s max, point → Gaussian | relative | `pV×p`, whole |
|------|------|------|------|------|------|
| HBr contracted | −1285.598 → −1285.588 | 7.6e-6 | −2.069497e6 → −2.069496e6 | 7.2e-8 | 2.9e-6 |
| HBr uncontracted | −24582.51 → −24562.94 | 8.0e-4 | −9.524070e9 → −9.524061e9 | 9.5e-7 | 2.4e-5 |
| HI contracted | −3185.454 → −3185.307 | 4.6e-5 | −1.934659e7 → −1.934609e7 | 2.6e-5 | 1.6e-5 |
| HI uncontracted | −119222.9 → −117958.9 | 1.1e-2 | −4.738225e11 → −4.737429e11 | 1.7e-4 | 2.5e-4 |

(hartree.) For V and `p·Vp` the whole matrix's number (the generator's
`overall`) equals the s-s column to the digits printed: the largest
change sits on the largest element. The finite nucleus weakens the attraction
where a primitive's width nears the nucleus's (I's tightest s, exponent
about 2e6, is about 7e-4 bohr wide against a nuclear radius near 1e-4):
1 % of V's largest element in uncontracted HI, 0.08 % in HBr. `p·Vp`
moves less (1.7e-4, 9.5e-7), the gradients of the s functions vanishing
at the nucleus. Contraction hides most of it: the contracted 1s mixes the
tight primitives with looser ones the nucleus does not resolve.

## Runs

On the cloud container (4 cores shared with sibling agents, no GPU), 2
threads:

- `reference/gaussian_nucleus.py`: 0.4 s for the four cases
  (`OMP_NUM_THREADS=2`), n 37 (HBr contracted) to 112 (HI uncontracted);
  904 kB of `.npy` and `zeta.json` under `reference/data/gaussian_nucleus/`.
  A rerun reproduced every file byte for byte.
- `cargo test --locked --test gaussian_nucleus` (debug): 2.8 s for the
  three tests.
