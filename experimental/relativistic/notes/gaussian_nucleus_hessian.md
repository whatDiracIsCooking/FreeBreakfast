# gaussian_nucleus_hessian — second nuclear derivatives of V and `p·Vp` for Gaussian nuclei, contracted (#6170)

## What was built

`src/gaussian_nucleus_hessian.rs`, two functions over
`gaussian_nucleus::GaussianCharge`s, each a symmetric `3 n_atom` square,
`(3A + k, 3B + l)` at `(3A + k) 3 n_atom + 3B + l`:

- `potential_hessian(basis, charges, m)`: `Σ_μν M_μν ∂²V_μν/∂R_A∂R_B`, the
  twin of `experimental/one_electron_hessians`' `potential_hessian`;
- `pvp_hessian(basis, charges, m)`: `Σ_μν M_μν ∂²(p·Vp)_μν/∂R_A∂R_B`, the
  twin of `pvp_hessian::pvp_hessian`.

The derivative is `notes/gaussian_nucleus_gradient.md`'s once more: ζ does
not move, so the point charge's Hessian stands with its Hermite Coulomb
integrals at `q = pζ/(p + ζ)`, times `sqrt(q/p)`.

**The change to `src/pvp_hessian.rs`** is the gradient's: the private
`contracted` became `pub(crate) fn pass(basis, charges, zeta, terms)`, with
`pvp_gradient`'s `Term`, `COMPONENTS` (now `pub(crate)`), `pvp_terms` and
`coulomb_exponent`, and V as a tenth component.

**The point path is bitwise the same.** `pvp_hessian`, and `pvxp_hessian`
with three matrices and with one, at seeded random non-symmetric `M`, on
water and H2S (cc-pVDZ) and HBr and HI (x2c-SVPall), contracted and
uncontracted, written out before and after the change: 11 232 bytes,
identical (a throwaway test, not committed).

## The bars and the errors

`tests/gaussian_nucleus_hessian.rs`: H2S (cc-pVDZ) and HBr (x2c-SVPall)
contracted, seeded random symmetric `M` in `[−1, 1)`, relative to each
Hessian's largest element:

| Check | Bar | H2S V | H2S `p·Vp` | HBr V | HBr `p·Vp` |
|-------|-----|-------|------------|-------|------------|
| vs the second difference | 1e-6 | 1.6e-9 | 3.0e-9 | 5.3e-9 | 5.4e-9 |
| ζ × 1e12 vs the point modules | 1e-10 | 4.0e-15 | 2.5e-15 | 1.2e-14 | 6.4e-13 |
| `H = Hᵀ` | 1e-10 | 0 | 0 | 0 | 1.6e-16 |
| `Σ_B H_AB = 0` | 1e-10 | 2.9e-16 | 6.6e-16 | 0 | 1.6e-16 |

**The step.** `(4 D(h) − D(2h)) / 3` at `h = 5e-3` bohr, over the terms that
are not all on one atom (those move rigidly). Its truncation is `O(h⁴)`; its
rounding is at most `17/3 ε Σ|M ⊙ O| / h²` for a relative `ε` a term. The
largest error over the four, with that estimate at the machine epsilon (the
test's assertion), at four steps:

| `h` | largest error | rounding estimate, largest |
|-----|---------------|-------|
| 2.5e-3 | 4.9e-9 | 2.6e-9 |
| 5e-3 | 5.4e-9 | 6.5e-10 |
| 1e-2 | 9.0e-8 | 1.6e-10 |
| 2e-2 | 1.3e-6 (HBr V; the run stops there) | 4.0e-11 |

HBr V's error falls 16 times a halving from 2e-2 to 5e-3 (1.3e-6, 8.4e-8,
5.3e-9), the truncation's `h⁴`; at 2.5e-3 `p·Vp`'s no longer falls. 5e-3 was
the first step tried, and stayed.

### The point limit

**V.** `one_electron_hessians`' `potential_hessian`, called once on the whole
of `M`, computes the terms with bra, ket and nucleus on one atom, exactly
zero, as parts that cancel, as `potential_en_gradient` does. The test's
reference is the same function without them (`M` between atoms with every
nucleus, each atom's block with that atom's charge zero):

| Case | this module vs the whole call | the whole call vs its own parts | this module vs the parts |
|------|------|------|------|
| H2S contracted | 3.8e-12 | 3.8e-12 | 4.0e-15 |
| H2S uncontracted | 8.7e-10 | 8.7e-10 | 3.9e-13 |
| HBr contracted | 4.9e-11 | 4.9e-11 | 1.2e-14 |
| HBr uncontracted | 1.1e-8 | 1.1e-8 | 3.9e-13 |

The issue's two cases meet its bar either way.

**`p·Vp`, uncontracted**, is beyond the issue's cases and does not always
meet the bar: 1.1e-13 on H2S but 1.5e-10 on HBr in the test. This is
`pvp_hessian`'s own rounding, on the pairs with bra and ket on one atom and
the nucleus on another. That block is a function of `A − C` alone, but the
pass forms it as bra-bra + bra-ket + ket-bra + ket-ket, and for a tight pair
each of the four is far above their sum. A probe (not committed; another
seed, the point charges' pass; HI in x2c-SVPall):

| Case | max abs(H) | largest bra-bra element | the four's sum, largest | point limit | `pvp_hessian`'s change under a rigid translation |
|------|------|------|------|------|------|
| H2S contracted | 9.4e1 | 1.0e3 | 2.5 | 2.7e-15 | 4.5e-15 |
| H2S uncontracted | 6.1e3 | 7.6e9 | 8.7e3 | 3.1e-10 | 4.0e-11 |
| HBr contracted | 2.2e2 | 7.3e3 | 4.6 | 7.7e-16 | 7.3e-15 |
| HBr uncontracted | 1.6e4 | 4.1e10 | 2.4e4 | 1.5e-11 | 1.7e-11 |
| HI contracted | 3.7e2 | 3.4e7 | 2.6e1 | 3.8e-11 | 1.8e-12 |
| HI uncontracted | 6.8e4 | 2.2e12 | 9.6e4 | 7.4e-9 | 5.5e-10 |

The machine epsilon times the bra-bra column over `max |H|` is 2.7e-10,
5.6e-10 and 7.0e-9 for the three uncontracted sets, the size of the misses,
and the translation, zero in exact arithmetic, moves the point Hessian too.
With `M` between atoms alone the point limit is at most 1.5e-16 in all six. So
the test holds V everywhere, `p·Vp` whole on the contracted cases and
between atoms on the uncontracted ones, and prints the whole number there.

Forming that block from `R_tuv` differentiated by the nucleus, two Hermite
indices up with the operator's tables alone, would not cancel; it changes
the point path's bits, so it is not done here.

## The size of the effect

Point minus Gaussian, relative to the Gaussian Hessian's largest element, at
the test's random `M` (no density's): H2S 2.8e-8 (V) and 6.3e-8 (`p·Vp`),
HBr 1.0e-7 and 1.9e-7. All are under the 1e-6 bar, so the bar alone would
not tell the models apart; the errors seen, 1.6e-9 to 5.4e-9, are 18 to 35
times below the effect, and do.

## Runs

On the cloud container (4 cores shared with sibling agents), 2 threads:
`cargo test --locked --test gaussian_nucleus_hessian`, 53 s for the two
tests, nearly all the difference (325 geometries for H2S, 145 for HBr). No
Python: the reference is `gaussian_nucleus`'s integrals, held to PySCF by
`tests/gaussian_nucleus.rs`.
