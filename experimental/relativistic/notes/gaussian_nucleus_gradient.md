# gaussian_nucleus_gradient — nuclear derivatives of V and `p·Vp` for Gaussian nuclei, contracted (#6169)

## What was built

`src/gaussian_nucleus_gradient.rs`, two functions over
`gaussian_nucleus::GaussianCharge`s, `3 n_atom` numbers at `3A + k` each:

- `potential_gradient(basis, charges, m)`: `Σ_μν M_μν ∂V_μν/∂R_A`, the twin
  of `fb-integrals-host`'s `potential_en_gradient`;
- `pvp_gradient(basis, charges, m)`: `Σ_μν M_μν ∂(p·Vp)_μν/∂R_A`, the twin
  of `pvp_gradient::pvp_gradient`.

A nucleus's width is its element's, so ζ does not move with the geometry.
A term still depends on `A − C` and `B − C` alone, the nucleus's own
derivative is still minus the bra's and the ket's, and the only change is
the integrals' own (`notes/gaussian_nucleus.md`): the Hermite Coulomb
integrals at `q = pζ/(p + ζ)`, times `sqrt(q/p)`.

**The change to `src/pvp_gradient.rs`.** Its private `contracted` became
`pub(crate) fn pass(basis, charges, zeta, terms)`, with `pvp::pass`'s
`zeta: Option<&[f64]>`: `None` the points, `Some` one exponent per charge.
`coulomb_exponent(p, zeta)` is the model, `(p, 1)` or `(q, sqrt(q/p))`, and
the one place the two differ. A term now names its derivative pair
`(a, b)`, and `(UNDIFFERENTIATED, UNDIFFERENTIATED)` is V itself, a tenth
component beside `G`'s nine. V's pass runs `R` to `p·Vp`'s order, two past
what V needs.

**The point path is bitwise the same.** `pvp_gradient`, and `pvxp_gradient`
with three matrices and with one, at seeded random non-symmetric `M`, on
water and H2S (cc-pVDZ) and HBr and HI (x2c-SVPall), contracted and
uncontracted, written out before and after the change: 1440 bytes,
identical (a throwaway test, not committed).

## The bars and the errors

`tests/gaussian_nucleus_gradient.rs`: HBr and HI, x2c-SVPall contracted and
uncontracted, seeded random symmetric `M` in `[−1, 1)`, relative to each
gradient's largest element:

| Check | Bar | Largest, V | Largest, `p·Vp` |
|-------|-----|------------|-----------------|
| vs the central difference of the integrals | 1e-7 | 5.3e-12 (HI uncontracted) | 5.3e-10 (HI uncontracted) |
| ζ × 1e12 vs the point modules | 1e-11 | 2.8e-15 (HI uncontracted; see below) | 4.8e-15 (HBr uncontracted) |
| `Σ_A g_A = 0` | 1e-10 | 4.3e-16 (HBr uncontracted) | 2.7e-15 (HI contracted) |

The difference is `tests/pvp_gradient.rs`'s: step 1e-3 bohr, one Richardson
level, over the terms that move alone, for `notes/pvp_gradient.md`'s reason
("What the difference contracts").

### The point limit

Against `potential_en_gradient` called once on the whole of `M`, V misses
the 1e-11 bar in one case, and the miss is that module's rounding:

| Case | this module vs the whole call | the whole call vs its own parts | this module vs the parts |
|------|------|------|------|
| HBr contracted | 3.2e-14 | 3.1e-14 | 1.1e-15 |
| HBr uncontracted | 2.1e-12 | 2.1e-12 | 1.2e-15 |
| HI contracted | 4.9e-14 | 4.8e-14 | 7.1e-16 |
| HI uncontracted | **5.6e-11** | 5.6e-11 | 2.8e-15 |

"Its parts" are the same function called on `M` between atoms with every
nucleus, and on each atom's block with that atom's charge set to zero. What
they leave out is the terms whose bra, ket and nucleus are one atom. Those
move rigidly, so their gradient is exactly zero; `potential_en_gradient`
computes them all the same, as a bra, a ket and a nucleus part that cancel,
and the tight primitives leave their rounding behind. `pvp_gradient`'s pass
skips them. So the test holds the point limit against the parts, still
`fb-integrals-host`'s numbers, at the issue's bar, and prints the other two
columns. A point-limit check downstream that runs through
`potential_en_gradient` inherits the 5.6e-11.

## The size of the effect

Point minus Gaussian, relative to the Gaussian gradient's largest element,
at the test's random `M` (no density's, so a scale and no prediction):

| Case | V | `p·Vp` |
|------|---|--------|
| HBr contracted | 5.2e-7 | 3.0e-7 |
| HBr uncontracted | 2.9e-6 | 5.3e-9 |
| HI contracted | 2.0e-7 | 8.6e-7 |
| HI uncontracted | 9.4e-5 | 3.6e-7 |

All but HBr uncontracted's `p·Vp` are above the 1e-7 bar of the difference,
so the check tells the two models apart.

## Runs

On the cloud container (4 cores shared with sibling agents), 2 threads:
`cargo test --locked --test gaussian_nucleus_gradient`, 10.2 s for the two
tests. No Python: the reference is `gaussian_nucleus`'s integrals, held to
PySCF by `tests/gaussian_nucleus.rs`.
