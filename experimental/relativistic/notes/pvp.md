# pvp — the nine `<∂ₐμ|V|∂_bν>`, p·Vp and pV×p from one pass (#5448)

## What was built

`src/pvp.rs`:

- `components(basis, charges) -> [Vec<f64>; 9]`: the nine
  `G_ab(μ, ν) = Σ_C −Z_C ⟨∂_a μ| 1/|r − R_C| |∂_b ν⟩` over the spherical
  AOs, each column-major `n × n`, `G_ab` at `index(a, b) = 3a + b`. On the
  host, one rayon task per bra shell, every shell pair in both orders
  (the whole matrix, so the symmetry below is a check, not a
  construction), no pair screened.
- `pvp(&g)`: `G_xx + G_yy + G_zz`, the W of spin-free X2C.
- `pvxp(&g)`: `[G_yz − G_zy, G_zx − G_xz, G_xy − G_yx]`, the spatial part
  of the one-electron spin-orbit operator.
- The one-nucleus variant is the same function: the charges are an
  argument, and a slice of one charge gives that nucleus's term
  (`std::slice::from_ref(&charges[A])`); the terms sum to the whole
  (`tests/pvp.rs`, `nuclei_terms_sum_to_the_whole`, to 1e-14).
- `MAX_MOMENTUM` (9): a pair asks the Boys function for `la + lb + 2`,
  and its tables stop at 20.

The integral is McMurchie-Davidson, as `fb-integrals-host`'s V. The
derivative of a primitive on one axis is `i x^(i−1) − 2a x^(i+1)`, so
each axis's Hermite expansion is run one power further on each side and
read off as four tables, `E`, the bra's `D`, the ket's `D'` and both
`D''` (the module's doc gives them); component `ab` takes, on each axis,
the table its derivatives ask, against one `W_tuv = −Σ_C Z_C R_tuv` to
order `la + lb + 2` per primitive pair. The Hermite Coulomb recurrence
and the one-axis expansion are copied from `fb-integrals-host` (both
`pub(crate)` there); the Boys function is that crate's source, linked
into `src/pvp/` by symlink as `experimental/one_electron_combined` links
it, so its own quadrature test runs here too.

## PySCF's convention

Settled by `reference/pvp.py` on every molecule, against PySCF's own nine
components `int1e_ipnucip` (`⟨∂_a μ| V |∂_b ν⟩` at `3a + b`, V carrying
the −Z):

- `int1e_pnucp = G_xx + G_yy + G_zz`;
- `int1e_pnucxp[c] = G_yz − G_zy, G_zx − G_xz, G_xy − G_yx` for
  c = x, y, z.

No factor of i and no sign on either. With `p = −i∇` both operators'
matrices are real: `⟨μ| p·Vp |ν⟩ = (−i)(−i)⟨μ|∇·V∇|ν⟩ = ⟨∇μ|V|∇ν⟩`, and
`⟨μ| (pV×p)_x |ν⟩ = −⟨μ| ∂_y V ∂_z − ∂_z V ∂_y |ν⟩ = G_yz − G_zy`, the bra's
derivative moved off by parts. So `pV×p` is the true operator's matrix,
real antisymmetric: anti-Hermitian, as `pV×p = −i (∇V)×p` is, `(∇V)×p`
the Hermitian spin-orbit operator. A caller after `(∇V)×p` takes `i`
times these matrices; #5457 settles its own prefactor against its
reference. The generator raises if either identity fails past 1e-12 of
the matrix's largest element; the worst was 1.5e-15 (water contracted).

## The bar and the errors

`tests/pvp.rs`, relative to each matrix's largest element, on water, H2S,
HBr and formaldehyde, contracted cc-pVDZ and uncontracted:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `p·Vp` vs `int1e_pnucp` | 1e-10 | 7.3e-16 (water contracted) |
| `pV×p` vs `int1e_pnucxp`, each component | 1e-10 | 4.9e-13 (formaldehyde uncontracted, y) |
| `G_ab(μν) = G_ba(νμ)` | 1e-13 | 2.4e-16 (HBr contracted, G_yy) |

`pV×p`'s errors are the larger because it is a difference of two
components whose elements are up to a few hundred times its own largest
(the tight s and p primitives of the uncontracted sets); its error is
the components' rounding over its own smaller scale, still three orders
under the bar. `p·Vp`'s scale is its diagonal, which nothing cancels.

## Runs

On the cloud container (4 cores, no GPU), 2 threads:

- `reference/pvp.py`: 0.5 s for the eight (molecule, contraction) cases
  (`OMP_NUM_THREADS=2`); n from 24 (water contracted) to 84 (HBr
  uncontracted). 692 kB of `.npy` under `reference/data/pvp/`.
- `cargo test --locked --test pvp` (debug): 2.7 s for both tests, all
  eight cases' nine components and the one-nucleus sum.
