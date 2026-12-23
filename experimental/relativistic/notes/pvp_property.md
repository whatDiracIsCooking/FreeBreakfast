# pvp_property — the small-component dipole and field-gradient integrals (#5644)

## What was built

`src/pvp_property.rs`, the scalar `p·O p = Σ_a ⟨∂ₐμ|O|∂ₐν⟩` a property
operator's picture change needs beside its ordinary integrals:

- `dipole(basis, origin) -> [Vec<f64>; 3]`: `Σ_a ⟨∂ₐμ| (r − O)_c |∂ₐν⟩`
  for c = x, y, z, each column-major `n × n`.
- `field_gradient(basis, at) -> FieldGradient`: for
  `O_cd = ∂²/∂C_c ∂C_d 1/|r − C|` at `C = at`, the full second derivative
  (delta term included), the six components xx, xy, xz, yy, yz, zz
  (`FIELD_GRADIENT_COMPONENTS`):
  - `small`: `Σ_a ⟨∂ₐμ|O_cd|∂ₐν⟩`;
  - `large`: the ordinary `⟨μ|O_cd|ν⟩`, from the same pass, since
    `fb-integrals-host` does not carry it;
  - `small_delta`, `large_delta`: `Σ_a ∂ₐμ(C) ∂ₐν(C)` and `μ(C) ν(C)`,
    the delta-function integrals, so `Σ_c O_cc = −4π δ` and the traceless
    gradient is the caller's subtraction `O_cd − δ_cd (Σ_e O_ee) / 3`.
- `MAX_MOMENTUM` (8): a pair asks the Boys function for `la + lb + 4`,
  and its tables stop at 20; a `#[debug_requires]` on both functions, and
  `tests/pvp_property.rs` asserts x2c-SVPall's I (d) is within it.

The operator is `1/|r − C|` itself, with no charge and no sign: the electrons'
field gradient at `C` is minus these contracted with the density. With `p = −i∇`, `⟨μ|p·O p|ν⟩ =
⟨∇μ|O|∇ν⟩`, real and symmetric.

The integral is `pvp`'s McMurchie-Davidson (each axis's Hermite
expansion run one power past each shell, read as `E`, `D`, `D'`, `D''`),
the scalar sum taking `D''` on the derivative axis and `E` on the other
two. The dipole is overlap-type: a Hermite Gaussian's first moment
about `O` is `sqrt(π/p) (δ_t1 + (P − O)_x δ_t0)`, so the moment axis
reads `T_1 + (P − O)_x T_0` of its table, about as short as calling
`fb-integrals-host`'s multipoles and shorter than threading their
derivative. The field gradient is `pvp`'s potential sum for one unit
charge at `C` with two more Hermite powers on the operator centre,
`∂/∂C_x R_tuv(p, P − C) = −R_(t+1)uv`, so component `cd` reads
`R_(tuv + e_c + e_d)`. The delta integrals are the basis functions
evaluated at `C`, not the Hermite route, so the trace identity checks
the pass. The expansion, the four tables and the Hermite Coulomb
recurrence are `pvp`'s, copied (private there and `pvp.rs` is not this
issue's); the Boys function is `pvp`'s linked source compiled again by
`#[path]`, as `pvp_gradient` does.

## libcint's convention

Settled by `reference/pvp_property.py` on every case:

- `int1e_iprip` is `⟨∂ₐμ| r_c |∂_bν⟩` at `9a + 3c + b` (its symmetry
  `G[a,c,b](μ,ν) = G[b,c,a](ν,μ)` to 1.1e-14 fixes the layout; the other
  two readings fail by 6.4).
- `int1e_sprsp` (spherical, 12 components) is, for each `r_c`, the
  quaternion `(σ_x, σ_y, σ_z, 1)` parts of `⟨σ·∇μ| r_c |σ·∇ν⟩` at
  `4c + q`; its scalar part `q = 3` is `Σ_a iprip[a, c, a]`, no factor
  of i and no sign. The generator raises past 1e-12 of the largest
  element; the worst was 1.2e-15 (HBr contracted). The reference written
  is `int1e_sprsp`'s scalar part, `r` about the common origin
  `(0.37, −0.52, 0.81)` bohr (`reference/data/pvp_property/origin.json`).
- The large field gradient is
  `ipiprinv[cd] + ipiprinv[cd]ᵀ + iprinvip[cd] + iprinvip[dc]` with the
  `rinv` origin at the nucleus (`int1e_ipiprinv = ⟨∂_c∂_dμ|1/r|ν⟩`,
  `int1e_iprinvip = ⟨∂_cμ|1/r|∂_dν⟩`, each at `3c + d`): `∫ μν ∂_c∂_d f`
  by parts twice, which is the distributional derivative, delta term
  included (PySCF's trace is `−4π μ(C)ν(C)` to 3.4e-16 for water
  uncontracted at O).

## The bars and the errors

`tests/pvp_property.rs`, relative to each matrix's largest element:
water and HBr in cc-pVDZ and HI in x2c-SVPall, contracted and
uncontracted (n from 24 to 112).

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `p·r_c p` vs `int1e_sprsp`'s scalar part | 1e-10 | 2.0e-15 (HBr contracted, y) |
| its symmetry in μν | 1e-10 | 1.7e-16 |
| large EFG at each nucleus vs PySCF | 1e-10 | 7.4e-12 (HI uncontracted at H, yy) |
| (a) small EFG vs the second difference, seeded point | 1e-6 | 7.4e-8 (HI contracted, yz) |
| (a) small EFG vs the second difference, heavy nucleus | the estimate below (≥ 1e-6) | 8.3e-6 (HI uncontracted, yy; its bar 1.3e-4) |
| every EFG matrix's symmetry in μν | 1e-10 | 1.8e-15 |
| trace identity, large, and small off a nucleus | 1e-10 | 2.5e-13 (water contracted at O, large) |
| trace identity, small, at a nucleus | the estimate below (≥ 1e-10) | 1.75e-9 (water uncontracted at O; its bar 2.8e-9), 5.6e-11 (HI uncontracted at I) |

The trace errors are of the diagonal components' largest element.

**Two bars missed as written, and what they were replaced by.** Both
are the same conditioning, the tight s functions at their own centre,
and in both the replacement is an estimate the test computes, never a
loosened constant.

### Check (a) at the heavy nucleus

The seeded points (HBr and HI, both contractions; ChaCha8 seed 5644,
within 1.5 bohr of the heavy atom and at least 0.5 bohr from every
nucleus) take the issue's step, `h = 1e-2` bohr, one Richardson level,
and meet 1e-6 with a margin of 13 (largest 7.4e-8).

At the heavy nucleus `h = 1e-2` cannot work. The pVp of a pair of
exponent `p` varies on the scale `1/sqrt(p)`; on I in x2c-SVPall
`α_max = 2.0e6`, `p = 4e6`, so `h² p = 400`, and the difference does
not converge at all: the run with `h = 1e-2` gave relative errors of
1.0 (xx, yy, zz) and 0.19–17.6 (off-diagonal) on HBr and HI, the
difference being a smooth average where the integral is a narrow peak.
The issue's estimate, rounding `1e-16 / 1e-4 × A`, then truncation
`O(h⁴)`, has the amplification `A ≈ p_max` there: for I `4e-6` from the
rounding alone at `h = 1e-2`, and a truncation `(h² p)² ≫ 1`.

So at the nucleus the step is scaled to the tightest pair's width,
`h = 3e-3 / sqrt(2 α_max)` (2.7e-6 bohr on Br, 1.5e-6 on I), and the
bar is the difference's own error, estimated in the test for each
component: `2 (rounding + truncation)`, floored at 1e-6, with

- rounding: the stencil's absolute weights after the Richardson step
  (17/3 on the diagonal, 17/12 off it) over `h²`, times `pvp`'s rounding
  of its largest element (`1e-15`, `notes/pvp.md`'s 7.3e-16 rounded up)
  times `max |f|`, over the component's largest element;
- truncation: `|R(h) − R(2h)| / 15`, a posteriori from a third step
  (`R(2h)`'s O(h⁴) error is 16 times `R(h)`'s).

The rounding term dominates (6e-5 to 1e-4 uncontracted, 2e-5
contracted): `max |f|` is the tightest s pair's own pVp, about `p_max`
times larger than the smaller-exponent pairs that set the matrix's
largest second derivative. The measured errors sit an order under the
estimates (2.1e-6 HBr contracted, 2.3e-6 HBr uncontracted, 3.0e-6 HI
contracted, 8.3e-6 HI uncontracted), since the bound adds the rounding
of every stencil point. **For I the estimate is 1.3e-4** (uncontracted;
5.0e-5 contracted) and the difference's floor, not the module, sets it:
an exploratory sweep of the step (not evidence, not repeated) found no
`h` that took HI or HBr uncontracted under 2e-6, rounding rising below
`3e-3` widths and truncation above. The analytic side is held at the
nucleus far tighter by the trace identity and the symmetry.

### The small trace at a nucleus

The tightest same-centre s pair's small components at its own centre are
zero (`Σ_a ∂ₐμ ∂ₐν` is spherical with a zero at the centre, so its field
gradient there vanishes, delta term included), but McMurchie-Davidson
reaches that zero by cancelling terms of size `~7.5 α c²` (`4αβ E^(11)_2
R_400 2π/p`, `c` the primitive's normalized coefficient). In water
uncontracted at O, `α = 11720`, `c² = 6.4e5`: terms of `5.6e10`, a
residual of 3.1e-5 against the matrix's largest diagonal element 1.8e4,
1.75e-9. The test's bar at a nucleus is `4 × 7.5 α c² ε` over that
element, floored at 1e-10, `α`, `c` the s primitive on that nucleus of
largest `α c²`: 2.8e-9 for water's O; under 1e-10 for Br and I, whose
tight p shells raise the matrix's scale (HBr uncontracted 1.6e-11, HI
5.6e-11). The large trace and every point off a nucleus meet 1e-10 as
written.

## Runs

On the cloud container (4 cores shared with sibling agents, no GPU):

- `reference/pvp_property.py` (`OMP_NUM_THREADS=2`): 0.4–0.7 s for the
  six cases; 3.3 MB of `.npy` under `reference/data/pvp_property/`, the
  largest file 100 kB (HI uncontracted, n = 112). A rerun rewrites them
  byte for byte.
- `cargo test --locked --test pvp_property` (debug, 2 test threads):
  144.7 s, almost all of it check (a)'s `pvp::pvp` calls, 37 at a seeded
  point and 55 at a nucleus, (HI uncontracted the most); the dipole and the large EFG tests
  take a few seconds.
