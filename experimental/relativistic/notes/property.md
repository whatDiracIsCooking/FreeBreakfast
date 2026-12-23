# property — the dipole and the EFG under the X2C and DLU picture change (#5650)

## What was built

`src/property.rs`: for a one-electron operator given as its large-component
matrix `O` and its small-component `p·O p` over the uncontracted primitives,

```
O_X2C = Rᵀ ( O + Xᵀ (p·O p) X / 4c² ) R,     then Pᵀ O_X2C P
```

- `Decoupled`, a trait for "has an `X` and an `R` over the uncontracted
  set", implemented for `x2c::X2cParts` (the molecular decoupling) and
  `dlu::DluParts` (atom-diagonal `X`, and `R` as its `Decoupling` says);
- `picture_changed(parts, o, pop, c)`: the formula, any operator,
  uncontracted `N × N`;
- `dipole(uncontraction, parts, origin, c) -> [Vec<f64>; 3]`: `O = (r − O)_c`,
  `O` from `fb_integrals_host::r_moment::moment_into`, `p·O p` from
  `pvp_property::dipole`, contracted;
- `field_gradient(uncontraction, parts, at, c) -> FieldGradient`:
  `O = ∂_c ∂_d 1/|r − C|`, delta term included, the six components and
  `δ(r − C)` apart, each from `pvp_property::field_gradient`'s large and
  small pair, contracted. The transformation is linear, so the
  components' trace is still `−4π` times the transformed delta, and
  `FieldGradient::traceless()` is `O_cd − δ_cd Σ_e O_ee / 3`.

**Spin-free.** `(σ·p) O (σ·p) = p·O p + i σ·(pO × p)`; the second, spin-
dependent, term is dropped, as `x2c` drops it from `W`. No property
gradient.

## The checks

`tests/property.rs`, HBr in cc-pVDZ and in x2c-SVPall and HI in
x2c-SVPall, contracted (n 32, 37, 41; N 84, 81, 112). Each matrix's
error relative to its largest element; 30 matrices per case (3 dipole,
6 EFG components and the delta, for `x2c` and `dlu`).

| Check | Bar | Largest seen |
|-------|-----|--------------|
| molecular `X`, `R` vs `reference/property.py` (numpy over PySCF's `X`, `R`) | 1e-8 | 7.6e-11 (HI, EFG yz) |
| DLU (`Decoupling::Dlu`) vs the generator's atom-diagonal build | 1e-8 | 1.9e-13 (HI, dipole z) |
| nonrelativistic limit, `1/c²` term extrapolated out (below) | 1e-7 | 2.3e-10 (HBr x2c-SVPall, x2c EFG xy) |
| nonrelativistic limit, raw at `c × 1e4` | 1e-7 as written | **2.4e-7 (HI, EFG delta), missed**: the physical term, below |

The reference is the same formula in numpy over PySCF's decontracted
molecule (`get_xmol`, default `xuncontract`), `X` of
`x2c._x2c1e_xmatrix`, `R` of `x2c._get_r`, as `reference/x2c_soc.py`
takes them; the integrals are #5644's references' (`int1e_r`,
`int1e_sprsp`'s scalar part, the large EFG by parts from
`int1e_ipiprinv`/`int1e_iprinvip`), and the small EFG the same by parts
from `int1e_ipipprinvp`/`int1e_ipprinvpip`, which the generator checks by
its trace against `−4π Σ_a ∂_a μ(C) ∂_a ν(C)` at the nucleus (raises past
1e-7; seen 4.5e-11 to 6.8e-11). So the reference test also checks
`pvp_property`'s small EFG against libcint, at the halogen, through the
transformation. The DLU reference is `X` of `sfx2c1e._atomic_1e_x` and
each atom's own `R`, as `reference/dlu.py` builds it.

The molecular decoupling sits further from PySCF than the DLU (7.6e-11
against 1.9e-13) because `x2c` solves for `X − 1` in the `(C_L, D)`
variables and PySCF reads `X` off `C_S C_L⁻¹` (`notes/x2c.md`), while
the atomic blocks (`atomic::x2c_block`) and PySCF's `_atomic_1e_x` use
the same form; the EFG at the nucleus weights the tight functions, where
the two forms' rounding differs most.

**PySCF's own `picture_change`** (`with_x2c.picture_change((r, p·r p /
4c²))`) gives the generator's molecular dipole to 5.2e-16 (HBr cc-pVDZ),
3.3e-16, 2.8e-16 of the largest element: the same formula over the same
`X` and `R`, so it proves the plumbing, not more.

### The nonrelativistic limit

The issue's bar: at `c × 1e4` each picture-changed matrix equals the
untransformed contracted `Pᵀ O P` within 1e-7 relative (#5452's).
HBr meets it (1.7e-8 cc-pVDZ, 1.9e-8 x2c-SVPall); **HI misses it, 2.4e-7**,
on the field gradient at I, and it is not error: the difference is the
physical first-order term. A scan of the scale (exploratory, run once,
not evidence beyond its scaling) gave the largest relative difference,
same matrix:

| scale | HBr cc-pVDZ | HBr x2c-SVPall | HI x2c-SVPall |
|-------|-------------|----------------|---------------|
| 1e3 | 1.668e-6 | 1.927e-6 | 2.397e-5 |
| 1e4 | 1.668e-8 | 1.927e-8 | 2.398e-7 |
| 1e5 | 1.669e-10 | 1.926e-10 (dlu; x2c 2.30e-10) | 2.398e-9 |
| 1e6 | 1.7e-12 (dlu), 1.8e-12 | 2.0e-8 (x2c dipole z) | 3.2e-10 (x2c) |

exactly `1/c²` through `1e5`, then rounding in the molecular `X` (the
growth `notes/x2c.md` describes, here at `1e6`). The size is the
tightest primitive's: the EFG at a nucleus is weighted by its own tight
s and p functions, whose `p·O p` and `R − 1` are `~α / c²` relative; on
I in x2c-SVPall `α_max = 2.0e6` and at `c × 1e4` `α_max / c² = 1.1e-6`,
and the measured term is 0.22 of that. (HBr's `h` in #5452's limit was
1.5e-10 because the Hamiltonian's matrix is dominated by the diffuse
functions' kinetic energy; an EFG at the nucleus is not.)

So the gated check removes the `1/c²` term by one Richardson step,
`(100 f(10c) − f(c)) / 99` from `c × 1e4` and `c × 1e5`, and holds that
to the issue's 1e-7 for every matrix, both decouplings: largest 2.3e-10.
Its rounding is the two runs' own (`notes/x2c.md`'s limit errors, 1e-10
at these scales) weighted by `100/99` and `1/99`: about the `c × 1e5` run's.
The raw `c × 1e4` difference is printed beside it. The bar was not
loosened; the check was moved to where its premise (the limit is reached
at `c × 1e4` to 1e-7) holds.

## The table (not gated)

RHF densities from PySCF, committed by the generator (`<case>_density_x2c`
over `sfx2c1e`'s molecular core Hamiltonian, `<case>_density_nr` the
nonrelativistic one), contracted basis, the `molecules.json` geometries
(not equilibrium ones). Dipole: `|μ|` in a.u., nuclei included.
EFG: the halogen's traceless field gradient, the H nucleus included, its
largest principal component in a.u. (`E_h / e a₀²`).

- **untransformed**: X2C density, `Pᵀ O P` (the picture-change error);
- **X2C**: X2C density, the molecular picture change;
- **DLU**: X2C density, the DLU picture change;
- **NR**: nonrelativistic density, `Pᵀ O P`.

| Case | way | dipole | EFG |
|------|-----|--------|-----|
| HBr cc-pVDZ | untransformed | 0.43538767 | 5.781228 |
| | X2C | 0.43538857 | 5.626478 |
| | DLU | 0.43538908 | 5.626483 |
| | NR | 0.44224580 | 6.442987 |
| HBr x2c-SVPall | untransformed | 0.42033622 | 7.762830 |
| | X2C | 0.42033709 | 7.532114 |
| | DLU | 0.42033699 | 7.532133 |
| | NR | 0.48225566 | 8.463657 |
| HI x2c-SVPall | untransformed | 0.25406439 | 11.805803 |
| | X2C | 0.25406490 | 10.915881 |
| | DLU | 0.25406547 | 10.915793 |
| | NR | 0.63889415 | 15.327503 |

The test's Rust numbers and the generator's numpy ones (`summary.json`)
agree to the printed digits. What they say:

- the dipole's picture-change error is ~1e-6 a.u. (2e-6 relative on HBr,
  2e-6 on HI): the dipole samples the valence, where `X ≈ 1`, `R ≈ 1`;
- the EFG's is not: the untransformed operator overestimates the
  picture-changed value by 2.75 % (HBr cc-pVDZ), 3.06 % (HBr
  x2c-SVPall) and 8.15 % (HI);
- DLU against molecular X2C: at most 6e-7 a.u. on the dipole, 5e-6 (HBr cc-pVDZ),
  1.9e-5 (HBr x2c-SVPall) and 8.8e-5 (HI) a.u. on the EFG, two to four
  orders under the picture-change error;
- the relativistic change of the density itself (X2C against NR) is
  larger still on HI's dipole; x2c-SVPall is contracted for the X2C
  Hamiltonian, so its nonrelativistic numbers are a basis-mismatched
  reference, quoted as the issue asks.

The densities are the SCF's (orbital gradient 1e-9, rounded to 1e-7), so
a regeneration can move the table's last digit; the operator files are
byte-stable.

## Run times

On the cloud container, 2 threads, one run at a time:
`reference/property.py` 11 s in all (5.3, 2.5 and 3.4 s per case, the
first PySCF import included); `cargo test --test property` (debug) 7.6 s
for its three tests, the limit test the longest (four decouplings per
case).
