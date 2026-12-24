# `experimental/grid/tests/data/`

PySCF's default DFT grid, taken apart, for `fb-grid`'s tests to compare
against without PySCF. Every file is written by `tools/grid/reference.py`
(PySCF 2.14.0 at the commit that added it; `index.json` records the version)
and is never hand-edited:

```sh
uv sync --frozen --group tools
uv run --group tools python tools/grid/reference.py          # rewrite them all
uv run --group tools python tools/grid/reference.py --check  # compare, 1e-12
```

`--check` regenerates into a temporary directory and compares each file with
the one here: arrays element by element at 1e-12 relative to the larger of
the element and the array's largest element; JSON numbers at 1e-12 relative
to the larger of the two and 1 (so an `error` near zero is held to 1e-12
absolute); every other value, every key and every file name exactly, but
`index.json`'s `pyscf_version`. A file missing or extra is a difference.

## Conventions

- **Units: bohr** for every coordinate and radius; weights are volumes in
  bohr³ (the radial table's `dr` aside, below).
- **Arrays are `.npy`, little-endian float64** (`<f8`, the one dtype
  `fb_io::npy::read_npy` reads), C order as numpy writes them;
  `read_npy` returns them first axis fastest. Integer columns (a Lebedev
  count) are stored as float64 and are exact.
- **Tables are JSON.** Each golden has a JSON header naming its arrays, their
  `shape`, their `columns` and each case's parameters, so a test reads
  geometries, seeds, levels and element lists from here rather than
  repeating them. A table of several cases is one array of their rows
  concatenated, case by case, each case's first row at its `offset`.
- **The scheme**, each piece passed to PySCF by name: `radi.treutler_ahlrichs`
  with PySCF's atom-specific `xi` (`radi.ATOM_SPECIFIC_TREUTLER_GRIDS`, on by
  default), the Lebedev rules, `gen_grid.nwchem_prune` over
  `radi.BRAGG_RADII`, the levels of `gen_grid.RAD_GRIDS` and `ANG_ORDER`,
  and `gen_grid.original_becke` with `radi.treutler_atomic_radii_adjust`
  over `radi.BRAGG_RADII`; `ssf` alone takes `gen_grid.stratmann` in place
  of `original_becke`, every other piece unchanged.

## The files

### `index.json`

`goldens`: the seven goldens' names, each `<name>.json` here; `pyscf_version`.

### `radial`: `radial.json`, `radial.npy`

PySCF's Treutler-Ahlrichs rule as `radi.treutler_ahlrichs(n_rad, Z)` returns
it, for H, C, O, S, Fe and Kr at the radial counts of levels 0, 3 and 9.
`radial.npy` is (rows, 2), columns `r_bohr`, `dr`, each case's `n_rad` rows
in PySCF's order (ascending radius). **`dr` is the bare radial weight, with
no 4π r² in it**: `gen_atomic_grids` multiplies it in,
`radial_weight = 4π r² dr`, so `Σ dr f(r)` is `∫ f dr` and
`Σ 4π r² dr f(r)` is `∫ f d³r` for spherical f. Each case: `z`, `level`,
`n_rad`, `xi` (the M4 mapping's scale for that element), `offset`.

### `atomic_shells`: `atomic_shells.json`, `atomic_shells.npy`

The per-radial-shell table `gen_atomic_grids` builds by default, for every
element H to Kr (Z = 1..36) at levels 0, 3 and 9: (rows, 3), columns
`r_bohr`, `radial_weight` (**= 4π r² dr**, the weight `gen_atomic_grids`
multiplies each Lebedev weight by), `n_lebedev` (the shell's Lebedev point
count after NWChem pruning), each case's `n_rad` rows in ascending radius.
Each case: `z`, `level`, `n_rad`, `n_ang` (the level's unpruned Lebedev
count), `n_points` (the atomic grid's size, `Σ n_lebedev`),
`bragg_radius_bohr` (the radius the pruning scales by), `offset`.

PySCF's pruning has one quirk a port must keep: for the 50-point rule
(`n_ang` = 50: H and He at level 0) `nwchem_prune` indexes the Lebedev
counts `[38, 50, 74, ...]` with `[1, 2, 2, 2, 1]`, so its middle shells take
**74** points, more than the unpruned 50. Every other case's largest shell
count is its `n_ang`.

### `atomic_points`: `atomic_points.json`, `atomic_points.npy`

The full `gen_atomic_grids` coordinates (about the nucleus at the origin)
and weights for H, C and O at level 3 and Fe at level 1: (rows, 4), columns
`x_bohr`, `y_bohr`, `z_bohr`, `weight` (= `radial_weight` × the Lebedev
weight, whose weights sum to 1 on each rule). **Point order is
`gen_atomic_grids`'**: the shells grouped by their Lebedev count, the
counts ascending; within one count, the shells in ascending radius taken
12 at a time (`lib.prange(0, n, 12)`); within such a group of shells,
Lebedev point outermost and shell innermost (point j of shell i at
`j * group + i`), the Lebedev points in PySCF's `MakeAngularGrid` order.
Each case: `z`, `level`, `n_points`, `offset`.

### `becke`: `becke.json`, `becke_<name>_points.npy`, `becke_<name>_weights.npy`

Every atom's normalised Becke partition weight `w_A(r) = P_A(r) / Σ_B P_B(r)`
at seeded random points, for `water` (`tests/data/h2o.xyz` of the tree),
`formaldehyde` (C–O 1.205 Å, C–H 1.111 Å, H–C–O 121.8°, in the xz plane)
and `random4` (four atoms drawn from H, C, O, uniform in a 4-bohr cube,
redrawn until no two nuclei are nearer than 1.5 bohr; seed and bounds under
`random4`). The weights come from PySCF's own C partition: `get_partition`
called with each atom's "grid" the points themselves at unit volume.
`_points` is (points, 3); `_weights` is (points, natm), column A atom A in
the case's input order. The points: `box_points` uniform in the nuclei's
bounding box padded by `box_pad_bohr`, then for each atom in order
`cloud_points_per_atom` drawn from a Gaussian of width `cloud_sigma_bohr`
about it, all from `numpy.random.default_rng(seed)`. Each case: `name`,
`z`, `coords_bohr` (natm × 3), `seed`, the two file names and shapes.

### `molecular`: `molecular.json`, `molecular_<name>.npy`

The whole molecular grid of `water` and `formaldehyde` (the geometries
above) at level 3, from `gen_atomic_grids` and `get_partition` directly:
**unsorted** (`Grids.build` reorders points and pads them to its alignment;
neither is done), atoms in input order, each atom's block its atomic grid
in `atomic_points`' order, moved onto the nucleus, with weight
`vol × w_A`. (rows, 4), columns `x_bohr`, `y_bohr`, `z_bohr`, `weight`.
Each case: `name`, `z`, `coords_bohr`, `level`, `file`, `shape`,
`atom_counts`, `atom_offsets` (atom A's first row).

### `errors`: `errors.json`

PySCF's own integration error on the **tree's** SAD densities, at levels 1,
3 and 5: per element (`atoms`), `∫ ρ_Z − Z` on that element's atomic grid;
per molecule (`molecules`: water, formaldehyde), `∫ Σ_B ρ_{Z_B}(|r − R_B|) − N`
on the molecular grid, N the electron count. Each row: `level`, `n_points`,
`integral`, `error` (= `integral − Z`, or `− N`, in float64). `missing` is
the elements H to Kr the tree's cc-pVDZ does not carry (K, Z = 19), which
have no row.

The densities are the tree's: the basis is read from
`data/basis/cc-pVDZ.json` (BSE JSON, parsed by the generator as
`fb_io::basis` parses it: shells in document order, a general contraction
one shell per column; never PySCF's builtin cc-pVDZ, which contracts
differently), and each element's density matrix D is its stamp
`data/sad/cc-pVDZ/<Z>.npy`. **No PySCF AO is evaluated**, so no AO order is
mapped: D is over the atom's spherical AOs in fb-basis' order (shell by
shell, each shell's 2l + 1 functions together), each function
`R_s(r) Y_lm`, with `Y_lm` a unit-normalised real harmonic and
`R_s = Σ_k c_k n_l(α_k) r^l e^{−α_k r²}` the BSE coefficients over
unit-normalised primitives, **not renormalised** (fb-basis'
`primitive_normalized`; PySCF would renormalise each contraction, a
difference of up to about 1e-6 in an overlap diagonal). The m-average of the
density is then

    ρ_Z(r) = (1/4π) Σ_l Σ_{s,t of momentum l} T_st R_s(r) R_t(r),
    T_st = Σ_m D[(s,m), (t,m)],

which is the density itself, the stamps being spherical. Each atom's row
holds `trace_ds`, `Σ_l Σ_st T_st S_st` with S the analytic radial overlap
in the same normalisation: the generator refuses a stamp whose `trace_ds`
is off Z by more than 1e-9 (every one is within 1.1e-14), and a level-5
integral off Z by more than 1e-5 (every one is within 1e-10), which is what
shows the density is the stamp's.

### `ssf`: `ssf.json`, `ssf_becke_<name>_weights.npy`, `ssf_molecular_<name>_level<L>.npy`

The `becke`, `molecular` and molecular `errors` cases again under
Stratmann, Scuseria and Frisch's partition (Chem. Phys. Lett. 257, 213
(1996)), `get_partition` with `becke_scheme=gen_grid.stratmann` and every
other argument as above. At PySCF 2.14.0 that scheme takes
`get_partition`'s Python path (its C one serves only `original_becke` and
`becke_lko`), which for each pair adjusts `ν_AB` by Treutler's
`ν + a_AB (1 − ν²)` **before** the scheme, so the pair factor is
`s(ν) = ½ (1 − g(ν))` at the adjusted `ν`, with
`g(ν) = (35x − 35x³ + 21x⁵ − 5x⁷) / 16`, `x = ν / a`, `a` = 0.64 (the
header's `a`), and `g = ±1` for `|ν| ≥ a`. PySCF's `stratmann` is that cell
function alone: none of the paper's screening is applied, and every weight
is `P_A / Σ_B P_B`. Header keys: `becke_scheme`, `a`, `row_sum_bar`,
`becke`, `molecular`.

- `becke.cases`: the three `becke` cases, `name`, `z`, `coords_bohr`,
  `seed`, `points_file` and `points_shape` as `becke.json` has them (the
  points are `becke_<name>_points.npy`, not stored again), and
  `weights_file`, `weights_shape`: (points, natm), column A atom A's
  normalised weight, as `becke`'s. The generator refuses a row that sums
  to 1 over the atoms worse than `row_sum_bar` (1e-14, absolute; every one
  is within 5.6e-16).
- `molecular.cases`: water and formaldehyde, each at `molecular.levels`
  1, 3 and 5 (molecule outermost), `ssf_molecular_<name>_level<L>.npy`
  the grid's weights **alone**, shape (points,), `vol × w_A` in the
  `molecular` golden's point order: atoms in input order, each atom's
  block its atomic grid at that level in `atomic_points`' order, moved
  onto the nucleus (at level 3 the points are `molecular_<name>.npy`'s).
  Each case: `name`, `z`, `coords_bohr`, `level`, `file`, `shape`,
  `atom_counts`, `atom_offsets`, and the `errors` row's integral on this
  grid of the superposed SAD density in the tree's cc-pVDZ (`basis_file`,
  `stamps`; the densities `errors` describes): `electrons` (N),
  `integral`, `error` (= `integral − N`, in float64).

### `xc`: `xc.json`, `xc_<code>.npy`, `xc2.json`, `xc2_<code>.npy`, `xc3.json`, `xc3_<code>.npy`

libxc's pointwise values of the functionals `fb-grid` hand-writes, written
by their own generator, `tools/grid/reference_xc.py`, never by
`reference.py` (whose `--check` skips every `xc*` file; this one's compares
only them, each element at 1e-12 relative to itself, the ladder spanning
eleven decades):

```sh
uv run --group tools python tools/grid/reference_xc.py          # rewrite them
uv run --group tools python tools/grid/reference_xc.py --check  # compare, 1e-12
```

Each is `pyscf.dft.libxc.eval_xc(<code>, ..., spin=0, deriv=1)` with the
functional alone, passed by its libxc name: `LDA_X` (Slater), `LDA_C_VWN`
(**VWN5**, which PySCF 2.14.0's alias `VWN` is too: `parse_xc('lda,vwn')`
resolves to libxc ids 1 and 7; VWN_RPA, id 8, is its `vwn3` or `vwn_rpa`),
`LDA_C_PW` (PW92), `GGA_X_PBE`, `GGA_C_PBE`, `GGA_X_B88` (Becke 88),
`GGA_C_LYP` and `LDA_C_VWN_RPA`. The last case, `B3LYP`, is a sum, B3LYP's
semilocal part (its 0.2 of exact exchange is no pointwise value), passed as
its components, `0.08*LDA_X + 0.72*GGA_X_B88 + 0.19*LDA_C_VWN_RPA +
0.81*GGA_C_LYP`; the generator checks it to be libxc's `HYB_GGA_XC_B3LYP`,
1e-12 relative at every ladder point. Unpolarised, in libxc's conventions:
`e = ρ ε_xc` (an energy density, bohr⁻³ hartree),
`vrho = ∂e/∂ρ`, and for the GGAs `vsigma = ∂e/∂σ` with σ = |∇ρ|².

`xc.json`: `pyscf_version` and `libxc_version` (2.14.0 and 7.0.0 at the
commit that added it; neither compared), `spin` (0), `deriv` (1),
`rho_ladder` (45 densities log-spaced from 1e-8 to 1e3, four a decade),
`s_ladder` (21 reduced gradients 0, 0.5, ..., 10), and `functionals`, one
case each in the order above: `code`, `libxc_id`, `libxc_name` (libxc's own
description), `family` (`lda` or `gga`), `dens_threshold` and
`sigma_threshold` (libxc's defaults for it, read off the initialised
functional), `n_rho`, `n_s` (1 for an LDA), `file`, `shape`, `columns`.
`B3LYP` has `components`, its `[coefficient, code]` pairs, in place of
`libxc_id` and `libxc_name`, and the largest of its components' thresholds.

`xc_<code>.npy` (code lower-cased, e.g. `xc_gga_x_pbe.npy`) is
(`n_rho` × `n_s`, columns): an LDA's columns `rho`, `e`, `vrho`, one row per
kept density; a GGA's `rho`, `sigma`, `e`, `vrho`, `vsigma`, density-major,
each density's `n_s` rows at s = `s_ladder`, where
σ = (2 (3π²)^{1/3} ρ^{4/3} s)².

Two of libxc's cuts shape the rows. Below `dens_threshold` it writes zeros
(an exchange functional compares ρ/2, a spin channel's density, so its
zeros reach 2 `dens_threshold`): a ladder density is kept only past twice the
threshold, never written as zeros, so `n_rho` counts the kept ones (all 45
at these thresholds, 1e-15 and, for `GGA_C_PBE`, 1e-12, for `GGA_C_LYP`
and so `B3LYP`, 1e-14). And it evaluates
at max(σ, `sigma_threshold`²): the s = 0 rows store σ = 0 and are libxc's
values at σ = `sigma_threshold`² (1e-40, 1e-32, 5e-38), off σ = 0's by `vsigma` × σ, far
below 1e-12 relative.

**The second partials**, `xc2.json` and `xc2_<code>.npy`, are the same call
at `deriv=2` with the same functionals, points, thresholds and rows (each
`xc2` row's `rho` and `sigma` are the `xc` row's to the bit). The columns
are `rho`, `v2rho2` for an LDA, and `rho`, `sigma`, `v2rho2` = ∂²e/∂ρ²,
`v2rhosigma` = ∂²e/∂ρ∂σ, `v2sigma2` = ∂²e/∂σ² for a GGA. `xc2.json` has
`xc.json`'s keys (`deriv` is 2) and one more in each case,
`limit_columns_at_s0`: the columns whose s = 0 rows are **not libxc's**.
That is `v2sigma2` of `GGA_X_B88` and `B3LYP` alone. libxc's closed form
for B88 there is a difference of terms in 1/x² (x the reduced gradient) and
is up to 0.375 of the value off, so those rows hold the σ → 0 limit instead,
`4 γ β² / ρ⁴` (β = 0.0042, γ = 6), times 0.72 for `B3LYP`; the generator
checks libxc's value at s = 1e-4 against it, within x² relative.

**The third partials**, `xc3.json` and `xc3_<code>.npy`, are the same at
`deriv=3`: `rho`, `v3rho3` for an LDA, and `rho`, `sigma`, `v3rho3` = ∂³e/∂ρ³,
`v3rho2sigma` = ∂³e/∂ρ²∂σ, `v3rhosigma2` = ∂³e/∂ρ∂σ², `v3sigma3` = ∂³e/∂σ³ for
a GGA. `xc3.json` has `xc2.json`'s keys. Its `limit_columns_at_s0` are
`v3rhosigma2` and `v3sigma3` of `GGA_X_B88` and `B3LYP`, where libxc's closed
form is a difference of terms in 1/x² and 1/x⁴: those rows hold the limits
−16 γβ²/ρ⁵ and −2^{5/3} γβ² (1 + 6γβ)/ρ^{20/3}, times 0.72 for `B3LYP`, which
the generator checks against libxc at s = 1e-2, within 2x² relative.

The generator refuses a second or third partial off a five-point central
difference of each of libxc's own partials one order down (relative step 1e-3,
every ladder point but the ends of either ladder, a mixed one along both
variables), over 1.1e-9 (second) or 1.4e-9 (third) of the point's energy scale;
the largest are 1.2e-10 and 2.1e-10, `GGA_C_PBE`'s.

**The meta-GGAs**, `xc.json`'s `mgga` section and `xc_mgga_*.npy`: value and
first partials of `MGGA_X_TPSS`, `MGGA_C_TPSS`, `MGGA_X_R2SCAN` and
`MGGA_C_R2SCAN`, columns `rho`, `sigma`, `tau`, `e`, `vrho`, `vsigma`,
`vtau` = ∂e/∂τ, with τ = ½ Σ_i |∇φ_i|² over both spins, as libxc takes it. The
section has the ladder, `rho` (every other density of `rho_ladder`), `s` (0 to
5) and `alpha` (0 to 5), α = (τ − τ_W)/τ_unif, `τ_W = σ/(8ρ)`,
`τ_unif = (3/10)(3π²)^{2/3} ρ^{5/3}`; the rows are density-major, then s, then
α, **without (s, α) = (0, 0)**, where τ is 0 and τ_W/τ is 0/0. At α = 0 τ is
τ_W (1 + 2⁻⁴⁹): libxc clamps at τ_W >= τ, where TPSS's partials jump. Each case
in its `functionals` has the keys above and `parameters`, libxc's external
ones by name. libxc's own rounding is past 1e-13 of some values where terms
cancel: `vtau` of `MGGA_X_TPSS` at (0, 1), whose exact value is 0; `vtau` of
`MGGA_C_TPSS` and `MGGA_C_R2SCAN`; and all of `MGGA_C_TPSS` at s = 5.
They are evaluated with libxc's zeta threshold at 1e-60, as `xc_spin`'s empty
channels: `MGGA_C_TPSS` holds PBE correlation at ζ = 1, up to 7e-11 off at the
default.

**The range-separated hybrids**, its `rsh` section and `xc_rsh_*.npy`: the
semilocal parts of `HYB_GGA_XC_CAM_B3LYP` and `HYB_GGA_XC_WB97X` at the GGAs'
rows, columns and thresholds. Each case has `omega`, `alpha` and `beta` in libxc's
convention (α of exact exchange at every range, β more of its erfc(ωr)/r
part), `parameters`, and `components`: CAM-B3LYP's `[coefficient, code]`
pairs, 0.35 `GGA_X_B88` + 0.46 `GGA_X_ITYH` + 0.19 `LDA_C_VWN` +
0.81 `GGA_C_LYP`, which the generator checks libxc to sum, and none for wB97X,
one functional of its own. The section's last case is that `GGA_X_ITYH`, B88
attenuated, alone, at CAM-B3LYP's ω = 0.33 (libxc's default for it is 0.2).

### `xc_spin`: `xc_spin.json`, `xc_spin_<code>.npy`

The same functionals' **polarised** values, from the same generator: libxc's
at `spin=1`, `deriv=2`, the energy density and every first and second partial
in one array. `e = ρ ε_xc` with ρ = ρ_a + ρ_b, and its partials are with
respect to ρ_a, ρ_b, σ_aa = |∇ρ_a|², σ_ab = ∇ρ_a·∇ρ_b and σ_bb = |∇ρ_b|².
σ_ab is one variable, so `vsigma_ab` is the whole of its coefficient.

**The columns** of a GGA's array (26), in order; an LDA's are those without
`sigma` in their name (8):

| columns | names |
| --- | --- |
| 0–1 | `rho_a`, `rho_b` |
| 2–4 | `sigma_aa`, `sigma_ab`, `sigma_bb` |
| 5 | `e` |
| 6–7 | `vrho_a`, `vrho_b` |
| 8–10 | `vsigma_aa`, `vsigma_ab`, `vsigma_bb` |
| 11–13 | `v2rho2_aa`, `v2rho2_ab`, `v2rho2_bb` |
| 14–19 | `v2rhosigma_a_aa`, `_a_ab`, `_a_bb`, `_b_aa`, `_b_ab`, `_b_bb` |
| 20–25 | `v2sigma2_aa_aa`, `_aa_ab`, `_aa_bb`, `_ab_ab`, `_ab_bb`, `_bb_bb` |

**The rows** run over four loops, the first outermost:

1. the total density ρ, the case's `rho`: for an LDA all 45 of `rho_ladder`,
   for a GGA every other one (23), so that an array is 1 MB;
2. the polarisation ζ, `zetas` = 0, 0.3, 0.9, 1: ρ_a = ρ (1 + ζ)/2 and
   ρ_b = ρ (1 − ζ)/2;
3. for a GGA, s in `s_ladder` (21): each channel's own reduced gradient,
   |∇ρ_x| = 2 (6π²)^{1/3} ρ_x^{4/3} s, which at ζ = 0 is the closed shell's;
4. for a GGA at ζ < 1, the cosine c of the angle between the two gradients,
   `cosines` = 1, 0, −1: σ_ab = c |∇ρ_a| |∇ρ_b|. At ζ = 1 the beta channel is
   empty (ρ_b = σ_ab = σ_bb = 0) and there is one row.

So a density has 3 + 1 rows for an LDA and 3 × 21 × 3 + 21 = 210 for a GGA.

**Thresholds**, by row:

- **ζ < 1**: libxc's defaults, the case's `dens_threshold` and
  `sigma_threshold`, which it compares with each channel. A density is kept
  when its smallest channel, 0.05 ρ, is past twice `dens_threshold`; all are.
- **s = 0**: the row stores σ = 0 and holds libxc's values at
  σ_aa = σ_bb = `sigma_threshold`², σ_ab = 0 (a total σ of twice that), at
  ζ = 1 too. It matters to 1e-12 for `GGA_C_PBE`'s `v2sigma2` at ρ = 1e-8
  alone, by 4e-11.
- **ζ = 1**: libxc puts an empty channel at its density threshold and
  1 − ζ at its zeta threshold, and at their defaults the row is not the empty
  channel's (`GGA_C_LYP`'s `v2rhosigma_b_bb` at ρ = 1e3 is −3e9, not −2e-10). These rows are
  evaluated at `empty_dens_threshold` (1e-30) and `empty_zeta_threshold`
  (1e-60), at the next double of ρ_a for which libxc's ζ is exactly 1 (within
  a few ulps of the stored one). They are to be compared at ρ_b = 0.

**What ζ = 1 holds**: the limit ρ_b → 0⁺, but for the case's
`dropped_columns_at_zeta1`, which diverge there, as a power of 1 − ζ or of
ρ_b. Those hold libxc's convention, every (1 − ζ)^p and all its derivatives 0:
the partial of the rest. An empty channel's exchange is 0 with every partial.
`limit_columns_at_zeta1` are `GGA_C_LYP`'s (and its part of `B3LYP`'s) whose
finite limit libxc's clamp misses, `vsigma_bb` by a third: they hold the closed
form (the generator's `lyp_at_empty_beta`).

**What is not libxc's elsewhere**: `limit_columns_at_s0`, the B88 limit of
`xc2` above in each channel, `2 γ β² / ρ_x⁴`; and a column that is 0 by the
functional's form, where libxc leaves rounding and the array holds 0
(exchange's across the two channels; at ζ = 1 also its beta's, and
`GGA_C_LYP`'s `e`, `vrho_a`, `vsigma_aa`, `v2rho2_aa` and `v2rhosigma_a_aa`).

`xc_spin.json`: `pyscf_version`, `libxc_version`, `spin` (1), `deriv` (2),
`zetas`, `cosines`, `s_ladder`, the two empty-channel thresholds, and
`functionals`, `xc.json`'s cases with `rho` for `n_rho` and the three column
lists named here.

The generator refuses: a ζ < 1 row off `eval_xc`'s; a ζ = 0, c = 1 row off the
`xc` and `xc2` goldens by the chain rule, over 1e-12 (`check_closed_shell`;
at s ≥ 8 of the density's s = 0 energy scale, for `GGA_C_PBE`'s cancellation
there); a second partial off the five-point difference of either of its first
ones (`check_second_spin`, the interior rows); and a ζ = 1 row off a small ρ_b's
(`check_empty`,
which also moves the empty channel's threshold 1e5 either way).

### `ks`: `ks.json`, `ks_<name>_*.npy`

Kohn-Sham references for `water` and `formaldehyde` (the geometries above)
in the **tree's** cc-pVDZ, written by `tools/grid/reference_ks.py`, not
`reference.py`, under the same 1e-12 comparison:

```sh
uv run --group tools python tools/grid/reference_ks.py          # rewrite the ks* files
uv run --group tools python tools/grid/reference_ks.py --check  # compare, 1e-12
```

`--check` compares only the `ks*` files, and **does not rerun the SCF**: it
reads D back from the committed `ks_<name>_dm.npy` and regenerates
everything else from it (write mode, too, computes everything from the D it
has just written and read back), so every file holds 1e-12 whatever the
SCF's convergence. The whole run takes seconds (`OMP_NUM_THREADS=1`).

**AO order and normalisation are the tree's.** The basis is read from
`data/basis/cc-pVDZ.json` as `reference.py`'s `basis_shells` reads it
(shells in document order, a general contraction one shell per column) and
handed to PySCF as an explicit basis, one PySCF shell per column; atoms in
input order, each atom's shells in that order, each shell's 2l + 1
functions together, m = −l..l (p as x, y, z), the real solid harmonics of
`fb_basis::solid_harmonic_block`. Each AO is
`Σ_k c_k N(α_k, l) e^{−α_k r²} × harmonic`, fb-basis'
`primitive_normalized` scale with the contraction **not renormalised**;
PySCF renormalises each contracted function to unit norm, so the tree's AO
is PySCF's times the shell's `norm` = `sqrt(cᵀ S_prim c)` (S_prim the
overlap of the unit-normalised primitives; the tree's diag(S) is
`norm²`, and every `norm` here is 1 to within 5.6e-7). AO values and derivatives are PySCF's times `norm`; D is
PySCF's divided by `norm_μ norm_ν`; V_xc is PySCF's times
`norm_μ norm_ν`. The generator checks that conversion against its own
closed-form evaluation of every shell (all ten derivative components, at
every point) and refuses a difference over 1e-13 relative to the larger of
the two values and the component's largest over the shell and points
(`ao_closed_form_worst`; every one is within 6.1e-16).

**The grid** is PySCF's default scheme, each piece passed by name as above,
with `becke_scheme = gen_grid.stratmann` (the `ssf` golden's partition),
built by `dft.Grids` (sorted by `arg_group_grids`, no padding:
`alignment = 0`). The point set is the `ssf` molecular grid's at the same
level, so `n_points` there and here agree; only the order differs, which
moves E_xc and V_xc by rounding alone.

**The gradient's scheme is SSF too.** At PySCF 2.14.0
`grad.rks.grids_response_becke` carries `gen_grid.stratmann`'s cell
function and its derivative (its `get_smooth_function_derivative` has a
`stratmann` branch, with Treutler's adjustment applied before the step as
in `get_partition`), so the gradient golden needs no fallback to
`Scheme::OriginalBecke`: energies, potentials and gradients share one
partition.

**Cutoffs**, under `cutoffs` in the header. PySCF's AO value cutoff
(`grids.cutoff`, default 1e-15), its density pair screening (`ni.cutoff`,
default 1e-13), the AO mask `get_vxc_full_response` builds
(`gen_grid.make_mask`, default 1e-15, wrapped to pass the smaller value)
and libxc's sigma threshold (`xc_func_set_sigma_threshold`) are all set to
1e-300, and the grid builds no AO mask (`non0tab = None`): none screens
anything on these grids. **libxc's density threshold cannot be turned
off**: libxc 7.0.0's PBE returns NaN at ρ ≲ 1e-27, so it is set to
`libxc_density_threshold` = 1e-24 (from libxc's default of 1e-15) for both
functionals, and a point below it contributes nothing to E_xc, V_xc or the
gradient. Each energy row records the points under it
(`below_threshold_points`) and a bound on the E_xc they drop,
`below_threshold_bound` = `Σ_g w_g 2.273 C_x ρ_g^{4/3}` (Lieb-Oxford over
Slater exchange, `C_x = ¾ (3/π)^{1/3}`): at most 5.2e-30 hartree, so a
consumer computing with no threshold at all agrees with these energies to
rounding. `dense_exc_difference` (E_xc, absolute) and
`dense_vxc_difference` (V_xc, relative to its largest element) compare
`nr_rks` with a dense numpy evaluation from unscreened AOs on the same
points: every one is 0 or within 1.6e-15, so no PySCF screening is left in.

**The files**, each case's names in its row of `cases`:

- `ks_<name>_dm.npy`: (nao, nao), D, the converged RKS/PBE density matrix
  (`scf`: `pbe,pbe` on the level-3 SSF grid, `conv_tol` 1e-12, PySCF's
  default libxc thresholds), in the tree's AOs, `trace(D S)` = `trace_ds`
  (S the tree's overlap; the generator refuses one off N by 1e-10). A fixed
  input: nothing relies on it being stationary.
- `ks_<name>_points.npy`: (200, 3), every `point_stride`-th point of the
  level-1 molecular grid (`point_level`) in the `molecular` golden's
  order (atoms in input order, each atom's block in `atomic_points`'
  order, unsorted), from the first.
- `ks_<name>_ao.npy`: (10, points, nao), C order, so `[k, p, μ]`: AO μ's
  derivative k at point p, k in `derivatives` order: value, x, y, z, xx,
  xy, xz, yy, yz, zz (PySCF's `eval_ao(deriv=2)` order).
- `ks_<name>_rho.npy`: (points, 5), columns `rho_columns`: ρ, ∂ρ/∂x,
  ∂ρ/∂y, ∂ρ/∂z, σ = |∇ρ|², from D at those points.
- `ks_water_tau.npy`: (points,), τ = ½ Σ_μν D_μν ∇φ_μ · ∇φ_ν there
  (`eval_rho` with `xctype="MGGA"`), for water alone (its row's `tau_file`
  and `tau_shape`).
- `ks_<name>_vxc_<functional>_level<L>.npy`: (nao, nao), V_xc from
  `numint.nr_rks` at D, for `functionals` `lda_vwn` (`lda,vwn`: Slater +
  VWN5, libxc 1 and 7) and `pbe` (`pbe,pbe`, libxc 101 and 130) at
  `xc_levels` 1 and 3. Its row in `energies` (functional outermost, then
  level): `functional`, `xc_code`, `level`, `n_points`, `electrons` (∫ρ on
  that grid), `exc` (E_xc), the two dense differences and the threshold's
  two numbers above, `file`, `shape`.
- `ks_<name>_grad_<functional>.npy`: (natm, 6), columns `grad_columns`,
  atoms in input order, at `grad_level` 1, ∂E_xc/∂R_A in hartree/bohr at
  fixed D with the grid response (`get_vxc_full_response`, the
  `grid_response=True` path): `weight_*`, the weight-derivative part alone,
  `Σ_g e(r_g) ∂w_g/∂R_A` (e = ρ ε_xc, the same loop over
  `grids_response_cc`); `xc_*`, the whole xc contribution: that, the
  points moving with their atom, and the AOs' own derivative,
  `2 Σ_{μ on A} Σ_ν (∂V_xc)_{μν} D_{νμ} + excsum_A` as `grad.rks` adds it.
  Its row in `gradients`: `functional`, `xc_code`, `level`, `file`,
  `shape`, `translation` (the largest |Σ_A xc| component; the generator
  refuses one over `bars.translation`, 1e-10, and every one is within
  2.7e-15), and a central difference of E_xc at fixed D (step
  `bars.fd_step`, 1e-4 bohr, atom `fd_atom`'s axis `fd_axis`) against the
  `xc` column, `fd_error` (refused over `bars.fd`, 1e-7; every one is within
  2.2e-9, the difference's own h² error).

Header keys besides `cases`: `pyscf_version` (not compared),
`libxc_version` (compared: another libxc is a difference), `basis_file`,
`becke_scheme`, `gradient_scheme`, `point_level`, `xc_levels`,
`grad_level`, `scf`, `functionals`, `derivatives`, `rho_columns`,
`grad_columns`, `cutoffs`, `bars`. Each case: `name`, `z`,
`coords_bohr`, `nao`, `shells` (each `atom`, `l`, `first_ao`, `norm`),
`trace_ds`, and the file names and shapes above.

### `kohn_sham`: `kohn_sham.json`, `kohn_sham_<name>_<functional>_dm.npy`

Converged closed-shell Kohn-Sham SCFs for `tests/kohn_sham.rs`, written by
`tools/grid/reference_kohn_sham.py`, not `reference.py` (whose `--check`
skips every `kohn_sham*` file), in a few seconds:

```sh
OMP_NUM_THREADS=1 uv run --group tools python tools/grid/reference_kohn_sham.py
```

PySCF's density-fitted RKS (`dft.RKS(mol).density_fit`) of `water` and
`formaldehyde` for `lda_vwn` and `pbe`, over the `ks` golden's basis,
functionals, SSF grid (at `level` 3) and AO cutoffs, J fitted in the
tree's cc-pVDZ-JKFIT (`aux_basis_file`), converged to `conv_tol` 1e-12 in
the energy and `conv_tol_grad` 1e-10. libxc's density threshold is its
default. The `ks` golden's own D is over the exact J, so it is another
density.

- `kohn_sham_<name>_<functional>_dm.npy`: (nao, nao), the converged D in
  the tree's AO order and normalisation, as `ks_<name>_dm.npy` is.
- Each case of `cases`: `name`, `functional`, `z`, `coords_bohr`, `nao`,
  `naux`, `n_points`, `energy` (total, hartree), `exc` (E_xc), `cycles`,
  `dm_file`, and for `pbe` `exact_j_density_gap`, D's largest element
  difference from `ks_<name>_dm.npy`.

There is no `--check`: on one thread a rerun on the same box writes the
same bytes (`git diff` is the check), and on more D moves by about 1e-10,
the SCF's convergence. The bars it is held to are the test's.

### `ks_scf`: `ks_scf.json`, `ks_scf_<name>_<functional>_level<L>_{dm,grad}.npy`

Self-consistent density-fitted closed-shell Kohn-Sham, PySCF's
`dft.RKS(mol).density_fit`, written by `tools/grid/reference_ks_scf.py`:

```sh
uv run --group tools python tools/grid/reference_ks_scf.py          # rewrite the ks_scf* files
uv run --group tools python tools/grid/reference_ks_scf.py --check  # compare, 1e-12
```

**The systems** are `fb_host_scf::molecules`' `water`, `formaldehyde` and
`h2s`, at its geometries (`geometry_file`), **not the ones above**, in the
tree's cc-pVDZ (`basis_file`) fitted in the tree's cc-pVDZ-JKFIT
(`aux_basis_file`). The AO order and normalisation, the SSF grid and the
cutoffs are the `ks` golden's ("`ks`" above), PySCF's `small_rho_cutoff`
off besides. `conv_tol` is 1e-12 and `conv_tol_grad` 1e-10.

**The functionals**, `functionals` (key to PySCF's xc code): `lda_vwn`
(`lda,vwn`), `pbe` (`pbe,pbe`) and `b3lyp`, spelled by its components,
`.2*HF + .08*LDA + .72*B88, .19*VWN_RPA + .81*LYP` (`LDA` is Slater's).
`exact_exchange` is each one's fraction x of `F = h + J − (x/2) K + V_xc`:
0, 0 and 0.2.

**The files**, each case's names in its rows:

- `ks_scf_<name>_<functional>_level<L>_dm.npy`: (nao, nao), the converged D
  on the level-L grid, in the tree's AOs, exactly symmetric. Its row in the
  case's `scf` (functional outermost, in `lda_vwn`, `pbe`, `b3lyp` order,
  then `levels` 1 and 3): `functional`, `level`, `n_points`, `energy` (the
  total, hartree, nuclear repulsion in it), `exc`, `exact_exchange_energy`,
  `electrons` (∫ρ on that grid), `trace_ds`, `cycles`, `dm_file`,
  `dm_shape`, and for `b3lyp` `b3lyp_error`.
- `ks_scf_<name>_<functional>_level1_grad.npy`: (natm, 6), columns
  `grad_columns`, atoms in input order, at `grad_level` 1, hartree/bohr.
  `total_*` is dE/dR_A with the grid's and the fitting set's responses
  (`grid_response = True`, `auxbasis_response = True`), nuclear repulsion in
  it; `xc_*` is its semilocal xc part, ∂E_xc/∂R_A at fixed D with the grid
  response, as the `ks` golden's `xc_*`. Its row in the case's `gradients`:
  `functional`, `level`, `file`, `shape`, `translation`, `fd_error`,
  `three_point_error`.

**`exc` is the semilocal E_xc alone** (`numint.nr_rks`'s, what
`fb_grid::ks::vxc` returns), for B3LYP too: the exact exchange,
−(x/4) tr(D K), is `exact_exchange_energy`, and PySCF's own
`scf_summary['exc']` is the two's sum. Likewise the gradient's `xc_*`
carries no exact exchange.

**Every value but `cycles`, `fd_error` and `three_point_error` is a function
of the stored D**: the energies are one evaluation at it, and the gradient's
orbitals are its own occupied space, canonicalised in F[D]. `--check` takes
the values from the committed D, so they hold 1e-12, and reruns each SCF
from PySCF's own guess, holding its energy to 1e-12 relative and its D to
1e-8. The three it does not compare are rounding: the last iterations sit at
the energy's own, so **`cycles` is a record, not a golden**, and a
difference's error is the energies' over a step.

**The checks**, each refused past its bar in `bars`:

- `ao_closed_form_worst` (per case): as the `ks` golden's, 1e-13.
- `trace_ds` off the electron count: 1e-10.
- `b3lyp_error`: the energy under PySCF's own `b3lyp` at the same D,
  relative, 1e-12; every one is 0.
- `translation`: the largest component of Σ_A over both parts, 1e-9; every
  one is within 3.5e-14.
- `fd_error`: the largest difference, over every component of `total_*`,
  from the five-point central difference of the converged SCF energy at
  steps `fd_step` (1e-3 bohr) and twice it, the grid rebuilt at each, 1e-7;
  every one is within 8.8e-10. `three_point_error` is the three-point
  difference's at `fd_step`, recorded and not held: up to 2.6e-7, its own
  h² E‴/6 (E‴ about 1.6 hartree/bohr³ along water's O–H bond), the term the
  five-point one removes.

Each case of `cases` also has `name`, `z`, `coords_bohr`, `nao`, `naux` and
`shells` (as the `ks` golden's). Header keys besides: `pyscf_version` (not
compared), `libxc_version` (compared), `becke_scheme`, `gradient_scheme`,
`cutoffs`. `tests/common/ks_scf.rs` reads all of it.

### `ks_breadth`: `ks_breadth.json`, `ks_breadth_<name>_<functional>_level<L>_{dm,grad}.npy`

`ks_scf`'s goldens for the functionals past B3LYP, by the same code: the same
systems, cutoffs, files, keys and checks but for what this section says.
Written by `tools/grid/reference_ks_breadth.py`, with `d3.json`:

```sh
uv run --group tools python tools/grid/reference_ks_breadth.py            # rewrite ks_breadth* and d3.json
uv run --group tools python tools/grid/reference_ks_breadth.py --check    # compare
uv run --group tools python tools/grid/reference_ks_breadth.py --only d3  # one of the two (`ks`)
```

**The functionals**: `tpss` (`MGGA_X_TPSS, MGGA_C_TPSS`), `r2scan`
(`MGGA_X_R2SCAN, MGGA_C_R2SCAN`), `camb3lyp` (`HYB_GGA_XC_CAM_B3LYP`) and
`wb97x` (`HYB_GGA_XC_WB97X`). libxc's density threshold is 1e-18, not
`ks_scf`'s 1e-24: under 3e-22 its wB97X is NaN.

**The range-separated two** are `F = h + J − (x/2) K − (β/2) K_lr + V_xc`,
`K_lr` over `erf(ωr)/r`: `exact_exchange` is x, and `long_range` holds
`omega` and `fraction`, β, each by functional. A row's
`exact_exchange_energy` is both exchanges'. `K_lr` is fitted in the same
cc-pVDZ-JKFIT with the attenuated operator in the three-centre integrals and
the metric both. **That metric is singular to rounding in this set, and
`metric_cutoff` (1e-7) is the eigenvalue up to which its eigenvectors are
dropped**, over PySCF's normalised fitting functions: it moves the energy by
up to 2e-8 hartree (at Hartree-Fock's orbitals) against a cutoff of 1e-10, so a reproduction to 1e-8
drops the same ones.

**The checks** that are not `ks_scf`'s: `fd_error` and `three_point_error`
are on water's gradients alone, within 6.0e-9 and 2.7e-7; `translation`'s bar is
1e-8, not 1e-9, every one within 7.6e-9, and the largest are the
range-separated ones, whose gradient is not the derivative of what the
cutoff drops.

`tests/common/ks_breadth.rs` reads all of it.

### `d3`: `d3.json`

Grimme's D3 dispersion with Becke-Johnson damping and no three-body term, by
the `dftd3` package (`dftd3_version`; simple-dftd3), written by
`tools/grid/reference_ks_breadth.py`. `parameters` are its B3LYP's and PBE's
`s6`, `s8`, `a1`, `a2` (bohr). The `cases` are `ks_scf`'s three molecules and
`cluster`, 12 H, C, N, O and S atoms drawn from `cluster_seed` in a cube of 8
bohr, no two within 2:

- `name`, `z`, `coords_bohr`.
- `coordination_numbers`: a value per atom, computed by the script from the
  package's covalent radii.
- `c6`: (natm, natm), a.u., the package's own, out of its undamped pairwise
  energies; an atom's with itself on the diagonal. `c6_error`: its largest
  relative distance from those the script interpolates at
  `coordination_numbers`, which is what checks them; 1e-12.
- `dispersion`, a row for each `method`: `energy` (hartree), `gradient`
  ((natm, 3), hartree/bohr), `fd_error`, the gradient's largest distance from
  the five-point difference of the energy at `bars.fd_step` (1e-11), and
  `translation`, its sum over the atoms (1e-15).

`tests/common/d3.rs` reads all of it.

### `ks_response`: `ks_response.json`, `ks_response_<name>_<functional>_{hessian,fixed_grid_hessian}.npy`

The response of the `ks_scf` golden's SCFs at level 1: polarizabilities,
singlet excitations and nuclear Hessians, written by
`tools/grid/reference_ks_response.py`:

```sh
uv run --group tools python tools/grid/reference_ks_response.py          # rewrite the ks_response* files
uv run --group tools python tools/grid/reference_ks_response.py --check  # compare
```

Either mode takes about ten minutes in two one-thread processes, most of it
the 360 displaced SCFs and their gradients.

**The systems** are `ks_scf`'s: its molecules, bases, functionals (by the
same keys), SSF grid and cutoffs, at `level` 1 (`scf_file`). **No D is stored
here**: every response is at `ks_scf_<name>_<functional>_level1_dm.npy`.

**The files.** Each case of `cases` has `name`, `z`, `coords_bohr` and
`responses`, one row per functional, in `lda_vwn`, `pbe`, `b3lyp` order:

- `energy`: the total at the stored D, hartree; `ks_scf.json`'s.
- `pairs`: the occupied-virtual pairs, the dimension of A and B.
- `polarizability`: 3 × 3, a.u., `α_kl = −tr(r_k δD_l)` in the field
  `h + E · r`, by a dense solve over A + B; symmetrised.
- `tda`, `tddft`: the lowest singlet excitation energies, ascending,
  hartree, by a dense diagonalization of A and of
  `(A−B)^½ (A+B) (A−B)^½`. At least `min_states` (10) of each, and on to the
  first gap over `multiplet_gap` (1e-4), so that no multiplet is cut; every
  row has 10.
- `hessian_file`: (3N, 3N) (`hessian_shape`), hartree/bohr², coordinate
  `3 A + k`; element `[i, j]` is the derivative along j of the gradient's i.
  It is **the five-point difference of the DF-RKS gradient** with
  `grid_response` and `auxbasis_response`, at steps `hessian_step`
  (2e-3 bohr) and twice it, the SCF reconverged and the grid rebuilt at
  each. As differenced, not symmetrised.
- `fixed_grid_hessian_file`: the same shape, PySCF's analytic Hessian
  (`auxbasis_response` 2). **Never a reference for the Hessian**: at 2.14.0
  `hessian.rks`'s `grid_response` covers the VV10 term alone, so its
  semilocal part holds the points and weights fixed. It is what a Hessian
  with the grid response left out should give.

What the missing grid response is worth at level 1, `grid_response_gap`, the
largest element of the difference of the two, hartree/bohr²:

| | `lda_vwn` | `pbe` | `b3lyp` |
|---|---|---|---|
| water | 8.3e-2 | 4.4e-2 | 1.2e-1 |
| formaldehyde | 8.3e-2 | 4.5e-2 | 1.2e-1 |
| h2s | 1.4 | 3.9 | 3.7 |

**A and B are over the fitted integrals.** PySCF's `tdscf.rhf.get_ab`
transforms the exact four-index integrals even for a density-fitted SCF; on
water under `pbe` that moves the ten lowest TDA energies by up to 3.9e-5
hartree. The generator gives it the fitting's own transformation, and holds
the result to PySCF's fitted response (`TDDFT.gen_vind`).

**The checks**, each refused past its bar in `bars`; none is compared by
`--check`, being rounding or a residual:

- `ab_error`: A and B on a seeded random vector against that response,
  relative, 1e-10; every one is within 8.3e-16.
- `field_error`: the polarizability, every element, against the five-point
  difference of the SCF's dipole in a field at `field_step` (1e-3 a.u.) and
  twice it, 1e-5; every one is within 3.1e-7.
- `asymmetry`, `translation`: the Hessian's largest `H − Hᵀ` and its rows'
  largest sum over the atoms, 1e-6 (gradients good to 1e-9, times the
  rule's 1.5 over the step); every one is within 5.8e-8. By hand on water
  under `pbe`, half the step moves no element by more than 5.7e-8.

`--check` holds `energy` to 1e-12 relative, the polarizabilities and the
excitations to `bars.response` (1e-9, the dense eigensolve's rounding), the
Hessians to `bars.hessian` (1e-6) and `bars.fixed_grid_hessian` (1e-8, the
coupled-perturbed residual of 1e-10), and the rest as `reference.py`'s
`--check` does. `tests/common/ks_response.rs` reads all of it.

### `ks_excited`: `ks_excited.json`

The two lowest singlet excited states' energies along displacements, and
their gradients by them, written by `tools/grid/reference_ks_excited.py`:

```sh
uv run --group tools python tools/grid/reference_ks_excited.py          # rewrite the file
uv run --group tools python tools/grid/reference_ks_excited.py --check  # compare
```

Tamm-Dancoff (`tda`) and full linear response (`tddft`), dense over
`ks_scf`'s density-fitted SCFs: its systems, functionals, `levels` 1 and 3
and cutoffs, the SCFs converged to `conv_tol` 1e-13 and `conv_tol_grad`
1e-11. A case has `name`, `z`, `coords_bohr`, `directions` (three unit
`3N`-vectors drawn from `seed`, coordinate `3 A + k`) and `excited`, a row
for each functional and level: `functional`, `level`, `energy` (the ground
state's at `ks_scf`'s stored D) and, for `tda` and `tddft`, `states` and
`dropped`. A state:

- `state`: 0 or 1, its place among the singlets.
- `excitation_energy`, hartree; at level 1 `ks_response`'s to 1e-10.
- `energies`: (3, 4), the state's total energy at `offsets` (−2, −1, 1, 2)
  times `step` (2.5e-4 bohr) along each direction, the SCF reconverged and the
  grid rebuilt.
- `difference`: their five-point difference, **the reference**: the
  gradient's projection on each direction, hartree/bohr, the grid's and the
  fitting set's responses included. `error`: its distance from the
  three-point one, under 1e-7; at most 2.6e-8.
- `least_overlap`: a state is followed by the overlap of its transition
  densities with the reference geometry's; the least met.
- `relaxed_dipole`: the excited state's dipole less the ground state's, the
  orbitals relaxed, a.u. At level 1 `field_error` is its distance from the
  five-point difference of the excitation energy in a uniform field, under
  1e-6; at most 2.7e-8.
- `analytic_gradient`, (natm, 3): **for information, no reference**. PySCF
  2.14.0 refuses a gradient of a density-fitted TDDFT; this is its code with
  the refusal stepped over, its derivative two-electron integrals exact, not
  fitted, and its grid held. `analytic_gap` is its projections' distance from
  `difference`, 8.5e-6 to 8.7e-5: **both causes together, not the held grid's alone**.
  `goldens_ks_excited` prints it by level (`--nocapture`).

A state that changes its place, or whose overlap falls under 0.9, crosses
another within the stencil: it is in `dropped`, by `state` and `why`, not in
`states`. None is.

`tests/common/ks_excited.rs` reads all of it.

### `ks_cubic`: `ks_cubic.json`, and `host_scf`'s `reference/data/rhf_cubic/<name>.json`

The references of the third nuclear derivative contracted with two
directions, `D3E[a, b]_i = Σ_jk ∂³E/∂R_i∂R_j∂R_k b_j a_k`, hartree/bohr³:
differences of this crate's own analytic Hessian, not PySCF's, whose
semilocal part holds the grid. Written by a release binary, whose module doc
has the reasons for its step and its arithmetic:

```sh
cargo run --release --bin grid_ks_cubic_reference   # rewrites the four files
```

**The systems** are `ks_scf`'s molecules (`cases`, by `name`) at `level` 1,
the SCFs and responses converged to 1e-12. `ks_cubic.json` has a row of
`cubics` for each `functional`, `lda_vwn`, `pbe`, `b3lyp`. The other three
files are `fb_host_scf::rhf`'s energy with no functional, a row of
`fractions` for each fraction `exchange` of exact exchange, 1, 0.2 and 0.

Each row's `pairs`, one for each of `seeds`:

- `a`, `b`: unit `3N`-vectors, coordinate `3 A + k`, the same under every
  functional and fraction.
- `difference`: the five-point difference along `a`, at `step` (1e-4 bohr;
  3e-4 with no functional, so no grid) and twice it, of the Hessian's
  product with `b`, the SCF reconverged and the grid rebuilt at each.
- `error`: its largest distance from the three-point difference at `step`,
  that rule's truncation, under `bar` (1e-7); at most 4.9e-8.
- `step_error`: its largest distance from the five-point difference at twice
  the step, which sees the rounding `error` does not; at most 2.0e-9.
- `translation`: the largest sum of its elements over the atoms, zero but for
  rounding; at most 1.7e-9.

The last two are its own error, held under `accuracy` (2e-8), a fifth of
the bar `ks_scf::cubic` and `rhf_cubic` are held to. A rerun moves a
difference by rounding alone. `tests/common/ks_cubic.rs` reads all of it.

### `uks`: `uks.json`, `uks_<name>_<functional>_{level<L>_dm,gradient,hessian,fixed_grid_hessian}.npy`

The open shell's converged points: PySCF's density-fitted unrestricted
Kohn-Sham, `dft.UKS(mol).density_fit`, of two radicals, its gradients and
responses, and the closed shells' triplets, written by
`tools/grid/reference_uks.py`:

```sh
uv run --group tools python tools/grid/reference_uks.py          # rewrite the uks* files
uv run --group tools python tools/grid/reference_uks.py --check  # compare
```

Either mode takes four to six minutes in two one-thread processes, most of it
the 216 displaced SCFs and their gradients.

**The systems** are `molecules.json`'s (`geometry_file`) `open_shell_ks`:
`methylene`, a triplet, and `nh2`, a doublet. Hydroxyl is not among them: its
UKS does not converge on the degenerate π orbitals. Bases, functionals (by the
same keys), `exact_exchange`, SSF grid, cutoffs and SCF tolerances are
`ks_scf`'s, the AO order and normalisation `ks`'s. **Every per-spin pair is
alpha, then beta** (`spins`).

**The SCFs**, each case's `scf`, by functional and then by `levels` 1 and 3:
`functional`, `level`, `n_points`, `energy`, `exc` and
`exact_exchange_energy` (split as `ks_scf`'s; the latter is
−(x/2) Σ_s tr(D_s K_s)), `electrons` (∫ρ_s on the grid), `s_squared` (⟨S²⟩ of
the determinant, from the two densities), `orbital_gradient`, `ab_error`,
`a_plus_b_min`, `a_minus_b_min`, `cycles`, for `b3lyp` `b3lyp_error`, and
`dm_file`: (2, nao, nao), `[D_a, D_b]` in the tree's AOs, each exactly
symmetric. `read_npy` returns the first axis fastest, so there the two spins
alternate.

**The responses**, each case's `responses`, by functional, at
`response_level` 1:

- `gradient_file`: (natm, 6), columns `gradient_columns`, `ks_scf`'s: the
  total with the grid's and the fitting set's responses, and its semilocal
  xc part.
- `pairs`: each spin's occupied-virtual pairs.
- `polarizability`: `α_kl = −tr(r_k δD_l)`, 3 × 3, a.u.
- `tda`, `tddft`: the lowest spin-conserving excitation energies, over both
  spins' pairs together, counted as `ks_response`'s; every row has 10.
- `hessian_file`, `fixed_grid_hessian_file`: as `ks_response`'s, (3N, 3N):
  the five-point difference of the gradient, and PySCF's analytic Hessian,
  whose semilocal part holds the points and weights fixed. **The second is
  never a reference for the Hessian**; `grid_response_gap` is their largest
  difference, 4.3e-3 to 4.6e-2 hartree/bohr² here.

**The triplets**, `closed_shells`: `water`, `formaldehyde` and `h2s`, each
with `triplets`, one row per functional: the lowest **triplet** `tda` and
`tddft`, hartree, at `ks_scf`'s converged D of level 1, with `a_plus_b_min`
and `a_minus_b_min` over the triplet A and B.

**Every value but `cycles` and the Hessian is a function of the stored
densities**: one evaluation at them, each density's own occupied and virtual
spaces canonical in F[D]. A and B are over the fitted integrals, as
`ks_response`'s, a triplet's `A_aa − A_ab` of the UKS object at D/2 a spin.

**The checks**, each refused past its bar in `bars`:

- `orbital_gradient`: the norm of F[D]'s occupied-virtual block, 3e-10
  (`conv_tol_grad`, times the three PySCF allows its last step); every one is
  within 1.3e-10.
- `a_plus_b_min`, `a_minus_b_min`: positive, so each SCF is stable against
  real and imaginary spin-conserving rotations; the least are 0.081 and
  0.075, `nh2`'s.
- `ab_error`: 1e-10, relative; every one is within 1.2e-15.
- `fd_error`: every component of the gradient against the five-point
  difference of the SCF energy at `displacement_step` (2e-3 bohr) and twice
  it, the Hessian's own displaced SCFs, 1e-7; every one is within 5.1e-10.
- `field_error`: the polarizability against the difference of the SCF's
  dipole at `field_step` (1e-3 a.u.) and twice it, 1e-5; every one is within
  2.0e-7.
- `asymmetry`, `hessian_translation`: 1e-6; every one is within 9.0e-8.
- `translation`, `ao_closed_form_worst`, `b3lyp_error`: as `ks_scf`'s.
- `rounding`: a bound on the dense solves' rounding (n ε of the matrix's
  norm, over 2 ω for a TDDFT energy), 1e-9 (`bars.response`); the largest is
  H2S', 7.5e-10.
- `singlet_error`: the closed shells' singlets, `A_aa + A_ab`, against
  `ks_response.json`'s, 1e-9; every one is within 4.8e-13.

`--check` takes the committed densities, reruns every check above, and holds
the energies, ⟨S²⟩ and gradients to 1e-12 relative, the polarizabilities,
excitations and lowest eigenvalues to `bars.response`, and the Hessians to
`bars.hessian` (1e-6) and `bars.fixed_grid_hessian` (1e-8). It reruns each
SCF from PySCF's own guess too, holding its energy to 1e-12 relative and its
densities to `bars.density` (1e-8). The checks' own errors and `cycles` are
not compared. `tests/common/uks.rs` reads all of it.
