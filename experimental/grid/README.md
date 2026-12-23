# `experimental/grid/`: per-atom DFT grids (`fb-grid`)

The prototype of the tree's DFT integration grid, on the host (milestones
99 and 102): the atomic grids, their partition into a molecular grid by
Stratmann-Scuseria-Frisch's (SSF) scheme, the SAD density integrated on
it, each point's neighbour list, the partition's nuclear derivatives
through third order over those lists, and the grid response of a model
functional through its cubic, fused over the lists so that no
`points × 3N` array is formed. Every piece is checked against PySCF's
goldens (`tests/data/`, so no test needs PySCF) or against a central
difference of the piece one order down. The last section is the plan for
moving it into the tree.

## The scheme (decided)

PySCF's defaults (`pyscf.dft.gen_grid`), with SSF's partition:

- the **Treutler-Ahlrichs** (M4) radial rule, `radi.treutler_ahlrichs`, with
  PySCF's atom-specific scale ξ;
- the **Lebedev** angular rules;
- **NWChem pruning**, `gen_grid.nwchem_prune`, over `radi.BRAGG_RADII`;
- PySCF's **levels 0 to 9** (`gen_grid.RAD_GRIDS`, `ANG_ORDER`), by period;
- the **SSF** partition, `gen_grid.stratmann`: Becke's cell products with
  Stratmann, Scuseria and Frisch's pair factor (`fb_grid::ssf`), exactly 0
  or 1 outside `|ν| < a = 0.64`, with Treutler's radius adjustment,
  `radi.treutler_atomic_radii_adjust`, over `radi.BRAGG_RADII`. As PySCF's
  `stratmann`, it is the pair factor alone: none of the paper's weight
  screening is applied, and every weight is `P_A / Σ_B P_B` exactly.

`fb_grid::becke::Scheme` is spelled at every `Becke::new` and
`MolecularGrid::new`: `Scheme::Ssf` is the decided one, and
`Scheme::OriginalBecke` (`gen_grid.original_becke`, PySCF's default
`becke_scheme`) stays, the reference every SSF test is run beside.

The atomic grid is a stamp keyed by **(Z, level)**: a standard grid does not
depend on the orbital basis.

## The modules

Each is a file of its own (`src/lib.rs`), and each module's doc is its
derivation:

| module | what it is | checked by |
|---|---|---|
| `lebedev` | the 32 Lebedev-Laikov rules of PySCF's `LEBEDEV_ORDER` | `tests/lebedev.rs`, PySCF's points |
| `radial` | the Treutler-Ahlrichs rule, the Bragg radii, the level table | `tests/radial.rs`, PySCF's |
| `becke` | the partition weights, under either `Scheme`: Becke's cell function or SSF's | `tests/becke.rs`, PySCF's under both |
| `ssf` | SSF's pair factor and its first three derivatives | `tests/ssf.rs` |
| `density` | the spherically averaged SAD density of an atom, and its sum | `tests/density.rs` |
| `atomic` | one element's pruned grid, the stamp per (Z, level) | `tests/atomic.rs`, PySCF's; `tests/atom_count.rs` |
| `molecule` | the stamps placed and partitioned by a `Scheme`, and a grid restricted to a subset of its points | `tests/molecule.rs`, PySCF's under both |
| `neighbours` | each riding point's neighbour list under SSF, the nuclei its weight depends on near the geometry, in compressed rows: the layout of every local derivative | `tests/neighbours.rs`, a weight over its list alone against the grid's, to 1e-14; an unlisted nucleus flat |
| `becke_d1`, `becke_d2`, `becke_d3` | the weights' first, second and third nuclear derivatives, the points riding on their atoms, the second and third as products with one or two 3N-vectors by running products over the cell products' factors: dense over every nucleus (the reference) and local over each point's list (`*_local`), one per-point routine for both | each `tests/becke_d<n>.rs`, a central difference of the order below; the local against the dense |
| `response` | a model functional's gradient, Hessian-vector product and cubic contraction, every grid-response term included, the weight terms fused over each chunk's lists; the gradient's weight term over any per-point values (`weight_term`) | `tests/response.rs`, central differences of the energy, the gradient and the Hessian product; the fused against the dense |
| `xc`, `xc::lda`, `xc::pbe` | the functionals at one point, unpolarised in libxc's conventions: `Xc` (`e = ρ ε_xc`, `vrho`, `vsigma`) from `Functional::eval(ρ, σ)`; Slater, VWN5 (`LDA_C_VWN`), PW92 (`LDA_C_PW`, and `LDA_C_PW_MOD` as `lda::pw92_mod`), `lda,vwn`, PBE exchange and correlation (`GGA_X_PBE`, `GGA_C_PBE`) and `pbe,pbe`, zeros at ρ ≤ 0 | `tests/xc_lda.rs` and `tests/xc_pbe.rs`, libxc's values over the golden's (ρ, s) ladder to 1e-12 relative; `vrho` and `vsigma` against central differences of `e`; PBE at σ = 0 is Slater plus `pw92_mod` |
| `ao` | every spherical AO of a placed basis at points, in the tree's order and normalisation, with its first and second derivatives in r, chunk by chunk into a caller's buffer | `tests/ao.rs`, `ks`'s AO golden on water and formaldehyde; central differences of the values and the first derivatives; `trace(D S)` on the level-3 grid |
| `ks_density` | ρ, ∇ρ and σ at points from a symmetric AO density matrix and the AOs, `φD` once per chunk reused for both; per chunk from an evaluated AO block (`chunk`) or over a whole grid on rayon (`density`) | `tests/ks_density.rs`, `ks`'s ρ golden on water and formaldehyde; ∇ρ against a central difference of ρ at a random D; `Σ w ρ` against the golden's electron count at levels 1 and 3 |
| `ks` | an LDA's or a GGA's N, E_xc and V_xc at a fixed symmetric D on a molecular grid, PySCF's `nr_rks`: per chunk ρ (and ∇ρ, σ) by `ks_density::chunk`, the functional at each point (`chunk`), and V's lower triangle as one product, an LDA's `φᵀ (w vrho φ)`, a GGA's symmetrised `φᵀB + Bᵀφ` with `B = ½ w vrho φ + 2 w vsigma ∇ρ·∇φ`, the chunks added in point order (`vxc`) | `tests/ks.rs`, `ks`'s `lda,vwn` and `pbe,pbe` E_xc, V_xc and N on water and formaldehyde at SSF levels 1 and 3; `⟨V, δD⟩` against a central difference of E_xc at a random `D = C Cᵀ`, for each; V symmetric, and the same on one thread; `tests/kohn_sham.rs`, the SCF it is put through ("A Kohn-Sham SCF", below) |
| `ks_gradient` | an LDA's or a GGA's E_xc gradient at a fixed D (D's elements fixed, the AOs riding on their atoms), every grid-response term, as `response::Gradient`'s three: the explicit `−2 Σ w t` over each atom's AOs, `t = vrho ∇φ (φD) + ∇∇φ u (φD) + ∇φ (u · ∇φD)` with `u = 2 vsigma ∇ρ`, the points riding on their parents (`w (vrho ∇ρ + ∇∇ρ u)`), and `response::weight_term` at `e`; per chunk `ks::chunk` on an AO block one order past the density's, a GGA's `u · ∇φ D` one more product with D, the chunks added in point order (`gradient`) | `tests/ks_gradient.rs`, `ks`'s `grid_response=True` `lda,vwn` and `pbe,pbe` gradient goldens, weight term and total, on water and formaldehyde under SSF; on `tests/response.rs`'s seeded molecules at a random `D = C Cᵀ`, under both schemes, for each functional, the gradient against a five-point difference of E_xc with the grid and AOs rebuilt, and its translation invariance; the same on one thread |

## Dependencies

As `experimental/sad_factor` takes them, by path: `fb-basis`, `fb-core`,
`fb-io` and `fb-stamps`, which link nothing; and `rayon`, for a grid's atoms
and points on the caller's pool. Dev-dependencies: `serde_json` (with
`float_roundtrip`, so a golden's float reads back to the bit) for the
goldens' headers, and for seeded random inputs `rand` (no default features)
with `rand_xorshift`'s seedable `XorShiftRng`, `proptest`, the
workspace's property-test crate, and `fb-host-scf` (`../host_scf`), the
closed-shell SCF `tests/kohn_sham.rs` runs; the library itself does not
depend on it. Every crate the workspace's `Cargo.lock` holds is at that
version here: this package's own `Cargo.lock` is that lock, pruned by
cargo to this package's graph, with what `fb-host-scf`'s `faer` brings
that the workspace has no use for, so `--locked` holds and the versions
cannot drift from the tree's.

## Running

Host-only and outside the workspace: no CMake build, no card, and no gate
runs it. In this directory:

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
cargo run --release --bin grid_atoms     # the per-element table below
cargo run --release --bin grid_timings   # the timing tables below, about 30 minutes
```

`tests/goldens.rs` loads every golden and checks its dimensions against its
own header. The goldens are regenerated by `tools/grid/reference.py`;
`tests/data/README.md` is their layout and how. The whole suite takes
about 110 s in debug on 4 threads of the box below, 63 s of it
`tests/response.rs`'s central differences under both schemes, each
rebuilding the grid at every displaced geometry.

## A Kohn-Sham SCF

`tests/kohn_sham.rs` (#5788) runs a closed-shell Kohn-Sham SCF:
`fb_host_scf::rhf` with `ks::vxc` through its Fock hook. That SCF builds
`F = h + J − K/2 + V[D]`, and a pure functional has no exact exchange, so
the hook returns `V_xc[D] + K[D]/2` with the energy
`E_xc[D] + tr(D K[D])/4`, K over the same fit, and what is left is
`F = h + J + V_xc`. For `lda,vwn` and `pbe,pbe` on water and formaldehyde,
in the tree's cc-pVDZ fitted in cc-pVDZ-JKFIT on the level-3 SSF grid, the
result is held to PySCF's density-fitted RKS on the same grid: the energy
to 1e-8 hartree and D to 1e-6 of its largest element, `host_scf`'s bars.

| molecule | functional | E, hartree | ΔE against PySCF | D, of its largest element | Fock builds |
|---|---|---:|---:|---:|---:|
| water | `lda,vwn` | −75.854716273921 | 2.0e-13 | 2.9e-11 | 13 |
| water | `pbe,pbe` | −76.333469526988 | 4.3e-13 | 2.2e-11 | 13 |
| formaldehyde | `lda,vwn` | −113.589588391071 | 4.7e-13 | 8.1e-11 | 13 |
| formaldehyde | `pbe,pbe` | −114.374422410234 | 5.0e-13 | 5.1e-11 | 13 |

The `ks` golden's densities (`tests/data/ks_<name>_dm.npy`) stay as they
are, a fixed input that nothing relies on being stationary. They are
PySCF's PBE over the **exact** J, so they are not this SCF's: PySCF's own
fitted densities are 7.9e-5 (water) and 2.4e-4 (formaldehyde) from them in
their largest element, which is the fit and not the grid.

## One atom: the density integrates to Z

`Σ_g w_g ρ_Z(|s_g|)` over each element's atomic grid (`fb_grid::atomic`,
NWChem-pruned) with its SAD density in the tree's cc-pVDZ
(`fb_grid::density`), whose exact integral is `trace(D S) = Z`, against
PySCF's on the same density and grid (`tests/data/errors.json`).
`tests/atom_count.rs` holds every element at every level to
`|N − Z| <= max(2 |PySCF's|, 1e-10 Z)`; the table is
`cargo run --release --bin grid_atoms` with PySCF's column joined from
`errors.json`. Every pair agrees to 1% or within 1e-12 Z: the same
discretisation error where it is the rule's, rounding where it is not.
K is not in the tree's cc-pVDZ, so it has no numbers.

| Z | | level 1 (points) | N − Z | PySCF | level 3 (points) | N − Z | PySCF | level 5 (points) | N − Z | PySCF |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | H | 2472 | +8.88e-10 | +8.88e-10 | 9808 | -2.54e-13 | -2.49e-13 | 23540 | +5.97e-14 | +1.87e-14 |
| 2 | He | 2292 | +2.23e-09 | +2.24e-09 | 7936 | -3.84e-14 | -1.60e-14 | 18272 | +5.51e-14 | -2.44e-15 |
| 3 | Li | 5084 | -9.80e-09 | -9.80e-09 | 13722 | -2.49e-13 | -1.18e-13 | 41574 | -2.40e-13 | +2.22e-15 |
| 4 | Be | 5084 | +4.55e-08 | +4.55e-08 | 13722 | -1.26e-13 | -2.15e-13 | 42114 | -2.94e-13 | +1.78e-15 |
| 5 | B | 5180 | +7.13e-08 | +7.13e-08 | 14046 | -2.55e-12 | -2.44e-12 | 43158 | -2.68e-13 | +0.00e+00 |
| 6 | C | 5180 | +4.16e-08 | +4.16e-08 | 14118 | -4.35e-12 | -4.33e-12 | 42978 | +3.93e-13 | -1.42e-14 |
| 7 | N | 5120 | +9.33e-08 | +9.33e-08 | 13902 | -3.38e-14 | +2.93e-14 | 42114 | -2.09e-13 | -1.78e-15 |
| 8 | O | 5180 | -1.90e-07 | -1.90e-07 | 14082 | +2.25e-12 | +2.03e-12 | 42978 | +1.63e-13 | -1.07e-14 |
| 9 | F | 5300 | -3.95e-07 | -3.95e-07 | 14262 | +1.85e-12 | +1.83e-12 | 43878 | -6.93e-14 | -1.42e-14 |
| 10 | Ne | 4532 | +4.05e-07 | +4.05e-07 | 11814 | -3.59e-11 | -3.56e-11 | 34698 | -6.57e-14 | -1.78e-15 |
| 11 | Na | 6112 | +3.62e-07 | +3.62e-07 | 18100 | -3.63e-10 | -3.64e-10 | 40600 | +8.94e-13 | +8.37e-13 |
| 12 | Mg | 6232 | +2.49e-07 | +2.49e-07 | 18580 | -1.15e-11 | -1.14e-11 | 41644 | +4.57e-13 | +4.71e-13 |
| 13 | Al | 6352 | -5.55e-07 | -5.55e-07 | 19180 | +5.12e-10 | +5.13e-10 | 43048 | -1.17e-12 | +6.61e-13 |
| 14 | Si | 6412 | -4.60e-07 | -4.60e-07 | 19180 | +3.60e-11 | +3.51e-11 | 43552 | +2.31e-12 | +1.97e-12 |
| 15 | P | 6412 | -4.09e-07 | -4.09e-07 | 19180 | -7.09e-11 | -7.17e-11 | 43588 | +1.61e-12 | +2.10e-12 |
| 16 | S | 6316 | -4.37e-07 | -4.37e-07 | 18880 | +2.52e-10 | +2.52e-10 | 43048 | +2.14e-12 | +1.07e-12 |
| 17 | Cl | 6316 | -8.47e-08 | -8.47e-08 | 18880 | -1.20e-09 | -1.20e-09 | 43048 | +1.41e-12 | +2.49e-12 |
| 18 | Ar | 5788 | +3.04e-07 | +3.04e-07 | 16888 | -1.57e-09 | -1.57e-09 | 37432 | -3.44e-12 | -3.72e-12 |
| 19 | K | not in the tree's cc-pVDZ | | | | | | | | |
| 20 | Ca | 7332 | -2.83e-07 | -2.83e-07 | 20424 | +1.64e-09 | +1.64e-09 | 44736 | +1.56e-11 | +1.57e-11 |
| 21 | Sc | 7440 | -3.43e-08 | -3.43e-08 | 20640 | -3.02e-09 | -3.02e-09 | 44736 | -1.89e-11 | -1.91e-11 |
| 22 | Ti | 7452 | -4.75e-08 | -4.75e-08 | 20904 | -2.87e-09 | -2.87e-09 | 45276 | -2.98e-11 | -3.02e-11 |
| 23 | V | 7560 | -1.68e-08 | -1.68e-08 | 20904 | -2.65e-09 | -2.65e-09 | 45780 | -1.27e-11 | -1.15e-11 |
| 24 | Cr | 7452 | +1.32e-07 | +1.32e-07 | 20904 | -1.15e-09 | -1.15e-09 | 45276 | -7.43e-12 | -7.18e-12 |
| 25 | Mn | 7452 | +1.19e-07 | +1.19e-07 | 20904 | +1.38e-09 | +1.39e-09 | 45276 | +3.62e-11 | +3.59e-11 |
| 26 | Fe | 7452 | +2.21e-07 | +2.21e-07 | 20904 | +3.09e-09 | +3.09e-09 | 45276 | +6.46e-11 | +6.52e-11 |
| 27 | Co | 7560 | +3.24e-07 | +3.24e-07 | 20904 | +3.17e-09 | +3.17e-09 | 45780 | +8.83e-11 | +8.87e-11 |
| 28 | Ni | 7440 | +1.95e-07 | +1.95e-07 | 20640 | +2.81e-09 | +2.81e-09 | 44736 | +5.78e-11 | +5.86e-11 |
| 29 | Cu | 7440 | +2.89e-07 | +2.89e-07 | 20640 | +3.30e-09 | +3.30e-09 | 44736 | +8.07e-11 | +8.18e-11 |
| 30 | Zn | 7440 | +3.75e-07 | +3.75e-07 | 20640 | +2.44e-09 | +2.44e-09 | 44736 | +9.53e-11 | +9.54e-11 |
| 31 | Ga | 7416 | +1.88e-08 | +1.88e-08 | 20904 | -4.15e-09 | -4.15e-09 | 45276 | +4.41e-11 | +4.30e-11 |
| 32 | Ge | 7416 | +2.62e-07 | +2.62e-07 | 20640 | -1.05e-09 | -1.05e-09 | 44736 | -2.31e-11 | -2.31e-11 |
| 33 | As | 7332 | +2.36e-07 | +2.36e-07 | 20424 | +2.39e-09 | +2.39e-09 | 44736 | -3.00e-11 | -2.71e-11 |
| 34 | Se | 7332 | +3.02e-07 | +3.02e-07 | 20424 | +1.02e-09 | +1.01e-09 | 44736 | -3.52e-11 | -3.51e-11 |
| 35 | Br | 7332 | +2.62e-07 | +2.62e-07 | 20424 | -8.21e-10 | -8.20e-10 | 44736 | -2.39e-11 | -2.43e-11 |
| 36 | Kr | 6804 | +1.51e-07 | +1.51e-07 | 18312 | -2.54e-09 | -2.54e-09 | 39264 | +3.08e-12 | +3.41e-12 |

## A molecule: the density integrates to N

The superposed SAD density in cc-pVDZ on the whole molecular grid
(`fb_grid::molecule`), water and formaldehyde (`tests/data/README.md`'s
geometries), against the electron count N, under each partition.
`tests/molecule.rs` holds each to `max(2 |PySCF's|, 1e-10 N)`, PySCF's
error from `errors.json` (original Becke) and `ssf.json` (SSF); the tree's
error is PySCF's to the five digits printed at every level, so one column
is both. The two schemes share the stamps, so the point counts are the
same.

| molecule | level 1 (points) | SSF N − N₀ | original N − N₀ | level 3 (points) | SSF N − N₀ | original N − N₀ | level 5 (points) | SSF N − N₀ | original N − N₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 10124 | −1.3623e-4 | −5.7456e-5 | 33698 | −5.7602e-7 | +2.0672e-7 | 90058 | +4.0370e-8 | −1.0455e-8 |
| formaldehyde | 15304 | −4.4814e-5 | −4.5060e-5 | 47816 | +1.6600e-6 | +2.8791e-7 | 133036 | −9.6409e-8 | +2.2313e-9 |

The molecular error at level 1 is a few hundred times its atoms' (the
table above), so it is the partition's: the weights' cell boundaries are
where the integrand stops being smooth on each atom's rule. SSF's sharper
boundaries, flat outside `|ν| < a` and switching inside it, make the error
larger in every cell but formaldehyde's at level 1, by 2.4 to 43 times,
by PySCF's own numbers as by the tree's.

## The grid response: how far a fixed grid is

The model functional of `fb_grid::response` (its module doc: one s
Gaussian per atom, `F = Σ_i w_i ρ_i^{4/3}`) at level 1 on the seeded random
molecules of `tests/response.rs`, under SSF. Its gradient is the explicit
term (the gradient of a fixed grid) plus two grid-response terms, the
points riding on their atoms and the weights' derivatives; each response
term is O(0.1) and they cancel to within the explicit term's distance from
the five-point central difference of F (FD), the grid rebuilt at every
displaced geometry. `cargo test --release --test response -- --nocapture`
prints every number here.

| seed | atoms | explicit only − FD | max \|FD\| | full − FD |
|---|---|---:|---:|---:|
| 52900 | HOH | 1.03e-4 | 5.95e-2 | 6.4e-13 |
| 52901 | CCO | 1.57e-5 | 2.85e-2 | 3.9e-13 |
| 52902 | COHO | 5.75e-5 | 5.81e-2 | 5.7e-13 |
| 52903 | CCHO | 2.99e-5 | 6.01e-2 | 1.0e-12 |

A gradient that ignores the grid is off by up to 1.7e-3 of its largest
component at level 1 under SSF (6.4e-4 under the original scheme, whose
smoother cells move less); with the response it is the difference's own
error, under bars of 3.1e-12 to 4.8e-12. The Hessian-vector product `H b`
matches a central difference of the full gradient along b to at most
4.6e-13 (against `max |H b|` of 1.3e-2 to 2.3e-2), `⟨a, H b⟩ = ⟨b, H a⟩`
to 2.5e-16 relative, and the cubic `C(a, b)` matches a central difference
of `H b` along a to at most 1.8e-13 (against `max |C|` of 3.3e-3 to
2.4e-2). Under SSF the Hessian's and the cubic's differences integrate on
the points clear of the switch (93% to 97% of them), so that no pair of a
kept point crosses `|ν| = a`, where the weight is only C³; each bar, its
step and that rule are derived in the test.

## The neighbour lists (decided: dense at these sizes)

Under SSF a point's weight and its derivatives depend, near the geometry,
only on the live nuclei (cell product not 0) and their partners in a
switch (`|ν_AB| < a`): the point's list (`fb_grid::neighbours`'s module
doc). The milestone took the list to be the nuclei near the point, and on
the molecules timed here it is not: `n_max` is every nucleus at every
size.

The partition stays PySCF's exact, unscreened `stratmann` (#5491, decided
by the user: accept the dense lists). #5491 measured a screen, a live
nucleus dropped when its `P_A / Σ P` is below τ, on `grid_timings`'
lattice at level 1:

| τ | 12 atoms: mean / n_max | 24 atoms: mean / n_max | 36 atoms: mean / n_max |
|---|---|---|---|
| 1e-10 | 6.76 / 12 | 12.20 / 24 | 17.51 / 36 |
| 1e-12 | 6.80 / 12 | 12.37 / 24 | 17.88 / 36 |
| 1e-14 | 6.82 / 12 | 12.45 / 24 | 18.08 / 36 |
| 0 (PySCF exact) | 6.84 / 12 | 12.56 / 24 | 18.35 / 36 |

No τ up to 1e-10 bounds them, because the reach comes from kept nuclei
with real weight, not from tiny products. With Treutler's adjustment
(`|a_AB|` up to 0.5) a pair stays in the switch out to `|μ| ≈ 0.82`, so a
kept nucleus at `d_A` from the point reaches every B out to
`R_AB ≈ 11 d_A`, about 30 bohr at `d_A = 2.8`: a point 2.8 bohr from its
parent on the 36-atom lattice keeps four nuclei, all within 2.8 bohr
(the smallest `P/ΣP` 6.2e-7), and lists all 36. Even τ ≈ 1e-6 would
leave such lists whole. `tests/neighbours.rs`'s
`lists_are_bounded_by_the_density` stays ignored, its reason citing the
decision.

`grid_timings`' own lists, at SSF, unscreened (the timing tables below;
the 96-atom level-3 row over every second point):

| atoms | level | mean list | n_max |
|---:|---:|---:|---:|
| 24 | 1 | 12.56 | 24 |
| 48 | 1 | 23.40 | 48 |
| 96 | 1 | 41.11 | 96 |
| 144 | 1 | 55.87 | 144 |
| 96 | 3 | 45.52 | 96 |

The mean grows as N^0.83 from 24 to 144 atoms: the 144-atom lattice,
14 × 14 × 8.4 bohr, is past the reach along none of its edges, and the
lists begin to bound only on average.

## Host timings

`cargo run --release --bin grid_timings`, on a claude.ai cloud container,
4 vCPU Intel Xeon @ 2.10GHz, host only, no card; no other build ran on the
box during the run, but sibling builds may have shared it at other times
and the VM's host is shared. The molecules are generated (the binary's
doc): jittered H/C/O lattices of spacing 2.8 bohr, partitioned by SSF.
Each call is timed first on 256 strided points on 1 thread; one whose
whole-grid estimate is past 30 s (the binary's default limit, its one
argument; the issue's rule was 10 minutes, and the whole table would then
have taken some hours) runs on 1 point in k and is scaled by
`points / kept`, which the table prints. The 1- and 4-thread columns time
the same points. The whole run took about 30 minutes.

24 atoms (14 H, 4 C, 6 O, a 4 × 3 × 2 lattice), level 1, 86408 points, 3N = 72

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 0.17 | 0.05 | 3.5 |
| neighbour lists, `Neighbours::new` | all | 0.22 | 0.08 | 2.7 |
| `dW`, `weight_d1_local` | all | 0.64 | 0.16 | 4.0 |
| `dW · b`, `weight_d2_times_local` | all | 2.33 | 0.74 | 3.1 |
| `dW(a, b)`, `weight_d3_times_local` | all | 23.39 | 4.16 | 5.6 |
| `gradient` | all | 0.82 | 0.22 | 3.8 |
| `hessian_times(b)` | all | 2.91 | 0.95 | 3.1 |
| `cubic_times(a, b)` | all | 20.07 | 6.36 | 3.2 |

48 atoms (27 H, 8 C, 13 O, 4 × 4 × 3), level 1, 175524 points, 3N = 144

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 1.24 | 0.31 | 4.0 |
| neighbour lists, `Neighbours::new` | all | 1.25 | 0.41 | 3.1 |
| `dW`, `weight_d1_local` | all | 4.00 | 1.24 | 3.2 |
| `dW · b`, `weight_d2_times_local` | all | 15.12 | 4.09 | 3.7 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 5, × 5.00 | 140.80 | 37.69 | 3.7 |
| `gradient` | all | 5.29 | 1.42 | 3.7 |
| `hessian_times(b)` | all | 21.22 | 5.88 | 3.6 |
| `cubic_times(a, b)` | 1 in 8, × 8.00 | 177.30 | 53.70 | 3.3 |

96 atoms (58 H, 16 C, 22 O, 6 × 4 × 4), level 1, 340216 points, 3N = 288

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 11.62 | 3.24 | 3.6 |
| neighbour lists, `Neighbours::new` | all | 9.05 | 2.27 | 4.0 |
| `dW`, `weight_d1_local` | all | 29.35 | 7.68 | 3.8 |
| `dW · b`, `weight_d2_times_local` | 1 in 5, × 5.00 | 173.65 | 31.97 | 5.4 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 48, × 48.00 | 1588.70 | 406.41 | 3.9 |
| `gradient` | 1 in 2, × 2.00 | 33.97 | 8.63 | 3.9 |
| `hessian_times(b)` | 1 in 5, × 5.00 | 164.32 | 45.60 | 3.6 |
| `cubic_times(a, b)` | 1 in 48, × 48.00 | 1359.32 | 413.81 | 3.3 |

144 atoms (85 H, 28 C, 31 O, 6 × 6 × 4), level 1, 515740 points, 3N = 432

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 34.48 | 8.49 | 4.1 |
| neighbour lists, `Neighbours::new` | all | 25.25 | 7.32 | 3.4 |
| `dW`, `weight_d1_local` | 1 in 3, × 3.00 | 74.17 | 19.04 | 3.9 |
| `dW · b`, `weight_d2_times_local` | 1 in 12, × 12.00 | 357.24 | 97.75 | 3.7 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 140, × 139.99 | 4726.92 | 1281.57 | 3.7 |
| `gradient` | 1 in 4, × 4.00 | 127.45 | 27.69 | 4.6 |
| `hessian_times(b)` | 1 in 18, × 18.00 | 476.78 | 137.11 | 3.5 |
| `cubic_times(a, b)` | 1 in 187, × 187.00 | 5466.03 | 1525.82 | 3.6 |

96 atoms (58 H, 16 C, 22 O, 6 × 4 × 4), level 3, 1104556 points, 3N = 288

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 30.58 | 7.58 | 4.0 |
| neighbour lists, `Neighbours::new` | 1 in 2, × 2.00 | 27.22 | 9.23 | 2.9 |
| `dW`, `weight_d1_local` | 1 in 4, × 4.00 | 90.83 | 24.02 | 3.8 |
| `dW · b`, `weight_d2_times_local` | 1 in 14, × 14.00 | 397.43 | 99.70 | 4.0 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 134, × 134.00 | 3916.41 | 968.42 | 4.0 |
| `gradient` | 1 in 5, × 5.00 | 119.20 | 30.50 | 3.9 |
| `hessian_times(b)` | 1 in 17, × 17.00 | 515.75 | 190.46 | 2.7 |
| `cubic_times(a, b)` | 1 in 177, × 176.98 | 5691.35 | 1510.82 | 3.8 |

One point's cost on 1 thread (µs), the 1-thread time over the points
timed, with the lists' mean and `n_max` over their row's points:

| atoms | level | points | mean list | n_max | lists | dW | dW · b | dW(a, b) | gradient | hessian_times | cubic_times |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 1 | 86408 | 12.56 | 24 | 2.49 | 7.36 | 27 | 271 | 9.47 | 34 | 232 |
| 48 | 1 | 175524 | 23.40 | 48 | 7.14 | 23 | 86 | 802 | 30 | 121 | 1010 |
| 96 | 1 | 340216 | 41.11 | 96 | 27 | 86 | 510 | 4670 | 100 | 483 | 3995 |
| 144 | 1 | 515740 | 55.87 | 144 | 49 | 144 | 693 | 9165 | 247 | 924 | 10598 |
| 96 | 3 | 1104556 | 45.52 | 96 | 25 | 82 | 360 | 3546 | 108 | 467 | 5153 |
| fitted power, level 1 | | | N^0.83 | | N^1.69 | N^1.70 | N^1.92 | N^2.03 | N^1.80 | N^1.87 | N^2.11 |
| 144 / 48 atoms, level 1 | | | 2.39× | 3.00× | 6.86× | 6.31× | 8.04× | 11.43× | 8.20× | 7.65× | 10.49× |

**The 1.5× bar misses.** From 48 to 144 atoms at level 1 one point's `dW`
grows 6.31×, its `dW · b` 8.04× and its `dW(a, b)` 11.43×, against a bar
of 1.5× for bounded lists; beside them the mean list grows 2.39× (23.40 to
55.87) and `n_max` 3.00× (48 to 144, every nucleus). The local routines
are O(n²) in a point's list length n (running products over the factors
of the pairs on the list), and 2.39² = 5.7: the growth is the lists', not
the routines'. With the lists dense (the section above) the whole grid is
not linear in the points: a point's cost goes as N^1.7 to N^2.0, and a
whole-grid call as N^2.7 to N^3.0. At 96 atoms one point costs about the
same at levels 1 and 3 (its list is about as long), so a level-3 call is
dearer by its 3.2 times the points.

The grid itself is cheap beside its derivatives: its build at 144 atoms,
O(N²) a point for the cell products, is 8.5 s on 4 threads, and the lists
7.3 s. The functional's calls cost about their own weight derivatives:
`gradient` a list build and `dW` per chunk (247 µs a point at 144 atoms
against 49 + 144); `hessian_times` adds `dW · b`; `cubic_times` two
`dW · b` and `dW(a, b)`, which is most of it. At 24 atoms the standalone
`dW(a, b)` was timed above `cubic_times`, which contains it (271 against
232 µs a point on 1 thread, and a 4-thread speed-up of 5.6); the run is
reported as measured.

At 24 atoms and level 1 `cubic_times` is 6.4 s on 4 threads, where
milestone 99's, under the original scheme with dense `points × 3N` rows
and explicit sums over every pair and triple of factors, was 12.5 min:
120 times faster.

## The port plan

The move is a later milestone, run in the devcontainer. From the costs
above:

- **Into `fb-stamps`**: `lebedev`, `radial` and `atomic`, the stamp per
  (Z, level), beside the SAD stamps and the acCD shells it already keys by
  element. They depend on nothing but (Z, level), as the SAD stamps
  depend on (Z, basis). **Computed at run time, not baked under `data/`**:
  a stamp is a fraction of a millisecond (the whole 24-atom grid, three
  stamps and 86408 partition weights, is 0.17 s on one thread), where a
  3d element's SAD stamp is minutes; baking would add a regeneration rule
  and 10³ to 10⁵ points × 4 doubles per (Z, level) of data for nothing.
  The Lebedev orbit tables stay what they are, Rust source compiled in
  (`src/lebedev/tables.rs`, PySCF's literals), and the radial rule and the
  level and Bragg tables stay closed forms and constants. `tests/data/`'s
  goldens and `tools/grid/reference.py` move with them, as the stamps'
  reference.
- **With a future DFT step, on the GPU**: `becke`, `ssf`, `molecule`,
  `neighbours` and the three derivative modules, the partition and its
  derivatives, which depend on the geometry and are recomputed at every
  one. The partition is one independent evaluation per point, and so are
  its derivatives: a kernel over points, no reduction but the
  functional's sum.
- **What the kernel takes from here** (done in milestone 102, where the
  plan before it said the dense 3N storage must go): the neighbour list
  per point, in compressed rows (`fb_grid::neighbours`); the local layout,
  three values per listed nucleus, fused chunk by chunk into the
  functional's contraction so that no `points × 3N` array is formed
  (`fb_grid::response`); and the per-point routines of `becke_d1`,
  `becke_d2` and `becke_d3`, running products over a list's factors,
  O(n²) a point, as its reference, with `response`'s model functional its
  end-to-end check.
- **Still host-only and unscreened**: the neighbour search tests every
  pair of every point (O(N) distances and O(N²) pair tests a point; a
  cell list would bound it), and the model functional's density sums
  every Gaussian at every point (O(N) a point).
- **Locality at molecule scale is a later milestone.** On the molecules
  here the exact SSF lists are every nucleus (the section above), so the
  per-point cost grows as N^1.7 to N^2.0. #5491's measurement names the
  three ways to bound them: a screen at τ near a point's parent's own
  `P/ΣP` (about 1e-4 to 1e-3), which changes the weights by that much
  against PySCF's; molecules much wider than the reach of about 30 bohr,
  where the exact lists bound themselves; or a narrower switch than
  Treutler-adjusted SSF's. Branch `wip/5491` holds an unmerged screen for
  that milestone.
- **What a real functional needs next**, as later milestones: the AO
  values (and their gradients) on the grid, and a density from a density
  matrix in place of the model's Gaussians.
