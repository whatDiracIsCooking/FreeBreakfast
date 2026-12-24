# dlpno/mp2 — closed-shell DLPNO-MP2 energies, on the host

The DLPNO milestone's prototype (milestone 105): the closed-shell
DLPNO-MP2 correlation energy of paper I (Pinski, Riplinger, Valeev, Neese,
J. Chem. Phys. 143, 034108 (2015)), energies only, built from sparse maps
in plain Rust over the rebuild's device-free crates. `../README.md` is the
method's digest: the spaces, the maps and their thresholds, the pipeline.

**The method, decided.** Frozen core (the 1s of C and O); Foster–Boys
LMOs over the valence occupied orbitals; cc-pVDZ with cc-pVDZ-JKFIT, the
carried `data/basis/cc-pVDZ.json` and `data/aux_basis/cc-pVDZ-JKFIT.json`
(the tree's correlated methods read the SCF's fitting set). The reference
is canonical frozen-core DF-MP2 over the same fitting set. The orbitals
are the crate's own: the DF-RHF of `../../host_scf` over the same two sets
(#5789), the committed PySCF SCF the reference it is held to. No DLPNO
reference program is available, so the milestone's gates are (1) zero
thresholds equal canonical DF-MP2 and (2) each piece's own identities.

A cargo package of its own outside the workspace (`fb-dlpno-mp2`), so
neither gate builds it: no GPU, no kernel library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files under `reference/data/`; they need no
Python. The goldens are regenerated, or checked against a fresh run, from
the worktree root on two threads:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/molecules.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/molecules.py --check
```

and `uv run ruff check` / `uv run ruff format --check` over `reference/`.
`reference/data/README.md` is every golden's layout and its generator.

The close-out's two binaries (#5535), in release, print the tables of
"The close-out" below as markdown:

```bash
cargo run --release --locked --bin dlpno_sweeps            # n-octane; or name a molecule
OMP_NUM_THREADS=4 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/alkanes.py   # from the worktree root
cargo run --release --locked --bin dlpno_scaling           # [-- --dir <alkanes dir>]
```

`dlpno_scaling` reads butane and octane from the committed goldens and
n-dodecane and n-hexadecane from the directory `reference/alkanes.py`
writes: **`.temp/dlpno-alkanes/`** under the worktree root (gitignored,
not committed; C16's arrays are about 2.5 MB and its generation is
`molecules.py`'s SCF and DF-MP2, 23 s for C12 and 77 s for C16 on the box
below). It has `molecules.json` and `molecules/<name>/` in the committed
layout, the canonical DF-MP2 energy in each `golden.json`.

## The modules

`src/lib.rs` declares every module of the milestone; each issue fills its
own file, its test and its `notes/<module>.md`.

| Module | What | Checked by |
|---|---|---|
| `linalg` | faer's symmetric and generalized-symmetric eigenproblems, the Cholesky solve, `S^{-1/2}`, the product, over column-major `&[f64]` | `tests/linalg.rs`, each against its defining identity (#5522) |
| `molecules` | the fixed molecules, their cc-pVDZ and cc-pVDZ-JKFIT, the golden readers, and the DF-RHF the pipeline starts from (`TestMolecule::computed`, `fb-host-scf`'s) | `tests/goldens.rs`: shapes against headers, the host S against the golden's, `CᵀSC = 1` (#5522); `tests/reference.rs`: the computed E(RHF) and D are the golden's on all six molecules (#5789) |
| `thresholds` | paper I's thresholds, its defaults and `zero()` | `tests/goldens.rs` reads none; every later test uses it (#5522) |
| `sparse_map` | the sparse map and its operations: inversion, union, intersection, chaining, groups | `tests/sparse_map.rs`, property tests against dense boolean matrices (#5523) |
| `eri3` | `(μν\|K)` on the host, one aux shell over AO shell lists | `tests/eri3.rs`, against PySCF's `int3c2e` (#5524) |
| `localize` | Foster–Boys localization of the valence orbitals, from a given start or an AO Fock too | `tests/localize.rs`: orthogonality, span, stationarity (#5525); the canonical run to the bit (#5750) |
| `pao` | PAOs, and their quasi-canonical non-redundant form in a domain | `tests/pao.rs`: the full domain's energies are the virtuals' (#5526); a domain at a given rank is the cutoff's to the bit (#5750) |
| `doi` | AO values on a grid, the differential overlap integrals | `tests/doi.rs`, against PySCF's `eval_gto` and a numpy DOI (#5527) |
| `pno` | a pair's semicanonical amplitudes, PNOs and truncation correction | `tests/pno.rs`, seeded identities (#5528); PNOs at a given count are the cutoff's to the bit (#5750) |
| `residual` | the PNO residual, the energy, the Jacobi–DIIS solver | `tests/residual.rs`: the Hylleraas stencil, a dense solve (#5529) |
| `domains` | every sparse map of the method | `tests/domains.rs`, against brute force on dense matrices (#5530) |
| `transform` | the sparse transformation to `(i μ̃\|K)` | `tests/transform.rs`, against the dense transformation (#5531) |
| `prescreen` | the dipole pair estimate, its collinear bound, the pair list | `tests/prescreen.rs`, against PySCF's semicanonical pair energies (#5532) |
| `local_fit` | a pair's exchange block from its fitting domain | `tests/local_fit.rs`, against the dense fit (#5533) |
| `energy` | the pipeline end to end, each stage a public function returning its state (#5732), the orbitals from any reference's too (`Orbitals::from_reference`, #6311) | `tests/energy.rs`: zero thresholds equal canonical DF-MP2; octane's recovery at defaults; the 60-bohr dimer's gap (#5534); the stages composed by hand (#5732); `from_reference` on the DF-RHF's orbitals, and with an orbital not localized (#6311) |
| `src/bin/` | `dlpno_sweeps`, `dlpno_scaling`: the threshold sweeps and the alkane scaling | run to completion in release; their output is the tables below (#5535) |

## Conventions

- **Units**: atomic units, bohr and hartree.
- **Arrays**: dense arrays are column-major `&[f64]` (first index fastest),
  as a `.npy` golden is written and `fb_io::npy` reads it.
- **AO order and normalization**: the tree's (`fb-basis`): atom by atom,
  the document's shells in order, each shell's `2l + 1` real solid
  harmonics `m = -l..l`; contractions as `fb_io::basis` reads them, placed
  `primitive_normalized()`. `reference/common.py` carries PySCF's arrays
  to it, and `tests/goldens.rs` proves the map on S.
- **Orbitals**: C, computed or a golden's, runs core, valence, virtual.
  Occupied indices i, j, k run over the **valence** LMOs only; the frozen
  core (one orbital per C and O) is never correlated and never mixed in,
  but the PAOs are projected against it too.
- **Thresholds**: `thresholds::Thresholds`, paper I's defaults; `zero()`
  turns every truncation off.

## The molecules

`reference/data/molecules.json`, in bohr; each has a golden under
`reference/data/molecules/<name>/` (DF-RHF over cc-pVDZ-JKFIT to 1e-12 in
the energy and 1e-9 in its gradient, PySCF 2.14):

| Name | What | AOs | Aux | Occupied (frozen) | E(RHF) | E_corr DF-MP2 |
|---|---|---|---|---|---|---|
| `h2o` | water, experimental equilibrium | 24 | 116 | 5 (1) | −76.0267778042 | −0.2015783538 |
| `h2o_dimer` | two rigid monomers, R(O–O) 2.91 Å | 48 | 232 | 10 (2) | −152.0626815449 | −0.4057281532 |
| `h2o_dimer_30` | the same at R(O–O) 30 bohr | 48 | 232 | 10 (2) | −152.0535896799 | −0.4031536642 |
| `h2o_dimer_60` | the same at R(O–O) 60 bohr | 48 | 232 | 10 (2) | −152.0535597494 | −0.4031563352 |
| `butane` | n-butane, all-trans, ideal angles | 106 | 510 | 17 (4) | −157.3070923686 | −0.5881291301 |
| `octane` | n-octane, all-trans, ideal angles | 202 | 974 | 33 (8) | −313.4519697138 | −1.1609706346 |

Twice the monomer's correlation energy is −0.4031567076. The 60-bohr
dimer's is 3.7e-7 Eh above it and the 30-bohr dimer's 3.0e-6, a ratio of
8.2, so the gap falls as R⁻³: it is the correlation correction to the
monomers' dipole–dipole interaction (each monomer's orbitals polarized by
the other's field), which sits in the intramolecular pairs, not the
dispersion (R⁻⁶, about 1e-9 Eh at 60 bohr) the dropped pairs carry.

## Dependencies

Fixed by #5522 for the whole milestone: no later module of it edits
`Cargo.toml` or `Cargo.lock` (#5789 added `fb-host-scf`). By path, the
device-free crates `fb-basis`, `fb-core`, `fb-io`, `fb-integrals-host` and `fb-stamps` (none links
anything), `experimental/grid`'s `fb-grid` for the molecular grid and
`experimental/host_scf`'s `fb-host-scf` for the DF-RHF;
`faer` 0.24 (no default features) as `experimental/relativistic` takes
it; `rayon`; `contracts` (built from `vendor/contracts`, the workspace's
patch); `libm`; `serde_json` (`float_roundtrip`) for `molecules.json` and
the goldens' headers; `rand` (no default features) with `rand_xorshift`
for seeded inputs, in the library too (localize's random start); and,
for tests only, `proptest`. `Cargo.lock` is the workspace's lock, pruned
by cargo to this package's graph, with faer's subgraph added at the
versions `experimental/relativistic/Cargo.lock` holds.

## The close-out (#5535)

Every number below is from one run of each binary, release, on **a
Claude cloud session: 4 cores, 15 GB, no GPU, `RAYON_NUM_THREADS=4`**
(the binaries print the core and thread counts beside their tables).
Wall times on that box vary by about 30% between runs (octane at defaults
took 7.3 s in the scaling run and 9.6 s in the sweeps), so the seconds are
orders, not measurements to compare across tables. No GPU numbers exist
for this prototype and none is claimed. The recoveries and exponents are
the milestone's result, reported, not gated. The runs predate #5789: they
start from the goldens' orbitals of that time, stopped at 1e-10 in the
energy alone, whose correlation energies are within 1.2e-8 Eh of today's.

What the pipeline's own gates hold (`tests/energy.rs`, #5534): zero
thresholds equal the golden to under 1e-10 Eh on H2O, the dimer and
butane; octane at defaults recovers 99.9546% (paper I's 99.9–100.05%
band); and the 60-bohr dimer drops its 16 intermolecular pairs, its gap
`E(dimer_60) − 2 E(h2o)` within 2.6e-9 of the canonical gap plus `ΔE_DIP`.
That last bar is the **restated** one (#5534, from #5552's finding): the
canonical gap of 3.7e-7 is the correlation correction to the monomers'
dipole–dipole interaction (R⁻³), carried by the *intramolecular* pairs, so
`E = 2 E(h2o) + ΔE_DIP` cannot hold; what holds is that gap plus `ΔE_DIP`,
to 1e-8. Two of those passes rest on **#5606's fix** to `transform`
(`notes/transform.md`, "The PAO side's AOs (#5606)"): cut PAO by PAO
to `L(μ̃→ν)`, the `t_cut_c` tails were amplified by up to `λ^{-1/2}` through
the near-redundant directions a domain keeps above `s_cut`, and octane
reached 100.290% and the dimer's gap 6.95e-6 off; every PAO of an aux
shell is now cut to the one AO set `L(K→ν)`, a single linear map on
functions, and both bars pass.

### Threshold sweeps: n-octane

`cargo run --release --locked --bin dlpno_sweeps`. One threshold moves,
the rest at paper I's defaults; the presets scale `t_cut_pno` by 10, 1,
0.1 and `t_cut_do` by 2, 1, 0.5. "E − canonical" is against the golden's
canonical frozen-core DF-MP2, −1.1609706410 Eh; `ΔE_PNO` and `ΔE_DIP` are
included in E_corr and shown apart.

| t_cut_pno | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / dropped | PNOs / pair | Seconds |
|---|---|---|---|---|---|---|---|---|
| 1e-6 | -1.15832738 | 99.7723% | +2.643e-3 | -3.299e-3 | +0.000e0 | 325 / 0 | 10.62 | 7.94 |
| 1e-7 | -1.15981160 | 99.9002% | +1.159e-3 | -5.328e-4 | +0.000e0 | 325 / 0 | 19.67 | 8.33 |
| 1e-8 | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 9.62 |
| 1e-9 | -1.16062745 | 99.9704% | +3.432e-4 | -9.439e-6 | +0.000e0 | 325 / 0 | 49.32 | 9.06 |
| 1e-10 | -1.16067363 | 99.9744% | +2.970e-4 | -1.050e-6 | +0.000e0 | 325 / 0 | 70.16 | 12.64 |

| t_cut_do | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / dropped | PNOs / pair | Seconds |
|---|---|---|---|---|---|---|---|---|
| 3e-2 | -1.15815651 | 99.7576% | +2.814e-3 | -6.710e-5 | +0.000e0 | 325 / 0 | 31.99 | 6.71 |
| 1e-2 | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 9.62 |
| 3e-3 | -1.16055764 | 99.9644% | +4.130e-4 | -7.438e-5 | +0.000e0 | 325 / 0 | 32.46 | 8.73 |
| 1e-3 | -1.16056162 | 99.9648% | +4.090e-4 | -7.434e-5 | +0.000e0 | 325 / 0 | 32.46 | 9.41 |

| t_cut_mkn | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / dropped | PNOs / pair | Seconds |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | -1.16009798 | 99.9248% | +8.727e-4 | -7.189e-5 | +0.000e0 | 325 / 0 | 32.26 | 8.73 |
| 1e-3 | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 9.62 |
| 1e-4 | -1.16059227 | 99.9674% | +3.784e-4 | -7.491e-5 | +0.000e0 | 325 / 0 | 32.50 | 8.92 |

| f_cut | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / dropped | PNOs / pair | Seconds |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | -1.16044311 | 99.9546% | +5.275e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 8.43 |
| 1e-4 | -1.16044335 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 6.80 |
| 1e-5 | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 9.62 |
| 1e-6 | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 6.36 |

| preset (t_cut_pno, t_cut_do) | E_corr (Eh) | Recovery | E − canonical (Eh) | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / dropped | PNOs / pair | Seconds |
|---|---|---|---|---|---|---|---|---|
| LoosePNO (1e-7, 2e-2) | -1.15873060 | 99.8071% | +2.240e-3 | -5.226e-4 | +0.000e0 | 325 / 0 | 19.55 | 5.47 |
| NormalPNO (1e-8, 1e-2) | -1.16044333 | 99.9546% | +5.273e-4 | -7.424e-5 | +0.000e0 | 325 / 0 | 32.43 | 9.62 |
| TightPNO (1e-9, 5e-3) | -1.16073186 | 99.9794% | +2.388e-4 | -9.493e-6 | +0.000e0 | 325 / 0 | 49.35 | 7.70 |

Read: `t_cut_pno` is the largest single lever: 2.6e-3 Eh off at 1e-6,
falling by 2.3, 2.2, 1.5 and 1.2 times per decade toward a floor near
3e-4. `ΔE_PNO` takes a large share of the truncation back (without it the
1e-6 run would be 5.9e-3 Eh off). Past 1e-9 the
remainder, about 3e-4 Eh, is the domains': `t_cut_do` saturates at
4.1e-4 by 3e-3, and `t_cut_mkn` at 1e-4 takes 1.5e-4 more, so the
fitting domains and the coefficient cut `t_cut_c` hold the rest.
`f_cut` hardly matters: 2.2e-7 Eh at 1e-3, 2e-8 at 1e-4, nothing
below; the LMOs' `F_ik` couplings that carry energy are far above it. No octane pair is
dropped at any setting (every pair overlaps or has a dipole bound over
1e-6), so `ΔE_DIP` is zero throughout; it first appears at C12 below.
LoosePNO / NormalPNO / TightPNO recover 99.81 / 99.95 / 99.98%.

### Alkane scaling: C4, C8, C12, C16 at defaults

`cargo run --release --locked --bin dlpno_scaling`, after
`reference/alkanes.py` (above). All-trans, the same ideal geometry
(`molecules.py`'s `alkane`); the canonical column is each golden's
frozen-core DF-MP2, computed by `molecules.py`'s `generate` (for C12 and
C16 in `.temp/dlpno-alkanes/`: −1.7337953822 and −2.3066197611 Eh).
Domains are means in atoms: per orbital, per kept pair (diagonal pairs
included) and extended (per orbital, over its pairs). "(μν|K) computed" is
the share of the dense `nao² naux` the transformation computed.

| Alkane | AOs | Aux | LMOs | E_corr (Eh) | Canonical (Eh) | Recovery | ΔE_PNO (Eh) | ΔE_DIP (Eh) | Pairs kept / total | PNOs / pair | (μν\|K) computed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 (butane) | 106 | 510 | 13 | -0.58797433 | -0.58812913 | 99.9737% | -2.103e-5 | +0.000e0 | 91 / 91 | 42.54 | 1.0000 |
| C8 (octane) | 202 | 974 | 25 | -1.16044333 | -1.16097064 | 99.9546% | -7.424e-5 | +0.000e0 | 325 / 325 | 32.43 | 1.0000 |
| C12 (dodecane) | 298 | 1438 | 37 | -1.73282941 | -1.73379538 | 99.9443% | -1.304e-4 | -1.157e-6 | 671 / 703 | 26.30 | 1.0000 |
| C16 (hexadecane) | 394 | 1902 | 49 | -2.30518332 | -2.30661976 | 99.9377% | -1.868e-4 | -3.899e-6 | 1031 / 1225 | 24.00 | 1.0000 |

| Alkane | PAO atoms: orbital / pair / extended | Fitting atoms: orbital / pair / extended |
|---|---|---|
| C4 | 11.54 / 13.23 / 14.00 | 7.38 / 10.42 / 14.00 |
| C8 | 13.04 / 19.06 / 26.00 | 7.68 / 12.76 / 26.00 |
| C12 | 13.57 / 21.93 / 38.00 | 8.65 / 15.00 / 38.00 |
| C16 | 13.84 / 23.36 / 48.94 | 8.98 / 15.93 / 46.82 |

| Alkane | localize | pao | doi | prescreen | domains | transform | pairs | overlaps | residual | total |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 0.005 | 0.000 | 0.313 | 0.010 | 0.005 | 0.645 | 0.125 | 0.021 | 0.119 | **1.244** |
| C8 | 0.011 | 0.002 | 1.077 | 0.039 | 0.028 | 4.065 | 1.360 | 0.235 | 0.515 | **7.332** |
| C12 | 0.029 | 0.006 | 2.866 | 0.047 | 0.073 | 12.063 | 5.337 | 1.045 | 1.020 | **22.484** |
| C16 | 0.050 | 0.013 | 9.586 | 0.069 | 0.144 | 35.890 | 10.119 | 1.455 | 1.528 | **58.854** |

| Wall time ~ N_AO^k, C8 to C16 | k, fitted over C8, C12, C16 | k, C8 and C16 alone |
|---|---|---|
| total | 3.10 | 3.12 |
| transform | 3.23 | 3.26 |

The exponent is the least-squares slope of ln(wall time) against
ln(N_AO) over C8, C12 and C16, and the two-point C8–C16 slope beside it.

Read: **at C16 the method is not yet in its sparse regime.** The orbital
domains have saturated (13.8 PAO atoms, 9.0 fitting atoms, flat from C8),
the pair domains nearly (23.4), and pairs begin to drop at C12 (32 of 703)
and C16 (194 of 1225), but the *extended* domains still span the
molecule (48.9 of 50 atoms at C16), so every aux shell's `L(K→μ)` and
`L(K→ν)` reach every AO shell and the transformation computes the whole
dense `(μν|K)` (1.0000 to four digits): its cost is the dense one, `nao² naux`, and its exponent
3.2–3.3 is that cubic. The extended domain stops growing only once the
chain outgrows the pair list's reach, which C16 has not (each LMO keeps
about 40 of its 48 partners); where that falls is not measured here, so
the linear regime of paper I starts past the sizes measured. The DOI stage, dense over every PAO
and LMO on the grid, is the second cost (9.6 s at C16) and grows the same
way. The recovery falls slowly with size (99.974% at C4 to 99.938% at
C16, `ΔE_DIP` −3.9e-6 Eh at C16), still inside paper I's band.

C20 and up were not run: the issue's sizes stop at C16, and the golden's
numpy DF-MP2 (`molecules.py`'s `df_mp2`) holds the dense `(μν|P)`, 4.5 GB
at C20 and 7.8 GB at C24 on a 15 GB box. Measuring the crossover needs
longer chains, a leaner generator, and is a follow-up.

## The port plan

What each stage of `energy::dlpno_mp2` becomes on a card, where the host
stays, and the tree crate it meets. The pattern throughout: the host
builds the sparse maps (integer work, small), and every floating-point
step is a **ragged batch**, the per-pair (or per-aux-shell) blocks sorted
into groups by their block sizes so each group is one strided-batched
launch.

| Stage | Where | Becomes | Meets |
|---|---|---|---|
| 0. C, ε | card | the DF-RHF `fb-host-scf` stands in for | `fb-scf` |
| 1. `localize` (Foster–Boys) | card | the localization driver with a second criterion; the dipole integrals once, on the host | `fb-localization` (its Pipek–Mezey block driver), `fb-integrals-host` (dipoles) |
| 2. `pao` (P̃ = 1 − C_occ C_occᵀ S, S̃, F̃) | card | three GEMMs over `nao × nao` | `fb-core-gpu` (`GpuResources::gemm`) |
| 3. `doi` | card | AO values on grid batches, squared, and `DOI²` as one GEMM of squared values per batch | `fb-core-gpu` (`gemm`); the AO-on-grid kernel the tree does not have (a new kernel library entry, beside `fb-grid`'s host grid) |
| 4. `prescreen` | host | `O(n_occ²)` dipole estimates, microseconds | none (`fb-core` only) |
| 5. `domains` | host | the sparse maps, and from them the batch descriptors (block sizes, offsets) every later launch reads, uploaded once | none; `fb-core-gpu` (`Stream::upload`) |
| 6. `transform` | card | the outer loop over aux shells K, each a three-center launch restricted to `L(K→μ) × L(K→ν)`, then the two GEMMs (`C_subᵀ I_K`, `P̃_subᵀ (iν\|K)`) as ragged batches by list length | `fb-integrals`, `fb-integrals-sys` (the three-center kernels): the tree's DF build (`EriManager`'s builder) computes `(μν\|K)` for all screened μν and fits it globally (B = L⁻¹(μν\|K)); DLPNO needs the **unfitted, per-shell, list-restricted** form, a new entry point over the same kernels |
| 7. pairs (`Paos::domain`, `local_fit`, `pno`) | card | per pair: the PAO domain's `S̃_D` and `F̃` eigenproblems, the metric block `V_(ij)`'s Cholesky and solve, `K^ij`'s GEMMs, the pair density's eigenproblem: each a ragged batch keyed by block size | `fb-core-gpu` (`gemm_strided_batched`, `syevd`), `fb-recipes` (`cholesky`, `trsm`, `jacobi` for blocks up to 64): there is no batched `syevd` or `potrf`, so the large blocks (pair domains of about 180 PAOs at C16) need one, or a size-grouped loop over streams |
| 8. overlaps `S^{ij,kl}` | card | `Q^ijᵀ S̃ Q^kl` per coupled pair, a ragged GEMM batch | `fb-core-gpu` (`gemm_strided_batched`) |
| 9. `residual` (Jacobi–DIIS) | card, DIIS on host | the PNO residual's GEMMs per pair and per partner, ragged; the update is `fb-recipes`' denominator division in each pair's PNO basis; the DIIS subspace solve on the host | `fb-core-gpu`, `fb-recipes` (`divide_t2`'s pattern), `fb-cc` (its CCSD iteration's DIIS) |
| 10. the sums | host | three scalars | none |

The host keeps the maps (steps 4, 5), the batch bookkeeping, the DIIS
extrapolation and the sums: everything whose size is the pair count, not
the basis.

### What the prototype did not build

- **Sparse DOI batching.** `doi` evaluates every AO on the whole grid and
  forms the dense `n_ao × n_occ` DOI matrix; paper I batches the grid by
  space and touches only the functions alive in each batch. It is the
  second cost at C16 (9.6 s).
- **Linear-scaling localization and PAO construction.** Foster–Boys runs
  dense Jacobi sweeps over every LMO pair, and the PAOs are the dense
  projector `1 − C_occ C_occᵀ S`; paper I builds both sparsely.
- **The non-linear O(N²) two-index quantities paper I also keeps**: the
  PAO overlap `S̃` and Fock `F̃`, `F_ij`, the aux metric and the DOI
  matrices are held dense here, as paper I holds them (they are cheap at
  these sizes), but nothing sparse stores them for the sizes where they
  would matter.
- **The sparse regime itself.** At C16 the transformation is still dense
  (above); the linear scaling of `transform` is built by the maps but not
  yet measured.

### What the next prototypes take unchanged

`experimental/dlpno/ccsd` and on take, as they are: `sparse_map` (the
maps and their operations, which a triples list `L(ij→k)` is one more
chain of), `domains`, `eri3`, `transform` and `local_fit` (the
`(i μ̃|K)` slabs and a pair's local fit, which CCSD's integral classes
extend with more index types), `pao` (PAOs and quasi-canonical domains),
`doi`, `localize`, `prescreen` (the pair list and `ΔE_DIP`), `pno` (PNOs
from the semicanonical MP2 amplitudes are CCSD's PNOs too, and the
recipe TNOs repeat one level up), `linalg`, `molecules` and `thresholds`.
`residual` is MP2's own: CCSD replaces it with its residual over the
same PNO–PNO overlaps, and `energy`'s steps 1 to 7 stay its pipeline's.
