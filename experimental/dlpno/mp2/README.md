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
is canonical frozen-core DF-MP2 over the same fitting set. No DLPNO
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

## The modules

`src/lib.rs` declares every module of the milestone; each issue fills its
own file, its test and its `notes/<module>.md`.

| Module | What | Checked by |
|---|---|---|
| `linalg` | faer's symmetric and generalized-symmetric eigenproblems, the Cholesky solve, `S^{-1/2}`, the product, over column-major `&[f64]` | `tests/linalg.rs`, each against its defining identity (#5522) |
| `molecules` | the fixed molecules, their cc-pVDZ and cc-pVDZ-JKFIT, and the golden readers | `tests/goldens.rs`: shapes against headers, the host S against the golden's, `CᵀSC = 1` (#5522) |
| `thresholds` | paper I's thresholds, its defaults and `zero()` | `tests/goldens.rs` reads none; every later test uses it (#5522) |
| `sparse_map` | the sparse map and its operations: inversion, union, intersection, chaining, groups | `tests/sparse_map.rs`, property tests against dense boolean matrices (#5523) |
| `eri3` | `(μν\|K)` on the host, one aux shell over AO shell lists | `tests/eri3.rs`, against PySCF's `int3c2e` (#5524) |
| `localize` | Foster–Boys localization of the valence orbitals | `tests/localize.rs`: orthogonality, span, stationarity (#5525) |
| `pao` | PAOs, and their quasi-canonical non-redundant form in a domain | `tests/pao.rs`: the full domain's energies are the virtuals' (#5526) |
| `doi` | AO values on a grid, the differential overlap integrals | `tests/doi.rs`, against PySCF's `eval_gto` and a numpy DOI (#5527) |
| `pno` | a pair's semicanonical amplitudes, PNOs and truncation correction | `tests/pno.rs`, seeded identities (#5528) |
| `residual` | the PNO residual, the energy, the Jacobi–DIIS solver | `tests/residual.rs`: the Hylleraas stencil, a dense solve (#5529) |
| `domains` | every sparse map of the method | `tests/domains.rs`, against brute force on dense matrices (#5530) |
| `transform` | the sparse transformation to `(i μ̃\|K)` | `tests/transform.rs`, against the dense transformation (#5531) |
| `prescreen` | the dipole pair estimate, its collinear bound, the pair list | `tests/prescreen.rs`, against PySCF's semicanonical pair energies (#5532) |
| `local_fit` | a pair's exchange block from its fitting domain | `tests/local_fit.rs`, against the dense fit (#5533) |
| `energy` | the pipeline end to end | `tests/energy.rs`: zero thresholds equal canonical DF-MP2 (#5534) |
| `src/bin/` | the threshold sweeps and the alkane scaling | run to completion, the tables below (#5535) |

## Conventions

- **Units**: atomic units, bohr and hartree.
- **Arrays**: dense arrays are column-major `&[f64]` (first index fastest),
  as a `.npy` golden is written and `fb_io::npy` reads it.
- **AO order and normalization**: the tree's (`fb-basis`): atom by atom,
  the document's shells in order, each shell's `2l + 1` real solid
  harmonics `m = -l..l`; contractions as `fb_io::basis` reads them, placed
  `primitive_normalized()`. `reference/common.py` carries PySCF's arrays
  to it, and `tests/goldens.rs` proves the map on S.
- **Orbitals**: a golden's C runs core, valence, virtual. Occupied indices
  i, j, k run over the **valence** LMOs only; the frozen core (one orbital
  per C and O) is never correlated and never mixed in, but the PAOs are
  projected against it too.
- **Thresholds**: `thresholds::Thresholds`, paper I's defaults; `zero()`
  turns every truncation off.

## The molecules

`reference/data/molecules.json`, in bohr; each has a golden under
`reference/data/molecules/<name>/` (DF-RHF over cc-pVDZ-JKFIT to 1e-10 in
the energy, PySCF 2.14):

| Name | What | AOs | Aux | Occupied (frozen) | E(RHF) | E_corr DF-MP2 |
|---|---|---|---|---|---|---|
| `h2o` | water, experimental equilibrium | 24 | 116 | 5 (1) | −76.0267778042 | −0.2015783551 |
| `h2o_dimer` | two rigid monomers, R(O–O) 2.91 Å | 48 | 232 | 10 (2) | −152.0626815449 | −0.4057281654 |
| `h2o_dimer_30` | the same at R(O–O) 30 bohr | 48 | 232 | 10 (2) | −152.0535896799 | −0.4031536668 |
| `h2o_dimer_60` | the same at R(O–O) 60 bohr | 48 | 232 | 10 (2) | −152.0535597494 | −0.4031563378 |
| `butane` | n-butane, all-trans, ideal angles | 106 | 510 | 17 (4) | −157.3070923686 | −0.5881291283 |
| `octane` | n-octane, all-trans, ideal angles | 202 | 974 | 33 (8) | −313.4519697138 | −1.1609706410 |

Twice the monomer's correlation energy is −0.4031567102. The 60-bohr
dimer's is 3.7e-7 Eh above it and the 30-bohr dimer's 3.0e-6, a ratio of
8.2, so the gap falls as R⁻³: it is the correlation correction to the
monomers' dipole–dipole interaction (each monomer's orbitals polarized by
the other's field), which sits in the intramolecular pairs, not the
dispersion (R⁻⁶, about 1e-9 Eh at 60 bohr) the dropped pairs carry.

## Dependencies

Fixed by #5522 for the whole milestone: no later module edits
`Cargo.toml` or `Cargo.lock`. By path, the device-free crates `fb-basis`,
`fb-core`, `fb-io`, `fb-integrals-host` and `fb-stamps` (none links
anything) and `experimental/grid`'s `fb-grid` for the molecular grid;
`faer` 0.24 (no default features) as `experimental/relativistic` takes
it; `rayon`; `contracts` (built from `vendor/contracts`, the workspace's
patch); `libm`; `serde_json` (`float_roundtrip`) for `molecules.json` and
the goldens' headers; `rand` (no default features) with `rand_xorshift`
for seeded inputs, in the library too (localize's random start); and,
for tests only, `proptest`. `Cargo.lock` is the workspace's lock, pruned
by cargo to this package's graph, with faer's subgraph added at the
versions `experimental/relativistic/Cargo.lock` holds.
