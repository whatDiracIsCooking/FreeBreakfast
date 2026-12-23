# aims-pyscf — SA-CASSCF energies and one gradient from PySCF, in-process

A host-only experiment (milestone 97, #5181): PySCF run inside the Rust
process through PyO3, with no worker process and no wire format. Each call
gives the N state energies of a state-averaged CASSCF (equal weights), the
gradient of one asked state, and the converged orbitals and CI vectors, which
start the next call. Plain Rust on crates.io (`pyo3`, `numpy`, `rand`,
`rand_chacha`), with no free-breakfast code, no GPU, no CMake and no
submodule. Atomic units throughout; every random draw is seeded. It defines
no `Electronic` implementation (a later issue's); it depends on
`experimental/aims` by path only for its Hessian file (`hessian`, below).

| Item | What |
|---|---|
| `src/sa_casscf.py` | The PySCF call sequence, one stateless function, `include_str!`ed and loaded with `PyModule::from_code`. It makes no decision: every setting arrives from Rust |
| `Pyscf` | The embedded interpreter with the module loaded (`Pyscf::new`); `evaluate(problem, settings, geometry, state, start) -> Point` |
| `Problem` | Symbols, basis name, `ncas`, `nelecas`, `two_s` (held by PySCF's spin penalty, `fix_spin_`), `nstates` |
| `Settings` | Every solver setting, the orbital `Carry` and PySCF's thread count, the one thread option (`lib.num_threads`). `Default` is the set below |
| `Point`, `Converged`, `Matrix` | Energies, the gradient (`Option`: `state = None` asks for energies alone), macro iterations and wall time; the converged MOs (AO × MO) and one CI vector per state, row-major `Vec<f64>` with shapes, owned on the Rust side |
| `Error` | `Python` (the traceback), `NotConverged`, `Input` |
| `ethylene` | The probe's and the tests' molecule: SA-2-CASSCF(2,2)/6-31G*, D2h geometry, seeded displacements |
| `src/bin/probe.rs` | The timings below: `cargo run --release --locked --bin probe [threads]` |

Calls are made one at a time: `evaluate` holds a process-wide mutex across
the PySCF call, since PySCF releases the GIL inside its C code. Nothing wraps
a call in rayon.

## The start

Without a start the CASSCF begins from a converged RHF. With one, no RHF is
run: the CI vectors are passed as they are, and the orbitals are carried onto
the new geometry's basis by `Settings::carry`, then orthonormalised in the
new metric by Löwdin's symmetric scheme, `C (Cᵀ S C)^(-1/2)`, the
orthonormal set nearest the carried one.

- `Carry::Follow` (the default) keeps the coefficients: each AO has moved
  with its atom, so each orbital moves with the nuclei.
- `Carry::Overlap` takes each old orbital's least-squares image in the new
  basis through the cross-geometry overlap, `S⁻¹ S(new, old) C_old`: the
  orbital stays where it was, which a moved basis cannot represent for the
  core (a carbon 1s with an exponent of 3047 shifted 0.02 bohr).

The issue cites SpawningWithBerry's provider (`.temp/spawn/features.html`
§6.9) for the method; that file is not in this clone, so both were built
from first principles. At a 0.02 bohr move, `Overlap` started the SA energy
2.8e-2 hartree high (orbital gradient 0.77) and took 6 macro iterations;
`Follow` started 5.9e-3 high (0.23) and took 3, where the cold start took 4
(prototype, `numpy` seed 3). The probe below sets both beside the cold one.

## Settings

`Settings::default()`: `conv_tol` 1e-10 (the issue's), `conv_tol_grad` 1e-7,
the CI solver's `conv_tol` 1e-12, the augmented Hessian's `ah_conv_tol`
1e-14, `ah_start_tol` 1e-4 and `ah_max_cycle` 60, 100 macro iterations at
most, the cold RHF at 1e-12, one thread. Why each is tighter than PySCF's:

- A state's energy, unlike the average, is not stationary in the orbitals:
  it carries an error first-order in the orbitals' residual. At PySCF's
  default `conv_tol_grad = sqrt(conv_tol)` = 1e-5 a central difference of
  the state energies (h = 1e-3) was off the analytic gradient by up to
  1.1e-5, over the bar; at 1e-7, 1.4e-6.
- The CI solver's default `conv_tol` (1e-8) left the state energies loose
  at the same order.
- With PySCF's default `ah_start_tol` (2.5) the orbital gradient stalled at
  4e-7 to 7e-7 at some geometries and the run hit its cap; at 1e-4 they
  converged in 5. Below about 5e-8 it stalls whatever the settings (a step
  of zero is taken, in both the 1-step and 2-step solvers), so
  `conv_tol_grad` 1e-8 does not converge here.

## Checked (2026-12-23)

`cargo test --locked`, in debug, about 65 s on 2 of 4 cores
(`OMP_NUM_THREADS=2`, the tests' `threads = 2`): 2 tests pass, 0 ignored.

- **The gradient against a central difference** of the same state's energy,
  h = 1e-3 bohr, at 3 seeded displacements of ethylene (up to 0.05 bohr per
  coordinate, seeds 5181 to 5183), all 18 coordinates, both states: worst
  3.3e-6 hartree/bohr against the bar of 1e-5. The bar is the stencil's
  `h² |∂³E| / 6` (1.7e-7 per hartree/bohr³) plus the convergence's term
  above; the test prints its worst beside the bar. The displaced energies
  are cold: warm from the centre's start they converged to points whose
  state energies differ from the cold ones by up to about 1e-8 hartree, and
  at seed 5181's coordinate 2 that put the warm difference 2.0e-5 off where
  the cold one was 3.2e-7 off (and agrees with h = 5e-4 to 2e-3 as `h²`).
  The averaged energy agrees either way; a later issue that differences
  warm state energies should know this.
- **A warm call at the converged geometry** returns both energies within
  1e-9 hartree of the cold call's, in 2 macro iterations against 4.

`cargo clippy --locked --all-targets -- -D warnings` is clean, and
`cargo fmt --check` and `ruff check` / `ruff format --check` on
`src/sa_casscf.py` pass.

## Telling a skipped run

Both tests need PySCF. Without it (no venv found, or the venv lacks it) each
**fails**, naming the import error and this switch: with
`FB_AIMS_PYSCF_SKIP=1` each instead prints `SKIP <test>: PySCF is not
importable: …` to stderr and passes. A run under that variable has checked
nothing: run it with `-- --nocapture` and look for `SKIP` lines, or leave the
variable unset, where a missing PySCF cannot pass.

## The probe (`cargo run --release --locked --bin probe`)

Ethylene SA-2-CASSCF(2,2)/6-31G*, the gradient of state 1, 2 PySCF threads,
on a 4-core cloud container shared with another build (times are noisy to
about 0.5 s). `x1` is `x0` moved by a uniform draw per coordinate, seed 5181.

| Call | Wall (s) | Macro iterations |
|---|---|---|
| cold at x0, first call (imports and setup) | 2.33 | 4 |
| cold at x0 | 2.10 | 4 |
| warm at x0 from x0 | 2.05 | 2 |
| x1 ±0.005: cold | 2.49 | 4 |
| x1 ±0.005: warm from x0, `Follow` | 2.66 | 4 |
| x1 ±0.005: warm from x0, `Overlap` | 2.22 | 5 |
| x1 ±0.005: warm from x0, `Follow`, no gradient | 0.21 | 4 |
| x1 ±0.02: cold | 2.28 | 5 |
| x1 ±0.02: warm from x0, `Follow` | 1.90 | 5 |
| x1 ±0.02: warm from x0, `Overlap` | 2.08 | 6 |
| x1 ±0.02: warm from x0, `Follow`, no gradient | 0.32 | 5 |

What it says for sizing: a call is about 2 s, and the gradient is about
1.8 s of it (PySCF's SA-CASSCF Lagrangian solve); the CASSCF is 0.2 to
0.3 s. The warm start saves iterations only at the converged geometry: at a
step's displacement the cold RHF start is already as close, since the run is
dominated by its tail to `conv_tol_grad` 1e-7. A trajectory of N steps with
one gradient per step costs about 2N s at these settings, and N s per extra
state's gradient. The cold and warm (`Follow`) energies at x1 agree within
3e-10 (±0.005) and 1.1e-8 (±0.02) hartree.

## The Hessian (`hessian`, `cargo run --release --locked --bin hessian -- <out>`)

One state's 3N × 3N Cartesian Hessian by central differences of its
gradient (#5184), for the initial conditions' normal modes. Atomic units.

| Item | What |
|---|---|
| `hessian::central_differences(geometry, h, gradient)` | Row `i` is `(g(x + h e_i) − g(x − h e_i)) / 2h`, 6N calls of `gradient`, a closure, so the same routine runs over any gradient source |
| `hessian::Differenced` | The symmetrised `(H + Hᵀ)/2` as an `fb_aims::hessian::Hessian` (symbols, masses, geometry, matrix), and `asymmetry`, the largest `H_ij − H_ji` in magnitude before it |
| `hessian::of_state(pyscf, problem, settings, geometry, state, h)` | The SA-CASSCF state's Hessian: one cold call at `geometry`, then 6N gradient calls each warm from it |
| `hessian::masses` | PySCF's isotope-averaged `elements.MASSES` (daltons) × `ELECTRON_MASSES_PER_DALTON` = 1822.888486209 (CODATA 2018's `m_e` = 5.48579909065e-4 u, inverted) |
| `hessian::mass_weighted_eigenvalues` | All 3N `ω²` of the mass-weighted symmetric part, rigid motions included (a cyclic Jacobi) |
| `hessian::ethylene_s0()` | Ethylene's S0 minimum, SA-2-CASSCF(2,2)/6-31G* at `Settings::default()` |
| `src/hessian.py` | The masses, and the check's RHF gradient and analytic Hessian, `include_str!`ed |
| `src/bin/hessian.rs` | Ethylene S0 at `ethylene_s0()`, h = `STEP` = 5e-3 bohr, written to `<out>` |

**The file** is fb-aims' Hessian file, written by its own writer
(`fb_aims::hessian::Hessian::save`): plain text, bohr, electron masses,
hartree/bohr², floats that round-trip (`experimental/aims/README.md`,
"Initial conditions from normal modes"). `fb_aims::initial::NormalModes`
reads it as it is.

**The geometry** was made once, by hand: scipy's BFGS over the three D2h
coordinates (the carbons' `z`, the hydrogens' `y` and `z`) from
`ethylene::geometry()`, PySCF's state-0 SA-CASSCF gradient chained onto
them, at this crate's default tolerances, to a largest Cartesian gradient
of 7.9e-12 hartree/bohr (E₀ = −78.049758024570 hartree, 8 gradient calls).
There is no optimiser here; the caller supplies the geometry.

**Checked (2026-12-23)**, `PYO3_PYTHON=<root>/.venv/bin/python`,
`OMP_NUM_THREADS=2`:

- `rhf_water_against_analytic` (in the default run): the routine over
  PySCF's RHF gradient of water/STO-3G against PySCF's analytic RHF Hessian,
  worst 3.42e-6 hartree/bohr² against the bar of 1e-5, at h = 2.5e-3. The
  bar is the stencil's `h²/6 · ∂⁴E`; the worst entry, O z,z, has
  `∂⁴E ≈ 3.3` hartree/bohr⁴, so at the issue's h = 5e-3 it was 1.37e-5,
  over the bar, and the check's step is halved. The error scales as h²
  (5.48e-5, 1.37e-5, 3.42e-6, 8.6e-7 at h = 1e-2 down to 1.25e-3) and does
  not move with the CPHF tolerance; the table is beside the test.
- `ethylene_s0_hessian` (`#[ignore]`d, 37 SA-CASSCF gradient calls:
  `cargo test --release --locked -- --ignored`): the asymmetry before
  symmetrising is 9.85e-6 hartree/bohr² (bar 1e-5, near it: the stencil's
  term at h = 5e-3, as water's 8.8e-6 was); six `ω²` are at most 6e-10 in
  magnitude (bar 1e-5) and the other twelve are 1.63e-5 to 2.43e-4, all
  positive; the file reads back exactly and gives 12 normal modes.

**Wall time** of the ethylene Hessian, 37 calls at 2 PySCF threads on the
4-core container while a sibling agent's build and PySCF ran beside it: the
binary 130.7 s (load average 6.3 to 8.3), the ignored test 151.4 s (load
average about 8). About 3.5 to 4 s a call under that load, against the
probe's 2 s; an idle machine should take about 75 s.

The binary's `ω` for the record, cm⁻¹: 887, 1264, 1343, 1441, 1473, 1606,
1775, 2684, 3321, 3341, 3399, 3425 (SA-CASSCF(2,2), no scaling).

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked. PyO3 links against the interpreter `PYO3_PYTHON`
names; `build.rs` makes that interpreter's library directory the binaries'
`RUNPATH`, so they load the same `libpython3.13.so.1.0` at run time rather
than whichever one `ldconfig` knows, and records its venv (its `sys.prefix`,
when that differs from `sys.base_prefix`). At run time `Pyscf::new` adds
`$VIRTUAL_ENV/lib/python3.X/site-packages` when `VIRTUAL_ENV` is set, and
the recorded venv's otherwise, with `site.addsitedir`.

```bash
cd experimental/aims-pyscf
export PYO3_PYTHON=/opt/venv/bin/python   # in the devcontainer
export OMP_NUM_THREADS=2
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo run --release --locked --bin probe
```

- **In the devcontainer**: `/opt/venv` is the image's `uv sync --frozen`
  venv, PySCF in it from the `tools` group; its `python` is uv's, and
  `RUNPATH` points at uv's `libpython3.13.so` beside it.
- **On a bare host**: `uv sync --group tools` from the repository root makes
  `.venv` with PySCF; then `PYO3_PYTHON=<root>/.venv/bin/python`.
  `.venv/bin/python` links to uv's managed CPython
  (`/opt/uv/python/cpython-3.13.14-linux-x86_64-gnu` here), and that is the
  `libpython3.13.so` the binaries load (`ldd target/release/probe`), not the
  system's `/usr/lib/x86_64-linux-gnu/libpython3.13.so`; the stdlib is found
  from it. This run was checked this way, with
  `PYO3_PYTHON=/home/user/FreeBreakfast/.venv/bin/python` (PySCF 2.14.0,
  numpy 2.5.4).
- Changing `PYO3_PYTHON` rebuilds `build.rs`; another venv at run time is
  `VIRTUAL_ENV=<venv>`.

Nothing in either gate builds this package; it is checked by hand only.
