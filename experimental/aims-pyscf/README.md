# aims-pyscf — SA-CASSCF energies, gradients, couplings and overlaps from PySCF, in-process

A host-only experiment (milestone 97, #5181, #5182, #5185, #5189): PySCF run inside the
Rust process through PyO3, with no worker process and no wire format. Each
call gives the N state energies of a state-averaged CASSCF (equal weights),
and as asked the gradients of some states, the derivative couplings of ordered
pairs of states, and the state overlap with a carried point; and the
converged orbitals and CI vectors, which start the next call or are carried
to a later one. Plain Rust on crates.io (`pyo3`, `numpy`, `rand`,
`rand_chacha`), with no free-breakfast code, no GPU, no CMake and no
submodule. Atomic units throughout; every random draw is seeded. It depends
on `experimental/aims` by path for its Hessian file (`hessian`, below) and
for the `Electronic` trait it implements (`electronic::SaCasscf`, "The
backend", below).

| Item | What |
|---|---|
| `src/sa_casscf.py` | The PySCF call sequence, one stateless function, `include_str!`ed and loaded with `PyModule::from_code`. It makes no decision: every setting arrives from Rust |
| `Pyscf` | The embedded interpreter with its own copy of the module loaded (`Pyscf::new`); `evaluate(problem, settings, geometry, want, start) -> Point`; `calls() -> Calls` |
| `Problem` | Symbols, basis name, `ncas`, `nelecas`, `two_s` (held by PySCF's spin penalty, `fix_spin_`), `nstates` |
| `Settings` | Every solver setting, the orbital `Carry` and PySCF's thread count, the one thread option (`lib.num_threads`). `Default` is the set below |
| `Want` | What a call computes beyond the energies: `gradients` (states; one kernel per distinct state), `couplings` (ordered pairs `(I, J)`), `overlap` (a carried `Converged`) |
| `Overlap` | `states`, `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`, and `core_active`, the largest core–active MO overlap element |
| `Point`, `Converged`, `Matrix` | Energies, `(state, gradient)` per wanted state, macro iterations and wall time; the converged MOs (AO × MO) and one CI vector per state, row-major `Vec<f64>` with shapes, owned on the Rust side |
| `Calls` | The PySCF calls a `Pyscf`'s module has made, by kind: CASSCF solves, gradient kernels, coupling kernels, overlaps (the module's `CALLS`, its one state, which no call reads) |
| `Error` | `Python` (the traceback), `NotConverged`, `Input` |
| `electronic::SaCasscf` | `fb_aims::electronic::Electronic` and `Persist` over `evaluate` ("The backend") |
| `ethylene` | The probe's and the tests' molecule: SA-2-CASSCF(2,2)/6-31G*, D2h geometry, seeded displacements |
| `src/bin/probe.rs` | The timings below: `cargo run --release --locked --bin probe [threads]` |
| `trajectory` | One TBF on one state over `SaCasscf`: `momentum` (the seeded start), `begin`, `advance`, each giving a `Record` ("One TBF") |
| `src/bin/trajectory.rs` | One TBF on ethylene, a line per step ("One TBF") |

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
- **The polish** (`polish_tol` 1e-10, `polish_max_cycle` 4): PySCF's
  solvers stop short of the residual the coupling's check needs. Its
  Davidson drops a correction whose squared norm is under `lindep`
  (1e-12), so the CI vectors kept residuals up to 8.2e-7 (ethylene twisted
  30°, seed 5182); its augmented Hessian does the same at `ah_lindep`
  (1e-14), so the orbital gradient stalls near 1e-7. After PySCF's CASSCF
  converges, Newton steps on the joint orbital+CI gradient of
  `newton_casscf.gen_g_hop`, `H x = −g` by GMRES (diagonal
  preconditioner), take the orbitals and the CI vectors from the step
  itself, then rotate the CI vectors among themselves to diagonalise H
  (the equal-weight average leaves that rotation free), until the norm is
  under `polish_tol`. Two steps took it from 8.2e-7 through 2e-10 to
  4e-13 at seed 5182. It costs 0.1 to
  0.2 s a call. A point it cannot bring under `polish_tol` is
  `NotConverged`. Without it the coupling check fails ("Couplings",
  #5261).
- With PySCF's default `ah_start_tol` (2.5) the orbital gradient stalled at
  4e-7 to 7e-7 at some geometries and the run hit its cap; at 1e-4 they
  converged in 5. Below about 5e-8 it stalls whatever the settings (a step
  of zero is taken, in both the 1-step and 2-step solvers: `ah_lindep`
  above), so `conv_tol_grad` 1e-8 does not converge here: the polish goes
  the rest of the way.

## Couplings

`Want::couplings` asks for `d_IJ = ⟨φ_I|∇φ_J⟩`, 1/bohr, for each ordered
pair, states counted from 0 in ascending energy: `experimental/aims`'
convention, with `d_JI = −d_IJ`. It is the full coupling, CSF term in
(`pyscf.nac.sacasscf`, `use_etfs=False`, `mult_ediff=False`), not the
electron-translation-factor one, so it does not obey the translational sum
rule exactly. PySCF's `kernel(state=(I, J))` returns `⟨φ_I|∇φ_J⟩`, the
opposite of its docstring (#667); the order and the sign were fixed by the
check below, against the overlap's difference. One kernel runs per
unordered pair, for `(min, max)`, and the reverse order is its negative.

### Why the CASSCF is polished (#5261)

At seed 5182 PySCF's coupling and the overlap's difference disagreed by
2.1e-5 (4.2e-4 relative), with a stable h → 0 limit. Split into PySCF's
two terms, the CSF term (`nac_csf`) matched the difference of the overlap
taken with the orbital coefficients held and the AO basis moved (2.58e-2 to
3e-8), and the CI term was 1.7e-5 off the remainder. The cause was
neither formula but the states: PySCF's solvers stop short (Settings), the
CI at a residual of 8.2e-7 and the orbitals near 1e-7, and the difference
divides each displaced point's resulting error by `4h`, with a bias that is
smooth in the geometry and so passes for a converged limit. With the CI
exact alone (the Davidson's `lindep` lowered to 1e-18) the error was up to
1.1e-4 relative and moved with h; with
the polish to 1e-10 it is the stencil's h² at every seed (prototype, h =
1e-3, 5e-4, 2.5e-4: 4.3e-6, 1.1e-6, 2.9e-7 relative at seed 5182, the same
fourfold fall at 5183 and 5184). PySCF's analytic coupling moved by 1.2e-5
relative, the difference by 4e-4: it was the difference that was wrong.

## The state overlap

`Want::overlap` carries a point (its geometry, orbitals and CI vectors) and
returns `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`, carried states by current ones.
The MO overlap is `S = C_carriedᵀ S_AO(carried, here) C`, the AO overlap
between the two geometries' bases. Every determinant at either point holds
the same doubly occupied core, so each determinant overlap is
`det(S_cc) det(T[P, Q])` per spin with `T = S_aa − S_ac S_cc⁻¹ S_ca`, the
Schur complement of the core block: `T` goes into
`pyscf.fci.addons.overlap` and the core enters as the factor `det(S_cc)²`.
No core–active block is neglected. Neglected (`T = S_aa`, the core as the
factor `det(S_cc)²` alone), the error is second order in `S_ac`, whose
largest element is `Overlap::core_active`: 4.1e-4, 9.3e-4 and 4.4e-4 at
the coupling check's 2h = 2e-3 bohr (seeds 5182 to 5184), where the
neglected form moved the difference by 1.1e-9, 1.7e-7 and 9.6e-8 (up to
1.4e-6 relative; prototype, polished states). It is small, but exact costs
one 7 × 7 solve. No sign is fixed:
the overlap is returned as computed, and the caller aligns.

## Checked (2026-12-23)

`cargo test --locked`, in debug, 161 s on 4 cores
(`OMP_NUM_THREADS=2`, the tests' `threads = 2`): 11 tests pass (these 4,
"The Hessian"'s 3 and "The backend"'s 4), 1 ignored (`ethylene_s0_hessian`,
below).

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
  warm state energies should know this. (Measured before the polish; with it,
  warm and cold state energies at the 36 displaced points of the S0
  Hessian agreed within 2.4e-12 hartree.)
- **The coupling against the overlap's difference**: `d_01·v` against
  `[O_01(R−hv, R+hv) − O_10(R−hv, R+hv)]/(4h)`, signs aligned by the
  overlap's diagonal, h = 1e-3 bohr, at 3 seeded geometries of ethylene
  twisted 30° off planarity and displaced up to 0.05 bohr (seeds 5182 to
  5184), each with a seeded direction: errors 6.5e-7, 2.1e-6 and 4.2e-6
  (1.6e-5 to 2.3e-5 relative) against bars of 4.9e-6, 1.2e-5 and 2.0e-5
  (`1e-4 |d_01·v| + 1e-6`), worst 0.21 of its bar; `d_10 = −d_01` within
  1e-8.
- **The overlap of a point with itself** is the identity within 1e-8 once
  aligned (off-diagonal 5e-14).
- **A warm call at the converged geometry** returns both energies within
  1e-9 hartree of the cold call's, in 2 macro iterations against 4.

`cargo clippy --locked --all-targets -- -D warnings` is clean, and
`cargo fmt --check` and `ruff check` / `ruff format --check` on
`src/sa_casscf.py` pass.

## Telling a skipped run

Every test needs PySCF. Without it (no venv found, or the venv lacks it) each
**fails**, naming the import error and this switch: with
`FB_AIMS_PYSCF_SKIP=1` each instead prints `SKIP <test>: PySCF is not
importable: …` to stderr and passes. A run under that variable has checked
nothing: run it with `-- --nocapture` and look for `SKIP` lines, or leave the
variable unset, where a missing PySCF cannot pass.

## Decisions

- **The convention is `experimental/aims`'**: `d_IJ = ⟨φ_I|∇φ_J⟩`, the
  pair asked for is the pair returned, and the reverse is the negative of
  one kernel, not a second kernel (they agree to 4e-8).
- **The full coupling**, as #5182 asks: the ETF one omits the CSF term,
  65% of `d_01·v` at seed 5182.
- **The core enters exactly**, by the Schur complement, rather than as a
  separate factor with the core–active block dropped: the dropped block's
  effect is measured above (up to 1.4e-6 relative), and keeping it is
  cheap. #5182's agent had first blamed the dropped block for #5261's
  disagreement; it was not the cause.
- **#5261 was fixed on the states, not on either formula**: the CSF term
  and the overlap's formula were each checked by their own difference, and
  PySCF's NAC code was left alone. The fix is a Newton polish in
  `sa_casscf.py`, its numbers from `Settings`.
- **The polish takes its CI vectors from the Newton step, not a
  Davidson.** Lowering the Davidson's `lindep` to 1e-18 fixed the CI
  residual but stopped PySCF's own CASSCF converging (100 macro
  iterations) at 11 of the 36 displaced points of the ethylene S0 Hessian.
- **The polish runs on every call**, energies-only included, so a point's
  energies, gradient, couplings and overlap all come from the same
  converged state; it costs 0.1 to 0.2 s.
- `.temp/spawn/` is not in this clone; the method is from PySCF's own
  documentation and the literature on SA-CASSCF couplings (Lengsfield and
  Yarkony; Fatehi and Subotnik, for the ETF term left out).

## The backend (`electronic::SaCasscf`, #5185)

`SaCasscf::new(pyscf, problem, settings)` is `fb_aims`' `Electronic` over
`Pyscf::evaluate`: the system (atoms, basis, active space, states) and
every setting, PySCF's threads among them, are its constructor's; the
trait is not widened for them. `Carried` is `Converged`, the point's
geometry, MOs and CI vectors as owned arrays (`Clone`), so a TBF's
previous point can be kept for a rejected step, handed to a child, cached
by `fb_aims::run` and checkpointed.

- **One `evaluate` is one PySCF call**: the energies always, a gradient
  kernel per distinct wanted state, a coupling kernel per unordered wanted
  pair, and the overlap with the carried point only if `Want::overlap`.
  Nothing unasked is computed, and `Point` holds only what was asked
  (`gradients[I]` is `None` for an unwanted state). `Pyscf::calls` counts
  each kind, and the tests read it.
- **The carried point is the CASSCF's start** whenever one is passed,
  overlap wanted or not (`Settings::carry` onto the new basis); with none,
  the start is the RHF. The overlap is taken against that same point.
- **Signs**: states come back as PySCF gives them, and `fb_aims`' `Tbf`
  aligns them by the overlap's diagonal, as it does for `Surrogate`.
  Nothing here aligns. PySCF's signs are not even repeatable: two calls
  with the same inputs can return a state negated, since the polish's last
  rotation takes its sign from a near-diagonal 2 × 2.
- **Errors** map onto `fb_aims::electronic::Error`: a geometry of the
  wrong length is `Geometry`, a state out of range `State`, a coupling of a
  state with itself `Pair`, an overlap with no carried point `NoCarried`,
  each refused before PySCF is called; a CASSCF or polish that stops at its
  cap is `NotConverged` (which `fb_aims` gained here), and anything PySCF
  raises, or a carried point of another molecule, `Backend` (gained too),
  with the traceback or the reason.
- **`Persist`**: the carried point as little-endian words (lengths, then
  each float's bits), read back to the bit; the backend has no state of
  its own.

**Checked (2026-12-23)**, through the trait alone (`tests::through_the_trait`):

- **The gradient and the coupling against differences** at 2 seeded
  geometries of ethylene twisted 30° (seeds 5185, 5186): each state's
  `Point::gradient` against a central difference of `Point::energies`
  (h = 1e-3, all 18 coordinates), worst 2.99e-7 hartree/bohr against the
  bar of 1e-5; `Point::coupling(0, 1)·v` against the overlap's central
  difference, errors 1.27e-6 and 4.31e-7 against bars of 1.02e-5 and
  3.84e-6, worst 0.12 of its bar. The bars and their analysis are the
  low-level tests' ("Checked", above). The central call ran exactly one
  CASSCF, 2 gradient kernels and 1 coupling kernel; the 36 displaced
  energy calls ran CASSCFs alone.
- **A flipped sign is recovered**: a TBF on state 1 at rest (seed 5189,
  dt = 20 a.u.) stepped twice, and its clone stepped twice with state 1's
  sign flipped by hand in its first step's result (the CI vector, the
  coupling, the overlap's column), so that its second step is taken from a
  carried point with a flipped CI vector. After the first step the clone's
  `signs()[1]` is the other's negated, and at both steps its aligned
  `d_01` (|d_01| = 0.34) and its states `signs[J] · c_J` agree with the
  other's within 1.5e-13 and 3.4e-13 (bar 1e-6).
- **Unasked products are absent**: an energies-only call with a carried
  point, an overlap-only call and a call for state 1's gradient (asked
  twice) return only what they asked, and the count shows no other kernel
  ran.
- **Refusals** are their named variants with no PySCF call; a CASSCF capped
  at one macro iteration is `NotConverged`; the carried bytes read back to
  the bit and refuse a truncated or overlong input.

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

The table predates the polish (Settings), which adds 0.1 to 0.2 s a call.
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

After the polish (#5261, "Settings"), the ignored test again: asymmetry
7.28e-6, six `ω²` at most 7.1e-10 in magnitude, the other twelve 1.63e-5
to 2.44e-4, in 97.7 s (release, 2 threads, a sibling's build beside it).

**Wall time** of the ethylene Hessian, 37 calls at 2 PySCF threads on the
4-core container while a sibling agent's build and PySCF ran beside it: the
binary 130.7 s (load average 6.3 to 8.3), the ignored test 151.4 s (load
average about 8). About 3.5 to 4 s a call under that load, against the
probe's 2 s; an idle machine should take about 75 s.

The binary's `ω` for the record, cm⁻¹: 887, 1264, 1343, 1441, 1473, 1606,
1775, 2684, 3321, 3341, 3399, 3425 (SA-CASSCF(2,2), no scaling).

## One TBF (`trajectory`, `cargo run --release --locked --bin trajectory`, #5189)

`fb_aims`' `Tbf` on one adiabatic state of ethylene over `SaCasscf`,
stepped by velocity Verlet, each step's CASSCF warm from the last point
(`Settings::carry`), with the step's overlap taken against it and the
states' signs fixed by `Tbf`. No coupling is stored: one TBF on one
surface needs none, so a step is one CASSCF, one gradient kernel and one
overlap.

- `trajectory::momentum(masses, kinetic, seed)`: `P_k = √m_k u_k`, `u_k`
  uniform in `[−1, 1]` (ChaCha8, seeded), the centre of mass's momentum
  removed, scaled to `kinetic` hartree. The angular momentum is left: a
  rotation conserves the energy as well.
- `begin` (a cold call, from the RHF) and `advance` (one step) return a
  `Record`: the potential, kinetic and total energy, the CASSCF's macro
  iterations (`SaCasscf::iterations`, the last call's, since the trait's
  `Point` does not carry them), the wall time and the overlap's diagonal.
- **The binary**: `--state` (1), `--dt` (10 a.u.), `--steps` (20),
  `--kinetic` (0.01 hartree), `--seed` (5189), `--threads` (2),
  `--geometry <file>` (18 numbers, bohr, `ethylene::geometry()`'s atom
  order; `hessian::ethylene_s0()` without it) and `--width S=α` (an
  element's width over `fb_aims::initial::Widths`' table, H 4.7 and C 22.7
  bohr⁻²; the widths do not enter one TBF's motion). Masses are
  `hessian::masses`. A line per step, then the run's drift, largest
  excursion, iterations (and one cold call at the last geometry, for its
  count), smallest overlap diagonal and seconds per step.

**The test** (`tests::one_tbf::energy_is_conserved_on_s1_of_ethylene`, in
the default run): from `ethylene_s0()` with the seeded 0.01 hartree on S1,
12 steps of 10 a.u. and 24 of 5 a.u. from one cold start, 37 calls. The
bar is velocity Verlet's leading-order excursion, `2 Δt² max|H₂|` with
`|H₂| ≤ |vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24` (as in `fb_aims`' own
trajectory tests), the curvature along the path from the largest force
change per step, `v̄ · Δ∇E / Δt` with `v̄` the step's mean velocity, so no
extra call. The excursion must be within it (and at least 1e-3 of it, so
the bar is not vacuous), the Δt = 5 excursion over the same 120 a.u.
smaller by 3 to 5 (`dt²`: 4), and every step's overlap diagonal above 0.9
(a smaller one fails naming the step, the state and Δt).

Checked (2026-12-23), debug, `OMP_NUM_THREADS=2`, 2 PySCF threads, this
container's `nproc` 2, load average about 1: the excursion at Δt = 10 is
4.31e-6 hartree against the estimate 4.03e-5 (0.107 of it); at Δt = 5,
1.10e-6 (estimate 1.04e-5); ratio 3.91. Smallest overlap diagonal
0.99835. Cold start 4 macro iterations; warm mean 5.08 (Δt = 10) and
5.00 (Δt = 5). 82.6 s alone; the crate's whole `cargo test --locked`,
debug, 12 pass and 1 ignored (`ethylene_s0_hessian`) in 271 s.

**The longer run, by hand** (release, `OMP_NUM_THREADS=2`, `--threads
2`, load average 1.3 to 2.0, the container's `nproc` 2), seed 5189,
0.01 hartree from `ethylene_s0()`, Δt = 10:

| | S1, `--steps 200` | S0, `--state 0 --steps 200` |
|---|---|---|
| Steps taken | 20 (200 a.u.); step 21's CASSCF hit its cap, `NotConverged` | 200 (2000 a.u.) |
| Drift (last − first total) | −2.76e-5 hartree | 4.75e-6 hartree |
| Largest excursion | 2.76e-5 | 2.69e-5 |
| Macro iterations, cold | 4 at the start | 4 at the start, 6 at the last geometry |
| Macro iterations, warm mean | 7.85 (5 to step 11, then 6, …, 22, 28) | 4.93 |
| Seconds per step | 2.24 | 2.26 (455 s in all) |
| Smallest overlap diagonal | 0.99788 | 0.99901 |

On S1 the ππ* state falls steeply from the planar S0 minimum (toward
the twist the ππ* state is known to take; the geometry was not
analysed here), its potential 0.046 hartree down in 200 a.u. (the kinetic energy from 0.010 to 0.056),
and the CASSCF's iterations climb from step 12 until step 21's is capped
at 100 macro iterations: a single adiabatic TBF on S1 from planarity
leaves the region this backend converges in within about 5 fs. The
gated test's 120 a.u. stay inside it (5 or 6 iterations). On S0 the
excursion is bounded, oscillating with the motion, and warm starts take
about the cold count: as the probe found, at a step's displacement the
warm start saves no iterations.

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
cargo run --release --locked --bin trajectory -- --steps 200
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
