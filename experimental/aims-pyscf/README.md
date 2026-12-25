# aims-pyscf — SA-CASSCF energies, gradients, couplings and overlaps from PySCF, in-process

A host-only experiment (milestones 97, 101, 124, 143 and 145): PySCF run inside the
Rust process through PyO3, with no worker process and no wire format unless a
run asks for several ("Worker processes"). Each
call gives the N state energies of a state-averaged CASSCF (equal weights),
and as asked the gradients of some states, the derivative couplings of ordered
pairs of states, and the state overlap with a carried point; and the
converged orbitals and CI vectors, which start the next call or are carried
to a later one. Plain Rust on crates.io (`pyo3`, `numpy`, `rand`,
`rand_chacha`, and `toml` and `serde` for the `aims` binary's file), with no free-breakfast code, no GPU, no CMake and no
submodule. Atomic units throughout; every random draw is seeded. It depends
on `experimental/aims` by path for its Hessian file (`hessian`, below) and
for the `Electronic` trait it implements (`electronic::SaCasscf`, "The
backend", below).

| Item | What |
|---|---|
| `src/sa_casscf.py` | The PySCF call sequence, one stateless function, `include_str!`ed and loaded with `PyModule::from_code`. It makes no decision: every setting arrives from Rust |
| `Pyscf` | The embedded interpreter with its own copy of the module loaded (`Pyscf::new`); `evaluate(problem, settings, geometry, want, start) -> Point`; `between(problem, frame, a, b) -> Overlap`, two converged points' ("Orbitals that follow the nuclei"); `calls() -> Calls` |
| `Problem` | Symbols, basis name, `charge`, `ncas`, `nelecas`, `two_s` (held by PySCF's spin penalty, `fix_spin_`, and checked at every call), `nstates` |
| `Settings` | Every solver setting, the orbital `Carry`, the `Frame` of the couplings and overlaps ("Orbitals that follow the nuclei") and PySCF's own thread count (`lib.num_threads`), which numpy's and scipy's BLAS do not follow: theirs is `OMP_NUM_THREADS` ("Worker processes"). `Default` is the set below |
| `Want` | What a call computes beyond the energies: `gradients` (states; one kernel per distinct state), `couplings` (ordered pairs `(I, J)`), `overlap` (a carried `Converged`) |
| `Overlap` | `states`, `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`, `core_active`, the largest core–active MO overlap element, and `singular`, its singular values |
| `Point`, `Converged`, `Matrix` | Energies, `(state, gradient)` per wanted state, macro iterations and wall time; the converged MOs (AO × MO) and one CI vector per state, row-major `Vec<f64>` with shapes, owned on the Rust side |
| `Calls` | The PySCF calls a `Pyscf`'s module has made, by kind: CASSCF solves, gradient kernels, coupling kernels, overlaps (the module's `CALLS`, its one state, which no call reads) |
| `Error` | `Python` (the traceback), `NotConverged`, `Input` |
| `electronic::SaCasscf` | `fb_aims::electronic::Electronic` and `Persist` over `evaluate` ("The backend"), and `Overlaps` over `between` |
| `pool` | `Pool`, the same backend over `k` worker processes; `Backend`, which of the two a run holds; `serve`, the worker's side; `share`, the threads divided ("Worker processes") |
| `src/bin/follow.rs` | Raw, followed and polar state overlaps as two Gaussians part, and with `rotation` as the molecule turns and twists ("Orbitals that follow the nuclei") |
| `ethylene` | The probe's and the tests' molecule: SA-2-CASSCF(2,2)/6-31G*, D2h geometry, seeded displacements |
| `src/bin/probe.rs` | The timings below: `cargo run --release --locked --bin probe [threads]` |
| `trajectory` | One TBF on one state over `SaCasscf`: `momentum` (the seeded start), `begin`, `advance`, each giving a `Record` ("One TBF") |
| `src/bin/trajectory.rs` | One TBF on ethylene, a line per step ("One TBF"), or with `--system` on a config file's molecule ("A second molecule") |
| `Pyscf::pi_share` | How far a point's active orbitals are the π ones of given atoms ("A second molecule") |
| `spawning` | `fb_aims::run` over `SaCasscf`: `settings` (in a mode, along a direction, `mode` and `direction` reading them by name; `elements` reading the elements), `basis` (one TBF, screened; `Elements::Quadrature` refused, `Error::Quadrature`) and `beside_seam`, the start ("Spawning on ethylene") |
| `ethylene::pyramidalised` | The twisted and pyramidalised geometry the start is beside |
| `src/bin/spawn.rs` | The spawning run, into a directory: populations and TBFs per point, checkpoints ("Spawning on ethylene"), or with `--system` on a config file's molecule ("A second molecule") |
| `spawning::{frame, propagator, own_elements, curvature, refuse_by}` | The settings mode `"crude"` brings, each read by name and refused by name where it does not apply ("Mode `Crude`") |
| `spawning::members` | A swarm about the packet, for `spawn --swarm` ("Mode `Crude`") |
| `spawning::refine` | A step refinement checked, for `[dynamics.refine]` and `spawn --refine-*` ("Step refinement") |
| `config` | The `aims` binary's TOML file, `Config` (`parse`, `load`, `start`: sample `index` from the Hessian file), and `run`, one sample over `SaCasscf`, started or resumed ("The `aims` binary") |
| `ensemble` | `average`: an ensemble's populations per point, mean and standard error ("The `aims` binary") |
| `analysis` | `report`: internal coordinates by state, the spawns' places and the lifetime, from the output files ("Analysis") |
| `spectrum` | `Pyscf::dipoles`, `dipoles_following` and `transition_dipoles` ("The dipole matrices"), `vertical` (a geometry's excitation energies and oscillator strengths), `band` and `report` ("Spectrum") |
| `src/bin/diabats.rs` | How fast the Boys diabats turn along a TBF beside the seam, against `d · v` and the step overlap ("Boys diabats along a passage") |
| `geometry`, `minimum` | The geometry file, and one state's stationary point by geomeTRIC ("A minimum and its Hessian for any `[system]`") |
| `src/bin/aims.rs`, `examples/` | `aims run`, `aims ensemble`, `aims average`, `aims analyze`, `aims spectrum`, `aims minimum`, `aims hessian`; the ethylene config and its S0 Hessian ("The `aims` binary"), and ethylene under a pulse ("Under a light pulse") |

Calls are made one at a time: `evaluate` holds a process-wide mutex across
the PySCF call, since PySCF releases the GIL inside its C code. Nothing wraps
a call in rayon. Several at once take several processes ("Worker processes").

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
most, the cold RHF at 1e-12, one PySCF thread. Why each is tighter than PySCF's:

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
- **The polish's exact steps** (#5190): beside the twisted-pyramidalised
  intersection the joint Hessian's least nonzero eigenvalue is about 2e-3
  (two more, the state rotations the average leaves free, are zero to
  1e-14), and the preconditioned GMRES stalls there: at the start of
  "Spawning on ethylene" a step took |g| from 3e-9 to 7.7e-9, and the
  first point was `NotConverged`, differently from run to run (PySCF's
  threaded sums). Once a step fails to divide |g| by 10, every later step
  of that call builds the Hessian from n products (n = 265, about 1.1 s)
  and solves it by least squares, its zero modes cut at 1e-10 of the
  largest: one such step took 3.8e-7 to 1.3e-12 (prototype). The
  tolerance is unchanged, and a call whose GMRES steps converge, as at
  every point the tests before #5190 take, never builds it.
- **A GMRES step that raises |g| is undone** (#5598): the exact steps
  start from the point before it. Beside the seam the joint Hessian is
  indefinite (eigenvalues −3.9e-2 and 1.4e-3 beside the two zero modes),
  and a GMRES step took |g| from about 1e-6 to as much as 1.5e-4. From
  there each exact step halved |g|, or grew it: at the back-propagation
  of "Spawning on ethylene"'s t = 40 child, 3.3e-7 went to 6.6e-6 and
  then, exactly, to 4.4e-4, 2.2e-4 and 2.4e-6, past `polish_max_cycle`,
  and the cold retry could fail the same way, run to run. From the point
  before the step one or two exact steps reach 8e-11 to 3e-13. The test
  `polish_beside_the_seam` takes the state one of 85 kernel runs at that
  call left (4.4e-7, then 1.1e-4, and exactly 6.4e-5, 2.0e-4 and 9.9e-5
  before the fix; 2.7e-11 in one exact step after it). The cap and the
  tolerance are unchanged.
- **The orbital step cap is held once the energy has settled**
  (`_hold_step_cap`, #6214). PySCF's `max_stepsize_scheduler` multiplies
  its cap on an orbital step by 0.3 after every macro iteration whose
  energy did not fall by more than `conv_tol`, against a rise. Where the
  averaged energy is soft, the energy settles to `conv_tol` long before
  the gradient reaches `conv_tol_grad`, and the cap then shrinks under
  the step still to take: the CASSCF stands still to its iteration cap
  ("Sample 8's stall"). A change within `conv_tol` now leaves the cap
  where it is; a larger rise shrinks it as before. No tolerance and no
  iteration cap changed.
- **The spin penalty is 1 hartree per unit of `⟨S²⟩`** (`SPIN_SHIFT`, #7075), so a
  triplet is lifted by 2 hartree. The CI solver keeps the lowest N of the
  penalised H, and a triplet stays out only while it is lifted past the highest
  singlet asked for. In ethylene's (2, 2) space it lies under the third singlet by
  0.40 hartree at the planar minimum and at the ensemble's sample 9, 0.48 with the
  C=C bond at 0.85 of its length, 0.31 with it at 1.6 or with a CH2 turned by 30°,
  and 0.14 at 90°. PySCF's default penalty, 0.2, lifts it by 0.40: at sample 9 SA-3
  averaged the triplet in, as state 1. The penalty is 0 on the states kept, so
  energies, gradients and couplings do not depend on it.
- **A state of another spin is refused by name at every call** (`state 1 has <S²> =
  2.000000, not 0.0`). Until #7075 only the dipoles checked. No three-state result
  in this README had a triplet: "Boys diabats along a passage" took the dipoles
  of every point, and so did the checks of "The dipole matrices". Two states are
  the safer by the distance of the third singlet to the second, 0.18 hartree at sample
  9, and were singlets there with either penalty, at the same energies to 1e-8.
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

## Orbitals that follow the nuclei (#6226, #6836)

`Settings::frame` says what the state overlap holds fixed between two
geometries, and with it which coupling `Want::couplings` returns: the one that
is that overlap's derivative.

| | `Frame::Space` (the default, everything above) | `Frame::Follow` |
|---|---|---|
| MO overlap | `C_aᵀ S(a, b) C_b`: the orbitals where they are | `C_aᵀ S_a^½ Dᵀ S_b^½ C_b`: each point's orbitals in its own Löwdin-orthonormalised AOs, those taken as one set, their axes turned by `D` |
| Coupling | PySCF's full one (`use_etfs=False`) | PySCF's with translation factors (`use_etfs=True`), plus `Σ_pq γ_pq (Cᵀ(½[S^½, ∂S^½] − S^½(∂w·G)S^½)C)_pq`, one trace of `∂S` and one of `G` (`_frame_term`) |
| `Σ_A d_A`, `Σ_A R_A × d_A` | not zero | zero |

`D` turns every p, d or higher shell by the rotation that best fits a's atoms
onto b's, both centred on their mass, mass-weighted (`_turn`, Horn's quaternion:
a proper rotation, so a planar molecule is not reflected; of a linear one the
smallest turn). `w` is that rotation's vector and `G` its generators over the
shells. Real spherical shells only, as PySCF's default has them.

`experimental/aims/note.md`, "Orbitals that follow the nuclei", derives the
coupling and says what it does in mode `Crude`, the user of this frame: the
same `d` goes in the potential's rows and in `Ṡ`.

- `Pyscf::between(problem, frame, a, b)` is the overlap of two converged
  points in either frame: no CASSCF, no gradient.
- `SaCasscf` implements `fb_aims::electronic::Overlaps` by the followed one.
  **A run that uses it sets `frame: Frame::Follow`**, so that its TBFs store
  the matching coupling; under `Frame::Space` `between` is refused, by name.
- The matrix is returned as it is, not orthogonal. `Overlap::singular` has its
  singular values, and `SaCasscf::last_between` the last call's.

**Neither of PySCF's couplings is the followed overlap's derivative.** Norms
over the 18 coordinates and components along a seeded direction v, 1/bohr, at
the check's two geometries (2026-12-24, the terms split by hand in `numpy`):

| Seed | | full | with translation factors | the orbitals' own turning | the axes' turning | `Frame::Follow` |
|---|---|---:|---:|---:|---:|---:|
| 5182 | norm | 0.333 | 0.120 | 0.031 | 0.072 | 0.096 |
| 5182 | `d·v` | 0.0395 | 0.0137 | −0.0072 | 0.0057 | 0.0122 |
| 5183 | norm | 0.333 | 0.140 | 0.033 | 0.083 | 0.108 |
| 5183 | `d·v` | 0.1143 | 0.0376 | 0.0064 | −0.0283 | 0.0157 |

`Σ_A R_A × d_A` is 0.61 and 0.68 for the full coupling, 0.25 and 0.29 with the
axes left in the laboratory, and under 5e-8 followed.

**Checked (2026-12-24)**, `cargo test --release --locked following_the_nuclei`,
4 tests, 172 s with other work on the 4 cores:

- `d_01·v` against the central difference of `between` (the stencil, h and bar
  of "Checked" below) at seeds 5182 and 5183: errors 1.3e-8 and 3.5e-9 against
  bars of 2.2e-6 and 2.6e-6. The full coupling misses the same difference by
  2.7e-2 and 9.9e-2.
- `between` of a point with itself is the identity within 1e-9, and its
  transpose is the reverse order's within 1e-12.
- Two points turned alike by 137° and solved again keep their overlap within
  2.7e-14 (the bar 1e-9), and one beside itself turned by 20° is the identity
  within 6.0e-14 (the bar 1e-8). With the orbitals' axes left behind it is
  0.18 off.
- The best fit of a planar molecule, one with no symmetry, a linear one and an
  atom, each turned by 0 to 180°: the atoms within 2e-15 bohr, `D S Dᵀ` against
  the turned molecule's `S` in cc-pVTZ within 1e-14, `∂w` against its
  difference within 3e-8. A linear molecule reversed is a half turn.

### Raw, followed and polar, as two Gaussians part

One point at "Spawning on ethylene"'s start, the other moved from it until the
two Gaussians (default widths, one momentum) overlap by `S^χ`; σ are the 2 × 2
overlap's singular values, `O` the followed overlap and `P` its polar factor,
magnitudes. Beside the seam the states mix within 0.1 bohr, so the diagonal of
`O` falls for a reason of theirs; σ does not see it, and is what the frame
changes. `cargo run --release --locked --bin follow [threads]`, 2026-12-24 (1
thread).

Along the start's velocity (torsion and pyramidalisation):

| `S^χ` | distance, bohr | raw σ | followed σ | `O` 00, 01 | `O` 10, 11 | `P` 00, 01 | largest `O − P` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.99 | 0.065 | 0.9991, 0.9989 | 0.9997, 0.9994 | 0.9679, 0.2502 | 0.2501, 0.9676 | 0.9682, 0.2502 | 0.0005 |
| 0.9 | 0.210 | 0.9908, 0.9894 | 0.9971, 0.9946 | 0.6946, 0.7153 | 0.7136, 0.6929 | 0.6966, 0.7174 | 0.0038 |
| 0.7 | 0.386 | 0.9699, 0.9659 | 0.9910, 0.9837 | 0.5514, 0.8235 | 0.8175, 0.5472 | 0.5563, 0.8310 | 0.0135 |
| 0.5 | 0.538 | 0.9438, 0.9369 | 0.9840, 0.9713 | 0.5031, 0.8457 | 0.8350, 0.4963 | 0.5111, 0.8595 | 0.0245 |
| 0.3 | 0.709 | 0.9071, 0.8968 | 0.9747, 0.9553 | 0.4729, 0.8523 | 0.8355, 0.4632 | 0.4850, 0.8745 | 0.0390 |
| 0.1 | 0.981 | 0.8371, 0.8215 | 0.9581, 0.9273 | 0.4450, 0.8484 | 0.8213, 0.4305 | 0.4644, 0.8856 | 0.0643 |
| 0.03 | 1.210 | 0.7710, 0.7508 | 0.9430, 0.9021 | 0.4296, 0.8394 | 0.8030, 0.4110 | 0.4556, 0.8902 | 0.0872 |
| 0.01 | 1.387 | 0.7180, 0.6943 | 0.9309, 0.8819 | 0.4203, 0.8306 | 0.7868, 0.3984 | 0.4516, 0.8922 | 0.1054 |

Along a seeded direction, each coordinate drawn in units of its Gaussian's
width (seed 6228, the one with the smallest σ of 6226 to 6228):

| `S^χ` | distance, bohr | raw σ | followed σ | `O` 00, 01 | `O` 10, 11 | `P` 00, 01 | largest `O − P` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.99 | 0.056 | 0.9958, 0.9957 | 0.9997, 0.9996 | 0.9893, 0.1439 | 0.1439, 0.9893 | 0.9896, 0.1440 | 0.0003 |
| 0.9 | 0.181 | 0.9574, 0.9560 | 0.9970, 0.9962 | 0.9454, 0.3150 | 0.3143, 0.9459 | 0.9489, 0.3157 | 0.0034 |
| 0.7 | 0.333 | 0.8647, 0.8603 | 0.9897, 0.9870 | 0.9093, 0.3861 | 0.3840, 0.9112 | 0.9210, 0.3896 | 0.0117 |
| 0.5 | 0.465 | 0.7572, 0.7494 | 0.9796, 0.9744 | 0.8886, 0.4037 | 0.4000, 0.8924 | 0.9115, 0.4113 | 0.0229 |
| 0.3 | 0.613 | 0.6225, 0.6113 | 0.9638, 0.9549 | 0.8688, 0.4026 | 0.3968, 0.8754 | 0.9091, 0.4166 | 0.0403 |
| 0.1 | 0.847 | 0.4160, 0.4010 | 0.9283, 0.9125 | 0.8346, 0.3790 | 0.3694, 0.8472 | 0.9136, 0.4066 | 0.0790 |
| 0.03 | 1.046 | 0.2731, 0.2575 | 0.8880, 0.8657 | 0.7978, 0.3493 | 0.3367, 0.8162 | 0.9203, 0.3912 | 0.1225 |
| 0.01 | 1.198 | 0.1886, 0.1740 | 0.8503, 0.8232 | 0.7630, 0.3244 | 0.3095, 0.7857 | 0.9255, 0.3788 | 0.1625 |

- **The raw overlap falls with the distance the nuclei have moved**, not with
  the states: at `S^χ` = 0.3 σ is 0.61 to 0.66 along the three seeded
  directions and at 0.01 0.17 to 0.23, where the followed one keeps 0.95 to
  0.99 and 0.82 to 0.95. Along the velocity, which moves mainly the hydrogens,
  it keeps more (0.90 and 0.69).
- **The followed overlap's loss is second order** (`1 − σ` is 0.0001 to 0.0006
  at 0.99, 0.01 to 0.05 at 0.3): what the two states have outside each other's
  pair, the response of the orbitals and the states beyond two.
- **The polar factor differs from it by that loss**: at most 0.04 an element
  for `S^χ` of 0.3 and up, and 0.16 at 0.01, where the pair's elements are
  scaled by 0.01. It is not taken: `O` of two points is a matrix of inner
  products, `S` a Gram matrix but for the turns' loop among three, and `d` is
  its derivative (note.md).

### A rotation, and a torsion

`cargo run --release --locked --bin follow [threads] rotation`, 2026-12-24 (2
threads). "Laboratory axes" is the same command on the followed overlap as it was
before #6836, `C_aᵀ S_a^½ S_b^½ C_b`.

Two points of "One TBF"'s run (S1, dt = 10, seed 5189), at t = 50 and 100,
turned about a seeded axis and solved again cold; the largest element, the
states' signs aside:

| angle | both turned: the change of `O` | the first beside itself turned, `O − 1`: laboratory axes | axes turned |
|---:|---:|---:|---:|
| 1° | 1.6e-12 | 4.9e-4 | 1.0e-12 |
| 5° | 1.7e-12 | 1.2e-2 | 1.1e-12 |
| 20° | 1.6e-12 | 0.18 | 1.1e-12 |
| 137° | 1.6e-12 | 0.99 | 9.9e-13 |

Both turned alike, `O` never changed in either form. A molecule beside its
turned self is the same states, and lost 1 % at 5° with its axes left behind.

Ethylene from planarity, one CH2 turned about C=C, rigid otherwise, each point
warm from the last, beside the planar one; `O`, `P` and σ as above:

| angle | distance, bohr | raw σ | followed σ, laboratory axes | followed σ | `O` 00, 01 | `O` 10, 11 | `P` 00, 01 | largest `O − P` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0° | 0 | 1, 1 | 1, 1 | 1, 1 | 1, 0 | 0, 1 | 1, 0 | 0 |
| 10° | 0.433 | 0.9692, 0.8636 | 0.9854, 0.8826 | 0.9917, 0.8904 | 0.9917, 0 | 0, 0.8904 | 1, 0 | 0.1096 |
| 20° | 0.862 | 0.9015, 0.6998 | 0.9555, 0.7600 | 0.9803, 0.7870 | 0.9803, 0 | 0, 0.7870 | 1, 0 | 0.2130 |
| 30° | 1.285 | 0.8169, 0.5546 | 0.9098, 0.6601 | 0.9647, 0.7137 | 0.9647, 0 | 0, 0.7137 | 1, 0 | 0.2863 |
| 40° | 1.698 | 0.7317, 0.4235 | 0.8488, 0.5677 | 0.9434, 0.6528 | 0.9434, 0 | 0, 0.6528 | 1, 0 | 0.3472 |
| 50° | 2.098 | 0.6537, 0.3101 | 0.7744, 0.4812 | 0.9149, 0.6000 | 0.9149, 0 | 0, 0.6000 | 1, 0 | 0.4000 |
| 60° | 2.483 | 0.5292, 0.2109 | 0.6788, 0.3964 | 0.8744, 0.5414 | 0.8708, 0.0532 | 0.0135, 0.5445 | 0.9996, 0.0280 | 0.4551 |
| 70° | 2.848 | 0.3566, 0.1066 | 0.5640, 0.2847 | 0.8177, 0.4499 | 0.8002, 0.1303 | 0.0146, 0.4621 | 0.9958, 0.0913 | 0.5337 |
| 80° | 3.191 | 0.1792, 0.0327 | 0.4458, 0.1814 | 0.7512, 0.3531 | 0.7020, 0.2328 | 0.0031, 0.3768 | 0.9769, 0.2136 | 0.6001 |
| 90° | 3.511 | 0.0130, 0.0000 | 0.3271, 0.1056 | 0.6723, 0.2702 | 0.5540, 0.3482 | 0.0288, 0.3098 | 0.9165, 0.4000 | 0.6067 |

- **Turning one CH2 by θ turns the best fit by θ/2**, so each carbon's p
  orbital is θ/2 from its label's axis, where in the laboratory one is θ from
  it and the other stays. The S0 overlap at 90° was 0.29 and is 0.55.
- **The two states do not mix up to 50°**, as the twisted molecule's symmetry
  has it (A and B1 of D2). With the
  axes in the laboratory they did, by up to 0.075, for no reason of the states.
  From 60° on they mix in both; the averaged solution having lost that symmetry
  is the likely reason and was not looked into.
- **S1 loses more than S0** (0.71 against 0.96 at 30°), so here the polar factor
  is further from `O` than between two Gaussians: this is a planar state beside
  a twisted one, and no two TBFs that couple are so far apart: `S^χ`
  is 0.17 at 20° and 0.02 at 30°.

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
- **SA-2, not SA-3** (#5190): beside the twisted-pyramidalised crossing S0
  and S1 couple far above `Λ_spawn` (`Λ` 6.4e-3 to 1.19e-2 on the start's
  path), so the third state, which costs a third CI vector and enters no
  coupling here, is not needed.
- **The start is beside the intersection**, not at the S0 minimum: from
  there a TBF on S1 couples to nothing within the 200 a.u. #5189 ran, and
  a run that long with spawning is not affordable in a gated test.
- **The child's momentum along `d̂`** (`Direction::Coupling`): the usual
  AIMS choice, and a refused repeated spawn then costs one call with a
  coupling, not a child's start (a gradient and a coupling).
- **A cold retry past a stalled warm start**, not other settings: the stall
  of #5189 (step 21) is the warm start's (its cold retry converged in 32
  iterations and the warm run went on), and no setting was loosened.
- **Exact Newton steps in the polish once GMRES stalls**, rather than a
  looser `polish_tol`: the stall is the linear solve's, beside a small
  Hessian eigenvalue, and an exact step converges quadratically.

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
  pair, the overlap with the carried point only if `Want::overlap`, and the
  dipole matrices only if `Want::dipoles` ("Under a light pulse").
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
  each float's bits), read back to the bit; the backend's own state is
  its count of cold retries (below), one word.
- **A cold retry** (#5190): a warm call whose CASSCF stops at its cap
  (`NotConverged`) is made once more from the RHF, the overlap still taken
  against the carried point, and counted (`SaCasscf::retries`); if that
  fails too, or its RHF does, the call is `NotConverged`. Measured on #5189's stall
  (`trajectory --steps 26 --threads 4`, S1 from `ethylene_s0()`, seed
  5189, dt = 10): step 21's warm CASSCF hit the 100-iteration cap, its
  cold retry converged in 32 macro iterations (23.8 s for the step), and
  the run went on warm to step 26 (21, 11, 9, 8, 7 iterations), smallest
  overlap diagonal 0.99695, largest excursion 2.76e-5 hartree, one retry.
  No tolerance was loosened: the stall is the warm start's, not the
  point's.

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

## Worker processes (`pool`, `[system] workers`, `spawn --workers`, #6838)

None of a step's evaluations at the TBFs depends on another, nor one centroid's on
another's, and the engine asks
for them in batches (`Electronic::evaluate_batch`; `fb_aims`' README, "In
batches"). `[system] workers = k` spreads them over `k` processes. With 1, the
default, there is no pool: the backend is `SaCasscf` in the run's own process. The
processes, the messages and the hand-out are the engine's, `fb_aims::pool` (its README,
"A batch over worker processes", #6981); `pool` here adds the start message, the frame
and the retries.

- **A worker** is the same binary started as `aims worker` (or `spawn worker`),
  with its own interpreter. It is told the system and the settings once, then
  answers requests on its stdout until its stdin closes; whatever PySCF prints
  goes to stderr. A request is the geometry, the `Want`, the frame and the
  carried point as `Persist`'s bytes; a reply the `Point`, the new carried
  point's bytes and the cold retries the call took. A worker keeps nothing
  between requests that a later one reads, so any of them may take any request.
- **A batch** is handed out in order, the next request to whichever worker is
  done, and each answer takes its request's place. Nothing is handed out after
  an error, and what was answered past the first is dropped. A single
  evaluation and `between` go to the first worker, all being idle.
- **What it cannot speed up**: a spawn's calls, a back-propagation and a lone
  TBF's steps are batches of one, and wait on one worker with its share of the
  threads.
- **Threads**: `--threads T` is the run's, and each worker takes `T / k`. More
  than the machine's cores over the workers and `--jobs`, or fewer threads than
  workers, is refused naming `system.workers` (`--workers` in `spawn`) before
  anything is started. With one worker nothing is refused, as before.
- **A worker that dies**, or whose reply is no message, ends the run: `worker 0
  (pid 4242) died: signal: 9 (SIGKILL)`. A worker that died idle is found at the
  next call. The other workers are killed with the pool, and end by themselves
  if the run is killed, their stdin closing. A worker that never answers but
  lives is waited for, as a call in this process is.
- **A checkpoint** has no word of the workers: either backend resumes the
  other's.

**One worker beside two** (2026-12-25, release): "Spawning on ethylene"'s start
in mode `Crude` by the orthonormal propagator, without `K`, dt = 10 to t = 150.
All three runs make the same four children at the same points, the same 5
refusals, 93 evaluations and 89 overlaps.

| workers × threads | S0 at t = 150 | off one worker's | worst energy, any TBF and point (hartree) | wall (s) | load at start and end |
|---|---|---|---|---|---|
| 1 × 2 | 0.8633871382 | | | 282.2 | 1.5, 1.8 |
| 2 × 1 | 0.8633871369 | 1.3e-9 | 3.9e-11 | 251.2 | 1.8, 1.6 |
| 2 × 2 | 0.8633871355 | 2.7e-9 | 5.2e-11 | 248.0 | 1.6, 3.3 |

The bars are 1e-9 hartree and 1e-6 in S0. **Two workers save 11 to 12 % here**,
on 4 cores with little else running. On the same box shared with a 3-thread job
the same three runs (before #6836) took 290, 332 and 380 s: beside other work two
workers were slower.

The run's own shape bounds the gain: 40 of its 93 evaluations come one at a time
(the spawns', the back-propagation's and the lone TBF's), each at a worker's share
of the threads, and the other 53 in 14 batches of 2 to 5. Two workers take those
in 30 rounds, so the run is 70 calls long instead of 93, a quarter less at best. A
swarm, whose batches are wider from the start, has more to gain; none was timed.
Over an ensemble `--jobs` is the faster use of the cores ("The ensemble again, three
ways").

```bash
cargo run --release --locked --bin spawn -- --time 150 --every 5 --mode crude \
    --propagator orthonormal --out one --workers 1 --threads 2   # and 2 with 2, 2 with 4
```

**The tests** (`tests/pool.rs`, an integration test, since a worker is the
`aims` binary; `cargo test --locked --test pool`):

- `two_workers_make_the_run_of_one`: the same start to t = 50, two workers
  beside this process, one thread each: spawns, refusals, counts and retries
  equal, and at every point every TBF's energies within 1e-9 hartree and the
  populations within 1e-6 (both differ by 0). 145 s and 114 s: one TBF and
  its back-propagation are most of it. A warm start beside its convergence
  bar goes by its last bits, so the retries are equal only where every bit is
  (2026-12-25, #7101; one captured call 25 times, then whole runs): at two
  PySCF threads the call has 25 answers, 0 to 2 of them unconverged; at one it
  has one. And `threads` leaves numpy's and scipy's BLAS at `OMP_NUM_THREADS`,
  which a worker has at its own `threads`: at one PySCF thread two runs under 1
  and two workers' write the same bytes with no retry, and two under 2 the
  same bytes as each other, not as those, with 2 retries. So the test runs
  itself in a process with `OMP_NUM_THREADS=1`.
- `a_batch_s_answers_are_in_their_requests_places`: five geometries to two
  workers, a refusal in the middle, and a checkpoint's frame given to a pool
  already started.
- `a_worker_killed_mid_run_ends_it_by_name`: `aims run` with either of two
  workers killed ends by the error above, 0.05 s and 3.6 s after (the bar 120 s),
  and leaves no worker behind.
- `a_program_that_is_no_worker_is_refused_by_name` and
  `an_oversubscribed_setting_is_refused_by_name`, neither needing PySCF.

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
| `hessian::of_mean(pyscf, problem, settings, geometry, states, h)` | The Hessian of the mean energy of `states`, by the same differences |
| `src/bin/hessian.rs` | Ethylene S0 at `ethylene_s0()`, h = `STEP` = 5e-3 bohr, written to `<out>`; with `--mean-beside-seam`, the two states' mean at `spawning::beside_seam` ("Mode `Crude`") |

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
`aims minimum` finds it again (below); the constant is what the tests and
binaries start from.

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

### A minimum and its Hessian for any `[system]` (`aims minimum`, `aims hessian`, #7074)

```text
aims minimum <config> [--threads N] [--out FILE]   # minimum.start -> system.geometry
aims hessian <config> [--threads N] [--out FILE]   # system.geometry -> sampling.hessian
```

From a molecule in a config file and a rough geometry to the Hessian its samples
are drawn from, both for the state `[minimum] state` of the average (0, the ground
state). `--threads` is 2 by default; `--out` writes elsewhere. Either overwrites its
file. The `hessian` binary is the same code at ethylene's fixed geometry, and has
`--mean-beside-seam` beside it.

**The geometry file** (`geometry`): a `<symbol> <x> <y> <z>` line per atom, bohr,
`#` a comment, the atoms `system.atoms` in their order.

**`aims minimum`** (`minimum::of_state`) is PySCF's geomeTRIC driver over
`Pyscf::evaluate`'s gradient, the call a run makes: cold first, each later one from
the last, a stalled one again cold. It ends when all five of geomeTRIC's criteria
hold, each its default over a thousand (`minimum::Tolerance`: 1e-9 hartree, 3e-7 and
4.5e-7 hartree/bohr, rms and largest over the atoms, 1.2e-6 and 1.8e-6 Å). The end is
then computed from the RHF, as `aims hessian` and every sample will be, and a
gradient over the bar there is an error: the calls had followed another CASSCF
solution. 100 geometries without an end is an error too.

**`aims hessian`** (`hessian::of_state`) is the 1 + 6N gradient calls above at h =
5e-3 bohr, in one process whatever `workers` says. It prints the gradient at the
geometry, the asymmetry and all `ω²`, writes the file, and fails if a mode is
imaginary, with the sampler's words: `normal mode 0 has an imaginary frequency: ω² =
…: the geometry is no minimum`. The file is there to be looked at; the sampler
refuses it by the same name. An optimisation keeps a symmetry its start has, so a
start on a saddle's plane or line ends there: move the start off it.

**What goes through**: any atoms PySCF's mass table has, the charge
(`[system] charge`, which every call and every worker now takes) and an even number of
electrons; PySCF refuses an odd one by name. The active orbitals are the RHF's
highest occupied and lowest empty ones, whatever they are. A sample drawn afterwards
needs a width for each element (`[dynamics] widths`), refused by name without one.

**Checked (2026-12-25)**, `tests/minimum.rs`, each command run as the binary, 2 PySCF
threads:

- `the_file_is_refused_before_pyscf_is_missed` (no PySCF needed): with none to be
  found, a wrong charge, key, state, geometry or output path of either command is
  what it reports, by name, and the missing PySCF only once the file has no fault.
- `ethylene_from_a_displaced_start` (`#[ignore]`d: `cargo test --release --locked --test
  minimum -- --ignored --nocapture`, 94 s): `examples/ethylene.toml` from
  `examples/ethylene-start.geometry`, up to 0.15 bohr off a coordinate and off every
  symmetry. 20 gradient calls in 36.6 s to a largest gradient on an atom of 1.5e-7
  hartree/bohr (bar 4.5e-7), then the Hessian in 54.8 s, asymmetry 7.24e-6. Its 18
  `ω²` are `examples/ethylene-s0.hessian`'s within 9.1e-11 hartree², 0.001 cm⁻¹ at
  most. The bar is 7.5e-8: the 1e-5 hartree/bohr² the differences are held to, on
  every entry, and what that moves an eigenvalue of the mass-weighted matrix by.
- `a_cation_s_minimum_and_its_one_mode`, HeH⁺ in SA-2-CASSCF(2,2)/6-31G, about 7 s: 12
  calls to 1.4e-12 hartree/bohr at 1.4658 bohr, one mode, its `ω²` the second
  difference of the energy along the bond over the reduced mass within 3.5e-5 of it
  (bar 1e-4).
- `a_saddle_s_imaginary_mode_is_named`: linear H₃⁺ converges in 9 calls, and its Hessian
  is refused by name, by the command and by the sampler.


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

## Spawning on ethylene (`spawning`, `cargo run --release --locked --bin spawn`, #5190)

`fb_aims::run` over `SaCasscf` on ethylene's S0 and S1: mode `Vector`,
`Elements::Centroid`, `Spawning::new(Direction::Coupling)` (`Λ_spawn` =
1e-3, the first child of a coupling region at its maximum, propagated back
to the region's start and the basis rebuilt from there, repeated spawning,
at most 20 TBFs), the evaluation cache on, one TBF on S1 with `c = 1`. The
run's backend-facing parts are `experimental/aims`' (its README,
"Centroids, the screen and the cap"): each centroid carries its own
SA-CASSCF history, a pair with `|S^χ|` under 1e-3 makes no centroid call
(`spawning::basis` sets the screen), and a spawn past 20 TBFs is refused by
name. `Elements::Quadrature` is refused by name, `spawning::Error::Quadrature`,
before any call: one SA-CASSCF a node is not affordable.

**The start** (`spawning::beside_seam`): from the S0 minimum a TBF on S1
reaches no coupling in the 200 a.u. #5189 ran, so the run starts beside
the intersection. SA-2-CASSCF(2,2)/6-31G* at `ethylene::pyramidalised`,
the first CH2 twisted 90° and the second pyramidalised: along the
pyramidalisation at 90° the two states cross near 114° (gap 0.022 eV at
114°, 0.085 at 116°; the molecule keeps its xz mirror plane there and `d`
is odd across it, zero along the pyramidalisation). The start is at 120°
(gap 0.198 eV, `|d|` = 13.6/bohr, S1 falling toward the crossing), and its
momentum is the path's that moves the pyramidalisation at −0.08 and the
twist at +0.02 °/a.u. (toward the crossing, and off the mirror plane along
`d`), less the centre of mass's: kinetic energy 0.0047 hartree. On that
straight path (PySCF directly, cold, every 15 a.u.), `Λ = |d · v|` is
6.4e-3 at t = 0, peaks at 1.19e-2 near t = 45 (pyramidalisation 116.4°,
twist 90.9°, gap 0.147 eV) and is 3.2e-3 at t = 120: above `Λ_spawn`
throughout, so the region starts at t = 0. The widths are
`fb_aims::initial::Widths`', the masses `hessian::masses`'.

**Threads**: 2. At 4 PySCF threads on this 4-core container a call was
slower (the probe's cold call at x0, 2.96 s against 2.01).

**The gated test** (`tests::spawning_on_ethylene::a_child_is_spawned_beside_the_seam`,
in the default run), dt = 10 to t = 50. Checked (2026-12-23), debug,
`OMP_NUM_THREADS=2`, in the crate's whole `cargo test --locked` with the
long run below beside it on the 4 cores:

- The first child: made at t = 40 (its parent's `Λ` maximum, seen at
  t = 50), on S0, energy error −7.1e-14 hartree (bar 1e-8), propagated
  back 4 steps to t = 0, excursion 2.213e-4 against its Verlet estimate
  4.553e-4 (0.49 of it). A repeated child at t = 10, energy error
  −6.7e-13; 2 refusals, 4 repeated spawns refused as overlapped, no pair
  screened (the three TBFs stay within `|S^χ|` ≥ 1e-3 by t = 50).
- The norm 1.000234, its drift 2.67e-4 against the bound 0.313.
- Populations at t = 50: S0 0.7332, S1 0.2670 (of the norm; their sum is
  the norm within 1e-12 of it).
- 54 evaluations (39 asked for a coupling), none twice: every call is a
  distinct geometry, request and carried point across the rebuild from
  t = 0, and `Counted` counts each. One warm start stalled and was
  retried cold (in the run alone, none: PySCF's threaded sums differ from
  run to run, and the stall with them).
- 383 s in the suite, beside the long run; alone (`cargo test --locked
  a_child_is_spawned`), 188.6 s, the same spawns, the energy errors
  −1.7e-13 and −7.1e-13, the populations equal to 1e-9.

The crate's `cargo test --locked`: 13 pass, 1 ignored
(`ethylene_s0_hessian`), 530 s, debug, with the long run beside it.

**The longer run, by hand** (not gated): `spawn --time 150 --every 5`,
release, `OMP_NUM_THREADS=2`, 2 PySCF threads, the crate's test suite
beside it for most of its 610 s. Per point the norm, each state's
population over it (`populations.txt`) and the TBF count (`tbfs.txt`):

| t (a.u.) | S0 | S1 | norm | TBFs |
|---|---|---|---|---|
| 0 | 0.0000 | 1.0000 | 1.000000 | 2 |
| 10 | 0.0001 | 0.9999 | 1.000000 | 3 |
| 20 | 0.0235 | 0.9765 | 0.999993 | 3 |
| 30 | 0.0972 | 0.9028 | 1.000059 | 3 |
| 40 | 0.3766 | 0.6234 | 1.000267 | 3 |
| 50 | 0.7331 | 0.2669 | 1.000234 | 3 |
| 60 | 0.8317 | 0.1683 | 1.000191 | 4 |
| 80 | 0.8755 | 0.1245 | 0.999402 | 4 |
| 100 | 0.8835 | 0.1165 | 0.999117 | 5 |
| 120 | 0.8855 | 0.1145 | 0.999095 | 5 |
| 150 | 0.8862 | 0.1138 | 0.999157 | 5 |

Four children, all on S0: the first at t = 40 joined at t = 0 (4 steps
back, excursion 2.213e-4 against its estimate 4.553e-4), repeated ones
joining at t = 10, 60 and 90; energy errors −8.5e-14 to −5.1e-13. Five
refusals (one overlapped at t = 40, four frustrated at t = 50 to 80),
7 repeated spawns refused as overlapped, 14 pair-ends screened. The norm's drift 9.05e-4 against its bound 0.417; the
largest centroid `|d|` 44.2/bohr; the smallest eigenvalue of `S` 0.473.
182 evaluations (129 with a coupling), no cold retry; 40.7 s per step on
average (3.4 s an evaluation). The transfer is over by t ≈ 90: the S1
TBF has passed the crossing, `Λ` falls, and the populations change by
under 3e-3 after.

## Mode `Overlap` (`spawn --mode overlap`, `[dynamics] mode`, #5423)

"Spawning on ethylene"'s run in the other coupling mode. The mode and the
child's momentum direction are read by name, `spawning::mode` and
`spawning::direction`: `"vector"` or `"overlap"`, and `"coupling"`,
`"gradient-difference"` or `"momentum"`; any other name is refused naming
the key and the names allowed (`dynamics.mode = "scalar": not one of
"vector", "overlap", "crude"`, `--mode "scalar": …`), by `Config::parse` and by
`spawn`'s flags, before PySCF is started. `spawning::settings(dt, time,
mode, direction)` takes both; `[dynamics] mode` and `direction` (defaults
`"crude"` and `"coupling"`) and
`spawn --mode`, `--direction` set them. Mode `Overlap` along `d` is
allowed: its one coupling evaluation is a spawn's direction call. Along
the gradient difference no call asks for a coupling at all: mode
`Overlap`'s couplings are the step overlaps' `τ̄` (`fb_aims::basis`), and
the child's direction is `∇E_J − ∇E_I` at the spawn point. A coupling
kernel costs about what a gradient does, so this run is the cheaper one.

**The gated test**
(`tests::spawning_on_ethylene::a_child_is_spawned_beside_the_seam_in_mode_overlap`,
in the default run): from `spawning::beside_seam`, dt = 10 to t = 50, mode
`Overlap`, direction `GradientDifference`, the checks of
`a_child_is_spawned_beside_the_seam` (its shared body, `beside_the_seam`),
and `Pyscf::calls` shows no coupling kernel and `Counted` no coupling
evaluation. Checked (2026-12-23), debug, 2 PySCF threads, in the crate's
whole `cargo test --locked` (18 pass, 1 ignored, 694 s):

- One child: made at t = 40, on S0, joined at t = 10 (`τ̄`'s region starts
  a step later than `Λ = |d · v|`'s, which is above `Λ_spawn` from t = 0),
  energy error 0 (the bar 1e-8), propagated back 3 steps, excursion
  1.214e-4 against its Verlet estimate 2.947e-4. One refusal (overlapped
  at t = 40), 5 repeated spawns refused as overlapped, no pair screened.
- The norm 1.000000000000, its drift 1.1e-15 against the bound 0.133.
- Populations at t = 50: S0 0.7378, S1 0.2622 (mode `Vector`'s 0.7332,
  0.2670).
- 27 evaluations, none twice, none with a coupling; PySCF: 27 CASSCF
  solves, 27 gradient kernels, 0 coupling kernels, 18 overlaps (mode
  `Vector`'s, in the same suite: 54 evaluations, 39 coupling kernels).
- 353 s in the suite, beside the rest of it (mode `Vector`'s 614 s there).

**The longer run, by hand** (not gated): `spawn --time 150 --every 5
--threads 2 --mode overlap --direction gradient-difference`, release,
`OMP_NUM_THREADS=2`, alone on the container, 210 s:

| t (a.u.) | S0 | S1 | norm | TBFs |
|---|---|---|---|---|
| 0 | 0.0000 | 1.0000 | 1.000000 | 1 |
| 10 | 0.0000 | 1.0000 | 1.000000 | 2 |
| 20 | 0.0047 | 0.9953 | 1.000000 | 2 |
| 30 | 0.0692 | 0.9308 | 1.000000 | 2 |
| 40 | 0.5092 | 0.4908 | 1.000000 | 2 |
| 50 | 0.7378 | 0.2622 | 1.000000 | 2 |
| 60 | 0.7915 | 0.2085 | 1.000000 | 2 |
| 80 | 0.8152 | 0.1848 | 0.999534 | 3 |
| 100 | 0.8194 | 0.1806 | 0.999017 | 3 |
| 120 | 0.8199 | 0.1801 | 0.998795 | 3 |
| 150 | 0.8199 | 0.1801 | 0.998687 | 3 |

Two children, both on S0: the first at t = 40 joined at t = 10 (3 steps
back, excursion 1.214e-4 against its estimate 2.947e-4), a repeated one
at t = 70; energy errors 0. Four refusals (one overlapped at t = 40, three
frustrated at t = 70 to 90), 10 repeated spawns refused as overlapped, no
pair-end screened. The norm's drift 1.31e-3 against its bound 0.181; the
smallest eigenvalue of `S` 0.491. 73 evaluations, none with a coupling,
no cold retry; 14.0 s per step. Beside mode `Vector`'s table ("Spawning on
ethylene": S0 0.8862 at t = 150, five TBFs, 182 evaluations, 129 with a
coupling, 40.7 s per step with the test suite beside it): the transfer is
over by t ≈ 100 in both, S0 lower by 0.066 here with one child fewer
joining in the crossing and none after t = 70; 0.40 of the evaluations.

**Decisions** (#5423):

- **The names are TOML's kebab case** (`"gradient-difference"`), parsed
  by `spawning::mode` and `spawning::direction`, which `config` (through
  serde's `deserialize_with`) and `spawn`'s flags share, so the two
  refuse an unknown name with one message; `Config` holds
  `fb_aims`' own `Coupling` and `Direction`, and no new type is added.
- **A resumed run takes its checkpoint's mode and direction**, as it takes
  its other settings (`fb_aims::run::resume`); the file's and the flags'
  apply to a start.
- **The gated tests share one body**, `beside_the_seam`, which checks what
  both modes owe; each test adds its own: mode `Vector` the lower
  population, mode `Overlap` no coupling kernel.

## The `aims` binary (`config`, `ensemble`, `cargo run --release --locked --bin aims`, #5191)

The driver as a program: one TOML file says what to run, `aims run` runs
one initial condition of it, resumable from its checkpoint, `aims
ensemble` runs many, one process each, and `aims average` averages their
populations.

```text
aims run <config> [--index I] [--threads N] [--resume] [--stop P]
aims ensemble <config> --samples N [--first I] [--jobs K] [--cores C]
aims average <dir>...
aims analyze <config> [<dir>...]     # "Analysis"
aims spectrum <config> --samples N [--first I] [--threads T] [--broadening W]   # "Spectrum"
aims minimum <config> [--threads N] [--out FILE]   # "A minimum and its Hessian for any `[system]`"
aims hessian <config> [--threads N] [--out FILE]   # the same
# run and ensemble also: [--wall S] [--stop-file F] [--norm-step X] [--norm-run X]
#   [--siblings N] [--siblings-overlap X], each over the file's key of its name
```

**The file** (`config::Config`, the example `examples/ethylene.toml`):
seven tables, every key under its table, an unknown key or table refused by
name (serde's `deny_unknown_fields`: ``unknown field `timestep`, expected
one of `initial_state`, `dt`, …``), and every value checked before any
call, naming the key (`dynamics.initial_state = 2: not below system.states
= 2`). Paths are relative to the file's directory. Atomic units.

| Table | Keys |
|---|---|
| `[system]` | `atoms` (symbols, the Hessian file's in its order), `basis`, `ncas`, `nelecas`, `two_s` (0), `states`, `workers` (1; "Worker processes"), `charge` (0), `geometry` (a geometry file, read by `aims hessian` alone) |
| `[minimum]` | optional, read by `aims minimum` and `aims hessian` alone: `start` (a geometry file), `state` (0): "A minimum and its Hessian for any `[system]`" |
| `[dynamics]` | `initial_state`, `dt`, `time`, `mode` (`"vector"`, `"overlap"` or `"crude"`; `"crude"`), `direction` (`"coupling"`, `"gradient-difference"` or `"momentum"`; `"coupling"`), `spawn_threshold` (1e-3), `screen` (`fb_aims::basis::CENTROID_SCREEN`, 1e-3; no effect under `"centres"`), `elements` (`"centroid"` or `"centres"`; `"centroid"`; any but the default refused in mode `"crude"`), `cap` (20), `widths` (bohr⁻² by element, over `fb_aims::initial::Widths`' table) |
| `[dynamics.refine]` | `levels` (3, at least 1), `energy` (1; `inf`, off), `least` (0, at most `levels`), `coupling` (0, none; at most `levels`): `fb_aims::refine::Refine`'s, absent by default (no refinement; "Step refinement") |
| `[dynamics]`, crude | `propagator` (`"midpoint"` or `"orthonormal"`; the mode's, `"orthonormal"` in mode `"crude"`, else `"midpoint"`) and `cut` (`spawning::CUT`, 1e-6; refused with the midpoint) in any mode, `frame` (`"space"` or `"follow"`; the mode's, `"follow"` in mode `"crude"`, which refuses `"space"`), and in mode `"crude"` alone `curvature` (`true`: the sampling Hessian) and `refuse_by` (`"basis"` or `"state"`; `"basis"`): "Mode `Crude`" |
| `[dynamics]`, children and flips | `tested` (`"spawn"`, `"entry"` or `"path"`; `"spawn"`), `parent_floor` (an overlap between 0 and 1; none), `flip` (`"refuse"` or `"follow"`; `"refuse"`): "Where a child is tested, flips and pruning" |
| `[dynamics.prune]` | `population` (between 0 and 1; 1e-3), `time` (a.u., 0 or more; 200): `fb_aims::run::Prune`'s, absent by default (none removed) |
| `[dynamics]`, the norm | `norm_step` (the most it may change by over a step, past which the step is refused; none), `norm_run` (the most it may have drifted by, past which the run fails; none): `fb_aims::run::Settings`', "The norm's bounds and the siblings" |
| `[dynamics.siblings]` | `each_side` (at least 1; 3), `overlap` (between 0 and 1; 0.85): `fb_aims::spawn::Spawning::beside`, absent by default (none), refused without `[field]` and of no effect on its child: the same paragraph |
| `[dynamics]`, selection | `selection` (`"none"`, `"energy"` or `"decoherence"`; `"none"`), `selection_epsilon` (1e-4): `fb_aims::selection`'s, drawn on the sample's stream ("Selection") |
| `[field]` | optional, a light pulse: `polarisation` (x, y, z), `amplitude`, `omega`, `duration`, `centre`, `phase` (0); with it `[dynamics]` takes `potential_threshold` (1e-5): "Under a light pulse" |
| `[sampling]` | `hessian` (an `fb_aims::hessian` file), `seed`, `index` (0; `--index` overrides it), `temperature` (kelvin; 0), `frozen` (the normal modes left at their minimum, from 0 in ascending frequency; none), `window` (`[low, high]`, hartree; absent, every sample is taken) and `strength` (1): "Spectrum" |
| `[output]` | `dir` (sample `i` writes into `dir/sample-<i>`), `every` (a checkpoint every 5 points), `wall` (seconds; none), `stop_file` (a path; none): "A wall-time limit and a stop file" |
| `[analysis]` | optional, read by `aims analyze` alone: `bonds`, `angles`, `dihedrals`, `pyramidalisations` (lists of atom indices from 0), `histogram` (bins; 0, none), `resamples` (1000), `seed` (0): "Analysis" |

**The defaults are mode `"crude"` by the orthonormal propagator** since
2026-12-24 (#6246), on what `fb_aims` measured against a grid (its README, "The
defaults, and what to use"); on ethylene there is no exact answer to choose by.
They were mode `"vector"` by the midpoint, which every table of `aims run` and
`aims ensemble` in this README was made with: `mode = "vector"` in `[dynamics]`
gives them again. A file that sets `elements = "centres"` has to name its mode
now, or is refused. `spawn`'s own defaults are as they were, so its commands
here stand.

**Neither the fourth round (milestone 143) nor the fifth (145) changed one of them**;
`fb_aims`' README, "The defaults, and what to use", says why for `mode`, `propagator`,
`cap`, `tested`, `flip`, `selection`, the norm's bounds and `[dynamics.prune]`. What the
molecules add:

- **`propagator = "orthonormal"`** in mode `"crude"`: the midpoint loses 6.3 % of the
  norm by t = 100 at dt = 10, and this one is the nearer to dt = 2.5 at no
  evaluation more ("The time step").
- **`dt`** has no default, and the example's 10 is not shown to be small enough:
  beside the seam S0 at t = 100 is 0.858 at 10 and 0.868 at 2.5, and has not settled
  between 5 and 2.5 ("The time step"). Under `[field]` it need not resolve the gap,
  which the substeps do ("Under a light pulse").
- **`workers`** stays 1, the tables being split: two save 11 to 12 % of a single run of
  2 to 5 TBFs with the box to itself, and were slower beside other work ("Worker
  processes"); at three states and 10 TBFs two on the same 2 threads halve a step ("What
  a 100 fs sample costs"). Take 2 for a run that stays at its cap. For an ensemble whose
  samples are mostly one TBF use `--jobs`: two jobs took 37 to 40 % less time than two
  workers over the same ten samples ("The ensemble again, three ways"). At the cap
  the two were not compared.
- **`spawn_threshold`** stays 1e-3. At three states take 5e-3, which the budget asks for
  and no table shows to be as good: S1 is 0.003 apart at t = 580 ("What a 100 fs
  sample costs"). The ensemble ran at 5e-3 only and says nothing on the choice.
- **`cap`** stays 20, for the engine's tables. 10 is what a 50 fs ensemble at three
  states can pay, at a step of 26 s for 52; it filled in seven samples of eight,
  from t = 690 at the earliest, and then refused 19 to 223 spawns. What that does to the
  curve is not known: no sample ran at another ("The ethylene ensemble to 50 fs").
- **`[dynamics.prune]`** stays off. By t = 400 nothing could be removed at its default
  `time`; at three states it took 3 TBFs in eight samples to 50 fs, 1.5e-4 of the norm at the
  most ("The ethylene ensemble to 50 fs"). It frees a place under a full cap, so it goes
  with a low one.
- **`[dynamics.siblings]`** makes no child here, whatever it says ("The norm's bounds and
  the siblings").
- **`states` and the active space** are the molecule's and have no default. Two states and
  the RHF's frontier pair served ethylene to t = 400; at three, three samples of eight
  stopped by 50 fs on a change of solution ("The ethylene ensemble to 50 fs"). Of
  methaniminium two states make one S1 at four samples of ten and another at six, so
  look at `trajectory --pi` before an ensemble ("A second molecule").

The run is #5190's (`spawning::settings`): the file's mode (`Crude` by
default), its elements (in the other modes at the centroid by default, "At the
centres"), `Spawning::new` along the file's
direction (`d` by default) at its threshold and cap, one TBF on `initial_state` with `c = 1`. Its start is
`Config::start(index)`: the Hessian's normal modes, sample `index` of
their harmonic Wigner distribution at `temperature`, `frozen` modes at
their minimum (`NormalModes::sample(seed, index)`), the masses the Hessian
file's; a frozen mode past the mode count is refused. A Hessian whose atoms differ from
`system.atoms`, or with a mode of `ω² ≤ 0`, is refused naming the file and
the mode (`sampling.hessian = <file>: normal mode 0 has an imaginary
frequency: ω² = …`). `config::run` runs it over `SaCasscf` into the
sample's directory through `fb_aims::run::start` or `resume`; the
checkpoint, `populations.txt`, `tbfs.txt` and `amplitudes.txt` are
`fb_aims`' ("Checkpoint and restart" in its README), `SaCasscf`'s `Persist` the backend's part.

- **`aims run`**: `--threads` is PySCF's (2 by default), `--stop P` stops
  at point `P` after its checkpoint, `--resume` continues from it. At the
  readout it writes `outcome.txt` (the final populations, norm, drift and
  its bound, TBFs, spawns, refusals, evaluations, cold retries, the
  substeps refused by trigger, `rejected_not_converged`,
  `rejected_overlap`, `rejected_energy`, `rejected_coupling` and
  `rejected_norm`, wall time; and the selections, "Selection").
- **`aims ensemble`**: samples `I .. I + N`, each an `aims run` process,
  `K` at a time with `C / K` PySCF threads and `OMP_NUM_THREADS` each (`C`
  the machine's cores by default), each one's output in its directory's
  `log.txt`. A sample with an `outcome.txt` is skipped and one with a
  checkpoint resumed, so the same command continues a stopped ensemble.
  No thread pool wraps PySCF: a process is the unit. With `workers` above 1
  each run's `C / K` threads are shared among its workers.
- **`aims average`** (`ensemble::average`): per point, the runs that
  reached it, and each state's mean population and standard error
  `s/√n` (`n − 1` in `s`; `NaN` for one run). Where a run prunes, two
  columns more: the mean norm and the mean of what was pruned. A run that stopped early (a
  CASSCF that did not converge) counts until it stopped; runs whose times
  disagree are refused naming the run. A directory with no
  `populations.txt` stands for its `sample-*` directories.

**A wall-time limit and a stop file** (#7077) are `run::Files`' `deadline` and
`stop_file` (`fb_aims`' README, "Checkpoint and restart"): `[output] wall` or `--wall`,
in seconds, and `[output] stop_file` or `--stop-file`; `spawn` has the two flags. A
run stops after the first step that ends past the limit, or once the file is
there, its checkpoint written.

| Exit status of `aims run`, `aims ensemble` and `spawn` | |
|---|---|
| 0 | nothing left to do: at the readout, every sample done or left out by the window, or at `--stop` |
| 3 | stopped by the limit (or, of an ensemble, samples not started for it): the same command goes on, `--resume` for one run |
| 4 | stopped by the stop file: the same, once the file is gone |
| 1 | failed; of an ensemble, only when nothing is left but the samples that failed |

- **The limit is one invocation's**, from the start of its process. `aims ensemble`
  counts it from its own start and gives each sample what is left: samples in
  sequence share the one limit, those at the same time end at the same instant, and
  none is started once it is past. A sample stopped is resumed first by the same
  command, those not started after it.
- **Leave room under a hard limit.** The step in hand at the limit is finished, and a
  sample started just before it still takes its start and one step, so a
  command ends up to that much late: one step of a run with many TBFs, or a child's
  way back, is minutes. Every invocation takes at least one step, so a loop
  ends however short the limit.
- **A failed sample is tried again** by each invocation, from its last checkpoint, as
  before; with others still to go the status is 3, and the summary names it.
- **A resumed run has its own limit and file**, those of its command or file: neither
  is a setting of the run, and no checkpoint holds them.

```bash
# to the end, in pieces under half an hour:
while aims ensemble ethylene.toml --samples 10 --wall 1500; [ $? -eq 3 ]; do :; done
```

**The norm's bounds and the siblings** (#7077) are the engine's settings, each off by
default: `norm_step`, `norm_run` (#7068; its README, "Refused steps retried finer") and
`[dynamics.siblings]`, which is `Spawning::beside` (#6927, #7069; "Children made by a
potential"). A value out of range is refused naming the key. A resumed run takes
its checkpoint's, whatever the file or a flag says.

- **`norm_step`** retakes a step finer under `[dynamics.refine]`, counted by
  `rejected_norm` in `outcome.txt`, and ends the run without it. Under the
  orthonormal propagator, mode `"crude"`'s, both bounds are on what it projects out.
- **`siblings` makes no child with this backend yet.** They stand beside a child made
  by a potential, never beside a field's or a coupling's, and `SaCasscf`'s states have
  no potential between them. The key is read, checked and carried for a backend that
  has one; `aims run` says that it has no effect. Without `[field]`, where there is no
  `potential_threshold` for it to go with, it is refused, by `spawn` always.

**Where a child is tested, flips and pruning** (#6846) are three of the
engine's settings, each off by default, in any mode; `fb_aims`' README has what
they do, "Where a refusal looks", "A state that exchanges whole" and "A TBF that
carries nothing is removed". `spawn` has them as `--tested`, `--parent-floor`,
`--flip`, `--prune-population` and `--prune-time` (either of the last two
prunes). An unknown name or a value out of range is refused naming the key,
before PySCF starts (`dynamics.tested = "maximum": not one of "spawn", "entry",
"path"`). The engine refuses no combination of them with each other or with
another key, so neither does the file. A resumed run takes its checkpoint's.

A run that prunes has a column more in `populations.txt`, what was pruned by
then, after the norm; its header says so, and `aims average` and `aims analyze`
read the columns by it, so that runs with and without can be averaged together,
the second taken as having pruned 0. The populations are over the norm of the
TBFs left, as ever. `outcome.txt` ends with `pruned <norm>`, `removals <n>` and
a line per removal: `removal t <time> kept [<TBFs>] dropped [<TBFs>] norm
<what it fell by>`, by their indices before it.

**The example's Hessian**, `examples/ethylene-s0.hessian`, is the
`hessian` binary's (`cargo run --release --locked --bin hessian --
examples/ethylene-s0.hessian`, 76.3 s at 2 threads; asymmetry 7.28e-6,
the same twelve `ω` as "The Hessian").

**The tests** (`tests::the_aims_binary`, in the default run; the example's
runs in mode `"vector"` but where a test names another):

- `a_resumed_pyscf_run_matches_the_uninterrupted_one`: the example's
  sample 0 to t = 60 (6 steps of 10 a.u., a checkpoint every point), once
  uninterrupted and once stopped at point 3 and resumed with a new
  backend (a new `Pyscf`, the checkpoint's state restored). Every point's TBF classical and
  adiabatic energies within 1e-8 hartree and its populations and norm
  within 1e-6, and the same evaluation count (7). The restored start is
  the stopped run's CASSCF to the bit, but PySCF's threaded sums differ
  from run to run, so each point reconverges to the polish's 1e-10
  gradient: the bars are that, carried through the steps, with orders to
  spare. Checked (2026-12-23), debug, 2 PySCF threads: worst energy
  difference 1.99e-13 hartree, worst population or norm 3.3e-16, 64 s.
  One TBF from the Franck–Condon region spawns nothing in 60 a.u., so the
  populations are 0 and 1 throughout and that half of the bar is weak;
  the energies carry it.
  Since #7077 a third run is cut by a wall-time limit shorter than a step: six
  pieces of one step, each but the last stopped by the limit, the same
  bars and evaluations. Checked (2026-12-25), debug, 2 PySCF threads: 1.56e-13
  hartree and 4.4e-16.
- `average_of_three_model_runs_is_their_mean`: three seeded runs on the
  cone (`fb_aims::model::Cone::STANDARD` behind a `Surrogate`, Wigner
  draws of seeds 5191 to 5193, dt 2 to t = 400) written by
  `fb_aims::run::start`; `ensemble::average` of their directories equals
  the mean of their outcomes' final populations exactly (the files' `{:e}`
  reads back to the bits) and its standard error the one computed in the
  test within 1e-15. A run cut short counts until it stops; a shifted time
  is refused naming the run.
- `a_config_with_an_unknown_key_is_refused_by_name`: a key in a table, a
  table, a negative width and an initial state past the states.
- `a_hessian_with_an_imaginary_mode_is_refused_by_name`: the example's
  Hessian with mode 3 made imaginary (`H − 2ω² M^½ l lᵀ M^½`), refused
  naming the file and mode 0; the example's own samples are fixed by
  their index.
- `tests/limits.rs` (#7077), over the binaries: each new flag refused as its key
  is, by `aims run`, `aims ensemble` and `spawn`; an ensemble under a stop file
  starts nothing and exits with 4; and, over PySCF, two samples of two steps under
  a limit of a second are done by the fourth of the same command (3, 3, 3, 0).
- `tests::where_a_child_is_tested_flips_and_pruning`, 5 tests with no PySCF:
  the settings of a file without the keys, each key's, each refusal, and the
  720 combinations of them with the modes, elements, selections and refinement,
  each run on the cone.

**The ensemble, by hand** (not gated; 2026-12-23): `aims ensemble
examples/ethylene.toml --samples 24 --jobs 2 --cores 4`, in mode `"vector"`,
then the default, release, on this
4-core container, 2 runs at a time with 2 PySCF threads and
`OMP_NUM_THREADS=2` each, the crate's test suite beside it for its first
13 minutes. The README's hour-sized ensemble did not fit this session:
the command was stopped after 32 minutes (the session's limit on a
background command, which killed the runs in flight), and `aims ensemble
… --samples 10` then continued samples 0 to 9 from their checkpoints
(19.5 minutes): about 52 minutes of wall time in all, 10 samples, each
dt = 10 to t = 400 a.u. (40 steps, 9.7 fs) on S1 from the Wigner samples
of the S0 Hessian.

- Samples 0, 1 and 3 to 7: no spawn, one TBF, 171 to 305 s each (about
  4.3 to 7.6 s a step; the slower ones beside the test suite). Four of
  the nine that finished had one warm start retried cold.
- Sample 2: 12 children on S0, the first joining at t = 300, 13 TBFs,
  537 evaluations; S0 2.3e-4 at t = 400. Sample 9: 7 children, the first
  joining at t = 310, 8 TBFs, 293 evaluations, 1031 s after its resume;
  S0 0.411 at t = 400.
- Sample 8 stopped at a back-propagation from t = 380, and its points to
  t = 280 count in the average. That was a stall of PySCF's CASSCF, since
  fixed: "Sample 8's stall".

`aims average examples/ethylene-runs`, every 50 a.u.:

| t (a.u.) | runs | S0 | S1 |
|---|---|---|---|
| 0 to 250 | 10 | 0 | 1 |
| 300 | 9 | 0.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| 350 | 9 | 0.000022 ± 0.000022 | 0.999978 ± 0.000022 |
| 400 | 9 | 0.0457 ± 0.0457 | 0.9543 ± 0.0457 |

**Sample 8's stall** (#6214; 2026-12-24, this container shared with other
work, 2 PySCF threads): on `main` with #5598's fix the sample stopped
where it had, so the cause was not #5598's. Every call was captured as it
was made: the child of t = 380, propagated back from there on S0, was
refused at t = 290, warm and then cold, each after its 100 macro
iterations. What was wrong there is the solver, not the states:

- **One solution, and it is smooth.** The averaged energy's least
  curvature over the joint orbital and CI variables (beside its two zero
  modes, and one negative one that turns S1 toward S0 alone, which breaks
  the two states' orthogonality) falls along the back-propagation:

  | t (a.u.) | 380 | 360 | 340 | 320 | 310 | 300 | 290 |
  |---|---|---|---|---|---|---|---|
  | least curvature | 0.088 | 0.094 | 0.089 | 0.057 | 0.035 | 0.0102 | 0.0075 |
  | macro iterations, warm | 2 | 5 | 5 | 5 | 7 | 28 | refused |

  It stays positive: a minimum. At t = 290 the soft mode mixes the third
  singlet into S1 with an orbital rotation. Orbitals and CI vectors kicked along
  it by ±0.1, ±0.3 and ±0.6 (up to 6.7e-3 hartree up) all returned to the
  same averaged energy within 3e-13 hartree, and the warm and cold
  starts meet (the test below), so no second solution was found to cross
  here. S0 is at −77.93834747 and S1 at
  −77.72295579 hartree, 0.215 apart.
- **The stall.** The soft mode makes |g| fall only 9% a macro iteration.
  The energy's fall passes under `conv_tol` (1e-10) near iteration 29,
  with |g| at 9e-6, and from there PySCF's scheduler cut the step cap by
  0.3 each time: 2e-2 to 3.5e-8 by iteration 40, under the step still to
  take, and |g| stood at 2.4e-6 to the end.
- **Fixed** by holding the cap ("Settings"): the same call converges in
  44 iterations warm and 43 cold, at the existing tolerances.
- **The test**, `sample_8::the_refused_call_converges_warm_and_cold`: the
  captured geometry, warm from the carried geometry's own point and cold,
  with no cold retry and the same energies within 1e-8 hartree. Before
  the fix it fails with `NotConverged { iterations: 101 }`.

**The run now reaches its readout, t = 400**: 16 TBFs from 15 children (8
spawns refused), 615 evaluations, no cold retry, S0 2.4e-4, norm drift
6.1e-5 against its bound 3.7e-3. It ran from the start in pieces under 30
minutes with `every = 1`: to t = 280 on the code before the fix, which no
call to there needed, and from that checkpoint with the fix, 28 and 23
minutes for the last 120 a.u. The table above is the ensemble as it was
run, before the fix.

To rerun it: `aims run examples/ethylene.toml --index 8`, with `mode =
"vector"` and `substeps = 1` in the file, then with `--resume` after a stop.

**The ensemble again, three ways** (#6847; 2026-12-25). Samples 0 to 9 of
`examples/ethylene.toml` as it stands (mode `"crude"`, the orthonormal propagator,
seed 5191, dt = 10 to t = 400), but for `every = 1`, so that a cut loses at most the
step in hand. One release binary, the code of 114832fb, on 4 PySCF threads in all
and two a process. The settings and what would be compared were committed before the
runs. Round 2's row is the ensemble above, in mode `"vector"`:

| row | `--jobs` | `workers` | wall (s) | evaluations | overlaps | spawned | refused or stalled | S0 at t = 400 |
|---|---|---|---|---|---|---|---|---|
| round 2 | 2 | 1 | about 3100 | not kept for all | | 3 | sample 8, a stall since fixed | 0.0457 ± 0.0457 (9 runs) |
| jobs | 2 | 1 | 1294 | 766 | 399 | 3 | none | 0.0540 ± 0.0528 |
| workers | 1 | 2 | 2162 | 766 | 399 | 3 | none | 0.0540 ± 0.0528 |
| pruned | 2 | 1 | 1355 | 766 | 399 | 3 | none | 0.0540 ± 0.0528 |

All 30 runs reached t = 400 and wrote their `outcome.txt`. By sample, the same in
the three rows but for the seconds, which are a sample's own with another beside it
under `--jobs 2`:

| sample | evaluations | overlaps | spawns | children refused | TBFs | S0 at t = 400 | jobs (s) | workers (s) | pruned (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0, 1, 3 to 7, each | 41 | 0 | 0 | 0 | 1 | 0 | 123 to 144 | 125 to 143 | 147 to 162 |
| 2 | 165 | 135 | 6 | 5 | 7 | 0.0054 | 438 | 399 | 498 |
| 8 | 157 | 126 | 8 | 4 | 9 | 0.0062 | 502 | 388 | 507 |
| 9 | 157 | 138 | 7 | 9 | 8 | 0.5288 | 574 | 449 | 548 |

The spawns are the same lines in the three rows, and no sample's S0 differs by more
than 1e-9. No step was refused. Samples 5 and 7 each had one call retried cold in
every row, and sample 9 one in the two rows that cut and resumed it.

- **Jobs, not workers.** The same work took 1.67 times as long by two workers as by
  two jobs, and 1.60 times against the pruned row, which did the jobs row's work
  again: jobs save 37 to 40 %. Seven samples of ten never spawn, and one TBF keeps one
  worker busy, so each takes as long as it does under `--jobs 2`, where a second
  sample runs beside it. On the three that spawn two workers save 9 to 23 % of the
  sample's time, less than the half they would need to break even. They are for a
  single run, or for an ensemble's last one.
- **Pruning changed nothing**: no TBF was removed, and none could be by its
  defaults. The first child joins at t = 300, and a TBF is removed after 200 a.u. of
  carrying nothing. By their populations alone, three children were under 1e-3 for
  as long as 90 a.u. to t = 400, so a shorter `time`, or a longer run, is where it
  could act; neither was run. Its 1355 s beside 1294 is the spread of one timing, 5 %.
- **100 fs of 30 samples, extrapolated, not run**: 11 to 12 hours here by `--jobs 2`
  at the two rows' 13.4 and 14.0 s per femtosecond of a sample (19 hours by two
  workers). That is a floor, since three quarters of these 9.7 fs are one TBF each.
  In the pruned row the last 100 a.u. cost about 25 s per femtosecond of a sample,
  21 hours, and its three spawning samples 67 s over them, 56 hours if every
  sample were like those, before their 7 to 9 TBFs grow toward the cap of 20.

One timing a row. A wall is the sum of its pieces, 1200 s and the rest, each under the
one PySCF lock, the jobs and workers rows' in turn. The cuts threw away 16 s of
a sample in jobs, 0.2 in workers, 30 and 21 in pruned, all within the walls. Other
processes took 0.01 to 0.06 cores on average during a piece, and over half a core in
at most 5 of its 120 ten-second readings.

```bash
cd examples
sed 's/^every = 5 /every = 1 /; s/"ethylene-runs"/"ethylene-runs\/jobs"/' ethylene.toml > jobs.toml
sed 's/^states = 2$/&\nworkers = 2/; s/runs\/jobs/runs\/workers/' jobs.toml > workers.toml
sed 's/^# \[dynamics.prune\]/[dynamics.prune]/; s/runs\/jobs/runs\/pruned/' jobs.toml > pruned.toml
# each again, until every sample is done:
timeout 1200 ../target/release/aims ensemble jobs.toml --samples 10 --jobs 2 --cores 4
timeout 1200 ../target/release/aims ensemble workers.toml --samples 10 --jobs 1 --cores 4
timeout 1200 ../target/release/aims ensemble pruned.toml --samples 10 --jobs 2 --cores 4
../target/release/aims average ethylene-runs/jobs   # and the others
```

Ten femtoseconds is the start of ethylene's S1 dynamics, not its decay:
the transfer is one sample's (sample 9), so the standard error is the
mean itself. A converged population curve needs a longer time and more
samples than this container holds in an hour; the binary is that run's
driver, unchanged.

**Decisions** (#5191):

- **`toml` and `serde`** for the file: one small, standard pair, and
  `deny_unknown_fields` refuses an unknown key with its name and the
  keys allowed, which a hand parser would have to reimplement.
- **One directory per sample**, `output.dir/sample-<i>`, for the
  checkpoint and the output together: `fb_aims::run::Files` keeps them
  in one directory, and the ensemble's samples cannot then collide.
- **The run's form is fixed** (spawning with
  back-propagation and repeated spawns), #5190's; the file sets its
  threshold, screen and cap, since #5423 its mode and direction
  ("Mode `Overlap`"), and since #5425 its elements ("At the centres"). More keys can join as a run needs
  them; an unknown one is refused, so none is silently ignored.
- **Masses from the Hessian file**, the ones its normal modes were
  sampled with; `system.atoms` must equal its symbols.
- **"A sample index past the Hessian's modes' validity"** is read as a
  Hessian with an imaginary mode, the issue's parenthesis: every index of
  a valid Hessian is a valid sample (`NormalModes::sample` takes any
  `u64`), and an invalid one has no valid index.
- **`outcome.txt` marks a finished sample**, so `aims ensemble` is
  idempotent: done samples skipped, stopped ones resumed. Its `wall` is
  the last process's.
- **The average is per point over the runs that reached it**, so a run
  that stopped early (as sample 8 did) still counts until it stopped, and the
  `runs` column says how many entered each point.
- **2 PySCF threads per run, 2 runs at a time** on the 4 cores: "Spawning
  on ethylene" found a call slower at 4 threads than at 2 on this box.

## Analysis (`analysis`, `aims analyze`, `[analysis]`, #6228)

`aims analyze <config> [<dir>...]` reads finished or stopped samples (the
directories `aims average` takes, `output.dir` with none given) and prints
text tables, with no PySCF call. A run needs `amplitudes.txt`; another
version of it, or rows that are not `tbfs.txt`'s, are refused naming the
run.

| Table | A row |
|---|---|
| `# coordinates` | per point and state: `t`, the runs that reached it, the state's weight, and each coordinate's weighted mean and spread at the TBFs' centres; `-` where no TBF is on the state |
| `# norm` | where a run prunes, per point: `t`, the runs, the mean norm, what was pruned, the two together (1 within the runs' drift), and each state's share of the norm, its population not divided by it |
| `# histogram` | with `histogram = n`: per coordinate, point, state and bin, the weight in it. The `n` bins span the coordinate's range over all runs and points; a state's bins sum to its weight |
| `# spawns` | per spawn: the run, the spawn's time and the child's joining time, the indices of parent and child, the direction in states (`1->0`), the point read, the gap `\|E_J − E_I\|` and the coordinates at the parent's centre there |
| `# lifetime` | the delay and the lifetime, each with its error, in a.u. and fs, or why it is refused |

**Coordinates** (`analysis::Coordinate`; bohr and degrees): a bond; an
angle at its second atom, in [0, 180]; a dihedral, in (−180, 180], 0 cis;
and a pyramidalisation `[c, o, a, b]`, the angle of the bond c–o out of the
plane of c, a and b, in [−90, 90], 0 at a planar centre and signed by the
side of `(a − c) × (b − c)`. A dihedral's mean and spread are taken the
short way round, about the direction of `Σ w e^{iφ}`.

**The weights** are the file's Mulliken shares `Re(c_i* (S c)_i) / c†Sc`,
summed as they are: nothing forms an overlap or assumes that `S` is block
diagonal by state. A share can be negative or above 1 where TBFs overlap,
so the mean `m = Σwx/Σw` can lie outside the TBFs' values, and the spread
`√(Σw(x − m)²/Σw)` is the second moment of a signed distribution: a
standard deviation only where no weight is negative. Where the variance is
negative the cell is `refused`, and so is the mean where the state's total
weight is not positive; a line `# refused:` after the table names the
point, the state, the coordinate and the number.

**Spawns** come from `outcome.txt`, which now lists them (`spawn t …
joined … parent … child … state …`), or else from the run's checkpoint
(`fb_aims::run::spawns`), which holds those up to its own point: a line
says so. A spawn within a refined interval is read at the last point
before it, `t_point`; one at a point that was not final when the run
stopped has `-`.

A spawn's parent is an index of the basis its child joined, at the region's
start. Removals since (`outcome.txt`'s, or the checkpoint's by
`fb_aims::run::removals`) are followed to the parent's row at the spawn. States
are the ones `tbfs.txt` has at each point, so a TBF that `flip = "follow"`
relabelled counts on its new state from then on; one relabelled between
`t_point` and the spawn is given the next point's.

**The lifetime** is of `dynamics.initial_state`:
`P(t) = P(0) exp(−max(t − delay, 0)/τ)` fitted by least squares to `aims
average`'s population (every point of equal weight), its errors the
standard deviations of the fits of `resamples` ensembles drawn from the
runs with replacement, by ChaCha8 seeded by `seed`. Refused: a population
fallen by less than 20 % at the last point, one run alone, and a resample
that does not decay.

**Checked** (`cargo test --locked --lib analysis::`, 10 tests, 2026-12-24):

| Check | Bar | Measured |
|---|---|---|
| Each coordinate at hand-built geometries | 1e-12 (bohr, degrees) | within it |
| 200 random geometries, each rotated and moved | 1e-12 (bohr, radians) | 6.0e-15 |
| The cone's state weights against `aims average`, 4 stored runs, one stopped early | 1e-12 | 4.4e-16 |
| A cone run with a removal and a relabelling (`a_run_with_a_removal_and_a_relabelling_is_read_as_it_was`): shares by state against the norm | 2e-12, the table's digits | within it |
| The same: norm + pruned against 1 (1.0e-4 pruned) | the run's drift, 6.3e-14, and the digits | within it |
| 12 synthetic ensembles of known lifetime | 3 reported errors | 2.38 at most |

The errors' calibration, by hand (release, 200 seeded ensembles a row, 200
resamples, each run leaving the state at the delay plus an exponential
draw, followed to t = 4000 a.u.; 68 % and 99.7 % would be a normal
error's):

| Runs | Delay, lifetime | Within 1 error | Within 3 | Mean fit / known |
|---|---|---|---|---|
| 20 | 400, 1500 | 70 % | 95.5 % | 0.975 |
| 40 | 400, 1500 | 74.5 % | 99 % | 0.972 |
| 100 | 400, 1500 | 72.5 % | 99 % | 0.996 |
| 400 | 400, 1500 | 72 % | 99.5 % | 1.005 |
| 40 | 0, 800 | 67 % | 99 % | 0.947 |

So below about 40 runs the reported error is a little small in its tails,
and a lifetime with no delay comes out up to 6 % short.

## Spectrum (`spectrum`, `aims spectrum`, `[sampling] window`, #6230)

**The transition dipole** (`Pyscf::transition_dipoles`):
`μ_IJ = −⟨φ_I|Σ r|φ_J⟩`, a.u., from PySCF's spin-summed transition density
of the point's own CI vectors and the active orbitals' position integrals.
The strengths below read it from `Pyscf::dipoles` ("The dipole matrices").
The core and the nuclei enter only times `⟨φ_I|φ_J⟩ = 0`, so it does not
depend on the origin; it changes sign with either CI vector, its square
does not. A state whose `⟨S²⟩` is not the problem's is refused by name: its
dipole to the others is 0 by spin, and it would pass for a dark state.

**What it is not**: it holds no orbital response. In a field F along k the
fixed field-free pair has the Hamiltonian `[[0, −Fμ], [−Fμ, Δ + Fδ]]` up to
a shift, so its gap `g(F)` gives `μ²` from energies alone, at any F:

    4μ² = [g(F)² + g(−F)² − 2Δ²] / 2F² − ([g(F)² − g(−F)²] / 4FΔ)²

This is the unrelaxed `μ²`, and the check below. The same formula over the
energies of the SA-CASSCF *solved again* in the field is another quantity:
its second order holds the orbitals' response and the mixing with every
other state of the active space, for both states. At the same geometry it
gives −0.50 and −0.49 at F = 4e-3 and 2e-3 along z, where `μ_z²` is 1.026:
it is no square, and no check of one.

**`aims spectrum`** solves samples `I .. I + N` cold at their starting
geometries (one CASSCF each, no gradient) and prints, for each and each
excited state J, `E_J − E_0` and the oscillator strength
`f = ⅔ (E_J − E_0) |μ_0J|²`; with a window, whether it takes the sample.
Then the band, the nuclear-ensemble sum

    S(E) = (1/n) Σ_samples Σ_J f_0J g(E − (E_J − E_0))

with `g` a Gaussian of integral 1 and standard deviation `--broadening`
(hartree; 2e-3, or 0.054 eV, by default; a choice, not a computed width),
on a grid of four points a deviation reaching six past the outermost
lines. Its integral is the samples' mean total strength; the absorption
cross section is `2π²α S(E)` bohr². A sample whose CASSCF does not converge
is left out by name.

**The window** (`Config::choice`): sample `i` is taken if its energy from
the ground state to `dynamics.initial_state` is in `window`, ends included,
and a uniform draw is under `f / strength`. The draw is ChaCha8's by
`seed` on stream `i`, 2⁴⁰ words past the start, where the sample's own
deviates and its selections do not reach. So the choice rests on the seed,
the index and the sample alone, not on how many are tried, and a sample
taken is the one it is without a window. A strength above `strength` in
the window stops the run by name: its share would be cut to 1.
`aims spectrum` marks such a sample `above-sampling.strength`, so its table
is where to choose `strength`: near the largest `f` in the window wastes
the fewest samples.

`aims run` solves the excitation before a start and, if the sample is not
taken, writes `rejected.txt` in its directory and stops; `aims ensemble
--samples N` tries N indices, not N taken ones, counts those rejected and
skips them when run again (delete the directories after changing the window).
`aims average` and `aims analyze` read the runs alone.

**Checked** (`cargo test --locked --lib spectrum::`, 5 tests, 2026-12-24):

| Check | Bar | Measured |
|---|---|---|
| `μ_k²` against the fixed pair's energies at F = 0.05, ethylene twisted 30° (seed 6230) | 1.0e-10, 50 times the energies' rounding `Δ ε\|E\| / F²` | 1.4e-13, 1.7e-13, 6.5e-14 (x, y, z) |
| `μ` with the molecule moved by (10, −7, 3) bohr | 1e-9 | 2.3e-16 |
| `μ²` with a CI vector's sign changed | the same bits | the same |
| The band's integral over the mean strength, less 1 | 2e-9, the Gaussian's tails | 2.7e-11 at most, 3 seeded ensembles |
| The share taken of 4000 made-up samples | 5 standard errors | 1.2 at most (968 taken, 1000 expected) |

A window's choices are the same when made again, singly or together, and
a start is `NormalModes::sample`'s to the bit with a window and without.
By hand, sample 0 of `examples/ethylene.toml` has
`E_1 − E_0` = 0.359518 hartree and f = 0.2453.

## Step refinement (`[dynamics.refine]`, `spawn --refine-*`, #5426)

`fb_aims::refine` (#5420, #5429) over `SaCasscf`: each interval of `dt`
is taken as `2^least` substeps and retaken one level finer from its
restored start when a substep is refused, down to `dt / 2^levels`.
`SaCasscf`'s `NotConverged`, after its one cold retry, is what refuses a
substep for this backend; the retry stays in it, and no setting of the
CASSCF changed.

- **The table**: `[dynamics.refine]` with `levels` (3), `energy` (1;
  `inf` turns the energy trigger off), `least` (0) and `coupling` (0, no
  step of its own in a coupling region), each key's default
  `Refine::default()`'s. Absent, the run is unrefined, as before. An
  unknown key is refused by name (``unknown field `halvings` ``), and so
  are `levels = 0`, `least` or `coupling` past `levels`, and an `energy`
  not positive (`dynamics.refine.levels = 0: no halving allowed, at
  least 1`), by `spawning::refine`, which `spawn`'s `--refine-levels`,
  `--refine-energy`, `--refine-least` and `--refine-coupling` go through
  too (any one of them turns refinement on, the others at their
  defaults). A resumed run takes its checkpoint's refinement.
- **`outcome.txt`** keeps `cold_retries` and gains the substeps refused
  by trigger beside it: `rejected_not_converged`, `rejected_overlap`,
  `rejected_energy`, `rejected_coupling`, and since #7077 `rejected_norm`.
  `spawn` prints the same five.
  A run stopped at the floor writes no `outcome.txt`: `aims run` fails
  with the floor's error, naming the interval, the substep and the
  trigger.

**The tests** (`tests::refinement`):

- `a_refine_table_is_read_and_checked_by_name`: absent, none; an empty
  table, `Refine::default()`; every key read; each refusal above.
- `a_refined_pyscf_run_is_the_finer_grid` (gated): #5420's identity over
  PySCF. The example's sample 0 to t = 60 at dt = 10 with `least = 1`
  against the same sample at dt = 5 unrefined: the two runs evaluate the
  same geometries from the same carried points, so at the 7 shared
  points every TBF's classical and adiabatic energies must agree within
  1e-8 hartree and the populations and norm within 1e-6, the bar of the
  resume test (the polish's 1e-10 gradient carried through the steps),
  with no substep refused, no child and the same evaluations. Checked
  (2026-12-23), debug, 2 PySCF threads: 13 evaluations each, worst energy
  difference 9.95e-14 hartree, worst population or norm 3.3e-16, 88 s for
  both runs alone; in the whole suite after the rebase onto #5429 and
  #5564, 1.99e-13 and 8.9e-16 (436 s beside the other tests).
- `one_tbf_on_s1_from_planarity_refined` (ignored, by hand): (i) below.

**By hand** (not gated; 2026-12-23, this container, 2 PySCF threads, one
PySCF run at a time):

- (i) #5189's TBF, one on S1 from `hessian::ethylene_s0()` with 0.01
  hartree of seed 5189, dt = 10, through `fb_aims::run` with spawning on
  and `Refine::default()`. Unrefined, the lone TBF stopped at step 21
  before the cold retry existed; here, to t = 300, it ran in 111 s with
  no substep refused, one warm start retried cold, no spawn. Run on to t
  = 1000, a coupling region opened near t = 330 and children followed;
  the 28-minute piece reached t = 410 with 9 TBFs and no floor before
  the session's limit stopped it, so its rejections by trigger were not
  printed (they are written only at the readout).
- (ii) The example's sample 8 (#5191's stall at t = 380) from its start
  with `[dynamics.refine]` at its defaults, `aims run`: it stopped in 6.4
  minutes, `the interval from t = 300 refused at its floor, a substep of
  -1.25, by the backend not converged`: a back-propagation's interval
  (the negative substep), refused at its floor `dt / 8` by `SaCasscf`'s
  `NotConverged` after its cold retry. It does **not** pass t = 380; its
  points reach t = 280, as the unrefined run's did. Refinement to
  `dt / 8` does not mend this stall. It was the CASSCF's, not the
  step's, and is fixed since (#6214, "Sample 8's stall"); this refined
  run was not repeated.

**Decisions** (#5426):

- **A `config::Refinement` mirror of `Refine`** for serde, since
  `fb_aims` derives no `Deserialize`; it converts by `From`, and each
  key's default is read from `Refine::default()` rather than restated.
- **`coupling` and `least` at most `levels`**: an interval started past
  the floor would stop at its first refusal; refusing it names the key
  instead.
- **`energy = inf` allowed**: the energy trigger off, as `fb_aims`' own
  tests turn it off; zero, negative and NaN refused.
- **`spawn --refine-*`, one flag a key**, any of them turning refinement
  on: the binary has no file, and the flags read as the table's keys.

## Selection (`[dynamics] selection`, `spawn --selection`, #5431)

`fb_aims`' stochastic selection (`fb_aims::selection`: SSAIMS,
`Selection::Energy`, #5424, and AIMSWISS, `Selection::Decoherence`,
#5428) over `SaCasscf`, in the `aims` binary and the `spawn` binary.
Nothing in `fb_aims` changed for it.

- **The keys**: `[dynamics] selection = "none" | "energy" | "decoherence"`
  (`"none"` by default: the run as before, to the bit) and
  `selection_epsilon` (the `ε` of the coupling `|H_ij − Ē S_ij|` under
  which two TBFs are in different blocks, a.u. of energy;
  `spawning::SELECTION_EPSILON`, 1e-4, by default). An unknown name is
  refused by name (`dynamics.selection = "ssaims": not one of "none",
  "energy", "decoherence"`), and so is a negative or NaN `epsilon`
  (`dynamics.selection_epsilon = -0.0001: not zero or positive`), by
  `spawning::selection` from `Config::parse`, before any PySCF call. A
  resumed run takes its checkpoint's selection.
- **The stream is the sample's**: `Config::selection(index)` seeds the
  draws by `sampling.seed` on stream `index`, the pair the Wigner sample
  is drawn by, so a sample's selections depend on those two alone and
  not on which samples ran before it or beside it (`fb_aims::run::ensemble`
  puts sample k on stream k the same way). `config::run` takes sample
  `index`'s; `Config::settings` sample `sampling.index`'s.
- **`outcome.txt`** gains, after the lines it had, `selections <n>` and
  one line per selection that drew: `selection t <time> kept [<TBFs>]
  dropped [<TBFs>] probability <p_α> separated [<pairs>]` (the TBFs by
  their index before the selection; `separated` the due parent–child
  pairs, empty under `"energy"`). `aims run` prints the selection beside
  the refinement. `spawn --selection <name> [--selection-epsilon E]
  [--seed S]` (seed 5191, the example's, on stream 0) prints each one as
  `selected: …`.
- **`aims average` is unchanged**: `populations.txt` is per state. After
  a selection a run's populations are one branch's, 0-or-1-like where the
  dropped block held the other state; the branching is in the ensemble,
  as the fraction of runs that kept each block, so the mean over selected
  runs estimates the unselected ensemble's population and its standard
  error carries the draws' spread too. One selected run is not compared
  with an unselected run's population.

**The tests** (`tests::selection`, in the default run; no PySCF):

- `a_selection_key_is_read_and_checked_by_name`: absent, none, at every
  index; `"energy"` and `"decoherence"` read, at `SELECTION_EPSILON` or
  the file's, seeded by `sampling.seed` on the sample's stream; an
  unknown name, a negative and a NaN `epsilon` and a misspelt key
  refused naming the key.
- `a_resumed_selected_model_run_is_the_uninterrupted_one`: the harness of
  `average_of_three_model_runs_is_their_mean` (the cone behind a
  `Surrogate`, Wigner draws of seeds 5191 to 5193) given its settings by
  the example with `selection = "energy"`, dt 2 to t = 600: each sample's
  through `Config::selection(k)`, its directory `Config::run_dir(k)`, its
  screen and checkpoint interval the file's. Each run spawns 18 or 19
  times and selects once (t = 492, 550 and 516), and ends with one TBF,
  on S1 (populations 0 and 1). Sample 0, stopped at point 245, the point before its selection,
  and resumed through its checkpoint by a surrogate seeded otherwise,
  equals the uninterrupted run to the bit (spawns, refusals, selections,
  norm drift and bound, amplitudes, every TBF's Gaussian, point and
  carried eigenvectors), and `populations.txt` and `tbfs.txt` are byte
  for byte the same.

**By hand** (not gated; 2026-12-23, this container, release, 2 PySCF
threads, one PySCF run at a time): "Spawning on ethylene"'s run,
`spawn --time 150 --every 5 --threads 2 --selection <name>`, at
`epsilon` 1e-4 and seed 5191.

| | `--selection decoherence` | `--selection energy` | none (today's, "Beside SpawningWithBerry") |
|---|---|---|---|
| Selections | 0 | 0 | |
| TBFs at t = 150 | 5 | 5 | 5 |
| Spawns (t) | 4 (40, 10, 60, 90) | 4 (40, 10, 60, 90) | 4 (40, 10, 60, 90) |
| Evaluations | 182 (129 with a coupling) | 182 (129) | 182 |
| S0 at t = 150 | 0.8862 (0.88617019268) | 0.8862 (0.88617019273) | 0.8862 |
| Norm, drift, bound | 0.999157, 9.05e-4, 0.417 | 0.999157, 9.05e-4, 0.417 | 0.999157, 9.05e-4, 0.417 |
| Cold retries | 0 | 1 | |
| Wall | 474.8 s (31.7 s a step) | 464.7 s (31.0 s a step) | 573 s, beside another run |

Neither selection drew in 150 a.u.: the TBF count against time is the
unselected run's, 2 from t = 0, 3 from t = 10, 4 from t = 60 and 5 from
t = 90, and so are the spawns, the refusals (an overlap at t = 40, four
frustrated at t = 50 to 80) and the evaluations. The two runs' S0 differ
by 5e-11, PySCF's threaded sums carried through the steps (one of them
retried a warm start cold). A selection draws only at a grid point where
no TBF's coupling to any state is in a region and the basis falls into
more than one block at `epsilon`; which of the two held at every point
here was not established (the record lists only the selections that
drew). The four children are made beside the seam, within 90 a.u. of the
start; a longer run, or a larger `epsilon` (fewer edges, so more
blocks), would show where the first draw falls.

**Decisions** (#5431):

- **The keys are strings read by `spawning::selection`**, the way `mode`
  and `direction` are, so the file, `spawn` and the refusals share one
  reader; `Config::selection(index)` builds the `Selection` with the
  sample's seed and stream. It panics only on a value `Config::parse`
  refuses.
- **`selection_epsilon` is 1e-4 by default**: `fb_aims`' own selection
  tests' value; 0 is allowed (every overlapping pair coupled: under
  `"decoherence"` only `τ_D` separates, as `fb_aims`' wide-cut tests run
  it), and so is `inf`.
- **The restart identity is checked over the model**, not PySCF: the
  issue's harness. `config::run` builds `SaCasscf` itself and its start
  is the Hessian's Wigner sample, so the test takes the file's
  settings and directory through `Config` and starts and resumes the run
  by `fb_aims::run::start` and `resume`, as `config::run` does.
- **`spawn`'s draws are seeded by `--seed`, 5191 by default, on stream
  0**: the binary has one run and no sampling table.

## Beside SpawningWithBerry (#5192)

The spawning run of "Spawning on ethylene" set beside the same run in
SpawningWithBerry (`aims-berry` 0.3.1, commit `c4c2ca794e71`, 2026-08-25,
<https://github.com/amiel-paz/SpawningWithBerry>), run with its PySCF
provider in NAC mode. That repository has no licence: it was cloned into
the gitignored `.temp/spawn/reference_repos/SpawningWithBerry` and run
there, its numbers are quoted below, and none of its text or code is in
this tree; the input written for it stays in `.temp/spawn/issue5192/`.
Its own documents say no independent ensemble has been reproduced with
it, so a difference below is reported with its likely source, not taken
as either code's error.

**What was run** (2026-12-23, this 4-core container, PySCF 2.14.0, numpy
2.5.4, scipy 1.18.1, Python 3.13.14 from the repository's `.venv`, rustc
1.97.0; every run at 2 PySCF threads and `OMP_NUM_THREADS=2`):

| | This driver | SpawningWithBerry |
|---|---|---|
| Command | `spawn --time 150 --every 5 --threads 2 --out …` (release, this tree at `d22c74d0d`) | `python -m aims_berry.cli run aims.in` from its `src/` (`PYTHONPATH`), with the `.venv`'s interpreter; nothing installed |
| Start | `spawning::beside_seam` | the same geometry (bohr) and momenta, written out to the bit from `beside_seam`, as a file start |
| Method | SA-2-CASSCF(2,2)/6-31G*, equal weights, RHF start, full coupling (CSF term in) | the same; its ETF default turned off to match |
| CASSCF tolerances | energy 1e-10, orbital gradient 1e-7, CI 1e-12, then the Newton polish to 1e-10 ("Settings") | energy 1e-10 (set; its default is 1e-8), orbital gradient PySCF's default `sqrt(conv_tol)` = 1e-5, CI PySCF's default, no polish |
| Masses, widths | `hessian::masses`; C 22.7, H 4.7 bohr⁻² | the same, given explicitly (its own defaults differ: C 30, H 6) |
| Step | 10 a.u. to t = 150, no step refinement | 10 a.u., the coupling step 10 too, its energy-gate refinement off (`record`) |
| Spawning | Λ = \|d·v\| ≥ 1e-3, the child at the maximum, back-propagated, repeated spawns, at most 20 TBFs, pair screen 1e-3 | its `projected` metric (\|d·v\|) at 1e-3, the child at the maximum, back-propagated, 20 TBFs, pair screen 1e-3 |
| Wall time | 573 s (38.2 s a step; 182 evaluations) | 247 s |

The two long runs went at the same time, each on 2 of the 4 cores. A
third, this driver with `Spawning::repeated` off (a scratch binary over
`fb_aims_pyscf::spawning`, outside the tree), ran alone afterwards: 222 s,
64 evaluations.

**The parent**, TBF 0 on S1, at the same steps. Classical trajectories
do not depend on the amplitudes in either code, so the comparison holds
past the first spawn too:

| t (a.u.) | max \|Δx\| (bohr) | max \|Δp\| (a.u.) | ΔE_S0 (hartree) | ΔE_S1 (hartree) | `Λ` (aims-berry) |
|---|---|---|---|---|---|
| 0 | 0 | 0 | +4.3e-9 | −4.3e-9 | 6.40e-3 |
| 10 | 2.7e-10 | 7.0e-6 | +4.5e-9 | −4.5e-9 | 8.55e-3 |
| 20 | 5.3e-8 | 3.0e-5 | +3.3e-8 | −3.3e-8 | 1.43e-2 |
| 30 | 2.3e-7 | 4.4e-5 | +5.0e-9 | −1.2e-8 | 3.21e-2 |
| 40 | 3.9e-7 | 4.4e-5 | +1.2e-8 | −2.5e-8 | 5.47e-2 |
| 100 | 9.4e-7 | 1.9e-5 | −1.8e-8 | −2.7e-8 | 1.16e-3 |
| 150 | 1.4e-6 | 2.1e-5 | −7.5e-8 | −1.2e-9 | 2.15e-4 |

Δ is this driver less SpawningWithBerry. Until the first spawn (made at
t = 40 in both) the geometries agree within 3.9e-7 bohr, the momenta
within 4.4e-5 a.u. and the state energies within 3.3e-8 hartree; both
classical energies drift by −9.77e-5 hartree over 150 a.u. (within
2.5e-8 of each other). Against the two CASSCF tolerances: at t = 0, the
same geometry, the state energies differ by ±4.3e-9 with opposite signs,
so the averaged energy agrees (it is stationary in the orbitals; the
energy tolerance, 1e-10 in both, bounds it) and each state's energy
carries the reference's orbital-gradient residual at first order: 4.3e-9
is well inside what an orbital gradient of 1e-5 permits, and far outside
this driver's polished 1e-10. The momentum difference after one step,
7.0e-6 a.u. over Δt = 10, is a gradient difference of about 7e-7
hartree/bohr, again of the order a 1e-5 orbital-gradient residual leaves
in an analytic gradient. So the parents differ by the reference's looser
CASSCF, carried through the steps, and by nothing else seen.

**The spawn**: the same in both. The coupling region opens at t = 0 (`Λ`
6.40e-3 above 1e-3) and peaks at t = 40 (`Λ` 5.47e-2), and the one child
of the region is made there on S0 and propagated back to t = 0. This
driver makes it as soon as the maximum is seen (t = 50); SpawningWithBerry
when the region closes (`Λ` under 1e-3 between t = 100 and 110) and then
replays from t = 0. The children's momenta at t = 40, where they are made:

| | This driver | SpawningWithBerry |
|---|---|---|
| \|Δp\| of the kick, child less parent | 1.835534 | 1.835522 |
| cos of the angle between the kicks | 1 − 1.7e-11 | |
| Child kinetic energy (hartree) | 0.0232823 | 0.0232823 (the parent's 0.0207473) |
| Child energy error (hartree) | −1.6e-11 to −3.1e-13 | 0 (as it records) |
| Child against child, max \|Δp\| at t = 10, 40, 150 | 2.7e-5, 3.7e-5, 6.3e-5 | |

The issue expected the momentum rules to differ (a shift along the
coupling against a rescaled parallel component). In this driver's code
(`fb_aims::spawn::adjust`) and in the reference's, the change is the
same: the momentum moved along `d̂`, by the root of the energy condition
nearer zero. The two children agree to the parents' own difference.

**Populations** of S0 (over the norm in this driver; SpawningWithBerry's
norm is 1 to 1e-13 throughout) and the norm:

| t (a.u.) | S0, this driver, one child per region | S0, this driver, repeated spawns | S0, SpawningWithBerry | norm, repeated spawns | TBFs, repeated spawns / SpawningWithBerry |
|---|---|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 0.0000 | 1.000000 | 2 / 1 |
| 10 | 0.0001 | 0.0001 | 0.0001 | 1.000000 | 3 / 2 |
| 20 | 0.0025 | 0.0235 | 0.0025 | 0.999993 | 3 / 2 |
| 30 | 0.0390 | 0.0972 | 0.0390 | 1.000059 | 3 / 2 |
| 40 | 0.3298 | 0.3766 | 0.3297 | 1.000267 | 3 / 2 |
| 50 | 0.7110 | 0.7331 | 0.7104 | 1.000234 | 3 / 2 |
| 60 | 0.8158 | 0.8317 | 0.8149 | 1.000191 | 4 / 2 |
| 80 | 0.8518 | 0.8755 | 0.8505 | 0.999402 | 4 / 2 |
| 100 | 0.8550 | 0.8835 | 0.8535 | 0.999117 | 5 / 2 |
| 120 | 0.8549 | 0.8855 | 0.8533 | 0.999095 | 5 / 2 |
| 150 | 0.8548 | 0.8862 | 0.8531 | 0.999157 | 5 / 2 |

(The TBF counts include the back-propagated child from t = 0; the
reference's readable output lists its child from t = 10, as it commits it.)

- **Repeated spawning is the large difference.** This driver's default
  run adds three more S0 children while the region stays open (at t = 10,
  60 and 90; four refused as frustrated at t = 50 to 80), and they carry
  0.031 more population to S0 by t = 150, 0.886 against 0.853.
  SpawningWithBerry makes one child per region. Its norm stays at 1
  (its Cayley step takes the metric's polar factor); this driver's drifts
  by 9.05e-4 against its bound of 0.417, and with one child per region it
  stays at 1 within 4.4e-16, so that drift comes from the repeated
  children's joins, not from the amplitude step.
- **With one child per region the populations agree within 1.7e-3**
  (largest at t = 110: 0.8551 against 0.8534; 1e-4 at t = 40). That is
  the amplitude step: this driver takes one midpoint exponential of
  `S⁻¹(H − iṠ)` per 10 a.u. step (`fb_aims::basis`), and
  SpawningWithBerry splits each step into 32 to 1024 adaptive Cayley
  substeps; the parents' 4e-5 momentum difference also enters the
  matrix elements. Which of the two is nearer the converged amplitudes
  was not measured here; a run of this driver at a smaller Δt would
  tell.

**Decisions** (#5192):

- **The start is "Spawning on ethylene"'s**, not a Wigner sample of the
  `aims` binary's example: from the Franck–Condon region one TBF spawns
  nothing for hundreds of a.u. ("The `aims` binary"), and the issue asks
  for spawn times, children and populations. The start's geometry and
  momenta were written for the reference from `beside_seam` itself, with
  `hessian::masses`' masses and the widths given explicitly, so the two
  codes start from the same bits.
- **SA-2, as this driver's run**, not the reference's own ethylene SA-3
  example: the issue's same method.
- **The reference's settings that would change the comparison were set
  to this driver's**: no ETF, its energy tolerance at 1e-10, its
  step refinement off. Its orbital-gradient tolerance was left at
  PySCF's default, so the comparison measures the two codes as they
  converge, and the table reports it against both tolerances.
- **A third run with repeated spawning off**, outside the tree, to split
  the population difference between repeated spawning and the amplitude
  step; no file in the tree changed for it.

## What the amplitude step costs (`spawn --substeps`, `[dynamics] substeps`, #5427)

"Beside SpawningWithBerry" left two numbers unexplained: with one child a
region this driver's S0 is up to 1.7e-3 above SpawningWithBerry's, and
with repeated spawns its norm drifts 9.05e-4. `fb_aims`' amplitude
substeps (`Settings::substeps`, #5422; `experimental/aims/README.md`,
"Amplitude substeps") split the amplitude step at a fixed nuclear step,
so the TBFs' paths, spawns and evaluations are the same at every count
and only the amplitude integrator's share moves; a smaller nuclear step
would move the paths too.

What was built: `spawn --substeps n` (at least 1; 1 by default) and
`spawn --no-repeated` (`Spawning::repeated` off, one child a region; a
resumed run takes its checkpoint's of both), and the configuration's
`[dynamics] substeps`, at least 1, 4 by default by the rule below; 0 is
refused naming the key, a value that is not a count by serde naming it,
and a misspelt key as unknown (`tests::the_aims_binary::
a_config_s_substeps_are_at_least_one`). The cone's rows are in
`experimental/aims/measurements.md`, "What the amplitude step costs".

**What was run** (2026-12-23, the 4-core cloud container, PySCF 2.14.0,
2 PySCF threads, `OMP_NUM_THREADS=2`, one PySCF run at a time, each its
own command): `spawn --time 150 --every 5 --threads 2 --no-repeated
--substeps n` and `spawn --time 150 --every 5 --threads 2 --substeps n`
at n = 1, 4, 16 and 64, dt = 10 (release). Every count made the same
spawns, refusals, TBFs and 64 (one child) or 182 (repeated) evaluations;
the wall time did not move with n (194 to 206 s one child, 448 to 474 s
repeated): on ethylene the substeps cost nothing measurable beside the
CASSCF. The n = 1 runs reproduce "Beside SpawningWithBerry"'s columns to
the digits quoted (S0 0.8548 at t = 150, drift 9.049e-4).

**One child a region**, S0 over the norm (the norm is 1 within 6.4e-15 at
every n), beside SpawningWithBerry's column as quoted there:

| t (a.u.) | n = 1 | n = 4 | n = 16 | n = 64 | SpawningWithBerry | n = 1 − n = 64 |
|---|---|---|---|---|---|---|
| 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.0000 | 0 |
| 10 | 0.000116 | 0.000116 | 0.000116 | 0.000116 | 0.0001 | +4.1e-11 |
| 20 | 0.002503 | 0.002503 | 0.002503 | 0.002503 | 0.0025 | +9.9e-9 |
| 30 | 0.038979 | 0.038978 | 0.038978 | 0.038978 | 0.0390 | +7.0e-7 |
| 40 | 0.329778 | 0.329760 | 0.329759 | 0.329759 | 0.3297 | +1.9e-5 |
| 50 | 0.710960 | 0.710902 | 0.710898 | 0.710898 | 0.7104 | +6.2e-5 |
| 60 | 0.815814 | 0.815727 | 0.815722 | 0.815721 | 0.8149 | +9.3e-5 |
| 80 | 0.851805 | 0.851687 | 0.851679 | 0.851679 | 0.8505 | +1.3e-4 |
| 100 | 0.855049 | 0.854919 | 0.854911 | 0.854910 | 0.8535 | +1.4e-4 |
| 110 | 0.855060 | 0.854928 | 0.854920 | 0.854919 | 0.8534 | +1.4e-4 |
| 120 | 0.854946 | 0.854813 | 0.854805 | 0.854804 | 0.8533 | +1.4e-4 |
| 150 | 0.854782 | 0.854649 | 0.854641 | 0.854640 | 0.8531 | +1.4e-4 |

**Repeated spawns**, the norm's drift (`Outcome::norm_drift`, the largest
`|c†Sc − 1|` at a step's end) against its bound, and S0 at t = 150:

| n | drift | bound | S0 at t = 150 |
|---|---|---|---|
| 1 | 9.049e-4 | 0.417 | 0.886170 |
| 4 | 3.253e-4 | 0.376 | 0.885664 |
| 16 | 3.586e-4 | 0.373 | 0.885631 |
| 64 | 3.607e-4 | 0.373 | 0.885629 |

**The verdict.**

- **Of the 1.7e-3, substeps remove 1.4e-4, 8%.** S0 at n = 1 is 1.41e-4
  above n = 64 from t = 100 on, and n = 16 is within 1e-6 of n = 64, so
  the amplitude integrator is converged there. Against SpawningWithBerry
  the converged run is still 1.52e-3 above at t = 110 and 1.54e-3 at
  t = 150 (its column is quoted to 4 digits, so ±5e-5). The amplitude
  step is not most of the difference, as "Beside SpawningWithBerry"
  guessed: what is left is outside the amplitude integrator (the
  parents' looser CASSCF there, its spawn replayed from where the region
  closes against this driver's at the maximum, its Cayley step's own
  pair elements), not measured here.
- **Of the 9.05e-4, substeps remove 5.4e-4, 60%**, all of it by n = 4
  (3.25e-4, then 3.59e-4 and 3.61e-4: within 10% of n = 64, the
  remainder not monotone in n). So "Beside SpawningWithBerry"'s reading,
  that the drift comes from the repeated children's joins and not the
  amplitude step, holds for 40% of it; the 3.6e-4 left is what no count
  reaches: the trapezoid's curvature term
  (`experimental/aims/README.md`, "Amplitude substeps") and the joins
  themselves, which these runs do not separate.
- **The default**: `[dynamics] substeps` is the smallest n of the four
  whose S0 at t = 150 is within 1e-4 of n = 64's on the one-child run. n =
  1 is 1.41e-4 off; n = 4 is 8.7e-6 off. So the default is **4**. The
  example configuration's runs change with it after the first spawn
  (before it one TBF has `S = 1` and every count is the same step); the
  tables of "The `aims` binary" were measured at 1, and `substeps = 1`
  in `[dynamics]`, with `mode = "vector"`, reproduces them. `spawn --substeps` stays 1 by default,
  so the tables of "Spawning on ethylene" and "Beside SpawningWithBerry"
  stay reproducible as written.

## At the centres (`[dynamics] elements`, `spawn --elements`, #5425)

"Spawning on ethylene"'s run with `fb_aims`' `Elements::Centres` (#5421):
each pair element comes from what the two TBFs hold at their own
centres, a same-state pair's `E_I(R_c)` from `½ (E_I(R_i) + E_I(R_j))`
and, in mode `Vector`, a cross-state pair's `d_IJ(R_c)` from
`½ (d_IJ(R_i) + d_IJ(R_j))`, so no pair makes an SA-CASSCF call. The
elements are read by name by `spawning::elements`: `"centroid"` or
`"centres"`. `"quadrature"` is refused (`dynamics.elements =
"quadrature": refused with the SA-CASSCF backend (one CASSCF a node is not
affordable); …`), as `spawning::basis` refuses `Elements::Quadrature`, and
any other name is refused naming the names allowed (`dynamics.elements =
"centre": not one of "centroid", "centres"`, `--elements "centre": …`).
`Config::parse` and `spawn`'s flags refuse both before PySCF is started.
`[dynamics] elements` (default `"centroid"`) and `spawn --elements` set the elements. Under `"centres"` the
`screen` key has no effect: the screen skips a pair's centroid call, and
no pair makes one.

**The gated test**
(`tests::spawning_on_ethylene::a_child_is_spawned_beside_the_seam_at_the_centres`,
in the default run): from `spawning::beside_seam`, dt = 10 to t = 50, mode
`Vector` along `d`, `Elements::Centres`. It checks what
`beside_the_seam` checks in every run, and that `Counted`'s total is
exactly what the record gives for the TBFs and the spawns alone (as
`fb_aims::run`'s `derived`, with no centroid term), so every evaluation
is a TBF's step, a spawn's or a back-propagation's; no pair-end is
screened. Checked (2026-12-23), debug, 2 PySCF threads, alone on the
container, after #5598's polish fix (before it, the back-propagation of
the t = 40 child stalled as `NotConverged` in the polish in 2 of 3 runs,
the centroid run sharing every call up to there):

- The first child: made at t = 40 on S0, joined at t = 0, energy error
  −1.7e-13 (the bar 1e-8), 4 steps back, excursion 2.213e-4 against its
  Verlet estimate 4.553e-4; a repeated child at t = 10, energy error
  −4.8e-13; 2 refusals, 4 repeated spawns refused as overlapped, no pair
  screened.
- The norm 0.999805, its drift 2.85e-4 against the bound 0.315.
- Populations at t = 50: S0 0.7284, S1 0.2714 (the centroid's 0.7332,
  0.2670).
- 38 evaluations, none twice, 28 with a coupling; PySCF: 38 CASSCF solves,
  31 gradient kernels, 28 coupling kernels, 20 overlaps (the centroid run's
  54 evaluations, 39 with a coupling).
- 119.3 s (the centroid run's 188.6 s alone).

**The longer runs, by hand** (not gated): `spawn --time 150 --every 5
--threads 2 --elements centres`, in mode `Vector` along `d` and in mode
`Overlap` along the gradient difference (`--mode overlap --direction
gradient-difference`), release, `OMP_NUM_THREADS=2`, each alone on the
container (2026-12-23):

| t (a.u.) | `Vector` S0 | norm | TBFs | `Overlap` S0 | norm | TBFs |
|---|---|---|---|---|---|---|
| 0 | 0.0000 | 1.000000 | 2 | 0.0000 | 1.000000 | 1 |
| 10 | 0.0000 | 1.000000 | 3 | 0.0000 | 1.000000 | 2 |
| 20 | 0.0222 | 0.999990 | 3 | 0.0047 | 1.000000 | 2 |
| 30 | 0.1002 | 1.000072 | 3 | 0.0692 | 1.000000 | 2 |
| 40 | 0.3807 | 1.000285 | 3 | 0.5092 | 1.000000 | 2 |
| 50 | 0.7285 | 0.999805 | 3 | 0.7378 | 1.000000 | 2 |
| 60 | 0.8242 | 0.999722 | 4 | 0.7915 | 1.000000 | 2 |
| 80 | 0.8639 | 0.999025 | 4 | 0.8152 | 0.999533 | 3 |
| 100 | 0.8709 | 0.998779 | 5 | 0.8194 | 0.999015 | 3 |
| 120 | 0.8731 | 0.998765 | 5 | 0.8199 | 0.998792 | 3 |
| 150 | 0.8740 | 0.998835 | 5 | 0.8199 | 0.998684 | 3 |

Mode `Vector`: the centroid run's four children at the same points (the
first at t = 40 joined at t = 0, 4 steps back, excursion 2.213e-4 against
its estimate 4.553e-4; repeated ones joining at t = 10, 60 and 90),
energy errors −5.8e-13 to 1.1e-13; five refusals (one overlapped at
t = 40, four frustrated at t = 50 to 80), 7 repeated spawns refused as
overlapped, no pair-end screened. The norm's drift 1.24e-3 against its
bound 0.415; the smallest eigenvalue of `S` 0.473. 93 evaluations (83
with a coupling), no cold retry, 331 s, 22.1 s per step. Beside the
centroid run ("Spawning on ethylene": S0 0.8862 at t = 150, 182
evaluations, 129 with a coupling, 40.7 s per step with the test suite
beside it): the spawns are the same, since the TBFs' motion does not
depend on the elements; S0 is lower by 0.012 at t = 150 (0.005 at
t = 50), what the centre average leaves out of the pair elements; 0.51
of the evaluations.

Mode `Overlap`: mode `Overlap`'s couplings are centre-only already, so
only same-state pairs change, and the run is "Mode `Overlap`"'s centroid
run to four digits at every point: the same two children (t = 40 joined
at t = 10, 3 steps back, excursion 1.214e-4 against 2.947e-4; t = 70),
energy errors 0, four refusals, 10 repeated spawns refused as
overlapped, S0 0.8199 at t = 150, the norm's drift 1.32e-3 against 0.181.
64 evaluations (the centroid run's 73: its same-state pair of children
on S0 made a call from t = 70), none with a coupling, 126 s, 8.4 s per
step (the centroid run's 14.0).

**Decisions** (#5425):

- **`spawning::settings` keeps its signature**: the elements are set on
  its result by struct update (`run::Settings { elements, .. }`) in
  `spawn` and the tests, and `Config::settings` takes `dynamics.elements`.
- **`"quadrature"` is a known name refused**, with the backend's reason,
  not an unknown one: `Elements::Quadrature` has a node count the name
  does not give, and `spawning::basis` still refuses it for a caller that
  builds one.
- **The count is the check that no pair called**: `Counted` holds totals,
  not call kinds, so the gated test derives the total from the record's
  TBFs, spawns and refusals, the formula `fb_aims::run`'s tests hold to
  the bit on the models, and asserts equality.

## Mode `Crude` (`[dynamics] mode = "crude"`, `spawn --mode crude`, #6240)

`fb_aims`' `Coupling::Crude` (its README, "The crude elements" and "Runs in
mode `Crude`") over `SaCasscf`: each pair's elements from what the two TBFs
hold at their own centres and the state overlap between them, so no pair
makes an SA-CASSCF call.

**Its settings**, each a key of `[dynamics]` and a flag of `spawn`, refused
naming the key where it does not apply, before PySCF is started:

- `frame`: the mode's elements take the coupling that is the derivative of
  the overlap, which holds in the frame that follows the nuclei ("Orbitals
  that follow the nuclei") and not in space. So the mode sets
  `Frame::Follow` by itself and refuses `frame = "space"`; the other modes
  keep `"space"` and may ask for `"follow"`.
- `elements`: refused at any value but the default; the mode has its own.
- `propagator` and `cut`, of any mode: `"orthonormal"` steps in the
  directions of `S` whose eigenvalue is above `cut`. A swarm is
  projected at the same cut.
- `curvature`: the second-order term common to every state (`note.md`
  section 5 of `fb_aims`). `aims run` takes the sampling Hessian, unless
  `curvature = false`. `spawn` samples from no Hessian, so it has none
  unless `--curvature <file>` names one.
- `refuse_by`: whether a child is refused by its projection onto the span of
  every TBF (`"basis"`) or by its overlap with each TBF on its own state
  (`"state"`, the other modes' rule).

A resumed run takes all of them from its checkpoint, the backend's frame
among them.

**The curvature beside the seam.** `examples/ethylene-s0.hessian` is the
planar minimum's, in Cartesian coordinates: turned with the first CH2 by 90°
it would curve the wrong way, so it is not taken here. `hessian
--mean-beside-seam` differences the gradient of the two states' mean energy
at the start. For a model of two states and one common `K`, that Hessian is
`K` itself: the part `2 Σ_J (E_I − E_J) d_IJ d_IJᵀ` that the states' mixing
gives each surface cancels in the mean. For the S0 minimum's Hessian, which
`aims run` takes, that part is not removed; one evaluation there gives it:
one nonzero eigenvalue, −1.35e-3 hartree/bohr² along `d` (`|d|` = 0.0425/bohr,
gap 0.3753 hartree), where the Hessian has 0.559 along the same direction, so
0.24 % of it. The seam start's Hessian took 381 s; its asymmetry was
6.85e-6 hartree/bohr².

**The gated test**
(`tests::spawning_on_ethylene::a_child_is_spawned_beside_the_seam_in_mode_crude`,
in the default run): dt = 10 to t = 50 along `d`, with the checks of
`beside_the_seam`, no evaluation or overlap made twice, and none away from a
TBF's own centre. Checked (2026-12-24), release, 2 PySCF threads,
beside other work on the 4 cores:

- The first child: made at t = 40 on S0, joined at t = 0, energy error
  −2.4e-13 hartree (the bar 1e-8), 4 steps back, excursion 2.214e-4 against
  its Verlet estimate 4.555e-4; a repeated child at t = 10, energy error
  −6.4e-13; 2 refusals, 4 repeated spawns refused as overlapped.
- The norm 1 within 8.2e-15, by the orthonormal propagator, the mode's default
  (#6246; the bar 1e-12, nothing being projected out). By the midpoint it was
  0.9410, its drift 5.90e-2 against the bound 0.392.
- Populations at t = 50: S0 0.7491, S1 0.2509. With the orbitals' axes left in
  the laboratory (before #6836) S0 was 0.0021 higher, 0.7512, with the same
  children, refusals and calls (0.7392 of the norm by the midpoint). The start
  turns the molecule by 0.009° an a.u., 0.45° in the run, since only one CH2
  twists: that is 1.1 % of `d·v` there (−6.34e-3 with the laboratory's axes,
  −6.27e-3 now).
- 38 evaluations (28 with a coupling), 16 overlaps, none twice; 124 s in release.

`tests::the_aims_binary::a_resumed_crude_run_takes_its_checkpoint_s_settings`
stops a run of the example at point 1 and resumes it by a file that names mode `"vector"` and
none of the other settings: the mode, the frame, the cut and the curvature are the
stopped run's, and the energies, populations and evaluation count the
uninterrupted run's.

**The longer run, by hand** (not gated): "Spawning on ethylene"'s start,
dt = 10 to t = 150, release, `OMP_NUM_THREADS=2`, 2026-12-24. Without `K`
and with it, by the midpoint propagator, and with it by the orthonormal one
at the cut 1e-6. These runs, and the crude rows of the table after them, were
made before #6836, with the orbitals' axes in the laboratory; they have not been
made again:

| t (a.u.) | S0, no `K` | norm | S0, `K` | norm | S0, `K`, orthonormal | norm | TBFs, each |
|---|---|---|---|---|---|---|---|
| 0 | 0.0000 | 1.000000 | 0.0000 | 1.000000 | 0.0000 | 1.000000 | 2 |
| 10 | -0.0019 | 0.999885 | -0.0018 | 0.999873 | -0.0019 | 1.000000 | 3 |
| 20 | 0.0488 | 1.003520 | 0.0488 | 1.003502 | 0.0449 | 1.000000 | 3 |
| 30 | 0.1528 | 1.003753 | 0.1526 | 1.003754 | 0.1512 | 1.000000 | 3 |
| 40 | 0.4080 | 0.966451 | 0.4070 | 0.966533 | 0.4180 | 1.000000 | 3 |
| 50 | 0.7392 | 0.941023 | 0.7380 | 0.941119 | 0.7501 | 1.000000 | 3 |
| 60 | 0.8231 | 0.937874 | 0.8220 | 0.937963 | 0.8313 | 1.000000 | 4 |
| 80 | 0.8461 | 0.937483 | 0.8448 | 0.937572 | 0.8536 | 1.000000 | 4 |
| 100 | 0.8499 | 0.936807 | 0.8475 | 0.936892 | 0.8558 | 1.000000 | 5 |
| 120 | 0.8544 | 0.936343 | 0.8503 | 0.936413 | 0.8583 | 1.000000 | 5 |
| 150 | 0.8580 | 0.935871 | 0.8525 | 0.935929 | 0.8604 | 1.000000 | 5 |

All three make the same four children at the same points as mode `Vector`'s
run (t = 40 joined at 0, then 10, 60 and 90) and meet the same refusals. `K`
lowers S0 by 0.0055 at t = 150, and the orthonormal propagator raises it by
0.0078.

**The midpoint propagator loses 6.4 % of the norm at dt = 10**, nearly all of
it from t = 30 to t = 60, where mode `Vector` loses 0.09 % and mode `Overlap`
0.13 % over the run. That step does not keep the norm where `S` changes
(`fb_aims`' `note.md`, "Propagator"), and in this mode `S` couples the states
and changes most there; "The time step" below follows the loss to dt = 2.5. The
orthonormal propagator is unitary and keeps the norm to 5e-14 here. The
populations are over the norm, so they do not show the loss: a run in this
mode at such a step should take `propagator = "orthonormal"`, which is its
default in `[dynamics]`; `spawn` asks for it by `--propagator`.

Beside the other modes at t = 150 (their sections' runs):

| mode, elements | S0 | norm | TBFs | evaluations | overlaps | s per step |
|---|---|---|---|---|---|---|
| `Vector`, centroid | 0.8862 | 0.999157 | 5 | 182 | 0 | 40.7 |
| `Vector`, centres | 0.8740 | 0.998835 | 5 | 93 | 0 | 22.1 |
| `Overlap`, centroid | 0.8199 | 0.998687 | 3 | 73 | step | 14.0 |
| `Overlap`, centres | 0.8199 | 0.998684 | 3 | 64 | step | 8.4 |
| `Crude` | 0.8580 | 0.935871 | 5 | 93 | 89 | 57.0 |
| `Crude`, `K` | 0.8525 | 0.935929 | 5 | 93 | 89 | 50.0 |
| `Crude`, `K`, orthonormal | 0.8604 | 1.000000 | 5 | 93 | 89 | 54.7 |

The seconds are not comparable: the box was shared, other work holding up to
4 of its 4 cores through every run of this section, 8 to 10 s an evaluation
where the earlier sections had 2 to 4. The evaluations are: mode `Crude` makes mode `Vector`'s at the
centres, and asks for the coupling as often, since every TBF carries its own
`d`. Its overlaps between TBFs come on top.

**Swarms of 3 and 5.** The placement and the settings were fixed before any
of these runs: the packet itself first, then 2 or 4 draws of its Wigner
distribution at scale 0.4 (`spawning::SWARM_SCALE`), seed 6240, the swarm of
5 holding the swarm of 3; the orthonormal propagator at the cut 1e-6. The
packet is a member, so the captured fraction is 1 whatever the draws, and
the others start with no amplitude: they are room to move into. Mode
`Crude` ran with `K` and `refuse_by = "state"`, which takes a swarm nearer the
grid than `"basis"` does on pyrazine's model
(`experimental/aims/measurements.md`, "The engine on pyrazine").

The seed's draws overlap the packet by `|S^χ|` 0.500, 0.491, 0.569 and
0.492, and every direction is above the cut. Mode `Vector` at the centres
accepts a swarm, so there is no refusal to quote; it has no `K`.

| t (a.u.) | S0, `Crude`, 1 | `Crude`, 3 | `Crude`, 5 | centres, 3 | centres, 5 | TBFs of 1, 3, 5 |
|---|---|---|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2, 5, 9 |
| 10 | -0.0019 | -0.0023 | -0.0042 | 0.0000 | 0.0002 | 3, 8, 14 |
| 20 | 0.0449 | 0.0482 | 0.0458 | 0.0198 | 0.0218 | 3, 9, 15 |
| 30 | 0.1512 | 0.1584 | 0.1604 | 0.0861 | 0.0877 | 3, 10, 17 |
| 40 | 0.4180 | 0.4229 | 0.4284 | 0.3207 | 0.2953 | 3, 10, 17 |
| 50 | 0.7501 | 0.7453 | 0.7347 | 0.6105 | 0.5272 | 3, 12, 19 |
| 60 | 0.8313 | 0.8217 | 0.7949 | 0.6955 | 0.5999 | 4, 13, 20 |
| 80 | 0.8536 | 0.8487 | 0.8317 | 0.7562 | 0.6668 | 4, 14, 20 |
| 100 | 0.8558 | 0.8626 | 0.8456 | 0.8058 | 0.7112 | 5, 16, 20 |
| 120 | 0.8583 | 0.8702 | 0.8525 | 0.8238 | 0.7261 | 5, 18, 20 |
| 150 | 0.8604 | 0.8737 | 0.8546 | 0.8288 | 0.7283 | 5, 18, 20 |

| at t = 150 | S0 from 1, 3, 5 TBFs | evaluations | overlaps | s per step |
|---|---|---|---|---|
| `Crude`, `K` | 0.8604, 0.8737, 0.8546 | 93, 330, 467 | 89, 1140, 2218 | 55, 173, 266 |
| `Vector`, centres | 0.8740, 0.8288, 0.7283 | 93, 330, 467 | 0 | 22, 201, 311 |

Both modes make the same children at the same points, 4 from one TBF and 15
from each swarm. Every swarm ends with its norm at 1 to 5e-13. The one TBF at
the centres is that section's run, by the midpoint propagator (norm 0.9988),
and mode `Crude`'s refuses by `"basis"`, whose refusals there `"state"` makes too (below).

**The population does not settle in either mode**, as far as 3 sizes show. In
mode `Crude` S0 goes up by 0.013 and back down by 0.019, a spread of 0.019. In
mode `Vector` at the centres it falls by 0.045 and then by 0.100, with no
sign of levelling. The swarms of 5 are at the cap of 20 TBFs from t = 60 on
and refuse 49 and 48 spawns by it, where the swarms of 3 go on to 18, so the
5 lack late children that the 3 have and the sizes are not one series. There
is no exact result here to say which value is nearer.

**What refused children:** no refusal of the single TBF's points to a TBF on
another state. The one listed as `Overlapped` is 1 to rounding: the child
joined back at the region's start meets itself again at the point it was
made, which both rules refuse. The repeated spawns refused, counted without
their overlaps, are 7, as many as in mode `Vector`'s run, which has the
other rule. So the single TBF was not run again under `"state"`. The swarms'
`Overlapped` refusals (3 from 3 TBFs, 5 from 5) are 1 as well. The other
refusals of the single TBF and of the swarms of 3 are frustrated ones (4 and
12). Whether `"basis"` would refuse a swarm's
first children, as on the models, is not known: those two runs were not
made.

```bash
cargo run --release --locked --bin hessian -- seam-mean.hessian 2 --mean-beside-seam
cargo run --release --locked --bin spawn -- --time 150 --every 5 --mode crude --out crude1
cargo run --release --locked --bin spawn -- --time 150 --every 5 --mode crude \
    --curvature seam-mean.hessian --out crude1-k   # and with --propagator orthonormal --cut 1e-6
cargo run --release --locked --bin spawn -- --time 150 --every 5 --mode crude \
    --curvature seam-mean.hessian --refuse-by state --propagator orthonormal --cut 1e-6 \
    --swarm 3 --seed 6240 --out crude3
cargo run --release --locked --bin spawn -- --time 150 --every 5 --mode vector \
    --elements centres --propagator orthonormal --cut 1e-6 --swarm 3 --seed 6240 --out centres3
```

### The time step (`spawn --dt`, `--substeps`, #6837)

"The longer run"'s start without `K`, to t = 100, at three time steps, by
both propagators, and at 4 amplitude substeps at dt = 10. 2 PySCF threads,
one PySCF run at a time, 2026-12-24 and 25. **All rows but one are of one binary,
built at ca9afc0eb (#6834), before #6836**, with the orbitals' axes in the
laboratory; they have not been made again. The one made after it is under the
tables.

| propagator, dt, substeps | evaluations | overlaps | norm at t = 100 | S0 at t = 50 | S0 at t = 100 | wall, s |
|---|---|---|---|---|---|---|
| midpoint, 10, 1 | 68 | 51 | 0.936807 | 0.7392 | 0.8499 | 997 |
| midpoint, 10, 4 | 68 | 51 | 0.938560 | 0.7364 | 0.8466 | 386 |
| midpoint, 5, 1 | 130 | 96 | 0.990607 | 0.7588 | 0.8569 | 2667 |
| midpoint, 2.5, 1 | 256 | 194 | 0.997383 | 0.7681 | 0.8675 | 879 |
| orthonormal, 10, 1 | 68 | 51 | 1 to 2.3e-14 | 0.7512 | 0.8582 | 994 |
| orthonormal, 10, 4 | 68 | 51 | 1 to 2.1e-14 | 0.7492 | 0.8566 | 222 |
| orthonormal, 5, 1 | 130 | 96 | 1 to 5.8e-14 | 0.7613 | 0.8585 | 524 |
| orthonormal, 2.5, 1 | 256 | 194 | 1 to 1.3e-13 | 0.7688 | 0.8680 | 861 |

The wall times do not compare the rows: other jobs ran beside them, at loads from
1.5 to 13 on the 4 cores. Midpoint at dt = 5
ran in two pieces, the first stopped by its time limit partway through a
step, which the second made again. The evaluations are exact.

The spawns are the propagators' and the substeps' alike; only dt moves them.
Every row has the same four children of the first TBF, all on S0:

| dt | first child, made and joined | the others, made and joined at |
|---|---|---|
| 10 | t = 40, 0 | 10, 60, 90 |
| 5 | t = 40, 0 | 5, 60, 85 |
| 2.5 | t = 40, 0 | 2.5, 57.5, 80 |

The second child joins at the first point after the start, whatever dt is, so
the basis changes with dt and these rows are not one series in it. With
`--no-repeated`, the first child alone, they are (midpoint, 1 substep):

| dt | evaluations | overlaps | norm at t = 100 | S0 at t = 50 | S0 at t = 100 |
|---|---|---|---|---|---|
| 10 | 38 | 11 | 0.946595 | 0.7134 | 0.8074 |
| 5 | 70 | 21 | 0.995208 | 0.7298 | 0.8066 |
| 2.5 | 134 | 41 | 0.999070 | 0.7369 | 0.8089 |

- **The order of the norm's loss is not cleanly measured.** From dt = 10 to 5
  the loss falls 6.7 times (order 2.7) and from 5 to 2.5 3.6 times (1.8); over
  both, order 2.3. With one child it falls 11.1 and 5.2 times (3.5 and 2.4).
  The order falls at each halving toward about 2 and has not settled, so three
  steps from dt = 10 do not give it. The loss itself is
  6.3 %, 0.94 % and 0.26 %.
- **S0 at t = 100 has not settled.** By the midpoint it rises by 0.0070 from
  dt = 10 to 5 and by 0.0106 from 5 to 2.5. The amplitude step is not why: the
  orthonormal rows rise by 0.0095 over the same halving, and at dt = 2.5 the two
  propagators are 5.0e-4 apart. With one child the change is 0.0023, so most of
  the 0.0106 comes with the repeated children, whose times move with dt.
  The orthonormal rows' 2.6e-4 between dt = 10 and 5 is therefore no sign of
  convergence.
- **The orthonormal step is the nearer to the dt = 2.5 rows**, its own and the
  midpoint's, at dt = 10 and at 5, at t = 50 and at t = 100; that distance holds the
  basis's change too, the same for both. The propagators differ in S0 at t = 100 by 8.3e-3, 1.6e-3 and
  5.0e-4 at the three steps.
- **A smaller dt buys more than substeps.** Four substeps cost no evaluation and
  take the midpoint's loss from 6.32 % to 6.14 %; they move S0 by 0.0034, away
  from the dt = 2.5 rows. Halving dt costs 62 evaluations, 0.91 of the run again,
  and takes away 85 % of the loss. What costs no evaluation and does remove the
  loss is the orthonormal propagator.

**After #6836**, midpoint at dt = 10 with 1 substep again, in 245 s: the same spawns and
counts, norm 0.936871 (0.936807 before), S0 0.7370 at t = 50 (0.7392) and 0.8475 at
t = 100 (0.8499), lower by 0.0024. That is less than the change from one dt to the next in the
first table by the midpoint; the other rows' shifts are not known.

```bash
cargo run --release --locked --bin spawn -- --mode crude --time 100 --every 1 --threads 2 \
    --dt 10 --propagator midpoint --substeps 1 --out mid10
# --dt 5 and 2.5; --substeps 4 at --dt 10; the same with --propagator orthonormal;
# --no-repeated with the midpoint at each --dt; a run cut short goes on by --resume
```

## The dipole matrices (`Pyscf::dipoles`, #6834)

`Pyscf::dipoles(problem, point)` is `⟨φ_I|μ|φ_J⟩`, a.u., among all N states
of a converged point: one N × N matrix for each of x, y and z, symmetric to
the bit, with no CASSCF solved.

- **On the diagonal**, each state's own dipole, electrons and nuclei:
  `Σ_A Z_A R_A − 2 Σ_core ⟨i|r|i⟩ − Σ_pq γ^II_pq ⟨p|r|q⟩`. The origin is the
  centre of nuclear charge, where the nuclei's sum is 0.
- **Off it**, `transition_dipoles`' elements, by the same code.
- **Unrelaxed**, all of them: the states' own densities, no orbital response
  ("Spectrum" says what that leaves out). A diagonal element is therefore not
  the derivative of the state's SA-CASSCF energy in a field.
- A state whose `⟨S²⟩` is not the problem's is refused by name.

**The signs.** An element off the diagonal has the sign of its two CI vectors,
and PySCF fixes neither. `Pyscf::dipoles_following(problem, previous, point)`
multiplies each state's row and column by the sign of its diagonal in
`between`'s overlap (`Overlap::signs`), so the stack comes in the signs of
`previous`'s CI vectors.

- The overlap is `Frame::Follow`'s whatever a run's `Settings::frame`: it
  needs no matching coupling here, only a sign, and it does not fall when the
  molecule moves as a whole.
- `previous`'s signs are the ones it was returned with. Along a trajectory,
  multiply `Overlap::signs` up from the first point and apply the product to
  `dipoles`, or keep one `previous`; following only the last raw point undoes
  a flip for one step. A TBF's `signs()` are such a product.
- Where two states change places the diagonal is near 0 and its sign says
  nothing. It is not refused here.

**Checked** (`cargo test --release --locked --lib dipole_matrices`, 2 tests,
2026-12-24), at the three singlets of ethylene's (2, 2) space, twisted 30°
and displaced up to 0.05 bohr (seed 6834):

| Check | Bar | Measured |
|---|---|---|
| Each state's dipole against PySCF's `make_rdm1` of its CI vector and `dip_moment` | 1e-10 | 5.6e-15 |
| `μ_IJ` against half the difference of the same for `(φ_I ± φ_J)/√2` | 1e-10 | 3.3e-15 |
| `μ_IJ` against `transition_dipoles`, both orders | 1e-12 | 4.4e-16 |
| A point with one CI vector negated, following the point (each state in turn) | 1e-12 | 0; without the signs, 2.2 to 3.3 |
| The molecule moved by (10, −7, 3) bohr and solved again cold | 1e-9 | 1.8e-13 |

## Boys diabats along a passage (`cargo run --release --locked --bin diabats`, #6844)

The question: is the rate at which the diabats of `fb_aims::boys` turn, taken
from the dipole matrices alone, the coupling a spawning run needs? **Between S0
and S1 on this passage it is, to 0.2 % where the coupling peaks, but it is no
better than the step overlap, which the same run has already.** Off the peak its
error is the diabats', not the step's: it stays when dt is halved, where the
overlap's falls fourfold.

`diabats run` is one TBF on S1 from "Spawning on ethylene"'s start, taken back
15 a.u. first (to where the gap is widest between two approaches) and run to
120 a.u. It stores per point the dipole matrices, the state overlap with the last
point and `d · v`, all in the TBF's signs; `diabats report` reads the file and
calls no PySCF. Three rates of one meaning, `⟨φ_0|φ̇_1⟩`, each a step's mean:

- **`d · v`**: the coupling vector along the velocity, through the four points
  about the step by a cubic.
- **`overlap`**: the norm-preserving interpolation of the state overlap `S`, mode
  `Overlap`'s.
- **`Boys`**: the same interpolation of `U(t) U(t + dt)ᵀ`; `S` only gives the
  diabats their order and signs.

Every fourth step at dt = 2.5, in 1/a.u. of time, `|Δμ|` the distance of the two
diabats' dipoles in a.u.:

| t | Gap, eV | `d · v` | overlap | Boys | overlap − `d · v` | Boys − `d · v` | `\|Δμ\|` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −11.2 | 0.2117 | −5.577e-3 | −5.582e-3 | −5.417e-3 | −5.0e-6 | 1.6e-4 | 1.851 |
| −1.2 | 0.2001 | −6.254e-3 | −6.260e-3 | −6.089e-3 | −5.8e-6 | 1.7e-4 | 1.863 |
| 8.8 | 0.1745 | −8.168e-3 | −8.177e-3 | −8.011e-3 | −8.6e-6 | 1.6e-4 | 1.881 |
| 18.8 | 0.1366 | −1.322e-2 | −1.324e-2 | −1.309e-2 | −1.8e-5 | 1.3e-4 | 1.907 |
| 28.8 | 0.0923 | −2.906e-2 | −2.910e-2 | −2.899e-2 | −3.7e-5 | 7.3e-5 | 1.937 |
| 38.8 | 0.0669 | −5.765e-2 | −5.783e-2 | −5.778e-2 | −1.8e-4 | −1.3e-4 | 1.971 |
| 48.8 | 0.0995 | −2.831e-2 | −2.834e-2 | −2.834e-2 | −3.0e-5 | −3.4e-5 | 2.006 |
| 58.8 | 0.1608 | −1.148e-2 | −1.149e-2 | −1.152e-2 | −1.2e-5 | −3.7e-5 | 2.040 |
| 68.8 | 0.2269 | −5.812e-3 | −5.816e-3 | −5.848e-3 | −4.0e-6 | −3.6e-5 | 2.073 |
| 78.8 | 0.2922 | −3.341e-3 | −3.342e-3 | −3.375e-3 | −1.7e-6 | −3.4e-5 | 2.102 |
| 88.8 | 0.3551 | −2.027e-3 | −2.028e-3 | −2.058e-3 | −7.9e-7 | −3.1e-5 | 2.130 |
| 98.8 | 0.4155 | −1.234e-3 | −1.234e-3 | −1.262e-3 | −4.0e-7 | −2.8e-5 | 2.154 |
| 108.8 | 0.4733 | −7.147e-4 | −7.149e-4 | −7.393e-4 | −2.0e-7 | −2.5e-5 | 2.176 |
| 118.8 | 0.5286 | −3.590e-4 | −3.585e-4 | −3.800e-4 | 4.5e-7 | −2.1e-5 | 2.194 |

The passage as a whole, t = −15 to 120 a.u.:

| Run | Rate | Peak at | Height | Integral | Farthest from `d · v` |
|---|---|---:|---:|---:|---:|
| SA-2, dt = 5 | `d · v` | 37.5 | −5.481e-2 | −1.7100 | |
| | overlap | 37.5 | −5.592e-2 | −1.7194 | 1.12e-3 |
| | Boys | 37.5 | −5.587e-2 | −1.7134 | 1.06e-3 |
| SA-2, dt = 2.5 | `d · v` | 38.8 | −5.765e-2 | −1.7167 | |
| | overlap | 38.8 | −5.783e-2 | −1.7190 | 1.82e-4 |
| | Boys | 38.8 | −5.778e-2 | −1.7131 | 1.65e-4 |
| SA-3, dt = 5, states 0, 1 | `d · v` | 47.5 | −5.972e-2 | −1.6921 | |
| | overlap | 47.5 | −6.149e-2 | −1.7016 | 1.77e-3 |
| | Boys | 47.5 | −6.143e-2 | −1.6961 | 1.70e-3 |
| SA-3, dt = 5, states 0, 2 | `d · v` | 77.5 | 2.139e-4 | 0.0074 | |
| | overlap | 72.5 | 2.149e-4 | 0.0074 | 5.95e-6 |
| | Boys | 72.5 | 2.193e-4 | 0.0076 | 4.92e-5 |
| SA-3, dt = 5, states 1, 2 | `d · v` | −2.5 | −4.312e-4 | −0.0146 | |
| | overlap | −2.5 | −4.322e-4 | −0.0147 | 5.55e-6 |
| | Boys | −2.5 | −3.391e-4 | −0.0089 | 9.54e-5 |

- **Where the three agree: over the peak.** From t = 33 to 47, six steps of 2.5 and
  43 % of the whole turn, both rates are within 0.4 % of `d · v`, the Boys rate the
  nearer, and all three peak in the same step. The largest differences at dt = 5,
  1.1e-3 at the peak, are the step's: both rates have them alike, and they fall
  sixfold at dt = 2.5.
- **Where Boys departs by more than the overlap: everywhere else**, 48 of 54 steps
  at dt = 2.5 and 23 of 27 at dt = 5. Before the peak it is up to 1.7e-4 short (2.9 %
  of a rate of 5.6e-3, where the overlap is 0.1 % off), and past it 2e-5 to 4e-5
  over, which is 6 % of the last rate, 3.6e-4. Neither changes with dt. This
  is the derivative coupling the diabats keep between themselves; it changes sign
  at t ≈ 48, so the integral, 0.006 rad from the overlap's of 1.719, shows
  little of it.
- **For spawning** the diabats' part of the error is a sixth of `Λ_spawn` = 1e-3 at
  most. The region peaks in the same step by all three rates, and ends in the same
  one (they fall under `Λ_spawn` at t = 102.5); its start is before this run's.
- **The third state is another matter.** SA-3 gives the pair 0, 1 as well as SA-2
  does. The couplings to S2, 5 eV up, are at most 4.3e-4, near the size of the
  diabats' own, and there the Boys rate is wrong: its integral for the pair 1, 2 is 39 %
  short, and for 0, 2 it changes sign a step early. They are under `Λ_spawn`, so
  no spawn turns on them here.
- **What it does not show.** One TBF on one side of one seam, with the two diabats'
  dipoles 1.8 to 2.2 a.u. apart: the property separates them well. Where two
  states' dipoles are alike the functional is flat and its rotation arbitrary, and
  no such pair was run. Nor does the rate save a CASSCF: it replaces the overlap or
  the coupling kernel, not the point.
- **The frame moves `d · v` by as much.** With orbitals that follow the nuclei and
  turn with the molecule (`--frame follow`, dt = 5, the coupling mode `Crude`
  stores) the vector is up to 1.3e-4 smaller before the peak and 7e-5 to 9e-5
  after, and the Boys rate, which has no frame, is the same: it is then at most
  2.7e-5 short before the peak, where the overlap is as near, and 9e-5 to 1.9e-4 over
  from t = 52 on. The integrals are −1.6970 (`d · v`), −1.7063 (overlap) and
  −1.7134 (Boys). It is still the farther in 18 of 27 steps.

Every step's matched diabat overlap is above 0.9996 (0.9999 at dt = 2.5), and no
call was retried cold. The runs, 2 PySCF threads with other work on the 4 cores,
so the seconds are no timing: 28 points in 165 s, 55 in 236 s, `--frame follow`'s
28 in 114 s, SA-3's 28, with three couplings each, in 385 s.

```bash
cargo run --release --locked --bin diabats -- run --out sa2.txt --dt 2.5   # and 5, the default
cargo run --release --locked --bin diabats -- run --out sa3.txt --states 3
cargo run --release --locked --bin diabats -- run --out follow.txt --frame follow
cargo run --release --locked --bin diabats -- report sa2.txt sa3.txt follow.txt
```

**Checked:** `cargo test --release --locked --lib boys_diabats` (PySCF: ethylene
beside the seam turned in space, moved, solved again and one CI vector negated
has the same functional to 1e-10 of itself and the same `U` to 6.5e-10, against
bars of 1e-8), and `cargo test --release --locked --bin diabats` (no PySCF: a stored
run reads back to the bit, and a model passage's rates).

## Under a light pulse (`[field]`, #6845)

`[field]` puts the run under `fb_aims`' sin² pulse (its README, "Under a light
pulse"), so that a run can start on S0 and be excited by its field:

    ε(t) = polarisation × amplitude × sin²(π (t − centre + duration/2) / duration) × cos(omega (t − centre) + phase)

for `duration` about `centre` and 0 outside. All six keys are numbers in atomic
units and needed, but `phase` (0). Without the table a run is as it was.

- **The polarisation is taken as given**: a vector that is not a unit one scales
  the pulse. A zero one is refused.
- **The child** by the pulse joins where the light's coupling over the gap first
  passes `[dynamics] potential_threshold`, 1e-5 by default under a field and
  refused without one, this backend having no other potential. The pulse before
  that is lost to it: under 1 % of the envelope's area if the coupling's peak over
  the gap is 8 times the threshold or more.
- **Every mode takes it**, `"crude"`, the default, since #7080: the engine has the light's
  element there from #7076. The rows below are mode `"vector"`'s, at the
  centres, where none is named.
- **`substeps` resolves the carrier and the gap, `dt` the nuclei.** Between a TBF and
  its child the light's element turns by `Δ dt` a step. It is interpolated across the
  step without that turn, which each substep has back at its midpoint (#6976,
  `fb_aims`' `note.md`, "A field"). A line across the step, before #6976, kept
  `sinc⁴(Δ dt / 2)` of the population: 0.55 at ethylene's gap and dt = 5, 0.92 at 1.875.
- **A resumed run** has its checkpoint's pulse, as its other settings.

**The dipoles are `Pyscf::dipoles`, not `dipoles_following`.** `Point::dipoles` is
asked for with the overlap, and `fb_aims` aligns couplings and dipoles alike by it
(`Tbf`'s step and a centroid's). A stack that already follows the carried point
has the last sign on it twice, which is wrong whenever a state turns.

**Checked** (`cargo test --release --locked --lib under_a_pulse -- --nocapture`, 2026-12-25):

| Check | Bar | Measured |
|---|---|---|
| Ethylene over 25 a.u. in a strong pulse, state 1 turning at every second call: S1 against the same run as PySCF answers | 1e-12 | 0, of S1 = 0.286; 0.28 off with the dipoles following too |
| The linear model below: one child at dt = 0.375 against the grid | 5 % | 2.9 % |
| The same with S1 flat, every dt from 5 down: of the transfer, at least (#6976) | 0.95 | 0.9965 |
| With the slope, every dt from 5 down against dt = 0.375 (#6976) | 5 % | 0.3 % |
| The first row in mode `"crude"`, by the overlaps of the points' states in the frame that follows the nuclei (#7080) | 1e-12 | 0, of S1 = 0.286, over 6 overlaps; 0.28 off with the dipoles following too |
| The linear model in mode `"crude"`, the same three bars (#7080) | the same | 2.9 %, 0.9965, 0.3 % |
| `[field]`'s keys and refusals; no field and no threshold in the example without one | equal | equal |

PySCF itself turned a state 12 to 18 times in that run's 20 calls. With `[field]` absent,
`examples/ethylene.toml` to its point 4 (`--threads 1 --stop 4`) has the same bytes
in `populations.txt` and `tbfs.txt` as the binary built before this.

**Ethylene from S0** (`examples/ethylene_pulse.toml`): one TBF at rest at the
planar minimum, under 165 a.u. (4 fs) along C=C, resonant with the vertical gap and at
the amplitude first order puts at 1 %. `aims spectrum examples/ethylene_pulse.toml
--samples 1` gives the gap, 0.37526522 hartree, and f = 0.5857672, so
`|μ| = √(3f / 2Δ)` = 1.530, and `(μ × amplitude × duration / 4)²` = 0.01.

The rows (`cargo test --release --locked --lib a_pulse_excites -- --ignored
--nocapture`, 12.5 minutes at 2 PySCF threads beside other light work; the TBFs feel no
field, so the three share 309 evaluations). One child each, made at the
pulse's top, t = 82.5, and joined at its first point:

| Amplitude | S1 after the pulse | over first order at the frozen centre | over first order averaged over the packet | norm drift |
|---|---|---|---|---|
| 1.584e-4 | 7.541e-5 | 0.754 | 0.978 | 1.5e-14 |
| **1.584e-3** | 7.522e-3 | **0.752** (bar 0.8 to 1.2: **missed**) | 0.975 | 1.4e-14 |
| 1.584e-2, not gated | 0.582 | 0.583 | 0.755 | 1.0e-14 |

The first two are 99.75 apart, against 100 within 5 %. At dt = 5, 33 steps for 88 and
the default threshold, `aims run` gives 7.504e-3, a ratio of 0.751 and 0.2 % from
the row's, in 114 evaluations and 5.7 minutes. In mode `"crude"` (#7080) the same run gives 7.504e-3
too, in 114 evaluations and 33 overlaps. Before #6976, with the light's element
on a line across the step, the ratios were 0.693, 0.691 and 0.547 at dt = 1.875 and 0.403
at dt = 5, where neither the substeps nor the threshold mended it.

**First order at the frozen centre is not reached, and exact nuclei would not
reach it.** #6845 asks for the population within 20 % of it. Nothing has to move
for it to fail: over the packet's own density the gap spreads by
`√(Σ ΔF² / 4α)` = 0.0192 hartree, so part of the packet is off resonance. On a
linear model with ethylene's gap, dipole and spread
(`the_pulse_on_a_linear_model_of_ethylene`, no PySCF, under a second), as ratios
to first order at the centre, AIMS' the same in modes `Vector` and `Crude`:

| | ratio |
|---|---|
| The grid: the exact answer | 0.764 |
| First order at held nuclei, averaged over the packet | 0.771 |
| The same into one child, whose momentum parts from its parent's | 0.744 |
| AIMS, dt = 5, 4 substeps (32) | 0.740 (0.740) |
| AIMS, dt = 2.5 | 0.742 |
| AIMS, dt = 1.875 | 0.742 |
| AIMS, dt = 0.9375 | 0.742 |
| AIMS, dt = 0.375 | 0.742 |

With S1 flat, so that nothing parts, the same runs give 0.9965 at dt = 5 and 0.9967
from 2.5 down. With the light's element on a line across the step (before #6976)
they were 0.398 (0.405), 0.637, 0.681, 0.726 and 0.740, and 0.535, 0.856, 0.915,
0.976 and 0.993 flat.

## What a 100 fs sample costs (`examples/ethylene_sa3.toml`, #7075)

**For the ensemble: `examples/ethylene_sa3.toml` as it stands, 8 samples to t = 2070
(50.1 fs), one at a time, about 9.7 of 12 hours.** To 100 fs the same budget buys 3. This is
the estimate from two samples; what the eight then did and took is "The ethylene ensemble to 50 fs".

The level is SA-3-CASSCF(2,2)/6-31G*, the literature's for this molecule (Tao, Levine
and Martinez 2009, as quoted in the round's notes; the paper was not checked). Mode
`"crude"`, the orthonormal propagator, dt = 10, `substeps` 4. The start on S1 is the
bright state: at sample 9 its strength from S0 is 0.57, S2's 5e-5. The normal modes are
those of the SA-2 minimum's Hessian, so sample i is `ethylene.toml`'s. That these three
states are singlets needed a fix: "Settings", the spin penalty.

**The pieces** (2026-12-25, release, one PySCF run at a time; other work at nice 10 to
19 held the 4 cores at a load of 4 to 13 throughout). Each is `aims run` from the start
or by `--resume`, killed at its limit, which loses at most the interval in hand. A
region's first child sends the run back to where it joined, so a piece's last point can
be before one it had reached. "S1" is at the last point final then.

| Settings | sample | piece, s | point reached | t, a.u. | TBFs | evaluations | S1 (S0, S2) |
|---|---|---|---|---|---|---|---|
| A: `cap` 20, `Λ_spawn` 1e-3, no pruning, 1 worker | 9 | 25 and 1500 | 48 | 480 | 20 | 402 | 0.9999 at t = 350 |
| | | 1500 | 48 | 480 | 20 | 826 | 0.9998 at 380 |
| B: `cap` 10, `Λ_spawn` 1e-3, `prune`, 1 worker | 9 | 1500 | 38 | 380 | 4 | 373 | |
| | | 1500 | 65 | 650 | 10 | 682 | 0.9995 at 580 (3.3e-4, 1.5e-4) |
| B from t = 650, 2 workers of 1 thread | 9 | 420 | 81 | 810 | 10 | 842 | 0.9995 at 750 |
| B from t = 650, 2 workers of 2 threads | 9 | 420 | 80 | 800 | 10 | 832 | the same |
| D: `cap` 10, `Λ_spawn` 5e-3, `prune`, 2 workers of 1 thread | 9 | 1500 | 96 | 960 | 10 | 498 | 0.9977 at 950 (1.5e-3, 7.7e-4) |
| | | 720 | 122 | 1220 | 10 | 760 | 0.9979 at 1210 (1.5e-3, 5.8e-4) |
| | 0 | 1500 | 110 | 1100 | 9 | 462 | 0.6871 at 1090 (1.2e-4, 0.3128) |

No run reached 100 fs: the 2.9 hours reached 1220 a.u., 29.5 fs, at the most. **No step
was refused**: no root flip, no CASSCF that did not converge, and one warm start retried
cold (A). So no setting had to survive one, and none is shown to, past 30 fs: in the
ensemble three samples of eight stopped on one, at 28, 38 and 42 fs, the first after a warm
start that did not converge.

**Seconds a step.** A step that joins no child evaluates each of its n TBFs once, with a
gradient and two couplings:

    1 worker (2 threads):            4.90 n
    2 workers (2 threads in all):    5.18 ceil(n / 2)

A step that does join one goes back along the child's path and remakes the steps since,
largely one evaluation at a time: 3.42 s an evaluation with one worker, 2.93 with two.
Each pair of numbers is one least squares over its rows' intervals between checkpoints;
overlaps are not told apart in it. Without the first interval, which starts PySCF:

| Piece | plain steps | evaluations in the others | measured, s | fit, s | off |
|---|---|---|---|---|---|
| A, first | 47 | 336 | 1465 | 1443 | −1 % |
| A, second | 0 | 361 | 1283 | 1235 | −4 % |
| B, first | 51 | 307 | 1473 | 1364 | −7 % |
| B, second | 16 | 145 | 1434 | 1281 | −11 % |
| B, 2 workers of 1 | 15 | 0 | 388 | 388 | 0 |
| B, 2 workers of 2 | 14 | 0 | 367 | 362 | −1 % |
| D, sample 9, first | 86 | 166 | 1475 | 1454 | −1 % |
| D, sample 9, second | 23 | 32 | 691 | 689 | 0 |
| D, sample 0 | 102 | 121 | 1474 | 1483 | +1 % |

By TBFs, the plain steps' mean and the fit, s: with one worker 5.3 and 4.9 at 1, 7.5 and
9.8 at 2 (the one count it misses by more than 20 %, over 20 steps), 20.9 and 19.6 at 4,
49.4 and 49.0 at 10; with two 5.2 and 5.2 at 1, 10.3 and 10.4 at 3, 15.5 and 15.5 at 6,
26.1 and 25.9 at 10.

**What each setting does:**

- **`workers = 2` at the same 2 threads** takes 26 s a step at 10 TBFs where one worker
  took 49. One evaluation takes as long at one thread as at two (5.2 and 5.3 s), so the
  second thread buys nothing within a call and half the time between two. "Worker
  processes" found 11 to 12 %, on a run of 2 to 5 TBFs with the machine nearly to itself. Two
  threads each on top gained nothing (26 s). Four workers of one thread were not tried.
- **`Λ_spawn` = 1e-3 cannot be afforded at three states.** From t = 360 to 480 S1's
  coupling along sample 9's path passes 6.7e-3 to S2 and 5.6e-3 to S0. The children made there
  are coupled as well and make their own, and each first child sends the run back: A
  spent 43 minutes on it from t = 410 and was not past 490, and B 28 to get from 410 to
  480. At t = 580 B's nine children had put 4.8e-4 of the population off S1.
- **5e-3** made 5 children in that stretch, and took 517 s to t = 520. At t = 580 S1 is
  0.9964 where 1e-3 gives 0.9995: 0.003 apart, and neither is known to be the better. What a
  threshold can miss is a weak passage. For a linear crossing whose gap closes at α
  hartree an a.u. far from it, the coupling peaks at Λ = α/4V, V half the least gap, and the
  Landau–Zener probability is exp(−πα/8Λ²). A passage that peaks just under 5e-3 so
  moves 3 % at α = 2.2e-4, the slope beside the seam ("Boys diabats along a passage"), and
  18 % at half of that. At 1e-2 it would be 42 %, so the threshold is not raised further.
- **`cap`**: 20 costs 52 s a step at two workers, 10 costs 26. Both samples here
  came to the cap or one short of it by t = 1100, so the cap is the cost. (Over the ensemble
  it filled between t = 690 and 1750, and in one sample never.) A full one also refuses what
  comes next: sample 9 was refused 28 spawns by it by t = 960, and its transfer later may
  be cut short. That is the error the ensemble carries for its budget.
- **`prune`** removed one TBF of sample 9, at t = 1060, of norm 3.5e-5; a child took the place at
  t = 1150. It costs nothing, and it is what empties a place under a full cap.
- **`substeps`** 4 is in every row; it makes no evaluation.

**Where the RHF does not converge (#7128).** Sample 1 ended at t = 640, every time it was
resumed, with "the RHF behind the cold start did not converge". Its first child is made
there, and the call was the one for the child's direction (`fb_aims::spawn::child`), which
starts from the RHF at the parent's centre: cold by request, no retry of a stalled warm one.
DIIS goes round there between −77.7831 and −77.7843 hartree, after 500 iterations as after 50;
the RHF's minimum, by a second-order solver, is −77.7895. The parent has its own converged
point at that geometry:

| Start | macro iterations | energies (hartree) | overlap with the parent's states |
|---|---|---|---|
| the parent's point | 2 | −77.829228, −77.750286, −77.670690 | ±1 |
| its point a step before, or a step after | 5 | the same | 0.997 or more |
| the second-order RHF | 6 | the same | ±1 |

So the state is sound and only the RHF fails. A direction's call that is `NotConverged` is
now made once more from the parent's point, which is its own solution by construction, as a
second-order RHF's need not be (#7107). A call that converges is made as before. For this
an RHF that does not converge is `NotConverged` too, at 0 iterations, and no longer a
backend's error: under `[dynamics.refine]` a step refused by it, warm and then cold, is halved.
`tests::sample_1_of_sa3` holds the call.

**What 12 hours buy.** D's two samples, from the table: 2220 s to step 122 and 1500 s to
step 110. From there each step is one of 10 TBFs at 25.9 s, and the second piece of sample 9, with a
child joined and a cap full, took 717 s for its 26: 27.6 s a step.

| Horizon | sample 9 | sample 0 | mean | samples in 10 h | 8 samples |
|---|---|---|---|---|---|
| 207 steps, 50.1 fs | 2220 + 85 × 27.6 = 4566 s | 1500 + 97 × 27.6 = 4177 s | 4372 s | 8.2 | **9.7 h** |
| 413 steps, 99.9 fs | 2220 + 291 × 27.6 = 10252 s | 1500 + 303 × 27.6 = 9863 s | 10057 s | 3.6 | 22 h |

Ten hours and not twelve: 12 / 1.2, the fit's bar of 20 % kept in hand for a busier
machine, the steps the piece limits throw away and samples dearer than these two. If the time
runs out, samples 0 to 7 are taken in order, so what is lost is the last one.

**Why 8 to 50 fs and not 3 to 100.** The lifetime's error comes from resampling the samples:
with 3, one resample in 27 is one sample three times, and `aims analyze` refuses a fit if any
resample does not decay, which sample 9 alone has not in 29 fs. With 8 that is one
resample in 1.7e7. The price: at the literature's lifetime of 110 fs S1 has fallen to
exp(−50/110) = 0.63 by then if it starts at once, past the 20 % that the fit needs, but
not if it waits 26 fs or more. So a fit may still be refused, and then the horizon is
short of a lifetime.

```bash
cd examples   # the ensemble, a sample's piece 25 minutes and the step in hand; 3 is "run it again"
while ../target/release/aims ensemble ethylene_sa3.toml --samples 8 --jobs 1 --cores 2 --wall 1500
      [ $? -eq 3 ]; do :; done
# the table: D is that file; time = 4130 in all of them
sed 's/^time = 2070.0/time = 4130.0/; s/sa3"/sa3-d"/' ethylene_sa3.toml > d.toml
sed 's/^workers = 2/workers = 1/; s/= 5e-3/= 1e-3/; s/sa3-d"/sa3-b"/' d.toml > b.toml
sed 's/^cap = 10/cap = 20/; s/^\[dynamics.prune\]/#/; s/sa3-b"/sa3-a"/' b.toml > a.toml
timeout 1500 ../target/release/aims run a.toml --index 9 --threads 2   # then with --resume; b, d the same
timeout 420 ../target/release/aims run w.toml --index 9 --threads 2 --resume  # w: b with workers = 2,
                                       # a copy of b's sample-9 in its directory; and with --threads 4
```

`--jobs 1 --cores 2` gives the run 2 threads and its two workers one each. The seconds of a
step are the times between the checkpoint's writes (`every = 1`), its counts of TBFs and
evaluations the checkpoint's own. The pieces were cut
by `timeout`, which loses the step in hand; `--wall` does not.

## The ethylene ensemble to 50 fs (`examples/ethylene_sa3.toml`, `examples/check_runs.py`, #7079)

**No lifetime to use comes out of it.** Of eight samples five reached t = 2070 (50.1 fs) and three
stopped, at 27.8, 38.2 and 41.8 fs, the first of them with four fifths of its population on S0. With it
goes the average: S1's mean is 0.79 while all eight are there, to t = 1150, and jumps to 0.88 at the
next point. `aims analyze` offers 141 ± 44 fs over that, and the same samples cut in other ways give
80 to 155. The cap of 10 TBFs was full in all samples but one besides, so nothing here is a claim about
ethylene.

The file as it stands, seed 5191, samples 0 to 7 (2026-12-25 and 26, release, 2 PySCF threads, one
sample at a time, two workers of one thread). A stopped sample's files end a point or two before the
one it stood at, and the table is at that last point written.

| Sample | written to t (fs) | why it ended | spawns | TBFs | full from t, points | refused by the cap | S0, S1, S2 there |
|---|---|---|---|---|---|---|---|
| 0 | 2070 (50.1) | the horizon | 9 | 10 | 1240, 84 | 141 | 0.0001, 0.7044, 0.2955 |
| 1 | **1580** (38.2) | the step from 1590: TBF 9, "root flip: state 1 overlaps its carried self by 8.5e-2" | 9 | 10 | 1080, 51 | 40 | 0.1805, 0.8195, 0 |
| 2 | 2070 (50.1) | the horizon | 10 | 10 | 690, 133 | 223 | 0.0017, 0.8037, 0.1946 |
| 3 | 2070 (50.1) | the horizon | 9 | 10 | 1750, 33 | 55 | 0.0313, 0.9687, 0 |
| 4 | 2070 (50.1) | the horizon | 11 | 10 | 780, 128 | 199 | 0.0000, 0.8701, 0.1299 |
| 5 | **1730** (41.8) | the step from 1740: TBF 3, "root flip: state 1 overlaps its carried self by 6.3e-2" | 7 | 8 | never | 0 | 0.0001, 0.7140, 0.2858 |
| 6 | 2070 (50.1) | the horizon | 9 | 10 | 1260, 82 | 79 | 0.4815, 0.5185, 0 |
| 7 | **1150** (27.8) | the step from 1170: TBF 5, "root flip: state 2 overlaps its carried self by -5.3e-2" | 9 | 10 | 900, 26 | 19 | 0.8134, 0.1866, 0 |

No sample was rerun with another `flip`.

**The population, all eight samples** (`aims average`; the interval is the middle 95 % of 10000
resamples of the samples):

| t (fs) | samples | S1 | standard error | resamples' interval | least and most | S0 | S2 | pruned |
|---|---|---|---|---|---|---|---|---|
| 400 (9.7) | 8 | 0.916 | 0.056 | 0.804 to 1.000 | 0.623, 1.000 | 0.0002 | 0.084 | 0 |
| 640 (15.5) | 8 | 0.796 | 0.101 | 0.589 to 0.958 | 0.164, 1.000 | 0.106 | 0.098 | 0 |
| 800 (19.4) | 8 | 0.792 | 0.095 | 0.593 to 0.935 | 0.194, 1.000 | 0.117 | 0.091 | 1.8e-6 |
| 1000 (24.2) | 8 | 0.795 | 0.096 | 0.599 to 0.942 | 0.187, 1.000 | 0.118 | 0.087 | 2.3e-6 |
| **1150** (27.8) | 8 | **0.791** | 0.095 | 0.593 to 0.936 | 0.187, 1.000 | 0.126 | 0.083 | 2.3e-6 |

**After it, those left:**

| t (fs) | samples | S1 | standard error | resamples' interval | least and most | S0 | S2 | pruned | S1 with each stopped sample held at its last value |
|---|---|---|---|---|---|---|---|---|---|
| 1160 (28.1) | 7 | 0.877 | 0.046 | 0.792 to 0.953 | 0.687, 1.000 | 0.028 | 0.095 | 2.6e-6 | 0.791 |
| 1400 (33.9) | 7 | 0.764 | 0.060 | 0.654 to 0.873 | 0.518, 0.998 | 0.095 | 0.141 | 2.2e-5 | 0.692 |
| 1580 (38.2) | 7 | 0.767 | 0.059 | 0.658 to 0.871 | 0.519, 0.998 | 0.095 | 0.138 | 2.2e-5 | 0.695 |
| 1590 (38.5) | 6 | 0.762 | 0.068 | 0.638 to 0.880 | 0.519, 0.998 | 0.081 | 0.157 | 2.5e-5 | |
| 1730 (41.8) | 6 | 0.763 | 0.064 | 0.646 to 0.870 | 0.519, 0.969 | 0.086 | 0.151 | 2.5e-5 | 0.698 |
| 1740 (42.1) | 5 | 0.773 | 0.077 | 0.630 to 0.896 | 0.519, 0.969 | 0.103 | 0.124 | 3.0e-5 | |
| 2070 (50.1) | 5 | 0.773 | 0.077 | 0.626 to 0.896 | 0.519, 0.969 | 0.103 | 0.124 | 3.0e-5 | 0.698 |

- **The samples that stop are the ones with S0 in them.** `aims average` takes at each t the samples
  that reached it, so the curve steps where one ends for no reason of the molecule's, and by far the most
  at t = 1160. All three stopped on a TBF on S0, so a sample that sends more there has more
  chances to stop, and what is left is short of S0. By how much is not known: the last column
  is no better founded, only another reading, and at t = 2070 it is 0.07 lower.
- **Eight are few.** On all eight, S0's mean is one sample's: 0.813 of its own in sample 7 at t = 1150,
  0.18 or less in each other. An interval from so few is itself rough, and too narrow if anything.
- **S0 + S1 is not the whole.** S2 holds up to 0.39 in a sample (5, at t = 1270) and gives some back;
  four samples go there and four to S0.
- **The populations sum to the norm at every point of every sample**: the shares to 1 within
  2.2e-16, and norm + pruned to 1 within 4.4e-13, the worst sample 6's at t = 1560. `prune`
  took 3 TBFs, one of sample 2 and two of sample 4, 1.5e-4 of the norm at the most.

**The fit.** `analyze`'s criterion is met: S1 has fallen by 22.7 % at the last point, over the five
samples there, and on all eight it was past 20 % from t = 640. It prints

    # lifetime of state 1, 1000 resamples of seed 0: quantity a.u. error fs error
    delay 0.000 130.281 0.0000 3.1513
    lifetime 5812.485 1830.435 140.5973 44.2761

**That number is not to be used.** The fit takes the mean's jumps for the molecule's, and it moves with
who is counted:

| Fitted | delay, fs | lifetime, fs |
|---|---|---|
| the average as it is, 8 samples falling to 5 | 0 ± 3 | 141 ± 44 |
| all eight, to t = 1150 | 4 ± 3 | 80 ± 77 |
| the five that finished, to t = 2070 | 0 ± 5 | 155 ± 76 |
| all eight, the stopped ones held at their last value (least squares by hand) | 0.5 | 108 |

Nor does the curve have an exponential's shape: S1 falls in steps, one a sample's passage, and is flat for
the 12 fs before t = 1150. No row's horizon is as long as its lifetime. The errors
are the resamples' alone and hold neither the stops nor the cap.

**What stopped the three is no crossing, but the CASSCF changing solution, #7107's fault.** Each TBF
was on S0, at 0.060 (sample 1), 1e-4 (5) and 1e-3 (7) of the norm, with S1 and S2 5 eV or more from S0 and
from each other. Taken again by hand from the checkpoint, the refused step has the overlaps (rows
the point it carried, columns the new one; no binary prints them)

    sample 1, t = 1590 to 1600    sample 5, t = 1740 to 1750    sample 7, t = 1170 to 1180
    -0.970  -0.071   0.160        -0.989   0.000  -0.066        -0.982  -0.031  -0.102
    -0.030   0.085   0.000        -0.030   0.063   0.004         0.024   0.213  -0.015
     0.091   0.010  -0.023         0.075  -0.003   0.009        -0.075  -0.023  -0.053

with singular values 0.991, 0.087 and 0.008; 0.994, 0.064 and 0.004; 0.992, 0.214 and 0.046. No row has its
state in another column: S1 and S2 leave the space of the three. `flip = "follow"` would refuse all
three as well, since it follows only a state that has gone whole into another. They got there in two ways:

- *Samples 1 and 5: the warm call itself goes over.* In ten parts the step is smooth (every diagonal
  over 0.995) but for one, 0.6 to 0.7 and 0.8 to 0.9 of the way, where S1 overlaps itself by 0.27 and
  0.24 and S2 falls by 0.033 and 0.023 hartree. A cold call at the far end gives the new solution too.
- *Sample 7: the cold retry does.* The warm call stalls at its 100 macro iterations, and the retry from the
  RHF converges to a solution whose average is 0.022 hartree lower. The TBF's own is still there: in
  ten parts the warm calls all converge, every diagonal over 0.999 to the end.

**Such steps were also taken**, where the overlaps stayed past the 0.1 of a flip. The largest changes of
a TBF's total energy in one step, of 8072 steps of 10 a.u.; no other is over 1e-3 hartree:

| Sample, TBF, from t | change, hartree | its weight | overlaps of S0, S1, S2 with themselves | |
|---|---|---|---|---|
| 2, TBF 7 on S0, 880 | +9.5e-3 | 3.5e-6 | 0.981, 0.798, 0.660 | another solution |
| 6, TBF 2 on S0, 810 | −4.5e-3 | 1.8e-3 | 0.989, 0.323, 0.109 | another solution |
| 7, TBF 7 on S1, 1140 | +2.3e-3 | 2.5e-2 | 0.325, 0.325, 0.999 | a passage: S0 and S1 0.03 eV apart, and each 0.945 in the other |
| 6, TBF 1 on S0, 1920 | −1.7e-3 | 3.6e-4 | 0.986, 0.502, 0.261 | another solution |
| 6, TBF 1 on S0, 800 | +1.3e-3 | 5.9e-3 | 0.979, 0.314, 0.114 | another solution |
| 0, TBF 7 on S0, 1080 | −1.2e-3 | 2e-5 | 0.988, 0.717, 0.519 | another solution |
| 2, TBF 7 on S0, 940 | −1.1e-3 | 3.5e-6 | 0.997, 0.960, 0.924 | an ordinary step |

The overlaps are of the stored centres solved again, their energies the stored ones. The TBFs that
went over carried 0.8 % of a norm at the most, so the populations hardly felt it.

**The cap.** Every sample but 5 filled it, from t = 690 at the earliest, and was then refused 19 to 223
spawns. A refused child is a transfer that is not made, to S0 or to S2 or back, so the curve past
there is the cap's as much as the couplings'. Its size is not known: no sample was run at another cap.

**Beside the literature**, not gated: an S1 lifetime of 110 ± 6 fs at this level, over 13 initial
conditions to 250 fs (Tao, Levine and Martinez 2009, as the issue quotes it; the paper was not
checked). A decay of 110 fs from t = 0 leaves 0.78 at 27.8 fs, where all eight samples give
0.79 with an interval of 0.59 to 0.94. That interval holds a lifetime of 53 fs and one of 420 fs as
well, so it does not contradict the literature and does not support it.

**Three builds made it**, each going on from the last one's checkpoints:

| Commit | made | what changed in the runs |
|---|---|---|
| `2f1433561`, #7075's branch | sample 0; 1 to t = 620; 2's first 1502 s | |
| `cb212fda8`, main | the rest of 2; 3's first 946 s and some 7 minutes of a piece cut short | #7078: the two gradients of a back-propagation's energy estimate are warm. The estimate is printed and compared with nothing, so no trajectory, spawn or population can have moved |
| `2d92a2e65`, #7128 | 1 from t = 620; the rest of 3; 4 to 7 | a child's direction is asked again from the parent's point where the RHF fails, where the run had ended before: it let sample 1 past t = 640, and can have moved nothing that ran before |

Sample 0 at t = 1090 is #7075's own run of it to the four digits printed there.

**Cost.** 7.2 hours from the start to the end. The pieces the loop logged sum to 7.0, of them 0.2 on failed
samples it resumed to the same refusal; two more, 9 minutes, were cut for a new binary and are not logged. A sample that reached the horizon took 2280 to 4840 s, 3830 in the mean,
against the 4370 estimated: sample 3, the shortest, had three TBFs or fewer to t = 1590. The three
that stopped took the rest of the 9.7 hours' difference.

```bash
cd examples        # the loop of "What a 100 fs sample costs", then
aims=../target/release/aims
$aims average ethylene-runs/sa3
$aims analyze ethylene_sa3.toml                                     # the spawns and the fit
$aims analyze ethylene_sa3.toml ethylene-runs/sa3/sample-{0,2,3,4,6}   # the five's
../../../.venv/bin/python check_runs.py ethylene-runs/sa3 --every 10 --energies 7
# to t = 1150: `analyze` on copies whose three text files are cut there, awk '/^#/ || $1 <= 1150'
```

The samples' files are not kept. The config, the seed and the loop make them again, at one PySCF
thread a worker the same to the bit on the same machine ("Worker processes"). On another, or by
other libraries, the last digits differ, and what hangs on them can go otherwise: a warm start's
convergence, and with it perhaps where a sample stops.

## A second molecule (`examples/methaniminium.toml`, `--system`, #7078)

Methaniminium, CH2NH2⁺, SA-2-CASSCF(2,2)/6-31G*, charge +1: ethylene's electrons with
another nucleus.

**S1 at this level is not one state.** At the S0 minimum it is ππ*, from the RHF's
highest occupied and lowest empty orbitals, which are π and π*. But a σπ* state lies
below it in this molecule, and a CASSCF over σ and π* averages lower than one over π and
π*. At the committed minimum, orbitals by their parity in the molecular plane (PySCF
directly):

| Average, active orbitals | mean, hartree | excitations, eV (oscillator strength from S0) |
|---|---|---|
| SA-2-CAS(2,2), π and π* | −94.205163 | ππ* 10.46 (0.496) |
| SA-2-CAS(2,2), σ and π* | −94.216475 | σπ* 8.93 (0) |
| SA-3-CAS(4,3), σ, π and π* | −94.152939 | σπ* 9.49 (0), ππ* 10.61 (0.500) |

The plane keeps the first where it is at the minimum. A sample is off the plane, and the CASSCF goes
where the average is lower. Of samples 0 to 9 at t = 0, four are ππ* (1, 4, 5 and 7, their
gaps 8.8 to 10.4 eV) and six σπ* (0, 2, 3, 6, 8 and 9, 7.6 to 9.2 eV). Each comes to the same
energies, to 1e-6 hartree, from the RHF, from the minimum's orbitals carried there, and from those carried in
8 steps: it is the space and not the start. So an ensemble of this file mixes two photoreactions
by the draw, and is not one to read. A level that has both states is the third row's, with
ππ* its S2; it converges from the RHF at all ten samples. It is not run here.

`Pyscf::pi_share` says which: each active orbital's share in the p functions of C and
N along the normal of the atom's three nearest, in Löwdin-orthonormal AOs, the least
and the largest over every rotation of the active pair. At the minimum 0.966 and
0.986 (ethylene 0.970 and 0.986); with σ in the pair the least is near 0.
`trajectory --pi 0,1` prints both a step.

**The minimum and the Hessian** (2026-12-25, 2 PySCF threads): `aims minimum` from
`methaniminium-start.geometry`, off every symmetry, 18 gradient calls, 36 s, to 7.6e-9
hartree/bohr on an atom; planar within 7e-9 bohr, E₀ = −94.397439. `aims hessian`, 37 calls,
60 s, asymmetry 1.08e-5: **12 real modes**, 1036, 1059, 1331, 1464, 1560, 1718, 1914,
2491, 3367, 3495, 3707 and 3813 cm⁻¹, the six rigid motions within 6 cm⁻¹ of 0.

**One TBF on S1 for 200 a.u.** (`tests::one_tbf::energy_is_conserved_on_s1_of_methaniminium`,
in the default run) is "One TBF"'s test at this minimum, its bar and its checks: the largest
excursion of the total energy at dt = 10 is 7.56e-5 hartree against Verlet's estimate 1.08e-4 (0.70
of it), at dt = 5 1.89e-5, ratio 4.00; smallest overlap diagonal 0.9937. The active
pair is π and π* at every step, least share 0.951.

**The runs to the first child**, `aims run`, mode `"crude"`, dt = 10, `Λ_spawn` 1e-3,
stopped every 5 points (2026-12-25, release, one PySCF run at a time, tests beside it):

| | sample 4, S1 ππ* | sample 0, S1 σπ* |
|---|---|---|
| least π share, t = 0 to the spawn | 0.947 | 0.0000 to 0.15 |
| **first child** made at t, a.u. | **380** (9.2 fs) | **440** (10.6 fs) |
| between states | S1 → S0 | S1 → S0 |
| joined at t; steps back | 280; 10 | 350; 9 |
| excursion going back, and Verlet's estimate | 2.19e-4, 3.47e-4 | 3.40e-4, 7.97e-4 |
| S1 − S0 where it joined and at the spawn, eV | 3.39, 0.90 | 4.93, 3.57 |
| evaluations, with a coupling, overlaps | 202, 168, 216 | 159, 123, 71 |
| warm starts retried cold | 0 | 0 |
| TBFs at the stop | 9 | 7 |
| population of S0, at the last point final | 0.227 at t = 380 | 0 at t = 390 |
| wall, s | 541 | 466 |

The evaluations are up to the stop, points 40 and 45, so they hold the children made in the rebuilt
interval as well: before the first one a step is one evaluation, and 5 points take 15 to 23 s. On
sample 4 all the evaluations but some 40 were made in the last interval, 421 s of the
541. Beside the seam S0 and S1 come to 0.90 eV on sample 4's S1 path at t = 380 and
part again.

```bash
cd examples; aims=../target/release/aims      # OMP_NUM_THREADS=2
$aims minimum methaniminium.toml; $aims hessian methaniminium.toml
for i in 4 0; do                              # each piece 7 minutes at most
  $aims run methaniminium.toml --index $i --stop 5
  for p in 10 15 20 25 30 35 40; do $aims run methaniminium.toml --index $i --stop $p --resume; done
  ../target/release/trajectory --system methaniminium.toml --index $i --pi 0,1 --steps 60
done; $aims run methaniminium.toml --index 0 --stop 45 --resume
```

**What nothing refuses**: sample 1 is ππ* at t = 0 (least share 0.92) and σπ* one step later
(0.001). S1 falls 0.052 hartree in it and the total energy 0.050, a state's overlap over the
step is 0.19, and neither `trajectory` nor `aims run` stops: only `[dynamics.refine]` looks
at a step's energy (`trajectory --index 1 --pi 0,1 --steps 3`).

**`--system <config>`** gives `spawn` and `trajectory` the molecule of an `aims` file;
ethylene is what they run without it. `trajectory` starts at `system.geometry` with
its seeded momentum on `dynamics.initial_state`, or with `--index I` at sample `I` as
`aims run` does, which it follows to the first child. `spawn` starts at sample `--index`
(the file's by default); its other settings stay its own flags, `--curvature` among
them. It writes the molecule to `<out>/system.txt` and refuses to resume another's.

**What was ethylene's in the backend:**

- *The start*: `spawning::beside_seam`, `spawning::STATES`, `hessian::ethylene_s0` and
  the atom counts in `spawn` and `trajectory`. Fixed by `--system`. There is no start
  beside this molecule's seam.
- *The active orbitals' choice*: none is made. They are the RHF's highest occupied and
  lowest empty, and then the lowest average's. It is right for ethylene, which has no σ this
  near, and not here. **Not fixed**: with two states no start tried holds π (above).
  `pi_share` shows it, and no run checks it.
- *The energy estimate of a back-propagation* (`fb_aims::spawn`'s `shadow_term`) made its two
  gradients beside each point cold. Sample 0's first child, going back from t = 440, failed on it:
  `back-propagation of the child of t = 440: evaluation refused: electronic structure
  not converged in 101 iterations`, every time, at `max_cycle_macro` 100. There (t = 350, bohr:
  C −0.015398 −0.031056 −1.257323, N 0.045388 0.068134 1.324940, H −0.387943 1.756828
  −2.486725, −0.219920 −1.604984 −3.292943, −0.646782 1.808338 2.506035, −0.194858
  −1.399905 2.359814) the call from the RHF heads for the π pair (share 0.89) and stands still, while
  the child's own warm call takes 5 iterations. **Fixed in a line**: the two are warm
  from the point. The cold call there still does not converge.
- *The frame* that follows the nuclei, the masses, the charge and the widths (N 19.0 bohr⁻²
  is in `fb_aims`' table) needed nothing.
- `probe`, `follow`, `diabats` and `hessian` still are ethylene's alone, and
  `spawning::basis` is SA-2's.

`tests/methaniminium.rs`: the twelve modes, the refusals by name (neither needs PySCF), and two steps of
`spawn --system` beside the same two of `aims run`, every number within 1e-7.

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
cargo run --release --locked --bin follow
cargo run --release --locked --bin trajectory -- --steps 200
cargo run --release --locked --bin diabats -- run --out sa2.txt
cargo run --release --locked --bin spawn -- --time 150 --out spawn-run
cargo run --release --locked --bin aims -- ensemble examples/ethylene.toml --samples 10 --jobs 2
cargo run --release --locked --bin aims -- average examples/ethylene-runs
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
