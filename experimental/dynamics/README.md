# dynamics — adiabatic multiple spawning on a model cone

A host-only toy of adiabatic multiple spawning (AIMS), the baseline a later
milestone diabatizes. Plain Rust on crates.io (`rand`, `rand_chacha`), with no
free-breakfast code, no GPU, no CMake and no submodule. Atomic units
throughout; every random draw is seeded.

The electronic structure is the two-state linear-vibronic cone in two
coordinates of one mass,

`W(x, y) = ½ k (x² + y²)·1 + κ x·σz + λ y·σx`,

and its 1D cut at fixed `y = b`, whose gap at x = 0 is `2 λ b`. The starting
parameters are `m = 2000`, `κ = λ = 0.01`, `k = 0`, with cut gaps 0.01
(`Cut::WIDE`, b = 0.5) and 0.002 (`Cut::NARROW`, b = 0.1). A later issue that
changes them says why here.

The dynamics sees the model only through one trait, as it would see a real
electronic-structure code. [`note.md`](note.md) holds the working equations of
the milestone's later issues, with their literature.

| Item | What |
|---|---|
| `model::Cone`, `model::Cut` | The parameters, public; `Diabatic` gives `W` and `∇W` in closed form (the grid reference uses them) |
| `model::diagonalize` | A 2×2 symmetric matrix's energies, ascending, and eigenvectors, by the mixing angle |
| `electronic::Electronic` | The trait: `evaluate(geometry, want, carried) -> (Point, Carried)` |
| `electronic::Want`, `Point`, `Error` | N-state: the gradients of the wanted states, the `d_IJ` of the wanted pairs, the overlap with the carried point |
| `electronic::Surrogate` | The model behind the trait, two states. `Signs::Seeded(seed)` multiplies each eigenvector by a random sign per call, as a real code's states arrive; `Signs::Off` keeps the model's convention. Its `Carried` is the eigenvector matrix |
| `basis::Basis`, `basis::Coupling` | TBFs and their amplitudes, stepped by the midpoint exponential of `S⁻¹(H − iṠ)` (`note.md` §3, §5 to §8); `add` places a child with zero amplitude; `populations`, `norm`, `record` (largest centroid `|d|`, smallest eigenvalue of `S`); `Coupling::Vector` (`d` at the centroid) or `Coupling::Overlap` (`npi`, norm-preserving interpolation) |
| `spawn` | Spawning (`note.md` §9): `Spawning` (threshold, direction, back-propagation and repeated spawning, both on by `Spawning::new`), `strength` (`Λ`), `is_maximum`, `child` (the parent's point, `Carried` and signs, momentum `adjust`ed along a `Direction`: `Coupling`, `GradientDifference` or `Momentum`), `back_propagate` (with its energy against Verlet's estimate), `OVERLAP_CAP` = 0.6 |
| `run` | The run harness of `cut` and `cone`: `run` steps a basis with spawning, keeping the basis at every point so that a back-propagated child joins where its region began and the run is rebuilt from there; `wigner` and `ensemble` sample initial TBFs from a packet's Wigner distribution and average their populations |

Conventions: states ascending from 0; `d_IJ = ⟨φ_I|∇φ_J⟩`, so `d_JI = −d_IJ`;
the overlap is `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`. A coupling is refused at a gap
below 1e-12 hartree.

## The grid reference (`grid`)

`grid::Wavepacket` is the numerically exact reference: the two diabatic
components on a periodic 1D or 2D grid (`grid::Axis`, one per coordinate),
stepped by the Strang split operator (half a kinetic step by FFT, `rustfft`;
`exp(−i W dt)` in closed form at each point, from `model`'s `W`; half a kinetic
step). The initial `grid::Packet` is `note.md` §1's Gaussian (width `α`) on one
adiabatic state, its eigenvector's sign aligned with the one at the centre; the
sign jump this forces sits on the ray from the intersection away from the
centre, so start a cone packet well away from it (x = −4 puts it under e⁻¹⁶ in
density). `observe()` gives a `grid::Snapshot`: norm, energy, kinetic energy
per coordinate, adiabatic and diabatic populations, mean and variance;
`adiabatic_density(I)` the density on state I at each point (row-major,
`i·n_y + j`); `grid::run` reports at a list of times. A packet that puts more
than 1e-8 in the outer 5% of any axis is refused (`grid::Error::Edge`), at
construction or at the step it gets there.

Checked by `cargo test --locked`, in debug, about 20 s:

- A free Gaussian's variance follows `1/(4α) + (t / 2mσ₀)²` within 1e-8
  relative (1D at m = 2000 moving and m = 200 at rest, and 2D).
- Over the wide cut's passage (x = −4, p = 20, α = 0.5, upper state, dt = 1,
  [−16, 16) in 640 points, to t = 900) the norm is conserved within 1e-10 and
  the energy within the Strang estimate written beside the test (`[V,[V,T]]`'s
  non-constant part, `(2κλb/m) σy p`, times `dt²/12`; about 1.7e-7). The same
  holds on the cone (from (−4, 0.5), dt = 2, to t = 500).
- With λ = 0 the diabatic populations stay at their initial values within 1e-10.

Measured on that setup (not gated; release probe, removed): the final lower-state
population is 0.5149 on the wide cut and 0.9738 on the narrow one (Landau–Zener
0.456 and 0.969), the same at dt = 1 and dt = 2 within 2e-8; the energy's largest
excursion is 5.4e-8 at dt = 1 and 2.1e-7 at dt = 2, the `dt²` of the estimate.

## Spawning on the cut (`cargo run --release --locked --bin cut`)

`src/bin/cut.rs` runs #4961's comparison, with #4991's spawning: the packet
of the grid's tests (upper state, x = −4, p = 20, α = 0.5), 50 TBFs drawn
from its Wigner distribution with seed 4961, each run alone (`c = 1`) with
spawning, dt = 1, `Λ_spawn = 1e-3` a.u.⁻¹, read out at t = 900 (the grid's
readout, 500 a.u. after the passage; on the cut at k = 0 nothing returns).
The lower-state populations are averaged and set beside the grid's, which the
binary computes. Spawning is `Spawning::new`'s default: each coupling
region's first child is made at the maximum, propagated back on its own
surface to where the parent's `Λ` first passed the threshold, and the basis
rebuilt from there. Repeated spawning is also on, but at this threshold it adds no child
(see below).

Measured (2026-12-22), direction `d`:

| cut | grid | mode | spawning | Δ grid | stderr | verdict |
|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.4296 | −0.0853 | 0.0024 | **FAIL** |
| wide | 0.5149 | `Overlap` | 0.4293 | −0.0856 | 0.0024 | **FAIL** |
| narrow | 0.9738 | `Vector` | 0.9649 | −0.0089 | 0.0002 | PASS |
| narrow | 0.9738 | `Overlap` | 0.9648 | −0.0090 | 0.0002 | PASS |

The conservation bars hold in every run. Each child's classical energy equals its parent's
within 8.3e-17 (bar 1e-10). Along its back-propagation the energy stays within
0.50 of velocity Verlet's leading-order estimate (#4959). The norm holds
within 1.8e-14 (bar 1e-12: one TBF per state, so `S = 1`).

**The wide cut misses the 0.05 bar by 0.035, and the term responsible is the
zeroth-order saddle-point (centroid) evaluation** (`note.md` §5).

The grid's
numbers are Landau–Zener's at the speed at the crossing, `v = 23.66/2000`:
`exp(−2π(λb)²/(2κv))` gives 0.5150 and 0.9738.

Each candidate, measured
(the `cut` binary's diagnosis block, direction `d`, both modes within 0.003 of each other):

| change from the gated row | wide | narrow |
|---|---|---|
| none (back-propagation, repeated) | 0.430 | 0.965 |
| #4961's spawning (neither) | 0.147 | 0.415 |
| back-propagation alone | 0.430 | 0.965 |
| `Λ_spawn` / 5 | 0.428 | 0.966 |
| `Λ_spawn` / 25 (wide: 1 to 4 spawns a run) | 0.427 | 0.966 |
| one TBF at the packet's centre, no sampling | 0.426 | 0.964 |

- **Threshold and spawn count:** these are not the cause. With back-propagation the child overlaps its parent
  above 0.6 through the whole coupling region, so repeated spawning adds
  nothing at `Λ_spawn = 1e-3`. At a 25th of it, the children it adds
  move the result by under 0.003.
- **Wigner sampling:** this is not the cause either. One TBF that *is* the initial wavefunction gives
  the same 0.426.
- **Readout:** this is not the cause. The grid's numbers at t = 900 are already Landau–Zener's
  final ones to 1e-4, and by t = 600 a TBF's `Λ` is below 4e-4 on either cut.
- **The centroid evaluation is the cause.** A probe (release, removed) took the
  packet-centre TBF and its back-propagated child, both with the run's own paths. It integrated their two amplitudes with `S = 1` by the same
  midpoint exponential. It took `⟨χ_i|E_I(r)|χ_i⟩` and
  `⟨χ_p|d_10(r) ∂|χ_c⟩` by quadrature over r instead of at the centres and
  the centroid. With the saddle-point elements it reproduces the run, 0.4258 and
  0.9645.

  | probe elements | wide | narrow |
  |---|---|---|
  | saddle point (the run) | 0.426 | 0.965 |
  | exact `E` only | 0.342 | 0.930 |
  | exact coupling only | 0.601 | 0.779 |
  | both exact | 0.542 | 0.846 |
  | both exact, child from t = 0 | 0.545 | 0.931 |

  The TBF's density has a 0.71 bohr standard deviation, and the wide spike's
  half width is 0.5 bohr. The coupling a Gaussian feels is therefore `d` smeared over its
  width, which is broader and lower than `d` at its centre. With both elements exact and the child joining
  early enough to see the smeared region, both cuts are within the bar
  (+0.030 and −0.043). The threshold region read at the TBF's centre is too
  short for that smearing on the narrow cut: there the child joins at x ≈ −0.75 and gets
  0.846. So the saddle point is the term. Its error happens to be small on the narrow cut,
  where the passage is nearly sudden, and 0.12 on the wide one.
  Closing the gap needs the coupling and energy integrated over the pair's
  product (a first-order saddle point or a quadrature, Mignolet & Curchod
  2018), not a different threshold. That is outside this issue: the bar is not
  met, and the milestone decides by this verdict (#4962).

Not gated, from the same output:

- **Spawn directions:** the three agree to every printed digit, as they must.
  On the cut `d̂`, the gradient difference and `P̂` are all ±x̂, and `β u`
  is even in `u` (`note.md` §9). #4962's cone is where they differ.
- **Spawns and refusals:** one spawn per run. The one refusal per run is the child's own maximum.
  It would spawn back onto the upper state at the parent's point, so it overlaps
  the parent by 1.0.
- **Narrow cut at dt = 50,** a step 2.5 times the narrow spike's full width:
  - Both modes make 0 or 1 spawns per run.
  - mode `Vector` gives 0.3244 (Δ −0.649). Its `Λ`, read at points on either
    side of the spike, never sees the spike, and the region it finds is a single point,
    so back-propagation has nothing to go back over.
  - mode `Overlap` gives 0.7020 (Δ −0.272). #4961 measured 0.036 here without
    back-propagation. Its `Λ` is the step's mean, so the maximum is the
    step that straddles the spike, and that step's *end* is where the child was
    placed, after the whole coupling. Back-propagation moves it at least one
    step earlier.
  - At this step the back-propagation's energy excursion is 2.5 to 3.5 times
    the leading-order Verlet estimate. The estimate's next term is
    `(Δt v/ρ)² ≈ 36` times it here, so it no longer bounds the excursion.

`cargo test --locked` checks the conservation bars, including the back-propagation's energy against its
estimate, on a reduced ensemble (4 samples, dt = 2, both cuts and modes;
`run::tests`). It also checks that repeated spawning adds children at a low threshold, and
the child's energy at 200 seeded cone points for each direction
(`spawn::tests`).

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked.

```bash
cd experimental/dynamics
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Nothing in either gate builds this package; it is checked by hand only.

## Checked (2026-12-22)

`cargo test --locked`: 42 tests pass, in debug, in about 15 s on 4 cores
(#4991). The electronic structure's, from #4956:

- `∇E_I` against a central difference of `E_I` (h = 1e-4) within 1e-8
  hartree/bohr, and `d_01` against a central difference of the sign-aligned
  eigenvectors within 1e-6 relative, at 200 seeded geometries at least 0.5
  bohr from the intersection, at `k = 0` and `k = 0.002`.
- The overlap against a carried point 1e-3 bohr away recovers the drawn sign
  of every state at 500 seeded pairs (about half of them flipped): aligned by
  the overlap's diagonal, the eigenvectors agree within 1e-2.
- On both cuts the gap at x = 0 is `2 λ b` within 1e-14.
