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
| `spawn` | Spawning (`note.md` §9): `strength` (`Λ`), `is_maximum`, `child` (the parent's point, `Carried` and signs, momentum `adjust`ed along a `Direction`: `Coupling`, `GradientDifference` or `Momentum`), `OVERLAP_CAP` = 0.6 |
| `run` | The run harness of `cut` and `cone`: `run` steps a basis with spawning, going back one step to the maximum to add the children; `wigner` and `ensemble` sample initial TBFs from a packet's Wigner distribution and average their populations |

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

`src/bin/cut.rs` runs #4961's comparison: the packet of the grid's tests
(upper state, x = −4, p = 20, α = 0.5), 50 TBFs drawn from its Wigner
distribution with seed 4961, each run alone (`c = 1`) with spawning, dt = 1,
`Λ_spawn = 1e-3` a.u.⁻¹, read out at t = 900 (the grid's readout, 500 a.u.
after the passage; on the cut at k = 0 nothing returns), the lower-state
populations averaged and set beside the grid's, which the binary computes.

Measured (2026-12-22):

| cut | grid | mode | spawning, `d` | Δ grid | stderr of the mean |
|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.1470 | −0.3679 | 0.0009 |
| wide | 0.5149 | `Overlap` | 0.1443 | −0.3706 | 0.0010 |
| narrow | 0.9738 | `Vector` | 0.4150 | −0.5588 | 0.0023 |
| narrow | 0.9738 | `Overlap` | 0.3910 | −0.5828 | 0.0024 |

**The 0.05 bar is not met.** The gated conservation holds: every run made
one child, its classical energy the parent's within 8.3e-17 (bar 1e-10), and
the norm within 1.8e-14 (bar 1e-12, #4960's: one TBF per state, so `S = 1`).
The cause is the spawn time with no back-propagation: the child is placed at
the coupling's maximum with zero amplitude, so the coupling the parent
passed before it, half the spike, transfers nothing. On the narrow cut the
states rotate by π/2 over the spike, and a transfer over its second half
alone is about `sin²(π/4) = 0.5`, near the 0.39–0.42 measured.
A probe (release, removed) that back-propagated each child on its own
surface from the maximum to t = 0 and ran parent and child from there (20
samples) gave 0.966 narrow (Δ −0.008) and 0.427 wide (Δ −0.088), in both
modes: with the coupling region whole the narrow cut meets the bar, and the
wide cut is still under by about the gap between the grid and Landau–Zener's
0.456.

Not gated, from the same output:

- The three spawn directions agree to every printed digit, as they must:
  on the cut `d̂`, the gradient difference and `P̂` are all ±x̂, and `β u`
  is even in `u` (`note.md` §9). #4962's cone is where they differ.
- One spawn a run in every run, none refused (frustrated or overlapped).
- At dt = 50, a step 2.5 times the narrow spike's full width: mode `Vector`
  0.3252 (Δ −0.6485), mode `Overlap` 0.0362 (Δ −0.9376), one spawn a run,
  norm within 3.1e-15.

`cargo test --locked` checks the conservation bars on a reduced ensemble
(4 samples, dt = 2, both cuts and modes; `run::tests`) and the child's
energy at 200 seeded cone points for each direction (`spawn::tests`).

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

`cargo test --locked`: 41 tests pass, in debug, in about 15 s on 4 cores
(#4961). The electronic structure's, from #4956:

- `∇E_I` against a central difference of `E_I` (h = 1e-4) within 1e-8
  hartree/bohr, and `d_01` against a central difference of the sign-aligned
  eigenvectors within 1e-6 relative, at 200 seeded geometries at least 0.5
  bohr from the intersection, at `k = 0` and `k = 0.002`.
- The overlap against a carried point 1e-3 bohr away recovers the drawn sign
  of every state at 500 seeded pairs (about half of them flipped): aligned by
  the overlap's diagonal, the eigenvectors agree within 1e-2.
- On both cuts the gap at x = 0 is `2 λ b` within 1e-14.
