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
| `basis::Basis`, `basis::Coupling`, `basis::Elements` | TBFs and their amplitudes, stepped by the midpoint exponential of `S⁻¹(H − iṠ)` (`note.md` §3, §5 to §8); `add` places a child with zero amplitude; `populations`, `norm`, `record` (largest `|d|` evaluated, smallest eigenvalue of `S`, the quadrature's fallbacks); `Coupling::Vector` (`d`) or `Coupling::Overlap` (`npi`, norm-preserving interpolation), or `Coupling::Hybrid` (`note.md` §10: built by `Basis::hybrid` on a caller's `rayon::ThreadPool`, its TBFs' tracked diabats in `frames`, a TBF continuing another's convention by `add_from`); `with_elements`: `Elements::Centroid` (the zeroth-order saddle point, the default) or `Elements::Quadrature(n)` (#5009: Gauss–Hermite over the pair's product, at least n nodes a coordinate, modes `Vector` and `Overlap` only: mode `Hybrid` evaluates nothing between TBFs and refuses it by name), with `averaged_strength` |
| `quadrature` | The Gauss–Hermite rule (`gauss_hermite`), its error bound on the pair's oscillation (`truncation`, `rule_size`) and a pair's real nodes and complex weights (`nodes`, `note.md` §5) |
| `spawn` | Spawning (`note.md` §9, §11): `Spawning` (threshold, direction, back-propagation and repeated spawning, both on by `Spawning::new`), `strength` (`Λ`; in mode `Hybrid` `|G_IJ|` of the TBF's frame), `is_maximum`, `child` (the parent's point, `Carried` and signs, momentum `adjust`ed along a `Direction`: `Coupling`, at one extra evaluation, `GradientDifference` or `Momentum`, at none), `back_propagate` (with its energy against Verlet's estimate, and in mode `Hybrid` the child's frame carried back), `OVERLAP_CAP` = 0.6 |
| `run` | The run harness of `cut` and `cone` (`Settings`: mode, spawning, step, readout, property, elements): `run` steps a basis with spawning, keeping the basis at every point so that a back-propagated child joins where its region began and the run is rebuilt from there, and sums the integrator's bound on the norm's drift (`Outcome::norm_bound`, from `basis::Step::drift_bound`); `alone` builds one TBF's basis in any mode, with its elements; `wigner` and `ensemble` sample initial TBFs from a packet's Wigner distribution, run them at once on a caller's `rayon::ThreadPool` (`pool`) and average their populations; `Counted` counts a backend's evaluations |
| `src/bin/` | `cut` (#4961, #4991, #5009), `cone` (#4962, #5006: all three modes; #5009's quadrature rows), `saddle` (the saddle-point probe) and `hybrid` (#5005): `cargo run --release --locked --bin <name>` |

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

The gated rows integrate the pair elements by quadrature (#5009,
`Elements::Quadrature(7)`, `note.md` §5), and hold each coupling region
open while the coupling averaged over the TBF's density, or the centre's,
is above the threshold (§9). Measured
(2026-12-23), direction `d`:

| cut | grid | mode | quadrature | Δ grid | stderr | verdict |
|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.5335 | +0.0186 | 0.0022 | PASS |
| wide | 0.5149 | `Overlap` | 0.5277 | +0.0128 | 0.0022 | PASS |
| narrow | 0.9738 | `Vector` | 0.9406 | −0.0332 | 0.0004 | PASS |
| narrow | 0.9738 | `Overlap` | 0.9400 | −0.0338 | 0.0005 | PASS |

The zeroth-order saddle point, `Elements::Centroid`, stays the baseline
(the binary's `d, c0` rows; #4991, 2026-12-22, and unchanged):

| cut | grid | mode | zeroth order | Δ grid | stderr | verdict |
|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.4296 | −0.0853 | 0.0024 | **FAIL** |
| wide | 0.5149 | `Overlap` | 0.4293 | −0.0856 | 0.0024 | **FAIL** |
| narrow | 0.9738 | `Vector` | 0.9649 | −0.0089 | 0.0002 | PASS |
| narrow | 0.9738 | `Overlap` | 0.9648 | −0.0090 | 0.0002 | PASS |

**The quadrature closes the wide cut, and moves the narrow one from
−0.009 to −0.033**, within the bar in both modes. What its own diagnosis
rows show (not gated, direction `d`):

| change from the gated row | wide `Vector` | wide `Overlap` | narrow `Vector` | narrow `Overlap` |
|---|---|---|---|---|
| none (at least 7 nodes) | 0.534 | 0.528 | 0.941 | 0.940 |
| at least 15 nodes | 0.530 | 0.530 | 0.933 | 0.933 |
| at least 31 nodes | 0.530 | 0.530 | 0.931 | 0.932 |
| one TBF at the packet's centre | 0.530 | 0.524 | 0.939 | 0.939 |
| region start read at the centre (measured once, not in the binary) | 0.531 | 0.525 | 0.801 | 0.797 |

- **Node count:** converged to 0.002 on the wide cut at 7 nodes, and to
  0.01 on the narrow one, whose spike (half width 0.1 bohr) makes the
  integrands analytic only in a thin strip, where Gauss–Hermite converges
  slowly (`note.md` §5). The converged narrow value, 0.931, is the
  saddle probe's "both exact, child from t = 0" (0.931, below).
- **The region's start:** read from the averaged coupling the narrow cut's
  child joins early enough to see the coupling the TBF's density feels;
  read at the centre, as the zeroth order does, it joins too late and gets
  0.80. The wide cut does not care (its region is long either way).
- **The narrow cut's −0.033 is not the elements:** with them converged the
  two TBFs still give 0.931. The zeroth order's −0.009 there was a
  cancellation: `saddle` gives 0.930 with the energy exact alone and 0.779
  with the coupling exact alone. What is left is the spawning itself (one
  child, at the parent's point, of the parent's width), not tuned here.
- **Signs and fallbacks** (`Record`, measured once): on the cut no node's
  sign is refused. About 93 pair-ends a run keep the centroid's element
  because they would need more than 31 nodes. These come late, as parent and
  child separate in momentum, where `|S^χ| ≤ 7e-4`.
- **Run time:** `cut` took 50 s in release on one core before the rebase
  onto #5005's pool (34 s of it the node-count rows, about 10 s the gated
  quadrature rows; 9 s for the whole binary before #5009); on the pool it
  takes 15 s on 4 cores, with the same numbers.

The conservation bars hold in every run. Each child's classical energy equals its parent's
within 8.3e-17 (bar 1e-10). Along its back-propagation the energy stays within
0.50 of velocity Verlet's leading-order estimate (#4959). The norm holds
within 2.2e-14 (bar 1e-12: one TBF per state, so `S = 1`), with either
elements.

**#4991's diagnosis of the zeroth order** follows, kept as it was measured:
there **the wide cut missed the 0.05 bar by 0.035, and the term responsible
was the zeroth-order saddle-point (centroid) evaluation** (`note.md` §5).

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
- **The centroid evaluation is the cause.** The probe `cargo run --release --locked --bin saddle`
  (`src/bin/saddle.rs`, kept since #4962, not gated) takes the
  packet-centre TBF and its back-propagated child, both with the run's own paths. It integrates their two amplitudes with `S = 1` by the same
  midpoint exponential. It takes `⟨χ_i|E_I(r)|χ_i⟩` and
  `⟨χ_p|d_10(r) ∂|χ_c⟩` by quadrature over r instead of at the centres and
  the centroid. With the saddle-point elements it reproduces the run, 0.4258 and
  0.9645.

  | `saddle` elements | wide | narrow |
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
  2018), not a different threshold. #5009 did that, above.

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

## Spawning on the cone (`cargo run --release --locked --bin cone`)

`src/bin/cone.rs` runs #4962's comparison on the cone, with the parameters of
#4956 unchanged (`Cone::STANDARD`: m = 2000, κ = λ = 0.01, k = 0) and #4991's
spawning (`Spawning::new`: `Λ_spawn = 1e-3`, back-propagation, repeated).

- **Packet:** on the upper state at (−4, b), momentum (20, 0), α = 0.5 on both
  coordinates. x = −4 is the cut's start, at least 4 bohr from the
  intersection, so the grid packet's sign jump is under e⁻¹⁶ in density.
- **Offsets:** b = 0, one width and three widths. "Width" is the density's
  standard deviation `1/(2√α)` = 0.707 bohr.
- **Samples:** 50 TBFs, seed 4962, dt = 1.
- **Readout:** t = 600. The centre crosses x = 0 near t = 360; by t = 600 it is
  about 3 bohr past, where `|τ|` is under 2e-3.
- **Grid:** x on [−12, 12) × 320 and y on [−8, 8) × 128, dt = 1. Every run stayed
  off the edge: `grid::Error::Edge`, which refuses more than 1e-8 in the
  outer 5% of either axis, never fired.
- **Run time:** about 4 minutes in release on one core when the 18
  ensembles ran serially; since #5005 each ensemble's samples run at once on
  a `rayon::ThreadPool` (`run::pool`), about 80 s on 4 cores, with the same
  numbers. Since #5006 the binary also runs mode `Hybrid` (section "The
  hybrid mode on the cone") and its seeded set on a 1-thread pool, about
  3 minutes on 4 cores; the numbers below are unchanged by it. #5009's six
  quadrature ensembles (below) add about 8 minutes, 10.6 in all.

Measured (2026-12-22), lower-state population, direction `d`. The
population bar is **reported, not gated**: #4991 closed with the wide cut's
bar unmet.

| offset | grid | `Vector` | Δ | `Overlap` | Δ | ±stderr | within 0.05 |
|---|---|---|---|---|---|---|---|
| 0 | 0.5812 | 0.4291 | −0.152 | 0.4285 | −0.153 | 0.051 | no |
| one width | 0.4234 | 0.3429 | −0.081 | 0.3429 | −0.081 | 0.051 | (not in the bar) |
| three widths | 0.0344 | 0.0187 | −0.016 | 0.0189 | −0.016 | 0.009 | yes |

The sampling error is large at small offsets. A sample's own y offset decides
how close it passes, and with it whether it transfers almost all or almost
none.

**With the quadrature** (#5009, the binary's `d GH7` rows, the cut's gated
`Elements::Quadrature(7)`; measured 2026-12-23, direction `d`), beside the
zeroth order above:

| offset | grid | `Vector` zeroth | `Vector` GH7 | Δ | `Overlap` zeroth | `Overlap` GH7 | Δ | GH7 ±stderr |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.5812 | 0.4291 | 0.2846 | −0.297 | 0.4285 | 0.2598 | −0.321 | 0.016, 0.013 |
| one width | 0.4234 | 0.3429 | 0.2323 | −0.191 | 0.3429 | 0.2177 | −0.206 | 0.021, 0.018 |
| three widths | 0.0344 | 0.0187 | 0.0375 | +0.003 | 0.0189 | 0.0401 | +0.006 | 0.009, 0.010 |

(Rerun after the rebase onto #5003 to #5006, with the same numbers to
every printed digit.)

**At three widths the quadrature comes closer to the grid than the zeroth
order (Δ +0.003 and +0.006 against −0.016), but where the packet passes
close to the intersection it moves away.** The spawn counts are the zeroth
order's (9 to 39 a run at offset 0), every norm is within its bound, and the
energy and back-propagation bars hold as before. What differs:

- **The nodes reach the intersection.** (Even at three widths 58 000
  pair-ends had an unsigned node, as the spawned children spread.) A node's largest `|d|` is 2542
  bohr⁻¹ (offset 0), a node 2e-4 bohr from it, against the centroid's 22;
  the median run's largest is 187. `d = 1/(2ρ)` is integrable in 2D but not
  analytic, and Gauss–Hermite over it does not converge to the integral.
- **No real gauge is single-valued around the intersection.** The
  adiabatic states change sign around it (the geometric phase), so any real
  sign-fixed set of nodes enclosing it has a seam where the states jump,
  and the `δ` the jump puts into `∇` is outside every node's `d`. The
  chain's seam lies wherever its sign fixes fall; where a step refuses
  (`|O_KK| < 0.1`), the pair keeps the centroid's element: 70 000 pair-ends
  over the 50 runs at offset 0 in mode `Vector` (39 000 in `Overlap`).
  The zeroth order evaluates `d` once, at a centroid, and never sees the
  seam.
- The per-run spread falls (stderr 0.016 against 0.051): close passes no
  longer transfer almost everything.

So the quadrature is the right element on the cut, where the adiabatic
states are smooth across the TBF, and an ill-posed one on the cone near the
intersection: there the integral it approximates is not defined in a real
adiabatic basis. It is reported, not tuned, and the zeroth-order rows stay
the cone's baseline. The hybrid mode (#5004, "The hybrid mode on the cone")
takes its elements through each TBF's tracked diabats instead and makes no
evaluation between TBFs, so the quadrature does not apply to it and is
refused there by name; a quadrature of diabatic elements, smooth through
the intersection, is the follow-up.

- **Run time with the switch on:** on #5005's pool, 4 cores, the GH7
  ensembles take 74 to 97 s each (offset 0: `Vector` 80 s, `Overlap` 77 s;
  one width: 74 s, 83 s; three widths: 89 s, 97 s), and `cone` 10.6
  minutes in all. Serially on one core, before the rebase, they took 290 to
  500 s each. A quadrature run makes about 4.8 million evaluations at
  offset 0 against the zeroth order's 72 000 (`Vector`) and 40 000
  (`Overlap`): 67 and 120 times as many.

**The three spawn directions differ on the cone**, unlike the cut.

| offset | `d` | gradient difference | `P` | grid |
|---|---|---|---|---|
| 0 | 0.429 | 0.478 | 0.449 | 0.581 |
| one width | 0.343 | 0.382 | 0.360 | 0.423 |
| three widths | 0.019 | 0.029 | 0.022 | 0.034 |

These are `Vector` mode's numbers; `Overlap` mode's are within 0.002 of them. The
gradient difference comes closest at every offset. The directions also
differ in the number of spawns a run:

| direction | spawns a run (offset 0) |
|---|---|
| `d` | 9 to 39 |
| gradient difference | 1 to 28 |
| `P` | 1 to 8 |

Each direction moves the child off its parent differently, so the 0.6
overlap cap lets repeated spawning make different numbers of children.

**The near-singular term.** Each run records two measures:

- **The largest centroid `|d|`.** Its median over the runs is 0.99, 0.78 and
  0.28 bohr⁻¹ at the three offsets, and its largest 22.3, 38.0 and 1.04
  (mode `Vector`; mode `Overlap` makes no centroid coupling evaluation).
  Near the intersection `|d| = 1/(2ρ)`, so 38 bohr⁻¹ is a centroid 0.013 bohr
  from it.
- **The smallest eigenvalue of `S`.** Its median is 0.04 with direction `d`
  (0.07 to 0.27 with the others), and its smallest 0.015. The repeated
  children of direction `d` overlap each other most, but nowhere near the
  1e-8 refusal.

**Conservation** holds in every one of the 900 runs:
- the child's energy equals its parent's within 1.1e-16;
- the back-propagation stays within 0.52 of its Verlet estimate;
- the norm stays within the integrator's bound (`note.md` §8, summed by `run`)
  plus 1e-12. With several TBFs on a state the drift reaches 3.7e-5, against
  bounds of 1e-3 to 1e-2 (`run::tests`).

**Opposite sides** (offset 0, direction `d`): the packet's two halves pass the
intersection on either side. The table gives the density of each state over
x > 0, integrated over x, at y, each column over its own largest value:

| y | lower, grid | lower, `Vector` | lower, `Overlap` | upper, grid | upper, `Vector` | upper, `Overlap` |
|---|---|---|---|---|---|---|
| −1.0 | 0.017 | 0.383 | 0.383 | 0.314 | 0.863 | 0.863 |
| −0.5 | 0.347 | 0.810 | 0.808 | 1.000 | 0.836 | 0.835 |
| 0.0 | 1.000 | 1.000 | 1.000 | **0.000** | 0.847 | 0.845 |
| 0.5 | 0.347 | 0.717 | 0.719 | 1.000 | 0.954 | 0.953 |
| 1.0 | 0.017 | 0.311 | 0.308 | 0.314 | 0.987 | 0.987 |

- **Upper state:** the grid has a node on the line behind the intersection.
  There the upper state is the diabat that the halves reach from opposite sides
  of the intersection, and they meet with opposite signs. This is the
  geometric phase: in this model the symmetry
  `σz · (y → −y)` holds it exactly, and the grid's diabatic component that is
  odd in y vanishes at y = 0. Adiabatic multiple spawning has no node there
  (0.85 of its largest value). It carries no geometric phase, and its runs, one
  initial TBF each, are averaged rather than interfered.
- **Lower state:** both peak on the line. The spawning density is much broader:
  0.38 at |y| = 1 against the grid's 0.017. Each run's density carries a
  TBF's own width on top of the Wigner spread of the samples.
- This disagreement is the expected result and is reported, not gated. It is
  the baseline for the diabatization milestone that follows.
- Norm over these runs: drift at most 1.6e-5, all 50 runs within the bound,
  in both modes.

## Verdict (milestone 94)

Every number below comes from `cargo run --release --locked --bin <cut|cone|saddle>`
in `experimental/dynamics`, seeded and on the host. `cargo test --locked`
gates conservation only. The population bars of #4961, #4991 and #4962 are
estimates, reported against the grid.

**#5009 (pair elements by quadrature, `Elements::Quadrature(7)`):** the
wide cut is closed, 0.534 and 0.528 against 0.515 (Δ +0.019, +0.013), and
the narrow cut stays within the bar, 0.941 and 0.940 against 0.974
(Δ −0.033, −0.034). On the cone it comes closer at three widths (0.038 and
0.040 against 0.034) but falls further from the grid at offsets 0 and one width (0.28 and 0.23 against 0.58 and 0.42), for the
reason in "Spawning on the cone": its nodes reach the intersection, where
no real adiabatic gauge is single-valued. The verdict below is the zeroth
order's, the baseline, as #4962 measured it.

**What agreed:**
- **Narrow cut** (`cut`): 0.965 against the grid's 0.974 (Δ −0.009) in both
  modes, with back-propagation.
- **Cone at three widths** (`cone`): 0.019 against 0.034 (Δ −0.016) in both
  modes.
- **Coupling modes:** `Vector` and `Overlap` agree with each other within 0.003
  everywhere at a step that resolves the coupling.
- **Spawn directions:** on the cut the three give the same child, as they
  must.
- **Conservation:** every child's energy equals its parent's to 1e-16, and every
  back-propagation stays within its Verlet estimate. Every norm stays within
  1e-12 with one TBF per state, and within the integrator's bound otherwise.

**What did not:**
- **Wide cut** (`cut`): 0.430 against 0.515 (Δ −0.085).
- **Cone at offset 0** (`cone`): 0.429 against 0.581 (Δ −0.152).
- **Cone at one width** (`cone`): 0.343 against 0.423 (Δ −0.081).
- **Spawn directions on the cone:** they move the cone's numbers by up to
  0.05, and the gradient difference comes closest.
- **Geometric phase:** the grid's upper-state node behind the intersection is
  absent from the spawning density (opposite sides, `cone`).
- **Coarse step:** at a step that steps over the narrow spike, both modes fall
  far short (`cut`, dt = 50).

**The identified limit is the zeroth-order saddle-point evaluation** (`note.md`
§5). It is not the threshold, the spawn count, the Wigner sampling or the
readout (#4991's diagnosis, `cut`). `saddle` integrates the same two TBFs'
potential and coupling exactly instead of at the centres and the centroid:

| cut | saddle point | exact | grid |
|---|---|---|---|
| wide | 0.426 | 0.542 | 0.515 |
| narrow, child from t = 0 | 0.966 | 0.931 | 0.974 |

Both exact results are within 0.05 of the grid. The TBF's density, 0.71 bohr wide, is
as wide as the coupling it crosses: the wide spike's half width is 0.5 bohr,
and on the cone `|d| = 1/(2ρ)` varies across the TBF wherever it passes
within a bohr or two. That is where the cone misses most (offsets 0 and one
width), and least at three widths. The geometric phase is a separate
limit, of the adiabatic representation itself, and no integration fixes it.

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked.

```bash
cd experimental/dynamics
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Nothing in either gate builds this package; it is checked by hand only.

## Checked (2026-12-23)

`cargo test --locked`: 64 tests pass, in debug, in about 60 s on 4 cores
(63 in the library: #5005's 58 and #5009's; the `cone` binary's
thread-count check, #5006). #5009's: the quadrature's elements against a
dense quadrature (`basis::tests`, the wide cut and the cone, the bar twice
the spread of the 7-node elements from the 15- and 31-node ones), the
rule's moments and its oscillation bound (`quadrature::tests`), the cuts'
conservation bars with the quadrature on (`run::tests`), and the
quadrature refused in mode `Hybrid`. The electronic structure's, from #4956:

- `∇E_I` against a central difference of `E_I` (h = 1e-4) within 1e-8
  hartree/bohr, and `d_01` against a central difference of the sign-aligned
  eigenvectors within 1e-6 relative, at 200 seeded geometries at least 0.5
  bohr from the intersection, at `k = 0` and `k = 0.002`.
- The overlap against a carried point 1e-3 bohr away recovers the drawn sign
  of every state at 500 seeded pairs (about half of them flipped): aligned by
  the overlap's diagonal, the eigenvectors agree within 1e-2.
- On both cuts the gap at x = 0 is `2 λ b` within 1e-14.

## The quasi-diabatic coupling against `d·v` (`property`, `diabatic`; #5003)

The model version of the deciding experiment: diabats from a property by
`fb-diabatization-toy` (a path dependency, `../diabatization`), and the
coupling they imply, `(U U̇ᵀ)_01`, against the exact `d_01·v` along one TBF's
passage.

The property (`src/property.rs`) is, in the model's diabatic basis,

`μ(r) = μ₀ σz + ε (g₀(r)·1 + g_x(r) σx)`, `g₀(r) = 1/(1 + |r|²)`,
`g_x(r) = tanh(r₀/ℓ)`,

with `μ₀ = 1`, `ℓ = 1` bohr, `r₀` the x coordinate; both `g` are smooth and
bounded by 1. It is handed to the toy in the backend's adiabatic basis of
each point, `Vᵀ μ V`, with the signs the `Surrogate` drew. At `ε = 0` the
maximizing diabats are the model's own; for `ε > 0` they are the model's
turned by `β = ½ atan2(ε g_x, μ₀)` (`g₀` shifts both diagonal elements alike
and moves nothing).

`src/diabatic.rs` runs a TBF (#4959) on the upper state, maximizes the
property's one-matrix stack at each point (`U`, column A diabat A on the
adiabats), aligns the `U`s along the path with `track::track` and the
backend's state overlap, and carries them into the TBF's sign convention,
`Ũ = S U`. Exact diabats (`ψ = φ Ũ` constant) give `τ = φᵀφ̇ = Ũ Ũ̇ᵀ`, so
over each step `(Ũ Ũ̇ᵀ)_01` is taken as the principal generator of
`Ũ_n Ũ_{n+1}ᵀ` (`track::generator` of the transposes). `d_01·v` is
integrated along each step's chord by Simpson at a sub-step of 2e-3 bohr.
`passages` runs a seeded set of initial conditions (x₀ ± 0.25, P = 20 ± 1, a
sign seed each) on the caller's `rayon::ThreadPool`, collected by index.

The two integrals over the passage (`cargo test --locked
difference_is_under_the_first_order_estimate -- --nocapture`, which prints
every row below with its estimate), from x = −4 (P = 20, sign seed 5003) for
400 steps of Δt = 2 a.u., and on the narrow cut also from x = −4.5 for 9
steps of Δt = 100 (five times the spike's full width; one step turns the
adiabats by more than 1 rad). "Residual" is the pointwise one, the largest
over the steps of `|(Ũ Ũ̇ᵀ)_01 − (∫_step d_01·v dt)/Δt|`, in 1/a.u.;
"estimate" is the first-order bound `½ ε |g_x(x_end) − g_x(x_start)|/μ₀ +
1e-6 |∫d·v|`.

| run | ε | ∫(UU̇ᵀ)_01 | ∫d_01·v | difference | estimate | residual |
| --- | --- | --- | --- | --- | --- | --- |
| wide, Δt = 2 | 0 | 1.4549674594 | 1.4549674594 | −4.5e-14 | 1.5e-6 | 3.5e-13 |
| wide, Δt = 2 | 0.01 | 1.4649628438 | 1.4549674594 | +9.995e-3 | 9.997e-3 | 5.8e-5 |
| wide, Δt = 2 | 0.05 | 1.5049044948 | 1.4549674594 | +4.994e-2 | 4.998e-2 | 2.9e-4 |
| wide, Δt = 2 | 0.2 | 1.6522806570 | 1.4549674594 | +1.973e-1 | 1.999e-1 | 1.2e-3 |
| narrow, Δt = 2 | 0 | 1.5475684204 | 1.5475684205 | −5.5e-12 | 1.5e-6 | 1.0e-9 |
| narrow, Δt = 2 | 0.01 | 1.5575638360 | 1.5475684205 | +9.995e-3 | 9.997e-3 | 5.9e-5 |
| narrow, Δt = 2 | 0.05 | 1.5975056114 | 1.5475684205 | +4.994e-2 | 4.998e-2 | 2.9e-4 |
| narrow, Δt = 2 | 0.2 | 1.7448822181 | 1.5475684205 | +1.973e-1 | 1.999e-1 | 1.2e-3 |
| narrow, Δt = 100 | 0 | 1.5505165043 | 1.5505165043 | −7.1e-15 | 1.6e-6 | 4.7e-14 |
| narrow, Δt = 100 | 0.01 | 1.5605147532 | 1.5505165043 | +9.998e-3 | 1.000e-2 | 4.5e-5 |
| narrow, Δt = 100 | 0.05 | 1.6004678281 | 1.5505165043 | +4.995e-2 | 4.999e-2 | 2.3e-4 |
| narrow, Δt = 100 | 0.2 | 1.7478847962 | 1.5505165043 | +1.974e-1 | 2.000e-1 | 9.0e-4 |

At `ε = 0` the integrals agree to rounding on both cuts and at both steps:
the step generator of exact diabats is the adiabats' exact turn over the
step, so no time step resolves anything here, and `W = Uᵀ E U` is the
model's `W` in the tracked diabats within 1e-10 at every point. For `ε > 0`
the difference is the quasi-diabats' turn `β_end − β_start` (`atan`
of `ε tanh 4`, about `ε` here), just under its first-order estimate, and the
pointwise residual equals the tracking's residual diabatic coupling `K_01`.
The seeded set gives identical results on a 1-thread and a 4-thread pool
(`diabatic::tests`).

## The hybrid mode (`Coupling::Hybrid`; #5004)

Adiabatic TBFs whose matrix elements are taken through the diabats
(`note.md` §10): each TBF's electronic function is its state at its own
centre written in its tracked diabats, `e_i = Σ_A Ũ_{I_i A}(R_i) ψ_A`, so
`S_ij = e_ij S^χ_ij` with `e_ij = [Ũ(R_i) Ũ(R_j)ᵀ]_{I_i I_j}`; the potential
by the bra-ket average of `W` (each in its centre's own diabats) reduces to
`H_ij = e_ij [T_ij + ½ (E_{I_i}(R_i) + E_{I_j}(R_j)) S^χ_ij]`; and `Ṡ`
gains `S^χ_ij [Ũ_i Ũ_jᵀ G_j]_{I_i I_j}`, `G_j` TBF j's step generator
(#5003). No centroid evaluation and no coupling vector; the forces are the
exact adiabatic gradients. `U` comes from #5003's property at each centre
(`diabatic::Diabats`, `u_at`), aligned along each TBF's path
(`diabatic::Frame`), and a TBF placed with another's convention inherits
that one's `U` carried to its centre by the alignment. No spawning yet
(#5005).

Checked by `basis::tests` on the wide cut at `ε = 0`, two TBFs placed by hand
as #4960's are (A upper, B lower in A's convention, seeded offsets ±0.25 bohr,
±1 momentum), from x ≈ −4:

| check | bar | result |
| --- | --- | --- |
| `H`, `S` Hermitian, `S_ii = 1`, both ends of every step | 1e-12 | holds (Δt = 2 and 1, 800 a.u.) |
| `|c†Sc − c†Sc(0)|`, `c = (0.8, 0.6i)`, Δt = 2 | `drift_bound`'s sum, 1.5e-4 | 1.8e-5 |
| the same at Δt = 1 | 4.5e-5 | 4.6e-6 (ratio 3.99: second order) |
| one TBF's `G_01` against #5003's `(Ũ Ũ̇ᵀ)_01`, 400 steps, ε = 0 and 0.05 | identical | identical |
| the assembly on a 1-thread and a 4-thread pool, 400 steps | identical | identical |

`S` couples the two states here (`|S_AB|` up to 1.6e-2 at the end of the
passage), so the step is no longer unitary and the norm drifts by the
integrator's error, where modes `Vector` and `Overlap` keep it to rounding.

The final populations of the two-TBF run (seed 41, `c = (1, 0)`, 400 steps of
Δt = 2), reported, not gated (the bar against the grid is #5005's, with
spawning). The hybrid mode's population is the Mulliken share
(`note.md` §10); its same-state block is beside it.

| mode | lower | upper | norm drift |
| --- | --- | --- | --- |
| `Vector` | 1.34e-7 | 0.99999987 | 1.2e-14 |
| `Overlap` | 5.7e-8 | 0.99999994 | 1.2e-14 |
| `Hybrid` | −6.6e-5 (block 4.8e-5) | 1.000066 (block 1.000181) | 2.4e-6 |

Two TBFs this far apart transfer almost nothing in any mode. The hybrid
mode's lower population is of the size of `|S_AB|²` (2.7e-4), the share of
A's function that B's non-orthogonal one already holds, not a transfer, and
its Mulliken share goes slightly negative for it.

## Spawning in the hybrid mode (`cargo run --release --locked --bin hybrid`; #5005)

Section 9's spawning in mode `Hybrid` (`note.md` §11), through the same
loop (`run::run`, with #4991's back-propagation and repeated spawning):

- **Criterion:** a TBF watches `|G_IJ|`, its own step generator
  `G = Ũ Ũ̇ᵀ` (#5003, #5004), in place of `|τ̄_IJ|` or `|d_IJ · v|`, with
  the same `Λ_spawn = 1e-3`.
- **The child's `U`** is its parent's at the spawn point (the same diabats,
  `Ũ` in the same sign convention), carried back with the child along its
  back-propagation (`spawn::back_propagate`, `Basis::add_with_frame`).
- **The child's momentum:** along the gradient difference by default
  (**choice**). `∇E_I` is the parent's and `∇E_J` the child's own start's,
  so a spawn asks the backend for nothing more and for no coupling vector.
  The `d̂_IJ` direction is the comparison, at one extra evaluation per
  attempt.
- **The run entry** is `run::ensemble` with `Settings::mode = Hybrid` and
  `Settings::property`, as for the other modes. The seeded set's samples run
  at once on a `rayon::ThreadPool` the caller passes in (`run::pool`),
  collected by index, and so do the hybrid bases' pair loops. `run::Counted`
  counts each run's evaluations.

`src/bin/hybrid.rs` runs `cut`'s setup: the grid reference's packet (upper
state, x = −4, p = 20, α = 0.5), 50 samples, seed 4961, dt = 1, read out at
t = 900. That is #4991's run, and the population bar is the one it holds mode
`Overlap` to, `|lower − grid| ≤ 0.05` (`src/bin/cut.rs`, `BAR`). About 3 s
in release on 4 cores, all 16 ensembles.

Measured (2026-12-23). "evals" is the electronic-structure evaluations a run
makes, the initial TBF's included; "d-evals" is those that ask for a coupling
vector (both means over the 50 runs). "TBFs" is the final count over the
runs. Every run spawns once.

| cut | grid | mode | ε | direction | lower | Δ grid | Δ `Overlap` | TBFs | evals | d-evals |
|---|---|---|---|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | – | ∇ΔE | 0.4296 | −0.0853 | +0.0003 | 2 | 3181.5 | 2902.8 |
| wide | | `Vector` | – | d | 0.4296 | −0.0853 | +0.0003 | 2 | 3182.5 | 2903.8 |
| wide | | `Overlap` | – | ∇ΔE | 0.4293 | −0.0856 | 0 | 2 | 2526.3 | 0 |
| wide | | `Overlap` | – | d | 0.4293 | −0.0856 | 0 | 2 | 2527.3 | 416.3 |
| wide | | `Hybrid` | 0 | ∇ΔE | 0.4299 | **−0.0850** | +0.0006 | 2 | 2526.3 | 0 |
| wide | | `Hybrid` | 0 | d | 0.4299 | −0.0850 | +0.0006 | 2 | 2527.3 | 416.3 |
| wide | | `Hybrid` | 0.05 | ∇ΔE | 0.4494 | −0.0655 | +0.0201 | 2 | 2551.0 | 0 |
| wide | | `Hybrid` | 0.05 | d | 0.4494 | −0.0655 | +0.0201 | 2 | 2552.0 | 425.4 |
| narrow | 0.9738 | `Vector` | – | ∇ΔE | 0.9649 | −0.0089 | +0.0001 | 2 | 2512.7 | 2383.2 |
| narrow | | `Vector` | – | d | 0.9649 | −0.0089 | +0.0001 | 2 | 2513.7 | 2384.2 |
| narrow | | `Overlap` | – | ∇ΔE | 0.9648 | −0.0090 | 0 | 2 | 1931.4 | 0 |
| narrow | | `Overlap` | – | d | 0.9648 | −0.0090 | 0 | 2 | 1932.4 | 193.2 |
| narrow | | `Hybrid` | 0 | ∇ΔE | 0.9646 | **−0.0091** | −0.0001 | 2 | 1931.4 | 0 |
| narrow | | `Hybrid` | 0 | d | 0.9646 | −0.0091 | −0.0001 | 2 | 1932.4 | 193.2 |
| narrow | | `Hybrid` | 0.05 | ∇ΔE | 0.9740 | +0.0002 | +0.0092 | 2 | 1977.6 | 0 |
| narrow | | `Hybrid` | 0.05 | d | 0.9740 | +0.0002 | +0.0092 | 2 | 1978.6 | 210.7 |

The standard error is 0.0024 on the wide cut and 0.0002 on the narrow one in
every row.

**The bar** (bold rows: `Hybrid`, ε = 0, the gradient difference):
- **Narrow cut:** met, −0.0091.
- **Wide cut:** not met, −0.0850. Mode `Overlap` misses it by −0.0856 in the
  same run (section "Spawning on the cut"). The hybrid mode is within 6e-4
  of it on both cuts, so it inherits that result rather than adding an
  error of its own. The cause is #4991's diagnosis: the zeroth-order
  saddle-point evaluation. The hybrid mode's bra-ket average of `W` is
  zeroth order too (`note.md` §10).

**Conservation** holds in every run of every row:
- each child's classical energy equals its parent's within 8.3e-17
  (bar 1e-10);
- the back-propagation stays within 0.50 of its Verlet estimate;
- the norm stays within the integrator's bound plus 1e-12. `S` couples the
  states in this mode, so the drift is the integrator's (7.7e-7 wide and
  3.2e-6 narrow), not rounding; modes `Vector` and `Overlap` keep 1.8e-14
  with one TBF per state.

Not gated, from the same output:
- **The two directions** give the same population to every printed digit
  on the cut, as they must (`note.md` §9). They differ only in what they
  ask of the backend: with the gradient difference the hybrid mode's run
  asks for no coupling vector, and needs exactly mode `Overlap`'s
  evaluations. With `d̂`, each spawn attempt asks for one. Repeated spawning
  re-attempts at each point of the coupling region until the cap refuses
  it, about 416 attempts a run on the wide cut and 193 on the narrow.
  Mode `Vector` asks for `d` at every TBF step as well.
- **At ε = 0.05** the quasi-diabats turn by about ε over the passage
  (#5003). The extra coupling this adds moves the lower state up by 0.020
  on the wide cut and 0.009 on the narrow one. It is a change of the
  dynamics by the diabats' error, not a better answer; at ε = 0 the
  diabats are exact.

`cargo test --locked` (`run::tests`, in debug) checks:
- the conservation bars and the single passage spawn on milestone 94's
  reduced ensemble (4 samples, dt = 2), both cuts and both directions, with
  no coupling vector asked for along the gradient difference;
- the child's `Ũ` against its parent's at the spawn, within 1e-12;
- the seeded set on a 1-thread and a 4-thread pool, which give the same bits;
- the population bar in the run above, on the narrow cut (the wide cut's row
  is printed: the bar is unmet there, as in mode `Overlap`).

## The hybrid mode on the cone (`cargo run --release --locked --bin cone`; #5006)

`src/bin/cone.rs` runs #5005's hybrid mode through the same call as the other
two modes (`run::ensemble`, `Settings::mode = Hybrid`, `Settings::property`).
It uses milestone 94's run unchanged: the grid reference's packet at each
offset, 50 samples, seed 4962, dt = 1, readout t = 600. In one run it prints
mode `Hybrid` at `ε = 0` along the three directions, and at `ε = 0.05` along
the gradient difference, beside modes `Vector` and `Overlap`. The modes'
rows of milestone 94 come out of it to every printed digit.

Measured (2026-12-23), lower-state population against the grid. "TBFs" is
the final count over the runs. "evals" and "d-evals" are the
electronic-structure evaluations a run, and those asking for a coupling
vector, means over the 50 runs.

| offset | grid | mode | ε | direction | lower | Δ grid | ±stderr | TBFs | evals | d-evals |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5812 | `Vector` | – | d | 0.4291 | −0.1520 | 0.051 | 10–40 | 71863.6 | 41102.4 |
| 0 | | `Overlap` | – | d | 0.4285 | −0.1526 | 0.051 | 10–41 | 39733.0 | 2097.5 |
| 0 | | `Hybrid` | 0 | d | 0.4271 | **−0.1540** | 0.051 | 10–41 | 9667.0 | 2097.5 |
| 0 | | `Vector` | – | ∇ΔE | 0.4783 | −0.1028 | 0.049 | 2–29 | 37628.5 | 21994.3 |
| 0 | | `Overlap` | – | ∇ΔE | 0.4768 | −0.1043 | 0.049 | 2–29 | 22946.9 | 0 |
| 0 | | `Hybrid` | 0 | ∇ΔE | 0.4680 | **−0.1131** | 0.049 | 2–29 | 5965.1 | 0 |
| 0 | | `Hybrid` | 0.05 | ∇ΔE | 0.4676 | −0.1136 | 0.049 | 2–30 | 5900.7 | 0 |
| 0 | | `Hybrid` | 0 | P | 0.4494 | −0.1318 | 0.051 | 2–9 | 3627.9 | 0 |
| one width | 0.4234 | `Vector` | – | d | 0.3429 | −0.0805 | 0.051 | 10–45 | 83397.5 | 46855.0 |
| one width | | `Overlap` | – | d | 0.3429 | −0.0805 | 0.051 | 10–44 | 46412.4 | 2352.6 |
| one width | | `Hybrid` | 0 | d | 0.3417 | −0.0817 | 0.051 | 10–44 | 10495.5 | 2352.6 |
| one width | | `Overlap` | – | ∇ΔE | 0.3824 | −0.0409 | 0.052 | 2–36 | 29575.7 | 0 |
| one width | | `Hybrid` | 0 | ∇ΔE | 0.3753 | −0.0480 | 0.051 | 2–36 | 6839.7 | 0 |
| one width | | `Hybrid` | 0.05 | ∇ΔE | 0.3804 | −0.0430 | 0.052 | 2–29 | 6471.3 | 0 |
| three widths | 0.0344 | `Vector` | – | d | 0.0187 | −0.0157 | 0.009 | 18–45 | 118103.9 | 63527.9 |
| three widths | | `Overlap` | – | d | 0.0189 | −0.0155 | 0.009 | 18–45 | 66314.8 | 3198.1 |
| three widths | | `Hybrid` | 0 | d | 0.0188 | −0.0155 | 0.009 | 18–45 | 13292.4 | 3198.1 |
| three widths | | `Overlap` | – | ∇ΔE | 0.0285 | −0.0059 | 0.012 | 17–38 | 47816.8 | 0 |
| three widths | | `Hybrid` | 0 | ∇ΔE | 0.0271 | −0.0073 | 0.012 | 17–38 | 9429.0 | 0 |
| three widths | | `Hybrid` | 0.05 | ∇ΔE | 0.0289 | −0.0055 | 0.012 | 17–33 | 8394.4 | 0 |

The binary prints every mode and direction at every offset. The rows left
out above are in its output.

**The bar** (the bold rows: `ε = 0`, offset 0). Milestone 94's cone
estimate, `|lower − grid| ≤ 0.05`, is reported, not gated: #4991 closed with
the wide cut's bar unmet, and mode `Overlap` misses this one on the cone by
−0.153 (section "Spawning on the cone"). The hybrid mode is reported against
the same estimate, in the same run, and it misses it by the same margin:
- **Direction d:** −0.1540, against −0.1526 for `Overlap`.
- **Gradient difference:** −0.1131, against −0.1043 for `Overlap`.

The cause is milestone 94's: the zeroth-order saddle-point evaluation, of
which the hybrid mode's bra-ket average of `W` is another zeroth-order form
(`note.md` §10). Along the gradient difference the hybrid mode stays 0.007
to 0.009 below `Overlap` at offsets 0 and one width. That is under a fifth
of the sampling error, but the samples are the same ones, so the difference
is the two zeroth-order forms of the same-state block. These runs carry up to
29 TBFs, and the hybrid mode averages the two centres' energies where the
other modes take the centroid's. The difference does not show on the cuts,
which keep one TBF per state.

**Evaluations.** The hybrid mode makes no centroid evaluation, for a
same-state pair as much as for a cross-state one. On the cone, along d and
the gradient difference, that is 3.8 to 5.1 times fewer evaluations than
mode `Overlap` and 6.3 to 8.9 times fewer than `Vector`. Along `P`, with
fewer TBFs, it is 1.3 to 1.6 times fewer than `Overlap`. Along the gradient difference it asks for no coupling vector at
all. On the cuts its count equals `Overlap`'s, since each cut run keeps one
TBF per state.

**Alignment.** #4997's alignment (`track::align` in each TBF's
`diabatic::Frame`, and the step generator) refused nowhere. The binary
reports any refusal as its row ("alignment and other refusals: 0").

**The tracked `U` through the intersection** (offset 0, `ε = 0`, directions
d and gradient difference). For each run's initial TBF the binary forms
`R = D Ũ(600)ᵀ Ũ(0) Dᵀ`, where `D = V U` is the TBF's tracked diabats on the
model's basis. `R` is the rotation that takes the TBF's adiabats at t = 0 to
those at the readout. It is free of the backend's signs, of the TBF's
convention and of the diabats' signs.
- **Diabats:** `D(600) = D(0)` within 2.2e-16 on every run. The tracking
  carried the diabats through unchanged, sign included.
- **Turn:** `U` turns by `±π/2` (`det R = 1` within 1.1e-15). The turn falls
  short of `π/2` by up to 0.38, the adiabats' remaining mixing at the
  readout point.
- **The geometric phase:** the sign of the turn is opposite to the side of
  the intersection the centre passed on all 50 runs (25 each way; the
  closest pass is at |y| = 0.012). So the tracked sign carries it. The two
  halves of the packet end on the same diabat with opposite signs in their
  TBFs' conventions.
- **What the hybrid mode does with it:** the runs are averaged rather than
  interfered, one initial TBF each, so this sign does not reach the density.
  The opposite-sides table has the hybrid mode's columns too, and it has no
  node behind the intersection (0.851 of its largest value at y = 0, beside
  `Vector`'s 0.847 and the grid's 0.000).

**Conservation** holds on every run of every row:
- each child's energy equals its parent's within 1.1e-16;
- the back-propagation stays within 0.52 of its Verlet estimate;
- every norm stays within the integrator's bound plus 1e-12. The hybrid
  mode's drift reaches 2.3e-4 (one width, direction d), the integrator's,
  since `S` couples the states in this mode.

**Thread count.** The binary runs the hybrid mode's seeded set (offset 0,
`ε = 0`, the gradient difference, all 50 samples at dt = 1) on a 1-thread and
a 4-thread pool, and compares populations, evaluations, spawns, amplitudes,
frames and norm drifts bit for bit. It prints "identical" and asserts it. In
debug, `cargo test --locked` checks the same thing on a reduced set (the first
3 of the 50 samples, dt = 2; the cone binary's
`hybrid_cone_seeded_set_is_independent_of_thread_count`).
