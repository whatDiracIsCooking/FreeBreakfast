# aims — adiabatic multiple spawning

`fb-aims` is adiabatic multiple spawning (AIMS) on the host, strictly
adiabatic: trajectory basis functions (TBFs) on adiabatic states, coupled by
`Coupling::Vector` (the nonadiabatic coupling vector `d_IJ` at the pair's
centroid, or over a Gauss–Hermite quadrature) or `Coupling::Overlap` (the
step overlap by norm-preserving interpolation). Plain Rust on crates.io
(`num-complex`, `rand`, `rand_chacha`, `rustfft`, `rayon`, `serde`, `toml`), with no
free-breakfast code, no GPU, no CMake, no submodule and no Python. Atomic
units throughout; every random draw is seeded.

It was copied from [`experimental/dynamics`](../dynamics/README.md) (the toy
of milestones 94 and 96) at its head, 58b1064, for milestone 97, which drives
it from a real electronic-structure code. The crate links nothing and knows
no Python: electronic structure is the `electronic::Electronic` trait, and
`electronic::Surrogate`, over the toy's two-state linear-vibronic cone
(`model::Cone`, and its 1D cuts `model::Cut::WIDE` and `Cut::NARROW`), and
`lvc::LvcSurrogate`, over a linear-vibronic model of N states ("A
linear-vibronic model of N states" below), are its implementations here. `experimental/dynamics` is unchanged and stays
those milestones' record.

The working equations are the toy's,
[`experimental/dynamics/note.md`](../dynamics/note.md), not copied: every
`note.md §n` in the doc comments here means that file. The toy's README
holds the measurements behind each module (the grid reference's checks, the
spawning study on the cut and the cone, the quadrature, the verdict); they
hold here unchanged, since the code paths below are the same.

## What was kept

The modules `gaussian`, `trajectory`, `basis`, `spawn`, `run`, `quadrature`,
`electronic`, `model` and `grid`, with their tests, and the binaries `cut`,
`cone` and `saddle` (`cargo run --release --locked --bin <name>`). The table
of items is the toy's ("dynamics — adiabatic multiple spawning on a model
cone"), less what is dropped below.

## What was dropped, and why

The toy's third coupling mode, `Coupling::Hybrid` (`note.md` §10, §11:
adiabatic TBFs whose elements are taken through each TBF's tracked
quasi-diabats), and everything that existed only for it: `Basis::hybrid`,
`Basis::frames`, `Basis::diabats`, `Basis::add_from` and
`Basis::add_with_frame`; the hybrid arms of `spawn::strength`,
`spawn::back_propagate` (which now returns the TBF and its `Back` alone,
with `trajectory::Error`) and `run::run`; `run::Settings::property`; the
modules `diabatic` and `property`; the binary `hybrid`; and the dependency
`fb-diabatization-toy` with the `contracts` patch it needed. `run::alone`
no longer takes a pool: only the hybrid basis's pair loops ran on it.

The hybrid mode is the toy's quasi-diabatic experiment, and its diabats came
from a closed-form property of the model; this crate is the adiabatic
baseline a real backend drives through `Electronic`, which returns energies,
gradients, `d_IJ` and state overlaps and nothing a diabatization needs.
Dropping it also takes the workspace crates `fb-diabatization-toy` pulled in
out of the build.

**Tests:** the toy has 64 (`cargo test --locked`); this crate keeps **48**
and drops **16** with the hybrid mode: `diabatic`'s 5, `property`'s 2, and
the hybrid tests of `basis` (4) and `run` (5, among them
`quadrature_is_refused_in_the_hybrid_mode`, whose refusal went with the
mode). Of the 48, one is changed: the `cone` binary's thread-count check ran
the seeded set in mode `Hybrid` and now runs it in mode `Vector` along `d`
(`cone_seeded_set_is_independent_of_thread_count`), the only check left that
the ensemble does not depend on the pool's thread count. The `cone`
binary's hybrid rows and its tracked-`U` section went with the mode; its
other rows are the toy's.

## Masses: one per coordinate

A real molecule's coordinates carry different masses, so every place the
toy took one nuclear mass `m` takes one per coordinate, `masses: &[f64]` of
length D (#5183): `Tbf::new` and `Tbf::continuing` (`Tbf::masses`),
`Pair::kinetic` (`−Σ_k ∂_k²/2m_k`), the Verlet step and the TBF's velocity
`P_k/m_k`, the `Vector` coupling's `−Σ_k d_k w_k/m_k` and strength
`|Σ_k d_k P_k/m_k|`, `spawn::adjust` and the Verlet estimate
`spawn::Back::verlet_bar`, and `run::alone`. There is no scalar form beside
it: the models keep their one mass (`Diabatic::mass`), and `run::ensemble`
and the binaries pass it as a constant vector. `run::wigner` takes none: a
frozen Gaussian's Wigner distribution does not depend on the mass.

`adjust` and the Verlet estimate are written in the ratios `m₀/m_k` to the
first coordinate's mass, and the coupling's node sums are divided by each
coordinate's mass after the sum, so that at one mass in one coordinate the
arithmetic is the toy's operation for operation: the `cut` binary's 78
printed lines are identical to its run before the change.

## A linear-vibronic model of N states (`model::Lvc`, `lvc::LvcSurrogate`)

`model::Lvc` is `W(r) = ½ rᵀ K r · 1 + W0 + Σ_k r_k W1_k` over N diabatic
states and D coordinates, a mass per coordinate (#6212), built in code by
`Lvc::new`, from a `Cone`, or from a TOML file by `Lvc::read`: `masses` (D),
`k` (D × D), `w0` (N × N) and `w1` (D matrices N × N), atomic units, every
matrix written whole and exactly symmetric, an unknown key refused. The
type's documentation has an example file, and how a published model in
dimensionless coordinates is written as one.

`lvc::LvcSurrogate` is it behind `Electronic`, `Overlaps` and `Persist`, with
`Surrogate`'s random signs, over the cyclic Jacobi of `initial`. It is driven
through `run::alone` and `run::run` with `Lvc::masses`; `run::ensemble` takes
a two-state `Diabatic` of one mass, which it is not. `grid` takes any `Lvc` of
up to four coordinates (the next section). Its checks,
2026-12-24 (`cargo test --release --locked --lib lvc -- --nocapture`):

| Check | Measured | Bar |
|---|---|---|
| `Cone` as an `Lvc` against `Surrogate<Cone>`, 400 seeded pairs of points: energies | 2.1e-17 | 1e-13 |
| … gradients | 6.9e-18 | 1e-13 |
| … couplings | 3.3e-16 | 1e-13 |
| … overlaps | 3.3e-16 | 1e-13 |
| N = 3, D = 4, 100 points: gradients against central differences of the energies | at most 0.06 of the bar | the difference's truncation bound |
| … `d_IJ` (up to 0.59) against central differences of the overlap | at most 0.03 of the bar | the difference's truncation bound |
| One TBF at masses (2000, 500, 1000, 4000), 400 steps of 2: energy excursion | 5.1e-7 | 1.7e-6, its Verlet estimate |

## The grid on N states and up to four coordinates (`grid`)

`grid::Wavepacket` propagates any `Lvc`, a `Cone` or a `Cut` among them, on
one to four axes, a mass each (#6224). A kinetic step is one pass per axis (a
line's FFT, its phases, the inverse), the half steps between two potential
steps are taken as one, and all of it runs on the caller's `rayon` pool
(`run::pool(n).install`), the same to the bit on any thread count. The edge is
checked once a step, at its middle, and at the readout. `Snapshot` holds the N
adiabatic and diabatic populations, and `Wavepacket::autocorrelation` is
`⟨ψ(0)|ψ(t)⟩`, the initial state made again and not kept.

`grid::bytes(states, axes)` counts the memory, `16 (N + 1 + N(N + 1)/2)` bytes
a point, and a grid over `grid::MEMORY_CAP`, 4 GiB, is refused with its size
before anything is allocated. Checks, 2026-12-24
(`cargo test --release --locked --lib grid -- --nocapture`):

| Check | Measured | Bar |
|---|---|---|
| Lower population against the two-state grid it replaces: cuts at t = 900 | 2.2e-14 (wide), 2.6e-14 (narrow) | 1e-10 |
| … the cone at t = 500, through the intersection and at offset 0.5 | 1.2e-14, 6.6e-15 | 1e-10 |
| 3 oscillators after one period, 32 and 64 steps: distance from the start | 6.176e-2, 1.525e-2 (ratio 4.05) | 1 % of the splitting error's closed form, 6.167e-2 and 1.524e-2 |
| 4 oscillators, the same | 1.0860e-1, 2.6805e-2 (ratio 4.05) | 1 % of 1.0851e-1 and 2.6797e-2 |
| 3 states on 3 axes and 2 on 4, uncoupled axes: populations, moments, energy, autocorrelation against the axes alone | within the bar | 1e-10 |

Two states on four axes, one run of 4 threads on a container shared with other
builds (load 8 on 4 cores, so an upper bound, and no measure of the scaling):

| Points | Memory | Setup | A step | `observe` | `autocorrelation` |
|---|---|---|---|---|---|
| 32⁴ | 0.10 GB | 0.6 s | 0.11 s | 0.25 s | 0.21 s |
| 48⁴ | 0.51 GB | 2.7 s | 0.50 s | 1.2 s | 1.1 s |
| 64⁴ | 1.61 GB | 7.4 s | 1.4 s | 3.6 s | 3.5 s |

## Pyrazine on the grid (`bath grid`, `models/pyrazine.toml`)

The two-state, four-mode linear-vibronic model of pyrazine's S1 and S2, the
model with a bath that the cone is not (#6243). Its parameters are typed, in eV
as printed, from Table I of X. Feng, H. H. S. Chan and D. P. Tew,
[arXiv:2506.08609v3](https://arxiv.org/abs/2506.08609), who take them from
Krempl et al. (1994) and Worth, Meyer and Cederbaum (1996); those two were not
opened. `Lvc::read` takes such a table with `unit = "eV"` and `omega` in place
of `masses` and `k`. The packet is the ground state's Gaussian at Q = 0.

**Two starts.** `grid::Wavepacket::new` starts on the upper adiabatic state,
which follows r; `Wavepacket::frozen` starts on that state's eigenvector at the
packet's centre, one constant vector, here diabatic S2. The second is the
literature's vertical excitation and what a mode `Crude` TBF stands for; the
first is what a TBF of modes `Vector` and `Overlap` stands for. Each mode is set
against its own.

```bash
cargo run --release --locked --bin bath -- grid frozen --threads 2     # 24 min
cargo run --release --locked --bin bath -- grid adiabatic --threads 2  # 15 min
cargo run --release --locked --bin bath -- starts                      # the table below
```

The curves are kept in `models/pyrazine-grid-frozen.txt` and
`pyrazine-grid-adiabatic.txt`, 63 rows over 120 fs. The largest change under
each refinement, 2026-12-24, bar 1e-3 on the populations:

| Start | Refinement | S1 | lower adiabatic | C(t) | over |
|---|---|---|---|---|---|
| frozen, 64 × 36 × 30 × 54, dt = 20 | half the step | 8.6e-4 | 2.9e-4 | 3.7e-3 | 120 fs |
| | 84 × 48 × 40 × 72 points | 4.2e-10 | 7.3e-4 | 1.5e-10 | 120 fs |
| adiabatic, 80 × 46 × 38 × 68, dt = 20 | half the step | 2.3e-4 | 3.0e-4 | 9.7e-4 | 23 fs |
| | 108 × 62 × 50 × 90 points | 1.8e-7 | 1.2e-6 | 2.9e-7 | 3.9 fs |

The frozen curve kept is the half-step run, the adiabatic one the base run. The
lower adiabatic population converges slower in the points than S1 because the
adiabatic states are not smooth at the intersection.

**The adiabatic curve is the weaker reference.** Its start's state jumps behind
the intersection seam, 3.2 from the centre, so its momenta fall off only as a
power and some reach the edge of any box. In the frozen start's box the edge
check (1e-8) refuses it at 3.6 fs (let go on, it has 1e-7 there by 15 fs); in a box a
quarter wider at the same spacing it passes for the whole 120 fs, and up to
23 fs the populations in the two boxes agree to six decimals. More points in
the wider box hold more of those momenta and are refused at 5.1 fs, so past
3.9 fs its convergence in the points is not shown.

| t (fs) | S1: frozen | adiabatic | lower: frozen | adiabatic | \|C\|: frozen | adiabatic |
|---|---|---|---|---|---|---|
| 0.0 | 0.0000 | 0.0191 | 0.0191 | 0.0000 | 1.0000 | 1.0000 |
| 19.4 | 0.3582 | 0.3427 | 0.5851 | 0.5707 | 0.0264 | 0.0286 |
| 38.7 | 0.7573 | 0.7503 | 0.8536 | 0.8478 | 0.0494 | 0.0504 |
| 58.1 | 0.8515 | 0.8514 | 0.9299 | 0.9271 | 0.1406 | 0.1438 |
| 77.4 | 0.7407 | 0.7352 | 0.9240 | 0.9211 | 0.0137 | 0.0122 |
| 96.8 | 0.7495 | 0.7431 | 0.8983 | 0.8945 | 0.0907 | 0.0946 |
| 116.1 | 0.8023 | 0.7957 | 0.9150 | 0.9112 | 0.0444 | 0.0496 |
| largest difference | 0.0463 (at 1.9 fs; 0.0143 past 23 fs) | | 0.0265 (at 1.9 fs; 0.0093 past 23 fs) | | 0.0405 (of C) | |

On the cone and the cuts the two starts end closer, their lower populations at
the binaries' own readouts:

| Model | \|⟨adiabatic\|frozen⟩\| at t = 0 | adiabatic | frozen |
|---|---|---|---|
| wide cut, t = 900 | 0.99992 | 0.5149 | 0.5149 (+1.6e-5) |
| narrow cut, t = 900 | 1.00000 | 0.9738 | 0.9738 (−5.5e-6) |
| cone, offset 0, t = 600 | 0.99597 | 0.5812 | 0.5869 |
| cone, one width | 0.99609 | 0.4234 | 0.4271 |
| cone, three widths | 0.99688 | 0.0344 | 0.0395 |

### The engine on pyrazine (`bath samples`, `bath swarms`)

```bash
cargo run --release --locked --bin bath -- samples --mode crude --threads 2   # 18 min
cargo run --release --locked --bin bath -- samples --mode vector --threads 2  # 5 min; overlap 7
cargo run --release --locked --bin bath -- swarms --mode crude --threads 2    # 25 min
cargo run --release --locked --bin bath -- swarms --mode vector --threads 2   # 22 s; overlap 4 min
```

The same excitation in the engine over the same 120 fs (2026-12-24), every
setting fixed before a result was read, but for the swarms' sets (below) and the
second refusal rule, added on #6238's finding on the wide cut:

- **`samples`:** 100 Wigner samples (seed 6243), one TBF on the upper state
  each, at most 20 TBFs a run, the mean of the runs that reach 120 fs.
- **`swarms`:** one amplitude vector over 9 or 33 TBFs drawn at half the
  packet's spread (0.992 and 0.998 of its norm in mode `Crude`), at most 60
  TBFs a run; one draw, so a row has no error bar.
- **All:** dt = 5, spawning along `d` at the default threshold, back-propagated
  and repeated, `Propagator::Orthonormal` with the cut 1e-6, elements at the
  centroid; mode `Crude` with the model's curvature (`Basis::with_curvature`).
- **Refusal:** `span` is `Spawning::span`, #6232's refusal of a child by its
  projection onto the whole basis; `own state` its refusal by the TBFs on its
  own state alone, the other modes' rule.

The populations are read from the wavefunction at drawn points, as the grid's
are, and not from the engine's shares; the drawing's error is about 0.004 for a
swarm. Each cell is the root mean square over the 63 times against the frozen
curve, then against the adiabatic one; a mode's own reference is in bold. The
two curves themselves differ by 0.046 in S1 and 0.027 in the lower state at
most, so which one is read changes no ordering here.

| Run | S1 | lower adiabatic | \|C\| | children made | first ones refused | repeated refused | smallest eigenvalue of `S` | to 120 fs |
|---|---|---|---|---|---|---|---|---|
| `Crude`, 100 samples, span | **0.047** / 0.042 | **0.061** / 0.059 | - | 1827 | 947 | 30095 | 4.0e-2 | 98 of 100 |
| `Crude`, 100 samples, own state | **0.053** / 0.049 | **0.071** / 0.069 | - | 1851 | 998 | 24186 | 4.0e-2 | 99 of 100 |
| `Vector`, 100 samples | 0.165 / **0.162** | 0.249 / **0.245** | - | 1281 | 689 | 17244 | 3.9e-2 | 69 of 100 |
| `Overlap`, 100 samples | 0.172 / **0.169** | 0.261 / **0.256** | - | 1806 | 962 | 23631 | 3.8e-2 | 97 of 100 |
| `Crude`, swarm of 9, span | **0.215** / 0.210 | **0.224** / 0.220 | **0.047** / 0.046 | 51 | 57 | 1596 | 1.5e-2 | yes |
| `Crude`, swarm of 9, own state | **0.068** / 0.064 | **0.049** / 0.053 | **0.042** / 0.044 | 51 | 39 | 919 | 1.5e-2 | yes |
| `Crude`, swarm of 33, span | **0.370** / 0.365 | **0.422** / 0.418 | **0.071** / 0.070 | 27 | 74 | 1706 | 2.3e-4 | yes |
| `Crude`, swarm of 33, own state | **0.248** / 0.243 | **0.282** / 0.278 | **0.041** / 0.042 | 27 | 41 | 494 | 2.3e-4 | yes |
| `Vector`, swarm of 9 | 0.051 / **0.059** | 0.089 / **0.074** | 0.150 / **0.159** | - | - | - | - | refused at 17.7 fs, `CentroidSign`; the rows up to there |
| `Vector`, swarm of 33 | 0.029 / **0.026** | 0.043 / **0.024** | 0.126 / **0.123** | - | - | - | - | refused at 13.2 fs, `CentroidSign`; the rows up to there |
| `Overlap`, swarm of 9 | 0.122 / **0.121** | 0.177 / **0.172** | 0.075 / **0.079** | 51 | 39 | 919 | 1.3e-2 | yes |
| `Overlap`, swarm of 33 | 0.385 / **0.381** | 0.605 / **0.601** | 0.058 / **0.058** | 27 | 34 | 443 | 1.5e-4 | yes |
| `Crude`, swarm of 9, span, no curvature | **0.228** / 0.223 | **0.248** / 0.244 | **0.045** / 0.044 | 51 | 57 | 1596 | 1.5e-2 | yes |
| `Crude`, swarm of 9, span, dt = 2.5 | **0.217** / 0.212 | **0.226** / 0.223 | **0.048** / 0.048 | 51 | 57 | 3150 | 1.5e-2 | yes |

The norm projected out is 0 in every run. Largest differences from the mode's
own reference: samples 0.094 and 0.125 (`Crude`, span), 0.105 and 0.138 (own
state), 0.270 and 0.324 (`Vector`), 0.281 and 0.336 (`Overlap`) in S1 and the
lower state; swarms of 9 0.330 and 0.357 (span), 0.182 and 0.114 (own state),
0.224 and 0.360 (`Overlap`).

| t (fs) | grid, frozen | `Crude` samples, span | own state | swarm of 9, span | own state | grid, adiabatic | `Vector` samples | `Overlap` samples | its swarm of 9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.019 | 0.020 | 0.020 | 0.017 | 0.017 | 0.000 | 0.000 | 0.000 | 0.000 |
| 19.4 | 0.585 | 0.565 | 0.566 | 0.508 | 0.682 | 0.571 | 0.353 | 0.395 | 0.210 |
| 38.7 | 0.854 | 0.816 | 0.815 | 0.541 | 0.907 | 0.848 | 0.601 | 0.589 | 0.679 |
| 58.1 | 0.930 | 0.847 | 0.834 | 0.586 | 0.921 | 0.927 | 0.627 | 0.607 | 0.692 |
| 77.4 | 0.924 | 0.808 | 0.794 | 0.786 | 0.864 | 0.921 | 0.630 | 0.628 | 0.723 |
| 96.8 | 0.898 | 0.840 | 0.826 | 0.718 | 0.890 | 0.894 | 0.644 | 0.629 | 0.771 |
| 116.1 | 0.915 | 0.858 | 0.841 | 0.744 | 0.910 | 0.911 | 0.645 | 0.630 | 0.770 |

Lower adiabatic population; the samples' standard errors are 0.010 to 0.022 in
mode `Crude`, up to 0.037 in the others.

**What it shows.**

- **Mode `Crude` is nearer the grid than the other two** with samples, by a
  factor of 3 to 4 in both populations. It still leaves the lower state 0.06 to
  0.12 short from 58 fs on, five of its standard errors or more.
- **The refusal rule matters to a swarm and hardly to one TBF.** Without the
  other states' TBFs in the test the swarm of 9 is three to five times nearer in
  both populations, and that of 33 by a third; this is what the wide cut
  suggested (#6238). With samples the shipped rule is the nearer by 0.007 and
  0.010, less than one standard error. Under `span` a swarm in mode `Crude` is
  also further off than one of 9 in mode `Overlap`; under `own state` it is nearer.
- **More initial TBFs are not better here.** Every swarm reaches its cap, and 33
  members leave room for 27 children where 9 leave 51. None is converged in
  the count of TBFs.
- **Mode `Vector` often cannot finish.** 31 of 100 samples and both swarms stop
  where the sign of a pair's state at its centroid is undecided
  (`CentroidSign`); its mean is over the 69 that did not, which are not a fair
  draw. `Overlap` asks for no such sign between states and loses 3, `Crude` 1 or
  2, each at a TBF whose state turns whole in one step.
- **The curvature** is worth 0.013 in S1 and 0.024 in the lower state, and half
  the step 0.002 and 0.003, both on the swarm of 9 under `span`, whose error is
  mostly the rule's.

**The autocorrelation function** is compared for the swarms alone, as
`⟨ψ_0|Ψ(t)⟩` over Ψ's norm. An average over samples has none to set against the
grid's: each run overlaps its own Gaussian and not the packet, and the phases
between the runs, which C is made of, are not there. Past 20 fs the grid's
|C| is at most 0.19 (at 31 fs), so an error of 0.04 is not small: at 58 fs, in
its second recurrence, it is 0.141, and 0.107 in the best row (9, own state) and
0.291 under `span`. C with its phase is worse: the largest |ΔC| is 0.25 and 0.43 in
those two, and 0.86 and 1.38 in mode `Overlap`'s, whose elements at the centroid
leave out the curvature over a TBF's width, a constant energy of `Σω/4` that
turns C.

**The refused swarms.** The sets first fixed were the packet's lattices of 1,
17 and 33 TBFs, and 33 drawn. All the lattices stop, in every mode and under
both rules, at 17.9, 12.1 and 10.8 fs: the model is symmetric in v10a, the
coordinate that couples the states, and a TBF at rest at 0 in it runs through
the intersection itself, where its two states exchange in one step and the
overlap is 0. `run` refuses it at dt = 5 and at 2.5. The 9 drawn were added
when the lattices had stopped, before any swarm's curve was read, and stand for
the lattices of 17 in the rows without the curvature and at half the step.
`swarms` still runs the lattices.

## Evaluations kept across a rebuild

A coupling region's first child goes back to the region's start, and the
run rebuilds the basis from there (`run::run`). On the surrogate that is
free; with a real backend it would repeat every electronic call of the
window. So `run` keeps what it evaluated (#5186): each TBF's step, each
centroid's evaluation, each spawn's two (the direction `d`'s and the
child's start) and each back-propagation's, the returned `Point` and
`Carried` by the TBFs' identities and the point. A TBF's identity is its
initial index, or for a child its parent's identity, its state and the
points it was made at and joined; an index is not one, since a rebuild
drops the children made after it and the next child takes their index. The
rebuilt basis looks each call up and evaluates only what involves the new
child. A lookup returns the stored value, so the run is the uncached one to
the bit, even with the surrogate's random signs (every stored quantity is
fixed to its TBF's convention, and a sign flip is exact). What lies before
the earliest open region's start (a region whose first child is not made
yet), where no rebuild can go back, is dropped after each step.

The cache lives in `run`, around any `Electronic`; `Basis::step` names to it
the TBF or pair of each call through a crate-private trait, and is
unchanged for its callers. A quadrature's node evaluations are not kept. A
repeated spawn refused as overlapped is now counted, `Outcome::overlapped`,
since it costs the direction's evaluation and the count needs it.

`run::tests::kept_evaluations_are_not_repeated` holds it on the wide cut and
on the cone at an offset of one width, both modes, spawning on: no call is
made twice (the same geometry, request and carried point), the count under
`Counted` is exactly the one the run's record gives, and the outcome equals
the uncached run's exactly. On one sample each, at dt = 2 to t = 600:

| model | mode | spawns | back steps | evaluations | uncached |
|---|---|---|---|---|---|
| wide cut | `Vector` | 1 | 71 | 1046 | 1119 |
| cone, one width | `Vector` | 13 | 37 | 5681 | 6303 |
| wide cut | `Overlap` | 1 | 70 | 884 | 956 |
| cone, one width | `Overlap` | 11 | 35 | 2534 | 2775 |

In the `cone` binary (50 samples, dt = 1, t = 600, direction `d`,
centroid elements), the mean evaluations a run fall from the toy's
(experimental/dynamics/README.md, the same code path without the cache) and
the populations are unchanged to the printed digits; its `evals` column is
the one of the binary's output that moves. Measured on 2026-12-23, the run
stopped after the second offset:

| offset | mode | lower | evals, toy | evals, kept |
|---|---|---|---|---|
| 0 | `Vector` | 0.4291 | 71863.6 | 67097.3 |
| 0 | `Overlap` | 0.4285 | 39733.0 | 36880.6 |
| one width | `Vector` | 0.3429 | 83397.5 | 77364.8 |
| one width | `Overlap` | 0.3429 | 46412.4 | 42833.7 |

## Checkpoint and restart (`checkpoint`, `run::start`, `run::resume`)

A run can be stopped and resumed (#5188). `run::start` is `run` writing
into a directory (`run::Files`): a checkpoint every `every` points reached,
and at `stop` if given, where it returns `Ended::Stopped`; `run::resume`
reads the directory's checkpoint and runs on to the readout (or the next
`stop`). The resumed run is the uninterrupted one to the bit.

**What a checkpoint holds:** the settings and state count; the basis (every
TBF's Gaussian, state, masses, couplings, signs, `Point` and `Carried`, the
amplitudes, and the last step's assembled end, which the next step reuses);
each TBF's watch of its coupling to each state (the last three `Λ`, the
region's start) and the regions whose first child is made; the norm's
track; the spawns and refusals so far; the evaluation cache (#5186: the
kept evaluations, the TBFs' and children's identities); the basis of every
point a rebuild can still go back to (from the earliest open region's
start, the same cut as the cache's; `run` now drops the earlier ones, which
nothing read); the output files' lengths; and the backend's own state.

**The backend's part** is `electronic::Persist`, beside `Electronic`: its
`Carried` as bytes out and in (`carried_out`, `carried_in`), and its own
state (`state_out`, `state_in`, none by default). The bytes are opaque to
the run and must read back to the bit. `Surrogate` writes its eigenvectors
as their four floats' bits, and its state as the sign generator's seed,
stream and word position, so a resumed surrogate draws the signs the
uninterrupted one would; `run::Counted` adds its counts.

**The format** (`checkpoint`) is plain text, hand-written, with no
dependency: a header `fb-aims-checkpoint 1`, the body, and a trailer
`end <bytes>` giving the body's length. In the body every field is its name
then its value: a list its length then its items, an option `-` or `+` and
the item, a map its length then its pairs sorted by key (so a checkpoint
is deterministic), a float Rust's `{:e}` (the shortest text that reads back
to the same bits, the infinities included), and the backend's bytes `x`
and their hex. A file with no trailer, or whose trailer disagrees with its
length, is refused as truncated before a field is read; a field out of
place is refused naming it. It is written to `checkpoint.tmp`, synced,
the latest renamed to `checkpoint.previous`, and the new one renamed to
`checkpoint`: two generations are kept, and `run::resume` falls back to the
previous one if the latest is refused, saying so (`run::Resumed`).

**The output** (`populations.txt`, `tbfs.txt` and `amplitudes.txt` in the
same directory): a point is written once it is final, before the earliest
open coupling region's start, since a rebuild may still change what comes
after; the rest at the readout. `populations.txt` has per point `t`, the norm `c†Sc`
and each state's population divided by it; `tbfs.txt` per point and TBF
`t`, its index, state and classical energy, its centre, momentum and the
adiabatic energies at its centre. `amplitudes.txt` (#6218) has a line for
each of `tbfs.txt`'s, in its order, after the header
`# fb-aims-amplitudes 1: t tbf state c_re c_im weight`
(`run::AMPLITUDES_HEADER`), which names the format, its version and its
fields, so a reader refuses any other: the amplitude `c_i` as the run holds
it, not divided by the norm, and the Mulliken weight
`Re(c_i* (S c)_i) / c†Sc` over the whole of `S`. An observable at the TBFs'
centres is averaged with the weights. They sum to 1 at a point and over a
state's TBFs to its population, within 5.6e-16 on the runs of the test
below (2026-12-24, bar 1e-12). A TBF's weight can be negative or above 1
where TBFs of a state overlap. Floats are `{:e}`. A checkpoint records
the files' lengths and a resumed run cuts them back to those before
appending, so a run stopped (or killed) after its checkpoint continues the
same files byte for byte. A checkpoint from before `amplitudes.txt` holds
no length for it, and its run goes on without the file.

`run::tests::a_resumed_run_is_the_uninterrupted_one` is the acceptance: on
the cone at an offset of one width (one sample, seed 4962, dt = 2 to
t = 600, direction `d`, back-propagation and repeated spawning), both
modes, the checkpointed run (every 10 points) equals `run` to the bit; a
run stopped one step before a first child's maximum, two or more steps into
its region (point 247, the region from point 228 in `Vector` and 229 in
`Overlap`; the test checks from the checkpoint that the region is open),
and resumed by a surrogate seeded otherwise, equals it exactly (the
amplitudes, every TBF's Gaussian, point, carried state and signs, the 13
and 11 spawns, the refusals, the norm's drift and bound) and leaves the
same output files byte for byte (302 lines of `populations.txt` and 1016
of each other file in `Vector`, 302 and 886 in `Overlap`). The same stopped run with its latest checkpoint cut to
half by hand is refused naming the file (`truncated: no trailer giving the
body's length`), and the previous generation resumes to the same run and
files. Without the backend's state restored, the test fails at the first
TBF's carried state.

## Centroids, the screen and the cap (#5190)

What a real backend needs of the run, for aims-pyscf's spawning on
ethylene (`experimental/aims-pyscf/README.md`, "Spawning on ethylene").

**Each centroid carries its own electronic history** (`basis`, under
`Elements::Centroid`). A pair's centroid moves with its two TBFs, and an
SA-CASSCF started at the bra's point, half the pair's separation away, can
stall or land elsewhere. So a pair's first call starts from its bra's point
(the lower index: a child's pairs from the parent's), its states' signs the
bra's by the overlap's diagonal at `CENTROID_SIGN` (`note.md` §6, as
before), and every later call starts from the centroid's own last point,
its signs continued by the overlap's diagonal at `ROOT_FLIP`, as a TBF's
step is. A same-state pair's call takes the history too (as its start; it
asks no overlap). The history (geometry, `Carried`, signs and the
element's input there) rides in the basis and its step's cached end, and
in the checkpoint. A step's start rebuilt after a child joins finds each
old pair's history at the same centroid and takes its value there, with
no call. On a model, whose evaluation does not depend on its start, only
the signs' route changes, and they are a product of exact ±1: the `cut`
binary's 78 lines are identical to the run before the change.

**The screen** (`Basis::with_screen`, `basis::CENTROID_SCREEN` = 1e-3):
a pair with `|S^χ_ij|` under it makes no centroid call. Its same-state
element takes `½ (E_I(R_i) + E_I(R_j))` for `E_I(R_c)` (leaving the
energy out would shift the element by `E S^χ`, with `E` the total
energy), its coupling element in mode `Vector` is zero, and its history is
dropped, so that a pair coming back over it starts again from its bra.
`Record::screened` counts the skipped pair-ends at steps' ends. The
default is 0, none: the models' runs are unchanged, and aims-pyscf asks
for it.

**The cap** (`Spawning::cap`, `spawn::CAP` = 20, `Spawning::new`'s): a
spawn that would join a basis of that many TBFs is refused before any
evaluation, `Refusal::Capped(n)`, and listed in `Outcome::refusals`, at
every point it refuses.

`run::alone` is generic over the backend's `Carried`, so aims-pyscf builds
its initial basis with it.

`run::tests::the_cap_and_the_screen`, on the cone at an offset of one
width (seed 4962, dt = 2 to t = 600, mode `Vector`, direction `d`): at
`cap` 3 the basis holds 3 TBFs, 92 spawns are refused as `Capped(3)`, and
the count is the record's exactly (`derived`, a capped spawn costing
nothing); screened at 1e-3, the spawns are the unscreened run's (a TBF's
motion does not depend on the amplitudes), 1215 pair-ends are screened,
4433 evaluations are made against 5681, and the populations move by
1.2e-7, under the screen's own 1e-3.

## Amplitude substeps (`Settings::substeps`, #5422)

The amplitude step is one midpoint exponential per nuclear step,
`c ← exp(−i Δt ½ (M_n + M_{n+1})) c` with `M = S⁻¹ (H − i Ṡ)` (`note.md`
§8), and it misses Magnus's commutator term, `(Δt²/12) [M_n, M_{n+1}]`.
`Settings::substeps` (`Basis::with_substeps`, at least 1, default 1;
`run::alone` builds the basis with it, and a run refuses a basis whose
count is not its settings') splits it: `M` is interpolated linearly across
the step, `M(s) = (1 − s) M_n + s M_{n+1}`, and substep `j` applies
`exp(−i (Δt/n) M(s_j))` at its midpoint `s_j = (j + ½)/n`. No electronic
evaluation is added. `M` itself is interpolated, not `S`, `H` and `Ṡ`, so
`n = 1` is the midpoint exponential's arithmetic: the `cut` binary's 78
lines are identical to the run before the change, and the run tests pass
unchanged. The count rides in the basis, the settings and the checkpoint.

`Step::drift_bound` takes the count: each substep misses `(Δt/n)²/12` of
the commutator of its ends, `[M_n, M_{n+1}]/n`, so the commutator term
falls as `1/n²`. The trapezoid's curvature term,
`(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`, does not fall: the interpolant is
linear, so what a curved `M` departs from it by is the same at every `n`,
and only a smaller `Δt` or an `M` evaluated inside the step reduces it.
On the cone that term is most of the bound, which is why the bound barely
moves with `n` below.

`run::tests::substeps_converge_at_second_order`, on the cone at an offset
of one width (seed 4962, dt = 2 to t = 600, mode `Vector`, spawning on,
13 spawns; every `n` makes the same spawns and TBFs, the TBFs' motion not
depending on the amplitudes), measured 2026-12-23: the final amplitudes'
largest error against n = 1024, and the norm's drift within its bound:

| n | amplitude error | ratio | drift | bound |
|---|---|---|---|---|
| 2 | 3.11e-4 | | 2.09e-5 | 0.441 |
| 4 | 7.78e-5 | 4.00 | 1.67e-5 | 0.436 |
| 8 | 1.94e-5 | 4.00 | 1.57e-5 | 0.434 |
| 16 | 4.86e-6 | 4.00 | 1.54e-5 | 0.434 |

Second order in the substep (the bar: 3 to 5 per doubling). The drift
levels off near 1.5e-5: what is left is the curvature term's, which no
substep count reaches. `run::tests::a_resumed_run_is_the_uninterrupted_one`
runs at 1 and 4 substeps, both modes, and resumes to the uninterrupted run
to the bit at each.
## A step that keeps the norm (`Settings::propagator`, #6210)

`Propagator::Midpoint`, the default, is the step above, to the bit.
`Propagator::Orthonormal { cut }` (`Basis::with_propagator`; `run::alone`
builds the basis with it) steps `S^{1/2} c` by a Hermitian generator, so the
norm is kept to rounding, and drops the directions of `S` whose eigenvalue is
at most `cut` instead of refusing a step: the derivation is `note.md`,
"Propagator". What a step dropped is in `Outcome::projected`, one entry a step
that left a direction out: its end's time, how many, and the norm lost,
which is not divided back in. It works in every coupling mode and with every
`Elements`, takes any Hermitian `S`, and rides in the basis, the settings and
the checkpoint.

`run::tests::the_orthonormal_step_keeps_the_norm_on_the_cone`, the run of
the table above (cut 1e-8, no direction under it: `S`'s smallest eigenvalue
is 0.087 and 0.15), measured 2026-12-24. Both propagators make the same
spawns, 13 in mode `Vector` and 11 in `Overlap`:

| n | `Vector`: drift | amplitude error | ratio | `Overlap`: drift | amplitude error | ratio |
|---|---|---|---|---|---|---|
| default, 1 | 3.77e-5 | | | 6.92e-6 | | |
| 1 | 3.6e-13 | 1.36e-3 | | 2.4e-13 | 2.41e-4 | |
| 2 | 3.2e-13 | 3.39e-4 | 4.01 | 2.0e-13 | 6.02e-5 | 4.01 |
| 4 | 4.1e-13 | 8.47e-5 | 4.00 | 2.9e-13 | 1.50e-5 | 4.00 |
| 8 | 4.0e-13 | 2.12e-5 | 4.00 | 2.7e-13 | 3.76e-6 | 4.00 |
| 16 | 4.1e-13 | 5.29e-6 | 4.00 | 4.1e-13 | 9.40e-7 | 4.00 |

The amplitude errors are against n = 1024, whose own drift is 1.5e-11: the
rounding of 307 200 exponentials (a debug build of the test takes 64). The initial TBF given twice, the second a
few ulp away with half the amplitude on each, runs
(`a_duplicated_tbf_changes_nothing`; the default refuses it) and ends within
1.3e-13 of the run without the duplicate in the populations, the norm and
the amplitudes.
A swarm that overlaps strongly, 5 x 5 TBFs on the wide cut's upper state
spaced 0.7 bohr and 0.7 a.u. of momentum, the centre's alone with an
amplitude (dt = 2 to t = 900, mode `Overlap`; a by-hand run, 2026-12-24), is
refused at t = 0 by the default and runs to the end here:

| cut | directions left out, at most | norm lost | norm not accounted for, at most |
|---|---|---|---|
| 1e-8 | 11 | 4.3e-13 | 3.3e-9 |
| 1e-6 | 13 | 6.4e-10 | 6.4e-11 |
| 1e-4 | 15 | 6.4e-10 | 2.4e-11 |

The last column is rounding, which grows as the cut shrinks: a basis with
directions near the cut takes 1e-6 or 1e-4 rather than 1e-8.

`basis::tests` holds the step on dense complex `S`, `H` and `Ṡ` whose
wavefunction is known: second order in Δt, with and without a repeated
function, and a direction that goes under the cut and comes back, the norm
falling by what is recorded alone. Rerun with
`cargo test --release --locked --lib -- --nocapture orthonormal duplicated under_the_cut propagators`.

## The crude elements (`Coupling::Crude`, #6220)

The third coupling mode, `note.md` sections 1 and 3 here: every pair element
from what its two TBFs hold at their own centres (energies, own gradient,
couplings to every other state) and one state overlap between them,
`electronic::Overlaps::between`. No centroid is evaluated. `S` couples the
states, so the populations are Mulliken shares, and no two TBFs need a
shared sign convention.

- `Basis::step_overlapping` steps it, over a backend with `Overlaps`; it
  steps the other modes too. `Basis::step`, which takes any `Electronic`,
  refuses the mode for a basis of several TBFs.
- `Basis::prepare` assembles the first point, which the norm and the
  populations of several initial TBFs need; its overlaps are the first
  step's.
- `Basis::with_screen` skips a pair's overlap call. Any `Elements` but the
  default is refused; `run_overlapping` runs it (next section).

Three TBFs on the wide cut (`basis::tests::THREE`), two on the upper state,
t = 800 at Δt = 2, every state's sign random at each call (2026-12-24):

| | |
|---|---|
| evaluations a TBF, a step | 1 |
| overlaps a pair, a step's end | 1 |
| largest error of an element of `S`, `H` or `Ṡ` against the closed-form integral | 2.2e-16 |
| populations, random signs against none | equal |
| norm drift, `Propagator::Midpoint`, Δt = 2, 1, 0.5 | 1.3e-4, 3.2e-5, 8.1e-6 |
| its bound, `Step::drift_bound` | 1.6e-2, 4.0e-3, 1.0e-3 |
| norm drift, `Propagator::Orthonormal`, cut 1e-8, Δt = 2 | 9.3e-13 |

Rerun with `cargo test --release --locked --lib -- --nocapture crude`.

`Basis::with_curvature(K)` (#6235, `note.md` section 5) adds a curvature `K`
common to every state, row-major D x D, which a checkpoint carries with the
basis. The elements are then exact on a model with one `K` for all states, to
3.1e-15 of the largest term. Where state a curves by `K + s ΔK_a`, every
entry of `K` and `ΔK_a` drawn within 1, the error of `H_ij` over `|S^χ_ij|`
on 200 seeded pairs (three states, four coordinates, centres within 1 bohr,
widths 0.5 to 4; 2026-12-24):

| s | median, with `K` | largest, with `K` | median, without | largest, without |
|---|---|---|---|---|
| 0 | 3.7e-16 | 2.9e-15 | 1.1e-1 | 1.4 |
| 0.1 | 1.3e-2 | 1.2e-1 | 1.1e-1 | 1.5 |
| 0.3 | 4.0e-2 | 3.5e-1 | 1.2e-1 | 1.4 |
| 1 | 1.3e-1 | 1.1 | 1.8e-1 | 1.5 |

Rerun with `cargo test --release --locked --lib -- --nocapture common_curvature`.

## Runs in mode `Crude` (`run::run_overlapping`, #6232)

`run`, `start` and `resume` take any `Electronic` and refuse the mode by
name. `run_overlapping`, `start_overlapping` and `resume_overlapping` are the
same runs over a backend that also has `Overlaps`, in any mode, so a backend
without it still runs the others; `ensemble` runs every mode. `note.md`
section 7 here has the refusal and the kept points.

- **Spawning:** a child is refused where its projection onto the span of the
  whole basis is above `spawn::OVERLAP_CAP`. The test makes no overlap and
  no evaluation of its own.
- **The cache:** a pair's overlap at a point is made once, kept by the two
  TBFs' identities and the point, across rebuilds, refined intervals,
  selections and a restart.
- **Several initial TBFs:** the run assembles their first `S` itself; a
  `swarm`'s norm then starts from the whole `S`, not from its captured
  fraction, which is the nuclear functions' alone.
- **Selection** needs a larger `epsilon`: elements between states fall off
  more slowly than in the other modes. On the cone's sample below the blocks
  part first at t = 646 at 1e-4, at t = 564 at 1e-3.

One sample each at dt = 2 to t = 600, direction `d`
(`run::tests::kept_evaluations_are_not_repeated`, 2026-12-24); the counts of
the kept run are exactly the record's, and its outcome the uncached one's to
the bit:

| model | intervals | spawns | back steps | evaluations | uncached | overlaps | uncached |
|---|---|---|---|---|---|---|---|
| wide cut | whole | 1 | 71 | 887 | 960 | 159 | 371 |
| cone, one width | whole | 10 | 37 | 1168 | 1276 | 2625 | 3955 |
| wide cut | halved | 1 | 71 | 1416 | 1561 | 317 | 529 |
| cone, one width | halved | 10 | 37 | 2048 | 2244 | 5195 | 6618 |

Rerun with `cargo test --release --locked --lib -- --nocapture kept_evaluations`.

### Mode `Crude` on the cone (`cone --crude`)

`cargo run --release --locked --bin cone -- --crude [--offset 0|1|3]`: 50
samples, seed 4962, dt = 1 to t = 600, repeated spawning, the grid's
lower-state population beside each mode's (2026-12-24, 2 threads). Not gated.

| offset | grid | mode | direction | lower | less the grid | TBFs | evaluations | overlaps | smallest eigenvalue of `S` |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5812 | `Vector` | d | 0.4291 ± 0.0509 | -0.1520 | 10-20 | 47403 | 0 | 0.018 |
| 0 | 0.5812 | `Vector` | ∇ΔE | 0.4783 ± 0.0487 | -0.1028 | 2-20 | 30160 | 0 | 0.067 |
| 0 | 0.5812 | `Overlap` | d | 0.4285 ± 0.0507 | -0.1526 | 10-20 | 26228 | 0 | 0.019 |
| 0 | 0.5812 | `Overlap` | ∇ΔE | 0.4768 ± 0.0486 | -0.1043 | 2-20 | 18004 | 0 | 0.067 |
| 0 | 0.5812 | `Crude` | d | 0.5152 ± 0.0306 | -0.0659 | 10-20 | 7136 | 34608 | 0.062 |
| 0 | 0.5812 | `Crude` | ∇ΔE | 0.5966 ± 0.0335 | +0.0155 | 2-20 | 4811 | 21844 | 0.127 |
| one width | 0.4234 | `Vector` | d | 0.3429 ± 0.0514 | -0.0805 | 10-20 | 49300 | 0 | 0.022 |
| one width | 0.4234 | `Vector` | ∇ΔE | 0.3825 ± 0.0514 | -0.0408 | 2-20 | 33827 | 0 | 0.066 |
| one width | 0.4234 | `Overlap` | d | 0.3429 ± 0.0514 | -0.0805 | 10-20 | 27271 | 0 | 0.025 |
| one width | 0.4234 | `Overlap` | ∇ΔE | 0.3824 ± 0.0516 | -0.0409 | 2-20 | 20133 | 0 | 0.066 |
| one width | 0.4234 | `Crude` | d | 0.4220 ± 0.0401 | -0.0014 | 8-20 | 7505 | 36375 | 0.072 |
| one width | 0.4234 | `Crude` | ∇ΔE | 0.4901 ± 0.0441 | +0.0667 | 2-20 | 5158 | 25069 | 0.127 |
| three widths | 0.0344 | `Vector` | d | 0.0187 ± 0.0090 | -0.0157 | 18-20 | 57064 | 0 | 0.033 |
| three widths | 0.0344 | `Vector` | ∇ΔE | 0.0288 ± 0.0122 | -0.0056 | 14-20 | 42685 | 0 | 0.062 |
| three widths | 0.0344 | `Overlap` | d | 0.0189 ± 0.0091 | -0.0155 | 18-20 | 31727 | 0 | 0.033 |
| three widths | 0.0344 | `Overlap` | ∇ΔE | 0.0285 ± 0.0121 | -0.0059 | 17-20 | 27470 | 0 | 0.061 |
| three widths | 0.0344 | `Crude` | d | 0.0692 ± 0.0191 | +0.0348 | 16-20 | 8982 | 42607 | 0.091 |
| three widths | 0.0344 | `Crude` | ∇ΔE | 0.0886 ± 0.0233 | +0.0543 | 11-20 | 6404 | 34160 | 0.116 |

At offset 0 and one width mode `Crude` is nearer the grid than the other two
in all but one row, at a sixth or less of mode `Vector`'s evaluations; at
three widths, where little crosses, it lies above the grid by about two of
its standard errors. Runs of every mode reach the cap of 20 TBFs. Every
run's norm drift is within its bound, the largest 5.0e-4 in mode `Crude`,
and a child's energy its parent's within 1e-15.

## What the amplitude step costs (`cone --substeps n`, #5427)

`cargo run --release --locked --bin cone -- --substeps n` runs, in place
of the binary's rows, mode `Vector` along d at offsets 0 and one width,
50 samples, seed 4962, dt = 1 to t = 600, #4991's spawning (repeated),
with the amplitude step in `n` substeps (`Settings::substeps`); it prints
the lower population over the samples and the norm's drift, mean and
largest over them, with the largest bound and the row's wall time. A
count that is not at least 1 is refused by name. Measured 2026-12-23 on
the 4-core cloud container, one command per `n`, the four after one
another:

| offset | n | lower | ± stderr | drift, mean | drift, largest | bound, largest | wall (s) |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.4291498 | 0.0509 | 1.77e-6 | 1.57e-5 | 0.185 | 6 |
| 0 | 4 | 0.4291509 | 0.0509 | 8.07e-7 | 6.95e-6 | 0.177 | 8 |
| 0 | 16 | 0.4291510 | 0.0509 | 7.47e-7 | 6.40e-6 | 0.177 | 15 |
| 0 | 64 | 0.4291510 | 0.0509 | 7.43e-7 | 6.36e-6 | 0.177 | 47 |
| one width | 1 | 0.3429021 | 0.0514 | 2.13e-6 | 3.67e-5 | 0.549 | 6 |
| one width | 4 | 0.3429032 | 0.0514 | 9.64e-7 | 1.69e-5 | 0.522 | 9 |
| one width | 16 | 0.3429033 | 0.0514 | 8.91e-7 | 1.57e-5 | 0.520 | 16 |
| one width | 64 | 0.3429033 | 0.0514 | 8.86e-7 | 1.56e-5 | 0.520 | 51 |

No row came near 30 minutes, so the sample count is the issue's 50.

- **The population does not move.** n = 1 is 1.2e-6 under n = 64 at both
  offsets, four orders under the samples' standard error; n = 4 is within
  1e-7 of it.
- **Substeps remove 58% of the norm's mean drift** at both offsets
  (1.77e-6 to 7.43e-7 at offset 0, 2.13e-6 to 8.86e-7 at one width), and
  57–60% of the largest; all of it by n = 4, within 9% of n = 64. What
  is left is the trapezoid's curvature term ("Amplitude substeps"), which
  no count reaches.
- **The cost is the amplitude step's alone** on the cone, whose
  electronic structure is a closed form: 6 s a row at n = 1, 8 to 9 at 4,
  15 to 16 at 16 and 47 to 51 at 64, so past 4 it grows about linearly
  in n. On
  ethylene, where an evaluation is seconds of CASSCF, substeps add no
  evaluation, so the same counts cost nothing measurable there
  (`experimental/aims-pyscf/README.md`, "What the amplitude step
  costs").

## Refused steps retried finer (`refine`, `run::Settings::refine`)

A step a real backend cannot take whole is retaken in smaller pieces
(#5420). `Settings::refine` is `Option<Refine>`, `None` by default: every
step whole, the first refused one stopping the run, as before. `Refine {
levels, energy, least }` (`Refine::default()`: 3, 1.0, 0) takes each
interval of the grid `[t_n, t_n + dt]` as `2^k` equal substeps from `k =
least`, the whole basis (TBFs and amplitudes) together. A substep is
refused by the backend's `NotConverged` (after its own cold retry), by an
overlap diagonal under `ROOT_FLIP` (a TBF's root flip, or a centroid's sign
against its last point), or by a TBF whose classical energy changes over
the substep by more than `energy` times velocity Verlet's estimate
`2 h² max|H₂|` (`refine::estimate`). On a refusal the interval's start is
restored, the basis as it was with every TBF's and centroid's `Carried`,
and the interval retaken at `k + 1`; a refusal at `k = levels` stops the
run with `run::Error::Floor`, naming the interval's time, the substep's
size and the trigger. A first child's back-propagation is refined the same
way, step by step. `Outcome::rejections` counts the refusals by trigger.

The grid stays `dt`: the output, the checkpoints, the spawn watch, the
norm's track at the steps' ends and the points a rebuild goes back to are
on it. The cache keys a step's evaluations by the interval, its level and
the substep (the interval's start, which every level shares, at level 0),
and keeps a `NotConverged` refusal too, so a rebuild repeats no call and
counts its refusals again; the checkpoint holds both, with the settings'
`refine` and the record. An interval's end depends on the level it was
taken at, so the cache keeps the level each interval was last accepted at,
and an interval accepted at another level (a child's refusal after a
rebuild) drops what was kept past its end, the children made there
included; a spawn's key and a child's identity carry the level of the
interval their point lies within (#5564). Each kept evaluation holds its
geometry, and a lookup checks it in a debug build.

**The estimate costs no evaluation:** it is `trajectory`'s tests' bound,
`|H₂| ≤ |vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24`, with the curvature along the
substep from its two ends' gradients (`h² vᵀ∇∇E v ≈ ΔRᵀ ΔG`) and the
gradient term the larger end's: `|ΔRᵀ ΔG|/6 + h² max ∇Eᵀ M⁻¹ ∇E/12`. The
factor's default is 1, since the estimate is already a bound at leading
order.

The tests, measured 2026-12-23 (`cargo test --locked`):

- `run::tests::a_refined_interval_is_the_finer_grid`: three TBFs (two
  upper, one lower) on the cone at an offset of one width, spawning off,
  both modes, dt = 2 to t = 600: at `least` 1 and 2 the run is the
  unrefined run at dt = 1 and 0.5 to the bit (amplitudes, every TBF's
  Gaussian, point, carried state and signs, the norm's drift and bound) and
  its output files are the finer run's at every shared point (903 lines of
  `tbfs.txt`).
- `run::tests::a_refused_substep_is_retaken_finer`: one TBF on the wide cut
  (dt = 2, a step of about 0.02 bohr), mode `Overlap`, spawning on, the
  energy trigger off, over a backend refusing every call further than
  0.012 bohr from its carried point: the run completes, the widest call
  answered 0.0116, and it is the uncached run to the bit (the record's 854
  rejections, its one spawn, both TBFs' Gaussians). The record counts the
  path taken, a first child's rebuild rolling back what the abandoned path
  refused: the backend refuses 900 calls cached and 901 uncached (#5564;
  before it, stale lookups at another geometry made the cached count 854);
  at 0.002 (the floor's step is 0.0025) it stops with
  "the interval from t = 0 refused at its floor, a substep of 0.25, by the
  backend not converged".
- `run::tests::the_energy_trigger_refines_the_narrow_cut`: one TBF on the
  narrow cut at dt = 50 to t = 900, the defaults: 1 of 18 intervals refined
  (2 energy rejections), the run replayed TBF by TBF to the bit, every
  accepted substep's energy change at most 0.914 of its estimate.
- `kept_evaluations_are_not_repeated` and
  `a_resumed_run_is_the_uninterrupted_one` hold refined too, every interval
  as two substeps (`least` 1, no rejection at dt = 2): no call made twice,
  the count the record's (each interval `2^least` substeps), and the
  resumed run the uninterrupted one. Refined on the cone at one width the
  cached run makes 10924 evaluations in `Vector` (5681 whole) and 3746 in
  `Overlap` (2534).
- With `refine = None` the `cut` binary's 78 lines are identical to the run
  before the change.

## A smaller step inside a coupling region (`Refine::coupling`, #5429)

A refusal refines an interval only after the fact, and the spawn watch
still read `Λ` on the `dt` grid, so a step that steps over a narrow
coupling misses it in both modes. `Refine::coupling` (0 by default: off,
every point on the grid, the run as before) chooses the small step in
advance: an interval with a coupling region open at its start (any TBF's
`Λ` towards any state above the spawn threshold, the region's own test) is
taken at level `coupling`, `dt / 2^coupling` (2, `dt / 4`, is openfms's
ratio; `least` if that is higher), and every substep's end is a point of
the run. An interval taken whole that starts with no region open and ends
with one is refused, `Trigger::Coupling`, counted in
`Outcome::rejections.coupling`, and retaken at the level.

On those points lie the watch, its maximum, the spawn point, a region's
start, the steps a first child is propagated back over (each the run's
own, the Verlet bar's `Δt` the largest of them) and the points a rebuild
goes back to. A point is the grid's point and the substep within its
interval, in lowest terms (`run::Tick`), in the record's times, the cache's
spawn and back-propagation keys and the children's identities, and the
checkpoint, which holds each snapshot's point and its interval's level. A
substep refused within such an interval (the backend, an overlap, the
energy) retakes the interval from its start one level finer, its points
dropped, so the snapshots and the cache are kept from the start of the
interval of the earliest point a rebuild can go back to. The output files
stay on the `dt` grid, and a checkpoint is written at the grid's points
only; the selection (#5424) runs at the grid's points too, reading "no
region open" from the watch as the substeps left it.

The tests, measured 2026-12-23 (`cargo test --locked`):

- `run::tests::a_coupling_region_is_the_finer_grid`, the identity: one TBF
  on the cone at an offset of one width, spawning on (back-propagation and
  repeated spawns), the spawn threshold at 0 so that the region is the
  whole run, the energy trigger off, dt = 2 to t = 300 with `coupling = 2`
  against dt = 0.5 unrefined: the same 19 spawns at the same times (15 or
  17 between the grid's points, 17 repeated, 948 steps back), refusals,
  amplitudes, every TBF's Gaussian, point, carried state and signs, the
  norm's drift and bound, and the output files' lines at every coarse
  point (2256 and 2253 lines of `tbfs.txt`), in both modes. In mode
  `Overlap` there is no `Λ` at t = 0, so the first interval is taken whole,
  refused as ending in the region and retaken (one rejection): one call
  more, so that mode runs on the model's own signs.
- `run::tests::the_narrow_cut_at_a_coarse_step`: the `cut` binary's
  zeroth-order row (50 samples, seed 4961, direction `d`, the centroid, to
  t = 900), the lower population:

  | mode | dt = 1 | dt = 16 | Δ | dt = 16, `coupling = 4` | Δ |
  |---|---|---|---|---|---|
  | `Vector` | 0.9649 | 0.9577 | −0.0072 | 0.9650 | +0.0001 |
  | `Overlap` | 0.9648 | 0.9545 | −0.0103 | 0.9645 | −0.0003 |

  The refined run is within 0.01 of dt = 1 (one coupling rejection a
  sample). Unrefined, dt = 16 is 0.0103 off in mode `Overlap` but only
  0.0072 in mode `Vector`: at this step the issue's "is not within 0.01"
  holds for one mode only.
- `run::tests::a_rebuild_from_a_substep_repeats_no_evaluation`: the wide
  cut and the cone at one width, both modes, `coupling = 2`, spawning on,
  the defaults otherwise: every first child joins between the grid's
  points (283.5 and 284.5 on the cut, 455.5 to 457.5 on the cone), no call
  is made twice, and the run is the uncached one to the bit (3608, 17028,
  3012 and 9816 evaluations against 3894, 18012, 3297 and 10545).
- `run::tests::a_resumed_run_is_the_uninterrupted_one` holds with
  `coupling = 2` in both modes: stopped at point 247 inside a region whose
  first child joins between the grid's points, and resumed, it is the
  uninterrupted run to the bit and its output files byte for byte.
- With `coupling = 0` every test of #5420 passes unchanged; in
  `a_resumed_run_is_the_uninterrupted_one` the case directories are named
  by `least` and `coupling` now, so that the new case has its own.

## Elements from the TBFs' own centres (`Elements::Centres`, #5421)

With one electronic evaluation costing minutes, the centroid calls (one a
pair, each step's end) are most of a run with several TBFs.
`Elements::Centres` builds every pair element from what each TBF already
holds at its own centre, and makes no pair call:

- **Same-state pair** on state I:
  `H_ij = T_ij + ½ [E_I(R_i) + E_I(R_j)] S^χ_ij`, the screen's form under
  `Elements::Centroid`.
- **Cross-state pair, mode `Vector`** (i on I, j on J): `note.md` §6's
  element `H_ij = −S^χ Σ_k d̄_k w_k / m_k` with `d_IJ(R_c)` replaced by
  `d̄ = ½ [d_IJ(R_i) + d_IJ(R_j)]`, each `d` the one its TBF stores (the
  one its spawn watch already asks for, `run::couplings`), in its own
  sign convention: TBF i's `d_IJ`, and TBF j's `d_JI` negated
  (`basis::centres_coupling`); the other triangle takes `d_JI = −d̄` as
  before. A child's signs are its parent's at the spawn point and each TBF
  continues its own by its step overlap, so the two conventions are
  related by transport along the two paths. Nothing relates two initial
  TBFs' conventions, so `Basis::with_elements` refuses `Centres` in mode
  `Vector` on a basis of more than one TBF, by name.
- **Cross-state pair, mode `Overlap`**: unchanged, `−(i/2) S^χ (τ̄⁽ⁱ⁾ + τ̄⁽ʲ⁾)`
  is centre-only already; under `Centres` this mode makes no pair call at all.

No centroid history is kept, the screen (`Basis::with_screen`) does not
apply, and the checkpoint writes the variant as `Centres`. In a debug
build `assemble` checks every assembled `H` Hermitian within 1e-14 of its
largest element (all elements, all modes), which every test's run holds.

The checks (all at seeded inputs on the models):

- `basis::tests::centres_are_the_centroid_at_one_centre`, the coincident
  limit: two TBFs at x = −0.3 on the wide cut with momenta 20 and 15, the
  second continuing the first's convention, on one state and on two (mode
  `Vector`): `Centres`' `S`, `Ṡ`, same-state and coupling pieces equal
  `Centroid`'s within 1e-14 relative.
- `run::tests::centres_on_the_wide_cut_is_the_centroid`: on the wide cut in
  mode `Overlap` (seed 4961, dt = 2 to t = 600; one TBF a state, so no
  same-state pair) the outcome equals `Centroid`'s to the bit, the counts
  too.
- `run::tests::kept_evaluations_are_not_repeated` and
  `run::tests::a_resumed_run_is_the_uninterrupted_one` run under both
  `Centroid` and `Centres`; under `Centres` the count is exactly the
  record's with no pair evaluation, every child's energy is its parent's
  within 1e-12, and the norm's drift is within `Outcome::norm_bound`. On
  the cone at an offset of one width (seed 4962, dt = 2 to t = 600):

| mode | elements | spawns | evaluations | uncached | drift | bound |
|---|---|---|---|---|---|---|
| `Vector` | `Centroid` | 13 | 5681 | 5930 | 3.8e-5 | 0.46 |
| `Vector` | `Centres` | 13 | 1385 | 1502 | 3.5e-5 | 0.40 |
| `Overlap` | `Centroid` | 11 | 2534 | 2679 | 6.9e-6 | 0.24 |
| `Overlap` | `Centres` | 11 | 1192 | 1294 | 6.9e-6 | 0.24 |

- `basis::tests::centres_refuse_two_initial_tbfs_in_mode_vector`: the
  refusal, by its message.

The `cone` binary's rows `d ctr` (50 samples, seed 4962, dt = 1, t = 600,
direction `d`), beside the centroid's, measured on 2026-12-23 with the
binary narrowed by hand to these rows and the first two offsets (the whole
binary panics at offset 0 in another row, on main as well, before it
prints: `run.rs`'s snapshot index underflows):

| offset | mode | elements | lower | TBFs | evals | d-evals |
|---|---|---|---|---|---|---|
| 0 | `Vector` | `Centroid` | 0.4291 | 10-20 | 47402.6 | 28093.8 |
| 0 | `Vector` | `Centres` | 0.4293 | 10-20 | 7517.5 | 7026.5 |
| 0 | `Overlap` | `Centroid` | 0.4285 | 10-20 | 26227.7 | 1320.8 |
| 0 | `Overlap` | `Centres` | 0.4285 | 10-20 | 7496.2 | 1320.8 |
| one width | `Vector` | `Centroid` | 0.3429 | 10-20 | 49300.5 | 29213.2 |
| one width | `Vector` | `Centres` | 0.3430 | 10-20 | 7828.0 | 7290.0 |
| one width | `Overlap` | `Centroid` | 0.3429 | 10-20 | 27270.6 | 1378.4 |
| one width | `Overlap` | `Centres` | 0.3429 | 10-20 | 7810.7 | 1378.4 |

`Centres` makes 6.3 times fewer evaluations than `Centroid` in mode
`Vector` and 3.5 times fewer in mode `Overlap`, and moves the mean lower
population by at most 2e-4, under a stderr of 0.05; the toy's hybrid mode,
the same same-state form, made 3.8 to 5.1 times fewer than `Overlap` for
0.007 to 0.009 in population (`experimental/dynamics/README.md`, "The
hybrid mode on the cone").

## Stochastic selection by coupled blocks (`selection`, `run::Settings::selection`)

The number of TBFs is the cost of a run, and a spawned child that has moved
off its parent costs a step and a centroid per pair for the rest of it
(#5424). `Settings::selection` is `Option<Selection>`, `None` by default
(the run as before, to the bit). `Selection::Energy { epsilon, seed,
stream }` is SSAIMS, the stochastic-selection AIMS of pySpawn17 and
openfms's energy-based selection (B. F. E. Curchod, W. J. Glover and
T. J. Martínez, "SSAIMS: stochastic-selection ab initio multiple
spawning", J. Phys. Chem. A 124, 6133 (2020)):

- **When:** once after each accepted grid step, at a point where no TBF's
  coupling to any state is in a region (no watched `Λ` above the spawn
  threshold, so no first child still to be made), so a rebuild never goes
  back past a selection and neither the generator nor the record is in the
  snapshots.
- **Blocks:** TBFs `i` and `j` are coupled when `|H_ij − Ē S_ij| ≥
  epsilon`, `Ē = Re(c†Hc) / c†Sc`, with `S` and `H` the last accepted
  substep's end; the blocks are the graph's connected components
  (`selection::blocks`). With one block nothing is drawn.
- **The draw:** block `α` is kept with probability `c_α† S_αα c_α` over the
  blocks' sum, one uniform draw from ChaCha8 seeded by `seed` on `stream`
  (`run::ensemble` puts sample k on stream k); the kept amplitudes are
  scaled by `√(c†Sc / c_α† S_αα c_α)`, so `c†Sc` is what it was.
- **After:** the other TBFs leave the basis with their pairs' centroid
  histories, their watches and regions, and the last step's `M_n`; the
  basis is assembled again at its next step as after a spawn, each kept
  pair's start taken from its centroid history with no call. Their
  identities stay in the cache until its cut passes them.
- **The record and the checkpoint:** `Outcome::selections` lists each
  selection that drew (`Selected`: the time, the TBFs kept and dropped by
  their index before it, the probability); the checkpoint holds the
  settings' `selection`, the generator's seed, stream and word position,
  and the record.

The tests, measured 2026-12-23 (`cargo test --locked`):

- `selection::tests::each_block_is_kept_with_its_probability`: four TBFs on
  the cone in three blocks (`{0, 1}`, `{2}`, `{3}` at `epsilon` 1e-6),
  20000 draws from one generator: kept 0.4870, 0.3350, 0.1780 against
  `p_α` 0.4813, 0.3412, 0.1774 (1.61, −1.86 and 0.21 standard errors, the
  bar 5), `|Δ c†Sc|` at most 2.2e-16 (the bar 1e-12).
- `selection::tests::epsilon_zero_is_no_selection`: on the cone at an
  offset of one width (seed 4962, dt = 2 to t = 600), both modes, `epsilon`
  0 is the run with none to the bit, its evaluations' count included (5681
  in `Vector`, 2534 in `Overlap`), with no selection recorded.
- `selection::tests::a_selected_run_repeats_no_evaluation`: the same run at
  `epsilon` 1e-4 makes no call twice and keeps its norm within its bound;
  it selects four times, all after the passage (t = 568 to 584 in `Vector`,
  570 to 584 in `Overlap`, each keeping a block of probability 0.991 or
  more), and ends with 1 TBF and 4400 evaluations in `Vector` (14 and 5681
  with none) and 1 TBF and 2008 in `Overlap` (12 and 2534).
- `selection::tests::a_resumed_selected_run_is_the_uninterrupted_one`: that
  run stopped between two selections (point 285 in `Vector`, 286 in
  `Overlap`) and resumed by a surrogate seeded otherwise is the
  uninterrupted one to the bit, its selections included, and the output
  files are byte for byte the same.

## Selection at the decoherence time (`Selection::Decoherence`, #5428)

`Selection::Decoherence { epsilon, seed, stream }` is openfms's AIMSWISS
(Y. Lassmann and B. F. E. Curchod, "AIMSWISS—Ab initio multiple spawning
with informed stochastic selections", J. Chem. Phys. 154, 211106 (2021),
doi:10.1063/5.0052118),
beside SSAIMS above: the selection of `Selection::Energy`, at the same
points, by the same draw, with one more way for a parent and its child to
fall apart.

- **`τ_D`:** each spawn records `Spawn::decoherence`,
  `τ_D = 1 / √(Σ_k (F_k^parent − F_k^child)² / (4 α_k))`
  (`selection::decoherence_time`), from the parent's force at the spawn
  point and the child's start's, both already held (no evaluation is
  added), and the widths `α_k`. The spawn time is the coupling maximum's
  (`Spawn::time`), not the time a back-propagated child joins at. Equal
  forces give `τ_D = ∞`. Every spawn records it, under any selection.
- **Due:** from the first point at or after `Spawn::time + τ_D` at which a
  selection is made (no region open), the edge between that parent and
  child is left out of the coupling graph (`selection::due`,
  `selection::blocks`' `removed`). If the two are still connected through
  other TBFs, it is tried again at each later point; a selection that puts
  them in different blocks drops one of them, which clears the pair. Every
  child has its own time.
- **The record and the checkpoint:** `Selected::separated` lists the due
  pairs a selection put in different blocks, by their indices before it:
  the pairs that triggered it. The pending times are no state of their
  own: `selection::due` derives them from the spawns' records (each with
  its `τ_D`) and the selections', both in the checkpoint, mapping a
  spawn's indices on through the selections after its join (none is at a
  join's time: a child joins inside a coupling region).

The tests, measured 2026-12-23 (`cargo test --locked`), on the wide cut at
`epsilon` 0 (every pair coupled, so only `τ_D` separates) with at most two
TBFs (the parent on the upper cone turns at |x| ≈ 10 and passes the spike
again about every 4500 a.u., sooner than its child's `τ_D` of 1550 to
187000 a.u. in the ensemble):

- `selection::tests::the_decoherence_time_by_hand`: forces (0.3, −0.1) and
  (−0.1, 0.2) at widths 0.5 and 2 give `√(800/73)` within 1e-14; twice the
  force difference halves it, four times the widths double it.
- `selection::tests::the_wide_cut_separates_at_the_decoherence_time`: the
  cut ensemble's first sample spawns at t = 426 (x = 4.47e-3), `τ_D`
  7906.913369396 against 7906.913369396 from the model's analytic forces
  (8.6e-15 relative, the bar 1e-12); the first selection is at t = 8334,
  the first grid point after 8332.91, separates the pair and keeps one
  (the parent, at p = 0.597). `Selection::Energy` at `epsilon` 0 draws
  nothing.
- `selection::tests::the_child_is_kept_with_its_probability`: over the cut
  ensemble's 50 samples (seed 4961, dt = 2 to t = 25000), 48 select; 20
  keep the child against `Σ p` 20.58 ± 3.43 (−0.17 standard errors, the bar 5).
- `selection::tests::equal_forces_are_the_energy_selection`: behind a
  backend whose gradients are zero, the first sample on the wide cut to
  t = 3000 (both modes, `epsilon` 1e-4) spawns 5 times, each `τ_D`
  infinite, and selects once, dropping TBFs; the run is
  `Selection::Energy`'s to the bit.
- `selection::tests::a_resumed_run_keeps_its_pending_time`: the wide cut's
  run stopped at t = 4380, between its spawn (t = 426) and its selection
  (t = 8334), and resumed by a surrogate seeded otherwise is the
  uninterrupted one to the bit, and the output files are byte for byte
  the same.

## Selection on the cone (`cone --selection rule`, #5430)

`cargo run --release --locked --bin cone -- --selection none | energy |
decoherence [--epsilon e]` runs, in place of the binary's rows, mode
`Vector` along d and mode `Overlap` along the gradient difference at the
three offsets, 50 samples, seed 4962, dt = 1 to t = 600, #4991's spawning
(repeated), with `Settings::selection` that rule at `epsilon` (default
1e-4, the selection tests'), its draws seeded 5430 (sample k on stream k).
It prints the binary's columns for each row, then the selections that drew
a run (mean) and the row's wall time; then the seeded set (`Vector` d,
offset 0, 50 samples) under the same selection on a 1-thread and a
4-thread pool, compared bit for bit, selections included. A rule other
than the three, or a negative `epsilon`, is refused by name. Measured
2026-12-23 on the 4-core cloud container, `RAYON_NUM_THREADS=2`, one
command per rule and `epsilon`, after one another: every row ran in
under 12 s, so the sample count is the issue's 50, and every thread check
was identical. The `--selection none` rows are the binary's own rows
(`Vector` d, `Overlap` ∇ΔE) to the printed digits.

| offset | mode, dir | selection | lower | ± stderr | Δ grid | Δ none | 2σ combined | TBFs | evals | evals / none | sels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (grid 0.5812) | `Vector` d | none | 0.4291 | 0.0509 | −0.1520 | | | 10–20 | 47403 | 1 | 0 |
| | | energy 1e-4 | 0.5311 | 0.0664 | −0.0500 | +0.1020 | 0.1673 | 1–20 | 34718 | 0.732 | 1.04 |
| | | decoherence 1e-4 | 0.5311 | 0.0664 | −0.0500 | +0.1020 | 0.1673 | 1–20 | 34700 | 0.732 | 1.10 |
| | `Overlap` ∇ΔE | none | 0.4768 | 0.0486 | −0.1043 | | | 2–20 | 18004 | 1 | 0 |
| | | energy 1e-4 | 0.4271 | 0.0650 | −0.1541 | −0.0497 | 0.1623 | 1–20 | 14274 | 0.793 | 1.28 |
| | | decoherence 1e-4 | 0.4071 | 0.0645 | −0.1741 | −0.0697 | 0.1615 | 1–20 | 14263 | 0.792 | 1.26 |
| one width (grid 0.4234) | `Vector` d | none | 0.3429 | 0.0514 | −0.0805 | | | 10–20 | 49301 | 1 | 0 |
| | | energy 1e-4 | 0.4042 | 0.0666 | −0.0192 | +0.0613 | 0.1683 | 1–20 | 39249 | 0.796 | 0.98 |
| | | decoherence 1e-4 | 0.4042 | 0.0666 | −0.0192 | +0.0613 | 0.1683 | 1–20 | 39230 | 0.796 | 0.94 |
| | `Overlap` ∇ΔE | none | 0.3824 | 0.0516 | −0.0409 | | | 2–20 | 20133 | 1 | 0 |
| | | energy 1e-4 | 0.3580 | 0.0657 | −0.0653 | −0.0244 | 0.1671 | 1–20 | 17003 | 0.845 | 1.06 |
| | | decoherence 1e-4 | 0.3581 | 0.0657 | −0.0653 | −0.0243 | 0.1671 | 1–20 | 16993 | 0.844 | 1.00 |
| three widths (grid 0.0344) | `Vector` d | none | 0.0187 | 0.0090 | −0.0157 | | | 18–20 | 57064 | 1 | 0 |
| | | energy 1e-4 | 0.0247 | 0.0202 | −0.0097 | +0.0060 | 0.0442 | 1–20 | 54570 | 0.956 | 0.22 |
| | | decoherence 1e-4 | 0.0247 | 0.0202 | −0.0097 | +0.0060 | 0.0442 | 1–20 | 54570 | 0.956 | 0.22 |
| | `Overlap` ∇ΔE | none | 0.0285 | 0.0121 | −0.0059 | | | 17–20 | 27470 | 1 | 0 |
| | | energy 1e-4 | 0.0281 | 0.0206 | −0.0063 | −0.0004 | 0.0478 | 1–20 | 26599 | 0.968 | 0.16 |
| | | decoherence 1e-4 | 0.0281 | 0.0206 | −0.0063 | −0.0004 | 0.0478 | 1–20 | 26599 | 0.968 | 0.16 |

At the other two thresholds, in the same columns (lower, Δ none, evals /
none; decoherence's are energy's to the printed digits at 1e-3, and
within 3e-4 in lower at 1e-5):

| offset | mode, dir | energy 1e-3 | energy 1e-5 |
|---|---|---|---|
| 0 | `Vector` d | 0.5118, +0.0827, 0.727 | 0.3650, −0.0641, 0.868 |
| 0 | `Overlap` ∇ΔE | 0.3871, −0.0897, 0.769 | 0.3807, −0.0961, 0.907 |
| one width | `Vector` d | 0.4242, +0.0813, 0.794 | 0.2729, −0.0700, 0.897 |
| one width | `Overlap` ∇ΔE | 0.3017, −0.0807, 0.831 | 0.3257, −0.0567, 0.924 |
| three widths | `Vector` d | 0.0247, +0.0060, 0.952 | 0.0247, +0.0060, 0.970 |
| three widths | `Overlap` ∇ΔE | 0.0281, −0.0004, 0.968 | 0.0481, +0.0196, 0.983 |

- **Every selected row is within twice the combined standard error of its
  unselected row**, at all three thresholds and both rules (the issue's
  bar, reported, not gated; the samples are shared, so the combined error
  overstates the difference's). The largest is +0.1020 against 0.1673,
  `Vector` d at offset 0, `epsilon` 1e-4.
- **The populations are the selection's to leave alone, and they are,
  but the spread grows.** A selection keeps one block, so a run's lower
  population is near 0 or 1 after it, and the standard error rises from
  0.051 to 0.066 at offsets 0 and one width, 1.3 times: the same
  precision needs 1.7 times the samples.
- **The saving is the time after the passage.** The selections come only
  once the packet has left the intersection (the tests' t = 568 to 584),
  so in a run read out at t = 600 they save 20–27% of the evaluations at
  offsets 0 and one width and 3–5% at three widths, where few runs select
  (0.16 to 0.22 a run); a run that goes on past its passage saves the rest
  of its time at the selected size, 1 TBF in place of 10 to 20.
- **`decoherence` is almost `energy` here.** The selections fall in the
  last few tens of a.u. before the readout, so a child's `τ_D` has seldom
  come due: the two agree to the printed digits at 1e-3, and differ by
  at most 0.020 in lower (`Overlap` at offset 0, 1e-4) and 3e-4 elsewhere
  at 1e-4 and 1e-5.
- **`epsilon` 1e-5 keeps too much together** (5 to 9 TBFs at the least in
  mode `Vector`, 0.87 to 0.98 of the evaluations), and 1e-3 saves little
  more than 1e-4 (0.727 to 0.968 against 0.732 to 0.968, at most 0.014
  apart) while moving the lower population further from the unselected
  row at offsets 0 and one width in mode `Overlap` (−0.090 and −0.081
  against −0.050 and −0.024).

**Recommendation:** the molecular runs default to
`Selection::Decoherence` at `epsilon` 1e-4. It is the energy rule wherever
the decoherence time has not come, and on a molecule whose run goes on
well past its passage it also parts a child from a parent that stay
coupled through the rest of the basis; 1e-4 is the smallest of the three
thresholds that brings mode `Vector` to a single TBF, at the same saving
as 1e-3 to within 0.014. On the cone, at this readout, the saving (0.73 to 0.80 of the
evaluations) does not pay for the spread (1.7 times the samples); a
molecular run's own measure of it, evaluations against standard error,
decides whether the default is on.

## The cut (`cargo run --release --locked --bin cut`)

The toy's gated rows, reproduced to the printed digits by the same code path
and seeds (seed 4961, 50 samples, dt = 1, readout t = 900,
`Elements::Quadrature(7)`, direction `d`), measured 2026-12-23:

| cut | grid | mode | AIMS | Δ grid | stderr | verdict |
|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.5335 | +0.0186 | 0.0022 | PASS |
| wide | 0.5149 | `Overlap` | 0.5277 | +0.0128 | 0.0022 | PASS |
| narrow | 0.9738 | `Vector` | 0.9406 | −0.0332 | 0.0004 | PASS |
| narrow | 0.9738 | `Overlap` | 0.9400 | −0.0338 | 0.0005 | PASS |

The zeroth-order rows (`d, c0`: 0.4296, 0.4293, 0.9649, 0.9648) and the
binary's other rows are the toy's too: the whole printed table, all 78
lines, is identical to the toy's `cut` run at 58b1064 on the same day.
With #5186's cache it is unchanged: the 78 lines are identical to the run
of the crate before it.

## Does the basis converge to the grid? (`converge`, #6238)

One packet started as a coherent swarm of growing size, one amplitude vector,
spawning on, against the grid (2026-12-24). Fixed before any row was read: seed
6238, `Placement::Lattice` at spacing 1 and `Placement::Wigner` at scale 1, dt =
1, `Propagator::Orthonormal` and the swarm at the cut 1e-6,
`Elements::Centroid`, direction `d`, back-propagated and repeated spawning, 60
TBFs at most, t = 900 on the cuts and 600 on the cone. Mode `Crude` is run under
both refusals of a child: `span`, the default (`Spawning::span`, #6232), and
`state`, the other modes' test against the TBFs of the child's own state.

**`state` was added after the wide cut's `span` rows had been read**, so the
wide cut is no evidence for it; the narrow cut and the cone are, run after it
with nothing else changed.

```bash
C="cargo run --release --locked --bin converge -- --threads 2"
$C --model wide --size 1,3,5,9,15      # 8 min; narrow 4 min
$C --model wide --size 33              # 19 min; narrow 7 min
$C --model cone1 --size 1,3,5 --mode crude --placement lattice   # 11 min
$C --model cone1 --size 1,3,5 --mode crude --placement wigner    # 16 min
$C --check --model wide --size 1,3,5   # 1 and 4 threads, to the bit
```

The cone's other rows are the same with `cone0`, `cone3` and the other modes and
sizes, a command each: a swarm near the cap takes up to half an hour a row.

**Left out, for time:** Wigner sets of 33 everywhere; on the cone 2 Wigner sets
a size for the cuts' 10, no lattice of 33, no Wigner 15 but `Vector`'s and
`Overlap`'s at offset 0, no Wigner 9 at one and three widths, and at three
widths `Crude`'s lattices from 5 on, its Wigner 5 and `Vector`'s lattice of 15,
where one command passed 30 minutes. These cuts were made for the rows' cost,
some after the first cone rows had been read; at three widths they fall on
`Crude` more than on the others.

**The start is not what separates the modes.** A swarm in modes `Vector` and
`Overlap` stands for the packet on the adiabatic state, in `Crude` on states
frozen at the TBFs' centres, so each row is held to the grid run from its own
start. The two starts' lower populations are both 0.5149 and both 0.9738 on the
cuts (2e-5 apart), and adiabatic 0.5812, 0.4234, 0.0344 against frozen 0.5869,
0.4271, 0.0395 on the cone at offsets 0, one and three widths.

Lower population less the grid's, lattice. (cap): the run was refused a child at
60 TBFs, so its row says nothing about convergence in the initial TBFs.

| model | initial TBFs | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|
| wide | 1 | −0.0891 | −0.0894 | +0.0948 | +0.0948 |
| wide | 3 | −0.1917 | −0.2000 | −0.1338 | +0.0109 |
| wide | 5 | −0.1226 | −0.1657 | −0.0694 | −0.0026 |
| wide | 9 | −0.0362 | −0.2638 | −0.3833 | −0.0142 |
| wide | 15 | −0.1156 | −0.2794 | −0.3771 | +0.0052 |
| wide | 33 | −0.0537 | −0.0851 | −0.5091 | −0.1356 |
| narrow | 1 | −0.0093 | −0.0093 | +0.0106 | +0.0106 |
| narrow | 3 | −0.4643 | −0.5103 | −0.3446 | −0.4878 |
| narrow | 5 | refused | −0.3212 | −0.2674 | −0.0310 |
| narrow | 9 | refused | −0.6646 | −0.7842 | +0.0001 |
| narrow | 15 | refused | −0.6718 | −0.8297 | −0.1077 |
| narrow | 33 | refused | −0.7091 | −0.9631 | −0.6239 |
| cone, 0 | 1 | refused | refused | refused | refused |
| cone, 0 | 3 | refused | refused | refused | refused |
| cone, 0 | 5 | refused | refused | refused | refused |
| cone, 0 | 9 | refused | refused | refused | refused |
| cone, 0 | 15 | refused | refused | refused | refused |
| cone, 1 | 1 | −0.2092 | −0.2090 | +0.0709 | +0.0573 |
| cone, 1 | 3 | −0.2060 (cap) | −0.2293 (cap) | +0.0335 | +0.0314 (cap) |
| cone, 1 | 5 | −0.2190 (cap) | −0.2412 (cap) | −0.0373 (cap) | −0.0028 (cap) |
| cone, 1 | 9 | refused | −0.3210 (cap) | −0.0933 (cap) | −0.0723 (cap) |
| cone, 1 | 15 | refused | −0.2801 (cap) | −0.2962 (cap) | −0.2482 (cap) |
| cone, 3 | 1 | −0.0344 | −0.0344 | −0.0357 | −0.0353 |
| cone, 3 | 3 | −0.0343 (cap) | −0.0343 (cap) | −0.0259 (cap) | −0.0174 (cap) |
| cone, 3 | 5 | −0.0341 (cap) | −0.0342 (cap) | not run | not run |
| cone, 3 | 9 | +0.0152 (cap) | +0.0169 (cap) | not run | not run |
| cone, 3 | 15 | not run | +0.0146 (cap) | not run | not run |

The same over Wigner sets: the mean of the sets that ran and its standard error
(over 2 sets on the cone, so hardly an error bar there).

| model | initial TBFs | sets | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|---|
| wide | 1 | 10 | −0.088 ± 0.003 | −0.088 ± 0.003 | +0.094 ± 0.003 | +0.094 ± 0.003 |
| wide | 3 | 10 | −0.229 ± 0.037 | −0.243 ± 0.036 | −0.106 ± 0.060 | −0.045 ± 0.028 |
| wide | 5 | 10 | −0.090 ± 0.053 | −0.209 ± 0.054 | −0.255 ± 0.041 | −0.029 ± 0.017 |
| wide | 9 | 10 | −0.279 ± 0.044 | −0.302 ± 0.020 | −0.341 ± 0.017 | −0.094 ± 0.028 |
| wide | 15 | 10 | −0.277 ± 0.029 | −0.268 ± 0.038 | −0.409 ± 0.015 | −0.241 ± 0.045 |
| narrow | 1 | 10 | −0.009 ± 0.000 | −0.009 ± 0.000 | +0.011 ± 0.000 | +0.011 ± 0.000 |
| narrow | 3 | 10 | −0.707 ± 0.090 (1 refused) | −0.630 ± 0.081 | −0.582 ± 0.076 | −0.140 ± 0.039 |
| narrow | 5 | 10 | −0.587 ± 0.065 (3 refused) | −0.612 ± 0.073 | −0.606 ± 0.070 | −0.109 ± 0.027 |
| narrow | 9 | 10 | all refused | −0.745 ± 0.040 | −0.849 ± 0.025 | −0.689 ± 0.072 |
| narrow | 15 | 10 | −0.742 (9 refused) | −0.734 ± 0.022 | −0.928 ± 0.014 | −0.750 ± 0.039 |
| cone, 0 | 1 | 2 | +0.326 ± 0.024 | +0.324 ± 0.024 | +0.161 ± 0.008 | +0.120 ± 0.010 |
| cone, 0 | 3 | 2 | −0.399 (1 refused) | −0.024 ± 0.336 | −0.011 ± 0.046 | +0.106 ± 0.054 |
| cone, 0 | 5 | 2 | all refused | −0.005 ± 0.035 (1 cap) | −0.013 ± 0.092 | +0.022 ± 0.038 (1 cap) |
| cone, 0 | 9 | 2 | all refused | −0.283 ± 0.041 (2 cap) | −0.165 ± 0.001 (2 cap) | −0.076 ± 0.051 (2 cap) |
| cone, 0 | 15 | 2 | all refused | −0.372 ± 0.011 (2 cap) | not run | not run |
| cone, 1 | 1 | 2 | −0.125 ± 0.121 | −0.125 ± 0.120 | +0.061 ± 0.031 | +0.048 ± 0.016 |
| cone, 1 | 3 | 2 | −0.330 (1 refused, 1 cap) | −0.085 ± 0.239 (1 cap) | +0.091 ± 0.010 | +0.078 ± 0.008 (1 cap) |
| cone, 1 | 5 | 2 | −0.209 (1 refused, 1 cap) | −0.106 ± 0.128 (2 cap) | +0.043 ± 0.046 (1 cap) | +0.015 ± 0.026 (2 cap) |
| cone, 3 | 1 | 2 | −0.044 ± 0.022 | −0.044 ± 0.022 | −0.039 ± 0.013 | −0.038 ± 0.012 |
| cone, 3 | 3 | 2 | −0.031 ± 0.003 (1 cap) | −0.031 ± 0.004 (1 cap) | +0.000 ± 0.001 (1 cap) | +0.010 ± 0.001 (1 cap) |
| cone, 3 | 5 | 2 | −0.023 ± 0.008 (2 cap) | −0.025 ± 0.006 (2 cap) | not run | not run |

**The price of either rule in mode `Crude`**, `span` / `state`. Lattice:

| model | initial TBFs | TBFs | fidelity | least eigenvalue of `S` | projected out | norm off |
|---|---|---|---|---|---|---|
| wide | 1 | 2 / 2 | 0.900 / 0.900 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| wide | 3 | 5 / 6 | 0.711 / 0.987 | 2e−1 / 2e−1 | 0 / 0 | 5e−12 / 6e−12 |
| wide | 5 | 8 / 9 | 0.651 / 0.906 | 3e−2 / 3e−2 | 0 / 0 | 9e−12 / 1e−11 |
| wide | 9 | 12 / 15 | 0.399 / 0.969 | 4e−4 / 4e−4 | 0 / 0 | 1e−11 / 2e−11 |
| wide | 15 | 19 / 25 | 0.415 / 0.975 | 8e−5 / 5e−5 | 0 / 0 | 3e−11 / 4e−11 |
| wide | 33 | 37 / 53 | 0.238 / 0.031 | 4e−6 / 7e−8 | 0 / 2e−2 | 7e−11 / 9e−11 |
| narrow | 1 | 2 / 2 | 0.970 / 0.970 | 1e0 / 1e0 | 0 / 0 | 1e−13 / 1e−13 |
| narrow | 3 | 5 / 5 | 0.474 / 0.479 | 2e−1 / 2e−1 | 0 / 0 | 4e−12 / 4e−12 |
| narrow | 5 | 8 / 9 | 0.591 / 0.906 | 2e−2 / 2e−2 | 0 / 0 | 9e−12 / 1e−11 |
| narrow | 9 | 11 / 15 | 0.067 / 0.997 | 3e−4 / 3e−4 | 0 / 0 | 1e−11 / 2e−11 |
| narrow | 15 | 19 / 26 | 0.045 / 0.897 | 9e−6 / 9e−6 | 0 / 0 | 3e−11 / 4e−11 |
| narrow | 33 | 36 / 53 | 0.002 / 0.076 | 2e−7 / 7e−8 | 2e−2 / 7e−2 | 6e−11 / 7e−11 |
| cone, 1 | 1 | 24 / 26 | 0.624 / 0.650 | 1e−1 / 4e−2 | 0 / 0 | 9e−12 / 1e−11 |
| cone, 1 | 3 | 59 / 60 (cap) | 0.647 / 0.679 | 8e−2 / 2e−2 | 0 / 0 | 3e−11 / 4e−11 |
| cone, 1 | 5 | 60 (cap) / 60 (cap) | 0.569 / 0.630 | 3e−2 / 3e−2 | 0 / 0 | 4e−11 / 4e−11 |
| cone, 1 | 9 | 60 (cap) / 60 (cap) | 0.707 / 0.752 | 2e−2 / 3e−3 | 0 / 0 | 4e−11 / 6e−11 |
| cone, 1 | 15 | 60 (cap) / 60 (cap) | 0.451 / 0.527 | 3e−3 / 1e−3 | 0 / 0 | 6e−11 / 7e−11 |
| cone, 3 | 1 | 31 / 42 | 0.752 / 0.753 | 9e−2 / 3e−2 | 0 / 0 | 1e−11 / 1e−11 |
| cone, 3 | 3 | 60 (cap) / 60 (cap) | 0.771 / 0.763 | 8e−2 / 2e−2 | 0 / 0 | 4e−11 / 4e−11 |

Wigner sets, the mean fidelity and the worst of each other column:

| model | initial TBFs | mean fidelity | least eigenvalue | projected, largest | norm off, largest |
|---|---|---|---|---|---|
| wide | 1 | 0.900 / 0.900 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| wide | 3 | 0.661 / 0.757 | 6e−4 / 6e−4 | 0 / 0 | 4e−12 / 4e−12 |
| wide | 5 | 0.540 / 0.867 | 1e−7 / 1e−7 | 7e−2 / 3e−2 | 9e−12 / 9e−12 |
| wide | 9 | 0.554 / 0.839 | 1e−8 / 1e−8 | 2e−1 / 3e−2 | 5e−11 / 2e−11 |
| wide | 15 | 0.498 / 0.393 | 4e−12 / 6e−13 | 2e−1 / 1e−1 | 4e−11 / 4e−11 |
| narrow | 1 | 0.970 / 0.970 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| narrow | 3 | 0.330 / 0.726 | 6e−4 / 6e−4 | 0 / 0 | 4e−12 / 4e−12 |
| narrow | 5 | 0.283 / 0.797 | 6e−8 / 6e−8 | 1e−1 / 8e−2 | 1e−11 / 1e−11 |
| narrow | 9 | 0.072 / 0.197 | 8e−10 / 8e−10 | 5e−1 / 5e−1 | 1e−10 / 3e−11 |
| narrow | 15 | 0.023 / 0.054 | 3e−13 / 3e−13 | 5e−1 / 2e−1 | 3e−11 / 4e−11 |
| cone, 0 | 1 | 0.515 / 0.541 | 1e−1 / 4e−2 | 0 / 0 | 3e−12 / 4e−12 |
| cone, 0 | 3 | 0.376 / 0.521 | 1e−1 / 3e−2 | 0 / 0 | 1e−11 / 2e−11 |
| cone, 0 | 5 | 0.544 / 0.630 | 5e−2 / 2e−2 | 0 / 0 | 3e−11 / 4e−11 |
| cone, 0 | 9 | 0.599 / 0.690 | 5e−3 / 5e−3 | 0 / 0 | 4e−11 / 5e−11 |
| cone, 1 | 1 | 0.639 / 0.646 | 1e−1 / 4e−2 | 0 / 0 | 5e−12 / 6e−12 |
| cone, 1 | 3 | 0.652 / 0.675 | 1e−1 / 3e−2 | 0 / 0 | 2e−11 / 3e−11 |
| cone, 1 | 5 | 0.642 / 0.664 | 5e−2 / 7e−3 | 0 / 0 | 4e−11 / 4e−11 |
| cone, 3 | 1 | 0.755 / 0.758 | 9e−2 / 2e−2 | 0 / 0 | 6e−12 / 8e−12 |
| cone, 3 | 3 | 0.808 / 0.813 | 8e−2 / 3e−2 | 0 / 0 | 3e−11 / 3e−11 |

The fidelity is the run's wavefunction with the grid's from the same start. The
norm off is what the whole `S`'s norm moved beyond what the record says was
projected out.

**What it shows.**

- **No mode converges to the grid as TBFs are added.** On the cuts, where no row
  reaches the cap, the error does not settle with the size in any mode, it is
  largest at 33 lattice TBFs in `Crude` under both rules, and every mode is
  further off at 15 Wigner TBFs than at 1.
- **`Crude` under `state` comes nearest, and does not hold.** Its lattices of 3
  to 15 are within 0.015 of the grid's 0.5149 on the wide cut; on the narrow one
  that of 9 is within 1e-4 but those of 3 and 15 are 0.49 and 0.11 off. At 33 it
  is 0.14 and 0.62 off, and drawn sets of 9 and 15 are off by 0.09 and 0.24
  (wide), 0.69 and 0.75 (narrow).
- **`Crude` under `span`, the default, gets worse with size:** 0.38 and 0.83
  below the grid at 15, 0.51 and 0.96 at 33. It starves the lower state.
- **The rows that did not choose the rule mostly side with `state`.** On the
  narrow cut it is the nearer at 5, 9, 15 and 33 lattice TBFs and in the mean of
  every Wigner size from 3, and at one width at every size. It is the further
  off at the narrow lattice of 3 (0.49 against 0.34), and on the cone in the
  mean of Wigner sets of 3 and 5 at offset 0 (0.106 and 0.022 against 0.011 and
  0.013, two sets each) and of 3 at three widths (0.010 against 0.000).
- **Its price:** more TBFs and overlaps, and a basis nearer to dependent only
  where it is large: at 33 the least eigenvalue of `S` is 7e-8 on both cuts
  against 4e-6 and 2e-7, and 2e-2 and 7e-2 of the norm is projected out against
  0 and 2e-2. Drawn sets start near-dependent, and there either rule loses norm,
  up to 0.5.
- **`Vector` and `Overlap`** never come within 0.03 of the grid on the wide cut
  and only at one TBF on the narrow one. `Vector` cannot run the narrow lattices
  from 5 on: a pair's state at its centroid has no decided sign. At one width
  both are 0.2 or more low at every lattice size.
- **The cone does not test convergence.** Most rows from 3 initial TBFs on at
  one and three widths, and all from 9 on at offset 0, reach the cap.
- **Offset 0, lattice: every mode refuses at every size.** The lattice's centre
  TBF runs through the intersection itself, where its state exchanges whole in
  one step (`root flip`); #6243 found the same in pyrazine. The drawn sets run.

**Why `span` starves the lower state.** It tests the child at one instant. By
the spike neighbouring TBFs' frozen upper states turn into one another, so
together they span the lower one there; but a child on the lower surface leaves
that span as it moves, and refused, it leaves nothing on the lower surface once
the TBFs part.

**What a single spawned TBF leaves out.** From one TBF the cuts give one parent
and one child. In mode `Crude` that is a fidelity of 0.90 on the wide cut and
0.97 on the narrow, 0.09 and 0.01 too much below: transfer is made at one place
and one time where the packet's happens over its width. On the cone one TBF
makes 24 to 42 and still has a fidelity of 0.62 to 0.75 (one and three widths);
at three widths it gives almost none of the grid's 0.034 to 0.040, which
presumably crosses in the part of the packet that passes nearer the intersection
than its centre.

**The node.** At offset 0 the grid's density behind the intersection vanishes on
y = 0 on the *upper* state, by symmetry; the lower one peaks there. The upper
density on that line over its largest at any y; the node `appears` below 0.1. A
drawn set is not symmetric, so its own exact value is not 0.

| model | initial TBFs | placement | exact | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|---|---|
| cone, 0 | 1 | Wigner 0 | 0.093 | 0.936 | 0.940 | 0.040 | 0.039 |
| cone, 0 | 3 | Wigner 0 | 0.043/0.044 | – | 0.363 | 0.809 | 0.075 |
| cone, 0 | 5 | Wigner 0 | 0.027/0.029 | – | 0.931 | 0.595 | 0.218 |
| cone, 0 | 9 | Wigner 0 | 0.003/0.006 | – | 1.000 | 0.165 | 0.098 |
| cone, 0 | 15 | Wigner 0 | 0.000 | – | 1.000 | – | – |
| cone, 0 | 1 | Wigner 1 | 0.022/0.023 | 0.958 | 0.963 | 0.086 | 0.049 |
| cone, 0 | 3 | Wigner 1 | 0.011/0.014 | 1.000 | 1.000 | 0.909 | 0.804 |
| cone, 0 | 5 | Wigner 1 | 0.005/0.008 | – | 0.349 | 0.385 | 0.301 |
| cone, 0 | 9 | Wigner 1 | 0.002/0.008 | – | 0.867 | 0.137 | 0.205 |
| cone, 0 | 15 | Wigner 1 | 0.000 | – | 0.694 | – | – |
| cone, 1 | 1 | lattice | 0.031/0.034 | 0.558 | 0.564 | 0.387 | 0.288 |
| cone, 1 | 3 | lattice | 0.031/0.034 | 0.599 | 0.602 | 0.182 | 0.166 |
| cone, 1 | 5 | lattice | 0.031/0.034 | 0.882 | 0.930 | 0.448 | 0.362 |
| cone, 1 | 9 | lattice | 0.031/0.034 | – | 0.948 | 0.194 | 0.058 |
| cone, 1 | 15 | lattice | 0.031/0.034 | – | 0.420 | 0.226 | 0.221 |

At offset 0 it does not appear in any row of `Vector` or `Overlap` (0.35 to
1.0). In mode `Crude` it does from one TBF (0.04 to 0.09) and is lost again at 3
and 5 but for one set under `state`; at 9 one of the two sets has it under
`state` (0.098), none under `span`. At one width the grid has it (0.03) and of
the rows here only `state` at 9 (0.058). At three widths the packet passes clear
of the line and the ratio tests nothing.

**The norm.** All `Crude` rows that ran but one keep it to 1e-10. **The one
misses the bar:** narrow, Wigner set 2 of 9 TBFs, `span`, at 1.1e-10. It looks
like rounding in reading `c†Sc`: that run's `|c|²` reaches 2.5e5 (a basis at a
least eigenvalue of 5e-8), so ten TBFs' sum carries up to about `n u |c|²` =
3e-10. It does not grow with the 900 steps: sampled every 50, the norm is off by
7e-13 at t = 650, 9e-11 at 700, 5e-12 at 850. `converge` prints FAIL and exits
with a failure for it.

**Half the step** (`--dt 0.5`, the cuts' `Crude` lattices to 15) moves every row
by less than 0.007 but one: the narrow cut's 15 under `state`, −0.108 to −0.011.
That row's error at dt = 1 is mostly the step's.

**Against the draft's trial** (wide cut; 1, 3, 5, 9, 15 TBFs; its placement and
rule are not recorded): it had `Crude` at 0.610, 0.492, 0.535, 0.513, 0.518;
here the lattice gives 0.610, 0.381, 0.446, 0.132, 0.138 under `span` and 0.610,
0.526, 0.512, 0.501, 0.520 under `state`. It had `Vector` at 0.426, 0.232,
0.044, 0.253 and a refusal; here 0.426, 0.323, 0.392, 0.479, 0.399 and none.

Evaluations and overlaps, lattice of 5 initial TBFs:

| model | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|
| wide | 36817 | 23342 | 8340 + 19509 | 10684 + 26133 |
| narrow | refused | 20730 | 7055 + 18454 | 8518 + 24212 |
| cone, 1 (cap) | 539747 | 280216 | 26996 + 451390 | 28696 + 511051 |

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked.

```bash
cd experimental/aims
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo run --release --locked --bin cut
```

Nothing in either gate builds this package; it is checked by hand only.
`cargo test --locked`: 87 pass (85 in the library, the `cone` binary's
two, #5430's `cone_selected_set_is_independent_of_thread_count` among
them; three of the library's #5420's, three #5421's, three #5429's, in
their sections above), none ignored, in debug on 4 cores in 180 s (the
library, beside other builds on the same cores) and 28 s (the `cone`
binary's), 2026-12-23. Three of the 64 are
#5183's, at unequal masses: `Pair::kinetic` against its second difference,
a TBF past the cone at masses (2000, 500) within its Verlet estimate, and a
child's energy within 1e-12 of its parent's along each direction. One is
#5186's, `run::tests::kept_evaluations_are_not_repeated`. Five are
#5188's: the checkpoint format's three (floats read back to the bit,
signed zeros, subnormals and infinities among them; the fields round-trip;
a field out of place is refused by name), the surrogate's persisted state,
and `run::tests::a_resumed_run_is_the_uninterrupted_one`. One is #5190's,
`run::tests::the_cap_and_the_screen`; `fields_round_trip` also round-trips
`Refusal::Capped`. One is #5422's,
`run::tests::substeps_converge_at_second_order`.

## Initial conditions from normal modes (`hessian`, `initial`)

Molecular initial conditions with no electronic structure (#5187). Atomic
units throughout: bohr, electron masses, hartree/bohr², `ω` in hartree.

**The Hessian file** (`hessian::Hessian`, `read`/`load` and `write`/`save`):
plain text, written by this crate and by aims-pyscf's Hessian (#5184).
`#` starts a comment and blank lines are skipped; then

```text
atoms <N>
<symbol> <mass> <x> <y> <z>        N lines, one per atom
hessian
<3N values>                        3N lines: row 3a + c is atom a's coordinate c
```

Every float is written with Rust's `{:e}`, the shortest text that reads
back to the same bits, so a write then a read is exact. The reader refuses
a malformed file naming the line (a short row, a missing row, a bad count,
a mass that is not positive, text after the matrix); it takes the matrix as
written, and the normal modes use its symmetric part `(H + Hᵀ)/2`, so a
finite-difference Hessian's asymmetry needs no handling by the writer.

**Normal modes** (`initial::NormalModes::new`): the mass-weighted Hessian
is diagonalized in the orthogonal complement of the rigid motions, three
translations and one rotation about each principal axis whose moment is
not zero. A geometry is linear when its smallest principal moment is below
`initial::LINEAR` = 1e-6 of its largest, so it has 3N − 5 modes, else
3N − 6: the count comes from the inertia tensor, never from the Hessian's
small eigenvalues. A mode with `ω² ≤ 0` is `Error::Imaginary`, naming it
(0-based, ascending). The eigensolver is a cyclic Jacobi in the module, no
dependency: the matrices are 3N ≤ ~30.

**Sampling** (`NormalModes::sample(seed, index)`): per mode, ascending,
`q ~ N(0, c/(2ω))` then `p ~ N(0, c ω/2)`, `c = coth(ω/2kT)` (the harmonic
Wigner distribution at `NormalModes::at_temperature(T)`, kelvin; 0 K by
default, `c = 1`). `NormalModes::frozen(&[k, …])` leaves modes at their
minimum, `q = p = 0`, and refuses one past the mode count
(`Error::NoMode`); neither changes the other modes' deviates. Back to
Cartesian `x = x₀ + M^{-½} L q`, `p = M^{½} L p_q`. ChaCha8 seeded by
`seed` on stream `index`, so a sample depends on the two alone. The
displacement's second-order angular momentum is removed at the sampled
geometry (`I ω = J`, `p_a −= m_a ω × r_a`), so every sample has zero net
linear and angular momentum; for a linear reference only the components
across the axis are removed, the axial one being the bends' vibrational
angular momentum. The removal is over all modes, so it leaves a frozen
mode a second-order momentum. `Sample::gaussian(widths)` is the zero-phase
TBF.

**Widths** (`initial::Widths`): `α` in `exp(−α (x − R)²)`, bohr⁻².
`Widths::default()` is H 4.7, C 22.7, N 19.0, O 12.2, from J. L. Thompson,
C. Punwong and T. J. Martínez, "Optimization of width parameters for
quantum dynamics with frozen Gaussian basis sets", Chem. Phys. 370, 70
(2010), the widths FMS/AIMS codes use. `Widths::set` overrides or adds an
element for a run, and `Widths::per_coordinate(symbols)` is the run's one
width vector, the same for every TBF; an element with none is
`Error::UnknownElement`.

**A swarm** (`initial::swarm`, `run::swarm`, #6222; `note.md`, "A coherent
start"): one packet expanded over several TBFs that interfere, in place of
one TBF with `c = 1`. `Placement::members(packet, n)` places them, as seeded
draws from the packet's Wigner distribution (`scale` times as wide) or as a
phase-space lattice grown by shells from the packet itself; the first n are
the first n of a larger set. `initial::swarm(packet, members, cut, floor)`
gives `c = S⁻¹⟨χ_i|ψ_0⟩` and the fraction of the packet they hold, and
refuses one under `floor` (`Error::Captured`). Directions of `S` under `cut`,
the propagator's cut, are left out and not counted. `run::swarm` makes the
basis, as `run::alone` does for one TBF; it relates the members' signs, one
evaluation a member and more where two states overlap by under ½, so
`Elements::Centres` takes a swarm in mode `Vector` too.

In many coordinates a full draw holds almost nothing of the packet: its
overlap with it is about `e^{−D/4}`, 0.01 at 18 coordinates. There put the
packet in the list, or draw at a smaller scale.

Measured 2026-12-24 over 38 placements of 1 to 15 members in one and two
coordinates, a member added at a time
(`cargo test --release --locked --lib -- --nocapture captured swarm_s`):

| cut | additions at which the fraction fell by over 1e-12 | largest fall |
|---|---|---|
| 1e-6 | 57 of 532 | 4.9e-5 |
| 1e-4 | 79 of 532 | 1.9e-3 |

Every fall is at a direction under the cut, and inside the bound the note
gives; with none under it the fraction does not fall. The means of position
and momentum are within `2 √(1 − f)` of the packet's spread wherever the
fraction `f` is 0.97 or more (1270 means); below that some are not, the
last at `f` = 0.926, and the note's own bound holds for all.

**Tests** (11, in `cargo test --locked`): the file round-trips bit for bit
and refuses malformed text by line; the Jacobi solver; a linear triatomic
drops five rigid modes, a bent one six; an imaginary mode is refused by
name; a sample is fixed by its seed and index; the width table and its
override. The acceptance check, `wigner_sample_has_the_harmonic_moments`:
20000 samples of a seeded random positive-definite Hessian of a bent
O–C–N–H at their unequal masses; each mode's `q` and `p` variances within 5
standard errors (`σ² √(2/(n − 1))`) of `1/(2ω)` and `ω/2`, every cross-mode
covariance within 5 standard errors (`σ_a σ_b /√n`) of zero, and every
sample's net linear and angular momentum under 1e-10. It runs in under a
second in debug. At a temperature (#6216, 2026-12-24;
`cargo test --release --locked --lib initial:: -- --nocapture` prints them),
the same molecule at 300 K, 20000 draws of seed 6216, bar 5 standard errors
(0.05), then `σ_q²` past its classical limit in units of the next term of
its expansion, `1/(12kT)`, bar 1:

| Mode | `coth(ω/2kT)` | `q` variance / closed form | `p` variance / closed form |
|---|---|---|---|
| 0 | 1.2269 | 0.98815 | 0.99952 |
| 1 | 1.1294 | 1.00469 | 0.98671 |
| 2 | 1.0734 | 0.98958 | 0.99677 |
| 3 | 1.0009 | 1.02599 | 0.99070 |
| 4 | 1.0001 | 1.00924 | 0.99136 |
| 5 | 1.0000 | 0.97356 | 1.00845 |

| `ω`, hartree | `T`, K | `(σ_q² − kT/ω²) · 12kT` |
|---|---|---|
| 1e-4 | 300 | 0.999815 |
| 1e-3 | 3000 | 0.999815 |
| 2e-2 | 1e5 | 0.999934 |
