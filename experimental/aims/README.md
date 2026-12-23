# aims — adiabatic multiple spawning

`fb-aims` is adiabatic multiple spawning (AIMS) on the host, strictly
adiabatic: trajectory basis functions (TBFs) on adiabatic states, coupled by
`Coupling::Vector` (the nonadiabatic coupling vector `d_IJ` at the pair's
centroid, or over a Gauss–Hermite quadrature) or `Coupling::Overlap` (the
step overlap by norm-preserving interpolation). Plain Rust on crates.io
(`num-complex`, `rand`, `rand_chacha`, `rustfft`, `rayon`), with no
free-breakfast code, no GPU, no CMake, no submodule and no Python. Atomic
units throughout; every random draw is seeded.

It was copied from [`experimental/dynamics`](../dynamics/README.md) (the toy
of milestones 94 and 96) at its head, 58b1064, for milestone 97, which drives
it from a real electronic-structure code. The crate links nothing and knows
no Python: electronic structure is the `electronic::Electronic` trait, and
`electronic::Surrogate`, over the toy's two-state linear-vibronic cone
(`model::Cone`, and its 1D cuts `model::Cut::WIDE` and `Cut::NARROW`), is its
only implementation here. `experimental/dynamics` is unchanged and stays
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
`cargo test --locked`: 51 pass (50 in the library, the `cone` binary's
one), none ignored, in about 40 s in debug on 2 cores. Three of the 50 are
#5183's, at unequal masses: `Pair::kinetic` against its second difference,
a TBF past the cone at masses (2000, 500) within its Verlet estimate, and a
child's energy within 1e-12 of its parent's along each direction.
