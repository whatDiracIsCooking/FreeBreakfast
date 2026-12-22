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

Conventions: states ascending from 0; `d_IJ = ⟨φ_I|∇φ_J⟩`, so `d_JI = −d_IJ`;
the overlap is `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`. A coupling is refused at a gap
below 1e-12 hartree.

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

`cargo test --locked`: 6 tests pass, in debug, in well under a second.

- `∇E_I` against a central difference of `E_I` (h = 1e-4) within 1e-8
  hartree/bohr, and `d_01` against a central difference of the sign-aligned
  eigenvectors within 1e-6 relative, at 200 seeded geometries at least 0.5
  bohr from the intersection, at `k = 0` and `k = 0.002`.
- The overlap against a carried point 1e-3 bohr away recovers the drawn sign
  of every state at 500 seeded pairs (about half of them flipped): aligned by
  the overlap's diagonal, the eigenvectors agree within 1e-2.
- On both cuts the gap at x = 0 is `2 λ b` within 1e-14.
