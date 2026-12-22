# diabatization — property-based quasi-diabatization in the state space

The state-space half of property-based quasi-diabatization (milestone 96), on
the host: given, at one geometry, a stack of real symmetric property matrices
`Ō^k` in the adiabatic state basis with weights `w_k ≥ 0`, find the orthogonal
`U` that maximizes

`f(U) = Σ_k w_k Σ_A (O^k_AA)²`,  `O^k = Uᵀ Ō^k U`,

so the diabats are `φ_A = Σ_I U_IA ψ_I` and `W = Uᵀ E U`. The scheme (Boys,
Φ, fragment charge, Edmiston-Ruedenberg) is only the list of operators that
goes into the stack. The functional knows nothing of molecules or dynamics;
the molecular stacks (`src/molecule.rs`) take the tree's device-free crates
(`fb-basis`, `fb-io`, `fb-core`, `fb-integrals-host`) by path. Otherwise plain
Rust on crates.io (`rayon`; `rand`, `rand_chacha` in the tests), with no GPU,
no CMake and no submodule.

[`note.md`](note.md) holds the working equations: the functional and its
operator-list table, the closed-form pair angle in the code's rotation
convention (the smallest `|θ|` of the four), the gradient along `U exp(κ)`,
the `c·1` shift and its offset of `f`, the signed-permutation freedom, and the
literature.

| Item | What |
|---|---|
| `Stack` | `Stack::new(n, matrices, weights)`: N, the row-major N×N symmetric matrices, the weights; refused (`Error`) if a shape, a symmetry (1e-12 relative) or a weight is wrong |
| `Stack::f`, `Stack::gradient` | `f(U)`, and its gradient along `U → U exp(κ)` as a skew matrix, `G_AB = 4 Σ_k w_k O^k_AB (O^k_BB − O^k_AA)` |
| `Stack::pair_angle` | The closed-form angle of one pair at `U`, `atan2(Q, P)/4` (`note.md` §3) |
| `Stack::maximize` | Jacobi sweeps over every pair from the identity or a given orthogonal start, until a sweep's largest `|θ|` is under `Options::tolerance` (1e-12); `Options::max_sweeps` (200) hit is `Error::NotConverged`. Returns a `Solution`: `u`, `f`, `sweeps`, `gradient_norm` |
| `diabatize_batch` | `diabatize_batch(pool, stacks, start, options)`: one stack per geometry on the caller's `rayon::ThreadPool`, from `Start::Identity` or `Start::Each(us)`, collected by index |

Conventions: matrices are row-major, entry `(r, c)` at `r·N + c`; column `A`
of `U` is diabat `A`; the pair rotation turns column A to
`cos θ u_A + sin θ u_B` and column B to `−sin θ u_A + cos θ u_B`. `U` comes
back up to a signed permutation of its columns: the maximum does not fix the
sign or the order of the diabats.

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked.

```bash
cd experimental/diabatization
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

Nothing in either gate builds this package; it is checked by hand only.

## Checked (2026-12-22)

`cargo test --locked`, in debug, about 10 s; every input seeded and random
(N = 2 to 6, 1 to 12 operators, weights in [0.1, 2]), none a physical point:

- the gradient against a central difference of `f` along seeded skew
  directions at h = 1e-5, within 1e-8 of `‖G‖ ‖K‖` (200 cases; worst 1.5e-9);
- the closed-form pair angle against a scan of 3600 angles over a period:
  `f` at it is at least the scan's best, and the scan's best is within one
  step of it (100 cases);
- a planted rotation, `Ō^k = V D^k Vᵀ`: `U` is `V` up to a signed permutation
  of columns within 1e-10, gradient norm under 1e-10 (200 cases);
- `Ō^k → Ō^k + c_k·1`: `U` moves by under 1e-12, and `f` by
  `Σ_k w_k (2 c_k tr Ō^k + N c_k²)`, at the maximum and at a random `U`
  (100 cases);
- `diabatize_batch` on a 1-thread and a 4-thread pool gives identical
  results (64 stacks), from the identity and from each stack's own maximum,
  which comes back in one sweep;
- the refusals, and a pair the properties cannot tell apart left unrotated.

## A molecule's stacks (`src/molecule.rs`, #4999)

The one module that knows a molecule: the Boys and atom-centred Φ stacks of
one geometry from the states' AO (transition) densities, through the tree's
device-free `fb-basis`, `fb-io`, `fb-core` and `fb-integrals-host` by path
(none links a GPU library; no CMake, no submodule). `note.md` §6 is its
working equations.

| Item | What |
|---|---|
| `AoBasis` | `AoBasis::new(molecule, "cc-pVDZ")`: a carried basis by name, placed primitive-normalized; `nao`, `nucleus(K)`, `operator(op)` |
| `Operator` | `Overlap`, `Dipole { origin, axis }`, `InverseDistance { center }` (positive, the sign of `potential_en` undone); each a packed lower triangle |
| `AoBasis::operators` | A list of operators on the caller's pool, collected by index |
| `Densities` | `Densities::new(N, nao, matrices)`: `D^{AB}`, `A ≤ B`, at `pair_index(N, A, B)`, row-major, symmetric to 1e-12 relative |
| `contract` | `O^k_AB = Tr(D^{AB} o^k)` for each operator, one task per operator on the caller's pool |
| `stack`, `boys_stack`, `phi_stack` | The `Stack` of a list of operators and weights; Boys, `x, y, z` about an origin at weight 1; Φ, `1/|r − R_K|` at chosen atoms at one weight `β` |

Checked (2026-12-22), water and ethylene in cc-pVDZ at seeded geometries
distorted by up to 0.05 bohr, N = 3, seeded densities projected to
`Tr(D^{AA} S) = 10` (16) and `Tr(D^{AB} S) = 0`:

- each Φ entry against a central difference in the point charge of
  `Tr(D V(q at R_K))` within 1e-10 (worst 5e-14);
- Boys' maximized `U` under a seeded origin shift and a seeded rigid rotation
  of the molecule with its densities, within 1e-10 (worst 6e-14);
- both stacks against a plain double loop over the AO indices within 1e-12
  relative, and identical on a 1-thread and a 4-thread pool;
- the refusals.
