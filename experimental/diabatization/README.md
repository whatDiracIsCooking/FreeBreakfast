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
Rust on crates.io (`rayon`, `faer` without its default features; `rand`,
`rand_chacha` in the tests), with no GPU, no CMake and no submodule.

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

## Tracking along a path (#4997)

`src/track.rs`, `note.md` §7: the signed permutation and sign of each point's
diabats, fixed by overlap with the last point's, and each step's rotation.

| Item | What |
|---|---|
| `track::align` | `align(n, carried, fresh, overlap, options)`: the signed permutation of `fresh`'s columns maximizing `Σ_A |M_{A,π(A)}|`, `M = U_carriedᵀ O U_fresh` (`O` optional, the adiabatic overlap); exhaustive to N = 6, Hungarian above. Refused as `Error::Ambiguous` (runner-up within `Options::margin`, 1e-6; names the states) or `Error::Weak` (a matched element under `Options::threshold`, 0.5) |
| `track::generator` | `generator(n, earlier, later, overlap, dt)`: `K = log(Q)/dt`, `Q` the polar factor of `U(t)ᵀ O U(t + dt)`, principal logarithm by faer's eigendecomposition; refused as `Error::HalfTurn` within 1e-6 of a turn of π |
| `track::track`, `track::track_batch` | A `Path` (times, one `U` per point, optional overlaps per step) aligned from point 0, with each step's generator; the batch on the caller's `rayon::ThreadPool`, collected by index. A refusal is a `PathError` naming the point |

Checked by `cargo test --locked`: seeded smooth paths `exp(κ(t))` at N = 2 to
8 (Hungarian from 7), every point after the first scrambled by a seeded signed
permutation, recovered within 1e-12 at steps under 0.3 rad (bound 0.24 at
most); the same through a sign-carrying adiabatic overlap; a planted π/4
exchange refused naming the two states (N = 2 to 8); a weak match refused;
the Hungarian against every permutation (N = 1 to 6, best and runner-up);
the generator inverting `exp(κ dt)` within 1e-12 (N = 1 to 6) and refusing a
half turn; for two states `Σ K_01 dt = Δθ` within 1e-12 at a resolved step and
at five times a seeded spike's width, and `K_01` within the central
difference's `h²/24 · max|θ'''|` of `θ̇` at the midpoint; the batch on a
1-thread and a 4-thread pool identical.

## The PPP chain (`chain`, #4998)

A test system with no integrals: the open Pariser-Parr-Pople (or Hubbard)
chain of `n` = 2, 4, 6, 8 sites at half filling and `S_z = 0`, by exact
diagonalization (`note.md` §8). faer (default features off, `Par::Seq`)
does the dense symmetric eigendecomposition.

| Item | What |
|---|---|
| `Chain` | `n`, `t`, `δ`, `U`, `ε` (one per site), `Coulomb::Hubbard` or `Coulomb::Ohno { positions }` (eV and Å); `Chain::hubbard`, `Chain::ohno`, `polyene_positions(n, r_even, r_odd)` |
| `Model::new` | the model: refused (`ChainError`) for odd or out-of-range `n`, a wrong `ε` or position count, a non-finite parameter, two sites at one point |
| `Basis` | the determinants as (α string, β string) bit words: `dim`, `determinant(i)`, `index(α, β)`, `occupation(i, K)`, `is_covalent(i)` |
| `Model::apply`, `Model::dense` | `H v` and the dense `H`, a determinant's row at a time on the caller's `rayon::ThreadPool`, collected by index |
| `Model::lowest` | the lowest `count` states (`States`: energies, vectors over the determinants, `Labels`), degenerate levels turned to eigenstates of `S²`, `J` and the inversion |
| `Labels` | `⟨S²⟩` and `S`, the inversion and particle-hole (`J`) parities where the model has them, and `Character::Covalent` (`+`) or `Ionic` (`−`), `J·(−1)^S` |
| `Model::site_populations`, `Model::fragment_populations` | `⟨A|N_K|B⟩` per site, or per fragment (a list of sites), as a `Stack` with unit weights |

Checked: the two-site singlets and triplet against the closed form within
1e-12; `⟨A|N_K|A⟩` against a central difference of `E_A` in `ε_K`
(h = 1e-4) within 1e-8 at `n` = 4 and 6; every state's populations 1
within 1e-10 at `ε = 0`; `apply` against `dense · v` within 1e-13, and
both identical on 1 and 4 threads; ionic states with no covalent weight;
the `n` = 8 chain (4900 determinants) by hand in release
(`cargo test --release -- --ignored`).

## Atomic population projectors (`src/iao.rs`, #5002)

Basis-set-independent atomic population operators for the fragment-charge
stacks: Knizia's intrinsic atomic orbitals of an orbital span `C` against
the carried `minao`, symmetrically orthogonalized, one projector per atom.
`note.md` §9 is its working equations. Adds `faer` (default features off,
`std` on; called with `Par::Seq`).

| Item | What |
|---|---|
| `Iao::new` | `Iao::new(pool, ao, c, k, Options)`: the IAOs of the span of `C` (row-major `n×k`, orthonormal in `S`); refused if `k` exceeds `minao`'s size (`Error::Dimension`) or the span's projection onto `minao` has a singular value under `Options::threshold` (1e-6, `Error::Projection`) |
| `Iao::projectors`, `Iao::fragment` | `P_K = A_K A_Kᵀ` per atom (row-major `n×n`, assembled one task per atom on the caller's pool), and a fragment's sum |
| `Iao::operator` | A projector as the AO operator `S P S`, packed, for `molecule::contract`: `Tr(D S P S)` is the population |
| `population_stack` | The `Stack` of a list of fragments' populations, with weights |

Checked (2026-12-22), water and ethylene in cc-pVDZ at seeded geometries
distorted by up to 0.05 bohr, the span a seeded rotation of the lowest 5
and 7 (water) and 8 and 12 (ethylene) core-Hamiltonian eigenvectors:

- `P_K S P_L = δ_KL P_K` (worst 2e-12); `Σ_K P_K` an `S`-projector
  (7e-13) of rank `m` holding the span, `Σ_K P_K S C = C` (4e-11), and
  `C Cᵀ` itself when `k = m` (1e-13);
- for seeded densities in the span, `Σ_K Tr(D S P_K S) = Tr(D S)`, 10
  per state and 0 per transition density, within 1e-10 (2e-12);
- the populations under a seeded rotation of `C` within its span (1e-13)
  and a seeded rigid rotation of the molecule (3e-12);
- identical IAOs and projectors on a 1-thread and a 4-thread pool;
- the refusals: a span wider than `minao`, a direction outside `minao`
  (`σ_min` 1e-15), a wrong shape, a non-orthonormal `C`, an atom out of
  range; and a fragment stack (O against the two H) whose diagonal sums
  to 10.

## Fragment charges and Coulomb-metric ER on the chain (`chain_schemes`, #5000)

`note.md` §10: two one-electron operator lists on the chain, and where they
are blind.

| Item | What |
|---|---|
| `chain_schemes::populations`, `site_populations` | `⟨A|N_F|B⟩` per fragment (or site), one task per fragment on the caller's `rayon::ThreadPool`, collected by index |
| `fragment_charge_stack` | the fragment populations of a partition as a `Stack`, unit weights |
| `coulomb_metric`, `cholesky`, `er_stack` | `γ` with `γ_KK = U`, its `L Lᵀ` (refused if not positive definite), and the ER list `Q_P = Σ_K L_KP N_K`, unit weights |
| `self_repulsion` | the direct ER sum `Σ_A Σ_KL N^{AA}_K γ_KL N^{AA}_L` after a rotation |
| `select`, `diabats`, `donor_acceptor` | a subset of `States`; `φ_A = Σ_I U_IA ψ_I` over the determinants; the four-site donor-acceptor chain (two dimers, `t'` between them, acceptor offset `Δ`) |

Checked by `cargo test --locked`: ER's `f` through the list against the
direct sum after seeded rotations within 1e-12 relative (`n` = 4, 6,
Hubbard and Ohno, with and without `ε`; worst 8e-16); on the donor-acceptor
chain at `t' = 1e-4 t_in`, tuned to the neutral/CT crossing so the adiabats
are strongly mixed, both schemes' diabats within `2t'/g` of the `t' = 0`
states and of each other (worst 0.48 of the bar); on the symmetric chain
the diagonal differences of every population under 1e-10, the two lowest
covalent singlets' every element under 1e-10 with `f` flat in the pair,
and the covalent-ionic pair's transition populations nonzero (at least 0.45)
so every one-electron list's pair maximum is `|θ| = π/4`; both stacks
identical on a 1-thread and a 4-thread pool; the refusals.

## Two-electron population terms on the chain (`chain_pairs`, #5001)

The products `N_F N_G` of fragment populations as more operators of the
list, and each state's fragment charge covariance (`note.md` §11).

| Item | What |
|---|---|
| `chain_pairs::Reference` | `Zero` (the bare `N_F N_G`) or `Neutral` (`(N_F − \|F\|)(N_G − \|G\|)`, the charge fluctuations about one electron per site) |
| `chain_pairs::pairs` | the fragment pairs `F ≤ G` in the matrices' order |
| `chain_pairs::pair_matrices`, `pair_populations` | `⟨A\|N_F N_G\|B⟩` for every pair, one weighted sum over determinants per entry on the caller's `rayon::ThreadPool`, collected by index; as a `Stack` with unit weights |
| `chain_pairs::charge_covariance` | per state, `⟨N_F N_G⟩ − ⟨N_F⟩⟨N_G⟩`, m×m |

Checked: the two-site Hubbard ground state's `Var(N_1)` against
`½(1 − (U/t)/√((U/t)² + 16))` at five seeded `U/t`, and the Ohno form, within
1e-12; `⟨A|N_F N_G|B⟩` against the dense `N_F N_G` between the state vectors
within 1e-12 at `n` = 4 and 6, the neutral products against their
expansion, every result identical on 1 and 4 threads; the lowest ionic and
covalent singlets of the symmetric chain (`n` = 4 and 6, Hubbard and Ohno,
seeded `U/t` in [2, 6]), mixed by seeded rotations, recovered by the
functional with the neutral two-half list within 1e-8.

Reported (`cargo test --release report -- --ignored --nocapture`; Hubbard,
`t = 1`, `δ = 0`): the halves' charge variance in the two singlets, their
difference `Δ`, beside the gap; the neutral list recovers the pair (to
1e-14) at every point, the bare list returns the 45° mixture at every
point, since its one-electron transfer term `2n²x²` beats `3Δ²/4`
(`note.md` §11).

| n | U/t | gap | Var_ion(N_L) | Var_cov(N_L) | Δ |
|---|---|---|---|---|---|
| 4 | 2 | 2.0562 | 0.7675 | 0.1405 | 0.6271 |
| 4 | 3 | 2.6420 | 0.7913 | 0.1058 | 0.6855 |
| 4 | 4 | 3.3282 | 0.8091 | 0.0783 | 0.7309 |
| 4 | 5 | 4.0911 | 0.8226 | 0.0583 | 0.7643 |
| 4 | 6 | 4.9097 | 0.8329 | 0.0444 | 0.7886 |
| 6 | 2 | 1.5288 | 0.8443 | 0.2910 | 0.5533 |
| 6 | 3 | 2.0394 | 0.8457 | 0.2063 | 0.6394 |
| 6 | 4 | 2.6705 | 0.8483 | 0.1461 | 0.7022 |
| 6 | 5 | 3.3954 | 0.8512 | 0.1059 | 0.7453 |
| 6 | 6 | 4.1880 | 0.8538 | 0.0791 | 0.7747 |
