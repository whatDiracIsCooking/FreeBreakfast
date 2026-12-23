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

## Verdict (milestone 96)

Every number below was printed by a named test or run of this milestone, on
the host, seeded. The commands are these, each run in its package's
directory:

- **D1:** `cargo test --locked -- --nocapture` in `experimental/diabatization`.
  It prints the chain tests' worst cases. The molecular tests print nothing,
  so their rows give the bar each test asserts, which passes.
- **D2:** `cargo test --locked --release report -- --ignored --nocapture` in
  `experimental/diabatization` (`chain_pairs::tests::report`).
- **Y1:** `cargo test --locked difference_is_under_the_first_order_estimate
  -- --nocapture` in `experimental/dynamics`.
- **Y2:** `cargo run --release --locked --bin hybrid` in `experimental/dynamics`.
- **Y3:** `cargo run --release --locked --bin cone` in `experimental/dynamics`.

The sections they come from are this README's "Fragment charges and
Coulomb-metric ER on the chain", "Two-electron population terms on the
chain", "A molecule's stacks" and "Atomic population projectors", and
`../dynamics/README.md`'s "The quasi-diabatic coupling against `d·v`",
"Spawning in the hybrid mode" and "The hybrid mode on the cone".

| question | result | printed by |
|---|---|---|
| **The chain: what each operator list tells apart** | | |
| Donor-acceptor chain, fragment charges and Coulomb-metric ER (#5000) | Both schemes' diabats lie within `2t'/g` of the `t' = 0` neutral and CT states, and of each other, where the adiabats are strongly mixed (best overlap with a reference as low as 0.723). Worst: 0.480 of the bar | D1, `donor_acceptor_diabats_are_the_uncoupled_states` |
| ER through the Cholesky list against the direct self-repulsion sum (#5000) | Worst relative difference 8.2e-16 | D1, `er_through_the_list_is_the_direct_sum` |
| Symmetric chain, the two lowest covalent singlets (#5000): the flat case | Every one-electron element is at most 5.7e-14, and `f` spreads by 5.5e-16 along the pair's rotation. No one-electron list can name them | D1, `symmetric_chain_is_blind_within_a_character` |
| Symmetric chain, the lowest ionic and covalent singlets (#5000) | Diagonal differences vanish (under 1e-10), but transition populations are at least 0.451. Every one-electron list turns the pair by π/4: the labelled states are a minimum, not a flat direction | D1, `symmetric_chain_is_blind_within_a_character` |
| The two-electron terms on that pair (#5001), Hubbard `n` = 4, 6, `U/t` = 2 to 6 | The J-even centred products `(N_F − \|F\|)(N_G − \|G\|)` recover the pair to 2.0e-15 to 7.8e-15. The bare `N_F N_G` return the 45° mixture at every point (0.71 off a signed permutation), because `2n²x²` (0.65 to 10.6) beats `3Δ²/4` (0.23 to 0.47) | D2 |
| The same, seeded mixtures, Hubbard and Ohno (#5001) | The centred list recovers the pair within the test's 1e-8 | D1, `neutral_pairs_separate_ionic_and_covalent` |
| **The molecular lists: what they are checked for** | | |
| Φ, `1/\|r − R_K\|` (#4999), water and ethylene in cc-pVDZ | Each entry equals a central difference of the attraction in the point charge, within 1e-10 | D1, `phi_is_the_charge_derivative_of_the_attraction` |
| Boys (#4999) | The maximized `U` is unchanged within 1e-10 under an origin shift and a rigid rotation | D1, `boys_u_is_origin_and_rotation_independent` |
| Both stacks (#4999) | They match a plain AO double loop within 1e-12 relative, and are identical on 1 and 4 threads | D1, `stack_matches_a_plain_loop_on_any_pool` |
| IAO population projectors (#5002) | `P_K S P_L = δ_KL P_K`, they sum to an `S`-projector holding the span, and the populations sum to `Tr(D S)`, all within 1e-10 | D1, `projectors_partition_the_span` |
| The same (#5002) | The populations are invariant within 1e-10 under a rotation within the span and a rigid rotation, and identical on 1 and 4 threads | D1, `populations_are_invariant_and_pool_independent` |
| **The model: residual `(Ũ Ũ̇ᵀ)_01` against `d·v`** (#5003), wide cut, Δt = 2 | | |
| ε = 0 | Integrals differ by −4.5e-14, largest pointwise residual 3.5e-13. On the narrow cut at Δt = 100, five spike widths: −7.1e-15 and 4.7e-14 | Y1 |
| ε = 0.01 | Difference +9.995e-3 against an estimate of 9.997e-3, residual 5.8e-5 | Y1 |
| ε = 0.05 | +4.994e-2 against 4.998e-2, residual 2.9e-4 | Y1 |
| ε = 0.2 | +1.973e-1 against 1.999e-1, residual 1.2e-3 | Y1 |

**The three coupling modes against the grid** (#5005, #5006): `Δ` is the
final lower-state population minus the grid's, at `ε = 0`. The cuts are read
along the gradient difference, and the cone at offset 0 along both `d` and
the gradient difference. Each row also gives the final TBF count, the
evaluations a run, and those asking for a coupling vector (means over the
50 runs). The estimate `|Δ| ≤ 0.05` is reported, not gated, on the wide cut
and the cone.

| run | grid | `Vector` Δ | `Overlap` Δ | `Hybrid` Δ | TBFs | evals V / O / H | d-evals V / O / H | printed by |
|---|---|---|---|---|---|---|---|---|
| wide cut, ∇ΔE | 0.5149 | −0.0853 | −0.0856 | −0.0850 | 2 | 3181.5 / 2526.3 / 2526.3 | 2902.8 / 0 / 0 | Y2 |
| narrow cut, ∇ΔE | 0.9738 | −0.0089 | −0.0090 | −0.0091 | 2 | 2512.7 / 1931.4 / 1931.4 | 2383.2 / 0 / 0 | Y2 |
| cone, offset 0, d | 0.5812 | −0.1520 | −0.1526 | −0.1540 | 10–41 | 71863.6 / 39733.0 / 9667.0 | 41102.4 / 2097.5 / 2097.5 | Y3 |
| cone, offset 0, ∇ΔE | 0.5812 | −0.1028 | −0.1043 | −0.1131 | 2–29 | 37628.5 / 22946.9 / 5965.1 | 21994.3 / 0 / 0 | Y3 |
| cone, three widths, d | 0.0344 | −0.0157 | −0.0155 | −0.0155 | 18–45 | 118103.9 / 66314.8 / 13292.4 | 63527.9 / 3198.1 / 3198.1 | Y3 |

From the same runs:
- **Bars:** the narrow cut and the cone at three widths meet the 0.05
  estimate in every mode. The wide cut and the cone at offset 0 miss it in
  every mode, by about the same margin in each (Y2, Y3).
- **Alignment:** on the cone #4997's alignment refused nowhere (Y3,
  "alignment and other refusals: 0").
- **The tracked `U`:** it turns by ±π/2 through the intersection, with its
  sign opposite to the side passed, on 50 of 50 runs (Y3).
- **Thread count:** the cone's hybrid seeded set is identical on a 1-thread
  and a 4-thread pool (Y3: "identical"; and the cone binary's test in
  `cargo test --locked`).

**What the hybrid mode gains over overlap-based coupling on this model.**
It is not a better answer. On both cuts it is within 6e-4 of mode
`Overlap`. On the cone it is within 0.002 along `d` and 0.009 below along
the gradient difference, and it misses the grid wherever `Overlap` does, by
the same zeroth-order saddle-point limit (milestone 94's verdict). What it
gains is cost and robustness:
- **Evaluations:** it makes no centroid evaluation at all. On the cone it
  needs 3.8 to 5.1 times fewer evaluations than `Overlap` and 6.3 to 8.9
  times fewer than `Vector` along `d` and the gradient difference.
- **Coupling vectors:** along the gradient difference it asks for none,
  which a real code's states would otherwise have to provide.
- **Signs:** the couplings come from smooth diabats tracked along each TBF.
  Those diabats came through the intersection unchanged in sign on every
  run. The only singular quantity left, the adiabats' turn, is carried as a
  bounded rotation, `±π/2` with its sign set by the side passed. A `d` or a
  `τ̄` sampled across the spike is not needed.
- **The property's error** enters as a change of the dynamics: at
  `ε = 0.05` the lower state moves by 0.020 on the wide cut and 0.009 on
  the narrow one (Y2). It does not enter as a failure.

**What the model cannot say.**
- **Real states:** its states are a 2×2 linear-vibronic cone whose diabats
  are known exactly and whose property is `σz` in them at `ε = 0`. A real
  code's adiabats are not two exact eigenvectors of a known `W`. They come
  from a CASSCF or a CI with its own convergence and root-flipping, so the
  alignment's refusals (`Ambiguous`, `Weak`, `HalfTurn`) were never put
  under load here.
- **The property's quality on a real molecule:** the chain and the molecular
  stacks show which operator lists can tell which states apart. They do not
  show that the maximum of a Boys, Φ, IAO-charge or ER list on a real
  molecule's states gives diabats smooth enough, or `ε` small enough, for
  the dynamics. The cut runs at `ε = 0.05` show only that such an error
  moves the populations by about `ε`.
- **More than two states:** every dynamics run here has two states. The
  functional, tracking and lists are N-state, checked on seeded inputs to
  N = 6 (the functional) and N = 8 (tracking). The hybrid mode's spawning, its frames' alignment with
  several near-degenerate diabats, and the cost of the N-state maximization
  along a TBF are not checked.
- **The geometric phase:** the tracked sign carries it, but the ensemble's
  runs are not interfered. The grid's node behind the intersection is
  absent in all three modes.
