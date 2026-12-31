# The Z-vector solves deflated by the last step's Ritz vectors (#7707)

The carried start gives a step's three Z-vector solves a first guess. This page
also gives them the last step's spectrum: the m Ritz vectors of its smallest
Ritz values, m = 2, 4, 8, projected out of every solve. Milestone 153, RTX 3080
(CUDA). HIP was not run. No crate on main is touched.

## Verdict

**No port.** Used in the form that tolerates stale images, the space saves 1 to 4
of a step's 40 to 42 products along the trajectory. It costs up to 25 products
when the step is long.

| Row | Verdict |
|---|---|
| The kept space, images one step old, as a preconditioner | **No port.** −1 to −4 products of 40 to 42 at four trajectory points, 0 to −2 of 20 on the ledger's step, **+11 to +25 of 81** on PSB3's. At the best, 0.6 s of a step of about 34 s here |
| The kept space, images recomputed | **No port.** The refresh costs what it saves or more on decapentaene: net 0 to −6 products. PSB3 nets +3 or +4 of 81 |
| The kept space, images one step old, projected as the issue words it | **No port.** The solve diverges at every point and every m |
| A space that is not stale (this point's own) | Not a lever, a reference: m = 8 saves 4 or 5 of 40 to 42 before any cost |

- **The start has already taken most of it.** From the carried start a
  trajectory solve is 12 to 15 products and the ledger's is 6 or 7. Even this
  geometry's own lowest eight vectors remove one or two a solve.
- **A better start is worth more:** four points for the start save 7 to 10
  products a step ([`predictors.md`](../step_trajectory/predictors.md)). The two
  were not run together. The better start leaves shorter solves, so this
  saving should shrink beside it.
- **Of a GH200's step**, computed: the Z-vectors are 16.6 % of 51.0 s, so 1 to 4
  products of 41 would be 0.4 to 1.6 %, 0.2 to 0.8 s. That assumes L-RSB saves
  the same share, which was not run.

## The method

A solve is `H̃ λ_o = −b̃` by PCG with `M = 1 / diag(H)`. The step makes three
such calls, one column each, on one H̃: state 0's, state 1's and h_PQ's.

**The space.** PCG converges by the spectrum of the preconditioned operator
`M H̃`, which is self-adjoint in the inner product `⟨u, v⟩ = uᵀ diag(H) v`. So
the Ritz values are those of the pencil (H̃, diag(H)): with P the directions
of the last point's three solves together,

```text
(Pᵀ H̃ P) y = θ (Pᵀ diag(H) P) y,    w = P y,    wᵀ diag(H) w = 1
```

W is the m vectors of smallest θ. PCG already formed every H̃p, so `H̃ W = (H̃ P) y`
takes no product. Directions whose Gram eigenvalue is under 1e-6 of the largest
are dropped: a product inside the solve is within about 5e-7 of H̃'s, and that
cut amplifies it at most a thousandfold.

**The carry.** W and its images are orbital columns, so the library's
`transport` takes both to the next geometry by the MO overlap, as it takes λ.
The images are then one step old: they are T(H̃_old W), not H̃_new T(W).

**The solve.** With `E = Wᵀ A W`, A W the images:

- **Projected** is the recipe's own deflation (`recipes/gpu/src/pcg.rs`,
  "Deflation"): `x₀ = W E⁻¹ Wᵀ b`, `r₀ = b − A W E⁻¹ Wᵀ b`, and every direction
  `p = s + β p − W E⁻¹ (A W)ᵀ s`. The images are used three times: in E, in r₀
  and in each direction. It assumes they are H̃'s. If they are not, r₀ is not
  the residual, r keeps a part along W, and no direction can remove it.
- **As a preconditioner** the same space replaces M by
  `(1 − W E⁻¹ (A W)ᵀ) M (1 − A W E⁻¹ Wᵀ) + W E⁻¹ Wᵀ`, from x = 0. This is
  symmetric positive definite whatever the images are, so PCG still solves H̃'s
  equation, and stale images can only cost products. With exact images it is
  the projected solve in exact arithmetic.

**The cost.** Recomputing the images takes m products a step, shared by the
three solves. Keeping them takes none. A sweep adds a few products of W and
its images with a vector, at most 8 × n. At m = 8 the two are 0.9 MB on
decapentaene (6829 pairs) and 5.6 MB at full L-RSB's 43,713, computed.

**Why a patch.** The step's right-hand sides are built and solved in one call,
which this directory's crate cannot reach (README, "The harness"). So
`recycled.patch` puts a switch in `BlockTenants::solve`: a call runs the
library's solve, then each variant on the same H̃, right-hand side and start.
The variants run by a host copy of the recipe's recurrence, so their counts are
the measure and their seconds are not reported. The library's λ is the one the
step goes on with.

## The products

`last` is the space of the point before, from its three solves. `exact` is this
point's own, from its three solves run from zero to 1e-10, with its images
recomputed and that cost left out. Net is products saved less the m of a
refresh; a refresh of 0 means none is made.

**At `step`** (`../step_redundancy/`'s path):

| Space | Images | Decapentaene | Net | PSB3 | Net |
|---|---|---|---:|---|---:|
| none | | 6, 7, 7 | | 25, 25, 31 | |
| `last`, 2 | recomputed | 6, 7, 7 | −2 | 23, 23, 29 | +4 |
| `last`, 4 | recomputed | 6, 6, 7 | −3 | 22, 23, 28 | +4 |
| `last`, 8 | recomputed | 6, 6, 6 | −6 | 21, 22, 27 | +3 |
| `last`, 2 | stale, preconditioner | 6, 7, 7 | 0 | 28, 28, 36 | −11 |
| `last`, 4 | stale, preconditioner | 6, 6, 7 | +1 | 29, 32, 40 | −20 |
| `last`, 8 | stale, preconditioner | 6, 6, 6 | +2 | 32, 32, 42 | −25 |
| `last`, any | stale, projected | diverges | | diverges | |
| `exact`, 2 | its own | 6, 7, 7 | 0 | 22, 22, 28 | +9 |
| `exact`, 4 | its own | 5, 6, 6 | +3 | 20, 20, 25 | +16 |
| `exact`, 8 | its own | 5, 6, 6 | +3 | 20, 20, 25 | +16 |

**Four consecutive points** of #7119's trajectory, among its hardest:

| Space | Images | Step 20 | Step 21 | Step 22 | Step 23 | Net at each |
|---|---|---|---|---|---|---|
| none | | 13, 14, 15 | 13, 13, 15 | 13, 13, 15 | 12, 13, 15 | |
| `last`, 2 | recomputed | 13, 13, 15 | 13, 12, 14 | 13, 12, 14 | 12, 12, 14 | −1, 0, 0, 0 |
| `last`, 4 | recomputed | 12, 13, 15 | 12, 12, 15 | 12, 12, 14 | 12, 12, 14 | −2, −2, −1, −2 |
| `last`, 8 | recomputed | 12, 12, 15 | 12, 12, 14 | 12, 12, 13 | 12, 12, 14 | −5, −5, −4, −6 |
| `last`, 2 | stale, preconditioner | 13, 13, 15 | 13, 12, 14 | 13, 12, 14 | 12, 12, 14 | +1, +2, +2, +2 |
| `last`, 4 | stale, preconditioner | 12, 13, 15 | 12, 12, 15 | 12, 12, 14 | 12, 12, 14 | +2, +2, +3, +2 |
| `last`, 8 | stale, preconditioner | 12, 12, 15 | 12, 12, 14 | 12, 12, 13 | 12, 12, 13 | +3, +3, +4, +3 |
| `last`, any | stale, projected | diverges | diverges | diverges | diverges | |
| `exact`, 2 | its own | 13, 14, 15 | 13, 13, 15 | 13, 13, 15 | 12, 12, 14 | 0, 0, 0, +2 |
| `exact`, 4 | its own | 13, 12, 15 | 12, 12, 14 | 12, 12, 14 | 12, 12, 14 | +2, +3, +3, +2 |
| `exact`, 8 | its own | 12, 12, 14 | 11, 12, 13 | 11, 12, 13 | 11, 11, 13 | +4, +5, +5, +5 |

A product took 0.157 s on decapentaene and 0.017 s on PSB3, from the refresh of
eight.

- **On decapentaene stale images lose nothing.** As a preconditioner they take
  the same products as recomputed ones to within one a step, though the lowest three
  vectors' images are 28 to 53 % off along the trajectory and 2 to 4 % off at
  `step` (‖T(H̃_old W) − H̃ T(W)‖ over ‖H̃ T(W)‖). Their Ritz values move by
  at most 3 %.
- **PSB3's step is too long for a kept space.** Its largest atomic move is 0.12 Å
  and its orbitals turn with it: the images are 81 to 100 % off, the lowest
  vector's θ rises from 0.145 to 0.65 against the new H̃'s lowest of 0.117, and
  the carried λ starts at a residual of 5.7. It is not an MD step, and it
  shows what a stale space costs when the molecule has moved.
- **Projected with stale images, |r| grows.** It passes its start and is between
  0.07 and 1.5e3 after 80 products, where the runs were stopped.
- **`exact` is a reference, not a strict bound.** At step 21 `last`'s two vectors
  save 2 and `exact`'s none: `last` comes from the columns being solved.
- **What favours the lever here:** each `last` space comes from the plain solves'
  directions. Deflated solves are shorter and would leave the next step fewer.
  A space accumulated over several steps was not run. `exact`'s 4 or 5
  says how little a converged one could add.

The spectrum explains the small numbers. At step 21 θ runs from 0.173 to 1.93,
and `exact`'s eight vectors end at 0.252: the condition falls from 11 to under 8,
because the low end is dense, not a few outliers.

## The checks

- **An empty space takes the plain solve's counts exactly**, in all 18 solves,
  and those are the unpatched binary's counts at `step` and at the four points.
- **Each converged column is the plain solve's within τ / μ_min**: the largest
  ‖Δλ‖ is 0.53 of it. τ is the column's own stop, 1e-6 for a state and that
  times the states' gap for h_PQ, and μ_min is the probe's ρ. This is
  `../step_tolerances/`' bar τ ‖b^x‖ / μ_min for every coordinate's b^x, since
  a gradient moves by Δλ · b^x.
- **Read with the column's own ‖b‖, the bar is missed.** τ ‖b‖ / μ_min is up to
  2.1 times exceeded, in most decapentaene rows. The empty space exceeds it too
  (1.4 at decapentaene's `step`). τ is an absolute stop here, not a share of
  ‖b‖, and these columns' ‖b‖ are 0.16 to 0.39. Two solves that both meet τ
  can be 2 τ / μ_min apart, so no solve at this τ is held to that reading.
- **The step's answer is untouched:** both states' gradients are the unpatched
  runs' within 5.7e-12 hartree/bohr.

## The runs

One run each, 15 in all, one a hold of the card's lock, at 78a6aa877 with
`recycled.patch` (the crates are e30e0c360's). A `keep` run is today's step
writing its directions; a `compare` run holds every row of a point in one
process. They took 9 to 57 s and 35 to 232 s. The starts are the milestone's
shared base runs and #7119's stored states.

```bash
git apply experimental/zvector_solves/recycled.patch   # at 78a6aa877
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \
    --target-dir target/cuda -p fb-steps --bin fbf
cd experimental/zvector_solves
python3 recycled.py run --shared <main>/.temp --binary <that fbf>
python3 recycled.py table --shared <main>/.temp   # exits 1 when a check fails
```

`run` takes the card's lock itself. `table` prints each point's rows with their
sigmas and bars, and writes `recycled.json`.
