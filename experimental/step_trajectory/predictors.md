# Higher-order starts for the carried step

Today's carried step extrapolates its orbitals and its Z-vectors over the last
two steps, and takes the CI from the last one. This page scores higher orders
on the 41 stored states of [`README.md`](README.md)'s trajectory (#7124):
decapentaene SA2-CAS(10,10), 0.5 fs a step, RTX 3080. It changes no workspace
crate.

## Verdict

**Port the four-point start. It is a small lever.** It divides the first
CASSCF gradient by 13 and the first Z-vector residuals by 7 to 12, and that
saves 7 to 10 of a step's 31 to 41 Z-vector products. It does not save a
CASSCF macro iteration in general.

| Row | Verdict |
|---|---|
| Four points for the orbitals, the CI and the Z-vectors | **Port.** 7 to 10 products fewer a step in four whole steps, 1.2 to 1.7 s of about 31 s at 0.17 s a product. The runs were 1.4 to 2.9 s shorter |
| Three points | Most of it: 4 to 8 products, and the same macro iterations. The fallback when a trajectory has only three steps |
| Turning the guess's active orbitals to the last step's | **Port with it.** Without it, higher orders make the active orbitals turn among themselves faster and faster ([below](#the-feedback-a-stored-score-cannot-see)) |
| The five-point fits and the always-stable form | No port: at 0.5 fs each is behind four points in every median |
| A longer time step | The gain shrinks: 13 times closer orbitals at 0.5 fs, 3.4 at 1 fs, 1.8 at 1.5 fs, none at 2 fs |

**On the L-RSB geometry at CAS(10,10)** the Z-vectors are 56.8 s of the 734 s
step (`../step_redundancy/workstation.md`). The same share of products saved,
21 to 32 %, would be 12 to 18 s, 1.6 to 2.5 %. That is computed, not run. It
assumes that molecule's steps extrapolate as well as this one's.

## The scores

Medians over steps 5 to 40 for the first point, and over nine of them for the
Z-vectors. "Factor" is how many times smaller than today's, with its range.

| Predictor | Orbitals' distance | CI's distance, roots 0, 1 | First gradient | Factor |
|---|---:|---:|---:|---:|
| Carried, no extrapolation | 1.5e-2 | 4.3e-2, 5.1e-2 | 5.5e-2 | 0.19 (0.09 to 0.28) |
| Two-point (today's) | 2.5e-3 | 9.5e-3, 1.1e-2 | 1.0e-2 | 1 |
| Three-point | 6.1e-4 | 1.6e-3, 2.0e-3 | 2.7e-3 | 3.9 (2.0 to 6.7) |
| **Four-point** | 1.9e-4 | 8.0e-4, 1.0e-3 | 7.8e-4 | **13 (9.8 to 16)** |
| Five-point fit, linear | 8.4e-3 | 3.1e-2, 3.5e-2 | 3.5e-2 | 0.29 (0.24 to 0.38) |
| Five-point fit, quadratic | 1.7e-3 | 4.4e-3, 5.5e-3 | 7.3e-3 | 1.4 (0.74 to 2.5) |
| Five-point fit, cubic | 3.4e-4 | 1.5e-3, 1.8e-3 | 1.4e-3 | 7.4 (5.5 to 10) |
| Five-point always-stable (Kolafa's) | 8.9e-4 | 3.5e-3, 4.0e-3 | 3.8e-3 | 2.7 (2.2 to 3.3) |

| Predictor | First residual: state 0, state 1, h_PQ | Factor: state 0 | State 1 | h_PQ | Products saved, predicted |
|---|---:|---:|---:|---:|---:|
| Carried | 1.4e-2, 1.4e-2, 9.0e-3 | 0.21 | 0.20 | 0.29 | −5.1 (−7.1 to −0.7) |
| Two-point (today's) | 3.6e-3, 3.3e-3, 4.6e-3 | 1 | 1 | 1 | 0 |
| Three-point | 6.0e-4, 6.5e-4, 7.5e-4 | 5.3 (1.9 to 9.7) | 4.4 (1.9 to 8.5) | 3.5 (1.6 to 18) | 4.9 (2.4 to 10.1) |
| **Four-point** | 4.2e-4, 4.6e-4, 5.1e-4 | **12 (3.2 to 16)** | **10 (3.9 to 15)** | **6.7 (2.2 to 11)** | **7.5 (4.4 to 10.1)** |
| Fit, linear | 1.2e-2, 1.1e-2, 1.4e-2 | 0.30 | 0.30 | 0.30 | −4.3 (−5.3 to −3.7) |
| Fit, quadratic | 2.2e-3, 2.2e-3, 2.4e-3 | 2.0 (0.8 to 3.1) | 1.7 (0.8 to 3.1) | 1.2 (0.6 to 4.6) | 1.7 (−1.3 to 5.3) |
| Fit, cubic | 7.5e-4, 8.0e-4, 9.6e-4 | 6.4 (2.0 to 9.9) | 6.1 (2.4 to 8.3) | 3.5 (1.4 to 6.1) | 5.9 (2.5 to 7.6) |
| Always-stable | 1.2e-3, 1.2e-3, 1.6e-3 | 2.8 (2.4 to 2.9) | 2.8 (2.3 to 3.0) | 2.6 (2.3 to 2.9) | 3.4 (3.1 to 4.4) |

- **Orbitals' distance** is the guess's overlap with the wrong spaces of the
  answer, ‖κ‖ to first order. The CI's is ‖c − cₙ‖, sign aligned.
- **Products saved** is the sum over the three columns of ln(factor) over each
  solve's own logged rate: a product divides the residual by 2.2, 2.2 and 2.6
  in the median.
- **The first gradient does not depend on the CI guess**, since the CI is
  solved first. A predicted CI shortens that first CI solve: 47 iterations from
  the last step's CI, 24 from the four-point one.
- **Steps scored.** The orbitals, the CI and the gradient at every step from 2
  to 40. The Z-vectors at 11 of them (2, 3, 5, 10, 15, 20, 21, 25, 30, 35, 40),
  since each needs its right-hand side again, 21 s of a shared card.

## Four whole steps

A rate can depend on the start, so four steps were run whole from a predicted
start, solves included. This goes beyond the issue's "no solve", and the
verdict rests on it. The two-point row is the control: it reproduces the
trajectory's counts exactly.

| Step | Start | Macro | J/K passes | Products | All | Steps' runs, s |
|---:|---|---:|---:|---:|---:|---:|
| 10 | The trajectory's | 4 | 77 | 11, 11, 12 | 34 | 31.3 |
| 10 | Three-point | 4 | 73 | 9, 9, 10 | 28 | 30.1 |
| 10 | Four-point | 4 | 77 | 8, 8, 9 | 25 | 29.5 |
| 21 | The trajectory's | 5 | 109 | 13, 13, 15 | 41 | 34.3 |
| 21 | Two-point, the control | 5 | 109 | 13, 13, 15 | 41 | 33.9 |
| 21 | Three-point | 4 | 77 | 10, 11, 12 | 33 | 31.3 |
| 21 | Four-point | 4 | 81 | 9, 10, 13 | 32 | 31.4 |
| 30 | The trajectory's | 4 | 77 | 10, 11, 12 | 33 | 31.2 |
| 30 | Three-point | 4 | 75 | 9, 9, 11 | 29 | 30.0 |
| 30 | Four-point | 4 | 77 | 8, 8, 10 | 26 | 29.8 |
| 40 | The trajectory's | 4 | 75 | 10, 10, 11 | 31 | 31.1 |
| 40 | Three-point | 4 | 73 | 8, 8, 9 | 25 | 29.2 |
| 40 | Four-point | 4 | 77 | 6, 7, 8 | 21 | 29.2 |

- **The macro iterations mostly stay at 4.** A better start removes only the
  jump to 5 (step 21), and three points are enough for that.
- **The four-point start's last macro iteration is spent on the energy bar.**
  In all four steps ‖g‖ is already 4.9e-8 to 2.9e-7 at the third, under
  `conv_tol_grad` = 1e-6, but |ΔE| is 1.1e-10 to 5.9e-10 against `conv_tol` =
  1e-10. That iteration costs 1.1 to 1.3 s. Whether the bar is needed is #7123's
  question.
- Both states' gradients agree with the trajectory's within 9.8e-8
  hartree/bohr.
- The seconds are one run each on a shared box. The trajectory's own were
  taken hours earlier, and the control was 0.4 s faster. Read the counts.

## The feedback a stored score cannot see

The scores use states that today's start produced. A new start would feed back
into the next one. A macro iteration has no rotation among the active
orbitals, so the answer inherits the guess's, and the extrapolation continues
any turn it finds. `loop` runs that recursion on the host. The turn of the
active orbitals in one step, in radians:

| Start | Step 5 | Step 20 | Step 40 |
|---|---:|---:|---:|
| The trajectory's own | 5.6e-5 | 2.7e-4 | 4.5e-4 |
| Two-point, by `loop` | 5.6e-5 | 2.7e-4 | 4.5e-4 |
| Three-point | 5.6e-5 | 4.6e-4 | 1.1e-3 |
| Four-point | 5.6e-5 | 4.4e-4 | 2.5e-3 |
| Always-stable | 5.6e-5 | 2.8e-4 | 4.5e-4 |
| Four-point, turned to the last step's | 3.8e-6 | 2.1e-6 | 2.7e-6 |

Nothing damps the turn: the four-point recursion has a fourfold root at 1, so
it can grow as the cube of the step, and today's as the first power. It is
harmless in 40 steps and would not be in thousands, where it moves the CI away
from its orbitals. Turning the guess's active block to the last step's by
their overlap's polar factor removes it, for one small product. The whole
steps above were started that way.

What the host recursion leaves out is the solvers' own error fed back, which
only a trajectory run with the port can show.

## A longer time step

The orbitals' distance with every second, third or fourth stored state, as a
longer step would have it. Medians, on the host alone:

| Time step | Two-point | Three-point | Four-point | Always-stable |
|---:|---:|---:|---:|---:|
| 0.5 fs | 2.5e-3 | 6.1e-4 | 1.9e-4 | 8.9e-4 |
| 1.0 fs | 9.2e-3 | 4.8e-3 | 2.7e-3 | 3.9e-3 |
| 1.5 fs | 2.1e-2 | 1.6e-2 | 1.2e-2 | 1.0e-2 |
| 2.0 fs | 3.6e-2 | 3.3e-2 | 3.6e-2 | 2.3e-2 |

An order gains a factor of the time step times the fastest motion's frequency.
So four points are no worse than today's in this range, but they are worth
their port only up to about 1 fs. From 1.5 fs the always-stable form is the closest.

## Where the solvers' error sits

A guess carries its points' own errors, amplified by the root of its weights'
sum of squares: 2.2 for two points, 4.4 for three, 8.3 for four. With each
state's logged final norms, taken as independent:

| Predictor | Floor of the first gradient | Of the first residuals: state 0, state 1, h_PQ |
|---|---:|---:|
| Two-point | 1.4e-7 | 1.2e-6, 1.2e-6, 1.1e-7 |
| Three-point | 3.0e-7 | 2.3e-6, 2.3e-6, 2.1e-7 |
| Four-point | 5.8e-7 | 4.4e-6, 4.4e-6, 4.0e-7 |
| Fit, cubic | 3.3e-7 | 2.6e-6, 2.6e-6, 2.4e-7 |
| Always-stable | 3.4e-7 | 2.6e-6, 2.7e-6, 2.4e-7 |

The four-point scores are about 100 times above their floor for the states and
1000 times for h_PQ and the gradient. A `response_tolerance` ten times looser
would still leave a factor of ten.

## The checks

- **Today's residuals, recomputed:** at all 11 scored steps, all 33 agree with
  the trajectory's log in its four printed digits.
- **In full, at step 21:** the trajectory's config rerun under
  `predictors.patch`, which prints the residual, against the one recomputed at
  that rerun's answer: 1.1e-12, 3.0e-12 and 1.1e-11 relative, against 1e-8.
- **Today's first gradient:** at all 39 steps, within 6.5e-11 relative of the
  full value in `casscf.json`. That covers both the binary's own start and the
  two-point guess built here on the host.
- **Signs and order.** The roots' CI vectors flip sign often between steps.
  Every CI vector is aligned to the last step's before a fit, the Z-vector
  columns by the library's own `transport`, and h_PQ's by the signs of H_eff's
  eigenvectors too. The active orbitals never reorder over the 40 steps (each
  one's overlap with itself a step later is over 0.995), and `guess` stops if
  they do.

## How a score is made

`predictors.patch` applies to f1f255547, the trajectory's commit. It solves
nothing when scoring: it evaluates the CASSCF's first point at each guess, and
at a step's stored answer the residual of each of the five earlier steps'
columns, carried there. A residual is affine in its start and a predictor's
weights sum to 1, so any predictor's residual is the same combination of those
five. The orbitals are extrapolated as `steps/src/steps/carry.rs` does it.

```bash
git worktree add <dir> f1f255547   # then, in it, the CMake build, and:
git apply predictors.patch
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --locked --release \
    -p fb-steps --bin free-breakfast --target-dir target/cuda
```

Then here, with numpy, `--base` the trajectory, `--into` a new directory and
`--binary` that build:

```bash
python3 predictors.py guess
python3 predictors.py run
python3 predictors.py run --at 21 --kinds rerun again solve-two solve-four
python3 predictors.py validate   # exits 1 when a check fails
python3 predictors.py table      # then solves, loop, stride
```

`run` takes the card's lock itself, `--hold` runs a hold, and pauses between
holds. The runs here: 61, 852 s of the card, one each, the box's load 1 to 10.
HIP was not run: the gfx1200 is down. The outputs are in
`.temp/m146/trajectory/predictors/` on this box, gitignored.

## Every step

The first CASSCF gradient:

| Step | Carried | Two-point (today's) | Three-point | Four-point | Five-point always-stable |
|---:|---:|---:|---:|---:|---:|
| 2 | 4.6e-02 | 1.0e-02 | – | – | – |
| 3 | 4.7e-02 | 1.1e-02 | 2.7e-03 | – | – |
| 4 | 4.8e-02 | 1.1e-02 | 2.5e-03 | 6.7e-04 | – |
| 5 | 5.0e-02 | 1.1e-02 | 2.1e-03 | 7.4e-04 | 4.2e-03 |
| 6 | 5.4e-02 | 1.1e-02 | 1.8e-03 | 8.5e-04 | 4.0e-03 |
| 7 | 5.8e-02 | 1.1e-02 | 1.8e-03 | 9.2e-04 | 3.6e-03 |
| 8 | 6.3e-02 | 9.8e-03 | 2.0e-03 | 9.0e-04 | 3.1e-03 |
| 9 | 6.6e-02 | 8.4e-03 | 2.4e-03 | 7.8e-04 | 2.6e-03 |
| 10 | 6.9e-02 | 7.0e-03 | 2.7e-03 | 6.6e-04 | 2.2e-03 |
| 11 | 7.0e-02 | 6.1e-03 | 3.0e-03 | 6.1e-04 | 2.2e-03 |
| 12 | 6.9e-02 | 6.1e-03 | 3.1e-03 | 6.2e-04 | 2.7e-03 |
| 13 | 6.6e-02 | 7.3e-03 | 3.2e-03 | 6.1e-04 | 3.3e-03 |
| 14 | 6.1e-02 | 9.0e-03 | 3.1e-03 | 5.9e-04 | 4.0e-03 |
| 15 | 5.6e-02 | 1.1e-02 | 2.8e-03 | 6.7e-04 | 4.5e-03 |
| 16 | 5.1e-02 | 1.2e-02 | 2.3e-03 | 8.7e-04 | 4.8e-03 |
| 17 | 4.8e-02 | 1.3e-02 | 2.0e-03 | 1.1e-03 | 4.9e-03 |
| 18 | 4.6e-02 | 1.3e-02 | 2.0e-03 | 1.1e-03 | 4.7e-03 |
| 19 | 4.7e-02 | 1.3e-02 | 2.3e-03 | 1.0e-03 | 4.4e-03 |
| 20 | 4.9e-02 | 1.2e-02 | 2.7e-03 | 8.7e-04 | 4.1e-03 |
| 21 | 5.1e-02 | 1.1e-02 | 2.9e-03 | 7.7e-04 | 3.9e-03 |
| 22 | 5.4e-02 | 1.1e-02 | 3.0e-03 | 7.5e-04 | 3.7e-03 |
| 23 | 5.5e-02 | 1.0e-02 | 3.0e-03 | 7.5e-04 | 3.6e-03 |
| 24 | 5.7e-02 | 9.9e-03 | 2.9e-03 | 7.4e-04 | 3.6e-03 |
| 25 | 5.7e-02 | 9.9e-03 | 2.8e-03 | 7.5e-04 | 3.7e-03 |
| 26 | 5.7e-02 | 9.9e-03 | 2.6e-03 | 7.9e-04 | 3.7e-03 |
| 27 | 5.7e-02 | 9.9e-03 | 2.5e-03 | 8.4e-04 | 3.6e-03 |
| 28 | 5.6e-02 | 9.8e-03 | 2.4e-03 | 8.5e-04 | 3.5e-03 |
| 29 | 5.6e-02 | 9.6e-03 | 2.5e-03 | 8.0e-04 | 3.5e-03 |
| 30 | 5.4e-02 | 9.5e-03 | 2.6e-03 | 7.3e-04 | 3.5e-03 |
| 31 | 5.3e-02 | 9.5e-03 | 2.6e-03 | 7.1e-04 | 3.6e-03 |
| 32 | 5.1e-02 | 9.8e-03 | 2.7e-03 | 7.3e-04 | 3.7e-03 |
| 33 | 4.9e-02 | 1.0e-02 | 2.8e-03 | 7.5e-04 | 4.0e-03 |
| 34 | 4.7e-02 | 1.1e-02 | 2.9e-03 | 7.4e-04 | 4.4e-03 |
| 35 | 4.6e-02 | 1.2e-02 | 2.9e-03 | 7.5e-04 | 4.7e-03 |
| 36 | 4.7e-02 | 1.3e-02 | 2.8e-03 | 8.6e-04 | 4.9e-03 |
| 37 | 4.9e-02 | 1.3e-02 | 2.6e-03 | 1.0e-03 | 4.9e-03 |
| 38 | 5.4e-02 | 1.3e-02 | 2.6e-03 | 1.2e-03 | 4.7e-03 |
| 39 | 6.0e-02 | 1.3e-02 | 2.7e-03 | 1.2e-03 | 4.3e-03 |
| 40 | 6.5e-02 | 1.2e-02 | 3.0e-03 | 1.1e-03 | 3.9e-03 |

The first residuals of state 0, state 1 and h_PQ:

| Step | Carried | Two-point (today's) | Three-point | Four-point | Five-point always-stable |
|---:|---:|---:|---:|---:|---:|
| 2 | 6.9e-03, 8.7e-03, 6.2e-03 | 2.6e-03, 2.9e-03, 2.3e-03 | – | – | – |
| 3 | 7.8e-03, 9.2e-03, 6.6e-03 | 2.6e-03, 3.0e-03, 2.4e-03 | 5.4e-04, 8.3e-04, 6.6e-04 | – | – |
| 5 | 1.1e-02, 1.2e-02, 9.0e-03 | 2.9e-03, 3.3e-03, 2.8e-03 | 5.5e-04, 6.5e-04, 7.5e-04 | 1.8e-04, 3.3e-04, 3.9e-04 | 1.1e-03, 1.2e-03, 1.1e-03 |
| 10 | 2.1e-02, 2.1e-02, 2.2e-02 | 3.7e-03, 3.4e-03, 5.9e-03 | 1.0e-03, 9.5e-04, 2.2e-03 | 4.9e-04, 3.5e-04, 1.3e-03 | 1.4e-03, 1.3e-03, 2.5e-03 |
| 15 | 2.1e-02, 2.1e-02, 2.2e-02 | 3.8e-03, 3.3e-03, 5.1e-03 | 2.0e-03, 1.7e-03, 3.2e-03 | 1.2e-03, 8.5e-04, 2.3e-03 | 1.6e-03, 1.5e-03, 2.1e-03 |
| 20 | 7.6e-03, 7.5e-03, 3.1e-03 | 4.9e-03, 5.0e-03, 4.9e-03 | 6.0e-04, 6.0e-04, 4.3e-04 | 4.2e-04, 4.6e-04, 5.1e-04 | 1.8e-03, 1.8e-03, 1.7e-03 |
| 21 | 9.7e-03, 9.7e-03, 6.7e-03 | 4.9e-03, 4.9e-03, 4.8e-03 | 5.1e-04, 5.8e-04, 2.7e-04 | 4.2e-04, 4.6e-04, 4.8e-04 | 1.7e-03, 1.7e-03, 1.7e-03 |
| 25 | 2.2e-02, 2.2e-02, 2.2e-02 | 3.6e-03, 3.3e-03, 4.0e-03 | 1.5e-03, 1.4e-03, 1.8e-03 | 6.3e-04, 5.9e-04, 8.3e-04 | 1.2e-03, 1.1e-03, 1.5e-03 |
| 30 | 1.9e-02, 1.8e-02, 1.6e-02 | 3.3e-03, 2.9e-03, 4.6e-03 | 1.2e-03, 1.1e-03, 1.8e-03 | 6.1e-04, 5.2e-04, 1.5e-03 | 1.2e-03, 1.1e-03, 1.6e-03 |
| 35 | 7.0e-03, 7.2e-03, 3.7e-03 | 3.4e-03, 3.4e-03, 2.2e-03 | 5.1e-04, 5.4e-04, 6.4e-04 | 2.1e-04, 2.3e-04, 3.3e-04 | 1.2e-03, 1.2e-03, 7.6e-04 |
| 40 | 1.4e-02, 1.4e-02, 8.1e-03 | 2.8e-03, 2.8e-03, 2.1e-03 | 5.0e-04, 6.3e-04, 5.8e-04 | 1.7e-04, 1.9e-04, 1.9e-04 | 1.0e-03, 9.7e-04, 8.6e-04 |
