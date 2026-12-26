# `derivative_screen`: the derivative pass screened on its adjoint

The density-fitted derivative pass launches its three-centre kernels over
every shell pair the Schwarz screen keeps, against every aux shell, whatever
the adjoint Γ holds there. This crate measures what dropping the cells of
small Γ would buy and what it costs the gradient (milestone 146, #7113). No
kernel and no workspace crate changes.

## The verdict

**No port. The loosest threshold that holds 1e-6 hartree/bohr on both
systems is 1e-8. It drops a quarter to a third of the kernels' work, and the
kernels are under 3 % of every run here on the RTX 3080.**

| | Decapentaene, the carried step | gly5, one root's gradient |
|---|---|---|
| Error at 1e-8, hartree/bohr | 1.1e-7 | 1.8e-7 |
| Error at 1e-7, past the bar | 1.8e-6 | 2.9e-6 |
| Work dropped at 1e-8 | 24.0 % | 33.0 % |
| Today's kernels | 0.41 s of a 27.2 s step (1.5 %) | 0.95 s of a 235.6 s run (0.4 %) |
| **The most a screen saves (computed)** | **0.10 s, 0.4 % of the step** | **0.31 s, 0.1 % of the run** |

The last row takes the work dropped off the kernels' seconds and charges the
screen nothing. A port would also pay for Γ's block maxima, a reduction over
all of Γ on the device in every aux batch.

- **It stays small on the other stand-ins.** In #7110's and #7115's carried
  steps the launches are 2.5 % of PSB3's step on the RTX 3080 and 0.8 % of
  L-RSB's at CAS(8,8). On the gfx1200 they are 10.9 %, 3.4 % and 1.8 % of
  PSB3's, decapentaene's and L-RSB's. A third off the largest, PSB3's 1.03 s,
  would be 0.3 s (estimated: PSB3 was not screened, and being smaller it
  should drop less than these two).
- **Decapentaene does not screen better for being a chain.** gly5 drops more
  at every threshold.
- **What would reopen it:** a step in which these launches are over a tenth
  of the time, on a molecule larger than these.

## The sweep

| Threshold | Decapentaene: cells dropped | work dropped | kernels, s | largest error | sum of the bounds | gly5: cells dropped | work dropped | kernels, s | largest error | sum of the bounds |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 % | 0.0 % | 0.350 | 1.1e-13 | 0 | 0.0 % | 0.0 % | 0.954 | 3.1e-13 | 0 |
| 1e-12 | 7.8 % | 7.8 % | 0.331 | 1.1e-11 | 4.0e-9 | 11.8 % | 12.5 % | 0.855 | 2.1e-11 | 1.7e-8 |
| 1e-11 | 11.2 % | 11.2 % | 0.342 | 1.3e-10 | 4.8e-8 | 16.1 % | 17.2 % | 0.805 | 2.9e-10 | 1.9e-7 |
| 1e-10 | 14.9 % | 14.9 % | 0.321 | 8.7e-10 | 4.7e-7 | 20.6 % | 21.7 % | 0.765 | 2.8e-9 | 2.0e-6 |
| 1e-9 | 18.9 % | 19.1 % | 0.321 | 9.7e-9 | 5.2e-6 | 25.5 % | 26.8 % | 0.723 | 3.4e-8 | 2.0e-5 |
| **1e-8** | 23.7 % | 24.0 % | 0.282 | 1.1e-7 | 5.9e-5 | 31.2 % | 33.0 % | 0.672 | 1.8e-7 | 2.3e-4 |
| 1e-7 | 29.6 % | 30.0 % | 0.260 | 1.8e-6 | 7.5e-4 | 37.3 % | 39.5 % | 0.619 | 2.9e-6 | 2.5e-3 |
| 1e-6 | 36.5 % | 36.8 % | 0.304 | 1.2e-5 | 9.5e-3 | 44.6 % | 46.6 % | 0.557 | 3.0e-5 | 2.6e-2 |
| 1e-5 | 44.6 % | 44.8 % | 0.286 | 7.4e-5 | 1.2e-1 | 53.0 % | 55.0 % | 0.487 | 2.1e-4 | 3.0e-1 |
| 1e-4 | 54.6 % | 54.5 % | 0.249 | 2.2e-3 | 1.4 | 62.9 % | 64.4 % | 0.399 | 1.7e-3 | 3.4 |

Work is record products, a cell's bra primitives times its aux primitives,
which is what a launch loops over. The error is the largest element of the
screened gradient less the unscreened one, over every density of the pass.

- **Threshold 0 is today's pass**: within 6e-15 relative on decapentaene and
  7e-15 on gly5, against the 1e-12 bar.
- **The launches do not fall.** All 24 classes keep cells at every threshold.
- **The kernels' seconds are one launch a class, once.** On decapentaene they
  are too short to order the thresholds: 0.260 s at 1e-7, 0.304 s at 1e-6.
  The work dropped is the evidence, not the seconds.
- **The coupling** is decapentaene's third density. Its errors are 1.0e-8 at
  1e-8 and 8.0e-8 at 1e-7, on its three-centre term before the division by the
  energy gap.

## The bound

A cell is a kept pair (mn) against an aux shell P. Its estimate is

```text
est = max |Γ_mnP + Γ_nmP| · Σ [ (‖∂_A(m) n‖ + ‖m ∂_B(n)‖) ‖P‖ + ‖mn‖ ‖∂_C P‖ ]
```

the largest over the block and over every density of the pass, times the sum
over the block's functions of each norm. `‖f‖ = (f|f)^(1/2)` is the Coulomb
norm, and a derivative's norm is the largest over x, y and z.

**It is a true bound on one cell.** The Coulomb metric is positive definite,
so |(f|g)| ≤ ‖f‖ ‖g‖ for any two densities. A derivative by one centre moves
one side of (mn|P) alone, which gives each term. A contracted function's norm
is at most the sum of its primitives', and a primitive product's is exact
(`src/bound.rs`). So no component of a cell's gradient passes `est`, in exact
arithmetic. 399 cells of each system, spread over every class and launched
alone, reach at most 0.35 and 0.25 of it. The medians are 1.9e-3 and 1.0e-3,
so it is loose by a factor of several hundred on a typical cell.

**The threshold is not a bound on the gradient.** Many dropped cells add up.
Summing the bounds of an atom's dropped cells does bound its error, and that
is the table's "sum of the bounds": 5.9e-5 and 2.3e-4 at 1e-8, some 500 and
1300 times the error seen. A screen that guaranteed 1e-6 on both systems by
that sum would stop at 1e-11 and drop 11 and 17 % of the work. **1e-8 is
therefore an empirical choice from two molecules, not a guarantee.**

## What is run

- **Γ is a real one.** `gamma_dump.patch` makes the binary append each aux
  batch's Γ to `$FB_GAMMA_DUMP` just before the pass launches over it.
  - Decapentaene: the carried step of `../step_redundancy/`, from the converged
    path in `.temp/m146/runs/`. Two states' gradients and their coupling, so
    three densities in one pass; 200 AOs, 976 aux functions, 4223 of 4656
    pairs kept, 1.47 million cells.
  - gly5: the PC-NEVPT2 gradient of one root over a frontier CAS(6,6). 379
    AOs, 1861 aux functions, 10 516 of 15 753 pairs kept, 6.91 million cells.
    `../derivative_pass_share/` uses a seeded Γ there, which has no decay to
    screen on.
- **The error's path.** The blocks of the cells below the threshold are zeroed
  in Γ, then today's `EriManager::three_center_run` runs over it. Γ goes in as
  a store against identity factors at scale ½, which gives Γ back.
- **The work's path.** Today's kernels run over the cells that are left, Γ
  whole. The two gradients agree to 8e-14 relative at every threshold, so
  dropping a cell and zeroing its Γ are the same. Here one batch holds every
  aux function, 24 launches in all; the real pass makes 165 on decapentaene
  and 327 on gly5. The seconds include the cells' upload and the launcher's
  check of them.
- **"Unscreened" keeps today's pair screen**, `[eri] schwarz_threshold` at
  1e-12.
- **The shares.** Decapentaene's 0.41 s and 27.2 s are #7110's `step`, stages
  synced. gly5's 0.95 s is this page's threshold 0, and its 235.6 s the run
  that dumped Γ: a cold run with 157 s of CASSCF, the dump's writing in it.
- One run a system on the RTX 3080 (CUDA), under the card's lock, beside other
  sessions' builds. HIP was not run.

## Running it

From the repository root, after the CMake build. The dump needs a patched
binary, and the file must not exist yet, as the patch appends:

```bash
git apply experimental/derivative_screen/gamma_dump.patch
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --locked --release -p fb-steps \
    --bin free-breakfast --target-dir target/cuda
bash -c '. devtools/lib.sh && FB_GAMMA_DUMP=/tmp/a.gamma with_gpu_card cuda \
    target/cuda/release/free-breakfast <config.toml>'
git apply -R experimental/derivative_screen/gamma_dump.patch
```

Then the screen, over the same geometry (cc-pVDZ / cc-pVDZ-JKFIT, neutral):

```bash
cd experimental/derivative_screen
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --locked --release \
    --target-dir ../../target/cuda
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    target/cuda/release/fb-derivative-screen <xyz> /tmp/a.gamma'
```

Decapentaene's config is the `step.toml` of `../step_redundancy/`'s path; gly5's
is `gly5.toml`. The dumps are 0.94 and 2.14 GB. The screen takes under a minute
on either, and exits 1 when threshold 0 is past 1e-12 relative, an error is
past its sum of bounds, or a cell alone is past its bound.
