# `derivative_pass_share`: the derivative pass's generation against its contraction

Issue #4810, milestone 90. The derivative pass (`EriManager::gradient_stores`
over the `ssgeri3<la, lb, lP>` kernels that `tools/emit/df_gradient_kernels.py`
emits through FelizJueves) runs once for each property. A QD state's gradient
and a coupling are two passes over the same derivative integrals at two
adjoints. One kernel that contracts k adjoints against one evaluation of the
integrals pays only if generating the integrals is the kernel's cost, and
contracting them is not. This crate measures both, on three classes of gly5
at the molecule's own scale.

All the numbers come from one NVIDIA H100 80GB HBM3 (CUDA 13.0, driver
580.196.11), with the card's lock held. HIP was not run.

## What is built

- **`emit.py`** writes four free kernels per class into `kernels/gen/`,
  each named `dps_<form>_<la><lb><lP>`:
  - `one`: today's kernel. It is `build_geri3_kernel(cls, spherical=True,
    **forced("geri3", cls))`, the same call `tools/emit/df_gradient_kernels.py`
    makes. Its text equals the committed `ssgeri3_<cls>.cu` except for the
    name and the template header.
  - `d3`: FelizJueves's SEVERAL DENSITIES form at `max_dens = 3`, which
    contracts three adjoints against one evaluation.
  - `d6`: the same form at the tree's `max_dens = 6` (`ssgeri3_d6`),
    launched at three adjoints.
  - `floor`: `one`'s text with every read `M[...]` of the adjoint replaced
    by `1.0`. It forms the derivative integrals and sums them, weighted only
    by the spherical transform, and reads no adjoint: the generation alone.

  The emitter can already contract k adjoints in one kernel, so no
  FelizJueves change was needed. It offers that only in the per-thread
  low-stack form, though, and that is the limit (1, 1, 2) runs into below.
- **`kernels/launch_<cls>.cu`** holds a class's four kernels and one launch
  entry (`kernels/launch.h`). The entry takes the arguments
  `fb_three_center_gradient_class` takes, and launches one thread per cell
  with four warps to a block, as the workspace's launcher does. `build.rs`
  compiles each unit on its own thread with the kernel libraries' flags.
- **`src/bin/share.rs`** builds gly5's pass inputs:
  - the cc-pVDZ records, formed on the device by `mmd_records`;
  - the pairs that the build's screen keeps at `schwarz_threshold`'s
    default of 1e-12;
  - every class's cells, the kept pairs against each aux shell of the
    class's momentum, cut into sub-cells at the launcher's target as
    `split.rs` cuts them;
  - one aux batch holding all 1861 aux functions. Γ is seeded uniform in
    [-1, 1), with three adjoints.

  The binary then does three things:
  - **The sweep.** It runs today's kernel at one adjoint over every class
    gly5 has, through the workspace's own launcher.
  - **The timings.** For each of the three classes it times every form
    over one synced launch, after one warm-up launch.
  - **The checks.** Each of `d3`'s and `d6`'s three gradients is compared
    with `one`'s at that adjoint, and `floor` with `one` at an adjoint of
    ones.

## The sweep: which three classes

The issue named (pp|d), (pd|f) and (dd|g). It allowed the three that lead a
gly5 pass to be used instead, and those are different. cc-pVDZ-JKFIT has no
g functions on gly5's atoms (C, H, N, O), so (dd|g) is not in the pass at
all. Today's kernel at one adjoint, kernel time from an `nsys` run of the
binary (`cuda_gpu_kern_sum`), in ms:

| Class | ms | | Class | ms | | Class | ms |
|---|---|---|---|---|---|---|---|
| **(pp\|f)** (1,1,3) | **15.01** | | (pd\|f) (1,2,3) | 8.05 | | (ss\|s) (0,0,0) | 4.59 |
| **(pd\|d)** (1,2,2) | **14.84** | | (sd\|d) (0,2,2) | 6.08 | | (dd\|f) (2,2,3) | 3.93 |
| **(pp\|d)** (1,1,2) | **14.68** | | (sp\|s) (0,1,0) | 5.94 | | 10 classes more | 19.66 |
| (sp\|d) (0,1,2) | 10.85 | | (pp\|p) (1,1,1) | 5.90 | | | |
| (sp\|f) (0,1,3) | 10.11 | | (sd\|f) (0,2,3) | 5.79 | | | |
| (pd\|p) (1,2,1) | 9.06 | | (sp\|p) (0,1,1) | 4.94 | | **24 classes** | **139.43** |

The three leaders, (pp|f), (pd|d) and (pp|d), take 44.5 ms, 31.9 % of the
kernels' 139.4 ms at one adjoint. These are the three timed below.

The sweep's own synced times, printed by the binary, are about 15 ms a
launch higher than `nsys`'s kernel times (320 ms in all). That is the
safe launcher's host check of the cells and their upload, which the harness
does for each call. They are not used.

## The table

From one run (`share`, the second section of its output). Times are ms a
launch, a synced host wall time after one warm-up launch:

| Class | cells | one | one ×3 | d3 at 3 | d3 / (one ×3) | d3 at 1 | d6 at 3 | floor | floor / one |
|---|---|---|---|---|---|---|---|---|---|
| (pp\|f) (1,1,3) | 105 714 | 15.063 | 45.299 | 22.257 | **0.491** | 15.152 | 27.336 | 10.842 | **0.720** |
| (pd\|d) (1,2,2) | 99 663 | 14.874 | 44.655 | 21.947 | **0.491** | 15.584 | 32.093 | 11.748 | **0.790** |
| (pp\|d) (1,1,2) | 162 491 | 14.483 | 43.460 | 41.053 | **0.945** | 26.619 | 51.478 | 6.507 | **0.449** |
| **The three** | | **44.420** | **133.414** | **85.257** | **0.639** | | | **29.097** | **0.655** |

- **The generation is two thirds of today's kernel.** `floor / one` is 0.72
  and 0.79 for (pp|f) and (pd|d), whose `one` is already the low-stack form.
  It is 0.45 for (pp|d), whose `one` is the unrolled form. That form reads
  the adjoint into 45 spherical slots and carries them to 54 Cartesian
  weights a cell, every one summed into the integrals,, so the contraction is most of its cost. Over the three classes
  the generation's share is 0.655 (**computed**: 29.097 / 44.420).
- **The k = 3 kernel halves three passes where the form does not change.**
  `d3` at three adjoints costs 0.49 of three `one` launches for (pp|f) and
  (pd|d). At one adjoint it is level with `one` (15.15 against 15.06, and
  15.58 against 14.87), so the shared form costs nothing there. For (pp|d)
  it saves only 5 %, because FelizJueves offers several adjoints only in
  the low-stack form. At one adjoint that form costs 1.84× the unrolled one
  (26.6 against 14.5 ms).
- **`d6` at three adjoints is slower than `d3`** in every class: 1.23×,
  1.46× and 1.25×. A kernel sized for six adjoints pays for that size when
  it is given three.

## What it would save at gly5

All **computed** from the tables above, for gly5 on this H100:

- **Measured, k = 3, the three classes**: three passes' kernels at
  133.4 ms fall to 85.3 ms, a saving of 48.2 ms.
- **Estimated, k = 3, every class**: 48.2 / 0.319 ≈ **151 ms** for three
  adjoints, if the other 21 classes share as these three do.
- **Bound, a state and its coupling (k = 2)**: perfect sharing saves one
  generation, 0.655 × 139.4 ≈ **91 ms** a step.

Against the step these are small. On the RTX A6000, gly5's derivative pass
is 16.4 s, its Z-vector 38.8 s and its whole NEVPT2 response 72.6 s
(`docs/measured/nevpt2_gradient.md`). On the H100 the kernels of one pass
take 0.14 s at one adjoint, so on this card the derivative kernels are
not where a carried step's time goes, and sharing the generation saves at
most about 0.1 to 0.15 s a step. The rest of the H100 pass, the Γ build
and the fit, was not measured here. A card with slow fp64, such as the A6000,
spends much more of its pass in these kernels,
and there the same shares give a larger saving.

## Building and running it

The crate sits outside the workspace, and no gate builds it. Build the CMake
project first (`cmake --preset cuda && cmake --build --preset cuda` from the
repository root, or set `FB_RUST_BUILD_DIR` to point at a build). Then, here:

```bash
./emit.py                      # only after a FelizJueves bump: the kernels are committed
cargo build --locked --release
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/derivative_pass_share/target/release/share'
```

It takes an xyz path as its one argument, and the default is
`tests/data/gly5.xyz`. The sweep's kernel times come from the same binary
under `nsys profile -t cuda`, read with `nsys stats -r cuda_gpu_kern_sum`.

The acceptance lines, from the run above: every one of the 21 compares is
`ok`. The bar is 1e-12 of the largest element, and the largest error seen
is 8.5e-15. That covers `d3` and `d6` at each of three seeded adjoints
against `one`, and `floor` against `one` at an adjoint of ones, in each
class.
