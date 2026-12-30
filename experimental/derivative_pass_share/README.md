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
  compiles each unit on its own thread with the kernel libraries' flags,
  and takes the emitted `eval_boys.h` from the generation cache entry
  `devtools/emit-kernels.py` prints, which it runs under `python3` (3.12 or
  later; `docs/build.md`, "Build and test").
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

## `store`: the Γ store assembled on the device (#5746)

Milestone 100, the first piece of #5416. The derivative pass's widened Γ
store is one adjoint's `n_aux × n_mo × n_mo`, laid `(Q, x, p)` at `Q +
n_aux (x + n_mo p)`. Today the host assembles it in `Tenants::lagrangian`'s
`store assembly` scope. That is the 3-call row "of it, the store's assembly"
in `experimental/step_redundancy/redundancy.md`'s derivative-pass table
(2.854 s on the ledger's GH200, given for scale only).
`src/bin/store.rs` builds the same store on the device and compares it with
today's:

- **Before**, `host`: a verbatim copy of that scope at adfed1fba
  (`mcscf/gpu/src/gradient.rs`, lines 2468 to 2494), with the
  `widened_on_device`, `add_store`, `symmetrized`, `down`, `up` and
  `chunk_len` it calls, also verbatim. The one change is that the pinned
  end is the harness's `PinnedBuf<f64>`, not a lease's
  `PinnedScratch<'e, f64>`. The scope zeroes the store and uploads κ's
  occupied columns. It forms the `S⁰` terms on the host, and U and V
  (chunked) as batched gemms on the device. Then it subtracts ½Λ on the
  host.
- **After**, `device`: every term on the device, from T^w and Λ already
  there, written into the store in place:
  - U = T^w's occupied rows · κ_occ, one gemm.
  - T_L = U + Uᵀ, `n_occ` geams.
  - The occupied block S⁰(T; ω, γ_L, Γ_L) + S⁰(T_L; 1, γ̄, Γ̄) is built
    block by block:
    - the core–core block, one geam (ω T + T_L);
    - the core–active block, one gemm a source against γ;
    - the active–active block, an `a² × a²` gemm a source over its copied
      `q × a²` block, then one geam into place.
  - S̄ = S̄⁰ + S̄⁰ᵀ, the same blocks, then `n_occ` geams.
  - The store written whole by three geams: the occupied block − ½Λ, and
    −½Λ everywhere else.
  - V = S̄ · κ_occᵀ added into the store's occupied rows of every column,
    one gemm.

  Nothing is chunked, and no element of the store crosses the bus.

The inputs are seeded uniform in [-1, 1) at L-RSB's dimensions: T^w, three
adjoints' κ, γ_L, Γ_L and Λ, and the average's γ̄ and Γ̄. The three adjoints
are two states' gradients at ω = 1 and their coupling at ω = 0. All three
device stores are held at once, as the sizing below allows. Each is
downloaded and compared with the host's.

### Sizing

Dimensions are L-RSB's, as `mcscf/gpu/src/gradient.rs` states them:
`n_aux` 2578, `n_occ` 99 (87 core + 12 active) and `n_mo` 530. It takes
`n_ao = n_mo = 530` (cc-pVDZ spherical, nothing dropped). The card is an
H100 PCIe (x86) with 80 GB.

| Array | Doubles | GB |
|---|---|---|
| One adjoint's widened store, n_aux·n_mo² | 724,160,200 | 5.79 |
| The three adjoints' stores | 2,172,480,600 | 17.38 |
| Its partner T^w (one, shared) | 724,160,200 | 5.79 |
| **Stores + partner held on the device** | | **23.17** |
| Λ, if it also sits on the device (#5413's question), per adjoint / three | 724M / 2.17G | 5.79 / 17.38 |
| U and S̄'s n_aux·n_occ² product (already on the device today) | 25,266,978 | 0.20 |
| Γ over the whole aux at once (today it is 61 batches) | 724,160,200 | 5.79 |
| B, n_aux·n(n+1)/2 (already resident) | 362,763,270 | 2.90 |

All three adjoints fit at 80 GB. They take about 23 GB, or about 41 GB with
Λ resident, beside B and the ERI buffer. So the prototype holds all three at
once, not one adjoint at a time. The run held T^w, the three stores and one
Λ buffer, re-uploaded for each adjoint: 28.97 GB, plus 0.8 GB of
`n_aux·n_occ²` scratch.

**The pass's declared device peak could not be printed.** It is the
`mem_budget` of `fb-mcscf`'s `Tenants::with_adjoint`, whose ERI buffer is
`fb_mcscf::gradient::adjoint_least`. This crate does not depend on
`fb-mcscf`, and adding that dependency is outside this piece.

### The rows

These come from one run of `store` at L-RSB's dimensions on the H100 PCIe
(x86), CUDA, with the card's lock held. Each time is a synced host wall time.
`device` had one untimed call before adjoint 0's timing, so the BLAS
library's first kernel loads are not counted.

| Row, H100 PCIe (x86) | calls | before, s | after, s |
|---|---|---|---|
| The store's assembly | 3 | 5.892 | **0.036** |
| &nbsp;&nbsp;adjoint 0 (ω 1) / 1 (ω 1) / 2 (ω 0) | 1 each | 1.964 / 1.961 / 1.967 | 0.012 / 0.012 / 0.012 |
| Λ's upload (pageable, one copy an adjoint) | 3 | none, Λ is read on the host | 1.983 |
| T^w's upload (one, shared; not the assembly's) | 1 | none, T^w is on the host | 0.659 |

- **The check.** Each adjoint's device store matched the verbatim host
  copy element by element. The worst max |Δ| was 1.2e-15 of max |store|
  (2.3e-13 against a max |store| near 2e2), against the issue's bar of
  1e-12. The bar comes from fp64 rounding over the longest sum, `n_mo` =
  530 terms: 530 · 1.1e-16 ≈ 6e-14.
- **The verdict.** On the device the assembly is 0.036 s, against 5.89 s
  on the host on this card, a 160× cut. Once the assembly is on the device,
  the cost that remains is Λ's upload: 0.66 s an adjoint, about 9 GB/s from
  pageable memory. It goes only if Λ is made on the card (#5413). T^w goes
  the same way once the transform leaves it there (#5747 and #5748).
- The ledger's GH200 row (2.854 s) is from another machine and is given for
  scale only. On this x86 host the "before" is 1.96 s an adjoint.

### Running it

```bash
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --locked --release --bin store
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/derivative_pass_share/target/release/store [n_aux n_core n_act n_mo]'
```

With no arguments it runs at L-RSB's dimensions. It needs about 30 GB on the
card and about 24 GB of host memory.

## `fit`: the fit on device arrays (#5747)

Milestone 100, from #5416's split. `src/bin/fit.rs` builds L-RSB's
manager (cc-pVDZ / cc-pVDZ-JKFIT, 530 AOs, 2578 aux functions, `[eri]`'s
defaults, the ERI buffer at least the gradient pass's calls' least) and
seeds, uniform in [-1, 1), three adjoints' widened stores and their
partner T^w, `n_aux × n_ao²` each: 23.17 GB, held whole on the card. In one
process, on one bus, it runs:

- **before**: `EriManager::fit` over host copies of the same arrays, one
  call for the three stores against the one partner, as `mcscf`'s
  `with_adjoints` calls it. Its rows are its own scopes.
- **after**, on the device arrays: the partner and each store solved in
  place by one `fb_recipes::trsm` each against L (the build's
  `fb_recipes::cholesky` of the same metric), X_z = Ã_z B̃ᵀ by one gemm,
  W_z = ½(X_z + X_zᵀ) by one geam, and the three W down. Nothing goes up:
  the stores are made on the device (`store`) and stay there for pass two.
- **a variant of the product**: each store's gemm cut along its m columns
  into gemms of 16384, summed in X.

Every stage syncs (`sync_stages`), so each row is the device's time. One
run, on an NVIDIA H100 PCIe 80 GB (x86), the card's lock held, the release
binary. Seconds:

| Row | before, `EriManager::fit` | after, device arrays |
|---|---|---|
| `upload` | 2.782 (204 chunks) | none |
| `trsm` | 1.320 | 0.843 |
| `product` | 0.361 | 0.759 (one gemm a store); 0.455 in cuts of 16384 |
| `download` | 2.009 | 0.101 (the three W) |
| `weight` | 0.003 | (in `download`) |
| **the fit** | **6.477** | **1.703** |

- The 204 chunks are 68 a store of about 4131 columns: the ERI buffer at
  the default limit and the pass's least. Upload and download, the host's
  copies through the staging and the PCIe transfers, are 4.79 s of the
  6.48 s, and the device arrays drop all of it but W's 0.10 s.
- The trsm is faster whole (0.84 against 1.32 s). The product is not: one
  gemm with k = 280 900 runs at about 15 TFLOP/s, against 31 in
  production's chunks of about 4131 columns, and cuts of 16384 land
  between (0.455 s). A port cuts the product along k. `product_cut.md`
  (#7112) measures the cut at ten widths and six aux counts on the
  workstation's two cards.

**The check.** κ₂(L) = 1.2073e4, from the eigenvalues of L Lᵀ (8.9655e-6
to 1.3067e3). The bar is ‖Δ‖_F ≤ 10 · n_aux · u · κ₂(L) · ‖·‖_F =
3.4236e-8 ‖·‖_F, the fp64 forward-error bound of a triangular solve of
length n_aux with 10× margin. Each fitted store equals production's to
the bit (‖Δ‖_F = 0 against a bar of 1.21e-2). Each W is within
‖Δ‖_F / ‖W‖_F ≤ 1.76e-14 (4.5e-15 in cuts), the largest ‖Δ‖_F 3.01e-6
against its bar of 5.97: every compare `ok`.

```bash
cargo build --locked --release --bin fit
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/derivative_pass_share/target/release/fit \
    .temp/nevpt2/rsb/sim/261213/LRSB_S1_trans.xyz 1'
```

## `pass_two`: pass two from the device store, and the pass's total (#5748)

Milestone 100, the last piece of #5416's split. Today's pass two
(`EriManager::three_center_run`) reads the fitted stores from the host:
for each aux batch it gathers the batch's rows of every store into pinned
memory and uploads them (the ledger's "pass two's rows of the store up",
2.69 s over 61 batches on its GH200, for scale only). `src/bin/pass_two.rs`
builds L-RSB's manager as `fit` does and seeds, uniform in [-1, 1), three
adjoints' fitted stores (`n_aux × n_mo²`, 17.38 GB, held whole on the
card), the factor C (left and right, scale −1, as `with_adjoints` hands
them) and each adjoint's four Coulomb pairs. In one process it runs:

- **before**: `three_center_run` over the host copies of the stores, one
  run of the three densities. Its rows are its own scopes.
- **after**, `device pass two`, at the same aux batches (the manager's
  `gradient_width()` after its run, cut into whole aux shells as its
  `aux_batches` cuts them):
  - `rows`: each store's rows of the batch copied into the batch's block
    by one geam with lda = n_aux. The copy is exact, with no host round
    trip.
  - `gamma`: Γᴷ = 2s (S Cᵀ) C and each pair's Γᴶ += d ⊗ vec D, the same
    gemms today's pass makes, density by density.
  - `launches`: `fb_integrals_sys::three_center_gradient_class` over
    every class and aux momentum of the batch, the three densities in one
    launch. The pass's own loop is `pub(super)`, so it is rebuilt here
    over the crate's records (`share`'s, now in `src/lib.rs`). Its cells
    (`cells`, the host's write) are cut as `split.rs` cuts them, one
    launch a class and momentum, not cut into `slot`s.

Every stage syncs (`sync_stages`). One run, on an NVIDIA H100 PCIe 80 GB
(x86), the card's lock held, the release binary. 80 batches of at most 34
rows, 23 665 kept pairs over 6 classes, 1314 launches. Seconds:

| Row, H100 PCIe (x86) | calls | before, `three_center_run` | after, device store |
|---|---|---|---|
| `rows` (the store's rows up / the geam) | 80 | 5.556 | **0.028** |
| `gamma` (the Γᴶ and Γᴷ gemms) | 80 | 0.305 | 0.297 |
| `launches` (the three-centre kernels) | 80 | 3.022 | 2.855 |
| &nbsp;&nbsp;of it, `cells` (the host's write) | 1314 | 1.319 | 1.864 |
| **pass two** | 1 | **8.885** | **3.179** |

- The row upload goes, 5.56 s to 0.03 s. Γ's gemms are the same calls.
  The kernels are the same launches. This run's `cells` writer is slower
  than production's `CellRun` (1.86 against 1.32 s), and a port keeps
  production's.
- 80 batches, not the ledger's 61: the ERI buffer here is the default
  limit raised to the pass's least, not the real plan's (#5747's caveat).

**The check.** For each density, ‖Δg‖_∞ ≤ 1e-10 ‖g‖_∞ against
`three_center_run` over the same seeded store. The bar comes from fp64
rounding: the copy is exact and the gemms are the same calls, so what is
left is the kernels' order of adds onto each atom, at most about 10⁵ to
10⁶ cell contributions at L-RSB, so N · u ≲ 1e-10. Seen: 2.5e-14,
1.2e-14 and 1.2e-14 (‖Δg‖_∞ at most 9.3e-10 against ‖g‖_∞ near 3.8e4),
all `ok`.

### The derivative pass's three pieces, before and after

Each piece's rows come from its own run on this H100 PCIe (x86), so the
sums are projections (p):

| Piece, H100 PCIe (x86) | before, s | after, s | run |
|---|---|---|---|
| The store's assembly, 3 adjoints | 5.892 | 0.036 | `store` (#5746) |
| The fit | 6.477 | 1.703 | `fit` (#5747) |
| Pass two | 8.885 | 3.179 | `pass_two` (this) |
| **The three, summed** | **21.254 (p)** | **4.918 (p)** | |

- The saving is 16.34 s (p) over the three pieces on this card.
- Λ's upload (1.983 s, `store`) is not in "after": it goes only if Λ is
  made on the card (#5413 found it fits). With Λ still from the host,
  "after" is 6.901 s (p).
- The pass's other rows were not measured on this box and do not change:
  the adjoints' RDMs, J/K and Fock, the Coulomb vectors, T^w's
  transform and the rest. They are 1.82 s on the ledger's GH200.
- Not here: the absolute 1e-10 hartree/bohr check on the real step's
  inputs. That belongs to the port.

```bash
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --locked --release --bin pass_two
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/derivative_pass_share/target/release/pass_two \
    .temp/nevpt2/rsb/sim/261213/LRSB_S1_trans.xyz 1'
```

It needs about 25 GB on the card and about 18 GB of host memory.
