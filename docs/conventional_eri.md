# Rust rebuild: the conventional ERI

The full four-index ERI of a small molecule, `[eri] mode =
"conventional"`: every (mn|ls) computed once per geometry into two
symmetric slabs over AO pairs, and each SCF iteration's two-electron Fock
matrix one BLAS pass over them. It is exact where the density-fitted
default is fitted, so it is the reference the DF path is held to at the
size where both run, and the mode a basis with no fitting set needs. This
page is its design: the packing, the two slabs and how they are built,
the pass, the split over GPUs, what it holds, what refuses it, and "The
landing", the issue that builds each piece. Each piece's own answers live
in the artefact they belong in, its doc comment, its contract or its test
([`design.md`](design.md), "Where a design lives"), and this page keeps
only what spans the pieces, as [`gradient.md`](gradient.md) does.

It supersedes the conventional mode of the old layer (#1877): one packed
`n_pp × n_pp` tensor whole on each card, K's matrix gathered from it by a
permutation kernel, removed with that layer (`f5bd0689`) because a tensor
above O(N²) is never resident whole on a card
([`memory.md`](memory.md), "Batched only").

## The decisions

| Question | Decision | Why |
|---|---|---|
| What is stored | `G = A − ½ X` always, and `X` as well when the plan has an open shell; never `A`, J's tensor, on its own | A closed shell's Fock matrix needs `J − K/2` alone, which is one slab; an open shell's needs K of the spin density apart, which is `X`. J and K apart follow from the two ("What a plan holds") |
| How a slab is stored | Its lower triangle, row pair at or after column pair, on the host heap in packed rows; a batch on a GPU as a rectangle | Each slab is symmetric, so the triangle is all of it; the packed rows are the basis's alone, so the slab, its file and the heap's budget do not move with the limit, and the rectangle is what BLAS reads |
| How a slab is built | One FelizJueves class-kernel family (`eri/full_eri`) and a sequence of scatter passes over it per slab, each a pairing and a scale added into the zeroed batch | Every target block has one owner in each pass, so a row batch is a set of tasks, and no pass needs a tensor whole: the old mode's gather of `X` from a whole `A` is gone |
| How the GPUs split it | Rows: each GPU builds a contiguous run of rows, the runs cut by the triangle's area, and keeps resident only rows it built | A GPU's resident rows are whole from its own build, so there is no fill and no peer or host traffic beyond the rows that stream |
| What a pass is | Plain BLAS over each row batch's rectangle: a gemv and its transpose for the part left of the batch's diagonal square, a symv for the square (gemm and symm for several vectors) | The pass is bandwidth-bound over `n_pp²/2` elements; nothing a kernel of the tree's own would do better, and no bitwise goal: tolerance bars |
| Derivatives | Not built: the gradient and the Hessian refuse the mode | Their kernels are DF's; a conventional derivative is a family of its own, out of scope |

## The mode

### The packing

AO pairs `m >= n` of the spherical basis are numbered

```text
pidx(m, n) = m (m + 1) / 2 + n,    n_pp = n_ao (n_ao + 1) / 2,
```

and `pidx` is taken symmetric, `pidx(n, m) = pidx(m, n)`. A symmetric
density `D` packs to

```text
Dp[pidx(l, s)] = D_ls + D_sl   (l != s),    Dp[pidx(l, l)] = D_ll,
```

so a sum over every ordered pair `(l, s)` is a sum over packed pairs. A
packed product `y` unpacks to the symmetric `F_mn = F_nm = y[pidx(m, n)]`.
This is FelizJueves's packing (`eri/full_eri/packed.py`), unchanged.

### The tensors

Each is a symmetric `n_pp × n_pp` matrix over packed pairs:

```text
A[(mn), (ls)] = (mn|ls)                               J = A Dp
X[(ls), (mn)] = ½ ((ml|ns) + (ms|nl))                 K = X Dp
G             = A − ½ X                               J − K/2 = G Dp
```

`X` is well defined on pairs (swapping `m` and `n`, or `l` and `s`,
swaps its two terms) and symmetric. A slab is stored as its lower
triangle alone: element `(r, c)`, row pair `r` and column pair `c`, for
`c <= r`. The symmetric `D` is a contract of every product: a
non-symmetric one gives J of its symmetric part through `Dp` and a wrong
K, and the antisymmetric tensor it would need is out of scope.

### What a plan holds

- **A closed shell: `G` alone.** The Fock matrix's two-electron part is
  `G Dp(D)`, one vector through one slab.
- **An open shell (ROHF): `G` and `X`.** With `Dt = Da + Db` and
  `Ds = Da − Db`,

  ```text
  F_alpha − H = G Dp(Dt) − ½ X Dp(Ds)
  F_beta  − H = G Dp(Dt) + ½ X Dp(Ds)
  ```

  since `J(Dt) − K(Da) = J(Dt) − ½ K(Dt) − ½ K(Ds)`: one vector through
  each slab, in one pass.
- **J and K apart**, for the tests and any later caller: `K = X Dp`,
  `J = (G + ½ X) Dp`, so they need `X`. A product that needs `X` from a
  manager built without it is a `Result` naming what the plan lacked,
  never a panic and never a second build.

### The build

Each slab is built a row batch at a time by a sequence of scatter passes
over the same class kernels, each pass a pairing (which two AO indices of
the quartet form the row pair: `(mn)(ls)`, `(ml)(ns)` or `(ms)(nl)`), a
and a scale, each added into a batch zeroed before the first:

```text
G += (mn|ls)        G += −¼ (ml|ns)        G += −¼ (ms|nl)
X += ½ (ml|ns)      X += ½ (ms|nl)
```

- **Every target block has one owner in each pass.** The staging lists,
  for a row batch, the canonical shell quartets each pass needs, and each
  block of the batch is written by one task of the pass. Its adds are
  atomic all the same, so that a task whose pairs are deep contractions
  is launched as sub-tasks over their records ([`gpu_layer.md`](gpu_layer.md),
  "Deep contractions"). A pass's diagonal cases (a shell pair with itself, a row block
  equal to its column block, the two exchange terms coinciding) are the
  staging's skip rules, each with a test of its own in FelizJueves.
- **No pass needs a tensor whole.** Every pass writes only the rows of
  its batch, from integrals it evaluates, so `X` and `G` are built
  without `A` existing anywhere.
- **Rows are cut between shells.** A row batch is the pairs `(m, n)`
  whose larger index `m` lies in a contiguous run of shells: every shell
  pair's rows lie in one batch, so a task never straddles two, and the batch is
  the contiguous rows `start..end` in `pidx` order.
- **The screen.** `[eri] schwarz_threshold` drops a task of a pass whose
  pair bounds' product is under it, by that pass's own pairing:
  `Q_mn Q_ls` for `(mn|ls)`, `Q_ml Q_ns` for `(ml|ns)`. A dropped term
  adds nothing and a block every pass dropped is zero, so an element of
  `G` is within 1.5 times the threshold of the unscreened one and an
  element of `X` within the threshold. The build reports, per pass, the
  blocks it dropped and their bound, as B's build does. The slabs stay at
  the unscreened size, so the budget does not depend on the threshold,
  and 0 is the unscreened build.
- **Spherical throughout.** The kernels write real solid harmonics on all
  four indices; no slab has a Cartesian index
  ([`gradient.md`](gradient.md), "Spherical throughout").
- **Through f, then g.** The family is emitted through f first and raised
  to g (`ERI_L_MAX = 4`, 120 classes); a basis past the mode's limit is
  refused at planning, naming the shell.

### The layout

- **On the host, packed rows.** A slab on the heap is its triangle row
  by row, row `r`'s `r + 1` elements at `r (r + 1) / 2`: `n_pp (n_pp +
  1) / 2` doubles, a shape the basis alone fixes. A row batch is one
  contiguous range of it.
- **On a GPU, the batch's rectangle.** Rows `start..end` of a slab are
  `(end − start) × end`, row `r` at `(r − start) · end`, its columns
  `0..=r` written and the upper half of the diagonal square,
  columns `r + 1..end`, neither written nor read. The build writes a
  batch in this form, the ring's staging turns it into packed rows on the
  way to the heap and back on the way up, and resident rows are kept as
  their batches' rectangles. The square's unread half costs a batch
  `(end − start)² / 2` elements against its `(end − start) · end`, at most
  half and small once `end` is past the batch width.
- **No index reaches `n_pp²`.** A launch indexes its batch's rectangle
  relative to `start`, so a flat index is bounded by the batch's elements,
  which the binding checks fit an `i32` in every build. `n_pp²` passes
  `i32` at `n_ao` near 304, and nothing forms it.

### The pass

Every product of the mode is `y = S x` for a slab `S` and one or more
packed vectors `x`, from the lower triangle a row batch at a time. With
`T = S[start..end, 0..end]`, the batch's rectangle, `L` its first
`start` columns and `Q` its diagonal square:

```text
y[start..end] += L x[0..start]           gemv (gemm for several x)
y[0..start]   += Lᵀ x[start..end]        gemv, transposed
y[start..end] += Q x[start..end]         symv over Q's lower half (symm)
```

- **Each GPU passes over its own rows**, the resident ones where they lie
  and the rest streamed through its ring from the host slab, into a whole
  `n_pp` fragment of each `y`.
- **The vectors cross from gpu0** as a J/K pass's densities do, and the
  fragments are summed onto gpu0 by `fb_core_gpu::device::reduce`, none
  on one GPU and a host sum for logical GPUs sharing a card
  ([`programming_model.md`](programming_model.md), "The EriManager").
- **Through `GpuResources`.** gemv, gemm and their symmetric forms are
  library calls on the GPU's handles; one `GpuResources` lacks is added
  there, beside `gemv`, never reached through `wwr-sys`.
- **Packing is O(n_ao²), one launch each way.** `Dp` is formed from `D`
  (`fb_integrals_sys::pack_lower`) and `y` unpacked into the caller's
  matrix (`unpack_lower`) on gpu0, outside the pass. As `n_ao` row copies
  each, the pack and the unpack were 10% of a benzene cc-pVDZ SCF turn
  (0.97 of 9.7 ms) and 5.3% of a cc-pVTZ one (1.6 of 30.1 ms) on an RTX
  A6000, the stages synced: launches, not work. The one launch each
  takes the turn to 8.8 and 28.4 ms (#2358).
- **Tolerance, not bitwise.** The pass is held to PySCF's exact `get_jk`
  at the path bar, 1e-10 of the largest element; the reduce's order, the
  batch cuts and resident against streamed rows move only rounding, and
  none is promised bitwise ([`design.md`](design.md), "Whether it
  splits").

### Every GPU

- **Rows by area.** Each GPU builds a contiguous run of shell row blocks
  of both slabs, the runs cut so each GPU's share of the triangle's
  elements is as near equal as whole shells allow: a row's cost is its
  length, so cutting by row count would give the last GPU most of the
  work.
- **No fill.** A GPU builds every column of its rows, so its resident
  rows are whole from its own build. Nothing crosses between GPUs in the
  build, and the host receives only the rows that stream.
- **One reduce a pass.** Each GPU's rows contribute to `y` above and left
  of them, so every GPU holds a whole-length fragment, summed onto gpu0
  once per pass, one vector or several in one call.

### What it holds

By [`memory.md`](memory.md), "Batched only": the slabs are built and
passed a batch at a time and never required resident.

- **The host heap is each slab's home**, packed rows, about `n_ao⁴`
  bytes a slab in fp64 (`n_pp² / 2` elements). On one GPU the slab is
  charged past the resident rows, which never reach the host
  ([`memory.md`](memory.md), "Heap past the placed rows"); on several the
  resident rows are no slab's first rows, so the slab is whole and their
  pages are given back once the build has placed them
  ([`memory.md`](memory.md), "Heap given back"). With `[eri] write` or
  `load` the slab is whole on any GPU count and every row lands on it,
  the resident ones too, so `g.npy` and `x.npy` are the slabs' bytes as
  they are, and a load uploads each GPU's resident rows from it.
- **Each GPU holds the ring and its resident rows inside `[eri]
  mem_per_gpu`**, as B's: the batch rectangles' buffer and its pinned
  staging, the widths chosen within the limit, and as many resident
  rows, the first of its run, as the limit leaves beside them, or with
  the key unset the whole shell row blocks the remainder the final node
  grants holds, the batch they end inside cut there
  ([`memory.md`](memory.md), "The final node"). Two slabs share the
  buffer, the ring and the limit, and their resident rows are split
  between them. The vectors and fragments are O(n_pp) each.
- **The buffer holds the plan's widest product.** A product's packed
  vectors, one a slab a matrix it fills, its fragments and their host
  ends, and on gpu0 the two `n_ao × n_ao` matrices a density is combined
  and packed in, are tenants of the ERI buffer beside the ring, sized at
  planning for the widest product the plan asks for: through `G` and `X`
  into two matrices with an open shell, through `G` into one without. The
  least limit is taken at that product, so a product allocates nothing
  and the dry budget's table is the run's.
- **The width is bytes, not rows.** A batch's rectangle grows with its
  `end`, so at one limit the batches narrow along the triangle. The least
  limit is the ring's buffers each holding the shell row block whose
  rectangle is largest, `(end − start) · end` elements, near the
  triangle's end; under it the plan is refused, naming the key, its value
  and the least.
- **An fp32 copy** (`[eri] fp32_copy`) of each slab is written by the
  build beside it, each element the slab's cast to `f32`: a streamed row
  cast on the host as it lands, a GPU's resident rows cast on the GPU
  after its last batch. It is resident and streamed as the slab is, one
  residency decision: a resident row costs 12 bytes an element where the
  slab alone is 8, so a limit or a remainder holds fewer rows, and the
  host holds half as much again. The ERI buffer adds an fp32 pass's
  vectors and one batch's products in `f32`; without the key the plan is
  the one without it. No file holds the copy: a load recasts it from the
  slab it reads, as B's is ([`step_files.md`](step_files.md),
  "Postponed").
- **An fp32 pass** reads the copies through the same BLAS lines in
  `f32`, the packed vectors cast once on each GPU, each batch of each
  slab formed apart and folded into the fp64 fragment by the
  mixed-precision axpy, so an `f32` sum spans one batch, at most `n_pp`
  terms, and the rest is fp64. Each element `r` of a product is then
  within `(γ_{n_pp + 2} + 2 γ'_{2 n_pp + n_gpus}) Σ_s Σ_c |S_s[r, c]|
  |x_s[c]|` of the fp64 pass's, `γ` at `f32`'s unit roundoff and `γ'` at
  `f64`'s: the two casts and a dot product of at most `n_pp` terms, then
  the fp64 folds and the reduce, in both passes. For water in cc-pVDZ
  the `f32` term is `1.8e-5`. The SCF's early iterations run it by the
  DF path's switch rule (`[scf] fp32_until`, `max_fp32_iterations`):
  the bound puts the residual's fp32 floor under the default bar, so the
  bar switches before the cap, and the fp64 turns after it converge to
  the fp64 loop's energy.

### The sizes

One fp64 slab, its packed triangle:

| Basis | n_ao | n_pp | Elements | Bytes |
|---|---|---|---|---|
| Water, cc-pVDZ | 24 | 300 | 45,150 | 353 KiB |
| Benzene, cc-pVDZ | 114 | 6,555 | 21,487,290 | 164 MiB |
| | 200 | 20,100 | 202,015,050 | 1.51 GiB |
| | 300 | 45,150 | 1,019,283,825 | 7.59 GiB |
| | 500 | 125,250 | 7,843,843,875 | 58.4 GiB |

An open shell holds two, and the fp32 copy half as much again each. The
host cap bounds the mode, and the budget refuses a plan past it like any
other.

### What refuses the mode

Each at planning, before anything runs:

- **`[eri] aux_basis` beside the mode**, which has no fitting set.
- **A step that needs fitted derivatives**: `df_gradient`, `df_hessian`,
  `hessian_response` and MP2's `df_gradient`, each in its own `mem_budget`,
  first, with one message, `Unsupported`: `the <step> step needs the
  fitted ERI's derivatives, which [eri] mode = "conventional" has none
  of`. The plan holds the step, and budget mode, so `--budget-only` too,
  returns the first such step's refusal in the DAG's order, `df_gradient`'s
  for a gradient or a Hessian; beside the mode `hessian_response` asks for
  no MO store, which holds the fitted tensor's blocks.
- **A basis past the mode's angular momentum**, naming the shell.
- **An `[eri] mem_per_gpu` under the least**, naming the key, its value
  and the least.
- **A plan whose slabs do not fit the host cap**, the budget's refusal
  with the whole table ([`memory.md`](memory.md), "The final node").

## The landing

### Config

`[eri] mode`, `"df"` by default, or `"conventional"`, with `[eri]
aux_basis` then left out and refused if given. The other `[eri]` keys
keep their meaning: `mem_per_gpu`, `ring`, `schwarz_threshold`,
`fp32_copy`, `load` and `write`. `eri` builds the mode's manager, with
`X` exactly when the plan has an open shell, and the `scf` step's loop
(`fb-scf`), closed and open shell alike, takes its two-electron terms
from it through the interface it calls for J and K, so neither shell has
a second path. `examples/` gains one
closed-shell and one open-shell config, run by `fb-steps`' tests.

The mode's plan keeps `metric`, which holds nothing there: `eri` reads it
by type (`Step::Reads`), so the DAG is the same in both modes, and
`[metric]`'s `load` or `write` beside the mode is refused. `[eri]
fp32_copy` keeps the slabs' fp32 copies ("What it holds"), and the
`scf` step's loop runs its fp32 early iterations over them through the
same call.

### Files

`eri` writes `g.npy` and, with an open shell, `x.npy`: each slab's packed
rows as float64, `n_pp (n_pp + 1) / 2` long, a shape the basis alone
fixes. A load into a plan that needs `X` from a directory without
`x.npy` is refused, naming the file. The table's row is
[`step_files.md`](step_files.md)'s ("Files"), and the layout and the
whole slabs its "The conventional slabs' layout".

### Where each piece is built

| Piece | Issue |
|---|---|
| The class kernels write a row range of the lower triangle, relative to it, with no mirror store and no `N_AO_MAX` | FelizJueves, #2317 |
| `EriManager`'s slab, staging, resident rows and reduce over a general row axis, a refactor that moves no number | #2319 |
| Spherical output on four indices | FelizJueves, #2320 |
| Classes through g, `ERI_L_MAX = 4` | FelizJueves, #2321 |
| The scatter passes: pairing, scale, an atomic add | FelizJueves, #2322, #2538 |
| The kernels emitted through f and bound, the batch's `i32` checked in the binding | #2323 |
| The scatter passes emitted and bound | #2324 |
| The build of a slab by `G`'s first pass, rows by area, `mem_budget` | #2325 |
| The triangle pass | #2326 |
| `G` and `X` by their passes, two slabs under one limit, the screen per pass | #2327 |
| The kernels re-emitted through g, the planning refusal raised | #2328 |
| The products: Fock from `G`, the spin term from `X`, J and K apart | #2329 |
| `[eri] mode`, `eri`, `scf` and `scf_open`, the refusals, the examples | #2330 |
| `g.npy` and `x.npy`, written and loaded | #2331 |
| The fp32 copies and the fp32 early iterations | #2332 |

The bars: each slab and product against PySCF's `int2e_sph` and exact
`get_jk` over the tree's own basis JSON at 1e-10 of the largest element,
streamed and resident, on one GPU, two logical GPUs of one card and
two devices (tier 5, the collectives' reduce), and two devices' products
against one GPU's within a bound from the pass's adds; RHF and ROHF against PySCF's
exact SCF within 1e-9 Eh; the fp32 products within their derived bound
([`testing.md`](testing.md), "Acceptance criteria: one run, a bar
from analysis").

## Out of scope

The antisymmetric tensor and non-symmetric densities, any MO
transformation, derivative kernels (the gradient and the Hessian refuse
the mode), and timing tables against DF.
