# The full-ERI RHF gradient, a tile at a time

Milestone 69's prototype: the two-electron term of the closed-shell RHF
nuclear gradient under the conventional (four-index) ERI, built a tile at
a time on one GPU and contracted by BLAS, with nothing stored. `reference/`
holds the references and the dense model that settles the conventions
(its README's "Conventions"). This crate holds the pair tables, the cuts
and each tile's tasks on the host, each layout's scatter kernel launched
into one tile on the device, and the tile loop that turns them into the
gradient by either layout. "Measured" has the two layouts and the tile
size timed, and "Recommendation" what the landing takes from them.

## What is here

- `src/records.rs`: the shell-pair classes and their tables, as
  `fb_integrals_sys::pass_tasks` and `conventional_eri_pass` take them.
  `for_each_pair`, `class_of`, the class count and the host half of
  `BraRecords` (`pair_tables`) are copies of `fb-integrals`' private
  pieces, so the workspace's surface stays as it is. The records' device
  half (`mmd_records`) is formed in `src/gradient.rs`.
- `src/cuts.rs`: `shell_rows`' row blocks, and each layout's tiles at a
  byte budget, 12 values an element in layout A and 6 in B. The row ranges
  are the reference's `partition`, so a diagonal tile is the reference's.
  A row range's columns are cut only when the full-width rectangle does
  not fit, and then each piece takes whole blocks while the next still
  fits. A lone block is kept whatever its size. Layout A's tiles are each
  row range's diagonal square and the rectangle left of it. Layout B's are
  each row range across the full width.
- `src/tasks.rs`: a tile's tasks for each class pair and pass, in the
  layout `conventional_eri_pass` takes, and `Task::targets`, the host's
  model of where each task's elements go.
- `kernels/`: layout A's scatter kernel `xsxeri<la, lb, lc, ld>`
  (FelizJueves#811) and layout B's `rxsxeri<la, lb, lc, ld>`
  (FelizJueves#813), one explicit specialization per class each, for the
  55 classes of `sxeri` through (ff|ff). `xsxeri.h` and `rxsxeri.h` hold
  each template and its table, and `xsxeri_threads.h` the threads per
  task, the same for both. `kernels/emit.py` writes them all from
  `deps/FelizJueves` (#3203, #3206); rerun it after a bump.
- `xsxeri_launch.cu` and `.h`: `fb_xsxeri_pass` and `fb_rxsxeri_pass`,
  one class of one pass into one tile of layout A or B,
  `fb_conventional_eri_pass`'s arguments with a column window, and their
  refusals as launch statuses. `build.rs` compiles it and every unit of
  `kernels/` into `libfb_xsxeri.so`.
- `src/launch.rs`: `xsxeri_pass` and `rxsxeri_pass`, the checked wrappers
  over them, in `fb_integrals_sys::conventional_eri_pass`'s shape. The tables are
  checked inside what they index and uploaded by the call. The roles must
  be a permutation of the block positions, since the kernel picks each
  value's slot by them. The packed pair index is the crate's own
  `PairIndex`, a copy of `fb_integrals_sys`', whose device slice is
  private.

- `src/screen.rs`: `pair_bounds`, each class's shell-pair bounds, the
  slab build's Schwarz screen carried to the spherical functions. A task
  is dropped when its two bounds' product is under the threshold. It
  bounds the integrals, not their derivatives, so a screened gradient has
  no bar of its own.
- `src/gradient.rs`: `two_electron`, the tile loop of either layout
  (`cuts::Layout`): each tile's rectangles zeroed, every pass's class
  pairs launched into it, largest momentum first, then its lines through
  `GpuResources::gemv` onto the six vectors `v^m_k`, `v^n_k`. Layout A
  adds the transposed line from the columns below the diagonal; layout B
  has the first column alone. One stream; two pinned stagings taken in
  turn, so the host stages a tile while the device runs the one before.
  It returns the gradient with the tile, launch and dropped-task counts.
- `src/fold.rs`: the packed density `Dp`, and the fold of the six vectors
  into the gradient on the host, hartree/bohr.
- `examples/two_electron.rs`: the gradient of one molecule on GPU 0,
  `<molecule.xyz> <basis> <density.npy> <a|b> <tile bytes> [threshold]`.
  It prints the gradient, the tiles, the launches, the dropped tasks and
  the seconds.
- `examples/measure.rs`: one launch of `xsxeri`, `rxsxeri` and the
  workspace's `sxeri` for each of (pp|pp), (dd|dd) and (ff|ff), timed
  (the kernel table in "Measured").

## Tasks and where their elements go

A task of `pass_tasks` is a canonical quartet and one target block of a
pass. The block is an unordered pair of oriented shell pairs `P = (M, N)`
and `Q = (L, S)`. Its row block is the larger of `M` and `L`'s, and its
column block the smaller's.

- **Layout A** keeps the task unchanged when its row block is in the
  tile's rows and its column block in the tile's columns. Its element goes
  where the triangle puts it: `(max, min)` of `pidx(m, n)` and
  `pidx(l, s)`, skipping `pidx(m, n) < pidx(l, s)` on a `diag` task, as
  the pass kernel does. On a diagonal tile the `l, s` slots are the
  transposed element's `m, n`, so the task owns both.
- **Layout B** places an element at `(pidx(m, n), pidx(l, s))`, with the
  row pair named by the roles' `m, n`. There is no `(max, min)` and no
  `diag` skip, so every B task carries `diag` 0. The **direct** target
  names the larger pair (`P >= Q` by first AOs) as its row pair and covers
  `P × Q`, the whole square of `P` when `P = Q`. It is kept when the larger
  pair's block is in the tile's rows and the smaller's in its columns. The
  **mirror** target, for `P != Q` only, names the smaller pair as its row
  pair and covers `Q × P`. It is kept when the smaller pair's block is in
  the tile's rows and the larger's in its columns.

## Checks

`tests/staging.rs` runs on the host, with no device. It covers water in
cc-pVDZ and cc-pVTZ at the reference's two budgets (256 KiB and 4 MiB),
each layout and each of `G_PASSES`. It checks that:

- `shell_rows` equals the reference's `shell_rows`;
- the pair tables hold every shell pair once, with its class and record
  count;
- the tiles cover each layout's region once. For layout A that is the
  lower triangle, plus the upper half of each diagonal tile and nothing
  else above the diagonal. For layout B it is the whole square. Each tile
  is within the budget unless its columns are one block;
- every element the tiles cover has exactly one owner among the tasks,
  counted from their roles and offsets (`Task::targets`), and no task
  writes outside its tile.

| System | Budget | Layout | Tiles (diagonal) | Elements owned once, each pass | Tasks a pass (mirror) |
|--------|--------|--------|------------------|------------------------------|-----------------------|
| water cc-pVDZ | 256 KiB | A | 23 (6) | 52,972 | 3,081 |
| water cc-pVDZ | 256 KiB | B | 21 | 90,000 | 6,084 (3,003) |
| water cc-pVDZ | 4 MiB | A | 3 (2) | 69,100 | 3,081 |
| water cc-pVDZ | 4 MiB | B | 2 | 90,000 | 6,084 (3,003) |
| water cc-pVTZ | 256 KiB | A | 172 (18) | 1,592,683 | 32,131 |
| water cc-pVTZ | 256 KiB | B | 254 | 2,927,521 | 64,009 (31,878) |
| water cc-pVTZ | 4 MiB | A | 49 (10) | 1,622,197 | 32,131 |
| water cc-pVTZ | 4 MiB | B | 43 | 2,927,521 | 64,009 (31,878) |

A pass's tasks are one per target block: `n_sp (n_sp + 1) / 2` in layout
A over `n_sp` shell pairs (78 and 253), and in layout B twice that less
the `n_sp` diagonal blocks.

`tests/tile.rs` runs on the device (`#[ignore = "tier 4: needs a GPU"]`).
It takes the reference's two tiles of water in cc-pVTZ: an H p shell's
rows by O's f shell's columns, below the diagonal, and the f shell's
diagonal tile. The basis is placed at the reference's geometry, whose
bohr coordinates `tests/data/h2o.xyz` rounds differently: at the xyz's
own, the derivatives move by about 2e-5. Each tile is zeroed, every pass of `G` is launched over every
class pair's layout A tasks, and the result is compared with the
reference. Every value is within 1e-10 of the tile's largest reference
value, the slabs' path bar (`docs/conventional_eri.md`, "The bars"). The
diagonal tile's l and s rectangles stay zero, and a guard row on each
side of the tile reads back as written.

`tests/row_pair_tile.rs` runs on the device too, `rxsxeri_pass` over
layout B's tasks, the basis placed on the reference JSON's atoms. It takes
three tiles: `f_b`, the same H p rows by O f columns; its transpose
above the diagonal, whose `M^m, M^n` are `f_a`'s `T^l, T^s` transposed,
since `G` is symmetric; and the f shell's diagonal tile, both halves. All
six rectangles of each are compared at the same bar, with the guard rows.

`tests/gradient.rs` runs `two_electron` on the device against the
reference's two-electron term: water and benzene in cc-pVDZ and water in
cc-pVTZ, at screen 0, from the reference density, the atoms placed from
`reference/data/*.json`. Every element and `|Σ_A g[A, k]|` is within
1e-9 hartree/bohr. Layout A runs each system at 32 MiB, held to the bar,
and at 8 MiB, printed. Layout B runs each at 32 MiB
(`*_by_the_whole_square_matches_the_reference`). Every system passes by
four orders of magnitude or more (PRs 4776 and 4777).

## Build and run

The crate links `fb-integrals-sys`, so it needs the CMake build first,
CUDA (from the repository root):

```bash
cmake --preset cuda && cmake --build build-cuda
cd experimental/full_eri_gradient
cargo test --locked
cargo test --locked --release -- --include-ignored --test-threads=1
cargo run --locked --release --example two_electron -- \
    <molecule.xyz> cc-pvdz reference/data/benzene_ccpvdz_density.npy a 1073741824
cargo run --locked --release --example measure -- ../../tests/data/benzene.xyz cc-pvtz
```

`build.rs` compiles the kernels with nvcc from the CMake cache, with the
integrals kernel library's flags, about 40 s at 7 jobs. It refuses a HIP
build. It runs `devtools/emit-kernels.py` under `python3` (3.12 or later)
and takes the emitted `eval_boys.h` from the generation cache entry that
prints (`docs/build.md`, "Build and test"). It gives the tests an rpath to WarpWraps' C ABI directory, to each
`<build>/<module>/kernels` and to `libfb_xsxeri.so`. `FB_RUST_BUILD_DIR`
points it at a CMake build other than `build-cuda`. The host tests take
about 30 s unoptimized, and the device tests about 8 minutes in release,
the gradient's 462 s of it. The device runs take the card, so a run by
hand beside other runs goes through `with_gpu_card` (`devtools/lib.sh`).
`two_electron` reads the molecule from an xyz in Å: for the reference's
geometry, write its JSON's atoms out in Å (bohr × 0.529177210903).
`experimental/` is outside both gates: nothing but a run by hand builds
or tests this crate.

## Measured

Every number below is from one run, release, on one **NVIDIA
A100-SXM4-40GB** (CUDA 13, one card, under `with_gpu_card cuda`), on
main at 5bb27905b, whose crate is this one. Nothing is screened
(threshold 0).

### One launch of each kernel

`examples/measure.rs` on benzene in cc-pVTZ (`tests/data/benzene.xyz`).
For each class the rows are the row block of the basis's last shell of
that momentum (an H p, an H d and a C f shell), and the tasks are that
class's alone, of the first pass of `G`, `(mn|ls)`. Layout A's tile is
those rows by every column left of them. Layout B's is those rows across
the full width, so it holds the mirror tasks too. `sxeri`'s batch is
those rows by every column up to their end, as the slab build cuts one.
Each launch is made once to load its kernel, then timed between two
stream syncs. An element is a target element the launch writes: 12
values in A, 6 in B and 1 in `sxeri`.

| Kernel | Class | Tasks | Elements | ms | Elements a second | Values a second |
|--------|-------|-------|----------|----|-------------------|-----------------|
| `xsxeri` (A) | (pp\|pp) | 13,050 | 1,022,076 | 219.7 | 4.65e6 | 5.58e7 |
| `rxsxeri` (B) | (pp\|pp) | 13,950 | 1,093,365 | 176.9 | 6.18e6 | 3.71e7 |
| `sxeri` | (pp\|pp) | 13,515 | 1,057,854 | 28.5 | 3.71e7 | 3.71e7 |
| `xsxeri` (A) | (dd\|dd) | 2,754 | 1,608,200 | 188.2 | 8.55e6 | 1.03e8 |
| `rxsxeri` (B) | (dd\|dd) | 3,078 | 1,801,800 | 147.2 | 1.22e7 | 7.34e7 |
| `sxeri` | (dd\|dd) | 2,925 | 1,705,220 | 18.4 | 9.26e7 | 9.26e7 |
| `xsxeri` (A) | (ff\|ff) | 90 | 171,990 | 28.8 | 5.96e6 | 7.16e7 |
| `rxsxeri` (B) | (ff\|ff) | 126 | 246,519 | 28.2 | 8.74e6 | 5.24e7 |
| `sxeri` | (ff\|ff) | 111 | 209,391 | 4.6 | 4.59e7 | 4.59e7 |

A derivative element of A costs 8 to 11 of `sxeri`'s. B writes an element
1.3 to 1.5 times as fast as A, but it covers the whole square where A
covers the triangle, evaluating each quartet twice, so over one region B's
kernel time is 1.36 to 1.5 times A's.

### The gradient beside the slab build

Benzene in cc-pVDZ (114 AOs, 6,555 packed pairs), the reference's
density, its atoms. The gradient is `examples/two_electron.rs` at 1 GiB,
the best budget of each layout below. The slab build is `fbf`
with `[eri] mode = "conventional"` and `schwarz_threshold = 0`, its
`eri` step's `run` from `timing.json`: `G` built whole and resident, in
two row batches.

| What | Tiles or batches | Launches | Seconds | × the slab build |
|------|------------------|----------|---------|------------------|
| `G`, the slab build (`eri` step) | 2 | | 0.99 | 1 |
| The gradient, layout A, 1 GiB | 5 | 252 | 16.88 | 17 |
| The gradient, layout B, 1 GiB | 3 | 183 | 20.39 | 21 |

At the default `schwarz_threshold = 1e-12` the slab build took 1.00 s.

### The tile size

The same gradient at five byte budgets. The 32 and 8 MiB rows are PR
4777's runs, made on this card from the same crate (the layout A rows and
B's 32 MiB from `tests/gradient.rs`, B's 8 MiB from the example). A
rerun of B at 32 MiB through the example gave 70.70 s against that
run's 70.73 s. The rest are new.

| Layout | Budget | Tiles | Launches | Seconds |
|--------|--------|-------|----------|---------|
| A | 8 MiB | 322 | 9,288 | 171.17 |
| A | 32 MiB | 82 | 4,100 | 74.45 |
| A | 128 MiB | 24 | 1,290 | 27.48 |
| A | 1 GiB | 5 | 252 | 16.88 |
| A | 4 GiB | 1 | 63 | 17.95 |
| B | 8 MiB | 314 | 13,306 | 195.30 |
| B | 32 MiB | 73 | 4,136 | 70.73 |
| B | 128 MiB | 18 | 1,056 | 24.45 |
| B | 1 GiB | 3 | 183 | 20.39 |
| B | 4 GiB | 1 | 63 | 22.21 |

The time follows the launch count until the tiles are few. A 4 MiB run
of layout A on #3207's branch took 251 s (529 tiles, 13,654 launches,
PR 4776), and its instrumented 32 MiB run spent 66 of 74 s waiting on
the device and 5.7 s planning on the host: below about 128 MiB a launch
holds too few tasks to fill the card. From 1 GiB on, the time is the
kernels', and layout A, which evaluates each quartet once, takes 17 to
19% less time than B. B is faster only between, at 32 and 128 MiB, where its 6
values an element give it fewer, larger tiles.

## Recommendation

For the landing:

- **Layout A**, the triangle. Once the tiles are large enough to fill
  the card, its time is the kernels', and A evaluates each quartet once
  where B evaluates it twice: 16.9 s against 20.4 s at 1 GiB, 18.0 s
  against 22.2 s with the whole matrix as one tile. B's advantage is
  confined to budgets too small to fill the card anyway.
- **The tile rule: as large as the device's free memory allows, not a
  fixed size.** Cut the row ranges as the slab build cuts its batches,
  from what the budget leaves. For benzene in cc-pVDZ that is a handful
  of tiles (1 GiB, 5 tiles, 252 launches). The time falls about 10 times
  from 8 MiB to 1 GiB and no further: a 4 GiB single tile is 6 to 9%
  slower than 1 GiB's few, so the rule needs no special case for one tile. A tile
  of a larger molecule that cannot reach that size needs more tasks a
  launch (all of a pass's class pairs in one launch, or several tiles in
  flight on more streams) before its budget is cut.
- **The kernel is the next cost**, not the layout. At its best the
  gradient is 17 times the slab build of `G` for the same basis, and
  one launch of `xsxeri` writes an element 8 to 11 times slower than
  `sxeri` writes one of `G`'s.

What the numbers do not cover:

- g shells: the kernels stop at f (`MAX_MOMENTUM`), and the kernel
  table at (ff|ff).
- HIP: every run is CUDA. `build.rs` refuses a HIP build, and no kernel
  here has been compiled for HIP.
- Several GPUs: everything is one card and one stream.
- Open shell: only the closed-shell `G` and its density.
- The deep-contraction split: the class kernels take each pair's
  records whole, and no contraction is split.
- Screening: every timed run is at threshold 0, and the screen bounds
  the integrals, not their derivatives.
- A molecule larger than benzene in cc-pVDZ, whose whole triangle (4.1 GB
  in layout A) fits on this card: the tile rule's cut is untested where
  the memory, not the launch count, binds.
