# The full-ERI RHF gradient, a tile at a time

Milestone 69's prototype: the two-electron term of the closed-shell RHF
nuclear gradient under the conventional (four-index) ERI, built a tile at
a time on one GPU and contracted by BLAS, with nothing stored. `reference/`
holds the references and the dense model that settles the conventions
(its README's "Conventions"). This crate holds the pair tables, the cuts
and each tile's tasks on the host, and each layout's scatter kernel
launched into one tile on the device. The device loop and the gradient come in the
milestone's later issues.

## What is here

- `src/records.rs`: the shell-pair classes and their tables, as
  `fb_integrals_sys::pass_tasks` and `conventional_eri_pass` take them.
  `for_each_pair`, `class_of`, the class count and the host half of
  `BraRecords` (`pair_tables`) are copies of `fb-integrals`' private
  pieces, so the workspace's surface stays as it is. The records' device
  half (`mmd_records`, the screen) is the device loop's.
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

## Build and run

The crate links `fb-integrals-sys`, so it needs the CMake build first,
CUDA (from the repository root):

```bash
cmake --preset cuda && cmake --build build-cuda
cd experimental/full_eri_gradient
cargo test --locked
cargo test --locked --test tile --test row_pair_tile -- --ignored --test-threads=1
```

`build.rs` compiles the kernels with nvcc from the CMake cache, with the
integrals kernel library's flags, about 40 s at 7 jobs. It refuses a HIP
build. It gives the tests an rpath to WarpWraps' C ABI directory, to each
`<build>/<module>/kernels` and to `libfb_xsxeri.so`. `FB_RUST_BUILD_DIR`
points it at a CMake build other than `build-cuda`. The host tests take
about 30 s unoptimized. The device tests take the card, so a run by hand
beside other runs goes through `with_gpu_card` (`devtools/lib.sh`).
`experimental/` is outside both gates: nothing but a run by hand builds
or tests this crate.
