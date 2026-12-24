# srsi_reverse — Srsi's reverse walk on the device

Srsi's reverse walk (`mcscf/gpu/src/nevpt2/pc_adjoint.rs`, the reverse walk
of a class) is the walks' leading row in the carried L-RSB step: 18.0 s in
x86's `cold` (`../step_redundancy/walks.md`), with 0.95 s of it spent waiting
on the card. Each of its batches downloads y, the walk's einsum output, into
the host end. Two host loops then run over every `(r, s, i)` tuple and mode on
one thread: `finish` (`mcscf/gpu/src/nevpt2/pc.rs`, the energy and the poles)
and the multipliers' terms (`Terms::walk`). This crate puts them on the
device, a kernel each, each next to a copy of the host loop it replaces. It is milestone 118's (#6012: `finish`; #6015: the terms).

## The verdict

**Both passes on the device take one step's Srsi batches from 18.676 s on
the host to 0.847 s on the card, 17.830 s saved, past milestone 118's
17 s bound for #6012 and #6015 together.** The host figure is today's
whole host part: the bras' y and y down, Δ and `finish`, the terms, and
the terms' four runs up. The card's is `finish` with its six doubles down,
then the terms kernel with its sums down; the terms' rows stay on the
card, where the seeds' gemms read them. See "Measured".

For #5106 this is a yes: the two host loops and their copies are the
whole of the 18.020 s that x86's `cold` row spends in Srsi's reverse
(`../step_redundancy/walks.md`), less its 0.946 s of waits on the card,
and a kernel each does them in under a second, every element bit for bit
the host's.

#6012's `finish` alone measured 9.376 s on the host against 0.032 s on the
card (download 0.476 s, `finish` 8.900 s, with its own seeds); in the
end-to-end run below `finish` with Δ takes 7.349 s.

## What `finish` forms

The reverse walk calls `finish` with no amplitudes, no bra and no shift, over
`Poles::new()`. In each batch `[b0, b0 + nb)` of the virtual index r, y holds
the direct rows. They are `nb · nv · nc` tuples `t = (r nv + s) nc + i` of `m`
modes each, and the exchange rows follow in the same order. For each tuple
and mode `k`:

- `D = λ_k + (e_r + e_s − e_i)`, in the host's order of operations.
- `Poles::live`: in the uniform walk (`Poles::uniform(dim)`), a mode whose y
  and exchange y are both at most `100 ε √dim` times the tuple's largest |y|
  carries nothing. In every other walk, every mode counts.
- Over the live modes:
  - the energy `−Σ (2y² − y y_x) / D`;
  - the live count;
  - `Poles::add`'s smallest |D| (`nearest`), largest |y / D| (`strongest`)
    and largest |D| (`largest`), each a NaN wherever the host's would be.

The kernel (`kernels/finish.cu`) puts one thread on each tuple. The grid
strides over at most 2048 blocks of four warps. Each block folds its threads'
sums in shared memory into one row of partials. A second one-block launch then
folds those rows, in a fixed order, into six doubles. Nothing is atomic, so
the result is the same on every run. It also forms `Σ (2y² + |y y_x|) / |D|`,
the scale of the energy's bar.

## The check, per batch

- **The energy**: within `n u Σ|terms|` of the host's, where `u = 2⁻⁵³`. `n`
  is the number of terms summed: two per live mode, `2y²/D` and `y y_x/D`.
  `Σ|terms|` is the kernel's `Σ (2y² + |y y_x|) / |D|`. Summing in a
  different order moves a sum by at most `(n − 1) u Σ|terms|`.
- **The poles**: the live count must be equal, and `nearest`, `strongest` and
  `largest` must match bit for bit. Each is a min or a max of values that both
  sides round the same way: `λ + Δ`, and `y / D` (a correctly rounded
  division on both).

## What the terms form

`Terms::walk` (`mcscf/gpu/src/nevpt2/pc_adjoint.rs`) at `Class::Srsi`,
with `D = λ_k + (e_r + e_s − e_i)` as `finish` forms it, writes over each
tuple and mode, where the walk's host end lays them:

- the ket's `g = y / D`, `w = 2g − g_x` and `p = −(4g − g_x)`, `g_x` the
  exchange row's;
- each bra's `g_I = y_I / D` and `q_I = −2 g_I`;
- each tuple's Δ.

It adds onto three sums: each bra's coupling `−Σ y_I w`, and the
orbital energies' bars' terms, the ket's `Σ g·w` and each bra's
`Σ g_I·w`, `+` onto the two virtual orbitals r and s and `−` onto the core
orbital i.

The kernel (`kernels/terms.cu`) puts one thread on each tuple and writes
the rows, laid as the host end lays them: a's terms (g, then each g_I),
ȳ's (p, then each q_I), w, and Δ. Each product by 2 or 4 is exact, so every
element is the host's to the bit whether or not the compiler fuses it. The
thread also writes each tuple's dot products and their absolute sums into
scratch. A second launch puts one block on each sum (the core and virtual
orbitals' bars, the ket's then each bra's, then each bra's coupling) and
folds it in shared memory in a fixed order. The kernel writes the batch's
sums; it does not add them onto running totals. Nothing is atomic.

## The terms' check, per batch

- **g, w, p, each g_I and q_I, and Δ**, elementwise: within
  `16 u κ S` of the host's, where `κ = (|λ_k| + |e_r| + |e_s| + |e_i|) / |D|`
  and `S` is the element's summed absolute terms: `|g|`, `2|g| + |g_x|`,
  `4|g| + |g_x|`, `|g_I|` and `2|g_I|`. For Δ, `S = |e_r| + |e_s| + |e_i|`
  and `κ = 1`.
- **The couplings and the orbitals' bars**: within `n u Σ|terms|`. `n` is
  `(m + 1)` for each tuple the sum adds, `m` products and one tuple sum.
  `Σ|terms|` is the kernel's sum of `|g·w|`, `|g_I·w|` or `|y_I·w|`.

## Inputs

The inputs are seeded. They are not a real run's y, because a real run's y is
never written down.

- **Shapes**: L-RSB's. There are 87 core and 431 virtual orbitals. Srsi has
  `m = 24` modes: SA(2)-CAS(12,12) gives `d = 2n = 24`, and `02_energy/run.log`
  shows "Srsi … (0 dropped)". The batch width is 31, which gives 14 batches a
  sweep (13 of 31 and one of 28). That count comes from `walks.md`'s L-RSB
  rows, where the reverse walk has 112 slabs over 4 sweeps, two slabs a batch.
  31 is the smallest width that gives 14 batches. Any width from 31 to 33 does,
  and the total work does not depend on which.
- **Orbital energies**: uniform in the real run's ranges, taken from
  `.temp/nevpt2/rsb/sim/261213/02_energy/out/casscf_orbital_energies.npy`:
  core `[−15.746, −0.506]`, virtual `[0.0686, 3.363]` hartree.
- **λ**: chosen to match, uniform in that run's active orbital energies'
  range, `[−0.568, 0.209]`. Srsi's λ are the active space's one-particle
  levels.
- **y**: uniform in `[−0.01, 0.01)`. One widest batch's y, 0.446 GB, is
  uploaded once and read by every batch. Each batch takes its own `b0`, so
  each sees different denominators. The values do not change how long the
  loops take. In `terms`, the bra's y (0.223 GB at the widest) is seeded
  and uploaded the same way, from its own seed.
- **`terms`' seeded small cases** run three shapes at 1, 2 and 0 bras
  (m = 6, 40 and 1). In each, tuple 0's rows (direct, exchange and every
  bra's) are zero, and tuple 1's direct row is zero beside a live exchange
  row.
- **`finish`'s seeded small cases** (`seeded` in `src/bin/finish.rs`) run three
  shapes, one with `m = 40` and one with `m = 1`. Each runs under both
  `Poles::new` and `Poles::uniform(2m)`, and each includes:
  - tuple 0, both of its rows zero (a row of zeros);
  - tuple 1, a zero direct row beside a live exchange row;
  - in every third tuple, one mode whose two numerators are `±1e-19`, which
    the uniform walk counts as dead.

## What is timed

`finish`'s harness times `finish` alone; `terms`'s times both passes end to
end, which is the measurement the verdict quotes. In `terms`, each of the
step's 4 sweeps × 14 batches carries one bra (SA(2): each ket's walk
carries the other state), and each batch is timed both ways, in one
process, by the host's clock between stream syncs:

- **Host**, as the walk runs it today: the bras' y down into the host end's
  head and moved aside, y down, Δ, `host::finish`, `host::Terms::walk` (its
  sums fresh each batch), then the terms' four runs up (a's, ȳ's own rows',
  w and Δ) by `upload_2d`, as the walk's `up` does, each copy synced.
- **Device**: `finish` and its six doubles down, synced; then `terms` and
  its sums down, synced. The device path writes over what the host path
  put up, and the check reads it back, untimed.

In `finish`:

- **Host**, as the walk runs it today: y's direct and exchange rows go down
  into pinned memory and are synced, then `host::finish` runs. `host::finish`
  is `finish_shifted`'s Srsi arm with `g`, `bra` and `shift` taken out rather
  than passed as `None`. That makes it a lower bound on today's loop.
- **Device**: `finish`'s two launches, then the six doubles down, synced.

There, the bras' y rows are not counted in the host's download, because the
terms pass reads them; `terms` counts them.

## Layout

| File | What |
|---|---|
| `kernels/finish.cu`, `kernels/finish.h` | The kernel and `fb_srsi_finish`, its `extern "C"` launcher, with the C ABI's sizes |
| `src/lib.rs` | `Batch`, `Finish`, `inputs` (the seeded inputs' shapes, ranges and generator), `host::finish` and `host::Terms` (the host loops), `finish` and `terms` (the safe launches over `fb_core_gpu`'s slices), `read_out`, and `with_card`/`Card` (GPU 0, a ledger, uploads) |
| `kernels/terms.cu`, `kernels/terms.h` | The terms kernel, its sums kernel and `fb_srsi_terms`, their `extern "C"` launcher, with the scratch's row count |
| `src/bin/finish.rs` | The harness: `finish [CALLS]` (default 4) runs the seeded cases, then CALLS sweeps of L-RSB's batches |
| `src/bin/terms.rs` | The end-to-end harness: `terms [CALLS]` (default 4) runs seeded cases at 1, 2 and 0 bras, then CALLS sweeps of L-RSB's batches at one bra, both passes timed both ways |
| `build.rs` | Compiles every `kernels/*.cu` into `libfb_srsi_reverse.so`, as `../rdm3_digests`'s does, with `kernels/` on the include path |

A kernel is a `kernels/<name>.cu` with its header, its wrapper in
`src/lib.rs`, and its harness in `src/bin/<name>.rs`.

## Build and run

```bash
# from the repository root, after the CMake build (libfb_core_kernels, wwr's C ABI)
cd experimental/srsi_reverse
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --release --locked \
    --target-dir ../../target/srsi_reverse
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda target/srsi_reverse/release/finish 4'
bash -c '. devtools/lib.sh && with_gpu_card cuda target/srsi_reverse/release/terms 4'
```

Neither gate builds or runs this crate. It is checked by hand only.
`devtools/cross-backend-check.sh` compiles the CMake project's kernel
libraries, so it does not reach `experimental/`. On the box where this was
measured, it also exited 2 because there is no HIP toolchain. The `.cu` has
not been compiled for HIP.

## Measured: both passes

2026-12-24: `terms 4`, one run, the release binary, under `quiet-run.sh`
(the box held, loadavg 4.33 2.48 1.63 at the start, the minute's average
still carrying the builds that finished as the box was taken, and 1.28 1.90
1.54 at the end), on CUDA, on one x86 H100 PCIe 80 GB under
`with_gpu_card cuda`, in one process.

| Step's Srsi batches (4 sweeps × 14, one bra) | Seconds |
|---|---|
| Host: the bras' y and y down into pinned memory | 1.836 |
| Host: Δ and `finish` | 7.349 |
| Host: the terms | 8.354 |
| Host: the terms' four runs up | 1.137 |
| **Host, all four** | **18.676** |
| Device: `finish` and its six doubles down | 0.031 |
| Device: the terms and their sums down | 0.815 |
| **Device, both** | **0.847** |

Every batch passes. All 7 822 024 188 elements (g, w, p, the bra's g_I and
q_I, and Δ over the 56 batches) are bit for bit the host's. The sums'
worst |Δ| / bar is 6.755e-4. `finish`'s worst batch |ΔE| / bar is 3.582e-5,
and the step's energy is −1.129688885055824e4 on the device against
−1.129688885055849e4 on the host, with the live counts and poles equal.
The seeded cases (nc 5, nv 7, m 6 at one bra; nc 3, nv 4, m 40 at two;
nc 2, nv 9, m 1 at none) pass, every element bitwise; their sums' worst
|Δ| / bar is 1.165e-1, at m = 1.

The terms kernel is the card's larger part, 14.6 ms a batch for about
1.8 GB of rows read and written. One thread a tuple reads and writes
m-strided rows. That is far from the card's bandwidth, but it is under 5% of
what it replaces.

## Measured: `finish` alone (#6012)

2026-12-24: one run, the release binary, under `quiet-run.sh` (the box held,
loadavg 1.17 1.18 1.25 at the start and 1.14 1.17 1.24 at the end), on CUDA,
on one x86 H100 PCIe 80 GB under `with_gpu_card cuda`, in one process.

| Step's Srsi batches (4 sweeps × 14) | Seconds |
|---|---|
| Host: y's download into pinned memory | 0.476 |
| Host: `finish` | 8.900 |
| **Host, both** | **9.376** |
| **Device: the kernel and its six doubles down** | **0.032** |

Each batch passes its check. Over the step, the energy is
−1.165982403369613e4 on the device against −1.165982403369584e4 on the host:
|ΔE| 2.910e-10 against the summed bars' 9.868e-5. The worst batch's
|ΔE| / bar is 4.503e-5. On all 56 batches the live count (1 551 475 872
modes, every one live under `Poles::new`) and the three poles are equal.

Every seeded case passes:

| Case | Poles | Dead modes | \|ΔE\| | Bar |
|---|---|---|---|---|
| nc 5, nv 7, m 6, batch 2+3 | own | 0 of 630 | 2.602e-18 | 7.883e-16 |
| | uniform | 41 of 630 | 2.602e-18 | 7.370e-16 |
| nc 3, nv 4, m 40, batch 0+4 | own | 0 of 1920 | 5.898e-17 | 1.490e-14 |
| | uniform | 56 of 1920 | 5.898e-17 | 1.446e-14 |
| nc 2, nv 9, m 1, batch 8+1 | own | 0 of 18 | 3.388e-21 | 1.472e-19 |
| | uniform | 1 of 18 | 3.388e-21 | 1.391e-19 |

In every seeded case the live counts and the three poles match the host's bit
for bit. The host's 8.900 s is `finish` alone. `walks.md`'s 18.020 s for x86's
`cold` row also holds the terms pass, the copies around it, and the 0.946 s it
waits on the card.
