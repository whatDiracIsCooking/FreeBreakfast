# srsi_reverse — Srsi's reverse walk on the device

Srsi's reverse walk (`mcscf/gpu/src/nevpt2/pc_adjoint.rs`, the reverse walk
of a class) is the walks' leading row in the carried L-RSB step: 18.0 s in
x86's `cold` (`../step_redundancy/walks.md`), with 0.95 s of it spent waiting
on the card. Each of its batches downloads y, the walk's einsum output, into
the host end. Two host loops then run over every `(r, s, i)` tuple and mode on
one thread: `finish` (`mcscf/gpu/src/nevpt2/pc.rs`, the energy and the poles)
and the multipliers' terms (`Terms::walk`). This crate puts them on the
device, one kernel at a time, each next to a copy of the host loop it
replaces. It is milestone 118's (#6012: `finish`; #6015: the terms).

## The verdict

**`finish` on the device takes one step's Srsi batches from 9.376 s on the
host to 0.032 s on the card. The host figure counts y's download and the
card's counts the kernel with its six doubles down.** See "Measured". The
terms pass (#6015) still reads y on the host, so y's download (0.476 s of the
9.376 s) stays in the walk until that pass moves too. Until then, the port
saves 8.9 s of `cold`'s 18.0 s Srsi reverse.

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
  loops take.
- **The seeded small cases** (`seeded` in `src/bin/finish.rs`) run three
  shapes, one with `m = 40` and one with `m = 1`. Each runs under both
  `Poles::new` and `Poles::uniform(2m)`, and each includes:
  - tuple 0, both of its rows zero (a row of zeros);
  - tuple 1, a zero direct row beside a live exchange row;
  - in every third tuple, one mode whose two numerators are `±1e-19`, which
    the uniform walk counts as dead.

## What is timed

Each of the step's 4 sweeps × 14 batches is timed both ways, in one process,
by the host's clock between stream syncs:

- **Host**, as the walk runs it today: y's direct and exchange rows go down
  into pinned memory and are synced, then `host::finish` runs. `host::finish`
  is `finish_shifted`'s Srsi arm with `g`, `bra` and `shift` taken out rather
  than passed as `None`. That makes it a lower bound on today's loop.
- **Device**: `finish`'s two launches, then the six doubles down, synced.

The bras' y rows are not counted in the host's download. A state's own walk at
equal weights may download them too, but the terms pass reads them, so they
stay in the walk.

## Layout

| File | What |
|---|---|
| `kernels/finish.cu`, `kernels/finish.h` | The kernel and `fb_srsi_finish`, its `extern "C"` launcher, with the C ABI's sizes |
| `src/lib.rs` | `Batch`, `Finish`, `host::finish` (the host loop), `finish` (the safe launch over `fb_core_gpu`'s slices), `read_out`, and `with_card`/`Card` (GPU 0, a ledger, uploads) |
| `src/bin/finish.rs` | The harness: `finish [CALLS]` (default 4) runs the seeded cases, then CALLS sweeps of L-RSB's batches |
| `build.rs` | Compiles every `kernels/*.cu` into `libfb_srsi_reverse.so`, as `../rdm3_digests`'s does, with `kernels/` on the include path |

A second kernel, such as #6015's terms, is added as `kernels/<name>.cu` with
its header, its wrapper in `src/lib.rs`, and its harness in
`src/bin/<name>.rs`.

## Build and run

```bash
# from the repository root, after the CMake build (libfb_core_kernels, wwr's C ABI)
cd experimental/srsi_reverse
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --release --locked \
    --target-dir ../../target/srsi_reverse
cd ../.. && bash -c '. devtools/lib.sh && with_gpu_card cuda target/srsi_reverse/release/finish 4'
```

Neither gate builds or runs this crate. It is checked by hand only.
`devtools/cross-backend-check.sh` compiles the CMake project's kernel
libraries, so it does not reach `experimental/`. On the box where this was
measured, it also exited 2 because there is no HIP toolchain. The `.cu` has
not been compiled for HIP.

## Measured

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
