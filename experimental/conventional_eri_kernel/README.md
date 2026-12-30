# `conventional_eri_kernel/`

How much faster do the conventional (full) ERI kernels in
`integrals/kernels/eri/conventional/kernels/` get from the six restructurings
of #2858, and which of them should go into the FelizJueves emitter? Each one
was applied by hand to a copy of a committed kernel and timed on the RTX 3080.

**Answer.** Unrolling the folds (candidate 3) is the big win at d: 3.1× on
`seri<2,2,2,2>` by itself. Taken together, the restructurings make that
kernel 4.4× faster (3219 → 733 ms). Folding the `exp` prefactor into `s`
(candidate 4) makes `seri<0,0,1,1>` 1.45× faster. Carry 1, 2, 4 and 6, and
3 only below g; drop 5.

**At g it does not carry.** The same unrolling on `seri<4,4,4,4>` gives
0.98× at molecule scale. Both classes are bound by local-memory traffic to
DRAM. At d, constant indices let that state stay in registers. At g there is
far too much per-thread state (`R[969]` alone is 7.75 KB a thread) for
registers to hold, so unrolling has nothing to remove ("(gg|gg): the
triage", below).

**Nor does a plain warp-shared tower.** Forming `R` and the E tables once
per warp in shared memory makes `seri<4,4,4,4>` 0.71–0.77× as fast. It
removes the DRAM traffic (16% busy, from 72%), but 18.6 KB of shared memory
a warp leaves 5 warps an SM, and each lane's own `Er`, `G` and `Vk` arrays
are still on its stack, so the warps wait on local-memory latency that too
few of them can hide ("(gg|gg): the warp-shared tower", below).

## What is here

| File | What |
|------|------|
| `kernels/seri_{0011,2222,4444}_v0.cu` | The committed kernels at c01ce73d, renamed (`seri<…>` → `seri_…_v0`) and run through the tree's clang-format, otherwise unchanged |
| `kernels/seri_4444_v3u.cu` | `seri_4444_v0.cu` with `#pragma unroll` on every loop of its G and Vk folds (candidate 3 alone), and its tables renamed |
| `kernels/e_axis_44.inc`, `kernels/r_16.inc` | The same two generated blocks cut out of the committed `seri_4444.cu` (E tables; Boys and `R[969]`) |
| `kernels/seri_4444_tower.cuh`, `kernels/seri_4444_t{0,1,2}.cu` | `seri<4,4,4,4>` as a warp-shared tower around those blocks, one warp a task, in three variants |
| `kernels/e_axis_22.inc`, `kernels/r_8.inc` | Two generated blocks cut verbatim out of the committed `seri_2222.cu`: the per-axis E tables (the bra's and the ket's) and Boys plus `R[165]` |
| `kernels/e_axis_22_noexp.inc` | The E tables with `E^{00}_0 = 1.0` (candidate 4) |
| `kernels/seri_2222_variants.cuh` | `seri<2,2,2,2>` written around those blocks, with candidates 1–6 switched on cumulatively by `V` (and `NR`, the bra rows per thread). Up to V = 2 its loops are the committed loops |
| `kernels/seri_2222_v*.cu` | One instantiation per variant |
| `kernels/seri_0011_v4.cu` | `seri_0011_v0.cu` with its six `exp`s replaced by `1.0` |
| `bench.cu` | Builds a synthetic molecule, runs each variant, compares its output to v0's and times it |
| `build.sh`, `run.sh` | Build for `ARCH` (default `sm_86`) and print each kernel's registers and stack frame. Then run both classes under `with_gpu_card cuda` |

```bash
experimental/conventional_eri_kernel/build.sh
experimental/conventional_eri_kernel/run.sh 24 40 5   # atoms (22|22), atoms (00|11), timed reps
experimental/conventional_eri_kernel/bench 4444 12 3  # (gg|gg); hold the card yourself
```

The build needs only nvcc, Python 3.12 and the tree's sources
(`deps/FelizJueves/include` for `runtime.h`, and `device_headers` with
`deps/WarpWraps/src` for the harness's `math::idivup`), with no CMake build.
`eval_boys.h` is an emitted file, so `build.sh` runs
`devtools/emit-kernels.py` and takes it from the `integrals/kernels/shared`
of the generation cache entry that prints (`docs/build.md`, "Build and
test"): seconds on a hit, minutes of FelizJueves on a miss. It compiles as
C++20, which `primitives.h` needs.

## The input

`bench` places N centres at random (fixed seed) in a cube, at about one centre
per 14 bohr³ and no two closer than 1.8 bohr. Every shell has three
primitives, so a pair has 9 records and a task has 81 record quartets. Nothing
is screened.

- **(22|22)**: 24 centres, one d shell each, n_ao = 120, 300 shell pairs,
  45,150 tasks (every unordered pair of pairs) and 3.66 M record quartets. The
  committed launch shape gives 1.13 M threads, many waves on 68 SMs. The
  packing and the row batch are the tree's (`pidx(m,n) = m(m+1)/2 + n`, every
  row in one batch).
- **(44|44)**: the same, one g shell a centre, with the d shells' exponents
  and coefficients.
- **(00|11)**: 40 centres with two s shells and one p shell each, 3,240 (s,s)
  pairs, 820 (p,p) pairs and 2.66 M tasks. The packing numbers the (s,s) AO
  pairs first, so the batch is the 7260 × 3240 block of (p,p) rows and (s,s)
  columns, to save memory. The kernels see it as an ordinary `pidx`.

`s` is `c_a c_b (π/ζ)^{3/2}`. With the kernel's `W0 = (2/√π) θ`, a record
pair then carries `2π^{5/2} / (ζη√(ζ+η))`, so the magnitudes are those of
real integrals. Candidate 4's folded `s` is that value times
`exp(ζ PA·PB)`, computed on the host.

## Results

RTX 3080 (sm_86), CUDA 13.0, card held by `with_gpu_card`. Each variant
had one warm-up run, which also gave the output that was checked, then five
timed runs. The table shows the median. Every minimum was within 2% of its
median. Stack frame and registers are from ptxas (`build.sh`).
"Deviation" is max |variant − v0| over every element, relative to v0's
largest element (56.6 for (22|22), 141.5 for (00|11)).

### `seri<2,2,2,2>` (cumulative, in the issue's order)

| Variant | Threads per task | Time (ms) | Speedup over v0 | Step | Stack frame | Registers | Deviation |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0 committed | 25 | 3219 | 1.00 | | 4336 B | 144 | 0 |
| v1 + scatter once (1) | 25 | 3007 | 1.07 | 1.07 | 4336 B | 186 | 2.5e-16 |
| v2 + Er hoist (2) | 25 | 2967 | 1.09 | 1.01 | 4336 B | 190 | 2.5e-16 |
| v3 + unrolled folds (3) | 25 | 947 | 3.40 | 3.13 | 3344 B | 255 | 2.5e-16 |
| v4 + exp folded into s (4) | 25 | 935 | 3.44 | 1.01 | 2736 B | 255 | 3.1e-16 |
| v5 + dead-row exit (5) | 25 | 930 | 3.46 | 1.01 | 3152 B | 255 | 3.1e-16 |
| v6 + 5 rows a thread (6) | 5 | **733** | **4.39** | 1.27 | 5728 B | 255 | 3.1e-16 |
| v6 + 25 rows a thread (6) | 1 | 846 | 3.81 | 1.10 | 17216 B | 255 | 3.1e-16 |

The "Step" column is the speedup over the row above (v6's two rows are both
measured against v5).

### `seri<0,0,1,1>`

| Variant | Time (ms) | Speedup over v0 | Stack frame | Registers | Deviation |
|---|---:|---:|---:|---:|---:|
| v0 committed | 349.3 | 1.00 | 0 B | 124 | 0 |
| v4 exp folded into s (4) | 240.2 | **1.45** | 0 B | 98 | 2.0e-16 |

### (gg|gg): the triage

Is candidate 3 worth carrying at g, and if not, what binds the class? One
change, `#pragma unroll` on the committed `seri<4,4,4,4>`'s G and Vk folds,
answers it, alongside one Nsight Compute pass per kernel. The sums keep their
order, so the output is bitwise the committed kernel's (deviation 0 in every
run).

**Built** (`build.sh`, sm_86):

| | Machine code | ptxas | Registers | Stack frame | Spill loads |
|---|---:|---:|---:|---:|---:|
| `seri_4444_v0` committed | 17,672 instructions | 1.3 s | 255 | 30,232 B | 11,228 B |
| `seri_4444_v3u` unrolled | 69,360 instructions | 6.9 s | 255 | 30,200 B | 24,488 B |

**Timed** (card held, the median of three timed runs after the warm-up):

| Centres | Tasks | Threads | v0 (ms) | v3u (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 4 | 55 | 4,455 | 930 | 365 | 2.55 |
| 6 | 231 | 18,711 | 1,761 | 1,537 | 1.15 |
| 8 | 666 | 53,946 | 4,256 | 4,009 | 1.06 |
| 12 | 3,081 | 249,561 | **17,480** | **17,824** | **0.98** |

At 255 registers the 3080 holds 8 warps an SM, about 17,000 threads, so
only the 4-centre launch fits in one wave. The gain shrinks as the launch
fills the card and is gone at molecule scale.

**Profiled** (Nsight Compute; the (dd|dd) at 12 centres, the (gg|gg) at 6):

| | `seri<2,2,2,2>` committed | `seri<4,4,4,4>` unrolled |
|---|---:|---:|
| DRAM throughput | 86.8% (642 GB/s) | 72.8% (538 GB/s) |
| Issue slots busy | 8.9% | 1.5% |
| Executed IPC | 0.36 | 0.07 |
| L1 / L2 hit rate | 24% / 18% | 14% / 36% |
| Occupancy, theoretical / achieved | 25% / 24% | 16.7% / 16.0% |

The committed `seri<4,4,4,4>` could not be profiled. Its launch hit the
driver's launch timeout under instrumentation in every replay mode tried
(kernel, then application with only the throughput section), while the
same launch runs in 1.76 s unprofiled. It is 1.15× slower than the unrolled
form on the same input, so it is at least as starved.

**What this says.** Both classes are bound by DRAM traffic, and the traffic
is local memory: the per-thread arrays (`R`, `Er`, `G`, the E tables) are
indexed at run time, so they live on the stack, and the stack misses L1 and
L2. At d that state is small, about 4 KB a thread. Constant indices let
ptxas keep much of it in registers (the stack frame drops by 1 KB, v3's 3.1×),
so the traffic falls. At g it is 30 KB a thread, which
across 17,000 resident threads is about 500 MB, a hundred times the 3080's
5 MB L2. No register file holds `R[969]`, so constant indices change the
instruction stream, not the traffic: the issue slots are 98.5% idle either
way. Neither index arithmetic nor the FP64 pipe binds at g.

The lever at g is therefore traffic per thread: state that every row thread
holds and rebuilds by itself. The committed launch gives each of a task's
81 row threads its own `R[969]`, Boys and ket tables. A warp-shared tower
(`R` and the bra tables formed once into shared memory, the lanes over the
rows), the form `ssd2eri3` takes at ⟨2,4,4⟩ and ⟨4,4,4⟩
(`docs/hessian.md`, "Stack at g") for 0.62–0.90× the time, removes that
copy. Candidate 6 as built here (rows a thread, in each thread's stack)
does the opposite at g: about 3 KB more stack a row, on 30 KB already.
Where between d and g candidate 3 stops paying was not measured; f is
the class to time.

### (gg|gg): the warp-shared tower

Built from that reading (`kernels/seri_4444_tower.cuh`). A block is one
warp and one task, with `n_task` blocks. Lane 0 forms the bra record's
per-axis E tables into shared memory once per bra record, and the ket
record's tables, Boys and `R[969]` once per record quartet, using the
committed kernel's own generated text (`e_axis_44.inc`, `r_16.inc`). Then
`__syncwarp`, and every lane runs the committed row code for the rows it
owns: rows ℓ, ℓ + 32 and ℓ + 64 of the task's 81, the upper half of a
diagonal bra pair dropped. The lanes read `R` and the tables from shared
memory, all at the same index, so the reads broadcast. Shared memory is
18.6 KB a warp, static.

- **t0** is the tower alone. Each row scatters every record quartet, as
  committed, so its arithmetic is the committed kernel's (deviation 0).
- **t1** adds scatter once (candidate 1), with `Vk` accumulated per owned
  row.
- **t2** adds the `Er` hoist (candidate 2), with `Er` formed once per bra
  record per owned row.

| Variant | Stack frame | Spill loads | 8 centres (ms) | 12 centres (ms) | Speedup at 12 | Deviation |
|---|---:|---:|---:|---:|---:|---:|
| v0 committed | 30,232 B | 11,228 B | 4,072 | 16,966 | 1.00 | 0 |
| v3u unrolled folds | 30,200 B | 24,488 B | 3,903 | 17,602 | 0.96 | 0 |
| t0 tower | 11,416 B | 12,156 B | 5,350 | 24,049 | 0.71 | 0 |
| t1 + scatter once | 15,072 B | 11,472 B | 5,317 | 23,897 | 0.71 | 4.6e-16 |
| t2 + `Er` hoist | 17,712 B | 11,472 B | 4,989 | 22,034 | 0.77 | 4.6e-16 |

The card was held and each time is the median of three runs after the
warm-up. At 4 centres (55 tasks, 55 warps) the tower is 0.67–0.72× the
committed kernel's time.

**Profiled** (Nsight Compute, application replay, 6 centres; the committed
kernel again timed out under instrumentation, so the unrolled form, which
behaves the same at scale, stands in):

| | v3u unrolled | t2 tower |
|---|---:|---:|
| DRAM throughput | 72% | **16%** |
| Cycles per issued instruction (a warp) | 103 | **18** |
| Of which, long-scoreboard stall | — | 13.9 |
| Blocks an SM: register / shared-memory limit | 2 / 8 (of 4 warps) | 8 / **5** (of 1 warp) |
| Occupancy, theoretical / achieved | 16.7% / 16.2% | 10.4% / 6.5% |
| L1 / L2 hit rate | 15% / 36% | 7.5% / 20% |

**What this says.** The tower does what it was built for: the per-thread
copy of `R` is gone, DRAM falls from 72% to 16% busy, and a warp issues
six times as often. It still loses, for two reasons:

- **Too few warps.** 18.6 KB of shared memory a warp holds an SM to 5
  of them, against the committed kernel's 8 (theoretical occupancy 10.4%
  against 16.7%). Achieved occupancy is lower still at 6 centres, where
  231 tasks are 3.4 warps an SM.
- **The per-lane arrays remain.** Each lane still keeps `Er[165]`,
  `G[165]` and `Vk` on its stack (11–18 KB). The G fold reads `Er` from
  that stack once per multiply-add, and the L1 hit rate is 7.5%. So
  three-quarters of a warp's cycles (13.9 of 18) wait on those loads,
  latency that five warps cannot hide. Lane 0 forming the tower while 31
  lanes wait adds to it.

At g the next lever is the fold itself, not more sharing. `G = H Er`,
with `H[q][p] = R[p + q]`, is a 165 × 165 matrix–vector product. Tiled
with a block of `Er` held in registers, it would cut its reads and writes of `Er` and `G` on the
stack more than tenfold at a tile of 16. A tower then also needs
less shared memory, or more tasks a block, to get back to 8 warps an SM.
Neither was built.

### The tolerance

The variants change only the order of the sums and, in candidate 4, where
`exp` is rounded. An element is a sum over 81 record quartets of folds about
35 terms deep, so the reordering can move it by a few ε times the sum of the
magnitudes of its terms. With cancellation between d components that sum
could be up to about 100 times the element itself. That makes the bar
1e-12 relative to the largest element. Every variant came in at
2–3 × 10⁻¹⁶, a few ε, so none of them changes the arithmetic beyond rounding.
Each variant also writes the same set of nonzero elements as v0.

## Verdicts

The carried ones are FelizJueves#794.

1. **Scatter once per task: carry.** It gives 1.07× by itself and costs
   36 doubles of accumulators at dd (no stack growth: the `Vk` it replaces
   was already that size). It is also what makes candidate 6 pay, since a
   thread owning several rows would otherwise multiply its atomics. The
   unrolled kernels already scatter once.
2. **Er hoist: carry.** It gives only 1.01× here, because forming `Er` is
   short next to the folds. But it needs no extra storage at one row a
   thread (NR × 35 doubles at NR rows), and it removes work that grows with
   the ket contraction depth.
3. **Unrolled, constant-indexed folds: carry below g, first.** At d this
   is the whole story: 3.13× on top of v2. With every Hermite index a
   constant, `R`, `Er` and `G` are addressed at immediate offsets and ptxas
   holds more of them in registers (the stack frame drops from 4336 B to
   3344 B), which cuts the local-memory traffic the kernel is bound by. The
   emitter can write the loops unrolled or emit straight-line folds; either
   way the index must be a compile-time constant. Only the `G` and `Vk`
   folds were unrolled here. `Er`'s formation and the scatter's transform
   still run rolled, since they run once per bra record and once per task.
   **At g it gives 0.98×** and four times the machine code ("(gg|gg): the
   triage"), so the emitter needs a cap. Where the cap falls between d and g
   is open; f decides it.
4. **exp folded into s: carry.** It gives 1.45× on (00|11), where six `exp`s
   are a large share of a short inner loop, and is still worth 1% at (22|22).
   It also lowers (00|11) from 124 to 98 registers. **Caveat for the
   emitter:** the record tables (`primitive_pair_class_view`) are shared
   with the density-fitting energy and derivative kernels, which compute the
   same `exp` themselves. The folded `s` therefore has to be a new field, or
   every consumer has to switch together. Folding the prefactor into `s`
   holds only where nothing needs `E^{00}_0` on its own.
5. **Exit dead rows before the loops: drop.** The gain is 0.5%, within run
   noise. A dead row is one of the 10 upper-triangle rows of a diagonal bra
   pair, and diagonal pairs are 24 of 300 here. At NR > 1 the live-row list
   that candidate 6 needs gives this for nothing anyway.
6. **Several rows a thread: carry, with the row count capped by stack.**
   Five rows a thread (one `ra`, all of its `rb`) share Boys, `R` and the ket
   tables between five rows and give 1.27× on top of v5. Twenty-five rows
   (one thread a task) lose some of that back: at 17 KB of stack a thread,
   and with only 45 k threads, the card runs out of resident threads to hide
   latency. The stack frame grows by about NR × (35 + 36) doubles (5.7 KB at
   NR = 5). At g that is NR × (Hermite + Cartesian-column) doubles, so stack
   times threads is where the cap binds. The emitter already has the "chunk
   of N bra rows" parameter (the committed kernel's launch comment); this
   sets N above 1, chosen per class by a stack budget that has to suit many
   cards, not by the 3080's optimum. At g the per-thread form adds traffic
   to a class already bound by it. The warp-shared tower, the sharing
   `ssd2eri3` uses at g, was built here and loses (0.71–0.77×, "(gg|gg): the
   warp-shared tower"). At g, sharing pays only once the per-lane fold
   arrays leave the stack.

Not timed: the f classes, candidates 1, 2 and 4 at g outside the tower, a
tiled G fold, the HIP build, or a full SCF's conventional pass. These are
three classes on one card, enough to rank the candidates. They are not a
ladder.
