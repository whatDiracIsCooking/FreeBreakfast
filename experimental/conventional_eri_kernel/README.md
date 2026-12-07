# `conventional_eri_kernel/`

How much faster do the conventional (full) ERI kernels in
`integrals/kernels/eri/conventional/kernels/` get from the six restructurings
of #2858, and which of them should go into the FelizJueves emitter? Each one
was applied by hand to a copy of a committed kernel and timed on the RTX 3080.

**Answer.** Unrolling the folds (candidate 3) is the big win: 3.1× on
`seri<2,2,2,2>` by itself. Taken together, the restructurings make that
kernel 4.4× faster (3219 → 733 ms). Folding the `exp` prefactor into `s`
(candidate 4) makes `seri<0,0,1,1>` 1.45× faster. Carry 1, 2, 3, 4 and 6;
drop 5.

## What is here

| File | What |
|------|------|
| `kernels/seri_{0011,2222}_v0.cu` | The committed kernels at c01ce73d, renamed (`seri<…>` → `seri_…_v0`) and run through the tree's clang-format, otherwise unchanged |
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
```

The build needs only nvcc and the tree's submodules (`deps/FelizJueves/include`
for `runtime.h`, `integrals/kernels/shared` for `eval_boys.h`), with no CMake
build.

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
3. **Unrolled, constant-indexed folds: carry, first.** This is the whole
   story: 3.13× on top of v2. With every Hermite index a constant, the
   `/6`s and multiplies disappear, `R`, `Er` and `G` are addressed at
   immediate offsets, and ptxas holds more of them in registers (the stack
   frame drops from 4336 B to 3344 B). The emitter can write the loops
   unrolled or emit straight-line folds; either way the index must be a
   compile-time constant. Only the `G` and `Vk` folds were unrolled here.
   `Er`'s formation and the scatter's transform still run rolled, since they
   run once per bra record and once per task.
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
   cards, not by the 3080's optimum.

Not timed: other classes, the HIP build, or a full SCF's conventional pass.
These are two classes on one card, enough to rank the candidates. They are
not a ladder.
