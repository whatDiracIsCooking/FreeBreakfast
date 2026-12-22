# The GPU layer: what was measured

The measurements [`gpu_layer.md`](../gpu_layer.md) rests on, append-only
and not spec ([`documentation.md`](../documentation.md), "What a comment
and a page hold"). Each entry is as the page carried it on 2026-12-22 at
9bc665cf1, its card named in it where the page named it.

## The bridges

The C++ tree's bridges, counted on 2026-11-12
([`gpu_layer.md`](../gpu_layer.md), "The layer already exists"):

| | Count |
|---|---|
| Bridge headers (`*_bridge.h`) | 42 |
| Launcher translation units (a `.cu` outside a `kernels/` directory) | 48 |
| Launch functions the bridges declare | 114 |
| Launchers that allocate, synchronize, record or wait on an event, or set the device | 0 |
| Bridges that pass a struct by `const &` | 18 |
| Bridges that are templates over the element type | 7 (all in `recipes`) |
| Generated kernel units (`kernels/*.cu` under `integrals`) | 1205 |

## No device link

([`gpu_layer.md`](../gpu_layer.md), "Build".) The runtime loads a module
whole at its first launch in a process, so one device link made the
integrals library one 434 MB sm_86 image that cost 0.9 s, and its first
function 0.4 s more, in every process's first integral (#2863); a unit's
module is 0.17 MB at the median and 1.4 MB at most, and loads in
milliseconds. The library on disk is larger, 360 MB against 128 MB,
since the units' small images go uncompressed.

## K's product

**K's update in a J/K pass from C is a syrk** into the lower triangle,
at half a gemm's flops, mirrored once the pass is done. gly10 cc-pVDZ
over cc-pVDZ-JKFIT, release, the SCF's seconds an iteration: on the RTX
3080, 3.180 with a gemm and 2.775 with the syrk, one run each (#1858);
on the gfx1200, ROCm 7.15, iterations 0 to 18 of three runs each, every
one converged in 19 to the same energy (#2233):

| K's product | `ROCBLAS_USE_HIPBLASLT` unset | `=0` |
|---|---|---|
| gemm | 3.969, 4.307, 4.293 | 3.385, 3.390, 3.392 |
| syrk | 4.666, 4.674, 4.676 | 2.945, 2.936, 2.934 |

With the routing on, #1858's gemm was the faster on HIP; with it off,
the syrk is 13% faster than the gemm and 30% faster than what HIP
shipped, and the whole run's wall fell from 94–99 s to 69 s, the run's
other GEMMs included.

## fp64 emulation

([`gpu_layer.md`](../gpu_layer.md), "The runtime".) On the handle, as
first shipped, the emulated mode also emulated the pass's memory-bound
`Dgemv`s, J's ~170× slower, and a gly10 SCF iteration went from 2.81 s
to 6.66 s (`experimental/gemm/emulation`, #2225). At 53 bits it is
faster: gly10's SCF loop (RTX 3080, cc-pVDZ/cc-pVDZ-JKFIT, one GPU) 2.90
s per iteration native, 2.00 s emulated (1.45×), the energy within
1e-12. K's product at gly10 needs ~192 MiB of it, past the 128 MiB
workspace, and cuBLAS then takes all of it from the stream-ordered pool.

## Deep contractions

The probe's energy and conventional-ERI tables and each item's times
([`gpu_layer.md`](../gpu_layer.md), "Deep contractions"; the derivative
families' are [`hessian.md`](hessian.md), "Deep contractions").

**The energy's B build, `ssperi3`**, every class's launch over every
shell pair, unscreened, on the RTX 3080; time only, measured before the
kernel accumulated (below):

| System | Whole | Budget | Slowest launch whole | Its budget |
|---|---|---|---|---|
| ZnH₂, cc-pVDZ / cc-pVDZ-acCD-6-6 | 9.62 s | 0.22 s | `⟨2,2,4⟩`, 48 cells, 0.64 s | 70,656 cells, 0.0043 s |
| Zn(gly)₂, the same sets | 12.2 s | 2.14 s | `⟨2,2,3⟩`, 2,730 cells, 0.67 s | 97,050 cells, 0.012 s |
| gly5, cc-pVDZ / cc-pVDZ-JKFIT | 0.52 s | 0.50 s | `⟨0,0,0⟩`, 1,321,334 cells, 0.076 s | unchanged |

**The conventional ERI**, timed through the binary (`[scf]`, `[eri] mode
= "conventional"`, the `eri` step's run in `timing.json`, which holds
the build and its host packing), not a launch at a time: ZnH₂ in
cc-pVDZ, 53 AOs, 90.7 s; Zn(gly)₂, 223 AOs, 628 s; benzene
(`tests/data/benzene.xyz`), 114 AOs and no deep contraction, 5.4 s, the
control. A task is one bra pair against one ket pair, a thread a
spherical bra row, and every thread runs the task's whole bra × ket
record products: a Zn s–s pair against itself is one thread over 160,000
primitive quartets. That one thread is a floor no batch width moves,
which is why ZnH₂'s 231 shell pairs take seventeen times benzene's
1,485.

**`ssd2eri3` on gly5.** Its gly5 launches of 246,030 and 795,497 shallow
cells take the 1.7 s a split ZnH₂ launch does.

**Item 1, the split of `ssgeri3` and `ssd2eri3`.** Measured: the ZnH₂
gradient's kernels 151.6 s to 2.0 s, Zn(gly)₂'s 158.6 s to 10.8 s,
agreeing with the whole cells to 6e-13 of the largest element; the
Hessian's, ZnH₂'s 80 s to 25 s and Zn(gly)₂'s 207 s to 155 s, to 2e-10.
No FelizJueves change. PR 2530's ZnH₂ cc-pVTZ gradient should fall from
340 s to tens of seconds (its generator's one-aux-record cells already
gave 34 s); its Hessian gains at most the 3 times above until item 4.

**Item 2, `ssxeri3` accumulates.** Measured, time only: ZnH₂'s blocks
204 s to 2.0 s, Zn(gly)₂'s 485 s to 15 s, gly5's 5.8 s to 3.0 s. Built
(#2535, FelizJueves#783): the launcher exports
`FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`, and with the atomics ZnH₂'s
blocks take 2.25 s split and gly5's 2.94 s ([`hessian.md`](hessian.md),
"Deep contractions").

**Item 3, `ssperi3` accumulates.** Measured, time only: ZnH₂'s B kernels
9.6 s to 0.22 s, Zn(gly)₂'s 12.2 s to 2.1 s, once a calculation. On the
RTX 3080 the `eri` step's run takes 9.3 s → 0.30 s for ZnH₂ and 1.03 s →
1.00 s for gly5, and the energies agree to 1e-12 hartree.

**Item 4, `ssd2eri3`'s mapping.** Zn(gly)₂'s explicit Hessian kernels
stay at 155 s split, its `⟨1,1,2⟩` 13 s at any split. With a record pair
a lane, the split pass on the RTX 3080: ZnH₂ 25.7 s to 17.9 s, Zn(gly)₂
152.7 s to 102.0 s, gly5 17.7 s to 17.3 s; the stacks and the classes
are [`hessian.md`](hessian.md), "Deep contractions".

**Item 5, the conventional ERI's pairs split.** The probe, the Coulomb
pass over ZnH₂'s whole triangle a class pair at a time on the RTX 3080
with the pairs cut toward `T` (time only, before the kernels added):
34.6 s whole, 3.7 s at `T` = 10,000, 3.2 s at 30,000, 3.1 s at 100,000;
`(sp|pp)` 1.5 s whole and 0.38 s at 10,000.
