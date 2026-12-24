# store — the triples' blocks and iteration history under a memory cap

`src/store.rs` (#6255), checked by `tests/store.rs`. The two largest things a
run holds are the triples' undressed blocks and the DIIS vectors. Each has a
cap, and what does not fit is rebuilt or left out. No cap changes a residual.

## The caps

`Limits { blocks, history }`, bytes. An unset one is half, or a quarter, of
the memory the machine has available (`MemAvailable`), read when the blocks
are about to be made. By then the pairs' integrals, the triples' spaces and
their starting amplitudes are held; read at the start of the run, the shares
would count that memory as free. The last quarter is for the amplitudes, the
residual and the update of the iteration under way and for each thread's own
arrays. A machine without `/proc/meminfo` counts as having 4 GB, and a
container's own limit is not read.

## Blocks

`chosen` ranks the triples by the operations of a rebuild over its bytes and
holds, in that order, each one that still fits. The count includes the metric
factor, which the dressing reads, and the Fock blocks.

`Store::blocks(t)` lends the held blocks, or builds them by the call that made
the held ones, `blocks::blocks`, on the thread that asks. So the bits are the
same. The caller drops them once they are dressed: a thread has one rebuilt
triple at a time. The store counts what is lent, so `Store::peak` is what was
really there at once. The dressed copy, one a thread at any cap, is not in it.

## History

The singles and doubles always keep eight vectors, as they take little memory
(propane's take 4 MB, its triples' 1.85 GB). The triples keep what fits:

- all eight: the three amplitudes are one vector with one set of coefficients;
- two to seven: they are extrapolated by themselves over their last few;
- fewer than two: they take the plain Jacobi update, as PySCF does by default.

Updates `h2o_dimer` takes at the defaults, by
`what_a_shorter_history_costs`, a by-hand case:

| T3 vectors | 0 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| the pairs keep eight (the code) | 19 | 19 | 18 | 18 | 18 | 19 | 19 |
| one shorter history for all three | 19 | 32 | 24 | 22 | 20 | | |

The second row is why the triples are on their own: cutting every amplitude's
vectors is worse than leaving the triples out.

Propane at the defaults takes 15 updates with eight vectors, 16 with two and 20
with none.

## Results

`h2o_dimer` at the defaults, 112 triples, 140.6 MB of blocks, four threads. The
peak depends on which triples meet, so it moves a little from run to run:

| Blocks cap | Held | Peak (MB) | Cap and a triple a thread (MB) | Three residuals | ΔE (Eh) |
|---|---|---|---|---|---|
| all | 112 | 140.6 | 149.6 | the same bits | 0 |
| half | 42 | 74.8 | 79.3 | the same bits | 0 |
| none | 0 | 6.4 | 9.1 | the same bits | 0 |

| T3 vectors | Updates | ΔE (Eh) | Bar |
|---|---|---|---|
| 2 | 19 | 4.2e-11 | 1e-9 |
| 0 | 19 | 3.8e-11 | 1e-9 |

Propane, nothing held and no T3 vector, against everything held: the energy
moves by 5e-11 Eh and the process peaks at 0.9 GB instead of 3.7. All 210
triples are rebuilt in each of the 21 residuals: 107 of the 2229 thread seconds
in the triples' loop, 5%. That run took 612 s for its 20 updates; the one with
two vectors and every block held took 409 s for 16 and peaked at 2.1 GB.

## Octane on a 15 GB box

Counted and not run: CCSD, `t0` and the sizes, at the defaults.

| | |
|---|---|
| triples listed / kept | 1394 / 1382 |
| strong / weak, mean TNOs | 375 / 1007, 47.3 / 35.8 |
| blocks wanted | 11.0 GB |
| T3 | 0.74 GB |
| free at the start | 16.0 GB |
| free when the blocks are made | 11.9 GB |
| default caps: blocks / history | 5.96 / 2.98 GB |
| T3 vectors that fit | 2 |
| rebuilding all 1382 once, four threads | 34 s |

It fits. What is held before the blocks (4.1 GB, T3 in it), the two caps, and
the 0.74 GB each of a residual and an update add up to 14.6 GB at most; the
history has room for those two when they are made, so the real sum is nearer
13.1. A little under half the blocks are rebuilt, some 15 s of a
residual. The two
vectors only just fit. A little less free memory gives none, which the updates
above say costs little.

#6255's estimate was 2,900 triples of 30 TNOs and 20 GB of blocks.
