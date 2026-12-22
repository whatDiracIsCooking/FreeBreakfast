# DF-RHF: what was measured

The measurements of the DF-RHF chain, `eri` and the SCF over the
`EriManager`, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`programming_model.md`](../programming_model.md)
carried it on 2026-12-22 at 6f7f8a4b2, its card and its run's date named
in it where the page named them.

## The glycine chains on 1, 2 and 4 GPUs

The prototype's numbers, of the design `fb-steps` ports: 4× RTX A6000
(CUDA), 2026-11-26, a release build, one run each, cc-pVDZ over
cc-pVDZ-JKFIT. They are measurements, not bars; the steps' tests hold the
energies ([`testing.md`](../testing.md), "The steps' tests"). Since then the
SCF's first pass is from the guess's factor, not from D, and K's
update is a syrk ([`gpu_layer.md`](../gpu_layer.md), "The runtime"),
so the `scf` column is an upper bound on today's.

19 iterations every time, at the default `mem_per_gpu` of 2 GiB. PySCF is
its DF-RHF over the same two sets. The ERI buffer is what the plan
charges a GPU for it; the aux batches are 231 rows at gly5 and 62 at gly10,
what a 128 MiB staging buffer holds.

| Molecule | ERI buffer | GPUs | E, hartree | \|E − PySCF\| | Budget mode | `eri` | `scf` |
|---|---|---|---|---|---|---|---|
| gly5: 379 AOs, 1861 aux | 792 MiB | 1 | −1110.135779508227 | 3.9e-11 | 1.0 s | 1.1 s | 5.1 s |
| | | 2 | −1110.135779508228 | 3.8e-11 | 1.3 s | 0.7 s | 3.0 s |
| | | 4 | −1110.135779508227 | 3.9e-11 | 1.8 s | 0.5 s | 1.9 s |
| gly10: 734 AOs, 3606 aux | 881 MiB | 1 | −2144.284111689077 | 5.5e-11 | 5.7 s | 10.2 s | 58.3 s |
| | | 2 | −2144.284111689077 | 5.5e-11 | 6.0 s | 5.3 s | 29.9 s |
| | | 4 | −2144.284111689077 | 5.5e-11 | 6.5 s | 2.8 s | 15.6 s |

- **The energy does not depend on the GPU count**: the same to 1e-12 across
  each molecule's three runs, 5.5e-11 from PySCF at gly10, against the bar
  of 1e-9.
- **K from the occupied orbitals is what the SCF's time was.** gly10 has 155
  occupied orbitals of 734. From D, one GPU took 233.6 s for the 19 passes;
  from C it takes 58.3 s, of which the guess's pass, still from D, is about
  12 s.
- **The SCF scales with the GPUs**: 1.9× on two and 3.7× on four at gly10.
  At gly5, 1.7× and 2.6×.
- **The pass's ring hides the copies.** A pass uploads its GPU's whole share
  of B: at gly10, 7.27 GiB, about 0.45 s of host copy and 0.27 s of upload
  beside 2.5 s of contraction (timed apart, with a sync after each). Both
  run under the batch before's contraction, so there the pass took the
  contraction's time. The copies grow as
  n_aux × n_ao² and the contraction as that times n_occ, so they hide
  better as the molecule grows.
- **Where it does not hide: one batch.** A share that fits one aux batch
  has no batch before it to hide under. Benzene's iteration is 13.4 ms, of
  which about 2.7 ms is the copy of its 28 MiB of B up.
- **The build of B was the host's scatter, and now scales**: 1.9× on two and
  3.7× on four at gly10. Element by element the scatter was 14.2 s of the
  17.3 s build on one GPU, with the GPU idle behind it; in tiles it is 2.7 s,
  and the build waits on the device, whose time is the fit.
- **An aux batch is one upload.** Its width is capped at what the staging
  buffer holds, so no batch is split across buffers, and the ERI buffer
  stops growing with the limit: at gly10 the batch is 62 rows and the
  buffer 881 MiB, at 2 GiB and at any limit above.

## Resident rows against a streamed pass

Where the ring does not hide the copies: a contraction faster than them.
On two A100s, K from C by syrk, the streamed pass is twice its
contraction: each GPU's thread spends most of the pass in the host copy.
Resident rows of B take both copies out (`[scf] stage_sync`, now
`sync_stages`, release, the `jk` stage a turn, now `contract` and the
host's turn bookkeeping before it, the mean of the run's turns with the
pass that fills the resident rows among them; gly30 from six turns' log
times):

| Molecule, GPUs | B per GPU | `mem_per_gpu` | Resident rows | `jk` a turn | `scf` |
|---|---|---|---|---|---|
| gly10, 2 | 3.63 GiB | 2 GiB | 976 of 3606 | 0.237 s | 4.93 s |
| | | 32 GiB | all | 0.126 s | 2.80 s |
| | | none resident (before) | 0 | 0.289 s | 5.92 s |
| gly10, 1 | 7.27 GiB | 32 GiB | all | 0.242 s | 4.81 s |
| | | none resident (before) | 0 | 0.512 s | 9.95 s |
| gly20, 2 | 27.62 GiB | 32 GiB | all | 1.071 s | 21.24 s |
| | | none resident (before) | 0 | 2.275 s | 44.11 s |
| gly30, 2 | 91.6 GiB | 32 GiB | 3566 of 10586 | 7.16 s a turn | |
| | | none resident (before) | 0 | 8.75 s a turn | |

The energies are the streamed runs' to every digit printed at gly10
and gly20, and within 1.5e-11 hartree (2e-15 of E) at the sixth turn of
gly30, not yet converged, where the resident rows end inside an aux
batch. Budget mode and the `eri` step take the same time either way
(42.7 s and 13.7 s at gly20, against 42.9 s and 13.3 s): the first pass
fills the resident rows at a streamed pass's cost.

## Resident rows with `mem_per_gpu` unset

With `[eri] mem_per_gpu` unset, two RTX A6000s (48 GB, release,
2026-11-30) keep every row of gly10 and gly20 resident, the device cap
defaulted or written at 38 GiB (a 40 GB card's less the margin's 2 GiB
floor then, 4 GiB since #2473), and gly30 in part: 2291 and 2316 of 5293
rows a card at the cap the 2 GiB floor defaulted, 44.62 GiB, 1908 and
1933 at 38 GiB. A dry budget at the written cap grants the run's rows
wherever every row is resident; at gly30 it grants gpu0 1916, eight rows
more, the solver's work buffer it counts as zero
([`memory.md`](../memory.md), "The final node").

## The reduce across NVLink pairs

The J/K pass's unordered reduce holds on three and on four RTX A6000s
(NCCL 2.32.6), NVLink pairs (0, 1) and (2, 3) joined across a PCIe host
bridge, so each ring mixes the pairs' peer path with shared memory
between them: the reduce within its `ranks × ε × Σ|x|` bar onto the
first GPU and the last (#2001).

## The step-end sync on the SCF iteration

The loop is one step, so the wrapper syncs once after it. The table was
measured when `sync_stages`' predecessor, `[scf] stage_sync`, added three
syncs, after the J/K build, after F with its energy and residual, and
after the DIIS step: time per iteration, each run listed.

| Run | Iterations | As built | With the three syncs |
|---|---|---|---|
| Water | 11 | 3.47, 3.53, 3.51 ms | 3.61, 3.60, 3.58 ms |
| Ethylene | 54 | 2.98, 2.86, 2.87 ms | 3.10, 2.94, 2.98 ms |
| Benzene | 11 | 13.74, 13.44, 13.41 ms | 13.68, 13.55, 13.53 ms |
| gly5 | 19 | 268.4, 269.6, 270.0 ms | 268.3, 270.1, 270.2 ms |
| gly10 | 19 | 3.066, 3.075 s | 3.070, 3.076 s |
| gly10, four GPUs | 19 | 825.3, 822.2 ms | 824.2, 824.8 ms |

- **The sync costs nothing that shows above benzene's size**, and at water
  and ethylene about 0.1 ms of 3 ms: some 30 µs for each of the three, what
  a sync of an idle stream costs (the wrapper's own, after each step of the
  chain, took 40 to 110 µs with the lock release).
- **The iteration already waits for the GPU**, whatever the wrapper does:
  the pass's ring keeps the host at most two aux batches ahead of the
  device, the decision reads E and the residual on the host, and the
  eigensolver's call returns only when the stream has drained. At gly10 the
  20 stream syncs of the loop as built blocked for 0.13 s of its 58.3 s.
  With the three syncs, 1.44 s is spent in them, 0.07 s an iteration, and
  the loop takes the same time: the wait moved, from `syevd`'s call to the
  sync after the J/K build.
- **So the host is never far ahead of the device in this loop**, and a sync at
  a step's end takes nothing from it. A loop whose host work could overlap the
  device's is where it would cost; none of the DF-RHF chain's is.

## The host copy of a streamed pass

As `EriManager::build_jk`'s doc comment carried it on 2026-12-22 at
bc8b3e7d7: an RTX A6000 (CUDA), cc-pVDZ over cc-pVDZ-JKFIT, `[eri]
mem_per_gpu` at 2 GiB, a host load of 4 to 11 on 28 cores. Each row is a
pass's host thread: the bytes it streamed, its loop, the batches' host
copies, and its waits on the device.

| Pass | Streamed | Loop | Host copy | Waiting on the device |
|---|---|---|---|---|
| gly10, fp64, one GPU | 6.7 GB | 1.92 s | 0.43 s | 1.46 s |
| gly10, fp32, one GPU | 3.6 GB | 0.24 s | 0.22 s | 0.004 s |
| gly10, fp32, two GPUs, each | 1.6 GB | 0.13 s | 0.11 s | 0.005 s |
| gly20, fp32, one GPU | 29 GB | 1.96 s | 1.87 s | 0.009 s |

gly10's fp32 SCF turn took 0.29 s streamed against 0.19 s with every row
resident.
