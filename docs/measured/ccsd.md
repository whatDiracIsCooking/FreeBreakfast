# The DF-CCSD energy: what was measured

The measurements of the DF-CCSD energy, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`ccsd.md`](../ccsd.md) carried it on
2026-12-22 at e8ad0741f, its card, commit and its run's date named in
it where the page named them.

## Measured

Benzene (`tests/data/benzene.xyz`) and tetracene in cc-pVDZ over
cc-pVDZ-JKFIT with the core frozen, `[scf]` at `examples/ccsd.toml`'s
tolerances; release builds, one run each, on one A100-PCIE-40GB (card 0,
`devices = [0]`, CUDA 13.0) beside an EPYC 7H12 at the default host
threads, the card to itself. Tetracene is idealized, the geometry being
nothing these rows depend on: regular hexagons with C–C 1.40 Å, C–H
1.09 Å, planar. Benzene correlates 15 occupied orbitals with 93 virtuals
over 558 aux functions, `t2` 15.6 MB; tetracene 42 with 252 over 1536,
`t2` 896 MB. The binary is the tree at #3173's `ccsd` step (36a23e7e);
the timings are recorded and held to no bar.

**Tetracene is the largest acene the card holds at the defaults.** At
`diis_space` 8 gpu0 holds the DIIS ring's 16 columns of `o v + o² v²`
beside the resident set, so the device bytes are about 24 columns of
`t2`: tetracene plans 20.30 GiB of the 35.05 GiB cap. Pentacene (51
occupied, 305 virtuals, 1862 aux functions, `t2` 1.94 GB) plans
43.74 GiB, 30.97 GB of it the ring, and is refused; at `diis_space` 4 it
plans 29.31 GiB. gly5 (59, 299, 1861) plans 56.19 GiB, 39.84 GB of it
the ring. The resident `t2`, times the ring's columns, is what limits the
next size, not the phases' scratch.

Each run times four iterations (`energy_tolerance` 1e-3 and
`amplitude_tolerance` 2e-2, met at the fourth on both molecules); the
converged runs, at the page's example tolerances 1e-10 and 1e-8, give the
counts. The step had no scopes of its own at #3173, the ladder phase's
being its tasks' (`rows`, `tile`, `ladder`, `download`), so these phases
were split from an Nsight Systems trace of the same config under a build with
`fb-core-gpu`'s `tx` feature, on the step's host thread: the dress phase
from its first copy to the turn's upload, F̃ on the host included; the
ladder from its first range to its last; the residual phase to its rows'
download, and the wait on that download less the copy itself (its work
is enqueued, so the wait is its device time); the host's sum (the
ladder's gather, the residual's and Ω) to Ω's upload; the update to the
next dress, of which the DIIS step (the ring's copies, its Gram, solve
and extrapolation, to the copy back into the amplitudes) and the copies
are device times. The copies are the turn's slabs up and the residual's
rows down, and the update's Ω up and amplitudes down, about 40 ms each of
tetracene's 896 MB. Each iteration's phases are its interval exactly, so
what the step's `run` holds past them is its own setup and the start (the
dress at `t1 = 0` and the MP2 amplitudes).

| | Benzene | Tetracene | Tetracene |
|---|---|---|---|
| `[ccsd] mem_per_gpu` | default, 2 GiB | default, the least: 5.66 GB | 12 GB |
| Dress batch; ladder block; residual block | 558; 15, `B̃_vv` resident; 15 | 701; 31, resident; 1 | 1536; 42, resident; 42 |
| Dress phase | 35.8 ms | 0.468 s | 0.475 s |
| Ladder phase | 14.6 ms | 1.338 s | 1.311 s |
| Residual phase | 11.4 ms | **3.882 s** | 1.415 s |
| The host's sum | 13.9 ms | 0.674 s | 0.754 s |
| The update but the DIIS step and the copies | 2.7 ms | 0.140 s | 0.146 s |
| The DIIS step | 0.5 ms | 0.027 s | 0.028 s |
| The copies | 2.1 ms | 0.114 s | 0.120 s |
| An iteration, the mean of the second to the fourth | 81.1 ms | 6.643 s | 4.248 s |
| The start and the step's setup | 48.5 ms | 0.618 s | 0.593 s |
| Four iterations; the trace's step `run`; unattributed | 296.0 ms; 344.4 ms; 0.0 % | 26.08 s; 26.70 s; 0.0 % | 16.38 s; 16.98 s; 0.0 % |
| The step's `run`, four iterations, no trace | 333.6 ms | 26.63 s | 16.53 s |
| Converged: iterations; the step's `run` | 16; 1.190 s | 24; 159.68 s | 24; 99.15 s |
| E_corr, converged | −0.822590748298 Eh | −2.397524796133 Eh | −2.397524796133 Eh |

The first iteration has no dress phase, the start's being its, and is
left out of the mean. The traced runs' `run` was within 3.3 % of the plain runs', and the
two tetracene grants converge to the same E_corr to the digit.

The ladder's block width, from its scopes in `timing.json` (all four
tasks' rows summed, a turn's mean), at the narrowest grant each molecule
takes and up to the width's bound, `o`:

| Molecule | Grant | Ladder block | A turn's ladder |
|---|---|---|---|
| Benzene | the least, 107 MB | 12, `B̃_vv` streamed | 22.3 ms |
| Benzene | 150 MB; 400 MB; the default, 2 GiB | 15, resident | 13.5 ms; 13.5 ms; 15.4 ms |
| Tetracene | the default, the least: 5.66 GB | 31, resident | 1.337 s |
| Tetracene | 8 GB; 12 GB; 18 GB | 42, resident | 1.301 s; 1.313 s; 1.318 s |

What the rows say:

- **The ladder runs near the card's fp64 rate and its width does not
  move it.** Tetracene's ladder is about 1.5e13 flops a turn, the tiles'
  `n_aux v⁴` and the contraction's `o² v⁴`, each times `1 + w / v` for the
  diagonal pairs: 11 TFLOP/s in 1.34 s, of the A100's 19.5 with its fp64
  tensor cores. 31 virtuals a block is within 3 % of 42, so the default is
  a bound that is not the slow end; only benzene's streamed `B̃_vv`, at a
  grant no default gives, is.
- **At tetracene the default grant is the residual phase's slow end.**
  The default is the least, 5.66 GB, which leaves the residual phase one
  occupied orbital a block: 3.88 s of a 6.64 s iteration, 58 %. At 8 GB
  its blocks are 26 orbitals and at 12 GB all 42, and the phase takes
  1.42 s, the iteration 4.25 s and the converged run 99 s against 160 s.
  The default was then `max(2 GiB, the least)`, which suits benzene,
  whose 2 GiB holds every block whole, and not a molecule whose resident
  set is most of the grant. Since #3224 it holds the residual phase's
  blocks of 8 orbitals where the least holds fewer: from the dry budget
  (`--budget-only`), tetracene's default is 6.28 GB, its blocks 8
  orbitals and the step's scratch 20.88 GiB of the 35.05 GiB cap (20.30
  at the least); benzene's stays 2 GiB and its plan unchanged.
- **The dress phase matters**: 0.47 s of tetracene's 4.25 s at 12 GB,
  11 %, and benzene's largest phase, 44 % of its iteration. It dresses
  each aux row by dense `1 ± t`, `2 n_mo³` a row in two small gemms (1402
  launches a batch of 701 rows), where "The dressing"'s block formulas
  are about `n_mo² o`; #3225 dressed by the blocks and moved the store's
  unpack to the device (below).
- **The host's sum is the next**: 0.67–0.75 s a turn on tetracene, 16 %
  at 12 GB, for the ladder's gather and Ω over three `o² v²` arrays on
  one host thread; #3226 moved it to gpu0 (below).
- **The update, the DIIS step and the copies are small**: together 0.29 s
  of tetracene's iteration, 7 %, each copy near the link's 23 GB/s.

**From #3227 on, a turn's phases are `timing.json`'s rows**
([`diagnostics.md`](../diagnostics.md), "Scopes"), no trace needed: the
step's top-level rows are `start` (holding the start's `dress`), a
`turn` each iteration and its `update`. A turn holds `dress` (from the
second turn on, the first's being the start's) and the host's `sum` on
the step's thread, and on each GPU's thread `upload` (F̃'s blocks and the
slabs, and on another GPU than gpu0 the amplitudes and their `u`),
`ladder` (its tasks' rows beneath it), `residual` and `download` (the
residual's rows, read; on gpu0 since #3226 only the upload's host end);
an update holds gpu0's `jacobi` (with `‖Δt‖²`), `diis`, `energy` (`u`,
the energy and Φ) and `download` (the scalars, the amplitudes and the
ring's flag, read), and until #3226 an `upload` (Ω) first. Each is a stage
ended over the streams it ran on, so under the run's `sync_stages` its
row is the device's time, and the binary's line gives a turn and an
update by stage, each its mean (`steps/tests/device/ccsd_scopes_device.rs`
keeps the rows). The copies have rows of their own so that the transfer
plan's savings (#3226, #3222, #3225) show directly.

The baseline the transfer plan is measured against: naphthalene (above's
idealized acene at two rings; 10 frozen, 24 active occupied and 146
virtual orbitals, 884 aux functions, `t2` 98 MB) at the page's example
tolerances 1e-10 and 1e-8, at the default grant (2 GiB: dress 884,
ladder 24, residual 24, `B̃_vv` resident); the release binary at #3227,
one run with `sync_stages` beside one without, on one A100-PCIE-40GB
(card 1 of the box, `devices = [0]`, CUDA 13.0), the card to itself, on
2026-12-09. Both converge in 21 iterations to E_corr
−1.347205155948 Eh.

| Row | A turn's mean, `sync_stages` |
|---|---|
| `dress` (×20) | 96.8 ms |
| `upload` | 3.6 ms |
| `ladder` | 96.3 ms |
| `residual` | 76.8 ms |
| `download` | 4.3 ms |
| `sum` | 77.6 ms |
| **`turn`**; without `sync_stages` | **350.9 ms**; 332.8 ms |
| `update`'s `upload` | 9.9 ms |
| `jacobi` | 1.0 ms |
| `diis` | 3.0 ms |
| `energy` | 7.8 ms |
| `download` | 3.9 ms |
| **`update`**; without `sync_stages` | **31.7 ms**; 31.8 ms |
| `start`; without | 122.3 ms; 123.1 ms |
| The step's `run`; without | 8.156 s; 7.780 s |

A turn's stages are its time to 0.1 ms. The update's 6 ms past its
stages is its host work after them, chiefly `t2` (98 MB) copied out of
its pinned end. The copies, the turn's two and the update's two, are
21.7 ms of an iteration's 382.6 ms, 6 %; the host's sum is 20 %, and the
dress phase 25 % of an iteration that has one.

**Ω summed on gpu0 (#3226).** The same config, binary and card at
#3226: gpu0's ladder slices go straight into Ω's buffer, its residual
rows stay, and Ω is the permute-add's on gpu0, so on one GPU the turn's
`download` and the update's `upload` carry nothing of Ω and the host
holds no `Ω^lad` or gathered rows (the step's heap 570.18 → 382.78 MiB).
21 iterations, E_corr −1.347205155948 Eh, the same to the digit.

| Row | #3227 | #3226 |
|---|---|---|
| `ladder` | 96.3 ms | 82.2 ms |
| `download` | 4.3 ms | 0.005 ms |
| `sum` | 77.6 ms | 1.9 ms |
| **`turn`**, `sync_stages` | 350.9 ms | 254.7 ms |
| `update`'s `upload` | 9.9 ms | (gone) |
| **`update`**, `sync_stages` | 31.7 ms | 23.2 ms |
| A turn and its update, without `sync_stages` | 364.6 ms | 258.9 ms |
| The step's `run`; without `sync_stages` | 8.156 s; 7.780 s | 5.951 s; 5.564 s |

The ladder's 14 ms are its tasks' slices no longer coming down. Without
`sync_stages` nothing on gpu0 waits for the turn's device work until the
update's `download`, so the plain run's split between `turn` (169.7 ms)
and `update` (89.2 ms) moves while their sum is the iteration's.

**`B̃_vv` held on the device (#3222).** The same config and card at
#3222 over #3226 merged (1d311e0d), the "before" its release binary
there: at the default 2 GiB, dress batches of 884, ladder and residual
blocks of 24, `B̃_vv` now held, so the dress phase no longer brings it
down and the ladder and residual phases no longer take it up (the
step's heap 382.78 → 239.02 MiB, its device scratch 2.76 → 2.90 GiB, its
pinned 629.92 → 462.52 MiB). 21 iterations, E_corr
−1.347205155948 Eh, the same to the digit.

| Row | #3226 | #3222 |
|---|---|---|
| `dress` (×20) | 100.7 ms | 71.0 ms |
| `ladder` | 82.5 ms | 69.1 ms |
| `residual` | 77.3 ms | 65.7 ms |
| **`turn`**, `sync_stages` | 261.2 ms | 207.5 ms |
| The step's `run`; without `sync_stages` | 6.107 s; 5.643 s | 4.961 s; 4.926 s |

**The dressing by its blocks, the store unpacked on the device
(#3225).** The same config and card over #3222 (db384ea8), the "before"
its release binary there, `sync_stages` on: a batch's rows of the store
go up packed, `n_mo (n_mo + 1) / 2` a row where the dense rows were
`n_mo²`, and are unpacked by `fb_cc_unpack`; the batch is dressed by
`fb_cc_dress`, "The dressing"'s blocks with each element's sum on one
thread, where each row was two dense `n_mo³` gemms of its own (the
step's pinned 462.52 → 439.16 MiB, its device scratch unchanged).
21 iterations, E_corr −1.347205155948 Eh, the same to the digit;
benzene's 16 iterations, −0.822590748298 Eh, likewise.

| Row | Naphthalene, #3222 | #3225 | Benzene, #3222 | #3225 |
|---|---|---|---|---|
| `dress` | 72.0 ms (×20) | 27.1 ms | 24.2 ms (×15) | 7.8 ms |
| **`turn`**, `sync_stages` | 207.1 ms | 163.5 ms | 41.4 ms | 26.2 ms |
| `start` | 105.5 ms | 55.4 ms | 31.9 ms | 16.3 ms |
| The step's `run` | 4.955 s | 3.990 s | 0.761 s | 0.501 s |

The dress phase is now 17 % of naphthalene's turn; what is left of it is
the batch's packed rows copied into the pinned staging and up (about
115 MB on naphthalene), the two `G` sums over the batch and the slabs
coming down, not the dressing.
