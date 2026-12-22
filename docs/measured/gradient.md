# DF-RHF gradient: what was measured

The measurements of [`gradient.md`](../gradient.md)'s pass, its batch
width, its fit, its cells' write and its screen, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as the page carried it on 2026-12-22 at 45ead1b38,
its card and its run's date named in it.

## What the prototype checked

Each host derivative against a central difference (h = 1e-4 bohr) of
`fb-integrals-host`'s own S, T, V and (P|Q), at the difference's own
error. The whole gradient against the `df_rhf` references of the C++ tree
(PySCF `df.grad.rhf`, `tools/emit/gradient_reference.py`): H₂O, NH₄⁺ and a
distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in cc-pVDZ /
cc-pVDZ-acCD-6-6 and in cc-pVTZ /
cc-pVTZ-JKFIT, the SCF at 1e-12 Eh and a commutator of 1e-10, with no
Schwarz screening: every term and the total within 1e-8 hartree/bohr, the
total's sum over atoms within 1e-9, at the widest and the narrowest
batches, fused and split. Measured, the worst term was 1.4e-10 (the
distorted water's potential), the totals within 8e-12 batched or not, and
the sums over atoms below 5e-14.

## What the gradient measures

The landed `[scf]` with `[gradient]` on the glycine chains in cc-pVDZ /
cc-pVDZ-JKFIT after the nuclear gradient's milestone (the scopes, the
batch's width, the fit over packed pairs, the MO store's A and u and the
cells' write, below): the release binary at main 08bff47e on the RTX
3080 (sm_86, 10 GB), `devices = [0]` and 4 host compute threads, with
`sync_stages = true`, one run each, on 2026-12-05; not held to a bar.
`[eri]` at its defaults; `[scf]` loosened to `energy_tolerance = 1.0`
and `commutator_tolerance = 1.0`, so every SCF stops after 4 iterations:
the gradient pass's cost depends on the sizes and on B, not on how far
the SCF converged. Times are the steps' runs and `df_gradient`'s scopes
from `timing.json`; the SCF turn is the mean of its `contract` scope, the
J/K pass, and the batch counts are the scopes' counts. A gradient alone
builds no MO store, so pass one runs in each.

| | gly5 | gly10 | gly15 | gly20 |
|---|---|---|---|---|
| Atoms; nao / naux / nocc | 38; 379 / 1861 / 80 | 73; 734 / 3606 / 155 | 108; 1089 / 5351 / 230 | 143; 1444 / 7096 / 305 |
| Rows of B resident | 1861 of 1861 | 1588 of 3606 | 595 of 5351 | 226 of 7096 |
| `eri` | 1.03 s | 10.28 s | 47.42 s | 143.72 s |
| SCF turn (`contract`) | 0.37 s | 3.83 s | 20.92 s | 63.65 s |
| **`df_gradient`** | **1.32 s** | **10.15 s** | **43.29 s** | **113.02 s** |
| Its ratio to the SCF turn | 3.6 | 2.7 | 2.1 | 1.8 |
| `pass one` | 0.18 s (14 %) | 2.96 s (29 %) | 15.34 s (35 %) | 46.19 s (41 %) |
| `fit` | 0.08 s (6 %) | 1.05 s (10 %) | 4.60 s (11 %) | 12.96 s (11 %) |
| `pass two` | 1.05 s (79 %) | 6.13 s (60 %) | 23.30 s (54 %) | 53.79 s (48 %) |
| of which `gamma` | 0.13 s | 1.97 s | 13.13 s | 34.86 s |
| of which `cells` | 0.04 s | 0.31 s | 1.30 s | 2.31 s |
| `one_electron_gradient`, beside it | 0.72 s | 4.29 s | 14.89 s | 32.18 s |
| Batches, pass one / pass two | 3 / 3 | 59 / 22 | 192 / 69 | 444 / 153 |
| Column chunks of the fit | 2 | 4 | 10 | 21 |
| `ssgeri3` launches | 72 | 510 | 1566 | 3293 |
| Process wall (`execute`) | 4.3 s | 36.4 s | 175.5 s | 513.9 s |

- **The gradient costs under two SCF turns at gly20**, and its ratio to
  the turn falls with the size, 3.6 at gly5 to 1.8 at gly20: past gly5
  the turn streams most of B from the host each iteration, as pass one
  does once.
- **The device bounds it on this card.** At gly20 pass one's gemms and
  pass two's `gamma` are most of the 113 s, each about `naux nao² nocc`
  multiply-adds in FP64; `cells` is 2.0 % of `df_gradient`. Pass one
  grows from 14 % to 41 %: it streams B's rows as the SCF does, 226 of
  gly20's 7096 resident, and keeps the J/K width while it streams.
- **`one_electron_gradient` finishes beside it** at every size, 32 s
  against 113 s at gly20.

Against the prototype, one row, the comparison "Steps" reads: gly20 on the same card, the prototype's gradient 224 s in
110 batches with its host S/T/V 31.0 s beside it, its SCF converged in
1460 s and its device half in one room. Three things were measured and
left out:

- **A second room per batch parity**, so that a batch's uploads ran
  beside the one before's compute, did not pay in the prototype: gly10
  took 20.6 s in 10 batches with two rooms against 20.4 s in 6 with one,
  since both passes are bound by the GPU's compute and the second room
  halves the batch width.
- **The derived bra centre** ("Which centre is derived") bounded at 4 %
  of `ssgeri3`'s time and 2.5 % of `df_gradient` at gly10 on gfx1200,
  the B-centre's work dropped outright, so it is not built (#2312).
- **Pass two's cells screened by their block of Γ** was counted and not
  built: the bounds a screen could form drop 8.3 % and 7.4 % of
  `ssgeri3`'s time at gly10 and gly20, under its 10 % rule ("The
  screen", #2584).

The landed calculation, `[scf]` with `[gradient]` with `[eri]` and
`[scf]` at their defaults, on one RTX A6000 (`devices = [0]`), one run,
for comparison. The gradient is `df_gradient` and `gradient` together;
`one_electron_gradient` runs beside `df_gradient` on the host. The SCF
took 19 iterations, the screen at its default 1e-12.

| Molecule | Card | SCF | Gradient | Batches |
|---|---|---|---|---|
| gly10 (73 atoms) | RTX A6000 | 41.9 s | 11.3 s, the one-electron 1.6 s beside it | ≤ 62 rows (~59) |

Across cards: gly20 (143 atoms; nao 1444, naux 7096, nocc 305) in
cc-pVDZ / cc-pVDZ-JKFIT, `[scf]` with `[gradient]`, the release binary
on `devices = [0]`, `[0, 1]` and `[0, 1, 2, 3]` of RTX A6000s (48 GB,
sm_86, PCIe) and 56 host threads, one run each, on 2026-12-01; not held
to a bar. `[eri]` at its defaults; `[scf]` loosened to `energy_tolerance
= 1.0` and `commutator_tolerance = 10.0`, so the SCF stops after 4
iterations: the gradient pass's cost depends on the sizes and on B, not
on how far the SCF converged, so the loose SCF times the same pass. Times
are the steps' runs from `timing.json`; the steady turn is the interval
between the log's iteration lines 1 to 3, the loop's mean including the
first build; the process wall clock includes budget mode's 45-47 s.

| Devices | `eri` | SCF turn (steady / loop mean) | `df_gradient` | `one_electron_gradient`, beside it | Process wall |
|---|---|---|---|---|---|
| 1 | 120.7 s | 29.4 s / 34.0 s | 124.8 s | 8.8 s | 431 s |
| 2 | 61.6 s | 14.9 s / 18.2 s | 62.0 s | 9.7 s | 246 s |
| 4 | 31.7 s | 7.5 s / 10.1 s | 31.5 s | 9.0 s | 156 s |

`df_gradient` ran fused, in aux batches of at most 16 rows (the J/K
pass's width) in every run, and scales with the cards: 3.96× on four. On
one card 5345 of B's 7096 rows were resident and the rest streamed from
the host copy; on two and four every row was resident. The pass's
accumulators and Wᴷ are summed on the host in GPU order, while the SCF's
J/K fragments reduce onto gpu0 through NCCL ("The manager's call"). The
step's three phases are its scopes ("What the landed pass measures",
below). The three gradients agree within
6.6e-12 hartree/bohr. `steps/tests/device/gradient_gpus.rs` holds water's on two
devices and on every visible device up to four against one GPU at 1e-11.

## What the landed pass measures

gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT, `[scf]` with `[gradient]`
with `sync_stages = true`, the release binary on one A100-PCIE-40GB
(`devices = [0]`, sm_80, 40 GB) and 12 host compute threads, one run
each, on 2026-12-04; not held to a bar. `[eri]` at its defaults and
`[scf]` loosened as in the across-cards table above (gly10 stopped after
3 iterations, gly20 after 4). All of gly10's 3606 rows of B were
resident and 4100 of gly20's 7096. The pass's width is the J/K pass's in
both: the table is the pass before its second pass took a width of its
own ("The batch's width", which has both).

The same two on the RTX 3080 (sm_86, 10 GB) and 4 host compute threads,
one run each, on 2026-12-05, as above but for the card: the J/K width
held for every batch, by the binary of "The batch's width" built with
`EriManager::gradient`'s call of `cut` given `false`. Both SCFs stopped as
the A100's did, gly10 after 3 iterations and gly20 after 4. Under the
default device cap 1600 of gly10's rows of B were resident and 221 of
gly20's, so pass one streams on this card at both sizes.

| | gly10 | gly20 | gly10 | gly20 |
|---|---|---|---|---|
| Card | A100-PCIE-40GB | A100-PCIE-40GB | RTX 3080 | RTX 3080 |
| `eri` / SCF turn (`contract`) | 3.05 s / 0.24 s | 20.9 s / 2.73 s | 10.44 s / 3.14 s | 144.79 s / 49.63 s |
| `df_gradient` | 6.98 s | 40.30 s | 13.30 s | 163.97 s |
| `one_electron_gradient`, beside it | 2.87 s | 18.10 s | 4.05 s | 29.48 s |
| Width, rows a batch at most | 62 | 16 | 62 | 16 |
| Batches, pass one / pass two | 59 / 60 | 444 / 489 | 59 / 60 | 444 / 489 |
| Column chunks of the fit | 6 | 40 | 6 | 40 |
| `ssgeri3` launches (a batch) | 1356 (22.6) | 5016 (10.3) | 1356 (22.6) | 5016 (10.3) |

Each stage's time and its share of `df_gradient`:

| Stage | gly10, A100 | | gly20, A100 | | gly10, 3080 | | gly20, 3080 | |
|---|---|---|---|---|---|---|---|---|
| **`pass one`** | 0.392 s | 5.6 % | 7.229 s | 17.9 % | 2.854 s | 21.5 % | 45.818 s | 27.9 % |
| `rows`: B's rows up and the gather | 0.115 s | 1.6 % | 3.383 s | 8.4 % | 0.811 s | 6.1 % | 9.377 s | 5.7 % |
| `gemv`: u | 0.016 s | 0.2 % | 0.124 s | 0.3 % | 0.025 s | 0.2 % | 0.237 s | 0.1 % |
| `gemms`: X and A | 0.062 s | 0.9 % | 1.192 s | 3.0 % | 1.888 s | 14.2 % | 35.021 s | 21.4 % |
| `download`: A into the host's pairs | 0.198 s | 2.8 % | 2.522 s | 6.3 % | 0.128 s | 1.0 % | 1.179 s | 0.7 % |
| **`fit`** | 0.240 s | 3.4 % | 2.438 s | 6.0 % | 2.543 s | 19.1 % | 34.768 s | 21.2 % |
| `d`: u up and its trsm | 0.003 s | 0.0 % | 0.005 s | 0.0 % | 0.003 s | 0.0 % | 0.007 s | 0.0 % |
| `upload`, a column chunk | 0.071 s | 1.0 % | 0.524 s | 1.3 % | 0.094 s | 0.7 % | 0.759 s | 0.5 % |
| `trsm` | 0.059 s | 0.8 % | 0.808 s | 2.0 % | 0.848 s | 6.4 % | 12.107 s | 7.4 % |
| `product`: into Wᴷ | 0.035 s | 0.5 % | 0.527 s | 1.3 % | 1.494 s | 11.2 % | 21.119 s | 12.9 % |
| `download` | 0.071 s | 1.0 % | 0.573 s | 1.4 % | 0.104 s | 0.8 % | 0.776 s | 0.5 % |
| **`pass two`** | 6.323 s | 90.6 % | 30.551 s | 75.8 % | 7.879 s | 59.3 % | 83.313 s | 50.8 % |
| `rows`: c's rows up | 0.172 s | 2.5 % | 2.814 s | 7.0 % | 0.124 s | 0.9 % | 1.159 s | 0.7 % |
| `gamma`: the gemms that form Γ | 0.117 s | 1.7 % | 3.545 s | 8.8 % | 2.091 s | 15.7 % | 58.403 s | 35.6 % |
| `launches`: the cells and `ssgeri3` | 6.029 s | 86.4 % | 24.172 s | 60.0 % | 5.657 s | 42.5 % | 23.720 s | 14.5 % |
| of which `cells`, the host's write | 4.031 s | 57.8 % | 16.072 s | 39.9 % | 2.519 s | 18.9 % | 9.828 s | 6.0 % |
| of which the rest: uploads, kernel, waits | 1.998 s | 28.6 % | 8.100 s | 20.1 % | 3.137 s | 23.6 % | 13.892 s | 8.5 % |
| outside the three | 0.023 s | 0.3 % | 0.082 s | 0.2 % | 0.021 s | 0.2 % | 0.067 s | 0.0 % |

The syncs cost little here: gly10 unmeasured took 6.54 s, pass two 5.90 s
of it and `cells` 4.03 s again.

**The host bounds the pass on this card.** `cells` is the host writing
ten fields a sub-cell, every kept shell pair against every aux shell of
the batch, on the GPU's one thread: the same cells whatever the width,
cut into more sub-cells the more launches they are spread over ("The
batch's width"), and written again by every pass. With it, the host's copies between its
`n_aux × n_occ²` store and a batch's staging are most of pass one's
`download` and pass two's `rows` (2.3 s and 2.5 s at gly20, their time
less their waits). At gly20 that is about 21 s of the 40.3 s.

Under `nsys` (gly10 again, `sync_stages` off, one trace; pass two taken
as the first `ssgeri3` kernel's start to the last one's end, 5.93 s):
1356 `ssgeri3` launches of 0.11 to 4.95 ms each, median 1.07 ms, a
tenth under 0.50 ms and a tenth over 2.81 ms, 1.94 s together, which is
94.8 % of the GPU's kernel time in the pass; the gemms that form Γ are
0.09 s. The GPU ran a kernel for 34.5 % of the pass and waited for the
host's cells for the rest; its 1414 copies moved 4.41 GB in 0.24 s. So
`launches` less `cells` is the kernel, 1.94 s of its 2.0 s, and a launch
costs the host next to nothing beside its cells.

**The device bounds the pass on the RTX 3080.** Its FP64 is a small
fraction of the A100's, so the gemms and the kernel grow and the host's
work does not: at gly20 pass one's `gemms`, the fit's `trsm` and
`product` and pass two's `gamma` are 77.2 % of `df_gradient` (each of the
four about `naux nao² nocc` or `naux² nocc²` multiply-adds), and
`cells` is 6.0 %. Under `nsys` (gly10 at the landed width of "The
batch's width", 173 rows, `sync_stages` off, one trace; pass two taken as
above, 6.05 s): 510 `ssgeri3` launches of 0.55 to 19.56 ms each, median
5.92 ms, a tenth under 2.06 ms and a tenth over 14.98 ms, 3.84 s
together, which is 67.1 % of the GPU's kernel time in the pass; the
DGEMMs that form Γ are the rest, 1.88 s. The GPU ran a kernel for 94.5 %
of the pass, so the host's cells, 1.41 s of the synced run's pass two,
are written while the kernels before them run; its 530 copies moved
2.61 GB in 0.19 s.

What each follow-on can remove at most, read off the table as shares of
`df_gradient`:

| Lever | gly10, A100 | gly20, A100 | gly10, 3080 | gly20, 3080 | Read from |
|---|---|---|---|---|---|
| A wider batch (#2581) | 38.4 % | 53.8 % | 61.7 % | 72.7 % | `launches` less `cells`, with all of pass one and of pass two's `rows` and `gamma`: every row a batch's count can move. The bound counts the kernel's own work and the gemms' flops, which a width leaves unless fuller launches run the kernel faster: at gly10 the kernel is 27.8 % of the 38.4 %; `cells` and the fit are not in it. On the 3080 most of it is the gemms' flops: what the width took there is in "The batch's width", 10.8 % and 16.0 % |
| The fit over packed pairs (#2582) | 1.7 % | 3.0 % | 9.5 % | 10.6 % | half the `fit` but `d`; the product under emulation alone at most `product`, 0.5 % and 1.3 % on the A100, 11.2 % and 12.9 % on the 3080 |
| Cells screened by Γ (#2584) | 86.4 % | 60.0 % | 42.5 % | 14.5 % | `launches`, where a screened cell is neither written nor launched; 28.6 % and 20.1 % if the host still writes it, 23.6 % and 8.5 % on the 3080 |
| No pass one, from the MO store (#2583) | 5.6 % | 17.9 % | 21.5 % | 27.9 % | `pass one` |
| The cells off the critical path (#2606) | 57.8 % | 39.9 % | 18.9 % | 6.0 % | `cells`, which a synced run serializes with the kernel; what the cheaper write took is in "The cells' write". On the 3080 the unsynced trace has the GPU busy 94.5 % of pass two, so what a write off the critical path takes there is at most the GPU's idle in the pass, 0.33 s or 2.9 % of gly10's `df_gradient` at the landed width |

At the landed width ("The batch's width", after) the same reading on
the 3080 gives the fit over packed pairs 10.7 % and 12.6 %, cells
screened by Γ 36.3 % and 14.3 %, no pass one 24.1 % and 33.3 %, and
`cells` 11.9 % and 5.4 %.

**From the MO store, measured** (#2583). gly5 in cc-pVDZ / cc-pVDZ-JKFIT
(379 AOs, 1861 aux functions, 80 occupied orbitals), `[scf]` with `[hessian]` on the RTX 3080 (CUDA), the release binary, one run each, on
2026-12-05; `[eri]` at its defaults, `[scf]` loosened as above (stopped
after 3 iterations) and `[scf.response] tolerance = 1e-2`, which `df_gradient`
does not read; not held to a bar. With the store built (`[scf.response]
mo_store_product = true`) `df_gradient`'s `run` took 1.16 s, `fit` 0.09 s
and `pass two` 1.06 s, and its `timing.json` holds no `pass one`; with
the key false, the store not built and pass one run as before, 1.38 s:
`pass one` 0.19 s (every row of B resident, so its `download` of A is
most of it), `fit` 0.08 s and `pass two` 1.11 s. The fit's `upload` rose
from 4.0 to 8.6 ms, its columns gathered from the store's rows. The two
gradients' largest components agree to 3.5e-14. The dry plans' bytes are
`df_gradient`'s alike, 117.29 MiB of heap and the same scratch on the
device and pinned; the plan with the store holds `mo_store`'s 1.12 GiB
more heap, 1.78 GiB against 0.67 GiB, which the Hessian charges for its
products whether or not the gradient reads it.

## The batch's width

**Measured.** gly10 and gly20 as in "What the landed pass measures"
(`sync_stages = true`, the release binary, `devices = [0]`, 12 host
compute threads, `[eri]` at its defaults and `[scf]` loosened), on one
A100-PCIE-40GB, one run each, on 2026-12-05: one binary, its batches
held to the J/K width (before) and at their own (after). Not held to a
bar. The two gradients agree within 3.2e-12 hartree/bohr at gly10 and
4.6e-12 at gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | A100-PCIE-40GB | A100-PCIE-40GB | A100-PCIE-40GB | A100-PCIE-40GB |
| Rows of B resident | 3606 of 3606 | 3606 of 3606 | 4100 of 7096 | 4100 of 7096 |
| Width, pass one / pass two | 62 / 62 | 173 / 173 | 16 / 16 | 16 / 47 |
| Batches, pass one / pass two | 59 / 60 | 21 / 22 | 444 / 489 | 444 / 153 |
| `ssgeri3` launches | 1356 | 510 | 5016 | 3293 |
| **`df_gradient`** | 6.877 s | 4.211 s | 38.001 s | 29.506 s |
| **`pass one`** | 0.313 s | 0.279 s | 5.991 s | 6.097 s |
| `rows` | 0.064 s | 0.073 s | 2.922 s | 2.973 s |
| `gemv` | 0.016 s | 0.013 s | 0.122 s | 0.124 s |
| `gemms` | 0.062 s | 0.054 s | 1.190 s | 1.190 s |
| `download` | 0.170 s | 0.136 s | 1.748 s | 1.802 s |
| **`fit`** | 0.235 s | 0.234 s | 2.395 s | 2.493 s |
| **`pass two`** | 6.306 s | 3.675 s | 29.530 s | 20.834 s |
| `rows` | 0.157 s | 0.134 s | 2.052 s | 1.194 s |
| `gamma` | 0.116 s | 0.101 s | 3.532 s | 1.466 s |
| `launches` | 6.029 s | 3.436 s | 23.926 s | 18.157 s |
| of which `cells` | 4.054 s | 2.302 s | 15.857 s | 12.242 s |
| of which the rest | 1.975 s | 1.134 s | 8.069 s | 5.915 s |

- **Pass two is faster at its own width, and the width lands**: 41.7 %
  less at gly10 and 29.4 % at gly20, which is 38.8 % and 22.4 % of
  `df_gradient`.
- **Pass one over a resident share is faster at it too**, 0.313 s to
  0.279 s at gly10, and the width lands there; at gly20 pass one streams
  2996 rows, keeps the J/K width and is unchanged, as the fit is.
- **`cells` goes with the launches, not with the cells alone.** A
  launch's cells are cut toward the kernel's cell target whatever its
  work ([`gpu_layer.md`](../gpu_layer.md), "Deep contractions"), so the
  same cells over fewer launches are fewer sub-cells for the host to
  write and for the kernel to run: both parts of `launches` fell, read
  from the split's rule and the two rows, not counted. That is why
  gly10 lost a little more than "What the landed pass measures" bounded
  a wider batch at, 38.4 %, which left `cells` out.
- **What is left on the A100 is still the host's**: `cells` is 54.7 % of
  `df_gradient` at gly10 and 41.5 % at gly20 after it.

The same pair of binaries on the RTX 3080 (sm_86, 10 GB), 4 host compute
threads and otherwise as above, one run each, on 2026-12-05; not held to
a bar. gly10 was timed first (34 s and 35 s of wall clock a run), gly20
after (494 s and 515 s); gly20 fits the card, its B on the host. The two
gradients agree within 4.3e-12 hartree/bohr at gly10 and 5.4e-12 at
gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Rows of B resident | 1600 of 3606 | 1600 of 3606 | 221 of 7096 | 222 of 7096 |
| Width, pass one / pass two | 62 / 62 | 62 / 173 | 16 / 16 | 16 / 47 |
| Batches, pass one / pass two | 59 / 60 | 59 / 22 | 444 / 489 | 444 / 153 |
| `ssgeri3` launches | 1356 | 510 | 5016 | 3293 |
| **`df_gradient`** | 13.296 s | 11.864 s | 163.966 s | 137.931 s |
| **`pass one`** | 2.854 s | 2.857 s | 45.818 s | 45.903 s |
| `rows` | 0.811 s | 0.809 s | 9.377 s | 9.384 s |
| `gemv` | 0.025 s | 0.025 s | 0.237 s | 0.237 s |
| `gemms` | 1.888 s | 1.894 s | 35.021 s | 35.092 s |
| `download` | 0.128 s | 0.127 s | 1.179 s | 1.182 s |
| **`fit`** | 2.543 s | 2.542 s | 34.768 s | 34.805 s |
| **`pass two`** | 7.879 s | 6.447 s | 83.313 s | 57.142 s |
| `rows` | 0.124 s | 0.121 s | 1.159 s | 1.038 s |
| `gamma` | 2.091 s | 2.012 s | 58.403 s | 36.298 s |
| `launches` | 5.657 s | 4.306 s | 23.720 s | 19.775 s |
| of which `cells` | 2.519 s | 1.409 s | 9.828 s | 7.479 s |
| of which the rest | 3.137 s | 2.898 s | 13.892 s | 12.296 s |

- **Pass two is faster at its own width on the 3080 too**: 18.2 % less
  at gly10 and 31.4 % at gly20, 10.8 % and 16.0 % of `df_gradient`.
  Here the most of it is `gamma` at gly20, 22.1 s: the gemms that form Γ
  over 16 rows a batch run well under the card's FP64, and over 47 nearer
  it.
- **Pass one over a resident share is not reached on the 3080**: under
  the default device cap neither molecule's share is resident, so pass
  one streams, keeps the J/K width and is unchanged at both sizes, as the
  fit is.
- **So the width is the same rule on both cards**: a batch that streams
  no row of B takes the widest the buffer holds, and its scope was faster
  wherever it ran, on the A100 bound by the host and on the 3080 by the
  device. The width is no tuned constant but a bound from the sizes and
  the buffer, so nothing is chosen per card.

## The fit over packed pairs

**Measured.** gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT on the RTX
3080 (sm_86, 10 GB), `[scf]` with `[gradient]` with `sync_stages =
true`, the release binary on `devices = [0]` and 4 host compute
threads, `[eri]` at its defaults and `[scf]` loosened as in the
across-cards table (gly10 stopped after 3 iterations, gly20 after 4),
one run each, on 2026-12-05; not held to a bar. Before is the 3080's
"after" columns of "The batch's width", whose fit is the code this
replaced; after is the packed fit, native and with
`fp64_emulation_bits = 53`. The emulated run's gradient is within
7.7e-13 hartree/bohr of the native one's at gly10 and 1.8e-12 at gly20,
its SCF's syrks emulated too.

| | gly10, before | gly10, after | gly10, emulated | gly20, before | gly20, after | gly20, emulated |
|---|---|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Column chunks of the fit | 6 | 4 | 4 | 40 | 21 | 21 |
| **`df_gradient`** | 11.864 s | 11.231 s | 10.275 s | 137.931 s | 116.387 s | 112.783 s |
| `pass one` | 2.857 s | 3.126 s | 2.936 s | 45.903 s | 46.090 s | 46.062 s |
| **`fit`** | 2.542 s | 1.072 s | 0.680 s | 34.805 s | 12.979 s | 8.575 s |
| `d` | 0.003 s | 0.005 s | 0.005 s | 0.007 s | 0.007 s | 0.007 s |
| `upload`, a column chunk | 0.094 s | 0.065 s | 0.053 s | 0.759 s | 0.400 s | 0.399 s |
| `trsm` | 0.848 s | 0.456 s | 0.456 s | 12.107 s | 6.320 s | 6.547 s |
| `product`: into Wᴷ | 1.494 s | 0.460 s | 0.096 s | 21.119 s | 5.687 s | 1.071 s |
| `download` | 0.104 s | 0.086 s | 0.069 s | 0.776 s | 0.564 s | 0.551 s |
| `pass two` | 6.447 s | 7.011 s | 6.641 s | 57.142 s | 57.246 s | 58.074 s |

The before columns' fit stages are those of "What the landed pass
measures" on the same card, the same fit at the J/K width (2.543 s and
34.768 s together).

- **The fit is 2.4× and 2.7× faster**: 2.542 s to 1.072 s at gly10 and
  34.805 s to 12.979 s at gly20, 12.4 % and 15.8 % of before's
  `df_gradient`. The trsm halves with the columns (1.9×), and the
  product, half the columns by a syrk that forms one triangle, falls
  3.2× and 3.7× against the 4× of its multiply-adds. The chunks fall
  with the columns, 6 to 4 and 40 to 21, a factor's diagonal pairs a
  chunk of their own.
- **Emulated, the product falls 4.8× and 5.3× again**, to 0.096 s and
  1.071 s, and the fit to 0.680 s and 8.575 s, a further 3.3 % and
  3.2 % of before's `df_gradient`; the trsm is unchanged, which no
  emulation reaches. It stays off by default, as the switch is: its
  accuracy at 53 bits is held by `fb-core-gpu`'s
  `fp64_emulation_reaches_an_f64_syrk_alone` and, for the fit's product,
  on water by `integrals/gpu/tests/device/df_gradient_device.rs`'s
  `the_packed_fit_is_the_sum_over_every_column`, not by a bar at these
  sizes, and HIP has none.
- **The passes do not move**: pass one and pass two are the code they
  were, within a run's spread of the before columns (the 0.27 s of
  gly10's pass one is that, one run each).

## The cells' write

**Measured.** gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT on the RTX
3080 (sm_86, 10 GB), `[scf]` with `[gradient]` with `sync_stages =
true`, the release binary on `devices = [0]` and 4 host compute
threads, `[eri]` at its defaults and `[scf]` loosened as in the
across-cards table (gly10 stopped after 3 iterations, gly20 after 4),
one run each, on 2026-12-05; not held to a bar. Before is main with
"The fit over packed pairs" and #2583 in it, after the same with the
write above, each its own binary, gly10 timed first. The two gradients
agree within 1.5e-12 hartree/bohr at gly10 and 1.75e-12 at gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Rows of B resident | 1585 of 3606 | 1591 of 3606 | 227 of 7096 | 226 of 7096 |
| Batches, pass two / `ssgeri3` launches | 22 / 510 | 22 / 510 | 153 / 3293 | 153 / 3293 |
| **`df_gradient`** | 11.515 s | 10.389 s | 119.155 s | 114.379 s |
| `pass one` | 3.182 s | 3.119 s | 46.959 s | 47.207 s |
| `fit` | 1.097 s | 1.068 s | 13.230 s | 13.150 s |
| **`pass two`** | 7.209 s | 6.175 s | 58.896 s | 53.946 s |
| `rows` | 0.171 s | 0.169 s | 1.081 s | 1.141 s |
| `gamma` | 2.225 s | 1.968 s | 37.444 s | 34.910 s |
| `launches` | 4.805 s | 4.030 s | 20.339 s | 17.863 s |
| of which `cells` | 1.840 s | 0.412 s | 7.872 s | 2.345 s |
| of which the rest | 2.965 s | 3.618 s | 12.467 s | 15.518 s |

- **The write is 4.5× and 3.4× cheaper**: `cells` 1.840 s to 0.412 s at
  gly10 and 7.872 s to 2.345 s at gly20, over the same 510 and 3293
  launches.
- **Pass two is faster, and the write lands**: 14.3 % less at gly10 and
  8.4 % at gly20, 9.0 % and 4.2 % of before's `df_gradient`. On this
  card the kernels run behind the host's write, so `launches` falls by
  about half of what `cells` does (0.78 s of 1.43 s, 2.48 s of 5.53 s):
  the rest of the write was already hidden, and the GPU now waits
  instead on the kernel. `gamma`'s drop is a run's spread, the same
  gemms; `one_electron_gradient` shares the host beside the pass.
- **On the A100 it is more, by analysis**: there `cells` was
  2.302 s of gly10's 3.675 s pass two at its own width and 12.242 s of
  gly20's 20.834 s ("The batch's width"), and at the J/K width the GPU
  waited on the host for two thirds of the pass; at 3.4 to 4.5× cheaper,
  with the write as much on the path as it was, pass two would fall by
  about 1.8 s and 8.6 s, the write from over half of it to under a
  third. Not measured on that card here.

## The screen

The count was made from one run's Γ, downloaded batch by batch for it
and not kept: gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT as in "The fit
over packed pairs" (the release binary on the RTX 3080, 4 host compute
threads, `[eri]` at its defaults, `[scf]` loosened, gly10 stopped after 3
iterations and gly20 after 4), one run each, on 2026-12-05. At gly10 each class's dropped share of its
cells' work (bra records times aux records, as `split.rs` cuts them) is
weighted by that class's `ssgeri3` time in the trace of "What the landed
pass measures" at the landed width, 3.83 s over 24 classes; pass two is
the same code. At gly20, which has no trace at that width, the work
alone weighs them.

The share of `ssgeri3`'s time in the cells each estimate puts under a
threshold:

| Threshold | gly10, exact | gly10, host bounds | gly20, exact | gly20, host bounds |
|---|---|---|---|---|
| 1e-14 | 11.6 % | 1.7 % | 13.3 % | 0.8 % |
| 1e-13 | 15.9 % | 4.3 % | 18.4 % | 3.2 % |
| **1e-12**, the default | **20.9 %** | **8.3 %** | **23.5 %** | **7.4 %** |
| 1e-11 | 26.1 % | 12.4 % | 28.9 % | 12.2 % |
| 1e-10 | 31.2 % | 17.7 % | 34.9 % | 17.5 % |

gly10 has 29.4 million cells (23078 kept pairs, 3606 aux rows) and gly20
120.6 million (48203, 7096).
