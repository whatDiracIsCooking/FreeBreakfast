# `mp2_response`: DF-MP2's first-order response phase over a held T̃

Issue #7861. The response phase of `mp2_hessian_amplitudes`
(`fb_mp2::ResponsePhase`) forms every row of the zeroth-order amplitudes t
again in each of its tasks. This prototype (`src/bin/mp2_response/`) forms
them once a run, and walks pairs of occupied blocks so that a row of them
serves every perturbation.

**Every number measured here is the RX 9060 XT's** (gfx1200, HIP), today's
included. None belongs in a table with the RTX 3080's seconds of the other
pages.

- **At gly3** the walk by pairs takes 0.64 of today's flops and 0.80 of its
  seconds: 131.7 s becomes 105.4 s over the 12 batches, in less device memory.
- **At gly5** the phase is predicted at 0.21 of today's seconds within the
  default 2 GiB grant, and at 0.59 within 4 GiB.
- **What carries to a large card is the pair symmetry**, not the held
  amplitudes. With 64 GiB today's phase already forms t only 4 to 10 times,
  1 to 2 % of its flops. The walk by pairs still takes 0.70 of the flops there.

## Does the phase use the amplitudes' symmetry today?

Only in the densities, whose Gram form rests on it. Every ordered pair (i, j)
of `(ia|jb)^x` and of the Fock terms is formed.

The issue takes the gradient's density phase to use it since #2664. It does
not: 6c72e1f53 closed #2664 by keeping the walk over every block
(`docs/mp2_gradient.md`, "The decisions").

## The walk by pairs

With T̃ = 2 t − tᵀ and everything else tilded the same way, let

```text
M_ij^ab = tilde[Σ_Q B̃^x_Q,ia B_Q,jb] + Σ_c F_ac T̃_ij^cb − Σ_k T̃_ik^ab F_kj
T̃^x_ij^ab = (M_ij^ab + M_ji^ba) / Δ
```

- F̃^x is symmetric, so the Fock terms act on T̃ itself. T̃ is never
  rewritten, and the phase needs no t.
- M_ij reads row i of T̃ alone. Today's `Σ_k F_ik t_kj` reads every row, which
  is why each task forms them all.
- A pair of blocks I ≥ J forms M_IJ and M_JI, adds them by two permutes,
  divides, and takes both blocks' Γ^x and densities from the two halves.
- Each density's second product is the transpose of its first, so one is
  formed and the host adds the transpose. This needs no pairs: it is a change
  to today's `densities` alone.

Flops a perturbation, in GFLOP:

| | `(ia\|jb)^x` | Fock | Γ^x | Densities | In all | Every row of t, once |
|---|---|---|---|---|---|---|
| Formula, today | 4 q o² v² | 4 o² v² (o + v) | 4 q o² v² | 4 o² v² (o + v) | | 2 q o² v² |
| By pairs | half | half | the same | half | | the same |
| gly3, today | 222.7 | 42.9 | 222.7 | 42.9 | 531.2 | 111.4 |
| gly3, by pairs | 111.4 | 21.4 | 222.7 | 21.4 | 376.9 | 111.4 |
| gly5, today | 2316.6 | 445.6 | 2316.6 | 445.6 | 5524.5 | 1158.3 |
| gly5, by pairs | 1158.3 | 222.8 | 2316.6 | 222.8 | 3920.6 | 1158.3 |

## How often t is formed, by grant

Counts over the whole run: `3 n_atom` coordinates and the field's three
components, today's batches and blocks from `fb_mp2::hessian::Sizing`
(`--counts`, no card). By pairs, T̃ is formed once.

| Molecule | `[mp2] mem_per_gpu` | Today's batch and phase | Times every row is formed | TFLOP forming t | TFLOP, today | TFLOP, by pairs | Ratio |
|---|---|---|---|---|---|---|---|
| gly3 | 2 GiB | 2 atoms; blocks of 14, 6 a pass | 38 | 4.2 | 44.1 | 28.4 | 0.64 |
| gly3 | 4 GiB | 3 atoms; 23, 9 | 18 | 2.0 | 41.8 | 28.4 | 0.68 |
| gly3 | 16 GiB | 15 atoms; 20, 45 | 6 | 0.7 | 40.5 | 28.4 | 0.70 |
| gly3 | 64 GiB | 24 atoms; 32, 72 | 4 | 0.4 | 40.3 | 28.4 | 0.70 |
| gly5 | 2 GiB | 2 atoms, streamed; 1, 6 | 1151 | 1333.2 | 1979.6 | 459.9 | 0.23 |
| gly5 | 4 GiB | 1 atom; 10, 3 | 234 | 271.0 | 917.4 | 459.9 | 0.50 |
| gly5 | 16 GiB | 4 atoms; 16, 12 | 40 | 46.3 | 692.7 | 459.9 | 0.66 |
| gly5 | 64 GiB | 15 atoms; 20, 45 | 10 | 11.6 | 658.0 | 459.9 | 0.70 |

## Device and host bytes

At blocks of w orbitals and k perturbations a pass, in doubles:

| Array | Doubles | gly3 | gly5 |
|---|---|---|---|
| T̃ whole, on the card or pinned on the host | o² v² | 365 MiB | 2.32 GiB |
| T̃'s rows on the card, where the host holds it | 2 w o v² | | |
| B | q o v | 61 MiB | 250 MiB |
| B̃^x and Γ^x | 2 k q o v | 123 k MiB | 501 k MiB |
| A pair's two halves, and w tiles more for the divisor's launches | (2 w² + w) v² | 108 MiB at w = 14 | 205 MiB at w = 12 |

k does not change the flops once T̃ is held, so k = 1 is enough on the card.
From the host, k divides T̃'s uploads, `o² v² (blocks + 1) / 2` doubles a pass.

## Measured

One run at 91a6089fb (e0c41140e after the rebase, the same code) under the
card's lock, all in one process. The inputs are seeded with the true shapes
and symmetries. No MP2 was converged: the phase's work does not depend on the
values, and today's 12 batches at these inputs, 131.7 s, are the real run's
130.1 s within 1.3 %.

gly3, one batch of 2 atoms, six perturbations, today's blocks and pass being
the default plan's. Error is the largest of Γ^x's, P^x_ij's and P^x_ab's
against today's, each relative to its largest element; the bar is 1e-12.
"Host" is the pinned ends and a pinned T̃. Seconds leave out T̃'s one
formation, 0.30 s on the card and 0.37 s through to the host.

| Variant | Device scratch, MiB | Host, MiB | Rows of t formed | TFLOP | Bytes up; down | Seconds | Error |
|---|---|---|---|---|---|---|---|
| today, blocks of 14, 6 a pass | 1678.0 | 164.3 | 111 | 3.521 | not counted | 10.978 | — |
| (a) today's walk, T̃ from the host | 1907.0 | 411.7 | 37, once a run | 3.187 | 1.54 GB; 0.39 GB | 10.135 | 1.7e-15 |
| (a), one product a density | 1907.0 | 411.7 | 37, once a run | 3.058 | 1.54 GB; 0.39 GB | 9.037 | 1.9e-15 |
| By pairs, T̃ on the card, 6 a pass | 1275.0 | 46.5 | 37, once a run | 2.262 | 0.39 GB; 0.39 GB | 8.758 | 1.7e-15 |
| By pairs, T̃ on the card, 1 a pass | 659.7 | 46.5 | 37, once a run | 2.262 | 0.39 GB; 0.39 GB | 8.844 | 1.7e-15 |
| By pairs, T̃ from the host, 6 a pass | 1186.1 | 411.7 | 37, once a run | 2.262 | 1.20 GB; 0.39 GB | 8.879 | 1.7e-15 |
| By pairs, T̃ from the host, blocks of 5, 2 a pass | 422.6 | 381.8 | 37, once a run | 2.262 | 5.88 GB; 0.39 GB | 13.976 | 2.3e-15 |

The prototype's (a) keeps its Γ^x whole on the card, which is why it takes
more than today's. Blocks of 3 (ragged), of 1 and of every orbital, held and
streamed, at 41 aux, 7 occupied and 35 virtual orbitals are the same run's
check: the largest error was 1.0e-15.

Over gly3's 12 batches of coordinates, scaled by count and not run. (b) is the
walk by pairs with T̃ formed again each batch, the sum of two measured times:

| | Times every row is formed | Seconds | Of today's |
|---|---|---|---|
| Today | 36 | 12 × 10.978 = 131.7 | 1 |
| (a) kept on the host, today's walk | 1 | 12 × 10.135 + 0.37 = 122.0 | 0.93 |
| (a), one product a density | 1 | 12 × 9.037 + 0.37 = 108.8 | 0.83 |
| (b) one row for every perturbation of a batch | 12 | 12 × (8.758 + 0.297) = 108.7 | 0.83 |
| (a) and (b), T̃ on the card | 1 | 12 × 8.758 + 0.30 = 105.4 | 0.80 |
| (a) and (b), T̃ from the host | 1 | 12 × 8.879 + 0.37 = 106.9 | 0.81 |

The recorded Hessian took 284.4 s on this card, so the phase would take about
26 s off it, 9 %.

### Why 0.80 of the seconds for 0.64 of the flops

P_ij's gemm. `--split` times each stage with a sync after it (one run each,
off the table, just before that commit, of the same gemms and launches):

| Stage, gly3, one batch | By pairs, s | GFLOP/s | Today's walk, (a), s |
|---|---|---|---|
| `(ia\|jb)^x` | 1.742 | 384 | |
| Fock | 0.436 | 295 | |
| Γ^x | 3.506 | 381 | |
| P_ij | 2.349 | 9 | 1.513 |
| P_ab | 0.398 | 270 | 0.764 |
| The launches: tilde, two permutes, Δ | 0.120 | | |

Its inner length is v² = 34,969 against an output of 37 × 14, and this card's
library runs that shape at about 3.5 ms a call whatever the output's width.
Narrower blocks make more such calls: at 3.5 ms each they would be 3.9 of the
5.2 s that blocks of 5 cost over blocks of 14. Without P_ij's stage in either,
today's taken as (a)'s, the walk by pairs is about 0.68 of today's seconds, near
its flops.

## gly5, predicted

One task of today's and one pass of one perturbation by pairs were timed at
gly5's sizes (q 1861, o 59, v 299), in the same run. Their results were not
compared with each other. Each pair fits one grant, a batch's `B̃^x` slab
counted.

| Grant | Variant | Device scratch, MiB | Host, MiB | TFLOP timed | Bytes up, timed | Seconds timed |
|---|---|---|---|---|---|---|
| 2 GiB | today, one task: blocks of 1, 6 a pass | 415.4 | 34.0 | 1.720 | not counted | 9.415 |
| 2 GiB | by pairs, T̃ from the host, blocks of 5, one pass | 1196.3 | 2416.8 | 3.921 | 16.7 GB | 19.692 |
| 4 GiB | today, one task: blocks of 10, 3 a pass | 3145.6 | 171.9 | 3.967 | not counted | 11.329 |
| 4 GiB | by pairs, T̃ on the card, blocks of 12, one pass | 3333.2 | 101.9 | 3.921 | 0.26 GB | 13.259 |

Over 114 coordinates and the field's three, the field's tasks taken at a
coordinate task's seconds:

| Grant | Today | By pairs | Ratio, seconds | Ratio, flops |
|---|---|---|---|---|
| 2 GiB | (1121 + 30) × 9.415 = 10,837 s | 117 × 19.692 + 3.7 = 2,308 s | 0.21 | 0.23 |
| 4 GiB | (228 + 6) × 11.329 = 2,651 s | 117 × 13.259 + 3.0 = 1,554 s | 0.59 | 0.50 |

The ratios are what carries. The grant alone, 2 to 4 GiB with no code changed,
is predicted to take today's phase to a quarter.

## What carries to a card with fp64 at 1/2

- **Carries, fewer flops**: the pair symmetry, 0.70 of today's flops at any
  grant large enough to form t a few times; one product a density, 4 % of
  today's flops at gly3; T̃ formed once, which is worth much only where the
  grant is small for the molecule (gly5 at 2 or 4 GiB).
- **Carries, fewer bytes**: k = 1 with T̃ on the card. gly5 runs in 3.3 GiB, and
  an 80 GB card or a GH200 holds T̃ until o v is about 90,000, 60 GiB (gly5's
  is 17,641).
- **Does not carry**: the widths 14, 12 and 5, and P_ij's 9 GFLOP/s, which are
  this card's and its library's. The 0.80 in seconds holds here alone.
- **T̃ from the host is for small cards.** An estimate, not a measurement: gly5's
  pass at blocks of 5 moves 16.7 GB, 0.7 s at PCIe's 25 GB/s, where 3.9 TFLOP
  take about 0.3 s at 15 TFLOP/s. There T̃ belongs on the card. Over a GH200's
  link at 400 GB/s it is 0.04 s.

## For the port

- `ResponsePhase` holds T̃ for the whole step: nothing else in it writes the
  phase's scratch, so one formation serves every batch and the field. The batch
  is then no longer chosen by the phase's tasks.
- The tasks to deal over several GPUs become perturbations, each GPU forming
  its own T̃. A perturbation is one GPU's, so its result would not depend on the
  GPU count.
- `fb_mp2_combine_tiles` takes one array of occupied energies at the tiles'
  stride, so the divisor is a launch an orbital here and wants w more tiles.
  Two energy pointers would make it one launch.
- One product a density is a change of a few lines to today's `densities`, with
  no new memory. It is the first thing to port: 1.1 of 10.1 s a batch here.

## Running it

Nothing is copied from a workspace crate: every kernel is called through
`fb_mp2`'s and `fb_recipes`' public functions. CUDA was not run.

```bash
export FB_RUST_BUILD_DIR=$PWD/build-hip
(cd experimental/hessian_levers && cargo build --locked --release --bin mp2_response)
bash -c '. devtools/lib.sh && with_gpu_card hip \
  experimental/hessian_levers/target/release/mp2_response [--gly5 | --split]'
experimental/hessian_levers/target/release/mp2_response --counts   # no card
```
