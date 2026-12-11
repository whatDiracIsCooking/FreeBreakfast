# Rust rebuild: the DF-MP2 energy

This page is the design of record for `[mp2]`, the
closed-shell DF-MP2 correlation energy at a converged DF-RHF: its
equations and two phases, the steps, the config, what it holds and the
bars its tests hold it to. It keeps what spans the pieces; each piece's
spec is its own rustdoc page. Each rule it states has a row in
[`rules/mp2.md`](rules/mp2.md), "The DF-MP2 energy", naming its check.
Its analytic gradient, `[mp2]` with `[gradient]`, is designed in
[`mp2_gradient.md`](mp2_gradient.md).

## The energy

With B the SCF's fitted tensor, `B = L⁻¹ (P|mn)`
([`programming_model.md`](programming_model.md), "The EriManager"), in
the block of the active occupied orbitals i, j and the virtuals a, b,

```text
B_Q,ia = (C_occᵀ B_Q C_vir)_ia          (ia|jb) = Σ_Q B_Q,ia B_Q,jb
E_os = Σ_ij Σ_ab (ia|jb)² / Δ           Δ = ε_i + ε_j − ε_a − ε_b
E_ss = Σ_ij Σ_ab (ia|jb) [(ia|jb) − (ib|ja)] / Δ
E_corr = E_os + E_ss                    E = E_scf + E_corr
```

in hartree. The report also prints Grimme's spin-component-scaled
energy, `6/5 E_os + 1/3 E_ss`, and the number of frozen orbitals.

**Every correlated method uses the ERI of the preceding SCF.** There is
no MP2 fitting set: the steps read the `eri` step's manager, so the aux
set is the run's `[eri] aux_basis` and PySCF's `mp.dfmp2.DFMP2` over the
SCF's own fit is the reference computing the same approximation. A
fitting set of its own would be a second three-center build, which
nothing here offers.

## The two phases

- **The transform.** `EriManager::transform` carries every aux row of B
  into the two blocks of orbital columns, the active occupied ones on
  the left (the smaller block) and the virtual ones on the right, and
  leaves `B_ia` in a host slab, element `(Q, a, i)` at
  `Q + n_aux (a + n_vir i)`: each occupied orbital's `n_aux × n_vir`
  matrix is one contiguous run, so a block of occupied orbitals is one
  slice. It walks B as a J/K pass does, on every GPU, the resident rows
  where they lie and the rest streamed, an aux batch at a time.
- **The pair phase.** `fb-mp2`'s `PairPhase` walks the block pairs
  `I ≥ J` of the active occupied orbitals. One gemm an off-diagonal
  block pair, `V = B_Iᵀ B_J`, gives every `(ia|jb)` of it; a diagonal
  block pair is a gemm an orbital `j`, the block's `i ≥ j` against it,
  so no tile above the diagonal is computed ("Measured" has why). One
  kernel launch a block pair reduces V to its pair energies, which stay
  on the device. Nothing comes down until a GPU's one read of its pair
  energies, `n_occ × n_occ × 2`, after its last enqueue; the host adds
  them in one fixed order, an off-diagonal pair counted twice.

**Over several GPUs the block pairs are dealt, and nothing crosses
between GPUs.** A block pair is an independent task: block pair `p` of
the walk's order (I ascending, J ascending within it) is GPU `p mod n`'s
of the run's `n` (`PairPhase::run_share`), with no balancing by card
speed. Each GPU runs its share on its own thread of the step's fan-out
with its own V, its own `B_ia` whole or two blocks of it from the host
slab, and its own `n_occ × n_occ × 2` pair-energy buffer. One phase
serves them all: it is cut from `[mp2] mem_per_gpu`, the one limit every
GPU is granted, so the block is the narrowest any GPU's grant allows and
the block pairs are the same on every GPU. Each buffer comes down from
its GPU; the host takes every pair's energy from the GPU that ran its
block pair into one buffer laid out by pair (`PairPhase::gather`) and
adds that in the one fixed order, by pair index and not by GPU, so the
sum's order depends neither on the GPU count nor on which GPU ran a
pair. There is no collective and no communicator. A GPU the deal leaves
no block pair, on a run of more GPUs than block pairs, enqueues nothing.

## Steps

Two steps of `fb-steps` after the SCF, one to a file under
`steps/src/steps/mp2/`, `pairs.rs` and `energy.rs`:

- **`mp2_pairs`**: the manager's transform at the converged C, under the
  manager's lock and every GPU's. Its `Output` holds `B_ia`, a heap slab
  charged to the budget, and the aux batch the transform ran at. It has
  no scratch of its own: the transform's batches are tenants of the ERI
  buffer, which the `eri` step makes at `EriManager::transform_least`
  when the plan holds the MP2.
- **`mp2`**: the pair phase on every GPU, under every GPU's lock, with
  one ring stream a GPU for the uploads of `B_ia`'s blocks. Its `Output` holds the pair
  energies, E_os, E_ss, the SCF's energy and so E_corr and the total;
  its report prints them with the SCS energy and the frozen count.

`[mp2]` with `[gradient]` and `[mp2]` with `[hessian]` plan `mp2_pairs` and
`mp2` too, and `mp2` reads their `mp2_density` optionally: that step
takes the same pair energies from its own rows of `(ia|jb)` and sums
them in the same order, held to `mp2`'s at the placements' bar below,
and `mp2` copies them from it in place of a walk of its own, then
reports and writes the energy as here ([`mp2_gradient.md`](mp2_gradient.md),
"Steps").

The step makes one host wait of its own a GPU, on that GPU's thread:
the read of its pair energies after its last enqueue, beside the pair
phase's ring, which waits on its one staging buffer's copy before it
rewrites it
([`gpu_layer.md`](gpu_layer.md), "The runtime").

## Config

`[mp2]` is the chain to the SCF, then the two steps; with
`[scf.stability]`, the SCF's stability check too. The optional `[mp2]` table:

| Key | Default | Meaning |
|---|---|---|
| `frozen_core` | `true` | `true` freezes the chemical core counted from the elements (`fb_basis::molecule::atom::core_orbital_count`, PySCF's `chemcore`: none for H to Be, one orbital for B to Mg, five for Al to Zn); `false` is the all-electron calculation; an integer N freezes the lowest N occupied orbitals |
| `mem_per_gpu` | the larger of 2 GiB and the pair phase's least | Bytes of each GPU the pair phase is cut within: the step limit that picks the regime and the occupied block's width, the same on every GPU |
| `load`, `write` | `false`, `true` | As every step's ([`step_files.md`](step_files.md), "Config"); `[mp2_pairs]` holds the pair of them alone, its `write` false by default |

`true` and `false` are nothing but their counts: the table resolves the
key to a number of orbitals once (`Mp2Table::frozen`), and every step
reads that number.

Setup refuses, each before anything is allocated:

- **A multiplicity above 1**, `Unsupported` at `[molecule]`'s spin line,
  as the gradient refuses it: the energy is closed-shell.
- **`[eri] mode = "conventional"`**, `Unsupported` naming that key: the
  steps read the fitted ERI.
- **A frozen count at or past the occupied orbitals**, `InvalidConfig`
  naming `[mp2] frozen_core`, and a basis with no virtual orbital.
- **A `[mp2] mem_per_gpu` under the pair phase's least**
  (`PairPhase::least_bytes`), `InvalidConfig` naming the bytes.
- **An unknown `[mp2]` key**, an `aux_basis` among them, as parsing
  refuses one.

**`[scf]` keeps its defaults.** The MP2 energy is not stationary in the
orbitals, so its error is first order in theirs; a run that wants a
tight E_corr sets `[scf] energy_tolerance` and `commutator_tolerance`,
as `examples/mp2.toml` and the reference cases do.

## What it holds

- **`B_ia` on the host heap**, `n_aux × n_occ × n_vir` doubles, charged
  whole by `mp2_pairs`. A `B_ia` past the host cap is refused in that
  step's `mem_budget`, `Unsupported` naming its bytes and the cap's, so
  `--budget-only` says so before the SCF. There is no disk-backed slab.
- **The transform's batches in the ERI buffer.** The batch is the widest
  the buffer holds beside the two blocks; a set `[eri] mem_per_gpu`
  under the transform's least at one aux row is refused when `mp2_pairs`
  is budgeted (`EriManager::transform_fits`), `Unsupported` naming the
  key.
- **The pair phase's device scratch on every GPU**, the same bytes on
  each, declared from `fb-mp2`'s own functions at what the phase takes
  within `[mp2] mem_per_gpu`, in one of two regimes:
  - **resident**, when `B_ia` fits whole beside one orbital's V: `B_ia`
    goes up once, a block ahead of the first row of block pairs that
    reads it, each block is a slice of it, and the block is the
    widest whose V, `(width n_vir)²` doubles, fits beside it, up to 32
    orbitals (`PairPhase::RESIDENT_WIDTH`; "The block's width"), so a
    grant past `B_ia` and that V is left unused;
  - **streamed** otherwise: two blocks of `B_ia` and their V, block I
    uploaded once a row of block pairs and block J once a block pair, at
    the widest block that fits.

  Beside it, the active orbital energies and the pair energies, and
  pinned, one block of `B_ia` and their host ends.
- **The SCF's resident rows of B stay held for the calculation.**
  Nothing is released after the transform: the `eri` step's rows take
  what each GPU's device cap leaves once every step is budgeted, the MP2
  step's declared bytes among them
  ([`memory.md`](memory.md), "The budget").

## What a run writes

`mp2` writes at its end, by default, `mp2.json`: `energy`, `scf_energy`,
`correlation_energy`, `opposite_spin_energy`, `same_spin_energy`,
`scs_correlation_energy`, `scs_energy`, `frozen_orbitals`,
`active_occupied_orbitals`, `virtual_orbitals`, `block_width` and
`resident`; and `pair_energies.npy`, `n_occ × n_occ × 2` over the active
occupied orbitals, each spin part symmetric and summing to its energy.
Under the gradient's and the Hessian's calculations `mp2_density` writes
the two, as `mp2` would, under `[mp2] write`.
`mp2_pairs`' files, `b_occupied_virtual.npy` and `mp2_pairs.json`, are
off by default ([`step_files.md`](step_files.md), "Files").
`steps/tests/device/examples.rs` runs `examples/mp2.toml` and finds E_os + E_ss
equal to E_corr in `mp2.json`.

## The bars

Fixed by analysis, each met in one run
([`testing.md`](testing.md), "Acceptance criteria: one run, a bar from
analysis").

- **Against PySCF's `DFMP2` over the same fit, 1e-9 Eh** on E_os, E_ss
  and E_corr, on five cases (`mp2/gpu/tests/data/mp2.json`, written by
  `mp2_reference.py` beside it over the tree's own basis documents):
  water in cc-pVDZ with every electron and with its core frozen, the
  ammonium cation, carbon monoxide in cc-pVTZ, whose f shells are
  reached, with both cores frozen, and water in the core-valence
  cc-pCVDZ over cc-pCVDZ-acCD-6-6 with every electron, the calculation
  the set's tight functions are for. The SCF is converged to 1e-12 Eh and
  a commutator of 1e-10, which puts the orbital error, and so the
  first-order MP2 error, near 1e-10 Eh; the bar is ten times that. Each
  case runs `fb-mp2`'s transform and pair phase at its committed orbitals,
  copied from its fb-steps run directory ([`testing.md`](testing.md),
  "The steps' tests"); E_scf is the SCF's number, which the run
  directories' guards hold.
- **Between placements, 1e-11 Eh** on water, each against the widest
  one-GPU run: transform batches of a few aux rows; pair blocks of two
  occupied orbitals, with `B_ia` resident and streamed; the SCF's rows
  of B resident, half resident and streamed. A placement only
  reassociates sums, and the bar sits above the worst-case rounding of
  the pair sum, `o² v² ε |E_corr|`, about 4e-13 Eh on water. It is not a
  bitwise check.
- **Between GPU counts, 1e-11 Eh** on water's E_os, E_ss and every pair
  energy, the pair phase dealt over two GPUs against the one-GPU run at
  the same `[mp2] mem_per_gpu`: one block pair, which leaves the second
  GPU no share, and pair blocks of two with `B_ia` resident and
  streamed; on two logical GPUs of one card (tier 4) and on two devices
  (tier 5). The deal changes nothing in a block pair and the host's sum
  runs by pair index, so the total is independent of the deal by
  construction; the transform's `B_ia`, whose rows part across the GPUs,
  differs at rounding, under the same worst case of the pair sum. It is
  not a bitwise check.

## Measured

gly5 and gly10 (`tests/data/`) in cc-pVDZ over cc-pVDZ-JKFIT with the 1s
cores frozen (`frozen_core = true`: 21 and 41 orbitals), B unscreened
(`[eri] schwarz_threshold = 0.0`), the SCF converged to 1e-12 Eh and a
commutator of 1e-10; release builds, one run each, the card to itself.
gly5 correlates 59 occupied orbitals with 299 virtuals over 1861 aux
functions, gly10 114 with 579 over 3606. The timings are recorded, with
the card and the build, and held to no bar.

The prototype is the one-GPU study the steps were built from,
`experimental/mp2`, deleted once these rows were taken. It ran outside
the step layer: an `fb-steps` DF-RHF whose `[eri] mem_per_gpu` it set to
the least, so that B stayed whole on the host; a transform that
scattered each aux batch into a host B_ia on rayon; and a pair phase
that brought every V down and reduced it on the host behind the next
gemm.

| Molecule | Code | Card | DF-RHF | transform | pair phase | MP2 total |
|---|---|---|---|---|---|---|
| gly5 | prototype | RTX 3080 | 11.5 s | 0.86 s | 2.2 s | 3.4 s |
| gly5 | prototype | A100 | 10.2 s | 1.17 s | 0.97 s | 2.8 s |
| gly5 | `[mp2]` | A100 | 3.2 s | 0.07 s | 0.10 s | 0.17 s |
| gly5 | `[mp2]` | 2 × A100 | 5.2 s | 0.05 s | 0.10 s | 0.15 s |
| gly10 | prototype | RTX 3080 | 94.6 s | 4.4 s | 41.4 s | 46.5 s |
| gly10 | prototype | A100 | 42.8 s | 7.3 s | 4.9 s | 16.6 s |
| gly10 | `[mp2]` | A100 | 14.3 s | 0.62 s | 1.56 s | 2.18 s |
| gly10 | `[mp2]` | 2 × A100 | 19.2 s | 0.34 s | 0.90 s | 1.24 s |

Each A100 is an A100-PCIE-40GB under CUDA 13.0, beside an EPYC 7H12 at
12 host threads, the two-card rows `[resources] devices = [0, 1]`; the
prototype's A100 rows are the tree at fb78ddac, the steps' at the
revision that adds this section, `[mp2] mem_per_gpu` at its default. DF-RHF is everything up
to the SCF's end, setup and the dry budget included; the steps' MP2
total is `mp2_pairs` and `mp2` from `timing.json`, the prototype's also
holds its teardown of the SCF run between the phases (4.4 s on gly10).
On one A100 and on two the steps' E_corr is the prototype's within
3e-12 Eh (gly5 -3.238269484278 Eh, gly10 -6.272225924354 Eh), SCFs
converged separately, under the 1e-9 Eh of the PySCF cases by the same
analysis.

What the rows say:

- **The reduction belongs on the device once the card has a full fp64
  rate.** gly10's pair phase is 1.6e13 flops of gemm. On the RTX 3080 the
  prototype took 41.4 s, 0.38 TFLOP/s, near that card's fp64 peak: the
  phase was gemm-bound and the host's reduction (0.75 s) hid behind the
  next gemm. On the A100 the same code took 4.9 s, 3.3 TFLOP/s, and the
  gemm no longer hid the rest: every V still crossed to the host, about
  17 GB of it, and the host reduction was 0.83 s. With the reduction a
  kernel and nothing brought down, the steps take 1.56 s, about
  10 TFLOP/s, three times the prototype on the same card. Until these
  rows this was arithmetic from the flop count.
- **The transform is no longer host-bound.** The prototype's scatter of
  each batch into B_ia made it the larger MP2 phase on the A100 (7.3 s);
  `EriManager::transform` reads the rows of B where the SCF left them,
  resident on the card, and takes 0.62 s.
- **The SCF is faster for a reason outside the MP2.** The prototype's
  config kept B off the card, so each J/K pass streamed it; the steps'
  run holds all 3606 rows resident.
- **The second card halves the MP2 of gly10 and not the run.** The
  pair phase's block pairs dealt over two cards take 0.90 s against
  1.56 s, and the transform 0.34 s against 0.62 s. gly5's pair phase is
  three block pairs and does not move. In the rows above the run to
  the SCF's end is slower on two cards, 19.2 s against 14.3 s, setup
  and the budget taking 8.7 s where one card's took 2.1 s: that was the
  budget's touch of the host slabs, B's whole on the host on two cards,
  which read each page before writing it and so got no huge page, not
  the second card (#2589). With the touch a write alone, setup and the
  budget take 2.7 s on two cards and 0.9 s on one, and the whole
  process 14.9 s on either (#2589's runs, one each; 21.7 s and 16.6 s
  before); what a second card still costs is its context and the
  collectives' communicator, about 0.8 s of setup
  ([`memory.md`](memory.md), "What the budget measured").
- **A wider pair block was not faster.** At the revision of the table
  above, `[mp2] mem_per_gpu` at its default, 2 GiB, cut gly10 into
  blocks of 9 occupied orbitals and took 1.56 s; at 8 GiB, blocks of
  49, 1.85 s; at 30 GiB, blocks of 106 and 8, 3.08 s on one card and
  2.96 s on two, the one wide block pair being one GPU's. On one card
  the MP2's declared bytes at 30 GiB also push 1692 of B's 3606 rows
  off the card, and the run to the SCF's end takes 22.7 s. On gly5 the
  default (blocks of 51) and 30 GiB (one block) were 0.10 s and 0.11 s.
  "The block's width" below is why, and what the walk does about it.

### The block's width

Why a wider block lost, timed in parts (#2575): the phase at gly10's
dimensions (3606 aux functions, 114 occupied, 579 virtual) over a seeded
`B_ia`, resident, on one A100 held to itself, a release build, one run
each, every part waited for on its own. "Tiles" is the pairs of occupied
orbitals a walk computes, of the 6555 with `i ≥ j`. The first three
columns of seconds are the old walk's parts, a whole square a diagonal
block and `B_ia` uploaded before the first gemm; "old" is that walk
whole and "new" the walk as it now is.

| Width | Block pairs | Tiles, old | Uploads | Gemms, old | Launches, old | Old | New |
|---|---|---|---|---|---|---|---|
| 2 | 1653 | 6612 | 0.19 s | 1.22 s | 2.02 s | 4.83 s | 4.65 s |
| 4 | 435 | 6724 | 0.19 s | 1.15 s | 0.97 s | 2.18 s | 1.99 s |
| 9 | 91 | 7002 | 0.19 s | 1.15 s | 0.29 s | 1.57 s | 1.35 s |
| 19 | 21 | 7581 | 0.19 s | 1.18 s | 0.10 s | 1.46 s | 1.18 s |
| 49 | 6 | 9027 | 0.19 s | 1.47 s | 0.23 s | 1.85 s | 1.42 s |
| 80 | 3 | 10276 | 0.19 s | 1.96 s | 0.27 s | 2.38 s | 1.61 s |
| 106 | 3 | 12148 | 0.19 s | 2.57 s | 0.31 s | 3.07 s | 1.66 s |

The old walk's 80 and 106 are the sum of its parts, as the measured
rows are within 0.02 s (106 took 3.08 s through the binary); 2 and 4
are not, the gemms and launches taking longer in turn than apart.

- **A wide block lost to the tiles it computed and nothing read.** A
  diagonal block computed its whole square, the tiles above the
  diagonal with it, and the host's sum read half: the tiles computed
  grow from 6612 to 12148, 1.85 times the work at 106, and the gemms'
  time with them. The gemm's own rate is flat up to blocks of 49, 155
  to 171 µs a tile, about 10 TFLOP/s, and falls past it, 191 µs at 80
  and 211 µs at 106, where one gemm's V is 17 and 30 GB: the smaller
  part of the loss.
- **The launch is bound by its latency on narrow blocks and by wasted
  tiles on wide ones.** A launch of 4 tiles takes 1.2 ms and one of 361
  takes 4.8 ms: a tile is one block of threads, and the card runs
  hundreds beside each other, so a narrow block's launch leaves it
  idle. From 13 µs a tile at 19 the launches no longer get cheaper, and
  a wider diagonal block reduces more tiles nothing reads.
- **The uploads of a resident `B_ia` overlapped nothing.** Every block
  went up before the first gemm, 0.19 s at any width, a ring of one or
  not: the copies were forked behind the GPU's stream, which held
  nothing yet.

What the walk does now, by those three: a diagonal block pair is a gemm
an orbital `j`, the block's `i ≥ j` against it, into V's column `j`
from the diagonal down, so the gemms compute the 6555 tiles at any
width, and its one launch still covers the square (cutting the launch
by column instead costs more in latency than the tiles save: 0.42 s of
launches against 0.29 s at 9); and a resident block goes up ahead of
the first row that reads it, beside the gemms of the rows before, only
the first copy forked. The walk is faster at every width timed, and
through the binary gly10's pair phase, `mp2` in `timing.json`, one run
each on one A100, takes:

| `[mp2] mem_per_gpu` | Blocks | Before | Now |
|---|---|---|---|
| default, 2 GiB | 9 | 1.56 s | 1.35 s |
| 8 GiB | 49 | 1.85 s | 1.45 s |
| 30 GiB | 106 and 8 | 3.08 s | 1.65 s |

E_corr is -6.272225924357 Eh at the three, the value before within
1e-12 Eh.

**The width between 9 and 49** (#2607). The same harness and card, the
walk as #2575 left it, one run each: `PairPhase::run` to the read-back
of its pair energies over a seeded resident `B_ia`, at gly10's
dimensions and at gly5's (1861 aux functions, 59 occupied, 299
virtual). gly5's default grant cut blocks of 51, gly10's of 9.

| Width | 9 | 15 | 20 | 30 | 40 | 51 | 59 |
|---|---|---|---|---|---|---|---|
| gly5 | 0.071 s | 0.058 s | 0.056 s | 0.062 s | 0.065 s | 0.075 s | 0.081 s |

| Width | 9 | 14 | 19 | 24 | 29 | 38 | 49 |
|---|---|---|---|---|---|---|---|
| gly10 | 1.37 s | 1.37 s | 1.17 s | 1.39 s | 1.31 s | 1.47 s | 1.41 s |

And gly10 a width at a time around the fastest, in one further process:

| Width | 12 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|
| gly10 | 1.51 s | 1.35 s | 1.20 s | 1.33 s | 1.17 s | 1.36 s | 1.23 s | 1.39 s | 1.33 s |

A run of gly10's first row beside a compile, discarded, agreed with it
within 0.03 s at every width.

- **gly5 has a flat minimum at 15 to 20**, 0.056 to 0.058 s, and loses
  on either side: 0.071 s at 9, 0.075 s at the 51 its default grant cut,
  0.081 s as one block.
- **gly10 has no smooth optimum.** 19 is the fastest again, but its
  neighbours are not near it: 17, 19 and 21 took 1.17 to 1.23 s and 16,
  18, 20 and 22 took 1.33 to 1.39 s, the default 9's time. The
  diagonal launches and the first upload move by under 0.01 s between
  those neighbours, so the difference is not theirs; the gemms, whose
  sides are the width times 579, were not timed apart. From 24 up
  nothing timed beats 1.31 s.
- **The diagonal launch and the first upload are what a wide block pays
  for.** The diagonal blocks' launches alone take 0.028 s at 19 on
  gly10, 0.057 s at 24, 0.107 s at 38 and 0.126 s at 49; the first
  block's upload, which no gemm overlaps, 0.034 s at 19 and 0.082 s at
  49.

What follows from it:

- **A resident block is at most 32 orbitals**
  (`PairPhase::RESIDENT_WIDTH`), a bound and not an optimum. What the
  tables support at both sizes is that very wide resident blocks lose:
  gly5 at 51 and 59, gly10 at 49 and past it, 1.65 s at the blocks of
  106 a 30 GiB grant cut, where the grant also took 1692 of B's
  resident rows from the SCF. A grant past `B_ia` and the bound's V is
  no longer taken. No width under the bound is preferred: 19 is gly10's
  fastest, but it rides the odd and even effect above, which is
  unexplained, and it divides gly10's 114 orbitals exactly. "Across
  cards and molecules" below holds it to two more cards and a third
  molecule, and says why a streamed block is not capped.
- **The bound is not faster at every grant.** Neither molecule was
  timed at 32 in the harness. Through the binary, below, gly10 at 8 GiB
  now cuts 32 where it cut 49, and takes 1.48 s against 1.44 s, just
  past what two runs differ by: 32 is an even width, on the slow side
  of gly10's effect.
- **The default grant is unchanged**, the larger of 2 GiB and the
  least. On gly10 it still cuts blocks of 9; what a wider default would
  buy there is not the width's, 16, 18 and 20 being no faster than 9.
- **The lower-tiles launch and sub-block uploads are not built.** At
  the default grants they are under the 0.03 s two runs differed by:
  gly10's diagonal launches at 9 are 0.041 s for 1008 tiles, 447 of
  them above the diagonal, so the lower tiles alone save at most
  0.018 s, and its first upload is 0.017 s; gly5's, between 30 and 40,
  are 0.007 s and under 0.02 s. At the bound on gly10, which only a
  larger grant reaches, the timings at 29 and 38 put the launch's
  saving near 0.04 s and the first upload near 0.055 s, of which
  sub-blocks recover less, a diagonal block's first gemm reading the
  whole block: 3 to 4% of the phase each, left for the follow-up.

Through the binary, `mp2` in `timing.json`, one run each on one A100,
before the bound and with it:

| Molecule | `[mp2] mem_per_gpu` | Blocks before | Before | Blocks now | Now |
|---|---|---|---|---|---|
| gly5 | default, 2 GiB | 51 | 0.074 s | 32 | 0.070 s |
| gly10 | default, 2 GiB | 9 | 1.34 s | 9 | 1.34 s |
| gly10 | 8 GiB | 49 | 1.44 s | 32 | 1.48 s |
| gly10 | 30 GiB | 106 and 8 | 1.65 s | 32 | 1.50 s |

gly10's "before" at 30 GiB is the table above's. At 8 GiB and at
30 GiB the run's device scratch, every step's packed, is now 4.33 GiB,
and at 30 GiB all 3606 rows of B stay resident, where 1692 left the
card. E_corr is unchanged to 3e-12 Eh at every row (gly5
-3.238269484278 Eh, gly10 -6.272225924354 to -6.272225924356 Eh).

**Across cards and molecules** (#2618). The phase at four widths on
three molecules' dimensions: gly5 and gly10 in cc-pVDZ as above, and
gly5 in cc-pVTZ over cc-pVTZ-JKFIT (2169 aux functions, 59 occupied,
788 virtual), 13 virtuals an occupied orbital against 5. The
harness is `PairPhase::run` to the read-back of its pair energies over
a seeded resident `B_ia`, after an untimed warm-up phase, on an RTX
3080 (CUDA, 10 GB) and a gfx1200 (HIP, 16 GB), each held to itself,
release builds, one run each, a process a molecule. The cap cannot be
timed past: a resident grant past it cuts 32.

| Card | Molecule | 8 | 16 | 24 | 32 | Best | 32 against the best |
|---|---|---|---|---|---|---|---|
| RTX 3080 | gly5 cc-pVDZ | 1.503 s | 1.458 s | 1.489 s | 1.500 s | 16 | +2.9% |
| RTX 3080 | gly10 cc-pVDZ | 37.64 s | 37.33 s | 37.29 s | 37.32 s | 24 | +0.1% |
| RTX 3080 | gly5 cc-pVTZ | 11.18 s | 11.22 s | 11.28 s | does not fit | 8 | not reached |
| gfx1200 | gly5 cc-pVDZ | 1.668 s | 1.570 s | 1.547 s | 1.538 s | 32 | 0 |
| gfx1200 | gly10 cc-pVDZ | 37.74 s | 38.24 s | 38.27 s | 38.42 s | 8 | +1.8% |
| gfx1200 | gly5 cc-pVTZ | 11.67 s | 12.08 s | 12.19 s | 12.34 s | 8 | +5.7% |

On the gfx1200 the 32 of gly10 and of gly5 in cc-pVTZ were each a
process of their own, the other widths' process having stopped at a
harness fault before them. On the 3080, gly5 in cc-pVTZ at 32 takes
5.9 GB of scratch, past what the card's budget grants beside its
device margin, so no grant on that card reaches the cap there. E_corr
of the seeded `B_ia` is the same to 12 digits at every width of a
molecule.

- **On these two cards the width hardly matters.** Neither has a full
  fp64 rate, and the phase is its gemm: gly10's gemm alone runs at 0.41
  to 0.44 TFLOP/s on both, and the whole walk, 1.6e13 flops, takes
  within 4% of what they cost at that rate. The launches and uploads
  that set the A100's optimum hide behind it. Across the six rows a
  width moves the phase by at most 6%, and the
  best width differs by card and molecule (8, 16, 24 and 32 each win a
  row). That gly5 in cc-pVTZ is slower at 32 than at 8 on the gfx1200
  is the pair energies' launches, not the diagonal blocks' gemms
  (below).
- **On the gfx1200, gly5 in cc-pVTZ loses at 32 in the energies'
  launches** (#2651). The same harness, the walk whole and then its
  gemms and launches re-issued as the walk issues them over `B_ia`
  already up, each block pair's diagonal gemms, off-diagonal gemm and
  launch waited for apart, one process, one run a width:

  | Width | Walk | Diagonal gemms | Off-diagonal gemms | Launches, diagonal | Launches, off-diagonal |
  |---|---|---|---|---|---|
  | 8 | 11.79 s | 1.67 s, 0.417 TFLOP/s | 9.45 s, 0.431 TFLOP/s | 0.078 s, 457 tiles | 0.264 s, 1512 tiles |
  | 32 | 12.28 s | 5.77 s, 0.423 TFLOP/s | 5.37 s, 0.433 TFLOP/s | 0.765 s, 1753 tiles | 0.350 s, 864 tiles |

  The walk is 4.2% slower at 32 here (5.7% in the table above, another
  process). The per-orbital gemms are not the cause: they run at the
  off-diagonal gemm's rate at both widths, and the gemms together take
  11.11 s at 8 and 11.14 s at 32. The launches take 0.34 s at 8 and
  1.11 s at 32, for two reasons. The diagonal launch covers its whole
  square, 847 of its 1753 tiles above the diagonal at 32 against 199 of
  457 at 8. And every tile costs more at 32, diagonal or not: 405 to
  436 µs against 170 to 175 µs. E_corr of the seeded `B_ia` is the same
  to 12 digits in the walk and the re-issued parts at both widths.
- **The tile's cost was its transposed read, and the kernel now stages
  it** (#2763). Not V's leading dimension: the launch alone over one V
  of n_vir = 788 tiles, read as a block pair of `ni` orbitals by
  `tiles / ni`, so the leading dimension is `ni` × 788 at the same tiles
  and bytes (`ni` 1 the compact layout, the density phase's), one
  untimed launch and one timed, one run each, on the gfx1200:

  | Tiles a launch | 64 | 64 | 256 | 256 | 1024 | 1024 |
  |---|---|---|---|---|---|---|
  | Leading dimension | 788 | 8 × 788 | 788 | 16 × 788 | 788 | 32 × 788 |
  | Before, a tile | 150 µs | 151 µs | 462 µs | 466 µs | 419 µs | 438 µs |
  | Now, a tile | 85 µs | 85 µs | 49 µs | 43 µs | 40 µs | 40 µs |

  The cost moved with the tiles in flight. A thread took a row a of the
  tile and read T_ba = (ib|ja) from column a, so a warp's reads were 32
  columns apart, a cache line for each double, and a block revisited
  those lines across b, 788 of them, about 100 KB. Width 8's 64 tiles a
  launch kept that in the card's cache; 32's 1024 did not, and every
  revisit went to memory. The kernel now walks the tile a pair of
  32 × 32 pieces at a time, `T[A, B]` and its mirror `T[B, A]` staged
  in shared memory by coalesced reads, an element and its mirror giving
  both their terms from one denominator, so each tile is read once. The
  walk at gly5 cc-pVTZ's dimensions, the harness and card of the bullet
  above, one process, one run a width:

  | Width | Walk before | Walk now | Launches before | Launches now |
  |---|---|---|---|---|
  | 8 | 11.79 s | 11.51 s | 0.342 s | 0.112 s |
  | 32 | 12.28 s | 11.26 s | 1.115 s | 0.096 s |

  32 is now the faster width on this row, by 2.2%. On the RTX 3080,
  the kernel before and now, one process each, one run a width, the
  launch alone 92.7 and 105.8 µs a tile before at 64 and 512 tiles,
  36.3 and 27.8 µs now; gly5 cc-pVDZ's walk 1.479 s and 1.491 s at 8
  and 32 before, 1.453 s and 1.457 s now; and gly5 cc-pVTZ's at 8,
  10.86 s before and 10.71 s now (32 does not fit that card, and the
  harness faults at 24). E_corr of the seeded `B_ia` is the same to 12
  digits before and now on both cards. The lower-tiles launch is not
  built: the 847 tiles above the diagonal at 32 now cost about 0.03 s,
  0.3% of the phase.
- **The in-place passes are staged the same way** (#2770).
  `fb_mp2_amplitudes`, `fb_mp2_density_factors` and
  `fb_mp2_combine_tiles` share one kernel, which turned a tile in place
  with a thread a row a, for each b ≥ a reading and writing T_ba a
  column apart a lane. It now walks the tile as `pair_energies` does, a
  32 × 32 piece and its mirror staged by coalesced reads, both turned in
  shared memory and written back coalesced; a diagonal piece is its own
  mirror, and is written once. One untimed launch and one timed of
  each, over contiguous n_vir = 788 tiles, one run each, a tile:

  | Card, tiles a launch | Before: amplitudes, density factors, combine | Now |
  |---|---|---|
  | gfx1200, 64 | 262, 260, 260 µs | 114, 103, 109 µs |
  | gfx1200, 256 | 331, 329, 329 µs | 83, 74, 75 µs |
  | RTX 3080, 64 | 60, 52, 60 µs | 59, 26, 59 µs |
  | RTX 3080, 256 | 120, 124, 121 µs | 38, 19, 38 µs |

  The 3080's two dividing passes do not move at 64 tiles and its
  divide-free pass halves, so at that many tiles the card's fp64
  divides, not the reads, likely bound both kernels; not profiled. On
  gly5 cc-pVDZ (299 virtuals), the gradient's chain on the RTX 3080, `sync_stages` on, the SCF stopped
  after 4 turns, one run each: `mp2_density`'s `amplitudes` stage took
  0.066 s before and 0.018 s now, its `densities` stage (the factors and
  the two Gram products) 0.652 s and 0.574 s, and the step 6.92 s and
  6.65 s, the rest of the difference in its gemm stages, which this
  does not touch. E_corr is the same within 1e-15 Eh and the
  gradient within 6.2e-13 hartree/bohr. The Hessian's response phase,
  at gly5 an estimated 8,600 s, was not timed; it calls the same three
  passes, at the rates above.
- **The odd and even effect does not reproduce on either card.** gly10
  at every width from 16 to 22, one process a card, and its
  off-diagonal gemm alone at the same sides (the width times 579 square,
  3606 deep), one gemm a width:

  | Width | 16 | 17 | 18 | 19 | 20 | 21 | 22 |
  |---|---|---|---|---|---|---|---|
  | RTX 3080, walk | 37.06 s | 36.95 s | 36.97 s | 36.93 s | 36.96 s | 36.96 s | 37.27 s |
  | RTX 3080, gemm | 0.435 | 0.439 | 0.439 | 0.440 | 0.440 | 0.441 | 0.436 |
  | gfx1200, walk | 38.36 s | 38.21 s | 38.20 s | 38.18 s | 38.19 s | 38.12 s | 38.33 s |
  | gfx1200, gemm | 0.407 | 0.414 | 0.420 | 0.426 | 0.427 | 0.428 | 0.426 |

  The gemm rows are TFLOP/s. Both walks are flat to 1%, and neither
  gemm's rate turns with the side's parity: the 3080's is flat, the
  gfx1200's rises with the side. Nor does the ragged last block cost
  anything: on the gfx1200, the walk over the most orbitals a whole
  number of blocks holds (112 at 16, 102 at 17, … 110 at 22) takes the
  same seconds a tile `i ≥ j` as the walk over 114, within 0.5% at
  every width. The A100's table rules out the block pair count on its
  own terms (20 and 21 walk the same 21 block pairs, 20 slow and 21 fast)
  and the ragged block (17 and 21 are ragged and fast). What is left is
  the A100's fp64 tensor-core gemm at sides whose parity is the
  width's, 579 being odd; that was not timed, there being no A100 on
  the box these rows were made on, and the effect stays **unexplained**.
- **The cap stays 32.** It loses at most 5.7% to a row's best on these
  two cards (2.9% and under but for one row), and nothing narrower is
  no slower on every row: 24 and 16 each lose to 32 on the gfx1200's
  gly5 in cc-pVDZ. No rule from `n_vir` or the card's launch capacity
  holds: a gemm-bound card prefers no width, and the one card where
  the width matters, the A100, has the unexplained effect across the
  very widths a rule would pick between. What 32 bounds is still what
  the A100's tables show, very wide blocks losing and a large grant
  taking B's rows from the SCF.
- **A streamed block stays uncapped.** The regime bounds its own width:
  streamed means `B_ia` does not fit beside one orbital's V, and two
  blocks beside their V must, so `(width n_vir)²` is under
  `n_aux n_occ n_vir`, a width under `√(n_aux n_occ / n_vir)`: 19.2
  for gly5, 26.6 for gly10, 12.7 for gly5 in cc-pVTZ and 32.4 for
  gly15 in cc-pVDZ (5351, 169, 859). Under the cap, then, but for
  molecules past gly15's size, where a cap would buy narrower blocks
  at the price of more uploads of `B_ia`, block J's once a block pair. gly5 in blocks
  of 8, streamed, took 1.574 s on the 3080 and 1.600 s on the gfx1200,
  within 5% of the resident rows; gly10 streamed on the gfx1200 took
  39.85 s in blocks of 8 and 39.36 s in blocks of 16, 5.6% and 2.9%
  over the resident rows at those widths, the narrower block paying
  more uploads. A streamed phase past 32 was not timed.

The harness, a cargo example of `fb-mp2`, is quoted in the PR that
closes #2618 and not kept in the tree.

What the prototype left undone, and this page's steps with it: open
shells (UMP2, RMP2), and an MP2 fitting set other than the SCF's, not
carried by decision ("The energy").

## Where the code goes

| Piece | Where |
|---|---|
| The frozen-core count by element | `fb-basis`, `basis/src/molecule/atom.rs` |
| The orbital-block transform of B | `fb-integrals`, `integrals/gpu/src/df_eri/transform.rs`; its device cases `integrals/gpu/tests/device/transform_device.rs` |
| The pair phase: the pair energies' kernel, its launch, the block walk and the host's sum | `fb-mp2` (`mp2/gpu`, over `mp2/kernels/`); the energy against PySCF's, at every placement and on two GPUs, `mp2/gpu/tests/mp2_device.rs` |
| The two steps, the config, the files, the example | `fb-steps` (`steps/src/steps/mp2/`: `pairs.rs`, `energy.rs`, their shared `mod.rs` and `[mp2]`'s `options.rs`; `bus.rs`), `examples/mp2.toml`; the device cases `steps/tests/device/mp2_device.rs`, the host ones `steps/tests/host/mp2_host.rs` |
