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
  so no tile above the diagonal is computed ([`measured/mp2.md`](measured/mp2.md), "The block's
  width", has why). One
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
Under the gradient's and the Hessian's calculations `mp2` writes
the two still, its pair energies `mp2_density`'s.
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

## The block's width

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
  at the price of more uploads of `B_ia`, block J's once a block pair.
- **The default grant is unchanged**, the larger of 2 GiB and the
  least. On gly10 it still cuts blocks of 9; what a wider default would
  buy there is not the width's, 16, 18 and 20 being no faster than 9.
- **The lower-tiles launch is not built**: the 847 tiles above the
  diagonal at 32 now cost about 0.03 s, 0.3% of the phase.

The tables these rest on are in [`measured/mp2.md`](measured/mp2.md),
"The block's width".
