# Rust rebuild: the DF-CCSD energy

This page is the design of record for `[ccsd]`, the closed-shell DF-CCSD
correlation energy at a converged DF-RHF, over the SCF's own fit: its
decisions, its equations in three-index form and the three phases that
evaluate them, the step, the config, what it holds and the bars its tests
hold it to. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was. It keeps what spans the
pieces; each piece's spec is its own rustdoc page. Each rule it states has a row in [`rules/cc.md`](rules/cc.md),
"The DF-CCSD energy". The method is `experimental/ccsd`'s, whose README
and `src/ccsd.rs` were the starting point; the formulation is not the
prototype's, which holds every block of integrals whole on one GPU,
`vvvv` the largest.

## The decisions

| Question | Decision | Why |
|---|---|---|
| What is held | No four-index tensor past `o² v²`: no `ovvv`, no `vvvv`. Every term is a contraction of blocks of the fitted B with amplitude-sized tensors ("The equations") | `vvvv` is `n_vir⁴` doubles, 64 GB at 300 virtuals, and `ovvv` `n_aux / o` times B's virtual block. Three-index B reaches every one of their contractions at the same order of flops |
| The equations | Written over a t1-dressed B (DePrince and Sherrill, J. Chem. Theory Comput. 9, 2687 (2013); Koch et al., J. Chem. Phys. 106, 1808 (1997)) at a canonical closed-shell DF-RHF: the residuals are those of `t2` alone over the dressed blocks and the dressed Fock matrix, `t1` entering only through the dressing. The prototype's equations, PySCF's `cc/rccsd.py` (Hirata et al., J. Chem. Phys. 120, 2581 (2004)), are what the dense script holds them to | Dressing B is `n_aux n_mo²` work a turn and leaves every `t1` term of the undressed equations inside a dressed integral: the residual phases contract `t2` with dressed blocks and never see `t1` but through F̃ and the energy |
| The integrals | The `mo_store` step's three blocks on the host ([`memory.md`](memory.md), "The MO store"), the active occupied orbitals a slice of them: the SCF's `EriManager`, no aux set of the method's own ([`mp2.md`](mp2.md), "The energy"), and no new manager call | Every correlated method uses the ERI of the preceding SCF. The store is already the fitted tensor in the SCF's orbitals by block, built batched on every GPU; the dress phase reads it and nothing else of the manager |
| Where `t2` is | Resident on every GPU within `[ccsd] mem_per_gpu`, the same grant on each. A `t2` that does not fit beside the phases' least is refused by name; there is no streamed-`t2` regime | Every term of the residual reads `t2` whole for some index. A streamed `t2` would be read once a task; the sizes this milestone serves (benzene to what a 10 GB card holds, #3176) fit, and a streamed regime is a later decision, not a silent fallback |
| How the work is dealt | The particle-particle ladder by virtual block pair ("The ladder phase"), every other term by occupied block ("The residual phase"), task `p` of a fixed order GPU `p mod n`'s, as `fb_mp2::PairPhase::run_share` deals. Each slice of the residual is written by one task; gpu0 adds the two families in one fixed order, the other GPUs' slices copied onto it by task first. No collective, no communicator | The ladder is the one term of order `o² v⁴`, and its natural tile is a pair of virtual blocks; every other term's natural row is an occupied orbital. A slice written by one task and summed by index, never by GPU, makes the result independent of the GPU count by construction ([`mp2.md`](mp2.md), "The two phases") |
| DIIS | Over `[t1, t2]`, the error the Jacobi update, with `fb-recipes`' device ring (`recipes/gpu/src/diis`): the history on gpu0, its Gram, solve and extrapolation on gpu0's stream | One home for the history and one device for the dots, so the extrapolation is the same arithmetic at any GPU count. A column of the ring is the amplitude vector, `n_act n_vir + n_act² n_vir²` doubles, where the SCF's is `n²`: the step (#3173) takes the ring at that length |
| Frozen core | As `[mp2] frozen_core` spells it (`fb_basis::molecule::atom::core_orbital_count`), under `[ccsd] frozen_core` | One spelling for every correlated method; the frozen orbitals stay in the reference and its Fock matrix and carry no amplitude |
| The start | The MP2 amplitudes, `t1 = 0` and `t2 = (ia\|jb) / D`, whose energy is the DF-MP2 correlation energy and is reported | The standard start, and a free check: the first energy is `[mp2]`'s over the same fit |

## The equations

### Conventions

Everything is in the tree's conventions, those of
[`mp2_gradient.md`](mp2_gradient.md), "Conventions": B = L⁻¹ (P|mn) the
SCF's fitted tensor with (mn|ls) = Σ_Q B_Q,mn B_Q,ls, and in the SCF's
canonical orbitals `B_Q,pq = (Cᵀ B_Q C)_pq`, the MO store's blocks. The
orbitals are in the order frozen, active occupied, virtual. Indices: i, j,
k, l active occupied; a, b, c, d virtual; p, q any orbital; o′ any
occupied orbital, frozen or active; Q aux. The counts `n_frz`, `n_act`,
`n_occ = n_frz + n_act`, `n_vir`, `n_mo`, `n_aux`; in the sizes below,
`o = n_act` and `v = n_vir`. Chemists' notation throughout:
`(pq|rs)` and its dressed `(pq|rs)~ = Σ_Q B̃_Q,pq B̃_Q,rs`.

The amplitudes are `t_i^a`, `n_act × n_vir`, and `t_ij^ab`,
`n_act × n_act × n_vir × n_vir`, element `(i, j, a, b)` at
`b + v (a + v (j + o i))`, PySCF's `t2[i, j, a, b]`, with
`t_ij^ab = t_ji^ba`. `u_ij^ab = 2 t_ij^ab − t_ij^ba`. A frozen orbital
carries no amplitude: where a formula runs over o′, `t` is zero on its
rows.

### The dressing

With t the `n_mo × n_mo` matrix whose only nonzero block is
`t_ai = t_i^a` (virtual row, active occupied column), `t² = 0`, and the
similarity transform of the Hamiltonian by `exp(T1)` carries an integral's
first index by `1 − t` and its second by `1 + t`:

```text
𝒯(X) = (1 − t) X (1 + t)                B̃_Q = 𝒯(B_Q)
```

Block by block, every occupied index over o′:

```text
B̃_Q,o′j = B_Q,o′j + Σ_b B_Q,o′b t_j^b                    n_aux n_occ²
B̃_Q,o′b = B_Q,o′b                                        undressed
B̃_Q,aj  = B_Q,aj − Σ_k t_k^a B_Q,kj + Σ_b B_Q,ab t_j^b
          − Σ_kb t_k^a B_Q,kb t_j^b                       n_aux n_vir n_occ
B̃_Q,ab  = B_Q,ab − Σ_k t_k^a B_Q,kb                      n_aux n_vir²
```

B̃ is not symmetric: `B̃_Q,ab ≠ B̃_Q,ba`, and `(pq|rs)~ = (rs|pq)~` is
the only symmetry left. The occupied-virtual block is undressed, so
`(ia|jb)~ = (ia|jb)`.

### The dressed Fock matrix

```text
G_pq  = Σ_Q [2 B_Q,pq J_Q − Σ_o′ B_Q,po′ B_Q,o′q]       J_Q = Σ_o′ B_Q,o′o′
G̃_pq = the same over B̃
F̃    = 𝒯(ε − G) + G̃                                    n_mo × n_mo
```

`ε − G` is the SCF's core Hamiltonian in its orbitals: the fitted Fock
matrix is `h + G`, and at the converged canonical SCF it is `diag(ε)`
(the converged commutator, 1e-10 in the references, is the off-diagonal
error this takes as zero). Both sums run over every occupied orbital, so
the frozen core is in F̃ as it is in the reference. F̃'s occupied-virtual
block is not zero at `t1 ≠ 0`.

### The residuals

`Ω_i^a` and `Ω_ij^ab`, term by term, over the active dressed blocks and
F̃; the integrals are written as the contractions the phases perform, and
each intermediate's size is that of the whole, a task forming the rows its
block holds. `L_kcld = 2 (kc|ld) − (kd|lc)`.

The singles:

```text
A1:  Σ_Q Σ_d B̃_Q,ad Z_Q,id        Z_Q,id = Σ_kc u_ki^cd B_Q,kc       n_aux o v
B1: −Σ_klc u_kl^ac (ki|lc)~        (ki|lc)~ = Σ_Q B̃_Q,ki B_Q,lc       o³ v
C1:  Σ_kc u_ik^ac F̃_kc
D1:  F̃_ai
Ω_i^a = A1 + B1 + C1 + D1
```

The doubles, Ŝ before the symmetrization `P X_ij^ab = X_ij^ab + X_ji^ba`:

```text
A2:  (ai|bj)~ + Σ_cd t_ij^cd (ac|bd)~                the ladder: "The ladder phase"
B2:  Σ_kl t_kl^ab W_klij
     W_klij = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld)                           o⁴
C2: −½ Σ_kc t_kj^bc X_kiac − Σ_kc t_kj^ac X_kibc
     X_kiac = (ki|ac)~ − ½ Σ_ld t_li^ad (kd|lc)                         o² v²
D2:  ½ Σ_kc u_jk^bc Y_aikc
     Y_aikc = 2 (ai|kc)~ − (ki|ac)~ + ½ Σ_ld u_il^ad L_ldkc            o² v²
E2:  Σ_c t_ij^ac F′_bc − Σ_k t_ik^ab F′_kj
     F′_bc = F̃_bc − Φ_bc        Φ_bc = Σ_kld u_kl^bd (ld|kc)           v²
     F′_kj = F̃_kj + Φ_kj        Φ_kj = Σ_lcd u_lj^cd (kd|lc)           o²
Ŝ_ij^ab = ½ ((ai|bj)~ + B2) + C2 + D2 + E2
Ω^lad_ij^ab = Σ_cd t_ij^cd (ac|bd)~
Ω_ij^ab = Ω^lad_ij^ab + Ŝ_ij^ab + Ŝ_ji^ba
```

- **Every term of Ŝ's row i reads the intermediates of its own i alone.**
  The second C2 term is the textbook one's mirror, `−Σ_kc t_ki^bc X_kjac`
  with `(i, a) ↔ (j, b)`, which P makes the same sum: as written here its
  X is X's column i, so a task over a block of occupied orbitals forms X,
  Y and W for its own i and nothing else. `(ki|ac)~` is C2's and D2's one
  intermediate, `(ac|ki)~ = (ki|ac)~`.
- **`(ai|bj)~` and B2 are symmetric under P**, so Ŝ carries half of each,
  and Ω is `P Ŝ` beside the ladder, which is symmetric itself:
  `(ac|bd)~ t_ij^cd = (bd|ac)~ t_ji^dc`.
- **The undressed `(ia|jb)` is held, the dressed integrals are not.**
  `(kc|ld)`, L and the energy's `(ia|jb)` are the one four-index integral
  tensor, `o² v²`, unchanged by the dressing and so formed once, at the
  start. Every dressed integral is formed by a task for its rows.
- **Φ_bc and Φ_kj sum over every active pair**, so they are formed whole,
  once a turn, on gpu0 with the update ("The phases", a turn).

### The update and the energy

```text
D_i^a = ε_i − ε_a                 D_ij^ab = ε_i + ε_j − ε_a − ε_b
Δt_i^a = Ω_i^a / D_i^a            Δt_ij^ab = Ω_ij^ab / D_ij^ab
t ← t + Δt                        then DIIS over [t1, t2], the error Δt
τ_ij^ab = t_ij^ab + t_i^a t_j^b
E_corr = Σ_ijab (2 τ_ij^ab − τ_ij^ba) (ia|jb)       E = E_scf + E_corr
```

The Jacobi step divides by the undressed orbital energies' differences:
Ω holds `−D t` through E2's diagonal and D1's, so `t + Ω / D` is the
Jacobi update and a fixed point is `Ω = 0`. The run stops when
`|ΔE| < energy_tolerance` and `‖Δt‖ < amplitude_tolerance`, ‖·‖ the
2-norm over `[t1, t2]`. **The start** is `t1 = 0` and
`t_ij^ab = (ia|jb) / D_ij^ab`, whose E_corr is the DF-MP2 correlation
energy ([`mp2.md`](mp2.md), "The energy"). The T1 diagnostic,
`‖t1‖ / √(2 n_act)`, is reported beside the energy.

## The phases

`fb-cc`'s `ccsd` module, over the contraction and kernels of #3167. Each
phase serves every GPU with one cut: its widths are the narrowest any
GPU's grant allows beside the resident tensors, so the tasks are the same
on every GPU, and it gives its least and its scratch from the crate's own
functions for the step to declare. A grant under the least is refused
with a status naming the bytes.

**What every GPU holds through the iteration**, within
`[ccsd] mem_per_gpu`: `t1`, `t2` and `u`, `(ia|jb)`, the active orbital
energies, F̃'s active blocks and `F′`, and three slabs of the active
dressed blocks read whole by every task: `B̃_oo` (`n_aux o²`), `B_ov`
and `B̃_vo` (`n_aux o v` each). `B̃_vv`, `n_aux v²`, is **held**
through the turn where it fits beside them and every phase's least
(#3222): the dress phase writes it on the device and the ladder and
residual phases read it there, cut `in_place`, so it never crosses the
link on one GPU, and over several GPUs each GPU's batches come down to
its host slab, which goes up whole to every GPU once a turn
(`DressPhase::upload_vv`). Otherwise its host slab is the phases': each
holds it whole in its own scratch where its own grant allows, uploaded
once a share, or streams it a virtual block at a time: a regime, as the
pair phase's `B_ia` is.

The host slabs are aux-fastest, as `B_ia` is ([`mp2.md`](mp2.md), "The
two phases"): `B̃_Q,ac` at `Q + n_aux (c + v a)`, so a virtual row a's
`n_aux × v` run is contiguous and a block of virtual rows one slice;
`B̃_Q,ai` and `B_Q,ia` at `Q + n_aux (a + v i)`, `B_ia`'s own layout; and
`B̃_Q,ki` at `Q + n_aux (k + o i)`; a block of occupied columns i is one
slice of each.

- **The dress phase** (#3168). A task is a batch of aux rows of the MO
  store: the batch's three blocks go up packed as the store holds them
  and are unpacked on the device (#3225), it dresses them by "The
  dressing"'s blocks at `t1`, each element's sum on one thread so a
  row's dressing is the same in any batch, writes the batch's rows of the four active blocks
  into the host slabs, and forms its share of `G̃ − 𝒯(G)`, `n_mo²`. The
  batches are dealt as the block pairs are; the host adds the shares in
  batch order and forms `F̃ = 𝒯(ε) + Σ_batches (G̃ − 𝒯(G))`. Its least is
  one aux row: the row's blocks unpacked and dressed, a few `n_mo²`.
  `t1 = 0` is the same call, and gives the start's blocks.
- **The ladder phase** (#3169). A task is a virtual block pair `(A, B)`,
  `A ≥ B`, in the walk's order (A ascending, B ascending within it). It
  forms its tile `(Ac|Bd)~ = Σ_Q B̃_Q,Ac B̃_Q,Bd`, `|A| |B| v²` doubles,
  by one gemm over the two blocks of `B̃_vv`, contracts it with `t2` into
  the slice `Ω^lad_ij^{AB}`, and for `A > B` writes the mirror
  `Ω^lad_ji^{BA}` from the same product: each slice is one task's. Its least
  is blocks of one virtual: a tile of `v²`, two rows of `B̃_vv` and the
  slices, `2 o²`. The same walk takes any amplitude-shaped tensor in
  `t2`'s place, for Λ (#3174) and the densities (#3175).
- **The residual phase** (#3170). A task is a block I of active occupied
  orbitals: it forms Z, `(ki|lc)~`, W, X, Y, `(ki|ac)~`, `(ai|kc)~` and
  `(ai|bj)~` for its i, from the resident slabs and `B̃_vv` (a virtual
  block at a time where streamed), and writes Ŝ's rows I and Ω_i^a's rows
  I, once. Its intermediates for a block of w orbitals are `w o v²` (X,
  Y, `(ki|ac)~`, `(ai|kc)~`, `(ai|bj)~`), `w o³` (W) and `n_aux w v` (Z);
  its least is w = 1.

**A turn** is the dress phase at the turn's `t1`, and on the host
`F′ = F̃ ∓ Φ` from its F̃ and the last update's Φ, up to every GPU; the
ladder and residual phases, each GPU running its share on its thread of
the step's fan-out; gpu0's ladder slices placed straight into Ω's
buffer and its residual rows kept where they are, and every other GPU's
slices and rows down to the host and up to gpu0, each placed there by
task; gpu0's `Ω_ij^ab = Ω^lad_ij^ab + Ŝ_ij^ab + Ŝ_ji^ba` and `Ω_i^a` by
the permute-add, in that order an element (#3226), so on one GPU nothing
of Ω crosses the link; then on gpu0 the update: the denominators'
division (#3167's kernel), `t + Δt`, the DIIS step, then from the
extrapolated amplitudes `u`, the energy over `(ia|jb)` and Φ; the new
`t1` and `t2` and Φ down, and the amplitudes up to every other GPU, each
forming its own `u`, at the start of the next turn's ladder and residual
phases. The start is the same update with no Ω, on every GPU: each
forms `(ia|jb)` from its `B_ov` and `t2 = (ia|jb) / D` itself, so no
amplitude crosses at the start, and gpu0 their energy and Φ. A GPU the deal leaves no task enqueues
nothing but the copies of the amplitudes.

## Steps

One step of `fb-steps` after the SCF, `steps/src/steps/ccsd/` (#3173):

- **`ccsd`**: reads `scf` and `mo_store`, which `[ccsd]` requests (#3173
  adds `[ccsd]` to the requests [`memory.md`](memory.md), "The MO store",
  lists). The iteration above on every GPU under every GPU's lock,
  `fb_cc::ccsd::iteration::iterate` (#3645): the step declares that
  module's layout (`tenants`) and host buffers (`Work`) in its
  `mem_budget`, carves its lease (`carve`, `carve_gpu0`) and calls it
  over its guards, ring streams and the SCF's and the MO store's
  outputs. Its `Output` holds `t1`, `t2`, the MP2 and CCSD correlation
  energies, the SCF's energy and the total, and the iteration's record;
  its report prints them with the frozen count and the T1 diagnostic.

The iteration makes the host waits of the turn: each other GPU's slices
and rows down before they go up to gpu0, and gpu0's amplitudes down
before the other GPUs' copies.

A turn's phases are `timing.json`'s rows
([`diagnostics.md`](diagnostics.md), "Scopes"), no trace needed: the
step's top-level rows are `start` (holding the start's `dress`), a
`turn` each iteration and its `update`. A turn holds `dress` (from the
second turn on, the first's being the start's) and the host's `sum` on
the step's thread, and on each GPU's thread `upload` (F̃'s blocks and the
slabs, and on another GPU than gpu0 the amplitudes and their `u`),
`ladder` (its tasks' rows beneath it), `residual` and `download` (the
residual's rows, read; on gpu0 only the upload's host end);
an update holds gpu0's `jacobi` (with `‖Δt‖²`), `diis`, `energy` (`u`,
the energy and Φ) and `download` (the scalars, the amplitudes and the
ring's flag, read). Each is a stage
ended over the streams it ran on, so under the run's `sync_stages` its
row is the device's time, and the binary's line gives a turn and an
update by stage, each its mean (`steps/tests/device/ccsd_scopes_device.rs`
keeps the rows). The timings are recorded and held to no bar
([`measured/ccsd.md`](measured/ccsd.md)).

## Config

`[ccsd]` is the chain to the SCF, `mo_store`, then `ccsd`. The optional
`[ccsd]` table:

| Key | Default | Meaning |
|---|---|---|
| `frozen_core` | `true` | As `[mp2] frozen_core` ([`mp2.md`](mp2.md), "Config"), resolved once to a count |
| `mem_per_gpu` | the larger of 2 GiB and what each step takes at the default widths beside its resident tensors, never under its least: `ccsd` the residual phase's blocks of 8 occupied orbitals with `B̃_vv` held beside them, `ccsd_lambda` and `ccsd_density` the density phase's batches of 128 aux rows, each bounded by the orbitals or rows there are. A function of the dimensions alone, never of the card ([`memory.md`](memory.md), "Batched only") | Bytes of each GPU the resident tensors and the phases are cut within, the same on every GPU |
| `max_iterations` | 100 | Turns before a run that has not converged is an error naming the last `\|ΔE\|` and `‖Δt‖` |
| `energy_tolerance` | 1e-10 | Eh, the bound on the last turn's `\|ΔE\|` |
| `amplitude_tolerance` | 1e-8 | The bound on the last update's 2-norm over `[t1, t2]` |
| `diis_space` | 8 | The ring's pairs, at most `FB_DIIS_SOLVE_MAX_DIM` |
| `load`, `write` | `false`, absent | As every step's ([`step_files.md`](step_files.md), "Config"): `write` absent writes `ccsd.json` alone, `true` the amplitudes too, `false` nothing; `load` reads `ccsd.json` and the amplitudes |

Setup refuses, each before anything is allocated:

- **A multiplicity above 1**, `Unsupported` at `[molecule]`'s spin line.
- **`[eri] mode = "conventional"`**, `Unsupported` naming that key.
- **A frozen count at or past the occupied orbitals**, `InvalidConfig`
  naming `[ccsd] frozen_core`, and a basis with no virtual orbital.
- **A `[ccsd] mem_per_gpu` under the least**, the resident tensors and
  the phases' least together, `InvalidConfig` naming the bytes and the
  resident `t2`'s.
- **A `diis_space` of 0 or past the solve's bound**, `InvalidConfig`.
- **An unknown `[ccsd]` key**, an `aux_basis` among them; and `[ccsd]`
  beside `[mp2]` or `[casscf]`, by name.

`[scf]` keeps its defaults; a run that wants a tight E_corr sets
`[scf] energy_tolerance` and `commutator_tolerance`, as
[`mp2.md`](mp2.md), "Config", says for the MP2.

## What it holds

- **On the host heap**, charged by `ccsd` and refused past the host cap
  in its `mem_budget`, `Unsupported` naming the bytes and the cap's, so
  `--budget-only` says so before the SCF: the `Output`'s `t1` and `t2`;
  the dressed slabs, `n_aux (o² + 2 o v + v²)`, `B̃_vv`'s `n_aux v²`
  left out where one GPU holds it on the device; the ladder's slices,
  `o² v²`, the other GPUs' on their way to gpu0; F̃ and `G̃ − 𝒯(G)`'s
  batch shares. Ω is summed on gpu0 and never held on the host. The MO store is `mo_store`'s.
- **On every GPU**, the same bytes on each, within `[ccsd] mem_per_gpu`:
  the resident set of "The phases", `B̃_vv` where it is held, and the
  larger of the three phases' scratch, each declared from `fb-cc`'s own
  functions.
- **On gpu0 beside its grant**: the update's Ω, which takes the ladder's
  slices as the turn writes them, the extrapolation, which stages the
  other GPUs' slices and rows on their way into Ω and the rows, and
  the DIIS ring, `2 × diis_space` vectors of `o v + o² v²` doubles with
  its Gram, coefficients and flag, and the turn's scalars and Φ. A plan
  the device cap refuses under `[ccsd]` says so naming `[ccsd]
  diis_space` and the ring's bytes, the refusal's context.
- **The SCF's resident rows of B stay held**, as under `[mp2]`: nothing
  reads them after `mo_store`, and the plan's device caps count them.

## What a run writes

`ccsd` writes at its end, by default, `ccsd.json`: `energy`,
`scf_energy`, `correlation_energy`, `mp2_correlation_energy`,
`frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`,
`iterations`, the last `energy_change` and `update_norm`, and
`t1_diagnostic`. The amplitudes, `ccsd_t1.npy` (`n_act × n_vir`) and
`ccsd_t2.npy` (`n_act × n_act × n_vir × n_vir`, the order of
"Conventions"), are off by default, written under `[ccsd] write = true`;
with `load` the step reads them and `ccsd.json`'s energies and fills its
`Output` with no iteration ([`step_files.md`](step_files.md),
"Files"). `steps/tests/device/examples.rs` runs `examples/ccsd.toml` and finds
`energy` equal to `scf_energy + correlation_energy` in `ccsd.json`.

## The bars

Fixed by analysis, each met in one run
([`testing.md`](testing.md), "Acceptance criteria: one run, a bar from
analysis").

- **The equations, 1e-9 in the largest element of Δt at PySCF's
  converged amplitudes** (the dense script, this PR): PySCF's
  `cc.rccsd.RCCSD` handed the same fitted integrals and converged to
  `conv_tol` 1e-11 and `conv_tol_normt` 1e-10, so its own last update is
  near 1e-10 an element; ten times that. The script's own converged
  E_corr against PySCF's within 1e-9 Eh, the two stopping points', and its
  start against PySCF's `DFMP2` over the same fit within 1e-12 Eh, the
  pair sum's rounding `o² v² ε |E_corr|`, about 4e-13 Eh on water.
- **Against PySCF over the same fit, 1e-9 Eh** on the MP2 and CCSD
  correlation energies and the total (#3173), on `ccsd.json`'s four cases
  (#3166, `mp2.json`'s first four): the SCF's orbital error near 1e-10 Eh
  and the two codes' stopping points, ten times them, with
  `energy_tolerance` 1e-11 and `amplitude_tolerance` 1e-9 in the cases.
- **Between placements, 1e-10 Eh** on water (#3173), against the
  widest one-GPU run: the least `[ccsd] mem_per_gpu`, where the phase
  with the largest least, the residual phase, runs at one orbital a block
  with `B̃_vv` streamed a virtual row at a time, and the dress and ladder
  phases at the narrowest batch and block that one grant leaves them
  (water's: aux batches of 9, ladder blocks of 3 with `B̃_vv` streamed);
  the widest run holds `B̃_vv` (#3222), so both regimes run. One grant
  cuts every phase, so it cannot reach every phase's narrowest at once:
  each phase's narrowest is its own device case's, against the host's
  dense evaluation and its widest run (the dress phase at one aux row,
  the ladder at blocks of one virtual and the residual phase at one
  orbital and one virtual row, each also in place). A placement reassociates sums
  inside an iteration converged to 1e-11 Eh, and the bar is ten times
  that. It is not a bitwise check.
- **Between GPU counts, 1e-10 Eh** on water (#3173), two logical GPUs of
  one card against the one-GPU run at the same `mem_per_gpu`: each slice
  is one task's and gpu0's sums run by index, so the result does not
  depend on the deal by construction; the bar is the placements'.
- **Each phase against the host's dense evaluation** (#3168, #3169,
  #3170), on seeded operands, within its contraction's worst-case
  rounding: the dressed blocks within `n_mo ε` of each block's largest
  element, the ladder's share within `v² ε max|(ac|bd)~| max|t2|`, the
  residual phase's within `o v ε` times its operands' largest elements
  summed over the terms; the start's energy against
  `fb_mp2::PairPhase`'s E_corr on the same slab within `o² v² ε |E_corr|`.

## What the equations were checked against

Before any code, every equation above was evaluated literally by
`steps/tests/data/ccsd_dense.py`, a dense NumPy script over the fitted
integrals of PySCF's DF-RHF (`cderi` of the SCF's own fit, transformed to
its orbitals), on the skew water of `experimental/ccsd/water_skew.xyz` in
cc-pVDZ over cc-pVDZ-JKFIT from the tree's documents, with every electron
(5 occupied, 19 virtual, 116 aux) and with its core frozen (4 active);
its output is `steps/tests/data/ccsd_terms.json`. PySCF 2.14.0, one run
each:

| Checked | Every electron | Core frozen |
|---|---|---|
| The largest element of Δt at PySCF's converged t1, t2: singles; doubles | 4.2e-11; 2.6e-11 | 4.6e-11; 2.6e-11 |
| The largest element of Ω at the same: singles; doubles | 3.2e-11; 4.0e-11 | 3.5e-11; 4.0e-11 |
| The script's E_corr against PySCF's RCCSD, 15 turns each | 7.0e-12 Eh | 7.0e-12 Eh |
| Its start's E_corr against PySCF's `DFMP2` | 2.8e-17 Eh | 5.6e-17 Eh |
| The dressing block by block against `(1 − t) B_Q (1 + t)` whole | 6.7e-16 | 1.7e-16 |
| E_corr(MP2); E_corr(CCSD) | −0.204134614723; −0.213505645930 Eh | −0.201788443562; −0.211402880634 Eh |

E_scf is −76.026336311285 Eh. The terms' largest elements at the
converged amplitudes are 0.04 (A1, B1), 0.02 (D1), 0.12 (A2, the ladder
0.036), 0.04 (B2), 0.05 (C2), 0.006 (D2) and 0.09 (E2); a wrong factor or
sign on any term would leave a residual of its size, against the 4e-11
found. C1 is 2e-4, F̃'s occupied-virtual block being the dressing's alone.
The script's converged update is 1.4e-11 in the 2-norm, `‖t1‖` 0.0166
and `‖t2‖` 0.216.

Not checked by it: anything about batches, blocks, layouts or GPUs, which
are the phases' own cases.
