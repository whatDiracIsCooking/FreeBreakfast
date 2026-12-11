# Rust rebuild: the DF-CCSD energy

This page is the design of record for `[ccsd]`, the closed-shell DF-CCSD
correlation energy at a converged DF-RHF, over the SCF's own fit: its
decisions, its equations in three-index form and the three phases that
evaluate them, the step, the config, what it holds and the bars its tests
hold it to. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was, and names the issue that builds
each piece. It keeps what spans the pieces; each piece's spec is its own
rustdoc page. Each rule it states has a row in [`rules/cc.md`](rules/cc.md),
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
([`diagnostics.md`](diagnostics.md), "Scopes"), no trace needed: the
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

## Where the code goes

| Piece | Where |
|---|---|
| The crate, its kernels (the permute-add, the denominators' division) and the pairwise contraction | `fb-cc` (`cc/gpu`, over `cc/kernels/`), #3167; the dress phase's unpack and dressing kernels, #3225 |
| The dress phase | `cc/gpu/src/ccsd/dress.rs`, #3168 |
| The ladder phase | `cc/gpu/src/ccsd/ladder.rs`, #3169 |
| The residual phase, the update's division, the energy and the start | `cc/gpu/src/ccsd/residual.rs`, #3170 |
| The references over the same fit | `cc/gpu/tests/data/ccsd_reference.py` and `ccsd.json`, #3166 (moved from `steps/tests/data/` by #3645) |
| The iteration, its cut and its buffers | `cc/gpu/src/ccsd/iteration.rs`, moved from `steps/src/steps/ccsd/` by #3645; `cc/gpu/tests/ccsd_device.rs` over the committed MO stores of `cc/gpu/tests/data/eom_mo_store_reference.py`'s CCSD rows |
| The equations' dense check | `steps/tests/data/ccsd_dense.py` and `ccsd_terms.json`, #3165 |
| `[ccsd]`, the step, its files and the example | `fb-steps` (`steps/src/steps/ccsd/`), `examples/ccsd.toml`; `steps/tests/device/ccsd_device.rs`, `steps/tests/host/ccsd_host.rs`, #3173 |
| What it measured | "Measured" on this page, #3176 |
