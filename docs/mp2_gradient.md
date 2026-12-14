# Rust rebuild: the DF-MP2 gradient

This page is the design of record for `[mp2]` with `[gradient]`, the
analytic nuclear gradient of the closed-shell DF-MP2 energy
([`mp2.md`](mp2.md)) at a converged DF-RHF, frozen core included, over
the SCF's own fit. It is written before the code: it fixes every
normalisation the pieces share, the steps and what each holds, and the
bars, and names the issue that builds each piece. It keeps what spans the
pieces; each piece's spec is its own rustdoc page. Each rule it states
has a row in [`rules/mp2.md`](rules/mp2.md), "The DF-MP2 gradient".

## The decisions

| Question | Decision | Why |
|---|---|---|
| The config | `[mp2]` with `[gradient]`, reading the `[mp2]` table (`frozen_core`, `mem_per_gpu`), `[mp2_response]` (the Z-vector's `tolerance`) and `[gradient]`, whose `load` and `write` are MP2's `gradient`'s (`Gradient<Mp2>`; [`derivatives.md`](derivatives.md), "One registry row an instantiation") | No new method table and no new aux set: the steps read the SCF's `EriManager` ([`mp2.md`](mp2.md), "The energy"). A step's files are its own table's ([`step_files.md`](step_files.md), "Config"); the folded `[mp2_gradient]` is refused by name |
| The three-center term | One pass two over the total Γ, no HF fast path beside a general one. Pass two's store is `n_aux × n_occ × k` against a right factor of k columns, with a list of Coulomb pairs. The DF-RHF gradient is k = `n_occ` with one pair; this chain is k = `n_mo` with two | The gradient is linear in Γ, so `ssgeri3` is swept once. `df_gradient` as a step does not run in this chain |
| The density phase's walk | By occupied block I over every active orbital, not `I ≥ J` (#2664) | P_ij's share of a row needs the row's tiles against every block J together ("The amplitudes and the densities"), and a tile formed once is held by the one task that formed it. The `I ≥ J` walk forms a tile for one of its two rows, so the other's P_ij share wants it formed again, every ordered tile as this walk forms them, or held across tasks, the whole t, `n_act² n_vir²` doubles, 32.5 GiB at gly10. Its Γ_J written by two tasks would reduce as the pair phase's energies do, a share a block pair added on the host in pair order, but no flop is saved for it to serve. The only tile a row holds twice is in its own diagonal block, `w / (2 n_act)` of V's gemms, under 1 % of the phase at gly10's widths of 4 to 6. Each Γ_I is one task's and written once, so the result does not depend on the GPU count by construction |
| What the Lagrangian reads | AO B, in two passes of one call, with no `(ab\|Q)` store and not #2490's MO store | Reading the MO store where a run has built it is a later change |
| The reference | A central difference of PySCF's DF-RHF + `DFMP2` energy over the same fit, generated and committed; PySCF's unrelaxed and relaxed densities are the intermediates' references | It computes the same approximation ([`testing.md`](testing.md), "Correctness") |

## The equations

### Conventions

Everything is in the tree's conventions, those of
[`gradient.md`](gradient.md), "The equations", and [`mp2.md`](mp2.md),
"The energy": the metric M = (P|Q) = L Lᵀ, the fitted tensor
B = L⁻¹ (P|mn) with (mn|ls) = Σ_Q B_Q,mn B_Q,ls, the HF density
D = 2 C_occ C_occᵀ, and G(X) = J(X) − ½ K(X) over the fit for a symmetric
AO matrix X, `build_jk`'s.

The orbitals are the canonical DF-RHF ones in the order frozen, active
occupied, virtual. Indices: c a frozen orbital; i, j, k active occupied;
o, o′ any occupied, frozen or active; a, b virtual; p, q any orbital;
m, n AO; P, Q aux. The counts: `n_frz`, `n_act`, `n_occ = n_frz + n_act`,
`n_vir`, `n_mo = n_occ + n_vir`, `n_ao`, `n_aux`. **`n_occ` here counts
the frozen orbitals**, as it does in [`gradient.md`](gradient.md);
the `n_occ` of `B_ia`'s shape in [`mp2.md`](mp2.md) is this page's
`n_act`. C_frz, C_act, C_occ, C_vir and C are the matching column blocks.

A one-particle density P below is the **correction to D**, in the MO
basis unless it carries AO indices, normalised as D is: the energy's
first-order change with a one-electron operator h is `Σ_pq P_pq h_pq`,
and the total density of the MP2 state is D + C P Cᵀ. PySCF's
`make_rdm1` returns the same matrices plus the HF 2 on each occupied
diagonal element.

### The amplitudes and the densities

With `B_Q,ia = (C_actᵀ B_Q C_vir)_ia`, the slab `mp2_pairs` holds
([`mp2.md`](mp2.md), "The two phases"):

```text
(ia|jb) = Σ_Q B_Q,ia B_Q,jb            Δ_ij^ab = ε_i + ε_j − ε_a − ε_b
t_ij^ab = (ia|jb) / Δ_ij^ab            T̃_ij^ab = 2 t_ij^ab − t_ij^ba
E_corr  = Σ_ijab T̃_ij^ab (ia|jb)

P_ij = −2 Σ_kab t_ik^ab T̃_jk^ab        P_ab = 2 Σ_ijc t_ij^ac T̃_ij^bc
Γ_Q,ia = Σ_jb T̃_ij^ab B_Q,jb
```

- **Γ's identity with the energy has the factor 1**:
  `Σ_Qia Γ_Q,ia B_Q,ia = E_corr`. Γ is contracted with the unfitted B
  here, and it is unfitted itself: `L⁻ᵀ` is applied to it only in the
  gradient's store ("The store").
- **Γ is laid out as `B_ia`**: `n_aux × n_vir × n_act`, element
  `(Q, a, i)` at `Q + n_aux (a + n_vir i)`.
- **The unrelaxed density is P_ij and P_ab alone**: `n_act × n_act` and
  `n_vir × n_vir`, both symmetric, P_ij negative and P_ab positive
  semidefinite, and `tr P_ij + tr P_ab = 0`. It has no block between a
  frozen and an active orbital and none between occupied and virtual.
  That is PySCF's `make_rdm1_unrelaxed`.
- **t follows from T̃**: `t_ij^ab = (2 T̃_ij^ab + T̃_ij^ba) / 3`, so a
  phase that turns V into T̃ in place keeps what P needs.
- **P_ij is not a block pair's share.** P_ab and Γ_I are sums over one
  tile `V_IJ` at a time. P_ij carries three occupied indices: with the
  row block's orbital the summed one,
  `P_jj′ −= 2 Σ_{k ∈ I} Σ_ab t_kj^ab T̃_kj′^ab`, j and j′ over every
  active orbital, which needs the tiles of row I against j's block and
  against j′'s together. So block I's task holds its row,
  `V_I = B_Iᵀ B`, `(w n_vir) × (n_act n_vir)`, formed a column block at a
  time where `B_ia` is streamed, and its shares of P_ij, P_ab and Γ_I
  are all reductions of that row ("What it holds").

### The Lagrangian

Γ is contracted with every block of B it meets through one call, two
passes over AO B, each back-transforming one index of Γ:

```text
Λ°_mi = Σ_Q Σ_n B_Q,mn (Σ_a Γ_Q,ia C_na)      n_ao × n_act
Λᵛ_ma = Σ_Q Σ_n B_Q,mn (Σ_j Γ_Q,ja C_nj)      n_ao × n_vir

Y^vo_ai = (C_virᵀ Λ°)_ai = Σ_bQ B_Q,ab Γ_Q,ib      n_vir × n_act
Y^oo_oi = (C_occᵀ Λ°)_oi = Σ_aQ B_Q,oa Γ_Q,ia      n_occ × n_act
Y^ov_oa = (C_occᵀ Λᵛ)_oa = Σ_jQ B_Q,oj Γ_Q,ja      n_occ × n_vir
Y^vv_ba = (C_virᵀ Λᵛ)_ba = Σ_jQ B_Q,bj Γ_Q,ja      n_vir × n_vir
```

**One pass is not enough.** Λ° gives the `(ab|Q)` term and the
occupied-occupied one, but the term of Γ against `(ij|Q)`, Y^ov, has
Γ's virtual index free and cannot be read off Λ°. Λᵛ is the same call
with the two blocks exchanged: a slab `n_aux × n_r × n_l`, the factor of
its `n_r` columns that are back-transformed, and `n_ao × n_l` out. For
Λᵛ the slab is Γ with its indices exchanged, element `(Q, j, a)` at
`Q + n_aux (j + n_act a)`, a transposed host copy.

**The frozen-active block** of the density follows from Y^oo's frozen
rows, and is zero with no frozen orbital:

```text
P_cj = P_jc = 2 Y^oo_cj / (ε_j − ε_c)
```

Let P⁰ be the unrelaxed density with this block added, its
occupied-occupied part `n_occ × n_occ`, and `P⁰_AO = C P⁰ Cᵀ`. **The
Lagrangian is the Z-vector's right-hand side**, `n_vir × n_occ`:

```text
ℓ_ai = −2 Y^vo_ai + 2 Y^ov_ia − 2 [C_virᵀ G(P⁰_AO) C_occ]_ai
```

Its three-index part is the first two terms, its separable part the
third, one `build_jk` over P⁰_AO. **The frozen-core rows** are the
columns i = c: Y^vo has no such column, so
`ℓ_ac = 2 Y^ov_ca − 2 [C_virᵀ G(P⁰_AO) C_frz]_ac`.

`P⁰_AO` is passed to `build_jk` whole, one dense density: its
virtual-virtual part's factor would have `n_vir` columns, nearly
`n_ao`, so K from a factor costs what K from the matrix does, and the
occupied-occupied part, the frozen-active block included, rides in the
same matrix at no further product. (That part alone is
`L C_occᵀ + C_occ Lᵀ` with `L = ½ C_occ P⁰_oo`, the shared-factor form
of [`hessian.md`](hessian.md), "Both response densities are one factor
against C_o".)

Two identities hold at exact amplitudes and are checks, not definitions:
`2 (Y^oo_ij − Y^oo_ji) = −(ε_i − ε_j) P_ij` among the active orbitals,
and `2 (Y^vv_ab − Y^vv_ba) = −(ε_a − ε_b) P_ab`. Neither is used to form
P: both divide by a gap that a degenerate pair makes zero.

### The Z-vector

One right-hand side against the CPHF's operator
([`hessian.md`](hessian.md), "The equations", "The solver"), unchanged:

```text
M z = ℓ
(M z)_ai = (ε_a − ε_i) z_ai + [C_virᵀ G(D_z) C_occ]_ai
D_z = 2 (X + Xᵀ),   X = C_vir z C_occᵀ
```

z is `n_vir × n_occ`, over every occupied orbital, the frozen ones
included. **The relaxed density** P is P⁰ plus the occupied-virtual
block, with the factor 1:

```text
P_ai = P_ia = z_ai          P_AO = C P Cᵀ          D_rel = D + P_AO
```

That is PySCF's `make_rdm1_relaxed` less the HF part, and
`tr(P_AO S) = 0`.

**With `[eri] fp32_copy` the early sweeps are fp32.** The solve's
products are then `build_jk`'s fp32 pass while the recurrence residual is
above `1e-7 ‖ℓ‖`, for at most half the sweeps allowed; then the recurrence
restarts from z with one fp64 product, `r = ℓ − M z`, and every later
pass, the true residual's among them, is fp64 (`recipes/gpu/src/pcg.rs`,
"fp32 sweeps, then fp64 from a restart"). An fp32 product's error enters
the recurrence's residual as drift, which the restart discards, so what
the solve stops on and the residual it returns are the fp64 recurrence's,
and the bars ("The bars") are the fp64 solve's: a bound early or late
costs sweeps, never the result. Without the key every pass is fp64. The
DF-RHF Hessian's CPHF shares the solver and, on its fitted passes, the
bound ([`hessian.md`](hessian.md), "The solver"). Why 1e-7 is "What a run measured"; the solve
reports its fp32 sweeps (`Mp2ResponseOutput::fp32_sweeps`, the report's
line).

### The energy-weighted density

The MP2 part X of the energy-weighted density, symmetric, in the MO
basis, with Y^oo read as `n_occ × n_occ`, its frozen columns zero:

```text
X_oo′ = Y^oo_oo′ + Y^oo_o′o + ½ (ε_o + ε_o′) P_oo′ + 2 [C_occᵀ G(P_AO) C_occ]_oo′
X_ab  = Y^vv_ab + Y^vv_ba + ½ (ε_a + ε_b) P_ab
X_ai  = X_ia = 2 Y^ov_ia + ε_i z_ai

W = 2 C_occ diag(ε_occ) C_occᵀ + C X Cᵀ
```

W is the total: its first term is the HF gradient's W. `G(P_AO)` is at
the **relaxed** density, so it is `G(P⁰_AO)`, which the Lagrangian
formed, plus one more `build_jk` over z's block,
`C_vir z C_occᵀ + C_occ zᵀ C_virᵀ`, one left factor `C_vir z` against
C_occ.

### The gradient

Six terms, each `n_atom × 3` in hartree/bohr, the DF-RHF gradient's
with the densities replaced:

```text
dE/dR = Σ D_rel dT + Σ D_rel dV − Σ W dS
      + Σ Γ d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
```

The one-electron terms are `fb-integrals-host`'s at D_rel and W, and
dV_nn is unchanged. The two-electron terms go through the store.

### The store

`n_occ` is every occupied orbital and k = `n_mo`; the right factor is C,
the left one C_occ. With the fitted occupied-by-orbital slab
`c_Q,ip = (L⁻ᵀ T)_Q,ip`, `T_Q,ip = (C_occᵀ B_Q C)_ip`, and D̄ in the MO
basis, the unit matrix on the occupied block plus P (half the HF density
D in the MO basis, plus P with the factor 1; not `½ D_rel`, whose P part
is halved):

```text
S_Q,ip = Σ_q c_Q,iq D̄_qp − 2 (L⁻ᵀ Γ)_Q,ip        the last term for i active, p virtual

its occupied block   S_Q,io = c_Q,io + Σ_o′ c_Q,io′ P_o′o + Σ_a c_Q,ia z_ao
its virtual block    S_Q,ia = −2 (L⁻ᵀ Γ)_Q,ia + Σ_o c_Q,io z_ao + Σ_b c_Q,ib P_ba

Γᴷ_P,mn = −2 Σ_i Σ_p S_P,ip C_mi C_np
Wᴷ = ½ (S cᵀ + c Sᵀ),   (S cᵀ)_PQ = Σ_ip S_P,ip c_Q,ip
```

- **The layout**: `n_aux × n_occ × k`, element `(Q, i, p)` at
  `Q + n_aux (i + n_occ p)`, the occupied index inner, as the fitted
  pairs' store is today. Γ_ia goes into it transposed.
- **The scale is the HF gradient's**: Γᴷ is the store against the two
  factors times −2, `2 s` at s = −1. Γᴷ need not be symmetric in m and
  n: `ssgeri3` reads both orders of a cell.
- **The DF-RHF gradient is the case k = `n_occ`**: P = 0 and Γ = 0 leave
  `S = c_Q,ij`, the fitted occupied pairs, `Γᴷ` and `Wᴷ = c cᵀ` of
  [`gradient.md`](gradient.md), "The equations".
- **The fit is linear, so the store is fitted once.** With
  `S⁰_Q,ip = Σ_q T_Q,iq D̄_qp − 2 Γ_Q,ip`, the store is `S = L⁻ᵀ S⁰` and

  ```text
  Wᴷ = W[S⁰, T],     W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹
  ```

  `W[A, B]` is the weight the fit over a caller's store leaves, a store
  A and a partner B of the same shape, with no other factor; the
  caller's scale is in A. By linearity the MP2 part alone is
  `W[−2 Γ_ia, B_ia]`, over `n_act n_vir` columns.
- **`S⁰`'s first term and T are two calls of `EriManager::transform`**,
  the k-column factor on the left and C_occ on the right, which is this
  layout: `C D̄` for the first, C for T. `mp2_pairs`' `B_ia` cannot
  stand in: it has no frozen rows.

**The Coulomb pairs** are two, each a fitted vector against a density.
With `d = L⁻ᵀ B vec D`, the HF gradient's, and `d_rel = L⁻ᵀ B vec D_rel`:

```text
Γᴶ = d ⊗ vec D_rel + (d_rel − d) ⊗ vec D
Wᴶ = ½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)

Γ = Γᴷ + Γᴶ          W_PQ = Wᴷ + Wᴶ
```

`EriManager::gradient_stores` is the sequence from S⁰ on: the fit,
`Wᴶ = −½ Σ_i sym(d_i ⊗ e_i)` over the pairs, each pair's d_i beside
the fitted vector e_i of its own density (`d_rel` beside `(d, D_rel)`,
`d` beside `(d_rel − d, D)`), sym the two orders' average, and pass two.

`u = B vec D_rel` needs AO B, since D_rel has a virtual-virtual block:
it is pass one's gemv at a second Coulomb density. `d` is also
`2 Σ_o c_Q,oo`.

With `[gradient] terms`, the pass is split as the HF gradient's is and
the names keep their meaning by where a term is launched: `coulomb` is
Γᴶ's three-center term plus `Σ Wᴶ d(P|Q)`, `exchange` the store's plus
`Σ Wᴷ d(P|Q)`, the MP2's Γ in it; `kinetic`, `potential` and `overlap`
are at D_rel and W.

## Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

After the SCF and `mp2_pairs` ([`mp2.md`](mp2.md), "Steps"). The
density phase's rows hold every `(ia|jb)` the pair phase forms, so
`mp2_density` takes the pair energies from them (#2740). For
an orbital i of a row and a column block J, once the gemm has written
i's tiles against J and before they turn into T̃, `fb-mp2`'s
`pair_energies` kernel at a block of one orbital reduces those of
J's orbitals `j ≤ i`: `n_vir × (nj n_vir)` at leading dimension `n_vir`,
the kernel's own layout of a block pair. Each pair `i ≥ j` is written
once, by the GPU whose block holds i, into its own `n_act × n_act × 2`
buffer; the host gathers them by pair (`DensityPhase::gather`) and adds
them in `mp2`'s one order (`fb_mp2::sum`), whatever the GPU count.

`mp2` is planned with `[mp2]` here too, and reads `mp2_density`
optionally ([`step.md`](step.md), "Reads and the optional
read"): where `mp2_density` walked the pairs, `mp2` copies the pair
energies and their sums from its `Output` and walks none, its report
saying so; where `mp2_density` loaded, which reads no energy, `mp2`
walks them as under `[mp2]`. The chain walks the pairs
once. `mp2` alone reports the energy and writes `mp2.json` and
`pair_energies.npy` under `[mp2] write`, and `[mp2] load` is its own
load, as under `[mp2]`; `mp2_density` writes and loads its three files
alone (#2910). `mp2`'s `mem_budget` does not learn whether its read is
planned, so it charges its pair phase's scratch either way, as
the SCF's `df_gradient` charges its pass for the case without the store; the
phase runs after `mp2_density`, beside the chain's later steps:

```text
scf ─ mp2_pairs ─ mp2_density ─ mp2_lagrangian ─ mp2_response ─┬ df_gradient ─────────────────────┬ mp2_gradient
                              └ mp2                            └ densities ─ one_electron_gradient ┘
```

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `mp2_density` | The density phase of `fb-mp2` on every GPU, under every GPU's lock, cut from `[mp2] mem_per_gpu`: the blocks I dealt as `PairPhase::run_share` deals block pairs, P_ij and P_ab added on the host in block order, the pair energies gathered by pair and summed | Γ_ia, P_ij, P_ab; the pair energies and their sums, which `mp2` takes | #2593, #2597, #2740, #2910 |
| `mp2_lagrangian` | `fb_mp2::Lagrangian::run`: Λ° and Λᵛ under the manager's lock, the four Y, the frozen-active block, one `build_jk` over P⁰_AO, ℓ | ℓ, P⁰, `G(P⁰_AO)`, Y^oo, Y^ov, Y^vv | #2594, #2597 |
| `mp2_response` | `fb_mp2::x_without_z` on the host; `M z = ℓ` on gpu0 under the manager's lock by `fb_recipes::pcg` and the CPHF's operator, one column from zero; one `build_jk` over z's block; P_AO and W by `fb_mp2::relaxed_densities`, P in the MO basis by `fb_mp2::relaxed_mo` | z, P_AO, W, the true residual, the sweeps | #2592, #2598 |
| `df_gradient` | `DfGradient<Mp2>` ([`derivatives.md`](derivatives.md), "Two slots"), `fb_mp2::DfGradient::run`: the two transforms, S⁰, the fit and `W[S⁰, T]`, d and d_rel, pass two once over the total Γ | The three-center term, W_PQ | #2595, #2596, #2599, #3931 |
| `densities` | `Densities<Mp2>`, a gpu0 step with no lock: D_rel = D + P_AO and `mp2_response`'s W, on the host and uploaded to gpu0 | D_rel, W | #3930 |
| `one_electron_gradient` | `OneElectronGradient<Mp2>`, the property's one host step: the one-electron terms at `densities`' D_rel and W, by `fb_integrals_host::df_gradient::one_electron_terms`, beside the DF pass | The four terms | #3930 |
| `gradient`, `Gradient<Mp2>` | A host step, the blanket sum (`docs/derivatives.md`, "The property steps"): `Σ W_PQ d(P\|Q)` and the sum with `one_electron_gradient`'s terms, by `fb_integrals_host::df_gradient`; its hook the Z-vector's residual | The gradient, its terms | #2599, #3930, #3934 |

The SCF's `DfGradient<Scf>` does not run in this chain: it is the k =
`n_occ` case.

## Config

`[mp2]` with `[gradient]` is the chain above; with `[scf.stability]`,
the SCF's stability check too; with `[multipoles]`, the multipole moments
of the SCF's density and of the relaxed one, `D + P_AO`, from the same
moment matrices after `mp2_response` (`multipoles.json`'s `scf` and `mp2`
records, [`step_files.md`](step_files.md), "Files"). `[mp2]` has no
relaxed density, and its `multipoles.json` holds the SCF's record alone. It reads `[mp2]` ([`mp2.md`](mp2.md),
"Config"), `[mp2_response]`, the `mp2_response` step's, and `[gradient]`'s
`terms`, `load` and `write` ([`gradient.md`](gradient.md), "Config"):

| Key | Default | Meaning |
|---|---|---|
| `[mp2_response] tolerance` | 1e-10 | The Z-vector's stopping rule, an absolute bound on the recurrence's residual norm, as the CPHF's is |

Setup refuses what `[mp2]` and `[scf]` with `[gradient]` refuse, a
`[mp2_response] tolerance` that is not positive, `InvalidConfig` naming
the key. `[mp2] response_tolerance`, where the key was, is
refused by name at its line, saying it is `[mp2_response] tolerance`
now ([`step.md`](step.md), "A key lives with its step"). Each of the five steps has its `[<step>]` table of `load`
and `write`, the sum's `[gradient]`; MP2's `gradient` writes `gradient.npy` and `gradient.json` as
the RHF gradient does ([`gradient.md`](gradient.md), "What a run
writes"), with the response's residual beside the SCF's as
`response_residual`, and the other four steps' files are off by default.
A write of MP2's `df_gradient` or a load of either gradient step beside
`[gradient] terms` is refused when it is budgeted, as the SCF's
`df_gradient`'s is: the files hold the fused terms.

## What it holds

In doubles, of 8 bytes. `w` is the density phase's block width and `r` an
aux batch's rows.

| Step | On the host | On a GPU |
|---|---|---|
| `mp2_density` | Γ_ia, `n_aux n_act n_vir`, charged whole and refused by name when it and `B_ia` together pass the host cap; P_ij `n_act²`, P_ab `n_vir²`, and every block's share of the two until they are added in block order, `n_act² + n_vir²` a block, `n_act / w` blocks; the pair energies, `2 n_act²` | Within `[mp2] mem_per_gpu`, the same on every GPU: `B_ia` whole or two blocks of it; Γ_I, `n_aux w n_vir`; the row `V_I`, `w n_act n_vir²`; P_ij and P_ab; the orbital energies. The least is `fb-mp2`'s own function, at w = 1. Beside it the GPU's pair energies, `2 n_act²`, and their pinned end |
| `mp2_lagrangian` | Γ transposed, `n_aux n_act n_vir`, for Λᵛ's pass, refused by name when the three slabs pass the host cap; Λ° `n_ao n_act` and Λᵛ `n_ao n_vir`; the four Y; P⁰ and `G(P⁰_AO)`, `n_ao²` each; ℓ `n_vir n_occ` | The pass's batches, tenants of the ERI buffer: `r (n_col + n_ao² + n_r n_l + n_ao n_l)`, widest at Λᵛ, `n_l = n_vir`; the `build_jk`'s; on gpu0 the back-transforms of P⁰ and G, `4 n_ao² + n_vir n_occ` |
| `mp2_response` | z, `n_vir n_occ`; P in the MO basis, P_AO and W, `n_ao²` each | On gpu0: the CPHF's system at one column, its left factor and `G C_occ`, `n_ao n_occ` each, one J/K sum of `n_ao²`, the diagonal and the solver's four vectors, `n_vir n_occ` each; and the assembly's, read once at the end: ℓ and z; P_AO, `G(P⁰_AO)`, X, `C X` and W, `n_ao²` each; `C_occ diag(ε)`, `C_occᵀ G C_occ` and `C_occ` times it |
| `df_gradient` | S⁰, then the store, and T: `n_aux n_occ n_mo` each, charged and refused past the host cap with B_ia, Γ_ia and its transposed copy; W_PQ `n_aux²`; d and d_rel, `n_aux` each; where the Hessian's sum requests the cross sides (`Terms::cross_sides`), the two slabs grow to `2 n_aux n_occ n_mo + n_aux n_act n_vir` each, holding the sides c and `L⁻ᵀ T D̄`, with d′, `n_aux`, which `df_hessian` reads ([`mp2_hessian.md`](mp2_hessian.md), "What it holds") | The transforms' and pass two's batches in the ERI buffer, a batch of pass two `r (n_col + n_ao² + n_ao n_occ + n_occ n_mo)`, Y `r n_ao n_occ` since the right factor is contracted first; the fit's chunk; what `three_center_scratch` gives at the two Coulomb pairs past `fit_scratch`'s, which no k moves; on gpu0 beside them D̄, `C D̄` and D_rel, `n_ao²` each, and D̄'s and D_rel's pinned ends; where the cross sides are requested, `C D̄` and D′ kept on gpu0, `n_ao²` each, `C D̄` formed there as the first transform's left factor, the scratch then holding none, and D′'s pinned end |
| `densities` | D_rel and W, `n_ao²` each, and their pinned staging | On gpu0 D_rel and W, `n_ao²` each |
| `one_electron_gradient` | The four terms, `3 n_atom` each | Nothing |
| `gradient` | The terms, `3 n_atom` each | Nothing |

The `eri` step makes the ERI buffer at the largest least of the plan's
calls: the transform at the blocks `n_mo` by `n_occ`, the Lagrangian's
pass at `n_l = n_vir`, the fitted Coulomb vector, the fit's column of the
store and of its partner, `2 n_aux` doubles, and pass two at k = `n_mo`.
A set `[eri] mem_per_gpu` under any of them is refused when its step is
budgeted, `Unsupported` naming the key, unless setup's own least, the J/K
pass's, is larger and refuses it first, as it does on water.

## What the HF gradient's issues leave open

Three changes to the DF-RHF gradient were made beside this milestone,
two built and one counted and not built. Each leaves the general store
reachable:

- **#2582, the fit over packed occupied pairs.** The packed fit is the
  HF block's alone: only at k = `n_occ` is the store symmetric in its
  two orbital indices. The fit over a caller's store stays over
  rectangular columns.
- **#2583, A and u from the MO store.** This chain reads neither A nor
  an occupied u: T comes from the transform and u is taken at D_rel,
  whose virtual-virtual block no occupied store holds. Pass one's gemv
  over AO B stays callable at a caller's density.
- **#2584, pass two's cells screened by Γ, not built.** The bounds a
  screen could form drop under a tenth of `ssgeri3`'s time
  ([`gradient.md`](gradient.md), "The screen"), so pass two screens no
  cell beyond the build's, here as for the DF-RHF gradient.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The cases are the
energy's four of water in cc-pVDZ with every electron and with its core
frozen, the ammonium cation, and carbon monoxide in cc-pVTZ with both
cores frozen, the SCF at 1e-12 Eh and a commutator of 1e-10.

| Held | Bar | From | Issue |
|---|---|---|---|
| The references: the central energies against `mp2.json`'s; the two plain differences, h = 1e-3 and 2e-3 bohr, against each other; the Richardson gradient's sum over atoms, per axis | 1e-9 Eh; 2e-6 hartree/bohr; 1e-8 | that file's bar; the second-order truncation between the two steps, `h² \|f‴\| / 2` at h = 1e-3 bohr with carbon monoxide's third derivative of 2.12 Eh/bohr³, about 1.1e-6; the energy's noise over h times the atom count | #2591 |
| Γ, P_ij and P_ab on a seeded `B_ia` against the host's sums, and `Σ Γ B` against `PairPhase`'s E_corr, in every regime and on two logical GPUs | `o² v² ε` times each array's largest element | the pair sum's worst-case rounding | #2593 |
| Λ against the host's sum, at every placement | `n_aux n_ao ε` times its largest element | the two gemms' rounding over the aux sum | #2594 |
| The three-center term at a seeded store of k = `n_mo` and two Coulomb pairs against the sum of its pieces; the narrowest batch; two logical GPUs | 1e-11 hartree/bohr | `√N ε` of the atomic adds | #2595 |
| The fitted store against the host's solve; `W[A, B]` against the host's product | `n_aux ε κ(L)` times its largest element; the same times the columns | the triangular solve's conditioning; the chunk and GPU comparison's `m ε max\|W\|` holds for a store correlated with its partner, the shape of `S⁰ = T D̄ − 2Γ`, and not for an independent pair, whose W elements are cancelling sums (an independent seed measured 7.2e-12 against 5.0e-12), so its case seeds a correlated one | #2596 |
| The unrelaxed density in the AO basis against PySCF's; `tr P_ij + tr P_ab`; ℓ against the host's dense formula | 1e-8; 1e-10; `n_aux n_ao ε` times its largest element | the orbitals' first-order error over a denominator of order 0.1 Eh | #2597 |
| The relaxed density in the AO basis against PySCF's; the true residual | 1e-8; 1e-9 | the unrelaxed one's bar, the solve's 1e-10 under it; ten times the tolerance | #2598 |
| The gradient against the Richardson references; its sum over atoms, per axis; the six terms against the total; the narrowest batches and two logical GPUs against the plain run | 1e-7 hartree/bohr; 1e-8; 1e-13; 1e-11 | the references' own error; translational invariance by the arithmetic alone ([`gradient.md`](gradient.md), "Which centre is derived"); the adds' rounding | #2599 |

**PySCF's relaxed density needs its solver's floor lowered.** Its CPHF
goes through `lib.krylov`, which stops when a new direction's squared
norm is under `lib_linalg_helper_dsolve_lindep`, 1e-13 by default,
whatever `cphf_tol` asks: on water the occupied-virtual block is then
1.2e-7 off at every `cphf_tol` from 1e-8 to 1e-14, above the 1e-8 bar.
With the floor lowered (1e-26 here, read from the file
`PYSCF_CONFIG_FILE` names; the generator passes `lindep = 1e-30`) and
`cphf_tol` at 1e-12, it is this page's z to 6e-13. The reference's
generator sets both.

**The installed PySCF has no analytic DF-MP2 gradient** (2.14.0: both
`nuc_grad_method`s raise `NotImplementedError`), so the Richardson
central difference is the only gradient reference.

**The committed densities are this page's `C P Cᵀ`, factor 1, same
sign.** The generator writes the MP2 correction alone, PySCF's total
less the 2 on each occupied diagonal element, spin-summed and symmetric,
in the AO basis in the tree's normalisation (PySCF's divided by the
contraction norms `d_m d_n`):

- the unrelaxed array is `C_act P_ij C_actᵀ + C_vir P_ab C_virᵀ`, with
  no frozen-active and no occupied-virtual block;
- the relaxed array is `P_AO = C P Cᵀ`: that, plus the frozen-active
  block, plus z. PySCF adds half its `zvo` to each triangle and half its
  `L_fi / (ε_f − ε_i)` to each: `z_ai` here is that half, the element
  itself, and `P_cj` likewise.

## What the equations were checked against

Before any code, every equation above was evaluated literally by a dense
NumPy script over PySCF's integrals, on a skew water in cc-pVDZ over
cc-pVDZ-JKFIT with no, one and two orbitals frozen. One run each:

| Checked | Found |
|---|---|
| `Σ Γ B − E_corr`; `tr P_ij + tr P_ab`; E_corr against PySCF's `DFRMP2` | 1e-16; 4e-17; 4e-16 Eh |
| The four Y from Λ° and Λᵛ against the dense MO formula; the two identities | 4e-16; 7e-16 |
| The unrelaxed density against `make_rdm1_unrelaxed`; the relaxed one against `make_rdm1_relaxed` with the solver's floor lowered | 2e-16; 4e-14 |
| The store's blocks against the one fit; Wᴷ against its HF, separable and MP2 parts | 2e-14; 2e-14 |
| The k = `n_occ` case against PySCF's `df.grad.rhf` | 4e-15 hartree/bohr |
| The gradient against a Richardson central difference, h = 1e-3 and 2e-3 bohr, of the DF-RHF + DF-MP2 energy over the same fit; its sum over atoms | 1.4e-10, 1.8e-10 and 2.5e-10 hartree/bohr at no, one and two frozen; 1e-14 |

Not checked by it: anything about batches, blocks, layouts in memory or
GPUs, and the `terms` split, which are the pieces' own cases.

## What a run measured

gly5 and gly10 in cc-pVDZ / cc-pVDZ-JKFIT, `[mp2]` with `[gradient]`
with `sync_stages = true` and the core frozen, the release binary on the
RTX 3080 (sm_86, 10 GB, `devices = [0]`) and 4 host threads, one run
each, on 2026-12-05; not held to a bar. `[eri]` at its defaults; `[scf]`
loosened to stop after 4 iterations (`energy_tolerance` 0.3 and 0.6,
`commutator_tolerance` 10), since the steps' cost depends on the sizes
and on B, not on how far the SCF converged. Times are each step's `run`
from `timing.json` and its share of execute mode's 28.09 s and
461.12 s; the steps run one at a time on the one card. Bytes are the
plan's, from `budget.txt`: a step's `Output` on the host and its scratch
on the device. The lambda passes, the transforms and pass two are tenants
of the ERI buffer, `eri`'s, which also holds the resident rows of B.
`steps/tests/device/mp2_gradient_scopes_device.rs` holds the scopes' rows.
The table predates the stages of `fb-mp2`'s pair and density phases
(`rows`, `pairs` and `energies`; `rows`, `pairs`, `amplitudes`, `gamma`,
`densities` and `download`), which now split `mp2`'s and `mp2_density`'s
rows by GPU (#2667); `steps/tests/device/mp2_phase_scopes_device.rs` holds them.

**gly10's row predates the order of `mp2` and `mp2_density`.** When it
was made nothing ordered the two steps, so their scratch, 1.98 GiB and
1.99 GiB, each cut from `[mp2] mem_per_gpu`'s 2 GiB, sat side by side
([`memory.md`](memory.md), "Step scratch"), and the plan at the
defaults was refused: 5.32 GiB on the device against the card's default
cap of 4.91 GiB. gly10's row is therefore at `[mp2] mem_per_gpu =
1.5 GiB`, with 367 of B's 3606 rows resident; the host held 18.86 GiB,
far under its cap. With `mp2_density` reading `mp2` (#2666) the two
packed at one offset, 1.99 GiB of device scratch, and gly10 budgeted at
the defaults; #2740 then dropped `mp2` from the chain, so
`mp2_density`'s scratch was the one phase's, and #2910 plans it again
after `mp2_density`, its pair phase's scratch charged but no walk run
("Steps"). gly5 is at the defaults, 1511
of its 1861 rows resident. Both rows predate #2740: `mp2`'s is the pass
it dropped.

| | gly5 | gly10 |
|---|---|---|
| Atoms; nao / naux | 38; 379 / 1861 | 73; 734 / 3606 |
| Frozen / active occupied / virtual | 21 / 59 / 299 | 41 / 114 / 579 |
| Pair and density blocks; B_ia | 32 and 40; resident | 19 and 4; streamed |
| Z-vector sweeps | 21 | 22 |
| Execute mode | 28.09 s | 461.12 s |

| Step | gly5 | | | gly10 | | | gly10's plan: host; device |
|---|---|---|---|---|---|---|---|
| `eri` | 1.02 s | 3.6 % | | 10.23 s | 2.2 % | | 6.53 GiB, B's rows off the card; 1.11 GiB of `Output`, the ERI buffer, 319 MiB of scratch and the 757 MiB remainder of resident rows |
| `scf`, 4 turns; a turn's `contract` | 1.52 s; 0.36 s | 5.4 % | | 11.97 s; 2.94 s | 2.6 % | | 8.23 MiB; 8.23 MiB of `Output` and 116 MiB of scratch |
| `mp2_pairs` | 0.24 s | 0.9 % | | 3.75 s | 0.8 % | | 1.77 GiB; none of its own |
| `mp2` | 1.51 s | 5.4 % | | 37.17 s | 8.1 % | | 203 KiB; 1.49 GiB of scratch |
| `mp2_density` | 6.73 s | 24.0 % | | 178.89 s | **38.8 %** | | 1.85 GiB; 1.33 GiB of scratch |
| `mp2_lagrangian` | 1.87 s | 6.6 % | | 26.85 s | 5.8 % | | 1.79 GiB; 17 MiB of scratch |
| `mp2_response` | 10.46 s | **37.2 %** | | 142.95 s | **31.0 %** | | 13 MiB; 34 MiB of scratch |
| `df_gradient` under `[mp2]` | 4.43 s | 15.8 % | | 48.93 s | 10.6 % | | 6.21 GiB; 303 MiB of scratch |
| `mp2_gradient` | 0.72 s | 2.6 % | | 4.10 s | 0.9 % | | 1.71 KiB and 4.11 MiB pinned; none |
| The RHF gradient's `df_gradient`, beside it | 1.49 s | | | 11.86 s | | | |

The RHF row is `[scf]` with `[gradient]` on the same card: gly5's a run
of this binary under the same config, gly10's
[`gradient.md`](gradient.md), "The batch's width" (after, 1600 rows
resident). gly5's host bytes are about an eighth of gly10's (2.52 GiB in
all) and its device scratch is the two MP2 phases' 2 GiB grants, 2.91 GiB
packed.

Each step's scopes, gly5 then gly10:

| Step, scope | gly5 | gly10 |
|---|---|---|
| `mp2_lagrangian`: `transpose`, Γ on the host | 0.02 s | 0.15 s |
| `lambda occupied`, Λ° | 0.21 s | 3.71 s |
| `lambda virtual`, Λᵛ | 0.60 s | 8.96 s |
| `projections`, the four Y on the host | 0.03 s | 0.24 s |
| `separable`, P⁰_AO up, its `build_jk` (`contract` 1.00 s, 13.80 s) and ℓ's part down | 1.00 s | 13.80 s |
| `mp2_response`: `solve`, its J/K passes (`contract` ×22, ×23) | 10.01 s | 136.98 s |
| `assembly`, z's block's pass, P_AO and W | 0.45 s | 5.97 s |
| MP2's `df_gradient`: `densities`, D̄ and D_rel up, `C D̄` | 0.00 s | 0.00 s |
| `transforms`, S⁰'s first term and T | 1.56 s | 21.75 s |
| `gamma`, −2 Γ into S⁰ on the host | 0.02 s | 0.14 s |
| `fit` (`trsm` 0.60 s, 7.78 s; `product` 0.55 s, 6.85 s) | 1.32 s | 15.87 s |
| `coulomb`, d, d_rel and Wᴶ | 0.10 s | 2.04 s |
| `pass two` (`gamma` 0.25 s, 3.83 s; `launches` 1.07 s, 4.68 s) | 1.41 s | 9.09 s |
| `mp2_gradient`: `one-electron terms`, since #3930 the `one_electron_gradient` step's run, beside the DF pass | 0.70 s | 4.05 s |
| `mp2_gradient`: `metric terms` | 0.02 s | 0.05 s |

What the tables say:

- **The two largest shares are the density phase and the Z-vector**,
  together 61 % of gly5 and 70 % of gly10. The density phase grows the
  faster, as `o² v² n_aux`: from 24.0 % to 38.8 %.
- **The density phase runs at the card's fp64 rate.** Its gemms at gly10
  are about 6.8e13 flops, two `o² v² n_aux` products (V and Γ) and the
  densities' `o² v³`, in 178.9 s: 0.38 TFLOP/s, the rate the prototype's
  pair phase reached on this card ([`mp2.md`](mp2.md), "Measured"). Only fewer flops move it. The `I ≥ J` walk
  does not: P_ij needs each row's tiles together, so it would form V's
  tiles again ("The decisions", #2664). The pair energies are now taken
  from its rows rather than from a second pass over the same `(ia|jb)`,
  which drops `mp2`'s 8.1 % (#2740; its scratch, dropped with it, is
  charged again since #2910, "Steps").
- **The Z-vector's pass cost twice the SCF's.** 23 passes of 5.95 s at
  gly10 against the SCF turn's 2.94 s, 1.26× at gly5; the CPHF's density
  is a left factor against C_occ, not one factor against itself. Where
  the extra went, and the fold that took half of it, are the next table
  (#2665); fp32 passes for the early sweeps (#2752) are the table after it.
- **MP2's `df_gradient` is 4.1× the RHF gradient's `df_gradient` at
  gly10**, 3.0× at gly5, and the extra is the store's width: the two
  transforms (44.5 % of the step at gly10) and the fit, over
  `n_occ n_mo` columns against `n_occ²`.
- **The separable part's one dense `build_jk`** is 13.80 s at gly10,
  4.7× the SCF's pass, K over a dense density.

The density phase's stages inside `fb-mp2` are not in these rows: its
two phases open no scopes yet (#2667).

**The Z-vector's pass, before and after its K was folded (#2665).** The
same configuration, the release binary on the same card, one run each
on 2026-12-05 before and after, `[mp2]` at its defaults at gly10 too;
the stages are the pass's `trace` scopes, which `timing.json` keeps,
each summed over the solve's passes and divided by them. The pass over
`D = L C_oᵀ + C_o Lᵀ` (`Density::Shared`) half-transforms B twice a
batch, `X_Q = B_Q C_o` and `Y_Q = B_Q L`, where the SCF's over `2 C Cᵀ`
does once; that second half-transform is the one the SCF does not make.
Its K was then two gemms, `Y Xᵀ + X Yᵀ`, `4 n_ao² n_occ` flops a row
against the SCF syrk's `n_ao² n_occ`. A pass with no
`Density::Occupied` now adds `Y Xᵀ` alone, one gemm, and every
symmetric term at half its weight, and adds each sum to its transpose
once its batches are done (`build_jk`, "The contractions"), so K is
`2 n_ao² n_occ` and the rest of the pass is unchanged:

| A solve's pass, mean | gly5 before | gly5 after | gly10 before | gly10 after |
|---|---|---|---|---|
| `rows of B` | 0.022 s | 0.022 s | 0.92 s | 0.97 s |
| `shared half-transform`, `X_Q` | 0.120 s | 0.122 s | 1.50 s | 1.48 s |
| `half-transform`, `Y_Q` | 0.120 s | 0.122 s | 1.50 s | 1.48 s |
| `K` | **0.206 s** | **0.105 s** | **2.98 s** | **1.47 s** |
| `J` | 0.005 s | 0.005 s | 0.03 s | 0.03 s |
| `contract`, the pass | 0.473 s | 0.376 s | 6.92 s | 5.43 s |
| The SCF turn's `contract` | 0.372 s | 0.372 s | 4.22 s | 4.54 s |
| The pass against the SCF's | 1.27× | 1.01× | 1.64× | 1.20× |
| Sweeps; true residual | 21; 9.07e-11 | 21; 9.07e-11 | 22; 5.33e-11 | 22; 5.33e-11 |
| `mp2_response`'s `run` | 10.90 s | 8.65 s | 166.12 s | **130.52 s** |
| Execute mode | 28.96 s | 26.93 s | 506.91 s | 470.91 s |

The gradient printed the same to its seven digits in each pair. gly10's
rows here are at `[mp2]`'s defaults, so B's resident rows differ from
the table above's 1.5 GiB row and the SCF turn is 4.2 s, not 2.94 s.
K now runs at the half-transforms' cost; what is left of the gap to the
SCF's turn is `X_Q`, which is the same every pass of a solve: keeping
it across the sweeps, `n_ao n_occ n_aux` doubles (3.3 GB at gly10),
would take it out, and with `[eri] fp32_copy` the early sweeps are fp32 (#2752, below).

**The Z-vector's early sweeps in fp32 (#2752).** gly10 as the table
above, `[mp2]` at its defaults, the release binary on the RTX 3080, one
run each on 2026-12-05: before on main after #2665 and #2740, after with
`[eri] fp32_copy = true` and the bound at 1e-7 ‖ℓ‖ ("The Z-vector").
The key also makes the SCF's first turns fp32 and holds fewer of B's rows
resident, its copy at 12 bytes an element, which every fp64 pass pays:

| gly10 | Before | After |
|---|---|---|
| B's rows resident | 782 of 3606 | 519 of 3606 |
| Sweeps, fp32 + fp64; J/K passes | 0 + 22; 23 | 15 + 8; 25 (the restart's one more) |
| The restart: the recurrence's \|r\| / \|ℓ\|; the true one | | 7.9e-8; 8.0e-7 |
| True residual | 5.33e-11 | 7.50e-11 |
| `solve`'s `contract`, all its passes | 145.67 s | 67.85 s |
| `mp2_response`'s `run` | **152.10 s** | **73.70 s** |
| Execute mode | 450.37 s | 372.16 s |

The two runs' SCFs stop at 4 and 11 turns of the loosened `[scf]` (the
mixed loop converges only on an fp64 turn), so their orbitals, z and
gradients differ by that, not by the solve. **The bound sits under the
fp32 floor on purpose.** On gly5, one run each on the same card, the
restart's true `‖r‖ / ‖ℓ‖` followed the recurrence's down to a floor of
about 1e-6 (9.3e-6 at a bound of 1e-5, 1.6e-6 at 1e-7), while
`mp2_response` took 6.39 s, 5.43 s and 4.46 s at bounds of 1e-3, 1e-5
and 1e-7: the fp32 recurrence keeps falling past the floor, and the
sweeps it spends there cost a few percent of an fp64 one each, while
every decade the restart starts lower saves fp64 sweeps. A bound past
the floor costs those cheap sweeps; one above it costs fp64 sweeps.

## Where the code goes

| Piece | Where | Issue |
|---|---|---|
| The references and their generator | `steps/tests/data/mp2_gradient_reference.py`, `mp2_gradient.json` | #2591 |
| The density phase's, the Lagrangian's and the relaxation's numbers on committed orbitals and z | `fb-mp2`, `mp2/gpu/tests/mp2_density_device.rs`, its data by `mp2/gpu/tests/data/mp2_density_reference.py` | #2884 |
| The CPHF's operator as one function | `fb-scf`, `scf/gpu/src/cphf.rs` | #2592, moved by #2878 |
| The density phase and its kernel | `fb-mp2` (`mp2/gpu`, `mp2/kernels/`) | #2593 |
| The Lagrangian's body, `Lagrangian` | `fb-mp2`, `mp2/gpu/src/lagrangian.rs` | #2597, moved by #2880 |
| The response's body, `x_without_z`, `relaxed_densities` and `relaxed_mo` | `fb-mp2`, `mp2/gpu/src/relaxation.rs` | #2598, moved by #2883 and #3649 |
| The three-center term's body, `DfGradient` | `fb-mp2`, `mp2/gpu/src/df_gradient.rs` | #2599, moved by #3649 |
| Λ, a three-index density against AO B | `fb-integrals`, `integrals/gpu/src/df_eri/`, beside `transform.rs` | #2594 |
| Pass two over a store of k columns and Coulomb pairs | `fb-integrals`, `integrals/gpu/src/df_eri/gradient.rs` | #2595 |
| The fit over a caller's store and `W[A, B]` | `fb-integrals`, `integrals/gpu/src/df_eri/gradient.rs` | #2596 |
| The five steps, the config, the example | `fb-steps`, `steps/src/steps/mp2/gradient/`, one step to a file (`density.rs`'s `Mp2DensityStep`, `lagrangian.rs`'s `Mp2LagrangianStep`, `response.rs`'s `Mp2ResponseStep`, `df.rs`'s `DfGradient<Mp2>`; the sum is `gradient/sum.rs`'s `Gradient<Mp2>`) and their shared helpers in `mod.rs`, `bus.rs` (`Calculation::Mp2Gradient`), `lib.rs` (`plan`), each step's `demands` of `eri`; `examples/mp2_gradient.toml`; the cases `steps/tests/device/mp2_gradient_device.rs` and `mp2_gradient_steps_host.rs` | #2597, #2598, #2599 |
| The timings | this page, "What a run measured" | #2600 |
