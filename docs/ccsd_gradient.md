# Rust rebuild: the DF-CCSD gradient

This page is the design of record for `[ccsd]` with `[gradient]`, the
analytic nuclear gradient of the closed-shell DF-CCSD energy
([`ccsd.md`](ccsd.md)) at a converged DF-RHF, frozen core included, over
the SCF's own fit. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was: it fixes every normalisation the
pieces share, the steps and what each holds, and the bars, and names the
issue that builds each piece. It keeps what spans the pieces; each piece's
spec is its own rustdoc page. Each rule it states has a row in
[`rules/cc.md`](rules/cc.md), "The DF-CCSD gradient".

The method is `experimental/ccsd`'s gradient (its README, 3.), whose Λ is
PySCF's `cc/ccsd_lambda.py` over whole integral blocks and whose Γ is
whole, `n_mo⁴` doubles. This page replaces both: Λ is written over the
t1-dressed three-index blocks the amplitudes use, and Γ exists only as its
contraction with B.

## The decisions

| Question | Decision | Why |
|---|---|---|
| What is held | Nothing past `o² v²` and `n_aux n_mo²`. Γ exists only as the three-index density `Γ3_Q,pq = Σ_rs Γ_pqrs B_Q,rs`, formed by blocks; the ladder's adjoint `M_abcd` only by virtual block pairs, as the ladder's integrals are | The prototype's Γ is `n_mo⁴`, about 150 orbitals on a 10 GB card. Every term of the gradient meets Γ through B, so Γ3 is all any step reads |
| Λ's form | Over the **t1-dressed** B ("The dressing and the Lagrangian", "Λ"): Λ2's residual is the amplitudes' residual terms transposed, term by term, over the same dressed blocks and the same walks, its ladder through the ladder phase over B̃_vv with its virtual indices exchanged and the rest by occupied block; Λ1's is one element of the dressed generalized Fock matrix's commutator | The undressed form (PySCF's `ccsd_lambda`) carries t1 in every intermediate, `W_vvvo`, `W_ovvv` and the t1 pieces of `W_vvvv`, each `o v³` or past it, unless each is rewritten three-index by hand. Over the dressed blocks t1 is in B̃ alone, so Λ2 is a CCD-like adjoint with intermediates of `o² v²` at most, and Λ1 is the derivative of the dressing, which needs the dressed densities the density phase forms anyway |
| Λ's normalisation | The multipliers of the residuals as [`ccsd.md`](ccsd.md) writes them: `L = E + Σ λ1·Ω1 + Σ λ2·Ω2`. PySCF's are `l1 = ½ λ1`, `l2 = (2 λ2 + λ2ᵀ) / 3`, `ᵀ` exchanging a and b: `λ2 = 2 l2 − l2ᵀ`, the dense script's map | The residuals are the code's; a multiplier of another normalisation would carry a factor into every adjoint |
| The frozen core | The frozen-active block of the relaxed density by its own formula, from F^g ("The Z-vector"), as [`mp2_gradient.md`](mp2_gradient.md) has P_cj; the Z-vector over every occupied orbital | The energy is not invariant under a frozen-active rotation, but the canonical condition `F_cj = 0` is decoupled from the occupied-virtual one, so its multiplier is a division |
| The Z-vector | `M z = ℓ` as `mp2_response` solves its own: the CPHF's operator as one function (#2592, `fb_scf::cphf`) and `fb_recipes::pcg`, one column from zero, to `[ccsd_response] tolerance` 1e-10 | One right-hand side against the RHF orbital Hessian, the DF-MP2 gradient's solve with its ℓ replaced |
| The derivative integrals | Through the store: `EriManager::gradient_stores` at `n_mo × n_mo` with both factors C, the store `S⁰ = −½ Γ3_rel`, its partner the fitted MO B, the scale `s = −1`, no Coulomb pair; swept once over the total Γ ("The store"). `df_gradient` and `one_electron_gradient` do not run in this chain | The gradient is linear in Γ3. The separable part is already in Γ3 and the store is `n_mo × n_mo` whatever is put in it, so a Coulomb pair would save nothing; the prototype's `derivatives.rs` is this call by hand |
| The partner | The MO store's three blocks ([`memory.md`](memory.md), "The MO store") unpacked on the host into the store's layout, `n_aux n_mo²`; no transform call | The fitted B in the orbitals is already the run's: `mo_store` is in the chain for the amplitudes |
| The config | `[ccsd]` with `[gradient]`, reading `[ccsd]` ([`ccsd.md`](ccsd.md), "Config"), `[ccsd_lambda]` (its `tolerance`, 1e-9), `[ccsd_response]` (its `tolerance`, 1e-10) and `[gradient]`, whose `load` and `write` are CCSD's `gradient`'s (`Gradient<Ccsd>`), the folded `[ccsd_gradient]` refused by name | No aux set of the method's own ([`mp2.md`](mp2.md), "The energy"); a step's files are its own table's ([`step_files.md`](step_files.md), "Config"), as under `[mp2]` with `[gradient]` |
| The reference | The dense script's Richardson difference of its own energy and PySCF's `solve_lambda` and `make_rdm1` on the same fitted integrals | PySCF has no DF-CCSD gradient: its `grad.ccsd` contracts the four-center integrals' derivatives, 3.2e-5 hartree/bohr off on water (the prototype's README). The same approximation is the reference ([`testing.md`](testing.md), "Correctness") |

## The equations

### Conventions

Everything is in the tree's conventions, those of
[`mp2_gradient.md`](mp2_gradient.md), "Conventions": the metric
M = (P|Q) = L Lᵀ, the fitted tensor B = L⁻¹ (P|mn), here in the SCF's
orbitals, `B_Q,pq`, with `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`; the orbitals in
the order frozen, active occupied, virtual; c a frozen orbital; i, j, k, l
active occupied; o any occupied; a, b, c, d virtual where no frozen
orbital is meant; p, q, r, s any orbital. `n_occ` counts the frozen
orbitals. h is the core Hamiltonian in the MO basis, F = diag(ε) the
canonical Fock matrix, `D_HF = 2 O`, O the occupied projector, and
`G(X)_pq = Σ_rs X_rs [(pq|rs) − ½ (pr|sq)]`.
The dressed quantities are [`ccsd.md`](ccsd.md)'s, B̃, F̃ and its
intermediates X, Y, Z, W and F′, so the generalized Fock matrix of the
densities is F^g here, never F̃.

The amplitudes are `t_i^a` and `t_ij^ab`, the latter the coefficient of
`E_ai E_bj`, `t_ij^ab = t_ji^ba`, and `u_ij^ab = 2 t_ij^ab − t_ij^ba`.
The densities are the **total** ones, the reference's part in them, in
PySCF's normalisation:

```text
E = Σ_pq h_pq D_pq + ½ Σ_Q Σ_pq Γ3_Q,pq B_Q,pq + E_nuc
```

D is PySCF's `make_rdm1`, and Γ3 is `Σ_rs Γ_pqrs B_Q,rs` over PySCF's
`make_rdm2`, both symmetric.

### The dressing and the Lagrangian

The dressing is [`ccsd.md`](ccsd.md)'s, "The dressing": t the
`n_mo × n_mo` matrix whose one block is `t_ai = t_i^a`,
`𝒯(X) = (1 − t) X (1 + t)`, `B̃_Q = 𝒯(B_Q)`, and F̃ the dressed Fock
matrix, "The dressed Fock matrix". The first index of every B̃ is the
creation index, and `(1 − t)⁻¹ = 1 + t`. The CCSD Lagrangian is

```text
L = Ẽ_ref + Σ_ijab (ia|jb) u_ij^ab + Σ_ia λ_ia Ω_i^a + Σ_ijab λ_ij^ab Ω_ij^ab
Ẽ_ref = 2 Σ_o′ 𝒯(h)_o′o′ + Σ_Q [2 J̃_Q² − Σ_o′o″ B̃_Q,o′o″ B̃_Q,o″o′] + E_nuc,   J̃_Q = Σ_o′ B̃_Q,o′o′
```

with Ω [`ccsd.md`](ccsd.md)'s, "The residuals", term by term in its
arrangement, `Ω = Ω^lad + Ŝ + P Ŝ`. Its energy part is
`E_scf + E_corr` of "The update and the energy", the same function of t
written over the dressed blocks, so that t1 is in B̃ and F̃ alone: the
dressed reference energy carries the undressed one's `t_i^a t_j^b` terms.
Every term of L is linear in h and in `(pq|rs)`, so at converged t and λ,
D = ∂L/∂h and Γ3 = ∂L/∂B, and the identity of "Conventions" holds with
no further factor.

### Λ

The stationarity of L in t2 and t1. A barred quantity is L's derivative
by the one it names, and since λ2 is symmetric, `λ̄ = 2 λ2` weights Ŝ,
which Ω carries in both orders.

**Λ2.** With the adjoints of [`ccsd.md`](ccsd.md)'s intermediates,

```text
F̄_bc = Σ_ija λ̄_ij^ab t_ij^ac          F̄_kj = −Σ_iab λ̄_ij^ab t_ik^ab        (∂L/∂F′, v² and o²)
X̄_kiac = −½ Σ_jb λ̄_ij^ab t_kj^bc − Σ_jb λ̄_ij^ba t_kj^bc                    (∂L/∂X)
Ȳ_aikc = ½ Σ_jb λ̄_ij^ab u_jk^bc                                           (∂L/∂Y)
W̄_klij = ½ Σ_ab λ̄_ij^ab t_kl^ab                                           (∂L/∂W, o⁴)
Z̄_Q,id = Σ_a λ_ia B̃_Q,ad            V̄_Q,ka = Σ_i B̃_Q,ki λ_ia              (∂L/∂Z; B1's, n_aux o v)
```

t2's adjoint has two parts, t̄ where t2 is read itself and ū where u is
read, each term written as what it adds to which element:

```text
t̄_ijcd += Σ_ab λ_ij^ab (ac|bd)~                   A2's ladder, transposed
t̄_klab += ½ Σ_ij λ̄_ij^ab W_klij                   t̄_ijcd += Σ_kl W̄_klij (kc|ld)
t̄_kjbc −= ½ Σ_ia λ̄_ij^ab X_kiac                   t̄_kjac −= Σ_ib λ̄_ij^ab X_kibc
t̄_liad −= ½ Σ_kc X̄_kiac (kd|lc)
t̄_ijac += Σ_b λ̄_ij^ab F′_bc                        t̄_ikab −= Σ_j λ̄_ij^ab F′_kj

ū_ijab += (ia|jb)
ū_kicd += Σ_Q B_Q,kc Z̄_Q,id                       ū_klac −= Σ_Q V̄_Q,ka B_Q,lc
ū_ikac += λ_ia F̃_kc
ū_jkbc += ½ Σ_ia λ̄_ij^ab Y_aikc                   ū_ilad += ½ Σ_kc Ȳ_aikc L_ldkc
ū_klbd −= Σ_c F̄_bc (ld|kc)                        ū_ljcd += Σ_k F̄_kj (kd|lc)

g2 = sym(t̄ + 2 ū − ūᵀ),   sym(x)_ij^ab = ½ (x_ij^ab + x_ji^ba),   ūᵀ exchanging a and b
```

g2 = 0 at the solution. Every intermediate is `o² v²` or smaller but the
ladder's tile. **Λ2's ladder** contracts λ with the tile over its first
indices, so it is the ladder phase over B̃_vv with its two virtual indices
exchanged, `B̃ᵀ_Q,ca = B̃_Q,ac`, a host copy of `n_aux v²` in the slab's
layout: a task is a pair (C, D), C ≥ D, of blocks of the second index,
its tile `(aC|bD)~`, its slice `t̄_ij^{CD}` and the mirror, each one
task's, λ in t2's place. The rest are the residual phase's contractions
by occupied block, the same shapes.

**Λ1** is the derivative of the dressing. With the dressed one-particle
density `D̃ = ∂L/∂𝒯(h)` and three-index density `Γ̃3 = ∂L/∂B̃` ("The
dressed densities"), and `dB̃ = −dt (1 + t) B̃ + B̃ (1 − t) dt`:

```text
g1_ia = [𝒯(h)ᵀ D̃ − D̃ 𝒯(h)ᵀ + Σ_Q (B̃_Qᵀ Γ̃3_Q − Γ̃3_Q B̃_Qᵀ)]_ai
```

the commutator of the dressed generalized Fock matrix, whose
virtual-occupied element is zero at the solution. It reads Γ̃3's
occupied-occupied, virtual-occupied and virtual-virtual blocks.

**The iteration** is the amplitudes': from λ = t, Jacobi
`λ_ia += g1_ia / D_i^a`, `λ_ij^ab += g2_ij^ab / D_ij^ab` with
`fb-recipes`' DIIS ring on gpu0 over `[λ1, λ2]`, until the update's
largest element is under `[ccsd_lambda] tolerance`. A turn is the
residual phase's and the ladder phase's transposes over λ, then the
density phase's oo, vo and vv blocks of Γ̃3, contracted into g1 as they
are formed; none of Γ̃3 is kept past the turn.

**g is summed on gpu0**, as the amplitudes' Ω is ([`ccsd.md`](ccsd.md),
"The phases"): gpu0's share of Λ2's ladder goes straight into g's buffer
and its rows of Ŝ^Λ stay in its result; every other GPU's slices and rows
come down, go up to gpu0 and are placed by task
(`LadderPhase::gather_rest`, `LambdaPhase::gather_rest`); g1, the host's
sum of the density phase's batches in batch order, goes up into the
result's Λ1 part; and `g2 = t̄^lad + Ŝ^Λ + P Ŝ^Λ` is the permute-add
(`ResidualPhase::sum`), in the host's order an element, so g does not
depend on the GPU count. On one GPU nothing of g2 crosses the link. The
Jacobi update divides g in place, and the update comes down beside λ for
the stopping rule's largest element and the DIIS restart's norm, the
turn's one read; on one GPU g1's upload is read with them, so a turn
makes no host wait of its own past its phases' rings. Its scopes, `timing.json`'s rows: `start`, then each
iteration a `turn`, holding on each GPU's thread `ladder`, `lambda`,
`density`, on another GPU than gpu0 `download` (its rows, read), and
`lambda1`, then on gpu0 `sum`; and an `update` on gpu0, holding
`jacobi`, `diis` and `download`, each a stage ended over the streams it
ran on.

### The dressed densities

```text
F̄_ai = λ_ia          F̄_kc = Σ_ia λ_ia u_ik^ac          (F̄ = ∂L/∂F̃; its oo and vv blocks above)
D̃ = F̄ + 2 O
```

Γ̃3, `n_aux × n_mo × n_mo`, is the sum of each B̃ block's adjoints. With
the weight of the undressed occupied-virtual integrals, `Ō = ∂L/∂(ia|jb)`,
the weight of L, and the ladder's,

```text
Ō_iajb += u_ij^ab                                  Ō_kcld += Σ_ij W̄_klij t_ij^cd
Ō_kdlc −= ½ Σ_ia X̄_kiac t_li^ad                    Ō_ldkc −= Σ_b F̄_bc u_kl^bd
Ō_kdlc += Σ_j F̄_kj u_lj^cd                         Ō_ldkc += 2 L̄_ldkc,   Ō_lckd −= L̄_ldkc
L̄_ldkc = ½ Σ_ai Ȳ_aikc u_il^ad                     V_Q,ka = Σ_lc u_kl^ac B_Q,lc
M_abcd = Σ_ij λ_ij^ab t_ij^cd
```

and Z of [`ccsd.md`](ccsd.md)'s A1, the blocks are

```text
Γ̃3_Q,ki = −Σ_a λ_ia V_Q,ka + 2 Σ_lj W̄_klij B̃_Q,lj + Σ_ac (X̄_kiac − Ȳ_aikc) B̃_Q,ac
Γ̃3_Q,kc = Σ_jd (Ō_kcjd + Ō_jdkc) B_Q,jd + Σ_id u_ki^cd Z̄_Q,id − Σ_la u_lk^ac V̄_Q,la
        + 2 Σ_ai Ȳ_aikc B̃_Q,ai
Γ̃3_Q,ai = 2 Σ_bj λ_ij^ab B̃_Q,bj + 2 Σ_kc Ȳ_aikc B_Q,kc
Γ̃3_Q,ad = Σ_i λ_ia Z_Q,id + 2 Σ_bc M_abdc B̃_Q,bc + Σ_ki (X̄_kiad − Ȳ_aikd) B̃_Q,ki
```

and, over every block and every occupied orbital, the reference's and the
Fock matrix's parts, with `φ_Q = Σ_pq F̄_pq B̃_Q,pq`:

```text
Γ̃3_Q,o′o″ += 4 J̃_Q δ_o′o″ − 2 B̃_Q,o″o′ + 2 φ_Q δ_o′o″
Γ̃3_Q,pq   += 2 F̄_pq J̃_Q
Γ̃3_Q,po′  −= (F̄ B̃_Qᵀ)_po′        Γ̃3_Q,o′q −= (B̃_Qᵀ F̄)_o′q
```

**The ladder's part**, `2 Σ_bc M_abdc B̃_Q,bc`, is dealt by row block A of
the virtual index a over every block B, not by pairs `A ≥ B`: a task forms
`M_{AB,cd}` for each B and adds its product into Γ̃3's rows A, which are
its own. The pairs' mirror would halve M's products but write every row
block from several tasks. Every other contraction is `n_aux o² v²` or
less, by occupied block.

**Undressing** gives the densities of the energy over B:

```text
D = sym((1 − t)ᵀ D̃ (1 + t)ᵀ)        Γ3_Q = sym((1 − t)ᵀ Γ̃3_Q (1 + t)ᵀ)        sym(x) = ½ (x + xᵀ)
```

and the identity `Σ h D + ½ Σ Γ3 B + E_nuc = E` holds at converged t and
λ, the check of the whole set.

### The generalized Fock matrix and the invariance

F^g, not to be confused with the dressed Fock matrix F̃:

```text
F^g_pq = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr
```

`n_mo²` from Γ3 by one `n_aux n_mo³` contraction. `F^g − F^gᵀ` is zero on the
active-occupied, frozen-frozen and virtual-virtual blocks at the right Λ,
a check, and its other blocks are the response's right-hand side.

### The Z-vector

**The frozen-active block** of the relaxation density, symmetric:

```text
x_cj = x_jc = −(F^g − F^gᵀ)_cj / (ε_c − ε_j)
```

zero with no frozen orbital. **The right-hand side**, `n_vir × n_occ`,
over every occupied orbital:

```text
ℓ_ai = −(F^g − F^gᵀ)_ai − 2 G(D^x)_ai          D^x the frozen-active block alone
M z = ℓ,   (M z)_ai = (ε_a − ε_i) z_ai + G(D_z)_ai,   D_z = 2 (z + zᵀ) on the ov blocks
```

M is [`mp2_gradient.md`](mp2_gradient.md)'s, unchanged. With
`Dz = x + z + zᵀ` (z the virtual-occupied block, factor 1, as P_ai is
there), the Lagrangian's orbital stationarity, `F^L = F^Lᵀ` over every
block, is then exact, F^L the generalized Fock matrix of the relaxed
densities below.

### The relaxed densities and W

```text
D_rel = D + Dz
Γ3_rel = Γ3 + Γ3z,   Γ3z_Q = Dz d_Q + D_HF dz_Q − ½ (Dz B_Q D_HF + D_HF B_Q Dz)
                     d_Q = Σ_rs B_Q,rs D_HF,rs,   dz_Q = Σ_rs B_Q,rs Dz_rs
W_pq = ½ (F^g_pq + F^g_qp) + ½ (ε_p + ε_q) Dz_pq + (O_pp + O_qq) G(Dz)_pq
```

Γ3z is the three-index form of the separable `Dz ⊗ D_HF` with its
exchange, so `Σ Dz F = ½ Σ Γ3z B`, and W is `½ (F^L + F^Lᵀ)`: the
generalized Fock matrix of D_rel and Γ3_rel, symmetrized. `G(Dz)` is one
`build_jk` over `C Dz Cᵀ`, as `mp2_response`'s over z's block.
At the solution of `M z = ℓ` its occupied-virtual block is
`W_ai = F^g_ia + ε_i z_ai`, off the formula by half the solve's residual:
the form `fb_mp2::relaxed_densities` assembles, with `X⁰ = ½ (F^g +
F^gᵀ) + ½ (ε_p + ε_q) x` on the other blocks and `2 G(Dz)` on the
occupied one (`fb_cc::ccsd::relaxation`), so `G(Dz)` is needed there
alone and is the J/K passes over D^x and z's block.

### The store

The two-electron terms are one `gradient_stores` call with both factors C
(`n_occ` there is `n_mo` and k is `n_mo`):

```text
S⁰_Q,pq = −½ Γ3_rel,Q,pq        partner B_Q,pq         s = −1      no Coulomb pair
S = L⁻ᵀ S⁰       Γ_P,mn = 2 s Σ_pq S_P,pq C_mp C_nq = Σ_pq (L⁻ᵀ Γ3_rel)_P,pq C_mp C_nq
W_PQ = Wᴷ = W[S⁰, B] = −½ L⁻ᵀ (Γ3_rel · Bᵀ) L⁻¹
```

The layout is the store's ([`mp2_gradient.md`](mp2_gradient.md), "The
store"), element `(Q, p, q)` at `Q + n_aux (p + n_mo q)`, the aux index
fastest. `ccsd_density` and `ccsd_response` hold Γ3 in aux rows, `Γ3_Q,pq`
at `q + n_mo (p + n_mo Q)` ("What it holds"), so S⁰ is written from that
layout transposed, aux index innermost, on the host; Γ3_rel is symmetric
in p and q, so either order of the orbital pair is the other's. The
partner is the MO store's three blocks unpacked into the same layout,
both triangles mirrored. The scale is
the DF-RHF gradient's: at `Γ3 = Γ3_HF` the store's exchange part is that
gradient's `c_Q,ij` and its Coulomb part its pair. This follows from
`½ Σ Γ (pq|rs)^x` over `(pq|rs) = Σ_PQ (pq|P) M⁻¹_PQ (Q|rs)`: the
three-center term is `Σ (L⁻ᵀ Γ3) d(P|pq)` and the metric's
`−½ Σ L⁻ᵀ (Γ3 Bᵀ) L⁻¹ d(P|Q)`.

### The gradient

The six terms, each `n_atom × 3` in hartree/bohr, the DF-RHF gradient's
with the densities replaced:

```text
dE/dR = Σ D_rel,AO dT + Σ D_rel,AO dV − Σ W_AO dS + Σ Γ d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + dV_nn
D_rel,AO = C D_rel Cᵀ       W_AO = C W Cᵀ
```

The one-electron terms are `fb-integrals-host`'s at `D_rel,AO` and
`W_AO`, dV_nn is unchanged, and the two-electron terms are the store's.
With `[gradient] terms` the split is the DF-RHF gradient's: `coulomb` is
empty, `exchange` is the store's whole three-center and metric terms.

## Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

After the SCF, `mo_store` and `ccsd` ([`ccsd.md`](ccsd.md), "Steps"):

```text
scf ─ mo_store ─ ccsd ─ ccsd_lambda ─ ccsd_density ─ ccsd_response ─┬ df_gradient ─────────────────────┬ ccsd_gradient
                                                                    └ densities ─ one_electron_gradient ┘
```

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `ccsd_lambda` | `fb-cc`'s Λ phase on every GPU within `[ccsd] mem_per_gpu`, dealt as the amplitudes are: Λ2's ladder by pairs `C ≥ D` over B̃_vv's exchanged copy, the rest by occupied block, g1 from the density phase's oo, vo and vv blocks; Jacobi with `fb-recipes`' DIIS ring: the iteration is `fb_cc::ccsd::lambda::iterate` (#3677), over its `layout_of` layout, which the step declares in `mem_budget` and carves, the step's guards and rings, the converged t, the core Hamiltonian and the SCF's orbitals | λ1, λ2; the iterations and the last update | #3174, #3177 |
| `ccsd_density` | `fb-cc`'s density phase: D̃ and Γ̃3 by blocks, the ladder's M by virtual row block over every block, then undressed and symmetrized; F^g; the frozen-active block x and ℓ's three-index part | D, Γ3, F^g, x, `−(F^g − F^gᵀ)_vo`; the identity and the invariance, reported | #3175, #3178; the body is `fb_cc::ccsd::density::densities` and its host `finish` (#3678), over that module's `layout_of`, which the step declares in `mem_budget` and carves, its guards and rings, the MO store, the core Hamiltonian, the orbitals, t and λ; the step adds the energy identity |
| `ccsd_response` | `G(D^x)` by one `build_jk`; `M z = ℓ` on gpu0 under the manager's lock by `fb_recipes::pcg` and the CPHF's operator, one column from zero; one `build_jk` over Dz; Γ3z, D_rel, Γ3_rel and W | z, D_rel, Γ3_rel, W; the true residual, the sweeps | #3179; a sequence of crate calls cut at their seams (#3679): ℓ's assembly around the frozen-active pass is `fb_cc::ccsd::relaxation::frozen_left` and `frozen_rhs`, the pass and the solve `fb_scf::Cphf`'s, D_rel,AO and W `fb_mp2::relaxed_densities` over `fb_cc::ccsd::relaxation`'s `without_z` and `occupied_scaled` |
| `df_gradient` | `DfGradient<Ccsd>` ([`derivatives.md`](derivatives.md), "Two slots"): the partner unpacked from the MO store, S⁰, `gradient_stores` once | The three-center term, W_PQ | #3180, #3931 |
| `densities` | `Densities<Ccsd>`, a gpu0 step with no lock: `ccsd_response`'s `D_rel,AO` and `W_AO`, on the host and uploaded to gpu0 | D_rel,AO, W_AO | #3930 |
| `one_electron_gradient` | `OneElectronGradient<Ccsd>`, the property's one host step: the one-electron terms at `densities`' D and W, by `fb_integrals_host::df_gradient::one_electron_terms`, beside the DF pass | The four terms | #3930 |
| `gradient`, `Gradient<Ccsd>` | A host step, the blanket sum (`docs/derivatives.md`, "The property steps"): `Σ W_PQ d(P\|Q)` and the sum with `one_electron_gradient`'s terms, by `fb_integrals_host::df_gradient`; its hook Λ's last update and the Z-vector's residual | The gradient, its terms | #3180, #3930, #3934 |

The DF-RHF gradient's `gradient` does not run in this chain. The
references, generated and committed, are #3172's; the timings #3181's.

## Config

`[ccsd]` with `[gradient]` is the chain above. It reads `[ccsd]`
([`ccsd.md`](ccsd.md), "Config"), `[ccsd_lambda]`, `[ccsd_response]` and
`[gradient]`'s `terms`:

| Key | Default | Meaning |
|---|---|---|
| `[ccsd_lambda] tolerance` | 1e-9 | Λ's stopping rule, the largest element of the Jacobi update |
| `[ccsd_lambda] max_iterations` | `[ccsd] max_iterations`'s default | Λ's iterations before `MaxIterationsExceeded`, naming the last update's largest element |
| `[ccsd_response] tolerance` | 1e-10 | The Z-vector's, an absolute bound on the recurrence's residual norm, as `[mp2_response]`'s |

`ccsd_lambda` is cut from `[ccsd] mem_per_gpu` and its ring is `[ccsd]
diis_space`'s; a grant the amplitudes take but Λ, which holds λ beside
them, does not is refused by its `mem_budget`, `InvalidConfig` naming
the key. `[ccsd]` tightens nothing for the gradient by itself: Λ and the
densities are first order in the amplitudes' error, so a gradient wants
`[ccsd] amplitude_tolerance` at 1e-9 or under, and the chain's cases and
its example set it.

Setup refuses what `[ccsd]` and `[scf]` with `[gradient]` refuse, a
tolerance that is not positive and a `[ccsd_lambda] max_iterations` of 0
(`InvalidConfig` naming the key). Each of the five steps has its `[<step>]`
table of `load` and `write`, the sum's `[gradient]`; CCSD's `gradient` writes `gradient.npy` and
`gradient.json` as the RHF gradient does, with the response's residual
as `response_residual`, and the other four steps' files are off by
default.

## What it holds

In doubles. `w` is an occupied block's width and `v_b` a virtual block's.

| Step | On the host | On a GPU |
|---|---|---|
| `ccsd_lambda` | λ1 `o v`, λ2 `o² v²`; B̃_vv's exchanged copy, `n_aux v²`, a slab of the dress phase's layout | Within `[ccsd] mem_per_gpu`, the same on every GPU: t2, u and λ2 resident, `o² v²` each, beside the amplitudes' resident set ([`ccsd.md`](ccsd.md), "The phases"); X̄, Ȳ, Ō `o² v²`, W̄ `o⁴`, Z̄ and V̄ `n_aux o v`; the ladder's tile and M's block, `v_b² v²` each; on gpu0 the DIIS ring, `2 × [ccsd] diis_space` vectors of `o v + o² v²` |
| `ccsd_density` | D, F^g and h `n_mo²`; Γ3 in aux rows, `Γ3_Q,pq` at `q + n_mo (p + n_mo Q)`, `n_aux n_mo²`, each batch's rows formed, undressed and written by one task, so Γ̃3 is never whole; the ladder's part of Γ̃3_vv, `n_aux v²`; the dress phase's slabs at the converged t1, B̃_vv among them; ℓ's three-index part `n_vir n_occ` and x `n_frz n_act`; all charged and refused past the host cap, naming Γ3 | Within `[ccsd] mem_per_gpu`, the same on every GPU: t2, t1, λ2 and λ1 resident beside the dress and the density phases' one scratch, which holds a batch of Γ̃3's rows and the intermediates of `ccsd_lambda`'s; on gpu0 `H C` and h |
| `ccsd_response` | z `n_vir n_occ`; D_rel, D_rel,AO, W_AO `n_mo²`; Γ3_rel beside Γ3, `n_aux n_mo²`, charged and refused past the host cap: a step's `Output` is read, never rewritten, by the next | The CPHF's system at one column, as `mp2_response`'s; the `build_jk` over Dz |
| `df_gradient` | S⁰, then the fitted store, and the partner, `n_aux n_mo²` each beside Γ3 and Γ3_rel, all four charged and refused past the host cap; W_PQ `n_aux²` | `gradient_stores`' batches in the ERI buffer at k = `n_mo` |
| `densities` | D_rel,AO and W_AO, `n_ao²` each, copied, and their pinned staging | On gpu0 D_rel,AO and W_AO, `n_ao²` each |
| `one_electron_gradient` | The four terms, `3 n_atom` each | Nothing |
| `gradient` | The terms, `3 n_atom` each | Nothing |

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

| Held | Bar | From | Issue |
|---|---|---|---|
| The gradient against the Richardson difference of the same energy, h = 1e-3 and 2e-3 bohr | 1e-7 hartree/bohr | the DF-MP2 gradient's ([`mp2_gradient.md`](mp2_gradient.md), "The bars"): the difference's truncation is under 1e-10, and each energy's convergence, 1e-11 Eh, over h is 1e-8 | #3171 (the dense script), #3172 (the references), #3180 |
| λ against PySCF's `solve_lambda` on the same fitted integrals, mapped by "The decisions"' normalisation; D against `make_rdm1` | 1e-8 on each of λ's norms, D's in the largest element | PySCF's stopping point | #3171, #3174, #3175 |
| The energy identity | 1e-10 Eh | the amplitudes' and Λ's convergence, each first order in the identity | #3171, #3175 |
| `F^g − F^gᵀ` on the active-occupied and virtual-virtual blocks | 1e-9 | Λ's convergence, 1e-9 | #3171, #3175 |
| The sum over atoms, per axis | 1e-8 | translational invariance by the arithmetic alone, the energy's noise over h | #3171, #3180 |
| The six terms of `[gradient] terms` against the total | 1e-13 | the adds' rounding | #3180 |
| The SCF's gradient by the same path: D_HF, its Γ3 and W through `ccsd_response`, CCSD's `df_gradient` and `gradient` against the run's own DF-RHF `gradient` | 1e-8 hartree/bohr | the two passes' rounding and the DF-RHF gradient's own pairs against the store at `n_mo × n_mo`; it holds every factor and sign of the derivative part | #3180 |
| The true residual of z | 1e-9 | ten times the tolerance | #3179 |
| z, D_rel and W against the dense equations at the run directory's water (`ccsd_response.json`), in the AO basis | 1e-8 in the largest element | the unrelaxed density's bar: ℓ is linear in F^g, and M is the SCF's orbital Hessian; the solve's 1e-10 under it | #3179 |
| The SCF's densities through the response: z, and W against the SCF's energy-weighted density | 0 exactly; 1e-10 | ℓ = 0 stops the solve before its first sweep; W the assembly's rounding | #3179 |
| The narrowest batches and two logical GPUs against the plain run, every solve of the chain converged to 1e-9 or under | 1e-8 hartree/bohr | each placement's solves stop independently, at 1e-9 in Λ's update, first order in the gradient; the gradient's own adds are rounding | #3180 |
| The chain's densities at `[ccsd_lambda] tolerance` 1e-9: D against `make_rdm1` in the AO basis; `F^g − F^gᵀ` on the active-occupied and virtual-virtual blocks; two logical GPUs' D and ℓ's three-index part against the plain run | 1e-8 each | the amplitudes' and Λ's convergence, 1e-9 in the update over a denominator of order 0.1 Eh, and the orbitals' first-order error | #3178 |
| The chain's energy identity; `tr D` against the electron count | 1e-9 Eh; 1e-10 | the identity is `λ · Ω(t)`, first order in the amplitudes' convergence; the trace is exact at any t and λ | #3178 |

## What the equations were checked against

Before any code, every equation above was evaluated literally by
`steps/tests/data/ccsd_gradient_dense.py` over the fitted integrals of
PySCF's DF-RHF, on `experimental/ccsd`'s skewed water in cc-pVDZ over
cc-pVDZ-JKFIT with every electron and with the oxygen 1s frozen, its
gradient against a Richardson difference of its own energy. Beside the
page's equations the script writes Ω on a tape of einsum statements and
takes its reverse mode: that the page's Λ residuals, D̃ and Γ̃3 are its
derivatives at any amplitudes and multipliers, not only at the solution,
is what shows each term's transpose is right. One run each, written to
`ccsd_gradient_terms.json`:

| Checked | Every electron | The 1s frozen |
|---|---|---|
| Ω on the tape against `ccsd_dense.residuals` and PySCF's `rccsd.update_amps`, at amplitudes perturbed off the solution | 1.1e-12 and 1.1e-12 | 1.1e-12 and 1.1e-12 |
| The page's g1, g2, D and Γ3 against the tape's reverse mode, at perturbed amplitudes and random multipliers | 1.2e-14 | 1.5e-14 |
| Λ's iterations from λ = t to an update of 1e-11; λ against `solve_lambda` at 1e-12, mapped | 17; 8.1e-12 | 17; 8.0e-12 |
| D against `make_rdm1` | 4.0e-12 | 4.0e-12 |
| The energy identity | 1.1e-13 Eh | 5.7e-14 Eh |
| `F^g − F^gᵀ`, active-occupied and virtual-virtual | 3.7e-13 and 3.8e-13 | 3.8e-13 and 3.9e-13 |
| `F^L − F^Lᵀ` over every block, after the Z-vector | 3.8e-13 | 3.9e-13 |
| The store's three-center and metric terms against the half-gauge `Σ Γ3_rel B^[x]` | 5.8e-15 hartree/bohr | 4.4e-15 hartree/bohr |
| The gradient against the Richardson difference of `ccsd_dense`'s energy; the two plain differences apart | 5.1e-10; 4.2e-7 hartree/bohr | 6.1e-10; 4.2e-7 hartree/bohr |
| The sum over atoms, per axis | 1.2e-15 | 8.9e-16 |

E(DF-CCSD) = −76.239841957217 Eh and −76.237739191921 Eh, the correlation
energies −0.213505645932 and −0.211402880636 Eh; ‖λ1‖ = 0.0264 and
‖λ2‖ = 0.288 with every electron. The two plain differences are apart by
their second-order truncation, `3 h² f‴ / 6` at h = 1e-3 bohr, which
Richardson's combination removes; what is left, under 1e-9, is each
energy's convergence over h. One energy of `ccsd_dense` took 6 s on 12
threads, the 36 a case about four minutes.

Not checked by it: anything about blocks, walks, layouts in memory or
GPUs, and the `terms` split, which are the pieces' own cases.

## What a run measured

Benzene (`tests/data/benzene.xyz`) and naphthalene in cc-pVDZ over
cc-pVDZ-JKFIT with the core frozen, at `examples/ccsd_gradient.toml`'s
tolerances (`[scf]` 1e-12 and 1e-10, `[ccsd]` 1e-11 and 1e-9, Λ 1e-9,
the Z-vector 1e-10), every other key at its default, `[gradient] terms =
true`; the release binary at e3827c86 (#3180's merge; built from the same
tree before its rebase past an unrelated `mcscf` commit), one run each,
on one A100-PCIE-40GB (card 1 of the box, `devices = [0]`, CUDA 13.0)
beside an EPYC 7H12 at the default host threads, the card to itself, on
2026-12-09. Naphthalene is
[`ccsd.md`](ccsd.md), "Measured"'s idealized acene at two rings: regular
hexagons with C–C 1.40 Å, C–H 1.09 Å, planar. Times are each step's
`run` from `timing.json`; the timings are recorded and held to no bar.

| | Benzene | Naphthalene |
|---|---|---|
| Frozen / active occupied / virtual; nao / naux | 6 / 15 / 93; 114 / 558 | 10 / 24 / 146; 180 / 884 |
| `ccsd`'s grant; its blocks | the default, 2 GiB; dress 558, ladder 15, residual 15 | the default, 2 GiB; dress 884, ladder 24, residual 24 |
| `ccsd_lambda`'s density batch; `ccsd_density`'s | 558; 558 aux rows | 602; 792 aux rows |
| `mo_store` | 0.023 s | 0.078 s |
| `ccsd`: iterations; time | 18; 1.341 s | 24; 8.723 s |
| `ccsd_lambda`: iterations; time | 15; 1.749 s | 20; **13.531 s** |
| `ccsd_density` | 0.127 s | 0.541 s |
| `ccsd_response`: sweeps; time | 10; 0.074 s | 14; 0.444 s |
| `df_gradient` under `[ccsd]` | 0.205 s | 0.433 s |
| `ccsd_gradient` | 0.073 s | 0.124 s |
| The steps' sum; execute mode after the SCF; unattributed | 3.592 s; 3.593 s; 0.02 % | 23.875 s; 23.876 s; 0.004 % |
| Execute mode, the SCF included | 3.888 s | 24.291 s |
| The plan: device; host heap | 1.18 GiB, `ccsd_lambda`'s 822 MiB of scratch the most; 637 MiB | 4.75 GiB, `ccsd_lambda`'s 3.65 GiB the most; 2.71 GiB |
| E_corr | −0.822590748372 Eh | −1.347205155944 Eh |
| The identity; `max \|F^g − F^gᵀ\|` | 7.4e-13 Eh; 4.6e-12 | 1.5e-12 Eh; 1.5e-12 |
| The Z-vector's true residual | 6.1e-11 | 3.9e-11 |
| The sum over atoms, the largest axis; the terms against the total | 3.0e-13; 1.8e-15 | 5.2e-12; 3.6e-15 |
| `max \|dE/dR\|` | 9.07e-3 hartree/bohr | 3.75e-2 hartree/bohr |

What the rows say:

- **The chain is its two iterations.** `ccsd` and `ccsd_lambda` are
  86 % of benzene's chain and 93 % of naphthalene's; the density, the
  Z-vector, the derivative integrals and the sum together take 0.48 s
  and 1.54 s.
- **A Λ iteration costs about twice an amplitude one**: 0.67 s against
  0.36 s on naphthalene (0.11 s against 0.08 s on benzene), and Λ takes
  about as many, so `ccsd_lambda` is the largest step. Of its 13.5 s,
  its `rows` scope is 4.8 s (2.7 s of it blocked on the device) and its
  `download` 1.3 s, where `ccsd`'s `rows` is 0.27 s of 8.7 s.
- **The steps account for the wall time**: each run's steps sum to its
  execute mode after the SCF within 0.02 %, the chain running one step
  at a time.

**Tetracene is the largest acene the card's plan holds through the
chain, and `ccsd_lambda`'s bytes bound it**, from the dry budget
(`--budget-only`) at these settings: tetracene plans 27.89 GiB of the
35.05 GiB cap, `ccsd_lambda`'s 26.17 GiB of scratch the most (`ccsd`'s
20.30 GiB, `ccsd_density`'s 8.38 GiB). Pentacene plans 57.60 GiB,
`ccsd_lambda`'s 56.42 GiB, and is refused; at `[ccsd] diis_space` 4,
43.17 GiB and 41.99 GiB, still refused. Λ holds λ2 and u beside t2 and
the amplitudes' DIIS ring's size in its own, so it reaches the cap one
acene before the energy does.

**Tetracene's gradient was not run.** Under the default grant then,
`ccsd_lambda` takes its own least, 11.96 GB, which leaves the density
phase's Γ̃3 batches one aux row wide, 1536 batches each Λ iteration;
`ccsd` converged in 25 iterations and 164 s, and Λ then ran 22 minutes
without closing its first iteration, and was stopped. It is #3224's
default-grant problem in another phase (the comment there). A grant of
12 GB is the least `[ccsd] mem_per_gpu` the plan takes (8 and 10 GB are
refused, naming `ccsd_lambda`'s least) and 18 GB plans 33.51 GiB; those
runs were not taken.

**Since #3224 the default grant holds the density phase's batches of 128
aux rows** where a step's least holds fewer. From the dry budget at these
settings, tetracene's `ccsd_lambda` takes 12.47 GB, and it and
`ccsd_density` batch 128 of the 1536 rows; the chain plans 28.36 GiB of
the 35.05 GiB cap, `ccsd_lambda`'s 26.64 GiB of scratch the most
(`ccsd`'s 20.88 GiB, `ccsd_density`'s 8.85 GiB). Benzene's and
naphthalene's plans are unchanged. The gradient at the new default was
not run.

**Since #3256 Λ's g is summed on gpu0** ("Λ"). Naphthalene at the settings
above, one A100 (card 0, the card held alone), the release binary, one run
each before and after, `ccsd_lambda`'s rows from `timing.json`:

| | Before | After |
|---|---|---|
| `ccsd_lambda`'s `run`, 20 iterations | 13.60 s | 10.90 s |
| A turn; an update, each the mean | 585.8 ms; 87.3 ms | 500.8 ms; 37.2 ms |
| `ccsd_lambda`'s step heap, no longer holding `t̄^lad` or the gathered rows | 858.01 MiB | 670.61 MiB |
| Under `sync_stages`: the host's gather and sum; gpu0's sum | 39.9 + 41.7 ms; — | —; 1.6 ms |
| Under `sync_stages`: the update's g upload; its host time outside its stages, the measure's | 10.9 ms; 76.0 ms | gone; 23.6 ms |

The host's measure now reads the update itself, with no division, and
λ's norms are the same to their twelve printed digits and the gradient
to 8.5e-13 hartree/bohr.

**Since #3264 g1's upload is read with the update's** on one GPU ("Λ").
Naphthalene as above, one A100 (card 1, the card held alone), the release
binary, one run each, `ccsd_lambda`'s rows from `timing.json`:

| | Before | After |
|---|---|---|
| `ccsd_lambda`'s `run`, 20 iterations | 10.80 s | 10.82 s |
| A turn; an update, each the mean | 495.4 ms; 37.5 ms | 497.0 ms; 37.1 ms |
| A turn's host waits; its `sum`'s; an update's | 29; 1; 1 | 28; 0; 1 |

The turn's 1.6 ms is the run's noise: its `density` stage, which the
change does not touch, moved 1.4 ms. λ's norms are the same to their
twelve printed digits and the gradient to 4.9e-13 hartree/bohr, the two
processes' SCFs already apart.

## Where the code goes

| Piece | Where | Issue |
|---|---|---|
| The dense check | `steps/tests/data/ccsd_gradient_dense.py`, `ccsd_gradient_terms.json` | #3171 |
| The references and their generator | `cc/gpu/tests/data/ccsd_gradient_reference.py` and `ccsd_gradient.json` (moved from `steps/tests/data/` by #3677), a Richardson difference of PySCF's DF-RHF + DF-CCSD energy over the same fit and PySCF's unrelaxed density | #3172 |
| The Λ phase | `fb-cc` (`cc/gpu`) | #3174 |
| The Λ iteration, its cut and layout | `fb-cc` (`cc/gpu/src/ccsd/lambda/`), moved from `steps/src/steps/ccsd/gradient/lambda/`; `cc/gpu/tests/lambda_device.rs`'s frozen-core water over `cc/gpu/tests/data/eom_mo_store_reference.py`'s CCSD row | #3677 |
| The density phase, F^g | `fb-cc` (`cc/gpu`) | #3175 |
| The densities' body, its cut and layout | `fb-cc` (`cc/gpu/src/ccsd/density/`), moved from `steps/src/steps/ccsd/gradient/density/`; `cc/gpu/tests/density_device.rs`'s frozen-core water and ammonium over `cc/gpu/tests/data/eom_mo_store_reference.py`'s CCSD rows | #3678 |
| The five steps, the config, the example | `fb-steps`, `steps/src/steps/ccsd/gradient/`, one step to a file | #3177, #3178, #3179, #3180 |
| The relaxation's host parts, X⁰ and P⁰, D_rel and Γ3z | `fb-cc` (`cc/gpu/src/ccsd/relaxation.rs`) | #3179 |
| The response's reference | `scf/gpu/tests/data/ccsd_response_reference.py`, `ccsd_response.json` (moved from `steps/tests/data/` by #3783): the dense script's equations at the run directory's water, in the AO basis | #3179 |
| The timings | this page, "What a run measured" | #3181 |
