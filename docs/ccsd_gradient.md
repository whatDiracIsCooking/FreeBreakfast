# Rust rebuild: the DF-CCSD gradient

This page is the design of record for `[ccsd]` with `[gradient]`, the
analytic nuclear gradient of the closed-shell DF-CCSD energy
([`ccsd.md`](ccsd.md)) at a converged DF-RHF, frozen core included, over
the SCF's own fit. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was: it fixes every normalisation the
pieces share, the steps and what each holds, and the bars, and names the
issue that builds each piece. It keeps what spans the pieces; each piece's
spec is its own rustdoc page. Each rule it states has a row in
[`rules.md`](rules.md), "The DF-CCSD gradient".

The method is `experimental/ccsd`'s gradient (its README, 3.), whose Λ is
PySCF's `cc/ccsd_lambda.py` over whole integral blocks and whose Γ is
whole, `n_mo⁴` doubles. This page replaces both: Λ is written over the
t1-dressed three-index blocks the amplitudes use, and Γ exists only as its
contraction with B.

## The decisions

| Question | Decision | Why |
|---|---|---|
| What is held | Nothing past `o² v²` and `n_aux n_mo²`. Γ exists only as the three-index density `Γ3_Q,pq = Σ_rs Γ_pqrs B_Q,rs`, formed by blocks; the ladder's adjoint `M_abcd` only by virtual block pairs, as the ladder's integrals are | The prototype's Γ is `n_mo⁴`, about 150 orbitals on a 10 GB card. Every term of the gradient meets Γ through B, so Γ3 is all any step reads |
| Λ's form | Over the **t1-dressed** B ("The Lagrangian"): Λ2's residual is the amplitudes' residual terms transposed, term by term, over the same dressed blocks and the same walks, its ladder through the ladder phase and the rest by occupied block; Λ1's is one element of the dressed generalized Fock matrix's commutator | The undressed form (PySCF's `ccsd_lambda`) carries t1 in every intermediate, `W_vvvo`, `W_ovvv` and the t1 pieces of `W_vvvv`, each `o v³` or past it, unless each is rewritten three-index by hand. Over the dressed blocks t1 is in B̂ alone, so Λ2 is a CCD-like adjoint with intermediates of `o² v²` at most, and Λ1 is the derivative of the dressing, which needs the dressed densities the density phase forms anyway |
| Λ's normalisation | The multipliers of the residuals as [`ccsd.md`](ccsd.md) writes them: `L = E + Σ λ1·Ω1 + Σ λ2·Ω2`. PySCF's are `l1 = ½ λ1`, `l2 = (2 λ2 + λ2ᵀ) / 6`, `ᵀ` exchanging a and b | The residuals are the code's; a multiplier of another normalisation would carry a factor into every adjoint |
| The frozen core | The frozen-active block of the relaxed density by its own formula, from F̃ ("The Z-vector"), as [`mp2_gradient.md`](mp2_gradient.md) has P_cj; the Z-vector over every occupied orbital | The energy is not invariant under a frozen-active rotation, but the canonical condition `F_cj = 0` is decoupled from the occupied-virtual one, so its multiplier is a division |
| The Z-vector | `M z = ℓ` as `mp2_response` solves its own: the CPHF's operator as one function (#2592, `fb_scf::cphf`) and `fb_recipes::pcg`, one column from zero, to `[ccsd_response] tolerance` 1e-10 | One right-hand side against the RHF orbital Hessian, the DF-MP2 gradient's solve with its ℓ replaced |
| The derivative integrals | Through the store: `EriManager::gradient_stores` at `n_mo × n_mo` with both factors C, the store `S⁰ = −½ Γ3_rel`, its partner the fitted MO B, the scale `s = −1`, no Coulomb pair; swept once over the total Γ ("The store"). `df_gradient` and `one_electron_gradient` do not run in this chain | The gradient is linear in Γ3. The separable part is already in Γ3 and the store is `n_mo × n_mo` whatever is put in it, so a Coulomb pair would save nothing; the prototype's `derivatives.rs` is this call by hand |
| The partner | The MO store's three blocks ([`memory.md`](memory.md), "The MO store") unpacked on the host into the store's layout, `n_aux n_mo²`; no transform call | The fitted B in the orbitals is already the run's: `mo_store` is in the chain for the amplitudes |
| The config | `[ccsd]` with `[gradient]`, reading `[ccsd]` ([`ccsd.md`](ccsd.md), "Config"), `[ccsd_lambda]` (its `tolerance`, 1e-9), `[ccsd_response]` (its `tolerance`, 1e-10) and `[gradient]`'s `terms`; the gradient's files are the `ccsd_gradient` step's table's, `[ccsd_gradient]` | No aux set of the method's own ([`mp2.md`](mp2.md), "The energy"); a step's files are its own table's ([`step_files.md`](step_files.md), "Config"), as under `[mp2]` with `[gradient]` |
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

With T the `n_mo × n_mo` matrix whose only block is `T_ai = t_i^a`,
`X = 1 − T` and `Y = 1 + T` (so `X⁻¹ = Y`, since `T² = 0`):

```text
B̂_Q = X B_Q Y        ĥ = X h Y        F̂ = ĥ + G_B̂(D_HF)
```

the dressing [`ccsd.md`](ccsd.md) writes the amplitudes over. B̂ is not
symmetric; its occupied-virtual block is B's, `B̂_ia = B_ia`. The first
index of every B̂ is the creation index. The CCSD Lagrangian is

```text
L = Ê_ref + Σ_ijab (ia|jb) u_ij^ab + Σ_ia λ_ia Ω_ia + Σ_ijab λ_ij^ab Ω_ij^ab
Ê_ref = 2 Σ_o ĥ_oo + Σ_oo′ [2 (oo|o′o′)^ − (oo′|o′o)^] + E_nuc
```

where `(pq|rs)^ = Σ_Q B̂_Q,pq B̂_Q,rs` and Ω are the amplitudes' residuals
over the dressed blocks. They are T1-free, CCD's terms in the dressed
Hamiltonian (Koch et al., J. Chem. Phys. 100, 4393 (1994)), written as
the residual phase and the ladder phase form them
([`ccsd.md`](ccsd.md)):

```text
Ω_ia   = F̂_ai + Σ_kcd u_ki^cd (ad|kc)^ − Σ_klc u_kl^ac (ki|lc)^ + Σ_kc F̂_kc u_ik^ac

Ω_ij^ab = (ai|bj)^ + A + B + X_ij^ab + X_ji^ba,        X = C + D + E
A = Σ_cd t_ij^cd (ac|bd)^                                             the ladder
B = Σ_kl t_kl^ab W_klij,   W_klij = (ki|lj)^ + Σ_cd t_ij^cd (kc|ld)
C = −½ Σ_kc t_kj^bc I¹_kiac − Σ_kc t_ki^bc I¹_kjac,   I¹_kiac = (ki|ac)^ − ½ Σ_ld t_li^ad (kd|lc)
D = ½ Σ_kc u_jk^bc I²_aikc,   I²_aikc = 2 (ai|kc)^ − (ac|ki)^ + ½ Σ_ld u_il^ad L_ldkc
E = Σ_c t_ij^ac G_bc − Σ_k t_ik^ab G_kj
G_bc = F̂_bc − Σ_kld u_kl^bd (ld|kc)       G_kj = F̂_kj + Σ_lcd u_lj^cd (kd|lc)
L_ldkc = 2 (ld|kc) − (lc|kd)
```

`(kc|ld)` and the other occupied-virtual integrals are undressed. Ω is
the residual PySCF's `rccsd.update_amps` implies, `(t_new − t) Δ`, to
rounding at any amplitudes. The energy is L at λ = 0. Every term of L is
linear in h and in `(pq|rs)`, so at converged t and λ, D = ∂L/∂h and
Γ3 = ∂L/∂B, and the identity above holds with no further factor.

### Λ

The stationarity of L in t2 and t1. The adjoints below are each term's
transpose: a `‾` quantity is L's derivative by the one named, and λ̄ =
2 λ2 stands for the two orders X_ij^ab and X_ji^ba, which a symmetric λ2
weights alike.

**Λ2.** With the weights of the intermediates,

```text
Φ_bc = Σ_ija λ̄_ij^ab t_ij^ac          Φ_kj = −Σ_iab λ̄_ij^ab t_ik^ab              (∂L/∂G, ∂L/∂F̂ on vv and oo)
Ī¹_kiac = −½ Σ_jb λ̄_ij^ab t_kj^bc − Σ_jb λ̄_ji^ab t_kj^bc                              (∂L/∂I¹)
Ī²_aikc = ½ Σ_jb λ̄_ij^ab u_jk^bc                                                     (∂L/∂I²)
Ŵ_klij = Σ_ab λ_ij^ab t_kl^ab                                                       (∂L/∂W, o⁴)
Y′_Q,id = Σ_a λ_ia B̂_Q,ad          V′_Q,ka = Σ_i B̂_Q,ki λ_ia                         (n_aux o v)
```

the residual's two parts, the direct one 𝒯 (∂L/∂t2 where t2 is read
itself) and the one through u, 𝒰 (∂L/∂u), each term written as what it
adds to which element:

```text
𝒯_ijcd += Σ_ab λ_ij^ab (ac|bd)^                  the ladder, transposed
𝒯_klab += Σ_ij λ_ij^ab W_klij                    𝒯_ijcd += Σ_kl Ŵ_klij (kc|ld)
𝒯_kjbc −= ½ Σ_ia λ̄_ij^ab I¹_kiac                  𝒯_kibc −= Σ_ja λ̄_ij^ab I¹_kjac
𝒯_liad −= ½ Σ_kc Ī¹_kiac (kd|lc)
𝒯_ijac += Σ_b λ̄_ij^ab G_bc                        𝒯_ikab −= Σ_j λ̄_ij^ab G_kj

𝒰_ijab += (ia|jb)
𝒰_kicd += Σ_Q B̂_Q,kc Y′_Q,id                     𝒰_klac −= Σ_Q V′_Q,ka B̂_Q,lc
𝒰_ikac += λ_ia F̂_kc
𝒰_jkbc += ½ Σ_ia λ̄_ij^ab I²_aikc                  𝒰_ilad += ½ Σ_kc Ī²_aikc L_ldkc
𝒰_klbd −= Σ_c Φ_bc (ld|kc)                        𝒰_ljcd += Σ_k Φ_kj (kd|lc)

g2 = sym(𝒯 + 2 𝒰 − 𝒰ᵀ),   sym(x)_ij^ab = ½ (x_ij^ab + x_ji^ba),   𝒰ᵀ exchanging a and b
```

g2 = 0 at the solution. Every intermediate is `o² v²` or smaller but the ladder's
integrals, which the ladder phase forms by virtual block pairs, so Λ2's
ladder is the amplitudes' with λ in place of t and each `(ac|bd)^` block
read transposed; the rest are the residual phase's contractions by
occupied block, the same shapes.

**Λ1** is the derivative of the dressing. With the dressed one-particle
density `D̂ = ∂L/∂ĥ` and three-index density `Γ̂3 = ∂L/∂B̂` ("The
dressed densities"), and since `dB̂ = −dT B Y + X B dT = −dT Y B̂ + B̂ X dT`:

```text
g1_ia = [ĥᵀ D̂ − D̂ ĥᵀ + Σ_Q (B̂_Qᵀ Γ̂3_Q − Γ̂3_Q B̂_Qᵀ)]_ai
```

the commutator of the dressed generalized Fock matrix, whose
virtual-occupied element is zero at the solution. It reads Γ̂3's
occupied-occupied, virtual-occupied and virtual-virtual blocks.

**The iteration** is the amplitudes': from λ = t, Jacobi
`λ_ia += g1_ia / (ε_i − ε_a)`, `λ_ij^ab += g2_ij^ab / (ε_i + ε_j − ε_a − ε_b)`
with DIIS over `[λ1, λ2]`, until the update is under
`[ccsd_lambda] tolerance`. Each iteration is a residual phase and a ladder
phase over λ, then the density phase's oo, vo and vv blocks contracted
into g1 as they are formed, none of Γ̂3 kept past the iteration.

### The dressed densities

```text
Φ_ai = λ_ia          Φ_kc = Σ_ia λ_ia u_ik^ac          (and Φ's oo and vv blocks above)
D̂ = Φ + 2 O
```

Φ is ∂L/∂F̂. Γ̂3, `n_aux × n_mo × n_mo`, is the sum of each B̂ block's
adjoints. With the weight of the occupied-virtual integrals, `Ō = ∂L/∂(ia|jb)`,
and three `n_aux o v` slabs and the ladder's weight,

```text
Ō_iajb += u_ij^ab                                  Ō_kcld += Σ_ij Ŵ_klij t_ij^cd
Ō_kdlc −= ½ Σ_ia Ī¹_kiac t_li^ad                   Ō_ldkc −= Σ_b Φ_bc u_kl^bd
Ō_kdlc += Σ_j Φ_kj u_lj^cd                         Ō_ldkc += 2 Ĩ_ldkc,   Ō_lckd −= Ĩ_ldkc
Ĩ_ldkc = ½ Σ_ai Ī²_aikc u_il^ad
Y_Q,id = Σ_kc u_ki^cd B̂_Q,kc       V_Q,ka = Σ_lc u_kl^ac B̂_Q,lc       M_abcd = Σ_ij λ_ij^ab t_ij^cd
```

the blocks are

```text
Γ̂3_Q,ki = −Σ_a λ_ia V_Q,ka + 2 Σ_lj Ŵ_klij B̂_Q,lj + Σ_ac (Ī¹_kiac − Ī²_aikc) B̂_Q,ac
Γ̂3_Q,kc = Σ_jd (Ō_kcjd + Ō_jdkc) B̂_Q,jd + Σ_id u_ki^cd Y′_Q,id − Σ_la u_lk^ac V′_Q,la
        + 2 Σ_ai Ī²_aikc B̂_Q,ai
Γ̂3_Q,ai = 2 Σ_bj λ_ij^ab B̂_Q,bj + 2 Σ_kc Ī²_aikc B̂_Q,kc
Γ̂3_Q,ad = Σ_i λ_ia Y_Q,id + 2 Σ_bc M_abdc B̂_Q,bc + Σ_ki (Ī¹_kiad − Ī²_aikd) B̂_Q,ki
```

and, over every block and every occupied orbital, the reference's and the
Fock matrix's parts, with `d̂_Q = Σ_o B̂_Q,oo` and `φ_Q = Σ_pq Φ_pq B̂_Q,pq`:

```text
Γ̂3_Q,oo′ += 4 d̂_Q δ_oo′ − 2 B̂_Q,o′o + 2 φ_Q δ_oo′
Γ̂3_Q,pq  += 2 Φ_pq d̂_Q
Γ̂3_Q,po  −= (Φ B̂_Qᵀ)_po        Γ̂3_Q,oq −= (B̂_Qᵀ Φ)_oq
```

The ladder's part is `2 Σ_bd M_abcd B̂_Q,bd`, M formed a virtual block pair
at a time by the walk that forms Λ2's ladder, never whole. Every other
contraction is `n_aux o² v²` or less, by occupied block.

**Undressing** gives the densities of the energy over B:

```text
D = sym(Xᵀ D̂ Yᵀ)        Γ3_Q = sym(Xᵀ Γ̂3_Q Yᵀ)        sym(x) = ½ (x + xᵀ) in p and q
```

and the identity `Σ h D + ½ Σ Γ3 B + E_nuc = E` holds at converged t and
λ, the check of the whole set.

### The generalized Fock matrix and the invariance

```text
F̃_pq = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr
```

`n_mo²` from Γ3 by one `n_aux n_mo³` contraction. `F̃ − F̃ᵀ` is zero on the
active-occupied, frozen-frozen and virtual-virtual blocks at the right Λ,
a check, and its other blocks are the response's right-hand side.

### The Z-vector

**The frozen-active block** of the relaxation density, symmetric:

```text
x_cj = x_jc = −(F̃ − F̃ᵀ)_cj / (ε_c − ε_j)
```

zero with no frozen orbital. **The right-hand side**, `n_vir × n_occ`,
over every occupied orbital:

```text
ℓ_ai = −(F̃ − F̃ᵀ)_ai − 2 G(D^x)_ai          D^x the frozen-active block alone
M z = ℓ,   (M z)_ai = (ε_a − ε_i) z_ai + G(D_z)_ai,   D_z = 2 (z + zᵀ) on the ov blocks
```

M is [`mp2_gradient.md`](mp2_gradient.md)'s, unchanged. With
`Dz = x + z + zᵀ` (z the virtual-occupied block, factor 1, as P_ai is
there), the Lagrangian's orbital stationarity, `F̃^L = F̃^Lᵀ` over every
block, is then exact, F̃^L the generalized Fock matrix of the relaxed
densities below.

### The relaxed densities and W

```text
D_rel = D + Dz
Γ3_rel = Γ3 + Γ3z,   Γ3z_Q = Dz d_Q + D_HF dz_Q − ½ (Dz B_Q D_HF + D_HF B_Q Dz)
                     d_Q = Σ_rs B_Q,rs D_HF,rs,   dz_Q = Σ_rs B_Q,rs Dz_rs
W_pq = ½ (F̃_pq + F̃_qp) + ½ (ε_p + ε_q) Dz_pq + (O_pp + O_qq) G(Dz)_pq
```

Γ3z is the three-index form of the separable `Dz ⊗ D_HF` with its
exchange, so `Σ Dz F = ½ Σ Γ3z B`, and W is `½ (F̃^L + F̃^Lᵀ)`: the
generalized Fock matrix of D_rel and Γ3_rel, symmetrized. `G(Dz)` is one
`build_jk` over `C Dz Cᵀ`, as `mp2_response`'s over z's block.

### The store

The two-electron terms are one `gradient_stores` call with both factors C
(`n_occ` there is `n_mo` and k is `n_mo`):

```text
S⁰_Q,pq = −½ Γ3_rel,Q,pq        partner B_Q,pq         s = −1      no Coulomb pair
S = L⁻ᵀ S⁰       Γ_P,mn = 2 s Σ_pq S_P,pq C_mp C_nq = Σ_pq (L⁻ᵀ Γ3_rel)_P,pq C_mp C_nq
W_PQ = Wᴷ = W[S⁰, B] = −½ L⁻ᵀ (Γ3_rel · Bᵀ) L⁻¹
```

The layout is the store's ([`mp2_gradient.md`](mp2_gradient.md), "The
store"), element `(Q, p, q)` at `Q + n_aux (p + n_mo q)`; Γ3_rel is
symmetric in p and q, so neither index order needs a copy. The scale is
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

After the SCF, `mo_store` and `ccsd` ([`ccsd.md`](ccsd.md), "Steps"):

```text
scf ─ mo_store ─ ccsd ─ ccsd_lambda ─ ccsd_density ─ ccsd_response ─ ccsd_df_gradient ─ ccsd_gradient
```

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `ccsd_lambda` | `fb-cc`'s Λ phase on every GPU within `[ccsd] mem_per_gpu`, dealt as the amplitudes are: Λ2's ladder by virtual block pairs, the rest by occupied block, g1 from the density phase's oo, vo and vv blocks; Jacobi with `fb-recipes`' DIIS ring | λ1, λ2; the iterations and the last update | #3174, #3177 |
| `ccsd_density` | `fb-cc`'s density phase: D̂ and Γ̂3 by blocks, the ladder's M by virtual block pairs, then undressed and symmetrized; F̃; the frozen-active block x and ℓ's three-index part | D, Γ3, F̃, x, `−(F̃ − F̃ᵀ)_vo`; the identity and the invariance, reported | #3175, #3178 |
| `ccsd_response` | `G(D^x)` by one `build_jk`; `M z = ℓ` on gpu0 under the manager's lock by `fb_recipes::pcg` and the CPHF's operator, one column from zero; one `build_jk` over Dz; Γ3z, D_rel, Γ3_rel and W | z, D_rel, Γ3_rel, W; the true residual, the sweeps | #3179 |
| `ccsd_df_gradient` | The partner unpacked from the MO store, S⁰, `gradient_stores` once | The three-center term, W_PQ | #3180 |
| `ccsd_gradient` | A host step: the one-electron terms at `D_rel,AO` and `W_AO`, `Σ W_PQ d(P\|Q)`, dV_nn, the sum | The gradient, its terms | #3180 |

`one_electron_gradient` and `df_gradient` do not run in this chain. The
references, generated and committed, are #3172's; the timings #3181's.

## Config

`[ccsd]` with `[gradient]` is the chain above. It reads `[ccsd]`
([`ccsd.md`](ccsd.md), "Config"), `[ccsd_lambda]`, `[ccsd_response]` and
`[gradient]`'s `terms`:

| Key | Default | Meaning |
|---|---|---|
| `[ccsd_lambda] tolerance` | 1e-9 | Λ's stopping rule, the largest element of the Jacobi update |
| `[ccsd_lambda] max_iterations` | `[ccsd] max_iterations`'s default | Λ's iterations before `NotConverged` |
| `[ccsd_response] tolerance` | 1e-10 | The Z-vector's, an absolute bound on the recurrence's residual norm, as `[mp2_response]`'s |

Setup refuses what `[ccsd]` and `[scf]` with `[gradient]` refuse, a
tolerance that is not positive (`InvalidConfig` naming the key), and a
`load` or `write` in `[gradient]` (`InvalidConfig` at that table's line,
naming `[ccsd_gradient]`). Each of the five steps has its `[<step>]`
table of `load` and `write`; `ccsd_gradient` writes `gradient.npy` and
`gradient.json` as the RHF gradient does, with the response's residual
as `response_residual`, and the other four steps' files are off by
default.

## What it holds

In doubles. `w` is an occupied block's width and `v_b` a virtual block's.

| Step | On the host | On a GPU |
|---|---|---|
| `ccsd_lambda` | λ1 `o v`, λ2 `o² v²` | Within `[ccsd] mem_per_gpu`, the same on every GPU: t2 and λ2 resident, `o² v²` each, beside the amplitudes' phases' least; Ī¹, Ī², Ō `o² v²`, Ŵ `o⁴`, Y′ and V′ `n_aux o v`; the ladder's two blocks, `(ac\|bd)^` and M, `v_b² v²` each; the DIIS ring's vectors, `[ccsd] diis_space` of `o v + o² v²` |
| `ccsd_density` | D̂, D and F̃ `n_mo²`; Γ̂3 then Γ3 in place, `n_aux n_mo²`, charged and refused past the host cap | As `ccsd_lambda`'s, with Γ̂3's blocks a block of rows at a time |
| `ccsd_response` | z `n_vir n_occ`; Dz, D_rel, W `n_mo²`; Γ3_rel in place of Γ3 | The CPHF's system at one column, as `mp2_response`'s; the `build_jk` over Dz |
| `ccsd_df_gradient` | S⁰ in place of Γ3_rel, then the store; the partner, `n_aux n_mo²`; W_PQ `n_aux²` | `gradient_stores`' batches in the ERI buffer at k = `n_mo` |
| `ccsd_gradient` | The terms, `3 n_atom` each; D_rel,AO and W_AO `n_ao²` | Nothing |

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

| Held | Bar | From | Issue |
|---|---|---|---|
| The gradient against the Richardson difference of the same energy, h = 1e-3 and 2e-3 bohr | 1e-7 hartree/bohr | the DF-MP2 gradient's ([`mp2_gradient.md`](mp2_gradient.md), "The bars"): the difference's truncation is under 1e-10, and each energy's convergence, 1e-11 Eh, over h is 1e-8 | #3171 (the dense script), #3172 (the references), #3180 |
| λ against PySCF's `solve_lambda` on the same fitted integrals, mapped by "The decisions"' normalisation; D against `make_rdm1` | 1e-8 in the largest element | PySCF's stopping point | #3171, #3174, #3175 |
| The energy identity | 1e-10 Eh | the amplitudes' and Λ's convergence, each first order in the identity | #3171, #3175 |
| `F̃ − F̃ᵀ` on the active-occupied and virtual-virtual blocks | 1e-9 | Λ's convergence, 1e-9 | #3171, #3175 |
| The sum over atoms, per axis | 1e-8 | translational invariance by the arithmetic alone, the energy's noise over h | #3171, #3180 |
| The true residual of z | 1e-9 | ten times the tolerance | #3179 |
| The narrowest batches and two logical GPUs against the plain run | 1e-11 hartree/bohr | the adds' rounding | #3180 |

## What the equations were checked against

Before any code, every equation above was evaluated literally by
`steps/tests/data/ccsd_gradient_dense.py` over the fitted integrals of
PySCF's DF-RHF, on `experimental/ccsd`'s skewed water in cc-pVDZ over
cc-pVDZ-JKFIT with every electron and with the oxygen 1s frozen, its
gradient against a Richardson difference of its own energy. Beside the
page's equations the script writes Ω on a tape of einsum statements and
takes its reverse mode: that the page's Λ residuals, D̂ and Γ̂3 are its
derivatives at any amplitudes and multipliers, not only at the solution,
is what shows each term's transpose is right. One run each, written to
`ccsd_gradient_terms.json`:

| Checked | Every electron | The 1s frozen |
|---|---|---|
| Ω against PySCF's `rccsd.update_amps` at amplitudes perturbed off the solution | 1.1e-12 | 1.1e-12 |
| The page's g1, g2, D and Γ3 against the tape's reverse mode, at perturbed amplitudes and random multipliers | 1.5e-14 | 1.8e-14 |
| Λ's iterations from λ = t to an update of 1e-11; λ against `solve_lambda` at 1e-12, mapped | 17; 8.4e-12 | 17; 8.3e-12 |
| D against `make_rdm1` | 4.1e-12 | 4.1e-12 |
| The energy identity | 5.7e-13 Eh | 5.1e-13 Eh |
| `F̃ − F̃ᵀ`, active-occupied and virtual-virtual | 1.3e-13 and 3.5e-13 | 1.4e-13 and 3.8e-13 |
| `F̃^L − F̃^Lᵀ` over every block, after the Z-vector | 3.6e-13 | 3.8e-13 |
| The store's three-center and metric terms against the half-gauge `Σ Γ3_rel B^[x]` | 2.0e-15 hartree/bohr | 8.0e-15 hartree/bohr |
| The gradient against the Richardson difference; the two plain differences apart | 5.6e-10; 4.2e-7 hartree/bohr | 6.4e-10; 4.2e-7 hartree/bohr |
| The sum over atoms, per axis | 1.6e-15 | 1.6e-15 |

E(DF-CCSD) = −76.239841957217 Eh and −76.237739191922 Eh, the correlation
energies −0.213505645933 and −0.211402880637 Eh; ‖λ1‖ = 0.0264 and
‖λ2‖ = 0.288 with every electron. The two plain differences are apart by
their second-order truncation, `3 h² f‴ / 6` at h = 1e-3 bohr, which
Richardson's combination removes; what is left, under 1e-9, is each
energy's convergence over h. One energy took 1.6 s on 12 threads, the
36 a case a minute.

Not checked by it: anything about blocks, walks, layouts in memory or
GPUs, and the `terms` split, which are the pieces' own cases.

## Where the code goes

| Piece | Where | Issue |
|---|---|---|
| The dense check | `steps/tests/data/ccsd_gradient_dense.py`, `ccsd_gradient_terms.json` | #3171 |
| The references and their generator | `steps/tests/data/`, a Richardson difference of PySCF's DF-RHF + DF-CCSD energy over the same fit and PySCF's unrelaxed density | #3172 |
| The Λ phase | `fb-cc` (`cc/gpu`) | #3174 |
| The density phase, F̃ | `fb-cc` (`cc/gpu`) | #3175 |
| The five steps, the config, the example | `fb-steps`, `steps/src/steps/ccsd/gradient/`, one step to a file | #3177, #3178, #3179, #3180 |
| The timings | this page, "What a run measured" | #3181 |
