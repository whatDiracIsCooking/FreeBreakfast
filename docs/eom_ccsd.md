# Rust rebuild: EOM-CCSD excitation energies and transition properties

This page is the design of record for `[eom]`, the singlet excitation
energies of closed-shell DF-CCSD by EOM-EE-CCSD, and their ground-to-excited
oscillator strengths, at a converged [`ccsd.md`](ccsd.md) over the SCF's
own fit and `fb-cc`'s t1-dressed phases. It is written before the code, as
[`ccsd_gradient.md`](ccsd_gradient.md) was: it fixes the eigenproblem and
its normalisation, both sigmas in three-index dressed form, the transition
densities, the solver's use, the steps and what each holds, and the bars,
and names the issue that builds each piece. It keeps what spans the
pieces; each piece's spec is its own rustdoc page. Each rule it states has
a row in [`rules/cc.md`](rules/cc.md), "EOM-CCSD". No gradients, triplets, IP or
EA.

## The decisions

| Question | Decision | Why |
|---|---|---|
| The right sigma | `σ = A R`, A the Jacobian of [`ccsd.md`](ccsd.md)'s residuals in their own normalisation, `A_μν = ∂Ω_μ / ∂t_ν`: R1 enters through the first-order dress of B̃ and F̃ alone ("The first-order dress"), R2 through the ladder's walk and the occupied-block terms, each term of Ω linearised by the product rule ("The right sigma") | Ω is written over B̃, F̃ and t2 with t1 in the dressing alone, so its derivative along R1 is the dressing's, `[B̃_Q, x]`, and along R2 each t2 factor in turn. Nothing past `o² v²` and `n_aux n_mo²` is held, as for the amplitudes |
| The eigenproblem | Plain: `A R = ω R` and `L A = ω L`, no metric, settled by the dense script ("What the equations were checked against") | Ω's projection is biorthonormal to the amplitudes' excitations: its diagonal is `−D t` with coefficient one, and A's eigenvalues are PySCF's `EOMEESinglet`'s |
| The left sigma | The Λ phase's homogeneous part ([`ccsd_gradient.md`](ccsd_gradient.md), "Λ", without its four inhomogeneous terms), L in λ's place and normalisation | `L·Ω` is the Lagrangian's λ part, so `∂(L·Ω)/∂t = L A`; the Λ phase is that derivative already, over the same dressed blocks and walks |
| The pairing | `L·R = Σ_ia L_ia R_ia + Σ_ijab L_ij^ab R_ij^ab`, over every element, the doubles symmetric (`R_ij^ab = R_ji^ba`); each `L_k` scaled to `L_k·R_k = 1` | λ's normalisation ([`ccsd_gradient.md`](ccsd_gradient.md), "The decisions"): the Lagrangian pairs λ with Ω so. With no metric the pairing is `⟨0|L_k R_k|0⟩`, and L_k has no reference part |
| The solver | A nonsymmetric multi-root Davidson in `fb-recipes` (#3504), beside the symmetric one: its vectors and products on gpu0, as the DIIS ring's are, its projected problem solved on the device by `fb_recipes::hessenberg_qr` (#3483); a selected complex pair is a status, a subspace past the device cap is refused naming `[eom] space` | One home for the subspace and one device for its dots, the same arithmetic at any GPU count. The subspace is `space × roots` vectors of `o v + o² v²`, the DIIS ring's column |
| The start and the preconditioner | `roots` singles unit vectors at the smallest `ε_a − ε_i`; the correction `r / (θ − d)`, d the orbital energy differences `ε_a − ε_i` and `ε_a + ε_b − ε_i − ε_j`, θ the root's Ritz value | A singlet's lowest roots are singles-dominated, and `−D` is A's diagonal to first order |
| Properties | The EOM-CC (not linear-response) one-particle transition densities, `D^{0k}_pq = ⟨0|(1 + Λ) Ē_pq R_k|0⟩` with the ground state's Λ and r0, and `D^{k0}_pq = ⟨0|L_k Ē_pq|0⟩`; gated: ω and `f = (2/3) ω Σ_x M_0k M_k0`, which no normalisation of L or R enters | The standard EOM-CCSD strength; the product of the two moments is invariant under `R → s R`, `L → L / s` |
| The references, the same fit | ω against PySCF's `EOMEESinglet` on the fitted integrals (#3481); f against a dense H̄ in the determinant space and a two-electron system, where EOM-CCSD is FCI (#3482) | PySCF's EOM-CCSD gives no transition moments; the same approximation is the reference ([`testing.md`](testing.md), "Correctness") |
| The chain | `scf ─ mo_store ─ ccsd ─ eom`, and under `[eom] properties = true` `─ ccsd_lambda ─ eom_left ─ eom_transition` | `[eom]` is a flat method table above `[ccsd]`, so the run's method is EOM-CCSD ("Config") |

## The equations

### Conventions

Everything is [`ccsd.md`](ccsd.md)'s, "The equations": B in the SCF's
canonical orbitals, the orbitals in the order frozen, active occupied,
virtual; i, j, k, l active occupied; a, b, c, d virtual; o′ any occupied;
p, q any orbital; `o = n_act`, `v = n_vir`. t, u, B̃, F̃, the intermediates
Z, W, X, Y, F′, Φ and the residuals Ω are that page's at the converged
amplitudes, and `𝒯(X) = (1 − t) X (1 + t)` its dressing. λ is the ground
state's Λ in [`ccsd_gradient.md`](ccsd_gradient.md)'s normalisation, and
F̄ its dressed one-particle adjoint ("The dressed densities").

A vector is a pair `[R1, R2]`, `R1` `o × v` and `R2` `o × o × v × v` in
`t2`'s layout with `R_ij^ab = R_ji^ba`; `u(R) = 2 R2 − R2ᵀ`, `ᵀ`
exchanging a and b; x the `n_mo × n_mo` matrix whose one block is
`x_ai = R_i^a`. A superscript `x` marks a quantity's derivative along R:
`Bˣ = dB(t + h R)/dh` at h = 0.

### The eigenproblem

```text
A_μν = ∂Ω_μ / ∂t_ν          A R = ω R          L A = ω L          L_k·R_j = δ_kj
```

Ω is `⟨μ̃|H̄|0⟩`, `H̄ = e^{−T} H e^{T}`, over bras biorthonormal to the
amplitudes' excitations, `⟨μ̃|T|0⟩ = t_μ`: Ω's Fock part is `−D t` with
coefficient one ([`ccsd.md`](ccsd.md), "The update and the energy"). So
`⟨μ̃|[H̄, R]|0⟩ = (A R)_μ` and EOM's `H̄ R|0⟩ = (E + ω) R|0⟩` projected on
`⟨μ̃|` is `A R = ω R` at `Ω = 0`, with no overlap matrix. The dense script
found A's lowest four eigenvalues to be PySCF's `EOMEESinglet`'s ("What
the equations were checked against"): **the eigenproblem is plain.** A
maps symmetric doubles to symmetric doubles, so the solver works on the
symmetric vectors in the full layout, its inner product the pairing.

### The first-order dress

`𝒯`'s derivative along x is a commutator: `x t = t x = 0`, both being
virtual-by-occupied, so `d𝒯(X) = −x 𝒯(X) + 𝒯(X) x`. Over every block:

```text
B̃ˣ_Q = [B̃_Q, x] = B̃_Q x − x B̃_Q

B̃ˣ_Q,o′j = Σ_b B_Q,o′b R_j^b                                n_aux n_occ o
B̃ˣ_Q,o′b = 0                                                the undressed block
B̃ˣ_Q,aj  = Σ_b B̃_Q,ab R_j^b − Σ_k R_k^a B̃_Q,kj             n_aux v o
B̃ˣ_Q,ab  = −Σ_k R_k^a B_Q,kb                               n_aux v²
```

F̃ is `𝒯(ε − G) + G̃`, the first linear in `𝒯` and the second the Fock
build over B̃; with `J̃ˣ_Q = Σ_o′ B̃ˣ_Q,o′o′` and `[x, O] = x`, O the
occupied projector:

```text
F̃ˣ = [F̃, x] + Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)        J̃ˣ_Q = Σ_kc B_Q,kc R_k^c
(B̃_Q x B̃_Q)_pq = Σ_ai B̃_Q,pa R_i^a B̃_Q,iq                                  n_mo × n_mo
```

the Fock build of the singles vector over the dressed blocks beside the
commutator. A frozen orbital carries no R: x is zero on its column. The
dressing is quadratic in t1, so `[B̃(t1 + x) − B̃(t1 − x)] / 2` is B̃ˣ
exactly, the check of the blocks; F̃ is quartic and has no such check.

### The right sigma

`σ = A R` is Ω's terms ([`ccsd.md`](ccsd.md), "The residuals") each
differentiated by the product rule: every dressed integral `(pq|rs)~ =
Σ_Q B̃_Q,pq B̃_Q,rs` becomes `(pq|rs)ˣ = Σ_Q (B̃ˣ_Q,pq B̃_Q,rs + B̃_Q,pq
B̃ˣ_Q,rs)`, F̃ becomes F̃ˣ, and each t2 or u becomes R2 or `u(R)` one
factor at a time; the undressed `(kc|ld)`, L and `B_ov` are constants. The
singles:

```text
A1ˣ:  Σ_Q Σ_d [B̃ˣ_Q,ad Z_Q,id + B̃_Q,ad Zᴿ_Q,id]      Zᴿ_Q,id = Σ_kc u(R)_ki^cd B_Q,kc
B1ˣ: −Σ_klc [u(R)_kl^ac (ki|lc)~ + u_kl^ac (ki|lc)ˣ]  (ki|lc)ˣ = Σ_Q B̃ˣ_Q,ki B_Q,lc
C1ˣ:  Σ_kc [u(R)_ik^ac F̃_kc + u_ik^ac F̃ˣ_kc]
D1ˣ:  F̃ˣ_ai
σ_i^a = A1ˣ + B1ˣ + C1ˣ + D1ˣ
```

The doubles, Ŝˣ before `P X_ij^ab = X_ij^ab + X_ji^ba`:

```text
σ^lad_ij^ab = Σ_cd R_ij^cd (ac|bd)~ + Σ_cd t_ij^cd (ac|bd)ˣ                  "The phases"
B2ˣ:  Σ_kl [R_kl^ab W_klij + t_kl^ab Wˣ_klij]
      Wˣ_klij = (ki|lj)ˣ + Σ_cd R_ij^cd (kc|ld)
C2ˣ: −½ Σ_kc [R_kj^bc X_kiac + t_kj^bc Xˣ_kiac] − Σ_kc [R_kj^ac X_kibc + t_kj^ac Xˣ_kibc]
      Xˣ_kiac = (ki|ac)ˣ − ½ Σ_ld R_li^ad (kd|lc)
D2ˣ:  ½ Σ_kc [u(R)_jk^bc Y_aikc + u_jk^bc Yˣ_aikc]
      Yˣ_aikc = 2 (ai|kc)ˣ − (ki|ac)ˣ + ½ Σ_ld u(R)_il^ad L_ldkc,   (ai|kc)ˣ = Σ_Q B̃ˣ_Q,ai B_Q,kc
E2ˣ:  Σ_c [R_ij^ac F′_bc + t_ij^ac F′ˣ_bc] − Σ_k [R_ik^ab F′_kj + t_ik^ab F′ˣ_kj]
      F′ˣ_bc = F̃ˣ_bc − Φᴿ_bc     Φᴿ_bc = Σ_kld u(R)_kl^bd (ld|kc)
      F′ˣ_kj = F̃ˣ_kj + Φᴿ_kj     Φᴿ_kj = Σ_lcd u(R)_lj^cd (kd|lc)
Ŝˣ_ij^ab = ½ ((ai|bj)ˣ + B2ˣ) + C2ˣ + D2ˣ + E2ˣ
σ_ij^ab = σ^lad_ij^ab + Ŝˣ_ij^ab + Ŝˣ_ji^ba
```

- **Each term is two families**, R2's at the dressed blocks and R1's at
  t2 over the first-order blocks, and A is linear, so a sigma is their
  sum: the R2 half is the residual phase's and the ladder's arithmetic
  with R2 in one t2 slot, the R1 half theirs with first-order blocks in
  one integral slot. Every intermediate at t (Z, `(ki|lc)~`, W, X, Y, F′)
  is the amplitudes' own.
- **The ladder's R2 term is the ladder walk with R2 in t2's place**; its
  R1 term is the **mixed tile** `(Ac|Bd)ˣ = Σ_Q (B̃ˣ_Q,Ac B̃_Q,Bd +
  B̃_Q,Ac B̃ˣ_Q,Bd)`, symmetric under `(a, c) ↔ (b, d)` as the tile is, so
  the walk's pairs `A ≥ B` and their mirror hold for it (#3485).
- **Ŝˣ's row i reads its own i alone**, as Ŝ's does: C2's mirrored second
  term carries over, so a task over a block of occupied orbitals forms
  Wˣ, Xˣ, Yˣ for its rows (#3486). Φᴿ sums over every active pair and is
  formed whole once a sigma, as Φ is once a turn.
- **`(ai|bj)ˣ` and B2ˣ are symmetric under P**, so Ŝˣ carries half of
  each, and σ is `P Ŝˣ` beside the ladder, as Ω is.

### The left sigma

`L·Ω(t)` is the Lagrangian's λ part with L in λ's place, so `L A =
∂(L·Ω)/∂t` is [`ccsd_gradient.md`](ccsd_gradient.md)'s Λ residual `(g1,
g2)` at λ = L with the energy's part dropped. The terms dropped are the
four that come from E, not from λ:

```text
ū_ijab += (ia|jb)                  (E_corr's, in Λ2)
Ō_iajb += u_ij^ab                  (E_corr's, in Γ̃3_ov)
D̃ ∋ 2 O                            (the reference's, in Λ1's commutator)
Γ̃3_Q,o′o″ ∋ 4 J̃_Q δ_o′o″ − 2 B̃_Q,o″o′   (the reference's, in Λ1's commutator)
```

Every other term of g is linear in λ, F̄'s, φ's and the `2 F̄ J̃` and
`F̄ B̃ᵀ` parts of Γ̃3 among them, and stays. So `(L A)_μ = g_μ(L) −
g_μ(0)`, and the identity `⟨L, A R⟩ = ⟨L A, R⟩` over the pairing holds
for any L and R, the check that the two sigmas are one Jacobian (#3487,
#3490). g2 is symmetrized as Λ's is, so the left sigma is in the
symmetric doubles too.

### The ground state's Λ

`ccsd_lambda`'s λ ([`ccsd_gradient.md`](ccsd_gradient.md), "Λ"),
unchanged: it solves `λ A = −η`, `η = ∂E/∂t`:

```text
η_ia = 2 F̃_ia          η_ij^ab = 2 (ia|jb) − (ib|ja)          dE·R = η·R
```

### The transition densities

With R_k's reference coefficient r0 and `𝒰(X) = (1 − t)ᵀ X (1 + t)ᵀ`, the
undressing:

```text
F̄(λ; τ):  F̄_ai = λ_ia      F̄_kc = Σ_ia λ_ia (2 τ − τᵀ)_ik^ac
          F̄_bc = 2 Σ_ija λ_ij^ab τ_ij^ac      F̄_kj = −2 Σ_iab λ_ij^ab τ_ik^ab
F̄₂(λ; τ): F̄(λ; τ) without its ai block
D̃ = F̄(λ; t2) + 2 O                                          the ground state's

r0      = η·R_k / ω_k = (2 Σ_kc F̃_kc R_k^c + Σ_ijab (ia|jb) u(R)_ij^ab) / ω_k
c_ia    = 2 Σ_jb λ_ij^ab R_j^b
D^{0k}  = 𝒰( r0 D̃ + F̄₂(λ; R2) + [D̃, xᵀ] + (λ·R_k) 2 O + F̄(c, 0; t2) )
D^{k0}  = 𝒰( F̄(L_k; t2) )
```

over every orbital, a frozen one's rows zero but the reference's.
`D^{0k}_pq = ⟨0|(1 + Λ) Ē_pq (r0 + R̂)|0⟩`, `Ē = e^{−T} E e^{T}`, term by
term:

- `r0 D̃` is r0 times the ground state's density, `D = 𝒰(D̃)`;
- `⟨0|(1 + Λ) [Ē, R̂]|0⟩` is D's derivative along R at fixed λ,
  `F̄₂(λ; R2)` from F̄'s t2 and `[D̃, xᵀ]` from 𝒰's t1, `d𝒰(X) =
  𝒰([X, xᵀ])`;
- `⟨0|Λ R̂ Ē|0⟩`: `⟨0|Λ R̂` is `(λ·R)⟨0|` beside a singles bra, `Λ2 R1`'s,
  whose coefficient on the bra dual to `E_ai|0⟩` is
  `⟨0|Λ2 E_bj E_ai|0⟩ R_j^b = 2 λ_ij^ab R_j^b`, c; `⟨0|Ē|0⟩` is
  `𝒰(2 O)` and the singles bra's term is F̄'s λ1 part at c.

`D^{k0}` is `∂(L_k·Ω)/∂h`, F̄'s at L_k with no reference part. r0 is the
reference row of `H̄ R = (E + ω) R`; at the solution `r0 = −λ·R_k`, the
ground state's left vector biorthogonal to R_k, so `tr D^{0k} =
2 n_occ (r0 + λ·R_k) = 0`, and `tr D^{k0} = 0` exactly: the moments do not
depend on the origin (#3488). Every term is an amplitude-sized
contraction on gpu0 but r0's `(ia|jb)`, one gemm over the MO store's
`(ai|Q)` (`TransitionPhase::ground`), beside which `F̃_kc = Σ_ld t_ld
(2 (kc|ld) − (kd|lc))`: the dressing leaves the ov block as it is, so
F̃_ov is the Fock build's change from B to B̃, linear in t1.

### The moments and the strength

```text
μ_x,pq = −(Cᵀ r_x C)_pq                    at the coordinate origin
M_0k,x = Σ_pq D^{0k}_pq μ_x,pq             M_k0,x = Σ_pq D^{k0}_pq μ_x,pq
f_k = (2/3) ω_k Σ_x M_0k,x M_k0,x
```

The dipole matrices are `multipoles`' order-1 moments
(`fb_integrals_host::r_moment::moment_into`) in the SCF's orbitals. A
degenerate group of roots (ω within `10 × [eom] tolerance`) has its left
vectors made biorthonormal to its right ones by the inverse of their
overlap, and its f is compared as the group's sum.

## The solver

`fb-recipes`' nonsymmetric Davidson (#3504, over #3483's kernel), in
`davidson`'s module beside the symmetric one, sharing its `Start` and
`Preconditioner` and its device layout: V and AV on gpu0 within a carved
lease, `space × roots` columns of `o v + o² v²` doubles each, the pairing
their inner product. Its layout is `Davidson::nonsymmetric`, its solve
`Eigensolver::solve_nonsymmetric`.

- **The start**: `roots` singles unit vectors, at the `roots` smallest
  `ε_a − ε_i`, ties by index (a, i order).
- **An iteration**: `G = Vᵀ A V` on gpu0, never read back; its `roots`
  eigenpairs of least real part on the device by `fb_recipes::hessenberg_qr`
  (a real Hessenberg reduction and double-shift QR in one block, its
  working matrices the layout's workspace of `hessenberg_qr_workspace_bytes`);
  the Ritz vectors and residuals `A X − V (G Y)`, which is `A X − X diag(θ)`
  for a real pair; each unconverged root's correction `r / (θ − d)`, d the
  orbital-energy differences of "The decisions", projected off V twice and
  orthonormalised; when V would pass `space × roots` columns, a collapse to
  the Ritz vectors, orthonormalised on the device by a transform from their
  Gram matrix. The turn's one host read brings the Ritz values' real and
  imaginary parts, the norms, the corrections' and the Ritz vectors' Gram
  matrices and the kernel's flag; nothing of order `m²` comes down.
- **σ2 exactly symmetric**: the turn's sum forms `σ2 = X + Xᵀ`, `X =
  ½ σ^lad + Ŝˣ`, `ᵀ` exchanging (i, a) with (j, b), one addition of the
  same two numbers each way round (`RightPhase::sum`); the ladder's
  rounding alone would leave it symmetric only to its rounding. The
  solve's arithmetic keeps a symmetric vector's pairs equal, so with an
  exact σ2 no antisymmetric direction enters V. Left alone they grow
  there, and such a direction's `vᵀ A v` is near 0, the least real
  part: formaldehyde's four roots (`eom_ccsd.json`'s `h2co_ccpvdz_fc`)
  stalled at a residual of 2e-8 under `tolerance` 1e-9 and, given more
  iterations, converged a complex pair at 1e-11 Eh. Symmetric, they
  take 46 iterations at the default `space`, water's 24.
- **The cap**: the subspace, `space × roots`, at most the kernel's
  `FB_HESSENBERG_QR_MAX_ORDER` (512), refused by the layout naming it:
  there is no host solver and no vendor path, since neither backend has a
  portable `geev`.
- **Convergence**: each root's residual 2-norm, `‖A R − θ R‖` at
  `‖R‖ = 1`, under `[eom] tolerance`.
- **Statuses, never panics**: a selected Ritz pair with an imaginary part
  above `1e-10 |θ|` at convergence, naming the pair; the kernel's flag
  nonzero; `MaxIterationsExceeded` naming the largest residual.
- **The left vectors**: the same solve with the left sigma as the product,
  started from the roots' R_k (the identity map: with no metric, a
  right vector is the left one of a symmetric A).

## The phases

`fb-cc`'s `eom` module, over the amplitudes' phases ([`ccsd.md`](ccsd.md),
"The phases"), on every GPU within `[ccsd] mem_per_gpu`, dealt as the
amplitudes are: task `p` of a fixed order GPU `p mod n`'s, each slice of
σ one task's, gpu0's sum in a fixed order, so σ does not depend on the GPU
count.

**A right sigma** is one vector's:

1. **The first-order dress** (#3484): the dress phase's batches of aux
   rows at t1 and R1, writing B̃ˣ_oo, B̃ˣ_vo and B̃ˣ_vv (B_ov has none)
   into host slabs of the dress phase's layouts, and each batch's share
   of F̃ˣ's sum, added on the host in batch order with `[F̃, x]`. Its
   deal, least and bytes are the dress phase's.
2. **The ladder** (#3485): the walk over B̃_vv with R2 in t2's place,
   then the walk over two slabs, B̃ˣ_vv and B̃_vv, the mixed tile with t2,
   into the same slices; each slice one task's.
3. **The right phase** (#3486), `cc/gpu/src/eom/right.rs`, the residual
   phase's shape: a task is a block of occupied orbitals forming the
   intermediates at t for its i and their first-order counterparts, and
   writing Ŝˣ's and σ1's rows once. Its resident set is the amplitudes'
   plus R2; its least one orbital.
4. **The sum on gpu0**: `σ2 = X + P X`, `X = ½ σ^lad + Ŝˣ`, exactly
   symmetric, its transpose through gpu0's landing, and σ1, the other
   GPUs' slices and rows placed by task, as Ω's.

**A left sigma** (#3487) is the Λ phase's turn with L in λ's place and
the four inhomogeneous terms off, one switch on its entries; g1's
density blocks are formed at L. The ground state's Λ path is unchanged.

**The transition densities** (#3488) are on gpu0 from t, λ, R_k, L_k and
r0's integrals, by `fb-cc`'s pairwise contraction, and so are their
moments over the dipole matrices taken into the orbitals there; f on the
host.

## Steps

After the SCF, `mo_store` and `ccsd` ([`ccsd.md`](ccsd.md), "Steps"):

```text
scf ─ mo_store ─ ccsd ─ eom                                             [eom]
scf ─ mo_store ─ ccsd ─ eom ─ ccsd_lambda ─ eom_left ─ eom_transition    [eom] properties = true
```

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `eom` | Reads `scf` (the orbital energies the dress and the preconditioner take), `mo_store` and `ccsd`. The Davidson over the right sigma on every GPU under every GPU's lock, a sigma's phases as "The phases": its body `fb_cc::eom::solve::solve`, over the right sigma's turn `fb_cc::eom::solve::Sigma`, the step its layout, carve and files | ω, R1 and R2 a root; the residual norms; the iterations | #3489 (the right sigma's turn), #3546 (the step), #3676 (the solve into `fb-cc`) |
| `eom_left` | Reads `scf` and `core_hamiltonian` (h in the orbitals, which g1 reads, as `ccsd_lambda` does), `mo_store`, `ccsd` and `eom`. The Davidson over the left sigma from each R_k, then `L_k·R_k = 1`, a degenerate group biorthonormalised; a left ω off the right one by more than `10 × [eom] tolerance` is an error naming the root: its body `fb_cc::eom::left::solve` over the left sigma's turn `fb_cc::eom::left::Sigma`, then `fb_cc::eom::left::biorthonormalize` | L1 and L2 a root, the left ω, the pairings `L_j·R_k` and their largest, j ≠ k | #3490 |
| `eom_transition` | Reads `scf` (C), `mo_store` (`(ai\|Q)`, r0's `(ia\|jb)`), `ccsd`, `ccsd_lambda`, `eom` and `eom_left`. The dipole matrices built on the host and taken into the orbitals on gpu0; a root at a time its two densities and their moments on gpu0, `fb_cc::eom::transition::TransitionPhase`'s `ground`, `d0k`, `dk0` and `moments`; f on the host | M_0k, M_k0, f and r0 a root | #3491 |

By [`step.md`](step.md), "The four rules": the step `eom` is
named as its table, `[eom]`, with no `TABLE` exception (rule 1);
`eom_left` and `eom_transition` are intermediates with tables of their
own, `[eom_left]` and `[eom_transition]`, which only tune, `load` and
`write` (rule 3), and are refused by rule 4 where `[eom] properties` is
not true. `ccsd_lambda` is planned by `[eom] properties`' request, as by
`[gradient]`'s under `[ccsd]`.

## Config

`[eom]` is a flat method table above `[ccsd]` in the chain, so the run's
method is EOM-CCSD and the plan holds `ccsd` by closure, `[ccsd]` written
or not; a `[ccsd]` beside it tunes. EOM-CCSD implements no flat property:
`[gradient]`, `[hessian]`, `[cubic]`, `[multipoles]` or `[nac]` beside
`[eom]` is refused by rule 2's missing-property message naming the method,
with no refusal of `[eom]`'s own.

| Key | Default | Meaning |
|---|---|---|
| `roots` | required | The singlet roots, at least 1 and at most `o v` |
| `tolerance` | 1e-6 | Each root's residual 2-norm at `‖R‖ = 1`, both solves' |
| `max_iterations` | 100 | Davidson iterations before `MaxIterationsExceeded`, both solves' |
| `space` | 8 | Vectors a root: the subspace's bound, `space × roots` (the operator's order where that is smaller), before a collapse; at least 2 |
| `properties` | `false` | Plans `ccsd_lambda`, `eom_left` and `eom_transition` |
| `load`, `write` | `false`, absent | As every step's ([`step_files.md`](step_files.md), "Config"): `write` absent writes `eom.json` alone, `true` the vectors too, `false` nothing; `load` reads `eom.json` and the vectors |

The phases are cut within `[ccsd] mem_per_gpu`, the grant every step of
the chain shares ([`ccsd_gradient.md`](ccsd_gradient.md), "Config").
Setup refuses, each before anything is allocated:

- **`roots` absent, 0 or past `o v`**, `InvalidConfig` naming the key.
- **A `tolerance` that is not positive, a `max_iterations` of 0 or a
  `space` under 2**, `InvalidConfig` naming the key.
- **An unknown `[eom]` key**, and what `[ccsd]` refuses, a multiplicity
  above 1 and `[eri] mode = "conventional"` among them.
- **A grant the amplitudes take but a sigma does not**, R2 and the
  first-order slabs beside the resident set, `InvalidConfig` naming
  `[ccsd] mem_per_gpu` and the bytes.
- **A subspace past gpu0's cap**, refused by the plan naming `[eom]
  space` and its bytes; `--budget-only` says so before the SCF.
- **`[eom_left]` or `[eom_transition]` without `properties = true`**,
  rule 4's refusal naming the table.

`[ccsd]` tightens nothing for EOM by itself: ω is first order in the
amplitudes' error, so the cases set `[ccsd] amplitude_tolerance` 1e-10
beside `[eom] tolerance` 1e-9.

## What it holds

In doubles. `w` an occupied block's width.

| Step | On the host | On a GPU |
|---|---|---|
| `eom` | ω, R1 and R2 a root, `roots (o v + o² v²)`; the preconditioner's orbital-energy differences, `o v + o² v²`; a sigma's first-order slabs, `n_aux (o² + o v + v²)`, and F̃ˣ `n_mo²`; the dressed slabs as `ccsd` holds them; charged and refused past the host cap | Within `[ccsd] mem_per_gpu`, the same on every GPU: the amplitudes' resident set ([`ccsd.md`](ccsd.md), "The phases") and R2, `o² v²`; B̃ˣ_vv beside B̃_vv where it fits, else streamed as B̃_vv is; the right phase's intermediates, `w o v²`, `w o³` and `n_aux w v` for their first-order pairs too. On gpu0 beside the grant: V and AV, `2 × space × roots` vectors of `o v + o² v²`, G, the Davidson's workspace and its shifted preconditioner, and the Ritz vectors |
| `eom_left` | L1 and L2 a root; B̃_vv's exchanged copy, as `ccsd_lambda`'s | The Λ phase's, L in λ's place; the Davidson's on gpu0 as `eom`'s |
| `eom_transition` | M_0k, M_k0, f and r0 a root | On gpu0: the MO store's `(ai\|Q)`, `n_aux n_occ v`; t, λ, R_k and L_k, `o² v²` each, `(ia\|jb)` and its gemm's result; the dipole matrices in the AO basis and in the orbitals, `6 n_mo²`, their transform's work and the two densities, `n_mo²` each |

Nothing past `o² v²` and `n_aux n_mo²` is held, as for the amplitudes.

## What a run writes

`eom` writes at its end, by default, `eom.json`: `roots`, each root's
`omega` (Eh) and `omega_ev`, `singles_weight` (`‖R1‖² / ‖R‖²`),
`residual_norm`, and the solve's `iterations`, the roots ascending. The
vectors, `eom_r1.npy` (`roots × o × v`) and `eom_r2.npy`
(`roots × o × o × v × v`, `t2`'s order a root), are written under `[eom]
write = true`; with `load` the step reads them and `eom.json`'s ω with no
iteration ([`step_files.md`](step_files.md), "Files"). `eom_left`'s,
off by default as an intermediate's and written under `[eom_left] write =
true`, are `eom_left.json`, each root's left `omega`, `omega_ev` and
`residual_norm`, the pairings `overlaps` (`roots × roots`, `L_j·R_k` a row
j), their `largest_overlap`, j ≠ k, and the solve's `iterations`, and the
vectors `eom_l1.npy` and `eom_l2.npy` in the right vectors' shapes;
`[eom_left] load` reads all three. f is the transition step's, so it is in
a file of that step's own, as [`step_files.md`](step_files.md) has a
step's files hold its `Output`: `eom_transition.json`, off by default as
an intermediate's and written under `[eom_transition] write = true`, each
root's `omega`, `omega_ev`, `m0k` and `mk0` (x, y, z, atomic units, about
the coordinate origin), `oscillator_strength` and `r0`; `[eom_transition]
load` reads it. The report's lines carry f and both moments either way.

## The bars

Fixed by analysis, each met in one run
([`testing.md`](testing.md), "Acceptance criteria: one run, a bar from
analysis").

| Held | Bar | From | Issue |
|---|---|---|---|
| The dense right sigma against `[Ω(t + hR) − Ω(t − hR)] / 2h` of `ccsd_dense.residuals`, h = 1e-4, unit R | 1e-8 relative | truncation `h²`, rounding `ε / h` | this page's script |
| The dense left sigma: `⟨L, A R⟩ = ⟨L A, R⟩` | 1e-11 of `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖` | the dense einsums' rounding, `γ_n τ`: n ≤ 2e4 the pairing's `o v + o² v²` products over the sigma's longest chain, τ ≤ 4 the terms' summed norms over the sigma's; of the scale, since the probes' pairing cancels to some 1e-3 of it (#3700) | this page's script |
| The dense A's lowest four eigenvalues against PySCF's `EOMEESinglet` on the same fitted integrals, its Davidson at 1e-10 | 1e-8 Eh | the two codes' stopping points, the amplitudes' 1e-10 and the Davidson's, times ten | this page's script, #3481 |
| H2 in cc-pVDZ: ω and the strengths of a degenerate group against the FCI | 1e-9 Eh; 1e-8 | both exact; the amplitudes' 1e-11 through ω and the eigenvectors | this page's script, #3482 |
| The first-order blocks and F̃ˣ against the script's | 1e-10 relative | the tree's B against PySCF's, 1e-10 of B's largest (`steps/tests/device/chain_device.rs::waters_b_matches_pyscf`) | #3484 |
| The mixed ladder's slices against the script's; with the second slab the first, twice the unmixed walk | 1e-10; 1e-13 relative | the tree's B against PySCF's, 1e-10 of B's largest (`steps/tests/device/chain_device.rs::waters_b_matches_pyscf`); the tile's sums | #3485 |
| σ1 and the non-ladder σ2 against the script's | 1e-10 relative | the tree's B against PySCF's, 1e-10 of B's largest (`steps/tests/device/chain_device.rs::waters_b_matches_pyscf`) | #3486 |
| The left sigma against the script's | 1e-10 relative | the tree's B against PySCF's, 1e-10 of B's largest (`steps/tests/device/chain_device.rs::waters_b_matches_pyscf`) | #3487 |
| Both densities and r0 against the script's; `tr D` of the script's pair | 1e-10 relative; 1e-12 | the tree's B against PySCF's, 1e-10 of B's largest (`steps/tests/device/chain_device.rs::waters_b_matches_pyscf`); amplitude-sized sums | #3488 |
| The step's sigma against the central difference of the `ccsd` step's own residual turn | 1e-7 relative | the device residual's rounding over h | #3489 |
| ω against `eom_ccsd.json` at `[eom] tolerance` 1e-9, `[ccsd] amplitude_tolerance` 1e-10 | 1e-8 Eh | first order in the residual times the root's condition, under 10 | #3546 |
| `⟨L, A R⟩ = ⟨L A, R⟩` through the two steps' sigmas | 1e-10 relative | two contraction orders of the same sums | #3490 |
| Left ω against right ω; `L_k·R_k`; `\|L_j·R_k\|`, j ≠ k | 1e-8 Eh; 1e-12 of 1; 1e-7 | first order in both residuals over the roots' gaps, at least 1e-2 Eh | #3490 |
| ω and f against `eom_ccsd_transition.json` (water STO-3G with the core frozen, the dense H̄; H2 cc-pVDZ, FCI), a degenerate group's f summed | 1e-8 Eh; 1e-6 | f is first order in the amplitudes', Λ's and both vectors' residuals, each at most 1e-9 times a condition under 100 | #3491 |

Not gated, implied by sums by task index and never by GPU: a result's
independence of the GPU count.

## What the equations were checked against

Before any code, every equation above was evaluated literally by
`cc/gpu/tests/data/eom_ccsd_dense.py`, a dense NumPy script over the fitted
integrals of PySCF's DF-RHF, `ccsd_dense`'s and `ccsd_gradient_dense`'s
functions called as they are, on the run directory `h2o_ccpvdz`'s water in
cc-pVDZ over cc-pVDZ-JKFIT with every electron (5 occupied, 19 virtual,
116 aux) and with its core frozen (4 active), and on H2 at 1.4 bohr in the
same sets (1 occupied, 9 virtual); A dense, column by column over the
symmetric doubles' coordinates, its right and left eigenvectors by
LAPACK's `dgeev`, and the ground state's λ by a dense solve of `λ A = −η`.
Its output is `cc/gpu/tests/data/eom_ccsd_terms.json`. Each orbital's and
each root's phase is pinned, the largest coefficient positive, so another
thread count moves the record by rounding alone (#3700). PySCF 2.14.0, one
run each, on 8 threads:

| Checked | Water, every electron | Water, core frozen | H2 |
|---|---|---|---|
| A's dimension, the symmetric coordinates | 4655 | 3002 | 54 |
| The right sigma against the residual's central difference, unit probe R, h = 1e-4, relative | 9.9e-13 | 4.5e-12 | 4.8e-11 |
| The first-order blocks against `[B̃(t1 + x) − B̃(t1 − x)] / 2`, relative | 9.2e-16 | 8.1e-16 | 2.8e-16 |
| `⟨L, A R⟩ = ⟨L A, R⟩`, unit probes, of `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖` | 5.4e-18 | 1.6e-17 | 2.5e-17 |
| The lowest four ω against PySCF's `EOMEESinglet` | 9.9e-10 Eh | 9.8e-10 Eh | — |
| λ from `λ A = −η` against `solve_lambda`, mapped, largest element | 3.1e-11 | 3.5e-11 | — |
| ω against the FCI; the strengths against the FCI's | — | — | 1.7e-12 Eh; 2.0e-12 |
| The largest `\|tr D^{0k}\|`, `\|tr D^{k0}\|` of the four roots | 7.2e-14 | 9.1e-15 | 5.0e-16 |
| ω, Eh | 0.300619, 0.375970, 0.397743, 0.474793 | 0.300569, 0.375922, 0.397746, 0.474805 | 0.511313, 0.786258, 1.079071, 1.138964 |
| f | 0.02696, 2e-29, 0.09612, 0.07541 | 0.02695, 2e-29, 0.09617, 0.07554 | 0.52185, 1e-30, 4e-31, 0.13133 |

E_scf is −76.026751518530 Eh and E_corr(CCSD) −0.213396470701 and
−0.211301651011 Eh, `ccsd_gradient.json`'s water to 1e-11 Eh. **The
eigenproblem is plain**: A's eigenvalues are PySCF's to its Davidson's
stopping point, where a metric other than one would move them by its own
size. The right sigma's terms' largest elements at the probe are 0.47 (D1,
F̃ˣ's), 0.51 (E2), 0.11 (B2), 0.03 (B1, C2, D2), 0.017 (the ladder's R2
term), 4e-4 (the mixed tile) with every electron; a wrong factor or sign
on any would leave a difference of its size, against the 1e-12 found. The
H2 roots' strengths test every term of `D^{0k}` but the degenerate
groups', which H2's lowest four have none of; the second root, Σg, and
the third, doubles-dominated (a singles weight of 0.005), are dark, and
r0 is nonzero on those alone, the singles-dominated Σu roots having
`η·R = 0` by symmetry. The run took 147 s on 8 threads, the waters'
dense Jacobians and their `dgeev` most of it.

Not checked by it: anything about batches, blocks, layouts or GPUs, which
are the phases' own cases, and the strengths on a molecule of more than
two electrons, #3482's dense H̄.

## Measured

Benzene (`tests/data/benzene.xyz`) and naphthalene in cc-pVDZ over
cc-pVDZ-JKFIT with the core frozen, 4 roots, `[eom] properties = true`;
release builds of the tree at #3491's `eom_transition` (4eb1cf2b9), one
run each, on one RTX A6000 (card 0, driver 580.196.11, CUDA 13.0) beside
an EPYC (Rome) at the default host threads, the card held for each run
under `devtools/lib.sh`'s `with_gpu_card`, so no test or run that takes
the card's lock shared it.
Naphthalene is [`ccsd.md`](ccsd.md), "Measured"'s idealized acene at two
rings: regular hexagons with C–C 1.40 Å, C–H 1.09 Å, planar. Benzene
correlates 15 occupied orbitals with 93 virtuals over 558 aux functions,
a vector of `o v + o² v²` 15.6 MB; naphthalene 24 with 146 over 884,
98.3 MB. The timings are recorded and held to no bar.

Each run stops every solve after a few iterations, as
[`ccsd.md`](ccsd.md)'s timings do: `[ccsd]` at `energy_tolerance` 1e-3
and `amplitude_tolerance` 2e-2, `[ccsd_lambda] tolerance` 1e-3 and
`[eom] tolerance` 1e-2, since a sigma's cost does not depend on how far
the solve has gone. Benzene was also run converged, at
`examples/eom_ccsd_properties.toml`'s tolerances with `[eom] tolerance`
at its default 1e-6. The config, for naphthalene (the geometry above in
`naphthalene.xyz`; benzene's names `tests/data/benzene.xyz`):

```toml
[molecule]
xyz = "naphthalene.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[scf]
energy_tolerance = 1e-12
commutator_tolerance = 1e-10

[ccsd]
energy_tolerance = 1e-3
amplitude_tolerance = 2e-2

[ccsd_lambda]
tolerance = 1e-3

[eom]
roots = 4
tolerance = 1e-2
properties = true

[eom_transition]
write = true
```

```bash
FB_RUST_BUILD_DIR=build-cuda CARGO_TARGET_DIR=target/cuda-release \
  cargo build --locked --release -p fb-steps --bin free-breakfast
B=target/cuda-release/release/free-breakfast
$B naphthalene.toml --budget-only    # the bytes
source devtools/config.sh && source devtools/lib.sh
CUDA_VISIBLE_DEVICES=0 with_gpu_card cuda $B naphthalene.toml
```

The times are each step's `run` and its scopes from `timing.json`, and
the `ccsd` line of the report. A sigma's phases only enqueue, so its
device time lands in the next host wait: the `ccsd` turn's in its
update's download (the report's "a turn 11.4 ms and its update 244.6 ms"
on benzene), the right sigma's in the next sigma's `phi`. So the `ccsd`
turn below is the turn and its update, a sigma the step's `run` over its
sigmas, and the solver's own work is inside the latter. How the device
time splits between the phases and the solver was read from an Nsight
Systems trace of benzene's run under a build with `fb-core-gpu`'s `tx`
feature, each kernel and copy given to the top-level scope its launch
fell in (`nsys profile -t cuda,nvtx`).

| | Benzene | Naphthalene | Benzene, converged |
|---|---|---|---|
| `ccsd`: iterations; `run`; **a turn** and its update | 4; 1.047 s; **0.256 s** | 4; 11.18 s; **2.769 s** | 17; 4.397 s; **0.257 s** |
| `ccsd_lambda`: iterations; `run`; a turn | 4; 2.880 s; 0.720 s | 5; 39.44 s; 7.887 s | 15; 10.81 s; 0.721 s |
| `eom`: iterations; right sigmas; `run` | 5; 20; 12.85 s | 6; 21; 145.99 s | 15; 58; 37.36 s |
| **A right sigma**, the `run` over the sigmas; against the `ccsd` turn | **0.643 s**; 2.51× | **6.952 s**; 2.51× | **0.644 s**; 2.50× |
| A root, `eom`'s `run` over 4 | 3.213 s | 36.50 s | 9.341 s |
| `eom_left`: iterations; left sigmas; `run` | 4; 16; 11.51 s | 4; 16; 125.32 s | 14; 53; 38.18 s |
| **A left sigma**, the `run` over the sigmas; against the `ccsd` turn | **0.719 s**; 2.81× | **7.833 s**; 2.83× | **0.720 s**; 2.80× |
| `eom_transition` | 0.056 s | 0.325 s | 0.056 s |
| Execute mode, the SCF included | 28.79 s | 323.28 s | 91.21 s |
| Device; pinned; heap: `ccsd` | 558 MiB; 93.2 MiB; 42.7 MiB | 2.90 GiB; 439 MiB; 239 MiB | as benzene |
| `ccsd_lambda` | 822 MiB; 259 MiB; 153 MiB | 3.65 GiB; 881 MiB; 671 MiB | |
| `eom` | 1.57 GiB; 219 MiB; 183 MiB | 9.30 GiB; 1.19 GiB; 929 MiB | |
| `eom_left` | 1.85 GiB; 378 MiB; 213 MiB | 10.23 GiB; 1.59 GiB; 1.02 GiB | |
| `eom_transition` | 114 MiB; 68.0 MiB; 288 B | 692 MiB; 409 MiB; 288 B | |
| The plan: device; pinned; heap | 2.22 GiB; 435 MiB; 623 MiB | 11.34 GiB; 1.81 GiB; 2.94 GiB | |

A step's device and pinned bytes are its scratch, the heap its `Output`,
from `--budget-only`; the plan's device total is the packed scratch,
whose largest is `eom_left`'s, with the outputs, the BLAS workspace and
the ERI's remainder, under a cap of 43.11 GiB. The plan does not depend
on the tolerances.

Benzene's device time, from the trace, a turn or a sigma's mean:

| The `ccsd` turn | | A right sigma | | A left sigma | |
|---|---|---|---|---|---|
| ladder | 153 ms | ladder, the R2 walk and the two-slab walk | 397 ms | Λ's density phase | 248 ms |
| residual | 91 ms | the right phase | 221 ms | Λ's phase | 161 ms |
| the rest | 11 ms | the first-order dress, Φᴿ and the rest | 10 ms | ladder | 153 ms |
| | | | | g1's densities (`lambda1`) | 136 ms |
| Device, a turn | 255 ms | Device, a sigma; the solver's own, the whole solve | 628 ms; 76 ms | Device, a sigma; the solver's own, the whole solve | 698 ms; 56 ms |

What the rows say:

- **Every step is the device's time, at this card's fp64 rate.** The
  trace's kernels and copies are 97 to 98 % of `eom`'s and
  `eom_left`'s `run`, nearly all of it DGEMM; the RTX A6000 runs fp64 at 1/64 of its
  fp32 rate, so these times are far above an A100's (benzene's
  converged `ccsd` here 4.40 s in 17 iterations, on
  [`ccsd.md`](ccsd.md)'s A100 1.19 s in 16).
- **No sigma passes 3× the `ccsd` turn.** The right sigma is 2.5× on
  both molecules and the left 2.8×: the right sigma walks the ladder
  twice, R2 and then the two slabs with the mixed tile, 2.6× the turn's
  one walk, and its right phase forms each intermediate at t and its
  first-order counterpart, 2.4× the residual. The left sigma is a Λ turn,
  within 1 % on both molecules, its four inhomogeneous terms off costing
  nothing measurable.
- **The solver is free beside its sigmas**: the nonsymmetric Davidson's
  own device work, its projections, Gram matrices and
  `hessenberg_qr`, is 0.6 % of `eom`'s device time and 0.5 % of
  `eom_left`'s.
- **The ratio holds with size**: from benzene to naphthalene a turn and
  both sigmas grow by the same factor, 10.8× to 10.9×, so a converged
  naphthalene run would cost its counts of sigmas at about 7 s and 8 s
  each. It was not run: at benzene's converged counts, 58 right and 53
  left sigmas, that is about 14 minutes of `eom` and `eom_left`.
- **`eom_left` holds the plan's largest scratch**, naphthalene's 10.23
  GiB, of which the subspace, V and AV at `space × roots` columns
  each, is 6.29 GB (5.86 GiB), the same in `eom`'s 9.30 GiB.

## Where the code goes

| Piece | Where | Issue |
|---|---|---|
| The equations' dense check | `cc/gpu/tests/data/eom_ccsd_dense.py`, `eom_ccsd_terms.json` | #3480 |
| The energies' references | `cc/gpu/tests/data/eom_ccsd_reference.py`, `eom_ccsd.json` (moved by #3676) | #3481 |
| The strengths' references | `cc/gpu/tests/data/eom_ccsd_transition_reference.py`, `eom_ccsd_transition.json` | #3482 |
| The nonsymmetric Davidson | `fb-recipes`, `recipes/gpu/src/davidson.rs` and a submodule, its projected problem on the device by `fb_recipes::hessenberg_qr` | #3504, over #3483's kernel |
| The first-order dress | `cc/gpu/src/ccsd/dress.rs` | #3484 |
| The ladder over two slabs | `cc/gpu/src/ccsd/ladder.rs` | #3485 |
| The right phase | `cc/gpu/src/eom/right.rs` | #3486 |
| The left sigma | `cc/gpu/src/ccsd/lambda.rs`, `cc/gpu/src/ccsd/density.rs` | #3487 |
| The transition densities | `cc/gpu/src/eom/transition.rs` | #3488 |
| The right sigma's turn over every GPU, and the solve | `cc/gpu/src/eom/solve.rs` and its `cut` and `sigma` (moved from `fb-steps`' `steps/src/steps/eom/{solve,right}.rs` by #3676) | #3489, #3546 |
| `[eom]`, the `eom` step, its files and the example | `fb-steps`, `steps/src/steps/eom/`, `examples/eom_ccsd.toml` | #3546 |
| `eom_left`, the left solve and the biorthonormalisation | `steps/src/steps/eom/left.rs`, over `cc/gpu/src/eom/left.rs` | #3490 |
| `eom_transition`, `[eom] properties` | `steps/src/steps/eom/transition.rs`, `examples/eom_ccsd_properties.toml` | #3491 |
| What it measured | "Measured" on this page | #3492 |
