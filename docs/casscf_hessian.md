# Rust rebuild: the CASSCF Hessian

This page is the design of record for `[hessian]` beside `[casscf]`,
the analytic nuclear Hessian and harmonic frequencies of one root of a
converged DF-CASSCF ([`casscf.md`](casscf.md)), state-specific,
state-averaged at any fixed weights and dynamically weighted. It is
written before its milestone, from `cpp-final:src/hessian/README.md` (its
CASSCF sections), `cpp-final:src/mcscf/derivative/README.md`,
`cpp-final:src/mcscf/third_derivative/README.md`,
`cpp-final:src/mcscf/root_rotation/README.md`,
`cpp-final:src/response/zvector/README.md`,
`cpp-final:src/response/relaxed_hessian/README.md` and
`cpp-final:docs/hessian/hessian.tex` (its eqs. df2, exy, fock, rhs-orb,
rhs-ci, ss, sa, rot and theta), with the milestone's decisions in place of
the C++ tree's; the partly equal weights and the dynamically weighted case
are new. It keeps what spans the pieces: the equations with every factor
fixed, the store forms each term takes through the manager, the steps and
what each holds, the config, the bars and the issue that builds each
piece. Each piece's own spec is its rustdoc page ([`design.md`](design.md),
"Where a design lives"). Each rule it states has a row in
[`rules/mcscf.md`](rules/mcscf.md), "The CASSCF Hessian". It builds on
[`casscf_gradient.md`](casscf_gradient.md), whose functional, store,
pairs, Z-vector and dynamic weights' correction it takes as written.

## The decisions

| Question | Decision | Why |
|---|---|---|
| The formulation | The 2n+1 form: the second derivative of the gradient's Lagrangian along 3 n_atom CP-CASSCF columns λ^x at the gradient's one z. No z^x is solved | z^x enters only through z^x·(A λ^y + ∂_y F), the CP residual, so it drops at converged λ^x; the gradient's z is all the second-order response needs ("The bound on the response tolerance") |
| The orbitals' connection | The symmetric one: τ^x = −½ S^x, τ^xy = −½ S^xy + ⅜ (S^x S^y + S^y S^x) in the MO basis | C(R) = C (Cᵀ S(R) C)^−½, the gradient's and the C++ tree's; the ⅜ term is what makes the second order of that square root, and dropping it misses E_xy by 0.93 on the stretched water (`cpp-final`'s measurement) |
| Which ERI | The SCF's `EriManager` and its aux set alone, as the energy's and the gradient's; no new kernel | The correlated methods' rule ([`casscf.md`](casscf.md), "The decisions") |
| The explicit two-electron pass | `EriManager::hessian` over **the gradient's store and Coulomb pairs**: `n_occ × n_occ` state-specific, `n_occ × n_mo` once z_o widens it ("The explicit part") | E_xy is the gradient's functional differentiated once more at fixed parameters: the second-derivative integrals see the same Γ and W_PQ the gradient's pass sees, so the store, its partner and the pairs carry over unchanged (the prototype holds the two against the dense Γ^AO form, "What the equations were checked against") |
| The fit's cross term | The J pairs and the core-exchange sides as `HessianInto::cross`, the active-Γ term Σ Γ_tuvw r^x_tu·r^y_vw a Gram matrix of `transform_derivative`'s active block, all in the fit's whole-response gauge r^x | [`mp2_hessian.md`](mp2_hessian.md), "The decisions": in r^x every part is of the Hessian's size; the active block is `n_aux n_act²` a coordinate, which no `cross` side's `n_occ × k` shape fits without a Γ-weighted partner of `n_act⁴` |
| The first-order MO quantities | F^[x], h_eff^x and (tu\|vw)^x from `jk_derivative` at the core's and the active density's two factors and `transform_derivative` over (C, C_act), a run of atoms at a time, in r^x; I^x's connection part, the one-index transform by τ^x, from ppaa and papa on the host and, for F̃^x's columns, one `build_jk` pass a coordinate of the two τ densities against C_occ, the orbital Hessian product's pass | Every CP right-hand side and every L_xλ term is a contraction of these with the zeroth-order RDMs; nothing past them is formed. F̃^x's core columns hold (pi\|rj)-type integrals over two general indices, which no ppaa or papa carries |
| Root rotations | Per pair: a pair whose weights differ past 1e-8 of the larger (#3083's `rotating_pairs`) carries Θ in z and λ^x; a pair whose weights agree is eliminated, 2 ℋ^x_Is ℋ^y_Is / (E_I − E_s) | At equal weights E_SA is invariant to the pair's rotation and Θ is no parameter; at unequal ones it is, with curvature 2 (w_r − w_s)(E_s − E_r). The C++ tree handled all-equal and all-unequal weights only; per pair covers the mixed case with no third path ("Root rotations") |
| Dynamic weights | The fixed-weight machinery at the mix v = e_I + u plus rank-`nroots` corrections from per-root contractions and W′ and W″; the CP operator A + G W′ Gᵀ inverted by Woodbury from the per-root Y_r | The weights' response is rank `nroots`, as in the gradient: the operator is never formed, and every correction is a product of per-root quantities the fixed-weight pieces give at one-hot weights ("Dynamic weights") |
| Where it runs | The CI, the CP solve and the third derivative on gpu0 in fp64; every J/K and derivative pass through the manager over every GPU; the one-electron terms and the assembly on the host | As the gradient's: a result is the same on any GPU count by construction |

## The equations

### Conventions

The gradient's, [`casscf_gradient.md`](casscf_gradient.md), "Conventions":
core i, j, active t, u, v, w, virtual a, any p, q; the fit M = L Lᵀ,
B = L⁻¹ (P|mn); G(X) = J(X) − ½ K(X). Coordinates x and y each name one
Cartesian component of one nucleus, `x = 3 A + k`; the Hessian is
`3 n_atom × 3 n_atom`, element `(x, y)` at `x · 3 n_atom + y`,
hartree/bohr².

The parameters λ are the gradient's: the packed orbital pairs, each
root's rotations into the CI complement of the roots, and Θ_rs for each
rotating pair r < s (none state-specific). E_r(x, λ) is root r's energy at
C(x, κ) = C T(x) e^K, T = (Cᵀ S(x) C)^−½, the connection first and the
rotation second, and the roots (V e^A) over an orthonormal basis V of the
CI space. The averaged energy's stationarity is F(x, λ) = Σ_r w_r ∇_λ E_r = 0,
and

```text
A       = Σ_r w_r ∇²_λ E_r                   the unreduced parameter Hessian; H̃ its CI-eliminated Schur complement
g_r     = ∇_λ E_r                             nonzero on the orbital pairs alone at a solution
e_r^x   = ∂_x E_r,      G_r^x = ∂_x ∇_λ E_r   at fixed λ: the integrals' first derivative I^x
e_r^xy  = ∂_x ∂_y E_r                         at fixed λ: E_xy at root r's densities
T_r(a, b, c)                                  the third derivative of E_r in λ along a, b, c
```

A partial at fixed λ is the energy at the integrals' derivative in the MO
basis: I^x = (h^x, (pq|rs)^x) plus the one-index transform of (h, (pq|rs))
by τ^x on every index. E_r is linear in the integrals at fixed λ, so
e_r^x = E_r(I^x) and G_r^x = ∇_λ E_r(I^x).

### E_xy

At fixed parameters and MO densities (D, Γ) over every MO (the functional
ω E_cc + E_act(γ, Γ) of the gradient, written out over the core),

```text
E_xy = Σ D^AO h^xy + V_nn^xy                                  one-electron and nuclear
     + Σ Γ_P,mn (mn|P)^xy + Σ W_PQ (P|Q)^xy                   the explicit pass
     + Σ r^x Γ^AO r^y                                         the cross term
     + 2 Σ F_pq τ^xy_pq                                       the connection, second order
     + 2 Σ (F^[x]_pq τ^y_pq + F^[y]_pq τ^x_pq)                the connection against F^[x]
     + E^(2)[τ^x, τ^y]                                        the connection, twice
```

- **The explicit pass.** Γ_P,mn and W_PQ are the gradient's
  (`gradient_stores`' Γᴷ + Γᴶ and Wᴷ + Wᴶ, [`casscf_gradient.md`](casscf_gradient.md),
  "The store and the pairs") at the same functional, and
  `EriManager::hessian` contracts them with the second-derivative
  integrals as the DF-RHF and DF-MP2 Hessians do. Its store is the
  gradient's `n_occ × n_occ` slab state-specific and the widened
  `n_occ × n_mo` slab with z_o folded in at a state average, its partner
  T (T^w), its scale −1, its pairs the gradient's two (four with z_o).
  At a state average the pass is `hessian_explicit::Tenants::rotated`'s
  two, the widened store's columns cut at n_occ, root I's and z's
  densities its base: their store in the occupied columns, their pairs
  merged into the first pass's two and their J and core-exchange sides a
  second pair of `HessianInto::cross` in the first pass, so the one pass
  is those two and no other.
- **The cross term**, r^x = L⁻¹ (T^x − M^x c), [`hessian.md`](hessian.md)'s
  whole-response gauge, in three pieces at a root's densities, n_occ
  pairs a side:

| Piece | Form | Through |
|---|---|---|
| J | r^x·(d_{D_c} + d_{D_a}) ⊗ r^y·D_c + r^x·D_c ⊗ r^y·D_a, symmetrized: the gradient's two pairs | `HessianInto::cross`'s Coulomb sides, one fitted vector a pair |
| Core exchange | −2 Σ_i Σ_pq G_pq r^x_ip·r^y_iq, G = diag(1_core, γ) | `HessianInto::cross` at the side (C_core, C_occ G), the DF-RHF exchange at γ = 0 |
| Active | Σ_tuvw Γ_tuvw r^x_tu·r^y_vw | a Gram matrix of `transform_derivative`'s active block, `n_aux n_act²` a coordinate, contracted with Γ on gpu0 |

  At a mix or z's densities the same three at the mix's (γ, Γ, ω) and,
  with z_o, the cross term of the widened store's pairs. The prototype
  holds the three pieces' sum against the dense r^x Γ^AO r^y at each
  root's densities, and the store and pairs' explicit pass against the
  dense Γ^AO at the whole Lagrangian's (z_o, z_c and Θ in), both to
  rounding.
- **F and F^[x]** are the generalized Fock of [`casscf.md`](casscf.md),
  "The energy at fixed orbitals", over every MO,
  `F_pq = Σ_r h_pr D_rq + Σ_rst (pr|st) Γ_qrst`, at the integrals and at
  their fixed-orbital derivative (h^x, (pq|rs)^x): F^[x]'s core columns
  are `jk_derivative`'s at the core's factors (C_core, C_core) and the
  active density's (C_act, C_act γ), its active columns the derivative
  integrals' active block `transform_derivative` gives over (C, C_act)
  against Γ.
- **The connection.** τ^xy = −½ S^xy + ⅜ (S^x S^y + S^y S^x), S^x and
  S^xy in the MO basis. E^(2)[a, b] is the energy at the integrals
  one-index transformed by a on one index and b on another, every ordered
  pair of positions: 2 Σ D (aᵀ h b) + ½ Σ Γ (4 · (a on p)(b on q) + 8 · (a
  on p)(b on r)) over the 8-fold symmetric (pq|rs) and Γ, `cpp-final`'s
  `e2_matrix`.

### The state-specific Hessian

```text
d²E/dx dy = E_xy + E_xλ λ^y        A λ^y = −∂_y g,   A = ∇²_λ E
```

E_xλ λ^y = Σ_p G^x_p λ^y_p, the CP right-hand side against the response;
by A's symmetry E_xλ λ^y = −λ^xᵀ A λ^y, symmetric. λ^x's orbital part is
the packed pairs and its CI part one vector of `dim` a coordinate; the
right-hand side ∂_x g is G^x: the orbital rows 2 (F(I^x) − F(I^x)ᵀ) at the
root's RDMs, the CI rows 2 (H(I^x) − E^x) c projected off the root.

### The state-averaged Hessian

Root I of a state average is the Lagrangian L = E_I + z·F of the gradient
([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged
Lagrangian"), A z = −g_I, and by 2n+1

```text
d²E_I/dx dy = L_xy + L_xλ λ^y + λ^xᵀ L_λy + λ^xᵀ L_λλ λ^y        A λ^x = −∂_x F
L_xy  = e_I^xy + Σ_r w_r z·∂_x ∂_y ∇E_r          = E_xy at root I's densities + E_xy at z's
L_xλ  = G_I^x + Σ_r w_r ∂_x (∇²E_r) z              = G_I^x + I^x z
L_λλ  = ∇²E_I + Σ_r w_r T_r(z, ·, ·)               = root I's parameter Hessian + T(·, ·, z)
```

- **z's densities.** E_xy is linear in (D, Γ), so L_xy's z part is E_xy at
  the derivative of the averaged densities along z: z_o's
  `K D̄ − D̄ K` (K on every index of Γ̄) and z_c's transition RDMs
  Σ_r w_r (⟨z_r|E|c_r⟩ + ⟨c_r|E|z_r⟩), z_r = z_c,r + Σ_s Θ_sr c_s; no
  core weight. z_c's part is formed **by exact polarization**, half the
  difference of `rdm12` at c_r + z_r and c_r − z_r; z_o's as the
  derivative along C → C (1 + ε K): every C in turn replaced by C K, the
  gradient's widened store and its four pairs. One explicit pass then
  takes root I's densities and z's together, the Lagrangian's
  functional ω = 1 at (γ_I + γ_T, Γ_I + Γ_T) with z_o folded, the gradient's
  own store.
- **I^x z** is the averaged parameter Hessian at the integrals I^x
  applied to z: `ThirdDerivative::apply_integrals`, the operator built
  once at z, over `derivative::Tenants::integrals`' first derivatives of
  the MO integrals (h^x, τ^x and B^x, the connection folded in), a run of
  atoms at a time, against z's orbital, CI and Θ parts, one covector a
  coordinate; `sa_terms::Tenants::lxl` walks it and adds root I's one-hot
  right-hand side, L_xλ.
- **Root I's own parameter Hessian**, λ^xᵀ ∇²E_I λ^y, is the one-hot
  unreduced product: the averaged product at weights e_I, root I's CI rows
  scaled by 1 (not w_I) and the other roots' rows zero, its Θ rows
  2 (δ_Ir − δ_Is)(…), against each λ^y.
- **Λᵀ T(·, ·, z) Λ** is the third derivative of E_SA along z between every
  two columns: `third_derivative`'s closed form, an n_atom-wide block of
  columns at a time (#3100), whose host reference is the prototype's
  `ThirdDerivative`.

### Root rotations

Each pair r < s of a state average is one of two kinds, by #3083's
`rotating_pairs`: weights differing past 1e-8 of the larger, or not.

- **A rotating pair** is a parameter. Θ_rs is in λ and in z; A's Θ row is
  2 (w_r − w_s)(E_s − E_r) on the diagonal and its couplings, the CP
  right-hand side's Θ row is 2 (w_r − w_s) H_rs(I^x), and root I's own
  Hessian's Θ rows are 2 (δ_Ir − δ_Is) times the same products (the
  `theta` rows of `hessian.tex`).
- **An eliminated pair**, w_r = w_s, is no parameter: E_SA is invariant to
  it. Root I's dependence on it is eliminated in closed form: for each s
  with w_s = w_I,

```text
H_I += 2 ℋ^x_Is ℋ^y_Is / (E_I − E_s)        ℋ^x_Is = H_Is(I^x) + ∇_λ H_Is · λ^x
```

  ℋ^x_Is the orbital-relaxed coupling, H_Is(I^x) the transition energy at
  I^x and ∇_λ H_Is the gradient of the symmetrized transition functional
  ½ (⟨I|H|s⟩ + ⟨s|H|I⟩) over the parameters. **The factor 2** is the
  second derivative of E_I(φ) = E_I cos² φ + E_s sin² φ + H_Is sin 2φ at the
  angle φ^x = ℋ^x_Is / (E_I − E_s) that keeps the pair diagonal: the
  eliminated term enters once, not once from each side. z does not see the
  pair: F, and so z·F, is invariant to it.
- **A mixed state average**, some pairs of each kind, needs nothing more:
  Θ for the rotating pairs in A, z and λ^x, the eliminated term for each
  equal pair holding root I. At (0.4, 0.4, 0.2) roots 0 and 1 each take one
  eliminated term, root 2 none, and Θ_02 and Θ_12 are parameters.
- **Refusals.** An eliminated pair under 1e-8 hartree apart is a degenerate
  pair, refused: the term divides by the gap. A mixing rate
  |ℋ^x_Is / (E_I − E_s)| above 10 per bohr is refused naming the pair: the
  roots are so near an intersection that the Hessian of one root is not a
  smooth function of the geometry over a step of the size frequencies
  assume. A rotating pair's Θ^x_rs of λ^x, the rate the two roots turn
  into each other, is held to the same 10 per bohr and refused the same
  way, naming the pair and the coordinate. Both bounds are chosen by this
  argument; no case of the prototype comes near either. A field's ℋ^F
  ("The dipole derivative") takes neither: θ^F = ℋ^F / (E_I − E_s) is a
  rate per unit field, not per bohr, and the frequencies' argument says
  nothing of it.

### Dynamic weights

With `[casscf] dynamic_weights_beta` the weights are w_r(E), sech² of the
energies ([`casscf.md`](casscf.md), "Dynamic weights"), the orbital
condition is Σ_r w_r(E) g_r = 0 with the CI at eigenvectors, and over every
parameter (each pair rotating: the weights differ wherever the energies
do) that is

```text
F(x, λ) = Σ_r w_r(E(x, λ)) ∇_λ E_r(x, λ) = 0
W′_rs = ∂w_r/∂E_s,    W″_rst = ∂²w_r/∂E_s ∂E_t        each row, column and slab sums to 0
```

The gradient ([`casscf_gradient.md`](casscf_gradient.md), "Dynamic
weights") is L = E_I + zᵀ F with (A + G W′ᵀ Gᵀ) z = −g_I, G = [g_r], so
z = −Y (e_I + u), Y = A⁻¹ G, M = Gᵀ Y, (1 + M W′ᵀ) a = −M e_I,
u = W′ᵀ a, a_r = z·g_r, v = e_I + u. The 2n+1 form holds unchanged; F's
Jacobian is no longer symmetric, so λ^x and z solve transposed systems:

```text
(A + G W′ Gᵀ) λ^x = −∂_x F,          ∂_x F = Σ_r w_r G_r^x + Σ_rs W′_rs e_s^x g_r
```

**The CP solve by Woodbury.** With λ₀^x = −A⁻¹ ∂_x F, the fixed-weight
solve against the whole right-hand side,

```text
(1 + M W′) b^x = Gᵀ λ₀^x           λ^x = λ₀^x − Y W′ b^x
```

an `nroots × nroots` LU on the host a column, the Y_r the gradient's
(one A⁻¹ a root, already solved for z).

**The second derivative of zᵀ F** against any two of (x, λ), each a sum of
per-root quantities:

```text
∂_a ∂_b (zᵀF) = Σ_r w_r z·∂_a ∂_b ∇E_r                                        the fixed-weight term
              + Σ_rs W′_rs [ E_s,a (z·∂_b ∇E_r) + E_s,b (z·∂_a ∇E_r) ]          the W′ cross terms
              + Σ_s u_s E_s,ab                                                  the W′ curvature term
              + Σ_rst W″_rst a_r E_s,a E_t,b                                    the W″ term
```

E_s,x = e_s^x and E_s,λ = g_s; z·∂_x ∇E_r = z·G_r^x and z·∂_λ ∇E_r =
∇²E_r z. The curvature term joins root I's: **E_I,ab + Σ_s u_s E_s,ab is
the mix v's**, so every fixed-weight piece of "The state-averaged
Hessian" runs at the mix v = e_I + u in place of e_I (its densities, its
G^x, its own parameter Hessian Σ_s v_s ∇²E_s) and at z, the dynamic
weights' z. The rest, written out with the per-root covectors
c_r^x = z·G_r^x (a number a coordinate) and h_r = ∇²E_r z (one vector a
root):

```text
L_xy += Σ_rs W′_rs (e_s^x c_r^y + e_s^y c_r^x)        + Σ_rst W″_rst a_r e_s^x e_t^y
L_xλ += Σ_rs W′_rs (e_s^x h_r + c_r^x g_s)            + Σ_rst W″_rst a_r e_s^x g_t
L_λλ += Σ_rs W′_rs (g_s h_rᵀ + h_r g_sᵀ)              + Σ_rst W″_rst a_r g_s g_tᵀ
```

each a rank-`nroots` product; against λ^x only g_s·λ^x and h_r·λ^x are
formed, `nroots` dots a column. With W′ = W″ = 0 it is the fixed-weight
Hessian at the converged weights, which misses by more than ten times the
bar ("What the equations were checked against").

**What it takes beyond the gradient's**: e_s^x, g_s and G_s^x per root,
the per-root products h_r = ∇²E_r z (one-hot unreduced products), W″ (the
weight function's second derivative, in `fb-mcscf` beside W′), and the
Woodbury LU a column. G_s^x enters only through the sums over the
roots and c_s^x = z·G_s^x, z the gradient's, so a root's stacks can be
folded and let go as its run ends: past the host cap the roots are
walked one at a time ("What it holds"). **A root whose weight is under
1e-6 is refused**, naming the root and β: A's CI rows for root r scale with w_r, so its CP columns' error
at a residual τ grows as τ / w_r, and past the floor the bound below no
longer holds the 1e-7 bar at the default τ. The floor is chosen by this
argument; the prototype's least weight is far above it.

### The bound on the response tolerance

The 2n+1 form is first order in the CP residual: a column solved to
residual r^x moves the Hessian by r^x·z^y + r^y·z^x, z^y the second-order
multiplier not formed, so at `[casscf] response_tolerance` τ an element
moves by at most 2 max_y ‖z^y‖ τ. ‖z^y‖ is of the size of λ^y over A's
least curvature; at the default 1e-10 and the cases here that is under
the 1e-7 bar by more than a hundred. The same τ is the Z-vector's
(the gradient's), and the CP columns share it. Unreduced residuals, not
H̃'s, are what is bounded: the CI rows of a column carry the same τ.

The block solve holds a column's unreduced residual under τ by its stops
(`fb_mcscf::zvector`, "The block solve"). At fixed weights the residual
is

```text
‖r‖² = r_o² + ‖e_w + e_δ‖² + r_Θ²
```

Its four parts:

- **r_o**, H̃'s true residual: the orbital rows, H_oc taken at the same
  δ as H̃'s product.
- **e_w**, the CI rows' own solve's, w's.
- **e_δ**, the inner CI responses' error left in λ_c = δ + w.
- **r_Θ**, the rotation rows': Θ is read off δ's part along the roots,
  which cancels the rows but for `(P H₀ c_s) · λ_c,r`, the roots' own
  residual against λ_c. λ_c,r carries y_r / 2 w_r, so at a root of small
  weight that term is past what the stops hold (#4251: 2.1e-10 against
  τ = 1e-10 at a weight of 1.3e-4), and a column above τ is refined on
  its unreduced residual, at fixed weights as with dynamic ones
  (`fb_mcscf::zvector`, "The block solve", 6.).

Two solves each stopped at τ would let ‖r‖ reach √2 τ, and at a state
average's root the CI rows' share sits near τ. Each stops at τ/2, so
‖r‖ ≤ τ while ‖e_δ‖ ≤ ε = (√3 − 1) τ / 2, about 0.37 τ:
τ²/4 + (τ/2 + ε)² = τ².

**Θ's part along the roots is left out of the CI rows, by definition.**
Θ_sr joins root r's CI part as Θ_sr c_s, and the CI rows take
P (H₀ − E_r) of it. At the solution, (H₀ − E_r) c_s = (E_s − E_r) c_s,
which P removes. So the coupled product takes (H₀ − E_r) c_s as
(E_s − E_r) c_s, which the rotation rows keep as their diagonal, and the
CI rows see x_c alone. H̃'s products, the solves and the residual's check
are all that one operator. Formed through H₀ instead, the term is
Σ_s Θ_sr P (H₀ − E_s) c_s, the roots' own residual times Θ. That is a
property of the converged CASSCF, not of the CP solve, and no stop of the
solve can reduce it. #3443's field column has Θ = 11.7 and reached
1.4e-10 through it.

**The roots' residual is a separate floor on the solution's accuracy.**
λ solves the CP equations at the roots as given. The equations at exact
roots differ by at most ‖Θ‖ max_s ‖P (H₀ − E_s) c_s‖ in a column's CI
rows, and λ moves by that over A's least curvature. It is set by the
CASSCF's convergence, not by τ, and the unreduced residual is not gated
at τ plus it.

**e_δ is held to ε by construction, at the column's own size.** H̃'s
product takes a column x along its unit direction x̂ and scales back by
‖x‖, so root r's inner solve, stopped at `response_tolerance_for(τ)` of
its right-hand side P b̂_r, b̂_r = H′(x̂) c_r, leaves the column's CI rows
off by ‖x‖ times that stop: it grows with the column, and a column of
norm 13.5 (a field's, #3443) spent more than the room. While the block
solve solves its columns, each root's stop is therefore also at most
ε / (√R₊ ‖x‖), R₊ the roots of weight, its right-hand side scaled so the
solve's one tolerance is that stop. Then each root's rows are off by at
most ε / √R₊ and ‖e_δ‖ ≤ ε whatever ‖x‖; the last product is at λ_o
itself, and its δ is λ_c's. A column small enough keeps the relative
stop, relaxed as the column's `pcg` directions shrink to `½ √(ν / ‖p‖)`
of it, ν the first direction's norm, and still under the cap (#4188);
the cost is inner sweeps on the large ones, not products of H̃. What is
outside the construction is what is outside the stops of every `pcg`
here: the recurrence's drift from the true residual, at rounding at a
fixed stop and, under the relaxed one, the inexact products' gap
`Σ α_k g_k` beside it, at most the fixed stop's while the residual falls
geometrically (`fb_mcscf::zvector`, "Inexact products"). The device tests' gate on every column's unreduced residual
under τ, at one root, at every state average's (the unequal weights'
with Θ included) and on columns scaled thirty times, checks it. The same stops serve one root.

**With dynamic weights the roots' Z-vectors' residual is refined away.**
Woodbury's λ = λ₀ − Y W′ b is exact only for exact Y, and the roots'
residual E_Z = A Z + G, held to their own tolerance, reaches a column's
as E_Z W′ b, which no stop of λ₀'s reaches. So the block solve solves a
column above τ again for its unreduced residual and adds the correction,
at most three times (`fb_mcscf::zvector`, "The block solve", 6.), each
pass shrinking the roots' share by about ‖E_Z‖ times W′'s and G's order.
At the skew H₂CO's default τ, the roots at it (residuals 2.4e-11 to
8.3e-11), the columns stood at 4.9e-11 at β = 3 and at β = 10 with no
refinement (#3775), so it refines nothing there; at roots of 1e-7, on
the water's SA3 at β = 3, a column stood at 7.1e-9 before it. So the
dynamic weights' device cases gate every column's unreduced residual
under τ too, `G W′ Gᵀ λ_o` in, beside a QD `[nevpt2]` among them (#4229).

### The dipole derivative

**A perturbation is generic**: a nuclear coordinate x or a field
component F_c, which enters as H → H − μ_c F_c, μ_c = −r_c an electron's
dipole about the xyz frame's origin; the nuclei's energy does not see the
field. Root I's dipole is then μ_c = Σ_A Z_A R_Ac − ∂E_I/∂F_c, and its
derivative, at `x = 3 A + k`,

```text
∂μ_c/∂x = Z_A δ_kc − d²E_I/dx dF_c
```

as [`hessian.md`](hessian.md), "Intensities", has it. **A field's
integral derivative** is one-electron alone:

```text
I^F = (h^F, 0),     h^F = −Cᵀ μ_c C = Cᵀ r_c C
```

no two-electron part, no fit response (the metric and (mn|P) do not see a
field) and no connection (S^F = 0, so τ^F = τ^xF = 0). Everything a
coordinate takes of I^x a field takes of I^F by the same formula:
F^[F] = h^F D, the right-hand sides (the orbital rows 2 (F(I^F) − F(I^F)ᵀ),
the CI rows 2 w_r Q H(I^F) c_r, the Θ rows 2 (w_r − w_s) H_rs(I^F)) and each
root's E_r^(F) = ⟨c_r|H(I^F)|c_r⟩, minus its electrons' dipole: the
`derivative` module's formulas at `h1 = h^F` with every two-electron and
τ term zero, no `jk_derivative`, `transform_derivative` or `build_jk` pass
run for it.

**The field is the second slot**, as in the DF-MP2 Hessian
([`mp2_hessian.md`](mp2_hessian.md), "The dipole derivative"): the element
(x, F_c) is the Hessian's own sum of "The state-specific Hessian" and "The
state-averaged Hessian" with y → F_c. Its explicit part is

```text
E_xF = Σ D^AO h^[xF] + 2 Σ F^[F]_pq τ^x_pq,        h^[xF] = −∂μ_c/∂x
```

the dipole's gradient integrals at the root's D (the host's
`fb_integrals_host::r_moment_gradient::moment_gradient` at order 1, as the
DF-RHF Hessian's explicit term) and the connection against F^[F]; every
other term of E_xy is zero at a field: the explicit pass and the cross term
(no two-electron part), the connection's second order (τ^xF = 0) and
E^(2)[τ^x, τ^F] (τ^F = 0). `EriManager::hessian` sees no field.

- **State-specific**: d²E/dx dF_c = E_xF + E_xλ λ^F, A λ^F = −∂_F g.
- **State-averaged**, root I: d²E_I/dx dF_c = L_xF + L_xλ λ^F + λ^xᵀ L_λF
  + λ^xᵀ L_λλ λ^F, each term the coordinate's at y = F_c:
  - L_xF is E_xF at root I's densities plus E_xF at z's: z_c's transition
    density and z_o's rotated one K D̄ − D̄ K (z's densities of "The
    state-averaged Hessian"), against the same dipole integrals and τ^x;
    only the one-particle density enters, E_xF having no two-electron
    part.
  - L_xλ λ^F: x's own stack, G_I^x + I^x z, against λ^F.
  - λ^xᵀ L_λF, L_λF = G_I^F + I^F z: I^F z is the third derivative's
    `ThirdDerivative::apply_integrals` at (h = h^F, τ = 0, W = 0), the
    averaged parameter Hessian at I^F along z.
  - λ^xᵀ L_λλ λ^F: root I's own parameter Hessian against λ^F, and
    Λᵀ T(·, Λ^F, z), the field's three columns joining the block of columns
    `ThirdDerivative::apply` takes.
  - Each equal-weight pair holding root I: 2 ℋ^x_Is ℋ^F_Is / (E_I − E_s),
    ℋ^F_Is = H_Is(I^F) + ∇_λ H_Is · λ^F, H_Is(I^F) minus the transition
    dipole ("Root rotations").

So the dipole derivative costs **three more CP columns**, λ^F, beside the
3 n_atom (solved in the same block solve, their right-hand sides from the
same formulas), their columns of the response terms, and nothing in the
explicit pass and no derivative integral past the dipole's.

**Why the two slots agree.** The 2n+1 sum is symmetric in its slots term by
term: L_xF = L_Fx, L_xλ λ^F and λ^xᵀ L_λF trade places, and λ^xᵀ L_λλ λ^F
is symmetric up to the parameter Hessians' rounding. In the state-specific
n+1 form the field second is E_xF + E_xλ λ^F and the field first
E_Fx + E_Fλ λ^x; at converged columns E_xλ λ^F = −λ^xᵀ A λ^F = E_Fλ λ^x by
A's symmetry, so the two are one number. At residuals r^x and r^F the n+1
forms differ by λ^xᵀ r^F − λ^Fᵀ r^x, and the 2n+1 sum moves by
r^x·z^F + r^F·z^x, z^F the field's second-order multiplier: first order
either way, and under the same bound as a coordinate's ("The bound on the
response tolerance", at y = F_c), ‖z^F‖ of the size of λ^F over A's least
curvature. At exact solves the prototype's field block and its transpose
agree to 2.7e-11 e at most, the parameter Hessians' differences ("What the
equations were checked against").

**Dynamic weights.** The same W′ and W″ terms of "Dynamic weights" with
the field in the second slot: E_s^(F) for e_s^y, c_r^F = z·G_r^F for c_r^y
and g_s·λ^F, h_r·λ^F against λ^F, so

```text
L_xF += Σ_rs W′_rs (e_s^x c_r^F + e_s^F c_r^x)        + Σ_rst W″_rst a_r e_s^x e_t^F
L_Fλ += Σ_rs W′_rs (e_s^F h_r + c_r^F g_s)            + Σ_rst W″_rst a_r e_s^F g_t
```

and λ^xᵀ L_λλ λ^F's corrections at g_s·λ^F and h_r·λ^F. The field's
right-hand side is ∂_F F = Σ_r w_r G_r^F + Σ_rs W′_rs E_s^(F) g_r, and λ^F is
solved by the same Woodbury step as the coordinates' columns. The
fixed-weight field terms run at the mix v = e_I + u.

**Not built: the polarizability.** Both slots a field, α_cd =
−d²E_I/dF_c dF_d, is the same sum's field-field block, its explicit part
zero (E is linear in h at fixed parameters); it is out of scope here and
nothing checks it.

### Intensities

A mode's IR intensity is the dipole derivative projected on the normal
modes, I_q = K |Σ_x L_xq ∂μ/∂x|² in km/mol, as [`hessian.md`](hessian.md),
"Intensities", has it: `fb_recipes::harmonic`'s modes of the root's
Hessian, the dipole derivative handed to it as the DF-RHF and DF-MP2
Hessians hand theirs. `hessian.json` gains `dipole_derivative`, its
`3 n_atom × 3` rows in e (element `(x, c)` at `3 x + c`), and
`intensities`, each internal mode's in km/mol, as the DF-RHF Hessian
writes them, with the field columns' CP record beside the coordinates'.

## Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s: the Hessian's first step is the
CASSCF's property step `df_hessian`, `DfHessian<Casscf>`, an impl of its
own beside the blanket one on `df_hessian`'s one slot and `Output`
("What a method implements with its own body", built, #3939), and its
last the property step `hessian`, `Hessian<Casscf>`, an impl of its own
beside the blanket one on `hessian`'s one slot and `Output` (built,
#4392).

After `[casscf]` ([`casscf.md`](casscf.md), "The loop") and beside it:

```text
hessian_shell ───────────────────────────┐
scf ─ … ─ casscf ─ casscf_response ─ df_hessian ─ casscf_hessian_response ─ hessian
```

`hessian_shell` is a read of the CASSCF's `df_hessian`, which gathers S^x, h^x
and M¹ from its first-derivative store, so it joins any plan that holds
the step.

The CASSCF's `df_hessian`'s body is the step's sequence of `fb_mcscf` calls; a
state average's root, its tenants and its passes after the walk, is
`fb_mcscf::df_hessian`'s `RootSpans` and `Root` (#3661); what dynamic
weights add to `casscf_hessian_response`'s terms, the mix's, is its `Mix`
(#3790); where the derivative's runs write, its `Targets` over the
step's `HessianStacks`, and the field's columns and connection, its `Field`
(#3791); the dynamic weights' fold of each root's run, their
combination and the mix's RDMs, its `fold_run`, `combine` and
`mix_rdms` (#3685). `casscf_hessian_response`'s body is the step's sequence
of calls; a state average's root past the CP columns, its four response
terms and its field block, is `fb_mcscf::df_hessian`'s `Sa` (#3686); with dynamic weights the CP
solve's Woodbury term and each root's g_s·λ^x are its `Woodbury` and
`g_lambda` (#3687). `casscf_hessian_response`'s body itself, the step's
`compute` but its reads off the bus, is `fb_mcscf::df_hessian::cp_response`
with its layout `cp_layout` (#3888).

`casscf_response` is the gradient's (a state average's z, and with dynamic
weights each root's Y_r, M, u and v), which the CASSCF's `df_hessian` requests
beside a `[casscf]` of more than one root; a one-root plan has none:

```text
scf ─ … ─ casscf ─ hessian_shell ─ df_hessian ─ casscf_hessian_response ─ hessian
```

Beside `[hessian]`, a `[casscf]` with `dynamic_weights_beta` plans the same
chain, each step's dynamic work in it ("Dynamic weights"); at one root the
key changes nothing and no `casscf_response` is planned. Two converged
dynamic weights that agree are refused by the CASSCF's `df_hessian`, `Unsupported`
naming the pair, by design: an eliminated pair at dynamic weights would
take root I's term at the mix v with the W′ and W″ corrections, and no
derivation of that exists. An eliminated pair under 1e-8 hartree apart is refused at
the CASSCF's `df_hessian`'s start, before its device work, and the mixing rates
by `casscf_hessian_response` ("Root rotations").
`casscf_hessian_response` solves the CP
columns in batches, the widest whose scratch is within `[eri]
mem_per_gpu` (unset, the manager's default), as the derivative's runs
are, and whose block's J/K pass the same limit holds in the ERI buffer;
every column at once on the water. A product of H̃ over a block of k
columns makes two J/K passes of k densities each
(`fb_mcscf::hessian::Hessian::block`), each within the pass the step
demands of the `eri` step at its batch, and H's diagonal one pass a run
of core orbitals. Its response is `G^x_o · λ^y_o +
G^x_c · λ^y_c`, the energy's rows of the CASSCF's `df_hessian`'s right-hand
sides against λ, as formed, and of a state average's root its three terms
summed, L_xλ λ^y twice, once transposed, with the eliminated pairs'
term; `hessian` sums E_xy's
pieces, the host's one-electron, overlap, metric and V_nn terms and the
response. Of one root `hessian.json`'s `terms` are `explicit`
(one-electron, V_nn, three-center, metric and the three cross terms),
`connection` (the three device pieces and `−Σ W S^xy`, the −½ S^xy of
τ^xy) and `response`. Of a state average's root they are `exy`, L_xy, E_xy
at the Lagrangian with z's part folded in: the one explicit pass takes
root I's densities and z's together, so z's part has no piece of its own
and is not written apart; then `lxlambda_lambda` (L_xλ λ^y, which the
total takes with its transpose), `root_hessian`, `third` and `rotation`,
the eliminated pairs' term, zero when no pair holding root I has equal
weights. With dynamic weights the response's first three are at the mix v
and the dynamic z, `root_hessian` Σ_s v_s λ^x · ∇²E_s λ^y, one one-hot
product a root over Λ and z together (a product at v itself is no
average's, v having negative entries), `rotation` zero since every pair
rotates, and two more follow, `dynamic_first`, H′, and `dynamic_second`,
H″, `fb_mcscf::dynamic_hessian::corrections` of the per-root scalars:
E_s^(x) + V_nn^x and every root's one-hot right-hand sides from
the CASSCF's `df_hessian`, g_s·λ^x, a_r = z·g_r over the orbital rows,
z·g_r^(x) against those right-hand sides and z·H_r·λ^x from the root's
product; `hessian.json`'s `terms` are then the state average's five and
those two. A test build alone (`fb-steps`' `test-support` feature) can
run the chain with the corrections off, W′ = W″ = 0: u zero, so v = e_I
and z root I's own, no W′ term on the right-hand sides, the CP solve
without Woodbury and both corrections zero, the fixed-weight Hessian at
the converged weights, which is the case's control ("The bars").

**H̃'s densities at their own rank.** Past ppaa and papa, a product of
the orbital Hessian with a core needs the J and K of two transition
densities of the column's rotation κ (`fb_mcscf::hessian`'s module doc
has the terms), each symmetric, indefinite and low rank:

| Density | Factored | Left factor | Its J/K into |
|---|---|---|---|
| `D₃ = C_core κ[core, rot] C_rotᵀ + tr.` | `L₃ C_coreᵀ + C_core L₃ᵀ` | `L₃ = C_rot κ[core, rot]ᵀ`, `n_ao × n_core` | `G₃ = 2 J − K`, read by the active rows (`γ C_actᵀ G₃ C`) and the core rows |
| `D₄ = C_act γ κ[act, :] Cᵀ + tr.` | `L₄ C_actᵀ + C_act L₄ᵀ` | `L₄ = C (γ κ[act, :])ᵀ`, `n_ao × n_act` | `G₄ = 2 J − K`, read by the core rows (`C_coreᵀ (2 G₃ + G₄) C_rot`) |

`EriManager::build_jk` already contracts a density at its factor's rank,
`fb_integrals::df_eri::Density::Shared(L, R, k)`, as
the RHF K takes C_occ: B half-transformed by R once a pass, then for each
density `Y_Q = B_Q L` and `K += Y Xᵀ` (folded, its transpose added once),
`4 n_aux n_ao² k` flops a density. Every left factor of a pass shares the
one R and k, and `L Rᵀ + R Lᵀ` is symmetric by construction, so no
symmetrising stack is needed (#3287's note is the derivative's, whose `L
Rᵀ` alone is taken). A product therefore makes two passes, the D₃ against
C_core and then the D₄ against C_act, over the block's k columns each.
No new manager call or kernel is needed.

Before (#3134), both densities went into one pass against C_occ, D₃ as
`[L₃, 0]` and `D′ = 2 D₃ + D₄` as `[2 L₃, L₄]`, each at `n_occ` columns:
D₃'s active columns were zeros, and D′ redid D₃'s contraction. A block of
k columns cost `2 n_aux n_ao² n_occ (1 + 4k)` flops; it now costs
`2 n_aux n_ao² (n_core (1 + 2k) + n_act (1 + 2k)) = 2 n_aux n_ao² n_occ
(1 + 2k)`, a half for large k. Decapentaene (n_ao 200, n_aux 976, n_core
33, n_act 6, k 69): 8.5e11 flops a block's passes before, 4.2e11 after.
The J terms (a gemv over B's squares a density, memory-bound) and the
extra gemm the core rows take for `2 G₃ + G₄` are unchanged or small,
and the scratch is unchanged: a column keeps its two left factors at
`n_ao n_occ` each, L₃ in the first's leading `n_core` columns and L₄ in
the second's trailing `n_act`, and the pass the step demands, 2k factors
of `n_occ` columns, holds each of the two smaller ones. Cheaper still
would be a pass that leaves only the rows H̃ reads, `C_occᵀ G C`, in the
MO basis; that is a new manager call, not built.

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `hessian_shell` | The DF-RHF Hessian's ([`hessian.md`](hessian.md), "Steps"): the one-electron second and first derivatives and M¹ by shell pair, on the host, reading nothing | The one-electron store | exists |
| `casscf_response` | As in the gradient ([`casscf_gradient.md`](casscf_gradient.md), "Steps"): z, and with dynamic weights the per-root solves, M, u and v | z_o, z_c, Θ, v; with dynamic weights every root's z_r = −Y_r and g_r, the Woodbury step's | #3088, #3090, #3411 |
| `df_hessian`, `DfHessian<Casscf>` | `fb_mcscf::df_hessian::body` over `BodySpans`, under the manager's lock and every GPU's, at one root's RDMs (a state average's root: the walk at the average's weights and again one-hot on root I, `sa_terms`' `z_c`, then the connection at root I's and z_c's densities and `z_o`'s one explicit pass with them as its base; with dynamic weights no run at the average's weights but one one-hot on every root, each root's run of atoms folded as it ends into the average's right-hand sides, their weighted sum plus Σ_rs W′_rs E_s^(x) g_r on the orbital rows, F^[x], root I's own and the base the mix v's, Σ_s v_s of the roots', and z·G_s^x at `casscf_response`'s z, every root's stacks resident under the host cap and past it one root's, the walk taking the roots one at a time and its record saying so; a host cap that cannot hold one root's refused `Unsupported`; a converged weight under 1e-6 refused `Numerical` naming the root and β before any device work): `derivative`'s walk over the atoms, a run at a time (the widest whose derivative J/K the ERI buffer holds, and at a state average the widest whose scratch in this step and in `casscf_hessian_response` at one CP column and L_xλ's run of one atom is within `[eri] mem_per_gpu`; L_xλ's own run then the widest up to it whose `casscf_hessian_response` holds `sa_terms`' w, `3 own n_aux n_mo²`, `casscf_hessian_response`'s alone and the largest of it, within the same limit: `fb_core_gpu::budget::widest` over the layouts, [`memory.md`](memory.md), "Adaptive widths"), I^x's F^[x], h_eff^x and (tu\|vw)^x through `jk_derivative` and `transform_derivative` and the CP right-hand sides; the gradient's store, partner and pairs at the Lagrangian's functional (the mix v's with dynamic weights), one `EriManager::hessian` pass with the J and core-exchange cross sides, and the active block's Gram matrix from `transform_derivative`; `exy`'s connection terms at F^[x]; the field after the walk ("The dipole derivative"): h^F = Cᵀ r_c C, its stacks by `derivative::Tenants::field`, the stacks' last three columns (a state average's at the average's weights and again one-hot on root I; with dynamic weights one-hot on every root, folded as the coordinates' are, E_s^(F) and Σ_rs W′_rs E_s^(F) g_r with them), and its connection −Σ W^F S^x against the pinned S^x, W^F = C sym(F^[F]) Cᵀ, of one root at the field call's F^[F], of a state average's after the passes at h^F γ, γ = Cᵀ S D S C the Lagrangian's relaxed D in the MO basis (no S⁻¹ shortcut) | E_xy's device pieces by term: explicit pass, J, K and active cross terms, the connection's three; W_PQ, D^AO and W for the host's one-electron, overlap and metric terms, which `hessian` contracts with V_nn^xy; F^[x], the right-hand sides and H̃^x, a coordinate each, where the field runs its three components last; the field's connection, `3 n_atom × 3`; at a state average the right-hand sides at the average's weights, Θ's among them, and at root I's one-hot ones, F^[x] root I's; with dynamic weights those at the mix v, Θ over every pair, E_s^(x) + V_nn^x and z·G_s^x (the field's E_s^(F) and z·G_s^F past them), and every root's one-hot stacks where they are resident | #3097, #3098, #3103, #3106, #3266, #3107, #3378, #3410, #3300, #3442, #3443, #3117, #3939 |
| `casscf_hessian_response` | From the CASSCF's `df_hessian`'s stacks: the 3 n_atom CP columns, with λ^F last (at a state average its Θ rows among them), by the block solve on gpu0 (Woodbury with dynamic weights), I^x z, root I's (or v's) parameter Hessian, T(·, ·, z), the eliminated pairs and the dynamic corrections; at a state average's root the field block's five terms, each the coordinate's at y = F_c, `rotation` by `root_rotation::Tenants::coupling` over the field's H̃^F and λ^F and `root_rotation::term` against the coordinates' ℋ^x, `lambda_lxf` by `sa_terms::Tenants::lxf` at the operator built at z, h^F again from C, and with dynamic weights at the mix v with the corrections' field block, H′ and H″ over every column | λ^x (Θ's at a state average), the response, λ^F and the field block (E_xλ λ^F of one root; of a state average's root its terms by name, `lxlambda_lambda`, `lambda_lxf`, `root_hessian`, `third` and `rotation`, and with dynamic weights `dynamic_first` and `dynamic_second`, summed), and at a state average's root its terms by name (`lxlambda_lambda`, L_xλ λ^y; `root_hessian`; `third`; `rotation`, the eliminated pairs'), the residuals; with dynamic weights each root's g_s·λ^x over every column, the orbital rows' alone (a root's CI gradient vanishes at converged CI), the terms at the mix and `dynamic_first` and `dynamic_second`, H′ and H″ | #3099, #3108, #3100, #3102, #3104, #3105, #3109, #3110, #3379, #3299, #3411, #3412, #3442, #3443, #3301, #3117 |
| `hessian`, `Hessian<Casscf>` | A host step and gpu0's eigensolve: the host terms at the CASSCF's `df_hessian`'s D, W and W_PQ (`fb_integrals_host::df_hessian::whole_terms`, the DF-RHF Hessian's), the sum, its asymmetry and symmetrized form (`fb_mcscf::df_hessian::total`), the frequencies; the dipole derivative, Σ D h^[xF] at the CASSCF's `df_hessian`'s D^AO (at a state average the Lagrangian's relaxed D, with dynamic weights the mix v's) on the host pool, its field connection and the response's field block with the nuclei's charges ("The dipole derivative", `fb_mcscf::df_hessian::dipole_derivative`), handed to the harmonic analysis for the intensities ("Intensities"), a load forming them again from the `dipole_derivative` it read | `hessian.npy`, `hessian.json` | #3108, #3380, #3111, #3442, #3443, #3116, #3301, #3117 |

## Config

| Key | Default | Meaning |
|---|---|---|
| `[hessian]` beside `[casscf]` | | The Hessian of one root, `Hessian<Casscf>`'s table: `load` and `write` its files, `hessian.npy` and `hessian.json`, written by default ([`step_files.md`](step_files.md), "Files"); `[casscf_hessian]`, folded into it, is refused by name ([`derivatives.md`](derivatives.md), "One registry row an instantiation"; #4392), as the gradient's folded into `[gradient]` (#3936) |
| `[hessian] root` | 0 | The root; past the last, or other than a `[gradient] root` beside it (`casscf_response` solves one root's z), is `InvalidConfig` at its line, and so is the key beside any method but `[casscf]`. `casscf_response`, the CASSCF's `df_hessian` and its `hessian` read it |
| `[casscf] response_tolerance` | 1e-10 | The Z-vector's and every CP column's bound on its unreduced true residual ("The bound on the response tolerance"); not positive is `InvalidConfig` |
| `[hessian] terms` | | As the DF-RHF Hessian reads it ([`hessian.md`](hessian.md), "Config"): which terms `hessian.json` lists |
| `[df_hessian]` beside `[casscf]` | | The CASSCF's `df_hessian`'s table: `load` and `write` its files, off by default ([`step_files.md`](step_files.md), "Files"); `cross_pair_threshold`, the SCF's screen, is refused `InvalidConfig` naming `[casscf]`; `[casscf_df_hessian]`, folded into it, is refused by name ([`derivatives.md`](derivatives.md), "One registry row an instantiation"; #3939) |

Refused, each naming what it found: a saddle, a negative curvature of A met
by the CP solve; a singular H̃, by the probe column's ρ under its bar
(#3099); an eliminated pair under 1e-8 hartree apart; a mixing rate above
10 per bohr; with dynamic weights a root's weight under 1e-6 and a singular
`1 + M W′`. `hessian.json` holds `root`, the weights, of a state average
`z` (the Z-vector's true residual and products) and `cp` (the CP columns'
largest unreduced residual, products and ρ); the eliminated pairs' term
is `terms`' `rotation` (#3299), and with dynamic weights
`dynamic_weights_beta` and `mix` (v) join it, `weights` the converged ones
and `terms` `dynamic_first` and `dynamic_second` past the five, a load
refusing a record of another β. Each
file and its load are [`step_files.md`](step_files.md)'s, added by the
step's issue.

## What it holds

In doubles. `dim` is the CI's determinant count, `n = 3 n_atom`, s a run's
atoms.

| Step | On the host | On gpu0 |
|---|---|---|
| `df_hessian`, `DfHessian<Casscf>` | state-specific, the gradient's store and partner, `n_aux n_occ²` each, charged and refused past the host cap; a state average's, `n_aux n_occ n_mo` each, in `sa_terms`' pinned scratch; the pairs' fitted vectors; the terms, `n²` each; F^[x], the right-hand sides and H̃^x, `n_x (n_mo² + n_pairs + nroots · dim + nroots²)`, `n_x` n and the field's three past it, and its connection, `3 n`; with dynamic weights every root's F^[x] and right-hand sides besides, `nroots n_x (n_mo² + n_pairs + nroots · dim + nroots − 1)`, where the host cap holds them, else one root's, `n_x (n_mo² + n_pairs + nroots · dim + nroots − 1)`, each root's in turn, the walk a root at a time folding each into the sums as its run ends, and E_s^(x) and z·G_s^x, `nroots n_x` each, z·G_s^x at z's orbital and CI parts read down from gpu0 into pinned host ends, `n_pairs + nroots · dim`; pinned, S^x of every coordinate and a run's h^x, `(n + 6 s) n_ao²`, and the field's r_c, h^F, sym(F^[F]) and W^F, `6 (n_ao² + n_mo²)`, at a state average with S and D and the relaxed F^[F], `2 n_ao² + 3 n_mo²` | the pass's batches in the ERI buffer; the field's r_c and W^F (at a state average S, D and a product first), a product and h^F, `3 n_ao² + n_ao n_mo + 3 n_mo²`, at a state average with the relaxed F^[F], `3 n_mo²`; the active block's Gram, `3 s n_aux n_act²`; a run's derivative blocks (`fb_mcscf::derivative`'s), the run's s fitted as "Steps" has it; the connection's B over every MO pair, `n_aux n_mo²`, and its R^x and `R^y Γ` of every coordinate a chunk of the aux functions at a time, `3 s n_aux n_occ²` each, never every coordinate's R whole, at a state average B′ beside B and R′ in R's room; none of `sa_terms`' w, h, τ and covectors, which only `casscf_hessian_response`'s L_xλ and L_λF read |
| `casscf_hessian_response` | λ^x, `n_x (n_pairs + nroots · dim + n_Θ)`; the terms, `n²` each; the field's block, `3 n`, and at a state average its five terms, `15 n`, seven with dynamic weights, `21 n`; at a state average pinned, the eliminated pairs' ℋ, `n_x nroots²`, and θ^x, `n nroots²`, and every root's term, `n² nroots`, the field's `3 n nroots` in its room, and h^F's tenants (r_c, a product and h^F, pinned r_c and h^F), L_λF, `3 (n_pairs + nroots · dim + n_Θ)`, and the terms over every column, `(n + 2 n_x) n_x`; with dynamic weights g_s·λ^x, `nroots n_x` (beside a QD `[nevpt2]` each root's D_x a_r past it, `nroots n_x` more), and pinned Λ with z past it, `(n_x + 1)(n_pairs + nroots · dim + n_Θ)`, one root's product over them, `(n_x + 1)²`, the one-hot weights, `nroots²`, and the per-root scalars a_r and z·H_r·λ^x, `nroots (1 + n_x)`, and z's host end read down from gpu0, `n_pairs + nroots · dim` | a block of CP columns and their four CG vectors; H's block of them, `k (n_mo² + 2 n_ao n_occ + 2 n_ao²)` at k columns; at a state average `sa_terms`' w, `3 s n_aux n_mo²`, and its h and τ, `3 s n_mo²` each, at the CASSCF's `df_hessian`'s run of s atoms, held in this step alone; one product's scratch ([`casscf.md`](casscf.md), "Where it runs and what it holds"); with dynamic weights G and the roots' z_o and z_c, `nroots (2 n_pairs + nroots · dim)`, uploaded from `casscf_response`'s |
| `hessian`, `Hessian<Casscf>` | the sum and the modes, `n²` each, the dipole derivative, `3 n`, and the intensities, `n`, the weights, with dynamic weights v, and under `[hessian] terms` the parts, `n²` each (three of one root, five of a state average's, seven with dynamic weights) | the eigensolve |

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"); each issue's own
row is its Acceptance.

| Held | Bar | From | Issue |
|---|---|---|---|
| The prototype's Hessian against the Richardson difference (h = 1e-3, 2e-3 bohr) of its own analytic gradient | 1e-7 hartree/bohr² | the gradient's 1e-10 over h, with the difference's residual truncation, [`mp2_hessian.md`](mp2_hessian.md)'s bar for the same construction | #3094 |
| The prototype's asymmetry; its sum over atoms per axis | 1e-10 of max \|H\|; 1e-8 | the terms' rounding and the λ derivatives' differences; translational invariance | #3094 |
| Equal weights without the eliminated term; dynamic weights with W′ = W″ = 0 | miss by more than 1e-2; by more than ten times the bar | the term is what the case tests | #3094, #3111 |
| The fixed-weight references regenerate; their `hessian` against `relaxed_fd` | 1e-8 of each root's Hessian's largest, `relaxed_fd` through its `hessian` (the generator's 1e-7); 1e-6 | the polish at 1e-12 over the SA Hessian's least eigenvalue (`test_casscf_hessian_reference.py`'s `REGENERATION`); the fixture's bar | #3095, #3907 |
| `fock_x`, the CP right-hand sides; the explicit pass's pieces; `exy` and its connection terms | 1e-9 of the largest; 1e-9; 1e-8 hartree/bohr² | the fit's solves at the JKFIT conditioning, no CASSCF solve in them | #3097, #3098, #3103 |
| λ^x against the fixture; the Θ rows against a hand elimination | 1e-7 of each block's largest; 1e-9 | the fixture's own solve tolerance | #3099 |
| T(·, ·, z), I^x z, root rotations, L_xy's z part | 1e-7 hartree/bohr² each | `df_sacasscf_hessian_gpu.cpp`'s bars | #3100, #3104, #3105, #3106, #3266, #3109, #3302, #3299, #3460, #4001, #4002 |
| L_xy's z part behind `sa_terms`' `lxy` against the same pieces assembled by hand; and against `exy_z` | 1e-10 of the larger of the two terms the assembly subtracts; 1e-7 hartree/bohr² | the subtraction's rounding: the assembly takes E_xy at γ + γ_T less E_xy at γ, each near 0.9 hartree/bohr² on the water, to leave a z part near 1e-2, while `lxy` takes z_c's E_xy at ω = 0 and cancels nothing (measured 1.0e-11 to 3.8e-11 against about 9e-11 on the gfx1200, and `lxy` within 4.1e-12 of `exy_z`); `exy_z`'s own bar | #3460 |
| W″ against the difference of W′ at 5e-6 Eh; its sums | 1e-8; 1e-13 | the h² truncation, at β = 10 2.3e-8 at 1e-5 Eh and a quarter of it at 5e-6; rounding | #3102 |
| The total, state-specific and every fixed-weight root, against the fixture's `hessian`; asymmetry; sum rule | 1e-7; 1e-8; 1e-7 | the CP residuals through the first-order form | #3108, #3110, #3380, #3299 |
| (0.4, 0.4, 0.2)'s total against `relaxed_fd`; three equal weights' total less the eliminated term against it; H₂CO SA-2's H·d against PySCF's difference | 1e-6; more than 1e-2; twice its recorded error estimate plus 1e-7 | the fixture's bar; the term is what the case tests; the difference's error and the two codes' solves | #3299 |
| The dynamically weighted H_I·d against the reference's difference | twice its recorded error estimate (under 1e-7) plus 1e-7 | the difference's error and the loop's convergence | #3101, #3111 |
| Beside a QD `[nevpt2]` at β = 3, each root's d · (E_s^(x) + V_nn^x + g_s·λ^x) through the Woodbury columns against the five-point difference of the converged roots' energies (`dw_qd_nevpt2/dw_casscf_root_gradients.json`) | twice its recorded error estimate (near 4e-7, the energies' 1e-10 over h = 2.5e-4) plus 1e-8 | the difference's error; the loop's convergence in the analytic side | #4229 |
| The prototype's dipole derivative against the Richardson difference in the field (F = 2.5e-4, 5e-4 a.u.) of its own analytic gradient | 1e-7 e | the gradient's 1e-10 over a field step of 1e-3, with the difference's residual truncation, [`mp2_hessian.md`](mp2_hessian.md)'s bar for the same construction; the step is a quarter of that because the truncation, not the rounding, binds ("What the equations were checked against") | #3113 |
| The prototype's dipole derivative's sum over atoms per axis, less the charge times the identity | 1e-8 e | translational invariance; the terms' rounding | #3113 |
| Three equal weights without the eliminated term; dynamic weights at β = 10 with W′ = W″ = 0 | the dipole derivative misses by more than 1e-6 e, ten times the bar | the term is what the case tests | #3113 |
| The dipole derivative's references: each element's recorded error estimate (the two field steps' difference); their sum over atoms, less the charge | under 1e-7 e, or the generator refuses to write; 1e-7 e | the analytic gradients' 1e-10 over the field step; on a water with an equal-weight pair a step of 1e-3 a.u. leaves a truncation of 2e-7 to 4e-6 e, so the step is the prototype's 2.5e-4 or whatever meets the estimate's bar | #3114 |
| A field's orbital and CI right-hand sides against the central difference in the field (±1e-4 a.u.) of the orbital gradient and the CI residual at fixed parameters; E_r^(F) against minus each root's dipole from its 1-RDM | 1e-10 of the largest element; 1e-12 | the energy is linear in the field at fixed parameters, so the difference is exact to rounding | #3115 |
| The device dipole derivative against #3114's references | each element within twice its recorded error estimate plus 1e-7 e | the references' own error; the two codes' solves through dipole integrals of a few bohr | #3116, #3117, #3301 |
| The device dipole derivative at three equal weights less the field's eliminated term | misses its reference by more than ten times the bar for at least one root | the term is what the case tests | #3301 |
| The device dipole derivative's sum over atoms per axis, less the charge times the identity | 1e-7 e | translational invariance, at the device bar | #3116, #3117, #3301 |
| The IR intensities, the stretched water state-specific, against the reference's | 0.1 km/mol | [`hessian.md`](hessian.md)'s intensities' bar: the dipole derivative's error and the modes' turn by the Hessian's 1e-7 | #3116 |

## What the equations were checked against

Before any code, `tools/emit/casscf_hessian_prototype.py` (numpy and
PySCF, the `tools` group) assembled every term as this page gives it over
PySCF's analytic first and second derivative integrals and compared each
root's total with a Richardson central difference (h = 1e-3, 2e-3 bohr)
of its own analytic relaxed gradient, re-solved at every displaced
geometry. Its energy and integrals are
`cpp-final:tools/emit/casscf_hessian_reference.py`'s. The parameter
Hessians are sixth-order differences of the exact gradient (the
exponentials' Fréchet derivatives); the third-derivative action
T(·, ·, z) is the closed form of `cpp-final:src/mcscf/third_derivative`
(Faà di Bruno over (e^K, V e^A), the energy a polynomial in a general U
and in the roots), the prototype's `ThirdDerivative`, #3100's host
reference. The water is the stretched C1 water, CAS(4,4), 6-31G /
cc-pVDZ-JKFIT; the dynamically weighted cases the skew H₂CO, SA-2
CAS(4,3), cut to STO-3G / cc-pVDZ-JKFIT, the smallest basis that has every
term (at 6-31G one such case took 528 s for the same 2.5e-10). One run,
`OMP_NUM_THREADS=8`, 459 s with the dipole derivative's field differences,
every check within its bar:

| Case | Off the Richardson difference, by root (hartree/bohr²) | Asymmetry / max \|H\| | Sum over atoms | Control |
|---|---|---|---|---|
| Water, state-specific | 2.1e-9 | 1.1e-11 | 5.6e-12 | |
| (0.5, 0.5) | 3.0e-9, 3.0e-9 | 2.9e-12, 5.0e-12 | 6.1e-12 | without the eliminated term 4.9e-2, 4.9e-2 |
| (0.7, 0.3) | 7.7e-10, 1.8e-9 | 2.7e-12, 3.0e-12 | 5.9e-12 | |
| Three equal | 8.6e-9, 2.4e-8, 1.5e-8 | 5.0e-12, 8.4e-13, 4.7e-13 | 6.0e-12 | without the eliminated terms 5.2e-2, 0.48, 0.48 |
| (0.5, 0.3, 0.2) | 5.3e-9, 2.2e-8, 2.3e-8 | 4.7e-12, 9.5e-12, 7.3e-12 | 6.1e-12 | |
| (0.4, 0.4, 0.2): pair (0, 1) eliminated, (0, 2) and (1, 2) rotating | 8.3e-10, 1.7e-9, 1.1e-9 | 4.9e-12, 4.5e-12, 1.8e-12 | 5.9e-12 | roots 0 and 1 without the eliminated term 4.8e-2 |
| H₂CO, β = 3 Eh⁻¹ (weights 0.546, 0.454; u = ±1.2e-3), root 0 | 1.1e-10 | 1.4e-12 | 6.5e-12 | with W′ = W″ = 0 1.7e-3 |
| H₂CO, β = 10 Eh⁻¹ (weights 0.839, 0.161; u = ±1.7e-3), root 0 | 1.7e-10 | 4.8e-13 | 5.2e-12 | with W′ = W″ = 0 8.5e-4 |

The asymmetry left is the parameter Hessians' differences: each term of
E_xy is symmetric to 3e-15 and Λᵀ T Λ to 4.1e-15. Before the closed form,
T was a mixed sixth-order difference of the exact gradient, its rounding
1.3e-11 absolute, and (0.4, 0.4, 0.2) root 0 stood at 1.12e-10 of
max \|H\| = 0.126, past the bar (#3143).

**The closed form against the difference.** The prototype keeps that
difference (step 2e-2) as a printed cross-check of Λᵀ T Λ at every root's
z, its bar the difference's own error estimate, its distance from the same
difference at step 4e-2 (truncation 64 times, rounding a quarter). Λ is
the 3 n_atom columns and the three field columns, the field's λ^F, a
response to 1 a.u., the larger:

| Case | Closed form off the difference, by root | The difference's error estimate, by root | max \|Λᵀ T Λ\| |
|---|---|---|---|
| (0.5, 0.5) | 2.4e-11, 2.4e-11 | 1.3e-9, 1.3e-9 | 0.11 |
| (0.7, 0.3) | 2.7e-11, 4.8e-11 | 9.1e-10, 2.2e-9 | 0.28 |
| Three equal | 5.7e-10, 2.5e-10, 1.3e-10 | 3.6e-8, 1.4e-8, 7.0e-9 | 1.5 |
| (0.5, 0.3, 0.2) | 2.1e-10, 1.3e-10, 8.8e-10 | 6.6e-9, 6.0e-9, 1.8e-8 | 2.2 |
| (0.4, 0.4, 0.2) | 7.0e-10, 1.1e-9, 3.6e-10 | 1.6e-8, 1.3e-8, 3.2e-8 | 4.3 |
| H₂CO, β = 3, root 0 | 2.5e-12 | 1.6e-10 | 2.9e-2 |
| H₂CO, β = 10, root 0 | 8.6e-13 | 5.4e-11 | 8.5e-3 |

**The dipole derivative.** The same run assembled each root's Hessian
over the 3 n_atom coordinates and the three field components ("The dipole
derivative") and held its field block, ∂μ_c/∂x, against a Richardson
central difference in the field (F = 2.5e-4, 5e-4 a.u.) of its own
analytic relaxed gradient at H − μ·F, re-solved at every field point; the
difference's error estimate is its gap to the same difference at twice the
step, over 15. **The step is a quarter of the issue's 1e-3**: at 1e-3 and
2e-3 the three-equal water's roots 1 and 2 stood 3.7e-6 e off and the
(0.5, 0.5) water's root 1 2.0e-7, the difference's h⁴ truncation (16
times smaller a halving, 8.6e-10 at 1.25e-4, the analytic value the limit):
their transition dipoles over gaps of 0.07 and 0.12 Eh turn the roots into
each other within a few 1e-3 a.u. The bar stays 1e-7 e:

| Case | Off the field difference, by root (e) | The difference's error estimate, by root | Sum over atoms less the charge | Control |
|---|---|---|---|---|
| Water, state-specific | 2.2e-10 | 1.2e-10 | 6.6e-15 | |
| (0.5, 0.5) | 2.3e-10, 6.3e-10 | 4.3e-10, 8.3e-10 | 2.6e-14 | without the eliminated term 5.6e-2, 5.6e-2 |
| (0.7, 0.3) | 4.4e-11, 2.5e-10 | 1.1e-10, 4.1e-10 | 3.4e-14 | |
| Three equal | 1.2e-9, 1.4e-8, 1.4e-8 | 7.8e-11, 1.4e-8, 1.4e-8 | 7.2e-14 | without the eliminated terms 6.8e-2, 3.0, 3.0 |
| (0.5, 0.3, 0.2) | 2.4e-9, 2.3e-8, 2.0e-8 | 2.1e-9, 2.2e-8, 1.9e-8 | 5.2e-14 | |
| (0.4, 0.4, 0.2) | 3.0e-8, 7.9e-8, 6.6e-8 | 2.4e-8, 7.0e-8, 5.9e-8 | 8.6e-14 | roots 0 and 1 without the eliminated term 6.1e-2 |
| H₂CO, β = 3, root 0 | 5.4e-10 | 3.5e-11 | 1.1e-14 | with W′ = W″ = 0 1.8e-3 |
| H₂CO, β = 10, root 0 | 3.2e-10 | 2.7e-12 | 2.3e-14 | with W′ = W″ = 0 1.7e-3 |

Each gap tracks its difference's error estimate: what is left is the
difference's, not the equations'. The largest, (0.4, 0.4, 0.2) root 1 at
7.9e-8 against an estimate of 7.0e-8, has a thin margin, and it is the
difference's own truncation, as the estimate shows. The field block and
its transpose agree to 2.7e-11 e at most, the parameter Hessians'
differences; the largest |∂μ/∂x| is 3.4 e, on the three-root averages'
upper roots.

Beside them, at every case's reference geometry, to rounding:

| Checked | Found |
|---|---|
| The cross term's J pairs, core-exchange sides and active Gram matrix against the dense r^x Γ^AO r^y, at each root's densities | 4.2e-14 at most |
| The explicit pass from the gradient's store and pairs (widened by z_o, Θ in z_c) against the dense Γ^AO, at every root's whole Lagrangian | 4.7e-14 at most |
| λ^x by Woodbury against the direct solve of (A + G W′ Gᵀ), the field columns among them | 1.0e-15 |
| The dipole's gradient integrals (`int1e_irp`) against a fourth-order difference of `int1e_r` at 1e-4 bohr | 6.3e-12 |

Not checked by it: anything about batches, layouts, GPUs or the store
forms' device calls, which are the pieces' own cases; the refusals'
bounds (a degenerate pair, the mixing rate, the weight floor), which no
case comes near; the intensities, which are [`hessian.md`](hessian.md)'s
projection of the checked dipole derivative; and the polarizability, which
is not built.

## What a run measured

All-trans decapentaene, C₁₀H₁₂ (22 atoms, the idealized planar geometry
of [`casscf_gradient.md`](casscf_gradient.md), "What a run measured"), in
cc-pVDZ / cc-pVDZ-JKFIT (200 AOs, 976 aux functions), CAS(6,6) over
canonical orbitals 33–37 and 42, `conv_tol_grad` 1e-8. The cases are one
root, and root 1 of two roots at equal weights, at (0.7, 0.3) and at
`dynamic_weights_beta` 3 (converged weights 0.587, 0.413). Each column is
one run of the release binary on the RTX 3080 (sm_86, 10 GB, CUDA, driver
580.126.20), at commit a630bc54, on 2026-12-10, with the card's lock held
for the set and no other process on the card before or after each run.
`[resources]` and `[eri]` are the defaults (`devices = [0]`, `mem_per_gpu`
unset) and `sync_stages = true`. The times are not held to a bar.

Times are each step's `run` from `timing.json`, out of execute mode.
Counts are the steps' own lines and the scopes' counts: a J/K pass is a
`contract` scope, and a walk is `derivative`'s `walk` scope. The host's
load average was 70 to 81 through the set, from other work on the box,
so host-side times are inflated; the passes on the card are not.

| | One root | Two roots, equal, root 1 | (0.7, 0.3), root 1 | β = 3, root 1 |
|---|---|---|---|---|
| Execute mode; its gradient's; the ratio | 313.5 s; 8.73 s; 36× | 658.3 s; 28.44 s; 23× | 668.4 s; 28.27 s; 24× | 673.9 s; 33.13 s; 20× |
| `casscf`; `casscf_response` | 7.6 s; — | 23.3 s; 3.3 s | 24.1 s; 3.3 s | 26.5 s; 5.8 s |
| `casscf_df_hessian` | 28.3 s, 9 % | 191.4 s, 29 % | 193.8 s, 29 % | 189.7 s, 28 % |
| its derivative: runs of atoms; walks, J/K passes; time | 1 of 22; 4, 66; 18.7 s | 22 of 1; 176, 132; 58.0 s | 22 of 1; 176, 132; 59.8 s | 22 of 1; 176, 132; 60.7 s |
| its explicit pass, passes; cross terms | 2.3 s, 1; 3.9 s | 4.5 s, 2; 10.9 s | 4.5 s, 2; 10.0 s | 4.5 s, 2; 9.0 s |
| its `explicit` scope whole, the rotation's walks and J/K passes in it at a state average | 7.4 s | 133.2 s: 440, 134 | 133.8 s: 440, 134 | 128.7 s: 440, 134 |
| `casscf_hessian_response` | 276.2 s, 88 % | 439.0 s, 67 % | 446.0 s, 67 % | 450.6 s, 67 % |
| its CP columns, products, J/K passes; the solve | 69, 1729, 3059; 276.0 s | 66, 1815, 4110; 373.5 s | 66, 1738, 4098; 379.7 s | 66, 1765, 4106; 378.3 s |
| With H̃'s products a J/K pass a block and H's diagonal a pass a run of core orbitals (#3134; commit 2476d97a against it, the same day on the same card, load under 8): execute mode; the solve's J/K passes; `casscf_hessian_response` | 248.2 s → 199.1 s; 3060 → 102; 222.0 s → 172.9 s | not rerun | not rerun | not rerun |
| With each of H̃'s densities at its own rank, D₃ against C_core and D₄ against C_act in two passes (#3594; commit ff505884 against it, the same day on the same card): execute mode; the solve's J/K passes; their half-transforms, K; `casscf_hessian_response` | 198.5 s → 145.1 s; 102 → 192; 90.5 s → 68.7 s, 67.4 s → 34.8 s; 172.6 s → 119.2 s | not rerun | not rerun | not rerun |
| its largest unreduced residual; the probe's ρ | 2.4e-10; 0.215 | 6.1e-11; 0.155 | 6.3e-11; 0.234 | 7.4e-11; 0.224 |
| root I's parameter Hessian, its J/K passes; T(·, ·, z); L_xλ | —; —; — | 5.9 s, 100; 19.3 s; 40.1 s | 6.3 s, 100; 20.4 s; 39.4 s | 12.2 s, 202; 19.6 s; 40.3 s |
| `casscf_hessian` | 0.22 s | 0.16 s | 0.19 s | 0.13 s |
| Step scratch on gpu0, device: `casscf_df_hessian`, packed | 2.81 GiB | 3.41 GiB | 3.41 GiB | 3.41 GiB |
| The budget's device charge, `total`; the process's peak | 4.08 GiB; 5664 MiB | 4.69 GiB; 6286 MiB | 4.69 GiB; 6286 MiB | 4.69 GiB; 6286 MiB |

The gradients' runs are the same configs with `[gradient]` in place of
`[hessian]`. Their `casscf` is the same loop. Their `casscf_response`
took 3.1, 2.8 and 6.3 s and their `casscf_df_gradient` 0.45, 0.91,
1.10 and 1.16 s. Device bytes are the process's `used_memory` from
`nvidia-smi`, sampled every 100 ms. As in the gradient, what the peak
holds past the charge (1.6 GiB) is the context, the handles and the
derivative kernels' stack, which [`memory.md`](memory.md), "Caps and
margins", leaves to the device margin.

Where the time goes:

- **The CP solve.** It is the Hessian, 88 % of one root's and two thirds
  of a state average's. It makes one J/K pass a column a product, at
  84 ms each: 3059 to 4110 passes for 1729 to 1815 products, the block
  product of `fb_mcscf::hessian::Hessian::block` (#3096) uncalled. With
  it (#3134) one root's 69 columns take one pass a block product, 102
  passes in all, but a pass of 138 densities costs 1.6 s: each column's
  own half-transform and exchange contraction stay, and only C_occ's
  half-transform is shared, so the response falls by a fifth, not by the
  passes' thirtyfold. With each density at its own rank (#3594, "Steps")
  the passes' flops halve; K's time halves with them, but the
  half-transforms fall by a quarter, the D₄ pass's six-column gemms
  running well under the card's rate, so the response falls by 31 %.
  One root's 69 columns are the 66 coordinates and the field's three
  (#3442). Its largest unreduced residual, 2.4e-10, is past the
  response tolerance's 1e-10 (#3511).
- **The derivative walk.** At a state average it takes runs of one atom,
  where one root takes all 22 in one. That is the width whose scratch
  fits `[eri] mem_per_gpu` (#3452). Since #3478 `sa_terms`' `3 s n_aux
  n_mo²` is held in `casscf_hessian_response` alone, which cut the plan's
  device total from 5.04e9 to 4.10e9 bytes. Since #3595 the connection
  holds R and R′ a chunk of the aux functions at a time, not every
  coordinate's (1.57e9 bytes of them), so `casscf_df_hessian`'s scratch
  at a run of one atom is 1.20e9 bytes, under `[eri] mem_per_gpu`, and
  L_xλ takes a run of its own, so B^x (`3 own n_aux n_mo²`, 974 MB an
  atom) no longer sets the derivative's. The run is two atoms, the plan's
  total 3.52e9: `casscf_hessian_response` at one CP column is 2.09e9
  bytes at a run of one and 2.16e9 at three, past the limit.
- **The `explicit` scope** of a state average's root (z_c's walks, the
  rotated pass and the connection) was 129 to 134 s, 60 s of it in
  scopes. Since #3510 every piece of a derivative run, of the rotated
  F^\[x\] and of the rotated explicit pass is a scope of its own, and
  the step's scopes hold all but 5.7 s of its 125.3 s (95 %; 4.4 s of
  the rest is the explicit pass's `launches`, whose only child is the
  host's `cells`). One run of (0.7, 0.3), root 1, at runs of two atoms,
  on the same card at commit 06282517 with this change, `sync_stages`:
  `derivative` 36.6 s and `explicit` 88.6 s, the latter z_c 36.5 s
  (the derivative run's pieces again, at the two signs), the
  connection 2.5 s and z_o 49.6 s (the rotated F^\[x\] 26.5 s, the
  rotated connection 5.0 s, the rotated explicit pass 18.2 s, of it the
  r-gauge walk 5.8 s). What was unscoped is, largest first: the
  fitted derivative transform, `b derivative`, 12.0 s in each of
  `derivative` and z_c and 10.6 s in the rotated F^\[x\] (34.7 s, 28 %
  of the step), whose walk has no scope of its own in the manager; the
  host's assembly a coordinate, 5.4 s in each run's set (10.8 s,
  9 %); and the r-gauge walk, 5.8 s. Neither the stacked
  `jk_derivative` (#3376) nor the wider run (#3478) touches the first
  two: the transform is per coordinate, and the assembly is host loops
  a coordinate. The transform over (C, C_act) a run also repeats at
  every run of the same point, 63 ms each, about 4 s in all.
- **The third derivative.** T(·, ·, z) is 20 s and L_xλ 40 s at every
  state average. Dynamic weights cost a second one-hot parameter Hessian
  (12 s against 6 s) and nothing else past the fixed weights' run.
- **The ratio to the gradient** is 36 at one root and 20 to 24 at a state
  average, whose gradient carries its CASSCF's 28 to 31 macro iterations.

## Where each piece is built

| Piece | Issue |
|---|---|
| This page and its prototype | #3094 |
| The fixed-weight references | #3095 |
| The relaxed Hessian's block and coupled products | #3096 |
| `derivative`: F^[x] and the CP right-hand sides | #3097 |
| The explicit two-electron part | #3098 |
| `zvectors`, the CP block solve | #3099 |
| `third_derivative` | #3100 |
| The dynamically weighted references | #3101 |
| W″ and the dynamic corrections | #3102 |
| `exy`, the connection terms | #3103 |
| `root_rotation` | #3104 |
| I^x z | #3105 |
| L_xy's z_o part | #3106, #3266 |
| `df_hessian`, `DfHessian<Casscf>` | #3107 |
| The CASSCF's `df_hessian` at a state average's root | #3378 |
| The CASSCF's `df_hessian` with dynamic weights: every root's one-hot walk, the W′ right-hand side, E_xy at the mix v | #3410 |
| The CASSCF's `df_hessian` with dynamic weights past the host cap: the walk a root at a time, z·G_s^x folded per root, and the weight floor | #3300 |
| `casscf_hessian_response` at a state average's root: λ^x with Θ, L_xλ, T(·, ·, z) and root I's own Hessian | #3379 |
| `casscf_hessian_response` with dynamic weights: λ^x by the block solve's Woodbury path from `casscf_response`'s kept z_r and g_r, each root's g_s·λ^x | #3411 |
| `casscf_hessian_response` with dynamic weights: the terms at the mix v (L_xλ over the mix's right-hand sides, Σ_s v_s ∇²E_s a root at a time, T at the dynamic z), the per-root scalars and the W′ and W″ corrections, `dynamic_first` and `dynamic_second` | #3412 |
| `hessian`, `Hessian<Casscf>`, state-specific, and its frequencies | #3108 |
| The CASSCF's `hessian` at a state average's root: the sum, `hessian.json`'s fields, `[hessian] root`'s refusals, the plan and the example | #3380 |
| A state average's pairs of equal weights in the steps: the eliminated term, `rotation`, and the refusals | #3299 |
| The state-averaged z terms | #3109, #3302 |
| A state average's root at any fixed weights | #3110 |
| The dynamically weighted Hessian from the config: setup's refusal lifted, `hessian.json`'s β and v, the control with the corrections off, the example | #3111 |
| "What a run measured" | #3112 |
| "The dipole derivative" and "Intensities", the prototype's finite-field check | #3113 |
| The dipole derivative's references | #3114 |
| A field as a perturbation in `fb-mcscf` | #3115, #3381 |
| The field's relaxed density, `gradient::Tenants::lagrangian`'s d, against finite-field energies | #3382 |
| The dipole derivative of one root in the steps | #3442 |
| The dipole derivative of a state average's root at distinct fixed weights in the steps | #3443 |
| The same at a pair of equal weights: ℋ^F and the field's eliminated term | #3301 |
| The intensities in the steps, fixed weights, and the examples' dipole derivative | #3116 |
| The same with dynamic weights | #3117 |
| The CASSCF's `hessian`'s sum and dipole derivative as `fb_mcscf::df_hessian` functions over the shared host terms | #3688 |
| The CASSCF's `df_hessian`'s body and its scratch as `fb_mcscf::df_hessian::body` and `BodySpans` | #3886 |
| `casscf_df_hessian` as `DfHessian<Casscf>` on `df_hessian`'s slot, `[casscf_df_hessian]` folded into `[df_hessian]` | #3939 |
| `casscf_hessian` as `Hessian<Casscf>` on `hessian`'s slot, its record `CasscfHessianRecord` in `HessianOutput`, `[casscf_hessian]` folded into `[hessian]` | #4392 |
| A state average's root's Hessian composed in `fb-mcscf`'s tests from `body`, `cp_response`, `total` and `dipole_derivative` | #3889 |

## Out of scope

As the milestone states: the polarizability, the conventional path, a
semi-numerical Hessian and the cubic. The NEVPT2 Hessian builds on this
page: [`nevpt2_hessian.md`](nevpt2_hessian.md).
