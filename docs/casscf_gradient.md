# Rust rebuild: the CASSCF gradient and the nonadiabatic coupling

This page is the design of record for `[gradient]` beside `[casscf]`,
the analytic nuclear gradient of one root of a converged DF-CASSCF
([`casscf.md`](casscf.md)), state-specific, state-averaged at any fixed
weights and dynamically weighted, and for `[casscf]` with `[nac]`,
the nonadiabatic coupling between two of its roots. It is written before
its milestone, from `cpp-final:src/mcscf/gradient/README.md`,
`cpp-final:src/mcscf/nac/README.md`, `cpp-final:src/mcscf/transition/README.md`
and `cpp-final:src/response/zvector/README.md`, with the milestone's
decisions in place of the C++ tree's; the dynamically weighted cases are
new. It keeps what spans the pieces: the equations with every factor
fixed, the store each case hands the manager, the steps and what each
holds, the config, the bars and the issue that builds each piece. Each
piece's own spec is its rustdoc page ([`design.md`](design.md), "Where a
design lives"). Each rule it states has a row in [`rules/mcscf.md`](rules/mcscf.md),
"The CASSCF gradient and coupling". The CASSCF Hessian builds on this
page (#3094), and so do the NEVPT2 gradient and coupling
([`nevpt2_gradient.md`](nevpt2_gradient.md)).

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which ERI | The SCF's `EriManager` and its aux set alone, as the energy's ([`casscf.md`](casscf.md), "The decisions") | Every correlated method reads the preceding SCF's fit; no method aux set, no second manager |
| The two-electron terms | **One store and a list of Coulomb pairs**, one `EriManager::gradient_stores` pass ([`mp2_gradient.md`](mp2_gradient.md), "The store"): the derivative integrals are walked once a gradient, whatever the case | The gradient is linear in Γ and W_PQ; the store's shape is the DF-MP2 gradient's, so no new pass and no change to `integrals/gpu/src/df_eri/gradient.rs` ("The store and the pairs") |
| The store's shape | Left factor C_occ; right factor C_occ for a functional alone (`n_occ × n_occ`), C (`n_occ × n_mo`) once the orbital response is in it; scale −1; partner the unfitted pairs T over the same factors | Every term fits it, the response's κ folded into the slab since C κ lies in C's span; the prototype held each case to PySCF ("What the equations were checked against") |
| The functional | One form for every case: ω E_cc + E_act(γ, Γ) at a core weight ω, 1 for a root and 0 for a coupling or a mix summing to 0 | The energy is affine in the active RDMs at fixed orbitals, so a root, a mix, z_c's transition RDMs and a coupling's numerator differ only in (γ, Γ, ω) |
| The Z-vector | `fb_recipes::pcg` over the CI-relaxed Hessian H̃ ([`casscf.md`](casscf.md), "The CI-relaxed Hessian"), one column, the true residual, one restart, after the block solve's probe column, which refuses a saddle of the averaged energy; z_c in PySCF's `gen_g_hop` coordinates, unweighted; Θ read off z_c's part along the roots | The C++ tree's solve, which `zvector`'s tests hold; its Schur block solve, `BlockTenants::solve`, is the Hessian's and the NEVPT2 Lagrangian's ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The Z-vector's right-hand sides"), and the coupled solvers are not ported |
| Dynamic weights | One Z-vector a root and a correction u from them, by the Woodbury identity, the rest the fixed-weight Lagrangian at the converged weights | The weights' response is rank `nroots`, so the operator H̃ + G W′ᵀ Gᵀ is never formed ("Dynamic weights") |
| Where it runs | The Z-vector and the densities on gpu0 in fp64, every J and K and the derivative pass through the manager over every GPU; the one-electron terms and the CSF term on the host | As the energy's: nothing is split but the manager's passes, so a result is the same on any GPU count by construction |

## The equations

### Conventions

The energy's, [`casscf.md`](casscf.md), "Orbitals, pairs and conventions":
C's columns are core (i, j), active (t, u, v, w), virtual (a), any orbital
p, q, x, y; `n_occ = n_core + n_cas`; the packed pairs x_pq, p > q,
κ_pq = x_pq, κ_qp = −x_pq; g the orbital gradient, `g_pq = 2 (F_pq − F_qp)`;
γ and Γ spin-summed in `make_rdm12`'s convention. The fit is
[`gradient.md`](gradient.md), "The equations": M = (P|Q) = L Lᵀ,
B = L⁻¹ (P|mn), (pq|rs) = Σ_Q B_Q,pq B_Q,rs, and G(X) = J(X) − ½ K(X) of
an AO matrix X over the fit. With

```text
D_c = 2 C_core C_coreᵀ        D_a = C_act γ C_actᵀ
T_Q,xp = (C_occᵀ B_Q C)_xp     T^w = T, n_aux × n_occ × n_mo; T its occupied block
fit(A) = L⁻ᵀ A                 d_X = fit(B vec X), X's fitted Coulomb vector
```

T is `EriManager::transform` of C by C_occ, `transform(C, C_occ)` (the
call's first factor C, its second C_occ), which lays it out as
[`mp2_gradient.md`](mp2_gradient.md), "The store", does: `(Q, x, p)` at
`Q + n_aux (x + n_occ p)`. Every gradient is `n_atom × 3`, hartree/bohr.

### The functional

At fixed orbitals the CASSCF energy is affine in the active RDMs:

```text
E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ)
E_cc      = V_nn + Σ (h + ½ G(D_c)) · D_c                  the core's own energy
E_act     = Σ (h + G(D_c)) · D_a + ½ Σ_tuvw (tu|vw) Γ_tuvw
```

A root's energy is E_1(γ_I, Γ_I). ⟨I|H|J⟩ between orthogonal roots is
E_0 at the symmetrized transition RDMs, since V_nn and E_cc multiply
⟨I|J⟩ = 0. Σ_s v_s E_s is E_ω at Σ_s v_s (γ_s, Γ_s) with ω = Σ_s v_s.
Every case below is the gradient of E_ω at some (γ, Γ, ω), plus, where
the orbitals respond, the orbital response at the state average. Its
generalized Fock is the energy's ([`casscf.md`](casscf.md), "The energy
at fixed orbitals") with the core columns at ω:

```text
F_pi = 2 (ω F^I + F^A)_pi      F_pt = Σ_v F^I_pv γ_vt + Σ_uvw (pu|vw) Γ_tuvw      F_pa = 0
```

F^I including h; at ω = 0 the core columns lose 2 F^I, PySCF's
`gen_g_hop_active`.

### The gradient

```text
dE/dR = Σ D dh − Σ W dS + Σ Γ_P,mn d(mn|P)/dR + Σ W_PQ d(P|Q)/dR + ω dV_nn
D = ω D_c + D_a                 W = C sym(F) Cᵀ
```

dh is T′ + V′; −Σ W dS is the symmetric connection C(R) = C (1 − ½ S′_MO),
∂E/∂U_pq = 2 F_pq, so only F's symmetric part counts. D and W go to the
host's one-electron terms; Γ and W_PQ are the store's and the pairs'.

### The store and the pairs

E₂ = ½ (D_c|D_c) ω + (D_c|D_a) − ¼ ω K(D_c)·D_c − ½ K(D_c)·D_a
+ ½ Σ Γ_tuvw (tu|vw), (X|Y) the fitted Coulomb product. Its exchange and
active–active parts are **one store**, its Coulomb part **two pairs**.

**The store**, `n_aux × n_occ × n_occ`, scale s = −1, left and right
factors C_occ, element by element:

| Rows | Columns | S⁰_Q,xy |
|---|---|---|
| i core | j core | ω T_Q,ij |
| i core | t active | Σ_u T_Q,iu γ_ut |
| t active | u active | −½ Σ_vw Γ_tuvw T_Q,vw |
| t active | i core | 0 |

so core row i is `Σ_q T_Q,iq G_qp`, G = diag(ω 1_core, γ): the core
exchange −Σ_i Σ_pq G_pq (ip|iq), the DF-RHF exchange at ω = 1 and γ = 0.
`gradient_stores` fits it in place, S = fit(S⁰), and

```text
Γᴷ_P,mn = −2 Σ_xy S_P,xy C_mx C_ny          Wᴷ = W[S⁰, T] = ½ (S cᵀ + c Sᵀ),  c = fit(T)
```

**The rule behind it.** A two-electron energy `s Σ_Q Σ_xy T_Q,xy S⁰_Q,xy`
with S⁰ = 𝒬(T) linear and self-adjoint in the pair index has
`Γ = 2 s Σ S L R` and metric weight `−s W[S⁰, T]`, so at s = −1 the
partner is T itself, the DF-RHF gradient's and the DF-MP2 gradient's
convention. Every store on this page is at s = −1 against T.

**The pairs.** A list of pairs (v_i, X_i), each a fitted vector against an
AO density, is `gradient_stores`' `Γᴶ = Σ v_i ⊗ vec X_i` and
`Wᴶ = −¼ Σ (v_i e_iᵀ + e_i v_iᵀ)`, e_i = d_{X_i}: the derivative of
½ Σ_i (v_i | X_i) whenever Σ_i v_i ⊗ x_i is symmetric (each pair beside
its swap, or v_i = d_{X_i}), which every list here is. Pairs sharing a
density are one pair, their vectors added. The functional's two:

| v | X |
|---|---|
| ω d_{D_c} + d_{D_a} | D_c |
| d_{D_c} | D_a |

that is ½ ω (D_c|D_c) + (D_c|D_a), the C++ tree's `D ⊗ d − D_a ⊗ d_a`
regrouped so that no large core term cancels and ω is one factor.
W_PQ = Wᴷ + Wᴶ.

### The state-averaged Lagrangian

Root I of a state average is not stationary in the averaged orbitals, so
its gradient is that of

```text
L = E_I + z_o · g_o + Σ_r z_c,r · g_c,r       g_c,r = 2 w_r (H₀ − E_r) c_r
```

g_o the averaged orbital gradient over the packed pairs, (z_o, z_c) the
Z-vector:

- **The Z-vector.** H̃ z_o = −g_I, g_I the orbital gradient at root I's own
  RDMs and the averaged orbitals, by `fb_recipes::pcg` on the one-column
  H̃ product, preconditioned by 1 / diag(H) (a pair under 1e-8 left
  unscaled), from zero, to ‖r‖ ≤ `response_tolerance` in at most 200
  products; one more product for the true residual, and a true residual
  in (t, 1.5 t] restarts once from it to t / 2. H̃'s CI response is built
  at τ = 1e-2 of t, at least 1e-10, and each `pcg` here relaxes it as its
  directions shrink: a product along p stops its response at
  `τ ½ √(ν / ‖p‖)`, ν the first direction's norm, which keeps the gap
  between the recurrence's residual and the true one, `Σ α_k g_k` over
  the products' errors g_k (inexact Krylov: Simoncini and Szyld 2003, van
  den Eshof and Sleijpen 2004), at most the fixed τ's while the residual
  falls geometrically (`fb_mcscf::zvector`, "Inexact products", has the
  sum). The true residual is still what is checked. z_c is the last product's δ with every root
  projected out, in PySCF's `gen_g_hop` coordinates, **unweighted**: root r's
  CI row is `(H₀ − E_r) z_c,r + P H′(z_o) c_r = 0`.
- **A saddle is refused.** Before the Z-vector, once an H̃, the probe
  column of the Hessian's CP solve, the same function
  (`fb_mcscf::zvector::Tenants::probe`; [`casscf_hessian.md`](casscf_hessian.md),
  "Config"): H̃ u = −s for a fixed unit s by the same `pcg` to its own
  stop, a residual of 1e-2 / √n over the n pairs (the looser of that and
  the Z-vector's tolerance), each product's CI response at 1e-8 of its
  right-hand side, the bar's own resolution, or H̃'s stop if looser
  (`fb_mcscf::zvector`, "The block solve", 2., has both arguments). A direction with `p·Ap ≤ 0` met on the way, or the
  Rayleigh quotient −u·s / u·u at or under 1e-8 of max diag(H), is a
  `Divergence` naming it: the CASSCF stopped at a saddle point of the
  averaged energy, or a singular one, where the gradient is still that
  stationary point's but the Z-vector's `pcg` on an indefinite H̃ has
  no convergence guarantee and its own Krylov space need not meet the
  negative direction. Water cc-pVDZ SA-2 at (0.7, 0.3) over `active`
  [2, 3, 5, 6] is such a point (#3404), 30 mEh above the default active
  space's minimum, and so is the same at (0.5, 0.5) (#3579): from the
  C₂ᵥ RHF the loop keeps the mirror, both roots are A₁ and the inactive
  1b₁ is left out of the space, and H̃ (PySCF's `gen_g_hop` over the
  same fit, the CI eliminated) has two negative modes, B₁ (that 1b₁ into
  an active a₁) at −9.2e-2 and −5.0e-2 and B₂ at −3.8e-3 and −9.1e-3,
  while over the A₁ pairs its least is +6.5e-2 and +6.1e-2. Every
  right-hand side at that point is A₁, an orbital one and a QD-NEVPT2
  one alike (the roots' pair products A₁ too), so a Z-vector's Krylov
  space meets neither mode but by rounding; the probe's s, spread over
  every pair, does. With dynamic weights the probe runs once before the
  roots' solves; a coupling's last solve is on the same H̃. Its cost is
  one more solve's products, from a unit s spread over every pair: on
  the four Cs water examples (a debug build at f0203e30, the RTX 3080,
  CUDA, without the probe and with it, one run each) the response's
  solve went from 100 to 276 ms (`casscf_sa_gradient.toml`), 198 to 391
  (`casscf_dw_gradient.toml`), 69 to 237 (`casscf_nac.toml`) and 287 to
  474 (`casscf_dw_nac.toml`, the gap-scaled tolerance). In one process
  the Z-vectors after it are the same to the bit as without it: `pcg`
  starts from zero and H̃'s products keep no state.
- **The rotations among the roots.** At unequal weights each pair r < s
  whose weights differ past 1e-8 of the larger is a parameter of the
  averaged energy, with curvature 2 (w_r − w_s)(E_s − E_r). H̃ eliminates
  it already (its CI response carries the other roots' part); its
  multiplier is z_c,r's part along c_s before the projection,
  Θ_sr = ½ (c_s · z_c,r − c_r · z_c,s), and it enters as z_c,r + Σ_s Θ_sr c_s.
  A gradient's right-hand side along Θ is zero, the roots being
  eigenvectors. At equal weights Θ is zero. Left out, the C++ tree measured
  3.3e-3 hartree/bohr at three roots (0.5, 0.3, 0.2).
- **z_c's transition RDMs.** Σ_r z_c,r · 2 w_r (∂H) c_r is the derivative of
  E_0 at γ_T = Σ_r w_r (⟨z_r|E|c_r⟩ + ⟨c_r|E|z_r⟩), and Γ_T alike, z_r the
  rotated z_c,r: half the difference of `rdm12` of c + z and of c − z at the
  weights. They carry no core energy. So E_I and this piece are one
  functional, **E_1 at (γ_I + γ_T, Γ_I + Γ_T)**, the store and pairs above.
- **The orbital response.** z_o · g_o is the derivative of the averaged
  energy along C → C (1 + ε κ), κ = κ(z_o), so z_o · ∂g_o/∂R is that
  derivative of the gradient formula at the averaged RDMs (γ̄, Γ̄), ω = 1:
  every term with each C in turn replaced by C̃ = C κ.

The response's pieces, added to the functional's at (γ_I + γ_T, Γ_I + Γ_T):

```text
D_cL = 2 (C̃_core C_coreᵀ + C_core C̃_coreᵀ)     D_aL = C̃_act γ̄ C_actᵀ + C_act γ̄ C̃_actᵀ
D   += D_cL + D_aL
W   += C sym(F_L) Cᵀ
F_L  = F̄ κᵀ + [(F^I + F̄^A) κ + V_cL + V_aL] γ_c + [F^I κ + V_cL] γ̄_a + R
V_XL = Cᵀ G(D_XL) C
R_pt = Σ_uvw [Σ_x κ_xu (px|vw) + κ_xv (pu|xw) + κ_xw (pu|vx)] Γ̄_tuvw
```

F̄ and F̄^A at (γ̄, Γ̄); γ_c places twice its bracket's core columns and
γ̄_a its active columns through γ̄; R's integrals are ppaa's and papa's.
F κᵀ, not κᵀ F: C Cᵀ = S⁻¹ is stationary along an antisymmetric κ, so W's
response is C sym(F_L) Cᵀ with this F_L, not with dF/dε (the prototype holds
the two against each other). V_cL and V_aL are two J/K sums of one pass,
D_cL a left factor C̃_core against C_core and D_aL C̃_act γ̄ against C_act.

**The store widens to `n_occ × n_mo`**, the right factor C, κ folded into
the slab since C̃ = C κ lies in C's span:

```text
T_L,xy   = Σ_p (κ_px T^w_Q,yp + κ_py T^w_Q,xp)                          the occupied block's response
S⁰^w_Q,xp = [S⁰(T; ω, γ_I + γ_T, Γ_I + Γ_T) + S⁰(T_L; 1, γ̄, Γ̄)]_xp       p occupied, zero past it
          + Σ_y (S̄⁰_Q,xy + S̄⁰_Q,yx) κ_py                                  every p,  S̄⁰ = S⁰(T; 1, γ̄, Γ̄)
```

S⁰(·; ω, γ, Γ) the table above. Its partner is T^w, the scale −1, and
`Wᴷ = W[S⁰^w, T^w]` is the functional's weight plus the response's
`W[S̄⁰_L, T] + W[S̄⁰, T_L]` exactly, the folded columns against T^w's
virtual ones. Γᴷ's two C̃ terms fold the same way because Γ is read
symmetric in m and n. Nothing else of the pass changes: T^w is the
DF-MP2 gradient's T, one transform.

**The pairs** of the Lagrangian are ½ ω (D_c|D_c) + (D_c|D_a^L) +
(D_c|D_cL + D_aL) + (D_a^SA|D_cL), D_a^L = C_act (γ_I + γ_T) C_actᵀ and
D_a^SA = C_act γ̄ C_actᵀ, merged by density:

| v | X |
|---|---|
| ω d_{D_c} + d_{D_a^L} + d_{D_cL} + d_{D_aL} | D_c |
| d_{D_c} | D_a^L + D_aL |
| d_{D_c} + d_{D_a^SA} | D_cL |
| d_{D_cL} | D_a^SA |

five fitted vectors, each `EriManager::coulomb_vector`. The one-electron D
and W, the store and the pairs then go through the gradient above, once.

### A mix

Σ_s v_s dE_s/dR for v of any sign summing to 1 within 1e-12 is the
Lagrangian at (γ_v, Γ_v) = Σ_s v_s (γ_s, Γ_s), ω = 1, combined on the
host from each root's one-hot `rdm12`, with the Z-vector's right-hand side
Σ_s v_s g_s, the gradient at (γ_v, Γ_v). A v summing to 0 within 1e-12 is
the same at ω = 0: the core's own energy and V_nn weigh Σ v = 0, the
store's core–core block and the first pair's ω d_{D_c} go, F's core
columns lose 2 F^I, and the right-hand side is g(γ_v, Γ_v) − g(0, 0), the
transition orbital gradient's form. z_c's transition RDMs and the orbital
response are a root's, core included. A v summing to neither is refused.
A root is the one-hot v; the equations are linear, so a mix's multipliers
are Σ_s v_s of the roots'.

### Dynamic weights

With `[casscf] dynamic_weights_beta` the weights are w_r(E), sech² of the
energies ([`casscf.md`](casscf.md), "Dynamic weights"), and the orbitals
satisfy

```text
C(x, R) = Σ_r w_r(E(x, R)) g_r(x, R) = 0
```

E_r(x) the roots' energies at orbital parameters x, the CI relaxed, g_r
their orbital gradients, and W′_rs = ∂w_r/∂E_s, each of whose rows and
columns sums to 0 (the weights depend on differences and sum to 1).

**The derivation.** dE_I/dR = ∂_R E_I + g_Iᵀ ẋ, and differentiating C,

```text
(H̃ + G W′ Gᵀ) ẋ = −(Σ_r w_r ∂_R g_r + G W′ ∂_R E)
```

G = [g_r] the per-root gradients as columns, H̃ = Σ_r w_r ∇g_r the
CI-relaxed Hessian at the converged weights. With z = −(H̃ + G W′ᵀ Gᵀ)⁻¹ g_I,

```text
dE_I/dR = ∂_R E_I + zᵀ Σ_r w_r ∂_R g_r + (Gᵀz)ᵀ W′ ∂_R E
```

The CI rows are unchanged: ∂E_s/∂c_s = 0 at eigenvectors, so the weights
see the CI only through the orbitals. **By Woodbury**, with
Y_r = H̃⁻¹ g_r and the symmetric `nroots × nroots` M = GᵀY: writing
a = Gᵀz, z = −Y e_I − Y W′ᵀ a, so

```text
(1 + M W′ᵀ) a = −M e_I         u = W′ᵀ a         z = −Y (e_I + u)
dE_I/dR = Σ_s v_s ∂_R E_s + z_vᵀ Σ_r w_r ∂_R g_r,    v = e_I + u,  z_v = −Y v
```

the fixed-weight Lagrangian at the converged weights for the mix v, z_v its
own Z-vector. u sums to 0, since W′'s columns do, so v sums to 1. For a
functional with orbital gradient b in place of g_I, M e_I is Yᵀ b, and the
Lagrangian is that functional's at the converged weights plus
Σ_s u_s E_s.

**What it takes** (`fb_mcscf::dynamic_response`, and `casscf_response`'s
`dynamic` module, which holds the roots' z in step scratch). One Z-vector
a root, (z_o, z_c, Θ) at right-hand side g_r, one column at a time; M_rs = −g_r · z_o,s by dots on gpu0; a and u by
a host LU of the `nroots × nroots` system, a singular one refused naming β
(the fixed point is then not isolated); the mix's multipliers
Σ_s v_s z_s with no further solve. For root I's gradient that is the mix
v = e_I + u, which the CASSCF's `df_gradient` hands
`fb_mcscf::gradient::Tenants::lagrangian` in the one-hot mix's place, at
the converged weights `casscf` reports (built, #3090). At one root the
weights are 1 and the key changes nothing: the state-specific chain runs. For a coupling it is the core-off functional at
γ^IJ + Σ_s u_s γ_s (and Γ alike), b = g^(IJ), its multipliers one solve
at g^(IJ) + Σ_s u_s g_s or the per-root ones combined, the two equal by
linearity to the solves' tolerance: `casscf_response` takes the one more
solve, every solve at the gap-scaled tolerance, and the CASSCF's `df_gradient`
hands `fb_mcscf::gradient::Tenants::coupling` that u at the converged
weights (built, #3092). `nac.json` records β, the converged weights and
u.

### The coupling

```text
d_IJ = ⟨I|∂J/∂R⟩ = h_IJ / (E_J − E_I) + d^CSF_IJ
```

- **Bra and ket** are PySCF's `kernel(state=(I, J))`, ⟨I|∂J⟩ (its
  docstring has the order backwards), so d_IJ = −d_JI, h_IJ = h_JI and
  d^CSF_IJ = −d^CSF_JI; d_IJ changes sign with either root's CI phase,
  and nothing fixes a phase.
- **The numerator** h_IJ is the Lagrangian at the symmetrized transition
  RDMs (γ^IJ, Γ^IJ) (`fb-ci`'s `trans_rdm12`), ω = 0, **with no CI and no
  rotation right-hand side**: the CI half of d_IJ comes from
  ⟨c_I|H₀|c_J⟩ = 0, which holds at every geometry, so h_IJ is E_0(γ^IJ,
  Γ^IJ) differentiated with the averaged orbitals relaxed and the pair's
  CI held. Its right-hand side is g^(IJ) = g(γ^IJ, Γ^IJ) − g(0, 0): only
  the pairs (p, i), i core, move, each by −4 F^I_pi, equal to PySCF's
  `gen_g_hop_active` vector. At unequal weights the Z-vector still
  returns a nonzero Θ, the orbitals' coupling to the rotations, folded in
  as for a root. h_IJ is translation-invariant.
- **The Z-vector's tolerance** is `response_tolerance` times |E_J − E_I|,
  the gap taken in [1e-2, 1] hartree, since h_IJ is divided by the gap
  after the solve.
- **The CSF term**, the determinants' motion with the basis:
  `d^CSF_IJ[A, k] = ½ G[Dᵀ − D][A, k]`, D = C_act γ^IJ C_actᵀ at
  `trans_rdm1(I, J)` (γ^IJ_pq = ⟨I|E_pq|J⟩, the transpose of PySCF's),
  G[a][A, k] = Σ_{m on A} Σ_n a_mn ⟨∂m/∂A_k | n⟩ the overlap's half
  derivative on the bra's centre, PySCF's `_nac_csf` at its
  tm1 = C_a (γᵀ − γ) C_aᵀ. It is not translation-invariant;
  electron-translation factors drop it.
- **The options**, PySCF's of the same names:

| `mult_ediff` | `use_etfs` | The total |
|---|---|---|
| false | false | h_IJ / (E_J − E_I) + d^CSF (the default) |
| false | true | h_IJ / (E_J − E_I) |
| true | false | h_IJ + (E_J − E_I) d^CSF |
| true | true | h_IJ |

Without `mult_ediff` a gap under 1e-10 hartree is `Unsupported`, refused
by `casscf_response` before its solve.

## Steps

What these steps share with every method's derivatives, the property
steps and the density contract, is [`derivatives.md`](derivatives.md)'s:
the gradient's steps are the property steps of the CASSCF, `Casscf`,
`DfGradient<Casscf>` and `Gradient<Casscf>` impls of their own,
`Densities<Casscf>` reading the pass's D and W and
`OneElectronGradient<Casscf>` the blanket one ("What a method
implements with its own body", built, #3936), and the coupling's
`Nac<Casscf>`, an impl of its own (built, #3938).

After `[casscf]` ([`casscf.md`](casscf.md), "The loop"):

```text
one root:        scf ─ … ─ casscf ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
a state average: scf ─ … ─ casscf ─ casscf_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
a coupling:      scf ─ … ─ casscf ─ casscf_response ─ df_gradient ─ nac
```

`casscf_response` and the CASSCF's `df_gradient` serve both requests, `[gradient]` and `[nac]`; which
functional they build comes from the plan, not from a key of their own.

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `casscf_response` | On gpu0 under the manager's lock (H̃'s J and K through the manager on every GPU): H̃'s probe column, refusing a saddle ("The state-averaged Lagrangian"), then the Z-vector of the run's functional, root `[gradient] root`'s g_I (else `[hessian] root`'s, a Hessian's z), a coupling's g^(IJ) at its gap-scaled tolerance, or with dynamic weights one solve a root, M, u and the mix's multipliers, of a coupling one more solve at g^(IJ) + Σ_s u_s g_s. Not in a one-root plan | z_o, z_c, Θ (or the mix's and v, of a coupling u), the products and the true residuals; with dynamic weights also every root's own z_r and g_r on the host, which the Hessian's Woodbury step reads ([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights") | #3088, #3090, #3091, #3092, #3411, #3404 |
| `df_gradient`, `DfGradient<Casscf>` | Under the manager's lock and every GPU's: D, W, T^w, the store, its partner and the pairs, and one `gradient_stores` pass; of a coupling the CSF matrix Dᵀ − D on gpu0 after it | `df_gradient`'s one `Output`: the three-center term, W_PQ, the store and its partner, and D and W read back; of a coupling Dᵀ − D read back | #3087, #3088, #3091, #3936 |
| `densities`, `Densities<Casscf>` | On gpu0: the pass's D and W copied and uploaded | D and W on the host and gpu0 | #3936 |
| `one_electron_gradient`, `OneElectronGradient<Casscf>` | A host step, the blanket one: the one-electron terms at D and W and ω dV_nn, by `fb_integrals_host::df_gradient` | The four terms | #3936 |
| `gradient`, `Gradient<Casscf>` | A host step: Σ W_PQ d(P\|Q) and the three-center term, the sum, the root, the weights, the response's report, the dynamic weights and NEVPT2's record | `gradient`'s one `Output`, the gradient, its terms, and the CASSCF's record | #3087, #3936 |
| `nac`, `Nac<Casscf>` | A host step: `fb_mcscf::nac::numerator`, h_IJ's one-electron and metric terms and sum, `csf_term`, the CSF term by the overlap's half derivative, and `combine`, the total by the options, in the host pool | `nac`'s one `Output`, the total, h_IJ and d^CSF, and the CASSCF's record | #3091, #3657, #3938 |

## Config

| Key | Default | Meaning |
|---|---|---|
| `[casscf]` with `[gradient]` | | The gradient of one root, state-specific, of a state average at any fixed weights, or dynamically weighted (built, #3087, #3088, #3090): the flat property table requests the CASSCF's gradient ([`step.md`](step.md), "Targets and intermediates"), `casscf_response` planned before the gradient's steps where `[casscf] nroots` passes one; with `dynamic_weights_beta` it solves one Z-vector a root ("Dynamic weights") |
| `[casscf]` with `[nac]` | | The coupling between two roots at fixed weights (built, #3091) or dynamically weighted (built, #3092, "Dynamic weights"): `[nac]` is a flat property table, requesting the CASSCF's row, `Nac<Casscf>` ([`step.md`](step.md), "Targets and intermediates"), its `load` and `write` beside the keys below, `casscf_response` and the CASSCF's `df_gradient` planned before it at the numerator's functional; beside `[gradient]` it is refused, `InvalidConfig` at its line |
| `[gradient] root` | 0 | The root, 0-based; past the last is `InvalidConfig` naming the key, and given beside any method but `[casscf]` it is refused, `InvalidConfig` at `[gradient]`'s line (#3088) |
| `[gradient] terms` | false | As the RHF gradient reads it ([`gradient.md`](gradient.md), "Config"): `gradient.json` holds the five terms, `kinetic`, `potential`, `overlap`, `two_electron` and `nuclear_repulsion`, beside their sum |
| `[casscf_response]`, `[df_gradient]`, `[gradient]`, `[nac]` `load`, `write` | off; off; on; on | Each step's files ([`step_files.md`](step_files.md), "Files"); `[casscf_df_gradient]` and `[casscf_gradient]`, folded into `[df_gradient]` and `[gradient]`, are each refused by name ([`derivatives.md`](derivatives.md), "One registry row an instantiation") |
| `[casscf] response_tolerance` | 1e-10 | The Z-vector's absolute bound on its true residual, before a coupling's gap scaling; not positive is `InvalidConfig` naming the key (#3088) |
| `[nac] states` | (required) | `[I, J]`, bra and ket; equal, missing or past the last root is `InvalidConfig` naming the key |
| `[nac] mult_ediff` | false | "The coupling" |
| `[nac] use_etfs` | false | "The coupling" |

A coupling under fewer than two roots is refused. The multiplicity
refusal of `"gradient"` does not apply: the RDMs are spin-summed and an
ROHF start is taken. `gradient.json` holds the root's `energy` and the
CASSCF's `gradient_norm` (‖g‖) beside the gradient (#3087), `root`, `weights` and, of a state
average, `response_residual` and `response_products`, the Z-vector's true residual and H̃'s
products (#3088), and with dynamic weights `dynamic_weights_beta`
(β), `mix` (v) and `response_residuals`, each root's true residual,
`response_residual` then the largest and `response_products` the sum
(#3090);
`nac.npy` and `nac.json` are the coupling's (#3091), `nac.json` with
`weights` and with dynamic weights `dynamic_weights_beta` and `mix` (u)
(#3092), and
`casscf_csf_matrix.npy` beside the CASSCF's `df_gradient`'s files its CSF
matrix. A load of `gradient.json` requires the fields its run's plan
writes, of a state average `response_residual` and `response_products`
(#3971). Each file and its load are
[`step_files.md`](step_files.md)'s, added by the step's issue.

## What it holds

In doubles. `dim` is the CI's determinant count.

| Step | On the host | On gpu0 |
|---|---|---|
| `casscf_response` | Θ, `nroots (nroots − 1) / 2`, a rotation a pair of roots; with dynamic weights v and a residual and a product count a root, M and the LU, `nroots²`, and every root's z_r and g_r, `nroots (2 n_pairs + nroots · dim + nroots (nroots − 1) / 2)` | z_o, n_pairs, and z_c, `nroots · dim`, the functional's or with dynamic weights the mix's; the strings and the two sigmas' tables, H₀'s and H′'s, and the active-space integrals' scratch; in step scratch the active-space integrals, γ and Γ, the four Fock matrices, H's store and g_I, one H̃ product's scratch ([`casscf.md`](casscf.md), "Where it runs and what it holds") and the Z-vector's, the CG's vectors of n_pairs among them (`fb_mcscf::zvector::Spans`); with dynamic weights G in g_I's place, `nroots · n_pairs` (of a coupling g^(IJ) past it), every root's z_o and z_c, `nroots` times the above, its Θ and their reads pinned, and the dots' (`fb_mcscf::dynamic_response::Spans`); of a coupling the last solve's Z-vector's, its right-hand side, n_pairs, and u |
| `df_gradient` | T^w and the store, `n_aux n_occ n_mo` each (`n_occ²` without the response), charged and refused past the host cap; W_PQ, `n_aux²`; D and W read back, `n_ao²` each; the fitted vectors, pinned; with the response F^A, F̄, F_L and R, `n_mo²` each, formed from F^I, ppaa and papa | the transform's and pass two's batches in the ERI buffer; the active-space integrals at the solution, ppaa and papa `n_mo² n_act²` each, γ and Γ, and F^I, F^A and F, `n_mo²` each; the pairs' densities, D and W, `n_ao²` each; with the response its densities and their J/K sums, `n_ao²` each, and the left factors `2 C̃_core` and `C̃_act γ̄`, `n_ao n_occ` each: C̃ itself is never formed; the store's widened rows' two products on gpu0, `n_aux n_occ²` and a chunk of T's and the store's occupied rows, whole orbitals' `n_aux n_occ` each within 64 MiB, its end pinned (#4368) |
| `densities` | D and W, `n_ao²` each | D and W, `n_ao²` each |
| `one_electron_gradient`, `gradient`, `nac` | the terms, `3 n_atom` each; of a coupling `df_gradient`'s D, W and Dᵀ − D, `n_ao²` each | nothing |

The `eri` step makes the ERI buffer at the largest least of the plan's
calls: the transform at `n_occ` by `n_mo`, the fitted Coulomb vector, the
fit's column of the store and its partner, and pass two at k = `n_mo`
(`n_occ` for one root), beside the active-space integrals' and the Fock's
J/K pass at the solution, so a too-small `[eri] mem_per_gpu` is refused
naming the key before the SCF runs (the CASSCF's `df_gradient`'s demand, #3087).

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The references are
PySCF's density-fitted CASSCF over the same aux set and the tree's basis
JSON, built over a DF-RHF sharing its `with_df` so W is fitted as the
energy is; where PySCF has no method (unequal weights, dynamic weights),
a difference over its own outer loop, generated and committed.

| Held | Bar | From | Issue |
|---|---|---|---|
| The references regenerate | energies 1e-9 hartree, gradients 1e-8 hartree/bohr, couplings 1e-8 bohr⁻¹; a difference's recorded error estimate under 1e-6 | PySCF's solves polished to \|g\| < 1e-10, the gradient first order in what is left; 1e-10 energies over h = 5e-3 | #3078, #3079, #3080 |
| z_o by (p, q) and z_c against PySCF's `Lvec`; on the stretched water every block against the fixture's z | 1e-7 in magnitude; 1e-9 of each block's largest | PySCF's Lagrange solve and the CI response's 1e-8; the fixture's exact z | #3083 |
| Every term and the total, state-specific, against `df.grad.casscf`; the total's sum over atoms | 1e-8 hartree/bohr; 1e-9 | the gradient first order in the two solves' residuals | #3084, #3087 |
| Every root of H₂CO SA-2 against `df.grad.sacasscf`; the stretched water's roots against the fixture; a mix against Σ v_s times the roots' | 1e-8; 1e-9; 1e-10 of the largest | the state-specific bar; no solve but the Z-vector's; two Z-vectors at 1e-10 | #3085, #3088 |
| W′ against its central difference at 1e-5 Eh; its row and column sums; the operator identity (H̃ + G W′ᵀ Gᵀ) z_o + b | 1e-8; 1e-14; 1e-8 in norm | the difference's h² truncation; rounding; the solves' 1e-10 through M's conditioning | #3086 |
| The dynamically weighted gradient and coupling along the reference's displacement, against its difference; the same at u = 0 | twice the reference's error estimate, plus 1e-8 (over the gap for the coupling); misses by more than ten times that | the difference's own error; the correction is what the case tests | #3090, #3092 |
| h_IJ, d^CSF and d_IJ against PySCF's couplings, up to the phase s_I s_J; d_IJ = −d_JI; the transition terms against `grad_elec_active`; g^(IJ) against `gen_g_hop_active` | 1e-8 relative to the total's largest; 1e-9 relative; 1e-9; 1e-8 | the loop's first order; two solves at the scaled tolerance; no solve; the CASSCF's convergence | #3089, #3091 |
| The coupling at unequal weights against the overlap difference | twice the reference's error estimate | PySCF refuses unequal weights | #3091 |

## What the equations were checked against

Before any code, `tools/emit/casscf_gradient_prototype.py` (numpy and
PySCF, the `tools` group) assembled every term as this page gives it, the
store, its partner, the pairs and W_PQ in `gradient_stores`' form, and
contracted them on the host with PySCF's `int3c2e_ip1`, `int3c2e_ip2` and
`int2c2e_ip1`, the one-electron terms at the page's D and W. Each CASSCF
was mc1step's, polished by Newton steps to |g| < 1e-10. One run:

| Checked | Found |
|---|---|
| H₂O CAS(4,4) cc-pVDZ / cc-pVDZ-JKFIT: the store and pairs' own energy against PySCF's; the gradient against `df.grad.casscf`; its sum over atoms | 4.3e-14 hartree; 4.8e-14 hartree/bohr (max \|g\| 1.8e-2); 7.5e-15 |
| The skew H₂O, the same | 8.5e-14; 2.6e-14 (max 1.7e-2); 1.2e-14 |
| H₂CO SA-2 CAS(4,3) [0.5, 0.5], roots 0 and 1, the Lagrangian at PySCF's own multipliers through the widened store, against `df.grad.sacasscf` | 2.6e-14 and 7.1e-14 hartree/bohr (max \|g\| 7.9e-3 and 0.20) |
| F_L's closed form against a complex step of C sym(F) Cᵀ along C (1 + i ε κ) | 6.3e-15 (max \|W_L\| 8.9e-2) |
| The skew H₂CO SA-2 CAS(4,3) at β = 10 Eh⁻¹ (weights 0.839, 0.161): root 0's d·∇E along a seeded unit displacement, the page's formula (u = ±0.0465) against the five-point difference of the outer loop at h = 5e-3 bohr; the fixed-weight Lagrangian at the converged weights against the fixed-weight loop's difference | page −1.68241e-3 against −1.67789e-3, off 4.5e-6 under the bar 4.7e-6 (twice the error estimate 2.3e-6); at u = 0 off 6.5e-3, 1400 times the bar; fixed weights 4.83192e-3 against 4.83098e-3, off 9.4e-7 under 6.4e-6 |

The dynamic-weight case takes its per-root multipliers from PySCF's
Lagrange solve, constructed past its refusal of unequal weights; that
solve projects the rotations among the roots out, which carries nothing
at two roots. Not checked by it: Θ at three roots (the stretched water's
fixture holds it, #3083 and #3085), a coupling, a mix summing to 0,
anything about batches, layouts in memory or GPUs.

## What a run measured

All-trans decapentaene, C₁₀H₁₂ (22 atoms, an idealized planar geometry),
in cc-pVDZ / cc-pVDZ-JKFIT (200 AOs, 976 aux functions), CAS(6,6) over its
three highest occupied and three lowest virtual π orbitals (canonical
indices 33–37 and 42; 38–41 are σ*), `conv_tol_grad` 1e-8: one root's
gradient; three roots at equal weights, root 1's; the same at
`dynamic_weights_beta` 3, root 1's; and the coupling ⟨0|d1⟩ of the
three-root average. The release binary on the RTX 3080 (sm_86, 10 GB,
CUDA, `devices = [0]`) at commit 678bc94a, `sync_stages = true`, one run
each on 2026-12-09, the card held for the set; not held to a bar. The
inputs and the geometry are in #3093's PR. Times are each step's `run`
from `timing.json`, out of execute mode; counts are the steps' own lines
and the J/K passes their `contract` scopes.

| | One root | Three roots, root 1 | β = 3, root 1 | ⟨0\|d1⟩ |
|---|---|---|---|---|
| Wall; execute mode | 7.22 s; 6.52 s | 10.12 s; 9.55 s | 14.23 s; 13.67 s | 10.33 s; 9.77 s |
| `casscf` | 5.24 s, 80 % | 5.83 s, 61 % | 6.37 s, 47 % | 5.84 s, 60 % |
| its macro iterations, Hessian products, J/K passes | 10, 44, 371 | 9, 42, 333 | 9, 45, 344 | 9, 42, 333 |
| `casscf_response` | — | 2.08 s, 22 % | 5.66 s, 41 % | 2.30 s, 24 % |
| its H̃ products; J/K passes, H's setup + the solve | — | 21; 37 + 21 | 62 over three solves; 39 + 62 | 24; 37 + 24 |
| its true residual | — | 9.0e-11 | 9.8e-11, the largest | 1.5e-11 |
| `casscf_df_gradient`; its pass | 0.36 s; 0.26 s | 0.76 s; 0.66 s | 0.75 s; 0.65 s | 0.75 s; 0.65 s |
| its J/K passes | 3 | 4 | 4 | 4 |
| `casscf_gradient` or `casscf_nac` | 0.08 s | 0.07 s | 0.08 s | 0.07 s |
| Step scratch on gpu0, device; pinned: `casscf`, `casscf_response`, `casscf_df_gradient` | 69.0, —, 69.9 MiB; 32.9, —, 18.0 MiB | 69.2, 60.8, 71.8 MiB; 32.9, 32.3, 54.3 MiB | 69.2, 61.1, 71.8 MiB; 32.9, 32.3, 54.3 MiB | 69.2, 60.8, 72.0 MiB; 32.9, 32.3, 54.3 MiB |
| The budget's device charge, `total` | 1.37 GiB | 1.37 GiB | 1.37 GiB | 1.37 GiB |
| The process's device bytes through the CASSCF and the response; its peak | 1758; 2268 MiB | 1758; 2268 MiB | 1758; 2268 MiB | 1758; 2268 MiB |

Device bytes are the process's `used_memory` from `nvidia-smi`, sampled
every 100 ms (a second three-root run at 20 ms for the bare context), against
the budget's device `total`, 1.37 GiB (1403 MiB) in all four. The bare
context is 216 MiB; the process holds 1758 MiB through the CASSCF and the
response, the charge and 355 MiB of context, handles and loaded modules,
and peaks at 2268 MiB in `casscf_df_gradient`, 510 MiB more, which is
the same 510 MiB at 38 atoms (below) and so does not grow with the
molecule: the derivative kernels' stack, which CUDA keeps per context.
What the peak holds past the charge is what [`memory.md`](memory.md),
"Caps and margins", leaves out of the budget for the device margin; the
binary reports no device peak of the budget's own bytes apart from it.

Where the time goes: the CASSCF is half to four fifths of each run, and
the response's H̃ product, one J/K pass over its four densities, costs
87 to 89 ms, under the CASSCF's own 98 ms a Hessian product in its
macro iterations' step phase, so the response is as slow as its product
count and no slower, at fixed weights a fifth of the run and with dynamic
weights, three solves of about 21 products, two fifths. The derivative
pass is 5 to 8 %: with the response its store widens to `n_occ × n_mo`
and its pass takes 0.65 s against one root's 0.26 s, and the host step
is under 0.1 s.

The 38-atom octadecanonaene, C₁₈H₂₀ (352 AOs, 1720 aux functions),
CAS(8,8) over its four highest occupied and four lowest virtual π
orbitals, was the first choice and did not finish the set. One root took
51.4 s (`casscf` 43.6 s: 11 macro iterations, 57 Hessian products, 690
J/K passes; `casscf_df_gradient` 1.92 s) and three roots 80.9 s
(`casscf` 53.5 s; `casscf_response` 16.0 s, 28 H̃ products at 509 ms and
64 + 28 J/K passes; `casscf_df_gradient` 5.44 s), the process at 2714 MiB
and peaking at 3226 MiB against a 2.30 GiB charge. At β = 3 the CASSCF
itself failed: at ‖g‖ = 1.0e-6 its eighth macro iteration's TRAH stopped
at the micro-iterations' cap of 16 and took a full step predicting
−1.3e-3, and the CI's Davidson then left its three roots above 1e-10
after 100 iterations (the largest |r| 4.7e-9), a follow-up of #3093.

## Where each piece is built

| Piece | Issue |
|---|---|
| This page and its prototype | #3077 |
| The fixed-weight references | #3078 |
| The dynamically weighted references | #3079 |
| The coupling's references | #3080 |
| `fb-ci`'s transition RDMs | #3081 |
| The overlap's half derivative on the host | #3082 |
| The Z-vector | #3083 |
| The state-specific densities, the store and the pairs | #3084 |
| The Lagrangian's densities, z_c's transition RDMs and the orbital response | #3085 |
| W′ and the dynamic weights' correction | #3086 |
| `[casscf]` with `[gradient]`, one root | #3087 |
| `casscf_response`, a state average's root | #3088 |
| The coupling's densities, the transition functional and the CSF matrix | #3089 |
| The dynamically weighted gradient | #3090 |
| `[casscf]` with `[nac]`, the coupling's steps | #3091 |
| The dynamically weighted coupling | #3092 |
| "What a run measured" | #3093 |

## Out of scope

As the milestone states: intersections, geometry optimization, the
averaged energy's own gradient, the conventional ERI and the Hessian
(#3094). A caller's Lagrangian (an extra MO adjoint, CI and rotation
right-hand sides, the multipliers that hold a state average's roots apart)
and the combination of couplings with a caller's density are the NEVPT2
gradient's and coupling's ([`nevpt2_gradient.md`](nevpt2_gradient.md);
#3316, #3320, #3322).
