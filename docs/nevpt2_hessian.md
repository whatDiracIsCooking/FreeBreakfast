# Rust rebuild: the NEVPT2 Hessian

This page is the design of record for `[hessian]` beside `[nevpt2]`: the
analytic nuclear Hessian and harmonic frequencies of the SC- or PC-NEVPT2
energy of a one-root DF-CASSCF, and of one QD-NEVPT2 state of a
DF-SA-CASSCF, at fixed and at dynamic weights, closed and open shells. It
is written before its milestone, as [`casscf_hessian.md`](casscf_hessian.md)
was, from the NEVPT2 half of `cpp-final:src/hessian/README.md` ("The NEVPT2
parameter response and total tangent" to "The PC-QD-NEVPT2 Hessian"), the
forward tangents and Hessian-vector products of
`cpp-final:src/nevpt2/gradient/README.md` and the NEVPT2 chains of
`cpp-final:src/pipeline/hessian/README.md`, whose conventions, signs,
floors and refusals hold where this page does not restate them, with the
milestone's decisions in place of the C++ tree's. The dynamically weighted
and the open-shell cases are new. `docs/nevpt2/nevpt2.tex` is the
derivation: "The single-state nuclear Hessian" and "The QD-NEVPT2 nuclear
Hessian" there are the equations this page names, by label (`nevpt2.tex`
eq. `hess`). The gradient's page, [`nevpt2_gradient.md`](nevpt2_gradient.md),
holds the functional, the Lagrangians and the multipliers this page
differentiates once more; the CASSCF Hessian's,
[`casscf_hessian.md`](casscf_hessian.md), holds the E_xy, CP and
third-derivative pieces it reuses. The page keeps what spans the pieces:
the decisions, the equations with every factor fixed, the dynamic weights'
derivation, where there is no Hessian, the steps and what each holds, the
config, the bars and the issue that builds each piece. Each piece's own
spec is its rustdoc page ([`design.md`](design.md), "Where a design
lives"). Each rule it states has a row in [`rules/nevpt2.md`](rules/nevpt2.md), "The
NEVPT2 Hessian".

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | Modules of `fb_mcscf::nevpt2` (`mcscf/gpu/src/nevpt2/`), safe Rust launching no kernel of its own; the CASSCF pieces it adds to (the z terms at a caller's multipliers, ζ's shares, the DF second derivative at an MO adjoint) are modules of `fb_mcscf` beside the CASSCF Hessian's | The energy's and the gradient's crate ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The decisions"): the same link footprint, `unsafe` status and dependents, so no crate boundary has a reason |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; no new kernel | The energy's and the gradient's; every second-derivative integral the skeleton needs is a contraction the manager's passes already make ("The skeleton and its gauge") |
| The formulation | The 2n+1 form, `nevpt2.tex` eq. `hess`: the second derivative of the gradient's own Lagrangian along the 3 n_atom parameter responses x_A, at the gradient's multipliers. No multiplier response and no second-order parameter response is formed | The multipliers' responses multiply the first-order conditions, which vanish at x_A; SC's amplitudes are closed form and PC's solve is differentiated through its own factorization, so no amplitude response is either ("The 2n+1 form") |
| The parametrization | **One for every part**: C(R) exp(K) along the Löwdin connection with its ⅜ second-order term, K = κ_nr + κ_oo, the CI vectors on the unit sphere (the root set's exponential at a state average), B's fitted index in the symmetric-square-root gauge whose first order is `transform_derivative`'s W^x | Each part is the second derivative of its term of L along one path, so their sum is eq. `hess`; a part in another parametrization leaves a term of second order unaccounted ("The one parametrization") |
| E_corr + Φ's share | Σ ⟨t_A, HVP t_B⟩ over the total tangent t_A of (h_MO, B_MO, c), plus the skeleton, the rotation cross terms and the κ_oo rows | The product is the tangent of the gradient's adjoint, forward over reverse, so no second derivative of a class is written by hand ("The Hessian-vector product") |
| A QD state | `nevpt2.tex` Eq. `qd-hess`: term (i), the 2n+1 form of E[W] at fixed W = R_P R_Pᵀ, plus term (ii), the eigenvector response from the couplings h_PQ, each through the gradient's coupling path one pair at a time | E[W] is linear in W and its Lagrangian stationary at any symmetric W; R is differentiated in closed form and needs no multiplier ("The QD Hessian") |
| Dynamic weights | The fixed-weight machinery at the gradient's mix ρ + q + u, the CASSCF Hessian's CP columns by Woodbury, the weights' first-order change ẇ^x a slot of the tangent and the product, and rank-`nroots` corrections from W′ and W″ | Derived below ("Dynamic weights"); the weights are parameters with the constraint w = w(E), so the 2n+1 form holds unchanged over them |
| Where it runs | The NEVPT2 parts on gpu0; every J/K, transform and derivative pass through the manager over every GPU; the closed forms and the assembly on the host | As the energy's and the gradient's: a result is the same on any GPU count by construction |
| The frozen core | Refused | The tangent, the products and the κ_oo response are all-electron; the C++ tree refused it too |
| References | Generated and committed, never recomputed in a test: at fixed weights the `cpp-final` semi-numerical Hessians, carried with their recorded bars; at dynamic weights and open shells, directional H·v differences of this tree's own analytic NEVPT2 gradient | [`testing.md`](testing.md), "Finite-difference references are generated, not recomputed" |

## The module and its edges

`fb_mcscf::nevpt2` knows nothing of a step and allocates nothing, as the
energy's and the gradient's modules do. The Hessian adds:

- **`tangent`** (#3344, #3348): the builders' forward tangent along
  (ḣ, Ḃ, {ċ_r}) and, over a state average, a weight direction ẇ.
- **`sc_hvp`** (#3345, #3457, #3349, #3458), **`pc_hvp`** (#3350,
  #3353, #4040, #4116) and **`qd_hvp`** (#3354, #4033, #4062, #4063, #3357, #4117): the
  class walks' and the pair walks' second-order halves.
- **`pc_lift`** (#4041, #4117): PC's Schur lift ("PC"), each class's ℓ
  and t* along a path of the CI vector, over the base walk's null modes,
  and in QD their first-order overlap with each bra.
- **`hessian_product`** (#3355, #3992, #3993, #3994, #4013, #4018,
  #3358, #3359, #4089, #4090, #4088, #3362): the tangent of the adjoint at fixed z^c, one body for SC, PC
  and their QD forms.
- **`hessian_tangents`** (#3351, #3356, #3364): the parameter responses
  κ_oo and θ, and the total tangent t_x.
- **`hessian_share`** (#3361): E_ρ's three places' response share, the
  CP right-hand side at ρ and x H̃_ρ x, x with every pair's rotation.
- **`hessian`** (#3360, #3364, #3366, #3367, #3369): the
  assembly's NEVPT2 parts, the closed forms of term (ii), the
  degenerate pairs' terms and the dynamic corrections.

What it reads of `fb_mcscf`: `adjoint_xy` (#3346), the DF second
derivative at an MO adjoint; the z terms at a caller's multipliers, in
`sa_terms` (#3347, #3460, #3461), and ζ's three shares, in `zeta_terms`
(#3352); `third_derivative`, `derivative`, `exy`, `relaxed_hessian` and
`zvector` as the CASSCF Hessian uses them; `dynamic_weights`' W′ and W″
and `dynamic_hessian`'s corrections. `fb-steps` holds the steps under
`steps/src/steps/nevpt2/hessian/` ("Steps").

## The equations

### Conventions

The gradient's ([`nevpt2_gradient.md`](nevpt2_gradient.md), "Conventions")
and the CASSCF Hessian's ([`casscf_hessian.md`](casscf_hessian.md),
"Conventions"): core i, j, active t, u, v, w, virtual a, b; the packed
pairs; B^L the fitted three-index integrals in the MO basis; the RDMs
spin-summed; h̄ = ∂E/∂h_MO, Λ = ∂E/∂B_MO, y = ∂E/∂c raw. A and B name
nuclear coordinates, `x = 3 A + k`; the Hessian is `3 n_atom × 3 n_atom`,
hartree/bohr². O(M, κ) = κᵀ M + M κ is the one-index transform, and for
symmetric M, h̄ and Λ_Q

```text
X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q)          ⟨(h̄, Λ), O(M, κ)⟩ = ⟨κ, X(M)⟩
```

so X(I) = X_N is the adjoint's orbital source term
([`nevpt2_gradient.md`](nevpt2_gradient.md), "The reverse pass and the
orbital source term").

### The 2n+1 form

On a converged one-root CASSCF the gradient's Lagrangian
([`nevpt2_gradient.md`](nevpt2_gradient.md), "The single-state
Lagrangian") is L = E_cas + Z·g + N, N = E_corr + Φ, with the parameters
x = (κ_nr, κ_oo, c), the multipliers λ = (Z, z, z^c) and the constraints
g = (g_orb, g_ci, f_oo). At the solution L_x = 0 and g = 0, and with the
two first-order conditions g_A + g_x x_A = 0 and
L_xB + L_xx x_B + g_xᵀ λ_B = 0 (`nevpt2.tex` eq. `hess`):

```text
d²E/dR_A dR_B = L_AB + L_Ax x_B + x_Aᵀ L_xB + x_Aᵀ L_xx x_B        g_x x_A = −g_A
```

The multipliers are the gradient's own, at zeroth order; no z^x and no
x_AB. g_x is block triangular, so x_A is closed once its blocks are taken
in order ("The parameter response and the tangent").

### The one parametrization

Every part is the second derivative of its term of L along one path:

- **The orbitals** C(R) exp(K), C(R) = C (Cᵀ S(R) C)^−½, τ^x = −½ S^x,
  τ^xy = −½ S^xy + ⅜ {S^x, S^y} in the MO basis, K = κ_nr + κ_oo
  antisymmetric: the CASSCF Hessian's connection
  ([`casscf_hessian.md`](casscf_hessian.md), "The decisions").
- **The CI vector** exp(A) c on the unit sphere; at a state average the
  root set's exponential, `nevpt2.tex` Eq. `qd-K`, c_r(K) = e^K c_r,
  K = Σ_r (ξ_r c_rᵀ − c_r ξ_rᵀ) + Σ_{r<s} θ_sr (c_s c_rᵀ − c_r c_sᵀ), ξ_r
  off every root, whose second order is ½ {K_u, K_v} c_r (Eq. `qd-curv`; at
  one root −(u·v) c, the sphere's).
- **B's fitted index** along (L⁻¹ M(R) L⁻ᵀ)^−½, μ^x = −½ m^x,
  μ^xy = −½ m^xy + ⅜ {m^x, m^y}, m^x = L⁻¹ M^x L⁻ᵀ: the symmetric square
  root, whose first order is `transform_derivative`'s W^x.

### The parameter response and the tangent

g_x's blocks, in order (`nevpt2.tex`, "The parameter response and the
tangent"):

1. **CP-CASSCF**, (κ_nr, c)^A: the CASSCF Hessian's columns λ^x, the
   caller's, one block solve over the 3 n_atom right-hand sides
   ([`casscf_hessian.md`](casscf_hessian.md), "The state-specific
   Hessian"). z_o unpacks to κ_nr, z_c is the CI response.
2. **κ_oo**, closed form once 1. is done (eq. `koo`):

```text
κ^A_pq = −f^(A)_pq / (ε_p − ε_q)          (p, q) core–core or virtual–virtual
```

   f^(A) the total first-order change of f's inactive blocks at fixed
   κ_oo, from the builders' tangent along everything above; ε f's diagonal.
   Along κ_oo, f_pq moves by κ_pq (ε_p − ε_q) and nothing else f reads
   moves, so that is the whole condition. An off-diagonal |f_pq| above
   **1e-8** at the reference is refused, `Numerical`: the orbitals are not
   canonical, and the division is f_pq = 0's stationarity only where f is
   diagonal.

**The degenerate-pair rule** is z^c's ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"The inactive multipliers z^c"), at the same constants: under a gap of
**1e-6 Eh** κ^A_pq = 0 while |f^(A)_pq| ≤ **1e-8** (a split the
displacement does not lift). Past that **SC refuses**, `Numerical`, naming
the pair, the gap, f^(A)_pq and the coordinate: SC is not invariant to the
rotation and κ_oo enters the Hessian quadratically. **PC records** the
pair, κ^A_pq left 0, and takes its off-diagonal f in the Hessian itself
("A degenerate inactive pair"); **PC's reach is 1e-4 Eh**: every core or
virtual pair under it is recorded and taken, not divided.

**The total tangent** of the functional's inputs along each coordinate, in
the MO basis of C (eq. `tx`):

```text
ḣ^x = h^x + O(h, κ^x)      Ḃ^x_Q = W^x_Q + O(B_Q, κ^x)      ċ^x = c^x      κ^x = κ^x_nr + κ^x_oo
```

(h^x, W^x) are `derivative`'s first derivatives of the MO integrals with
the connection folded in, a run of atoms at a time, W^x laid out as Λ.
f^(x) is the builders' tangent along everything but κ_oo, and κ_oo's own
transform is added after.

**At a state average** (`nevpt2.tex`, "The parameter response on a state
average"; #3356) the parameters are (κ_nr, κ_oo, {ξ_r}, {θ_sr}), three
blocks in order:

1. **CP-SA-CASSCF**: the state average's columns, over κ_nr, the ξ_r and
   the Θ of every pair of unequal weights (#3083's `rotating_pairs`); an
   equal pair's row is left out of the solve and its check. It does not
   depend on the QD state, so one solve serves every state.
2. **The equal-weight rotations**, closed form (Eq. `qd-theta`): E_SA is
   blind to them, so ⟨c_s|H|c_r⟩ = 0 fixes them,

```text
θ^A_sr = 𝓗^A_sr / (E_r − E_s)          w_r = w_s
```

   𝓗^A_sr the total first-order change of ⟨c_s|H|c_r⟩ along step 1: the
   active Hamiltonian's tangent (the builders' h1e and (tu|vw)) against the
   transition RDMs. ξ adds nothing (⟨ξ_s|H|c_r⟩ = E_r ⟨ξ_s|c_r⟩ = 0 at
   eigenvectors), and nor does κ_oo.
3. **κ_oo at f^SA**: step 2 with f → f^SA, ε f^SA's diagonal, the
   degenerate-pair rule the same. γ_SA's tangent is (Eq. `qd-gsa`)

```text
γ̇_SA = Σ_r w_r (Γ1(ξ_r, c_r) + Γ1(c_r, ξ_r)) + Σ_{r<s} (w_r − w_s) θ_sr 2 γ^(sr)  [+ Σ_r ẇ_r γ_r]
```

   so f^SA sees an equal-weight rotation not at all, and f^SA's tangent is
   taken before step 2's θ is added. The bracket is the dynamic weights'
   slot ("Dynamic weights").

Then ċ_r = ξ_r + Σ_s θ_sr c_s, κ the total, and both transforms. Every
rotation, the solve's and Eq. `qd-theta`'s, is returned for the L_xx
actions, with max |θ| and max |κ_oo|.

### The Hessian-vector product

`sc_hessian_product` and `pc_hessian_product` (`nevpt2.tex`, "The
Hessian-vector product"; #3355, #3358) are the tangent of the gradient's
adjoint plus Φ's at fixed z^c along directions (ḣ, Ḃ, ċ): the tangents of
h̄, Λ, y, X and A. The adjoint is Jᵀ Ē, Ē the class walk's bars on the
builders' outputs and J the builders' Jacobian, so its tangent is forward
over reverse, two kinds of term in one sweep:

- **Jᵀ Ė**: the class walk's bars along the builders' tangent, run back
  through the gradient's own reverse pass. SC's is the finish's second
  derivative (eq. `finish`, in the (N, d) form with no removable 1/N);
  PC's the solve's, differentiated through its own factorization, the kept
  span's rotation by its Daleckii–Krein derivative. The bars at fixed
  multipliers, polynomials of degree at most five along a line, by the
  three-point weights (3/2, −3/5, 1/10), exact. Sijrs has no finish: its
  bars along Ḃ at fixed ε are polynomials too (Λ's cubic, the orbital
  energies' quartic), by the same weights; along ε̇ they are rational in
  D = ε_i + ε_j − ε_a − ε_b, so that part is analytic, the reverse's own
  permutes, gemms and `divide_t1` with each 1/D's tangent −Ḋ / D².
- **J̇ᵀ Ē**: every builder term's adjoint at the fixed bars with one other
  operand at its tangent, the same einsum with the operand swapped; `rdm3`'s
  share by the bra/ket adjoint at (c, u) and (u, c) and the one-vector
  adjoint at (tu|vw)'s tangent; the DF adjoints once more at Ḃ.

**Φ's share** is closed form: Φ is linear in h, bilinear in B and quadratic
in c, so at fixed z its adjoint (h̄^Φ = z, Λ^Φ bilinear in (B, D), y^c
through 𝒲(B, B)) is a polynomial of degree three along a line of (B, c),
and the five-point stencil over `zc::adjoint` is its tangent exactly, with
no truncation. **X and A** are formed in the MO basis, X = 2 h h̄ + 2 B Λ
with B whole, so Ẋ = 2 h ḣ̄ + 2 B Λ̇ + 2 ḣ h̄ + 2 Ḃ Λ at the summed adjoint,
and Ȧ = Ẋ − Ẋᵀ. **The CI direction** is the Rayleigh-normalized functional's,
F = N(c/|c|): with P = 1 − c cᵀ and u = ċ − (c·ċ) c the c-gradient's
tangent is P ẏ(ḣ, Ḃ, u) − u (c·y) − c (u·y) − (c·ċ) P y, the sphere's
−(u·v) N_c·c included, and the off-shell extension is the rank-reduced
one, the gradient's. A residual-including CI–CI block against the
gradient's z would be wrong with no symptom.

**The QD products** (`qd_sc_hessian_product`, `qd_pc_hessian_product`;
#3359, #4089, #4088, #3362) are the same over E[W]'s adjoint at any symmetric W and
Φ^SA's at the weights, along (ḣ, Ḃ, {ċ_r}): the pair walks' second order
(SC's off-diagonal finish, Eq. `qd-scfinish`, Euler's three zeros and the
rank-one (H, Δ) block its identities; PC's, Eq. `qd-pcfinish`), each
transition pair's bars through the transition bra/ket adjoints onto ẏ_M
and ẏ_N, and the root set's curvature ½ {K_u, K_v} c_r on the host. A raw
ċ_r goes to the generator's u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s). The
roots must be orthonormal to **1e-10**, else `InvalidConfig`. **The weight
slot** ẇ ("Dynamic weights") is a direction's fourth entry: it moves γ_SA
in the builders' tangent and the weights on Φ^SA's stencil line, whose
adjoint stays a quartic in t, and adds ẇ_r γ̄_SA onto each root's dm1 bar;
the product answers it with **ṗ**, the tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩,
ṗ_r = ⟨γ̄̇_SA + 𝒲̇, γ_r⟩ + ⟨γ̄_SA + 𝒲, γ̇_r⟩, along the whole direction
(`qd_sc_hessian_product`'s `p_dot`; E\[W\]'s share from the QD body,
`qd_adjoint_tangent`, so PC-QD's product carries it unchanged). **A
partner takes no weight slot** (#4258): it is (ḣ, Ḃ, {ċ_r}) alone, and
what the walk reads from it is its builders' tangent through the shifted
passes along it, ket N's second tables N^vv, H^vv, N^uv and H^uv (so η_v,
the mean η and ρ_τ) and each ordered pair's transition tangent Ṫ_v, at
the point's Δ. A partner's ẇ would move γ_SA alone, which reaches the
builders only through ε; the passes carry ε into each rung's Δ, which no
second table and no Ṫ reads, Sijrs (the one class whose energy reads ε
past Δ) is never scored, and ε's size enters only the line's step, over
which the tables are exact. So it would move nothing, at any point.
PC-QD's partners serve the lifts' refusal alone, and take none either.

⟨t_A, HVP t_B⟩ is the product along t_B paired with t_A, three dots a
product (h̄'s, Λ's and y's tangents against ḣ_A, Ḃ_A and ċ_A).

### The skeleton and its gauge

L_AB's integral curvature at fixed parameters is, for N, the skeleton
(`nevpt2.tex` eq. `Nab`'s first term; `adjoint_xy`, #3346)

```text
Φ_AB = Σ_pq h̄_pq h^AB_pq + Σ_L,pq Λ_L,pq B^AB_L,pq
```

at N's symmetric (h̄, Λ), h^AB and B^AB the second derivatives of h_MO and
B_MO along the one parametrization. **The gauge at second order**: B's
fitted index is defined only up to an orthogonal turn O(R), which a general
Λ sees. The product's term pairs W^x, the symmetric square root's first
order, and the skeleton pairs B^xy, its second order: their sum is the
derivative of one function only because both are the same curve. Another
gauge with the same first order adds ⟨G, A^xy⟩, A^xy antisymmetric,
G_QP = Σ Λ_Q,pq B_P,pq, which E_corr never sees (it reads B only through
(pq|rs), so its G is symmetric), but a part that mixed two gauges would.
**No new kernel**: every class B^xy holds is a contraction over integrals
the tree has, through `EriManager::hessian` at the adjoint's AO forms over
the gradient's store, `transform_derivative`'s chunks by M^x's atom
blocks, and Gram matrices of the connection's first-derivative stacks
(the section "The DF second derivative at an MO adjoint" of
`cpp-final:src/hessian/README.md` has each term's contraction).

### The rotation cross terms and the κ_oo rows

With I = (h_MO, B_MO) and t_A = I^A + O(I, κ^A) + c^A, the chain rule on N
along the path, x_AB dropped (eq. `Nab`):

```text
N_AB = ⟨N_I, I^AB⟩ + ⟨t_A, N″ t_B⟩
     + ⟨N_I, O(I^A, κ^B) + O(I^B, κ^A)⟩                     τκ
     + ⟨N_I, ½ O(O(I, κ^A), κ^B) + (A ↔ B)⟩                 κκ
```

the skeleton, the product, and two cross terms, each an n_mo² Gram matrix.
Per coordinate X(t_A) from t's h and B, Y_A = X(O(I, κ^A)) =
κᵀ X_N + 2 h κ h̄ + 2 Σ_Q B_Q κ Λ_Q, and X(I^A) = X(t_A) − Y_A; then

```text
τκ_AB = ⟨κ^B, X(I^A)⟩ + ⟨κ^A, X(I^B)⟩        κκ_AB = ½ (⟨κ^B, Y_A⟩ + ⟨κ^A, Y_B⟩)
```

with κ the total, κ_nr + κ_oo.

**The κ_oo rows** of E_cas's and Z·g's second derivative follow from
E_cas(C U, c) = E_cas(C, c) for every block-diagonal orthogonal U over the
core and the virtuals, BCH to second order,
exp(sP + tQ) = exp(sP) exp(tQ) exp(−½ st [P, Q]) + O(3), and the
orbital gradient's covariance G(C U) = Uᵀ G(C) U. E_cas's rows vanish
(its first term does not depend on t, and g = 0); of Z·g's only BCH's
−½ ∇(Z·g)·([κ_nr^A, κ_oo^B] + [κ_nr^B, κ_oo^A]) survives, the rest the CP
equation's orbital rows at λ^A, zero; and the Z-vector equation turns
∇(Z·g) into −X_N:

```text
κ_oo row_AB = ½ (⟨κ_oo^B, [X_N, κ_nr^A]⟩ + ⟨κ_oo^A, [X_N, κ_nr^B]⟩)
```

N's own κ_oo terms are in t's κ, so the product and the cross terms carry
them. Exact up to the CP's and the Z-vector's residuals. **At a state
average** the same holds over E_ρ, T = Σ ζ_sr ⟨c_s|H|c_r⟩ and (Z, z, Θ)·g_SA,
each invariant under a core–core or virtual–virtual rotation or covariant
in it: their sum's gradient is −N_K by the Lagrangian's orbital
stationarity, so the rows are the same formula at N = E^corr[W] + Φ^SA.

### The Z terms

The multipliers meet the CASSCF gradient in three places, each a second
derivative of Z·g at the gradient's own Z (`nevpt2.tex`, "Assembly";
#3347, #3460, #3461):

| Place | The term | Through |
|---|---|---|
| L_AB | Z·∂²g/∂R∂R, E_xy at Z's densities (z_o's rotated K D̄ − D̄ K, z_c's transition RDMs with Θ folded), no core weight | `sa_terms`' `lxy` at a caller's Z (z_c's E_xy at ω = 0, z_o's explicit pass with no base, the host's terms), or the explicit pass at the Lagrangian's functional ([`casscf_hessian.md`](casscf_hessian.md), "The state-averaged Hessian") |
| L_Ax | Z·∂²g/∂R∂x, I^x Z, a covector a coordinate, against x_B in both orders | `third_derivative`'s operator at Z over `derivative`'s integrals |
| L_xx | xᵀ (Z·∂²g/∂x∂x) x, the CASSCF third derivative along Z | `third_derivative`'s action over the columns |

At one root it is the state-averaged z terms at one root of weight 1, with
no right-hand side (E_cas's own ∂_x∂_λ E is its share's). At a state
average the multipliers are (Z, {z_r}, Θ) of the QD Lagrangian at W, the
right-hand side's weights none, and x carries **every pair's rotation**,
the equal pairs' too: x_A moves them, and E_ρ, the z terms and ζ's term
all see them (`third_derivative`'s equal rotations as parameters).

**ζ's term** (#3352): T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ is energy-like and not
stationary (its orbital gradient is the gradient's ζ·g, its CI gradient
along an equal-weight rotation ζ_sr (E_s − E_r)), so each of its three
shares is T's full second derivative: the skeleton and mixed shares by
exact polarization at the roots ± C S, S = (n/4) 𝒵, 𝒵 the symmetric matrix
of the ζ; the xx share from `relaxed_hessian`'s operator at the folded
transition RDMs less its value at zero RDMs (the exponential's ½ κ²
against the gradient included, so nothing is added off stationarity), the
CI part from sigmas and two Gram matrices, and the orbital–CI part from the
transition orbital gradient at the folded RDMs' first-order change along
each column. Every share drops the core
energy: it multiplies ⟨c_s|c_r⟩, whose derivatives along C e^κ and e^A c
vanish.

### The single-state assembly

```text
d²E/dR_A dR_B = E_cas's share + the Z terms + ⟨t_A, HVP t_B⟩ + skeleton + τκ + κκ + κ_oo rows
```

E_cas's share is the state-specific CASSCF Hessian, E_xy + E_xλ λ^y
([`casscf_hessian.md`](casscf_hessian.md), "The state-specific Hessian"),
its κ_oo rows zero. Every part is symmetric in A and B to its solves'
residuals; the sum is symmetrized, its asymmetry and its sum over atoms
reported.

**Coordinates.** The Hessian is taken in k ≤ 3 n_atom coordinates
q_i = Σ_x Q_ix R_x (`[hessian] coordinates`, orthonormal rows; the
Cartesian ones when not given), every bilinear part as Q P Qᵀ and the
product along each coordinate's own t_i = Σ_x Q_ix t_x, and reported in
Cartesians, Qᵀ H Q. That is not bookkeeping at a symmetric geometry: an
empty SC perturber a direction populates makes the product non-linear in
the direction there, so a symmetry-breaking Cartesian t mixes the
symmetric block into the broken one ("Where there is no Hessian").
They are needed where a Cartesian direction populates an SC perturber
empty by symmetry: at a symmetric geometry under SC, give the
symmetry-adapted ones. Only the product is not linear in the direction,
so the steps take the product, and with it the mixing refusal, the
partners and the rotation terms over the same stacks, along the
coordinates, and bring each of those parts back as Qᵀ P Q; the parts
bilinear in the Cartesian tangents stay Cartesian, where Qᵀ (Q P Qᵀ) Q is
P, and every step's part and the sum are Cartesian. **Fewer rows than
3 n_atom** take the Hessian over their span alone, nothing taken along
what they leave (a block where it has no Hessian, "Where there is no
Hessian", is left out this way, #4217): the sum takes every
Cartesian part into the span, QᵀQ P QᵀQ, so the sum it reports is
Qᵀ (Q H Qᵀ) Q, zero off the span, and its frequencies are that matrix's,
not the molecule's. A set of rows that holds a refused block is still
refused.

### The QD Hessian

The reference is a DF-SA-CASSCF over n roots with weights w_r and energies
E_r; H_eff = diag(E_r) + ½ (C + Cᵀ), its eigenpairs H_eff R_P = E_P R_P the
QD states, W^P = R_P R_Pᵀ ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"The QD functional and its Lagrangian"). With h_PQ,A = R_Pᵀ (dH_eff/dR_A) R_Q,
the couplings, and a simple E_P (`nevpt2.tex` Eq. `qd-hess`):

```text
d²E_P/dR_A dR_B = R_Pᵀ H^AB R_P  +  2 Σ_{Q≠P} h_PQ,A h_PQ,B / (E_P − E_Q)
                  term (i)           term (ii)
dR_P/dR_A = Σ_{Q≠P} R_Q h_QP,A / (E_P − E_Q)          in the gauge R_Pᵀ dR_P = 0
```

**Term (i)** is eq. `hess` at fixed W = W^P (Eq. `qd-hessW`): the
gradient's multipliers make L[W] stationary in every SA-CASSCF parameter,
the rotations among the roots included, at any symmetric W. Its
Lagrangian ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The QD
functional and its Lagrangian") is

```text
L = E_ρ + (Z, {z_r}, Θ)·g_SA + Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ + E^corr[W] + Φ^SA        ρ = diag W
x = (κ_nr, κ_oo, {ξ_r}, {θ_sr})
```

and its parts are the single-state ones at W, with two differences.
**E_ρ = Σ ρ_r E_r takes E_cas's place**, and it is not stationary in the SA
parameters (the multipliers make L so), so its share is not a whole
CASSCF Hessian but **E_ρ's three places**, as a state average's root at
one-hot weights takes its own (#3361):

- L_AB: E_xy at the ρ-weighted RDMs and F^[x];
- L_Ax: the CP right-hand side at ρ against x_B, in both orders;
- L_xx: x_Aᵀ H̃_ρ x_B, the unreduced coupled product at ρ (CI rows
  × 2 ρ_r, rotation rows × 2 (ρ_r − ρ_s)).

ρ is a mixture here (entries ≥ 0, summing to 1); a ρ with a negative entry
is refused, `InvalidConfig`. And **ζ's term** joins ("The Z terms"). The
product is the QD product at W along each t, the skeleton `adjoint_xy` at
E^corr[W] + Φ^SA's adjoint, and τκ, κκ and the κ_oo rows the single
state's at that adjoint.

**Two linearities set the cost**: x_A does not depend on W, so one CP
solve serves every QD state; and L[W] is linear in W, so term (i) of one
state is eq. `hess` once at W^P.

**Term (ii)** needs first derivatives alone (#3366, #4038): the n − 1 couplings
h_PQ = G(W^PQ), W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) of trace 0, each through
the gradient's coupling path ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"The coupling": its Lagrangian at W^PQ, its Z-vector at the gap-scaled
tolerance, its core-off derivative pass), **one pair at a time**, R signed
as the coupling signs it. The closed forms run on the host. Term (ii) has
the sign of second-order perturbation theory, the lower state's curvature
down and the upper's up, and is antisymmetric under P ↔ Q term by term,
so it cancels from Σ_P (Eq. `qd-sum`): the sum's largest element is
reported as a diagnostic, never gated. Its share, max |term (ii)| over
max |H|, is reported; near 1 the surface is vibronic and the frequencies
say little.

**What divides, and each one's refusal** (`nevpt2.tex`, "The divisions,
and how hard each one bites"): the Hessian sees each small number at one
or two powers more than the gradient.

| Small quantity | Gradient | Hessian | Refused |
|---|---|---|---|
| The QD gap E_P − E_Q | none | 1/gap (term (ii)) | under **1e-8 Eh**, `Numerical` naming both states, before any adjoint is built: a symmetry-degenerate E_P has no Hessian of this form |
| Two CASSCF roots E_r − E_s | 1/gap (ζ, t) | 1/gap² (θ^A twice) | under 1e-8 Eh, after H_eff, before the Lagrangian, any CP solve and any other step past the CASSCF; a rotation \|θ^A_sr\| above **10 per bohr**, the solve's or Eq. `qd-theta`'s, naming the pair and the coordinate |
| The ensemble's edge E_{n+1} − E_n | 1/gap (the solve) | 1/gap² | under 1e-8 Eh, after H_eff, before the Lagrangian, any CP solve and any other step past the CASSCF (one more root of the CI at the solution's orbitals) |
| An inactive gap ε_p − ε_q | 1/gap (z^c) | 1/gap² (κ_oo^A twice) | the degenerate-pair rule ("The parameter response and the tangent"); SC's mixing step ("Where there is no Hessian") |
| A perturber denominator d_t = N_t Δ_t + H_t | 1/d² | 1/d³ | not refused: the smallest \|Δ_t + H_t/N_t\| over every state's kept perturbers is reported |
| A PC metric eigenvalue near the cut | smooth | not C² (the lift) | PC's lift step ("Where there is no Hessian") |
| A symmetry-empty perturber or null mode | C¹ | not bilinear | SC's pairs, PC's lift, on every model state ("Where there is no Hessian") |

Every gap of the table is reported, with max |θ|, max |κ_oo|, max |ζ| and
max |z^c|.

### Dynamic weights

With `[casscf] dynamic_weights_beta` the weights are w(E), sech² of the
CASSCF roots' energies ([`casscf.md`](casscf.md), "Dynamic weights"),
W′_rs = ∂w_r/∂E_s and W″_rst = ∂²w_r/∂E_s ∂E_t, each row, column and slab
summing to 0. Every pair of roots of distinct energies has distinct
weights, so every pair rotates: Θ is a CP parameter, no rotation is
Eq. `qd-theta`'s and ζ is zero. Two converged weights within
`ROTATION_WEIGHT_TOLERANCE` of each other are refused, `Unsupported`
naming the pair, as the CASSCF Hessian refuses them
([`casscf_hessian.md`](casscf_hessian.md), "Steps"). Term (ii) and the
eigenvectors need nothing new: Eq. `qd-hess` holds for any smooth
symmetric H_eff(R), and **term (ii)'s h_PQ are the dynamically weighted
couplings** ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The coupling":
the W form at W^PQ with q and u): `nevpt2_eigenvector_response` solves G
and every root's Z-vector once, then takes each pair's Lagrangian at its
q and u and the pass at its mix ρ + q + u (#4230). The whole Hessian is
built under SC (#4158) and PC (#3371): `nevpt2_hessian_response` takes
the same steps under both, the product its contraction's QD one with the
weight slot, and under PC the Schur lift's refusal on every model state
at the converged weights, as at fixed ones ("PC"). What follows is term
(i) at fixed W.

**The weights as parameters.** Write Ẽ = E[W] + Φ^SA, Φ^SA =
⟨z^c, f^SA⟩, which reads the weights explicitly through
γ_SA = Σ_r w_r γ_r in ε and f^SA, and take the weights ω as parameters
under the constraint ω = w(E(x_c, R)), x_c the CASSCF's parameters
(κ_nr, {ξ_r}, Θ), with a multiplier μ:

```text
L = Ẽ(x, R, ω) + zᵀ Σ_r ω_r g_r(x_c, R) + μᵀ (ω − w(E(x_c, R)))
```

E_ρ, inside E[W], reads no weight. Stationarity in ω_r gives
μ_r = −(p_r + a_r), with p_r = ∂(E[W] + Φ^SA)/∂w_r = ⟨γ̄_SA + 𝒲, γ_r⟩ the
gradient's explicit derivative and a_r = z·g_r; stationarity in x_c then
gives J z = −(b + G (q + u)), q = W′ᵀ p and u = W′ᵀ a, the gradient's
dynamic Z-vector ([`nevpt2_gradient.md`](nevpt2_gradient.md), "Dynamic
weights"); in κ_oo, z^c unchanged. So **the gradient's multipliers are
this Lagrangian's**, and eq. `hess` holds over the augmented parameters
y = (x_c, κ_oo, ω) unchanged: it used nothing but L_y = 0 and the
constraints at the solution.

**The responses.** Linearizing the constraints at R_A:

- **The weights**: ω^A = ẇ^A, **ẇ^A_r = Σ_s W′_rs dE_s/dR_A**,
  dE_s/dR_A = e_s^A + g_s·λ^A the roots' total first derivatives (e_s^A
  the partial at fixed parameters, as the CASSCF Hessian writes it), the
  per-root scalars the dynamically weighted CASSCF Hessian forms
  (`dynamic_hessian`'s dE_s/dx).
- **The CASSCF parameters**: Σ_r ω_r g_r = 0 gives the CASSCF Hessian's CP
  over the corrected operator, (J + G W′ Gᵀ) λ^A = −∂_A F, ∂_A F =
  Σ_r w_r G_r^A + Σ_rs W′_rs E_s^(A) g_r, **by Woodbury** from the per-root
  Y_r ([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights"). The
  columns are the CASSCF Hessian's, reused, and serve every QD state.
- **κ_oo**: f^SA = 0 at the new weights, so f^SA's tangent is taken along
  (λ^A, ẇ^A): **ẇ is one more slot of the builders' tangent**,
  γ̇_SA += Σ_r ẇ^A_r γ_r, and κ_oo^A = −f^SA(A)_pq / (ε_p − ε_q) as before.
- **t_A gains the slot ẇ^A**, which the QD product takes through γ̇_SA
  into the builders' tangent and Φ^SA's, and which it answers with **the
  tangent of p**, ṗ_r = d p_r along t_A, beside h̄'s, Λ's and y's
  (`qd_sc_hessian_product`'s and `qd_pc_hessian_product`'s weight slot
  and `p_dot`, "The Hessian-vector product"; a PC partner, the lift's
  alone, takes none).

**The second derivative**, term by term of L, along (y_A, A) and (y_B, B):

1. **Ẽ**: the fixed-weight parts at the converged weights (the product,
   the skeleton, τκ, κκ and the κ_oo rows), with the product taken along
   the full t, weight slot included. Its ω slots, ⟨ẇ^A, ṗ(t_B)⟩ with ẇ^B
   inside t_B, are Ẽ's whole weight dependence: the weights against every
   other slot, and Ẽ's curvature in the weights, which γ_SA reaches at
   second order through ε and f^SA. Each is a product of `nroots` numbers
   a coordinate.
2. **zᵀ Σ_r ω_r g_r**: at fixed ω, the Z terms at the converged weights
   and the dynamic z ("The Z terms"); in ω, linear, so only the mixed term,
   Σ_r ẇ^A_r D_B a_r + (A ↔ B), D_B a_r = z·g_r^(B) + z·H_r·λ^B the total
   derivative of a_r. With ẇ = W′ dE/dR that is **the CASSCF Hessian's H′ at
   NEVPT2's z**, `dynamic_hessian::corrections`' first line.
3. **μᵀ (ω − w(E))**: linear in ω; −μᵀ w(E)'s second derivative is
   Σ_r (p_r + a_r) [Σ_s W′_rs D²E_s + Σ_st W″_rst dE_s/dR_A dE_t/dR_B],
   D²E_s the second derivative of E_s along the two first-order directions
   (A, λ^A) and (B, λ^B), no second-order response in it. **Its W′ part
   is Σ_s (q_s + u_s) D²E_s, which joins the mix**: E_ρ's three places
   run at **v = ρ + q + u**, the gradient's mix, in place of ρ. **Its W″
   part is against two first derivatives**: H″_AB = Σ_rst W″_rst
   (a_r + p_r) dE_s/dR_A dE_t/dR_B, the CASSCF Hessian's H″ with
   a_r + p_r in a_r's place.

So, in the CASSCF Hessian's notation, with c_r^x = z·G_r^x, h_r = ∇²E_r z
at NEVPT2's dynamic z, and **b_r = a_r + p_r**:

```text
L_xy += Σ_rs W′_rs (e_s^x c_r^y + e_s^y c_r^x)        + Σ_rst W″_rst b_r e_s^x e_t^y
L_xλ += Σ_rs W′_rs (e_s^x h_r + c_r^x g_s)            + Σ_rst W″_rst b_r e_s^x g_t
L_λλ += Σ_rs W′_rs (g_s h_rᵀ + h_r g_sᵀ)              + Σ_rst W″_rst b_r g_s g_tᵀ
```

e_s^x the partial; each a rank-`nroots` product, and
against λ^x only g_s·λ^x and h_r·λ^x are formed. Beside them, Ẽ's own
weight terms are not written out: they are the product's weight slot;
**E_ρ's three places run at the mix v**, its right-hand side among them,
and the Z terms at the converged weights and the dynamic z. In the total-derivative form the code takes, the two
corrections are

```text
dynamic_first   H′_xy = Σ_rs W′_rs (dE_s/dx D_y a_r + dE_s/dy D_x a_r) + Σ_r ẇ^x_r ṗ_r(t_y)
dynamic_second  H″_xy = Σ_rst W″_rst (a_r + p_r) dE_s/dx dE_t/dy
```

`dynamic_hessian::corrections`' two, at NEVPT2's a_r and a_r + p_r, and
the product's weight row ⟨ẇ^x, ṗ(t_y)⟩ taken once, never with (x ↔ y)
added: the product along t_y, ẇ^y in its slot, gives ẇ^y's cross terms
in its other rows, so H′ alone is not symmetric and the assembled
Hessian is. They are `fb_mcscf::nevpt2::hessian`'s `dynamic_first`,
which takes ẇ, D a and ṗ per coordinate, and `dynamic_second`, beside
`hessian_tangents::weight_tangents`' ẇ^x = W′ dE/dx; with no β all three
are zero.
Each statement names the fixed-weight piece it reuses: the CP columns are
the CASSCF Hessian's dynamic ones, E_ρ's three places the fixed-weight
ones at v, the Z terms the fixed-weight ones at the dynamic z, the
product the fixed-weight one with its weight slot, the κ_oo rows
unchanged (the bracket their derivation sets to zero is now the dynamic
CP's orbital rows, W′ term included, zero at λ^A), and H′ and H″
`dynamic_hessian`'s. q and u each sum to 0, so v sums to 1 and the core's
weight is unchanged; v may have negative entries, so E_ρ's places take
Σ_s v_s of the roots' one-hot pieces, as the CASSCF Hessian takes its mix.
With W′ = W″ = 0, q, u, ẇ and both corrections vanish and this is the
fixed-weight Hessian at the converged weights (checked through the chain
by `nevpt2_dw_hessian_device.rs`'s
`without_the_corrections_it_is_the_fixed_weight_hessian`, #4251).

**What it refuses beyond the fixed-weight Hessian's**: a root whose weight
is under **1e-6** (`hessian_tangents::WEIGHT_FLOOR`, refused by
`weight_tangents` and `dynamic_second`), naming β, the CASSCF Hessian's
floor (a CP column's CI error grows as τ / w_r); a pivot of `1 + M W′` or `1 + M W′ᵀ` at or under
1e-12 of the largest, `Numerical` naming β; two converged weights that
agree, above. Under PC a degenerate inactive pair is taken, its terms
along the weight slot too ("A degenerate inactive pair").

## Where there is no Hessian

Each refusal is `Numerical` unless said otherwise, names what it found and
returns no Hessian; the CP solve's own (a saddle, a singular H̃) are passed
on as they come. **The single-state refusals apply to term (i) root by
root, on every model state** a QD state's couplings read, whatever W^P
weighs it: a state with W^P_NN = 0 still enters through h_PN. The analytic
Hessian reproduces a method's artefact exactly; it does not remove one.

### SC

- **Empty perturbers.** At a symmetric geometry a perturber can be empty
  by symmetry, |N| ≤ 1e-14, the energy's guard. A direction that breaks
  the symmetry populates it at second order, where its energy is
  homogeneous of degree two: along one direction a quadratic form, taken
  at the finish's multipliers at the ray's limit η = H^uu / N^uu. Along a
  pair (u, v) that both populate it, it takes the mean η and is scored by
  ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η| at unit populations,
  weighted by the perturber's share of the pair's Hessian; **past 1e-6 the
  pair is refused**: the energy is a second derivative along every line
  but no bilinear form there. A coordinate breaks the symmetry when its
  population exceeds **1e-10 of the largest population scale over the
  coordinates**, not its own (a rigid translation's tangent is round-off
  and populates everything against its own scale); every two breaking
  coordinates are taken again as each other's partners, and every refused
  pair is named in one error. In QD every ket's empty tuples are scored so,
  and a coupling (M, N) whose bra is populated where the ket is empty is
  first order in the coordinate (Eq. `qd-scfail`): the pair's block is
  refused when the defect meets a non-zero transition tangent.
- **Mixing inactive pairs.** SC is not invariant to inactive rotations.
  A coordinate i that couples two near-degenerate inactive orbitals turns
  them within t_mix = 1 / (2 |κ_oo^i_pq|), the half-width of their avoided
  crossing, past which the curvature is another branch's. **Any coordinate
  with t_mix under 1e-3 bohr is refused**, naming the coordinate, its pair,
  the gap and t_mix, and saying to use PC: the surface switches branch
  inside a vibrational or finite-difference step. The smallest t_mix
  accepted is reported. It reads κ_oo from the tangents and ε from the
  adjoint, before any product.
- **Conditioning.** A kept perturber whose relative rounding bound on its
  norm, ρ_t = σ_t / |N_t|, is past **1e-7**, over the roots W weighs, is
  refused, naming the root, the class, the perturber, N and ρ and saying
  to use PC: Sr's, Si's and Sir's N and H are einsums whose O(1) terms
  cancel, so a walk moves η_t by about ρ_t (1 + |η_t|), and the Hessian's
  parts, from separate walks, cancel to the element. 1e-7 is the
  `cpp-final` measurement's log-midpoint between the largest accepted ρ
  and the smallest refused one. σ_t is half a unit round-off absolute
  for those three classes and 4ε |N_t| for every other with a finish;
  Sijrs and a one-function class, whose amplitudes do not read N, have
  none. The products' walks report each root's largest ρ_t from the
  tables they walk, a root W does not weigh (Σ_I |W_IJ| = 0) reporting
  none, and the refusal comes after the product (a QD state's before its
  partnered pairs), every reported root's ρ_t named in it; an accepted
  run writes them as `rounding`.

**Null-norm perturbers (#3430).** At a symmetric point some SC perturbers
have a slab row the RDMs annihilate, so their N is rounding-sized, about
1e-8, not zero, and the 1e-14 guard keeps them; their c = −N / (ΔN + H) is
then a ratio of two rounding-sized numbers. The guard is PySCF's absolute
one and no relative one ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"Perturbers empty by symmetry"), and the Hessian takes it as the energy
and the gradient do, so the three differentiate one functional: such a
perturber is not empty to the rules above, and its conditioning is the
conditioning refusal's.
The Hessian's references at symmetric geometries (`nh3_cs_sto3g`,
`hcn_sto3g`, the C2v water) are where it would show.

**A perturber empty by spin** (an open shell's tuple whose row the RDMs
annihilate for every state of the reference's spin) stays empty along
every direction of that spin: it is never populated, takes no partner and
is not refused.

### PC

PC has no empty perturbers (a tuple that vanishes by symmetry has
b = S x = 0 and moves as a smooth quadratic), so it takes no partners, and
it is invariant to an inactive rotation, so it has no mixing step. Its
refusals:

- **A class kept below 1e-10** of its metric's largest eigenvalue, on any
  state, before the Lagrangian is solved, naming the state, the class, its
  kept and the floor that would cut it: the second derivative is not
  attainable there.
- **The Schur lift.** A null mode of S can rise at second order along the
  CI vector's path: with S(t) = S + t S′ + ½ t² S″ the null block's
  eigenvalues rise as ½ t² eig(L), L = 𝒫 (S″ − 2 S′ S⁺ S′) 𝒫 ⪰ 0, 𝒫 the
  null projector, and a lifted mode crosses the cut at
  t* = √(2 cut σ_max / ℓ), ℓ = eig(L). The product stays the exact
  derivative of the dropped branch and reports t* per direction and class;
  along a coordinate's own t, its CI part the CP response, t* is in bohr,
  and **any coordinate and class with t* under 1e-3 bohr is refused**,
  every one named with its t*. In QD, on every model state: a ket's cut
  modes that lift along a direction with a first-order overlap to another
  state fail the coupling one order earlier (Eq. `qd-pcfail`), so a chunk
  the product refuses is taken again a direction at a time, and pairs of
  such coordinates as each other's partners; all named in one error, each
  block with its coupling, class and both t*.
- **A pole**: the energy's own refusals of a class (no positive metric
  eigenvalue, an intruder, a denominator at round-off), passed on.

The null modes are of three kinds: **structural**, operator identities null
for every state, which never lift (L = 0); **spin**, null for every state
of the reference's spin, kept null along a path of that spin ("Open
shells"); and **spatial symmetry**, which a coordinate that breaks the
symmetry lifts.

**The floor.** Every PC part, the Lagrangian's adjoint, the products and
term (ii)'s couplings, runs at one conditioning floor, `[hessian]
pc_floor`, default **1e-10** of each metric's largest eigenvalue: kept
modes just above the round-off cut make PC's second derivative not smooth
(a central-difference ladder of the adjoint never converges at PSB3's), and
at 1e-10 it is clean. A floor of 0 restores the energy's round-off cut,
and then the kept refusal above is what guards the Hessian. A `[gradient]`
beside it is taken at the same floor. Every walk at the base inputs reads
the base walk's matrices, in QD each bra's transition metrics S^(J,I) and
S₁^(J,I) among them (#4218), and every chunk of coordinates one store of
them, so a solve's 1/kept amplification of two builds' rounding does not
reach the Hessian's asymmetry (#1318's measurement, in
`cpp-final:src/hessian/README.md`). Nor do the derivatives' own rounding:
the product takes Ṡ and K̇, which Uᵀ · U carries into the solve's
1/kept, by the class metrics' central polarization at the power of two
nearest the smallest ‖x‖ / ‖ẋ‖ over the integrals and RDMs, exact for
their degree two, as `cpp-final`'s `pc_solve_tangent` does; the line's
six rungs at a 64th of that ratio, which the bars still take, put about a
hundred times the rounding there and left
`h2co_skew_ccpvdz_sa3_weighted`'s state 1, kept 1.5e-8, asymmetric by
6e-9 of its largest element against the 1e-9 below (#4218).

**In QD** each ket's class product carries its bras in the one-root
product's own body (`fb_mcscf::nevpt2::pc_hvp`'s "PC-QD", the port of
`pc_couplings_hvp`): each coupling's multipliers' tangent through the
ket's one factorization, each bra's rows and transition bars at shifted
inputs, and every bra's rows in the kept span's rotation. It **always
takes the kept span's rotation**: left out, the one-root product misses
by 4e-3 to 7e-2 wherever a real mode is dropped (#4040), so leaving it out
beside a bra is refused `InvalidConfig`. The pair walk over it is
`fb_mcscf::nevpt2::qd_hvp`'s `pc_effective_hamiltonian_hvp` (#3357): per
direction and ket, each class with a solve with the ket's bras at W, every
pair at the floor, each ket's row of transition bars handed over as the
reverse hands them, and Sijrs SC-QD's at tr W. Each ket's base walks are
its caller's, kept by the walk backwards that gives the bars at the point,
so no walk runs twice; a ket kept under 1e-10 is refused before the walk,
naming the state and the class (#4117). The Schur lift on every model state
is `qd_hvp`'s `pc_effective_hamiltonian_lifts` (#4117): per direction, ket N
and class, the lift along N's own path on the root set, c_N(t) = e^{tK} c_N,
its second RDM derivative Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N),
for every model state whatever W weighs it, with N's null modes'
first-order overlap with each bra M ≠ N, ρ = Eᵀ [V_nᵀ A′ − W Uᵀ A],
W = V_nᵀ S′ U, in units of ε √d / kept over the modes that reach the cut
within 1e-3 (`pc_lift::LIFT_STEP`). `PcQdLifts::refused` gives the first
block whose overlap is past 100 units (`pc_lift::LIFT_OVERLAP`) along a
direction and its partner (the direction itself without one), ket-major,
then bra, then class, with both t*: one class past the bar is the block's
refusal, as `cpp-final`'s product stops at it, and the other classes'
overlaps stay in the lifts (#4216; on `h2nb_sto3g_sa2` ket 1's Sijr, Srs
and Sir each pass it, 5.6e12, 1.9e12 and 3.9e10 units along B2 1, and the
block names Sijr).
`fb_mcscf::nevpt2::hessian_product`'s `qd_pc_hessian_product` (#3362) is
SC-QD's product with this pair walk in its place, every pair at the floor:
per direction the lifts before the walk, a direction whose blocks refuse
`Numerical` naming the block with its coupling, class and both t*, and
each direction's lifts returned; its partners pair directions for that
refusal alone. Taking a refused chunk again a direction at a time and
pairing such coordinates is its caller's (#3370). At one root, with no bra,
the lifts are the one-root product's per |u|². The lifts are in the point's
sign gauge (#1203): within one run they repeat, a root's sign flipped with
its part of the direction and W's row and column leaves them and the
product but that root's ẏ as they are, and nothing committed reads them.

**Where it is built.** `[hessian] pc_floor` is `HessianTable::floor`,
which `nevpt2_response`'s walk backwards takes in a Hessian's run (0
without `[hessian]`), so the Lagrangian, a `[gradient]` beside it among
its readers, is the floor's. At one root `nevpt2_hessian_response` takes
the tangents with PC's degenerate-pair rule and no mixing step, then
`pc_hessian_product` along every coordinate's t_i at the floor, paired
with the coordinates' stacks by three gemms, Ḣᵀ ḣ̄ + Ḃᵀ Λ̇ + Ċᵀ ẏ, into
`hvp` (`steps/src/steps/nevpt2/hessian/product.rs`); every other part is
SC's chain's as it stands. Its report, and `hessian.json`'s, holds
`pc_floor`, each class's `kept` at the point and its `lift_step`, the
smallest t* over the coordinates in bohr (null where nothing lifts), in
PySCF's class order. The kept refusal is `nevpt2_response`'s walk
backwards in a Hessian's run (`steps/src/steps/nevpt2/response/walks.rs`),
from `pc_adjoint`'s class energies at the floor, so no Lagrangian is
solved for a Hessian it refuses; a `[gradient]` alone, at the energy's
cut, is not refused. The lift refusal is the step's, over
`pc_hessian_product`'s lifts, against `LIFT_BOUND`, 1e-3 bohr, a stated
convention and no key, each coordinate named by its index in `[hessian]
coordinates` or, without it, by its atom and axis. A pole comes back from
`pc_adjoint` and the product with its kind and message unchanged. A pair the
degenerate-pair rule records is taken by "A degenerate inactive pair"
below.

At a QD state `nevpt2_hessian_response` takes `qd_pc_hessian_product`
along every coordinate's t_i with no partners, at W and the run's floor,
paired with the stacks as at one root
(`steps/src/steps/nevpt2/hessian/pc_qd.rs`). `HessianTable::floor` is
that floor at a QD state too, and `nevpt2_response`'s QD walks forward
and backwards and its coupling's D^PT2, the Lagrangian's and term (ii)'s
couplings' (`nevpt2_eigenvector_response`'s, through
`steps/src/steps/nevpt2/response/walks.rs`), take it, so H_eff, its W,
the Lagrangian, the couplings and the product are one floor's (#4214); at
0 the product's ket kept refusal guards it. A chunk the product refuses
for a block is taken again a direction at a time, then each pair of the
coordinates refused alone with one as the other's partner, every refused
pair named in one `Numerical` with its blocks; past the product, a
coordinate whose t* is under `LIFT_BOUND` on any ket is refused as at one
root, naming the state. The report and `hessian.json` add `ket_kept` and
`ket_lift_step`, each ket's in turn, `kept` and `lift_step` each class's
least over them. A degenerate pair the tangents record at a QD state is
taken by "A degenerate inactive pair" below, over the QD product at W.

### A degenerate inactive pair

Two core (or two virtual) orbitals under PC's reach, |ε_p − ε_q| <
1e-4 Eh (#3367, #3369). κ_oo^x would divide by the gap, and the 1/gap²
parts it feeds (the product's κ_oo–κ_oo block and κκ) cancel in the sum at
the price of digits, C / gap² of rounding left; so PC does not divide
there. **PC's energy is smooth at the pair**: written with f's whole
inactive blocks each class energy is a resolvent Ẽ in them, invariant
under any rotation within the core or within the virtuals, and the
canonical evaluation is Ẽ where the blocks are diagonal. So the pair is
left unrotated, κ_oo^x_pq = 0, and the Hessian adds the Taylor terms of Ẽ
in the pair's off-diagonal δ_P = f_pq:

```text
H_ij += Σ_P (φ^P_i K^P_j + φ^P_j K^P_i) + Σ_PP' M_PP' φ^P_i φ^P'_j
φ^P_i = f^(i)_pq      K^P_j = ∂_t_j (∂Ẽ/∂δ_P) at fixed δ      M_PP' = ∂²Ẽ/∂δ_P ∂δ_P'
```

(2 z^c_pq = ∂Ẽ/∂δ_P is already in the Lagrangian.) Each is read by the
product at z = 0 in a basis turned within the pair, where δ is a split of
the diagonal: by π/4 it reads δ (M_PP, and K^P_j with t_j turned back), by
π/8 (d + δ)/√2, by 0 d, d the pair's own split (M^dP, the one cross term
the π/4 basis misses). Nothing divides by the gap; the terms are exact at a
degenerate pair and O(gap) off one, and the reach, 1e-4 Eh, sits between
that bias and the division's rounding. **A cluster**, three or more
orbitals such pairs chain together, is taken whole: every pair within it,
M_PP' of two pairs sharing an orbital by polarization along Y = δ_P + δ_P'
in the basis that diagonalizes it. **A cluster past six orbitals** falls
back to disjoint pairs, the closest first, the rest divided, and is
`Unsupported` only where pairs under 1e-6 Eh still join more than six. In
QD every H_eff element is a resolvent in f^SA's blocks, so term (i) takes
the pair the same way over the QD product at W, and **term (ii) needs
nothing new**: it reads the couplings alone, each a gradient whose z^c
already carries the pair. The pairs, the part and the shift of E_corr in
each turned basis against the canonical one are reported. SC keeps the
1e-6 Eh rule and refuses: it is not invariant.

**Where it is built.** The pairs are the tangents': under PC
`fb_mcscf::nevpt2::hessian_tangents`' `kappa_oo` records, along every
coordinate, every pair `taken_pairs` takes in each inactive block, every
pair closer than `REACH`, 1e-4 Eh, and every pair of a cluster such pairs
chain together, also those past the reach between its ends; within a
cluster of more than `CLUSTER`, six, orbitals only the pairs under the
reach, the closest first, each orbital in one at most, the rest divided;
and beside them every pair under the 1e-6 Eh floor, whatever the fallback
leaves. Each constant's doc comment carries its reason ("Where a pair is
taken" and "A near-degenerate cluster" of `cpp-final:src/hessian/README.md`,
#1296 and #1314). At one root `fb_mcscf::nevpt2::hessian`'s
`degenerate_pairs` gathers the records, every coordinate's, each pair once,
and refuses `Unsupported` a cluster (`clusters`, the orbitals its pairs
join) past six orbitals, naming them, which only pairs under the floor can
still join; `degenerate_terms` reads the terms by
`pc_hessian_product` at the run's floor and z = 0 at the turned point
(Uᵀ h U, Uᵀ B_Q U), C itself never turned, the pairing with every t_j
by three gemvs at U · Uᵀ of h̄'s and each Λ_Q's change. It is
`nevpt2_hessian_response`'s, after the product, the part `degenerate` in
the coordinates and brought back as Qᵀ P Q like the product's; the
report and `hessian.json` gain `degenerate_pairs`, `degenerate_clusters`
and `rotation_shift` (empty, empty and 0 with no pair, where the path is
not entered and the part is +0.0). At a QD state `degenerate_terms`
takes the roots' weights and term (i)'s W beside every root's CI vector,
and each reading is one `qd_pc_hessian_product` at z = 0 along the
turned basis's diagonal, no partners and no weight slot, the shift taken
on E_corr[W] = Σ W_rs H_eff,rs; `pc_qd.rs` takes the recorded pairs
through the same path as one root, after the product.

**At dynamic weights** (#4275) t_j carries the weight slot ẇ^j, and Ẽ
reads the weights only through γ_SA, in ε and f^SA ("Dynamic weights":
the product's ω slots are Ẽ's whole weight dependence). Two of the
pair's three per-coordinate numbers already see it: φ^P_j and d^P_j are
read from f^SA's tangent, which takes γ̇_SA += Σ_r ẇ^j_r γ_r
(`hessian_tangents`' κ_oo at f^SA). The third does not: the π/4
reading's pairing G^P_j = ⟨t_j, ∂(h̄, Λ, ȳ)/∂δ_P⟩ is the derivative of
∂Ẽ/∂δ_P along t_j's ḣ, Ḃ and ċ, and K^P_j = G^P_j + M^dP d^P_j −
M_PP φ^P_j takes t_j's own δ and d out of it on the premise that G
was read along the whole of t_j. Along ω the derivative of ∂Ẽ/∂δ_P
is, by the symmetry of second derivatives, ∂p_r/∂δ_P, p_r = ∂Ẽ/∂w_r,
which is the reading's own weight row ṗ (the product along δ_P answers
with ṗ beside h̄'s, Λ's and y's changes, "The responses"). So

```text
G^P_j = ⟨(ḣ, Ḃ, ċ)_j turned back, ∂(h̄, Λ, ȳ)/∂δ_P⟩ + Σ_r ẇ^j_r ∂p_r/∂δ_P
```

and K^P_j, M_PP', M^dP and the assembly are as at fixed weights: M and
M^dP read δ and d alone, and the weights' second-order terms, H′ and
H″, read no δ (their ṗ(t_y) is the product's along t_y, which sees no
δ of the pair, so the cross term ⟨ẇ^x, ∂p/∂δ_P⟩ φ^P_y is K^P_x's and
nowhere else). Without it K^P_j would take out ẇ's share of δ and d
that G never put in. `degenerate_terms` adds it from each π/4 reading's
ṗ against the coordinates' slot, the stacks' ẇ (none under the test
build's control that drops the slot, which drops this with it).

**It is zero at a pair symmetry makes.** At dynamic weights two roots
of one energy are refused, so each root is a one-dimensional irrep of
the point's group and γ_r, F[γ_r] and p_r are totally symmetric, while
δ_P of two orbitals a degenerate irrep makes (or of two irreps) is not:
∂p_r/∂δ_P is the derivative of an invariant along a non-invariant
direction at the symmetric point, 0, and ẇ's share of φ^P and d^P is
F[γ_r]_pq and its split, 0 too. Only a pair degenerate by accident
within one irrep carries it, which no chain case here has, so a chain
case at a symmetric pair checks the pairs' path at dynamic weights and
not this term.

## Open shells

Every statement above is over spin-summed RDMs and spin-free operators:
the builders' tangent's RDMs are the bra/ket builds of `rdm3` and
`trans_rdm3` at (ċ, c) and (c, ċ), which take any N_α and N_β; the
products' reverse halves are the gradient's, which take them; the CASSCF
Hessian's pieces are over the spin-summed RDMs of one (N_α, N_β) sector;
and f, ε and γ_SA are the spin-summed Fock's and densities. Each root is
the M_S = S component of its multiplet, all of one spin. **Nothing in the
equations changes.** What the C++ path assumed and this one does not: its
step refused N_α ≠ N_β, and every footprint and string count there was
over one string set. Here the only closed-shell assumption the chain
carried was `[hessian]`'s own config check, which refused N_α ≠ N_β
beside every method; it now refuses it beside every method but
`[nevpt2]` (#3372), and no step, footprint or string count of the chain
changed.

**The Schur lift's spin null modes.** Sr's and Si's internal functions,
three active operators on |Ψ⟩ coupled to one external electron, carry an
internal spin S_int reachable from the reference's S by a tensor of rank
at most 3/2, and the external electron couples back to S only when
|S_int − S| = ½. So **the spin-null modes are those of S_int = S ± 3/2**:
for a singlet the quartet modes, **for a doublet the quintet modes**
(S_int = 2; S_int = 1 is reachable and real), and S − 3/2 too from a
quartet up. The other classes have none: their internal spins all couple
back. A path of states of spin S keeps them null, L = 0 on them: the CP
responses are of spin S, since their right-hand sides are a spin-free H^x
on a root of spin S and H − E commutes with S², up to the solve's
residual. So the lift's refusal does not fire on them, at any S, and the
check reads the null modes by σ, not by kind.

**Nothing is refused for an open shell** beyond the energy's own
([`nevpt2.md`](nevpt2.md), "Open shells": a mixed-spin effective
Hamiltonian). The open-shell references, a doublet's one-root SC and PC
Hessians whole and its QD states' H·v over its doublet roots, are
differences of this tree's own analytic gradient, the only check the
open-shell path has, held from the config by
`steps/tests/device/nevpt2_open_shell_hessian_device.rs` (#3372), PC's
run among them the check that the lift's refusal does not fire on the
quintet modes: the skew water cation of the gradient's
references in STO-3G, each displaced CASSCF gated at a minimum of the
coupled orbital-CI Hessian (`mcscf/gpu/tests/data/nevpt2_hessian_open_shell/`,
#4157). Its QD is the SA-3 of the three lowest doublets, not of two: a
triatomic's roots are A′ or A″ at every geometry, so its lowest two never
couple and a QD over them alone would difference two state-specific
gradients.

## Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

After `[casscf]` ([`casscf.md`](casscf.md), "The loop") and beside it:

```text
hessian_shell ──────────────────────────────────┐
scf ─ … ─ casscf ─ nevpt2_response ─ df_hessian ─ casscf_hessian_response ─ nevpt2_hessian_response ─ hessian
                                   └ nevpt2_hessian_skeleton ────────────────────────────────────────┤
a QD state, after it:              └ nevpt2_eigenvector_response ────────────────────────────────────┘
```

**A QD state's refusals come before the plan's other steps past the
CASSCF** (#4464): beside a QD `[nevpt2]` the CASSCF's `df_hessian`
requests no `casscf_response`, whose place `nevpt2_response` takes, and
`nevpt2_eigenvector_response` reads `nevpt2_response` for the order
alone, so a run its table of divisions refuses runs no CP solve and no
coupling, only the SCF, `eri` and `hessian_shell` before it.

`nevpt2_response` is the gradient's ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"Steps"), with its adjoint, z^c, ζ and multipliers kept, and with dynamic
weights every root's z_r = −Y_r and g_r, laid out as `casscf_response`'s,
and the weight terms p, a = Gᵀ Z, q and u beside the mix v: it takes
`casscf_response`'s place for the CASSCF Hessian's steps as it does for the
gradient's, and no `nevpt2` energy step is planned. The CASSCF Hessian's
steps run as at a state average's root ([`casscf_hessian.md`](casscf_hessian.md),
"Steps"), **their multipliers the NEVPT2 Lagrangian's and their mix the
Lagrangian's** (ρ, or v with dynamic weights). Beside
`[nevpt2]`, `casscf_hessian_response` solves the CP columns and stops
(with dynamic weights forming, past them, each root's g_s·λ^x and D_x a_r
at NEVPT2's z, #4229),
its terms of a CASSCF root left to `nevpt2_hessian_response`, which takes x
with every pair's rotation; it applies no eliminated-pair term, since a
QD state's equal pairs are parameters (θ and ζ), not eliminated. **At one
root** the CASSCF Hessian's two steps are the state-specific ones as they
stand, E_cas's E_xy and E_xλ λ^y (the first step of the SC-NEVPT2
Hessian of `cpp-final:src/hessian/README.md`), their explicit pass taking
no multipliers: the Z terms' three places, L_AB among them, are all
`nevpt2_hessian_response`'s, at the Lagrangian's (Z, z), as its fifth. The
skeleton is a step of its own, `nevpt2_hessian_skeleton`, since its
explicit pass lays its tenants from the scratch's start as the Z terms'
L_AB does; and the sum is `hessian`, the plan's target, `Hessian<Casscf>`
behind `nevpt2_response` as the gradient is `Gradient<Casscf>`
([`derivatives.md`](derivatives.md), "What a method implements with its
own body"; #4393): its own impl reads the NEVPT2 Hessian's steps
beside `[nevpt2]` and holds NEVPT2's record in its `Output`.
**A QD state's term (ii)** is `nevpt2_eigenvector_response`'s: it builds
`nevpt2_response`'s point and `df_gradient`'s prelude once, then a pair
P < Q at a time h_PQ's Z-vector, the core-off pass at its multipliers and
h_PQ on the host, every h_PQ in the sign of the first pair's R (each later
pair's times s_P s_Q, its R_P's and R_Q's signs against those), and the
closed forms. At a QD state `nevpt2_hessian_response` reads it for
R_P, and the sum `hessian` for term (ii); E_ρ's L_Ax and L_xx are
`nevpt2_hessian_response`'s, by `hessian_share::share` over H̃ built at
ρ's RDMs and Fock, one column of x at a time, the right-hand side at ρ
the CASSCF's `df_hessian`'s, and ζ's mixed share is taken against x there
beside its xx share (#3368). At weights not all equal the steps are the
same (#4124): each pair r < s rotates or not by `rotating_pairs`
([`casscf_hessian.md`](casscf_hessian.md), "Root rotations"), a rotating
pair's Θ a CP parameter of `casscf_hessian_response`'s solve and of x, an
equal pair's θ Eq. `qd-theta`'s and its ζ a multiplier; E_ρ's rotation
rows take 2 (ρ_r − ρ_s) at every pair. A PC-QD state's Hessian runs at
`[hessian] pc_floor`, as one root's (#3370, #4214).
`examples/qd_nevpt2_hessian.toml` is a QD state's at unequal weights.

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `hessian_shell` | The DF-RHF Hessian's, as the CASSCF Hessian's | The one-electron store | exists |
| `nevpt2_response` | The gradient's, its adjoint (h̄, Λ, X), z^c, (Z, z, Θ), ζ and, with dynamic weights, p, q, u and the per-root solves kept; PC at the Hessian's floor; of a QD state the table of divisions right after H_eff, before its Lagrangian, any CP solve and any other step past the CASSCF (the dynamic weights' per-root solves after it): the edge root by one more CI solve of n + 1 roots over H₀'s sigma at the solution's orbitals, its Davidson scratch the step's, none where Weyl's count of the roots' spin has no further root | As the gradient's, and those; of a QD state the QD gap and the edge | #3327, #3330, #3333, #3363, #4181 |
| `df_hessian`, `DfHessian<Casscf>` | At one root the state-specific CASSCF Hessian's as it stands, E_cas's E_xy; at a state average's root as the CASSCF Hessian's there, at the mix with the Lagrangian's multipliers folded into its one explicit pass (E_cas's or E_ρ's E_xy and the Z terms' L_AB together), ζ's skeleton and mixed shares by its polarization, and the CP right-hand sides at the averaged weights and at the mix; with dynamic weights every root's one-hot stacks, E_s^(x) and z·G_s^x at the Lagrangian's z, the mix v = ρ + q + u, and the weights' refusals naming β | E_xy's pieces at the Lagrangian, the right-hand sides, F^[x], ζ's covectors; with dynamic weights the per-root stacks, E_s^(x) and z·G_s^x | #3107, #3363, #4126, #3368, #4229 |
| `casscf_hessian_response` | The 3 n_atom CP columns by the block solve on gpu0 (Woodbury with dynamic weights, over `nevpt2_response`'s roots' solves); at one root E_cas's E_xλ λ^y beside them, as it stands, and of a state average's root nothing past them beside `[nevpt2]` but, with dynamic weights, each root's one-hot product over Λ and NEVPT2's z | λ^x, the residuals, with dynamic weights g_s·λ^x and each root's D_x a_r = z·g_r^(x) + z·H_r·λ^x, `dynamic_first`'s | #3099, #3411, #3363, #4126, #4229 |
| `nevpt2_hessian_response` | On gpu0 under the manager's lock: `derivative`'s first derivatives again, a run of atoms at a time, into t_x with κ_oo, θ and ẇ, taken into the coordinates' t_i a run at a time; the refusals of "Where there is no Hessian" before the products; Σ ⟨t_A, HVP t_B⟩ with SC's partners; E_ρ's L_Ax and L_xx places at the mix; the Z terms at (Z, z), at one root L_AB among them, I^x Z and the third derivative at Z over x; ζ's xx share; τκ, κκ and the κ_oo rows; PC's degenerate pairs; H′ and H″ | Every NEVPT2 part, k × k, by name; each in Cartesians, the product's, the rotation terms', the κ_oo rows' and H′'s and H″'s brought back as Qᵀ P Q; the reports (gaps, maxima, t_mix, t*, kept, ρ_t, the defect, the pairs) | #3363, #3365, #4081, #3367, #3368, #3370, #4158, #3371 |
| `nevpt2_eigenvector_response` | A QD state's, after `nevpt2_response`: every coupling h_PQ, Q ≠ P, through the gradient's coupling path one pair at a time, and the closed forms on the host | Term (ii), dR_P, the couplings, the sum rule, the QD gap | #3366, #4038, #4230, #3371, #4464 |
| `nevpt2_hessian_skeleton` | On gpu0 under the manager's lock: the skeleton Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s adjoint through `adjoint_xy` and `EriManager::hessian`, the host's four integrals at its forms | The skeleton, k × k | #3363 |
| `hessian`, `Hessian<Casscf>` | A host step and gpu0's eigensolve: the sum of every step's parts, all Cartesian, its asymmetry and symmetrized form, the frequencies | `hessian.npy`, `hessian.json` | #3363, #3368, #4393 |

`hessian.json`'s `terms`, under `[hessian] terms`: `exy` (E_xy, at one
root E_cas's, at a QD state at the Lagrangian with the Z terms' L_AB
folded), `cp` (at one root E_xλ λ^y, the
state-specific response; at a QD state the right-hand side at ρ against x
in both orders), `z_lxy` (at one root the Z terms' L_AB), `root_hessian` (a QD state's x_Aᵀ H̃_ρ x_B), `z_lx`, `z_third`, `zeta` (QD), `skeleton`, `hvp`,
`rotation_tau`, `rotation_kappa`, `koo_rows`, `degenerate` (PC),
`dynamic_first`, `dynamic_second` (dynamic weights) and `term_ii` (QD).
Each file and its load are [`step_files.md`](step_files.md)'s, added by
the step's issue.

## Config

| Key | Default | Meaning |
|---|---|---|
| `[hessian]` beside `[nevpt2]` | | The SC- or PC-NEVPT2 Hessian (`contraction`) of a one-root `[casscf]`, or with `quasi_degenerate` of QD state `[hessian] root` of a state average, at fixed or dynamic weights |
| `[hessian] root` | 0 | Without `quasi_degenerate`, 0 alone; with it the QD state, H_eff's eigenvalues ascending; past the last, or other than a `[gradient] root` beside it, `InvalidConfig` at its line |
| `[hessian] coordinates` | Cartesian | From 1 to `3 n_atom` rows of `3 n_atom`, orthonormal to 1e-10: the coordinates the Hessian is taken in ("The single-state assembly"), reported in Cartesians, over the rows' span where they are fewer; give the symmetry-adapted ones at a symmetric geometry under SC, and leave out a block where there is no Hessian |
| `[hessian] pc_floor` | 1e-10 | PC's conditioning floor, relative to each metric's largest eigenvalue, for every part and a `[gradient]` beside it; 0 the energy's round-off cut |
| `[hessian] terms` | | As the DF-RHF Hessian reads it ([`hessian.md`](hessian.md), "Config") |
| `[casscf] response_tolerance` | 1e-10 | The Z-vector's and every CP column's, as the CASSCF Hessian's |

**Refused when the config is read**, each `InvalidConfig` naming the keys:
`[hessian]` beside `[nevpt2]` with `frozen_core` other than `false` or 0
(the tangent and the products are all-electron), or over a `[casci]`;
`[hessian]` beside `[nevpt2]` over a `[casscf]` of two or more roots
without `quasi_degenerate` (the state-specific NEVPT2 Hessian of a state
average's root: its reference is the QD Hessian); `[hessian] root` other
than 0 without `quasi_degenerate`; `coordinates` of no rows or more than
`3 n_atom`, a row not of `3 n_atom`, not orthonormal to 1e-10 or not
finite, or beside any method
but `[nevpt2]`; `pc_floor` negative or not finite, or under
`contraction = "sc"`; and the gradient's and the energy's own refusals
([`nevpt2_gradient.md`](nevpt2_gradient.md), "Config"). A `[hessian]`
without `[nevpt2]` keeps the CASSCF Hessian's own refusals. `hessian.json`
gains `contraction`, `pc_floor`, `e_casscf`, `e_corr`, `max_zc`, the
inactive gaps, the Z-vector's residual, the coordinates when given; SC's
`defect`, `mix_step` and `rounding`; PC's `kept`, `lift_step`, the
degenerate pairs, their clusters and the turned bases' `rotation_shift` (SC's keys under
SC alone and PC's under PC); a QD
state's `state`, `w`, `rho`, `eigenvalues`, `gaps` (the divisions'
table: `qd_gap`, `root_gap`, `edge_gap`, null where the CI has no
further root of the roots' spin, `min_inactive_gap` and
`min_denominator`), `max_theta`, `max_kappa_oo`, `max_zeta` and
`term_ii_share`; with dynamic weights `dynamic_weights_beta`, the
converged `weights` and `mix`.

## What it holds

In doubles, beside the CASSCF Hessian's ([`casscf_hessian.md`](casscf_hessian.md),
"What it holds") and the gradient's ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"What it holds"), each a function of the counts declared in `mem_budget`'s
scratch layout; k = 3 n_atom (charged so under fewer `[hessian] coordinates` too, an upper bound on their stacks), dim the CI's determinants, n the roots:

| Step | On gpu0 | On the host |
|---|---|---|
| `nevpt2_hessian_response` | B_MO and Λ whole, `n_aux n_mo²` each; Q, `k²`; a run's Cartesian ḣ, Ḃ and κ before they are taken into the coordinates, `3 s (n_aux n_mo² + 2 n_mo²)` at s atoms a run, and the CP columns in Cartesians beside the coordinates' ċ and λ_o, `2 k (n_pairs + dim)`; a batch of directions' tangents and the product's scratch at its width, the widest whose footprint is within `[eri] mem_per_gpu` (unset, `DEFAULT_MEM_PER_GPU`, the 2 GiB the ERI's batch widths are chosen within: the step's limit, never what a cap leaves), from one direction and its SC partner, two sets, to every coordinate's, the product taking its directions in chunks of that width (under the least, `Unsupported` naming the key, its value and the least's bytes), PC's one store of matrices beside it; a run of atoms' derivative blocks; the rotation step's four `k n_mo²` stacks, in the one scratch the tangents, the product and the rotation terms take in turn | t's stacks in the coordinates, `k (n_aux n_mo² + 3 n_mo² + n dim + n)`; κ and κ_nr, `2 k n_mo²`; x with every rotation, `k (n_pairs + n dim + n (n − 1) / 2)`; the parts, `k²` each; with dynamic weights ẇ and the per-root scalars, `n (3 k + 1)`; under PC, the product's base walks' U, V, M and M_Δ on the heap, four slabs of `d²` a class with a solve, d its metric's side, and one slab for the rows a class's product carries from one fixed walk to the next, ẏ then ġ of the ket's rows and each bra's and Δ̇, `(shares + n − 1) · tuples · d + tuples` of the largest class (`pc_hessian_product_pool`) |
| `nevpt2_eigenvector_response` | `df_gradient`'s tenants from the region's start (its pass's manager tenants lie there), `nevpt2_response`'s point past them, each built once; one coupling's Lagrangian and pass at a time in them, as the gradient's coupling's | Every pair's h_PQ, `n (n − 1) / 2 · k`; term (ii) and dR_P, `k² + n k`; pinned, the pass's store and partner, `2 n_aux n_mo²`, and h̄, X and the multipliers of one pair, Λ through B's host end |

**The same departure as the energy's from [`memory.md`](memory.md),
"Batched only"**: B in the MO basis and Λ are O(N³) and held whole on
gpu0; the slabs are never held whole.

**Outside the plan, under PC-QD**: the product's base walks hold their
rows, y, ȳ and each bra's `y_{I←J}` and ȳ, across every direction,
O(n_virt² n_core m) on the Rust heap, which no `mem_budget` declares and
"Batched only" says are batched: at S2's QD-PC 31.6 MiB. Holding them is
#4565. A direction forms nothing row-long outside the plan (#4564): its
fixed walks take their ȳ and hand over their y a batch of tuples at a
time through the walk's pinned host end, and what one walk leaves for
the next, ẏ then ġ, is the declared slab above, of the heap kind and not
the device's, since the device's peak at L-RSB is already near a 10 GiB
card's while the host's is ample (`pc_hvp`'s "What it holds").

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The references are
generated and committed, never recomputed in a test: at fixed weights the
`cpp-final` semi-numerical Hessians carried unedited
(`mcscf/gpu/tests/data/nevpt2_hessian/`, #3342), each with its recorded
bar, the ladder's floor; at dynamic weights and open shells, directional
H·v differences of this tree's own analytic gradient by a fourth-order
central stencil at h, h/2 and h/4 (a doublet's one-root Hessians whole,
column by column), each element with the ladder's error estimate (#3343,
#4157).

| Held | Against | Bar | Why |
|---|---|---|---|
| Every tangent (the builders', t_x's, κ_oo's, θ's) and every product, ⟨bars, direction⟩ | the five-point central difference of its forward or its adjoint at the step its test fixes | 1e-7 relative to the largest term | the difference's truncation and rounding |
| E_corr + Φ's share alone at x = κ_oo: product, skeleton, τκ, κκ and the κ_oo rows | the second central difference of E_corr + ⟨z^c, f⟩ over the displaced inputs at fixed CASSCF parameters | 1e-7 of the largest element | the same |
| The skeleton | the symmetric part of the Jacobian of the gradient's extra-adjoint pass | 1e-7 | that pass re-centres the connection at the displaced point, which adds an antisymmetric part |
| Each Z term, ζ's three shares, E_ρ's three places | the five-point difference of their functional | 1e-7 hartree/bohr² | the CASSCF Hessian's bars for the same terms |
| The SC and PC one-root Hessians, each fixed-weight QD state's, every element | the carried reference | its recorded bar (`h2co_neardeg_sto3g` and the degenerate-pair cases twice it: the 1/gap² cancellation spends digits) | the reference's own error |
| A dynamically weighted QD state's H·d; a doublet's | #3343's; #4157's | twice the recorded error estimate plus 1e-7; under PC at dynamic weights plus η max_N \|R_NP\| Σ_M \|R_MP\| / kept_N of the parts' largest element, η = 1e-15, kept_N ket N's least kept metric eigenvalue over its largest | the difference's error and the solves; the kept span's repeatability: a run's metrics differ from another's by η, the GPU sums' order, which ket N's mode kept at σ_k turns by η / σ_k in each part the point's multipliers feed, at R_MP R_NP in state P (#4450): `h2co_skew_ccpvdz_sa3_dw`'s PC state 1, ket 1's Srs at 4.2e-9, 7.5e-5, its Hessian 1.8e-7 to 1.7e-6 from run to run and 1.5e-11 at a floor of 2e-8 |
| A QD state's term (ii) along the carried couplings' direction on `h2co_skew_ccpvdz_sa3` (#4039) | the committed five-point second difference of E_P − 𝓔[W] at fixed W = R_P R_Pᵀ over H_eff re-evaluated at displaced geometries, the CASSCF started from the centre's, the roots' signs read off H_eff on the host | 1e-6 hartree/bohr² | the difference's truncation and the displaced runs' stopping points, about 2e-7 |
| A QD state's term (ii) at dynamic weights, β = 3, along the same direction on `h2co_skew_ccpvdz_sa3_dw` (#4230) | the committed five-point second difference of E_P − 𝓔[W] at fixed W = R_P R_Pᵀ over H_eff re-evaluated at displaced geometries, the weights following them, at h = 2⁻¹¹ bohr (the couplings bend on about 0.01 bohr), f(0) taken as its exact 0 | 1e-6 hartree/bohr² | the stencil's rounding, about 1e-7, and its truncation, about 3e-9 |
| The Hessian's asymmetry before symmetrizing | zero | 1e-9 of max \|H\|; under PC at dynamic weights, plus ε / kept of it, kept the least kept metric eigenvalue over its largest | the CP and Z-vector residuals through the first-order form; a rounding of ε in a metric turns a mode kept at σ_k by ε / σ_k, which H's two triangles take from different products (#4028's amplification): `h2co_skew_ccpvdz_sa3_dw`'s PC state 1 keeps 4.2e-9, its asymmetry 4e-10 to 1.3e-9 of max \|H\| from run to run and 1.8e-13 at a floor of 2e-8 |
| Its sum over atoms per axis | zero | 1e-7 hartree/bohr² | translational invariance at the device bar |
| In symmetry-adapted coordinates (`nh3_cs_sto3g`), the blocks of different irreps | zero | 1e-9 | the symmetry; SC's refused pairs hold the reference's failing pairs and lie in its A″ × A″ off-diagonal block, the kink at the symmetric geometry (`cpp-final:src/hessian/README.md`'s `RefusesTheSymmetricFixturesKinkBlock`, #816's amended acceptance) |
| On `nh3_cs_sto3g`, the A″ coordinates' populations: Sijr, Srsi and Sir | the golden's `sc_empty_perturbers`; none in the A′ coordinates | exact counts; 1e-10 of the largest population scale | the empty rule's floor; Sij and Srs are one-function classes there, kept with no guard ([`nevpt2.md`](nevpt2.md), "SC and PC") |
| ½ ⟨t, HVP t⟩ along one A″ coordinate's physical t, its empty perturbers at the ray's limit | the committed seven-point second difference of E_corr over (h + s ḣ, B + s Ḃ, ĉ) | 1e-7 of the largest class energy | the difference's truncation and rounding; at two roots through the couplings (#4063: `h2co_ccpvdz_sa2` unmoved along a random B direction at W = v vᵀ, against the nine-point second difference of E[W] at k = 2⁻⁷), measured 4.1e-10 against 1e-8, the couplings' share 7.7e2 bars (gfx1200) |
| q, u and ẇ | their sums | 1e-12 | W′'s rows and columns |
| At W′ = W″ = 0 | the fixed-weight Hessian at the converged weights (the step's: `nevpt2_dw_hessian_device.rs`'s `without_the_corrections_it_is_the_fixed_weight_hessian`, SC state 0 at β = 3, each part; #4251) | 1e-10 (layer), 1e-8 (step) | the same arithmetic; one solve against another |
| With dynamic weights and W′ = W″ = 0, or ẇ dropped from the product | the dynamic reference | misses by more than ten times the bar | the correction is what the case tests |
| A degenerate pair's case without its terms | its reference | misses by more than ten times the bar | the terms are what the case tests |

**The response tolerance.** The 2n+1 form is first order in the CP and
Z-vector residuals: at `[casscf] response_tolerance` τ an element moves
by at most 2 max ‖z^y‖ τ, the CASSCF Hessian's bound
([`casscf_hessian.md`](casscf_hessian.md), "The bound on the response
tolerance"), under the bars at the default 1e-10. Term (ii)'s couplings
are first derivatives at the gap-scaled tolerance, so their error is set by
the Z-vector's residual whatever the QD gap.

## What a run measured

Skew H₂CO (C₁, the geometry of `steps/tests/data/nevpt2_gradient/h2co_skew_ccpvdz_sa3.xyz`),
CAS(4,3), at two sizes: **S1** cc-pVDZ / cc-pVDZ-JKFIT (38 AOs, 186 aux
functions) and **S2** cc-pVTZ / cc-pVTZ-JKFIT (88 AOs, 218 aux
functions). Every row shares `[eri] schwarz_threshold = 0.0`, `[scf]
energy_tolerance = 1e-12` and `commutator_tolerance = 1e-10`, `[casscf]
conv_tol_grad = 1e-10` at the default `response_tolerance`, and
`[hessian] terms = true` in Cartesians (12 coordinates) at the default
`pc_floor`; `[resources]` and `[eri] mem_per_gpu` are the defaults and
`sync_stages` is off, so a scope's time is the host's view of it: work it
queued and did not wait on can land in a later scope's. The rows are SC and PC at one root, and one QD state
(`[hessian] root = 1` of `nroots = 3`) under SC and PC, at equal weights
and at `dynamic_weights_beta = 3.0` (converged weights 0.489, 0.406, 0.106
at S1 and 0.484, 0.403, 0.112 at S2). Each column is one run of one
release binary, built at commit 8ba4c8f8, on the RTX 3080 (sm_86, 10 GB,
CUDA, driver 580.126.20) on 2026-12-16, with the card's lock held for each
run. The host's load average was about 2. The configs are outside the
tree, one per column, named by the column. The times are not held to a
bar.

Times are seconds: each step's `run`, and its scopes' `total`, from
`timing.json`. The steps run one at a time, so the step times add up to
execute mode's time, to 0.02 s.

**S1**, cc-pVDZ:

| | SC | PC | QD-SC, equal | QD-SC, β = 3 | QD-PC, equal | QD-PC, β = 3 |
|---|---|---|---|---|---|---|
| Execute mode | 7.48 | 12.89 | 18.93 | 19.26 | 39.00 | 39.75 |
| `scf`; `casscf`; `casscf_response` | 0.06; 0.17; — | 0.06; 0.17; — | 0.06; 0.17; 0.08 | 0.06; 0.11; 0.13 | 0.06; 0.17; 0.08 | 0.06; 0.11; 0.13 |
| `nevpt2_response`: `point`; `lagrangian` | 0.00; 0.10 | 0.00; 0.10 | 0.00; 0.28 | 0.00; 0.38 | 0.00; 0.23 | 0.00; 0.33 |
| `nevpt2_eigenvector_response`: `h_PQ` (×3); the roots' Z-vectors; the step | — | — | 0.98; —; 0.99 | 0.96; 0.10; 1.07 | 0.83; —; 0.84 | 0.82; 0.10; 0.93 |
| `nevpt2_hessian_skeleton`'s `skeleton` | 0.38 | 0.38 | 0.32 | 0.32 | 0.32 | 0.32 |
| The CASSCF Hessian: `casscf_df_hessian`; `casscf_hessian_response` | 0.42; 0.30 | 0.42; 0.30 | 2.41; 0.39 | 2.62; 0.40 | 2.40; 0.39 | 2.62; 0.41 |
| `nevpt2_hessian_response`: `tangents` | 0.25 | 0.25 | 0.28 | 0.28 | 0.28 | 0.29 |
| its `product`; per direction | 2.87; 0.24 | 8.22; 0.69 | 13.48; 1.12 | 13.40; 1.12 | 33.76; 2.81 | 34.06; 2.84 |
| its `z terms` (QD: `e_rho`, `zeta xx` in them); `rotation terms` | 2.84; 0.01 | 2.89; 0.01 | 0.37 (0.01, 0.03); 0.01 | 0.39 (0.04, 0.03); 0.01 | 0.37 (0.01, 0.03); 0.01 | 0.39 (0.04, 0.03); 0.01 |
| `nevpt2_hessian` (one-electron terms, sum, harmonic analysis) | 0.003 | 0.003 | 0.004 | 0.004 | 0.004 | 0.004 |
| Device: the budget's charge, `total`; the peak less the context | 268; 1526 MiB | 262; 1520 MiB | 270; 1530 MiB | 270; 1530 MiB | 276; 1538 MiB | 276; 1538 MiB |
| Host: the charge, pinned + heap; the peak resident set | 19; 530 MiB | 19; 532 MiB | 19; 540 MiB | 20; 541 MiB | 19; 540 MiB | 20; 539 MiB |

**S2**, cc-pVTZ:

| | SC | PC | QD-SC, equal | QD-SC, β = 3 | QD-PC, equal | QD-PC, β = 3 |
|---|---|---|---|---|---|---|
| Execute mode | 42.21 | 72.40 | 53.86 | refused | 185.01 | 187.58 |
| `scf`; `casscf`; `casscf_response` | 0.13; 0.29; — | 0.13; 0.29; — | 0.13; 0.29; 0.09 | | 0.13; 0.29; 0.08 | 0.13; 0.21; 0.15 |
| `nevpt2_response`: `point`; `lagrangian` | 0.01; 0.17 | 0.01; 0.18 | 0.01; 0.44 | | 0.01; 0.34 | 0.01; 0.49 |
| `nevpt2_eigenvector_response`: `h_PQ` (×3); the roots' Z-vectors; the step | — | — | 2.51; —; 2.53 | | 2.21; —; 2.23 | 2.20; 0.16; 2.38 |
| `nevpt2_hessian_skeleton`'s `skeleton` | 2.49 | 2.49 | 2.48 | | 2.49 | 2.48 |
| The CASSCF Hessian: `casscf_df_hessian`; `casscf_hessian_response` | 3.33; 0.62 | 3.31; 0.61 | 22.09; 0.71 | | 22.11; 0.71 | 23.92; 0.75 |
| `nevpt2_hessian_response`: `tangents` | 1.98 | 1.97 | 2.03 | | 2.03 | 2.04 |
| its `product`; per direction | 4.20; 0.35 | 34.44; 2.87 | 20.81; 1.73 | | 152.33; 12.69 | 152.74; 12.73 |
| its `z terms` (QD: `e_rho`, `zeta xx` in them); `rotation terms` | 28.80; 0.04 | 28.79; 0.05 | 2.06 (0.02, 0.05); 0.05 | | 2.07 (0.02, 0.05); 0.05 | 2.11 (0.07, 0.05); 0.05 |
| `nevpt2_hessian` | 0.006 | 0.006 | 0.006 | | 0.006 | 0.006 |
| Device: the budget's charge, `total`; the peak less the context | 907; 2572 MiB | 868; 2532 MiB | 911; 2582 MiB | 911; 2582 MiB | 950; 2620 MiB | 950; 2620 MiB |
| Host: the charge, pinned + heap; the peak resident set | 87; 619 MiB | 87; 630 MiB | 90; 664 MiB | 93; 665 MiB | 90; 692 MiB | 93; 696 MiB |

S2's QD-SC state at β = 3 is refused by SC's conditioning rule ("SC"):
there, the reference root 0's Si perturber keeps N = 5.95e-10, and its
ρ_t = 1.86e-7 is past 1e-7. The refusal comes in `nevpt2_hessian_response`
after its product, 54 s into the run, and names PC. At equal weights,
the largest ρ_t is 1.8e-8, root 1's Si.

Memory is in MiB. The device peak is the process's `used_memory` from
`nvidia-smi`, sampled every 100 ms, less 220 MiB, the peak of an empty
run (H₂ in STO-3G, RHF). The host peak is the child's `ru_maxrss` from
`getrusage`. This host has no `/usr/bin/time`, which reads the same
field. The idle run's peak was 374 MiB, most of it the CUDA libraries.
`budget.txt`'s "heap, unbudgeted" row reads "not measured" in these
runs: the binary at 8ba4c8f8c installed no allocation record. Since
#4290 it installs one, report-only ([`memory.md`](memory.md), "The
budget"). Every measured peak is above its charge, and #4290 measured
what each excess is, rerunning S1's SC, S2's SC and S2's QD-PC at fixed
weights:

- **Device: the kernel stack.** The peak less the context is 1258 MiB
  past the charge at S1 and 1665 to 1670 MiB past it at S2. The
  context's stack limit (`cuCtxGetLimit`, polled every 50 ms) rises from
  1024 B to 13,280 B at S1 and 17,152 B at S2 as the derivative kernels
  first run, and setting those limits in a fresh context takes 1222 and
  1606 MiB, the rise times 104,448 resident lanes (68 SMs × 1536). That
  is 97 % of the excess at S1 and 96 % at S2. The 36 to 64 MiB left is
  under the 560 MiB the kernel libraries' modules take loaded eagerly, so
  it is the modules the run loads lazily. Both are outside the budget by
  decision (#1854), and the device margin covers them
  ([`memory.md`](memory.md), "Caps and margins").
- **Host: the driver's.** The resident set's anonymous part (`RssAnon`,
  sampled every 100 ms) rises 140 MiB above the empty run's at S1's SC
  (charge 19 MiB), 205 MiB at S2's SC (87) and 269 MiB at S2's QD-PC
  (90). Of the 121, 117 and 179 MiB past the charge, the unbudgeted heap
  row is 2.6, 10.8 and 52.3 MiB. The process's whole Rust heap, its heap
  slabs included, never passes 9.4, 38.4 and 79.7 MiB, so at least 106
  to 126 MiB a run is no Rust allocation: it is the driver's and the
  CUDA libraries' own, which an eager module load raises to 1.9 GiB on
  the empty run.

Where the time goes:

- **The product.** At one root it is 38 % of SC's run at S1 and 10 % at
  S2. For PC it is 64 % and 48 %. For a QD state it is 71 % (SC) and 87 %
  (PC) of the run at S1, and 39 % (SC) and 82 % (PC) at S2. PC's product
  costs 2.9 times SC's at S1 and 8.2 times at S2 at one root, and 2.5 and
  7.3 times at a QD state. The ratio grows with the basis, at a fixed
  active space, so it is the walks over the virtuals and not the kept
  span. At a QD state, `ket product` is 150.5 of PC's 152.3 s at S2.
  Dynamic weights cost the product nothing.
- **#4040's kept span.** This is PC's O(d³) host concern. Its `d × d`
  products have been device gemms since #4187. The host keeps only Θ's
  and Ψ's divisions by the gaps, which are O(nd · m), and their round
  trips. No scope separates them inside `product`. At CAS(4,3) Sr's d is
  n³ = 27 at both sizes, since the basis does not change it, so these
  runs cannot show it. The PC–SC difference above is bounded by walks
  that grow with the basis. A larger active space is where to read it,
  and nothing here says it matters.
- **The z terms at one root** are 29 s of S2's 42 s for SC. The
  CASSCF-side walks in them (80 walks, 11.1 s) are scoped, as are the
  explicit pass and the cross terms (2.7 s). About 14 s of the 28.8 s is
  unscoped. At a QD state the CASSCF Hessian's work is in
  `casscf_df_hessian` instead, at 22 to 24 s at S2. Of that, its
  `explicit` scope is 11.5 s and `zeta` is 7.0 s.
- **Term (ii)'s couplings** take 2.2 to 2.5 s at S2, three `h_PQ` at
  0.7 to 0.8 s each. With dynamic weights, the roots' Z-vectors add
  0.1 to 0.2 s.
- **The reference** (SCF, CASSCF and its response) is at most 3 % of
  a run (S1's SC) and about 1 % at S2.

## Where each piece is built

| Piece | Issue |
|---|---|
| This page | #3341 |
| The fixed-weight references, carried | #3342 |
| The dynamically weighted references | #3343 |
| The builders' tangent | #3344 |
| SC's second order: the fixed-multiplier product of Sijr, Srsi, Srs and Sij | #3345 |
| SC's second order: Sijrs's product | #3457 |
| SC's second order: the empty perturbers over every class, and the walk's per-direction report | #3458 |
| SC's empty perturbers on `nh3_cs_sto3g`'s symmetry-adapted coordinates: the populations and the refused pairs | #3987 |
| `adjoint_xy`, the DF second derivative at an MO adjoint | #3346 |
| The z terms at one root, I^x Z and Λᵀ T Λ, and the Z·g reference | #3347 |
| The builders' tangent over a state average, with a weight tangent | #3348 |
| SC's second order: Sir, Sr, Si and the Dyall sweep's tangent | #3349 |
| PC's fixed walk: the reverse at held multipliers, eigenbasis and base matrices | #3985 |
| PC's second order: the class solve's tangent, Sijr, Srsi, Srs, Sij | #3350 |
| The single-state parameter response and t_x, with κ_oo | #3351 |
| ζ's references, `zeta_terms.json` | #4067 |
| `zeta_terms` and ζ's skeleton share ∂²T/∂R∂R | #4069 |
| ζ's mixed share ∂²T/∂R∂λ | #4070 |
| ζ's xx share's orbital and CI blocks | #4071 |
| ζ's xx share's orbital–CI block and the whole xx share | #3352 |
| PC's second order: Sir, Sr and Si at the adjoint's floor, the kept span's rotation left out | #3353 |
| PC's second order: the kept span's rotation | #4040 |
| PC's second order: the Schur lift, on `hcn_sto3g` | #4041 |
| SC-QD's effective Hamiltonian's product, without empty tuples | #3354 |
| SC-QD's empty tuples on every ket at the ray's limit, and the partnered entry point's report | #4033 |
| SC-QD's partners: every ket's defect and the coupling defects, refused past 1e-6 | #4062 |
| SC-QD's empty tuples at two roots against a committed symmetric-point reference | #4063 |
| `adjoint_tangent`, the product's core along (ḣ, Ḃ, 0): Jᵀ Ė and J̇ᵀ Ē, the class walk's second order passed in | #3355 |
| The CI slot, u ⊥ c, on the raw functional | #3992 |
| Φ's share in closed form, X and A and their tangents | #3993 |
| `sc_hessian_product`, the sphere terms and the unit-vector refusal | #3994 |
| `sc_hessian_product`'s partners and the directions batched from the budget | #4013 |
| `sc_hessian_product`'s five parts | #4018 |
| The QD parameter response, the equal-weight θ and κ_oo at f^SA | #3356; its checks #4015 |
| PC's class product of a ket with its bras, one root its n = 1 case, always with the kept span's rotation | #4116 |
| PC-QD's effective Hamiltonian's product | #3357 |
| PC-QD's Schur lift on every model state, its overlaps and block refusal, and the thin kept ket's refusal | #4117 |
| `pc_hessian_product` and the lift's report | #3358 |
| `qd_adjoint_tangent`, the QD body: the tangent of E[W]'s adjoint at fixed weights along (ḣ, Ḃ, {ċ_r}), the pair walk's second order passed in | #3359 |
| `qd_sc_hessian_product` at fixed weights: Φ^SA's tangent, X and A, the root set's terms, the report | #4089 |
| `qd_sc_hessian_product` against the five-point difference | #4090 |
| `qd_sc_hessian_product`'s weight slot ẇ and the weight derivative's tangent | #4088 |
| The SC-QD partners' weight slot ẇ, removed: it reaches no table the walk reads | #4170, #4258 |
| τκ, κκ, the κ_oo rows, the mixing refusal, the coordinates and Σ ⟨t, product t⟩ with the partnered pairs | #3360 |
| The assembly's difference on `h2co_skew_sto3g` and `nh3_cs_sto3g`'s A′–A″ block | #4022 |
| `nh3_cs_sto3g` from the config in its coordinates: the A″ × A″ block refused through the steps | #4049; its A′ rows and A′–A″ block at the layer #4262, over E_cas's share at the point (#4267) and the SC Lagrangian at the point (#4268) |
| E_ρ's three places, and x with every pair's rotation | #3361 |
| `qd_pc_hessian_product` | #3362 |
| `[hessian]` beside `[nevpt2]`'s config: `coordinates` read and validated, the refusals at read, PC and the chain refused as not built | #4026 |
| `[hessian]` beside `[nevpt2]`, SC, one root | #3363 |
| The chain in `[hessian] coordinates`, on `hcn_sto3g` | #4027 |
| Dynamic weights: ẇ, the W′ and W″ corrections, the weight floor | #3364 |
| PC, one root, `[hessian] pc_floor`, its report | #3365 |
| PC's refusals: a class kept below 1e-10, a lift under 1e-3 bohr, a pole, each named | #4081 |
| SC's rounding report ρ_t and its refusal past 1e-7 in both SC Hessians, `h2nb_sto3g_sa2`'s state 1 | #4185 |
| Term (ii)'s closed forms and the QD gap's refusal, `hessian::eigenvector_response` | #3366 |
| Term (ii)'s step, every pair's coupling | #4038 |
| Term (ii) against displaced-geometry H_eff on `h2co_skew_ccpvdz_sa3` | #4039 |
| The table of divisions on the host, `fb_mcscf::nevpt2::divisions`: two roots and the edge refused, the rest reported | #4125 |
| The smallest kept-perturber denominator out of the QD forward walks | #4180 |
| The table through the steps: the edge root, the call after H_eff and before the Lagrangian, `gaps` in `hessian.json` | #4181 |
| SC-QD's degenerate inactive pair refused through the steps | #4182 |
| PC's degenerate inactive pair | #3367 |
| The CASSCF's `df_hessian` beside a QD state: ρ, (Z, z, Θ), ζ's shares and the root's Θ stack over every pair; `casscf_hessian_response`'s CP columns alone | #4122, #4126 |
| One SC-QD state at fixed weights through the steps | #3368 (equal weights), #4124 (any, and the example) |
| PC's 1e-4 Eh reach, the clusters and the product's floor at the cut | #3369; the store across chunks #4201 |
| One PC-QD state at fixed weights through the steps | #3370; its floor #4214, its degenerate pairs #4215, the refused blocks' set #4216, the unequal-weight case #4218 |
| A subset of `[hessian] coordinates`, fewer rows than 3 n_atom: `h2nb_sto3g_sa2`'s PC-QD states off the refused blocks and along the A1 vibrations | #4217 |
| The dynamically weighted QD Hessian through the steps: SC (#4158), PC (#3371) | #4158, #3371 |
| Open shells: a doublet's references | #4157 |
| Open shells: the doublet's Hessian through the steps | #3372 |
| "What a run measured" and the crate docs | #3373 |
| L_AB, Z·∂²g/∂R∂R, at a caller's multipliers | #3460 |
| Every pair's rotation as a parameter of the operator and the z terms | #3461, #4001, #4002 |

## Out of scope

The crossing and seam forms (the pair's sum and the seam's 2 × 2 at a QD
crossing); the frozen core; the dipole derivative and IR intensities; a
numerical Hessian method; the several-W solve (term (ii) takes one coupling
a pair); the NEVPT2 Hessian over a `[casci]`; the state-specific NEVPT2
Hessian of a state average's root; the conventional ERI; multi-GPU walks;
a mixed-spin effective Hamiltonian.
