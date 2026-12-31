# Rust rebuild: the NEVPT2 cubic force constants

This page is the design of record for `[cubic]` beside `[nevpt2]`: the
analytic third nuclear derivative of the SC- or PC-NEVPT2 energy of a
one-root DF-CASSCF, and of one QD-NEVPT2 state of a DF-SA-CASSCF, at fixed
and at dynamic weights, closed and open shells, `(3 n_atom)³` in
hartree/bohr³, and the cubic force constants in the Hessian's normal
modes. It is written before its code, as
[`casscf_cubic.md`](casscf_cubic.md) was. It builds on
[`nevpt2_hessian.md`](nevpt2_hessian.md), whose Lagrangian, parameters,
parameter responses x^A, tangents t_A, products and refusals it takes as
written, and on [`casscf_cubic.md`](casscf_cubic.md), whose connection,
jets, groups and pieces at a caller's multipliers it reuses. Nothing is
ported: `cpp-final` has no cubic. Its derivation is
[`cubic/nevpt2_cubic.tex`](cubic/nevpt2_cubic.tex) ("the notes"), cited by
label: eq. cubic is the notes' `eq:cubic`. The equations the notes mark
checked were evaluated on models before any code ("What the equations
were checked against"). The page keeps what spans the pieces: the
decisions, the equations with every factor fixed, the divisions, the
steps and what each holds, the config and the bars. Each piece's own spec
is its rustdoc page ([`design.md`](design.md), "Where a design lives").
Each rule it states has a row in [`rules/nevpt2.md`](rules/nevpt2.md),
"The NEVPT2 cubic".

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | Modules of `fb_mrpt::nevpt2` (`mrpt/gpu/src/nevpt2/`), safe Rust launching no kernel of its own; the CASSCF pieces it adds to (the DF third derivative at an MO adjoint, the cubic's z terms at a caller's multipliers, ζ's third share) modules of `fb_mcscf` | The Hessian's ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The decisions"): the same link footprint, `unsafe` status and dependents |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set, a basis past `EriManager::cubic_reach` refused | The energy's, the gradient's and the Hessian's |
| The formulation | The 2n+1 form over parameters and multipliers, eq. cubic: the Hessian's x^A and one new set of first-order multiplier responses, z^c,A in closed form (eq. zcx) and (Z, z)^A as 3 n_atom columns on the CASSCF operator (eq. zx). No second-order response is formed | The Lagrangian is stationary in both; its third derivative is the third along the first-order path ("The 2n+1 form") |
| The parametrization | The Hessian's one parametrization to third order: the connection's eq. tau3, the CI vectors' exponential (eq. ci3), B's fitted index in the symmetric-square-root gauge (eq. mu3) | A part in another parametrization leaves a third-order term unaccounted ("The one parametrization at third order") |
| E_corr + Φ's third derivative | The second tangent of the gradient's adjoint along a line, polarized over t_A ± t_B (eq. line): the polynomial parts by exact stencils over the existing reverse walks, the class multipliers (SC's finish, PC's solve, Sijrs's 1/D) by analytic second tangents | Forward over forward over reverse, as the Hessian's product is forward over reverse: no third derivative of a class written by hand |
| The multiplier-response terms | The Hessian's Z terms and Φ parts at the first-order multipliers, the orbital one turned by κ_oo (eq. koo3's λ̂^C) | λ^C·D_AB g is what the Hessian forms at its own multipliers, called at another |
| k = 3 and k = 2 | k = 3 is `adjoint_xyz` (the DF third derivative at an MO adjoint, over `EriManager::cubic`) plus `df_cubic` at the Lagrangian's relaxed density; k = 2 is `adjoint_xy` at n first-order adjoints. No new kernel | Each is a contraction the manager's passes already make, as for the Hessian ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The skeleton and its gauge") |
| A QD state | The eigenvalue's third order over H_eff (eq. qd3): the cubic of E[W] at W^P, the second-derivative couplings h^AB_PQ (eq. hab, the Hessian's term (i) at W^PQ) and the first-derivative couplings of every pair | E[W] is linear in W, so each piece is eq. cubic or the Hessian once at one W |
| Dynamic weights | The weights stay parameters under ω = w(E) with the multiplier μ (eq. dw3), μ^A in closed form (eq. muA), z^A by Woodbury on Jᵀ; W′, W″ and `dynamic_weights`' W‴ | The Hessian's ("Dynamic weights"), one order up |
| Refused | Under SC a coordinate that populates a symmetry-empty perturber; under SC and PC a degenerate inactive pair; the frozen core, `[casci]`, uniform PC-QD, and the Hessian's own refusals | The Hessian's partners and degenerate-pair terms are second-order constructions with no third-order form here ("Where there is no cubic") |
| References | Generated and committed, never recomputed in a test: directional Richardson differences of this tree's analytic NEVPT2 Hessian (`tools/emit/nevpt2_cubic_reference.py`), and a physical-point harness of per-part arrays (`mrpt/gpu/tests/common/nevpt2_cubic.rs`) | PySCF has no NEVPT2 Hessian or cubic; the analytic Hessian is held to `cpp-final`'s ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The bars"), and the policy of the derivative tests ([`testing.md`](testing.md), "Finite-difference references are generated, not recomputed") |
| The device cases | End-to-end cases slow-tier (`FREE_BREAKFAST_FAST_TESTS` returns them at once) | The push gate's 300 s is not raised ([`testing.md`](testing.md), "Slow cases") |

## The module and its edges

`fb_mrpt::nevpt2` knows nothing of a step and allocates nothing, as the
Hessian's modules do. The cubic's, each beside the Hessian piece it takes
one order up: `sc_second`, `pc_second` and `qd_second` (the class walks'
bars' second line tangent, beside `sc_hvp`, `pc_hvp` and `qd_hvp`), the
builders' second line tangent in `tangent`, `cubic_product`
(`sc_cubic_product`, `pc_cubic_product`, `qd_sc_cubic_product`,
`qd_pc_cubic_product`, beside `hessian_product`), `cubic_response` (b^A,
z^c,A, ζ^A, (Z, z)^A and μ^A) and `cubic` (`product_terms`,
`skeleton_second`, `rotation_terms`, `koo_rows`, `cas_parts`, `multiplier_z`, `phi_parts`,
`eigenvalue_third`, `dynamic_third`, `n_parts`, `accumulate`). Of `fb_mcscf`:
`adjoint_xyz` beside `adjoint_xy`, `df_cubic`'s and `cubic`'s z terms at a
caller's multipliers, `zeta_terms`' third share. `fb-steps` holds the steps
under `steps/src/steps/nevpt2/cubic/` ("Steps").

## The equations

### Conventions

The Hessian's ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Conventions")
and the CASSCF cubic's ([`casscf_cubic.md`](casscf_cubic.md),
"Conventions"): core i, j, active t, u, virtual a, b, any MO p, q; A, B, C
nuclear coordinates, n = 3 n_atom of them. I = (h, B) the MO integrals
and c the CI vector, the functional's inputs; a = (h̄, Λ) its adjoint, y
its CI part, N_I the whole. O(M, κ) = κᵀ M + M κ = [M, κ] for
antisymmetric κ, on h and each B_Q. `Σ_(AB|C)` sums over the three splits
into a pair and a single, `Σ_perm` over the six orderings. ⟨X, Y⟩ is the
Frobenius sum over every MO pair, and ∇_K f the antisymmetric matrix with
df = ⟨∇_K f, dK⟩, half the packed derivative ∂f/∂κ_pq (p > q) on each
entry; a covector over the parameters, as g and b^A are, takes the packed
convention, the gradient's A's.

### The 2n+1 form

The gradient's Lagrangian ([`nevpt2_hessian.md`](nevpt2_hessian.md),
"The 2n+1 form") over x = (κ_nr, c, κ_oo), λ = (Z, z, z^c) and
g = (g_orb, g_ci, f_oo):

```text
L = E_cas + (Z, z)·(g_orb, g_ci) + N,   N = E_corr + Φ,   Φ = ⟨z^c, f⟩
```

linear in λ, L_x = 0 and g = 0 at the solution. The third derivative of
L(R, y(R)), y = (x, λ), loses every y″ term to L_y = 0 along the
solution, so it is the third derivative along the first-order path, and
since λ is linear there (**eq. cubic**, checked):

```text
E_ABC = D_ABC L |_λ  +  Σ_(AB|C) λ^C · D_AB g
```

D the derivative along (R, x + x^A R_A) at the gradient's own
multipliers, D_AB g = g_AB + g_Ax x^B + g_Bx x^A + g_xx(x^A, x^B). The
parameter responses x^A are the Hessian's, g_x x^A = −g_A. The multiplier
responses solve the derivative of L_x = 0 (**eq. bx**):

```text
g_xᵀ λ^A = −b^A,    b^A = D_A L_x |_λ = L_xA + L_xx x^A
```

b^A·x^B = L_Ax x^B + x^Aᵀ L_xx x^B is the Hessian with x^B's slot open,
so b^A's shares are the covectors of the Hessian's parts
([`nevpt2_hessian.md`](nevpt2_hessian.md), "The single-state assembly"):
E_cas's E_xλ before it is contracted (G^A + 𝒜 λ^A), the Z terms' L_Ax and
L_xx (A^A Z + 𝒯(Z, λ^A, ·)), the product's tangents of N's orbital and CI
gradients along t_A, τκ's and κκ's x^B rows, and the κ_oo rows'.

**Z's share is taken in the own frame**, L_x's rows along C′ e^δ and
e^𝒦 c′ at the moved point, in two parts (`cubic_response::z_share`). The
joint part is the derivative over one exponential, I^A λ + 𝒯(·, x^A, λ).
The frame part is what the own frame adds, for a parameter row δ

```text
⟨Ĝ_Z, [M_A, δ]⟩ + E″_cas(δ, [M_A, K(Z)]),    M_A = κ_oo^A + ½ κ_nr^A
```

Ĝ_Z = E″_cas(λ, ·) as an antisymmetric matrix, both terms on the orbital
rows; on the CI rows the first is the moving projector's −(c^A·ĝ_c) c,
ĝ_c the same product's CI rows. Both parts' κ_oo rows are zero.

**The order of the solve.** g_x is block lower triangular over
(κ_nr, c | κ_oo): the CASSCF gradient is covariant under an inactive
rotation and zero at the point, and f_oo's κ_oo block is the diagonal
2 (ε_p − ε_q). The transpose is upper triangular, so κ_oo's rows come
first, in closed form (**eq. zcx**, checked):

```text
z^c,A_pq = z^c,A_qp = −b^A_pq / (2 (ε_p − ε_q))
         = −b^A,corr_pq / (2 (ε_p − ε_q)) − z^c_pq (ε̇^A_p − ε̇^A_q) / (ε_p − ε_q)
```

b^A,corr the κ_oo entries less Φ's own share 2 z^c_pq (ε̇^A_p − ε̇^A_q),
ε̇^A f's diagonal's first-order change: the gradient's closed form
([`nevpt2_gradient.md`](nevpt2_gradient.md), "The inactive multipliers
z^c") differentiated, since along the path f's inactive blocks stay
diagonal. Then the CASSCF block (**eq. zx**), 3 n_atom columns on the
operator the Hessian's CP solve inverts:

```text
A_casᵀ (Z, z)^A = −(b^A_cas + f_xᵀ z^c,A)
```

f_xᵀ z^c,A the (κ_nr, c) gradient of Φ at z = z^c,A, from Φ's adjoint,
linear in z. **The multiplier term** λ^C·D_AB g is the Hessian's Z terms
at (Z, z)^C, with no E_cas term and no right-hand side, plus Φ's Hessian
parts at z^c,C, ⟨z^c,C, D_AB f⟩.

### The one parametrization at third order

Every part is a derivative of its term of L along one path to third
order. **The orbitals** C(R) exp(K), K = κ_nr + κ_oo, the connection to
third order ([`casscf_cubic.md`](casscf_cubic.md), "The energy and the
master formula", eq. tau3). **B's fitted index** along
(L⁻¹ M(R) L⁻ᵀ)^−½, m^x = L⁻¹ M^x L⁻ᵀ (**eq. mu3**):

```text
μ^A = −½ m^A     μ^AB = −½ m^AB + ⅜ {m^A, m^B}
μ^ABC = −½ m^ABC + ⅜ Σ_(AB|C) {m^AB, m^C} − 5/16 Σ_perm m^A m^B m^C
```

the symmetric square root, whose first order is `transform_derivative`'s
W^x. Another gauge with the same first two orders adds ⟨G, 𝒜^ABC⟩,
𝒜 antisymmetric and G_QP = Σ Λ_Q,pq B_P,pq, which E_corr never sees and
Φ's adjoint does. **The CI vectors** c_r(K) = e^𝒦 c_r over the root set's
generator ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The one
parametrization"), linear along the path (**eq. ci3**):

```text
c_r^A = 𝒦^A c_r     c_r^AB = ½ {𝒦^A, 𝒦^B} c_r     c_r^ABC = ⅙ Σ_perm 𝒦^A 𝒦^B 𝒦^C c_r
```

at one root −(u_A·u_B) c and −⅓ Σ_(AB|C) (u_A·u_B) u_C, the sphere's.
**The inputs' derivatives** along I ∘ e^K (**eq. tx3**), I^A, I^AB, I^ABC
the MO integrals' with the connection and the gauge folded in:

```text
t_A   = I^A + O(I, κ^A)
t_AB  = I^AB + O(I^A, κ^B) + O(I^B, κ^A) + ½ [O(O(I, κ^A), κ^B) + O(O(I, κ^B), κ^A)]
t_ABC = I^ABC + Σ_(AB|C) O(I^AB, κ^C) + ½ Σ_(BC|A) [O(O(I^A, κ^B), κ^C) + O(O(I^A, κ^C), κ^B)]
        + ⅙ Σ_perm O(O(O(I, κ^A), κ^B), κ^C)
```

κ the total, κ_nr + κ_oo, the CI parts eq. ci3's.

### The correlation energy's third derivative

By Faà di Bruno along the path (**eq. nabc**):

```text
D_ABC N = ⟨N_I, t_ABC⟩ + Σ_(AB|C) ⟨t_AB, 𝔞^C⟩ + N‴(t_A, t_B, t_C)
```

𝔞^C = N″ t_C the product's tangent of the adjoint along t_C, the
first-order adjoint, and N‴ the third derivative along straight lines of
the inputs, a symmetric trilinear form: of the Rayleigh-normalized
functional N(c/|c|) at one root, of E[W]'s raw CI vectors at a state
average. By the order of the integrals' derivative:

- **k = 3**, the skeleton ⟨N_I, I^ABC⟩: `adjoint_xyz` at N's adjoint, the
  DF third derivative at an MO adjoint along the one parametrization, the
  fit's own 2n + 1 ([`casscf_cubic.md`](casscf_cubic.md), "The fit").
- **k = 2**, `Σ_(AB|C) ⟨I^AB, 𝔞^C + κ^C a − a κ^C⟩`: the Hessian's skeleton
  at n first-order adjoints, the one-index term carrying
  ⟨N_I, O(I^AB, κ^C)⟩, since ⟨a, O(M, κ)⟩ = ⟨κ a − a κ, M⟩.
- **The rotation terms** (**eq. rot3**), t's parts with κ and no second-
  or third-derivative integral, and the CI jets:

```text
R_ABC = ⟨N_I, ½ Σ_(BC|A) [O(O(I^A, κ^B), κ^C) + O(O(I^A, κ^C), κ^B)] + ⅙ Σ_perm O³(I; κ^A, κ^B, κ^C)⟩
      + Σ_(AB|C) (τκ_AB + κκ_AB)[𝔞^C]
      + Σ_r (⟨y_r, c_r^ABC⟩ + Σ_(AB|C) ⟨c_r^AB, ẏ_r^C⟩)
```

  τκ and κκ the Hessian's cross terms ([`nevpt2_hessian.md`](nevpt2_hessian.md),
  "The rotation cross terms and the κ_oo rows") at the adjoint 𝔞^C, each
  an n_mo² Gram matrix, ẏ^C the adjoint's CI part along t_C. At one root
  the CI line closes to `⅔ Σ_(AB|C) (u_A·u_B) (F_c·u_C)`, F_c the
  normalized functional's CI gradient: the geodesic less the normalized
  straight line, ⅓ s³ |u|² u.
- **N‴(t_A, t_B, t_C)**, the product's polarization (eq. line).

### The second line tangent

The adjoint is ∇N = Jᵀ Ē, Ē the class walk's bars on the builders'
outputs and J their Jacobian ([`nevpt2_hessian.md`](nevpt2_hessian.md),
"The Hessian-vector product"). Along a line I + s d (**eq. line**):

```text
g″(d) = J̈ᵀ Ē + 2 J̇ᵀ Ė + Jᵀ Ë          N‴(u, v, ·) = ¼ [g″(u + v) − g″(u − v)]
```

so N‴ over every triple is the product along the n lines t_A and the
n (n − 1) lines t_A ± t_B, each paired with every t_C by three dots
(Λ̈'s, h̄'s and ÿ's against Ḃ_C, ḣ_C and ċ_C), as the Hessian's `hvp`
pairs.

- **One stencil takes all three.** They are the second derivative at 0
  of one function, `g(t) = J(I + t d)ᵀ (Ē + t Ė + ½ t² Ë)`: the class
  adjoint's reverse pass at the shifted inputs, seeded with the bars'
  Taylor line in the walk's place. At fixed bars J is of degree at most
  four along the line, so g is of degree six, and the even stencil
  `Σ_k w_k [g(kt) + g(−kt) − 2 g(0)] / (kt)²` over k = 1, 2, 3 with
  w = (3/2, −3/5, 1/10), exact through degree seven, is g″(0) with no
  truncation: seven reverse passes a line, the centre's at Ē, where a
  stencil a term would take fourteen. The step is chosen for rounding
  alone, the power of two nearest an eighth of the smallest ‖x‖ / ‖ẋ‖
  over the line's inputs.
- **Ė** is the Hessian's walk at second order along the builders' first
  tangent, and **Ë** the bars' second tangent along their first and
  second, the class multipliers differentiated twice analytically. SC's finish to third
  order in its (N, d) form with no removable 1/N (`nevpt2.tex`
  eq. `finish`); PC's class solve M x = b at the fixed kept span,
  ẍ = M⁺ (b̈ − M̈ x − 2 Ṁ ẋ) through the base factors, plus the kept span's
  rotation at second order by the Daleckii–Krein second divided
  differences, always taken; Sijrs's denominators along ε,
  (1/D)″ = 2 Ḋ² / D³ − D̈ / D², through the reverse's own permutes, gemms
  and `divide_t1`, and along B at fixed ε by the stencil.

Φ's adjoint at fixed z^c is a cubic along a line of (B, c), so its second
tangent is the same even stencil, exact. The builders' second tangent is
analytic, each term the builder's einsum with two operands at their
tangents, `rdm3`'s by the bra/ket builds at (ċ, ċ).

### The κ_oo rows at third order

The CASSCF cubic's pieces differentiate Ψ = E_cas + (Z, z)·g along
(κ_nr, c) alone; the rows are what κ_oo adds. With P = κ_nr and Q = κ_oo
along a line, e^{P+Q} = e^{P̃} e^Q by BCH (**eq. bch**),

```text
P̃ = P − ½ [P, Q] − 1/12 [P, [P, Q]] − ⅙ [Q, [P, Q]] + O(4)
```

and E_cas(C U) = E_cas(C), G(C U) = Uᵀ G(C) U at U = e^Q, so Ψ along
P + Q is Ψ along P̃ with the orbital multiplier turned to e^Q Z e^{−Q}.
Expanded to third order, the constraint zero at the point and stationary
along the CP path, and the constraint's second derivative along the whole
path the one along κ_nr less ∂g [P, Q], the turned multiplier joins the
multiplier term (**eq. koo3**, checked):

```text
Ψ_ABC + Σ_(AB|C) λ^C·D_AB g = Ψ^nr_ABC + Σ_(AB|C) λ̂^C·D^nr_AB g
    − 1/12 Σ_perm ⟨G, [κ_nr^A, [κ_nr^B, κ_oo^C]]⟩ − ⅙ Σ_perm ⟨G, [κ_oo^A, [κ_nr^B, κ_oo^C]]⟩
    − ½ Σ_perm ⟨Ψ̇^A + Γ̂^A, [κ_nr^B, κ_oo^C]⟩
λ̂^C = (Z^C + [κ_oo^C, Z], z^C)
```

nr the derivatives along (κ_nr, c) alone; Z the antisymmetric matrix the
packed multiplier fills; **G** = ∇_K Ψ at the point over every block;
**Ψ̇^A** the tangent of ∇_K Ψ, over the global K, along (A, κ_nr^A,
c^A) on the nonredundant block (G^A + 𝒜 λ^A + A^A Z + 𝒯(Z, λ^A, ·), in
that frame and with no κ_oo, eq. wsh); **Γ̂^A** = ∇_K(λ̂^A·g) there,
the CASSCF operator's orbital rows at λ̂^A: at (Z, z)^A eq. zx's
right-hand side with its sign changed, at [κ_oo^A, Z] one product of
the operator. By the Lagrangian's
stationarity G = −½ (X_N − X_Nᵀ) on the nonredundant and inactive blocks,
and on the active block too, since N and E_cas are invariant under an
active rotation the CI vectors undo and L_c = 0. So the rows are host
gemms on n_mo² matrices from X_N, κ_nr^A, κ_oo^A, b^A's shares and the
operator's rows, and the multiplier term runs at λ̂^C. To second order
eq. koo3 is the Hessian's rows. **At a state average** it holds
over Ψ = E_ρ + T + (Z, {z_r}, Θ)·g_SA, T invariant and the equal pairs'
multiplier ζ unturned (their constraint ⟨c_s|H|c_r⟩ is invariant);
Γ̂^A gains ζ^A's ∇_K T.

**W^A from b^A's shares.** b^A's E_cas and Z shares are the tangent of
the own-frame ∇_K Ψ along the whole x^A, κ_oo^A with κ_nr^A. To first
order e^{s (P + Q)} = e^{s P} e^{s Q}, and by the covariance the own
frame's gradient there is e^{−sQ} ∇Ψ(e^{sP}; e^{sQ} Z e^{−sQ}) e^{sQ}:
the shares carry −[κ_oo^A, G] and the operator at ([κ_oo^A, Z], 0). The
global gradient is J(K)ᵀ the own frame's, J(K) = 1 − ½ ad_K + …, which
adds ½ [κ_nr^A, G]. So, as ∇_K matrices on the nonredundant block
(**eq. wsh**, checked):

```text
Ψ̇^A = b^A_cas + b^A_Z + [M_A, G] − A_cas ([κ_oo^A, Z], 0)
W^A  = Ψ̇^A + Γ̂^A = b^A_cas + b^A_Z + [M_A, G] + A_cas (Z, z)^A,    M_A = κ_oo^A + ½ κ_nr^A
```

The operator at [κ_oo^A, Z] cancels between Ψ̇^A and Γ̂^A, and M_A is
eq. bx's frame product's. `third_<sc|pc>`'s path is the straight line
C(R) e^{s (κ_nr + κ_oo)} eq. koo3 assumes (`Point::inputs_at`, with no
re-solve and no canonicalization), so the terms eq. wsh adds are the
whole difference. Measured at the one-root point, the whole sum
(`cas_parts::rows` by eq. wsh) is within 6.6e-5 of the fixtures under
SC and 3.1e-5 under PC. Taking b^A's shares for Ψ̇^A, with Γ̂^A at λ̂^A,
misses under SC by 0.17 to 0.26, 0.84 to 1.47 of the bars. The terms
with κ_oo twice are largest there, from SC's 1/gap κ_oo.

**Ψ^nr is in the own frame**, the one whose covariance G(C U) = Uᵀ G(C) U
eq. koo3 is derived with, while the CASSCF cubic's parts are in the
global form, z·∇_λ E at e^K (eq. frame, checked):

```text
Ψ^nr_own,ABC − Ψ^nr_glob,ABC = ½ Σ_(BC|A) λ_M^A·D^nr_BC g
λ_M^A = (pack [κ_nr^A, Z], X̂_aa c₀),   X̂ c = Σ_tu X_tu E_tu c
```

X_aa the commutator's active block. Since Z·g_glob = ½ ⟨J(K) K(Z), G⟩
and J(K) = 1 − ½ ad_K + ⅙ ad_K² − …, the difference is ¼ ⟨[K, Z], G⟩ less
the ⅙ term, along κ_nr alone. The ⅙ term's third derivative,
⟨[κ^A, [κ^B, Z]], D_C G⟩, is zero: G = 0 and D_C G = 0 in every block
along the CP path. So is the commutator's inactive block's, since E_cas is
invariant under an inactive rotation and G is zero there identically. Its
active block is a CI multiplier, an active rotation being the CI
transformation, ∂_X E(C e^X) = g_ci·(X̂ c). At second order the difference
is zero (D g = 0), so the Hessian's Z terms and `multiplier_z` are
frame-free. The ½ and its sign are measured: `multiplier_z` at ½ λ_M is
`third_nr_own` less `third_nr` within 1.1e-7 of terms up to 0.37.

**At a state average λ_M^C has CI-chart rows too.** The Z terms are in
the global chart on the CI side as well, d/dε E_SA(e^{x + ελ}), while b^A,
and so λ^C, is taken over the Rayleigh rows at z_r held, Σ_r 2 w_r
z_r·(H − E_r) c_r + Σ_{r<s} 2 (w_r − w_s) Θ_sr ⟨c_s|H|c_r⟩. The two agree
at the point, and to first order along x^C the second is the first at
λ + M^C λ, M^C λ half the commutator of x^C and λ plus the held z_r's part
along the moved roots. Its orbital commutator is λ_M^C, X̂ c_r's part
along c_s on the pair's row. Its CI half is added to λ̃^C whole:

```text
root r's CI rows:  −½ Σ_s Θ^C_sr z_s + ½ Σ_s ξ^C_s Θ_sr
pair r < s:        ½ (w_r + w_s)/(w_r − w_s) (ξ^C_s·z_r + ξ^C_r·z_s) + ½ [Θ^C, Θ]_sr
```

Each is zero at one root (`cas_parts::chart_multipliers`). **An equal
pair** has no row and no Θ, but the CP columns turn it, so Θ^C is every
pair's. The held z_r's part along its moved roots is a ζ constraint, and
the multiplier term takes ζ^C shifted by (`cas_parts::zeta_shifts`)

```text
2 (w_r ξ^C_s·z_r + w_s ξ^C_r·z_s)
```

the limit of 2 (w_r − w_s) times the pair's row; W^A takes ζ^C alone. The
Z terms take the equal pairs' θ^x too, at k = 2, 1 and 0: E_SA is
invariant under θ, but in the global chart θ^x and z_r do not commute, and
½ [θ^x, z] is a CI generator past the roots. Where some pairs are equal
and some rotate, both hold, each at its own pairs; a dense model checks
that case, no device test.

### One root, assembled

```text
E_ABC = e3 (E_cas's and Z's k = 3, df_cubic at the Lagrangian's relaxed density)
      + skeleton (⟨N_I, I^ABC⟩)
      + cas (E_cas's state-specific k = 2, 1, 0 at the CP columns)
      + z_terms (Z's k = 2, 1, 0 at the Lagrangian's Z)
      + skeleton_second (k = 2 of N) + product (N‴) + rotation (eq. rot3) + koo_rows (eq. koo3)
      + multiplier_z (Σ_(AB|C) λ̂^C·D^nr_AB g_cas) + multiplier_zc (Σ_(AB|C) ⟨z^c,C, D_AB f⟩)
```

each `(3 n_atom)³`, named as `cubic.json`'s `terms` names them; E_cas's
and Z's groups are the CASSCF cubic's ([`casscf_cubic.md`](casscf_cubic.md),
"A state average's root"), Z's at a caller's multipliers at one root of
weight 1 (`cas_parts`). Both are in that form, z·∇_λ E at e^K, not in
the moved orbitals' own frame: since e^{K + tZ} = e^K e^{t J(K) Z},
J(K) Z = Σ_k (−1)^k ad_K^k Z / (k + 1)!, the own frame's Z·g is the
global form's at the multiplier turned by J(K), as the harness's
`third_nr` takes it. The sum is symmetrized, its asymmetry and its sum
over the atoms on each index reported.

The body, `one_root`, hands the caller's coordinate stacks to every
part, so under SC no coordinate may populate a symmetry-empty perturber
("Where there is no cubic"); the parts' integral indices are the
nuclear Cartesians, so at a Cs point the total is the in-plane cubic
once projected on every index. b^A's E_cas and Z shares are an input,
the step's from `cubic_response::z_share`, and k = 3 (`e3`, `skeleton`)
is the skeleton step's.

### A QD state

H_eff(R) is symmetric, H_eff R_P = E_P R_P ([`nevpt2_hessian.md`](nevpt2_hessian.md),
"The QD Hessian"). With h^A_PQ = R_Pᵀ H_eff^A R_Q every pair's
first-derivative coupling, the diagonal h^A_PP state P's gradient,
h^AB_PQ the second, and Δ_Q = E_P − E_Q (**eq. qd3**, checked):

```text
E_P^ABC = R_Pᵀ H_eff^ABC R_P + Σ_(AB|C) Σ_{Q≠P} 2 h^AB_PQ h^C_QP / Δ_Q
        + Σ_perm [ Σ_{Q,Q′≠P} h^A_PQ h^B_QQ′ h^C_Q′P / (Δ_Q Δ_Q′) − h^A_PP Σ_{Q≠P} h^B_PQ h^C_QP / Δ_Q² ]
```

the CASSCF cubic's eq. elim over the QD states. E[W] = tr(W H_eff) is
linear in W, so **term (i)**, R_Pᵀ H_eff^ABC R_P, is eq. cubic at L[W^P],
W^P = R_P R_Pᵀ, and (**eq. hab**)

```text
h^AB_PQ = D_AB E[W^PQ],    W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ)
```

the Hessian's term (i) at the trace-0 W^PQ, its multipliers the coupling's
([`nevpt2_gradient.md`](nevpt2_gradient.md), "The coupling"): n − 1
Hessians beside the state's, one pair at a time, ρ = diag W^PQ of both
signs taken as Σ_s ρ_s of one-hot pieces. Eq. qd3 reads every pair's
h^A_QQ′, Q, Q′ ≠ P included, and every diagonal.

**Term (i)'s Lagrangian** is the Hessian's,
L = E_ρ + (Z, {z_r}, Θ)·g_SA + Σ ζ_sr ⟨c_s|H|c_r⟩ + E^corr[W] + Φ^SA,
x = (κ_nr, {ξ_r}, Θ; θ; κ_oo), θ the equal-weight rotations. g_x is block
lower triangular, θ's block the diagonal E_s − E_r, so the transposed
solve takes z^c,A at f^SA (eq. zcx at ε = diag f^SA), then (**eq. zetax**)

```text
ζ^A_sr = −b^A_θsr / (E_s − E_r)
```

then (Z, {z_r}, Θ)^A on the state average's operator, ζ^A's and z^c,A's
gradients in its right-hand side. E_ρ takes E_cas's place and is not
stationary, so its share is its whole third path derivative at ρ with
every pair's rotation a parameter, as `casscf_cubic_roots` takes each
root's D_xyz E_s, summed at ρ; ζ's term T is its full third path
derivative too, plus its Hessian shares at ζ^C in the multiplier term.
The skeleton step's k = 3 at the relaxed density leaves eq. exyz's moved
term Σ_(xy|z) 2⟨F[I^(xy)], τ^z⟩ of each: E_ρ's counts with its k = 2, and
T's with `zeta_third`.
The product is the QD product at W^P along each t, the root set's
exponential to third order (eq. ci3) on the host. One state's cubic is one
call of the body, `qd_body`, at W^P, its two sides in one layout as
`one_root`'s: x^A does not depend on W, so one CP solve serves every W.
`qd_response` runs the pieces in order at one W, from the Hessian's kept
tangents to the body's parts, as `response` does for one root.

### Dynamic weights

With `[casscf] dynamic_weights_beta` the weights are parameters under
ω = w(E(x_cas, R)) with the multiplier μ, as the Hessian takes them
([`nevpt2_hessian.md`](nevpt2_hessian.md), "Dynamic weights"):
L = Ẽ(x, R, ω) + z·Σ_r ω_r g_r + μ·(ω − w(E)), Ẽ = E[W] + Φ^SA,
μ_r = −(p_r + a_r) = −b_r, a_r = z·g_r. Eq. cubic holds over (x, ω);
along the first-order path ω is linear, ω^A = ẇ^A = W′ D_A E (**eq. dw3**,
checked):

```text
E_ABC = D_ABC Ẽ + Σ_r [ w_r D_ABC a_r + Σ_(AB|C) ẇ^C_r D_AB a_r ]
      + Σ_r b_r [ Σ_s W′_rs D_ABC E_s + Σ_(AB|C) Σ_st W″_rst D_AB E_s D_C E_t + Σ_stu W‴_rstu D_A E_s D_B E_t D_C E_u ]
      + Σ_(AB|C) [ Σ_r (w_r z^C·D_AB g_r + ẇ^A_r z^C·D_B g_r + ẇ^B_r z^C·D_A g_r) + ⟨z^c,C, D_AB f^SA⟩
                   − Σ_r μ^C_r (Σ_s W′_rs D_AB E_s + Σ_st W″_rst D_A E_s D_B E_t) ]
```

D_ABC Ẽ with the weight slot ẇ in every direction (the product's p̈, the
second line tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩, answers it):
`qd_body::functional` takes ẇ beside its tangents, the first-order
adjoints taken along it, so its parts are D_ABC Ẽ past k = 3 and the last
line's Σ_(AB|C) ⟨z^c,C, D_AB f^SA⟩, whose slot terms are
ẇ^A·ṗ^Φ,B + ẇ^B·ṗ^Φ,A at z^c,C, ṗ^Φ at fixed weights. With no slot it is
the fixed-weight side. The W′ term of the second line,
`Σ_s (q_s + u_s) D_ABC E_s`, joins E_ρ's places at the mix
v = ρ + q + u. Every pair rotates and ζ is zero. The ω rows of
the transposed solve give μ^A in closed form (**eq. muA**, checked):

```text
μ^A_r = −(ṗ^A_r + z·D_A g_r + z^A·g_r + p^Φ_r[z^c,A])
```

ṗ^A the product's weight row along t_A and p^Φ[z] Φ^SA's weight
derivative at z; substituted into the CASSCF rows it leaves
`Jᵀ z^A = −(b^A_x + f_xᵀ z^c,A + G W′ᵀ (ṗ^A + z·D_A g + p^Φ[z^c,A]))`,
Jᵀ = A + G W′ᵀ Gᵀ, by the gradient's Woodbury step from z₀^A = −A⁻¹ (·)
and the per-root Y_r. `dynamic_third` takes the rank-`nroots` products
(the ẇ cross terms, W″ and W‴, μ^C's), each from per-root scalars:
D_A E_s, D_AB E_s, a_r's first and second path derivatives, ẇ and μ^A.
With W′ = W″ = W‴ = 0 it is the fixed-weight cubic at the converged
weights.

**The body** (`qd_dynamic::body`) is `qd_body`'s one layout and sum at
dynamic weights: the functional side with ẇ, then the CASSCF side below.
Its caller takes ẇ from `qd_dynamic::Rates::slot` for the Hessian product
of the first-order adjoints too. Two converged weights that agree are
refused before either side runs.

**The pieces in one plan** are `qd_response`'s, as at fixed weights, with
`qd_response::Dynamic`'s scalars beside: μ^A and the Woodbury step in the
transposed solve, `qd_dynamic::body` in `qd_body`'s place, and in b^A's
x rows the weights' share (`qd_weight_share`)
Σ_s (ρ_s + q_s) D_A g_s + Σ_s q̇^A_s g_s + Σ_r ẇ^A_r ∂_x(z·g_r),
q = W′ᵀ b, its CI rows off every root, ½ [K(Z), G_r] on its orbital rows
and none on κ_oo's: Z's share takes D_A g_SA = 0, at fixed ω
−Σ_r ẇ^A_r g_r. The parts keep the ẇ products with D g_r apart
(`dynamic_cross`) from eq. dw3's rank-`nroots` ones (`dynamic_third`).

**The body's CASSCF side** (`qd_dynamic::casscf`) takes every scalar
along κ_nr in the global frame, as `casscf_cubic_roots` gives them beside
a QD `[nevpt2]`, unconverted: D_AB E_s, and D_AB a_r over Y = [Λ, 0] at
the Lagrangian's z, its Θ included. Eqs. koo3, wsh and frame hold of the
whole constraint g = Σ_r ω_r g_r, ω riding: D_A g = 0, while
Σ_r w_r D_A g_r = −Σ_r ẇ^A_r g_r is not. So they are applied once, to all
of the side: G and W^A are the whole side's, W^A with b^A's weights'
share and −G W′ᵀ μ^A, and the ẇ cross terms take the turned multiplier
λ̃^C, not λ^C. The frame's and the chart's rows of λ̃^C are those at the
converged weights: the CI and pair rows are zero to first order along the
CP columns root by root, so ω's motion in them is of the next order.
D_B g_r in the cross terms is `rho_share`'s own-frame row at ρ = e_r with
[κ_oo^B + ½ κ_nr^B, G_r] on its orbital rows; its CI rows take no turn,
(H − E_r) c_r being zero, and D_B ⟨c_s|H|c_r⟩ is zero along the CP
columns.

**k = 3 is `df_cubic`'s at the mix v**, linear in W′; W″ and W‴ are
`dynamic_third`'s alone. The harness's k = 3 row of the relaxed
functional holds μ·(ω − w(E)) whole, and so W″ and W‴ over E's skeleton
derivatives, in the third difference and in the moved term it takes out
alike: it is no k = 3 for this side.

### The divisions

Each small quantity of the Hessian's table
([`nevpt2_hessian.md`](nevpt2_hessian.md), "The QD Hessian") enters at one
more power:

| Small quantity | Hessian | Cubic | Refused |
|---|---|---|---|
| The QD gap E_P − E_Q | 1/gap | 1/gap² (eq. qd3) | under **1e-8 Eh**, and a mixing rate φ = \|h^A_PQ\| / \|E_P − E_Q\| above **0.5 per bohr**, `Numerical` naming both states and the coordinate |
| Two CASSCF roots E_r − E_s | 1/gap² | 1/gap³ (θ^A, ζ^A) | under 1e-8 Eh; \|θ^A_sr\| above **1 per bohr**, the Hessian's 10 one power down, naming the pair and the coordinate, which refuses ζ^A's division too |
| The ensemble's edge | 1/gap² | 1/gap³ | under 1e-8 Eh, as the Hessian's |
| An inactive gap ε_p − ε_q | 1/gap² | 1/gap³ (κ_oo^A thrice, z^c,A) | "A degenerate inactive pair" below; SC's mixing step as the Hessian's |
| A perturber denominator d_t | 1/d³ | 1/d⁴ | not refused: the smallest \|Δ_t + H_t/N_t\| reported |
| A PC metric eigenvalue near the cut | not C² | not C³ | PC's lift, as the Hessian's |
| A symmetry-empty perturber | not bilinear | not trilinear | under SC, the coordinate ("Where there is no cubic") |

Each is checked after H_eff and before the Lagrangian, any CP solve and
any other step past the CASSCF where it is known there (the gaps), and
where it is first formed otherwise (the rates): φ by
`nevpt2_eigenvector_response` over its couplings, before any CP column, and
every pair's θ^A by `nevpt2_hessian_response` once its columns are solved,
before any product. Every bound and the largest rates φ, χ = max \|h^AB_PQ\| / \|E_P − E_Q\|, θ^A, ζ^A and z^c,A
are reported. **The pair bound** is the CASSCF cubic's
([`casscf_cubic.md`](casscf_cubic.md), "The pair bound") over the QD
states: with m states, an error δh in a coupling and δE in a gap,

```text
|δE_qd3| ≤ 6 m (m − 1) (3 φ² δh + 2 φ³ δE) + 6 (m − 1) (φ δh^AB + χ (δh + φ δE))
```

at m = 3, δh = 1e-9 and δE = 1e-10 about 5e-8 at φ = 0.5 per bohr, under
device bars of 1e-7, and 1.4e-7 at 1 per bohr, past them.

### The residuals

The first-order equations solved to residuals ρ_g^A (the CP columns) and
ρ_λ^A (eq. zx) move the cubic at first order:

```text
δE_ABC = −Σ_(BC|A) (ρ_g^A·λ^BC + ρ_λ^A·x^BC) + O(ρ²)
```

x^BC and λ^BC the second-order responses, never formed, each A_cas⁻¹ of a
right-hand side of the Hessian's scale. **The converged point's residuals
enter one order higher.** The CASSCF stops at an orbital gradient g, not
zero, and the CP columns are exact at the point it stops at, so the
energy the cubic is the third derivative of is the one on the path that
keeps the constraint at g, E + λ·g, λ = (Z, z); the Z-vector's own
residual ρ_z stands likewise against x:

```text
δE_ABC = λ^ABC·g − ρ_z·x^ABC + O(g²)
```

x^ABC and λ^ABC the third-order responses, each A_cas⁻¹ of a right-hand
side of the cubic's scale. So the estimate (not a proven bound) is the
CASSCF cubic's ([`casscf_cubic.md`](casscf_cubic.md), "The residuals")
plus the point's share:

```text
S = ‖A⁻¹‖ (2 + ‖(Z, z)‖) [ 3 (τ + ‖g‖) max|H| + (‖ρ_z‖ + ‖g‖) max|E_ABC| ]
```

τ the largest residual of the solves, max|H| the run's NEVPT2 Hessian's
largest element. At dynamic weights ω = w(E) is a constraint too, and the CASSCF
stops with the held weights up to 1e-8 off the energies' own
([`casscf.md`](casscf.md), "Dynamic weights"), whatever its
`conv_tol_grad`. That residual, δ_r = w_r(E) − w_r, stands against
−μ_r = a_r + p_r:

```text
δE_ABC = Σ_r δ_r D_ABC (z·g_r + p_r)
```

The first part is a gradient's, so ‖g‖ in S is `‖g‖ + ‖Σ_r δ_r g_r‖`, as
in the CASSCF cubic. S leaves out p_r's part, and that δ_r is constant on
the path and g_r is not, so z^AB meets Σ_r δ_r D_C g_r too: at a least
weight of 6.4e-4 S is 3 % short of the difference
([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md), "The converged
point's share"). ‖A⁻¹‖ is the larger of the CASSCF cubic's worked 20 and
1/ρ, ρ the probe column's Rayleigh quotient on H̃ (`fb_mcscf::zvector`,
"The block solve"): A⁻¹'s orbital block is H̃⁻¹, so 1/ρ is under ‖A⁻¹‖, and
where it passes 20 the worked value is short. At skew H₃⁺ under a least
weight of 6.4e-4 it is 40.7, and the point's share is most of S
([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md), "The converged
point's share"). The closed forms (eqs. zcx and zetax, μ^A)
carry no residual; at a QD state the couplings' error reaches eq. qd3 by
the pair bound. Hence the ceiling: the cubic's steps request 1e-10 on
`[casscf] response_tolerance` ([`step.md`](step.md), "Demands and
requests"), a set value kept, and the device cases run `[casscf]
conv_tol_grad` at 1e-9. No step requests a `conv_tol_grad`: S is what
says a loose one shows.

## Where there is no cubic

Each refusal is `Numerical` unless said otherwise, names what it found and
returns no cubic. **The Hessian's refusals stand**
([`nevpt2_hessian.md`](nevpt2_hessian.md), "Where there is no Hessian"),
on every model state a QD state's couplings read: SC's conditioning
(ρ_t past 1e-7) and mixing step (t_mix under 1e-3 bohr), PC's kept floor
(1e-10) and Schur lift (t* under 1e-3 bohr along each t_A's CI part u, a
chunk's blocks refused outright since the cubic takes no partners; a
product line's own lift guards that line's stencil alone), a pole, the divisions'
table, and the CP solve's own. At dynamic weights each is taken at the
converged ones, whose response the t_A are.

**A symmetry-empty perturber under SC.** The Hessian takes an SC
perturber empty by symmetry at the ray's limit and pairs the coordinates
that populate it; its energy there is homogeneous of degree two and has no
third derivative of this form. So **under SC a coordinate whose
population of an empty perturber exceeds the Hessian's 1e-10 of the
largest population scale is refused**, before any product line, every
such coordinate named: at a symmetric geometry with an SC perturber empty
by symmetry, use PC. A perturber empty by spin is never populated and is
not refused. PC has no empty perturbers.

**A degenerate inactive pair.** The Hessian's PC terms at a degenerate
pair ([`nevpt2_hessian.md`](nevpt2_hessian.md), "A degenerate inactive
pair") are its Taylor terms to second order; the cubic's are not built. A
core or virtual pair under PC's reach, **1e-4 Eh**, is refused under PC,
`Unsupported`, and under SC's floor, **1e-6 Eh**, under SC, each naming
the pair, the gap and the coordinate, unless every coordinate's f^(A)_pq
and b^A_pq is at or under **1e-8**, a split no displacement lifts, where
κ_oo^A_pq and z^c,A_pq are 0 by the Hessian's rule.

## Open shells

Every statement above is over spin-summed RDMs and spin-free operators,
as the Hessian's ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Open
shells"): the builders' second tangent's RDMs are the bra/ket builds at
(ċ, ċ), which take any N_α and N_β, and the CASSCF cubic's pieces add no
spin-dependent term ([`casscf_cubic.md`](casscf_cubic.md), "Closed and
open shells"). Nothing in the equations changes. `[cubic]`'s multiplicity
refusal is lifted beside `[nevpt2]` alone, as `[hessian]`'s was; beside
`[casscf]` it stands. PC's lift does not fire on the spin-null modes
(S_int = S ± 3/2), which a path of spin S keeps null at every order.

## Steps

What these steps share with every method's derivatives, the layout by the
order of the integral derivative and the property target, is
[`derivatives.md`](derivatives.md)'s ("The layout", "What a method
implements with its own body"). After the Hessian's
([`nevpt2_hessian.md`](nevpt2_hessian.md), "Steps"):

```text
… ─ nevpt2_response ─ df_hessian ─ casscf_hessian_response ─ nevpt2_hessian_response ─ hessian ─┬─ df_cubic ──────────────┐
                   ├─ nevpt2_hessian_skeleton ─────────────────────────────────────────────────┤                         │
a QD state:        └─ nevpt2_eigenvector_response (every pair) ────────────────────────────────┼─ nevpt2_cubic_skeleton ─┼─ cubic
dynamic weights:                                                        casscf_cubic_roots ───┴─ nevpt2_cubic_response ─┘
```

- **`df_cubic`**, `DfCubic<Casscf>` beside `[nevpt2]`: the CASSCF's k = 3
  at the Lagrangian's relaxed density, the root's (or ρ's, or the mix v's)
  densities plus Z's and ζ's, `nevpt2_response` in `casscf_response`'s place as
  for the Hessian.
- **`nevpt2_cubic_skeleton`**, on every GPU under the manager's lock:
  ⟨N_I, I^ABC⟩ by `adjoint_xyz` at the adjoint `nevpt2_response` keeps.
- **`casscf_cubic_roots`**, at dynamic weights: each root's D_A E_s,
  D_AB E_s, D_ABC E_s and a_r's path derivatives at NEVPT2's z and z^C.
- **`nevpt2_cubic_response`**, on every GPU under the manager's lock: b^A
  and the multiplier responses (eqs. zcx, zetax, zx, muA), every column's
  unreduced residual gated under τ; then the product's lines (N‴), k = 2,
  the rotation terms, the κ_oo rows, the multiplier terms, E_cas's (E_ρ's)
  and Z's k = 2, 1, 0, ζ's third share and the dynamic corrections. It
  reads `nevpt2_response`, `casscf_hessian_response`'s λ^x and
  `nevpt2_hessian_response`'s tangents ḣ, Ḃ, ċ, κ, κ_nr and Q, kept
  under a request, and forms 𝔞^C from them, the Hessian's product along
  each t_A. The parts take the Cartesians projected onto the
  coordinates' span.
- **`cubic`**, `Cubic<Casscf>` behind `nevpt2_response`, as `Hessian<Casscf>`
  is: the sum, at a QD state with eq. qd3's terms (`term_eigen`) from
  `nevpt2_eigenvector_response`'s every pair and `nevpt2_hessian_response`'s
  h^AB_PQ, the symmetrization, the sum rule and the normal modes
  (`fb_recipes::harmonic::cubic`) at the `hessian` step's harmonic
  analysis.

**The requests.** `nevpt2_hessian_response` keeps its coordinates'
tangent stacks t_A and x^A, Q's rows and PC's degenerate-pair records
whole on the host heap under the cubic's request (`Nevpt2HessianRequest::kept_tangents`), never
𝔞^C ("What it holds"); a `load`
under it is refused, the stacks in no file. Under
`coupling_pairs` it builds each Q ≠ P's h^AB_PQ after the state's own, one
pair at a time, from `nevpt2_eigenvector_response`'s multipliers, adjoint
and densities kept under `coupling_pairs`; under `every_pair` that
step adds each state's gradient.
`df_hessian`, `nevpt2_hessian_skeleton` and `nevpt2_hessian_response`
take `CouplingPairs` for each pair's term (i) parts, at its kept
multipliers and adjoint; at dynamic weights `casscf_hessian_response`
takes it for each pair's z·H_r·λ^x, its (Z, z, Θ) a further column of
each root's one-hot product past z.
Without them both run as today. A QD state's refusals come before the
plan's other steps past the CASSCF, as the Hessian's. Each body is
`fb_mrpt::nevpt2::cubic`'s, the step its wrapper
([`step.md`](step.md), "The step's side and the method crate's").

## Config

| Key | Default | Meaning |
|---|---|---|
| `[cubic]` beside `[nevpt2]` | | The SC- or PC-NEVPT2 cubic (`contraction`) of a one-root `[casscf]`, or with `quasi_degenerate` of QD state `[cubic] root`, at fixed or dynamic weights: `load` and `write` its files, `cubic.npy` and `cubic.json`, written by default ([`step_files.md`](step_files.md), "Files") |
| `[cubic] root` | 0 | Without `quasi_degenerate`, 0 alone; with it the QD state, H_eff's eigenvalues ascending; past the last, or other than a `[hessian] root` or `[gradient] root` beside it, `InvalidConfig` at its line |
| `[cubic] terms` | `false` | Write each part of "One root, assembled" beside the sum, `cubic_<term>.npy`, and their norms in `cubic.json`'s `terms`: `e3`, `skeleton`, `cas`, `z_terms`, `skeleton_second`, `rotation`, `product`, `koo_rows`, `multiplier_z`, `multiplier_zc`; at a QD state `e_rho_2`, `e_rho_1` and `e_rho_0` in `cas`' place, `zeta_hessian`, `zeta_third` and `term_eigen` too, and at dynamic weights `dynamic_cross` and `dynamic_third` in the ζ parts' places |
| `[nevpt2_cubic_skeleton]`, `[nevpt2_cubic_response]` | | Each step's table, `load` and `write` alone, its files off by default |
| `[hessian] pc_floor` | 1e-10 | PC's floor for every part of the cubic too, one floor a run; `[cubic]` has no floor of its own |
| `[casscf] response_tolerance` | 1e-10 | Every CP column's and multiplier response's; the cubic's steps request it at 1e-10 or under ("The residuals") |

**Refused when the config is read**, each `InvalidConfig` at `[cubic]`'s
line naming the keys: `frozen_core` other than `false` or 0; over a
`[casci]`; over a `[casscf]` of two or more roots without
`quasi_degenerate`; `root` other than 0 without it; a uniform QD
(`[nevpt2] perturbers = "uniform"`); and the Hessian's and the CASSCF cubic's own
refusals ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Config";
[`casscf_cubic.md`](casscf_cubic.md), "Config"). `cubic.json` holds the
CASSCF cubic's keys (`asymmetry`, `sum_rule`, `max_abs`, `normal_modes`,
`root`, `response_residual`, `residual_estimate`, `terms`) and
`hessian.json`'s NEVPT2 keys for the same run (`contraction`,
`pc_floor`, `e_casscf`, `e_corr`, `max_zc`, the gaps, SC's or PC's, a
PC-QD state's `ket_kept` and `ket_lift_step` among them), with
`max_zc_response` (max \|z^c,A\|), and at a QD state `state`, `w`, `rho`,
`eigenvalues`, the Hessian's own `gaps` and the divisions' rates (`phi`,
`chi`, `max_theta` over every pair, `max_theta_response`, at an equal pair
`max_zeta_response`), at dynamic weights `dynamic_weights_beta`, the
converged `weights`, the `mix` v and `max_mu_response` (max \|μ^A\|).

## What it holds

Each step's `mem_budget` declares it ([`design.md`](design.md), "What it
holds"), from `fb_mrpt::nevpt2::cubic`'s layouts, beside the Hessian's
([`nevpt2_hessian.md`](nevpt2_hessian.md), "What it holds"):

| What | Size, doubles | Where |
|---|---|---|
| (Z, z)^A, z^c,A, b^A | `n_param 3 n_atom` each | Host heap, whole, as the Hessian's λ^x; a block of columns on the device, the Hessian's batch |
| The first-order adjoints 𝔞^C | `n_mo² (n_aux + 1)` a coordinate | A run of coordinates at a time on gpu0, the widest within `[eri] mem_per_gpu`, as the Hessian's runs of atoms; k = 2 a run at a time |
| A product line's second tangents (ḧ̄, Λ̈, ÿ) | B's size and the CI space's | One line at a time on gpu0, paired with every t_C by three gemms at once and dropped; the PC rows on the host as `pc_hessian_product_pool` declares them |
| The parts' accumulators | `(3 n_atom)³` each | Host heap; k = 3's kernel accumulators on every GPU in the step's scratch (`EriManager::cubic_scratch`) |
| The one-root body's tenants (`one_root::Spans`) | the product's chunk, Φ's adjoint and the CASSCF side's K2, K10, sigma, walk and operator spans | The step's scratch on gpu0: the skeleton's at the region's start, then past the step's own layouts N's and Φ's side, then past those the CASSCF side's, a lease carving each byte once |
| The QD body's tenants (`qd_body::Spans`) | the one-root body's over the roots, with E_ρ's mixture, ζ's Hessian shares and its third share, and where a pair is equal the Z terms' twin at every pair's rotation | As the one-root body's; one carve serves a call at every W |

**The same departure as the energy's from [`memory.md`](memory.md),
"Batched only"**: B in the MO basis and Λ are O(N³) and held whole on
gpu0; the slabs are never held whole. Each example's charge, its steps'
scratch and the process's peak on one card are in
[`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md), "Every example on
one card".

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"); each issue's own
row is its Acceptance. S is the solves' share of "The residuals"'
estimate, its max|H| term, at the case's τ, ‖g‖ and ‖A⁻¹‖, the last the
harness's dense operator or the generator's record; `residual_estimate`
is the whole of it.

| Held | Bar | From | Issue |
|---|---|---|---|
| Eqs. cubic, bx, zcx, koo3, qd3, hab, dw3 and muA on seeded models against a Richardson difference | twice the ladder's spread `\|R(h) − R(2h)\|` plus R(h)'s rounding bound at ε | the difference's truncation and rounding | #5201 |
| The models without eq. koo3's rows, or without the λ^C·D_AB g term | off by more than a thousand times that bar | the term is what the case tests | #5201 |
| Each second tangent (the builders', the bars', the products', the rotation terms, a share at a caller's multipliers) against the five-point central difference of the Hessian's first tangent along the same line | 1e-7 relative to the largest term; under PC plus ε / kept of it | the difference's truncation and rounding; the kept span's repeatability ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The bars") | #5203, #5206, #5210, #5211, #5212, #5213, #5215, #5219, #5380, #5381, #5382, #5222, #5223, #5227, #5358, #5229, #5232, #5493, #5494, #5233, #5238, #5239, #5243 |
| ⟨d, g″(d)⟩ and each class energy | the third central difference D of E_corr + Φ (or E[W] + Φ^SA) along d, within 2 \|D(h) − D(2h)\| + 7.5 σ_E / h³ | likewise, σ_E E's rounding | #5203, #5211, #5212, #5223, #5227, #5229, #5233, #5383 |
| The host closed forms (eqs. koo3, qd3, dw3) on seeded models in Rust | as the pytest's; without the gap-squared sums a thousand bars off, with W‴ = 0 ten | the same | #5214, #5216, #5217 |
| Each piece against the harness's arrays at its physical point | twice the array's recorded error bar, a Richardson estimate from at least three steps with the ratio check | the fixture's own error | #5204, #5205, #5225, #5226, #5228, #5231, #5235, #5236, #5237, #5242, #5245, #5247, #5249, #6425 |
| ζ's third share against its four groups' sum, and against `Share::k3` plus the share past it; ⟨(∂²T/∂λ∂λ)·x^A, x^B⟩ against `xx`'s blocks | 1e-12 relative | round-off: each is the same terms added or contracted otherwise | #5384 |
| (Z, z)^A, (Z, {z_r}, Θ)^A, ζ^A against the harness's dense solve | twice its error bar plus `‖A⁻¹‖ τ` | the solve's residual | #5230, #5240, #5244 |
| h^AB_PQ along the harness's directions | the committed second difference of E[W^PQ], twice its error bar plus 1e-7 hartree/bohr² | the difference's error and the solves | #5234, #5241 |
| The total, each case, against the directional references | twice the reference's error bar plus S; under PC plus ε / kept of the largest element; at a PC-QD state plus the Hessian's η max_N \|R_NP\| Σ_M \|R_MP\| / kept_N | the reference's own error; the solves at first order; the kept span's repeatability | #5248, #6500, #5250, #5251, #5252, #5253, #5254, #5255, #5256, #5258 |
| One root's CASSCF parts in one plan (`one_root::casscf`) against the assembly's probed `cas`, `koo_rows` and `multiplier_z`; its `z_terms` | 1e-10 of each part's largest element, under PC plus ε / kept of it; `z_terms` ε (N + κ(M)) Σ\|summands\| at the largest, N = n_ao² n_aux, κ(M) the aux metric's condition number, the summands its k = 2, 1 and 0 groups' magnitudes and `k2_z`'s stencil's (`df_cubic::k2_z_magnitude`), under PC plus ε / kept of its largest | round-off, the same terms in another order; `z_terms`' k = 2 group is a central difference at step h whose w_k / h points cancel at about h⁻¹ times the share, each point reduced (N) and solved against the metric (κ(M)) again | #6611, #6679, #7694 |
| One root's total by the body in one plan (`one_root`) against the assembly's probed parts summed | the parts' bars added: 1e-10 of each part's largest element, `z_terms`' the row above's ε (N + κ(M)) Σ\|summands\|, k = 3's zero (the same arrays); under PC each plus ε / kept of its largest; under SC both totals projected on every index and the bars through \|P\| | round-off, the same terms in another order, the bound of each part's own row | #6610, #6611, #6192, #7716 |
| The QD body's functional side (`qd_body::functional`) along the harness's seeded triples: N's parts and k = 3 against `third`'s `e_corr` + `phi`; `multiplier_zc` against `multiplier`'s `f` share; at unequal weights the N side along `total`'s rows too | twice their error bars and the k = 3 row's; under PC, along the triples alone, plus ε / kept of the parts' largest | the fixtures' own errors | #6897, #7160 |
| The same with the weight slot at the dynamic point, the library's k = 3 | twice `e_corr`'s, `phi`'s and `f`'s error bars, N‴ alone twice `straight`'s; without the slot `multiplier_zc` on every row and N‴ on one more than ten times the bar off, N's side, whose slot shares cancel, 0.8 to 2.7 | the fixtures' own errors | #7171 |
| Its CASSCF side (`qd_body::casscf` with `zeta_third`) and k = 3 against `third`'s other rows and `multiplier`'s `cas` share | twice their error bars plus the k = 3 row's, b^A's shares' carried through the κ_oo rows, and S of the multiplier parts; under PC plus ε / kept of the largest | the fixtures' own errors, the solve's residual | #6898, #7106 |
| Its CASSCF side at dynamic weights (`qd_dynamic::casscf`) and the library's k = 3 against `third`'s rows but `e_corr` and `phi`, and `multiplier`'s `cas` share; without the cross terms or `dynamic_third` past the bar, both too small at this point for ten times it | the CASSCF side's less the k = 3 row's, S at ‖J⁻ᵀ‖ | the same | #7172 |
| The QD body's total (`qd_body`) and k = 3 along the directional reference's rows, against aᵀ R(v) b less eq. qd3's terms | the total's row: twice R(v)'s bar and the pair bound, plus S and the k = 3 rows' bars; under PC plus ε / kept of the largest element | the energies' own error; the fixtures' | #5246 |
| The QD pieces in one plan (`qd_response`) at its own responses: b^A, z^c,A and (Z, {z_r}, Θ)^A against the committed sets; the total as the row above, N's k = 3 `adjoint_xyz`'s | each set's own case's; the row above's less N's k = 3 row's bar | the fixtures' and the energies' own errors | #7168 |
| The same at dynamic weights, μ^A too, against `qd_dynamic`'s sets; the total and the W‴ control as the row below | each set's own case's; the row below's | the same | #5254 |
| The QD body's total at dynamic weights (`qd_dynamic::body`) and the library's k = 3 along `qd_dynamic_total`'s three rows, against aᵀ R(v) b less eq. qd3's terms; without the W‴ term at the third, more than ten times the bar off | twice R(v)'s bar and the pair bound, plus S | the energies' own error | #5249 |
| k = 3 at a QD state's N adjoint, `adjoint_xyz`, along the QD points' five k = 3 rows | the rows' ladders' bars | the rows' rounding, 1.375 σ / h³ | #5246 |
| The QD body's total against its sides' own calls summed, in one plan | as one root's, the parts' bars added; under PC without `z_terms`' summation bound, under its ε / kept | round-off, the same terms in another order | #5246, #7716 |
| Without eq. qd3's eigenvalue terms; at equal weights without ζ's third share or ζ^A's term; at dynamic weights with W‴ = 0 | misses by more than ten times the bar | the term is what the case tests | #5251, #5252, #5254, #5258 |
| At W′ = W″ = W‴ = 0 | the fixed-weight cubic at the converged weights: 1e-10 (layer); at the step, its total and each term the dynamic path forms by its own code, the two runs' summed `residual_estimate`, each under 1e-7, at skew H₃⁺ under a least weight of 6.4e-4 under 1e-7 of the largest element | it is the page's estimate of one run's error, and two runs differ by at most their sum ([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md)) | #5249, #5254 |
| A chain run of each example, but a QD state's, whose rounding bound is over the directional bar, against the body's committed total | 1e-9 of the largest element | two independently converged solves | #5248, #5250 |
| The sum over atoms on each index; printed, not held, at an SC-QD state of equal weights and a PC-QD state of unequal or dynamic ones | zero, 1e-7 hartree/bohr³ | translational invariance at the device bar; round-off passes it there ([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md)) | #5248 |
| The references' ladders | the ratio settles at 4 within the policy's tolerance | the stencil's order | #5202, #5208, #5209, #5221, #5224 |
| A refusal | its message, at a planted point, running no CP solve where the plan orders it before them | the plan's order | #5218, #5226, #5231, #5250, #5253, #5257 |
| L[W^P]_x at a moved QD point, term by term, each share against its term's five-point difference | 1e-7 of the term's largest share; under SC at 2t under the point's least w | the truncation (below) and the rounding of the term alone | #5986 |
| L[W^P]_x at a fixed-weight QD point, a block's norm | the Z-vector's unreduced residual, the same solve's, plus √rows ε \|F\| (n_mo + 1.5 max\|Z\| / 0.1), \|F\| = 2 max\|f^SA\|; under PC plus ε / kept of the norm of E_corr's share of the block | the solve's stop; the Fock builds' sums of n_mo² terms and the stencil of Z's share at reach 0.1; E_corr's adjoint is evaluated apart from the solve's right-hand side, and the metric's inverse carries a rounding of ε to ε / kept | #7737 |

**The skew water point is Cs**, its plane a symmetry. SC is not
differentiable along a coordinate out of it ("Where there is no cubic"),
so the SC harness takes symmetry-preserving directions alone, a seeded
direction's in-plane part, and one root's SC totals are compared
projected on every index.

**SC's near-null perturbers.** A perturber whose function nearly
vanishes, Y₀ + s Y₁ along a line, has N_k ≈ |Y₀ + s Y₁|², and H_k/N_k in
c_k turns over w = √(2 N_k / N_k″), read off the point's norms. N_k c_k
barely shows it; a QD coupling Σ_t T̄_t c_t^J carries it. Across a
feature of curvature A a five-point difference truncates at about
A t⁴ / (30 w³) while 2t < w, so an SC step keeps 2t under the least w
along each of its lines: at the skew H₂CO SA-3 point 1.31e-4 bohr along
seed 56074 and under 1.22e-4 along 56071, so t = 2⁻¹⁵
([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md)).

## What the equations were checked against

Before any code, `tests/pytest/test_nevpt2_cubic_formula.py` evaluated
the notes' checked equations literally on seeded models and compared
each with a Richardson-extrapolated central difference of the model's
exact quantity (third differences at h = 5e-3):

| Checked | Model | Found |
|---|---|---|
| Eq. cubic with eqs. bx and zcx | a Lagrangian linear in its multipliers, energy and constraints quartic in three coordinates and five parameters, the constraints' Jacobian block triangular with a diagonal of gaps, along eight directions, two seeds | 3.7e-9 and 1.1e-8 against bars of 1.4e-7 and 3.7e-7, of `max\|E\|` 1.3 and 0.79; 0.42 and 0.61 without the λ^C term |
| Eqs. bx and zcx alone | λ^A against the first difference of the multipliers solved at displaced coordinates | 8.7e-14 against 9.2e-12, z^c,A up to 0.20 |
| Eq. koo3 | an energy invariant and a constraint covariant under a block-diagonal rotation of six orbitals, along e^{κ_nr + κ_oo} against e^{κ_nr}, two seeds | 4.4e-9 and 8.6e-9 against 3.3e-7 and 4.3e-7; the rows 0.17 and 0.16 |
| Eq. qd3 with eq. hab | an eigenvalue of a 4 × 4 symmetric matrix cubic in three coordinates | 9.2e-7 against 2.8e-5, of a value 5.4; 4.0 without the gap-squared sums |
| Eq. dw3 with eq. muA, β = 0.5 and 1 | three roots' energies and an energy reading the weights, quartic, `w_r = exp(β q_r·E) / 3` | 2.6e-9 and 2.1e-8 against 3.7e-8 and 6.0e-7; μ^A's closed form the full solve's to 3e-16; 9.8e-3 and 0.13 without W‴ |
| Eqs. dw3, koo3, wsh and frame at riding weights (`test_nevpt2_cubic_dynamic_formula.py`, exact derivatives in nilpotent variables) | a determinant CASSCF of five orbitals and three dynamically weighted roots, every multiplier seeded, three seeds | within 1e-11 of the side; past a thousand times that without the cross terms, the frame's and the chart's rows, or W″ and W‴ |

Not checked by them: eqs. nabc, tx3, ci3 and rot3, the chain rule written
out, which the harness checks on a molecule (#5208, #5221); eq. line, an
identity, and the stencils, exact by degree, which each product's case
checks; eq. mu3, the series of eq. tau3; the pair bound and S, estimates.

## Out of scope

Uniform PC-QD; `[rasscf]`; the conventional ERI; the frozen core;
anharmonic properties built on the cubic (vibrational corrections,
anharmonic frequencies); a semi-numerical cubic; the crossing and seam
forms; and throughput past the first measured table
([`measured/nevpt2_cubic.md`](measured/nevpt2_cubic.md), "Every example
on one card").
