# Rust rebuild: the CASSCF cubic force constants

This page is the design of record for `[cubic]` beside `[casscf]`: the
third nuclear derivative `E_I^xyz` of one root of a converged DF-CASSCF
([`casscf.md`](casscf.md)), state-specific, a state average's root at
fixed weights (rotating and equal-weight pairs) and dynamically weighted,
`(3 n_atom)³` in hartree/bohr³, and the cubic force constants in the
Hessian's normal modes. It builds on
[`casscf_hessian.md`](casscf_hessian.md), whose parameters λ, Lagrangian,
CP columns λ^x, connection and refusals it takes as written, and on
[`cubic.md`](cubic.md), the DF-RHF cubic, whose 2n + 1 argument, four
groups and files it follows. Its derivation is
[`cubic/casscf_cubic.tex`](cubic/casscf_cubic.tex) ("the notes"), cited by
label: eq. master is the notes' `eq:master`. The equations the notes mark
checked were evaluated on models before any code ("What the equations were
checked against"). Each piece's own spec is its rustdoc page
([`design.md`](design.md), "Where a design lives"). Each rule it states
has a row in [`rules/mcscf.md`](rules/mcscf.md), "The CASSCF cubic".

## The decisions

| Question | Decision | Why |
|---|---|---|
| The formulation | The 2n + 1 form: the Hessian's CP columns λ^x, the gradient's z, and one new solve, z^x, 3 n_atom columns on the operator the Hessian inverts. No second-order response | Wigner's rule over (λ, z): a state average's root is stationary in both, so their first orders fix the third derivative (notes, section rule). State-specific, z = z^x = 0 and λ^x alone is needed |
| How the terms are grouped | By the order k of the integrals' derivative, the connection folded into the integrals: k = 3, 2, 1, 0, written as `cubic_e3.npy` to `cubic_e0.npy` | The DF-RHF cubic's layout ([`derivatives.md`](derivatives.md), "The layout"); each group is one kind of pass |
| k = 3 | The third-derivative pass at the Lagrangian's relaxed density, the gradient's store, Coulomb pairs and W_PQ, through `EriManager::cubic` and the host `*_cubic` contractions; no new kernel | Eq. exyz is linear in the density, so k = 3 is e^xyz at `d_I + d_z`: z_c's transitions over a store re-formed at C, z_o's by the rotated passes |
| k = 2 | The Hessian's E_xy functional at n first-order densities d^z, each 𝔡^z a `cubic::densities::FirstOrder`, a generator on base RDMs at ω = 1 plus transition RDMs at ω = 0, through `hessian_explicit`'s and `exy`'s `build` and `rotated`; the term `2⟨F[I^(xy)], τ^z⟩` of eq. exyz joins that explicit pass as the one-index transformed density `d ∘ τ^z`, and is counted in k = 2; its second-order parts a run of `FirstOrder` values at C(1 + sM) by exact polarization | No Fock matrix at second-derivative integrals is built: that term is `⟨I^(xy), d ∘ τ^z⟩`, the same contraction at another density |
| Equal-weight pairs | Eqs. elim and bphi; `2 Σ_s φ^z_Is ℍ^xy_Is` evaluated as E_xy and its response terms at the one density `2 Σ_s φ^z_Is d_Is` | The pair is no parameter of F; putting φ^x into the generator gives the same total with another split (notes, section rot) and would change every operator's CI rows |
| Dynamic weights | Eqs. dw and bdw; z^x by the gradient's Woodbury step on Jᵀ; every piece linear in a root's densities at the mix v = e_I + u | As the gradient and the Hessian run their dynamic pieces ([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights") |
| The target and the steps | `Cubic<Casscf>`; steps `df_cubic` (`DfCubic<Casscf>`, k = 3), `casscf_cubic_response` (z^x and k = 2, 1, 0) and `cubic` (the sum, the symmetrization, the sum rule and the normal modes of `fb_recipes::harmonic::cubic`) | One step a placement and a kind of pass, as the DF-RHF cubic's ("Steps") |
| Refused | As the CASSCF Hessian refuses: a multiplicity above 1 beside `[casscf]` alone, `[rasscf]`, a degenerate pair, a mixing rate past its bound, two converged dynamic weights that agree, a basis past `EriManager::cubic_reach` | The Hessian's refusals stand ("Config"); the gap enters squared, and "The pair bound" derives the cubic's |
| The response tolerance | The cubic's steps request a ceiling of 1e-10 on `[casscf] response_tolerance`; the device bars carry the solves' first-order term | The odd order is first order in the residuals ("The residuals") |
| The references | The per-term fixtures of a dense prototype (`tools/emit/casscf_cubic_prototype.py`, #4733), and directional Richardson differences of this tree's analytic CASSCF Hessian (`tools/emit/casscf_cubic_reference.py`, #4729), generated and committed, never recomputed | PySCF has no analytic cubic; the analytic Hessian is held to PySCF's ([`casscf_hessian.md`](casscf_hessian.md), "The bars"), and the policy of the derivative tests ([`testing.md`](testing.md), "Finite-difference references are generated, not recomputed") |

## The equations

### Conventions

The Hessian's ([`casscf_hessian.md`](casscf_hessian.md), "Conventions"):
core i, j, active t, u, v, w, virtual a, any MO p, q, aux P, Q; roots r,
s and the root differentiated I; x, y, z one Cartesian component of one
nucleus each, n = 3 n_atom of them. The multiplier z (no index) is never a
coordinate; z^z is its response to the coordinate z.
`Σ_(xy|z) f(x, y; z) = f(y, z; x) + f(x, z; y) + f(x, y; z)` sums over the
three splits into a pair and a single, `Σ_perm` over the six orderings.
Every matrix is in the MO basis of the converged C, every MO; a skeleton
derivative, at fixed C, carries its indices in parentheses, h^(xy), and
S^x, S^xy, S^xyz are the overlap's.

### The energy and the master formula

ℰ(I; X; c, c′) (eq. energy) is the energy at the integrals I = (h,
(pq|kl), V_nn), an orbital transformation X and two CI vectors: linear in
I, a polynomial of degree four in X, bilinear in (c, c′), and
`⟨I, 𝔡⟩` over the densities 𝔡 = (D, Γ, ω), the gradient's functional
E_ω(γ, Γ). E_r = ℰ(I; X; c_r, c_r), H_rs = ℰ(I; X; c_r, c_s). Along a
geometry and the parameters (eq. path)

```text
X = N(x) e^K,   N = (Cᵀ S(x) C)^−½,   c_r = V e^Ω e_r,   E_r(x, λ) = ℰ(I(x); N e^K; c_r, c_r)
```

the connection first, K the orbital part of λ and Ω the CI generator
(eq. omega). **Eq. master** is the one formula every term below reads: the
derivative over an index set 𝒩 is the sum over every way to give each index
to the integrals, the bra, the ket or the transformation, with Faà di
Bruno's sum over the set partitions of the transformation's indices,

```text
D_𝒩 E_r = Σ_{𝒩 = S ⊔ B ⊔ B′ ⊔ P} Σ_{π ∈ Part(P)} ℰ^(|π|)[I^(S); X^π₁, …, X^π_|π|; c_r^B, c_r^B′]
```

exact, ℰ^(k) zero past k = 4. Its jets (eq. jets) are
`X^B = Σ_{B′ ⊆ B} τ^B′ (e^K)^(B∖B′)`, `(e^K)^B` the symmetrized products of
the generators' derivatives over the partitions of B, and
`c_r^B = (e^Ω)^B c_r`. The connection to third order is

```text
τ^x   = −½ S^x
τ^xy  = −½ S^xy + ⅜ {S^x, S^y}
τ^xyz = −½ S^xyz + ⅜ Σ_(xy|z) {S^xy, S^z} − 5/16 Σ_perm S^x S^y S^z        (eq. tau3)
```

the Hessian's two and the third order of `N = 1 − ½A + ⅜A² − 5/16 A³`.

### The fit

The fitted integral is stationary in its coefficients, so its third
derivative needs `c^x = M⁻¹ (T^x − M^x c)` alone (the fit's own 2n + 1,
eq. fit3), `c^x = L^−ᵀ r^x` of the Hessian's whole-response gauge r^x. No
second-order fit response and no second-derivative store uncontracted in P
is formed. Against a density, the two-electron energy at the skeleton third
derivative is (eq. skel3)

```text
½ Σ Γ (pq|kl)^(xyz) = Σ_P ⟨Γ_P, T_P^xyz⟩ + ⟨W, M^xyz⟩
                    + Σ_(xy|z) [ Σ_P ⟨Γ^(z)_P, T_P^xy⟩ + ⟨W^(z), M^xy⟩ + ⟨W^(x,y), M^z⟩ ]
```

Γ_P and W the gradient's store and metric weight; Γ^(z)_P, W^(z) and
W^(x,y) the same along the fit's first order, each W symmetrized in PQ.
The last is the Hessian's cross term with M^z between its two sides.

### The state-specific cubic

λ^x are the Hessian's CP columns, `A λ^x = −∂_x g`, and the cubic is the
third derivative along the first-order path (eq. ss), `E^xyz = D_xyz E`,
which eq. d3 writes in the Hessian's objects, `e^B = E[Ĩ^B]`,
`G^B = ∇_λ E[Ĩ^B]`, `𝒜^B = ∇²_λ E[Ĩ^B]`, 𝒯 = ∇³_λ E, Ĩ = I ∘ N the
integrals with the connection folded in:

```text
E^xyz = e^xyz + Σ_(xy|z) [ G^xy·λ^z + λ^x·𝒜^z λ^y ] + 𝒯(λ^x, λ^y, λ^z)
```

**Eq. exyz** is the k = 3 functional at a density 𝔡:

```text
e^xyz[𝔡] = ⟨I^(xyz), 𝔡⟩ + Σ_(xy|z) { 2⟨F[I^(xy)], τ^z⟩ + 2⟨F[I^(z)], τ^xy⟩
          + ℰ^(2)[I^(z); τ^x, τ^y] + ℰ^(2)[I; τ^xy, τ^z] } + 2⟨F, τ^xyz⟩ + ℰ^(3)[I; τ^x, τ^y, τ^z]
```

`⟨I^(xyz), 𝔡⟩ = ⟨D, h^(xyz)⟩ + ω V_nn^xyz` plus eq. skel3, and
`2⟨F, τ^xyz⟩`'s leading part is `−⟨𝒲, S^xyz⟩`, 𝒲 = sym F the gradient's
energy-weighted density. **The weight of S^xy** (eq. wz) is, in the
density reading of the state-specific case,
`𝒲^z = sym(F^{z} − F K^z) − ¾ {𝒲, S^z}`, F^{z} the generalized Fock
matrix's whole first-order change; at no active space it is the DF-RHF
cubic's `B̄^z P + P B̄^zᵀ`.

### A state average's root

Root I is the stationary point of the gradient's Lagrangian
`L = E_I + z·F`, `F = Σ_r w_r ∇_λ E_r`, A z = −g_I. One formal variable ε
carries z: along `λ(δ, ε) = Σ_x (λ^x + ε z^x) δ_x + ε z` (eq. bilinear),

```text
E_I^xyz = D_xyz E_I + Σ_r w_r D_xyzε E_r                                    (eq. sa)
A z^x = −b^x,   b^x = (G_I^x + A^x z) + (𝒜_I λ^x + 𝒯(z, λ^x, ·))            (eq. zx)
```

eq. master at three and four indices, ε never on the integrals. b^x is the
Hessian's `L_xλ + L_λλ λ^x` as a covector, before it contracts it with
λ^y: n more columns of the block solve that gave λ^x, on the same operator.
Eq. a3's `a_{r,xyz} = z·𝗀_r^xyz + Σ_(xy|z) z^z·𝗀_r^xy` (𝗀_r^B the path
derivatives of ∇_λ E_r) gives the four groups (checked):

```text
k = 3   e_I^xyz + z·G^xyz
k = 2   Σ_(xy|z) [ (G_I^xy + A^xy z)·λ^z + G^xy·z^z ]
k = 1   Σ_(xy|z) [ λ^x·(𝒜_I^z + 𝒯^z(z, ·, ·)) λ^y + z^x·A^z λ^y + z^y·A^z λ^x ]
k = 0   𝒯_I(λ^x, λ^y, λ^z) + 𝒬(z, λ^x, λ^y, λ^z) + Σ_(xy|z) 𝒯(z^z, λ^x, λ^y)
```

𝒬 = ∇⁴_λ E_SA, eq. master at four indices with none on the integrals. With
z = z^x = 0 it is the state-specific cubic. **Each group by its
densities:** k = 3 is `e^xyz[𝔡_I + 𝔡_z]`, the gradient's relaxed density;
k = 2 is `Σ_(xy|z) e^xy[𝔡^z]`,
`𝔡^z = ∂_λ(𝔡_I + 𝔡_z)·λ^z + 𝔡_{z^z}`, whose explicit pass runs at
`𝔡^z + (𝔡_I + 𝔡_z) ∘ τ^z` (the decisions' k = 2); `∂_λ 𝔡_z·λ^z` is second
order in the parameters, by exact polarization as z_c's is. k = 1 and
k = 0 stay in the parameter space, products of the operators the Hessian
has at Ĩ^z or Ĩ, and 𝒬.

### Root rotations

A rotating pair is a parameter: Θ_rs is a row of λ, z, λ^x and z^x, and
nothing is added. An **eliminated pair** (equal weights) is a variational
parameter of E_I alone, with the Hessian's angle and relaxed coupling
(eq. phi)

```text
φ^x_Is = ℍ^x_Is / (E_I − E_s),   ℍ^x_Is = H_Is[Ĩ^x] + ∇_λ H_Is·λ^x
```

E_I is the eigenvalue of the block's matrix ℍ along the λ path, whose
third order from first-order eigenvectors is (eq. elim, checked)

```text
E_I^xyz += Σ_(xy|z) Σ_{s≠I} 2 ℍ^xy_Is ℍ^z_Is / (E_I − E_s)
         + Σ_perm [ Σ_{s,s′≠I} ℍ^x_Is ℍ^y_ss′ ℍ^z_s′I / ((E_I − E_s)(E_I − E_s′))
                    − ℍ^x_II Σ_{s≠I} ℍ^y_Is ℍ^z_sI / (E_I − E_s)² ]
```

and z^x's right-hand side gains (eq. bphi)
`b^x += 2 Σ_{s≠I} φ^x_Is ∇_λ H_Is`, without which the model misses by a
tenth of the cubic. New past the Hessian: ℍ^x_ss′ between the block's
other roots, and ℍ^xy_Is, eq. d3's second line at the transition
densities, ω = 0.

### The pair bound

The Hessian's eliminated term `2 ℍ^x ℍ^y / ΔE` is `2 φ^x ℍ^y`; eq. elim's
gap-squared terms are `φ^x ℍ^y φ^z`, one more mixing rate. An error δℍ in
a relaxed coupling and δE in a gap therefore reach the Hessian as
`2 φ δℍ + φ² δE` and the cubic as about `3 φ² δℍ + 2 φ³ δE` a term, so
with m roots in the block, φ the block's largest `|ℍ^x_ss′| / |E_I − E_s|`
and χ the largest `|ℍ^xy_Is| / |E_I − E_s|`,

```text
|δE_elim| ≤ 6 m (m − 1) (3 φ² δℍ + 2 φ³ δE) + 6 (m − 1) (φ δℍ^xy + χ (δℍ + φ δE))
```

δℍ the CP columns' error through ∇_λ H_Is, about `‖A⁻¹‖ τ`, and δE the
roots' energies' error at the CASSCF's convergence. At the Hessian's 10
per bohr, a pair of roots at δℍ = 1e-9 and δE = 1e-10 leaves about 6e-6,
well over device bars of 1e-7; at 1 per bohr about 4e-8, under them. **So
the cubic refuses a mixing rate above 1 per bohr**, naming the pair and the
coordinate, as the Hessian refuses one above 10, and keeps the Hessian's
1e-8 hartree floor on the gap. A rotating pair's Θ^x_rs keeps the
Hessian's 10 per bohr: its gap is A's Θ diagonal, so it reaches the cubic
through ‖A⁻¹‖ in "The residuals"' estimate. The bound is chosen by this
estimate; the prototype's pairs are far inside it.

### Dynamic weights

w_r = w_r(E), every pair rotating, F's Jacobian `J = A + G W′ Gᵀ`, and the
three solves `J λ^x = −∂_x F`, `Jᵀ z = −g_I`, `Jᵀ z^x = −b^x`, the third by
the gradient's Woodbury step on `z₀^x = −A⁻¹ b^x`. By Leibniz on
`E_I + Σ_r w_r(E(δ)) a_r(δ)`, a_r = ∂_ε E_r (eq. dw, checked):

```text
E_I^xyz = D_xyz E_I + Σ_r [ w_r a_{r,xyz} + Σ_(xy|z) (w_r^z a_{r,xy} + w_r^xy a_{r,z}) + w_r^xyz a_r ]
```

the weights along the path from W′, W″ and the new W‴, and
`Σ_r a_r W′_rs D_xyz E_s = Σ_s u_s D_xyz E_s` joins D_xyz E_I: every piece
linear in a root's densities runs at the mix v = e_I + u. The right-hand
side is (eq. bdw)

```text
b^x = 𝗀_I^x + Σ_r (w_r h_r^x + w_r^x h_r) + Σ_s (u_s 𝗀_s^x + u_s^x g_s)
h_r = 𝒜_r z,   h_r^x = 𝒜_r^x z + 𝒯_r(z, λ^x, ·),   u_s^x = Σ_r (z·𝗀_r^x W′_rs + a_r Σ_s′ W″_rss′ D_x E_s′)
```

eq. zx at W′ = W″ = 0.

### Closed and open shells

No equation names a spin: ℰ reads the roots through the spin-summed γ and
Γ. Every CI vector of the path is a combination of the roots and the
responses under Ω, all of spin S; z^x's solve carries the Hessian's
operator, the spin penalty where it has one. The cubic adds no
spin-dependent term (notes, section spin). Every piece the chain reads
runs over the spin-summed RDMs of one (N_α, N_β) sector, so beside
`[nevpt2]` the cubic takes an open shell, as the NEVPT2 Hessian does
([`nevpt2_cubic.md`](nevpt2_cubic.md), "Open shells"); beside `[casscf]`
alone a multiplicity above 1 is refused as the CASSCF Hessian refuses it,
until that Hessian takes one.

### The residuals

The first-order equations solved to residuals ρ_F^x (the CP columns') and
ρ_λ^x (z^x's) move the cubic at first order:

```text
δE_I^xyz = −Σ_(yz|x) (ρ_F^x·z^yz + ρ_λ^x·λ^yz) + O(ρ²)
|δE_I^xyz| ≤ 3 τ (max ‖z^yz‖ + max ‖λ^yz‖)
```

λ^yz and z^yz the second-order responses, never formed; state-specific,
`3 τ max ‖λ^yz‖`. Each is `A⁻¹` of a right-hand side of the Hessian's
scale, max|H| the run's Hessian's largest element: with ‖A⁻¹‖ = 20,
‖z‖ = 1 and max|H| = 1 the solves leave `180 τ`, 1.8e-8 at
1e-10, under bars of 1e-7 on elements of order one, and 1.8e-4 at 1e-6.
Hence the ceiling of the decisions, a reader's request folded by the
planner ([`step.md`](step.md), "Demands and requests"): unset,
`[casscf] response_tolerance` is already 1e-10, and a set value is kept.

**The converged point's residuals enter one order higher.** The CASSCF
stops at F = g, not zero, and the Z-vector at a residual ρ_z. The CP
columns and z^x are exact at the point it stops at, so g and ρ_z stay
constant along the path, and each is paired with a third-order response:

```text
δE_I^xyz = −z^xyz·g − ρ_z·λ^xyz + O(g²),   state-specific −λ^xyz·g
```

each `A⁻¹` of a right-hand side of the cubic's scale. So the estimate
(not a proven bound) is

```text
S = ‖A⁻¹‖ (2 + ‖z‖) [ 3 (τ + ‖g‖) max|H| + (‖ρ_z‖ + ‖g‖) max|E_I^xyz| ]
```

‖g‖ the run's converged orbital gradient, z = ρ_z = 0 state-specific. At
dynamic weights F's weights are the energies' own, w_r(E), and the CASSCF
stops with the held ones up to 1e-8 off them ([`casscf.md`](casscf.md),
"Dynamic weights"), whatever its `conv_tol_grad`, so ‖g‖ there is
`‖g‖ + ‖Σ_r (w_r(E) − w_r) g_r‖`, the second no
smaller for a tight `conv_tol_grad`.
‖A⁻¹‖ is the larger of the worked 20 and 1/ρ, ρ the CP solve's probe
column's Rayleigh quotient on H̃ (`fb_mcscf::zvector`, "The block
solve"): A⁻¹'s orbital block is H̃⁻¹, so 1/ρ is under ‖A⁻¹‖, and where it
passes 20 the worked value is short
([`measured/casscf_cubic.md`](measured/casscf_cubic.md), "The converged
point's share"). No step requests a `conv_tol_grad`: S is what says a
loose one shows. The device cases run `[casscf] conv_tol_grad` at 1e-9,
the examples a decade tighter, `conv_tol_grad` 1e-10 and τ 1e-11, for
their chain run's bar ("The bars").

## Steps

What the steps share with every method's derivatives, the layout by the
order of the integral derivative and the property target, is
[`derivatives.md`](derivatives.md)'s; `DfCubic<M>` and `Cubic<Casscf>`
join its tables when they are built. After the Hessian's
([`casscf_hessian.md`](casscf_hessian.md), "Steps"):

```text
… ─ casscf_response ─ df_hessian ─ casscf_hessian_response ─ hessian ─┐
                                                                     ├─ df_cubic ────────────────┬─ cubic
                                                                     └─ casscf_cubic_response ───┘
```

- **`df_cubic`**, `DfCubic<Casscf>`, on every GPU under the manager's
  lock: k = 3, eq. exyz at the relaxed density `𝔡_I + 𝔡_z` (`𝔡_I` alone
  state-specific) less the `F[I^(xy)]` term: `fb_mcscf::cubic::explicit`'s
  ⟨I^(xyz), 𝔡⟩ over the gradient's store, pairs and W_PQ
  (`EriManager::cubic`, `metric_cubic_into`, the host
  `kinetic_cubic_into`, `potential_en_cubic_into`,
  `nuclear_repulsion_cubic_into`, `overlap_cubic_into`) and its store along
  the fit, and `fb_mcscf::cubic::exyz`'s connection terms. It reads
  `DfGradient<Casscf>`, `hessian_shell` and the Hessian's r^x and S^x.
- **`casscf_cubic_response`**, on every GPU under the manager's lock:
  z^x by `fb_mcscf::cubic::response` (eq. zx, bphi or bdw), every column's
  unreduced residual gated under τ as the Hessian's CP columns are; then
  k = 2 by `fb_mcscf::cubic::k2` at a run of first-order densities from
  `fb_mcscf::cubic::densities` (each 𝔡^z plus `(𝔡_I + 𝔡_z) ∘ τ^z`), k = 1
  by `cubic::k1` and k = 0 by `cubic::k0` and
  `fb_mcscf::fourth_derivative`, with eq. elim's terms by
  `cubic::rotation` and eq. dw's by the dynamic body. It reads `eri`,
  `casscf_response`, `df_hessian`'s first-order stacks and
  `casscf_hessian_response`'s λ^x.
- **`casscf_cubic_roots`**, at dynamic weights: each root's D_xyz E_s and
  path scalars.
- **`cubic`**, `Cubic<Casscf>`, on gpu0 under its lock: the four groups'
  sum (eq. dw's at dynamic weights), its largest asymmetry and largest sum over the atoms on an index,
  the symmetrized tensor and the normal-mode constants
  (`fb_recipes::harmonic::cubic`'s `symmetrize`, `sum_rule` and
  `to_modes`), at the `hessian` step's harmonic analysis.

Each body is `fb_mcscf::df_cubic`'s, the step its wrapper
([`step.md`](step.md), "The step's side and the method crate's").
State-specific no z^x is solved, no `casscf_response` is planned, and
`casscf_cubic_response`'s k = 2 runs at `∂_λ 𝔡_I·λ^z + 𝔡_I ∘ τ^z`.

## Config

| Key | Default | Meaning |
|---|---|---|
| `[cubic]` beside `[casscf]` | | The cubic of one root, `Cubic<Casscf>`'s table: `load` and `write` its files, `cubic.npy` and `cubic.json`, written by default ([`step_files.md`](step_files.md), "Files") |
| `[cubic] root` | 0 | The root; past the last, or other than a `[hessian] root` or `[gradient] root` beside it, is `InvalidConfig` at its line, and so is the key beside any method but `[casscf]` |
| `[cubic] terms` | `false` | Write the four groups beside their sum, `cubic_e3.npy` to `cubic_e0.npy`, and their norms in `cubic.json`'s `terms` |
| `[df_cubic]`, `[casscf_cubic_response]` | | Each step's table, `load` and `write` alone, its files off by default; at dynamic weights `[casscf_cubic_response] load`, whose z^x no file holds, is refused, and so is `[casscf_cubic_roots] load`, a step with no files, each `InvalidConfig` naming its key |

The chain is the Hessian's with its products kept: the cubic's steps
request of `casscf_hessian_response` its λ^x and of `df_hessian` its
first-order stacks, and the ceiling on `[casscf] response_tolerance`
("The residuals"). Refused in the one shape
([`derivatives.md`](derivatives.md), "The refusal"), each naming what it
found: a multiplicity above 1 beside every method but `[nevpt2]` and a
basis past
`EriManager::cubic_reach` (`Unsupported`); `[rasscf]`, a method with no
third derivative (`InvalidConfig`); an eliminated pair under 1e-8
hartree apart, a mixing rate above 1 per bohr ("The pair bound"), two
converged dynamic weights that agree, and the Hessian's own refusals.
`cubic.json` holds `asymmetry`, `sum_rule`, `max_abs`, `normal_modes`
and, under `terms`, `terms`, as the DF-RHF cubic's
([`cubic.md`](cubic.md), "What a run writes"), with `root`,
`response_residual` (the CP columns' and z^x's largest unreduced
residual), `residual_estimate` ("The residuals"' S), the weights, z^x's
products, and the block's φ and χ beside an eliminated pair. What it
says of z^x and z a state average's response keeps in
`casscf_cubic_response.json`, so past `[casscf_cubic_response] load` the
record is the writing run's.

## What it holds

Each step's `mem_budget` declares it ([`design.md`](design.md), "What it
holds"), from `fb_mcscf::df_cubic`'s layouts:

| What | Size, doubles | Where |
|---|---|---|
| z^x | `n_param 3 n_atom` | Host heap, whole, as the Hessian's λ^x; a block of columns on the device, the Hessian's batch |
| The first-order densities 𝔡^z | `n_act⁴ + n_mo²` and a first-order store a coordinate | A run of coordinates at a time on the device, the widest within `[eri] mem_per_gpu`, as the Hessian's runs of atoms |
| The k = 1 products 𝒜^z λ^y | `n_param` a pair | Never whole: a run of z against every y, dotted at once |
| The four groups' accumulators | `(3 n_atom)³` each | Host heap; k = 3's kernel accumulators on every GPU in the step's scratch (`EriManager::cubic_scratch`), as the DF-RHF cubic's |

Measured: [`measured/casscf_cubic.md`](measured/casscf_cubic.md).

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"); each issue's own
row is its Acceptance. S is "The residuals"' estimate: at a directional
reference the run's own, and at the harness the solves' share alone, its
max|H| term, at the case's τ and ‖g‖ and the harness's dense A's ‖A⁻¹‖.

| Held | Bar | From | Issue |
|---|---|---|---|
| Eqs. sa, zx, dw, bdw, elim, bphi, fit3 and wz on seeded models against a Richardson third difference | twice the ladder's spread `\|R(h) − R(2h)\|` plus R(h)'s rounding bound at ε | the difference's truncation and rounding | #4726 |
| The models without eq. elim's terms, or without eq. bphi's source | off by more than a thousand times that bar | the term is what the case tests | #4726 |
| Each piece against the harness's arrays | twice the array's recorded error bar, a Richardson estimate from at least three steps with the ratio check | the fixture's own error | #4727, #4728, #4732, #4734, #4736, #4737, #4738, #4740, #4741, #4744, #4745, #4746, #4748 |
| z^x against the harness's | twice its error bar plus `‖A⁻¹‖ τ` | the solve's residual | #4739, #4749 |
| The total, each case, against #4729's directional references | twice the reference's error bar plus S | the reference's own error; the solves at first order | #4747, #4751, #4753, #4754, #4755 |
| Equal weights without eq. elim's terms; dynamic weights with W‴ = 0 | misses by more than ten times the bar | the term is what the case tests | #4754, #4755 |
| A chain run of each example against the body's committed total, both at `conv_tol_grad` 1e-10 and τ 1e-11 | 1e-9 of the largest element | two independently converged solves: their difference is absolute and first order in τ + ‖g‖ whatever the tensor's size, the bar relative, so a small tensor's example needs the tighter solves | #4750, #4752, #4755, #5469 |
| The normal-mode constants against the tensor transformed in numpy | 1e-12 relative | one gemm's rounding | #4750 |

## What the equations were checked against

Before any code, `tests/pytest/test_casscf_cubic_formula.py` evaluated
the notes' checked equations literally on seeded models and compared
each with a Richardson-extrapolated central third difference (h = 5e-3)
of the model's exact quantity:

| Checked | Model | Found |
|---|---|---|
| Eq. sa with eq. zx, fixed weights (0.5, 0.3, 0.2) | three roots whose energies are quartic in three coordinates and four parameters, root 0 at the stationary point of F, along twelve directions | 1.1e-10 against a bar of 2.7e-8, of `max\|E\|` = 0.34 |
| Eq. dw with eq. bdw, β = 0.5 and 1 | the same, `w_r = exp(β q_r·E) / 3` | 1.4e-10 and 1.8e-9 |
| Eq. elim with eq. bphi | a block of three equal-weight roots beside one outside, root 0 the block's eigenvalue | 2.4e-8 against 7.5e-7; 1.3 without eq. elim, 3.9e-2 without eq. bphi |
| Eq. fit3 | a fitted pair whose T and M are cubic in one coordinate | 2.0e-8, of a value 1.1 |
| Eq. wz | a two-electron energy over the symmetric connection and a rotation, linear in S^xy | 1.6e-6, of a value 20 |

Not checked by them: eq. exyz and the jets with ε on a molecule, which are
eq. master written out, and which the harness checks (#4733); translational
invariance, which the models do not have; batches, runs and GPUs, which
are the pieces' own cases.

## Out of scope

Multiplicity above 1 and `[rasscf]` until the
Hessian takes them, [the NEVPT2 cubic](nevpt2_cubic.md), a semi-numerical cubic,
conventional ERIs, and anharmonic frequencies past the cubic force
constants.
