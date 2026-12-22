# Rust rebuild: the DF-MP2 Hessian

This page is the design of record for `[mp2]` with `[hessian]`, the
analytic nuclear Hessian of the closed-shell DF-MP2 energy at a converged
DF-RHF, frozen core included, over the SCF's own fit, with its harmonic
frequencies and IR intensities. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was: it fixes the formulation, every
first-order quantity and its normalisation, the steps and what each
holds, and the bars. It keeps what spans the pieces; each piece's spec
is its own rustdoc page. Each rule it states has a row in
[`rules/mp2.md`](rules/mp2.md), "The DF-MP2 Hessian".

## The decisions

| Question | Decision | Why |
|---|---|---|
| The formulation | The 2n+1 form: the second derivative of the gradient's Lagrangian along the first-order orbital response U^x of the DF-RHF Hessian's CPHF and the first-order amplitudes, at the zeroth-order z and W. No `M z^x = …` is solved and no derivative of the CPHF's operator is applied to z | z^x enters only through `z^x·(M U^y − B^y)`, the CPHF's residual, so it drops at a converged U; the U^x the DF-RHF Hessian already solves is all the response it needs |
| The CPHF's tolerance in this chain | The chain's readers of `hessian_response` request a ceiling of 1e-10 of it, which lowers `[scf.response] tolerance`'s default from the DF-RHF Hessian's 1e-6 to 1e-10, a set value kept ([`step.md`](step.md), "Demands and requests") | Dropping z^x leaves the form first order in the CPHF's residual ("The bars"): at 1e-6 the dense check moves the dipole derivative by 1.2e-7 e, past the 1e-8 bar `hessian.md` holds it to |
| The fit's gauge | The Hessian's parts are written with `r^x = L⁻¹ (T^x − M^x c)`, [`hessian.md`](hessian.md)'s, the fit's whole response; the half-gauge `B^[x]` enters only the first-order integrals `(ia\|jb)^x` the amplitudes read | In the half gauge the explicit part's separable terms are ±1.2e4 hartree/bohr² and the amplitudes' part ±185 on a water whose Hessian is 0.72: the metric's `L⁻¹ M^x L⁻ᵀ` is large where `r^x` is not. In r^x every part is under 1 |
| A perturbation | Generic: a first-order `B_ia` and the first-order Fock matrix's active-occupied and virtual blocks. A nuclear coordinate and a field component are its two cases | One response phase and one loop serve the Hessian and the dipole derivative; a field has no derivative integrals and no fit response, only rotations |
| The field's slot in the dipole derivative | The second perturbation: `H_(x, F_c)`, x a nuclear coordinate. No response phase runs for a field in the dipole derivative, and its amplitudes' part is zero; the polarizability, both slots a field, takes one response phase over the three components ("The polarizability") | The element is symmetric in its two slots at exact amplitudes and U, and at a CPHF residual the two agree too (the dense check, 2e-15). With the field second, its first-order amplitudes and Γ never enter: the response part reads the field's U^F, μ, G(D^F) and one `lambda` call's K^F beside the nuclear stacks, where the field first would cost three more response phases and the amplitudes' part's `fit` and pass two |
| What outlives a batch of atoms | Host stacks of at most `n_mo² × 3 n_atom`, and the Hessian's rows | Nothing of `3 n_atom × n_aux n_act n_vir` is held: a batch's first-order Γ is contracted at once through the gradient's calls |
| The steps after the gradient's chain | `one_electron_hessian` and `df_hessian` over MP2 (`OneElectronHessian<Mp2>`, `DfHessian<Mp2>`), `mp2_hessian_amplitudes`, `mp2_hessian_response` and `hessian` over MP2 (`Hessian<Mp2>`), after `hessian_response`; `response_hessian` does not run | The explicit part is `df_hessian`'s at the relaxed densities and the total Γ, a store of k = `n_mo` columns, MP2's hook of it ([`derivatives.md`](derivatives.md), "The Hessian's steps"); the RHF's response is in the Lagrangian's terms |
| The cost | About `3 n_atom` times the MP2-specific part of a gradient, stated and not tuned, and a derivative J/K at P's two factors of `n_mo` columns once, a walk a block of their columns where the ERI buffer does not hold them whole | Each perturbation runs a density phase and the gradient's three-index contraction once; the response part's derivative integrals at P are one walk over every coordinate; performance is a later milestone (#2635 measures it) |
| The reference | A Richardson central difference of the dense analytic gradient and relaxed dipole (`steps/tests/data/mp2_hessian_dense.py`), generated and committed by #2624 | The installed PySCF has no analytic DF-MP2 gradient or Hessian ([`mp2_gradient.md`](mp2_gradient.md), "The bars"); the dense gradient is held to that page's Richardson references |

## The equations

### Conventions

Everything is in the conventions of [`mp2_gradient.md`](mp2_gradient.md),
"Conventions", and [`hessian.md`](hessian.md), "The equations": c a
frozen orbital, i, j, k active occupied, o any occupied, a, b virtual,
p, q, r, s any orbital, P, Q aux; M = (P|Q) = L Lᵀ; `T_P,pq` the unfitted
three-index integrals in the MO basis, B = L⁻¹ T and c = M⁻¹ T = L⁻ᵀ B;
G = J − ½ K over the fit. ε, t, T̃, Γ, P (with its blocks P_ij, P_ab,
P_cj and z), Y and W are the gradient's. Coordinates x and y are
[`hessian.md`](hessian.md)'s `3 A + k`, or a field component.

**Fixed-orbital derivatives** carry brackets: for an AO matrix A,
`A^[x] = Cᵀ (∂A/∂x) C` and `A^[xy]` at the converged C, and for the
three-index integrals `T^[x]` and `T^[xy]`. With `m^x = L⁻¹ M^x L⁻ᵀ`:

```text
r^x  = L⁻¹ (T^[x] − M^x c)                 the fit's whole response, hessian.md's
B^[x] = r^x + ½ m^x B                       the half gauge: (pq|rs)^[x] = B^[x]·B + B·B^[x]
```

**The orbitals move along a linear path**, C (1 + U), U = Σ_x ξ_x U^x,
with no second-order U. For an MO matrix the first and mixed derivatives
along it are

```text
Ã^x  = A^[x] + U^xᵀ A + A U^x
Ã^xy = A^[xy] + rot^xy(A),  rot^xy(A) = U^xᵀ A^[y] + A^[y] U^x + U^yᵀ A^[x] + A^[x] U^y + U^xᵀ A U^y + U^yᵀ A U^x
```

and the same per aux index for a three-index quantity.

### The Lagrangian

The gradient's Lagrangian at fixed amplitudes, z and W is

```text
L = Σ_pq D̄_pq h_pq + Σ_pqrs Γ4_pqrs (pq|rs) − Σ_pq W_pq (S_pq − δ_pq) + V_nn
D̄ = 2 · 1_occ + P                                         the relaxed density, MO basis
Γ4 = Γ4ˢᵉᵖ + Γ4ⁿˢ
Γ4ˢᵉᵖ: 2 at (oo|o′o′), −1 at (oo′|oo′), 2 P_pq at (pq|oo), −P_pq at (po|qo)
Γ4ⁿˢ:  2 T̃_ij^ab at (ia|jb)
```

each Γ4 symmetrised over p ↔ q, r ↔ s and the two pairs, the
two-electron part over the fit, `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`. Its value
is E_scf + E_corr, its partial derivative in x is the gradient of
[`mp2_gradient.md`](mp2_gradient.md), "The gradient", and it is
stationary in every orbital variation, unitary or not, exactly when

```text
W = h D̄ + 2 Σ_Q B_Q Λ_Q,       Λ_Q,pq = Σ_rs Γ4_pqrs B_Q,rs
```

is the gradient's W: that is what fixes z and W, and the dense check holds
it ("What the equations were checked against"). Λ is the gradient's
three-index weight in the MO basis: its `ia` block is Γ for the MP2 part.

### The first-order response

**U^x's blocks**, every orbital pair, the CPHF's unchanged
([`hessian.md`](hessian.md), "The equations"):

```text
B^x_ai = −F^[x]_ai + ε_o S^[x]_ai + G(D_S^x)_ai,    M U^x_vo = B^x            the CPHF, over every occupied orbital
U^x_ov = −U^x_voᵀ − S^[x]_ov
U^x_oo′ = −½ S^[x]_oo′ within the frozen block and within the active block
U^x_vv  = −½ S^[x]_vv
U^x_cj  = (F^[x]_cj + G(D^x)_cj − ε_j S^[x]_cj) / (ε_j − ε_c),    U^x_jc = −U^x_cj − S^[x]_cj
```

F^[x] is the skeleton Fock derivative at fixed D, D_S^x = 2 C_o S^[x]_oo
C_oᵀ, and `D^x = D_U^x − D_S^x` the total first-order HF density; it does
not depend on how the occupied block is split, so the frozen-active block
is formed after the CPHF from it. **The first-order Fock matrix** is then

```text
F̃^x = F^[x] + G(D^x) + U^xᵀ ε + ε U^x
```

whose virtual-occupied and frozen-active blocks are zero (the CPHF and the
block's formula), and whose active-occupied and virtual blocks are not
diagonal. **The first-order `B_ia`**, for the amplitudes, and the r-gauge
one, for the Hessian's parts:

```text
B̃^x = B^[x] + U^xᵀ B + B U^x           β^x = r^x + U^xᵀ B + B U^x = B̃^x − ½ m^x B
```

**The non-canonical first-order amplitudes**, the derivative of
`(ia|jb) = R′(t, F)` with F the Fock blocks:

```text
(ia|jb)^x = Σ_Q (B̃^x_Q,ia B_Q,jb + B_Q,ia B̃^x_Q,jb)
R′(t, F)_ij^ab = Σ_k (F_ik t_kj^ab + t_ik^ab F_kj) − Σ_c (F_ac t_ij^cb + t_ij^ac F_cb)
t^x = [(ia|jb)^x − R′(t, F̃^x)] / Δ_ij^ab,    T̃^x = 2 t^x − t^x with a ↔ b
```

with F̃^x's active-occupied and virtual blocks, its diagonal included.
**The first-order densities**, each bilinear form of the gradient's at
one first-order factor:

```text
Γ^(x)_t = Σ_jb T̃^x_ij^ab B_Q,jb
Γ^(x)   = Γ^(x)_t + Σ_jb T̃_ij^ab β^x_Q,jb  =  Σ T̃^x B + Σ T̃ B̃^x − ½ m^x Γ
P^(x)_ij = −2 Σ_kab (t^x_ik^ab T̃_jk^ab + t_ik^ab T̃^x_jk^ab)
P^(x)_ab =  2 Σ_ijc (t^x_ij^ac T̃_ij^bc + t_ij^ac T̃^x_ij^bc)
```

The response phase (#2628) takes `B̃^x` and F̃^x's two blocks, and gives
`Σ T̃^x B + Σ T̃ B̃^x`, P^(x)_ij and P^(x)_ab; the `−½ m^x Γ` is the
step's, one `n_aux²` product a coordinate on the zeroth-order Γ.

**A field** F_c is a perturbation with `h^[F] = μ_c` (the dipole integrals
about the origin, `h += F·r`), `S^[F] = 0`, `T^[F] = 0` and `M^F = 0`: its
`B̃^F` and `β^F` are rotations alone. Its CPHF column is the dipole's
`Z^c` of [`hessian.md`](hessian.md), "Intensities", up to the sign of its
right-hand side: `U^F_vo = −Z^c`.

### The Hessian

The 2n+1 form is the mixed second derivative of L along the path, the
amplitudes moving at first order, z and W fixed:

```text
H_xy = Σ D̄ h̃^xy − Σ W S̃^xy + Σ Γ4 (pq|rs)~^xy + V_nn^xy + 2 Σ T̃^x (ia|jb)^y + Σ P^(x)·F̃^y
```

the last two the amplitudes' terms, `∂²L/∂t∂ξ` at t^x (the amplitudes are
solved exactly, so `t^x·L_tt·t^y` folds into them). It is symmetric in x
and y at exact amplitudes and U. Written in r^x and β^x it splits into
three parts, each well scaled, as the steps form them:

```text
H = H_explicit + H_amplitudes + H_response
```

**The explicit part**, `one_electron_hessian`'s and `df_hessian`'s over
MP2 and the metric's term in MP2's `hessian` sum: every fixed-orbital
second derivative at the relaxed densities and the total Γ.

```text
H_explicit = Σ D̄ h^[xy] − Σ W S^[xy] + V_nn^xy
           + 2 Σ_Q,pq (L⁻ᵀ Λ)_Q,pq T^[xy]_Q,pq − Σ_PQ M^xy_PQ (L⁻ᵀ G_Λ L⁻¹)_PQ
           + 2 Σ_Q,pqrs Γ4ˢᵉᵖ_pqrs r^x_Q,pq r^y_Q,rs
G_Λ,QR = Σ_pq Λ_Q,pq B_R,pq
```

The second line is [`hessian.md`](hessian.md)'s explicit pass and
`Σ W d²(P|Q)` at the gradient's total Γ and W_PQ: in the AO basis
`L⁻ᵀ Λ` is the gradient's store against its two factors and its Coulomb
pairs ([`mp2_gradient.md`](mp2_gradient.md), "The store"), and
`L⁻ᵀ G_Λ L⁻¹` its W_PQ. The third is the cross terms over two sides
(#2629), each a slab fitted with M⁻¹ with its two factors and its fitted
Coulomb pair: `(c = L⁻ᵀT, C_occ, C, (d, D))` and
`(L⁻ᵀ T D̄, C_occ, C D̄, (d′, D + 2 P_AO))`, `d′ = d + 2 (d_rel − d)` by
linearity. They are Gram products of r^x over the sides' columns as
[`hessian.md`](hessian.md)'s are over the occupied pairs, the DF-RHF
Hessian the case where one side is the other at k = `n_occ`. Not the
gradient's store `L⁻ᵀ(T D̄ − 2Γ)`: the MP2 pair term `Γ4ⁿˢ` in it has no
cross term here, its r^x r^y product being in the amplitudes' part,
through Γ^(x).

**The amplitudes' part**, `mp2_hessian_amplitudes`: the first-order Γ
against every coordinate's derivative integrals with the fit's response.

```text
H_amplitudes = 4 Σ_Q,ia Γ^(x)_Q,ia r^y_Q,ia + 2 Σ_QR m^y_QR Σ_ia B_Q,ia Γ^(x)_t R,ia
```

Row x of it is the gradient's three-index contraction at one first-order
Γ. With `r^y = L⁻¹ T^[y] − m^y B`, it is

```text
H_amplitudes = 4 Σ (L⁻ᵀ Γ^(x))·T^[y] + Σ_PQ M^y_PQ Ω^(x)_PQ
Ω^(x) = L⁻ᵀ (−2 (Γ^(x) Bᵀ + B Γ^(x)ᵀ) + (B Γ^(x)_tᵀ + Γ^(x)_t Bᵀ)) L⁻¹,   (Γ Bᵀ)_QR = Σ_ia Γ_Q,ia B_R,ia
```

the first term `L⁻ᵀ Γ^(x)`, back-transformed by
`EriManager::lambda`'s factors, and `three_center` against every atom's
`(mn|P)^y`; the second the fit's weight Ω^(x), `n_aux²`, against M^y on
the host. Both are one fit on gpu0 a coordinate: `L⁻ᵀ` on Γ^(x)'s
`n_act n_vir` columns, and Ω^(x) as `L⁻ᵀ Y L⁻¹` of one `n_aux²` product
Y over two gemms of `n_act n_vir` columns, B and Γ being every
coordinate's, where a fit of the six blocks `[Γ^(x), R, Γ]` against
`[−4 B, 2 B, −2 B̃^x]` solved all six and multiplied three (#2745). It
is not symmetric alone; with the response part it is.

**The response part**, `mp2_hessian_response`: every term with U, from
the stacks.

```text
H_response = 4 Σ Γ^(x)·(U^yᵀ B + B U^y)_ia + Σ P^(x)_ij F̃^y_ij + Σ P^(x)_ab F̃^y_ab
           + Σ D̄ rot^xy(h) − Σ W rot^xy(S) + 2 Σ Λ · rot^xy(L⁻¹ T)
           + 2 Σ Γ4ˢᵉᵖ (β^x β^y − r^x r^y)
```

`rot^xy(S)` takes the unit matrix for the MO overlap. Not every term is
a contraction of zeroth- and first-order stacks as written: the cross
pieces `r^x ρ^y + ρ^x r^y` of `β^x β^y − r^x r^y`, `ρ^y = U^yᵀ B + B U^y`,
carry the fitted derivative integrals, the fit's response in them, at the
MP2 density P. The step computes the same part rewritten, with
`δ^x X = U^x X + X U^xᵀ`, `δ^xy X = U^x X U^yᵀ + U^y X U^xᵀ`, D = 2·1_occ
and E = diag ε:

```text
H_response = 4 Y^(x)·[U^y]_{:,act+vir} + P^(x)_ij·F̃^y_ij + P^(x)_ab·F̃^y_ab
           + δ^xy D̄·E − δ^x W·S^[y] − δ^y W·S^[x] − δ^xy W·1
           + δ^y D̄·F^[x] + δ^x D̄·F^[y]
           + δ^y D·G^[x](P) + δ^x D·G^[y](P)
           + 4 U^x·Zns^y + 4 U^y·Zns^x + 4 (K^x·U^y_v + K^y·U^x_v)
           + δ^x D̄·G(D^y) + δ^y P·G(D^x) + δ^xy D·G(P)
```

each term a trace of two `n_mo²` matrices:

- Y^(x) is the gradient's four Y at Γ^(x) (`EriManager::lambda`'s two
  passes in `mp2_hessian_amplitudes`), the first line's `Γ^(x)·rot^y(B)`.
- F̃^y's blocks, S^[y], the skeleton F^[y] and G(D^y) are
  `hessian_response`'s stacks in the MO basis, with U^y (#2625). The
  one-electron h^[y] enters only through F^[y]: the separable part's
  U-rotated two-electron terms at fixed integrals' first derivative fold
  into it at D, and into `G^[x](P)` at P.
- `G^[x](P)` is the fixed-orbital derivative of `J − ½ K` over the fit at
  P, the fit's response included: one `EriManager::jk_derivative` at the
  two factors `L = C`, `R = ½ C P` (#2711).
- `Zns^y_rp = Σ_Q,q (L⁻¹ T^[y])_Q,rq Λns_Q,pq` is the store of Γ alone,
  Λns being Γ on the `ia` and `ai` blocks, against the derivative
  integrals with one orbital index open (#2630's `lambda_derivative`
  over `(L⁻ᵀ Γ, C_vir, C_act, 1)`); K^x the rotated stack of
  `mp2_hessian_amplitudes`, the MP2 part of `Σ Λ·(U^xᵀ B U^y)`.
- `G(D^y)`, the zeroth-order `G(P)` (`mp2_response`'s, at the relaxed
  density) and the MO-basis D̄, W and P against U: the separable part's
  U^x U^y terms, [`hessian.md`](hessian.md)'s `G(D_U)` terms at D̄.

`steps/tests/data/mp2_hessian_response_check.py` rebuilds every element of
the dense script's response part from these quantities ("What the
equations were checked against").

**The sum rules.** Every term is translationally invariant, so
`Σ_A H_(3A+k),y = 0` per axis; the dense check finds it at 3e-12.

### The dipole derivative

The same mixed derivative at a field component c and a coordinate x, with
`h^[F_c x] = ∂μ_c/∂x` (the dipole integrals' derivative) and every other
mixed integral zero:

```text
∂μ_c/∂x = Z_A δ_kc − H_(F_c, x)
```

about the xyz frame's origin, as [`hessian.md`](hessian.md),
"Intensities", has it. **The field is the second perturbation**:
`H_(F_c, x) = H_(x, F_c)`, the element being symmetric in its slots at
exact amplitudes and U and, the CPHF's residual entering through
`z^x·r^F + z^F·r^x` either way, at a residual too
(`mp2_hessian_dense.py --slots`). With the field second:

- the explicit part is `Σ D̄ ∂μ_c/∂x`, `fb-integrals-host`'s dipole
  gradient at D_rel, every other mixed integral and `r^F` being zero;
- the amplitudes' part is zero, `T^[F]` and `M^F` being zero, so the
  field's first-order amplitudes, Γ^(F), P^(F) and Y^(F) do not enter it;
- the response part is its eight terms at y = F_c: x's stacks against the
  field's U^F, `F^[F] = μ_c`, G(D^F), F̃^F's two blocks and its rotated
  stack K^F, with `S^[F]`, `Zns^F` and `G^[F](P)` zero.

The three field columns are solved in the CPHF's last batch, as the DF-RHF
Hessian solves Z^c, and their densities join that batch's pass for G(D^x);
`hessian_response` keeps U^F, `Cᵀ μ_c C` and G(D^F) whole in the MO
basis, the frozen-active block of U^F by the stacks' formula at
`S^[F] = 0`. `mp2_hessian_amplitudes` forms K^F, one `lambda` a
component. The IR intensities follow from it as
[`hessian.md`](hessian.md), "Intensities", says.


### The polarizability

The static polarizability is the same element with both slots a field,

```text
α_cd = ∂μ_c/∂F_d = −H_(F_d, F_c)
```

in bohr³, the relaxed DF-MP2 dipole's response to a uniform field (#2741).
With the second slot a field the explicit part is zero (`h^[FF]`,
`S^[FF]`, `T^[FF]` and `r^F` are) and so is the amplitudes' part
(`r^F = m^F = 0`), so α is the response part's eight terms at x = F_d,
y = F_c. Unlike the dipole derivative's, its first slot is a field too,
and the terms' `Y^(x)·U^y` and `P^(x)·F̃^y` read the field's own
first-order amplitudes: after the last batch `mp2_hessian_amplitudes`
forms `B̃^F = U^Fᵀ B + B U^F` (`B^[F]` zero) and F̃^F's two blocks as a
coordinate's, runs one response phase over the three components, cut
from the grant a batch's first-order `B_ia` leaves, and forms each one's
P^(F)_ij, P^(F)_ab and `Y^(F)` at `Γ^(F) = R^F`; no `fit`, pass two or
Ω runs for a field, its row of the amplitudes' part being zero. The three
columns join the stacks' last, and `mp2_hessian_response` forms the
`3 × 3` block of the field's rows against its columns beside the dipole
derivative's. MP2's `hessian` keeps each pair's mean: the element is
symmetric at exact amplitudes and U, and its asymmetry is the solves'
residuals at first order.

No DF-MP2 polarizability is in PySCF, so the reference is a finite field
of PySCF's DF-MP2 relaxed dipole over the same basis and fit
(`steps/tests/data/mp2_polarizability_reference.py`, "The bars").
## Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

After the gradient's chain ([`mp2_gradient.md`](mp2_gradient.md),
"Steps"), its `mp2` among it, which takes the energy from
`mp2_density`'s walk and alone writes `mp2.json` and
`pair_energies.npy`, and `hessian_response`:

```text
scf ─ mp2_pairs ─ mp2_density ─ mp2_lagrangian ─ mp2_response ─ df_gradient ─────┬─ mp2_gradient ───────────┐
scf ─ hessian_response ──────────────────────────────────────────────────────────┤                          │
                                                                                 ├─ df_hessian ─────────────┤
                                                                                 └─ mp2_hessian_amplitudes ─┴─ mp2_hessian_response ─ mp2_hessian
```

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `hessian_response` | As in the DF-RHF Hessian, plus, when the plan asks: S^[x], the skeleton F^[x] and G(D^x) whole in the MO basis for every coordinate, the frozen-active block of U^x, and for the three field columns U^F, `Cᵀ μ C` and G(D^F) whole | U^x and the stacks, host | #2625, #2636 |
| `one_electron_hessian` | `OneElectronHessian<Mp2>`, the one blanket impl: the one-electron second derivatives at `densities`' D_rel and W, and V_nn's, contracted from `hessian_shell`'s store on the host pool | Four of H_explicit's terms | #2632, #3935, #3954 |
| `df_hessian` | `DfHessian<Mp2>`, the one blanket impl over MP2's hook: the explicit pass over MP2's `df_gradient`'s store and Coulomb pairs `(d, D_rel)` and `(d_rel − d, D)`, D_rel `densities`' gpu0 copy, and the cross terms over the sides `(c = L⁻ᵀT, C_occ, C, (d, D))` and `(L⁻ᵀ T D̄, C_occ, C D̄, (d′, D + 2 P_AO))`, which MP2's `df_gradient` fits beside S⁰ in its one `fit` call and keeps where the Hessian's sum requests them, on every GPU; M¹ gathered from `hessian_shell` | H_explicit's three-center and two cross terms | #2626, #2629, #2632, #3829, #3954 |
| `mp2_hessian_amplitudes` | For each batch of atoms: `B̃^x` (#2627's fitted derivative integrals plus the rotations, two `EriManager::transform` calls at rotated factors), the response phase (#2628), `− ½ m^x Γ`, then Γ^(x) through `lambda`, the step's fit on gpu0 and `three_center`; after the last, the field's K^F, then its three components' response phase, P^(F) and Y^(F) | H_amplitudes; P^(x)_ij, P^(x)_ab and the first-order Y, host stacks, the field's three columns last | #2627, #2628, #2631, #2741 |
| `mp2_hessian_response` | #2630's call over the store of Γ alone and the derivative J/K at P (#2711), each a run of atoms at a time and carried to the MO basis on gpu0; each coordinate's U^x against D̄, W, P and `G(P)` by gemms on gpu0; the terms' traces on the host. No linear system | H_response, by term | #2630, #2633, #2711 |
| `hessian`, `Hessian<Mp2>` | A host step and gpu0's eigensolve, the one Hessian sum over MP2's hook, `HessianHook` ([`derivatives.md`](derivatives.md), "The Hessian's steps"): the metric's term `Σ W_PQ d²(P\|Q)` at `df_gradient`'s W_PQ on the host pool, the sum, its explicit part eight pieces, its asymmetry and symmetrised form (`fb_integrals_host::df_hessian`'s `sum`, `symmetrize` and `sum_rule`, the DF-RHF Hessian's), the dipole derivative (the nuclei's charges, the explicit part at D_rel on the host pool and `mp2_hessian_response`'s field column) and the polarizability (its field rows), both `df_hessian::relaxed_dipole`, the frequencies and intensities | `hessian.npy`, `hessian.json` | #2634, #2636, #2741, #3830, #3937 |

## Config

`[mp2]` with `[hessian]` is the chain above, with `hessian_shell`
and `mo_store` before `hessian_response`; with `[scf.stability]`, the SCF's
stability check too. It reads `[mp2]` and `[mp2_response]`
([`mp2_gradient.md`](mp2_gradient.md), "Config"), `[hessian]`'s `terms`,
and the tables of the steps it shares with the DF-RHF Hessian,
`[scf.response]`'s `tolerance`, `max_iterations`, `mo_store_product` and
`explicit_orbital_hessian` and `[hessian_shell]`'s `one_electron_bytes`
([`hessian.md`](hessian.md), "Config"); no new table, and no
`[gradient]`, whose `terms` the gradient's chain does not split here.

| Key | Default in this chain | Meaning |
|---|---|---|
| `[scf.response] tolerance` | 1e-10 | The CPHF's stopping rule, as in the DF-RHF Hessian; tighter by default here because the form is first order in its residual ("The bars"): `mp2_hessian_amplitudes` and `mp2_hessian_response` request the ceiling of `hessian_response`, with the whole stacks they read. One the table sets is kept: at τ the Hessian moves by up to 2.9e-2 τ an element, under the 1e-7 bar for τ up to about 3e-6 |
| `[scf.response] explicit_orbital_hessian` | on where the host holds it | The CPHF's products a pass over the explicit orbital Hessian's triangle ([`hessian.md`](hessian.md), "The explicit orbital Hessian"), as under `[scf]` with `[hessian]`: unset, setup turns it on where the triangle and the MO store fit the host cap together, else off, the products the store's; a plan the host cap refuses with it is refused, naming it and `mo_store_product`, the store's bytes and the cap ([`hessian.md`](hessian.md), "The CPHF's product from the MO store"). Set, it is kept. At 1e-10 the sweeps are the response phase, and the triangle's are the cheaper ([`measured/mp2_hessian.md`](measured/mp2_hessian.md), "What a run measured") |
| `[mp2] mem_per_gpu` | 2 GiB | The MP2 phases' grant on a GPU, `mp2_density`'s and the amplitudes' batch and phase ([`mp2_gradient.md`](mp2_gradient.md), "Config"). A plan a device cap refuses is refused, `Allocation`, never planned again ([`step.md`](step.md), "Planning is one pass"); unset, the refusal names the key and the most to set it to, `set [mp2] mem_per_gpu = N` or less, N the most of the default grant either phase takes less the bytes the plan is over, where N holds each phase's least (`fb_steps::run`). A plan at N may still be refused, naming the key again. Set, it is kept and a plan past the cap refused as any other |

Setup refuses what `[mp2]` with `[gradient]` and `[scf]` with `[hessian]`
refuse. `[hessian]`'s `load` and `write` are MP2's Hessian's, the one
sum's (`Hessian<Mp2>`, [`derivatives.md`](derivatives.md), "The
Hessian's steps"), and `[mp2_hessian]`, which held them, is refused by
name, `InvalidConfig`, the message naming `[hessian]`. A
`[scf.response] moment_derivatives` other than 1 is refused
`Unsupported`: no moment's derivative past the dipole's is formed. Each new
step has its `[<step>]` table of `load` and `write`; MP2's `hessian`
writes `hessian.npy` and `hessian.json` as the DF-RHF Hessian does
([`hessian.md`](hessian.md), "What a run writes"), with the Z-vector's
record `z_vector` beside the CPHF's, `terms` the three parts here
(`explicit`, `amplitudes`, `response`) and its `intensities`,
`dipole_derivative` and `polarizability`; MP2's `gradient` writes the gradient's two files
as under `[mp2]` with `[gradient]`, and the other steps' files are off by
default. Under this calculation `hessian_response`'s files also hold the
whole stacks, the frozen-active block and the field's three columns it
keeps for this chain's request, so a load of it resumes the chain past it
([`step_files.md`](step_files.md), "Files").

## What it holds

In doubles. s is a batch's atoms, `3 s` its coordinates; `n = 3 n_atom`.

| Step | On the host | On a GPU |
|---|---|---|
| `hessian_response` | Beside the DF-RHF Hessian's: S^[x], F^[x] and G(D^x), `3 n_mo² n`; the field's U^F, μ and G(D^F), `9 n_mo²` | A batch's stacks, `3 n_mo² · 3 s`, carried before the next |
| `df_hessian` | Reads MP2's `df_gradient`'s two slabs kept, `2 n_aux n_occ n_mo + n_aux n_act n_vir` each, holding the store and the sides c and `L⁻ᵀ T D̄`, and d and `d_rel − d`, `n_aux` each, charged there; its three terms, `n²` each, and `one_electron_hessian`'s four. A smaller footprint is #2696's follow-up | The explicit pass's and the cross terms' batches in the ERI buffer, a batch of columns at a time, one column a side at the least; on gpu0 M¹ and, kept by `df_gradient`, `C D̄` and D′ |
| `mp2_hessian_amplitudes` | The rows, `n²`; P^(x)_ij `n_act² (n + 3)`, P^(x)_ab `n_vir² (n + 3)`; the first-order Y, `n_mo (n_act + n_vir) (n + 3)`; the rotated stack with the field's, `n_mo n_vir (n + 3)` | A batch's `B̃^x` and Γ^(x), `3 s n_aux n_act n_vir` each, within `[mp2] mem_per_gpu` and the ERI buffer; the gradient's calls' batches |
| `mp2_hessian_response` | Seven stacks, `n_mo² n` each: U^x, `U^x D̄`, `U^x W`, `U^x P`, `G(P) U^x`, Zns^x and `G^[x](P)`, the first five with the field's three columns; the terms, `8 n²`, and the field's, `8 · 3 (n + 3)` | The two derivative calls' batches in the ERI buffer, the derivative J/K at P a block of P's factors' columns at a time, one column of each at the least (#2746); on gpu0 a run's `3 s` slabs and their MO images, `n_mo²` each, M¹ and the MO-basis D̄, W, P and `G(P)` |
| `hessian` | The sum, the dipole derivative and the polarizability, `n²`, `3 n` and 9 (the polarizability inline in its `Output`); D_rel, `n_ao²` | The harmonic analysis's eigensolve on gpu0 |

Nothing holds `3 n_atom × n_aux n_act n_vir`: a batch's first-order
`B_ia` and Γ are dropped once its rows and stacks are on the host.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

**The CPHF's residual is first order here.** z^x is not formed, and it
enters the exact Hessian through `−2 (z^x·r^y + z^y·r^x)`, r the CPHF's
residual: at most `4 max_x ‖z^x‖ τ` an element at a tolerance τ on each
column. The dense check measures the coefficient, giving every CPHF
column a residual of norm τ: the Hessian moves by 2.9e-2 τ and the dipole
derivative by 0.12 τ, the field's z^c being the larger. At 1e-10 that is
3e-12 hartree/bohr² and 1.2e-11 e, under the bars below by a thousand;
at the DF-RHF default 1e-6 the dipole derivative would be 1.2e-7 off,
past its 1e-8. The error is symmetric in x and y, so the asymmetry bar
does not see it.

| Held | Bar | From | Issue |
|---|---|---|---|
| The dense Hessian against a Richardson central difference (h = 1e-3, 2e-3 bohr) of the dense gradient; its dipole derivative against the same of the relaxed dipole | 1e-7 hartree/bohr²; 1e-7 e | the gradient's and the dipole's 1e-10 (the SCF at 1e-12 Eh and a commutator of 1e-11, the solves dense) over h | #2623 |
| The dense gradient against `mp2_gradient.json`'s Richardson gradient | 1e-7 hartree/bohr | that file's bar | #2623 |
| The asymmetry of the sum; its sum over atoms per axis | 1e-10 of max \|H\|; 1e-8 | each part's rounding, the amplitudes solved exactly; translational invariance | #2623, #2634 |
| The device Hessian against #2624's references | 1e-7 hartree/bohr² | the references' own error; the CPHF at 1e-10 through the first-order bound above | #2624, #2634 |
| The device Hessian's frequencies against #2624's references' | 1e-2 cm⁻¹ | the Hessian's 1e-7 through the mass-weighting | #2624 |
| The device dipole derivative against #2624's references; on the skew water, against the dense script's analytic one (`mp2_hessian_terms.json`) | 1e-6 e; 1e-8 e | the references' own error, the dense dipole's 1e-10 over h = 1e-3 bohr with the difference's residual truncation; the three solves' tolerances over the gap through dipole integrals of a few bohr, the bar [`hessian.md`](hessian.md) holds the DF-RHF dipole derivative to, the CPHF's first-order 1.2e-11 under it | #2636 |
| The IR intensities against #2624's | 0.1 km/mol | `2 K ‖∂μ/∂Q‖ δ(∂μ/∂Q)` at the dipole derivative's 1e-6 and the modes' turn by the Hessian's error, [`hessian.md`](hessian.md)'s intensities' row at ten times its Hessian's error | #2636 |
| The device polarizability on the skew waters against PySCF's (`mp2_polarizability.json`, a Richardson finite field of the DF-MP2 relaxed dipole at 1e-3 and 2e-3 a.u., `mp2_polarizability_reference.py`) | 2e-7 bohr³ | the reference's own error, under the 1e-7 its guards hold (its asymmetry and its gap to the same step at half the field, 8e-9 and 1e-8 measured); the fixtures' SCF commutator of 1e-10 through `16 ‖μ_vo‖² τ / λ_min²`, [`hessian.md`](hessian.md)'s estimate for the DF-RHF polarizability of this water, 2.4e-8; the CPHF and the Z-vector at 1e-10, first order in their residuals, under 1e-9 | #2741 |
| The dipole derivative's sum over atoms per axis, less the charge times the identity | 1e-8 e | translational invariance; the solves' tolerances over the atoms | #2636 |
| Each part on the device against the dense script's | 1e-9 of the part's largest element | the fit's solves at the JKFIT sets' conditioning, as [`hessian.md`](hessian.md)'s explicit terms | #2631, #2632, #2633 |

## What the equations were checked against

Before any code, every equation above was evaluated literally by
`steps/tests/data/mp2_hessian_dense.py`, a dense NumPy script over
PySCF's integrals and the SCF's own fit, on the gradient's skew water in
cc-pVDZ / cc-pVDZ-JKFIT with no, one and two orbitals frozen; its output
is `steps/tests/data/mp2_hessian_terms.json`. One run each:

| Checked | Found at 0, 1 and 2 frozen |
|---|---|
| L against E_scf + E_corr; E_corr against PySCF's `DFMP2`; W from the gradient's formulas against `h D̄ + 2 Σ_Q B_Q Λ_Q` | 1.6e-13, 4.3e-14 and 1.4e-14 Eh; under 1e-15 Eh; 2.1e-12 each |
| The dense gradient against `mp2_gradient.json` | 4.2e-10 and 4.3e-10 hartree/bohr (no case at two frozen) |
| The Hessian against the Richardson difference of the gradient (the plain differences 1.3e-6 apart) | 1.9e-9 each, hartree/bohr² |
| The dipole derivative against the Richardson difference of the relaxed dipole; its sum over atoms | 7.2e-9, 7.2e-9 and 7.3e-9 e; under 6e-14 |
| The sum's asymmetry over max \|H\|; the explicit part's; the amplitudes' and response parts' alone | 4.9e-15, 3.6e-15 and 6.6e-15; 3.8e-15 to 6.0e-15; 4.6e-2, 4.6e-2 and 4.0e-2 each, cancelling in the sum |
| The sum over atoms per axis | 3.3e-12 each |
| The three parts' sum against the compact form in the half gauge (`B^[x]`, `B^[xy]` with `k^xy = −½ m^xy + ⅜ {m^x, m^y}`), an independent gauge | 8.1e-12, 7.9e-12 and 1.4e-11 hartree/bohr² |
| A CPHF residual of norm τ on every column, no frozen core | Hessian 2.9e-2 τ, dipole derivative 0.12 τ, at τ = 1e-6, 1e-8, 1e-10 |
| The dipole derivative's element with the field the second perturbation against the first (`--slots`), exact and at a residual of 1e-6 a column; the amplitudes' part with the field second | 1.8e-15, 1.8e-15 and 3.6e-15 e of 8.67, and 1.8e-15, 1.8e-15 and 2.6e-15 at the residual; zero |
| The response part rewritten as `mp2_hessian_response` forms it (`mp2_hessian_response_check.py`) against the literal one; the `G^[x](P)` term alone | 1.8e-13, 1.0e-13 and 1.5e-13 hartree/bohr²; up to 5.6e-3 |

The parts' largest elements on the water: the explicit 0.27, the
amplitudes' 0.32, the response 0.77, the sum 0.72 hartree/bohr². In the
half gauge the same split gave ±1.2e4 inside the explicit part and ±185
between it and the amplitudes', which is "The decisions"' gauge row.

Not checked by it: anything about batches, blocks, layouts or GPUs, and
the `terms` split of the explicit part, which are the pieces' own cases.

## What a run measured

The Hessian's wall time at glycine, gly3 and gly5, by step and by scope,
and each change to its amplitudes' batch, fit and pass two and to its
CPHF, are in [`measured/mp2_hessian.md`](measured/mp2_hessian.md), "What a run
measured", held to no bar. What they decided:

- A task of the phase recomputes every row of the zeroth-order
  amplitudes, shared by its pass's perturbations, so the amplitudes take
  the batch whose phases make the fewest tasks, the wider on a tie.
- The amplitudes keep each coordinate's `L⁻ᵀ Γ^(x)` in its slab of the
  batch's R^x and run pass two once a batch, `EriManager::three_center`
  over the batch's stores, each a density of its own Γ, six a launch,
  each Γ a slab of the ERI buffer's batch, so a batch is a sixth as wide.
- **The response part's pairwise traces do not show.** The `terms`
  scope, `O(n_coord² n_mo²)` on the step's thread, is 2.68 s at gly3,
  0.2 % of the run; by that order about 17 s at gly5. Moving them to
  gpu0's BLAS is not yet worth it.
