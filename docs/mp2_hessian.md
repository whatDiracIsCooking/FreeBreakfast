# Rust rebuild: the DF-MP2 Hessian

This page is the design of record for `[mp2]` with `[hessian]`, the
analytic nuclear Hessian of the closed-shell DF-MP2 energy at a converged
DF-RHF, frozen core included, over the SCF's own fit, with its harmonic
frequencies and IR intensities. It is written before the code, as
[`mp2_gradient.md`](mp2_gradient.md) was: it fixes the formulation, every
first-order quantity and its normalisation, the steps and what each
holds, and the bars, and names the issue that builds each piece. It keeps
what spans the pieces; each piece's spec is its own rustdoc page. Each
rule it states has a row in [`rules/mp2.md`](rules/mp2.md), "The DF-MP2 Hessian".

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
| `[scf.response] explicit_orbital_hessian` | on where the host holds it | The CPHF's products a pass over the explicit orbital Hessian's triangle ([`hessian.md`](hessian.md), "The explicit orbital Hessian"), as under `[scf]` with `[hessian]`: unset, setup turns it on where the triangle and the MO store fit the host cap together, else off, the products the store's; a plan the host cap refuses with it is refused, naming it and `mo_store_product`, the store's bytes and the cap ([`hessian.md`](hessian.md), "The CPHF's product from the MO store"). Set, it is kept. At 1e-10 the sweeps are the response phase, and the triangle's are the cheaper ("What a run measured") |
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

`[mp2]` with `[hessian]` as it is on main at 7c3dca27, before the
dipole derivative's field columns (#2636): glycine, gly3 and gly5 in
cc-pVDZ / cc-pVDZ-JKFIT, the core frozen, `[hessian] terms = true` and
`sync_stages = true`, every other key at its default (the SCF converged
at its defaults, the CPHF at this chain's 1e-10), `[resources]` at
`host_task_threads = 4` and `host_compute_threads = 4`. The CUDA release
binary on the RTX 3080 (sm_86, 10 GB), `devices = [0]`, the card held
whole, one run each on 2026-12-05; not held to a bar. Times are each
step's `run` from `timing.json` and its share of execute mode's; the
steps' rows are those
`steps/tests/device/mp2_hessian_scopes_device.rs` holds. Bytes are the plan's,
from `budget.txt`, at 7c3dca27: #2666 has since packed `mp2`'s and
`mp2_density`'s scratch at one offset. gly5 is `tests/data/gly5.xyz`; glycine and gly3
are built from it: its first residue, or first three, and the
C-terminal OH of its fifth residue translated by the difference of the
two residues' carbonyl carbons (the odd residues share an orientation).
The DF-RHF Hessian beside each is `[scf]` with `[hessian]` on the same
binary, card and geometry at its defaults ([`measured/hessian.md`](measured/hessian.md),
"What a run measured", has gly5's, 267 s).

| | glycine | gly3 | gly5, an estimate |
|---|---|---|---|
| Atoms; nao / naux | 10; 95 / 465 | 24; 237 / 1163 | 38; 379 / 1861 |
| Frozen / active occupied / virtual | 5 / 15 / 75 | 13 / 37 / 187 | 21 / 59 / 299 |
| `mp2_hessian_amplitudes`' batch; its phase | 1 of 10 atoms; resident, blocks of 15, 30 perturbations a pass | 3 of 10 atoms; resident, blocks of 2, 1 perturbation a pass | 38 of 1 atom, at the settings below |
| CPHF sweeps; Z-vector sweeps | 21; 18 | 24; 20 | 25; not reached |
| Estimate | 9.6 s, its one batch the run | about 620 s, glycine's scopes scaled | about 8,600 s, its first batch times 38 |
| Execute mode | 9.56 s | 1189.45 s | not run |
| The DF-RHF Hessian, execute | 2.59 s | 35.76 s | 267 s |

| Step | glycine | | gly3 | | gly3's plan: host; device |
|---|---|---|---|---|---|
| `hessian_shell`, `scf`, `mo_store` | 0.27 s | 2.8 % | 2.32 s | 0.2 % | 0.41 GiB; the ERI buffer 1.74 GiB |
| The gradient's chain, `mp2_pairs` to `mp2_gradient` | 0.22 s | 2.3 % | 4.67 s | 0.4 % | 0.72 GiB, MP2's `df_gradient`'s 554 MiB the most; `mp2_density`'s 488 MiB of scratch |
| `hessian_response` | 1.86 s | 19.4 % | 46.68 s | 3.9 % | 128 MiB; 229 MiB of scratch |
| `mp2_df_hessian`, since `df_hessian` and `one_electron_hessian` over MP2 (#3954) | 1.88 s | 19.7 % | 32.79 s | 2.8 % | 365 KiB; 54 MiB of scratch |
| `mp2_hessian_amplitudes` | 4.15 s | **43.4 %** | 1091.87 s | **91.8 %** | **4.32 GiB**; **2.20 GiB** of scratch, cut from `[mp2] mem_per_gpu`'s 2 GiB |
| `mp2_hessian_response` | 0.87 s | 9.1 % | 11.64 s | 1.0 % | 369 MiB; 158 MiB of scratch |
| `hessian` (then `mp2_hessian`) | 0.001 s | 0.0 % | 0.003 s | 0.0 % | 163 KiB; 1.1 MiB of scratch |

gly3's plan holds 5.94 GiB of heap and 2.25 GiB pinned on the host, and
4.70 GiB on the device of the defaulted cap's 4.90 GiB, its scratch
packed to 2.58 GiB; glycine's, 394 MiB and 988 MiB.

The four steps' scopes, glycine then gly3; a count is how often the scope
closed, once a batch or once a coordinate. #2636 and #2741, merged
since, add the amplitudes' `the field's first-order amplitudes` (the
field's K^F, response phase and Y) and MP2's `hessian`'s `dipole
derivative`, which these runs do not have:

| Step, scope | glycine | gly3 |
|---|---|---|
| `hessian_response`: `derivative J/K` | 0.34 s | 2.73 s |
| `response`, G(D_S^x) and the CPHF (`G of the response density` 4.18 s at gly3) | 1.51 s | 43.95 s |
| `mp2_df_hessian` (since #3954 `one_electron_hessian`'s and the sum's `metric terms`): `one-electron and metric terms` | 0.03 s | 0.21 s |
| `three-center and cross terms`: the explicit pass; the cross terms | 0.35 s; 1.50 s | 3.78 s; 28.77 s |
| `mp2_hessian_amplitudes`: `first-order B_ia`, B^[x] and the rotations, a batch | 0.52 s ×1 | 21.60 s ×3 |
| **`response phase`**, a batch | 1.46 s ×1 | **992.86 s ×3** |
| `metric response`, a coordinate | 0.11 s ×30 | 4.52 s ×72 |
| `first-order Y` | 0.20 s ×30 | 10.93 s ×72 |
| `fit` (`trsm` 0.16 s, 11.92 s; `product` 0.12 s, 11.08 s) | 0.41 s ×30 | 31.45 s ×72 |
| `pass two` (`launches` 1.28 s, 22.73 s) | 1.37 s ×30 | 29.66 s ×72 |
| `metric` | 0.06 s ×30 | 0.67 s ×72 |
| `mp2_hessian_response`: `store of Γ against the derivative integrals` | 0.40 s | 3.03 s |
| `derivative J/K at P` | 0.40 s | 5.86 s |
| `products`, the stacks on gpu0 | 0.01 s | 0.06 s |
| `terms`, the pairwise traces on the host | 0.07 s | 2.68 s |
| `hessian` (then `mp2_hessian`): `sum and symmetrize`; `harmonic analysis` | 0.00 s; 0.00 s | 0.00 s; 0.00 s |

**gly5 is an estimate, and does not plan on this card at the
defaults** (#2746). `mp2_hessian_response`'s derivative J/K at P's two
factors of 379 columns needs 5,197,167,504 bytes of the ERI buffer for a
run of one atom, past `[eri] mem_per_gpu`'s 2 GiB; at that buffer the
plan's 8.60 GiB passes the defaulted cap of 4.89 GiB. Its run was set
to `[eri] mem_per_gpu = 5200000000`, `[mp2] mem_per_gpu = 950000000` and
`[resources] device_cap_mib = 8900` (8.45 GiB planned), and stopped at
600 s, its first batch of the amplitudes' loop timed by its scopes'
profiler ranges (the same sources, built with `fb-core-gpu`'s `tx`
feature, under `nsys`): the SCF's loop 10.3 s; `hessian_response`'s
derivative J/K 13.9 s and its CPHF, one batch of 38 atoms, 361.9 s in 25
sweeps; then the amplitudes' first batch, one atom, `first-order B_ia`
6.9 s and `response phase` 189.5 s, 63 s a coordinate. 38 such batches,
about 4 s a coordinate of fit and pass two, and the explicit and
response parts at gly3's scaled put the run near 8,600 s, past the hour:
gly3 is the full run.

**gly3 after #2743**, the batch chosen by the phase's tasks
(`mp2_hessian_amplitudes`' doc): the same config, binary and card at
fe4d5f7a plus #2743, one run. The amplitudes' batch is 12 of 2 atoms and
its phase resident in blocks of 14, 6 perturbations a pass: 36 tasks
over the batches where the widest batch's phase took 1,368. The Hessian
is the run above's to 1.8e-11 hartree/bohr², its largest element 0.968.

| gly3 | Before, 7c3dca27 | After #2743 |
|---|---|---|
| Execute mode | 1189.45 s | 311.38 s |
| `mp2_hessian_amplitudes` | 1091.87 s, 91.8 % | 219.60 s, 70.5 % |
| `first-order B_ia` | 21.60 s ×3 | 23.62 s ×12 |
| **`response phase`** | **992.86 s ×3**, 13.8 s a coordinate | **122.86 s ×12**, 1.71 s a coordinate |
| Its plan, host heap; pinned scratch | 4.32 GiB; 1.92 GiB | 1.29 GiB; 641 MiB |

**gly3 after #2745**, the amplitudes' fit on gpu0 with its weight as one
`n_aux²` product (`mp2_hessian_amplitudes`' doc): the same config, card
and batch at 505cb319 plus #2745, one run. The Hessian is #2743's run's
to 1.7e-11 hartree/bohr².

| gly3, a scope's total over 72 coordinates | After #2743 | After #2745 |
|---|---|---|
| Execute mode | 311.38 s | 291.64 s |
| `fit` | 29.24 s: `upload` 4.51 s, `trsm` 10.87 s, `product` 10.09 s, `download` 3.71 s | 12.97 s: `upload` 1.27 s, `product` 7.64 s, `trsm` 3.17 s, `download` 0.68 s |
| `pass two` | 27.87 s: `launches` 21.50 s, `gamma` 5.67 s | 29.73 s: `launches` 22.74 s, `gamma` 6.26 s |

The fit was its flops, the card's fp64 at 73 to 78 % of peak in its
solves and its product: six blocks of `n_act n_vir` columns solved and
three multiplied a coordinate, where B and Γ, three of the six, are
every coordinate's. Folded, it solves one block and two `n_aux²`
squares and multiplies two blocks, 2.3× fewer flops. Batching the
coordinates' columns, the issue's first lever, would not have cut them,
and pass two's launches are `ssgeri3`'s evaluation of the derivative
integrals against each coordinate's own Γ, one accumulated term a
launch: a batch of densities a launch is a kernel's change, left.

**An `ssgeri3` over several densities, its bound** (#2773): a prototype
of FelizJueves' per-thread low-stack spherical form taking `n_dens`
densities, each element's nine derivative sums formed once and added
into `9 n_dens` accumulators, each weighted from its own `M[d]` block
(the unrolled classes taken low-stack). Standalone nvcc 13.0 `sm_86`
and hipcc 7.2.4 `gfx1200`, at 1 and 6 densities: every kernel today
already holds 255 registers on `sm_86` (254 at (pd|f)) and 8 waves a
SIMD on `gfx1200`, so a density's accumulators move no occupancy, only
stack. The six-density kernel's stack against today's, `sm_86` /
`gfx1200`: (ss|f) 712 → 672 B / 952 → 784 B, (sd|d) 6,000 → 2,112 B /
5,464 → 2,592 B, (pp|d) 7,208 → 2,688 B / 5,700 → 3,888 B, (pd|f)
3,472 → 4,928 B / 3,376 → 5,072 B, (dd|f) 5,152 → 6,560 B / 5,168 →
7,808 B. On the RTX 3080, holding the card, one run: 60,000 cells of
synthetic records (one to four bra records and one aux record a cell),
six densities by six launches of today's kernel against one launch of
the six-density one, the terms agreeing to 1.5e-14 of the largest:

| Class | 6 launches | 1 launch, 6 densities | Ratio |
|---|---|---|---|
| (ss\|f) | 6.45 ms | 2.78 ms | 0.43 |
| (sd\|d) | 40.35 ms | 13.58 ms | 0.34 |
| (pp\|d) | 64.61 ms | 22.32 ms | 0.35 |
| (pd\|f) | 287.52 ms | 131.90 ms | 0.46 |
| (dd\|f) | 831.41 ms | 215.01 ms | 0.26 |

So the lever pays: gly3's `launches`, 22.74 s, would fall to about 6
to 10 s at a batch of six coordinates, 13 to 17 s of execute mode's
291.64 s, the `gamma` gemms unmoved.

**gly3 after #2780**, that kernel built: FelizJueves'
`build_geri3_kernel(..., max_dens=6)` takes any `n_dens` from 1 to 6 a
launch, `ssgeri3_d6` over the derivatives' 135 classes beside
`ssgeri3`, the launcher's `n_dens` choosing between them; the
amplitudes keep each coordinate's `L⁻ᵀ Γ^(x)` in its slab of the batch's
R^x and run pass two once a batch, `EriManager::three_center` over the
batch's stores, each a density of its own Γ, six a launch, each Γ a slab
of the ERI buffer's batch, so a batch is a sixth as wide. The same
config, binary profile and card, the CUDA release binary at 2e08763c
plus #2780, one run on 2026-12-05; before is #2745's run above. The
Hessian is #2745's run's to 3.3e-11 hartree/bohr² of 0.968. Execute
mode, 241.86 s, is not the comparison: the tree under it moved by #2744
and others since (`hessian_response` 8.68 s here), so the row is pass
two's own.

| gly3, a scope's total | After #2745, a coordinate a pass | After #2780, a batch a pass |
|---|---|---|
| `pass two` | 29.73 s ×72 | **14.98 s ×12** |
| its `launches` | 22.74 s, 72 passes' | **7.89 s**, 36 batches of six densities |
| its `gamma` | 6.26 s | 6.28 s |
| its `rows` | 0.73 s | 0.79 s |

The launches took 0.35 of their time, inside the bound's 6 to 10 s; the
`gamma` gemms are the same flops, now in three batches a pass. The
largest stack in the library is now `ssgeri3_d6<4,4,8>`'s, 29,728 B on
`sm_86` against `ssgeri3<4,4,8>`'s 24,496 B, under the RTX 3080's 41,120
B bar of its 4 GiB device margin (#2473); a run reserves it only once it
launches a (gg|8) class, and the kernel stack is not budgeted (#1854).

Since #2746 the derivative J/K at P takes P's factors' columns in blocks,
its least one column of each, so gly5's ERI buffer is the 2 GiB default
(2.02 GiB planned, against 4.84 GiB before). `--budget-only` on the RTX
3080 at the defaults, 2026-12-05: `memory budget: REFUSED`, `total 5.11
GiB` against `cap used 4.86 GiB`, the rest the scratch packed at 2.93 GiB
(`hessian_response` and `mp2_density` its lower bound, 2.79 GiB, and
`mp2_hessian_amplitudes` 2.59 GiB, cut from `[mp2] mem_per_gpu`). With
`[mp2] mem_per_gpu = 1700000000` alone, no ERI or cap key: `memory
budget: accepted`, `total 4.87 GiB`, `cap used 4.87 GiB`.

After #2741 and #2745 the same run, at bbeacd90 on 2026-12-05, is still
refused: `total 5.11 GiB` against `cap used 4.93 GiB`, `mp2_density`
1.98 GiB and `mp2_hessian_amplitudes` 2.68 GiB of the scratch's 2.93
GiB. With `[mp2] mem_per_gpu = 1930702600`, 1.80 GiB, the value the
refusal now names ("Config"; #2757 planned it again at that grant
itself, until #2909), the plan is accepted, `total 4.91 GiB` of `cap
used 4.91 GiB`, the scratch packed at 2.71 GiB (`mp2_density` 1.77 GiB,
`mp2_hessian_amplitudes` 2.49 GiB), the ERI buffer unmoved at 2.02 GiB.

**gly3's CPHF over the explicit orbital Hessian** (#2744): the same
config, card and `[resources]`, the CUDA release binary at 587e310b
(after #2743 and #2665), one run a column on 2026-12-05; before at the
defaults then, the products the MO store's, and after with `[scf.response]
explicit_orbital_hessian = true`, the path its unset default now takes
here, the 350 MB triangle and the 262 MB store well inside the host cap.
Both stop in 24 sweeps at a largest true residual of 1.00e-10, and their
Hessians agree within 2.3e-11 hartree/bohr² of 0.968, their dipole
derivatives within 1.5e-13 e.

| gly3 at 587e310b | Before, the MO store's products | After, the triangle's |
|---|---|---|
| Execute mode | 310.32 s | 276.74 s |
| `hessian_response` | 45.45 s | 8.76 s |
| `orbital Hessian`, the triangle's build, once | | 1.36 s |
| **`cphf`**, 24 sweeps and the closing product | **42.24 s** | **4.17 s** |
| its `G of the response density`, the whole stacks' fitted pass | 3.03 s | 3.04 s |

The sweeps themselves go from 39.2 s to 1.1 s, 35×, by the count's 42
less the triangle's stream ([`hessian.md`](hessian.md), "The explicit
orbital Hessian"); what is left of `cphf` is G(D^x)'s fitted pass over
the whole stacks, which no store forms.

What the tables say:

- **The amplitudes' response phase is the run**: 83.5 % of gly3, and 84 %
  of gly5's estimate. Its width is what moved it: glycine's phase took
  all 30 perturbations a pass in blocks of 15 occupied, 0.049 s a
  coordinate; gly3's, one a pass in blocks of 2, 13.8 s. The batch was
  cut first, the most atoms whose `B̃^x` fits `[mp2] mem_per_gpu`, and
  the phase got what was left. A task of the phase recomputes every row
  of the zeroth-order amplitudes, shared by its pass's perturbations, so
  #2743 takes the batch whose phases make the fewest tasks, the wider on
  a tie: gly3's phase
  is then 122.9 s, 8.1× less, and the run 3.8× shorter; the extra
  batches' `first-order B_ia` cost 2.0 s. gly5 at the defaults is not
  moved by it: its widest batch, two atoms with the phase streamed, is
  already its fewest tasks, 1,121, the phase there wanting its flops cut
  (#2664) or more of the card.
- **The estimates.** Glycine's one batch is its run. gly3's, from
  glycine's scopes scaled by their orders (the response phase by
  `n_act² n_vir² n_aux` a coordinate), was about 620 s against the
  measured 1189 s, within a factor of two; the scope it missed is the
  response phase, 332 s against 993 s, since the scaling held the phase's
  width and gly3's is narrower. gly5's estimate is from its own first
  batch, at its own narrower phase.
- **The CPHF was second**: 43.4 s at gly3 in 24 sweeps, 358 s at gly5 in
  25, against the DF-RHF Hessian's 15 and 16 at its 1e-6. Over the
  explicit orbital Hessian, this chain's default where the host holds
  it since #2744, gly3's `cphf` is 4.17 s and its build 1.36 s; gly5's
  2.29 GB triangle was not run under this chain.
- **Third is the amplitudes' per-coordinate fit** of Γ^(x), 31.4 s at
  gly3, with `pass two` at 29.7 s beside it: each coordinate fits and
  contracts alone. #2745 cut the fit to 13.0 s by its flops; #2780 cut
  pass two to 15.0 s, a batch's coordinates sharing its launches.
- **The response part's pairwise traces do not show.** The `terms`
  scope, `O(n_coord² n_mo²)` on the step's thread, is 2.68 s at gly3,
  0.2 % of the run; by that order about 17 s at gly5. Moving them to
  gpu0's BLAS is not yet worth it.
- **The MP2 Hessian against the DF-RHF Hessian**: 3.7× at glycine and 33×
  at gly3. "The decisions"' cost, about `3 n_atom` times the MP2-specific
  part of a gradient, would be 72 × gly3's gradient chain of 4.67 s,
  336 s; the amplitudes' loop is 1092 s, 234×, the response phase's
  narrow width again.

## Where the code goes

| Piece | Where | Issue |
|---|---|---|
| The dense check and its terms | `steps/tests/data/mp2_hessian_dense.py`, `mp2_hessian_terms.json` | #2623 |
| The references and their generator | `steps/tests/data/mp2_hessian_reference.py`, `mp2_hessian.json` | #2624 |
| The MO stacks and the frozen-active block of U | `fb-steps`, `steps/src/steps/hessian_response.rs` | #2625 |
| The explicit pass over a store of k columns and its Coulomb pairs | `fb-integrals`, `integrals/gpu/src/df_eri/hessian.rs` | #2626 |
| The fitted derivative `B_ia` with the fit's response, for a run of atoms | `fb-integrals`, `integrals/gpu/src/df_eri/` | #2627 |
| The response phase: first-order amplitudes to Γ^(x), P^(x)_ij and P^(x)_ab | `fb-mp2` (`mp2/gpu`, `mp2/kernels/`) | #2628 |
| The cross terms over a store and its partner | `fb-integrals`, `integrals/gpu/src/df_eri/hessian.rs` | #2629 |
| The store against the derivative integrals with one orbital index open | `fb-integrals`, `integrals/gpu/src/df_eri/lambda_derivative.rs` | #2630 |
| `mp2_hessian_amplitudes` | `fb-steps`, `steps/src/steps/mp2/hessian/amplitudes.rs`; its body is `fb_mp2::hessian::amplitudes_part` since #3827 | #2631 |
| The orbital response U^x, F̃^x's blocks, the first-order Y, a coordinate's fit and the response phase's run, which both parts call | `fb-mp2`, `mp2/gpu/src/hessian.rs` (`fb_mp2::hessian`), moved from `steps/src/steps/mp2/hessian/{mod,amplitudes}.rs` | #3827 |
| The explicit part | `fb-steps`: MP2's hook of `DfHessian<M>` in `steps/src/steps/hessian/df/hook.rs`, `OneElectronHessian<M>` in `steps/src/steps/one_electron_hessian.rs`, the metric's term in `mp2/hessian/sum.rs`; the pass `EriManager::hessian` in `fb-integrals` | #2632, #3829, #3954 |
| `mp2_hessian_response` | `fb-steps`, `steps/src/steps/mp2/hessian/response.rs`; its body is `fb_mp2::hessian::response_part` since #3828 | #2633 |
| MP2's `hessian`, the config, the example | `fb-steps`, `steps/src/steps/hessian/sum.rs` (`Hessian<M>`), `steps/src/steps/mp2/hessian/sum.rs` (MP2's hook), `bus.rs`, `lib.rs`; `examples/mp2_hessian.toml` | #2634, #3937 |
| The timings | this page, "What a run measured" | #2635 |
| The dipole derivative and the intensities | `fb-steps`: the field's columns in `hessian_response.rs`, K^F and the field's terms in `mp2/hessian/amplitudes.rs` and `response.rs`, the sum and the call of `fb_recipes::harmonic`'s analysis (`recipes/gpu/src/harmonic.rs`, moved by #2872) in `mp2/hessian/sum.rs` | #2636 |
