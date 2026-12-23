# Rust rebuild: the DF-CCSD Hessian

This page is the design of record for `[ccsd]` with `[hessian]`, the
analytic nuclear Hessian of the closed-shell DF-CCSD energy at a
converged DF-RHF, frozen core included, over the SCF's own fit, with its
harmonic frequencies and IR intensities. It fixes the formulation,
every first-order quantity and its normalisation, which step forms which
term, what each holds, and the bars. It keeps what spans the pieces;
each piece's spec is its own rustdoc page. Each rule it states has a row
in [`rules/cc.md`](rules/cc.md), "The DF-CCSD Hessian".

## The decisions

| Question | Decision | Why |
|---|---|---|
| The formulation | The symmetric form: the mixed second derivative of the gradient's Lagrangian ([`ccsd_gradient.md`](ccsd_gradient.md), "The dressing and the Lagrangian") along the DF-RHF Hessian's first-order orbital response U^x and the first-order amplitudes t^x, at the zeroth-order λ, z and W. No λ^x and no derivative Z-vector is solved | The Lagrangian is stationary in t, λ, z and every orbital variation, so its second derivative needs t^x and U^x alone. The asymmetric form needs `L_tt t^x` for λ^x's right-hand side anyway and `3 n_atom` more solves |
| The cross term | `Σ Γ_pqrs B^x_pq B^y_rs = Γ3_rel[β^x]·β^y` enters **once**, half of it in each row's store S^(x) = Γ3^(x) + ½ Γ3_rel[β^x], the part `K + Kᵀ` ("The Hessian"). `df_hessian` carries no cross term, its separable part included | Γ3_rel is not separable: its cross term is the density phase at β^x, which the amplitudes' step runs for Γ3^(x) anyway. `K + Kᵀ` is symmetric whatever the solves' residuals |
| The fit's gauge | The parts are written in `r^x = L⁻¹ (T^[x] − M^x c)`, [`mp2_hessian.md`](mp2_hessian.md)'s; the half gauge `B^[x]` enters only the integrals Ω reads, for ξ^x | Ω and t^x see B through `(pq\|rs)` alone, so any gauge serves them; the parts in r^x are well scaled, as MP2's are ([`mp2_hessian.md`](mp2_hessian.md), "The decisions") |
| The orbital response | `hessian_response`'s, with the whole MO stacks MP2 requests; this chain's readers request its CPHF at a ceiling of 1e-10 | The form is first order in the CPHF's residual ("The bars"), as MP2's is |
| The first-order amplitudes | `A t^x = −ξ^x` at the unperturbed orbitals' MO integrals, A the Jacobian EOM's right sigma applies ([`eom_ccsd.md`](eom_ccsd.md), "The right sigma"), by Jacobi with DIIS a column, to `[ccsd_hessian_amplitudes] tolerance` 1e-9 | One linear system a perturbation against the operator the tree already applies; t^x is in the unperturbed orbitals' gauge, its Fock matrix non-canonical |
| What is held | t^x of every perturbation on the host, `(3 n_atom + 3)(o v + o² v²)`, charged and refused past the host cap; nothing of `3 n_atom × n_aux n_mo²` | The quadratic term pairs every t^x with every `L_tt t^y`, after the last batch; a coordinate's `n_aux n_mo²` store is contracted at once |
| The steps | `one_electron_hessian` and `df_hessian` over CCSD, `ccsd_hessian_amplitudes`, `ccsd_hessian_response` and `hessian` over CCSD, by [`derivatives.md`](derivatives.md)'s layout | The explicit part is the shared pass at CCSD's store; the first-order contract and the terms with U are the method's ("Steps") |
| The cost | About `3 n_atom + 3` first-order solves and `3 n_atom + 3` passes of the gradient's store, the field's three among them, two density-phase families each at first order (the tangent in t and Γ3[β^x]) and `3 n_atom` ζ^y after the last batch, counted ("What a run measured") and not tuned | Each perturbation is a solve, its densities and their contraction; performance is a later milestone ("What a run measured" counts it) |
| The reference | A Richardson central difference (h = 1e-3, 2e-3 bohr) of the dense analytic gradient, generated and committed, `steps/tests/data/ccsd_hessian.json` | PySCF has no DF-CCSD gradient or Hessian; the dense gradient is held to the gradient's page's Richardson references |

## The equations

### Conventions

Everything is in the conventions of [`ccsd_gradient.md`](ccsd_gradient.md),
"Conventions", and [`mp2_hessian.md`](mp2_hessian.md), "Conventions":
B̃ is the t1-dressed B and F̃ the dressed Fock matrix, D, Γ3, D_rel,
Γ3_rel, z, Dz and W the gradient's, `K = L⁻¹`, `m^x = L⁻¹ M^x L⁻ᵀ`, and
`A·B = Σ A_pq B_pq` over every index the two share. Fixed-orbital
derivatives carry brackets, `h^[x]`, `S^[x]`, `T^[x]`, `B^[x]` (the half
gauge), and the orbitals move along the linear path C (1 + U) of
[`mp2_hessian.md`](mp2_hessian.md), "Conventions", with its `rot^xy`.
The **total first-order integrals** carry no bracket, and no tilde, which
is the dressing's here:

```text
h^x = h^[x] + U^xᵀ h + h U^x          S^x = S^[x] + U^xᵀ + U^x
B^x = B^[x] + U^xᵀ B + B U^x           β^x = r^x + U^xᵀ B + B U^x = B^x − ½ m^x B
I^x = (h^x, B^x)
```

B^x is the half gauge's, a true first derivative of a fitted B, so
`(pq|rs)^x = B^x·B + B·B^x`; β^x is not one, and enters only the parts.

**A density at X in B's slot.** L is linear in h and in `(pq|rs)`, so
`Γ3_Q = ∂L/∂B_Q` is linear in B. For X of B's shape,

```text
Γ3[X]_Q,pq = Σ_rs Γ_pqrs X_Q,rs        Γ3[B] = Γ3
Γ3_rel[X] = Γ3[X] + Γ3z[X]            Γ3z[X] the gradient's Γ3z with X for B
```

Γ3[X] is the density phase at fixed t and λ with X in every integral
slot: the dressed blocks 𝒯(X), the undressed ov block `X_ov`, then the
undressing. `Γ3[X]·Y = Σ Γ_pqrs X_pq Y_rs` is symmetric in X and Y.

### The first-order quantities

**U^x, the SCF's first-order Fock matrix F^x and r^x** are
[`mp2_hessian.md`](mp2_hessian.md)'s, "The first-order response" (its
F̃^x), unchanged: U^x's every block, the frozen-active
one by its formula, and the first-order Fock matrix's active-occupied
and virtual blocks non-diagonal.

**The first-order amplitudes.** Along the path the amplitudes solve
`Ω(I(ξ), t(ξ)) = 0` in the path's orbitals, so

```text
A t^x = −ξ^x        A = ∂Ω/∂t        ξ^x = ∂Ω/∂h · h^x + ∂Ω/∂B · B^x  at fixed t
```

ξ^x is Ω's tangent in its integrals. The dressing is linear in B at fixed
t1, so its first-order blocks are `𝒯(B^x)` on every block, the undressed
ov block `B^x_ov` with them, and the first-order dressed Fock matrix

```text
F̃^(x) = 𝒯(h^x) + Σ_Q [2 J̃^x_Q B̃_Q + 2 J̃_Q 𝒯(B^x)_Q − 𝒯(B^x)_Q O B̃_Q − B̃_Q O 𝒯(B^x)_Q]
J̃^x_Q = Σ_o′ 𝒯(B^x)_Q,o′o′,   O the occupied projector
```

at t1 = 0 the SCF's F^x. ξ^x is the right sigma's R1 family
([`eom_ccsd.md`](eom_ccsd.md), "The right sigma") with these blocks in
each integral slot by the product rule, and, past EOM's, with the
undressed `(kc|ld)`, L and `B_ov` first order too: no t2 is replaced. A
is the right sigma itself at `R = t^x`, its R1 half through EOM's
first-order dress `[B̃, x(t1^x)]` ([`eom_ccsd.md`](eom_ccsd.md), "The
first-order dress"). The solve starts from `t^x = −ξ^x / D`, D the
amplitudes' denominators, and takes the amplitudes' Jacobi step with Ω
replaced by `A t^x + ξ^x`.

**The tangent in t** of the unrelaxed densities at fixed λ, z and W
carrying no t:

```text
𝒟^(x) = (D^(x), Γ3^(x)) = (∂D/∂t · t^x, ∂Γ3/∂t · t^x)
```

the density phase with t^x in each t slot in turn (t2^x and u^x in V, Ō,
L̄, X̄, Ȳ, W̄, F̄ and Z, M's t2 in the ladder's part, t1^x through
`[B̃, x(t1^x)]` in the dressed blocks), and the undressing's own
derivative in t1^x: `Γ3^(x)_Q = sym(−x(t1^x)ᵀ Γ̃3_Q (1 + t)ᵀ + (1 − t)ᵀ
Γ̃3_Q x(t1^x)ᵀ) + sym((1 − t)ᵀ Γ̃3^(x)_Q (1 + t)ᵀ)`, D^(x) the same.

**The quadratic term's vector** is the Λ residual's tangent in t at
fixed λ:

```text
ζ^x = L_tt t^x = ∂g/∂t · t^x,     g = (g1, g2) of ccsd_gradient.md's "Λ"
```

its t1 half through `[B̃, x(t1^x)]` in Λ's integral slots, its t2 half
with t2^x in each t2 slot of Λ's intermediates. L_tt is symmetric at any
t and λ.

### The Hessian

The symmetric form, every term at the zeroth-order λ, z and W:

```text
H_xy = L^xy|_t + 𝒟^(x)·I^y + 𝒟^(y)·I^x + t^x·L_tt·t^y
L^xy|_t = Σ D_rel h^xy − Σ W S^xy + Σ Γ3_rel·B^xy + Σ Γ3_rel[B^x]·B^y + V_nn^xy
𝒟^(x)·I^y = Σ D^(x) h^y + Σ Γ3^(x)·B^y
```

with `h^xy = h^[xy] + rot^xy(h)` and `B^xy` the half gauge's second
derivative along the path ([`mp2_hessian.md`](mp2_hessian.md)'s
compact form). L^xy|_t is the second derivative along the path at fixed
t; the cross term `Γ3_rel[B^x]·B^y` is the integrals' bilinear part, L
being quadratic in B. Every term is symmetric in x and y, so H is.

**In r^x.** With `(Γ Bᵀ)_QR = Σ_pq Γ_Q,pq B_R,pq`,

```text
Σ Γ3_rel·B^xy + Σ Γ3_rel[B^x]·B^y = Σ Γ3_rel·(K T^[xy] + rot^xy(K T)) − ½ m^xy·(Γ3_rel Bᵀ) + Γ3_rel[β^x]·β^y
Σ Γ3^(x)·B^y = Σ Γ3^(x)·β^y + ½ m^y·(Γ3^(x) Bᵀ)
```

the metric's second-order terms of the half gauge cancelling between
B^xy, the cross term and the rotations. The store and the rows:

```text
S^(x) = Γ3^(x) + ½ Γ3_rel[β^x]
K_xy = Σ D^(x) h^y + Σ S^(x)·β^y + ½ m^y·(Γ3^(x) Bᵀ)
K + Kᵀ = 𝒟^(x)·I^y + 𝒟^(y)·I^x + Γ3_rel[β^x]·β^y
```

The half gauge's store `∂Γ3/∂t·t^x + ½ Γ3[B̃^x]` is this S^(x) in r^x:
in the half gauge the cross term's metric pieces do not cancel. H splits into
three parts, each symmetric alone:

```text
H = H_explicit + H_amplitudes + H_response
```

**The explicit part**, `one_electron_hessian`'s and `df_hessian`'s over
CCSD with the sum's metric term: every fixed-orbital second derivative at
the relaxed densities.

```text
H_explicit = Σ D_rel h^[xy] − Σ W S^[xy] + V_nn^xy + Σ (L⁻ᵀ Γ3_rel)·T^[xy] − ½ Σ M^xy·(L⁻ᵀ Γ3_rel Bᵀ L⁻¹)
```

The two-electron terms are the gradient's store `S⁰ = −½ Γ3_rel` and its
W_PQ ([`ccsd_gradient.md`](ccsd_gradient.md), "The store") against the
second-derivative integrals: [`hessian.md`](hessian.md)'s explicit pass at
CCSD's store, with no cross term.

**The amplitudes' part**, `ccsd_hessian_amplitudes`: each coordinate's
store against every coordinate's derivative integrals, and the quadratic
term.

```text
H_amplitudes = Kᵃ + Kᵃᵀ + Q,        Q_xy = t^x·ζ^y
Kᵃ_xy = Σ D^(x) h^[y] + Σ (L⁻ᵀ S^(x))·T^[y] + Σ M^y·Ω^(x)
Ω^(x) = −½ L⁻ᵀ sym((Γ3^(x) + Γ3_rel[β^x]) Bᵀ) L⁻¹
```

Row x is the gradient's store pass at `S⁰ = −½ S^(x)` for the
three-center term (`EriManager::fit` of the two stores `−½ S^(x)` and
`−¼ Γ3_rel[β^x]` against B and `EriManager::three_center` over the
first, at `n_mo × n_mo`, once a coordinate), `fb-integrals-host`'s one-electron gradient at the AO
D^(x), and Ω^(x), `n_aux²`, against M^y: not the store's own metric
weight, which would be `S^(x)`'s, since `r^y = K T^[y] − m^y B` brings
the store's metric term and the mixed term's ½ m^y with it. Kᵃ is not
symmetric; Kᵃ + Kᵃᵀ is. Q is formed after the last batch from the kept
t^x and each ζ^y.

**The response part**, `ccsd_hessian_response`: every term with U.

```text
H_response = Σ D_rel rot^xy(h) − Σ W rot^xy(S) + Σ Γ3_rel·rot^xy(K T) + Kʳ + Kʳᵀ
Kʳ_xy = Σ D^(x) (U^yᵀ h + h U^y) + Σ S^(x)·(U^yᵀ B + B U^y)
```

`rot^xy(S)` takes the unit matrix for the MO overlap. Each term is a
trace of two `n_mo²` matrices:

```text
H_response = 2 [U^x·F^[y] + U^y·F^[x] + U^x·(h U^y D_rel) − U^x·(S^[y] W) − U^y·(S^[x] W) − U^x·(U^y W)
               + U^y·K^x + U^y·Y^(x) + U^x·Y^(y)]
F^[x] = h^[x] D_rel + Σ_Q (K T^[x])_Q Γ3_rel,Q        the generalized Fock matrix's fixed-orbital derivative
Y^(x) = h D^(x) + Σ_Q B_Q S^(x)_Q                      the store's generalized Fock matrix
K^x  = Σ_Q B_Q U^x Γ3_rel,Q                            the rotated stack
```

F^[x]'s two-electron part is the derivative integrals at the relaxed
store with one orbital index open (`EriManager::lambda_derivative` over
CCSD's `df_gradient` store, `(L⁻ᵀ S⁰, C, C)` at scale −1), without the fit's metric response, which
cancels; h^[x] is the one-electron derivative in the MO basis. Y^(x) and
K^x are the amplitudes' step's, an `n_aux n_mo³` contraction a
coordinate on the zeroth-order and first-order three-index rows; U^x,
S^[x] and W the response's. The dense script forms the part both ways
("What the equations were checked against").

**The sum rules.** Every term is translationally invariant, so
`Σ_A H_(3A+k),y = 0` per axis.

### The dipole derivative

The same element at a field component c and a coordinate x, with
`h^[F] = μ_c`, `S^[F] = T^[F] = M^F = 0`, `h^[F x] = ∂μ_c/∂x` and every
other mixed integral zero, `U^F` the dipole's CPHF column, `B^F = β^F`
the rotations alone:

```text
∂μ_c/∂x = Z_A δ_kc − H_(x, F_c)
```

about the xyz frame's origin, as [`hessian.md`](hessian.md),
"Intensities". Unlike MP2's, the field's own first-order amplitudes
enter: `𝒟^(F)·I^x` is the field's store against x's derivative
integrals, and `t^x·L_tt·t^F` pairs the two solves. So the three
components are one more batch of `ccsd_hessian_amplitudes` after the
atoms', with no derivative integrals, `A t^F = −ξ^F` solved and t^F kept with the coordinates': their rows
`K_F,x` are the store pass at S^(F) and their stacks Y^(F) and K^F
join the response's. The element's explicit part is `Σ D_rel ∂μ_c/∂x`,
`fb-integrals-host`'s dipole gradient at D_rel, which
`ccsd_hessian_response` forms. No polarizability is
formed.

## Steps

What these steps share with every method's derivatives is
[`derivatives.md`](derivatives.md)'s, "The layout" and "The Hessian's
steps". After the gradient's chain ([`ccsd_gradient.md`](ccsd_gradient.md),
"Steps"), CCSD's `df_gradient` among it, and `hessian_response`:

```text
scf ─ mo_store ─ ccsd ─ ccsd_lambda ─ ccsd_density ─ ccsd_response ─┬─ df_gradient ─┬─ gradient ───────────────────────────┐
scf ─ hessian_response ─────────────────────────────────────────────┤               ├─ df_hessian ─────────────────────────┤
                                                                    │               └────────────┐                         │
                                                                    └─ ccsd_hessian_amplitudes ──┴─ ccsd_hessian_response ─┴─ hessian
```

| Step | What it does | Its reference |
|---|---|---|
| `hessian_response` | The DF-RHF Hessian's, with the whole MO stacks and the field's three columns | `steps/src/steps/hessian_response.rs` |
| `one_electron_hessian`, `OneElectronHessian<Ccsd>` | H_explicit's one-electron and overlap terms, at `Densities<Ccsd>`' D_rel and W | `steps/src/steps/one_electron_hessian.rs` |
| `df_hessian`, `DfHessian<Ccsd>` | H_explicit's three-center term at the store `−½ Γ3_rel`, its W_PQ the sum's metric term, no cross term | `steps/src/steps/ccsd/hessian/df.rs` |
| `ccsd_hessian_amplitudes` | Over batches of atoms: β^x and B^x, F̃^(x), ξ^x, t^x, 𝒟^(x), Γ3_rel[β^x], the rows Kᵃ, the stacks Y^(x) and K^x; then the field's components as one more batch; after it ζ^x, Q and the field's block | `steps/src/steps/ccsd/hessian/amplitudes.rs` |
| `ccsd_hessian_response` | H_response, by term, from the stacks, its field's block and the dipole derivative's explicit part | `steps/src/steps/ccsd/hessian/response.rs` |
| `hessian`, `Hessian<Ccsd>` | The sum, its terms `explicit`, `amplitudes` and `response`, and the dipole derivative | `steps/src/steps/ccsd/hessian/sum.rs` |

The pieces under them, each in `fb_cc::ccsd::hessian`: `dress`, the
first-order dress at a first-order B on every block and a t1^x;
`omega`, ξ^x's share, over every GPU by EOM's sigma, `Sigma::xi`;
`density`, 𝒟^(x) and Γ3[X], the two families apart; `store`, a
coordinate's D^(x), Γ3^(x) and Γ3_rel[X] over every GPU from one start
at t and λ; `lambda`, the Λ residual's tangents and ζ^x's shares, over
every GPU by EOM's sigma, `Sigma::zeta`; `amplitudes`, the solve;
`response`, the traces. r^x on every block is `EriManager`'s,
`transform_derivative_response`.

## Config

`[ccsd]` with `[hessian]` is the chain above, with `hessian_shell` and
`mo_store` before `hessian_response`. It reads `[ccsd]`, `[ccsd_lambda]`
and `[ccsd_response]` ([`ccsd_gradient.md`](ccsd_gradient.md), "Config"),
`[hessian]`'s `terms`, and the tables the DF-RHF Hessian's steps read
([`hessian.md`](hessian.md), "Config").

| Key | Default in this chain | Meaning |
|---|---|---|
| `[scf.response] tolerance` | 1e-10 | The CPHF's stopping rule; `ccsd_hessian_amplitudes` and `ccsd_hessian_response` request the ceiling of `hessian_response`, as MP2's do ([`step.md`](step.md), "Demands and requests"). One the table sets is kept |
| `[ccsd_hessian_amplitudes] tolerance` | 1e-9 | The first-order amplitudes' stopping rule, the largest element of the Jacobi update, Λ's |
| `[ccsd_hessian_amplitudes] max_iterations` | `[ccsd] max_iterations`'s default | A column's iterations before `MaxIterationsExceeded`, naming the column and the last update's largest element |

The amplitudes' step is cut from `[ccsd] mem_per_gpu`. As for the
gradient, the chain's cases and its example set `[ccsd]
amplitude_tolerance` and `[ccsd_lambda] tolerance` at 1e-9 or under: the
form is first order in both ("The bars"). Setup refuses what `[ccsd]`
with `[gradient]` and `[scf]` with `[hessian]` refuse, a tolerance that is
not positive and a `max_iterations` of 0. `[hessian]`'s `load` and
`write` are CCSD's Hessian's (`Hessian<Ccsd>`), and `[ccsd_hessian]` is
refused by name, `InvalidConfig` naming `[hessian]`. A `[scf.response]
moment_derivatives` above 1 is refused `Unsupported`. Each new step
has its `[<step>]` table of `load` and `write`; CCSD's `hessian` writes
`hessian.npy` and `hessian.json` as the DF-RHF Hessian does, its `terms`
the three parts, with `lambda_update`, `response_residual` and the
first-order solves' worst update, `first_order_update`.

## What it holds

In doubles. s is a batch's atoms; `n = 3 n_atom`, `n′ = n + 3` with the
field's components.

| Step | On the host | On a GPU |
|---|---|---|
| `hessian_response` | As under `[mp2]` with `[hessian]`: S^[x], F^[x] and G(D^x), `3 n_mo² n`; the field's U^F, μ and G(D^F) | A batch's stacks |
| `df_hessian` | `df_gradient`'s store and partner, `n_aux n_mo²` each, read; its terms, `n²` each | The explicit pass's batches in the ERI buffer |
| `ccsd_hessian_amplitudes` | t^x, `n′ (o v + o² v²)`, charged and refused past the host cap with the host buffers; the rows and Q, `n²` each; the field's block and rows, `3 n` each; Y^(x) and K^x, `n_mo² n′` each; a batch's first-order blocks, `3 s n_aux n_mo²`; a coordinate's S^(x), Γ3_rel[β^x], the fit's two stores and their partner, `n_aux n_mo²` each | Within `[ccsd] mem_per_gpu`, cut in turn: the sigma's and the solve's least, a column's t^x, its update and its DIIS ring on gpu0; a batch's first-order blocks on gpu0, `3 s n_aux n_mo²` (B^[x], then r^x in the same slab), with M¹, in the step's scratch; the density phases' resident sets at t and λ and their widest cut, and ζ's at its least, carved beside the sigma's and the solve's on every GPU; what they leave, the sigma's. Past them the manager's calls' scratch, their batches in the ERI buffer |
| `ccsd_hessian_response` | U^x, F^[x], S^[x], `h U^x D_rel` and `U^x W`, `n_mo² n′` each; the terms, `n′²` each; the part, `n²`, its field's block and the dipole's explicit part, `3 n` each | On gpu0 a run's `h^[x]`, `3 s n_mo²`; the `lambda_derivative` call's batches in the ERI buffer |
| `hessian` | The sum and the dipole derivative, `n²` and `3 n` | The harmonic analysis's eigensolve on gpu0 |

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

**The form is first order in four residuals.** No λ^x and no z^x is
formed, and the solves stop short: the exact Hessian differs by each
residual paired with a multiplier the form drops, a CPHF column's r with
z^x, a t^x residual with λ^y, Λ's with t^xy and the Z-vector's with U^xy.
The dense check gives each a residual of norm τ and measures how far the
Hessian moves, an element:

| Residual of norm τ | The Hessian moves by |
|---|---|
| The CPHF, every column | 3.1e-3 τ |
| The first-order amplitudes, every coordinate | 3.9e-3 τ |
| Λ | 1.2e-3 τ |
| The Z-vector | 0.56 τ |

measured at τ = 1e-6 with every electron. At the chain's tolerances
each is far under the 1e-7 bar: the CPHF and the Z-vector at 1e-10 give
3e-13 and 6e-11; λ and t^x at 1e-9 in the update's largest element, a
residual norm of at most `sqrt(o² v²)` times that times the largest
denominator, about 5e-6 on the water with every electron, give under 2e-8. The asymmetry bar
does not see them: each part is symmetric by construction.

| Held | Bar | From |
|---|---|---|
| The dense Hessian against the Richardson central difference (h = 1e-3, 2e-3 bohr) of the dense gradient, every electron and the 1s frozen | 1e-7 hartree/bohr² | the dense gradient's 1e-10 (the SCF at 1e-12 Eh, the solves to 1e-12 or dense) over h, `mp2_hessian.md`'s by the same analysis |
| The dense t^x against the central difference of the amplitudes converged at `h ± ε h^x`, `B ± ε B^x` in the unperturbed orbitals, ε = 1e-5 | 1e-7 | the amplitudes' convergence (an update of 1e-14) over ε, 3e-8 measured, and the difference's `ε² t‴ / 6`, under 1e-10 |
| The sum's asymmetry; its sum over atoms per axis | 1e-10 of max \|H\|; 1e-8 | each part's rounding, every part symmetric by construction; translational invariance, the solves' tolerances over the atoms |
| The device Hessian against the generated references; its frequencies | 1e-7 hartree/bohr²; 1e-2 cm⁻¹ | the references' own error, the solves' first-order terms above under it; the Hessian's error through the mass-weighting |
| The device t^x against the dense | 1e-7 in the largest element | the references' bar; the solve's 1e-9 over a denominator of order 0.1 Eh under it |
| The explicit, amplitudes' and response parts on the device against the dense script's, and the field's blocks against the references' | 1e-9 of the part's largest element; the amplitudes' and response parts with the t^x and CPHF coefficients above at their tolerances | the fit's solves at the JKFIT sets' conditioning, as [`hessian.md`](hessian.md)'s explicit terms |
| Q on the device: its asymmetry; against the dense | 1e-10 of its largest element; 1e-8 of it | rounding, L_tt symmetric; `δt·ζ^y`, t^x's 1e-9 over the denominators against ζ of order one |
| The device dipole derivative against the Richardson difference of the dense relaxed dipole; against the dense analytic one; its sum over atoms less the charge | 1e-6 e; 1e-8 e; 1e-8 e | [`mp2_hessian.md`](mp2_hessian.md)'s rows, by the same analysis |
| The IR intensities against the references' | 0.1 km/mol | [`hessian.md`](hessian.md)'s intensities' row at the dipole derivative's 1e-6 |

## What the equations were checked against

Every equation above is evaluated literally by
`steps/tests/data/ccsd_hessian_dense.py`, a dense NumPy script over
PySCF's integrals and the SCF's own fit, on `ccsd_gradient_dense.py`'s
skew water in cc-pVDZ / cc-pVDZ-JKFIT with every electron and with the
1s frozen. Ω and L are that script's tape of the gradient's page, term by
term, and each tangent (ξ^x, A t^x, 𝒟^(x), ζ^x) is taken from it by a
complex step, exact to rounding since both are polynomials; Γ3[X] is the
tape's ∂L/∂B at X. Its output is `steps/tests/data/ccsd_hessian_terms.json`.
One run:

| Checked | Every electron | The 1s frozen |
|---|---|---|
| The Hessian against the Richardson difference of the dense gradient (the two plain differences 1.3e-6 apart) | 2.5e-11 | 1.8e-11 hartree/bohr² |
| The three parts' sum against the half gauge's compact form, an independent gauge | 5.3e-12 | 4.2e-12 |
| The response part from the stacks against the literal one | 7.1e-15 | 3.1e-15 |
| The sum's asymmetry over max \|H\|; each part's | 5.0e-15; under 5e-15 | 5.8e-15; under 6e-15 |
| The sum over atoms per axis | 4.1e-12 | 4.2e-12 |
| t^x against the amplitudes' central difference; its largest element | 3.3e-8; 3.2e-2 | 3.3e-8; 3.2e-2 |
| t^x's iterations from `−ξ^x / D` to an update of 1e-12; the true residual `‖A t^x + ξ^x‖` | 22; 1.7e-12 | 22; 8.9e-13 |
| `⟨a, A b⟩` by the complex step against the tape's reverse mode `Aᵀ a`; `Γ3_rel[B]` against Γ3_rel | 2.3e-15; 1.8e-15 | 5.2e-15; 1.8e-15 |
| A residual of norm τ = 1e-6: the CPHF's on every column, t^x's on every coordinate, Λ's, the Z-vector's | 3.1e-3 τ, 3.9e-3 τ, 1.2e-3 τ, 0.56 τ | not run |

The parts' largest elements with every electron: the explicit 0.38, the
amplitudes' 0.32 (Q's 7.1e-4), the response 0.64, the sum 0.70
hartree/bohr². One analytic Hessian took about 60 s on 12 threads and
one dense gradient 8 s, the whole run 15 minutes.

Not checked by it: anything about batches, blocks, layouts or GPUs,
and the pieces' own forms of each tangent, which are their device cases.

The dipole derivative is checked by the references' generator,
`steps/tests/data/ccsd_hessian_reference.py`, which forms the field's
three perturbations from the dense script's `First` and `element` and
writes them into `ccsd_hessian.json`; the dense script itself is hashed
by `fb-cc`'s harness reference, so the field lives beside it. One run:

| Checked | Every electron | The 1s frozen | The ammonium |
|---|---|---|---|
| The dense dipole derivative against the Richardson difference of the dense relaxed dipole (the two plain differences 4.1e-7 apart on the waters) | 8.0e-11 | 8.0e-11 | 1.1e-10 e |
| Its sum over atoms less the charge | 2.0e-13 | 1.9e-13 | 3.7e-13 e |
| Its parts' sum against the half gauge's compact form; the response part from the stacks; the field second against first | 8.9e-15; 4.8e-15; 1.0e-15 | 1.6e-14; 8.2e-15; 1.8e-15 | 8.5e-15; 9.2e-15; 5.6e-16 |
| t^F against the amplitudes' central difference, with the coordinates' t^x | 3.3e-8 | 3.3e-8 | not run |
| A residual of norm τ = 1e-6: the CPHF's on every column, t^x's and t^F's, Λ's, the Z-vector's | 1.2e-2 τ, 3.5e-3 τ, 1.0e-3 τ, 5.3e-2 τ e | not run | not run |

At the chain's tolerances the CPHF and the Z-vector at 1e-10 move it
by 1.2e-12 and 5.3e-12 e; λ and t^x at 1e-9 in the update's largest
element, the residual norm's bound of about 5e-6 above, by at most 5e-9
and 1.8e-8 e, the latter a bound at the 1e-8 bar, not a measured miss.

## What a run measured

The chain's wall time at water, formaldehyde and benzene, by step and by
scope, with its counts of first-order sigmas and store passes, is in
[`measured/ccsd_hessian.md`](measured/ccsd_hessian.md), "What a run
measured", held to no bar.
