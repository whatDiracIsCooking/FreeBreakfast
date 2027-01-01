# Rust rebuild: the NEVPT2 gradient and the QD-NEVPT2 coupling

This page is the design of record for `[gradient]` beside `[nevpt2]`, the
analytic nuclear gradient of the SC- or PC-NEVPT2 energy of a one-root
DF-CASSCF and of one QD-NEVPT2 state of a DF-SA-CASSCF, and for `[nac]`
beside `[nevpt2] quasi_degenerate`, the QD-NEVPT2 derivative coupling
between two QD states, each at fixed and at dynamic weights, closed and
open shells. It is written before its milestone, as
[`casscf_gradient.md`](casscf_gradient.md) was, from
`cpp-final:src/nevpt2/gradient/README.md`, `cpp-final:src/nevpt2/nac/README.md`,
`cpp-final:src/pipeline/nevpt2_gradient/README.md` and
`cpp-final:src/pipeline/nevpt2_nac/README.md`, whose conventions, signs,
floors and refusals hold where this page does not restate them, with the
milestone's decisions in place of the C++ tree's. The dynamically weighted
and the open-shell cases are new. `docs/nevpt2/nevpt2.tex` is the
derivation: "The single-state gradient", "The QD-NEVPT2 gradient" and
"Interstate and derivative couplings" there are the equations this page
names, by label (`nevpt2.tex` eq. `zc`). The energy's page,
[`nevpt2.md`](nevpt2.md), holds the conventions, the layouts and the
config spelling this page reads. The page keeps what spans the pieces: the
decisions, the equations with every factor fixed, the coordinates of the
Z-vector's right-hand sides, the dynamic weights' derivation, the steps
and what each holds, the config and the bars.
Each piece's own spec is its rustdoc page ([`design.md`](design.md),
"Where a design lives"). Each rule it states has a row in
[`rules/nevpt2.md`](rules/nevpt2.md), "The NEVPT2 gradient and coupling". The NEVPT2
Hessian builds on this page (#3341).

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | Modules of `fb_mrpt::nevpt2` (`mrpt/gpu/src/nevpt2/`), safe Rust; the RDM adjoints' kernels are `fb-ci`'s (`fb_ci::rdm`), beside its forward 3-RDMs | The energy's crate and edges ([`nevpt2.md`](nevpt2.md), "The decisions"): the same link footprint, `unsafe` status and dependents, so no crate boundary has a reason |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set | The energy's ([`nevpt2.md`](nevpt2.md), "The decisions"), and the CASSCF gradient's |
| Where it runs | gpu0, the manager's J/K calls, transforms and derivative pass aside | As the energy's: one GPU's walk, nothing split but the manager's calls, so a result is the same on any GPU count by construction |
| The derivative pass | **One**: the CASSCF gradient's store, pairs and `EriManager::gradient_stores` pass ([`casscf_gradient.md`](casscf_gradient.md), "The store and the pairs"), the correlation energy's adjoint (h̄, Λ, X) entering as a caller's extra MO adjoint, the store `n_aux × n_mo × n_mo` when it is given | The gradient is linear in every density; the energy's adjoint is one more MO-basis density on the same derivative integrals, so no second pass and no new kernel |
| The functional | The energy as a function of (h, B, c) in the MO basis of the orbitals taken as they are, ε rebuilt from (h, B, γ) at every point ("The functional E(h, B, c)") | One reverse pass reaches every input; the pseudocanonical conditions are the Lagrangian's, not the functional's, since SC and PC are not invariant to an inactive rotation |
| The Z-vector | `fb_mcscf::zvector::BlockTenants::solve`, one column, its orbital, CI and rotation right-hand sides in the energy's rows ("The Z-vector's right-hand sides"); with dynamic weights its `Dynamic` term in the gradient's orientation | The solve that takes all three kinds of rows and the weights' rank-`nroots` term; the single solve takes an orbital right-hand side alone |
| A QD state | The functional E[W] = Σ_MN W_MN H_MN at W = u_K u_Kᵀ, linear in W, its trace 1 for a state and 0 for a coupling ("The QD functional and its Lagrangian") | u_K is an eigenvector of a symmetric matrix and needs no multiplier; the coupling's numerator is the same Lagrangian at W^PQ |
| Dynamic weights | Twice: through the CASSCF's condition (the solve's `Dynamic` term, u) and explicitly through γ_SA in ε and f^SA (q); the rest the fixed-weight Lagrangian at the converged weights for the mix ρ + q + u ("Dynamic weights") | Derived below; both are rank `nroots` |
| The coupling | d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^PT2, one derivative pass over their sum and one Z-vector a pair, h_PQ's folded with d^CAS + d^PT2's as one combination, or three of each apart (`[nac] pieces`) | The pieces are reported apart only when asked, and the Z-vector is linear in its right-hand side, so the sum needs one solve (the fold, Park 2020 Eqs. 51–52) |
| What is ported | The reverse halves alone: no forward tangent, Hessian-vector product, intersection, several-W solve or `[optimize]` | The Hessian's milestone builds the tangents and products (#3341); the rest has no consumer |
| References | Generated and committed, never recomputed in a test: at fixed weights the `cpp-final` goldens, carried; at dynamic weights and open shells, differences of this tree's own `[nevpt2]` energy | [`testing.md`](testing.md), "Finite-difference references are generated, not recomputed" |

## The module and its edges

`fb_mrpt::nevpt2` knows nothing of a step and allocates nothing, as the
energy's modules do ([`nevpt2.md`](nevpt2.md), "The module and its
edges"). The gradient adds:

- **`sc_adjoint`** (#3314, #3318, #3324) and **`pc_adjoint`** (#3319,
  #3321, #3325): the class walks backwards, each einsum's adjoint the same
  einsum with the output and an operand swapping roles, onto `EnergyBars`
  (`fb_mrpt::inputs`, a bar a field of `EnergyInputs`) and Λ; SC-QD's and
  PC-QD's couplings backwards at H̄ = W.
- **`adjoint`** (#3323, #3432): the functional E(h, B, c) and its
  builders (#3323), their reverse pass (#3432); **`qd_adjoint`** (#3328),
  E[W]'s.
- **`lagrangian`** (#3326, #3507, #3508, #3329, #3532, #3533, #3331): the Lagrangians, their
  Z-vectors and the symmetry gate, at fixed and dynamic weights.
- **`nac`** (#3317): the PT2 transition density, SC's and PC's.
- **`qd`'s `state_overlaps`**: the QD states' overlap across a step.

What it reads of the crate's top, which CASPT2's gradient reads too and
which never names `nevpt2` ([`crates/mrpt.md`](crates/mrpt.md), "What
the two theories share"):

- **`integrals`' adjoints** (#3312): h2e's, each slab's and the MO
  blocks', each adding onto Λ; **`intermediates`'** and
  **`class_solve`'s**, the RDM-only blocks' and the metric's.
- **`functional`**: the functional's shape, the orbital source term
  (#3433) and dm3's traces backwards.
- **`zc`** (#3315): z^c and Φ = ⟨z^c, f⟩'s adjoint.
- **`lagrangian`**: what follows a functional's adjoint, from z^c to the
  Z-vector and the gate.
- **`coupling`** (#3336, #3570): W^PQ and T^PQ, and the sum of the
  coupling's three functionals, h_PQ (#3332), d^CAS and d^PT2 (#3569).

What it reads of other crates: `fb_ci::rdm`'s adjoints of
`rdm3` (#3311) and `trans_rdm3` (#3313); `fb_mcscf::zvector`'s block
solve; `fb_mcscf::gradient`'s Lagrangian with a caller's extra MO adjoint
(#3316) and a symmetric combination of transition functionals over pairs
(#3320); `fb_mcscf::nac`'s combination Σ T_MN d_MN with a caller's density
D^X (#3322); `fb_mcscf::dynamic_weights`' W′ and `fb_mcscf::dynamic_response`'s
per-root Z-vectors. `fb-steps` holds `nevpt2_response` and the coupling,
`Nac<Nevpt2>` ("Steps").

## The equations

### Conventions

The energy's ([`nevpt2.md`](nevpt2.md), "Conventions and layouts") and the
CASSCF gradient's ([`casscf_gradient.md`](casscf_gradient.md),
"Conventions"): C's columns core (i, j), active (t, u, v, w), virtual (a,
b); the packed pairs x_pq, p > q, κ_pq = x_pq, κ_qp = −x_pq; B^L the
fitted three-index integrals in the MO basis, (pq|rs) = Σ_L B^L_pq B^L_rs;
the RDMs spin-summed. Every adjoint is a raw partial derivative at fixed
everything else: h̄ = ∂E/∂h_MO (`n_mo²`), Λ_L = ∂E/∂B^L
(`n_aux × n_mo × n_mo`), y = ∂E/∂c at fixed (h, B), unprojected. Every
gradient is `n_atom × 3`, hartree/bohr.

### The functional E(h, B, c)

Everything the class walks read is built from (h, B) in the MO basis of
the orbitals and the CI vector c (`nevpt2.tex`, "The energy as a function
of (h, B, C, c)"):

```text
F^I_pq = h_pq + Σ_j [2 (pq|jj) − (pj|jq)]
ε_p    = F^I_pp + Σ_tu γ_tu [(pp|tu) − ½ (pt|up)]          p core or virtual
h1e = F^I_tu,  h1e_v_si = F^I_ti,  h1e_v_sir = F^I_ai,  h1e_v_sr = F^I_at − Σ_u (au|ut)
```

h2e and the slabs are the energy's maps of B's blocks, and dm3, f3ca and
f3ac `rdm3`'s over (tu|vw). Three choices fix what is differentiated:

- **The orbitals are taken as they are.** ε is the generalized Fock's
  diagonal, never re-canonicalized: on the step's canonical orbitals it is
  their eigenvalues, and off them it is not. SC and PC are not invariant
  to a core–core or virtual–virtual rotation, so the pseudocanonical
  conditions f_ij = f_ab = 0 belong to the Lagrangian ("The inactive
  multipliers z^c").
- **ε moves with γ.** It is rebuilt from (h, B, γ) at every point, never
  an input, so its bar reaches γ, and so y, and (h, B). A check whose two
  sides both held ε fixed would differentiate another functional and
  agree.
- **dm1 and dm2 are traces of dm3**, dm2[p,q,r,s] = Σ_t dm3[p,q,r,s,t,t] / N
  and dm1 the same of dm2 (`nevpt2.tex` eq. `traces`), equal to
  `rdm12`'s to rounding on an N-electron vector. Their bars fold into dm3's
  by the trace's adjoint, so y is `rdm3`'s adjoint alone: no sigma vector
  and no symmetry of a 2-RDM's bar is assumed.

Beyond the energy's five MO blocks the builders read **B_cc whole** and
**B_vv's diagonal**; nothing reads B_vv off it.

### The reverse pass and the orbital source term

The walk's bars go onto `EnergyBars` and, through each slab's adjoint,
onto Λ; then each builder is run backwards, the last first: the orbital
energies and F^I's blocks onto the blocks', B_cc's, B_vv's diagonal's and
γ's bars; dm1 and dm2 into dm3; `rdm3`'s adjoint onto y and (tu|vw)'s bar,
and (tu|vw)'s builder onto B_aa's; the integrals' adjoints onto Λ, **B_cc's
bar onto Λ's core–core corner whole**; h̄ the F^I blocks' and the orbital
energies' bars at C^T h C's corners. h̄ and each Λ_L are symmetrized last,
(Λ_L + Λ_Lᵀ) / 2, since h and B^L are symmetric and every reader takes them
so. A builder's adjoint is its einsum's, the output and an operand swapping
roles, so no derivative is written by hand; a trace is an einsum with a δ
operand that takes no bar.

**The walks and (tu|vw)'s builder add onto a Λ target**
(`fb_mrpt::integrals::LambdaTarget`), each class walk generic
over it: the whole Λ, its bars at the correlated frame's corners, or the
block bars, `[x][y][Q]` over the frame, B_aa's, B_ca's, B_va's and B_cv's
(with a frozen core the tails of the builders' B_ca and B_cv bars, which
are over the whole core) and the walk's own B_vc bar, (tu|vw)'s onto
B_aa's. The block bars reach Λ a run of its orbital rows at a time,
`[p0..p1][q][Q]`, by `mo_blocks_adjoint_rows`, which the builders' whole
call `mo_blocks_adjoint` is over every row; each element gets the same
products either way, held at the batching bar of "The bars". A row run is
contiguous in Λ, so Λ can be formed a batch of rows at a time.

Along C → C (1 + θ) any functional of (h, B) with symmetric adjoints moves
by Σ θ_xy X_xy (`nevpt2.tex` eqs. `X`, `Xao`):

```text
X = 2 h h̄ + 2 Σ_L B^L Λ_L          A = X − Xᵀ,   dE = Σ_{p>q} κ_pq A_pq along C exp(κ)
```

X needs B^L_xq with x any orbital, formed without the full-range B by an
AO half-transform: Λ̃_q = Λ_q Cᵀ per q (one strided-batched gemm), D =
B_AOᵀ Λ̃ with B_AO read as an `(n_aux n_ao) × n_ao` matrix by its symmetry
in the pair, and X = 2 Cᵀ D + 2 h h̄. Every block of A has a reader: the
non-redundant blocks the Z-vector, core–core and virtual–virtual z^c,
active–active the gauge identity, which the gate checks.

### The inactive multipliers z^c

L = E + ⟨z^c, f⟩, f the generalized Fock over D = 2 on the core diagonal
and γ on the active block (γ_SA = Σ_r w_r γ_r for a state average, whose
core and virtuals are canonical over f^SA). Along κ_pq within one inactive
space f_pq and f_qp move by κ_pq (ε_p − ε_q) and nothing else f reads
moves at first order, so stationarity is one division a pair
(`nevpt2.tex` eq. `zc`, Park 2019 Eqs. 56–57):

```text
z_pq = z_qp = −A_pq / (2 (ε_p − ε_q))       p ≠ q, both core or both virtual
```

⟨z, f⟩ the full Frobenius sum, A the functional's. It takes A and ε and
nothing else, so it is SC's, PC's and QD's alike. **The degenerate-pair
rule**, under a gap of **1e-6 Eh**:

- |A_pq| above **1e-8**: refused, `Numerical`, naming both orbitals, the
  gap and |A|. SC's z grows as the inverse gap there, with no limit.
- |A_pq| at or under A's rounding bound, **n_mo² unit roundoffs of A's
  largest element**: z = 0. A pair across irreps, or at a symmetric point,
  where A carries no ratio.
- |A_pq| between the two but its quotient |A_pq| / (2 |ε_p − ε_q|) past
  **1e-8 / (2 · 1e-6)**, the largest a pair at the floor can carry: z = 0,
  the corner `cpp-final`'s `zc::multipliers` keeps. Without it an exact
  zero gap with A above the rounding bound would divide by zero.
- Otherwise the division. PC's A vanishes with the gap, A_pq = (ε_p − ε_q)
  K_pq with K_pq finite, so its z has the limit −K_pq / 2, and dropping it
  would be an error of O(z) in the gradient, not of O(gap)
  (#974's measurements, in `cpp-final:src/nevpt2/gradient/README.md`).

**Φ = ⟨z, f⟩'s adjoints**, at fixed z, with g_L = Σ B^L_rs D_rs and
w_L = Σ B^L_pq z_pq, B in the MO basis whole (z spans the virtual block,
which nothing else reads off its diagonal):

```text
Φ    = ⟨z, h⟩ + Σ_L w_L g_L − ½ Σ_L tr(z B^L D B^L)
h̄^Φ  = z          Λ^Φ_L = z g_L + D w_L − ½ (z B^L D + D B^L z)
𝒲    = ∂Φ/∂γ = Σ_L w_L B^L_aa − ½ Σ_L (B^L z B^L)_aa
y^c_r = w_r Σ_tu (𝒲 + 𝒲ᵀ)_tu E_tu c_r
X^Φ, A^Φ by the source term above
```

y^c is raw, as y is: one sigma of a one-body operator, no two-electron
part, batched over the roots and each scaled by w_r, so spin-free and in
each root's sector. One root is weight 1.

### The single-state Lagrangian

On a converged one-root CASSCF (`nevpt2.tex` eq. `L`):

```text
L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
```

E_corr's adjoint and Φ's add field by field: h̄, Λ, X, A and y + y^c. Then
the Z-vector (below), the gate, and one derivative pass with (Z, z) as the
Lagrangian's multipliers and (h̄, Λ, X) of E_corr + Φ as its extra MO
adjoint (`nevpt2.tex` eq. `total`): E_cas's and the multipliers' terms are
the ones `fb_mcscf::gradient` builds at the root's mix, and the extra
adjoint's are added to its densities and its store ("The derivative
pass").

### The Z-vector's right-hand sides

`fb_mcscf::zvector::BlockTenants::solve` takes its right-hand sides **in
the energy's rows** (its rustdoc, "The block solve"): over the packed pairs
b_o; each root's CI rows b_c,r off every root, the form of
`2 w_r Q H^x c_r`, Q = 1 − Σ_s c_s c_sᵀ; and a rotating pair's
`2 (w_r − w_s) H^x_rs`. The solve's own rows are those over 2 w_r and
2 (w_r − w_s), so a caller passes the raw derivatives of its functional
and the solve does the division. For a functional F, each row is ∂F along
its parameter:

| Row | What the caller passes | The solve divides it into |
|---|---|---|
| Orbital, pair p > q | b_o = g_F + pack(A), g_F the orbital gradient of F's CASSCF part | b_o |
| CI, root r | b_c,r = Q ȳ_r, ȳ_r = ∂(E_corr + Φ)/∂c_r raw | ȳ_r / (2 w_r), projected |
| Rotation, r < s rotating | b_Θ,sr = τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s | t_sr = τ_sr / (2 (w_r − w_s)) |

τ_sr is ∂F along c_r → c_r + θ c_s, c_s → c_s − θ c_r, the direction the
energy's `2 (w_r − w_s) H^x_rs` is taken along. The multipliers come back
in the solve's coordinates, z_c unweighted in PySCF's `gen_g_hop`
coordinates, root r's CI row `(H₀ − E_r) z_c,r + P H′(z_o) c_r = −P ȳ_r /
(2 w_r)`, and Θ for each rotating pair, which is what `fb_mcscf::gradient`'s
Lagrangian takes, so nothing is mapped back.

- **One root**, w = 1: b_o = g + pack(A), g the CASSCF's own gradient
  (below its convergence, kept), and b_c = Q (y + y^c). The solve's row is
  then the C++ tree's ½ (y + y^c) (`nevpt2.tex`, "Lagrangian, Z-vector,
  gate and nuclear term": `zvector`'s CI row is half of eq. `cp`'s).
- **A QD state** ("The QD functional and its Lagrangian"): b_o = g^ρ +
  Σ ζ_sr g^(sr) + pack(A), b_c,r = Q ȳ_r every root, and τ on the rotating
  pairs; the solve's rows are the C++ tree's ȳ_r / (2 w_r) and t
  (`nevpt2.tex` eq. `qd-tau`).

The tolerance is `[casscf] response_tolerance` on the true residual, the
solve's unreduced check after it ([`casscf_gradient.md`](casscf_gradient.md),
"The state-averaged Lagrangian"); a coupling's numerator scales it by its
H_eff gap in [1e-2, 1] hartree, as the CASSCF coupling does. **A root of
weight under 1e-8** (`ROTATION_WEIGHT_TOLERANCE`) has no CI row to divide
into and is refused, `InvalidConfig` naming the weights, before the solve.
**A saddle of the averaged energy** is refused by the block solve's probe
column, its first solve, before any column, taken once an H̃: the
Lagrangian's, h_PQ's and the combination's solves on one H̃ share its ρ.
Each QD Lagrangian entry takes a start λ₀ as its own (Z, z, Θ), an
earlier call's handed back; beside a ρ handed in
(`RelaxedHessian::probed`) it runs no probe.
QD tenants laid out with `coupled` (`Spans::qd`, `Spans::streamed`) take
`fb_mcscf::coupled`'s solve instead, the same multipliers by the
unreduced system, refusing a start, dynamic weights and a rotating pair,
`InvalidConfig`.
A refusal is a `Divergence` naming it
([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged
Lagrangian", the same function `casscf_response` runs). The point is the
cause, not the right-hand side: water's SA-2 over `active` [2, 3, 5, 6]
at C₂ᵥ (#3579) is refused there at (0.5, 0.5) and (0.7, 0.3), its QD
rows as A₁ as the CASSCF gradient's.

### The symmetry gate

L is stationary in every rotation, so its total X^L is symmetric in every
block; its antisymmetric part

```text
A^L = 2 (F − Fᵀ)(γ + γ_z, Γ + Γ_z) + A^Z + A^corr + A^{z^c}
```

F the generalized Fock at the root's RDMs plus z's transition RDMs, A^Z =
2 (F′ − F′ᵀ), F′ F's derivative along C (1 + ε κ(Z)) over every pair, the
redundant ones included, by the five-point stencil at ±s, ±2s, max |s κ| =
0.1, exact to the quotient's rounding since F is a polynomial of degree 4
in C. F′ is the gradient's derivative in the moved frame, and the
Z-vector solves the symmetric H̃: on the non-redundant pairs the two
differ by ½ [κ(Z), G], G the orbital gradient at the weighted RDMs, first
order in the point's own |g| and of the bar's size at a CASSCF converged
to 1e-8 (#3622), so the gate adds it there and the bar is left the
residues' own. **A block past 1e-8 is refused**, `Numerical`, naming it:
on the non-redundant pairs A^L is the Z-vector's residual, on the inactive pairs
z^c's, on the active pairs the gauge identity's, so a wrong factor names
its block. For a QD state the CAS part is at the mix's RDMs plus ζ's, z's
transition RDMs at the weights with Θ folded in, A^Z at the weighted RDMs.

**`[nevpt2_response] symmetry_gate = false` turns the gate off**: it is
a check, whose stencil costs 3.4 to 3.9 s a Lagrangian on L-RSB
(`experimental/step_redundancy/redundancy.md`), and a looser
`response_tolerance` can trip it while the gradient meets its bar
(decapentaene at 1e-6: 2.68e-8, `experimental/step_tolerances/tolerances.md`).
Off, the six blocks are zeros, the gate's own scratch is not planned (a QD
state keeps what ρ's gradient shares) and the step warns once. On or off
alone: sampling every n steps needs state across runs, so the caller sets
the key.

**A folded solve skips it**: h_PQ's Z-vector over its right-hand side plus
(E_Q − E_P) times the combination's ("The coupling") is not h_PQ's own,
so its six blocks are zeros and the Lagrangian warns once; the state's
gate, and h_PQ's under `[nac] pieces = true`, stand, and the folded
residual is still held to its tolerance.

### The derivative pass

`fb_mcscf::gradient`'s Lagrangian ([`casscf_gradient.md`](casscf_gradient.md),
"The state-averaged Lagrangian", "A mix") with a caller's **extra MO
adjoint** (h̄, Λ, X): the derivative of a functional E_x(h, B) at fixed C,
whose terms join the pass's (`nevpt2.tex` eq. `grad`):

```text
D   += C h̄ Cᵀ                                  the one-electron density
W   += ½ C sym(X) Cᵀ                           the energy-weighted density
S⁰_Q,xy += −½ Λ_Q,xy    every x, y               the store, at scale −1 against T over C on both sides
```

The store's rule ([`casscf_gradient.md`](casscf_gradient.md), "The store
and the pairs") at s = −1: a term s ⟨T, S⁰⟩ with S⁰ self-adjoint in the
pair has the derivative 2 s ⟨S⁰, dT⟩, so ⟨Λ, dB⟩ is S⁰ = −½ Λ, its Γ and
metric weight the store's own; Λ symmetric a row is what the rule asks.
**The store is then `n_aux × n_mo × n_mo`**, rows over every orbital, its
partner T the unfitted pairs over C on both sides; the CASSCF's own rows
are its occupied block, unchanged. With no extra adjoint nothing changes.
The metric's part is symmetric in the aux pair because every NEVPT2
quantity is built from (pq|rs), invariant to a rotation of the aux index.
One pass, whatever the case.

**Λ comes in two parts** (`MoAdjoint::lambda`): its leading orbital rows
on gpu0, in up to two pieces as the step's claims grant them, and the
rest on the host. The store's assembly takes the device rows down
through the pass's pinned end a run at a time and subtracts them on the
host, the host rows as before: the same doubles, so the pass is the
all-host one's. That crossing is once a pass, 16.19 GiB at L-RSB with Λ
whole on gpu0, about 5 s (p), until the store is assembled on gpu0 and
reads them in place. The Hessian's and the cubic's skeletons
(`adjoint_xy`, `adjoint_xyz`) take Λ on the host alone, and their plans
make no row of it resident.

**Adjoints at one C share the pass.** The QD states' and the coupling's
extra adjoints at one point have one partner, T over C on both sides, so
`Tenants::with_adjoints` forms T once and each adjoint's store, D, W and
pairs, then fits the k stores in one `EriManager::fit` and runs one
`EriManager::three_center_run` ([`gradient.md`](gradient.md), "One pass
for several adjoints"), each adjoint's pieces its own pass's within 1e-12
of their largest. `Tenants::combination` takes no extra adjoint, its
partner T over C_occ, so it stays a pass of its own.

### The QD functional and its Lagrangian

For any symmetric n × n W over the roots (`nevpt2.tex` eq. `EW`):

```text
E[W] = Σ_MN W_MN H_MN = Σ_M ρ_M E_M + Σ_MN W_MN C_MN        ρ = diag W
```

state K's energy at W = u_K u_Kᵀ, u_K H_eff's eigenvector (signed largest
component positive). Against a symmetric W the couplings' symmetrization
drops out, so the unsymmetrized C is differentiated. **The functional
mirrors E(h, B, c)'s over the shared orbitals**: one set of builders, ε
the **state-averaged** Fock's diagonal with γ_SA = Σ_r w_r γ_r rebuilt
from the roots at every point, each root's own dm3 with its f3s, each
ordered pair's transition dm3. **The reverse pass**: the QD walk at H̄ = W,
each transition pair's bars through the traces' adjoint and the transition
`rdm3`'s adjoint onto ȳ_bra and ȳ_ket (SC a pair at a time, PC every pair
after its walk); the shared builders backwards, γ̄_SA collecting in the
shared dm1 bar; each root's own dm1 bar taking w_r γ̄_SA, so **every root
carries ε's share through γ_SA**, its W_rr zero or not; then h̄, Λ, X, A as
one root's. γ̄_SA is returned, with ⟨γ̄_SA, γ_r⟩ a root.

The Lagrangian (`nevpt2.tex` eq. `qdL`):

```text
L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r
    + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
```

z^c over E[W]'s A and f^SA's ε, Φ^SA's adjoint at the weights, the two
summed, then from the summed raw ȳ (`nevpt2.tex` eq. `qd-tau`):

- **τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s**, the derivative along the pair's rotation;
- **a pair of equal weights** (within `ROTATION_WEIGHT_TOLERANCE` of the
  larger) is no parameter of E_SA, so ⟨c_s|H|c_r⟩ = 0 takes its own
  multiplier, **ζ_sr = −τ_sr / (E_s − E_r)**; its terms are ζ_sr g^(sr),
  the orbital gradient of ⟨c_s|H|c_r⟩ (the core off), in b_o, and the
  Hellmann–Feynman term of Σ ζ_sr ⟨c_s|H|c_r⟩, a symmetric combination of
  transition functionals at ω = 0 in the same derivative pass;
- **a pair of unequal weights** is a rotation row, b_Θ,sr = τ_sr.

Two CASSCF roots under **1e-8 hartree** apart that ζ divides by are refused,
`Numerical`, naming both: the state gradient does not exist at a degenerate
reference pair, SC's diverging and PC's depending on the direction of
approach (#892's measurements, in
`cpp-final:src/nevpt2/gradient/README.md`). A QD state within 1e-8 of
another is refused likewise: u_K has no derivative there.

**The W form.** Everything in L is linear in W but the core energy, which
Σ_M ρ_M E_M carries at tr W. The derivative pass takes the mix ρ = diag W
at ω = tr W: **tr W 1** (a state, ρ_r = u_rK² ≥ 0) or **0** (a coupling's
W^PQ, the core off). g^ρ is the Fock's gradient at the ρ-weighted RDMs,
affine in them, its core part ω times. A W of any other trace, not n²
long, not symmetric to 1e-12 or not finite is refused, `InvalidConfig`.
So G(W₁ + W₂) = G(W₁) + G(W₂) over the traces taken.

### Dynamic weights

With `[casscf] dynamic_weights_beta` the weights are w(E_cas), sech² of
the CASSCF roots' energies ([`casscf.md`](casscf.md), "Dynamic weights"),
W′_rs = ∂w_r/∂E_s, each row and column summing to 0, not symmetric. The
QD energy E_K = F(x, R, w) reads them **twice**: through the CASSCF's
condition, which fixes the orbitals at the weights, and **explicitly**,
through γ_SA = Σ_r w_r γ_r in ε and in f^SA, whose pseudocanonical
conditions hold over the weights' Fock.

**The explicit derivative.** At fixed weights, the inactive rotations are
eliminated by z^c, so the reduced functional F = E[W] + Φ^SA is stationary
in them and its total derivative in w_r at fixed orbitals, CI and geometry
is the partial of the Lagrangian's two explicit readers:

```text
p_r = ∂(E[W] + Φ^SA)/∂w_r = ⟨γ̄_SA + 𝒲, γ_r⟩
```

γ̄_SA E[W]'s shared dm1 bar ("The QD functional and its Lagrangian") and
𝒲 = ∂Φ/∂γ ("The inactive multipliers z^c"), a Frobenius dot each. E_r
(the CASSCF energies in Σ ρ_r E_r) read no weight, and the multipliers'
CI and rotation terms carry (H − E_r) c_r and ⟨c_s|H|c_r⟩, zero at the
solution with every derivative in w.

**The CASSCF's condition.** As [`casscf_gradient.md`](casscf_gradient.md),
"Dynamic weights", has it, with x the CASSCF's parameters (the
non-redundant rotations, the CI, the rotations among the roots), G = [g_r]
the roots' gradients over them and J the fixed-weight operator of the
block solve (the CASSCF's electronic Hessian; `nevpt2.tex` eq. `cp`),
the orbitals satisfy Σ_r w_r(E(x, R)) g_r(x, R) = 0 and

```text
(J + G W′ Gᵀ) ẋ = −(Σ_r w_r ∂_R g_r + G W′ ∂_R E)        dE_s/dR = ∂_R E_s + g_s · ẋ
```

**The derivation.** With b = ∂_x F at fixed weights, the right-hand side
of the table above,

```text
dE_K/dR = ∂_R F + b · ẋ + Σ_r p_r dw_r/dR
        = ∂_R F + b · ẋ + Σ_rs p_r W′_rs (∂_R E_s + g_s · ẋ)
        = ∂_R F̃ + b̃ · ẋ,        F̃ = F + Σ_s q_s E_s,   q = W′ᵀ p,   b̃ = b + G q
```

So the explicit weights are the functional F̃ at fixed weights:
**q_s = Σ_r W′_rs p_r**, Σ_s q_s E_s added to the functional. That is the
CASSCF's dynamic gradient of a functional with right-hand side b̃, whose
multipliers solve the transpose of the system above:

```text
(J + G W′ᵀ Gᵀ) z = −b̃            J z = −(b̃ + G u),   u = W′ᵀ Gᵀ z
```

and by Woodbury over the roots' Z-vectors z_r = −Y_r = −J⁻¹ g_r, which
`fb_mcscf::dynamic_response` solves once a root, with M = GᵀY
(symmetric, as the CASSCF gradient's) and λ₀ = −J⁻¹ b̃ the fixed-weight
solve:

```text
(1 + M W′ᵀ) a = Gᵀ λ₀          z = λ₀ − Y W′ᵀ a          u = W′ᵀ a
```

an `nroots × nroots` LU on the host, a pivot at or under 1e-12 of the
largest refused `Numerical` naming β. **This is the gradient's orientation,
W′ᵀ**: the block solve's `Dynamic` term is the CP-CASSCF's, J + G W′ Gᵀ
([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights": λ^x and z
solve transposed systems), so the NEVPT2 Lagrangian asks the solve for the
transposed term, `BlockTenants::solve_transposed`, and reads u off its
z: Gᵀ z = a (#3331).

**The result.** dE_K/dR is the fixed-weight Lagrangian at the converged
weights of the functional

```text
F̃ + Σ_s u_s E_s = E^corr[W] + Φ^SA + Σ_s (ρ_s + q_s + u_s) E_s
```

**the mix v = ρ + q + u** in Σ ρ_s E_s's place, its multipliers z, the
extra adjoint E^corr[W] + Φ^SA's at the converged weights. q and u each sum
to 0, W′'s rows and columns doing, so v sums to tr W and the core's
switch ω is unchanged. In the solve's rows, q and u reach the orbital rows
alone, b̃_o = b_o + Σ_s q_s g_s and the u term; z^c is unchanged.

**Why the CI and rotation rows are unchanged.** G has no CI or rotation
rows: at eigenvectors ∂E_s/∂c_s = 2 Q (H − E_s) c_s = 0 and E_s's
derivative along a pair's rotation is 2 ⟨c_r|H|c_s⟩ = 0, so neither q's
Σ q_s E_s nor the G W′ᵀ Gᵀ term adds to them; and p is a derivative in w at
fixed c, which leaves ∂F/∂c_r, ȳ_r, as it is at the converged weights. So
the weights reach the CI only through the orbitals, and b_c and b_Θ are the
fixed-weight ones. Nor do they reach z^c: E_s is invariant to an inactive
rotation, so q and u add nothing to A's inactive blocks. Every pair of
roots of distinct energies has distinct weights, so at dynamic weights τ
goes to the rotation rows and ζ is zero but for weights within
`ROTATION_WEIGHT_TOLERANCE`.

With W′ = 0 q and u vanish and this is the fixed-weight Lagrangian. The gate is taken at the mix v.

### The uniform perturber space

With `perturbers = "uniform"` ([`nevpt2.md`](nevpt2.md), "The uniform
perturber space") E[W] is the union space's, its reference block h_rs =
⟨c_r|H|c_s⟩ whole: E[W] = tr(W h) + Σ_MN W_MN C_MN. The reverse pass
takes every ordered pair's f3s back through the pair's `trans_rdm3_f3`
(`Tenants::qd_lagrangian_uniform_rows`), its ȳ the couplings' alone.
h's off-diagonal part is zero at the roots, but not its derivative:
Σ_{r<s} 2 W_rs ⟨c_s|H|c_r⟩ is a term of the functional, so **every pair
takes ζ_sr = 2 W_rs**, its orbital gradient and Hellmann–Feynman term as
above, and the whole functional's **τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s + 2 W_rs
(E_s − E_r)**. At a state's W, E_K turns with no rotation of the roots
at fixed orbitals, so τ_sr = u_Kᵀ [A_sr, H_eff] u_K = 0 at an
eigenvector: **an equal-weight pair takes no multiplier of its own**,
nothing divides by the CASSCF gap, and **two CASSCF roots under 1e-8
hartree are not refused**: the uniform state gradient exists at a
CASSCF intersection. max |τ| over those pairs, of the largest |ȳ|
element, is reported, `QdLagrangian::tau`, under the CASSCF's
`conv_tol_grad`. A pair of unequal weights, fixed or dynamic, is a
rotation row, b_Θ,sr = τ_sr, and p, q, u and the mix are unchanged. A
coupling's W^PQ (trace 0, the core off; "The coupling") has τ_sr = (E_Q
− E_P) u_Pᵀ A_sr u_Q ≠ 0, so in this Lagrangian an equal-weight pair
takes **ζ_sr = 2 W_rs − τ_sr / (E_s − E_r)**, which is the W form's
−τ_sr / (E_s − E_r) at ȳ without the reference block, and its refusal:
two such roots under 1e-8 hartree are `Numerical`, naming both. A W
neither a state's nor a coupling's is refused, `InvalidConfig`.

### The coupling

With Ψ⁽⁰⁾_P = Σ_M |M⟩ R_MP and Ψ̃_P = Σ_M (|M⟩ + |Ψ⁽¹⁾_M⟩) R_MP, R H_eff's
eigenvectors over the CASSCF roots (`nevpt2.tex`, "The derivative
coupling"; Park 2020 Eqs. 45–50):

```text
d_PQ  = ½ [⟨Ψ⁽⁰⁾_P|∇Ψ̃_Q⟩ + ⟨Ψ̃_P|∇Ψ⁽⁰⁾_Q⟩]
      = h_PQ / (E_Q − E_P) + d^CAS + d^PT2
h_PQ  = R_Pᵀ (∇H_eff) R_Q = G(W^PQ)          W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ),  tr W^PQ = 0
T^PQ  = ½ (R_P R_Qᵀ − R_Q R_Pᵀ)
d^CAS = Σ_MN T^PQ_MN ⟨M|∇N⟩                   d^PT2 = Σ_xy D^PT2_xy ⟨φ_x|∇φ_y⟩
D^PT2_xy = Σ_MN T_MN ⟨Ψ⁽¹⁾_M|E_xy|N⟩
```

**d_PQ is the average of two mixed overlaps, not ⟨Ψ̃_P|∇Ψ̃_Q⟩.** It is
Park and Shiozaki's definition for (X)MS-CASPT2 (2017, Eq. 30), whose
second-order energy has the nuclear kinetic energy between a reference
state and a corrected one. ⟨M|Ψ⁽¹⁾_N⟩ = 0 at every geometry, so
⟨M|∇Ψ⁽¹⁾_N⟩ = −⟨Ψ⁽¹⁾_N|∇M⟩: the average's two first-order terms are equal
and make one d^PT2, the average's ½ being T^PQ's. ⟨Ψ̃_P|∇Ψ̃_Q⟩ has both at full weight,
2 d^PT2, and ⟨Ψ⁽¹⁾_M|∇Ψ⁽¹⁾_N⟩ at second order, so a difference of the
corrected states' own overlaps is not d_PQ.

- **h_PQ** is the W form at W^PQ, the core off; its Z-vector at the
  gap-scaled tolerance. **d^NEV** = h_PQ / (E_Q − E_P) is R's own
  derivative.
- **d^CAS** is `fb_mcscf::nac`'s combination at T^PQ: the pairs'
  numerators as one symmetric combination of transition functionals at
  Σ_{M<N} 2 T_MN / (E_N − E_M) (γ^(MN), Γ^(MN)), one Z-vector, plus the
  CSF term ½ G[Dᵀ − D] at D = C_a γ^T C_aᵀ, γ^T = Σ T_MN γ^(MN).
- **d^PT2**: Ψ⁽¹⁾_M lies outside the active space, so ∇ reaches it only
  through |N⟩'s orbitals. It is the combination at T = 0 with the caller's
  density D^X = D^PT2: its basis motion ½ G[C (D^Xᵀ − D^X) Cᵀ] and its
  orbitals' response, D^X − D^Xᵀ in A's place in the orbital right-hand
  side, no CI or rotation rows. **D^PT2** is nonzero on (t, i), (a, t) and
  (a, i) alone, one class each (Si, Sr, Sir), from the T-weighted
  transition dm1 and dm2 and the amplitudes: SC one more walk of the Sr,
  Si and Sir slabs over the amplitudes the QD walk hands over, PC each
  state's own Sr, Si and Sir walks again, each amplitude read as its walk
  forms it and none held (#4358) (`nevpt2.tex`, "The PT2 transition
  density"). T is checked
  antisymmetric to 1e-12 of its largest element.
- **One Z-vector a pair, or three apart**: with `[nac] pieces`, h_PQ's,
  d^CAS's and d^PT2's, each its own right-hand side, so the pieces can be
  reported apart, and three derivative passes. Without, one pass over
  their sum by the options' coefficients, and d^CAS's and d^PT2's sum is
  one combination, at T^PQ with D^X = D^PT2, whose right-hand side joins
  h_PQ's at E_Q − E_P (the fold, Park 2020 Eqs. 51–52): the Z-vector, Θ
  and u are linear in the right-hand side and the basis motion in T and
  D^X, so it is one solve, at the tighter of h_PQ's and the root gap's
  tolerances, in place of three, and its error is at most each piece's
  (#4163, #4843).
- **The options** are the CASSCF coupling's, `mult_ediff` and `use_etfs`,
  ΔE = E_Q − E_P, csf the CSF part of d^CAS plus d^PT2's basis motion:

| `mult_ediff` | `use_etfs` | The total |
|---|---|---|
| false | false | h_PQ / ΔE + d^CAS + d^PT2 (the default) |
| false | true | h_PQ / ΔE + d^CAS + d^PT2 − csf |
| true | false | h_PQ + ΔE (d^CAS + d^PT2) |
| true | true | h_PQ + ΔE (d^CAS + d^PT2 − csf) |

  Without `mult_ediff` an H_eff gap under 1e-10 hartree is `Unsupported`;
  QD states within 1e-8, and two CASSCF roots within 1e-8 that T^PQ
  couples, are refused, `Numerical`, naming them.
- **Bra P, ket Q**: d_PQ = −d_QP, h_PQ = h_QP. d_PQ changes sign with the
  CI phases as R carries them, s_m(P) s_m(Q), m(P) the index of R_P's
  largest component; nothing fixes a phase.

**Dynamically weighted.** Each functional takes the dynamic weights
through its own right-hand side. **h_PQ** is the dynamically weighted W
form at W^PQ: q and u, the mix ρ + q + u summing to 0. **d^CAS and
d^PT2** take u alone, by the CASSCF coupling's dynamically weighted path
at their own right-hand sides (without `[nac] pieces`, h_PQ's transposed solve over the fold carries them by linearity) ([`casscf_gradient.md`](casscf_gradient.md),
"Dynamic weights"): neither reads the weights but through the orbitals.
D^PT2 depends on the weights through ε over γ_SA, but it multiplies
⟨φ_x|∇φ_y⟩ and is not differentiated, so the weights reach d^PT2 only
through the orbitals' response, which u carries; no q.

**Under the uniform perturber space** ("The uniform perturber space")
h_PQ is the uniform W form at W^PQ; d^CAS is unchanged, so two CASSCF
roots within 1e-8 that T^PQ couples are still refused. D^PT2 is over the
union space's Ψ⁽¹⁾_M, `nac::uniform_pt2_transition_density`: each of
Sr, Si and Sir walks its stacked span once at the model space's h whole,
each amplitude added into its block's row t as the walk forms it. The
pieces, the fold and the dynamic weights are as above.

### The states' overlap across a step

```text
S_IJ = Σ_MN R_MI(x₀) ⟨M(x₀)|N(x₁)⟩ R_NJ(x₁)
```

`qd::state_overlaps`, on the host, over the CASSCF roots' overlaps with
orbitals that follow the nuclei ([`casscf_gradient.md`](casscf_gradient.md),
"The overlaps of orbitals that follow the nuclei") and the two points' R,
which `nevpt2_response.json` carries without `[nac]`. It takes the
coupling's place in a scheme that asks for no vector anywhere, since S is a
number along the step.

- **The states are the model functions** Ψ⁽⁰⁾_I: Ψ⁽¹⁾'s share, d^PT2's, is
  0.7 % of the coupling on decapentaene and 2 % on PSB3
  (`experimental/step_state_overlap/`).
- **A caller reads the whole S.** Where the states turn by a finite angle,
  as near an intersection, (S − Sᵀ)/2 alone is unsound: S's symmetric part
  is then of first order in the step.

## Frozen core

The gradients take `[nevpt2] frozen_core` ([`nevpt2.md`](nevpt2.md),
"Frozen core"); the coupling refuses it. **The split is by reader**: the
builders (F^I's blocks, d, g, ε) run over the whole core, so h1e, every
`h1e_v_*` value and ε are the all-electron ones; the class walk reads the
correlated frame, the MO blocks from the first unfrozen column, e_core,
`h1e_v_si` and `h1e_v_sir` over the correlated core. **The reverse pass is
that split backwards**: the walk's bars land at the correlated offsets of
the builders' (the frozen columns' bars zero), and its Λ, `n_aux (n_mo −
n_f)²`, is added at the whole Λ's corner (n_f, n_f). From there h̄, Λ, X, A
and ε are the whole frame's. **z^c is unchanged and covers the new
pairs**: the core is canonicalized whole and then frozen, so f_ij = 0 holds
over every core pair; a frozen–correlated pair has A ≠ 0 (its rotation
moves an orbital into or out of the classes) and takes the division as it
is, a frozen–frozen pair A = 0 to rounding. Nothing else changes: the
frozen core reaches the Z-vector, the gate and the pass through A, h̄, Λ, X
and y alone.

## Open shells

Every statement above is over spin-summed RDMs and spin-free operators:
`rdm3`'s and `trans_rdm3`'s adjoints take any N_α and N_β (#3311, #3313),
y^c is a sigma of the spin-summed E_tu, f and ε are the spin-summed Fock's,
the CSF matrix and D^PT2 are spin-summed one-particle densities, and the
CASSCF's Lagrangian and its Z-vector already take an open-shell state
average ([`casscf_gradient.md`](casscf_gradient.md), "Config": an ROHF
start is taken). **Nothing in the equations changes.** What the C++ path
assumed and this one does not: its step refused N_α ≠ N_β, and every
footprint and sigma there was over one string set. Each root is the
M_S = S component of its multiplet, all of one spin. The steps hold no
closed-shell assumption either: `nevpt2_response`'s tenants, files and
walks are over the reference's (N_α, N_β) string sets, as
the CASSCF's `df_gradient`'s and `gradient`'s are, so `[gradient]`
beside `[nevpt2]` takes an open shell, one root and a QD state alike,
with nothing changed but the refusal lifted (#3335), and `[nac]`
beside it the same (#3337): `nevpt2_response`'s coupling solves and
`Nac<Nevpt2>`'s sum read the transition densities over those string sets
too. The open-shell references, a
doublet's state-specific and QD gradients (#3761's skew water cation,
STO-3G, one root and the SA3 at equal weights: the cation's two lowest
doublets are of different Cs irreps, so a QD over them alone would not
couple) and two doublet states' coupling, are differences of this tree's
own energy, the only check the open-shell path has (#3335, #3337).

## Perturbers empty by symmetry

At a symmetric geometry an SC perturber can be empty by symmetry: its
slab row meets no active orbital of the irrep it needs, so P_t V|Ψ⟩ = 0.
**The gradient takes the energy's guard as it is, PySCF's absolute
|N| ≤ 1e-14, and no other** (#3430): no guard relative to a class's
largest norm, which would drop perturbers PySCF keeps and move the energy
off its references, and which would drop real ones: the C++ measured
kept perturbers of norm 3e-11 that move the gradient by 5e-9 (its
Hessian README's SC conditioning refusal, at `cpp-final`).

**Why the gradient is the derivative there.** A perturber's norm is a
squared norm, N_t = ‖v_t‖², v_t = P_t V|Ψ⟩, and its Dyall element H_t =
⟨v_t|H_D|v_t⟩ a quadratic form in the same vector. Along any direction in
which the RDMs are one CI vector's and the integrals one set of
orbitals', which is every nuclear direction, symmetric or not, Ṅ_t =
2⟨v_t, v̇_t⟩ and Ḣ_t = 2⟨v_t|H_D|v̇_t⟩, both zero where v_t = 0. So an
empty perturber's share of dE/dR is zero, its energy at least second
order in a direction that breaks the symmetry
([`nevpt2_hessian.md`](nevpt2_hessian.md), "SC", takes that order). The
walk computes such a norm as rounding of zero, under the guard, and the
reverse gives a dropped perturber no bar, so the analytic gradient's share
is zero too. A null row whose rounded norm landed past 1e-14 would be kept
at c_t = −1 / (Δ_t + H_t / N_t) of two rounded numbers, and its bars
reach the gradient only through Ṅ_t and Ḣ_t, themselves rounding of zero:
its share is rounding times c_t, not a term of the derivative.

**Where it fails, and why that is no gradient's.** #3318's adjoint tests
moved every field of `EnergyInputs` along a random direction: the RDMs
then leave every CI vector's, N_t is no longer a squared norm, and an
empty perturber's N_t and H_t take first-order parts a and b, so the
difference sees −a² / (Δ a + b) where the bars see nothing. Those tests
mix the inactive orbitals instead (`nevpt2_sc_adjoint_device.rs`); no
nuclear direction is of that kind.

**The check**: formaldehyde at its C₂ᵥ geometry (`nevpt2_gradient.json`'s
`h2co_ccpvdz`), whose active orbitals span a₁, b₁ and b₂ but not a₂, so
53 Sijr tuples and 365 Srsi tuples, whose inactive orbitals' irreps
multiply to a₂, are empty. The SC walk the gradient runs drops exactly
those, as PySCF's `_norm_to_energy` does at the point, and its gradient
holds to the carried Richardson values at 1e-6 hartree/bohr ("The bars").

## Steps

What these steps share with every method's derivatives, the property
steps and the density contract, is [`derivatives.md`](derivatives.md)'s:
NEVPT2's gradient is the CASSCF's, `Gradient<Casscf>` over
`DfGradient<Casscf>`, `Densities<Casscf>` and
`OneElectronGradient<Casscf>`, behind `nevpt2_response`, a run of NEVPT2
taking the CASSCF's rows ("One registry row an instantiation", built,
#3936).

After `[casscf]` ([`casscf.md`](casscf.md), "The loop"):

```text
one root, a QD state,  scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
or several QD states:
a QD coupling:         scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ nac
a QD state and a       scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
coupling:                                                              └──────────────────────────────────┴─ nac
```

Beside `[gradient]`, `nac` takes the coupling's one-electron terms from
`one_electron_gradient`, which sweeps them with the state's.

`nevpt2_response` takes `casscf_response`'s place, which the plan does not
hold beside it, and **no `nevpt2` energy step is planned**: the adjoint's
forward pass is the energy, and E_corr, H_eff and its eigenvectors are its
own.

**Built (#3327, #3530)**: `fb_steps::Nevpt2ResponseStep`, an
intermediate the CASSCF's `df_gradient` asks for beside `[nevpt2]` in
`casscf_response`'s place. It builds the point as `casscf_response` does
(H̃ at the root's RDMs), h over every orbital by two gemms and B over
every orbital pair whole by one `EriManager::transform` of C by C, a
tenant of its scratch, and runs `lagrangian::Tenants::lagrangian` over
the contraction's class walk backwards, its walk scratch the whole walk's
capped at 1 GiB of each kind and never under one row's. Its `Output` is Z
and z on gpu0, z^c, h̄, Λ and X on the host (`MoAdjoint`'s layouts), the
class energies and the diagnostics; its files, written under
`[nevpt2_response] write`, are `nevpt2_response.json` and the arrays
([`step_files.md`](step_files.md)). The CASSCF's `df_gradient` then takes Z and
z as the CASSCF's multipliers at the root's one-hot mix and the extra
adjoint through `fb_mcscf::gradient::Tenants::with_adjoint`, its store and
partner `n_aux × n_mo × n_mo` on the host (`adjoint_fits`, a too-small
`[eri] mem_per_gpu` refused before the SCF), and the CASSCF's `gradient` sums as
it does, `gradient.json` holding the NEVPT2 energy and the response's
record ("Config"). `[nevpt2]` is the response's options, held by the
plan, and refuses with `[gradient]` the keys of "Config". `frozen_core`'s count is
the functional's frozen orbitals (`fb_mrpt::functional::Functional`),
the walk's scratch charged at the correlated frame.

**Built (#3330)**: of QD state K (`[gradient] root` with
`quasi_degenerate`, fixed weights), `nevpt2_response` builds the point at
the weights (H̃ at the weighted RDMs over every root) and first runs E[W]'s
builders and the QD walk **forward** on the Lagrangian's own tenants
(`lagrangian::Tenants::qd_forward`): H_eff = E δ + ½ (C + Cᵀ) is the
functional's own, at the orbitals as they are, and its eigenpairs
(`fb_mrpt::class_solve::heff`, on the host) give
W = u_K u_Kᵀ (`lagrangian::state`), the state and its gap refused within
1e-8. `nevpt2_response.json`'s `quasi_degenerate` holds the eigenpairs once
for the run, with `[nac]` or without: `eigenvalues` ascending, and
`eigenvectors`, R_MI (CASSCF root M, QD state I) at `M + n I`, column I
u_I, its largest component positive: `nac.json`'s to the bit, and at fixed
weights R_MK² state K's `mix`.
Then `lagrangian::Tenants::qd_lagrangian` at W. Its `Output` adds
the mix ρ, ζ's pair matrix and Θ over every pair, which
the CASSCF's `df_gradient` passes to `with_adjoint` with z over every root, ζ's
symmetric combination in the same pass; `gradient.json`'s `energy` is
H_eff's K-th eigenvalue. The layout's QD tenants are laid out only over two
or more roots, so a one-root run's is the single state's, span for span.
With `[gradient] roots` (#5095) the point, the forward walk and H_eff run
once, then each state's Lagrangian in order on the same tenants, the last's
walk beside a coupling's seed: the scratch is one state's (with no coupling,
plus an `n_mo²` host end), the `Output` one entry a state. The CASSCF's `df_gradient`
takes every state's adjoint in the list's order, then a coupling's
h_PQ, in one shared pass ("The derivative pass", `with_adjoints`), the
pieces' after it, a block a pass (#4984);
`densities` carries every pass's D and W past the first, and
`one_electron_gradient` sweeps them once, each state's terms apart in its
`Output`, a state's after another's, and `gradient` sums each state's, its
total `k × n_atom × 3` in the list's order (#4845).

**Built (#4880)**: under `perturbers = "uniform"` each QD state is the
uniform space's ("The uniform perturber space"): the streamed tenants at
`qd_adjoint::uniform_streamed_scratch`, the forward over `uniform_f3s`
and `pc_effective_hamiltonian_uniform` at h whole, then
`qd_lagrangian_uniform_rows` at W. The record says `"perturbers":
"uniform"` and each state's `tau`; a load of the other space is refused.
A coupling beside it (#4881) takes h_PQ's Lagrangian at W^PQ the same
way, one seed a walk, and D^PT2 over the same forward's f3s.

**Built (#3334)**: of a QD coupling (`[nac] states = [P, Q]` beside
`quasi_degenerate`, fixed weights, every electron), `nevpt2_response`
runs E[W]'s elements forward, H_eff's eigenpairs and the pair
(`fb_mrpt::coupling::pair`), D^PT2 at T^PQ over a second forward walk of the
diagonal pairs' kets, h_PQ's Lagrangian at W^PQ
(`lagrangian::Tenants::qd_lagrangian`), then d^CAS's and d^PT2's solves
(`fb_mcscf::nac::Tenants::combination`); the
forward walk and H_eff are one function, `qd::spectrum`, which a QD
state's solve runs too. Its
`Output` holds the coupling's in a part of its own, `Coupling`: h_PQ's
(Z, z), z^c, extra adjoint, ρ^PQ, ζ and Θ (`Coupling::h_pq`), and beside
them d^CAS's and d^PT2's (Z, z), Θ, pair coefficients P and basis-motion
matrices; a coupling-only run's state multipliers and adjoint are empty. With `pieces = false`
their sum's right-hand side (`fb_mcscf::nac::Tenants::combination_rhs`)
comes before h_PQ's rest and joins its one solve at E_Q − E_P (#4843): the
pieces' multipliers and u are zeros, their P, which joins ζ's pair matrix at
E_Q − E_P, and basis motion in d^CAS's place. A record without `coupling`'s
`tolerances`, written before the fold, is refused by key. So the CASSCF's `df_gradient` runs the QD state's one pass, at h_PQ's in the state's place, over h_PQ +
(E_Q − E_P)(d^CAS + d^PT2) without their CSF terms; with `pieces = true`
it runs that pass at h_PQ's alone and then `fb_mcscf::gradient::Tenants::combination`
at each piece's. `Nac<Nevpt2>` sums each pass by `Nac<Casscf>`'s host terms,
the CSF terms by its half derivative at the basis-motion matrices, and
the total by its combine, the pass's sum divided by E_Q − E_P (times it
under `mult_ediff`), so both settings share one formula. Its table is
`[nac]`, its `load` and `write` beside the coupling's keys (#3938);
`[nevpt2_nac]`, folded into it, is refused by name
([`derivatives.md`](derivatives.md), "One registry row an
instantiation").
`frozen_core` beside it is refused.

**Built (#4144)**: `[gradient]` beside the QD coupling plans both
properties in one run over one ERI, SCF, CASSCF and `nevpt2_response`,
the step widened, not a second one: its point (the prelude, H̃) is built
once and E[W]'s forward walk and H_eff run once (`qd::spectrum`), its
builders held (`lagrangian::Tenants::hold_forward`, #4348) so the
state's Lagrangian, h_PQ's and D^PT2's forward walk read them and none
builds again (a coupling alone builds once too), then
QD state K's Lagrangian, its multipliers and adjoint kept in the
state's fields, then the coupling's solves in `Coupling`'s, h_PQ's
over the same host ends after the state's are kept. E[W]'s walk
backwards runs once over both seeds, W^K and W^PQ, before the state's
Z-vector (`lagrangian::Tenants::qd_backwards_rows`, the `E[W] backwards`
scope once, #4568), then each seed's rest (`Tenants::qd_rest_rows`),
the state's then h_PQ's; a run of one of the two walks once at its own
W. The two solves stay
apart, their right-hand sides being different functionals'; one solve of
both columns is not built. `nevpt2_response.json`'s top level and
`quasi_degenerate` are state K's, and h_PQ's Φ, z^c's largest, smallest
inactive gap and gate move into the record's `coupling` (a coupling
alone writes them in both places). The CASSCF's `df_gradient` runs the
state's pass first, the one `densities` and `gradient` read, and the
coupling's one or three after it, which `Nac<Nevpt2>` reads as the last
of the passes; two passes over two densities in one is #4309, parked.
`gradient.json` and `nac.json` are written as each alone writes them.
What the second property holds across the first is its multipliers and
adjoint on the heap and its Z and z on gpu0 (`count + n_roots · dim`
doubles); the step's scratch is one layout, the coupling's tenants
beside the state's walk, so the response's device peak is the coupling
alone's plus what the walk over two seeds holds: a second set of the
builders' bars (`qd_adjoint::streamed_lens`' second count), a second ȳ
(`n_roots · dim`), h_PQ's h̄ (`n_mo²`, in the Lagrangian's tenants while
the state's rest runs) and
the walk's scratch at two seeds. On the heap both Λ are held, the state's and h_PQ's, each
`n_aux n_mo²` (5.4 GiB on L-RSB's cc-pVDZ, CAS(6,6)), each an `Output`
field `df_gradient` reads, declared in the budget; and one more pass's
W_PQ, D and W. `examples/qd_nevpt2_gradient_nac.toml` is the run. `[nac]` beside `[gradient]` under `[casscf]` alone stays
refused: `casscf_response` solves one functional.

**Built (#3333)**: with `[casscf] dynamic_weights_beta` beside the QD
state, `nevpt2_response` takes each root's g_r at its own RDMs and,
after H̃, one Z-vector a root at it,
`fb_mcscf::dynamic_response`'s solves as `casscf_response`'s are (the
`dynamic` module beside the step, its tenants the layout's); then
`lagrangian::Tenants::qd_lagrangian_dynamic` over G and those Z-vectors at
the converged weights, whose mix ρ + q + u is the `Output`'s and the one
the CASSCF's `df_gradient` takes ("Dynamic weights"); `e_casscf` stays
Σ ρ_r E_r. `nevpt2_response.json` adds `response_residuals`, each root's
solve's, and `gradient.json` holds `dynamic_weights_beta`, the converged
`weights`, that `mix` and the same `response_residuals`. G is taken on
the `dynamic` module's own γ, Γ and Fock tenants inside `qd::solve`, since
H holds the step's weighted ones. The steps' tests'
control takes W′ = 0 by the layer's doc-hidden switch
(`fb_mrpt::lagrangian::Tenants::without_q_and_u`, set from
`fb_steps::DYNAMIC_CORRECTIONS_OFF`): q and u dropped and the Z-vector
the fixed-weight solve's, the weights' term out of H̃ (#4251), so the
Lagrangian is the fixed-weight one at the converged weights; its gate
reported, not refused.

**Built (#3336)**: with `[casscf] dynamic_weights_beta` beside the QD
coupling, `nevpt2_response` takes G and one Z-vector a root first, as a
QD state's does; h_PQ's Lagrangian at W^PQ is
`lagrangian::Tenants::qd_lagrangian_dynamic`'s, its mix ρ^PQ + q + u
summing to 0; with `pieces` d^CAS's and d^PT2's combinations
(`fb_mcscf::nac::Tenants::combination`, called in turn so each right-hand
side is read before the next), each take u at its own right-hand side by
`dynamic_response::Tenants::correction`, and their multipliers move by
Σ_s u_s of the roots' own, the solve at b + G u by linearity, both in
`dynamic_response::Tenants::correct`, which the `dynamic` module's
`Roots::correct` calls. The coupling's `Output` holds each
piece's u, which the CASSCF's `df_gradient`'s pieces' passes take as
`gradient::Tenants::combination`'s u; with `pieces = false` they are zeros,
the fold's u in h_PQ's mix and `Roots::correct` not called. `nac.json` holds `dynamic_weights_beta`, the converged
`weights` and the three mixes.

| Step | What it does | Its reference |
|---|---|---|
| `nevpt2_response` | The Lagrangian, its Z-vector and the extra adjoint | `steps/src/steps/nevpt2/response.rs`, `steps/src/steps/nevpt2/response/files.rs` |
| `df_gradient`, `DfGradient<Casscf>` | As the CASSCF gradient's, with the extra adjoint | `steps/src/steps/casscf/gradient/df.rs` |
| `densities`, `one_electron_gradient` | As the CASSCF gradient's | `steps/src/steps/densities/casscf.rs`, `steps/src/steps/one_electron_gradient.rs` |
| `gradient`, `Gradient<Casscf>` | The sum, its record the response's | `steps/src/steps/casscf/gradient/sum.rs` |
| `nac`, `Nac<Nevpt2>` | The coupling's sum | `steps/src/steps/nevpt2/nac.rs` |

## Config

| Key | Default | Meaning |
|---|---|---|
| `[nevpt2]` with `[gradient]` | | The SC- or PC-NEVPT2 gradient (`contraction`) of a one-root `[casscf]`, or with `quasi_degenerate` of QD state `[gradient] root` of a state average, at fixed or dynamic weights; `frozen_core` taken |
| `[gradient] root` | 0 | Without `quasi_degenerate`, 0 alone; with it, the QD state K, H_eff's eigenvalues ascending; past the last is `InvalidConfig` naming the key |
| `[gradient] roots` | | With `quasi_degenerate` at fixed weights, two or more distinct QD states, H_eff's eigenvalues ascending, `nevpt2_response` solving each in the list's order ("Steps"); one state is `root` |
| `[nevpt2] perturbers = "uniform"` with `[gradient]` or `[nac]` | | Each PC-QD state's, or the pair's coupling, over the uniform space ("Steps") |
| `[nevpt2] quasi_degenerate` with `[nac]` | | The QD-NEVPT2 coupling between `[nac] states = [P, Q]`, QD states, bra and ket, at fixed or dynamic weights; beside `[gradient]` both properties in one run ("Steps") |
| `[nac] pieces` | false | true reports h_PQ, d^CAS, d^PT2 and csf beside the total, three derivative passes; false one pass over their sum |
| `[nac] mult_ediff`, `use_etfs` | false, false | "The coupling" |
| `[casscf] response_tolerance` | 1e-10 | The Z-vector's, as the CASSCF gradient's. A carried dynamics step's is 1e-6 with the gate off, 1e-7 with it on: on L-RSB 1e-6 moves the gradient 2.1e-8 hartree/bohr, under τ ‖b^x‖ / μ_min (6.2e-6) and 1e-6, and the coupling 8.9e-8 relative, in 0.76 of the products (`experimental/step_tolerances/carried_step.toml`). 1e-5 misses 1e-6 on decapentaene's step: 1.5e-6 hartree/bohr and 1.4e-6 relative (GH200, `experimental/step_trajectory/tolerances.md`) |
| `[casscf] conv_tol` | 1e-10 | The CASSCF's \|ΔE\| test ([`casscf.md`](casscf.md)). A carried dynamics step's is 1e-9, which spares a last macro iteration that \|ΔE\| alone asks for. It is safe because `conv_tol_grad` still bounds the gradient's error, which follows ‖g‖ and not \|ΔE\| (`experimental/step_trajectory/tolerances.md`) |
| `[nevpt2_response] symmetry_gate` | true | false skips each Lagrangian's symmetry gate, plans none of its scratch and warns once a run ("The symmetry gate") |
| `[nevpt2_response] start` | `"zero"` | `"input"` starts each QD column (each state's, a coupling's h_PQ) from `input`'s, a run with `write = true`, carried by the MO overlap, the roots' signs aligned by their CI overlaps, and hands its `rho` to H̃: no probe column. Refused beside `load`, with no `input`, without `quasi_degenerate`, and with files of another frame or no `rho` |
| `[casscf] earlier_input` with `start = "input"` | | Each QD column starts from Σ_j w_j T(λ_j) over `input` and the directories named, 2 T(λ₁) − T(λ₀) over one and [`step_files.md`](step_files.md)'s weights ("The CASSCF's start") over two or three, each point's columns carried straight to this geometry as above, h_PQ's at the sign of H_eff's eigenvectors too; ρ is still `input`'s. The directories are read up to the first that holds no `nevpt2_response.json`: with none, as in the first two steps of a trajectory, the start is `input`'s alone. Refused with any one's files of another frame |
| `[nevpt2_response] write_lambda` | true | false writes every file of the step but Λ's two, which no start reads; refused beside `load = true`, and a load from such a directory is refused naming the key |

**Refused when the config is read**, each `InvalidConfig` naming the keys:
`[gradient]` or `[nac]` beside `[nevpt2]` over a `[casci]`; `[gradient]`
beside `[nevpt2]` over a `[casscf]` of two or more roots without
`quasi_degenerate` (the state-specific gradient of a state average's root:
its reference is the QD gradient); `[gradient] root` other than 0 without
`quasi_degenerate`; `[nac]` beside `[nevpt2]` without `quasi_degenerate`;
`[gradient] roots` beside `root`, of one entry, repeated or past the
last QD state, without `quasi_degenerate`, beside `[hessian]` or at
dynamic weights; `[nac]` with `frozen_core`; `[nac] states`
missing, equal or past the last QD state; `[nac] pieces` under `[casscf]`
alone (and `[nac]` beside `[gradient]` there, which beside `[nevpt2]
quasi_degenerate` plans both, "Steps"); `[nevpt2_response] load` beside a
`[casscf]` that does not load, the multipliers being in the CI phases and
orbitals of the CASSCF they were solved at;
and the energy's own refusals, fewer than two roots with
`quasi_degenerate` among them ([`nevpt2.md`](nevpt2.md), "Config"). `gradient.json` gains
`contraction`, `e_casscf`, `e_corr`, `max_zc`, `min_inactive_gap`, the
gate's six `asymmetry` blocks and PC's `dropped`; a QD state's `state`,
H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`; with dynamic
weights `dynamic_weights_beta`, `weights`, `mix` and each solve's residual;
a load beside `[nevpt2]` requires the NEVPT2 fields (#3971). Of several
`[gradient] roots` it gains `roots`, and each state's field is a list in
their order, `gradient_norm`, `weights`, `contraction` and `eigenvalues`
once; a load at other `roots` is refused naming the key and the file,
and `[gradient] terms` beside `roots` is refused naming both.
`nac.json` holds `states`, the eigenvalues and R, the gaps, `max_zeta`,
each solve's residual, with `pieces` the four pieces, and with dynamic
weights `dynamic_weights_beta`, `weights` and the three functionals'
`mix`. Each file and its
load are [`step_files.md`](step_files.md)'s, added by the step's issue.

## What it holds

In doubles, beside the energy's ([`nevpt2.md`](nevpt2.md), "Where it runs
and what it holds") and the CASSCF gradient's
([`casscf_gradient.md`](casscf_gradient.md), "What it holds"), each a
function of the counts declared in `mem_budget`'s scratch layout:

| Step | On gpu0 | On the host |
|---|---|---|
| `nevpt2_response` | the builders' blocks B_aa, B_ca and B_va and the δs, B_cv, B_vc and B_cc never (their terms forward and back a run of the whole core's rows at a time, each run under the cap below, B_cc's diagonal resident), and the walk's four stage slots and their two pinned ends, B_cv's and B_vc's rows coming up from B's host end through two and the walk's bars on them going down onto Λ's host rows through the other two, a run of their rows at a time, beside the gemms (`fb_mrpt::nevpt2::lagrangian::Spans::streamed`, `fb_mrpt::integrals::StreamedBars`): no `n_aux n_core n_virt` run on gpu0; a batch of B's orbital rows for the builders and of its aux rows for z^c, a run of Λ's orbital rows on its way down and a batch of Λ^Φ's aux rows, each under the cap below, Λ̃ for X, `n_aux n_ao n_mo`; B_aa's, B_ca's and B_va's bars; dm3's, f3ca's and f3ac's bars, `n_act⁶` each, a root's (every root's for QD), and SC one pair's transition bars at a time, PC every ordered pair's dm3 bar after its walk; the tile of determinants `rdm3`, its adjoint and the transition one's take, under the cap below; the block solve's tenants at one column (`fb_mcscf::zvector::BlockSpans`), with dynamic weights every root's Z-vector | B in the MO basis, `n_aux n_mo²`, on its host end, its corners and B whole on gpu0 too under two claims (below); Λ, `n_aux n_mo²` a seed, in the `Output`, the rows past its two claims' (on gpu0, below); h̄, X, A, `n_mo²`; z^c; the amplitudes; ȳ every root's |
| `df_gradient` | As the CASSCF gradient's | The store and its partner `n_aux n_mo²` each, charged and refused past the host cap |

**B in the MO basis is on its host end, its rows resident where granted**
([`memory.md`](memory.md), "Batched only"): the pinned host end
`EriManager::transform` fills is whole, and two ranked claims of gpu0's
remainder ([`memory.md`](memory.md), "Finish") hold B's pieces beside it:
`BMoCorners`, a unit a row of B_cv then of B_vc, every row the walks
fetch, then `BMoWhole`, B whole, which z^c's batches read, both between
Λ's `LambdaCore` and `LambdaRest`, so a short card sheds B whole before
the corners and B_vc's rows before B_cv's. The step copies the granted
pieces up from the host end once the transform has written it (B_cv's
rows then B_vc's, a 2D copy each, and B whole in one) and hands them
beside it to every reader (**B's pieces**, below). They make no element
of Λ resident, are one tensor for every seed, so they do not scale with
`[gradient] roots`, and are claimed where Λ's are (none in a Hessian's
or a cubic's plan). At L-RSB they are 1.44 GiB and 5.40 GiB, which an
80 GB card grants. Where no piece holds a run, each reader takes a
batch at a time from the host end (`fb_mrpt::integrals::BMo`); the streamed walks take
it by value, a run one 2D copy (`integrals::BHost::Owned`). The builders take a
batch of its orbital rows, `[p0, p1)` over every q and Q, one run of the
host end, up through their host end into their scratch and permute each
block's rows in the batch out of it, the same copies as from B whole;
z^c takes a batch of its aux rows, which Φ and Λ^Φ need each B^L whole
for, gathered on the host (`n_mo²` runs of the batch's width) into its
host end and uploaded, its rows of g and w then of the batch (#4064).
**Λ is the `Output`'s, a buffer a seed** (a state's, and h_PQ's), its
leading orbital rows resident on gpu0 under two ranked claims of the
remainder ([`memory.md`](memory.md), "Finish"), a unit a row at every
seed: `LambdaCore`, the frozen and core rows the walks' drains write,
then `LambdaRest`, the rest, which the orbital source reads, each claim's
memory a run a seed, so a seed's device rows are the two pieces of its
`LambdaRows`. The rest is on the heap, its buffer Λ's whole length with
its device rows never touched. A short card sheds `LambdaRest` first; at
L-RSB an 80 GB card grants Λ whole. A Hessian's or a cubic's plan claims
no row, its readers taking Λ on the host, and the derivative pass
downloads the device rows once through its pinned end. The `write`
downloads a seed's device rows only when it writes Λ's files, a row at a
time through its staging, and `load` uploads them. Every writer adds onto it
(`fb_mrpt::nevpt2::adjoint::sc_adjoint_rows`,
`qd_adjoint::qd_adjoint_rows`, `lagrangian::Tenants::lagrangian_rows`
and `qd_lagrangian_rows`; #4066). The class walks add their bars on
B_cv and B_vc onto Λ's host rows through the stage's two bar slots, a
run of the block's rows at a time, each slot flushed when a run leaves
its rows and both after the walk (`StreamedBars`, #4098).
**The copies run beside the walks' gemms** (`adjoint::WalkStage`): the
step's two streams carry B's next run up and the last drained slot down,
the source's two slots cut in three and the bars' 2k at k seeds in
2k + 1, the same doubles, so the runs are shorter and the plan is not
larger. The two waits a slot's reuse takes are the modules'
(`fb_mrpt::integrals`' `source` and `bars`): the copy is forked from the
kernels' stream behind the slot's last gemm, and the host waits for the
copy before the slot's next user. A block a slot holds whole moves once,
with nothing beside. Their bars on
B_aa, B_ca and B_va, and h2e's adjoint, add onto the builders' block bars
("The reverse pass and the orbital source term"), which reach Λ a run of
its orbital rows at a time: the run zeroed on gpu0, the bars in it added
by `mo_blocks_adjoint_rows`, and the run down and added onto Λ's rows, one
contiguous run. z^c's Λ^Φ comes down a batch of
aux rows at a time and is added onto Λ's strided aux rows (`n_mo²` runs of
the batch's width), the reverse of B's gather, and each Λ_L is
symmetrized on the host once the adjoint's writers are done, the same two
halvings and one add as on gpu0. The orbital source term reads Λ a batch
of its orbital columns where it lies. Another step's pair loop
(`layout_past`'s caller, the Hessian's) keeps Λ whole on gpu0, through
the whole-Λ forms (`sc_adjoint`, `qd_adjoint`, `Tenants::lagrangian`, the
`(Λ, frozen)` target).
**Λ by its rows** (`fb_mrpt::integrals::LambdaRows`): the
host Λ's writers take it with its leading orbital rows on gpu0 in up to
two device pieces, rows `[0, k1)` and then `[k1, k1 + k2)`, and the rest
on the host, the host buffer Λ's whole length with its device rows never
touched. A piece is a run of whole rows, contiguous in Λ; no device piece
is the all-host Λ, which stays and stays tested ([`memory.md`](memory.md),
"Batched only"). Rows, not corners: B_vc's bars land at B_cv's corner
swapped, so the walks' drains write Λ's frozen and core rows, which the
first piece holds. Every writer adds onto a device piece's rows on gpu0
by a permute, `1·x + 1·Λ`, one rounded add an element as the host loop's,
and onto the host rows as above, a run that straddles a piece's end cut
there: E[W] backwards' zero, the walks' drains (a slot's device rows added
in place, its download and scatter left to its host rows), the core runs'
B_cv and B_cc bars, B_cc's diagonal, the block bars' row runs and z^c's
Λ^Φ, a batch of each piece's aux rows. The symmetrization pairs two
device rows on gpu0, both blocks copied into the scratch first, two host
rows on the host, and the cross block, a device row's host columns
against their partners in the host rows, down through the host end a
batch of device rows at a time, symmetrized on the host and up again: the
halvings and the add are exact wherever they run, so every split gives
the same doubles, and the bus is crossed only when Λ is split. The
orbital source term cuts its batches of Λ's columns at the pieces' ends,
each device piece's batch handed to `EriManager::lambda` as the slab's
device part and each host batch as before (`functional::LambdaRead`).
**B's pieces** (`fb_mrpt::integrals::BPieces`): the readers that
take B's pinned host end take two resident pieces on gpu0 beside it,
either absent. The corners store is B_cv's `n_c` rows, then B_vc's `n_v`,
each packed `[x][y][Q]` as a streamed slot holds them, a leading count of
those rows, so a short store keeps B_cv's before any of B_vc's. A
streamed fetch whose rows all lie in it is one device copy into the slot;
any other run takes the host end as above. B whole is `[p][q][Q]`, one
piece, and each z^c batch is one 2D copy out of it; without it, one 2D
copy up from the owned host end, and a lent B is gathered as above. Each
route moves the same doubles at the host route's batch width, so every
set of pieces gives the host route's bits, but for y's and ȳ's
run-to-run differences on the card. The step hands each its claim was
granted (`BRead`); a bare host end converts with none.
**What works on it is batched**: Λ on its way to the orbital source term a
batch of its orbital columns (Λ_L's second index, the slowest of B_MO's
layout, so a batch is one run, and `EriManager::lambda` takes it over
those columns alone, its leading columns on gpu0 and the rest on the
host: each batch's rows of the device part permuted on the card, on
several GPUs each other GPU's through gpu0's pinned end, the host part's
up whole into the ERI buffer and permuted where they fit beside the
batch, else by a blocked host loop, to the same bits), and
z^c's two products, D B^L and z B^L and then
D B^L z, a batch of aux rows (`fb_mrpt::zc::adjoint_batched`).
The whole-Λ forms' copy of Λ for its symmetrization on gpu0 is batched
too, a batch of aux rows at a time; the step's layout declares none, as
Λ is symmetrized on the host (`Functional::streamed_scratch`). Each, B's
batches among them, is declared at the whole tensor where that
is under the tile cap and else at the widest batch under it, never under
one row or column, the RDM tiles' cap (#3942, #4064). B's batches ride in scratch the
Lagrangian already declares: the builders' in its one scratch (the
adjoint's share) and the orbital source's host end, z^c's device batch
in its first product's run and its host batch in the same host end,
narrowed to what that end holds.

**The `n_act⁶` arrays are held whole, and the tile that forms them is
capped.** dm3, f3ca and f3ac and their bars (PC diagonalizes dm3
regrouped as its `n_act³ × n_act³` metric) are held whole, a root's or a
pair's at a time as the table says; the tile of determinants that forms
them or takes their bars back onto a CI vector is scratch, declared at
every determinant where that is under the tile cap and else at the
widest tile under it, never under one determinant's, and the build forms
them in tiles of that width.

**The tile cap is one value, `[nevpt2] tile_mib`** ([`nevpt2.md`](nevpt2.md),
"Config"), 256 MiB unset (`TILE_BYTES`), a bound and not a tuning. It is
read once at planning into the functional (`Functional::tile_bytes`) that
every table and every build is handed, so the plan and the build read one
cap, the energy's spans, the response's and the Hessian tangent's alike;
a test builds its functional at a smaller one. A refused plan names the
key; nothing retries ([`step.md`](step.md), "Planning is one pass"). The streamed QD adjoint, the step's,
holds one such tile at a time: the walk hands each ordered pair's
transition bars over, `n_act² + n_act⁴ + n_act⁶` a pair, which it holds
whole through the walk and folds onto ȳ after it, its transition tile in
the walk's room (`fb_mrpt::nevpt2::qd_adjoint::streamed_scratch`,
#4140); the resident form folds each pair as it is handed over, its tile
beside the walk's. No tenant grows as `n_act⁴ n_det` (#3941).

**The step says its scratch by group.** `mem_budget` logs at `debug`
(`log_level = "debug"`, `--budget-only` too) gpu0's device and pinned
scratch by group of tenants, each the bytes its layout grew by, so the
groups sum to what the budget table declares; the Lagrangian's builders'
arrays and their bars by name, and its one scratch by the five users it
is the most of (`fb_mrpt::nevpt2::lagrangian::Spans::parts`), the
gate's Fock builds among them, as it is idle while the gate runs.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The references are
generated and committed, never recomputed in a test: at fixed weights the
`cpp-final` goldens carried unedited (`mrpt/gpu/tests/data/README.md`'s
`nevpt2_gradient/` and `qd_nevpt2_gradient/`, #3308; `qd_nevpt2_nac/`,
#3309), Richardson differences of re-converged energies and the brute-force
first-order wave functions; at dynamic weights and open shells, differences
of this tree's own `[nevpt2]` energy (#3310, #3761). **A gradient is
held to 1e-6 hartree/bohr**, not to the references' error bars, at most
1e-7: the oracle is a difference of energies each converged to about
1e-10, which over the finest step, 2.5e-4 bohr, is up to 2e-7, and 1e-6
keeps a factor over that.

| Held | Against | Bar | Why |
|---|---|---|---|
| Every adjoint (the RDMs', each class walk's, E(h, B, c)'s, E[W]'s, Φ's), ⟨bars, direction⟩ | the five-point difference of its forward along the direction | 1e-7 relative to the largest term | the difference's truncation and rounding |
| The DF adjoints, the transition `rdm3`'s, (tu\|vw)'s bar | duality against the forward | 1e-12 relative | exact in arithmetic, linear or bilinear |
| A walk in batches, an adjoint in tiles | whole | 1e-13; SC walks' bars, `nevpt2_sc_adjoint_device.rs`'s `batched`; tiled y and Λ, of their term scale (below) | the same sums; SC's tables' through the finish |
| Λ's copy, its read-back and z^c's products in aux or column batches; Λ formed on the host by row runs | whole; Λ whole on gpu0 | Λ's symmetrization exact, on gpu0 or the host; X, Φ, Λ^Φ, 𝒲 and y^c each element within 2 γ_K of its magnitudes' sum (below); Λ by row runs, h̄ and y 1e-13 of their largest element | the same products, summed in another order |
| z^c's stationarity; ∂E[W]/∂w_r against ⟨γ̄_SA, γ_r⟩ | the five-point difference | 1e-8 | the difference's truncation |
| Each Lagrangian's stationarity (orbital, CI, root-pair directions, and the weights moving with the energies at dynamic weights) | zero | 1e-7 of the source's norm | the Z-vector's tolerance through the difference |
| The gate's six blocks | zero | 1e-8 | the Z-vector's 1e-10 through ‖∂g‖ |
| The extra adjoint's part of a gradient | the difference of its closed form | 1e-7 hartree/bohr | the difference's error at h = 5e-3 |
| The single-state SC and PC gradients from the config, every component, every electron and with a frozen core | the carried Richardson values; `nevpt2_gradient_frozen_core.json`'s (#3531) | 1e-6 hartree/bohr | above |
| Each QD state's, fixed weights; with a frozen core; dynamic weights; open shells | the carried differences; the five-point difference of this tree's own QD energy at h = 5e-3 (#3330, no carried one differences a frozen core); #3310's; #3335's | max(1e-6, twice the error bar) | above, and a reference's own bar where larger |
| Each uniform QD state's, at equal and dynamic weights, with a frozen core, an open shell and at PSB3's intersection | #4870's five-point differences (`qd_nevpt2_uniform_gradient/`) | max(1e-6, twice the error bar) | above |
| The uniform eigenvalues at two roots turned by 30° at fixed orbitals; max \|τ\| at equal weights | the point's; zero | 1e-8 (#5159's); `conv_tol_grad` of max \|ȳ\| | rounding, ε \|E\|; the roots' convergence |
| Each uniform pair's h_PQ at W^PQ, at equal and dynamic weights, with a frozen core and an open shell | the same files' `heff_coupling` | max(1e-6, twice the error bar), up to s_P s_Q | above |
| The coupling's pieces, `pieces = true` | the carried brute force and differences; #3310's; #3761's (#3337) | max(1e-6, twice the error bar), up to s_P s_Q | above |
| D^PT2, every ordered pair | the carried brute force's ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩ (`qd_nevpt2_nac/`) | 1e-6 | the input shift: the brute force was written on `cpp-final`'s fixture states, which differ from this tree's goldens by up to 8e-6 relative in an input; D is first order in them, times its largest element, 7e-2: 5.6e-7 |
| `pieces = false` | the sum of the pieces | 1e-8 | the solves' tolerances: one folded against three apart |
| The states' overlap across a step; of a point with itself | the followed overlap of Σ_M \|M⟩ R_MI as CI vectors; the identity | 1e-12 | the same sums in another order |
| d_PQ = −d_QP, every piece | itself | 1e-10 of its norm | the passes' sums |
| q and u | their sums | 1e-12 | W′'s rows and columns |
| At W′ = 0 | the fixed-weight result | 1e-10 (layer), 1e-8 (step) | the same arithmetic; one solve against another |
| Every gradient's sum over atoms | zero | 1e-8 | translation invariance |
| With q and u dropped at β = 10 | the dynamic reference | misses the bar | the correction is what the case tests |

**The RDM adjoint in tiles** (#3941) is held against one tile by `sc_adjoint`
with `rdm3_adjoint` in two tiles and its forward whole (a narrow
`tile_bytes`).
Tiling changes the gemms' shapes, so each element of y, and of (tu|vw)'s bar
that h2e's adjoint carries onto Λ, sums its products in another order, and
its rounding is a depth constant times u = 2⁻⁵³ times the sum of the
products' magnitudes. The bar is 1e-13, a depth of about 900, of an upper
bound of that sum built from the bars rdm3_adjoint reads, with a coupling
coefficient of three E_pq in the determinant basis at most 2³ and of four
at most 2⁴:

- y: `2 ‖c‖₁ (8 Σ|dm3̄| + 16 n² max|(tu|vw)| (Σ|f3cā| + Σ|f3ac̄|))`;
- Λ: `2 n² max|B_aa| · 16 ‖c‖₁² (Σ|f3cā| + Σ|f3ac̄|)`.

The class energies and h̄, which no tiled sum reaches, keep 1e-13 of their
largest element. On water's CAS(4,4) the run measures y at 1.5e-19 and
6.8e-19 of its scale (all-electron, frozen) and Λ at 3.4e-20, margins of
over 1e5. Tiling the forward too (rdm3 in three tiles, its adjoint in six)
moved h̄ and Λ by 3e-14 to 3e-13 of their largest element and y by 9e-17 to
2.9e-16 of its scale, from one process to the next: the forward's regrouped
sums, carried through the walk's adjoint, which no term scale bounds. The
forward's tiles are held where they are formed, `rdm3`'s tiles against one
at 1e-13 (`fb-ci`), and through the class energies here.

**The `n_aux n_mo²` batches** (#3942) are held against the whole at a
narrow `tile_bytes`. Λ's symmetrization is the same two products an element
in any batch, so it is unchanged. Λ read back in batches of columns
changes the order in which each element of D = Σ_L B^L_AO C Λ_L takes
its K = n_aux n_ao + n_mo products, and z^c's batches the order of f's
and 𝒲's sums over the aux rows and the gemms' shapes in each row's own.
Each side is within γ_K = K u / (1 − K u) of the sum of its products'
magnitudes T of the exact value, so the two within 2 γ_K T: X within
`2 |C|ᵀ (2 γ_K + 2 γ_{n_ao+2}) T_D`, T_D = Σ_L |B^L_AO| |C| |Λ_L|;
Λ^Φ within 2 γ_{2 n_mo + 4} of `|g| |z| + |w| |D| + ½ (|D| |B_L| |z| + its
transpose)`; f and 𝒲 within 2 γ_K, K = n_aux (n_mo + 1) + n_mo + 1, of
`|h| + Σ |g_L| |B_L| + ½ Σ |B_L| |D| |B_L|` and `Σ |w_L| |B_L| + ½ Σ
|B_L| |z| |B_L|`, with |D| ≤ 2 on the core's diagonal and the active
block; Φ and y^c through them. On water's CAS(4,4) the run measures X at
under 1e-3 of its bar, 𝒲 at 4e-5 and y^c at 1e-6, and Λ^Φ unchanged.

**PC's thin kept modes set a gradient's repeatability** (#4028). On
`h2co_skew_ccpvdz_sa3` (SA-3 CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT, β = 3),
the dynamically weighted PC-QD gradient of state 1 repeats to about
3e-11 hartree/bohr where its other states and SC's repeat to 3e-13. That
is what #3343's reference measured as its σ_g, and why its PC step is
1e-2. The noise is not the CASSCF's and not a solve's: it is there with
the SCF and CASSCF loaded and the gradient run again over them. The
source is root 1's **Sijr metric**, which keeps a mode at 1.27e-8 of its
largest eigenvalue, five orders above the cut (`max(1e-13, 100 ε √d)`,
[`nevpt2.md`](nevpt2.md), "SC and PC"). Root 1's Srs and Sir keep modes at
4.2e-9 and 5.7e-9; the other roots' classes keep at least 2.1e-5. A mode
at relative σ_k turns a relative change η of the metric's entries into
about η σ_max / σ_k of the class's eigenvector, so of its share of the
gradient. Between two runs η is the GPU sums' order, a few u, about 1e-15,
so the noise is at most about 1e-15 × 7.9e7 × the class's gradient. Sijr's
energy is 1.5e-2 hartree, so the bar is 1.2e-9 hartree/bohr, and the
measurements below sit under it. Raising the cut over that mode removes
the noise, but the mode is real (its σ is 1e5 over the cut) and carries
energy, so the gradient keeps it. The noise is the conditioning of the
kept span, not a defect, and there is no tolerance to tighten.

## Out of scope

The forward tangents, the Hessian-vector products and the Hessian (#3341);
conical intersections and their MECI search; the several-W solve; the
fold; `[optimize]`; a W of trace other than 0 or 1; the frozen core in the
coupling; the state-specific NEVPT2 gradient of a state average's root;
any gradient over a `[casci]`; the conventional ERI; multi-GPU walks; a
mixed-spin effective Hamiltonian.
