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
and what each holds, the config, the bars and the issue that builds each
piece. Each piece's own spec is its rustdoc page ([`design.md`](design.md),
"Where a design lives"). Each rule it states has a row in
[`rules/nevpt2.md`](rules/nevpt2.md), "The NEVPT2 gradient and coupling". The NEVPT2
Hessian builds on this page (#3341).

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | Modules of `fb_mcscf::nevpt2` (`mcscf/gpu/src/nevpt2/`), safe Rust; the RDM adjoints' kernels are `fb-ci`'s (`fb_ci::rdm`), beside its forward 3-RDMs | The energy's crate and edges ([`nevpt2.md`](nevpt2.md), "The decisions"): the same link footprint, `unsafe` status and dependents, so no crate boundary has a reason |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set | The energy's ([`nevpt2.md`](nevpt2.md), "The decisions"), and the CASSCF gradient's |
| Where it runs | gpu0, the manager's J/K passes, transforms and derivative pass aside | As the energy's: one GPU's walk, nothing split but the manager's passes, so a result is the same on any GPU count by construction |
| The derivative pass | **One**: the CASSCF gradient's store, pairs and `EriManager::gradient_stores` pass ([`casscf_gradient.md`](casscf_gradient.md), "The store and the pairs"), the correlation energy's adjoint (h̄, Λ, X) entering as a caller's extra MO adjoint, the store `n_aux × n_mo × n_mo` when it is given | The gradient is linear in every density; the energy's adjoint is one more MO-basis density on the same derivative integrals, so no second pass and no new kernel |
| The functional | The energy as a function of (h, B, c) in the MO basis of the orbitals taken as they are, ε rebuilt from (h, B, γ) at every point ("The functional E(h, B, c)") | One reverse pass reaches every input; the pseudocanonical conditions are the Lagrangian's, not the functional's, since SC and PC are not invariant to an inactive rotation |
| The Z-vector | `fb_mcscf::zvector::BlockTenants::solve`, one column, its orbital, CI and rotation right-hand sides in the energy's rows ("The Z-vector's right-hand sides"); with dynamic weights its `Dynamic` term in the gradient's orientation | The solve that takes all three kinds of rows and the weights' rank-`nroots` term; the single solve takes an orbital right-hand side alone |
| A QD state | The functional E[W] = Σ_MN W_MN H_MN at W = u_K u_Kᵀ, linear in W, its trace 1 for a state and 0 for a coupling ("The QD functional and its Lagrangian") | u_K is an eigenvector of a symmetric matrix and needs no multiplier; the coupling's numerator is the same Lagrangian at W^PQ |
| Dynamic weights | Twice: through the CASSCF's condition (the solve's `Dynamic` term, u) and explicitly through γ_SA in ε and f^SA (q); the rest the fixed-weight Lagrangian at the converged weights for the mix ρ + q + u ("Dynamic weights") | Derived below; both are rank `nroots` |
| The coupling | d_PQ = h_PQ / (E_Q − E_P) + d^CAS + d^PT2, one derivative pass over their sum and two Z-vectors a pair (h_PQ's, and d^CAS + d^PT2's as one combination), or three of each apart (`[nac] pieces`) | The pieces are reported apart only when asked, and the Z-vector is linear in its right-hand side, so the sum needs one solve; the fold's one solve with h_PQ's (Park 2020 Eqs. 51–52) is not ported |
| What is ported | The reverse halves alone: no forward tangent, Hessian-vector product, intersection, several-W solve, fold or `[optimize]` | The Hessian's milestone builds the tangents and products (#3341); the rest has no consumer |
| References | Generated and committed, never recomputed in a test: at fixed weights the `cpp-final` goldens, carried; at dynamic weights and open shells, differences of this tree's own `[nevpt2]` energy | [`testing.md`](testing.md), "Finite-difference references are generated, not recomputed" |

## The module and its edges

`fb_mcscf::nevpt2` knows nothing of a step and allocates nothing, as the
energy's modules do ([`nevpt2.md`](nevpt2.md), "The module and its
edges"). The gradient adds:

- **`sc_adjoint`** (#3314, #3318, #3324) and **`pc_adjoint`** (#3319,
  #3321, #3325): the class walks backwards, each einsum's adjoint the same
  einsum with the output and an operand swapping roles, onto `EnergyBars`
  (a bar a field of `EnergyInputs`) and Λ; SC-QD's and PC-QD's couplings
  backwards at H̄ = W.
- **`integrals`' adjoints** (#3312): h2e's, each slab's and the MO
  blocks', each adding onto Λ.
- **`adjoint`** (#3323, #3432, #3433): the functional E(h, B, c) and its
  builders (#3323), their reverse pass (#3432), the orbital source term
  (#3433); **`qd_adjoint`** (#3328), E[W]'s.
- **`zc`** (#3315): z^c and Φ = ⟨z^c, f⟩'s adjoint.
- **`lagrangian`** (#3326, #3507, #3508, #3329, #3532, #3533, #3331): the Lagrangians, their
  Z-vectors and the symmetry gate, at fixed and dynamic weights.
- **`nac`** (#3317, #3332, #3569, #3570, #3336): the PT2 transition
  density and the coupling's three functionals, h_PQ (#3332), d^CAS and
  d^PT2 (#3569).

What it reads of other crates and modules: `fb_ci::rdm`'s adjoints of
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
(`fb_mcscf::nevpt2::integrals::LambdaTarget`), each class walk generic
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
column, its first solve, before any column: a `Divergence` naming it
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

### The coupling

With Ψ̃_P = Σ_M (|M⟩ + |Ψ⁽¹⁾_M⟩) R_MP, R H_eff's eigenvectors over the
CASSCF roots (`nevpt2.tex`, "The derivative coupling"; Park 2020 Eqs.
45–50):

```text
d_PQ  = ⟨Ψ_P|∇Ψ_Q⟩ = h_PQ / (E_Q − E_P) + d^CAS + d^PT2
h_PQ  = R_Pᵀ (∇H_eff) R_Q = G(W^PQ)          W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ),  tr W^PQ = 0
T^PQ  = ½ (R_P R_Qᵀ − R_Q R_Pᵀ)
d^CAS = Σ_MN T^PQ_MN ⟨M|∇N⟩                   d^PT2 = Σ_xy D^PT2_xy ⟨φ_x|∇φ_y⟩
D^PT2_xy = Σ_MN T_MN ⟨Ψ⁽¹⁾_M|E_xy|N⟩
```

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
- **Two Z-vectors a pair, or three apart**: with `[nac] pieces`, h_PQ's,
  d^CAS's and d^PT2's, each its own right-hand side, so the pieces can be
  reported apart, and three derivative passes. Without, one pass over
  their sum by the options' coefficients, and d^CAS's and d^PT2's sum is
  one combination, at T^PQ with D^X = D^PT2: the Z-vector, Θ and u are
  linear in the right-hand side and the basis motion in T and D^X, so it
  is one solve at the root gap's tolerance in place of two, and its
  error is at most each piece's (#4163). The fold's one solve with
  h_PQ's (Park 2020 Eqs. 51–52) is not ported.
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
at their own right-hand sides (their sum's, without `[nac] pieces`) ([`casscf_gradient.md`](casscf_gradient.md),
"Dynamic weights"): neither reads the weights but through the orbitals.
D^PT2 depends on the weights through ε over γ_SA, but it multiplies
⟨φ_x|∇φ_y⟩ and is not differentiated, so the weights reach d^PT2 only
through the orbitals' response, which u carries; no q.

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
one root, a QD state:  scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
a QD coupling:         scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ nac
a QD state and a       scf ─ … ─ casscf ─ nevpt2_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
coupling:                                                              └─ nac
```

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
the functional's frozen orbitals (`fb_mcscf::nevpt2::adjoint::Functional`),
the walk's scratch charged at the correlated frame.

**Built (#3330)**: of QD state K (`[gradient] root` with
`quasi_degenerate`, fixed weights), `nevpt2_response` builds the point at
the weights (H̃ at the weighted RDMs over every root) and first runs E[W]'s
builders and the QD walk **forward** on the Lagrangian's own tenants
(`lagrangian::Tenants::qd_forward`): H_eff = E δ + ½ (C + Cᵀ) is the
functional's own, at the orbitals as they are, and its eigenpairs
(`fb_mcscf::nevpt2::qd::heff`, on the host) give
W = u_K u_Kᵀ (`lagrangian::state`), the state and its gap refused within
1e-8. Then `lagrangian::Tenants::qd_lagrangian` at W. Its `Output` adds
the mix ρ, ζ's pair matrix and Θ over every pair, which
the CASSCF's `df_gradient` passes to `with_adjoint` with z over every root, ζ's
symmetric combination in the same pass; `gradient.json`'s `energy` is
H_eff's K-th eigenvalue. The layout's QD tenants are laid out only over two
or more roots, so a one-root run's is the single state's, span for span.

**Built (#3334)**: of a QD coupling (`[nac] states = [P, Q]` beside
`quasi_degenerate`, fixed weights, every electron), `nevpt2_response`
runs E[W]'s elements forward, H_eff's eigenpairs and the pair
(`fb_mcscf::nevpt2::nac::pair`), h_PQ's Lagrangian at W^PQ
(`nac::numerator`), D^PT2 at T^PQ over a second forward walk of the
diagonal pairs' kets, then d^CAS's and d^PT2's solves (`nac::pieces`); the
forward walk and H_eff are one function, `qd::spectrum`, which a QD
state's solve runs too. Its
`Output` holds the coupling's in a part of its own, `Coupling`: h_PQ's
(Z, z), z^c, extra adjoint, ρ^PQ, ζ and Θ (`Coupling::h_pq`), and beside
them d^CAS's and d^PT2's (Z, z), Θ, pair coefficients P and basis-motion
matrices; a coupling-only run's state multipliers and adjoint are empty. With `pieces = false` it solves their sum
instead, one combination at T^PQ with D^X = D^PT2 in d^CAS's place,
d^PT2's zero (#4163), and adds its multipliers, Θ and P into h_PQ's at E_Q − E_P
(`fb_mcscf::nevpt2::nac::sum_pieces`), so the CASSCF's `df_gradient` runs the QD state's one pass, at h_PQ's in the state's place, over h_PQ +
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
state's fields, then the coupling's three solves in `Coupling`'s, h_PQ's
over the same host ends after the state's are kept. The two solves stay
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
alone's. On the heap both Λ are held, the state's and h_PQ's, each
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
(`lagrangian::Tenants::without_q_and_u`, set from
`fb_steps::DYNAMIC_CORRECTIONS_OFF`): q and u dropped and the Z-vector
the fixed-weight solve's, the weights' term out of H̃ (#4251), so the
Lagrangian is the fixed-weight one at the converged weights; its gate
reported, not refused.

Each miss in hartree/bohr against the bar max(1e-6, twice the reference's
error estimate), 1e-6 on every row; `mcscf/gpu/tests/device/nevpt2_qd_device.rs`'s
`dynamically_weighted_states_at_beta_3_are_the_differences` and
`dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses`,
one CUDA run on an RTX A6000. The fixed-weight formula's own
miss, the control's column, is what the reference cannot record: it needs
the analytic gradient. That column is the fixed-weight Z-vector's (#4251),
one CUDA run on an RTX 3080; the case holds each miss past its bar.

| #3310's case, β | Contraction | State | d · ∇E_K against the reference | q and u dropped |
|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0 | 6.0e-11 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 1 | 1.3e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 2 | 1.6e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0 | 3.8e-11 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 1 | 3.5e-9 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 2 | 2.8e-10 | not run |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0 | 8.4e-10 | 9.8e-5 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 1 | 1.6e-9 | 3.8e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 2 | 1.3e-9 | 1.2e-3 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0 | 1.5e-9 | 1.5e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 1 | 4.8e-9 | 3.2e-4 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 2 | 1.3e-9 | 2.0e-3 |

**Built (#3336)**: with `[casscf] dynamic_weights_beta` beside the QD
coupling, `nevpt2_response` takes G and one Z-vector a root first, as a
QD state's does; h_PQ's Lagrangian at W^PQ is
`lagrangian::Tenants::qd_lagrangian_dynamic`'s, its mix ρ^PQ + q + u
summing to 0; d^CAS's and d^PT2's combinations, or with `pieces =
false` their sum's one
(`fb_mcscf::nac::Tenants::combination`, called in turn so each right-hand
side is read before the next), each take u at its own right-hand side by
`dynamic_response::Tenants::correction`, and their multipliers move by
Σ_s u_s of the roots' own, the solve at b + G u by linearity, both in
`dynamic_response::Tenants::correct`, which the `dynamic` module's
`Roots::correct` calls. The coupling's `Output` holds each
piece's u, which the CASSCF's `df_gradient`'s pieces' passes take as
`gradient::Tenants::combination`'s u; with `pieces = false` they join the
mix at E_Q − E_P. `nac.json` holds `dynamic_weights_beta`, the converged
`weights` and the three mixes. Each miss against #3310's five-point
value, the bar max(1e-6, twice its error estimate), 1e-6 on every row, at
the sign s_P s_Q read off d^NEV + d^CAS;
measured by `steps/tests/device/qd_nevpt2_nac_device.rs`'s dynamic cases
through the step, one CUDA run on an RTX A6000, before #3859 moved them
to `mcscf/gpu/tests/device/nevpt2_coupling_device.rs`:

| #3310's case, β | Contraction | Pair | d · h_PQ against the reference | d · (d^NEV + d^CAS) |
|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0, 1 | 2.3e-11 | 8.3e-11 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 0, 2 | 2.9e-12 | 1.0e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | SC | 1, 2 | 2.5e-11 | 3.3e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0, 1 | 4.7e-11 | 3.2e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 0, 2 | 5.2e-11 | 8.0e-11 |
| `h2co_skew_ccpvdz_sa3_dw`, 3 | PC | 1, 2 | 1.9e-10 | 1.1e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0, 1 | 1.7e-9 | 1.1e-8 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 0, 2 | 1.2e-9 | 3.8e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | SC | 1, 2 | 4.6e-10 | 2.5e-9 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0, 1 | 1.6e-10 | 8.5e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 0, 2 | 2.8e-11 | 2.0e-10 |
| `h2co_skew_ccpvdz_sa3_dw`, 10 | PC | 1, 2 | 8.1e-10 | 6.1e-9 |

| Step | What it does | Its `Output` | Built by |
|---|---|---|---|
| `nevpt2_response` | On gpu0 under the manager's lock: the functional's forward and reverse pass (SC or PC, one root or E[W] at the state's or the pair's W), z^c and Φ, τ, ζ and t, the Z-vector by the block solve, the gate; with dynamic weights first one Z-vector a root (`casscf_response`'s dynamic solves, reused, not copied), then q and u; of a coupling the three functionals and D^PT2, beside `[gradient]` after the state's over the one forward walk | (Z, z, Θ), the extra adjoint (h̄, Λ, X), the mix, ζ's pair coefficients, of a coupling each functional's, the class energies, the diagnostics | #3327, #3330, #3333, #3334, #3336, #4144 |
| `df_gradient`, `DfGradient<Casscf>` | As the CASSCF gradient's, with the extra adjoint in D, W and the `n_aux × n_mo × n_mo` store, ζ's combination in the same pass; of a coupling one pass over the summed functional, or three with `pieces`, after the state's where `[gradient]` is beside it | As the CASSCF gradient's; of a coupling each piece's | #3316, #3530, #3330, #3334, #4144 |
| `densities`, `one_electron_gradient` | As the CASSCF gradient's | D and W; the one-electron terms | #3936 |
| `gradient`, `Gradient<Casscf>` | A host step, unchanged; beside `[nevpt2]` its record gains the response's | The gradient, its terms | #3530, #3936 |
| `nac`, `Nac<Nevpt2>` | A host step: the one-electron, metric and CSF terms, summed by the options | `nac`'s one `Output`, the total, the numerator and the CSF terms, and NEVPT2's record, with `pieces` h_PQ, d^CAS and d^PT2 | #3334, #3938 |

## Config

| Key | Default | Meaning |
|---|---|---|
| `[nevpt2]` with `[gradient]` | | The SC- or PC-NEVPT2 gradient (`contraction`) of a one-root `[casscf]`, or with `quasi_degenerate` of QD state `[gradient] root` of a state average, at fixed or dynamic weights; `frozen_core` taken |
| `[gradient] root` | 0 | Without `quasi_degenerate`, 0 alone; with it, the QD state K, H_eff's eigenvalues ascending; past the last is `InvalidConfig` naming the key |
| `[nevpt2] quasi_degenerate` with `[nac]` | | The QD-NEVPT2 coupling between `[nac] states = [P, Q]`, QD states, bra and ket, at fixed or dynamic weights; beside `[gradient]` both properties in one run ("Steps") |
| `[nac] pieces` | false | true reports h_PQ, d^CAS, d^PT2 and csf beside the total, three derivative passes; false one pass over their sum |
| `[nac] mult_ediff`, `use_etfs` | false, false | "The coupling" |
| `[casscf] response_tolerance` | 1e-10 | The Z-vector's, as the CASSCF gradient's |

**Refused when the config is read**, each `InvalidConfig` naming the keys:
`[gradient]` or `[nac]` beside `[nevpt2]` over a `[casci]`; `[gradient]`
beside `[nevpt2]` over a `[casscf]` of two or more roots without
`quasi_degenerate` (the state-specific gradient of a state average's root:
its reference is the QD gradient); `[gradient] root` other than 0 without
`quasi_degenerate`; `[nac]` beside `[nevpt2]` without `quasi_degenerate`;
`[nac]` with `frozen_core`; `[nac] states`
missing, equal or past the last QD state; `[nac] pieces` under `[casscf]`
alone (and `[nac]` beside `[gradient]` there, which beside `[nevpt2]
quasi_degenerate` plans both, "Steps");
and the energy's own refusals, fewer than two roots with
`quasi_degenerate` among them ([`nevpt2.md`](nevpt2.md), "Config"). `gradient.json` gains
`contraction`, `e_casscf`, `e_corr`, `max_zc`, `min_inactive_gap`, the
gate's six `asymmetry` blocks and PC's `dropped`; a QD state's `state`,
H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`; with dynamic
weights `dynamic_weights_beta`, `weights`, `mix` and each solve's residual;
a load beside `[nevpt2]` requires the NEVPT2 fields (#3971).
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
| `nevpt2_response` | the builders' blocks B_aa, B_ca and B_va and the δs, B_cv, B_vc and B_cc never (their terms forward and back a run of the whole core's rows at a time, each run under the cap below, B_cc's diagonal resident), and the walk's four stage slots and their two pinned ends, B_cv's and B_vc's rows coming up from B's host end through two and the walk's bars on them going down onto Λ's host rows through the other two, a run of their rows at a time (`fb_mcscf::nevpt2::lagrangian::Spans::streamed`, `fb_mcscf::nevpt2::integrals::StreamedBars`): no `n_aux n_core n_virt` run on gpu0; a batch of B's orbital rows for the builders and of its aux rows for z^c, a run of Λ's orbital rows on its way down and a batch of Λ^Φ's aux rows, each under the cap below, Λ̃ for X, `n_aux n_ao n_mo`; B_aa's, B_ca's and B_va's bars; dm3's, f3ca's and f3ac's bars, `n_act⁶` each, a root's (every root's for QD), and SC one pair's transition bars at a time, PC every ordered pair's dm3 bar after its walk; the tile of determinants `rdm3`, its adjoint and the transition one's take, under the cap below; the block solve's tenants at one column (`fb_mcscf::zvector::BlockSpans`), with dynamic weights every root's Z-vector | B in the MO basis, `n_aux n_mo²`, on its host end alone; Λ, `n_aux n_mo²`, in the `Output`, never whole on gpu0; h̄, X, A, `n_mo²`; z^c; the amplitudes; ȳ every root's |
| `df_gradient` | As the CASSCF gradient's | The store and its partner `n_aux n_mo²` each, charged and refused past the host cap |

**B in the MO basis is on the host alone** ([`memory.md`](memory.md),
"Batched only"): it stays on the pinned host end
`EriManager::transform` fills, never on gpu0, and each reader takes a
batch at a time (`fb_mcscf::nevpt2::adjoint::BMo`). The builders take a
batch of its orbital rows, `[p0, p1)` over every q and Q, one run of the
host end, up through their host end into their scratch and permute each
block's rows in the batch out of it, the same copies as from B whole;
z^c takes a batch of its aux rows, which Φ and Λ^Φ need each B^L whole
for, gathered on the host (`n_mo²` runs of the batch's width) into its
host end and uploaded, its rows of g and w then of the batch (#4064).
**Λ is formed on the host and is never whole on gpu0**: it is the
`Output`'s own, on the heap, which every writer adds onto
(`fb_mcscf::nevpt2::adjoint::sc_adjoint_rows`,
`qd_adjoint::qd_adjoint_rows`, `lagrangian::Tenants::lagrangian_rows`
and `qd_lagrangian_rows`; #4066). The class walks add their bars on
B_cv and B_vc onto Λ's host rows through the stage's two bar slots, a
run of the block's rows at a time, each slot flushed when a run leaves
its rows and both after the walk (`StreamedBars`, #4098); their bars on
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
**What works on it is batched**: Λ on its way to the orbital source term a
batch of its orbital columns (Λ_L's second index, the slowest of B_MO's
layout, so a batch is one run, and `EriManager::lambda` takes it over
those columns alone), and z^c's two products, D B^L and z B^L and then
D B^L z, a batch of aux rows (`fb_mcscf::nevpt2::zc::adjoint_batched`).
The whole-Λ forms' copy of Λ for its symmetrization on gpu0 is batched
too, a batch of aux rows at a time; the step's layout declares none, as
Λ is symmetrized on the host (`Functional::streamed_scratch`). Each, B's
batches among them, is declared at the whole tensor where that
is under 512 MiB and else at the widest batch under it, never under one
row or column, the RDM tiles' cap (`TILE_BYTES`, narrowed by a test's
`with_tile_cap`) (#3942, #4064). B's batches ride in scratch the
Lagrangian already declares: the builders' in its one scratch (the
adjoint's share) and the orbital source's host end, z^c's device batch
in its first product's run and its host batch in the same host end,
narrowed to what that end holds.

**The `n_act⁶` arrays are held whole, and the tile that forms them is
capped.** dm3, f3ca and f3ac and their bars (PC diagonalizes dm3
regrouped as its `n_act³ × n_act³` metric) are held whole, a root's or a
pair's at a time as the table says; the tile of determinants that forms
them or takes their bars back onto a CI vector is scratch, declared at
every determinant where that is under 512 MiB and else at the widest tile
under it, never under one determinant's, and the build forms them in
tiles of that width (`fb_mcscf::nevpt2::adjoint`'s `TILE_BYTES`; a test
narrows it by `with_tile_cap`). The streamed QD adjoint, the step's,
holds one such tile at a time: the walk hands each ordered pair's
transition bars over, `n_act² + n_act⁴ + n_act⁶` a pair, which it holds
whole through the walk and folds onto ȳ after it, its transition tile in
the walk's room (`fb_mcscf::nevpt2::qd_adjoint::streamed_scratch`,
#4140); the resident form folds each pair as it is handed over, its tile
beside the walk's. No tenant grows as `n_act⁴ n_det` (#3941).

**The step says its scratch by group.** `mem_budget` logs at `debug`
(`log_level = "debug"`, `--budget-only` too) gpu0's device and pinned
scratch by group of tenants, each the bytes its layout grew by, so the
groups sum to what the budget table declares; the Lagrangian's builders'
arrays and their bars by name, and its one scratch by the four users it
is the most of (`fb_mcscf::nevpt2::lagrangian::Spans::parts`). Over
c5adacc2 (#3803), PC, cc-pVDZ / cc-pVDZ-JKFIT, `--budget-only` on the
RTX 3080, in GiB, the strings and sigmas (at most 1 MiB) left out:

| Group | Decapentaene CAS(10,10), one root | QD, two roots | Its coupling | L-RSB SA(2)-CAS(12,12), QD state 1 | Its coupling |
|---|---|---|---|---|---|
| AOs, aux | 200, 976 | | | 530, 2578 | |
| The active-space integrals | 0.109 | 0.109 | 0.109 | 1.061 | 1.061 |
| The RDMs, the Fock matrices, H's store | 0.098 | 0.098 | 0.098 | 0.395 | 0.395 |
| H̃'s response | 0.077 | 0.078 | 0.078 | 0.425 | 0.425 |
| h and B over every orbital, `n_aux n_mo²` | 0.291 | 0.291 | 0.291 | 5.400 | 5.400 |
| The sums' h̄, Λ and X, Λ `n_aux n_mo²` | 0.291 | 0.291 | 0.291 | 5.400 | 5.400 |
| The Lagrangian's | 1.176 | 1.918 | 1.918 | 15.979 | 15.979 |
| of it the builders' arrays; their bars | 0.117; 0.117 | 0.177; 0.162 | 0.177; 0.162 | 1.964; 1.920 | 1.964; 1.920 |
| of it the one scratch, the most of: | 0.759 | 1.392 | 1.392 | 10.795 | 10.795 |
| the adjoint's (Λ's copy, `n_aux n_mo²`, and the RDM tiles) | 0.530 | 1.392 | 1.392 | 5.931 | 5.931 |
| the walk's (`WALK_BYTES`) | 0.759 | 0.883 | 0.883 | 1.000 | 1.000 |
| z^c's (two `n_aux n_mo²` products) | 0.582 | 0.582 | 0.582 | 10.795 | 10.795 |
| A coupling's | | | 0.138 | | 0.268 |
| **Device** | **2.042** | **2.785** | **2.924** | **28.660** | **28.929** |
| Pinned: B's host end; the Lagrangian's (Λ's way down); the rest | 0.291; 0.308; 0.077 | 0.291; 0.311; 0.077 | 0.291; 0.311; 0.082 | 5.395; 5.580; 0.751 | 5.395; 5.580; 0.816 |

Over #3942, L-RSB's SA(2) at QD state 1, `--budget-only` on the RTX 3080,
in GiB: at CAS(12,12) the Lagrangian's one scratch is the adjoint's,
1.976 (the hand-off's RDM tile beside the walk's), z^c's 0.582 and the
source's 0.002, so the Lagrangian's is 7.160 and the device 19.841
(gradient) and 20.109 (coupling); pinned 7.329 and 7.393, the
Lagrangian's host end 1.182. At CAS(6,6) the device is 16.510 and 16.534
and pinned 6.688 and 6.692, from 25.796, 25.820, 11.086 and 11.089.
Over #4064, B on its host end alone, the device is 14.445 (gradient) and
14.714 (coupling) at CAS(12,12) and 11.114 and 11.139 at CAS(6,6), each
5.396 under #3942's, the group "h over every orbital" 0.004 and the
Lagrangian's unchanged (B's batches ride in its scratch); pinned
unchanged, B's host end 5.395. Over #4066, Λ on the host, the device is
9.050 (gradient) and 9.318 (coupling) at CAS(12,12) and 5.719 and 5.743
at CAS(6,6), each 5.395 under #4064's, the group "the sums' h̄ and X"
0.004 and the Lagrangian's unchanged (Λ's row runs ride in its scratch and
host end); pinned unchanged. Over #4110, the builders' B_cv, B_vc and B_cc
off gpu0 (`Spans::streamed`), the device is 7.378 (gradient) and 7.646
(coupling) at CAS(12,12) and 3.907 and 3.931 at CAS(6,6), 1.672 and 1.812
under #4066's: the Lagrangian's arrays 1.964 to 0.379 and their bars 1.920
to 1.774 at CAS(12,12), its adjoint's share 1.976 to 1.535, and the walk's
stage 0.500 beside them; pinned 0.250 more, the stage's end and the core
runs' rows (7.579 and 7.643, 6.938 and 6.942). Over #4098, the walk's
bars on B_cv and B_vc onto Λ's host rows through the stage, it is 6.438
(gradient) and 6.706 (coupling) at CAS(12,12) and 2.906 and 2.931 at
CAS(6,6), 0.940 and 1.001 under #4110's: the Lagrangian's bars 1.774 to
0.334 at CAS(12,12), the walk's stage 0.500 to 1.000; pinned 0.250 more,
the bars' end (7.829 and 7.893, 7.188 and 7.192). No `n_aux n_core
n_virt` run is on gpu0. Over #4140, the hand-off's tile in the walk's
room after it, it is 5.947 (gradient) and 6.216 (coupling) at
CAS(12,12) and 2.899 and 2.923 at CAS(6,6), 0.491 and 0.007 under
#4098's: the adjoint's share of the one scratch 1.535 to 1.045 at
CAS(12,12) (the two pairs' bars, 0.045, beside the walk's 1.000, where
the 0.512 tile sat beside both) and 1.008 to 1.001 at CAS(6,6); pinned
unchanged. By group, in GiB, on the RTX 3080 (cards read):

| Group | CAS(6,6) gradient | Its coupling | CAS(12,12) gradient | Its coupling |
|---|---|---|---|---|
| The active-space integrals | 0.307 | 0.307 | 1.061 | 1.061 |
| The RDMs and Fock matrices; H's store; H̃'s response | 0.012; 0.089; 0.001 | 0.012; 0.089; 0.001 | 0.080; 0.315; 0.425 | 0.080; 0.315; 0.425 |
| h over every orbital; the sums' h̄ and X | 0.004; 0.004 | 0.004; 0.004 | 0.004; 0.004 | 0.004; 0.004 |
| The Lagrangian's | 2.482 | 2.482 | 4.057 | 4.057 |
| of it the builders' arrays; their bars; the walk's stage | 0.076; 0.075; 1.000 | 0.076; 0.075; 1.000 | 0.379; 0.334; 1.000 | 0.379; 0.334; 1.000 |
| of it the one scratch, the most of: the adjoint's; the walk's; the source's; z^c's | 1.001; 1.000; 0.002; 0.502 | 1.001; 1.000; 0.002; 0.502 | 1.045; 1.000; 0.002; 0.582 | 1.045; 1.000; 0.002; 0.582 |
| A coupling's | | 0.024 | | 0.268 |
| **Device** | **2.899** | **2.923** | **5.947** | **6.216** |
| Pinned: B's host end; the Lagrangian's (Λ's way down and the stage's two ends); H̃'s response; host ends; a coupling's | 5.395; 1.572; 0.158; 0.063 | 5.395; 1.572; 0.158; 0.063; 0.004 | 5.395; 1.682; 0.613; 0.138 | 5.395; 1.682; 0.613; 0.138; 0.065 |
| **Pinned** | **7.188** | **7.192** | **7.829** | **7.893** |

The plan's device total, the outputs, the scratch and the BLAS workspace
with no rows of B resident, is 4.14 and 4.16 GiB at CAS(6,6) and 7.21 and
7.50 at CAS(12,12) (from #4098's 4.15, 4.17, 7.70 and 8.00, and #4110's
5.15, 5.17, 8.65 and 8.94). On the RTX 3080 at its default cap (the free
memory less the 4 GiB margin, 4.89 GiB read) CAS(6,6) is accepted and
CAS(12,12) refused; at `[resources] device_cap_mib = 8000`, the cap that
leaves the derivative's kernel stack its room ([`memory.md`](memory.md),
"Caps and margins"), every case is accepted, the rest of the cap going to
rows of B ("Batched only"): 568 of 2578 rows for the CAS(12,12) gradient
and 292 for its coupling, which #4098's 8.00 refused; the gfx1200's
16 GiB, about 11.9 by the same margin, accepts every case.

Before #3941 decapentaene declared 11.0 and 20.6 GiB ("What a run
measured"), the RDM adjoints' tile at every determinant. Past it, what
grows with the molecule is `n_aux n_mo²`: B, Λ, Λ's copy in the
adjoint's scratch and z^c's two products, and their host ends, 0.29 GiB
a copy on decapentaene and 5.4 GiB on L-RSB, each now on the host or
batched under the cap (#3942 to #4098). The `n_act⁶` arrays and the walk are under 2 GiB each.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The references are
generated and committed, never recomputed in a test: at fixed weights the
`cpp-final` goldens carried unedited (`mcscf/gpu/tests/data/README.md`'s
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
| A walk in batches, an adjoint in tiles | whole | 1e-13; for the tiled RDM adjoint's y and Λ, of their term scale (below) | the same sums |
| Λ's copy, its read-back and z^c's products in aux or column batches; Λ formed on the host by row runs | whole; Λ whole on gpu0 | Λ's symmetrization exact, on gpu0 or the host; X, Φ, Λ^Φ, 𝒲 and y^c each element within 2 γ_K of its magnitudes' sum (below); Λ by row runs, h̄ and y 1e-13 of their largest element | the same products, summed in another order |
| z^c's stationarity; ∂E[W]/∂w_r against ⟨γ̄_SA, γ_r⟩ | the five-point difference | 1e-8 | the difference's truncation |
| Each Lagrangian's stationarity (orbital, CI, root-pair directions, and the weights moving with the energies at dynamic weights) | zero | 1e-7 of the source's norm | the Z-vector's tolerance through the difference |
| The gate's six blocks | zero | 1e-8 | the Z-vector's 1e-10 through ‖∂g‖ |
| The extra adjoint's part of a gradient | the difference of its closed form | 1e-7 hartree/bohr | the difference's error at h = 5e-3 |
| The single-state SC and PC gradients from the config, every component, every electron and with a frozen core | the carried Richardson values; `nevpt2_gradient_frozen_core.json`'s (#3531) | 1e-6 hartree/bohr | above |
| Each QD state's, fixed weights; with a frozen core; dynamic weights; open shells | the carried differences; the five-point difference of this tree's own QD energy at h = 5e-3 (#3330, no carried one differences a frozen core); #3310's; #3335's | max(1e-6, twice the error bar) | above, and a reference's own bar where larger |
| The coupling's pieces, `pieces = true` | the carried brute force and differences; #3310's; #3761's (#3337) | max(1e-6, twice the error bar), up to s_P s_Q | above |
| D^PT2, every ordered pair | the carried brute force's ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩ (`qd_nevpt2_nac/`) | 1e-6 | the input shift: the brute force was written on `cpp-final`'s fixture states, which differ from this tree's goldens by up to 8e-6 relative in an input; D is first order in them, times its largest element, 7e-2: 5.6e-7 |
| `pieces = false` | the sum of the pieces | 1e-8 | the solves' tolerances: two summed against three apart |
| d_PQ = −d_QP, every piece | itself | 1e-10 of its norm | the passes' sums |
| q and u | their sums | 1e-12 | W′'s rows and columns |
| At W′ = 0 | the fixed-weight result | 1e-10 (layer), 1e-8 (step) | the same arithmetic; one solve against another |
| Every gradient's sum over atoms | zero | 1e-8 | translation invariance |
| With q and u dropped at β = 10 | the dynamic reference | misses the bar | the correction is what the case tests |

**The RDM adjoint in tiles** (#3941) is held against one tile by `sc_adjoint`
with `rdm3_adjoint` in two tiles and its forward whole (`with_tile_cap`).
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

**The `n_aux n_mo²` batches** (#3942) are held against the whole under
`with_tile_cap`. Λ's symmetrization is the same two products an element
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

Measured on the gfx1200 in one run of each row (a probe script re-running
the release binary, outside the tree; R0 the
golden's geometry, its restarts from ±1e-2 bohr along two seeded
directions):

| Varied | PC state 1, restart σ_g (max) | repeat over one SCF and CASSCF |
|---|---|---|
| none: `conv_tol_grad` 1e-11, `response_tolerance` 3e-12 | 1.8e-11 (7.8e-11) | 2.3e-11; PC states 0 and 2, 3.5e-13 and 3.2e-13; SC state 1, 3.8e-13 |
| `conv_tol_grad` 1e-12 | 1.2e-11 (5.0e-11) | |
| `response_tolerance` 3e-11; 3e-10 | 1.6e-11 (7.4e-11); 2.0e-11 (1.1e-10) | |
| the cut raised to 1e-12 … 1e-8 of the largest (a probe build) | | 1.8e-11 to 5.8e-11 |
| the cut raised to 2e-8, 1e-7, 1e-6, dropping Sijr's 1.27e-8 mode | | 1.2e-13, 2.2e-13, 2.3e-13 |

## What a run measured

The three steps' wall time by stage, with the peak device memory against
the declared footprint (#3338), on [`nevpt2.md`](nevpt2.md)'s "Measured"
systems: the SC and PC gradient of one root, a QD state's at fixed and at
dynamic weights, and a QD coupling with its pieces apart. Each column is
one run of the release binary, `sync_stages = true`, on one RTX A6000
(card 0 of a 2× RTX A6000 VM, 48 GiB, CUDA 13.0, driver 580.196.11), the
card's two locks held, nothing else on it, at 7aa65fb2 (#3337's branch
before its merge as PR #3847, over #3336, #3335 and #3768's) with a measurement patch beside it: stage
scopes, each a `Scope::end` over gpu0's stream, around the functional's
builders forward, the class walks backwards, the builders backwards and
inside it `rdm3_adjoint`, QD's `trans_rdm3_adjoint` inside the walk, the
orbital source, z^c and Φ, the Z-vector and the gate in `lagrangian`, and
in `nevpt2_response` the per-root Z-vectors, E\[W\]'s forward, D^PT2's walk
and the coupling's two piece solves (the patch is on the PR, not
committed). The configs are cc-pVDZ / cc-pVDZ-JKFIT, `[resources]` and
`[eri]` the defaults, every electron correlated:

| Case | AOs, aux | core, active, virtual | Reference |
|---|---|---|---|
| Water (`examples/water.xyz`), one root | 24, 116 | 3, CAS(4,4) `[2, 3, 5, 6]`, 17 | `[casscf]`, `conv_tol_grad` 1e-8 |
| Skew water (`examples/water_cs.xyz`), QD state 0, the coupling ⟨0\|∂1⟩ | 24, 116 | 3, CAS(4,4) frontier, 17 | `[casscf]` of two roots, equal weights or `dynamic_weights_beta = 3`, `conv_tol_grad` 1e-8 |
| Decapentaene (`tests/data/decapentaene.xyz`), its π | 200, 976 | 31, CAS(10,10) `[31..=37, 42, 46, 47]`, 159 | `[casscf]`, one root or two as water's, `conv_tol_grad` default |
| gly5 (`tests/data/gly5.xyz`), one root | 379, 1861 | 77, CAS(6,6) frontier, 296 | `[casscf]`, `conv_tol_grad` default |

Each time is the stage's total over the step, in ms (`timing.json`'s
rows); a stage the case does not run is blank, and `nevpt2_response`'s
run holds up to 0.4 s no scope covers (reads, M = Cᵀ ȳ, a coupling's
own J/K passes):

| Water, skew water | SS SC | SS PC | QD SC | QD PC | DW SC | DW PC | NAC SC | NAC PC |
|---|---|---|---|---|---|---|---|---|
| The reference: `casscf`'s run | 229.9 | 226.4 | 514.0 | 516.6 | 434.0 | 433.2 | 513.8 | 509.4 |
| H̃'s point: h, B over every pair, F, the Hessian | 5.7 | 5.7 | 5.7 | 5.7 | 5.6 | 5.7 | 5.6 | 5.7 |
| With dynamic weights: one Z-vector a root |  |  |  |  | 488.1 | 488.5 |  |  |
| QD: E\[W\]'s builders and walk forward, H_eff |  |  | 61.1 | 66.7 | 61.4 | 66.6 | 61.1 | 66.4 |
| The functional's builders forward | 1.8 | 1.8 | 2.9 | 3.0 | 3.0 | 3.0 | 2.9 | 2.9 |
| The class walks backwards | 72.0 | 71.4 | 233.8 | 147.9 | 234.3 | 148.1 | 239.0 | 152.3 |
| The RDM adjoints: `rdm3_adjoint`, QD's `trans_rdm3_adjoint` | 1.8 | 1.6 | 3.6 | 3.6 | 3.6 | 3.6 | 3.6 | 3.5 |
| The builders backwards, the rest | 1.6 | 1.6 | 1.8 | 1.8 | 1.8 | 1.9 | 1.8 | 1.8 |
| The orbital source twice, z^c and Φ | 1.6 | 1.5 | 1.6 | 1.6 | 1.7 | 1.6 | 1.6 | 1.6 |
| The Lagrangian's Z-vector | 178.7 | 178.7 | 362.9 | 365.0 | 395.7 | 402.1 | 345.3 | 350.7 |
| The symmetry gate | 22.0 | 21.6 | 21.9 | 22.2 | 21.7 | 22.7 | 25.3 | 25.6 |
| A coupling: D^PT2's walk |  |  |  |  |  |  | 47.3 | 56.4 |
| A coupling: d^CAS's and d^PT2's solves |  |  |  |  |  |  | 639.2 | 636.6 |
| **`nevpt2_response`'s run** | **291.8** | **288.9** | **711.0** | **629.2** | **1232.6** | **1156.1** | **1392.1** | **1319.1** |
| **The derivative pass**, `casscf_df_gradient`'s run | **70.9** | **70.6** | **71.4** | **71.0** | **71.1** | **71.1** | **107.5** | **109.1** |
| `casscf_gradient`'s or `nevpt2_nac`'s host sum | 4.9 | 5.2 | 4.8 | 4.8 | 5.0 | 4.8 | 15.2 | 15.0 |
| **The three steps** | **367.6** | **364.7** | **787.2** | **704.9** | **1308.7** | **1231.9** | **1514.9** | **1443.1** |
| Device peak; declared, MiB | 1048; 134 | 1044; 135 | 1204; 135 | 1204; 136 | 1202; 135 | 1044; 136 | 1204; 135 | 1204; 136 |

| Decapentaene, gly5 | SS SC | SS PC | QD SC | QD PC | DW SC | DW PC | NAC SC | NAC PC | gly5 SC | gly5 PC |
|---|---|---|---|---|---|---|---|---|---|---|
| The reference: `casscf`'s run | 3325 | 3338 | 4835 | 4846 | 6848 | 6852 | 4847 | 4891 | 133763 | 133607 |
| H̃'s point: h, B over every pair, F, the Hessian | 379 | 380 | 402 | 402 | 402 | 403 | 404 | 403 | 3205 | 3175 |
| With dynamic weights: one Z-vector a root |  |  |  |  | 11446 | 11454 |  |  |  |  |
| QD: E\[W\]'s builders and walk forward, H_eff |  |  | 5603 | 6688 | 5631 | 6695 | 5631 | 6696 |  |  |
| The functional's builders forward | 1119 | 1122 | 4068 | 4093 | 4092 | 4092 | 4092 | 4092 | 98 | 98 |
| The class walks backwards | 1960 | 2913 | 5939 | 5789 | 5962 | 5798 | 50943 | 50485 | 19975 | 23189 |
| The RDM adjoints: `rdm3_adjoint`, QD's `trans_rdm3_adjoint` | 2506 | 2518 | 6329 | 6294 | 6352 | 6293 | 6354 | 6295 | 173 | 173 |
| The builders backwards, the rest | 12 | 12 | 32 | 32 | 32 | 32 | 32 | 32 | 70 | 70 |
| The orbital source twice, z^c and Φ | 462 | 463 | 467 | 466 | 467 | 467 | 468 | 468 | 4737 | 4717 |
| The Lagrangian's Z-vector | 8021 | 8067 | 15388 | 14672 | 14335 | 14533 | 17438 | 16195 | 38777 | 38626 |
| The symmetry gate | 961 | 964 | 1087 | 1089 | 1050 | 1050 | 1230 | 1232 | 5312 | 5311 |
| A coupling: D^PT2's walk |  |  |  |  |  |  | 5377 | 6106 |  |  |
| A coupling: d^CAS's and d^PT2's solves |  |  |  |  |  |  | 18367 | 18497 |  |  |
| **`nevpt2_response`'s run** | **15464** | **16481** | **39585** | **39795** | **50001** | **51046** | **110753** | **110913** | **72597** | **75589** |
| **The derivative pass**, `casscf_df_gradient`'s run | **1701** | **1716** | **1821** | **1795** | **1806** | **1796** | **3822** | **4057** | **16436** | **16372** |
| `casscf_gradient`'s or `nevpt2_nac`'s host sum | 141 | 140 | 139 | 138 | 138 | 142 | 425 | 428 | 407 | 409 |
| **The three steps** | **17306** | **18337** | **41545** | **41728** | **51945** | **52984** | **115000** | **115398** | **89440** | **92370** |
| Device peak; declared, MiB | 13608; 12534 | 13608; 12534 | 23520; 22446 | 23520; 22446 | 23590; 22518 | 23590; 22518 | 23664; 22589 | 23664; 22589 | 13414; 12329 | 13414; 12329 |

The peak is `nvidia-smi`'s used memory on the card, sampled every 100 ms
over the run; declared is the run's budget total on gpu0 (`budget.txt`).
The peak is the declaration plus 0.9 to 1.1 GiB in every run, the CUDA
context and the loaded kernel modules, the derivative kernels' among
them, which nothing budgets: nothing the three steps allocate goes past
its layout. `nevpt2_response`'s own scratch is 3.6 to 4.1 MiB on water,
11.0 GiB on decapentaene's one root and 20.6 GiB (20.8 GiB with the
coupling) on its two, and 9.9 GiB on gly5; since #3941's tile cap
decapentaene's PC declares 2.0, 2.8 and 2.9 GiB ("What it holds").

- **The Z-vector is every size's largest stage**: 61 % of water's
  `nevpt2_response`, 52 % of decapentaene's and 53 % of gly5's at one
  root, each product a J/K pass of the manager's (15 products on
  decapentaene, 0.53 s each; 34 on gly5, 1.1 s each). With dynamic
  weights the roots' own Z-vectors cost about as much again (11.4 s on
  decapentaene's two roots), and a coupling's two piece solves 18.4 s.
- **The RDM adjoints are a CAS(10,10)'s cost**: `rdm3_adjoint` is 2.5 s
  of decapentaene's one root, 16 %, about twice `rdm3`'s forward 1.4 s
  ([`nevpt2.md`](nevpt2.md), "Measured"), and the two roots' and the
  pair's 6.3 s with QD; on gly5's CAS(6,6) they are 0.2 s.
- **The class walks backwards are a molecule's cost**: 20 s of gly5's
  SC, 28 % of its response, against the energy's 4.9 s walk forward, so
  the walk backwards is about four forwards.
- **The coupling's walk backwards was decapentaene's outlier, Sijrs at
  a zero weight** (#3802): h_PQ's QD walk at W^PQ took 51 s against a QD
  state's 5.9 s over the same pairs on the A6000, 4.5 s of it blocked
  in its 86 syncs. Sijrs runs backwards once, at tr W̄, and tr W^PQ = R_P · R_Q is
  exactly 0 at two roots. Its P = g ⊙ θ / D² is a 1 × 1 batched gemm at
  α = that weight, and cuBLAS makes α = 0 one `cudaMemset2DAsync` a batch,
  n_core² n_virt² = 24 295 041 host launches that no sync counts (an
  `nsys` run's). Every Sijrs bar is the weight's multiple, so at a zero
  weight the walk now forms the norm and the energy and adds no bars. The
  rest of the walk is a QD state's. On the RTX 3080 (10 GiB, CUDA 13.0,
  driver 580.126.20, its lock held, no other compute process on it), the
  release binary of one tree with the skip switched off and on, one run
  each, `sync_stages = true`, the configs above with `[nac] pieces =
  true`. The scopes (`qd walk backwards` and its children, `slab` a slab
  formed) are committed. Times in ms, syncs the host waits:

| Decapentaene coupling ⟨0\|∂1⟩ | SC before | SC after | PC before | PC after |
|---|---|---|---|---|
| The walk backwards; its syncs | 32 295; 83 | 8 016; 83 | 31 371; 191 | 7 373; 191 |
| Each root's kets forward (SC), 2: slabs, syncs | 1 085: 18, 18 | 1 089: 18, 18 | | |
| Each ordered pair's norm walk (SC), 2: slabs, syncs | 2 368: 22, 28 | 2 382: 22, 28 | | |
| Each root's own walk (SC), 2: slabs, syncs | 4 359: 22, 32 | 4 397: 22, 32 | | |
| Each ket with its bra beside it (PC), 2: slabs, syncs | | | 6 331: 18, 186 | 6 340: 18, 186 |
| Sijrs at tr W̄ = 0: one slab, 5 syncs | 24 472 | 134 | 25 022 | 1 014 |
| **`nevpt2_response`'s run** | **98 577** | **74 990** | **99 404** | **74 093** |

The pairs' slabs are formed per entry, 11 an ordered pair under SC, but
at two roots the pairs are 2.4 s of the walk, and a QD state's walk is
8.2 s (SC, the same tree before the fix). Sijrs's 1.0 s under PC after
the fix is the hand-off's `trans_rdm3_adjoint`, queued on the stream and
waited for at Sijrs's first read. The coupling's results are the same to
the CASSCF's run-to-run convergence: d_PQ within 1.3e-6 (SC) and 4.5e-11
(PC) of its largest 0.33 bohr⁻¹, up to the phase that the runs choose.
Water's coupling walk is a QD state's. Any other α = 0 batched gemm costs
the same; the wrapper's fix is #4010.

- **The derivative pass is one pass over the extra adjoint**, as the
  design has it: 1.7 s on decapentaene, 16.4 s on gly5, the same with QD
  and dynamic weights, and three passes with `pieces = true` (3.8 s on
  decapentaene).
- **gly5's QD, dynamically weighted and coupling cases were not run**:
  its two-root SA-CASSCF over the frontier CAS(6,6) does not converge
  ([`nevpt2.md`](nevpt2.md), "Measured"), and its one-root CASSCF is
  134 s of the 230 s run before the gradient begins. Their costs scale as
  decapentaene's do from its one root.

## Where each piece is built

| Piece | Issue |
|---|---|
| This page | #3307 |
| The single-state and QD gradient references, carried | #3308 |
| The coupling's references, carried | #3309 |
| The dynamically weighted references | #3310 |
| `rdm3`'s adjoint | #3311 |
| The density-fitted adjoints onto Λ | #3312 |
| `trans_rdm3`'s adjoint | #3313 |
| SC's reverse: the einsum's adjoint, the slab reverse, Sijrs, Sijr, Srsi, Srs, Sij | #3314 |
| z^c and Φ's adjoint | #3315 |
| A caller's extra MO adjoint in the derivative pass | #3316 |
| The PT2 transition density | #3317 |
| SC's reverse: Sir, Sr, Si and the Dyall sweep | #3318 |
| PC's reverse: the class solve's adjoint, Sijr, Srsi, Srs, Sij | #3319 |
| ζ and t, and a symmetric combination of transition functionals | #3320 |
| PC's reverse: Sir, Sr, Si, the floor and the kept span's rotation | #3321 |
| The combination Σ T_MN d_MN with a caller's D^X | #3322 |
| E(h, B, c), the builders backwards, the orbital source term, the frozen core | #3323, #3432, #3433 |
| SC-QD's couplings backwards | #3324 |
| PC-QD's couplings backwards | #3325 |
| The single-state Lagrangian and its Z-vector | #3326 |
| The single-state Lagrangian's symmetry gate | #3507 |
| The single-state Lagrangian's stationarity | #3508 |
| `nevpt2_response`, one root, all-electron | #3327 |
| `[nevpt2]` with `[gradient]`, one root: the derivative pass, `gradient.json`, the Richardson check | #3530 |
| The single-state gradient's frozen core, and its reference | #3531 |
| E[W]'s adjoint | #3328 |
| The QD Lagrangian in the W form and its Z-vector | #3329 |
| The QD Lagrangian's gate and the state form | #3532 |
| The QD Lagrangian's stationarity | #3533 |
| A QD state's gradient through the steps | #3330 |
| Dynamic weights in the QD Lagrangian | #3331 |
| The QD coupling's numerator h_PQ | #3332 |
| The QD coupling's d^CAS and d^PT2, and the combination's solve | #3569 |
| The coupling pieces' antisymmetry through the derivative pass | #3570 |
| The dynamically weighted gradient through the steps | #3333 |
| `[nevpt2]` with `[nac]`: the three solves, the passes, `nevpt2_nac` and `nac.json`, on the H₈ ring | #3334 |
| `[nevpt2]` with `[nac]`: the config's other refusals, the example and its dry goldens | #3723 |
| `[nevpt2]` with `[nac]`: H₆ and the weighted skew H₂CO, `mult_ediff` and `use_etfs` | #3724 |
| Open shells: the gradients | #3335 |
| The dynamically weighted coupling | #3336 |
| Open shells: the coupling | #3337 |
| "What a run measured" and the crate docs | #3338 |

## Out of scope

The forward tangents, the Hessian-vector products and the Hessian (#3341);
conical intersections and their MECI search; the several-W solve; the
fold; `[optimize]`; a W of trace other than 0 or 1; the frozen core in the
coupling; the state-specific NEVPT2 gradient of a state average's root;
any gradient over a `[casci]`; the conventional ERI; multi-GPU walks; a
mixed-spin effective Hamiltonian.
