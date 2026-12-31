# Rust rebuild: the CASPT2 energy

This page is the design of record for `[caspt2]`: the fully internally
contracted DF-CASPT2 energy of every root of a `[casscf]` or a `[casci]`
reference, or of a `[rasscf]` or a `[rasci]` over a restricted active
space (RASPT2), state-specific, and with `multistate` the XMS, XDW and RMS
effective Hamiltonians of a state average's roots together, each over the
density fitting of the SCF's `EriManager`, on gpu0. It is a new
derivation: no `cpp-final` module is ported.
`docs/caspt2/caspt2.tex` is the derivation: "The zeroth-order
Hamiltonian", "The classes", "The Fock block of a class", "The couplings",
"The shifts", "IPEA" and "The multistate forms" there are the equations
this page names. The page keeps what spans the pieces: the decisions, the
module and its edges, the conventions, the classes, the couplings and the
solve, the shifts, the state-specific and multistate results, the
references, what runs where, the config, what a run writes and the bars.
Each piece's own spec is its rustdoc page ([`design.md`](design.md),
"Where a design lives"). Each rule it states has a row in
[`rules/caspt2.md`](rules/caspt2.md), "The CASPT2 energy", naming its
check. Where an issue of the milestone and this page disagree, the page
holds, and the issue's PR amends the page if the code proves it wrong.

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | A module of `fb-mrpt`, `fb_mrpt::caspt2` (`mrpt/gpu/src/caspt2/`), safe Rust: it launches no kernel of its own. The RDMs are `fb-ci`'s (`fb_ci::rdm`); the permute, the pairwise contraction and the denominator divide are `fb-recipes`' | The link footprint, `unsafe` status and dependents of `fb_mrpt::nevpt2`, whose integrals and metrics it reads, so no crate boundary has a reason ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| What it reuses | `fb_mrpt::integrals` (B's MO blocks, the external slabs), PC-NEVPT2's class metrics S, its one-body S₁ and its right-hand sides b_t, and its class solve with K replaced, each under its own name; nothing copied | A class's internally contracted span is PC-NEVPT2's, so its metric and ⟨Ω\|H\|0⟩ are too; only H0 differs ("The classes") |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused when the config is read | Every correlated method uses the ERI of the preceding SCF ([`mp2.md`](mp2.md), "The energy") |
| Where it runs | gpu0, the manager's J/K calls and transforms aside; not split | The amplitudes are resident on one card ("Where it runs and what it holds") |
| Which contraction | Fully internally contracted, single-state single-reference: each state, each rotated state in the multistate forms, has its own first-order space | The standard CASPT2 (Andersson, Malmqvist, Roos), and the one OpenMolcas computes, the outside comparison's |
| H0 | The generalized Fock operator projected on the reference and on the first-order space; the classes coupled through f_it, f_ta and f_ia, solved together. Over a RAS reference f_tu is zeroed between different RAS subspaces before anything reads it (F̂′, "The zeroth-order Hamiltonian") | The coupled H0 is what makes CASPT2 invariant to rotations within the core, active and virtual spaces; over a RAS reference F̂′ is what OpenMolcas computes, within 8e-9 hartree on every RAS case of `experimental/ras/raspt2` (its README's "The verdict"), and F̂′\|0⟩ stays in the RAS space, so its 4-RDM needs no wider space than the sigma's |
| Amplitudes | Spin-adapted by each like external pair's symmetry, ± as OpenMolcas's B±, E±, F±, G±, H±, in each class's orthonormal eigenbasis, resident on gpu0 | ± makes every class's metric block-diagonal over its external tuples, so each block is solved once and the couplings act between well-defined amplitudes; a run whose amplitudes do not fit is refused by the budget, nothing streamed |
| The contracted 4-RDM | dm4f, the 4-RDM contracted with the active Fock in its last generator, `fb-ci`'s ("Conventions and layouts"); over a RAS reference with F̂′'s active block, over the space's blocks at the sigma's extended space | With F last, every f-contraction a class reads is a transition RDM between ⟨0\| and F\|0⟩, at the order of the class's metric; F̂′\|0⟩ is a vector of the RAS space, so the transition is between two vectors of it and one more hole and electron is enough ([`rasscf.md`](rasscf.md), "The space") |
| Multistate | `multistate = "none"`, `"xms"`, `"xdw"` or `"rms"`; the XMS Fock is the average at the reference's weights, fixed or dynamic | QD-NEVPT2's choice ([`nevpt2.md`](nevpt2.md), "QD-NEVPT2"): the reference's orbitals are the CASSCF's own at those weights |
| IPEA | `ipea = 0.0` by default, not OpenMolcas's 0.25 | At 0 the energy is invariant to active rotations; any IPEA breaks it |
| Frozen core | `frozen_core`, spelled as `[mp2]`'s ([`mp2.md`](mp2.md), "Config"), `false` by default | One spelling for every correlated method |
| Spin | Every root has the molecule's spin; spin-free classes over spin-summed RDMs, the Fock spin-averaged | OpenMolcas's open-shell CASPT2, with no g1 to g3 correction |
| A RAS reference | `[caspt2]` beside a `[rasci]` or a `[rasscf]`, the same eight classes over the RAS root, **the internal space omitted**: no function is built for the CAS-sector determinants outside the RAS space ("The four references") | OpenMolcas's RASPT2, which omits it; what it is worth is reported, not built (−9.4e-5 to −1.9e-3 hartree on the prototype's cases, its least denominator 0.25, no intruder) |
| A core-excited reference | `min_holes` above 0: the class functions that refill the core, those whose determinants have fewer than `min_holes` holes in RAS1, are **projected out** of the first-order space ("The classes") | The CI has no element between the core-open and the core-full determinants, so the first-order space has none either. Kept, they move an averaged root by 0.4 to 1.4 millihartree and are intruders at IPEA 0.25, down to 0.0025 hartree (`experimental/ras/hexs`, its README's "The verdict"). OpenMolcas keeps them: its CASPT2 does not know of HEXS |
| What is built | The energy; of its reverse one state's | The shapes a gradient reads are kept ("What a gradient will read") |
| Layouts | Row-major, the last index fastest, everywhere | The tree's tensor convention, and `fb_mrpt::integrals`' |

## The module and its edges

`fb_mrpt::caspt2` knows nothing of a step and allocates nothing: every
buffer it writes and every scratch it carves is its caller's, sized by
its own functions from the counts alone, so a step's `mem_budget` sizes
them before any block exists. Its modules:

- **`mod.rs` and its Fock**: a state's or an average's
  generalized Fock from (h, B, dm1), split into its blocks, E0, the
  canonical core and virtual, F̂′ over a RAS reference, and a state's
  `Inputs`.
- **`classes`**: each class's S, A and b, its solve and
  its uncoupled energy; **`classes_adjoint`** each class's
  backwards, and **`adjoint`** one state's whole
  ([`caspt2_gradient.md`](caspt2_gradient.md)).
- **`sigma_it`, `sigma_ta`, `sigma_ia`**: the couplings'
  action on the amplitudes, one Fock block a file.
- **`shift`** and **`ipea`**: the denominators' shifts
  and their corrections; the IPEA terms of each class's A.
- **`solve`**: the coupled first-order equation and the total.
- **`state`**: every root's state-specific result, the body of
  `[caspt2]`.
- **`xms`** and **`xdw`**: the rotation, the
  couplings ⟨Ĩ\|H\|Ψ1_J̃⟩, H_eff; the dynamic weights and each state's
  Fock.
- **`multistate`**: XMS, XDW and RMS of the roots together, the body of
  `[caspt2] multistate`.

What it reads of other crates and modules:

- **`fb-ci`'s `rdm`**: `trans_rdm3`, of a root with itself for dm1 to
  dm3 and of two for the multistate couplings' transition RDMs; and
  `rdm4_f`, the contracted 4-RDM.
- **`fb_mrpt::nevpt2`**: `integrals`, and `pc`'s metrics, one-body
  blocks, right-hand sides and solve.
- **`fb_mcscf::ras`**: over a RAS reference its `Spec`, whose subspaces
  F̂′ zeroes between and whose space the RDMs run over.
- **`fb-recipes`**: `einsum`'s `permute` and `contract`, and `divide_t1`.
- **`fb-mcscf`'s** `fock` and `canonical`.

It calls no `EriManager`: `state` reads the reference's (h, B) in its
orbitals, B over every orbital `[p][q][Q]`, and builds F^I and each
root's f from them with `fock`, and the MO blocks by rotating B to the
root's canonical orbitals. `fb-steps` holds `[caspt2]`,
whose step builds that (h, B) once, Cᵀ h C by two gemms and B by one
`EriManager::transform` of C by C.

## Conventions and layouts

**Indices**: i, j core; t, u, v, w, x, y active; a, b virtual; p, q any.
The class names are PySCF's, whose r and s are virtuals. **The orbital
order** is the CASSCF's: core, active, virtual
([`casscf.md`](casscf.md), "Orbitals, pairs and conventions"). **B's
blocks and the slabs** are `fb_mrpt::integrals`' ([`nevpt2.md`](nevpt2.md),
"Conventions and layouts"), the external Fock diagonals host slices.

**The generalized Fock** of a density D (one root's γ, or Σ_I w_I γ_I)
is f = F^I + F^A(D), `fock`'s, in the MO basis, row-major n_mo × n_mo,
symmetric. Its blocks: f_ij and f_ab, diagonal after the canonicalization
(e_core, e_virt); f_tu whole, n_act²; f_it (c × a), f_ta (a × v) and
f_ia (c × v), the couplings. **E0** = 2 Σ_i f_ii + Σ_tu f_tu γ_tu, the
frozen core's f_ii included; its active part is E0^act.

**The RDMs** are products of generators, row-major over the active
orbitals: dm1[p,q] = ⟨E_pq⟩, dm2[p,q,r,s] = ⟨E_pq E_rs⟩ and
dm3[p,…,u] = ⟨E_pq E_rs E_tu⟩, `nevpt2`'s and `make_dm123`'s raw forms.
**The f-contracted RDMs** take the active Fock as a last operator,
F = Σ_wx f_wx E_wx over the active orbitals:

| Name | Element | Size | Built by |
|---|---|---|---|
| dm2f | ⟨E_pq F⟩ = Σ_wx f_wx dm2[p,q,w,x] | n_act² | a contraction of dm2 |
| dm3f | ⟨E_pq E_rs F⟩ = Σ_wx f_wx dm3[p,q,r,s,w,x] | n_act⁴ | a contraction of dm3 |
| dm4f | ⟨E_pq E_rs E_tu F⟩ = Σ_wx f_wx ⟨E_pq E_rs E_tu E_wx⟩ | n_act⁶ | `fb-ci`'s contracted 4-RDM, one CI vector |

**dm4f's layout** is [p,q,r,s,t,u], row-major, the element above, for
one CI vector and one real symmetric f, the 4-RDM never held. It is the
transition 3-RDM between ⟨0\| and F\|0⟩, `trans_rdm3`'s dm3 with the ket
F\|0⟩, which is how a test may build it; F is spin-free, so F\|0⟩ keeps
the vector's string sets and swap parity. At f = 1, F\|0⟩ = N\|0⟩ and
dm4f = N dm3, N the active electron count. dm2f and dm3f are the same
transition's dm1 and dm2, and ⟨F⟩ = E0^act.

**Over a RAS reference** every RDM is over the space's blocks
([`rasscf.md`](rasscf.md), "The space"), the CI vector in block order,
each intermediate over the extended space at `max_holes + 1` and
`max_electrons + 1`: that is exact for dm1 to dm3, dm2f and dm3f, and for
dm4f with F̂′'s active block, since F̂′\|0⟩ is again a vector of the
space. dm4f with f_tu whole would need two more of each, and is not
built. Under a lower limit the extended space is also one hole below
`min_holes`, and every row of the table is exact there with F̂′'s active
block, dm4f among them.

## The zeroth-order Hamiltonian

H0 = P0 F̂ P0 + P_K F̂ P_K + P_SD F̂ P_SD, F̂ = Σ_pq f_pq E_pq
(`caspt2.tex`, "The zeroth-order Hamiltonian"): P0 the reference, P_K
the rest of the reference's CI space (the CAS space, or the RAS space
over a RAS reference), P_SD the first-order space, the span of the
eight classes. E0 = ⟨0\|F̂\|0⟩. The first-order equation is
P_SD (H0 − E0) \|Ψ1⟩ = −P_SD H \|0⟩, and E2 = ⟨0\|H\|Ψ1⟩.

**The core and the virtuals are canonical over the Fock that defines
H0**, the state's for the state-specific form, the average's for XMS,
each rotated state's for XDW and RMS, by `fb_mcscf::canonical`. **The
active orbitals are not rotated**: at `ipea = 0` the energy is invariant
to an active rotation, since H0 keeps f_tu whole.

**Over a RAS reference the active block is F̂′'s**: f_tu is zeroed for t
and u in different RAS subspaces (RAS1, RAS2, RAS3 of `ras`; one subspace
when neither limit binds, where F̂′ = F̂), every other block of f as it
is, and F̂′ defines H0, E0 = ⟨0\|F̂′\|0⟩ and every class's A, coupling and
dm4f. The core and virtuals are canonical over f, which F̂′ does not
touch. F̂′ maps the RAS space into itself, so (1 − P_RAS) F̂′\|0⟩ = 0,
where F̂ with f_tu whole has a component outside it (0.21 to 0.28 on the
prototype's RASSCF roots). The energy is invariant to an active rotation
within each subspace, at `ipea = 0`; a rotation across subspaces changes
the RAS space itself and is not a symmetry. f_tu whole over a RAS
reference is not built: it is not OpenMolcas's (4.6e-3 to 1.3e-2 hartree
off), and its dm4f needs the extended space at +2, up to 35 times the +1
space's dimension on a [10, 2, 10] space. A lower limit binds by itself:
with `min_holes` above 0, f_tu between RAS1 and the rest is zeroed even
where `max_holes` is the most RAS1 can hold, since f_{1s,t} would carry
F̂\|0⟩ out of the space.

## The classes

| Class | OpenMolcas | Ω | Basis | S | dm·f its A reads | b |
|---|---|---|---|---|---|---|
| Sr | C | E_at E_uv | (t, u, v), n_act³ | PC's: dm3 | dm4f, dm3 | PC's Sr |
| Si | A | E_ti E_uv | (t, u, v), n_act³ | PC's: dm3_h | dm4f, dm3f, dm3, dm2 | PC's Si |
| Sijrs | H± | E_ai E_bj | none | 1 | none | PC's (SC's) Sijrs |
| Sijr | E± | E_ti E_aj | t, n_act | PC's: hdm1 | dm2f, dm2 | PC's Sijr |
| Srsi | G± | E_ai E_bt | t, n_act | PC's: dm1 | dm2f, dm2 | PC's Srsi |
| Srs | F± | E_at E_bu | (t, u), n_act² | PC's: rm2 | dm3f, dm3 | PC's Srs |
| Sij | B± | E_ti E_uj | (t, u), n_act² | PC's: hdm2 | dm3f, dm3 | PC's Sij |
| Sir | D | E_ai E_tu ⊕ E_ti E_au | 2 n_act² | PC's two blocks | dm3f, dm3 | PC's Sir |

A class's **metric** S, its **right-hand side** b_t = ⟨Ω_t\|H\|0⟩ and its
basis order are PC-NEVPT2's, read through `nevpt2::pc` under their own
names ([`nevpt2.md`](nevpt2.md), "SC and PC"). **The ± coordinates** of
the paired classes (`classes`' "The ± coordinates" has the orders and
T): each like pair p ≤ q, p < q for −, has the blocks (Ω_t ± Ω_t′)/√2 of
metric S_± = S_d ± S_x (`caspt2.tex`, "The classes") and basis
U_±ᵀ S_± U_± = 1, cut where PC cuts S (at ε ≠ 0 OpenMolcas's, "IPEA"); Sijrs's pairs run (i ≤ j) outer,
(r ≤ s) inner, + then −. T maps them to PC's per-tuple coordinates, so a
per-tuple σ wraps as σ_± = Tᵀ σ T. Its block K_± = Uᵀ S U_± is **refined
once**, K_± += Uᵀ S (U_± − U K_±): S's rounding leaves U K_± off U_± by
ε / σ_k at a mode kept at σ_k of the largest, and the refinement by the
square of that.
**A class's Fock block** (`caspt2.tex`, "The Fock block of a class") is

```text
(H0 − E0)_PQ = A_PQ + Δ_t S_PQ        Δ_t = Σ e_virt − Σ e_core of the tuple
A_PQ = ⟨Ω_P† Ω_Q F⟩ − E0^act S_PQ + Σ_λ s_λ Σ_w f_{q_λ w} S_{P, Q[q_λ → w]}
```

the sum over the active labels q_λ of Ω_Q, s_λ = +1 where Ω_Q creates
into the label and −1 where it annihilates from it. ⟨Ω_P† Ω_Q F⟩ is S's
own RDM expression with each ⟨X⟩ replaced by ⟨X F⟩ and each constant by
E0^act: dm1 → dm2f, dm2 → dm3f, dm3 → dm4f. Sijrs's A is 0.

**Each class block is solved once**, PC's solve with K replaced by A,
cut at max(1e-13, 100 ε √d, `Options::floor`) of S's largest eigenvalue,
the floor 0 unless a caller raises it (at an IPEA
ε ≠ 0 OpenMolcas's cut, "IPEA"), U A's eigenbasis
there, H0 − E0 there λ_k + Δ_t. A class whose S is exactly 0, one with
no functions at its particle count (Srs over one active electron), is
empty and contributes 0, where NEVPT2 refuses it. **The
uncoupled energy** of a class is PC's finish with A for K,
E_t = −c Σ_k (Uᵀ b_t)_k² / (λ_k + Δ_t), c PC's weight.

**The core-refilling functions.** Over a reference with
`min_holes = max_holes` above 0 every determinant of \|0⟩ has the same
number of holes in RAS1, and each function E_pq E_rs\|0⟩ changes it by a
fixed amount: one down for each active label in RAS1 it creates into, one
up for each it annihilates from. A label whose count falls is struck. With
[x] = 1 for x in RAS1 and 0 elsewhere:

| Class | Struck where |
|---|---|
| Sr | [u] > [t] + [v] |
| Si | [t] + [u] > [v] |
| Sijr | [t] > 0 |
| Sij | [t] + [u] > 0 |
| Sir, both blocks | [t] > [u] |
| Sijrs, Srsi, Srs | nowhere |

A struck label is taken out of S, A and b before S is cut, and out of both
sides of every coupling. S and A have no element between a struck label
and a kept one, since F̂′ keeps the count, so the cut of the kept block is
its own and nothing else in a class changes. The refilling functions'
H0 − E0 is −21 to −12 hartree at the relaxed roots of
`experimental/ras/hexs`, minus the core hole's energy plus the function's
own.

Where `max_holes` is above `min_holes` a function has determinants on both
sides and striking labels is not the projection; `[caspt2]` refuses that
reference.

**A test's switch keeps them**, `Refilling::Keep` in `caspt2`'s `Inputs`,
with no config key: it is what OpenMolcas computes, so it is the only one
an outside program checks.

## The couplings

The classes couple through F̂'s off-diagonal blocks, one operator a pair,
each in both directions (`caspt2.tex`, "The couplings"):

| Fock block | Class pairs | RDMs read |
|---|---|---|
| f_it | Si–Sij, Sr–Sir | dm3 |
| f_it | Sir–Sijr, Srs–Srsi | dm2 |
| f_it | Srsi–Sijrs | dm1 |
| f_ta | Si–Sir, Sr–Srs | dm3 |
| f_ta | Sij–Sijr, Sir–Srsi | dm2 |
| f_ta | Sijr–Sijrs | dm1 |
| f_ia | Si–Sijr, Sr–Srsi | dm2 |
| f_ia | Sir–Sijrs | dm1 |

A pair's block is C^PQ = ⟨Ω_P† F̂_off Ω_Q⟩, reduced to the active RDMs
by the metric's rules; its order is half the active labels of the two
classes and the operator, never the 4-RDM. Each pair's RDM factor is
built once a state. The σ of a coupling maps class Q's amplitudes to
class P's covariant residual, U_Pᵀ C^PQ U_Q y_Q, the external index of
f contracted against the slab axis; ⟨y_P, σ(y_Q)⟩ = ⟨y_Q, σ(y_P)⟩.
f_ia vanishes at a converged CASSCF over its own Fock and couples a
CASCI's, a rotated state's or a seeded point's classes.

### The couplings through f_it

Of F̂_it only E_wl (w active, l core) maps a class into the one with a
core hole more; moved through the external generators as the metric's
moves are, each block is δ's over the tuples times f_lw times an active
factor G at the table's order (`caspt2.tex`, "The couplings through
f_it"; `fb_mrpt::caspt2::sigma_it`). U_Pᵀ G U_Q is built once a state.
Labels are the oracle's, γ dm1, Γ dm2 and D dm3, every ordered tuple its
own (Sijrs's its functions E_ri E_sj); a paired class's side wraps as
σ_± = Tᵀ σ T.

- **Sr–Sir**: C[(i,r,0,tu),(r′,xyz)] = −δ_rr′ Σ_w f_iw D[u,t,w,x,y,z];
  C[(i,r,1,tu),(r′,xyz)] = δ_rr′ Σ_w f_iw (2δ_tw Γ[u,x,y,z] −
  D[w,t,u,x,y,z] + δ_ut Γ[w,x,y,z]).
- **Si–Sij**: C[(ij,tu),(k,xyz)] = δ_ik Σ_w f_jw T[t,u,w,xyz] +
  δ_jk Σ_w f_iw T[u,t,w,xyz], T = 2δ_uw Q[t,x,y,z] − 2δ_tx Γ[w,u,y,z] +
  D[w,u,x,t,y,z] − δ_tw Q[u,x,y,z], Q[u,x,y,z] = 2δ_ux γ_yz − Γ[x,u,y,z].
- **Sir–Sijr**: C[(ijr,t),(k r′ κ xy)] = δ_rr′ Σ_w (δ_ik f_jw K_κ +
  δ_jk f_iw K′_κ)[t,w,x,y], K_0 = Γ[w,t,x,y] − 2δ_tw γ_xy,
  K_1 = Γ[x,t,w,y] − 2δ_tx γ_wy, K′_0 = −2K_0, K′_1 = K_0.
- **Srs–Srsi**: C[(rsi,t),(r′s′,xy)] = Σ_w f_iw (δ_rr′δ_ss′ K[t,w,x,y] +
  δ_rs′δ_sr′ K[t,w,y,x]), K = δ_tx γ_wy − Γ[w,x,t,y].
- **Srsi–Sijrs**: C[(ijrs),(r′s′k,x)] = −Σ_w γ_wx (δ_ik f_jw
  (2δ_rr′δ_ss′ − δ_rs′δ_sr′) + δ_jk f_iw (2δ_rs′δ_sr′ − δ_rr′δ_ss′)).

### The couplings through f_ta

Of F̂_ta only E_ya maps a class into the one with a virtual fewer, and
the reference holds no virtual electron, so E_ya Ω\|0⟩ = [E_ya, Ω]\|0⟩
takes the virtual label to an active one: each block is the lower
class's metric with one label through f_ta, C = S_P M, read at that
metric's order (`caspt2.tex`, "The couplings through f_ta";
`fb_mrpt::caspt2::sigma_ta`). Labels are the oracle's, every ordered
tuple its own; a paired class's side wraps as σ_± = Tᵀ σ T.

- **Si–Sir**, over Si's dm3:
  σ_Si[i,tuv] = Σ S_Si[tuv,t′u′v′] z[i,t′u′v′],
  z[i,t′u′v′] = Σ_r f_t′r x[i,r,0,u′v′] + Σ_r f_u′r x[i,r,1,t′v′];
  σ_Sir[i,r,0,uv] = Σ_y f_yr (S_Si x)[i,yuv],
  σ_Sir[i,r,1,tv] = Σ_y f_yr (S_Si x)[i,tyv].
- **Sr–Srs**, over Sr's dm3 and dm2: E_yc E_rt E_su\|0⟩ =
  δ_cr E_yt E_su\|0⟩ + δ_cs E_yu E_rt\|0⟩, and E_yt E_su = E_su E_yt −
  δ_uy E_st with E_st\|0⟩ = (1/N) Σ_v E_st E_vv\|0⟩, whose metric
  column summed is N Γ: z[s,uyt] += Σ_r f_yr x[r,s,t,u],
  z[r,tyu] += Σ_s f_ys x[r,s,t,u], g[s,t] = Σ_ru f_ur (x[r,s,t,u] +
  x[s,r,u,t]), σ_Sr[s,xyz] = (S_Sr z)[s,xyz] − Σ_t Γ[z,y,x,t] g[s,t].
- **Sij–Sijr**, over Sij's hdm2: E_yr E_ti E_rj\|0⟩ = E_ti E_yj\|0⟩, so
  z[i,j,t,y] = Σ_r f_yr x[i,j,r,t], and σ_Sij[ij] = S z[ij] + S P z[ji],
  Sij's whole per-tuple metric.
- **Sir–Srsi**, over Sir's dm2: E_yc E_ri E_st\|0⟩ = δ_cr E_yi E_st\|0⟩ +
  δ_cs E_ri E_yt\|0⟩, Sir's second function and its first as they stand:
  z[i,r,0,y,t] = Σ_s f_ys x[r,s,i,t], z[i,s,1,y,t] = Σ_r f_yr x[r,s,i,t],
  σ_Sir = S_Sir z.
- **Sijr–Sijrs**, over Sijr's hdm1: E_yc E_ri E_sj\|0⟩ = δ_cr E_yi E_sj\|0⟩ +
  δ_cs E_yj E_ri\|0⟩, the generators commuting: z[i,j,s,y] = Σ_r f_yr
  x[i,j,r,s], z[j,i,r,y] = Σ_s f_ys x[i,j,r,s], σ_Sijr[ij] = 2 S z[ij] −
  S z[ji], Sijr's whole per-tuple metric.

Neither of the last two needs a δ term, and coincident labels (r = s,
i = j) none: the commutator holds there.

### The couplings through f_ia

Each block is f_ia times an active factor (`caspt2.tex`, "The couplings
through f_ia"), over the oracle's labels:

| Pair | C^PQ |
|---|---|
| Sijr (i, j, r, x), Si (k, t, u, v) | (2 δ_ik f_jr − δ_jk f_ir)(2 δ_xt γ_uv − Γ_txuv) |
| Srsi (r, s, i, x), Sr (a, t, u, v) | (2 δ_sa f_ir − δ_ra f_is) Γ_xtuv |
| Sijrs (i, j, r, s), Sir (l, a, κ, t, u) | c_κ γ_tu (2 δ_sa δ_jl f_ir − δ_sa δ_il f_jr + 2 δ_ra δ_il f_js − δ_ra δ_jl f_is), c = (2, −1) |

The external factor is the larger class's metric pattern, 2 direct less
exchange, and Sir's second coupling −½ its first, as in its metric.

## The coupled solve

The first-order equation over every class's amplitudes at once,
(Λ + Σ + C) y = −Uᵀ b, Λ the classes' diagonals λ_k + Δ_t, Σ the shift
("The shifts"), C the couplings, in each class's orthonormal coordinates
(Sr's, Si's and Sir's per tuple, the paired classes' ±, a paired side of
each σ through T on the host), by **preconditioned conjugate gradients**
with (Λ + Σ)⁻¹ the preconditioner, from zero, so its first iterate is
the uncoupled amplitudes. A denominator may be negative, so p·Ap ≤ 0 is
no refusal; a zero or non-finite one is. It stops at a residual norm of
1e-8 in the orthonormal basis, a field of the layer's options and no
config key, and a solve that has not met it within its iteration cap
(the options', 200 by default) is a `Numerical` error. E_shift is the
Hylleraas value at the solution, 2 y·Uᵀb + y·(Λ + Σ + C) y, quadratic in
the residual, and E2 = E_shift − Σ_k σ(D_k) y_k² ("The shifts"). The
amplitudes, every class's y, are returned with its bases, its uncoupled
energy and its share of E_shift, and with what the operator is over
them: the unshifted D, the shift, Uᵀb and the metrics the f_ta
couplings read, so an adjoint's solve builds no class again. With C = 0 the
solve's first iterate is the uncoupled one and E2 the eight uncoupled
energies' sum.

**Poles, not signs**, as PC's ([`nevpt2.md`](nevpt2.md), "SC and PC"): a
denominator λ_k + Δ_t + shift may be negative; a class is refused only at
a pole, |λ_k + Δ_t + shift| at most 100 ε √d of its largest, or where an
uncoupled amplitude exceeds 1, judged at the shifted denominators, a
`Numerical` error naming the class and the state.

## The shifts

Each acts on the diagonal denominators D = λ_k + Δ_t, in the coupled
solve as Σ (`caspt2.tex`, "The shifts"):

| Key | Denominator | E2 reported |
|---|---|---|
| `shift` ε | D + ε | E_shift − ε ⟨Ψ1\|Ψ1⟩ |
| `imaginary_shift` ε | D + ε² / D | E_shift − ε² Σ y² / D |

E_shift = ⟨0\|H\|Ψ1⟩ at the shifted amplitudes, and the reported E2 is
the unshifted Hylleraas functional there, which removes the shift's
first-order effect. Both are written. Both nonzero at once is refused.
A shift of 0 is the unshifted run, bitwise.

## IPEA

With `ipea` ε ≠ 0 each class's A gains, in the non-orthogonal basis
before the solve, ½ ε s_P S_PP **on the diagonal of each ± block, S_±'s**
(`mkbb.F90` to `mkbh.F90`; Sir's two diagonal blocks, `mkbd.F90`): in the
raw functions, ½ ε s_P S_PQ between each function and its
like-external-swapped partner (and Srs's, Sij's and Sijrs's duplicates).
s_P is summed over Ω_P's active labels: **γ_tt for each
label it creates into, 2 − γ_tt for each it annihilates from**,
OpenMolcas's convention (`mkbe.F90`, `mkbg.F90`; `caspt2.tex`, "IPEA"). The active orbitals are
taken as given: nothing rotates them, to natural orbitals or to a
diagonal f_tu as OpenMolcas does first, so **an IPEA run is not
invariant to an active rotation**, and its references hold the orbitals
fixed. Sijrs has no active label.

**At ε ≠ 0 the cut is OpenMolcas's** (`sbdiag_ser.F90`), not PC's: each
± block of Sijr, Srsi, Srs and Sij over its distinct functions, and S of
Si, Sr and Sir, scaled to D^−½ S D^−½ by its diagonal, a function with
S_PP ≤ 1e-10 (`ThrsHN`) dropped, the scaled eigenvalues ≤ 1e-8
(`ThrsHS`) cut. The term is diagonal in a non-orthogonal basis, so it
is no multiple of S: a near-null direction σ of S carries about
½ ε s_P S_PP / σ, coupled to the kept range by about 1/√σ, and whether
the cut keeps it moves the energy at first order. At ε = 0 a mode's
share is bounded as its σ goes to zero but does not vanish with it: at
water's CAS(4,4) two of Sir's at 1e-8 of the largest carry 6e-6 hartree,
so a kept mode is real however small its σ, and a raised cut moves the
energy. Singly occupied actives make such directions at ε ≠ 0 (Sij's two
electrons into the open orbital), where PC's cut missed OpenMolcas by
3.4e-4 hartree at NH₂ and 2.3e-3 at ethylene's π¹π*¹ state. ε = 0 keeps PC's cut and every result there, so the energy
steps by about 1e-7 hartree between ε → 0 and ε = 0.

Over a RAS reference the convention is the same, s_P from the RAS root's
γ_tt in the RAS orbitals as given, and **OpenMolcas's RASPT2 IPEA energy
is it** at OpenMolcas's cut, in OpenMolcas's frame, the active orbitals
quasi-canonical within each subspace: on the stretched ammonia's
[1, 2, 1] at ε = 0.25, E2 is 1.8e-5 hartree off OpenMolcas's, IPEA 0's
own miss, the fit's (#6510). In the RASSCF's orbitals as given it is
6.2e-5 off, the frame's 4.4e-5 more.

## The state-specific result

`caspt2::state` is the body of `[caspt2]`: it reads the reference's
(h, B) in its orbitals and its CI vectors, and per root r builds:

1. **dm1, dm2 and dm3**, `trans_rdm3` of the root with itself.
2. **The root's Fock** f = F^I + F^A(γ_r), the core and the virtuals
   canonical over it, E0. F^I, the Fock at γ = 0, is built once for every
   root.
3. **The MO blocks** of B over the root's canonical orbitals, B rotated
   by the root's R and sliced.
4. **dm4f** over the root's f_tu.
5. **The classes** at the configured IPEA, **the coupled solve** at the
   configured shift, and the root's total, the reference's `energies[r]`
   plus E2.

The reference weight is 1 / (1 + ⟨Ψ1\|Ψ1⟩). A root's result is its own:
run beside the reference's other roots or alone, it is the same. A
root's error, a class's refusal among them, names the root.

## The multistate forms

Over a `[casscf]` or a `[rasscf]` of n ≥ 2 roots and weights w (`caspt2.tex`, "The
multistate forms"):

- **XMS.** The Fock of the average, D = Σ_I w_I γ_I, its canonical core
  and virtual shared by every state; its matrix F_IJ = ⟨I\|F̂\|J⟩ over the
  roots from their transition dm1, **over a RAS reference with f_tu
  whole**, before F̂′ is taken (OpenMolcas's order: `grpini.F90` builds
  ⟨I\|F\|J⟩ before `ORBCTL` zeroes the blocks); its eigenvectors U,
  **columns ascending by eigenvalue, each signed so its largest-magnitude
  component is positive**, the rotated states \|Ĩ⟩ = Σ_J \|J⟩ U_JI. Two
  eigenvalues within 100 ε n of F's largest are refused, `Numerical`
  naming the pair, never rotated arbitrarily. Each rotated state is
  solved in its own first-order space, H0 the average's Fock (F̂′ over a
  RAS reference) and E0_Ĩ = ⟨Ĩ\|F̂\|Ĩ⟩. A rotated state is a combination
  of the roots, so it is a vector of the RAS space. Over a core-excited
  reference F_IJ is the same over f and over F̂′: every root has the same
  number of core holes and f_{1s,t} changes it. A rotated state has that
  number too, so one set of struck labels serves every state and
  coupling.
- **H_eff** = ⟨Ĩ\|H\|J̃⟩ + ½ (⟨Ĩ\|H\|Ψ1_J̃⟩ + ⟨J̃\|H\|Ψ1_Ĩ⟩), the
  reference block Uᵀ R U, R = ⟨I\|H\|J⟩ over the input roots (diag(E)
  over CASSCF or CASCI roots), the off-diagonals from J̃'s amplitudes
  and the pair's transition right-hand sides (PC's transition entry over
  `trans_rdm3`), class by class, each ordered pair over the frame its
  ket was solved in, the diagonal the state's corrected E2. Its
  eigenvalues ascending are the energies; its eigenvectors, signed as
  U's, are reported over the rotated and over the original roots.
- **XDW.** On the rotated states, ω_IJ = exp(−ζ (H_ĨĨ − H_J̃J̃)²) /
  Σ_K exp(−ζ (H_ĨĨ − H_K̃K̃)²), H_ĨĨ = ⟨Ĩ\|H\|Ĩ⟩ the diagonal of Uᵀ R U,
  each row summing to 1. Each state's density D_I = Σ_J ω_IJ γ_J̃, its
  own Fock, canonical core and virtual and E0 = ⟨Ĩ\|F̂_I\|Ĩ⟩, its own
  solve there, and H_eff as XMS's, C not symmetric and symmetrized. At
  ζ = 0 every D_I is the equal-weight average, XMS's own when the
  reference's weights are equal and only then. A core or virtual
  rotation leaves a CAS or RAS state unchanged, so C_IJ is evaluated in J̃'s
  orbitals, its ket's: one call per ordered pair, which XMS makes over
  its one frame.
- **RMS** is XDW at ζ = ∞: ω the identity, each rotated state's Fock from its own
  density. It reads no ζ.

XDW and RMS over a RAS reference take XMS's U (so F_IJ with f_tu whole)
and each rotated state's own F̂′ for its H0; that order is OpenMolcas's
for XMS and untested against it for the other two.

**Fixed and dynamic weights are one path**: the reference's weights
reach the step only through the converged state average
([`casscf.md`](casscf.md), "Dynamic weights";
[`rasscf.md`](rasscf.md), "Dynamic weights").

## The four references

`[caspt2]` reads whichever of `[casscf]`, `[casci]`, `[rasscf]` and
`[rasci]` the config has, and the same things of each: C, the CI
vectors, the string sets, each root's energy and the (n_core, n_act)
split; the weights from `[casscf]` and `[rasscf]` alone; and of a RAS
reference its `ras`, `min_holes`, `max_holes` and `max_electrons`
([`rasscf.md`](rasscf.md), "Config"), its CI vectors in block order.
More than one, or none, is refused when the config is read. A `[casci]`
or a `[rasci]` is non-stationary, so f_ia couples its classes; a
multi-root `[casci]` or `[rasci]` takes equal weights for the multistate
forms. **The precision follows the reference's CI**, as NEVPT2's
([`nevpt2.md`](nevpt2.md), "The two references").

Over a RAS reference the eight classes are the same and are built on the
RAS root: every class function carries a core hole or a virtual
electron, so it is orthogonal to the whole CAS sector, and S, A, b and
the couplings are products of generators in \|0⟩, exact from RDMs taken
over the extended space. **The internal space is omitted**: the
determinants of the CAS sector outside the RAS space, which a RAS root's
H\|0⟩ and E_tu\|0⟩ reach, have no function, as in OpenMolcas. The
reference is a RAS root whatever its limits; at limits that do not bind
it is the CAS root and the energy CASPT2's.

A `[rasci]` or a `[rasscf]` with `min_holes` above 0 is a reference like
any other: a root is a vector of the CAS sector with zeros, and S, A, b
and the couplings are exact at the extended space. **It should be a
`[rasscf]`'s root, not a `[rasci]`'s at the ground state's orbitals.**
There the orbitals are not relaxed for the hole and the valence part of
H0 has small and negative denominators: water's four roots have ⟨Ψ1\|Ψ1⟩
of 1.3 to 74 and energies that mean nothing. The reference weight a run
prints shows it; nothing refuses it.

## Frozen core

`frozen_core` leaves the lowest n_f canonical core orbitals
uncorrelated, by NEVPT2's rules ([`nevpt2.md`](nevpt2.md), "Frozen
core"): they stay in F^I, f and E0, leave the six classes with a core
index, and leave Sr's and Srs's functions unchanged, though not their
coupled shares, which the couplings to the core classes move. `true` is the chemical core;
a count past the reference's core is refused naming
`[caspt2] frozen_core`.

## Open shells

Every root has the molecule's spin, N_α − N_β = 2S, and every statement
here holds over spin-summed RDMs at the reference's parity: the classes,
couplings and solve are spin-free, and F is the spin-averaged Fock of the
spin-summed γ. **Nothing from the orbitals on changes**, as NEVPT2's
([`nevpt2.md`](nevpt2.md), "Open shells"): the string sets are the
reference's (N_α, N_β), and S is theirs, |N_α − N_β| / 2. Each root's
⟨S²⟩ = N − N²/4 − ½ (Σ_pq ⟨E_pq E_qp⟩ − n N), from its dm2 over the n
active orbitals and N electrons; a root more than 1e-6 off S(S+1), the
CI solver's own slack, is `Unsupported` naming the root and its ⟨S²⟩.
The open-shell references, a doublet and a triplet state-specific and a
two-root XMS doublet, are the only check of the path (#4704, #4718,
#4722).

## Where it runs and what it holds

B's transform into the reference's orbitals, the step's one call of
the SCF manager, spans its GPUs; everything else runs on gpu0
([`programming_model.md`](programming_model.md), "The EriManager"):
F^I and each root's f by `fock` from that B, and the MO blocks by B's
rotation to the root's canonical orbitals and a permute. Everything
O(N³) is batched ([`memory.md`](memory.md), "Batched only") but B over
every orbital, which the body reads whole: the right-hand sides walked
over the slabs a width at a time. Held on gpu0, each a function of
(n_aux, n_core, n_act, n_virt, `nroots`) declared in `mem_budget`'s
layout ([`memory.md`](memory.md), "Step scratch"):

| Held | Size |
|---|---|
| (h, B) in the orbitals, and B's host end | n_mo², n_mo² n_aux; pinned n_mo² n_aux |
| B rotated, and the work its rotation takes | n_mo² n_aux each |
| The MO blocks | n_aux (n_act² + n_core n_act + n_virt n_act + 2 n_core n_virt) |
| dm1, dm2, dm2f; dm3f; dm3, dm4f | n_act²; n_act⁴; n_act⁶ each |
| `rdm3`'s and dm4f's scratch | `fb-ci`'s, one tile cap |
| Each class's S, A, U, λ | d² a block, d at most n_act³; Sir 2 n_act² |
| The couplings' RDM factors | at most n_act⁶ a pair, one at a time |
| The amplitudes | m = Σ over classes of tuples × kept modes, about c² v² for Sijrs |
| PCG's vectors | 7 m: x, r, z, p, A p, Λ + Σ and its inverse; the paired classes' per-tuple y and σ, twice their tuples × d |
| Multistate | each rotated state's amplitudes while H_eff is built, n m |

A run whose amplitudes and solver vectors do not fit is refused by the
budget with the bytes it needs, before anything is allocated.

## Config

`[caspt2]` follows a `[casscf]`, a `[casci]`, a `[rasscf]` or a
`[rasci]`:

| Key | Default | Meaning |
|---|---|---|
| `multistate` | `"none"` | `"none"`, state-specific; `"xms"`, `"xdw"` or `"rms"` ("The multistate forms") |
| `zeta` | `50.0` | XDW's exponent ζ, read with `"xdw"` alone |
| `shift` | `0.0` | The real shift ("The shifts") |
| `imaginary_shift` | `0.0` | The imaginary shift |
| `ipea` | `0.0` | The IPEA shift ("IPEA") |
| `frozen_core` | `false` | As `[mp2] frozen_core` ([`mp2.md`](mp2.md), "Config") |

Setup refuses, before anything is allocated: `[eri] mode =
"conventional"`; more than one reference or none; `[casci] load = true`
or `[rasci] load = true`, whose files hold no CI vectors; an unknown `multistate`;
a multistate form over one root; `zeta` given with `"none"`, `"xms"` or
`"rms"`, or negative or not finite; `shift` and `imaginary_shift` both
nonzero; a negative shift, imaginary shift or IPEA; a `frozen_core` past
the core; and an unknown key, each naming its key. A multistate form
beside a state-averaged `[rasscf]`, fixed or dynamic, or a multi-root
`[rasci]` runs over its RAS roots as over a CAS reference's.
Setup also refuses a RAS reference whose `min_holes` is above 0 and below
its `max_holes`, `Unsupported` naming both keys ("The classes").
With `multistate` the step's body is `fb_mrpt::caspt2::multistate`'s,
the state-specific stages once a rotated state.

## What a run writes

`caspt2.json` ([`step_files.md`](step_files.md)): `frozen_core` as a
count, the shifts and IPEA, and per root E0, its eight class
contributions in PySCF's order (Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij,
Sir), E_shift, E2, the total, the reference weight, the solve's iteration
count and residual, and the smallest denominator. With `multistate`, U,
each rotated state's entries, ω (XDW, RMS), H_eff by rows, its
eigenvalues and its eigenvectors over the rotated and the original
roots. A load reads it back. The step's scopes are `transform` and
`integrals`, then per state `root` over `rdms` (dm1 to dm3, then dm4f),
`fock`, `mo blocks` and `solve` (the classes and the coupled solve), and
with `multistate` `rotation` before the states and `couplings` in each
([`measured/caspt2.md`](measured/caspt2.md) has their times).

## What a gradient will read

The gradient and the coupling are designed in
[`caspt2_gradient.md`](caspt2_gradient.md), whose "Steps" says what is
built. What they read of the energy:

- **The energy is a function of (h, B, c)**: every input from the
  one-electron integrals, B and the CI vector, with no hidden state.
- **Each intermediate is callable on its own**: the Fock blocks, dm4f,
  a class's S, A and b, each coupling's σ.
- **The amplitudes are returned**, every class's y and U.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). **The oracle** is
`tools/emit/caspt2_reference.py`: the first-order space built explicitly
in the determinant basis over the tree's basis JSON and DF integrals, its
goldens and their layouts `mcscf/gpu/tests/data/README.md`'s "`caspt2/`". The
functional is defined at any CI vector and orbitals, so a layer check
runs at seeded random inputs unless its row says otherwise. Over a RAS
reference it is `tools/emit/raspt2_reference.py`, the same space at the
RAS root over F̂′ with the internal space omitted, its goldens
`caspt2/raspt2/` in that README.

| What | Against | Bar | Why |
|---|---|---|---|
| Fock blocks, E0 | the oracle | 1e-10 | the DF contraction's rounding |
| The canonical core and virtual | diagonal; E0 unmoved | 1e-12 | one eigensolve |
| dm4f | the host's explicit operator product; N dm3 at f = 1; one tile | 1e-12 relative | the tiles' gemm rounding |
| Each class's S and A | the oracle | 1e-10 | the same sums |
| Each uncoupled class energy, shifted and IPEA too | the oracle | 1e-9 hartree | the cut's kept range, one floor in both |
| A batch width against the widest | itself | 1e-12 hartree | the finish reassociates |
| Each coupling's σ | the oracle's dense block on the same amplitudes | 1e-10 relative | one contraction |
| ⟨a, σ(b)⟩ = ⟨b, σ(a)⟩ | itself | 1e-12 relative | the symmetry of H0 |
| The coupled total, shifted or not | the oracle, residual 1e-10 | 1e-8 hartree | quadratic in the residual over the kept range's conditioning |
| Couplings zeroed | the uncoupled sum | 1e-12 hartree | one iterate |
| A state-specific run from committed inputs, frozen or not | the goldens | 1e-8 hartree | as the coupled total |
| XMS U, F_IJ; H_eff and its eigenvalues | the oracle | 1e-10; 1e-8 hartree | one eigensolve; the coupled solve |
| XMS eigenvalues under a rotation of the input roots | unrotated | 1e-8 hartree | the coupled solve |
| One root through the multistate path | its state-specific total | 1e-12 hartree | one sum more |
| XDW at ζ = 0 at equal weights | XMS | 1e-10 hartree | the same Fock |
| XDW's ω, each state's Fock | the oracle | 1e-8 | the coupled solve's H_ĨĨ |
| Open shells | the open-shell goldens | 1e-8 hartree | as closed shells |
| A step from a config | the crate's own result | 1e-10 hartree | the wrapper adds nothing |
| OpenMolcas's E2 and multistate correlation energies, IPEA 0.25 included | `tests/data/caspt2_outside/` | 2e-4 hartree | the fitting error of the correlation energy, conventional against DF: DF-MP2's at the same molecules under 1e-4, or a larger aux set |
| dm1 to dm3, dm2f, dm3f and dm4f with F̂′ of a RAS vector, block order | the host's explicit operator product over the whole CAS sector | 1e-12 relative | the extended space at +1 is exact for them; the tiles' gemm rounding |
| F̂′'s blocks, E0 over a RAS reference | the RAS goldens | 1e-10 | the DF contraction's rounding |
| Each class's S and A, each coupling's σ, at a RAS reference | the RAS goldens | 1e-10; 1e-10 relative | as at a CAS one; A and the couplings have no host check from RDMs, so the goldens' determinant blocks are their only one |
| The coupled total over a RAS reference, shifted or not, IPEA, open shells, the random vector and the RASCI | the RAS goldens | 1e-8 hartree | as the coupled total |
| A RAS reference at limits that do not bind | the CASPT2 total over the same CAS root | 1e-10 hartree | the same space |
| XMS, XDW and RMS over a state-averaged RASSCF, F_IJ with f_tu whole, H0 F̂′ | the RAS goldens' multistate case | 1e-10; 1e-8 hartree | as XMS |
| OpenMolcas's RASPT2 E2, IPEA 0.25 included, and XMS correlation energies at IPEA 0 | `tests/data/caspt2_outside/`, its RAS rows | 2e-4 hartree | as the CAS rows: DF-MP2's error under 1e-4; IPEA in OpenMolcas's frame ("IPEA") |
| Each class's S, A and b over a core-excited root, the struck labels' rows zero | the HEXS goldens (`caspt2/hexs/`) | 1e-10 | as at a RAS one |
| Each coupling's σ there | the HEXS goldens | 1e-10 relative | one contraction |
| The coupled total of each root of the averages and of the state-specific minima, at every shift | the HEXS goldens | 1e-8 hartree; at IPEA 0.25 too, whose least denominator at water's `_ss` is 0.79 with the functions projected and 0.0025 with them kept | as the coupled total; ammonia's third averaged root unshifted is refused ("The coupled solve"), its Sr amplitude 1.44 at −0.0013 hartree. Ammonia's ground partner at IPEA 0.25 is held to E0 alone: its active 1s is all but full, Sij keeps scaled modes at 2e-8 over S_PP near 1e-7, and S's rounding from the density matrices (9e-15) moves it by 1.7e-6 |
| XMS over the four roots | the HEXS goldens' XMS cases | U and F_IJ 1e-10; H_eff 1e-8 hartree | as XMS |
| The refilling functions kept and, uncoupled, alone | E2(keep) − E2(project), class by class | 1e-12 hartree | the two sides share no element of S or A |
| OpenMolcas's RASPT2 E2 at IPEA 0 over ammonia's four averaged roots, the functions kept, unshifted but for the refused third and at the imaginary shift of 0.2 | `tests/data/caspt2_outside/`, its HEXS rows | 2e-4 hartree | as the CAS rows; the variant apart, `"project"` is 6e-4 to 1.4e-3 from it. Water's average there is the symmetric saddle and is not compared |

**OpenMolcas's one element that is not this page's.** Its H0 between VJTU
and VJAI (Si and Sijr, through f_ia) is √2 times the operators'
(`caspt2/sgm.F90`: 1 and √2 where the mirror pair, Sr and Srsi, has √½ and
1). It is zero where f_ia is, at a state-specific minimum and in XMS over
an average's own stationary point (`"keep"` is its XMS within 1.1e-8), and
up to 7.2e-5 hartree over one root's Fock at averaged orbitals, inside the
bar above. A comparison at a tighter bar has to put it in.

## Out of scope

The gradient and the coupling, [`caspt2_gradient.md`](caspt2_gradient.md)'s;
the Hessian and the cubic; the conventional ERI; multi-GPU and streamed
amplitudes; the original MS-CASPT2 and the g1 to g3 open-shell
corrections; a rotation of the active orbitals to natural orbitals under
IPEA; spin-orbit coupling; a mixed-spin effective Hamiltonian. Over a
RAS reference: the internal space (the CAS-sector determinants outside
the RAS space, "The four references"); f_tu whole between subspaces;
GAS. Over a core-excited reference: `min_holes` below `max_holes`; the
core-refilling part of the internal space, which is omitted with the
rest.
