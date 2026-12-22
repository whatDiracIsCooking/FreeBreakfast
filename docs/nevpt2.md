# Rust rebuild: the NEVPT2 energy

This page is the design of record for `[nevpt2]`: the strongly (SC) and
partially (PC) contracted NEVPT2 correlation energy of every root of a
`[casscf]` or a `[casci]` reference, state-specific, and with
`quasi_degenerate` the SC- or PC-QD-NEVPT2 effective Hamiltonian of a
state average's roots together, each over the density fitting of the
SCF's `EriManager`. It is written before most of its code, as
[`casscf.md`](casscf.md) was, from `cpp-final:src/nevpt2/density_fitting`,
`cpp-final:src/nevpt2/rdm`, `cpp-final:src/nevpt2/energy` and
`cpp-final:src/pipeline/nevpt2`, whose READMEs are the spec for the
conventions, layouts and guards this page does not restate, with the
milestone's decisions in place of the C++ tree's.
`docs/nevpt2/nevpt2.tex` is the derivation: "The zeroth-order Hamiltonian
and the classes", "The SC energy", "The PC energy" and "QD-NEVPT2" there
are the equations this page names. The page keeps what spans the pieces:
the decisions, the module and its edges, the conventions, the classes,
SC against PC, the state-specific and the quasi-degenerate results, the
references, what runs where, the config, what the derivative milestones
read, the bars and the issue that builds each piece. Each piece's own spec
is its rustdoc page ([`design.md`](design.md), "Where a design lives").
Each rule it states has a row in [`rules/nevpt2.md`](rules/nevpt2.md), "The NEVPT2
energy", naming its check.

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | A module of `fb-mcscf`, `fb_mcscf::nevpt2` (`mcscf/gpu/src/nevpt2/`), safe Rust: it launches no kernel of its own. The 3-RDM kernels are `fb-ci`'s (`fb_ci::rdm`); the permute, the pairwise contraction and the denominator divide are `fb-recipes`' (`fb_recipes::einsum`, `fb_recipes::divide_t1`) | The same link footprint, `unsafe` status and dependents as the CASSCF's orbital side it reads (its Fock, its canonicalization), so no crate boundary has a reason ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused when the config is read | Every correlated method uses the ERI of the preceding SCF ([`mp2.md`](mp2.md), "The energy"); the C++ tree's integral-direct driver was never written |
| Where it runs | gpu0, the manager's J/K passes and orbital-block transforms aside; one GPU's walk, not split | The walks are per state over slabs of blocks of B that fit one card at the sizes this milestone runs; a split over GPUs is a later milestone ("Where it runs and what it holds") |
| Which contraction | `contraction = "pc"`, the default, or `"sc"`: one per run | PC minimizes the same Hylleraas functional over a span that holds SC's function, so no class of it lies above SC's; one functional a run is what a derivative differentiates, and the C++ tree's both-at-once saved only PC's energy stage over shared inputs |
| Which reference | `[casscf]` or `[casci]`, whichever the config has; both, or neither, refused when the config is read | A CASCI's orbitals leave couplings that the `h1e_v_*` blocks carry, as PySCF's NEVPT2 over a CASCI does; nothing below assumes optimized orbitals |
| Quasi-degenerate | `quasi_degenerate = false` by default; `true` needs a `[casscf]` of two or more roots | QD's roots share orbitals canonical over the state-averaged Fock, which a CASCI does not have and one root makes the state-specific result |
| Weights | `[casscf]`'s, fixed or dynamic, read through its converged state average alone | The QD effective Hamiltonian's orbitals are the CASSCF's own; no key here names a weight |
| Frozen core | `frozen_core`, spelled as `[mp2]`'s ([`mp2.md`](mp2.md), "Config"), `false` (0) by default | One spelling for every correlated method ([`ccsd.md`](ccsd.md), "The decisions"); all-electron by default, as PySCF's `mrpt.NEVPT`, block2's and the C++ step's are, and every reference with it |
| Spin | Every root has the molecule's spin, closed or open shell; the RDMs are spin-summed | The class formulas are spin-free over spin-summed RDMs, and `fb_ci::rdm`'s 3-RDMs take any N_α and N_β; a mixed-spin effective Hamiltonian is out of scope |
| What is ported | The forward energy alone: no reverse pass, tangent or Hessian-vector product | The derivative milestones build those, over the shapes this one keeps ("What the derivative milestones read") |
| Layouts | Row-major, the last index fastest, everywhere: B's blocks, the slabs, h2e, the RDMs and every intermediate | The tree's tensor convention (`fb_recipes::einsum::Block`'s), and the layout `EriManager::transform` leaves B in, so nothing is reordered on the way up; the C++ integrals were column-major |
| The einsums | Each `make_*` intermediate and class table keeps the C++ subscript string, lowered privately onto `fb_recipes::einsum::contract` | A line is checked against the C++, and the C++ against the NumPy reference, by reading the two side by side; NEVPT2 is the lowering's one consumer, so it stays in the module until a second needs it |

## The module and its edges

`fb_mcscf::nevpt2` knows nothing of a step and allocates nothing: every
buffer it writes and every scratch it carves is its caller's, sized by its
own functions from the counts alone, so a step's `mem_budget` sizes them
before any block exists. Its modules:

- **`integrals`** (#3274): the five MO blocks of B, the active h2e and the
  ten external slabs, each slab over a batch of its batch axis.
- **`intermediates`** (#3277, #3278): the classes' RDM-only blocks, each
  one `Intermediate` callable on its own, and the einsum lowering.
- **`sc`** (#3277, #3278): a state's `EnergyInputs` and the eight SC
  classes, each walked over its slabs and finished on the host.
- **`pc`** (#3279, #3280): the eight PC classes over the same
  intermediates, each class's metric solved once.
- **`qd`** (#3281, #3282): the SC and PC effective Hamiltonians' couplings
  over pairs of states sharing orbitals.
- **`state`** (#3283): the state-specific result of every root of a
  reference, the body of `[nevpt2]`, its scratch laid out by its
  caller's `mem_budget`.

What it reads of other crates:

- **`fb-ci`'s `rdm`**: `rdm12` for each root's γ and Γ, `rdm3` (#3273) for
  one vector's dm3, f3ca and f3ac, and `trans_rdm3` (#3276) for a pair's
  transition dm1, dm2 and dm3. `fb-ci` takes plain arrays, (tu|vw) among
  them, and stays clear of `fb-integrals`, `fb-basis` and `fb-io`
  ([`casscf.md`](casscf.md), "The two crates").
- **`fb-recipes`' `einsum`** (#3270): `permute`, `contract` and `Block`,
  hoisted from `fb-cc`, which keeps no copy; and `divide_t1`, Sijrs's
  division.
- **`fb-integrals`' `EriManager`**: `transform`, the MO blocks' source,
  and the J/K pass of F^I.
- **`fb-mcscf`'s own** Fock (`fock`) and the core and virtual
  canonicalization over a given Fock (#3289).

`fb-steps` holds `[nevpt2]` (#3283, #3284), over the reference's output
through #3289's accessors.

## Conventions and layouts

**The orbital order** is the CASSCF's ([`casscf.md`](casscf.md),
"Orbitals, pairs and conventions"): core [0, n_core), active, virtual.
**A frozen core is a column range**: the blocks are built over the
orbitals from the first unfrozen one on, and `Counts::core` counts the
correlated core alone ("Frozen core").

**B's blocks** are `B_aa`, `B_ca`, `B_va`, `B_cv` and `B_vc` (`B_cv` with
its pair swapped), each `[x][y][Q]`, element (Q, x, y) at
`Q + n_aux (y + n_y x)`: the aux index fastest, so a run of x is one
contiguous run of rows. (pq|rs) = Σ_Q B_Q,pq B_Q,rs, the metric folded
into B. **There is no (Q|vv) block**: no class has two virtuals in one
charge distribution, which is what keeps the fitted variant cheap.

**A slab** is its block's physicist tensor, row-major, its batch axis the
batch's length:

| Block | Physicist slab | X | Y | Batch axis |
|---|---|---|---|---|
| Sr | `[r,a,b,c] = (rb\|ac)` | B_va | B_aa | 0 |
| Si | `[t,u,i,v] = (it\|uv)` | B_ca | B_aa | 2 |
| Sijrs | `[i,a,j,b] = (ia\|jb)` | B_cv | B_cv | 0 |
| Sijr | `[r,p,j,i] = (rj\|ip)` | B_vc | B_ca | 0 |
| Srsi | `[x,y,i,t] = (xi\|yt)` | B_vc | B_va | 0 |
| SrsiT | `[y,x,i,t] = (xt\|yi)` | B_va | B_vc | 1 |
| Srs | `[r,s,t,u] = (rt\|su)` | B_va | B_va | 0 |
| Sij | `[t,u,i,j] = (it\|ju)` | B_ca | B_ca | 2 |
| Sir1 | `[r,t,i,u] = (ri\|tu)` | B_vc | B_aa | 0 |
| Sir2 | `[r,u,t,i] = (rt\|iu)` | B_va | B_ca | 0 |

i, j core; a, b, c, p, t, u, v active, but Sijrs's a and b, which are
virtual; r, s, x, y virtual. The batch is
always over the first orbital of X's pair. A slab is one gemm, C = X_b Yᵀ
over the aux index, then one `fb_recipes::einsum::permute` into the slab
from the caller's scratch; Sijrs's gemm writes its slab. h2e[t,u,v,w] =
(tv|uw) is the same build over B_aa × B_aa, `n_act⁴`, the same array
read column-major. The C++ README's slab table, with the C layout and
the axes, is `fb_mcscf::nevpt2::integrals`' rustdoc's.

**The RDMs** are PySCF's, row-major, over the active orbitals: dm1 = γ,
dm2 = ⟨E_pq E_rs⟩ = Γ_pqrs + δ_qr γ_ps (`make_dm123`'s, from `rdm12`'s Γ,
which is `make_rdm12`'s), dm3 `make_dm123`'s raw dm3, and f3ca and f3ac
`_contract4pdm`'s `'NEVPTkern_cedf_aedf'` and `'NEVPTkern_aedf_ecdf'`, the
4-RDM contracted with (tu|vw) as it is built and never held. Each is
`n_act⁶` but dm1 and dm2. (tu|vw) is `n_act⁴` row-major chemists',
`fb_ci::sigma`'s layout. A transition RDM is unsymmetrized,
dm1[p, q] = ⟨I|E_pq|J⟩, dm2 and dm3 in `make_dm123(I, J)`'s order.

**The one-electron blocks**: h1e is F^I's active block (PySCF's
`h1eff[a, a]`), `h1e_v_sr` (v × a, with Σ_b (vb|ba) subtracted, PySCF's
`einsum('mbbn->mn', h2e_v)`), `h1e_v_si` (a × c) and `h1e_v_sir` (v × c),
each row-major, from F^I in the state's orbitals. The orbital energies
`e_core` and `e_virt` are host slices.

## The classes

NEVPT2 splits Dyall's perturbation into eight classes by how many
electrons the active space gains and from which external orbitals
(`nevpt2.tex`, "The zeroth-order Hamiltonian and the classes"), PySCF's
names throughout:

| Class | Space | External tuple | Δ | Slabs | Reads |
|---|---|---|---|---|---|
| Sr | S(−1)′ | r | ε_r | Sr | dm1 to dm3, f3ca, f3ac; `h1e_v_sr` |
| Si | S(+1)′ | i | −ε_i | Si | dm1 to dm3, f3ca, f3ac; `h1e_v_si` |
| Sijrs | S(0) | (i, j, r, s) | ε_r + ε_s − ε_i − ε_j | Sijrs | no RDM |
| Sijr | S(+1) | (i, j, r) | ε_r − ε_i − ε_j | Sijr | dm1, dm2 |
| Srsi | S(−1) | (r, s, i) | ε_r + ε_s − ε_i | Srsi, SrsiT | dm1, dm2 |
| Srs | S(−2) | (r, s) | ε_r + ε_s | Srs | dm1 to dm3 |
| Sij | S(+2) | (i, j) | −ε_i − ε_j | Sij | dm1 to dm3 |
| Sir | S(0)′ | (i, r) | ε_r − ε_i | Sir1, Sir2 | dm1 to dm3; `h1e_v_sir` |

Each class builds its RDM-only intermediates once (`make`: hdm1, a3, k27,
rm2, rm3, a7, hdm2, hdm3, a9, …, and Sr's a16, a17, a19, Si's a22, a23,
a25, Sir's a12, a13), then walks its batch axis a width at a time: each
step builds its slab and contracts it against them into its tables, one
value a perturber, read back and finished on the host. The finish is
elementwise, so splitting it by slab only reassociates the sums. Srsi
fills its whole (v, v, c) tables first, since its symmetrization pairs
(r, s) with (s, r) across slabs. The `n_act⁶` intermediates held at once
are at most two.

**The width** is the caller's, 0 the whole extent, or the widest its
scratch holds, fitted by `fb_core_gpu::budget::widest`
([`memory.md`](memory.md), "Adaptive widths") to the class's bytes at a
width, read off its layout; a class none of whose widths fits, not one
row of its batch axis, is refused.

## SC and PC

**SC.** Each external tuple t has one perturber, its norm N_t and Dyall
element H_t quadratic forms of a slab row over the class's metric and
Dyall block, and the finish is PySCF's `_norm_to_energy`:

```text
E_t = −N_t / (Δ_t + H_t / N_t)       over the perturbers with |N_t| > 1e-14
c_t = −1 / (Δ_t + H_t / N_t)         0 where the guard drops t
```

Sijrs reads no RDM and has no guard: its slab permuted to `[j, i, a, b]`,
θ = 2 g_iajb − g_ibja by two permutes, its norm a dot, θ divided by
`divide_t1` over the occupied ε_j and a "virtual" ε_a + ε_b − ε_i a tuple,
and its energy a second dot. **A one-function class**, Srs at two active
electrons or Sij at two active holes (told by tr dm1), spans one function
a perturber, so H_t = η N_t, and it keeps every perturber at
c_t = −1 / (Δ_t + η), η = ⟨X, Y⟩ / ⟨Y, Y⟩ from its Dyall block X and its
metric Y (`nevpt2.tex`, "The SC energy"), the guard only where
⟨Y, Y⟩ ≤ 1e-14: PySCF's guard would drop a perturber whose amplitude
passes through zero, where its QD couplings are linear in it.

**PC is SC without the final contraction** (`nevpt2.tex`, "The PC
energy"). Each SC class takes two quadratic forms of a slab row x_t over
the same two matrices, N_t = x_tᵀ S x_t and H_t = x_tᵀ K x_t, and
contracts them into one function; PC keeps the span:

```text
E_t = −c b_tᵀ (K + Δ_t S)⁺ b_t        b_t = S x_t + S₁ h1_t
```

S and K are the same for every tuple, so each class is **solved once**:
S and K symmetrized, S = V σ Vᵀ, the cut, X = V_kept σ_kept^−½,
K′ = Xᵀ K X = W λ Wᵀ, U = X W, T = S U and t1 = S₁ᵀ U. Each slab is then
one einsum into that eigenbasis, y_t = Tᵀ x_t + t1ᵀ h1_t, finished on the
host as E_t = −c Σ_k y_tk² / (λ_k + Δ_t). Every S and K is a `make_*` SC
has; none is added, and SC's one-body a17, a19, a23 and a25 are not read:
the one-body part enters through S₁ h1_t alone. Sijrs is SC's.

| Class | Basis, d | S | K | S₁ | c |
|---|---|---|---|---|---|
| Sr | (p, q, r), n_act³ | dm3 | a16 | dm2 | 1 |
| Si | (p, q, r), n_act³ | dm3_h | a22 | dm2_h | 1 |
| Sijr | p, n_act | hdm1 | a3 | | 2 direct − exchange |
| Srsi | p, n_act | dm1 | k27 | | 2 direct − exchange |
| Srs | (p, q), n_act² | rm2 | a7 | | ½ |
| Sij | (p, q), n_act² | hdm2 | a9 | | ½ |
| Sir | (p, q) ⊕ (p, q), 2 n_act² | the two spin couplings' blocks | of a12, a13 | [2 dm1; −dm1] | 1 |

**The cut** drops S's modes at or below **max(1e-13, 100 ε √d, `pc_floor`)**
of its largest eigenvalue, ε = 2.2e-16 and d the class's basis size: 100
ε √d sits at least 13 times above the largest mode round-off decides, and
the modes above it are real and run continuously through the cut on the
C++ tree's hard cases, carrying no energy, so there is **no gap test**.
`pc_floor` is 0 here, with no key: a raised floor is the Hessian's
(the conditioning floor of `cpp-final:src/nevpt2/energy`'s README).

**Poles, not signs.** For an excited root a perturber may lie below it,
so λ + Δ may be negative, and −y² / (λ + Δ) is as well defined there; a
class is refused only at a pole. A class is a **`Numerical` error naming
it** when S has no positive eigenvalue, or a ket meets an **intruder**, a
mode whose amplitude |y_tk / (λ_k + Δ_t)| exceeds 1, or a **denominator
at round-off**, |λ + Δ| at most 100 ε √d of the class's largest. Never a
panic, and never a total without the class: **a PC refusal is the step's
error**, since a run asks for one contraction and there is no other to
stand in for it.

## The state-specific result

Per root r of the reference, `[nevpt2]` builds what the layer reads:

1. **γ_r and Γ_r** of the root's own CI vector, `rdm12` at weight 1.
2. **The root's Fock**, F = F^I + F^A(γ_r) (`fock`), and the core and the
   virtuals canonicalized over it (#3289): R block-diagonal, the active
   block the identity, C_r = C R, e_core and e_virt F's eigenvalues.
   **The active orbitals are not rotated**: SC and PC are invariant to an
   active rotation (each internal index of S and K carries one U, a
   congruence of the pencil (K, S)), which the references check to 1e-10.
   F^I reads no RDM and is the same for every root; its J/K pass is
   taken once.
3. **The one-electron blocks** from Rᵀ F^I R, as above.
4. **The MO blocks** of B over C_r, and h2e from them.
5. **dm2** in the ⟨E_pq E_rs⟩ convention, and **dm3, f3ca and f3ac** by
   `rdm3` over (tu|vw).
6. **The contraction's classes**, and root r's total energy, the
   reference's `energies[r]` plus the correlation energy, the eight
   classes' sum.

## QD-NEVPT2

With `quasi_degenerate = true` the result is the second-order effective
Hamiltonian of the reference's n roots together (`nevpt2.tex`,
"QD-NEVPT2"), SC's or PC's by `contraction`:

1. **The orbitals are the CASSCF's own**, canonical over the
   **state-averaged** Fock at its weights ([`casscf.md`](casscf.md),
   "What a run writes"), its eigenvalues e_core and e_virt: one set every
   root shares, so F^I, h1e, the `h1e_v_*` blocks, the MO blocks and h2e
   are built once, with R = 1.
2. **Each root's own RDMs**, dm1, dm2, dm3, f3ca and f3ac, for the
   diagonal.
3. **The diagonal once**: the couplings with every root's own entry and
   no off-diagonal, which walks each root's classes once (PC: solves each
   root's metrics once) and hands back each root's first-order function,
   the kets: SC's amplitudes c_t, PC's U_J and its g. **Then per
   unordered pair I < J**: the transition dm1, dm2 and dm3 of (I, J) by
   `trans_rdm3`, and of (J, I) as (I, J)'s indices reversed (real
   vectors: ⟨J|E_pq|I⟩ = ⟨I|E_qp|J⟩), `a³ + 2` permutes, and the
   couplings over those two entries alone, the kets passed back, so each
   pair walks its transition norms and nothing of a root's own.
4. **H_IJ = E_I δ_IJ + ½ (C_IJ + C_JI)**, E_I the CASSCF root energy and
   C the couplings' totals, its eigenvalues ascending (the QD total
   energies) and its eigenvectors over the roots, each signed so its
   largest-magnitude component is positive.

The couplings, as `cpp-final:src/nevpt2/energy`'s README has them:

- **SC**: C_IJ of class k is −Σ_t T̄^t_IJ / (Δ_t + H^J_t / N^J_t), the
  denominator the ket's and T̄ the mean over (I, J) and (J, I) of the
  class's norm einsum over the pair's transition RDMs, the terms that read
  no RDM dropped (⟨I|J⟩ = 0); at I = J it is `_norm_to_energy` itself.
- **PC**: per class and ket J, S_J, K_J and S₁_J are J's own, cut and
  solved once; C_IJ = −c Σ_k y_{I←J,tk} y_{J,tk} / (λ_{J,k} + Δ_t),
  b_{I←J,t} = S^(J,I) x_t + S₁^(J,I) h1_t over the transition RDMs of
  pair (J, I), with no mean, so C is not symmetric. A refusal names the
  class **and the state**. Sijrs is diagonal.

**The QD diagonal is not the state-specific result**: it is each root's
NEVPT2 on the shared orbitals, where the state-specific one canonicalizes
over the root's own Fock. With `quasi_degenerate` the per-root pass is not
run; the diagonal is printed with the QD energies and mixing vectors.
**Fixed and dynamic weights are one path**: `[casscf] weights` or
`dynamic_weights_beta` reach the step only through the converged state
average and its weights ([`casscf.md`](casscf.md), "Dynamic weights"),
and nothing here reads β. Fewer than two roots, and `quasi_degenerate`
over a `[casci]`, are refused when the config is read.

## The two references

`[nevpt2]` reads whichever of `[casscf]` and `[casci]` the config has, and
the same things of either: C, the CI vectors, the two string sets, each
root's energy, and the (n_core, n_act) split (#3289's accessors); the
weights from `[casscf]` alone. Both in one config, or neither, is refused
when the config is read, naming the two tables. A `[casci]` gives the
state-specific SC- and PC-NEVPT2 only.

**The precision follows the reference's CI.** NEVPT2 is linear in the CI
error, where the CASSCF energy is quadratic in it, and the CI is solved to
a residual scaled to `conv_tol_grad` ([`casscf.md`](casscf.md), "The
loop"): a comparison below 1e-8 hartree tightens `[casscf]`'s
`conv_tol_grad`, not `conv_tol`.

## Frozen core

`frozen_core` leaves the lowest n_f canonical core orbitals uncorrelated,
state-specific and QD alike. They leave the six classes with a core
index (Si, Sijrs, Sijr, Srsi, Sij, Sir); **Sr and Srs are unchanged**.

- **The frozen orbitals stay in the core density**: F^I, Dyall's
  Hamiltonian, h1e and every `h1e_v_*` value are the whole core's. Only
  the slices change: the MO blocks over C's columns from n_f on, and
  e_core, `h1e_v_si` and `h1e_v_sir` over the correlated core.
- **Canonicalized together, then the lowest frozen**: the core is
  canonicalized whole, over the root's Fock (the state average's for QD),
  and its n_f lowest are frozen, so the frozen and correlated blocks of F
  are already decoupled and the correlated core stays canonical, as
  BAGEL and block2 freeze.
- **`true`** is the chemical core (`fb_basis::molecule::atom::core_orbital_count`,
  PySCF's `chemcore`), resolved once to a count, which the run reports.
- **Refused** when the step's setup runs, before anything is allocated:
  a count past the reference's core, `true` resolving past it among them
  (a 1s active), `InvalidConfig` naming `[nevpt2] frozen_core`.

## Open shells

Every root of the reference has the molecule's spin, N_α − N_β = 2S
([`casscf.md`](casscf.md), "The CI"), and every statement on this page
holds over spin-summed RDMs: the class formulas are spin-free, and `rdm3`
and `trans_rdm3` take any N_α and N_β. The C++ tree never ran an open
shell (its step refused N_α ≠ N_β), so the open-shell references, a
doublet and a triplet, state-specific and QD, are the only check the
open-shell path has (#3275, #3285, #3710). **Nothing from the orbitals
on changes**: F^I's J/K pass is over the spin-summed γ, F^A is the same
two gemvs, the core and virtuals are canonicalized over F^I + F^A(γ_r)
(QD's over F^I + F^A(Σ w_r γ_r)) whatever the SCF's start, and the RDMs
come from the CI vectors over the (N_α, N_β) string sets the reference
solved in. `[nevpt2]` takes an open shell over `[casscf]` and `[casci]`
alike, and so do `[gradient]` (#3335) and `[nac]` (#3337) beside it.
The references, by case (`mcscf/gpu/tests/data/README.md`):

| Case | Reference | Held by |
|---|---|---|
| The water cation's doublet, cc-pVDZ CAS(5,4), state-specific | `nevpt2/h2o_cation_ccpvdz_cas54` | the layer's tests (#3285); `mcscf/gpu/tests/device/nevpt2_open_shell_device.rs`, SC and PC from `scf.json`'s DF-ROHF; `steps/tests/device/nevpt2_device.rs`, PC from the config, the step's chain run |
| Methylene's triplet, cc-pVDZ CAS(6,5), state-specific | `nevpt2/ch2_triplet_ccpvdz_cas65` | the layer's tests; `nevpt2_open_shell_device.rs`, SC and PC |
| The skew water cation's SA-3 doublets, STO-3G | `qd_nevpt2/h2o_skew_cation_sto3g_sa3` | the layer's couplings; `nevpt2_open_shell_device.rs`, SC's and PC's QD energies and states |
| Methylene's SA-3 triplets, STO-3G | `qd_nevpt2/ch2_triplet_sto3g_sa3` | the layer's couplings; `nevpt2_open_shell_device.rs`, SC's and PC's QD |

The open shells are held over `[casscf]` alone: no CASCI-over-ROHF
reference is committed, and past its reference a `[casci]`'s run is the
same `nevpt2::state` body. A mixed-spin effective Hamiltonian is out of
scope.

## Where it runs and what it holds

The MO blocks' transforms and F^I's J/K pass are the SCF manager's, over
every GPU under the manager's lock and every GPU's
([`programming_model.md`](programming_model.md), "The EriManager"). Every
other piece runs on gpu0: the RDMs, the Fock's gemms, the
canonicalization, the slabs, the intermediates, the class walks, PC's
solves, the couplings and H_eff's eigensolve. So `[nevpt2]` is an all-GPU
step that reaches the other GPUs through the manager alone.

**The walks run on gpu0 alone**, not over every GPU; dealing them over
the GPUs is a later milestone's. Everything O(N³) is batched
([`memory.md`](memory.md), "Batched only"): of the MO blocks only B_aa,
B_ca and B_va are held whole on gpu0, each `n_aux n_act` times an orbital
count, and B_cv and B_vc, `n_aux n_core n_virt`, stay on the host and are
streamed through two slots, as the table below says; the gradient's bars
on them go down the same way ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"What it holds"). The `n_act⁶` arrays, dm3, f3ca, f3ac, are held whole.
The slabs, the O(N⁴) external blocks, are never required whole: a
class's walk holds every slab at once only where the whole walk's
scratch is under `WALK_BYTES` (`mcscf/gpu/src/nevpt2/state.rs`), 1 GiB of
each kind, as a small molecule's is (water's, a CAS(10,10) of
decapentaene's), and otherwise walks them the widest batch under it,
never under one row's. **The bound stands, a fixed constant and no
key**: it bounds the step's scratch, not its time, since the walk's time
is flat past it (gly5's walk is 4.89 s at 4 GiB, 4.95 s at 1 GiB and
5.32 s at 256 MiB, "Measured"), as [`memory.md`](memory.md), "Batched
only", has width stop mattering early; a test forces batches through
`Batch::Width`, not a key.

What the step holds besides the manager's own, each a function of
(n_aux, n_core, n_act, n_virt, `nroots`) declared in `mem_budget`'s
scratch layout ([`memory.md`](memory.md), "Step scratch"):

| Held on gpu0 | Size |
|---|---|
| The MO blocks | n_aux (n_act² + n_core n_act + n_virt n_act), n_core the correlated core: B_aa, B_ca and B_va whole. B_cv and B_vc stay on the pinned host end the transform leaves B_cv on (n_aux n_core n_virt, pinned). The walks stream them through two slots, a run of X's rows and a tile of Y's at a time; the two slots are together the 512 MiB tile cap, and each holds its block whole where the block is under half of it (`fb_mcscf::nevpt2::integrals::Streamed`) |
| h2e | n_act⁴ |
| The one-electron blocks, F, R and C_r | a few n_mo² and n_ao n_mo, and the canonicalization's `syevd` work |
| dm1, dm2; dm3, f3ca, f3ac | n_act², n_act⁴; n_act⁶ each |
| `rdm3`'s scratch | 2 n_act² n_det + 2 n_act² C(n_act, ⌊n_act/2⌋) + 3 n_act² P + n_act² + 2 n_act⁴ + width (3 n_act² + P), P = n_act² (n_act² + 1) / 2 the pair wedge's rows: Φ and Φ̃ of every determinant, the pair indices, Out, dm1, dm2 and fdm2 fixed (1.87 GiB at CAS(12,12)), then the tile, width the widest tile of determinants under the gradient path's 512 MiB tile cap (`fb_mcscf::nevpt2::adjoint`'s, [`nevpt2_gradient.md`](nevpt2_gradient.md), "What it holds"), never under one determinant, at most every one: 12 543 determinants at CAS(10,10), 6 172 at CAS(12,12). It is the front of the class walk's scratch, which `rdm3` leaves before a walk begins, so the walk's span is the larger of the two; QD's `trans_rdm3` tiles there too, and one cap governs every `rdm3` call of the step |
| The intermediates | n_act⁶ at most two at once, and their n_act⁴ |
| A class's walk | its slabs at its width (two for Sir and Srsi), the gemm's product and the tables; Srsi's whole (v, v, c) tables |
| PC's solve | d × d S, K, V, X, U and T, d at most n_act³, through its class's walk |
| With QD | every root's dm3, f3ca and f3ac (3 n n_act⁶), one pair's transition dm3s (2 n_act⁶), and PC's kets U_J, d × m_J a class and root |

The host holds the amplitudes: one double a perturber for SC. PC holds
them, tuples × m_J a class and state (the largest Srsi's v² c n_act and
Srs's v² m), only from a diagonal call alone, whose kets a later
transition call reads; the gradient's forward walk sums each coupling
inside its ket's walk and D^PT2 reads them as its own walks form them,
so neither holds one past its batch (#4358). The walk's width is fitted to the scratch the step declares
("The classes"), so it is a function of the step's own limit, never of
what is left of a cap ([`memory.md`](memory.md), "Adaptive widths").

## Config

`[nevpt2]` follows a `[casscf]` or a `[casci]`:

| Key | Default | Meaning |
|---|---|---|
| `contraction` | `"pc"` | `"pc"` or `"sc"`, the one contraction a run computes |
| `quasi_degenerate` | `false` | The QD-NEVPT2 effective Hamiltonian of the reference's roots, over a `[casscf]` of two or more roots |
| `frozen_core` | `false` | As `[mp2] frozen_core` ([`mp2.md`](mp2.md), "Config"): `true` the chemical core, `false` none, a count the lowest that many core orbitals |

Setup refuses, before anything is allocated: `[eri] mode =
"conventional"`, `Unsupported` naming the key, when the config is read
and before any SCF runs; both `[casscf]` and `[casci]`, or neither; an
unknown `contraction`; `quasi_degenerate` beside `[casci]`, naming both
keys, or over fewer than two roots; a `frozen_core` past the reference's
core; and an unknown key.

## What a run writes

Per root the class energies, SC's norms or PC's dropped counts, and the
total; with `quasi_degenerate` H_eff, its eigenvalues and eigenvectors and
the diagonal; and `frozen_core` resolved. Each file and its load are
[`step_files.md`](step_files.md)'s, added by the step's issues (#3283,
#3284). The state-specific run writes `nevpt2.json`: the contraction,
`frozen_core` resolved to a count, and per root its reference energy, its
eight classes in PySCF's order (each its energy beside SC's `norm` or
PC's `dropped`), their sum and the total; a load reads it all back.
With `quasi_degenerate` the roots' entries are the diagonal, each root's
classes on the shared orbitals, and `quasi_degenerate` beside them holds
`effective_hamiltonian` by rows, `energies` (its eigenvalues ascending)
and `vectors` (its eigenvectors, one list over the roots each, signed so
its largest-magnitude component is positive).

**The step** (#3283) is `fb_steps::Nevpt2Step`, the run's method over a
`[casscf]`: it reads the manager, H and the CASSCF's canonical C and CI
vectors, and hands them to `fb_mcscf::nevpt2::state`, which wires "The
state-specific result" root by root. F^I's J/K pass is taken once, by `fock::build`
over the first root's RDMs, and each root's F^A is two gemvs over the
active-space integrals' ppaa and papa. A class walk's scratch is the
whole walk's, capped at 1 GiB of each kind and never under one row's, so
`Batch::Budget` fits the widest batch it holds. It takes an open shell
("Open shells"), its string sets the reference's (N_α, N_β), and so
do `[gradient]` and `[nac]` beside it. Over a
`[casci]` (#3500) the step reads C, the CI vectors and the roots'
energies from `CasciOutput`, which keeps them on gpu0 at the step's
request (`KeepReference`); `casscf` and `casci` are each an optional
read of the step, planned by which table the config writes, so the run's
method is NEVPT2 over either. A `[casci]` that loads is refused: its
files hold no CI vectors. `frozen_core` (#3499) resolves once to a
count, reported in the run's lines and `nevpt2.json`. With
`quasi_degenerate` (#3284) the same body canonicalizes once over F^I +
F^A(Σ w_r γ_r) at `CasscfOutput::weights`, the converged ones of fixed
and dynamic weights alike, holds every root's RDMs, and calls the
couplings' diagonal once and each pair's with the kets passed back;
H_eff's eigensolve is one `syevd` on gpu0. Its eigenvectors' components
are over the reference's roots, whose CI phases are the solver's, so a
comparison across codes holds them by magnitude.

## What the derivative milestones read

No reverse pass, tangent or Hessian-vector product is ported. What the
NEVPT2 gradient and coupling (#3307's page) will differentiate is kept in
the shape they read:

- **The energy is a function of (h, B, c)** through `EnergyInputs`: every
  input of a class is built from the one-electron integrals, B and the CI
  vector, with no hidden state.
- **The orbital energies come from (h, B, γ)**, the Fock over γ, in a
  function of their own, not read off the reference.
- **Each `make_*` intermediate is a function callable on its own**
  (`intermediates::make` of one `Intermediate`).
- **Each class returns its amplitudes** with its energy, SC's c_t in the
  C++ `ScAmplitudes`' order and PC's U_J and g.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The references are
generated and committed over the tree's own basis JSON
(`tools/emit/nevpt2_reference.py`, `tools/emit/qd_nevpt2_reference.py`,
`mcscf/gpu/tests/data/README.md`'s `nevpt2/` and `qd_nevpt2/`), each
guarded by a pytest that regenerates its smallest case at 1e-8: SC by
PySCF's `mrpt.NEVPT` over `dfnevpt2`'s fitted integrals, PC by block2's
`WickICNEVPT2` over the same, and QD by this tree's own arithmetic,
brute-forced over every determinant on the small cases at 1e-10. Never
the C++ tree's numbers.

| What | Against | Bar | Why |
|---|---|---|---|
| h2e and every slab, from the golden B | the goldens' `h2e`, `h2e_v_*` and `cvcv` | 1e-10 | one gemm's rounding |
| A slab in batches | itself whole | 1e-13 | the same sums |
| The MO blocks over a real manager | B carried to the orbitals on the host | 1e-12 of the block's largest | two transforms' rounding |
| dm3, f3ca, f3ac; a transition's dm1 to dm3 | PySCF's `make_dm123` and `_contract4pdm`; the QD goldens' pairs | 1e-10 an element | sums of O(1) products over the determinants |
| `rdm3` and `trans_rdm3` tiled | one tile | 1e-13 of the largest | the same sums in another grouping |
| Each class's norm and energy from the golden inputs | PySCF's (SC), block2's with its dropped counts (PC) | 1e-7 hartree | the goldens' own agreement with the fitted reference |
| A class walked in batches of three | the whole walk | 1e-13 | the finish only reassociates |
| PC with every input rotated by a random active U | unrotated, the same dropped counts | 1e-12 | a congruence of (K, S), through two eigensolves |
| Each QD coupling and transition norm, from the golden transition RDMs | the QD goldens | 1e-10 hartree | the same arithmetic |
| The diagonal-then-pairs couplings | the whole n × n call | 1e-10 of the pair's largest diagonal class energy | the division moves |
| `[nevpt2]` from a config, each root's classes and total, frozen or not | the goldens | 1e-7 hartree, but N₂'s SC Srs and SC total | NEVPT2 linear in the CI's residual, at the `conv_tol_grad` each test states |
| Sr and Srs under a frozen core | unfrozen | 1e-12 | they carry no core index |
| QD energies; eigenvectors | the goldens | 1e-7 hartree; 1e-6 | the energies' bar over the smallest gap |
| Open shells, per class; QD couplings | PySCF and block2; the brute force | 1e-7 hartree; 1e-10 | as closed shells |

**N₂'s SC Srs is not a number at 1e-7.** N₂'s degenerate π virtuals are
split arbitrarily by the canonicalization, a `syevd` over a Fock whose
rounding moves from run to run, where the goldens split them by irrep.
PC is invariant to the split (each class's pencil is congruent under
it), and so is every SC class but Srs, which is contracted per virtual
pair: it moves 2.6e-8 to 7.4e-8 hartree with the split, over seven runs
on an A6000. So the step's tests hold N₂'s SC classes but Srs, and not
its SC total, and hold SC whole, every class and the total, on water,
which has no degenerate orbital (`mcscf/gpu/tests/device/nevpt2_device.rs`'s
module page).

## Measured

The step's wall time by stage, SC and PC, state-specific and QD, on three
sizes, with the peak device memory against the declared footprint
(#3286). Each column is one run of the release binary, `sync_stages =
true`, on one RTX A6000 (card 1 of a 2× RTX A6000 VM, 48 GiB, CUDA 13.0,
driver 580.196.11), the card's lock held, nothing else on it, at
99a0b71f with #3286's share of `without_overlap`. Each stage is one of
the step's own scopes, named in the tables' first column: `integrals`
and `root` at the top, and with QD `couplings`; under a root its stages,
each a `Scope::end` over gpu0's stream, `rdms` (`rdm12`, then dm2 and
`rdm3`), `fock` (F, the canonicalization and the one-electron blocks),
`mo blocks` (the MO blocks, h2e and the `h1e_v_sr` contraction) and,
state-specific, `classes`; under `couplings` the `diagonal` and the
`pairs`, a pair's `transition rdms` and `transition walks`; and PC's
`solve` of each class under the walk that calls it
(`steps/tests/device/nevpt2_scopes_device.rs` keeps them). The configs
are `examples/nevpt2.toml`'s shape at cc-pVDZ / cc-pVDZ-JKFIT,
`[resources]` and `[eri]` the defaults, one root state-specific and two
at equal weights for QD, no frozen core:

| Case | AOs, aux | core, active, virtual | Reference |
|---|---|---|---|
| Water (`examples/water.xyz`), the goldens' | 24, 116 | 3, CAS(4,4) `[2, 3, 5, 6]`, 17 | `[casscf]`, `conv_tol_grad` 1e-8 |
| Decapentaene (`tests/data/decapentaene.xyz`), its π | 200, 976 | 31, CAS(10,10) `[31..=37, 42, 46, 47]`, 159 | `[casscf]`, `conv_tol_grad` default |
| gly5 (`tests/data/gly5.xyz`) | 379, 1861 | 77, CAS(6,6) frontier, 296 | `[casci]` over the RHF orbitals |

Each time is the stage's total over the step, in ms, its `timing.json`
row (a QD run's RDMs are its two roots'):

| Stage | Water SC | PC | Decapentaene SC | PC | gly5 SC | PC |
|---|---|---|---|---|---|---|
| `integrals`: the active-space integrals and F^I's J/K pass | 4.0 | 3.9 | 161.9 | 161.8 | 853.5 | 854.4 |
| `rdms`: `rdm12`, `rdm3` | 0.8 | 0.8 | 1390.9 | 1390.6 | 1.8 | 1.7 |
| `fock`: F and its canonicalization | 0.9 | 1.0 | 8.3 | 6.6 | 13.9 | 13.9 |
| `mo blocks`: the MO blocks and h2e | 0.4 | 0.5 | 34.1 | 33.4 | 325.4 | 324.0 |
| `classes`: the class walks | 22.2 | 27.4 | 664.3 | 906.0 | 4945.8 | 5357.8 |
| of which PC's `solve` | | 10.0 | | 434.6 | | 48.2 |
| **The step's `run`** | **30.4** | **35.2** | **2262** | **2501** | **6143** | **6553** |
| Device peak; declared | 570; 132.5 MiB | 572; 133.4 MiB | 2500; 2058 MiB | 2500; 2058 MiB | 4602; 4157 MiB | 4604; 4157 MiB |

| QD stage, two roots | Water SC | PC | Decapentaene SC | PC |
|---|---|---|---|---|
| `integrals`: the active-space integrals and F^I's J/K pass | 3.6 | 3.9 | 162.2 | 162.4 |
| `rdms`: the average's and each root's `rdm12`, each root's `rdm3` | 1.5 | 1.5 | 2851.6 | 2852.2 |
| `fock`, once | 0.9 | 1.0 | 6.6 | 6.6 |
| `mo blocks`, once | 0.5 | 0.5 | 33.8 | 33.9 |
| `diagonal`: each root's classes | 43.7 | 55.7 | 1277.5 | 1985.4 |
| of which PC's `solve` | | 18.9 | | 876.4 |
| `transition rdms`: the pair's, two `trans_rdm3` at 99a0b71f | 0.2 | 0.2 | 971.0 | 971.0 |
| `transition walks`: the pair's two | 13.8 | 11.6 | 250.0 | 390.2 |
| **The step's `run`** | **66.6** | **76.3** | **5561** | **6593** |
| Device peak; declared | 572; 133.1 MiB | 572; 134.2 MiB | 2568; 2130 MiB | 2568; 2130 MiB |

The peak is `nvidia-smi`'s used memory on the card, sampled every 100 ms
over the run; declared is the run's budget total on gpu0 (`budget.txt`:
every step's `Output`s, the packed scratch, the BLAS workspace and the
remainder). The peak is the declaration plus 438 to 445 MiB in every
run, the CUDA context and the loaded kernel modules, which nothing
budgets: nothing `[nevpt2]` allocates goes past its layout. The step's
own scratch is 1.6 to 3.6 MiB on water, 750 MiB (820 MiB with QD) on
decapentaene and 1.88 GiB on gly5, whose walk is capped at `WALK_BYTES`.

- **`rdm3` is a CAS(10,10)'s cost**: 61 % of decapentaene's SC step, and
  with QD its two roots' `rdm3` and the pair's `trans_rdm3` are 69 % of
  SC-QD's (#3698).
- **The class walks are a molecule's cost**: 80 % of gly5's SC step,
  where the RDMs are nothing. The walk's time is flat in its cap: gly5's
  SC walk is 4888 ms with `WALK_BYTES` at 4 GiB, 4946 ms at 1 GiB and
  5320 ms at 256 MiB, PC's 5313, 5358 and 5703 ms, the same energies to
  the digit, so the 1 GiB bound stands ("Where it runs and what it
  holds").
- **PC's solves** are the S and K eigensolves of Sr and Si, `d = n_act³`:
  48 % of decapentaene's PC walk (1000 × 1000), 1 % of gly5's (216).
- **The pairs' slabs are rebuilt per entry** (each transition entry walks
  its own slabs, #3281, #3282), and at two roots that costs little: the
  pair's two transition walks are 20 % of the SC diagonal's walks on
  decapentaene and 32 % on water, so sharing one slab walk per pair is
  not filed.
- **gly5's QD case was not run.** Its two-root SA-CASSCF over the frontier
  CAS(6,6) had not converged after nine macro iterations, its gradient
  rising, so the reference, not the step, would have set the run's
  length; the QD step's costs scale as the state-specific ones above
  plus a pair's `trans_rdm3` and transition walks.

**`rdm3` and `trans_rdm3` by phase** (#3698), alone, outside the step:
one call each at CAS(10,10) and CAS(12,12) with N_α = N_β, a random unit
vector (and a second for the transition's ket) and random `(tu|vw)`, at
the step's tile then (64 MiB: 822 determinants at CAS(10,10), 399 at
CAS(12,12); the 512 MiB cap since, #4237, below the tables), on the RTX 3080 (10 GiB, CUDA 13.0,
driver 580.126.20, the card's lock held, no other compute process on it;
it also drives the box's display). Each phase is its kernels' GPU time
in ms from one `nsys` run; the call is its synced host wall time, the
mean of three runs at CAS(10,10) and one at CAS(12,12). Before is
`648b3806f`, after is #3698's tree. The counts are
`fb_ci::rdm::rdm3_counts` and `trans_rdm3_counts`, which carry to
another card where the seconds do not:

| `rdm3` | Counts a call, CAS(10,10); CAS(12,12) | (10,10) before | after | (12,12) before | after |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants walked, the tile's 5.23; 144.6 GB written | 156 | 30 | 8 628 | 796 |
| The digests, `dm3 += L2 Rᵀ` and `f3 += L2 Wᵀ` | 234; 6 420 gemms, each `n² × n⁴ × width` | 1 159 | 1 239 | 39 457 | 40 266 |
| The consume, both orders | 15 600; 616 320 gemm launches before, 8 580; 333 840 after | 186 | 134 | 11 536 | 10 932 |
| fdm2 and the wedge, once | 4 launches | 4 | 4 | 9 | 9 |
| **The call** | the tile's 25.6; 711.1 GB read back | **1 548** | **1 409** | **59 905** | **52 271** |

| `trans_rdm3` | Counts a call, CAS(10,10); CAS(12,12) | (10,10) before | after | (12,12) before | after |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants, 5.13; 142.6 GB written | 154 | 30 | 8 544 | 788 |
| dm3's digest | 77; 2 119 gemms | 381 | 408 | 13 023 | 13 291 |
| dm1's and dm2's gemvs | 154; 4 238 | 9 | 10 | 294 | 287 |
| **The call** | the tile's 10.3; 285.2 GB read back | **534** | **426** | **22 408** | **14 685** |

- **The digests are the cost**: at CAS(10,10) 75 % of `rdm3` and 71 %
  of `trans_rdm3` before, 88 % and 96 % after (66 % and 58 % before, 77 %
  and 91 % after, at CAS(12,12)), at 305 to 390 GFLOP/s, 66 to 84 % of
  the card's 465 GFLOP/s FP64 peak, so nothing short of less work moves
  them: spin folding, the pair wedge, one fused gemm and column
  compaction are filed for a prototype (#4003). They are the same kernel
  before and after; their 2 to 7 % rise is the card's clock between
  runs, not the change.
- **The gather was latency-bound**: one thread a determinant gave a
  tile of 822 seven blocks, each thread's 3 600 dependent
  read-modify-writes of L2 in series. One thread a link of the
  determinant's own and the determinant, an alpha launch then a beta
  one after a zeroing pass, sums every element in the same order, so
  the results are bitwise the same, 5 to 11 times faster.
- **The consume is launch-bound**: a gemm of `width × n × n²` takes 12
  to 19 µs. The ca order's is one strided batch over f a contracted x
  now, `n` launches a tile for `n²`; the ac order's W blocks interleave,
  which the wrapper's batch refuses, so it stays `n²` (#4003).
- **QD's pair builds (J, I) from (I, J)**: for real vectors
  ⟨J|E_pq|I⟩ = ⟨I|E_qp|J⟩, so the (J, I) dm1, dm2 and dm3 are (I, J)'s
  indices reversed, `a³ + 2` permutes (2.9 ms at CAS(10,10)) in place of
  a second `trans_rdm3`, within 2e-17 of it on entries of 3e-2. With the
  rest, a two-root QD's `rdm3` and transition work at CAS(10,10) goes
  from 2 × 1 548 + 2 × 534 ms to 2 × 1 409 + 426 + 3 ms on this card,
  4.2 s to 3.2 s. The response's `qd_adjoint` still builds both orders
  (#4004).

**The 512 MiB tile** (#4237): the step's `rdm3` and `trans_rdm3` tile
under the gradient path's cap, in the front of the walk's scratch, in
place of a 64 MiB span of their own. On the same RTX 3080, in one
process, one call each at both tiles, the tile alone moved (synced host
wall time, uploads and read-back included; the results within 8e-15 of
the largest element of the 64 MiB build's):

| Call | CAS(10,10), decapentaene's CASSCF vector: 64 MiB | 512 MiB | CAS(12,12), random: 64 MiB | 512 MiB |
|---|---|---|---|---|
| `rdm3` | 78 tiles, 1 399 ms | 10 tiles, 1 391 ms | 2 140 tiles, 48 824 ms | 268 tiles, 42 599 ms |
| `trans_rdm3` | 77 tiles, 475 ms | 10 tiles, 461 ms | 2 119 tiles, 14 072 ms | 266 tiles, 13 618 ms |

- **This card's digests are at its FP64 peak**, so the wider tile buys
  1 % at CAS(10,10) and 13 % of `rdm3` at CAS(12,12), where the consume's
  launches it cuts are a larger share; an H100 at 64 MiB was launch-bound
  where this card is not (milestone 78's `experimental/rdm3_digests`
  measured 111.4 ms to 39.0 ms at CAS(10,10) there).
- **Decapentaene's SC step** ("Measured"'s case, from its converged
  CASSCF, `sync_stages = true`): the step's `run` 2 262 ms before,
  2 228 ms after; its scratch on gpu0 750 to 822 MiB, the walk's span now
  the tile's, the budget total 2.01 to 2.08 GiB, and the card's peak
  (`nvidia-smi`, every 100 ms) 2 962 to 3 037 MiB. The energy moved
  4e-12 hartree.
- **L-RSB's PC-QD energy plan** (CAS(12,12), the walk's span past the
  tile) declares less: 3.18 GiB of scratch where it was 3.24, a total of
  4.85 GiB at the 3080's default cap of 4.86 (433 MiB of B resident where
  it was 375) and 7.14 GiB at `device_cap_mib = 8704` where it was 7.20.
  A span of its own would have grown the scratch by the tile, 448 MiB,
  and the plan at the default cap would have been refused (4.93 GiB).

**Over the spin-swap triangle** (#4234, milestone 78's lever 1):
`rdm3` and `trans_rdm3` take each vector's swap parity as their caller
declares it (`fb_ci::rdm::Parity`) and read nothing back to check it.
Over one set for both spins, one declared parity, even or odd, walks the
triangle K_α ≥ K_β alone, each off-diagonal column of R and L2 times √2,
so every digest of two columns carries the mirror's weight; anything else
walks every determinant. A caller that declares even or odd holds that
declaration against its vectors in a test (`max |c − σ cᵀ| / max |c| ≤
1e-12`, on the host); one that cannot know declares none. The NEVPT2
energy's callers declare the solver's parity
(`fb_mcscf::nevpt2::state::Reference::parity_of`, #4402), and so do the
gradient's and the coupling's, through the builders and the Lagrangian
(#4434). The Hessian's builders still declare none, and so does
`nevpt2_response` in a Hessian's run: a PC-QD Hessian whose forward was
folded and whose builders were not missed its 1e-7 reference by 7.5×.
On the same RTX 3080 (driver 580.126.20, the card's lock held), one call
each in one process at CAS(12,12), N_α = N_β, random even unit vectors
and random `(tu|vw)`, the 512 MiB tile, synced host wall time:

| Call | Declared none, today's walk | Declared even, folded |
|---|---|---|
| `rdm3` | 268 tiles, 45 040 ms | 134 tiles, 22 835 ms |
| `trans_rdm3` | 266 tiles, 14 415 ms | 135 tiles, 7 255 ms |

The folded tensors are within 3.9e-15 of the largest element of the full
walk's; 1.97× and 1.99×, the prototype's H100 ratio.

**Through Φ** (#4235, milestone 78's lever 3): once a vector, Φ[J, pq] =
⟨c|E_pq|J⟩ by one hop over J's own links and, for `rdm3`, Φ̃ = Φ
consumeᵀ in one gemm; per tile B = [R | W_ca | W_ac] and L2 each by one
hop from c, Φ̃ and Φ, and one gemm `Out += B L2ᵀ`, `3 n² × n⁴ × width`, in
place of the three digests and the consume's `n + n²` gemm launches a
tile; `trans_rdm3`'s R and L2 the same with no W. Φ and Φ̃ hold a row of
`n²` a determinant, so the scratch's fixed part grows from `2 n⁴` to
1.90 GiB at CAS(12,12) (`trans_rdm3`'s, Φ alone, 0.94 GiB). On the same
RTX 3080 (driver 580.126.20, the card's lock held), one call of each
build in one process, today's two-hop build (`f56c23685`) then this one,
N_α = N_β, a random even unit vector (and a second for the transition's
ket) and random symmetric `(tu|vw)`, each at the 512 MiB tile, synced
host wall time:

| Call | CAS(10,10), declared none: today | through Φ | declared even: today | through Φ | CAS(12,12), declared none: today | through Φ | declared even: today | through Φ |
|---|---|---|---|---|---|---|---|---|
| `rdm3` | 10 tiles, 1 347 ms | 10 tiles, 940 ms | 5 tiles, 666 ms | 5 tiles, 497 ms | 268 tiles, 42 277 ms | 270 tiles, 35 946 ms | 134 tiles, 21 256 ms | 135 tiles, 18 450 ms |
| `trans_rdm3` | 10 tiles, 435 ms | 9 tiles, 419 ms | 5 tiles, 224 ms | 5 tiles, 243 ms | 266 tiles, 13 548 ms | 91 tiles, 13 563 ms | 135 tiles, 6 765 ms | 46 tiles, 7 258 ms |

Every tensor is within 3.2e-15 of the largest element of today's. On
this card the fused gemm does the three digests' FP64 work, at its
peak, so `rdm3` gains 1.15× to 1.43×, the consume's launches and L2's
re-reads, and `trans_rdm3`, whose digest was one gemm already, none: its
folded call is 7 % slower, Φ's rows read from memory where the two-hop
gather read the vector from cache. The prototype's H100, launch- and
bandwidth-bound, measured 3 156.5 ms to 742.2 ms for `rdm3` at
CAS(12,12) (`fused.md`). The declarations at L-RSB's CAS(12,12)
(`fb_mcscf::nevpt2::adjoint::Functional`, every electron correlated):
the builders' and the adjoint's device scratch 1.44 to 2.40 GiB, the QD
adjoint's 1.98 to 2.94, the builders' tangent's 8.65 to 9.61; the
PC-QD energy's walk holds `rdm3`'s 2.40 GiB in its 3.18 GiB span, so
its plan does not move.

**Over the pair wedge** (#4236, milestone 78's lever 2): L2 is gathered
over the rows `(pq) ≥ (rs)` alone, P = n² (n² + 1) / 2 of n⁴ (10 440 of
20 736 at n = 12), the grid over those rows alone, and the one gemm runs
over them; after the last tile dm1 is one gemv over Φ, dm2 is traced from
Out's dm3, and every tensor is rebuilt from Out, its rows `(pq) < (rs)`
from the commutator with the tensor of one excitation fewer (dm2 for
dm3, each order's fdm2 for its f3, in place of PySCF's wedge
reconstruction). `trans_rdm3`'s per-tile gemvs and dm2's transpose go.
On the same RTX 3080, one process, one call each, the #4235 build
(`e08ab5b1a`) then this one, the inputs as above, each at the 512 MiB tile
(the wedge's tile twice as wide), synced host wall time:

| Call | CAS(10,10), none: #4235 | wedge | even: #4235 | wedge | CAS(12,12), none: #4235 | wedge | even: #4235 | wedge |
|---|---|---|---|---|---|---|---|---|
| `rdm3` | 10 tiles, 1 017 ms | 6 tiles, 536 ms | 5 tiles, 511 ms | 3 tiles, 277 ms | 270 tiles, 37 507 ms | 139 tiles, 19 798 ms | 135 tiles, 18 862 ms | 70 tiles, 9 921 ms |
| `trans_rdm3` | 9 tiles, 423 ms | 5 tiles, 228 ms | 5 tiles, 228 ms | 3 tiles, 125 ms | 91 tiles, 14 040 ms | 47 tiles, 7 623 ms | 46 tiles, 7 459 ms | 24 tiles, 4 156 ms |

Every tensor is within 4.0e-15 of the largest element of the #4235
build's. The gemm's FP64 work halves, so every call gains 1.8× to 1.9×
on this card; the folded `trans_rdm3` at CAS(12,12), 7 258 ms when #4235
landed, is 4 156 ms. Against the two-hop build (`f56c23685`, the table
above), `rdm3` at CAS(12,12) goes 42 277 to 19 798 ms declared none and
`trans_rdm3` 13 548 to 7 623 ms.

## Where each piece is built

| Piece | Issue |
|---|---|
| This page | #3269 |
| `fb_recipes::einsum`: `Block`, `permute`, `contract`, the divisions, hoisted from `fb-cc` | #3270 |
| The SC and PC references and their guard | #3271 |
| The QD references, fixed and dynamic weights | #3272 |
| `fb_ci::rdm::rdm3` | #3273 |
| `fb_mcscf::nevpt2::integrals` | #3274 |
| The open-shell references, and the CAS(2,2) one-function case | #3275 |
| `fb_ci::rdm::trans_rdm3` | #3276 |
| `rdm3` and `trans_rdm3` over the spin-swap triangle | #4234 |
| `rdm3` and `trans_rdm3` through Φ, one-hop gathers and one gemm a tile | #4235 |
| `rdm3` and `trans_rdm3` over the pair wedge, the rest from the commutator | #4236 |
| `EnergyInputs`, the walk, Sijrs, Sijr, Srsi, Srs and Sij, the einsum lowering | #3277 |
| Sr, Si and Sir, the `n_act⁶` intermediates, the width from the scratch | #3278 |
| PC's solve and Sijr, Srsi, Srs and Sij | #3279 |
| PC's Sr, Si and Sir, the cut and the refusals | #3280 |
| SC-QD's couplings | #3281 |
| PC-QD's couplings | #3282 |
| `[nevpt2]`, state-specific, over `[casscf]` | #3283 |
| `[nevpt2] frozen_core` | #3499 |
| `[nevpt2]` over `[casci]`, `[casci]` keeping C and the CI vectors | #3500 |
| `[nevpt2] quasi_degenerate` | #3284 |
| Open shells in the layer | #3285 |
| Open shells from orbitals and through the step | #3710 |
| "Measured" and the crate docs | #3286 |
| Open-shell state averages of the CASSCF | #3288 |
| The core and virtual canonicalization over a given Fock, and the reference's accessors | #3289 |

## Out of scope

Multi-GPU walks and B's blocks on the host; the conventional ERI; a
mixed-spin effective Hamiltonian; a raised PC floor and its key; and
every derivative: the reverse passes, the nuclear gradient, the
derivative coupling, the tangents and the Hessian-vector products, which
the derivative milestones build over "What the derivative milestones
read" (#3307).
