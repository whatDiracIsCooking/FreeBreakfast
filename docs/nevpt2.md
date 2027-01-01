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
read and the bars. Each piece's own spec
is its rustdoc page ([`design.md`](design.md), "Where a design lives").
Each rule it states has a row in [`rules/nevpt2.md`](rules/nevpt2.md), "The NEVPT2
energy", naming its check.

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | A module of `fb-mrpt`, `fb_mrpt::nevpt2` (`mrpt/gpu/src/nevpt2/`), safe Rust: it launches no kernel of its own. The 3-RDM kernels are `fb-ci`'s (`fb_ci::rdm`); the permute, the pairwise contraction and the denominator divide are `fb-recipes`' (`fb_recipes::einsum`, `fb_recipes::divide_t1`) | The same link footprint, `unsafe` status and dependents as the CASSCF's orbital side it reads (its Fock, its canonicalization), so no crate boundary has a reason ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused when the config is read | Every correlated method uses the ERI of the preceding SCF ([`mp2.md`](mp2.md), "The energy"); the C++ tree's integral-direct driver was never written |
| Where it runs | gpu0, the manager's J/K calls and orbital-block transforms aside; one GPU's walk, not split | The walks are per state over slabs of blocks of B that fit one card at the sizes this milestone runs; a split over GPUs is a later milestone ("Where it runs and what it holds") |
| Which contraction | `contraction = "pc"`, the default, or `"sc"`: one per run | PC minimizes the same Hylleraas functional over a span that holds SC's function, so no class of it lies above SC's; one functional a run is what a derivative differentiates, and the C++ tree's both-at-once saved only PC's energy stage over shared inputs |
| Which reference | `[casscf]` or `[casci]`, whichever the config has; both, or neither, refused when the config is read | A CASCI's orbitals leave couplings that the `h1e_v_*` blocks carry, as PySCF's NEVPT2 over a CASCI does; nothing below assumes optimized orbitals |
| Quasi-degenerate | `quasi_degenerate = false` by default; `true` needs a `[casscf]` of two or more roots | QD's roots share orbitals canonical over the state-averaged Fock, which a CASCI does not have and one root makes the state-specific result |
| Weights | `[casscf]`'s, fixed or dynamic, read through its converged state average alone | The QD effective Hamiltonian's orbitals are the CASSCF's own; no key here names a weight |
| Frozen core | `frozen_core`, spelled as `[mp2]`'s ([`mp2.md`](mp2.md), "Config"), `false` (0) by default | One spelling for every correlated method ([`ccsd.md`](ccsd.md), "The decisions"); all-electron by default, as PySCF's `mrpt.NEVPT`, block2's and the C++ step's are, and every reference with it |
| Spin | Every root has the molecule's spin, closed or open shell; the RDMs are spin-summed | The class formulas are spin-free over spin-summed RDMs, and `fb_ci::rdm`'s 3-RDMs take any N_α and N_β; a mixed-spin effective Hamiltonian is out of scope |
| What is ported | The forward energy alone: no reverse pass, tangent or Hessian-vector product | The derivative milestones build those, over the shapes this one keeps ("What the derivative milestones read") |
| Layouts | Row-major, the last index fastest, everywhere: B's blocks, the slabs, h2e, the RDMs and every intermediate | The tree's tensor convention (`fb_recipes::einsum::Block`'s), and the layout `EriManager::transform` leaves B in, so nothing is reordered on the way up; the C++ integrals were column-major |
| The einsums | Each `make_*` intermediate and class table keeps the C++ subscript string, lowered privately onto `fb_recipes::einsum::contract` | A line is checked against the C++, and the C++ against the NumPy reference, by reading the two side by side; CASPT2's classes read the same strings, so the lowering is the crate top's `intermediates` |

## The module and its edges

`fb_mrpt::nevpt2` knows nothing of a step and allocates nothing: every
buffer it writes and every scratch it carves is its caller's, sized by its
own functions from the counts alone, so a step's `mem_budget` sizes them
before any block exists. Its modules:

- **`sc`** (#3277, #3278): the eight SC classes, each walked over its
  slabs and finished on the host.
- **`pc`** (#3279, #3280): the eight PC classes over the same
  intermediates, each class's metric solved once.
- **`qd`** (#3281, #3282): the SC and PC effective Hamiltonians' couplings
  over pairs of states sharing orbitals.
- **`state`** (#3283): the state-specific result of every root of a
  reference, the body of `[nevpt2]`, its scratch laid out by its
  caller's `mem_budget`.

What it reads of the crate's top, which CASPT2 reads too and which never
names `nevpt2` ([`crates/mrpt.md`](crates/mrpt.md), "What the two
theories share"):

- **`integrals`** (#3274): the five MO blocks of B, the active h2e and the
  ten external slabs, each slab over a batch of its batch axis.
- **`intermediates`** (#3277, #3278): the classes' RDM-only blocks, each
  one `Intermediate` callable on its own, and the einsum lowering.
- **`inputs`** (#3277): a state's `EnergyInputs`.
- **`class`** and **`class_solve`**: the eight classes and their layouts;
  a class's metric, solve and coupling, and H_eff's eigenpairs.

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
  and the J/K call of F^I.
- **`fb-mcscf`'s** Fock (`fock`) and the core and virtual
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
the axes, is `fb_mrpt::integrals`' rustdoc's.

**The RDMs** are PySCF's, row-major, over the active orbitals: dm1 = γ,
dm2 = ⟨E_pq E_rs⟩ = Γ_pqrs + δ_qr γ_ps (`make_dm123`'s, from `rdm12`'s Γ,
which is `make_rdm12`'s), dm3 `make_dm123`'s raw dm3, and f3ca and f3ac
`_contract4pdm`'s `'NEVPTkern_cedf_aedf'` and `'NEVPTkern_aedf_ecdf'`, the
4-RDM contracted with (tu|vw) as it is built and never held. Each is
`n_act⁶` but dm1 and dm2. (tu|vw) is `n_act⁴` row-major chemists',
`fb_ci::sigma`'s layout. A transition RDM is unsymmetrized,
dm1[p, q] = ⟨I|E_pq|J⟩, dm2 and dm3 in `make_dm123(I, J)`'s order.

`rdm3` and `trans_rdm3`, and their adjoints `rdm3_adjoint` and
`trans_rdm3_adjoint`, take each vector's swap parity as their caller
declares it (`fb_ci::rdm::Parity`) and read nothing back to check it.
Over one set for both spins, one declared parity, even or odd, walks the
triangle K_α ≥ K_β alone, each off-diagonal column of R and L2 times √2,
so every digest of two columns carries the mirror's weight, and an
adjoint mirrors its vector bars, `(g + σ S g) / 2`, after its last tile;
anything else walks every determinant. A caller that declares even or odd holds that
declaration against its vectors in a test (`max |c − σ cᵀ| / max |c| ≤
1e-12`, on the host); one that cannot know declares none. The NEVPT2
energy's callers declare the solver's parity
(`fb_mrpt::nevpt2::state::Reference::parity_of`, #4402), and so do the
gradient's and the coupling's, through the builders and the Lagrangian
(#4434). The Hessian's builders still declare none, and so does
`nevpt2_response` in a Hessian's run: a PC-QD Hessian whose forward was
folded and whose builders were not missed its 1e-7 reference by 7.5×.
The response's tables plan `rdm3` and its adjoint at the parity the call
will declare, as they plan its tiles under one cap: the streamed
Lagrangian's (`Functional::streamed_scratch`,
`qd_adjoint::streamed_scratch`) at the one `nevpt2_response` declares,
over the triangle alone for even roots, and the resident builders'
(`Functional::builders_scratch`, `Functional::adjoint_scratch`,
`qd_adjoint::adjoint_scratch`), whose callers declare none, over every
determinant. A build checks its scratch at the parity it declares, so a
declaration of none over a folded plan is refused, never overrun.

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
the modes above it are real and run on continuously, and a small one
still carries energy, 1.1e-6 hartree for Sir's at 8.5e-8 of the largest
in `h2co_skew_ccpvdz_sa3`'s second root, so there is **no gap test**.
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
   F^I reads no RDM and is the same for every root; its J/K call is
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

## The uniform perturber space

With `perturbers = "uniform"` PC-QD-NEVPT2 takes **one perturber space
for every root**, the union of the roots' contracted functions, in place
of each ket's own ("QD-NEVPT2", PC's couplings). H_eff is then an
operator on the model space, and its eigenvalues do not move under a
rotation of the reference roots at fixed orbitals: unequal weights,
fixed or dynamic, read the roots only through γ_SA's orbitals. The theory and its prototype are
`experimental/invariant_nevpt2/` (its README's "The answer (#4331)");
the solve's equations are `fb_mrpt::nevpt2::pc`'s "The uniform solve".

- **Why it is here.** At PSB3's CASSCF S1/S0 intersection, where this
  tree's QD-NEVPT2 shows the rotation artifact, the state-specific
  eigenvalues move by 2.5e-4 hartree as the degenerate pair turns, and
  the uniform ones by 2e-12. Away from PSB3's crossing they differ by
  about 1e-5 hartree, through the classes whose per-root span is
  partial; at CAS(2,2) they agree to rounding. At L-RSB's CAS(12,12)
  SA-3, its roots strongly mixed, state 0's differ by 9.5e-4 hartree
  ([`measured/nevpt2.md`](measured/nevpt2.md), the uniform space's
  entry).
- **What the step does.** The orbitals, the integrals and each root's
  own RDMs are QD's (steps 1 and 2 above). Then every ordered pair
  (I, J ≠ I)'s transition dm1, dm2, dm3, f3ca and f3ac, since a class's
  off-root Dyall block reads the pair's f3s: (I, J)'s by
  `trans_rdm3_f3`, n (n − 1) / 2 passes, I < J, and (J, I)'s from
  them: its RDMs reversed, as QD's are, and its f3ca, Σ (ki|uj)
  ⟨I|E_ik E_jt E_sr E_qp|J⟩ for real vectors, (I, J)'s f3ac reordered
  plus commutator terms of (tu|vw) and (I, J)'s dm3; f3ac likewise.
  And one call,
  `pc_effective_hamiltonian_uniform`, over every pair at h_rs =
  ⟨c_r|H|c_s⟩ whole (`qd_adjoint::active_hamiltonian`), diag(E) at
  the CASCI roots, and turning with them off them. Per class with an active index it solves one
  pencil of order n d where the state-specific theory solves n of order
  d. Its diagonal elements are each root's classes, its totals C, and
  H_eff and its eigensolve are QD's step 4.
- **What it holds** beyond QD's: every ordered pair's RDMs, n (n − 1)
  (n_act² + n_act⁴ + 3 n_act⁶), and the solve's scratch
  (`pc::uniform_scratch`, about eleven (n d)² for d at most n_act³, each
  kind capped at `WALK_BYTES` but never under a batch of one), all
  declared in `mem_budget`'s layout.
- **What it costs** is [`measured/nevpt2.md`](measured/nevpt2.md)'s,
  the uniform space's entry, stage by stage on one RTX 3080 at PSB3's
  CAS(6,6) SA-3 and L-RSB's CAS(12,12) SA-3.
- **Its poles.** A mode with a round-off numerator (one built on another
  root may sit on a pole) is skipped by the pole check and in C.
- **It is the energy, `[gradient]`, `[nac]` and `[hessian]`**
  ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The QD Hessian").
  `perturbers = "uniform"` needs `contraction = "pc"` and
  `quasi_degenerate = true`.

On PSB3's loops the binary's uniform energies match the prototype's to
1.4e-7 hartree; the fitted misfit falls from 1.2e-4 to 1.5e-9 (#4686).

**At one root** `make_transition` is `make` and the uniform couplings are
the class energies, to rounding. Their reverses agree to `ε d² κ^½` of
⟨bars, d⟩'s largest term, κ the kept metric's condition: the uniform
reverse takes S's bar unsymmetrized, and a near-null kept mode's column
of U is κ^½ long.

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
state-specific, QD and uniform alike. They leave the six classes with a core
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

## Natural auxiliary functions

`naf_threshold = t` walks the classes over fewer auxiliary functions, for
an energy alone:

- **W_PQ = Σ_pq B^P_pq B^Q_pq**, over the pairs the classes read: active
  and active, core and active, active and virtual, core and virtual, each
  pair in both its orders. It is unscaled, its eigenvalues in hartree.
- **Each block becomes VᵀB**, V the eigenvectors of W at t or above: one
  projection for every class, made once the blocks stand, for QD once and
  state-specific once a root. At t = 0 every function is kept and the
  blocks only turn, so the energies are the whole set's.
- **What stays over the whole set**: the CASSCF, every J and K, F^I and
  h2e, the Hamiltonian the CI vectors, f3ca and f3ac are made with. Every
  perturber integral is over the projected B, `h1e_v_sr`'s Σ_b (rb|ba)
  among them.
- **The threshold**: 1e-3 is the one measured, 1e-4 the cautious one
  ([`measured/nevpt2.md`](measured/nevpt2.md), "Natural auxiliary
  functions"). The error grows with the molecule.
- **It has no response**, so it is refused beside every derivative, and a
  threshold that keeps no function is the step's `InvalidConfig`.

## Open shells

Every root of the reference has the molecule's spin, N_α − N_β = 2S
([`casscf.md`](casscf.md), "The CI"), and every statement on this page
holds over spin-summed RDMs: the class formulas are spin-free, and `rdm3`
and `trans_rdm3` take any N_α and N_β. The C++ tree never ran an open
shell (its step refused N_α ≠ N_β), so the open-shell references, a
doublet and a triplet, state-specific and QD, are the only check the
open-shell path has (#3275, #3285, #3710). **Nothing from the orbitals
on changes**: F^I's J/K call is over the spin-summed γ, F^A is the same
two gemvs, the core and virtuals are canonicalized over F^I + F^A(γ_r)
(QD's over F^I + F^A(Σ w_r γ_r)) whatever the SCF's start, and the RDMs
come from the CI vectors over the (N_α, N_β) string sets the reference
solved in. `[nevpt2]` takes an open shell over `[casscf]` and `[casci]`
alike, and so do `[gradient]` (#3335) and `[nac]` (#3337) beside it.
The references, by case (`mrpt/gpu/tests/data/README.md`):

| Case | Reference | Held by |
|---|---|---|
| The water cation's doublet, cc-pVDZ CAS(5,4), state-specific | `nevpt2/h2o_cation_ccpvdz_cas54` | the layer's tests (#3285); `mrpt/gpu/tests/device/nevpt2_open_shell_device.rs`, SC and PC from `scf.json`'s DF-ROHF; `steps/tests/device/nevpt2_device.rs`, PC from the config, the step's chain run |
| Methylene's triplet, cc-pVDZ CAS(6,5), state-specific | `nevpt2/ch2_triplet_ccpvdz_cas65` | the layer's tests; `nevpt2_open_shell_device.rs`, SC and PC |
| The skew water cation's SA-3 doublets, STO-3G | `qd_nevpt2/h2o_skew_cation_sto3g_sa3` | the layer's couplings; `nevpt2_open_shell_device.rs`, SC's and PC's QD energies and states |
| Methylene's SA-3 triplets, STO-3G | `qd_nevpt2/ch2_triplet_sto3g_sa3` | the layer's couplings; `nevpt2_open_shell_device.rs`, SC's and PC's QD |

The open shells are held over `[casscf]` alone: no CASCI-over-ROHF
reference is committed, and past its reference a `[casci]`'s run is the
same `nevpt2::state` body. A mixed-spin effective Hamiltonian is out of
scope.

## Where it runs and what it holds

The MO blocks' transforms and F^I's J/K call are the SCF manager's, over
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
scratch is under `WALK_BYTES` (`mrpt/gpu/src/nevpt2/state.rs`), 1 GiB of
each kind, as a small molecule's is (water's, a CAS(10,10) of
decapentaene's), and otherwise walks them the widest batch under it,
never under one row's. **The bound stands, a fixed constant and no
key**: it bounds the step's scratch, not its time, since the walk's time
is flat past it (gly5's walk is 4.89 s at 4 GiB, 4.95 s at 1 GiB and
5.32 s at 256 MiB, [`measured/nevpt2.md`](measured/nevpt2.md),
"Measured"), as [`memory.md`](memory.md), "Batched
only", has width stop mattering early; a test forces batches through
`Batch::Width`, not a key.

What the step holds besides the manager's own, each a function of
(n_aux, n_core, n_act, n_virt, `nroots`) declared in `mem_budget`'s
scratch layout ([`memory.md`](memory.md), "Step scratch"):

| Held on gpu0 | Size |
|---|---|
| The MO blocks | n_aux (n_act² + n_core n_act + n_virt n_act), n_core the correlated core: B_aa, B_ca and B_va whole. B_cv and B_vc stay on the pinned host end the transform leaves B_cv on (n_aux n_core n_virt, pinned). The walks stream them through two slots, a run of X's rows and a tile of Y's at a time; the two slots are together the tile cap (`tile_mib`), and each holds its block whole where the block is under half of it (`fb_mrpt::integrals::Streamed`) |
| h2e | n_act⁴ |
| The one-electron blocks, F, R and C_r | a few n_mo² and n_ao n_mo, and the canonicalization's `syevd` work |
| dm1, dm2; dm3, f3ca, f3ac | n_act², n_act⁴; n_act⁶ each |
| `rdm3`'s scratch | 2 n_act² r + 2 n_act² C(n_act, ⌊n_act/2⌋) + 3 n_act² P + n_act² + 2 n_act⁴ + width (3 n_act² + P), P = n_act² (n_act² + 1) / 2 the pair wedge's rows: Φ and Φ̃ of r rows, the spin-swap triangle's m (m + 1) / 2 over n_det = m² where the roots are even (N_α = N_β, `Reference::parity_of`) and every determinant's elsewhere, the pair indices, Out, dm1, dm2 and fdm2 fixed (0.95 GiB at CAS(12,12) folded, 1.87 GiB not), then the tile, width the widest tile of determinants under the tile cap (`tile_mib`, [`nevpt2_gradient.md`](nevpt2_gradient.md), "What it holds"), never under one determinant, at most every one: 6 271 determinants at CAS(10,10), 3 086 at CAS(12,12). It is the front of the class walk's scratch, which `rdm3` leaves before a walk begins, so the walk's span is the larger of the two; QD's `trans_rdm3` tiles there too, and one cap governs every `rdm3` call of the step |
| The intermediates | n_act⁶ at most two at once, and their n_act⁴ |
| A class's walk | its slabs at its width (two for Sir and Srsi), the gemm's product and the tables; Srsi's whole (v, v, c) tables |
| PC's solve | d × d S, K, V, X, U and T, d at most n_act³, through its class's walk |
| With `naf_threshold` | W, n_aux², and its eigensolve's work. The count kept is not known when the plan is made, so nothing else shrinks |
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
| `perturbers` | `"state_specific"` | QD's perturber space: `"state_specific"`, each root's own, or `"uniform"`, one for every root ("The uniform perturber space") |
| `frozen_core` | `false` | As `[mp2] frozen_core` ([`mp2.md`](mp2.md), "Config"): `true` the chemical core, `false` none, a count the lowest that many core orbitals |
| `naf_threshold` | unset | The least eigenvalue, in hartree, of the natural auxiliary functions the classes keep ("Natural auxiliary functions"); unset, the whole fitting set |
| `tile_mib` | 256 | The tile cap in MiB of every NEVPT2 step's RDM tiles, aux batches and streamed slots ([`nevpt2_gradient.md`](nevpt2_gradient.md), "What it holds"); a card's measured value is set here |

Setup refuses, before anything is allocated: `[eri] mode =
"conventional"`, `Unsupported` naming the key, when the config is read
and before any SCF runs; both `[casscf]` and `[casci]`, or neither; an
unknown `contraction`; `quasi_degenerate` beside `[casci]`, naming both
keys, or over fewer than two roots; `perturbers = "uniform"` with
`contraction = "sc"` or without `quasi_degenerate`, naming both keys; an unknown `perturbers`; a `frozen_core` past the
reference's core; a `naf_threshold` that is negative or not finite, or
beside `[gradient]`, `[hessian]`, `[cubic]`, `[nac]` or `load = true`,
naming both; a `tile_mib` of zero; and an unknown key.

## What a run writes

Each file and its load are [`step_files.md`](step_files.md)'s. The
state-specific run writes `nevpt2.json`: the contraction,
`frozen_core` resolved to a count, and per root its reference energy, its
eight classes in PySCF's order (each its energy beside SC's `norm` or
PC's `dropped`), their sum and the total; a load reads it all back.
With `quasi_degenerate` the roots' entries are the diagonal, each root's
classes on the shared orbitals, and `quasi_degenerate` beside them holds
`effective_hamiltonian` by rows, `energies` (its eigenvalues ascending)
and `vectors` (its eigenvectors, one list over the roots each, signed so
its largest-magnitude component is positive). With `perturbers =
"uniform"` the record says so, `"perturbers": "uniform"`, and a load
refuses a record of the other space. With `naf_threshold` the record holds
it, and every load refuses that record.

**The step** is `fb_steps::Nevpt2Step`, the run's method over a
`[casscf]`: it reads the manager, H and the CASSCF's canonical C and CI
vectors, and hands them to `fb_mrpt::nevpt2::state`, which wires "The
state-specific result" root by root. F^I's J/K call is taken once, by `fock::build`
over the first root's RDMs, and each root's F^A is two gemvs over the
active-space integrals' ppaa and papa. A class walk's scratch is the
whole walk's, capped at 1 GiB of each kind and never under one row's, so
`Batch::Budget` fits the widest batch it holds. It takes an open shell
("Open shells"), its string sets the reference's (N_α, N_β), and so
do `[gradient]` and `[nac]` beside it. Over a
`[casci]` the step reads C, the CI vectors and the roots'
energies from `CasciOutput`, which keeps them on gpu0 at the step's
request (`KeepReference`); `casscf` and `casci` are each an optional
read of the step, planned by which table the config writes, so the run's
method is NEVPT2 over either. A `[casci]` that loads is refused: its
files hold no CI vectors. `frozen_core` resolves once to a
count, reported in the run's lines and `nevpt2.json`. With
`quasi_degenerate` the same body canonicalizes once over F^I +
F^A(Σ w_r γ_r) at `CasscfOutput::weights`, the converged ones of fixed
and dynamic weights alike, holds every root's RDMs, and calls the
couplings' diagonal once and each pair's with the kets passed back;
H_eff's eigensolve is one `syevd` on gpu0. Its eigenvectors' components
are over the reference's roots, whose CI phases are the solver's, so a
comparison across codes holds them by magnitude.

Each stage is one of the step's own scopes, named in the first column of
[`measured/nevpt2.md`](measured/nevpt2.md)'s tables: `integrals` and
`root` at the top, and with QD `couplings`; under a root its stages,
each a `Scope::end` over gpu0's stream, `rdms` (`rdm12`, then dm2 and
`rdm3`), `fock` (F, the canonicalization and the one-electron blocks),
`mo blocks` (the MO blocks, h2e and the `h1e_v_sr` contraction, and with
`naf_threshold` the projection's `naf`) and,
state-specific, `classes`; under `couplings` the `diagonal` and the
`pairs`, a pair's `transition rdms` and `transition walks`; and PC's
`solve` of each class under the walk that calls it. With `perturbers =
"uniform"`, under `couplings` every ordered pair's `transition rdms`
and the `uniform` solve, a class's `stack` (each pair's intermediates
into the stacked S, A, B and S₁), `solve` (the stacked pencil, every
root's T and t1) and `walk`
(`steps/tests/device/nevpt2_scopes_device.rs` keeps them).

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
`mrpt/gpu/tests/data/README.md`'s `nevpt2/` and `qd_nevpt2/`), each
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
| Sr and Srs under a frozen core; uniform Sijrs | unfrozen; state-specific | 1e-12 | they carry no core index, it no active one |
| QD energies; eigenvectors | the goldens | 1e-7 hartree; 1e-6 | the energies' bar over the smallest gap |
| Open shells, per class; QD couplings | PySCF and block2; the brute force | 1e-7 hartree; 1e-10 | as closed shells |
| The uniform H_eff, from the golden RDMs | `tools/emit/qd_nevpt2_uniform_reference.py`'s | 1e-10 hartree | the same arithmetic |
| The uniform QD energies at dynamic weights, from a config | the same | 1e-7 hartree | as QD's |
| The uniform QD energies at PSB3's point, from a config | the prototype's (`experimental/invariant_nevpt2/results/rotation.csv`, θ = 0) | 1e-6 hartree | two SA-CASSCF convergences at `conv_tol_grad` 1e-8, each energy's error second order in its orbital gradient, and the pair's mixing, which moves the state-specific energies at a 3e-7 gap, a rotation the uniform ones are invariant to |

**N₂'s SC Srs is not a number at 1e-7.** N₂'s degenerate π virtuals are
split arbitrarily by the canonicalization, a `syevd` over a Fock whose
rounding moves from run to run, where the goldens split them by irrep.
PC is invariant to the split (each class's pencil is congruent under
it), and so is every SC class but Srs, which is contracted per virtual
pair: it moves 2.6e-8 to 7.4e-8 hartree with the split, over seven runs
on an A6000. So the step's tests hold N₂'s SC classes but Srs, and not
its SC total, and hold SC whole, every class and the total, on water,
which has no degenerate orbital (`mrpt/gpu/tests/device/nevpt2_device.rs`'s
module page).

## Out of scope

Multi-GPU walks and B's blocks on the host; the conventional ERI; a
mixed-spin effective Hamiltonian; a raised PC floor and its key; and
every derivative: the reverse passes, the nuclear gradient, the
derivative coupling, the tangents and the Hessian-vector products, which
the derivative milestones build over "What the derivative milestones
read" (#3307).
