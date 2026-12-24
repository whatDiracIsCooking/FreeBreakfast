# icMRCCSD: the proposed design text

This is the text milestone 115 proposes for `docs/ic_mr_ccsd.md`, in
[`docs/caspt2.md`](../../../docs/caspt2.md)'s form. **`docs/` is not edited
here**: the port's first issue lands it, with its rows in the register. The
measured numbers behind the decisions are [`verdict.md`](verdict.md)'s, and
the equations are derived and checked in [`ic_mr_ccsd.md`](ic_mr_ccsd.md).
Everything below the line is the page.

---

# Rust rebuild: the icMRCCSD energy

This page is the design of record for `[icmrccsd]`: internally contracted
multireference coupled cluster with singles and doubles, of one singlet
root of a `[casscf]` or a `[casci]`, with the reference's CI vector relaxed,
over the density fitting of the SCF's `EriManager`, on gpu0. It is a new
derivation: no `cpp-final` module is ported. Its prototype, and the
derivation this page's equations are taken from, is
`experimental/ic_mr_ccsd/`.

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which crate | A module of `fb-mcscf`, `fb_mcscf::icmrccsd` (`mcscf/gpu/src/icmrccsd/`), safe Rust. New active-space kernels are `fb-ci`'s, the permute and the contraction `fb-recipes`' | `fb_mcscf::caspt2`'s link footprint, `unsafe` status and dependents, so no crate boundary has a reason ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| The state | \|Ψ⟩ = e^T \|0⟩, one closed-shell-parity singlet, c relaxed in H_eff | Without the relaxation the energy depends on where c came from, and FCI is not reached for two electrons |
| The operators | The singles and CASPT2's eight doubles classes, spin-free, normal-ordered to the true vacuum, T over the full redundant label range | The generalised-normal-ordered doubles are the same T, and the plain ones need no shift in the equations |
| The redundancy | A sequential orthogonalisation, singles first, each double projected off its partner single | The method is size-consistent with the plain operators only through that projection |
| The cut | The metric of the doubles normal-ordered to \|0⟩, absolute: kept over 2η, η = 1e-4. The scale and η are one choice | Only this cut is size-consistent by construction, and with this η it has the smallest kinks tried. It was tried on one curve in one basis, and the kinks remain |
| The commutator order | 2 for the residual, 2 for the energy and H_eff | The lowest pair under 1e-4 hartree of the exact order on every case tried. 1e-5 needs the residual's third commutator, which is not built |
| The equations | Generated: a committed list of terms, regrouped into a committed plan of pairwise products that one executor runs | Tens of thousands of terms; none is written by hand, and the plan's reader is the same for the residual, the metric and H_eff |
| The RDMs | Γ1 to Γ5, normal-ordered, Γ4 and Γ5 held whole on gpu0 | The simplest build and the fewest products. No term needs them whole, so a contracted build can replace them past seven or eight active orbitals |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused when the config is read | Every correlated method uses the ERI of the preceding SCF ([`mp2.md`](mp2.md), "The energy") |
| Where it runs | gpu0, the manager's transforms aside; amplitudes resident; not split | As CASPT2 ([`caspt2.md`](caspt2.md), "Where it runs and what it holds") |
| Frozen core | `frozen_core`, spelled as `[mp2]`'s | One spelling for every correlated method |
| What is built | The energy alone, of one state | |
| Layouts | Row-major, the last index fastest | The tree's tensor convention |

## The module and its edges

`fb_mcscf::icmrccsd` knows nothing of a step and allocates nothing: its
caller's scratch, sized by its own functions from the counts alone. Its
modules:

- **`plan`**: the committed plans (`residual`, `heff`, `metric`),
  their reader, and the executor over tensors on gpu0.
- **`blocks`**: h and g's blocks from the reference's (h, B), and the walks
  over the ones that are not held.
- **`basis`**: the metric, its cut, X, and the maps between raw and
  orthogonal amplitudes.
- **`solve`**: the preconditioner, the amplitudes at a fixed c, and the
  macro-loop over c.
- **`state`**: the body of `[icmrccsd]`, frozen core and layout.

What it reads of others: `fb-ci`'s `rdm` (Γ1 to Γ5) and its many-body
operator on a CI vector; `fb_mcscf::nevpt2::integrals`' MO blocks of B and
its `fock`; `fb-recipes`' `einsum`, `diis` and nonsymmetric Davidson. The
plans come from `tools/emit/icmrccsd_terms.py`, run by hand.

## Conventions and layouts

**Indices**: i, j, k, l core; t to y active; a, b, r, s virtual; p, q any.
N electrons in n_act active orbitals. **H** is over the correlated orbitals,
the frozen ones folded into h and a constant:

```text
H = Σ_pq h_pq E_pq + 1/2 Σ_pqrs (pq|rs) (E_pq E_rs − δ_qr E_ps)
e^{pq}_{rs} = E_pr E_qs − δ_qr E_ps          (e^{pq}_{rs})† = e^{rs}_{pq}
```

**The RDMs are normal-ordered**, unlike CASPT2's generator products:
Γn[p1,q1,…,pn,qn] = ⟨0|e^{p1…pn}_{q1…qn}|0⟩, spin-summed, labels
interleaved, row-major; symmetric in its pairs, and under p_k ↔ q_k for all
k at once; zero past N. Only over these do the commutators' disconnected
pieces cancel, and only so is the rank bounded as below.

**Amplitudes** have the class's label shape. T is over every label once,
with no 1/2, and `Sijrs`, `Srs` and `Sij` are kept symmetric under the swap
that names one operator twice: `Sijrs`'s t[i,j,r,s] is half of closed-shell
CCSD's t_ij^rs.

## The classes

| Class | τ | Shape | w | Partner single |
|---|---|---|---|---|
| `ia` | E_ai | (c, v) | 2 | |
| `it` | E_ti | (c, a) | 1 | |
| `at` | E_at | (v, a) | 1 | |
| Sijrs | e^{rs}_{ij} | (c, c, v, v) | 4 | |
| Sijr | e^{tr}_{ij} | (c, c, v, a) | 3 | |
| Srsi | e^{rs}_{it} | (v, v, c, a) | 3 | |
| Srs | e^{rs}_{tu} | (v, v, a, a) | 2 | |
| Sij | e^{tu}_{ij} | (c, c, a, a) | 2 | |
| Sir | e^{rt}_{iu}, e^{tr}_{iu} | (c, v, 2, a, a) | 2 | `ia` |
| Sr | e^{ru}_{tv} = E_rt E_uv − δ_tu E_rv | (v, a, a, a) | 1 | `at` |
| Si | e^{tu}_{iv} | (c, a, a, a) | 1 | `it` |

w counts the core holes and virtual electrons a class makes. Every class
but Sr is CASPT2's function ([`caspt2.md`](caspt2.md), "The classes"). No
operator is internal: the relaxation of c does that work.

## The metric and its cut

S_ρσ = ⟨0|τ_ρ† τ_σ|0⟩ is block-diagonal over the external labels, joins two
classes only where one is the other's partner single, and depends on the
external labels only through i = j and r = s. So one block a class and a
coincidence pattern is all of it, of order n_act³ at most (plus n_act).

1. A single's S11 is diagonalised, its eigenvalues over the cut kept: X1.
2. A double's S22 is replaced by the Schur complement off the kept singles,
   S̃22 = S22 − S21 X1 X1ᵀ S12, diagonalised and cut: X2. A kept double
   carries a singles part.

**The cut is absolute and over the shifted doubles**: a function is kept when
its eigenvalue is over 2η, in every class. Before step 2 the doubles of the
three classes with a partner single are replaced by their form normal-ordered
to |0⟩, τ̃_d = τ_d + Σ_s τ_s G_sd, at the same external labels, with γ = Γ1:

| Class | τ̃ |
|---|---|
| Sir, k = 0 | e^{rt}_{iu} − γ_tu E_ri |
| Sir, k = 1 | e^{tr}_{iu} + ½ γ_tu E_ri |
| Si | e^{tu}_{iv} − γ_uv E_ti + ½ γ_tv E_ui |
| Sr | e^{ru}_{tv} − γ_uv E_rt + ½ γ_ut E_rv |

This is a step of the basis alone. X is taken back to the plain operators, a
raw single's part gaining Σ_d G_sd times the double's, so T and the equations
stay plain. The shift changes what is kept, not the span of what is kept
together: with every single kept, S̃22 is the plain one's. It holds for a
singlet.

**Why so.** The plain S22 has γ_tu γ_vw in it and grows with every occupied
active orbital, so a cut relative to its largest eigenvalue can drop
functions in a pair of molecules that it keeps in each alone. The shifted
one's spectrum in A and B together is A's and B's, and an absolute cut keeps
the same.

**η is not to be moved without its scale.** η = 1e-4 here and 1e-5 relative
to the plain S22 are about the same cut; 1e-4 there drops functions that
matter, and 1e-5 here keeps one with a pole on water's stretch.

**The energy is not smooth.** A function that crosses the cut moves it, by
some 1e-5 hartree on the one curve tried, and a kept function whose
eigenvalue nears zero is a pole. The kept counts and the eigenvalues next to
the cut are in the result for that reason.

R̃ = Xᵀ R takes a raw residual to the orthogonal basis, t = X t̃ amplitudes
back, and t̃ = Xᵀ S t carries amplitudes into the basis of another c.

## The equations

With H̄ = H + [H, T] + ½ [[H, T], T]:

```text
E       = ⟨0| H̄ |0⟩
R_ρ     = ⟨0| τ_ρ† H̄ |0⟩,   Xᵀ R = 0
H_eff c = E c,   H_eff = P_CAS H̄ P_CAS
```

one order everywhere, so that at convergence the eigenvalue and the
expectation value agree. H_eff is not symmetric. It is a scalar and one- to
four-body active operators, W_n[p1,q1,…] over e_n, applied to a CI vector.
**The energy is c · H_eff c**, so it needs no terms, and no Γ, of its own.

A term of the residual on class ρ at order n needs an RDM of rank at most
4 + n − w_ρ: 5 at order 2, in Sr and Si alone.

**The energy is not CCSD's at n_act = 0**, whose series ends at the fourth
commutator: the port's exact limits are the prototype's own numbers at
order 2, not PySCF's CCSD.

## The plan

`tools/emit/icmrccsd_terms.py` derives the terms by the spin-free algebra
(products of generators, commutators, contraction to Γ) and writes the plan:
terms that share a tensor on the same labels are summed over the rest of
their factors first and multiplied by it once. A line is one product, a
sum of partial results or a permuted add; a partial result without
amplitudes is marked as made once a vector. The grouping is fixed when the
plan is written, at stated sizes; a space of length zero drops the lines
that have it, and a rank past N drops its Γ.

**g** enters by blocks. Those with at most two virtual labels are held,
made of B once an orbital set. Those with three or four are never made: the
plan has them as B Bᵀ, a product through the auxiliary label where that is
cheaper, and the ladder (ra|sb) t_ij^ab a batch of r at a time.

## The solve

**The amplitudes**, at a fixed c, from zero or from projected ones:

1. R̃; stop at ‖R̃‖ < the tolerance.
2. t̃ ← t̃ − R̃_k / max(d_k, 0.1), d_k = ⟨τ̃_k† F τ̃_k⟩ − ⟨F⟩.
3. DIIS over the last eight vectors, the error R̃_k / D_k.

F is the generalised Fock of the reference (`fock`'s). d_k is the external
diagonals plus one number a kept function of a block, and needs no RDM over
the metric's: S is quadratic in c, so the term beyond the commutator's is
the difference of two metrics at c ± (F − ⟨F⟩)c. **It is not the
commutator's diagonal**: with that the prototype's CAS(4,4) diverges.

**The macro-loop**: X, F and D at c; the amplitudes to a tolerance of a
hundredth of c's last step, no lower than `tolerance`; H_eff's right
eigenvector of largest overlap with c; the next c by DIIS over the last three.
It stops when the energy and the eigenvalue agree, c stands still and ‖R̃‖ is
down, by `tolerance`. The amplitudes start at zero, c at the CAS root. Running
out of iterations, a complex root and a residual that is not finite are
`Numerical` errors, naming which.

The equations may have more than one solution: with a far smaller η the
prototype converged to what looks like another one on water's stretch. A
converged residual does not say which was found; along a curve the energy
itself, the kept counts and c's overlap have to be read.

## The reference

One root of a `[casscf]` or a `[casci]`, `root`, of a state average or not:
C, its CI vector, the string sets and the (n_core, n_act) split. N_α = N_β
and ⟨S²⟩ = 0; anything else is `Unsupported`, naming the root and its ⟨S²⟩.
c moves from the reference's, so the reference is left untouched, and the
total is icMRCCSD's own ⟨0|H̄|0⟩ and not a correction to the root's.

The energy is invariant to rotations within the core, active and virtual
orbitals, c carried along, while no metric eigenvalue is at the cut. The
orbitals are the reference's as they stand; the core and virtuals are made
canonical for the preconditioner alone.

## Frozen core

As CASPT2's: the lowest n_f canonical core orbitals enter through h, which
is then their closed-shell field's, and the constant.

## Where it runs and what it holds

gpu0, declared in `mem_budget`'s layout from the counts alone:

| Held | Size in doubles |
|---|---|
| Γ1 to Γ3; Γ4; Γ5 | n_act² + n_act⁴ + n_act⁶; n_act⁸; n_act¹⁰ |
| W1 to W4 | as Γ1 to Γ4 |
| B's blocks, every pair | n_aux n_mo² |
| g's blocks of at most two virtual labels | at most about n_core² n_virt² each |
| The amplitudes and the residual, raw and orthogonal | the classes' shapes, n_core² n_virt² the largest |
| DIIS | sixteen orthogonal vectors |
| The plan's partial results | the plan's own high-water mark at the counts |
| The metric's blocks, X | (n_act³ + n_act)² at most |

Γ5 is 0.48 GB at six active orbitals, 2.3 GB at seven, 8.6 GB at eight and
80 GB at ten: it sets the largest active space. A run that does not fit is
refused by the budget with the bytes it needs, before anything is allocated.

## Config

| Key | Default | Meaning |
|---|---|---|
| `root` | `0` | The reference's root |
| `eta` | `1e-4` | The metric's cut: a function is kept over 2η, absolute ("The metric and its cut") |
| `frozen_core` | `false` | As `[mp2] frozen_core` |
| `tolerance` | `1e-10` | ‖R̃‖ and, in hartree, the energy against the eigenvalue; c's step is held to a hundred times it |
| `max_iterations` | `50` | Macro-iterations |

The commutator order is no key until a second one is worth having. Setup
refuses, each naming its key: `[eri] mode = "conventional"`; both references
or neither; a `root` the reference does not have; an open shell; an `eta`
not in (0, 1); a `frozen_core` past the core; an unknown key.

## What a run writes

`icmrccsd.json`: the root, η, the frozen count, the energy, the eigenvalue,
the reference's own energy, the kept functions by class with the metric
eigenvalues next to the cut on either side, the overlap of the relaxed c
with the reference's, and each macro-iteration's energy, step and residual.
**The kept counts are part of the result**: two energies along a curve
compare only where they agree.

## The references

`tools/emit/icmrccsd_reference.py` carries the prototype's determinant
oracle, which has no RDM and no generated term in it, and writes
`mcscf/gpu/tests/data/icmrccsd/`. Its cases, all in at most 3e5
determinants:

| Case | What it covers |
|---|---|
| Random h, g, c and amplitudes, CAS(4,4) and CAS(6,4) on (2, 4, 3) | Each equation alone; CAS(6,4) because Γ5 is zero at four electrons |
| The same with no core, no virtual or no active orbital | The empty classes |
| Water 6-31G, CAS(2,2), O 1s frozen | The smallest whole solve |
| Water 6-31G, CAS(4,4), at the CASSCF's minimum | The largest carried; the prototype's `h2o_631g_cas44` is a saddle and is not |
| The same, orbitals and c rotated at random | A reference that is not stationary |
| LiH stretched, 6-31G, CAS(2,2) | A c that relaxes |
| Water at CAS(0,0) | One determinant: one macro-iteration |
| Water stretched to twice its bond, CAS(4,4) | Strong correlation |

For two electrons with no core the exact order is FCI; at order 2 that is
the generator's own gate, run at the exact order, not the port's.

## The bars

| What | Against | Bar | Why |
|---|---|---|---|
| Γ4, Γ5 | PySCF's dm4 reordered; the oracle's Γ5 | 1e-12 | one gemm's sums |
| The many-body operator on a vector | the oracle's dense matrix | 1e-12 relative | the same |
| Each metric block | the oracle | 1e-10 | the same sums |
| XᵀSX = 1; kept singles against kept doubles | itself | 1e-8 | rounding over the least kept eigenvalue |
| The residual, class by class, at random inputs | the oracle at order 2 | 1e-10 of the class's norm | tens of thousands of sums |
| H_eff c, and the energy from it | the oracle at order 2 | 1e-10 relative | the same |
| A batch width against the widest | itself | 1e-12 relative | the sums reassociate |
| The amplitudes at a fixed c | the goldens, equal kept counts | 1e-8 hartree | the residual's tolerance |
| The relaxed energy, frozen core or not | the goldens, equal kept counts | 1e-8 hartree | the loop's stopping rules |
| An active rotation | unrotated | 1e-7 hartree | the cut's kept range |
| A step from a config | the crate's own result | 1e-10 hartree | the wrapper adds nothing |

There is no outside program's number in this table, and none was used by
the prototype.

## Out of scope

The third commutator of the residual; open shells; several states and any
multistate form; triples; every derivative; the conventional ERI; multi-GPU
and streamed amplitudes; contracted Γ4 and Γ5; an active space whose Γ5 does
not fit.
