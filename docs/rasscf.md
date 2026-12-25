# Rust rebuild: the RASCI and RASSCF energies

This page is the design of record for `[rasci]` and `[rasscf]`: the CI
over a restricted active space at the SCF's orbitals, and the two-step,
state-specific or state-averaged RASSCF that optimizes the orbitals and
the CI of `nroots` roots over that space until the weighted energy is
stationary in both, each over the density fitting of the SCF's
`EriManager`. It is written before its milestone, as
[`casscf.md`](casscf.md) was, and is that page with one change: the
active space is split into three subspaces and the determinants are
restricted by them. Everything this page does not restate, the loop, its
CI schedule, the CI-relaxed Hessian, the step over TRAH, the energy at
fixed orbitals, is [`casscf.md`](casscf.md)'s as written there. The page
keeps what spans the pieces: the decisions, the space and its layout,
the pairs, the refusals, the config, the references and the bars. Each
piece's own spec is its rustdoc page
([`design.md`](design.md), "Where a design lives"). Each rule it states
has a row in [`rules/mcscf.md`](rules/mcscf.md), "RASCI and RASSCF", naming its check.
Where a milestone issue and this page disagree, the page holds.

## The decisions

| Question | Decision | Why |
|---|---|---|
| Where the determinant space lives | `fb-ci`, generalised in place: `StringSet` ordered by class, a CI vector the concatenation of class-pair blocks; a CAS is the one-class, one-block case, its order, layout and numbers unchanged. No parallel RAS type beside `StringSet`, `Sigma`, `Solver` or `rdm12` | The restriction changes which determinants exist and where each lives, which the kernels read: the sigma's gathers, the RDMs', S²'s. Those launches are `fb-ci`'s, the one crate of the two that holds `unsafe` and a kernel library. A second set of types would be a second copy of every launch, and a CAS's path the one-block case keeps the CASSCF's tests as the RAS's regression |
| Where the orbital side lives | `fb_mcscf::ras`, a module of `fb-mcscf`: the spec, its refusals and the active subspaces `Pairs` packs | `fb-mcscf` forbids `unsafe` and launches no kernel ([`casscf.md`](casscf.md), "The two crates"), so it can hold what is plain integers and checks, and nothing that indexes a device vector. The spec hands `fb-ci` the numbers its restricted sets take; `fb-ci` never sees the spec, a config key or a pair |
| Which crates | No new crate | The RAS code has the CASSCF's link footprint, `unsafe` status and dependents in both crates, so no boundary has a reason ([`testing.md`](testing.md), "Selection: the workspace graph is the selection graph") |
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused | The CASSCF's ([`casscf.md`](casscf.md), "The decisions") |
| Where the CI runs | gpu0, fp64 alone | The CASSCF's: the space is smaller than the CAS it restricts, so there is still nothing to split |
| The layout over several blocks | The full one alone; `Layout::Symmetric` over a space of more than one block is a caller's error | The symmetric layout packs one square block's triangle; over several blocks the string swap maps block (a, b) onto (b, a), which is a pairing of blocks the packing does not have. It halves a singlet's sigma, which a RAS space, already smaller than its CAS, does not need. A CAS keeps it where it is used today |
| The CI response's spin over several blocks | The CI-relaxed Hessian's response over a space of more than one block carries the CI solver's penalty λ (S² − S(S+1)) after its sigma (`fb_ci::solver::penalize`, the solve's own λ = 1 hartree): its operator `P (H₀ − E_r) P`, the roots' residuals off them and the coupled product's CI rows. A CAS's response, the symmetric layout's or the full one's over `N_α ≠ N_β`, is unchanged | The full layout holds every spin of the sector, where the CASSCF's symmetric layout kept a singlet's response out of the triplets: with a triplet below an averaged root and a preconditioner that is not spin-free the operator is indefinite (#4556: at `nh3_631g_ras121_sa2`'s SCF orbitals, root 1 at −55.871 hartree, the response's `pcg` met `p·Ap = −6.9e-12`). The roots are of spin S and H′ keeps spin, so the response's solution is unchanged, and the penalty lifts every higher spin by at least 2λ: the operator is positive off the roots when they are the sector's lowest of spin S |
| The lower limit | `min_holes`, a limit on RAS1's holes from below, α and β together, 0 by default: a filter on the same class pairs, no shift of the Hamiltonian and no new string set. 1 is OpenMolcas's HEXS, 2 its DEXS | Both limits read a string's class alone, so the space stays a list of blocks and every launch over a block table is unchanged. It is what OpenMolcas computes: the core-excited roots agree within 4.7e-9 hartree (`experimental/ras/hexs`, its README's "The verdict") |
| The 1s in a RASSCF over a core hole | Held: `hold_ras1 = true` leaves every pair of RAS1's orbitals out of the minimization, and `[rasscf]` with `min_holes` above 0 is refused without it | The projection fixes how many electrons RAS1 holds, not which orbital it is. Relaxed, the minimum has the 1s doubly occupied in the core and the hole in an orbital of 2s and 3s functions, 14.6 to 19.5 hartree lower, and the point that keeps the hole is a saddle of index 4. Holding costs 0.16 to 0.40 eV on an absolute position |
| The extended space under a lower limit | `min_holes − 1` below as `max_holes + 1` above, for the sigma and every RDM the tree reads | Each is exact there and at no smaller reach; at `min_holes = 1` it is the extended space of no lower limit |
| The orbital step | The CASSCF's, over `Pairs` with the inter-subspace active pairs | A rotation across subspaces changes the energy once the space is restricted; one within a subspace still does not |

## The space

**The subspaces.** `ras = [n1, n2, n3]` splits the n_cas = n1 + n2 + n3
active orbitals, in their order, into RAS1 [0, n1), RAS2 [n1, n1 + n2) and
RAS3 [n1 + n2, n_cas), active indices. A determinant is in the space when
RAS1 has at least `min_holes` and at most `max_holes` holes and RAS3 at
most `max_electrons` electrons, α and β together; RAS2 is unrestricted.
`min_holes` is 0 where it is not given. With RAS1 the core orbitals of one
atom, `min_holes = 1` takes out every determinant with a full core, and
the lowest roots are the core-excited states: the core-valence separation
of a RAS wavefunction (HEXS; at 2 holes DEXS). The limit is on RAS1 only.

**The class of a string.** A string of one spin has h holes in RAS1 (n1
less its electrons there) and e electrons in RAS3; (h, e) is its class.
The strings of one spin are ordered by class, the classes ascending in
(h, e), h major, and lexically within a class, in `cistring`'s order
restricted to the class ([`casscf.md`](casscf.md), "Orbitals, pairs and
conventions"). Each class has a first address and a count, and `address`
is over that order. The set built is the extended space's (below): every
string of a class some determinant of it can take. A CAS is one class, (0, 0)
with n1 = n3 = 0, whose order is `cistring`'s: `StringSet::new` is that
case and gives exactly what it gives today. A lower limit changes no
string set: a string with fewer holes than `min_holes` still pairs with
one that has more, and the extended space reads the strings of the pairs
left out.

**The replacement lists** keep the fixed stride `N (n − N + 1)` and their
order. A replacement whose target string is outside the set carries
`u32::MAX`, a target no set holds, which the kernels skip.

**The blocks.** A pair of classes (h_α, e_α), (h_β, e_β) is allowed when
`min_holes` ≤ h_α + h_β ≤ `max_holes` and e_α + e_β ≤ `max_electrons`. A
CI vector is the concatenation of the allowed pairs' blocks, **α class
major**, β class ascending within it, each block **alpha-major** over its
two classes' strings: the determinant (I_α, I_β) of block b is element

```text
first(b) + (I_α − first_α(c_α)) n_β(c_β) + (I_β − first_β(c_β))
```

c_σ its strings' classes, first_σ and n_σ a class's first address and
count. Its dimension is the sum of the blocks' n_α n_β; one at or past
2³¹ is refused, as `StringSet::new` refuses a count. A determinant whose
class pair is not allowed has no element. A CAS is one block and
`fci.direct_spin1`'s layout, unchanged.

**The extended space.** The sigma's intermediate D
([`casscf.md`](casscf.md), "The CI"; `fb_ci::sigma`) and the RDMs' run
over the space at the limits `min_holes − 1` (0 at 0), `max_holes + 1` and
`max_electrons + 1`. Its string sets are the ones built, for both: the
space's blocks are a subset of the extended space's, each over the same
strings, so a determinant has one string address in both and a block table
each. Why one more of each is enough: between two vectors b and c of the
space,

```text
⟨b| E_tu E_vw |c⟩ = Σ_K ⟨b|E_tu|K⟩ ⟨K|E_vw|c⟩
```

over every determinant K of the sector, and ⟨K|E_vw|c⟩ is non-zero only
for K one replacement from a determinant of the space. A replacement moves
one electron, which adds at most one hole to RAS1 or takes at most one
from it, and adds at most one electron to RAS3, a hole and an electron at
once when it moves from RAS1 to RAS3, so every K that contributes is in
the extended space, and the sum over its rows is complete. σ is that sum
with c's coefficients contracted by the integrals; Γ is it between two
vectors; γ and the one-electron term read D on the space's rows alone. S²
moves spins between the two strings and leaves every orbital's occupation,
so it maps the space into itself and needs no extended rows.

The RDMs CASPT2 reads need no more: dm3 and dm2f, dm3f between two
vectors of the space by the same argument, a generator at a time, and
dm4f with the active Fock zeroed between subspaces ([`caspt2.md`](caspt2.md),
"The zeroth-order Hamiltonian"), because that F maps the space into
itself and dm4f is the transition dm3 between ⟨0\| and F\|0⟩. With f_tu
whole, F\|0⟩ leaves the space and dm4f would need two more holes and
electrons; `[caspt2]` does not build that.

A product of k generators between two vectors of one space needs ⌊k/2⌋
each way, so dm3 needs no more under a lower limit either. **Between two
spaces it can**: when the bra's space has no lower limit it bounds no
intermediate from below, and the downward reach is k − 1, stopping at 0
holes. That is still 1 for dm2, and for every density at `min_holes = 1`;
the tree forms no dm3 between a ground and a DEXS space. A transition dm1
has no intermediate and needs none.

**What a lower limit saves** is the CI vector, not the intermediates. At
`min_holes = 1` the extended space is the one with no lower limit
(`[2, 4, 8]`, one hole and one electron, three electrons a spin: 1760
determinants for 2180, 31800 extended either way); at 2 it is 2 % smaller
(171508 for 175080 at two holes and two electrons).

**Device tables.** A class a string, the block tables of the space and
of the extended space (a block's first row, its α and β classes' first
string and count) and the class-pair to block lookup, tenants of the
buffer `DeviceStringSet` holds. A thread finds its row's block by a search
over the block firsts and a target's row through the lookup; a target
outside the space it reads is skipped. There is no table a determinant.

## The pairs

**The spaces** are core, RAS1, RAS2, RAS3 and virtual, in C's column
order: the core [0, n_core), RAS1, RAS2 and RAS3 in turn over
[n_core, n_occ), then the virtuals. A rotation within one space is
redundant; one across two spaces is not, the active–active ones among
them, since the restriction makes the energy depend on how the active
orbitals are split. So for q in a space, **p runs over every orbital of
the later spaces**, q outer and p ascending, x_pq with p > q as
[`casscf.md`](casscf.md)'s:

| Block | Pairs | Count |
|---|---|---|
| core | q core, p in [n_core, n_mo) | n_core (n_mo − n_core) |
| RAS1 | q in RAS1, p in [n_core + n1, n_mo) | n1 (n_mo − n_core − n1) |
| RAS2 | q in RAS2, p in [n_core + n1 + n2, n_mo) | n2 (n_mo − n_core − n1 − n2) |
| RAS3 | q in RAS3, p in [n_occ, n_mo) | n3 (n_mo − n_occ) |

Each block is one column-major block of the `n_mo × n_mo` column-major κ,
the space's columns and every later row, so a pack or an unpack is one
2D copy a non-empty space, an unpack's negated transpose one `geam` more, still no kernel, and an empty space has no
block. x_pq with q in a space starting at s and ending at t is at that
block's offset plus (q − s)(n_mo − t) + (p − t). A CASSCF's order is the
one-subspace case: its core block and its active block, unchanged.
`position` answers an active–active pair across two subspaces and gives
none within one. A comparison with PySCF matches pairs by (p, q), as the
CASSCF's does.

The core–active block is the CASSCF's core block as it stands, every
active orbital among its rows, and the CASSCF's active–virtual pairs are
the RAS3 block's and the virtual rows of the RAS1 and RAS2 blocks. What is
new is the active–active pairs, RAS1–RAS2, RAS1–RAS3 and RAS2–RAS3:
g_pq = 2 (F_pq − F_qp) over them reads the generalized Fock's active rows,
which F already holds, and the orbital Hessian at fixed CI and the
CI-relaxed Hessian gain the terms a CASSCF's κ leaves zero (#3472, #3474).
A rotation of the active orbitals among themselves is the one-index
transform of [`casscf.md`](casscf.md)'s H′ with p over the active
orbitals too.

**A held RAS1.** `hold_ras1 = true` drops RAS1's block and the core
block's RAS1 rows: every pair with a RAS1 orbital in it, against the core,
RAS2, RAS3 and the virtuals. The packed vector, g, H, the convergence test
and ‖g‖ are over the pairs left, and RAS1's orbitals stay the start's to
rounding. It is not a statement that those pairs are redundant: under
exactly one hole none is. With one RAS1 orbital and exactly one hole the
1s holds one electron in every determinant, and a generator that fills
or empties it leaves the space. At two holes it is empty in every
determinant and is one more virtual, so 1s–virtual alone is redundant.
Dropping them is what keeps the core hole in the 1s, since the energy over
every pair has no minimum there.

The ground state a core-excited one is compared with needs it too. With
the 1s in RAS1 and at most one hole there, a hole in a valence orbital
correlates more than one in the 1s, so over every pair the 1s rotates out
of RAS1 and the loop does not converge (water and stretched ammonia of
`experimental/ras/hexs`, in OpenMolcas too).

**A held loop may stop at a symmetric saddle.** Averaged over water's four
core-excited roots, a start with the molecule's symmetry stops at a point
of least eigenvalue −0.058: the gradient has no component along the mode,
which mixes orbitals of different symmetries. The minimum it leads to is
32 millihartree lower and symmetric again, with a core orbital and a RAS2
one of different symmetries exchanged. OpenMolcas stops there too. The
loop does not look for it ([`casscf.md`](casscf.md), "The loop").

**Canonicalization** is the CASSCF's: the core and the virtuals alone, in
the state-averaged Fock. The active orbitals stay as the loop left them,
since a rotation within a subspace is redundant and one across subspaces
is not.

## The refusals

`fb_mcscf::ras`'s spec is built from `ras`, N_α, N_β, `min_holes`,
`max_holes` and `max_electrons`, and refuses at construction,
`InvalidConfig` naming the key (the two of `hold_ras1`, a key of
`[rasscf]` and none of the spec's, are that table's):

- **`max_holes = 0`**: RAS1 is always full, so it is core, and its
  rotations against the core are redundant. Put it in the core.
- **`max_electrons = 0`**: RAS3 is always empty, so it is virtual, and its
  rotations against the virtuals are redundant. Put it in the virtuals.
- **A limit at or above the most its space can hold**: the restriction is
  none, and its subspace's rotations against RAS2 are redundant. RAS1
  holds at most Σ_σ min(n1, n_cas − N_σ) holes, RAS3 at most
  Σ_σ min(n3, N_σ) electrons; at N_α = N_β these are min(2 n1, 2 n_cas − N)
  and min(2 n3, N). Merge the space into RAS2. **With `min_holes` above
  0**, `max_holes` may be the most RAS1 can hold, since the space is
  restricted from below and RAS1 is still not RAS2; above the most it is
  refused.
- **`min_holes` above `max_holes`**: no determinant meets both.
- **`min_holes` above 0 with n1 = 0**: there is no RAS1 to hold a hole.
- **`min_holes` above the holes RAS1 can hold**,
  Σ_σ min(n1, n_cas − N_σ).
- **`[rasscf]` with `min_holes` above 0 and `hold_ras1` not `true`**,
  naming both keys: its minimum is not a core-hole state ("The pairs").
- **`hold_ras1 = true` with n1 = 0**: there is nothing to hold.
- **n1 = n3 = 0**: the space is a CAS. Use `[casci]` or `[casscf]`.
- **A limit given for an empty space**: `max_holes` with n1 = 0,
  `max_electrons` with n3 = 0. Each limit is required when its space is
  not empty: there is no default restriction.
- **No determinant in the space** at the sector's N_α and N_β.

**What nothing detects:** a space whose CI already spans a rotation. In
`ras = [n1, 0, n3]` with one hole and one electron over a closed-shell
RAS1, the space is one determinant and its RAS1 → RAS3 singles, which a
RAS1–RAS3 rotation of that determinant produces to first order; the CI
and the orbitals then describe the same change, H̃ is near singular along
those pairs, and the loop slows or stalls. The macro iterations show it;
nothing refuses it.

## The CI

`fb-ci`'s `solve` over the space: the CASSCF's Davidson over the sigma,
the penalty λ (S² − S(S+1)), the start at the lowest elements of the
penalized diagonal, the relative tolerance to max |H̃_ii| and a `start`
that warm-starts it ([`casscf.md`](casscf.md), "The CI"), over the
space's dimension and the full layout. `Roots` is over the space.

## The loop

`fb-mcscf`'s `solve` with the spec: `Pairs` over its subspaces and the
restricted sets, and then the CASSCF's loop, its CI schedule and floor,
its convergence test, its rejection and its final CI, the step over
TRAH with the CI-relaxed Hessian and diag(H) as preconditioner
([`casscf.md`](casscf.md), "The loop", "The CI-relaxed Hessian", "The
step"), state-specific or state-averaged at fixed weights. Dynamic
weights over a restricted space are "Dynamic weights" below.

## Where it runs and what it holds

The CASSCF's ([`casscf.md`](casscf.md), "Where it runs and what it
holds"): every J and K the manager's pass over every GPU, everything else
on gpu0, the H′ map on the host, every buffer declared in `mem_budget`'s
scratch layout and none batched. What changes is three sizes:

| Held on gpu0 | Size |
|---|---|
| The strings, their lists and the class and block tables | the extended space's sets, a spin each, and a few words a class and a block |
| The CI vectors and the solver's | dim, the space's dimension, in place of C(n_cas, N_α) C(n_cas, N_β) |
| The sigma's and the RDMs' G and D | the extended space's rows for one vector, and D for one chunk of them |
| The packed pairs | the count of "The pairs" |

## Config

`[rasci]` and `[rasscf]`, each following the SCF, RHF or ROHF. `[rasci]`
takes `[casci]`'s keys and `[rasscf]` `[casscf]`'s
([`casscf.md`](casscf.md), "Config"), with `ras` in `ncas`'s place:

| Key | Default | Meaning |
|---|---|---|
| `ras` | (required) | `[n1, n2, n3]`, the orbitals of RAS1, RAS2 and RAS3; n_cas is their sum |
| `max_holes` | (required when n1 > 0) | The most holes in RAS1, α and β together |
| `min_holes` | `0` | The fewest holes in RAS1, α and β together; 1 is HEXS, 2 DEXS |
| `max_electrons` | (required when n3 > 0) | The most electrons in RAS3, α and β together |
| `active` | the frontier orbitals | The active orbitals' 0-based indices in the SCF's order; **in the order given, the first n1 are RAS1, the next n2 RAS2, the last n3 RAS3**. Left out, the n_cas frontier orbitals ascending, so RAS1 the lowest |
| `hold_ras1` | `false` | `[rasscf]` alone: RAS1's orbitals are the start's, every pair of theirs left out ("The pairs"). Required with `min_holes` above 0 |
| `transition_dipoles` | `false` | `[rasci]` alone, with `start = "input"`: the dipoles from the input run's roots to this one's ("Transition dipoles") |

`ncas` is not a key of either: it would restate `ras`'s sum. `nelecas`,
`nroots` and `start` are `[casci]`'s; `[rasscf]` adds `weights`,
`conv_tol`, `conv_tol_grad` and `max_cycle` at `[casscf]`'s defaults, and
`dynamic_weights_beta` as `[casscf]`'s ("Dynamic weights"). `[rasci] start =
"input"` takes a `[rasscf]` run's orbitals, `[rasscf] start = "input"` a
`[rasscf]` run's orbitals and CI, and refuses one whose space, `ras`,
`nelecas` and core, differs from the one written beside them
([`step_files.md`](step_files.md), "The CASSCF's start", which #3473 and
#3476 extend). **Over a file whose limits differ** (`min_holes`,
`max_holes`, `max_electrons`, `nroots`) in the same space it takes the
orbitals and not the CI; an `active` naming other columns than the file's
active ones is refused either way.

A core-excited calculation is two runs: a `[rasscf]` of the ground state
with the 1s in RAS1, `max_holes = 1` and `hold_ras1 = true`, and then, from
its files, `[rasci] start = "input"` with `min_holes = 1` for the roots at
its orbitals or `[rasscf] start = "input"` for their own.

Setup refuses, before anything is allocated: each of "The refusals",
naming its key; a `nelecas` and multiplicity that do not fit n_cas, as
`[casci]` refuses them; `[eri] mode = "conventional"`, `Unsupported`
naming the key; an unknown key; and `[rasci]` or `[rasscf]` beside
`[casci]`, `[casscf]`, each other, or a table that reads a CASCI's or a
CASSCF's result, `[gradient]`, `[nac]`, `[hessian]` and `[nevpt2]`,
naming both tables. `[rasci]` shares `[casci]`'s body and `[rasscf]`
`[casscf]`'s, each with the spec.

## Dynamic weights

`[rasscf] dynamic_weights_beta = β` is the CASSCF's dynamic weights
([`casscf.md`](casscf.md), "Dynamic weights") over the restricted
space: the weight function, `fb_mcscf::dynamic_weights`, and its schedule
in the loop, the weights held through a macro iteration, set from the
roots of each accepted one and the weights' largest change under 1e-8 the
third convergence condition, are the CASSCF's unchanged; the roots they
are set from are the space's ("The loop"). The solution is the
fixed-weight average at the held weights, which `rasscf.json` writes,
and `start = "input"` takes its orbitals and CI as a fixed-weight run's.
Refused beside `weights`, naming both keys, and at β ≤ 0, naming it, as
`[casscf]` refuses them.

The reference is `tools/emit/dw_rasscf_reference.py` ("The
references"), on the two singlets of `nh3_str2_631g_ras121_sa2` at
β = 3 Eh⁻¹; its fixed point passes its multi-start check and the
fixed-weight minima's guard and uniqueness check at its final weights.
A larger β gives that case more than one fixed point ("The references"):
which one a loop reaches is its route's. The macro iterations the loop
takes are [`measured/rasscf.md`](measured/rasscf.md)'s.

## What a run writes

`[rasci]` writes what `[casci]` writes, and `[rasscf]` what `[casscf]`
writes ([`casscf.md`](casscf.md), "What a run writes"), the CI vectors in
the space's block order with the spec beside them, so a restart checks
it. The files and their loads are [`step_files.md`](step_files.md)'s,
added by the steps' issues (#3473, #3476).

## Transition dipoles

`[rasci] transition_dipoles = true`, with `start = "input"`, gives the
dipoles from each root J of the `[rasscf]` run in `input` to each root I
of this one, the two over one set of orbitals:

```text
⟨J|μ|I⟩ = −Σ_tu r_tu ⟨J|E_tu|I⟩ + ⟨J|I⟩ (Σ_A Z_A R_A − 2 Σ_i r_ii)
```

with r about the centre of nuclear charge. **The second term is not
zero.** The ground state and a core-excited one are eigenvectors of two
projected Hamiltonians, the second's space inside the first's, and they
overlap, by up to 1.0e-3 on `experimental/ras/hexs`' molecules. Without
the term the dipole of a neutral molecule moves with the origin; with it,
it does not. f = ⅔ (E_I − E_J) \|μ\|². The transition dm1 is `fb-ci`'s
`trans_rdm1` over the smallest space that holds both, each vector copied
block by block into its layout with zeros elsewhere: no intermediate
leaves either space.

Refused by name: `transition_dipoles` without `start = "input"`; an input
without `rasscf_ci.npy` and `rasscf.json`; and an input whose `ras`,
`active` or `nelecas` is not this run's. Between two sets of states that
each have orbitals of their own, a ground RASSCF and a core-excited one,
the dipole needs biorthogonal orbitals and is not built ("Out of scope").

## The references

PySCF has no RAS, so every reference restricts PySCF's CAS:

- **`tools/emit/rasci_reference.py`** (#3467): over
  `fci.direct_spin1`'s layout, the projector P onto the determinants that
  meet both limits, and P H̃ P, H̃ = H + λ (S² − S(S+1)) the tree's
  penalty, built dense from `contract_2e` on the space's unit vectors and
  diagonalized by `eigh`. Its class is an `fcisolver` (`kernel`,
  `make_rdm1`, `make_rdm12`, `spin_square`). The fixture
  `ci/gpu/tests/data/ras_direct_spin1.json` carries each case's spec, its
  strings in class order and its determinants in block order, so a test
  checks the layout as well as the numbers.
- **`tools/emit/rasscf_reference.py`** (#3469): DF `mcscf.CASCI` over
  that solver at the DF SCF's orbitals, molecule, basis JSON and aux set
  as `tools/emit/casscf_reference.py` builds them, and the RASSCF's start
  point there: the CASSCF's `uniq_var_indices` extended by the
  inter-subspace active pairs and no pair within a subspace, g from the
  generalized Fock beside `gen_g_hop`'s, and the orbital Hessian at fixed
  CI dense (`gen_g_hop`'s `h_diag` is not its diagonal over the
  active–active pairs). It writes no minimum.
- **The RASSCF minima** (#3541), in the same generator: DF
  `mcscf.CASSCF` over that solver and those pairs from the SCF's
  orbitals, then Newton steps on the CI-relaxed Hessian while it is
  positive definite (no step over a soft or negative mode), on cases
  whose limits bind and whose minimum is positive definite. Any PySCF
  optimiser may drive it: what makes the fixture valid is its guard, not
  the route. **The guard** refuses to write a minimum, naming the case
  and each failing quantity, when ‖g‖ over every pair, recomputed from
  the generalized Fock at the returned orbitals and RDMs, is above 1e-8;
  when the least eigenvalue of the symmetrized CI-relaxed Hessian, central
  differences of that g with the CI re-solved at h = 1e-4, is at or below
  1e-3 Eh; or when the unsymmetrized matrix's largest |H_pq − H_qp| is
  above 1e-5. It also refuses a case whose limits do not bind (the RASSCF
  less than 1e-5 hartree above PySCF's DF-CASSCF over the same active
  orbitals from the same start) and one whose CI's next root is within
  1e-2 hartree. **The uniqueness check** (#4557) refuses a minimum that
  a converged perturbed start does not reach, naming the case and the
  spread: the same route from the SCF's orbitals rotated by t along a
  seeded unit direction over every pair, seeds 1 and 2 at t = 0.05 and 3
  and 4 at 0.1. A start converges when its end passes the guard above;
  every converged end must lie within 1e-7 hartree of the minimum ("The
  bars"), and at least three of the four starts must converge. A minimum
  the route picks among several is no reference, for the reason water is
  none: a loop on another route reaches another one. The check is about
  competing *minima*, and an unconverged end is none: it is printed and
  counted out, never counted as agreement, and the fixture records the
  spread among the converged ends and their count.
  **The cases** are ammonia in 6-31G distorted to no symmetry, one hole
  and one electron: a singlet, `nh3_str2_631g_ras121`, and two singlets
  at [0.5, 0.5], `nh3_str2_631g_ras121_sa2`, over `ras = [1, 2, 1]`, four
  electrons in four frontier orbitals, two N–H bonds stretched to 1.50
  and 1.80 Å (the generator's `STRETCHED_AMMONIA`); and the cation's
  doublet over DF-ROHF, `nh3_cation_631g_ras112`, over `ras = [1, 1, 2]`,
  three in four, one N–H bond stretched to 1.22 Å (`AMMONIA`).
  **Why not water.** Water's `[2, 2, 2]` split at two holes and two
  electrons, #3469's cases, is a saddle of the relaxed energy (least
  eigenvalue −2.3e-4 at the DF-CASSCF natural orbitals, ‖g‖ 2.3e-3
  there; the space holds every RAS1 → RAS3 single and double, so the
  active–active rotations are nearly spanned by the CI), and it keeps its
  RASCI and start point and no minimum. Water's tighter splits have minima, but each breaks C2v:
  every symmetric stationary point screened was a saddle (least
  eigenvalues −0.011 to −0.049), so from the symmetric SCF orbitals the
  minimum a loop reaches is set by rounding (two runs of one case reached
  two minima 9e-4 hartree apart). With no symmetry there is no symmetric
  saddle to start on; a near-symmetric ammonia still offered three nearly
  equivalent N–H bonds, so one is stretched. That left #3541's singlets,
  `nh3_631g_ras121` and its `_sa2`, minima a route picks between:
  converged perturbed starts reached others 2.9e-4 and 3.3e-3 hartree
  away, and the tree's loop from the SCF's orbitals reached minima
  2.88e-4 and 1.33e-4 above the route's (#4557). With a second bond
  stretched the RAS1 and RAS3 orbitals are a stretched bond's pair, and
  every perturbed start of the singlets reaches one minimum; #3541's
  `nh3_631g_ras121_sa2` keeps its RASCI and start point, which #4556's
  response at the SCF's orbitals reads, and no minimum. The doublet
  stays on the one stretched bond: three of its four starts reach its
  minimum and the fourth does not converge; no doublet split or geometry
  screened (`[1, 1, 2]` at six distortions and a distorted water cation,
  `[2, 1, 1]`, `[1, 2, 1]`, `[2, 1, 2]`, `[2, 2, 1]`) did better, each
  with a second converged minimum 1.2e-3 to 8e-3 away, a soft or zero
  mode, or (`[1, 1, 1]`) limits that do not bind. Over `[1, 2, 1]` three
  electrons leave the relaxed Hessian an exact zero mode, hence the
  doublet's `[1, 1, 2]`. `--check-guard` runs the planted cases: water's
  `[2, 2, 2]` at the DF-CASSCF natural orbitals, which the guard refuses
  naming the least eigenvalue, and #3541's two singlets over `AMMONIA`,
  which the uniqueness check refuses naming the spread.
  **Several fixed points past β = 3.** Under dynamic weights at β = 10 Eh⁻¹,
  `nh3_str2_631g_ras121_sa2` has two fixed points, each a minimum of the
  average at its own weights that passes the guard above: from equal
  weights the outer loop reaches A, w = (0.97236, 0.02764), roots
  −56.0320749 and −55.7854547 hartree; from the fixed-weight minimum at
  A's weights, the one every perturbed start of the uniqueness check
  reaches there, it reaches B, w = (0.97914, 0.02086), roots −56.0332920
  and −55.7720807, the roots 1.2e-3 and 1.3e-2 hartree from A's. Which
  one a loop reaches is its route's, so β = 10 is no reference; the
  dynamically weighted generator's `--check-guard` plants it, refused by
  its multi-start check naming the spread. No β past 3 served either: at
  β = 8 the starts' ends spread 1.45e-2 hartree, w (0.9100, 0.0900)
  against (0.9281, 0.0719); at β = 6 they agreed, but a perturbed start
  of the fixed-weight uniqueness check at the final weights reached a
  second minimum 1.52e-3 hartree away; at β = 5 the generator's three
  starts agreed, at w (0.69592, 0.30408), roots −56.0248180 and
  −55.8300603, and the tree's loop, whose weights move every macro
  iteration, reached a third fixed point, w (0.70906, 0.29094), roots
  −56.0249286 and −55.8218855. So the dynamically weighted reference is
  β = 3 alone, w (0.56374, 0.43626), where every route met reaches one
  fixed point.
- **`tools/emit/dw_rasscf_reference.py`** (#3479): that fixed-weight
  RASSCF's route in the outer loop of `tools/emit/dw_casscf_reference.py`,
  the weights set from the roots' energies and the route restarted from
  the last orbitals until no weight moves by 1e-10. **Its guard** adds the
  multi-start check to the minima's: the outer loop from three starts,
  equal weights at the SCF's orbitals, the fixed-weight minimum the route
  reaches from the SCF's orbitals at the first start's final weights, and
  the weights of the CI at the SCF's orbitals there (the tree's loop's
  route), must settle at ends within 1e-7 hartree a root and 1e-6 a
  weight, the bars the fixed point is held to; and at the final weights
  the end passes the guard above and the fixed-weight minimum, generated
  again from the SCF's orbitals under the whole guard and its uniqueness
  check, lies within 1e-7 hartree a root of it. A refusal names the
  case, β and the quantity. **The case**: `nh3_str2_631g_ras121_sa2` at
  β = 3 Eh⁻¹; at β = 5, 6, 8 and 10 it has more than one fixed point
  (the paragraph "Several fixed points past β = 3" above).
- **The core-excited references**, `tools/emit/hexs_reference.py`: water
  and the stretched ammonia over `ras = [1, 4, 0]`, the heavy atom's 1s in
  RAS1, by the generators above with the lower limit in the projector and
  the held pairs in the RASSCF. It writes a held minimum only when it
  passes the guard over the held pairs, and beside it the uniqueness
  check's verdict, its turns over those pairs: a minimum that fails keeps
  its arrays for the checks at fixed orbitals and is no reference for a
  loop.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"):

- **The references' own guards.** With limits no determinant violates,
  the masked solver's roots are `fci.direct_spin1`'s at 1e-10 hartree
  (two diagonalizations' tolerance); no root is written whose residual
  ‖(P H̃ P − E) c‖ is above 1e-10 (dense `eigh`'s rounding at a few
  thousand determinants); no minimum is written whose ‖g‖ over every pair
  is above 1e-8, the bar 1e-8 per-root energies need
  ([`casscf.md`](casscf.md), "Config"), nor one whose symmetrized
  CI-relaxed Hessian's least eigenvalue is at or below 1e-3 Eh, nor one
  whose unsymmetrized Hessian is asymmetric by more than 1e-5. The
  eigenvalue's bar by analysis: an element, a central difference of g at
  h = 1e-4 with the CI re-solved, errs by the truncation h²|∂³E|/6 ≲ 2e-8
  (|∂³E| ≲ 10 Eh) plus the rounding ε_g/h, ε_g ≲ 1e-10 (the CI dense and
  its next root above 1e-2 hartree), so ≲ 1e-6; Weyl bounds the
  eigenvalue's error by ‖E‖_F ≤ n_pairs · 1e-6 ≲ 1e-4 at up to 100
  pairs; the bar is a decade over it, so a refusal is a soft or negative
  mode and not the differences' noise. The asymmetry's bar is ten times
  the per-element bound, past which the analysis does not hold; a case of
  more than 100 pairs scales the eigenvalue's bar with them and says so.
  No minimum is written that a converged perturbed start of the
  uniqueness check ends more than 1e-7 hartree from, nor one fewer than
  three of its four starts converge to: the route converges its energy
  to 1e-9 (‖g‖ under 1e-10, the energy second order in it), so 1e-7 is
  two decades over two routes' disagreement at one minimum and three
  under the 2.88e-4 between the two minima #3541's state-specific
  ammonia had to choose from (the closest two minima the search for the
  cases met were 1.2e-4 apart).
  With no restriction and no active–active pair, the RASSCF generator
  returns PySCF's own DF-CASSCF energy at 1e-9 (two convergences at
  `conv_tol` 1e-10).
- **The strings, the blocks and the pairs**: exact, against brute-force
  filters of every pattern and the packing formula.
- **The CI's pieces**: σ, diag(H), γ, Γ, the transition RDMs and S² on a
  vector against host oracles over the space's determinants at 1e-12
  relative to the largest element (the same sums in another order); σ,
  γ and Γ against the fixture at 1e-10, `contract_2e` and `make_rdm12`
  behind it; a space no limit restricts against the CAS path through the
  element map at 1e-12 relative; the roots at 1e-10 hartree at a residual
  of 1e-12 relative, each ⟨S²⟩ the sector's at 1e-8.
- **The orbital side**: the CASSCF's bars ([`casscf.md`](casscf.md), "The
  bars") over the RAS pairs: g per pair and ‖g‖ at 1e-7, the doubled
  `h_diag`, gᵀHg and ‖Hg‖ at 1e-7, and H x and H̃ x against the central
  difference of the gradient along an active–active direction among
  others, from committed generated references.
- **RASCI**: the roots against the DF RASCI reference at 1e-8 hartree,
  first order in the run's own SCF's error, as the CASCI's.
- **RASSCF**: each root's energy against the DF RASSCF reference at 1e-8
  hartree at `conv_tol_grad` 1e-9, first order in ‖g‖
  ([`casscf.md`](casscf.md), "Config"), with ‖g‖ over every pair rebuilt
  over the returned orbitals and CI under `conv_tol_grad`; a restart from
  a run's own files within 1e-8 hartree a root of that run.
- **Dynamic weights**: the CASSCF's bars ([`casscf.md`](casscf.md),
  "Dynamic weights"), each root at 1e-8 hartree and the weights at 1e-6
  (a weight moves by at most β times a root energy's error, 1e-7 at
  β = 10, with a decade over it), and the final weights the weight
  function of the final energies at 1e-8, the convergence condition's
  own bound.

- **The space under a lower limit**: the blocks and their order, exact,
  against a filter of every determinant.
- **The RDMs over it**: 1e-12 relative against the whole-sector product at
  the extended space; planted, at `min_holes` in place of `min_holes − 1`
  the dm2 of a random vector misses by more than 1e-2 (the least miss
  `experimental/ras/hexs` met below any density's reach is 5.3e-2).
- **HEXS and DEXS RASCI**: the roots at the goldens' orbitals within 1e-10
  hartree, as the CI's; from the run's own ground RASSCF within 1e-6. That
  run's orbitals are within ‖g‖ over the least eigenvalue,
  1e-9 / 0.019 = 5e-8, of the golden's, a core-excited root is not
  stationary there and is first order in that at a gradient of order 1,
  and the bar is a decade over it.
- **The HEXS RASSCF**: each root within 1e-8 hartree, ‖g‖ over the held
  pairs under `conv_tol_grad`, started at the ground partner's orbitals,
  on the minima whose reference passes the uniqueness check ("The
  references"); RAS1's orbital the start's within 1e-10.
- **The transition dipoles**: each component within 1e-10 a.u. at the
  goldens' vectors and orbitals, a root's sign free, and unchanged by a
  moved origin at 1e-10; from a run's own files within 1e-6, the RASCI's
  reason.

A CAS is the one-block case of every piece, so the CASSCF's tests,
passing unchanged at their bars, are the RAS path's regression.

## Out of scope

Refused by name where a config can ask: every derivative over a RAS
reference, the gradient, the coupling and the Hessian with its dipole
derivative (`[gradient]`, `[nac]`, `[hessian]` beside `[rasci]` or
`[rasscf]`), and NEVPT2 over a RAS reference (`[nevpt2]` beside them).
CASPT2 over a RAS reference is built: `[caspt2]` beside a `[rasci]` or
a `[rasscf]` is RASPT2 ([`caspt2.md`](caspt2.md), "The four
references"). Not built and with no key: GAS, more than three subspaces or limits a
subspace pair; the symmetric layout over several blocks, a contract of
the sigma's; a lower limit on any subspace but RAS1; a RASSCF that relaxes
the 1s to its core-hole saddle; transition densities and couplings between
states of different orbitals (RASSI), and spin-orbit coupling between
core-hole states. And the CASSCF's own out of scope ([`casscf.md`](casscf.md),
"Out of scope"), AVAS, the conventional ERI, frozen orbitals and root
following among them.
