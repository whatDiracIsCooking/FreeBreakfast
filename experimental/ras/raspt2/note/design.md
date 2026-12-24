# RASPT2: the proposed design text

This is the text milestone 104 proposes for the design pages, so that the
port lands it rather than rewrites it. **`docs/` is not edited here**:
`docs/caspt2.md` is still being written by its own milestone, and the
port's first issue lands this text with its rows in
`docs/rules/caspt2.md` and `docs/rules/mcscf.md`. Each block below is a
section of a page, named by the heading it has in that page today, quoted
in full as it would read: a whole section where the section changes, a
table row where only a row does. The numbers behind each decision are
[`../README.md`](../README.md)'s "The verdict", each with the
`results/` file and key it is read from.

Every section named here is in its page at the commit this was written
against (#5483's base), checked by heading. Two names are this text's
own, the sections it adds: `docs/caspt2.md`'s "The four references" (its
"The two references", renamed) and the data README's "The RAS cases".

## `docs/caspt2.md`

### "The decisions": two rows changed, one added

The row `H0` reads:

| Question | Decision | Why |
|---|---|---|
| H0 | The generalized Fock operator projected on the reference and on the first-order space; the classes coupled through f_it, f_ta and f_ia, solved together. Over a RAS reference f_tu is zeroed between different RAS subspaces before anything reads it (F̂′, "The zeroth-order Hamiltonian") | The coupled H0 is what makes CASPT2 invariant to rotations within the core, active and virtual spaces; over a RAS reference F̂′ is what OpenMolcas computes, within 8e-9 hartree on every case of milestone 104, and F̂′\|0⟩ stays in the RAS space, so its 4-RDM needs no wider space than the sigma's |

The row `The contracted 4-RDM` reads:

| Question | Decision | Why |
|---|---|---|
| The contracted 4-RDM | dm4f, the 4-RDM contracted with the active Fock in its last generator, `fb-ci`'s ("Conventions and layouts"); over a RAS reference with F̂′'s active block, over the space's blocks at the sigma's extended space | With F last, every f-contraction a class reads is a transition RDM between ⟨0\| and F\|0⟩, at the order of the class's metric; F̂′\|0⟩ is a vector of the RAS space, so the transition is between two vectors of it and one more hole and electron is enough ([`rasscf.md`](rasscf.md), "The space") |

A row added after `Spin`:

| Question | Decision | Why |
|---|---|---|
| A RAS reference | `[caspt2]` beside a `[rasci]` or a `[rasscf]`, the same eight classes over the RAS root, **the internal space omitted**: no function is built for the CAS-sector determinants outside the RAS space ("The four references") | OpenMolcas's RASPT2, which omits it; what it is worth is reported, not built (milestone 104: −9.4e-5 to −1.9e-3 hartree on its cases, its least denominator 0.25, no intruder) |

### "The zeroth-order Hamiltonian"

H0 = P0 F̂ P0 + P_K F̂ P_K + P_SD F̂ P_SD, F̂ = Σ_pq f_pq E_pq
(`caspt2.tex`, "The zeroth-order Hamiltonian"): P0 the reference, P_K
the rest of the reference's CI space (the CAS space, or the RAS space
over a RAS reference), P_SD the first-order space, the span of the eight
classes. E0 = ⟨0\|F̂\|0⟩. The first-order equation is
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
milestone's RASSCF roots). The energy is invariant to an active rotation
within each subspace, at `ipea = 0`; a rotation across subspaces changes
the RAS space itself and is not a symmetry. f_tu whole over a RAS
reference is not built: it is not OpenMolcas's (4.6e-3 to 1.3e-2 hartree off), and
its dm4f needs the extended space at +2, up to 35 times the +1 space's
dimension on a [10, 2, 10] space.

### "Conventions and layouts": a paragraph added after dm4f's layout

**Over a RAS reference** every RDM is over the space's blocks
([`rasscf.md`](rasscf.md), "The space"), the CI vector in block order,
each intermediate over the extended space at `max_holes + 1` and
`max_electrons + 1`: that is exact for dm1 to dm3, dm2f and dm3f, and for
dm4f with F̂′'s active block, since F̂′\|0⟩ is again a vector of the
space. dm4f with f_tu whole would need two more of each, and is not
built.

### "IPEA": a sentence added at the end

Over a RAS reference the convention is the same, s_P from the RAS root's
γ_tt in the RAS orbitals as given; **OpenMolcas's RASPT2 IPEA energy
differs from it** (2.3e-4 hartree on `nh3_str2_631g_ras121` at
ε = 0.25, 1.8e-4 in the subspace-wise quasi-canonical orbitals,
unexplained, where IPEA 0 agrees to 8e-9), so a RAS IPEA run is held to
the oracle's goldens alone.

### "The multistate forms": XMS's bullet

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
  of the roots, so it is a vector of the RAS space.

XDW and RMS take XMS's U (so F_IJ with f_tu whole) and each rotated
state's own F̂′ for its H0; that order is OpenMolcas's for XMS and
untested against it for the other two.

### "The two references" → "The four references"

`[caspt2]` reads whichever of `[casscf]`, `[casci]`, `[rasscf]` and
`[rasci]` the config has, and the same things of each: C, the CI
vectors, the string sets, each root's energy and the (n_core, n_act)
split; the weights from `[casscf]` and `[rasscf]` alone; and of a RAS
reference its `ras`, `max_holes` and `max_electrons`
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

### "Config": the first line and the refusals

`[caspt2]` follows a `[casscf]`, a `[casci]`, a `[rasscf]` or a
`[rasci]`:

(the key table unchanged)

Setup refuses, before anything is allocated: `[eri] mode =
"conventional"`; more than one reference or none; an unknown
`multistate`; a multistate form over one root; `zeta` given with
`"none"`, `"xms"` or `"rms"`; `shift` and `imaginary_shift` both nonzero;
a negative shift, imaginary shift or IPEA; a `frozen_core` past the core;
and an unknown key, each naming its key. Until their pieces land, a
`[casci]` reference, a `multistate` other than `"none"` and a
`frozen_core` other than `false` are refused `Unsupported`, naming the
key.

### "The bars": rows added

| What | Against | Bar | Why |
|---|---|---|---|
| dm1 to dm3, dm2f, dm3f and dm4f with F̂′ of a RAS vector, block order | the host's explicit operator product over the whole CAS sector | 1e-12 relative | the extended space at +1 is exact for them; the tiles' gemm rounding |
| F̂′'s blocks, E0 over a RAS reference | the RAS goldens | 1e-10 | the DF contraction's rounding |
| Each class's S and A, each coupling's σ, at a RAS reference | the RAS goldens (`caspt2/raspt2/`) | 1e-10; 1e-10 relative | as at a CAS one; A and the couplings have no host check from RDMs, so the goldens' determinant blocks are their only one |
| The coupled total over a RAS reference, shifted or not, open shells, the random vector and the RASCI | the RAS goldens | 1e-8 hartree | as the coupled total |
| A RAS reference at limits that do not bind | the CASPT2 total over the same CAS root | 1e-10 hartree | the same space |
| XMS over a state-averaged RASSCF, F_IJ with f_tu whole, H0 F̂′ | the RAS goldens' XMS case | 1e-10; 1e-8 hartree | as XMS |
| OpenMolcas's RASPT2 E2 at IPEA 0 | `tests/data/caspt2_outside/`, its RAS rows | 2e-4 hartree | as the CAS rows; IPEA over a RAS reference is not compared ("IPEA") |

### "Out of scope"

Every derivative; the conventional ERI; multi-GPU and streamed
amplitudes; the original MS-CASPT2 and the g1 to g3 open-shell
corrections; a rotation of the active orbitals to natural orbitals under
IPEA; spin-orbit coupling; a mixed-spin effective Hamiltonian. Over a
RAS reference: the internal space (the CAS-sector determinants outside
the RAS space, "The four references"); f_tu whole between subspaces;
the agreement of IPEA with OpenMolcas's ("IPEA"); GAS.

## `docs/rasscf.md`

### "Out of scope"

Refused by name where a config can ask: every derivative over a RAS
reference, the gradient, the coupling and the Hessian with its dipole
derivative (`[gradient]`, `[nac]`, `[hessian]` beside `[rasci]` or
`[rasscf]`), and NEVPT2 over a RAS reference (`[nevpt2]` beside them).
CASPT2 over a RAS reference is built: `[caspt2]` beside a `[rasci]` or
a `[rasscf]` is RASPT2 ([`caspt2.md`](caspt2.md), "The four
references"). Not built and with no key: GAS, more than three subspaces
or limits a subspace pair; the symmetric layout over several blocks, a
contract of the sigma's. And the CASSCF's own out of scope
([`casscf.md`](casscf.md), "Out of scope"), AVAS, the conventional ERI,
frozen orbitals and root following among them.

### "The space": a paragraph added after its paragraph **The extended space**

The RDMs CASPT2 reads need no more: dm3 and dm2f, dm3f between two
vectors of the space by the same argument, a generator at a time, and
dm4f with the active Fock zeroed between subspaces ([`caspt2.md`](caspt2.md),
"The zeroth-order Hamiltonian"), because that F maps the space into
itself and dm4f is the transition dm3 between ⟨0\| and F\|0⟩. With f_tu
whole, F\|0⟩ leaves the space and dm4f would need two more holes and
electrons; `[caspt2]` does not build that.

## `mcscf/gpu/tests/data/README.md`

### "`caspt2/`": a subsection "The RAS cases" added after "The open-shell cases"

`raspt2/` and its manifest `raspt2.json`: RASPT2 at the verdict's H0
([`docs/caspt2.md`](../../../../docs/caspt2.md), "The zeroth-order
Hamiltonian"), f_tu zeroed between RAS subspaces, the internal space
omitted, each case one oracle pass at the RAS root embedded in the CAS
layout (zero outside the space), laid out as `caspt2_cases.json`'s
array for array, with `ci_ras` beside `ci`, the root in block order
([`docs/rasscf.md`](../../../../docs/rasscf.md), "The space"); the XMS
case as `caspt2_multistate.json`'s, F_IJ over f_tu whole and H0 over the
zeroed one, `fock_xms` H0's. The cases are milestone 104's: the
stretched ammonia's RASSCF [1, 2, 1] at 1/1, its two-root average, its
seeded random vector, its CAS(4,4) control at limits that do not bind,
the cation's [1, 1, 2] doublet and water's RASCI [2, 2, 2] at 2/2, every
two-electron quantity over cc-pVDZ-JKFIT. Written by
`tools/emit/raspt2_reference.py`, which `experimental/ras/raspt2/goldens.py`
becomes.
