# RASPT2: the working spec

This note is the spec of milestone 104's prototype. It states what RASPT2
means here, why the CASPT2 oracle applies to a RAS reference as written,
what that argument leaves open, which issue answers each open question, and
the answers (#5483, its final state). The numbers are
[`../README.md`](../README.md)'s "The verdict", each read from a `results/`
file by `verdict.py`; the text the design pages would take is
[`design.md`](design.md).

## The definition

RASPT2 here is the fully internally contracted CASPT2 of
[`docs/caspt2.md`](../../../../docs/caspt2.md) over a RAS reference
([`docs/rasscf.md`](../../../../docs/rasscf.md)). It has the same eight
classes (Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir), each with an external
index. The reference |0⟩ is a RASCI or RASSCF root: a vector of the RAS
space, at most `max_holes` holes in RAS1 and at most `max_electrons`
electrons in RAS3, α and β together, over `ras = [n1, n2, n3]`.

Write P_RAS for the projector on the RAS space and P_CAS for the projector
on the whole CAS sector (the core doubly occupied, the virtuals empty, the
N_act active electrons anywhere). Then

```text
H0 = P0 F̂ P0 + P_K F̂ P_K + P_SD F̂ P_SD
P0 = |0⟩⟨0|,   P_K = P_RAS − P0,   P_SD the span of the eight classes
```

and P_SD (H0 − E0) |Ψ1⟩ = −P_SD H |0⟩, E2 = ⟨0|H|Ψ1⟩, E0 = ⟨0|F̂|0⟩, with
the core and virtuals canonical over the Fock that defines H0. The part of
the CAS sector outside the RAS space, P_I = P_CAS − P_RAS, is in none of the
three projectors. That is the **internal space**, and this definition
omits it (question 3).

The prototype's references are in `states.py`. Each one is a RAS vector in
`[rasscf]`'s block order, embedded in `fci.direct_spin1`'s CAS layout with
zeros outside the space. `tools/emit/caspt2_reference.py`'s `oracle` takes
the embedded vector as it stands.

## Why the oracle applies to an embedded vector

1. **Every class function is orthogonal to the whole CAS sector.** Each Ω
   of the eight classes carries at least one external index: a core hole
   (i, j) or a virtual electron (a, b). So Ω|c⟩ has a core hole or an
   occupied virtual for *any* active vector |c⟩, and P_CAS Ω|c⟩ = 0. The
   oracle builds Ω|0⟩ in determinants and projects it off the CAS space.
   The projection removes exactly zero (the oracle records this as
   `removed`), so it means the same for a RAS vector as for a CAS one.
   P_SD is the same span whichever sector |0⟩ lies in.

2. **The classes' S, A, b and couplings are expectation values in |0⟩.**
   S_PQ = ⟨0|Ω_P† Ω_Q|0⟩, (H0 − E0)_PQ = ⟨0|Ω_P† (F̂ − E0) Ω_Q|0⟩ and
   b_P = ⟨0|Ω_P† H|0⟩ are products of generators. The couplings are F̂'s
   off-diagonal blocks between two classes, ⟨0|Ω_P† F̂ Ω_Q|0⟩, which are
   products of the same kind. Once the external indices are normal-ordered
   out, what is left is integrals times active RDMs ⟨0|E…E|0⟩ (dm1 to dm3,
   dm2f to dm4f; `docs/caspt2.md`, "Conventions and layouts"). An RDM is
   defined for any vector of the CAS sector. For a RAS vector it is exact
   when every intermediate state of the product is summed over the
   **full** sector, not only over the RAS space. The oracle evaluates the
   products directly in determinants over the whole sector (`Strings`, at
   most two core holes and two virtual electrons, the active strings
   unrestricted), so its S, A, b and couplings are exact for any active
   vector, a RAS one included.

3. **E2 reads only P_SD.** The first-order equation is posed on P_SD, and
   H0 has no block between P_SD and P0 + P_K. So P_K's definition (RAS
   space or CAS sector) does not enter E2 in the single-state form. The
   oracle never builds P_K.

So the oracle's E2 at an embedded RAS vector is the E2 of the definition
above, and a device code that takes its RDMs over the full sector computes
the same number.

## What the argument does not cover

- **The Fock's active block.** F̂ with f_tu whole couples the RAS space to
  the internal space: F̂|0⟩ has a component outside the RAS space whenever
  f couples two subspaces. Nothing in the argument says that f_tu should be
  whole. Zeroing f_tu between different subspaces (F̂′) keeps F̂′|0⟩ in the
  space. It also changes E0 and every class's A. **Question 1.**
- **The RDMs' reach in a restricted solver.** Point 2 needs RDMs over the
  full sector. `fb-ci` builds them with intermediates confined to an
  extended space (`docs/rasscf.md`, "The space", its paragraph on the
  extended space: +1 hole and +1
  electron, enough for ⟨E E⟩). dm3 and dm4f are longer products, and
  dm4f's last generator is F̂, which may leave the space. **Question 2.**
- **The internal space.** For a CAS root, H|0⟩ has no component in the CAS
  sector beyond |0⟩, because the root is an eigenvector there. A RAS root
  is an eigenvector of P_RAS H P_RAS only, so P_I H|0⟩ ≠ 0, and
  E_tu|0⟩ and E_tu E_vw|0⟩ have components in P_I. The definition omits
  that first-order part. **Question 3.**
- **The outside reference.** The argument fixes a definition. It does not
  show that OpenMolcas computes the same one, with the same Fock, the same
  treatment of the internal space and the same IPEA convention.
  **Question 4.**
- **The RDM-level formulas.** The argument holds in determinants. The
  tree's `fb_mcscf::caspt2` takes S and b from PC-NEVPT2's RDM expressions
  and A and the couplings from its own. #5479 checks S and b at a RAS
  reference. A and the couplings from RDMs have no host implementation, and
  they stay the argument's unchecked half on the host.
- **IPEA.** IPEA's s_P reads γ_tt. Its convention (`docs/caspt2.md`,
  "IPEA") is OpenMolcas's for a CAS, and nothing here shows that the two
  agree for a RAS reference (#5482).
- **The multistate forms and open shells.** A rotation among roots stays in
  the RAS space, so each rotated state is again a RAS vector (#5480). At
  N_α ≠ N_β the α and β string classes differ, and the embed map is
  exercised there (#5481).

## The four questions

| # | Question | Answered by |
|---|---|---|
| 1 | Which H0: f_tu whole, or zeroed between the RAS subspaces (F̂′ = F̂ less those blocks, E0 = ⟨0\|F̂′\|0⟩)? Both are computed on every case, with each class's cut and denominators against the CAS(4,4) control. | #5476 (both Focks); #5482 (which one OpenMolcas matches); the verdict in #5483 |
| 2 | How far must the extended space of `docs/rasscf.md`, "The space", reach for dm3, and for dm4f under each H0? The expectation: +1 for dm1 to dm3, dm2f and dm3f; +2 for dm4f with f whole; +1 for dm4f with f′. | #5477 |
| 3 | What does omitting the internal excitations (active–active excitations that leave the RAS space) cost, and what are their denominators? | #5478 |
| 4 | Which variant does OpenMolcas compute: (Fock whole or block-diagonal) × (internal space omitted or included)? | #5475 (its numbers, with provenance); #5482 (the comparison) |

## The answers

1. **H0: f_tu zeroed between the RAS subspaces (F̂′), the internal space
   omitted.** That is what OpenMolcas computes: within 8e-9 hartree on
   every IPEA-0 case, shifted, frozen-core, the doublet and XMS among
   them; f_tu whole misses by 4.6e-3 to 1.3e-2. **For XMS, F_IJ (and so the
   rotation) is over the whole Fock, H0 over F̂′**: OpenMolcas builds
   ⟨I|F|J⟩ before it zeroes the blocks, and with F_IJ over F̂′ the
   eigenvalues miss by 1.7e-3 and 4.4e-3. F̂′|0⟩ stays in the RAS space;
   the energy is invariant to a rotation within each subspace and not
   across them. F̂′ lowers the classes' least denominators (Si, Sr at
   ras121: 0.41, 0.45 whole, 0.30, 0.30 block; the average 0.19, 0.22), no
   intruder. The cut is the metric's, the same under both Focks; against
   the CAS(4,4) control the restriction drops kept functions in Sij, Srs
   and Sir alone.
2. **The extended space at +1 is enough for everything `[caspt2]`
   reads under F̂′**: dm1 to dm3, dm2f, dm3f and dm4f, to 1e-15 relative
   on every case, a random vector of each space among them. With f whole,
   dm4f at +1 misses (7.1e-2 on the doublet's random vector) and needs
   +2, up to 35 times the +1 space on the dimension ladder ([10, 2, 10] at 1/1);
   F̂′ avoids it, so `docs/rasscf.md`'s extended space does not change.
3. **The internal space, omitted, is worth −9.4e-5 (water's RASCI) to
   −1.9e-3 hartree (the average) under F̂′**, its least denominator 0.25
   to 2.5, no intruder; OpenMolcas omits it, and including it misses
   OpenMolcas by 1.1e-3 to 1.2e-3. It is reported, not built.
4. **OpenMolcas computes block/omitted** (#5482). **Open: IPEA.** At
   ε = 0.25 the docs' convention misses OpenMolcas's RASPT2 by 2.3e-4
   (1.8e-4 in the subspace-wise quasi-canonical orbitals), unexplained,
   while IPEA 0 agrees to 8e-9; a RAS IPEA run is held to the oracle
   alone.

**What the host could not check**: the classes' A and the couplings from
RDMs. S and b from RDMs at reach 1 match the oracle to 1.9e-14 relative
(#5479); A and the couplings have no host implementation, so the port
tests the device ones against the goldens' determinant blocks
(`results/goldens/`: `h0_<class>`, `sigma_<P>_<Q>`), which are their
only check.
