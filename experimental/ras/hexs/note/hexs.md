# HEXS: the working spec

This note is the spec of milestone 114's prototype: what the core-hole
projection of a RAS wavefunction means here, the cases it is run on, and
the questions it leaves open, each with the issue that answers it.

## The definition

A spec is [`docs/rasscf.md`](../../../../docs/rasscf.md)'s
(`ras = [n1, n2, n3]`, `max_holes`, `max_electrons`, `active`) plus one
key, `min_holes`, a lower limit on RAS1's holes, α and β together, 0 when
it is not given. A determinant is in the space when

```text
min_holes ≤ h_α + h_β ≤ max_holes   and   e_α + e_β ≤ max_electrons
```

with h_σ its σ string's holes in RAS1 and e_σ its electrons in RAS3. HEXS
is `min_holes = 1`, DEXS `min_holes = 2`. The limit is on RAS1 only.

Write P for the projector on that space. The states are the eigenvectors
of P H P. Both limits read a string's class alone, so the space is a filter
on the string-class blocks of `docs/rasscf.md`, "The space": the string
sets and the block order are the RAS space's, and the blocks with
h_α + h_β < `min_holes` are left out. S² moves spins between the two
strings and leaves every orbital's occupation, so it maps the space into
itself and each root has a spin.

**What the projection is.** With RAS1 the core orbital, `min_holes = 1`
removes every determinant whose core is full, so the lowest roots of P H P
are core-excited states, which are high in the spectrum of H itself. That
is the core-valence separation of a RAS wavefunction, as Delcey, Sørensen,
Vacher, Couto and Lundberg give it for large numbers of highly excited
states (J. Comput. Chem. 40, 1789 (2019)). It neglects the elements of H
between determinants with the core full and with it open.

**The spec refuses**, beyond `docs/rasscf.md`'s refusals, each a
`ValueError` of `space.HexsSpace` naming the key:

- `min_holes` above `max_holes`: no determinant meets both;
- `min_holes` above 0 with n1 = 0: there is no RAS1 to hold a hole;
- `min_holes` above the holes RAS1 can hold, Σ_σ min(n1, n_cas − N_σ)
  (`docs/rasscf.md`, "The spec refuses");
- a negative `min_holes`.

## The cases

Water (`tools/emit/rasci_reference.py`'s) and the stretched ammonia
(`tools/emit/rasscf_reference.py`'s `STRETCHED_AMMONIA`), 6-31G with
cc-pVDZ-JKFIT, C1. The heavy atom's 1s is the one RAS1 orbital:
`active = [0, 3, 4, 5, 6]` in the SCF's order from 0 (the 1s, the two
highest occupied and the two lowest virtual orbitals), `ras = [1, 4, 0]`,
six active electrons, singlets.

| Case | `max_holes`, `min_holes` | Roots |
|---|---|---|
| the ground partner, `<mol>_631g_hexs114_ground` | 1, 0 | 1 |
| the HEXS roots, `<mol>_631g_hexs114` | 1, 1 | 4 |
| the DEXS root, water only, `h2o_631g_hexs114_dexs` | 2, 2 | 1 |

A RASSCF averaged over the HEXS roots at equal weights is `_sa4`.
`<mol>` is `h2o` or `nh3_str2`.

## The open questions

| # | Question | Answered by |
|---|---|---|
| 1 | How far must the extended space reach for the RDMs? A generator that refills the core leaves the space downward, to `min_holes − 1`, as one that opens it leaves upward. | #5777 |
| 2 | Does the RASSCF relax the 1s or hold it? A core-hole state is not the lowest state of its orbitals' Hamiltonian, only of the projected one: do the 1s's rotations let it collapse, and which of them are redundant? | #5778 |
| 3 | What does the projection cost against the unprojected roots it approximates? | #5779 |
| 4 | Which first-order functions does RASPT2 keep over a HEXS reference: those that refill the 1s, or only those that keep the hole? | #5781 (the recommendation); #5783 (OpenMolcas's) |
| 5 | What does OpenMolcas compute, in the CI, the orbital step and `&CASPT2`? | #5774 (its numbers and source); #5783 (the comparison) |
