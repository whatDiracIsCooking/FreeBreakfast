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

## The RASSCF: the 1s is held

The decision (#5778, question 2): **the tree should build the HEXS RASSCF
with the 1s held**, at the ground partner's 1s, every pair of RAS1's
orbital left out of the minimization. With the 1s relaxed the energy has
no minimum that keeps the core hole.

**No pair of the 1s is redundant.** A pair is redundant when its rotation
maps the determinant space into itself, so that the CI absorbs it. With one
orbital in RAS1 and exactly one hole there, the 1s holds one electron in
every determinant. A generator between it and a RAS2 orbital fills it or
empties it, and both leave the space; the core orbitals hold two electrons
and the virtual ones none, so those rotations leave it too. The pairs are
therefore `docs/rasscf.md`'s, every one between two different spaces. At
seeded rotations of the ground orbitals (`<molecule>_pairs.json`) every
pair of the 1s has |g| above 4.8e-4, up to 1.2, and every pair inside one
space, the redundant ones, below 2e-14. At two holes, DEXS, the 1s is empty
in every determinant and is one more virtual orbital: 1s–virtual is then
redundant, 1s–core and 1s–RAS2 are not.

**What the relaxed route does.** The projection fixes RAS1's occupation,
not which orbital is RAS1. A rotation of the 1s with an occupied orbital
moves the hole to that orbital, and the energy falls by the core
excitation. Each relaxed row of `results/rasscf/` asks it three ways:

- `rasscf_reference.route` from the ground orbitals ends near a stationary
  point with the 1s intact, and stops there because the Hessian is not
  positive definite: four negative eigenvalues, one for each orbital the
  hole can fall to (two inactive, two occupied in RAS2), the least −29 to
  −39 hartree. Water averaged has a fifth, its symmetry's (below).
- Newton from the held minimum over every pair reaches that kind of point
  to ‖g‖ < 1e-9 in all four cases. It is a saddle of index 4.
- A trust-region Newton that only goes downhill, from the same start,
  converges in all four to a true minimum, and the hole is gone from the
  1s: over 0.999 of the ground partner's 1s is in the inactive space,
  doubly occupied, and RAS1 holds an orbital of the heavy atom's 2s and 3s
  functions. So the minimum exists and is not the state wanted; the
  driver did not merely fail.

| Case | held: E | ‖g‖ | least eigenvalue | relaxed saddle: E | least eigenvalue | relaxed minimum: E |
|---|---|---|---|---|---|---|
| water, `ss` | −56.24939717 | 7.4e-11 | +0.0073 | −56.26398021 | −38.9 | −75.72101572 |
| water, `sa4` | −55.95699872 | 2.5e-14 | +0.0097 | −55.96597531 | −38.4 | −75.42088000 |
| ammonia, `ss` | −41.29372307 | 5.6e-11 | +0.0025 | −41.29988155 | −29.0 | −55.96078519 |
| ammonia, `sa4` | −41.17844240 | 4.4e-14 | +0.1109 | −41.18444020 | −28.6 | −55.77913949 |

Energies in hartree, the weighted one for `sa4`; the 1s's coefficient is
0.9958 (water) and 0.9963 (ammonia) held, 0.9965 to 0.9979 at the saddles.

**What holding costs.** The saddle is the relaxed core-hole state, and it
lies below the held minimum by 14.6 and 9.0 mEh (water, `ss` and `sa4`)
and 6.2 and 6.0 mEh (ammonia): 0.16 to 0.40 eV on an absolute excitation
energy. Reaching it takes a Newton step over negative modes with a check
that the 1s stays put, which is a different optimizer from `docs/rasscf.md`'s.

**A held route can still end on a saddle.** Averaged over water's four
roots, `mc1step` converged at −55.92470342 with one negative eigenvalue,
−0.058: from orbitals with the molecule's symmetry its gradient has no
component that breaks it. The descent leaves it for the minimum above,
32.3 mEh lower, where the third and fourth roots fall by 0.09 and 0.06
hartree and the orbitals no longer have the symmetry. The cached
`h2o_631g_hexs114_sa4` is that minimum. A program that starts from
symmetric orbitals and does not look at the Hessian reports the other
energy (`route_end` in the row has its roots), so a comparison has to say
which. The three other held routes ended on their minimum by themselves.
Whether another start reaches a lower held minimum was not asked.
