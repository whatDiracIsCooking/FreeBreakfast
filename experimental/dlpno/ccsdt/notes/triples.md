# triples — the list, the domains and the natural orbitals

`src/triples.rs` (#6236), checked by `tests/triples.rs`: which triples the
method has, and the space each one's amplitudes and integrals live in.

## The list

`list(pairs)`: ijk with i ≤ j ≤ k, not all equal, whose pairs ij, jk and ik
are all kept (strong or weak) and at least one strong. i = j = k has no
amplitude in a closed shell: three electrons in one orbital. A diagonal pair
is always strong, so iik and ikk are in whenever ik is kept, and only a
triple of three orbitals with three weak pairs is left out by the last
condition. n LMOs with every pair kept have C(n + 2, 3) − n triples.

`Triples::find([i, j, k])` takes the orbitals in any order and returns the
triple's position t and `at`, where each of them sits in it:
`lmos_t[at[n]] = asked[n]`. T3 is unchanged when the three (orbital,
virtual) pairs are permuted together, so the amplitude asked for is the
stored one with virtual n on index `at[n]`. With two orbitals equal either
order of the two is right, and one is returned.

## The domains

- **PAOs**: the union of the three LMOs' `L(i→μ̃)` at `t_cut_do_triples`.
- **Fitting functions**: the union of their `L(i→K)` at `t_cut_mkn_triples`.

Both are whole atoms, by mp2's `Domains::new` at the triples' cutoffs over
the same pair list, so an atom is in by the pairs' own rule.

**The stored `(i μ̃|K)` cover them.** LMO i's slab runs over its extended
domains, the union over every j paired with i of j's own domain. The three
pairs of a triple are kept, so i's slab holds j's and k's domains at the
pairs' cutoffs, and the triples' cutoffs are no tighter than those (the
fitting one is ten times looser by default). A cutoff that gives an LMO an
atom its pairs do not have is an error, since the missing integrals would
otherwise count as zero without a word. So is one that leaves an LMO with an
empty domain, as in `../ccsd`'s `pairs`.

## The density

    D^ijk = (D^ij + D^jk + D^ik) / 3,    D^ij = T̃ᵀ T + T̃ Tᵀ,

mp2's `pair_density`, its `1/(1 + δ_ij)` included, of the pair's doubles in
the pair's own space. In the triple's quasi-canonical PAOs `T` (`Q = T` of
`Paos::domain`) that is `S D^ij Sᵀ` with `S = Tᵀ S̃ Q_ij`, a projection where
the pair's domain reaches past the triple's.

The spaces and doubles are arguments, one of each per kept pair, so the
converged CCSD doubles in their PNOs, the SC-LMP2 ones (`Pairs::amplitudes`,
what a weak pair keeps for good) and a test's random ones all go in alike.

A `Density` holds the domain with D. It is made when asked for and not kept:
a caller that wants TNOs at several cutoffs makes it once.

## The TNOs

`Density::tnos(cutoff)`: D's eigenvectors of occupation at least `cutoff`,
all of the domain's at 0, and the Fock block diagonalized in their span
(mp2's `Pnos::new`). It returns `../ccsd`'s `Space`, so its overlaps and Fock
block are that crate's. The spaces of one triple are nested: what a cutoff
keeps, a lower one keeps too.

## Results

Zero thresholds, SC-LMP2 amplitudes, largest absolute error over the
triples (bar 1e-12); `S` is against the canonical virtuals, and the dense D
is averaged from amplitudes of the oracle's integrals:

| | triples | `S Sᵀ − 1` | D | D, random doubles in random bases |
|---|---|---|---|---|
| h2o | 16 | 2.6e-14 | 6.1e-16 | 1.3e-15 |
| h2o_dimer | 112 | 2.3e-14 | 6.1e-16 | 3.6e-15 |
| butane | 442 | 1.0e-13 | 5.1e-16 | |

The defaults, SC-LMP2 amplitudes, TNOs a triple (mean, most):

| | triples | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 0 |
|---|---|---|---|---|---|---|
| h2o | 16 | 17.6, 19 | 19.0, 19 | 19.0, 19 | 19.0, 19 | 19.0, 19 |
| h2o_dimer | 112 | 17.8, 22 | 22.6, 28 | 25.0, 31 | 26.9, 33 | 38.0, 38 |
| butane | 442 | 24.8, 35 | 36.3, 46 | 44.2, 59 | 49.9, 68 | 88.6, 89 |

The nesting holds to 1.3e-11 (bar 1e-10).

**Orthonormality has a floor.** `Qᵀ S̃ Q − 1` is at most 1.5e-14 on the two
water cases and 4.6e-13 on butane, against a bar of 1e-12, but for 44 of
butane's 2210 spaces, up to 1.2e-10. They belong to 14 triples whose PAO
domain keeps an overlap eigenvalue of 2.1e-7 of the largest. Any orthonormal
basis of a span that holds a direction of eigenvalue λ has a column of norm
at least λ^{-1/2}, so forming `Qᵀ S̃ Q` alone rounds at `u |Q|ᵀ |S̃| |Q|`, up
to 1.6e-10 here (`../../mp2/notes/pao.md`, "Orthonormality near the cutoff").
The test holds a space to 1e-12 where that unit is below 1e-12, and to √nao
of its own units where it is not. The direction has a small occupation:
at a cutoff of 1e-7 all 14 are under 1e-12, and at 1e-9 within 8.4e-12.
