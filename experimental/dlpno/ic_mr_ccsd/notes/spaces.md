# spaces — the natural orbitals of every class

`src/spaces.rs` (#6324), checked by `tests/spaces.rs`.

    let pairs = classify(&casscf.orbitals, &thresholds.ccsd)?;
    let spaces = Spaces::new(&casscf.orbitals, &pairs, &basis, &first, &thresholds.ccsd)?;
    let equations = spaces.equations(&casscf.orbitals, &pairs, &like, &thresholds.ccsd)?;

## The density

For one key of the first order (`notes/first_order.md`), over its domain,

    D_rr' = ⟨1|E_rr'|1⟩ = Σ t S t,   |1⟩ = T⁽¹⁾|0⟩,

t the raw amplitudes and S the metric. A class with two virtual labels has a
term from each, and both are needed: the r and the s of `Srsi` are not
equivalent. The pair ij (i < j) has the operators of (i, j) and of (j, i).

For `Sijrs` this is `fb_dlpno_mp2::pno::pair_density`, factor and all, so one
`t_cut_pno` means the same occupation in both parts. The dense densities are
made by the one formula for every class, `Sijrs` with them, and equal ccsd's.

| Space | Classes | Density | Cut at `t_cut_pno` × |
|---|---|---|---|
| PNO(ij) | `Sijrs` | ccsd's own, unchanged | 1 |
| V(ij) | `Sijr` | of `Sijr` | 1 |
| W(i) | `Srsi` | of `Srsi` | 1 |
| W(A) | `Srs` | of `Srs` | 1 |
| V(i) | `ia`, `Sir` | of the two, and the pair (i, i)'s | `singles_pno_scale`, 0.03 |
| V(A) | `at`, `Sr` | of the two, and W(A)'s | `singles_pno_scale`, 0.03 |

The natural orbitals over the cut diagonalize F⁰ among themselves, by mp2's
`Pnos::new`. A cutoff of zero keeps the domain.

**V(i) needs the pair (i, i).** `ia` is zero at first order at a CASSCF
reference, so `Sir`'s density knows nothing of the singles.

**V(A) needs W(A), for the same reason.** This one is not in the issue's table.
`at` is zero at first order too, and with two electrons in two active orbitals
no function of `Sr` is kept beside it. The density of the two alone is then
zero, V(A) empty at any cutoff, and `at` lost, although it is not zero in the
solution. Measured in the dense method, `at` and `Sr` held in the space, error
of the energy at the CASSCF's c, hartree:

| V(A) | `ethylene`, 17 virtuals | `butene`, 35 virtuals |
|---|---|---|
| empty | 1.2e-4 (4.9e-5 with c relaxed) | 1.2e-4 |
| of W(A)'s density, cut at 3e-9 | 0 (17 orbitals) | 1.0e-7 (28 orbitals) |

In CAS(4,4) `Sr` has functions, and the addition only makes the space larger.
There is one V(A) in a molecule, so its size costs little.

## What is returned

`Spaces::parts` are `FirstOrder::parts` in their order, each made anew in its
space: `virtuals` is the space, `residual` the domain's R⁰ carried into it, and
the amplitudes and energies from that, with the denominators at the space's own
Fock diagonal. So the first-order amplitudes a solve starts from are there.
Parts without a virtual label (`Si` with `it`, `Sij`) are unchanged.
`Spaces::part(family, lmos)` finds one; the pair (i, i) is `[i]`. A space can be
empty (`Sijr` of a far pair at 1e-6), and its arrays then are too.

`delta_e_pno`, by class, is the energy in the domains less the one in the
spaces, as mp2's `ΔE_PNO`. The strong pairs' own is ccsd's.

`Spaces::equations` is `Equations::new` with V(i) for the singles space of each
LMO of the region, so `ia` has one space in both parts. An LMO outside keeps
ccsd's. V(i)'s PAOs are those of i and of the active orbitals, more than the
pair (i, i)'s. ccsd's integrals count a PAO outside their own lists as zero;
in `butene` and `hexene` at the defaults no PAO of a V(i) is outside them. The
fitting domain is still the pair (i, i)'s.

`carried` takes a key's array through a matrix on every virtual label: from a
space into the region's with `Region::carry_in`, out with `carry_out`.

## Sizes

Orbitals of a space on `butene` in 6-31G, 35 virtuals, all 11 LMOs in the
region: mean, and least to most.

| `t_cut_pno` | V(i) | V(A) | V(ij) | W(i) | W(A) | ΔE_PNO, hartree |
|---|---|---|---|---|---|---|
| 1e-6 | 18.9 (15–25) | 24 | 1.1 (0–2) | 10.2 (7–13) | 15 | −9.6e-5 |
| 1e-7 | 24.3 (18–32) | 28 | 1.7 (1–3) | 16.5 (13–21) | 22 | −1.1e-5 |
| 1e-8 | 28.7 (23–35) | 30 | 2.1 (1–4) | 23.0 (18–28) | 26 | −1.2e-6 |

V(ij) is small because `Sijr` has one virtual label and at most two active
functions a pair and order here, so its density has a rank of at most four.

## Results

| Check | Bar | Worst seen |
|---|---|---|
| `zero()`, `h2o_sym` and `ethylene_90`: SSᵀ − 1 between a space and its domain | 1e-11 | 1.4e-14 |
| the same: ΔE_PNO of each class, hartree | 1e-12 | 2.1e-16 |
| `ethylene_90`: each of 42 densities against `reference/dense.py`'s, electrons | 1e-9 | 5.3e-15 |
| `butene` at 1e-6, 1e-7, 1e-8: orthonormal | 1e-11 | 4.8e-13 |
| the same: each space within the region's virtual orbitals | 1e-10 | 1.9e-13 |
| the same: each space within that of the next lower cutoff | 1e-10 | 8.4e-13 |
| the same: a space's size against its density's occupations over the cut | equal | equal |
| `butene`, one closed-shell residual in the spaces: the doubles' at no singles, against ccsd's own | equal | equal |

The densities are compared over the virtual orbitals of the committed `c.npy`:
each program turns its own by its overlap with those. The LMOs are matched by
their overlap, whose sign drops out.

A space is within the region's only as far as the region's domain keeps the
directions of the key's own (`notes/region.md`): exact in `butene`, where both
are the whole virtual space.
