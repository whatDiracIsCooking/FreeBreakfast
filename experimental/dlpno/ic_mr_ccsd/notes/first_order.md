# first_order — the pair energies with the active space, and the region

`src/first_order.rs` (#6322), checked by `tests/first_order.rs`.

    let regions = Regions::new(&casscf, &molecule, &thresholds.ccsd.mp2)?;
    let basis = metric.basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)?;
    let first = FirstOrder::new(&plan, &regions, &basis, &thresholds)?;

## The amplitudes

For one `Key`, an active family at no LMO, one or two,

    R̃⁰ = Xᵀ R⁰,   t̃ = −R̃⁰ / max(d, 0.1),   E = Σ t̃ R̃⁰,

R⁰ the plan's `first_order` block, `⟨0|τ† H|0⟩`, on the region of the key's own
LMOs, and d `Basis::denominators`: F⁰'s diagonal over the LMOs and the
region's quasi-canonical virtual orbitals, and the active part of
`notes/basis.md`. The floor of 0.1 hartree is the solver's in
`../../ic_mr_ccsd/solve.py`.

| Region of | Families |
|---|---|
| no LMO | `Sr` with `at`, `Srs` |
| i | `Sir` with `ia`, `Si` with `it`, `Srsi`; and the pair (i, i)'s `Sijr`, `Sij` |
| i < j | `Sijr`, `Sij` |

`Sijrs` is the closed-shell part's. The block needs the bare h, with the field
of every doubly occupied orbital outside, which is the region's `h`, so a
region of one LMO gives the same R⁰ as a larger one but for its lists.

A `Part` has a key's raw R⁰ and raw amplitudes in its own domain, the domain's
orbitals, and the energy by class. `Σ t R⁰` over the raw arrays is the energy
too. Parts are kept for the keys whose LMOs are all in the region.

LMOs do not diagonalize F⁰, so an energy here depends on the localization, and
the dense one is made over the same Foster–Boys orbitals.

## The region

ε_iA is LMO i's energy over `ia`, `it`, `Si`, `Sir` and `Srsi`, the classes
that have i alone; **the pair (i, i) is not in it**. The region is every i with
|ε_iA| ≥ `t_cut_active`, and

    ΔE_active = Σ_{i outside} ε_iA + Σ_{i ≤ j, an end outside} (E_Sijr + E_Sij).

An empty region is an error. Without active orbitals there is no such class,
and the result is empty: no region, no part, ΔE_active zero.

ε_iA at the defaults, hartree, by the centroid's distance from the active
orbitals':

| LMO | bohr | `butene` | `hexene` |
|---|---|---|---|
| C=C σ | 0.0 | −1.78e-2 | −1.78e-2 |
| the four bonds around it | 2.3 | −7.1e-3 to −7.8e-3 | −7.2e-3 to −7.9e-3 |
| two C–H of the next carbon | 4.1 | −9.7e-4 | −9.8e-4 |
| its C–C | 4.6 | −4.7e-4 | −4.8e-4 |
| three bonds further on | 6.1, 7.0 | −1.2e-4 to −1.5e-4 | −1.3e-4 to −1.4e-4 |
| two C–H | 8.5 | | −2.6e-5 |
| a C–C | 9.4 | | −2.6e-5 |
| two C–H | 10.7 | | −4.9e-6 |
| a C–H of the end | 11.7 | | −7.7e-6 |

## The prescreen

An LMO far away gets the dipole estimate of its ε_iA, by
`fb_dlpno_mp2::prescreen`'s own formula, with the active space as a few of its
orbitals:

- each natural orbital, occupation n, with its dipoles to the quasi-canonical
  PAOs of the active space's domain times √(n/2), as the formula is for two
  doubly occupied orbitals: `Srsi` at a distance;
- one at the mean centroid with the three dipoles `(D − ⟨D⟩)|0⟩` has, D the
  active electrons' dipole, over √2, and no excitation energy: `Sir`.

`it` and `Si` take an electron from the LMO to an active orbital and have no
dipole part. An LMO whose estimate is below `t_cut_active`/100 is not computed:
it is outside the region, ΔE_active has the estimate, and its pairs are left
out. Everything else is made only for the LMOs that remain, whose number does
not grow with the molecule.

The estimate itself is compared, not its collinear bound, which is 3 to 6 times
larger on `hexene`. And there is no guard by differential overlap, as pairs of
LMOs have: the CASSCF's π orbitals still have a differential overlap of 5e-4
with an LMO at 11 bohr, so the pairs' 1e-5 would let nothing in `hexene`
through. The factor of 100 is the margin for both.

| `hexene`, bohr | estimate | ε_iA | its pairs |
|---|---|---|---|
| 10.7 (two) | −4.8e-6 | −4.9e-6 | −2.8e-6 |
| 11.7 | −6.0e-6 | −7.7e-6 | −1.7e-6 |

These three are the ones left out at `t_cut_active` 1e-3 (cut at 1e-5); the
last column is what is lost, their pairs with every LMO. At 1e-4 and 1e-5
nothing in `hexene` is far enough, and at 0 nothing ever is.

## The cost

Near the active space every LMO and every pair needs a region of its own, 153
in `hexene`. Almost all of a region's time was its AO integrals: with them it
took 0.57 s at one LMO and 1.3 s at a pair of far ones, without 0.02 s and
0.07 s (two threads of a shared 4-core cloud box, others at work). `Regions::holding`
makes them once for the union of the lists, and each region is cut from those with
the same bits. That is `naos² naux` numbers over the near LMOs' lists,
34 MB for the whole of `hexene`, and is dropped at the end.

## Results

| Check | Bar | Worst seen |
|---|---|---|
| the energy of each class but `Sijrs`, `h2o_sym` and `ethylene_90` at `zero()`, against `reference/dense.py`, hartree | 1e-9 | 4.6e-15 |
| `Σ t R⁰` over the raw arrays against the energy, every key of the same | 1e-12 | passed |
| `hexene`'s region at `t_cut_active` 1e-5, 1e-4 and 1e-3 | nested | 14, 11 and 5 of 17 |
| `butene`'s at 1e-4 | within one of `hexene`'s | 11 of 11 |
| ε_iA of an LMO the prescreen drops | `t_cut_active`/10 | 7.7e-6 of 1e-4 |
| parts and ΔE_active against every LMO in the region, `hexene`, hartree | 1e-12 where nothing is prescreened | 0 at 1e-5 and at 1e-4 |
| the same at 1e-3 | the pairs lost and the estimates' errors | 9.1e-6 |

`at`, `it` and `ia` are zero at a CASSCF reference (`at` 1e-11 hartree in
`hexene`), and with two electrons in two active orbitals so are `Sr` and `Si`
here.
