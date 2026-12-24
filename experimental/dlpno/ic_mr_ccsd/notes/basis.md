# basis — the metric, its cut, and orthogonal amplitudes

`src/basis.rs` (#6318), checked by `tests/basis.rs` against
`experimental/ic_mr_ccsd`'s `metric.py` and `solve.py`, whose arrays
`reference/active.py` commits. The scheme and its reasons are that
prototype's `note/design.md`, "The metric and its cut"; this page is what the
local method adds.

    let metric = Metric::new(&plan, &space);        // once
    let basis = metric.basis(&ci, &fock, eta)?;     // once a CI vector
    let key = Key::new(Family::Sir, &[i], n);       // LMO i, V(i)'s n orbitals
    let r = basis.to_orthogonal(&key, &[r_ia, r_sir]);
    let d = basis.denominators(&key, &[f_ii], &f_rr);
    let t = basis.to_raw(&key, &t);

## One metric, any number of virtual orbitals

S_ρσ = ⟨0|τ_ρ† τ_σ|0⟩ joins only operators of one set of external labels, and
depends on that set only through i = j and r = s. The plan's `metric` block is
run once a CI vector over two core and two virtual orbitals, where every
coincidence is, and gives one small block S and one X for each family and
pattern:

| Family | Classes | Patterns |
|---|---|---|
| `Sir`, `Si`, `Sr` | a partner single and its double | one |
| `Sijr`, `Sij` | one | i ≠ j, i = j |
| `Srsi`, `Srs` | one | r ≠ s, r = s |
| `Sijrs` | one | the four |

A `Key` is a family at one LMO, one pair or none, with its own number of
virtual orbitals. The maps cut its arrays into orbits, sets of operators with
the same external labels but for their order, and apply the pattern's block to
all of them at once. A single and its double are always taken together, over
one set of orbitals: the projection off the single needs that.

**The arrays of a key** are the class's axes without the core ones,
column-major: `ia` `[a]`, `Sir` `[r, k, t, u]`, `Srs` `[r, s, t, u]`. A pair
i ≠ j has one more axis, the slowest, for (i, j) and (j, i). So a key's array
is a slice of the class's whole one at fixed core labels, or two such slices.

**The virtual orbitals need only be orthonormal.** The operators at r = s and
at r ≠ s have different blocks with the same eigenvalues, and are cut alike, so
X Xᵀ and the kept part of a state do not change when a key's virtual orbitals
are rotated. The test holds this for 1, 2 and 7 of them. The denominators do
change: they take the diagonal of F, so they want canonical orbitals.

## The cut

For the classes of a family in turn, singles first, M the functions to be cut
as columns over the plain operators:

1. M is the unit matrix, with the double's normal-order shift G in the
   single's rows (`normal_order_shift`);
2. M ← M − X₁ X₁ᵀ S M, off the singles kept;
3. the eigenvectors of Mᵀ S M with eigenvalues over 2η, over their square
   roots, are V, and M V joins X.

So X is over the plain operators from the start and nothing is carried back.
For `Sijrs`, `Srs` and `Sij`, which name each operator twice, X is made
symmetric in the two names to the last bit, as the executor assumes of the
amplitudes.

**The shift matters only where a single is cut.** With every single kept, step
2 takes it out again. None is cut in `h2o_sym`, `h2o_str` or the random
singlets: with the shift left out altogether every test on those five passed.
`cas44_weak` was added for it, `cas44`'s vector with one orbital nearly full
and one nearly empty (eigenvalues of `it` and `at` at 3.0e-5 and 2.2e-5): there
the same mistake fails the counts, the maps and the sums.

**`Sir` and a singles residual made elsewhere.** The raw residual of the plain
double holds −Gᵀ times that of the single: with ΔR_ia added to `ia`'s,

    R_Sir[r, 0, t, u] += γ_tu ΔR_ia[r],   R_Sir[r, 1, t, u] −= ½ γ_tu ΔR_ia[r].

`normal_order_shift(Class::Sir, gamma, n_active)` is G, `[k, t, u]`.

## The denominators

    d_k = ⟨0|τ̃_k† F τ̃_k|0⟩ − ⟨0|F|0⟩
        = Σ F_rr − Σ F_ii + (one number a kept function of the pattern).

The number has two parts: the active part of ⟨τ̃_k† [F, τ̃_k]⟩, and what is left
because |0⟩ is not an eigenvector of F. With x = (F − ⟨F⟩) c the second is
from (S at c + x less S at c − x) / 4, S being quadratic in the vector; so
`Metric::basis` runs the metric three times. The vectors c ± x are not
normalised: S's constants stand for ⟨0|0⟩, which is the same at both, and they
cancel. No floor is put under d here; the solver's is 0.1 hartree.

`first_order` divides by the same d.

## The other results

- `overlaps` is S t, for densities `Σ t (S t)`.
- `kept(keys)` counts the functions over a list of keys, with the metric's
  eigenvalues next to the cut on either side. For the classes that name an
  operator twice a rounded zero is always among those not kept.
- `Metric::basis` took 40 to 64 ms for four electrons in four orbitals and
  0.69 s for six, one run on a shared 4-core cloud box; at six the
  density matrices of rank 4 and 5 are made and not used.

## Results

At η = 1e-4, three seeded random singlets, `cas44_weak`, and the two CI vectors
of water. F is a seeded random one. The kept counts, over three LMOs and five
virtual orbitals, are equal in every class.

| | bar | `cas22` | `cas44` | `cas64` | `cas44_weak` | `h2o_sym` | `h2o_str` |
|---|---|---|---|---|---|---|---|
| S | 1e-12 | 1.8e-15 | 2.0e-15 | 2.7e-15 | 6.2e-15 | 5.3e-15 | 1.3e-15 |
| eigenvalues next to the cut | 1e-12 | 3.3e-15 | 4.6e-15 | 3.6e-15 | 3.6e-15 | 3.4e-14 | 2.1e-15 |
| X Xᵀ S | 1e-9 | 2.0e-15 | 3.5e-13 | 4.0e-14 | 4.3e-15 | 1.4e-11 | 3.3e-12 |
| X Xᵀ, relative | 1e-9 | 1.2e-15 | 6.2e-13 | 2.6e-14 | 4.6e-15 | 1.0e-11 | 5.5e-12 |
| X Xᵀ, absolute | none | 1.3e-15 | 4.8e-11 | 2.1e-13 | 6.4e-15 | 4.1e-8 | 7.2e-9 |
| X d Xᵀ, relative | 1e-9 | 3.1e-15 | 6.8e-13 | 5.0e-12 | 5.3e-11 | 3.2e-11 | 1.8e-11 |
| X d Xᵀ, absolute | none | 6.2e-15 | 6.5e-10 | 3.5e-11 | 3.0e-10 | 1.2e-7 | 4.9e-8 |
| Σ d of a class | 1e-9 | 2.6e-14 | 7.1e-12 | 5.9e-13 | 8.5e-14 | 2.7e-11 | 4.2e-11 |

`XᵀSX = 1` holds to 4.2e-13 (bar 1e-10) for keys of 1, 2 and 7 virtual
orbitals. X d Xᵀ is compared where no two kept eigenvalues of a block are
within 5e-6 of the larger; that leaves out `Srs` and `Sr` of `cas64`, whose
sums are held.

**Why X Xᵀ is relative.** It is the inverse of S over what is kept, so an error
δ in S is δ/λ² in it. Water's least kept eigenvalue is 4.6e-4 in `Srs` and
2.9e-4 in `Sir`, the elements of X Xᵀ reach 4.0e3, and one rounding of S,
1e-15, is already about 1e-8. The prototype does not
agree with itself any better: its own X Xᵀ from the metric over determinants
and from the generated terms, which differ by 5.3e-15 in S, differ by 2.1e-8
for `h2o_sym` and 3.8e-9 for `h2o_str`. Relative to the largest element of
the key, or as the projector X Xᵀ S, there is no such factor of 1/λ² and 1e-9
is a real bar.
