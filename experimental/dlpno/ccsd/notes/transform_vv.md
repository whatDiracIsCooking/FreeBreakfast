# transform_vv — `(μ̃ ν̃|K)` and `(i j|K)`

`src/transform_vv.rs` (#5734), checked by `tests/transform_vv.rs`. The
sets a pair's `B_vv` and `B_oo` are built from, by paper I's Scheme 1 over
the maps mp2's `(i μ̃|K)` runs over.

## The scheme

Aux shells are the outer loop, one rayon task each. For shell K:

1. one block `(μν|K)` over the AO shells of `L(K→μ) ∪ L(K→ν)`, both sides
   the same list;
2. `Cᵀ I_K C` with the PAOs of `L(K→μ̃)`, every one cut to the same AOs
   `L(K→ν)`. This is mp2's #5606 rule: a PAO cut to its own `L(μ̃→ν)`
   leaves errors that a domain's near-redundant combinations magnify by
   `λ^{−1/2}`, and here both indices would carry them;
3. `Cᵀ I_K C` with the LMOs of `L(K→i)`, LMO i cut to
   `L(i→μ) ∩ L(K→μ)`, as on the LMO side of `(i μ̃|K)`.

`function_shells` and `shells_covering` are mp2's.

## The storage

`LikePairs` keeps, per aux shell, its member list and one packed lower
triangle over it per function: `(p q|K)` is symmetric in p and q. The
reader `block(members, aux)` returns full `members² × aux` blocks for any
lists; an element outside a shell's list is zero. An LMO k of a pair's
interacting list can miss some K of the pair's fitting domain (k may not
be paired with the pair's other orbital), and then `(k l|K)` is the
integral of a product far from K.

| | PAO set | LMO set |
|---|---|---|
| formula | `Σ_K n_K (n_K + 1)/2`, `n_K = \|L(K→μ̃)\|` | the same, `n_K = \|L(K→i)\|` |
| butane, defaults | 2 892 210 (23 MB) | 46 410 (0.4 MB) |
| octane, defaults | 19 969 922 (160 MB) | 247 780 (2.0 MB) |

Over the pairs `pairs::classify` keeps. The PAO column is the dense count,
`naux · nao (nao + 1)/2`: at these sizes the extended domains span the
molecule (mp2's README, "Alkane scaling"), so every shell's PAO list is
full. Octane's LMO column is 78% of its dense count, 316 550.

## The bars

At zero thresholds both sets equal the dense transformation to 1e-12
elementwise (seen: 6.8e-14). In a truncated run the maps say which terms
are summed, so the reference is the dense transformation with the same
coefficients zeroed, and the bar is `BAR` of mp2's `tests/transform.rs`,
1e-12 relative to the largest element. The distance from the plain dense
integrals is printed: at the defaults butane's is 7e-14, since every map
is full. A case with diagonal pairs alone and looser cutoffs is there so
that something is cut (1.8e-2 from the dense, and still 1e-14 from the cut
reference).
