# sparse_map — the sparse map and its operations (#5523)

`src/sparse_map.rs`: paper I's sparse map `L(f→φ)`, the index structure
of a CSR matrix with no values, and the operations every later module
(`domains`, `transform`, `prescreen`, `local_fit`) builds its maps with.
`../../README.md`, "Sparse maps", is the digest this module implements.

## The type

`SparseMap` holds the column count, the CSR offsets (`n_rows + 1`) and the
concatenated row lists. Every constructor and operation returns a map in
canonical form: each row strictly increasing (sorted, duplicate-free) and
below the column count, checked by a `#[debug_ensures]` on the one private
constructor every path goes through. Row `f` is `row(f)`.

| Operation | What | Dense equivalent |
|---|---|---|
| `from_dense(x, n_cols, n_rows, ε)` | `k ∈ L(f)` when `\|x[k + f n_cols]\| > ε` | the threshold |
| `from_lists(n_cols, lists)` | explicit lists, sorted and deduplicated | — |
| `inverse()` | `L⁻¹(f→φ) = L(φ→f)` | the transpose |
| `union(other)`, `intersection(other)` | same rows and columns | elementwise or, and |
| `chain(next)` | `L(f→h) = L(f→g) ⊂ L(g→h)` | the boolean product |
| `contract(group_of, n_groups)` | a group in when any member is | — |
| `expand(group_of)` | a group brings every member | — |
| `row_union(rows)` | the union of the listed rows | or over rows |

`from_dense`'s matrix is column-major with the **target** index fastest,
`x[k + f n_cols]`: a coefficient matrix `C_μi` (AO μ fastest, orbital i
the column) gives `L(i→μ)` directly, and each row's candidates are
contiguous.

Groups are given as each column's group index, `group_of[k]`; the map
from functions to groups is then the singleton lists `[group_of[k]]`, and
`contract` is the chain `L(f→φ) ⊂ L(φ→G)`, `expand` the chain
`L(f→G) ⊂ L(G→φ)` through its inverse. Contraction then expansion is the
smallest superset of the map that is closed under the groups. Groups by
atom are what keep the method invariant to rotating the molecule: a
solid-harmonic shell, and an atom's whole set of shells, is never split.

`row_union` returns a plain sorted list, not a map: a pair domain
`L(ij→μ̃) = L(i→μ̃) ∪ L(j→μ̃)` is `row_union(&[i, j])`, an extended domain
`row_union` over an orbital's pair partners. A whole map of such unions
is a chain, `L(ij→i) ⊂ L(i→μ̃)`.

## The linked-index rule

A loop nest scales linearly only when an unbroken chain of sparsity
relations links every index of it to every other. Then only the outermost
loop runs over a whole index set; each inner loop runs over a list of a
map, reached from the outer index through a chain of maps, whose length
does not grow with the molecule. An index left unlinked is a loop over
everything, and the step is quadratic or worse whatever the other maps
say. Building a step is choosing its outer index and a chain of maps from
it to each inner index; `chain` is how a missing link is made from the
ones the method has (`L(K→μ̃) = L(K→i) ⊂ L_ext(i→μ̃)`, the digest's
table).

## Costs

`inverse` and `union`/`intersection` are linear in the rows plus the
entries. `chain` is the sum over `f` of `Σ_{g ∈ L(f)} |L(g)|`, plus a
sort of each output row, with one marker array over the target set
reused across rows (it is not cleared, each slot holding the last row
that saw it). `contract` is a chain through the one-member map, linear
in the entries; `expand` costs its output, each present group's members.

## Checked by

`tests/sparse_map.rs`: property checks over 512 seeded `XorShiftRng`
draws each (seed 5523; each index set 0 to 9 members and each map's
density drawn, so empty rows, empty sets and full maps occur), every
operation against the same operation on a dense boolean matrix, and every
result checked canonical. Exact, no tolerance. A plain seeded loop, not
the tree's property runner: that runner's users are each named in the
weekly run's leg, which `experimental/` is not part of.
