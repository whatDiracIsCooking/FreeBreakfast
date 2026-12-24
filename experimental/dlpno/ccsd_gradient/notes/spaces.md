# spaces — the overlaps and carries between spaces, backwards

`src/spaces.rs`, checked by `tests/spaces.rs` on `tests/common/`'s seeded
system (#6201). The method is `../../README.md`, "The CCSD gradient", "The
carries" and "The spaces' adjoints".

## The carries

| Forward | Reverse | The argument's adjoint |
|---|---|---|
| `Bases::carried` | `carried_adjoint` | returned |
| `Bases::sandwiched` | `sandwiched_adjoint` | returned |
| `r2_ring::gathered` | `gathered_adjoint` | returned |
| `Bases::singles_in_pair` | `singles_in_pair_adjoint` | into each LMO's `t̄` |
| `Equations::singles_in_single` | `singles_in_single_adjoint` | into each LMO's `t̄` |

The first three return theirs, because a caller turns it (`x^e`, `ū`) before
it is added. The transpose of a carry is the carry the other way, so
`x̄` is `Bases::carried` or `sandwiched` from p to q, and no product is
written twice.

The last argument is `Option<&mut SpacesAdjoint>`. `None` is the Λ
iterations' path; what is returned does not depend on it, to the bit. A
caller in a loop passes `out.as_deref_mut()`.

`add_overlap` adds an `S̄^{p,q}` made elsewhere, as `ring`'s nest makes them:
it turns it for p > q and drops it for p = q.

## From the overlaps to the orbitals

`orbitals_adjoint` takes every overlap's and Fock block's adjoint at once.
For each space x, over every space y it meets, a pair's or an LMO's,

    Y_x = Σ_y Q_y (S̄^{x,y})ᵀ,     Q̄_x += S̃ Y_x + 2 F̃ Q_x sym(f̄_x),
    S̃̄ += ½ Σ_x Q_x Y_xᵀ,          F̃̄ += Σ_x Q_x sym(f̄_x) Q_xᵀ,

each stored overlap met from both its ends, transposed at the second. So
there is one product with `S̃` a space, whatever the number it meets, and
`½ Σ_x Q_x Y_xᵀ` is symmetric without being symmetrized: the two ends of an
overlap give a matrix and its transpose.

`OrbitalsAdjoint` is every `Q̄`; the integrals' share (`blocks`) adds into the
same arrays.

## Decisions

- **`S^{i,i}` and `S^{p,p}` have no adjoint**: the identity at every geometry.
  `singles_in_single` does multiply by the `S^{i,i}` it stores, so its reverse
  multiplies `ȳ` by it too.
- **The spaces are summed in order**, a few at a time, each one's share made
  on the caller's pool: the same to the bit on any number of threads, with no
  accumulator a thread, and the shares of all pairs never held together.

## The seeded system

`tests/common/mod.rs`' head is its account: what is random and what is tied,
and what the 1e-10 bar means. Nine pairs of four LMOs, 03 missing, 02 and 13
weak, 13 with no orbital. That choice is not free: with the pair 13 missing
too and 02 the empty one, no term of the ring had four different overlaps in
one product. `the_system_has_the_cases_that_matter` holds it.

## Results

Four-point stencil at a step of 1/8, each array moved alone; the largest
error over `Σ |x̄ v|`, bar 1e-10, rounding over the step:

| | Argument and overlaps |
|---|---|
| `carried`, every (p, q) both ways | 1.1e-15 |
| `sandwiched`, the same | 5.0e-15 |
| `gathered`, every (p, q, r) | 9.1e-15 |
| the singles in a pair | 1.2e-14 |
| the singles in an LMO's space | 5.8e-15 |

To the orbitals: `Q̄` 2.0e-15, `S̃̄` 7.3e-16, `F̃̄` 1.8e-17.
