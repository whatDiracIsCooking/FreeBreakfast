# active — the density matrices and an operator of the active space

`src/active.rs` (#6315), checked by `tests/active.rs` against
`experimental/ic_mr_ccsd`'s `rdm.py` and `terms/heff.py`, whose arrays
`reference/active.py` commits. Definitions are that prototype's
`note/ic_mr_ccsd.md`, "Reduced density matrices".

## One intermediate

A CI vector with k electrons taken out, for one sequence of k spins σ…ω:

    |q1…qk; σ…ω⟩ = qk_ω … q1_σ|c⟩

Everything is a product of two of these, summed over the 2^k sequences and
over the determinants of the N − k electrons left:

    Γk[p1, q1, …]  = Σ ⟨p1…pk|q1…qk⟩
    ⟨D'|W_k e_k|D⟩ = Σ ⟨p1…pk|_D' W_k[p1, q1, …] |q1…qk⟩_D

the second from the vectors of every determinant at once. So the operator
takes W as normal-ordered, where `heff.py` first turns it into generator
products: the two sides share no step. Past N electrons no sequence is left,
and Γk and W_k's action are zero without a special case.

A β operator also passes the α electrons. That sign depends on the sequence
alone, which bra and ket share, so it is left out.

## Layouts

Column-major, as the package. The CI vector is `[α string, β string]`, the
determinants likewise, α fastest; `heff.py`'s matrix has β fastest, and the
generator reorders it. The tensors are `[p1, q1, …, pk, qk]`, the first label
fastest. Γ is unchanged by swapping pairs and by swapping every p with its q,
so reading its labels in reverse order gives the same numbers. **W has
neither symmetry**: a row-major W must be turned round.

`operator` returns the scalar W_0 on the diagonal, and with no active orbital
nothing else.

## The root

`right_root` takes the eigenvector with the largest |⟨c|u⟩|² / ⟨u|u⟩, at the
phase that makes ⟨c|u⟩ positive, as `solve.py`'s `root`. A root with
|Im| > 1e-10 is an error with its value in it (`solve.py`'s bound). The CAS
determinants hold every spin: a singlet root that meets a triplet one exactly
would come back as any mixture of the two, and nothing here looks for that.

## The size

More than four orbitals is refused. Γ5 is 8 MB at four and 484 MB at six; at
four the most determinants are 36.

## Results

A seeded random singlet a case, coefficients W_0 to W_4 normal random numbers.
Absolute, but the operator, which is relative to its largest element.

| | bar | CAS(2,2) | CAS(4,4) | CAS(6,4) |
|---|---|---|---|---|
| Γ1 to Γ4 | 1e-12 | 1.1e-16 | 2.2e-16 | 1.8e-15 |
| Γ5 · x, x a unit vector | 1e-12 | zero | zero | 1.3e-15 |
| the traces, ranks 1 to 5 | 1e-12 | 6.7e-16 | 8.9e-16 | 2.7e-15 |
| the operator | 1e-12 | 4.4e-15 | 9.3e-16 | 5.8e-16 |

`right_root`, on matrices of 1, 2, 16 and 36 rows with roots 0, 1, 2, … and
known vectors, from every vector with noise added: the eigenvalue equation to
5.6e-14 (bar 1e-11), the root to 1.4e-13, the vector to 2.8e-14.
