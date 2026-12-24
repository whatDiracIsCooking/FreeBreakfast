# fock — the Fock matrix's contraction, to second order

`src/fock.rs` (#6106), checked by `tests/fock.rs`: the derivative along v of
`../mp2_gradient`'s `fock_gradient(molecule, D, M) = ⟨M, F^(x)[D]⟩`, D and M
moving:

    ⟨M^v, F^(x)[D]⟩ + ⟨M, G^(x)[D^v]⟩ + Σ_y ⟨M, F^(xy)[D]⟩ v_y.

## The surface

| Item | When |
|---|---|
| `fock_hessian(molecule, basis, aux, fit, D, M)` | the matrix `⟨M, F^(xy)[D]⟩`, once for a D and an M |
| `two_electron_part(basis, aux, fit, D, M)` | its two-electron half alone |
| `fock_gradient_tangent(matrix, F^(x)[D], G^(x)[M], D^v, M^v, v)` | a direction: inner products |

## The two-electron matrix

`host_scf::two_electron_hessian` is the second derivative of
`E2[D] = ½ tr(D G[D])` at any symmetric D, positive or not. Since
`tr(D G[M]) = tr(M G[D])`,

    E2[D + s M] − E2[D − s M] = 2 s ⟨M, G[D]⟩,

with `s = |D| / |M|` in the Frobenius norm, so that neither matrix is lost
in the other's digits; a zero matrix takes `s = 1`, where the two energies
cancel. The Coulomb and the exchange parts are polarized apart.

## Decisions

- **The second term is `⟨D^v, G^(x)[M]⟩`**, `G^(x)` being symmetric between
  the two. M does not depend on the direction, so its 3N matrices are formed
  once, as `F^(x)[D]`'s are, and a direction builds no integral. The other
  route, `fock_gradient` at `(D, M^v)` and at `(D^v, M)`, is two whole
  gradients a direction.
- **The two sets of matrices are arguments**, not built here:
  `ScfReference` holds `F^(x)[D]`, and `RelaxReference` holds `G^(x)[F̄]` at
  the relaxed F̄, the M of the gradient's `fock` and `response` terms
  together. Building them again would be a second pass of `JkDerivative`
  for each.

## Results

Relative to the largest element. Host only, seeded random D, M, `D^v`, `M^v`.

| | (a), two directions | symmetry | row sums | D and M exchanged |
|---|---|---|---|---|
| bar | 1e-8 | 1e-10 | 1e-10 | 1e-11 |
| h2o | 2.5e-12 | 1.4e-15 | 4.9e-14 | 1.5e-14 |
| h2o_dimer | 6.6e-12 | 4.2e-15 | 1.5e-13 | 4.8e-14 |

(a) at 1e-3 bohr; at 2e-3 the worst is 2.3e-11 and at 5e-4 9.4e-12, so 1e-3
is where truncation and rounding meet.

On butane, two rayon threads on a 4-core cloud host with other jobs running:
the matrix 108 s and 1.1 GB, nearly all of it `two_electron_hessian`'s two
runs and their 42 three-centre tensors; a direction 1.2 ms, where one
`fock_gradient` is 4.4 s.
