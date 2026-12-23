# fock_gradient — the Fock matrix's derivative at a fixed density

`src/fock_gradient.rs` (#5760), checked by `tests/fock_gradient.rs`. In
`../../README.md`, "The final contraction", it is `⟨F̄, F^(x)⟩`.

## The two-electron part

With `A_P = (μν|P)` as a symmetric matrix per fitting function, the metric
V and `X_P = Σ_Q V⁻¹_PQ A_Q`, the contraction of a symmetric M with the
fitted matrices of D is

    ⟨M, J[D]⟩ = Σ_PQ ⟨A_P, M⟩ V⁻¹_PQ ⟨A_Q, D⟩
    ⟨M, K[D]⟩ = Σ_PQ V⁻¹_PQ tr(M A_P D A_Q)

and with `dV⁻¹ = −V⁻¹ dV V⁻¹`, `c^D_P = ⟨X_P, D⟩`, `c^M_P = ⟨X_P, M⟩` and
`G_P = D X_P M + M X_P D`, their derivatives are

    J: Σ_P ⟨M c^D_P + D c^M_P, A_P^x⟩ − Σ_PQ c^M_P c^D_Q V^x_PQ
    K: Σ_P ⟨G_P, A_P^x⟩ − Σ_PQ tr(M X_P D X_Q) V^x_PQ

`tr(M X_P D X_Q) = ½ ⟨X_P, G_Q⟩`, so the metric's matrix comes from the
`G` already held, one product of `naux × npairs` by `npairs × naux`. For
`J − ½ K`:

    Γ_P = M c^D_P + D c^M_P − ½ G_P
    V̄   = −c^M c^Dᵀ + ¼ [⟨X_P, G_Q⟩]

`Γ` is packed over the pairs `ν ≤ μ` with both orders summed, as
`contract_gamma` takes it. J's part alone would be two products
`contract_product` takes; `G_P` is not a product of a pair matrix and a
fitting vector, so the general form carries both.

## Decisions

- **X by a Cholesky solve of the whole tensor**, not from `Fit`: `Fit` is
  `L⁻¹ A` and keeps its L private, and the derivative needs `V⁻¹ A`.
- **The forward shares nothing with the derivative** but the integrals:
  `fock` is `host_scf`'s `Fit` and `jk`.
- **The stencil is the four-point one** at the issue's 1e-3 bohr. The
  two-point difference's h² truncation is past the 1e-7 bar on cc-pVDZ's
  core exponents (below), as #5660 found for `contract_gamma` itself.

## What the tests show

Random symmetric M and D in [−1, 1], four seeded unit directions a
molecule, errors of the gradient's largest component:

| | scale | four-point, 1e-3 | two-point, 1e-3 | sum rule |
|---|---|---|---|---|
| h2o | 9.5 | 3.7e-12 | 2.6e-7 | 3.2e-15 |
| h2o_dimer | 31 | 8.0e-13 | 1.5e-7 | 1.4e-15 |

`fock` against `S C ε Cᵀ S`, of the largest element:

- at the harness's 35 converged SCFs, at most 1.8e-12;
- at `../mp2`'s six goldens, 3.3e-12 (butane) to 2.3e-11;
- at `../mp2`'s computed SCFs (`TestMolecule::computed`), which the test
  does not run, 1.1e-11 (h2o) to 1.9e-10 (octane).

The difference is each SCF's own distance from self-consistency, not
`fock`'s: it falls with the orbital gradient the SCF stopped at (1e-10,
1e-9, and 1e-9 for the residual's largest element).
