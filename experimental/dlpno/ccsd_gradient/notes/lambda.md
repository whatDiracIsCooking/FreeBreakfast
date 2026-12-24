# lambda — the Λ equations in the pair spaces

`src/lambda.rs`, checked by `tests/lambda.rs` (#6223). The method is
`../../README.md`, "The CCSD gradient", "The Lagrangian" and "The weak pairs".

## The solve

    ∂E_CCSD/∂t + Jᵀ λ = 0

over the singles and the strong pairs' doubles, J the derivative of the
truncated residual: `residual::Point::transpose`, not the canonical
equations projected. The iteration is the amplitudes': `Equations::updated`,
`λ − (∂L/∂t) / Δ`, and mp2's DIIS over the last 8 updates. The start is
`λ = 0`, whose one update is `−(∂E/∂t) / Δ`. `Point`, the residual's first
pass at t, is made once.

A diagonal pair takes `sym(t̄_ii)`, so its `Λ_ii` stays symmetric.

`solve` stops at a norm of `∂L/∂t` it is given, `RESIDUAL`, 1e-12, for the
gradient, or returns an error with the norm it reached. At the solution
`t̄_w` is whole, the energy having none of its own there, and
`energy::weak_adjoint` makes each weak pair's multiplier of it.

## The normalisation

`docs/ccsd_gradient.md`'s, `L = E + Σ λ Ω`, over what is stored: a pair
`i < j` has one residual, and `Λ_ij` is that one's. So with `λ1`, `λ2` that
document's, over every ordered pair, and its map to PySCF's `l1`, `l2`, in one
complete space:

    λ_i = λ1_i = 2 l1_i,
    Λ_ij = 2 λ2_ij = 2 (2 l2_ij − l2_ijᵀ) for i < j,   Λ_ii = λ2_ii = l2_ii.

It is that document's map written over this storage. No PySCF run is behind
it; #6227's canonical gate is what tests the multipliers against a reference.

## Results

h2o_dimer, four-point differences at 2.5e-3, relative to the derivative. The
amplitudes are solved again at each point; the last column but one is what
the solves' own residuals, 1e-12 at zero thresholds and 1e-13 at the others,
can leave in it, which the test asserts is under the bar.

| `dE_CCSD` along | zero thresholds | the defaults | `t_cut_pairs` 1e-3 | solves, at most | bar |
|---|---|---|---|---|---|
| every set's blocks | 6.1e-12 | 7.8e-12 | 7.1e-12 | 3.7e-10 | 1e-8 |
| `F_ij` | 1.1e-11 | 2.0e-12 | 1.2e-12 | 2.9e-9 | 1e-8 |
| the weak pairs' K, through `t_w` | | 2.0e-11 | 7.2e-10 | 7.5e-8 | 1e-7 |
| `⟨λ, b⟩` against `−⟨∂E/∂t, x⟩`, `J x = b` | | 4.5e-11 | | 1.4e-8 | 1e-7 |

**A diagonal pair's two ends are one orbital's**, copies in its blocks. A
direction that moves them apart makes `R_ii`, and so `t_ii`, unsymmetric,
where the forward is not one function of `t_ii`; the test's keeps them equal.
Geometry does.

## The cost

Host, 2 threads of a 4-core cloud box other work was running on, default
thresholds, to a norm of 1e-12:

| | the amplitudes | `solve` |
|---|---|---|
| h2o_dimer | 26 updates, 1.2 s | 29, 2.9 s |
| butane | 20 updates, 19 s | 22, 48 s |

At zero thresholds h2o_dimer's take 33 updates to the amplitudes' 30. An
update is one `transpose`, two to three residuals (`notes/residual.md`).
