# boys — the Foster–Boys functional to second order (#5759)

`src/boys.rs`, checked by `tests/boys.rs`. What `localize`'s adjoint needs
of the functional `../mp2/src/localize.rs` maximizes
(`../../mp2/notes/localize.md`).

## The surface

- `gradient(d, n)`: `Q_ij`, a quarter of `∂L/∂κ_ij`.
- `hessian_vector(d, n, v)`: `H v`, `H = ∂²L/∂κ∂κ` (not divided by 4).
- `solve(d, n, b, tolerance)`: `H z = b` at a maximum.
- `pair_count(n)`, `pair_index(i, j)`: a vector over the rotations holds
  i < j, column by column of the strict upper triangle.

`d` is the three dipole matrices in the orbitals, `n × n` each, one after
another, as `dipole_integrals` lays out the AO ones.

## The derivatives

The orbitals are `C exp(A)`, `A_ji = κ_ij = −A_ij` for i < j, so i gains
`κ_ij` of j: the sense of the forward's angle θ. Then `D → e^{−A} D e^A`
and, with `[X, Y] = XY − YX`, per component and summed over x:

    L'(a)     = 2 Σ_i D_ii [D, A]_ii = 4 Σ_{i<j} a_ij D_ij (D_ii − D_jj)
    L''(a, b) = Σ_i 2 [D, A]_ii [D, B]_ii + D_ii ([[D, A], B] + [[D, B], A])_ii

With `E = [D, B]` and `G = [B, diag(D)]`, both symmetric, the coefficient
of `a_ij` is

    (H b)_ij = Σ_x 4 D_ij (E_ii − E_jj) + 2 E_ij (D_ii − D_jj) + 2 [G, D]_ij,

two products of n × n matrices per component. The third term is
`Σ_i D_ii [[D, A], B]_ii = tr([D, A] G)`. For one plane it is
`Σ_x 16 D_ij² − 4 (D_ii − D_jj)² = −16 P_ij`, the forward's
`P cos 4θ + Q sin 4θ` differentiated twice. H is the symmetric second
derivative of `L(exp(A))` whether or not the orbitals are stationary; only
at a stationary point is it also the derivative of the gradient carried
along with the orbitals.

## Decided

- **The gradient is Q, the Hessian is L's.** Q is the forward's quantity
  and the issue's; so `H κ = −4 dQ`, and the factor is at the caller.
- **Unpreconditioned conjugate gradients.** The systems have
  `n (n − 1) / 2` unknowns, 78 on butane.
- **The tolerance is on the true residual.** When the recurrence's reaches
  it, the residual is formed again from z, and the iterations restart from
  it if it is not there yet.
- **Definiteness.** A direction p with `−pᵀHp / pᵀp` at or below 1e-12 of
  the largest met is an `Error::numerical`: negative at a saddle, zero
  where a rotation leaves L unchanged (a triple bond's LMOs
  about its axis), and there the LMOs have no derivative. A right-hand side
  with no component along such a direction does not meet it, and its z is
  right all the same.

## Checked by

60 seeded cases, n in 2..=13, D uniform in [−1, 1] and symmetric; errors
relative to `|a| |H b|` for the Hessian and `|a| |∇L|` for the gradient, not
to the product itself, which a random direction makes accidentally small:

| Check | Bar | Worst seen |
|---|---|---|
| `⟨a, H b⟩ = ⟨b, H a⟩` | 1e-12 | 3.9e-16 |
| `⟨a, H a⟩`, second difference, step 1e-3 | 1e-6 | 6.7e-7 |
| `4 ⟨Q, a⟩`, central difference, step 1e-4 | 1e-6 | 1.3e-8 |
| `\|H z − b\| / \|b\|`, `h2o`, `h2o_dimer`, `butane` | 1e-10 | 2.7e-16, 5.5e-11, 8.7e-11 |

The solve is run at a tolerance of 1e-10, its bar.

**The steps.** The direction has `|A| = 1` (Frobenius), so for n = 2 its
angle is `t/√2`, and L's frequency of 4 in the angle gives the truncation
exactly: `(4h/√2)²/6` of the first derivative, `(4h/√2)²/12` of the second.
At 1e-3 those are 1.33e-6 and 6.7e-7. The issue gives the gradient the
Hessian's step and bar; at that step a right gradient misses the bar by
that third, so its step is 1e-4 and the bar is unchanged:

| Step | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|
| gradient | 1.3e-4 | 1.3e-6 | 1.3e-8 | 1.5e-10 |
| Hessian | 6.7e-5 | 6.7e-7 | 4.6e-7 | 4.6e-5 |

(The Hessian's rounding, `ε L / h²`, meets its truncation near 3e-4.)
