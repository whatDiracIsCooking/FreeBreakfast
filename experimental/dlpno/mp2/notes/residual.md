# residual — the PNO residual, the energy and the Jacobi–DIIS solver

`src/residual.rs` (#5529), checked by `tests/residual.rs`. The digest's
"The pipeline", step 8 (`../../README.md`), is the method; this is what
the module decided.

## Input and layout

`Equations` holds plain arrays and computes nothing of its own:

- `n_occupied` and `fock`, the occupied Fock `F_ik` in the valence LMOs,
  column-major `n_occ × n_occ`, symmetric;
- `f_cut` (`Thresholds::f_cut`): a coupling with `|F_ik| < f_cut` is
  skipped, so zero sums every one;
- `pairs`, the kept pairs, each `i ≤ j` (`Pair`): `K^ij` in its own PNOs
  (`pno::Pair`'s exchange block, `n_ij × n_ij`), the PNO energies ε_a,
  and two partner lists, `kj` and `ik`. A `Partner` is the occupied
  index k, the index of the pair `{k, j}` (resp. `{i, k}`) in `pairs`,
  and the overlap `S^{ij,kl} = d^ijᵀ S̃_{ij,kl} d^kl`, `n_ij × n_kl`.

Only i ≤ j is stored, for T, K and R alike: `T^ji = T^ijᵀ`, so `T^ii` is
symmetric. A partner stored as `(j, k)` where the term wants `T^kj` is
read transposed; the residual reads `S^{kl,ij}` as `S^{ij,kl}ᵀ`.

## The equations

Paper I, Eq. 13, in the PNOs (orthonormal within a pair, so the k = i
term `F_ii S^{ij,ij} T^ij S^{ij,ij}` is `F_ii T^ij`, folded into the
diagonal):

    R^ij = K^ij + (ε_a + ε_b − F_ii − F_jj) T^ij
           − Σ_{k≠i} F_ik S^{ij,kj} T^kj S^{kj,ij}
           − Σ_{k≠j} F_kj S^{ij,ik} T^ik S^{ik,ij}

`residual` evaluates it for every pair, one rayon task each. `energy`
is Eq. 14, `pno::pair_energy` summed over i ≤ j:
`E = Σ_{i≤j} (1 + δ_ij)⁻¹ Σ_ab K^ij_ab (4 T^ij_ab − 2 T^ij_ba)`.
`jacobi` is one update, `T^ij_ab −= R^ij_ab / (ε_a + ε_b − F_ii − F_jj)`.

## The Hylleraas functional and its gradient

Over ordered pairs,

    E_H(T) = Σ_{ij} ⟨2 T^ij − T^ijᵀ, K^ij + R^ij(T)⟩,

`⟨A, B⟩ = Σ_ab A_ab B_ab`. Over the stored pairs it is
`Σ_{i≤j} (2 − δ_ij) ⟨2T − Tᵀ, K + R⟩`, since the ji term is the ij one
transposed throughout. At `R = 0` it is Eq. 14: `(2 − δ_ij) =
2 / (1 + δ_ij)` for δ ∈ {0, 1}, and `2 ⟨K, 2T − Tᵀ⟩ = ⟨K, 4T − 2Tᵀ⟩`.

**The gradient.** Write `R(T) = K + A T`, A linear, and `P T` for
`(P T)^ij = 2 T^ij − T^ji`. Then `E_H = 2 ⟨P T, K⟩ + ⟨P T, A T⟩`.

- P is self-adjoint on the ordered-pair inner product: `⟨P T, V⟩ =
  Σ 2⟨T^ij, V^ij⟩ − ⟨T^ji, V^ij⟩`, symmetric in T and V.
- A is self-adjoint: the diagonal term is; and
  `⟨V^ij, S^{ij,kj} T^kj S^{kj,ij}⟩ = ⟨S^{kj,ij} V^ij S^{ij,kj}, T^kj⟩`,
  which is the matching term of `(A V)^kj` because `F_ik = F_ki` and
  `S^{kj,ij} = S^{ij,kj}ᵀ`; the same for the ik sum. `f_cut` keeps it so,
  `|F_ik|` being symmetric, provided the partner lists are mutual (pair
  ij lists kj exactly when kj lists ij), which every pair list holding
  all partners present is.
- A commutes with P: `(A T)^ji = ((A T)^ij)ᵀ` (the two k sums swap under
  i ↔ j and transposition), which is `R^ji = R^ijᵀ`.

So `P A` is self-adjoint, and along a direction V (with `V^ji = V^ijᵀ`)

    dE_H · V = 2 ⟨P V, K⟩ + ⟨P V, A T⟩ + ⟨P T, A V⟩
             = 2 ⟨P V, K + A T⟩ = 2 ⟨V, P R⟩
             = 2 Σ_{ij} ⟨2 R^ij − R^ijᵀ, V^ij⟩,

the constant 2 the issue asks to confirm (the one-pair, one-PNO case:
`E_H = t (2K + D t)`, `dE_H/dt = 2 (K + D t) = 2R`). The stationary
point is `R = 0`, and there `E_H = E`. The test's stencil fixes the
constant: a wrong one would be off by a factor, not by 1e-10.

## The solver

`solve` starts at `T = 0` and repeats: the residual; stop when its
largest element is at most `Solver::tolerance` (1e-9 by default); else a
Jacobi update, then DIIS over the last `Solver::diis` (8) updates. The
iterate is `Σ c_m T'_m`, `T'_m` the m-th Jacobi update and `c` minimizing
`|Σ c_m R_m|` subject to `Σ c_m = 1`: `c ∝ B⁻¹ 1` for the Gram matrix
`B_mn = ⟨R_m, R_n⟩` (over the stored blocks), solved by
`linalg::cholesky_solve` after scaling B to a unit largest diagonal. A B
that is not numerically positive definite (nearly dependent residuals)
loses its oldest vector until it is. Running out of
`Solver::max_iterations` (100) updates is `Error::max_iterations_exceeded`,
and a non-finite residual `Error::divergence`; neither is a silent return.

## Decisions

- **Partners carry their overlap.** The module takes a pair list in which
  each pair names its kj and ik partners by index, each with its
  `S^{ij,kl}`; the reverse overlap is the transpose and is not stored
  separately. Each overlap is held twice (once per side): a prototype's
  simplicity over memory.
- **Only i ≤ j is stored**, and orientation is read off the partner's
  stored `(i, j)`.
- **DIIS error vectors are the residuals**, unpreconditioned, and the
  extrapolation solves the Gram system with the Lagrange constraint
  eliminated (`c ∝ B⁻¹ 1`), so the shared Cholesky solve serves instead of
  an indefinite bordered system.
- **The consistency of the pair list is an always-on contract**
  (`#[requires]` on `residual`, `jacobi`, `solve`): every block's size, each
  partner's pair being `{k, j}` or `{i, k}` with k ≠ i (resp. j), i ≤ j <
  n_occ. Its cost is one pass over the partners, far below a residual's.
  Positive denominators (`2 min ε_a > F_ii + F_jj`) are one too.
- **The Hylleraas functional lives in the test**, built from `residual`;
  the module's surface is `residual`, `energy`, `jacobi`, `solve`.

## What the tests show

Inputs as the issue states: one orthonormal space of dimension n, each
pair's PNOs the first n_ij columns of a random orthogonal matrix
(`S^{ij,kl} = Q_ijᵀ Q_kl`), F with diagonal in −1.5..−0.5, K in ±0.1
(symmetrized for i = j), ε in 0.5..3.

- **Stencil**, 100 cases, n_occ 2..6, n 3..12, n_ij in 1..=n, each
  off-diagonal pair kept with probability 0.7, `|F_ik| ≤ 0.05`,
  `f_cut = 0`, steps 1e-2 and 1: worst relative error 9.6e-13 (bar
  1e-10).
- **Solver against a dense solve**, 10 cases, n_occ 2..5, n 3..8,
  n_ij = n, every pair, `|F_ik| ≤ 0.3`: the dense A (one residual per
  unit vector) solved by faer's partial-pivot LU. 6 to 10 updates,
  `cond(A)` 2.0 to 4.1, `|ΔE|` at most 2.8e-10 (bar 1e-8).
- **F diagonal** and **`f_cut` above every off-diagonal**, 50 cases
  each: one Jacobi step from 0 is `pno::amplitudes` to 1e-14 relative,
  its residual is zero to 1e-14 of `max |K|`, and `solve` stops after one
  update.
- **The cap**: 2 updates on a coupled case is an error.
