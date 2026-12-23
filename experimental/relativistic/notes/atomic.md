# atomic — the atom's spin-free X2C, one radial block per l (#5449)

`src/atomic.rs` is the atom's spin-free exact two-component Hamiltonian in
the shape `fb-stamps` would carry it: one radial block per angular momentum
l over the element's uncontracted primitives (`n_l` exponents, no m), and
an expansion of any per-l matrix to the atom's spherical AO block. It is
what #5455's diagonal local unitary approximation consumes: per l, `X`,
`R` and `h_X2C`, and `AtomicX2c::expand`.

## What was built

- `radial_block(z, l, exponents, coefficients)`: the radial S, T, V and
  `W = p·Vp` of a point nucleus, each in closed form (below).
- `x2c_block(radial, c)`: per l, the modified Dirac problem of dimension
  `2 n_l`,

  ```
  ⎡ V   T          ⎤ ⎡C_L⎤   ⎡ S   0     ⎤ ⎡C_L⎤
  ⎣ T   W/4c² − T  ⎦ ⎣C_S⎦ = ⎣ 0   T/2c² ⎦ ⎣C_S⎦ ε
  ```

  solved by `linalg::eigh_generalized`; its upper `n_l` solutions are the
  positive-energy ones, and

  ```
  X = C_S C_L⁻¹
  S̃ = S + Xᵀ T X / 2c²
  R = S^(−1/2) ( S^(−1/2) S̃ S^(−1/2) )^(−1/2) S^(1/2)
  h_X2C = Rᵀ [ V + T X + Xᵀ T + Xᵀ ( W/4c² − T ) X ] R
  ```

  with `X` from an LU solve of `C_Lᵀ Xᵀ = C_Sᵀ`. The block keeps the
  `n_l` positive-energy eigenvalues too.
- `atomic_x2c(z, shells, c)`: every l of an element's one-primitive
  shells, l ascending, remembering where each shell sits in its block;
  `AtomicX2c::expand(|b| &b.h)` (or `x`, `r`, `radial.s`, ...) the AO
  block in the shells' order, `(μ, ν)` the block's `(i, j)` where μ, ν are
  the same m of shells i and j, zero otherwise.

## The radial integrals

A function is `c N r^l e^{−α r²} Y_lm`, `Y_lm` real and orthonormal on the
sphere, `N` the radial norm, `N² ∫ r^{2l+2} e^{−2α r²} dr = 1`. Every
operator here is rotationally invariant, so its matrix is `δ_ll' δ_mm'`
times a radial integral. With `G(k, p) = ∫₀^∞ r^k e^{−p r²} dr =
Γ((k+1)/2) / 2p^{(k+1)/2}`, `p = α + β`, and the two functions' radial
parts `f_α = r^l e^{−α r²}`:

- **S** `= N_α N_β G(2l+2, p) = (2√(αβ)/p)^{l+3/2}`.
- **T**: the radial Laplacian of `f_β` is
  `f″ + 2f′/r − l(l+1) f/r² = [−2β(2l+3) + 4β² r²] f_β`, so
  `T = N_α N_β [β(2l+3) G(2l+2,p) − 2β² G(2l+4,p)]`, and with
  `G(2l+4,p) = G(2l+2,p) (2l+3)/2p`, `T = S (2l+3) αβ/p`, symmetric.
- **V** `= −Z N_α N_β G(2l+1, p) = −Z S κ_l √(p/π)`,
  `κ_l = l! 2^{l+1} / (2l+1)!!`, from
  `G(2l+1,p)/G(2l+2,p) = l! √p / Γ(l+3/2)` and
  `Γ(l+3/2) = (2l+1)!! √π / 2^{l+1}`.
- **W** `= ⟨∇μ| −Z/r |∇ν⟩`. The gradient of `f(r) Y_lm` is
  `f′ Y r̂ + f ∇Y`, the two parts orthogonal (`r̂·∇Y = 0`), and
  `∫ |r ∇Y_lm|² dΩ = l(l+1)`, so

  ```
  W = −Z N_α N_β ∫₀^∞ [ f_α′ f_β′ + l(l+1) f_α f_β / r² ] r dr.
  ```

  With `f_α′ = (l r^{l−1} − 2α r^{l+1}) e^{−α r²}` the integrand is
  `[l(2l+1) r^{2l−1} − 2l p r^{2l+1} + 4αβ r^{2l+3}] e^{−p r²}`, and
  `G(2l−1,p) = (l−1)!/2p^l`, `G(2l+1,p) = l!/2p^{l+1}`,
  `G(2l+3,p) = (l+1)!/2p^{l+2}` give

  ```
  W = −Z N_α N_β (l!/2p^l) [ [l > 0] + 4(l+1) αβ/p² ]
    = V ( p [l > 0] + 4(l+1) αβ/p ),
  ```

  the `[l > 0]` because at l = 0 the `r^{2l−1}` term's coefficient
  `l(2l+1)` vanishes (and its integral would diverge): for s functions
  `W = V · 4αβ/p`, the `4αβ r²` of `∇f_α·∇f_β` alone.

Each is then times the two coefficients (1 in an uncontracted set).

## The checks and the bars

`tests/atomic.rs`, on the atoms O, S and Br of `molecules.json` in
cc-pVDZ uncontracted (`molecules::uncontracted` of the carried set),
against `reference/atomic.py`'s PySCF arrays carried to the tree by
`common.TreeMole.to_tree`:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| S, T, V, W expanded vs `int1e_ovlp`, `int1e_kin`, `int1e_nuc`, `int1e_pnucp` (of the largest element) | 1e-10 | 4.4e-16 (S, every atom) |
| `h_X2C` expanded vs `sfx2c1e`'s `get_hcore` (of the largest element) | 1e-8 | 2.1e-15 (O) |
| per l, eigenvalues of `(h_X2C, S)` vs the `n_l` positive-energy eigenvalues of the `2 n_l` problem, each relative to itself | 1e-9 | 3.2e-12 (O, l = 0) |

PySCF's reference is `scf.RHF(mol).sfx2c1e()` with
`with_x2c.xuncontract = False`, the basis already uncontracted, so no
contraction step enters; its `approx` is the default `1e`, the X of the
whole one-electron problem, which on an atom is the atomic one. PySCF
builds `h_X2C` by a different route (in the basis of `C_L`, without `X`),
so the agreement is between two formulations, not one code path.

**The conditioning.** The `h_X2C` bar is set against `ε · cond(S)`, the
conditioning of `S^{−1/2}`. The uncontracted sets' S (the AO block, whose
condition number is the largest of its l blocks') has

| Atom | nao | cond(S) | ε · cond(S) |
|------|-----|---------|-------------|
| O | 26 | 2.31e2 | 5.1e-14 |
| S | 41 | 5.75e2 | 1.3e-13 |
| Br | 77 | 8.35e2 | 1.9e-13 |

(`reference/data/atomic/cond.json`), so 1e-8 is far above it and the
errors seen sit at it. The spectrum identity's errors, a few 1e-12, are
`cond(S)` times rounding again, the generalized eigenproblem's.

## Runs

The cloud container, `OMP_NUM_THREADS=2`. `reference/atomic.py` (from the
worktree root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/atomic.py`): O 1.22 s (the first
PySCF call's warm-up), S 0.02 s, Br 0.13 s on the first run; 0.04, 0.03
and 0.06 s on a rerun, which rewrote every file byte for byte.
`cargo test --locked --test atomic`: 0.3 s for the four tests (debug).
