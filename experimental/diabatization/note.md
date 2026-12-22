# The working equations

Property-based quasi-diabatization in the state space, as this package
implements it, in the code's notation. Each section names the issue of
milestone 96 that implements it. The functional and its family are the
literature's (cited at the end, each entry still to be checked); the
derivations below are this note's own, written to be checked line by line,
and where the package makes a choice the literature leaves open the choice is
marked **Choice**.

## Notation

| Symbol | What |
|---|---|
| `N` | the number of adiabatic states diabatized together |
| `ψ_I(R)` | adiabatic state I at geometry R; real |
| `E` | the diagonal N×N matrix of adiabatic energies |
| `Ō^k` | property k's real symmetric N×N matrix in the adiabatic basis, `Ō^k_IJ = ⟨ψ_I|ô_k|ψ_J⟩` |
| `w_k ≥ 0` | its weight |
| `U` | an N×N orthogonal matrix, a function of the geometry alone; column A is diabat A |
| `O^k = Uᵀ Ō^k U` | property k in the diabatic basis |
| `A, B` | diabatic state indices |

Code: every matrix is row-major `[f64]`, entry `(r, c)` at `r·N + c`
(`src/functional.rs`).

## 1. The functional (#4996)

The diabats are

```
φ_A = Σ_I U_IA ψ_I          W = Uᵀ E U
```

and `U` is chosen to maximize

```
f(U) = Σ_k w_k Σ_A (O^k_AA)²,      O^k = Uᵀ Ō^k U.
```

Because `U` is orthogonal, `Σ_{A,B} (O^k_AB)² = ‖Ō^k‖²_F` does not depend on
`U`, so maximizing the diagonal's weight is minimizing the off-diagonal's: the
diabats are the states in which the properties are as nearly diagonal,
jointly, as they can be. When every `Ō^k` is diagonal in one common basis `V`
(they commute), `f` reaches its bound `Σ_k w_k ‖Ō^k‖²_F` there, and only
there if the properties tell every pair of states apart.

## 2. The scheme is the operator list (#4996)

The family differs only in which operators go into the stack:

| Scheme | Operators `ô_k` | Count |
|---|---|---|
| Boys (dipole) | `x, y, z` (the electronic dipole components) | 3 |
| atom-centred Φ | `1/|r − R_K|` at chosen nuclei K | one per chosen nucleus |
| Pipek-Mezey / fragment charge | the population projectors `N_K` of atoms or fragments K | one per atom or fragment |
| Edmiston-Ruedenberg, fitted or on a lattice | the charge operators of a fitting set or lattice, orthonormalized in the Coulomb metric | one per fitting function or lattice point |

DQ and DQΦ (Hoyer and Truhlar) are the dipole, the quadrupole's trace and Φ
together, which is why the weights below matter.

Facts that hold for the whole family:

- **A multiple of the identity changes nothing but a constant.** `U` is
  orthogonal, so `Uᵀ(Ō^k + c_k·1)U = O^k + c_k·1`: each `O^k_AA` moves by
  `c_k`, every `O^k_AB` (A ≠ B) is unchanged. Then

  ```
  f' = Σ_k w_k Σ_A (O^k_AA + c_k)²
     = f + Σ_k w_k (2 c_k Σ_A O^k_AA + N c_k²)
     = f + Σ_k w_k (2 c_k tr Ō^k + N c_k²),
  ```

  and `tr O^k = tr Ō^k` does not depend on `U`. The offset
  `Σ_k w_k (2 c_k tr Ō^k + N c_k²)` is `U`-independent, so the maximizer is
  the same: the origin of the dipole and the nuclear-charge part of a
  population are irrelevant. The pair angle of §3 sees only the differences
  `O_AA − O_BB` and `O_AB`, so it is unchanged too, rounding aside.
- **The weights are dimensional when operator types are mixed.** `w_k (O^k)²`
  has the units of `w_k` times property k's squared; adding a dipole
  (bohr) and a Φ (1/bohr) term means `w` converts between them, and the
  maximizer depends on that choice. Within one type (Boys' three components)
  equal weights are the natural choice and the scale drops out.
- **Where the properties stop distinguishing two states, the maximum is
  degenerate and `U` jumps.** If every `Ō^k` restricted to a pair has equal
  diagonal and zero off-diagonal in some basis of the pair, `f` is flat along
  that pair's rotation, the maximizer is not unique, and a small change of
  geometry can move it by a finite angle. Nothing in the functional prevents
  this; it is a property of the operator list at that geometry.

## 3. The two-state step (#4996)

**The rotation convention.** `R_AB(θ)` is the identity except in the
`(A, B)` block, where

```
R_AA = cos θ    R_AB = −sin θ
R_BA = sin θ    R_BB =  cos θ
```

so `U R_AB(θ)` turns column A to `cos θ u_A + sin θ u_B` and column B to
`−sin θ u_A + cos θ u_B`. In exponential form `R_AB(θ) = exp(κ)` with
`κ_BA = θ`, `κ_AB = −θ`, every other entry zero.

**The pair's entries after the rotation.** Write `c = cos θ`, `s = sin θ`,
and for each k

```
m_k = (O^k_AA + O^k_BB)/2     a_k = (O^k_AA − O^k_BB)/2     b_k = O^k_AB.
```

`O' = R ᵀ O R` has, in the pair's block,

```
O'_AA = c² O_AA + 2cs O_AB + s² O_BB
O'_BB = s² O_AA − 2cs O_AB + c² O_BB
O'_AB = cs (O_BB − O_AA) + (c² − s²) O_AB.
```

Substituting `O_AA = m + a`, `O_BB = m − a` and using `c² + s² = 1`,
`c² − s² = cos 2θ`, `2cs = sin 2θ`:

```
O'_AA = m + a cos 2θ + b sin 2θ
O'_BB = m − a cos 2θ − b sin 2θ
O'_AB = −a sin 2θ + b cos 2θ.
```

So `m_k` is fixed and `(a_k, b_k)` turns, as a plane vector, by `−2θ`:
`a' = a cos 2θ + b sin 2θ`, `b' = −a sin 2θ + b cos 2θ`. Entries outside
rows and columns A and B are untouched, and the diagonal entries `O_CC`,
`C ∉ {A, B}`, are among them. So the part of `f` that depends on `θ` is

```
f_AB(θ) = Σ_k w_k [(O'^k_AA)² + (O'^k_BB)²]
        = Σ_k w_k [2 m_k² + 2 (a_k cos 2θ + b_k sin 2θ)²],
```

that is `2 Σ_k w_k (a_k cos 2θ + b_k sin 2θ)²` plus a constant. With
`(a cos φ + b sin φ)² = (a² + b²)/2 + ((a² − b²)/2) cos 2φ + a b sin 2φ`
at `φ = 2θ`:

```
f_AB(θ) = const + Σ_k w_k (a_k² + b_k²) + P cos 4θ + Q sin 4θ,
P = Σ_k w_k (a_k² − b_k²),      Q = 2 Σ_k w_k a_k b_k.
```

`P cos 4θ + Q sin 4θ = √(P² + Q²) cos(4θ − atan2(Q, P))`, whose maximum is
at

```
4θ = atan2(Q, P) = atan2(2 Σ_k w_k a_k b_k, Σ_k w_k (a_k² − b_k²))   (mod 2π).
```

That is four angles in `(−π, π]`, `θ₀ + jπ/2` with `θ₀ = atan2(Q, P)/4`,
and all four give the same `f`: a quarter turn of the pair is a swap of A and
B with one sign flipped, which leaves `Σ_A (O_AA)²` alone.
**Choice:** the code takes `θ₀` itself, the one of smallest `|θ|`. `atan2`
returns a value in `(−π, π]`, so `θ₀ ∈ (−π/4, π/4]`; at the boundary `±π/4`
(`Q = 0`, `P < 0`) both are equally small and `atan2`'s `+π` is taken. The
smallest turn keeps each diabat as close as the maximum allows to the state
it was before the step, which is what makes a sweep converge to rotations
that shrink to zero and what a start from the previous geometry's `U`
relies on.

**The degenerate pair.** At `P = Q = 0` every `θ` is a maximum. The code
then takes `θ = 0`, and counts `(P, Q)` as zero when
`√(P² + Q²) ≤ 64 ε Σ_k w_k ‖Ō^k − (tr Ō^k / N)·1‖²_F`: a scale that
neither `U` nor a shift `c_k·1` changes, so the shift invariance of §2 holds
for the threshold too. Without it, a pair that the properties do not
distinguish would be turned by `atan2` of rounding noise, up to `π/4`, every
sweep.

**The sweep.** One sweep rotates every pair `(A, B)`, `A < B`, in order
`(0,1), (0,2), …, (0,N−1), (1,2), …`, each by its `θ₀` at the current `O`,
updating `O^k ← R ᵀ O^k R` and `U ← U R`. Each rotation maximizes `f` over
its own pair, so `f` never decreases. The sweeps stop after the first sweep
whose largest `|θ₀|` is under a tolerance (default 1e-12), and report it in
the sweep count; a cap (default 200) that is hit is an error.

## 4. The gradient (#4996)

Along `U → U exp(κ)`, `κ` skew (`κᵀ = −κ`), to first order
`O → exp(−κ) O exp(κ) = O + Oκ − κO`. The diagonal entry moves by

```
δO_AA = Σ_C (O_AC κ_CA − κ_AC O_CA) = 2 Σ_C O_AC κ_CA
```

(`O` symmetric, `κ_AC = −κ_CA`), and

```
δf = Σ_k w_k Σ_A 2 O^k_AA δO^k_AA = 4 Σ_k w_k Σ_{A,C} O^k_AA O^k_AC κ_CA.
```

`C = A` contributes nothing (`κ_AA = 0`). Collect each unordered pair
`A < B` from its two terms, `(A, C = B)` with `κ_BA = −κ_AB` and
`(B, C = A)` with `κ_AB`:

```
δf = 4 Σ_k w_k Σ_{A<B} O^k_AB (O^k_BB − O^k_AA) κ_AB,
```

so the gradient over the independent parameters `κ_AB`, `A < B`, is

```
G_AB = ∂f/∂κ_AB = 4 Σ_k w_k O^k_AB (O^k_BB − O^k_AA) = −8 Σ_k w_k a_k b_k,
```

stored as a skew matrix (`G_BA = −G_AB`), so the derivative along a skew
direction `K` is `Σ_{A<B} G_AB K_AB`. The norm the code reports is
`(Σ_{A<B} G_AB²)^½`.

Check against §3: the pair rotation is `κ_AB = −θ`, so
`df/dθ|₀ = −G_AB = 8 Σ_k w_k a_k b_k`, and `d/dθ (P cos 4θ + Q sin 4θ)|₀ =
4Q = 8 Σ_k w_k a_k b_k`. They agree.

**Stationarity.** `U` is stationary when, for every pair,

```
Σ_k w_k O^k_AB (O^k_AA − O^k_BB) = 0,
```

equivalently `Q = 0` for every pair. It is a pair maximum when moreover
`P ≥ 0` for every pair (`f_AB` is then at the top of its cosine); a
converged sweep has both, to the tolerance.

`f` is a quartic polynomial in the entries of `U`, and `U exp(tK)` is smooth
in `t`, so a central difference of `f` along `K` at step `h` is accurate to
`O(h²)` plus the rounding of `f` over `2h`. The test holds it to 1e-8 of
`‖G‖ ‖K‖` (the derivative's Cauchy-Schwarz bound) at `h = 1e-5`: one
direction's derivative can sit near zero, where a bar relative to it alone
measures only that rounding.

## 5. What the maximum does not fix (#4996, and the tracking issue)

`f` is a sum over A of squares of diagonal entries. Flipping the sign of a
column of `U` (`φ_A → −φ_A`) leaves every `O^k_AA` alone, and permuting the
columns permutes them, so `f(U P) = f(U)` for every signed permutation
matrix `P`. The maximum fixes `U` at best up to such a `P`: `2^N N!` copies.
The quarter turns of §3 are the pair-sized members of this group. Neither
the sign of a diabat nor the order of the diabats is a property of a single
geometry. The tracking issue of this milestone fixes `P` along a path,
geometry to geometry, by overlap with the previous point's diabats; this
package returns whichever copy the sweeps land on, and the planted-rotation
test compares up to `P`.

## Literature (each entry to check)

- J. E. Subotnik, S. Yeganeh, R. J. Cave and M. A. Ratner, "Constructing
  diabatic states from adiabatic states: extending generalized Mulliken-Hush
  to multiple charge centers with Boys localization", J. Chem. Phys. 129,
  244101 (2008): Boys diabatization. **To check.**
- J. E. Subotnik, R. J. Cave, R. P. Steele and N. Shenvi, "The initial and
  final states of electron and energy transfer processes: diabatization as
  motivated by system-solvent interactions", J. Chem. Phys. 130, 234102
  (2009): Edmiston-Ruedenberg diabatization. **To check.**
- C. E. Hoyer, X. Xu, D. Ma, L. Gagliardi and D. G. Truhlar, "Diabatization
  based on the dipole and quadrupole: the DQ method", J. Chem. Phys. 141,
  114104 (2014). **To check.**
- C. E. Hoyer, K. Parker, L. Gagliardi and D. G. Truhlar, "The DQ and DQΦ
  electronic structure diabatization methods: validation for systems with
  avoided crossings", J. Chem. Phys. 144, 194101 (2016). **To check.**
- A. A. Voityuk and N. Rösch, "Fragment charge difference method for
  estimating donor-acceptor electronic coupling: application to DNA
  π-stacks", J. Chem. Phys. 117, 5607 (2002). **To check.**
- G. Knizia, "Intrinsic atomic orbitals: an unbiased bridge between quantum
  theory and chemical concepts", J. Chem. Theory Comput. 9, 4834 (2013):
  the IAOs behind a population projector `N_K`. **To check.**
- G. A. Meek and B. G. Levine, diabatized Gaussians in multiple spawning;
  the exact reference is not yet identified. **To check.**
