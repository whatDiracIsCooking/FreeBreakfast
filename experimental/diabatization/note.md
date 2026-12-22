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
- R. Pariser and R. G. Parr, J. Chem. Phys. 21, 466 and 767 (1953); J. A.
  Pople, Trans. Faraday Soc. 49, 1375 (1953): the PPP model. **To check.**
- K. Ohno, Theor. Chim. Acta 2, 219 (1964): the interpolation for `γ`.
  **To check.**
- C. A. Coulson and G. S. Rushbrooke, Proc. Camb. Phil. Soc. 36, 193
  (1940); A. D. McLachlan, Mol. Phys. 2, 271 (1959): the alternancy
  (particle-hole) symmetry and the uniform charge density. **To check.**
- Z. G. Soos and S. Ramasesha, Phys. Rev. B 29, 5410 (1984): exact PPP
  polyenes, and the parameters `t = 2.4 eV`, `U = 11.13 eV` and the bond
  lengths above. **To check.**
- G. A. Meek and B. G. Levine, diabatized Gaussians in multiple spawning;
  the exact reference is not yet identified. **To check.**

## 6. A molecule's operator stacks (#4999)

`src/molecule.rs` turns a molecule into the stacks of §1, for the two schemes
of §2 that need only one-electron integrals: Boys and atom-centred Φ.

**Input.** A molecule (positions in bohr) and a carried basis by name,
placed primitive-normalized by the tree's device-free `fb-basis` and
`fb-io`; and the states' one-particle (transition) density matrices in the
AO basis,

```
ρ^{AB}(r) = Σ_μν D^{AB}_μν χ_μ(r) χ_ν(r),      A ≤ B,
```

`ρ^{AB}` the one-particle (transition) density of `ψ_A, ψ_B`, `χ_μ` the `n`
real AOs, each `D^{AB}` symmetric in `μ, ν` as given (a real spin-summed transition density
is symmetrized by its caller; this package computes no wavefunction). They
are stored in the order `(0,0), (0,1), …, (0,N−1), (1,1), …`.

**The contraction.** For a local one-electron operator `ô = Σ_i o(r_i)`,
with AO matrix `o_μν = ⟨χ_μ|o|χ_ν⟩` (symmetric), the state-space matrix is

```
Ō_AB = ⟨ψ_A|ô|ψ_B⟩ = ∫ ρ^{AB} o = Σ_μν D^{AB}_μν o_νμ = Tr(D^{AB} o),       Ō_BA = Ō_AB.
```

`o` comes packed, its lower triangle at `μ(μ+1)/2 + ν`, `ν ≤ μ`, so the code
sums `Σ_μ D_μμ o_μμ + Σ_{ν<μ} (D_μν + D_νμ) o_μν`: the same number for any
`D` and a symmetric `o`. One task per operator `k`, on the caller's pool,
each writing its own `N×N` matrix, collected by index, so the stack does
not depend on the thread count (each integral's own tasks write each value
once too).

**The operators.**

| Scheme | `o^k` | From | Weight |
|---|---|---|---|
| Boys | `(r − O)_k`, `k = x, y, z`, about a given origin `O` | `fb-integrals-host`'s `r_moment::moment_into` at order 1 | 1 each |
| Φ | `1/|r − R_K|` at each chosen nucleus `K` | `potential_en` with one point charge `q = 1` at `R_K`, negated | one `β` for all |

`potential_en` returns the nuclear attraction `V_μν = −Σ_C q_C ⟨μ| 1/|r − R_C| |ν⟩`,
so one unit charge at `R_K` gives `−⟨μ|1/|r − R_K||ν⟩`, and the code
negates it. `V` is linear in `q`, so `Φ^K_AB = −∂/∂q Tr(D^{AB} V(q at R_K))`
exactly; the test checks every entry against a central difference in `q`.

**Choice: the electronic sign.** The electronic dipole is `−Tr(D x)` plus
the nuclei's `Σ Z_C X_C δ_AB`, and the electrostatic potential at `R_K`
`−Tr(D/|r − R_K|)` plus a nuclear `δ_AB` term. The stack takes `+Tr(D o)`
and no nuclear part: a sign flip of a whole `Ō^k` leaves every `(O^k_AA)²`
and so `f` and `U` alone, and a nuclear term is a `c·1` shift (§2), which
moves `f` by a constant and `U` not at all. Mixing Boys and Φ in one stack
does not change this: each operator's sign is its own.

**When the result does not depend on the origin.** Moving the origin by
`c`, `(r − O − c)_k = (r − O)_k − c_k`, so

```
Ō^k_AB(O + c) = Ō^k_AB(O) − c_k Tr(D^{AB} S),      S_μν = ⟨μ|ν⟩.
```

`Tr(D^{AB} S) = ⟨ψ_A| N̂ |ψ_B⟩`, the electron count between the two states.
If it is the same `N_e` for every state and zero between two different
ones (orthonormal states of one electron count, densities consistent with
the AOs), the shift is `−c_k N_e · 1`, a multiple of the identity, and by §2
`U` does not change and `f` moves by its constant. If it is not (densities
from an approximate method, a truncated or projected set), the shift has a
part off the identity and the Boys diabats depend on the origin; the package
does not check this, since only the caller knows which densities it has.

**A rigid rotation.** Turn the molecule by an orthogonal `R` about the
origin. The real solid harmonics of one shell turn among themselves, by an
orthogonal `(2l+1)×(2l+1)` block, so the turned molecule's AOs are the old
ones turned and mixed by a block-diagonal orthogonal `T`. A scalar operator
built from the molecule (`S`, `1/|r − R_K|` at a turned nucleus) has
`o' = Tᵀ o T`, and the dipole mixes its components, `x'_k = Tᵀ (Σ_j R_kj
x_j) T`. Densities that turn with the molecule are `D' = Tᵀ D T`, so

```
Ō'^k = Σ_j R_kj Ō^j,     Φ'^K = Φ^K.
```

With Boys' equal weights, the pair quantities of §3, `Σ_k a_k b_k` and
`Σ_k (a_k² − b_k²)`, are dot products of the 3-vectors `(a_x, a_y, a_z)` and
`(b_x, b_y, b_z)`, which `R` keeps, so every pair angle and therefore `U` are
the same: Boys is rotation-invariant only with equal weights on `x, y, z`.

The test's densities turn with the molecule by construction, without
forming `T`: each is a seeded combination of matrices built from the
molecule's own operators,

```
S⁻¹ V_K S⁻¹,     S⁻¹ (V_K S⁻¹ V_L + V_L S⁻¹ V_K) S⁻¹     (V_K = ⟨1/|r − R_K|⟩),
```

each `Tᵀ (·) T` under a turn since `S⁻¹` is, then shifted by `α S⁻¹`
(`Tr(S⁻¹ S) = n`) so that `Tr(D^{AA} S) = N_e` and `Tr(D^{AB} S) = 0`. The
same seeds on the turned molecule give `D' = Tᵀ D T` to rounding.

## 7. Tracking: the signed permutation and the step's rotation (#4997)

`src/track.rs`. §5 leaves `U` open up to a signed permutation `P` at each
geometry; along a path it is fixed by continuity, point to point, and the
first point's `U` fixes the path's convention.

**The comparison.** `U_c`, the `U` carried from the last point (already
aligned), and `U`, a freshly maximized one at the next, give

```
M = U_cᵀ O U,      O_IJ = ⟨ψ_I(last)|ψ_J(next)⟩,
```

`M_{A,j} = ⟨φ_A(last)|φ'_j(next)⟩`, the overlap of carried diabat A with
fresh diabat j. `O` is the adiabatic state overlap between the two points
(the `Electronic` trait's, `experimental/dynamics`, taken here as a plain
matrix); it is the identity, and may be left out, when the adiabats already
carry their signs from point to point. With adiabats of arbitrary signs,
`ψ'_I = σ_I ψ_I`, both `U` and `O` carry the `σ`s and they cancel in `M`.

**The assignment.** The permutation `π` (fresh column `π(A)` to carried
state A) maximizes

```
S(π) = Σ_A |M_{A,π(A)}|,
```

and column A of the aligned `U` is `sign(M_{A,π(A)})` times fresh column
`π(A)`, so every matched element is positive. For `N ≤ 6` every one of the
`N!` permutations is scored (720 at most), in lexicographic order, the first
of equal scores kept; above, the Hungarian algorithm on the cost `−|M|`,
written here from its textbook statement (shortest augmenting paths under
row and column potentials, `O(N³)`). The runner-up is the second-best
permutation's score: the exhaustive search keeps it as it goes; for the
Hungarian, the second-best differs from the best in at least one pair, so it
is the best of the `N` problems that each forbid one of the best's pairs.

**Refusal.** Nothing is reordered silently. A match is refused

- when `S(best) − S(runner-up) ≤ 1e-6` (`Options::margin`): two assignments
  fit equally, the properties stopped telling the states apart or a root
  flipped. The error names the carried states the two assignments
  disagree on. A planted turn of `π/4` between columns A and B gives
  `M`'s pair block `[[c, −s], [s, c]]` with `c = s = 1/√2`, the identity and
  the swap score alike, and is refused naming `{A, B}`;
- when the best assignment's smallest `|M_{A,π(A)}|` is under 0.5
  (`Options::threshold`): diabat A has no clear partner. The error names
  the carried state, its fresh column and the element.

The ambiguity is checked first: it is the more specific diagnosis.

**The step's rotation.** Between two aligned points `t` and `t + dt`,

```
T = U(t)ᵀ O U(t + dt) = M at the aligned U,
```

and for exact states `T` is orthogonal: `T = exp(K dt)`, `K` skew. Then
`U(t + dt) = U(t) exp(K dt)` in the adiabatic basis of `t` (with `O` taking
the basis across), so `K` is the diabatic derivative coupling `Uᵀ U̇` (with
`U̇` the change of the diabats, not of the adiabats beneath) integrated over
the step as a rotation at constant rate, exact whatever the step for such a
rotation, where a finite difference of `U` is exact only to `O(dt²)`.

**Choice:** `T` is replaced by its orthogonal polar factor `Q = W Vᵀ`
(`T = W Σ Vᵀ`, faer's SVD), the orthogonal matrix nearest `T` in the
Frobenius norm, so a truncated `O` still gives a skew `K`. `log Q` is the
principal logarithm through faer's eigendecomposition: `Q = V Λ V⁻¹`, its
eigenvalues `e^{iφ_j}` on the unit circle, `log Q = V diag(i φ_j) V⁻¹` with
`φ_j = atan2(Im λ_j, Re λ_j) ∈ (−π, π]`; the real part is kept and
skew-symmetrized, and `ln|λ_j|`, zero to rounding, dropped. An eigenvalue
within 1e-6 of −1 is refused: a turn of `π` in one step has no principal
generator (`φ = ±π` are both logarithms) and its sign is not a property of
the step. `K = log(Q)/dt`.

For two states, `U(t) = exp(θ(t) J)` with `J_01 = 1`, `J_10 = −1`, i.e.
`U = [[cos θ, sin θ], [−sin θ, cos θ]]`: `T = exp((θ(t + dt) − θ(t)) J)`,
so `K_01 dt = θ(t + dt) − θ(t)` exactly while the step's turn is under `π`,
and the sum over the steps telescopes to `θ(t_end) − θ(t_0)` whatever the
step. As a rate, `K_01 = (θ(t + dt) − θ(t))/dt` is the central difference of
`θ` about the step's midpoint, `θ̇(t + dt/2)` to within
`dt²/24 · max|θ'''|`. (In §3's convention this is `R_10(θ)`, the turn of
column 1 toward column 0.)

**Paths.** `track` aligns point by point from point 0 and takes each step's
generator; `track_batch` runs many paths on the caller's `rayon` pool, one
path per task, collected by index, so its output does not depend on the
thread count. A refusal names the point where it happened.

## 8. A test system: the PPP chain (#4998)

`src/chain.rs`: a correlated model small enough to diagonalize exactly,
whose states have a known ionic or covalent character, so the operator
lists can be tried with no integrals.

**The Hamiltonian.** An open chain of `n` sites, half filled (`N = n`) at
`S_z = 0`, so `n` is even: **Choice:** `n` = 2, 4, 6, 8, and an odd `n` is
refused (half filling at `S_z = 0` has no odd-`n` sector). In its
particle-hole-symmetric form,

```
H = Σ_K ε_K n_K − Σ_{K,σ} t_K (c†_{Kσ} c_{K+1,σ} + h.c.)
    + U Σ_K (n_{K↑} − ½)(n_{K↓} − ½) + ½ Σ_{K≠L} γ_KL (n_K − 1)(n_L − 1),
t_K = t(1 + δ) for even K,  t(1 − δ) for odd K.
```

The constant terms that the usual form `U n↑n↓ + ½Σγ n_K n_L` differs by
are absorbed in this form's half-integers: it shifts every energy of a
fixed-`N` sector equally, and at `ε = 0` it is what commutes with the
particle-hole transformation below. `γ` is zero (the Hubbard chain) or
Ohno's,

```
γ_KL = U / √(1 + (U r_KL / e²)²),    e²/(4πε₀) = 14.399645 eV·Å (CODATA 2018),
```

with `U` and `t` in eV and the distances `r_KL` in Å. `γ → U` as `r → 0`
and `→ e²/r` at long range. The site positions are a planar all-trans
zig-zag (120° bond angles) with bond `K`–`K+1` of length 1.35 Å for even
`K` and 1.46 Å for odd `K`; the customary polyene parameters, taken here as
numbers to check against the literature, are `t = 2.4 eV`, `U = 11.13 eV`,
`δ = 0.07`. The tests draw `t`, `δ`, `U`, `ε` at random instead.

**The determinant basis.** An α string and a β string, each an `n`-bit word
with `n/2` bits set (bit `K` is site `K`); determinant
`|a, b⟩ = Π_{K∈a} c†_{Kα} Π_{K∈b} c†_{Kβ} |0⟩`, each product in increasing
`K`, α before β. The sign of `c_p` or `c†_p` on a determinant is
`(−1)^(occupied spin orbitals before p)` in that order, so a hop between
neighbours of one spin has sign `+1`. There are `C(n, n/2)²`
determinants: 4, 36, 400, 4900. `H` is applied one determinant's row at a
time (its diagonal and the up to `2(n − 1)` hops that reach it), the rows
on the caller's pool and collected by index; the dense matrix is built
from the same rows, and the lowest states come from faer's symmetric
eigendecomposition of it.

**The two-site closed form.** At `n = 2`, `S_z = 0`, with `t' = t(1 + δ)`
and `V = γ_12`: the covalent determinants `|↑,↓⟩`, `|↓,↑⟩` have each
site singly occupied, `(n↑ − ½)(n↓ − ½) = −¼` per site and
`(n_1 − 1)(n_2 − 1) = 0`, so diagonal `−U/2`; the ionic `|↑↓, 0⟩`,
`|0, ↑↓⟩` have `+¼` on both sites and `(1)(−1)`, so `U/2 − V`. The hop
connects each covalent determinant to each ionic one with `±t'` and
nothing else. The covalent triplet combination and the ionic combination
odd under the site swap are each annihilated by the hop (the hops' two
contributions cancel), so

```
E(triplet, M = 0) = −U/2,        E(ionic, ungerade singlet) = U/2 − V,
```

and the covalent singlet couples to the gerade ionic singlet with
`|⟨cov|H|ion⟩| = ½ · 4 t' = 2t'` (four `±t'` entries, each pair normalized by
`1/√2`), the 2×2 block `[[−U/2, ±2t'], [±2t', U/2 − V]]`:

```
E± = −V/2 ± √(((U − V)/2)² + 4t'²).
```

At `V = 0` (the Hubbard dimer) these are `±√(U²/4 + 4t'²)`, `−U/2` and
`U/2`. The test holds all four to 1e-12, at `V = 0` and at Ohno's `V`.

**Populations, and why they test the code.** `N_K = n_K` is diagonal in
the determinants, so `⟨A|N_K|B⟩ = Σ_I ψ_A(I) n_K(I) ψ_B(I)`; a fragment's
is the sum over its sites. By Hellmann-Feynman `⟨A|N_K|A⟩ = ∂E_A/∂ε_K` for
a non-degenerate state, which the test checks by a central difference at
`h = 1e-4` (an `h²` error near 1e-9, within its 1e-8 bar for states at least
0.05 from their neighbours).

**The particle-hole transformation `J`.** `J c_{Kσ} J⁻¹ = (−1)^K c†_{Kσ}`
for both spins, and `J|0⟩` the full determinant; so
`J|a, b⟩ = ± |ā, b̄⟩`, the complements. Every term of `H` but the first is
even under it on a bipartite chain: `n_{Kσ} → 1 − n_{Kσ}` turns
`n_{Kσ} − ½` and `n_K − 1` to their negatives, and a hop between
neighbours, `(−1)^(K+L) = −1`, maps `c†_K c_L → −c_K c†_L = c†_L c_K`. So
at `ε = 0` `[H, J] = 0`, and since `J (n_K − 1) J⁻¹ = −(n_K − 1)`, every
eigenstate of `J` has `⟨n_K⟩ = 1` exactly: the test's "populations are 1"
(the Coulson-Rushbrooke uniform density, here for every state). In a
degenerate level the code turns the states to eigenstates of `J`, `S²` and
the inversion, so this holds for each state it returns. `J` also commutes
with `S²` (`S₊ → −S₋`, `S_z → −S_z`) and with the inversion at even `n`.

**The labels.** `S` from `⟨S²⟩ = ‖S₊ψ‖²` (at `S_z = 0`, `S² = S₋S₊`); the
inversion parity `K → n − 1 − K` (sign `+1` on every determinant: each
string reversed costs `(−1)^(k(k−1)/2)`, `k = n/2`, once per spin), when
`ε` and `γ` are symmetric under it; and the `J` parity, at `ε = 0`. On the
`S_z = 0` member of a multiplet `J` acts like a spin flip times a sign that
depends on `S`, so the spin-independent label is `J·(−1)^S`. **Choice:** the
phase of `J` (free, since `J|0⟩` is) is fixed so that the `S = n/2`
multiplet's `M = 0` member, `(S₋)^(n/2)` on the all-α determinant (a
covalent state), has `J·(−1)^S = +1`. On the span of the covalent
determinants, where `J` and `S²` act within it, `J·(−1)^S` is then `+1`
throughout, and the code names `+` **covalent** and `−` **ionic**. This
follows the issue's naming (ionic `−`, covalent `+`); Pariser's polyene
labels carry the opposite sign for singlets (`1¹A_g⁻`, `1¹B_u⁺`). Because
`J` and `S²` keep the covalent span and its complement apart, a `−` state
has **no** covalent component (the test checks the weight is under 1e-20);
a `+` state can still be largely ionic, as the dimer's upper gerade
singlet is: it shares the ground state's labels and mixes with it. The
ground state comes out a covalent singlet, and at large `U` the whole
covalent spin manifold, `C(n, n/2)` states, comes out `+`.

## 9. Atomic population projectors from intrinsic atomic orbitals (#5002)

`src/iao.rs` builds the population operators `N_K` of the fragment-charge
row of §2: one orthogonal projector per atom, independent of the working
basis, from Knizia's intrinsic atomic orbitals (IAOs). Only the atomic
projectors are built, never localized orbitals: the rotation the
functional finds is among states, not orbitals.

**Input.** The molecule and its working basis `B1` (`n` AOs, overlap
`S1 = S`), and an orbital span `C`, `n×k`, `Cᵀ S1 C = 1` (refused past
1e-8): in use the state-averaged inactive plus active orbitals, so that
every model state's (transition) density lies in the span,
`D = C d Cᵀ`. The minimal basis `B2` is the carried `minao` placed on the
same centres (`m` functions, overlap `S2`).

**The mixed overlap.** `S12 = ⟨B1|B2⟩` is the off-diagonal block of
`fb-integrals-host`'s `overlap` over the basis `B1 ⊕ B2`, the two shell
lists concatenated (`B1`'s AOs first); its diagonal blocks are `S1` and
`S2`. No new integral is written.

**The construction**, in Knizia's notation (J. Chem. Theory Comput. 9,
4834 (2013)):

```
P12 = S1⁻¹ S12                  (B2 projected into B1, B1 coefficients)
P21 = S2⁻¹ S21
C̃   = orth(P12 P21 C)            (the span "depolarized" through B2)
O   = C Cᵀ S1,   Õ = C̃ C̃ᵀ S1      (projectors on B1 coefficient vectors)
A   = O Õ P12 + (1 − O)(1 − Õ) P12
    = P12 − O P12 − Õ P12 + 2 O Õ P12
A   ← A (Aᵀ S1 A)^{-1/2}          (symmetric orthogonalization)
```

`orth(X) = X (Xᵀ S1 X)^{-1/2}` throughout. Column `i` of `A` is the IAO
of `minao` function `i`, so it belongs to that function's atom. Why the
span sits inside the IAOs: `O A = O Õ P12 + O(1 − O)(…) = O Õ P12`, and
the span's image `O Õ P12` has rank `k` when the projection of the span
onto `B2` has full rank (below), so `span(C) ⊆ span(A)`; Knizia states
this as the IAOs representing the occupied orbitals exactly.

**What it needs, and the refusal.** The IAO span has dimension `m`, so
`k ≤ m`: a span wider than `minao` is refused (`Error::Dimension`). And
every direction of the span must be seen by `minao`:

```
Y = P21 C = S2⁻¹ S21 C,      Yᵀ S2 Y = Cᵀ S12 S2⁻¹ S21 C,
```

whose eigenvalues are the squared singular values `σ_i²` of the span's
projection onto `B2` (the cosines of the principal angles, in `[0, 1]`).
**Choice:** the span is refused (`Error::Projection`, naming the
smallest `σ` and the threshold) when `σ_min < 1e-6`. Then `P12 Y` has
rank `k`, `C̃` exists, and the construction is well posed. A valence-like
span (occupied, or occupied plus a valence active space) passes by far;
Rydberg or diffuse orbitals in the span do not belong in a minimal
basis's picture and are caught here.

**The projectors.** With `A_K` atom `K`'s IAO columns,

```
P_K = A_K A_Kᵀ             (row-major n×n, contravariant like a density)
```

and, since `Aᵀ S1 A = 1`,

```
P_K S P_L = A_K (A_Kᵀ S A_L) A_Lᵀ = δ_KL P_K,
Σ_K P_K = A Aᵀ,      (A Aᵀ) S (A Aᵀ) = A Aᵀ,
```

`A Aᵀ` the `S`-orthogonal projector onto the IAO span, which contains
`span(C)` (`A Aᵀ S C = C`), and equals `C Cᵀ` exactly when `k = m`.
**Choice:** "the projector onto the span" in the acceptance is read as
this: a span narrower than `minao` (`k < m`) has `m` IAOs, and no
per-atom partition of the narrower span alone is canonical. For the
populations it is all the same: the population of a (transition)
density on atom `K` is

```
q_K(D) = Σ_{i∈K} ⟨a_i|ρ̂_D|a_i⟩ = Tr(D S P_K S),
```

and for `D = C d Cᵀ` in the span

```
Σ_K q_K = Tr(D S A Aᵀ S) = Tr(C d Cᵀ S A Aᵀ S) = Tr(C d Cᵀ S) = Tr(D S),
```

the electron count for a state and zero for a transition density. The
code hands the operator `S P_K S` (packed, the layout of §6) to §6's
contraction, so `Tr(D^{AB} (S P_K S))` is one more operator's entry; a
fragment's projector is the sum of its atoms'.

**Invariances.** `O` depends only on the span. Rotating `C → C R`
within it, `P12 P21 C R = (P12 P21 C) R` and `orth(X R) = orth(X) R`, so
`Õ` is unchanged too: `A` and every `P_K` depend on the span alone. A
rigid rotation of the molecule turns `B1` and `B2` each by a
block-orthogonal `T` (§6), every matrix above turns with them, and the
populations of densities that turn with the molecule are unchanged. The
tests' densities are built from span-only, turn-covariant matrices
(`O V_K O`, `O (V_K O V_L + V_L O V_K) O`, scaled by the invariant
`Tr(M S M S)^½`, plus `α O`) for exactly that reason.

**Parallelism.** The concatenated overlap runs on the caller's pool (its
own per-centre tasks write each value once); the per-atom projectors are
one task per atom, collected by index. faer is called with `Par::Seq`
only, so nothing depends on the thread count.

## 10. One-electron charge schemes on the chain (#5000)

`src/chain_schemes.rs`: two operator lists for §1, built from the chain's
populations (§8), and what they can and cannot tell apart.

**Fragment charge** (fragment Pipek-Mezey). For a partition of the sites
into fragments `F`, the list is `N_F = Σ_{K∈F} N_K`, unit weights. All the
`N_F` are diagonal in the determinants, so they commute: where the states
span a space on which every `N_F` has distinct eigenvalue tuples, the
maximum of §1 is those eigenstates. Since `Σ_F N_F = n`, one fragment of a
two-fragment partition carries all the information; the second only doubles
the weight.

**Edmiston-Ruedenberg in the Coulomb metric.** ER maximizes the sum of the
diabats' self-repulsions, `Σ_A (ρ_AA|ρ_AA)`. On the lattice, with
zero-differential overlap, state A's charge is the site populations
`N^{AA}_K = ⟨A|N_K|A⟩` and

```
(ρ_AA|ρ_AA) = Σ_KL N^{AA}_K γ_KL N^{AA}_L,      γ_KK = U,  γ_KL (K ≠ L) the model's.
```

With `γ = L Lᵀ` (Cholesky; `L` lower triangular, `n×n`) and
`Q_P = Σ_K L_KP N_K`, `P = 0 … n−1`,

```
Σ_P (Q^P_AA)² = Σ_P (Σ_K L_KP N^{AA}_K)² = Σ_KL N^{AA}_K (Σ_P L_KP L_LP) N^{AA}_L
              = Σ_KL N^{AA}_K γ_KL N^{AA}_L,
```

and `Q^P_AA = (Uᵀ Q_P U)_AA` is linear in the `N_K`, so `f(U)` with the list
`{Q_P}` at unit weights is exactly ER's functional after the rotation `U`.
This is the lattice form of the density-fitted ER, `(ρ_AA|ρ_AA) ≈
Σ_P (c^{AA}_P)²` with `c^{AA}` the density's coefficients in a metric-
orthonormal fitting basis: here the "fitting basis" is the sites and `L`
orthonormalizes them in the Coulomb metric, with no fitting error.

`γ` is positive definite: Hubbard's is `U·1` (`U > 0`), and Ohno's,
`U (1 + (U r / e²)²)^{−½}` with `U` on the diagonal, is an inverse
multiquadric kernel over distinct points, which is strictly positive
definite. **Choice:** a pivot at most `1e-14` of the largest diagonal entry
is refused (`U ≤ 0` among them). **Choice:** the populations are `N_K`, not
`N_K − 1`; the difference is a `c·1` shift of each `Q_P`, which by §2 moves
`f` by a constant and `U` not at all.

**A donor-acceptor chain.** Four sites, two dimers (donor 0, 1; acceptor
2, 3) with hopping `t_in`, joined by `t'` on the middle bond, the acceptor's
site energies lowered by `Δ`. In the chain's alternation this is
`t = (t_in + t')/2`, `δ = (t_in − t')/(t_in + t')`. **Choice:** `n = 4`
only: the alternation makes the middle bond the weak one only when it is odd
and the halves' inner bonds even, which is `n = 4`. At `t' = 0` the donor's
count `N_D` is a good quantum number; the references are the lowest singlet
with `N_D = 2` (neutral) and with `N_D = 1` (D⁺A⁻), exact products of the
dimers' states for Hubbard's `γ` and, with Ohno's, eigenstates in their
`N_D` sector. Within a sector `ε` adds `−Δ N_A`, so their gap is `c₀ − Δ`
exactly and `Δ` can be set to cross them, which the test does to within
`±t'/2`: at `t' = 1e-4 t_in` the two lowest singlets are then strongly mixed
(their best overlap with a reference is as low as 0.72).

The bar, first order in `t'`: the middle bond's hop `V = −t' Σ_σ (c†_{1σ}
c_{2σ} + h.c.)` has `‖V‖ ≤ 2t'` (each spin's one-bond hop has eigenvalues
`0, ±1`). `V` keeps `S`, so it couples the pair only to other singlets; with
`g` the smallest distance from the pair's two `t' = 0` levels to any other
singlet level, the pair's span moves from the references' by at most
`‖V‖/g ≤ 2t'/g` to first order. Within the references' span every `N_K` is
diagonal (the two have disjoint determinant supports, `N_D` differs), so
both schemes' maximum is the references there. The test holds
`‖φ_A − ±φ⁰_A‖ ≤ 2t'/g` for both schemes and the two `U`s, aligned to the
references, within the same bar (worst `0.48` of it).

**Where one-electron schemes are blind: the symmetric chain.** At `ε = 0`
`J (N_K − 1) J⁻¹ = −(N_K − 1)` (§8), so for eigenstates of `J` with
parities `p_A`, `p_B`,

```
⟨A|N_K − 1|B⟩ = ⟨A|J⁻¹ J(N_K − 1)J⁻¹ J|B⟩ = −p_A p_B ⟨A|N_K − 1|B⟩.
```

- `A = B`: `⟨N_K⟩ = 1`, so every diagonal difference of every population
  (and of every `Q_P`, `N_F`) is zero.
- `p_A = p_B` (two singlets of the same character, `J·(−1)^S` equal at equal
  `S`): every element is zero. The stack on the pair is constant, `f` is
  flat along its rotation, and no one-electron list can name the two states.
- `p_A = −p_B` (a covalent and an ionic singlet): nothing forces the
  transition populations to vanish, and they do not: they are the
  alternancy rule's allowed transitions, the lowest ionic singlet being the
  bright one (`B_u`-like). With equal diagonals (`a_k = 0`) and `b_k ≠ 0`,
  §3 gives `P = −Σ_k w_k b_k² < 0`, `Q = 0`, so the pair's maximum is the
  equal mixture `θ = π/4`: the one-electron schemes do not leave the
  labelled ionic and covalent states alone but turn them to the two
  charge-separated mixtures, which is the one-electron reading of the
  pair. Either way the ionic/covalent distinction is not a maximum of any
  one-electron list, and the two-electron terms (#5001) are what can tell
  them apart.

**Choice, against the issue's wording.** #5000 asked for every population
element between the lowest ionic and the lowest covalent singlet under
1e-10; the parity argument above shows only the diagonal differences
vanish there, and the code finds the transition populations at least 0.45
in the seeded cases. The test holds what is true: the diagonal differences
under 1e-10, the transition populations above 1e-3 with the pair angle
`|θ| = π/4` within 1e-10, and the full blindness (every element under
1e-10, `f` flat within 1e-12) between the two lowest covalent singlets.

## 11. Two-electron population terms on the chain (#5001)

`src/chain_pairs.rs`: the products `N_F N_G` of fragment populations
(a site is a one-site fragment, `N_F = Σ_{K∈F} n_K`), as more entries of
the operator list of §2.

**They are diagonal in the determinants.** Each `n_K` is, so any product
is, and

```
⟨A|N_F N_G|B⟩ = Σ_I ψ_A(I) n_F(I) n_G(I) ψ_B(I),
```

one weighted sum over determinants per entry, the entries on the caller's
pool, each a sequential sum, collected by index. The `N` commute, so
`N_F N_G = N_G N_F` is Hermitian, real symmetric between real states, and
only `F ≤ G` is listed: `m(m + 1)/2` operators for `m` fragments. They
are electron counts squared, dimensionless like the populations, so a
stack of both takes equal weights with no unit convention between them
(the scale still differs: an `N²` entry is of order `n²` where an `N` is of
order `n`).

**The same-electron part.** With `n_K = Σ_σ c†_{Kσ} c_{Kσ}` and
`c_{Kσ} c†_{Lσ'} = δ_KL δ_σσ' − c†_{Lσ'} c_{Kσ}`,

```
n_K n_L = Σ_{σσ'} c†_{Kσ} c†_{Lσ'} c_{Lσ'} c_{Kσ} + δ_KL n_K,
```

the pair-density part and the one-electron `δ_KL n_K`. In an orbital
basis the same holds for any orthogonal site projectors `P_K`
(`P_K P_L = δ_KL P_K`): `N_K N_L = Σ_{i≠j} P_K(i) P_L(j) + δ_KL N_K`. So
`⟨N_K²⟩ ≥ ⟨N_K⟩`, and only the pair part is two-electron.

**On the diagonal, the charge covariance.**

```
C^A_FG = ⟨A|N_F N_G|A⟩ − ⟨A|N_F|A⟩ ⟨A|N_G|A⟩,
```

the covariance of the two fragments' charges in state `A`, a pair-density
quantity: two states with the same one-electron density (at `ε = 0` every
`J` eigenstate has `⟨n_K⟩ = 1`, §8) can still have different `C`. Its
diagonal is each fragment's charge variance. Since `Σ_F N_F = n` for a
partition, `Σ_G C^A_FG = 0`; for two halves `C_LR = −C_LL = −C_RR`.

**The reference matters here, unlike in §2.** Taking the product of
`δN_F = N_F − Z_F`,

```
δN_F δN_G = N_F N_G − Z_G N_F − Z_F N_G + Z_F Z_G,
```

differs from `N_F N_G` by one-electron operators, not a multiple of the
identity, and those move the maximizer. `C` does not depend on `Z`.
**Choice:** the code offers both, `Reference::Zero` (the bare `N_F N_G`)
and `Reference::Neutral` (`Z_F = |F|`, one electron per site: the
fluctuation about the neutral half-filled chain, the same `n_K − 1` the
Hamiltonian's `γ` term is written in).

**The two-site closed form.** At `n = 2` the ground state is
`c_c |cov_g⟩ + c_i |ion_g⟩` in the 2×2 block of §8,
`[[−U/2, 2t'], [2t', U/2 − V]] = −V/2 + [[−d, 2t'], [2t', d]]`,
`d = (U − V)/2`. `N_1` is 1 on both covalent determinants and 2 or 0 on
the two ionic ones, with equal weight in the gerade combination, so
`⟨N_1⟩ = 1`, `⟨N_1²⟩ = c_c² + 2 c_i²` and the variance is `c_i²`, the
ionic weight. The lower eigenvector of `[[−d, b], [b, d]]` has
`c_i² = ½(1 − d/√(d² + b²))`, so

```
⟨N_1²⟩ − ⟨N_1⟩² = ½ (1 − d / √(d² + 4t'²)),
```

and on the Hubbard dimer (`V = 0`, `δ = 0`)
`½ (1 − (U/t)/√((U/t)² + 16))`: `½` at `U = 0` (two independent electrons,
`2 · ¼`), `→ 4(t/U)²` at large `U`. The ungerade ionic singlet has
variance 1. The test holds the Hubbard form at five seeded `U/t` and the
general one at Ohno's `V`, within 1e-12.

**The answer to the flat one-electron case.** On the symmetric chain
(`ε = 0`, inversion-symmetric), take the two halves `L`, `R` and
`X = δN_L = N_L − n/2`. `N_L + N_R = n`, so `δN_R = −X`, and the neutral
list is `X², −X², X²`: one operator. `X` is odd under `J` (§8:
`J (n_K − 1) J⁻¹ = −(n_K − 1)`), so `X²` is even and has **no** matrix
element between a state with `J·(−1)^S = −1` and one with `+1` at the same
`S`: between the lowest ionic singlet and the lowest covalent singlet the
neutral list is diagonal, with entries `Var_ion(N_L)` and `Var_cov(N_L)`.
Mixed by any rotation, it is a commuting stack in the sense of §1, and the
functional's maximum is the unmixing exactly when `Δ = Var_ion − Var_cov ≠ 0`.
The test mixes the pair by seeded angles at `n` = 4 and 6 (Hubbard and Ohno,
`U/t` in [2, 6]) and gets it back within 1e-8.

The bare list is not. `N_L² = X² + nX + n²/4`, `N_R² = X² − nX + n²/4`,
`N_L N_R = n²/4 − X²`; `X` is the one-electron charge transfer between the
halves, odd under `J` and under the inversion, so it couples the
covalent `1A_g`-like ground state to the ionic `B_u`-like singlet with
`x = ⟨ion|N_L|cov⟩` (the off-diagonal that #5000's one-electron schemes
see) and has zero diagonal in both. In the (ionic, covalent) basis each
operator's `(a, b)` of §3 is `(Δ/2, ±nx)` or `(−Δ/2, 0)`, the cross terms
cancel between `N_L²` and `N_R²`, and

```
f(θ) = const + 2 [ 3 (Δ/2)² cos² 2θ + 2 n² x² sin² 2θ ],
```

so the bare list unmixes only if `3Δ²/4 > 2n²x²`, and otherwise returns
the 45° pair, the charge-localized `L⁺R⁻`/`L⁻R⁺`-like states. On the
Hubbard chain at `t = 1`, `δ = 0` (`cargo test --release report --
--ignored --nocapture`):

| n | U/t | gap | Var_ion | Var_cov | Δ | \|x\| | 3Δ²/4 | 2n²x² |
|---|---|---|---|---|---|---|---|---|
| 4 | 2 | 2.0562 | 0.7675 | 0.1405 | 0.6271 | 0.2804 | 0.2949 | 2.5158 |
| 4 | 4 | 3.3282 | 0.8091 | 0.0783 | 0.7309 | 0.2013 | 0.4006 | 1.2964 |
| 4 | 6 | 4.9097 | 0.8329 | 0.0444 | 0.7886 | 0.1421 | 0.4664 | 0.6464 |
| 6 | 2 | 1.5288 | 0.8443 | 0.2910 | 0.5533 | 0.3845 | 0.2296 | 10.6466 |
| 6 | 4 | 2.6705 | 0.8483 | 0.1461 | 0.7022 | 0.2318 | 0.3698 | 3.8682 |
| 6 | 6 | 4.1880 | 0.8538 | 0.0791 | 0.7747 | 0.1443 | 0.4502 | 1.4989 |

At every point the transfer term wins and the bare list returns the 45°
pair (observed: off a signed permutation by 0.71, `1/√2`), while the
neutral list recovers the pair to 1e-14. The covalent state's variance
falls as `U` grows and the ionic one's stays near 0.8, so `Δ` grows with
`U/t`; `x` falls, so the bare list's margin narrows with `U/t`, but it
does not cross within the scan. **Choice, against the issue's wording:**
#5001 asks that the `N_F N_G` list recover the mixed pair. Taken literally
(the bare products) it cannot, by the `f(θ)` above, because `N_F N_G`
carries the `J`-odd linear terms `Z_G δN_F + Z_F δN_G`. Those terms connect
states of opposite `J` parity, and this pair has opposite parities. The
list that is tested is therefore the `J`-even centred products
`(N_F − |F|)(N_G − |G|)`, and the scheme's stack is that one. The bare
products are kept for the check against the dense matrices and for this
comparison. The same fact explains the one-electron case of #5000: with
`|x| ≥ 0.14` here, a one-electron list turns this pair by π/4, so the
labelled states are a minimum of its functional, not a flat direction.
