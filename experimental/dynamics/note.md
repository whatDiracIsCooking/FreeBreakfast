# The working equations

Adiabatic multiple spawning (AIMS, here without the "ab initio": the
electronic structure is the model of `src/model.rs`) as this package
implements it, in the code's notation and atomic units. Each section names the
issue of milestone 94 that implements it. The equations are the standard ones of
the literature cited at the end; the derivations below are this note's own,
written to be checked line by line, and where the package makes a choice the
literature leaves open the choice is marked **Choice**.

## Notation

| Symbol | What |
|---|---|
| `D` | the number of nuclear coordinates (1 on the cut, 2 on the cone) |
| `r = (r_1 … r_D)` | the nuclear coordinates (the integration variable) |
| `m` | the nuclear mass, one for every coordinate |
| `φ_I(r)` | adiabatic electronic state I, ascending in energy, from 0; real |
| `E_I(r)`, `∇E_I` | its energy and gradient |
| `d_IJ(r) = ⟨φ_I|∇φ_J⟩` | the derivative coupling (a D-vector), `d_JI = −d_IJ`, `d_II = 0` |
| `O_IJ = ⟨φ_I(R')|φ_J(R)⟩` | the state overlap of a point R with a carried point R' |
| `i, j` | trajectory basis functions (TBFs); `I_i` is the state TBF i lives on |
| `R_i, P_i, γ_i` | TBF i's centre, momentum and phase |
| `α_k` | the frozen width of coordinate k |
| `c_i` | TBF i's complex amplitude |
| `⟨·⟩` | an integral over r (the electrons are already integrated out in `E`, `d`, `O`) |

The model's states have real eigenvectors, so every electronic quantity is
real; the surrogate returns `∇E_I = c_Iᵀ ∇W c_I`,
`d_IJ = c_Iᵀ ∇W c_J / (E_J − E_I)` and `O = C(R')ᵀ C(R)` from the diabatic
`W` and `∇W` (`src/electronic.rs`). The model's numbers that set the scales
below are in the section "Scales of the model" at the end.

## 1. The wavefunction (#4958, #4960)

The nuclear-electronic wavefunction is a sum over TBFs, each a frozen Gaussian
carrying one adiabatic state (Ben-Nun & Martínez 1998, 2002):

```
Ψ(r, t) = Σ_j c_j(t) χ_j(r; t) φ_{I_j}(r)

χ_j(r) = exp(iγ_j) Π_k (2α_k/π)^¼ exp(−α_k (r_k − R_jk)² + i P_jk (r_k − R_jk))
```

`χ_j` is normalized, `⟨χ_j|χ_j⟩ = 1`. Its width never changes (Heller 1981's
frozen Gaussian); only `R_j`, `P_j` and `γ_j` depend on time. The electronic
state depends on r, not on t: it is the adiabatic state at each nuclear
point, and the TBF's time dependence is all in `χ_j`.

## 2. Frozen-Gaussian matrix elements (#4958)

Everything factorizes over coordinates, so take one coordinate, drop k, and
write `a` for the bra's width and `b` for the ket's (the package uses one width
per coordinate, `a = b = α_k`, but the general form costs nothing). Let

```
c   = a + b
ΔP  = P_j − P_i
R̄  = (a R_i + b R_j) / c                    the centroid (real)
z   = R̄ + i ΔP / (2c)                       the complex centre of χ_i* χ_j
```

The product `χ_i* χ_j` is a constant times `exp(−c (r − z)²)`. Completing the
square gives the one-coordinate overlap

```
s = (2 √(ab) / c)^½ · exp( −(ab/c) (R_i − R_j)² − ΔP² / (4c)
                          + i [ R̄ ΔP − (P_j R_j − P_i R_i) ] )
```

and the D-coordinate overlap is `S^χ_ij = exp(i(γ_j − γ_i)) Π_k s_k`. At
`a = b = α` the phase reduces to `(R_i − R_j)(P_i + P_j)/2` and
`s = exp(−α (R_i − R_j)²/2 − ΔP²/(8α) + i (R_i − R_j)(P_i + P_j)/2)`;
at `i = j` it is 1.

Every moment follows from shifting the integration contour to the complex
centre: with `u = r − z`, `⟨u⟩ = 0` and `⟨u²⟩ = 1/(2c)` per unit overlap. With

```
w_k = −2 b_k (z_k − R_jk) + i P_jk        (∂_k χ_j = (−2b_k (r_k − R_jk) + i P_jk) χ_j)
```

the elements are, each per unit `S^χ_ij`,

```
⟨χ_i| r_k |χ_j⟩      = z_k
⟨χ_i| ∂_k |χ_j⟩      = w_k
⟨χ_i| ∂_k² |χ_j⟩     = w_k² − 2 a_k b_k / c_k
T_ij = ⟨χ_i| −∇²/2m |χ_j⟩ = −(1/2m) Σ_k (w_k² − 2 a_k b_k / c_k)
```

Check: at `i = j`, `z = R`, `w = iP` and `T_ii = (P·P + Σ_k α_k)/(2m)`, the
classical kinetic energy plus the zero-point term of the width.

**The time derivative** of the ket, with `Ṙ_j`, `Ṗ_j` and `γ̇_j` given, uses
`∂χ_j/∂R_jk = −∂_k χ_j`, `∂χ_j/∂P_jk = i (r_k − R_jk) χ_j` and
`∂χ_j/∂γ_j = i χ_j` (the normalization does not depend on them):

```
⟨χ_i|∂_t χ_j⟩ = S^χ_ij [ Σ_k ( −Ṙ_jk w_k + i Ṗ_jk (z_k − R_jk) ) + i γ̇_j ]
```

Check: at `i = j` it is `−i(P·Ṙ − γ̇)`; with section 4's equations of motion
and phase, `−i (P·P/2m + E_I)`.

**The centroid of a pair** is `R_c = R̄`, per coordinate
`(α_ik R_ik + α_jk R_jk)/(α_ik + α_jk)`, the real part of `z`. It is symmetric in
i and j, which section 3 needs for a Hermitian `H`.

## 3. The amplitude equation in a non-orthogonal basis (#4960)

Put the expansion of section 1 into `i ∂_t Ψ = Ĥ Ψ`, with
`Ĥ = −∇²/2m + Ĥ_el`, and project on each `⟨χ_i φ_{I_i}|`. The TBFs are not
orthogonal, so the projection leaves the overlap on the left:

```
i S ċ = (H − i Ṡ) c
S_ij = ⟨χ_i φ_{I_i}|χ_j φ_{I_j}⟩ = δ_{I_i I_j} S^χ_ij
Ṡ_ij = ⟨χ_i φ_{I_i}|∂_t (χ_j φ_{I_j})⟩ = δ_{I_i I_j} ⟨χ_i|∂_t χ_j⟩
H_ij = ⟨χ_i φ_{I_i}|Ĥ|χ_j φ_{I_j}⟩
```

`S` is exactly block diagonal by state, since the adiabatic states are
orthonormal at every r and the electrons are integrated first. `Ṡ` is the
right-acting derivative only; it is not Hermitian, and `dS/dt = Ṡ + Ṡ†`. With
`H` Hermitian the norm `c† S c` is conserved exactly:
`d(c†Sc)/dt = ċ†Sc + c†Sċ + c†(Ṡ + Ṡ†)c = −c†Ṡ†c − c†Ṡc + c†(Ṡ + Ṡ†)c = 0`.

The kinetic operator acting on `χ_j φ_J` gives three terms:
`(T χ_j) φ_J − (1/m) ∇χ_j · ∇φ_J + χ_j (T φ_J)`. Integrated over the electrons
against `φ_I`, the first gives `δ_IJ T`, the second `−(1/m) d_IJ · ∇χ_j`, and
the third the second-derivative coupling `⟨φ_I|∇²φ_J⟩`, which is dropped, as
in every AIMS implementation we know of (Curchod & Martínez 2018, §3). So

```
H_ij = δ_IJ [ T_ij + ⟨χ_i|E_I(r)|χ_j⟩ ] − (1/m) ⟨χ_i| d_IJ(r) · ∇ |χ_j⟩      (I = I_i, J = I_j)
```

## 4. One TBF: equations of motion and phase (#4959)

Each TBF moves classically on its own surface:

```
Ṙ_j = P_j / m,    Ṗ_j = −∇E_{I_j}(R_j),    γ̇_j = P_j·P_j / (2m) − E_{I_j}(R_j)
```

**Choice:** the phase is the classical action, `γ̇ = P²/2m − E_I`, the
Lagrangian (Ben-Nun & Martínez 2002 take the same; some codes add the width's
`Σα/2m`, or drop the phase and let the amplitudes carry it). With it,
`H_ii − i Ṡ_ii = Σ_k α_k / (2m)` exactly at the zeroth-order saddle point
(section 5): the fast phase is in `γ`, and the diagonal of `S⁻¹(H − iṠ)` that
the amplitudes see is a small constant.

The integrator is velocity Verlet, with the phase by the trapezoid rule over
the step's two ends (both energies are on hand):

```
P_{n+½} = P_n − (Δt/2) ∇E(R_n)
R_{n+1} = R_n + Δt P_{n+½} / m
P_{n+1} = P_{n+½} − (Δt/2) ∇E(R_{n+1})
γ_{n+1} = γ_n + (Δt/2) [ L_n + L_{n+1} ],    L = P·P/2m − E(R)
```

It is time-reversible and symplectic: the classical energy `P·P/2m + E` is not
conserved but oscillates about a shadow Hamiltonian's value, with an
amplitude that is second order in Δt and does not drift. The leading term
of the difference is `Δt² ( Pᵀ ∇∇E P / (12 m²) − ∇E·∇E / (24 m) )` up to a
sign convention for the splitting (Hairer, Lubich & Wanner 2006, IX.8), so a
bar `Δt² max ( |Pᵀ ∇∇E P| / (12m²) + |∇E|² / (24m) )` over the path, doubled
for the difference of two points, bounds the energy's excursion; #4959 takes
`∇∇E` from the model (a difference of `∇E` will do).

**Sign tracking.** A real code returns each state with an arbitrary sign, and
so does the surrogate, per call. A TBF keeps the `Carried` of its last point,
as the backend returned it, and the signs `s_J` that map the backend's states
there onto the TBF's convention (`φ_J ← s_J φ_J`). Each evaluation asks for
the raw overlap `O_IJ = ⟨φ_I(R_n)|φ_J(R_{n+1})⟩` against that `Carried`; the
sign of state J at the new point is the sign of the diagonal,
`s'_J = s_J sign(O_JJ)`, and every quantity of the new point is re-signed
with it (`d_IJ` by `s'_I s'_J`; the step's overlap in the TBF's convention is
`U_IJ = s_I O_IJ s'_J`, whose diagonal is then positive). The states then
vary continuously along the path, which is all the dynamics needs, and a
child that starts from its parent's `Carried` and signs shares its parent's
convention (section 9). The rule assumes the step rotates each state by
less than π/2 (so `O_JJ` keeps a definite sign; for two states
`U = [[cos θ, −sin θ], [sin θ, cos θ]]` after the fix). **Choice:** a
**root flip** is a diagonal element with `|O_JJ| < 0.1`, a rotation past
about 84° (`acos 0.1`), where the sign is no longer decided; the step is
refused with an error, not reordered, and the TBF is left as it was. A row of
`O` whose largest element is off the diagonal, but whose diagonal passes that
test, is a rotation between π/4 and 84°: a large step, not a flip, and it is
accepted. For the model's two states, ordered by energy, a true reordering
cannot happen away from the intersection, and section 7's narrow cut at a
coarse step rotates the states by about 1.37 rad in one step, which an
off-diagonal-largest test would refuse.

## 5. The saddle-point (centroid) evaluation (#4960)

The potential and coupling terms of section 3 are integrals of an r-dependent
electronic quantity against `χ_i* χ_j`, which the electronic structure cannot
give. The product is a Gaussian centred at `R_c` (section 2) and of width
`1/√(2c)`; the zeroth-order saddle-point approximation (Ben-Nun & Martínez
2002; Mignolet & Curchod 2018 walk through its orders) takes the electronic
quantity at `R_c`:

```
⟨χ_i| E_I(r) |χ_j⟩            ≈ E_I(R_c) S^χ_ij
⟨χ_i| d_IJ(r) · ∇ |χ_j⟩       ≈ d_IJ(R_c) · ⟨χ_i|∇|χ_j⟩ = S^χ_ij d_IJ(R_c) · w
```

so that, by state:

- **Same state** (`I_i = I_j = I`): `H_ij = T_ij + E_I(R_c) S^χ_ij`. On the
  diagonal `R_c = R_i`, and the TBF's own point serves; off the diagonal one
  evaluation per pair, energies only.
- **Different states** (`I ≠ J`): `H_ij = −(1/m) S^χ_ij d_IJ(R_c) · w`, mode
  `Vector` (section 6), or the overlap form, mode `Overlap` (section 7).

Hermiticity: `R_c` is symmetric in i, j, so the same-state block is Hermitian
because `T` and `S^χ` are. For the coupling,
`H_ji* = −(1/m) d_JI(R_c) · ⟨χ_j|∇χ_i⟩* = −(1/m)(−d_IJ) · (−⟨χ_i|∇χ_j⟩) = H_ij`,
using `⟨∇χ_i|χ_j⟩ = −⟨χ_i|∇χ_j⟩`. So `H` is Hermitian to rounding provided the
code computes the coupling once per unordered pair and fills the other triangle
by `d_JI = −d_IJ` (or by the conjugate), and the two TBFs' signs are fixed
consistently (below).

**Beyond the saddle point: quadrature (#5009).** `Elements::Quadrature(n)`
integrates the same terms over `χ_i* χ_j` by Gauss–Hermite quadrature, one
`evaluate` a node; `Elements::Centroid` is the zeroth order above, kept as
the baseline. It applies to modes `Vector` and `Overlap`; mode `Hybrid`
(section 10) evaluates nothing between TBFs, so there is nothing to
integrate, and the combination is refused by name. Per coordinate, with `c = a + b`, `ΔP = P_j − P_i`,
`q = ΔP/2c` and `u = r − R_c`,

```
χ_i* χ_j = S^χ_ij √(c/π) e^{c q²} e^{−c u²} e^{iΔP u}
⟨χ_i| f |χ_j⟩ ≈ Σ_k W_k f(r_k),  r_k = R_c + t_k/√c,  W_k = S^χ_ij e^{c q²} (w_k/√π) e^{iΔP t_k/√c}
```

with `(t_k, w_k)` the rule for `e^{−t²}`, a tensor product over the
coordinates. The nodes are real, since a backend evaluates only real
geometries; the oscillation stays in the weights. (Centring the rule on the
complex `z` and dropping the shift, which real nodes cannot carry, gave the
wide cut 0.17: the weights must be complex.) The rule integrates
`e^{iωt}`, `ω = |ΔP|/√c`, and its error on it is at most the Poisson tail
`Σ_{k≥n} (ω²/4)^k/k!` (Gauss–Hermite's error on `t^{2k}` lies between 0
and `E[t^{2k}]`), so a coordinate takes the least odd count, at least
`n`, whose tail is within 1e-3 of `e^{−ω²/4}` (`quadrature::rule_size`), up
to 31; past that (`ω` above 5.4, where `|S^χ| ≤ 7e-4`), and below
`|S^χ| = 1e-6`, the pair keeps the centroid's element.

- **Same state:** `⟨χ_i|E_I|χ_j⟩` at the nodes; on the diagonal `R_c = R_i`
  and `ΔP = 0`.
- **Mode `Vector`:** the Hermitian (symmetrized) form
  `H_ij = −(1/2m)[⟨χ_i|d·∇χ_j⟩ − ⟨∇χ_i|d χ_j⟩] = −(1/m) Σ_k W_k d_IJ(r_k)·w(r_k)`,
  `w(r) = ½[(∂χ_j)/χ_j − conj((∂χ_i)/χ_i)] = ½[i(P_i + P_j) − 2b(r − R_j) + 2a(r − R_i)]`,
  which at `r = R_c` and equal widths is the zeroth order's `w`. The
  other triangle is the conjugate.
- **Mode `Overlap`:** `H_ij = −i Σ_k W_k τ̄_k`, `τ̄_k` the step's NPI coupling
  (section 7) along node k's own path: each node is evaluated against its
  own carried state of the step's start, a pair's nodes followed from step
  to step as a TBF is. A pair whose node counts changed over the step, or
  that is new, keeps section 7's two-TBF form for that step.
- **Signs:** the nodes are sign-fixed by a chain from the bra, as the
  centroid is (section 6): node 0, the centroid, against the bra's carried
  state (`|O_KK| ≥ 0.5`), each other node against its parent, the node one
  rule step nearer the centre (`|O_KK| ≥ 0.1`). A node past its threshold
  leaves the pair's coupling at the centroid's element, counted in
  `Record::unsigned`: near the cone's intersection, where the adiabatic
  states have no single-valued gauge across a TBF, the nodes do not.
- **Why not a first-order saddle point:** the trait gives `E`, `∇E`, `d`
  and `O` at a point, not `∇d`. On the diagonal the first-order term
  vanishes (the density's first moment about `R_c` is zero), so the leading
  correction there is second order, `∇∇E`; and the coupling's spike is
  narrower than the TBF (the wide cut's half width 0.5 bohr against a 0.71
  bohr density), where no low-order expansion holds. A quadrature needs only
  the evaluations the trait already makes.
- **Convergence:** `d` has poles, and `E` branch points, at `Im x = ±b` on
  the cut, so the integrands are analytic only in a strip `|Im t| < b√c`,
  where the rule converges as `e^{−2b√(2cn)}`, not geometrically, and not
  monotonically. The cost is `n^D` evaluations a pair-end, against one.

## 6. The derivative-coupling term, mode `Vector` (#4960)

`d_IJ(R_c)` comes from one evaluation at the centroid. Its sign is that of the
centroid call's states, which are arbitrary; it has to be expressed in the
sign convention the two TBFs track (section 4).

**Choice:** the centroid's call carries TBF i's `Carried` and asks for the
overlap `O = ⟨φ(R_i)|φ(R_c)⟩`, where `φ(R_i)` are the backend's states as it
returned them at TBF i's point, before TBF i's signs `s_K` (section 4). Then
`σ_I = s_I sign O_II`, `σ_J = s_J sign O_JJ`, and the coupling in TBF i's
convention is `σ_I σ_J d_IJ(R_c)`. That fixes the state
of TBF i directly and the state of TBF j through TBF i's convention for J.
The two TBFs share one convention when their sign histories agree: a child
starts with its parent's `Carried` and signs (section 9) and both then track
by continuity, so on the cut, where every path is a segment of a line, they
always do. Around the cone they need not: carried continuously around the
intersection a real state returns with its sign flipped (Herzberg &
Longuet-Higgins 1963; Mead & Truhlar 1979), and two TBFs passing on
either side meet with opposite conventions. Adiabatic multiple spawning with real states carries no
geometric phase, and this choice does not invent one; #4962 measures the
consequence. A diagonal element `|O_II|` or `|O_JJ|` below ½ (the centroid more
than π/3 of rotation from TBF i) is refused rather than guessed.

`|d|` at the centroid grows as `1/(gap)`; it is what makes this term
near-singular for TBFs straddling the intersection, the reason for mode
`Overlap`.

## 7. Norm-preserving interpolation, and the two-TBF form, mode `Overlap` (#4960)

**Along one TBF.** The time-derivative coupling along the path is
`τ_IJ(t) = ⟨φ_I(R(t))|∂_t φ_J(R(t))⟩ = d_IJ · Ṙ`. A finite difference of the
overlaps between consecutive points (Hammes-Schiffer & Tully 1994) misses a
spike narrower than the step; the norm-preserving interpolation of Meek &
Levine (2014) instead interpolates the states between the step's two ends
so that they stay normalized, and returns the step's average coupling, whose
integral over the step is the rotation the two ends' overlap records. For two states this note
derives the form directly. Let the sign-fixed overlap of the step be
`U = ⟨φ(t_n)|φ(t_{n+1})⟩`, and let the states over the step be

```
φ_0(t_n + s) =  cos(θ s/Δt) φ_0(t_n) + sin(θ s/Δt) φ_1(t_n)
φ_1(t_n + s) = −sin(θ s/Δt) φ_0(t_n) + cos(θ s/Δt) φ_1(t_n)
```

Then `U = [[cos θ, −sin θ], [sin θ, cos θ]]`, and
`τ_01 = ⟨φ_0|∂_s φ_1⟩ = −θ/Δt`, constant over the step:

```
τ̄_01 = atan2(U_01 − U_10, U_00 + U_11) / Δt,        τ̄_10 = −τ̄_01
```

At a small step `U ≈ 1 + Δt τ` and this is `τ_01`; the integral over a
passage, `Σ_n Δt τ̄_01`, is minus the total rotation of the states, the same
number `∫ d_01 · Ṙ dt` gives at a step that resolves `d` (#4960's (a)), and it
holds at a step that does not, as long as no single step rotates the states
past π/2 (beyond it `θ` and `θ − π` are indistinguishable from `U`). The form
uses only the overlaps, so no coupling vector is asked of the backend in this
mode. For N > 2 states the Meek–Levine expression applies pair by pair; the
toy has two.

On the narrow cut a step five times the spike's width (Δt = 100, about 1 bohr)
rotates the states, in the step that straddles the spike, by up to
`π/2 − atan(0.2) ≈ 1.37` rad when the spike is at the step's middle (section
"Scales"; 1.26 rad in #4960's test, whose step runs from x = −1.05 to 0.17),
past π/4, so the off-diagonal of `U` exceeds the diagonal there. Sign fixing must then use the diagonal's sign
alone, as section 4's rule does; a largest-element test would refuse the
step.

**Between two TBFs.** In the coupling term of section 5 write
`⟨χ_i|∇|χ_j⟩ = S^χ_ij w`. At equal widths
`w = i (P_i + P_j)/2 − α (R_i − R_j)`, so

```
−(1/m) d_IJ(R_c) · w S^χ_ij = −i S^χ_ij d_IJ(R_c) · (P_i + P_j)/(2m)  +  (α/m) S^χ_ij d_IJ(R_c) · (R_i − R_j)
```

The first term is a mean time-derivative coupling. **Choice:** mode `Overlap`
replaces `d_IJ(R_c) · (P_i + P_j)/2m` by the mean of the two TBFs' own
along-trajectory couplings and drops the second term:

```
H_ij = −(i/2) S^χ_ij ( τ̄^(i)_IJ + τ̄^(j)_IJ )          (I = I_i ≠ J = I_j)
```

where `τ̄^(i)_IJ` is the NPI coupling of the pair (I, J) along TBF i over the
step (from TBF i's own consecutive overlaps, which hold every pair), in the
shared sign convention. It is Hermitian:
`H_ji* = (i/2) S^χ_ij (τ̄^(j)_JI + τ̄^(i)_JI) = H_ij`, using
`τ̄_JI = −τ̄_IJ`. The replacement is exact when the two TBFs coincide; it
differs from mode `Vector` at first order in their separation in units of the
width, and the dropped term is of the same order. No centroid evaluation is
made for a coupling element in this mode (the same-state elements still take
one, energies only).

## 8. The amplitude integrator (#4960)

The TBFs move first (their motion does not depend on `c`), so at each step
`S`, `H` and `Ṡ` are known at both ends. With `M(t) = S⁻¹ (H − i Ṡ)`:

```
c_{n+1} = exp( −i Δt M_{n+½} ) c_n,        M_{n+½} = ½ ( M_n + M_{n+1} )
```

`M` is not Hermitian (it is S-self-adjoint up to the `Ṡ` term), so the
exponential is a general dense one (Padé with scaling and squaring, or
eigendecomposition of the small matrix; the package takes a Taylor series
with scaling and squaring). The scheme is second order: the local
error is `O(Δt³ ‖dM/dt‖ ‖M‖)` from the commutator of `M` at different times,
and the norm `c† S c`, conserved by the exact flow (section 3), drifts by that
order per step. Concretely, with `M` linear over the step the exponential
misses Magnus's second term `(Δt²/12) [M_n, M_{n+1}]`, and the average of a
curved `M` misses `(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`; an error `δc` moves
`c†Sc` by at most `2 ‖S‖ ‖c‖ ‖δc‖`, which bounds the drift to leading
order. With two TBFs on different states `S = 1` and `M` is Hermitian, so
the step is unitary and the norm is kept to rounding. The step is refused when `S`'s smallest eigenvalue falls below
1e-8 (two TBFs nearly the same function), since `S⁻¹` then amplifies rounding
by more than 1e8.

**Choice:** in mode `Overlap` the coupling `τ̄` belongs to the step, not to
a point, so the coupling elements at both ends are built from the step's
`τ̄` (each end with its own `S^χ_ij`), after the TBFs have moved. The
same-state elements, `S` and `Ṡ` at the step's end are kept and serve as the
next step's start, unless a TBF has been added since (a spawn), when they are
assembled afresh. Each run records the largest `|d_IJ(R_c)|` a centroid
evaluation returned and the smallest eigenvalue of `S`, #4962's measures of
the near-singular term.

`basis::Step::drift_bound` is that bound for one step, and `run` sums it
over a run as `Outcome::norm_bound` (#4962). It is a 1-norm bound and loose:
on the cone, drifts of 1e-6 to 4e-5 sit under bounds of 1e-3 to 1e-2.

Populations and the energy, for #4961's readout:

```
N_J = Σ_{i,j on J} c_i* S_ij c_j / (c† S c),        ⟨Ĥ⟩ = c† H c / (c† S c)
```

## 9. Spawning (#4961)

**The criterion.** A TBF i on state I watches its coupling to each other state
J, `Λ_IJ(t_n) = |τ̄^(i)_IJ|` (mode `Overlap`) or `|d_IJ(R_i) · P_i/m|` (mode
`Vector`). It spawns onto J at step n when `Λ` passes a maximum above a
threshold, `Λ_{n−1} < Λ_n ≥ Λ_{n+1}` and `Λ_n > Λ_spawn`, and no TBF already on
J overlaps the would-be child, `|S^χ_{child,k}| ≤ 0.6` for every k on J, with
the child as adjusted below (Ben-Nun & Martínez 2002; spawning at the
coupling's maximum is the simplest form of the "optimal spawning" of Yang
et al. 2009). The maximum is known one step late, so the TBF keeps its state
of the previous step; with no back-propagation the basis is rebuilt from
`t_n` on.

**The child** is placed at the parent's `R` at `t_n`, on state J, with zero
amplitude, the parent's phase, and the parent's `Carried` and signs (so the
child's state convention is the parent's, section 6). Its momentum conserves
the classical energy, `P'·P'/2m + E_J(R) = P·P/2m + E_I(R)`, by a change
along a unit direction `u`, `P' = P + β u`:

```
β² + 2 (P·u) β − 2m (E_I − E_J) = 0
β = −P·u + sign(P·u) √( (P·u)² + 2m (E_I − E_J) )          (sign(0) = +1)
```

the root of smaller `|β|`, the least change. A negative discriminant is a
frustrated spawn, and none is made. The direction is one of three, a switch:
`u = d̂_IJ(R)` (one extra evaluation, at the spawn only), the gradient
difference `(∇E_J − ∇E_I)/|·|`, or `P̂` (then `P' = P √(1 + 2m(E_I − E_J)/P·P)`,
a rescaling). `β` is computed from the energies themselves, so the child's
classical energy equals the parent's to rounding, `ε · |E|`.

On the cut `D = 1` and the three directions are all ±x̂, which give the same
`β u`: the cut cannot tell them apart, and #4961's table will show one value
three times. The cone (#4962) can.

**Choice:** `Λ_spawn = 1e-3` a.u.⁻¹, a tenth of the wide cut's peak `|τ|`
and a fiftieth of the narrow one's (section "Scales"). It screens out the
small maxima and marks where a coupling region begins. A fifth or a
25th of it moves the cut's populations by under 0.003. The run
(`src/run.rs`) keeps the basis of every point, since a maximum at `t_n` is
seen only at `t_{n+1}` and a back-propagated child joins earlier still.

**Back-propagation and repeated spawning** (#4991). A coupling region is
one excursion of a TBF's `Λ` towards one state above `Λ_spawn`, from the
point `t_0` where it first passes it. Its first child is made at the
region's first maximum `t_s` as above. It is then propagated back on its own surface
to `t_0` by velocity Verlet at `−Δt`, with its phase and sign convention tracked as
forward. The run goes back to its basis at `t_0`, adds the child with zero
amplitude, and runs on from there. Anything the run made after `t_0` is made
again, and the region's first child is not made twice. Without back-propagation
`t_0 = t_s` (#4961). With repeated spawning on, the parent then
spawns at each later point of the region where no TBF on the state overlaps
the would-be child above 0.6. That child joins at that point, with no
back-propagation. These are the forms of Ben-Nun & Martínez (2002), with the
region's start read at the TBF's centre. Under `Elements::Quadrature`
(#5009) a region lasts while either that or the coupling averaged over the
TBF's own density is above the threshold: `|⟨χ_i|d_IJ|χ_i⟩ · P_i/m|` (mode
`Vector`) or `|Σ_k W_k τ̄_k|` along its density's nodes (mode `Overlap`;
`Basis::averaged_strength`). The average starts the region earlier where
the density reaches the coupling before the centre does; the centre's
keeps every region the zeroth order sees, since near the cone's
intersection the average can cancel (`d` turns about it) or be unknown
(unsigned nodes). The maximum is still the centre's.

What it measured, against the grid (README, "Spawning on the cut"):
- Without back-propagation the child misses the half of the coupling its
  parent passed before the maximum: 0.15 wide and 0.39–0.42 narrow.
- With it, the narrow cut comes to 0.965 against 0.974 and the wide cut to
  0.430 against 0.515.
- Repeated spawning adds nothing: the back-propagated child overlaps its
  parent above 0.6 through the region.
- The wide cut's remaining gap was section 5's zeroth-order saddle point. A
  Gaussian 0.71 bohr wide (density) feels `d` and `E` averaged over its width,
  not at its centre. With both integrated exactly, the same two TBFs give 0.54
  wide and, once the child joins early enough to see the smeared coupling,
  0.93 narrow.
- With section 5's quadrature (#5009) the cut comes to 0.53 wide and 0.94
  narrow in both modes; read at the centre alone, the narrow cut's region
  starts too late for the smeared coupling and gets 0.80.

**The initial basis** for #4961 and #4962: an initial Gaussian of width α on
coordinate k, centre `R_0`, momentum `P_0` has Wigner distribution
`∝ exp(−2α (r − R_0)² − (p − P_0)²/(2α))`, so the samples are normal with
standard deviations `1/(2√α)` in position and `√α` in momentum, each the
centre of one initial TBF with `c = 1`, run alone, its populations averaged
over the samples.

## 10. The hybrid mode: adiabatic TBFs with diabatic matrix elements (#5004)

Mode `Hybrid` of `src/basis.rs`. Each TBF i still rides adiabatic state
`I_i` on its exact adiabatic gradient (section 4), but the matrix elements
between TBFs are taken through each TBF's tracked diabats (#5003,
`src/diabatic.rs`). At a TBF's centre the maximized property gives `U`
(column A is diabat A's coefficients on the adiabats), aligned along the
TBF's path and carried into its sign convention, `Ũ = S U`; so the diabats
are `ψ_A = Σ_K Ũ_KA φ_K` and the adiabats, `Ũ` being orthogonal,
`φ_K = Σ_A Ũ_KA ψ_A`.

**The electronic function.** TBF i's is its state at its own centre, written
in the diabats there, and the diabats are taken to be one orthonormal set at
every geometry (the quasi-diabatic assumption; exact for exact diabats):

```
e_i = Σ_A Ũ_{I_i A}(R_i) ψ_A
```

It is frozen over the Gaussian: no r-dependence is left in the electronic
factor, which is what removes the centroid evaluation and the coupling vector.

**Overlap.** With orthonormal `ψ_A`,

```
e_ij = ⟨e_i|e_j⟩ = Σ_A Ũ_{I_i A}(R_i) Ũ_{I_j A}(R_j) = [Ũ(R_i) Ũ(R_j)ᵀ]_{I_i I_j}
S_ij = e_ij S^χ_ij
```

`e_ii = 1` (a row of an orthogonal matrix), so `S_ii = 1`. `S` is no longer
block diagonal: for `I ≠ J` and nearby centres
`e_ij = ⟨φ_I(R_i)|φ_J(R_j)⟩ ≈ (R_j − R_i) · d_IJ`, first order in the
separation, and for `I = J` it is `1 − O(|R_i − R_j|²)`. `e_ij` is summed in
one order, so `e_ji = e_ij` exactly.

**Hamiltonian.** In the diabats the electronic Hamiltonian is the matrix `W`,
and

```
H_ij = Σ_AB Ũ_{I_i A}(R_i) ⟨χ_i| T δ_AB + W_AB(r) |χ_j⟩ Ũ_{I_j B}(R_j)
```

**Choice** (the plan left it open): the potential by the zeroth-order
bra-ket average, `⟨χ_i|W_AB|χ_j⟩ ≈ ½ (W_AB(R_i) + W_AB(R_j)) S^χ_ij`, each
`W` in its own centre's tracked diabats, `W(R) = Ũᵀ E Ũ` (#5003's `w`). Then
`Ũ(R_i) W(R_i) = diag E(R_i) Ũ(R_i)`, so row `I_i` of `Ũ(R_i) W(R_i)` is
`E_{I_i}(R_i)` times row `I_i` of `Ũ(R_i)`, and likewise on the ket's side:

```
H_ij = e_ij [ T_ij + ½ (E_{I_i}(R_i) + E_{I_j}(R_j)) S^χ_ij ]
```

The diabatic matrix elements reduce to the TBFs' own adiabatic energies and
the electronic overlap; the off-diagonal `W` enters only through `e_ij`. The
average is zeroth order: exact for a constant `W`; for a linear one at equal
widths it puts `W` at the real midpoint `(R_i + R_j)/2`, where the exact
Gaussian integral puts it at the complex centre `z = R̄ + iΔP/(2c)`
(section 2), so it misses `(iΔP/2c) · ∇W` and, beyond that, the curvature at
`O(|R_i − R_j|²)`. It is Hermitian: `e`, `E` real and symmetric in i, j, `T`
and `S^χ` Hermitian.

- **Same state** (`I_i = I_j = I`): `H_ij = e_ij [T_ij + ½ (E_I(R_i) + E_I(R_j)) S^χ_ij]`.
  On the diagonal it is `T_ii + E_I(R_i)`, the other modes' diagonal exactly.
  Off it, against section 5's `T_ij + E_I(R_c) S^χ_ij`, the energy is the
  ends' average rather than the centroid's (the same to first order in the
  separation at equal widths) and the whole element carries
  `e_ij = 1 − O(|R_i − R_j|²)`.
- **Different states**: `H_ij = e_ij [T_ij + Ē S^χ_ij]`, with no derivative
  coupling: the coupling is carried by `e_ij`, the electronic factor's
  derivative in `Ṡ` (below), and their non-orthogonality.

**The time derivative.** `Ṡ_ij = ⟨χ_i e_i|∂_t (χ_j e_j)⟩` gains the
electronic factor's derivative:

```
Ṡ_ij = e_ij ⟨χ_i|∂_t χ_j⟩ + S^χ_ij ⟨e_i|∂_t e_j⟩,    ⟨e_i|∂_t e_j⟩ = [Ũ(R_i) Ũ̇(R_j)ᵀ]_{I_i I_j}
```

TBF j's step generator (#5003's `G = Ũ Ũ̇ᵀ`, the principal generator of
`Ũ_n Ũ_{n+1}ᵀ` over Δt, `diabatic::generator_matrix`) is constant over the
step on the path `Ũ(t_n + s)ᵀ = Ũ_nᵀ exp(G s)`, which ends at `Ũ_{n+1}ᵀ`
exactly. So `Ũ̇ᵀ = Ũᵀ G` all along it, and

```
⟨e_i|∂_t e_j⟩ = Σ_K [Ũ(R_i) Ũ(R_j)ᵀ]_{I_i K} G^(j)_{K I_j}
```

On the diagonal it is `G_II = 0`. For one TBF the mode's along-trajectory
coupling between its state and K is `G_{I K}`, #5003's `(Ũ Ũ̇ᵀ)_01` itself.
**Choice:** as with mode `Overlap`'s `τ̄` (section 8), `G` belongs to the step,
so the electronic part of `Ṡ` at both ends is built from the step's `G`,
each end with its own `Ũ` and `S^χ`; `S`, `H` and the nuclear part of `Ṡ`
at the step's end serve as the next step's start.

**The norm.** `dS_ij/dt = ė_ij S^χ_ij + e_ij dS^χ_ij/dt` with
`ė_ij = [G^(i)ᵀ Ũ_i Ũ_jᵀ + Ũ_i Ũ_jᵀ G^(j)]_{I_i I_j}`, and
`(Ṡ†)_ij = Ṡ_ji*` supplies the first term and `⟨∂_t χ_i|χ_j⟩`, so
`dS/dt = Ṡ + Ṡ†` holds as in section 3 and the exact flow keeps `c†Sc`.
`S` couples the states here, so two TBFs on different states no longer
make `S = 1`: the integrator is not unitary, and the drift is section 8's,
within `Step::drift_bound`'s estimate.

**Signs.** Each TBF carries its own aligned `U` (`diabatic::Frame`): at each
step the fresh `U` at the new centre is aligned to the last one by
`track::align` with the backend's raw state overlap of the step, and the
step's `G` taken between the two `Ũ`. Two TBFs' diabats are related only
through their histories. A TBF that starts a convention (`Basis::hybrid`'s
`parents[k] = None`) takes its fresh `U` as it comes, as a path's first
point; a TBF placed with another's `Carried` and signs (a second TBF by
hand, or a spawned child, `Basis::add_from`) takes that TBF's `U`
transported to its centre by the same alignment, with the raw overlap of its
point against the parent's carried one. On the cut, as in section 6, the
conventions then always agree.

**Populations.** **Choice:** with `S` coupling the states, the population
of J is the Mulliken share `N_J = Σ_{i on J} Re(c_i* (S c)_i) / (c†Sc)`,
which sums to 1 and is section 8's block form wherever `S` is block
diagonal. It can be slightly negative on a state with little amplitude.

The forces stay the exact adiabatic gradients, and no coupling vector, and
no centroid evaluation, is asked of the backend. The pair loops of the
assembly (`S`, `H`, the nuclear `Ṡ` per unordered pair; the electronic `Ṡ`
per ordered pair) run on the `rayon::ThreadPool` the basis is built with,
collected by index, so a 1-thread and a 4-thread pool give the same bits.

## 11. Spawning in the hybrid mode (#5005)

Section 9's spawning, unchanged in its loop (`src/run.rs`: the maximum,
the region's start, back-propagation, repeated spawning, the 0.6 cap), with
three things read differently in mode `Hybrid`.

**The criterion.** A TBF i on I watches `Λ_IJ(t_n) = |G^(i)_IJ|`, its own
step generator's element over the step that ended at `t_n` (section 10's
`G = Ũ Ũ̇ᵀ`, on the TBF's states), in place of `|τ̄_IJ|` or `|d_IJ · v|`;
with exact diabats it is `|⟨φ_I|∂_t φ_J⟩|` along the path, the quantity
the other two modes watch. A point with no step behind it (t = 0, a child's
first point) has none, as in mode `Overlap`. `Λ_spawn` is section 9's.

**The child's `U`** is its parent's at the spawn point. The child is placed
there with the parent's `Carried` and signs (section 9), so its fresh `U` is
aligned to the parent's frame by the raw overlap of its own evaluation
against the parent's point (section 10, `Frame::continuing`): the same
diabats, and `Ũ` in the same sign convention, to rounding. A back-propagated
child carries that frame back along its own `−Δt` steps by the same
alignment a forward step makes, and joins the basis at `t_0` with it; a
repeated child joins at its point by `Basis::add_from`.

**The child's momentum.** **Choice** (#5005): along the gradient
difference, `u ∝ ∇E_J − ∇E_I` at the spawn point, by section 9's `β`.
`∇E_I` is the parent's at its own point and `∇E_J` the child's start's: the
child's one evaluation, sign-fixed against the parent, gives it, and its
energy gives `E_J`. So a spawn asks the backend for nothing beyond the
child's start, and for no coupling vector. The direction `d̂_IJ` stays a
switch, at one extra evaluation per attempt, which asks for `d_IJ`; it is
made before the start, so an attempt that is refused costs that one
evaluation alone. On the cut all directions are ±x̂ and give the same child
(section 9); the evaluation counts differ.

What it measured (README, "Spawning in the hybrid mode"): at `ε = 0` the
hybrid mode's populations on both cuts are within 6e-4 of mode `Overlap`'s,
so it shares section 9's result: the narrow cut within the bar and the wide
cut 0.085 short of the grid, the zeroth-order evaluation's gap (section 10's
average of `W` over the pair is zeroth order too).

## Scales of the model

From `src/model.rs` at the starting parameters (`m = 2000`, `κ = λ = 0.01`,
`k = 0`). On the cut at `y = b` the mixing angle is
`θ = ½ atan2(λ b, κ x)`, so `|d_01| = |dθ/dx| = ½ κ λ b / (κ² x² + λ² b²)`:

| | wide, `b = 0.5` | narrow, `b = 0.1` |
|---|---|---|
| gap at x = 0, `2λb` (hartree) | 0.01 | 0.002 |
| peak `|d_01| = κ/(2λb)` (bohr⁻¹) | 1 | 5 |
| half width of the spike in x, `λb/κ` (bohr) | 0.5 | 0.1 |
| at `v = P/m = 20/2000`: peak `|τ|` (a.u.⁻¹) | 0.01 | 0.05 |
| full width of the spike in time, `2λb/(κ v)` (a.u.) | 100 | 20 |
| Landau–Zener upper → lower, `exp(−2π (λb)² / (2κ v))` | 0.456 | 0.969 |

The passage through the whole spike rotates the states by π/2. The
Landau–Zener number (Zener 1932) is the diabatic survival probability for
diabats of slopes `±κ` and coupling `λb`; it is the estimate #4961's grid is
compared with, not its reference.

On the cone the intersection is at the origin, `|d| = 1/(2ρ)` at
distance ρ (at κ = λ), and the gap is `2κρ`.

## Literature

- E. J. Heller, "Frozen Gaussians: a very simple semiclassical
  approximation", J. Chem. Phys. 75, 2923 (1981).
- T. J. Martínez, M. Ben-Nun and R. D. Levine, "Multi-electronic-state
  molecular dynamics: a wave function approach with applications",
  J. Phys. Chem. 100, 7884 (1996).
- M. Ben-Nun and T. J. Martínez, "Nonadiabatic molecular dynamics:
  validation of the multiple spawning method for a multidimensional
  problem", J. Chem. Phys. 108, 7244 (1998).
- M. Ben-Nun and T. J. Martínez, "Ab initio quantum molecular dynamics",
  Adv. Chem. Phys. 121, 439 (2002).
- S. Yang, J. D. Coe, B. Kaduk and T. J. Martínez, "An 'optimal' spawning
  algorithm for adaptive basis set expansion in nonadiabatic dynamics",
  J. Chem. Phys. 130, 134113 (2009).
- G. A. Meek and B. G. Levine, "Evaluation of the time-derivative coupling
  for accurate electronic state transition probabilities from numerical
  simulations", J. Phys. Chem. Lett. 5, 2351 (2014).
- B. F. E. Curchod and T. J. Martínez, "Ab initio nonadiabatic quantum
  molecular dynamics", Chem. Rev. 118, 3305 (2018).
- B. Mignolet and B. F. E. Curchod, "A walk through the approximations of
  ab initio multiple spawning", J. Chem. Phys. 148, 134110 (2018).
- S. Hammes-Schiffer and J. C. Tully, "Proton transfer in solution:
  molecular dynamics with quantum transitions", J. Chem. Phys. 101, 4657
  (1994).
- H. Köppel, W. Domcke and L. S. Cederbaum, "Multimode molecular dynamics
  beyond the Born–Oppenheimer approximation", Adv. Chem. Phys. 57, 59
  (1984): the linear-vibronic model.
- G. Herzberg and H. C. Longuet-Higgins, Discuss. Faraday Soc. 35, 77
  (1963), and C. A. Mead and D. G. Truhlar, J. Chem. Phys. 70, 2284 (1979):
  the sign change of a real state around an intersection.
- C. Zener, Proc. R. Soc. Lond. A 137, 696 (1932).
- E. Hairer, C. Lubich and G. Wanner, *Geometric Numerical Integration*,
  2nd ed., Springer (2006): velocity Verlet's shadow Hamiltonian.
