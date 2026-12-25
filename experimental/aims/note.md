# The engine's equations

What `experimental/aims` adds to the working equations of
[`experimental/dynamics/note.md`](../dynamics/note.md), which stays its
milestones' record and is cited here as "toy §n". Its notation holds
throughout, with one mass `m_k` a coordinate. Sections are numbered in the
order they were added, each naming its issue; the literature is at the end.
Atomic units.

## 1. Pair elements from each TBF's own linear expansion (#6206)

`src/crude.rs`. It takes the place of toy §3's `S`, `H` and `Ṡ`; the TBFs'
motion (toy §4) does not change.

**The electronic function.** TBF i's is its adiabatic state frozen at its own
centre, not the adiabatic state at each nuclear point as in toy §1:

```
Ψ(r, t) = Σ_j c_j(t) χ_j(r; t) φ_{I_j}(R_j(t))
```

These are crude adiabatic functions whose reference point moves with the TBF.
Nothing of r is left in them, so `∇²` acts on `χ_j` alone: no derivative
coupling and no second-derivative coupling comes from the kinetic operator,
and none is dropped. In exchange `φ_{I_j}(R_j)` is no eigenfunction of
`Ĥ_el(r)` away from `R_j`, and two centres' states are not orthogonal. Both
are read from the N x N state overlap of the pair,

```
O_KL = ⟨φ_K(R_i)|φ_L(R_j)⟩
```

with the bra's convention on its rows and the ket's on its columns: a
backend's raw overlap `⟨φ_K(R_i)|φ_L(R_j)⟩` is multiplied by TBF i's sign of K
and TBF j's sign of L. The two conventions need not be related.

**Overlap.**

```
S_ij = O_{I_i I_j} S^χ_ij
```

`O` is the identity at `i = j`, so `S_ii = 1`. `S` is not block diagonal by state.

**One row of the Hamiltonian.** At its centre TBF i knows, on its own states,
the matrix element of `Ĥ_el(r)` between its state I and each K. At `R_i` it is
`δ_KI E_I`. Its gradient, the states being held at `R_i`, is by
Hellmann–Feynman `⟨φ_I|∇Ĥ_el|φ_K⟩ = ∇E_I` for `K = I` and
`(E_K − E_I) d_IK` otherwise. (Differentiate `⟨φ_I|Ĥ_el|φ_K⟩ = 0`:
`⟨∇φ_I|φ_K⟩ E_K + ⟨φ_I|∇Ĥ_el|φ_K⟩ + E_I d_IK = 0`, and
`⟨∇φ_I|φ_K⟩ = d_KI = −d_IK`.) To first order in `r − R_i`:

```
row_i,K(r) = δ_{K I_i} [ E_{I_i} + (r − R_i)·∇E_{I_i} ]
           + (1 − δ_{K I_i}) (r − R_i)·(E_K − E_{I_i}) d_{I_i K}          (all at R_i)
```

`(E_K − E_I) d_IK` is finite where `d` is not: it is the numerator of `d`. Only
the TBF's own gradient enters, no other state's, and these are the
quantities a TBF of mode `Vector` already stores.

**The potential.** With the identity over the N states put beside either
state,

```
⟨φ_{I_i}(R_i)|Ĥ_el(r)|φ_{I_j}(R_j)⟩ = Σ_K ⟨φ_{I_i}(R_i)|Ĥ_el(r)|φ_K(R_i)⟩ O_{K I_j}  ≈  Σ_K row_i,K(r) O_{K I_j}
                                    = Σ_K O_{I_i K} ⟨φ_K(R_j)|Ĥ_el(r)|φ_{I_j}(R_j)⟩  ≈  Σ_K O_{I_i K} row_j,K(r)
```

Each is one centre's expansion. **Choice:** their mean, which makes `H`
Hermitian:

```
V_ij = ½ [ Σ_K ⟨χ_i|row_i,K|χ_j⟩ O_{K I_j} + Σ_K O_{I_i K} ⟨χ_i|row_j,K|χ_j⟩ ]
H_ij = O_{I_i I_j} T_ij + V_ij
```

The nuclear integral of a linear function is its value at the complex centre
of `χ_i* χ_j` (toy §2), `⟨χ_i|(r − R)_k|χ_j⟩ = S^χ_ij (z_k − R_k)` for either
centre `R`. No centroid is evaluated. Swapping i and j transposes `O`,
conjugates `z` and `S^χ`, and exchanges the two terms, so `H_ji = H_ij*`.

*Diagonal:* `z = R_i` and `O = 1`, so `V_ii = E_{I_i}(R_i)` and
`H_ii = T_ii + E_{I_i}(R_i)`, as in every other mode (section 5 adds to it).

**What is approximate.** Two things: the second and higher orders of
`Ĥ_el(r)` in `r − R`, and the states beyond the N. A model whose diabatic `W`
is linear in r and N x N has neither, so there `S` and `H` are the exact
integrals, whatever the separation: `crude.rs`'s test measures 2e-15 of the
largest term, and 1.8 with the `d` terms left out. In a molecule a state L
beyond the N is missed in `Σ_K row_i,K O_{K I_j}` by
`(r − R_i)·(E_L − E_I) d_IL O_{L I_j}`, second order as `O_{L I_j}` is itself
first order in `R_i − R_j`.

**The time derivative.** The ket's electronic function moves with its centre:

```
Ṡ_ij = O_{I_i I_j} ⟨χ_i|∂_t χ_j⟩ + S^χ_ij ⟨φ_{I_i}(R_i)|∂_t φ_{I_j}(R_j)⟩
⟨φ_{I_i}(R_i)|∂_t φ_{I_j}(R_j)⟩ = Σ_K O_{I_i K} τ⁽ʲ⁾_{K I_j},        τ⁽ʲ⁾_{K J} = d_KJ(R_j)·Ṙ_j
```

The ket stores `d_{I_j K} = −d_{K I_j}`, so the sum is
`−Σ_{K ≠ I_j} O_{I_i K} d_{I_j K}·Ṙ_j`. Here `d` itself enters, not its
numerator, so `Ṡ` grows as the inverse gap at a TBF's centre; no element
has it at a centroid. On the diagonal the sum is zero.

**The norm.** `dO_KL/dt = Σ_M O_KM τ⁽ʲ⁾_ML + Σ_M τ⁽ⁱ⁾_MK O_ML`, and
`(Ṡ†)_ij = Ṡ_ji*` supplies the second sum and `⟨∂_t χ_i|χ_j⟩`, so
`dS/dt = Ṡ + Ṡ†` and the exact flow keeps `c†Sc` (toy §3). With N states of a
larger space each sum misses what `∂_t φ_J` has outside the other centre's N,
and the equality holds only up to that.

**Signs.** Flipping state K in TBF i flips row K of `O` and `d_{I_i K}`: for
`K ≠ I_i` they meet only as a product. Flipping `I_i` flips every term once.
So an element changes by its two TBFs' own states' signs and nothing else,
which `c` absorbs, and a geometric phase needs no
convention: it is in the overlaps.

### Beside the other modes

- **The toy's hybrid mode** (toy §10) is this at zeroth order: with `z` put
  at each centre in turn the rows leave `E` alone,
  `V_ij = ½ O_{I_i I_j} (E_{I_i} + E_{I_j}) S^χ_ij`. It drops both the
  gradients and the `d` terms.
- **Mode `Vector`** (toy §3, §5, §6) has the same Ψ only for a complete basis. Its
  states follow r, its `S` is block diagonal, and its coupling is
  `−d_IJ(R_c)·∇/m` at the centroid; here the coupling is the d terms and `O`.

### Where the form is from

- **Moving crude adiabatic states.** Joubert-Doriol, Sivasubramanium,
  Ryabinkin and Izmaylov (2017) propose adiabatic states depending on the
  Gaussians' centres for on-the-fly dynamics, and Joubert-Doriol and Izmaylov (2018)
  develop them variationally. The 2018 paper computes the Hamiltonian
  between two centres exactly, from the electron-nuclear integrals of the two
  centres' transition density, and names Taylor expansions about the centres
  as an uncontrolled approximation. This section is that expansion, and
  propagates neither centres nor states variationally.
- **The bra-ket averaged Taylor expansion (BAT).** Makhov, Glover, Martínez
  and Shalashilin (2014) average the first-order expansions of `E_I(r)` about
  the two TBFs' centres, to spare the centroid's evaluation. There the states
  are the global adiabatic ones: the expansion is of one surface, and the
  coupling is `d_IJ` taken at zeroth order with `∇` on the Gaussian.
- **The two together.** Fernandez-Alberti, Makhov, Tretiak and Shalashilin
  (2016) use each Gaussian's own states at its centre (their time-dependent
  diabatic basis) with BAT, on Ehrenfest trajectories. `S` and `Ṡ` above are
  theirs (their eqs 13 and 17 to 20). Their final potential element (eq 16)
  keeps `½ O_IJ [E_I(R_i) + E_J(R_j) + (r − R_i)·∇E_I + (r − R_j)·∇E_J]` and no
  term in `(E_K − E_I) d_IK`.
- **What differs here:** the `d` terms of the rows, which make the element
  exact for a linear `W`, and adiabatic trajectories, one state a TBF. We
  know of no paper that writes the element of this section in this form.

## 2. Propagator (#6210)

The amplitude equation is `i S ċ = (H − i Ṡ) c` with `dS/dt = Ṡ + Ṡ†`
(toy §3), `S` and `H` Hermitian. Nothing more is
assumed of them here: `S` may be complex and may couple the electronic states.
The default step (toy §8) exponentiates `S⁻¹ (H − i Ṡ)`, which is not
Hermitian, so the norm drifts at the integrator's order, and `S⁻¹` has to
exist. `Propagator::Orthonormal { cut }` removes both.

**The generator in orthonormal coordinates.** Let the columns of `X(t)`, one
per direction kept, satisfy `X†SX = 1`, and put `c = X b`, so that
`c†Sc = b†b`. The equation projected on those columns is

```
i ḃ = G b,        G = X†HX − i A,        A = X†ṠX + X†SẊ
```

`A` is anti-Hermitian: `A + A† = X†(Ṡ + Ṡ†)X + X†SẊ + Ẋ†SX = d(X†SX)/dt = 0`.
So `G` is Hermitian and the exact flow of `b` unitary, whether or not `X`
spans every direction: with fewer it is the variational equation on the span
kept. Splitting each term of `A` into its two parts, the Hermitian ones
cancel, and

```
G = X† [ H − (i/2)(Ṡ − Ṡ†) ] X − (i/2)( X†SẊ − Ẋ†SX )
```

The first term needs one point's matrices alone. The second is the turning
of the coordinates, and depends on which `X` is taken: any `X R(t)`, `R`
unitary, is as good. Taking the one for which it vanishes, coordinates that
do not turn, leaves only the first.

**The transport between a step's two ends.** At each end take the
coordinates of its own `S`, with `S = Σ_k λ_k u_k u_k†`,

```
S^{1/2} = Σ' √λ_k u_k u_k†,        X = Σ' u_k u_k† / √λ_k,        λ_k > cut in both sums
```

which do turn between the ends. Let `T` carry `b` from the start's to the
end's: the end's coordinates that did not turn are `X_1 T`. About the step's
midpoint, with `S̄ = ½ (S_0 + S_1)` and any smooth `X`,

```
X_1† S̄ X_0 = 1 + (Δt/2)( Ẋ†SX − X†SẊ ) + O(Δt²) Hermitian + O(Δt³)
```

so its anti-Hermitian part is the turning over the step, and `X_1 T` does not
turn, to the step's order, when `T† X_1† S̄ X_0` is Hermitian and positive.
That is the polar decomposition: `T` is the unitary factor of

```
M = X_1 S̄ X_0 = ½ ( X_1 S_0^{1/2} + S_1^{1/2} X_0 ),        T = M (M†M)^{-1/2}
```

The second form divides by `√λ` where the first divides by `λ`, and is the
one computed. With every direction kept it is never singular:
with `Q = S_1^{-1/2} S_0^{1/2} = W Σ V†`, `M = ½ (Q + Q^{-†}) = W ½(Σ + Σ⁻¹) V†`,
so its singular values are 1 or more and `T = W V†` is `Q`'s own factor.
Choosing other eigenvectors for `X_0` or `X_1` (a degenerate pair, a phase)
changes `T` with them and leaves the step as it is.

**The step.** With `K = H − (i/2)(Ṡ − Ṡ†)`,

```
b_0 = S_0^{1/2} c_n
G_0 = X_0 K_0 X_0,        G_1 = T† X_1 K_1 X_1 T
b = exp( −i Δt ½ (G_0 + G_1) ) b_0
c_{n+1} = X_1 T b
```

or, over `n` substeps, the exponentials of `G` interpolated from `G_0` to
`G_1`. Every factor is unitary, so `c†Sc` is kept to rounding. The step is
the midpoint exponential of a smooth Hermitian generator, second order, its
error Magnus's `(Δt²/12)[G_0, G_1]` (as `1/n²` in the substeps) and the
curvature of `G` (not reduced by substeps).

**Directions under the cut.** `S`'s small eigenvalues belong to
combinations of TBFs that are nearly the zero function. One at or under
`cut` is in neither sum above, so `b` never has a part on it. `T` is then a
partial isometry, of the rank of the ends' common directions (singular values
of `M` over ½; one dropped at a single end has 0):

- a direction that goes under the cut in the step is not in `T†T`; the norm
  `‖(1 − T†T) b_0‖²` is lost and recorded, and both generators are
  restricted to `T†T`, so what is left moves unitarily;
- a direction that comes back over the cut enters with no amplitude, and
  couples from the next step on;
- one under the cut throughout costs nothing: the span kept moves, and `b`
  with it;
- a basis that starts the step with part of `c` under the cut (a first
  basis, a TBF just added) loses `Σ λ_k |u_k†c|²` over those directions, at
  most `cut · ‖c‖²`.

`Step::projected` gives the count of directions not carried and the norm
lost; a run lists the steps that left any out as `Outcome::projected`. The
norm is not divided out: `c†Sc` at the readout is the initial norm less the
sum of what is recorded.

**The cut.** `X K X` carries the rounding of `H` magnified by `1/cut`, and
`c = X b` that of the norm: at 1e-8, 1e-8 relative on the direction at the
cut (README.md, the norm of a 25-TBF swarm by cut). Duplicates to rounding have eigenvalues of `ε` times the count of TBFs,
1e-15 or so, and any cut between drops them.

`S^{±1/2}` and `(M†M)^{-1/2}` are functions of Hermitian matrices, taken from
the real symmetric embedding `[[Re, −Im], [Im, Re]]`, whose functions are the
embeddings of the functions, so its doubled eigenvalues need no sorting into
complex eigenvectors.

## 3. A coherent start (#6222)

`src/initial.rs`, `swarm`. One wavepacket `ψ_0`, a Gaussian on one state,
is expanded over several Gaussians `χ_i` on that state, which then
interfere; samples averaged over runs do not. The best expansion in the
least-squares sense is the projection `Pψ_0` onto their span:

```
c = S⁻¹ s,        s_i = ⟨χ_i|ψ_0⟩,        S_ij = ⟨χ_i|χ_j⟩
f = c†Sc = s†S⁻¹s = ‖Pψ_0‖² ≤ 1
```

`f` is the fraction of the packet captured, and the norm the run starts with.
This `S` is the nuclear one: in the crude form (§1) the run's `S` carries the
electronic overlaps too, and its norm at the start departs from `f` as they
do from 1.

**Under the cut.** `S⁻¹ = Σ' u_k u_k† / λ_k` over `λ_k > cut`, the span the
propagator (§2) keeps, so `f` counts nothing its first step would drop, and
no expansion inside that span holds more. A member equal to the packet then
takes all of it (`c = e_0`) if no direction is dropped, and otherwise
shares it with those it depends on.

**Adding a member** makes the span larger and `f` no smaller, if the cut
takes nothing. If it does the kept spans are not nested, and `f` can fall.
Let `φ = Pψ_0` be the smaller swarm's, `f` its norm, and `P'` the projector
of the larger one. The larger drops from `φ` the part `δ = Σ λ'|u'†c|² ≤
cut ‖c‖²` over the directions it leaves out, so

```
√(f f') ≥ |⟨P'φ|ψ_0⟩| = |⟨φ|ψ_0⟩ − ⟨(1 − P')φ|(1 − P')ψ_0⟩| ≥ f − √δ √(1 − f')
f − f' ≤ 2 ( f − √(f f') ) ≤ 2 √( cut ‖c‖² (1 − f') )
```

the first by Cauchy–Schwarz, with `‖P'φ‖² ≤ f`.

**What the fraction says of a mean.** Let `φ = Pψ_0/√f`, so `⟨φ|ψ_0⟩ = √f`,
and `A' = A − ⟨A⟩_ψ`. As `⟨ψ_0|A'|ψ_0⟩ = 0`,

```
⟨A'⟩_φ = ⟨φ − √f ψ_0|A'|φ⟩ + √f ⟨ψ_0|A'|φ − √f ψ_0⟩
|⟨A⟩_φ − ⟨A⟩_ψ| ≤ √(1 − f) ( ‖A'φ‖ + √f Δ_ψ A )
```

since `‖φ − √f ψ_0‖ = √(1 − f)`. The simpler `2 √(1 − f) Δ_ψ A` needs the
swarm's spread about the packet's mean, `‖A'φ‖`, to be no more than about the
packet's own. A small part far away makes it more: it is a bound near
`f = 1` for members near the packet, not in general.

**Signs.** `S_ij = S^χ_ij` holds only if the two TBFs' states are the same
function with the same sign, and the derivative couplings between a TBF and
another's child need the other states' signs too. `run::swarm` fixes each
member's signs from the nearest member's by the diagonal of their state
overlap, by way of points between them where it is under ½.

## 4. The crude elements in the basis (#6220)

`Coupling::Crude` of `src/basis.rs`: section 1's `S`, `H` and `Ṡ` at both
ends of a step, for every pair, same-state ones too. The amplitude steps of
toy §8 and section 2 take them as they are, since they ask only for
Hermitian `S` and `H` and `dS/dt = Ṡ + Ṡ†`.

- **The step's ends.** All three belong to a point, `Ṡ`'s electronic part
  too: it is `d·Ṙ` at the TBF's centre, not a step's mean as in mode
  `Overlap`. So the matrices at a step's end are the next step's start
  whole, and a pair takes one state overlap a step.
- **Signs.** The backend's overlap of two points is in the signs each
  point's evaluation returned. With TBF i's signs `s⁽ⁱ⁾` (toy §4),
  `O_KL = s⁽ⁱ⁾_K ⟨φ_K(R_i)|φ_L(R_j)⟩ s⁽ʲ⁾_L`. No sign is guessed from a
  diagonal, so no pair is refused for turning too far, and initial TBFs need
  not share a convention. An amplitude is that of its TBF's own convention.
- **Populations.** `S` couples the states, so state J's is the Mulliken share
  `N_J = Σ_{i on J} Re c_i* (S c)_i`, over `c†Sc` when normalized, as in toy
  §10. It needs the pairs' overlaps, so a basis keeps the `S` of its last
  assembly, and one of several TBFs has none before its first
  (`Basis::prepare`).
- **The screen.** A pair with `|S^χ_ij|` under it has all three elements 0,
  those of two functions apart: `H_ij` is as small as `S_ij` times an energy, and
  leaving out both keeps the zero of energy out of the error. Crossing the
  threshold moves `c†Sc` by `2 |c_i* S_ij c_j|`, which no step's bound has.
- **What is refused.** `Elements` other than the default: there is no
  centroid and no integral left to approximate.

## 5. A common curvature (#6235)

`Basis::with_curvature(K)`, none by default. A molecule's stiff modes curve
over a TBF's width, which section 1's rows leave out. Where every state
curves alike, by one symmetric D x D `K`, each row gains one scalar term, on
its own state:

```
row_i,K(r) = δ_{I_i K} [E_{I_i} + (r − R_i)·∇E_{I_i} + ½ (r − R_i)ᵀ K (r − R_i)]
             + (r − R_i)·(E_K − E_{I_i}) d_{I_i K}
```

A scalar in the electronic space needs no other state. Its integral follows
from `χ_i* χ_j` being a Gaussian about the complex centre z, of variance
`1/2c_k`, `c_k = α_ik + α_jk` (`Pair::quadratic`):

```
⟨χ_i|(r − R)ᵀ K (r − R)|χ_j⟩ = S^χ_ij [(z − R)ᵀ K (z − R) + Σ_k K_kk/2c_k]
```

and `V_ij` gains `¼ O_{I_i I_j}` times its sum over `R = R_i` and `R = R_j`.
`S`, `Ṡ` and the TBFs' motion do not change.

**Where it is exact.** Let `W(r) = ½ rᵀKr 1 + W_0 + Σ_k r_k W_k`. About any R,

```
½ rᵀKr = ½ RᵀKR + (r − R)·KR + ½ (r − R)ᵀK(r − R)
```

The first two terms are already in the TBF's `E(R)` and `∇E(R)`, which are
those of the whole `W`, and the third is the term added: nothing is counted
twice. So the bra's row and the ket's are each `W(r)` itself, whatever the
two centres, and their mean is the exact integral.

**The diagonal** is no longer `T_ii + E_{I_i}(R_i)`:

```
H_ii = T_ii + E_{I_i}(R_i) + ½ Σ_k K_kk/4α_ik
```

the mean of the curvature over the TBF's own density.

**The TBF's phase** stays the classical action, `γ̇ = Σ_k P_k²/2m_k − E(R)`,
without the new term. Any `γ̇` gives the same Ψ if `Ṡ` is built with the one
the TBF moves by, since it enters `χ` and `Ṡ` together; what `γ` does not
carry the amplitude does, as it already does the width's kinetic energy
`Σ_k α_k/2m_k`. In a harmonic well with `α = ½ √(Km)` the two leftovers are a
quarter of `ω` each, and one TBF's amplitude is `exp(−iωt/2)`: Schrödinger's
coherent state, the zero point whole. Without `K` it has half of it.

**What `K` is.** Section 1's `d` terms carry the curvature that the states'
mixing gives an adiabatic surface, `2 Σ_J (E_I − E_J) d_IJ,k d_IJ,l`. A
surface's Hessian has it too, so the exact `K` is the Hessian less that sum;
the ground state's Hessian at its minimum stands for `K` as far as the sum is
small there. Where the states' own curvatures differ from `K` the error is
again of second order in `r − R`, with the difference in the place of the
curvature (README, "The crude elements").

## 6. Orbitals that follow the nuclei (#6226, #6836)

`experimental/aims-pyscf`, `Frame::Follow`. §1 asks for `O` between two
centres and for `d` at each, and `d` has to be that `O`'s derivative. In a
molecule the integral over the electrons is a poor `O`: a core orbital sits on
its nucleus, so the overlap falls as the nuclei part whatever the states do.
This section takes another, and derives its `d`.

**The overlap.** Let `S(R)` be the overlap of the n atomic orbitals at `R`,
`C(R)` the molecular orbitals over them, and

```
C̄(R) = S(R)^½ C(R),        C̄†C̄ = 1
```

the same orbitals over the Löwdin-orthonormalised atomic ones. Take those n
functions as one set of labels at every geometry. A state is then a vector of
the Fock space over n labels, `C̄` and the CI vector together.

A label's centre moves with its atom, but the axes of a p or d function are the
laboratory's, so a molecule that turns leaves them behind. Let `Q_ab` be the
rotation that best fits a's nuclei onto b's, both centred on their mass (the
least mass-weighted squared distance, a proper rotation), and `D(Q)` the
orthogonal matrix that turns every shell's 2l + 1 real harmonics by Q, for
which `S(QR) = D(Q) S(R) D(Q)†`. The labels are turned by it before the two
points are compared:

```
O_IJ(a, b) = ⟨φ_I(a)|φ_J(b)⟩ = the determinant overlap of the CI vectors with the MO overlap  C̄_a† D(Q_ab)† C̄_b = C_a† S_a^½ D(Q_ab)† S_b^½ C_b
```

So

- `O(a, a) = 1`, and `O(a, b) = O(b, a)†`, since `Q_ba = Q_ab†`;
- `O` does not change when either point is moved or turned rigidly, and between
  a molecule and its turned self it is 1;
- `O(a, b)` of two points is a matrix of inner products, and
  `S_ij = O_{I_i I_j} S^χ_ij` of two TBFs has no negative eigenvalue. Of three
  or more it is a Gram matrix but for a loop: `Q_ca Q_bc Q_ab` is not 1 where
  the three shapes differ, by an angle of second order in how far. Beside
  ethylene's seam, for two points drawn at `S^χ` = 0.9, 0.5 and 0.1 of a third,
  that angle has the median 0.02°, 0.15° and 0.5° (of 2000 draws), where the
  turns themselves have 1.0°, 2.5° and 4.6°. An eigenvalue under the
  propagator's cut (§2) for that reason is dropped with the rest. §1's
  `Ṡ` takes `Σ_K O_IK d_KJ` for the derivative of `O_IJ` in R_j, which leaves
  the same loop out, of first order in the centres' distance.

`O` is not orthogonal: its singular values are the cosines between the two
points' N-state spaces, under 1 by what each has outside the other's. Its
polar factor `P` is orthogonal, but the `P_ij` of three points are no inner
products of one set of vectors, by the whole of that loss, and `P`'s
derivative away from coincidence is not `O d`. `O` is used as it is.

**Its derivative.** With `d^F_IJ = ⟨φ_I(R)|∂φ_J(R)⟩` in label space (`∂` one
nuclear coordinate's), the CI vectors and `C̄` both move:

```
d^F_IJ = c_I·∂c_J + Σ_pq γ_pq [C̄†∂C̄ + C̄†(∂D†)C̄]_pq,        γ_pq = ⟨φ_I|p†q|φ_J⟩
```

`I ≠ J`, so only active p, q have a `γ`: the core's part is `2⟨φ_I|φ_J⟩ = 0`.
By `C†SC = 1`, `C̄†∂C̄` is antisymmetric. Split `C`'s change into the one that
keeps the orbitals orthonormal and turns nothing, `−½ C (C†∂S C)`, and the
rotation `C X` of the CASSCF's response, `X` antisymmetric:

```
C̄†∂C̄ = X + A^F,        A^F = C†S^½(∂S^½)C − ½ C†(∂S)C = ½ C†[ S^½, ∂S^½ ]C
```

(`∂S = S^½∂S^½ + (∂S^½)S^½`). The labels' own turn is

```
∂D† = −∂w·G,        ∂w/∂R_A = I⁻¹ m_A (R_A − R_cm) ×
```

`w` the best fit's rotation vector and `I` the inertia tensor (the best fit to
first order is the turn that leaves no angular momentum behind; a linear
molecule's turn about its axis is no motion of its nuclei and is left out), and
`G_k` the antisymmetric matrix of `−(r × ∇)_k` in each shell's harmonics, about
the shell's own centre. The integral over the electrons has the same
`c_I·∂c_J` and `X`, with the atomic orbitals' own motion for the rest: with
`s_μν = ⟨μ|∂ν⟩`, `∂S = s + s†`,

```
⟨p|∂q⟩ = X + A,        A = C†sC − ½ C†(∂S)C = ½ C†( s − s† )C
```

`Σ γ_pq A_pq` is PySCF's CSF term, the one its translation factors
(`use_etfs`) leave out, and `c_I·∂c_J + Σ γ_pq X_pq` the rest. So

```
d (full)  = d_ETF + Σ_pq γ_pq A_pq            the raw overlap's derivative
d^F       = d_ETF + Σ_pq γ_pq (C†( ½[ S^½, ∂S^½ ] − S^½ (∂w·G) S^½ )C)_pq        the followed overlap's
```

Neither of PySCF's two couplings is the followed overlap's derivative. The one
with translation factors is short of it by the Löwdin orbitals' own turning
among themselves and by the labels' turning with the molecule.

**The remainder is cheap.** With `S = u r² u†`,

```
(u†∂S^½u)_ab = (u†∂S u)_ab / (r_a + r_b)
½ Σ_pq γ_pq (C†[S^½, ∂S^½]C)_pq = Σ_μν W_μν ∂S_μν,
W = u ( ½ f ∘ g ) u†,        g = u†C γ C†u,        f_ab = (r_a − r_b)/(r_a + r_b),   |f| < 1
```

one diagonalisation of `S` and one trace of `⟨∇μ|ν⟩` for every coordinate, and
for the turn three numbers, `Σ_pq γ_pq (C̄†G_k C̄)_pq`; no response equation, no
gap in a denominator.

**The potential's rows.** They take `(E_K − E_I) d_IK`, which §1 reads as
`⟨φ_I|∇Ĥ_el|φ_K⟩`. For states that are eigenvectors of `Ĥ_el` that is
Hellmann–Feynman; an SA-CASSCF's are so only inside their active space, in
either frame. What the rows need holds without it. Let the N states at r stand
for `Ĥ_el(r)`, and read them from centre R by the overlap in use:

```
W_IK(r) = Σ_L O_IL(R, r) E_L(r) O_KL(R, r)
∇W_IK at r = R:   δ_IK ∇E_I + d_IK E_K + E_I d_KI = δ_IK ∇E_I + (E_K − E_I) d_IK
```

whatever `O` is, if `d` is its derivative at coincidence. So `d^F` goes in the
numerator and in `Ṡ` alike, and `∇E_I` is of no frame. With the full `d` in
its place,

- a row is off by `(E_K − E_I) (r − R)·(d − d^F)_IK`, of the first order that
  the row claims to hold. It vanishes with the gap: `d − d^F` has no gap in a
  denominator, so the coupling's direction at a crossing is the same;
- `Ṡ` is off by `−S^χ Σ_K O_{I_i K} (d − d^F)_{I_j K}·Ṙ_j`, whatever the gap.
  In `Ṡ + Ṡ†` two TBFs at one point keep `S^χ (d − d^F)_{I_i I_j}·(Ṙ_j − Ṙ_i)`
  of it, zero only at one velocity, which a child and its parent do not have.
  That is no part of `dS/dt`, and the norm drifts by it.

**What the frame leaves out.** The functions behind the labels move with r,
and `∇` does act on them. Their part of the coupling is the difference

```
d − d^F = Σ_pq γ_pq ⟨p̄|∂q̄⟩        (p̄, q̄: the Löwdin orbitals turned with the molecule, over the molecular ones)
```

and the frame drops `−(1/m)(d − d^F)_IJ·∇` from `H` (and its second order),
bounded at a crossing where `d^F` is not. Its sum over the atoms is
`−⟨φ_I|∇_e|φ_J⟩`, the electrons' momentum in a frame they are carried along
by: in full `d` a uniform translation couples the states, which translation
factors exist to mend (Fatehi and Subotnik). In `d^F` it does not: a translation
leaves `S` and so the labels as they are, `Σ_A d^F_A = 0`, and `O` does not
change when either point is translated. Nor does a rotation couple them:
`Σ_A R_A × d^F_A = 0`, so a momentum taken along `d^F` at a spawn changes
neither the molecule's momentum nor its angular momentum. What is dropped there
is `−ω·⟨φ_I|L_e|φ_J⟩`, the electrons' angular momentum in a frame turning at
`ω`, which vanishes with the molecule's rotation and is real where it rotates.
The rest of the difference, the orbitals' motion against one another, is an
approximation and not an artefact.

Two limits of the choice. The best fit is unique but where the shape is linear
(the smallest turn is taken) or where two turns fit equally well, as two
geometries far apart can have it: there `Q` jumps, and `O` with it. And the
labels are the basis set's: the frame has no complete-basis limit, where
Löwdin's orbitals of two geometries have no reason to correspond.

## 7. Spawning and the kept overlaps in mode `Crude` (#6232)

- **When a child is refused.** Toy §9 refuses a child that a TBF of its own
  state overlaps above 0.6, the states apart in `S`. In mode `Crude` they
  are not, and a child can be nearly a combination of TBFs of both. So the
  test is its projection onto the span of the basis, `p = √(s† S⁻¹ s)`,
  `s_i = ⟨ψ_i|ψ_c⟩`, against the same 0.6. `p` is at most 1 and, but for
  directions left out, at least every `|s_i|`, and with `S'` the matrix with the child in it
  `1 − p² = 1/(S'⁻¹)_cc`: what the child adds. `S⁻¹` leaves out the
  directions the step does.
- **What the test costs.** The child starts at its parent's centre, in its
  parent's sign convention, so `s_i = O_{I_i J}(R_i, R_p) S^χ_ic` with the
  overlap the pair (i, parent) already has at this point, and 0 or 1 for the
  parent itself. A child refused has made no overlap.
- **The points of an overlap.** All of a pair's matrices belong to a point
  (section 4), so the end of one interval and the start of the next are one
  overlap, under one name: the end of the earlier interval, at the level it
  was last taken at. A centroid's evaluation at the two is not one, since
  it continues the history it is reached by. What is kept is dropped with
  the evaluations, but the overlaps at the earliest point a rebuild can go
  back to stay.
- **The matrices after a change of basis.** A child's joining and a
  selection each leave `S` assembled at that point, from kept overlaps and,
  for a child, its own new ones, so that the norm, the populations and the
  next refusal read the whole `S`.

## 8. A potential coupling between states (#6828)

Toy §1 takes states that diagonalise `Ĥ_el(r)`. A backend may diagonalise it
only inside blocks of states (two spins, or a spectator left diabatic). Then
two states of one block have a `d_IJ` and no potential between them, and two
of different blocks a potential

```
W_IJ(r) = ⟨φ_I(r)|Ĥ_el(r)|φ_J(r)⟩ = W_JI(r),        real, W_II = 0
```

(the diagonal is `E_I`), while their `d_IJ` is zero, or is left out if the
blocks' states are not of fixed separate spaces. As the sum of two operators,
the pair's element of `H` is the sum of two: the derivative one of toy §6 or
§7, zero across blocks, and

```
H^W_ij = ⟨χ_i|W_{I_i I_j}|χ_j⟩
```

taken at zeroth order, as `E_I` is on one state (toy §5):

| `Elements` | `H^W_ij` | exact for |
|---|---|---|
| `Centroid` | `S^χ_ij W_IJ(R_c)` | a constant `W`; a linear one at one momentum |
| `Centres` | `S^χ_ij ½ [W_IJ(R_i) + W_IJ(R_j)]` | a constant `W`; a linear one at one momentum and equal widths |
| `Quadrature(n)` | `Σ_k W_k W_IJ(r_k)` | a linear `W` at one momentum; else to the rule's error in `e^{iωt}` |

For a linear `W = w_0 + w·r` the integral is `w_0 S^χ_ij + S^χ_ij w·z`, `z` the
pair's complex centre (toy §2). `R_c` is its real part, so the centroid
leaves out `i S^χ_ij Σ_k w_k ΔP_k/2c_k`: the price of a real geometry, and
zero at one momentum. No gradient of `W` is asked for.

- **Hermitian:** `H^W_ji = (H^W_ij)*`, as `W` is real and symmetric and `R_c`,
  the mean and the nodes are the pair's.
- **`S` and `Ṡ` gain nothing.** The states stay orthogonal at each r, and `W`
  moves none of them.
- **Signs.** `W_IJ` changes with the sign of either state, as `d_IJ` does, and
  is put in the bra's convention by the same overlaps (toy §6).
- **The motion** is still on `E_I`: a potential exerts no force on a TBF.
- **A crossing of two diabats by one child (#6839).** Let their slopes differ by
  `ΔF`, a TBF pass at speed `v` and its child be made where they cross. The two
  momenta part by `ΔF t`, so the pair's element fades as
  `W |S^χ| ≈ W exp(−(ΔF t)²/8α)`, while its phase runs as `ΔF v t²/2`. At first
  order in `W` the amplitude is the integral of the two over t, and the
  population that crosses is

  ```
  P / P_LZ = 1 / √(1 + (ΔF/4αv)²),        P_LZ = 2π W² / (v ΔF)
  ```

  with `P_LZ` the integral without the fading, what the whole wavefunction
  gives. The rest needs child Gaussians at other momenta: it is the basis's
  error, not the element's, which is exact for a constant `W`.
- **Children beside the first (#6927)** are those: at its centre and phase where it is
  made, at `P + kΔ û`, `û` along the difference of the two forces, in which the pair
  parts, and `Δ` from the overlap of neighbours, `|S^χ| = exp(−Δ² Σ_k û_k²/8α_k)`.
  Their classical energies differ from the parent's. That is no error: the wave
  packet that crosses has a spread of them, and what the equations conserve is
  `c†Hc`.
- **Mode `Crude`** has its own element, below.

**In mode `Crude` (#7070).** Write `Ĥ_el(r) = Ĥ_b(r) + Ŵ(r)`: `Ĥ_b` has no element
between two blocks and `Ŵ` none within one, so the states diagonalise `Ĥ_b`. `Ĥ_b` is
§1's, its rows short of the K of other blocks: there `⟨φ_I|∇Ĥ_b|φ_K⟩ = 0`, and no
`d_IK` is asked for. TBF i holds one row of `Ŵ` at its centre, `W_{I_i K}(R_i)` over all K.
The electronic function is frozen there, so §1's identity over the N states goes beside
either of the two:

```
⟨φ_{I_i}(R_i)|Ŵ(r)|φ_{I_j}(R_j)⟩ = Σ_K ⟨φ_{I_i}(R_i)|Ŵ(r)|φ_K(R_i)⟩ O_{K I_j}  ≈  Σ_K W_{I_i K}(R_i) O_{K I_j}
                                 = Σ_K O_{I_i K} ⟨φ_K(R_j)|Ŵ(r)|φ_{I_j}(R_j)⟩  ≈  Σ_K O_{I_i K} W_{K I_j}(R_j)
```

and, by the mean of the two as in §1,

```
H^W_ij = S^χ_ij ½ [ Σ_K W_{I_i K}(R_i) O_{K I_j} + Σ_K O_{I_i K} W_{K I_j}(R_j) ]
```

- **Which side `O` is on.** A row is known on its own centre's states, so the sum
  over K runs over the bra's states in the first term (`O`'s column `I_j`) and over the
  ket's in the second (its row `I_i`). They are the row and the column that §1 takes;
  no other overlap is made.
- **The order.** Zeroth in `r − R` for `Ŵ` beside first for `Ĥ_b`. What is left out is
  `(r − R)·⟨φ_I(R)|∇Ŵ|φ_K(R)⟩`, the operator's own gradient with the states held. It is
  not `∇W_IK`, which has the turn of the states in it too: that turn is in `O`, which
  the element does have. So a `Ŵ` that does not depend on r is exact at any
  separation, however the states turn within their blocks, where
  `½ [W_IJ(R_i) + W_IJ(R_j)]` is not. With states that do not turn and a linear
  `W = w_0 + w·r` the element is `Centres`' one, short by
  `S^χ_ij w·(z − ½(R_i + R_j))`.
- **Hermitian.** Swapping i and j transposes `O`, conjugates `S^χ` and exchanges the
  two terms, as `W_IK = W_KI` is real: `H^W_ji = (H^W_ij)*`. One term alone is not.
- **On the diagonal** `O = 1` and `W_II = 0`: nothing. Between two TBFs on one state,
  and between two of one block, it is `W` to another block times `O` back from it,
  zero where the blocks' states are of fixed separate spaces, as two spins' are.
- **Signs.** `W_IK` and `O_KJ` both change with the bra's K and the product does not;
  what is left is the two TBFs' own states' signs, as §1's.
- **`S` and `Ṡ`** are §1's, with no `d` across the blocks in `Ṡ`.
- **Another operator** of which each TBF holds its own state's row takes the same form,
  `A` for `W` with its diagonal (`crude::operator`): on the diagonal `A_II(R_i)`.

## 9. A field (#6840)

In the dipole approximation `Ĥ_el(r, t) = Ĥ_el(r) − Σ_c μ̂_c ε_c(t)`. The states
stay those of the field-free `Ĥ_el(r)`, so `S` and `Ṡ` gain nothing, and with
`μ_IJ(r) = Σ_c p_c ⟨φ_I|μ̂_c|φ_J⟩` along a polarisation `p` and `ε_c = p_c ε`

```
H_ij(t) = H_ij − ε(t) D_ij,        D_ij = ⟨χ_i|μ_{I_i I_j}|χ_j⟩
```

with `D` taken as `H^W` is in §8, for a pair on one state too. `H(t)` is Hermitian
at every t, as `D` is and `ε` is real.

**In mode `Crude` (#7076)** `S` and `Ṡ` gain nothing either, and `D` is §8's element
for another operator, `−ε(t) μ̂` for `Ŵ`: TBF i holds its state's row `μ_{I_i K}(R_i)`
over all K, its own moment `μ_{I_i I_i}` in it, and

```
D_ij = S^χ_ij ½ [ Σ_K μ_{I_i K}(R_i) O_{K I_j} + Σ_K O_{I_i K} μ_{K I_j}(R_j) ]
```

- **Every pair, every block.** The dipole couples any two states, those of one block
  of §1's `Ĥ_b` and those of two, so K runs over all N. The overlaps are the pair's one.
- **The moments enter twice:** on the diagonal, where `O = 1` and `D_ii = μ_II(R_i)`,
  and between two TBFs as `μ_II O_IJ` and `O_IJ μ_JJ`, on two states too: these are no
  longer orthogonal, and a moment common to all states is then `μ S_ij` and moves
  nothing but a phase, as it should.
- **Exact** where the electronic operator does not depend on r (Condon in a fixed
  basis, a constant dipole between diabats), at any separation and however the
  adiabatic states turn. `μ_IJ(r)` does depend on r there: `Centres`' mean of it misses
  the turn. What is left out else is `(r − R)·⟨φ_I(R)|∇μ̂|φ_K(R)⟩`.

- **The step.** Substep j of n over a step from t to `t + Δt`, its midpoint at
  `s_j = (j + ½)/n`, takes `H` interpolated linearly between the step's ends at
  `s_j`, `D` without its turn (below) and `ε` at `t + s_j Δt` itself. `D` changes
  with the nuclei and `ε` with the carrier, so interpolating their product would
  leave an error of `ω²Δt²/8` in `ε`, which no substep reduces. The local error is
  the midpoint exponential's, of order `(Δt/n)³`, and `D`'s interpolation's.
- **`D` turns at the gap** (#6976). `D_ij` is a slow factor times
  `S^χ_ij = ⟨χ_i|χ_j⟩ = |S^χ_ij| exp(iθ_ij)`, in each `Elements` and mode. With one
  width per coordinate, `P̄ = ½ (P_i + P_j)` and `δ = R_i − R_j`,

  ```
  θ_ij = γ_j − γ_i + P̄·δ
  ```

  and as `γ̇ = T − E`, `Ṙ = P/m`, `Ṗ = F = −∇E`, each on its TBF's own surface,

  ```
  θ̇_ij = (T_j − T_i) − (E_j − E_i) + P̄·(P_i − P_j)/m + F̄·δ
       = −[ E_J(R_j) − E_I(R_i) − ½ (F_i + F_j)·δ ]            P̄·(P_i − P_j)/m = T_i − T_j
       = −Δ_IJ(R̄) + O(δ²)                                      Δ_IJ = E_J − E_I, R̄ the middle
  ```

  since `E_I(R̄) = E_I(R_i) + ½ F_i·δ + O(δ²)` and `E_J(R̄) = E_J(R_j) − ½ F_j·δ + O(δ²)`.
  Two TBFs on one state do not turn. The generator's other elements do not
  either: each TBF's energy is in its `γ`, so what is left on `H − iṠ`'s diagonal
  is the zero-point term.
- **A line between the ends of such an element is short.** Under a resonant carrier
  the step's integral, with `x = Δ Δt`, keeps

  ```
  ∫₀¹ [ (1 − s) + s e^{−ix} ] e^{ixs} ds = sinc²(x/2)
  ```

  of the amplitude, 0.74 at Δ = 0.375 and Δt = 5, however fine the substeps.
- **The turn taken out.** `D̃(s) = e^{−iθ(s)} D(s)`, elementwise, is slow. With
  `ϑ_ij = θ_ij(1) − θ_ij(0)` over the step and `θ` linear in it,

  ```
  D(s) = (1 − s) D(0) ∘ e^{i s ϑ}  +  s D(1) ∘ e^{−i(1 − s) ϑ}
  ```

  `θ` is the closed form's sum, not the argument of `S^χ_ij`, so `ϑ` is known at any
  number of turns. `ϑ` is antisymmetric: `D(s)` is Hermitian. What is left is the
  line's error in `|S^χ|` and `μ`, and `θ`'s own bend, `Δ̇ Δt²/8`; the turn itself is
  the substeps', whose midpoint is `(Δ Δt/n)²/24` over.
- **Whose phase.** The turn of `γ_j − γ_i` alone is another by `T_j − T_i`, which the
  momenta's part takes back. For two TBFs that have parted, on one state above
  all, it would put a turn on `D` that is not there. Where a child has its
  parent's momentum the two are the same.
- **In the generator's coordinates.** `D(s)`'s first term takes the start's own
  (`S⁻¹`, or §2's `X`) and its second the end's (`S⁻¹`, or `X T`), as `H`'s two ends do.
  These hold `S` alone, of one state's pairs, and so do not turn with the gap; mode
  `Crude`'s `S` has `O_IJ S^χ_ij` between states too, which does (below). In
  the orthonormal coordinates both terms are Hermitian; the step is then unitary
  under a field too.
- **What mode `Crude` leaves on a line.** `D_ij` is a real number times `S^χ_ij` there
  as well, so its turn is the same `θ_ij` and is taken out. The generator's `S⁻¹` or `X`
  is each end's own, and turns by `O_IJ` of itself between two states. So does
  `H − iṠ` with no field, in this mode: both are interpolated as they stand. `O_IJ` is
  0 for a child at its parent's centre and `d_IJ·(R_j − R_i)` to first order after.
- **Two TBFs at one centre** on flat surfaces stay one Gaussian, and the two
  amplitudes are Rabi's two-level problem exactly.
- **The child.** Absorption changes the state and not the nuclei: the photon's
  momentum is negligible, so the child has its parent's position and momentum, and
  the gap is the photon's. On its own surface it then parts from its parent. Set
  equal at the envelope's top and taken back to where the pulse begins to
  couple, it is near its parent through the whole pulse; set equal at the
  start it has left by the top.

## 10. What independent samples average to (#7096)

`run::Draws`, `initial::wigner`. A sample is one TBF `|χ_RP⟩|φ(R)⟩`, `χ` of the
packet's own width `α` and `φ(R)` the start's adiabatic state at its centre, with
`(R, P)` drawn from the packet's Wigner distribution `W_0`. The runs share no
phase, so over many of them a population is that of

```
ρ_0 = ∫ dR dP W_0(R, P) |χ_RP⟩⟨χ_RP| ⊗ |φ(R)⟩⟨φ(R)|
```

propagated, whatever propagates it. An exact propagation starts from `ρ_0` too.

**Its variance is twice the packet's.** The Wigner function of `χ_RP` is `W_0`
moved to `(R, P)`, so the nuclear part of `ρ_0` has `W_0 ∗ W_0`, and variances add
under a convolution. In each coordinate, with `ħ = 1`,

```
Var r = 1/(4α) + 1/(4α) = 1/(2α),        Var p = α + α = 2α
```

**For a ground state of frequency ω** the energy is quadratic in both, so each mode
holds `ω` where the packet holds `ω/2`. A Gaussian Wigner function with
`Var = n̄ + ½` in the mode's own units is a thermal state's, here `n̄ = ½`: `ρ_0` is
the oscillator at `kT = ω / ln 3` and not at rest, and holds `1/(1 + n̄) = 2/3` of
the packet a mode, 0.198 over four. On pyrazine the energy over the packet's is
`½ Σω = 0.226` eV.

**No other draw mends it.** `|ψ_0⟩⟨ψ_0|` is pure and a mixture of different states is
not, so of all averages over single Gaussians of the packet's width only the one
whose every sample is the packet starts as it. Drawing the centres nearer lowers the
extra variance, `1/(4α)` times the square of the scale, and gives up the spread of
starts the average is made for. A swarm (§3) has the phases that make it pure.

**The state.** `φ(R)` differs from sample to sample, where the packet of a vertical
excitation has one. The mean share of the other diabat at the start is
`∫ |ψ_0(r)|² sin²θ(r) dr`, `θ` the mixing angle of the adiabatic states against those
at the packet's centre: `R` is distributed as the packet's density. The packet has
none.

## Literature

- D. V. Makhov, W. J. Glover, T. J. Martínez and D. V. Shalashilin, "Ab
  initio multiple cloning algorithm for quantum nonadiabatic molecular
  dynamics", J. Chem. Phys. 141, 054110 (2014).
- S. Fernandez-Alberti, D. V. Makhov, S. Tretiak and D. V. Shalashilin,
  "Non-adiabatic excited state molecular dynamics of phenylene ethynylene
  dendrimer using a multiconfigurational Ehrenfest approach", Phys. Chem.
  Chem. Phys. 18, 10028 (2016).
- L. Joubert-Doriol, J. Sivasubramanium, I. G. Ryabinkin and A. F. Izmaylov,
  "Topologically correct quantum nonadiabatic formalism for on-the-fly
  dynamics", J. Phys. Chem. Lett. 8, 452 (2017).
- L. Joubert-Doriol and A. F. Izmaylov, "Variational nonadiabatic dynamics in
  the moving crude adiabatic representation: Further merging of nuclear
  dynamics and electronic structure", J. Chem. Phys. 148, 114102 (2018).
- S. Fatehi and J. E. Subotnik, "Derivative couplings with built-in
  electron-translation factors: application to benzene", J. Phys. Chem.
  Lett. 3, 2039 (2012).
