# The CASPT2 gradient and derivative coupling

This page is the design of record for `[gradient]` beside `[caspt2]`, the
analytic nuclear gradient of the DF-CASPT2 energy of one root (alone or of
a state average) and of one XMS, XDW or RMS state, and for `[nac]` beside
it, the derivative coupling between two multistate states, each at fixed
and at dynamic weights, closed and open shells. It is written before its
code. The energy's page, [`caspt2.md`](caspt2.md), holds the classes, the
couplings, the layouts and the config this page reads; the NEVPT2
gradient's, [`nevpt2_gradient.md`](nevpt2_gradient.md), holds everything
after the functional's adjoint (the orbital source term, z^c, the
Z-vector's rows, the gate, the derivative pass), and this page says only
what differs. `docs/caspt2/caspt2.tex` is the derivation: "The gradient",
"The multistate gradient" and "The derivative coupling". Each piece's own
spec is its rustdoc page ([`design.md`](design.md), "Where a design
lives"). Each rule has a row in [`rules/caspt2.md`](rules/caspt2.md), "The
CASPT2 gradient and coupling".

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which references | A one-root or a state-averaged `[casscf]`, at fixed and dynamic weights, closed or open shell | A `[casci]` is not stationary, and no RAS response is built ([`rasscf.md`](rasscf.md), "Out of scope") |
| Which energies | State-specific, XMS, XDW and RMS; the real and the imaginary shift; `frozen_core` in the gradient, not beside `[nac]` | What the energy has, but IPEA |
| IPEA | `ipea` other than 0 is refused | The energy reads the active orbitals as they are given and is not invariant to their rotation, so it has no derivative until a rule fixes that frame |
| Which crate | Modules of `fb_mrpt::caspt2`, safe Rust; the contracted 4-RDM's adjoint is `fb_ci::rdm`'s | The energy's crate and edges ([`caspt2.md`](caspt2.md), "The module and its edges") |
| Where it runs | gpu0, the manager's calls and the derivative pass aside | As the energy |
| The functional | E(h, B, c) in the MO basis of the orbitals as they are, f rebuilt from (h, B, γ) at every point ("The functional") | One reverse pass reaches every input; f_ij = f_ab = 0 are the Lagrangian's conditions, not the functional's |
| The Fock's bar | f̄ over every block joins z^c as one seed, z = f̄ + z^c, of Φ = ⟨z, f⟩'s adjoint | f enters H0 whole; one Fock adjoint exists already |
| The amplitudes | A multiplier λ by one more coupled solve wherever the energy is not stationary in them | The solve's operator is symmetric, so its adjoint is itself |
| U | The symmetric eigenvector's adjoint | It needs no iteration, and its gaps are the ones the energy refuses |
| The derivative pass | One, the CASSCF gradient's with the extra MO adjoint (h̄, Λ, X); the Z-vector `fb_mcscf::zvector::BlockTenants::solve` | [`nevpt2_gradient.md`](nevpt2_gradient.md), "The derivative pass" |
| The step | `caspt2_response`, in `nevpt2_response`'s place | One response step a method |
| References | Generated and committed: five-point differences of this tree's own `[caspt2]` energy, H_eff and U | [`testing.md`](testing.md), "Finite-difference references are generated, not recomputed" |
| Where the numbers are made | CUDA, one card | |

## The module and its edges

`fb_mrpt::caspt2` still knows nothing of a step and allocates nothing.
The gradient adds:

- **`fb_ci::rdm::rdm4_f_adjoint`** (#7235).
- **`adjoint`**: `Functional` and `energy` (#7241), `energy_adjoint`
  (#7255, #7257); `xms_energy` (#7252) and its adjoint (#7259);
  `xdw_energy` (#7256) and `xdw_adjoint` (#7264).
- **`classes_adjoint`** (#7242, #7243) and the couplings' `sigma_it`,
  `sigma_ta` and `sigma_ia` adjoints (#7244 to #7248).
- **`solve::multipliers`** and the shifts' terms (#7249).
- **`xms_adjoint`** (#7251, #7253) and `xdw::weights_adjoint` (#7256).
- **`lagrangian`** (#7258, #7262, #7263, #7269, #7271), over the shared
  `fb_mrpt::lagrangian` (#7250).
- **`nac`** (#7254, #7270, #7273), over the shared `fb_mrpt::coupling`.

What it reuses is the crate's top's, never `nevpt2`'s
([`crates/mrpt.md`](crates/mrpt.md), "What the two theories share"),
but dm3's bar and d^CAS's and d^PT2's combination:

| Piece | What it reuses |
|---|---|
| b's and the metrics' adjoints; the transition right-hand side's | `class_solve::adjoint`'s, under their own names |
| dm1 and dm2 as traces of dm3, backwards | `functional`'s `traces_adjoint` |
| dm3's bar onto the CI vectors | `fb_ci::rdm::trans_rdm3_adjoint`, at bra = ket for a state's own |
| Slab bars onto Λ; the MO blocks' | `integrals::LambdaTarget`, `slab_adjoint`, `mo_blocks_adjoint` |
| X, A and f̄'s share; z^c; Φ's adjoint | `lagrangian`'s `Tenants::inactive`, in a state's own frame `OwnFocks::inactive`, and `Tenants::phi` with no z^c |
| The rows, the solve, the gate, q, u and the mix | `Tenants::respond` there, on `Spans::downstream` |
| W^PQ and T^PQ; D^PT2's weights and S₁; the coupling's sum | `coupling`'s `pair`, `weights` and `s1_of`, `coupling` |
| d^CAS and d^PT2 | `fb_mcscf::nac`'s combination |

## The equations

### Conventions

[`caspt2.md`](caspt2.md)'s ("Conventions and layouts") and
[`nevpt2_gradient.md`](nevpt2_gradient.md)'s ("Conventions"), and:

- **A bar is a raw partial derivative at fixed everything else.** h̄, each
  Λ_L and f̄ are symmetric, and each pairs with its direction by the
  **full** Frobenius sum: dE = Σ_pq f̄_pq df_pq over every ordered pair.
  So a rectangular block read once, F̄_it = ∂E/∂f_it, is
  f̄_it = f̄_ti = ½ F̄_it, and f_ta and f_ia the same; an ε_p's bar is
  f̄_pp whole. f_tu's is raw while the pieces add onto it, and the
  caller symmetrizes it once, after dm2f's and dm3f's bars have gone onto
  it.
- **y** is a state's amplitudes in each class's orthonormal coordinates,
  `Solution::amplitudes`; U the classes' bases, UᵀSU = 1; V = Uᵀb;
  D = λ_k + Δ_t, unshifted; Σ the shift's diagonal, ε (real) or ε² / D
  (imaginary); C the couplings; M = D + Σ + C the solve's operator.
- **ȳ_r = ∂E/∂c_r** is a root's CI bar, raw and unprojected; it is not
  an amplitude. It is a derivative among the unit vectors of c_r's spin
  alone: off them a zero function gains a norm and E jumps. The roots' own are ȳ, the rotated states' ỹ̄.
- **U_JI** with two state indices is XMS's rotation, \|Ĩ⟩ = Σ_J \|J⟩ U_JI.
- **ζ** alone is XDW's exponent; ζ_sr is a root pair's multiplier.
- γ^(IJ)_tu = ⟨I\|E_tu\|J⟩, bra first.

### The functional

E2(h, B, c) of one state, at orbitals taken as they are:

```text
f       = h + Σ_L [ (Σ_rs B^L_rs D_rs) B^L − ½ B^L D B^L ]        D = 2 on the whole core, γ on the active block
ε_p     = f_pp                           p core or virtual
E0^act  = Σ_tu f_tu γ_tu
E2      = 2 y·V + y·(D + C) y            at M y = −V
```

- **f is rebuilt from (h, B, γ) at every point and never canonicalized.**
  ε is its diagonal; f_tu, f_it, f_ta and f_ia are read whole; f_ij and
  f_ab, i ≠ j and a ≠ b, are not read. A core or virtual rotation then
  changes the functional off the canonical point, which z^c answers for.
- **E2 is the reported one** at a shift: E_shift less Σ y·Σy, so no Σ is
  left in it but through y.
- dm1 and dm2 are traces of dm3, as NEVPT2's.
- f_ia is read though it vanishes at a one-root CASSCF: its bar does not.

### The amplitudes' multiplier

For one state J let the functional be w E2(y) + s̄·y, w its weight on the
state's own energy and s̄ a caller's gradient in y (a multistate
coupling's, "The multistate functional"; s̄ = 0 and w = 1 for a state on
its own). With L = w E2(y) + s̄·y + λ·(M y + V), ∂L/∂y = 0 is

```text
M λ = −(w ∂E2/∂y + s̄) = 2 w Σ y − s̄
```

since ∂E2/∂y = 2 V + 2 (D + C) y = −2 Σ y at the solution. The right-hand
side's shift part is 2 w ε y (real) or 2 w ε² y / D (imaginary).
**Unshifted with s̄ = 0, λ = 0 and no solve runs.** `solve::multipliers`
solves M λ = s for a caller's s, which is the line above, sign included,
on the solved state's bases, by the energy's conjugate gradients.

**The tolerance is 1e-10, not the energy's 1e-8**, for y and λ both, the
layer's option set by the response and no config key: the energy is
quadratic in the residual, the bars first order in it.

### The adjoint's operands

With λ solved, everything the state's functional reads (h, B, f and the
RDMs) appears in

```text
Q = L·(Ĥ + C) T  +  M_b·V  +  Σ_(P,R) P·Ŝ R  +  s̄·y's own reads
Ĥ = Uᵀ (A + Δ_t S) U      Ŝ = Uᵀ S U      at U fixed; at the point Ĥ = D, Ŝ = 1

T = y        L = w y + λ        M_b = 2 w y + λ
```

**M_b is not L**: E2 is 2 y·V, not y·V, so a class's adjoint takes three
amplitude sets. The shifts add, from λ·Σ y:

| Shift | One more pair (L, T) on Ĥ alone, not on C | Metric pairs (P, R) on Ŝ |
|---|---|---|
| none | | |
| real, Σ = ε Ŝ | | (ε λ, y) |
| imaginary, Σ = ε² Ŝ Ĥ⁻¹ Ŝ | (−ε² λ / D, y / D) | (ε² λ, y / D), (ε² λ / D, y) |

**These are bilinear forms, not weights on Ĥ's diagonal**: the imaginary
shift is a function of the matrix Ĥ, so its derivative has the elements
between two kept modes, −ε² λ_k y_l / (D_k D_l), and both shifts read S. A
diagonal weight per kept mode loses all of it.

So `classes_adjoint` takes, for one class, a list of pairs on Ĥ, a list of
pairs on Ŝ and one linear set M_b, the ± coordinates for a paired class,
with U fixed, and adds the bars of

```text
Q_class = Σ_p L_pᵀ Uᵀ(A + Δ_t S)U T_p + Σ_q P_qᵀ UᵀSU R_q + M_bᵀ Uᵀ b
```

summed over the tuples, onto what the class reads:

- **dm1 to dm3, dm2f, dm3f, dm4f**: A's and S's einsums backwards, and b's
  as PC-NEVPT2's.
- **E0^act**, which A reads beside the connected RDMs alone, dm2f − E0^act
  dm1 and the like: a metric's constant terms carry ⟨F⟩ − E0^act, which is
  0 and is never formed. So Ē0 is −⟨Ā, S less its constants⟩ of each class:
  −Σ_p L_p·T_p for Srsi, Srs, Sr, Si and Sir, not for Sijr and Sij, whose S
  has constants, and 0 for Sijrs, whose A is 0. `Bars::e0_act` holds it.
  Then f̄_tu += Ē0 γ_tu, γ̄_tu += Ē0 f_tu.
- **f_tu**, through A's Σ_λ s_λ f_{q_λ w} S.
- **ε**, through Δ_t: with n_t = Σ_p Σ_k L_p,tk T_p,tk, ε̄_a += n_t for
  each virtual label of tuple t and ε̄_i −= n_t for each core one, Sijrs
  among them.
- **the slabs**, by M_b alone, onto a `LambdaTarget`, and Sr's, Si's and
  Sir's one-body rows onto F^I's block, as f's rectangular bars are.

The f-contracted RDMs go back last. dm4f is `trans_rdm3`'s between ⟨c\| and
F\|c⟩: `trans_rdm3_adjoint` of dm4f's bar gives a bra bar b and a ket bar
k, and ȳ += b + F k, f̄_wx += k·E_wx c, symmetrized. dm2f and dm3f are
contractions of dm2 and dm3 with f_tu: each bar goes onto that RDM's times
f_wx, and onto f̄_wx contracted with the RDM.
**`trans_rdm3_adjoint` takes a dm3 bar alone and overwrites its outputs**:
dm1's and dm2's bars fold into dm3's by the traces' adjoint first.

### The couplings' adjoint

Each class pair P, R of [`caspt2.md`](caspt2.md), "The couplings", enters
Q as L_P·C^{PR} T_R + L_R·C^{RP} T_P, with C^{RP} the transpose of C^{PR}:
one call of the pair's adjoint with the matrix L_P T_Rᵀ + T_P L_Rᵀ in
place of y_P y_Rᵀ. Its outputs are the rectangular bar F̄_it, F̄_ta or
F̄_ia (½ to each triangle of f̄), and the RDMs' bars at the order of that
page's table. Sij's and Sijr's metrics have a part no RDM enters, so for
Sij–Sijr and Sijr–Sijrs the RDMs' bars against the RDMs give Q less that
part's share. The residuals of "The kept span" are the forward's σ at
V_n in U_P's place. C reads the pair (λ, w y) alone, never the shift's second pair.

### The kept span

U spans S's kept range, and where the cut drops a mode the range turns
with S. A change of basis inside it changes nothing, Ŝ being carried
explicitly. With V_k, σ_k the kept eigenpairs of a class's S, V_n, σ_n the
dropped ones, and

```text
Ū = ∂Q/∂U = Σ_p (A + Δ_t S) U (T_p L_pᵀ + L_p T_pᵀ) + b M_bᵀ
          + Σ_R C^{PR} U_R (T_R L_Pᵀ + L_R T_Pᵀ) + b^s̄ yᵀ
Y = V_n [ (V_nᵀ Ū Uᵀ V_k)_nl / (σ_l − σ_n) ] V_kᵀ
```

summed over the tuples, Y symmetrized is added to S's bar. The metric
pairs give nothing, V_nᵀ S U being 0. The residuals are the **coupled**
ones, C^{PR} the covariant block before U_Pᵀ. The imaginary shift's second
pair is in the first sum, and **the last term is s̄'s own right-hand
sides**: b^s̄ = Σ_{I≠J} W_IJ ⟨Ω^J̃\|H\|Ĩ⟩, a multistate state's.
The ± blocks share S: S_± is c S for Sijr and Srsi, and Srs's and Sij's
commutes with the swap.

The solve keeps S's eigenbasis (`Solved::span`) of a class whose cut
dropped a mode above round-off; no other class pays. The couplings' part
is σ toward P with V_n for U_P, at T and at L: two products and those
pairs' f_it factors, against d rows of a σ before U_Pᵀ. V_nᵀ b^s̄ yᵀ comes
with s̄ (`Seed::dropped`).

A dropped function may be zero as a wavefunction: a class's basis can
outnumber the active determinants it reaches, as Sr's 64 do at
CAS(4,4). It has no residual, its row of V_nᵀ Ū is zero, and Y owes it
nothing. `Reversed::dropped` counts it all the same, so a count above
zero is no sign that Y is owed.

### f̄, z^c and Φ

A state's adjoint returns the blocks' h̄ and Λ (b's integrals: F^I's
blocks and the slabs), ȳ from the RDMs, and f̄ over every orbital. All
that f owes to h, B and γ is Φ's:

```text
Φ = ⟨z, f⟩        z = f̄ + z^c
```

with [`nevpt2_gradient.md`](nevpt2_gradient.md)'s adjoint ("The inactive
multipliers z^c"): h̄ += z, Λ += Λ^Φ, 𝒲 = ∂Φ/∂γ, ȳ_r += w_r (𝒲 + 𝒲ᵀ)_tu
E_tu c_r. `zc::adjoint` takes any symmetric z, so it is unchanged.

**z^c is formed from A with f̄'s share in it, before Φ runs.** In
[`nevpt2_gradient.md`](nevpt2_gradient.md) the division reads the
functional's whole A; here Φ(f̄) is part of the functional, and its share
of A on the inactive pairs needs no Fock build: f turns with a rotation
inside the core or the virtuals, so

```text
A_pq    = A^blocks_pq + 2 (f f̄ − f̄ f)_pq           p, q both in the whole core, or both virtual
z^c_pq  = −A_pq / (2 (ε_p − ε_q))                   zc::multipliers, its degenerate-pair rule as it is
```

A^blocks of the orbital source term over the blocks' h̄ and Λ. f f̄ is the
product over every orbital, f_it f̄_tj among its terms. Then Φ's adjoint
runs **once**, at z. Dividing A^blocks alone leaves the inactive blocks of
A nonzero, and the gate refuses it.

The bar on γ of A's, S's and b's explicit reads is ȳ's through the RDMs;
the bar on γ through f is 𝒲's. Nothing carries both.

## The Lagrangians

### One root

On a one-root CASSCF, [`nevpt2_gradient.md`](nevpt2_gradient.md), "The
single-state Lagrangian", with E2's adjoint in E_corr's place and Φ at
z = f̄ + z^c: b_o = g + pack(A), b_c = Q ȳ with ȳ the sum of the RDMs'
part and Φ's, then the solve, the gate and the pass. At `ipea = 0` E2 is
invariant to an active rotation, so the gate's active block holds.

### One root of a state average

The energy is E_r + E2_r, over the root's **own** Fock f(γ_r), so its
canonical core and virtuals are not the CASSCF's:

- **The frame R_r** (core and virtual blocks, the active one 1)
  diagonalizes f(γ_r)'s. The functional runs at (R_rᵀ h R_r, R_rᵀ B^L R_r);
  R_r is a constant of it, and a core or virtual rotation leaves c as it
  is.
- z^c is formed in that frame, over f(γ_r) and its ε; **Φ is at γ_r alone,
  weight 1**, not w_r, so 𝒲 reaches ȳ_r alone.
- Then h̄, each Λ_L and X are rotated back, R_r h̄ R_rᵀ, and everything
  after is in the CASSCF's frame.
- The mix is one-hot at r; τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s with ȳ_s = 0 for
  s ≠ r. A pair of equal weights takes **ζ_sr = −τ_sr / (E_s − E_r)**, two
  such roots under 1e-8 hartree refused, `Numerical` naming both; an
  unequal pair is a rotation row, b_Θ,sr = τ_sr
  ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The QD functional and its
  Lagrangian").
- **At dynamic weights** the functional reads no weight, so q = 0: u alone,
  the mix one-hot + u.

### The multistate functional

For a symmetric n × n W **over the rotated states** (a state's
W = R_K R_Kᵀ, R_K the eigenvector of H_eff):

```text
E[W]  = tr(W Uᵀ R U) + Σ_IJ W_IJ C_IJ         R_IJ = ⟨I|H|J⟩ over the input roots
C_JJ  = E2_J           C_IJ = ⟨Ĩ|H|Ψ¹_J̃⟩ = y_J · V^(IJ)      V^(IJ) = U_Jᵀ ⟨Ω^J̃ J̃|H|Ĩ⟩
```

R is a function of (h, B, c), never read as diag(E): its off-diagonal part
is zero at the roots, its derivative is not. It leaves out the nuclear
repulsion, the caller's to add to H_eff's diagonal, and at vectors that are
not orthonormal its core energy goes with ⟨I|J⟩. C is not symmetrized, W
being symmetric. V^(IJ) is `trans_rdm3`'s at **bra J̃, ket Ĩ**, over J's bases
and frame; Sijrs has no share for I ≠ J.

**A state's solve** is "The amplitudes' multiplier" at

```text
w = W_JJ         s̄_J = Σ_{I≠J} W_IJ V^(IJ)         M_J λ_J = 2 W_JJ Σ y_J − s̄_J
```

so an unshifted state too takes a λ, and one with W_JJ = 0 as well. The
couplings' own bars, at y_J fixed, go onto J̃'s and Ĩ's CI bars through the
pair's transition dm3 and onto Λ. The rotated states' bars are ỹ̄_I.

### XMS

One Fock f^SA over γ_SA = Σ_r w_r γ_r serves every state's H0 and the
model Fock F_IJ = ⟨I\|F̂\|J⟩, F = U φ Uᵀ. In order:

1. Every state's adjoint, f̄ and the blocks' h̄ and Λ summed; ỹ̄.
2. **The reference block**: V = U W Uᵀ over the input roots, and

   ```text
   Ū = 2 R U W + cᵀ ỹ̄          ȳ = ỹ̄ Uᵀ
   ```

   c and ỹ̄ the CI vectors by columns, c̃ = c U. ȳ leaves out the
   reference block's own CI bar, which the pair terms below carry.
3. **The rotation**: dU = U K, K_IJ = (Uᵀ dF U)_IJ / (φ_J − φ_I), so

   ```text
   F̄     = U [ (Uᵀ Ū) ∘ G ] Uᵀ, symmetrized       G_IJ = 1 / (φ_J − φ_I), G_II = 0
   f̄_tu += Σ_IJ F̄_IJ ½ (γ^(IJ) + γ^(JI))_tu
   ȳ_I  += 2 Σ_J F̄_IJ (Σ_tu f_tu E_tu) c_J
   ```

   F's core part 2 Σ_i ε_i δ_IJ has no share, tr F̄ being 0. A pair of φ the
   energy refuses ([`caspt2.md`](caspt2.md), "The multistate forms") is
   refused by the same test. U's column signs are constants.
4. **One z^c and one Φ**, over f^SA, at z = f̄ + z^c with step 3's f̄_tu in
   it, 𝒲 onto every ȳ_r at w_r.

**The Lagrangian** is the uniform QD-NEVPT2's
([`nevpt2_gradient.md`](nevpt2_gradient.md), "The uniform perturber
space") at V in W's place: the CAS part tr(V R) at the mix ρ = diag V,
ω = tr V = tr W, and **every pair takes ζ_sr = 2 V_rs**, its orbital
gradient and Hellmann–Feynman term. The whole functional's derivative
along a pair's rotation is

```text
τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s + 2 V_rs (E_s − E_r)
```

- **At equal weights τ_sr = 0 for every W**, a coupling's too, whether
  XMS, XDW or RMS: turning the input roots at fixed orbitals turns U with
  them and leaves the rotated states, H_eff over them and so E[W] where
  they were. No pair takes a further multiplier, nothing divides by a
  CASSCF gap, and two roots under 1e-8 hartree are not refused. max \|τ\|,
  of the largest \|ȳ\| element, is reported, at most the CASSCF's
  `conv_tol_grad`. This is where the functional differs from the uniform
  QD-NEVPT2's coupling, whose H_eff is over the input roots themselves.
- **At unequal weights**, fixed or dynamic, the rotation moves γ_SA:
  b_Θ,sr = τ_sr.

A W whose trace is neither 1 nor 0, not symmetric to 1e-12 or not finite
is `InvalidConfig`. **The check that a trace-1 W is a state's is made on
W, never on V**, which XDW's below is not idempotent in. A state
within 1e-8 of another is refused, `Numerical`.

### Dynamic weights

[`nevpt2_gradient.md`](nevpt2_gradient.md), "Dynamic weights", as it
stands, but for the explicit derivative. Every reader of γ_SA here reads
it through f^SA, whose whole bar is z, so

```text
p_r = ∂(E[W] + Φ)/∂w_r = ⟨𝒲, γ_r⟩           𝒲 at z = f̄ + z^c
```

**There is no γ̄_SA beside it**: the bar on γ_SA from f̄ alone is 𝒲 at
z = f̄, already in 𝒲, and adding it counts it twice. q = W′ᵀ p, u by
`solve_transposed`, the mix diag V + q + u.

### XDW and RMS

Each rotated state I has its own density D_I = Σ_J ω_IJ γ_J̃, Fock f_I,
frame R_I and E0 = ⟨Ĩ\|F̂_I\|Ĩ⟩. R_I is a constant of the functional, as
R_r is; U, and so the model Fock, stays f^SA's. RMS is ω = 1 with nothing
flowing to ω. The order has no cycle:

1. **Each state I in its frame**: its solve's adjoint at w = W_II and s̄_I,
   the couplings of **ket I** among it, giving h̄_I, Λ_I, f̄_I. The bars on
   the bras J̃ go to ỹ̄_J.
2. **Its own z^c_I**, from A_I of (h̄_I, Λ_I) plus 2 (f_I f̄_I − f̄_I f_I),
   over f_I's ε.
3. **Its own Φ_I** at z_I = f̄_I + z^c_I over D_I: `zc::adjoint` over the
   rotated vectors at the weights ω_I·, giving ỹ̄_J += ω_IJ (𝒲_I + 𝒲_Iᵀ)
   E c̃_J, and ω̄_IJ = ⟨𝒲_I, γ_J̃⟩. h̄_I and Λ_I are then rotated back and
   summed.
4. **ω's adjoint**, `xdw::weights_adjoint`, with d_IJ = H_ĨĨ − H_J̃J̃:

   ```text
   q_IJ = ω_IJ (ω̄_IJ − Σ_K ω_IK ω̄_IK)
   H̄_I  = −2 ζ Σ_J d_IJ q_IJ + 2 ζ Σ_J d_JI q_JI           Σ_I H̄_I = 0
   ```

5. **H_ĨĨ is the reference block's diagonal**, so H̄ joins W there and
   nowhere else: V = U (W + diag H̄) Uᵀ, Ū = 2 R U (W + diag H̄) + cᵀ ỹ̄.
   tr V stays tr W.
6. **The rotation** as XMS's step 3, whose f̄_tu is over f^SA.
7. **Φ^SA** at z = f̄_tu alone, over γ_SA at w. It needs no z^c: f^SA's
   inactive blocks define nothing here, and the active seed has no share of
   A's inactive blocks. Its 𝒲 alone gives p_r = ⟨𝒲^SA, γ_r⟩.

One right-hand side, one solve and one gate take the sum. There are n
sets of z^c, each held to the degenerate-pair rule by itself.

## The coupling

With R H_eff's eigenvectors over the rotated states and Ψ⁰_P =
Σ_M \|M⟩ (U R)_MP, [`nevpt2_gradient.md`](nevpt2_gradient.md)'s definition
("The coupling"), the average of the two mixed overlaps, gives

```text
d_PQ   = h_PQ / (E_Q − E_P) + d^CAS + d^XMS + d^PT2
h_PQ   = R_Pᵀ (∇H_eff) R_Q = E[W^PQ]'s derivative       W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ)
T̃      = ½ (R_P R_Qᵀ − R_Q R_Pᵀ)      over the rotated states
T      = U T̃ Uᵀ                        over the input roots
d^CAS  = Σ_MN T_MN ⟨M|∇N⟩
d^XMS  = Σ_IJ T̃_IJ (Uᵀ ∇U)_IJ
d^PT2  = Σ_xy D^PT2_xy ⟨φ_x|∇φ_y⟩      D^PT2_xy = Σ_MN T̃_MN ⟨Ψ¹_M̃|E_xy|Ñ⟩
```

Bra P, ket Q: d_PQ = −d_QP, h_PQ = h_QP, up to the states' signs.

- **h_PQ** is the multistate Lagrangian at W^PQ, trace 0, the core off.
  At equal weights its pairs take 2 V_rs alone. Its Z-vector is held to
  `response_tolerance` times the H_eff gap clamped to [1e-2, 1] hartree.
  P or Q within 1e-8 hartree of another state is refused, `Numerical`
  naming both; two close CASSCF roots are not, no term dividing by their gap.
- **d^CAS** is `fb_mcscf::nac`'s combination at T, its CSF term in it.
- **d^XMS** is linear in dF: Σ T̃_IJ K_IJ = ⟨F̄, dF⟩ at

  ```text
  F̄ = U (T̃ ∘ G) Uᵀ          symmetric, T̃ and G both antisymmetric
  ```

  so it is XMS's step 3 at this F̄, with no Ū, then Φ^SA at that f̄_tu
  (no z^c, as in XDW's step 7), then rows of its own: b_o = pack(A),
  b_c,r = Q ȳ_r, and per pair τ_sr = c_sᵀ ȳ_r − c_rᵀ ȳ_s, with **no
  reference-block term**: ζ_sr = −τ_sr / (E_s − E_r) at equal weights, a
  rotation row otherwise. It reads f^SA for XMS, XDW and RMS alike. Its
  extra MO adjoint is Φ^SA's. It has no CSF part.
- **d^CAS and d^XMS cancel each other's CASSCF gap.** At equal weights
  τ_sr = −2 T_sr for d^XMS, so its ζ_sr = 2 T_sr / (E_s − E_r) and d^CAS's
  pair term 2 T_rs / (E_s − E_r) sum to zero: the sum is of the rotated
  states' overlaps, which no rotation of the roots moves. Each alone
  diverges at a CASSCF intersection, and so does the sum at unequal
  weights, where the rotation moves γ_SA. So two roots within 1e-8 that T
  couples are refused, `Numerical` naming them, wherever a term divides by
  their gap: with `pieces`, and at unequal weights. **Without `pieces` at
  equal weights they are taken**: the fold leaves both pair terms out, its
  combination at T = 0 with γ^T = Σ T_MN γ^MN added to D^X's active block,
  which is d^CAS's CSF part.
- **d^PT2** is the combination at T = 0 with D^X = D^PT2, nonzero on
  (t, i) from Si, (a, t) from Sr and (a, i) from Sir alone. **For XDW and
  RMS each bra's Ψ¹_M̃ is in its frame R_M**: its block's core and virtual
  indices are rotated back by R_M before the sum over M.
- **The fold**: without `pieces`, one solve and one pass. d^XMS's f̄_tu and
  ȳ join h_PQ's at E_Q − E_P before its z^c and Φ, for XDW and RMS, whose
  z^c_I read no f^SA, before Φ^SA alone; the combination's
  right-hand side, d^CAS's at unequal pairs and d^PT2's, joins the solve and
  its P ζ's pair matrix, at the same factor. It runs without the gate, to
  the tighter of h_PQ's tolerance and the combination's. With `pieces`, four
  of each.
- **The options** are NEVPT2's table, d^XMS beside d^CAS in every row; csf
  is d^CAS's CSF part and d^PT2's basis motion.

**At dynamic weights** h_PQ takes q and u. **d^XMS takes q and u too**: F
reads f^SA(w) explicitly, p_r = ⟨𝒲^XMS, γ_r⟩. d^CAS and d^PT2 take u
alone. The fold's one transposed solve carries every u.

**What checks it.** h_PQ and Uᵀ∇U have references by differences, D^PT2
one from the determinant oracle, d^CAS is the CASSCF's own. No
brute-force reference of the total is generated.

## Frozen core

The functional's split is by reader, as NEVPT2's
([`nevpt2_gradient.md`](nevpt2_gradient.md), "Frozen core"): F^I, f and
E0 over the whole core, the classes, the slabs and f_it, f_ia over the
correlated one. f̄'s frozen rows and columns are zero, and the products
f f̄ and f̄ f run over the whole core all the same. The core is
canonicalized whole and then frozen, so z^c covers the frozen–correlated
pairs, where A is nonzero.

## Open shells

Every equation is over spin-summed RDMs and spin-free operators at the
reference's (N_α, N_β) string sets, so none changes
([`nevpt2_gradient.md`](nevpt2_gradient.md), "Open shells"), and
`[gradient]` takes an open shell, one root and a multistate state alike, and
`[nac]` two states.

## Steps

```text
gradient:  scf ─ … ─ casscf ─ caspt2_response ─ df_gradient ─ densities ─ one_electron_gradient ─ gradient
coupling:  scf ─ … ─ casscf ─ caspt2_response ─ df_gradient ─ nac
```

`fb_steps::Caspt2ResponseStep` is an intermediate, asked for by the
CASSCF's `df_gradient` beside `[caspt2]`. **No `caspt2` energy step is
planned beside it**: the adjoint's forward pass is the energy. It builds
its point by `nevpt2_response`'s prelude, B and Λ whole on gpu0. Its
`Output` gives what `nevpt2_response`'s gives (Z, z, Θ, ζ's pair matrix,
the mix, the extra MO adjoint), one `PassAdjoint` a functional, so
`df_gradient` takes it unchanged. A
multistate run solves the forward once, then each state's W in the list's
order on the same tenants, `df_gradient` taking every state's adjoint in
one pass. A coupling follows the states over that forward: h_PQ, or the
fold in its place, and with `[nac] pieces` d^XMS, each with its extra MO
adjoint, then d^CAS and d^PT2 in gpu0's combination buffers, as
`nevpt2_response`'s. `df_gradient` takes them in that order, and
`Nac<Caspt2>` (`steps/src/steps/caspt2/nac.rs`) sums them.

Built is the gradient of a `[casscf]`'s root, the only one or one of an
average at equal, fixed or dynamic weights, of one XMS, XDW or RMS state
at any of them, and of several at fixed ones, and the coupling of two such
states at any. At dynamic weights the step solves every root's Z-vector first, as
`nevpt2_response` does.
`[caspt2_response] load` needs `[casscf] load` from the same run: the
multipliers are in that CASSCF's CI phases and orbitals.

## Config

| Key | Meaning |
|---|---|
| `[gradient] root` | With `multistate = "none"`, the CASSCF root; else the state K, H_eff's eigenvalues ascending; 0 by default |
| `[gradient] roots` | Several multistate states, at fixed weights |
| `[nac] states = [P, Q]` | Two multistate states; `pieces`, `mult_ediff`, `use_etfs` as NEVPT2's |
| `[casscf] response_tolerance` | The Z-vector's |
| `[caspt2_response] write`, `symmetry_gate` | As `[nevpt2_response]`'s |

**Refused when the config is read**, `InvalidConfig` naming the keys, of
`[gradient]` and `[nac]` beside `[caspt2]`: `ipea` other than 0; a
`[casci]`, a `[rasscf]` or a `[rasci]`; `frozen_core` beside `[nac]`;
`[nac]` with `multistate = "none"`; `states` missing, equal or past the
last; `roots` with `"none"` or at dynamic weights; `[hessian]` and
`[cubic]` beside `[caspt2]` whatever else is asked.

`caspt2_response.json` holds the diagnostics and names the arrays, and over
an average `root` or `state`, the mix, ζ's pair matrix and Θ; of several
states, `states` and each field a list;
`gradient.json` gains `e_casscf`, `e2`, the frozen core, the shifts,
`max_zc`, `min_inactive_gap`, `asymmetry` and `dropped`; of a root of an average
`max_zeta` and `root_gap`; of a multistate state `multistate`, `state`,
`eigenvalues`, `tau`, `heff_gap` and, for XDW and RMS, `omega` by rows,
with XDW's `zeta`, as `caspt2_response.json` does, whose z^c is then a
rotated state each, in its frame; at dynamic weights
`dynamic_weights_beta`, `weights`, `mix` and the solves' residuals.

Of a coupling `caspt2_response.json` holds `coupling`, the pair, R, U, the
gaps and each solve's residual, products and tolerance; `nac.json` the
pair, the form, the shifts, the options, H_eff's eigenvalues, R and U, for
XDW and RMS `omega` with XDW's `zeta`, the gaps, `max_zeta`, the residuals and products, with `pieces` h_PQ,
d^CAS, d^XMS, d^PT2 and csf apart, and at dynamic weights
`dynamic_weights_beta`, `weights` and each functional's `mix`, in that
order: diag V + q + u, or u alone; the fold's is the first, the rest zeros.

## What it holds

Beside [`caspt2.md`](caspt2.md)'s ("Where it runs and what it holds") and
the CASSCF gradient's, on gpu0: a state's λ, m, and the solver's vectors
again in the energy's place; dm3's and dm4f's bars, n_act⁶ each, one
state's at a time; on the host, S's
eigenbasis of a class with a dropped mode; B and Λ whole, n_aux n_mo² each;
f̄, z and h̄, n_mo²; ȳ and ỹ̄, n_roots n_det. A multistate run holds every
state's amplitudes, as its H_eff does. Every tenant is sized from the
counts, a walk's scratch once at its largest.

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

| What | Against | Bar | Why |
|---|---|---|---|
| dm4f's, the classes' and the couplings' adjoints at fixed amplitudes | the five-point difference of the bilinear form | 1e-10 relative | polynomial of degree at most 4: the stencil is exact |
| λ's stationarity | the difference along an amplitude direction | 1e-10 relative | quadratic |
| A state's whole adjoint, shifted, frozen, a mode dropped; E[W]'s | the difference of the forward | 1e-7 relative | its truncation; residuals 1e-12 in the test |
| U's adjoint; ω's | the difference | 1e-7; 1e-8 relative | not polynomial |
| The gate's six blocks | zero | 1e-8 | the solves' residuals |
| max \|τ\| at equal weights | zero | `conv_tol_grad` of the largest \|ȳ\| element | the CASSCF's convergence |
| A Lagrangian's stationarity | a generated reference along seeded directions | 1e-7 of the source; along the own CI direction of a root whose thin mode misses it, d ε / σ_k of it if larger | the difference's; ȳ_r's conditioning, below |
| The gradient, every component | the difference of this tree's energy | max(1e-6 hartree/bohr, twice the reference's error bar) | energies converged to 1e-10 over 2.5e-3 bohr, and the solves |
| Its sum over atoms | zero | 1e-8 | translation |
| h_PQ and d^XMS | the difference of H_eff and U | max(1e-6, twice the error bar), up to the states' signs | as the gradient |
| D^PT2 | the determinant oracle | 1e-8 | the residual through y |
| The fold | the pieces' sum | 1e-8 | the solves' tolerances |
| d_PQ + d_QP | zero | 1e-10 of its norm | one algorithm |

A mode kept at σ_k near 1e-8 of its metric's largest eigenvalue does not
move the gate past its bar: the forms read Srs and Sij through both U and
U_±, which agree to rounding and not to ε / σ_k because K_± is refined
([`caspt2.md`](caspt2.md), "The classes";
[`measured/caspt2_gradient.md`](measured/caspt2_gradient.md)). What is left
is the kept span's conditioning, as PC's ([`nevpt2_gradient.md`](nevpt2_gradient.md),
"The bars"): the d × d eigensolve gives 1 / σ_k, and so ȳ_r, to d ε / σ_k
relatively, which no tolerance tightens. It is an upper bound: it takes
1e-7's place along a direction only where 1e-7 does not hold for a measured
reason. The water cation's doublets are far from it: Sir keeps a mode at
2e-10 of its largest, a bound of 3.5e-5, and two solves there agree to
1e-8 of the source, so 1e-7 holds.

## Out of scope

IPEA's gradient; a `[casci]`, `[rasscf]` or `[rasci]` reference's;
`frozen_core` in the coupling; the CASPT2 Hessian and cubic; streamed
amplitudes; more than one GPU for the adjoint.
