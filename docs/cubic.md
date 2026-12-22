# Rust rebuild: the DF-RHF cubic force constants

This page is the design of record for `[scf]` with `[cubic]`: the third
nuclear derivative `E^xyz` of the closed-shell density-fitted RHF energy,
`(3 n_atom)³` in hartree/bohr³, and the cubic force constants in the
Hessian's normal modes. It is written before the code, as
[`mp2_hessian.md`](mp2_hessian.md) was, and builds on
[`hessian.md`](hessian.md): its symbols (T, M = L Lᵀ, d, c_ij, R^x, g^x,
U^x, B^x, F^(x)) are that page's, and every first-order quantity here is
the Hessian's CPHF's. It fixes the formulation, every first-order quantity
and its normalisation, the steps and what each holds, and the bars, and
names the issue that builds each piece; each piece's own spec is its
rustdoc page. Its derivation is
[`cubic/cubic.tex`](cubic/cubic.tex) ("the notes" below), and the
equations were evaluated literally on a model before any code
("What the equations were checked against"). Each rule it states has a
row in [`rules/scf.md`](rules/scf.md), "The cubic force constants".

## The decisions

| Question | Decision | Why |
|---|---|---|
| The formulation | The 2n + 1 form: the third derivative of the energy along the orbitals' first-order response U^x of the Hessian's CPHF, with no second-order response and no new solve | Wigner's 2n + 1 rule: the orbitals to first order fix the energy to third. The Hessian already solves every U^x |
| The fit | Robust: the fitted coefficients d and c_ij are stationary parameters of the energy, and their first-order responses d^x and c^x_ij enter as U^x does | The energy is then linear in each integral, h, S's connection aside, (mn\|P) and (P\|Q), so each group is integral derivatives at a weight. With the fit relaxed instead, the explicit third and second derivatives carry the fit's cross terms, products such as `R^xy_ij · M⁻¹ R^z_ij`, which need a second-derivative store uncontracted in P for every pair of coordinates, never formed. The two partitions differ by 0.15 on the model, the sums agree |
| How the terms are grouped | By the order of the integral derivative a term contracts: E3 the third derivatives at the gradient's weights, E2 the second at first-order weights, E1 the first at products of two first-order quantities, E0 none ("The equations") | Each group is one kind of pass: E3 the third-derivative kernels once, E2 the Hessian's passes at first-order weights a coordinate at a time, E1 first-derivative walks, E0 BLAS over the MO stacks |
| The orbitals' connection | The symmetric one, `C(δ) = C Σ(δ)^{-1/2} exp(−κ(δ))`, Σ the MO overlap and κ antisymmetric with vir-occ blocks alone | It is the Hessian's: U^x's occ-occ block `−½ S^x` is that connection's first order. S^xyz and S^xy then enter only through W and W^z |
| The CPHF's tolerance | The cubic's steps request a ceiling of 1e-10 of `hessian_response`, which lowers `[scf.response] tolerance`'s default to it, a set value kept; no `[cubic]` key for it | The 2n + 1 cubic is first order in the CPHF's residual ("The CPHF's residual"); 1e-6 leaves 1e-5 on an element. This is the DF-MP2 Hessian's precedent ([`mp2_hessian.md`](mp2_hessian.md), "The decisions"), a reader's request folded by the planner ([`step.md`](step.md), "Demands and requests") |
| Which blocks of the first-order matrices are read | U^x's vir-occ block, S^x whole, F^[x] = F^(x) + G(D^x) on its occupied columns (vir-occ and occ-occ) | The equations read no other block: F^[x]'s vir-vir block is never contracted, which `hessian_response` keeps anyway where the cubic's steps request its first-order stacks (#2797, #2919), the cubic's reads its occupied columns |
| Translational invariance | Used wherever it removes work in the host integrals; the three-centre kernel's form is the probe's (#2795) | As the gradient's and the Hessian's ("Translational invariance") |
| The reference | A Richardson central difference of the analytic DF-RHF Hessian, generated and committed with its generator (`tools/emit/rhf_cubic_reference.py`, #2796), loaded by the device test, never recomputed | The policy of the derivative tests; PySCF has no analytic cubic, and the analytic Hessian is held to PySCF's at 1e-7 ([`hessian.md`](hessian.md), "The bars") |

## The cubic

### The equations

Coordinates x, y, z each name one Cartesian component of one nucleus,
`x = 3 A + k`. The tensor is `(3 n_atom)³` in hartree/bohr³, element
`(x, y, z)` at `(x * 3 n_atom + y) * 3 n_atom + z`, symmetric under every
permutation of its indices. Everything below is in the MO basis of the
converged canonical orbitals C (`n_mo` columns, the occupied first): an
integral derivative `h^xy` is `Cᵀ (∂²h/∂x∂y) C`, likewise S and each aux
column of T, and M is the metric's. P is the projector on the occupied
columns, `⟨A, B⟩ = Σ_pq A_pq B_pq`, `{A, B} = A B + B A`, ε the orbital
energies, i, j occupied, a, b virtual, p, q any.

**The energy as a stationary function** (notes, section lagrangian). With
`D = 2 X P Xᵀ` and `c̃_P` the `n_mo²` embedding of `(c_P)_ij` in the
occupied block,

```text
L(X, d, c) = 2⟨h, X P Xᵀ⟩ + Σ_P d_P ⟨T_P, 2 X P Xᵀ⟩ − ½ dᵀ M d
             − 2 Σ_P ⟨T_P, X c̃_P Xᵀ⟩ + Σ_ij c_ijᵀ M c_ij + V_nn
```

is the DF-RHF energy at its stationary point in d and c, `d = M⁻¹ u`,
`c_ij = M⁻¹ T_ij`, and at the SCF's orbitals in X. Along a displacement δ
the orbitals are `X(δ) = Σ(δ)^{-1/2} exp(−κ(δ))`, `Σ = Cᵀ S(δ) C`. The
2n + 1 rule (notes, section rule) is that

```text
E^xyz = ∂³/∂x∂y∂z  L(I(δ), X(δ), d + Σ_x d^x δ_x, c + Σ_x c^x δ_x)
        with κ(δ) = Σ_x κ^x δ_x
```

exactly: κ, d and c taken to first order, their second-order parts
dropped. Every derivative of an integral I, every first-order quantity
and the product rule give the four groups below.

#### The first-order quantities

For each coordinate x, from the Hessian's CPHF and its stacks:

```text
U^x_ai   the CPHF's solution, M U^x = B^x               (hessian.md)
U^x_ij = −½ S^x_ij,  U^x_ia = −S^x_ia − U^x_ai,  U^x_ab = −½ S^x_ab (never read)
κ^x    = −U^x − ½ S^x                                   antisymmetric, vir-occ blocks only
D^x    = 2 (U^x P + P U^xᵀ)                             = D_U^x − D_S^x
d^x    = M⁻¹ (u^x + u(D^x) − M^x d),                    u(A)_P = ⟨T_P, A⟩, u^x = u^x(D)
c^x_ij = M⁻¹ (T^x_ij + Σ_p (U^x_pi T_pj + U^x_pj T_ip) − M^x c_ij)
F^[x]  = F^(x) + G(D^x)                                  the total first-order Fock matrix
```

`u^x − M^x d = g^x` and `T^x_ij − M^x c_ij = R^x_ij` are the Hessian's
cross terms' quantities, so d^x and c^x are its fit's whole first-order
response: `d^x = M⁻¹ (g^x + u(D^x))` and `c^x_ij = M⁻¹ (R^x_ij +
(U^xᵀ T + Tᵀ U^x)_ij)`. The CPHF reads `F^[x]_ai = ε_i S^x_ai + (ε_i − ε_a)
U^x_ai` at a converged U; at a residual `r^x = B^x − M U^x` its two sides
differ by `−r^x`, which #2797's test holds.

The groups' weights, each the derivative of the gradient's along the
path:

```text
Γ_P     = d_P D − 2 c̃_P                                          the gradient's Γ
W_PQ    = −½ d dᵀ + Σ_ij c_ij c_ijᵀ                                the gradient's metric weight
Γ^z_P   = d^z_P D + d_P D^z − 2 (U^z c̃_P + c̃_P U^zᵀ + c̃^z_P)
W^z_PQ  = −½ (d^z dᵀ + d d^zᵀ) + Σ_ij (c^z_ij c_ijᵀ + c_ij c^zᵀ_ij)
W^z     = B̄^z P + P B̄^zᵀ,   B̄^z_pi = F^[z]_pi + (ε_p + ε_i) U^z_pi − ε_i S^z_pi
D_2^xy  = 2 (U^x P U^yᵀ + U^y P U^xᵀ)
Γ_2^xy_P = d_P D_2^xy + d^x_P D^y + d^y_P D^x
           − 2 (U^x c̃_P U^yᵀ + U^y c̃_P U^xᵀ + U^x c̃^y_P + c̃^y_P U^xᵀ + U^y c̃^x_P + c̃^x_P U^yᵀ)
W_2^xy_PQ = −½ (d^x d^yᵀ + d^y d^xᵀ) + Σ_ij (c^x_ij c^yᵀ_ij + c^y_ij c^xᵀ_ij)
```

W^z is the weight S's second derivative takes: every term the
connection's `−½ S^xy` meets, gathered (notes, section weights). It is
not the derivative of W.

#### The four groups

Each sum `Σ_(xy|z)` is over the three ways to split `(x, y, z)` into a
pair and a single, so each group is symmetric by construction:

```text
E3 = ⟨D, h^xyz⟩ − ⟨2 P ε P, S^xyz⟩ + Σ_P ⟨Γ_P, T_P^xyz⟩ + ⟨W_PQ, M^xyz⟩ + V_nn^xyz

E2 = Σ_(xy|z) [ ⟨D^z, h^xy⟩ − ⟨W^z, S^xy⟩ + Σ_P ⟨Γ^z_P, T_P^xy⟩ + ⟨W^z_PQ, M^xy⟩ ]

E1 = Σ_(xy|z) [ ⟨D_2^xy, h^z⟩ + Σ_P ⟨Γ_2^xy_P, T_P^z⟩ + ⟨W_2^xy_PQ, M^z⟩ ]

E0 = Σ_(yz|x) [ Σ_P d^x_P ⟨T_P, D_2^yz⟩ − 2 Σ_P ⟨T_P, U^y c̃^x_P U^zᵀ + U^z c̃^x_P U^yᵀ⟩ ]
   + Σ_(xy|z) 4 ⟨(F^[z] + ε U^z) P, Q^xy⟩
   + 4 Σ_i ε_i X̃^xyz_ii

Q^xy   = ⅜ {S^x, S^y} + ½ (S^x κ^y + S^y κ^x) + ½ {κ^x, κ^y}
X̃^xyz = −5/16 Σ_perm S^x S^y S^z − 1/6 Σ_perm κ^x κ^y κ^z
         − ⅜ Σ_(xy|z) {S^x, S^y} κ^z − ¼ Σ_(xy|z) S^z {κ^x, κ^y}
E^xyz  = E3 + E2 + E1 + E0
```

h stands for T + V, the kinetic and nuclear-attraction integrals, `(ε U^z)_pi
= ε_p U^z_pi`, and `Σ_perm` is over the six orderings. In the AO basis E3
is `Σ D d³(T + V) − Σ W d³S + Σ Γ d³(mn|P) + Σ W_PQ d³(P|Q) + d³V_nn`
with the gradient's D, W, Γ and W_PQ ([`gradient.md`](gradient.md), "The
equations"): nothing new is formed for it. E2 is the Hessian's explicit
part at first-order weights: `Σ D^z d²(T + V) − Σ W^z d²S` from the
one-electron store, `Σ Γ^z d²(mn|P)` the explicit pass at a first-order
store, `Σ W^z_PQ d²(P|Q)` the metric's. E1 is first-derivative integrals
at weights built from two first-order quantities, and E0 has no
derivative integral but those the stacks F^[z] and S^z already hold.

What the terms mean, from the product rule (notes, section groups):
`Σ_(xy|z) 4 ⟨(F^[z] + ε U^z) P, X^xy⟩` is every term in which the orbitals
take two derivatives at once, `X^xy = −½ S^xy + Q^xy`; its `−½ S^xy` part is
E2's W^z term, the rest E0's Q term. `4 Σ_i ε_i X^xyz_ii` is the orbitals
taking all three, its `−½ S^xyz` part E3's W term and its S^xy parts
folded into W^z. No second-order κ, d or c appears anywhere.

### Translational invariance

Used wherever it removes work, as the gradient and the Hessian use it,
and the full Cartesian tensor is assembled from the blocks it leaves:

- **S and T's third derivatives** take only the bra's, 10 a shell pair;
  every other block of the pair's two atoms is ± that (#2792).
- **V's** take the 56 derivatives by the two basis centres; each by the
  nucleus C's own position is minus their sum (#2793).
- **The metric's** take only P's centre's, 10 a pair, Q's by the
  invariance (#2794).
- **V_nn's** is closed-form (#2792).
- **The three-centre kernel** `ssd3eri3` takes the two-centre form at
  every class (#2803, "The kernels"): the 56 third derivatives over the
  bra's two centres, the aux centre's 109 formed in the scatter by
  `d/dC = −(d/dA + d/dB)`, which the probe measured at 0.52× the
  165-component form's time at `⟨3,3,4⟩` (#2795).

Where a centre is inferred, the sum over the atoms on each index is zero
by construction and checks nothing; the checks left are the permutation
symmetry and the difference of the Hessian ("The bars"). The response
groups' sum rule is a check: its residual is the CPHF residuals' sum
through E2, E1 and E0, which `cubic.json` reports.

### The CPHF's residual

The 2n + 1 cubic has no stationary form. A CPHF stopped at a residual
`r^x = B^x − M U^x` leaves `U^x = U*^x + e^x`, `M e^x = −r^x`, and the
cubic moves at first order (notes, section residual):

```text
δE^xyz = 4 Σ_(yz|x) r^x · U*^yz_vo  + O(r²)
|δE^xyz| ≤ 12 τ max ‖U^yz_vo‖ ≈ 12 τ max ‖B^yz‖ / λ_min(M)
```

U^yz the second-order response the form never solves, B^yz its
right-hand side, a second derivative of the Fock matrix of the Hessian's
own scale. The Hessian's response term is second order in r because it is
the 2n form; the cubic is the 2n + 1, and Wigner's rule makes only the
even orders stationary. A correction by the residual would need `M⁻¹ r^x`,
which is the CPHF solved further: so the tolerance is tightened instead.

On the model the coefficient is measured: a residual of norm τ on every
column moves the cubic by 1.5 τ, 1.3 τ and 1.0 τ at τ = 1e-4, 1e-6 and
1e-8, against `max|E| = 1.9` and `λ_min = 1.2`. A molecule's `λ_min` is
nearer 0.1 hartree and its `‖B^yz‖` a few hartree/bohr², so the bound is
about `600 τ`: 6e-4 at the Hessian's default 1e-6, against bars of
1e-7 on elements of order one. At 1e-10 it is 6e-8, under them. Hence
"The decisions"' default, at the price of the sweeps four more decades
take at the solver's linear rate.

### The passes

The groups by where they run. Every `(3 n_atom)³` term is a host
accumulator, 12 MB at gly5's 38 atoms; a device accumulator is each
pass's own, summed on the host in GPU order.

**On the host, on rayon**, in `fb-integrals-host` and `one_electron_cubic`,
bitwise on any thread count:

- E3's one-electron part, `Σ D d³(T + V) − Σ W d³S`, and V_nn's, by the
  host functions of #2792 and #2793.
- E3's metric part `Σ W_PQ d³(P|Q)` (#2794), in `df_cubic`'s host pool.
- E2's one-electron part: `hessian_shell`'s second-derivative store
  contracted with `C D^z Cᵀ` and `C W^z Cᵀ` for a run of z a walk over
  the store (#2801), slice z of the accumulator, the run's weights
  within `[hessian_shell] one_electron_bytes` (256 MiB unset); then each term
  summed over the three splits in place, so the step's E2 terms are the
  group's, symmetric. Where the plan holds no store, its runs are built
  and contracted a run of atoms at a time, as `one_electron_hessian`
  does.
- E2's metric part `Σ W^z_PQ d²(P|Q)`, a run of weights a walk over the aux
  pairs (#2794).

**On the GPUs**, in `fb-integrals` ("The manager's calls"):

1. **E3's three-centre part**, `EriManager::cubic`: the gradient pass's
   second pass at `ssd3eri3`, at the gradient's fitted pairs, as the
   Hessian's explicit pass is at `ssd2eri3` (#2802).
2. **E2's three-centre part**, a run of coordinates z a call (#2799).
   `Γ^z` is a sum of factored terms the Hessian's explicit pass already
   takes: the store c with factors `(C U^z_o, C_o)` and `(C_o, C U^z_o)`,
   the store c^z with `(C_o, C_o)`, and the Coulomb pairs `(d^z, D)` and
   `(d, D^z)`. Without the cross terms, up to six coordinates' Γ^z share
   an explicit pass, the densities of one launch of `ssd2eri3`'s
   several-density form, which forms the second-derivative integrals once
   for all of them and fills each slice z (#2840); with them, one
   `ssd2eri3` pass a coordinate fills slice z. The store
   c^z needs R^z_ij, taken from `transform_derivative`'s `B^[z]` between
   C_o and C_o a run of atoms at a time (the cross terms' walk consumes its
   own r inside it), and `Uᵀ T + Tᵀ U` at zeroth order, a transform of B
   at the left factor `C U^z_o`.
3. **E1's fit terms**, a pair (c, y) of first orders at a time (#2804,
   #2824): for every x,
   `A_J[c][x][y] = Σ_P d^y_P (T^x_P, D^c) − ½ d^yᵀ M^x d^c` and
   `A_K[c][x][y] = −2 Σ_ij c^y_ij · (T^x[C U^c_o, C_o]_ij − ½ M^x c^c_ij)`,
   slice c `A[c][x][y] + A[c][y][x]`, then summed over the splits. The
   three-centre part is the gradient's second pass at the stores
   `d^y ⊗ δ_ij` (s = 2) and `c^y` (s = −2) between `C U^c_o` and C_o,
   taken by `EriManager::three_center_walk` for every c of a run against
   every y of another at once (#2839): each aux atom's `ssxeri3` block
   once a call, contracted by gemms with R and each left factor on one
   side and the stores on the other, over every pair of runs; the halved
   metric part is `M¹_k d^y` and
   `M¹_k c^y` summed over each atom's aux rows, exchange's by gemms on
   gpu0. The Hessian's cross terms differentiated at fixed
   integrals are not these: their paired side carries only the integrals'
   part of the fit, and pairing the full first-order fits with the metric
   whole counts each `⟨W_2^{ab}, M^c⟩` twice; `test_cubic_formula.py`
   holds all three on the model.
4. **E1's derivative J/K terms at first-order factors** (#2800, in
   `cubic_response`): `⟨D_2^xy, J_d^(z)⟩` with `J_d^(z) = Σ_P d_P T^z_P`, and
   `(C U^x_o | T^z | C U^y_o) · c`, a walk over the derivative integrals
   for a block of first-order left factors `C U^y_o`, each half-transform
   contracted with every other left factor and the store before the next
   block. The one-electron `⟨D_2^xy, h^z⟩` from `hessian_shell`'s h^x as
   MO matrices.
5. **E0**, BLAS on gpu0 over the MO stacks (#2805): the Q and X̃ terms
   from U^x, S^x and F^[x]'s occupied columns; `u(D_2^yz) · d^x` and
   `(C U^y_o | T | C U^z_o) · c^x`, zeroth-order B half-transformed by a
   block of first-order left factors. No `n_mo²` object is held for every
   pair (y, z) at once.

The cost leads with items 2 and 4: `3 n_atom` coordinates' explicit
passes at `ssd2eri3`, six coordinates a launch (#2840), and E1's exchange,
about `(3 n_atom)² n_aux n_ao² n_occ` multiply-adds, which is O(N⁶) where
the Hessian's is O(N⁵). Item 3, which led them before, forms its
derivative integrals once a call (#2839). Item 4 is not tuned here
("Open").

### The manager's calls

The calls #2799, #2800 and #2802 add to `EriManager`, each a walk the
Hessian's calls already make, dealt across the GPUs as theirs are, so no
sum depends on the device count:

- `EriManager::cubic` (#2802): the explicit pass at `ssd3eri3`, taking what
  `EriManager::hessian`'s explicit pass takes, a store with its factors and
  scale and Coulomb pairs, its `(3 n_atom)³` term left in `CubicInto`,
  fused or Coulomb's and exchange's apart (`CubicInto::exchange`);
  `CubicInto::hessian` runs `ssd2eri3` at the same Γ beside it. Its
  batches are the explicit pass's, so `three_center_least` and
  `three_center_fits` at the same store and pairs are its least and the
  plan's question; its records, fitted vectors and accumulators are in a
  `ResidentScratch` of `EriManager::cubic_scratch`'s bytes. The cubic arm
  of `EriManager::derivatives_reach` is `EriManager::cubic_reach`,
  `Unsupported` for an orbital shell past g or an aux shell past l = 8
  (#2803), which the call asks first.
- `EriManager::cubic_first_order` (#2799), the first-order explicit pass
  and cross terms over a run of coordinates: the derivative along z, at
  fixed integrals, of `EriManager::hessian`'s terms at the stores of
  `C + δ C^z`, `C^z = C U^z_o` the caller's from the kept U^x. The run's
  `B^[z]` by one `transform_derivative` between C and C; for each z,
  `(C | B | C^z)` by `transform`, `c^z = c^z_U + c^z_Uᵀ + c^z_R` (the
  orbitals' part `M⁻¹ (C|·P|C^z)` and the integrals' `M⁻¹ (T^z − M^z c)`)
  and `d^z = 2 Σ_i c^z_ii` on gpu0, then one `hessian` call: the explicit
  pass over `[2 c | c^z]` between C and `[C^z | C]` at the pairs
  `(d^z, D)`, `(d, D^z)`, which is Γ^z, and the cross terms of `[c | c]`
  against the partner `[2 c^z_U | c^z_R]` between C and `[2 C^z | 0]`
  with `(d^z, D^z)`, doubled, into slice z: the derivative of the
  Hessian's cross terms at fixed integrals, which is not E1's fit terms
  (item 3). The run's `c^z` and `d^z` come back to the caller, whose
  metric weight W^z and E1's fit terms read them. Without the cross terms
  (`df_cubic`'s call) no `hessian` call is made a coordinate: each
  coordinate's store, right factor and `D^z` fill a slot of the caller's
  work, and once `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES` (six) slots are
  full or the run ends one explicit pass takes their Γ^z as the densities
  of `ssd2eri3_d6`, each with its own store, right factor and pairs,
  Coulomb's and exchange's terms apart as asked (#2840). Every pass is the
  Hessian's or a transform's. `EriManager::cubic_first_order_least` and `_fits` answer
  the plan's question at a run of one coordinate, and
  `cubic_first_order_work` sizes the caller's buffers for a run's width.
- `EriManager::jk_derivative_first_order` (#2800): `V^z_y = Σ_P T^z_P
  L_y (d_P I − c_P)` at several first-order left factors `L_y = C U^y_o`
  against the right factor C_o, the fit (d and C_o's pairs c) held fixed
  and formed once a call, ssxeri3's blocks X once a walk and each left
  factor adding its own contractions, C_o folded into c first so each
  forms `K_y C_o`, `n_ao × n_occ`, and never `K_y` (#3068);
  `4 ⟨L_x, V^z_y⟩` is item 4's `⟨D_2^xy, J_d^(z)⟩` and
  `(C U^x_o | T^z | C U^y_o) · c` together. Its least and its plan's
  question are `jk_derivative_least` and `jk_derivative_fits` at C_o's
  columns, its run of one atom at one left factor within the derivative
  J/K's at one block.
- `EriManager::lambda_stack` (#3025): `Λ^x = Σ_Q (B_Q F_x) G_Q` for every
  factor `F_x` of a stack against one host slab G, `EriManager::lambda`'s
  density with B half-transformed by the whole stack in one pass, a gemm of
  a batch's squares against the stack, then a strided-batched gemm a
  factor against the batch's rows of G; each GPU's Λ summed on the host.
  E0's fit terms take it a block of left factors `L_x` against the run's
  `ṽ^z`, `Λ^xz = Σ_Q B_Q L_x ṽ^z_Q`, so `f(y, x; z) = −4 ⟨L_y, Λ^xz⟩`
  with no left factor's `(L_x | B | C)` made. Its least is
  `lambda_stack_least` at the slab's two blocks and the stack's factors.

### What it holds

Per kind, `n_mo = n_ao`, `n_vir = n_mo − n_occ`:

| What | Size, doubles | Where |
|---|---|---|
| U^x's vir-occ block, S^x, F^[x] | `n_vir n_occ 3 n_atom`, `n_mo² 3 n_atom` each | Host heap, whole, `HessianResponseOutput::first_order`'s `[S^x, F^[x]]`, each `n_mo n_mo × 3 n_atom` (F^[x] in every block, the cubic reading its occupied columns), and U, kept where the cubic's steps request them (`ResponseRequest::first_order`, #2797, #2919); a batch on the device |
| d^x | `n_aux 3 n_atom` | Host heap, whole |
| `cubic_response`'s MO stacks: S^x and κ^x = −U^x − ½ S^x; their occupied columns F̄ = `(F^[x] + ε U^x)_{:,o}`, S_o, κ_o, S̃ and κ̃; the left factors `C U^x_o` and `U^x_o` | `n_mo² 3 n_atom` each; `n_ao n_occ 3 n_atom` each | On gpu0 in the step's scratch: S^x and κ^x a run of coordinates at a time (the run's `3 s n_mo²` each, #2822), the E0 products' middle factors; the occupied-column stacks and the left factors whole, since each middle coordinate's products meet every outer and right coordinate and `jk_derivative_first_order` takes every left factor. The run of `s` atoms is the step's own (#2832), not `hessian_response`'s batch, whose limit does not count it: the widest whose buffers on gpu0 (the run's `v^z`, `n_aux n_occ² 3 s`, the largest at scale, beside a slab of its atoms' `B^[z]`, `3 n_aux n_occ²` an atom; a block of `b` left factors' Λ, `n_ao n_occ 3 s b`; the whole stacks and the fit's constants; the run's `ṽ^z` again on the host, pinned, the stack call's slab) fit beside the least of the calls a run makes within `[eri] mem_per_gpu`, as `df_cubic`'s run is sized, the run widened first at a block of one and a slab of one atom, since a run half-transforms B by every left factor again, then the block, a pass over B a block, then the slab (#2838, #3025); unset, the Hessian's limit raised to a run of one atom at a block of every left factor, one pass over B a run, so the step never refuses a molecule for it and logs a run of one at `warn` |
| c^x | `n_aux n_occ² 3 n_atom`, O(N⁴) | Never whole: formed a coordinate at a time on gpu0 and held on the host in a slab the caller's `mem_budget` makes, which the explicit pass reads its store from while the ERI buffer is in use by that pass; the run's `B^[z]` (`n_aux n_occ²` a coordinate of the run's atoms) in the caller's lease on gpu0, rewritten by the next run ([`memory.md`](memory.md), "Batched only"); for E1's fit terms by pairs (item 3) `df_cubic` holds a pair of runs' c^x, on the host and transposed on gpu0 for the exchange metric's row-dots, and a run's Coulomb stores `d^x ⊗ δ_ij`: run a's from its first-order call, each later run b's formed again by the call with neither pass (`EriManager::cubic_first_order` takes each as asked), `m (m − 1) / 2` runs over m runs, none at one run |
| The four groups' accumulators | `(3 n_atom)³` each | Host heap; E3's kernel's device accumulators on every GPU, Coulomb's and exchange's `2 (3 n_atom)³` beside the Hessian's `2 (3 n_atom)²`, each with its pinned host end, in the caller's step scratch (`EriManager::cubic_scratch`), read back once a pass and summed on the host in GPU order |

The runs' widths come from `[eri] mem_per_gpu`, as the Hessian's batches'
do, the widest run that fits (`DfCubicStep::mem_per_gpu`, the first-order
call's least beside gpu0's buffers of a pair of runs); a buffer that
holds no run of one coordinate is refused when the step is budgeted,
`Unsupported` naming the key and its value. Unset, the key's default is
raised to hold a run of one coordinate, as it is raised to hold the
Hessian's least batches.

The kernels' own per-thread stack is not budgeted: the device margin
holds the binary's largest ([`memory.md`](memory.md), "Caps and
margins"), as it holds the Hessian's. `ssd3eri3`'s largest is
`⟨3,4,7⟩`'s 39,008 B, 4.07 GB over the RTX 3080's 104,448 resident
threads, under the 41,120 B a thread of the 4 GiB floor; its spanning
classes hold up to 45,856 B of static shared memory a block, `⟨4,4,7⟩`'s,
within CUDA's 48 KiB ("The kernels").

### The kernels

| Kernel | What it does | Status |
|---|---|---|
| `ssd3eri3<la, lb, lP>`, `la <= lb <= 4`, `lP <= 8`, 135 classes | `Σ Γ d³(mn\|P)` at a spherical Γ, one cell a warp, into the `(3 n_atom)³` accumulator | Built (#2798, to `(gg\|8)`, the derivative kernels' reach, by #2803): FelizJueves's `ssd3eri3_` (`hessian/kernel_dneri3.py`) in its two-centre form, emitted by `tools/emit/df_cubic_kernels.py` into `integrals/kernels/eri/density_fitting/cubic/kernels/`, launched by `fb_three_center_cubic_class`, its safe call `fb_integrals_sys::three_center_cubic_class` |

Each cell reduces across the warp the 56 components without an aux slot,
the sorted slot triples over its bra's and its ket's centres, and forms
the other 109 in the scatter by `d/dC = −(d/dA + d/dB)` ("Translational
invariance"); each of the 165 is added at every ordering of its slots, so
the accumulator holds the full tensor, symmetric under every permutation
of its indices. The aux centre is inferred, so the sum over the atoms on
an index is zero by construction; the check is the difference of the
Hessian (`integrals/gpu/tests/device/three_center_cubic.rs`, a skew water's f
classes and a skew ZnH2's every class through `(gg|8)`, cc-pVTZ /
cc-pVTZ-acCD-6-6). Its parameter block is `ssd2eri3`'s with `H` replaced
by `T`, its cells the Hessian's, and a launch's cells are cut toward the
Hessian's target (`FB_THREE_CENTER_HESSIAN_CELL_TARGET`), the same one warp
a cell. Its limits are `FB_THREE_CENTER_CUBIC_MAX_MOMENTUM` (g) and
`FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM` (l = 8), FelizJueves's
`DN_ERI3_L_MAX` and `DN_ERI3_AUX_L_MAX`, which the emitter asserts and
`cubic_launch.cu` holds its table to, the gradient's and the Hessian's
reach (`EriManager::cubic_reach`).

**The form.** At FelizJueves e30e921 (FelizJueves#789) every class takes
the two-centre form (`tools/emit/lowstack.py`'s `TWO_CENTRE`), the
165-component form's arithmetic cut to the bra's slots with the same
name, parameters and scatter. The classes whose per-item stack passes the
41,120 B bar ([`hessian.md`](hessian.md), "The kernels"), `⟨3,4,8⟩` and
every `⟨4,4,*⟩`, take FelizJueves's spanning windows by its default
(`dneri3_span`): the bra tables and the towers in shared memory a window,
`kernel_d2eri3`'s #1346 form one order up. Read off the built
`libfb_integrals_kernels.so` (`cuobjdump --dump-resource-usage`, sm_86),
the compile times the watchdog's, each class alone and cold under nvcc
(#2803, `devtools/kernel-compile-watchdog.sh`). gfx1200's scratch is each
kernel's `.private_segment_fixed_size` in the code objects of the HIP
library built at FelizJueves e30e921 from these sources (#2808,
`llvm-readelf --notes` over its `.hip_fatbin`'s gfx1200 bundles), its
static shared memory the same as sm_86's at every class:

| Class | Form | sm_86 stack | × 104,448 | gfx1200 scratch | Static shared | Compile CUDA |
|---|---|---|---|---|---|---|
| `⟨0,0,0⟩` | per-item | 3,360 B | 0.35 GB | 1,584 B | 0 | 1.5 s |
| `⟨2,2,4⟩` | per-item | 16,336 B | 1.71 GB | 13,248 B | 0 | 2.4 s |
| `⟨3,3,4⟩` | per-item | 27,376 B | 2.86 GB | 20,672 B | 0 | 2.9 s |
| `⟨3,3,6⟩` | per-item | 31,488 B | 3.29 GB | 23,424 B | 0 | 3.4 s |
| `⟨3,3,8⟩` | per-item | 34,848 B | 3.64 GB | 27,456 B | 0 | 4.4 s |
| `⟨3,4,7⟩` | per-item | 39,008 B | 4.07 GB | 30,624 B | 0 | 5.1 s |
| `⟨3,4,8⟩` | spanning | 15,824 B | 1.65 GB | 10,208 B | 41,440 B | 9.2 s |
| `⟨4,4,7⟩` | spanning | 16,432 B | 1.72 GB | 10,736 B | 45,856 B | 9.2 s |
| `⟨4,4,8⟩` | spanning | 18,560 B | 1.94 GB | 11,856 B | 36,928 B | 11.7 s |

gfx1200's largest is `⟨3,4,7⟩`'s 30,624 B too, of the 135 classes.

The probe (#2795) measured the 165-component form at the pin a753615:
each class compiled alone, cold, the stack read off the device-linked
object (calibrated on `ssd2eri3⟨3,3,6⟩`'s 5,104 B), gfx1200's scratch off
the code object, and two launches timed on the RTX 3080 against
`ssd2eri3` over the same cells.

| Class | sm_86 stack | × 104,448 | sm_86 spills (st / ld) | gfx1200 scratch | Compile CUDA / HIP |
|---|---|---|---|---|---|
| `⟨0,0,0⟩` | 4,240 B | 0.44 GB | 40 / 40 B | 2,464 B | 1.1 / 2.4 s |
| `⟨1,1,2⟩` | 9,376 B | 0.98 GB | 1,668 / 1,720 B | 7,520 B | 1.5 / 3.7 s |
| `⟨2,2,4⟩` | 17,200 B | 1.80 GB | 3,932 / 4,548 B | 14,128 B | 2.0 / 3.8 s |
| `⟨2,3,6⟩` | 26,080 B | 2.72 GB | 9,976 / 12,464 B | 20,320 B | 2.7 / 5.4 s |
| `⟨3,3,4⟩` | 28,240 B | 2.95 GB | 10,488 / 12,856 B | 21,552 B | 2.5 / 5.1 s |
| `⟨3,3,6⟩` | 30,880 B | 3.23 GB | 11,820 / 14,388 B | 24,304 B | 3.1 / 6.9 s |

| Class | Cells | `ssd2eri3` | `ssd3eri3` | d3 / d2 |
|---|---|---|---|---|
| `⟨3,3,4⟩`, 29 waters, cc-pVTZ / cc-pVTZ-acCD-6-6 | 100,920 | 79.2 s | 309.3 s | 3.90× |
| `⟨2,2,4⟩`, 12 waters | 112,896 | 30.9 s | 130.7 s | 4.23× |

The verdicts:

- **Stack**: every class is under the 41,120 B bar; the largest,
  `⟨3,4,7⟩`'s 39,008 B, 95% of it, is the binary's largest, and the
  spanning windows hold the classes past it under half of it.
  `tools/emit/lowstack.py` forces no stack lever on `ssd3eri3`.
- **Compile time**: every class is under the 300 s bar, at most 11.7 s
  (`⟨4,4,8⟩`) under nvcc; FelizJueves#789 compiled every class at most
  22.4 s under clang `-x hip`.
- **The two-centre form** is taken at every class (#2803): the probe's
  0.52× on a hand-patched `⟨3,3,4⟩`, an estimated 46–51% saved over the
  classes that dominate, held by the same difference of the Hessian the
  165-component form met at #2798. #2808 times the step ("What a run measured").

## The cubic's landing

### Config

`[scf]` with `[cubic]` is the chain to the SCF, the gradient, the
Hessian, then the cubic, whose target is `Cubic<Scf>`, the one impl of
`Cubic<M>` ([`derivatives.md`](derivatives.md), "The property steps"): a
method without one, `[cubic]` beside `[mp2]`, is refused naming `scf`. A
multiplicity above 1 is refused in setup, as the Hessian refuses it, in
the same one shape ([`derivatives.md`](derivatives.md), "The refusal"),
and so is a basis past the cubic kernels' reach,
`Unsupported` through `EriManager::derivatives_reach`'s cubic arm; so is
`[df_hessian] cross_pair_threshold`, whose localized pairs the first-order
stores do not take. An optional `[cubic]` table:

| Key | Default | Meaning |
|---|---|---|
| `terms` | `false` | Write the four groups beside their sum, each with Coulomb and exchange apart where it has them |

Under `[scf]` with `[cubic]`, the cubic's steps that read
`hessian_response` request of it its first-order stacks and a CPHF
tolerance of at most 1e-10 ("The CPHF's residual"), folded by the
planner (`REQUEST` in `steps/src/steps/cubes.rs`; [`step.md`](step.md),
"Demands and requests"): unset, `[scf.response] tolerance` is 1e-10; a set
value is kept. `[hessian] first_order_fock` is no key, refused by name,
`InvalidConfig`. `[scf]`, `[eri]`, `[gradient]`, `[hessian]` and the
rest of `[scf.response]` keep their defaults.
`examples/cubic.toml` runs it on water (#2806).

### Steps

What these steps share with every method's derivatives, the layout by
the order of the integral derivative and the target `Cubic<M>`, is
[`derivatives.md`](derivatives.md)'s.

Four steps of `fb-steps` after the Hessian's:

```text
… ─ hessian_response ─┬─ one_electron_cubic ─┐
                      ├─ df_cubic ───────────┼─ cubic
                      └─ cubic_response ─────┘
hessian_shell ─┬─ one_electron_cubic
               └─ cubic_response
```

- **`one_electron_cubic`**, a host step with no lock: E3's and E2's
  one-electron parts and V_nn's third derivative (#2801). Its `Output` is
  the terms apart, each `(3 n_atom)³` on the host heap, E2's already
  summed over the splits; it requests the response's first-order
  stacks, as `df_cubic` and `cubic_response` do.
- **`df_cubic`**, on every GPU under the manager's lock: E3's
  three-centre and metric parts, E2's, and E1's fit terms (#2804), the
  body `fb-integrals`' `EriManager::rhf_cubic_fit` over its
  `CubicFitSpans` (#3811), the step its wrapper. It
  reads `df_gradient`'s pairs and W, `hessian_shell`'s M¹ and
  `hessian_response`'s stacks; its `Output` is Coulomb's and exchange's
  parts apart, by group, E2's and E1's summed over the splits. Its runs
  of coordinates are the widest whose buffers on gpu0 fit beside
  `cubic_first_order`'s least within `[eri] mem_per_gpu`; E2's metric
  weights are `W^z_J = −½ (d^z dᵀ + d d^zᵀ)` and `W^z_K = X + Xᵀ`,
  `X = Σ_ij c^z_ij c_ijᵀ` by a gemm on gpu0, from the call's `d^z` and
  `c^z`.
- **`cubic_response`**, on every GPU under the manager's lock: E1's
  derivative J/K and one-electron terms, and E0 (#2805), the body
  `fb-integrals`' `EriManager::rhf_cubic_response` over its
  `CubicResponseSpans` (#3815), E1 by `EriManager::rhf_cubic_e1` (#3814),
  the step its wrapper. It reads `eri`,
  `scf`, `metric` (L, for `c = L⁻ᵀ B_oo` and `L⁻¹ M^z c`), `hessian_shell`
  and `hessian_response`. E0's fit terms take d^x and c^x in B's gauge,
  `v^z = L c^z = r^z + (L_z | B | C_o) + its transpose`, `r^z = B^[z] −
  ½ L⁻¹ M^z c` from `transform_derivative` between C_o and C_o a run of
  atoms a call, its `B^[z]` a slab of atoms at a time, and `d^z = 2 L⁻ᵀ
  tr(v^z)`: no other step's c^z is read. The fit terms take B against
  the run's `ṽ^z` through a block of left factors at a time,
  `EriManager::lambda_stack`'s `Λ^xz = Σ_Q (B_Q L_x) ṽ^z_Q`, then `Λ^xz`
  with every `L_y`, so only B's half-transform by every left factor is
  made again a run (#2838, #3025). Its runs are its own,
  sized within `[eri] mem_per_gpu` ("What it holds"). Its `Output` is the
  two groups apart, the run's and the block's widths and the passes over
  B it took.
- **`cubic`**, on gpu0 under its lock: the four groups' sum, its largest
  asymmetry under index permutation and its largest sum over the atoms on
  an index, then the symmetrized tensor (`fb_recipes::harmonic::cubic`'s
  `symmetrize` and `sum_rule`, #3816); the cubic force constants in the
  Hessian's normal modes, one transform (#2806, `to_modes` since #3816): the `hessian` step's
  harmonic analysis run again on its total, which hands over the
  internal modes `L = M^(−1/2) V` beside the frequencies, then three
  gemms over the tensor.

Each of the three part steps has its table, `[one_electron_cubic]`,
`[df_cubic]` and `[cubic_response]`, `load` and `write` alone, its
files off by default: each part `(3 n_atom)³` in C order as held
([`step_files.md`](step_files.md), "Files"), a host array of the step's
file list, written by the generic write at the step's end and read into
the same buffers by the generic load in place of its work
([`step.md`](step.md), "compute, load and write"), so a loaded
step writes the bytes it read (#2917). A loaded `cubic_response` makes
no pass over B. `cubic`'s `cubic.npy` and, under `[cubic] terms`, its
groups are its list's host arrays too; its load reads the tensor and
`cubic.json`'s two checks and transforms the tensor again.

`hessian_response` keeps its first-order stacks for them where they
request them (#2797, #2919), its stacks written as
`overlap_derivative_whole_mo.npy` and `first_order_fock_whole_mo.npy`;
`[scf]` with `[hessian]` and `[mp2]` with `[hessian]`, with no such reader, plan
and write what they did.

### What a run writes

`cubic.npy`, `(3 n_atom)³` float64 in hartree/bohr³, exactly symmetric,
in the xyz file's atom order; and `cubic.json`:

- `asymmetry`, the largest `|E^xyz − E^σ(xyz)|` of the groups' sum over
  the permutations σ, which symmetrizing discards;
- `sum_rule`, the largest `|Σ_A E^(3A+k) y z|`;
- `max_abs`, the tensor's largest element;
- `normal_modes`: `frequencies`, the Hessian's, cm⁻¹; `modes`, L, `3 n_atom`
  rows of a value a mode, Da^{−1/2}; `phi`, the cubic force constants
  `Σ_xyz L_xi L_yj L_zk E^xyz` over the vibrational modes the harmonic
  analysis returns, in its order, L the mass-weighted modes, in
  hartree/(bohr³ Da^{3/2}); `phi_cm`, the same in the reduced normal
  coordinates `q_i = √ω_i Q_i`, `Φ_ijk / √|ω_i ω_j ω_k|` in atomic units,
  cm⁻¹, an imaginary mode by its modulus; and `units`. Each mode's sign
  is the harmonic analysis's convention, `fb_recipes::orient_columns`'
  on its column of V (the first element within `10⁻⁶` of the largest
  magnitude positive), not the eigensolver's, so `phi` and `phi_cm`,
  which change sign with any one mode, are signed alike on every run
  (#2994); a degenerate frequency's modes are any orthonormal basis of
  their space, which no sign convention fixes;
- under `terms = true`, `terms`: `e3`, `e2`, `e1`, `e0`, each group's
  Frobenius norm `norm`, and for `e3`, `e2` and `e1` the norms of
  `df_cubic`'s `coulomb` and `exchange` parts, the groups' parts that
  split (E1's derivative J/K terms and E0 do not); each group as summed,
  before symmetrizing, as `cubic_<group>.npy`.

The Hessian's products are written too, as the chain ran it. The file
rows are [`step_files.md`](step_files.md)'s (#2806).

### The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis").

| Held | Bar | From | Issue |
|---|---|---|---|
| The page's four groups on the model against a central difference of the model's analytic Hessian ([`hessian.md`](hessian.md)'s formula) | twice the difference's bound: `(h² / 6) max\|∂³H\|`, ∂³H from the Hessian's third difference at 2e-2, plus the Hessians' error over h, the SCF's commutator over M's smallest eigenvalue through `max\|H\|` and `n_ao⁴ ε max\|H\|` | the difference's truncation and rounding, h = 1e-4 | #2791 |
| The model's tensor under every permutation of its indices | 1e-10 of its largest element | each group a sum over the three splits; rounding of O(1) sums | #2791 |
| Each host third derivative against a central difference of its contracted second derivative | twice the difference's own error | the step and the rounding of the differenced quantity | #2792, #2793, #2794 |
| `ssd3eri3`'s tensor against a central difference of `ssd2eri3`'s at a fixed Γ | twice the difference's own error | the same | #2798, #2803 |
| The device tensor against #2796's Richardson references, water's full tensor and the larger case's three directions, each run at the reference's tolerances over 30 (3.3e-12 for the SCF's commutator and the CPHF's residual), its Hessian first held to the reference's centre within twice the json's `epsilon` | twice the sum of the reference's json `bound` and the analytic run's, an element's, times `√(3 n_atom)` along a unit direction | the references' own error, from the Hessians' at a CPHF of 1e-10 over h; the analytic run's solves first order through the 2n + 1 form, `600 (τ + √2 g)` at its residual τ and commutator g, about 5e-9; the fit's rounding `ε κ(M)` times E1's fit products' scale, read from `df_cubic.json`'s water (#2804) and carried to the run's own κ(M), 2.5e-8 on the water; the kernels' `ε √N κ ρ Σ_g max\|E_g\|`, κ the solid harmonics' growth at the highest orbital l twice and aux l once, `Σ_g max\|E_g\|` the device groups' largest elements and ρ their centres' terms over their elements, read off a probe at a seeded Γ (#2835), 1.6e-10 on the water and 1.3e-8 on the formaldehyde: 6.2e-8 on the water and 3.7e-7 along the formaldehyde's directions; 2.6e-9 and 5.4e-10 measured on the RTX 3080 | #2796, #2807, #2850 |
| The example's asymmetry and sum rule | 1e-7 of the largest element each | the asymmetry the rounding of the groups' sums; the sum rule the CPHF's first-order term summed over the atoms, `n_atom · 12 τ ‖B^yz‖ / λ_min` at τ = 1e-10 | #2806 |
| The normal-mode constants against the Cartesian tensor transformed in numpy from the written files | 1e-12 relative | one gemm's rounding | #2806 |
| The tensor at the default screen against the unscreened one, the stretched water dimer | the Hessian's screen bar ([`hessian.md`](hessian.md), "The bars") one derivative on: the dropped columns' measured bound through their third derivative and the response groups, each CPHF's residual through U at first order; an estimate, not a proven bound, each response term through the form's `12 ‖B^yz‖ / λ_min` at the page's `‖B^yz‖` and the dimer's `λ_min` (0.277): 4.7e-6, mostly U moved by the screen's right-hand sides; 6.3e-13 measured on the RTX 3080 | first order in what moves | #2807 |

### What the equations were checked against

Before any code, every equation above was evaluated literally by
`tests/pytest/test_cubic_formula.py` on a model: a closed-shell fitted
RHF of 7 orbitals, 3 occupied and 11 aux functions whose h, S, (mn|P),
(P|Q) and V_nn are seeded cubic polynomials in three coordinates, so each
integral derivative through third order is exact, and whose analytic
Hessian is [`hessian.md`](hessian.md)'s formula on the same model. It is
the reference implementation the steps read: one function a group, named
as here. One run:

| Checked | Found |
|---|---|
| The four groups' sum against the central difference at h = 1e-4 | 2.3e-8 against a bar of 7.1e-8, the difference's truncation |
| The sum against a Richardson difference at h = 1e-3 and 2e-3 (by hand, not the test's bar) | 6.6e-12, of `max\|E\| = 1.9` |
| The sum with E0 or E1 left out | 0.16 and 0.25 off |
| Each group's largest element | E3 1.86, E2 1.42, E1 0.25, E0 0.16 |
| The relaxed-fit partition (E1 as [`hessian.md`](hessian.md)'s derivative G^(z) at D^x against D^y, E0 with `⟨D_2^xy, F^[z]⟩`) against the robust one's E1 + E0 | 0.15 apart: the fit's cross terms, which that partition puts in E3 and E2 |
| A CPHF residual of norm τ on every column | 1.5 τ, 1.3 τ, 1.0 τ at τ = 1e-4, 1e-6, 1e-8 |

Not checked by it: translational invariance (the model's integrals have
none), batches, blocks, layouts and GPUs, which are the pieces' own cases.

### Where the code goes

| Piece | Where | Issue |
|---|---|---|
| This page, its notes and the model's check | `docs/cubic.md`, `docs/cubic/cubic.tex`, `tests/pytest/test_cubic_formula.py` | #2791 |
| d³S, d³T contracted; V_nn's third derivative | `fb-integrals-host`'s cubic module; `fb_basis::molecule` | #2792 |
| d³V contracted | `fb-integrals-host` | #2793 |
| d³(P\|Q) contracted; the metric's second derivative over a run of weights | `fb-integrals-host` | #2794 |
| `ssd3eri3`'s stack, compile time and two-centre form, measured | "The kernels" | #2795 |
| The Richardson references and their generator | `tools/emit/rhf_cubic_reference.py`, `steps/tests/data/` | #2796 |
| `hessian_response`'s first-order stacks, kept where the cubic's steps request them | `steps/src/steps/hessian_response.rs` | #2797 |
| `ssd3eri3` through (ff\|i), emitted, built and bound | `tools/emit/df_cubic_kernels.py`, `integrals/kernels/eri/density_fitting/cubic/`, `fb-integrals-sys` | #2798 |
| The explicit pass and cross terms at first-order stores, a run of coordinates a call | `integrals/gpu/src/df_eri/hessian.rs` | #2799 |
| `jk_derivative` over several first-order left factors | `integrals/gpu/src/df_eri/jk_derivative.rs` | #2800 |
| `one_electron_cubic` | `steps/src/steps/one_electron_cubic.rs` | #2801 |
| `EriManager::cubic` | `integrals/gpu/src/df_eri/cubic.rs` | #2802 |
| `ssd3eri3` to (gg\|8) | the same | #2803 |
| `df_cubic` | `steps/src/steps/df_cubic.rs` | #2804 |
| `cubic_response` | `steps/src/steps/cubic_response.rs` | #2805 |
| `EriManager::lambda_stack`, E0's fit terms a pass over B a block | `integrals/gpu/src/df_eri/lambda_stack.rs`, `steps/src/steps/cubic_response.rs` | #3025 |
| `cubic`, the config, the files, the example | `steps/src/steps/cubic.rs`, `examples/cubic.toml` | #2806 |
| The tensor against the references | `steps/tests/device/cubic_device.rs` | #2807 |
| The measured table | "What a run measured" | #2808 |
| The four steps onto `compute`, `load` and `write`, their files one list | `steps/src/steps/cubes.rs`, `steps/src/steps/cubic.rs`, `steps/src/steps/cubic/record.rs` | #2917 |
| The bodies of `one_electron_cubic` and `cubic_response` to `fb-scf` | `scf/gpu/src/cubic.rs` | #3926 |
| The bodies of `df_cubic` and `cubic` to `fb-scf` | `scf/gpu/src/cubic/fit.rs`, `scf/gpu/src/cubic/tensor.rs` | #3929 |
| `Cubic<M>`, `Cubic<Scf>` its one impl, its refusals in the one shape | `steps/src/steps/cubic.rs`, `steps/src/steps/cubes.rs` | #3964 |

### What a run measured

`[scf]` with `[cubic]` in cc-pVDZ / cc-pVDZ-JKFIT, the CUDA release
binary at ecf76b39 (#2840) with #2854's log lines, one run a molecule on
2026-12-07 under the card's lock, with `[eri]`, `[scf]` and `[hessian]` at
their defaults (so the CPHF at 1e-10 and `[eri] mem_per_gpu` unset,
2 GiB), `[cubic] terms = true`, the run's `sync_stages` on, and
`[resources]` at `host_task_threads = 4` and `host_compute_threads = 4`.
The card is one RTX 3080 (sm_86, 10 GB), `devices = [0]`. Water is
`examples/water.xyz` and benzene is `tests/data/benzene.xyz`. Benzene's
Hessian was timed alone at 70c465b1, `[scf]` with `[hessian]` at the
same keys: 4.6 s.

Times are each step's `run` from `timing.json`, and the groups are the
steps' top-level scopes, each closed by a sync of the stage's streams.
The Hessian's steps are the same run's, and the last column is the run's
setup, budget mode and execute mode:

| Molecule | nao / naux / nocc | SCF | `hessian_response` | `df_hessian` | `one_electron_cubic` | `df_cubic` | `cubic_response` | `cubic` | Setup, budget, execute |
|---|---|---|---|---|---|---|---|---|---|
| water (3 atoms) | 24 / 116 / 5 | 0.029 s | 0.17 s | 0.055 s | 0.010 s | 0.63 s | 0.15 s | 0.001 s | 2.1 s |
| benzene (12 atoms) | 114 / 558 / 21 | 0.16 s | 2.56 s | 0.77 s | 0.31 s | 15.6 s | 5.07 s | 0.010 s | 25.6 s |
| gly5 (38 atoms), `[eri] mem_per_gpu = 4 GiB`, RTX A6000 | 379 / 1861 / 80 | 2 iterations, seeded | 308 s | not reached | 13.2 s | over 1,640 s, stopped; alone at 40 GiB, about 4,980 s, E1's fit terms about 4,070 s of it, one walk timed and the other its double (#3041) | 1,639 s | not reached | stopped at 3,600 s |

Benzene's `df_cubic` and `cubic_response` by group:

| Group | Scope | Time | What it ran |
|---|---|---|---|
| E3's fit part | `df_cubic`, "E3's fit part" | 3.15 s | `EriManager::cubic` at `ssd3eri3` at the gradient's Γ, Coulomb's and exchange's apart, against the Hessian's explicit pass's 0.46 s |
| E2 | `df_cubic`, "E2 and E1's fit terms" | 11.1 s | six `ssd2eri3` explicit passes of six coordinates' Γ each, 10.4 s (#2840), and the 36 coordinates' first-order stores, 0.24 s |
| E1's fit terms | `df_cubic`, "E1's fit terms" | 1.32 s | two `EriManager::three_center_walk` calls, Coulomb's stores and exchange's, each one walk of the twelve aux atoms' `ssxeri3` blocks with every c against every y |
| E1's derivative J/K | `cubic_response`, "E1's derivative J/K" | 4.18 s | `EriManager::jk_derivative_first_order` |
| E0's fit terms | `cubic_response`, "E0's fit terms" | 0.87 s | the run's `(L_x\|B\|C)` transforms |
| E0's MO products, the f contraction | `cubic_response`, "E0's MO products" | 0.004 s | BLAS on gpu0 |
| E3's and E2's one-electron parts | `one_electron_cubic` | 0.26 s and 0.05 s | the host, on rayon |

Water's `df_cubic` splits the same way, 0.31 s, 0.27 s and 0.05 s.

The J/K passes, the widths and the bytes; the widths are the steps' own
log lines:

| | water | benzene |
|---|---|---|
| SCF J/K passes | 11 | 11 |
| CPHF sweeps; the J/K passes `hessian_response` reports | 13; 1 | 18; 1 |
| `hessian_response`'s atom batch | 3 atoms | 12 atoms |
| `cubic_response`'s run, block of left factors, slab of `B^[z]` | 3 atoms, 4, 3 atoms | 12 atoms, 5, 12 atoms |
| `df_cubic`'s run | 9 coordinates, every one | 36 coordinates, every one |
| Planned: device, pinned, heap | 137 MiB, 6.39 MiB, 1.06 MiB | 942 MiB, 561 MiB, 73.5 MiB |
| Device memory above the idle card, its peak | 1.82 GiB | 2.62 GiB |
| Host resident set, its peak | 1.33 GiB | 1.97 GiB |

The device peak is `nvidia-smi`'s reading every 0.2 s, less the card's
518 MiB before the runs, so it holds the CUDA context and libraries beside
the plan. The host peak is the process's `VmHWM`, read every 0.2 s. Every
width is the widest, every atom or coordinate, within the unset key's
2 GiB. `df_hessian` holds the manager's lock after `df_cubic` in this
order, so benzene's Hessian is finished only at 25.0 s of the execute,
though its own run takes 0.77 s. The sum is clean: benzene's asymmetry is
2.7e-14 and its sum rule 5.5e-10, against a largest element of 1.35.
Benzene's cubic's execute takes about 5.4 times its Hessian's 4.6 s.

At 70c465b1 the same run took `df_cubic` 134.2 s and the execute about
144 s. #2826 dropped E2's cross terms, 25.5 s, by no longer asking
`EriManager::cubic_first_order` for them; #2839 took E1's fit terms from
68.7 s to 1.32 s, 72 `EriManager::three_center` calls of 36 stores each
before; #2840 took E2's explicit passes from 33.4 s to 10.5 s. Each moved
`cubic.npy` by at most 4.1e-11 of its largest element, the order of the
kernels' adds.

#2840 timed benzene again, the same keys and card, the release binary at
4542650b plus its change, against the same tree with one coordinate a
launch (its slots cut to one, so each coordinate's explicit pass ran alone
as before), one run each under the card's lock: E2's explicit passes
33.37 s ×36 → **10.46 s ×6**, their launches 33.27 s → 10.36 s, the "E2
and E1's fit terms" scope 34.06 s → 11.12 s, `df_cubic` 38.5 s → 15.6 s
and the process's execute 48.0 s → 25.1 s. The 36 coordinates take six
launch groups of six densities; `cubic.npy` moved by 4.1e-11 of its
largest element, 1.35, the order of the kernels' adds.

gly5 (`tests/data/gly5.xyz`) was timed on one RTX A6000 (sm_86, 48 GB),
`devices = [0]`, the release binary at 0f9a67d8, on 2026-12-08 under the
card's lock, at the keys above but `[eri] mem_per_gpu = 4 GiB`, its SCF
seeded from a converged run's orbitals ([`testing.md`](testing.md),
"Timing a step at molecule scale"), and stopped at a 60-minute cap. Its
times are the steps' scope lines, which a stopped run prints where
`timing.json` is never written. Its Hessian alone, `[scf]` with
`[hessian]` at the CPHF's 1e-10 and the key unset, ran 329 s of
execute: the CPHF 269 s in 25 sweeps, `df_hessian` 36.3 s.

| gly5 | `[eri] mem_per_gpu` unset | 4 GiB |
|---|---|---|
| `hessian_response`: the CPHF, 25 sweeps; the derivative J/K | 294 s; 14.2 s | 294 s; 14.3 s |
| `cubic_response`'s run, block of left factors, slab of `B^[z]` | 1 atom, 1, 1 atom | 6 atoms, 1, 1 atom |
| E0's fit terms, and the time blocked in their syncs | **1,832 s**, 1,468 s | 687 s, 551 s |
| E1's derivative J/K | 993 s | **946 s** |
| E0's MO products; E1's one-electron terms | 5.5 s; 0.93 s | 5.4 s; 0.89 s |
| `cubic_response` | 2,832 s | 1,639 s |
| `df_cubic`'s run | 2 of 114 coordinates | 7 of 114 coordinates |
| `df_cubic` when stopped | over 1,315 s | over 1,640 s |
| Device memory above the idle card, its peak | 6.9 GiB | 9.5 GiB |

The unset run was stopped at a 75-minute cap. Neither run finished
`df_cubic`; the step outlasted all of `cubic_response` at 4 GiB. 4 GiB's
host resident set peaked at 8.2 GiB.

`df_cubic` was then timed alone (#3032), the release binary at 50651b2a
plus its progress lines, on the same card under its lock, its closure
alone (`[df_cubic]` with `[eri]` and `[guess]`, the SCF seeded) at
`[eri] mem_per_gpu = 40 GiB`, the least key that holds a run of every
one of the 114 coordinates (a wider key plans the same 36.4 GiB of
device and 31.0 GiB pinned), and stopped at a 45-minute cap. At one run
no first-order fit is formed again. The groups are read off the step's
lines, each logged and flushed as its group ends:

| gly5, `df_cubic` alone, one run of 114 coordinates | Time |
|---|---|
| E3's fit part | 66.2 s |
| E2: one `EriManager::cubic_first_order` call with its explicit pass over the 114 coordinates, X and the metric's second derivatives | 852.3 s |
| E1's fit terms: one pair of runs, the run with itself | **over 1,437 s**, stopped |
| `df_cubic` when stopped | over 2,355 s |

E1's fit terms lead: the one pair's two `three_center_walk` calls, every
c against every y of the 114, with the row-dots and the host's Coulomb
metric parts, outlast E2's explicit pass by more than 1.7×, where at
benzene they were the smallest group, 1.32 s against E2's 11.1 s.

#3041 timed E1's fit terms by part, the release binary at 909e4d93 plus its
`debug` lines (`log_level = "debug"`), on the same card under its lock,
at the same keys with `[hessian_shell]` and `[metric]` loaded, stopped at
a 60-minute cap in the exchange walk. Each part is the gap between two of
the step's lines, each logged and flushed as its part ends; a walk's line
follows its download, so it holds the device's time:

| gly5, `df_cubic` alone, one run of 114 coordinates | Time |
|---|---|
| E3's fit part | 65.5 s |
| E2 | 850.0 s |
| E1: the exchange metric's row-dots on gpu0 | 30.9 s |
| E1: Coulomb's stores `d^y ⊗ δ_ij` filled and uploaded | 1.3 s |
| E1: Coulomb's `three_center_walk` | **2,017.6 s** |
| E1: Coulomb's host metric parts | 0.17 s |
| E1: exchange's `three_center_walk` | stopped at the cap; the same shape, so about 2,018 s |
| E1's fit terms | about 4,070 s |
| `df_cubic` | about 4,980 s |

The walks are all of E1. A walk takes its widest block of stores at one
left factor, then the widest block of left factors beside it, within the
ERI buffer, about 1.59 GB here: the plan's 2.51 GiB `eri` row less B's
resident rows and L. At gly5 (k = n_occ = 80, a largest aux atom of 70
functions) a store's spans are about 20.8 MB and a left factor's 17.2 MB,
so a block is 63 stores at one left factor, and a walk 114 × 2 = 228
blocks, where benzene's is one. Each block forms X (`ssxeri3`, every aux
atom) and `X_k R` again, and each left factor's block the store side
(`Y = S Rᵀ`, `Z = S U`) again, so the walk's count, `2 k n_ao n_aux
(3 n_ao (n_c + 1) + 3 n_c n_s + 4 k n_s)`, about 2.3e13 flops at one
block, is about `2 k n_ao n_aux (3 n_ao (n_c + 228) + 3 n_c n_s + 114 ·
4 k n_s)`, 5.2e14, beside 228 `ssxeri3` sweeps: 2,017.6 s is about
260 GF/s of it, near half the card's fp64 peak, where the one-block count
would be 12 GF/s. From benzene's walk the one-block count grows 446×, the
blocked one 9,900×; the time grew about 3,060×, benzene's small gemms
running further from the card's peak.

#3045 put the aux atom outermost: each atom's X is formed once a walk,
and inside it the walk takes the widest square block of left factors and
stores the buffer holds at one aux function a chunk, then the widest
chunk of the atom's aux functions beside it, h summed over the chunks.
A chunk costs no flop, every gemm being linear in the aux functions, so
at gly5's buffer every c and every y are one block at chunks of 19 of
the largest atom's 70 functions, and the walk is the one-block count,
2.3e13, and one `ssxeri3` sweep. It was timed by a harness that builds B
at gly5 and calls the old walk and the new one on the same seeded
factors (k = 80) and 114 seeded stores in one process, the ERI buffer at
1.59 GB, on the same card under its lock, the release build at 2e354a5a
plus the change: the old walk took 2 left factors and 62 stores a block
there, 114 blocks (the harness's buffer holds a little more than the
step's, which held one left factor), and **1,278.8 s**; the new one
**125.0 s**, about 190 GF/s, and the two agree to 4.4e-15 of the largest
element. Against the step's 228-block walk, 2,017.6 s, that is 16×. With
the rest of #3041's times, `df_cubic` alone is projected at:

| gly5, `df_cubic` alone, one run of 114 coordinates, projected since #3045 | Time |
|---|---|
| E3's fit part | 65.5 s |
| E2 | 850.0 s |
| E1: the two `three_center_walk` calls | about 250 s |
| E1: the row-dots, the Coulomb stores and the host metric parts | 32.4 s |
| E1's fit terms | about 282 s |
| `df_cubic` | about 1,200 s |

E2's explicit pass leads it again.

#3025 timed `cubic_response` again with the key unset, on the same card
and keys, its Hessian chain loaded from a seeded run's files: E0's fit
terms, one pass over B a run of one atom, **654 s** (639.8 s blocked in
30,261 syncs), from 1,832 s; E1's derivative J/K 999 s; the step 1,659 s
("Open", on `cubic_response`'s run).

#3044 split E1's derivative J/K, the release binary at aa646967 plus its
`debug` line, flushed as the call carries each run's block of left
factors, on one RTX A6000 under its lock on 2026-12-09, at the keys of
#3025 with the key unset, the Hessian's chain loaded from #3025's seeded
files, the run under `nsys` (CUDA and cuBLAS traced) and stopped once
`cubic_response` ended. Its groups were #3025's again: E0's fit terms
653.2 s, E1's derivative J/K **996.6 s** (2,488 syncs, 171.7 s blocked).
Every run of one atom carries all 114 left factors in one block, so the
walk forms X once a run, 38 walks in all. The kernels in E1's window:

| gly5, E1's derivative J/K, `[eri] mem_per_gpu` unset | Kernel time | Launches |
|---|---|---|
| The walk: `ssxeri3` | 3.95 s | 2,344 |
| The sums: the gemms over 2 ms, the run atom's own aux block's K terms (`Xᵀ Zb`, `E Zv`, `n_ao × n_ao` over `n_blk n_ao`) and the largest `[l on A]` | 739.1 s | 53,453 |
| The sums: the gemms of 0.2 to 2 ms, the `[m on A]` and `[l on A]` terms of the blocks outside the run, Zb and Zv | 192.1 s | 678,865 |
| The sums: the smaller gemms, `V_y`'s among them | 9.3 s | 77,700 |
| The transposes into E, the scalings and split-K's reductions | 11.8 s | 575,004 |
| Every kernel, of the window's 996.6 s | 956.2 s | 1,387,366 |

A heavy atom's run takes 35 to 42 s and a hydrogen's 11.2 to 11.6 s:
the run atom's own aux block, 70 functions against 23, leads. So the
walk is 0.4% of it and the sums all of it: about 2.2e12 flops a left
factor over the molecule, `12 n_ao³ n_aux` of them the own block's K,
`6 n_ao³ n_aux` the `[l on A]` term and `12 n_ao² n_occ n_aux` the
`[m on A]`'s, 2.5e14 over the 114, at 270 GF/s of gemm time, about 45%
of the card's fp64 rate as #3025 counts it. Neither wider runs nor the
walk's block shape moves that: a run's K terms are each left factor's
own at any width (below, 4 GiB, runs of 3 atoms: 949.8 s). The call forms each
coordinate's whole `n_ao × n_ao` K and reads only `K_y R`, `n_ao ×
n_occ`; R folded into the right factors first (`Zb R = C (c_P R)`, `Zv
R`, `Za R` and c's packed rows times R) takes the leading terms to
`n_ao² n_occ`, about 6e11 flops a left factor, 3.5× fewer, which is
#3068.

At `[eri] mem_per_gpu = 4 GiB`, the same binary, card and chain, without
`nsys`, one run: the step's run 7 atoms at blocks of 57 left factors, 46
passes over B, and the derivative J/K's own run 3 atoms at a block of
every left factor. E0's fit terms **425.7 s** (326.7 s blocked in 47,676
syncs), from #2853's 687 s at the same key and 653.2 s unset; E1's
derivative J/K 949.8 s (1,706 syncs, 92.3 s blocked), 13 runs of 34 to
108 s; E0's MO products 5.1 s and E1's one-electron terms 0.90 s;
`cubic_response` about 1,382 s, against about 1,656 s unset in the run above.

#3068 folded R into the first-order K's right factors before the sums:
`EriManager::jk_derivative_first_order` forms each left factor's
`K_y C_o`, `n_ao × n_occ` a coordinate, against `c C_o` in place of c,
where it formed `K_y` whole, `n_ao²`, and read only `K_y C_o`. Its K terms
go from about `18 n_ao³ n_aux + 18 n_ao² k n_aux` a left factor over the
molecule, 2.2e12 at gly5, to `24 n_ao² k n_aux + 12 n_ao k² n_aux`, 5.7e11:
3.8× fewer, 6.5e13 over the 114. Timed once on the same card under its
lock, the release binary at e9d8754f plus the change, #3044's keys (the
key unset, the Hessian's chain loaded from #3025's seeded run's files,
`log_level = "debug"`): E1's derivative J/K **230.7 s**, from 996.6 s, a
run of one atom at a block of every left factor as before; E0's fit
terms 652.4 s; `cubic_response` about 890 s, from about 1,656 s. At 4 GiB it is
unmeasured since. E0's fit
terms now lead the step.

## Open

- **The cost.** Benzene's `df_cubic` is 15.6 s, led by E2's six explicit
  passes, 10.4 s; then `cubic_response`'s E1 derivative J/K, 4.2 s, E3's
  explicit pass, 3.2 s, E1's fit terms, 1.3 s, and E0's fit terms,
  0.87 s. At gly5 the order turns ("What a run measured", #2853):
  `df_cubic` is past 22 to 27 minutes unfinished at runs of 2 and 7 of
  the 114 coordinates, the longest step at either limit; of
  the groups that finished there, E1's derivative J/K leads at
  4 GiB, 946 s, and E0's fit terms with the key unset, 1,832 s (654 s
  since #3025, below); the CPHF
  at 1e-10 is third, 294 s. Alone in one run (#3032), `df_cubic`'s E1
  fit terms lead, past 1,437 s unfinished, then E2's explicit pass,
  852 s, and E3's, 66 s. Timed to the end (#3041), E1's fit terms are
  about 4,070 s, two `three_center_walk` calls of 2,018 s each, and
  `df_cubic` about 4,980 s, the longest group of the cubic at gly5. The
  walk was 228 blocks there, one left factor a block, forming X and the
  store side again each block; #3045 put the aux atom outermost, every c
  and y one block at chunks of an atom's aux functions, and a walk at
  gly5's shapes takes 125.0 s, so `df_cubic` is projected at about
  1,200 s, E2's explicit pass, 850 s, leading it ("What a run measured").
- **gly5's plan.** The packer overlaps the scratch of steps that hold
  the manager's lock (#2837), `df_cubic`'s and `cubic_response`'s among
  them, and the whole cubic plan for gly5 now fits the RTX 3080's device
  cap (`--budget-only`, defaults): gpu0's packed scratch 1.61 GiB, from
  3.41, its device total 4.67 GiB with 893.69 MiB of the ERI's remainder
  granted, where it was refused at 5.59. `df_cubic`'s own pinned share
  there is 1.64 GiB.
- **`cubic_response`'s run at molecule scale.** Its fit terms
  half-transform B by every left factor again a run,
  `n_aux n_ao² n_occ 3 n_atom` multiply-adds whatever the block, beside
  their contraction with `ṽ^z`, `n_aux n_ao n_occ² (3 n_atom)²` at any
  run: the first is `n_ao / (3 s n_occ)` of the second, 1.6 at gly5's
  run of one atom (379 / 1861 / 80) and 0.2 at seven. #2853 measured them
  as `(L_x|B|C)` transforms, each brought down and up again: 1,832 s
  unset, 4,447 transforms at a run of one atom, and 687 s at 4 GiB,
  about 80% blocked in their syncs. #3025 made each block of left factors
  one pass over B, `EriManager::lambda_stack`, B meeting the run's `ṽ^z`
  on the device, and the unset limit is raised to a run of one atom at a
  block of every left factor, one pass a run; a run past one atom is a
  set key's, since a run atom's `v^z`, `3 n_aux n_occ²`, grows as N³ and
  holds no fixed default on a small card. At gly5 unset, 38 runs of 114
  left factors, 77 passes over B, E0's fit terms take **654 s**, from
  1,832 s, about 1.5e14 multiply-adds at 40% of the A6000's fp64 rate,
  where they ran at 17% (one RTX A6000, the release binary at #3025's
  change on 50651b2a, the Hessian's chain loaded from a seeded run's
  files, `cubic_response` 1,659 s in all, E1's derivative J/K 999 s of
  it). At 4 GiB the plan is 7 atoms a run at blocks of 57, 46 passes
  (`gly5s_run_is_sized_within_the_key`): E0's fit terms **425.7 s**
  (#3044). E1's derivative J/K now leads `cubic_response` at either
  limit, 996.6 s unset and 949.8 s at 4 GiB, and its time is the sums,
  not the walk: under `nsys` its gemms are 940 s and `ssxeri3` 3.95 s
  ("What a run measured", #3044). The call forms each coordinate's whole
  `n_ao × n_ao` K a left factor and reads only `K_y R`; folding R into
  the right factors first cuts the leading terms by `n_ao / n_occ`, and
  #3068 did: 3.8× fewer flops at gly5, and E1's derivative J/K takes
  **230.7 s** unset, so E0's fit terms, 652 s, lead `cubic_response`
  again ("What a run measured").
- **The gate's budget.** The push gate's tier 4 on gfx1200 is past its
  five minutes since the cubic suites joined it, 324 s and 342 s at
  #2828 and #2829 (#2830).
