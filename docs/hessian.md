# Rust rebuild: the DF-RHF Hessian

The analytic nuclear Hessian of a closed-shell density-fitted RHF,
`[scf]` with `[hessian]`, with its harmonic frequencies. It is a port of
`cpp-final:src/hessian`'s `df_rhf`, held to the same PySCF references,
and its derivation is Part I of [`hessian/hessian.tex`](hessian/hessian.tex)
("the notes" below; an equation is cited by the notes' label). This page
is its design: the decisions it rests on, its equations, what it holds,
"The Hessian's landing", where each piece was built, and what a run of
it measured. Each piece's own answers live in the artefact they belong
in, its doc comment, its contract or its test ([`design.md`](design.md),
"Where a design lives"), and this page keeps only what spans the pieces,
as [`gradient.md`](gradient.md) does.

## The decisions

| Question | Decision | Why |
|---|---|---|
| How a centre of (mn\|P) is differentiated at second order | Each centre by its own rule, as the gradient's: the orbital centres by the Cartesian rule, the aux centre by the Hermite shift. No centre is inferred from the others | The aux function's one-centre expansion does not depend on its centre, so its derivative only raises the Hermite integral's index: the tower is read two up (L + 2, 14 at (ff\|i)) and no aux table at l = 8 is needed. FelizJueves's `ssd2eri3` is built this way ("The kernels"), and the translational sum rule stays a check of it. The uncontracted first derivative `ssxeri3` is not: it writes the two orbital centres' derivatives, and its callers form the aux centre's from them ("What the gradient's rules become") |
| How the CPHF gets its J/K builds | `EriManager::build_jk` takes as many densities as its buffer holds, each a left factor against one shared right factor | One pass over B then serves a whole batch of coordinates, where a pass per density streams B 3 n_atom times a sweep. The same call serves polarizabilities |
| Prototype first, or land directly | Landed directly, from this page | The C++ module is the prototype: its algorithm, memory plan, references and measured bars are fixed. The host second derivatives had their own prototype already |
| Where the finite-difference reference lives | In a device test, `steps/tests/device/hessian_device.rs`: a central difference of the analytic gradient | A calculation that reruns the SCF and gradient 6 n_atom times is a nested rerun, which the step model does not have and the analytic Hessian does not need |
| Scope | The Hessian, its harmonic frequencies and their IR intensities, closed-shell | Frequencies are a mass-weighting and one `3 n_atom` eigensolve. IR intensities are the dipole's derivative along each normal mode, and the dipole derivative follows from the same U and the dipole integrals' derivative, on the host (#2183) |

The first row differs from what was proposed before this page was
written (translational invariance on the aux centre): that proposal
answered a cost, an aux table at l = 8, that the Hermite shift already
avoids.

## The Hessian

### The equations

Coordinates x and y each name one Cartesian component of one nucleus,
`x = 3 A + k`. The Hessian is `3 n_atom × 3 n_atom` in hartree/bohr²,
element `(x, y)` at `x * 3 n_atom + y`, the sum of five terms:

```text
H = H_1e + V_nn^xy + E_J^xy + E_x^xy + H_resp
H_1e = Σ D (T + V)^xy − Σ W S^xy
```

D = 2 C_o C_oᵀ and W = 2 C_o diag(ε_o) C_oᵀ are the gradient's. The first
four terms are the **explicit part**, the second-derivative integrals at
the converged density (notes, eq. explicit). `H_resp` is the **response
part**, what the orbitals' first-order response adds. By the 2n + 1 rule
no second-order response is needed.

**The explicit part over the fit** (notes, eqs. dfj, dfk). With
T_mn,P = (mn|P), M = (P|Q) = L Lᵀ, u = Tᵀ vec D, d = M⁻¹ u and the fitted
occupied pairs c_ij = M⁻¹ T_ij, all the gradient's:

```text
E_J^xy = u^xyᵀ d − ½ dᵀ M^xy d + g^xᵀ M⁻¹ g^y
E_x^xy = −Σ_ij (2 T^xyᵀ_ij c_ij − c_ijᵀ M^xy c_ij + 2 R^xᵀ_ij M⁻¹ R^y_ij)
R^x_ij = T^x_ij − M^x c_ij,      g^x = u^x − M^x d = 2 Σ_i R^x_ii
```

- **The second-derivative pieces** are the gradient's weights at the
  second-derivative integrals: `Σ Γ d²(mn|P)` with Γ = Γᴶ + Γᴷ and
  `Σ W d²(P|Q)` with W = Wᴶ + Wᴷ, the Γ and W of
  [`gradient.md`](gradient.md), "The equations". Nothing new is formed
  for them.
- **The cross terms** are new: Gram matrices of r^x = L⁻¹ R^x, each
  `n_aux × n_occ²`, and of L⁻¹ g^x. They are the explicit part's cost.

**The response part**, in the notes' symmetric form (eq. hess-sym). With
S^x and the skeleton Fock derivative F^(x) = T^x + V^x + J^(x) − ½ K^(x)
at fixed D, their MO blocks X_pi = C_pᵀ X C_i, D_S^x = 2 C_o S^x_oo C_oᵀ
and G = J − ½ K over the fit:

```text
B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai
M U^x  = B^x                                          the CPHF, eq. cphf
H_resp = −2 (B^x·U^y + B^y·U^x) − 2 (Σ_xy + Σ_yx) + 2 Ω_xy + Θ_xy
Σ_xy = Σ_ij S^x_ij F^(y)_ij
Ω_xy = Σ_ij S^x_ij S^y_ij (ε_i + ε_j)
Θ_xy = 2 Σ_ij S^x_ij G(D_S^y)_ij
```

**The response term in its stationary form** (#2484). A solve stopped
at a residual `r^x = B^x − M U^x` leaves `U^x = U*^x + e^x`, `M e^x =
−r^x`, and `B^x·U^y = B^x·U*^y + U*^x·M e^y` is off at first order in e:
symmetrizing discards only its antisymmetric part. The bilinear form

```text
B^x·U^y + U^x·r^y  =  B^x·U*^y − e^x·M e^y
```

is stationary in both solutions, off at second order. Symmetrized,
`U^x·r^y + U^y·r^x = r^x·U^y + r^y·U^x`, so the term is taken as

```text
−2 (B̃^x·U^y + B̃^y·U^x),    B̃^x = B^x + r^x
```

at one product more than the plain form, none of it a pass: r is the
solve's true residual, which its last product forms anyway. Its error is
`−2 (e^x·M e^y + e^y·M e^x) = −4 r^x·M⁻¹ r^y`, at most
`4 ‖r^x‖ ‖r^y‖ / λ_min(M)` an element, which is what `[scf.response]
tolerance` is set from ("The bars"). U itself, written to disk and
read by the dipole derivative, stays at that tolerance, off by `M⁻¹ r`:
a reader at first order carries it ("Intensities").

**The CPHF's product** never forms M (eq. matvec):

```text
(M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai,    D_U = 2 (X + Xᵀ), X = C_v U C_oᵀ
```

M is the real singlet orbital Hessian, positive definite exactly when the
RHF solution is a minimum. A direction with p·Mp ≤ 0 therefore means an
unstable reference, not a failed solver, and is reported as that.

**The CPHF's two identities the bars use.** The energy's orbital gradient
is `w = 4 F_ov` in the MO basis and its orbital Hessian `4 M`, and
`∂²E/∂x∂κ = −4 B^x = −4 M U^x`. So for an SCF stopped short of the
stationary point, at `κ = (4 M)⁻¹ w`, the analytic gradient, which omits
the orbital response, moves at first order by `δg_x = −U^x · w`, M
symmetric: no gap and no derivative scale, only U and the final
commutator, `‖w‖_F = √2` times it (`steps/tests/common/dimer.rs`,
`convergence_error`). And the right-hand sides sum to zero over the atoms
per axis, `Σ_A B^(3A+k) = 0` at any orbitals, every integral and the fit
being translationally invariant, so the solutions do too: their sum is
M⁻¹ of the residuals' sum.

### Both response densities are one factor against C_o

D_U and D_S^x are symmetric but indefinite, so neither has a factor
C Cᵀ. Both are `L C_oᵀ + C_o Lᵀ` with a left factor of `n_occ` columns:

| Density | Left factor L, `n_ao × n_occ` |
|---|---|
| D_S^x = 2 C_o S^x_oo C_oᵀ | C_o S^x_oo |
| D_U = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ) | 2 C_v U |

So a J/K pass over k such densities half-transforms B by C_o **once**,
X_Q = B_Q C_o, shared by all k, and by each left factor, Y_Q = B_Q L.
J comes from γ_Q = 2 tr(Lᵀ X_Q) and K from Y_Q X_Qᵀ and its transpose, at the
`n_occ / n_ao` cost of a pass from C. This is the form `build_jk` gains
("The manager's calls").

### What the gradient's rules become

- **Spherical throughout**, unchanged: every matrix and tensor is in the
  solid harmonics on every index, and what a kernel writes to global
  memory is spherical ([`gradient.md`](gradient.md), "Spherical
  throughout").
- **No second-derivative integral is stored.** Each is contracted with
  its weight where it is formed, into the `3 n_atom × 3 n_atom`
  accumulator.
- **First-derivative integrals are stored, a batch at a time.** The
  gradient contracts every first derivative to a scalar. The Hessian
  cannot: S^x and F^(x) are needed as matrices, and T^x_ij as
  half-transformed blocks. The AO ones exist only for a batch of atoms
  and are carried to their MO blocks; T^x_ij exists only for a batch of
  occupied columns j, every coordinate's, and is contracted into the
  Gram matrices. Each is freed after its batch. None is held for every
  coordinate at once in the AO basis.
- **No centre is inferred from the others in the second derivative.**
  `ssd2eri3` computes all 45 second derivatives of a cell over its three
  centres, so its sum over atoms is a check; taking the 21 over two
  centres and the third centre's blocks by sums is not built: it would
  save at most 1.4 % of `df_hessian` on gly5 on the RTX 3080, and about
  nothing on gfx1200 (#2312, #2700; "What a run measured").
- **The uncontracted first derivative infers the aux centre.**
  `ssxeri3` writes `X = (∇_k m n|P) = −d(mn|P)/dA_k`, A the centre of m,
  libcint's `int3c2e_ip1`: a cell writes its `(m, n)` slot by m's rule
  and its `(n, m)` slot by n's, so both orbital centres are computed,
  each with its own raised and lowered tables. The aux centre's is not
  written: its callers form it as `−X_mn − X_nm`, libcint's
  `int3c2e_ip2`, which is the `[P on A] (Z_ij + Z_ji)` of the cross terms
  ("The passes"). So the walks' sums over atoms are zero by construction,
  and `ssxeri3`'s check is its blocks, assembled over the three centres,
  against `ssgeri3`'s contraction, which computes every centre. Computing
  the aux centre and one orbital centre and deriving the other, one set
  of tables instead of two, is neither built nor measured.
- **The host's one-electron and metric second derivatives do use
  translational invariance**, as its gradients do: S and T sum only the
  bra-bra block, V's operator derivatives come from the basis centres'.
- **The screen is the build's.** The explicit pass's cells and
  `ssxeri3`'s, in the cross terms' walk and the derivative J/K's, skip the
  shell pairs B's build dropped, the records' screen formed again at
  `[eri] schwarz_threshold`; a dropped pair's slots of X are zero.
  `steps/tests/device/hessian_device.rs` holds the Hessian at the default screen
  against the unscreened one, on the stretched water dimer whose default
  screen drops 8 shell pairs ("The bars").

### The passes

**On the host, on rayon**, in `fb-integrals-host`:

- `Σ D d²T`, `Σ D d²V`, `−Σ W d²S`, `Σ W d²(P|Q)` and V_nn's second
  derivative, each `3 n_atom × 3 n_atom`. These are
  `experimental/one_electron_hessians`' S, T, V and metric, moved onto
  the crate's own shells and Hermite tables as the gradients were.
- S^x, T^x and V^x **as matrices**, for a batch of atoms: `3 s` spherical
  `n_ao²` matrices written into pinned memory and uploaded. New: the
  gradients' pair maths, writing a pair's block instead of contracting
  it.
- M¹, the metric's first derivative uncontracted,
  `M¹[k][P][Q] = d(P|Q)/dA_k` with A the centre of P, `3 n_aux²`. Every
  M^x c and M^x d is two products with it.

**On the GPUs**, in `fb-integrals`, three calls of the manager:

1. **The explicit pass.** The gradient pass's second pass at the
   second-derivative kernel: Γ built a batch of aux rows at a time from
   c, d and the factors, and one launch per (la, lb, lP) class adding
   into the Hessian's accumulator. It reads the fitted pairs the
   gradient pass already left on the host, so it has no first pass and
   no fit of its own.
2. **The cross terms**, a walk over the aux atoms for each **batch of
   occupied columns** j. Exchange's Gram matrix `−2 Σ_ij r^xᵀ_ij r^y_ij`
   is a sum over the pairs, and L⁻¹ and M^x act on each pair's column
   alone, so a batch is R^x for every coordinate at the pairs (i, j) of
   its j, `3 n_atom n_aux n_occ` doubles a column. For aux atom B the
   uncontracted derivative kernel gives X = (∇_k m n|P) for B's rows,
   once a batch; with Y_ij = Σ_{m on A, n} C_mi C_nj X_mn,P and Z the
   same over every m, `T^x_ij = −(Y_ij + Y_ji) + [P on A] (Z_ij + Z_ji)`
   on those rows, for every atom A. Y_ji, the swapped half, goes through
   `U[m](P, i) = Σ_n X_mn,P C_ni`, formed once a block whatever A: each
   atom's is then one gemm of C's rows on A against it, where forming it
   per atom from X was `n_atom` times the arithmetic of Y (#2702). U is
   held over the walks, `3 n_ao n_aux n_occ` doubles a side, formed on a
   GPU's first walk, only where the ERI buffer holds it at no more walks
   than without it; else it is formed again every walk, which already
   paid at gly5 ("What a run measured"). After the walk M^x c is
   subtracted through M¹, one trsm by L covers the batch, `−2 rᵀ r` adds
   into exchange's Gram matrix and the batch's `2 r_jj` into t = L⁻¹ g.
   After the last batch Coulomb's `tᵀ t` is formed and both come down.
   The walks are `n_occ` over the batch's width, so X, X·C and, unheld,
   X·C_o are formed that many times.
   **Localized pairs** (`[df_hessian] cross_pair_threshold`, #2767): the
   Gram matrix is invariant under an orthogonal U of the occupied
   orbitals, and so is t, which reads only `d = 2 Σ_i c_ii` and
   `D = 2 C Cᵀ`. What turns is the factors, `C U`, and the store's two
   indices, `c′_ab = Σ_ij U_ia c_ij U_jb`. `df_hessian` localizes C_o by
   Pipek-Mezey on gpu0 and sorts the orbitals by their Mulliken
   centroids along the centroids' principal axis. Each batch then
   rotates its columns of the store on the device (the whole store
   streamed through, `n_aux n_occ³` multiply-adds a run), forms the
   fitted pair norms `‖Lᵀ c′_ab‖ = ‖L⁻¹ (ab|P)‖`, and keeps the rows a
   at or past τ for some b of the batch, b's own rows always, gathered
   into a contiguous block (#2774): `C U`'s columns and the rotated
   store's rows packed by the same list, a run of consecutive rows a
   copy, and a held `X C_o` read a run at a time. Y, Z, `X L` (unheld),
   `M^x c`, the trsm and the Gram product run over the gathered rows; X
   and `X C` stay whole. The rows dropped are a subset of the pairs
   under τ. The C++ tree batched atoms instead
   and walked again for every pair of atom batches, about `(n_atom / s)²
   / 2` walks at s atoms a batch (#2187).
3. **The derivative J/K**, J^(x) and K^(x) for a batch of atoms:
   `J^(x) = T^x d + T M⁻¹ (u^x − M^x d)` and exchange's analogue with
   c_ij (notes, section rhf-df), from the same uncontracted derivative
   blocks and B's rows. Its output is carried to the MO block
   `Cᵀ X C_o` before the next batch. A batch builds only what it reads:
   for an aux atom B in the batch its whole block, and Z
   (`Z_P,ln = Σ_i C_li c_P,in`) over B's rows, for the `[P on A]` terms;
   for every other B only the cells of the shell pairs with a shell on a
   batch atom, and the batch atoms' rows of X. Each atom A's terms with
   the derivative on an orbital centre contract over A's own rows of X,
   against C and then c for `[m on A]` and against Z over A's rows of C
   for `[l on A]`. Summed over the batches the walk's work is fixed
   however the atoms are split, but for its kernel's cells: each pair's
   twice, once for each shell's atom, and each block's whole once, about
   three walks at one atom a batch against one at a batch of every atom.
   Its launches are not fewer, and a launch of few cells costs about what
   a full one does, so a batch still costs about a walk's launches ("The
   atom batch's width"). A batch also repeats its pass over B's rows for
   `Σ_Q B_Q G_Q` (#2428).

The response part's own arithmetic is BLAS on gpu0: the MO carries, B as
one geam, one dgmm and one geam over a batch, and the closing products
over the occupied blocks.

### The solver

A preconditioned conjugate gradient from U = 0, every column of a batch
in lockstep, the preconditioner `(ε_a − ε_i)⁻¹`. Each sweep applies M
once to the columns still above the tolerance, by default a product
from the MO store's blocks ("The CPHF's product from the MO store"),
under `[mp2]` with `[hessian]` a pass over the explicit orbital
Hessian where the host holds it ("The explicit orbital Hessian"), else
one `build_jk` over their densities, and leaves the stopped columns
as they are. The
stopping rule is an absolute tolerance on each column's recurrence
residual norm; the true residual from one more product at the end is
returned and written (`hessian.json`'s `cphf`), not enforced, as in the
C++ tree. The host decides twice a sweep, as the C++ loop did: α needs
p·Mp before x and r move, and β the new r·s before the next direction.
Each decision is a turn's one joined read after that turn's last
enqueue, as the SCF's loop reads ([`gpu_layer.md`](gpu_layer.md), "The
runtime"). One read a sweep is the Chronopoulos–Gear form, which needs a
fifth `n_vir n_occ × 3 s` vector for Mp beside "What it holds"' four,
so it is not taken. The solver's vectors are carved from gpu0's step
scratch once a run, and every batch is solved in them.

The operator, its preconditioner and the solver are one type of
`fb-scf`, `Cphf` in `scf/gpu/src/cphf.rs`, which is no part of
`hessian_response`: `Cphf::new` declares the product's scratch and the
solver's for blocks of at most k columns, as `Pcg::new` declares the
solver's, and the system it carves solves any step's right-hand sides,
`hessian_response`'s batches and a Z-vector equation's one column alike.

**With `[eri] fp32_copy` the CPHF's early sweeps are fp32** (#2765,
#2188), as the DF-MP2 Z-vector's are ([`mp2_gradient.md`](mp2_gradient.md),
"The Z-vector"). Where a sweep's product is the fitted J/K pass,
`[scf.response] mo_store_product = false`, the products are
`build_jk`'s fp32 pass; where it is the MO store's, the default, they
are `EriManager::mo_rotation_product` in fp32: the store's blocks cast
to `f32` as they are staged, so the stream is half as many bytes and no
fp32 copy of the store is kept, the columns cast once a call, sgemms
and an ssymm over `(ab|Q)`'s staged triangle, and each aux batch's
`f32` sum folded into the fp64 fragment by the mixed-precision axpy,
the diagonal's term fp64; where it is the triangle's
(`explicit_orbital_hessian`, on by default where the host holds it), they
are `EriManager::orbital_hessian_product` in fp32 (#3027): the triangle
pass's `f32` form, the conventional ERI's fp32 pass's lines, its rows
cast to `f32` as they are staged into the ring, so the stream is half as
many bytes and no fp32 copy of the triangle is kept beside its `(n_vir
n_occ)² / 2` doubles on the host, the columns cast once on each GPU and
each row batch's `f32` products folded into the fp64 fragment. The
staging loop already copies every element, so the cast adds no pass
over the host's bytes, where an fp32 copy would add half the triangle,
1.14 GB at gly5 and about 16 GB at gly10, to the host cap the key's
refusal reads. The fp32 products are taken
while some column's recurrence residual is above `1e-7 ‖B^x‖` and the
tolerance, for at most half `[scf.response] max_iterations`; then the batch
restarts from U, `r = B − M U` by one fp64 product over every column, and
every later product, the true residuals' among them, is fp64
(`recipes/gpu/src/pcg.rs`, "fp32 sweeps, then fp64 from a restart").
What the solve stops on and the residuals it returns are the fp64
recurrence's, so the stationary forms' bound and every bar of "The bars"
are the fp64 solve's: the bound moves sweeps, never the result.
G(D_S^x)'s pass or product, which B reads at first order, stays fp64.
The key's other costs are its own and not the CPHF's: B's fp32 copy,
resident where B's rows are at 12 bytes an element against 8 and on
the host half again B, which neither store's product reads, and the
SCF's first turns in fp32 (`[scf] fp32_until`). The step's report line
gives the most fp32 sweeps a CPHF block
(`HessianResponseOutput::fp32_sweeps`). Why 1e-7, and what it buys at
gly5, is "fp32 early sweeps".

**The inner-outer recurrence** (#3190's, from #3192's verdict) is
`fb_recipes::pcg`'s flexible solve, `Solver::solve_flexible` over
`Pcg::flexible`'s layout (`recipes/gpu/src/pcg.rs`, "Flexible"; Notay,
SIAM J. Sci. Comput. 22, 1444 (2000)): an outer conjugate gradient on the
exact product from U = 0, Polak-Ribière β, a column dropped once its
recurrence residual is at or under the tolerance and one closing exact
product over every column for the true residuals; its preconditioner the
lockstep solve above from zero on a cheaper inner operator the caller
gives, under the floored `(ε_a − ε_i)⁻¹`, each column stopped at a fraction
of its outer residual's norm (1e-2 in the prototype,
`experimental/optimize_nuclear_hessian`, "Inner-outer"), its products in
the precision the caller asks. The outer reaches the tolerance by the
exact product whatever the inner operator screens or rounds away, and
both levels' sweeps and product-columns by precision come back
(`FlexibleCounts`), as the prototype counted them. The recipe is
operator-agnostic. The CPHF's is `fb-scf`'s `System::solve_inner_outer`
(`scf/gpu/src/cphf.rs`, over `Cphf::flexible`'s layout): the outer on
the MO store's exact fp64 product, `EriManager::mo_rotation_product`, the
inner on the kept exchange ("The kept exchange") in fp32, each inner
column stopped at 1e-2 of its outer residual's norm. `hessian_response`
takes it under `[scf.response] kept_pair_threshold` ("Config"): the SCF's
occupied orbitals localized on gpu0 by `df_hessian`'s Pipek-Mezey
(`steps/src/steps/hessian/pieces.rs`, `U = C_oᵀ S C_loc`), the kept
exchange's blocks built once from the MO store at τ, and every CPHF block
solved through them. The `B̃` the closing products read is the same
`B − (M U − B)`, the flexible solve leaving its closing residual vectors
where the plain one does. The report line counts the outer's exact fp64
product-columns and the inner's fp32 ones (`HessianResponseOutput::inner_outer`).

**Where it pays**, by #3192's verdict's count at gly5, a coordinate's
share, taking only the triangle's absence: against `[eri] fp32_copy`'s
restart on the store the inner-outer is 102.2 Gflop fp64 and 6.8 fp32
against 48.0 and 278.5, so it wins below a fp32-to-fp64 rate ratio of
about 5 (A100, H100, GH200) and loses above it (the RTX 3080's class);
against the store's fp64 solve (302 Gflop) it wins at every ratio,
measured 3.1× faster on the 3080 (62.2 s against 191.5 s, the harness's
run); against the triangle it loses wherever the triangle fits. So the
key is for runs past the triangle's host cap on fp64-strong cards, and
it is off by default.

**The step's gly5 row** (#4501), one run each on the RTX 3080 (CUDA, one
card, under its lock, back to back in one release build at revision
ead12978), `[scf]` with `[hessian]`, the SCF loaded, `[scf.response]
tolerance = 1e-6` and `explicit_orbital_hessian = false`, so the CPHF's
114 coordinates and the dipole's three columns in one block:

| `[scf.response]` | Outer sweeps | Exact fp64 product-columns | Inner fp32 product-columns | Largest true residual | `cphf` (s) |
|---|---|---|---|---|---|
| `kept_pair_threshold` absent (the store's fp64 solve) | 16 | — | 0 | 9.90e-7 | 201.0 |
| `kept_pair_threshold = 1e-4` | 4 | 469 | 1715 | 9.75e-7 | 63.2 |

So 3.2× faster on this card, as the harness's 191.5 s against 62.2 s
(`experimental/optimize_nuclear_hessian/README.md`, "Inner-outer"); the
kept exchange keeps 2125 of 3240 pairs, the harness's count, and the
localization and the blocks' build, outside the `response` scope, add
about 8 s of the step's 89 s (the harness's 7.5 s).

All `3 n_atom` coordinates are solved. Taking one atom's responses as
minus the others' would save three columns and make the sum rule over the
second index hold by construction, which gives up a check for little.

### What it holds

The batch axis of everything new is **atoms**: a batch of s atoms is
`3 s` coordinates. Per kind, with `n_mo = n_ao`, `n_vir = n_mo − n_occ`:

| What | Size, doubles | Where |
|---|---|---|
| The fitted pairs c | `n_aux n_occ²` | Host heap, `df_gradient`'s `Output`, read |
| The Hessian's accumulators and Gram products | `(3 n_atom)²` each | Device scratch on every GPU, each with its host end |
| M¹ | `3 n_aux²` | Device scratch, resident: O(N²) |
| The cross terms' batch of j occupied columns, t and exchange's Gram matrix | `3 n_atom n_aux n_occ j`, `3 n_atom n_aux`, `(3 n_atom)²` | The ERI buffer; one column at the least |
| One aux atom's X | `3 n_ao² n_blk`, `n_blk` the largest atom's aux count | The ERI buffer |
| The cross terms' U = X C_o, and one atom's T^x on B's rows | `n_ao n_blk n_occ`, or held over the walks `3 n_ao n_aux n_occ` a side; `n_blk n_occ j` | The ERI buffer; U held only where that costs no walk |
| A batch's AO stacks: J^(x), K^(x); S^x, h^x | `4 × 3 s n_ao²` | J^(x) and K^(x) in the ERI buffer, the derivative J/K's; S^x and h^x in device scratch on gpu0, with three stacks of pinned staging |
| The MO stacks S_po, F_po, G_po | `3 × n_mo n_occ 3 n_atom` | Host heap, whole; a batch on the device |
| Where the DF-MP2 Hessian's chain requests them: S^x, F^(x) and G(D^x) whole, `Cᵀ X C`, and U's frozen-active block | `3 × n_mo² 3 n_atom`, `n_frozen n_act 3 n_atom` | Host heap, whole, `HessianResponseOutput::stacks` and `frozen_active`; a batch carried in the AO stacks' space, no device or pinned byte added; none charged without `[mp2]` |
| Where the cubic's steps request them: S^x and `F^[x] = F^(x) + G(D^x)` whole, `Cᵀ X C` | `2 × n_mo² 3 n_atom` | Host heap, whole, `HessianResponseOutput::first_order`; carried as the DF-MP2 chain's stacks are, no device or pinned byte added |
| B, `B̃` and U | `3 × n_vir n_occ 3 n_atom` | Host heap, whole; each an `Output` |
| The closing products' P, Q and R, H_resp's host end; a batch's U, `B̃` and packed occupied blocks | `3 (3 n_atom)²`; `2 n_vir n_occ 3 s + 6 n_occ² 3 s` | Device scratch on gpu0, `response_hessian`'s own, its batch the widest within the Hessian's limit |
| A CPHF block's B and U, its `B̃`, and the solver's vectors, `b` coordinates and the last block's m moments' columns | `(2 + 1 + 4) × n_vir n_occ (b + m)`, `b = 3 s` but over the triangle ("The CPHF's column block") | Device scratch on gpu0, B, U and `B̃` with pinned staging |
| A response pass's left factors and sums, `k = 3 s + 3` | `k (n_ao n_occ + n_ao²)`; one sum, not k, with the products from the MO store and no whole stacks | Device scratch on gpu0; the ERI buffer holds the pass's aux batch beside them |

The stacks over every coordinate are O(N³) with a small constant: at 500
AOs, 60 occupied orbitals and 30 atoms one MO stack is 22 MB, at gly20
in cc-pVDZ about 1.4 GB. So they follow the rule for such tensors
([`memory.md`](memory.md), "Batched only"): whole on the host heap, a
batch on the device, and no size refused for them.

The DF-MP2 Hessian reads the first-order matrices whole
([`mp2_hessian.md`](mp2_hessian.md), "The first-order response"), so its
steps that read `hessian_response` request them of it, kept parts of its
request type ([`step.md`](step.md), "Demands and requests"), and
it keeps them too: S^x and F^(x) carried a second time, against C, from the
derivative J/K's AO stacks; G(D^x) at the total first-order density
`D^x = D_U^x − D_S^x`, one more `build_jk` a batch over the left factors
`2 C_v U − C_o S^x_oo` after its CPHF; and the frozen-active block of U
from them on the host. A plan with no such reader, `[scf]` with `[hessian]`'s among them, holds and computes what it did. Where they are
requested the stacks are among the step's files, and its load reads them
([`step_files.md`](step_files.md), "Files").

The cubic force constants' 2n + 1 form reads, for every coordinate, the
first-order Fock matrix `F^[x] = F^(x) + G(D^x)` and S^x in every MO
block, occ-occ, vir-occ and vir-vir. The cubic's steps that read them
request them of `hessian_response`, which keeps the two by the same
carries: S^x and F^(x) against C from the derivative
J/K's AO stacks, and G(D^x) from the same `build_jk` a batch after its
CPHF, added to F^(x) on the host, `HessianResponseOutput::first_order`.
No canonical condition is imposed, so F^[x]'s occupied and virtual
diagonal blocks hold the first-order orbital energies' block as it is.
On the vir-occ block it meets the CPHF, `F^[x]_ai − ε_i S^x_ai + (ε_a −
ε_i) U^x_ai = −r^x_ai` at the solve's residual `r^x = B^x − M U^x`, and
over the atoms of each axis F^[x] and S^x sum to zero. Off, the default,
the plan and the files are what they were; beside `[mp2]` with `[hessian]`, whose
stacks hold F^(x) and G(D^x) apart, it is refused.

The atom batch's widths come from `[eri] mem_per_gpu`, as the gradient
pass's do, and no new limit is added for them; the CPHF's block over the
triangle has a room of its own ("The CPHF's column block"). The atom
batch is the widest whose derivative J/K
run, and where the batch makes fitted passes (`[scf.response]
mo_store_product` off, or the whole stacks kept) its pass of `3 s`
response densities at one aux row, fit the ERI
buffer, which is the fastest ("The atom batch's width"), the cross terms' batch the widest run of occupied columns that
fits, and a response pass's aux width is the widest beside its
densities. The `eri` step makes the manager at the larger of that batch
and the cross terms', the batch's taken as the larger, device and
pinned each, of its derivative J/K run and its pass of `3 s` response
densities at one aux row (`EriManager::jk_least`), so its buffer and
staging hold all three and the batch widens with the limit. A buffer that holds no batch
of one atom, no pass of three densities at one aux shell, or no cross
terms' batch of one column, is refused when the step is budgeted,
`Unsupported` naming the key and its value.

With the key unset the widths are sized within the larger of the 2 GiB
default and the least the Hessian runs at: a derivative J/K run of one
atom and a cross terms' batch of one column. That is a function of the
plan, so the widths and accept or refuse still need no device, and a
plan whose batches 2 GiB holds is the plan it was. Past 2 GiB it raises
only the ERI buffer, which the device cap then admits or refuses as any
charge: the plan runs on a card with room for it and is refused by the
budget on one without. B's resident rows stay the remainder the cap
leaves ([`memory.md`](memory.md), "The final node"). The buffer is not
the remainder's: a width is a function of the step's own limit, never
of what is left ([`memory.md`](memory.md), "Batched only"), and `eri`
claims each GPU's remainder for B's rows. A set key keeps its refusal.

So with the key unset the ERI buffer is the larger of 2 GiB and the
plan's least, and a large molecule runs at the narrowest atom batch:
gly10 in cc-pVDZ / cc-pVDZ-JKFIT at one atom a batch. The unset key is
not widened from the card: "Batched only" takes no exception (#2428).
A one-atom batch builds only its own cells of the derivative J/K's
walk, and walks the aux atoms outside it in a few blocks, each launched
once a class and aux momentum over its rows (#2705, "The atom batch's
width").
`hessian_response` logs at `info`, once a run before its first batch,
the atoms a batch it chose, the batches, the bytes it was sized within and, short of
every atom, that a larger `[eri] mem_per_gpu` widens the batch and the
value that holds every atom in one (`HessianResponseOutput::batch`).

### Every GPU

- The explicit pass spans the GPUs as the gradient pass does: aux
  batches in equal runs, the accumulators summed on the host in GPU
  order.
- The cross terms' batches of occupied columns are independent, so they
  are dealt to the GPUs, at least one a GPU, each building its own blocks
  against its own L, C and M¹ crossing from gpu0 through the host. Every
  GPU's Gram matrix and t are summed onto gpu0 as a J/K pass's sums are,
  and Coulomb's `tᵀ t` is formed there.
- The derivative J/K's sums over B's rows (the fit's γ and `Cᵀ B_Q`, and
  `T M⁻¹ (u^x − M^x d)`) span the GPUs as a J/K pass does: every GPU
  contracts its share of the rows, its resident ones where they lie, and
  the partial sums are added onto gpu0 on the host in GPU order. Its walk
  over the aux atoms and the solves stay on gpu0, where the caller's
  scratch holds the records: dealing the atom batches would put the
  records on every GPU and still send every batch's G and stacks across.
  The walk's share does not warrant it (#2184): gly5's Hessian in
  cc-pVDZ / cc-pVDZ-JKFIT on two RTX A6000s, seeded, `sync_stages` on,
  one run, spent 13.2 s of `hessian_response`'s 95.8 s in the walk on
  gpu0 (14 %), its `walk` stage, against 0.4 s in the fit and 0.1 s in
  the sums over B's rows on both GPUs, and 80.1 s in the CPHF (84 %),
  which already spans them. Dealt evenly, the walk would save at most
  half its time, 7 % of the step, less every run's G and stacks
  crossing to gpu0, while the CPHF bounds the step.
- A response pass is a J/K pass: every GPU contracts its share of B's
  rows, and the sums are reduced onto gpu0, where the solver's vectors
  live. A product from the MO store is the same over the store's aux
  rows, its fragments the vir-occ and occ-occ blocks alone.

A run on one GPU is the same arithmetic.

### The explicit orbital Hessian

An option, `[scf.response] explicit_orbital_hessian` (#2491), on by
default under `[scf]` with `[hessian]` (#3556) and under `[mp2]` with
`[hessian]` (#2744) where the host holds it: the CPHF's product from the
orbital Hessian written out, in place of a pass over the fitted tensor
every sweep. With the diagonal left out,

```text
A_ai,bj = 4 (ai|bj) − (ab|ij) − (aj|bi),    (M U)_ai = (ε_a − ε_i) U_ai + (A U)_ai
```

eq. matvec's two-electron part, built once from the MO store's blocks
([`memory.md`](memory.md), "The MO store") and held as a slab of the
conventional ERI is ([`conventional_eri.md`](conventional_eri.md), "What
it holds", "The pass"). It is for the sizes whose triangle the host
holds, `(n_vir n_occ)² / 2` doubles, 2.29 GB at gly5 and about 32 GB at
gly10; past them the MO store's products, or the fitted pass, are the
paths a run takes.

- **The triangle, by the conventional slabs' packing.** `A` is
  symmetric, so the store is its lower triangle in packed rows, row `r`
  at `r (r + 1) / 2`, half of whole rows, and a product is the triangle
  pass's three lines a batch, `L x`, `Lᵀ x` and the symmetric square,
  through `conventional::pass` itself. The rows are the rotations in the
  order `r = i + n_occ a`, so a row block is one virtual orbital with
  every occupied one and a batch a run of virtual orbitals; U's columns,
  `a + n_vir i`, are transposed into that order on gpu0 before a pass and
  back after it.
- **Built a row batch at a time on every GPU** by
  `EriManager::orbital_hessian`: each GPU its run of row blocks cut by
  the triangle's area, a batch's rectangle zeroed and then, for each aux
  batch of the blocks streamed up, one gemm for `4 (ai|bj)` and two
  strided-batched gemms a virtual orbital for `(ab|ij)` and `(aj|bi)`,
  then down into the host triangle. About `1.5 n_aux (n_vir n_occ)²`
  multiply-adds, a third of one sweep of the fitted response pass over
  every coordinate. Nothing crosses between GPUs.
- **Passed, never resident.** `EriManager::orbital_hessian_product` is
  the triangle pass over every GPU's run of rows, each row streamed from
  the host through the GPU's ring in the manager's ERI buffer; U's
  columns cross from gpu0 as a J/K pass's densities do and the products
  are summed onto gpu0 by the pass's reduce, where the solver's vectors
  live. No row is resident: a GPU's remainder is `eri`'s, for B's rows
  ([`memory.md`](memory.md), "The final node"), and a pass streams the
  2.29 GB of gly5's triangle in about the time it computes (the table in
  "What a run measured").
- **The CPHF in blocks of its own.** A product streams the triangle
  once for every run of columns the ERI buffer holds, so the CPHF over
  it solves a block of coordinates wider than the atom batch where its
  own room holds one ("The CPHF's column block").
- **The widths are the ERI buffer's.** Each call picks the widest
  rectangle whose tenants at one aux row, or one column, fit half the
  buffer and its staging, then the widest aux batch, or run of columns,
  beside it; `eri` makes the manager at least at
  `EriManager::orbital_hessian_least`, a row block's rectangle, and at
  the MO store's build (`EriManager::mo_store_least`), so the plan holds
  both whatever `[eri] mem_per_gpu` says.
- **G(D_S^x) is not the triangle's.** Its product is the whole
  `n_ao × n_occ` block the closing products read, not the vir-occ block
  the triangle holds: it is the MO store's occ-occ and vir-occ products
  with `[scf.response] mo_store_product` (the default), else one fitted pass
  a batch ("The CPHF's product from the MO store").
- **The default.** A product from the MO store contracts every aux
  row, about `n_aux (n_vir² n_occ + 3 n_vir n_occ²)` a column, where one
  over the triangle does `(n_vir n_occ)²`, `n_aux (1 / n_occ + 3 /
  n_vir)` times fewer (41.9 at gly5's and at gly10's, 42 at gly3's 1163
  aux functions, 50 occupied and 187 virtual), and streams the triangle,
  350 MB at gly3 and 2.29 GB at gly5, once a sweep for every column; its
  build is about `1.5 n_aux` such columns, once, so it pays once a run
  makes more than `1.5 n_aux / 40.9` product columns, about 68 at gly5,
  where one atom's three columns over 12 sweeps already make 39. Under
  `[mp2]` with `[hessian]` the CPHF stops at 1e-10
  ([`mp2_hessian.md`](mp2_hessian.md), "The bars"), in half again the
  sweeps of this Hessian's 1e-6, and the triangle's lead is the wider.
  So with the key unset under `[hessian]`, the SCF's or MP2's, setup
  turns it on where the triangle and the MO store fit the host cap
  together, the count the key's own refusal reads, and off elsewhere,
  the products then the store's; under `[cubic]` alone it stays off. A
  plan the host cap refuses with it on is refused, naming the two keys
  that take the fitted passes off, as the store's is ("The CPHF's
  product from the MO store"), or, with `mo_store_product` off, naming
  this key alone, the triangle's bytes and the store's (#3586). Setup
  reads the whole cap, not what the rest of the plan leaves: it decides
  before the plan, whose other host charges exist only at the budget,
  and a refusal is never planned again ([`step.md`](step.md), "Planning
  is one pass"), so a cap that holds the two but not the rest is that
  refusal. gly5's run before and after is in "What
  a run measured", gly3's `cphf` scope in
  [`mp2_hessian.md`](mp2_hessian.md), "What a run measured".
- **What the plan refuses and reports.** With the key set, the triangle
  and the MO store it is built from past the host cap, `Unsupported`
  naming the key, each one's bytes and the cap's, in budget mode; the MO store's own refusals
  besides. `hessian_response` logs the triangle's bytes and the build's
  aux batch once it is built, its report line says the products were
  the store's, and its time is the step's `orbital Hessian` scope.

The store does not depend on what built it. Under `[eri] mode =
"conventional"` it would be built from the packed `(mn|ls)` slabs, where
it always fits beside them (`n_vir n_occ ≤ n_ao² / 4`); that build waits
for a Hessian in that mode, and the product and the solver do not change
for it.

### The CPHF's column block

The CPHF solves its columns in lockstep, and over the explicit orbital
Hessian's triangle a product streams the whole triangle from the host
for each run of columns the ERI buffer holds, whatever their count. So
the CPHF's width is its own, not the atom batch's (#3557): the atom
batch is sized by the derivative J/K's run in the ERI buffer ("The atom
batch's width"), one atom at gly10, and a CPHF of one atom's three
columns would stream the 32.2 GB triangle 73 times a sweep.

- **Where it is wider than the batch.** Over the triangle
  (`[scf.response] explicit_orbital_hessian` on) with no fitted pass,
  that is with `mo_store_product` on and no whole stack requested
  ("What it holds"). Everywhere else the block is the batch's `3 s`
  coordinates and the step runs as it did: the MO store's products and
  the fitted passes cost by the column at any width (#2718's 17- and
  38-atom runs), and the plan is unchanged.
- **Its room is its own.** The block is the widest of `3 s` to `3
  n_atom` coordinates whose tenants on gpu0 add at most 512 MiB, device
  and pinned each, to the step's scratch at the batch's block: a block's
  B and U, the solver's four vectors, `B̃`'s device block, each `n_vir
  n_occ` a column, and their pinned staging, read off the step's one
  layout (`fb_core_gpu::budget::widest`, [`memory.md`](memory.md),
  "Adaptive widths"). A fixed constant, as a step limit is by default
  ([`memory.md`](memory.md), "Batched only"), never what the card leaves,
  and not `[eri] mem_per_gpu`, which sizes the ERI buffer beside it:
  gly10's buffer is 5.32 GiB at one atom, and a block sized within that
  would take the 3080's 7 GiB plan past its cap. The product's own
  staging is the ERI buffer's, whose widths the triangle pass picks a
  call at a time ("The explicit orbital Hessian").
- **B moves to the host first; the contractions do not move.** With a
  wider block every batch's G and B run first, B and G_po landing on
  the host heap where they already live whole; then the CPHF a block at
  a time, each block's B uploaded from the heap, U and `B̃` brought back
  to it, the moments' columns beside the last block's coordinates. The
  closing products are `response_hessian`'s, over the heap's whole U and
  `B̃`, and do not see the block. G(D^x), which the DF-MP2 Hessian's
  chain and the cubic request a batch at a time beside its CPHF, needs a
  fitted pass, so a plan requesting it keeps the batch's block; a third
  loop that carries it after a wide block's solve is not built.
- **What it reports.** The step's line of widths names the block and the
  blocks where it is wider than the batch, and its report line the block
  and the products over the triangle, each one pass of it where the ERI
  buffer holds the block's columns.
- **By the count at gly10** (cc-pVDZ / cc-pVDZ-JKFIT, the RTX 3080's 7
  GiB plan, `n_vir n_occ` 89,745): a block of 109 coordinates, three
  blocks, 109, 109 and 1 with the moments' three, about 5 MB of device
  scratch a column. At gly5's 17 products a block that is about 51
  streams of the triangle, about 190 s at 8.5 GB/s, against 73 × 17 =
  1,241 and 4,700 s at one atom's block; the products' 45 TFLOP, about
  105 s at the card's 435 GFLOP/s fp64 gemm rate (a 6144³ dgemm,
  #3561), are then the smaller part, the streams the larger. That
  holds where a product's columns stream once: the ERI buffer's 505 MiB
  of pinned staging holds about 170 columns' two `n_vir n_occ` vectors
  beside the triangle pass's ring, more than the block's 112. Not
  measured: gly10 does not finish inside the cap on this card
  ("What a run measured").

### The CPHF's product from the MO store

`[scf.response] mo_store_product`, on by default where the store fits
(#2483): the CPHF's product
and G(D_S^x) contracted from the MO store's blocks
([`memory.md`](memory.md), "The MO store"), only the blocks the
response reads, in place of a J/K pass over the fitted tensor that forms
each density's whole `n_ao²` J and K. eq. matvec's two-electron part,
with `D_U`'s vir-occ block `2 U`:

```text
γ_Q      = Σ_bj (bj|Q) U_bj
(M U)_ai = (ε_a − ε_i) U_ai + 4 Σ_Q (ai|Q) γ_Q
           − Σ_Q [(ab|Q) U (ij|Q)]_ai − Σ_Q [(aj|Q) Uᵀ (bi|Q)]_ai
```

and for `D_S^x = 2 C_o S^x_oo C_oᵀ`, occ-occ, at `T = S^x_oo`, the whole
of `G_po = Cᵀ G C_o` from the `(ij|Q)` and `(ai|Q)` blocks alone, p
occupied or virtual:

```text
G_pi = 2 Σ_Q (pi|Q) Σ_kl (kl|Q) T_kl − Σ_Q [(pk|Q) T (li|Q)]_pi
```

- **The count.** A column of `M U` is about `n_aux (n_vir² n_occ +
  3 n_vir n_occ²)` multiply-adds, `(ab|Q) U` the large term; a fitted
  pass's two gemm stages, `Y_Q = B_Q L` and the K products, are
  `3 n_aux n_ao² n_occ` a density. At gly5 (379 AOs, 80 occupied, 299
  virtual) that is 0.37 of them, and nothing `n_ao²` is formed, staged
  or reduced.
- **Batched over aux rows on every GPU** by `EriManager`'s
  `mo_rotation_product` and `mo_occupied_product`: each GPU an equal run
  of the aux rows, a batch at a time streamed from the host through the
  ERI buffer and its staging, `(ij|Q)` unpacked to squares on the host,
  `(ab|Q)`'s packed rows laid as the upper triangle of a square and
  mirrored on the GPU; per row one gemm for `(ab|Q) U` over every column
  and strided-batched gemms for the rest, per batch two gemms for J. The
  columns cross from gpu0 and the fragments are reduced onto it as a J/K
  pass's are; gpu0's fragment starts at the diagonal's product. No MO
  row is resident: `eri` keeps each GPU's remainder for B's rows.
- **The widths are the ERI buffer's.** A call takes the most columns
  whose tenants at one aux row fit half the buffer and its staging, then
  the widest aux batch beside them; `eri` makes the manager at least at
  `EriManager::mo_product_least`, one column at one row.
- **What keeps the fitted pass.** The key off; the whole stacks or the
  first-order Fock matrix a reader requests ("What it holds": G(D^x) whole needs the vir-vir
  block of G, which the store's products do not form); `Cphf`'s Z-vector
  callers, which have no store; and the SCF's own passes. So `build_jk`'s
  `Density::Shared` form stays. With `explicit_orbital_hessian` the
  sweeps' products are the triangle's, and G(D_S^x) is the store's.
- **What the plan charges.** The key plans the MO store's build in
  `mo_store`, one more packed B on the host heap, and no new device byte:
  the products' tenants are the ERI buffer's, and `hessian_response`'s
  scratch is one `n_ao²` sum where the fitted pass keeps one a density
  ("The atom batch's width").
- **Past the host cap the plan is refused, by name.** The store is on
  the host heap, and a plan the budget refuses over the host cap
  (`Allocation`, the ledger's `over_host`) with the store for this key
  is refused at planning time: `fb_steps::run` puts on the refusal the
  key, the store's bytes with its build's chunk and the host cap, and
  that `mo_store_product = false` takes the fitted passes (with
  `explicit_orbital_hessian = false` beside it where that key is on, its
  default under `[hessian]` where the host holds it, the triangle being
  built from the store, "The explicit orbital Hessian"). Nothing is planned again: the key is
  a plain boolean, true by default, and a default may refuse
  ([`step.md`](step.md), "Planning is one pass"). A device
  cap's refusal is not the store's: it reaches the user as it is,
  naming the device cap.

### The kept exchange

The inner operator of the inner-outer CPHF (#3190, #3192's verdict,
`experimental/optimize_nuclear_hessian/README.md`, "Inner-outer"): eq.
matvec with its exchange kept only for the localized occupied pairs whose
fitted norm is at or past τ, applied in fp32, so an inner sweep costs a
fraction of the store's exact product (#3559). `U` is the caller's
occupied rotation, `C_o U` the Pipek-Mezey orbitals:

```text
(ij|Q)~    = (Uᵀ (ij|Q) U)_ij,  (ai|Q)~ = Σ_k (ak|Q) U_ki
kept       = { i ≥ j : ‖(ij|Q)~‖ over Q ≥ τ }
K_ij[a, b] = Σ_Q (ab|Q) (ij|Q)~ + (aj|Q)~ (bi|Q)~        K_ji = K_ijᵀ
Ã x        = (ε_a − ε_i) ∘ x + 4 B (Bᵀ x) − [Σ_kept K_ij (x U)_j] Uᵀ
```

B the store's `(ai|Q)`. At τ = 0 every pair is kept and `Ã` is `M`; past
it the dropped pairs are the screening's error, 1.1e-5 to 2.1e-5 of
`‖M b‖` at τ = 1e-4 on gly5 on B's first four columns (#3190's run, the
harness's own build), and 2.1e-5 to 3.3e-5 on the dipole's and the
quadrupole's xx right-hand sides at the localization step's Pipek-Mezey
U (#4501, `fb-scf`'s `cphf_device.rs`). That case's bar is by analysis
from its own blocks: the dropped pairs' `Σ ‖K_ij‖_F (‖x̃_j‖ + ‖x̃_i‖)`,
`x̃ = b U`, by the triangle inequality (the pair norm `‖(ij|Q)~‖` bounds
`(ab|ij)` but not `(aj|bi)`, so the blocks' own norms are taken, from one
τ = 0 build), plus the kept part's `f32` rounding at its dot lengths
times `u_f32` on the norms of its terms. It is rigorous and loose, 0.14
to 0.19 against the measured 2e-5 to 3e-5: the worst-case rounding term
dominates it.

- **Two calls of `EriManager`.** `kept_exchange_blocks` takes the norms
  on gpu0 (each aux batch's `(ij|Q)` squares turned by two
  strided-batched gemms and read back) and returns the kept pairs and
  every pair's norm (`KeptExchange`); then each GPU builds its run of
  the kept pairs, a batch of pairs against every aux row streamed from
  the host store a batch at a time: the pairs' localized rows by one
  gemm against their selector `vec(U_i U_jᵀ)`, `(ab|ij)` by one gemm
  over the batch's `(ab|Q)` squares, `(aj|bi)` one gemm a pair over
  `(ai|Q) U`, the fp64 sums cast to `f32` once. `kept_exchange_product`
  applies `Ã`: the columns cast once, Coulomb two sgemms over the GPU's
  `(ai|Q)` rows in `f32`, the exchange one sgemm an ordered kept pair
  over every column at once, the turns strided-batched sgemms, the
  diagonal fp64; the columns cross from gpu0 and the fragments are
  reduced onto it, as the store's products' are.
- **What the caller holds.** One device buffer a GPU,
  `EriManager::kept_exchange_len` `f32` elements: U, the GPU's run of
  the aux rows of `(ai|Q)` and its run of the kept pairs' blocks,
  `n_vir²` a pair ([`memory.md`](memory.md), "Batched only"). The pair
  count is known only after the norms, and the plan is made once, before
  them ([`step.md`](step.md), "Planning is one pass"), so it holds the
  pairs a caller caps them at, else the all-pairs bound; a buffer under
  the run the norms keep is refused, `Unsupported`, before any block is
  built. At
  gly5 the blocks are 0.76 GB for 2125 of 3240 pairs, against the fp32
  triangle's 1.14 GB; at gly10 at most 7.4 GB, against the triangle's
  32.2 GB.
- **The widths are the ERI buffer's.** The build takes the most pairs
  whose fp64 sums and selector at one aux row fit half the buffer and
  its staging, then the widest aux batch beside them; the product the
  most columns; `EriManager::kept_exchange_least` is one pair at one row
  and one column, which a plan that calls them hands `eri` as its
  demand.
- **The bar.** The product is the screened operator's within `f32`'s
  rounding of its two-electron part's sum of magnitudes, and at τ = 0
  the store's fp64 product within it (the harness saw 5.3e-8 to 1.6e-7
  relative on gly5).
- **Its caller.** `hessian_response` under `[scf.response]
  kept_pair_threshold`: the localization is `df_hessian`'s Pipek-Mezey
  `C_o ↦ U`, the buffers are the step's scratch on each GPU at
  `[scf.response] max_kept_pairs` pairs, absent the all-pairs bound,
  `EriManager::kept_exchange_least` is its demand of `eri`, and the
  solve is the inner-outer ("The solver"). A plan whose device cap the
  buffers pass is refused, its context naming the key and each GPU's
  bytes; a run whose norms keep more pairs than the key is refused, its
  context naming it. The cap is the user's: the norms need the store and
  U on a GPU, so no plan can know the count. gly10's buffer at the 7.4
  GB of blocks τ = 1e-4 keeps at most, 8.7 GB with its `(ai|Q)` rows,
  fits a 16 GiB card beside the rest of the plan, where its 17.5 GB at
  every pair does not.

## The Hessian's landing

### Config

`[scf]` with `[hessian]` is the chain to the SCF, then the gradient,
then the Hessian. The gradient comes first for two reasons: its pass
leaves the fitted pairs and W, which the explicit part reads, and its
largest component says whether the frequencies are those of a stationary
point. A multiplicity above 1 is refused in setup, as the gradient
refuses it. An optional `[hessian]` table, the `hessian` step's:

| Key | Default | Meaning |
|---|---|---|
| `terms` | `false` | Write the five terms beside their sum, with Coulomb and exchange apart: the `hessian` step requests the terms apart of `df_hessian` and of `df_gradient`, whose split W the explicit part then reads; `[gradient] terms` keeps its own value |
| `first_order_fock` | none | No key: refused by name, `InvalidConfig`. The cubic's steps request S^x and `F^[x] = F^(x) + G(D^x)` whole in the MO basis, every block, of `hessian_response` ("What it holds"), one more fitted J/K pass a batch, and no other plan keeps them |

The CPHF's keys are `hessian_response`'s, in `[scf.response]`, the step
being bound to the SCF's solution. The table tunes and plans nothing: it
is read where the response is planned, under `[scf]` with `[hessian]`, `[cubic]` and
`[mp2]` with `[hessian]`, and refused elsewhere:

| Key | Default | Meaning |
|---|---|---|
| `tolerance` | `1e-6` | The CPHF's absolute tolerance on each column's residual norm, the coordinates' and the dipole's; above 0. The response term and the dipole derivative read U in forms stationary in the solves, so the default is set from their second-order bound ("The bars"). A reader of the response may request a tighter ceiling, which lowers the default to it, a set value kept: 1e-10 under the cubic and the DF-MP2 Hessian ([`step.md`](step.md), "Demands and requests") |
| `max_iterations` | `100` | The most sweeps a CPHF block takes; a column still above the tolerance fails the run, naming the step |
| `moment_derivatives` | `1` | The highest order of the moments whose nuclear derivatives `hessian` forms, 1 to 3: the dipole's alone, then the quadrupole's and the octupole's too, written to `hessian.json` ("Intensities") |
| `explicit_orbital_hessian` | unset | The CPHF's product a pass over the explicit orbital Hessian's triangle, built once from the MO store, in place of a pass over the fitted tensor ("The explicit orbital Hessian"); `true` the plan refuses the store past the host cap, `false` the products are `mo_store_product`'s. Unset, under `[hessian]`, the SCF's or MP2's, on where the triangle and the store fit the host cap, else off; off under `[cubic]` alone |
| `mo_store_product` | `true` | The CPHF's products and G(D_S^x) from the MO store's blocks, only the vir-occ and occ-occ blocks the response reads ("The CPHF's product from the MO store"); a plan the host cap refuses with the store is refused, naming the key, the store's bytes and the cap. `false` a J/K pass over the fitted tensor |
| `kept_pair_threshold` | absent | τ: each CPHF block solved by the inner-outer recurrence, the outer on the MO store's exact fp64 product and the inner on the kept exchange of the Pipek-Mezey occupied pairs whose fitted norm reaches τ, in fp32 ("The solver", "The kept exchange"); its blocks held on each GPU at `max_kept_pairs` pairs, a plan past the device cap refused naming the key and their bytes. Absent, off. Not positive and finite, or beside `explicit_orbital_hessian = true` or `mo_store_product = false`, `InvalidConfig` naming both keys; set, an unset `explicit_orbital_hessian` is off. `[eri] fp32_copy` leaves its outer fp64. It pays past the triangle's host cap on fp64-strong cards ("The solver") |
| `max_kept_pairs` | absent | The most occupied pairs the kept exchange holds: the plan holds each GPU's blocks at this many, absent or past `n_occ (n_occ + 1) / 2` at that all-pairs bound, and a run whose norms keep more is refused, `Unsupported`, naming the key ("The kept exchange"). 0, or without `kept_pair_threshold`, `InvalidConfig` |

The one-electron store's bytes are `hessian_shell`'s, in
`[hessian_shell]`, a tuning table as `[scf.response]` is:

| Key | Default | Meaning |
|---|---|---|
| `one_electron_bytes` | unset | The most bytes of the one-electron second derivatives held at once: past it they are built and contracted a run of atoms at a time, each run within it; and of S's, T's and V's first derivatives: past it `hessian_response` builds them a batch at a time ("The one-electron store"). Unset, the whole store is held when it fits the host cap, and otherwise the runs are of 256 MiB |

The cross terms' screen is `df_hessian`'s, in `[df_hessian]`, a tuning
table too, read where the SCF's, MP2's or the CASSCF's Hessian is planned;
beside `[mp2]` or `[casscf]` the key is refused,
`InvalidConfig`, their cross terms taking every pair; beside `[cubic]` the key is
refused, `Unsupported`, the first-order stores taking every pair
([`cubic.md`](cubic.md), "Config"):

| Key | Default | Meaning |
|---|---|---|
| `cross_pair_threshold` | absent | τ: `df_hessian`'s cross terms over Pipek-Mezey orbitals, each batch over the rows with a pair whose fitted norm `‖L⁻¹ (ij\|P)‖` reaches τ, the rest dropped ("The passes", item 2). Absent, every pair in the canonical orbitals: no τ holds a bar on every molecule, since the dropped pairs' sum grows with the molecule's length, and nothing bounds it from the pair norms ("The bars"). Not positive and finite, `InvalidConfig` |

Each of these keys under `[hessian]`, where it was, is refused by name
at its line, `InvalidConfig`, the message saying where it went:
`[hessian] tolerance is now [scf.response] tolerance`,
`[hessian] cross_pair_threshold is now [df_hessian] cross_pair_threshold`.

`[scf]`, `[eri]` and `[gradient]` keep their defaults.
`examples/hessian.toml` runs it on water.

### Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

Six steps of `fb-steps` after `gradient`'s four:

```text
scf ─┬─ densities ─┬─ one_electron_gradient ─┐
     │             └─ one_electron_hessian ──┼───────────────┐
     ├─ mo_store ┄┬┄ df_gradient ────────────┼─ gradient ──┐ │
     │            │        └─ df_hessian ────┼─────────────┤ │
     │            └┄ hessian_response ───────┘             ├─┴─ hessian
     └─────────────────────────────────────────────────────┘

df_hessian reads densities too: its pair's D

┄ an optional read: an edge where mo_store is planned

hessian_shell ─┬─ one_electron_hessian    (beside the SCF, and densities)
               ├─ df_hessian
               ├─ hessian_response
               ├┄ one_electron_gradient   (an optional read: its first derivatives)
               └┄ gradient                (an optional read: its M¹)
```

- **`hessian_shell`**, a host step with no lock that reads nothing, so
  it runs beside the SCF: the one-electron second and first derivatives
  and M¹ uncontracted, by shell pair ("The one-electron store").
- **`mo_store`**, on every GPU under the manager's lock: the MO store
  ([`memory.md`](memory.md), "The MO store"), planned exactly where it
  is wanted: `hessian_response`'s options, `[scf.response] mo_store_product`
  (the default) or `explicit_orbital_hessian`, or `[mo_store]` writing
  or loading it. `df_gradient` and `hessian_response` read it as
  `Option<MoStoreStep>`, an optional read
  ([`step.md`](step.md), "Reads and the optional read"): an edge
  where it is planned and nothing where it is not. Where it is,
  `df_gradient` takes A and u from its occupied block and runs no pass
  one ([`gradient.md`](gradient.md), "Steps").
- **`one_electron_hessian`**, a host step with no lock,
  `OneElectronHessian<Scf>` ([`derivatives.md`](derivatives.md), "The
  Hessian's steps"): the four one-electron terms' second derivatives
  and V_nn's, on the host pool, each of `hessian_shell`'s stores
  contracted with `densities`' D or W
  (`HessianLayout`'s `contract_invariant` and `contract_potential_en`),
  and `fb_basis::molecule`'s `nuclear_repulsion_hessian`, beside its
  gradient: `fb_integrals_host::df_hessian::one_electron_terms`. It
  computes no integral.
- **`df_hessian`**, on every GPU under the manager's lock: the explicit
  pass and the cross terms. It reads `df_gradient`'s pairs and W, and
  M¹ gathered from `hessian_shell`'s store, bitwise the matrix the
  cross terms took when they built it (#2679); the store always holds
  M¹ where the step runs, since only its first derivatives past the
  host cap refuse the plan ("The one-electron store"). It leaves the three-center and cross-term parts of E_J^xy and E_x^xy on
  the host. It is `DfHessian<Scf>` ([`derivatives.md`](derivatives.md), "The Hessian's
  steps"): the generic body gathers M¹ and makes the one
  `fb_integrals::EriManager::hessian` call; the SCF's hook gives the
  pair `(d, D)` at `densities`' D and the pairs' store twice, or
  localized under `[df_hessian] cross_pair_threshold`. `DfHessian<Mp2>`
  is the same body over MP2's hook ([`mp2_hessian.md`](mp2_hessian.md),
  "Steps").
- **`hessian_response`**, on every GPU under the manager's lock: the
  MO stacks inside the run's one derivative J/K call, S^x, h^x and M¹
  gathered from `hessian_shell`'s store, then the right-hand sides a
  batch of atoms at a time and the CPHF, each a phase of
  `fb_scf::hessian_response::ResponseTenants` (`stacks`, `moments` and
  `solve`) over the step's scratch, laid out by `ResponseSpans`; the step
  reads the MO store, builds the explicit orbital Hessian and writes the
  files. Its `Output` is U, B and `B̃` on the host heap, the MO stacks
  over every coordinate, each column's true residual, the most sweeps a
  batch took, the J/K passes and the atoms a batch; with `[scf.response]
  explicit_orbital_hessian`, the explicit orbital Hessian's triangle,
  built from `mo_store`'s blocks before the first batch. U is an `Output`
  for its file, `orbital_response.npy`, and `B̃` for
  `cphf_stationary_right_hand_side.npy`, so a loaded response gives
  `response_hessian` what a run does; the moments' derivatives read
  `moment_response`.
- **`response_hessian`**, on gpu0 under its lock (`[scf.response_hessian]`,
  `load` and `write`): stage 4 of the response part, the SCF's own step
  ([`derivatives.md`](derivatives.md), "The Hessian's steps"), the
  closing products over `hessian_response`'s U, `B̃` and MO stacks, a
  column batch of atoms then each row batch against it, and `H_resp = R
  + Rᵀ`, in scratch of its own laid out by
  `fb_scf::hessian_response::ProductSpans`, its batch the widest within
  the Hessian's limit. It reads `scf` and `hessian_response`, and only
  `hessian` reads it. Its `Output` is H_resp, its file
  `response_hessian.npy`.
- **`hessian`**, on gpu0 under its lock: `Σ W d²(P|Q)` in the host pool at each W, the
  five terms, the response part `response_hessian`'s, their sum, its asymmetry and its symmetrized form; the
  dipole derivative from U ("Intensities"); then the harmonic analysis
  with the IR intensities, whose one `3 n_atom` eigensolve is gpu0's.
  The host terms are `fb_integrals_host::df_hessian`'s (`sum`,
  `symmetrize`, `sum_rule`, `moment_derivative`), the analysis
  `fb_recipes::harmonic`'s. It is `Hessian<Scf>`
  ([`derivatives.md`](derivatives.md), "The Hessian's steps"): the one
  sum over the method's hook, `HessianHook`, the SCF's the five terms
  and the moments' derivatives; `Hessian<Mp2>` is the same body over
  MP2's hook ([`mp2_hessian.md`](mp2_hessian.md), "Steps").

### The one-electron store

`∂²S`, `∂²T` and `∂²V` depend on the basis and the geometry alone, so
they are held uncontracted, in a sparse store `hessian_shell` builds
while the SCF runs, and `one_electron_hessian` contracts it after: a dot
of each shell pair's block with the same block of D or W. Dense they
would be `(3 n_atom)²` matrices of `n_ao²`, 14.9 GB an operator at gly5,
so the store holds only what the structure leaves
(`fb-integrals-host`'s `hessian_store`, whose `HessianLayout` lays it
out), in the spherical basis, over the shell pairs `a ≥ b` the
gradients' driver walks:

| Operator | A shell pair on atoms A, B holds |
|---|---|
| S, T | A ≠ B: the 6 bra-bra second derivatives, each an `nsph_a × nsph_b` block; the ket-ket block is the same and both mixed ones its negative ("What the gradient's rules become"). A = B: nothing. No pair is screened |
| V | for every nucleus C, the 21 second derivatives by the two basis centers (bra-bra and ket-ket on `k <= l`, bra-ket on every `k, l`); C's own motion is minus the bra's and the ket's together, applied as the store is contracted. Only V's kept pairs |

**V's kept pairs.** Every element of a pair carries its Gaussian product
prefactor `exp(−μ R_AB²)`, whichever nucleus it is differentiated by, so
one bound drops the pair's whole row of nuclei; the operator falls off
with the nucleus's distance only as `1/R³` at second order, which drops
nothing, so there is no per-(pair, nucleus) map. The bound is
`Z_max Σ |c_a c_b| (2π / p) exp(−μ R_AB²) (2 max(a, b) + l_a + l_b)²`
over the pair's primitive pairs, times its elements over the nuclei and
its weight in the contraction: the Coulomb factor at its largest and an
exponent factor per derivative order, a first-order estimate, not a
proven bound. Not the ERI's Schwarz list: a point charge has no finite
self-energy to pair with `√(mn|mn)`. A pair under
`POTENTIAL_PAIR_BOUND`, 1e-14, holds nothing: the Hessian's 1e-7 bar on
each term ("The bars") over the `4 max |D|` a dropped bound reaches an
entry through (the nucleus-nucleus block sums four blocks; `|D| <= 2`),
over the at most 10⁶ pairs dropped at the molecules a host holds, a
tenth of it. No config key sets it. `HessianLayout::dropped_bound` sums
the dropped pairs' bounds, and the step logs it at `info` with the kept
and total pairs and the store's bytes, as `EriManager::dropped_bound` is
for B.

**The first derivatives** are the same store's, built beside the second
by the same step on the same walk, and read by `hessian_response`, which
gathers a run of atoms' S^x, T^x and V^x matrices and M¹ from them and
computes no first-derivative integral (#2586). Each block is spherical,
`nsph_a × nsph_b`:

| Operator | A shell pair holds |
|---|---|
| S, T | A ≠ B: the 3 bra derivatives; the ket's are their negatives. A = B: nothing. At half the second derivatives' offset |
| V | at V's kept pairs, `6 + 3 n_atom` blocks: the bra's 3 and the ket's 3 summed over the nuclei (the functions' part), then for every nucleus C its own 3, minus the bra's and the ket's by C alone (the operator's part) |
| (P\|Q) | every aux shell pair `a ≥ b`, one atom or two: M¹'s 3 blocks, the derivative by P's center; the rest is the negated mirror (`df_metric_hessian::metric_first_into`) |

V's first derivatives keep **V's map**: a first derivative takes one
exponent factor where the second takes two, so its bound is the
smaller, and an element a dropped pair leaves out of a gathered matrix
is at most that pair's bound, so at most `dropped_bound`. S's, T's and
M¹'s gathered matrices are bitwise the ones `one_electron_derivative`
and `metric_derivative_into` build, each block the same arithmetic; V's
are to the rounding of its three parts' sum, taken in the solid
harmonics here and in the Cartesian blocks there. Those direct builds
stay, what the gathers are held to (`integrals/host/tests/host/hessian_store.rs`).

**The gradient's steps read it** where the plan holds it, each an
optional read, `Option<HessianShellStep>` ([`step.md`](step.md),
"Reads and the optional read"): `one_electron_gradient` contracts S's,
T's and V's first derivatives with W and D
(`HessianLayout::contract_invariant_first`,
`contract_potential_en_first`) and `gradient` M¹ with each W of the
pass (`df_metric_hessian::metric_first_contract`), each a dot of a
block with the same block of the matrix on the contracted forms'
driver, so no first-derivative integral is computed twice in a
Hessian's run (#2678). Where the store holds no first derivatives past
the cap, `one_electron_gradient` computes its own, as it does in a
gradient alone, which plans no `hessian_shell`: its graph and its bytes
are unchanged. The contractions are the contracted forms
`overlap_gradient`, `kinetic_gradient`, `potential_en_gradient` and
`metric_gradient` to the rounding of the same terms summed in another
order, `2 n u G` with `G = 2 max |M| Σ |X|` over the store, V's less
its dropped pairs, at most `max |D|` times `dropped_bound`; those
contracted forms stay, what the contractions are held to.

**Where it lives.** On the host heap, the step's `Output` with its
layout, `2 invariant_len + potential_len` doubles of the second
derivatives and `2 first_len + potential_first_len + metric_first_len`
of the first; setup counts the lengths into `Dims::hessian_shell` and
`Dims::hessian_shell_first`, so the dry plan carries the store's bytes
and the files' shapes.

**Past the host cap** the second derivatives are built and contracted a
run of atoms at a time (#2658), the batched path an O(N³) tensor has
([`memory.md`](memory.md), "Batched only"): V's store grows as `n_atom ×`
kept pairs, 319 MB at gly5 ("The constants phase") and an estimated 2 to
3 GB at gly10. When the seven stores together pass the host cap, or the
second derivatives pass `[hessian_shell] one_electron_bytes` when it is set,
`hessian_shell` holds the first derivatives and M¹ alone, what
`hessian_response` gathers whole, and `one_electron_hessian` builds S's,
T's and V's second derivatives itself after the SCF, one run of atoms
(`HessianLayout::batches`) and one operator at a time into one run's
space of its pinned scratch, each contracted before the next.
A run is the longest run of atoms whose S, T and V runs each hold at
most the key's bytes, 256 MiB with it unset, an atom past it a run
alone; the layout's contraction adds each atom into the Hessian in the
atoms' order whichever run holds it, so the terms are bitwise the whole
store's. The path costs the build's overlap with the SCF, not its
result, and the step logs at `info` the runs and their space. The first
derivatives stay whole: the response gathers them a run of atoms of its
own batch at a time; at gly5 they are 94 MB of the 429. When they and
M¹ pass the host cap too, or S's, T's and V's first derivatives pass
the key when it is set, `hessian_shell` holds M¹ alone, and
`hessian_response` builds each batch's S^x, T^x and V^x on the host
pool into the pinned staging the gathers fill, by
`one_electron_derivative`'s direct builds (#2721), the path before
#2586: a batch of atoms is already the response's unit, so the path
costs the build's overlap with the SCF and no byte. Its batch line says
so, made with the plan. The built matrices are the gathered ones' to
V's map and rounding (above), so the Hessian is the store's within the
forced batches' bar, 1e-10 of max |H|. M¹ stays in the store, which
`df_hessian` and the DF-MP2 Hessian's response gather too: only M¹ past
the host cap refuses the plan, `Unsupported` naming its length and the
cap, when the step is budgeted, so `--budget-only` says so before the
SCF. A step that holds no second or no first derivative has no files,
so its plan's `[hessian_shell] load` or `write` is refused.

**The build.** One rayon task per shell pair, each block written once
from the pair's own primitives: bitwise the same on any thread count, as
the contracted forms are. It runs in the host pool one atom's pairs a
`install`, so the chain to the SCF's host integrals, which start beside
it, wait for one atom's pairs and not the store. A primitive pair is
skipped by the contracted form's bound at its coefficients. The
contractions are the contracted forms' driver, one task per atom folded
in the atoms' order: bitwise on any thread count too. The contracted
`overlap_hessian`, `kinetic_hessian` and `potential_en_hessian` stay,
what the store's contractions are held to
(`integrals/host/tests/host/hessian_store.rs`).

**Loads.** A run that loads the SCF still builds the store, which
reads none of it; `[hessian_shell] load` reads the seven stores instead
(`docs/step_files.md`, "Files"), the layout laid out again.

### The manager's calls

In `fb-integrals`, `integrals/gpu/src/df_eri/`:

- **`build_jk` over many densities.** The contract that a manager is
  built for at most two densities is gone. A pass takes any number its
  buffer holds, with the aux width the widest that fits beside them, and
  the `Density::Shared` variant: a left factor against a right factor
  the pass's densities share. Each density's J and K are added straight
  into every sum that weighs them, so a GPU holds one `n_ao²` matrix a
  sum. A pass forks every manager stream from its GPU's stream at its
  start, since its layout depends on its densities and the next gather
  could otherwise overwrite sums not yet saved. The plan's question, how
  many such densities fit at a width of one aux row, is
  `EriManager::jk_densities`, as `gradient_fits` is the gradient's.
- **`EriManager::hessian`**, the explicit pass and the cross terms
  (`df_eri/hessian.rs`), the cross terms' least buffer
  `EriManager::hessian_least` and its scratch
  `EriManager::hessian_scratch`, at the number of Coulomb pairs. The
  explicit pass takes what `EriManager::three_center` takes, a store
  `n_aux × n_occ × k` in [`mp2_gradient.md`](mp2_gradient.md)'s layout
  ("The store") with its left and right factors and scale, and a list of
  Coulomb pairs, and the DF-RHF Hessian is its case k = `n_occ`: one pass,
  `df_hessian` handing it the gradient pass's fitted pairs, C on both
  sides at s = −1, and one pair, `d = 2 Σ_i c_ii` against the SCF's D.
  Its batches are `three_center`'s at the J/K width, so
  `three_center_least` and `three_center_fits` at the same store and
  pairs are its least and the plan's question; nothing in its scratch
  grows with k. The cross terms take a store and a partner of their own
  in `HessianInto::cross`, each a fitted slab of the same shape with its
  two factors and a Coulomb pair (a density and its own fit), and form
  exchange's `−Σ (r_Sᵀ r_T + r_Tᵀ r_S)` and Coulomb's `½ (t_Sᵀ t_T +
  t_Tᵀ t_S)`, batched over the store's right columns, one at the least:
  the separable density's ([`mp2_hessian.md`](mp2_hessian.md), "The
  Hessian"; the MP2 pair term is not theirs). Their Coulomb vectors are
  each pair's density against the uncontracted derivative block, on
  gpu0's first walk. The DF-RHF Hessian's are the store its own partner,
  the fitted pairs against C on both sides with `(d, D)`, which is built
  once: a partner that is the store (the same slab and factors) costs no
  second side. `hessian_least` is the one-sided least at a width; a
  store with a partner holds a batch of c columns at its least of `2 c`,
  and its factor copies on several GPUs at any k, so it takes no k. The
  gradient pass's second pass is
  shared, so that the Γ of a batch feeds either kernel: the
  `ssd2eri3` launch is a match arm beside `ssgeri3`'s in `gradient.rs`'s
  batch launch, since both take the same cells and Γ, and `hessian.rs`
  holds the call, its scratch and the walk. `HessianInto::gradient`
  runs `ssgeri3` at the same Γ beside it, the gradient at fixed Γ whose
  difference the explicit term is, and `three_center`'s term at the same
  store and pairs.
- **`EriManager::jk_derivative`**, J^(x) and K^(x) for a run of atoms
  (`df_eri/jk_derivative.rs`), with its least buffer
  `EriManager::jk_derivative_least` and `jk_derivative_fits`. It takes
  its density as two factors, `D = 2 L Rᵀ` symmetric, `n_ao × k` each,
  R `None` for `R = L`: the SCF's is `(C_o, None, n_occ)`, and the MP2
  relaxed density's `G^[x](P)` ([`mp2_hessian.md`](mp2_hessian.md)) is
  `L = C`, `R = ½ C P` over every orbital. Since `L Rᵀ` is symmetric,
  K's derivative is one sum, L's derivative integrals against R's fitted
  pairs, and its transpose; L's fitted pairs are formed beside R's for the
  metric term alone. D and K's sums run over the factors' columns, so a
  run takes them in blocks, as the cross terms take a store's columns: c
  holds a block's pairs, `n_aux n_ao b` a factor, K's terms add block by
  block and J's and G's are formed in the first. The block is the widest
  the ERI buffer holds at a run of one atom, then the run the widest
  beside it; a buffer that holds every column takes them in one block,
  fitted once a call, and each further block repeats the run's walk and
  its fit over B's rows (#2746). Its least is a run at a block of `cols`
  of the factors' columns in all: the SCF's `n_occ` whole, which the
  DF-RHF Hessian sizes its atom batch by, and the MP2 relaxed density's
  one column of each factor, `2`. It takes the
  atoms of the call and a `ResidentScratch` of the records, the
  transform's, formed by its first call, so a step calls it a batch of
  atoms at a time as `transform_derivative` is called.

### The kernels

| Kernel | What it does | Status |
|---|---|---|
| `ssd2eri3<la, lb, lP>`, `la <= lb <= 4`, `lP <= 8`, 135 classes | `Σ Γ d²(mn\|P)` at a spherical Γ, one cell a warp, into the `(3 n_atom)²` accumulator | Built (#2151; to g and l = 8, #2385): FelizJueves's `ssd2eri3_` (FelizJueves#761), emitted by `tools/emit/df_hessian_kernels.py` into `integrals/kernels/eri/density_fitting/hessian/kernels/`, launched by `fb_three_center_hessian_class` |
| The uncontracted first derivative `ssxeri3<la, lb, lP>`, `(∇_k m n\|P)` for one aux atom's rows, the same 135 classes | The blocks the cross terms and the derivative J/K read: whole spherical squares, `[3, n_ao, n_ao, n_blk]`, not B's packed columns, the aux centre's derivative left to the caller | Built (#2152; to g and l = 8, #2385): FelizJueves's `ssxeri3_`, writing spherical blocks (FelizJueves#763), emitted beside `ssgeri3` by `tools/emit/df_gradient_kernels.py`, whose classes and directory it shares, launched by `fb_three_center_derivative_class` |
| `d²(P\|Q)` and `d(P\|Q)` | The metric's derivatives | Host, not a kernel: `fb-integrals-host`'s `df_metric_hessian` |

Both ladders are emitted in the low-stack forms `tools/emit/lowstack.py`
picks, and their compile times were measured with
`devtools/kernel-compile-watchdog.sh` before the classes were committed:
`ssd2eri3`'s 70 in 565 s on CUDA, the slowest 15.7 s; `ssxeri3`'s in
194 s on HIP. At g and l = 8 (#2385), all 405 units of the three
families at six jobs on CUDA: `ssd2eri3`'s 135 in 1,461 s, the slowest
`⟨4,4,8⟩` at 22.3 s; `ssgeri3`'s in 447 s and `ssxeri3`'s in 389 s. Each
`.cu` went through `devtools/cross-backend-check.sh`.

The spherical families' CSR tables are in global memory (`__device__
const`), not `__constant__` (FelizJueves#766): `ssgeri3`, `ssxeri3` and
`ssd2eri3` hold about 94 KB of tables together, past the one 64 KiB
constant bank the kernel library's single CUDA device link shared then
(each unit is its own module since #2863). The
global form of one `ssgeri3` class took 1.027× as long on the RTX 3080
(FelizJueves#767).

**Stack at f**, read off the built library (sm_86): every (ff|lP) class
of `ssd2eri3` holds its stack within `lowstack.py`'s 8,192 B target in
its spanning-windows form (3,008 to 5,104 B, with 15 to 21 KB of shared
memory). Six (d·|·) classes over the target in their compact form
reached 12,496 B at (df|d), the size of `ssgeri3⟨3,3,6⟩`'s 11,920 B.
Since #2541 the per-item classes with `la ≥ 1` or `lb = 0` hold both the
per-item form and the record pair a lane ("Deep contractions"), 1.3 to
1.9 times the stack: twenty classes of (pp|·), (pd|·), (pf|·), (dd|·)
and (df|·) are over the target, up to 16,816 B at (df|d), the family's
largest (the spanning `⟨4,4,8⟩` holds 16,208 B). The kernel stack is not
budgeted, and the device margin absorbs it ([`memory.md`](memory.md),
"Caps and margins"): 16,816 B is under the 41,120 B a thread below, and
under `ssgeri3⟨4,4,8⟩`'s 24,496 B.
The several-density `ssd2eri3_d6` (#2840, the cubic's first-order
explicit passes, [`cubic.md`](cubic.md), "The passes") takes each class's
form with six densities' blocks, weights and 45 accumulators each: its
largest is `⟨4,4,4⟩`'s 21,312 B (`⟨4,4,8⟩` 20,240 B, `⟨2,3,1⟩` 20,128 B),
under the same bar and under `ssd3eri3⟨3,4,7⟩`'s 39,008 B, the library's
largest.

**Stack at g** (#2384), the top classes at g orbitals and aux l = 8,
measured before #2385 emits the ladder: each emitted at FelizJueves
f328749 in the form `lowstack.py` now picks for it, compiled alone under
`devtools/kernel-compile-watchdog.sh` with the kernel library's own
compile line, its sm_86 stack read off the object device-linked alone
(the f classes read the same way give the library's 11,920, 11,280 and
5,104 B), its gfx1200 scratch off the code object's private segment.

| Class | Form | sm_86 stack | × 104,448 | gfx1200 scratch | Compile, CUDA / HIP |
|---|---|---|---|---|---|
| `ssgeri3⟨3,4,8⟩` | compact | 18,744 B | 1.96 GB | 17,520 B | 7.6 / 5.6 s |
| `ssgeri3⟨4,4,7⟩` | compact | 22,256 B | 2.32 GB | 19,200 B | 6.5 / 5.6 s |
| `ssgeri3⟨4,4,8⟩` | compact | 24,496 B | 2.56 GB | 21,392 B | 7.1 / 6.6 s |
| `ssxeri3⟨3,4,8⟩` | compact | 17,896 B | 1.87 GB | 16,768 B | 4.5 / 7.3 s |
| `ssxeri3⟨4,4,7⟩` | compact | 21,120 B | 2.21 GB | 18,256 B | 5.3 / 5.6 s |
| `ssxeri3⟨4,4,8⟩` | compact | 23,536 B | 2.46 GB | 20,640 B | 6.0 / 6.7 s |
| `ssd2eri3⟨3,4,8⟩` | spanning | 12,544 B | 1.31 GB | 8,256 B | 19.7 / 14.6 s |
| `ssd2eri3⟨4,4,7⟩` | spanning | 13,008 B | 1.36 GB | 9,248 B | 22.4 / 15.0 s |
| `ssd2eri3⟨4,4,8⟩` | spanning | 16,208 B | 1.69 GB | 9,424 B | 22.3 / 18.6 s |

Every one is over the 8,192 B target in every form FelizJueves offers
(the low-stack `ssgeri3⟨4,4,8⟩` 28,832 B, the compact `ssd2eri3⟨4,4,8⟩`
40,736 B, its warp-shared tower 16,272 B), and compiles in seconds.
The bar is the RTX 3080's: CUDA holds one stack a context, sized for the
largest kernel run times its 104,448 resident threads, and the 4 GiB
device margin is 41,120 B a thread. A (gg|8) run already launches the
energy's `ssperi3⟨4,4,8⟩`, 18,792 B (1.96 GB) since it accumulates
(#2537; 19,152 B before). Every class above fits
under it, the largest, `ssgeri3⟨4,4,8⟩`, with 1.74 GB to spare. The
margin's floor was 2 GiB, 20,560 B a thread, when these were read, and
`ssgeri3` and `ssxeri3` at ⟨4,4,7⟩ and ⟨4,4,8⟩ passed it by up to
0.41 GB in every form FelizJueves has (FelizJueves#779); the floor was
raised to 4 GiB for them (#2473). The spanning windows hold 31 to
38 KB of shared memory a warp at these classes.

**The g ladder** (#2385): every class the ladder adds, `lb = 4` or
`lP` = 7 or 8, 65 a family, emitted at FelizJueves f328749 in every
form FelizJueves offers and read off as the table above was. A class
within the 8,192 B target in its default form keeps it; every other
takes its lowest-stack form, which `lowstack.py` lists: compact for 40
classes of `ssgeri3` and the same 40 of `ssxeri3`, the spanning windows
for every class of `ssd2eri3` but ⟨0,0,7⟩, ⟨0,0,8⟩, ⟨0,1,7⟩ and
⟨0,1,8⟩ and, since the timings below (#2481, #2689), but ⟨2,4,4⟩,
⟨2,4,5⟩, ⟨2,4,6⟩, ⟨3,4,5⟩ and ⟨4,4,4⟩, in the warp-shared tower. The default, per-item `ssd2eri3⟨4,4,7⟩` and `⟨4,4,8⟩`, 41,392
and 45,408 B, would pass the 41,120 B bar; in the spanning windows they
hold 13,008 and 16,208 B, with 8.7 to 37.7 KB of shared memory a warp
over the family's new classes. The largest stack of the three families
is `ssgeri3⟨4,4,8⟩`'s, 24,496 B; the built library (`cuobjdump
--dump-resource-usage`) gives the same numbers, and its largest stays
the conventional ERI's `sxeri⟨4,4,4,4⟩`, 30,976 B, under the bar.

Only stack picked the spanning windows over the warp-shared tower here.
**The two timed at g** (#2481): four `ssd2eri3` classes, each in both
forms, on the RTX 3080 (CUDA) and the gfx1200 (RX 9060 XT, HIP), in two
systems in cc-pVTZ / cc-pVTZ-acCD-6-6: the skew ZnH₂ of the kernel's own
test (`integrals/gpu/tests/device/three_center_hessian.rs`) and a Zn₄
tetrahedron, Zn–Zn 2.66 Å. One launch a class over all its cells, cut as
the steps cut them, at a random Γ; the median of 5 launches after one
warm-up, wall time to the stream's sync, one run of each form, holding
the card. The rule is `lowstack.py`'s SHARED one at f, over two cards:
the tower is taken only where it was at most 1.01× the spanning windows'
time on both cards in both systems.

| Class | Cells, ZnH₂ / Zn₄ | 3080 ZnH₂, ms | 3080 Zn₄, ms | gfx1200 ZnH₂, ms | gfx1200 Zn₄, ms | Stack / shared a warp, sm_86, spanning → tower | Form |
|---|---|---|---|---|---|---|---|
| `⟨2,4,4⟩` | 2,924 / 5,632 | 1,033 → 897 (0.87×) | 58,375 → 52,532 (0.90×) | 1,673 → 1,232 (0.74×) | 93,476 → 73,046 (0.78×) | 3,800 / 17,360 → 7,848 / 8,680 B | tower |
| `⟨3,4,6⟩` | 200 / 5,120 | 127 → 136 (1.08×) | 7,951 → 4,689 (0.59×) | 237 → 172 (0.73×) | 12,726 → 8,914 (0.70×) | 6,544 / 26,160 → 11,040 / 13,080 B | spanning |
| `⟨4,4,4⟩` | 343 / 3,080 | 270 → 175 (0.65×) | 9,404 → 6,305 (0.67×) | 456 → 287 (0.63×) | 16,414 → 10,108 (0.62×) | 6,048 / 27,344 → 12,528 / 13,672 B | tower |
| `⟨4,4,8⟩` | 1 / 40 | 237 → 258 (1.09×) | 256 → 278 (1.09×) | 200 → 194 (0.97×) | 234 → 225 (0.96×) | 16,208 / 37,744 → 16,272 / 18,872 B | spanning |

⟨2,4,4⟩ and ⟨4,4,4⟩ take the tower (`lowstack.py`'s
`_G_D2ERI3_SHARED`), at more stack by decision, for the speed, both under
the family's largest, the per-item (df|d)'s 16,816 B. ⟨4,4,8⟩ is slower
in it on the 3080 in both systems. ⟨3,4,6⟩ is too, by 8 %, in ZnH₂ alone,
whose 200 cells are not one wave of the 3080, and 0.59–0.73× everywhere
else; by the rule it stays in the spanning windows.

**Their neighbours** (#2689): ⟨2,4,5–8⟩, ⟨3,4,5–7⟩ and ⟨4,4,5–7⟩,
timed the same way and by the same rule, ⟨3,4,6⟩ again beside them, in
one process a card and form: ZnH₂ first, the median of 3 launches after
one warm-up, then Zn₄, one launch a class, its kernels already loaded.
⟨3,4,6⟩ repeats #2481's numbers within 2 %.

| Class | Cells, ZnH₂ / Zn₄ | 3080 ZnH₂, ms | 3080 Zn₄, ms | gfx1200 ZnH₂, ms | gfx1200 Zn₄, ms | Stack / shared a warp, sm_86, spanning → tower | Form |
|---|---|---|---|---|---|---|---|
| `⟨2,4,5⟩` | 2,720 / 4,096 | 647 → 527 (0.81×) | 38,592 → 32,297 (0.84×) | 1,154 → 842 (0.73×) | 68,157 → 50,333 (0.74×) | 4,480 / 19,040 → 8,160 / 9,520 B | tower |
| `⟨2,4,6⟩` | 1,700 / 3,840 | 360 → 279 (0.77×) | 18,934 → 15,706 (0.83×) | 561 → 416 (0.74×) | 29,180 → 26,283 (0.90×) | 5,016 / 20,960 → 8,656 / 10,480 B | tower |
| `⟨2,4,7⟩` | 136 / 3,072 | 52 → 55 (1.06×) | 2,031 → 1,441 (0.71×) | 70 → 47 (0.66×) | 3,576 → 2,484 (0.69×) | 6,144 / 23,136 → 8,896 / 11,568 B | spanning |
| `⟨2,4,8⟩` | 34 / 2,048 | 48 → 53 (1.11×) | 788 → 521 (0.66×) | 48 → 46 (0.97×) | 1,310 → 857 (0.65×) | 8,920 / 25,584 → 9,328 / 12,792 B | spanning |
| `⟨3,4,5⟩` | 640 / 3,072 | 277 → 231 (0.83×) | 14,888 → 11,628 (0.78×) | 440 → 316 (0.72×) | 25,557 → 20,132 (0.79×) | 5,456 / 23,984 → 10,768 / 11,992 B | tower |
| `⟨3,4,6⟩` | 200 / 5,120 | 127 → 138 (1.09×) | 7,965 → 4,689 (0.59×) | 237 → 175 (0.74×) | 12,748 → 8,925 (0.70×) | 6,544 / 26,160 → 11,040 / 13,080 B | spanning |
| `⟨3,4,7⟩` | 16 / 1,024 | 99 → 104 (1.05×) | 911 → 577 (0.63×) | 76 → 79 (1.04×) | 1,634 → 943 (0.58×) | 9,008 / 28,608 → 11,200 / 14,304 B | spanning |
| `⟨4,4,5⟩` | 160 / 2,240 | 192 → 216 (1.12×) | 6,229 → 4,168 (0.67×) | 303 → 253 (0.83×) | 10,485 → 7,489 (0.71×) | 7,104 / 29,520 → 12,800 / 14,760 B | spanning |
| `⟨4,4,6⟩` | 50 / 2,000 | 170 → 179 (1.05×) | 2,624 → 1,700 (0.65×) | 146 → 155 (1.06×) | 4,646 → 3,360 (0.72×) | 9,472 / 31,968 → 13,072 / 15,984 B | spanning |
| `⟨4,4,7⟩` | 4 / 160 | 195 → 214 (1.10×) | 501 → 358 (0.72×) | 162 → 163 (1.01×) | 694 → 450 (0.65×) | 13,008 / 34,704 → 14,608 / 17,352 B | spanning |

⟨2,4,5⟩, ⟨2,4,6⟩ and ⟨3,4,5⟩ take the tower, 0.72–0.90× in every
measurement, at more stack by decision, for the speed (8,160, 8,656 and
10,768 B, under the per-item (df|d)'s 16,816 B). The other seven are
0.58–0.83× in Zn₄ on both cards but 1.05–1.12× on the 3080 in ZnH₂,
where each has 200 cells or fewer, and stay in the spanning windows. The
tower wins once a class has enough deep cells, but no cell count alone
parts the outcomes: ⟨4,4,7⟩ is 0.72× at Zn₄'s 160 cells and ⟨3,4,6⟩
1.09× at ZnH₂'s 200, and ⟨4,4,5⟩ at ZnH₂'s 160 is 1.12× on the 3080 and
0.83× on the gfx1200. So the form stays one a class, chosen by the rule.
Every untimed class keeps the form stack picked.

| New classes | Form | sm_86 stack, B, by `lP` |
|---|---|---|
| `ssgeri3⟨0,0,lP⟩`, lP = 7–8 | default | 2,864, 3,792 |
| `ssgeri3⟨0,1,lP⟩`, lP = 7–8 | default | 3,984, 5,008 |
| `ssgeri3⟨0,2,lP⟩`, lP = 7–8 | default | 5,072, 6,112 |
| `ssgeri3⟨0,3,lP⟩`, lP = 7–8 | default | 6,304, 7,456 |
| `ssgeri3⟨0,4,lP⟩`, lP = 8 | compact | 8,672 |
| `ssgeri3⟨0,4,lP⟩`, lP = 0–7 | default | 3,488, 3,312, 3,728, 4,256, 4,992, 5,776, 6,720, 7,808 |
| `ssgeri3⟨1,1,lP⟩`, lP = 7–8 | default | 5,216, 6,256 |
| `ssgeri3⟨1,2,lP⟩`, lP = 7–8 | default | 6,656, 7,808 |
| `ssgeri3⟨1,3,lP⟩`, lP = 7–8 | compact | 7,360, 8,848 |
| `ssgeri3⟨1,4,lP⟩`, lP = 5–8 | compact | 7,008, 8,096, 9,360, 10,912 |
| `ssgeri3⟨1,4,lP⟩`, lP = 0–4 | default | 4,784, 5,728, 6,192, 6,816, 7,664 |
| `ssgeri3⟨2,2,lP⟩`, lP = 7–8 | compact | 7,504, 8,976 |
| `ssgeri3⟨2,3,lP⟩`, lP = 7–8 | compact | 9,840, 11,344 |
| `ssgeri3⟨2,4,lP⟩`, lP = 0–8 | compact | 6,768, 7,168, 7,712, 8,480, 9,264, 10,368, 11,552, 12,928, 14,624 |
| `ssgeri3⟨3,3,lP⟩`, lP = 7–8 | compact | 13,312, 15,040 |
| `ssgeri3⟨3,4,lP⟩`, lP = 0–8 | compact | 9,632, 10,912, 11,328, 12,416, 12,408, 14,624, 15,744, 17,280, 18,744 |
| `ssgeri3⟨4,4,lP⟩`, lP = 0–8 | compact | 14,560, 15,280, 15,600, 16,608, 17,616, 19,152, 20,608, 22,256, 24,496 |
| `ssxeri3⟨0,0,lP⟩`, lP = 7–8 | default | 2,864, 3,712 |
| `ssxeri3⟨0,1,lP⟩`, lP = 7–8 | default | 3,952, 4,896 |
| `ssxeri3⟨0,2,lP⟩`, lP = 7–8 | default | 4,944, 6,048 |
| `ssxeri3⟨0,3,lP⟩`, lP = 7–8 | default | 6,240, 7,376 |
| `ssxeri3⟨0,4,lP⟩`, lP = 8 | compact | 8,096 |
| `ssxeri3⟨0,4,lP⟩`, lP = 0–7 | default | 2,464, 3,232, 3,648, 4,224, 4,896, 5,680, 6,624, 7,712 |
| `ssxeri3⟨1,1,lP⟩`, lP = 7–8 | default | 5,072, 6,160 |
| `ssxeri3⟨1,2,lP⟩`, lP = 7–8 | default | 6,528, 7,664 |
| `ssxeri3⟨1,3,lP⟩`, lP = 7–8 | compact | 7,136, 8,384 |
| `ssxeri3⟨1,4,lP⟩`, lP = 5–8 | compact | 6,672, 7,744, 8,928, 10,512 |
| `ssxeri3⟨1,4,lP⟩`, lP = 0–4 | default | 4,256, 5,328, 5,824, 6,416, 7,360 |
| `ssxeri3⟨2,2,lP⟩`, lP = 7–8 | compact | 7,232, 8,480 |
| `ssxeri3⟨2,3,lP⟩`, lP = 7–8 | compact | 9,312, 10,896 |
| `ssxeri3⟨2,4,lP⟩`, lP = 0–8 | compact | 6,160, 6,640, 7,216, 7,872, 8,752, 9,776, 10,976, 12,304, 14,000 |
| `ssxeri3⟨3,3,lP⟩`, lP = 7–8 | compact | 12,672, 14,368 |
| `ssxeri3⟨3,4,lP⟩`, lP = 0–8 | compact | 8,840, 10,224, 10,928, 11,664, 11,784, 13,808, 15,248, 16,720, 17,896 |
| `ssxeri3⟨4,4,lP⟩`, lP = 0–8 | compact | 13,888, 14,336, 14,880, 15,984, 16,960, 18,096, 19,504, 21,120, 23,536 |
| `ssd2eri3⟨0,0,lP⟩`, lP = 7–8 | default | 3,424, 4,432 |
| `ssd2eri3⟨0,1,lP⟩`, lP = 7–8 | default | 6,336, 7,520 |
| `ssd2eri3⟨0,2,lP⟩`, lP = 7–8 | spanning | 2,624, 3,192 |
| `ssd2eri3⟨0,3,lP⟩`, lP = 7–8 | spanning | 3,184, 4,000 |
| `ssd2eri3⟨0,4,lP⟩`, lP = 0–8 | spanning | 2,816, 2,640, 2,880, 3,200, 3,632, 4,016, 4,352, 5,280, 5,952 |
| `ssd2eri3⟨1,1,lP⟩`, lP = 7–8 | spanning | 2,768, 3,304 |
| `ssd2eri3⟨1,2,lP⟩`, lP = 7–8 | spanning | 3,360, 4,128 |
| `ssd2eri3⟨1,3,lP⟩`, lP = 7–8 | spanning | 4,048, 4,736 |
| `ssd2eri3⟨1,4,lP⟩`, lP = 0–8 | spanning | 2,400, 2,512, 2,624, 2,816, 3,072, 3,472, 4,128, 4,784, 5,984 |
| `ssd2eri3⟨2,2,lP⟩`, lP = 7–8 | spanning | 4,064, 4,720 |
| `ssd2eri3⟨2,3,lP⟩`, lP = 7–8 | spanning | 4,832, 5,984 |
| `ssd2eri3⟨2,4,lP⟩`, lP = 0–3, 7–8 | spanning | 3,032, 3,168, 3,192, 3,472, 6,144, 8,920 |
| `ssd2eri3⟨2,4,lP⟩`, lP = 4–6 | warp-shared | 7,848, 8,160, 8,656 |
| `ssd2eri3⟨3,3,lP⟩`, lP = 7–8 | spanning | 6,160, 8,928 |
| `ssd2eri3⟨3,4,lP⟩`, lP = 0–4, 6–8 | spanning | 3,776, 3,904, 4,048, 4,352, 4,928, 6,544, 9,008, 12,544 |
| `ssd2eri3⟨3,4,lP⟩`, lP = 5 | warp-shared | 10,768 |
| `ssd2eri3⟨4,4,lP⟩`, lP = 0–3, 5–8 | spanning | 4,608, 4,816, 5,008, 5,568, 7,104, 9,472, 13,008, 16,208 |
| `ssd2eri3⟨4,4,lP⟩`, lP = 4 | warp-shared | 12,528 |

### Deep contractions

A probe (#2527), not a decision: what one thread or one warp a cell
costs when a cell's contractions are deep, for the three derivative
families. The energy's `ssperi3`, the conventional ERI, the families'
writes and the split's rule are [`gpu_layer.md`](gpu_layer.md), "Deep
contractions", which is where the recommendation is.

A cell is one shell pair against one aux shell, and its kernel loops
over the pair's primitive pairs (its bra records) and the aux shell's
primitives (its aux records). Zn's cc-pVDZ s shells are a general
contraction of 20 primitives, so a Zn s–s pair has 400 bra records, and
an acCD aux shell on Zn contracts up to 33 primitives. A JKFIT aux shell
has one, and a carbon s–s pair 81. `ssgeri3` and `ssxeri3` give a cell to
one thread in blocks of four warps; `ssd2eri3` gives it to one warp, a
block a cell.

The probe is `integrals/gpu/tests/device/deep_contractions.rs` (`#[ignore]`d,
run by hand): one launch a class `⟨la, lb, lP⟩`, every shell pair
unscreened, a random Γ, each launch timed alone from its cells' upload to
its end, in release on the RTX 3080 (sm_86, 68 SMs, driver 580.126.20)
under the card lock with no other process on the card, 2026-12-04, at
d0237faf. `ssxeri3` is launched one aux atom's block at a time, as
`jk_derivative.rs` does. Three systems: ZnH₂ (`tests/data/znh2.xyz`) in
cc-pVDZ / cc-pVDZ-acCD-6-6, 53 AOs, 347 aux functions; Zn(gly)₂
(`integrals/gpu/tests/data/zn_gly2.xyz`, 19 atoms) in the same sets,
223 AOs, 1,227 aux functions; and gly5 in cc-pVDZ / cc-pVDZ-JKFIT, 379
AOs, 1,861 aux functions, the control.

A sub-cell is a sub-range of a cell's bra records and of its aux records.
Four splits: **whole**, the launch as the code makes it; **aux**, one aux
record a sub-cell; **aux+bra**, one aux and one bra record a sub-cell;
and **budget**, each cell cut into sub-cells of at most
`W = ⌈Σ_cells n_bra n_aux / T⌉` record products, the aux range first,
then the bra range, with `T` 100,000 cells for a thread-a-cell family
and 3,125 for `ssd2eri3` (the same ~100k threads). Only a cell heavier
than `W` is cut, so a launch of many shallow cells, gly5's, stays whole,
and in a launch of many cells only its deep ones are cut.

**The passes**, every launch of the family summed:

| Family | System | Launches | Whole | Budget | Budget against whole |
|---|---|---|---|---|---|
| `ssgeri3` | ZnH₂ | 70 | 151.6 s | 2.04 s | 6.3e-13 |
| `ssgeri3` | Zn(gly)₂ | 70 | 158.6 s, 162.2 s | 10.8 s, 10.4 s | 6.8e-13 |
| `ssgeri3` | gly5 | 24 | 1.51 s | 1.48 s | 7.1e-15 |
| `ssxeri3` | ZnH₂ | 130 | 203.8 s | 1.98 s | time only |
| `ssxeri3` | Zn(gly)₂ | 810 | 484.6 s | 15.4 s | time only |
| `ssxeri3` | gly5 | 810 | 5.77 s | 2.96 s | time only |
| `ssd2eri3` | ZnH₂ | 70 | 80.4 s | 25.5 s | 2.3e-10 |
| `ssd2eri3` | Zn(gly)₂ | 70 | 206.7 s | 154.5 s | 2.8e-11 |
| `ssd2eri3` | gly5 | 24 | 18.2 s | 18.3 s | 2.7e-15 |

The last column is the largest difference of G or H over its largest
element. The whole pass run twice differs by 1.2e-15 (`ssgeri3`) and
1.5e-13 (`ssd2eri3`) on ZnH₂; the aux split by 3.8e-12 and 2.1e-10,
H's largest element 3.2. The split reorders sums of large, cancelling
terms (Zn's tight primitives), which is what moves them: 7e-10
hartree/bohr² in H, under a hundredth of the 1e-7 finite-difference bar.
`ssxeri3`'s rows are time only: it zeroed its cell's block and stored
into it ([`gpu_layer.md`](gpu_layer.md), "Deep contractions"), so its
split's result was wrong. Since #2535 it adds into X and the caller
zeroes it, and `jk_derivative.rs`'s `derivative_block` splits its
launches by the budget's rule at `FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`
(100,000): the probe again with the atomics, at 487d9cdc and
FelizJueves b821b92, ZnH₂'s pass 174.7 s whole and 2.25 s under the
budget, gly5's 5.10 s and 2.94 s (no other process on the card; time
only, `integrals/gpu/tests/device/jk_derivative_device.rs` holding the values).

**The slowest launches**, ZnH₂ (cells, time):

| Launch | Whole | Aux | Aux+bra | Budget |
|---|---|---|---|---|
| `ssgeri3⟨2,2,4⟩` | 48, 9.52 s | 1,104, 0.50 s | 70,656, 0.060 s | 70,656, 0.063 s |
| `ssgeri3⟨2,2,3⟩` | 60, 8.88 s | 1,920, 0.34 s | 122,880, 0.068 s | 61,440, 0.069 s |
| `ssgeri3⟨1,2,4⟩` | 168, 7.76 s | 3,864, 0.37 s | 362,112, 0.10 s | 90,528, 0.11 s |
| `ssxeri3⟨2,2,4⟩`, Zn's block | 48, 13.6 s | 1,104, 0.59 s | 70,656, 0.048 s | 70,656, 0.048 s |
| `ssxeri3⟨2,2,3⟩`, Zn's block | 60, 12.0 s | 1,920, 0.37 s | 122,880, 0.052 s | 61,440, 0.055 s |
| `ssxeri3⟨1,2,4⟩`, Zn's block | 168, 10.6 s | 3,864, 0.45 s | 362,112, 0.10 s | 90,528, 0.11 s |
| `ssd2eri3⟨2,2,4⟩` | 48, 4.73 s | 1,104, 1.49 s | 70,656, 1.24 s | 3,312, 1.31 s |
| `ssd2eri3⟨2,2,3⟩` | 60, 4.27 s | 1,920, 1.54 s | 122,880, 1.43 s | 3,840, 1.48 s |
| `ssd2eri3⟨1,2,3⟩` | 210, 3.71 s | 6,720, 1.73 s | 629,760, 1.83 s | 4,920, 1.79 s |

Zn(gly)₂ (cells, time):

| Launch | Whole | Aux | Aux+bra | Budget |
|---|---|---|---|---|
| `ssgeri3⟨2,2,4⟩` | 1,638, 9.58 s | 17,654, 0.52 s | 131,726, 0.11 s | 66,358, 0.11 s |
| `ssgeri3⟨2,2,3⟩` | 2,730, 9.52 s | 36,400, 0.51 s | 271,600, 0.14 s | 97,050, 0.15 s |
| `ssxeri3⟨2,2,4⟩`, Zn's block | 728, 13.9 s | 16,744, 0.61 s | 124,936, 0.10 s | 62,688, 0.10 s |
| `ssxeri3⟨0,1,4⟩`, Zn's block, the budget's slowest | 13,728, 2.94 s | | | 176,720, 0.47 s |
| `ssd2eri3⟨1,1,2⟩` | 46,002, 13.6 s | 748,374, 13.1 s | not launched (19.9 M) | 46,212, 13.3 s |
| `ssgeri3⟨1,2,2⟩`, the budget's slowest | 35,178, 5.34 s | | | 150,956, 0.93 s |

gly5's slowest launches already have 10⁵ to 10⁶ cells of shallow
contractions (`ssgeri3⟨0,1,2⟩`, 795,497 cells, 0.13 s), which the budget
leaves whole; aux+bra would make 18 to 69 million and was not launched.

What the tables say, family by family:

- **`ssgeri3`** is starved by its cell count alone. Whole, the slowest
  ZnH₂ launch is 48 threads, under one block on a card of 68 SMs, each
  thread running 400 × 33 record products. Split to ~10⁵ sub-cells it
  runs 75 to 150 times faster, the whole pass 74 times (ZnH₂) and 15
  times (Zn(gly)₂), and gly5 is unchanged. Zn(gly)₂'s split pass is held
  by launches that mix a few Zn cells into many shallow ones
  (`⟨1,2,2⟩`, 0.93 s): the budget's `W` there is the launch's average,
  so a Zn cell's sub-cells are still the slowest threads. It adds into G atomically, so
  the split is exact up to the order of the sums.
- **`ssxeri3`** is starved the same way and gains the same (13.6 s to
  0.048 s; its passes 204 s to 2.0 s on ZnH₂ and 485 s to 15 s on
  Zn(gly)₂), and on gly5 too (5.8 s to 3.0 s: a block's launches are one
  aux atom's, few cells each). It is split since #2535: its cells add
  into slots the caller zeroes: ZnH₂'s budget pass 2.25 s with the
  atomics against 1.98 s timed with plain stores, one run each.
- **`ssd2eri3`** gains 3 times on ZnH₂ and 1.3 on Zn(gly)₂, and no
  more: every split of a ZnH₂ launch lands at 1.2 to 1.8 s, gly5's whole
  launches of 246,030 and 795,497 cells take the same 1.7 s, and
  Zn(gly)₂'s `⟨1,1,2⟩`, 46,002 cells with Zn's p shells in them, takes
  13.6 s whole, 13.3 s under the budget and 13.1 s at one aux record a
  sub-cell (748,374). Split, it is bound by the FP64 pipe, not by the
  cell count (below).

**`ssd2eri3`'s bound** (#2536). Nsight Compute on two budget-split ZnH₂
launches: `⟨2,2,4⟩` (the warp-shared tower), 3,312 blocks of one warp,
and `⟨1,2,3⟩` (the per-item form). Both hold 255 registers a thread, so
the register limit keeps 8 blocks an SM, 8 of its 48 warps (16.7%
theoretical, 16.3 and 16.4% achieved), under the 16-block limit, and
their FP64 pipe is 63.5% and 72.2% busy. On the RTX 3080's FP64 rate that
is the bound. Several cells a block cannot help: k warps a block fit
8 / k blocks. Nor can the lanes sharing the tables help much: only the
warp-shared classes (`⟨1,3,3..5⟩`, `⟨2,2,3..5⟩`, `⟨2,3,5⟩`) form a bra
record's tables on lane 0, and the per-item form, every other class, has
each lane form its own. The probe, every launch summed, whole / budget,
at 487d9cdc with FelizJueves at 7ad9720 for the variants (its later
commits do not change `d2eri3`'s text), under the card lock with no
other process on the card:

| Variant | ZnH₂ | gly5 |
|---|---|---|
| As emitted | 78.6 / 24.9 s | 18.2 / 18.2 s |
| Tables an axis a lane, the warp-shared classes | 78.1 / 24.9 s | 17.7 / 17.7 s |
| Every class the warp-shared tower, its slots up to its shared room | 89.7 / 42.6 s | 85.2 / 84.3 s |
| Every class the spanning windows | 81.3 / 26.7 s | 42.5 / 42.5 s |

The axis-a-lane tables are bitwise the per-item form and gain 5% at the
classes they touch (`⟨2,2,3⟩` 1.46 to 1.39 s, `⟨2,2,4⟩` 1.29 to 1.21 s
split), not shipped. The spanning windows gain 10 to 20% at ZnH₂'s
`⟨1,1,3⟩`, `⟨1,1,4⟩`, `⟨0,1,3⟩`, `⟨0,1,4⟩` and lose 1.1 to 6 times on
gly5. What is left is fewer FP64 instructions a cell or fewer registers
a thread (#2541, next).

**Fewer registers, fewer instructions** (#2541). The same probe, `ssd2eri3`
alone, every launch summed, whole / budget, on the RTX 3080 under the
card lock with no other process on the card, 2026-12-04, one run a
system. The caps and the probe's pair-a-lane prototype at 3ad1714d with
FelizJueves b33020d; the last row is the kernels as committed, at
7bc30e79 with FelizJueves a3c6184. The stack is the largest of the 135
units a thread, off the built library (sm_86).

| Variant | ZnH₂ | Zn(gly)₂ | gly5 | Registers | Largest stack |
|---|---|---|---|---|---|
| As emitted before | 80.3 / 25.7 s | 203.7 / 152.7 s | 17.8 / 17.7 s | 255 | 16,208 B |
| `-maxrregcount=192` | 84.5 / 26.6 s | 212.9 / 156.8 s | 18.1 / 18.3 s | 192 | 16,912 B |
| `-maxrregcount=168` | 92.7 / 26.8 s | 217.2 / 155.0 s | 18.0 / 18.1 s | 168 | 16,704 B |
| `-maxrregcount=128` | 95.3 / 29.2 s | 229.0 / 165.8 s | 19.1 / 19.2 s | 128 | 16,576 B |
| A pair a lane, every per-item class | 56.6 / 16.8 s | 134.6 / 93.3 s | 18.0 / 18.0 s | 255 | 16,816 B |
| A pair a lane, `la ≥ 1` or `lb = 0`, as committed | 59.3 / 17.9 s | 144.1 / 102.0 s | 17.3 / 17.3 s | 255 | 16,816 B |

- **The register cap loses at every cap on every system**, 1 to 14%
  split and up to 1.4 times whole. A cap of 192, 168 or 128 would hold
  10, 12 or 16 warps an SM against 8, but the kernel spills at 255
  already, so the cap buys the warps with local-memory traffic, and the
  FP64 pipe, 63 to 72% busy, cannot use them. The cap was a probe-only
  compile option on the `ssd2eri3` units and is not in the build.
- **The repeated FP64 work was the lever.** The per-item form gives a
  lane one item, (bra record, aux record, aux row q, bra row a), and
  every item forms its pair's bra tables, Hermite tower and aux tables
  again, up to 15 × 6 = 90 times a pair. In a cell of at least a warp's
  worth of (bra record, aux record) pairs, `blockDim.y` read at run
  time, a lane now takes whole pairs: it forms them once, then loops
  the aux rows and the bra rows. A cell of fewer pairs runs the
  per-item items, so no lane idles on a shallow cell. Both forms are in
  the one kernel, FelizJueves's `d2eri3_pair_lane` (FelizJueves#786),
  and the same terms in another order: the budget pass agrees with the
  whole one to 5.9e-11 (ZnH₂), 1.4e-11 (Zn(gly)₂) and 2.4e-15 (gly5),
  the split's own floor above.
- **The emitter chooses by class**, `la ≥ 1` or `lb = 0`, among the
  classes `lowstack.py` leaves per-item: 31 of the 135, `⟨0,0,0..8⟩`,
  `⟨1,1,0..6⟩`, `⟨1,2,0..5⟩`, `⟨1,3,0..2⟩`, `⟨2,2,0..2⟩` and
  `⟨2,3,0..2⟩`. The warp-shared and spanning classes are untouched.
  `la = 0 < lb` keeps the per-item form: paired, gly5's `⟨0,1,1..3⟩` ran
  1.20 to 1.25 times and ZnH₂'s `⟨0,3,1⟩`, `⟨0,3,2⟩`, `⟨0,3,6⟩` 1.16 to
  1.33 times, a pair there having only its `n_q` aux rows to save. The
  rule gives up what those classes gained on the Zn systems (Zn(gly)₂'s
  `⟨0,1,2⟩`, 9.1 s per-item, 7.6 s paired), which is the difference of
  the last two rows.

The slowest budget launches before, whole / budget, and their stack:

| Launch | Before | As committed | Stack |
|---|---|---|---|
| ZnH₂ `⟨1,2,3⟩` | 3.70 / 1.79 s | 1.59 / 0.85 s | 8,192 → 12,688 B |
| ZnH₂ `⟨1,2,4⟩` | 3.68 / 1.72 s | 1.60 / 0.80 s | 7,120 → 11,664 B |
| ZnH₂ `⟨1,1,3⟩` | 3.22 / 1.52 s | 1.39 / 0.69 s | 5,600 → 8,848 B |
| ZnH₂ `⟨2,2,3⟩`, warp-shared | 4.30 / 1.50 s | 4.53 / 1.48 s | 4,160 B |
| Zn(gly)₂ `⟨1,1,2⟩` | 13.55 / 13.33 s | 6.41 / 6.30 s | 5,152 → 8,240 B |
| Zn(gly)₂ `⟨1,2,2⟩` | 12.92 / 12.81 s | 6.31 / 6.22 s | 7,680 → 13,120 B |
| Zn(gly)₂ `⟨0,1,2⟩`, per-item | 9.19 / 9.14 s | 9.14 / 9.16 s | 3,088 B |
| gly5 `⟨0,1,2⟩`, per-item | 1.71 / 1.70 s | 1.70 / 1.70 s | 3,088 B |
| gly5 `⟨1,1,2⟩` | 1.64 / 1.64 s | 1.64 / 1.64 s | 5,152 → 8,240 B |
| gly5 `⟨0,0,2⟩` | 0.76 / 0.76 s | 0.50 / 0.50 s | 592 → 800 B |

The split pass falls 30% on ZnH₂ and 33% on Zn(gly)₂, and 2% on gly5,
whose gain is its `⟨0,0,lP⟩` classes; no launch over 0.3 s is more than
4% slower in any of the three. What is slowest now is what the rule
leaves alone: ZnH₂'s warp-shared `⟨2,2,3⟩` and `⟨2,2,4⟩`, and Zn(gly)₂'s
`⟨0,1,2⟩`. A class holding both forms has 1.3 to 1.9 times its per-item
stack ("The kernels", stack at f) and about twice its text: the 31 units
compile alone in 518 s on CUDA under
`devtools/kernel-compile-watchdog.sh`, the slowest `⟨1,3,2⟩` at 31.2 s,
and went through `devtools/cross-backend-check.sh`. Their gfx1200
scratch is not read, and the form is not timed on that card.

**The split, built** (#2534, [`gpu_layer.md`](gpu_layer.md), "Deep
contractions", item 1): `gradient.rs`'s `launch_batch` cuts every
`ssgeri3` and `ssd2eri3` launch at its kernel's target, the launcher
headers' `FB_THREE_CENTER_GRADIENT_CELL_TARGET` and
`FB_THREE_CENTER_HESSIAN_CELL_TARGET`, by `df_eri/split.rs`, and makes a
launch whose sub-cells outgrow the cells' room as several. Through the
binary (`[scf]` with `[gradient]`, the `df_gradient` step's run in
`timing.json`, the RTX 3080 under the card lock with no other process,
2026-12-04): ZnH₂ in cc-pVDZ / cc-pVDZ-acCD-6-6, 146.3 s to 2.00 s, the
probe's 2.04 s for the kernels alone; gly5 in cc-pVDZ / cc-pVDZ-JKFIT,
1.80 s to 1.61 s. The gradients agree to 1.8e-13 and 1.3e-12
hartree/bohr, against largest components of 0.013 and 0.069. The kernel tests (`integrals/gpu/tests/three_center_*.rs`) cut their
launches by the same rule (`tests/common/cut.rs`): ZnH₂ in cc-pVTZ /
cc-pVTZ-acCD-6-6, through `(gg|8)`, takes its gradient case from about
340 s a gradient to 31 s a case, and its Hessian case from 549 s to 109 s,
in release on the RTX 3080 (#2385).

### Frequencies

The mass-weighted Hessian with translations and rotations projected out,
its eigenvalues as wavenumbers, `3 n_atom − 6` of them (5 for a linear
molecule), imaginary ones written negative. The normal modes' signs
follow `fb_recipes::orient_columns`' convention: each mode's
largest-magnitude element positive (the first within 10⁻⁶ of the
largest). Masses are the most abundant
isotope's, a table in `fb-core`. The frequencies are written always;
`hessian.json` records the gradient's largest component beside them, and
the run warns when it is above 1e-4 hartree/bohr, since they are then
not those of a stationary point.

### Intensities

A mode's IR intensity is the squared derivative of the dipole along its
normal coordinate, `I_q = K |Σ_x L_xq ∂μ/∂x|²` in km/mol, L the
mass-weighted eigenvector over `√m` (`pyscf.hessian.thermo`'s
`norm_mode`), K = `N_A e² / (12 ε₀ c² m_u)`, 974.88 km/mol per
(e/√Da)² (`fb_core::constants::KM_PER_MOL_PER_E2_DALTON`). The dipole
is taken about the xyz frame's origin, the electrons' charge −1 and the
nuclei's Z, so its derivative, at `x = 3 A + k`,

```text
∂μ_c/∂x = Z_A δ_kc − Σ D ∂μ_c/∂x − 4 Σ_ai U^x_ai μ_c,ai + 2 Σ_ij S^x_ij μ_c,ij
```

has the response density's two blocks, D^x = `2 (C_v U C_oᵀ + C_o Uᵀ
C_vᵀ) − 2 C_o S^x_oo C_oᵀ`, against μ. **The U term is read in its
stationary form** (#2484, decided over a tighter tolerance): `μ_c · U^x`
is first order in U's error, so the dipole's own response, `M Z^c =
μ_c,vo`, is solved beside the coordinates, its three columns in the last
batch's CPHF and so in the same passes, and

```text
μ_c·U^x + Z^c·r^x  =  μ_c·U*^x − δZ^c·M e^x
```

stands for `Σ_ai U^x_ai μ_c,ai`, second order in the two solves'
errors, at most `‖r_Z^c‖ ‖r^x‖ / λ_min(M)`. `hessian_response` forms it
on the host after its last batch, from U, `B̃ − B` and Z
(`HessianResponseOutput::moment_response`), and `hessian` reads it.
**The static polarizability** (#2653) is what the same three columns
give: `Z^c` is the dipole's static response, the field's orbital response
being `U^F = −Z^c` for the core Hamiltonian's `+F_c r_c`, so `α_cd =
4 μ_c·Z^d = 4 μ_c,vo M⁻¹ μ_d,vo`, in bohr³, positive definite with M. It
too is read in its stationary form,

```text
μ_c·Z^d + Z^c·r_Z^d  =  μ_c·Z*^d − δZ^c·M δZ^d,      r_Z^d = μ_d,vo − M Z^d
```

off at second order, at most `4 ‖r_Z^c‖ ‖r_Z^d‖ / λ_min(M)` an element,
and symmetric in c and d but for rounding, which each pair's mean
discards. `hessian_response` forms it on the host beside the dipole's
term, from Z, μ_vo and the three columns' residual vectors, which the
solve leaves on gpu0 (`HessianResponseOutput::polarizability`), and
`hessian` writes it. The explicit part and
the S term are
`fb-integrals-host`'s, the dipole integrals' derivative at D
(`r_moment_gradient`) and the overlap's gradient at `W_c = 2 C_o
μ_c,oo C_oᵀ`; the products `C_pᵀ μ_c C_o` and W_c are `n_ao² n_occ`
loops on the host, beside the response's `n_aux` times more. A neutral
molecule's derivative does not depend on the origin; a charged one's
does, as PySCF's. `∂μ/∂Q` is one gemm on gpu0 against the eigenvectors
of the harmonic analysis, read with its eigenvalues.

**The quadrupole's and the octupole's derivatives** (#2641), under
`[scf.response] moment_derivatives` 2 and 3, are the same four terms at orders
2 and 3, raw Cartesian moments about the same origin, each Cartesian
power e of the order in `r_moment::components`' order, at `x = 3 A + k`,

```text
∂M_e/∂x = Z_A e_k (R_A − O)^(e − 1_k) − Σ D ∂M_e/∂x − 4 Σ_ai U^x_ai M_e,ai + 2 Σ_ij S^x_ij M_e,ij
```

in one routine with the dipole's, which is its order 1, one order's
integrals in gpu0's pinned scratch at a time (`n_c n_ao²`, 10 at the
octupole). **Their U term is read in the stationary form too** (#2699,
reversing #2641's first-order read): each power's own response, `M Z^e
= M_e,vo`, is solved beside the dipole's in the last batch's CPHF, and
`M_e·U^x + Z^e·r^x` stands for `Σ_ai U^x_ai M_e,ai`, off at most `4
‖r_Z^e‖ ‖r^x‖ / λ_min(M)` an element where U read as solved was off by
`4 ‖M_e,vo‖ ‖r^x‖ / λ_min(M)`, 7e-5 e bohr² for the skew water's
octupole at the 1e-6 default. `hessian_response` forms every order's in
one host loop beside the dipole's (`moment_response(order)`), `3 n_atom
vo` products a power, and the record carries them as
`quadrupole_response` and `octupole_response` with their columns'
residuals. The cost is the columns: 3 + 6 = 9 at the quadrupole and 3 +
6 + 10 = 19 at the octupole, where the dipole alone has 3, so the last
batch solves `3 s + 9` or `3 s + 19` columns (water's one batch 9 + 19 =
28, against 12); every sweep's product of that batch runs over them, and
each column's B, U, right-hand side `M_e,vo` and solver vectors on gpu0
narrow the atom batch (`atom_batch` sizes every batch for `3 s + m`);
the S^x stack and the pinned staging widen to the octupole's 10 `n_ao²`
or the last batch's U where a batch is narrower. The default, 1, solves
the dipole's 3 alone and holds what it did. No pass of their own: they
ride the last batch's sweeps, and its sweeps are the most any of its
columns takes. Their
check is the translation sum `Σ_A ∂M_e/∂R_Ak = e_k M_(e − 1_k)`, the
order below's moment, the total charge at the dipole.

**The moments' second derivative has no consumer, by decision.**
`fb-integrals-host`'s `r_moment_hessian::moment_hessian` is the moment
integrals' second nuclear derivative at any order from the dipole to the
octupole, contracted with a matrix, the port of
`experimental/one_electron_hessians`' `moments_hessian`. A second
derivative of a moment becomes a property, the electrical anharmonicity,
only through second-order response, and no step builds one, so no step
reads it.

### What a run writes

`hessian.npy`, `3 n_atom × 3 n_atom` float64 in hartree/bohr², exactly
symmetric, in the xyz file's atom order; and `hessian.json`:

- `asymmetry`, the largest |H − Hᵀ| of the terms' sum, which symmetrizing
  discards;
- `sum_rule`, the largest |Σ_A H[3 A + k][y]|;
- `cphf`: `sweeps`, the most a batch took; `passes`, the response's J/K
  passes; `residual`, the largest column's true residual;
- `frequencies`, in cm⁻¹, and `gradient_max_abs`;
- `intensities`, each frequency's IR intensity in km/mol, and
  `dipole_derivative`, `3 n_atom` rows x of `∂μ_c/∂x` in e;
- `polarizability`, the static `α_cd`, three rows of three in bohr³;
- under `terms = true`, `terms`: `one_electron`, `nuclear_repulsion`,
  `coulomb`, `exchange`, `response`, the split of PySCF's
  `df.hessian.rhf` and the C++ tree's references.

The gradient's products are written too, as the chain ran it.

### The bars

Each is fixed where it is set and held by one run. The references are
`steps/tests/data/hessian_reference.py`'s, PySCF's `df.hessian.rhf` over
the same fitting set: a skew water and a skew formaldehyde in cc-pVDZ /
cc-pVDZ-JKFIT, and the water in cc-pVTZ / cc-pVTZ-JKFIT. The cases held
to PySCF but the full-chain skew water in cc-pVDZ, at the default, and the stretched dimer's run the CPHF at 1e-10, the tolerance
they were derived at (`steps/tests/common`'s `TIGHT_CPHF`), not at the
default; the default is held to them by a case of its own (the table's
row for it).

**The default tolerance, by analysis** (#2484). The response term and the
dipole derivative are each off at second order ("The equations",
"Intensities"): at most `4 ‖r^x‖ ‖r^y‖ / λ_min(M)` hartree/bohr² an
element of H, and `4 ‖r_Z^c‖ ‖r^x‖ / λ_min(M)` e an element of `∂μ/∂x`.
M's smallest eigenvalue is the reference's stability margin, which the
`stability` step reports, and about the smallest `ε_a − ε_i` or under. At
a tolerance τ on every column the bound is `4 τ² / λ_min`: at τ = 1e-6
and λ_min = 0.1 hartree, 4e-11, which leaves a margin of 2,500 under the
1e-7 bar on H and 250 under the 1e-8 bar on `∂μ/∂x`, and stays under both
bars down to λ_min = 4e-5 and 4e-4 hartree. So the default is 1e-6. A
tenfold looser 1e-5 leaves `∂μ/∂x` a margin of 2.5 at the same gap, too
thin for a near-degenerate reference. U itself is off by `M⁻¹ r`, about
1e-5 at that gap: a step that reads U at first order carries it.

| Held | Bar | From | The C++ tree measured |
|---|---|---|---|
| Each host second derivative against a central difference of the host gradient | the difference's own error | h = 1e-4 bohr | |
| Coulomb's and exchange's explicit terms against PySCF's `_partial_hess_ejk` | 1e-9 | the fit's solves at the JKFIT sets' conditioning | 9.1e-11 |
| U against PySCF's CPHF solutions | 1e-8 | both solves' tolerance, 1e-10 (`TIGHT_CPHF`, not the default), over the smallest ε_a − ε_i | 5e-11 |
| `H_resp` against PySCF's total less its explicit part | 1e-7 | the two CPHF residuals at second order over λ_min (the stationary form), and the SCF's commutator through B, a few hartree/bohr | 9.1e-12 |
| The total and each term against PySCF | 1e-7 | the same | 1.3e-10 |
| U and `H_resp` with `[eri] fp32_copy` on the fitted passes, on the MO store's products and on the triangle's, the skew water at `TIGHT_CPHF` (`fb-scf`'s `cphf_device.rs`, #2765, #3027, #3671), and each true residual | 1e-8, 1e-7 and ten times the tolerance | the fp64 solve's: the fp32 sweeps' error is the recurrence's drift, which the restart from U discards ("The solver") | |
| The skew ZnH2's Coulomb term and total against PySCF (cc-pVTZ / cc-pVTZ-acCD-6-6), its other terms at 1e-7 | `κ ε √n_aux` times the Coulomb term's largest element, 1.0e-6 | the fit's solves at the acCD metric's conditioning, below; 2.7e-7 measured on the RTX 3080 | |
| The sum's asymmetry | 1e-10 of max \|H\| | each term is symmetric to rounding | 1.4e-14 |
| The translational sum rule | 1e-8 | the CPHF tolerance, over the second index | 8.7e-12 |
| U's sum over the atoms, per axis, in norm (the stretched water dimer, unscreened) | the residuals' sum and the right-hand sides' rounding over M's smallest eigenvalue, floored on the host; 9.6e-10 | the CPHF identity ("The equations"); 2.7e-11 measured on the RTX 3080 | |
| The Hessian at the default screen against the unscreened one, the stretched water dimer | the dropped columns' measured bound, 3.2e-12, through their second derivative and the response part, each CPHF's residual through U, and the orbitals' turn over M's floor through an estimated scale of the Hessian's dependence on them; 1.1e-6 | first order in what moves, the gradient's screen bar one derivative on (`hessian_device.rs`): an estimate, not a proven bound, leaving out the kept columns' term, which needs the fitted Bˣ's occupied-occupied block and ‖B^{xy}‖, never read back; 4.0e-12 measured on the RTX 3080 | |
| The cross terms over localized pairs against the canonical ones, a water dimer 12 bohr apart at the fewest columns a batch the plan allows (`df_hessian_device.rs`) | every pair kept: 1e-10 of each term's largest element, the order of the sums; τ = 3.2e-6: 1e-6 an element; the same batches with their orbitals shuffled apart, τ = 3.2e-6: the same pairs kept, and 1e-10 of each term's largest element of the unshuffled run | the rotation is exact; the dropped pairs' `2 r^x · r^y` at first order, the bar the count chose (#2701), an estimate, not a proven bound; a permutation moves only the order of the sums | |
| The total against a central difference of `[scf]` with `[gradient]` | 1e-5 | h = 1e-3 bohr, the difference's truncation, each displacement a full SCF | 3.6e-7 |
| Forced batches (one atom a batch, three densities a pass), a ring of one, two GPUs, each against the plain run | 1e-10 of max \|H\| | the order of the sums | 1.4e-12 |
| Water's frequencies at its DF-RHF minimum against PySCF's | 1e-3 cm⁻¹ | the Hessian's 1e-7 through the mass-weighting | 4.3e-6 |
| The dipole derivative against PySCF's (`scf/gpu/tests/data/dipole_derivative_reference.py`), the skew water and formaldehyde and water at its minimum | 1e-8 e | U's and Z's errors at second order (the stationary form), `4 ‖r_Z‖ ‖r‖ / λ_min`, under 1e-18 at 1e-10; the orbitals' at the SCF's commutator, 1e-10, through `4 ‖μ_c,vo‖`, a few bohr | |
| The response part H_resp and the dipole derivative, what reads the tolerance, at the default `[scf.response] tolerance` against the same at 1e-10, the skew water (`hessian_device.rs`) | `4 (‖r‖² + ‖r‖²_tight) / λ_min` hartree/bohr² and `4 (‖r_Z‖ ‖r‖ + the tight run's) / λ_min` e, the runs' largest residuals, λ_min floored by the `stability` step's lowest eigenvalue less its residual; plus each of the two runs' rounding (#2662): the computed residual `B − M U`, read at first order by `B̃`, off by `2 √(n_aux n_ao²) ε λ_max ‖U‖` (the J/K pass's sums behind each element of `M U`), through `4 ‖U‖` in H and `4 ‖Z‖ ≤ 4 ‖μ_vo‖ / λ_min` in `∂μ/∂x`; the closing products' `4 √(n_vir n_occ) ε` of `λ_max ‖U‖²` and `‖μ_vo‖ ‖U‖`. λ_max is M's largest diagonal element, the largest `ε_a − ε_i`, an estimate of ‖M‖. The total is not compared: its other terms take no U, and the explicit pass's atomic sums move them from run to run by 2 to 8e-12 on the gfx1200, more than this bar, which the forced-batches row holds | the stationary forms' second-order bound (above) and the rounding of two whole response calculations, not of one product, one run each; the residual is each column's absolute Euclidean norm, the stop's and the bound's; on the gfx1200, 2.1e-13 against 3.8e-12 hartree/bohr², 5.5e-14 against 2.4e-11 e | |
| The static polarizability against PySCF's dense solve of the same CPHF over the fit (`dipole_derivative_reference.py`, itself held to a finite field of its DF-RHF dipole within 1e-5 bohr³), the skew water and formaldehyde (`hessian_device.rs`, `polarizability_bar`) | `16 ‖μ_vo‖² τ / λ_min²` bohr³ plus `4 ‖r_Z‖² / λ_min`: the two codes' orbitals each off by a rotation of the SCF's commutator τ = 1e-10 over λ_min, through μ_vo and through M at about `8 ‖μ_vo‖² / λ_min` each, an estimate; the solve's at second order (the stationary form); 2.4e-8 and 2.3e-7 | the orbitals' at first order, the CPHF's at second; 1.1e-10 and 2.9e-10 measured on the gfx1200 | |
| The skew water's quadrupole and octupole derivatives against PySCF's (`dipole_derivative_reference.py`), at `TIGHT_CPHF`, and their translation sum | the dipole's 1e-8 e scaled by the order's largest `‖M_e,vo‖` over the dipole's, plus U's first-order `4 ‖M_e,vo‖ τ / λ_min` at the reference's M: 2.0e-8 e bohr and 5.4e-8 e bohr²; the sum within 1e-8 plus that error over √n_atom | the dipole's terms through the moment integrals, and U read at first order, as it was read before #2699: since the stationary form ("Intensities") that term is a loose bound the case keeps unchanged; 7.5e-11 and 2.7e-10 measured on the RTX 3080 | |
| The skew water's quadrupole and octupole derivatives at the default `[scf.response] tolerance` against the same at 1e-10 (`hessian_device.rs`, #2699) | the dipole derivative's bar above at each order's own: `4 (‖r_Z^e‖ ‖r‖ + the tight run's) / λ_min` plus each run's rounding through `4 ‖M_e,vo‖ / λ_min` and `4 √(n_vir n_occ) ε ‖M_e,vo‖ ‖U‖`, `r_Z^e` and `‖M_e,vo‖` the order's largest | the stationary form's second-order bound; U read at first order would miss by `4 ‖M_e,vo‖ ‖r‖ / λ_min`, 7e-5 at the octupole | |
| Water's IR intensities at its minimum against PySCF's `harmonic_analysis` modes and the same K | 1e-2 km/mol | `2 K ‖∂μ/∂Q‖ δ(∂μ/∂Q)`: the modes turn by the Hessian's 1e-7 over the stretches' gap, 0.031 hartree/(bohr² Da), 3e-6, through `‖∂μ/∂x‖ / √m_H`, about 1.5 e/√Da, at `‖∂μ/∂Q‖` ≈ 0.3; 3e-3 | |

The skew ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on the zinc and
l = 7 and 8 in its fitting set, holds its Coulomb term and total to a bar
of its own. cc-pVTZ-acCD-6-6's metric on it is conditioned at κ = 3.5e7,
against the JKFIT sets' 2.5e6 on the water, and each code's Cholesky
solve then carries a relative error of about κ ε per column, accumulated
over the n_aux = 680 rows as rounding of random sign, √n_aux, onto a
Coulomb term whose largest element is 5.07 hartree/bohr²:
`3.5e7 · 2.2e-16 · √680 · 5.07` = 1.0e-6. The reference's own error sets
its floor: the script rerun on another host moved its Coulomb term by
2.0e-7, and PySCF's Coulomb term breaks the translational sum rule by
1.05e-7 (its total by 1.1e-7), where the device's whole Hessian is held
to the sum rule's 1e-8 and to the asymmetry bar. The one-electron,
exchange, response and nuclear-repulsion terms keep 1e-7: none reads the
fit but exchange, whose term is thirty times smaller.

### Where the code went

| Piece | Where |
|---|---|
| d²S, d²T, d²V and d²(P\|Q) contracted, each from a spherical M, on the crate's pool, by translational invariance over the bra-bra block (each task writes its own atom's rows, so `per_atom` is not generalised) | `fb-integrals-host`, `s_overlap_hessian.rs`, `t_kinetic_hessian.rs`, `v_potential_en_hessian.rs`, `df_metric_hessian.rs` (#2144, #2145); its cases `integrals/host/tests/host/one_electron_hessian.rs` and `metric_hessian.rs` |
| V_nn's second derivative, beside its gradient, which moved there from `one_electron_gradient` | `fb-basis`, `basis/src/molecule.rs` (#2144) |
| S^x, T^x, V^x as matrices for a run of atoms; M¹ | `fb-integrals-host`, `one_electron_derivative.rs` and `df_metric_hessian.rs` (#2146, #2145); by shell pair beside the SCF and gathered, `hessian_store.rs` and `df_metric_hessian.rs`'s `metric_first_*` (#2586) |
| `build_jk` over many densities, and `Density::Shared` | `fb-integrals`, `df_eri/manager.rs`, `pass.rs` and `layout.rs` (#2147, #2150); its cases `integrals/gpu/tests/device/jk_many_device.rs` |
| `ssd2eri3` and `ssxeri3`, emitted, committed, each with its C entry point and safe binding | FelizJueves; `tools/emit/df_hessian_kernels.py` and `df_gradient_kernels.py`; `integrals/kernels/`; `fb-integrals-sys` (#2151, #2152); its cases `integrals/gpu/tests/device/three_center_hessian.rs` and `three_center_derivative.rs` |
| The lockstep PCG, carved once a run and solving batch after batch | `fb-recipes`, `fb_recipes::pcg`, beside `davidson` and `diis` (#2148, #2873) |
| `one_electron_hessian` | `fb-steps`, `steps/src/steps/one_electron_hessian.rs` (#2153); its case `steps/tests/device/one_electron_hessian_device.rs` |
| The one-electron store: `HessianLayout`, V's kept pairs, the blocks and their contractions; `hessian_shell` | `fb-integrals-host`, `hessian_store.rs`, the blocks in `s_overlap_hessian.rs`, `t_kinetic_hessian.rs` and `v_potential_en_hessian.rs`; `fb-steps`, `steps/src/steps/hessian_shell.rs` (#2500); its cases `integrals/host/tests/host/hessian_store.rs`, `steps/tests/host/steps_host.rs` and `steps/tests/device/hessian_shell_device.rs` |
| `EriManager::hessian`: the explicit pass, then the cross terms | `fb-integrals`, `df_eri/hessian.rs`, the launch in `df_eri/gradient.rs` (#2154, #2156); its cases `integrals/gpu/tests/device/df_hessian_device.rs` |
| `EriManager::jk_derivative` | `fb-integrals`, `df_eri/jk_derivative.rs` (#2155); its cases `integrals/gpu/tests/device/jk_derivative_device.rs` |
| The CPHF's system: M's product, its preconditioner and the PCG as one type, its scratch declared by `Cphf::new` | `fb-scf`, `scf/gpu/src/cphf.rs`, over `fb_recipes::pcg` (#2592, moved by #2878); its case in `scf/gpu/tests/cphf_device.rs`, on water's committed orbitals (#2882) |
| `hessian_response` | `fb-steps`, `steps/src/steps/hessian_response.rs` (#2157); its three phases `fb-scf`'s, `scf/gpu/src/hessian_response.rs` and `hessian_response/` (#3642, #3670); its chain case `steps/tests/device/hessian_response_device.rs`, its numbers' `scf/gpu/tests/cphf_device.rs` (#3671) |
| `response_hessian`, stage 4 of the response part as the SCF's own step | `fb-steps`, `steps/src/steps/hessian/response.rs`; its body `fb-scf`'s `ProductSpans`, `scf/gpu/src/hessian_response/products.rs` (#3932); its cases those of `hessian_response` |
| The manager's calls across every GPU | `fb-integrals`, `df_eri/` (#2159) |
| `df_hessian` and `hessian`, the config, the products, the example; the masses and the harmonic analysis | `fb-steps`, `steps/src/steps/hessian/`, `bus.rs`, `examples/hessian.toml`; `fb-recipes`, `recipes/gpu/src/harmonic.rs`, moved by #2872, its own cases there; `fb-core`, `ISOTOPE_MASSES` (#2149, #2158); its cases `steps/tests/device/hessian_device.rs` and `steps/tests/device/examples.rs` |
| The Hessian against a difference of the gradient, and water's frequencies | `steps/tests/device/hessian_device.rs` (#2160) |
| The dipole integrals and their derivative contracted; the dipole derivative from U, the IR intensities | `fb-integrals-host`, `r_moment.rs`, `r_moment_gradient.rs`, their cases `integrals/host/tests/host/r_moment.rs` and `r_moment_gradient.rs`; `fb-steps`, `hessian/sum.rs`, and `fb-recipes`' `harmonic.rs`, its cases in `steps/tests/device/hessian_device.rs`; `fb-core`, `KM_PER_MOL_PER_E2_DALTON` (#2183) |
| The quadrupole's and the octupole's derivatives, `[scf.response] moment_derivatives` | `fb-steps`, `hessian/sum.rs` and `bus.rs`, its case in `scf/gpu/tests/cphf_device.rs` against `scf/gpu/tests/data/dipole_derivative_reference.py`'s orders 2 and 3 (#2641, moved from fb-steps by #4398) |

`experimental/one_electron_hessians` keeps its dipole and quadrupole
Hessians and stays, as `one_electron_gradients` did.

### What a run measured

`[scf]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT, the CUDA release
binary at ccba2d27 (built at 50769a40, whose sources it shares), one
run a row on 2026-12-01, with `[eri]`, `[scf]` and `[hessian]` at their
defaults and `[resources]` at `host_task_threads = 4` and
`host_compute_threads = 4`. The card is one RTX 3080 (sm_86, 10 GB),
`devices = [0]`. That one card is also every visible card here: this
box has one CUDA card, so the one-card and every-card runs are the
same run. Times are each step's run from `timing.json`. The atom batch,
sweeps and passes are `hessian_response`'s report line and
`hessian.json`'s `cphf`. A pass holds `3 s` densities, s the atom batch,
fewer as columns stop. `one_electron_hessian` runs on the host beside the
device steps, and `hessian_response` holds the manager's lock between
the SCF and `df_gradient`. Water is `examples/water.xyz` and benzene is
`tests/data/benzene.xyz`. The glycine chains are
`tests/data/gly5.xyz` and `gly10.xyz`.

| Molecule | nao / naux / nocc | SCF | `df_gradient` + `gradient` | `one_electron_hessian` | `df_hessian` | `hessian_response` | `hessian` | Atom batch, densities a pass | CPHF sweeps / passes | Process wall |
|---|---|---|---|---|---|---|---|---|---|---|
| water (3 atoms) | 24 / 116 / 5 | 0.027 s | 0.064 s | 0.004 s | 0.18 s | 0.22 s | 0.001 s | 3 atoms, 9 | 13 / 15 | 0.9 s |
| benzene (12 atoms) | 114 / 558 / 21 | 0.16 s | 0.098 s | 0.13 s | 1.39 s | 4.04 s | 0.004 s | 12 atoms, 36 | 18 / 20 | 6.3 s |
| gly5 (38 atoms), at #2187 | 379 / 1861 / 80 | 6.74 s | 1.85 s | 3.05 s | 65.9 s | 855.5 s | 0.026 s | 38 atoms, 114 | 21 / 23 | 932.8 s |
| gly5, at #2484's default `[scf.response] tolerance` of 1e-6 | 379 / 1861 / 80 | 6.62 s | 1.45 s | 3.42 s | 47.3 s | 545.3 s | 0.16 s | 38 atoms, 117 | 16 / 18 | 603 s |
| gly5, `[scf.response] explicit_orbital_hessian = true` (#2491) | 379 / 1861 / 80 | 6.59 s | 1.49 s | 0.29 s | 46.9 s | 74.4 s, `mo_store` 1.99 s besides | 0.17 s | 38 atoms, 117 | 16 / 1 | 134 s |
| gly5, `[scf.response] mo_store_product`, the default since #2483 | 379 / 1861 / 80 | 6.53 s | 1.43 s | 0.05 s | 47.1 s | 206.6 s, `mo_store` 1.81 s besides | 0.16 s | 38 atoms, 117 | 16 / 0 | 266 s |
| gly5 at 3bf97772, the defaults (#2496) | 379 / 1861 / 80 | 6.58 s | 1.34 s | 0.05 s | 47.3 s | 207.4 s, `mo_store` 1.82 s besides | 0.17 s | 38 atoms, 117 | 16 / 0 | 267 s |
| gly5 at 3bf97772, `[scf.response] explicit_orbital_hessian = true` (#2496) | 379 / 1861 / 80 | 6.67 s | 1.38 s | 0.06 s | 47.3 s | 39.5 s, `mo_store` 1.84 s besides | 0.16 s | 38 atoms, 117 | 16 / 0 | 99 s |
| gly5 at 34f11443 with #3556, `[scf.response] explicit_orbital_hessian = false`, the default before it | 379 / 1861 / 80 | 8.23 s | 1.16 s | 0.03 s | 39.4 s | 211.1 s, `mo_store` 2.85 s besides | 0.87 s | 38 atoms, 117 | 16 / 0 | 276 s |
| gly5 at 34f11443 with #3556, the defaults: the triangle | 379 / 1861 / 80 | 6.39 s | 1.12 s | 0.04 s | 39.1 s | 39.4 s, `mo_store` 1.56 s besides | 0.17 s | 38 atoms, 117 | 16 / 0 | 96 s |
| gly10 (73 atoms) at 3bf97772, `[resources] device_cap_mib = 7168` (#2496) | 734 / 3606 / 155 | 52.5 s | | 0.22 s | 866.4 s | not finished: the derivative J/K 257.0 s, then the first batch's G(D_S^x) and one sweep 12.5 s; by those, about 7,700 s | | 1 atom, 3 | stopped at 1 | about 8,900 s by the count |

The two rows at 34f11443 with #3556 are one binary, the CUDA release
build of that branch, one run each on 2026-12-11 under the card's lock
with no other process on it, each SCF from SAD, `[resources]` as above;
the first sets the key `false`, which is the path the unset key took
before #3556, the second leaves it unset, and setup turns it on, the
2.29 GB triangle and the 1.07 GB store well inside the host cap. Both
stop in 16 sweeps at a largest true residual of 9.9e-7, and their
Hessians agree within 2.2e-12 hartree/bohr² of 0.970. The response step
goes from 211.1 s to 39.4 s, the run from 276 s to 96 s, as milestone
68 measured with the key set (276.1 s and 88.8 s, #3187).

The gly5 row is the binary built from 87ac17de with #2187's change,
the same card, inputs and `[resources]`, its run capped at 1500 s. Its
two earlier runs, at ccba2d27 and at b684509d (#2185), were killed at
the cap. The first spent its time in the derivative J/K's [l on A] K
term, an `n_ao × n_ao × n_ao n_blk` gemm against Z zero-padded outside
A's rows for every aux atom, k and run atom. #2185 contracts each run
atom's K terms over its own rows, and the derivative J/K now takes
23.6 s. The second ran out of time in `df_hessian`'s cross terms, which
then walked the aux atoms again for every pair of atom batches: six
286 MB slots, so three atoms a batch, 13 batches and 91 walks. They now
walk once per batch of occupied columns. The 1.99 GiB ERI buffer holds
13 columns of `3 n_atom n_aux n_occ` doubles (136 MB each), evened to
seven walks of 12 columns, about 9 s a walk (#2187).

The #2484 row is the release binary of that PR, the same card, inputs
and `[resources]`, under the card lock, one run on 2026-12-05: the CPHF
stops at 1e-6, the largest true residual 9.9e-7, with the dipole's three
columns beside the 114 coordinates. 16 sweeps against 21; G(D_S^x) and
the CPHF take 527 s, the CPHF's 17 passes 489 s, 29 s a pass of 117
densities; the derivative J/K 15.2 s.

The #2491 row is the release binary at 75ca0186, the same card, inputs
and `[resources]`, under the card lock, one run on 2026-12-05, with
`[scf.response] explicit_orbital_hessian = true`; the key-off row beside it
is #2484's, whose path this option leaves as it was. `mo_store` builds
the 1.07 GB MO store in 1.99 s; the explicit orbital Hessian's 2.29 GB
triangle is built in 16.6 s at aux batches of 236 rows. G(D_S^x), its
one J/K pass of 114 densities, and the CPHF's 16 sweeps and closing
product, each a pass over the triangle streamed from the host, take
42.8 s together, against 527 s on the fitted pass; the largest true
residual is 9.9e-7 as there. The derivative J/K takes 15.0 s. The
process's setup, budget and execute are 134 s, against 603 s.

The #2483 row is the release binary of that PR on 32aa0c51, the same
card, inputs and `[resources]`, under the card lock, one run on
2026-12-05, `[hessian]` at its defaults, so `mo_store_product` on:
G(D_S^x) and the CPHF's products are the MO store's ("The CPHF's product
from the MO store"), and the step makes no J/K pass. The response
phase, G(D_S^x) and the CPHF's 16 sweeps and closing product, takes
193.3 s against #2484's 527 s on the fitted passes, 0.37 of it, which is
the count's 0.37 of a fitted pass's two gemm stages (98 % of a pass,
"One response pass by stage"); the largest true residual is 9.90e-7, as
there. The derivative J/K takes 13.4 s and `mo_store` builds the store
in 1.81 s. The process's setup, budget and execute are 266 s, against
603 s. `explicit_orbital_hessian` stays the faster at gly5 (134 s), its
sweeps a stream of the 2.29 GB triangle; the store's products hold no
`(n_vir n_occ)²` on the host, which at gly10 is about 32 GB.

The #2496 rows are the release binary at 3bf97772 (the merge of #2483,
after #2481, #2482, #2484, #2490, #2491, #2495, #2500, #2528, #2586,
#2626 and #2629), the same card, inputs and `[resources]`, under the card
lock, one run a row on 2026-12-05; every other key at its default, so
`[scf.response] tolerance` 1e-6 and `mo_store_product` on. At the defaults
gly5's 267 s are `hessian_response` 207.4 s (78 %), its derivative J/K
13.4 s and its response phase, G(D_S^x) and the CPHF's 16 sweeps and
closing product from the MO store, 194.0 s (73 % of the run);
`df_hessian` 47.3 s (18 %), the SCF 6.6 s and the rest under 3 s, the
one-electron store's 2.5 s beside the SCF. With the explicit orbital
Hessian the response phase is 25.8 s: the 2.29 GB triangle's build
16.5 s, and G(D_S^x), from the MO store since #2483, with the 16 sweeps
and the closing product 9.3 s, against 42.8 s at #2491, whose G(D_S^x)
was a fitted pass. Its 99 s are `df_hessian` 47.3 s (48 %),
`hessian_response` 39.5 s (40 %) and the SCF 6.7 s. The two Hessians
agree within 2.2e-12 of max |H|, each with the largest true residual
9.90e-7. So at gly5 `df_hessian` leads once the key is on, and the
response phase at the default.

gly10 does not run on this card at the defaults: the plan's least, the
ERI buffer at one atom a batch (5.32 GiB, `[eri] mem_per_gpu` unset) with
the step scratch, is 6.73 GiB of device memory against the 3080's
defaulted cap of 4.90 GiB (the free memory less the 4 GiB floor of
`device_margin`), and the budget refuses it. (That run's fallback to the
fitted passes, since removed, fired on that refusal too, and its line
named the host cap, which the store is far inside; #2722.) A wider batch does not fit
either: at `device_cap_mib = 8192` an `[eri] mem_per_gpu` of 6 GiB
charges 8.53 GiB. So the gly10 row is at `[resources] device_cap_mib =
7168`, one atom a batch, with `[scf.response] max_iterations = 1` to stop the
first batch after one sweep, and its CPHF is extrapolated from that
batch. The SCF, its 19 iterations at 2.69 s each, is 52.5 s, the
one-electron store's 10.6 s beside it; the 8.15 GiB MO store and the
constants 33.6 s more; the derivative J/K of the 73 one-atom batches
257.0 s (3.5 s a batch); the first batch's G(D_S^x) and one sweep, two
products of its columns from the store, 12.5 s, about 6 s a product.
The failed CPHF is reported at the run's end, so `df_hessian` ran after
it, 866.4 s. At gly5's 16 sweeps and the closing product, 73 batches of
17 products are about 7,700 s, and the run about 8,900 s, some 2.5
hours: six times the 1500 s cap the gly5 rows ran under. With
`explicit_orbital_hessian` the triangle is 32.2 GB on the host, built in
668 s at aux batches of 175 rows (13:10:35 to 13:21:43 of a second
probe, which the cap killed inside `df_hessian`); a product streams it,
about 3.8 s at gly5's 8.5 GB/s, so 73 × 17 products are about 4,700 s
and the run about 6,600 s, 4.4 times the cap. At one atom a batch a
product from either store is the stream's and a narrow gemm's, not its
multiply-adds: by the count all 222 columns' products from the MO store
are about 6 minutes a sweep, 17 sweeps about 1.7 hours on this card's
fp64 at any width (#2718 widens the batch for the store's product).
Since #3557 the triangle's CPHF runs in blocks of 109 coordinates, not
the batch's three, about 51 streams by the count where 1,241 were ("The
CPHF's column block"); not yet measured.

#### The atom batch's width

The widest atom batch is the fastest (#2182). gly10 in cc-pVDZ /
cc-pVDZ-JKFIT, `[scf]` with `[hessian]` with `[eri] mem_per_gpu =
17179869184` (16 GiB, all of B resident beside the buffer) and
`[resources]` as above, on one GH200 (sm_90, 96 GB), the CUDA release
binary at ecdc77cf, one run a row on 2026-12-03. The narrower rows cap
`atom_batch` below its widest by a local edit, not committed; every
row's Hessian is within 1.5e-12 of max |H| of the widest's. Times are
`hessian_response`'s run and its scopes in `timing.json`; batches,
sweeps and passes its report line.

| Atom batch, densities a pass | Batches | CPHF sweeps / passes | Derivative J/K | G(D_S^x) and CPHF | `hessian_response` |
|---|---|---|---|---|---|
| 17 atoms, 51 (the widest) | 5 | 21 / 115 | 58.8 s | 307.7 s | 383.9 s |
| 12 atoms, 36 | 7 | 21 / 160 | 67.2 s | 307.8 s | 391.6 s |
| 8 atoms, 24 | 10 | 21 / 229 | 87.8 s | 303.3 s | 408.4 s |
| 4 atoms, 12 | 19 | 21 / 436 | 136.2 s | 314.9 s | 468.3 s |

The response's passes cost by the density, not by the pass: four times
the passes at a quarter of the densities each is the same 303 to 315 s,
so the wider aux batch a narrower pass runs at buys nothing. The
derivative J/K walks the aux atoms once a batch, so it grows with the
batches, and the widest batch wins by that alone. The rest of the run
did not move: the SCF 10.4 s, `df_hessian` 71.2 s, 470 s in all at the
widest.

The rows above ran when the ERI buffer was sized to the derivative J/K
run of the batch alone (`EriManager::jk_derivative_least`, 6.4 GB at
17 atoms): its pinned staging, 48 MB at every width, held the host
ends of 52 response densities at one aux row, so 17 atoms was the
widest at every `mem_per_gpu` from 6 to 32 GiB. The buffer and its
staging now hold the batch's pass too ("What it holds"), so the batch
widens with the limit: 38, 58 and all 73 atoms at 7, 8 and 12 GiB
(#2398). 2 GiB and 4 GiB, set, hold no batch of one atom and are
refused; with the key unset the batches are sized within the least the
Hessian runs at ("What it holds"), and the plan holds a batch of an atom
or more on a card with room for it (#2397): one atom, the narrowest, in
a buffer of 5,596,120,848 bytes, which the unset key keeps. The table
above ran before #2428, at about 5.5 s a batch; a batch now launches only
its own cells, but still costs about a walk's launches (below). The
run's `info` line names the batch and the `[eri] mem_per_gpu` that
widens it: 9,326,233,488 bytes hold all 73 atoms in one batch, and a
byte under them does not (`steps/tests/host/hessian_host.rs`).

Since #2428 a batch builds only the cells it reads ("The passes", item
3): summed over the batches, each shell pair's cells twice and each aux
block's whole once, 2.91 walks of cells at one atom a batch against one
at the widest for gly5 (2.90 weighted by each cell's functions), counted
unscreened from the basis before the run. gly5 in cc-pVDZ /
cc-pVDZ-JKFIT, the derivative J/K alone (`EriManager::jk_derivative`
called by a local harness at a fixed C, not committed), release, on the
RTX 3080 under the card lock with no other process on the card, B
streamed, one run a row on 2026-12-04:

| Code | One atom a batch (38 batches) | Every atom in one | Ratio |
|---|---|---|---|
| before #2428 (3a27d126) | 231.9 s | 21.4 s | 10.9 |
| #2428 | 86.7 s | 18.5 s | 4.7 |
| 133e41da, after #2535 | 30.6 s | 13.9 s | 2.2 |
| #2528 | 28.1 s | 13.7 s | 2.1 |
| #2746, the columns in blocks | 28.3 s | 13.8 s | 2.1 |
| #2705, the row window | 16.6 s | 13.8 s | 1.2 |

The last two rows are the same walk on 2026-12-05, a harness of the same
kind, one run each, the screen at its default 1e-12 (unscreened, 32.9 s
against 14.5 s before #2528). The ratio was never the cells' 2.9.
`ssxeri3` runs one thread a cell, and an aux block's launch takes about
as long whatever its cells: under `nsys` at #2428 the one-atom run's 1444
blocks' launches took 1 to 9 ms each, as the widest's 38 did. #2535,
after those rows, cut the deep cells into sub-cells, and the ratio fell
to 2.2. Under `nsys` at 133e41da the difference is still the launches:
`ssxeri3` 15.8 s over 28,536 launches at one atom a batch against 1.5 s
over 810 at the widest, the gemms 12.1 s against 12.7 s. An outside-run
`⟨2,2,2⟩` launch took 3.75 ms against a whole block's 4.66 ms, its cells
one record product each, so cutting them finer buys nothing (each such
launch cut at its own pairs' split was tried: 29.8 s, not kept); the
time is one thread of a heavy class. So a batch walks the aux atoms
outside it with consecutive ones joined into one block while it fits
the room of the largest atom's, launched once a class and aux momentum
(#2528). In cc-pVDZ-JKFIT C, N and O carry 70 functions and H 23, so at
gly5 only hydrogens join, three at most, about a fifth of a one-atom
batch's launches: 28.1 s against 13.7 s. The pass over B's rows a batch
repeats was 1.4 s over all 38 batches streamed, against 0.9 s for the
widest's one, so holding every batch's G to take the passes together
would save under 1 s, and is not done.

A block outside the run is read only on the run's rows, so since #2705
`ssxeri3` writes it on those rows alone: the kernel takes a row window
`[row0, row0 + n_row)`, X at `P + nb (n + n_ao (m − row0 + n_row k))`,
and a cell computes and writes a side only where its shell starts in the
window (which a run's atom-aligned rows never cut). One aux atom's room
for X, `3 n_ao² n_blk` ("What it holds", unchanged), then holds
`n_ao / rows` times the largest atom's functions of an outside block,
and the aux atoms outside a one-atom run take a few blocks at
gly5, launched once a class and aux momentum, within the launches'
device cells and pinned bytes already sized. The packed rows of c, whose
room is the largest atom's, are taken that many functions at a time. The
last two rows above are the same harness at 505cb319 and with #2705, one
run each on 2026-12-05: 28.3 s against 16.6 s at one atom a batch, the
widest unmoved at 13.8 s, J^(x) and K^(x) within 2.0e-14 of max |K^(x)|
of the 505cb319 run at either width. The 2.8 s left is about one
widest walk's launches again per batch, the run atom's own block, and the
B passes a batch repeats; more than one thread a heavy cell would cut both
widths alike and is not done.

With the products from the MO store ("The CPHF's product from the MO
store") a batch makes no fitted pass, so since #2718 its least is its
derivative J/K run alone and the CPHF keeps one `n_ao²` sum, which phase
1 borrows to form F^(x), in place of one a density. The batch did not
widen: the run's `2 × 3 s n_ao²` J^(x) and K^(x) and one aux atom's X
are the larger of the two at every width (water's run 2.88 MB of device
bytes at one atom, its pass 0.06 MB), so gly10's batch is 37, 58 and 73
atoms at 7, 8 and 12 GiB, and 1 with the key unset, as before. What it
frees is the sums: gly5 in cc-pVDZ / cc-pVDZ-JKFIT at the defaults, one
batch of all 38 atoms, `k = 117`, `hessian_response`'s device scratch
is 703.84 MiB against 830.97 MiB at #2483, the 116 sums' 127.1 MiB.
On the RTX 3080, the CUDA release binary, under the card lock, one run
on 2026-12-05: the response phase 196.2 s in 16 sweeps against #2483's
193.3 s in 16, the derivative J/K 13.8 s against 13.4 s, the Hessian
within 2.5e-12 of max |H| of #2483's run. The time is the products', so
it does not move.

At gly10 with the products from the MO store, the old 17-atom plateau
against the widened 38-atom batch (#2427). The two widths are the least
`[eri] mem_per_gpu` that gives each, bisected over the dry plan:
6,437,011,456 B gives 17 atoms and 7,524,941,824 B gives 38. No key sets the
atom batch itself. The key also sizes the ERI buffer that the products'
aux batches stream B through, so the two runs differ in more than the
atom batch. The buffer is wider at 38 atoms: `df_gradient`'s aux batches
are at most 1351 rows there, against 1152 at 17 atoms. Neither keeps a
row of B resident.

The runs are gly10 in cc-pVDZ / cc-pVDZ-JKFIT with `[scf]` and `[hessian]`,
seeded from a converged SCF ("Timing a step at molecule scale" in
[`testing.md`](testing.md)), on one RTX A6000 (sm_86, 48 GB). They used
the CUDA release binary at 58401185 with `[resources]` as above, under the
card lock, one run a width on 2026-12-08.

A whole run at either width takes over an hour, past the cap these timings
ran under. So each width ran with `[scf.response] max_iterations = 1`.
That run times the derivative J/K of every batch, the first batch's
G(D_S^x) and B (`G and B`) and its one sweep, which is one product of the
batch's columns (`cphf`). These are the scopes in its log.

The CPHF is extrapolated from that one product, as follows:

- **Product cost.** A product costs by its columns. 219 coordinates and
  the dipole's three columns, which ride on the last batch, make 222.
- **Products a batch.** Each batch takes 13 sweeps, then one more product
  for the true residuals, so 14 products. 13 is the sweep count of the first
  38-atom batch in a run to convergence, which was stopped at the cap
  after it.
- **G and B.** Scaled the same way, by the 219 coordinates.

| Atom batch, `[eri] mem_per_gpu` | Batches | Derivative J/K | First batch's `G and B` | First batch's product | `G and B`, every batch | CPHF, 14 products a batch | `hessian_response` |
|---|---|---|---|---|---|---|---|
| 17 atoms, 6,437,011,456 B | 5 | 140.6 s, measured | 18.1 s for 51 columns, measured | 73.7 s for 51 columns, 1.44 s a column, measured | 78 s, extrapolated | 4,490 s, extrapolated | about 4,710 s, extrapolated |
| 38 atoms, 7,524,941,824 B | 2 | 135.9 s, measured | 39.8 s for 114 columns, measured | 158.6 s for 114 columns, 1.39 s a column, measured | 76 s, extrapolated | 4,320 s, extrapolated | about 4,540 s, extrapolated |

The 38-atom run to convergence checks the extrapolation. Its first batch
took 39.8 s in `G and B`, and 2,002 s in its CPHF of 13 sweeps and the
true residuals' product. That is 143 s a product against the one-sweep
run's 158.6 s, so the extrapolated CPHF is about 10 % high at that width,
and probably at the other too.

The wider batch saves about 170 s of some 4,700 s, 4 %:

- **The derivative J/K: 4.7 s.** Five batches against two cost 3 % more
  since #2705's row window, against the GH200's 58.8 s at 5 batches
  before #2428.
- **The products: the rest, 3.8 % a column.** Both runs make the same
  products of the same 222 columns, so that 3.8 % is the wider ERI
  buffer's aux batch, not the atom batch.

The time is the CPHF's products at any width. So nothing here reopens
"Batched only" ([`memory.md`](memory.md)).

#### The constants phase

`hessian_response`'s first scope, "constants", is M¹ on the host pool,
the constants filled on the step's thread, and their two uploads. Its
own work is small; its time is a wait for the host pool (#2399).
`one_electron_hessian` reads `densities` alone of the SCF's, so it starts beside
`hessian_response` as the SCF ends, and its V second derivative holds
every pool thread. rayon's workers take a job installed from outside
the pool, M¹ here, only when no task of the running one is left to
steal, so M¹ starts as V ends. gly5 as above, at ccffdea2, with the
phase's parts in trace scopes of a local edit; and a host-only bench
on a pool of 4 threads, the one-electron terms installed first and M¹
20 ms later:

| | gly5 | gly10 |
|---|---|---|
| M¹ alone, the bench | 0.025 s | 0.09 s |
| V's second derivative alone, the bench (T, S) | 2.9 s (0.06 s, 0.03 s) | 18.7 s (0.2 s, 0.09 s) |
| M¹ beside the one-electron terms, the bench | 3.07 s | 19.5 s |
| The run: `one_electron_hessian`'s integrals; the phase, its M¹ | 3.91 s; 3.93 s, 3.93 s | not run |
| The run: the fill; the uploads, enqueued | 34 µs; 42 µs | |

So #2182's 17 s at gly10 is V's second derivative on the GH200's four
pool threads. Taking M¹ off the pool would not remove it: the
derivative J/K's S^x, T^x and V^x builds are on the same pool and would
wait for V instead. The fix is where the one-electron Hessian runs, or
what V costs (#2457).

V costs less since #2457. Where its time went, on gly10 on the 4-thread
pool: a carried cc set repeats an atom's exponents across its
segments, so most of a pair of atoms' primitive pairs were the same
pair again, each with its 21 Hermite cubes and, per nucleus, its `R`
table and 21 dot products, each dot product one serial chain of FMAs.
Summing a pair of atoms' shell-pair blocks into one per distinct
primitive pair before the cubes are built, as the energy's `W` tables
are, skipping the negligible pairs and taking far nuclei's `R` in
closed form took it from 18.8 s to 0.94 s, of which the 21 dot products
and their fold were 0.71 s, the `R` tables 0.11 s, the cubes 0.03 s,
the expansions 0.01 s and the blocks 0.02 s. Walking each nucleus's `R`
once for all 21 dot products, the cubes interleaved, took the dot
products to about 0.14 s, the same bits. The host bench, a pool of 4
threads, cc-pVDZ, a random M, one run each:

| `potential_en_hessian` | gly5 | gly10 |
|---|---|---|
| before (00108725) | 2.90 s | 18.79 s |
| after | 0.084 s | 0.31 s |
| T's, for scale | 0.04 s | 0.15 s |

gly5's run as above, the CUDA release binary on the RTX 3080, before
and after, one run each:

| | before | after |
|---|---|---|
| `one_electron_hessian`'s integrals | 2.60 s | 0.81 s |
| The constants phase | 3.20 s | 0.82 s |
| The run's `execute` | 908.4 s | 909.6 s |

In the run the integrals take five to ten times the bench's time (a
second run, its CPHF loosened to stop early, had 0.44 s and the phase
0.78 s), and the phase is still well past M¹'s own 0.025 s. Ordering
the one-electron Hessian off the response's path is #2457's candidate
1 (#2648).

Since #2500 the second derivatives are `hessian_shell`'s store, built
beside the SCF ("The one-electron store"), and `one_electron_hessian`
only contracts it. gly5 as above, at the change's rebase onto f1f2f1f4
(so `[scf.response] tolerance` at its 1e-6 default, which moves the CPHF and
the wall time, not the phase), the CUDA release binary on the RTX 3080,
`log_level = "debug"` for the phase's scope, one run:

| | before (#2457) | after |
|---|---|---|
| The store: V's kept shell pairs of all, the dropped bound | | 11860 of 15753, 8.1e-13 |
| The store's bytes (S, T and V together) | | 335 MB (V's 319 MB) |
| `hessian_shell`'s build, beside the SCF (6.6 s) | | 1.38 s |
| `one_electron_hessian`'s integrals, then its contractions | 0.81 s | 0.059 s |
| The constants phase | 0.82 s | 0.66 s |
| The run's `execute` | 909.6 s | 609.1 s (the 1e-6 CPHF) |

The phase is still past M¹'s 0.025 s: `one_electron_gradient`, whose
contracted first derivatives also start as the SCF ends, took 0.66 s on
the same pool. What is left on the response's path is that step's
(#2648).

Since #2586 the first derivatives and M¹ are the same store's too, and
`hessian_response` gathers them ("The one-electron store"). gly5 as
above, one run at the change (on 490ed0ce), against #2500's run; the
"before" of the derivative J/K's S^x, T^x and V^x builds was not timed
apart, so it is read off the phase, whose J/K is the same:

| | before (#2500) | after |
|---|---|---|
| The store's bytes (second derivatives; first and M¹) | 335 MB | 335 MB; 94 MB |
| `hessian_shell`'s build, beside the SCF (6.5 s, ending at 7.96 s) | 1.38 s | 3.24 s, ending at 3.24 s |
| The constants phase (M¹; its gather) | 0.66 s | 0.072 s (0.072 s) |
| The derivative J/K phase (its first-derivative builds; their gathers) | 15.05 s (about 1.6 s) | 13.42 s (0.028 s) |
| The run's `execute` | 609.1 s | 596.4 s |

The store's build grew by the first derivatives' 1.9 s and still ends
before the SCF; about 2.2 s left the response's path.

So the candidate of #2648, ordering the one-electron Hessian off the
response's path, is not built: nothing of it is left on that path. gly5
as above, at 34303812, with `[scf.response] tolerance = 1e-2` to stop the
CPHF early (7 sweeps, which moves the wall time, not the phase),
`log_level = "debug"` and the phase's fill, uploads and `Cphf::carve` in
scopes of a local edit, one run on 2026-12-05; the times beside
the steps' names are `timing.json`'s, from the start of the execute:

| | gly5 |
|---|---|
| `hessian_shell`'s build, beside the SCF (1.36–7.89 s) | 2.50 s, ending at 2.50 s |
| `one_electron_hessian`, its contractions | 0.052 s, 7.89–7.94 s |
| `one_electron_gradient`, on the same pool | 0.67 s, 7.89–8.55 s |
| The constants phase, from 7.89 s | 0.052 s |
| Its M¹ gather | 0.052 s |
| Its fill; the uploads, enqueued; `Cphf::carve` | 23 µs; 45 µs; 74 µs |
| The derivative J/K's first-derivative gathers | 0.029 s |

The phase is M¹'s gather, twice the bench's 0.025 s for M¹, on a pool
it shares with `one_electron_gradient`, and it closes 0.6 s before that
step does, so it waits for none of it: what #2399 saw was V's second
derivative, which is now the store's, beside the SCF.

#### One response pass by stage

A response pass, split by `build_jk`'s `contract` stages
(`EriManager::build_jk`'s rustdoc): gly5 in cc-pVDZ / cc-pVDZ-JKFIT as above, the CUDA
release binary of #2482 on 35cd9ccb, so after #2484 (the 1e-6
tolerance and the stationary forms), #2491 (`[scf.response]
explicit_orbital_hessian`, off here) and #2500 and #2586 (the constants
phase at 0.054 s). It ran on the RTX 3080 under the card lock, one run a
column on 2026-12-05, with `sync_stages = true`, `[scf.response] tolerance =
1e-2` to stop the CPHF after 7 sweeps, and the rest at the defaults and
`[resources]` as above. All 1861 rows of B are resident at the defaults
on this card, so `rows of B` is the gather from them and no upload.

G(D_S^x)'s pass, the `G and B` scope's one `build_jk`, is the one pass
of the table: 114 `Density::Shared` densities, `L = C_o S^x_oo` against
`R = C_o`, in 19 aux batches. The CPHF's passes are the same operation
at its left factors `2 C_v U`, and their 8 passes (7 sweeps and the
true residual's product) split in the same shares:

| Stage | G(D_S^x)'s pass, fp64 | Share | The CPHF's 8 passes, fp64 | Share | G(D_S^x)'s pass, fp32 | Share |
|---|---|---|---|---|---|---|
| `rows of B`: the gather from the resident rows | 0.019 s | 0.05 % | 0.16 s | 0.10 % | 0.016 s | 1.0 % |
| `shared half-transform`, `X_Q = B_Q C_o`, once a batch | 0.117 s | 0.32 % | 0.94 s | 0.61 % | 0.004 s | 0.27 % |
| `half-transform`, `Y_Q = B_Q L`, each density | 13.38 s | 36.3 % | 55.82 s | 36.2 % | 0.446 s | 29.8 % |
| `K`: `Y Xᵀ + X Yᵀ` into the sums | 22.77 s | 61.8 % | 95.36 s | 61.8 % | 0.781 s | 52.1 % |
| `J`: `γ_Q = 2 X_Q · L` and `Σ_Q γ_Q B_Q` | 0.546 s | 1.48 % | 2.11 s | 1.36 % | 0.251 s | 16.7 % |
| `contract` | 36.84 s | | 154.42 s | | 1.499 s | |
| `broadcast` and `reduce`, one GPU | 0.006 s | | 0.024 s | | 0.007 s | |
| The solver's own work: `cphf` less its passes' `contract` and `reduce` | | | 0.12 s, 15 ms a pass | | | |

The shares are of `contract`, whose stages sum to it within 0.01 s. The
pass is the two gemm stages: `Y_Q = B_Q L` and the K products are
98.1 % of it, in the ratio 1 : 1.70 against the count's 1 : 2 (the K
products are two `n_ao × n_ao × n_occ n_aux` gemms, `Y_Q` one
`n_ao × n_occ × n_ao` per row), and run at 0.36 and 0.43 TFLOP/s, about
the card's fp64 rate. So the products `Y_Q X_Qᵀ`, the stage the vir-occ
block (#2483) removes, are **62 %** of a response pass; the solver's own
work between passes, the MO projections of each product (the left
factors `2 C_v U` and the carry `C_vᵀ G C_o`), its vector updates and its
two joined reads a sweep, is 0.08 % of the CPHF's time. Under the syncs
each stage drains before the next, so the stages are the device's and
the sum is a serial pass; the pass is gemm-bound, so the syncs cost
little: of the pass's 36.84 s, 36.67 s is the host blocked in its 8705
syncs, and 0.17 s is everything else on the host.

**The emulated-K row does not apply.** `[resources]
fp64_emulation_bits` (PR 2228) emulates the `f64` syrks alone
(`GpuResources::emulate_fp64`), K's products from `Density::Occupied`;
a `Density::Shared` pass's K is one gemm, `Y Xᵀ`, and its transpose
added once the batches are done (#2665), which stay native whatever the
key, so a response pass runs as it does without it.

**The fp32 row** is the same pass by the fp32 pass (`build_jk` given
`fp32`, with `[eri] fp32_copy = true`), the response's passes forced to
it by a local edit of `cphf.rs`, not committed, before #2752 gave
`OrbitalHessian` its `with_fp32`; its 10 aux batches are twice the fp64 pass's width. The
fp32 pass is **24.6 times** faster, 1.50 s against 36.84 s: the 3080's
fp32 rate is 64 times its fp64, and the J stage's gemvs and axpys, bound
by memory, rise to 17 % of it. So on this card fp32 early sweeps with an
fp64 residual would buy most of a sweep's cost; on a card with full-rate
fp64 the ratio is at most 2. The CPHF's 8 passes in fp32 took 6.25 s,
against 154.4 s in fp64, in the same 7 sweeps to the same largest
residual, 9.90e-3.

With `[scf.response] explicit_orbital_hessian = true` (#2491), the same run
otherwise: G(D_S^x)'s pass is the fitted one above, 37.25 s; the
triangle's build takes 16.5 s, and the CPHF's 8 products, each a pass
over the 2.29 GB triangle streamed from the host, 2.14 s together,
0.27 s a product against the fitted pass's 19 s. Its products have no
stages of their own.

#### fp32 early sweeps

gly5 as above, the CUDA release binary of #2765 on e1ee8a30, on the RTX
3080 under the card lock, one run a column on 2026-12-05, `[eri]
fp32_copy = true` in every column and **`[scf.response] mo_store_product =
false`**: at #2765 the MO store's products, the default, took no fp32
sweep; since #2188 they do, the second table below. `[resources]` and every other key as in "What a run
measured". The before column is the same binary with the bound unset, the
fp64 solve of main (a local edit read the bound from the environment
for these three runs, not committed). Times are `timing.json`'s.

| gly5, fitted passes, `fp32_copy` | Before: every pass fp64 | ρ = 1e-7 (the default) | ρ = 1e-5 |
|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 1 | 12 + 4 |
| At the restart: the recurrence's largest `‖r‖ / ‖B‖`; the true one | | 8.66e-6; 8.65e-6 | 8.66e-6; 8.61e-6 |
| The CPHF's J/K passes (the restart's and the true residuals' among them) | 17 | 19 | 18 |
| Largest true residual | 9.90e-7 | 9.98e-7 | 9.87e-7 |
| `cphf` scope | 335.97 s | **66.36 s** | 69.90 s |
| G(D_S^x)'s pass, fp64 in all three | 25.70 s | 25.35 s | 25.89 s |
| `hessian_response` run | 375.10 s | **105.01 s** | 109.42 s |
| Execute mode | 421.1 s | 150.5 s | 155.5 s |
| max \|H − H_before\| | | 6.5e-10 | 6.0e-10 |

The CPHF is **5.1 times** faster and the step 3.6 times. **The fp32
phase ended on the tolerance, not on ρ**: at ρ = 1e-7 every column's
fp32 recurrence reached `[scf.response] tolerance` (1e-6 absolute, about
9e-6 of the largest ‖B^x‖) in the 16 sweeps the fp64 solve takes, and
the restart's true residual followed it, so gly5's columns are still
above the fp32 floor where they stop. One narrow fp64 sweep finished the
columns the restart left over the tolerance. At ρ = 1e-5 the phase ended
four sweeps earlier and the four fp64 sweeps it left cost 3.5 s more:
late sweeps are narrow, the stopped columns dropping out, while the
restart's and the true residuals' passes are over every column, about
20 s each, and are what the fp32 phase cannot remove. So a bound under
`τ / ‖B^x‖` leaves the switch to the tolerance, which is the cheapest
switch above the floor; below the floor a bound costs fp32 sweeps, a few
percent of an fp64 one each, up to half `max_iterations`. The constant
is the Z-vector's 1e-7 ([`mp2_gradient.md`](mp2_gradient.md), "What a
run measured"), one bound for both solves. The three Hessians agree
within 6.5e-10 hartree/bohr², 150 times under the 1e-7 bar: the SCF is
the same in all three (the same fp64 loop after the key's fp32 turns, its
energy to 1e-15), so the difference is that of two solves stopped at the
same tolerance on different paths, which the stationary form carries at
second order ("The bars").

**On the MO store's products, the default** (#2188): gly5 in cc-pVDZ /
cc-pVDZ-JKFIT, `[scf]` with `[hessian]` and every key at its default
but `[eri] fp32_copy`, the CUDA release binary of #2188 on d2f02fe4, on
one RTX A6000 (sm_86, 48 GB) under the card lock, one run a column on
2026-12-08, `[resources]` as in "What a run measured". The seeded
columns start from a converged SCF ([`testing.md`](testing.md), "Timing
a step at molecule scale"); the loaded ones load it (`[scf] load`), so
both solves read the same SCF and their difference is the CPHF's alone.

| gly5, the store's products | `fp32_copy` off, seeded | on, seeded | off, loaded | on, loaded |
|---|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 1 | 0 + 16 | 16 + 1 |
| At the restart: the recurrence's largest `‖r‖ / ‖B‖`; the true one | | 8.66e-6; 8.67e-6 | | 8.66e-6; 8.67e-6 |
| Largest true residual | 9.90e-7 | 9.80e-7 | 9.90e-7 | 9.80e-7 |
| `cphf` scope | 158.35 s | **42.03 s** | 157.87 s | 42.31 s |
| `hessian_response` run | 175.69 s | **59.23 s** | 175.09 s | 59.59 s |
| The SCF's run, from the seed | 0.65 s, 2 turns | 2.93 s, 11 turns, 2 fp32 | loaded | loaded |
| Execute mode | 213.7 s | 99.3 s | 213.1 s | 97.4 s |
| max \|H − H_off\| of the same start | | 1.1e-8 | | 1.8e-12 |

The CPHF is **3.8 times** faster and the step 3.0 times, the run 2.2
times; `df_hessian` (33 s) now leads the step. The fp32 phase again
ended on the tolerance, every column's fp32 recurrence at 1e-6 in the
16 sweeps the fp64 solve takes. What is left of the 42 s is mostly the
restart's and the true residuals' fp64 products over every column,
about 10 s each, and the fp32 sweeps, bound now by the host's staging
of the store's rows. On one SCF the two Hessians agree within 1.8e-12
of max |H| (0.97): the solves stop at one tolerance on different paths,
which the stationary form carries at second order. Seeded, the key's
fp32 SCF turns leave a different converged SCF, within the SCF's own
tolerance, and its Hessian moves by 1.1e-8, the SCF's commutator
through B at first order, under the 1e-7 bar, as two seeded fp64 runs
differ from a loaded one (4.3e-9 here). The key stays off by default:
its side costs are not the CPHF's (the copy of B on the device and the
host, the SCF's fp32 turns), and on a card with full-rate fp64 the
fp32 sweeps buy at most twice.

**On the RTX 3080, and on the triangle's products** (#3027): gly5 as
above, the CUDA release binary of #3027 on 71449f8b with its change, one
RTX 3080 under the card lock, one run a column on 2026-12-09,
`[resources]` as in "What a run measured", every column loading one SCF
(`[scf] load`), so the columns differ by the CPHF alone. The defaults'
products are the MO store's; the explicit columns set `[scf.response]
explicit_orbital_hessian = true`, the triangle's.

| gly5, RTX 3080, loaded | defaults, `fp32_copy` off | defaults, on | explicit, off | explicit, on |
|---|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 2 | 0 + 16 | 16 + 1 |
| Largest true residual | 9.90e-7 | 9.80e-7 | 9.90e-7 | 9.92e-7 |
| `cphf` scope | 196.20 s | **52.69 s** | 6.66 s | **3.00 s** |
| The triangle's build (`orbital Hessian`) | | | 15.58 s | 15.40 s |
| `hessian_response` run | 213.90 s | 70.98 s | 40.65 s | 36.42 s |
| `df_hessian` run | 40.86 s | 39.91 s | 40.49 s | 40.34 s |
| Execute mode | 258.7 s | 114.9 s | 87.4 s | 80.8 s |
| max \|H − H_off\| (max \|H\| 0.97) | | 1.7e-12 | | 2.3e-12 |

On the store's products the CPHF is **3.7 times** faster on the 3080,
as on the A6000. On the triangle's it is **2.2 times**, 6.66 s to
3.00 s, but the run gains only 7 %: the triangle's pass was already
bound as much by its stream of 2.29 GB a sweep from the host as by its
fp64 arithmetic, and the fp32 sweeps halve the stream's bytes, cast as
they are staged, while the restart's and the true residuals' fp64
passes over every column stay. With the key the explicit run's
response phase is now its build, 15.4 s, and `df_hessian`, 40 s, leads
the run. Each pair agrees within 2.3e-12 of max |H|, the two solves
stopping at one tolerance on different paths; the explicit and store
products' off columns agree within 1.3e-12.

#### `df_hessian`'s explicit pass and cross terms

Where `df_hessian`'s time goes (#2495). gly5 as above, at 35cd9ccb with
the stages this table reads (`EriManager::hessian`'s scopes),
`sync_stages = true` and `[scf.response] tolerance = 1e-2` to stop the CPHF
early (`df_hessian` does not read it), the CUDA release binary on the
RTX 3080 under the card lock, one run on 2026-12-05. Times are the
step's scopes in `timing.json`; a kernel's time is its sum under `nsys`
in a second run of the same binary and config, whose `df_hessian` took
47.87 s. The shares are of the step's run.

| Scope (count) | Time | Share | What it is |
|---|---|---|---|
| `df_hessian` | 47.80 s | 100 % | |
| `metric derivative` | 0.039 s | 0.1 % | M¹ on the host, up |
| `records` | 0.007 s | | the records and accumulators on every GPU |
| `explicit pass` | 11.65 s | 24.4 % | 9 aux batches |
| — `rows` (9) | 0.020 s | | the fitted rows up |
| — `gamma` (9) | 0.139 s | 0.3 % | Γ's gemms |
| — `launches` (9), its `cells` (216) | 11.49 s, 0.25 s | 24.0 % | 24 classes a batch; `ssd2eri3` 11.40 s under `nsys` |
| `cross terms` | 36.11 s | 75.5 % | 7 walks of at most 12 of the 80 occupied columns |
| — `columns up` (7) | 0.027 s | | the store's columns |
| — `X` (266) | 11.68 s | 24.4 % | `ssxeri3`, 38 aux atoms a walk; the kernel 10.55 s |
| — `g^x` (114) | 0.097 s | 0.2 % | Coulomb's t, the first walk |
| — `X C` (798) | 1.53 s | 3.2 % | W = X R |
| — `Y and Z` (798) | 13.86 s | 29.0 % | −Y, the swapped half and [P on A] Z, every orbital atom |
| — `M^x` (7) | 1.01 s | 2.1 % | − M^x c through M¹ |
| — `trsm` (7) | 6.65 s | 13.9 % | L⁻¹ over r, `3 n_atom n_occ` columns a store column |
| — `Gram` (7) | 1.22 s | 2.6 % | −2 rᵀ r |
| — `sums` | 0.0004 s | | the Gram matrices down |

`ssd2eri3`'s slowest ten classes (la, lb, lP), each nine launches:
(0,1,2) 1.19 s, (1,1,2) 1.17 s, (0,1,1) 0.94 s, (1,1,1) 0.88 s,
(0,1,0) 0.73 s, (1,2,2) 0.71 s, (1,2,1) 0.65 s, (0,1,3) 0.64 s,
(1,1,3) 0.62 s and (1,1,0) 0.50 s; the explicit pass is its kernel. The
cross terms' gemms are about 98,000 small strided-batched products
(cutlass `d884gemm_64x32` 13.0 s, `_32x32` 2.9 s), the trsm's own gemms 6.15 s.

- **`ssd2eri3` over two centres**: not built; the bound is below. The
  kernel is a quarter of the step. #2312 bounded the derived form at
  about zero on gfx1200, where the kernel's time was within the step's
  noise, so its method was repeated on the 3080 (#2700).
- **The cross terms' occupied pairs in localized orbitals**: counted,
  not built (#2701; the build is #2767). It does not pay at gly5 and
  pays at gly10, by the count after #2702's table below.
- **The cross terms' walk building only the cells a batch reads**: no
  issue. #2428's finding does not carry: a derivative J/K batch is a
  batch of atoms, which reads only the cells with a shell on them, but a
  cross terms' batch is a run of occupied columns at every coordinate,
  which reads every cell of X. Its cost is the walks themselves, X once a
  walk, 1.67 s a walk; fewer walks need a wider buffer, about 136 MB a
  column (#2187).

**`ssd2eri3` over two centres, bounded** (#2700). This is #2312's
method on the RTX 3080: gly5 as above, at 03ad896c, with the CUDA
release binary under the card lock and `nsys -t cuda`. There is one run
per row on 2026-12-05. Each variant changes the emitted `.cu` of the 24
classes gly5 launches (`la ≤ lb ≤ 2`, `lP ≤ 3`), and none of these
variants is committed. **B by sums** is the derived form as the
compiler sees it: just before the stores, B's 24 distinct values are set from the
A, AC and CC blocks by the translational rule
(`H_AB = −H_AA − H_AC`, `H_BC = −H_AC − H_CC`, `H_BB = −H_ABᵀ − H_BC`).
This leaves every B accumulation dead, and every store is kept. Its
Hessian matches the shipped one to 1.9e-12. **B stores dropped**
deletes the 45 B-block `atomicAdd`s. Its output is wrong, and it is the
upper bound on any derived form.

| Variant | `ssd2eri3` (nsys) | `explicit pass` | `df_hessian` |
|---|---|---|---|
| As emitted | 11.83 s | 12.05 s | 41.07 s |
| B by sums | 11.41 s | 11.61 s | 39.87 s |
| B stores dropped | 11.27 s | 11.47 s | 39.70 s |

The bound is 0.56 s, 4.8 % of the kernel and 1.4 % of the step. The
derived form gives 0.43 s, 1.0 % of the step, a nearly uniform 3 to 4 %
in each class ((0,1,2) 1.24 to 1.19 s, (1,1,2) 1.23 to 1.18 s). The
step's own difference, 1.2 s, is mostly noise in the cross terms. Most
of a cell's FP64 work is shared by all six blocks: the Hermite tower, U
and the Γ weights. The B tables and their contractions are a small part
of it, so the derived form is not built.

`Y and Z` was the largest row, and nearly all of it the swapped half,
formed for every orbital atom (#2702). The same binary with the
swapped half in a scope of its own, then through `U = X C_o` formed
once a block (`X L`, and `Y and Z` now each atom's Y, Z and swapped
half against W and U into one block, copied once into r), gly5 as
above, one run each on 2026-12-05 at 5faa29ac:

| Scope (count) | Before | After |
|---|---|---|
| `df_hessian` | 47.92 s | 40.20 s |
| `cross terms` | 36.29 s | 28.56 s |
| — `X` (266) | 11.78 s | 11.91 s |
| — `X C` (798) | 1.54 s | 1.56 s |
| — `Y and Z` (798) | 0.77 s, Y and Z alone | 1.61 s, with the swapped half |
| — the swapped half (798) | 13.15 s, from X per atom | 4.40 s, `X L` |
| — `trsm`, `M^x`, `Gram` | 6.65 s, 1.02 s, 1.23 s | 6.67 s, 1.04 s, 1.23 s |

The swapped half was 94 % of the old row; it and Y together now take
6.01 s against 13.92 s, and the step 16 % less. The Hessians differ by
1.9e-12 of the largest element. U was not held: at the default ERI
buffer (2 GiB) holding its 1.35 GB would cut the batch from 12 columns
to about 4, and `[eri] mem_per_gpu = 4 GiB` is past the 3080's
defaulted device cap, so the held path is the cases' alone here. gly10
does not run on the 3080 ("Open").

**The cross terms' pairs in localized orbitals, counted** (#2701).
Exchange's Gram matrix `−2 Σ_ij r^xᵀ_ij r^y_ij` is invariant under a
rotation of the occupied orbitals. In Pipek-Mezey orbitals, dropping a
set of pairs moves it by exactly the dropped pairs' terms. Coulomb's
`t = L⁻¹ g` reads only the diagonal pairs, whose norms are the largest,
so it does not move. The bar is a chosen accuracy, like the screen bars
in "The bars": 1e-6 hartree/bohr² on any element. That is the order of
the default Schwarz screen's bar on the Hessian, and 1e-6 of gly5's
largest element, 0.97.

The count is on the host. PySCF's DF-RHF in the tree's cc-pVDZ /
cc-pVDZ-JKFIT JSON is localized by `pyscf.lo.PM`. Each pair's `r^x_ij`
is formed for every coordinate by the walk's own formula, Y, its
swapped half and `[P on A]` Z from libcint's `int3c2e_ip1`, less
`M^x c_ij`, then L⁻¹. The Gram terms are summed in bins of two pair
measures: the centroids' distance, and the fitted pair norm
`‖L⁻¹ (ij|P)‖`, which the store gives with no derivative integral.
Summed over every bin, they match `df_hessian_reference.py`'s
`cross_terms` on benzene within 7e-8 of 0.42. That gap is the two
scripts' SCF convergence, each run to its own tolerance. gly5 is exact.
gly10 (734 / 3606 / 155) has its pair measures computed, and its error
is gly5's per-pair contribution in each bin times gly10's count there,
summed over the dropped bins. That sum is an estimate, and the larger
side of the true value: on gly5 it gives 9.1e-7 where the dropped bins
measure 8.1e-7.

| Kept pairs | gly5 kept | gly5's largest error, measured | gly10 kept | gly10's largest error, estimated |
|---|---|---|---|---|
| distance ≤ 10 Å | 76.9 % | 5.2e-6 | 46.4 % | 1.9e-5 |
| distance ≤ 12 Å | 84.6 % | 8.1e-7 | 52.8 % | 3.4e-6 |
| distance ≤ 14 Å | 92.1 % | 4.9e-8 | 60.3 % | 3.5e-7 |
| `‖L⁻¹ (ij\|P)‖` ≥ 1e-5 | 76.1 % | 3.2e-6 | 46.3 % | 1.1e-5 |
| `‖L⁻¹ (ij\|P)‖` ≥ 3.2e-6 | 83.6 % | 1.4e-7 | 52.7 % | 5.9e-7 |
| `‖L⁻¹ (ij\|P)‖` ≥ 1e-6 | 90.5 % | 1.7e-8 | 59.8 % | 8.6e-8 |

The decay is slow. On gly5 the largest `‖r^x_ij‖` falls about a decade
every 4 Å: 0.22 within 2 Å, 4.1e-3 at 6 to 8 Å, 3.0e-4 at 12 to 14 Å and
2.4e-6 at 18 to 20 Å. So the bar keeps gly5's pairs out to about 13 Å,
most of a 19 Å chain. The pair norm selects better than the distance:
at about the same error, 1.4e-7 against 2.0e-7, it keeps 83.6 %
(τ = 3.2e-6) where the distance keeps 89.0 % (13 Å). The orbitals can be sorted along the chain's axis. A
batch's kept rows i are then one window, close to the kept pairs: at
12 Å and twelve columns a batch, it is 89.2 % at gly5 and 57.7 % at
gly10.

What it would save, against today's gly5: the release binary at
6a5f050f on the RTX 3080 under the card lock, one run on 2026-12-05,
with gly5's inputs and `[resources]` as above, `sync_stages` on and
`[scf.response] tolerance = 1e-2`. `df_hessian` takes 39.38 s, the cross
terms 27.89 s. The work by kept row is the following. `X L` 4.28 s,
`Y and Z` 1.54 s, `M^x` 1.00 s, `trsm` 6.54 s and `Gram` 1.21 s come to
14.57 s, 37.0 % of the step. `X` (11.67 s) and `X C` (1.51 s) scale with
the columns. At gly5, keeping 83.6 % saves about 2.4 s, 6 % of the step,
so it is not built for gly5. gly10's scopes were not measured then;
#3561's table below has them. Scaled from gly5's by each scope's arithmetic, the four
terms of the issue, `trsm` (`n_aux² n_atom n_occ²`, ×27.1), `Gram`
(×26.8), `M^x` and `Y and Z` (×14.1 each), are about 245 s. At 52.7 %
kept that saves about 116 s, 13 % of the 866 s gly10's `df_hessian`
last took. Fewer rows a column also widen the batch the ERI buffer
holds, so `X L` and the walks, and with them X, shrink too. That
clears the issue's 10 %, and the build is #2767.

**The cross terms over localized pairs, built** (#2767), behind
`[df_hessian] cross_pair_threshold`, absent by default ("The passes", item
2). A batch keeps one window of rows, and a window is set by its
outermost pair at or past τ, so it keeps more than the pairs: on the
count's own gly5 data at twelve columns a batch, τ = 3.2e-6 keeps
83.6 % of the pairs but 97.9 % of the window's rows; on gly10's, 52.7 %
and 70 %. The pair norm is not monotone in the distance, and one far
pair past τ widens a batch's window to it. gly5 as above, the CUDA
release binary at this change on the RTX 3080 under the card lock, one
run each on 2026-12-05, `[scf.response] tolerance = 1e-2`, the key absent
against τ = 3.2e-6:

| Scope (count) | Key absent | τ = 3.2e-6 |
|---|---|---|
| `df_hessian`'s pass (`three-center and cross terms`) | 39.76 s | 39.54 s |
| `cross terms` | 28.17 s | 28.02 s |
| — pairs kept | 6400 | 6336, 99.0 % |
| — `columns up` (7), with the rotation and the window | 0.027 s | 0.245 s |
| — `X L`, `Y and Z`, `M^x`, `trsm`, `Gram` | 4.34, 1.56, 1.01, 6.64, 1.23 s | 4.32, 1.48, 0.95, 6.54, 1.21 s |
| `localization` (Pipek-Mezey, 6 sweeps) | | 0.016 s |

The Hessians differ by 1.9e-10 hartree/bohr², the cross terms by
1.9e-10 of 0.71: at gly5 the window drops almost nothing, as the count
said. gly10 at τ = 3.2e-6, the same binary
and card, one run, at `[resources] device_cap_mib = 7168` and `[scf.response]
max_iterations = 1` (the CPHF then fails after one sweep, after
`df_hessian`): Pipek-Mezey in 6 sweeps, 0.085 s, and the window keeps
16524 of 24025 pairs, 68.8 %, against the count's 70 %. `df_hessian`'s
pass took 734.9 s against 863.4 s
with the key absent, the same binary and config otherwise, the next
run: 128.5 s, 14.9 % of the step, more than the about 76 s the window's
31 % of #2701's 245 s scaled terms gives, its batch's walks over fewer
rows cheaper than their scaling. The exchange cross terms differ by
3.0e-9 of 0.71, Coulomb's by 9.4e-11, against the bar's 1e-6.

**Gathered rows in place of the window** (#2774). A batch now keeps the
rows with a pair at or past τ for one of its columns, wherever they lie,
gathered. That still keeps a row for every column of the batch, so it
does not reach the pairs' 52.7 %: gly10 at τ = 3.2e-6, the same config,
card and lock, the release binary at this change, one run on
2026-12-05, keeps 16011 of 24025 pairs, 66.6 %, against the window's
16524, and `df_hessian`'s pass takes 725.5 s against the window's
734.9 s, 9.4 s, 1.3 %. Its exchange cross term is within 4.7e-9 of the
key absent's, Coulomb's within 1.3e-10, against the bar's 1e-6. What is
left between the rows and the pairs is the batch's twelve columns: a row
is built for all of them when one needs it.

**No default τ.** A default would need a bound, per molecule, on the
dropped pairs' `Σ 2 ‖r^x_ij‖ ‖r^y_ij‖` from what the pass forms, the
pair norms `‖L⁻¹ (ij|P)‖`, and they do not give one. With `r^x_ij =
L⁻¹ (T^x_ij − M^x c_ij)` and `Lᵀ c_ij = L⁻¹ (ij|P)`, the metric's part is
bounded by `‖L⁻¹ M^x L⁻ᵀ‖` times the pair norm, but the three-center
derivative's is not: `(∇i j|P)` is not bounded by `(ij|P)`, which a far
pair's tails can make small by cancellation where the derivative is
not, and a factor from the basis's steepest exponent would bound it only
so loosely that the bound keeps nearly every pair. So the key stays
absent by default, its measured point 3.2e-6.

**The cross terms' gemms against the card's rate** (#3561). Each gemm
stage's multiply-adds, counted from the walk's calls with
`cross_pair_threshold` absent, so one side and every row (`n` the AOs,
`q` the aux functions, `o` the occupied orbitals, `3 n_atom`
coordinates, `w` the walks; U is not held at either size), against the
card's fp64 gemm rate: 435 GFLOP/s, one 6144³ dgemm through
`GpuResources::gemm` on the RTX 3080 (428 at 4096³). gly5 as above, and
gly10 at `[resources] device_cap_mib = 7168`, each with `sync_stages`
and `[scf.response] tolerance = 1e-2`, gly10 also with
`explicit_orbital_hessian = false` and `max_iterations = 1`. `df_hessian`
reads none of the response's keys; at gly10 the CPHF fails after its
one sweep, after `df_hessian`, and a failed run writes no
`timing.json`, so gly10's scopes are its `log_level = "trace"` lines,
from a second run that loaded the first's SCF. The CUDA release binary
at 29b8e016 (after #3557 and #4499) on the RTX 3080 under the card lock,
one run a molecule on 2026-12-21. `df_hessian` took 41.80 s at gly5, the
cross terms 29.33 s in 7 walks of at most 12 columns, and 881.9 s at
gly10, the cross terms 829.6 s in 39 walks of at most 4 columns: the ERI
buffer under the written cap holds a third of gly5's batch. A rate is
the count's flops, two a multiply-add, over the scope's time, and the
share is of the card's rate.

| Scope | Multiply-adds | gly5 count | gly5 time, rate, share | gly10 count | gly10 time, rate, share |
|---|---|---|---|---|---|
| `X` | `ssxeri3`, no gemm | | 11.85 s | | 236.8 s |
| `X C` | `3 q n² o` | 0.128 TFLOP | 1.62 s, 79 GFLOP/s, **18 %** | 1.81 TFLOP | 60.3 s, 30 GFLOP/s, **7 %** |
| `X L` | `3 q n² o w` | 0.898 TFLOP | 4.62 s, 194 GFLOP/s, 45 % | 70.5 TFLOP | 291.4 s, 242 GFLOP/s, 56 % |
| `Y and Z` | `12 q n o²` | 0.108 TFLOP | 1.66 s, 65 GFLOP/s, **15 %** | 1.53 TFLOP | 16.6 s, 92 GFLOP/s, **21 %** |
| `M^x` | `6 q² o²` | 0.266 TFLOP | 1.07 s, 249 GFLOP/s, 57 % | 3.75 TFLOP | 18.8 s, 200 GFLOP/s, 46 % |
| `trsm` | `3 n_atom q² o² / 2` | 2.53 TFLOP | 7.04 s, 359 GFLOP/s, 83 % | 68.4 TFLOP | 175.4 s, 390 GFLOP/s, 90 % |
| `Gram` | `(3 n_atom)² q o²` | 0.310 TFLOP | 1.31 s, 236 GFLOP/s, 54 % | 8.31 TFLOP | 29.5 s, 282 GFLOP/s, 65 % |
| `explicit pass` | `ssd2eri3` | | 12.45 s | | 52.2 s |

Two stages run under 40 % of the rate, and both are launch-shaped
(#4520, #4521).
`X C` is a strided batch of `n` products of `nb × jb × n`, `jb` the
walk's 12 or 4 columns, one call per aux atom, coordinate and walk
(8,541 at gly10), so its rate falls as the batch narrows. `Y and Z` is,
for each orbital atom against each aux atom, a small strided batch and
a gemm a term and a `geam` into r, about 116 launches a call of the
scope, some 93,000 at gly5. The rest run at 45 to 90 % of the rate,
and only a cheaper count moves them:

- **`trsm`**, at the rate, is `L⁻¹` over every pair's `3 n_atom`
  columns; it needs a cheaper count, and fewer pairs
  (`cross_pair_threshold`, which keeps 68.8 % of gly10's) is the one
  built.
- **`X L`**, `U = X C_o` formed again every walk, is the one count with
  the walks in it: 70.5 TFLOP at gly10's 39 walks, 33 % of the step. It
  needs a cheaper count: held over the walks (the held U, `3 n q o`
  doubles, 1.35 GB at gly5 and 9.85 GB at gly10) it is one walk's
  1.8 TFLOP, and a wider batch cuts it in proportion.
- **`Gram`** and **`M^x`**, at half the rate or more, are 3 % and 2 %
  of gly10's step.

`X`, the kernel, is 27 % of gly10's step and 28 % of gly5's; the
explicit pass is 30 % of gly5's and 6 % of gly10's.

## Open

- **The wall time at molecule scale.** gly5 takes 96 s on the RTX
  3080 at the defaults, the CPHF over the explicit orbital Hessian's
  triangle since #3556, against 276 s from the MO store and 933 s, the
  CPHF 833 s, at #2187 ("What a run measured"). gly10 does
  not run there: its least plan is past the card's defaulted cap, and at
  a written cap one atom a batch makes it about 2.5 hours, six times the
  1500 s cap. What leads now, by molecule:
  - **The CPHF at gly10.** One atom a batch, 73 batches of 17 products
    each, every product a stream of the MO store or the triangle with a
    narrow gemm (#2718 sizes the batch for the store's product); over the
    triangle, three blocks since #3557, about 51 streams by the count
    ("The CPHF's column block"), unmeasured. At the
    widest batch the products' multiply-adds are still about 1.7 hours of
    this card's fp64, so the levers left of #2188's are fewer sweeps (a
    better preconditioner or starting guess), the K products as a
    symmetric rank-2k update. `[eri] fp32_copy`'s early sweeps take
    every product: the fitted pass (#2765), the MO store's (#2188) and
    the explicit orbital Hessian's triangle (#3027), "fp32 early
    sweeps".
  - **`df_hessian`**, 42 s at gly5, two fifths of the run at the defaults,
    and 882 s at gly10 at 29b8e016 (#3561, "`df_hessian`'s explicit pass
    and cross terms"). At gly10, in order: `X L` 291 s, at
    56 % of the card's fp64 rate, which needs a cheaper count (U held
    over the walks, or a wider batch than the written cap's 4 columns);
    `X`, the `ssxeri3` kernel, 237 s; `trsm` 175 s at 90 % of the rate,
    which needs fewer pairs (the localized pairs: counted by #2701,
    built behind `[df_hessian] cross_pair_threshold` by #2767, its rows
    gathered by #2774, still a row for every column of a batch: 66.6 %
    of gly10's pairs against 52.7 %); `X C` 60 s at 7 % of the rate, a
    launch-shape lever (#4520); the explicit pass 52 s, `ssd2eri3` (#2700);
    `Y and Z` 17 s at 21 %, a launch-shape lever (#4521). At gly5 the explicit
    pass leads, 12.5 s, then `X` 11.9 s and `trsm` 7.0 s.
  - **The derivative J/K's launches** at one atom a batch, 214 s at
    gly10 at 29b8e016, 257 s before #2705, whose row window brought
    gly5's one-atom walk from 2.1 to 1.2 times the widest's ("The atom
    batch's width").
