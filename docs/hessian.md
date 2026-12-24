# Rust rebuild: the DF-RHF Hessian

The analytic nuclear Hessian of a closed-shell density-fitted RHF,
`[scf]` with `[hessian]`, with its harmonic frequencies. It is a port of
`cpp-final:src/hessian`'s `df_rhf`, held to the same PySCF references,
and its derivation is Part I of [`hessian/hessian.tex`](hessian/hessian.tex)
("the notes" below; an equation is cited by the notes' label). This page
is its design: the decisions it rests on, its equations, what it holds
and how it runs; what a run measured is
[`measured/hessian.md`](measured/hessian.md). Each piece's own answers live in the artefact they belong
in, its doc comment, its contract or its test ([`design.md`](design.md),
"Where a design lives"), and this page keeps only what spans the pieces,
as [`gradient.md`](gradient.md) does.

## The decisions

| Question | Decision | Why |
|---|---|---|
| How a centre of (mn\|P) is differentiated at second order | Each centre by its own rule, as the gradient's: the orbital centres by the Cartesian rule, the aux centre by the Hermite shift. No centre is inferred from the others | The aux function's one-centre expansion does not depend on its centre, so its derivative only raises the Hermite integral's index: the tower is read two up (L + 2, 14 at (ff\|i)) and no aux table at l = 8 is needed. FelizJueves's `ssd2eri3` is built this way ("The kernels"), and the translational sum rule stays a check of it. The uncontracted first derivative `ssxeri3` is not: it writes the two orbital centres' derivatives, and its callers form the aux centre's from them ("What the gradient's rules become") |
| How the CPHF gets its J/K builds | `EriManager::build_jk` takes as many densities as its buffer holds, each a left factor against one shared right factor | One J/K call then serves a whole batch of coordinates, where a call per density streams B 3 n_atom times a sweep. The same call serves polarizabilities |
| Prototype first, or land directly | Landed directly, from this page | The C++ module is the prototype: its algorithm, memory plan, references and measured bars are fixed. The host second derivatives had their own prototype already |
| Where the finite-difference reference lives | In a device test, `steps/tests/device/hessian_device.rs`: a central difference of the analytic gradient | A calculation that reruns the SCF and gradient 6 n_atom times is a nested rerun, which the step model does not have and the analytic Hessian does not need |
| Scope | The Hessian, its harmonic frequencies and their IR intensities, closed-shell | Frequencies are a mass-weighting and one `3 n_atom` eigensolve. IR intensities are the dipole's derivative along each normal mode, and the dipole derivative follows from the same U and the dipole integrals' derivative, on the host (#2183) |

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

So a J/K call over k such densities half-transforms B by C_o **once**,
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
  nothing on gfx1200 (#2312, #2700; [`measured/hessian.md`](measured/hessian.md), "What a run measured").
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
   once a batch, and one launch transposes each coordinate's square in
   place, n outermost, so that `X C`, `W[m](P, j) = Σ_n X_mn,P C_nj`, is
   one gemm a coordinate (#4520); with Y_ij = Σ_{m on A, n} C_mi C_nj X_mn,P and Z the
   same over every m, `T^x_ij = −(Y_ij + Y_ji) + [P on A] (Z_ij + Z_ji)`
   on those rows, for every atom A. Y_ji, the swapped half, goes through
   `U[m](P, i) = Σ_n X_mn,P C_ni`, formed once a block whatever A: each
   atom's is then one gemm of C's rows on A against it, where forming it
   per atom from X was `n_atom` times the arithmetic of Y (#2702). The
   atoms' m cover every m, so B's own block, Z less B's Y, is the other
   atoms' blocks negated and summed, and neither Z nor B's Y is formed:
   each other atom's −Y and swapped half go into one buffer of every
   side's and coordinate's blocks on B's rows, one copy puts it into r,
   and B's own is that buffer against a vector, one batch a side
   (#4521). U is
   held over the walks, `3 n_ao n_aux n_occ` doubles a side, formed on a
   GPU's first walk, only where the ERI buffer holds it at no more walks
   than without it; else it is formed again every walk, which already
   paid at gly5 ([`measured/hessian.md`](measured/hessian.md), "What a run measured"). After the walk M^x c is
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
   a full one does, so a batch still costs about a walk's launches ([`measured/hessian.md`](measured/hessian.md), "The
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
"The Z-vector"). Where a sweep's product is the fitted J/K call,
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
gly5, is [`measured/hessian.md`](measured/hessian.md), "fp32 early sweeps".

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

The step's gly5 row is in [`measured/hessian.md`](measured/hessian.md),
"The kept exchange's gly5 row".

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
buffer, which is the fastest ([`measured/hessian.md`](measured/hessian.md), "The atom batch's width"), the cross terms' batch the widest run of occupied columns that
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
leaves ([`memory.md`](memory.md), "Finish"). The buffer is not
the remainder's: a width is a function of the step's own limit, never
of what is left ([`memory.md`](memory.md), "Batched only"), and `eri`
claims each GPU's remainder for B's rows. A set key keeps its refusal.

So with the key unset the ERI buffer is the larger of 2 GiB and the
plan's least, and a large molecule runs at the narrowest atom batch:
gly10 in cc-pVDZ / cc-pVDZ-JKFIT at one atom a batch. The unset key is
not widened from the card: "Batched only" takes no exception (#2428).
A one-atom batch builds only its own cells of the derivative J/K's
walk, and walks the aux atoms outside it in a few blocks, each launched
once a class and aux momentum over its rows (#2705, [`measured/hessian.md`](measured/hessian.md), "The atom batch's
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
  GPU's Gram matrix and t are summed onto gpu0 as a J/K call's sums are,
  and Coulomb's `tᵀ t` is formed there.
- The derivative J/K's sums over B's rows (the fit's γ and `Cᵀ B_Q`, and
  `T M⁻¹ (u^x − M^x d)`) span the GPUs as a J/K call does: every GPU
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
- A response pass is a J/K call: every GPU contracts its share of B's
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
  columns cross from gpu0 as a J/K call's densities do and the products
  are summed onto gpu0 by the pass's reduce, where the solver's vectors
  live. No row is resident: a GPU's remainder is `eri`'s, for B's rows
  ([`memory.md`](memory.md), "Finish"), and a pass streams the
  2.29 GB of gly5's triangle in about the time it computes (the table in
  [`measured/hessian.md`](measured/hessian.md), "What a run measured").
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
  refusal. gly5's run before and after is in [`measured/hessian.md`](measured/hessian.md), "What
  a run measured", gly3's `cphf` scope in
  [`measured/mp2_hessian.md`](measured/mp2_hessian.md), "What a run measured".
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
batch is sized by the derivative J/K's run in the ERI buffer ([`measured/hessian.md`](measured/hessian.md), "The atom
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
  ([`measured/hessian.md`](measured/hessian.md), "What a run measured").

### The CPHF's product from the MO store

`[scf.response] mo_store_product`, on by default where the store fits
(#2483): the CPHF's product
and G(D_S^x) contracted from the MO store's blocks
([`memory.md`](memory.md), "The MO store"), only the blocks the
response reads, in place of a J/K call over the fitted tensor that forms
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
  call's are; gpu0's fragment starts at the diagonal's product. No MO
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
  ([`measured/hessian.md`](measured/hessian.md), "The atom batch's width").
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

## How it runs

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
| `first_order_fock` | none | No key: refused by name, `InvalidConfig`. The cubic's steps request S^x and `F^[x] = F^(x) + G(D^x)` whole in the MO basis, every block, of `hessian_response` ("What it holds"), one more fitted J/K call a batch, and no other plan keeps them |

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
| `mo_store_product` | `true` | The CPHF's products and G(D_S^x) from the MO store's blocks, only the vir-occ and occ-occ blocks the response reads ("The CPHF's product from the MO store"); a plan the host cap refuses with the store is refused, naming the key, the store's bytes and the cap. `false` a J/K call over the fitted tensor |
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
  batch took, the J/K calls and the atoms a batch; with `[scf.response]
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
kept pairs, 319 MB at gly5 ([`measured/hessian.md`](measured/hessian.md), "The constants phase") and an estimated 2 to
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
  store and pairs. `EriManager::hessian_run` is the explicit pass over a
  run of stores, each with its own factors, scale and Coulomb pairs and
  its own term, up to `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES` a launch of
  `ssd2eri3`'s several-density form: the cubics' first-order stores.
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
  `EriManager::jk_derivative_densities` is the same call over several
  densities at one `k`, each with its own fit and stacks, a group of
  them a walk: each aux block's X is built once for the group, and the
  run's trsm and `Σ_Q B_Q G_Q` take the group's G side by side (#6151).

### The kernels

| Kernel | What it does | Status |
|---|---|---|
| `ssd2eri3<la, lb, lP>`, `la <= lb <= 4`, `lP <= 8`, 135 classes | `Σ Γ d²(mn\|P)` at a spherical Γ, one cell a warp, into the `(3 n_atom)²` accumulator | Built (#2151; to g and l = 8, #2385): FelizJueves's `ssd2eri3_` (FelizJueves#761), emitted by `tools/emit/df_hessian_kernels.py` into `integrals/kernels/eri/density_fitting/hessian/kernels/`, launched by `fb_three_center_hessian_class` |
| The uncontracted first derivative `ssxeri3<la, lb, lP>`, `(∇_k m n\|P)` for one aux atom's rows, the same 135 classes | The blocks the cross terms and the derivative J/K read: whole spherical squares, `[3, n_ao, n_ao, n_blk]`, not B's packed columns, the aux centre's derivative left to the caller | Built (#2152; to g and l = 8, #2385): FelizJueves's `ssxeri3_`, writing spherical blocks (FelizJueves#763), emitted beside `ssgeri3` by `tools/emit/df_gradient_kernels.py`, whose classes and directory it shares, launched by `fb_three_center_derivative_class` |
| `d²(P\|Q)` and `d(P\|Q)` | The metric's derivatives | Host, not a kernel: `fb-integrals-host`'s `df_metric_hessian` |

The spherical families' CSR tables are in global memory (`__device__
const`), not `__constant__` (FelizJueves#766): `ssgeri3`, `ssxeri3` and
`ssd2eri3` hold about 94 KB of tables together, past the one 64 KiB
constant bank the kernel library's single CUDA device link shared then
(each unit is its own module since #2863). The
global form of one `ssgeri3` class took 1.027× as long on the RTX 3080
(FelizJueves#767).

Both ladders are emitted in the low-stack forms `tools/emit/lowstack.py`
picks. A class within the 8,192 B target in its default form keeps it;
every other takes its lowest-stack form, which `lowstack.py` lists. The
kernel stack is not budgeted, and the device margin absorbs it
([`memory.md`](memory.md), "Caps and margins"). The bar is the RTX
3080's: CUDA holds one stack a context, sized for the largest kernel run
times its 104,448 resident threads, and the 4 GiB device margin is
41,120 B a thread. Between `ssd2eri3`'s spanning windows and its
warp-shared tower the rule is `lowstack.py`'s SHARED one at f, over two
cards: the tower is taken only where it was at most 1.01× the spanning
windows' time on both cards in both systems (ZnH₂ and Zn₄ in cc-pVTZ /
cc-pVTZ-acCD-6-6), so the form stays one a class, and every untimed
class keeps the form stack picked. Each class's stack, compile time and
timings are in [`measured/hessian.md`](measured/hessian.md), "The kernels".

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
  calls; `residual`, the largest column's true residual;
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
| The response part H_resp and the dipole derivative, what reads the tolerance, at the default `[scf.response] tolerance` against the same at 1e-10, the skew water (`hessian_device.rs`) | `4 (‖r‖² + ‖r‖²_tight) / λ_min` hartree/bohr² and `4 (‖r_Z‖ ‖r‖ + the tight run's) / λ_min` e, the runs' largest residuals, λ_min floored by the `stability` step's lowest eigenvalue less its residual; plus each of the two runs' rounding (#2662): the computed residual `B − M U`, read at first order by `B̃`, off by `2 √(n_aux n_ao²) ε λ_max ‖U‖` (the J/K call's sums behind each element of `M U`), through `4 ‖U‖` in H and `4 ‖Z‖ ≤ 4 ‖μ_vo‖ / λ_min` in `∂μ/∂x`; the closing products' `4 √(n_vir n_occ) ε` of `λ_max ‖U‖²` and `‖μ_vo‖ ‖U‖`. λ_max is M's largest diagonal element, the largest `ε_a − ε_i`, an estimate of ‖M‖. The total is not compared: its other terms take no U, and the explicit pass's atomic sums move them from run to run by 2 to 8e-12 on the gfx1200, more than this bar, which the forced-batches row holds | the stationary forms' second-order bound (above) and the rounding of two whole response calculations, not of one product, one run each; the residual is each column's absolute Euclidean norm, the stop's and the bound's; on the gfx1200, 2.1e-13 against 3.8e-12 hartree/bohr², 5.5e-14 against 2.4e-11 e | |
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

## Open

- **The wall time at molecule scale.** gly5 takes 96 s on the RTX
  3080 at the defaults, the CPHF over the explicit orbital Hessian's
  triangle since #3556, against 276 s from the MO store and 933 s, the
  CPHF 833 s, at #2187 ([`measured/hessian.md`](measured/hessian.md), "What a run measured"). gly10 does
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
    the explicit orbital Hessian's triangle (#3027), [`measured/hessian.md`](measured/hessian.md), "fp32 early
    sweeps".
  - **`df_hessian`**, 42 s at gly5, two fifths of the run at the defaults,
    and 882 s at gly10 at 29b8e016 (#3561, [`measured/hessian.md`](measured/hessian.md), "`df_hessian`'s explicit pass
    and cross terms"). At gly10, in order: `X L` 291 s, at
    56 % of the card's fp64 rate, which needs a cheaper count (U held
    over the walks, or a wider batch than the written cap's 4 columns);
    `X`, the `ssxeri3` kernel, 237 s; `trsm` 175 s at 90 % of the rate,
    which needs fewer pairs (the localized pairs: counted by #2701,
    built behind `[df_hessian] cross_pair_threshold` by #2767, its rows
    gathered by #2774, still a row for every column of a batch: 66.6 %
    of gly10's pairs against 52.7 %); `X C` 4.4 s at 94 % of the rate at
    012785d4e, and X's transpose before it 6.8 s; the explicit pass
    52 s, `ssd2eri3` (#2700);
    `Y and Z` 17 s at 21 %, a launch-shape lever (#4521). At gly5 the explicit
    pass leads, 12.5 s, then `X` 11.9 s and `trsm` 7.0 s.
  - **The derivative J/K's launches** at one atom a batch, 214 s at
    gly10 at 29b8e016, 257 s before #2705, whose row window brought
    gly5's one-atom walk from 2.1 to 1.2 times the widest's ([`measured/hessian.md`](measured/hessian.md), "The atom
    batch's width").
