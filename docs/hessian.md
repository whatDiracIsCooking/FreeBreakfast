# Rust rebuild: the DF-RHF Hessian

The analytic nuclear Hessian of a closed-shell density-fitted RHF,
`calculation = "hessian"`, with its harmonic frequencies. It is a port of
`cpp-final:src/hessian`'s `df_rhf`, held to the same PySCF references,
and its derivation is Part I of [`hessian/hessian.tex`](hessian/hessian.tex)
("the notes" below; an equation is cited by the notes' label). This page
is its design: the decisions it rests on, its equations, what it holds,
and "The Hessian's landing", where each piece is built and in what order.

**Everything here is (planned).** The workspace has none of it yet beyond
`experimental/one_electron_hessians`. Each answer below is the page's;
the issue that builds a piece may change it and says why
([`design.md`](design.md), "Where a design lives"). As each piece lands,
its answer moves into the artefact it belongs in, and this page keeps
only what spans the pieces, as [`gradient.md`](gradient.md) does.

## The decisions

| Question | Decision | Why |
|---|---|---|
| How a centre of (mn\|P) is differentiated at second order | Each centre by its own rule, as the gradient's: the orbital centres by the Cartesian rule, the aux centre by the Hermite shift. No centre is inferred from the others | The aux function's one-centre expansion does not depend on its centre, so its derivative only raises the Hermite integral's index: the tower is read two up (L + 2, 14 at (ff\|i)) and no aux table at l = 8 is needed. FelizJueves's `d2eri3` and `d2metric` are already built this way (`tools/emit/df_hessian_kernels.py`), and the translational sum rule stays a check of the kernels |
| How the CPHF gets its J/K builds | `EriManager::build_jk` takes as many densities as its buffer holds, each a left factor against one shared right factor | One pass over B then serves a whole batch of coordinates, where a pass per density streams B 3 n_atom times a sweep. The same call serves polarizabilities |
| Prototype first, or land directly | Land directly, from this page | The C++ module is the prototype: its algorithm, memory plan, references and measured bars are fixed. The host second derivatives have their own prototype already |
| Where the finite-difference reference lives | In a device test: a central difference of the analytic gradient | A calculation that reruns the SCF and gradient 6 n_atom times is a nested rerun, which the step model does not have and the analytic Hessian does not need |
| Scope | The Hessian and its harmonic frequencies, closed-shell | Frequencies are a mass-weighting and one `3 n_atom` eigensolve. IR intensities need dipole derivative integrals `fb-integrals-host` does not carry, and follow in their own issue from the same U |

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

`B^x·U^y` is symmetric only for an exact solve. Its symmetrized half is
taken, which discards exactly what the CPHF residual leaves.

**The CPHF's product** never forms M (eq. matvec):

```text
(M U)_ai = (ε_a − ε_i) U_ai + [C_vᵀ G(D_U) C_o]_ai,    D_U = 2 (X + Xᵀ), X = C_v U C_oᵀ
```

M is the real singlet orbital Hessian, positive definite exactly when the
RHF solution is a minimum. A direction with p·Mp ≤ 0 therefore means an
unstable reference, not a failed solver, and is reported as that.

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
  half-transformed blocks. They exist only for a batch of atoms, are
  carried to their MO blocks or contracted into the Gram matrices, and
  are freed. None is held for every coordinate at once in the AO basis.
- **No centre is inferred from the others** in a three-center kernel,
  unchanged, so each kernel's sum over atoms is a check. The host's
  one-electron and metric second derivatives do use translational
  invariance, as its gradients do: S and T sum only the bra-bra block,
  V's operator derivatives come from the basis centres'.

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
2. **The cross terms**, a walk over the aux atoms. One **atom block** is
   R^x for the three coordinates of atom A, `3 n_aux n_occ²` doubles. For
   aux atom B the uncontracted derivative kernel gives
   X = (∇_k m n|P) for B's rows; with Y_ij = Σ_{m on A, n} C_mi C_nj X_mn,P
   and Z the same over every m,
   `T^x_ij = −(Y_ij + Y_ji) + [P on A] (Z_ij + Z_ji)` on those rows. After
   the walk M^x c is subtracted through M¹, one trsm by L covers the
   batch, and the Gram blocks `−2 r_aᵀ r_b` (exchange) and `t_aᵀ t_b`
   (Coulomb) are formed a pair of atom batches at a time and come down.
3. **The derivative J/K**, J^(x) and K^(x) for a batch of atoms:
   `J^(x) = T^x d + T M⁻¹ (u^x − M^x d)` and exchange's analogue with
   c_ij (notes, section rhf-df), from the same uncontracted derivative
   blocks and B's rows. Its output is carried to the MO block
   `Cᵀ X C_o` before the next batch.

The response part's own arithmetic is BLAS on gpu0: the MO carries, B as
one geam, one dgmm and one axpy over a batch, and the closing products
over the occupied blocks.

### The solver

A preconditioned conjugate gradient from U = 0, every column of a batch
in lockstep, the preconditioner `(ε_a − ε_i)⁻¹`. Each sweep applies M
once to the columns still above the tolerance, through one `build_jk`
over their densities, and leaves the stopped columns as they are. The
stopping rule is an absolute tolerance on each column's residual norm,
with the true residual from one more product at the end. The loop reads
its turn's scalars (the residual norms and the p·Mp) through one joined
download, as the SCF's loop does ([`gpu_layer.md`](gpu_layer.md), "The
runtime").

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
| An atom block and its Coulomb vectors | `3 n_aux (n_occ² + 1)` | The ERI buffer, a **slot**; two batches of slots at the least |
| One aux atom's X | `3 n_ao² n_blk`, `n_blk` the largest atom's aux count | The ERI buffer |
| A batch's AO stacks: J^(x), K^(x); S^x, h^x | `4 × 3 s n_ao²` | J^(x) and K^(x) in the ERI buffer, the derivative J/K's; S^x and h^x in device scratch on gpu0, with three stacks of pinned staging |
| The MO stacks S_po, F_po, G_po | `3 × n_mo n_occ 3 n_atom` | Host heap, whole; a batch on the device |
| B and U | `2 × n_vir n_occ 3 n_atom` | Host heap, whole; U an `Output` |
| The solver's vectors for a batch | `4 × n_vir n_occ 3 s` | Device scratch on gpu0 |
| A response pass's left factors and sums, `k = 3 s` | `k (n_ao n_occ + n_ao²)` | Device scratch on gpu0; the ERI buffer holds the pass's aux batch beside them |

The stacks over every coordinate are O(N³) with a small constant: at 500
AOs, 60 occupied orbitals and 30 atoms one MO stack is 22 MB, at gly20
in cc-pVDZ about 1.4 GB. So they follow the rule for such tensors
([`memory.md`](memory.md), "Batched only"): whole on the host heap, a
batch on the device, and no size refused for them.

The widths come from `[eri] mem_per_gpu`, as the gradient pass's do, and
no new limit is added: the atom batch is the widest whose slots, or whose
derivative J/K run and pass of its `3 s` response densities at one aux
row, fit the ERI buffer, and a response pass's aux width is the widest
beside its densities. The `eri` step makes the manager at that run, so
its buffer holds it. A buffer that holds no batch of
one atom, or no pass of three densities at one aux shell, is refused
when the step is budgeted, `Unsupported` naming the key and its value.

### Every GPU

- The explicit pass spans the GPUs as the gradient pass does: aux
  batches in equal runs, the accumulators summed on the host in GPU
  order.
- The cross terms' pairs of atom batches are independent, so they are
  dealt to the GPUs, each building its own blocks against its own L, C
  and M¹ crossing from gpu0 through the host.
- The derivative J/K's sums over B's rows (the fit's γ and `Cᵀ B_Q`, and
  `T M⁻¹ (u^x − M^x d)`) span the GPUs as a J/K pass does: every GPU
  contracts its share of the rows, its resident ones where they lie, and
  the partial sums are added onto gpu0 on the host in GPU order. Its walk
  over the aux atoms and the solves stay on gpu0, where the caller's
  scratch holds the records: dealing the atom batches would put the
  records on every GPU and still send every batch's G and stacks across.
- A response pass is a J/K pass: every GPU contracts its share of B's
  rows, and the sums are reduced onto gpu0, where the solver's vectors
  live.

A run on one GPU is the same arithmetic.

## The Hessian's landing

### Config

`calculation = "hessian"` is the chain to the SCF, then the gradient,
then the Hessian. The gradient comes first for two reasons: its pass
leaves the fitted pairs and W, which the explicit part reads, and its
largest component says whether the frequencies are those of a stationary
point. A multiplicity above 1 is refused in setup, as the gradient
refuses it. An optional `[hessian]` table:

| Key | Default | Meaning |
|---|---|---|
| `terms` | `false` | Write the five terms beside their sum, with Coulomb and exchange apart. It turns on `[gradient] terms`, whose split W the explicit part then reads |
| `tolerance` | `1e-10` | The CPHF's absolute tolerance on each column's residual norm |
| `max_iterations` | `100` | The most sweeps a batch takes; a column still above the tolerance fails the run, naming the step |

`[scf]`, `[eri]` and `[gradient]` keep their defaults.
`examples/hessian.toml` runs it on water.

### Steps

Four steps of `fb-steps` after `gradient`'s three:

```text
scf ─┬─ one_electron_gradient ─┐
     ├─ df_gradient ───────────┼─ gradient ──┐
     │        │                              │
     │        └─ df_hessian ─────────────────┤
     ├─ one_electron_hessian ────────────────┼─ hessian
     └─ hessian_response ────────────────────┘
```

- **`one_electron_hessian`**, a host step with no lock: the four
  one-electron terms' second derivatives and V_nn's, on the host pool.
- **`df_hessian`**, on every GPU under the manager's lock: the explicit
  pass and the cross terms. It reads `df_gradient`'s pairs and W, and
  leaves the three-center and cross-term parts of E_J^xy and E_x^xy on
  the host.
- **`hessian_response`**, on every GPU under the manager's lock: the
  right-hand sides a batch of atoms at a time, the CPHF, and the closing
  products. Its `Output` is `H_resp`, U on the host heap, each column's
  residual and the sweep count. U is an `Output` because the dipole
  derivative will read it.
- **`hessian`**, on gpu0: `Σ W d²(P|Q)` in the host pool at each W, the
  five terms, their sum, its asymmetry and its symmetrized form; then
  the harmonic analysis, whose one `3 n_atom` eigensolve is gpu0's.

### The manager's calls

In `fb-integrals`, `integrals/gpu/src/df_eri/`:

- **`build_jk` over many densities.** The contract that a manager is
  built for at most two densities goes. A pass takes any number its
  buffer holds, with the aux width the widest that fits beside them, and
  a new `Density` variant: a left factor of `n_occ` columns against a
  right factor the pass's densities share. `EriManager` gains the
  plan's question, how many such densities fit at a width of one aux
  shell, as `gradient_fits` is the gradient's.
- **`EriManager::hessian`**, the explicit pass and the cross terms. The
  gradient pass's second pass is split so that the Γ of a batch feeds
  either kernel; `gradient.rs` keeps the gradient's launch and
  `hessian.rs` holds the second-derivative launch and the walk.
- **`EriManager::jk_derivative`**, J^(x) and K^(x) for a batch of atoms.

### The kernels

| Kernel | What it does | Status |
|---|---|---|
| `ssd2eri3<la, lb, lP>`, `la <= lb <= 3`, `lP <= 6`, 70 classes | `Σ Γ d²(mn\|P)` at a spherical Γ, one cell a warp, into the `(3 n_atom)²` accumulator | FelizJueves's `ssd2eri3_` (FelizJueves#760); its acceptance is FelizJueves#761 |
| The uncontracted first derivative, `(∇_k m n\|P)` for one aux atom's rows | The blocks the cross terms and the derivative J/K read | FelizJueves's `ssxeri3_`, writing spherical blocks (FelizJueves#760); its acceptance is FelizJueves#762 |
| `d²(P\|Q)` and `d(P\|Q)` | The metric's derivatives | Host, not a kernel: `fb-integrals-host` |

Both ladders are emitted in the low-stack forms `tools/emit/lowstack.py`
picks, and their compile times are measured with
`devtools/kernel-compile-watchdog.sh` before the classes are committed.
Each `.cu` goes through `devtools/cross-backend-check.sh`.

### Frequencies

The mass-weighted Hessian with translations and rotations projected out,
its eigenvalues as wavenumbers, `3 n_atom − 6` of them (5 for a linear
molecule), imaginary ones written negative. Masses are the most abundant
isotope's, a table in `fb-core`. The frequencies are written always;
`hessian.json` records the gradient's largest component beside them, and
the run warns when it is above 1e-4 hartree/bohr, since they are then
not those of a stationary point.

### What a run writes

`hessian.npy`, `3 n_atom × 3 n_atom` float64 in hartree/bohr², exactly
symmetric, in the xyz file's atom order; and `hessian.json`:

- `asymmetry`, the largest |H − Hᵀ| of the terms' sum, which symmetrizing
  discards;
- `sum_rule`, the largest |Σ_A H[3 A + k][y]|;
- `cphf`: the sweep count and the largest column residual;
- `frequencies`, in cm⁻¹, and `gradient_max_abs`;
- under `terms = true`, `terms`: `one_electron`, `nuclear_repulsion`,
  `coulomb`, `exchange`, `response`, the split of PySCF's
  `df.hessian.rhf` and the C++ tree's references.

The gradient's products are written too, as the chain ran it.

### The bars

Each is fixed where it is set and held by one run. The references are
`steps/tests/data/hessian_reference.py`'s, PySCF's `df.hessian.rhf` over
the same fitting set: a skew water and a skew formaldehyde in cc-pVDZ /
cc-pVDZ-JKFIT, and the water in cc-pVTZ / cc-pVTZ-JKFIT.

| Held | Bar | From | The C++ tree measured |
|---|---|---|---|
| Each host second derivative against a central difference of the host gradient | the difference's own error | h = 1e-4 bohr | |
| Coulomb's and exchange's explicit terms against PySCF's `_partial_hess_ejk` | 1e-9 | the fit's solves at the JKFIT sets' conditioning | 9.1e-11 |
| U against PySCF's CPHF solutions | 1e-8 | both solves' tolerance, 1e-10, over the smallest ε_a − ε_i | 5e-11 |
| `H_resp` against PySCF's total less its explicit part | 1e-7 | the two CPHF tolerances through B, a few hartree/bohr | 9.1e-12 |
| The total and each term against PySCF | 1e-7 | the same | 1.3e-10 |
| The sum's asymmetry | 1e-10 of max \|H\| | each term is symmetric to rounding | 1.4e-14 |
| The translational sum rule | 1e-8 | the CPHF tolerance, over the second index | 8.7e-12 |
| The total against a central difference of `calculation = "gradient"` | 1e-5 | h = 1e-3 bohr, the difference's truncation, each displacement a full SCF | 3.6e-7 |
| Forced batches (one atom a batch, three densities a pass), a ring of one, two GPUs, each against the plain run | 1e-10 of max \|H\| | the order of the sums | 1.4e-12 |
| Water's frequencies at its DF-RHF minimum against PySCF's | 1e-3 cm⁻¹ | the Hessian's 1e-7 through the mass-weighting | 4.3e-6 |

### Where the code goes, and in what order

Pieces on one row of the same wave do not depend on each other.

| Wave | Piece | Where |
|---|---|---|
| 1 | d²S, d²T, d²V, d²(P\|Q) contracted, and V_nn's second derivative; `per_atom`'s accumulator generalised past `3 n_atom` | `fb-integrals-host`, a module each; the nuclear term in `fb-basis` beside the gradient's |
| 1 | S^x, T^x, V^x as matrices for a batch of atoms; M¹ | `fb-integrals-host` |
| 1 | `build_jk` over many densities, with the shared-factor `Density` | `fb-integrals`, `df_eri/manager.rs` and `pass.rs` |
| 1 | `ssd2eri3` and the uncontracted first-derivative kernel, emitted, committed, and each with its C entry point and safe binding | FelizJueves; `tools/emit/df_hessian_kernels.py`; `integrals/kernels/`; `fb-integrals-sys` |
| 2 | The lockstep PCG, against PySCF's `solve_mo1` | `fb-steps`, `steps/src/steps/pcg.rs`, private beside `diis.rs` |
| 2 | `one_electron_hessian` | `fb-steps` |
| 2 | `EriManager::hessian`: the explicit pass, then the cross terms | `fb-integrals`, `df_eri/hessian.rs` |
| 2 | `EriManager::jk_derivative` | `fb-integrals`, `df_eri/` |
| 3 | `df_hessian`; `hessian_response` | `fb-steps`, `steps/src/steps/hessian.rs` |
| 4 | `hessian`, the config, the products, the example; the masses and the harmonic analysis | `fb-steps`, `bus.rs`, `examples/hessian.toml`; `fb-core` |
| 5 | The measured table: water to gly10, on one card and on every card | This page |

`experimental/one_electron_hessians` keeps its dipole and quadrupole
Hessians and stays, as `one_electron_gradients` did.

## Open

- **The spherical kernel forms** are the one dependency outside this
  tree. If their acceptance is slow to arrive, wave 1's other three rows
  and all of the response part do not wait for it.
- **Stack at f.** A second derivative reads Hermite expansions two above
  the class. Whether every (ff|lP) class holds its stack in a low-stack
  form is measured, not assumed.
- **The response pass's width.** k densities narrow the aux batch within
  a fixed buffer. Where the best trade lies is timed at molecule scale
  once the pass exists; until then k is one atom batch's `3 s`, the batch
  the widest whose k fit at one aux row, and three at the least.
