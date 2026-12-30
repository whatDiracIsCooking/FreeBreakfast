# Rust rebuild: the DF-RHF gradient

The analytic nuclear gradient of a closed-shell density-fitted RHF,
`[scf]` with `[gradient]`. It was built first as a prototype over the
host derivatives of `experimental/one_electron_gradients`, a port of
`cpp-final:src/gradient`'s `df_rhf` held to the same PySCF references;
the prototype is deleted, and what it measured is in
[`measured/gradient.md`](measured/gradient.md). This page is the gradient's design: its equations and
passes, the screen, which centre of (mn|P) is derived, and "How it runs".
Each piece's own answers live in the artefact they belong in, its
doc comment, its contract or its test ([`design.md`](design.md), "Where a
design lives"), and this page keeps only what spans the pieces.

## The gradient as built

### The equations

The gradient is the sum of six terms, each `n_atom × 3` in
hartree/bohr:

```text
dE/dR = Σ D dT + Σ D dV − Σ W dS + dE_J + dE_x + dV_nn
```

D = 2 C_occ C_occᵀ is the density and W = 2 C_occ diag(ε_occ) C_occᵀ the
energy-weighted density, both formed on the host from the converged
orbitals and their energies. `Σ D dV` includes the nuclei's own motion,
and dV_nn is the nuclear repulsion's derivative. dE_x is the exchange
term of the energy ½ tr(D J) − ¼ tr(D K), so PySCF's −½ dE_K.

The two-electron terms go through the fit. With the metric
M = (P|Q) = L Lᵀ, its Cholesky factor L, and B = L⁻¹ (P|mn) the
fitted tensor the SCF already holds, M⁻¹ is only ever applied as two
triangular solves by L:

- **Coulomb.** u = B vec D, the fitted density d = L⁻ᵀ u = M⁻¹ (P|mn)
  D_mn, then Γᴶ = d ⊗ vec D and Wᴶ = −½ d dᵀ.
- **Exchange.** The fitted occupied pairs c_P,ij = (L⁻ᵀ A)_P,ij with
  A_Q = C_occᵀ B_Q C_occ, their back-transform
  Y_P,in = Σ_j c_P,ij C_nj, then Γᴷ_Pnm = −2 Σ_i Y_P,in C_mi and
  Wᴷ = c cᵀ.
- **The derivatives.** dE_J + dE_x = Σ Γ d(mn|P)/dR + Σ W d(P|Q)/dR,
  with Γ = Γᴶ + Γᴷ and W = Wᴶ + Wᴷ. The three-center sum is the device's
  (`ssgeri3`, below), the metric's the host's.

The gradient is linear in Γ, so one `ssgeri3` launch per class over
Γᴶ + Γᴷ gives dE_J + dE_x, the fused form and the default. Split, a second
launch per class over the same cells gives the two apart, into two
accumulators.

### Spherical throughout

Every matrix and tensor is spherical end to end: D, W, B, Γ, Wᴶ and Wᴷ are
in real solid harmonics on every index, and no array has a Cartesian
index. **What a kernel writes to global memory is spherical**, and no
basis-wide Cartesian-to-spherical matrix is formed anywhere. The Cartesian
primitives meet the spherical matrices one shell pair at a time on the
host and one cell at a time on the device, through each shell's own
solid-harmonic block (`fb_basis::SolidHarmonics`):

- **On the host**, each shell pair carries its block of the spherical
  matrix to its Cartesian functions, U_a M_ab U_bᵀ, before its
  primitives. That is one small transform per pair, cheaper than
  transforming the 6 to 9 derivative blocks a pair makes.
- **On the device**, each `ssgeri3` thread carries its cell's block of Γ
  to the Cartesian weights the derivative integrals contract with, in
  registers.

**No derivative integral is stored.** Each is contracted with its weight
where it is formed: a host shell pair's derivative blocks with that pair's
block of D, W or the metric weight, and a cell's d(mn|P)/dR with its block
of Γ, in the thread that forms it, which adds its share of the
`n_atom × 3` result atomically. Only the result and the weights are ever
arrays. The gradient builds no store of its own; it reads the one a
Hessian's run built for its response, where the plan holds it ("Steps").

### The passes

The work splits by where each piece is cheap.

- **On the host, on rayon**: the derivatives of S, T, V and the metric
  (P|Q), each contracted with its matrix, and the nuclear repulsion's.
  S and T use Obara-Saika per axis, differentiated on the bra's centre. V
  uses McMurchie-Davidson with the Hermite expansion one order up on each
  side, the matrix contracted into Hermite space once per primitive pair,
  so each nucleus needs only its `R_tuv` and a dot product. The metric is
  McMurchie-Davidson with one Hermite Gaussian per electron, directly in
  the solid harmonics as `fb-integrals-host`'s `df_metric`: a Hermite
  Gaussian's derivative by its centre is the next one up, so the bra's
  derivative reads `R_tuv` one order higher. The rayon tasks are the
  atoms: one task walks its atom's shells against those of every atom up
  to it and folds into a `3 n_atom` accumulator of its own, and the
  accumulators are summed in the atoms' order, a wave of tasks at a time,
  so the result is bitwise the same on any thread count. The Boys
  function is `fb-integrals-host`'s.
- **On one GPU**: everything that reads the fit, in two passes over **aux
  batches**, runs of whole aux shells, as the J/K call takes B's rows
  ([`programming_model.md`](programming_model.md), "The EriManager"). B
  and Γ are never whole on the device.
  - *Pass one* reads B. A batch's packed rows go up as they are and are
    spread into squares B_Q by the J/K call's `packed_gather`. Then
    u_Q = B_Q · D (gemv), X_Q = B_Q C_occ and A_Q = C_occᵀ X_Q
    (strided-batched gemms). A comes down into the host's
    `naux × nocc²` array, rows at the batch's place.
  - *From the MO store* there is no pass one. A is the store's occupied
    block `(ij|Q)` before the fit ([`memory.md`](memory.md), "The MO
    store"), and at D = 2 C_occ C_occᵀ, u_Q = 2 Σ_i A_Q,ii, the block's
    trace, summed on the host. The fit reads each packed pair's column of
    A from the block's rows, so the occupied block is held once, the
    store's, and the fitted pairs c are still the pass's. This is the
    closed shell's identity: with more than one exchange factor, or a
    Coulomb density that is not 2 C Cᵀ of the one factor, pass one runs.
  - *The fit* is whole-aux but cheap: d = L⁻ᵀ u is one trsm, and
    c = L⁻ᵀ A, independent per occupied pair, runs a chunk of columns at
    a time (upload, trsm, download), Wᴷ = c cᵀ summed over the chunks.
    A is symmetric in ij, so only the packed pairs i ≤ j are fitted, the
    diagonal ones and then the rest at twice the weight in the product,
    a syrk ("The fit over packed pairs"); each comes down to its column
    and its mirror's. Wᴶ is formed on the host.
  - *Pass two* builds Γ. A batch's rows of c and its cells (every shell
    pair against its aux shells, written on the host) go up; Y, Γᴷ and Γᴶ
    are formed over the batch's rows by gemms, spherical as built; then
    `ssgeri3`, one launch per (la, lb, lP) class, takes the batch's row
    count as its n_aux and each cell's aux offset relative to the batch,
    adding into one `n_atom × 3` accumulator across the batches.

  Wᴶ and Wᴷ come back to the host, whose (P|Q) derivative contracts them.

The device holds L and Wᴷ (naux² each), d, D and C whole; a batch of r
rows takes r (nao² + nao nocc + nocc²) doubles of the ERI buffer and
r nocc² of its pinned staging, plus its cells, and each row of it that
streams from B's host copy n_col more of each, n_col B's kept packed
columns ("The batch's width"): the squares are reused for Γ and for a
column chunk of the fit, X for Y, and A's rows for their fitted ones. The
host holds, besides the SCF's B, the fitted occupied pairs,
`naux × nocc²`. The `ssgeri3` ladder is orbital shells through g and aux
shells through l = 8, the energy's, so a basis past it is
refused before the SCF (`EriManager::derivatives_reach`), and a batch's
r nao² must fit the kernels' 32-bit index.

### Which centre is derived

Each of a cell's three centres is differentiated by its own rule, and
**no centre of (mn|P) is inferred from the others**:

- the orbital pair's centres A and B by the Cartesian rule on the
  per-axis Hermite expansion coefficients one index above the class,
  ∂E^{ij}_t/∂A = 2α E^{i+1,j}_t − i E^{i−1,j}_t, and B likewise;
- the aux centre C by the Hermite shift: the aux function's one-centre
  expansion does not depend on C, and the Hermite integral reads P − C,
  so ∂[t + τ]/∂C_k = −[t + τ + 1_k].

So the sum of the three-center term over the atoms is zero only by the
arithmetic, and translational invariance is a check of the kernel, not a
property built into it. `ssgeri3` computes all three centres: deriving
the second bra centre as minus the other two, which would cost one set
of raised and lowered tables instead of two, is neither built nor
measured. On the host the one-electron terms do use it: S
and T are invariant, so a pair's ket derivative is its bra's negated and
pairs on one atom are skipped; V's nucleus derivative is minus the bra's
and the ket's together; the metric skips pairs on one atom. The checks of
those terms are central differences.

### What the landed pass measures

`EriManager::gradient` says where its time went as scopes of
`df_gradient` ([`diagnostics.md`](diagnostics.md), "Scopes"), so
`timing.json` has them with no struct of stage times and no second
clock: `pass one` (where it runs, not from the MO store), `fit` and
`pass two`, each a stage over every GPU's stream, and under each, on a GPU's thread, its stages of one batch or
one column chunk, each ended over that GPU's stream and its first ring
stream. Under pass two's `launches` a plain scope, `cells`, times the
host's write of one kernel launch's cells, so its count is the pass's
kernel launches. Without `sync_stages` a stage's row is its enqueueing
and the host waits the pass makes anyway; with it each stage runs to the
device's end, which ends the overlap of a batch's copies with the
compute before it. `steps/tests/device/df_gradient_device.rs` holds the rows on
water. The Hessian's explicit pass runs the same second pass, so
`df_hessian` has pass two's three rows too. What they measured is in
[`measured/gradient.md`](measured/gradient.md).

### The batch's width

**Why the pass's batches stopped at the J/K call's width.** The J/K
width is the widest whose packed rows of B one pinned buffer of the
pass's ring holds, 128 MiB ([`memory.md`](memory.md), "The budget"): 62
rows at gly10 and 16 at gly20, far under what the ERI buffer holds. A
gradient batch that streams rows of B stages them through as many
bytes, so the cap is the staging's, and it was applied to every batch of
the pass. The strided-batched gemms take any batch count; the kernels'
32-bit index bounds a batch's r nao², 3986 rows at gly10 and 1029 at
gly20, and binds neither.

**Each batch is as wide as what it stages allows.**

- **A batch that streams rows of B**, pass one's on a GPU that does not
  hold its whole share: the widest whose batch, every row staged, fits
  the ERI buffer and its pinned staging, never past the J/K width. As
  before.
- **A batch that streams none**, pass two's, which reads c, d and the
  factors alone, and pass one's on a GPU whose whole share is resident:
  the widest that fits the buffer beside the staging above, past the J/K
  width and never past a GPU's share of the rows, so every GPU has
  batches. Its row is nao² + nao k + Σ k² doubles of the buffer and Σ k²
  of the staging, k a factor's columns (nocc, a closed shell's one
  factor).

The buffer is `eri`'s, sized as it was, so no plan's bytes move and the
least `[eri] mem_per_gpu` that holds a batch of one aux shell is the same
(`EriManager::gradient_fits`). The fit's column chunks are cut by the
staging's rows, as they were. The Hessian's explicit pass runs the same
second pass and keeps the J/K width: it is not measured at a wider one.
The width is no tuned constant but a bound from the sizes and the buffer,
so nothing is chosen per card ([`measured/gradient.md`](measured/gradient.md), "The batch's width").

### The fit over packed pairs

**Each pair i ≤ j is fitted once.** A_Q = Cᵀ B_Q C is symmetric in ij,
so c = L⁻ᵀ A is too, and Wᴷ = Σ c cᵀ over every column is the sum over
the packed pairs, a pair i < j at twice the weight. The fit takes a
factor's k (k + 1) / 2 pairs, its diagonal ones and then the rest, a
column chunk at a time as before, shared out over the GPUs as B's rows
are: half the trsm and half the product's columns. The host's store
stays `naux × nocc²`, as pass two and `df_hessian` read it: a chunk
gathers its pairs' columns of A from it and, once down, writes each
fitted pair to its own column and its mirror's, so the store is whole
when the fit ends. The product is a syrk into Wᴷ's lower triangle,
mirrored once at the end, so its multiply-adds halve again.

**The product under emulation** is the run's `[resources]
fp64_emulation_bits`, which already emulates every `f64` syrk of a run
(K's products in a J/K call among them) and so reaches the fit's with no
key of its own; it stays off by default and is CUDA's alone. The int8
fp64 GEMM of `experimental/ozaki2_int8` is not brought in: on the 3080
it measured 2.6 to 3.7× faster than cuBLAS's 53-bit emulation at the K
pass's shapes, and 10 to 20× faster than the pass's `Dsyrk`.
What the packed fit measured is in [`measured/gradient.md`](measured/gradient.md), "The fit over
packed pairs".

### The cells' write

**A pair's cells are written a field at a time.** A launch's cells are
every kept pair of its class against every aux shell of the batch of its
momentum, so a pair whose cells the split leaves whole ([`gpu_layer.md`](gpu_layer.md),
"Deep contractions") is one run over the launch's shells: its six fields
the same along the run, the shells' four the same for every pair. The
host writes such a run as ten contiguous stretches of the staging, six
fills and four copies of the shells' columns, where it wrote each
sub-cell's ten fields one at a time through nested iterators; a pair
whose cells are cut is written as before. The cells, their order and
their launches are the same, so the kernel's work does not move and the
terms differ only by the order of its atomic adds. The write stays on
the GPU's thread, one launch's cells at a time, and neither the device
nor the plan holds more: the A100's pass two was the host's
([`measured/gradient.md`](measured/gradient.md), "What the landed pass measures"), and a write a few times cheaper is
most of what taking it off the path would buy, with no kernel and no
buffer of every launch's cells. What it measured is in
[`measured/gradient.md`](measured/gradient.md), "The cells' write".

### One pass for several adjoints

**Adjoints at the same orbitals share one derivative pass.** A carried
step's QD states and coupling each contract the same derivative
integrals with a store of their own, formed against one partner, the
transform at those orbitals. `EriManager::fit` takes the adjoints' stores
one after the other against that partner and solves each partner chunk
once for all of them, the stores' chunks after it, each weight but the
first in the ERI buffer; where the buffer does not hold them it fits a
store a call. `EriManager::three_center_run` then takes each adjoint's
fitted store, factors and Coulomb pairs as a density of its own, Γ a
slab of the batch per density, and `ssgeri3_d6`, the several-density form
the MP2 Hessian's batch already launches, generates each class's
integrals once for up to six of them. That form is the low-stack one at
every class, (pp|d) included, whose one-density kernel is unrolled; a
k = 1 pass keeps `ssgeri3`. Each adjoint's fit, weight and term are its
own pass's within 1e-12 of their largest element, the same products
summed in another order (`integrals/gpu/tests/device/three_center_run_device.rs`,
on decapentaene and at g and l = 8). The partner's transform is the
caller's, made once.

**Their slabs in two parts.** `EriManager::transform` and
`EriManager::fit` take each slab as its leading orbital rows on gpu0 and
the rest on the host, `(None, host)` or the fit's `FitOf::host` all on
the host. The transform
writes a batch's device rows on gpu0 by a `geam`, another GPU's through
gpu0's pinned end; the fit solves the device columns on gpu0 alone. The
slab and the fitted stores are the all-host call's, and each weight is,
but for the order of its sum. `EriManager::three_center_run` takes its
stores so too: a batch's device columns come into its slot by one
`geam`, the host columns are uploaded as before, and each term is the
all-host run's within 1e-10 of its largest element; on several GPUs
gpu0 runs first, then each other GPU, its device rows through gpu0's
pinned end.

## The screen

B's build is Schwarz-screened at `[eri] schwarz_threshold`: a dropped
shell pair has no cells and zero columns of B
([`programming_model.md`](programming_model.md), "The EriManager"). The
prototype's references run unscreened. The gradient pass follows the
build's screen: its cells skip the shell pairs the build dropped,
the records' screen formed again at the same threshold, and it reads B in
its packed columns, a dropped pair's zero, so the gradient is that of the
screened energy.

**No cell is screened further, by its block of Γ: a count says it does
not pay.** A cell, one kept shell pair against one aux shell, would be
dropped where `max|Γ block| · Q_mn · Q_P` is under `[eri]
schwarz_threshold`, Q_mn the pair's screen bound carried to its
spherical functions and Q_P the aux shell's largest `√(P|P)`. It leaves
out the derivative's factor, so it is a first-order estimate, as the
bars below are. A screen may not download Γ for it, so it would form the
block's bound on the host: `max|D block| · max|d_P|` for Γᴶ and
`2 max‖C_m‖ max‖C_n‖ max‖c_P‖` for Γᴷ, C's rows and c_P's `n_occ²` in
2-norm. **The rule:** a screen is built only if the cells it drops are at
least 10 % of pass two's `ssgeri3` time.

At the default 1e-12, by the count in [`measured/gradient.md`](measured/gradient.md), "The
screen", the exact estimate would drop 20.9 % of gly10's
kernel time, but the bounds a screen can form drop 8.3 %, under the
rule: 0.32 s of 3.83 s, 2.8 % of gly10's `df_gradient` of 11.23 s.
gly20, twice the chain, drops 7.4 % by the bounds: the share does not grow
with the size. The bound on Γᴶ is exact, `D_mn d_P` being Γᴶ itself; what
loses is the bound on Γᴷ, read from its form: canonical orbitals' row
norms and c_P's whole norm see none of the cancellation in the sum over
the occupied pairs by which Γᴷ falls between a pair and a distant aux
shell. A screen nearer the exact estimate would need Γ's block maxima
from the device each batch, which this count does not price.

Two cases of `steps/tests/device/gradient_device.rs` hold the gradient where
`[eri]` and `[scf]` keep their defaults, on a stretched water dimer in
cc-pVDZ / cc-pVDZ-JKFIT (the PySCF water beside the distorted one, 9.3
bohr apart) whose default screen, 1e-12, drops 8 shell pairs. Each bar is
derived from what the analytic formula leaves out, at first order in what
moves, and reads its runs' own quantities.
The formula omits the orbital response, so a gradient moves by
`δg_x = U^x · w`, w the orbital gradient (`√2` times the SCF's final
commutator, `ScfOutput::residual`, in norm) and U^x the CPHF's solution
(`HessianResponseOutput::u`): the tight run of each case is a Hessian,
about two seconds of the dimer on the card, for its U. For the screen the
dropped columns' bound the build measures (`EriManager::dropped_bound`,
each dropped pair's screen bound times its spherical columns, summed)
goes through their explicit derivative, over the dimer's largest
interatomic distance, and through the orbitals' response to the Fock
matrix they move; the energy's and the Fock matrix's sensitivity to a
column are formed from the unscreened run's B and D, its columns' AO
pairs read by `df_eri::pair_columns`, and C's norms carry the Fock
matrix's change into the MO basis. The screen's bar is a first-order
estimate, not a proven bound. It leaves out the kept columns' term
`T_x = Σ_Q tr(ω_Q · C_oᵀ Bˣ_Q C_o)`, the screen's change of the energy's
sensitivity to B against the kept columns' derivative. That term needs the
occupied-occupied block of the fitted Bˣ, which no step reads back. The
dropped columns' `2 μR ‖B‖` also leaves out the Gaussian's own shift.

| Held | Measured, max \|Δg\| | Bar | Derived from |
|---|---|---|---|
| The default screen against none, the SCF at 1e-12 Eh and a commutator of 1e-10 in both | 1.2e-14 | 1.1e-9 | the dropped columns' measured bound, 3.2e-12, through their explicit derivative (the energy's sensitivity 9.7e-4 Eh) and the orbitals' response (the Fock matrix's 25 Eh, `‖C_o‖ ‖C_v‖` 13, `‖U^x‖` at most 0.25); the two runs' convergence at commutators of 1.8e-11 |
| The default `[scf]` tolerances against the tight ones, the screen at its default in both | 4.7e-9 | 1.4e-8 | commutators of 4.0e-8 and 1.8e-11, through `‖U^x‖` at most 0.25 |

Both in hartree/bohr, one run on an RTX 3080. The screen moves the
gradient by less than the two runs' rounding: they take the same path, and
the dropped columns lie far under the threshold. The default `[scf]`
moves it by 5e-9, a third of the first-order bound.

## How it runs

### Config

`[scf]` with `[gradient]` is the chain to the SCF, then
the gradient. A multiplicity above 1 is refused in setup, `Unsupported`
at `[molecule]`'s spin line, in the one shape of
[`derivatives.md`](derivatives.md), "The refusal": the gradient is
closed-shell. An optional
`[gradient]` table has one key of its own, `terms`, false by default,
which asks for the terms apart: the pass split, and the six terms
written; beside it, as for each of the three steps' tables, `load` and
`write` ([`step_files.md`](step_files.md), "Config"). There are no batch
keys: the batch width comes from the budget. `[scf]` and
`[eri]` keep their defaults: nothing in them depends on the property requested.
An `[eri] mem_per_gpu` whose ERI buffer holds no gradient batch of one
aux shell is refused when `df_gradient` is budgeted, `Unsupported` naming
the key and its value, so `--budget-only` says so before the SCF runs
(`EriManager::gradient_fits`). Each refusal, a multiplicity above
1, an unknown `[gradient]` key and that buffer, has a host case
(`steps/tests/host/steps_host.rs`). `examples/gradient.toml` runs
it on water, `[scf]` and `[eri]` at their defaults: its test checks the
files and their sums, not values held to the references, so it needs no
tighter SCF. The PySCF cases of `steps/tests/device/gradient_device.rs` set the
tight tolerances themselves.

### Steps

What these steps share with every method's derivatives, the property
steps they are folded into and the density contract, is
[`derivatives.md`](derivatives.md)'s.

Four steps of `fb-steps`, after the SCF:

- **`densities`**, `Densities<Scf>`, a gpu0 step with no lock: the
  closed-shell SCF's D, copied, and W = 2 C_occ diag(ε_occ) C_occᵀ formed
  on the host, both uploaded to gpu0 ([`derivatives.md`](derivatives.md),
  "Two slots").
- **`one_electron_gradient`**, `OneElectronGradient<Scf>`, a host step:
  at `densities`' D and W, `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear
  repulsion's derivative, each `n_atom × 3`, on the host pool, from
  `hessian_shell`'s first derivatives where the plan holds them (below). It takes no
  lock, so the executor runs it beside the device work.
- **`df_gradient`**, `DfGradient<Scf>`, the property's impl over the
  SCF ([`derivatives.md`](derivatives.md), "Two slots"): the manager's gradient pass at the
  SCF's D and C_occ on gpu0, one exchange factor of scale −1, under the
  manager's lock and every GPU's; its scratch `gradient_scratch`'s bytes
  on every GPU, and the fitted pairs' store, W and the three-center
  terms heap slabs of its `Output`. It reads `mo_store` optionally,
  `Option<MoStoreStep>` ([`hessian.md`](hessian.md), "Steps";
  [`step.md`](step.md), "Reads and the optional read"): where
  the plan holds it (a Hessian's, by default) the pass takes A and u
  from its occupied block and runs no pass one ("The passes"); where it
  does not (a gradient alone, or a Hessian with `[scf.response]
  mo_store_product` and `explicit_orbital_hessian` off), pass one runs.
  Which it is comes from the graph, not from a key of its own. Its bytes are the same either way:
  the fitted pairs, `naux × nocc²`, are its own, and A has no array
  beside them in either form.
- **`gradient`**, `Gradient<Scf>`, the blanket sum over every method
  with a hook ([`derivatives.md`](derivatives.md), "The property
  steps"), the SCF's adding no field to the record; a host step with no
  lock and no scratch:
  `Σ W d(P|Q)` in the host pool at each W of the pass, from
  `hessian_shell`'s M¹ where the plan holds it (below), the six terms,
  and their sum, by `fb_integrals_host::df_gradient`'s
  `two_electron_term` and `sum`, which every DF gradient's sum step
  calls. They are `steps/src/steps/gradient/df.rs` and `gradient/sum.rs`.

The one-electron and metric derivatives are contracted after the SCF, at
the converged D and W and at the pass's W, never stored: no skeleton of
uncontracted S^x, T^x, V^x or (P|Q)^x is built beside the SCF. For one
gradient a stored skeleton saves no wall time, since the host half
already finishes beside the device half (31 s against 224 s at gly20 in
the prototype, [`measured/gradient.md`](measured/gradient.md), "What the gradient measures"), and V's stored operator part would cost more than
contracting it, so a gradient alone plans no store. A Hessian's run
stores them, in `hessian_shell` beside the SCF, for its response
([`hessian.md`](hessian.md), "The one-electron store"), and its
gradient's steps read that store optionally, `Option<HessianShellStep>`
in `one_electron_gradient`'s and `gradient`'s `Reads`: where the plan
holds it they contract its first derivatives with D and W and its M¹
with the pass's W rather than form the integrals again (#2678), and
where it does not, or the store holds no first derivatives past the
host cap, they contract their own.

### The manager's call

`EriManager::gradient`, beside `build_jk`. It takes a Coulomb
density D and a list of exchange factors, each an `n_ao × k` device buffer
C with a scale s, for the energy ½ tr(D J(D)) + Σ s tr(P K(P)), P = C Cᵀ (a
closed shell's is one factor, s = −1), and leaves on the host the
three-center term `Σ Γ d(mn|P)/dR`, fused or Coulomb and exchange apart,
and W_PQ: pass one, the fit and pass two as above, the port of the
prototype's device half with one room. Its aux batches are carved from
the ERI buffer and its pinned staging, as a J/K call's are, so their width
comes from `eri`'s budget: the widest batch the buffer holds, a batch
that streams rows of B never past the J/K call's width and one that
streams none past it ("The batch's width"). What is whole on a GPU beside L (the records formed
again, Wᴷ, d, the accumulators) is the caller's step scratch on every GPU,
whose bytes `EriManager::gradient_scratch` gives its `mem_budget`, and the host's
`naux × nocc²` store of the fitted pairs is a slice the caller hands in.
So is, where the caller has it, the MO store's occupied block, `naux ×
nocc (nocc + 1) / 2` on the host: given it, the call takes A and u from
it and runs no pass one ("The passes"), for one factor whose D is
`2 C Cᵀ`, the caller's promise.
`EriManager::fit` is the same fit over a caller's store and a partner of
its shape, with its weight `W[A, B]`
([`mp2_gradient.md`](mp2_gradient.md), "The store"), its chunks in the
ERI buffer and its sum in the scratch `EriManager::fit_scratch` sizes.
`EriManager::three_center` is pass two alone, with no pass one and no
fit, over a caller's three-index density
([`mp2_gradient.md`](mp2_gradient.md), "The store"): a host store
`n_aux × n_occ × k`, a left factor of `n_occ` columns and a right one of
k on gpu0, a scale, and a list of Coulomb pairs, each a fitted vector on
the host against a density on gpu0. Γ of a batch is their sum,
`2 s Σ S L R + Σ d ⊗ vec D`, by the same gemms: `Y = S Rᵀ`, a row's
`n_ao n_occ`, then `Γᴷ = 2 s Y L`, then each pair's rank-one update. The
DF-RHF pass is its case k = `n_occ`, both factors C_occ, the store the
fitted pairs and the one pair `(d, D)`, and runs the same batches and
launches, as the Hessian's explicit pass does. A batch of r rows takes
`r (n_ao² + n_ao n_occ + n_occ k)` doubles of the buffer, the store's
`n_occ k` where the fitted pairs' `n_occ²` were, and its width is pass
two's; `EriManager::three_center_least` is the bytes a plan hands the
manager for a batch of one aux shell, `EriManager::three_center_fits`
its refusal, and `EriManager::three_center_scratch` the records, the
pairs' vectors and the accumulators in the caller's scratch. A lease's
carves last one call of its step's body, so each call takes a `ResidentScratch`,
carved by its first call past the bytes the caller names, `Past::NONE` or
another call's scratch at the start of the step's regions, and reused by
every later one ([`memory.md`](memory.md), "Step scratch"): one step
declares `three_center_scratch(…, fit_scratch(dims, Past::NONE).into())`, the fit's
bytes then the pass's, and calls `fit` then `three_center`, either as
often as it likes. The DF-RHF pass's own scratch starts its regions, as
before.
`EriManager::coulomb_vector` is pass one's gemv and the solve for d
alone, at a caller's density on gpu0: `d = L⁻ᵀ B vec D`, `n_aux` left on
the host, over every element of D with no factor and no weight, so at
the pass's Coulomb density it is the pass's own d and `(d, D)` is a pair
`three_center` takes. It walks B as the transform does, every GPU over
its share in batches the ERI buffer holds, its rows of u added on the
host and solved once on gpu0, and takes no scratch of its caller's;
`EriManager::coulomb_vector_least` and `EriManager::coulomb_vector_fits`
are its plan's questions.
Its caller reads the manager as any reader of it does
([`programming_model.md`](programming_model.md), "The EriManager"). The
pass reads B's rows as follows:

- **Streamed rows**: a row of B its GPU does not hold comes from its
  host copy through that GPU's first ring stream.
- **Resident rows**: a GPU's resident rows are read where they lie,
  whole on it from the build on one GPU and, on several, filled with
  the other GPUs' columns by the pass itself when no J/K call has since
  the build, and only the rest
  stream, so a run whose every row is resident, B's host copy given back,
  runs too; a batch's rows are gathered into its squares from both, the
  batches cut as when every row streams.
- **Across every GPU**: pass one over each GPU's share of
  B's rows, the J/K call's, so each reads its own resident rows where they
  lie and streams the rest, u's rows summed on the host and solved on
  every GPU against its own L; the fit's packed occupied pairs
  shared out alike; pass two's aux batches in equal runs over the GPUs,
  each reading only c, d and the factors; D and the factors cross from
  gpu0 as a J/K call's densities do ([`memory.md`](memory.md), "Batched
  only"). The accumulators and Wᴷ come down from every GPU and are summed
  on the host in GPU order, not reduced onto gpu0 as the J/K call's
  fragments are: the terms are the host's, so this moves the bytes a
  reduction and its download would, with no receive buffer of `n_aux²` on
  gpu0 for the clique's sum to land in. A run on one GPU is the same
  arithmetic.

The bars: the pass's three-center term plus the host's metric term
against a central difference (h = 1e-4 bohr) of ½ tr(D J) − ¼ tr(D K)
from `build_jk`, within 1e-7 hartree/bohr, the difference's truncation
error (measured 1.6e-9 on a skew water in cc-pVDZ, the second-order
difference; `integrals/gpu/tests/device/df_gradient_device.rs`); narrowest batches,
split terms, resident rows and two GPUs (logical, and two devices at tier
5) each against the plain run within 1e-11, √N ε of the atomic adds and
the sum over the GPUs; and A and u from the MO store against pass one's,
on water and carbon monoxide, fused and split, within the same 1e-11:
the same gemms a row, summed in another order. The narrowest batches a
limit gives are the least `[eri] mem_per_gpu`'s, whose J/K width caps
pass one's, which stream: on water three rows there and ten in pass
two, many batches of its 116 rows in both; a J/K width of one row leaves
a buffer that holds no batch of the widest aux shell. The whole gradient is held to the prototype's PySCF references
at its bars, 1e-8 a term and 1e-9 the sum over atoms: the one-electron
terms in `fb-integrals-host` (`integrals/host/tests/host/gradient.rs`), Coulomb
and exchange in `fb-integrals` (`integrals/gpu/tests/device/gradient_device.rs`),
each at the run directories' committed orbitals, and the total, the
`gradient` step's own sum, in `steps/tests/device/gradient_device.rs`.

### What a run writes

The `gradient` step writes at its end, by default, `gradient.npy`,
`n_atom × 3` float64 in hartree/bohr in the xyz file's atom order, in C
order, and `gradient.json`: the per-axis sum over
atoms (`sum_over_atoms`), the largest and RMS components (`max_abs`,
`rms`), the SCF's final commutator (`residual`), and each term under
`terms = true` (`terms`, by PySCF's names: `kinetic`, `potential`,
`overlap`, `coulomb`, `exchange`, `nuclear_repulsion`).
`steps/tests/device/examples.rs` runs `examples/gradient.toml` and finds both.
`one_electron_gradient`'s and `df_gradient`'s files are off by default
([`step_files.md`](step_files.md), "Files").
