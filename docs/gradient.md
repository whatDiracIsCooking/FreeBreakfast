# Rust rebuild: the DF-RHF gradient

The analytic nuclear gradient of a closed-shell density-fitted RHF,
`[scf]` with `[gradient]`. It was built first as a prototype over the
host derivatives of `experimental/one_electron_gradients`, a port of
`cpp-final:src/gradient`'s `df_rhf` held to the same PySCF references;
the prototype is deleted, and what it measured is kept here. This page is
the gradient's design: its equations and passes, the screen, which centre
of (mn|P) is derived, and "The gradient's landing", where each piece is
built. Each piece's own answers live in the artefact they belong in, its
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
  batches**, runs of whole aux shells, as the J/K pass takes B's rows
  ([`programming_model.md`](programming_model.md), "The EriManager"). B
  and Γ are never whole on the device.
  - *Pass one* reads B. A batch's packed rows go up as they are and are
    spread into squares B_Q by the J/K pass's `packed_gather`. Then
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

### What the prototype checked

Each host derivative against a central difference (h = 1e-4 bohr) of
`fb-integrals-host`'s own S, T, V and (P|Q), at the difference's own
error. The whole gradient against the `df_rhf` references of the C++ tree
(PySCF `df.grad.rhf`, `tools/emit/gradient_reference.py`): H₂O, NH₄⁺ and a
distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in cc-pVDZ /
cc-pVDZ-acCD-6-6 and in cc-pVTZ /
cc-pVTZ-JKFIT, the SCF at 1e-12 Eh and a commutator of 1e-10, with no
Schwarz screening: every term and the total within 1e-8 hartree/bohr, the
total's sum over atoms within 1e-9, at the widest and the narrowest
batches, fused and split. Measured, the worst term was 1.4e-10 (the
distorted water's potential), the totals within 8e-12 batched or not, and
the sums over atoms below 5e-14.

### What the gradient measures

The landed `[scf]` with `[gradient]` on the glycine chains in cc-pVDZ /
cc-pVDZ-JKFIT after the nuclear gradient's milestone (the scopes, the
batch's width, the fit over packed pairs, the MO store's A and u and the
cells' write, below): the release binary at main 08bff47e on the RTX
3080 (sm_86, 10 GB), `devices = [0]` and 4 host compute threads, with
`sync_stages = true`, one run each, on 2026-12-05; not held to a bar.
`[eri]` at its defaults; `[scf]` loosened to `energy_tolerance = 1.0`
and `commutator_tolerance = 1.0`, so every SCF stops after 4 iterations:
the gradient pass's cost depends on the sizes and on B, not on how far
the SCF converged. Times are the steps' runs and `df_gradient`'s scopes
from `timing.json`; the SCF turn is the mean of its `contract` scope, the
J/K pass, and the batch counts are the scopes' counts. A gradient alone
builds no MO store, so pass one runs in each.

| | gly5 | gly10 | gly15 | gly20 |
|---|---|---|---|---|
| Atoms; nao / naux / nocc | 38; 379 / 1861 / 80 | 73; 734 / 3606 / 155 | 108; 1089 / 5351 / 230 | 143; 1444 / 7096 / 305 |
| Rows of B resident | 1861 of 1861 | 1588 of 3606 | 595 of 5351 | 226 of 7096 |
| `eri` | 1.03 s | 10.28 s | 47.42 s | 143.72 s |
| SCF turn (`contract`) | 0.37 s | 3.83 s | 20.92 s | 63.65 s |
| **`df_gradient`** | **1.32 s** | **10.15 s** | **43.29 s** | **113.02 s** |
| Its ratio to the SCF turn | 3.6 | 2.7 | 2.1 | 1.8 |
| `pass one` | 0.18 s (14 %) | 2.96 s (29 %) | 15.34 s (35 %) | 46.19 s (41 %) |
| `fit` | 0.08 s (6 %) | 1.05 s (10 %) | 4.60 s (11 %) | 12.96 s (11 %) |
| `pass two` | 1.05 s (79 %) | 6.13 s (60 %) | 23.30 s (54 %) | 53.79 s (48 %) |
| of which `gamma` | 0.13 s | 1.97 s | 13.13 s | 34.86 s |
| of which `cells` | 0.04 s | 0.31 s | 1.30 s | 2.31 s |
| `one_electron_gradient`, beside it | 0.72 s | 4.29 s | 14.89 s | 32.18 s |
| Batches, pass one / pass two | 3 / 3 | 59 / 22 | 192 / 69 | 444 / 153 |
| Column chunks of the fit | 2 | 4 | 10 | 21 |
| `ssgeri3` launches | 72 | 510 | 1566 | 3293 |
| Process wall (`execute`) | 4.3 s | 36.4 s | 175.5 s | 513.9 s |

- **The gradient costs under two SCF turns at gly20**, and its ratio to
  the turn falls with the size, 3.6 at gly5 to 1.8 at gly20: past gly5
  the turn streams most of B from the host each iteration, as pass one
  does once.
- **The device bounds it on this card.** At gly20 pass one's gemms and
  pass two's `gamma` are most of the 113 s, each about `naux nao² nocc`
  multiply-adds in FP64; `cells` is 2.0 % of `df_gradient`. Pass one
  grows from 14 % to 41 %: it streams B's rows as the SCF does, 226 of
  gly20's 7096 resident, and keeps the J/K width while it streams.
- **`one_electron_gradient` finishes beside it** at every size, 32 s
  against 113 s at gly20.

Against the prototype, one row, the comparison "Steps" reads: gly20 on the same card, the prototype's gradient 224 s in
110 batches with its host S/T/V 31.0 s beside it, its SCF converged in
1460 s and its device half in one room. Three things were measured and
left out:

- **A second room per batch parity**, so that a batch's uploads ran
  beside the one before's compute, did not pay in the prototype: gly10
  took 20.6 s in 10 batches with two rooms against 20.4 s in 6 with one,
  since both passes are bound by the GPU's compute and the second room
  halves the batch width.
- **The derived bra centre** ("Which centre is derived") bounded at 4 %
  of `ssgeri3`'s time and 2.5 % of `df_gradient` at gly10 on gfx1200,
  the B-centre's work dropped outright, so it is not built (#2312).
- **Pass two's cells screened by their block of Γ** was counted and not
  built: the bounds a screen could form drop 8.3 % and 7.4 % of
  `ssgeri3`'s time at gly10 and gly20, under its 10 % rule ("The
  screen", #2584).

The landed calculation, `[scf]` with `[gradient]` with `[eri]` and
`[scf]` at their defaults, on one RTX A6000 (`devices = [0]`), one run,
for comparison. The gradient is `df_gradient` and `gradient` together;
`one_electron_gradient` runs beside `df_gradient` on the host. The SCF
took 19 iterations, the screen at its default 1e-12.

| Molecule | Card | SCF | Gradient | Batches |
|---|---|---|---|---|
| gly10 (73 atoms) | RTX A6000 | 41.9 s | 11.3 s, the one-electron 1.6 s beside it | ≤ 62 rows (~59) |

Across cards: gly20 (143 atoms; nao 1444, naux 7096, nocc 305) in
cc-pVDZ / cc-pVDZ-JKFIT, `[scf]` with `[gradient]`, the release binary
on `devices = [0]`, `[0, 1]` and `[0, 1, 2, 3]` of RTX A6000s (48 GB,
sm_86, PCIe) and 56 host threads, one run each, on 2026-12-01; not held
to a bar. `[eri]` at its defaults; `[scf]` loosened to `energy_tolerance
= 1.0` and `commutator_tolerance = 10.0`, so the SCF stops after 4
iterations: the gradient pass's cost depends on the sizes and on B, not
on how far the SCF converged, so the loose SCF times the same pass. Times
are the steps' runs from `timing.json`; the steady turn is the interval
between the log's iteration lines 1 to 3, the loop's mean including the
first build; the process wall clock includes budget mode's 45-47 s.

| Devices | `eri` | SCF turn (steady / loop mean) | `df_gradient` | `one_electron_gradient`, beside it | Process wall |
|---|---|---|---|---|---|
| 1 | 120.7 s | 29.4 s / 34.0 s | 124.8 s | 8.8 s | 431 s |
| 2 | 61.6 s | 14.9 s / 18.2 s | 62.0 s | 9.7 s | 246 s |
| 4 | 31.7 s | 7.5 s / 10.1 s | 31.5 s | 9.0 s | 156 s |

`df_gradient` ran fused, in aux batches of at most 16 rows (the J/K
pass's width) in every run, and scales with the cards: 3.96× on four. On
one card 5345 of B's 7096 rows were resident and the rest streamed from
the host copy; on two and four every row was resident. The pass's
accumulators and Wᴷ are summed on the host in GPU order, while the SCF's
J/K fragments reduce onto gpu0 through NCCL ("The manager's call"). The
step's three phases are its scopes ("What the landed pass measures",
below). The three gradients agree within
6.6e-12 hartree/bohr. `steps/tests/device/gradient_gpus.rs` holds water's on two
devices and on every visible device up to four against one GPU at 1e-11.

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
`df_hessian` has pass two's three rows too.

gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT, `[scf]` with `[gradient]`
with `sync_stages = true`, the release binary on one A100-PCIE-40GB
(`devices = [0]`, sm_80, 40 GB) and 12 host compute threads, one run
each, on 2026-12-04; not held to a bar. `[eri]` at its defaults and
`[scf]` loosened as in the across-cards table above (gly10 stopped after
3 iterations, gly20 after 4). All of gly10's 3606 rows of B were
resident and 4100 of gly20's 7096. The pass's width is the J/K pass's in
both: the table is the pass before its second pass took a width of its
own ("The batch's width", which has both).

The same two on the RTX 3080 (sm_86, 10 GB) and 4 host compute threads,
one run each, on 2026-12-05, as above but for the card: the J/K width
held for every batch, by the binary of "The batch's width" built with
`EriManager::gradient`'s call of `cut` given `false`. Both SCFs stopped as
the A100's did, gly10 after 3 iterations and gly20 after 4. Under the
default device cap 1600 of gly10's rows of B were resident and 221 of
gly20's, so pass one streams on this card at both sizes.

| | gly10 | gly20 | gly10 | gly20 |
|---|---|---|---|---|
| Card | A100-PCIE-40GB | A100-PCIE-40GB | RTX 3080 | RTX 3080 |
| `eri` / SCF turn (`contract`) | 3.05 s / 0.24 s | 20.9 s / 2.73 s | 10.44 s / 3.14 s | 144.79 s / 49.63 s |
| `df_gradient` | 6.98 s | 40.30 s | 13.30 s | 163.97 s |
| `one_electron_gradient`, beside it | 2.87 s | 18.10 s | 4.05 s | 29.48 s |
| Width, rows a batch at most | 62 | 16 | 62 | 16 |
| Batches, pass one / pass two | 59 / 60 | 444 / 489 | 59 / 60 | 444 / 489 |
| Column chunks of the fit | 6 | 40 | 6 | 40 |
| `ssgeri3` launches (a batch) | 1356 (22.6) | 5016 (10.3) | 1356 (22.6) | 5016 (10.3) |

Each stage's time and its share of `df_gradient`:

| Stage | gly10, A100 | | gly20, A100 | | gly10, 3080 | | gly20, 3080 | |
|---|---|---|---|---|---|---|---|---|
| **`pass one`** | 0.392 s | 5.6 % | 7.229 s | 17.9 % | 2.854 s | 21.5 % | 45.818 s | 27.9 % |
| `rows`: B's rows up and the gather | 0.115 s | 1.6 % | 3.383 s | 8.4 % | 0.811 s | 6.1 % | 9.377 s | 5.7 % |
| `gemv`: u | 0.016 s | 0.2 % | 0.124 s | 0.3 % | 0.025 s | 0.2 % | 0.237 s | 0.1 % |
| `gemms`: X and A | 0.062 s | 0.9 % | 1.192 s | 3.0 % | 1.888 s | 14.2 % | 35.021 s | 21.4 % |
| `download`: A into the host's pairs | 0.198 s | 2.8 % | 2.522 s | 6.3 % | 0.128 s | 1.0 % | 1.179 s | 0.7 % |
| **`fit`** | 0.240 s | 3.4 % | 2.438 s | 6.0 % | 2.543 s | 19.1 % | 34.768 s | 21.2 % |
| `d`: u up and its trsm | 0.003 s | 0.0 % | 0.005 s | 0.0 % | 0.003 s | 0.0 % | 0.007 s | 0.0 % |
| `upload`, a column chunk | 0.071 s | 1.0 % | 0.524 s | 1.3 % | 0.094 s | 0.7 % | 0.759 s | 0.5 % |
| `trsm` | 0.059 s | 0.8 % | 0.808 s | 2.0 % | 0.848 s | 6.4 % | 12.107 s | 7.4 % |
| `product`: into Wᴷ | 0.035 s | 0.5 % | 0.527 s | 1.3 % | 1.494 s | 11.2 % | 21.119 s | 12.9 % |
| `download` | 0.071 s | 1.0 % | 0.573 s | 1.4 % | 0.104 s | 0.8 % | 0.776 s | 0.5 % |
| **`pass two`** | 6.323 s | 90.6 % | 30.551 s | 75.8 % | 7.879 s | 59.3 % | 83.313 s | 50.8 % |
| `rows`: c's rows up | 0.172 s | 2.5 % | 2.814 s | 7.0 % | 0.124 s | 0.9 % | 1.159 s | 0.7 % |
| `gamma`: the gemms that form Γ | 0.117 s | 1.7 % | 3.545 s | 8.8 % | 2.091 s | 15.7 % | 58.403 s | 35.6 % |
| `launches`: the cells and `ssgeri3` | 6.029 s | 86.4 % | 24.172 s | 60.0 % | 5.657 s | 42.5 % | 23.720 s | 14.5 % |
| of which `cells`, the host's write | 4.031 s | 57.8 % | 16.072 s | 39.9 % | 2.519 s | 18.9 % | 9.828 s | 6.0 % |
| of which the rest: uploads, kernel, waits | 1.998 s | 28.6 % | 8.100 s | 20.1 % | 3.137 s | 23.6 % | 13.892 s | 8.5 % |
| outside the three | 0.023 s | 0.3 % | 0.082 s | 0.2 % | 0.021 s | 0.2 % | 0.067 s | 0.0 % |

The syncs cost little here: gly10 unmeasured took 6.54 s, pass two 5.90 s
of it and `cells` 4.03 s again.

**The host bounds the pass on this card.** `cells` is the host writing
ten fields a sub-cell, every kept shell pair against every aux shell of
the batch, on the GPU's one thread: the same cells whatever the width,
cut into more sub-cells the more launches they are spread over ("The
batch's width"), and written again by every pass. With it, the host's copies between its
`n_aux × n_occ²` store and a batch's staging are most of pass one's
`download` and pass two's `rows` (2.3 s and 2.5 s at gly20, their time
less their waits). At gly20 that is about 21 s of the 40.3 s.

Under `nsys` (gly10 again, `sync_stages` off, one trace; pass two taken
as the first `ssgeri3` kernel's start to the last one's end, 5.93 s):
1356 `ssgeri3` launches of 0.11 to 4.95 ms each, median 1.07 ms, a
tenth under 0.50 ms and a tenth over 2.81 ms, 1.94 s together, which is
94.8 % of the GPU's kernel time in the pass; the gemms that form Γ are
0.09 s. The GPU ran a kernel for 34.5 % of the pass and waited for the
host's cells for the rest; its 1414 copies moved 4.41 GB in 0.24 s. So
`launches` less `cells` is the kernel, 1.94 s of its 2.0 s, and a launch
costs the host next to nothing beside its cells.

**The device bounds the pass on the RTX 3080.** Its FP64 is a small
fraction of the A100's, so the gemms and the kernel grow and the host's
work does not: at gly20 pass one's `gemms`, the fit's `trsm` and
`product` and pass two's `gamma` are 77.2 % of `df_gradient` (each of the
four about `naux nao² nocc` or `naux² nocc²` multiply-adds), and
`cells` is 6.0 %. Under `nsys` (gly10 at the landed width of "The
batch's width", 173 rows, `sync_stages` off, one trace; pass two taken as
above, 6.05 s): 510 `ssgeri3` launches of 0.55 to 19.56 ms each, median
5.92 ms, a tenth under 2.06 ms and a tenth over 14.98 ms, 3.84 s
together, which is 67.1 % of the GPU's kernel time in the pass; the
DGEMMs that form Γ are the rest, 1.88 s. The GPU ran a kernel for 94.5 %
of the pass, so the host's cells, 1.41 s of the synced run's pass two,
are written while the kernels before them run; its 530 copies moved
2.61 GB in 0.19 s.

What each follow-on can remove at most, read off the table as shares of
`df_gradient`:

| Lever | gly10, A100 | gly20, A100 | gly10, 3080 | gly20, 3080 | Read from |
|---|---|---|---|---|---|
| A wider batch (#2581) | 38.4 % | 53.8 % | 61.7 % | 72.7 % | `launches` less `cells`, with all of pass one and of pass two's `rows` and `gamma`: every row a batch's count can move. The bound counts the kernel's own work and the gemms' flops, which a width leaves unless fuller launches run the kernel faster: at gly10 the kernel is 27.8 % of the 38.4 %; `cells` and the fit are not in it. On the 3080 most of it is the gemms' flops: what the width took there is in "The batch's width", 10.8 % and 16.0 % |
| The fit over packed pairs (#2582) | 1.7 % | 3.0 % | 9.5 % | 10.6 % | half the `fit` but `d`; the product under emulation alone at most `product`, 0.5 % and 1.3 % on the A100, 11.2 % and 12.9 % on the 3080 |
| Cells screened by Γ (#2584) | 86.4 % | 60.0 % | 42.5 % | 14.5 % | `launches`, where a screened cell is neither written nor launched; 28.6 % and 20.1 % if the host still writes it, 23.6 % and 8.5 % on the 3080 |
| No pass one, from the MO store (#2583) | 5.6 % | 17.9 % | 21.5 % | 27.9 % | `pass one` |
| The cells off the critical path (#2606) | 57.8 % | 39.9 % | 18.9 % | 6.0 % | `cells`, which a synced run serializes with the kernel; what the cheaper write took is in "The cells' write". On the 3080 the unsynced trace has the GPU busy 94.5 % of pass two, so what a write off the critical path takes there is at most the GPU's idle in the pass, 0.33 s or 2.9 % of gly10's `df_gradient` at the landed width |

At the landed width ("The batch's width", after) the same reading on
the 3080 gives the fit over packed pairs 10.7 % and 12.6 %, cells
screened by Γ 36.3 % and 14.3 %, no pass one 24.1 % and 33.3 %, and
`cells` 11.9 % and 5.4 %.

**From the MO store, measured** (#2583). gly5 in cc-pVDZ / cc-pVDZ-JKFIT
(379 AOs, 1861 aux functions, 80 occupied orbitals), `[scf]` with `[hessian]` on the RTX 3080 (CUDA), the release binary, one run each, on
2026-12-05; `[eri]` at its defaults, `[scf]` loosened as above (stopped
after 3 iterations) and `[scf.response] tolerance = 1e-2`, which `df_gradient`
does not read; not held to a bar. With the store built (`[scf.response]
mo_store_product = true`) `df_gradient`'s `run` took 1.16 s, `fit` 0.09 s
and `pass two` 1.06 s, and its `timing.json` holds no `pass one`; with
the key false, the store not built and pass one run as before, 1.38 s:
`pass one` 0.19 s (every row of B resident, so its `download` of A is
most of it), `fit` 0.08 s and `pass two` 1.11 s. The fit's `upload` rose
from 4.0 to 8.6 ms, its columns gathered from the store's rows. The two
gradients' largest components agree to 3.5e-14. The dry plans' bytes are
`df_gradient`'s alike, 117.29 MiB of heap and the same scratch on the
device and pinned; the plan with the store holds `mo_store`'s 1.12 GiB
more heap, 1.78 GiB against 0.67 GiB, which the Hessian charges for its
products whether or not the gradient reads it.

### The batch's width

**Why the pass's batches stopped at the J/K pass's width.** The J/K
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

**Measured.** gly10 and gly20 as in "What the landed pass measures"
(`sync_stages = true`, the release binary, `devices = [0]`, 12 host
compute threads, `[eri]` at its defaults and `[scf]` loosened), on one
A100-PCIE-40GB, one run each, on 2026-12-05: one binary, its batches
held to the J/K width (before) and at their own (after). Not held to a
bar. The two gradients agree within 3.2e-12 hartree/bohr at gly10 and
4.6e-12 at gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | A100-PCIE-40GB | A100-PCIE-40GB | A100-PCIE-40GB | A100-PCIE-40GB |
| Rows of B resident | 3606 of 3606 | 3606 of 3606 | 4100 of 7096 | 4100 of 7096 |
| Width, pass one / pass two | 62 / 62 | 173 / 173 | 16 / 16 | 16 / 47 |
| Batches, pass one / pass two | 59 / 60 | 21 / 22 | 444 / 489 | 444 / 153 |
| `ssgeri3` launches | 1356 | 510 | 5016 | 3293 |
| **`df_gradient`** | 6.877 s | 4.211 s | 38.001 s | 29.506 s |
| **`pass one`** | 0.313 s | 0.279 s | 5.991 s | 6.097 s |
| `rows` | 0.064 s | 0.073 s | 2.922 s | 2.973 s |
| `gemv` | 0.016 s | 0.013 s | 0.122 s | 0.124 s |
| `gemms` | 0.062 s | 0.054 s | 1.190 s | 1.190 s |
| `download` | 0.170 s | 0.136 s | 1.748 s | 1.802 s |
| **`fit`** | 0.235 s | 0.234 s | 2.395 s | 2.493 s |
| **`pass two`** | 6.306 s | 3.675 s | 29.530 s | 20.834 s |
| `rows` | 0.157 s | 0.134 s | 2.052 s | 1.194 s |
| `gamma` | 0.116 s | 0.101 s | 3.532 s | 1.466 s |
| `launches` | 6.029 s | 3.436 s | 23.926 s | 18.157 s |
| of which `cells` | 4.054 s | 2.302 s | 15.857 s | 12.242 s |
| of which the rest | 1.975 s | 1.134 s | 8.069 s | 5.915 s |

- **Pass two is faster at its own width, and the width lands**: 41.7 %
  less at gly10 and 29.4 % at gly20, which is 38.8 % and 22.4 % of
  `df_gradient`.
- **Pass one over a resident share is faster at it too**, 0.313 s to
  0.279 s at gly10, and the width lands there; at gly20 pass one streams
  2996 rows, keeps the J/K width and is unchanged, as the fit is.
- **`cells` goes with the launches, not with the cells alone.** A
  launch's cells are cut toward the kernel's cell target whatever its
  work ([`gpu_layer.md`](gpu_layer.md), "Deep contractions"), so the
  same cells over fewer launches are fewer sub-cells for the host to
  write and for the kernel to run: both parts of `launches` fell, read
  from the split's rule and the two rows, not counted. That is why
  gly10 lost a little more than "What the landed pass measures" bounded
  a wider batch at, 38.4 %, which left `cells` out.
- **What is left on the A100 is still the host's**: `cells` is 54.7 % of
  `df_gradient` at gly10 and 41.5 % at gly20 after it.

The same pair of binaries on the RTX 3080 (sm_86, 10 GB), 4 host compute
threads and otherwise as above, one run each, on 2026-12-05; not held to
a bar. gly10 was timed first (34 s and 35 s of wall clock a run), gly20
after (494 s and 515 s); gly20 fits the card, its B on the host. The two
gradients agree within 4.3e-12 hartree/bohr at gly10 and 5.4e-12 at
gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Rows of B resident | 1600 of 3606 | 1600 of 3606 | 221 of 7096 | 222 of 7096 |
| Width, pass one / pass two | 62 / 62 | 62 / 173 | 16 / 16 | 16 / 47 |
| Batches, pass one / pass two | 59 / 60 | 59 / 22 | 444 / 489 | 444 / 153 |
| `ssgeri3` launches | 1356 | 510 | 5016 | 3293 |
| **`df_gradient`** | 13.296 s | 11.864 s | 163.966 s | 137.931 s |
| **`pass one`** | 2.854 s | 2.857 s | 45.818 s | 45.903 s |
| `rows` | 0.811 s | 0.809 s | 9.377 s | 9.384 s |
| `gemv` | 0.025 s | 0.025 s | 0.237 s | 0.237 s |
| `gemms` | 1.888 s | 1.894 s | 35.021 s | 35.092 s |
| `download` | 0.128 s | 0.127 s | 1.179 s | 1.182 s |
| **`fit`** | 2.543 s | 2.542 s | 34.768 s | 34.805 s |
| **`pass two`** | 7.879 s | 6.447 s | 83.313 s | 57.142 s |
| `rows` | 0.124 s | 0.121 s | 1.159 s | 1.038 s |
| `gamma` | 2.091 s | 2.012 s | 58.403 s | 36.298 s |
| `launches` | 5.657 s | 4.306 s | 23.720 s | 19.775 s |
| of which `cells` | 2.519 s | 1.409 s | 9.828 s | 7.479 s |
| of which the rest | 3.137 s | 2.898 s | 13.892 s | 12.296 s |

- **Pass two is faster at its own width on the 3080 too**: 18.2 % less
  at gly10 and 31.4 % at gly20, 10.8 % and 16.0 % of `df_gradient`.
  Here the most of it is `gamma` at gly20, 22.1 s: the gemms that form Γ
  over 16 rows a batch run well under the card's FP64, and over 47 nearer
  it.
- **Pass one over a resident share is not reached on the 3080**: under
  the default device cap neither molecule's share is resident, so pass
  one streams, keeps the J/K width and is unchanged at both sizes, as the
  fit is.
- **So the width is the same rule on both cards**: a batch that streams
  no row of B takes the widest the buffer holds, and its scope was faster
  wherever it ran, on the A100 bound by the host and on the 3080 by the
  device. The width is no tuned constant but a bound from the sizes and
  the buffer, so nothing is chosen per card.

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
(K's products in a J/K pass among them) and so reaches the fit's with no
key of its own; it stays off by default and is CUDA's alone. The int8
fp64 GEMM of `experimental/ozaki2_int8` is not brought in: on the 3080
it measured 2.6 to 3.7× faster than cuBLAS's 53-bit emulation at the K
pass's shapes, and 10 to 20× faster than the pass's `Dsyrk`.

**Measured.** gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT on the RTX
3080 (sm_86, 10 GB), `[scf]` with `[gradient]` with `sync_stages =
true`, the release binary on `devices = [0]` and 4 host compute
threads, `[eri]` at its defaults and `[scf]` loosened as in the
across-cards table (gly10 stopped after 3 iterations, gly20 after 4),
one run each, on 2026-12-05; not held to a bar. Before is the 3080's
"after" columns of "The batch's width", whose fit is the code this
replaced; after is the packed fit, native and with
`fp64_emulation_bits = 53`. The emulated run's gradient is within
7.7e-13 hartree/bohr of the native one's at gly10 and 1.8e-12 at gly20,
its SCF's syrks emulated too.

| | gly10, before | gly10, after | gly10, emulated | gly20, before | gly20, after | gly20, emulated |
|---|---|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Column chunks of the fit | 6 | 4 | 4 | 40 | 21 | 21 |
| **`df_gradient`** | 11.864 s | 11.231 s | 10.275 s | 137.931 s | 116.387 s | 112.783 s |
| `pass one` | 2.857 s | 3.126 s | 2.936 s | 45.903 s | 46.090 s | 46.062 s |
| **`fit`** | 2.542 s | 1.072 s | 0.680 s | 34.805 s | 12.979 s | 8.575 s |
| `d` | 0.003 s | 0.005 s | 0.005 s | 0.007 s | 0.007 s | 0.007 s |
| `upload`, a column chunk | 0.094 s | 0.065 s | 0.053 s | 0.759 s | 0.400 s | 0.399 s |
| `trsm` | 0.848 s | 0.456 s | 0.456 s | 12.107 s | 6.320 s | 6.547 s |
| `product`: into Wᴷ | 1.494 s | 0.460 s | 0.096 s | 21.119 s | 5.687 s | 1.071 s |
| `download` | 0.104 s | 0.086 s | 0.069 s | 0.776 s | 0.564 s | 0.551 s |
| `pass two` | 6.447 s | 7.011 s | 6.641 s | 57.142 s | 57.246 s | 58.074 s |

The before columns' fit stages are those of "What the landed pass
measures" on the same card, the same fit at the J/K width (2.543 s and
34.768 s together).

- **The fit is 2.4× and 2.7× faster**: 2.542 s to 1.072 s at gly10 and
  34.805 s to 12.979 s at gly20, 12.4 % and 15.8 % of before's
  `df_gradient`. The trsm halves with the columns (1.9×), and the
  product, half the columns by a syrk that forms one triangle, falls
  3.2× and 3.7× against the 4× of its multiply-adds. The chunks fall
  with the columns, 6 to 4 and 40 to 21, a factor's diagonal pairs a
  chunk of their own.
- **Emulated, the product falls 4.8× and 5.3× again**, to 0.096 s and
  1.071 s, and the fit to 0.680 s and 8.575 s, a further 3.3 % and
  3.2 % of before's `df_gradient`; the trsm is unchanged, which no
  emulation reaches. It stays off by default, as the switch is: its
  accuracy at 53 bits is held by `fb-core-gpu`'s
  `fp64_emulation_reaches_an_f64_syrk_alone` and, for the fit's product,
  on water by `integrals/gpu/tests/device/df_gradient_device.rs`'s
  `the_packed_fit_is_the_sum_over_every_column`, not by a bar at these
  sizes, and HIP has none.
- **The passes do not move**: pass one and pass two are the code they
  were, within a run's spread of the before columns (the 0.27 s of
  gly10's pass one is that, one run each).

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
("What the landed pass measures"), and a write a few times cheaper is
most of what taking it off the path would buy, with no kernel and no
buffer of every launch's cells.

**Measured.** gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT on the RTX
3080 (sm_86, 10 GB), `[scf]` with `[gradient]` with `sync_stages =
true`, the release binary on `devices = [0]` and 4 host compute
threads, `[eri]` at its defaults and `[scf]` loosened as in the
across-cards table (gly10 stopped after 3 iterations, gly20 after 4),
one run each, on 2026-12-05; not held to a bar. Before is main with
"The fit over packed pairs" and #2583 in it, after the same with the
write above, each its own binary, gly10 timed first. The two gradients
agree within 1.5e-12 hartree/bohr at gly10 and 1.75e-12 at gly20.

| | gly10, before | gly10, after | gly20, before | gly20, after |
|---|---|---|---|---|
| Card | RTX 3080 | RTX 3080 | RTX 3080 | RTX 3080 |
| Rows of B resident | 1585 of 3606 | 1591 of 3606 | 227 of 7096 | 226 of 7096 |
| Batches, pass two / `ssgeri3` launches | 22 / 510 | 22 / 510 | 153 / 3293 | 153 / 3293 |
| **`df_gradient`** | 11.515 s | 10.389 s | 119.155 s | 114.379 s |
| `pass one` | 3.182 s | 3.119 s | 46.959 s | 47.207 s |
| `fit` | 1.097 s | 1.068 s | 13.230 s | 13.150 s |
| **`pass two`** | 7.209 s | 6.175 s | 58.896 s | 53.946 s |
| `rows` | 0.171 s | 0.169 s | 1.081 s | 1.141 s |
| `gamma` | 2.225 s | 1.968 s | 37.444 s | 34.910 s |
| `launches` | 4.805 s | 4.030 s | 20.339 s | 17.863 s |
| of which `cells` | 1.840 s | 0.412 s | 7.872 s | 2.345 s |
| of which the rest | 2.965 s | 3.618 s | 12.467 s | 15.518 s |

- **The write is 4.5× and 3.4× cheaper**: `cells` 1.840 s to 0.412 s at
  gly10 and 7.872 s to 2.345 s at gly20, over the same 510 and 3293
  launches.
- **Pass two is faster, and the write lands**: 14.3 % less at gly10 and
  8.4 % at gly20, 9.0 % and 4.2 % of before's `df_gradient`. On this
  card the kernels run behind the host's write, so `launches` falls by
  about half of what `cells` does (0.78 s of 1.43 s, 2.48 s of 5.53 s):
  the rest of the write was already hidden, and the GPU now waits
  instead on the kernel. `gamma`'s drop is a run's spread, the same
  gemms; `one_electron_gradient` shares the host beside the pass.
- **On the A100 it is more, by analysis**: there `cells` was
  2.302 s of gly10's 3.675 s pass two at its own width and 12.242 s of
  gly20's 20.834 s ("The batch's width"), and at the J/K width the GPU
  waited on the host for two thirds of the pass; at 3.4 to 4.5× cheaper,
  with the write as much on the path as it was, pass two would fall by
  about 1.8 s and 8.6 s, the write from over half of it to under a
  third. Not measured on that card here.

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

The count was made from one run's Γ, downloaded batch by batch for it
and not kept: gly10 and gly20 in cc-pVDZ / cc-pVDZ-JKFIT as in "The fit
over packed pairs" (the release binary on the RTX 3080, 4 host compute
threads, `[eri]` at its defaults, `[scf]` loosened, gly10 stopped after 3
iterations and gly20 after 4), one run each, on 2026-12-05. At gly10 each class's dropped share of its
cells' work (bra records times aux records, as `split.rs` cuts them) is
weighted by that class's `ssgeri3` time in the trace of "What the landed
pass measures" at the landed width, 3.83 s over 24 classes; pass two is
the same code. At gly20, which has no trace at that width, the work
alone weighs them.

The share of `ssgeri3`'s time in the cells each estimate puts under a
threshold:

| Threshold | gly10, exact | gly10, host bounds | gly20, exact | gly20, host bounds |
|---|---|---|---|---|
| 1e-14 | 11.6 % | 1.7 % | 13.3 % | 0.8 % |
| 1e-13 | 15.9 % | 4.3 % | 18.4 % | 3.2 % |
| **1e-12**, the default | **20.9 %** | **8.3 %** | **23.5 %** | **7.4 %** |
| 1e-11 | 26.1 % | 12.4 % | 28.9 % | 12.2 % |
| 1e-10 | 31.2 % | 17.7 % | 34.9 % | 17.5 % |

gly10 has 29.4 million cells (23078 kept pairs, 3606 aux rows) and gly20
120.6 million (48203, 7096).

At the default 1e-12 the exact estimate would drop 20.9 % of gly10's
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

## The gradient's landing

What the workspace builds, piece by piece, and where.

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
the prototype), and V's stored operator part would cost more than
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
the ERI buffer and its pinned staging, as a J/K pass's are, so their width
comes from `eri`'s budget: the widest batch the buffer holds, a batch
that streams rows of B never past the J/K pass's width and one that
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
carved by its first call past the bytes the caller names, `(0, 0)` or
another call's scratch at the start of the step's regions, and reused by
every later one ([`memory.md`](memory.md), "Step scratch"): one step
declares `three_center_scratch(…, fit_scratch(dims, (0, 0)))`, the fit's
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
  the other GPUs' columns by the pass itself when no J/K pass has since
  the build, and only the rest
  stream, so a run whose every row is resident, B's host copy given back,
  runs too; a batch's rows are gathered into its squares from both, the
  batches cut as when every row streams.
- **Across every GPU**: pass one over each GPU's share of
  B's rows, the J/K pass's, so each reads its own resident rows where they
  lie and streams the rest, u's rows summed on the host and solved on
  every GPU against its own L; the fit's packed occupied pairs
  shared out alike; pass two's aux batches in equal runs over the GPUs,
  each reading only c, d and the factors; D and the factors cross from
  gpu0 as a J/K pass's densities do ([`memory.md`](memory.md), "Batched
  only"). The accumulators and Wᴷ come down from every GPU and are summed
  on the host in GPU order, not reduced onto gpu0 as the J/K pass's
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

### Where the code goes

| Piece | Where |
|---|---|
| `Σ M dS/dR`, `Σ M dT/dR`, `Σ M dV/dR`, `Σ M d(P\|Q)/dR`, each from a spherical M, on the crate's pool | `fb-integrals-host`, a module each (`integrals/host/src/`) |
| The `ssgeri3<la, lb, lP>` units, `la <= lb <= 3`, `lP <= 6`, 70 classes in the low-stack forms `tools/emit/lowstack.py` picks, emitted by `tools/emit/df_gradient_kernels.py` and committed | `integrals/kernels/`, built into the kernel library for CUDA and HIP |
| One C entry point launching a class over its cells, its declaration, and the safe binding with the lengths the call trusts as `#[requires]`; the bra records are `mmd_records`' | `integrals/kernels/` and `fb-integrals-sys` (its device cases in `fb-integrals`' `tests/device/three_center_gradient.rs`) |
| The gradient pass | `fb-integrals`, `integrals/gpu/src/df_eri/gradient.rs`; its device cases `integrals/gpu/tests/device/df_gradient_device.rs`, and its two runs through the steps `steps/tests/device/df_gradient_device.rs` |
| The three steps, the config, the products, the example | `fb-steps` (`steps/src/steps/one_electron_gradient.rs` and `gradient/`, `bus.rs`), `examples/gradient.toml`; its device cases `steps/tests/device/one_electron_gradient_device.rs` and `gradient_device.rs` |

The multipole gradient of `experimental/one_electron_gradients`,
`moments_gradient`, is ported to `fb-integrals-host` as
`r_moment_gradient::moment_gradient`, the moments' nuclear derivative at
any order from the dipole to the octupole contracted with a matrix; at
order 1 it is the IR intensities' explicit part
([`hessian.md`](hessian.md), "Intensities"). That crate stays, for its
measurements. The prototype is deleted: its checks are the workspace's
device cases above, and the one row of its measurements still read is
in "What the gradient measures".
