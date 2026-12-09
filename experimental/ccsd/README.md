# `ccsd/`

The closed-shell CCSD energy over density-fitted integrals, on one GPU,
started from the MP2 amplitudes, and its analytic nuclear gradient and
Hessian. A prototype for a small single-reference molecule: water in
cc-pVDZ over cc-pVDZ-JKFIT is its case, and a skewed water with no
symmetry the derivatives' second.

**This directory is allowed to break.** Nothing outside `experimental/`
owes it anything: a later change to the workspace (milestone 61 or any
other), to the `free-breakfast` binary's config or files, or to WarpWraps
need not keep it building or running, and no PR has to touch it to stay
green. Fix it when you next want it, or delete it.

**The energy and the gradient now live in the workspace.** `fb-cc`
(`cc/gpu`) and the `ccsd` to `ccsd_gradient` steps run them blocked,
over the dressed three-index integrals, on every GPU of a run, frozen
core included (`docs/ccsd.md`, `docs/ccsd_gradient.md`); use `[ccsd]`
and `[ccsd]` with `[gradient]` under `free-breakfast` for either. This
directory stays for the Hessian (4. below), which nothing in the
workspace has yet.

## What it does

1. `free-breakfast water.toml` runs the DF-RHF and writes the MO store,
   the fitted integrals in the SCF's orbitals by block, `(ij|Q)`, `(ai|Q)`
   and `(ab|Q)` (`docs/memory.md`, "The MO store"), beside `scf.json`,
   `orbital_energies.npy`, `orbitals.npy`, the DF-RHF gradient's
   `gradient.npy` and its Hessian's `hessian.npy` (`calculation =
   "hessian"`, its CPHF at 1e-10). The energy reads nothing else of the
   workspace; the gradient and the Hessian also link its integrals (3.
   below).
2. `ccsd RUN_DIR` reads those files, builds the seven integral blocks
   `(pq|rs) = Σ_Q B_Q,pq B_Q,rs` on the GPU by one dgemm each, and
   iterates:
   - **Start**: `t1 = 0`, `t2_ijab = (ia|jb) / D_ijab`, the MP2
     amplitudes; their energy, printed, is the DF-MP2 correlation energy.
   - **Update**: the spin-adapted RCCSD equations of PySCF's
     `cc/rccsd.py` and `cc/rintermediates.py` (Hirata et al., J. Chem.
     Phys. 120, 2581 (2004)), at a canonical Fock matrix, so every `f_ov`
     term is dropped and the Fock diagonals cancel against the
     denominators. Each term is one `einsum` on the device
     (`src/gpu.rs`): the operands laid out by `ccsd.cu`'s permute kernel,
     one dgemm, and the result added into its target in the target's
     order. The Jacobi division by the denominators is `ccsd.cu` too.
   - **DIIS** over `[t1, t2]`, 8 vectors, the error the update; its dot
     products and solve are on the host, with the amplitudes copied down
     and up once an iteration. Fine at this size, the first thing to move
     to the device for a larger one.
   - **Stop** at `|ΔE| < 1e-10` and `|Δt| < 1e-8`.
3. `ccsd RUN_DIR --gradient XYZ` goes on to the analytic gradient, every
   tensor step on the GPU by the same einsum:
   - **Λ** (`src/lambda.rs`): a port of PySCF's `cc/ccsd_lambda.py`
     (`make_intermediates`, `update_lambda`) at the canonical Fock
     matrix, from `λ = t`, Jacobi with DIIS, until `|Δλ| < 1e-9`.
   - **The densities** (`src/rdm.rs`): a port of PySCF's
     `cc/ccsd_rdm.py`, D (`n_mo²`) and Γ (`n_mo⁴`) whole over every
     orbital, the reference's part in them, symmetrized, so that
     `E = Σ h D + ½ Σ (pq|rs) Γ + E_nuc`.
   - **The orbital response** (`src/response.rs`), in the MO basis over
     the run's own fitted integrals: h from ε, the three-index density
     `Γ3_Q,pq = Σ_rs Γ_pqrs B_Q,rs`, the generalized Fock matrix F̃, the
     Z-vector against the RHF orbital Hessian (conjugate gradients, the
     product on the GPU, to a residual of 1e-10), and from z̄ the relaxed
     density, the relaxed Γ3 and the energy-weighted W. The module's
     header has the equations.
   - **The derivative integrals** (`src/derivatives.rs`), the one part
     that links the workspace (`fb-integrals`, `fb-integrals-host`,
     `fb-core-gpu`, `fb-io`, `fb-basis`): the one-electron terms at
     `C D_rel Cᵀ` and `C W Cᵀ` on the host; the three-center term and
     the metric's through `EriManager::fit` and `EriManager::three_center`
     (`docs/mp2_gradient.md`, "The store") over a store of `n_mo × n_mo`
     with both factors C, in a plan of two steps as the device tests
     build one; and the nuclear repulsion's.

   The SCF's own densities go through the same derivative path beside the
   CCSD ones, and their gradient is held to the run's `gradient.npy`.
   The result is printed and written to `RUN_DIR/ccsd_gradient.json`.
4. `ccsd RUN_DIR --gradient XYZ --hessian` goes on to the analytic
   Hessian (`src/hessian.rs`, whose header has the equations): the 2n+1
   form of the gradient's Lagrangian, `docs/mp2_hessian.md`'s for the
   DF-MP2 Hessian with CCSD's Λ in place of the Hylleraas functional. Λ,
   z̄ and W stay at zeroth order; the first-order responses are the RHF
   orbitals' U^x and the amplitudes' t^x, one per nuclear coordinate:
   - **U^x**: the CPHF against the same RHF orbital Hessian as the
     Z-vector, to a residual of 1e-10, its right-hand side from the
     fixed-orbital `h^[x]`, `S^[x]` and the fitted `B^[x]`;
     `U_oo′ = −½ S^[x]_oo′`, `U_vv′ = −½ S^[x]_vv′`.
   - **t^x**: the first-order amplitude equations in the rotated orbitals,
     `(∂N/∂t − D) t^x = −R(t0; I^x)`, the residual at the first-order
     integrals `(pq|rs)^x = B̃^x·B + B·B̃^x` and the first-order Fock
     matrix's occupied and virtual blocks (not diagonal); Jacobi with
     DIIS to `|Δt^x| < 1e-10`.
   - **The amplitudes' derivatives are exact.** The numerator N, the
     densities and the Lagrangian are polynomials in t, so their
     directional derivatives (the Jacobian's products, D^(x), Γ^(x), and
     `t^x·L_tt·t^y` by polarization) are taken by a central stencil of ±4
     steps, exact for their degree: no step error, only rounding. The ±3
     stencil beside it checks the degree (2e-13 apart).
   - **The pairs**: every term is a contraction of these with the zeroth
     order on the GPU (the fit's cross term `r^x·(Γ·r^y)`, the orbitals'
     second-order rotations of h, S and `(pq|rs)`, and the amplitudes'
     terms), beside the explicit part, each integral's second
     derivative at the relaxed densities: the one-electron, overlap,
     metric and nuclear ones on the host and `EriManager::hessian`'s
     explicit pass over the gradient's fitted store.
   - **The derivative integrals** for it come from the gradient's plan,
     which then also runs `EriManager::transform_derivative` over every
     atom at both factors C for `B^[x]`, and the explicit pass;
     `fb-integrals-host`'s one-electron derivative matrices and
     `metric_derivative_into` give `h^[x]`, `S^[x]` and the metric's
     `M^x`.

   The SCF's densities go through every part but the amplitudes' beside
   the CCSD ones, and their Hessian is held to the run's `hessian.npy`.
   With `--hessian` the amplitudes converge to `|Δt| < 1e-10` and Λ to
   1e-11 (`--tight` does the same for a gradient alone). The result,
   symmetrized, and its five parts are written to
   `RUN_DIR/ccsd_hessian.json`.

Every orbital is correlated (no frozen core). Memory is the whole of
each block, `vvvv` the largest at `n_vir⁴` doubles, with no batching: a
few hundred virtuals at most. The gradient holds Γ whole, `n_mo⁴`
doubles, a few of them at once, which caps it lower: about 150 orbitals
on a 10 GB card. The Hessian holds `n_aux n_mo²` per coordinate several
times over (B^[x], r^x, ρ^x, B̃^x, Γ3^(x) and three products a set) and
`n_mo⁴` per density stencil step, and its cost is about `3 n_atom` times
a gradient's amplitudes plus `(3 n_atom)²` polarized curvatures of 8
density builds each: water's size.

## Running it

From the repository root, the CMake project and the binary first:

```bash
cmake --preset cuda && cmake --build build-cuda
cargo build --locked --release -p fb-steps --bin free-breakfast
experimental/ccsd/run.sh
```

`run.sh` runs each case, `water` and `water_skew` (`CASES=` to pick):
`free-breakfast` into `.run/<case>`, then `reference/ccsd_reference.py
--gradient` (PySCF; `PYTHON=` one that has it, the container's `python3`
does; about a minute a case, for its finite differences), then
`reference/hessian_reference.py` (the standard library alone; 36 runs of
`free-breakfast` and `ccsd --gradient --tight`, about two minutes a
case), then `ccsd --gradient --hessian` with `--check` against what the
references wrote; about seven minutes in all. `FB_RUST_BUILD_DIR` points `build.rs` at another CMake
build than `build-cuda`; `FB_BINARY` at another `free-breakfast`. The
crate's `Cargo.lock` is its own and ignored: copying the workspace's in
before the first build pins the workspace crates' dependencies as the
workspace has them.

## The check

`reference/ccsd_reference.py` gives three references:

- **The same integrals**: PySCF's RCCSD solver handed the integrals
  rebuilt from the run's MO store and `diag(ε)`, converged to 1e-11. The
  same problem by another code, so the bar is the two stopping points':
  `ccsd --check` holds the MP2 and CCSD correlation energies to 1e-9.
- **End to end**: PySCF's own DF-RHF and DF-CCSD of the molecule from its
  built-in basis sets, printed for the reader. Not held to a bar.
- **The gradient**, with `--gradient`: Richardson's central difference of
  that end-to-end energy, steps of 1e-3 and 2e-3 bohr, the SCF at 1e-13
  and CCSD at 1e-12. `ccsd --check` holds the analytic gradient to it at
  1e-7 hartree/bohr, the DF-MP2 gradient's bar (`docs/mp2_gradient.md`,
  "The bars"): the difference's truncation is under 1e-10 and its noise,
  each energy's convergence over the step, about 1e-8. PySCF's own
  `grad.ccsd` is no reference: it contracts the exact four-center
  integrals' derivatives, not the fitted ones, and on water is 3.2e-5
  off.

`reference/hessian_reference.py` gives the Hessian's: Richardson's
central difference of this crate's own analytic gradient, held above to
PySCF's energies, over steps of 1e-3 and 2e-3 bohr, each gradient at a
displaced geometry from its own `free-breakfast` run (the SCF's
commutator at 1e-11) and `ccsd --gradient --tight` (amplitudes 1e-10, Λ
1e-11). `ccsd --check` holds the analytic Hessian to it at 1e-7
hartree/bohr², the DF-MP2 Hessian's bar (`docs/mp2_hessian.md`, "The
bars"): the truncation is O(h⁴), and each gradient's convergence of about
1e-11 over Richardson's 1.5/h is about 1e-8. The difference's own
asymmetry, written beside it, measures its error. It is the reference
because PySCF has no DF-CCSD Hessian, nor gradient.

Beside them, `ccsd` checks itself, and each is printed:

- **The SCF's gradient by the same path**: D_HF, its Γ and its W through
  the response's assembly and the derivative integrals, against the run's
  own `gradient.npy`, to 1e-8: that holds every factor and sign of the
  derivative part.
- **The densities' identity**: `Σ h (D − D_HF) + ½ Σ (pq|rs) (Γ − Γ_HF)`
  against E_corr, and **the invariance**: `F̃ − F̃ᵀ` on the
  occupied-occupied and virtual-virtual blocks, zero only at the right
  Λ. Not held to a bar.
- **The SCF's Hessian by the same path**, with `--hessian`: D_HF, Γ_HF
  and W_HF through every part but the amplitudes' (the explicit part,
  the fit's cross term, the rotations, the CPHF), against the run's own
  `hessian.npy`, to 1e-8: that holds every factor and sign of all but
  the amplitudes' part, which the difference above holds.
- **The Hessian's own conditions**, printed, not held to a bar: the
  first-order Fock matrix's virtual-occupied block (the CPHF's residual),
  Λ's stationarity along each t^x (`∂Φ/∂t · t^x`, zero when the
  densities are the Lagrangian's derivative and Λ is converged), the two
  stencils' difference, and the sum over atoms per axis.

**The equations were checked before the port**, by a dense NumPy script
over PySCF's conventional integrals on a skewed water: PySCF's CCSD
densities, this crate's z̄, D_rel, Γ_rel and W, and the exact derivative
integrals, against PySCF's analytic CCSD gradient, 2.5e-8 hartree/bohr,
about where PySCF's Λ and CPHF stop.

### Measured

On the RTX 3080 (CUDA), release build, one run each:

| Case | o / v / aux | MP2 vs same-integrals | CCSD vs same-integrals | Iterations | Integrals | Iterations' time |
|---|---|---|---|---|---|---|
| water, cc-pVDZ / JKFIT, the `free-breakfast` run | 5 / 19 / 116 | 1.4e-16 | 3.6e-11 | 14 | 0.03 s | 0.07 s |
| CO, the same sets, inputs written by PySCF in the store's layout | 7 / 21 / 140 | 1.7e-16 | 6.1e-11 | 14 | 0.04 s | 0.10 s |

Water's run against PySCF end to end (its own DF-RHF, DF-MP2 and DF-CCSD): the SCF energy within 1.7e-12, the MP2 correlation energy within 8.6e-12 and the CCSD within about 1e-11
(2.1e-12 and 1.1e-11 in two runs: PySCF's own stopping point moves). E(DF-CCSD) =
−76.240148285591 Eh. HIP is unbuilt and unrun.

The gradient, the same card and build, one `run.sh` on 2026-12-08:

| Case | Λ iterations | Energy identity | `F̃ − F̃ᵀ` oo / vv | Z-vector sweeps; residual | SCF gradient vs the run's | Gradient vs the difference | Sum over atoms | Λ to W; derivatives |
|---|---|---|---|---|---|---|---|---|
| water | 12 | 4.6e-12 | 1.3e-12 / 3.0e-12 | 11; 1.1e-11 | 6.9e-14 | 1.5e-10 | 5e-15 | 0.03 s; 0.16 s |
| water, skewed | 12 | 4.0e-12 | 2.2e-12 / 3.6e-12 | 11; 5.2e-11 | 5.9e-14 | 1.2e-10 | 3e-14 | 0.03 s; 0.16 s |

The difference's own noise moves its last digit: water's was 8.0e-11
in an earlier run. Water's gradient (hartree/bohr): O (0, 0,
−0.0120315718), each H (0, ∓0.0023891293, +0.0060157859).

The Hessian, the same card and build, one `run.sh` on 2026-12-08 (the
gradient's rows in that run: 1.4e-10 and 2.2e-10 against the
difference):

| Case | CPHF sweeps; residual | `f^x_ai` | t^x iterations; last update | Stencils apart | `∂Φ/∂t · t^x` | SCF Hessian vs the run's | Hessian vs the difference; its asymmetry | Sum over atoms | Response; pairs |
|---|---|---|---|---|---|---|---|---|---|
| water | 13; 6.4e-11 | 4.0e-11 | 16; 8.9e-11 | 4.1e-13 | 3.8e-14 | 2.5e-11 | 3.6e-10; 4.2e-10 | 8.9e-12 | 3.6 s; 1.1 s |
| water, skewed | 14; 5.3e-11 | 2.8e-11 | 17; 9.9e-11 | 3.9e-13 | 3.3e-14 | 2.4e-11 | 1.6e-10; 1.7e-10 | 2.5e-11 | 3.7 s; 1.1 s |

Hartree/bohr², the largest elements 0.720 and 0.696. The Hessian sits
within the difference's own asymmetry of it, so the difference is what
limits the comparison. The skewed water's parts at their largest: the
explicit 0.38, the fit's cross term 0.14, the amplitudes' 0.39, and the
one- and two-electron rotations 7.5 and 7.7, which cancel to the size of
the rest.
