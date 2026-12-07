# `ccsd/`

The closed-shell CCSD energy over density-fitted integrals, on one GPU,
started from the MP2 amplitudes. A prototype for a small single-reference
molecule: water in cc-pVDZ over cc-pVDZ-JKFIT is its case.

**This directory is allowed to break.** Nothing outside `experimental/`
owes it anything: a later change to the workspace (milestone 61 or any
other), to the `free-breakfast` binary's config or files, or to WarpWraps
need not keep it building or running, and no PR has to touch it to stay
green. Fix it when you next want it, or delete it.

## What it does

1. `free-breakfast water.toml` runs the DF-RHF and writes the MO store,
   the fitted integrals in the SCF's orbitals by block, `(ij|Q)`, `(ai|Q)`
   and `(ab|Q)` (`docs/memory.md`, "The MO store"), beside `scf.json` and
   `orbital_energies.npy`. That run is the only link to the workspace:
   the crate links nothing of it.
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

Every orbital is correlated (no frozen core). Memory is the whole of
each block, `vvvv` the largest at `n_vir⁴` doubles, with no batching: a
few hundred virtuals at most.

## Running it

From the repository root, the CMake project and the binary first:

```bash
cmake --preset cuda && cmake --build build-cuda
cargo build --locked --release -p fb-steps --bin free-breakfast
experimental/ccsd/run.sh
```

`run.sh` runs `free-breakfast` into `.run/water`, then
`reference/ccsd_reference.py` (PySCF; `PYTHON=` one that has it, the
container's `python3` does), then `ccsd` with `--check` against what the
reference wrote. `FB_RUST_BUILD_DIR` points `build.rs` at another CMake
build than `build-cuda`; `FB_BINARY` at another `free-breakfast`.

## The check

`reference/ccsd_reference.py` gives two references:

- **The same integrals**: PySCF's RCCSD solver handed the integrals
  rebuilt from the run's MO store and `diag(ε)`, converged to 1e-11. The
  same problem by another code, so the bar is the two stopping points':
  `ccsd --check` holds the MP2 and CCSD correlation energies to 1e-9.
- **End to end**: PySCF's own DF-RHF and DF-CCSD of the molecule from its
  built-in basis sets, printed for the reader. Not held to a bar.

### Measured

On the RTX 3080 (CUDA), release build, one run each:

| Case | o / v / aux | MP2 vs same-integrals | CCSD vs same-integrals | Iterations | Integrals | Iterations' time |
|---|---|---|---|---|---|---|
| water, cc-pVDZ / JKFIT, the `free-breakfast` run | 5 / 19 / 116 | 1.4e-16 | 3.6e-11 | 14 | 0.03 s | 0.07 s |
| CO, the same sets, inputs written by PySCF in the store's layout | 7 / 21 / 140 | 1.7e-16 | 6.1e-11 | 14 | 0.04 s | 0.10 s |

Water's run against PySCF end to end (its own DF-RHF, DF-MP2 and DF-CCSD): the SCF energy within 1.7e-12, the MP2 correlation energy within 8.6e-12 and the CCSD within about 1e-11
(2.1e-12 and 1.1e-11 in two runs: PySCF's own stopping point moves). E(DF-CCSD) =
−76.240148285591 Eh. HIP is unbuilt and unrun.
