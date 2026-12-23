# dlpno/mp2_gradient — the DLPNO-MP2 correlation gradient, on the host

The analytic nuclear gradient of `../mp2`'s closed-shell DLPNO-MP2
correlation energy (milestone 113), in plain Rust over the tree's
device-free crates. `../README.md`, "The gradient", is the method: what is
differentiated, each adjoint and the hazards.

**Decided.** The gradient is the exact derivative of the **frozen**
energy `E_iterated + ΔE_PNO`: every map, count and rank held at the
reference geometry, `ΔE_DIP` left out. It is the correlation energy's
gradient alone, over the DF-RHF that energy starts from (`fb-host-scf`'s).
Two gates: at zero thresholds, a finite difference of PySCF's canonical
DF-MP2 energy; at the defaults, a finite difference of the frozen energy
itself.

A cargo package of its own outside the workspace
(`fb-dlpno-mp2-gradient`), so neither gate builds it: no GPU, no kernel
library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, this package's and `../mp2`'s; they
need no Python.

## The modules

`src/lib.rs` declares every module of the milestone; each issue fills its
own file, its test and its `notes/<module>.md`. A module is empty until its
issue lands.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `frozen` | the discrete choices captured at the reference, and the frozen energy in an orbital stage and a pair stage | equality with `dlpno_mp2` at the reference; the stages composed are the one call to the bit | #5751 |
| `harness` | the canonical gradient goldens, and the converged SCF goldens at the reference and along seeded directions (`reference/data/README.md`) | the sum rule, `CᵀSC = 1`, each golden's energies against the other's, `--check` | #5752 |
| `residual` | the Hylleraas functional's partial derivatives, the whole virtual Fock block's among them | an exact stencil, seeded | #5753 |
| `pno` | the pair-density chain and the PNO energies; the PNOs' response at a fixed count | central differences, seeded | #5754, #5755 |
| `pao` | the projector's adjoint and the fixed-rank domain's, complete and, for a rotation-invariant energy, with no energy denominator | central differences, seeded | #5756 |
| `local_fit` | the exchange block's adjoint, to the slabs and the packed metric | central differences, seeded | #5757 |
| `transform` | the sparse transformation's adjoint, to the LMO and PAO coefficients and the packed three-index density | exact stencils, seeded | #5758 |
| `boys` | the Foster–Boys gradient, Hessian-vector product and solve | symmetry, differences of the functional, and the solve's residual at converged LMOs | #5759 |
| `fock_gradient` | a density's fitted Fock matrix, and a matrix contracted with its derivative at that density | the goldens' `S C ε Cᵀ S`; central differences over geometries, seeded | #5760 |
| `localize` | the adjoint through the Foster–Boys maximum, `(C_val, dipoles, F_ao) → (C_loc, F_ij)` | central differences at converged LMOs | #5761 |
| `pairs` | the pair stage backwards | central differences of `frozen`'s pair stage, which the PNO response left out fails | #5762 |
| `orbitals` | the orbital stage backwards, and `frozen_adjoint`, the whole reverse pass | differences of the frozen energy in the orbitals and the Fock matrix, and of the orbital stage alone | #5763 |
| `explicit` | the integrals' adjoints contracted with their derivatives, a term per integral | differences of the frozen energy over geometries, C held and C following, and the translation sum rule | #5764 |
| `gradient` | the orbital response (`relax`), and `gradient`, the whole with its term table | the two gates; the response alone over the displaced SCFs | #5765 |
| `src/bin/` | the close-out's tables | run to completion | #5766 |

## Conventions

`../mp2/README.md`, "Conventions", all of them: atomic units, column-major
`&[f64]`, the tree's AO order and normalization, C as core, valence,
virtual, and i, j, k over the valence LMOs alone. Beside them:

- **Adjoints**: `x_bar` in code, `X̄` in prose, has X's own layout, and
  `dE = Σ X̄ dX` over the elements stored. So a full symmetric matrix's
  adjoint is symmetrized, and a packed triangle's holds the sum of both
  orders off the diagonal. An adjoint accumulates into its target.
- **Gradients**: hartree per bohr, `3 A + k` for atom A and axis k.
- **Linear algebra**: `fb_dlpno_mp2::linalg`; `faer` directly only for
  what it does not wrap.

## Dependencies

Fixed by #5749 for the whole milestone: no later module edits
`Cargo.toml`, `Cargo.lock` or `src/lib.rs`. By path, `../mp2`
(`fb-dlpno-mp2`), `experimental/host_scf` (`fb-host-scf`) and the
device-free crates `fb-basis`, `fb-core`, `fb-integrals-host` and `fb-io`;
the rest are `../mp2`'s, at its versions, with `rand` and `rand_xorshift`
for the library too and `proptest` for tests only. `Cargo.lock` is
`../mp2`'s, with the two crates only `host_scf` needs (`rand_chacha`,
`ppv-lite86`) at the versions its lock holds.
