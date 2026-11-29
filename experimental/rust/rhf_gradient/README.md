# rust/rhf_gradient — the DF-RHF nuclear gradient, host and GPU

The analytic nuclear gradient of a closed-shell density-fitted RHF, ported
from the C++ tree's `src/gradient` (`df_rhf`) onto the Rust rebuild, at a
DF-RHF that `fb-steps` converges:

```text
dE/dR = Σ D dT + Σ D dV − Σ W dS + dE_J + dE_x + dV_nn
```

The split follows where each piece is cheap:

- **On the host, on rayon** (`src/host.rs`): the derivatives of S, T, V and
  the metric (P|Q), each contracted with its matrix, and the nuclear
  repulsion's. The metric itself, (P|Q), is `fb-integrals-host`'s.
- **On one GPU** (`src/device.rs`): everything that reads the fit. These
  are the Cholesky factor L of (P|Q) (so (P|Q)⁻¹ is two triangular solves),
  B = L⁻¹ (P|mn) from the ERI step, the fitted density d and the fitted
  occupied pairs c, Γ, and the three-center derivative Σ Γ d(mn|P)/dR
  through FelizJueves's `geri3<la, lb, lP>` kernels.

## How

`src/gradient.rs` copies the converged state out of the `fb-steps` run
(`Converged::take`: the bases, C, ε and B) and drops the run, so the card
is free for the gradient. It then runs the device half on its own thread
while the host half runs on rayon.

- **The host half is Cartesian, then contracted.** Each integral is formed
  over raw Cartesian primitives, with the matrix carried to the Cartesian
  AOs first (`M_cart = U M Uᵀ`, U `fb_basis::spherical_transform_matrix`).
  S and T use Obara-Saika per axis, differentiated on the bra's center;
  the ket's derivative is its negative. V uses McMurchie-Davidson with the
  Hermite expansion one order up on each side, and the nucleus's
  derivative is minus the sum of the two. (P|Q) uses one Hermite Gaussian
  per electron, so the derivative is the same sum over `R_(t+1)uv`. The
  Boys function is `fb-integrals-host`'s (`src/boys.rs` is a symlink to
  it, as in `one_electron_combined`).
- **The device half is `df_rhf.cpp`'s two-electron part.** First,
  u = B vec D (gemv) and d = L⁻ᵀ u (trsm). Then X = B C_occ, c = L⁻ᵀ X C_occ
  (gemm, strided-batched gemm, trsm), Y = c C_occᵀ, Wᴷ = c cᵀ and
  Wᴶ = −½ d dᵀ. Last, Γᴶ = d ⊗ vec D and Γᴷ = −2 Y C_occᵀ, carried to the
  Cartesian AOs on all three indices (three gemms) and launched through
  `geri3`, one launch per (la, lb, lP) class, with atomic adds into one
  n_atom × 3 G. Wᴶ and Wᴷ come back to the host, whose (P|Q) derivative
  contracts them.
- **The kernel library.** `kernels/` builds `libfb_rhf_gradient_kernels.so`
  from `src/integrals/eri/density_fitting/gradient/kernels/geri3_*.cu`. It
  compiles them in place: `src/` is frozen, so nothing is forked. One C
  entry point, `fb_rhf_gradient_three_center_class` (`kernels/launch.cu`),
  launches them. The bra records the kernels read (13 fields, the
  exponents included) are `fb-integrals-sys`'s `mmd_records`, formed on
  the device. The cells (shell pair × aux shell, with their atoms) are
  written on the host.
- **B arrives packed.** The ERI step keeps B as n_aux rows of pair
  columns. `upload_b` unpacks each run of columns into one reused 128 MiB
  pinned buffer and uploads it, giving the dense naux × nao² tensor on the
  device with no host copy of that size.
- **Memory.** Each device allocation is checked against what is free on
  the card at that moment: a `fb-core-gpu` ledger counts every byte it ever
  charged, freed or not, so each allocation takes a fresh one. B lives only
  for u and X. Phase two holds the Cartesian Γ (naux_cart nao_cart²) and
  one scratch of naux_cart nao_cart nao_sph, whose head also holds the
  spherical Γ.
- **Split or fused.** The gradient is linear in Γ, so one `geri3` pass
  over Γᴶ + Γᴷ gives dE_J + dE_x (`df_rhf_gradient(x, false)`, the binary's
  default). `split = true` (`--terms`) gives the two apart, with a second
  pass.

## Checked

- `cargo test --release` (no GPU), `tests/host.rs`: each host derivative
  against a central difference (h = 1e-4 bohr) of `fb-integrals-host`'s
  own S, T, V and (P|Q), contracted with a fixed symmetric matrix, on the
  skew water in cc-pVDZ / cc-pVDZ-JKFIT. dS agrees to 1.4e-9, dT to 3.4e-9,
  dV to 1.8e-8 and d(P|Q) to 1.6e-8, all at the difference's own error. The
  Cartesian (P|Q) carried to the solid harmonics matches the host's to
  1e-11.
- `cargo test --release -- --ignored` (GPU), `tests/reference.rs`: the
  `df_rhf` section of `test/gtest/data/gradient/gradient.json` (PySCF
  `df.grad.rhf`), the references the C++ `df_rhf` is held to. That is H₂O,
  NH₄⁺ and the distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in cc-pVDZ /
  cc-pVDZ-acCD, and H₂O in cc-pVTZ / cc-pVTZ-JKFIT (f orbitals). The SCF
  converges to 1e-12 Eh and a commutator of 1e-10, with no Schwarz
  screening. Every term, the total, and the fused pass's total are held to
  1e-8 hartree/bohr, and the total's sum over atoms to 1e-9 (the C++
  test's bars). Measured, the worst term is 1.4e-10 (the distorted water's
  potential), the totals are within 8e-12, and the sums over atoms are
  below 2e-14.

## Measured (2026-11-29)

RTX 3080 (sm_86) and 24 host threads, release build, both CUDA locks
held. The molecules are `rust/tests/data/`'s, in cc-pVDZ / cc-pVDZ-JKFIT.
Times are wall clock; the gradient's time excludes the SCF.

| Molecule | SCF | Gradient, fused | Gradient, `--terms` | Host S/T/V | geri3 passes |
|---|---|---|---|---|---|
| benzene (12 atoms) | 0.69 s | 0.32 s | 0.44 s | 0.02 s | 0.14 s / 0.26 s |
| gly5 (38 atoms) | 11.4 s | 7.5 s | 12.5 s | 0.63 s | 5.1 s / 10.1 s |

gly5's fused device time, 7.5 s, by stage:

| Stage | Time |
|---|---|
| unpack and upload B | 1.06 s |
| Cholesky, fit (d, c, Y, Wᴷ) | 0.41 s |
| stage the records and cells | 0.82 s |
| Γ build, Cartesian transform, `geri3` | 5.09 s |

- **`geri3` is two-thirds of the gradient.** These are the same kernels
  and the same launch the C++ `three_center_gradient` makes, and the C++
  `df_rhf` makes two passes. The fused pass is what keeps the gradient
  below the SCF.
- **The host half is hidden.** S, T and V's derivatives take 0.6 s on the
  host while the device half takes 7.5 s on its own thread. The metric's
  derivative, 0.04 s, runs after the device's weights come back.
- Not measured: the C++ `df_rhf` on the same molecules, and anything past
  gly5.

## Limits

- **Dense B and Γ are held in full**, as in the C++ (Γ Cartesian). At
  gly10 in cc-pVDZ (734 AOs), the dense B alone is 15.5 GB. On the 10 GB
  card the call is refused with an Allocation error naming those bytes,
  after its 90 s SCF (measured). naux_cart nao_cart² must also fit the
  kernels' 32-bit index.
- Orbital shells through f and aux shells through i (the `geri3`
  ladder). Closed shells only. One GPU.
- **Built and run for CUDA only.** `kernels/CMakeLists.txt` has a HIP
  branch, as in `rust/integrals/kernels`, but it has not been built here.

## Build and run

The toolchain is the image's. Build `rust/`'s libraries first, then this
crate's kernel library. Cargo is run by hand from this directory, whose
`.cargo/config.toml` sets `+fma`. `Cargo.lock` is not tracked, as in the
sibling directories.

```bash
(cd ../../../rust && cmake --preset cuda && cmake --build --preset cuda)
cmake -S kernels -B build-cuda -G Ninja -DFREE_BREAKFAST_GPU_BACKEND=CUDA \
      -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda          # 70 geri3 units, about 20 s
cargo test --release              # the host half, no GPU
cargo test --release -- --ignored --test-threads=1   # against PySCF, GPU
cargo run --release -- ../../../rust/tests/data/gly5.xyz cc-pvdz cc-pvdz-jkfit
cargo run --release -- --terms ../../../rust/tests/data/h2o.xyz cc-pvdz cc-pvdz-jkfit
```
