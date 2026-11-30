# rust/rhf_gradient — the DF-RHF nuclear gradient, host and GPU

The analytic nuclear gradient of a closed-shell density-fitted RHF, ported
from the C++ tree's `cpp-final:src/gradient` (`df_rhf`) onto the Rust rebuild, at a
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
  through FelizJueves's `ssgeri3<la, lb, lP>` kernels, which read Γ in
  real solid harmonics.

Every matrix and tensor is spherical end to end. No basis-wide
Cartesian-to-spherical matrix U is formed anywhere, and nothing
Cartesian is stored. The Cartesian primitives meet the spherical matrices
one shell pair (host) or one cell (device) at a time, through each
shell's own solid-harmonic block.

B and Γ go through the card an **aux batch** at a time, a run of whole aux
shells, as `fb-integrals`' J/K pass (`EriManager::build_jk`) takes B's
rows. Neither is ever whole on the device, so the card no longer bounds
the molecule: the host's copy of B, which the SCF keeps, does.

## How

`src/gradient.rs` copies the small things out of the `fb-steps` run
(`Converged::take`: the bases, C and ε) and keeps the run, reading B where
the run holds it: a copy would double the largest host array, 59 GB at
gly20. The run's device buffers stay too, and the batches size to what is
left. It then runs the device half on its own thread while the host half
runs on rayon.

- **The host half takes spherical matrices, pair by pair.** Each integral
  is formed over raw Cartesian primitives. Before its primitives, each
  shell pair carries its own block of the spherical D or W to its
  Cartesian functions, `U_a M_ab U_bᵀ`, with each shell's block from
  `fb_basis::SolidHarmonics`. That is one small transform per pair,
  cheaper than transforming the 6 to 9 derivative blocks a pair makes.
  S and T use Obara-Saika per axis, differentiated on the bra's center;
  the ket's derivative is its negative. V uses McMurchie-Davidson with the
  Hermite expansion one order up on each side, and the nucleus's
  derivative is minus the sum of the two. (P|Q) uses one Hermite Gaussian
  per electron, so the derivative is the same sum over `R_(t+1)uv`. The
  Boys function is `fb-integrals-host`'s (`src/boys.rs` is a symlink to
  it, as in `one_electron_combined`).
- **The device half is `df_rhf.cpp`'s two-electron part, in two passes
  over the aux batches.** Copies go through a **ring** of two fork streams
  (`fb-core-gpu`'s `ForkStream`), one per **buffer parity**: batch k's
  copies go on stream k mod 2 into room k mod 2 of each buffer the ring
  writes. Stream b is *released* (forked from the compute stream) right
  after the compute that last reads room b. It is *acquired* (joined into
  the compute stream) right before the compute that reads what its copies
  wrote. So batch k+1's uploads and gathers run on the GPU beside batch
  k's compute, and still follow every read of their room. The host waits
  on a pinned slot only when it comes round again, so it writes batch
  k+1's data while the GPU runs batch k. With one batch, there is one
  room and nothing to overlap.
  - *Pass one* reads B. Each chunk of a batch's packed rows (at most
    128 MiB) is copied as it is into a slot, uploaded, and spread into the
    squares B_Q on the ring by `fb-integrals-sys`'s `packed_gather`, the
    J/K pass's kernel, with its tables and weights. That is half B's dense
    bytes up, and no host unpack. Then u_Q = B_Q · D (gemv, into d's
    slice), X_Q = B_Q C_occ (strided-batched gemm) and A_Q = C_occᵀ X_Q
    (strided-batched gemm, one per occupied column). A comes down on the
    ring into the host's naux × nocc² array, rows at the batch's place,
    scattered while the next batch runs.
  - *The fit* is whole-aux but cheap. d = L⁻ᵀ u is one trsm. c = L⁻ᵀ A is
    independent per occupied pair (i, j), so it runs a chunk of columns at
    a time (upload, trsm, download), and Wᴷ = c cᵀ is summed over the
    chunks. Wᴶ = −½ d dᵀ is formed on the host.
  - *Pass two* builds Γ. Each batch's rows of c and its cells (every shell
    pair against its aux shells, written on the host on rayon) go up on
    the ring while the batch before runs. Then Y = c C_occᵀ,
    Γᴷ = −2 Y C_occᵀ and Γᴶ = d ⊗ vec D are formed over the batch's rows,
    spherical as built.
    Last comes `ssgeri3`, one launch per (la, lb, lP) class. The kernels take
    the batch's row count as their n_aux and each cell's aux offset
    relative to the batch, with atomic adds into one n_atom × 3 G
    accumulated across the batches. Each thread carries its cell's Γ block
    to the Cartesian weights the derivative integrals contract with, in
    registers.

  Wᴶ and Wᴷ come back to the host, whose (P|Q) derivative contracts them.
- **The kernel library.** `kernels/` builds `libfb_rhf_gradient_kernels.so`
  from `kernels/ssgeri3/ssgeri3_*.cu`. These are FelizJueves's
  `build_geri3_kernel(cls, spherical=True)` units, written by
  `kernels/emit.py` and committed, over the Cartesian ladder's classes
  and forms (`tools/emit/lowstack.py`). Run it after bumping
  `deps/FelizJueves`. One C entry point,
  `fb_rhf_gradient_three_center_class` (`kernels/launch.cu`), launches
  them. The bra records the kernels read (13 fields, the exponents
  included) are `fb-integrals-sys`'s `mmd_records`, formed on the device.
  The cells (shell pair × aux shell, with their atoms and spherical
  offsets) are written on the host, one batch's at a time: whole, they are
  n_pair × n_auxshell × 40 bytes, about 24 GB at gly20.
- **Memory.** Held whole on the device are L, Wᴷ (naux² each), d, D and C.
  On the host, besides the run's B, is the fitted occupied-pair array
  naux × nocc² (5.3 GB at gly20). A batch of r rows takes
  r (2 nao² + nao nocc + 2 nocc²) doubles on the device, plus two rooms of
  its cells. The squares and A take two rooms each, one per parity,
  because the ring writes them. The squares later hold Γ (room 0) and
  then c's column chunks. A later holds c's rows. X, which later holds Y,
  takes one room, since only the compute stream touches it. When every
  row fits a single room of each buffer, it is one batch in one room
  instead. The batch width is the most rows what is free on the card
  holds, less the budget's margin (`fb-core-gpu`'s `device_margin`),
  halved while the buffers are refused. It is capped by the kernels'
  32-bit index (r nao² < 2³¹) and by one 128 MiB pinned slot of A.
  Besides the batch, the device holds a chunk of packed rows and the
  gather's tables in each room. `--aux-rows N`
  (`df_rhf_gradient_batched`) caps it further, and a batch is never
  narrower than the widest aux shell. Each
  device allocation is checked against what is free on the card at that
  moment: a `fb-core-gpu` ledger counts every byte it ever charged, freed
  or not, so each allocation takes a fresh one.
- **Split or fused.** The gradient is linear in Γ, so one `ssgeri3` launch
  per class over Γᴶ + Γᴷ gives dE_J + dE_x (`df_rhf_gradient(x, false)`,
  the binary's default). `split = true` (`--terms`) gives the two apart
  into two accumulators, with a second launch per class in each batch over
  the same cells.

## Checked

- `cargo test --release` (no GPU), `tests/host.rs`: each host derivative
  against a central difference (h = 1e-4 bohr) of `fb-integrals-host`'s
  own S, T, V and (P|Q), contracted with a fixed symmetric matrix, on the
  skew water in cc-pVDZ / cc-pVDZ-JKFIT. dS agrees to 1.4e-9, dT to 3.4e-9,
  dV to 1.8e-8 and d(P|Q) to 1.6e-8, all at the difference's own error. The
  metric over the same expansion, each shell block carried to the solid
  harmonics, matches the host's to 1e-11.
- `cargo test --release -- --ignored` (GPU), `tests/reference.rs`: the
  `df_rhf` section of `tests/data/gradient.json` (copied from
  `cpp-final:test/gtest/data/gradient/gradient.json`) (PySCF
  `df.grad.rhf`), the references the C++ `df_rhf` is held to. That is H₂O,
  NH₄⁺ and the distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in cc-pVDZ /
  cc-pVDZ-acCD, and H₂O in cc-pVTZ / cc-pVTZ-JKFIT (f orbitals). The SCF
  converges to 1e-12 Eh and a commutator of 1e-10, with no Schwarz
  screening. Every term, the total, and the fused pass's total are held to
  1e-8 hartree/bohr, and the total's sum over atoms to 1e-9 (the C++
  test's bars). Each case also runs the split terms at the narrowest
  batches (`aux_rows = 1`, so each batch is as wide as the widest aux
  shell: 15 to 28 batches) against the same references. Measured, the
  worst term is 1.4e-10 (the distorted water's potential), the totals are
  within 8e-12 batched or not, and the sums over atoms are below 5e-14.
  This is the same as with the Cartesian `geri3` and the three gemms it
  replaced. gly5's gradient agrees with the unbatched code's (a244ee74) to
  the printed 1e-12 on every term.

## Measured (2026-11-29)

RTX 3080 (sm_86, 10 GB) and 24 host threads (125 GB), release build, both
CUDA locks held, in cc-pVDZ / cc-pVDZ-JKFIT, the main checkout's
`.temp/gly/` geometries. Times are wall clock; the gradient's time
excludes the SCF. The run is held for its B, so its device buffers (about
2.5 GB) are not free to the batches. "Before" is the batched code without
the ring (76e8a55), run alternately with it for gly5 (twice each) and
gly10; gly15 and gly20's are that commit's own measurements.

| Molecule | nao / naux / nocc | SCF | Gradient before | Gradient | Batches | Peak RSS |
|---|---|---|---|---|---|---|
| gly5 (38 atoms) | 379 / 1861 / 80 | 11.5 s | 3.20-3.23 s | 2.95-2.96 s | 1 | |
| gly10 (73 atoms) | 734 / 3606 / 155 | 90 s | 23.4 s | 20.3 s | 6 | 10.7 GB |
| gly15 (108 atoms) | 1089 / 5351 / 230 | 490 s | 87.3 s | 77.1 s | 22 | 29.9 GB |
| gly20 (143 atoms) | 1444 / 7096 / 305 | 1460 s | 250 s | 224 s | 110 | 66.6 GB |

The device thread, by stage, before → now:

| Stage | gly5 | gly10 | gly15 | gly20 |
|---|---|---|---|---|
| pass one: B, u, A | 0.62 → 0.34 s | 8.0 → 4.9 s | 31.3 → 23.5 s | 83.6 → 64.9 s |
| fit: d, c by column chunks, Wᴷ | 0.28 → 0.27 s | 2.7 → 2.7 s | 11.8 → 11.9 s | 35.0 → 35.6 s |
| pass two: Γ, cells, `ssgeri3` | 1.68 → 1.75 s | 11.8 → 11.3 s | 42.7 → 40.1 s | 129.0 → 121.3 s |
| host S/T/V, beside it | 0.6 s | 4.1 s | 13.3 s | 31.0 s |

Every term of gly5's and gly10's gradient agrees with the code before the
ring to the printed 1e-12. The sums over atoms stay below 5e-11.

- **Pass one gains most.** B goes up packed, half its dense bytes, and is
  spread on the device. The host's per-element unpack is gone, and the
  host's memcpy into a slot and its scatter of A run beside the GPU.
- **Pass two barely moves.** Its host work (c's rows and the cells) was
  already small beside `ssgeri3`, which now runs nearly back to back.
  `ssgeri3` is the floor of this pass.
- **The fit is FP64-bound.** The trsm and c cᵀ are each naux² nocc²
  operations, about 10 s each at gly20 on the 3080.
- **Copies beside compute do not pay, so `--two-rooms` is off.** By
  default a batch's uploads wait for the compute before them. Only the
  host's work overlaps the GPU's, and A's downloads have a stream of
  their own, so they run beside the next uploads. `--two-rooms`
  (`df_rhf_gradient_batched(.., true)`) gives the ring's buffers a room
  per batch parity, so batch k+1's uploads and gathers run on the GPU
  beside batch k's compute. Measured on the same card, gly10 takes 20.6 s
  in 10 batches with two rooms, against 20.4 s in 6 with one (main
  20.4 s). The first two-room attempt took gly15 from 77.1 s to 78.7 s, in
  43 batches against 22. Both passes are bound by the GPU's compute
  (`ssgeri3`, the BLAS) and the copies are a small part of each, while
  the second room halves the batch width. Every term agrees across the
  modes to the printed 1e-12, and the reference tests run both.
- **Correctness past the references** is checked only by the sum over
  atoms (translational invariance), and against the code before for gly5
  and gly10. No reference gradient exists for gly10 and up.

## Limits

- **B is held on the host, by the run.** That is 59 GB at gly20 and
  115 GB at gly25, so gly25 and up do not fit this 125 GB host. The SCF
  needs B there anyway.
- Per batch, r nao² must fit the kernels' 32-bit index (r < 1029 rows at
  gly20).
- Orbital shells through f and aux shells through i (the `ssgeri3`
  ladder). Closed shells only. One GPU.
- **Built and run for CUDA only.** `kernels/CMakeLists.txt` has a HIP
  branch, as in `rust/integrals/kernels`, but it has not been built here.

## Build and run

`kernels/ssgeri3/` is generated: after bumping `deps/FelizJueves`, run
`python3 kernels/emit.py` (standard library only) and commit what it
writes.

The toolchain is the image's. Build `rust/`'s libraries first, then this
crate's kernel library. Cargo is run by hand from this directory, whose
`.cargo/config.toml` sets `+fma`. `Cargo.lock` is not tracked, as in the
sibling directories.

```bash
(cd ../../../rust && cmake --preset cuda && cmake --build --preset cuda)
cmake -S kernels -B build-cuda -G Ninja -DFREE_BREAKFAST_GPU_BACKEND=CUDA \
      -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda          # 70 ssgeri3 units, about 20 s
cargo test --release              # the host half, no GPU
cargo test --release -- --ignored --test-threads=1   # against PySCF, GPU
cargo run --release -- ../../../rust/tests/data/gly5.xyz cc-pvdz cc-pvdz-jkfit
cargo run --release -- --terms ../../../rust/tests/data/h2o.xyz cc-pvdz cc-pvdz-jkfit
cargo run --release -- --aux-rows 200 ../../../rust/tests/data/gly10.xyz cc-pvdz cc-pvdz-jkfit
```
