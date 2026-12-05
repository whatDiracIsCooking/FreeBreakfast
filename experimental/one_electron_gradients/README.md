# one_electron_gradients — dS, dT, dV, dμ, dQ and d(P|Q) on the host

The analytic nuclear derivatives of the five one-electron tensors: the
overlap, the kinetic energy, the nuclear attraction, the dipole and the
quadrupole, and of the density-fitting Coulomb metric `(P|Q)`. Each one
is contracted with a caller's matrix, on rayon's threads. Plain Rust, no
GPU, no CMake.

| Function | Returns |
|---|---|
| `overlap_gradient(basis, m)` | `Σ M dS/dR`, `n_atom × 3` at `[3A + k]` |
| `kinetic_gradient(basis, m)` | `Σ M dT/dR`, `n_atom × 3` |
| `potential_gradient(basis, charges, m)` | `Σ M dV/dR`, `n_atom × 3`, the nuclei's own motion included |
| `dipole_gradient(basis, origin, m)` | `Σ M dμ_c/dR`, `n_atom × 3 × 3` at `[(3A + k) 3 + c]` |
| `quadrupole_gradient(basis, origin, m)` | `Σ M dQ_cd/dR`, `n_atom × 3 × 6` at `[(3A + k) 6 + q]`, `q` = xx, xy, xz, yy, yz, zz |
| `metric_gradient(aux, m)` | `Σ M d(P\|Q)/dR` over an aux basis, `n_atom × 3` |

S, T, V and the metric's derivatives are ported to `fb-integrals-host`
(#2097), as `s_overlap_gradient::overlap_gradient`,
`t_kinetic_gradient::kinetic_gradient`,
`v_potential_en_gradient::potential_en_gradient` and
`df_metric_gradient::metric_gradient`: the same routes, with one rayon task
per atom so the result is bitwise the same on any thread count. The dipole
and its gradient are ported too (#2183), as `r_moment::moment_into` and
`r_moment_gradient::moment_gradient`, which takes the quadrupole and the
octupole too (#2637). The quadrupole stays here.

`m` is spherical, `nao_sphe²` column-major. It need not be symmetric:
each tensor is, so only `(M + Mᵀ) / 2` reaches it. The basis is placed
`primitive_normalized()`, as `fb-integrals-host`'s. The moments are
those of the position operator, `<m| (r − O)_c |n>` with no charge (an
electronic dipole is `−Σ D μ`). The quadrupole is the plain second moment,
not traceless. `dipole`, `quadrupole` and `moments(basis, origin, powers)`
form the moment matrices themselves. `moments_gradient` takes any list of
Cartesian powers, and the two multipole gradients are it with `DIPOLE`
and `QUADRUPOLE`. `metric_gradient`'s `m` is `naux_sphe²` over the aux
basis, placed the same way.

## How

The route is the host half of the DF-RHF gradient's prototype (deleted;
`docs/gradient.md` keeps its design), split into one function per tensor. Each shell pair carries its block of `m` to its
Cartesian functions, `U_a M_ab U_bᵀ`, with each shell's solid-harmonic
block. Then the pair's raw Cartesian primitives are summed against that
block. No basis-wide transform or Cartesian matrix is formed. The rayon
tasks are the unordered shell pairs, and each task folds into its
thread's own accumulator.

- **S and T** use Obara-Saika per axis, differentiated on the bra's
  centre. T is read off the overlaps two powers up the ket. Both are
  translationally invariant, so the ket's derivative is the bra's negated
  and pairs on one atom are skipped.
- **V** uses McMurchie-Davidson, with the Hermite expansion one order up
  on each side. Per primitive pair, the matrix is contracted into Hermite
  space once: six cubes over `tuv`, holding the bra's and the ket's
  derivative along each axis. Each nucleus then needs only its `R_tuv`
  and a dot product. Nucleus C's derivative is minus the bra's and the
  ket's together. Contracting once per primitive pair, rather than
  redoing the Cartesian sum per nucleus as the prototype did, made dV
  3.8× faster at gly10.
- **The moments** come from the overlaps, writing `x − O_x = x_B + (B_x −
  O_x)`, so `M^e_ij = Σ_m C(e, m) (B_x − O_x)^(e−m) s_i,j+m`. The origin
  stays put while the atoms move, so the moments are not translationally
  invariant. The bra's and the ket's derivatives are each taken by the
  Gaussian rule, `∂/∂A_x [x_A^i e^(−a x_A²)] = 2a x_A^(i+1) e^(..) −
  i x_A^(i−1) e^(..)`, and one-atom pairs count.
- **The metric** is McMurchie-Davidson with one function per electron,
  directly in the solid harmonics as `fb-integrals-host`'s `df_metric`. By
  Hobson's theorem a spherical Gaussian is the Hermite Gaussians of its
  top order alone, over `(2a)^l`, so there is no Hermite expansion. A
  Hermite Gaussian's derivative by its centre is the next one up, so the
  bra's derivative reads `R_tuv` of order `la + lb + 1`. The exponents
  stay in a scalar: a contracted shell pair sums its primitives' `R` once,
  and the pair's block of the matrix meets that sum. The metric is
  translationally invariant, so pairs on one atom are skipped. Each pair
  reads its two blocks of `m`, so no symmetrized copy of an `naux²` matrix
  is made (the serial copy held 8 threads to 2.8× at gly20).

The Boys function is `fb-integrals-host`'s: `src/boys.rs` is a symlink to
it, as in `one_electron_combined`.

## Checked

`cargo test --release`, 8 threads, on the skew water of the prototype's
host tests, in cc-pVDZ and in cc-pVTZ (f on O). Each matrix is a fixed
non-symmetric one.

- Each derivative is checked against a central difference (h = 1e-4
  bohr). The S, T and V differences are of `fb-integrals-host`'s
  integrals; the dipole and quadrupole differences are of this crate's
  own moments, origin fixed. The worst errors are dS 4.0e-9, dT 1.2e-8,
  dV 6.7e-8, dμ 8.2e-9 and dQ 6.0e-9, all in cc-pVTZ and all at the
  difference's own error.
- The metric's derivative is checked against the same central difference
  of `fb-integrals-host`'s `(P|Q)`, over cc-pVDZ-JKFIT, cc-pVTZ-JKFIT (g
  on O) and def2-universal-JKFIT (h on O): 1.8e-8, 2.7e-8 and 1.6e-8.
- The moments themselves: the zeroth moment is `fb-integrals-host`'s S to
  9e-16. The one-dimensional moments `M^e_ij` (e ≤ 2, i, j ≤ 3) match a
  trapezoid quadrature to 1e-12 (a unit test in `src/multipole.rs`).
- Translation sum rules: S, T and V sum over the atoms to below 2e-15
  (the metric's sum is zero by construction).
  The dipole sums to `δ_kc Σ M S`, and the quadrupole to
  `δ_kc Σ M μ_d + δ_kd Σ M μ_c`, both to 1e-14.

## Measured (2026-11-30)

Ryzen 9 5900X (12 cores, 24 threads, shared), release build with `+fma`,
best of three runs, cc-pVDZ unless stated, the main checkout's
`.temp/gly/` geometries, contracted with a dense symmetric matrix. d(P|Q) is over the orbital
set's JKFIT set, with a matrix of its size.

| Molecule | nao | naux | threads | dS | dT | dV | dμ | dQ | d(P\|Q) |
|---|---|---|---|---|---|---|---|---|---|
| gly5 | 379 | 1861 | 1 | 21 ms | 44 ms | 1.72 s | 96 ms | 180 ms | 118 ms |
| gly5 | 379 | 1861 | 8 | 3.2 ms | 6.4 ms | 0.23 s | 13 ms | 25 ms | 23 ms |
| gly10 | 734 | 3606 | 1 | 90 ms | 186 ms | 12.0 s | 386 ms | 722 ms | 417 ms |
| gly10 | 734 | 3606 | 8 | 12.5 ms | 25 ms | 1.57 s | 51 ms | 95 ms | 59 ms |
| gly5, cc-pVTZ | 868 | 2169 | 8 | 12.4 ms | 25 ms | 1.06 s | 50 ms | 94 ms | 20 ms |
| gly20 | 1444 | 7096 | 8 | 54 ms | 104 ms | 11.5 s | 208 ms | 383 ms | 246 ms |

dV is the whole cost: one Boys evaluation and one `R_tuv` per primitive
pair and nucleus, which grows as `n_atom³`. Every function scales
5.2–7.7× on 8 threads.

## Build and run

```sh
cd experimental/one_electron_gradients
RAYON_NUM_THREADS=8 cargo test --release
cargo run --release -- ../../.temp/gly/gly10.xyz cc-pvdz 1 8
```

`.cargo/config.toml` sets `+fma`, which `fb-integrals-host` requires.
`Cargo.lock` is not tracked, as in the other experimental crates.
