# rust/one_electron_hessians — d²S, d²T, d²V, d²μ, d²Q and d²(P|Q) on the host

The analytic second nuclear derivatives of the five one-electron tensors:
the overlap, the kinetic energy, the nuclear attraction, the dipole and
the quadrupole, and of the density-fitting Coulomb metric `(P|Q)`. Each
one is contracted with a caller's matrix, on rayon's threads. Plain Rust, no GPU, no CMake. It is
[`one_electron_gradients`](../one_electron_gradients/README.md) one order
up.

| Function | Returns |
|---|---|
| `overlap_hessian(basis, m)` | `Σ M d²S/dR dR'`, `3 n_atom × 3 n_atom` at `[(3A + k) 3 n_atom + (3B + l)]` |
| `kinetic_hessian(basis, m)` | `Σ M d²T/dR dR'`, the same shape |
| `potential_hessian(basis, charges, m)` | `Σ M d²V/dR dR'`, the same shape, the nuclei's own motion included |
| `dipole_hessian(basis, origin, m)` | `Σ M d²μ_c/dR dR'`, `× 3` at `[((3A + k) 3 n_atom + (3B + l)) 3 + c]` |
| `quadrupole_hessian(basis, origin, m)` | `Σ M d²Q_cd/dR dR'`, `× 6` at `[((3A + k) 3 n_atom + (3B + l)) 6 + q]`, `q` = xx, xy, xz, yy, yz, zz |
| `metric_hessian(aux, m)` | `Σ M d²(P\|Q)/dR dR'` over an aux basis, the first shape |

Every Hessian is the full symmetric square, both triangles written. `m`
is spherical, `nao_sphe²` column-major. It need not be symmetric: each
tensor is, so only `(M + Mᵀ) / 2` reaches it. The basis is placed
`primitive_normalized()`, as `fb-integrals-host`'s. The moments are those
of the position operator, `<m| (r − O)_c |n>` with no charge, about an
origin that stays put, and the quadrupole is the plain second moment, not
traceless. `moments_hessian` takes any list of Cartesian powers; the two
multipole Hessians are it with the dipole's and the quadrupole's.
`metric_hessian`'s `m` is `naux_sphe²` over the aux basis, placed the same
way.

## How

The shell loop is the gradients': each shell pair carries its block of
`m` to its Cartesian functions and the pair's raw primitives are summed
against it, one rayon task per unordered shell pair. `src/shell.rs` and
`src/hermite.rs` are symlinks to `one_electron_gradients`' files (its
Hermite tables moved out of its `potential.rs` into their own file for
that), and `src/boys.rs` to `fb-integrals-host`'s.

A primitive's axis factor differentiates by its own centre into the
factors one power up and one down. A second derivative applies that rule
twice, so each axis factor is read two powers up on the bra, two on the
ket, or one on each. `src/second.rs` holds the six kinds of an axis
factor (plain, bra, ket, bra-bra, bra-ket, ket-ket) and the 21 distinct
second derivatives of a two-centre integral: bra-bra and ket-ket on
`k ≤ l`, bra-ket on every `k, l`.

- **S and T** are translationally invariant, so the ket's derivative is
  the bra's negated. Only the bra-bra block is summed (6 numbers per
  shell pair). It is added to both diagonal atom blocks and subtracted
  from both off-diagonal ones, and pairs on one atom are skipped.
- **V** uses McMurchie-Davidson with the Hermite expansion two orders up
  on each side. Per primitive pair, the matrix is contracted into Hermite
  space once for each of the 21 second derivatives. Each nucleus then
  costs its `R_tuv` and 21 dot products over `t + u + v ≤ la + lb + 2`.
  The operator moves with its nucleus, so by translation the bra-nucleus
  block is minus (bra-bra + bra-ket), the ket-nucleus block is minus
  (ket-bra + ket-ket), and the nucleus-nucleus block is all four
  together.
- **The moments** are not translationally invariant, since the origin
  stays put. All 21 second derivatives are summed for each component,
  and one-atom pairs count.
- **The metric** is the gradients' route one order up, and needs none of
  `src/second.rs`'s kinds. By Hobson's theorem a spherical Gaussian is
  the Hermite Gaussians of its top order alone, and a Hermite Gaussian's
  derivative by its centre is the next one up. So the bra-bra block reads
  `R_tuv` of order `la + lb + 2`, two orders above the integral's. A
  contracted shell pair sums its primitives' `R` once, and the pair's
  block of the matrix meets that sum six times. The metric is
  translationally invariant, so the block scatters as S's does and pairs
  on one atom are skipped. Each pair reads its two blocks of `m`, with no
  symmetrized copy of an `naux²` matrix.

## Checked

`cargo test --release`, 8 threads, on the skew water of the gradients'
tests, in cc-pVDZ and in cc-pVTZ (f on O). Each matrix is a fixed
non-symmetric one. Nothing else checks this crate: no gate fires for
`experimental/`.

- Each Hessian is checked against a central difference (h = 1e-4 bohr)
  of `one_electron_gradients`' analytic gradient, which is itself checked
  against differences of the integrals. The worst errors are d²S 1.7e-8,
  d²T 8.0e-8, d²V 1.4e-7, d²μ 1.4e-8 and d²Q 1.9e-8, all in cc-pVTZ.
- The metric's Hessian is checked against the same difference of
  `metric_gradient`, over cc-pVDZ-JKFIT, cc-pVTZ-JKFIT (g on O) and
  def2-universal-JKFIT (h on O): 8.5e-8, 4.5e-8 and 4.3e-8. Its symmetry
  and its zero sum over the second atom hold by construction.
- Each Hessian equals its transpose: exactly for S, T and the moments,
  to 1.3e-15 for V.
- Translation sum rules. S, T and V summed over the second atom are zero:
  below 1e-15 for S and T, 5.5e-12 for V. A moment summed over the second
  atom along `l` is `e_l` times the gradient of the moment one power of
  `l` down, so the dipole's sum is the overlap's gradient and the
  quadrupole's is the dipole's. Both hold to 1.1e-14.

## Measured (2026-11-30)

Ryzen 9 5900X (12 cores, 24 threads, shared), release build with `+fma`,
best of three runs, cc-pVDZ unless stated, the main checkout's
`.temp/gly/` geometries, contracted with a dense symmetric matrix.
d²(P|Q) is over the orbital set's JKFIT set, with a matrix of its size.

| Molecule | nao | naux | threads | d²S | d²T | d²V | d²μ | d²Q | d²(P\|Q) |
|---|---|---|---|---|---|---|---|---|---|
| gly5 | 379 | 1861 | 1 | 35 ms | 141 ms | 8.73 s | 345 ms | 702 ms | 135 ms |
| gly5 | 379 | 1861 | 8 | 6.0 ms | 20 ms | 1.15 s | 54 ms | 114 ms | 21 ms |
| gly10 | 734 | 3606 | 1 | 148 ms | 581 ms | 60.6 s | 1.31 s | 2.67 s | 550 ms |
| gly10 | 734 | 3606 | 8 | 25 ms | 83 ms | 8.05 s | 223 ms | 551 ms | 81 ms |
| gly5, cc-pVTZ | 868 | 2169 | 8 | 23 ms | 89 ms | 4.25 s | 200 ms | 415 ms | 34 ms |
| gly20 | 1444 | 7096 | 8 | 215 ms | 378 ms | 59.7 s | 1.06 s | 2.67 s | 478 ms |

d²V is the whole cost, about five times its gradient: the same Boys
evaluation per primitive pair and nucleus, then 21 dot products where the
gradient has 6, over a Hermite range one order longer. It scales 7.5× on
8 threads; the others scale 4.8–7.2×. Each rayon task chain folds into its
own full-size Hessian (`(3 n_atom)²` times the components, 8.8 MB for
gly20's quadrupole), and zeroing and summing those is what holds S and
the moments back at gly20. d²(P|Q) costs 15–30% more than its gradient
on one thread and scales 5.2–6.8× to gly10; at gly20 the same
accumulators make it twice its gradient.

## Build and run

```sh
cd experimental/rust/one_electron_hessians
RAYON_NUM_THREADS=8 cargo test --release
cargo run --release -- ../../../.temp/gly/gly10.xyz cc-pvdz 1 8
```

`.cargo/config.toml` sets `+fma`, which `fb-integrals-host` requires.
`Cargo.lock` is not tracked, as in the other experimental crates.
