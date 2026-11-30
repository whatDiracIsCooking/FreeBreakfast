# rust/one_electron_d3 — d³S, d³T, d³V, d³μ and d³Q on the host

The analytic third nuclear derivatives of the five one-electron tensors:
the overlap, the kinetic energy, the nuclear attraction, the dipole and
the quadrupole. Each one is contracted with a caller's matrix, on rayon's
threads. Plain Rust, no GPU, no CMake. It is
[`one_electron_hessians`](../one_electron_hessians/README.md) one order
up.

| Function | Returns |
|---|---|
| `overlap_third(basis, m)` | `Σ M d³S/dR dR' dR''`, `(3 n_atom)³` at `[((3A + k) 3 n_atom + (3B + l)) 3 n_atom + (3C + m)]` |
| `kinetic_third(basis, m)` | `Σ M d³T/dR dR' dR''`, the same shape |
| `potential_third(basis, charges, m)` | `Σ M d³V/dR dR' dR''`, the same shape, the nuclei's own motion included |
| `dipole_third(basis, origin, m)` | `Σ M d³μ_c/dR dR' dR''`, `× 3`, component `c` last |
| `quadrupole_third(basis, origin, m)` | `Σ M d³Q_cd/dR dR' dR''`, `× 6`, component `q` last, `q` = xx, xy, xz, yy, yz, zz |

Every tensor is the full cube, symmetric under every exchange of its
three coordinates, all orders written. `m` is spherical, `nao_sphe²`
column-major. It need not be symmetric: each tensor is, so only
`(M + Mᵀ) / 2` reaches it. The basis is placed `primitive_normalized()`,
as `fb-integrals-host`'s. The moments are those of the position operator,
`<m| (r − O)_c |n>` with no charge, about an origin that stays put, and
the quadrupole is the plain second moment, not traceless. `moments_third`
takes any list of Cartesian powers; the two multipole functions are it
with the dipole's and the quadrupole's.

## How

The shells and each shell pair's Cartesian block of `m` are the
gradients': `src/shell.rs` and `src/hermite.rs` are symlinks to
`one_electron_gradients`' files, and `src/boys.rs` to
`fb-integrals-host`'s.

A primitive's axis factor differentiates by its own centre into the
factors one power up and one down. A third derivative applies that rule
three times, so each axis factor is read up to three powers up on the
bra, on the ket, or split between them. `src/third.rs` holds the ten
kinds of an axis factor (every bra and ket count summing to at most
three) and the 56 distinct third derivatives of a two-centre integral:
the multisets of three out of its six coordinates.

- **S and T** are translationally invariant, so the ket's derivative is
  the bra's negated. Only the bra's ten third derivatives are summed per
  shell pair. They fill all eight atom blocks of the pair, each with the
  sign of how many derivatives moved to the ket, and pairs on one atom
  are skipped.
- **V** uses McMurchie-Davidson with the Hermite expansion three orders
  up on each side. Per primitive pair, the matrix is contracted into
  Hermite space once for each of the 56 third derivatives. Each nucleus
  then costs its `R_tuv` and 56 dot products over
  `t + u + v ≤ la + lb + 3`. The operator moves with its nucleus, so by
  translation the nucleus's derivative is minus the bra's and the ket's
  together: a shell pair carries each nucleus's 56 numbers to the 729
  entries over the bra's, the ket's and that nucleus's coordinates.
- **The moments** are not translationally invariant, since the origin
  stays put. All 56 third derivatives are summed for each component, and
  one-atom pairs count.

**Memory.** The answer is `(3 n_atom)³` numbers per component: 84 MB for
gly10 (73 atoms), 0.5 GB for its quadrupole, 632 MB for gly20. S, T and
the moments keep only each shell pair's own numbers (10, or 56 per
component) from the parallel loop and fill the one cube serially. V
writes to every atom from every shell pair, so each rayon thread holds a
cube of its own, summed at the end: 8 threads at gly20 is 5 GB.

## Checked

`cargo test --release`, 8 threads, on the skew water of the gradients'
tests, in cc-pVDZ and in cc-pVTZ (f on O). Each matrix is a fixed
non-symmetric one. Nothing else checks this crate: no gate fires for
`experimental/`.

- Each tensor is checked against a central difference (h = 1e-4 bohr) of
  `one_electron_hessians`' analytic Hessian, which is itself checked
  against differences of the analytic gradient. The worst errors are d³S
  3.1e-8, d³T 1.4e-7, d³V 4.9e-7, d³μ 6.5e-8 and d³Q 5.0e-8, all in
  cc-pVTZ.
- Each tensor is unchanged when its first two or its last two
  coordinates are exchanged, which generate every order: exactly for S,
  T and the moments, to 3.7e-13 for V.
- Translation sum rules. S, T and V summed over the third atom are zero:
  below 4e-15 for S and T, 3.4e-13 for V. A moment summed over the third
  atom along `m` is `e_m` times the Hessian of the moment one power of
  `m` down, so the dipole's sum is the overlap's Hessian and the
  quadrupole's is the dipole's. Both hold to 5.8e-14.

## Measured (2026-11-30)

Ryzen 9 5900X (12 cores, 24 threads, shared), release build with `+fma`,
best of three runs, cc-pVDZ, the main checkout's `.temp/gly/`
geometries, contracted with a dense symmetric matrix.

| Molecule | nao | threads | d³S | d³T | d³V | d³μ | d³Q |
|---|---|---|---|---|---|---|---|
| gly5 | 379 | 1 | 188 ms | 372 ms | 31.6 s | 1.15 s | 2.20 s |
| gly5 | 379 | 8 | 26 ms | 50 ms | 5.84 s | 328 ms | 509 ms |
| gly10 | 734 | 8 | 211 ms | 300 ms | 34.3 s | 832 ms | 1.45 s |

d³V is the whole cost, 3.6× its Hessian on one thread and 4 to 5× on
eight: the same Boys evaluation per primitive pair and nucleus, then 56
dot products where the Hessian has 21, over a Hermite range one order
longer. It scales 5.4× on 8 threads and the moments 3.5 to 4.3×, where
the serial fill of the cube shows. Nothing here was tuned: the ten kinds
of each axis factor are rebuilt by recursion per primitive pair, and V's
729 entries per nucleus are a plain triple loop.

## Build and run

```sh
cd experimental/rust/one_electron_d3
RAYON_NUM_THREADS=8 cargo test --release
cargo run --release -- ../../../.temp/gly/gly10.xyz cc-pvdz 1 8
```

`.cargo/config.toml` sets `+fma`, which `fb-integrals-host` requires.
`Cargo.lock` is not tracked, as in the other experimental crates.
