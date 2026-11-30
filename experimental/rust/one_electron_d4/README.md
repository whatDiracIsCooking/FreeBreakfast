# rust/one_electron_d4 — d⁴S, d⁴T, d⁴V, d⁴μ and d⁴Q on the host

The analytic fourth nuclear derivatives of the five one-electron tensors:
the overlap, the kinetic energy, the nuclear attraction, the dipole and
the quadrupole. Each one is contracted with a caller's matrix, on rayon's
threads. Plain Rust, no GPU, no CMake. It is
[`one_electron_d3`](../one_electron_d3/README.md) one order up.

| Function | Returns |
|---|---|
| `overlap_fourth(basis, m)` | `Σ M d⁴S/dR dR' dR'' dR'''`, `(3 n_atom)⁴` |
| `kinetic_fourth(basis, m)` | `Σ M d⁴T/dR dR' dR'' dR'''`, the same shape |
| `potential_fourth(basis, charges, m)` | `Σ M d⁴V/dR dR' dR'' dR'''`, the same shape, the nuclei's own motion included |
| `dipole_fourth(basis, origin, m)` | `Σ M d⁴μ_c/dR dR' dR'' dR'''`, `× 3`, component `c` last |
| `quadrupole_fourth(basis, origin, m)` | `Σ M d⁴Q_cd/dR dR' dR'' dR'''`, `× 6`, component `q` last, `q` = xx, xy, xz, yy, yz, zz |

With `r = 3 atom + axis` for each of the four coordinates and
`N = 3 n_atom`, component `c` of `nc` is at
`[(((r1 N + r2) N + r3) N + r4) nc + c]`. Every tensor is the full
hypercube, symmetric under every exchange of its four coordinates, all
orders written. `m` is spherical, `nao_sphe²` column-major. It need not
be symmetric: each tensor is, so only `(M + Mᵀ) / 2` reaches it. The
basis is placed `primitive_normalized()`, as `fb-integrals-host`'s. The
moments are those of the position operator, `<m| (r − O)_c |n>` with no
charge, about an origin that stays put, and the quadrupole is the plain
second moment, not traceless. `moments_fourth` takes any list of
Cartesian powers; the two multipole functions are it with the dipole's
and the quadrupole's.

## How

The shells and each shell pair's Cartesian block of `m` are the
gradients': `src/shell.rs` and `src/hermite.rs` are symlinks to
`one_electron_gradients`' files, and `src/boys.rs` to
`fb-integrals-host`'s.

A primitive's axis factor differentiates by its own centre into the
factors one power up and one down. A fourth derivative applies that rule
four times, so each axis factor is read up to four powers up on the bra,
on the ket, or split between them. `src/fourth.rs` holds the fifteen
kinds of an axis factor (every bra and ket count summing to at most
four) and the 126 distinct fourth derivatives of a two-centre integral:
the multisets of four out of its six coordinates.

- **S and T** are translationally invariant, so the ket's derivative is
  the bra's negated. Only the bra's fifteen fourth derivatives are summed
  per shell pair. They fill all sixteen atom blocks of the pair, each
  with the sign of how many derivatives moved to the ket, and pairs on
  one atom are skipped.
- **V** uses McMurchie-Davidson with the Hermite expansion four orders
  up on each side. Per primitive pair, the matrix is contracted into
  Hermite space once for each of the 126 fourth derivatives. Each nucleus
  then costs its `R_tuv` and 126 dot products over
  `t + u + v ≤ la + lb + 4`. The 126 numbers are kept by the bra's atom,
  the ket's atom and the nucleus. The operator moves with its nucleus, so
  by translation its derivative is minus the bra's and the ket's
  together: each triple of atoms then carries its 126 numbers to the `9⁴`
  entries over the three centres' coordinates, in a second rayon pass
  over the tensor's first atom.
- **The moments** are not translationally invariant, since the origin
  stays put. All 126 fourth derivatives are summed for each component,
  and one-atom pairs count.

**Memory.** The answer is `(3 n_atom)⁴` numbers per component, and that
is the limit on the molecule: 1.35 GB for gly5 (38 atoms), 8.1 GB for
its quadrupole, 18 GB for gly10's scalar tensors. Beside it, S, T and
the moments keep each shell pair's own numbers (15, or 126 per
component) from the parallel loop and fill the tensor serially; V keeps
`n_atom³ × 126` numbers per rayon thread (55 MB at gly5), not a tensor
per thread as `one_electron_d3` does.

## Checked

`cargo test --release`, 8 threads, on the skew water of the gradients'
tests, in cc-pVDZ and in cc-pVTZ (f on O). Each matrix is a fixed
non-symmetric one. Nothing else checks this crate: no gate fires for
`experimental/`.

- Each tensor is checked against a central difference (h = 1e-4 bohr) of
  `one_electron_d3`'s analytic third derivative, which is itself checked
  against differences of the analytic Hessian. The worst errors are d⁴S
  1.5e-7, d⁴T 9.3e-7, d⁴V 1.0e-6, d⁴μ 1.4e-7 and d⁴Q 2.3e-7, all in
  cc-pVTZ.
- Each tensor is unchanged when two neighbouring coordinates are
  exchanged, and the three such exchanges generate every order: exactly
  for S, T and the moments, to 1.8e-12 for V.
- Translation sum rules. S, T and V summed over the fourth atom are
  zero: below 2e-14 for S and T, 9.1e-12 for V. A moment summed over the
  fourth atom along `n` is `e_n` times the third derivative of the moment
  one power of `n` down, so the dipole's sum is the overlap's third
  derivative and the quadrupole's is the dipole's. Both hold to 3.8e-12.

## Measured (2026-11-30)

Ryzen 9 5900X (12 cores, 24 threads, shared), release build with `+fma`,
best of three runs, cc-pVDZ, the main checkout's `.temp/gly/gly5.xyz`
(38 atoms, nao 379), contracted with a dense symmetric matrix.

| threads | d⁴S | d⁴T | d⁴V | d⁴μ | d⁴Q |
|---|---|---|---|---|---|
| 1 | 526 ms | 946 ms | 99.2 s | 4.23 s | 8.29 s |
| 8 | 272 ms | 322 ms | 13.2 s | 743 ms | 1.27 s |

d⁴V is the whole cost, 3.1× its third derivative on one thread and 2.3×
on eight: 126 dot products per nucleus where the third has 56, over a
Hermite range one order longer. It scales 7.5× on 8 threads, better than
the third's 5.4×, since the per-thread numbers are small and the fill of
the tensor is parallel. S and T scale only 2 to 3×: their time is the
serial fill of a 1.35 GB tensor, not the integrals. Nothing here was
tuned: the fifteen kinds of each axis factor are rebuilt by recursion
per primitive pair.

## Build and run

```sh
cd experimental/rust/one_electron_d4
RAYON_NUM_THREADS=8 cargo test --release
cargo run --release -- ../../../.temp/gly/gly5.xyz cc-pvdz 1 8
```

`.cargo/config.toml` sets `+fma`, which `fb-integrals-host` requires.
`Cargo.lock` is not tracked, as in the other experimental crates.
