# rust/one_electron_combined — S, T and V from one pass, on the host

The overlap S, the kinetic energy T and the nuclear attraction V of a
basis from one function call, `one_electron_into(basis, charges, s, t, v)`,
on rayon's threads: plain Rust, no GPU. It asks whether the three host
integrals of `rust/integrals/host` should be one, since a primitive pair's
data feeds all three. **It works and it is not faster**: within a few
percent of the three calls in turn, either way.

## How

`fb-integrals-host` builds S and T directly in the solid harmonics
(Hobson's theorem, one rayon task per center) and V by McMurchie-Davidson
(one task per pair of centers). Here V's loop builds all three.

V's two-center Hermite expansion `E^(ij)_t` of a primitive pair already
holds the pair's Cartesian overlap: per axis,
`s_ij = E^(ij)_0 sqrt(pi / p) exp(-mu X²)`. Run two orders further in the
ket it gives the kinetic energy too,
`t_ij = b (2j + 1) s_ij - 2 b² s_i(j+2) - j (j - 1) s_i(j-2) / 2`. So each
primitive pair's `E` is expanded once, to `lb + 2`, and serves V, S and T.
The three contracted Cartesian blocks are turned spherical the same way,
through the harmonic blocks' nonzeros, before they are written, as the
three-center kernels do.

V is screened by its own bound and S and T by the host T's,
`mu |A - B|² >= 40 + 4 (la + lb + 2)`; a primitive pair either keeps is
expanded.

`src/lib.rs` down to `shell_pairs` is copied from
`rust/integrals/host/src/v_potential_en.rs`. `src/boys.rs` and
`src/boys/boys_series.rs` are symlinks to that crate's Boys function,
which it does not export.

## Checked

`cargo test --release`: against `fb-integrals-host`, which is held to
PySCF, on water (STO-3G, cc-pVDZ), CO (cc-pVTZ) and gly5 (cc-pVDZ). V is
the host's bit for bit, since its arithmetic is the host's operation for
operation. S and T are within `1e-13` of the matrix's largest element
(another route to the same integrals). On gly10 the binary prints the
same: `max |S - S_host|` 1.9e-14, `max |T - T_host|` 1.7e-13 against a
largest element of 29.2, V bit for bit.

## Measured (2026-11-29)

Ryzen 9 5900X (12 cores, 24 threads, shared), release build with `+fma`,
best of 5 runs on one thread and 20 on more. gly10 is
`rust/tests/data/gly10.xyz`, 73 atoms.

| Basis | Threads | S | T | V | S, T, V in turn | Combined | Combined / in turn |
|---|---|---|---|---|---|---|---|
| cc-pVDZ (734 AOs) | 1 | 4.6 ms | 6.4 ms | 178 ms | 189 ms | 175 ms | 0.93 |
| | 8 | 0.75 ms | 0.97 ms | 32.2 ms | 34.1 ms | 32.6 ms | 0.96 |
| | 24 | 0.58 ms | 0.70 ms | 25.1 ms | 26.6 ms | 25.6 ms | 0.96 |
| cc-pVTZ (1678 AOs) | 1 | 20.1 ms | 27.7 ms | 578 ms | 622 ms | 611 ms | 0.98 |
| | 8 | 2.8 ms | 3.8 ms | 100 ms | 108 ms | 112 ms | 1.04 |
| | 24 | 2.1 ms | 2.5 ms | 80.4 ms | 85.6 ms | 90.6 ms | 1.06 |

- **Sharing `E` saves little.** In cc-pVTZ on one thread S and T cost
  about 33 ms on top of V, against 48 ms for the two host calls and 36 ms
  for the joint S and T pass that `cb30cc80` measured. The Cartesian route
  gives back most of what the shared tables save, more so at higher
  momentum.
- **The serial copy grows.** Each task returns its blocks and one serial
  pass copies them into the triangles. With three triangles that pass is
  8.3 ms of the 90 ms in cc-pVTZ on 24 threads (timed once, with the code
  since removed), which is why the combined call loses there.
- **V is about 93% of the total**, and nothing here touches its
  per-nucleus work.
- Not measured: tasks writing their rows in place instead of the copy,
  which would likely bring the threaded cc-pVTZ case to about even;
  anything larger than gly10.

So one function for S, T and V costs nothing and buys nothing in time. It
is a reason to merge the overlap and core-Hamiltonian steps only if one
step is wanted for its own sake.

## Build and run

The toolchain is the image's `/opt/rust`. `Cargo.lock` is not tracked, as
in the sibling directories. Cargo is run by hand from this directory,
whose `.cargo/config.toml` sets `+fma`.

```bash
cargo test --release
cargo run --release -- ../../../rust/tests/data/gly10.xyz cc-pvtz 1 8 24
```
