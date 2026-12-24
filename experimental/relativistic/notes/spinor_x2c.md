# spinor_x2c — the two-component X2C core Hamiltonian (#6164)

`src/spinor_x2c.rs` is `x2c`'s one-electron Hamiltonian with the spin-orbit
term of `W = (σ·p) V (σ·p)` kept in the decoupling: `h` is a `2n × 2n`
complex Hermitian matrix over the contracted functions, PySCF's
`scf.GHF(mol).x2c1e().get_hcore()`, for point and Gaussian nuclei. The
module doc settles the two-component matrix convention.

## What was built

- The convention's helpers: `spin_diagonal`, `spin_block`, `add_spin_orbit`
  (`(i/2) Σ σ_k ⊗ h^k`), `contract`, `time_reversed`.
- `integrals(basis, molecule, model) -> Integrals`: S, T, V, `p·Vp` and the
  three `(pV×p)_k`, the last two from one pass.
- `decouple(integrals, c) -> SpinorX2c`: the `4N` complex pencil in `x2c`'s
  variables `(C_L, C_S − C_L)`, its `X`, `R` and `h`, uncontracted.
- `transformed(integrals, x, r, c)`: `h` of any `X` and `R`; `decouple`'s own
  last step, so atoms' blocks put on the diagonal go through the same code.
- `spinor_core_hamiltonian(stamp, molecule, c, model)`: all of it, contracted.

## X and R without an inverse root of S

`x2c` solves `X C_L = C_S` and forms `S^{∓1/2}`. Here the eigenvectors give
both directly. Normalized by the metric, `C_L† S̃ C_L = 1`, and with
`B = S^{1/2} C_L`, `M = S^{−1/2} S̃ S^{−1/2} = (B B†)⁻¹`, so
`M^{−1/2} = (B B†)^{1/2} = B (B† B)^{−1/2} B†` and, with `G = C_L† S C_L`,

```
R = S^{−1/2} M^{−1/2} S^{1/2} = C_L G^{−1/2} C_L† S
C_L⁻¹ = G⁻¹ C_L† S,   X = 1 + (C_S − C_L) G⁻¹ C_L† S
```

exactly. `G = 1 − C_S† T C_S / 2c²` is well conditioned whatever `cond(S)`
is. Over the heavy sets that matters: `cond(S)` of the uncontracted
x2c-SVPall-2c is 6.6e8 for HI and 4.2e12 for TlH (cc-pVDZ: water 3.0e2, HBr
8.5e2). With `x2c`'s formulas HI's `h` was 2.7e-11 of its largest element
off PySCF, with these 2.1e-12.

**The time-reversal-even part.** `X` and `R` commute with `Θ = −iσ_y K`
exactly, since the pencil does. The eigensolver knows nothing of it, and
rounding breaks the symmetry by about `ε · cond(S)`: before the projection
HI's contracted `h` was off its own time reversal by 2.5e-12 and TlH's by
1.7e-8. So `decouple` replaces each of `X` and `R` by
`(M + Θ M Θ⁻¹)/2`. The even matrices are closed under products, so
`transformed`'s `h` is even to rounding with nothing done to `h` itself.
That makes the time-reversal check below a check of `transformed`, `contract`
and the integrals' structure, not of the eigensolver; the comparison with
PySCF checks that.

## The checks and the bars

`tests/spinor_x2c.rs`; errors are of the largest element of the reference.

| Check | Bar | water | HBr | HI | HI, Gaussian |
|-------|-----|-------|-----|----|--------------|
| `h` vs PySCF | 1e-8 | 8.5e-13 | 1.8e-13 | 2.0e-12 | 1.7e-12 |
| `pV×p = 0`: `h` vs `1 ⊗ h` of `x2c`, uncontracted | 1e-10 | 2.9e-15 | 1.9e-14 | 2.2e-12 | 3.8e-12 |
| the same, contracted | 1e-10 | 2.3e-15 | 2.2e-14 | 1.6e-11 | 3.5e-11 |
| `h` vs `Θ h Θ⁻¹`, the larger of uncontracted and contracted | 1e-12 | 2.4e-16 | 1.8e-16 | 5.0e-16 | 9.2e-16 |
| `h` vs `h†`, the same | 1e-12 | 1.3e-16 | 2.4e-16 | 2.8e-16 | 5.4e-16 |
| `c × 100`: the spin-dependent part vs `add_spin_orbit` of `x2c_soc`, contracted | `max T/c²` | 3.5e-5 (9.4e-5) | 6.6e-6 (5.1e-3) | 4.3e-4 (1.6e-2) | not run |

Water and HBr are in cc-pVDZ, HI in x2c-SVPall-2c.

## The limit

The last row fixes the factor 1/2 and the signs of `add_spin_orbit` against
the first-order operator. The error falls as `1/c²` as it should: water,
contracted, 3.0e-4 at c, 3.0e-6 at `c × 10`, 3.3e-7 at `c × 30`. At
`c × 100` it is rounding: the spin-dependent part is 5.0e-8 hartree there,
beside an uncontracted `h` of 1.1e4. The eigensolver must keep digits far
below its matrix's norm, `2c² = 3.8e8`; given the matrix with the large end
last it did not (1.4e-4 for water and 5.9e-3 for HBr, both over the bar), so
`generalized_vectors` hands it over reversed. At the physical c the order
makes no difference. An atom-by-atom check of the same limit has the same
floor.

## TlH

94 functions, N = 240 uncontracted, so a complex problem of dimension 960
(x2c-SVPall's would be the 756 of the issue: N = 189). `h` is 7.1e-9 of its
largest element (3.7e3 hartree) off PySCF; the whole Hamiltonian takes 1.3 s
to 1.9 s in debug, PySCF 1.1 to 2.9 s.

The error is the set's conditioning, not either program's: PySCF's own `h`
moves by 5.4e-9 to 9.7e-9 (eight draws) when its S, T, V and W are multiplied
by `1 + δ`, `|δ|` up to 1.1e-16 or 1.1e-15, and it is 3.3e-9 off its own time
reversal; the same draws move HI's by 1.3e-13 to 2.6e-13. In absolute terms
TlH's elements are good to some 1e-5 hartree, so a comparison to 1e-8 hartree
with PySCF in this set is out of reach for it. The test is `#[ignore]`d and
has no bar: `cargo test --locked --test spinor_x2c -- --ignored --nocapture`.

## Runs

The cloud container. `reference/spinor_x2c.py` (`OMP_NUM_THREADS=2`): 21 s
for the five cases on the first run, start-up included; a rerun rewrote every
file byte for byte. `cargo test --locked --test
spinor_x2c` (debug, `RAYON_NUM_THREADS=2`): about 5 s, one test at a time.
