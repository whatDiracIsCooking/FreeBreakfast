# heavy6 — the one-electron modules on TlH and AuH in x2c-SVPall (#6167)

No new module and no changed formula: `pvp`, `pvp_gradient`, `pvp_hessian`,
`x2c`, `dlu` and `dlu_gradient` run on TlH and AuH in x2c-SVPall with point
nuclei, whose heavy atoms carry f shells. None of the modules needed a fix. This continues `notes/heavy.md`'s tables, and answers
the question it left open ("The gradient's error").

`reference/heavy6.py` writes `heavy.py`'s quantities for the two, and `p·Vp`
and `pV×p` over the uncontracted set (their lower triangles).
`tests/heavy6.rs` holds the tree to it.

## The checks and the bars

All relative to the reference's (or the derivative's) largest element.

| Check | Bar | TlH | AuH |
|-------|-----|-----|-----|
| `p·Vp` vs `int1e_pnucp`, uncontracted | 1e-10 | 1.4e-16 | 8.7e-16 |
| `pV×p` vs `int1e_pnucxp`, uncontracted | 1e-10 | 2.8e-13 | 1.3e-12 |
| `pvp_gradient`: `p·Vp` / `pV×p` vs the difference, contracted | 1e-7 | 4.0e-10 / 3.9e-12 | |
| `pvp_hessian`: `p·Vp` / `pV×p` vs the difference of the gradient, contracted | 1e-7 | 2.0e-9 / 2.9e-12 | |
| both's translation sums | 1e-10 | 8.9e-15 | |
| molecular X2C `h` vs `sfx2c1e` | 1e-8 | 3.6e-12 | 2.2e-12 |
| `AtomicX` vs `atom1e` | 1e-8 | 6.5e-12 | 2.3e-12 |
| `Dlu` vs `dlu.dlu_hcore` | 1e-8 | 5.8e-12 | 4.7e-12 |
| `dlu_gradient` vs the difference | 1e-7 | 3.7e-10 | 6.9e-11 |
| `Σ_A g_A = 0` | 1e-10 | 1.8e-13 | 2.8e-13 |

`n` / `N` are 67 / 189 for TlH and 71 / 191 for AuH; the molecular `h`'s
largest elements are 3.66e3 and 3.41e3 hartree. Every difference is central
at 1e-3 bohr with one Richardson level.

**The X2C bar's scale.** `cond(S)` of the uncontracted set is 1.05e8 for TlH
(Tl alone 1.04e8) and 1.79e7 for AuH, against HI's 5.2e5. `cond(S)` times
rounding is 2.3e-8 for TlH, over the bar, but `h` contracted sees little of
it: 3.6e-12 against HI's 1.7e-12.

**The `p·Vp` differences need their constant part left out.** Contracted
`p·Vp` reaches 4.9e8 hartree in Tl's own block (26 and 97 in the Tl–H and
H–H ones), and that block in Tl's own field moves rigidly. Its rounding over the step is all it adds: with it in, TlH's
gradient differs by 2.0e-5 and the Hessian by 2.0e-7. As in
`tests/pvp_gradient.rs`, the differences therefore take the blocks between the
atoms, and each diagonal block in the other nucleus's field only. The
analytic side is always the whole operator. H is moved along the three axes
for the gradient, and along one oblique direction for the product with the
Hessian; the heavy atom's columns are the sum rule's.

## The approximations' sizes (not gated)

As `notes/heavy.md`'s table, whose first two rows are repeated:

| Molecule | relativistic RHF shift | max \|Δh\| `AtomicX` (relative) | `Dlu` (relative) | ΔE `AtomicX` | ΔE `Dlu` | max \|Δg\| `Dlu` (relative) |
|----------|------|------|------|------|------|------|
| HBr | −46.334818 | 3.02e-4 (3.6e-7) | 3.02e-4 (3.6e-7) | −6.6e-8 | +2.78e-5 | 1.41e-7 (1.4e-8) |
| HI | −387.509274 | 1.15e-3 (7.8e-7) | 1.16e-3 (7.8e-7) | −1.32e-6 | +2.73e-5 | 3.34e-6 (2.9e-7) |
| TlH | −3928.671089 | 4.51e-3 (1.2e-6) | 4.53e-3 (1.2e-6) | −7.7e-7 | +9.0e-6 | 6.1e-8 (5.3e-9) |
| AuH | −3481.601087 | 6.74e-3 (2.0e-6) | 6.76e-3 (2.0e-6) | −1.63e-5 | +7.2e-6 | 3.47e-5 (1.9e-6) |

(hartree, hartree/bohr.) The SCFs here stop at 1e-9 hartree in the energy, not
`heavy.py`'s 1e-11. The error in `h` grows with Z; the energy's does not.
`x2c_gradient` agrees with PySCF's to 8.2e-10 (TlH) and 4.6e-10 (AuH). AuH's
gradient error is over a 1e-5 hartree/bohr tolerance.

## The gradient's error

The DLU gradient's error, 1.4e-7 on HBr, 3.3e-6 on HI, 6.1e-8 on TlH and
3.5e-5 on AuH, does not follow Z. It is the slope of the decoupling's energy
error along the bond, and that slope passes through zero close to HBr's and
TlH's bond lengths. At the fixed X2C RHF density,
`d/dr Σ D ⊙ (h − h_X2C)` in hartree/bohr, by blocks of `h` (X the heavy
atom), `gradient_error_along_the_bond`:

| `Dlu` | r (bohr) | X–X | X–H | H–H | sum |
|-------|---|-----|-----|-----|-----|
| HBr | 2.373 | +1.0e-7 | +1.33e-5 | −2.2e-6 | +1.12e-5 |
| | **2.673** | −4.5e-9 | +2.8e-6 | −2.6e-6 | +2.0e-7 |
| | 2.973 | −2.8e-8 | −7.7e-6 | −2.3e-6 | −1.00e-5 |
| HI | 2.741 | −1.7e-7 | +8.0e-6 | −3.5e-6 | +4.3e-6 |
| | **3.041** | −3.0e-7 | −1.1e-6 | −3.1e-6 | −4.5e-6 |
| | 3.341 | −1.4e-7 | −1.02e-5 | −2.5e-6 | −1.28e-5 |
| TlH | 3.234 | −1.4e-6 | +6.9e-6 | −2.6e-6 | +2.9e-6 |
| | **3.534** | +2.2e-7 | +2.0e-6 | −2.1e-6 | +1.7e-7 |
| | 3.834 | −1.4e-6 | −2.8e-6 | −1.6e-6 | −5.8e-6 |
| AuH | 2.580 | −1.1e-7 | +7.73e-5 | −4.3e-6 | +7.30e-5 |
| | **2.880** | −1.1e-6 | +5.19e-5 | −4.2e-6 | +4.66e-5 |
| | 3.180 | −7.7e-7 | +2.57e-5 | −3.6e-6 | +2.13e-5 |

(Bold: the experimental distance the other numbers are at. TlH's and AuH's
X–X entries are rounding of `h` over the step, of order 1e-6.)

- **HBr's 1.4e-7 is a cancellation.** The heavy atom–H block gives +2.8e-6 and
  the H–H block −2.6e-6. Three tenths of a bohr to either side the sum is
  ±1e-5, as large as HI's. TlH's 6e-8 is the same cancellation, +2.0e-6
  against −2.1e-6.
- **HI has no such cancellation.** Its zero is near 2.89 bohr (linear between the
  first two rows), 0.15 bohr inside its bond length, so the X–H term there no
  longer offsets the H–H one.
- **AuH is worse for a reason of its own.** The X–H term is 5e-5 at r_e and
  has not changed sign by 3.18 bohr. Its bond is 0.65 bohr shorter than TlH's.
- **Most of it is the atoms' own `R`.** `AtomicX`, which keeps the molecule's
  `R`, has 3.9e-7 (HBr), 8.1e-7 (HI) and 1.12e-5 (AuH) at the bold distances,
  one sign at all three distances; TlH's, 1.7e-6, is at the rounding.

So a DLU gradient error quoted at one geometry of a hydride says little. The
figure to plan with is its size away from the zero: about 1e-5 hartree/bohr
for HBr, HI and TlH, and 5e-5 for AuH. Not tested: other bonds than to H, and
the density's own response, which is held fixed here.

## Runs

The cloud container, 2 threads. `reference/heavy6.py`: 7.0 s for TlH and
7.1 s for AuH; a rerun rewrote every file byte for byte. `cargo test --locked
--test heavy6` in debug with `RAYON_NUM_THREADS=2`: 149 s for the seven tests
in parallel, on a machine whose four cores carried a load of 9 (the bar is 5
minutes). The `pvp_gradient` and `pvp_hessian` test is 146 s of it, a third
the four analytic derivatives.
