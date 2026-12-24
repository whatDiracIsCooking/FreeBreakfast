# spinor_dlu — the two-component X2C atom by atom, screened (#6171)

`src/spinor_dlu.rs` is `spinor_x2c`'s Hamiltonian with each isolated atom's
own two-component `X_A` and `R_A` on the diagonal, as `dlu` is `x2c`'s, and
the X2C-AMFI blocks that screen its spin-orbit part.

## What was built

- `spinor_dlu_parts(stamp, molecule, c, model) -> SpinorDlu`: per element one
  `spinor_x2c::decouple` of the one-atom molecule, the atom at the origin, so
  `X_A` and `R_A` are the same bits at every geometry (#6176); `X` and `R` put
  together over the molecule's uncontracted set, the molecule's integrals, and `h` by
  `spinor_x2c::transformed`. The `Uncontraction`, integrals, `X` and `R` stay
  on the struct for the gradient (#6176).
- `SpinorDlu::core_hamiltonian()`: the bare `h`, contracted.
- `screening(stamp, molecule, c, density) -> [h2e^x, h2e^y, h2e^z]`: each
  atom's `x2c_amfi::block` at its block of `density` on the diagonal, real,
  contracted.
- `SpinorDlu::screened(&h2e)`: the bare `h` plus `(i/2) Σ σ_k ⊗ h2e^k`.

The caller gives the density, normally `fb_stamps::sad_density`'s. `X_A`,
`R_A` and the screening depend on no geometry, so one `screening` serves a
whole scan. Only the spin-orbit part of the two-electron picture change is
added; the scalar part (`amf_x2c`) is not. The blocks fold with the spin-free
atomic `X` and `R`, `x2c_amfi`'s definition, not with the two-component ones.

## The checks and the bars

`tests/spinor_dlu.rs`, against `reference/spinor_dlu.py`: PySCF's
`_spin_orbital_atomic_1e_x` and, per isolated atom, `_get_r`, assembled in
numpy; the screening `reference/x2c_amfi.py`'s blocks at the baked SAD
stamps. Errors are of the largest element; water and HBr in cc-pVDZ, HI in
x2c-SVPall-2c.

| Check | Bar | water | HBr | HI |
|-------|-----|-------|-----|----|
| `h` vs numpy | 1e-8 | 8.2e-15 | 7.0e-15 | 3.1e-12 |
| screened `h` vs numpy | 1e-8 | | 7.0e-15 | |
| the screening alone vs numpy, of its own largest (4.8e-2 hartree) | 1e-8 | | 1.1e-14 | |
| `c × 100`: spin-dependent part vs `x2c_soc`'s DLU operator | `max T/c²` | 9.1e-8 (9.4e-5) | 1.1e-6 (5.1e-3) | 3.4e-6 (1.6e-2) |
| `h` vs `h†`, bare and screened | 1e-12 | 3.4e-17 | 1.1e-16 | 2.3e-16 |
| `h` vs `Θ h Θ⁻¹`, bare and screened | 1e-12 | 5.4e-17 | 4.6e-17 | 4.6e-16 |

HI is checked bare only: its set has no baked stamp. For one atom (Br with a
point and a Gaussian nucleus, I) `h` is `spinor_x2c`'s to the last bit, since
the two take the same code path.

The time-reversal row holds because `decouple` keeps the even part of `X` and
`R` (`notes/spinor_x2c.md`). The `c × 100` row found a loss of digits there,
2.1e-2 on HBr, over the bar, and is why `spinor_x2c::positive_vectors` corrects
the eigensolver's subspace; the same note has the account.

## The size of the approximation

The largest element of the contracted `h` minus `spinor_x2c`'s molecular one:

| Molecule | difference (Eh) | largest element of `h` (Eh) |
|----------|-----------------|------------------------------|
| water | 6.1e-5 | 33.1 |
| HBr | 4.6e-4 | 619 |
| HI | 1.2e-3 | 1.48e3 |
| TlH (x2c-SVPall-2c) | 4.5e-3 | 3.66e3 |

What it does to energies and splittings is #6178's.

## Densities for the screening

In x2c-SVPall-2c `sad_density` has no baked stamp and runs the atomic SCF:
0.1 s for Br, 0.3 s for I, 0.8 s for Tl in the contracted set, and the block
0.1, 0.2 and 0.6 s (debug, 2 threads). Over the uncontracted set Br and I
converge, but **Tl does not**: `atomic_scf` stops at its 128 iterations, tolerance
1e-9. A calculation over uncontracted Tl has to bring a density of its own.

## Runs

The cloud container. `reference/spinor_dlu.py` (`OMP_NUM_THREADS=2`): water
1.2 s, HBr 2.8 s, HI 0.9 s; a rerun rewrote every file byte for byte.
`cargo test --locked --test spinor_dlu`: about 3 s in debug.
