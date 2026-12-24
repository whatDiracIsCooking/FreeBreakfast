# goldens — the canonical DF-CCSD correlation gradient

`src/goldens.rs` (#6198) reads what `reference/gradients.py` writes, checked
by `tests/goldens.rs`; `reference/data/README.md` is the files' layout. It
is what the gradient is held to at zero thresholds on h2o and h2o_dimer.
Butane's gates nothing: #6229 measures the truncation error against it.

PySCF has no DF-CCSD gradient: its `grad.ccsd` contracts the four-center
integrals' derivatives (`docs/ccsd_gradient.md`, "The reference"). So the
golden is a difference of the energy, `../mp2_gradient`'s way:

    f' = (f(−2h) − 8 f(−h) + 8 f(h) − f(2h)) / 12h,   h = 5e-3 bohr

at every Cartesian coordinate, of `../ccsd/reference/ccsd.py`'s energy.

## The bars

- **The translation sum rule, 1e-8 Eh/bohr.** Each energy is converged to
  1e-11 Eh, the stencil's weights sum to 3/2 in magnitude over h, and
  1e-11 × 1.5 / 5e-3 = 3e-9 a coordinate.
- **h2o against the analytic gradient, 1e-7 Eh/bohr**, the MP2 golden's own
  bar for the stencil's truncation, `h⁴ f⁽⁵⁾ / 30`. The analytic one is
  `steps/tests/data/ccsd_gradient_dense.py`'s: its own SCF, its own
  amplitudes, Λ and Z-vector, less PySCF's DF-RHF gradient. It shares the
  integral library with the difference and no equation.
- **The reference energies against `../ccsd`'s goldens, 1e-8 Eh.** Those run
  on the committed SCF and stop at 1e-10 in the energy.
- **The centre, 1e-8 Eh.** The four energies of a coordinate extrapolate to
  the reference energy, so a coordinate computed at another geometry shows.

The generator holds more: each point's DF-MP2 energy to
`../mp2_gradient`'s golden's at the same point, 1e-9, and at the reference
geometry every fitted integral class to `ccsd.py`'s own fit.

## Decisions

- **PySCF's DIIS, with its error matrix scaled** (`scaled_diis`). PySCF
  drops the matrix's eigenvalues under an absolute 1e-14, so once the
  amplitudes' change is below 1e-7 it stops extrapolating. Reaching 1e-9
  then took water 27 iterations and butane 33; scaled, 14 and 17. The
  coefficients do not depend on the scale, and neither threshold changed.
- **Each CCSD starts from its own MP2 amplitudes**, not the reference
  geometry's. The latter saves one to three of water's 14 iterations, but
  approaches the solution from the reference's side: the error left is odd
  in the displacement and the stencil keeps it, where the plain start's is
  nearly the same at all four points and cancels. On h2o, both at the same
  thresholds:

  | start | iterations | largest error of an energy | sum rule | against the analytic |
  |---|---|---|---|---|
  | the reference's amplitudes, rotated | 11–13 | 9.6e-12 | 2.5e-9 | 1.1e-9 |
  | MP2's | 14 | 2.3e-12 | 9.8e-13 | 7.7e-12 |

  The SCF does start from the reference's density, as the MP2 golden's
  does; that is the 6e-11 left in the table below, which the MP2 gradients
  have too. The rows above started the SCF as the CCSD.
- **No symmetry used.** Water and butane have some; every coordinate is
  computed, so the sum rule is a check of each.

## What the tests show

| | h2o | h2o_dimer | butane | bar |
|---|---|---|---|---|
| largest component | 2.77e-2 | 2.37e-2 | 7.46e-3 | |
| translation sum rule | 5.7e-11 | 5.7e-11 | 5.7e-11 | 1e-8 |
| against the analytic gradient | 5.9e-11 | | | 1e-7 |
| reference energy against `../ccsd`'s | 6.7e-10 | 6.9e-11 | 9.1e-11 | 1e-8 |
| the stencil's centre against the reference energy | 6.0e-12 | 7.7e-12 | 8.3e-12 | 1e-8 |

The bars catch what they are for. PySCF's own DIIS with the amplitudes
started at the reference's gave h2o a sum rule of 1.4e-8; the two-point
stencil on the same energies gives 1.9e-8.

Host time, a cloud box of 4 cores shared with other builds, two workers of
one thread: 20 s, 73 s and 58 min. One butane energy is 48 s.
