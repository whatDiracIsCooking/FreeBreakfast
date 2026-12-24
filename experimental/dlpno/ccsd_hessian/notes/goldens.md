# goldens — the canonical DF-CCSD Hessian and frequencies

`src/goldens.rs` (#6574) reads what `reference/hessian.py` writes, checked by
`tests/goldens.rs`; `reference/data/README.md` is the files' layout. It is
what the Hessian is held to at zero thresholds, and the frequencies with it.

Each column is the four-point difference, h = 1e-3 bohr, of a dense analytic
DF-CCSD gradient, so the golden rests on no analytic second derivative. The
step, the stencil, the SCF and the bars are `../../mp2_hessian/reference`'s,
imported.

## Decisions

- **The dense gradient stops tighter here than in its own script**: the
  amplitudes at a change of 1e-11 as a norm and 1e-12 Eh, the multipliers at
  1e-12 an element, where the script's are 1e-10, 1e-11 and 1e-11. The
  difference divides what is left by the step. The three are the script's
  module constants, set in each worker.
- **The starts are the ones `../../ccsd_gradient/notes/goldens.md` measured**:
  the SCF from the reference geometry's density, the CCSD from its own MP2
  amplitudes.
- **`optimize=True` is given room for an intermediate.** NumPy bounds one at
  the largest operand, which leaves the ladder `Σ t (ac|bd)` one loop over
  seven indices: 25 s an iteration on h2o_dimer. With `(ac|bd)` made first it
  is 0.02 s. The generator replaces `np.einsum` for its own process; the
  dense script is not changed.
- **The frequencies come from the same run**, by
  `../../mp2_hessian/reference/frequencies.py`'s own function pointed at these
  files.
- **The gradient at the reference geometry is in the file**, so that a test
  that reads files alone holds what was differenced to a difference of
  energies.

## What the tests show

| | h2o | h2o_dimer | bar |
|---|---|---|---|
| largest element, Eh/bohr² | 3.0e-2 | 2.8e-2 | |
| asymmetry, Eh/bohr² | 1.4e-9 | 2.1e-9 | 1e-7 |
| translation sum rule, either index, Eh/bohr² | 2.0e-9 | 2.3e-9 | 1e-7 |
| the gradient against `../../ccsd_gradient`'s golden, Eh/bohr | 5.9e-11 | 7.9e-11 | 1e-9 |
| largest shift of a frequency from DF-RHF's, cm⁻¹ | 149.9 | 733.7 | |

`--check` ran in full, both molecules, on the machine that wrote the files:
every number came back exactly, in 26 minutes with one worker.
