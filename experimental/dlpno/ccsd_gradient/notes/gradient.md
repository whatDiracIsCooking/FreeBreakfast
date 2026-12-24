# gradient — the DLPNO-CCSD correlation gradient, against both gates

`src/gradient.rs` (#6227), checked by `tests/gradient.rs`. The method is
`../../README.md`, "The CCSD gradient"; every step is another module's, and
this one is their order.

## The surface

| Item | What |
|---|---|
| `gradient(molecule, thresholds)` | one SCF and one `classify`, the choices they make, and the gradient there |
| `Choices { kept, dropped }` | `frozen`'s choices and `crude`'s; `capture`, `of` pairs already classified, and `energy`, what the gradient is the derivative of |
| `frozen_gradient(molecule, choices, reference, response)` | the same at captured choices and any converged DF-RHF there |
| `geometry_gradient(molecule, reference, integrals, origin, adjoint)` | from any `FrozenAdjoint` to `dE/dx`, the orbitals relaxed |
| `Gradient` | `energy` in its four parts, `total`, `geometry` with `terms()` by name, the three solves' iterations, `diagnostics` a pair, `gaps()`, `seconds` a stage |

To leave a response out, `pairs::Response`; to leave `ΔE_crude` out, empty
`choices.dropped.pairs`. Only the default `Response` gives an energy's
derivative.

## The order

1. `frozen`'s two stages, the amplitudes to 1e-12.
2. `lambda::solve`, `pairs::pairs_adjoint`, `orbitals::orbitals_adjoint`.
3. `crude::crude_adjoint`, added element by element: the integrals' adjoints
   meet the geometry once.
4. `../mp2_gradient`'s `explicit_gradient`, `relax` and `fock_gradient`, as
   they stand.

## Decisions

- **The orbitals are an argument of `frozen_gradient`.** `gradient` takes the
  pipeline's own SCF, whose residual of 1e-9 gate 1 does not see; gate 2 is a
  difference over SCFs converged to 1e-12, so its gradient is taken at one.
- **The geometry's step is a function of its own**, so that the dropped pairs
  alone, which no amplitude enters, are checked through it.
- **Two Fock contractions**, `F̄_ao`'s and the response's, for the term table,
  as in `../mp2_gradient`.
- **The multipliers stop at 1e-12**, as the amplitudes do. `pairs` refuses
  what is not converged: with λ left at zero h2o_dimer is an error, an
  asymmetry of about 0.2.

## Results

Eh/bohr; bars 1e-7, the sum rule's 1e-8. Gate 1 is the largest of `3N`
components, gate 2 the larger of two seeded directions, step 1e-3 bohr.

| | Gate 1 | Gate 2 | Sum rule |
|---|---|---|---|
| h2o, zero thresholds | 5.8e-11 | | 3.7e-16 |
| h2o_dimer, zero thresholds | 8.5e-11 | | 1.8e-15 |
| h2o_dimer, defaults | | 3.3e-12 | 1.2e-15 |
| h2o_dimer, `t_cut_pairs` = 1e-3 | | 3.7e-12 | 1.1e-15 |
| butane, defaults | | 7.6e-12 | 2.2e-15 |
| the dropped pairs of the fourth row alone | | 3.1e-12 | 1.4e-17 |

**What gate 2 sees.** h2o_dimer at `t_cut_pairs` = 1e-3, where every class of
pair is there, with one part left out: the change along the more sensitive of
the two directions, and of the largest component.

| Left out | along a direction | largest component |
|---|---|---|
| the PNO response, singles spaces' included | 1.1e-4 | 1.4e-4 |
| the singles spaces' alone | 2.1e-5 | 3.3e-5 |
| the weak pairs' multipliers | 3.8e-5 | 1.2e-4 |
| `ΔE_crude` | 5.9e-5 | 2.6e-4 |

At zero thresholds none of the four exists, so gate 1 checks none.

**The solves.** Updates of t, of λ, and z-vector Fock builds; the smallest
occupation gaps over the pairs and over the singles spaces.

| | t | λ | z | pair gap | singles gap |
|---|---|---|---|---|---|
| h2o, zero thresholds | 25 | 26 | 12 | | |
| h2o_dimer, zero thresholds | 32 | 33 | 14 | | |
| h2o_dimer, defaults | 27 | 29 | 14 | 3.9e-8 | 5.9e-9 |
| h2o_dimer, `t_cut_pairs` = 1e-3 | 27 | 29 | 14 | 5.3e-8 | 5.9e-9 |
| butane, defaults | 20 | 22 | 13 | 2.5e-8 | 1.4e-9 |

**Wall time**, butane at the defaults, three rayon threads on a 4-core cloud
host with small jobs beside: the frozen energy 10.8 s, the multipliers 17.5 s,
the pair stage backwards 5.4 s, the rest 6.1 s, 39.8 s in all.
