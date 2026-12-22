# The RASCI and RASSCF energies: what was measured

The measurements of the RASSCF energy's loop, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`rasscf.md`](../rasscf.md) carried it on
2026-12-22 at daffb47fd, its card, commit and its run's date named in
it where the page named them.

## Measured

The RASSCF's macro iterations, Hessian products and J/K passes on the
examples' cases (`examples/rasscf.toml` and `rasscf_sa.toml`, ammonia
with two N–H bonds stretched, 6-31G over cc-pVDZ-JKFIT, `ras = [1, 2,
1]` at one hole and one electron, `conv_tol_grad` 1e-9, from the RHF),
beside the CASSCF's over the same four active orbitals, CAS(4, 4), at the
same tolerances; one run each, CUDA, one RTX A6000:

| Case | Method | Macro iterations | Hessian products | J/K passes | Energy (hartree) |
|---|---|---|---|---|---|
| State-specific | RASSCF | 9 | 97 | 237 | −56.0333986390 |
| State-specific | CASSCF | 7 | 34 | 101 | −56.0344453607 |
| Two roots at [0.5, 0.5] | RASSCF | 24 | 334 | 784 | −55.9311303606 |
| Two roots at [0.5, 0.5] | CASSCF | 10 | 63 | 170 | −55.9327601403 |

The RASSCF's roots are the reference's minima within 1e-10 hartree. Its
loop takes two to five times the CASSCF's products: the active–active
pairs add rotations the CASSCF's κ leaves out, and the restriction makes
the energy depend on them, so the step and its CI response have more to
converge. A restart from a run's own files takes the loop's fewest macro
iterations, two.

## Dynamic weights: the macro iterations

2026-12-22, one RTX A6000, CUDA, on daffb47fd with #3479's change:
`fb-mcscf`'s `solve` over `nh3_str2_631g_ras121_sa2` (the two roots
above) from the SCF's orbitals at `conv_tol_grad` 1e-9
(`solve_ras_device.rs`, `dw_solve_ras_device.rs`):

| Weights | Macro iterations | Hessian products | J/K passes |
|---|---|---|---|
| Fixed, [0.5, 0.5] | 24 | 334 | 784 |
| β = 3 Eh⁻¹, w → (0.564, 0.436) | 25 | 313 | 767 |
| β = 5 Eh⁻¹, w → (0.709, 0.291) | 17 | 195 | 489 |

At β = 5 the loop reached a fixed point other than the reference
generator's ([`rasscf.md`](../rasscf.md), "The references"), so that row
counts a route, not a reference's solve.
