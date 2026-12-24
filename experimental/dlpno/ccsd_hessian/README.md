# dlpno/ccsd_hessian — the DLPNO-CCSD correlation Hessian, on the host

The analytic nuclear Hessian of `../ccsd`'s closed-shell DLPNO-CCSD
correlation energy (milestone 131), in plain Rust over the tree's
device-free crates. `../README.md`, "The CCSD Hessian", is the method: the
two first-order solves, each tangent, what is reused and the hazards.

**Decided.** The Hessian is the exact second derivative of
`../ccsd_gradient`'s **frozen** energy `E_CCSD + E_weak + ΔE_PNO +
ΔE_crude`: every map, class, count, rank and the dipoles' origin held at the
reference geometry, `f_cut` at 0, `ΔE_DIP` and the SCF energy left out; only
the frequencies add the DF-RHF Hessian. It is formed forward over reverse
through the Λ Lagrangian, one nuclear direction v at a time, with
`../mp2_hessian`'s tangents wherever the two methods share a stage. Two
gates: at zero thresholds, a finite difference of the canonical frozen-core
DF-CCSD gradient, from Python; at the defaults, a finite difference of
`../ccsd_gradient`'s gradient at the same frozen choices.

A cargo package of its own outside the workspace
(`fb-dlpno-ccsd-hessian`), so neither gate builds it: no GPU, no kernel
library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, this package's and its neighbours';
they need no Python.

## The modules

`src/lib.rs` declares every module of the milestone, each a file with one
line until its issue lands; then it has its own code, its test and its
`notes/<module>.md`.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `goldens` | the canonical frozen-core DF-CCSD Hessian and frequencies, by differences of the analytic gradient | symmetry and the translational sum rule; `../ccsd_gradient`'s golden gradient; `--check` | #6574 |
| `harness` | converged CCSD points along a direction, and the four-point difference of the frozen gradient | its stages against `frozen_gradient`; two steps' differences | #6575 |
| `spaces` | the overlaps, carries and Fock blocks of the spaces to first order, and their adjoints' tangent | exact stencils, seeded, input by input | #6576 |
| `blocks` | a pair's fitted blocks and an LMO's slab to first order in the symmetric K frame, and their adjoint's tangent | four-point differences of the K-contracted products and of the reverse, seeded | #6578 |
| `dress` | the T1 dressing and its Coulomb vector to first order, and the reverse's tangent | exact stencils, seeded, zero singles among the points | #6579 |
| `transform_vv` | the `(μ̃ ν̃\|K)` and `(i j\|K)` transformations to first order, both ways | exact stencils, seeded, at whole maps and cut ones | #6580 |
| `pno` | two cuts of one pair density to first order, and both cuts' adjoints' tangents | five-point differences of the frame-free products, seeded; two equal cuts are one | #6581 |
| `own_terms` | the ladder and the ring's exchange part, tangent and reverse tangent | exact stencils, seeded, at every strong pair | #6582 |
| `fock` | the one-index terms, the hole–hole ladder and `hole_fock`, tangent and reverse tangent | exact stencils, seeded, each step and the three composed | #6583 |
| `ring` | the ring terms' tangent, the couplings and a pair's parts | exact stencils, seeded, the linear and the quadratic part apart and together | #6584 |
| `ring_adjoint` | the tangent of the ring terms backwards | the same, of `ring_term_adjoint` and `parts_adjoint` | #6585 |
| `singles` | the singles residual, tangent and reverse tangent | exact stencils, seeded, each step and the two composed | #6586 |
| `energy` | the tangents of the strong pairs' energy partials, and of the weak pairs' amplitudes and multipliers | an exact stencil for the first, a six-point difference for the second, seeded | #6587 |
| `crude` | the dropped pairs' energy derivative to first order | four-point differences of `crude_adjoint`; zeros with no pair dropped | #6589 |
| `residual` | the whole residual's tangent, and its transpose's | four-point differences of `Equations::residual` and `residual::Point`, seeded, input by input | #6590 |
| `orbital_stage` | the orbital stage to first order, the three transformations | differences over displaced SCFs; the pairing with the adjoint | #6591 |
| `orbitals_adjoint` | the orbital stage backwards, to first order | differences at displaced points; `mp2_hessian`'s without the like-index sets | #6592 |
| `pair_stage` | the pair stage to first order, up to the residual's inputs | differences at displaced points; the pairing with the adjoint | #6593 |
| `amplitudes` | `t^v`, the first-order amplitude equations | differences of the re-solved t; the solve's own residual | #6594 |
| `lambda` | `λ^v`, the first-order multipliers, and their source alone | differences of the re-solved λ; the solve's own residual | #6595 |
| `pairs_adjoint` | the pair stage backwards, to first order | differences of `pairs::pairs_adjoint`, which a response left out fails | #6596 |
| `hessian_vector` | one direction, `H v`, its terms by name | the gate at the defaults; symmetry and the translations | #6597 |
| `hessian` | the whole matrix, and the frequencies with the DF-RHF Hessian | the gate at zero thresholds; frequencies against the golden's | #6598 |
| `interchange` | the whole matrix with no first-order multiplier solve | equality with `hessian` | #6599 |
| `src/bin/` | `dlpno_ccsd_hessian_study`: the frequencies against canonical, the thresholds, the cuts and the cost | run to completion in release | #6600 |

## Conventions

`../ccsd_gradient/README.md`, "Conventions", all of them (the pair stored
once, `eo` and `vo` apart once dressed, an overlap's adjoint one array a pair
of spaces, a space's Fock block whole), and `../mp2_hessian/README.md`'s:
`x_v` in code, `X^v` in prose, is X's derivative along v in X's own layout,
and a direction is `3N` numbers. Beside them:

- **A tangent sits beside the function it differentiates** and takes that
  function's results; it is never a second route to the function.
- **A function linear in an argument** has, as its tangent in that argument,
  the function itself with the argument replaced, as
  `mp2_hessian::transform`; no second body is written.
- **The K index of a fitted block** turns with the symmetric frame of
  `../README.md`, "The fitted blocks in the symmetric K frame". A check
  compares only products with K summed over.
- **`tests/common`** is `../ccsd_gradient/tests/common/mod.rs`, included by
  `#[path]`: its synthetic system, its stencil and its bar.

## Dependencies

Fixed by #6573 for the whole milestone: no later module edits
`Cargo.toml`, `Cargo.lock` or `src/lib.rs`. By path, `../ccsd`
(`fb-dlpno-ccsd`), `../ccsd_gradient` (`fb-dlpno-ccsd-gradient`), `../mp2`
(`fb-dlpno-mp2`), `../mp2_gradient` (`fb-dlpno-mp2-gradient`),
`../mp2_hessian` (`fb-dlpno-mp2-hessian`), `experimental/host_scf`
(`fb-host-scf`) and the device-free crates `fb-basis`, `fb-core`,
`fb-integrals-host` and `fb-io`; the rest are `../mp2_hessian`'s at its
versions, `proptest` for tests only. `Cargo.lock` is `../ccsd_gradient`'s
and `../mp2_hessian`'s together, which agree on every package, with this one
added.
