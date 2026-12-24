# dlpno/mp2_hessian — the DLPNO-MP2 correlation Hessian, on the host

The analytic nuclear Hessian of `../mp2`'s closed-shell DLPNO-MP2
correlation energy (milestone 120), in plain Rust over the tree's
device-free crates. `../README.md`, "The Hessian", is the method: the
frames, each tangent, the solves of one direction and the hazards.

**Decided.** The Hessian is the exact second derivative of
`../mp2_gradient`'s **frozen** energy `E_iterated + ΔE_PNO`: every map,
count, rank and the dipoles' origin held at the reference geometry,
`ΔE_DIP` and the SCF energy left out; only the frequencies add the DF-RHF
Hessian. It is formed forward over reverse, one nuclear direction v at a
time. Two gates: at zero thresholds, a finite difference of the canonical
DF-MP2 gradient, from Python; at the defaults, a finite difference of
`../mp2_gradient`'s gradient at the same frozen choices.

A cargo package of its own outside the workspace
(`fb-dlpno-mp2-hessian`), so neither gate builds it: no GPU, no kernel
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
| `harness` | the canonical Hessian goldens; converged points along a direction, and the four-point difference of the frozen gradient | the goldens' symmetry and sum rule, `--check`; the difference against the golden at zero thresholds | #6093 |
| `amplitudes` | `T^v`, the first-order residual equations; the iterated energy's derivative | differences of the solve and of the energy, seeded | #6094 |
| `partials` | the Hylleraas partials' tangent | central differences, seeded; symmetry | #6095 |
| `pno` | a pair's density, PNOs, semicanonical amplitudes and `ΔE_PNO` to first order at a fixed count | differences of what the frame drops out of, seeded | #6097 |
| `domain` | the fixed-rank domain's `T_D^v` and whole `φ^v` | central differences of the frame-free products, seeded | #6099 |
| `projector` | the redundant PAOs' tangent, and their adjoint's | central differences and the pairing with the adjoint, seeded; symmetry | #6100 |
| `local_fit` | the exchange block's tangent, and its adjoint's | central differences and the pairing with the adjoint, seeded | #6101 |
| `transform` | the sparse transformation's tangent, and its adjoint's | exact stencils and the pairing with the adjoint, seeded | #6102 |
| `localize` | the LMOs, their Fock matrix and their dipoles to first order, through the Foster–Boys maximum | central differences at converged LMOs; the pairing with the adjoint | #6103 |
| `geometry` | S, the dipoles, `(K\|L)` and `(μν\|K)` differentiated along v, as matrices | differences over geometries; the contracted gradients | #6104 |
| `explicit` | the integrals' second derivatives contracted with the adjoints, and the first with the adjoints' tangents | differences of `explicit_gradient`, seeded; symmetry and the translation sum rule | #6105 |
| `fock` | the second derivative of `⟨M, F[D]⟩`, with D and M moving | differences of `fock_gradient`, seeded; symmetry and the translation sum rule | #6106 |
| `subspace` | the PNO space's response adjoint to first order, where the occupation gap enters squared | five-point differences, seeded, exact degeneracies inside a set among them | #6107 |
| `pno_adjoint` | the closed-form PNO adjoints' tangents | central differences, seeded; symmetry | #6108 |
| `domain_adjoint` | the fixed-rank domain's invariant adjoint to first order | central differences, seeded; symmetry | #6109 |
| `localize_adjoint` | the localization's adjoint to first order, with the first-order Boys multipliers | an exact stencil of the Boys Hessian's part; differences at converged LMOs; symmetry | #6110 |
| `orbital_response` | the SCF orbitals and `F_ao` to first order | differences over displaced SCFs; the first-order conditions | #6111 |
| `pair_stage` | the pair stage to first order | differences of `frozen::pair_stage`; the pairing with the adjoint | #6112 |
| `orbital_stage` | the orbital stage to first order | differences of `frozen::orbital_stage` over displaced SCFs; the pairing with the adjoint | #6113 |
| `relax` | the orbital response to first order, with the first-order z-vector | differences of `gradient::relax` over displaced SCFs | #6114 |
| `pairs_adjoint` | the pair stage backwards, to first order | differences of `pairs::pairs_adjoint`; symmetry | #6115 |
| `orbitals_adjoint` | the orbital stage backwards, to first order | differences of `orbitals::orbitals_adjoint`; symmetry | #6116 |
| `hessian_vector` | one direction, `H v`, its terms by name | the gate at the defaults; symmetry and the translations | #6117 |
| `hessian` | the whole matrix, and the frequencies with the DF-RHF Hessian | the gate at zero thresholds; frequencies against the golden's | #6118 |
| `interchange` | the whole matrix with one orbital solve a coordinate, not two | equality with `hessian` | #6119 |
| `src/bin/` | `dlpno_hessian_study`: the frequencies against canonical, the thresholds, the cuts and the cost | run to completion in release | #6120 |

## Conventions

`../mp2_gradient/README.md`, "Conventions", all of them, and through it
`../mp2/README.md`'s: atomic units, column-major `&[f64]`, the tree's AO
order, C as core, valence, virtual, and i, j, k over the valence LMOs
alone; `x_bar` in code, `X̄` in prose, is an adjoint, and a packed
triangle's holds the sum of both orders off the diagonal; coordinate
`3 A + k` for atom A and axis k. One more:

- **Tangents**: `x_v` in code, `X^v` in prose, is X's derivative along the
  direction v, in X's own layout. So a packed triangle's tangent is that
  triangle's elements differentiated, with no factor off the diagonal, and
  an adjoint's tangent, `x_bar_v`, has the adjoint's layout.
- **A direction** is `3N` numbers, one per coordinate, and a derivative
  along it is `d/dh` at `x + h v`, h in bohr: `H v` and H are in hartree per
  bohr².
- **A tangent sits beside the function it differentiates** and takes that
  function's results; it is never a second route to the function.
- **The frame** of a kept space is `../README.md`'s, "The frames": its turn
  into the dropped space alone. A check compares only what does not depend
  on it.

## Dependencies

Fixed by #6091 for the whole milestone: no later module edits
`Cargo.toml`, `Cargo.lock` or `src/lib.rs`. By path, `../mp2`
(`fb-dlpno-mp2`), `../mp2_gradient` (`fb-dlpno-mp2-gradient`),
`experimental/host_scf` (`fb-host-scf`) and the device-free crates
`fb-basis`, `fb-core`, `fb-integrals-host` and `fb-io`; the rest are
`../mp2_gradient`'s, and `Cargo.lock` is its lock with this package added,
so every version is the same.
