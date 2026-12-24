# dlpno/ccsd_gradient — the DLPNO-CCSD correlation gradient, on the host

The analytic nuclear gradient of `../ccsd`'s closed-shell DLPNO-CCSD
correlation energy (milestone 123), in plain Rust over the tree's
device-free crates. `../README.md`, "The CCSD gradient", is the method: what
is differentiated, the Λ equations, each adjoint and the hazards.

**Decided.** The gradient is the exact derivative of the **frozen** energy
`E_CCSD + E_weak + ΔE_PNO + ΔE_crude`: every map, count and rank, each
pair's class and the dipoles' origin held at the reference geometry,
`f_cut` at 0, `ΔE_DIP` left out. It is the correlation energy's gradient
alone, over the DF-RHF that energy starts from. Λ solves the exact
transpose of the truncated PNO residual. Two gates: at zero thresholds, a
finite difference of the canonical frozen-core DF-CCSD energy; truncated, a
finite difference of the frozen energy itself.

A cargo package of its own outside the workspace
(`fb-dlpno-ccsd-gradient`), so neither gate builds it: no GPU, no kernel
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
line until its issue lands; then it has its own code, its test and, where
it has an equation or a decision, its `notes/<module>.md`. Each reverse function sits beside its forward in name:
the forward is `../ccsd`'s, or `../mp2`'s through `../mp2_gradient`.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `adjoint` | what every module accumulates into: the adjoints of a pair's blocks and Fock blocks, of the amplitudes, and of the overlaps and Fock blocks of the spaces | sizes against the forward's containers; `add` block by block | #6196 |
| `goldens` | the canonical frozen-core DF-CCSD correlation gradient, by differences of the energy | the translation sum rule, h2o's dense analytic gradient, `../ccsd`'s reference energies, `--check` | #6198 |
| `frozen` | the frozen-choice energy, in an orbital stage and a pair stage | equality with `correlate` at the reference; the stages composed are the one call to the bit; two steps' differences agree where the unfrozen energy's do not | #6199 |
| `spaces` | the overlaps and carries between spaces backwards, and from them and the Fock blocks to `Q̄`, `S̃̄`, `F̃̄` | an exact stencil, seeded, input by input, on the synthetic system of `tests/common/` | #6201 |
| `blocks` | a pair's fitted blocks and an LMO's slab in a space backwards, to the integral sets, the metric and `Q̄` | four-point differences, seeded, input by input; the symmetry of M, which a block left out breaks | #6202 |
| `dress` | the T1 dressing backwards, to the undressed blocks and Fock blocks and the singles, and its Coulomb vector, to each LMO's singles and slab | an exact stencil, seeded, input by input, zero singles among the points | #6203 |
| `transform_vv` | the `(μ̃ ν̃\|K)` and `(i j\|K)` transformations backwards, into the `C̄_loc`, `P̃̄` and Γ of `mp2_gradient`'s | exact stencils, seeded, at whole maps and cut ones; the dense formula at full maps | #6204 |
| `pno` | two kept spaces of one pair density, backwards, with the pair's own energy: from `Q̄` to `T̄_D`, `φ̄` and `K̄` | four-point differences at both counts, seeded; two equal cuts are one | #6205 |
| `own_terms` | the ladder and the ring's exchange part backwards, to the doubles, the dressed blocks and the overlaps | an exact stencil, seeded, at every strong pair | #6207 |
| `fock` | the one-index terms and the hole–hole ladder backwards, a pair's term, the summed hole matrix and a pair's parts | an exact stencil, seeded, each step and the three composed | #6209 |
| `ring` | the ring terms backwards, a pair's term and a pair's integrals | an exact stencil, seeded, the linear and the quadratic part apart and together | #6211 |
| `singles` | the singles residual backwards, an LMO's sum and a pair's parts | an exact stencil, seeded, each step and the two composed | #6213 |
| `energy` | the strong pairs' energies' partials, the Λ equations' right-hand side among them, and the weak pairs' amplitudes backwards | an exact stencil for the first, four-point differences for the second, seeded | #6215 |
| `orbitals` | the orbital stage backwards, over all three transformations, to `mp2_gradient`'s `FrozenAdjoint` | differences of `frozen`'s orbital stage at converged LMOs, argument by argument; equality with `mp2_gradient`'s without the like-index sets | #6217 |
| `crude` | the dropped pairs' energy and its derivative | equality with `classify`'s; four-point differences of it in every argument; zeros with no pair dropped | #6219 |
| `residual` | the whole residual's transpose, and the adjoint of everything it reads, each undressed set's to a sink | four-point differences of `Equations::residual`, seeded, input by input, on `tests/common/`'s system, h2o and h2o_dimer | #6221 |
| `lambda` | the Λ equations in the pair spaces, and the weak pairs' multipliers at their solution | differences of the re-solved strong energy, in the blocks, `F_ij` and the weak pairs' K; a solve with a source | #6223 |
| `pairs` | the pair stage backwards, from converged t and λ to the three integral sets, the metric, `S̃`, `F̃` and `F_ij` | differences of `frozen`'s pair stage, input by input, which the PNO response left out fails; a loose solve is refused | #6225 |
| `gradient` | the whole, with its terms by name, each solve's iterations and a wall time a stage | gate 1 against `goldens`; gate 2 against differences of the frozen energy, which any response left out fails; the translation sum rule | #6227 |
| `src/bin/` | `dlpno_ccsd_gradient_study`: the truncation error, what each response is worth, the cost, and the unfrozen energy's steps | run to completion in release, a part at a time; its tables are `notes/study.md` | #6229 |

## Conventions

`../mp2_gradient/README.md`, "Conventions", all of them, and `../ccsd`'s
layouts: atomic units, column-major `&[f64]`, K fastest in a fitted block,
the creation operator's index first, i, j, k over the valence LMOs alone;
`x_bar` in code, `X̄` in prose, has X's own layout, accumulates into its
target, and `dE = Σ X̄ dX` over the elements stored. Beside them:

- **`eo` and `vo` are not `oo` and `ov` once dressed.** A dressed set's five
  adjoints are five arrays; undressed, `eo`'s adds into `oo`'s and `vo`'s
  into `ov`'s two ends when the blocks are unfitted.
- **A space's Fock block is carried whole**, `f̄`, never as its diagonal; a
  denominator is only ever across a cut, the amplitudes' own or the SCF's.
- **An overlap's adjoint is one array a pair of spaces**: `S^{p,q}` with
  p < q, `S^{i,p}` with the LMO first, `S^{i,k}` with i < k. A space with
  itself has none.
- **A pair is stored once**, so an off-diagonal `Λ_p` belongs to that one
  residual, and a diagonal pair's `t_ii`, `t̄_ii` and `Λ_ii` are symmetric
  matrices: a difference moves `t_ii` symmetrically.
- **A weak pair's `t̄`** is stored like a strong one's; it has a multiplier
  in closed form and no residual.
- **Linear algebra**: `fb_dlpno_ccsd::linalg` and, for what it does not
  re-export, `fb_dlpno_mp2::linalg`; `faer` directly only for what neither
  wraps.

## Dependencies

Fixed by #6196 for the whole milestone: no later module edits
`Cargo.toml`, `Cargo.lock` or `src/lib.rs`. By path, `../ccsd`
(`fb-dlpno-ccsd`), `../mp2` (`fb-dlpno-mp2`), `../mp2_gradient`
(`fb-dlpno-mp2-gradient`), `experimental/host_scf` (`fb-host-scf`) and the
device-free crates `fb-basis`, `fb-core`, `fb-integrals-host` and `fb-io`;
the rest are `../mp2_gradient`'s at its versions, `proptest` for tests only.
`Cargo.lock` is `../ccsd`'s and `../mp2_gradient`'s together, which name no
crate at two versions, with this package added.
