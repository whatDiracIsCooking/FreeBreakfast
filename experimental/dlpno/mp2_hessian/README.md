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

The tables of `notes/study.md`, one part an invocation; the binary's own
documentation lists the parts:

```bash
cargo run --release --locked --bin dlpno_hessian_study -- cost h2o_dimer all
```

## The modules

Each module has its code in `src/<module>.rs`, its test in
`tests/<module>.rs` and its measurements in `notes/<module>.md`.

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

## The close-out (#6121)

**The Hessian passes both gates**, bar 1e-7 hartree/bohr², the largest
element of a difference:

| Gate | h2o | h2o_dimer | butane | From |
|---|---|---|---|---|
| zero thresholds, the whole matrix against the canonical DF-MP2 golden | 1.0e-10 | 7.7e-10 | | `notes/hessian.md` |
| zero thresholds, two directions against the differenced gradient | 2.4e-9, 5.0e-9 | 8.3e-11, 6.7e-11 | | `notes/hessian_vector.md` |
| **the defaults**, two directions against the differenced gradient | | 2.3e-10, 6.7e-11 | 1.6e-8, 3.3e-8 | `notes/hessian_vector.md` |

The first row is no larger than the golden's own asymmetry, 1.1e-10 and
7.8e-10 (`reference/data/README.md`). Butane's errors are the size of its
difference's noise: with the displaced SCFs converged to 1e-11 and not 1e-9
the difference itself moves by 4.0e-8 and 2.9e-8 (`notes/hessian_vector.md`).

What needs no reference, from the same two notes: the columns, which nothing
makes symmetric, are symmetric to 9.8e-12 on the dimer at zero thresholds
and 9.2e-12 at the defaults; `⟨a, H b⟩ − ⟨b, H a⟩` is 1.8e-9 on butane; a
translation gives at most 2.1e-14.

The frequencies, the DF-RHF Hessian added, are PySCF's within 1.3e-4 cm⁻¹ on
h2o and 1.0e-3 on the dimer, the correlation Hessian being the canonical
golden on both sides, bar 1e-2; h2o's with the zero-threshold Hessian are
within 1.3e-4 of the golden's (`notes/hessian.md`). No geometry here is a
minimum, so H does not vanish on the rotations, and a frequency depends on
their being projected out (`reference/data/README.md`).

No GPU number exists for this prototype.

### The defaults against canonical, the thresholds and the cuts

Everything here is from `notes/study.md`, which has each mode, each row's
other columns and every pair's gap. The defaults against zero thresholds, a
frequency being a total one, the rotations projected out:

| | h2o_dimer | butane |
|---|---|---|
| largest element of the correlation Hessian, hartree/bohr² | 3.103e-2 | 4.892e-2 |
| largest element's error | 4.848e-4 | 1.207e-4 |
| mean frequency error, cm⁻¹ | 0.221 | 0.123 |
| largest | -1.386, an O–H stretch | +0.482 |
| next largest | +0.355 | +0.373 |

Butane over the two thresholds, the others at the defaults (1e-8 and 1e-2):

| Setting | Largest element's error | Mean frequency error, cm⁻¹ | Largest |
|---|---|---|---|
| `t_cut_pno` = 1e-6 | 7.501e-4 | 0.996 | +5.010 |
| 1e-7 | 8.713e-4 | 0.909 | +2.775 |
| **1e-8** | **1.207e-4** | **0.123** | **+0.482** |
| 1e-9 | 7.439e-5 | 0.084 | -0.389 |
| 1e-10 | 7.555e-5 | 0.095 | -0.354 |
| `t_cut_do` = 3e-2 | 7.958e-3 | 3.975 | -24.333 |
| 3e-3 and 1e-3 | 1.287e-4 | 0.109 | +0.543 |

Tightening either threshold alone past the default takes the mean error to
0.084 cm⁻¹ at best, and `t_cut_do` = 3e-2 is unusable for frequencies.

**The cuts.** Moving every count to the widest gap within a factor of three
of `t_cut_pno` is no remedy on either molecule: it takes the dimer's stretch
from -1.386 to within 0.153 cm⁻¹ and another mode to -1.956, and raises
butane's mean error from 0.123 to 0.204. The smallest gaps do not carry
the error on either. On the dimer one pair, the seventh smallest gap, holds
99.8% of the response's squared norm, and its count moved alone takes the
largest element's error to 6.059e-5; on butane no choice tried lowers it. So
a cut can move one stretch by over 1 cm⁻¹ and its gap does not say which cut.
That is two molecules, one geometry each, and says nothing about how the
choices change along a path.

### The cost

From `notes/study.md`, `hessian`'s form and not `interchange`'s: a shared
cloud host, 4 cores, 15 GB, no GPU, release, 4 rayon threads. Means, in
seconds, over 18 rounds on the dimer, 42 on butane and 2 on octane, the
second of two runs:

| | h2o_dimer | butane | octane |
|---|---|---|---|
| a DF-RHF | 0.06 | 0.83 | 6.58 |
| **a gradient**, its energy included, its DF-RHF not | 0.54 | 6.70 | 42.10 |
| what the directions share | 2.08 | 33.15 | 150.12, a stage left out |
| of it, the Fock second derivatives | 1.03 | 18.99 | not run: out of memory |
| a direction: integrals | 0.02 | 0.11 | 1.16 |
| orbital response | 0.03 | 0.59 | 6.79 |
| orbital stage | 0.17 | 2.01 | 12.47 |
| pair stage | 0.05 | 0.68 | 4.06 |
| pair stage backwards | 0.02 | 0.55 | 4.77 |
| orbital stage backwards | 0.27 | 3.16 | 21.13 |
| orbital multipliers | 0.03 | 0.57 | 7.00 |
| integral derivatives | 0.06 | 0.65 | 5.03 |
| **a direction** | 0.65 | 8.31 | 62.42 |
| a direction / a gradient, the two runs | 1.16, 1.19 | 1.27, 1.24 | 1.25, 1.48 |
| **the matrix** | 14 | 382 | **not measured** |
| `6N` gradients, each after its DF-RHF | 22 | 632 | not measured |
| the matrix / the gradients, the two runs | 0.62, 0.63 | 0.62, 0.60 | |

The matrix is the shared part's mean and `3N` times a direction's; the
gradients' total is `6N` times the means of those run.

### What was not met

Two things #6120 asked for, both in `notes/study.md`:

- **Planning's accuracy numbers, to the digits printed.** The dimer's
  largest element's error is 4.848e-4 where planning differenced 4.9e-4, and
  the difference is unexplained; the analytic matrix is not its source, since
  the differenced gradient gives the same 4.848e-4. Planning's bounds on the
  modes, 0.24 cm⁻¹ on the dimer beside its one stretch and 0.37 on butane,
  hold only with the rotations left in, 0.235 and 0.373; projected out they
  are 0.355 and 0.482. That planning left them in is inferred from its
  numbers, not stated by the issue. Butane's other figures agree.
- **Octane's reference.** It does not fit in 15 GB:
  `../../host_scf`'s `two_electron_hessian`, under `fock_hessian`, holds a
  three-centre tensor for every coordinate at once, 78 of 159 MB. One
  direction was timed with that stage left out, which its time does not
  depend on; its `H v` is wrong and not reported, and there is no octane
  matrix and no cost of one.

### The interchange

`interchange` forms the matrix with `3N` orbital solves where `hessian` takes
`6N`: 18 and 36 on the dimer, counted. The two matrices are 7.7e-12 apart
there at the defaults and 1.4e-11 at zero thresholds (bar 1e-8), 2.5e-11 on
butane. Release, 4 threads on a 4-core host with nothing else running
(`notes/interchange.md`, which has every stage):

| Stage, s | h2o_dimer, columns | interchanged | butane, columns | interchanged |
|---|---|---|---|---|
| orbital multipliers | 0.5 | 0.0 | 24.7 | 1.3 |
| all | 12.2 | 12.4 | 336.4 | 271.9 |

**What it saves is the first row: 23.4 s of butane's 336 s, 7%**, and on the
dimer nothing that shows. The two totals are no speed-up: the columns ran
first, and the stages that run the same code in both came out 9 to 19% faster
in the second run. The solve it saves is 0.57 s of a direction's 8.31 on
butane and 7.00 of 62.42 on octane ("The cost"), where the interchange was
not run; the orbital stage's two passes are over half of either.

## What the milestone's issues had wrong

**No equation of `../README.md`, "The Hessian", was found wrong.** What was
wrong is how a check was to be made, and what a form would hold. Each note
has the measurement.

- **Butane's PNO and PAO quantities do not compare element by element.**
  #6112 and #6115 asked for 1e-6 of the bare `Q T Qᵀ`, `Q f Qᵀ` and the pair
  stage's adjoints, and butane reads 2.9e-4 (`notes/pair_stage.md`) and
  9.3e-5 (`notes/pairs_adjoint.md`). The error is the displaced reference's:
  Q and `T_D` reach `s^{-1/2}`, over a thousand, along a domain's near-null
  PAO combinations, and carry its rounding there. Between the reference's PAO
  overlaps the worst are 6.3e-7 and 1.9e-7.
- **The two symmetry guards had no scale for a translation.** Relative to the
  tangent's own terms, as #6115 had them, a translation is noise over noise,
  0.85 and 0.47, and an error. The gradient's undifferentiated terms are in
  the scale too (`notes/pairs_adjoint.md`, "The guards";
  `notes/domain_adjoint.md`).
- **`(Tᵀ S̃ T)^v = 0` needed a scale as well.** #6099 named none for its
  1e-12. Over `Tᵀ S̃^v T`, which holds no gap, the rounding reads 1.2e-12 and
  5.5e-12; over `|T^v|ᵀ |S̃| |T|`, the size of what cancels, 6.8e-16
  (`notes/domain.md`).
- **SCFs at 1e-9 do not resolve butane's core.** #6111 took the harness's
  points; the core's projector moves by only 2.1e-3 and its difference is off
  by 1.7e-6 of that. The test's SCFs stop at 1e-11, and it reads 6.6e-8
  (`notes/orbital_response.md`, "The difference's noise").
- **Three points are not exact for the transformation**: with all three of
  its arguments moving it is a cubic, and #6102's check takes four
  (`notes/transform.md`, "Results").
- **The Fock terms need no integral a direction.** #6106 and #6117 had
  `fock_gradient` run at the tangents. `G^(x)` is symmetric between its two
  densities, so both terms are inner products with matrices already held:
  1.2 ms on butane, where one `fock_gradient` is 4.4 s (`notes/fock.md`).
- **The interchange holds `6N` vectors, and one of its two terms is
  subtracted.** #6119 had `3N`; `U^x`, `κ^x` and the right-hand
  sides `r^y`, `r_loc^y` are all kept to the end, 1.2 MB on butane. The LMOs'
  turn solves `H κ = −4 Q`, so the Boys term is `−⟨r_loc^y, κ^x⟩`
  (`notes/interchange.md`).
- **Planning's accuracy numbers are not all reproduced**: "What was not met"
  above.

## What the prototype did not build

- **`ΔE_DIP`'s second derivative**, the gradient's omission kept
  (`../mp2_gradient/README.md`, "What the prototype did not build").
- **The dipole derivatives**, and so no IR intensity: they are one more
  perturbation, a field, which `docs/mp2_hessian.md`, "The dipole
  derivative", has for the canonical method.
- **A local coupled-perturbed solve.** The orbital response is the canonical
  DF one, as the gradient's is.
- **A sparse three-index density.** Γ, `Γ^v` and `(μν|K)^v` are dense, 23 MB
  each on butane (`notes/transform.md`, `notes/geometry.md`).
- **Batches of directions.** They run one after another, each over the whole
  thread pool, and each forms its `(μν|K)^v` again and computes the
  undifferentiated integrals five times (`notes/transform.md`). The port plan
  is for batches.
- **A Hessian across a step.** The energy is the frozen one; no frequency
  here says what a changed map, rank or count does to a surface.
- Open shells, spin-component scaling, and any method above MP2.

## The port plan

What each stage becomes on a card. `../mp2/README.md`'s port plan has the
energy's stages and `../mp2_gradient/README.md`'s the adjoints'; this one
begins where they end. **A tangent is its function's ragged batch with one
more index, the coordinate**: the same descriptors, the same groups by block
size, and `3 s` right-hand sides or factors where the function had one, s the
atoms of a batch. It adds no block shape.

| Stage | Where | Becomes | Meets |
|---|---|---|---|
| `HessianReference` | card, then host | the energy's and the gradient's own port, run once: its descriptors, each pair's `T_D`, PNOs, T and adjoints, the relaxed densities, both multipliers | the two port plans before this one |
| `explicit_hessian` | card and host, once | the second-derivative kernels at the relaxed AO densities, Γ and the metric's adjoint | `fb-steps`' `one_electron_hessian` and `df_hessian`, at other densities; Γ **unfitted**, and the dipoles' second derivatives, are new to them |
| `fock_hessian` | card, once | no polarization: `df_hessian`'s separable terms take D and the relaxed `F̄` as two densities; **in blocks of coordinates**, never a three-centre tensor for each of the `3N` | `df_hessian` over MP2, whose cross terms are over two sides already |
| `orbital_response` | card, all coordinates before the batches | the first derivatives of S and F, one coupled-perturbed solve over `3N` columns, the core-valence block in closed form | `fb-steps`' `hessian_response`, whole: `U^x`, `S^[x]`, `F^[x]`, `G(D^x)` |
| `localize`, κ | host, with it | the first-order dipoles, then `3N` conjugate gradients in `n (n − 1) / 2` unknowns | none; `fb-integrals-host` lacks the dipoles' first derivatives as matrices (`notes/geometry.md`) |
| `geometry`: `(μν\|K)^v` | card, per batch | the derivative kernels an aux shell at a time, read by `transform` as they are made and never stored | `fb-integrals`' `EriManager`: list-restricted and unfitted, as the energy's port needs of the integrals |
| `projector`, `S̃^v`, `F̃^v` | card, per batch | GEMMs over `nao × nao`, `3 s` at a time | `fb-core-gpu` (`gemm_strided_batched`) |
| `transform`, forwards | card, per batch | the energy's launch with one factor replaced, three times, the integrals computed once for all three | the energy port's list-restricted entry |
| `domain`, `local_fit`, `pno` | card, per batch | per pair and coordinate: GEMMs, divisions by the gaps already found, two triangular solves on the kept factor; **no eigenproblem and no Cholesky** | `fb-core-gpu`, `fb-recipes` (`trsm`) |
| `amplitudes` | card, DIIS on host | the energy's residual iteration on `3 s` right-hand sides, each converging by itself | the energy port's `residual` |
| `partials`, `pno_adjoint`, `subspace`, `domain_adjoint`, `local_fit` backwards | card, per batch | the gradient port's adjoint batches by the product rule, their scatter-adds into `3 s` targets | `fb-core-gpu`, `fb-recipes`, the gradient port's scatter kernel |
| `transform` backwards, `explicit`'s first half | card, per batch | `Γ^v` an aux shell at a time, contracted at once with every coordinate's first-derivative kernels and dropped | `fb-integrals` (`three_center`), as `mp2_hessian_amplitudes` calls it on a first-order Γ |
| `projector`, `localize` backwards | card; the Boys part on host | GEMMs over `nao × nao`; `r_loc^y`, a right-hand side and no solve | `fb-core-gpu` |
| `relax` to its right-hand side | card, per batch | one J/K build over `3 s` densities, `G^(x)[F̄]` read from the host, `r^y` | `fb-integrals`; `mp2_hessian_response`'s `G^[x](P)` is that stack at P |
| `interchange`, `fock_gradient_tangent` | host | traces of held stacks | `mp2_hessian_response`'s pattern |
| the sum, the asymmetry, `frequencies` | host, card | `3N × 3N` matrices; the harmonic analysis | `fb-recipes` (`harmonic`), MP2's `hessian` step |

### What is held for every coordinate, and what a batch at a time

**Held, on the host**, two-index or smaller, `3N` of each:

- `F^(x)[D]` and `G^(x)[F̄]`, `nao²`: 3.8 MB for the first on butane
  (`notes/orbital_response.md`), the second its size;
- `U^x`, κ^x, `r^y` and `r_loc^y`: 1.2 MB on butane for all four
  (`notes/interchange.md`). The first two are known before the first batch,
  since the coupled-perturbed equations and the Boys condition read no
  `(μν|K)^v`, so a port could form them there, close a row of H as soon as its
  `r^y` is known and hold `3N` vectors, not `6N`. That is an inference from
  the equations and was not run: `interchange` holds `6N`;
- `D^x` and `F_ao^x`, which `hessian_response` holds as its stacks;
- once and not `3N` times: the `3N × 3N` second-derivative matrices, the
  gradient's adjoints, and per pair the metric block's factor and its two
  solves, `n_aux² + 2 n_aux n_pao` numbers (`notes/local_fit.md`), if they
  are not refactored a batch.

**A batch at a time**, three-index or per pair, and dropped with it. The
prototype breaks the rule once, in `fock_hessian`, and that is what stops it
at octane: its `3N` three-centre tensors are 78 of 159 MB, 12.4 GB, on a 15 GB
host (`notes/study.md`, "The cost"). A port forms that matrix over blocks of
coordinates, a pair of blocks at a time where both are needed.

- `(μν|K)^v` and `Γ^v`. Each is 23 MB a coordinate on butane;
  `fock_hessian`, which holds a tensor for each of its 42, takes 1.1 GB there
  (`notes/geometry.md`, `notes/transform.md`, `notes/fock.md`). `Γ^v` is
  160 MB on octane. On a card neither is whole even for one coordinate;
- the slabs' tangents and their adjoints' tangents;
- each pair's `T_D^v`, `φ^v`, `K^v`, `d^v`, `f^v`, `Q^v`, `T^v`, needed from
  the forward pass to the same batch's reverse pass and by nothing after.

That is `docs/mp2_hessian.md`'s rule, "What it holds": nothing of
`3 n_atom × n_aux n_act n_vir` is held, and a batch of atoms is as many as
the grant takes.

### What `fb-mp2`'s canonical Hessian already has

- **Everything below the correlation method**: the coupled-perturbed solve
  over every coordinate with its frozen-active block, the first-order Fock
  stacks, both explicit second-derivative steps, the derivative J/K at an
  effective density, the harmonic analysis. DLPNO brings other densities to
  them: the relaxed `F̄` for MP2's relaxed density, `C W̄ Cᵀ` for its W.
- **The shape**: a loop over batches of atoms that turns first-order
  amplitudes into a first-order Γ, contracts it at once and leaves two-index
  stacks on the host; and the 2n+1 sum with no first-order multiplier, which
  `interchange` reaches from the other side.
- **Not its amplitudes' part.** Canonical `t^x` is a division; here it is the
  whole pair stage's tangent and an iteration, and Γ^(x) is that stage
  backwards. Nor its three-index stores: they are fitted with `L⁻¹` over the
  whole auxiliary basis, and these are unfitted over lists.

What is new is therefore four things: the pair stage's tangents both ways,
the transformation's, the PAOs' and LMOs' response, and the derivative
integrals restricted to lists.

Three things decide the port's shape:

- **The orbital stage, not the pair stage.** On butane the transformation and
  what surrounds it are 78.9 s forwards and 126.6 s backwards of the 336.4 s,
  the pair stage 27.5 and 23.2 (`notes/interchange.md`). The integrals each
  direction computes five times are in the first two; a batch computes them
  once for all its coordinates.
- **The gaps' squares.** `1/(n_a − n_x)²` and `1/(s_k − s_x)²` are divisions
  on the card like any other, but they rule out single precision in the pair
  stage: the smallest gap on butane is 2.5e-10
  (`../mp2_gradient/README.md`, "The terms, at the defaults").
- **The interchange is the form to port.** `hessian_response` gives every
  `U^x`, so it needs κ beside them and no solve after; the first-order
  multipliers' solves are a check on it.

### Is it worth porting over `6N` gradients?

**On cost, by a modest factor, on what was timed.** The whole matrix takes
0.60 to 0.63 of the time of `6N` gradients on the dimer and on butane, in two
runs of each, a direction being 1.16 to 1.27 gradients (`notes/study.md`,
"The cost"). That rests on two molecules, on `hessian`'s form without the
interchange, and on a host prototype with 4 cores running one direction at a
time. No GPU number exists, for this form or for the `6N` gradients, and
batches of coordinates, which both could use, were not run. Octane adds only
that a direction there is 1.25 and 1.48 gradients in two runs; its matrix was
not measured, so the table does not say that the factor holds or grows with
size. So the table supports the analytic form as the faster of the two by
about 1.6, and shows no more than that to set against the four new pieces
above.
