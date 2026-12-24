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
finite difference of the frozen energy itself. Both are passed, and the
milestone is closed out ("The close-out" below).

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

The study is a part at a time, `truncation`, `responses`, `terms`, `steps` or
`zero`, on the molecules named or the part's own (`notes/study.md`):

```bash
cargo run --release --locked --bin dlpno_ccsd_gradient_study -- <part> [<molecule>...]
```

## The modules

Each has its own file, its test and, but for `adjoint`, its
`notes/<module>.md`. Each reverse function sits beside its forward in name:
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

## The close-out (#6231)

**The gradient passes both gates** (`tests/gradient.rs`; the numbers of this
part are `notes/gradient.md`'s, "Results"), bar 1e-7 Eh/bohr:

| Largest error (Eh/bohr) | Gate 1: the canonical DF-CCSD gradient | Gate 2: the frozen energy's own difference | Translation sum rule |
|---|---|---|---|
| h2o, zero thresholds | 5.8e-11 | | 3.7e-16 |
| h2o_dimer, zero thresholds | 8.5e-11 | | 1.8e-15 |
| h2o_dimer, defaults | | 3.3e-12 | 1.2e-15 |
| h2o_dimer, `t_cut_pairs` = 1e-3 | | 3.7e-12 | 1.1e-15 |
| butane, defaults | | 7.6e-12 | 2.2e-15 |

Gate 1 is every component; gate 2 two seeded directions at 1e-3 bohr. No
gate runs on butane at zero thresholds, which "The study" has once by hand,
nor on octane at all.

**Neither gate is enough alone.** At zero thresholds there is no cut, no weak
and no dropped pair, so gate 1 does not see the PNO response, the singles
spaces' own, the weak pairs' multipliers or `ΔE_crude`. Gate 2 sees each on
h2o_dimer at `t_cut_pairs` = 1e-3, where every class of pair is there: left
out, they move the largest component by 1.4e-4, 3.3e-5, 1.2e-4 and 2.6e-4.

**The solves**, all to 1e-12: butane takes 20 updates of the amplitudes, 22 of
the multipliers and 13 z-vector Fock builds, h2o_dimer at zero thresholds,
the most, 32, 33 and 14. The smallest gap a response divides by is
1.4e-9, a singles space of butane's; the pairs' own is 2.5e-8.

### The study

Every table and number of this part is `notes/study.md`'s (#6229), from
`dlpno_ccsd_gradient_study`, one run a part, release, on **a Claude cloud
session: 4 cores, 16 GB, no GPU, 4 rayon threads**. Reported, not gated. No
GPU number exists for this prototype. **A wall time is one run on a shared
host**: one row took 26 s in one run and 38 s in another. Energies are in
hartree, gradients in hartree per bohr, and "3e-4" is a geometry optimizer's
usual bound on the largest component.

#### The truncation error

Against the canonical DF-CCSD gradient, one threshold moved at a time from
the defaults (`t_cut_pno` 3.33e-7, `t_cut_pairs` 1e-4, `singles_pno_scale`
0.03); Loose and Tight are `../ccsd`'s presets:

| Setting | butane: E − canonical | largest error | / 3e-4 | h2o_dimer: E − canonical | largest error | / 3e-4 |
|---|---|---|---|---|---|---|
| **the defaults** | 7.77e-4 | 1.33e-4 | 0.44 | 2.11e-4 | 1.45e-4 | 0.48 |
| `t_cut_pno` 1e-6 | 1.12e-3 | 9.43e-5 | 0.31 | 3.65e-4 | 2.68e-4 | 0.89 |
| `t_cut_pno` 1e-7 | 4.64e-4 | 6.97e-5 | 0.23 | 1.61e-4 | 1.35e-4 | 0.45 |
| `t_cut_pno` 1e-8 | 1.28e-4 | 5.25e-5 | 0.18 | 7.97e-5 | 6.28e-5 | 0.21 |
| `t_cut_pairs` 1e-3 | 2.46e-3 | 1.34e-4 | 0.45 | 4.86e-4 | 6.52e-4 | 2.17 |
| `t_cut_pairs` 1e-5 | 7.54e-4 | 1.35e-4 | 0.45 | 1.81e-4 | 1.31e-4 | 0.44 |
| `singles_pno_scale` 1 | 8.10e-4 | 1.38e-4 | 0.46 | 2.49e-4 | 1.94e-4 | 0.65 |
| `singles_pno_scale` 1e-1 | 7.85e-4 | 1.31e-4 | 0.44 | 2.13e-4 | 1.48e-4 | 0.49 |
| `singles_pno_scale` 1e-2 | 7.71e-4 | 1.39e-4 | 0.46 | 2.10e-4 | 1.37e-4 | 0.46 |
| `singles_pno_scale` 1e-3 | 7.55e-4 | 1.44e-4 | 0.48 | 2.05e-4 | 1.35e-4 | 0.45 |
| Loose | 3.07e-3 | 1.75e-4 | 0.58 | 1.16e-3 | 5.93e-4 | 1.98 |
| Tight | 1.78e-4 | 6.61e-5 | 0.22 | 7.21e-5 | 8.64e-5 | 0.29 |

- **Every default is tight enough by that measure, by a factor of two**, on
  these molecules. They are two, and small: this is no bound, and nothing
  larger has a canonical gradient here.
- **`t_cut_pairs` no looser**: at 1e-3 h2o_dimer is 6.5e-4 out, over twice the
  3e-4. `t_cut_pno` at 1e-6 is not safe there either, 2.7e-4.
- **The gradient's error does not follow the energy's.** Butane's is larger at
  the default `t_cut_pno` than at 1e-6, where the energy is worse. An energy
  sweep does not choose a gradient's thresholds.
- **At zero thresholds butane's gradient is the canonical one** to 3.5e-11:
  gate 1 on a third molecule, run by hand, 566 s and 6747 MiB.

#### What each response is worth

The largest component and the norm of what is lost with one part left out of
the reverse pass, at the defaults:

| Left out | butane: largest | norm | largest / 3e-4 | octane: largest | norm | largest / 3e-4 |
|---|---|---|---|---|---|---|
| the PNO response, singles spaces' included | 2.144e-3 | 3.659e-3 | 7.15 | 5.016e-3 | 1.228e-2 | 16.72 |
| the singles spaces' alone | 1.725e-4 | 3.605e-4 | 0.58 | 7.339e-4 | 1.715e-3 | 2.45 |
| the weak pairs' multipliers | 8.336e-6 | 1.805e-5 | 0.03 | 2.200e-5 | 5.087e-5 | 0.07 |
| `ΔE_crude` | 0 | 0 | 0 | 3.205e-5 | 1.048e-4 | 0.11 |
| *the full gradient* | *7.441e-3* | *2.775e-2* | | *7.590e-3* | *3.759e-2* | |

**The PNO response has to stay**, and leaving it out saves no time that could
be seen. The weak pairs' multipliers and `ΔE_crude`'s derivative could go at
these thresholds, at a tenth of the bound or a little more; only the second
saves measured time, 7.7 s of octane's 116 s. At `t_cut_pairs` = 1e-3 neither
could be called small, "The close-out" above, and without either the result
is no energy's derivative. Butane drops no pair at the defaults, so it says
nothing of `ΔE_crude`.

#### The terms, at the defaults

| Norm over the 3N components | h2o_dimer | butane | octane |
|---|---|---|---|
| **gradient** | **5.4372e-2** | **2.7754e-2** | **3.7590e-2** |
| its largest component | 2.3651e-2 | 7.4408e-3 | 7.5897e-3 |
| overlap | 1.801e0 | 8.429e-1 | 1.943e0 |
| dipoles | 5.063e-5 | 6.046e-5 | 2.264e-4 |
| three-centre | 1.904e-1 | 1.276e-1 | 1.585e-1 |
| metric | 1.130e-1 | 1.091e-1 | 1.302e-1 |
| Fock | 4.714e-2 | 2.479e-2 | 3.233e-2 |
| orbital response | 2.370e-2 | 2.991e-2 | 8.788e-2 |
| energy-weighted | 1.754e0 | 8.495e-1 | 1.911e0 |
| overlap + energy-weighted | 4.749e-2 | 3.029e-2 | 8.633e-2 |

The rows from "overlap" to "energy-weighted" sum to the gradient; the
responses are inside them.

| The frozen choices and the solves | h2o_dimer | butane | octane |
|---|---|---|---|
| E_CCSD / E_weak / ΔE_PNO / ΔE_crude (Eh) | -0.42375061 / -2.48e-4 / -5.58e-5 / 0.00e0 | -0.64933147 / -2.78e-4 / -4.96e-4 / 0.00e0 | -1.27008627 / -1.36e-3 / -1.22e-3 / -3.03e-4 |
| ΔE_DIP, left out (Eh) | 0.00e0 | 0.00e0 | 0.00e0 |
| strong / weak / dropped pairs | 27 / 9 / 0 | 82 / 9 / 0 | 190 / 47 / 88 |
| PNOs a strong pair / singles | 16.4 / 20.5 | 22.5 / 38.7 | 21.9 / 40.5 |
| smallest occupation gap, pairs / singles | 3.9e-8 / 5.9e-9 | 2.5e-8 / 1.4e-9 | 7.7e-9 / 1.1e-9 |
| updates of the amplitudes to 1e-9, to 1e-12 / of the multipliers to 1e-12 | 19, 27 / 29 | 15, 20 / 22 | 15, 21 / 22 |
| z-vector Fock builds | 14 | 13 | 14 |

#### The cost, beside one energy

| Wall time (s) | h2o_dimer | butane | octane |
|---|---|---|---|
| the DF-RHF alone | 0.05 | 0.58 | 4.78 |
| `correlate`, its orbitals made | 0.46 | 6.99 | 28.31 |
| the choices | 0.13 | 1.34 | 10.65 |
| integrals | 0.00 | 0.00 | 0.01 |
| orbital stage | 0.15 | 1.04 | 6.92 |
| pair stage | 0.46 | 5.21 | 21.40 |
| **one frozen energy**, the three above | **0.61** | **6.26** | **28.33** |
| multipliers | 1.11 | 10.56 | 36.74 |
| pair stage backwards | 0.16 | 3.02 | 16.68 |
| orbital stage backwards | 0.13 | 1.19 | 7.81 |
| dropped pairs | 0.00 | 0.00 | 7.69 |
| integral derivatives | 0.05 | 0.39 | 2.58 |
| orbital response | 0.05 | 0.51 | 4.76 |
| Fock derivatives | 0.16 | 1.40 | 11.35 |
| **gradient**, its energy included | **2.27** | **23.34** | **115.94** |
| gradient / frozen energy | 3.7 | 3.7 | 4.1 |

**A gradient is 3.7 to 4.1 frozen energies, and the Λ solve its largest
stage**, 1.7 to 2.4 times the whole pair stage's time at one or two updates
more than the amplitudes take. "The choices" and the DF-RHF are outside the
gradient's total. One frozen energy is about one `correlate`.

| Memory (MiB) | h2o_dimer | butane | octane |
|---|---|---|---|
| the pairs' fitted blocks, their metric factors | 34 | 434 | 1456 |
| the three integral sets | 3 | 28 | 186 |
| the overlaps, the doubles | 2 | 23 | 102 |
| peak resident, `correlate` | 77 | 700 | 2404 |
| peak resident, the gradient | 125 | 1328 | 5283 |

The first three rows are what `correlate` holds through its iterations. The
gradient's peak is 1.6 to 2.2 times the energy's.

#### The surface's steps

Along one seeded direction of h2o_dimer the unfrozen energy steps by 4.7e-6
between 2.11e-3 and 2.12e-3 bohr: one pair's PNO count goes from 19 to 18,
and nothing else changes. Of twelve directions, 4e-3 bohr either way, nine
meet a step. **An optimizer's energy test sees it**, its usual bound being
1e-6 to 5e-6; its gradient test does not, the two frozen gradients differing
by some 1e-5. So converge on the gradient and the displacement, and take an
energy change under about 1e-5 for noise. Whether a larger molecule meets
steps more often was not measured.

### The suites

`cargo test --locked`, already built, one run on a Claude cloud session of 4
cores with 4 rayon threads and nothing else running (#6231). No test is
ignored in either:

| Package | Tests passed | Failed | Total |
|---|---|---|---|
| this one | 78 | 0 | 674 s |
| `../ccsd` | 39 | 0 | 504 s |

Here `tests/pairs.rs` is 288 s, `tests/gradient.rs` 179, `frozen` 66, `lambda`
52, `orbitals` 45 and `crude` 37; the other thirteen are 7 s together.

## What the milestone's issues had wrong

Found while building; each note has the measurement. Every accuracy bar was
met as written. **One acceptance was not**, the first below.

- **The ladder backwards is 2.5 times the forward's products, not within
  2** (#6207; `notes/own_terms.md`, "The count"): two products for `t̄`, the
  forward's own number, but five with the blocks' adjoint. The issue expected
  the iterations to need `t̄` alone. **They need the dressed blocks' adjoints
  too**, since `B̃̄_vv` and `B̃̄_oo` reach `t̄_1` through the dressing, so the 2.5
  is paid at every update. Keeping the forward's `B̃ t` would make it 2, for
  an array the size of `B_vv` a pair. What an iteration does leave out is
  `B̄_kc` and every overlap's adjoint.
- **Two time estimates looked wrong and were not.** The notes' times are of a
  shared box with two threads. There the Λ solve took 2.9 s on h2o_dimer and
  48 s on butane, where #6223 had 1.5 and 20 (`notes/lambda.md`, "The cost"),
  and the pair stage's check some eight minutes, where #6225 had four
  (`notes/pairs.md`, "Results"). Alone on four threads they are 1.1 and 10.6 s
  (`notes/study.md`, "The cost") and 288 s for all of `tests/pairs.rs` ("The
  suites" above). An update of λ is two to three residuals, as planned.
- **A pair's own term met its neighbours once more than #6209 had it.** One
  carry of `Λ_p` does serve the doubles and all four coefficients, but the
  virtual Fock block's part needs two of its own: three carries to the
  forward's two (`notes/fock.md`, "The carries").
- **Two checks that would have passed a mistake.** h2o_dimer cuts nothing of
  `L(K→ν)` at either of #6204's two sets of maps, so a wrong PAO cut would
  not have shown; a third set thins it (`notes/transform_vv.md`, "Results").
  And #6201's fixture could meet every condition it listed with no ring term
  that had four different overlaps in it (`notes/spaces.md`, "The seeded
  system").
- **#6225's check with the PNO response off fails in five of butane's seven
  inputs, not in all**, by 5.5e-4 to 9.5e-3: the PNOs are not made
  from `(μ̃ ν̃|K)` or `(i j|K)`, so those two do not see it
  (`notes/pairs.md`, "Results").
- **The stencils.** The bars stood; some of the steps and moves did not:
  - a Fock element's adjoint can be a thousandth of its function or less, so
    #6205's fixed step gives way to one from the pair's own gap
    (`notes/pno.md`, "The check");
  - #6223's seeded direction in the blocks may not move a diagonal pair's two
    ends apart: they are one orbital's, and `R_ii` would not be symmetric
    (`notes/lambda.md`, "Results");
  - #6217's difference in `(μν|K)` cannot be made where the integrals are
    computed as they are read; Γ is checked by the sets being linear in them
    (`notes/orbitals.md`, "Results").
- **What an energy must be converged to.** `correlate` stops at 1e-9, so
  #6199's equality is with its equations solved on to 1e-12; and an SCF at the
  pipeline's 1e-9 moves butane's energy by up to 3e-11 Eh, some 1e-8 Eh/bohr
  over a step, so every difference is over SCFs at 1e-12 (`notes/frozen.md`,
  "The three points"). In the goldens PySCF's DIIS stops extrapolating once
  the amplitudes' change is below 1e-7, and starting each
  point from the reference's amplitudes leaves an error odd in the
  displacement; the two together failed the sum rule, 1.4e-8 against 1e-8
  (`notes/goldens.md`).

No equation of the digest, `../README.md`, "The CCSD gradient", was found
wrong.

## What the prototype did not build

- **`ΔE_DIP`'s derivative.** The pairs the dipole estimate drops keep a term
  that is in no gradient here. It is zero on C4 and C8 at the defaults and
  −3.90e-6 Eh at C16 (`../ccsd/README.md`, "Sweeps and scaling").
- **(T)**, "What a (T) gradient would add" below; open shells.
- **The SCF energy's gradient.** What is returned is the correlation
  energy's alone; a total gradient adds the DF-RHF one. Nor relaxed
  properties or a Hessian.
- **An optimization or dynamics.** The derivative is the frozen energy's; the
  DLPNO surface steps where a map, a rank, a count or a pair's class changes,
  and no path over a step was run ("The surface's steps" above).
- **A cut placed at an occupation gap.** `1/(n_a − n_x)` is what it is.
- **A sparse three-index density.** Γ is dense over every AO pair and aux
  function, 23 MB on butane and 160 MB on octane
  (`../mp2_gradient/notes/transform.md`, "The memory").
- **A local orbital response**: the z-vector equation and the Fock
  derivatives are the canonical DF ones, the latter two contractions where
  one would do.
- **Another basis**: everything is cc-pVDZ with cc-pVDZ-JKFIT.
- **A comparison of the multipliers with a canonical Λ.** `notes/lambda.md`
  has the map to PySCF's `l1`, `l2`; no run is behind it, only gate 1.

## The port plan

What each stage of `gradient` becomes on a card. Two ports come before it,
and **neither is started**: the energy's, `../ccsd/README.md`, "The port plan",
ten open issues
([#5949](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5949) to
[#5952](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5952),
[#5954](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5954),
[#5955](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5955) and
[#5957](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5957) to
[#5960](https://github.com/whatDiracIsCooking/FreeBreakfast/issues/5960)), and
the MP2 gradient's, `../mp2_gradient/README.md`, "The port plan", which has no
issue yet. **An adjoint is a ragged batch over its forward's descriptors**, as
there; the reverse adds the scatter into shared targets.

| Stage | Where | Becomes | Meets | First built by |
|---|---|---|---|---|
| `Choices::capture` | card, then host | the energy's own run, then the maps, ranks, counts and classes held, the dropped pairs' beside them | `fb-scf` for the DF-RHF; the energy's port whole | #5949 to #5960 |
| `frozen`'s two stages | card | the energy's stages at those choices, kept: what "What the reverse reads again" lists | the energy's port | #5952 to #5960 |
| `residual::Point::new` | card, dealt by pair | the residual's first pass: ragged GEMMs over one pair's blocks | `fb-core-gpu` (`gemm_strided_batched`), under #5950's planner | #5958, #5959 |
| `fock_term_adjoint`, `ring_term_adjoint`, `singles_residual_adjoint` | card, dealt by pair | the couplings backwards: GEMMs of a pair's size, stacked over k and l, and a **scatter-add** into every neighbour's parts | the same, and a scatter the tree does not have | this port |
| the parts', `ladder_adjoint`, `exchange_part_adjoint`, `dress_adjoint` | card, dealt by pair | ragged GEMMs over one pair's dressed blocks; no communication but `X̄`'s sum | the same | this port |
| `lambda::solve` | card, host for the norm | the amplitudes' loop with the transpose for the residual: a Jacobi division and DIIS; one division a weak pair at the end | `fb-recipes`' DIIS ring, as #5960 has it | this port |
| `blocks_adjoint`, `slab_adjoint` | card | a pair at a time: two triangular solves with its metric factor, M, GEMMs with Q, and a **scatter-add** into the integral sets and the metric | #5950's batched `trsm` (`fb-recipes`' `trsm` takes one matrix) | this port; the MP2 gradient's `local_fit` has the same shape and scatter |
| `spaces::orbitals_adjoint` | card | `Y` per space over its neighbours, ragged; one product with `S̃` a space | `fb-core-gpu` | the MP2 gradient's port, for pairs alone |
| `pno`, `invariant_domain_adjoint`, `exchange_block_adjoint` | card | the MP2 gradient's per-pair chain, with a second cut for a diagonal pair | `fb-core-gpu`; the batched `syevd` past `jacobi`'s 64 that #5955 decides | the MP2 gradient's port |
| `transform_adjoint` | card | an aux shell at a time, the forward's GEMMs reversed, and `Γ_K` | `fb-integrals`: #5954's unfitted, list-restricted entry | the MP2 gradient's port |
| `transform_like_adjoint` | card | the same loop's second half: two sets, the same `C̄_loc`, `P̃̄` and `Γ_K` | the same | this port |
| `projector_adjoint`, `localize_adjoint` | card; host for the localization's equations | as `../mp2_gradient/README.md` has them | `fb-core-gpu` (`gemm`) | the MP2 gradient's port |
| `crude_adjoint` | card | the MP2 gradient again, over the crude maps and the dropped pairs, with no amplitude to iterate | the MP2 gradient's port | that port |
| `explicit_gradient` | host; card for the three-centre and metric terms | Γ met with the derivative kernels an aux shell at a time, never held | `fb-integrals-host`; `fb-integrals`: `EriManager::three_center` takes a fitted store over two factors, not this Γ | the MP2 gradient's port |
| `relax`, `fock_gradient` | card | the z-vector equation, and one Fock contraction where the prototype makes two | `fb_scf::cphf` with `fb_recipes::pcg`; the DF gradient's pass | on main; `../mp2_gradient`'s port calls it |

**So the MP2 gradient's port first.** It would have built everything after
the blocks' adjoint but the second pair of sets and the second cut, and the
scatter with it. What is left for this one is the residual's transpose, its
solve, and the fitted blocks backwards.

### What the reverse reads again

Against the energy's descriptors and what it stores, sizes at C16 at the
defaults (`../ccsd/README.md`, "Sweeps and scaling"):

| Stored by the energy | C16 (GB) | The reverse reads it | So, on a card |
|---|---|---|---|
| the pair lists, the groups by size, the offsets | small | in every pass | uploaded once, resident; the descriptors of #5950's planner serve both directions |
| the undressed blocks, the second singles sets' among them, and the metric factors | 2.722 + 1.599 | **once an update of λ**, by the pass that dresses each pair again; once for `Point::new`, which the prototype makes twice; once more in the full pass, where the fit goes back through the same factor | #5957's choice stands, held within the grant or **staged pair by pair**: an update of λ moves what a residual does |
| the dressed set | — | made again a pair at a time | never stored, in either direction |
| each LMO's slab in its singles space | not in the table | by the Coulomb vector, in every update | resident |
| the overlaps | 0.286 | by every coupling, in every update | resident; their adjoints, as large, in the full pass alone |
| the doubles | 0.002 | in every update, with λ beside them and the DIIS ring | resident |
| every pair's parts at the converged t | not in the table | by the couplings, in every update | resident through the solve: made once, and small, `n²` and `n_occ n²` a pair (#5959) |
| `(i μ̃\|K)`, `(i j\|K)` | 0.108 + 0.006 | once, for `Q̄` and the exchange blocks | held; an adjoint each of the same size |
| `(μ̃ ν̃\|K)` | 1.038 | **once more, after λ**, for `Q̄` | #5954 does not hold it, so it is made again or staged; its adjoint is as large |
| `T_D`, the domain's K, the PNOs, Q | not in the table | once, in the pair chain | staged by pair |

### What decides its shape

- **`(μ̃ ν̃|K)` backwards.** The forward makes it an aux shell at a time and
  hands it to the blocks. The reverse meets the two in the other order: a
  pair's `Ī = L⁻ᵀ B̄` needs all of the pair's K, `Γ_K` all of the pairs at one
  K. So one of them is held or staged between: the set's adjoint, 1.0 GB at
  C16, or every pair's `Ī`, the size of the blocks. The first is less, and is
  what the prototype holds.
- **The scatters.** The prototype gives a task its own copy of every
  neighbour's parts, of the overlaps' adjoints and of the integral sets'. On a
  card the pairs of a batch write to one target: atomic, or colored so that no
  two pairs in a batch share a neighbour. Or a gather, one target q and its
  readers at a time, which needs the neighbour lists turned round on the host
  once: "p reads q" is not symmetric (`Bases::neighbours`).
- **What GPUs exchange.** The forward's couplings read other GPUs' parts,
  #5959's exchange; the reverse sends back their adjoints, the same sizes, to
  be summed, once an update, and `X̄` and the summed hole matrix's adjoint
  beside them. Nothing the size of a block crosses in either.
- **The ring.** 18 products a (k, l) an update, to the forward's 8, and 26
  in the full pass (`notes/ring.md`, "The count"). #5959 makes `t_il S K_kl`
  once per (i, l, k) for every j. The reverse has the mirror: `x̄ = S₁ᵀ M̄ S₄`
  lies in il's and kl's spaces and its products with t and K do not depend on
  j, so the sum over j comes first. The prototype does neither.
- **The ladder.** The forward holds one intermediate as large as `B̃_vv`
  beside it; the reverse holds one and the adjoint of `B̃_vv` itself, in every
  update. So a pair's least scratch is larger than the energy's, and a grant
  that fits the energy may not fit its gradient.

### Over canonical orbitals

`docs/ccsd_gradient.md` is the same method with whole spaces, built, as the
steps `ccsd_lambda`, `ccsd_density` and `ccsd_response`. **What carries over**:

- the Λ equations as the transpose of the residual over the T1-dressed
  three-index blocks, with the residual's walks, a Jacobi step and the DIIS
  ring on gpu0, and the rows of the other GPUs summed there;
- the z-vector equation, `fb_scf::cphf` with `fb_recipes::pcg`, and the
  frozen core's block as a division;
- its checks: the invariance of the energy under a rotation, which here is
  the asymmetry of `dᵀ d̄`, of a domain's rotation and of M;
- its normalisation, over pairs stored once: `notes/lambda.md`,
  "The normalisation".

**What does not**: its B is fitted once and globally, so it has no block
unfitted a pair, no overlap between spaces and no cut; its Γ3 is over the
whole `n_mo × n_mo` and meets the derivative integrals through
`EriManager::gradient_stores`, whose store is fitted and in two orbital
factors; its ladder is dealt by blocks of virtuals, where a pair's is one
small product; and its iterations read Λ1 off the dressed densities, where
this one takes the dressing back a pair at a time.

**The order**, each one PR after the energy's ten and the MP2 gradient's port:
the couplings backwards with their scatter; a pair's own terms and the
dressing backwards; the Λ solve, held to this prototype's multipliers; the
fitted blocks and the like-index sets backwards; the pair chain's second cut;
the step, held to both gates here. A design of record comes first, as
`docs/dlpno_ccsd.md` does for the energy (#5949).

## What a (T) gradient would add

`../ccsd/README.md`, "What (T) needs", is the energy's side, and
`../ccsdt/src/t0.rs` has a semicanonical (T0) energy over the same pairs: a
sum over triples, each a function of the converged singles and doubles, the
weak pairs' among them, the overlaps of the pairs' spaces with the triple's
TNOs, and integrals fitted in the triple's own domain. The triples'
amplitudes are a division, so they need no solve, but **the triples change
Λ**. So one pass over them, backwards, comes between the amplitudes and the
Λ solve. It gives the adjoint of W, and from it those of the triple's
fitted blocks, by `blocks_adjoint` for a set with three ends (`../ccsd`'s
`Blocks` is generic over them since #6241, the reverse is written for two);
the TNO cut's response, one more `1/(n_a − n_x)`, onto the triple's
density and so onto the doubles and the spaces of its three pairs; and the
triple's PAO domain, by `invariant_domain_adjoint`. What reaches the
singles and the strong doubles is added to the Λ equations' right-hand side,
an argument `lambda::solve` does not have; what reaches a weak pair's joins
its `t̄` before its division; the rest waits for the pair stage's own `Q̄` and
integral sets, and from there down this package is unchanged. The list of
triples, each one's class and its TNO count are frozen, three more places
for the surface to step. Leaving the off-diagonal `F_ij` out is what (T0)
means; the iterative (T) puts it back, couples the triples and needs
multipliers for them, a second solve like its own forward's.
