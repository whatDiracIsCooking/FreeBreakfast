# dlpno/mp2_gradient — the DLPNO-MP2 correlation gradient, on the host

The analytic nuclear gradient of `../mp2`'s closed-shell DLPNO-MP2
correlation energy (milestone 113), in plain Rust over the tree's
device-free crates. `../README.md`, "The gradient", is the method: what is
differentiated, each adjoint and the hazards.

**Decided.** The gradient is the exact derivative of the **frozen**
energy `E_iterated + ΔE_PNO`: every map, count and rank held at the
reference geometry, `ΔE_DIP` left out. It is the correlation energy's
gradient alone, over the DF-RHF that energy starts from (`fb-host-scf`'s).
Two gates: at zero thresholds, a finite difference of PySCF's canonical
DF-MP2 energy; at the defaults, a finite difference of the frozen energy
itself.

A cargo package of its own outside the workspace
(`fb-dlpno-mp2-gradient`), so neither gate builds it: no GPU, no kernel
library, no CMake target.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, this package's and `../mp2`'s; they
need no Python.

The tables of "The close-out" below, as markdown, both parts in about five
minutes:

```bash
RAYON_NUM_THREADS=4 cargo run --release --locked --bin dlpno_gradient_terms   # [-- terms | gap]
```

## The modules

`src/lib.rs` declares every module of the milestone; each has its own file,
its test and its `notes/<module>.md`.

| Module | What | Checked by | Issue |
|---|---|---|---|
| `frozen` | the discrete choices captured at the reference, and the frozen energy in an orbital stage and a pair stage | equality with `dlpno_mp2` at the reference; the stages composed are the one call to the bit | #5751 |
| `harness` | the canonical gradient goldens, and the converged SCF goldens at the reference and along seeded directions (`reference/data/README.md`) | the sum rule, `CᵀSC = 1`, each golden's energies against the other's, `--check` | #5752 |
| `residual` | the Hylleraas functional's partial derivatives, the whole virtual Fock block's among them | an exact stencil, seeded | #5753 |
| `pno` | the pair-density chain and the PNO energies; the PNOs' response at a fixed count | central differences, seeded | #5754, #5755 |
| `pao` | the projector's adjoint and the fixed-rank domain's, complete and, for a rotation-invariant energy, with no energy denominator | central differences, seeded | #5756 |
| `local_fit` | the exchange block's adjoint, to the slabs and the packed metric | central differences, seeded | #5757 |
| `transform` | the sparse transformation's adjoint, to the LMO and PAO coefficients and the packed three-index density | exact stencils, seeded | #5758 |
| `boys` | the Foster–Boys gradient, Hessian-vector product and solve | symmetry, differences of the functional, and the solve's residual at converged LMOs | #5759 |
| `fock_gradient` | a density's fitted Fock matrix, and a matrix contracted with its derivative at that density | the goldens' `S C ε Cᵀ S`; central differences over geometries, seeded | #5760 |
| `localize` | the adjoint through the Foster–Boys maximum, `(C_val, dipoles, F_ao) → (C_loc, F_ij)` | central differences at converged LMOs | #5761 |
| `pairs` | the pair stage backwards | central differences of `frozen`'s pair stage, which the PNO response left out fails | #5762 |
| `orbitals` | the orbital stage backwards, and `frozen_adjoint`, the whole reverse pass | differences of the frozen energy in the orbitals and the Fock matrix, and of the orbital stage alone | #5763 |
| `explicit` | the integrals' adjoints contracted with their derivatives, a term per integral | differences of the frozen energy over geometries, C held and C following, and the translation sum rule | #5764 |
| `gradient` | the orbital response (`relax`), and `gradient`, the whole with its term table | the two gates; the response alone over the displaced SCFs | #5765 |
| `src/bin/` | `dlpno_gradient_terms`: the terms, the wall times and the gap without the PNO response | run to completion in release; its output is the tables below | #5766 |

## Conventions

`../mp2/README.md`, "Conventions", all of them: atomic units, column-major
`&[f64]`, the tree's AO order and normalization, C as core, valence,
virtual, and i, j, k over the valence LMOs alone. Beside them:

- **Adjoints**: `x_bar` in code, `X̄` in prose, has X's own layout, and
  `dE = Σ X̄ dX` over the elements stored. So a full symmetric matrix's
  adjoint is symmetrized, and a packed triangle's holds the sum of both
  orders off the diagonal. An adjoint accumulates into its target.
- **Gradients**: hartree per bohr, `3 A + k` for atom A and axis k.
- **Linear algebra**: `fb_dlpno_mp2::linalg`; `faer` directly only for
  what it does not wrap.

## Dependencies

Fixed by #5749 for the whole milestone: no later module edits
`Cargo.toml`, `Cargo.lock` or `src/lib.rs`. By path, `../mp2`
(`fb-dlpno-mp2`), `experimental/host_scf` (`fb-host-scf`) and the
device-free crates `fb-basis`, `fb-core`, `fb-integrals-host` and `fb-io`;
the rest are `../mp2`'s, at its versions, with `rand` and `rand_xorshift`
for the library too and `proptest` for tests only. `Cargo.lock` is
`../mp2`'s, with the two crates only `host_scf` needs (`rand_chacha`,
`ppv-lite86`) at the versions its lock holds.

## The close-out (#5766)

**The gradient passes both gates** (`tests/gradient.rs`,
`notes/gradient.md`), bar 1e-7 Eh/bohr: at zero thresholds within 1.2e-10
of the canonical DF-MP2 gradient on H2O, the dimer and butane, and at the
defaults within 1.7e-10 of the frozen energy's own difference on the dimer
and butane.

Every table below is from one run of the one binary, release, on **a
Claude cloud session: 4 cores, 15 GB, no GPU, `RAYON_NUM_THREADS=4`**, and
is reported, not gated. No GPU number exists for this prototype. Every
molecule starts from the pipeline's own DF-RHF (`Frozen::reference`), whose
residual's largest element is under 1e-9 hartree. No gate runs on octane.

### The terms, at the defaults

| Norm over the 3N components (Eh/bohr) | h2o_dimer | butane | octane |
|---|---|---|---|
| **gradient** | **5.6157e-2** | **2.3154e-2** | **3.1745e-2** |
| its largest component | 2.4473e-2 | 6.4229e-3 | 6.6866e-3 |
| overlap | 2.215e0 | 8.895e-1 | 2.377e0 |
| dipoles | 8.466e-5 | 7.843e-6 | 3.931e-5 |
| three-centre | 2.081e-1 | 1.494e-1 | 1.792e-1 |
| metric | 1.456e-1 | 1.343e-1 | 1.621e-1 |
| Fock | 4.113e-2 | 1.684e-2 | 2.208e-2 |
| orbital response | 1.884e-2 | 3.146e-2 | 7.844e-2 |
| energy-weighted | 2.184e0 | 9.116e-1 | 2.329e0 |
| overlap + energy-weighted | 3.197e-2 | 4.449e-2 | 9.646e-2 |
| the PNO response, inside the terms above | 1.121e-4 | 1.569e-3 | 3.399e-3 |

- The seven rows from "overlap" to "energy-weighted" sum to the gradient.
  "overlap" to "metric" are the integrals' derivatives at fixed orbitals
  and Fock matrix. The two overlap terms nearly cancel, so their sum is
  shown too.
- **"dipoles" is the one term that is the localization's response alone**,
  the Boys condition's dipole integrals. The rest of that response is in
  the valence orbitals' adjoint, and so inside the orbital-response and
  energy-weighted rows; the code does not separate it.
- **The PNO response is no term of its own**: it is the difference of two
  whole gradients, with and without it, and is spread over the rows above.
  It is 0.2% of the dimer's gradient, 7% of butane's and 11% of octane's.

| The frozen choices at the defaults | h2o_dimer | butane | octane |
|---|---|---|---|
| E_iterated + ΔE_PNO (Eh) | -0.40566926 | -0.58797433 | -1.16044332 |
| PNOs / pair | 21.19 | 42.54 | 32.43 |
| pairs with a dropped PNO / all | 36 / 36 | 91 / 91 | 325 / 325 |
| smallest kept-dropped occupation gap | 1.91e-9 | 2.50e-10 | 2.47e-10 |
| z-vector Fock builds | 14 | 13 | 15 |

So the response divides by as little as 2.5e-10, and butane meets its bar
all the same. A gap at or below 1e-10 of a pair's largest occupation is an
error (`notes/pno.md`), and no pair met it, here or in the scan below.

### The cost, beside one energy

| Wall time (s) | h2o_dimer | butane | octane |
|---|---|---|---|
| the DF-RHF alone | 0.05 | 0.65 | 5.61 |
| capture of the choices, a DF-RHF included | 0.16 | 1.62 | 13.04 |
| integrals | 0.00 | 0.01 | 0.02 |
| orbital stage | 0.06 | 0.62 | 4.71 |
| pair stage | 0.02 | 0.33 | 1.85 |
| **one energy**, the three above | **0.08** | **0.95** | **6.58** |
| pair stage backwards | 0.03 | 0.30 | 2.32 |
| orbital stage backwards | 0.06 | 0.71 | 4.70 |
| integral derivatives | 0.04 | 0.43 | 2.73 |
| orbital response | 0.04 | 0.49 | 6.94 |
| Fock derivatives | 0.17 | 1.41 | 11.93 |
| **gradient**, its energy included | **0.43** | **4.30** | **35.20** |
| gradient / energy | 5.2 | 4.5 | 5.4 |

One gradient costs 4.5 to 5.4 energies, the DF-RHF in neither. The pair and
the orbital stages backwards cost 0.9 to 1.3 of their forwards on butane and
octane. The Fock derivatives are the largest stage, a third of the whole:
they are two contractions, kept apart only for the table of terms, and one
would do for the total. They and the orbital response are the canonical
fitted J/K, with nothing local in them. "Capture" is a `dlpno_mp2` run up to
the residual's equations, that run's DF-RHF included; it is outside the
gradient's total, and `gradient` runs it first. The DF-RHF's own row is a
second run, for the split alone: on octane it is near half of the capture.

### The gradient without the PNO response

On butane, the full gradient against `PnoResponse::Unrelaxed`, which
leaves the kept-dropped rotation out:

| t_cut_pno | PNOs / pair | Largest component of the gradient | Response off: largest difference | Its norm | Slope from the row above | Full gradient: largest change from the last row | Smallest occupation gap |
|---|---|---|---|---|---|---|---|
| 1e-6 | 15.97 | 6.3776e-3 | 1.677e-3 | 3.009e-3 | — | 8.8e-5 | 7.82e-8 |
| 1e-7 | 27.23 | 6.4069e-3 | 1.744e-3 | 3.415e-3 | -0.02 | 8.1e-5 | 2.98e-9 |
| 1e-8 | 42.54 | 6.4229e-3 | 6.133e-4 | 1.569e-3 | 0.45 | 2.8e-5 | 2.50e-10 |
| 1e-9 | 58.26 | 6.4276e-3 | 6.963e-4 | 1.562e-3 | -0.06 | 5.2e-6 | 6.50e-11 |
| 1e-10 | 72.79 | 6.4292e-3 | 4.175e-4 | 1.132e-3 | 0.22 | 0.0e0 | 1.41e-12 |

**The square root the milestone estimated is not what is measured: the
fitted slope is 0.16**, and not a clean power, 0.45 in one decade and
about zero in two. Leaving the response out is an error of a tenth of the
largest component at the default `t_cut_pno` and still 6.5% of it at
1e-10, while the full gradient at 1e-8 is already within 2.8e-5 of its own
value at 1e-10. So tightening `t_cut_pno` does not stand in for the response.

**"Unrelaxed" is one definition, and the gap is of that definition.** It
holds each PNO a fixed combination of its domain's quasi-canonical PAOs,
and those move with the geometry (`notes/pairs.md`, "Decisions"). A domain
keeps every overlap direction above `s_cut`, 1e-8 of the largest, so it
keeps near-redundant ones, which turn fast. Cutting them harder, with the
rest unchanged:

| Response off: largest difference, t_cut_pno | s_cut 1e-8 | s_cut 1e-6 | s_cut 1e-4 | s_cut 1e-3 |
|---|---|---|---|---|
| 1e-6 | 1.677e-3 | 8.203e-4 | 4.925e-4 | 4.538e-4 |
| 1e-7 | 1.744e-3 | 7.392e-4 | 6.080e-4 | 4.939e-4 |
| 1e-8 | 6.133e-4 | 3.797e-4 | 9.834e-5 | 1.213e-4 |
| 1e-9 | 6.963e-4 | 2.292e-4 | 2.847e-5 | 2.663e-5 |
| 1e-10 | 4.175e-4 | 1.590e-4 | 2.804e-5 | 4.098e-6 |
| **fitted slope** | **0.16** | **0.19** | **0.38** | **0.54** |

At `s_cut` = 1e-3 the slope is 0.54, the square root's, and the gap at
`t_cut_pno` = 1e-10 is a hundred times smaller. So most of the gap at the
defaults comes with the near-redundant directions. That it is their motion
the response undoes is the reading of these numbers, not something
measured apart.

## What the milestone's issues had wrong

Found while building, and corrected in the modules; each note has the
measurement.

- **The whole virtual Fock block, not the PNO energies alone.** A rotation
  among a pair's kept PNOs was taken to be free. It is not at fixed e: the
  converged `D[T]` and the semicanonical one that `ΔE_PNO` subtracts
  differ off the diagonal. The adjoint is the whole `f̄`
  (`notes/residual.md`, `notes/pno.md`), and likewise the whole `φ̄` of a
  domain's PAO Fock block, which removes every `1/(ε_a − ε_b)`
  (`notes/pao.md`, "What the caller provides").
- **The residual enters the energy at first order, not second**: Eq. 14's
  energy is the Hylleraas functional less `⟨R, T̃⟩` (`notes/frozen.md`,
  "The residual's tolerance"). So the gradient and every small stencil run
  at a residual of 1e-13.
- **The stencils' steps.** The bars stood; the steps did not:
  - a domain's 1e-4 was the planted overlap gap itself; 1e-8
    (`notes/pao.md`, "The domain's step");
  - 1e-3 bohr, or 1e-4 in C, at orbitals that do not follow the atoms
    turns the 1s PAOs, whose projected norm is 1.3e-3, into the core; 1e-6
    and below with four points (`notes/frozen.md`, "Differencing it",
    `notes/explicit.md`, `notes/orbitals.md`);
  - the metric's 1e-6 of its smallest eigenvalue is under the solve's
    rounding; 1e-2 of it (`notes/local_fit.md`);
  - a two-point difference truncates past the bar for the eigenvectors at
    a gap of 1e-2 (`notes/pno.md`), the Boys gradient (`notes/boys.md`)
    and the Fock derivative, 2.6e-7 at 1e-3 bohr
    (`notes/fock_gradient.md`): four or five points, or a smaller step.
- **An SCF stopped on its energy alone is not converged enough for a
  gradient.** The correlation energy is first order in the SCF's residual,
  and at 1e-10 in the energy gate 1's error was up to 1.4e-8, a hundred
  times today's (`notes/gradient.md`, "Decisions"). `reference/gradients.py`
  stops on the orbital gradient too, and so do `../mp2`'s goldens and its
  own DF-RHF since #5789.

## What the prototype did not build

- **`ΔE_DIP`'s derivative.** It is below `t_cut_pre` per dropped pair and
  zero on all three molecules here, which drop none; the alkanes first
  drop pairs at C12 (`../mp2/README.md`).
- **A cut placed at an occupation gap.** `t_cut_pno` cuts where it falls,
  and `1/(n_a − n_x)` is what it is; a gap at rounding is an error.
- **The SCF energy's gradient.** What is returned is the correlation
  energy's alone; a total gradient adds the DF-RHF one.
- **A geometry optimization or dynamics.** The derivative is the frozen
  energy's. The DLPNO surface steps where a map, a rank or a count
  changes, and no path over such a step was run.
- **A sparse three-index density.** Γ is dense over every AO pair and aux
  function, 23 MB on butane and 160 MB on octane, though it is exactly
  zero outside the maps (`notes/transform.md`, "The memory"), and it grows
  as N³. The dipoles' and the Fock terms are dense too.
- **A local orbital response.** The z-vector equation and the Fock
  derivatives are the canonical DF ones.

## The port plan

What each stage of `gradient` becomes on a card, as `../mp2/README.md`'s
"The port plan" has it for the energy. **An adjoint is a ragged batch over
the same descriptors as its forward**: the host builds each list once, the
blocks sort into the same groups by size, and the reverse launches read
them again. What the reverse adds is a scatter into shared targets, where
the forward only gathered.

| Stage | Where | Becomes | Meets |
|---|---|---|---|
| `Frozen::capture` | card, then host | the energy's own run on the card, the DF-RHF first; on the host the maps, ranks, counts and partner lists, and from them the batch descriptors both passes read, uploaded once | the energy's own port, its steps 0 to 8 (`fb-scf` for the DF-RHF) |
| `residual::partials` | card | ragged GEMMs per pair and per partner, four products a partner where the residual takes two; `F̄_ij` summed on the host | `fb-core-gpu` (`gemm_strided_batched`) |
| `pno` | card | per pair, by block size: GEMMs, one denominator division, and the pair density's eigenproblem again for the dropped vectors, unless the forward keeps them | `fb-core-gpu`; the batched `syevd` the energy's port lacks too |
| `pao::invariant_domain_adjoint` | card | per pair: GEMMs and one division by `s_a − s_x`, from the forward's kept and dropped eigenvectors | `fb-core-gpu` |
| `local_fit` | card | per pair: two triangular solves with the forward's Cholesky factor, two GEMMs, and a **scatter-add** into the slabs and the metric, which pairs share | `fb-recipes` (`trsm`); a scatter kernel the tree does not have |
| the overlaps' adjoint (`pairs`) | card | `Y^p` per pair over its partners, ragged; then one product with `S̃` | `fb-core-gpu` |
| `transform` | card | per aux shell K: the three-centre block again, the forward's two GEMMs reversed, and `Γ_K` | `fb-integrals` (the unfitted, list-restricted entry the energy's port needs) |
| `pao::projector_adjoint` | card | a few GEMMs over `nao × nao` | `fb-core-gpu` (`gemm`) |
| `localize`, `boys` | host | conjugate gradients in `n (n − 1) / 2` unknowns, 300 on octane, on three `n × n` matrices; the GEMMs around it with C on the card | none; `fb-core-gpu` (`gemm`) |
| `explicit`: overlap, dipoles | host | one-electron derivatives, as the forward integrals are | `fb-integrals-host` |
| `explicit`: three-centre, metric | card | Γ contracted with the derivative kernels **one aux shell at a time as `transform` makes it, so that Γ is never held** | `fb-integrals` (`EriManager::three_center`, which takes the canonical MP2 gradient's fitted Γ, not this one) |
| `gradient::relax` | card | the z-vector equation, two Fock builds beside it | `fb-scf` (`cphf`), `fb-integrals` |
| `fock_gradient` | card | one contraction, `F̄_ao` with the response added, where the prototype makes two | `fb-integrals` (the DF gradient's pass), `fb-integrals-host` |
| the sums, the checks | host | the terms, the two asymmetries per pair, the smallest gaps | none |

Three things decide the port's shape:

- **The accumulators.** The prototype gives each thread a copy of the
  slabs', the metric's and two `nao × nao` adjoints. On a card the pairs of
  a batch write to one target, so the scatter is atomic, or the batches are
  colored so that no two pairs in one share an LMO; the metric needs the
  atomic one either way, since any two pairs may share fitting functions.
- **What the forward keeps.** The reverse reads every pair's `T_D`, fitted
  K, PNOs and `Q`, and the slabs: the pair stage's memory is held for the
  whole gradient, or recomputed per batch.
- **The canonical part exists.** `fb-mp2`'s gradient (`docs/mp2_gradient.md`)
  is the same z-vector equation, energy-weighted density and Fock
  derivative over canonical orbitals; what is new for DLPNO is everything
  above `gradient::relax`.
