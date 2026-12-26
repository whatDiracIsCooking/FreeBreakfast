# `step_aux`: the carried step over smaller auxiliary sets

**An acCD set at 1e-4 can replace cc-pVDZ-JKFIT in the carried step.** It has
17 to 18 % fewer functions, and on all three systems its answers are closer to
those of the tightest acCD set run than JKFIT's are. Going from JKFIT to it
moves the gap by at most 1.5 meV, a gradient component by at most
6.9e-5 hartree/bohr and the coupling by under 0.1 % (#7117).

| Set | Functions, full L-RSB | Verdict |
|---|---:|---|
| cc-pVDZ-JKFIT, in use today | 2578 | The reference below. Its fitting error is the largest of the four |
| cc-pVDZ-acCD-6-6, carried | 2515 | No port: 2 % fewer functions, and the L-RSB geometry's run is no faster (1076 s against 1047, under a heavier host load) |
| acCD at 1e-5 | 2290 | No port: 11 % fewer. Its answers are closer to the tightest set's than 1e-4's, by less than either gains on JKFIT |
| acCD at 1e-4 | 2109 | Port: 18 % fewer functions, 0.49 GiB less of B, 8.6 GiB less host memory, and the L-RSB geometry's run at 900 s against 1047 |
| Any of them, to fit full L-RSB on the RTX 3080 | | No port: the smallest cap falls by 131 MiB at most, and the default cap is still refused |

Every table is in [`tables.md`](tables.md).

**No number here is an error against exact integrals.** Every run is the same
density-fitting approximation, compared with the same approximation over
another set. No conventional-ERI run was made.

## What ran

- **The run:** the `cold` run of [`../step_redundancy/`](../step_redundancy/workstation.md),
  one plan for both QD states' PC-QD-NEVPT2 gradients and their coupling. It
  starts from a `converged` CASSCF that each set makes for itself.
- **The card:** one gfx1200 (16 GB, HIP), under its lock, one run each, the
  release binary at dc22e5ef0. The RTX 3080 ran nothing. Seconds are this
  card's.
- **The generated sets** are `free-breakfast-accd`'s, with both thresholds at
  1e-5 or 1e-4, read by path. They are not in `data/aux_basis/`; `aux.py sets`
  writes them to `sets/`, which git ignores, in about a second each.
- **A fifth set, acCD at 1e-8,** ran on PSB3 and decapentaene only, to show
  which of the four is nearest the family's limit. On the L-RSB geometry that
  role is acCD-6-6's.
- **Every run converged** at the step's tolerances. The CASSCFs' final orbital
  gradients are under 5.1e-8, and the Z-vectors end at 0.42 to 0.60 of
  their tolerances.

## What each set changes

Against cc-pVDZ-JKFIT, the larger of the two states' values:

| System | Set | Functions | Δgap, meV | max \|Δg\|, hartree/bohr | Coupling, largest \|Δ\| |
|---|---|---:|---:|---:|---:|
| PSB3 CAS(6,6), gap 1.08 eV | JKFIT | 604 | | | |
| | acCD-6-6 | 594 | +0.34 | 6.8e-5 | 0.03 % |
| | acCD 1e-5 | 540 | +0.34 | 6.4e-5 | 0.03 % |
| | acCD 1e-4 | 501 | +0.28 | 6.9e-5 | 0.04 % |
| Decapentaene CAS(10,10), gap 4.50 eV | JKFIT | 976 | | | |
| | acCD-6-6 | 970 | +1.46 | 5.4e-5 | 0.02 % |
| | acCD 1e-5 | 880 | +1.44 | 5.5e-5 | 0.02 % |
| | acCD 1e-4 | 808 | +1.47 | 5.1e-5 | 0.02 % |
| The L-RSB geometry, CAS(10,10), gap 1.91 eV | JKFIT | 2578 | | | |
| | acCD-6-6 | 2515 | +0.39 | 5.0e-5 | 0.05 % |
| | acCD 1e-5 | 2290 | +0.39 | 5.0e-5 | 0.05 % |
| | acCD 1e-4 | 2109 | +0.41 | 4.5e-5 | 0.06 % |

The three acCD sets move away from JKFIT by nearly the same amount, so most
of that move is JKFIT's. Against the tightest acCD set instead:

| System, its tightest set | Set | Δgap, meV | max \|Δg\|, hartree/bohr | Coupling, largest \|Δ\| |
|---|---|---:|---:|---:|
| PSB3, 1e-8 | JKFIT | -0.33 | 6.8e-5 | 0.02 % |
| | acCD 1e-4 | -0.05 | 6.6e-6 | 0.03 % |
| Decapentaene, 1e-8 | JKFIT | -1.46 | 5.5e-5 | 0.02 % |
| | acCD 1e-4 | +0.01 | 4.3e-6 | under 0.005 % |
| The L-RSB geometry, 1e-6 | JKFIT | -0.39 | 5.0e-5 | 0.05 % |
| | acCD 1e-4 | +0.02 | 1.4e-5 | 0.01 % |

- **PSB3's coupling is the one exception:** there JKFIT and acCD 1e-4 are
  about equally far from the tightest set.
- **The tightest set is of the same family,** so an error common to all acCD
  sets would not show. The outside evidence is `data/aux_basis/README.md`'s:
  on CO, against RHF with exact integrals, acCD-6-6 is off by 2.0e-5 hartree
  and JKFIT by 2.4e-4.
- **The states are matched by overlap,** computed between each pair of runs'
  QD states: each is at least 0.999999 with its own partner. No state
  changed order. The coupling's sign flips between some runs, a free choice of
  each CASSCF, and is aligned before comparing.
- **The absolute energies move more,** by up to 2.1e-3 hartree on the L-RSB
  geometry, nearly the same for both states. One trajectory must keep one set.

## Is that small for dynamics?

- **The gap: yes.** PC-NEVPT2's own mean error on vertical excitation energies
  is 0.13 eV ([Sarkar, Loos, Boggio-Pasqua and Jacquemin, JCTC 18, 2418
  (2022)](https://arxiv.org/abs/2111.15386), 284 states). The largest move
  here, 1.5 meV, is about a ninetieth of that.
- **The gradients: yes, on decapentaene.** On its upper state, JKFIT to acCD
  1e-4 changes the whole gradient by 1.7e-4 hartree/bohr in norm. A move of
  1 bohr straight along that change is worth 0.17 mhartree. Over 40 steps of
  0.5 fs on that state
  ([`../step_trajectory/`](../step_trajectory/README.md)), the integrator alone
  moves the total energy by up to 0.24 mhartree, and the mean kinetic energy
  is 43.6.
- **The coupling: no sourced yardstick.** It moves by under 0.1 %.
- **JKFIT's own error is a yardstick for all three,** since the step already
  accepts it. On the gradients acCD 1e-4 is 3.5 to 13 times closer to the
  tightest set than JKFIT is.
- **A trajectory conserves its energy over any of the sets,** because each
  gradient is the exact derivative of its own set's energy. The error is a
  slightly different surface, not a drift.
- **Tested on H, C and N in cc-pVDZ alone,** at gaps of 1.08 eV and more. At
  an intersection a shift of 0.3 meV moves where the surfaces meet, which was
  not measured.

## What it saves

- **The solvers do the same work over every set:** equal macro iterations,
  Hessian products, CASSCF J/K calls and Z-vector products, sigmas within
  2 %. The saving is in the cost of each pass, not in their number.
- **On the L-RSB geometry** acCD 1e-4 makes 17 % fewer syncs, plans
  10.24 GiB of the card against 11.60, and takes 900 s against 1047. Every
  large stage is shorter. These are single runs on a shared box.
- **The derivative pass gains least, and acCD-6-6 and 1e-5 make it slower:**
  145 and 123 s against JKFIT's 109 on the L-RSB geometry, 1e-4 105 s. On
  PSB3 every acCD set takes 2.6 to 3 times JKFIT's 1.35 s, so PSB3's whole run
  is slower over all of them. The likely cause is contraction: JKFIT has one
  primitive a shell, and the three acCD sets 9 to 13. That was not isolated.

## Full L-RSB

`--budget-only` of the carried step, SA2-CAS(12,12), nothing run:

| | JKFIT | acCD-6-6 | acCD 1e-5 | acCD 1e-4 |
|---|---:|---:|---:|---:|
| Aux functions | 2578 | 2515 | 2290 | 2109 |
| Smallest accepted device cap, MiB | 7636 | 7618 | 7555 | 7505 |
| RTX 3080 at its default cap, 4.87 GiB | refused | refused | refused | refused |
| B's rows held at 8000 MiB, either card | 338 | 355 | 413 | 459 |
| Λ's core rows held on the gfx1200, default cap, of 87 | 48 | 52 | 68 | 84 |
| Host memory, GiB | 44.6 | 43.5 | 39.4 | 36.0 |

The step's scratch is 6.0 to 6.1 GiB over every set, so the set barely moves
the smallest cap. The plans need no card: they were made with none visible,
by the HIP build, at each card's cap written out. JKFIT's four agree with
`../step_redundancy`'s, made on the two cards, in every total and grant. A
plan's host verdict depends on what the box has free, and is left out.

## What a port would need

`cc-pVDZ-acCD-4-4` in `data/aux_basis/`, or the step's config pointed at a
file. Every reference made over JKFIT would move, by up to 7e-5 hartree/bohr
on a gradient, well past the step's 1e-6 bars.

## Running it

After the CMake build and `cargo build --release --target-dir target/hip -p
fb-steps -p fb-tools-stamps`, with `L` the L-RSB inputs' directory:

```bash
python3 aux.py sets                                # writes sets/
python3 aux.py plans --lrsb $L                     # no card
python3 aux.py run --system decapentaene           # the four sets
python3 aux.py run --system lrsb-cas10 --lrsb $L --timeout 2100
python3 aux.py read --system decapentaene          # into aux.json
python3 aux.py page                                # tables.md
```

`plans` reads the staged config `../step_redundancy/ledger.py plans` leaves in
its `runs/plans/`. `run` takes the card's lock itself, one hold a run, so never
wrap it. A `cold` run is 15 s on PSB3, 50 s on decapentaene and 15 to 18
minutes on the L-RSB geometry. It needs numpy.
