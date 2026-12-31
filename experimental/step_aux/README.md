# `step_aux`: the carried step over smaller auxiliary sets

**An acCD set at 1e-4 can replace cc-pVDZ-JKFIT in the carried step.** It has
17 to 18 % fewer functions, and on all three systems its answers are closer to
those of the tightest acCD set run than JKFIT's are. Going from JKFIT to it
moves the gap by at most 1.5 meV, a gradient component by at most
6.9e-5 hartree/bohr and the coupling by under 0.1 % (#7117).

**On a target card it saves the step no time** (#7746). On a GH200 the L-RSB
geometry's carried step passes every bar over cc-pVDZ-acCD-4-4, at equal
solver counts, and its `execute` takes 38.1 s against JKFIT's 36.7, one run
each. What the J/K passes and the walks gain, the derivative pass and two host
sums lose ("On a target card" below).

| Set | Functions, full L-RSB | Verdict |
|---|---:|---|
| cc-pVDZ-JKFIT, in use today | 2578 | The reference below. Its fitting error is the largest of the four |
| cc-pVDZ-acCD-6-6, carried | 2515 | No port: 2 % fewer functions, and the L-RSB geometry's run is no faster (1076 s against 1047, under a heavier host load) |
| acCD at 1e-5 | 2290 | No port: 11 % fewer. Its answers are closer to the tightest set's than 1e-4's, by less than either gains on JKFIT |
| acCD at 1e-4, carried as cc-pVDZ-acCD-4-4 | 2109 | Port: 18 % fewer functions, 0.49 GiB less of B, 8.6 GiB less host memory, and the L-RSB geometry's run at 900 s against 1047 on the gfx1200. No faster on the GH200, which holds everything on the card |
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
- **The generated sets** are `fbf-accd`'s, with both thresholds at 1e-5 or
  1e-8, read by path; `aux.py sets` writes them to `sets/`, which git ignores,
  in about a second each. The 1e-4 one is `data/aux_basis/`'s
  cc-pVDZ-acCD-4-4 (#7430), whose shells `fbf-accd` writes at 1e-4.
- **The target card's runs** are apart, in "On a target card".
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

## On a target card

The L-RSB geometry at CAS(10,10), cc-pVDZ-JKFIT against the carried
cc-pVDZ-acCD-4-4 (#7746).

- **The card:** one NVIDIA GH200 480GB, under its lock, the release binary at
  4c1d858ba, 2026-12-31, at the card's default cap, which grants every claim
  over both sets. One run each, on a shared host at a load of 7 to 17 of 64
  cores, so a stage's difference of a few tenths is not resolved.
- **The two starts:** `cold`, from the set's own `converged`; and `step`, the
  carried start at the carried step's looser tolerances, reached from the same
  `converged` over `earlier` and `previous`, as `../step_redundancy/` runs it.

Every bar holds, and the errors are the same at both starts:

| | Bar | `cold` | `step` |
|---|---:|---:|---:|
| CASSCF macro iterations, JKFIT and acCD | equal | 5, 5 | 4, 4 |
| Hessian products | equal | 25, 25 | 20, 20 |
| Z-vector products, states 0, 1 and h_PQ | equal | 31, 31, 34 over both | 10, 10, 13 over both |
| Δgap, meV | 1.5 | +0.41 | +0.41 |
| max \|Δg\|, hartree/bohr | 7e-5 | 4.5e-5 | 4.5e-5 |
| Coupling, largest \|Δ\| | 0.1 % | 0.063 % | 0.063 % |
| The smaller state overlap | 0.999999 | 0.9999996 | 0.9999996 |

The seconds, every stage of which is in [`tables.md`](tables.md):

| s | `cold`, JKFIT | acCD-4-4 | `step`, JKFIT | acCD-4-4 |
|---|---:|---:|---:|---:|
| The J/K passes, all | 17.30 | 14.14 | 9.18 | 7.53 |
| The class walks backwards | 9.06 | 8.25 | 8.60 | 8.27 |
| The derivative pass | 4.77 | 7.94 | 4.71 | 7.84 |
| of it, its kernels | 2.24 | 5.94 | 2.21 | 5.95 |
| `gradient`'s metric terms, host | 0.19 | 1.42 | 0.20 | 1.45 |
| `nac`'s one-electron terms, host | 0.34 | 1.57 | 0.34 | 1.59 |
| `execute` | 49.36 | 48.81 | 36.69 | 38.09 |
| The plan and its allocations, before it | 9.04 | 5.26 | 6.03 | 4.46 |
| The process, wall | 58.89 | 54.53 | 43.24 | 43.05 |

- **The J/K passes gain what the set promises,** 18 % at either start.
- **The derivative pass loses 3.1 to 3.2 s at both,** all of it in its
  kernels, which take 2.7 times JKFIT's. acCD-4-4 has 667 aux shells against
  924 but 6267 primitives against 924. The likely cause is that contraction,
  as on the gfx1200; it was not isolated.
- **Two host sums lose 1.2 s each.** They run side by side, so `execute`
  loses 1.2 s, not 2.5.
- **The carried start makes it worse, not better.** It cuts the solves, where
  the set gains, and leaves the derivative pass, where it loses. Everything
  but the pass and the two sums falls by 4.7 s in `cold` and by 2.7 s in
  `step`.
- **Before `execute`, acCD-4-4's plan and allocations take 1.6 s less in
  `step`.** With them the two processes tie. The reason was not looked for.
- **The size of the net is not resolved.** acCD-4-4's `execute` less JKFIT's
  is +1.4 s in `step`, -0.5 in `cold`, and +0.2 and -1.0 in `earlier` and
  `previous`, one pair each. The derivative pass's loss is in all four.
- **It does save memory:** 43.3 GiB of the card planned against 52.1.

So on a target card the reason to choose the set is its accuracy or its
memory, not the step's time, until its contracted shells cost less in the
derivative kernels.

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

`cc-pVDZ-acCD-4-4` is in `data/aux_basis/`, an opt-in by name (#7430). As the
step's own set it would move every reference made over JKFIT, by up to 7e-5
hartree/bohr on a gradient, well past the step's 1e-6 bars, so the step's
configs keep JKFIT.

## Running it

After the CMake build and `cargo build --release --target-dir target/hip -p
fb-steps -p fb-tools-stamps`, with `L` the L-RSB inputs' directory:

```bash
python3 aux.py sets                                # writes sets/
python3 aux.py plans --lrsb $L                     # no card
python3 aux.py run --system decapentaene           # the four sets
python3 aux.py run --system lrsb-cas10 --lrsb $L --timeout 2100
python3 aux.py read --system decapentaene          # into aux.json
python3 aux.py run --system lrsb-cas10 --lrsb $L --card cuda --sets jkfit,accd-4 \
    --runs converged,cold,earlier,previous,step    # a target card's
python3 aux.py read --system lrsb-cas10 --card cuda
python3 aux.py page                                # tables.md
```

`plans` reads the staged config `../step_redundancy/ledger.py plans` leaves in
its `runs/plans/`. `run` takes the card's lock itself, one hold a run, so never
wrap it, unless with `--held`, which leaves the lock to the caller. On the
gfx1200 a `cold` run is 15 s on PSB3, 50 s on decapentaene and 15 to 18
minutes on the L-RSB geometry; on the GH200 a run of that geometry is 43 to
59 s. It needs numpy.
