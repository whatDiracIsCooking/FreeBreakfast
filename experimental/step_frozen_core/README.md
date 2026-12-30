# `step_frozen_core`: the carried step with its core frozen

**The carried step cannot freeze its core today: it asks for the coupling,
and the QD-NEVPT2 coupling refuses a frozen core.** So this page measures the
step without its coupling, both QD states' gradients from one plan, with
`[nevpt2] frozen_core` false and true (#7116). On the L-RSB geometry at
CAS(10,10), freezing the 25 1s orbitals takes 40 % off the class walks
backwards and moves each gradient component by up to 6.9e-4 hartree/bohr.

| Question | Verdict |
|---|---|
| Frozen core in the carried step as it is, with its coupling | Not settled here: a frozen-core QD coupling does not exist. Setup refuses the config (below) |
| Frozen core in the gradients, as a speed lever | No port now. It saves 6.5 s of a 33.9 s step on the L-RSB geometry at CAS(10,10), at most 0.9 s of it the box's load, with every count equal. It moves each state's gradient by 6.4e-4 to 7.1e-4 hartree/bohr and the gap by 0.4 to 0.9 meV, and a step with a coupling cannot take it |
| Frozen core, to fit full L-RSB on a card | No port: the plan falls by 0.41 GiB of 43.39. Only B's MO corners shrink |
| One measured pair of full L-RSB steps | Not run: beyond the issue's bar. A step on the L-RSB geometry at CAS(10,10) is 34 to 39 s here, so the pair's six runs would fit the 90 minutes |

Every table is in [`tables.md`](tables.md). Every run and plan is one card's:
an NVIDIA GH200 480GB, 97.9 GiB, CUDA, under its lock, one run a hold, the
release binary at e1659c50f. HIP was not run.

## The refusal

`frozen_core = true` beside `[gradient] roots = [0, 1]` and
`[nac] states = [0, 1]`, on decapentaene, `--budget-only`:

```
[error] [options.rs:150] issue7116-nac-true.toml:26: [nac] beside [nevpt2] frozen_core, which freezes 10 orbitals: the QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false
```

It is by design (`docs/nevpt2_gradient.md`, "Frozen core": "The gradients
take `[nevpt2] frozen_core`; the coupling refuses it"). The same config with
`[gradient]` alone is accepted.

## What ran

- **Three variants** of [`../step_redundancy/`](../step_redundancy/workstation.md)'s
  path (`earlier`, `previous`, `step`, and `cold` from the converged
  CASSCF), each its own path:
  - all-electron, `[gradient]` alone;
  - frozen core, `[gradient]` alone;
  - the carried step as it is, all-electron with `[nac]`, to show what the
    coupling adds.
- **Three stand-ins:** PSB3 SA3-CAS(6,6), decapentaene SA2-CAS(10,10) and
  the L-RSB geometry at SA2-CAS(10,10). `true` freezes one 1s orbital on
  every C and N: 6 of 19 core orbitals, 10 of 31 and 25 of 88.
- **The plan is the carried step without its coupling.** It has two
  Z-vectors where the carried step has three, and no second forward walk.
- **Single runs on a shared box.** The load average at a run's start was 2
  to 17, and it shows: on the L-RSB geometry the all-electron step's
  Z-vector took 2.66 s and the frozen one's 1.80 s at equal products.

## The error

Frozen core less all-electron, between the two `cold` runs. The two `step`
runs give the same numbers to within a last digit.

| | PSB3 | Decapentaene | The L-RSB geometry |
|---|---:|---:|---:|
| QD gap, hartree | 0.039625 | 0.165336 | 0.070369 |
| Δgap, hartree | +1.38e-5 | +3.14e-5 | +2.65e-5 |
| Δgap, meV | +0.37 | +0.85 | +0.72 |
| Δgap, relative | +0.035 % | +0.019 % | +0.038 % |
| ΔE, either state, hartree | 1.51e-2 | 2.57e-2 | 6.56e-2 |
| max \|Δg\|, states 0 and 1, hartree/bohr | 6.4e-4, 6.8e-4 | 7.1e-4, 7.1e-4 | 6.9e-4, 6.9e-4 |
| ‖Δg‖, states 0 and 1 | 2.3e-3, 2.3e-3 | 2.9e-3, 2.9e-3 | 4.4e-3, 4.4e-3 |
| ‖Δg‖ / ‖g‖, states 0 and 1 | 0.70 %, 0.58 % | 4.05 %, 0.90 % | 3.97 %, 8.23 % |
| ‖g₁ − g₀‖, all-electron | 0.0916 | 0.3015 | 0.0961 |
| max \|Δ(g₁ − g₀)\|, hartree/bohr | 4.7e-5 | 1.7e-5 | 3.2e-5 |
| ‖Δ(g₁ − g₀)‖ / ‖g₁ − g₀‖ | 0.10 % | 0.01 % | 0.09 % |
| The coupling | refused | refused | refused |

- **Both states' gradients move by nearly the same vector.** The difference
  of the two gradients, which is what the gap's slope and a hop's momentum
  change feel, moves 15 to 40 times less than either gradient.
- **Each state's own force does move:** by 0.6 to 8 % of the gradient's
  norm. The largest share is where the gradient is small, state 1 of the
  L-RSB geometry near its minimum.
- **It is a different surface, not a drift.** Each gradient is the
  derivative of its own energy, so a trajectory with the core frozen
  throughout conserves its own total energy. The energies differ by 15 to
  66 mhartree, so one trajectory must keep one setting.
- **Against the fitting error the step already accepts:** JKFIT against the
  tightest acCD set moves a gradient component by 5e-5 to 7e-5 hartree/bohr
  ([`../step_aux/`](../step_aux/README.md)). The frozen core moves one by
  ten times that, and the difference of the two gradients by about as much
  as the fit does.
- **Not measured:** the states' overlaps between the two settings. The
  CASSCF is the same in both, and no state changed order.

Acceptance: each frozen `step` is its own frozen `cold` within 1.5e-7
hartree/bohr (7.0e-8, 1.5e-7 and 1.2e-7), against the bar of 1e-6, and so is
each all-electron one (`tables.md`, "Acceptance"). That difference is 2.6e-7
to 3.2e-6 of the largest gradient component; the 1e-6 relative bar is the
coupling's, and has nothing to hold here.

## The cost

The `step` runs, seconds on this card:

| | All-electron | Frozen core | All-electron, with `[nac]` |
|---|---:|---:|---:|
| **PSB3:** the steps' runs, s | 1.79 | 1.76 | 2.28 |
| The class walks backwards, s | 0.23 | 0.21 | 0.28 |
| **Decapentaene:** the steps' runs, s | 2.91 | 2.76 | 3.60 |
| The class walks backwards, s | 0.64 | 0.54 | 0.68 |
| **The L-RSB geometry:** the steps' runs, s | 33.91 | 27.37 | 37.50 |
| E[W]'s walk forward, s | 3.08 | 2.05 | 3.04 |
| The class walks backwards, s | 8.67 | 5.16 | 9.28 |
| of them Sijrs' reverse, s | 3.75 | 1.89 | 3.73 |
| sijr's reverse, s | 1.68 | 0.81 | 1.63 |
| srsi's reverse, s | 1.52 | 1.05 | 2.07 |
| The states' right-hand sides, s | 2.45 | 2.22 | 2.27 |
| The Lagrangian's Z-vector, s | 2.66 | 1.80 | 1.83 |
| The derivative pass, s | 4.25 | 3.64 | 4.77 |
| CASSCF macro iterations | 4 | 4 | 4 |
| J/K passes, the whole run | 257 | 257 | 295 |
| Z-vector products, a call each | 10, 10 | 10, 10 | 10, 10, 13 |
| Z-vector sigmas | 1348 | 1348 | 2192 |
| Syncs, the whole run | 92856 | 92750 | 108433 |
| Device peak, planned, GiB | 40.92 | 40.51 | 52.07 |
| `BMoCorners`, units and size | 520, 1.46 GiB | 495, 1.05 GiB | 520, 1.46 GiB |

- **The saving is in the walks, and the counts do not move.** On the L-RSB
  geometry the walks backwards lose 40 % and the forward walk 33 %. The
  classes with two core indices lose half (Sijrs, sijr), as the issue
  expected. Macro iterations, J/K passes, products and sigmas are equal,
  and the syncs differ by 0.1 %.
- **The whole step is 19 % shorter, some of it load.** Of the 6.5 s, 4.5 are
  the walks'. The Z-vector's 0.9 s is the box's load: its counts are equal,
  and the `[nac]` run's same row is the frozen run's.
- **The right-hand sides and the Z-vectors keep their rows.** They run over
  the whole core either way (`tables.md` has every row).
- **The small systems barely gain:** 2 % on PSB3 and 5 % on decapentaene.
- **What the coupling adds,** all-electron: a third Z-vector (13 products),
  38 J/K passes, 844 sigmas, 3.6 s on the L-RSB geometry and 11 GiB of the
  plan (Λ's and Γ's stores grow by half).

## Full L-RSB

`--budget-only` of the step at SA2-CAS(12,12) on this card at its default
cap, nothing run. All three plans are accepted.

| | All-electron | Frozen core | All-electron, with `[nac]` |
|---|---:|---:|---:|
| The peak: the plan's total, GiB | 43.39 | 42.98 | 54.77 |
| Scratch, packed, GiB | 5.58 | 5.58 | 6.14 |
| `EriRows`, B's rows | 2578, 2.71 GiB | 2578, 2.71 GiB | 2578, 2.71 GiB |
| `LambdaCore` | 87, 1.77 GiB | 87, 1.77 GiB | 87, 2.66 GiB |
| `BMoCorners` | 518, 1.44 GiB | 493, 1.03 GiB | 518, 1.44 GiB |
| `BMoWhole` | 1, 5.40 GiB | 1, 5.40 GiB | 1, 5.40 GiB |
| `GammaStores` | 530, 16.19 GiB | 530, 16.19 GiB | 530, 21.58 GiB |
| `LambdaRest` | 443, 9.02 GiB | 443, 9.02 GiB | 443, 13.53 GiB |

Every claim is granted in full. Freezing the core takes 25 units and
0.41 GiB off B's MO corners and nothing else: Λ and the stores are the whole
frame's. The two earlier points are zero-filled stand-ins at the shapes
setup names, which no byte of a plan reads.

## Running it

After the CMake build and `cargo build --release --target-dir target/cuda -p
fb-steps`, with `L` the L-RSB inputs' directory (`.temp/nevpt2/rsb/sim`):

```bash
python3 frozen.py run --system decapentaene      # the three variants
python3 frozen.py run --system psb3
python3 frozen.py run --system lrsb-cas10 --lrsb $L --timeout 2400
python3 frozen.py plans --lrsb $L
python3 frozen.py read --system decapentaene     # into frozen.json
python3 frozen.py page                           # tables.md
```

`run` and `plans` take the card's lock themselves, one hold a run, so never
wrap them. `run --system lrsb --lrsb $L` is full L-RSB's path, which was not
run. It needs numpy. The card's label is `frozen.py`'s `LABEL`: set it to
the card the runs are made on.
