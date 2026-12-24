# study — the truncation error, what each response is worth, and the cost

`src/bin/dlpno_ccsd_gradient_study.rs` (#6229), reported and not gated:

```bash
cargo run --release --locked --bin dlpno_ccsd_gradient_study -- <part> [<molecule>...]
```

Every table is from one run of one part, `truncation`, `responses`, `terms`,
`steps` or `zero`, on **a Claude cloud session: 4 cores, 16 GB, no GPU, 4
rayon threads**, release, with nothing else running, on the branch commit main
has as d13f38be (#6227), before main's #6241 and #6311, with this binary
added; on both of those, `truncation` on h2o_dimer and `responses` on butane
print the same energies and gradients. Wall times are one run each and only as
steady as a shared host: in two runs of `truncation` one row took 26 s and
then 38 s, with every energy and gradient the same. Energies are in hartree,
gradients in hartree per bohr. "3e-4" is a geometry optimizer's usual bound on
the gradient's largest component.

## In short

- **Every default is tight enough for the gradient by that measure**: against
  canonical DF-CCSD the largest error is 1.3e-4 on butane and 1.5e-4 on
  h2o_dimer, half of 3e-4. That is two small molecules, not a bound, and the
  margin is a factor of two.
- **Loosening `t_cut_pairs` by ten is not**: h2o_dimer is then 6.5e-4 out.
- **The PNO response cannot be left out**: 2.1e-3 on butane, 5.0e-3 on octane.
  The weak pairs' multipliers and `ΔE_crude`'s derivative could be at the
  defaults, at 2.2e-5 and 3.2e-5 on octane, and only the second saves time
  that was measured, 7% of the gradient.
- **A gradient costs about four frozen energies**, the Λ solve the largest
  part of it: 1.7 to 2.4 times the whole pair stage's time, at one or two
  updates more.
- **At zero thresholds butane's gradient is the canonical one** to 3.5e-11.

## The truncation error

Against #6198's canonical gradient, one threshold moved at a time, the rest at
their defaults: `t_cut_pno` 3.33e-7, `t_cut_pairs` 1e-4 with the two cutoffs
tied to it, `singles_pno_scale` 0.03. Loose and Tight are `../ccsd`'s presets,
the defaults its Normal.

### butane

The canonical gradient's largest component is 7.462e-3, its norm 2.782e-2.

| Setting | E − canonical | Largest error of the gradient | Its norm | Largest / 3e-4 | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Seconds |
|---|---|---|---|---|---|---|---|---|
| **the defaults** | 7.77e-4 | 1.33e-4 | 2.43e-4 | 0.44 | 82 / 9 / 0 | 22.5 / 38.7 | 2.5e-8 / 1.4e-9 | 25 |
| `t_cut_pno` 1e-6 | 1.12e-3 | 9.43e-5 | 1.96e-4 | 0.31 | 82 / 9 / 0 | 17.1 / 33.2 | 7.8e-8 / 2.7e-9 | 18 |
| `t_cut_pno` 1e-7 | 4.64e-4 | 6.97e-5 | 2.19e-4 | 0.23 | 82 / 9 / 0 | 29.0 / 43.9 | 3.0e-9 / 6.0e-10 | 35 |
| `t_cut_pno` 1e-8 | 1.28e-4 | 5.25e-5 | 8.54e-5 | 0.18 | 82 / 9 / 0 | 44.5 / 54.5 | 2.5e-10 / 5.3e-11 | 102 |
| `t_cut_pairs` 1e-3 | 2.46e-3 | 1.34e-4 | 4.46e-4 | 0.45 | 37 / 45 / 9 | 26.1 / 38.7 | 2.5e-8 / 1.4e-9 | 27 |
| `t_cut_pairs` 1e-5 | 7.54e-4 | 1.35e-4 | 2.53e-4 | 0.45 | 91 / 0 / 0 | 21.0 / 38.7 | 2.5e-8 / 1.4e-9 | 25 |
| `singles_pno_scale` 1 | 8.10e-4 | 1.38e-4 | 2.59e-4 | 0.46 | 82 / 9 / 0 | 22.5 / 23.5 | 2.5e-8 / 4.3e-8 | 24 |
| `singles_pno_scale` 1e-1 | 7.85e-4 | 1.31e-4 | 2.42e-4 | 0.44 | 82 / 9 / 0 | 22.5 / 32.6 | 2.5e-8 / 1.5e-9 | 25 |
| `singles_pno_scale` 1e-2 | 7.71e-4 | 1.39e-4 | 2.59e-4 | 0.46 | 82 / 9 / 0 | 22.5 / 43.7 | 2.5e-8 / 3.1e-10 | 31 |
| `singles_pno_scale` 1e-3 | 7.55e-4 | 1.44e-4 | 2.68e-4 | 0.48 | 82 / 9 / 0 | 22.5 / 54.5 | 2.5e-8 / 5.3e-11 | 38 |
| Loose | 3.07e-3 | 1.75e-4 | 5.88e-4 | 0.58 | 37 / 45 / 9 | 18.8 / 28.2 | 1.1e-7 / 2.9e-8 | 18 |
| Tight | 1.78e-4 | 6.61e-5 | 1.09e-4 | 0.22 | 91 / 0 / 0 | 34.4 / 49.0 | 1.5e-9 / 1.4e-10 | 61 |

### h2o_dimer

The canonical gradient's largest component is 2.374e-2, its norm 5.455e-2.

| Setting | E − canonical | Largest error of the gradient | Its norm | Largest / 3e-4 | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Seconds |
|---|---|---|---|---|---|---|---|---|
| **the defaults** | 2.11e-4 | 1.45e-4 | 2.32e-4 | 0.48 | 27 / 9 / 0 | 16.4 / 20.5 | 3.9e-8 / 5.9e-9 | 2 |
| `t_cut_pno` 1e-6 | 3.65e-4 | 2.68e-4 | 4.17e-4 | 0.89 | 27 / 9 / 0 | 14.4 / 20.1 | 1.8e-7 / 2.7e-8 | 1 |
| `t_cut_pno` 1e-7 | 1.61e-4 | 1.35e-4 | 1.94e-4 | 0.45 | 27 / 9 / 0 | 18.6 / 21.4 | 1.4e-8 / 1.8e-9 | 2 |
| `t_cut_pno` 1e-8 | 7.97e-5 | 6.28e-5 | 9.80e-5 | 0.21 | 27 / 9 / 0 | 22.5 / 23.4 | 1.9e-9 / 1.9e-10 | 3 |
| `t_cut_pairs` 1e-3 | 4.86e-4 | 6.52e-4 | 8.09e-4 | 2.17 | 20 / 7 / 9 | 18.1 / 20.5 | 5.3e-8 / 5.9e-9 | 1 |
| `t_cut_pairs` 1e-5 | 1.81e-4 | 1.31e-4 | 1.91e-4 | 0.44 | 36 / 0 / 0 | 14.0 / 20.5 | 3.9e-8 / 5.9e-9 | 2 |
| `singles_pno_scale` 1 | 2.49e-4 | 1.94e-4 | 2.73e-4 | 0.65 | 27 / 9 / 0 | 16.4 / 17.0 | 3.9e-8 / 2.1e-7 | 2 |
| `singles_pno_scale` 1e-1 | 2.13e-4 | 1.48e-4 | 2.34e-4 | 0.49 | 27 / 9 / 0 | 16.4 / 20.0 | 3.9e-8 / 7.4e-9 | 2 |
| `singles_pno_scale` 1e-2 | 2.10e-4 | 1.37e-4 | 2.25e-4 | 0.46 | 27 / 9 / 0 | 16.4 / 21.2 | 3.9e-8 / 1.8e-9 | 2 |
| `singles_pno_scale` 1e-3 | 2.05e-4 | 1.35e-4 | 2.14e-4 | 0.45 | 27 / 9 / 0 | 16.4 / 23.1 | 3.9e-8 / 3.2e-10 | 2 |
| Loose | 1.16e-3 | 5.93e-4 | 8.16e-4 | 1.98 | 20 / 7 / 9 | 14.8 / 19.1 | 7.2e-7 / 5.5e-8 | 1 |
| Tight | 7.21e-5 | 8.64e-5 | 1.36e-4 | 0.29 | 36 / 0 / 0 | 18.1 / 22.5 | 5.7e-9 / 4.1e-10 | 3 |

### Is the energy's default tight enough for the gradient?

| Threshold | Default | Tight enough? | Why |
|---|---|---|---|
| `t_cut_pno` | 3.33e-7 | yes | 1.3e-4 and 1.5e-4, half the bound. 1e-6 is not safe: 2.7e-4 on the dimer. 1e-7 is no clear gain there, 1.4e-4; 1e-8 is, 5e-5 and 6e-5, at four times the time on butane |
| `t_cut_pairs` | 1e-4 | yes, and no looser | 1e-5 changes no component by more than 1.0e-5 on butane and 3.6e-5 on the dimer. 1e-3 puts the dimer at 6.5e-4, twice the bound |
| `singles_pno_scale` | 0.03 | yes | from 0.1 to 1e-3 no component moves by more than 1.6e-5; at 1, the pairs' own cutoff, by 5.0e-5 on the dimer |

- **The gradient's error does not follow the energy's.** Down the `t_cut_pno`
  rows the energy's error falls every time; butane's gradient is worse at the
  default than at 1e-6. `t_cut_pairs` 1e-3 triples butane's energy error and
  leaves the largest component's where it was, while the norm nearly doubles.
  So an energy sweep does not choose a gradient's thresholds.
- **`t_cut_pno` is what is left at the defaults**: with either of the other two
  tightened the error stays at 1.3e-4 to 1.4e-4. The domains' cutoffs were not
  swept alone; Tight moves `t_cut_do` with the rest.
- **The gaps shrink with the cutoff**, to 5.3e-11 over butane's singles
  spaces. At `t_cut_pno` 1e-8 the gradient still agrees with the golden better
  than at any other setting, so the division by the gap was not what limited it.

### butane at zero thresholds

| E − canonical | Largest error of the gradient | Its norm | Updates of t / λ | Seconds | Peak resident memory |
|---|---|---|---|---|---|
| -2.8e-11 | 3.5e-11 | 8.7e-11 | 27 / 29 | 566 | 6747 MiB |

The pair stage is 152 s of it, the multipliers 378 s, the pair stage backwards
31 s. This is gate 1 on a third molecule, run by hand: `tests/gradient.rs`
stops at h2o_dimer.

## What each response is worth

One solve of t and of λ at the defaults, then the reverse pass with one part
left out: the largest component and the norm of what is lost.

| Left out | butane: largest | norm | largest / 3e-4 | octane: largest | norm | largest / 3e-4 |
|---|---|---|---|---|---|---|
| the PNO response, singles spaces' included | 2.144e-3 | 3.659e-3 | 7.15 | 5.016e-3 | 1.228e-2 | 16.72 |
| the singles spaces' alone | 1.725e-4 | 3.605e-4 | 0.58 | 7.339e-4 | 1.715e-3 | 2.45 |
| the weak pairs' multipliers | 8.336e-6 | 1.805e-5 | 0.03 | 2.200e-5 | 5.087e-5 | 0.07 |
| `ΔE_crude` | 0 | 0 | 0 | 3.205e-5 | 1.048e-4 | 0.11 |
| *the full gradient* | *7.441e-3* | *2.775e-2* | | *7.590e-3* | *3.759e-2* | |

Butane drops no pair at the defaults, so it says nothing of `ΔE_crude`.

- **The PNO response has to stay.** Without it octane's gradient is wrong by
  two thirds of its largest component, and by more than butane's. Leaving it
  out saves nothing that could be seen: octane's reverse passes without it took
  46 and 50 s, the whole one 43 s in "The cost". "Left out" is
  `../mp2_gradient`'s definition, each PNO a fixed combination of its domain's
  PAOs, and most of MP2's gap came with the near-redundant ones of those
  (`../mp2_gradient/README.md`, "The gradient without the PNO response").
- **The singles spaces' share** is under the bound on butane and 2.4 times it
  on octane.
- **The weak pairs' multipliers and `ΔE_crude`** are each a tenth of the bound
  or a little more, at these thresholds only: at `t_cut_pairs` 1e-3 on
  h2o_dimer they are 1.2e-4 and 2.6e-4 (`gradient.md`). The multipliers are a
  division each. `ΔE_crude` is 7.7 s of octane's 116 s. Without either the
  result is no longer the derivative of an energy, and gate 2 fails.

## The terms, at the defaults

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

"overlap" to "energy-weighted" sum to the gradient. The two overlap terms
nearly cancel, so their sum is shown too. "Fock" is the AO Fock matrix's
derivative at fixed orbitals. The responses are no terms of their own: they
are inside these.

| The frozen choices and the solves | h2o_dimer | butane | octane |
|---|---|---|---|
| E_CCSD / E_weak / ΔE_PNO / ΔE_crude (Eh) | -0.42375061 / -2.48e-4 / -5.58e-5 / 0.00e0 | -0.64933147 / -2.78e-4 / -4.96e-4 / 0.00e0 | -1.27008627 / -1.36e-3 / -1.22e-3 / -3.03e-4 |
| ΔE_DIP, left out (Eh) | 0.00e0 | 0.00e0 | 0.00e0 |
| strong / weak / dropped pairs | 27 / 9 / 0 | 82 / 9 / 0 | 190 / 47 / 88 |
| PNOs a strong pair / singles | 16.4 / 20.5 | 22.5 / 38.7 | 21.9 / 40.5 |
| smallest occupation gap, pairs / singles | 3.9e-8 / 5.9e-9 | 2.5e-8 / 1.4e-9 | 7.7e-9 / 1.1e-9 |
| updates of the amplitudes to 1e-9, to 1e-12 / of the multipliers to 1e-12 | 19, 27 / 29 | 15, 20 / 22 | 15, 21 / 22 |
| z-vector Fock builds | 14 | 13 | 14 |

The energy's own stopping rule is a residual of 1e-9; the gradient's two
solves go to 1e-12.

## The cost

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

- **A gradient is 3.7 to 4.1 frozen energies**, one frozen energy being about
  one `correlate`, with a tighter solve and no classification in it.
- **The Λ solve is the largest stage**, a third to a half of the whole. The
  pair stage holds the amplitudes' solve beside the PNOs and the blocks, so
  the multipliers' 1.7 to 2.4 times its time is less than their ratio to the
  amplitudes' iterations alone, for as many updates.
- **"The choices"** are the two SC-LMP2 passes, outside the gradient's total;
  the DF-RHF's row is a run of its own for the split.
- **"Fock derivatives"** are two contractions, kept apart only for the table
  of terms, as in `../mp2_gradient`.

| Memory (MiB) | h2o_dimer | butane | octane |
|---|---|---|---|
| the pairs' fitted blocks, their metric factors | 34 | 434 | 1456 |
| the three integral sets | 3 | 28 | 186 |
| the overlaps, the doubles | 2 | 23 | 102 |
| peak resident, `correlate` | 77 | 700 | 2404 |
| peak resident, the gradient | 125 | 1328 | 5283 |

The first three rows are what `correlate` holds through its iterations, by
size. A peak is the process' largest resident set over that call, the kernel's
count reset before it, the orbitals and what the allocator had kept in both.
So the gradient needs about twice the energy's memory, 1.6 to 2.2 times.

## The surface's steps

h2o_dimer at the defaults along `tests/frozen.rs`' seeded direction (seed 1),
the difference between the unfrozen energy and the one frozen at the reference
geometry, over the same SCF. It is zero to 2e-15 at every point but these:

| Displacement (bohr) | E − E_frozen | Changed |
|---|---|---|
| -4.0e-3 | 4.73e-6 | pair (0, 4)'s PNOs, 19 to 18 |
| -3.5e-3 | 4.73e-6 | the same |
| -3.0e-3 | 4.74e-6 | the same |
| -2.5e-3 | 4.75e-6 | the same |

**The count that changes is one pair's PNOs**, between 2.11e-3 and 2.12e-3
bohr: one natural orbital whose occupation crosses `t_cut_pno`. No class, rank
or singles count moves with it. The 4.7e-6 is what is left after `ΔE_PNO` has
corrected for that orbital.

Along the seeds 1 to 12, 4e-3 bohr either way, nine directions meet a step, 11
steps in all: ten are this same count, 4.74e-6 to 4.77e-6 each, and one is a
change of the PAOs' AO map worth 2.9e-11.

**For an optimization:**

- **The energy test sees it.** The usual bound on an energy change is 1e-6
  (geomeTRIC's default) to 5e-6 (ORCA's): one step is nearly five times the
  first and all but the second. Near a minimum an optimizer whose moves cross
  the count can report an energy that rose by 4.7e-6 after a good move, and a
  line search or a trust radius can shrink for it.
- **The gradient test does not.** The difference above changes by about 2e-8
  over the 1.5e-3 bohr past the step, so the two frozen gradients differ along
  the direction by some 1e-5, well under 3e-4.
- **So converge on the gradient and the displacement**, and take an energy
  change under about 1e-5 for noise at these thresholds. The step is one
  pair's on a small molecule; whether a larger one meets them more often was
  not measured.
- **A central difference of the unfrozen energy** 1e-3 bohr either way turns
  that step into 2.4e-3, which is why the gates difference the frozen one.
