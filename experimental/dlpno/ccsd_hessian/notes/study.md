# study — the frequencies against canonical DF-CCSD, the thresholds, the cuts and the cost

`src/bin/dlpno_ccsd_hessian_study.rs` (#6600), reported and not gated:

```bash
cargo run --release --locked --bin dlpno_ccsd_hessian_study -- <part> [<molecule>...]
```

Every table is one run of one part, `frequencies`, `thresholds`, `responses`
or `cost`, in release on **a Claude cloud session: 4 cores, 16 GB, no GPU**.
`frequencies`, `thresholds` and `responses` ran on 2 rayon threads beside other
jobs, so their seconds are only indicative; every other number is the same
whatever else runs. "The cost" is of 4 threads with nothing else running.

The frequencies are the total Hessian's, DF-RHF's included, at geometries that
are no stationary points (`../reference/data/README.md`): the numbers are for
comparing two Hessians, not for a spectrum. An imaginary one is negative. The
k-th of one list is compared with the k-th of the other; no mode is followed.
"Canonical" is the goldens' correlation Hessian through this crate's
`frequencies`, so nothing else differs. Butane's is by hand once and no gate.

## In short

- **At the defaults the frequencies are canonical DF-CCSD's to about a
  wavenumber but for the softest**: the RMS error is 0.48 cm⁻¹ on h2o and 0.87
  on butane. On h2o_dimer it is 3.51, nearly all of it one mode at 66.6 cm⁻¹
  that is 11.9 out; the other eleven are within 1.4.
- **Loose is several times worse on h2o and butane**, an RMS of 3.05 and 2.75;
  Tight halves the defaults' or better on the two molecules it was run on. No
  threshold brings the dimer's softest mode in steadily.
- **`t_cut_pairs` should not be loosened to 1e-3**: 30 cm⁻¹ on the dimer.
- **Both the PNO response and `ΔE_crude`'s share have to stay**: 25 and, where
  pairs are dropped, 22 cm⁻¹. The weak pairs' multipliers are under 1.
- **It costs little less than differences of the gradient**: butane's whole
  Hessian is computed at 1916 s, `6N` gradients at 2070 s. Octane does not fit
  in 16 GB.
- **One row is unexplained**: at `t_cut_pno` 1e-8 the dimer's Hessian is 3.5e-3
  Eh/bohr² out, eight times the defaults' error, though `H v` there is the
  gradient's difference.

## The frequencies

Loose and Tight are `../ccsd`'s presets: `t_cut_pno` × 10 and 0.1, `t_cut_do`
× 2 and 0.5, `t_cut_pairs` × 10 and 0.1. "Once" is the gradient's pass, "the
directions" all `3N` of them.

### h2o

| Setting | Largest error of the Hessian (Eh/bohr²) | Largest error of a frequency (cm⁻¹) | RMS | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Asymmetry | Seconds, once / the directions |
|---|---|---|---|---|---|---|---|---|
| Loose | 1.13e-3 | 5.25 | 3.05 | 10 / 0 / 0 | 14.6 / 18.0 | 2.6e-6 / 8.7e-8 | 6e-12 | 1 / 13 |
| the defaults | 3.57e-4 | 0.63 | 0.48 | 10 / 0 / 0 | 17.6 / 19.0 | 1.5e-7 / inf | 6e-12 | 1 / 16 |
| Tight | 6.18e-5 | 0.23 | 0.17 | 10 / 0 / 0 | 18.9 / 19.0 | 7.2e-8 / inf | 6e-12 | 2 / 17 |

Error in cm⁻¹, mode by mode:

| DF-RHF | canonical DF-CCSD | Loose | the defaults | Tight |
|---|---|---|---|---|
| 1803.2 | 1653.3 | -5.25 | -0.49 | -0.14 |
| 3961.5 | 3940.1 | +0.48 | -0.63 | +0.11 |
| 4058.7 | 4063.3 | +0.44 | -0.26 | +0.23 |

### h2o_dimer

| Setting | Largest error of the Hessian (Eh/bohr²) | Largest error of a frequency (cm⁻¹) | RMS | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Asymmetry | Seconds, once / the directions |
|---|---|---|---|---|---|---|---|---|
| Loose | 1.23e-3 | 5.94 | 3.12 | 20 / 7 / 9 | 14.8 / 19.1 | 7.2e-7 / 5.5e-8 | 1e-11 | 12 / 141 |
| the defaults | 4.19e-4 | 11.93 | 3.51 | 27 / 9 / 0 | 16.4 / 20.5 | 3.9e-8 / 5.9e-9 | 1e-11 | 13 / 192 |
| Tight | 4.55e-4 | 5.45 | 1.73 | 36 / 0 / 0 | 18.1 / 22.5 | 5.7e-9 / 4.1e-10 | 1e-11 | 14 / 272 |

| DF-RHF | canonical DF-CCSD | Loose | the defaults | Tight |
|---|---|---|---|---|
| 208.0 | -384.9 | +1.89 | -0.52 | -1.01 |
| 401.2 | -326.6 | +1.45 | +0.72 | +0.37 |
| 439.5 | -294.2 | +0.55 | +0.69 | +0.56 |
| 449.6 | 66.6 | -5.78 | -11.93 | -5.45 |
| 549.5 | 193.7 | +4.16 | +1.34 | +0.43 |
| 727.5 | 504.6 | -1.33 | -1.23 | -1.58 |
| 1800.2 | 1650.2 | -3.72 | -0.42 | -1.25 |
| 1825.6 | 1683.9 | -5.94 | -0.25 | -0.40 |
| 3954.0 | 3938.5 | +2.39 | +0.65 | +0.26 |
| 3974.5 | 3957.4 | +0.25 | +0.11 | -0.13 |
| 4047.6 | 4054.0 | +1.86 | -0.01 | +0.36 |
| 4065.5 | 4071.3 | +0.04 | -0.57 | +0.59 |

### butane

| Setting | Largest error of the Hessian (Eh/bohr²) | Largest error of a frequency (cm⁻¹) | RMS | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Asymmetry | Seconds, once / the directions |
|---|---|---|---|---|---|---|---|---|
| Loose | 2.37e-3 | 8.00 | 2.75 | 37 / 45 / 9 | 18.8 / 28.2 | 1.1e-7 / 2.9e-8 | 2e-9 | 101 / 1819 |
| the defaults | 4.76e-4 | 3.56 | 0.87 | 82 / 9 / 0 | 22.5 / 38.7 | 2.5e-8 / 1.4e-9 | 2e-10 | 101 / 3143 |

| DF-RHF | canonical DF-CCSD | Loose | the defaults |
|---|---|---|---|
| 107.2 | -240.8 | +2.60 | +1.58 |
| 255.3 | -118.1 | +4.19 | +3.56 |
| 280.1 | -96.8 | -0.24 | +0.27 |
| 295.3 | 209.5 | +0.39 | +0.31 |
| 471.6 | 432.8 | +1.30 | +0.67 |
| 788.3 | 669.0 | +1.23 | +0.86 |
| 868.2 | 753.4 | -1.96 | -0.03 |
| 901.8 | 847.7 | -0.12 | +0.33 |
| 1018.3 | 910.9 | +0.71 | +0.56 |
| 1043.5 | 941.5 | +0.05 | +0.58 |
| 1086.1 | 1066.3 | +1.69 | +0.71 |
| 1118.5 | 1095.8 | +2.39 | +1.06 |
| 1258.7 | 1176.3 | +0.60 | +0.77 |
| 1312.7 | 1205.6 | -0.21 | -1.83 |
| 1380.1 | 1269.1 | +0.32 | -0.19 |
| 1405.0 | 1282.8 | +3.74 | +0.64 |
| 1412.8 | 1299.8 | +1.60 | +0.22 |
| 1488.9 | 1367.9 | +1.87 | +0.84 |
| 1500.7 | 1375.4 | +3.70 | +1.02 |
| 1506.7 | 1383.4 | +5.94 | +0.36 |
| 1576.2 | 1458.7 | +2.41 | +0.48 |
| 1577.5 | 1464.2 | +3.44 | +0.62 |
| 1591.4 | 1481.9 | +3.96 | +0.43 |
| 1593.0 | 1483.4 | +4.29 | +0.31 |
| 1593.8 | 1484.5 | +6.56 | +0.63 |
| 1596.5 | 1484.6 | +8.00 | +0.67 |
| 3182.7 | 3180.4 | -0.00 | -0.27 |
| 3184.2 | 3180.6 | -0.03 | -0.30 |
| 3202.9 | 3203.3 | +0.18 | +0.07 |
| 3205.1 | 3204.8 | +0.29 | +0.07 |
| 3244.8 | 3258.4 | +1.26 | -0.16 |
| 3256.9 | 3270.9 | +0.88 | +0.04 |
| 3270.8 | 3281.7 | +0.05 | +0.11 |
| 3272.2 | 3282.5 | +0.13 | +0.10 |
| 3276.9 | 3287.9 | +0.41 | +0.23 |
| 3290.6 | 3296.5 | +0.19 | +0.33 |

Tight was left out here for its time: its gradient alone takes 2.4 times the
defaults' (`../../ccsd_gradient/notes/study.md`), and these two Hessians took
32 and 54 minutes.

- **At the defaults every real mode is within 1.9 cm⁻¹**, the RMS over all 36
  is 0.87, and the largest error, 3.56, is an imaginary mode's.
- **Loose is worst on the CH bends**, up to 8.0 cm⁻¹ at 1485, all of them too
  high; the CH stretches are within 1.3 at either setting.


## One threshold at a time

h2o_dimer:

| Setting | Largest error of the Hessian (Eh/bohr²) | Largest error of a frequency (cm⁻¹) | RMS | Strong / weak / dropped | PNOs a strong pair / singles | Smallest gap, pairs / singles | Asymmetry | Seconds, once / the directions |
|---|---|---|---|---|---|---|---|---|
| the defaults | 4.19e-4 | 11.93 | 3.51 | 27 / 9 / 0 | 16.4 / 20.5 | 3.9e-8 / 5.9e-9 | 1e-11 | 12 / 151 |
| `t_cut_pno` 1e-6 | 6.25e-4 | 4.83 | 1.75 | 27 / 9 / 0 | 14.4 / 20.1 | 1.8e-7 / 2.7e-8 | 1e-11 | 8 / 85 |
| `t_cut_pno` 1e-7 | 2.86e-4 | 6.04 | 1.92 | 27 / 9 / 0 | 18.6 / 21.4 | 1.4e-8 / 1.8e-9 | 1e-11 | 6 / 168 |
| `t_cut_pno` 1e-8 | 3.52e-3 | 10.02 | 3.12 | 27 / 9 / 0 | 22.5 / 23.4 | 1.9e-9 / 1.9e-10 | 1e-11 | 15 / 252 |
| `t_cut_do` 2e-2 | 4.10e-4 | 11.95 | 3.51 | 27 / 9 / 0 | 16.4 / 20.5 | 3.9e-8 / 5.9e-9 | 1e-11 | 10 / 172 |
| `t_cut_do` 5e-3 | 4.20e-4 | 11.93 | 3.51 | 27 / 9 / 0 | 16.4 / 20.5 | 3.9e-8 / 5.9e-9 | 1e-11 | 11 / 161 |
| `t_cut_pairs` 1e-3 | 1.09e-3 | 29.59 | 8.76 | 20 / 7 / 9 | 18.1 / 20.5 | 5.3e-8 / 5.9e-9 | 1e-11 | 10 / 137 |
| `t_cut_pairs` 1e-5 | 4.37e-4 | 16.40 | 4.80 | 36 / 0 / 0 | 14.0 / 20.5 | 3.9e-8 / 5.9e-9 | 1e-11 | 12 / 172 |
| `singles_pno_scale` 1e0 | 3.16e-4 | 15.93 | 4.65 | 27 / 9 / 0 | 16.4 / 17.0 | 3.9e-8 / 2.1e-7 | 1e-11 | 12 / 164 |
| `singles_pno_scale` 1e-1 | 4.13e-4 | 11.35 | 3.34 | 27 / 9 / 0 | 16.4 / 20.0 | 3.9e-8 / 7.4e-9 | 1e-11 | 13 / 156 |
| `singles_pno_scale` 1e-3 | 4.18e-4 | 12.77 | 3.74 | 27 / 9 / 0 | 16.4 / 23.1 | 3.9e-8 / 3.2e-10 | 1e-11 | 7 / 98 |

- **At the defaults and at Tight the largest error is the softest real mode's**:
  66.6 cm⁻¹ canonical, 54.7 at the defaults. An error of ω² shows as
  `δ(ω²) / 2ω`, and that 12 cm⁻¹ at 66.6 is 0.5 cm⁻¹ at 1650. So this column
  can follow one soft motion more than the method, and it does not fall steadily
  with the thresholds: `t_cut_pno` 1e-6 is better than the default in it and
  worse in the Hessian.
- **`t_cut_pairs` 1e-3 is too loose**: 30 cm⁻¹, twice any other row's.
- **`t_cut_do` does nothing** on two waters, at half and at twice its default.
- **The Hessian is worst at `t_cut_pno` 1e-8, unexplained**: 3.5e-3, where the
  energy and the gradient are at their best
  (`../../ccsd_gradient/notes/study.md`). `H v` is right there: along the worst
  coordinate it is the four-point difference of the frozen gradient to 3.7e-9,
  8.6e-11 and 5.8e-10 at steps of 1e-3, 1e-4 and 1e-5 bohr. So the error is the
  frozen energy's own second derivative against the canonical one. It is in one
  motion, the second oxygen against its two hydrogens across the dimer's mirror
  plane, along which the gradient is zero by symmetry. The smallest occupation
  gaps are 1.9e-9 at a pair's cut and 1.9e-10 at a singles space's; whether
  they are the cause was not tested.

## What each response is worth

The derivative of the gradient with a part left out, by four-point differences
at 1e-3 bohr, against the whole one's: what a Hessian without it loses. A
gradient with a part left out is no energy's, so what is lost is not symmetric;
the frequencies are of the symmetric part.

h2o_dimer at the defaults, 27 strong, 9 weak and 0 dropped pairs:

| Left out | Largest element of what is lost (Eh/bohr²) | its asymmetry | Largest shift of a frequency (cm⁻¹) | RMS |
|---|---|---|---|---|
| the PNO response, both spaces' | 1.31e-3 | 8.8e-4 | 25.26 | 7.62 |
| the singles spaces' alone | 7.42e-5 | 5.7e-5 | 2.41 | 0.74 |
| the weak pairs' multipliers | 2.16e-5 | 2.0e-5 | 0.76 | 0.23 |
| `ΔE_crude` | 0.00e0 | 0.0e0 | 0.00 | 0.00 |

At Loose, 20, 7 and 9:

| Left out | Largest element of what is lost (Eh/bohr²) | its asymmetry | Largest shift of a frequency (cm⁻¹) | RMS |
|---|---|---|---|---|
| the PNO response, both spaces' | 3.01e-3 | 1.7e-3 | 50.98 | 24.12 |
| the singles spaces' alone | 1.24e-4 | 9.8e-5 | 1.20 | 0.62 |
| the weak pairs' multipliers | 2.38e-4 | 1.9e-5 | 0.85 | 0.36 |
| `ΔE_crude` | 7.13e-4 | 2.8e-10 | 21.60 | 6.73 |

- **The PNO response has to stay**: 25 cm⁻¹ at the defaults, 51 at Loose.
- **`ΔE_crude` has to stay once a pair is dropped**: 22 cm⁻¹ at Loose. At the
  defaults this molecule drops none.
- **The weak pairs' multipliers** are under 1 cm⁻¹ at both, and the singles
  spaces' own response under 3.

## The cost

At the defaults, 4 threads, nothing else running, one run each. h2o_dimer has 18
coordinates and 27 strong, 9 weak and 0 dropped pairs, butane 42 and 82, 9
and 0.

| Once a geometry, s | h2o_dimer | butane |
|---|---|---|
| energy | 0.50 | 6.23 |
| multipliers | 0.82 | 13.22 |
| backwards | 0.38 | 5.67 |
| dropped pairs | 0.00 | 0.00 |
| orbital response | 0.54 | 8.59 |
| integrals' second derivatives | 0.05 | 0.53 |
| Fock second derivatives | 0.86 | 15.90 |
| the equations' reverse | 0.23 | 4.69 |
| **in all** | **3.38** | **54.83** |

| One direction, s | h2o_dimer | butane |
|---|---|---|
| integrals | 0.19 | 2.24 |
| orbital response | 0.02 | 0.34 |
| orbital stage | 0.20 | 2.31 |
| pair stage | 0.07 | 2.08 |
| amplitudes | 0.75 | 10.58 |
| multipliers | 0.90 | 13.69 |
| pair stage backwards | 0.27 | 6.19 |
| orbital stage backwards | 0.33 | 3.98 |
| dropped pairs | 0.00 | 0.01 |
| orbital multipliers | 0.02 | 0.80 |
| integral derivatives | 0.20 | 2.09 |
| **in all** | **2.93** | **44.32** |

| | h2o_dimer | butane |
|---|---|---|
| the gradient (s) | 1.88 | 24.64 |
| a direction / the gradient | 1.56 | 1.80 |
| **the whole Hessian, `once + 3N` directions, computed and not run (s)** | **56** | **1916** |
| first-order orbitals' Fock builds | 16 | 15 |
| updates of `t^v` / `λ^v` | 28 / 28 | 22 / 23 |
| first-order z-vector's Fock builds | 15 | 14 |
| smallest gap, pairs / singles | 3.9e-8 / 5.9e-9 | 2.5e-8 / 1.4e-9 |
| peak resident, the gradient (MiB) | 127 | 1371 |
| peak resident, a direction (MiB) | 335 | 3801 |
| `6N` gradients, a two-point difference of them, computed and not run (s) | 68 | 2070 |

- **The analytic Hessian saves little time over differences**: 17% on the dimer
  and 7% on butane against `6N` gradients. Both sides are computed, from one
  timed direction and from one timed gradient. What it gives is no step and no
  difference's error.
- **A direction is 1.6 to 1.8 gradients**, over half of it the two first-order
  amplitude solves. `interchange` needs no `λ^v` solve (`interchange.md`); it
  was not timed here.
- **A direction's peak memory is some 2.7 times the gradient's**.
- **octane has no direction and no Hessian time.** Its gradient took 124.3 s,
  137.8 s in an earlier run. The second-order stage once a geometry was then
  killed by the system for memory on this 16 GB machine; the last sample was
  13438 MiB resident. So octane is not among the part's default molecules.
