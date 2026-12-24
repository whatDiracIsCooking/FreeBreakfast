# study — accuracy, thresholds, cuts and cost

`src/bin/dlpno_hessian_study.rs` (#6120). Every table is its output, joined
where a sweep took several invocations.

**The box.** A shared cloud host, Intel Xeon at 2.80 GHz, 4 cores, 15 GB, no
GPU; release, 4 rayon threads, nothing else computing during `cost`. Butane's
two reference Hessians were formed at 2 threads. The accuracy tables were
made before the rebase named under "The cost"; the dimer's, made again after
it, is identical.

**The invocations**, from this package, each with `--cache <dir>` but the
`cost` ones:

```text
reference butane                        accuracy h2o_dimer | butane
pno butane 1e-6 … 1e-10, one each       domains butane 3e-2 | 3e-3 | 1e-3
gaps h2o_dimer | butane                 cuts h2o_dimer 0 5 all; butane 5 | 20 | all
responses h2o_dimer 1 all; butane 4 | 6
cost h2o_dimer all | butane all | octane 1    cost-direction octane 1
```

Every one ended with exit code 0 in under 17 minutes, but `cost octane 1`,
which was killed for memory (below). Every frequency is a total one, the
DF-RHF Hessian included. Both geometries have imaginary frequencies: neither is a
minimum.

## Summary

- At the defaults the correlation Hessian's largest element's error is
  4.8e-4 hartree/bohr² on the dimer and 1.2e-4 on butane, and the mean
  frequency error 0.22 and 0.12 cm⁻¹.
- **Not met**: the issue asks for planning's differenced numbers to the
  digits printed. Two of the dimer's differ, see the next section.
- On the dimer one pair's cut makes most of the error, and its gap is only
  the seventh smallest. On butane no choice of cuts tried lowers the error.
- A direction costs 1.2 to 1.3 gradients on the dimer and butane, and the
  matrix 0.60 to 0.63 of the `6N` gradients of a semi-numerical one.
- **Not met**: octane's whole reference does not fit in 15 GB. Its direction
  was timed without the Fock matrix's second derivatives.

## Accuracy

| h2o_dimer, the defaults against zero thresholds | |
|---|---|
| largest element of the correlation Hessian, zero thresholds | 3.103e-2 |
| largest element's error | 4.848e-4 |
| asymmetry before it is symmetrized | 9.2e-12 |

| Total frequencies' errors, cm⁻¹ | Modes | Mean | Largest | Next largest | Largest above 2700 |
|---|---|---|---|---|---|
| rotations projected out | 12 | 0.221 | -1.386 | +0.355 | -1.386 |
| rotations left in | 18 | 0.131 | -1.386 | +0.235 | -1.386 |

| Mode | Zero thresholds, cm⁻¹ | The defaults | Error |
|---|---|---|---|
| 1 | -397.26 | -397.02 | +0.233 |
| 2 | -332.70 | -332.80 | -0.107 |
| 3 | -291.44 | -291.37 | +0.069 |
| 4 | 59.40 | 59.76 | +0.355 |
| 5 | 188.08 | 188.20 | +0.122 |
| 6 | 504.65 | 504.60 | -0.048 |
| 7 | 1627.65 | 1627.71 | +0.058 |
| 8 | 1661.98 | 1661.98 | -0.007 |
| 9 | 3933.73 | 3933.82 | +0.090 |
| 10 | 3959.85 | 3959.99 | +0.136 |
| 11 | 4064.97 | 4065.00 | +0.034 |
| 12 | 4088.51 | 4087.12 | -1.386 |

| butane, the defaults against zero thresholds | |
|---|---|
| largest element of the correlation Hessian, zero thresholds | 4.892e-2 |
| largest element's error | 1.207e-4 |
| asymmetry before it is symmetrized | 3.0e-8 |

| Total frequencies' errors, cm⁻¹ | Modes | Mean | Largest | Next largest | Largest above 2700 |
|---|---|---|---|---|---|
| rotations projected out | 36 | 0.123 | +0.482 | +0.373 | -0.159 |
| rotations left in | 42 | 0.103 | +0.373 | -0.266 | -0.159 |

| Mode | Zero thresholds, cm⁻¹ | The defaults | Error |
|---|---|---|---|
| 1 | -193.83 | -193.46 | +0.373 |
| 2 | -49.51 | -49.77 | -0.266 |
| 3 | 74.17 | 74.65 | +0.482 |
| 4 | 218.27 | 218.46 | +0.188 |
| 5 | 432.73 | 432.92 | +0.191 |
| 6 | 681.12 | 680.98 | -0.145 |
| 7 | 761.51 | 761.65 | +0.142 |
| 8 | 850.75 | 850.87 | +0.123 |
| 9 | 915.51 | 915.28 | -0.238 |
| 10 | 943.96 | 944.14 | +0.186 |
| 11 | 1063.48 | 1063.66 | +0.179 |
| 12 | 1095.42 | 1095.60 | +0.175 |
| 13 | 1172.52 | 1172.69 | +0.170 |
| 14 | 1201.91 | 1201.92 | +0.009 |
| 15 | 1267.22 | 1267.11 | -0.106 |
| 16 | 1274.25 | 1274.44 | +0.183 |
| 17 | 1299.42 | 1299.25 | -0.167 |
| 18 | 1358.52 | 1358.62 | +0.099 |
| 19 | 1366.61 | 1366.70 | +0.088 |
| 20 | 1366.93 | 1367.07 | +0.141 |
| 21 | 1454.96 | 1455.06 | +0.105 |
| 22 | 1461.59 | 1461.63 | +0.042 |
| 23 | 1483.45 | 1483.59 | +0.146 |
| 24 | 1484.17 | 1484.19 | +0.018 |
| 25 | 1485.26 | 1485.38 | +0.119 |
| 26 | 1485.33 | 1485.39 | +0.057 |
| 27 | 3183.41 | 3183.43 | +0.016 |
| 28 | 3184.14 | 3184.13 | -0.013 |
| 29 | 3208.57 | 3208.56 | -0.010 |
| 30 | 3212.78 | 3212.77 | -0.011 |
| 31 | 3275.44 | 3275.28 | -0.159 |
| 32 | 3288.75 | 3288.74 | -0.011 |
| 33 | 3298.45 | 3298.48 | +0.027 |
| 34 | 3299.04 | 3299.06 | +0.012 |
| 35 | 3305.17 | 3305.15 | -0.021 |
| 36 | 3312.21 | 3312.20 | -0.010 |

Modes are matched in ascending order. "Rotations projected out" is
`hessian::harmonic`, the study's measure throughout. "Rotations left in" is
the mass-weighted Hessian's `3N` eigenvalues as they are, which is planning's
protocol as inferred here from its numbers; the issue does not state it.

Beside the issue's differenced numbers:

| | Issue | Rotations projected out | Rotations left in |
|---|---|---|---|
| h2o_dimer, largest correlation element | 3.1e-2 | 3.103e-2 | |
| largest element's error | 4.9e-4 | **4.848e-4** | |
| the one O–H stretch, cm⁻¹ | −1.39 | −1.386 | −1.386 |
| every other mode, at most | 0.24 | **0.355** | 0.235 |
| butane, largest correlation element | 4.9e-2 | 4.892e-2 | |
| largest element's error | 1.2e-4 | 1.207e-4 | |
| every mode, at most | 0.37 | **0.482** | 0.373 |
| C–H stretches, at most | 0.16 | 0.159 | 0.159 |

**The dimer's 4.848e-4 is not the issue's 4.9e-4**, and the difference is
unexplained. The bounds on the frequencies, 0.24 and 0.37, are met only with
the rotations left in.

The analytic matrix is not what differs, by a separate check that is not in
the binary. On the dimer at the defaults, every
column against the four-point difference of `../mp2_gradient`'s gradient at
1e-3 bohr agrees to 5.1e-10 hartree/bohr² in every element, and that
differenced matrix gives the same 4.848e-4, 0.355 and 0.235. At zero
thresholds the matrix is the canonical golden to 7.7e-10.

## The thresholds

Butane; the other thresholds at the defaults.

| butane, t_cut_pno | Pairs | PNOs / pair | Smallest gap | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|
| 1e-6 | 91 | 15.97 | 7.82e-8 | 7.501e-4 | 0.996 | +5.010 | -0.325 | 3.0e-8 |
| 1e-7 | 91 | 27.23 | 2.98e-9 | 8.713e-4 | 0.909 | +2.775 | -1.054 | 2.9e-8 |
| 1e-8 | 91 | 42.54 | 2.50e-10 | 1.207e-4 | 0.123 | +0.482 | -0.159 | 3.0e-8 |
| 1e-9 | 91 | 58.26 | 6.50e-11 | 7.439e-5 | 0.084 | -0.389 | -0.180 | 3.0e-8 |
| 1e-10 | 91 | 72.79 | 1.41e-12 | 7.555e-5 | 0.095 | -0.354 | -0.192 | 3.0e-8 |

| butane, t_cut_do | Pairs | PNOs / pair | Smallest gap | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|
| 3e-2 | 91 | 42.02 | 1.05e-10 | 7.958e-3 | 3.975 | -24.333 | -1.985 | 1.5e-9 |
| 1e-2, the default | 91 | 42.54 | 2.50e-10 | 1.207e-4 | 0.123 | +0.482 | -0.159 | 3.0e-8 |
| 3e-3 | 91 | 42.54 | 2.50e-10 | 1.287e-4 | 0.109 | +0.543 | +0.025 | 3.9e-11 |
| 1e-3 | 91 | 42.54 | 2.50e-10 | 1.287e-4 | 0.109 | +0.543 | +0.025 | 3.9e-11 |

- The error does not fall below 7e-5 hartree/bohr² and 0.08 cm⁻¹ with
  `t_cut_pno`: 1e-10 is no better than 1e-9. What is left is the other
  thresholds'.
- From 1e-6 to 1e-7 the largest element's error and the stretches' grow. The
  Hessian does not converge monotonically, and neither value is near the
  default's 0.12 cm⁻¹.
- `t_cut_do` = 3e-2 is unusable for frequencies, −24 cm⁻¹ on a mode. 3e-3
  and 1e-3 give the same numbers to the digits printed, and 3e-3 is hardly
  better than the default.
- The asymmetry is 3e-8 at the default domains whatever the PNOs, and 4e-11
  at 3e-3: it comes with the domains.

## The cuts

The issue asks for every pair's gap beside the norm that `subspace`'s tangent
adds (`gaps`, the last section), for whether the smallest gaps carry the
error, and for the Hessian with each count moved to the widest gap within a
factor of three of `t_cut_pno` (`cuts`). **`responses` is this study's
addition**: the same move, for the pairs with the largest norms first. A
pair's norm is over the `3N` coordinate directions.

A moved cut is one a threshold between `t_cut_pno / 3` and `3 t_cut_pno`
could make. Keeping every PNO is no cut, so counts as the widest. The rows
with every pair taken also keep fewer PNOs, so they are not the cut's
position alone.

| h2o_dimer, the smallest gaps taken | Counts changed | Smallest gap | PNOs / pair | Response norm | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|---|
| 0 of 36 | 0 | 1.91e-9 | 21.19 | 1.425e0 | 4.848e-4 | 0.221 | -1.386 | -1.386 | 9.2e-12 |
| 5 of 36 | 5 | 2.15e-9 | 20.50 | 1.425e0 | 4.834e-4 | 0.278 | -1.386 | -1.386 | 9.2e-12 |
| 36 of 36 | 26 | 6.44e-9 | 18.75 | 1.544e-1 | 6.543e-5 | 0.271 | -1.956 | +0.153 | 9.3e-12 |

| h2o_dimer, the largest responses taken | Counts changed | Smallest gap | PNOs / pair | Response norm | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|---|
| 1 of 36 | 1 | 1.91e-9 | 21.14 | 7.902e-2 | 6.059e-5 | 0.115 | +0.320 | +0.157 | 9.2e-12 |
| 36 of 36 | 26 | 6.44e-9 | 18.75 | 1.544e-1 | 6.543e-5 | 0.271 | -1.956 | +0.153 | 9.3e-12 |

| butane, the smallest gaps taken | Counts changed | Smallest gap | PNOs / pair | Response norm | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|---|
| 0 of 91 | 0 | 2.50e-10 | 42.54 | 2.532e0 | 1.207e-4 | 0.123 | +0.482 | -0.159 | 3.0e-8 |
| 5 of 91 | 5 | 7.59e-10 | 42.07 | 2.516e0 | 1.275e-4 | 0.126 | +0.551 | -0.158 | 3.0e-8 |
| 20 of 91 | 20 | 1.20e-9 | 40.99 | 2.490e0 | 1.413e-4 | 0.139 | +0.723 | -0.159 | 3.0e-8 |
| 91 of 91 | 91 | 3.61e-9 | 36.18 | 2.854e0 | 2.002e-4 | 0.204 | +1.522 | -0.181 | 3.0e-8 |

| butane, the largest responses taken | Counts changed | Smallest gap | PNOs / pair | Response norm | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above 2700 | Asymmetry |
|---|---|---|---|---|---|---|---|---|---|
| 4 of 91 | 4 | 2.50e-10 | 42.32 | 2.660e0 | 1.287e-4 | 0.126 | +0.495 | -0.160 | 3.0e-8 |
| 6 of 91 | 6 | 2.50e-10 | 42.21 | 2.772e0 | 1.319e-4 | 0.126 | +0.450 | -0.160 | 3.0e-8 |

Butane's row of no pair is `pno 1e-8`'s, its norm from `gaps`. Its `responses`
rows take 4 and 6 pairs, two whole sets of pairs alike by symmetry.

- **The smallest gaps do not carry the response**: the five smallest hold
  0.02% of the squared norm on the dimer and 1.3% on butane. Moving them
  leaves the dimer's error, and raises butane's from 1.21e-4 to 1.28e-4.
- **On the dimer one pair does**: (4, 6), the seventh smallest gap, holds
  99.8%. Its count moved alone takes the largest element's error from 4.8e-4
  to 6.1e-5 and the O–H stretch's from −1.386 to within 0.157 cm⁻¹.
- **On butane none does**: the six largest norms, 86% of the square, have
  gaps among the twenty widest. Moving them does not lower the total norm,
  nor the error; moving every cut raises the mean frequency error from 0.12
  to 0.20 cm⁻¹.

For the issue's question, whether a frequency code must place the cut: on
these two molecules, moving every cut to the widest gap in reach is no remedy.
It mends the dimer's stretch and makes other modes worse on both. A cut can
still be bad enough to move one stretch by over 1 cm⁻¹, the gap does not say
which, and on the dimer the response's norm did. Two molecules say no more
than that, and nothing here is about how the choices change from one geometry
to the next, which a dynamics code meets.

## The cost

A round is one DF-RHF and one gradient, and one direction, the gradient first
in every other round, so that the order of the two does not decide their
ratio. What the directions share is timed before the rounds and after. One
untimed gradient goes first.

| h2o_dimer, wall time, s, 18 rounds | Mean (least to most) |
|---|---|
| a DF-RHF | 0.06 (0.06 to 0.06) |
| **a gradient**, its energy included, its DF-RHF not | 0.54 (0.53 to 0.56) |
| what the directions share, the first time: energy | 0.12 |
| what the directions share, the first time: backwards | 0.19 |
| what the directions share, the first time: orbital response | 0.69 |
| what the directions share, the first time: integrals' second derivatives | 0.07 |
| what the directions share, the first time: Fock second derivatives | 1.03 |
| **what the directions share** | 2.08 (2.07 to 2.10) |
| a direction: integrals | 0.02 |
| a direction: orbital response | 0.03 |
| a direction: orbital stage | 0.17 |
| a direction: pair stage | 0.05 |
| a direction: pair stage backwards | 0.02 |
| a direction: orbital stage backwards | 0.27 |
| a direction: orbital multipliers | 0.03 |
| a direction: integral derivatives | 0.06 |
| **a direction**, over 18 of the 18 | 0.65 (0.62 to 0.71) |
| a direction / a gradient | 1.19 |
| a direction's Fock builds, amplitude updates, multipliers' Fock builds | 15.2, 15.6, 14.4 |
| peak resident memory, GB | 0.13 |
| **the matrix**: what is shared and 18 directions, from the means | 14 |
| **36 gradients**, each after its DF-RHF, from the means | 22 |
| the matrix / the gradients | 0.63 |

| butane, wall time, s, 42 rounds | Mean (least to most) |
|---|---|
| a DF-RHF | 0.83 (0.68 to 1.10) |
| **a gradient**, its energy included, its DF-RHF not | 6.70 (5.54 to 9.30) |
| what the directions share, the first time: energy | 1.31 |
| what the directions share, the first time: backwards | 2.18 |
| what the directions share, the first time: orbital response | 9.79 |
| what the directions share, the first time: integrals' second derivatives | 0.60 |
| what the directions share, the first time: Fock second derivatives | 18.99 |
| **what the directions share** | 33.15 (32.88 to 33.41) |
| a direction: integrals | 0.11 |
| a direction: orbital response | 0.59 |
| a direction: orbital stage | 2.01 |
| a direction: pair stage | 0.68 |
| a direction: pair stage backwards | 0.55 |
| a direction: orbital stage backwards | 3.16 |
| a direction: orbital multipliers | 0.57 |
| a direction: integral derivatives | 0.65 |
| **a direction**, over 42 of the 42 | 8.31 (6.92 to 11.67) |
| a direction / a gradient | 1.24 |
| a direction's Fock builds, amplitude updates, multipliers' Fock builds | 14.5, 14.6, 14.1 |
| peak resident memory, GB | 1.72 |
| **the matrix**: what is shared and 42 directions, from the means | 382 |
| **84 gradients**, each after its DF-RHF, from the means | 632 |
| the matrix / the gradients | 0.60 |

**Two runs.** The tables are the second, on the code as committed. The first,
before a rebase that rearranged `hessian_vector` and changed no arithmetic,
says how far a ratio is good; the host is virtual, and butane's directions
took from 6.9 to 11.7 s in the second.

| | h2o_dimer | butane | octane |
|---|---|---|---|
| a direction / a gradient, first run | 1.16 | 1.27 | 1.25 |
| second | 1.19 | 1.24 | 1.48 |
| the matrix / the gradients, first run | 0.62 | 0.62 | |
| second | 0.63 | 0.60 | |

The matrix is the shared part's mean and `3N` times a direction's, all of
which were run. The gradients' total is `6N` times the means of the 18 and 42
that were run.

**Octane.** `cost octane 1` was killed for memory after 266 s, on 15 GB. Run
again with its memory sampled, it stayed at or under 1.8 GB through every
earlier stage, then grew from 210 s on in steps of 159 MB until it was stopped
at 12.3 GB. That is `fock_hessian`'s `two_electron_hessian`
(`../../host_scf`), which holds a three-centre tensor for each of the `3N`
coordinates at once: 78 of 159 MB, 12.4 GB, on octane. The threads do not
enter, and one direction needs it as the whole matrix does, so neither fewer
threads nor fewer directions fits.

`cost-direction` builds the reference without that one stage. A direction only
multiplies the missing `3N × 3N` matrix by v, so its time is its own; its
`fock` term, and so its `H v`, is wrong and is not reported.

| octane, wall time, s, 2 rounds | Mean (least to most) |
|---|---|
| a DF-RHF | 6.58 (6.50 to 6.67) |
| **a gradient**, its energy included, its DF-RHF not | 42.10 (41.95 to 42.24) |
| **what the directions share** | 150.12 (149.89 to 150.35) |
| a direction: integrals | 1.16 |
| a direction: orbital response | 6.79 |
| a direction: orbital stage | 12.47 |
| a direction: pair stage | 4.06 |
| a direction: pair stage backwards | 4.77 |
| a direction: orbital stage backwards | 21.13 |
| a direction: orbital multipliers | 7.00 |
| a direction: integral derivatives | 5.03 |
| **a direction**, over 1 of the 78 | 62.42 (57.32 to 67.53) |
| a direction / a gradient | 1.48 |
| a direction's Fock builds, amplitude updates, multipliers' Fock builds | 15.0, 15.0, 15.0 |
| peak resident memory, GB | 4.29 |
| the reference is without the Fock second derivatives | |

So octane has a direction beside a gradient, 1.25 and 1.48 of it in the two
runs, and no cost of the matrix. "What the directions share" is there without
the Fock second derivatives, which on butane were over half of it. The one
direction was timed twice a run.

## Every pair's gap

`Gap` is the smallest kept occupation less the largest dropped, the pairs in
its ascending order.

| h2o_dimer, pair | PNOs / PAOs | Gap | Response norm | Its share of the squares, cumulative |
|---|---|---|---|---|
| (0, 1) | 18 / 38 | 1.91e-9 | 7.888e-3 | 0.0% |
| (2, 3) | 18 / 38 | 1.91e-9 | 7.888e-3 | 0.0% |
| (1, 4) | 18 / 38 | 2.10e-9 | 9.609e-3 | 0.0% |
| (3, 4) | 18 / 38 | 2.10e-9 | 9.609e-3 | 0.0% |
| (1, 6) | 26 / 38 | 2.15e-9 | 1.089e-2 | 0.0% |
| (3, 6) | 26 / 38 | 2.15e-9 | 1.089e-2 | 0.0% |
| (4, 6) | 24 / 38 | 2.34e-9 | 1.423e0 | 99.8% |
| (4, 7) | 18 / 38 | 2.77e-9 | 1.160e-2 | 99.8% |
| (1, 2) | 17 / 38 | 3.03e-9 | 9.481e-3 | 99.8% |
| (0, 3) | 17 / 38 | 3.03e-9 | 9.481e-3 | 99.8% |
| (0, 7) | 16 / 38 | 3.14e-9 | 6.129e-3 | 99.8% |
| (2, 7) | 16 / 38 | 3.14e-9 | 6.129e-3 | 99.8% |
| (0, 5) | 23 / 38 | 3.50e-9 | 1.168e-2 | 99.8% |
| (2, 5) | 23 / 38 | 3.50e-9 | 1.168e-2 | 99.9% |
| (6, 7) | 25 / 38 | 4.31e-9 | 5.878e-3 | 99.9% |
| (5, 5) | 21 / 38 | 5.89e-9 | 2.155e-3 | 99.9% |
| (5, 6) | 31 / 38 | 6.74e-9 | 5.103e-3 | 99.9% |
| (2, 6) | 24 / 38 | 7.19e-9 | 4.217e-3 | 99.9% |
| (0, 6) | 24 / 38 | 7.19e-9 | 4.217e-3 | 99.9% |
| (4, 5) | 24 / 38 | 7.73e-9 | 1.371e-2 | 99.9% |
| (5, 7) | 22 / 38 | 9.71e-9 | 2.365e-3 | 99.9% |
| (0, 2) | 23 / 38 | 9.77e-9 | 2.437e-2 | 99.9% |
| (1, 1) | 20 / 38 | 1.13e-8 | 2.203e-3 | 99.9% |
| (3, 3) | 20 / 38 | 1.13e-8 | 2.203e-3 | 99.9% |
| (1, 5) | 22 / 38 | 1.31e-8 | 1.112e-2 | 99.9% |
| (3, 5) | 22 / 38 | 1.31e-8 | 1.112e-2 | 99.9% |
| (0, 4) | 22 / 38 | 2.34e-8 | 2.118e-2 | 99.9% |
| (2, 4) | 22 / 38 | 2.34e-8 | 2.118e-2 | 100.0% |
| (6, 6) | 24 / 38 | 2.69e-8 | 1.815e-3 | 100.0% |
| (1, 3) | 20 / 38 | 4.18e-8 | 2.587e-2 | 100.0% |
| (2, 2) | 20 / 38 | 4.42e-8 | 7.247e-3 | 100.0% |
| (0, 0) | 20 / 38 | 4.42e-8 | 7.247e-3 | 100.0% |
| (1, 7) | 20 / 38 | 4.91e-8 | 8.124e-3 | 100.0% |
| (3, 7) | 20 / 38 | 4.91e-8 | 8.124e-3 | 100.0% |
| (4, 4) | 20 / 38 | 7.61e-8 | 6.575e-3 | 100.0% |
| (7, 7) | 19 / 35 | 8.03e-8 | 5.070e-3 | 100.0% |

| butane, pair | PNOs / PAOs | Gap | Response norm | Its share of the squares, cumulative |
|---|---|---|---|---|
| (2, 5) | 45 / 89 | 2.50e-10 | 2.001e-1 | 0.6% |
| (3, 7) | 45 / 89 | 2.50e-10 | 2.001e-1 | 1.2% |
| (5, 7) | 33 / 89 | 6.68e-10 | 4.033e-2 | 1.3% |
| (4, 6) | 21 / 89 | 7.28e-10 | 2.013e-2 | 1.3% |
| (0, 1) | 21 / 89 | 7.28e-10 | 2.013e-2 | 1.3% |
| (7, 12) | 51 / 89 | 7.59e-10 | 2.245e-1 | 2.1% |
| (5, 12) | 51 / 89 | 7.59e-10 | 2.245e-1 | 2.9% |
| (0, 6) | 23 / 89 | 7.85e-10 | 3.722e-2 | 2.9% |
| (1, 4) | 23 / 89 | 7.85e-10 | 3.722e-2 | 2.9% |
| (0, 7) | 25 / 89 | 9.44e-10 | 2.856e-2 | 2.9% |
| (1, 5) | 25 / 89 | 9.44e-10 | 2.856e-2 | 2.9% |
| (4, 7) | 25 / 89 | 9.44e-10 | 2.856e-2 | 2.9% |
| (5, 6) | 25 / 89 | 9.44e-10 | 2.856e-2 | 3.0% |
| (3, 6) | 41 / 89 | 1.03e-9 | 5.760e-2 | 3.0% |
| (0, 2) | 41 / 89 | 1.03e-9 | 5.760e-2 | 3.1% |
| (1, 3) | 41 / 89 | 1.03e-9 | 5.760e-2 | 3.1% |
| (2, 4) | 41 / 89 | 1.03e-9 | 5.760e-2 | 3.2% |
| (3, 4) | 48 / 89 | 1.20e-9 | 1.047e-1 | 3.3% |
| (0, 3) | 48 / 89 | 1.20e-9 | 1.047e-1 | 3.5% |
| (2, 6) | 48 / 89 | 1.20e-9 | 1.047e-1 | 3.7% |
| (1, 2) | 48 / 89 | 1.20e-9 | 1.047e-1 | 3.8% |
| (2, 3) | 57 / 89 | 1.25e-9 | 7.854e-2 | 3.9% |
| (0, 9) | 36 / 89 | 1.32e-9 | 4.107e-2 | 4.0% |
| (4, 8) | 36 / 89 | 1.32e-9 | 4.107e-2 | 4.0% |
| (1, 10) | 36 / 89 | 1.32e-9 | 4.107e-2 | 4.0% |
| (6, 11) | 36 / 89 | 1.32e-9 | 4.107e-2 | 4.0% |
| (8, 8) | 39 / 89 | 1.41e-9 | 3.238e-2 | 4.1% |
| (9, 9) | 39 / 89 | 1.41e-9 | 3.238e-2 | 4.1% |
| (10, 10) | 39 / 89 | 1.41e-9 | 3.238e-2 | 4.1% |
| (11, 11) | 39 / 89 | 1.41e-9 | 3.238e-2 | 4.1% |
| (0, 8) | 38 / 89 | 1.42e-9 | 3.561e-2 | 4.1% |
| (6, 10) | 38 / 89 | 1.42e-9 | 3.561e-2 | 4.2% |
| (4, 9) | 38 / 89 | 1.42e-9 | 3.561e-2 | 4.2% |
| (1, 11) | 38 / 89 | 1.42e-9 | 3.561e-2 | 4.2% |
| (9, 11) | 47 / 89 | 1.51e-9 | 5.709e-2 | 4.2% |
| (8, 10) | 47 / 89 | 1.51e-9 | 5.709e-2 | 4.3% |
| (7, 10) | 40 / 89 | 1.64e-9 | 5.754e-2 | 4.3% |
| (7, 11) | 40 / 89 | 1.64e-9 | 5.754e-2 | 4.4% |
| (5, 8) | 40 / 89 | 1.64e-9 | 5.754e-2 | 4.4% |
| (5, 9) | 40 / 89 | 1.64e-9 | 5.754e-2 | 4.5% |
| (2, 12) | 59 / 89 | 1.70e-9 | 8.136e-2 | 4.6% |
| (3, 12) | 59 / 89 | 1.70e-9 | 8.136e-2 | 4.7% |
| (8, 9) | 45 / 89 | 1.83e-9 | 6.630e-2 | 4.8% |
| (10, 11) | 45 / 89 | 1.83e-9 | 6.630e-2 | 4.8% |
| (3, 9) | 51 / 89 | 2.00e-9 | 1.675e-1 | 5.3% |
| (3, 8) | 51 / 89 | 2.00e-9 | 1.675e-1 | 5.7% |
| (2, 10) | 51 / 89 | 2.00e-9 | 1.675e-1 | 6.2% |
| (2, 11) | 51 / 89 | 2.00e-9 | 1.675e-1 | 6.6% |
| (12, 12) | 51 / 89 | 2.27e-9 | 1.641e-2 | 6.6% |
| (1, 12) | 50 / 89 | 2.51e-9 | 1.311e-1 | 6.9% |
| (4, 12) | 50 / 89 | 2.51e-9 | 1.311e-1 | 7.1% |
| (0, 12) | 50 / 89 | 2.51e-9 | 1.311e-1 | 7.4% |
| (6, 12) | 50 / 89 | 2.51e-9 | 1.311e-1 | 7.7% |
| (7, 8) | 45 / 89 | 2.52e-9 | 1.538e-1 | 8.0% |
| (7, 9) | 45 / 89 | 2.52e-9 | 1.538e-1 | 8.4% |
| (5, 11) | 45 / 89 | 2.52e-9 | 1.538e-1 | 8.8% |
| (5, 10) | 45 / 89 | 2.52e-9 | 1.538e-1 | 9.1% |
| (2, 7) | 48 / 89 | 2.57e-9 | 4.045e-2 | 9.2% |
| (3, 5) | 48 / 89 | 2.57e-9 | 4.045e-2 | 9.2% |
| (8, 12) | 52 / 89 | 2.59e-9 | 8.716e-2 | 9.3% |
| (11, 12) | 52 / 89 | 2.59e-9 | 8.716e-2 | 9.4% |
| (9, 12) | 52 / 89 | 2.59e-9 | 8.716e-2 | 9.6% |
| (10, 12) | 52 / 89 | 2.59e-9 | 8.716e-2 | 9.7% |
| (3, 11) | 52 / 89 | 2.70e-9 | 7.256e-2 | 9.8% |
| (2, 9) | 52 / 89 | 2.70e-9 | 7.256e-2 | 9.8% |
| (3, 10) | 52 / 89 | 2.70e-9 | 7.256e-2 | 9.9% |
| (2, 8) | 52 / 89 | 2.70e-9 | 7.256e-2 | 10.0% |
| (1, 9) | 45 / 89 | 3.35e-9 | 5.844e-2 | 10.1% |
| (4, 11) | 45 / 89 | 3.35e-9 | 5.844e-2 | 10.1% |
| (6, 8) | 45 / 89 | 3.35e-9 | 5.844e-2 | 10.2% |
| (0, 10) | 45 / 89 | 3.35e-9 | 5.844e-2 | 10.2% |
| (4, 5) | 39 / 77 | 3.56e-9 | 1.055e0 | 27.6% |
| (0, 5) | 39 / 77 | 3.56e-9 | 1.055e0 | 44.9% |
| (6, 7) | 39 / 77 | 3.56e-9 | 1.055e0 | 62.3% |
| (1, 7) | 39 / 77 | 3.56e-9 | 1.055e0 | 79.6% |
| (8, 11) | 46 / 89 | 3.58e-9 | 7.425e-2 | 79.7% |
| (9, 10) | 46 / 89 | 3.58e-9 | 7.425e-2 | 79.8% |
| (2, 2) | 50 / 89 | 3.70e-9 | 1.051e-2 | 79.8% |
| (3, 3) | 50 / 89 | 3.70e-9 | 1.051e-2 | 79.8% |
| (1, 8) | 45 / 89 | 3.89e-9 | 9.242e-2 | 80.0% |
| (6, 9) | 45 / 89 | 3.89e-9 | 9.242e-2 | 80.1% |
| (0, 11) | 45 / 89 | 3.89e-9 | 9.242e-2 | 80.2% |
| (4, 10) | 45 / 89 | 3.89e-9 | 9.242e-2 | 80.4% |
| (4, 4) | 33 / 72 | 4.22e-9 | 1.223e-1 | 80.6% |
| (1, 1) | 33 / 72 | 4.22e-9 | 1.223e-1 | 80.8% |
| (6, 6) | 33 / 72 | 4.22e-9 | 1.223e-1 | 81.1% |
| (0, 0) | 33 / 72 | 4.22e-9 | 1.223e-1 | 81.3% |
| (0, 4) | 40 / 77 | 4.69e-9 | 7.340e-1 | 89.7% |
| (1, 6) | 40 / 77 | 4.69e-9 | 7.340e-1 | 98.1% |
| (5, 5) | 32 / 77 | 6.52e-9 | 2.471e-1 | 99.0% |
| (7, 7) | 32 / 77 | 6.52e-9 | 2.471e-1 | 100.0% |
