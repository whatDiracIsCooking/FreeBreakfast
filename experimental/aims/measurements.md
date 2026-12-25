# aims — what was measured

The tables behind [`README.md`](README.md), a section each for the engine's parts,
then the engine against the grid. Atomic units unless a unit is named. Every row
is dated; a count or a time is of the container it was run on, two threads unless
it says otherwise. `note.md §n` is the toy's note, as in the README.

**In one paragraph.** From independent samples mode `Crude` is the nearest to the
grid on pyrazine and on three of four drawn models, the fourth being undecided, and
no better than the others on the cuts ("The engine on pyrazine", "The choice of mode
on the family", "Does the basis converge to the grid?"). Neither a selection nor
pruning pays on pyrazine ("Selection in mode `Crude`", "Pruning dead TBFs"). As initial
TBFs are added no mode converges at the shipped cut of `S`; at 1e-3 mode `Crude`
settles on the cuts' lattices ("Where a refusal looks, and why 33 fails"). The amplitude step, the kept evaluations, a restart and a refined
interval are each held to an identity or an order by a test.

## The linear-vibronic model and the grid

`lvc::LvcSurrogate`, 2026-12-24
(`cargo test --release --locked --lib lvc -- --nocapture`):

| Check | Measured | Bar |
|---|---|---|
| `Cone` as an `Lvc` against `Surrogate<Cone>`, 400 seeded pairs of points: energies | 2.1e-17 | 1e-13 |
| … gradients | 6.9e-18 | 1e-13 |
| … couplings | 3.3e-16 | 1e-13 |
| … overlaps | 3.3e-16 | 1e-13 |
| N = 3, D = 4, 100 points: gradients against central differences of the energies | at most 0.06 of the bar | the difference's truncation bound |
| … `d_IJ` (up to 0.59) against central differences of the overlap | at most 0.03 of the bar | the difference's truncation bound |
| One TBF at masses (2000, 500, 1000, 4000), 400 steps of 2: energy excursion | 5.1e-7 | 1.7e-6, its Verlet estimate |

`grid::Wavepacket`, 2026-12-24
(`cargo test --release --locked --lib grid -- --nocapture`):

| Check | Measured | Bar |
|---|---|---|
| Lower population against the two-state grid it replaces: cuts at t = 900 | 2.2e-14 (wide), 2.6e-14 (narrow) | 1e-10 |
| … the cone at t = 500, through the intersection and at offset 0.5 | 1.2e-14, 6.6e-15 | 1e-10 |
| 3 oscillators after one period, 32 and 64 steps: distance from the start | 6.176e-2, 1.525e-2 (ratio 4.05) | 1 % of the splitting error's closed form, 6.167e-2 and 1.524e-2 |
| 4 oscillators, the same | 1.0860e-1, 2.6805e-2 (ratio 4.05) | 1 % of 1.0851e-1 and 2.6797e-2 |
| 3 states on 3 axes and 2 on 4, uncoupled axes: populations, moments, energy, autocorrelation against the axes alone | within the bar | 1e-10 |
| A static field on two flat surfaces 0.02 apart, `V` = 0.008, 200 steps of 5: upper population (up to 0.39) against Rabi's formula | 3.0e-14 | 1e-10 |
| The wide cut under a resonant sin² pulse over 200: upper population at dt = 4, 2, 1 | 0.13009, 0.13065, 0.13079: ratio of the changes 3.99 | 3.5 to 4.5 |

Two states on four axes, one run of 4 threads on a container shared with other
builds (load 8 on 4 cores, so an upper bound, and no measure of the scaling):

| Points | Memory | Setup | A step | `observe` | `autocorrelation` |
|---|---|---|---|---|---|
| 32⁴ | 0.10 GB | 0.6 s | 0.11 s | 0.25 s | 0.21 s |
| 48⁴ | 0.51 GB | 2.7 s | 0.50 s | 1.2 s | 1.1 s |
| 64⁴ | 1.61 GB | 7.4 s | 1.4 s | 3.6 s | 3.5 s |

## Pyrazine on the grid (`bath grid`)

The curves of `models/`, 63 rows over 120 fs. The largest change under
each refinement, 2026-12-24, bar 1e-3 on the populations:

| Start | Refinement | S1 | lower adiabatic | C(t) | over |
|---|---|---|---|---|---|
| frozen, 64 × 36 × 30 × 54, dt = 20 | half the step | 8.6e-4 | 2.9e-4 | 3.7e-3 | 120 fs |
| | 84 × 48 × 40 × 72 points | 4.2e-10 | 7.3e-4 | 1.5e-10 | 120 fs |
| adiabatic, 80 × 46 × 38 × 68, dt = 20 | half the step | 2.3e-4 | 3.0e-4 | 9.7e-4 | 23 fs |
| | 108 × 62 × 50 × 90 points | 1.8e-7 | 1.2e-6 | 2.9e-7 | 3.9 fs |

The frozen curve kept is the half-step run, the adiabatic one the base run. The
lower adiabatic population converges slower in the points than S1 because the
adiabatic states are not smooth at the intersection.

**The adiabatic curve is the weaker reference.** Its start's state jumps behind
the intersection seam, 3.2 from the centre, so its momenta fall off only as a
power and some reach the edge of any box. In the frozen start's box the edge
check (1e-8) refuses it at 3.6 fs (let go on, it has 1e-7 there by 15 fs); in a box a
quarter wider at the same spacing it passes for the whole 120 fs, and up to
23 fs the populations in the two boxes agree to six decimals. More points in
the wider box hold more of those momenta and are refused at 5.1 fs, so past
3.9 fs its convergence in the points is not shown.

| t (fs) | S1: frozen | adiabatic | lower: frozen | adiabatic | \|C\|: frozen | adiabatic |
|---|---|---|---|---|---|---|
| 0.0 | 0.0000 | 0.0191 | 0.0191 | 0.0000 | 1.0000 | 1.0000 |
| 19.4 | 0.3582 | 0.3427 | 0.5851 | 0.5707 | 0.0264 | 0.0286 |
| 38.7 | 0.7573 | 0.7503 | 0.8536 | 0.8478 | 0.0494 | 0.0504 |
| 58.1 | 0.8515 | 0.8514 | 0.9299 | 0.9271 | 0.1406 | 0.1438 |
| 77.4 | 0.7407 | 0.7352 | 0.9240 | 0.9211 | 0.0137 | 0.0122 |
| 96.8 | 0.7495 | 0.7431 | 0.8983 | 0.8945 | 0.0907 | 0.0946 |
| 116.1 | 0.8023 | 0.7957 | 0.9150 | 0.9112 | 0.0444 | 0.0496 |
| largest difference | 0.0463 (at 1.9 fs; 0.0143 past 23 fs) | | 0.0265 (at 1.9 fs; 0.0093 past 23 fs) | | 0.0405 (of C) | |

On the cone and the cuts the two starts end closer, their lower populations at
the binaries' own readouts:

| Model | \|⟨adiabatic\|frozen⟩\| at t = 0 | adiabatic | frozen |
|---|---|---|---|
| wide cut, t = 900 | 0.99992 | 0.5149 | 0.5149 (+1.6e-5) |
| narrow cut, t = 900 | 1.00000 | 0.9738 | 0.9738 (−5.5e-6) |
| cone, offset 0, t = 600 | 0.99597 | 0.5812 | 0.5869 |
| cone, one width | 0.99609 | 0.4234 | 0.4271 |
| cone, three widths | 0.99688 | 0.0344 | 0.0395 |

## The family's grids (`bath grid --model models/family/<k>.toml`, #6831)

```bash
cd experimental/aims
B="cargo run --release --locked --bin bath --"
$B family --seed 6831 --count 4
$B grid frozen --model models/family/0.toml --threads 3     # and adiabatic; 0 to 3
```

2026-12-24, 3 threads. Boxes of ±15 on each axis, 96³ points and a base time step
of 10; each run is to 120 fs, and the edge check (1e-8) passes in all 24. The norm stays
within 5.8e-13 of 1. The largest change under each refinement:

| Model | Start | half the step: S1 | lower | C(t) | 128³ points: S1 | lower | C(t) |
|---|---|---|---|---|---|---|---|
| 0 | frozen | 1.6e-4 | 2.5e-4 | 1.8e-3 | 2.8e-13 | 1.3e-4 | 8.9e-14 |
| 1 | frozen | 7.4e-5 | 6.5e-5 | 1.6e-4 | 4.3e-13 | 8.6e-5 | 1.3e-14 |
| 2 | frozen | 1.0e-4 | 4.7e-5 | 1.3e-4 | 4.2e-13 | 1.5e-4 | 1.2e-14 |
| 3 | frozen | 1.3e-4 | 7.9e-5 | 9.7e-4 | 3.8e-13 | 1.7e-4 | 4.4e-14 |
| 0 | adiabatic | 1.4e-4 | 2.7e-4 | 2.0e-3 | 1.6e-4 | 2.4e-4 | 3.0e-4 |
| 1 | adiabatic | 7.5e-5 | 7.4e-5 | 1.3e-4 | 8.0e-5 | 1.1e-4 | 1.9e-4 |
| 2 | adiabatic | 1.1e-4 | 4.2e-5 | 1.3e-4 | 5.7e-5 | 1.6e-4 | 5.7e-5 |
| 3 | adiabatic | 1.0e-4 | 3.0e-5 | 1.0e-3 | 6.8e-5 | 2.2e-4 | 1.7e-4 |

The curves kept are the half-step runs'. At pyrazine's step of 20 member 0's
lower population moved by 9.8e-4 (frozen) and 1.1e-3 (adiabatic), over the bar, so
the family's base step is 10.

**The coupling axis's points lie half a spacing off 0.** The wavefunction is
converged in the points to rounding from the frozen start (S1 above); the lower
population is not read as well, since the adiabatic states jump across the plane
where the coupling mode is 0, past the seam. With points on that plane it
moved by 2.8e-3 from 96³ to 128³ on member 0, and by 1.3e-4 with the points
beside it.

**The adiabatic start's momenta are cut at 7.** The seams are 2.35, 2.63, 2.77 and
2.71 widths from the start, where pyrazine's is 4.5, so far more of the packet lies
where its state jumps, and the jump's momenta fall off only as a power. Uncut, the
edge check refused every member in both boxes tried (half-widths 14 to 18) within
2 fs, and member 0 in boxes of half-width 28 on every axis and 48 on the coupling
one just as soon. The factor `exp(−(p/7)⁸)` on each axis takes 3e-4 to 1.2e-3 of the
norm, and the rest is normalized. On member 0 a cut at 6 and one at 8 (at dt = 20,
in boxes of ±14 and ±16) moved S1 by at most 1e-4 and the lower population by at
most 6e-4 at the seven times looked at. So the lower population starts at 1e-4 or
so and not at 0, and modes `Vector` and `Overlap` are set beside their own start
less the part cut.

Each cell is the frozen start's population, then the adiabatic one's; the last
column is the largest difference of the two over the 63 times:

| Model | Population | 0.0 | 19.4 | 38.7 | 58.1 | 77.4 | 96.8 | 116.1 fs | largest |
|---|---|---|---|---|---|---|---|---|---|
| 0 | S1 | 0.000 / 0.032 | 0.252 / 0.218 | 0.581 / 0.586 | 0.409 / 0.388 | 0.239 / 0.209 | 0.327 / 0.299 | 0.592 / 0.581 | 0.060 |
| 0 | lower | 0.033 / 0.000 | 0.943 / 0.939 | 0.626 / 0.624 | 0.801 / 0.797 | 0.449 / 0.415 | 0.843 / 0.833 | 0.713 / 0.706 | 0.048 |
| 1 | S1 | 0.000 / 0.034 | 0.311 / 0.276 | 0.820 / 0.808 | 0.903 / 0.899 | 0.855 / 0.849 | 0.920 / 0.917 | 0.906 / 0.911 | 0.046 |
| 1 | lower | 0.034 / 0.000 | 0.889 / 0.872 | 0.911 / 0.905 | 0.973 / 0.971 | 0.995 / 0.995 | 0.990 / 0.989 | 0.993 / 0.993 | 0.043 |
| 2 | S1 | 0.000 / 0.031 | 0.390 / 0.353 | 0.838 / 0.827 | 0.932 / 0.929 | 0.905 / 0.902 | 0.971 / 0.969 | 0.909 / 0.911 | 0.052 |
| 2 | lower | 0.032 / 0.000 | 0.670 / 0.637 | 0.920 / 0.914 | 0.974 / 0.972 | 0.996 / 0.995 | 0.998 / 0.997 | 0.998 / 0.998 | 0.045 |
| 3 | S1 | 0.000 / 0.043 | 0.327 / 0.293 | 0.629 / 0.609 | 0.912 / 0.913 | 0.860 / 0.861 | 0.497 / 0.470 | 0.516 / 0.498 | 0.063 |
| 3 | lower | 0.044 / 0.000 | 0.894 / 0.881 | 0.982 / 0.980 | 0.994 / 0.993 | 0.992 / 0.991 | 0.986 / 0.985 | 0.864 / 0.857 | 0.061 |

`run::ensemble` over an `Lvc`:

| Check | Measured |
|---|---|
| Pyrazine, `Draws::Streams(6243)`, against `bath samples`' first 10 (mode `Crude` under both rules, mode `Overlap`; to 120 fs, cap 20): populations, overlap with the packet, evaluations, overlaps, TBFs, children | the same bits (`cargo test --release --locked --bin bath -- --ignored`, 4.4 min) |
| The cone as an `Lvc`, 3 samples, dt = 2, every mode, against the cone's closed form | populations within 7e-16, the same counts |
| … `cone --crude`'s 18 rows at 50 samples, with the binary's model an `Lvc` | every number of "Mode `Crude` on the cone" as printed |

## The engine on pyrazine (`bath samples`, `bath swarms`)

```bash
cargo run --release --locked --bin bath -- samples --mode crude --threads 2   # 18 min
cargo run --release --locked --bin bath -- samples --mode vector --threads 2  # 5 min; overlap 7
cargo run --release --locked --bin bath -- swarms --mode crude --threads 2    # 25 min
cargo run --release --locked --bin bath -- swarms --mode vector --threads 2   # 22 s; overlap 4 min
```

The same excitation in the engine over the same 120 fs (2026-12-24), every
setting fixed before a result was read, but for the swarms' sets (below) and the
second refusal rule, added on #6238's finding on the wide cut:

- **`samples`:** 100 Wigner samples (seed 6243), one TBF on the upper state
  each, at most 20 TBFs a run, the mean of the runs that reach 120 fs.
- **`swarms`:** one amplitude vector over 9 or 33 TBFs drawn at half the
  packet's spread (0.992 and 0.998 of its norm in mode `Crude`), at most 60
  TBFs a run; one draw, so a row has no error bar.
- **All:** dt = 5, spawning along `d` at the default threshold, back-propagated
  and repeated, `Propagator::Orthonormal` with the cut 1e-6, elements at the
  centroid; mode `Crude` with the model's curvature (`Basis::with_curvature`).
- **Refusal:** `span` is `Spawning::span`, #6232's refusal of a child by its
  projection onto the whole basis; `own state` its refusal by the TBFs on its
  own state alone, the other modes' rule.

The populations are read from the wavefunction at drawn points, as the grid's
are, and not from the engine's shares; the drawing's error is about 0.004 for a
swarm. Each cell is the root mean square over the 63 times against the frozen
curve, then against the adiabatic one; a mode's own reference is in bold. The
two curves themselves differ by 0.046 in S1 and 0.027 in the lower state at
most, so which one is read changes no ordering here.

| Run | S1 | lower adiabatic | \|C\| | children made | first ones refused | repeated refused | smallest eigenvalue of `S` | to 120 fs |
|---|---|---|---|---|---|---|---|---|
| `Crude`, 100 samples, span | **0.047** / 0.042 | **0.061** / 0.059 | - | 1827 | 947 | 30095 | 4.0e-2 | 98 of 100 |
| `Crude`, 100 samples, own state | **0.053** / 0.049 | **0.071** / 0.069 | - | 1851 | 998 | 24186 | 4.0e-2 | 99 of 100 |
| `Vector`, 100 samples | 0.165 / **0.162** | 0.249 / **0.245** | - | 1281 | 689 | 17244 | 3.9e-2 | 69 of 100 |
| `Overlap`, 100 samples | 0.172 / **0.169** | 0.261 / **0.256** | - | 1806 | 962 | 23631 | 3.8e-2 | 97 of 100 |
| `Crude`, swarm of 9, span | **0.215** / 0.210 | **0.224** / 0.220 | **0.047** / 0.046 | 51 | 57 | 1596 | 1.5e-2 | yes |
| `Crude`, swarm of 9, own state | **0.068** / 0.064 | **0.049** / 0.053 | **0.042** / 0.044 | 51 | 39 | 919 | 1.5e-2 | yes |
| `Crude`, swarm of 33, span | **0.370** / 0.365 | **0.422** / 0.418 | **0.071** / 0.070 | 27 | 74 | 1706 | 2.3e-4 | yes |
| `Crude`, swarm of 33, own state | **0.248** / 0.243 | **0.282** / 0.278 | **0.041** / 0.042 | 27 | 41 | 494 | 2.3e-4 | yes |
| `Vector`, swarm of 9 | 0.051 / **0.059** | 0.089 / **0.074** | 0.150 / **0.159** | - | - | - | - | refused at 17.7 fs, `CentroidSign`; the rows up to there |
| `Vector`, swarm of 33 | 0.029 / **0.026** | 0.043 / **0.024** | 0.126 / **0.123** | - | - | - | - | refused at 13.2 fs, `CentroidSign`; the rows up to there |
| `Overlap`, swarm of 9 | 0.122 / **0.121** | 0.177 / **0.172** | 0.075 / **0.079** | 51 | 39 | 919 | 1.3e-2 | yes |
| `Overlap`, swarm of 33 | 0.385 / **0.381** | 0.605 / **0.601** | 0.058 / **0.058** | 27 | 34 | 443 | 1.5e-4 | yes |
| `Crude`, swarm of 9, span, no curvature | **0.228** / 0.223 | **0.248** / 0.244 | **0.045** / 0.044 | 51 | 57 | 1596 | 1.5e-2 | yes |
| `Crude`, swarm of 9, span, dt = 2.5 | **0.217** / 0.212 | **0.226** / 0.223 | **0.048** / 0.048 | 51 | 57 | 3150 | 1.5e-2 | yes |

The norm projected out is 0 in every run. Largest differences from the mode's
own reference: samples 0.094 and 0.125 (`Crude`, span), 0.105 and 0.138 (own
state), 0.270 and 0.324 (`Vector`), 0.281 and 0.336 (`Overlap`) in S1 and the
lower state; swarms of 9 0.330 and 0.357 (span), 0.182 and 0.114 (own state),
0.224 and 0.360 (`Overlap`).

| t (fs) | grid, frozen | `Crude` samples, span | own state | swarm of 9, span | own state | grid, adiabatic | `Vector` samples | `Overlap` samples | its swarm of 9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.019 | 0.020 | 0.020 | 0.017 | 0.017 | 0.000 | 0.000 | 0.000 | 0.000 |
| 19.4 | 0.585 | 0.565 | 0.566 | 0.508 | 0.682 | 0.571 | 0.353 | 0.395 | 0.210 |
| 38.7 | 0.854 | 0.816 | 0.815 | 0.541 | 0.907 | 0.848 | 0.601 | 0.589 | 0.679 |
| 58.1 | 0.930 | 0.847 | 0.834 | 0.586 | 0.921 | 0.927 | 0.627 | 0.607 | 0.692 |
| 77.4 | 0.924 | 0.808 | 0.794 | 0.786 | 0.864 | 0.921 | 0.630 | 0.628 | 0.723 |
| 96.8 | 0.898 | 0.840 | 0.826 | 0.718 | 0.890 | 0.894 | 0.644 | 0.629 | 0.771 |
| 116.1 | 0.915 | 0.858 | 0.841 | 0.744 | 0.910 | 0.911 | 0.645 | 0.630 | 0.770 |

Lower adiabatic population; the samples' standard errors are 0.010 to 0.022 in
mode `Crude`, up to 0.037 in the others.

**What it shows.**

- **Mode `Crude` is nearer the grid than the other two** with samples, by a
  factor of 3 to 4 in both populations. It still leaves the lower state 0.06 to
  0.12 short from 58 fs on, five of its standard errors or more.
- **The refusal rule matters to a swarm and hardly to one TBF.** Without the
  other states' TBFs in the test the swarm of 9 is three to five times nearer in
  both populations, and that of 33 by a third; this is what the wide cut
  suggested (#6238). With samples the shipped rule is the nearer by 0.007 and
  0.010, less than one standard error. Under `span` a swarm in mode `Crude` is
  also further off than one of 9 in mode `Overlap`; under `own state` it is nearer.
- **More initial TBFs are not better here.** Every swarm reaches its cap, and 33
  members leave room for 27 children where 9 leave 51. None is converged in
  the count of TBFs.
- **Mode `Vector` often cannot finish.** 31 of 100 samples and both swarms stop
  where the sign of a pair's state at its centroid is undecided
  (`CentroidSign`); its mean is over the 69 that did not, which are not a fair
  draw. `Overlap` asks for no such sign between states and loses 3, `Crude` 1 or
  2, each at a TBF whose state turns whole in one step.
- **The curvature** is worth 0.013 in S1 and 0.024 in the lower state, and half
  the step 0.002 and 0.003, both on the swarm of 9 under `span`, whose error is
  mostly the rule's.

**The autocorrelation function** is compared for the swarms alone, as
`⟨ψ_0|Ψ(t)⟩` over Ψ's norm. An average over samples has none to set against the
grid's: each run overlaps its own Gaussian and not the packet, and the phases
between the runs, which C is made of, are not there. Past 20 fs the grid's
|C| is at most 0.19 (at 31 fs), so an error of 0.04 is not small: at 58 fs, in
its second recurrence, it is 0.141, and 0.107 in the best row (9, own state) and
0.291 under `span`. C with its phase is worse: the largest |ΔC| is 0.25 and 0.43 in
those two, and 0.86 and 1.38 in mode `Overlap`'s, whose elements at the centroid
leave out the curvature over a TBF's width, a constant energy of `Σω/4` that
turns C.

**The refused swarms.** The sets first fixed were the packet's lattices of 1,
17 and 33 TBFs, and 33 drawn. All the lattices stop, in every mode and under
both rules, at 17.9, 12.1 and 10.8 fs: the model is symmetric in v10a, the
coordinate that couples the states, and a TBF at rest at 0 in it runs through
the intersection itself, where its two states exchange in one step and the
overlap is 0. `run` refuses it at dt = 5 and at 2.5. The 9 drawn were added
when the lattices had stopped, before any swarm's curve was read, and stand for
the lattices of 17 in the rows without the curvature and at half the step.
`swarms` still runs the lattices.

## The modes at the TBFs' own centres, and the cap (#6246)

Two checks on the rows above, 2026-12-24: whether mode `Crude`'s lead is its
elements or the other modes' centroid, and whether the cap of 20 TBFs is what
leaves it short. What each outcome would mean, and which samples, was written
down before either was run. Everything but what a row names is as above.

```bash
B="cargo run --release --locked --bin bath -- samples --threads 2 --keep DIR"
$B --elements centres --rule span                              # 32 min
$B --mode crude --rule span --samples 30 --cap 20,40,60        # 110 min
```

`--keep` writes each finished sample into DIR and reads the ones it finds, so a
command stopped and given again goes on. An error is the rms over the 63 times of
the mean curve less the grid's from the mode's own start, and its standard error
the jackknife's over the samples.

**The other modes at `Elements::Centres`.** They ask for no centroid and no sign
there, so `Vector` finishes 99 samples of 100 where it finished 69:

| Run | finished | at the cap | evaluations a run | overlaps a run | S1 | lower adiabatic |
|---|---|---|---|---|---|---|
| `Crude`, span | 98 | 95 | 16644 | 136116 | 0.047 | 0.061 |
| `Crude`, own state | 99 | 97 | 16896 | 142477 | 0.053 | 0.071 |
| `Vector`, centres | 99 | 97 | 16896 | 0 | 0.148 | 0.231 |
| `Overlap`, centres | 97 | 94 | 16755 | 0 | 0.181 | 0.280 |

Over the samples that finished in both, beside `Crude` under `span`:

| | samples | population | `Crude` | the other | margin | errors combined |
|---|---|---|---|---|---|---|
| `Vector`, centres | 98 | S1 | 0.047 ± 0.006 | 0.147 ± 0.014 | 0.100 | 0.015 |
| | | lower | 0.061 ± 0.009 | 0.228 ± 0.021 | 0.167 | 0.023 |
| `Overlap`, centres | 95 | S1 | 0.048 ± 0.007 | 0.180 ± 0.014 | 0.132 | 0.015 |
| | | lower | 0.063 ± 0.009 | 0.278 ± 0.021 | 0.216 | 0.023 |

- **`Crude`'s lead is its elements**, over six combined errors in both
  populations, for the same evaluations. The overlaps are what it costs more.
- `Vector` at the centres makes the children `Crude` makes under `own state`,
  1851 with the same refusals: the TBFs are the same and only the amplitudes
  differ.
- `Vector` at the centres is no further off than at the centroid (0.162 and
  0.245, over its 69); `Overlap` is by 0.012 and 0.024, about one standard error.

**The cap,** `Crude` under `span`, the first 30 samples, over the 29 that
finished at all three (sample 21 stops at a root flip once the cap lets its TBF
29 be made):

| cap | at the cap | TBFs, mean | evaluations a run | overlaps a run | S1 | lower adiabatic |
|---|---|---|---|---|---|---|
| 20 | 30 of 30 | 20.0 | 16786 | 137578 | 0.043 ± 0.007 | 0.050 ± 0.011 |
| 40 | 29 of 29 | 40.0 | 28913 | 441932 | 0.036 ± 0.006 | 0.045 ± 0.010 |
| 60 | 28 of 29 | 59.5 | 38456 | 834925 | 0.033 ± 0.005 | 0.039 ± 0.008 |

| | S1 | lower adiabatic |
|---|---|---|
| error at 60 less at 20, its standard error sample by sample | −0.0100 ± 0.0042 | −0.0119 ± 0.0068 |
| error at 60 less at 40 | −0.0033 ± 0.0026 | −0.0063 ± 0.0041 |
| the curve's change from 40 to 60, rms, and the rms of its standard error | 0.0055, 0.0047 | 0.0068, 0.0053 |

- **The cap is part of the error, and no value tried is enough.** The rule set
  beforehand called it converged if the error fell from 20 to 60 by more than its
  standard error, which it does, and the curve's change from 40 to 60 lay within
  its own, which it does not. That second test is strict: a change of nothing but
  noise would fail it about half the time, so it is not shown that 60 is too
  few either.
- **It buys a quarter of the error** for 2.3 times the evaluations and 6 times
  the overlaps. At 60 TBFs the lower state is still 0.03 to 0.07 short from 58 fs
  on. The default stays 20.
- Not run, for time: the same under `own state`, and the modes at the centres by
  `Propagator::Midpoint`.

## What the rest of the samples' error is (`bath samples --place`, `bath elements`, #7072)

One lever at a time on pyrazine, mode `Crude` under `span`, the first 30 of the
samples above, everything a row does not name as there: the cap, where and when
children are made, and the elements.

```bash
B="cargo run --release --locked --bin bath --"
C="$B samples --mode crude --rule span --samples 30 --threads 2 --keep DIR"
$C --cap 20,60,100 --place shipped
$C --place shipped,first,second,dense
$B elements --samples 4 --nodes 3,7,11 --threads 2
```

- **The cap:** 100, beside 60 and 20 made again.
- **The place,** at the cap of 20, so for one number of TBFs: `first`, one child a
  region (`Spawning::repeated` off); `second`, that and one more, made at the first
  later point of the region its overlap allows (`Spawning::repeats` = 1); `shipped`,
  as many of those as it allows; `dense`, as many as an overlap of 0.9 allows in place
  of 0.6 (`Spawning::overlap_cap`).
- **The elements:** every pair of a sample's last basis, by Gauss–Hermite quadrature on
  the nodes of `Elements::Quadrature`, at least 3, 7 and 11 a coordinate. That
  setting itself is no row: mode `Crude` does not take it, since its states follow r.

**Written before a row was read:**

- **An error** is as above: the rms over the 63 times of the mean curve less the
  frozen start's grid, one a population, over the samples that finished in every row
  compared.
- **A lever accounts for a share of a population's error** when its row moves that error,
  either way, by more than two of the *paired* standard errors, the jackknife's of the
  difference over the same samples. The paired one decides because the rows share
  their samples; the two rows' own errors combined are given beside it and decide
  nothing. The cap is asked twice: 100 against 60 is what item 1 of the README's list asks
  (more TBFs than 60), 100 against 20 the whole of it. A place is asked against
  `shipped`.
- **The elements** have no row to run again. Their share is bounded: `‖ΔH‖_F` over the
  smallest eigenvalue of `S`, times 120 fs, bounds what their difference does to the
  wavefunction, and twice that a population. Under 1e-3 they account for nothing.
- **The draw.** 30 samples leave an error of their own, whatever the TBFs do. The rms
  standard error of the mean curve says how much; it is given beside each row, and
  decides nothing.

**What was measured** (2026-12-25, 2 threads, other work on the box; the places 2 to 4
min a row, the cap of 60 half an hour and that of 100 three hours, in pieces of two
samples by `--samples n`, and `elements` 5 min). An error is over a row's own finished
samples; "of the draw" is what their number alone leaves:

| Lever | Row | finished | at the cap | TBFs, mean | evaluations a run | S1 | of the draw | lower adiabatic | of the draw |
|---|---|---|---|---|---|---|---|---|---|
| none | cap 20, `shipped` | 30 of 30 | 30 | 20.0 | 16786 | 0.043 ± 0.007 | 0.019 | 0.050 ± 0.011 | 0.019 |
| cap | 60 | 29 | 28 | 59.5 | 38456 | 0.033 ± 0.005 | 0.018 | 0.039 ± 0.008 | 0.018 |
| cap | 100 | 29 | 25 | 95.2 | 53312 | 0.036 ± 0.004 | 0.017 | 0.048 ± 0.008 | 0.018 |
| place | `first` | 30 | 1 | 12.6 | 6703 | 0.060 ± 0.013 | 0.026 | 0.072 ± 0.018 | 0.028 |
| place | `second` | 30 | 30 | 20.0 | 15898 | 0.046 ± 0.008 | 0.019 | 0.058 ± 0.011 | 0.019 |
| place | `dense` | 29 | 29 | 20.0 | 18236 | 0.097 ± 0.021 | 0.027 | 0.124 ± 0.026 | 0.031 |
| elements | quadrature, 11 nodes | 4 bases | - | 20 | no run | moved by under 1e-4 | - | moved by under 1e-4 | - |

Each lever's move, over the samples that finished in the rows it is asked of:

| Row | against | samples | population | moves the error by | paired error | errors combined | accounts for a share |
|---|---|---|---|---|---|---|---|
| cap 100 | cap 60 | 29 | S1 | +0.0031 | 0.0031 | 0.0061 | no |
| | | | lower | +0.0091 | 0.0070 | 0.0111 | no |
| cap 100 | cap 20 | 29 | S1 | −0.0070 | 0.0052 | 0.0081 | no |
| | | | lower | −0.0028 | 0.0100 | 0.0133 | no |
| `first` | `shipped` | 30 | S1 | +0.0166 | 0.0146 | 0.0151 | no |
| | | | lower | +0.0219 | 0.0210 | 0.0208 | no |
| `second` | `shipped` | 30 | S1 | +0.0025 | 0.0034 | 0.0103 | no |
| | | | lower | +0.0072 | 0.0050 | 0.0151 | no |
| `dense` | `shipped` | 29 | S1 | +0.0515 | 0.0166 | 0.0220 | **yes**, a larger error |
| | | | lower | +0.0708 | 0.0197 | 0.0285 | **yes**, a larger error |

The elements of four samples' last bases, 840 pairs, the worst of the four:

| nodes a coordinate, least | most a pair | pairs left out | their largest overlap | largest \|ΔS\| | largest \|ΔH\| | the wavefunction over 120 fs, at most |
|---|---|---|---|---|---|---|
| 3 | 23715 | 39 | 1.4e-4 | 1.7e-4 | 2.3e-5 | 1.7 |
| 7 | 28875 | 40 | 1.4e-4 | 1.9e-6 | 1.4e-7 | 1.2e-2 |
| 11 | 29887 | 98 | 2.9e-4 | 9.9e-9 | 1.0e-9 | 3.5e-5 |

- **No lever takes any of what is left.** One moves the error by the criterion, `dense`,
  and it doubles it.
- **More TBFs than 60 are not it.** At 100 the error is no smaller than at 60 in either
  population, and larger in both by about one paired error, for 1.4 times the evaluations and
  2.1 times the overlaps. The 60 of this table are the ones above to the last digit. From 20
  to 60 S1's error falls by 2.4 paired errors, 0.0100 ± 0.0042, and the lower state's
  by 1.7, 0.0119 ± 0.0068: by this criterion the first 40 TBFs more count, in S1 alone, and the
  next 40 not.
- **Nor is the place, among those tried.** The shipped rule is the nearest of the four
  in both populations. `second` is within 0.003 and 0.007 of it. `first` is 0.02
  further off at two fifths of the evaluations, and that is not shown either. `dense`
  puts the same 20 TBFs closer together, and its lower state is 0.07 to 0.10 under
  `shipped`'s from 58 fs on. It was not run at a larger cap.
- **The elements are exact here**, so no quadrature can better them. The model's
  electronic Hamiltonian is linear in r but for a curvature its states share,
  which is what a mode `Crude` element holds with `Basis::with_curvature`. The difference
  is the quadrature's own and falls with its nodes; the pairs left out take more
  than 30000 nodes or 31 a coordinate. The table's bound is over the pairs
  integrated. On a molecule the elements are not exact, and this says nothing of them.
- **The draw is a part of it:** 30 samples alone leave 0.02 rms, and taken out in squares
  the error at the cap of 100 is 0.032 and 0.044.
- **What is left to look at is the average itself**, an argument and no measurement.
  A sample is a Gaussian of the packet's width at a point drawn from the packet's
  Wigner distribution, so the samples together have twice the packet's variance in every
  coordinate and momentum, and so twice its zero-point energy. Runs each exact would then still not average to the grid's curve. The same samples each run on the grid
  say by how much, and what the engine adds: the next section.

The rows of 60 and 100 TBFs are affordable since a point's `S` is diagonalized once for the
step, the next and every would-be child, and Jacobi's rotations run over rows: four samples at the
cap of 20 take 8 s of CPU where they took 19, built with
`RUSTFLAGS="-C target-cpu=native"`, and their files are the same to the byte.

## What the samples' average can reach (`bath exact`, #7096)

The same 30 samples each run on the grid, so by no engine at all, and averaged as the
engine's are: what an exact engine would give from this start. `note.md` §10 says why
that is not the packet's curve: the samples together have twice its variance in every
coordinate and momentum.

```bash
B="cargo run --release --locked --bin bath -- exact"
$B --samples 30 --cap 20,60 --threads 2 --keep DIR
$B half --samples 30 --threads 2 --keep DIR
```

- **The start** of a sample's grid is the engine's TBF: the packet's Gaussian at the
  drawn centre and momentum, times one constant vector, the upper adiabatic state at
  that centre (`grid::Wavepacket::frozen`), since a TBF of mode `Crude` holds its own
  centre's state. It is not diabatic S2 but for a sample at Q = 0.
- **The box** of each is its own: where the packet's run in the frozen box above has
  all but 1e-8 of itself, wider at every end by the sample's distance `hypot(q, p)` in
  the mode, which is how far the common oscillator carries it, in coordinates and in
  momenta, and by 0.35 more. dt = 20, the base run's above. A run is made again wider if over 1e-8
  comes to the outer 5 % of a coordinate at any step or of the momenta at any second
  row.
- **The engine's rows** are #7072's, mode `Crude` under `span` at caps of 20 and 60.

**Written before a row was read:**

- **The errors** are the rms over the 63 times of (a) the exact samples' mean less the
  packet's grid, (b) the engine's mean less the exact samples' mean, (c) the
  engine's mean less the packet's grid, the last the one above. All three are over the
  samples whose engine run finished, their standard errors the jackknife's.
- **The average accounts for a share of a population's error** when (c) exceeds (b) by
  more than two paired standard errors, the jackknife's of (c) less (b) over the same
  samples.
- **The draw.** (b) compares the same samples, so what 30 of them leave by their number
  is mostly not in it, and it is in (a) and (c). A share is then the average's of
  these 30: the mixture's and the draw's together. The rms standard error of the mean
  curve is beside (a), and what is left of (a) once it is taken out in squares is the
  mixture's own.
- **Convergence:** the sample whose box takes the most points, at half the step. The
  rms over the times of what a population moves by is to be under a tenth of the rms
  standard error of the exact samples' mean curve; the largest is beside it.

**What was measured** (2026-12-25; the 30 grids 3 hours at 2 threads beside other work, 2
to 25 min each, 5.0 to 11.1 million points, under 1 GiB; `half` 10 min; built with
`RUSTFLAGS="-C target-cpu=native"`). No sample came to an edge of its first box, the
outer momenta held 9e-11 at most, and the norm stayed within 4e-13 of 1. The engine's
rows are #7072's files, which this binary makes again to the byte (all 30 at the cap of 20,
one at 60).

| cap | samples | population | (a) exact samples against the packet | of the draw | left | (b) engine against the exact samples | (c) engine against the packet | (c) less (b) | paired error | the average accounts for a share |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 30 | S1 | 0.0299 ± 0.0060 | 0.0119 | 0.0274 | 0.0397 ± 0.0037 | 0.0430 ± 0.0069 | +0.0033 | 0.0053 | no |
| | | lower | 0.0294 ± 0.0096 | 0.0151 | 0.0252 | 0.0362 ± 0.0067 | 0.0505 ± 0.0105 | +0.0143 | 0.0057 | **yes** |
| 60 | 29 | S1 | 0.0303 ± 0.0062 | 0.0121 | 0.0278 | 0.0346 ± 0.0027 | 0.0329 ± 0.0046 | −0.0017 | 0.0046 | no |
| | | lower | 0.0283 ± 0.0093 | 0.0154 | 0.0237 | 0.0278 ± 0.0048 | 0.0385 ± 0.0077 | +0.0107 | 0.0056 | no |

The sample whose box takes the most points, 80 × 48 × 36 × 80, at half the step:

| sample | population | moves by, rms | largest | a tenth of the standard error, rms |
|---|---|---|---|---|
| 25 | S1 | 2.3e-4 | 8.1e-4 | 1.2e-3 |
| | lower | 2.2e-4 | 6.1e-4 | 1.5e-3 |

The mean curves over the 30 samples, the engine at the cap of 20:

| t (fs) | S1: packet | exact samples | engine | lower: packet | exact samples | engine |
|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.017 ± 0.004 | 0.017 ± 0.004 | 0.019 | 0.021 ± 0.002 | 0.020 ± 0.001 |
| 19.4 | 0.358 | 0.363 ± 0.011 | 0.317 ± 0.023 | 0.585 | 0.534 ± 0.037 | 0.581 ± 0.039 |
| 38.7 | 0.757 | 0.726 ± 0.015 | 0.743 ± 0.019 | 0.854 | 0.815 ± 0.014 | 0.835 ± 0.017 |
| 58.1 | 0.852 | 0.822 ± 0.009 | 0.794 ± 0.016 | 0.930 | 0.906 ± 0.008 | 0.862 ± 0.015 |
| 77.4 | 0.741 | 0.684 ± 0.017 | 0.667 ± 0.023 | 0.924 | 0.880 ± 0.009 | 0.823 ± 0.014 |
| 96.8 | 0.750 | 0.750 ± 0.014 | 0.733 ± 0.017 | 0.898 | 0.887 ± 0.007 | 0.848 ± 0.017 |
| 116.1 | 0.802 | 0.785 ± 0.006 | 0.765 ± 0.020 | 0.915 | 0.901 ± 0.006 | 0.868 ± 0.017 |

- **An exact engine would be 0.03 off from this start,** in both populations, by five and
  three of its standard errors. Taken out in squares the 30 samples' own number leaves
  0.027 and 0.025, the mixture's own, which no number of samples mends.
- **By the criterion the average accounts for a share in one case of four:** the lower
  state at the cap of 20, 2.5 paired errors, 0.014 of 0.050. At 60 it is 1.9 there, and
  in S1 the difference is under one at both caps.
- **The errors do not add.** In S1 (b) is as large as (c): the engine is as far from its
  own samples' exact average as from the packet, on another side at enough times that
  the average's part does not show in (c). Under 0.03 for (c) would be such a
  cancelling and no better engine.
- **The engine's own part is as large or larger,** 0.040 and 0.036 at the cap of 20 and
  0.035 and 0.028 at 60, to (a)'s 0.030 and 0.029, 0.030 and 0.028. The two are within
  their standard errors, or little over, of each other. In the lower state, at the times
  above from 58 fs on, the engine is 0.03 to 0.06 under the exact samples and they 0.01
  to 0.04 under the packet.
- One model and one set of 30 draws. The exact samples say nothing of what in the
  engine makes (b).

## The choice of mode on the family (`bath samples --model`, #6842)

Whether four more models with a bath make pyrazine's choice of mode: the drawn
ones of "The family's grids", 50 Wigner samples each to 120 fs, the cap 20,
everything else as in "The engine on pyrazine". Twelve rows, one a command, and a
last one that reads the kept samples of a model and sets its rows side by side:

```bash
B="cargo run --release --locked --bin bath -- samples --samples 50 --threads 3 --keep DIR"
$B --model models/family/0.toml --mode crude --rule span          # and 1, 2, 3
$B --model models/family/0.toml --mode vector --elements centres  # and overlap
$B --model models/family/0.toml --rule span --elements centres    # the tables below
```

**Written before a row was run:**

- **A margin** is the other mode's rms error from its own start's grid less
  `Crude`'s from its own, over the samples that finished in both, in one population;
  its standard error is the two jackknife errors combined, as on pyrazine. The
  paired one is given beside it and decides nothing.
- **A model sides with `Crude`** over another mode if both margins, S1's and the
  lower state's, exceed two standard errors, **against it** if either is under
  minus two, and **is undecided** otherwise. It sides with `Crude` as a whole if it does over
  `Vector` and over `Overlap`, and against it if it does against either.
- **Lost samples.** A sample whose TBF's state turns whole in a step is refused, and
  that is a sample that meets the intersection. The comparison is over those both
  modes finished, so it says nothing of the hard ones. How many each mode lost is
  given, and `Crude`'s error with and without the samples the other lost.

**What was measured** (2026-12-24 and 25; 50 to 270 s a row on 3 threads, other work
on the box). A run's mean over the samples that finished; an error is against the
mode's own start's grid:

| Model | Run | finished | evaluations | overlaps | S1 | lower adiabatic |
|---|---|---|---|---|---|---|
| 0 | `Crude`, span | 42 of 50 | 17632 | 145776 | 0.196 ± 0.009 | 0.118 ± 0.008 |
| | `Vector`, centres | 43 | 17901 | 0 | 0.221 ± 0.010 | 0.139 ± 0.008 |
| | `Overlap`, centres | 41 | 17925 | 0 | 0.233 ± 0.009 | 0.142 ± 0.009 |
| 1 | `Crude`, span | 44 | 17160 | 142436 | 0.057 ± 0.011 | 0.084 ± 0.014 |
| | `Vector`, centres | 44 | 17453 | 0 | 0.140 ± 0.021 | 0.238 ± 0.034 |
| | `Overlap`, centres | 44 | 17464 | 0 | 0.133 ± 0.019 | 0.232 ± 0.032 |
| 2 | `Crude`, span | 49 | 15632 | 122111 | 0.089 ± 0.010 | 0.095 ± 0.010 |
| | `Vector`, centres | 48 | 15860 | 0 | 0.148 ± 0.018 | 0.218 ± 0.024 |
| | `Overlap`, centres | 49 | 15881 | 0 | 0.183 ± 0.015 | 0.265 ± 0.022 |
| 3 | `Crude`, span | 43 | 18701 | 164279 | 0.055 ± 0.004 | 0.086 ± 0.012 |
| | `Vector`, centres | 43 | 18823 | 0 | 0.125 ± 0.014 | 0.316 ± 0.038 |
| | `Overlap`, centres | 44 | 18879 | 0 | 0.124 ± 0.014 | 0.319 ± 0.039 |

Over the samples that finished in both:

| Model | beside | samples | population | `Crude` | the other | margin | errors combined | margin over it | paired error |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `Vector` | 40 | S1 | 0.1930 ± 0.0089 | 0.2204 ± 0.0106 | 0.0274 | 0.0138 | **1.99** | 0.0081 |
| | | | lower | 0.1157 ± 0.0077 | 0.1383 ± 0.0081 | 0.0226 | 0.0112 | 2.02 | 0.0079 |
| | `Overlap` | 38 | S1 | 0.1910 ± 0.0088 | 0.2336 ± 0.0097 | 0.0426 | 0.0131 | 3.3 | 0.0095 |
| | | | lower | 0.1137 ± 0.0076 | 0.1422 ± 0.0089 | 0.0285 | 0.0117 | 2.4 | 0.0092 |
| 1 | `Vector` | 44 | S1 | 0.0567 ± 0.0111 | 0.1398 ± 0.0206 | 0.0830 | 0.0234 | 3.5 | 0.0175 |
| | | | lower | 0.0844 ± 0.0135 | 0.2377 ± 0.0343 | 0.1533 | 0.0368 | 4.2 | 0.0288 |
| | `Overlap` | 43 | S1 | 0.0558 ± 0.0113 | 0.1327 ± 0.0189 | 0.0769 | 0.0220 | 3.5 | 0.0177 |
| | | | lower | 0.0836 ± 0.0137 | 0.2304 ± 0.0326 | 0.1469 | 0.0353 | 4.2 | 0.0286 |
| 2 | `Vector` | 48 | S1 | 0.0888 ± 0.0100 | 0.1478 ± 0.0179 | 0.0590 | 0.0205 | 2.9 | 0.0143 |
| | | | lower | 0.0956 ± 0.0104 | 0.2181 ± 0.0242 | 0.1225 | 0.0263 | 4.7 | 0.0185 |
| | `Overlap` | 49 | S1 | 0.0887 ± 0.0098 | 0.1831 ± 0.0148 | 0.0944 | 0.0178 | 5.3 | 0.0137 |
| | | | lower | 0.0952 ± 0.0102 | 0.2645 ± 0.0216 | 0.1692 | 0.0239 | 7.1 | 0.0184 |
| 3 | `Vector` | 41 | S1 | 0.0574 ± 0.0045 | 0.1229 ± 0.0140 | 0.0655 | 0.0147 | 4.5 | 0.0126 |
| | | | lower | 0.0894 ± 0.0127 | 0.3106 ± 0.0391 | 0.2212 | 0.0411 | 5.4 | 0.0320 |
| | `Overlap` | 41 | S1 | 0.0563 ± 0.0045 | 0.1200 ± 0.0144 | 0.0637 | 0.0151 | 4.2 | 0.0133 |
| | | | lower | 0.0886 ± 0.0128 | 0.3067 ± 0.0407 | 0.2181 | 0.0427 | 5.1 | 0.0338 |

- **Three of the four side with `Crude`** (1, 2 and 3), over both other modes, by 2.9
  to 7.1 standard errors, for the same evaluations to 2 %. **None is against it, and
  model 0 is undecided:** it sides over `Overlap`, and over `Vector` its margin in S1
  is 1.99 standard errors where the criterion asks for more than 2. All sixteen
  margins are positive; by the paired error, which was not the criterion, model
  0's are 2.8 to 4.5 of it.
- **What sets model 0 apart**, one model and so no more than a description: its
  packet comes back. After 39 fs the grid's lower adiabatic population falls again to
  0.43, where on 1, 2 and 3 it stays over 0.84, and at 77 fs its S1 is 0.24 where
  the three modes give 0.61 to 0.64. All three miss that return, so all three
  are far off and the margin is a small part of the error. It also has the smallest
  coupling and gap of the four and the nearest seam (0.117 and 0.633 eV, 2.35
  widths).
- **`Crude` itself is not near the grid.** Its rms is 0.055 to 0.196 in S1 and 0.084
  to 0.118 in the lower state, pyrazine's 0.047 and 0.061. On 1 and 2 its lower state
  is 0.09 to 0.13 short from 58 fs on, five standard errors or so and more.
- **The samples lost.** 1 to 9 of 50 a row, 22 of 200 in each mode, all of them root
  flips, where pyrazine, whose seam is further, lost 1 to 3 of 100. No mode loses
  more than another in all, and 14 samples are lost in all three, most as the
  initial TBF's own state turns. **The comparison is biased towards the easy
  samples**, and what the modes do on the others is not known. Two looks
  at it: `Crude`'s error without the samples the other mode lost differs by at most
  0.005 from its error with them; and with every sample counted for as long as it
  ran in both, all sixteen margins stay positive, 0.019 to 0.215, none lower by
  more than 0.012.
- Not measured: the other refusal rule, and a cap over 20, which every run but a few of
  model 2's fills. The flips followed (`Settings::flip`) are below.

### The flips followed, on models 0 and 3 (`bath samples --flip follow`, #7073)

The rows above once more where they are weakest, with the samples a flip took:
model 0, the undecided one, and model 3, which of the others lost the most (20 of its
150 runs, model 1 18, model 2 4). Every command is the one above but for the flag
(and two threads, which changes no number):

```bash
B="cargo run --release --locked --bin bath -- samples --samples 50 --threads 2 --keep DIR --flip follow"
$B --model models/family/0.toml --mode crude --rule span          # and 3
$B --model models/family/0.toml --mode vector --elements centres  # and overlap
$B --model models/family/0.toml --rule span --elements centres    # the tables below
```

**Written before a row was run:**

- **The criterion is the one above,** unchanged: a margin and its combined error over
  the samples that finished in both, a model with `Crude` over another mode if both
  populations' margins exceed two standard errors, against it if either is under minus
  two, undecided otherwise. Model 0's S1 over `Vector` is what it is asked for.
- **All 50 samples count.** Where a mode still refuses one, how many is given, and the
  comparison is over the common ones, which is then said.
- **`Follow` becomes the advice for samples** if no error of the six rows, in either
  population, is larger than the same row's above without the lost samples: twelve
  comparisons, each as it falls. The default stays `Refuse` either way.
- **The return** of model 0's packet is read at 77 fs, where the grid's S1 is 0.24: a
  mode follows it if its S1 there comes within two standard errors.

**What was measured** (2026-12-25; 119 to 602 s a row on 2 threads, other work on the
box). **Every run finished, `Vector`'s too:** no centroid's sign refuses it, since
`Elements::Centres` asks for none. So all is over the 50 samples:

| Model | Run | finished | evaluations | overlaps | S1 | lower adiabatic | without the lost: S1 | lower |
|---|---|---|---|---|---|---|---|---|
| 0 | `Crude`, span | 50 of 50 | 17703 | 147159 | 0.1925 ± 0.0077 | 0.1185 ± 0.0064 | 0.1955 | 0.1178 |
| | `Vector`, centres | 50 | 17920 | 0 | 0.2178 ± 0.0091 | 0.1364 ± 0.0065 | 0.2212 | 0.1386 |
| | `Overlap`, centres | 50 | 17973 | 0 | 0.2311 ± 0.0086 | 0.1399 ± 0.0070 | 0.2333 | 0.1420 |
| 3 | `Crude`, span | 50 | 18595 | 163047 | 0.0531 ± 0.0035 | 0.0808 ± 0.0113 | 0.0552 | 0.0858 |
| | `Vector`, centres | 50 | 18640 | 0 | 0.1144 ± 0.0122 | 0.2803 ± 0.0354 | 0.1246 | 0.3155 |
| | `Overlap`, centres | 50 | 18695 | 0 | 0.1152 ± 0.0127 | 0.2865 ± 0.0372 | 0.1244 | 0.3186 |

The last two columns are the rows with `--flip refuse`, run again: they give the
table above to every digit it has.

| Model | beside | population | margin | errors combined | margin over it | paired error |
|---|---|---|---|---|---|---|
| 0 | `Vector` | S1 | 0.0253 | 0.0119 | 2.13 | 0.0082 |
| | | lower | 0.0179 | 0.0091 | **1.96** | 0.0070 |
| | `Overlap` | S1 | 0.0386 | 0.0115 | 3.4 | 0.0092 |
| | | lower | 0.0214 | 0.0094 | 2.3 | 0.0073 |
| 3 | `Vector` | S1 | 0.0614 | 0.0127 | 4.8 | 0.0110 |
| | | lower | 0.1995 | 0.0372 | 5.4 | 0.0285 |
| | `Overlap` | S1 | 0.0621 | 0.0132 | 4.7 | 0.0118 |
| | | lower | 0.2057 | 0.0388 | 5.3 | 0.0307 |

- **Model 0 is still undecided.** Its S1 margin over `Vector`, 1.99 standard errors
  without the lost samples, is 2.13 with them; its lower state's, 2.02, is 1.96. The
  criterion asks for more than 2 in both. Over `Overlap` it sides with `Crude`. By the
  paired error, which is not the criterion, all four margins are 2.6 to 4.2 of it.
  The margins sit at the bar and the ten samples more did not move them off it.
- **Model 3 sides with `Crude` over both, by 4.7 to 5.4,** where it was 4.2 to 5.4.
- **`Refuse` stays the advice for samples, by one comparison of twelve.** `Crude`'s
  lower state on model 0 is 0.1185 with the lost samples and 0.1178 without, a tenth
  of its standard error; the other eleven errors are smaller with them. The rule was
  "none larger", so it is not met; nothing here says that following does harm.
- **No mode follows the return, followed flips or not.** At 77 fs model 0's S1 is
  0.635 ± 0.023, 0.613 ± 0.021 and 0.619 ± 0.019 in the three modes, where the grid's
  is 0.24 from the frozen start and 0.21 from the adiabatic: 17 standard errors and
  more. The lost samples do not hold it either: 0.60 to 0.63 over those alone.
- **What the modes do on the samples a flip takes** (a count over the kept files, by no
  binary here): 12 of model 0's samples are lost in one mode or another, 10 of model
  3's, 4 of each in all three. Over those, `Crude`'s error is again the smallest in
  both populations of both models, by 0.3 to 2.0 combined errors: S1 and lower
  0.200 and 0.136 on model 0 against 0.214 and 0.146 (`Vector`), 0.226 and 0.141
  (`Overlap`); 0.087 and 0.055 on model 3 against 0.104 and 0.156, 0.115 and 0.210.
  So few decide nothing alone.
- **The flag changes the samples a flip took and no other:** the files of the rest are
  equal to the byte, and a lost one's curve is the followed one's up to the refusal,
  but in 4 of the 44 for its last row, past the place of a child it was
  refused before making.
- Not measured: models 1 and 2 followed, which lost 18 and 4 of 150, and more samples
  than 50 on model 0, which is what its margins want.

## Pruning dead TBFs (`bath samples --prune`, #6830)

`Prune::default()` (a population under 1e-3 and no overlap over 1e-3 for 200 a.u.)
against none, on pyrazine's first 30 samples in mode `Crude`, under both refusal
rules (2026-12-24). Everything else is as in "The engine on pyrazine".

```bash
B="cargo run --release --locked --bin bath -- samples --mode crude --samples 30 --prune --threads 2 --keep DIR"
$B --rule span     # 10 min for both rows, other work on the box
$B --rule state    # 4 min
```

| Rule | pruned | finished | evaluations a run | overlaps a run | TBFs removed, all runs | norm removed, largest in a run | S1 | lower adiabatic |
|---|---|---|---|---|---|---|---|---|
| span | no | 30 | 16786 | 137578 | - | - | 0.0430 ± 0.0069 | 0.0505 ± 0.0105 |
| span | yes | 30 | 16787 | 137578 | 2 | 1.7e-4 | 0.0429 ± 0.0069 | 0.0505 ± 0.0105 |
| own state | no | 30 | 17170 | 145570 | - | - | 0.0453 ± 0.0072 | 0.0549 ± 0.0111 |
| own state | yes | 30 | 17170 | 145570 | 0 | 0 | 0.0453 ± 0.0072 | 0.0549 ± 0.0111 |

The populations are the rms from the frozen curve over the 63 times, with the
jackknife's standard error. The mean curves move by less than 5e-5 (rms).

- **It saves nothing here.** The two TBFs go in two samples, each at the cap of 20,
  and a child takes each one's place: one and three evaluations more.
- **The overlap is what keeps them.** Over the first 10 samples under `span`, read
  every 20 a.u. (a count made once, by no binary here), 13 % of the TBFs at a point
  hold `|c|²` under 1e-3, 1.1 % overlap no other above 1e-3, and 0.25 % are both.
  A bound model keeps its TBFs together; one whose products part is not measured.

The tests are `run::tests`' `a_dead_tbf_is_removed` (an amplitude of 1e-2 in norm 1:
the norm falls by the population within 1e-14 at the first step past the time, in
each mode, and the evaluations are those of the TBFs there),
`a_tbf_that_overlaps_another_is_kept`, `a_dead_tbf_stays_where_a_region_needs_it`
and `a_resumed_run_is_the_uninterrupted_one_across_a_removal`.

## Selection in mode `Crude` (`bath samples --selection`, #6841)

Whether a selection is worth its samples past the passage: pyrazine's first 30
samples over 120 fs in mode `Crude`, the refusal by the span, the cap 20,
everything else as in "The engine on pyrazine". Seven rows, one a command:

```bash
B="cargo run --release --locked --bin bath -- samples --mode crude --rule span --samples 30 --threads 3 --keep DIR"
$B                                             # none
$B --selection energy --epsilon 1e-5           # and 1e-4, 1e-3
$B --selection decoherence --epsilon 1e-5
$B --prune                                     # pruning alone
$B --prune --selection energy --epsilon 1e-5   # pruning with the best selection
```

**Written before a row was run:**

- **A lever pays** if the evaluations it saves outweigh the samples it adds:
  evaluations × the variance ratio under 1, both beside the row with none over the
  samples that finish in both. The variance is the samples' own, summed over the 63
  times, of each population; the product must be under 1 in both. Its jackknife
  standard error is given.
- **A default changes** only if a row pays, by more than that error in both, and its
  error from the grid is not the larger by more than twice the paired standard error.
- **The best selection** is the row whose larger product of the two is the smallest;
  `Decoherence` takes the best `epsilon` of the three. If no row draws, 1e-3, the
  one the mode's tests use.
- **Overlaps** are counted and not in the criterion: an evaluation is the cost on a
  real backend.

**What was measured** (2026-12-24; the first and the sixth are #6830's samples, of
which this binary gave the first six of each again to the bit; about 5 s a sample
on 3 threads, other work on the box). Every row finished its 30 samples; the draws
and the evaluations are a run's mean, the errors the rms from the frozen curve with
the jackknife's standard error:

| Row | draws | samples that drew | children made, all runs | TBFs at the readout | evaluations | overlaps | S1 | lower adiabatic |
|---|---|---|---|---|---|---|---|---|
| none | - | - | 570 | 20 | 16786 | 137578 | 0.0430 ± 0.0069 | 0.0505 ± 0.0105 |
| energy 1e-5 | 0.57 | 11 | 615 | 13-20 | 16256 | 128441 | 0.0451 ± 0.0119 | 0.0531 ± 0.0186 |
| energy 1e-4 | 0.77 | 16 | 628 | 1-20 | 15534 | 120389 | 0.0468 ± 0.0135 | 0.0620 ± 0.0191 |
| energy 1e-3 | 1.27 | 23 | 665 | 1-20 | 12772 | 89975 | 0.0386 ± 0.0132 | 0.0545 ± 0.0226 |
| decoherence 1e-5 | 0.60 | 12 | 609 | 5-20 | 16055 | 127102 | 0.0435 ± 0.0114 | 0.0544 ± 0.0180 |
| pruned | - | - | 572 | 20 | 16787 | 137578 | 0.0429 ± 0.0069 | 0.0505 ± 0.0105 |
| pruned, energy 1e-5 | 0.57 | 11 | 617 | 13-20 | 16257 | 128441 | 0.0451 ± 0.0119 | 0.0531 ± 0.0186 |

Beside the row with none:

| Row | evaluations | S1: variance | product | lower: variance | product |
|---|---|---|---|---|---|
| energy 1e-5 | 0.968 | 1.560 | 1.51 ± 0.46 | 1.819 | 1.76 ± 0.72 |
| energy 1e-4 | 0.925 | 1.783 | 1.65 ± 0.43 | 2.163 | 2.00 ± 0.65 |
| energy 1e-3 | 0.761 | 2.699 | 2.05 ± 0.68 | 3.540 | 2.69 ± 0.95 |
| decoherence 1e-5 | 0.956 | 1.627 | 1.56 ± 0.46 | 1.878 | 1.80 ± 0.70 |
| pruned | 1.000 | 1.000 | 1.0001 ± 0.0001 | 1.000 | 1.0002 ± 0.0002 |
| pruned, energy 1e-5 | 0.968 | 1.560 | 1.51 ± 0.46 | 1.819 | 1.76 ± 0.72 |

- **No row pays, and no default changes.** Every product is over 1 in both
  populations. The selections' are over it by one to two standard errors each: 30
  samples do not fix their size.
- **The smaller `epsilon` is the less bad, down to none.** From 1e-5 to 1e-3 the
  evaluations fall from 0.97 to 0.76 of the row with none, and the variance grows
  from 1.6 to 2.7 times in S1 and 1.8 to 3.5 in the lower state.
- **Time past the passage does not redeem it here.** The packet is through by about
  23 fs and the run goes on for 100 more, but the runs spawn again: the children
  rise from 570 to 665, and 15 of the 23 runs that drew at 1e-3, 8 of the 11 at
  1e-5, are at 20 TBFs again at the readout. The saving is 24 % at most, no more
  than the cone's.
- **The mean is not seen to move:** no error differs from the row with none by more
  than one paired standard error (the largest, +0.0115 ± 0.0156, the lower state at
  1e-4).
- **`Decoherence` is `Energy` in 21 of the 30 samples** at 1e-5, to the bit. Pruning
  removes the same two TBFs with the selection as without.
- Not measured: an `epsilon` over 1e-3, the refusal by the own state, and a system
  that comes apart.

## Does the basis converge to the grid? (`converge`, #6238)

One packet started as a coherent swarm of growing size, one amplitude vector,
spawning on, against the grid (2026-12-24). Fixed before any row was read: seed
6238, `Placement::Lattice` at spacing 1 and `Placement::Wigner` at scale 1, dt =
1, `Propagator::Orthonormal` and the swarm at the cut 1e-6,
`Elements::Centroid`, direction `d`, back-propagated and repeated spawning, 60
TBFs at most, t = 900 on the cuts and 600 on the cone. Mode `Crude` is run under
both refusals of a child: `span`, the default (`Spawning::span`, #6232), and
`state`, the other modes' test against the TBFs of the child's own state.

**`state` was added after the wide cut's `span` rows had been read**, so the
wide cut is no evidence for it; the narrow cut and the cone are, run after it
with nothing else changed.

```bash
C="cargo run --release --locked --bin converge -- --threads 2"
$C --model wide --size 1,3,5,9,15      # 8 min; narrow 4 min
$C --model wide --size 33              # 19 min; narrow 7 min
$C --model cone1 --size 1,3,5 --mode crude --placement lattice   # 11 min
$C --model cone1 --size 1,3,5 --mode crude --placement wigner    # 16 min
$C --check --model wide --size 1,3,5   # 1 and 4 threads, to the bit
```

The cone's other rows are the same with `cone0`, `cone3` and the other modes and
sizes, a command each: a swarm near the cap takes up to half an hour a row.

**Left out, for time:** Wigner sets of 33 everywhere; on the cone 2 Wigner sets
a size for the cuts' 10, no lattice of 33, no Wigner 15 but `Vector`'s and
`Overlap`'s at offset 0, no Wigner 9 at one and three widths, and at three
widths `Crude`'s lattices from 5 on, its Wigner 5 and `Vector`'s lattice of 15,
where one command passed 30 minutes. These cuts were made for the rows' cost,
some after the first cone rows had been read; at three widths they fall on
`Crude` more than on the others.

**The start is not what separates the modes.** A swarm in modes `Vector` and
`Overlap` stands for the packet on the adiabatic state, in `Crude` on states
frozen at the TBFs' centres, so each row is held to the grid run from its own
start. The two starts' lower populations are both 0.5149 and both 0.9738 on the
cuts (2e-5 apart), and adiabatic 0.5812, 0.4234, 0.0344 against frozen 0.5869,
0.4271, 0.0395 on the cone at offsets 0, one and three widths.

Lower population less the grid's, lattice. (cap): the run was refused a child at
60 TBFs, so its row says nothing about convergence in the initial TBFs.

| model | initial TBFs | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|
| wide | 1 | −0.0891 | −0.0894 | +0.0948 | +0.0948 |
| wide | 3 | −0.1917 | −0.2000 | −0.1338 | +0.0109 |
| wide | 5 | −0.1226 | −0.1657 | −0.0694 | −0.0026 |
| wide | 9 | −0.0362 | −0.2638 | −0.3833 | −0.0142 |
| wide | 15 | −0.1156 | −0.2794 | −0.3771 | +0.0052 |
| wide | 33 | −0.0537 | −0.0851 | −0.5091 | −0.1356 |
| narrow | 1 | −0.0093 | −0.0093 | +0.0106 | +0.0106 |
| narrow | 3 | −0.4643 | −0.5103 | −0.3446 | −0.4878 |
| narrow | 5 | refused | −0.3212 | −0.2674 | −0.0310 |
| narrow | 9 | refused | −0.6646 | −0.7842 | +0.0001 |
| narrow | 15 | refused | −0.6718 | −0.8297 | −0.1077 |
| narrow | 33 | refused | −0.7091 | −0.9631 | −0.6239 |
| cone, 0 | 1 | refused | refused | refused | refused |
| cone, 0 | 3 | refused | refused | refused | refused |
| cone, 0 | 5 | refused | refused | refused | refused |
| cone, 0 | 9 | refused | refused | refused | refused |
| cone, 0 | 15 | refused | refused | refused | refused |
| cone, 1 | 1 | −0.2092 | −0.2090 | +0.0709 | +0.0573 |
| cone, 1 | 3 | −0.2060 (cap) | −0.2293 (cap) | +0.0335 | +0.0314 (cap) |
| cone, 1 | 5 | −0.2190 (cap) | −0.2412 (cap) | −0.0373 (cap) | −0.0028 (cap) |
| cone, 1 | 9 | refused | −0.3210 (cap) | −0.0933 (cap) | −0.0723 (cap) |
| cone, 1 | 15 | refused | −0.2801 (cap) | −0.2962 (cap) | −0.2482 (cap) |
| cone, 3 | 1 | −0.0344 | −0.0344 | −0.0357 | −0.0353 |
| cone, 3 | 3 | −0.0343 (cap) | −0.0343 (cap) | −0.0259 (cap) | −0.0174 (cap) |
| cone, 3 | 5 | −0.0341 (cap) | −0.0342 (cap) | not run | not run |
| cone, 3 | 9 | +0.0152 (cap) | +0.0169 (cap) | not run | not run |
| cone, 3 | 15 | not run | +0.0146 (cap) | not run | not run |

The same over Wigner sets: the mean of the sets that ran and its standard error
(over 2 sets on the cone, so hardly an error bar there).

| model | initial TBFs | sets | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|---|
| wide | 1 | 10 | −0.088 ± 0.003 | −0.088 ± 0.003 | +0.094 ± 0.003 | +0.094 ± 0.003 |
| wide | 3 | 10 | −0.229 ± 0.037 | −0.243 ± 0.036 | −0.106 ± 0.060 | −0.045 ± 0.028 |
| wide | 5 | 10 | −0.090 ± 0.053 | −0.209 ± 0.054 | −0.255 ± 0.041 | −0.029 ± 0.017 |
| wide | 9 | 10 | −0.279 ± 0.044 | −0.302 ± 0.020 | −0.341 ± 0.017 | −0.094 ± 0.028 |
| wide | 15 | 10 | −0.277 ± 0.029 | −0.268 ± 0.038 | −0.409 ± 0.015 | −0.241 ± 0.045 |
| narrow | 1 | 10 | −0.009 ± 0.000 | −0.009 ± 0.000 | +0.011 ± 0.000 | +0.011 ± 0.000 |
| narrow | 3 | 10 | −0.707 ± 0.090 (1 refused) | −0.630 ± 0.081 | −0.582 ± 0.076 | −0.140 ± 0.039 |
| narrow | 5 | 10 | −0.587 ± 0.065 (3 refused) | −0.612 ± 0.073 | −0.606 ± 0.070 | −0.109 ± 0.027 |
| narrow | 9 | 10 | all refused | −0.745 ± 0.040 | −0.849 ± 0.025 | −0.689 ± 0.072 |
| narrow | 15 | 10 | −0.742 (9 refused) | −0.734 ± 0.022 | −0.928 ± 0.014 | −0.750 ± 0.039 |
| cone, 0 | 1 | 2 | +0.326 ± 0.024 | +0.324 ± 0.024 | +0.161 ± 0.008 | +0.120 ± 0.010 |
| cone, 0 | 3 | 2 | −0.399 (1 refused) | −0.024 ± 0.336 | −0.011 ± 0.046 | +0.106 ± 0.054 |
| cone, 0 | 5 | 2 | all refused | −0.005 ± 0.035 (1 cap) | −0.013 ± 0.092 | +0.022 ± 0.038 (1 cap) |
| cone, 0 | 9 | 2 | all refused | −0.283 ± 0.041 (2 cap) | −0.165 ± 0.001 (2 cap) | −0.076 ± 0.051 (2 cap) |
| cone, 0 | 15 | 2 | all refused | −0.372 ± 0.011 (2 cap) | not run | not run |
| cone, 1 | 1 | 2 | −0.125 ± 0.121 | −0.125 ± 0.120 | +0.061 ± 0.031 | +0.048 ± 0.016 |
| cone, 1 | 3 | 2 | −0.330 (1 refused, 1 cap) | −0.085 ± 0.239 (1 cap) | +0.091 ± 0.010 | +0.078 ± 0.008 (1 cap) |
| cone, 1 | 5 | 2 | −0.209 (1 refused, 1 cap) | −0.106 ± 0.128 (2 cap) | +0.043 ± 0.046 (1 cap) | +0.015 ± 0.026 (2 cap) |
| cone, 3 | 1 | 2 | −0.044 ± 0.022 | −0.044 ± 0.022 | −0.039 ± 0.013 | −0.038 ± 0.012 |
| cone, 3 | 3 | 2 | −0.031 ± 0.003 (1 cap) | −0.031 ± 0.004 (1 cap) | +0.000 ± 0.001 (1 cap) | +0.010 ± 0.001 (1 cap) |
| cone, 3 | 5 | 2 | −0.023 ± 0.008 (2 cap) | −0.025 ± 0.006 (2 cap) | not run | not run |

**The price of either rule in mode `Crude`**, `span` / `state`. Lattice:

| model | initial TBFs | TBFs | fidelity | least eigenvalue of `S` | projected out | norm off |
|---|---|---|---|---|---|---|
| wide | 1 | 2 / 2 | 0.900 / 0.900 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| wide | 3 | 5 / 6 | 0.711 / 0.987 | 2e−1 / 2e−1 | 0 / 0 | 5e−12 / 6e−12 |
| wide | 5 | 8 / 9 | 0.651 / 0.906 | 3e−2 / 3e−2 | 0 / 0 | 9e−12 / 1e−11 |
| wide | 9 | 12 / 15 | 0.399 / 0.969 | 4e−4 / 4e−4 | 0 / 0 | 1e−11 / 2e−11 |
| wide | 15 | 19 / 25 | 0.415 / 0.975 | 8e−5 / 5e−5 | 0 / 0 | 3e−11 / 4e−11 |
| wide | 33 | 37 / 53 | 0.238 / 0.031 | 4e−6 / 7e−8 | 0 / 2e−2 | 7e−11 / 9e−11 |
| narrow | 1 | 2 / 2 | 0.970 / 0.970 | 1e0 / 1e0 | 0 / 0 | 1e−13 / 1e−13 |
| narrow | 3 | 5 / 5 | 0.474 / 0.479 | 2e−1 / 2e−1 | 0 / 0 | 4e−12 / 4e−12 |
| narrow | 5 | 8 / 9 | 0.591 / 0.906 | 2e−2 / 2e−2 | 0 / 0 | 9e−12 / 1e−11 |
| narrow | 9 | 11 / 15 | 0.067 / 0.997 | 3e−4 / 3e−4 | 0 / 0 | 1e−11 / 2e−11 |
| narrow | 15 | 19 / 26 | 0.045 / 0.897 | 9e−6 / 9e−6 | 0 / 0 | 3e−11 / 4e−11 |
| narrow | 33 | 36 / 53 | 0.002 / 0.076 | 2e−7 / 7e−8 | 2e−2 / 7e−2 | 6e−11 / 7e−11 |
| cone, 1 | 1 | 24 / 26 | 0.624 / 0.650 | 1e−1 / 4e−2 | 0 / 0 | 9e−12 / 1e−11 |
| cone, 1 | 3 | 59 / 60 (cap) | 0.647 / 0.679 | 8e−2 / 2e−2 | 0 / 0 | 3e−11 / 4e−11 |
| cone, 1 | 5 | 60 (cap) / 60 (cap) | 0.569 / 0.630 | 3e−2 / 3e−2 | 0 / 0 | 4e−11 / 4e−11 |
| cone, 1 | 9 | 60 (cap) / 60 (cap) | 0.707 / 0.752 | 2e−2 / 3e−3 | 0 / 0 | 4e−11 / 6e−11 |
| cone, 1 | 15 | 60 (cap) / 60 (cap) | 0.451 / 0.527 | 3e−3 / 1e−3 | 0 / 0 | 6e−11 / 7e−11 |
| cone, 3 | 1 | 31 / 42 | 0.752 / 0.753 | 9e−2 / 3e−2 | 0 / 0 | 1e−11 / 1e−11 |
| cone, 3 | 3 | 60 (cap) / 60 (cap) | 0.771 / 0.763 | 8e−2 / 2e−2 | 0 / 0 | 4e−11 / 4e−11 |

Wigner sets, the mean fidelity and the worst of each other column:

| model | initial TBFs | mean fidelity | least eigenvalue | projected, largest | norm off, largest |
|---|---|---|---|---|---|
| wide | 1 | 0.900 / 0.900 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| wide | 3 | 0.661 / 0.757 | 6e−4 / 6e−4 | 0 / 0 | 4e−12 / 4e−12 |
| wide | 5 | 0.540 / 0.867 | 1e−7 / 1e−7 | 7e−2 / 3e−2 | 9e−12 / 9e−12 |
| wide | 9 | 0.554 / 0.839 | 1e−8 / 1e−8 | 2e−1 / 3e−2 | 5e−11 / 2e−11 |
| wide | 15 | 0.498 / 0.393 | 4e−12 / 6e−13 | 2e−1 / 1e−1 | 4e−11 / 4e−11 |
| narrow | 1 | 0.970 / 0.970 | 1e0 / 1e0 | 0 / 0 | 2e−13 / 2e−13 |
| narrow | 3 | 0.330 / 0.726 | 6e−4 / 6e−4 | 0 / 0 | 4e−12 / 4e−12 |
| narrow | 5 | 0.283 / 0.797 | 6e−8 / 6e−8 | 1e−1 / 8e−2 | 1e−11 / 1e−11 |
| narrow | 9 | 0.072 / 0.197 | 8e−10 / 8e−10 | 5e−1 / 5e−1 | 1e−10 / 3e−11 |
| narrow | 15 | 0.023 / 0.054 | 3e−13 / 3e−13 | 5e−1 / 2e−1 | 3e−11 / 4e−11 |
| cone, 0 | 1 | 0.515 / 0.541 | 1e−1 / 4e−2 | 0 / 0 | 3e−12 / 4e−12 |
| cone, 0 | 3 | 0.376 / 0.521 | 1e−1 / 3e−2 | 0 / 0 | 1e−11 / 2e−11 |
| cone, 0 | 5 | 0.544 / 0.630 | 5e−2 / 2e−2 | 0 / 0 | 3e−11 / 4e−11 |
| cone, 0 | 9 | 0.599 / 0.690 | 5e−3 / 5e−3 | 0 / 0 | 4e−11 / 5e−11 |
| cone, 1 | 1 | 0.639 / 0.646 | 1e−1 / 4e−2 | 0 / 0 | 5e−12 / 6e−12 |
| cone, 1 | 3 | 0.652 / 0.675 | 1e−1 / 3e−2 | 0 / 0 | 2e−11 / 3e−11 |
| cone, 1 | 5 | 0.642 / 0.664 | 5e−2 / 7e−3 | 0 / 0 | 4e−11 / 4e−11 |
| cone, 3 | 1 | 0.755 / 0.758 | 9e−2 / 2e−2 | 0 / 0 | 6e−12 / 8e−12 |
| cone, 3 | 3 | 0.808 / 0.813 | 8e−2 / 3e−2 | 0 / 0 | 3e−11 / 3e−11 |

The fidelity is the run's wavefunction with the grid's from the same start. The
norm off is what the whole `S`'s norm moved beyond what the record says was
projected out.

**What it shows.**

- **No mode converges to the grid as TBFs are added**, at this cut of `S` (at 1e-3
  `Crude` under `state` does on the cuts' lattices: "Where a refusal looks, and why
  33 fails"). On the cuts, where no row
  reaches the cap, the error does not settle with the size in any mode, it is
  largest at 33 lattice TBFs in `Crude` under both rules, and every mode is
  further off at 15 Wigner TBFs than at 1.
- **`Crude` under `state` comes nearest, and does not hold.** Its lattices of 3
  to 15 are within 0.015 of the grid's 0.5149 on the wide cut; on the narrow one
  that of 9 is within 1e-4 but those of 3 and 15 are 0.49 and 0.11 off. At 33 it
  is 0.14 and 0.62 off, and drawn sets of 9 and 15 are off by 0.09 and 0.24
  (wide), 0.69 and 0.75 (narrow).
- **`Crude` under `span`, the default, gets worse with size:** 0.38 and 0.83
  below the grid at 15, 0.51 and 0.96 at 33. It starves the lower state.
- **The rows that did not choose the rule mostly side with `state`.** On the
  narrow cut it is the nearer at 5, 9, 15 and 33 lattice TBFs and in the mean of
  every Wigner size from 3, and at one width at every size. It is the further
  off at the narrow lattice of 3 (0.49 against 0.34), and on the cone in the
  mean of Wigner sets of 3 and 5 at offset 0 (0.106 and 0.022 against 0.011 and
  0.013, two sets each) and of 3 at three widths (0.010 against 0.000).
- **Its price:** more TBFs and overlaps, and a basis nearer to dependent only
  where it is large: at 33 the least eigenvalue of `S` is 7e-8 on both cuts
  against 4e-6 and 2e-7, and 2e-2 and 7e-2 of the norm is projected out against
  0 and 2e-2. Drawn sets start near-dependent, and there either rule loses norm,
  up to 0.5.
- **`Vector` and `Overlap`** never come within 0.03 of the grid on the wide cut
  and only at one TBF on the narrow one. `Vector` cannot run the narrow lattices
  from 5 on: a pair's state at its centroid has no decided sign. At one width
  both are 0.2 or more low at every lattice size.
- **The cone does not test convergence.** Most rows from 3 initial TBFs on at
  one and three widths, and all from 9 on at offset 0, reach the cap.
- **Offset 0, lattice: every mode refuses at every size.** The lattice's centre
  TBF runs through the intersection itself, where its state exchanges whole in
  one step (`root flip`); #6243 found the same in pyrazine. The drawn sets run.
  Followed, they run too: the next section.

**Why `span` starves the lower state.** It tests the child at one instant. By
the spike neighbouring TBFs' frozen upper states turn into one another, so
together they span the lower one there; but a child on the lower surface leaves
that span as it moves, and refused, it leaves nothing on the lower surface once
the TBFs part.

**What a single spawned TBF leaves out.** From one TBF the cuts give one parent
and one child. In mode `Crude` that is a fidelity of 0.90 on the wide cut and
0.97 on the narrow, 0.09 and 0.01 too much below: transfer is made at one place
and one time where the packet's happens over its width. On the cone one TBF
makes 24 to 42 and still has a fidelity of 0.62 to 0.75 (one and three widths);
at three widths it gives almost none of the grid's 0.034 to 0.040, which
presumably crosses in the part of the packet that passes nearer the intersection
than its centre.

**The node.** At offset 0 the grid's density behind the intersection vanishes on
y = 0 on the *upper* state, by symmetry; the lower one peaks there. The upper
density on that line over its largest at any y; the node `appears` below 0.1. A
drawn set is not symmetric, so its own exact value is not 0.

| model | initial TBFs | placement | exact | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|---|---|---|
| cone, 0 | 1 | Wigner 0 | 0.093 | 0.936 | 0.940 | 0.040 | 0.039 |
| cone, 0 | 3 | Wigner 0 | 0.043/0.044 | – | 0.363 | 0.809 | 0.075 |
| cone, 0 | 5 | Wigner 0 | 0.027/0.029 | – | 0.931 | 0.595 | 0.218 |
| cone, 0 | 9 | Wigner 0 | 0.003/0.006 | – | 1.000 | 0.165 | 0.098 |
| cone, 0 | 15 | Wigner 0 | 0.000 | – | 1.000 | – | – |
| cone, 0 | 1 | Wigner 1 | 0.022/0.023 | 0.958 | 0.963 | 0.086 | 0.049 |
| cone, 0 | 3 | Wigner 1 | 0.011/0.014 | 1.000 | 1.000 | 0.909 | 0.804 |
| cone, 0 | 5 | Wigner 1 | 0.005/0.008 | – | 0.349 | 0.385 | 0.301 |
| cone, 0 | 9 | Wigner 1 | 0.002/0.008 | – | 0.867 | 0.137 | 0.205 |
| cone, 0 | 15 | Wigner 1 | 0.000 | – | 0.694 | – | – |
| cone, 1 | 1 | lattice | 0.031/0.034 | 0.558 | 0.564 | 0.387 | 0.288 |
| cone, 1 | 3 | lattice | 0.031/0.034 | 0.599 | 0.602 | 0.182 | 0.166 |
| cone, 1 | 5 | lattice | 0.031/0.034 | 0.882 | 0.930 | 0.448 | 0.362 |
| cone, 1 | 9 | lattice | 0.031/0.034 | – | 0.948 | 0.194 | 0.058 |
| cone, 1 | 15 | lattice | 0.031/0.034 | – | 0.420 | 0.226 | 0.221 |

At offset 0 it does not appear in any row of `Vector` or `Overlap` (0.35 to
1.0). In mode `Crude` it does from one TBF (0.04 to 0.09) and is lost again at 3
and 5 but for one set under `state`; at 9 one of the two sets has it under
`state` (0.098), none under `span`. At one width the grid has it (0.03) and of
the rows here only `state` at 9 (0.058). At three widths the packet passes clear
of the line and the ratio tests nothing.

**The norm.** All `Crude` rows that ran but one keep it to 1e-10. **The one
misses the bar:** narrow, Wigner set 2 of 9 TBFs, `span`, at 1.1e-10. It looks
like rounding in reading `c†Sc`: that run's `|c|²` reaches 2.5e5 (a basis at a
least eigenvalue of 5e-8), so ten TBFs' sum carries up to about `n u |c|²` =
3e-10. It does not grow with the 900 steps: sampled every 50, the norm is off by
7e-13 at t = 650, 9e-11 at 700, 5e-12 at 850. `converge` prints FAIL and exits
with a failure for it.

**Half the step** (`--dt 0.5`, the cuts' `Crude` lattices to 15) moves every row
by less than 0.007 but one: the narrow cut's 15 under `state`, −0.108 to −0.011.
That row's error at dt = 1 is mostly the step's.

**Against the draft's trial** (wide cut; 1, 3, 5, 9, 15 TBFs; its placement and
rule are not recorded): it had `Crude` at 0.610, 0.492, 0.535, 0.513, 0.518;
here the lattice gives 0.610, 0.381, 0.446, 0.132, 0.138 under `span` and 0.610,
0.526, 0.512, 0.501, 0.520 under `state`. It had `Vector` at 0.426, 0.232,
0.044, 0.253 and a refusal; here 0.426, 0.323, 0.392, 0.479, 0.399 and none.

Evaluations and overlaps, lattice of 5 initial TBFs:

| model | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|
| wide | 36817 | 23342 | 8340 + 19509 | 10684 + 26133 |
| narrow | refused | 20730 | 7055 + 18454 | 8518 + 24212 |
| cone, 1 (cap) | 539747 | 280216 | 26996 + 451390 | 28696 + 511051 |

## A state that exchanges whole (`converge --flip`, #6833)

**The lattices the cone refused at offset 0**, whose TBFs on the symmetry plane run
through the intersection itself, with `Flip::Follow` (2026-12-24). All else is as in
the section above: dt = 1, t = 600, the cut 1e-6, 60 TBFs at most. Without `--flip`
every row is refused, a root flip, as there.

```bash
cargo run --release --locked --bin converge -- --flip --model cone0 --placement lattice --size 9 --mode crude
```

Lower population, and less the grid's from the same start: 0.5812 from the adiabatic
state (`Vector`, `Overlap`), 0.5869 from the frozen one (`Crude`).

| initial TBFs | `Vector` | `Overlap` | `Crude` (span) | `Crude` (state) |
|---|---|---|---|---|
| 1 | 1.0000, +0.4188 | 1.0000, +0.4188 | 1.0000, +0.4131 | 1.0000, +0.4131 |
| 3 | 1.0000, +0.4188 | 1.0000, +0.4188 | 1.0000, +0.4131 | 1.0000, +0.4131 |
| 5 | 1.0000, +0.4188 | 1.0000, +0.4188 | 1.0000, +0.4131 | 1.0000, +0.4131 |
| 9 | refused | 0.6211, +0.0399 (cap) | 0.6846, +0.0978 | 0.6312, +0.0443 (cap) |
| 15 | refused | 0.3269, −0.2542 (cap) | 0.5747, −0.0121 (cap) | 0.6261, +0.0392 (cap) |

| initial TBFs | mode | TBFs | evaluations + overlaps | fidelity | norm off | upper on y = 0 |
|---|---|---|---|---|---|---|
| 1 | `Crude`, both | 1 | 602 + 0 | 0.422 | 1e−13 | 0.000 |
| 3 | `Crude`, both | 3 | 1806 + 1803 | 0.426 | 3e−12 | 0.000 |
| 5 | `Crude`, both | 5 | 3010 + 6010 | 0.427 | 4e−12 | 0.000 |
| 5 | `Overlap` | 5 | 7972 + 0 | – | 2e−12 | none above |
| 5 | `Vector` | 5 | 9020 + 0 | – | 2e−12 | none above |
| 9 | `Overlap` | 60 (cap) | 301163 + 0 | – | 2e−11 | 0.815 |
| 9 | `Crude` (span) | 59 | 24570 + 306381 | 0.688 | 4e−11 | 0.001 |
| 9 | `Crude` (state) | 60 (cap) | 29212 + 546280 | 0.763 | 5e−11 | 0.000 |
| 15 | `Overlap` | 60 (cap) | 569359 + 0 | – | 3e−11 | 0.163 |
| 15 | `Crude` (span) | 60 (cap) | 39915 + 828519 | 0.619 | 7e−11 | 0.000 |
| 15 | `Crude` (state) | 60 (cap) | 44054 + 994617 | 0.722 | 7e−11 | 0.000 |

- **A lattice on the plane puts everything below.** Of 1, 3 and 5 every TBF is on
  y = 0 with no momentum across it; none is coupled along its path, none spawns, and
  each goes over whole.
- **From 9, the first with TBFs off the plane, the split appears**, but it has not
  settled: from 9 to 15 `Overlap` goes from 0.04 too much below to 0.25 too little,
  and `Crude` (span) comes to 0.01 while its fidelity falls from 0.69 to 0.62, so
  that agreement is not convergence. Five of the six rows reached the cap. In
  `Crude` the node on y = 0 appears; in `Overlap` it does not.
- **`Vector` at 9 and 15 is still refused**, no longer for a TBF but at a pair's
  centroid, at t = 243 and 229, where a state overlaps its reference by 0.37 and
  0.40, under `CENTROID_SIGN`.

**One TBF against the grid,**
`run::tests::a_followed_flip_keeps_the_energy_and_the_grids_population`: the wide cut
with its coupling at 0, dt = 2 to t = 900. In every mode the label changes once, the
classical energy moves by 1.7e-14 against a bar of 1.7e-8 (velocity Verlet is exact
on a straight surface), and the lower population is 1 as the grid's is, whose upper
one, the packet's tail still on the near side of x = 0, is 4.8e-20.

## Where a refusal looks, and why 33 fails (`converge --tested`, `--track`, #6843)

**Fixed before any row was run** (2026-12-24). The cuts, lattices of 1, 3, 5, 9,
15 and 33 initial TBFs, mode `Crude`, everything but what a row names as in "Does
the basis converge to the grid?": dt = 1, t = 900, the cut 1e-6, 60 TBFs at most.
A departure is the engine's lower population less the grid's from the same start
at the same step.

- **A test is better** than the spawn's, under one refusal rule, if it lowers the
  largest departure over the six lattices on both cuts. A refused row has no
  departure, and a test with one that the spawn's test runs is not better. A row
  over the norm's bar is printed as FAIL and counts.
- **The failure at 33** (own state, tested at the spawn), cut by cut, is the
  step's if dt/4 brings the departure within 0.03; the outer TBFs' if dropping
  them at the start does; the projection's otherwise. If both do, both are named.
- **The outer TBFs** are the members that hold less than 1e-3 of the packet each,
  `|⟨χ_i|ψ_0⟩|² < 1e-3`. Their amplitudes cannot say: the packet is itself a
  member, and starts with all of it but for what the cut spreads. On this lattice they are the 12 farthest.

```bash
C="cargo run --release --locked --bin converge -- --threads 3 --mode crude --placement lattice"
$C --model wide --size 33 --rule state --tested entry            # a row: 5 min; narrow 3; sizes to 15 under 25 s
$C --model wide --size 33 --rule state --tested spawn --track 50 # by time; --dt 0.5 9 min, --dt 0.25 23 min
$C --model wide --size 33 --rule state --tested spawn --track 50 --drop 1e-3   # 1 min
$C --model wide --size 33 --rule state --tested spawn --track 50 --cut 1e-3    # 5 min
```

The times are with other builds on the 4 cores. A row is one thread's work.

**Where a refusal looks.** Departure from the grid, then the children made. The
spawn's rows at 15 and 33 under `span` are the earlier section's.

| model | initial TBFs | span: spawn | entry | path | state: spawn | entry | path |
|---|---|---|---|---|---|---|---|
| wide | 1 | +0.0948, 1 | +0.0948, 1 | as spawn | +0.0948, 1 | +0.0948, 1 | as spawn |
| wide | 3 | −0.1338, 2 | +0.0109, 3 | as spawn | +0.0109, 3 | +0.0109, 3 | as spawn |
| wide | 5 | −0.0694, 3 | −0.0026, 4 | as spawn | −0.0026, 4 | −0.0026, 4 | as spawn |
| wide | 9 | −0.3833, 3 | −0.1814, 4 | as spawn | −0.0142, 6 | −0.0142, 6 | as spawn |
| wide | 15 | −0.3771, 4 | −0.2421, 6 | as spawn | +0.0052, 10 | +0.0052, 10 | as spawn |
| wide | 33 | −0.5091, 4 | −0.4850, 7 | −0.5067, 4 | −0.1356, 20 | −0.1210, 18 | as spawn |
| narrow | 1 | +0.0106, 1 | +0.0106, 1 | as spawn | +0.0106, 1 | +0.0106, 1 | as spawn |
| narrow | 3 | −0.3446, 2 | +0.0059, 3 | as spawn | −0.4878, 2 | +0.0059, 3 | as spawn |
| narrow | 5 | −0.2674, 3 | −0.0310, 4 | as spawn | −0.0310, 4 | −0.0310, 4 | as spawn |
| narrow | 9 | −0.7842, 2 | −0.2685, 4 | as spawn | +0.0001, 6 | −0.0201, 7 | as spawn |
| narrow | 15 | −0.8297, 4 | −0.6767, 6 | as spawn | −0.1077, 11 | −0.1589, 11 | as spawn |
| narrow | 33 | −0.9631, 3 | −0.9692, 5 | as spawn | −0.6239, 20 | −0.7082, 21 | as spawn |
| wide | largest | 0.5091 | 0.4850 | 0.5067 | 0.1356 | 0.1210 | 0.1356 |
| narrow | largest | 0.9631 | 0.9692 | 0.9631 | 0.6239 | 0.7082 | 0.6239 |

No row was refused and every one kept the norm's bar. First children refused, over
the rows of one test: with n initial TBFs `Spawn` refuses about n at the spawn (1,
3, 5, 9, 15 or 16, 30), `Entry` as many at the entry, `Path` the spawn's own and in
all 24 rows one more, on the path (wide, 33, `span`).

- **By the criterion no test is better**, under either rule: `Entry` lowers the
  wide cut's largest departure and raises the narrow's, and `Path` moves one row.
- **`Path` is the spawn's test here:** a child the spawn admits is met by nothing on
  the way back.
- **`Entry` admits one to three children more under `span`**, and to 15 is the nearer on
  both cuts from 3 on: the spike is where neighbours' upper states span the lower
  one, and the region's start is not. It does not mend the rule: from 9 on it is
  still 0.18 or more low. Under `state` it mends the narrow lattice of 3 and is
  further off on that cut from 9 on.
- **It costs** the back-propagation of each child it refuses: 35375 evaluations for
  29336 at the wide lattice of 15 under `state`, for the same children; with the
  further children under `span` up to 1.5 times.

**The step's share** (`state`, tested at the spawn): departure, fidelity, norm off.

| model | initial TBFs | dt = 1 | 1/2 | 1/4 |
|---|---|---|---|---|
| wide | 15 | +0.0052, 0.975, 4e−11 | +0.0025, 0.996, 8e−11 | +0.0006, 0.999, 1.5e−10 FAIL |
| narrow | 15 | −0.1077, 0.897, 4e−11 | −0.0114, 0.993, 8e−11 | −0.0044, 0.999, 1.5e−10 FAIL |
| wide | 33 | −0.1356, 0.031, 9e−11 | −0.1570, 0.109, 1.9e−10 FAIL | −0.1216, 0.084, 3.4e−10 FAIL |
| narrow | 33 | −0.6239, 0.077, 7e−11 | −0.7554, 0.009, 1.5e−10 FAIL | −0.7209, 0.125, 3.6e−10 FAIL |

FAIL is the norm's bar, 1e-10: what is off doubles as the steps do. **At 15 the
error is the step's; at 33 it is not.**

**33 by time,** dt = 1. `lower` is read off the wavefunction, then the grid's; the
engine's share of near-cancelling TBFs says nothing on the way (28 on the narrow cut
at t = 450). `least` is the least eigenvalue of `S` above the cut, `outer` the
Mulliken share of the 12 outer TBFs.

| t | wide: lower, grid | fidelity | projected | least | outer | narrow: lower, grid | fidelity | projected | least | outer |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0000, 0.0000 | 1.0000 | 0 | 3.9e−6 | −8.6e−5 | 0.0000, 0.0000 | 1.0000 | 0 | 1.6e−6 | −7.9e−5 |
| 50 | 0.0139, 0.0001 | 0.9790 | 0 | 1.6e−6 | −9.4e−3 | 0.0000, 0.0000 | 1.0000 | 2.5e−8 | 1.9e−6 | +6.3e−4 |
| 100 | 0.0117, 0.0001 | 0.9779 | 0 | 1.2e−6 | +1.5e−2 | 0.0007, 0.0000 | 0.9989 | 9.1e−8 | 1.8e−6 | −1.9e−3 |
| 150 | 0.0226, 0.0007 | 0.9666 | 2.1e−4 | 2.5e−6 | −6.4e−3 | 0.0033, 0.0003 | 0.9938 | 9.1e−8 | 4.0e−6 | +2.7e−2 |
| 200 | 0.0593, 0.0043 | 0.9021 | 2.1e−4 | 3.8e−6 | −4.9e−4 | 0.0101, 0.0039 | 0.9847 | 3.7e−3 | 1.1e−6 | −2.8e−3 |
| 250 | 0.2647, 0.0221 | 0.5679 | 5.4e−4 | 2.0e−6 | +5.2e−1 | 0.1119, 0.0294 | 0.8399 | 3.7e−3 | 1.3e−6 | −2.0e−1 |
| 300 | 0.3856, 0.0818 | 0.2967 | 1.5e−3 | 6.1e−6 | +4.4e−1 | 0.2018, 0.1345 | 0.7891 | 3.7e−3 | 3.7e−6 | −3.5e−1 |
| 350 | 0.4915, 0.2089 | 0.2050 | 6.5e−3 | 4.8e−6 | +2.0e0 | 0.2911, 0.3769 | 0.6611 | 4.1e−3 | 1.5e−6 | −1.1e0 |
| 400 | 0.5044, 0.3709 | 0.0655 | 6.5e−3 | 3.0e−6 | +2.5e0 | 0.6178, 0.6827 | 0.1594 | 2.2e−2 | 1.4e−6 | +1.6e0 |
| 450 | 0.4766, 0.4847 | 0.0455 | 9.2e−3 | 5.1e−6 | +1.4e0 | 0.6094, 0.8883 | 0.1853 | 2.3e−2 | 1.4e−6 | −2.0e0 |
| 500 | 0.5248, 0.5203 | 0.0307 | 9.2e−3 | 1.5e−6 | +1.1e0 | 0.3289, 0.9603 | 0.0671 | 2.5e−2 | 4.4e−6 | +2.6e−1 |
| 550 | 0.4819, 0.5185 | 0.0185 | 9.2e−3 | 2.5e−6 | +2.1e0 | 0.4465, 0.9728 | 0.0857 | 3.3e−2 | 1.1e−6 | −3.3e0 |
| 600 | 0.5071, 0.5151 | 0.0203 | 9.2e−3 | 6.0e−6 | +7.4e−2 | 0.5673, 0.9737 | 0.0705 | 3.9e−2 | 3.9e−6 | −1.6e0 |
| 650 | 0.5294, 0.5149 | 0.0294 | 9.2e−3 | 5.9e−6 | +1.9e−1 | 0.5215, 0.9738 | 0.0684 | 4.1e−2 | 1.9e−6 | −1.0e0 |
| 700 | 0.5236, 0.5149 | 0.0303 | 9.7e−3 | 1.5e−6 | −2.1e−1 | 0.5371, 0.9738 | 0.0735 | 5.2e−2 | 2.8e−6 | −1.7e0 |
| 750 | 0.4972, 0.5149 | 0.0312 | 2.2e−2 | 1.4e−6 | −5.6e−1 | 0.4618, 0.9738 | 0.0744 | 5.2e−2 | 1.3e−6 | +1.7e0 |
| 800 | 0.4758, 0.5149 | 0.0310 | 2.2e−2 | 5.0e−6 | +3.0e−1 | 0.4337, 0.9738 | 0.0761 | 7.5e−2 | 1.8e−6 | −9.3e−2 |
| 850 | 0.4615, 0.5149 | 0.0308 | 2.2e−2 | 4.0e−6 | −1.4e0 | 0.4143, 0.9738 | 0.0762 | 7.5e−2 | 1.2e−6 | −2.7e0 |
| 900 | 0.4565, 0.5149 | 0.0308 | 2.2e−2 | 4.3e−6 | +2.9e−1 | 0.4072, 0.9738 | 0.0765 | 7.5e−2 | 1.0e−6 | +1.6e0 |

**The outer TBFs dropped** leaves 21 of 33, and 34 TBFs at the end: the departure is
−0.2954 on the wide cut and −0.4214 on the narrow (fidelity 0.076 and 0.596), with
no direction under the cut and nothing projected out at any time.

**What fails at 33.**

- **By the criterion it is the projection's, on both cuts:** neither dt/4 nor the
  drop comes within 0.03. That is by elimination, and the rows do not bear the name
  out: the 21 fail with nothing projected out, and at 33 on the wide cut the
  fidelity has fallen to 0.98 by t = 50 and 100, before anything has been.
- **It looks to be the directions kept, not those dropped.** The kept ones reach down
  to 1e-6, and an element's error comes into the amplitudes over the eigenvalue. So the
  cut was raised, **chosen after all the rows above had been
  read**:

| model | initial TBFs | cut 1e-6 | 1e-4 | 1e-3 | projected at 1e-3 |
|---|---|---|---|---|---|
| wide | 3 | +0.0109, 0.987 | – | the same | 0 |
| wide | 5 | −0.0026, 0.906 | – | the same | 0 |
| wide | 9 | −0.0142, 0.969 | the same | −0.0099, 0.968 | 3e−6 |
| wide | 15 | +0.0052, 0.975 | +0.0076, 0.993 | +0.0024, 0.999 | 1.1e−3 |
| wide | 33 | −0.1356, 0.031 | +0.0029, 0.985 | +0.0029, 0.999 | 9e−4 |
| narrow | 3 | −0.4878, 0.479 | – | the same | 0 |
| narrow | 5 | −0.0310, 0.906 | – | the same | 0 |
| narrow | 9 | +0.0001, 0.997 | the same | −0.0003, 0.996 | 1e−8 |
| narrow | 15 | −0.1077, 0.897 | −0.1050, 0.899 | −0.0049, 0.991 | 6.5e−3 |
| narrow | 33 | −0.6239, 0.077 | −0.0943, 0.905 | −0.0069, 0.997 | 8e−4 |

Departure and fidelity, `state`, tested at the spawn, dt = 1; every row kept the
norm's bar.

- **At a cut of 1e-3 the lattices of 9, 15 and 33 are within 0.010 of the grid on
  both cuts**, with fidelities of 0.97 to 0.999, for the same evaluations and up to
  6.5e-3 of the norm. The cut dropped more directions and lost less of the packet:
  at 33, 9e-4 and 8e-4 against 2e-2 and 7e-2 at 1e-6.
- **Not shown:** that 1e-3 serves another model, a drawn set or a Wigner start (the
  cuts are one coordinate, and chose it), that it is the best, or that anything
  settles past 33.

## `span` off and the cut at 1e-3, elsewhere (`converge --cut`, `bath swarms --cut`, #7071)

**Fixed before any row was read** (2026-12-25). Mode `Crude` alone, with
`Spawning::span` off and one cut for the swarm's projection and
`Propagator::Orthonormal`, 1e-3 but where a row names another; everything else as in
"Does the basis converge to the grid?" (the cuts and the cone: dt = 1, t = 900 and
600, seed 6238, Wigner sets at scale 1, 60 TBFs at most) and "The engine on pyrazine"
(dt = 5, 120 fs, seed 6243, sets drawn at half the packet's spread, 60 TBFs at most).

- **The rows:** sizes of 9, 15 and 33. On each cut the ten Wigner sets a size. On the
  cone the lattice at one width and at three, and two Wigner sets a size at one width
  and at offset 0, whose lattice is refused; 9 and 33 first and 15 after, as time
  allows. On pyrazine the drawn sets of 9 and 33 that its table has, and a second draw
  of each. A row that does not finish in 30 minutes gives way to the largest that does.
- **An error.** On the cuts and the cone a set's departure is the engine's lower
  population at the end less the grid's from that set's own start; a size's error is
  the root mean square of its sets' departures, so that two of opposite sign do not
  cancel. The mean and its standard error stand beside it. On pyrazine it is the root
  mean square over the 63 times and the draws, against the frozen curve, in S1 or in
  the lower state, whichever is larger.
- **The settings settle a model** when the error at its largest size is within twice
  that at its smallest and within 0.010, the cuts' own figure. The cone is three
  models, one an offset. A size with a refused run has no error, and a model does not
  settle at it. A run refused a child at the cap of 60 is marked (cap): what it settles
  is that size at that cap.
- **The cut:** 1e-4, 1e-3 and 1e-2 on the narrow cut's sets, the harder of the two. A
  cut is better than another if its error is the smaller at 15 and at 33.

Known before: the first of pyrazine's rows, 9 TBFs, is that of the earlier table at
0.068 and 0.049, since no eigenvalue of its `S` comes under 1.5e-2; and the drawn sets
of 9 and 15 on the cuts at 1e-6. The rows were timed first with their tables thrown
away.

```bash
C="cargo run --release --locked --bin converge -- --mode crude --rule state --threads 1"
$C --cut 1e-3 --model narrow --placement wigner --size 9,15          # 5 min; wide 4
$C --cut 1e-3 --model narrow --placement wigner --size 33 --set 0    # to 9: 1 to 7 min each; wide the same
$C --cut 1e-2 --model narrow --placement wigner --size 9,15          # 1 min; 1e-4, and 33 a set at a time
$C --cut 1e-3 --model cone1 --placement lattice --size 33            # 14 min; cone3 --size 15, 18
$C --cut 1e-3 --model cone0 --placement wigner --size 33 --set 1     # 12 min; cone1 13 and 18; at 9 and 15 1 to 14
B="cargo run --release --locked --bin bath -- swarms --mode crude --rule state --cut 1e-3 --threads 1"
$B --drawn 9 --draw 0      # 5 min; --draw 1, 3
$B --drawn 33 --draw 0     # 22 min; --draw 1, 3
```

The times are of a machine others were using, and differ by up to five times for one
kind of row; `S` came to be diagonalized once a step (#7072) while they ran, to the
same digits. Every row that ran kept the norm's bar and none was refused by a flip or a
sign.

**The answer, by the criterion.**

| model | smallest size's error | largest's | settled |
|---|---|---|---|
| wide cut, drawn | 0.0326 at 9 | 0.0053 at 33 | yes |
| narrow cut, drawn | 0.0324 at 9 | 0.0395 at 33 | no |
| cone, offset 0, drawn | 0.0919 at 9 | 0.4119 at 33 (cap) | no |
| cone, one width, lattice | 0.0723 at 9 | 0.2723 at 33 (cap) | no |
| cone, one width, drawn | 0.1006 at 9 | 0.2240 at 33 (cap) | no |
| cone, three widths, lattice | 0.0150 at 9 | 0.0163 at 15 (cap) | no |
| pyrazine, drawn | 0.0600 at 9 | 0.2909 at 33 (cap) | no |

**The settings settle one model of six,** the wide cut, one of the two that chose them.

**The cuts,** ten Wigner sets a size.

| model | cut | initial TBFs | error | mean ± s.e. | largest | fidelity, mean and least | projected, largest | TBFs |
|---|---|---|---|---|---|---|---|---|
| wide | 1e-3 | 9 | 0.0326 | −0.0185 ± 0.0089 | 0.0802 | 0.956, 0.880 | 2.4e-2 | 12-14 |
| wide | 1e-3 | 15 | 0.0171 | −0.0141 ± 0.0033 | 0.0398 | 0.984, 0.966 | 7.9e-3 | 18-20 |
| wide | 1e-3 | 33 | 0.0053 | +0.0029 ± 0.0015 | 0.0087 | 0.995, 0.991 | 6.4e-3 | 37-39 |
| narrow | 1e-4 | 9 | 0.5156 | −0.4444 ± 0.0872 | 0.8908 | 0.542, 0.036 | 6.4e-1 | 11-13 |
| narrow | 1e-4 | 15 | 0.5723 | −0.5248 ± 0.0761 | 0.8808 | 0.442, 0.047 | 2.5e-1 | 17-20 |
| narrow | 1e-4 | 33 | 0.7374 | −0.7215 ± 0.0508 | 0.9299 | 0.090, 0.000 | 4.1e-1 | 37-39 |
| narrow | 1e-3 | 9 | 0.0324 | −0.0275 ± 0.0057 | 0.0565 | 0.942, 0.850 | 7.1e-2 | 11-13 |
| narrow | 1e-3 | 15 | 0.0234 | −0.0180 ± 0.0050 | 0.0441 | 0.977, 0.948 | 6.0e-2 | 17-20 |
| narrow | 1e-3 | 33 | 0.0395 | −0.0344 ± 0.0065 | 0.0729 | 0.968, 0.945 | 1.1e-1 | 37-39 |
| narrow | 1e-2 | 9 | 0.0257 | −0.0164 ± 0.0066 | 0.0547 | 0.951, 0.842 | 8.0e-2 | 11-13 |
| narrow | 1e-2 | 15 | 0.0121 | −0.0073 ± 0.0032 | 0.0250 | 0.982, 0.959 | 2.1e-2 | 17-20 |
| narrow | 1e-2 | 33 | 0.0074 | −0.0050 ± 0.0018 | 0.0130 | 0.990, 0.982 | 1.2e-2 | 37-39 |

- **By the criterion 1e-2 is the best of the three cuts, then 1e-3, then 1e-4,** and at
  1e-2 the narrow cut's sets would settle: 0.0074 at 33, though the farthest set is
  still 0.013 off. The three ask the same evaluations and overlaps, to the count.
- **1e-4 is no cut for a drawn set:** 0.52 to 0.74, where the narrow lattice of 33 was
  0.094 off at it. A drawn set starts nearer to dependent, with eigenvalues of `S`
  down to rounding. 1e-3 takes the means at 9 and 15 from −0.69 and −0.75 at 1e-6
  ("Does the basis converge to the grid?") to −0.03 and −0.02.
- **The cut that drops more loses less** of the norm from 15 on, as on the lattices.

**The cone,** at the cut 1e-3. A departure a set; every row reached the cap of 60.

| offset | placement | initial TBFs | departure | fidelity | projected | least eigenvalue | upper on y = 0, exact |
|---|---|---|---|---|---|---|---|
| 0 | Wigner 0 | 9 | −0.1275 | 0.669 | 0 | 1e-2 | 0.098, 0.006 |
| 0 | Wigner 0 | 15 | −0.1084 | 0.641 | 0 | 3e-3 | 0.097, 0.007 |
| 0 | Wigner 1 | 9 | −0.0249 | 0.711 | 0 | 5e-3 | 0.205, 0.008 |
| 0 | Wigner 1 | 15 | −0.1164 | 0.714 | 1.2e-2 | 8e-4 | 0.078, 0.005 |
| 0 | Wigner 1 | 33 | −0.4119 | 0.318 | 7.1e-2 | 3e-5 | 0.294, 0.000 |
| 1 | lattice | 9 | −0.0723 | 0.752 | 0 | 3e-3 | 0.058, 0.034 |
| 1 | lattice | 15 | −0.2482 | 0.527 | 0 | 1e-3 | 0.221, 0.034 |
| 1 | lattice | 33 | −0.2723 | 0.539 | 7e-7 | 4e-4 | 0.086, 0.032 |
| 1 | Wigner 0 | 9 | −0.1211 | 0.695 | 0 | 9e-3 | 0.068, 0.038 |
| 1 | Wigner 0 | 15 | −0.1819 | 0.615 | 0 | 2e-3 | 0.118, 0.039 |
| 1 | Wigner 0 | 33 | −0.1380 | 0.709 | 6.7e-3 | 3e-5 | 0.065, 0.034 |
| 1 | Wigner 1 | 9 | −0.0748 | 0.715 | 0 | 5e-3 | 0.134, 0.032 |
| 1 | Wigner 1 | 15 | −0.1530 | 0.573 | 8.7e-3 | 8e-4 | 0.365, 0.033 |
| 1 | Wigner 1 | 33 | −0.2851 | 0.455 | 7.9e-3 | 4e-5 | 0.104, 0.033 |
| 3 | lattice | 9 | +0.0150 | 0.834 | 0 | 1e-2 | 0.039, 0.010 |
| 3 | lattice | 15 | −0.0163 | 0.830 | 0 | 4e-3 | 0.046, 0.010 |

Means of the two sets of 9, 15 and 33: at offset 0 −0.0762 ± 0.0513, −0.1124 ± 0.0040
and one set alone; at one width −0.0980 ± 0.0231, −0.1674 ± 0.0145 and
−0.2116 ± 0.0736. **What did not finish in 30 minutes,** beside the other work: set 0 of
33 at offset 0, and the lattice of 33 at three widths, whose largest is so 15.

- **33 are two to five times as far off as 9** at offset 0 and at one width. Three
  widths, where 0.040 crosses, stays where it was, 0.015 over and then 0.016 under:
  within twice, and over 0.010 at both.
- **At 9, and on the lattices at 15, the cut does nothing:** no eigenvalue comes under
  it, and at one width the lattices of both are the earlier table's to the digit.
- **It is no test of the cut.** Every row fills the cap, and the more of the 60 the
  start takes the fewer are left to be spawned below: 51 at 9, 27 at 33. The
  departures at offset 0 and one width are all on the side that leaves, too little below.

**Pyrazine,** the root mean square over the 63 times against the frozen curve, both
populations; every run reached 120 fs and the cap of 60.

| initial TBFs | draw | S1 | lower | \|C\| | children made | least eigenvalue | projected |
|---|---|---|---|---|---|---|---|
| 9 | 0 | 0.0680 | 0.0487 | 0.0419 | 51 | 1.5e-2 | 0 |
| 9 | 1 | 0.0507 | 0.0604 | 0.0385 | 51 | 1.6e-2 | 0 |
| 9 | mean ± s.e. | 0.059 ± 0.009 | 0.055 ± 0.006 | – | | | |
| 33 | 0 | 0.2209 | 0.2463 | 0.0397 | 27 | 2.3e-4 | 6.6e-2 |
| 33 | 1 | 0.2969 | 0.3295 | 0.0476 | 27 | 1.1e-3 | 0 |
| 33 | mean ± s.e. | 0.259 ± 0.038 | 0.288 ± 0.042 | – | | | |

- **33 are four to five times as far off as 9,** as at 1e-6: the first draw goes from
  0.248 and 0.282 there to 0.221 and 0.246. The second has no direction under the cut
  at all, so its error is not the projection's.
- **The cap is again what the two sizes differ in,** 51 children against 27. On the
  cuts, which never reach it, sets of 33 are the best at a cut that suits them.

**Not shown:** the wide cut at 1e-2, or either cut's lattices there; a cut over 1e-2;
and the cone or pyrazine with a cap that leaves a set of 33 the children one of 9 makes.

## Mode `Crude` on the cone (`cone --crude`)

`cargo run --release --locked --bin cone -- --crude [--offset 0|1|3]`: 50
samples, seed 4962, dt = 1 to t = 600, repeated spawning, the grid's
lower-state population beside each mode's (2026-12-24, 2 threads). Not gated.
Each mode is beside the grid of its own start: `Vector` and `Overlap` the packet
on the adiabatic state, `Crude` the packet times one state, its centre's
(`Wavepacket::frozen`). Corrected 2026-12-24 (#6246): mode `Crude`'s rows were
first set beside the adiabatic start's 0.5812, 0.4234 and 0.0344, and only
their two grid columns have changed.

| offset | grid | mode | direction | lower | less the grid | TBFs | evaluations | overlaps | smallest eigenvalue of `S` |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5812 | `Vector` | d | 0.4291 ± 0.0509 | -0.1520 | 10-20 | 47403 | 0 | 0.018 |
| 0 | 0.5812 | `Vector` | ∇ΔE | 0.4783 ± 0.0487 | -0.1028 | 2-20 | 30160 | 0 | 0.067 |
| 0 | 0.5812 | `Overlap` | d | 0.4285 ± 0.0507 | -0.1526 | 10-20 | 26228 | 0 | 0.019 |
| 0 | 0.5812 | `Overlap` | ∇ΔE | 0.4768 ± 0.0486 | -0.1043 | 2-20 | 18004 | 0 | 0.067 |
| 0 | 0.5869 | `Crude` | d | 0.5152 ± 0.0306 | -0.0716 | 10-20 | 7136 | 34608 | 0.062 |
| 0 | 0.5869 | `Crude` | ∇ΔE | 0.5966 ± 0.0335 | +0.0098 | 2-20 | 4811 | 21844 | 0.127 |
| one width | 0.4234 | `Vector` | d | 0.3429 ± 0.0514 | -0.0805 | 10-20 | 49300 | 0 | 0.022 |
| one width | 0.4234 | `Vector` | ∇ΔE | 0.3825 ± 0.0514 | -0.0408 | 2-20 | 33827 | 0 | 0.066 |
| one width | 0.4234 | `Overlap` | d | 0.3429 ± 0.0514 | -0.0805 | 10-20 | 27271 | 0 | 0.025 |
| one width | 0.4234 | `Overlap` | ∇ΔE | 0.3824 ± 0.0516 | -0.0409 | 2-20 | 20133 | 0 | 0.066 |
| one width | 0.4271 | `Crude` | d | 0.4220 ± 0.0401 | -0.0051 | 8-20 | 7505 | 36375 | 0.072 |
| one width | 0.4271 | `Crude` | ∇ΔE | 0.4901 ± 0.0441 | +0.0630 | 2-20 | 5158 | 25069 | 0.127 |
| three widths | 0.0344 | `Vector` | d | 0.0187 ± 0.0090 | -0.0157 | 18-20 | 57064 | 0 | 0.033 |
| three widths | 0.0344 | `Vector` | ∇ΔE | 0.0288 ± 0.0122 | -0.0056 | 14-20 | 42685 | 0 | 0.062 |
| three widths | 0.0344 | `Overlap` | d | 0.0189 ± 0.0091 | -0.0155 | 18-20 | 31727 | 0 | 0.033 |
| three widths | 0.0344 | `Overlap` | ∇ΔE | 0.0285 ± 0.0121 | -0.0059 | 17-20 | 27470 | 0 | 0.061 |
| three widths | 0.0395 | `Crude` | d | 0.0692 ± 0.0191 | +0.0297 | 16-20 | 8982 | 42607 | 0.091 |
| three widths | 0.0395 | `Crude` | ∇ΔE | 0.0886 ± 0.0233 | +0.0491 | 11-20 | 6404 | 34160 | 0.116 |

At offset 0 and one width mode `Crude` is nearer the grid than the other two
in all but one row, at a sixth or less of mode `Vector`'s evaluations; at
three widths, where little crosses, it lies above the grid by 1.6 (d) and 2.1
(∇ΔE) of its standard errors. Runs of every mode reach the cap of 20 TBFs.
Every run's norm drift is within its bound, the largest 5.0e-4 in mode
`Crude`, and a child's energy its parent's within 1e-15.

## The cut (`cargo run --release --locked --bin cut`)

The toy's gated rows, reproduced to the printed digits by the same code path
and seeds (seed 4961, 50 samples, dt = 1, readout t = 900,
`Elements::Quadrature(7)`, direction `d`), measured 2026-12-23:

| cut | grid | mode | AIMS | Δ grid | stderr | verdict |
|---|---|---|---|---|---|---|
| wide | 0.5149 | `Vector` | 0.5335 | +0.0186 | 0.0022 | PASS |
| wide | 0.5149 | `Overlap` | 0.5277 | +0.0128 | 0.0022 | PASS |
| narrow | 0.9738 | `Vector` | 0.9406 | −0.0332 | 0.0004 | PASS |
| narrow | 0.9738 | `Overlap` | 0.9400 | −0.0338 | 0.0005 | PASS |

The zeroth-order rows (`d, c0`: 0.4296, 0.4293, 0.9649, 0.9648) and the
binary's other rows are the toy's too: the whole printed table, all 78
lines, is identical to the toy's `cut` run at 58b1064 on the same day.
With #5186's cache it is unchanged: the 78 lines are identical to the run
of the crate before it.

### A pulse on the wide cut (`cut --field`, #6840)

`cargo run --release --locked --bin cut -- --field --threads 2`, 2026-12-25, 27 s of
CPU with three threads the day before. The wide cut from its lower state at
x = −4, a unit dipole between its two diabatic states, a sin² pulse of 0.01 a.u.
over t = 0 to 200 at ω = 0.0806, the gap at x = −4; 50 samples, seed 4961, dt = 1.
The upper adiabatic population at the pulse's end, where the grid has 0.1308. The bar is
3 standard errors plus 0.03, on the threshold 0.02. Modes `Vector` and `Overlap`,
under `Centroid` and under `Centres`, agree in every printed digit of the
population, so a row is all four:

| `potential_threshold` | the child joins | AIMS | stderr | Δ grid | verdict |
|---|---|---|---|---|---|
| 0.005 | at its region's start | 0.1267 | 0.0060 | −0.0040 | not gated |
| **0.02** | at its region's start | 0.1235 | 0.0057 | −0.0073 | PASS |
| 0.05 | at its region's start | 0.1225 | 0.0052 | −0.0083 | not gated |
| 0.1 | at its region's start | 0.0807 | 0.0024 | −0.0501 | not gated: outside the bar |
| 0.02 | at the envelope's top | 0.0342 | 0.0013 | −0.0966 | not gated: outside the bar |

The last row is #6840's rule as it was written, with no back-propagation; the
other was settled on after it missed the bar on this pulse. Each
sample makes one child. At 0.1 the region starts late in the pulse's rise.
The light's element is interpolated without its turn (#6976), 0.08 radians a step
here: a line across the step gave 1e-4 to 2e-4 less in every row, 0.1233 in the
gated one, and the crossing's below the same within 1e-4.

After the crossing at x = 0, t = 900, `Elements::Quadrature(7)` and direction
`d` as in the table above, not gated:

| | grid | `Vector` | Δ grid | `Overlap` | Δ grid |
|---|---|---|---|---|---|
| with the pulse | 0.3800 | 0.3365 ± 0.0047 | −0.0435 | 0.3293 ± 0.0046 | −0.0506 |
| with none | 0.3594 | 0.3127 ± 0.0062 | −0.0467 | 0.3036 ± 0.0062 | −0.0558 |

The crossing from the lower state is short of the grid by as much without a pulse.

**In mode `Crude`** (#7076), the same command's rows, the bar on the same threshold, by
the midpoint as the others. The populations are the frozen states':

| `potential_threshold` | the child joins | AIMS | stderr | Δ grid | verdict |
|---|---|---|---|---|---|
| 0.005 | at its region's start | 0.1330 | 0.0072 | +0.0022 | not gated |
| **0.02** | at its region's start | 0.1283 | 0.0071 | −0.0025 | PASS |
| 0.05 | at its region's start | 0.1230 | 0.0064 | −0.0078 | not gated |
| 0.1 | at its region's start | 0.0823 | 0.0033 | −0.0485 | not gated: outside the bar |
| 0.02 | at the envelope's top | 0.0402 | 0.0012 | −0.0905 | not gated: outside the bar |

- **The evaluations are `Centres`',** 29870 in all for the 50 samples at 0.02, where the
  centroid takes 38589.
- **After the crossing,** t = 900, not gated: 0.5048 ± 0.0036 with the pulse, +0.1248 off
  the grid, and 0.5193 ± 0.0037 with none, +0.1599. The miss is the crossing's, there
  without a pulse, from the lower state as from the upper (+0.094 from one TBF, "Does
  the basis converge to the grid?"); the other modes miss the other way.
- **The norm** moves by up to 1.4e-7 by the midpoint at dt = 1 (2.8e-6 by t = 900), as
  `S` couples the two states; the orthonormal step, 1.1e-13 with the same population.
- **The step.** The gated row at other dt, the substeps kept at 1 a.u. (at 0.25, one),
  either propagator, by a build that read dt from the environment:

  | dt | 0.25 | 1 | 2 | 5 | 10 | 20 |
  |---|---|---|---|---|---|---|
  | the element's turn a step, radians | 0.02 | 0.08 | 0.16 | 0.40 | 0.81 | 1.61 |
  | `Crude` | 0.1285 | 0.1283 | 0.1280 | 0.1270 | 0.1265 | 0.1230 |
  | `Vector` | 0.1236 | 0.1235 | 0.1233 | 0.1228 | 0.1227 | 0.1216 |

  The child joins at a step, so both rows have dt in where it joins too. `Crude` moves
  two to three times as much. Its `S⁻¹`, which turns between two states and is left on
  a line (`note.md`, "A field"), may be why; that was not taken apart.
- **The element** (`cargo test --locked --lib crude_basis_under -- --nocapture`): on 40
  draws of five TBFs over three diabats with a constant dipole, moments included, in
  one block, two and three, 6.6e-17 off the 31-node quadrature at most, where the
  states' own moments are up to 0.028 of `H`; the mean of the two centres' `μ_IJ` is up to 2.9e-3 off. The Rabi
  test below also has `Crude` in both propagators, at the same 2.5e-9 and 2.2e-9.

The amplitude step alone (`cargo test --release --locked --lib rabi -- --nocapture`):
one TBF on each of two flat surfaces at one centre under a constant field,
against Rabi's formula, is 2.5e-9 off at most, of a population up to 0.26, in both
modes and both propagators, over 20000 steps, and 2.2e-9 over 4 steps of 5000
substeps, whose element turns by 2 radians a step (#6976). The bar is 1e-8.

## A crossing by a potential (`cut --model crossing`, #6839, #6927)

```bash
cargo run --release --locked --bin cut -- --model crossing --threads 2
```

`models/crossing.toml`, the wide cut's two diabats, a block each, their constant
coupling `W` a potential. The packet, the 50 samples, the seed, dt and the readout
are the cut's; children along the momentum. The population is the one on the state
crossed to, against the grid's of the same model whole; 2026-12-25, some four minutes
beside the crates' tests. "Landau–Zener" is `1 − exp(−2πW²/(vΔF))` at the packet's
centre, "seven" `Spawning::beside` with three each side at an overlap of 0.85 (#6927),
in orthonormal coordinates; one child is by the midpoint.

| `W` | grid | Landau–Zener | threshold | one child | Δ grid | seven | Δ grid | stderr of seven |
|---|---|---|---|---|---|---|---|---|
| 0.005 | 0.4848 | 0.4851 | 0.02 | | | 0.4846 | −0.0002 | 0.0017 |
| 0.005 | | | 0.05 | 0.4198 | −0.0649 | 0.4846 | −0.0002 | 0.0017 |
| 0.005 | | | 0.07 | | | 0.4827 | −0.0021 | 0.0018 |
| 0.005 | | | **0.1** | 0.4193 | −0.0655 | **0.4584** | **−0.0264** | 0.0019 |
| 0.005 | | | 0.15 | | | 0.5723 | +0.0876 | 0.0013 |
| 0.005 | | | 0.2 | 0.4263 | −0.0585 | 0.5404 | +0.0556 | 0.0024 |
| 0.005 | | | 0.5 | 0.2631 | −0.2217 | 0.2910 | −0.1938 | 0.0016 |
| 0.005 | | | 1 | 0.1858 | −0.2990 | 0.2150 | −0.2698 | 0.0011 |
| 0.0005 | 0.0066 | 0.0066 | 0.005 | 0.0050 | −0.0016 | 0.0066 | −0.0000 | 0.0000 |
| 0.0005 | | | 0.01 | 0.0050 | −0.0016 | 0.0062 | −0.0004 | 0.0000 |
| 0.0005 | | | 0.02 | 0.0051 | −0.0015 | 0.0073 | +0.0006 | 0.0000 |
| 0.0005 | | | 0.05 | 0.0030 | −0.0037 | 0.0036 | −0.0031 | 0.0000 |
| 0.0005 | | | 0.1 | 0.0020 | −0.0046 | 0.0026 | −0.0041 | 0.0000 |

- **#6839's bar, 3 standard errors plus 0.03, holds with seven** at its threshold,
  the bold row: −0.0264 against 0.036. Modes `Vector` and `Overlap`, at the centroid
  and the centres, are one row to the digits printed. By one child it does not:
  −0.0655 against 0.033. Seven and the threshold were fixed before the rows were run;
  the other rows are mode `Vector`'s and are not gated.
- **The margin is thin there and the threshold is why.** Children that join where the
  coupling is on already answer to its sudden start: −0.026, +0.088 and +0.056 at
  0.1, 0.15 and 0.2. At 0.07 and under seven are within 0.0021 of the grid. At 0.05
  the region is open from the packet's start, as the grid's coupling is.
- **How many, and how close,** at the threshold 0.05:

  | each side | overlap 0.6 | overlap 0.85 |
  |---|---|---|
  | 1 | 0.4918 | 0.5157 |
  | 2 | 0.4859 | 0.4812 |
  | 3 | 0.4824 | 0.4846 |

  Two or three each side are within 0.004 of the grid's 0.4848, at either overlap.
- **What it costs:** at the threshold 0.1 by the centroid 31936 evaluations a sample
  for one child's 3674, 8.7 times; from the centres 11312.
- **Why one is too few:** at first order in `W` one child holds
  `1/√(1 + (ΔF/4αv)²) = 0.76` of the Landau–Zener population (`note.md`, "A potential
  coupling between states"): 0.0050 of 0.0066.
- **The same placed by hand.** From one TBF at the packet's centre to t = 900 at
  dt = 2, on state 0 the child alone, or seven that cross with it at momenta 0.8
  apart (`run::tests::children_beside_the_first_fill_what_it_leaves_out`):

  | `W` | Landau–Zener | one | seven |
  |---|---|---|---|
  | 0.005 | 0.4851 | 0.4215 | 0.4873 |
  | 0.0005 | 0.00662 | 0.00506 | 0.00666 |

  `Spawning::beside` makes the same run (#7069, `run::tests::children_made_beside_are_the_ones_placed_by_hand`):
  three each side at an overlap of `exp(−0.16)`, 0.8 apart, and the threshold 0.05,
  open from t = 0. The seven placed in the order it adds them end at its Gaussians,
  amplitudes and populations to the bit, and so do seven at 0.85 placed where the
  threshold 0.1 has them join, in modes `Vector` and `Overlap`. Placed by momentum, as
  the table's were, the population is 8e-13 apart, rounding over the cut of 1e-6.

- **The rest of the acceptance holds:** the first child's energy is its parent's within
  5.6e-17 (those beside it have their own), no `d_IJ` is asked, no sample reaches the cap.

**In mode `Crude`** (#7070), the same command's rows, `W = 0.005`, the grid's
population 0.4848; not gated, 2026-12-25, two threads of four shared cores.
"Evaluations" are a sample's. With seven, `Vector` is from the centres, and at 0.1 the
centroid's row is the same.

| threshold | one child, `Vector` | `Crude` | evaluations | seven, `Vector` | Δ grid | `Crude` | Δ grid | evaluations, both |
|---|---|---|---|---|---|---|---|---|
| 0.02 | | | | 0.4846 | −0.0002 | 0.4811 | −0.0036 | 16780, 16736 |
| 0.05 | 0.4198 | 0.4198 | 5105, 4182 | 0.4846 | −0.0002 | 0.4811 | −0.0036 | 16425 |
| 0.07 | | | | 0.4827 | −0.0021 | 0.4814 | −0.0034 | 14296 |
| 0.1 | 0.4193 | 0.4193 | 3674, 2937 | 0.4584 | −0.0264 | 0.4872 | +0.0024 | 11312 |
| 0.15 | | | | 0.5723 | +0.0876 | 0.5075 | +0.0227 | 8975 |
| 0.2 | 0.4263 | 0.4263 | 2787, 2163 | 0.5404 | +0.0556 | 0.4775 | −0.0072 | 7835 |
| 0.5 | 0.2631 | 0.2631 | 2271, 1712 | 0.2910 | −0.1938 | 0.3180 | −0.1668 | 5826 |
| 1 | 0.1858 | 0.1858 | 2101, 1564 | 0.2150 | −0.2698 | 0.2548 | −0.2300 | 5167 |

- **By one child the modes are one row.** The two TBFs are on two states, `W` is
  constant and both elements are `S^χ W`.
- **By seven they part at the elements of a pair on one state,** not at the
  potential's. The seven differ in momentum, and on a straight line
  `⟨χ_i|E|χ_j⟩ = S^χ E(z)` at the pair's complex centre: `Crude` has the imaginary part,
  `−F ΔP/4α`, and the centroid and the centres do not. `Vector` by `Quadrature(7)`, which
  has it too, is `Crude`'s row at the threshold 0.1 to every digit, 0.4872 ± 0.0014, for
  259740 evaluations a sample to its 11312.
- **So most of that row's −0.026 is the zeroth-order energies' and not the
  threshold's.** With exact elements the seven are within 0.0072 of the grid at 0.2 and
  under but for +0.0227 at 0.15, where from the centres they swing by 0.09.
- **At a tenth of the coupling,** grid 0.0066, seven give 0.0065, 0.0065, 0.0065,
  0.0067, 0.0069, 0.0063, 0.0039 and 0.0030 at 0.002, 0.005, 0.007, 0.01, 0.015, 0.02,
  0.05 and 0.1; one child gives `Vector`'s 0.0050, 0.0050, 0.0051, 0.0030 and 0.0020 from 0.005 on.
- **The element itself** (`cargo test --locked --lib potential -- --nocapture`): against
  `Elements::Quadrature(31)` over 40 draws of four TBFs on three diabats, `S`, `H` and `Ṡ`
  are 1.2e-16 off at most, of elements up to 7.8e-3. Where the states of a block turn
  between the centres it is the closed-form integral to 1.3e-15 of the largest term, over
  400 pairs, where the mean of the two centres' `W_IJ` is off by up to 2.6 of it, and
  `H_ij − H_ji*` is 3.0e-15 of it.

## Evaluations kept across a rebuild

`run::tests::kept_evaluations_are_not_repeated` holds it on the wide cut and
on the cone at an offset of one width, both modes, spawning on: no call is
made twice (the same geometry, request and carried point), the count under
`Counted` is exactly the one the run's record gives, and the outcome equals
the uncached run's exactly. On one sample each, at dt = 2 to t = 600:

| model | mode | spawns | back steps | evaluations | uncached |
|---|---|---|---|---|---|
| wide cut | `Vector` | 1 | 71 | 1046 | 1119 |
| cone, one width | `Vector` | 13 | 37 | 5681 | 6303 |
| wide cut | `Overlap` | 1 | 70 | 884 | 956 |
| cone, one width | `Overlap` | 11 | 35 | 2534 | 2775 |

In the `cone` binary (50 samples, dt = 1, t = 600, direction `d`,
centroid elements), the mean evaluations a run fall from the toy's
(experimental/dynamics/README.md, the same code path without the cache) and
the populations are unchanged to the printed digits; its `evals` column is
the one of the binary's output that moves. Measured on 2026-12-23, the run
stopped after the second offset:

| offset | mode | lower | evals, toy | evals, kept |
|---|---|---|---|---|
| 0 | `Vector` | 0.4291 | 71863.6 | 67097.3 |
| 0 | `Overlap` | 0.4285 | 39733.0 | 36880.6 |
| one width | `Vector` | 0.3429 | 83397.5 | 77364.8 |
| one width | `Overlap` | 0.3429 | 46412.4 | 42833.7 |

## Checkpoint and restart

`run::tests::a_resumed_run_is_the_uninterrupted_one` is the acceptance: on
the cone at an offset of one width (one sample, seed 4962, dt = 2 to
t = 600, direction `d`, back-propagation and repeated spawning), both
modes, the checkpointed run (every 10 points) equals `run` to the bit; a
run stopped one step before a first child's maximum, two or more steps into
its region (point 247, the region from point 228 in `Vector` and 229 in
`Overlap`; the test checks from the checkpoint that the region is open),
and resumed by a surrogate seeded otherwise, equals it exactly (the
amplitudes, every TBF's Gaussian, point, carried state and signs, the 13
and 11 spawns, the refusals, the norm's drift and bound) and leaves the
same output files byte for byte (302 lines of `populations.txt` and 1016
of each other file in `Vector`, 302 and 886 in `Overlap`). The same stopped run with its latest checkpoint cut to
half by hand is refused naming the file (`truncated: no trailer giving the
body's length`), and the previous generation resumes to the same run and
files. Without the backend's state restored, the test fails at the first
TBF's carried state.

## The screen and the cap

`run::tests::the_cap_and_the_screen`, on the cone at an offset of one
width (seed 4962, dt = 2 to t = 600, mode `Vector`, direction `d`): at
`cap` 3 the basis holds 3 TBFs, 92 spawns are refused as `Capped(3)`, and
the count is the record's exactly (`derived`, a capped spawn costing
nothing); screened at 1e-3, the spawns are the unscreened run's (a TBF's
motion does not depend on the amplitudes), 1215 pair-ends are screened,
4433 evaluations are made against 5681, and the populations move by
1.2e-7, under the screen's own 1e-3.

## Amplitude substeps

`run::tests::substeps_converge_at_second_order`, on the cone at an offset
of one width (seed 4962, dt = 2 to t = 600, mode `Vector`, spawning on,
13 spawns; every `n` makes the same spawns and TBFs, the TBFs' motion not
depending on the amplitudes), measured 2026-12-23: the final amplitudes'
largest error against n = 1024, and the norm's drift within its bound:

| n | amplitude error | ratio | drift | bound |
|---|---|---|---|---|
| 2 | 3.11e-4 | | 2.09e-5 | 0.441 |
| 4 | 7.78e-5 | 4.00 | 1.67e-5 | 0.436 |
| 8 | 1.94e-5 | 4.00 | 1.57e-5 | 0.434 |
| 16 | 4.86e-6 | 4.00 | 1.54e-5 | 0.434 |

Second order in the substep (the bar: 3 to 5 per doubling). The drift
levels off near 1.5e-5: what is left is the curvature term's, which no
substep count reaches. `run::tests::a_resumed_run_is_the_uninterrupted_one`
runs at 1 and 4 substeps, both modes, and resumes to the uninterrupted run
to the bit at each.

## What the amplitude step costs (`cone --substeps n`, #5427)

`cargo run --release --locked --bin cone -- --substeps n` runs, in place
of the binary's rows, mode `Vector` along d at offsets 0 and one width,
50 samples, seed 4962, dt = 1 to t = 600, #4991's spawning (repeated),
with the amplitude step in `n` substeps (`Settings::substeps`); it prints
the lower population over the samples and the norm's drift, mean and
largest over them, with the largest bound and the row's wall time. A
count that is not at least 1 is refused by name. Measured 2026-12-23 on
the 4-core cloud container, one command per `n`, the four after one
another:

| offset | n | lower | ± stderr | drift, mean | drift, largest | bound, largest | wall (s) |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.4291498 | 0.0509 | 1.77e-6 | 1.57e-5 | 0.185 | 6 |
| 0 | 4 | 0.4291509 | 0.0509 | 8.07e-7 | 6.95e-6 | 0.177 | 8 |
| 0 | 16 | 0.4291510 | 0.0509 | 7.47e-7 | 6.40e-6 | 0.177 | 15 |
| 0 | 64 | 0.4291510 | 0.0509 | 7.43e-7 | 6.36e-6 | 0.177 | 47 |
| one width | 1 | 0.3429021 | 0.0514 | 2.13e-6 | 3.67e-5 | 0.549 | 6 |
| one width | 4 | 0.3429032 | 0.0514 | 9.64e-7 | 1.69e-5 | 0.522 | 9 |
| one width | 16 | 0.3429033 | 0.0514 | 8.91e-7 | 1.57e-5 | 0.520 | 16 |
| one width | 64 | 0.3429033 | 0.0514 | 8.86e-7 | 1.56e-5 | 0.520 | 51 |

No row came near 30 minutes, so the sample count is the issue's 50.

- **The population does not move.** n = 1 is 1.2e-6 under n = 64 at both
  offsets, four orders under the samples' standard error; n = 4 is within
  1e-7 of it.
- **Substeps remove 58% of the norm's mean drift** at both offsets
  (1.77e-6 to 7.43e-7 at offset 0, 2.13e-6 to 8.86e-7 at one width), and
  57–60% of the largest; all of it by n = 4, within 9% of n = 64. What
  is left is the trapezoid's curvature term ("Amplitude substeps"), which
  no count reaches.
- **The cost is the amplitude step's alone** on the cone, whose
  electronic structure is a closed form: 6 s a row at n = 1, 8 to 9 at 4,
  15 to 16 at 16 and 47 to 51 at 64, so past 4 it grows about linearly
  in n. On
  ethylene, where an evaluation is seconds of CASSCF, substeps add no
  evaluation, so the same counts cost nothing measurable there
  (`experimental/aims-pyscf/README.md`, "What the amplitude step
  costs").

## A step that keeps the norm

`run::tests::the_orthonormal_step_keeps_the_norm_on_the_cone`, the run of
"Amplitude substeps" (cut 1e-8, no direction under it: `S`'s smallest eigenvalue
is 0.087 and 0.15), measured 2026-12-24. Both propagators make the same
spawns, 13 in mode `Vector` and 11 in `Overlap`:

| n | `Vector`: drift | amplitude error | ratio | `Overlap`: drift | amplitude error | ratio |
|---|---|---|---|---|---|---|
| default, 1 | 3.77e-5 | | | 6.92e-6 | | |
| 1 | 3.6e-13 | 1.36e-3 | | 2.4e-13 | 2.41e-4 | |
| 2 | 3.2e-13 | 3.39e-4 | 4.01 | 2.0e-13 | 6.02e-5 | 4.01 |
| 4 | 4.1e-13 | 8.47e-5 | 4.00 | 2.9e-13 | 1.50e-5 | 4.00 |
| 8 | 4.0e-13 | 2.12e-5 | 4.00 | 2.7e-13 | 3.76e-6 | 4.00 |
| 16 | 4.1e-13 | 5.29e-6 | 4.00 | 4.1e-13 | 9.40e-7 | 4.00 |

The amplitude errors are against n = 1024, whose own drift is 1.5e-11: the
rounding of 307 200 exponentials (a debug build of the test takes 64). The initial TBF given twice, the second a
few ulp away with half the amplitude on each, runs
(`a_duplicated_tbf_changes_nothing`; the default refuses it) and ends within
1.3e-13 of the run without the duplicate in the populations, the norm and
the amplitudes.
A swarm that overlaps strongly, 5 x 5 TBFs on the wide cut's upper state
spaced 0.7 bohr and 0.7 a.u. of momentum, the centre's alone with an
amplitude (dt = 2 to t = 900, mode `Overlap`; a by-hand run, 2026-12-24), is
refused at t = 0 by the default and runs to the end here:

| cut | directions left out, at most | norm lost | norm not accounted for, at most |
|---|---|---|---|
| 1e-8 | 11 | 4.3e-13 | 3.3e-9 |
| 1e-6 | 13 | 6.4e-10 | 6.4e-11 |
| 1e-4 | 15 | 6.4e-10 | 2.4e-11 |

The last column is rounding, which grows as the cut shrinks: a basis with
directions near the cut takes 1e-6 or 1e-4 rather than 1e-8.

`basis::tests` holds the step on dense complex `S`, `H` and `Ṡ` whose
wavefunction is known: second order in Δt, with and without a repeated
function, and a direction that goes under the cut and comes back, the norm
falling by what is recorded alone. Rerun with
`cargo test --release --locked --lib -- --nocapture orthonormal duplicated under_the_cut propagators`.

## The crude elements

Three TBFs on the wide cut (`basis::tests::THREE`), two on the upper state,
t = 800 at Δt = 2, every state's sign random at each call (2026-12-24):

| | |
|---|---|
| evaluations a TBF, a step | 1 |
| overlaps a pair, a step's end | 1 |
| largest error of an element of `S`, `H` or `Ṡ` against the closed-form integral | 2.2e-16 |
| populations, random signs against none | equal |
| norm drift, `Propagator::Midpoint`, Δt = 2, 1, 0.5 | 1.3e-4, 3.2e-5, 8.1e-6 |
| its bound, `Step::drift_bound` | 1.6e-2, 4.0e-3, 1.0e-3 |
| norm drift, `Propagator::Orthonormal`, cut 1e-8, Δt = 2 | 9.3e-13 |

Rerun with `cargo test --release --locked --lib -- --nocapture crude`.

`Basis::with_curvature(K)` (#6235, `note.md` section 5) adds a curvature `K`
common to every state, row-major D x D, which a checkpoint carries with the
basis. The elements are then exact on a model with one `K` for all states, to
3.1e-15 of the largest term. Where state a curves by `K + s ΔK_a`, every
entry of `K` and `ΔK_a` drawn within 1, the error of `H_ij` over `|S^χ_ij|`
on 200 seeded pairs (three states, four coordinates, centres within 1 bohr,
widths 0.5 to 4; 2026-12-24):

| s | median, with `K` | largest, with `K` | median, without | largest, without |
|---|---|---|---|---|
| 0 | 3.7e-16 | 2.9e-15 | 1.1e-1 | 1.4 |
| 0.1 | 1.3e-2 | 1.2e-1 | 1.1e-1 | 1.5 |
| 0.3 | 4.0e-2 | 3.5e-1 | 1.2e-1 | 1.4 |
| 1 | 1.3e-1 | 1.1 | 1.8e-1 | 1.5 |

Rerun with `cargo test --release --locked --lib -- --nocapture common_curvature`.

## Runs in mode `Crude`

One sample each at dt = 2 to t = 600, direction `d`
(`run::tests::kept_evaluations_are_not_repeated`, 2026-12-24); the counts of
the kept run are exactly the record's, and its outcome the uncached one's to
the bit:

| model | intervals | spawns | back steps | evaluations | uncached | overlaps | uncached |
|---|---|---|---|---|---|---|---|
| wide cut | whole | 1 | 71 | 887 | 960 | 159 | 371 |
| cone, one width | whole | 10 | 37 | 1168 | 1276 | 2625 | 3955 |
| wide cut | halved | 1 | 71 | 1416 | 1561 | 317 | 529 |
| cone, one width | halved | 10 | 37 | 2048 | 2244 | 5195 | 6618 |

Rerun with `cargo test --release --locked --lib -- --nocapture kept_evaluations`.

## Refused steps retried finer

The tests, measured 2026-12-23 (`cargo test --locked`):

- `run::tests::a_refined_interval_is_the_finer_grid`: three TBFs (two
  upper, one lower) on the cone at an offset of one width, spawning off,
  both modes, dt = 2 to t = 600: at `least` 1 and 2 the run is the
  unrefined run at dt = 1 and 0.5 to the bit (amplitudes, every TBF's
  Gaussian, point, carried state and signs, the norm's drift and bound) and
  its output files are the finer run's at every shared point (903 lines of
  `tbfs.txt`).
- `run::tests::a_refused_substep_is_retaken_finer`: one TBF on the wide cut
  (dt = 2, a step of about 0.02 bohr), mode `Overlap`, spawning on, the
  energy trigger off, over a backend refusing every call further than
  0.012 bohr from its carried point: the run completes, the widest call
  answered 0.0116, and it is the uncached run to the bit (the record's 854
  rejections, its one spawn, both TBFs' Gaussians). The record counts the
  path taken, a first child's rebuild rolling back what the abandoned path
  refused: the backend refuses 900 calls cached and 901 uncached (#5564;
  before it, stale lookups at another geometry made the cached count 854);
  at 0.002 (the floor's step is 0.0025) it stops with
  "the interval from t = 0 refused at its floor, a substep of 0.25, by the
  backend not converged".
- `run::tests::the_energy_trigger_refines_the_narrow_cut`: one TBF on the
  narrow cut at dt = 50 to t = 900, the defaults: 1 of 18 intervals refined
  (2 energy rejections), the run replayed TBF by TBF to the bit, every
  accepted substep's energy change at most 0.914 of its estimate.
- `kept_evaluations_are_not_repeated` and
  `a_resumed_run_is_the_uninterrupted_one` hold refined too, every interval
  as two substeps (`least` 1, no rejection at dt = 2): no call made twice,
  the count the record's (each interval `2^least` substeps), and the
  resumed run the uninterrupted one. Refined on the cone at one width the
  cached run makes 10924 evaluations in `Vector` (5681 whole) and 3746 in
  `Overlap` (2534).
- With `refine = None` the `cut` binary's 78 lines are identical to the run
  before the change.
- **The norm's bounds** (#7068, 2026-12-25), on the run of "The crude elements": three
  TBFs on the wide cut, mode `Crude`, `Midpoint`, dt = 2 to t = 800, the start's norm
  1.31. It drifts by 1.30e-4, 3.40e-6 in its worst step. Each bound is half of what
  was measured (`cargo test --locked --lib -- --nocapture changes_the_norm drifted
  projects_out`):

  | bound | without `refine` | with it, the energy's trigger off |
  |---|---|---|
  | `norm_step` 1.70e-6 | refused at the step from t = 46, 1.72e-6 | to the readout: 34 refused, an interval's change at most 1.67e-6, drift 6.1e-5 |
  | `norm_run` 6.48e-5 | ends at t = 124, drift 6.60e-5 | to the readout, every interval halved (`least` 1) |

  Under `Orthonormal` on the cone at a cut of 0.3, which leaves directions out, both
  read what is projected out: one step of 4.7e-2, from t = 522, passes either.

## A smaller step inside a coupling region

The tests, measured 2026-12-23 (`cargo test --locked`):

- `run::tests::a_coupling_region_is_the_finer_grid`, the identity: one TBF
  on the cone at an offset of one width, spawning on (back-propagation and
  repeated spawns), the spawn threshold at 0 so that the region is the
  whole run, the energy trigger off, dt = 2 to t = 300 with `coupling = 2`
  against dt = 0.5 unrefined: the same 19 spawns at the same times (15 or
  17 between the grid's points, 17 repeated, 948 steps back), refusals,
  amplitudes, every TBF's Gaussian, point, carried state and signs, the
  norm's drift and bound, and the output files' lines at every coarse
  point (2256 and 2253 lines of `tbfs.txt`), in both modes. In mode
  `Overlap` there is no `Λ` at t = 0, so the first interval is taken whole,
  refused as ending in the region and retaken (one rejection): one call
  more, so that mode runs on the model's own signs.
- `run::tests::the_narrow_cut_at_a_coarse_step`: the `cut` binary's
  zeroth-order row (50 samples, seed 4961, direction `d`, the centroid, to
  t = 900), the lower population:

  | mode | dt = 1 | dt = 16 | Δ | dt = 16, `coupling = 4` | Δ |
  |---|---|---|---|---|---|
  | `Vector` | 0.9649 | 0.9577 | −0.0072 | 0.9650 | +0.0001 |
  | `Overlap` | 0.9648 | 0.9545 | −0.0103 | 0.9645 | −0.0003 |

  The refined run is within 0.01 of dt = 1 (one coupling rejection a
  sample). Unrefined, dt = 16 is 0.0103 off in mode `Overlap` but only
  0.0072 in mode `Vector`: at this step the issue's "is not within 0.01"
  holds for one mode only.
- `run::tests::a_rebuild_from_a_substep_repeats_no_evaluation`: the wide
  cut and the cone at one width, both modes, `coupling = 2`, spawning on,
  the defaults otherwise: every first child joins between the grid's
  points (283.5 and 284.5 on the cut, 455.5 to 457.5 on the cone), no call
  is made twice, and the run is the uncached one to the bit (3608, 17028,
  3012 and 9816 evaluations against 3894, 18012, 3297 and 10545).
- `run::tests::a_resumed_run_is_the_uninterrupted_one` holds with
  `coupling = 2` in both modes: stopped at point 247 inside a region whose
  first child joins between the grid's points, and resumed, it is the
  uninterrupted run to the bit and its output files byte for byte.
- With `coupling = 0` every test of #5420 passes unchanged; in
  `a_resumed_run_is_the_uninterrupted_one` the case directories are named
  by `least` and `coupling` now, so that the new case has its own.

## Elements from the TBFs' own centres

The checks (all at seeded inputs on the models):

- `basis::tests::centres_are_the_centroid_at_one_centre`, the coincident
  limit: two TBFs at x = −0.3 on the wide cut with momenta 20 and 15, the
  second continuing the first's convention, on one state and on two (mode
  `Vector`): `Centres`' `S`, `Ṡ`, same-state and coupling pieces equal
  `Centroid`'s within 1e-14 relative.
- `run::tests::centres_on_the_wide_cut_is_the_centroid`: on the wide cut in
  mode `Overlap` (seed 4961, dt = 2 to t = 600; one TBF a state, so no
  same-state pair) the outcome equals `Centroid`'s to the bit, the counts
  too.
- `run::tests::kept_evaluations_are_not_repeated` and
  `run::tests::a_resumed_run_is_the_uninterrupted_one` run under both
  `Centroid` and `Centres`; under `Centres` the count is exactly the
  record's with no pair evaluation, every child's energy is its parent's
  within 1e-12, and the norm's drift is within `Outcome::norm_bound`. On
  the cone at an offset of one width (seed 4962, dt = 2 to t = 600):

| mode | elements | spawns | evaluations | uncached | drift | bound |
|---|---|---|---|---|---|---|
| `Vector` | `Centroid` | 13 | 5681 | 5930 | 3.8e-5 | 0.46 |
| `Vector` | `Centres` | 13 | 1385 | 1502 | 3.5e-5 | 0.40 |
| `Overlap` | `Centroid` | 11 | 2534 | 2679 | 6.9e-6 | 0.24 |
| `Overlap` | `Centres` | 11 | 1192 | 1294 | 6.9e-6 | 0.24 |

- `basis::tests::centres_refuse_two_initial_tbfs_in_mode_vector`: the
  refusal, by its message.

The `cone` binary's rows `d ctr` (50 samples, seed 4962, dt = 1, t = 600,
direction `d`), beside the centroid's, measured on 2026-12-23 with the
binary narrowed by hand to these rows and the first two offsets:

| offset | mode | elements | lower | TBFs | evals | d-evals |
|---|---|---|---|---|---|---|
| 0 | `Vector` | `Centroid` | 0.4291 | 10-20 | 47402.6 | 28093.8 |
| 0 | `Vector` | `Centres` | 0.4293 | 10-20 | 7517.5 | 7026.5 |
| 0 | `Overlap` | `Centroid` | 0.4285 | 10-20 | 26227.7 | 1320.8 |
| 0 | `Overlap` | `Centres` | 0.4285 | 10-20 | 7496.2 | 1320.8 |
| one width | `Vector` | `Centroid` | 0.3429 | 10-20 | 49300.5 | 29213.2 |
| one width | `Vector` | `Centres` | 0.3430 | 10-20 | 7828.0 | 7290.0 |
| one width | `Overlap` | `Centroid` | 0.3429 | 10-20 | 27270.6 | 1378.4 |
| one width | `Overlap` | `Centres` | 0.3429 | 10-20 | 7810.7 | 1378.4 |

`Centres` makes 6.3 times fewer evaluations than `Centroid` in mode
`Vector` and 3.5 times fewer in mode `Overlap`, and moves the mean lower
population by at most 2e-4, under a stderr of 0.05; the toy's hybrid mode,
the same same-state form, made 3.8 to 5.1 times fewer than `Overlap` for
0.007 to 0.009 in population (`experimental/dynamics/README.md`, "The
hybrid mode on the cone").

## Selection by coupled blocks

The tests, measured 2026-12-23 (`cargo test --locked`):

- `selection::tests::each_block_is_kept_with_its_probability`: four TBFs on
  the cone in three blocks (`{0, 1}`, `{2}`, `{3}` at `epsilon` 1e-6),
  20000 draws from one generator: kept 0.4870, 0.3350, 0.1780 against
  `p_α` 0.4813, 0.3412, 0.1774 (1.61, −1.86 and 0.21 standard errors, the
  bar 5), `|Δ c†Sc|` at most 2.2e-16 (the bar 1e-12).
- `selection::tests::epsilon_zero_is_no_selection`: on the cone at an
  offset of one width (seed 4962, dt = 2 to t = 600), both modes, `epsilon`
  0 is the run with none to the bit, its evaluations' count included (5681
  in `Vector`, 2534 in `Overlap`), with no selection recorded.
- `selection::tests::a_selected_run_repeats_no_evaluation`: the same run at
  `epsilon` 1e-4 makes no call twice and keeps its norm within its bound;
  it selects four times, all after the passage (t = 568 to 584 in `Vector`,
  570 to 584 in `Overlap`, each keeping a block of probability 0.991 or
  more), and ends with 1 TBF and 4400 evaluations in `Vector` (14 and 5681
  with none) and 1 TBF and 2008 in `Overlap` (12 and 2534).
- `selection::tests::a_resumed_selected_run_is_the_uninterrupted_one`: that
  run stopped between two selections (point 285 in `Vector`, 286 in
  `Overlap`) and resumed by a surrogate seeded otherwise is the
  uninterrupted one to the bit, its selections included, and the output
  files are byte for byte the same.

## Selection at the decoherence time

The tests, measured 2026-12-23 (`cargo test --locked`), on the wide cut at
`epsilon` 0 (every pair coupled, so only `τ_D` separates) with at most two
TBFs (the parent on the upper cone turns at |x| ≈ 10 and passes the spike
again about every 4500 a.u., sooner than its child's `τ_D` of 1550 to
187000 a.u. in the ensemble):

- `selection::tests::the_decoherence_time_by_hand`: forces (0.3, −0.1) and
  (−0.1, 0.2) at widths 0.5 and 2 give `√(800/73)` within 1e-14; twice the
  force difference halves it, four times the widths double it.
- `selection::tests::the_wide_cut_separates_at_the_decoherence_time`: the
  cut ensemble's first sample spawns at t = 426 (x = 4.47e-3), `τ_D`
  7906.913369396 against 7906.913369396 from the model's analytic forces
  (8.6e-15 relative, the bar 1e-12); the first selection is at t = 8334,
  the first grid point after 8332.91, separates the pair and keeps one
  (the parent, at p = 0.597). `Selection::Energy` at `epsilon` 0 draws
  nothing.
- `selection::tests::the_child_is_kept_with_its_probability`: over the cut
  ensemble's 50 samples (seed 4961, dt = 2 to t = 25000), 48 select; 20
  keep the child against `Σ p` 20.58 ± 3.43 (−0.17 standard errors, the bar 5).
- `selection::tests::equal_forces_are_the_energy_selection`: behind a
  backend whose gradients are zero, the first sample on the wide cut to
  t = 3000 (both modes, `epsilon` 1e-4) spawns 5 times, each `τ_D`
  infinite, and selects once, dropping TBFs; the run is
  `Selection::Energy`'s to the bit.
- `selection::tests::a_resumed_run_keeps_its_pending_time`: the wide cut's
  run stopped at t = 4380, between its spawn (t = 426) and its selection
  (t = 8334), and resumed by a surrogate seeded otherwise is the
  uninterrupted one to the bit, and the output files are byte for byte
  the same.

## Selection on the cone (`cone --selection rule`, #5430)

`cargo run --release --locked --bin cone -- --selection none | energy |
decoherence [--epsilon e]` runs, in place of the binary's rows, mode
`Vector` along d and mode `Overlap` along the gradient difference at the
three offsets, 50 samples, seed 4962, dt = 1 to t = 600, #4991's spawning
(repeated), with `Settings::selection` that rule at `epsilon` (default
1e-4, the selection tests'), its draws seeded 5430 (sample k on stream k).
It prints the binary's columns for each row, then the selections that drew
a run (mean) and the row's wall time; then the seeded set (`Vector` d,
offset 0, 50 samples) under the same selection on a 1-thread and a
4-thread pool, compared bit for bit, selections included. A rule other
than the three, or a negative `epsilon`, is refused by name. Measured
2026-12-23 on the 4-core cloud container, `RAYON_NUM_THREADS=2`, one
command per rule and `epsilon`, after one another: every row ran in
under 12 s, so the sample count is the issue's 50, and every thread check
was identical. The `--selection none` rows are the binary's own rows
(`Vector` d, `Overlap` ∇ΔE) to the printed digits.

| offset | mode, dir | selection | lower | ± stderr | Δ grid | Δ none | 2σ combined | TBFs | evals | evals / none | sels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (grid 0.5812) | `Vector` d | none | 0.4291 | 0.0509 | −0.1520 | | | 10–20 | 47403 | 1 | 0 |
| | | energy 1e-4 | 0.5311 | 0.0664 | −0.0500 | +0.1020 | 0.1673 | 1–20 | 34718 | 0.732 | 1.04 |
| | | decoherence 1e-4 | 0.5311 | 0.0664 | −0.0500 | +0.1020 | 0.1673 | 1–20 | 34700 | 0.732 | 1.10 |
| | `Overlap` ∇ΔE | none | 0.4768 | 0.0486 | −0.1043 | | | 2–20 | 18004 | 1 | 0 |
| | | energy 1e-4 | 0.4271 | 0.0650 | −0.1541 | −0.0497 | 0.1623 | 1–20 | 14274 | 0.793 | 1.28 |
| | | decoherence 1e-4 | 0.4071 | 0.0645 | −0.1741 | −0.0697 | 0.1615 | 1–20 | 14263 | 0.792 | 1.26 |
| one width (grid 0.4234) | `Vector` d | none | 0.3429 | 0.0514 | −0.0805 | | | 10–20 | 49301 | 1 | 0 |
| | | energy 1e-4 | 0.4042 | 0.0666 | −0.0192 | +0.0613 | 0.1683 | 1–20 | 39249 | 0.796 | 0.98 |
| | | decoherence 1e-4 | 0.4042 | 0.0666 | −0.0192 | +0.0613 | 0.1683 | 1–20 | 39230 | 0.796 | 0.94 |
| | `Overlap` ∇ΔE | none | 0.3824 | 0.0516 | −0.0409 | | | 2–20 | 20133 | 1 | 0 |
| | | energy 1e-4 | 0.3580 | 0.0657 | −0.0653 | −0.0244 | 0.1671 | 1–20 | 17003 | 0.845 | 1.06 |
| | | decoherence 1e-4 | 0.3581 | 0.0657 | −0.0653 | −0.0243 | 0.1671 | 1–20 | 16993 | 0.844 | 1.00 |
| three widths (grid 0.0344) | `Vector` d | none | 0.0187 | 0.0090 | −0.0157 | | | 18–20 | 57064 | 1 | 0 |
| | | energy 1e-4 | 0.0247 | 0.0202 | −0.0097 | +0.0060 | 0.0442 | 1–20 | 54570 | 0.956 | 0.22 |
| | | decoherence 1e-4 | 0.0247 | 0.0202 | −0.0097 | +0.0060 | 0.0442 | 1–20 | 54570 | 0.956 | 0.22 |
| | `Overlap` ∇ΔE | none | 0.0285 | 0.0121 | −0.0059 | | | 17–20 | 27470 | 1 | 0 |
| | | energy 1e-4 | 0.0281 | 0.0206 | −0.0063 | −0.0004 | 0.0478 | 1–20 | 26599 | 0.968 | 0.16 |
| | | decoherence 1e-4 | 0.0281 | 0.0206 | −0.0063 | −0.0004 | 0.0478 | 1–20 | 26599 | 0.968 | 0.16 |

At the other two thresholds, in the same columns (lower, Δ none, evals /
none; decoherence's are energy's to the printed digits at 1e-3, and
within 3e-4 in lower at 1e-5):

| offset | mode, dir | energy 1e-3 | energy 1e-5 |
|---|---|---|---|
| 0 | `Vector` d | 0.5118, +0.0827, 0.727 | 0.3650, −0.0641, 0.868 |
| 0 | `Overlap` ∇ΔE | 0.3871, −0.0897, 0.769 | 0.3807, −0.0961, 0.907 |
| one width | `Vector` d | 0.4242, +0.0813, 0.794 | 0.2729, −0.0700, 0.897 |
| one width | `Overlap` ∇ΔE | 0.3017, −0.0807, 0.831 | 0.3257, −0.0567, 0.924 |
| three widths | `Vector` d | 0.0247, +0.0060, 0.952 | 0.0247, +0.0060, 0.970 |
| three widths | `Overlap` ∇ΔE | 0.0281, −0.0004, 0.968 | 0.0481, +0.0196, 0.983 |

- **Every selected row is within twice the combined standard error of its
  unselected row**, at all three thresholds and both rules (the issue's
  bar, reported, not gated; the samples are shared, so the combined error
  overstates the difference's). The largest is +0.1020 against 0.1673,
  `Vector` d at offset 0, `epsilon` 1e-4.
- **The populations are the selection's to leave alone, and they are,
  but the spread grows.** A selection keeps one block, so a run's lower
  population is near 0 or 1 after it, and the standard error rises from
  0.051 to 0.066 at offsets 0 and one width, 1.3 times: the same
  precision needs 1.7 times the samples.
- **The saving is the time after the passage.** The selections come only
  once the packet has left the intersection (the tests' t = 568 to 584),
  so in a run read out at t = 600 they save 20–27% of the evaluations at
  offsets 0 and one width and 3–5% at three widths, where few runs select
  (0.16 to 0.22 a run); a run that goes on past its passage saves the rest
  of its time at the selected size, 1 TBF in place of 10 to 20.
- **`decoherence` is almost `energy` here.** The selections fall in the
  last few tens of a.u. before the readout, so a child's `τ_D` has seldom
  come due: the two agree to the printed digits at 1e-3, and differ by
  at most 0.020 in lower (`Overlap` at offset 0, 1e-4) and 3e-4 elsewhere
  at 1e-4 and 1e-5.
- **`epsilon` 1e-5 keeps too much together** (5 to 9 TBFs at the least in
  mode `Vector`, 0.87 to 0.98 of the evaluations), and 1e-3 saves little
  more than 1e-4 (0.727 to 0.968 against 0.732 to 0.968, at most 0.014
  apart) while moving the lower population further from the unselected
  row at offsets 0 and one width in mode `Overlap` (−0.090 and −0.081
  against −0.050 and −0.024).

## Initial conditions

Measured 2026-12-24 over 38 placements of 1 to 15 members in one and two
coordinates, a member added at a time
(`cargo test --release --locked --lib -- --nocapture captured swarm_s`):

| cut | additions at which the fraction fell by over 1e-12 | largest fall |
|---|---|---|
| 1e-6 | 57 of 532 | 4.9e-5 |
| 1e-4 | 79 of 532 | 1.9e-3 |

Every fall is at a direction under the cut, and inside the bound the note
gives; with none under it the fraction does not fall. The means of position
and momentum are within `2 √(1 − f)` of the packet's spread wherever the
fraction `f` is 0.97 or more (1270 means); below that some are not, the
last at `f` = 0.926, and the note's own bound holds for all.

**Tests** (11, in `cargo test --locked`): the file round-trips bit for bit
and refuses malformed text by line; the Jacobi solver; a linear triatomic
drops five rigid modes, a bent one six; an imaginary mode is refused by
name; a sample is fixed by its seed and index; the width table and its
override. The acceptance check, `wigner_sample_has_the_harmonic_moments`:
20000 samples of a seeded random positive-definite Hessian of a bent
O–C–N–H at their unequal masses; each mode's `q` and `p` variances within 5
standard errors (`σ² √(2/(n − 1))`) of `1/(2ω)` and `ω/2`, every cross-mode
covariance within 5 standard errors (`σ_a σ_b /√n`) of zero, and every
sample's net linear and angular momentum under 1e-10. It runs in under a
second in debug. At a temperature (#6216, 2026-12-24;
`cargo test --release --locked --lib initial:: -- --nocapture` prints them),
the same molecule at 300 K, 20000 draws of seed 6216, bar 5 standard errors
(0.05), then `σ_q²` past its classical limit in units of the next term of
its expansion, `1/(12kT)`, bar 1:

| Mode | `coth(ω/2kT)` | `q` variance / closed form | `p` variance / closed form |
|---|---|---|---|
| 0 | 1.2269 | 0.98815 | 0.99952 |
| 1 | 1.1294 | 1.00469 | 0.98671 |
| 2 | 1.0734 | 0.98958 | 0.99677 |
| 3 | 1.0009 | 1.02599 | 0.99070 |
| 4 | 1.0001 | 1.00924 | 0.99136 |
| 5 | 1.0000 | 0.97356 | 1.00845 |

| `ω`, hartree | `T`, K | `(σ_q² − kT/ω²) · 12kT` |
|---|---|---|
| 1e-4 | 300 | 0.999815 |
| 1e-3 | 3000 | 0.999815 |
| 2e-2 | 1e5 | 0.999934 |
