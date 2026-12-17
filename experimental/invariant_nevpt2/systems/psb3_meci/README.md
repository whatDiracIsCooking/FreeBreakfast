# PSB3 at its S1/S0 CASSCF intersection: the conventional PC-QD-NEVPT2's artifact (#4354)

This directory is the positive control for #4331. It measures the conventional
PC-QD-NEVPT2 around a real conical intersection of its reference states in a
system where the theory's type-II (rotation) artifact is documented. That system
is PSB3, penta-2,4-dieniminium (charge +1), near its CASSCF intersection (Park
2020, Fig. 6b).

The reference is DF-SA3-CASSCF(6,6)/cc-pVDZ with cc-pVDZ-JKFIT, over the π space,
with three singlets at equal weights. Every energy here is from this tree's
`free-breakfast` binary: one release build at ce5649b05, HIP, on one AMD Radeon
RX 9060 XT (gfx1200). The method and the driver are #4332's
(`../ethylene_meci/driver.py --system psb3`).

The issue asks for CUDA. These runs used the gfx1200 because the 3080 was taken
(the nightly, then another pool's run). The issue's actual requirement is that
every point comes from one build and one card, and that holds.

## Result

**An artifact far above 1e-6 Eh.** `../fit.py` fits both loops jointly with
smooth functions of position. The QD misfit on the 0.002 Å loop is about 1e-4
Eh, 10⁴ to 10⁵ times the CASSCF's:

| | ethylene CAS(2,2) | ethylene CAS(4,4) | **PSB3 CAS(6,6)** |
|---|---|---|---|
| S0+S1, cubic: CASSCF misfit, 0.002 Å / 0.02 Å loop (Eh) | 2.5e-12 / 1.7e-11 | 5.9e-10 / 1.6e-9 | 1.5e-9 / 2.9e-8 |
| S0+S1, cubic: **QD misfit**, 0.002 / 0.02 (Eh) | 3.1e-12 / 2.2e-11 | 1.4e-8 / 6.2e-6 | **1.2e-4 / 8.0e-6** |
| gap, cone with a free apex: CASSCF misfit, 0.002 / 0.02 (Eh) | 1.7e-7 / 2.0e-8 | 2.3e-7 / 1.4e-7 | 7.0e-8 / 2.2e-8 |
| gap, cone: **QD misfit**, 0.002 / 0.02 (Eh) | 1.9e-7 / 2.2e-8 | 9.4e-7 / 5.6e-6 | **1.3e-4 / 2.2e-5** |
| the measure, QD over CASSCF on the 0.002 loop: sum / gap | 1.2 / 1.1 | 24 / 4.1 | **7.9e4 / 1.9e3** |

- **Ethylene reproduces #4354's numbers.** The CAS(4,4) figures match the issue's
  to two digits: 1.4e-8, 5.9e-10, 9.4e-7 and 2.3e-7, and about 6e-6 on the
  0.02 Å loop. At CAS(2,2) the sum is smooth to 1e-12, as the issue says. The
  gap's cone fit leaves 1.7e-7 Eh on the small loop for both theories alike, a
  near-constant offset (peak-to-peak 5e-9), which is the fit's own floor there.
- **At PSB3 the residual is a rotation artifact, not the PC cut.** On the 0.002 Å
  loop:
  - The sum's residual is a smooth cos 2θ, amplitude 1.1e-4 Eh. It follows the
    QD mixing angle of the reference pair, ½ atan2(2 H₀₁, H₁₁ − H₀₀), which
    turns through 180° around the loop.
  - The Sir class's dropped count is (1, 1) for roots 0 and 1 at every point, so
    no cut spike enters (#4353's mechanism at ethylene).
  - Each of roots 0 and 1's correlation energy has 2.5e-5 Eh that a 4th-order
    Fourier series in the loop angle does not hold. Root 2's is 2e-10.
- **The QD states are far from degenerate at the CASSCF point.** The QD gap is
  4.9e-2 Eh (1.33 eV) at the point and 4.69e-2 to 5.09e-2 Eh on the 0.02 Å loop.
  That is the differential correlation of about 1 eV the issue expects.
- **What the result decides.** The artifact is above 1e-6 Eh, so #4331's step 1
  takes PSB3's point, loops and cuts as its reference degeneracy, with ethylene
  quoted as the null.

The per-loop and per-cut figures are in `tables/summary.json`:

| | loop 0.002 Å | loop 0.02 Å | cut g | cut h |
|---|---|---|---|---|
| CASSCF gap, min–max (Eh) | 3.04e-4 – 3.27e-4 | 3.01e-3 – 3.30e-3 | 4.7e-7 – 3.17e-3 | 4.7e-7 – 3.18e-3 |
| QD-NEVPT2 gap, min–max (Eh) | 4.839e-2 – 4.907e-2 | 4.686e-2 – 5.088e-2 | 4.689e-2 – 5.088e-2 | 4.861e-2 – 4.887e-2 |
| CASSCF gap, non-smooth part (Eh) | 8.0e-9 | 4.8e-7 | | |
| QD gap, non-smooth part (Eh) | 1.9e-5 | 2.1e-5 | | |
| dropped-count sets (every class, three roots) | 21 | 24 | 4 | 9 |

"Non-smooth part" is #4332's measure: the peak-to-peak of what is left after a
4th-order Fourier fit in the loop angle. The dropped-count sets are counted over
every class and all three roots. On the 0.002 Å loop roots 0 and 1 keep Sir's
count, and the sets differ elsewhere. The plots are `plots/*.svg`.

## The point

- **Start.** Park's QD-NEVPT2/cc-pVDZ 13–14 intersection, transcribed from his
  supporting information (J. W. Park, J. Chem. Theory Comput. 16, 326 (2020),
  doi:10.1021/acs.jctc.9b00919, SI p. S10, where the coordinates are in bohr).
  It is `park_13_14.xyz`, in Å. There the tree's CASSCF S1–S0 gap is 6.03e-2 Eh.
- **Closing.** Five Newton steps along g, dR = −gap·g/|g|², each step's CASSCF
  started from the last accepted step's. The gap went 6.03e-2 → 1.30e-2 →
  1.20e-3 → 9.4e-5 → 6.8e-6 → **4.73e-7 Eh**. No step overshot, so no cap was
  needed.
  - The point moved 0.27 Å RMS from Park's, 0.15 Å at most on one atom.
  - E(S0) = −248.091925963 Eh and E(S2) = −247.967999630 Eh.
  - |g| = 8.297e-2 Eh/bohr and |h| = 4.205e-2 Eh/bohr, with g·h/(|g||h|) = 0.071.
  - The point is `meci.xyz` and its plane is `plane.json`. The closing history is
    in `plane.json`.
- **The plane.** It is made as #4332's: g is root 1's analytic gradient less root
  0's, and h is the coupling times the gap (`mult_ediff`). The loops have 24
  points of radius 0.002 and 0.02 Å. Each cut has 21 points over ±0.02 Å along
  x (g) and along y (h).
- **Acceptance.** The gap at the point is 4.7e-7 Eh, under 1e-6. The 0.002 Å
  loop's CASSCF gap is at least 3.04e-4 Eh, 640 times the point's.

## The active space

`pi.py` reports two things for the active natural orbitals of the
state-averaged 1-RDM:

- **Natural occupations.**
- **π weight.** Each orbital's Mulliken population on the six heavy atoms' p
  functions along each atom's local normal, over its whole population. For
  contrast, the highest core orbital and the lowest virtual score about 0.005.

| Geometry | Natural occupations | π weights |
|---|---|---|
| Park's 13–14 (close0) | 1.9617 1.6941 1.3235 0.7698 0.2056 0.0451 | 0.976 0.963 0.933 0.900 0.932 0.971 |
| the point (close5) | 1.9635 1.7087 1.3204 0.7523 0.2057 0.0493 | 0.978 0.972 0.937 0.916 0.942 0.938 |
| loop 0.002, least CASSCF gap (21) | 1.9635 1.7087 1.3204 0.7523 0.2058 0.0494 | 0.978 0.972 0.937 0.916 0.943 0.938 |
| loop 0.002, largest (03) | 1.9634 1.7087 1.3204 0.7523 0.2057 0.0494 | 0.978 0.972 0.937 0.916 0.943 0.938 |
| loop 0.02, least (21) | 1.9631 1.7089 1.3203 0.7517 0.2061 0.0498 | 0.978 0.972 0.938 0.918 0.943 0.940 |
| loop 0.02, largest (15) | 1.9641 1.7089 1.3204 0.7519 0.2059 0.0488 | 0.977 0.971 0.935 0.914 0.941 0.937 |

Every closing step's active orbitals have π weights of 0.90 to 0.98. The default
active space (the six frontier orbitals of the SCF) is the π space here, so no
`active` key is set.

## How it was run

Every point is one `free-breakfast` run: `[nevpt2] contraction = "pc"`,
`quasi_degenerate = true` and `frozen_core = false`, over `[casscf] nroots = 3`
at equal weights, with `conv_tol_grad = 1e-8`. Each CASSCF starts from the
point's own (`[casscf] start = "input"`).

Timings on the gfx1200:
- A point of the sweep: about 3.4 s.
- A gradient: about 5 s.
- The first run, from RHF with no start: 44 s.

The whole set ran in short holds of the card's lock, one per command of
`run_all.sh`.

```bash
cmake --preset hip && cmake --build --preset hip -j 8
FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked -j 8 -p fb-steps --bin free-breakfast
experimental/invariant_nevpt2/systems/psb3_meci/run_all.sh
```

## Files

| Path | What |
|---|---|
| `park_13_14.xyz` | The start: Park's 13–14 intersection, in Å |
| `meci.xyz`, `plane.json` | The CASSCF point: its energies, g, h, x, y and the closing history |
| `pi.py` | The active space's natural occupations and π weights at a run |
| `run_all.sh` | The whole set, in order |
| `geoms/` | Every geometry: `close*`, `loop0.002_*`, `loop0.02_*`, `cutg_*` and `cuth_*` |
| `runs/*.toml` | Each run's config, as it ran. The output directories and logs are not committed |
| `tables/*.csv`, `tables/summary.json` | As #4332's |
| `plots/*.svg` | Both gaps around each loop and along each cut |
| `../fit.py` | The artifact's measure over any system's loop tables |
