# Ethylene at its S1/S0 intersection: the conventional PC-QD-NEVPT2 gap on loops (#4332)

This directory checks the conventional PC-QD-NEVPT2 at a real conical intersection
of its reference states. The reference is ethylene's DF-SA3-CASSCF/cc-pVDZ, with
cc-pVDZ-JKFIT and three singlets at equal weights. Every energy here was computed
by this tree's `free-breakfast` binary. All runs used one release build at
c30739dbb, CUDA, on one RTX 3080 (driver 580.126.20), in a single locked session
(`run_all.sh`).

## Result

- **CAS(2,2): no artifact above 1e-6 Eh.** The QD-NEVPT2 gap is the CASSCF cone
  scaled by about 1.13, with its apex moved by about 1e-6 bohr. On both loops, the
  QD gap's oscillation is the CASSCF's own oscillation times that factor. A
  scaled CASSCF gap plus a shifted apex fits the QD gap to within 1.0e-10 Eh on the
  0.002 Angstrom loop and 1.5e-9 Eh on the 0.02 Angstrom loop.
- **CAS(4,4), the issue's fallback: an artifact is visible.**
  - The QD gap's peak-to-peak oscillation is 4.17e-5 Eh on the 0.002 loop and
    1.00e-4 Eh on the 0.02 loop. The CASSCF gap's is 4.97e-6 and 4.39e-5 Eh.
  - Most of that is smooth. The QD-NEVPT2's own intersection is about 0.0037
    Angstrom from the CASSCF's, along −g. That puts it outside the 0.002 loop.
  - The part of the QD gap that no smooth function of the loop angle holds (a
    Fourier series to order 4) is **3.5e-7 Eh on the 0.002 loop and 7.9e-6 Eh on
    the 0.02 loop**. The CASSCF gap's is 1.4e-8 and 8.5e-8 Eh.
  - This roughness comes from the PC cut, not from the theory's non-invariance
    under rotations of the reference states. In the Sir class, the number of
    metric modes dropped changes from point to point:
    - 6 different dropped-count sets on the 0.002 loop and 7 on the 0.02 loop
      (CAS(2,2): one set on every geometry).
    - On the 0.02 loop, root 1's correlation energy has a spike of about +5e-6 Eh
      at 60° and at 255°. Those are the points where its Sir dropped count goes
      from 1 to 2 (loop points 03→04 and 16→17).

| | CAS(2,2) loop 0.002 Å | CAS(2,2) loop 0.02 Å | CAS(4,4) loop 0.002 Å | CAS(4,4) loop 0.02 Å |
|---|---|---|---|---|
| CASSCF gap, min–max (Eh) | 1.378e-5 – 1.382e-5 | 1.340e-4 – 1.386e-4 | 1.569e-5 – 2.066e-5 | 1.600e-4 – 2.039e-4 |
| QD-NEVPT2 gap, min–max (Eh) | 1.543e-5 – 1.549e-5 | 1.501e-4 – 1.552e-4 | 1.831e-5 – 6.005e-5 | 1.611e-4 – 2.614e-4 |
| CASSCF gap oscillation (Eh) | 4.29e-8 | 4.56e-6 | 4.97e-6 | 4.39e-5 |
| **QD gap oscillation (Eh)** | **5.73e-8** | **5.15e-6** | **4.17e-5** | **1.00e-4** |
| CASSCF gap, non-smooth part (Eh) | 1.5e-11 | 1.1e-8 | 1.4e-8 | 8.5e-8 |
| **QD gap, non-smooth part (Eh)** | **1.8e-11** | **1.3e-8** | **3.5e-7** | **7.9e-6** |
| Sir dropped-count sets over the loop | 1 | 1 | 6 | 7 |

"Oscillation" is the gap's maximum minus its minimum around the loop. "Non-smooth
part" is the peak-to-peak of what is left after fitting the gap with a Fourier
series to order 4 in the loop angle. Both, and each root's correlation energy
(H_eff's diagonal minus the CASSCF energy) treated the same way, are in
`tables/summary.json` and `cas44/tables/summary.json`.

### The cuts

Each cut has 21 points from −0.02 to +0.02 Angstrom along x (g) and along y (h).
The plots are `plots/cut{g,h}.svg` and `cas44/plots/cut{g,h}.svg`.

- **CAS(2,2):** both gaps are V shapes through the point. At the point, the QD
  gap is 5.9e-9 Eh and the CASSCF gap is 5.8e-12 Eh.
- **CAS(4,4):**
  - At the CASSCF point, the QD gap is 3.91e-5 Eh. The QD V on the g cut is
    displaced: its smallest sampled gap is 2.8e-6 Eh, at t = −0.004 Angstrom.
    H_eff's diagonal difference changes sign between −0.004 and −0.002.
  - On the h cut, the QD gap never falls below 3.9e-5 Eh, because its
    intersection lies off that line.
  - Neither cut shows a cusp apart from the cone itself. The roughness is what
    the loops show.

## The point and the plane

- **CAS(2,2).** `tests/data/ethylene_meci856.xyz` is confirmed as it is, with no
  step taken.
  - The S1–S0 gap is **6.1e-12 Eh**. E(S0) = E(S1) = −77.891603687 Eh and
    E(S2) = −77.841840248 Eh.
  - |g| = 3.652e-3 Eh/bohr and |h| = 1.826e-3 Eh/bohr, which is a near-circular
    cone (|g| ≈ 2|h|).
  - `meci.xyz` is that point. `plane.json` holds g, h and the orthonormal x and y.
  - At a gap of 1e-11, the two roots are degenerate. The solver's rotation of them
    picks which vectors in the plane come out as g and h. A repeat of the whole
    set gave the same plane, rotated by 0.09°.
- **CAS(4,4).** Each step's CASSCF starts from the previous accepted step's.
  - Starting from the CAS(2,2) point, the gap is 5.1e-3 Eh. Two Newton steps
    along g, dR = −gap·g/|g|², bring it to 1.5e-4 Eh and then **9.3e-7 Eh**.
  - At that point E(S0) = −77.902525466 Eh and E(S2) = −77.858133973 Eh.
  - |g| = 4.412e-3 Eh/bohr and |h| = 2.727e-3 Eh/bohr.
  - This point is an intersection only: the steps closed the gap and did not
    minimise the energy along the seam. It is `cas44/meci.xyz`, with
    `cas44/plane.json`.
- **g and h.**
  - g is root 1's analytic gradient minus root 0's (`[gradient] root = 0 / 1`).
  - h is the coupling times the gap, `[nac] states = [0, 1]` with
    `mult_ediff = true`.
  - y is h with its part along g removed, then normalised.
  - Displacements are in Cartesian Angstrom along the unit vectors over all 18
    coordinates, with no mass weighting.
- **The loops** have 24 points, at R0 + r (cos θ x + sin θ y) for r = 0.002 and
  0.02 Angstrom.

## How it was run

Every point is one `free-breakfast` run of `[nevpt2] contraction = "pc"`,
`quasi_degenerate = true` and `frozen_core = false`, over `[casscf] nroots = 3`.
The weights are equal (the default), with `conv_tol_grad = 1e-8`. The CASSCF
starts from the intersection point's own CASSCF (`[casscf] start = "input"`,
`input` that point's gradient run). That keeps every geometry on one solution:
in a first pass at CAS(4,4) where each geometry started from its own RHF, the
CASSCF landed on different solutions from step to step. A run takes about 1 s on
the 3080, and the whole set took two minutes.

```bash
cmake --preset cuda && cmake --build --preset cuda -j 8
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked -j 8 -p fb-steps --bin free-breakfast
bash -c 'source devtools/lib.sh && with_gpu_card cuda \
    experimental/invariant_nevpt2/systems/ethylene_meci/run_all.sh'
```

`run_all.sh` calls `driver.py` (`uv run --frozen --group tools python`) for
`close`, `geoms`, `sweep` and `tables`, first for CAS(2,2) and then for CAS(4,4).

## Files

| Path | What |
|---|---|
| `driver.py` | The closing steps, the plane, the geometries, the sweep, the tables and the plots. The plots are plain SVG because the lock carries no plotting library |
| `run_all.sh` | The whole set, in order |
| `meci.xyz`, `plane.json` | The CAS(2,2) point: its energies, g, h, x, y and the closing history |
| `geoms/` | Every geometry: `close*`, `loop0.002_*`, `loop0.02_*`, `cutg_*` and `cuth_*` |
| `runs/*.toml` | Each run's config, as it ran. The output directories and logs are not committed |
| `tables/*.csv` | Per point: the CASSCF energies, the QD energies, both S1–S0 gaps, H_eff by rows (over the CASSCF roots) and each root's Sir dropped count |
| `tables/summary.json` | The per-loop and per-cut figures above |
| `plots/*.svg` | Both gaps around each loop and along each cut |
| `cas44/` | The same files for CAS(4,4) |
