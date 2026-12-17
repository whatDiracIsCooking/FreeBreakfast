# Root 1's spike on ethylene's CAS(4,4) loop: a Sir mode the cut drops carries 8.5e-6 Eh (#4353)

#4332 measured root 1's PC-QD correlation energy on the 0.02 Å loop
(`../cas44/tables/loop0.02.csv`). It spikes by about +5e-6 Eh at loop points
04 (60°) and 17 (255°), which are exactly where root 1's Sir dropped count goes
from 1 to 2. `docs/nevpt2/nevpt2.tex` ("PC's metric cut") said that a mode
crossing the cut costs "a step of that mode's size (under 1e-9 Eh where
measured)".

## Finding

The cause is the issue's first option: **a mode at the cut whose contribution does
not vanish with σ**. On this state the note's assumption β² ∝ σ fails.

- **The mode.** Root 1's Sir metric has one mode with λ ≈ 0.74, β² ≈ 1.3e-4
  and least λ + Δ ≈ 1.50. Its step, the root's Sir C₁₁ with the cut moved from
  just under the mode to just over it, is 8.4e-6 to 8.5e-6 Eh. Those
  quantities are the same at all four points. Its metric eigenvalue is not:
  σ/σ₁ is 4.1e-11 at 03, 2.4e-15 at 04, 3.1e-11 at 16 and 3.1e-14 at 17.
- **Why it spikes.** At 04 and 17 the mode falls under the cut (1.26e-13 of the
  largest eigenvalue), and the energy loses its 8.5e-6 Eh. Neighbouring points
  keep it. That is the spike.
- **The other near-null modes.** Root 1's Sir has two or three more modes
  between 1e-15 and 1e-11. They cost 6e-10 to 4e-9 each when dropped, which is
  what the docs expected.
- **Not a near-intruder, not the CI.** No denominator of the mode is under 1.47.
  The CASSCF converged to |g| 1e-12 (`conv_tol_grad` 1e-11, against the loop's
  1e-8) gives the same spectrum and the same C₁₁ to 4e-12. PySCF's CASCI over
  the tree's orbitals, whose roots are exact eigenstates (CI residual ~3e-14),
  gives the same spectrum and C₁₁ as the tree.
- **The tree's code is right.** The generator's `pc_qd` over the tree's own
  SA-CASSCF orbitals (`cut.py --tree`) reproduces the tree's spectrum and
  dropped counts. It also reproduces the tree's C₁₁ to the 10 digits printed,
  at every `PC_TAU`.
- **It is a property of the tree's SA-CASSCF solution.** The generator's own
  SA-CASSCF from the RHF (`cut.py`, no `--tree`) lands on another solution,
  1.7e-3 Eh lower per root. Its root 1 Sir has one exact null (~1e-17) and its
  next mode at 2e-10 to 1e-8, and every kept near-null mode costs 3e-9 to 7e-9
  when dropped. So **PySCF's own state does not reproduce the count change**:
  the dropped count is 1 at all four points for every `PC_TAU` from 1e-13 to
  1e-10.

The mode behaves like an exact null direction of S that K does not
annihilate. Its σ is set by the state's numerics, from 1e-15 to 1e-11 between
points 0.005 Å apart. Through K it mixes into the kept span, so its share is
finite however small σ is. Whether the cut keeps it is then effectively chance.

## Tables

The tree's points were run on the gfx1200 (HIP) with a release build at
27c1c461d (#4375's branch; its only change is the index reversal's home)
and an uncommitted probe that prints the Sir spectrum. `FB_PROBE_FLOOR`
raises the relative cut, as the generator's `PC_TAU` does. The chain is
`../cas44/runs/close{0,1,2}.grad0.toml`, then `loop0.02_<p>.energy.toml`. The
table gives root 1's Sir spectrum, σ/σ₁ over its smallest five, and its E_corr.

| point | σ/σ₁ (smallest five) | dropped | E_corr₁ at cut 1.26e-13 | 1e-12 | 1e-11 | 1e-10 | `conv_tol_grad` 1e-11 |
|---|---|---|---|---|---|---|---|
| 03 | −2.4e-17, 2.2e-13, 1.05e-11, 4.1e-11, 4.1e-10 | 1 | −0.2398805072 | −…5035 | −…5035 | **−0.2398720434** | −0.2398805072 |
| 04 | −1.4e-17, 4.8e-15, 1.49e-13, 1.73e-13, 5.8e-10 | 2 | −0.2398381697 | −…1691 | −…1691 | −…1691 | −0.2398381697 |
| 16 | −1.3e-17, 2.3e-13, 8.4e-12, 3.1e-11, 1.0e-9 | 1 | −0.2396577037 | −…6999 | −…6990 | **−0.2396492649** | −0.2396577037 |
| 17 | −4.5e-18, 3.1e-14, 2.4e-13, 3.4e-13, 9.7e-10 | 2 | −0.2396925438 | −…5428 | −…5428 | −…5428 | −0.2396925438 |

The cut's dependence is a step of 8.46e-6 / 8.43e-6 Eh where the threshold
passes the carrying mode (03 and 16, at 1e-10). Every other move is under 4e-9.
At 04 and 17 the mode is already dropped, so nothing moves.

| at the default cut / at a raised floor of 1e-9 | 01 | 02 | 03 | 04 | 05 | 06 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| root 1, floor 0 minus floor 1e-9 (Eh) | −8.6e-6 | −8.5e-6 | −8.5e-6 | **−9e-10** | −8.5e-6 | −8.5e-6 | −8.4e-6 | −8.4e-6 | −8.4e-6 | **−1.5e-9** | −8.5e-6 | −8.5e-6 |

The second difference of E_corr₁ along points 02–05 is +1.8e-5, −9.6e-6 and
+1.3e-5 at the default cut, and +9.3e-6, +7.3e-6 and +4.4e-6 at a 1e-9 floor.
Along 15–18 it is +2.1e-6, −2.0e-5 and +8.7e-6 at the default cut, and −6.3e-6,
−3.2e-6 and +2.2e-7 at the floor. The raised floor makes both stretches smooth.

The generator over the tree's states (`cut.py --tree`, `cut_tree.json`): root 1's
carrying mode on either side of each crossing.

| point | σ/σ₁ | kept | λ | β² | least λ + Δ | step when dropped (Eh) |
|---|---|---|---|---|---|---|
| 03 | 4.14e-11 | yes | 0.743 | 1.27e-4 | 1.50 | 8.46e-6 |
| 04 | 2.39e-15 | no | 0.694 | 1.43e-4 | 1.45 | (dropped) |
| 16 | 3.09e-11 | yes | 0.745 | 1.27e-4 | 1.51 | 8.43e-6 |
| 17 | 3.12e-14 | no | 0.737 | 1.29e-4 | 1.50 | (dropped) |

The generator's own solution (`cut.py`, `cut.json`): root 1's Sir.

| point | σ/σ₁ near the cut | dropped at `PC_TAU` 1e-13 … 1e-10 | kept near modes: step when dropped (Eh) | CI residual |
|---|---|---|---|---|
| 03 | −3.4e-17, 9.6e-9 | 1, 1, 1, 1 | 5.7e-9 | 3.1e-14 |
| 04 | 3.8e-17, 9.9e-9 | 1, 1, 1, 1 | 5.0e-9 | 2.3e-14 |
| 16 | 1.8e-17, 2.2e-10, 9.0e-9 | 1, 1, 1, 1 | 5.9e-9, 7.0e-9 | 1.8e-14 |
| 17 | 2.2e-17, 6.7e-9 | 1, 1, 1, 1 | 3.0e-9 | 3.9e-14 |

## Commands

From the repository root, on the host. Each point takes about 60 s of CPU.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \
        experimental/invariant_nevpt2/systems/ethylene_meci/cut/cut.py
    OMP_NUM_THREADS=8 uv run --frozen --group tools python \
        experimental/invariant_nevpt2/systems/ethylene_meci/cut/cut.py --tree RUNS

`RUNS` holds the tree's `loop0.02_<p>.energy/` outputs. These are the
`free-breakfast` runs of `../cas44/runs/` (chain `close0` → `close2` → the loop
points, all with `input` carried). The cut sweep on the tree used a probe build
of `mcscf/gpu/src/nevpt2/pc.rs`. That probe is not committed: `relative_cut`
takes `max(…, FB_PROBE_FLOOR)`, and the Sir solve prints σ/σ₁.
