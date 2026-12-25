# SCF: what was measured

The measurements [`programming_model.md`](../programming_model.md)'s
SCF options, paths and stability check rest on, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as the page carried it on 2026-12-21 at 1f54c97,
its card named in it; its run's own date is not in this history.

## EDIIS: the defaults and the turns

The two defaults are the sweep's choice below: of nine
pairs, `cdiis_below` 1e-5 to 1e-3 by `ediis_above` 1e-2 to 1, every
one reaches the same solution on every hard case, and this pair takes
the fewest J/K passes over them. Water and benzene from SAD
converge to the default loop's energy in 11 and 11 turns against 11
(GH200, `ediis_converges_to_the_default_loops_energy`), and gly10 in 20
against 19. The case it is for:
F2 stretched to 3.0 Å, where the default loop converges in 15 turns to
an RHF solution 24 mEh above the one the option reaches in 10
(`ediis_finds_stretched_f2s_lower_solution`). Ethylene at #865's MECI
geometry takes 52 turns, as the default loop does; at the papers'
thresholds it took 61, a difference made in the loop's tail, where the
blend is CDIIS's: both loops stall at `‖e‖ ≈ 1.3e-6`, 1.5e-7 Eh above
the minimum along a soft mode (the orbital Hessian's lowest eigenvalue
3.4e-6 Eh), until the DIIS subspace turns singular and restarts, and
then wander 30 to 40 turns with `‖e‖` up to 6e-3, where the EDIIS
weight is at most 0.06. Over the sweep's nine pairs ethylene takes 52
to 67 turns with no trend in either threshold: the count is the
wander's, not the blend's.

## GDM: the turns

On the GH200, cc-pVDZ over cc-pVDZ-JKFIT from SAD: water
converges in 13 turns under either against the default's 11, benzene in
12 against 11 (`gdm_converges_to_the_default_loops_energy`); ethylene
at #865's MECI geometry in 37 under `"diis+gdm"` against the default's
52, and F2 at 3.0 Å in 17
(`diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2`).

## TRAH: the turns

On the GH200, cc-pVDZ over cc-pVDZ-JKFIT from SAD
(`trah_converges_to_the_default_loops_energy`): water in 10 Fock
builds, 8 macro-iterations and 33 J/K passes under `"trah"` (12, 6 and
28 under `"diis+trah"`) against the default's 11 builds; benzene in 9,
7 and 27 (11, 5 and 23) against 11. Ethylene at #865's MECI geometry
converges under `"trah"` in 30 builds, 21 macro-iterations and 118
passes, and F2 at 3.0 Å in 10, 8 and 27 to the lower solution, whose
orbital Hessian has no negative eigenvalue
(`trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2`).

## The follow: the cases

On the GH200, cc-pVDZ over cc-pVDZ-JKFIT, F2 at 3.0 Å from SAD under the
default accelerator reaches `"ediis+cdiis"`'s solution
(`following_stretched_f2s_instability_reaches_ediiss_energy`), and
water makes no follow (`water_with_the_follow_makes_none`).

## Which path for which case

`tools/scf_hard_cases.py` runs every
path over the hard cases through the release binary, cc-pVDZ over
cc-pVDZ-JKFIT from SAD, every other key at its default and `[scf.stability]`
after the SCF, and prints the table below (one GH200, CUDA; wall times
are this card's, the loop's from the guess's factor to convergence).
Turns are Fock builds; TRAH's macro-iterations and the follows are in
brackets, and the J/K passes count every product (a follow's and TRAH's
Davidson included). The cases: `tests/data`'s water, benzene, gly10,
F2, N2 and C2 stretched to 3.0 Å, and ethylene at #865's MECI geometry.

| case | path | turns | J/K passes | SCF s | E (Eh) | lowest λ |
|---|---|---|---|---|---|---|
| water | cdiis | 11 | 11 | 0.01 | -76.026751141 | +3.50e-01 stable |
| water | ediis+cdiis | 11 | 11 | 0.07 | -76.026751141 | +3.50e-01 stable |
| water | gdm | 13 | 13 | 0.02 | -76.026751141 | +3.50e-01 stable |
| water | diis+gdm | 13 | 13 | 0.02 | -76.026751141 | +3.50e-01 stable |
| water | trah | 10 (8 macro) | 33 | 0.03 | -76.026751141 | +3.50e-01 stable |
| water | diis+trah | 12 (6 macro) | 28 | 0.02 | -76.026751141 | +3.50e-01 stable |
| water | cdiis+follow | 11 | 47 | 0.02 | -76.026751141 | +3.50e-01 stable |
| benzene | cdiis | 11 | 11 | 0.03 | -230.721729271 | +1.74e-01 stable |
| benzene | ediis+cdiis | 11 | 11 | 0.10 | -230.721729271 | +1.74e-01 stable |
| benzene | gdm | 12 | 12 | 0.04 | -230.721729271 | +1.74e-01 stable |
| benzene | diis+gdm | 12 | 12 | 0.04 | -230.721729271 | +1.74e-01 stable |
| benzene | trah | 9 (7 macro) | 27 | 0.05 | -230.721729271 | +1.74e-01 stable |
| benzene | diis+trah | 11 (5 macro) | 23 | 0.05 | -230.721729271 | +1.74e-01 stable |
| benzene | cdiis+follow | 11 | 47 | 0.05 | -230.721729271 | +1.74e-01 stable |
| gly10 | cdiis | 19 | 19 | 1.81 | -2144.284111689 | +2.42e-01 stable |
| gly10 | ediis+cdiis | 20 | 20 | 1.97 | -2144.284111689 | +2.42e-01 stable |
| gly10 | gdm | 18 | 18 | 3.78 | -2144.284111689 | +2.42e-01 stable |
| gly10 | diis+gdm | 19 | 19 | 1.88 | -2144.284111689 | +2.42e-01 stable |
| gly10 | trah | 14 (12 macro) | 49 | 5.49 | -2144.284111689 | +2.42e-01 stable |
| gly10 | diis+trah | 16 (7 macro) | 37 | 4.27 | -2144.284111689 | +2.42e-01 stable |
| gly10 | cdiis+follow | 19 | 271 | 44.29 | -2144.284111689 | +2.42e-01 stable |
| f2 | cdiis | 15 | 15 | 0.02 | -198.380349697 | -1.16e-02 unstable |
| f2 | ediis+cdiis | 10 | 10 | 0.11 | -198.404167576 | +1.19e-02 stable |
| f2 | gdm | 10 | 10 | 0.02 | -198.404167576 | +1.19e-02 stable |
| f2 | diis+gdm | 17 | 17 | 0.02 | -198.380349697 | -1.16e-02 unstable |
| f2 | trah | 10 (8 macro) | 27 | 0.05 | -198.404167576 | +1.19e-02 stable |
| f2 | diis+trah | 15 (5 macro) | 28 | 0.07 | -198.380349697 | -1.16e-02 unstable |
| f2 | cdiis+follow | 45 (1 follow) | 93 | 0.05 | -198.404167576 | +1.19e-02 stable |
| ethylene | cdiis | 52 | 52 | 0.06 | -77.867545824 | +3.44e-06 stable |
| ethylene | ediis+cdiis | 52 | 52 | 0.17 | -77.867545824 | +3.44e-06 stable |
| ethylene | gdm | 37 | 37 | 0.07 | -77.867545824 | +3.44e-06 stable |
| ethylene | diis+gdm | 37 | 37 | 0.10 | -77.867545824 | +3.44e-06 stable |
| ethylene | trah | 30 (21 macro) | 118 | 0.08 | -77.867545824 | +3.44e-06 stable |
| ethylene | diis+trah | 32 (19 macro) | 114 | 0.08 | -77.867545824 | +3.44e-06 stable |
| ethylene | cdiis+follow | 52 | 84 | 0.07 | -77.867545824 | +3.44e-06 stable |
| n2 | cdiis | 11 | 11 | 0.01 | -107.994041490 | -3.12e-01 unstable |
| n2 | ediis+cdiis | 11 | 11 | 0.08 | -107.994041490 | -3.12e-01 unstable |
| n2 | gdm | 13 | 13 | 0.02 | -107.994041490 | -3.12e-01 unstable |
| n2 | diis+gdm | 12 | 12 | 0.02 | -107.994041490 | -3.12e-01 unstable |
| n2 | trah | 9 (7 macro) | 29 | 0.04 | -107.994041490 | -3.12e-01 unstable |
| n2 | diis+trah | 11 (5 macro) | 24 | 0.13 | -107.994041490 | -3.12e-01 unstable |
| n2 | cdiis+follow | 25 (1 follow) | 104 | 0.05 | -108.310026029 | +1.08e-10 stable |
| c2 | cdiis | 10 | 10 | 0.01 | -75.054252564 | -1.69e-01 unstable |
| c2 | ediis+cdiis | 9 | 9 | 0.07 | -75.054252564 | -1.69e-01 unstable |
| c2 | gdm | 10 | 10 | 0.02 | -75.054252564 | -1.69e-01 unstable |
| c2 | diis+gdm | 10 | 10 | 0.02 | -75.054252564 | -1.69e-01 unstable |
| c2 | trah | 9 (7 macro) | 26 | 0.02 | -75.054252564 | -1.69e-01 unstable |
| c2 | diis+trah | 10 (4 macro) | 19 | 0.02 | -75.054252564 | -1.69e-01 unstable |
| c2 | cdiis+follow | 59 (2 follows) | 143 | 0.07 | -75.198574425 | +7.30e-10 stable |

What it recommends, the defaults unchanged (`algorithm` and
`accelerator` are the user's to change):
- **A well-behaved closed shell** (water, benzene, gly10): the default
  `"cdiis"`. Every path reaches the same solution; GDM costs a turn or
  two, `"ediis+cdiis"` up to one and a few ms a turn for its solve, and
  TRAH about two to three times the passes.
- **A soft mode** (ethylene at the MECI, the orbital Hessian's lowest
  eigenvalue 3.4e-6 Eh): `"diis+gdm"`, 37 passes against DIIS's 52 by
  either accelerator; TRAH takes the fewest builds, 30, but 118 passes.
- **More than one RHF solution** (the stretched bonds): a first-order
  path converges to whichever stationary point its start leads to, so
  only `follow_instability` is sure of a minimum. On F2 `"ediis+cdiis"`,
  `"gdm"` and `"trah"` reach the lower one directly, in 10 builds; on N2
  and C2 every other path from SAD lands on one saddle point
  (lowest Ritz values −0.31 and −0.17 Eh, upper bounds the check stops
  at under `−tolerance`) and only the follow reaches the
  minimum, 316 and 144 mEh lower. Where the lowest RHF solution matters,
  turn the follow on; `"ediis+cdiis"` alone is not enough.
- **gly10's stability check** converges its one default root in 63
  Davidson iterations (stable, +0.242 Eh); its next roots are a band
  within 0.9 mEh that three asked-for roots did not converge in 100
  (#2502). The follow's Davidson costs it 252 J/K passes, 30 s, after a
  1.8 s loop. The followed N2 and C2 solutions keep a zero mode (+1e-10
  and +7e-10 Eh), under the tolerance. One gly10 `trah` run printed no
  stamped converged line, so its loop time is "—".

## One clique path against a replicated turn

`[scf] replicated`, which
ran that work on every GPU from each one's own S, H, X and guess and
all-reduced the sums onto every GPU, was removed (#2092): #2003
measured it no faster. Per-turn stage times, two RTX A6000s,
`[scf] stage_sync` (now `sync_stages`), the J/K sums reduced as one
matrix:

| ms a turn | broadcast | reduce / all-reduce | fock | diis | eigensolve | publish | jk |
|---|---|---|---|---|---|---|---|
| gly10, no-peer pair [0,2], gpu0 path | 0.2–0.3 | 9.5–11.1 | 7.6 | 1.7 | 30 | 8 | ~1395 |
| gly10, no-peer pair [0,2], replicated | 0 | 9.3–12.0 | 8.2 | 1.7 | 30 | 8 | ~1400 |
| gly20, NVLink pair [0,1], gpu0 path | 0.4 | 2.7 | 47.7 | 8.2 | 114 | 6.3 | ~15240 |
| gly20, NVLink pair [0,1], replicated | 0 | 2.6–3.0 | 48 | 8.2 | 114 | 6.4 | ~15205 |

The only transfer it removed was the factor's broadcast, 0.2 to 0.4 ms
a turn; the all-reduce costs what the reduce does, both latency-bound
at these sizes; the work after the pass was duplicated on every GPU,
not divided; and every GPU held the SCF's and the orthogonalizer's
scratch, about 1.2 GiB at gly30, rows of B a partly resident run could
not keep. What would pay is dividing the work after the pass, a
distributed eigensolve where its n³ grows or fewer collectives a turn,
each its own issue.

## The fp32 pass's floor and what it bought

The bar is set above
the fp32 pass's floor in `‖e‖`, measured with the fp32 passes alone
(the bar out of reach; cc-pVDZ over cc-pVDZ-JKFIT, SAD start, an RTX
3080, release, one run each):

| Molecule | AOs | Rows of B resident | `‖e‖` at the floor | First `‖e‖` < 1e-3 | Largest \|ΔE\| a turn, at the floor |
|---|---|---|---|---|---|
| water | 24 | 116 of 116 | 4e-6 to 1.5e-5 | iteration 5 | 5e-6 Eh |
| benzene | 114 | 558 of 558 | 2.6e-4 to 3.8e-4 | 6 | 1.4e-5 Eh |
| gly5 | 379 | 1861 of 1861 | 2.1e-4 to 3.1e-4 | 9 | 5e-5 Eh |
| gly10 | 734 | 1679 of 3606 | 2.3e-4 to 3.3e-4 | 10 | 8e-5 Eh |

The floor is a few 1e-4 from benzene up and does not grow with the
molecule, so 1e-3 is three to five times it, and a bar of 1e-4 or less
is never reached past water. There the cap switches. The turns to
reach the default bar grow with the molecule, 5, 6, 9 and 10 above, so
a cap of 10 would already bind at gly10; 20 is twice that. A late
switch is cheap and an early one forgoes cheap turns: an fp32 turn
costs about an eighth of an fp64 one (gly10's 0.33 s against 2.71 s
below), so ten more fp32 turns at the floor cost about 1.2 fp64 turns.
A switch early or late costs speed, never the converged result: only
fp64 turns converge.

What it bought on the RTX 3080 (release, one run each, the default
bar, the fp64 run without the key; a turn is the mean time between two
iteration lines, a phase's first turn left out):

| Molecule | Rows of B resident | Loop | Iterations, fp32 + fp64 | fp32 turn | fp64 turn | \|E − fp64 run\| |
|---|---|---|---|---|---|---|
| gly5, fp64 | 1861 of 1861 | 6.95 s | 0 + 19 | | 0.353 s | |
| gly5, mixed | 1861 of 1861 | 4.41 s | 10 + 10 | 0.053 s | 0.357 s | 1.3e-12 Eh |
| gly10, fp64 | 2536 of 3606 | 53.2 s | 0 + 19 | | 2.71 s | |
| gly10, mixed | 1672 of 3606 | 31.4 s | 10 + 10 | 0.330 s | 2.71 s | 9e-13 Eh |

The fp32 turn is 6.7 times faster than the fp64 one at gly5, all of B
resident, and 8.2 times at gly10, though the copy holds fewer rows
resident at 12 bytes an element; the loop is 1.6 and 1.7 times faster,
half its turns still fp64, one turn more than the fp64 loop's.

## The stability check: the roots and the start

`[scf.stability] roots` defaults to 1: gly10's roots past the lowest
are a band within 0.9 mEh that the gaps' preconditioner does not
separate in 100 iterations (#2502). The start's all-pairs vector is
for F2 at 3.0 Å: from one smallest-gap unit vector its saddle point
read stable (0.3507 Eh) against its −1.17e-2 Eh mode. As the page
carried them on 2026-12-22 at a860a6d2a, which named no card for either.

## The Davidson's subspace

`fb_recipes::davidson::default_subspace` is eight vectors a root and at
least 24: at one root from three unit vectors, gly10's lowest
orbital-Hessian eigenvalue converged in 71 iterations at a subspace of
24 against 93 at 8, of the default 100. As `default_subspace`'s doc
comment carried it on 2026-12-25, which named no card.
