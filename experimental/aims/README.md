# aims — adiabatic multiple spawning

`fb-aims` is ab initio multiple spawning (AIMS) on the host: frozen Gaussian
trajectory basis functions (TBFs) on adiabatic states, moved by those states'
forces, their amplitudes propagated in the basis they span, and children spawned
on another state where the coupling is large. Plain Rust on crates.io
(`num-complex`, `rand`, `rand_chacha`, `rustfft`, `rayon`, `serde`, `toml`), with
no free-breakfast code, no GPU, no CMake, no submodule and no Python. Atomic
units throughout; every random draw is seeded.

The electronic structure is a trait, `electronic::Electronic`. Here it is a
model: `electronic::Surrogate` over a two-state cone (`model::Cone`) and its 1D
cuts (`model::Cut`), and `lvc::LvcSurrogate` over a linear-vibronic model of N
states. [`experimental/aims-pyscf`](../aims-pyscf/README.md) drives the engine
from an SA-CASSCF.

- **What was measured**, every table and the command that makes it, is in
  [`measurements.md`](measurements.md); a section here says where.
- **The equations** are in [`note.md`](note.md), what this crate adds to the toy's
  [`experimental/dynamics/note.md`](../dynamics/note.md). `note.md §n` in a doc
  comment is the toy's; "`note.md` section n here", or a section by its title,
  is this one's.
- **Where it is from:** a copy of [`experimental/dynamics`](../dynamics/README.md)
  at 58b1064 (milestone 97), less its hybrid coupling mode and what only that
  used. The toy is unchanged; its README has the measurements behind the
  modules the two share.

## The three coupling modes

A pair's element of `H` and `Ṡ` between two states comes from one of
(`basis::Coupling`):

| Mode | A TBF stands for | The pair element | What it asks at a pair |
|---|---|---|---|
| `Vector` | its Gaussian on the adiabatic state, which follows r | the coupling vector `d_IJ` | an evaluation at the centroid, or over a quadrature; none under `Elements::Centres` |
| `Overlap` | the same | the overlap of each TBF's states from one step to the next | the same for a pair on one state; none under `Centres` |
| `Crude` | its Gaussian times the state frozen at its own centre | the two TBFs' linear expansions and the overlap of their states | one overlap of states, `Overlaps::between`, and no evaluation |

`Crude` runs through `run::run_overlapping`, over a backend with
`electronic::Overlaps`; the others through `run::run` too.

## The defaults, and what to use

**The use the tables support is one:** state populations averaged over
independent samples of the packet's Wigner distribution, one TBF each at the
start, in mode `Crude`. The engine has no default mode; its other defaults are in
the second column. `aims-pyscf`'s configuration takes the third for the mode and
the propagator, and a file names another.

| Setting | Default | Use | Why (sections of `measurements.md`) |
|---|---|---|---|
| Mode | none | `Crude` | On pyrazine it is 0.047 and 0.061 from the grid in the two populations (rms over 120 fs), and over the same samples at the same evaluations to 2 % `Vector` 0.147 and 0.228 and `Overlap` 0.180 and 0.278 ("The modes at the TBFs' own centres, and the cap"). Three of four drawn models with a bath side with it over both, and the fourth is undecided ("The choice of mode on the family"). On the cuts it is no better than they are, and about three times as far off where the wide one is crossed from its lower state ("A pulse on the wide cut"); on the cone its lead is under two standard errors |
| `Elements` | `Centroid` | `Centres` where `Vector` or `Overlap` is run on a real backend | 6.3 and 3.5 times fewer evaluations on the cone for 2e-4 in the population, and no nearer or further on pyrazine by more than a standard error in `Vector` ("Elements from the TBFs' own centres"). `Crude` has its own |
| `Propagator` | `Midpoint` | `Orthonormal { cut: 1e-6 }` with `Crude` | Keeps the norm to rounding and runs a near-dependent basis. `Midpoint` loses 1.3e-4 of the norm on the wide cut at dt = 2, and 6.4 % on ethylene at dt = 10 (`experimental/aims-pyscf/README.md`, "Mode `Crude`"). No table shows a better population from one TBF. A swarm wants a cut of 1e-3: at 1e-6 the cuts' lattices of 33 fail, at 1e-3 they are within 0.010 of the grid ("Where a refusal looks, and why 33 fails"), and drawn sets of 33 are on the wide cut at 1e-3 and on the narrow at 1e-2 alone ("`span` off and the cut at 1e-3, elsewhere") |
| Refusal rule, `Spawning::span` | on | on | From one TBF the two rules are within a standard error ("The engine on pyrazine"). For a swarm it is the wrong one; off, with the cut above, is the one that settled |
| `Spawning::tested` | `Spawn` | `Spawn` | On the cuts `Path` changes 1 row of 24, and `Entry` lowers the largest error on one and raises it on the other, at up to 1.5 times the evaluations ("Where a refusal looks, and why 33 fails") |
| `Spawning::cap` | 20 | 20; 40 or 60 where the evaluations can be paid | Pyrazine's samples fill it at 20, 40 and 60. From 20 to 60 the error falls by a quarter, 0.043 to 0.033 and 0.050 to 0.039, for 2.3 times the evaluations ("The modes at the TBFs' own centres, and the cap"). At 100 it is no smaller than at 60, for 1.4 times those ("What the rest of the samples' error is") |
| `Spawning::repeats`, `overlap_cap` | as many as an overlap of 0.6 allows | the same | Of four rules for where and when a region's children are made it is the nearest on pyrazine; more of them, as an overlap of 0.9 allows, double the error ("What the rest of the samples' error is") |
| `Selection` | none | none | On pyrazine in mode `Crude` it saves 3 to 24 % of the evaluations and needs 1.6 to 3.5 times the samples, whatever the `epsilon` ("Selection in mode `Crude`"); on the cone 20 to 27 % for 1.7 times ("Selection on the cone") |
| `Settings::prune` | none | none | On pyrazine it finds two dead TBFs in 30 samples and saves nothing ("Pruning dead TBFs"). On ethylene none could be removed by t = 400 at its default `time`, and at three states 3 were in eight samples to 50 fs, at most 1.5e-4 of the norm ("The ensemble again, three ways" and "The ethylene ensemble to 50 fs", `experimental/aims-pyscf/README.md`). It makes room under a full cap |
| `Settings::flip` | `Refuse` | `Refuse` for samples; `Follow` to run a lattice on the symmetry plane | It removes the refusal and not the error: followed, the cone's lattices of 1, 3 and 5 put everything below, 0.41 to 0.42 over the grid ("A state that exchanges whole"). On two drawn models every sample then finishes, and the errors with the lost ones in are smaller in eleven comparisons of twelve and larger by a tenth of a standard error in one, where the rule asked for none ("The flips followed, on models 0 and 3") |
| `Settings::norm_step`, `norm_run` | none | none by the tables; `norm_run` at the drift an answer can stand, to end a run past it | No table was run with either. `Midpoint` can lose 6.4 % of the norm and go on (the row of the propagator); a bound makes that a refusal ("Refused steps retried finer") |
| `Settings::substeps` | 1 | 1; 4 where the electronic step is dear | "What the amplitude step costs" |
| `Spawning::potential_threshold` | none | 0.05 or less for a crossing by a potential, with `beside`; for a pulse an eighth or less of its coupling's peak over the gap | With children beside the first the population that crosses is the grid's to 0.003 at 0.07 and under, and swings by up to 0.09 from 0.1 to 0.2, by 0.023 in mode `Crude` ("A crossing by a potential"). A child of the pulse joins where the threshold is passed and loses the pulse before it (`experimental/aims-pyscf/README.md`, "Under a light pulse") |
| `Spawning::beside` | none | three each side at an overlap of 0.85, for a crossing by a potential | One child leaves the population 0.065 short of the grid, seven 0.0002 at a threshold of 0.05; at 0.1, by the centroid, for 8.7 times the evaluations; in mode `Crude` 3.9 times, 11312 a sample for 2937 ("A crossing by a potential"). One crossing of one coordinate, no other |
| Start | one TBF | independent samples | No swarm tried on pyrazine is nearer in both populations, and none converges there; on the cuts' lattices one does, at a cut of 1e-3 ("Where a refusal looks, and why 33 fails"), and it does not on the cone or pyrazine ("`span` off and the cut at 1e-3, elsewhere") |

**What the choice rests on.** Five models with a bath carry the choice of mode:
pyrazine and the four drawn ones, 0 to 3. Pyrazine and three of the four side with
`Crude` over both other modes, by 2.9 standard errors or more in both populations.
Model 0, whose packet comes back to the upper state, is undecided, with the samples
a flip took or without: `Crude` leads there too, but over `Vector` by 2.13 standard
errors in S1 and 1.96 in the lower state over all 50 samples, and by 1.99 and 2.02
over the 40 that finish unfollowed, where the criterion asks for more than 2 in both.
None is against it. It is the best of the three and not near:
0.05 to 0.06 rms remains on pyrazine, of which raising the cap from 20 to 60 takes
a quarter, 0.06 to 0.10 on 1 to 3, and 0.20 and 0.12 on 0. The comparison is
over the samples that reach the end, which up to 9 of 50 on a drawn model do not;
on models 0 and 3 it is made again with the flips followed, over all 50, and says the
same ("The choice of mode on the family", "The flips followed, on models 0 and 3").

**Neither the fourth round (milestone 143) nor the fifth (145) changed a default.**
The fourth built `flip`, `tested`, `parent_floor`, `prune`, `potential_threshold`, a
field and a batch of evaluations, and measured them, the selections and the choice of
mode. The fifth gave mode `Crude` a potential and a field, built `norm_step`,
`norm_run`, `repeats`, `overlap_cap`, the wall-time limit and the stop file, and
measured the cap, the place of a child, the flips and a swarm's cut. What kept each
as it was, and what would move it:

- **Mode `Crude`** stands on more than it did: three drawn models of four beside
  pyrazine, and none against. The samples a flip takes do not weaken it: with `flip`
  followed on models 0 and 3 (`bath samples --flip follow`, #7073), over all 50, 3
  sides with it as before and 0 stays undecided at the bar.
- **`flip`** would be `Follow` for samples if no error of those rows were larger with
  the lost samples in than without them. One of twelve is, by 0.0007, so it stays.
  `Follow` would not have saved the three ethylene samples that a flip's refusal
  stopped: their states went out of the space and not into one another
  (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to 50 fs").
- **The cap** stays 20. By the paired criterion set before the rows, 100 is no better
  than 60, nor than 20 (0.0070 ± 0.0052 in S1), and 60 is better than 20 in S1 alone,
  0.0100 ± 0.0042 ("What the rest of the samples' error is"). Nor would an exact engine
  reach the packet's grid from these samples: it would be 0.030 and 0.029 off, and of the
  engine's error that average accounts for a share in one case of four, the lower state
  at the cap of 20 ("What the samples' average can reach").
- **`tested`** failed the criterion set before its rows were run, a lower largest
  error on both cuts. `Entry` is worth another look only with the cut below settled.
- **The cut of 1e-3** with `span` off mends both cuts' lattices, but it was picked
  after the rows it mends had been read, on two models of one coordinate, for a
  start that is not the one recommended. Fixed first and run elsewhere, it settles the
  wide cut's drawn sets and nothing more: not the narrow cut's, whose sets want 1e-2,
  nor the cone or pyrazine, whose swarms fill the cap
  ("`span` off and the cut at 1e-3, elsewhere"). It is advice for a swarm and no default.
- **`prune` and a selection:** on pyrazine the first saves nothing and the second
  less than the samples it adds. On ethylene pruning has nothing to act on by t = 400,
  and at three states took 3 TBFs in eight samples to 50 fs, 1.5e-4 of the norm at the
  most (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to 50 fs"): safe
  there, and a place freed under a full cap, but no run without it to say what it saves.
  A model whose products part, run well past its passage, would decide both.
- **`norm_step` and `norm_run`** have tests and no row. By `Orthonormal` nothing was
  projected out in any run of "The engine on pyrazine", so there a bound ends nothing.
- **The propagator** stays `Midpoint` in the engine, where the other modes' outputs
  rest on it, and orthonormal with `Crude` in `aims-pyscf`. Ethylene's time step
  supports the second: it is the nearer to the rows at dt = 2.5 at every coarser
  step, for no evaluation (`experimental/aims-pyscf/README.md`, "The time step").
- **No mode over Boys diabats.** On ethylene the rate they turn at is `d · v` to
  0.2 % at the peak, and it is no better than the step overlap, which a run has
  already: it is the farther from `d · v` in 48 of 54 steps, does not improve with
  dt, saves no CASSCF, and between S1 and S2 its integral is 39 % short
  (`experimental/aims-pyscf/README.md`, "Boys diabats along a passage").

**A crossing by a potential and a pulse, mode `Crude` beside `Vector`** (#7070, #7076;
"A crossing by a potential", "A pulse on the wide cut"). Both on one coordinate;
populations, the grid's last. With seven `Vector` is from the centres, and for the
crossing after the pulse by `Quadrature(7)`; under the pulse `Crude`'s populations are
its frozen states':

| | `Vector` | `Crude` | grid |
|---|---|---|---|
| The potential, one child, threshold 0.1 | 0.4193 | 0.4193 | 0.4848 |
| Seven, threshold 0.05 | 0.4846 | 0.4811 | 0.4848 |
| Seven, threshold 0.1 | 0.4584 | 0.4872 | 0.4848 |
| Seven, threshold 0.15, the farthest of 0.02 to 0.2 | 0.5723 | 0.5075 | 0.4848 |
| The pulse, threshold 0.02, at its end | 0.1235 ± 0.0057 | 0.1283 ± 0.0071 | 0.1308 |
| After it the crossing from the lower state, t = 900 | 0.3365 ± 0.0047 | 0.5048 ± 0.0036 | 0.3800 |
| The same with no pulse | 0.3127 ± 0.0062 | 0.5193 ± 0.0037 | 0.3594 |

- **Neither coupling is a reason against `Crude`.** Each takes the overlap a pair has
  anyway and no evaluation. By one child the two modes are one row, short by the one
  child. By seven `Crude` is the less sensitive to the threshold, for the energy
  between children of different momenta, which `Vector` has under `Quadrature(7)`
  alone, for 23 times the evaluations.
- **The crossing by `d_IJ` after the pulse is one,** on this cut. From the lower state `Crude` puts
  0.1248 too many above with the pulse and 0.1599 without, and `Vector` 0.0435 and
  0.0467 too few. A packet that comes back meets its intersection from there (item 3
  below).
- **`Crude` asks the smaller step under a pulse:** from dt = 0.25 to 20 its population
  moves by 0.0055 and `Vector`'s by 0.0020.

**What it does not do.**

- **With the settings above it does not converge to the grid as initial TBFs are
  added**, in any mode, on any model tried. `span`, the default refusal rule, starves
  the state spawned to, and with it off a cut of 1e-6 keeps directions of `S` so
  near dependent that 33 TBFs fail. With `span` off and the cut at 1e-3 the lattices
  of 9 to 33 are within 0.010 of the grid on the two cuts that chose it, and drawn
  sets of 33 on the wide one; on the narrow cut, the cone and pyrazine they are not
  ("`span` off and the cut at 1e-3, elsewhere"). Raising the cap on a sample's TBFs lowers the error up to 60 and no
  further at 100.
- **Its error differs from model to model**, and is known on five.
  On pyrazine the lower state stays 0.06 to 0.12 short from 58 fs on, five standard
  errors or more, so more samples do not help; a cap of 60 or 100 leaves about three
  quarters of the error or more. On two of the drawn models it is 0.09 to 0.13 short, and it
  misses a packet that comes back: on model 0 at 77 fs S1 is 0.61 to 0.64 in the
  three modes where the grid's is 0.24. A lifetime from it wants that beside it.
- **One child, the default, is too few for a slow crossing by a potential:** 0.419
  crosses where the grid has 0.485. `Spawning::beside` mends it ("A crossing by a
  potential").
- **It has given no molecule's lifetime.** Of eight ethylene samples at three states five
  reached 50.1 fs. The other three stopped, one with 0.81 on S0, so what is left is
  short of S0: read the average to the first stop, S1 = 0.791 ± 0.095 at 27.8 fs, and
  after it with its count of samples. `aims analyze` offers a fit over such a curve all
  the same, whose error holds no stop (`experimental/aims-pyscf/README.md`, "The ethylene
  ensemble to 50 fs").
- **It gives no coherence.** Independent samples have none, and a swarm's
  `⟨ψ(0)|Ψ(t)⟩` and its density's node behind an intersection are not to be
  relied on.
- **A TBF that runs through the intersection itself is refused** (a root flip)
  unless asked otherwise: its state exchanges whole in one step. Independent
  samples lose 1 to 3 in 100 to it on pyrazine and 1 to 9 in 50 on the drawn models,
  whose intersections are nearer; a lattice centred on the symmetry plane, every
  run. `Settings::flip` follows it ("A state that exchanges whole").

**What is not known**, in order of value:

1. How a run is to pass a step across which the CASSCF changes solution (#7107). It ended
   three of ethylene's eight samples, at weights from 1e-4 to 0.060 of the norm, and five
   more such steps were taken in silence, by TBFs of 5.9e-3 at the most. A TBF's energy
   alone does not tell one: it moves by 1.2e-3 hartree in one of the five and by 2.3e-3
   in a passage. Its state leaving the space of all of them may. A refusal is no way past
   it: it stops more samples, those with S0 in them first, and of the three steps
   refused only one is smooth in ten parts
   (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to 50 fs").
2. What the engine's own part of the error of independent samples is. On pyrazine the same
   samples each run exactly are 0.030 and 0.029 from the packet's grid, since together
   they have twice its variance (`note.md` §10), and the engine is 0.040 and 0.036 from
   them, 0.035 and 0.028 at a cap of 60 ("What the samples' average can reach"). That
   part is not more TBFs than 60, not the elements, exact there, and none of three
   other rules for where and when children are made lowers the whole ("What the rest of
   the samples' error is"). Those were read against the packet, where the two parts
   can cancel, and not against the exact samples. A start that averages to the packet
   is not known either: no draw of single Gaussians of its width does.
3. Why no mode follows a packet that comes back. The one such model of five is the
   one undecided, at 2.13 and 1.96 standard errors over 50 samples, and the samples
   a root flip takes are not what is missing: followed, S1 at 77 fs is still 0.61 to
   0.64 where the grid's is 0.24 ("The flips followed, on models 0 and 3"). More
   samples would decide the mode there and not mend that. The wide cut crossed from
   its lower state, where the modes miss to either side ("A pulse on the wide cut"), is
   a passage of that kind in one coordinate; whether it is the same error is not shown.
4. What a molecule's budget costs its answer. Ethylene at three states is run at a cap
   of 10 and `Λ_spawn` = 5e-3: the cap filled in seven samples of eight, from
   t = 690 at the earliest, and then refused 19 to 223 spawns
   (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to 50 fs"). No sample ran
   at another cap, nor the ensemble at another threshold; on sample 9 the threshold moved
   S1 at t = 580 by 0.003, neither value known to be the better ("What a 100 fs sample
   costs", there).
5. Where mode `Crude`'s population settles in dt on a molecule. On ethylene S0 at
   t = 100 still moves by 0.010 to 0.011 from dt = 5 to 2.5, most of it with the
   repeated children, whose times move with dt. All those rows but one were made
   before the orbitals' axes turned with the molecule (#6836), which moved that one by
   0.0024 (`experimental/aims-pyscf/README.md`, "The time step"). Under a pulse on the
   wide cut it moves with dt two to three times as much as `Vector`; the turn of its
   `S⁻¹`, left on a line, may be why ("A pulse on the wide cut").
6. Whether a swarm on the cone or pyrazine settles where the cap leaves it room. With
   `span` off and the cut at 1e-3 it does not at a cap of 60: 33 TBFs are two to five
   times as far off as 9, with 27 children to their 51. And whether a cut of 1e-2,
   the best of three on the narrow cut's drawn sets, is the one for the wide cut and
   for the lattices ("`span` off and the cut at 1e-3, elsewhere").
7. How much of a drawn set's error is the step's. A lattice of 15's is all but
   0.005 (−0.108 to −0.004 at dt/4 on the narrow cut); at 33, at the cut 1e-6, a
   smaller step did not help.
8. Whether children beside the first (`Spawning::beside`) do as well at a crossing by
   a potential in several coordinates, or one passed twice: they are measured on one
   passage of one coordinate. A child of a pulse and one by a `d_IJ` get none.
9. Whether a selection or pruning pays on a system that comes apart. On pyrazine,
   which is bound, neither does, a selection up to an `epsilon` of 1e-3; on ethylene
   pruning took 3 TBFs in eight samples, and was not run beside none
   (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to 50 fs").
10. Whether a cap above 60 changes the cone, most of whose swarms from 3 TBFs on
    reach it.
11. Whether a child tested at its entry helps where little is spawned: on the cuts
    `Tested::Entry` takes the narrow lattice of 3 from −0.488 to +0.006 and is no
    better at the largest. `Spawning::parent_floor` is not measured.
12. An intersection met head on, its flips followed, with more TBFs than the cap:
    the lattices of 9 and 15 reach it, and in mode `Overlap` they straddle the grid.
13. What the turns' loop among three TBFs costs (`note.md`, "Orbitals that
    follow the nuclei"): the overlaps in mode `Crude` are a Gram matrix but
    for it. Its angle was measured, its effect on a run was not.
14. The Boys rate between states of like dipoles, where the property does not
    separate them: no such pair was run.

**Answered by the fifth round,** and so off the list: how far the samples' average is
from the packet with no engine in it (item 2); what the modes do on the samples
a flip takes (`Crude` the nearest in both populations of both models, over 12 and 10
samples: "The flips followed, on models 0 and 3"); whether the cut of 1e-3 serves
elsewhere (one model of six) and the spread of a pyrazine swarm (two draws of 9
are 0.068 and 0.051 off in S1, two of 33 0.221 and 0.297: "`span` off and the cut at
1e-3, elsewhere").

## What a backend must provide

| Trait | For | What |
|---|---|---|
| `Electronic` | every mode | at a geometry, from the last carried point: the energies, one state's gradient, the coupling vectors asked for, and the overlap of the states with the carried point's |
| `Overlaps` | mode `Crude` | `between`: the overlap of two carried points' states |
| `Persist` | a checkpoint | the carried point as bytes, and the backend's own state |
| `Electronic::evaluate_batch` | speed alone | a step's independent evaluations at once; by default one after another |
| `Point::dipoles` | a field, every mode | the N × N dipole matrices, in the signs of the states as returned |
| `Point::potential`, `derivative_coupled` | states left undiagonalised against each other, every mode | a real symmetric `W_IJ`, and which pairs have a `d_IJ` |

**A step**, M TBFs on N states, P_s pairs on one state and P_x on two, less the
pairs under the screen. An evaluation is one call of `evaluate`, so one CASSCF;
with every interval in 2^k substeps all of it is times 2^k (a backend with a
potential coupling adds P_x evaluations in `Overlap`, `Centroid`):

| Mode, elements | Evaluations | Couplings at a TBF | at a pair | Gradients | `between` |
|---|---|---|---|---|---|
| `Vector`, `Centroid` | M + P_s + P_x | M (N − 1) | P_x | M | 0 |
| `Vector`, `Centres` | M | M (N − 1) | 0 | M | 0 |
| `Overlap`, `Centroid` | M + P_s | 0 | 0 | M | 0 |
| `Overlap`, `Centres` | M | 0 | 0 | M | 0 |
| `Crude` | M | M (N − 1) | 0 | M | P_s + P_x |

**In batches:** none of a step's evaluations at the TBFs depends on another, nor
does one at the centroids on another centroid's, so a step asks for them as two
calls of `Electronic::evaluate_batch`, the TBFs' and then the centroids' (none if
no pair asks). By default that is one `evaluate` after another up to the first
error. A backend may instead answer a batch in any order or at once: each
`Request` holds its geometry, its `Want` and its carried point, and the answers
go by request. The first failing request in order is the step's error, and
nothing after it is read or kept. A state that loses its sign (a TBF's root flip,
a centroid under `CENTROID_SIGN`) is found once its batch is back, so the rest of
the batch has then been evaluated too. The first TBF's point, a spawn's calls, a
back-propagation's, a followed flip's second and a quadrature's nodes are single
calls.

**A spawn:** an evaluation for the direction, made or refused, and one for the
child. The direction's has no carried point, and where the backend does not converge
without one (`NotConverged`) it is made once more from the parent's (#7128); along
∇ΔE one serves both. A first child adds 2 for its Verlet estimate and 3 a step back.
A child joining M TBFs in mode `Crude` adds M `between`. A flip that is followed is
one evaluation more, at the same geometry.
`run::tests::kept_evaluations_are_not_repeated` holds these counts exactly, and
measured on ethylene, CAS(2,2), dt = 10 to t = 150, they are 93 evaluations in
mode `Crude`, with 89 overlaps, and 93 in `Vector` at the centres
(`experimental/aims-pyscf/README.md`, "Mode `Crude`").
So the count is no reason for `Crude`; its accuracy above is.

**A carried point** is the geometry, the orbitals and the CI vectors: 11 kB for
that ethylene; 16 MB, *estimated*, for CAS(12,12) in 530 functions, 86 % of it
the CI. The run holds one a TBF, and two a TBF and point back to the start of
the earliest open coupling region; a checkpoint writes each in hex.

**On a card,** at CAS(12,12), one evaluation is about 40 s, *estimated* from a
carried QD-NEVPT2 step's rows (`experimental/step_redundancy/redundancy.md`,
"L-RSB SA(2)-CAS(12,12)"), and an overlap under a second. 300 evaluations a
sample are then 3.3 hours, so it is a tool for short passages or smaller active
spaces until an evaluation is much cheaper. A sample past its passage takes more:
ethylene's sample 9 at three states 760 in 29.5 fs, at a cap of 10
(`experimental/aims-pyscf/README.md`, "What a 100 fs sample costs").

**The port** to a backend over `fb-steps`:

| Issue | What |
|---|---|
| #6758 | every electronic call but the first carries a point, and a spawn reads the coupling its parent holds |
| #6759, #6760 | the overlap between two bases, and the overlaps of two CASSCF solutions' states |
| #6761, #6762 | the frame that follows the nuclei and its coupling, mode `Crude`'s alone |
| #6763 | a gradient and a coupling in one run over a plain CASSCF |
| #6764, #6765 | the backend, and ethylene on a card with what an evaluation costs up to CAS(12,12) |
| #6766, #6767, #6768 | replays at another geometry, if #6765's table says they pay |
| #6769, #6770 | a checkpoint that writes a carried point once; couplings over several pairs of one run |

**What the fourth round added to it**, the last three rows of the traits' table, none
needed by a first run:

- **A batch of evaluations** (#6982), one worker process a card, over `pool` ("A batch
  over worker processes"). What it can
  save is bounded by the run's shape: ethylene's 93 evaluations are 70 long over two
  workers, 40 of them coming one at a time (`experimental/aims-pyscf/README.md`,
  "Worker processes"). It is for a single run: an ensemble is faster by samples side
  by side ("The ensemble again, three ways", there).
- **The dipole stack** (#6983). `fb-steps` has the moments of a density and no
  state's of a CASSCF; `fb-ci` has the transition density they need.
- **A potential coupling** (#6984), the spin-orbit elements between the singlets and
  the triplets of one state average, after #6464. A triplet's three real components
  are three states of the engine, each in a block of its own. The engine now takes it
  in mode `Crude` too, with children beside the first, both of which #6984 was written
  before.

**What the fifth round adds:**

- **Three states** are what ethylene's ensemble is run at, and what methaniminium needs
  to have both the states its S1 can be, in CAS(4,3). In modes
  `Vector` and `Crude` a TBF then asks for two couplings a step, so #6770 comes before
  an ensemble. The states have to be of one spin: PySCF's default
  penalty let a triplet into the three (`experimental/aims-pyscf/README.md`,
  "Settings"). `fb-ci` lifts every higher spin by twice 1 hartree and refuses a root of
  another, so nothing is owed there.
- **The labels turn with the molecule.** #6761 and #6762 are written for orbitals whose
  axes stay in the laboratory. `aims-pyscf`'s turn since #6836, in the overlap and in
  the coupling that is its derivative (`note.md`, "Orbitals that follow the nuclei"), as
  mode `Crude`'s runs take it.
- **Which solution a sample starts on** (#7132). At two states methaniminium's
  lowest average has σ and π* at six samples of ten, from each of three starts, and π
  and π* at the other four, and nothing in a run says so (`experimental/aims-pyscf/README.md`,
  "A second molecule"). A backend has to say what its active orbitals are beside the
  ones it was asked to carry.
- **Whether it is still on that solution** (#7107), first among these for a run past its
  passage. The change ended three ethylene samples of eight as a root flip, and passed
  five times unseen (`experimental/aims-pyscf/README.md`, "The ethylene ensemble to
  50 fs"). The engine has to refuse such a step by its own name, and a backend over
  `fb-steps` will meet it too: in two of the three the warm call itself went over.
- **No cold retry.** `aims-pyscf` answers a warm call that stalls from the RHF. On a
  molecule with two solutions that may be the other one, as it was for the third of those
  samples, whose own solution was still there in ten smaller steps; with an active space
  chosen by hand it would be (#6758). `NotConverged` goes to the run, whose
  `Settings::refine` takes the step finer. A start beside its convergence bar goes by its last
  bits (`experimental/aims-pyscf/README.md`, "Worker processes"), so two runs' counts of
  refusals are not to be compared where the sums are not the same to the bit.
- **Runs that stop**: the limit, the stop file and their exit statuses are in
  `aims-pyscf`'s driver, whose file, ensemble and analysis know no PySCF. They move
  here (#7133), and an ensemble on a card follows (#7134).

## Build and run

The toolchain is `~/.cargo` from rustup, or the image's `/opt/rust`.
`Cargo.lock` is tracked. Nothing in either gate builds this package; it is
checked by hand, and `experimental/aims-pyscf`, which depends on it by path, with
it.

```bash
cd experimental/aims
cargo test --locked                                # 236 tests, 5 min in debug on 2 cores
cargo clippy --locked --all-targets -- -D warnings
cargo run --release --locked --bin <name>
```

| Binary | What it runs |
|---|---|
| `cut` | the 1D cuts against the grid, gated: its 78 lines are the toy's; `--model crossing`, two diabats a potential couples; `--field`, the wide cut under a pulse |
| `cone` | the 2D cone; `--substeps`, `--selection`, `--crude` |
| `saddle` | the toy's saddle-point rows |
| `bath` | pyrazine, or another model by `--model`: `grid`, `starts`, `samples`, `swarms`, `elements`; `family` draws the family |
| `converge` | swarms of growing size against the grid; `--tested`, `--track`, `--drop`, `--cut`, `--set` |

## Masses: one per coordinate

A real molecule's coordinates carry different masses, so every place the
toy took one nuclear mass `m` takes one per coordinate, `masses: &[f64]` of
length D (#5183): `Tbf::new` and `Tbf::continuing` (`Tbf::masses`),
`Pair::kinetic` (`−Σ_k ∂_k²/2m_k`), the Verlet step and the TBF's velocity
`P_k/m_k`, the `Vector` coupling's `−Σ_k d_k w_k/m_k` and strength
`|Σ_k d_k P_k/m_k|`, `spawn::adjust` and the Verlet estimate
`spawn::Back::verlet_bar`, and `run::alone`. There is no scalar form beside
it: the models keep their one mass (`Diabatic::mass`), and `run::ensemble`
and the binaries pass it as a constant vector. `run::wigner` takes none: a
frozen Gaussian's Wigner distribution does not depend on the mass.

## A linear-vibronic model of N states (`model::Lvc`, `lvc::LvcSurrogate`)

`model::Lvc` is `W(r) = ½ rᵀ K r · 1 + W0 + Σ_k r_k W1_k` over N diabatic
states and D coordinates, a mass per coordinate (#6212), built in code by
`Lvc::new`, from a `Cone`, or from a TOML file by `Lvc::read`: `masses` (D),
`k` (D × D), `w0` (N × N) and `w1` (D matrices N × N), atomic units, every
matrix written whole and exactly symmetric, an unknown key refused. The
type's documentation has an example file, and how a published model in
dimensionless coordinates is written as one.

`lvc::LvcSurrogate` is it behind `Electronic`, `Overlaps` and `Persist`, with
`Surrogate`'s random signs, over the cyclic Jacobi of `initial`. It is driven
through `run::alone` and `run::run` with `Lvc::masses`, and averaged over
samples by `run::ensemble`, which takes any `run::Sampled`: an `Lvc`, or a
two-state `Diabatic` of one mass by its closed form. Over an `Lvc` mode
`Crude`'s elements have its `K`. `grid` takes any `Lvc` of up to four
coordinates (the next section).

Its checks: `measurements.md`, "The linear-vibronic model and the grid".

## The grid on N states and up to four coordinates (`grid`)

`grid::Wavepacket` propagates any `Lvc`, a `Cone` or a `Cut` among them, on
one to four axes, a mass each (#6224). A kinetic step is one pass per axis (a
line's FFT, its phases, the inverse), the half steps between two potential
steps are taken as one, and all of it runs on the caller's `rayon` pool
(`run::pool(n).install`), the same to the bit on any thread count. The edge is
checked once a step, at its middle, and at the readout. `Snapshot` holds the N
adiabatic and diabatic populations, and `Wavepacket::autocorrelation` is
`⟨ψ(0)|ψ(t)⟩`, the initial state made again and not kept.

`grid::bytes(states, axes)` counts the memory, `16 (N + 1 + N(N + 1)/2)` bytes
a point, and a grid over `grid::MEMORY_CAP`, 4 GiB, is refused with its size
before anything is allocated.

`Wavepacket::with_field(dipole, pulse)` propagates under a light pulse (#6829):
the potential is `W(r) − dipole × ε(t)`, `dipole` one symmetric N × N matrix in
the diabatic basis at every r (Condon) and `ε` a `field::Pulse`, a carrier of
one frequency under a constant or a sin² envelope. Each potential step takes `ε`
at its midpoint, which keeps the split's second order. The adiabatic states and
the energy a `Snapshot` reports stay the field-free model's. It takes no more
memory, but while `ε` changes every step makes the potential's exponential again
at every point.

Its checks and timings: `measurements.md`, "The linear-vibronic model and the grid".

## Pyrazine on the grid (`bath grid`, `models/pyrazine.toml`)

The two-state, four-mode linear-vibronic model of pyrazine's S1 and S2, the
model with a bath that the cone is not (#6243). Its parameters are typed, in eV
as printed, from Table I of X. Feng, H. H. S. Chan and D. P. Tew,
[arXiv:2506.08609v3](https://arxiv.org/abs/2506.08609), who take them from
Krempl et al. (1994) and Worth, Meyer and Cederbaum (1996); those two were not
opened. `Lvc::read` takes such a table with `unit = "eV"` and `omega` in place
of `masses` and `k`. The packet is the ground state's Gaussian at Q = 0.

**Two starts.** `grid::Wavepacket::new` starts on the upper adiabatic state,
which follows r; `Wavepacket::frozen` starts on that state's eigenvector at the
packet's centre, one constant vector, here diabatic S2. The second is the
literature's vertical excitation and what a mode `Crude` TBF stands for; the
first is what a TBF of modes `Vector` and `Overlap` stands for. Each mode is set
against its own.

```bash
cargo run --release --locked --bin bath -- grid frozen --threads 2     # 24 min
cargo run --release --locked --bin bath -- grid adiabatic --threads 2  # 15 min
cargo run --release --locked --bin bath -- starts                      # the table below
```

The curves are kept in `models/pyrazine-grid-frozen.txt` and
`pyrazine-grid-adiabatic.txt`, 63 rows over 120 fs; the frozen one is converged
to under 1e-3 in the populations. **The adiabatic curve is the weaker
reference:** its start's state jumps behind the intersection seam, and past
3.9 fs its convergence in the points is not shown. The two differ by at most
0.046, and past 23 fs by 0.014.

`bath samples` and `bath swarms` run the engine from the same excitation and
set it beside both curves, and `bath exact` runs the samples each on the grid,
which is what an exact engine would average to. Every number: `measurements.md`,
"Pyrazine on the grid", "The engine on pyrazine" and "What the samples' average can
reach".

## A family of drawn models (`bath family`, `models/family/`)

Four models with a bath besides pyrazine (#6831), so that a choice made on it can
be tried on others: two states and three modes in dimensionless coordinates, each
number uniform in its range, in eV.

| Parameter | Range |
|---|---|
| `ω`, each mode | 0.06 to 0.14 |
| the vertical gap | 0.6 to 1.0 |
| `λ`, the one coupling mode | 0.10 to 0.25 |
| `\|κ\|`, each of two tuning modes on each state | 0.05 to 0.20, of opposite sign on the two states in at least one mode |

A draw whose intersection seam comes no nearer the start than 3 of the packet's
widths, `1/(2√α)` = 0.707, is drawn again. Pyrazine's seam is 4.5 widths away, so
the family is not drawn around it: its packets meet the seam sooner.

```bash
cd experimental/aims
B="cargo run --release --locked --bin bath --"
$B family --seed 6831 --count 4                       # models/family/<k>.toml, as committed
$B grid frozen --model models/family/0.toml           # its curve, <k>-grid-frozen.txt
$B samples --mode crude --model models/family/0.toml  # the engine beside its curves
```

The curves are `bath grid`'s from both starts. **The family's adiabatic start is
cut in momentum:** each axis's momenta past 7 are taken out by the factor
`exp(−(p/7)⁸)` and the rest normalized (`banded` in `bin/bath.rs`). The seam is so
near that the state's jump behind it puts more than 1e-8 at the edge of any box
tried within 2 fs, and what the cut takes is 3e-4 to 1.2e-3 of the norm.
Convergence and the curves: `measurements.md`, "The family's grids". What the three
modes give on them: "The choice of mode on the family", there.

## Evaluations kept across a rebuild

A coupling region's first child goes back to the region's start, and the
run rebuilds the basis from there (`run::run`). On the surrogate that is
free; with a real backend it would repeat every electronic call of the
window. So `run` keeps what it evaluated (#5186): each TBF's step, each
centroid's evaluation, each spawn's two (the direction `d`'s and the
child's start) and each back-propagation's, the returned `Point` and
`Carried` by the TBFs' identities and the point. A TBF's identity is its
initial index, or for a child its parent's identity, its state and the
points it was made at and joined; an index is not one, since a rebuild
drops the children made after it and the next child takes their index. The
rebuilt basis looks each call up and evaluates only what involves the new
child. A lookup returns the stored value, so the run is the uncached one to
the bit, even with the surrogate's random signs (every stored quantity is
fixed to its TBF's convention, and a sign flip is exact). What lies before
the earliest open region's start (a region whose first child is not made
yet), where no rebuild can go back, is dropped after each step.

The cache lives in `run`, around any `Electronic`; `Basis::step` names to it
the TBF or pair of each call through a crate-private trait, and is
unchanged for its callers. Of a batch the backend is asked only for what is
not kept. A quadrature's node evaluations are not kept. A repeated spawn
refused as overlapped is now counted, `Outcome::overlapped`, since it costs
the direction's evaluation and the count needs it.

`run::tests::kept_evaluations_are_not_repeated` holds that no call is made
twice, that the count is exactly the one the run's record gives and that the
outcome is the uncached run's to the bit (`measurements.md`, the same title).

## Checkpoint and restart (`checkpoint`, `run::start`, `run::resume`)

A run can be stopped and resumed (#5188). `run::start` is `run` writing
into a directory (`run::Files`): a checkpoint every `every` points reached,
and at `stop` if given, where it returns `Ended::Stopped`; `run::resume`
reads the directory's checkpoint and runs on to the readout (or the next
`stop`). The resumed run is the uninterrupted one to the bit.

**A wall-time limit and a stop file** (#7067) end a run the same way:
`run::Files`' `deadline` and `stop_file`, looked at once a step (the grid's
`dt`, whatever refinement does within it), after the checkpoint due there,
one being written where the run stops if none was due. `Ended::Stopped`'s
`by` says which of the three it was. A run at its readout is done, whatever
the two say.

- `deadline` is an `Instant`: the caller takes `Instant::now()` as its
  process starts and adds the limit. It is in no checkpoint, so each resumed
  piece has its own. The step under way at the limit is finished, so leave
  the longest step and a checkpoint before a job's own limit. A limit
  already past takes one step all the same: a series of pieces ends however
  short they are.
- `stop_file` stops the run once a file is there, and is only looked at,
  never removed. Found before a run's first step it stops the run with
  nothing evaluated by it, at point 0 of a new one (whose checkpoint is then
  the start as it was given) or where a resumed one stood; remove it before
  resuming.

No model binary writes checkpoints or takes a stop, so none has a flag for
these.

**What a checkpoint holds:** the settings and state count; the basis (every
TBF's Gaussian, state, masses, couplings, signs, `Point` and `Carried`, the
amplitudes, and the last step's assembled end, which the next step reuses);
each TBF's watch of its coupling to each state (the last three `Λ`, the
region's start) and the regions whose first child is made; the norm's
track; the spawns and refusals so far; the evaluation cache (#5186: the
kept evaluations, the TBFs' and children's identities); the basis of every
point a rebuild can still go back to (from the earliest open region's
start, the same cut as the cache's; `run` now drops the earlier ones, which
nothing read); the output files' lengths; and the backend's own state.

**The backend's part** is `electronic::Persist`, beside `Electronic`: its
`Carried` as bytes out and in (`carried_out`, `carried_in`), and its own
state (`state_out`, `state_in`, none by default). The bytes are opaque to
the run and must read back to the bit. `Surrogate` writes its eigenvectors
as their four floats' bits, and its state as the sign generator's seed,
stream and word position, so a resumed surrogate draws the signs the
uninterrupted one would; `run::Counted` adds its counts.

**The format** (`checkpoint`) is plain text, hand-written, with no
dependency: a header `fb-aims-checkpoint 1`, the body, and a trailer
`end <bytes>` giving the body's length. In the body every field is its name
then its value: a list its length then its items, an option `-` or `+` and
the item, a map its length then its pairs sorted by key (so a checkpoint
is deterministic), a float Rust's `{:e}` (the shortest text that reads back
to the same bits, the infinities included), and the backend's bytes `x`
and their hex. A file with no trailer, or whose trailer disagrees with its
length, is refused as truncated before a field is read; a field out of
place is refused naming it. It is written to `checkpoint.tmp`, synced,
the latest renamed to `checkpoint.previous`, and the new one renamed to
`checkpoint`: two generations are kept, and `run::resume` falls back to the
previous one if the latest is refused, saying so (`run::Resumed`).

**The output** (`populations.txt`, `tbfs.txt` and `amplitudes.txt` in the
same directory): a point is written once it is final, before the earliest
open coupling region's start, since a rebuild may still change what comes
after; the rest at the readout. `populations.txt` has per point `t`, the norm `c†Sc`
and each state's population divided by it (under `Settings::prune` one column
more, after the norm, and its header says so: "A TBF that carries nothing is
removed"); `tbfs.txt` per point and TBF
`t`, its index, state and classical energy, its centre, momentum and the
adiabatic energies at its centre. `amplitudes.txt` (#6218) has a line for
each of `tbfs.txt`'s, in its order, after the header
`# fb-aims-amplitudes 1: t tbf state c_re c_im weight`
(`run::AMPLITUDES_HEADER`), which names the format, its version and its
fields, so a reader refuses any other: the amplitude `c_i` as the run holds
it, not divided by the norm, and the Mulliken weight
`Re(c_i* (S c)_i) / c†Sc` over the whole of `S`. An observable at the TBFs'
centres is averaged with the weights. They sum to 1 at a point and over a
state's TBFs to its population, within 5.6e-16 on the runs of the test
below (2026-12-24, bar 1e-12). A TBF's weight can be negative or above 1
where TBFs of a state overlap. Floats are `{:e}`. A checkpoint records
the files' lengths and a resumed run cuts them back to those before
appending, so a run stopped (or killed) after its checkpoint continues the
same files byte for byte. A checkpoint from before `amplitudes.txt` holds
no length for it, and its run goes on without the file.

`run::tests::a_resumed_run_is_the_uninterrupted_one` is the acceptance: stopped
inside an open coupling region and resumed by a surrogate seeded otherwise, a run
equals the uninterrupted one to the bit and leaves the same output files byte for
byte (`measurements.md`, the same title).

## A batch over worker processes (`pool`, #6981)

`pool::Pool` answers `Electronic::evaluate_batch` over `k` processes, for a backend
that can make one call at a time in each. (`run::pool` is another thing: the threads
independent samples run on.) It holds the processes, the messages on their stdin and
stdout, the hand-out of a batch in order and the refusal of a worker that died or
wrote no message. `experimental/aims-pyscf` runs PySCF over it (its README,
"Worker processes", has what each of these means for a run, and what it saves).

- **The worker** is any program that calls `pool::serve` with its two pipes and a
  function that builds the backend, one with `Persist` and `Overlaps`, from the start
  message. What else it prints must go elsewhere.
- **The run's process has no backend**, only a `pool::Desk`: a carried point to bytes
  and back, as `Persist` has them; the state each request carries, given to the
  worker's `Persist::state_in` before the call; and what the worker's `state_out`
  tells after it, kept in the requests' order for the answers a batch returns and no
  others. PySCF's request carries the frame and its reply tells the cold retries.
- **A start message** is the backend's own, written with `pool::Message` and read with
  `pool::Words`.
- **A call may depend on nothing else.** A surrogate with its signs drawn is no such
  backend, since its generator moves with every call.

**The tests** (`tests/pool.rs`, no PySCF; each worker is the test binary again, a
surrogate of the cone with its signs off):

- `two_workers_make_the_run_of_none`: the cone in each mode at dt = 2 to t = 600, two
  workers beside no pool: the `Outcome` to the bit, the evaluations and the overlaps.
- `a_batch_ends_at_its_refusal_whichever_was_first`: the third of five refused, once
  with the second answered after it and once with the fourth before it.
- `a_worker_killed_between_two_calls_is_named`, `a_worker_killed_in_a_call_is_named`:
  `worker 1 (pid 4242) died: signal: 9 (SIGKILL)`, from that call and every later one.
- `a_worker_that_refuses_or_babbles_is_named`: a backend not built, and a program that
  is no worker.

## Centroids, the screen and the cap (#5190)

What a real backend needs of the run, for aims-pyscf's spawning on
ethylene (`experimental/aims-pyscf/README.md`, "Spawning on ethylene").

**Each centroid carries its own electronic history** (`basis`, under
`Elements::Centroid`). A pair's centroid moves with its two TBFs, and an
SA-CASSCF started at the bra's point, half the pair's separation away, can
stall or land elsewhere. So a pair's first call starts from its bra's point
(the lower index: a child's pairs from the parent's), its states' signs the
bra's by the overlap's diagonal at `CENTROID_SIGN` (`note.md` §6, as
before), and every later call starts from the centroid's own last point,
its signs continued by the overlap's diagonal at `ROOT_FLIP`, as a TBF's
step is. A same-state pair's call takes the history too (as its start; it
asks no overlap). The history (geometry, `Carried`, signs and the
element's input there) rides in the basis and its step's cached end, and
in the checkpoint. A step's start rebuilt after a child joins finds each
old pair's history at the same centroid and takes its value there, with
no call.

**The screen** (`Basis::with_screen`, `basis::CENTROID_SCREEN` = 1e-3):
a pair with `|S^χ_ij|` under it makes no centroid call. Its same-state
element takes `½ (E_I(R_i) + E_I(R_j))` for `E_I(R_c)` (leaving the
energy out would shift the element by `E S^χ`, with `E` the total
energy), its coupling element in mode `Vector` is zero, and its history is
dropped, so that a pair coming back over it starts again from its bra.
`Record::screened` counts the skipped pair-ends at steps' ends. The
default is 0, none: the models' runs are unchanged, and aims-pyscf asks
for it.

**The cap** (`Spawning::cap`, `spawn::CAP` = 20, `Spawning::new`'s): a
spawn that would join a basis of that many TBFs is refused before any
evaluation, `Refusal::Capped(n)`, and listed in `Outcome::refusals`, at
every point it refuses.

`run::alone` is generic over the backend's `Carried`, so aims-pyscf builds
its initial basis with it.

## Amplitude substeps (`Settings::substeps`, #5422)

The amplitude step is one midpoint exponential per nuclear step,
`c ← exp(−i Δt ½ (M_n + M_{n+1})) c` with `M = S⁻¹ (H − i Ṡ)` (`note.md`
§8), and it misses Magnus's commutator term, `(Δt²/12) [M_n, M_{n+1}]`.
`Settings::substeps` (`Basis::with_substeps`, at least 1, default 1;
`run::alone` builds the basis with it, and a run refuses a basis whose
count is not its settings') splits it: `M` is interpolated linearly across
the step, `M(s) = (1 − s) M_n + s M_{n+1}`, and substep `j` applies
`exp(−i (Δt/n) M(s_j))` at its midpoint `s_j = (j + ½)/n`. No electronic
evaluation is added. `M` itself is interpolated, not `S`,
`H` and `Ṡ`. The count rides in the basis, the settings and the checkpoint.

`Step::drift_bound` takes the count: each substep misses `(Δt/n)²/12` of
the commutator of its ends, `[M_n, M_{n+1}]/n`, so the commutator term
falls as `1/n²`. The trapezoid's curvature term,
`(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`, does not fall: the interpolant is
linear, so what a curved `M` departs from it by is the same at every `n`,
and only a smaller `Δt` or an `M` evaluated inside the step reduces it.
On the cone that term is most of the bound.

It is second order in the substep. On the cone four substeps take out what
substeps can of the norm's drift, 58 %, and the population does not move
(`measurements.md`, "Amplitude substeps" and "What the amplitude step costs").

## A step that keeps the norm (`Settings::propagator`, #6210)

`Propagator::Midpoint`, the default, is the step above, to the bit.
`Propagator::Orthonormal { cut }` (`Basis::with_propagator`; `run::alone`
builds the basis with it) steps `S^{1/2} c` by a Hermitian generator, so the
norm is kept to rounding, and drops the directions of `S` whose eigenvalue is
at most `cut` instead of refusing a step: the derivation is `note.md`,
"Propagator". What a step dropped is in `Outcome::projected`, one entry a step
that left a direction out: its end's time, how many, and the norm lost,
which is not divided back in. It works in every coupling mode and with every
`Elements`, takes any Hermitian `S`, and rides in the basis, the settings and
the checkpoint.

A basis with directions near the cut takes 1e-6 or 1e-4 rather than 1e-8: the
rounding left in the norm grows as the cut shrinks. A swarm takes 1e-3, a drawn one
1e-3 to 1e-2: what is kept near 1e-6 carries the elements' errors into the amplitudes (`measurements.md`,
"Where a refusal looks, and why 33 fails"). On the cone the drift is
4e-13 against `Midpoint`'s 3.8e-5, at the same order in the amplitudes
(`measurements.md`, the same title).

## The crude elements (`Coupling::Crude`, #6220)

The third coupling mode, `note.md` sections 1 and 3 here: every pair element
from what its two TBFs hold at their own centres (energies, own gradient,
couplings to every other state) and one state overlap between them,
`electronic::Overlaps::between`. No centroid is evaluated. `S` couples the
states, so the populations are Mulliken shares, and no two TBFs need a
shared sign convention.

- `Basis::step_overlapping` steps it, over a backend with `Overlaps`; it
  steps the other modes too. `Basis::step`, which takes any `Electronic`,
  refuses the mode for a basis of several TBFs.
- `Basis::prepare` assembles the first point, which the norm and the
  populations of several initial TBFs need; its overlaps are the first
  step's.
- `Basis::with_screen` skips a pair's overlap call. Any `Elements` but the
  default is refused; `run_overlapping` runs it (next section).
- `Basis::with_curvature(K)` (#6235, `note.md` section 5) adds a curvature `K`
  common to every state, row-major D x D, which a checkpoint carries with the
  basis. The elements are then exact on a model with one `K` for all states.

The elements' error with and without `K`, and the norm's drift:
`measurements.md`, the same title.

## Runs in mode `Crude` (`run::run_overlapping`, #6232)

`run`, `start` and `resume` take any `Electronic` and refuse the mode by
name. `run_overlapping`, `start_overlapping` and `resume_overlapping` are the
same runs over a backend that also has `Overlaps`, in any mode, so a backend
without it still runs the others; `ensemble` runs every mode. `note.md`
section 7 here has the refusal and the kept points.

- **Spawning:** under `Spawning::span`, the default, a child is refused where its
  projection onto the span of the whole basis is above `spawn::OVERLAP_CAP`;
  without it, by the other modes' rule, its overlap with a TBF of its own state.
  Neither makes an overlap or an evaluation of its own. Under `span` a swarm
  starves the state it spawns to: by the crossing the neighbours' upper states
  span the lower one, and the child refused there would have left that span
  (`measurements.md`, "Does the basis converge to the grid?").
- **The cache:** a pair's overlap at a point is made once, kept by the two
  TBFs' identities and the point, across rebuilds, refined intervals,
  selections and a restart.
- **Several initial TBFs:** the run assembles their first `S` itself; a
  `swarm`'s norm then starts from the whole `S`, not from its captured
  fraction, which is the nuclear functions' alone.
- **Selection** needs a larger `epsilon`: elements between states fall off
  more slowly than in the other modes. On one sample of the cone the blocks
  part first at t = 646 at 1e-4, at t = 564 at 1e-3.

Counts of a kept and an uncached run, and the mode on the cone beside the other
two: `measurements.md`, "Runs in mode `Crude`".

## Where a refusal looks (`Spawning::tested`, `Spawning::parent_floor`, #6832)

By default a child is held to the refusal rule, `span` or the TBFs of its own
state, at one instant, the spawn. A first child then joins at the region's start,
where the basis may be nearer or further. `Spawning::tested` says where a first
child is tested, by the rule in force and the same cap, 0.6:

- `Tested::Spawn`, the default: at the spawn, before the back-propagation.
- `Tested::Entry`: at the region's start alone, against the basis it would join. A
  child the spawn's test would refuse can join.
- `Tested::Path`: at every point of the run from the spawn back, by the largest. The
  spawn is tested first, and a child refused there is not propagated back.

A repeated child, and a first child with no back-propagation, joins where it is
made and is tested there under each. After a first child is refused its parent
goes on spawning repeats, tested at the spawn.

`Spawning::parent_floor`, none by default, refuses a child whose overlap with its
parent at the spawn, after the momentum change, is under it. The two share their
centre there, so it measures the momentum change alone.

The refusal names its test: `Refusal::Overlapped` at the spawn, `AtEntry`, `OnPath`
(the largest of the path) and `Apart` (the overlap with the parent). All but the
repeated children's `Overlapped` are listed in `Outcome::refusals`.

**What it costs.** No evaluation: the tests read the points the back-propagation
and the run hold, so a child refused at the entry or on the path costs what the
admitted one had up to there. A child `Entry` refuses that the spawn's test would
have refused costs its back-propagation too. In mode `Crude` under `span` the
tests need the child's overlaps with the basis: at the region's start they are the
ones it joins with, kept. Within the path they are the pairs and points the
admitted child has too, but one that `Path` admits makes them twice, since run
forward it returns to those points to rounding only.

`run::tests::a_child_is_tested_where_it_is_asked_to_be` has a TBF the child crosses
at the region's start (refused under `Entry` and `Path`) and one midway (under
`Path` alone), with the counts; `a_resumed_run_repeats_its_refusals` the restart.
On the cuts neither `Entry` nor `Path` is better by the criterion set, and `Path` is
all but the spawn's test (`measurements.md`, "Where a refusal looks, and why 33
fails"); `parent_floor` is not measured.

**How many a region makes** (#7072). Two settings, unset by default, bound the
children from the other side. `Spawning::repeats` is the most repeated ones a parent
makes in one coupling region: 0 is `repeated` off, 1 a second child displaced in time
from the first by as much as the overlap asks. `Spawning::overlap_cap` stands for the
0.6 in every test above: nearer 1, the children come closer together. On pyrazine,
at 20 TBFs, neither does better than the defaults (`measurements.md`, "What the
rest of the samples' error is").
`run::tests::a_region_makes_as_many_repeats_as_asked` has both, and a restart after
the last child asked for.

## Refused steps retried finer (`refine`, `run::Settings::refine`)

A step a real backend cannot take whole is retaken in smaller pieces
(#5420). `Settings::refine` is `Option<Refine>`, `None` by default: every
step whole, the first refused one stopping the run, as before. `Refine {
levels, energy, least }` (`Refine::default()`: 3, 1.0, 0) takes each
interval of the grid `[t_n, t_n + dt]` as `2^k` equal substeps from `k =
least`, the whole basis (TBFs and amplitudes) together. A substep is
refused by the backend's `NotConverged` (after its own cold retry), by an
overlap diagonal under `ROOT_FLIP` (a TBF's root flip, or a centroid's sign
against its last point), or by a TBF whose classical energy changes over
the substep by more than `energy` times velocity Verlet's estimate
`2 h² max|H₂|` (`refine::estimate`). On a refusal the interval's start is
restored, the basis as it was with every TBF's and centroid's `Carried`,
and the interval retaken at `k + 1`; a refusal at `k = levels` stops the
run with `run::Error::Floor`, naming the interval's time, the substep's
size and the trigger. A first child's back-propagation is refined the same
way, step by step. `Outcome::rejections` counts the refusals by trigger.

The grid stays `dt`: the output, the checkpoints, the spawn watch, the
norm's track at the steps' ends and the points a rebuild goes back to are
on it. The cache keys a step's evaluations by the interval, its level and
the substep (the interval's start, which every level shares, at level 0),
and keeps a `NotConverged` refusal too, so a rebuild repeats no call and
counts its refusals again; the checkpoint holds both, with the settings'
`refine` and the record. An interval's end depends on the level it was
taken at, so the cache keeps the level each interval was last accepted at,
and an interval accepted at another level (a child's refusal after a
rebuild) drops what was kept past its end, the children made there
included; a spawn's key and a child's identity carry the level of the
interval their point lies within (#5564). Each kept evaluation holds its
geometry, and a lookup checks it in a debug build.

**The estimate costs no evaluation:** it is `trajectory`'s tests' bound,
`|H₂| ≤ |vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24`, with the curvature along the
substep from its two ends' gradients (`h² vᵀ∇∇E v ≈ ΔRᵀ ΔG`) and the
gradient term the larger end's: `|ΔRᵀ ΔG|/6 + h² max ∇Eᵀ M⁻¹ ∇E/12`. The
factor's default is 1, since the estimate is already a bound at leading
order.

**A norm that changes is a refusal too, if bounded** (#7068). Both bounds are
`Option<f64>` in the settings, not in `Refine`, and `None` by default:

- **`Settings::norm_step`** is the most `c†Sc` may change by over one step, or one
  substep under `refine`, up or down. Past it the step is retaken finer
  (`Trigger::Norm`, counted in `Rejections::norm`), read after the energy's trigger;
  without `refine` the run stops with `run::Error::NormStep`: the time, the change
  and the bound. `Midpoint`'s change is third order in the step, so a halving leaves
  an interval a quarter of it.
- **`Settings::norm_run`** is the most it may have drifted by since the start
  (`Outcome::norm_drift`, so from the start's own norm, a swarm's captured fraction,
  and not from what was pruned). The run ends at the first point past it with
  `run::Error::NormRun`: the time, the norm, the drift and the bound. No retry: the
  last checkpoint is of a point before it.
- **Under `Propagator::Orthonormal`,** which keeps the norm of what it carries, they
  are on what a step projected out, and on its sum over the run
  (`Outcome::norm_bound`). What a cut leaves out does not shrink with the step where
  `S` itself has a direction under it: `norm_step` then ends at the floor.
- **A point counts when it is reached,** as with every refusal, though a rebuild for a
  child might have gone back past it.

On the run of three TBFs that loses 1.3e-4 (`measurements.md`, "The crude elements")
at half its largest step's change: `measurements.md`, "Refused steps retried finer".

What its tests hold: `measurements.md`, the same title.

## A state that exchanges whole (`Settings::flip`, #6833)

A TBF that meets an intersection head on, or passes it closer than about a
twentieth of a step, has its state I turn into another, J, within one step.
`trajectory::Flip` says what then:

- `Flip::Refuse`, the default: the step is a root flip, refused, or retaken finer
  under `refine`. On the symmetry plane no step is fine enough.
- `Flip::Follow`: where the state went whole, `|U_II|` under `ROOT_FLIP` (0.1)
  and `|U_IJ|` over `WHOLE` (0.9), the TBF goes on as one on J. Its label
  changes; its centre and momentum do not, and nothing is rescaled: `E_J` after is
  the continuation of `E_I` before. J's sign is the one that continues I. Any
  other flip is refused as before: a state split between two others, a cycle of
  three, or one the TBF is not on.

**Everything the run holds by state goes with it**: the couplings the TBF stores,
the watch and the open coupling region towards J (now towards I, with the first
child it has or is still to have), the pairs' centroid histories, which start again
from their bras, and in mode `Overlap` the step's `τ̄`. A child is made from its
parent as it was at the maximum, before the flip or after, and one propagated back
through a flip follows it. A centroid whose state went whole is continued the same
way. `tbfs.txt` and `amplitudes.txt` have the new state from the step's end on, the
populations read it, and a checkpoint carries it.

**It costs** one evaluation at the new centre, carried from the step's own, for J's
gradient and couplings.

**What is continuous.** In mode `Crude` the TBF's function is its state frozen at
its centre, so the relabelled function is the same one, and `S` with every other
TBF is continuous. In `Vector` and `Overlap` the function follows r, and `S` is 0
between states: when one of several TBFs flips, its overlaps with those that have
not yet are dropped, and with those that have, or are on J, made. `Orthonormal`
keeps the norm through that and `Midpoint` does not.

**The energy check of `refine` still holds a followed step** to its estimate. Past
the intersection at y the potential departs from the straight continuation by
about `κ y²/2x`, and a step that misses that by more than the estimate is refused.

**It does not split the population.** A TBF that goes through on the symmetry plane
has no coupling along its path, so it spawns nothing and all of it goes to the lower
state, where the grid's packet leaves 0.42 above: a TBF is its centre here, and the
part of the packet that passes beside the intersection is not in it. On the cone at
offset 0 the lattices of 1, 3 and 5, all of whose TBFs are on the plane, give 1.0
against 0.58 in every mode. The lattices of 9 and 15 have TBFs off it, and split:
`Crude` comes within 0.01 to 0.10, `Overlap` is 0.04 above at 9 and 0.25 below at
15, all but one at the cap of 60, and `Vector` is still refused, for a centroid's
sign.

`run::tests::a_followed_flip_keeps_the_energy_and_the_grids_population` has the
uncoupled cut against the grid, and
`a_region_and_a_restart_go_through_a_followed_flip` the region, the cache and the
restart. `converge --flip` runs the lattices; the rows are in `measurements.md`, "A
state that exchanges whole".

## A smaller step inside a coupling region (`Refine::coupling`, #5429)

A refusal refines an interval only after the fact, and the spawn watch
still read `Λ` on the `dt` grid, so a step that steps over a narrow
coupling misses it in both modes. `Refine::coupling` (0 by default: off,
every point on the grid, the run as before) chooses the small step in
advance: an interval with a coupling region open at its start (any TBF's
`Λ` towards any state above the spawn threshold, the region's own test) is
taken at level `coupling`, `dt / 2^coupling` (2, `dt / 4`, is openfms's
ratio; `least` if that is higher), and every substep's end is a point of
the run. An interval taken whole that starts with no region open and ends
with one is refused, `Trigger::Coupling`, counted in
`Outcome::rejections.coupling`, and retaken at the level.

On those points lie the watch, its maximum, the spawn point, a region's
start, the steps a first child is propagated back over (each the run's
own, the Verlet bar's `Δt` the largest of them) and the points a rebuild
goes back to. A point is the grid's point and the substep within its
interval, in lowest terms (`run::Tick`), in the record's times, the cache's
spawn and back-propagation keys and the children's identities, and the
checkpoint, which holds each snapshot's point and its interval's level. A
substep refused within such an interval (the backend, an overlap, the
energy) retakes the interval from its start one level finer, its points
dropped, so the snapshots and the cache are kept from the start of the
interval of the earliest point a rebuild can go back to. The output files
stay on the `dt` grid, and a checkpoint is written at the grid's points
only; the selection (#5424) runs at the grid's points too, reading "no
region open" from the watch as the substeps left it.

On the narrow cut at dt = 16 the population is within 3e-4 of dt = 1 with
`coupling = 4` and up to 0.010 off without (`measurements.md`, the same title).

## Elements from the TBFs' own centres (`Elements::Centres`, #5421)

With one electronic evaluation costing minutes, the centroid calls (one a
pair, each step's end) are most of a run with several TBFs.
`Elements::Centres` builds every pair element from what each TBF already
holds at its own centre, and makes no pair call:

- **Same-state pair** on state I:
  `H_ij = T_ij + ½ [E_I(R_i) + E_I(R_j)] S^χ_ij`, the screen's form under
  `Elements::Centroid`.
- **Cross-state pair, mode `Vector`** (i on I, j on J): `note.md` §6's
  element `H_ij = −S^χ Σ_k d̄_k w_k / m_k` with `d_IJ(R_c)` replaced by
  `d̄ = ½ [d_IJ(R_i) + d_IJ(R_j)]`, each `d` the one its TBF stores (the
  one its spawn watch already asks for, `run::couplings`), in its own
  sign convention: TBF i's `d_IJ`, and TBF j's `d_JI` negated
  (`basis::centres_coupling`); the other triangle takes `d_JI = −d̄` as
  before. A child's signs are its parent's at the spawn point and each TBF
  continues its own by its step overlap, so the two conventions are
  related by transport along the two paths. Nothing relates two initial
  TBFs' conventions, so `Basis::with_elements` refuses `Centres` in mode
  `Vector` on a basis of more than one TBF, by name.
- **Cross-state pair, mode `Overlap`**: unchanged, `−(i/2) S^χ (τ̄⁽ⁱ⁾ + τ̄⁽ʲ⁾)`
  is centre-only already; under `Centres` this mode makes no pair call at all.

No centroid history is kept, the screen (`Basis::with_screen`) does not
apply, and the checkpoint writes the variant as `Centres`. In a debug
build `assemble` checks every assembled `H` Hermitian within 1e-14 of its
largest element (all elements, all modes), which every test's run holds.

Against the centroid's elements, in counts and in the population, on the cone and
on pyrazine: `measurements.md`, the same title and "The modes at the TBFs' own
centres, and the cap".

## Stochastic selection by coupled blocks (`selection`, `run::Settings::selection`)

The number of TBFs is the cost of a run, and a spawned child that has moved
off its parent costs a step and a centroid per pair for the rest of it
(#5424). `Settings::selection` is `Option<Selection>`, `None` by default
(the run as before, to the bit). `Selection::Energy { epsilon, seed,
stream }` is SSAIMS, the stochastic-selection AIMS of pySpawn17 and
openfms's energy-based selection (B. F. E. Curchod, W. J. Glover and
T. J. Martínez, "SSAIMS: stochastic-selection ab initio multiple
spawning", J. Phys. Chem. A 124, 6133 (2020)):

- **When:** once after each accepted grid step, at a point where no TBF's
  coupling to any state is in a region (no watched `Λ` above the spawn
  threshold, so no first child still to be made), so a rebuild never goes
  back past a selection and neither the generator nor the record is in the
  snapshots.
- **Blocks:** TBFs `i` and `j` are coupled when `|H_ij − Ē S_ij| ≥
  epsilon`, `Ē = Re(c†Hc) / c†Sc`, with `S` and `H` the last accepted
  substep's end; the blocks are the graph's connected components
  (`selection::blocks`). With one block nothing is drawn.
- **The draw:** block `α` is kept with probability `c_α† S_αα c_α` over the
  blocks' sum, one uniform draw from ChaCha8 seeded by `seed` on `stream`
  (`run::ensemble` puts sample k on stream k); the kept amplitudes are
  scaled by `√(c†Sc / c_α† S_αα c_α)`, so `c†Sc` is what it was.
- **After:** the other TBFs leave the basis with their pairs' centroid
  histories, their watches and regions, and the last step's `M_n`; the
  basis is assembled again at its next step as after a spawn, each kept
  pair's start taken from its centroid history with no call. Their
  identities stay in the cache until its cut passes them.
- **The record and the checkpoint:** `Outcome::selections` lists each
  selection that drew (`Selected`: the time, the TBFs kept and dropped by
  their index before it, the probability); the checkpoint holds the
  settings' `selection`, the generator's seed, stream and word position,
  and the record.

## Selection at the decoherence time (`Selection::Decoherence`, #5428)

`Selection::Decoherence { epsilon, seed, stream }` is openfms's AIMSWISS
(Y. Lassmann and B. F. E. Curchod, "AIMSWISS—Ab initio multiple spawning
with informed stochastic selections", J. Chem. Phys. 154, 211106 (2021),
doi:10.1063/5.0052118),
beside SSAIMS above: the selection of `Selection::Energy`, at the same
points, by the same draw, with one more way for a parent and its child to
fall apart.

- **`τ_D`:** each spawn records `Spawn::decoherence`,
  `τ_D = 1 / √(Σ_k (F_k^parent − F_k^child)² / (4 α_k))`
  (`selection::decoherence_time`), from the parent's force at the spawn
  point and the child's start's, both already held (no evaluation is
  added), and the widths `α_k`. The spawn time is the coupling maximum's
  (`Spawn::time`), not the time a back-propagated child joins at. Equal
  forces give `τ_D = ∞`. Every spawn records it, under any selection.
- **Due:** from the first point at or after `Spawn::time + τ_D` at which a
  selection is made (no region open), the edge between that parent and
  child is left out of the coupling graph (`selection::due`,
  `selection::blocks`' `removed`). If the two are still connected through
  other TBFs, it is tried again at each later point; a selection that puts
  them in different blocks drops one of them, which clears the pair. Every
  child has its own time.
- **The record and the checkpoint:** `Selected::separated` lists the due
  pairs a selection put in different blocks, by their indices before it:
  the pairs that triggered it. The pending times are no state of their
  own: `selection::due` derives them from the spawns' records (each with
  its `τ_D`) and the selections', both in the checkpoint, mapping a
  spawn's indices on through the selections after its join (none is at a
  join's time: a child joins inside a coupling region).

**Neither is recommended.** On the cone, read out just past the passage, a
selection saves 20 to 27 % of the evaluations at offsets 0 and one width and
raises the standard error 1.3 times, which 1.7 times the samples repay; on
ethylene it drew nothing in 150 a.u. (`experimental/aims-pyscf/README.md`,
"Selection"). On pyrazine in mode `Crude`, run 100 fs past its passage, evaluations
times variance are 1.5 to 2.7 times those with none, at `epsilon` from 1e-5 to 1e-3,
the smallest the least bad, and `Decoherence` is no better (`bath samples
--selection`). `measurements.md`: "Selection by coupled blocks", "Selection at the
decoherence time", "Selection on the cone", "Selection in mode `Crude`".

## A TBF that carries nothing is removed (`run::Settings::prune`, #6830)

A TBF with no population and no neighbour costs an evaluation a step to the end.
`Settings::prune` is `Option<Prune>`, `None` by default (the run as before, to the
bit), openfms's `remove_dead`; `Prune::default()` is a `population` of 1e-3 and a
`time` of 200 a.u.

- **Dead** is a Mulliken population `Re(c_i* (S c)_i)`, not divided by the norm,
  under `population` in magnitude, and a nuclear overlap `|S^χ|` with every other
  TBF, on any state, under `basis::CENTROID_SCREEN` (1e-3). In mode `Crude` the
  population takes `S` across the states.
- **When:** each TBF has a clock, read at every point of the run, that a point at
  which it is not dead stops. It is removed at the first point of the grid more than
  `time` after its clock began. Three things only put that off: a coupling region
  of its own; a region of any TBF whose first child is not made yet, since the
  back-propagation goes back to a basis that holds it; and a child joining at that
  very point. The last TBF stays.
- **No renormalisation.** What the norm falls by is summed in `Outcome::pruned`,
  and `norm_drift` is that of the norm with it. It is the TBF's population, and
  what it still overlapped the others by. `Outcome::removals` lists each removal
  (`Removed`: the time, the TBFs kept and dropped by their index before it, the
  norm); a `Spawn`'s indices are those before the removals after it.
- **No evaluation** is made for it again, and none anew for the TBFs left, but for
  the nodes at one point under `Elements::Quadrature`, which are never kept.
- **With a selection** the selection goes first, and scales to the norm as pruned.
- A checkpoint holds the clocks, the sum and the removals.

**It buys nothing on pyrazine**, the one model it was tried on: over 30 samples in mode
`Crude` it removes two TBFs in all, and the evaluations and both populations are
what they are without it. The model is bound, so its TBFs stay within reach of each
other. It is for a system that comes apart, and none has been measured: on
ethylene, in runs that stopped before its default `time` could pass, it removed nothing
(`measurements.md`, "Pruning dead TBFs"; `bath samples --prune` runs each row
without it and with it).

## Initial conditions from normal modes (`hessian`, `initial`)

Molecular initial conditions with no electronic structure (#5187). Atomic
units throughout: bohr, electron masses, hartree/bohr², `ω` in hartree.

**The Hessian file** (`hessian::Hessian`, `read`/`load` and `write`/`save`):
plain text, written by this crate and by aims-pyscf's Hessian (#5184).
`#` starts a comment and blank lines are skipped; then

```text
atoms <N>
<symbol> <mass> <x> <y> <z>        N lines, one per atom
hessian
<3N values>                        3N lines: row 3a + c is atom a's coordinate c
```

Every float is written with Rust's `{:e}`, the shortest text that reads
back to the same bits, so a write then a read is exact. The reader refuses
a malformed file naming the line (a short row, a missing row, a bad count,
a mass that is not positive, text after the matrix); it takes the matrix as
written, and the normal modes use its symmetric part `(H + Hᵀ)/2`, so a
finite-difference Hessian's asymmetry needs no handling by the writer.

**Normal modes** (`initial::NormalModes::new`): the mass-weighted Hessian
is diagonalized in the orthogonal complement of the rigid motions, three
translations and one rotation about each principal axis whose moment is
not zero. A geometry is linear when its smallest principal moment is below
`initial::LINEAR` = 1e-6 of its largest, so it has 3N − 5 modes, else
3N − 6: the count comes from the inertia tensor, never from the Hessian's
small eigenvalues. A mode with `ω² ≤ 0` is `Error::Imaginary`, naming it
(0-based, ascending). The eigensolver is a cyclic Jacobi in the module, no
dependency: the matrices are 3N ≤ ~30.

**Sampling** (`NormalModes::sample(seed, index)`): per mode, ascending,
`q ~ N(0, c/(2ω))` then `p ~ N(0, c ω/2)`, `c = coth(ω/2kT)` (the harmonic
Wigner distribution at `NormalModes::at_temperature(T)`, kelvin; 0 K by
default, `c = 1`). `NormalModes::frozen(&[k, …])` leaves modes at their
minimum, `q = p = 0`, and refuses one past the mode count
(`Error::NoMode`); neither changes the other modes' deviates. Back to
Cartesian `x = x₀ + M^{-½} L q`, `p = M^{½} L p_q`. ChaCha8 seeded by
`seed` on stream `index`, so a sample depends on the two alone. The
displacement's second-order angular momentum is removed at the sampled
geometry (`I ω = J`, `p_a −= m_a ω × r_a`), so every sample has zero net
linear and angular momentum; for a linear reference only the components
across the axis are removed, the axial one being the bends' vibrational
angular momentum. The removal is over all modes, so it leaves a frozen
mode a second-order momentum. `Sample::gaussian(widths)` is the zero-phase
TBF.

**Widths** (`initial::Widths`): `α` in `exp(−α (x − R)²)`, bohr⁻².
`Widths::default()` is H 4.7, C 22.7, N 19.0, O 12.2, from J. L. Thompson,
C. Punwong and T. J. Martínez, "Optimization of width parameters for
quantum dynamics with frozen Gaussian basis sets", Chem. Phys. 370, 70
(2010), the widths FMS/AIMS codes use. `Widths::set` overrides or adds an
element for a run, and `Widths::per_coordinate(symbols)` is the run's one
width vector, the same for every TBF; an element with none is
`Error::UnknownElement`.

**A swarm** (`initial::swarm`, `run::swarm`, #6222; `note.md`, "A coherent
start"): one packet expanded over several TBFs that interfere, in place of
one TBF with `c = 1`. `Placement::members(packet, n)` places them, as seeded
draws from the packet's Wigner distribution (`scale` times as wide) or as a
phase-space lattice grown by shells from the packet itself; the first n are
the first n of a larger set. `initial::swarm(packet, members, cut, floor)`
gives `c = S⁻¹⟨χ_i|ψ_0⟩` and the fraction of the packet they hold, and
refuses one under `floor` (`Error::Captured`). Directions of `S` under `cut`,
the propagator's cut, are left out and not counted. `run::swarm` makes the
basis, as `run::alone` does for one TBF; it relates the members' signs, one
evaluation a member and more where two states overlap by under ½, so
`Elements::Centres` takes a swarm in mode `Vector` too.

In many coordinates a full draw holds almost nothing of the packet: its
overlap with it is about `e^{−D/4}`, 0.01 at 18 coordinates. There put the
packet in the list, or draw at a smaller scale.

What the samples and the swarms were checked against: `measurements.md`, "Initial
conditions".

## A potential coupling between states (`Point::potential`, #6828)

A backend may leave states undiagonalised against each other and return what
couples them as a potential: `Want::potential` asks, and `Point::potential` is
`W_IJ` in hartree, real, symmetric and zero on the diagonal, or `None`, as every
backend but the one below answers. In modes `Vector` and `Overlap` a pair of
TBFs on two states then has `⟨χ_i|W_IJ|χ_j⟩` in `H` beside its derivative
coupling, by the run's `Elements` (`note.md`, "A potential coupling between
states"), and mode `Crude` has an element of its own.

- **The model:** `LvcSurrogate::with_blocks` takes a partition of the diabatic
  states, diagonalises `W` inside each block, and returns the rest as the
  potential. A state keeps its number where two blocks' energies cross, so the
  energies ascend within a block only. A block of one state is that diabatic state.
- **No `d_IJ` across blocks:** `Electronic::derivative_coupled` says which pairs
  have one, and the pair elements ask for no other. One asked for all the same is
  refused, `electronic::Error::AcrossBlocks`. A TBF that `run::alone`,
  `run::swarm` or a spawn makes stores no pair across blocks; `run::couplings`
  lists every other state all the same.
- **What it asks:** under `Centroid` a pair on two states is one evaluation in
  mode `Overlap` too, where it was none; one skipped by the screen takes the mean
  of the two centres. Under `Centres` none.
- **Mode `Crude`** (#7070) takes each TBF's own row of `W` through the overlap the
  pair has anyway, `crude::operator`: no evaluation, no overlap more, and no
  `Elements` to choose. It is exact where the operator does not depend on r, though the
  states turn between the two centres. A TBF there stores its `d_IJ` within its
  block, all of them.
- **Not here:** its gradient makes no force.

## Children made by a potential (`Spawning::potential_threshold`, #6839)

Under `Spawning::potential_threshold`, none by default, a TBF on I also makes
children on a state J a potential couples it to. The strength it watches there is
`spawn::potential_strength`, `|W_IJ| / |E_I − E_J|` at its centre, dimensionless:
openfms's rule for an intersystem crossing. All else is as for `Λ`: the region is
where it is above its threshold, the first child is made at its maximum (for a
constant `W` the point where the gap is least), propagated back to the region's
start, and refused by the same tests. `Spawning::beside` makes others with it. A pair with a `d_IJ` keeps `Λ` and
`Spawning::threshold`, so one run can have both.

- **The momentum is rescaled whole,** `Direction::Momentum`: there is no coupling
  vector. With the threshold set, a run over blocks along another direction is
  refused before its first step, `run::Error::Direction`.
- **Modes:** every one, any `Elements` it takes; the region is read at the TBF's
  centre under a quadrature too. No `d_IJ` is asked across the blocks.
- **The strength is infinite at a crossing,** so a threshold sets the region's
  length and not whether a child is made, unless it is so high that no step's end
  lies above it. Under a threshold `x` a constant `W` between slopes `ΔF`
  apart has the region within `W / (x ΔF)` of the crossing. Too short a region
  loses population: by one child on the crossing below 0.05 to 0.2 agree to 0.007,
  and 0.5 gives 0.26 for 0.42.
- **One child is too few for a slow passage.** On `models/crossing.toml`, the wide
  cut's two diabats, 0.419 crosses where the grid has 0.485, whatever the mode or the
  elements. What is lost is the one child's (`note.md`, "A potential coupling between
  states"): in one coordinate every later child has the first one's energy and point,
  so its path, and is refused as overlapping it.
- **`Spawning::beside`, none by default, makes more with the first:** `each_side` of
  them either way of its momentum, along the difference of the two forces, the
  direction it parts from its parent in, each at the `overlap` `|S^χ|` from the next.
  Seven, at 0.85, put 0.458 across at the threshold 0.1 and 0.485 at 0.05
  (`measurements.md`, "A crossing by a potential"). They are the run of TBFs placed by
  hand at the same point and momenta, to the bit (#7069).
  - **Their energy is not the parent's,** by up to `P Δ/m` for an offset `Δ`:
    `Spawn::energy_error` has it, and `Spawn::beside` the offset. A TBF's own
    energy is kept as before, and the first child's is still its parent's.
  - **They are past the overlap cap among themselves** and held to it, and to
    `tested` and `parent_floor`, against the TBFs already there. `Spawning::cap` drops
    the outer ones first. One refused is listed at the time the others joined.
  - **None of them spawns at the crossing it was made at.** Each passes it at its own
    time, and with children of its own there they filled the cap of 20 and the
    population was one child's.
  - **Take a threshold low enough,** 0.05: joining where the coupling is on already
    they answer to its sudden start, which one child, still far from its parent
    there, hardly feels.
  - **Take `Propagator::Orthonormal`:** they are near-dependent by design. `Midpoint`
    gives the same population and lets the norm go by 2.5e-7.
  - **In mode `Crude`** (#7070) the seven put 0.487 across at the threshold 0.1 for the
    evaluations of `Centres`, where the centroid and the centres put 0.458: what those
    leave out there is the energy between children of different momenta, which
    `Quadrature(7)` has for 23 times the evaluations (`measurements.md`, the same title).
- **Not here:** an ab initio spin-orbit coupling, a triplet's components.

## Under a light pulse (`Settings::field`, #6840)

`Settings::field` is a `field::Pulse` and its polarisation, one number per
component of the backend's dipoles, from the run's t = 0. `H` gains
`−Σ_c ε_c(t) ⟨χ_i|μ^c_IJ|χ_j⟩` on every pair of TBFs, on one state too, by the
run's `Elements` or mode `Crude`'s own; each amplitude substep reads `ε` at its own midpoint
(`note.md`, "A field"). `None`, the default, is no field.

- **The dipoles:** `Want::dipoles` asks, and `Point::dipoles` is one symmetric
  N × N matrix per component, in e·bohr. `LvcSurrogate::with_dipole` gives a model
  constant ones between its diabatic states. A component with a field and no
  dipole is refused, `basis::Error::NoDipole`.
- **No force:** the dipole's gradient is left out, on the diagonal as off it
  (Condon), so the TBFs move on the field-free energies.
- **Children:** with `Spawning::potential_threshold` a TBF makes one child per state
  by the pulse, at the maximum of `|Σ_c μ^c_IJ ε_c|` with the carrier left out,
  its region where that over `|E_I − E_J|` is above the threshold. The child has its
  parent's position and momentum there, with no energy match: the gap is the
  photon's, and is the spawn's `energy_error`. The threshold is one number for a
  potential and for a field.
- **Back-propagation is needed.** By `Spawning::back_propagation`, the default, the
  child joins at its region's start. Without it, joining at the top, it misses
  the pulse's first half: on the wide cut the upper population is 0.034 where the
  grid has 0.131, and 0.1235 with it (`measurements.md`, "A pulse on the wide cut").
- **What it asks:** under `Centroid` every pair not under the screen is an
  evaluation, in mode `Overlap` pairs on two states too; under `Centres` none.
- **The substeps resolve the carrier and the gap, not dt.** The element between a
  TBF and its child turns by `Δ dt` a step. It is interpolated across the step with
  that turn taken out and put back at each substep's midpoint (#6976; `note.md`, "A
  field"), so dt has the nuclei's motion alone to resolve: at ethylene's gap,
  0.375, dt = 5 keeps 0.9965 of the transfer, where a line kept 0.535
  (`experimental/aims-pyscf/README.md`, "Under a light pulse"). `Refine::coupling`
  does not follow the field, and `norm_bound` reads it at the steps' ends only.
- **A state followed through an exchange** (`Settings::flip`) keeps the pulse's
  region and its one child, by the new label.
- **Mode `Crude`** (#7076) takes each TBF's own row of the dipole, its state's moment
  in it, through the overlap the pair has anyway, `crude::operator`: no evaluation
  and no overlap more. It is exact for a dipole constant between diabats, however the
  states turn. On the pulse above its upper population is 0.1283 where the grid has 0.1308.

## Boys diabats (`boys`, #6844)

The orthogonal `U` that maximises `Σ_k Σ_A (UᵀO_kU)_AA²` over a stack of
symmetric matrices, a property's components among the states: for the dipole,
Boys' diabats. No mode of the engine uses it; it measures whether the rate at
which `U` turns is a coupling a run could take.

- **`boys::maximize(stack)`**: Jacobi sweeps from `U = 1`, each pair turned by its
  closed-form angle, until a sweep turns none by 1e-12. Two states are one
  rotation. Of 400 seeded stacks of 2 to 5 states half converge in ten sweeps or
  fewer and the slowest in 132, where the functional is almost flat along one
  rotation. It is each pair's maximum, not proved the highest of all.
- **`Diabats::following(previous, overlap)`**: the order and signs of the last
  point's diabats, by their overlap through the state overlap `S`, returned with
  the smallest matched one. The stack goes in with the signs `S` has.
- **Two rates**, both read by `basis::npi`, the reading mode `Overlap` gives `S`:
  - `boys::turn` is `U(t) U(t + dt)ᵀ`, how the adiabats turn on the diabats: the
    rate to set beside `d_IJ · v`.
  - `boys::between` is `U(t)ᵀ S U(t + dt)`: the derivative coupling the diabats keep
    between them. For two states the two add up to `npi` of `S`, so it is what the
    first lacks. It is zero for exact diabats, and `turn` alone then is the coupling.

Checked (`cargo test --release --locked --lib boys`, 7 tests):

| Check | Bar | Measured |
|---|---|---|
| Every pair's angle after convergence, 400 seeded stacks of 2 to 5 states and 1 to 4 matrices | 1e-10 | 6.6e-13 |
| The largest fall of the functional over a sweep, of its value | 1e-14 (rounding) | 6.6e-16 |
| Two states against the closed form taken by square roots, 200 stacks | 1e-12 | 3.9e-16 |
| `U0` back from `U0ᵀ D_k U0`, 200 stacks of 3 | 1e-10 | 1.5e-15 |
| The rate against `d_01 · v` at the step's middle, a straight passage 0.5 bohr from the cone's intersection at 0.01 bohr/a.u., dt = 4, 2, 1 | `dt² (v/b)³ / 24` = 5.333e-6, 1.333e-6, 3.333e-7 | 5.277e-6, 1.330e-6, 3.331e-7 |

The last bar is the difference's own error: a step's mean of
`ω = ½ (v/b) / (1 + (vt/b)²)` is off its middle value by at most
`dt² max|ω̈| / 24`. A property whose axes turn by `β` against the model's diabats
gives a rate off by `β̇`: at `β = 0.05 tanh x` the two integrals differ by 0.0999,
`β`'s whole change.

Along a molecule's passage: `experimental/aims-pyscf/README.md`, "Boys diabats
along a passage".
