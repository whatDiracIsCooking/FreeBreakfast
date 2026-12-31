# `step_basis`: the carried step over smaller orbital sets

**Leaving hydrogen's p shell out of cc-pVDZ takes 38 % off the L-RSB
geometry's run and changes the gap by 2.6 meV there.** Over the three systems
it moves the gap by at most 8.9 meV and the coupling by at most 2 %, but every
C-H bond's force by about 3e-3 hartree/bohr. 6-31G* has the same number of
functions, costs the same and is further off (#7697).

| Set | AOs, full L-RSB | Virtual orbitals | Verdict |
|---|---:|---:|---|
| cc-pVDZ, in use today | 530 | 431 | The reference below |
| cc-pVDZ, no p on H | 422 | 323 | Port, if its change of model chemistry is accepted: about 27 % of the GH200's step, computed |
| 6-31G* (5D) | 422 | 323 | No port: no cheaper than the row above, with the L-RSB geometry's gap 30 meV and its coupling 10 % off |

Every table is in [`tables.md`](tables.md), and the bonds' and the fit's are in
[`bonds_fit.md`](bonds_fit.md).

**No number here is an error against a complete basis.** Each is the distance
from cc-pVDZ, which is itself a small set. The auxiliary set is
cc-pVDZ-JKFIT throughout, so for the two smaller sets the fit is no longer
matched to the orbital set. That costs no more than the fit costs cc-pVDZ
itself ([below](#the-unmatched-auxiliary-set)).

## What ran

- **PSB3 and decapentaene:** the path of
  [`../step_redundancy/`](../step_redundancy/workstation.md) (`converged`,
  `earlier`, `previous`, `step`), read at `step`. **The L-RSB geometry at
  CAS(10,10):** `converged` and one `cold` run. The cc-pVDZ rows are that
  harness's configs, unchanged.
- **The card:** one gfx1200 (16 GB, HIP), under its lock, one run each, the
  release binary at e30e0c360. The RTX 3080 made only plans. Seconds are the
  gfx1200's, on a shared box.
- **The cut set** is `cc-pVDZ-no-H-p.json`: cc-pVDZ's H, C and N with
  hydrogen's p shell deleted, read by path. `data/basis/` has since carried it
  by name (#7731), and the bonds and the fit below read it so.
- **Its SAD guess is computed,** since only a carried set has stamps. The
  `guess` step takes 1.8 ms at most on the small systems, and no longer than
  the others' on the L-RSB geometry.
- **Every run converged** at the step's tolerances: the CASSCFs' orbital
  gradients are under a quarter of their bars, and the Z-vectors end at 0.37 to
  0.63 of theirs.

## The active space in each set

| System | The rule, in every set | Least overlap with cc-pVDZ's active space |
|---|---|---:|
| PSB3, CAS(6,6) | The SCF's six frontier orbitals | 0.9992 |
| Decapentaene, CAS(10,10) | The five occupied π orbitals and the five lowest virtual ones, π by its weight on the functions odd in the plane. Over cc-pVDZ this gives the config's own list | 0.9994 |
| The L-RSB geometry, CAS(10,10) | cc-pVDZ's start, projected onto the set | 0.9992 |

- **The overlap** is the smallest singular value between the two converged
  active spaces, over both smaller sets. At 1 the spaces are the same.
- **The indices differ in 6-31G\*:** decapentaene's active virtuals are 36,
  37, 38, 41 and 43 there, against 36, 37, 42, 46 and 47.
- **The L-RSB geometry's rule could not be repeated in full.** Its config
  starts from a converged full CAS(12,12), which this milestone does not run.
  `basis.py` projects that start's core and active orbitals onto the smaller
  set instead. The loop then converges in the reference's 8 iterations.
- **The states match too:** the QD states' overlaps, over the active orbitals
  alone, are at least 0.9999.

## What each set changes

Against cc-pVDZ, the larger of the two states' values:

| System | Set | Δgap, meV | max \|Δg\|, hartree/bohr | max \|Δ(g₁ - g₀)\| | Mean Δg along X-H | Coupling, largest \|Δ\| |
|---|---|---:|---:|---:|---:|---:|
| PSB3, gap 1.08 eV | No p on H | -5.1 | 4.4e-3 | 7.4e-4 | -3.4e-3 | 2.0 % |
| | 6-31G* | +5.6 | 1.1e-2 | 2.4e-3 | +4.3e-3 | 1.4 % |
| Decapentaene, gap 4.50 eV | No p on H | +8.9 | 3.2e-3 | 4.9e-4 | -2.7e-3 | 0.4 % |
| | 6-31G* | -5.9 | 6.1e-3 | 3.0e-3 | +5.4e-3 | 2.3 % |
| The L-RSB geometry, gap 1.91 eV | No p on H | +2.6 | 3.2e-3 | 6.1e-4 | -2.9e-3 | 0.6 % |
| | 6-31G* | -29.7 | 6.0e-3 | 1.2e-3 | +4.9e-3 | 10.0 % |

- **Without hydrogen's p, the gradient's change is the C-H and N-H stretches',**
  88 to 97 % of its square (6-31G*: 11 to 70 %). It is nearly the same on both
  states: the two gradients' difference moves 5 to 7 times less. The sign lengthens
  the bonds, by 0.004 to 0.005 Å for PSB3's C-H
  ([below](#bond-lengths)).
- **That is still a large gradient change by the step's other measures:** about
  60 times what the auxiliary set moves it
  ([`../step_aux/`](../step_aux/README.md)).
- **The gaps are small beside the method's own error,** 0.13 eV on average
  for PC-NEVPT2's vertical excitations (the source is in `../step_aux/`).
- **A trajectory over either set conserves its own energy,** since each
  gradient is the exact derivative of its set's energy. It runs on a
  different surface, and must keep one set throughout: the absolute energies
  differ by up to 0.35 hartree.
- **Not measured:** vibrations, barriers, where an intersection lies, and
  anything at full L-RSB's CAS(12,12).

## Bond lengths

PSB3's PC-QD-NEVPT2 state 0, optimized over each set by `bonds_fit.py`
(#7757), cc-pVDZ-JKFIT for both. **Without hydrogen's p every bond is longer:
C-H by up to 0.0054 Å, N-H by up to 0.0069 Å, any other by up to 0.0021 Å.**

| Bonds | cc-pVDZ, Å | No p on H, Å | Change, Å |
|---|---:|---:|---:|
| The six C-H | 1.0930 to 1.0984 | 1.0984 to 1.1020 | +0.0037 to +0.0054 |
| The two N-H | 1.0189, 1.0206 | 1.0256, 1.0275 | +0.0067, +0.0069 |
| C-N | 1.3176 | 1.3197 | +0.0021 |
| The four C-C | 1.3623 to 1.4400 | 1.3631 to 1.4406 | +0.0004 to +0.0008 |

- **The two runs are alike:** the same start, the planar all-trans chain
  optimized by RHF, each atom then put 0.01 Å off the plane, the same optimizer, 11 gradients
  each. The largest gradient component ends at 3.3e-5 hartree/bohr, under the
  1e-4 asked for. One more Newton step would change no bond by more than
  7e-5 Å.
- **Both minima are planar,** to 0.0006 Å. The QD gap there is 4.252 eV over
  cc-pVDZ and 4.261 eV without the p shell, each at its own minimum.

## The unmatched auxiliary set

cc-pVDZ-JKFIT was made for the set with the p shell. **By the RHF energy, the
only one with an exact reference here, the smaller set's fit error is not
larger than cc-pVDZ's: it is 42 µhartree smaller, 322 against 364.** PSB3 at
the page's geometry, `close1`:

| | cc-pVDZ | No p on H |
|---|---:|---:|
| RHF energy less the exact ERI's, cc-pVDZ-JKFIT, µhartree | +364 | +322 |
| The same, def2-universal-JKFIT, µhartree | +57 | +46 |
| QD gap, universal less cc-pVDZ-JKFIT, meV | +0.23 | +0.26 |
| Largest gradient difference between the two, hartree/bohr | 7.3e-5 | 6.8e-5 |
| QD energies' difference between the two, states 0, 1, hartree | -2.6e-4, -2.5e-4 | -4.9e-4, -4.8e-4 |

- **The set's own effect does not rest on the fit:** leaving the p shell out
  moves the gap by -5.14 meV with cc-pVDZ-JKFIT and -5.10 meV with
  def2-universal-JKFIT, and the gradient by 4.4e-3 hartree/bohr with either.
- **One number is worse without the p shell:** the total QD-NEVPT2 energy
  moves 1.9 times as far between the two auxiliary sets. It is nearly the same
  shift on both states, so the gap and the gradients do not show it.
- **The last three rows are a difference of two fits, not an error.** The
  CASSCF and NEVPT2 refuse the exact ERI (`docs/casscf.md`), so which set is
  nearer to it there is not known.

## What it saves

| The L-RSB geometry, `cold` | cc-pVDZ | No p on H | 6-31G* |
|---|---:|---:|---:|
| Macro iterations, CASSCF J/K calls | 5, 185 | 5, 185 | 5, 183 |
| Z-vector products | 31, 31, 34 | 31, 31, 33 | 30, 30, 33 |
| J/K passes, the whole run | 522 | 520 | 512 |
| Syncs | 206664 | 122028 | 121141 |
| Device peak, planned | 11.60 GiB | 9.26 GiB | 9.26 GiB |
| The steps' runs, s | 1040 | 642 | 638 |
| The class walks backwards, s | 365 | 215 | 215 |

- **The solvers do the same work,** so the saving is in each pass's size. The
  smaller systems save less: 16 to 18 % on decapentaene and 18 to 23 % on
  PSB3.
- **On the target card, computed:** the L-RSB geometry's stage ratios, applied
  to the five largest stages of the GH200's 51.0 s step (71.3 % of it), save
  27 % of the step over either set. The walks backwards give 8.2 % of it, the
  CASSCF 5.7 %, the Z-vectors 5.4 %, the right-hand sides 4.4 % and the
  derivative pass 3.4 %.
- **That carries this card's streaming with it.** The right-hand sides fall to
  0.47, below the 0.56 of the virtual count squared. At 0.56 the total is 26 %.
  Launches are not in the counts: no layer of the binary counts one.

## Full L-RSB

`--budget-only` of the carried step, SA2-CAS(12,12), on each card; nothing run.
The two smaller sets' plans are equal.

| | cc-pVDZ | Either smaller set |
|---|---:|---:|
| Smallest accepted device cap, MiB | 7636 | 7029 |
| RTX 3080 at its default cap, 4.87 GiB | refused | refused |
| B's rows held at 8000 MiB, either card, of 2578 | 338 | 1419 |
| Λ's core rows held on the gfx1200, default cap, of 87 | 48 | 87 |
| Host memory at 8000 MiB, GiB | 48.4 | 30.7 |

## The port

The set is carried by name, `cc-pVDZ-no-H-p`, by request only (#7731,
[`data/basis/`](../../data/basis/README.md)). Every reference made over
cc-pVDZ is a different model's.

## Running it

After the CMake build and `cargo build --release --target-dir target/hip -p
fb-steps`, with `L` the L-RSB inputs' directory, from the repository root:

```bash
B="uv run --group tools python experimental/step_basis/basis.py"
$B sets                                       # writes cc-pVDZ-no-H-p.json
$B run --system decapentaene                  # the three sets
$B run --system lrsb-cas10 --lrsb $L --timeout 2600
$B read --system decapentaene                 # into basis.json
$B plans --lrsb $L                            # needs target/cuda's binary too
$B page                                       # tables.md
```

`run` and `plans` take the card's lock themselves, one hold a run, so never
wrap them. A system's four runs take 8 to 40 s each on the small systems. On
the L-RSB geometry `converged` is about 3 minutes and `cold` 11 to 18. PySCF
gives the overlaps between two sets.

The bonds and the fit are on the RTX 3080, with `target/cuda`'s binary (built
at 282181187), one run each: 3 to 4 s a gradient, 22 of them.

```bash
F="uv run --group tools python experimental/step_basis/bonds_fit.py"
$F start                                      # psb3_start.xyz, PySCF, no card
$F optimize --set dz
$F optimize --set dz-no-hp
$F fit
$F read && $F page                            # bonds_fit.json, bonds_fit.md
```
