# `cyclobutanone_fc`: is QD-PC-NEVPT2(8,8) fit for cyclobutanone?

**No-go.** QD-PC-NEVPT2(8,8)/aug-cc-pVDZ puts S2, n → 3s, above EOM-CC3's
6.36 eV by 0.39 eV over three singlets and by 0.50 eV over four, and 0.4 is
the no-go bar. The published S2 barriers it would have weighed in on differ by
0.05 eV. Of the other bars, two are met and one is conditional.

| Bar | SA3 | SA4 | Go | No-go | Column |
|---|---:|---:|---|---|---|
| S2 against EOM-CC3's 6.36 eV | +0.391 eV | **+0.498 eV** | within 0.2 | 0.4 or more | **no-go** (SA3 alone: conditional) |
| Smallest PC denominator over all states | 1.40e-1 Eh | 2.38e-2 Eh | at least 1e-2 | under 2e-3 | go |
| SA-CASSCF S1/S2 gap | 1.982 eV | 1.698 eV | at least 0.3 | under 0.1 | go |
| S1 and S2, SA3 against SA4, QD-PC-NEVPT2 | | S1 -0.027, S2 +0.106 eV | at most 0.1 | over 0.3 | conditional |

- **The verdict rests on reading the first bar over both averages**, as the
  gap's and the denominator's are, the worse one counting. The bar does not
  name an average, and this reading was written down after the numbers. Over
  SA3 alone, the average of the published XMS-CASPT2, S2 misses the no-go bar
  by 0.009 eV, and the check would be conditional.
- **The last bar is read on QD-PC-NEVPT2**, since the check is of that method:
  decided before any PT2 number. The CASSCF's own S2 moves by 0.276 eV.
- **This is the Franck-Condon point alone.** NEVPT2(8,8) has been reported
  unstable to orbital rotations at distorted rings (J. Chem. Phys. 160,
  154301). Nothing here tests that, and a go would not have ruled it out.

## The PT2 numbers

Excitation energies in eV. Every PT2 run freezes the chemical core, the O 1s
and the four C 1s, chosen before any number.

| Method | Average | S1 | S2 | Smallest denominator, Eh | Card | Execute, s |
|---|---|---:|---:|---:|---|---:|
| EOM-CC3 (Janoš et al.) | | 4.39 | 6.36 | | | |
| XMS-CASPT2(8,8) (Janoš et al.) | SA3 | 4.37 | 6.25 | | | |
| SA-CASSCF | SA3 | 4.369 | 6.351 | | RTX 3080 | 2.3 |
| SA-CASSCF | SA4 | 4.377 | 6.075 | | RTX 3080 | 2.5 |
| **QD-PC-NEVPT2** | SA3 | **4.589** | **6.751** | 1.40e-1 | RTX 3080 | 3.3 |
| **QD-PC-NEVPT2** | SA4 | **4.562** | **6.858** | 2.38e-2 | RTX 3080 | 3.7 |
| QD-PC-NEVPT2 | SA3 | 4.589 | 6.751 | not written | gfx1200 | 4.4 |
| XMS-CASPT2 | SA3 | 4.262 | 6.240 | 2.38e-1, 2.4e-3, 2.6e-3 | gfx1200 | 26.3 |
| XMS-CASPT2, imaginary shift 0.2 | SA3 | 4.336 | 6.248 | shifted: 0.40 or more | gfx1200 | 18.5 |
| XMS-CASPT2 | SA4 | refused | refused | 1.3e-3, the refusal's | gfx1200 | refused after 31 s |
| XMS-CASPT2, imaginary shift 0.2 | SA4 | 4.221 | 6.337 | shifted: 0.40 or more | gfx1200 | 24.6 |

Times are not comparable across cards. The first two NEVPT2 runs shared the
CPU with a build, and later ones with the other card's run.

- **NEVPT2 is high on both states, S2 most**: 0.17 to 0.20 eV on S1, 0.39 to
  0.50 on S2. XMS-CASPT2 at the same geometry, basis, references and frozen
  core is 0.05 to 0.17 eV low on S1 and 0.02 to 0.12 on S2. So the same
  references do not put S2 high under another second-order theory. Why NEVPT2 recovers less correlation for the 3s
  state was not looked for.
- **SA3-XMS-CASPT2 is near the published one**: 4.262 against 4.37 and 6.240
  against 6.25 eV unshifted, 4.336 and 6.248 with the shift. Their shift, if
  any, is not in the paper's text.
- **The states are the intended ones, in order.** H_eff hardly mixes them.
  Over SA3, QD state 1 is root 1 by 0.99997 and state 2 is root 2 (n → 3s) by
  the same, each with 0.0076 of the other. Over SA4 the two are 0.99989 with
  0.0148, and S0 and S3 0.99999 with 0.0044. XMS rotates roots 1 and 2
  strongly (0.97 to 0.98 and 0.20 to 0.25), and its H_eff turns them back: over the original
  roots its S1 and S2 are 0.9998 or more one root.
- **The smallest PC denominator is a gradient run's.** The energy run does not
  write it, and `nevpt2_response` prints one number over all states' walks.
  That walk cuts its metrics as the energy's does: the conditioning floor
  `pc_floor` is 0 in both, being raised only under `[hessian]` or `[cubic]`.
  Its H_eff eigenvalues are the energy run's to 1.4e-12 hartree (bar 1e-7).
- **`caspt2.json`'s smallest denominator is the shifted one**, D + ε²/D, which
  is never under 2ε = 0.4. It says nothing about intruders in a shifted run.
  The unshifted column is listed by rotated state, which XMS orders S0, S2, S1.
- **The unshifted SA4-XMS-CASPT2 was refused**, in its fourth rotated state:
  `class Si: an intruder, amplitude y / (λ + Δ) = 3.859e0 at λ + Δ = 1.334e-3,
  beyond 1 [caspt2] [caspt2 state 3]`. The denominator bar is PC-NEVPT2's, and
  no NEVPT2 run was refused, so it is scored go above. #7850 also says that a
  refused run counts as no-go for that bar. If that covers the comparison
  method too, the bar is a no-go, and the verdict is the same.
- **The two cards agree**: the SA3 QD energies to 5.4e-13 hartree (bar 1e-6),
  each card's own CASSCF from the committed start. The eigenvectors differ by
  a root's sign.

`pt2.json` has every number: energies, H_eff, its eigenvectors, denominators,
times and the card of each run.

## What is here

The check came before any work on the S2 barrier and the intersections. Its
geometry, references and bars are #7849's, its PT2 runs #7850's.

| File | What |
|---|---|
| `geometry.py` | The S0 minimum, on the host: writes `cyclobutanone.xyz` and `geometry.json` |
| `active_space.py` | `start` writes `start_sa3/` and `start_sa4/`; `table` reads a run and prints its orbitals and roots, and writes `sa3.json` and `sa4.json` |
| `sa3.toml`, `sa4.toml` | The two CASSCF references, for `fbf` |
| `sa*_nevpt2.toml`, `sa3_nevpt2_hip.toml` | The QD-PC-NEVPT2 energies; the last is the second card's |
| `sa*_nevpt2_gradient.toml` | S2's gradient, for the smallest denominator |
| `sa*_caspt2.toml`, `sa*_caspt2_imag.toml` | XMS-CASPT2, unshifted and with the imaginary shift, IPEA 0 |
| `collect.py` | Reads `runs/`, prints the tables' numbers and writes `pt2.json` |

```bash
export OMP_NUM_THREADS=20
uv run --group tools python experimental/cyclobutanone_fc/geometry.py
uv run --group tools python experimental/cyclobutanone_fc/active_space.py start
cd experimental/cyclobutanone_fc
mkdir -p runs                      # git ignores it
for run in sa3 sa4 sa3_nevpt2 sa4_nevpt2 sa3_nevpt2_gradient \
    sa4_nevpt2_gradient; do        # the CUDA build's fbf
  fbf $run.toml > runs/$run.log 2>&1
done
for run in sa3_nevpt2_hip sa3_caspt2 sa3_caspt2_imag sa4_caspt2 \
    sa4_caspt2_imag; do            # the HIP build's; sa4_caspt2 is refused
  fbf $run.toml > runs/$run.log 2>&1
done
uv run --group tools python active_space.py table runs/sa3 runs/sa4
python collect.py
```

The starts are committed, so the configs run as they are. Each PT2 run
converges its CASSCF again from them.

## The bars

Set before any PT2 number, and not to be changed after one. Between the two
columns is "conditional".

| Check | Go | No-go | Where it comes from |
|---|---|---|---|
| S2 against EOM-CC3's 6.36 eV | within 0.2 eV | off by 0.4 eV or more | the known NEVPT2 offset on uracil's valence states is 0.35-0.5 eV; the disputed barriers differ by 0.05 eV |
| Smallest PC denominator over all states | at least 1e-2 Eh | under 2e-3 Eh, with no level shift | ethylene's second state: 9.6e-3 in aug-cc-pVDZ, 1.9e-3 in aug-cc-pVTZ |
| SA-CASSCF S1/S2 gap | at least 0.3 eV | under 0.1 eV | the gradient carries 1/gap |
| S1 and S2, SA3 against SA4 | at most 0.1 eV | over 0.3 eV | judgement: small beside the first bar |

The reference is EOM-CC3/aug-cc-pVDZ at the MP2/cc-pVTZ geometry: S1 4.39 and
S2 6.36 eV (Janoš et al., J. Chem. Phys. 160, 144305, Table I).

## The geometry

**The minimum is puckered**, folded by 20.8° about the line through the two
alpha carbons. The planar ring is a stationary point 5.17e-4 hartree
(113 cm⁻¹) above it.

| MP2(frozen core)/cc-pVTZ | Energy, hartree | Largest gradient component, hartree/bohr | Fold | C=O, C–Cα, Cα–Cβ, Å |
|---|---:|---:|---:|---|
| Puckered, `cyclobutanone.xyz` | -230.767622511 | 2.0e-6 | 20.8° | 1.2034, 1.5314, 1.5523 |
| Planar | -230.767105634 | 1.2e-5 | 0.0° | 1.2034, 1.5324, 1.5533 |

Both are under geomeTRIC's default threshold of 4.5e-4, and were run to its
tight one, since the ring's mode is soft. No Hessian was computed: that the
puckered point is a minimum rests on its being lower than the planar one and
reached downhill.

The measured barrier to planarity is 4.8 to 7.6 cm⁻¹ (quoted by Janoš et al.),
so MP2/cc-pVTZ puckers too much. Janoš et al. report the same sensitivity to
the method. The geometry is kept because their reference energies are at this
level. Their coordinates are in a supplement that was not at hand, so the two
were not compared.

## The active space

Eight electrons in the two σ(C–Cα), π(CO), n(O), π*(CO), Ry(3s) and the two
σ*(C–Cα), the space of Janoš et al. Indices of the SCF's orbitals cannot pick
it: the valence antibonding orbitals are spread over the diffuse virtuals. So
`start` builds it:

- The four occupied orbitals and the three antibonding ones are the bond,
  lone-pair and antibond combinations of valence atomic orbitals, projected
  into the RHF's occupied or virtual space. Each keeps 93 to 97 % of itself
  there.
- 3s is the lowest virtual of what is left.

**All eight are in the space after convergence, in both averages**, and the
roots are what was intended: S1 is n → π*, S2 is n → 3s.

### Three singlets

E = -229.758421704 hartree, ‖g‖ 4.6e-10, 7 macro iterations.

| Root | eV | f | Leading configurations |
|---|---:|---:|---|
| S0 | 0.000 | 0.0000 | closed shell 0.927; pi,pi -> pi*,pi* 0.029; pi -> pi* 0.013 |
| S1 | 4.369 | 0.0000 | n -> pi* 0.739; sigma2 -> pi* 0.085; sigma1 -> pi* 0.085 |
| S2 | 6.351 | 0.0146 | n -> 3s 0.656; sigma2 -> 3s 0.129; sigma1 -> 3s 0.129 |

| Orbital | Occupation | Start | Valence | <r^2>, bohr^2 | Populations |
|---|---:|---:|---:|---:|---|
| sigma1 | 1.900 | 0.968 | 0.99 | 3.1 | Ca p 0.46, C(O) p 0.30, C(O) s 0.17 |
| sigma2 | 1.900 | 0.968 | 0.99 | 3.1 | Ca p 0.46, C(O) p 0.30, C(O) s 0.17 |
| pi | 1.936 | 0.995 | 0.99 | 3.3 | O p 0.69, C(O) p 0.29 |
| n | 1.479 | 0.999 | 0.99 | 2.7 | O p 0.93 |
| pi* | 0.399 | 0.974 | 0.98 | 5.9 | C(O) p 0.63, O p 0.29, H s 0.06 |
| 3s | 0.334 | 0.735 | 0.19 | 47.4 | H s 0.63, Ca s 0.10, Ca p 0.07 |
| sigma1* | 0.026 | 0.969 | 0.98 | 3.8 | Ca p 0.35, C(O) p 0.29, C(O) s 0.19, Ca s 0.11 |
| sigma2* | 0.026 | 0.969 | 0.98 | 3.8 | Ca p 0.35, C(O) p 0.29, C(O) s 0.19, Ca s 0.11 |

### Four singlets

E = -229.703699937 hartree, ‖g‖ 6.1e-10, 7 macro iterations. The fourth root is
π → 3s.

| Root | eV | f | Leading configurations |
|---|---:|---:|---|
| S0 | 0.000 | 0.0000 | closed shell 0.926; pi,pi -> pi*,pi* 0.030; pi -> pi* 0.015 |
| S1 | 4.377 | 0.0000 | n -> pi* 0.743; sigma2 -> pi* 0.082; sigma1 -> pi* 0.082 |
| S2 | 6.075 | 0.0119 | n -> 3s 0.664; sigma2 -> 3s 0.121; sigma1 -> 3s 0.121 |
| S3 | 9.201 | 0.0211 | pi -> 3s 0.907; pi,pi -> pi*,3s 0.033; sigma2,pi -> 3s,sigma2* 0.009 |

| Orbital | Occupation | Start | Valence | <r^2>, bohr^2 | Populations |
|---|---:|---:|---:|---:|---|
| sigma1 | 1.920 | 0.968 | 0.99 | 3.1 | Ca p 0.46, C(O) p 0.30, C(O) s 0.17 |
| sigma2 | 1.920 | 0.968 | 0.99 | 3.1 | Ca p 0.46, C(O) p 0.30, C(O) s 0.17 |
| pi | 1.695 | 0.972 | 0.99 | 4.1 | O p 0.69, C(O) p 0.26 |
| n | 1.600 | 0.998 | 0.99 | 2.6 | O p 0.93 |
| pi* | 0.313 | 0.972 | 0.98 | 6.1 | C(O) p 0.63, O p 0.29, H s 0.07 |
| 3s | 0.498 | 0.742 | 0.18 | 45.9 | H s 0.64, Ca s 0.09, Ca p 0.08 |
| sigma1* | 0.027 | 0.970 | 0.98 | 3.6 | Ca p 0.36, C(O) p 0.29, C(O) s 0.19, Ca s 0.11 |
| sigma2* | 0.027 | 0.970 | 0.98 | 3.6 | Ca p 0.36, C(O) p 0.29, C(O) s 0.19, Ca s 0.11 |

### How to read the tables

- **The orbitals are the converged ones**, turned among themselves to lie
  nearest the start's. Such a turn changes neither the space nor an energy.
  "Start" is each one's overlap with the start orbital of its name. An orbital
  rotated out of the space would leave its overlap near zero and its
  populations and extent another orbital's.
- **3s moved most**, to 0.74, and is still the diffuse one: ⟨r²⟩ is 46 to 47
  bohr² against 2.6 to 6.1 for the rest, and under a fifth of it is on valence
  atomic orbitals. It is smeared over the hydrogens' diffuse functions because
  the basis has no functions at the molecule's centre.
- ⟨r²⟩ is about the orbital's own centroid. Populations are over meta-Löwdin
  atomic orbitals; "Valence" is the share on the minimal set's.
- The occupations are of the averaged density. Its natural orbitals, which
  need no reference to the start, show the same eight (`natural_orbitals` in
  `sa3.json` and `sa4.json`): the σ pair and the σ* pair as sums and
  differences, and n mixed with σ.
- A configuration's weight is over all its determinants. The σ → π* and
  σ → 3s weights in S1 and S2 are that same mixing of n with σ.
- `table` also solves the CI again in PySCF over the converged orbitals, and
  stops if the averaged roots are not its lowest. The next root is at 9.89 eV
  for three singlets and 10.39 eV for four.

## The CASSCF against the bars

| | SA3 | SA4 | Difference |
|---|---:|---:|---:|
| S1, eV | 4.369 | 4.377 | 0.008 |
| S2, eV | 6.351 | 6.075 | 0.276 |
| S1/S2 gap, eV | 1.982 | 1.698 | 0.284 |

- **The gap bar is met** by both averages: go.
- **The average matters to S2 at the CASSCF.** It falls by 0.28 eV when π → 3s
  joins. The PT2 reduces that to 0.11 eV, of the other sign.
- SA3's S2 is within 0.01 eV of EOM-CC3's. That is a CASSCF without dynamic
  correlation, so it says nothing about the PT2.
- For scale, SA4-CASSCF(8,8)/aug-cc-pVDZ in arXiv:2402.11090, Table I, has S1
  at 4.34 and S2 at 6.32 eV, at another geometry. S1 agrees to 0.04 eV, and S2
  is 0.25 eV lower here. The cause was not looked for.

## What ran

Each run under its card's lock, one at a time on a card, the release binaries
at 71aa28c0a's crates. On one RTX 3080 (CUDA): the two references, the NEVPT2
energies and the gradients. On one RX 9060 XT (gfx1200, HIP): the XMS-CASPT2
runs and the SA3 NEVPT2 energy again. Neither card hung. The geometry and the
orbital tables on the host, PySCF 2.14. Each CASSCF was converged from one start only, so a
lower solution elsewhere is not excluded.
