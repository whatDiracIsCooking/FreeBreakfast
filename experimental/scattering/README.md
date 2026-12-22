# `scattering/`: electron scattering from a multireference density

The orientation-averaged **electron**-scattering signal of one electronic state
of a molecule at one geometry. The density is multireference (doubly occupied
core orbitals plus an active space). The signal is split into elastic and
inelastic parts, and the independent-atom model (IAM) is computed beside it.
The output is ΔI/I(s) against a reference state and geometry, which is what
gas-phase MeV ultrafast electron diffraction (MeV-UED) measures (#3257).

Python over PySCF on the CPU. It needs no GPU, no build of this tree and
nothing the tree writes: it makes its own densities. It is not on either gate.
Run it by hand with the `tools` dependency group:

```bash
uv sync --group tools
```

```bash
uv run --group tools pytest -rs experimental/scattering
```

## What it computes

The model is the first Born approximation, with closure over final electronic
states, averaged over the directions of the momentum transfer **s**. Signals
are in units of the Rutherford cross section. The s⁻⁴ factor is never applied,
since it cancels in ΔI/I.

```
I_el(s)   = ⟨ |N − F|² ⟩_Ω
I_inel(s) = ⟨ N_e + P − |F|² ⟩_Ω
I_tot(s)  = I_el + I_inel

M_pq(s) = ⟨p| exp(i s·r) |q⟩,   F = Σ γ_pq M_pq,   N = Σ_A Z_A exp(i s·R_A)
P(s)    = Σ Γ_pqrs M_pq M_rs*,  Γ_pqrs = ⟨a†_p a†_r a_s a_q⟩
```

γ and Γ are the state's spin-summed one- and two-particle density matrices.
`form_and_pair` evaluates F and P from the occupied block of M alone: core c,
active t, u, v, w, using the core-active split written out in the issue. A
mixed state |I⟩ = Σ_J U_JI |J⟩ takes the transition density matrices between
the reference states and the rotation U:

```
γ^I = Σ_JK U_JI U_KI γ^JK,   Γ^I = Σ_JK U_JI U_KI Γ^JK
```

**IAM.** The independent-atom signal uses the form the UED literature uses:

```
I_IAM(s) = Σ_AB f_A f_B j0(s R_AB) + Σ_A S_A(s),   f_A = F_A(s) − Z_A
```

F_A and S_A come from each element's free atom, in the molecule's basis and
through the same integrals. The atom is a UHF calculation in its ground term's
multiplicity (Hund's rules, H to Kr). F_A comes from that density averaged
exactly over rotations: by Schur's lemma only same-l blocks survive, each
replaced by its trace over m (`spherical_average`). S_A is the UHF
determinant's own incoherent factor (Waller–Hartree), N_A − ⟨Σ_σ Tr(D_σ M D_σ
M†)⟩, averaged over directions. With this construction, the molecule's signal
differs from the IAM only through bonding and excitation.

These are first-Born factors. The experiments' own IAM simulations use Dirac
partial-wave factors (ELSEPA), which at MeV energies are reported to differ
only slightly.

PySCF's spherically averaged `atom_hf` (the SAD guess's atoms) was tried first
and rejected. Its fractional-occupation orbitals are too diffuse: carbon's ⟨r²⟩
is 15.0 bohr² against UHF's 13.5, and its F_C is off the tabulated factor by
up to 0.16. The UHF atom is off by 0.02–0.03:

![Carbon's F_A against International Tables](form_factor_C.svg)

`form_factor.py` draws this plot. It compares F_C(s) in three bases with the
Cromer–Mann fit of International Tables Vol. C, Table 6.1.1.4. The largest
differences are 0.032 (cc-pVDZ), 0.020 (aug-cc-pVDZ) and 0.029 (aug-cc-pVQZ),
all near s = 2 Å⁻¹. The tabulated factor is the configuration-averaged
relativistic HF atom, so the remaining gap is the ³P term's UHF density
against that average.

## How

- **Integrals.** M in the AO basis comes from PySCF's
  `gto.ft_ao.ft_aopair`, which integrates exp(−i k·r) and so is called at
  k = −s. The sign and phase are checked against a grid integral on one p–d
  shell pair on two centres. Vectors are processed in chunks sized by
  `--max-memory`. M is then transformed to the occupied MO block. Every state
  at a geometry shares these integrals.
- **Orientation average.** Lebedev quadrature over the directions of **s**.
  Every averaged quantity is even in s, because M(−s) = M(s)* for real
  orbitals, so only half of each centrosymmetric grid is used, with doubled
  weights. Each magnitude starts at the degree the geometry sets ("The Lebedev
  degree", below) and compares it with the next. When every state's elastic
  and inelastic signals agree to `--tol` × I_tot (default 1e-6), the finer
  value is kept; otherwise the degree is raised until a pair agrees.
  `--min-degree` replaces the rule: the first magnitude starts at the degree
  it names, and each later one at the coarser degree of the one before. The
  nuclear term ⟨|N|²⟩ = Σ Z_A Z_B j0(s R_AB) is analytic.
- **Range of s.** The command line takes s in Å⁻¹; internally s is in bohr⁻¹.
  Any range runs, and the full 0.3–10 Å⁻¹ runs ab initio, measured below.
  `--ab-initio-max-s` is an optional cutoff, an argument rather than a
  constant. Above it the IAM signal stands in for the ab initio one, so the
  excited states' beyond-atom part is taken as zero there, and the
  `ab_initio` column flags those rows.

### The Lebedev degree

With s in Å⁻¹, D the largest distance between two nuclei in Å and `--tol` as a
number, a magnitude starts at the first degree PySCF carries that is at least

```
0.82 · s · D + 2.5 · (1 − log₁₀ tol)        (+ 17.5 at tol = 1e-6)
```

The degree depends on the geometry alone, so every direction can be laid out
before any integral is computed (#4820). It is a fit, not a bound, and the
comparison with the next degree stays on.

`degree_rule.py` scores it. For each molecule it evaluates 40 magnitudes over
0.3–10 Å⁻¹ on every grid from degree 3 up. The degree *needed* is the coarser
of the first pair from which every finer pair agrees too. A *miss* is a
magnitude where the rule's degree and the next disagree. "Least intercept" is
the smallest one with no miss, at slope 0.82. All cases are cc-pVDZ, CAS(2,2),
two roots, except where noted.

At `--tol 1e-6`:

| Case | D (Å) | Needed at 0.3 / 2.5 / 5 / 7.5 / 10 Å⁻¹ | Least intercept | Misses of 40, at + 16 | at the rule | Levels above needed, mean (max) |
| --- | --- | --- | --- | --- | --- | --- |
| *The first fit* | | | | | | |
| NH₃ | 1.62 | 7 / 11 / 15 / 19 / 23 | 9 | 0 | 0 | 4.9 (6) |
| HC≡CH | 3.33 | 9 / 17 / 27 / 35 / 35 | 12 | 0 | 0 | 3.0 (5) |
| H(C≡C)₂H | 5.91 | 11 / 23 / 35 / 47 / 59 | 13 | 0 | 0 | 2.1 (5) |
| H(C≡C)₃H | 8.49 | 11 / 35 / 47 / 65 / 77 | 13.5 | 0 | 0 | 1.9 (5) |
| H(C≡C)₄H | 11.07 | 13 / 41 / 53 / 77 / 95 | 13.5 | 0 | 0 | 1.8 (4) |
| benzene | 4.96 | 9 / 21 / 35 / 47 / 53 | 13.5 | 0 | 0 | 1.9 (5) |
| cyclobutanone | 4.12 | 9 / 21 / 35 / 41 / 47 | 14.5 | 0 | 0 | 2.1 (5) |
| cyclobutanone, aug-cc-pVDZ, CAS(4,4), 3 roots | 4.12 | 9 / 21 / 35 / 41 / 47 | 14.5 | 0 | 0 | 2.1 (5) |
| *Outside it* | | | | | | |
| 2-butanone, aug-cc-pVDZ, CAS(10,8), 3 roots | 5.48 | 9 / 21 / 35 / 47 / 59 | 12 | 0 | 0 | 2.3 (5) |
| neopentane | 4.29 | 9 / 19 / 31 / 41 / 53 | 14 | 0 | 0 | 2.2 (6) |
| cubane | 4.90 | 9 / 23 / 35 / 47 / 53 | 13 | 0 | 0 | 1.9 (5) |
| adamantane | 4.98 | 9 / 23 / 35 / 53 / 59 | 16.5 | 2 | 0 | 1.5 (5) |
| SF₆ | 3.12 | 9 / 21 / 29 / 35 / 41 | 16 | 0 | 0 | 1.8 (5) |
| SF₆, rotated | 3.12 | 9 / 19 / 27 / 41 / 47 | 17 | 2 | 0 | 2.0 (5) |
| CBr₄ | 3.17 | 9 / 21 / 31 / 41 / 53 | 22 | 18 | **9** | 0.8 (5) |
| *After the refit* | | | | | | |
| CF₄ | 2.16 | 9 / 17 / 23 / 31 / 41 | 17.5 | 1 | 0 | 2.0 (5) |
| CCl₄ | 2.89 | 9 / 19 / 29 / 41 / 47 | 20 | 11 | **5** | 1.2 (5) |
| neopentane, rotated | 4.29 | 9 / 21 / 31 / 41 / 47 | 12 | 0 | 0 | 2.6 (6) |
| cubane, rotated | 4.90 | 9 / 21 / 35 / 41 / 53 | 11 | 0 | 0 | 2.2 (5) |

- **The first fit** is #4820's: 0.82 s D + 12 through the degrees needed,
  raised to + 16 so that none of its cases missed. Outside it, + 16 misses on
  adamantane and rotated SF₆ (twice each) and on CBr₄. The slope is kept and
  the intercept refitted, over both groups but CBr₄. The last group was
  computed after that and entered no fit.
- **Compact shapes need a steeper line.** The least-squares line through the
  degree needed is 0.81 s D + 12.0 (rms 3.0) over the first group and
  0.97 s D + 11.5 (rms 3.5) over the second. The one slope is kept because,
  with the intercept raised until no case but CBr₄ misses, slopes of 0.78 to
  0.94 cost the same number of vectors to 2%.
- **Heavy atoms at the ends break it.** With Cl or Br as the outermost atoms
  the longest distances carry more of the signal, and the rule starts one
  level short at 5 magnitudes (CCl₄) and 9 (CBr₄). The loop raises them.
  A batch without the loop needs + 20 for CCl₄ and + 22 for CBr₄.
- **Tolerance.** The misses of the table's 19 cases, with + 16 at every
  tolerance and with the rule's own intercept:

  | `--tol` | Rule's intercept | Least intercept, all but CCl₄ and CBr₄ | Misses at + 16 | At the rule |
  | --- | --- | --- | --- | --- |
  | 1e-5 | 15 | 15 | CBr₄ 7, CCl₄ 5 | CBr₄ 12, CCl₄ 8 |
  | 1e-6 | 17.5 | 17.5 | 34, on 5 cases | CBr₄ 9, CCl₄ 5 |
  | 1e-8 | 22.5 | 22.5 | 165, on 16 cases | CBr₄ 5, CCl₄ 4 |

- **The loop's degree is tight.** Started at degree 3 and never stepping down,
  it stops above the degree needed at 3 of the 760 magnitudes. At 14 it stops
  below it: a pair agrees by accident while a finer one still differs, by up
  to 15 × `--tol`. Starting from the rule avoids those.
- **What it costs.** The rule is set to miss nowhere, so it sits about two
  levels above the degree needed, and a run that takes one magnitude at a time
  evaluates more vectors with it than with the old loop ("Measured", below).
- **Not covered:** s · D above 111, where the slope is extrapolated;
  tolerances outside 1e-5 to 1e-8; and any real, unidealised geometry.

## Files

| File | What |
| --- | --- |
| `scattering.py` | The library and the command line |
| `driver.py` | A PySCF state-averaged CASSCF, writing the inputs |
| `test_scattering.py` | The checks below |
| `bench.py` | The measurements below |
| `degree_rule.py` | The Lebedev rule's scores above, about 25 minutes on four cores |
| `form_factor.py` | The plot above |

### Inputs

`driver.py` writes a directory containing:

- `input.json`: atoms in Å, basis, charge, 2S, `ncore`, `nact`, the file
  names, and state labels;
- `mo_coeff.npy`: the MO coefficients;
- `dm1.npy` (nref, nref, n, n) and `dm2.npy` (nref, nref, n, n, n, n): the
  transition matrices ⟨J|…|K⟩ in the active space, from
  `fci.direct_spin1.trans_rdm12`;
- `U.npy` (nref, nstate): the identity unless `--rotation` names one.

The basis is either a PySCF name or the path of a BSE JSON file, such as those
under `data/basis/`, relative to `input.json`. Cartesian shells are refused.

```bash
uv run --group tools python experimental/scattering/driver.py \
    --atoms "N 0 0 0.1162; H 0 0.9377 -0.2711; H 0.8121 -0.4689 -0.2711; H -0.8121 -0.4689 -0.2711" \
    --basis aug-cc-pvtz --ncas 7 --nelecas 8 --nroots 1 --out nh3
```

```bash
uv run --group tools python experimental/scattering/scattering.py nh3/input.json \
    --s-min 0.3 --s-max 10 --n-s 50 --ref-state 0 --fraction 0.005 -o nh3/signal
```

### Outputs

The run writes `signal.npz` and `signal.csv` with one row per s. Each row
holds:

- s in Å⁻¹, the `ab_initio` flag, and the Lebedev degree used;
- the IAM's elastic, inelastic and total signal;
- for each state, its elastic, inelastic and total signal, and ΔI/I against
  the reference;
- ΔI/I for the IAM as well, both at full excitation and scaled by
  `--fraction` (the experiments excite well under 1% of the molecules).

The reference is `--ref-state` of `--ref`, another `input.json`, which
defaults to the input itself. Between two states at one geometry, the IAM's
ΔI/I is zero by construction.

## Checks

`uv run --group tools pytest -rs experimental/scattering` runs 16 cases in
about 10 s on four idle cores.

| Check | What it catches |
| --- | --- |
| `ft_aopair` against a grid integral, one p–d shell pair on two centres, to 1e-8 | the integral's sign and phase |
| M(0) equals the overlap matrix | the integral's convention |
| F(0) = N_e and P(0) = N_e (N_e − 1), three SA-CASSCF states of water | the density matrices' normalisation and index order |
| the core–active P against Σ Γ M M* with the full Γ built by Wick's theorem | the core, mixed and active terms |
| lim I_inel/s² = (⟨μ·μ⟩ − ⟨μ⟩·⟨μ⟩)/3, Richardson-extrapolated, to 1e-6 | the pair term |
| lim I_el/s² = \|D\|²/3 with D the charge's dipole, and ⟨F⟩ = N_e − (s²/6)⟨r²⟩ | the cross term and its sign, and the electrons' second moment |
| H atom (an even-tempered s set) against F = 16/(4 + s²)², S = 1 − F², at 0.3–10 Å⁻¹, by both routes | the integral, the units of s |
| He (aug-cc-pVQZ) against a radial quadrature of the same density to 1e-7, and the tabulated factor to 3e-3 | the integral against a converged reference |
| a superposition of the atoms' averaged densities gives the IAM elastic signal, to 1e-6 | the whole orientation average |
| a rotated water gives the same signal at 0.5, 2 and 5 Å⁻¹, to 1e-6 | the quadrature order |
| RHF as CAS(4,4) with frontier orbitals active equals RHF as all core, to 1e-12 | the core, mixed and active terms against each other |
| U = 1 gives each root's own result; a 2×2 rotation gives the rotated CI vectors' γ, Γ and signal | the transition matrices |
| the rotational average of open-shell O's density gives its directional average's F | `spherical_average` |
| the rule's start and a loop from degree 3 give water's signal to twice the tolerance | the start, the fallback and the vector count |
| the command line, with a cutoff and a fraction | the outputs |
| a BSE JSON cc-pVDZ gives PySCF's cc-pVDZ RHF energy | the basis reader |

## Measured

The issue's case is 2-butanone, CH₃COCH₂CH₃, in aug-cc-pVDZ: 187 AOs and an
SA-CASSCF(10,8) over three singlets. That gives 15 core and 8 active orbitals,
with energies −231.1102, −230.9424 and −230.9279 Eh. The geometry is
idealised: planar heavy atoms and tetrahedral hydrogens (`bench.py`).

The runs used one thread (`OMP_NUM_THREADS=1`) on a 4-core cloud VM, with s at
50 magnitudes. Wall time and peak RSS are the `scattering.py` process's own,
and include its IAM. "Rule" is the default; "loop" is `--min-degree 11`, the
default before #4820:

| Run | Start | s vectors | Wall | Peak RSS | Lebedev degree |
| --- | --- | --- | --- | --- | --- |
| butanone, 0.3–3 Å⁻¹ | rule | 13,636 | 14.1 s | 244 MiB | 21 → 35 |
| | loop | 7,240 | 7.7 s | 196 MiB | 13 → 25 |
| butanone, 0.3–10 Å⁻¹ | rule | 39,754 | 41.2 s | 655 MiB | 21 → 71 |
| | loop | 30,451 | 32.0 s | 572 MiB | 13 → 65 |
| ammonia (aug-cc-pVTZ, 115 AOs), 0.3–10 Å⁻¹ | rule | 13,120 | 4.1 s | 179 MiB | 21 → 35 |
| | loop | 6,323 | 2.4 s | 152 MiB | 13 → 27 |

The rule's first pair agreed at every magnitude of all three runs, where the
loop raised its degree at 5, 12 and 6 of the 50. Butanone's ΔI/I from the two
starts differs by at most 2.5e-9 to 3 Å⁻¹ and 1.3e-8 to 10 Å⁻¹. The rule
evaluates 88% and 31% more vectors: what it buys is a set of directions known
in advance, not fewer of them. For the fewest vectors one magnitude at a time,
pass `--min-degree 11`.

The degree the loop kept at each magnitude, for butanone to 10 Å⁻¹:

| s (Å⁻¹) | ≤ 0.7 | 0.9 | 1.1 | 1.3–1.7 | 1.9–2.5 | 2.7–3.1 | 3.3–3.5 | 3.7–4.5 | 4.7–5.6 | 5.8–6.8 | 7.0–8.2 | 8.4–9.4 | 9.6–10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| degree | 13 | 15 | 17 | 19 | 23 | 25 | 29 | 31 | 41 | 47 | 53 | 59 | 65 |

The issue estimated minutes on one core, dominated by the AO-pair integrals.
The measured time is seconds, not minutes. The integrals are half of it but do
not dominate. Under cProfile the 0.3–3 Å⁻¹ run, started from the loop, took
6.9 s:

- `ft_aopair` took 3.4 s;
- the (ns, nao, nao) → (ns, nocc, nocc) transform took 2.8 s;
- F and P took 0.26 s;
- the IAM took 0.33 s.

Each magnitude evaluates two grids, the current degree and the next. Producing
the inputs costs far more: the SA-CASSCF took 488 s on four threads.

At `--tol 1e-9` the loop's 0.3–3 Å⁻¹ run takes 9.9 s and reaches degree 31. Its
ΔI/I differs from the loop's at 1e-6 by at most 2.5e-9, against values near 1e-2.

On this geometry, butanone's S1 against S0 at full excitation gives ΔI/I of
−0.65% at 0.3 Å⁻¹, −1.16% at 0.85 Å⁻¹, a crossing near 1.45 Å⁻¹, and +0.95%
near 2.1 Å⁻¹. The inelastic part of S1 − S0 is positive at every s, the
low-s feature the UED experiments assign to the excited state, but here the
elastic change outweighs it below 1.4 Å⁻¹. The geometry is vertical and
idealised, and this is no prediction of any experiment.

## Comparison with a published signal

No published curve was available to compare against. The natural reference is
Duguet, Lahmam-Bennani and Rouault's ground-state ammonia (J. Chem. Phys. 78,
6595 (1983), doi:10.1063/1.444655). Only its abstract could be reached from
here, and no tabulation of its data was found, so no point-by-point comparison
is made. That paper finds that a molecular calculation fits the elastic
signal, while the IAM's inelastic signal does not fit, even with correlation:
the "binding effect".

Ground-state ammonia here, CAS(8,7) in aug-cc-pVTZ, deviates from the IAM in
the same direction. Its inelastic signal lies 10–13% below the IAM's up to
about 3 Å⁻¹ (0.1314 against 0.1463 at 0.3 Å⁻¹, and 1.459 against 1.659 at
1.1 Å⁻¹). The gap falls to 1% by 5 Å⁻¹ and to about 0.2% from 6.6 Å⁻¹. The
elastic signal is below the IAM by 33% at 1.1 Å⁻¹ and by 7% at 3.5 Å⁻¹, and
within about 0.5% of it from 5 Å⁻¹. This is consistent with the paper only in sign and in
reach. A comparison of magnitude needs the measured curve.

## Literature

- A. Moreno Carrascosa, H. Yong, D. L. Crittenden, P. M. Weber, A. Kirrander,
  J. Chem. Theory Comput. 15, 2836 (2019); N. Zotev, A. Moreno Carrascosa,
  M. Simmermacher, A. Kirrander, J. Chem. Theory Comput. 16, 2594 (2020):
  these papers give the formalism, written for X-rays.
- L. S. Bartell, R. M. Gavin, J. Am. Chem. Soc. 86, 3493 (1964);
  A. Duguet, A. Lahmam-Bennani, M. Rouault, J. Chem. Phys. 78, 6595 (1983).
- J. Yang et al., Science 368, 885 (2020); E. G. Champenois et al.,
  Science 374, 178 (2021).
- L. Hutton et al., J. Chem. Phys. 160, 204307 (2024), Eqs. 6–10: the IAM as
  used for MeV-UED predictions.

## Not here

These are left out:

- the second-order correction to the densities;
- X-rays, anisotropic signals, and vibrational or thermal averaging;
- the workspace step that would write the transition matrices and U, and a
  GPU kernel for M, which are later issues.
