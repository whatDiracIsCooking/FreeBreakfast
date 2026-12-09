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
  weights. At each magnitude the current degree and the next are compared.
  When every state's elastic and inelastic signals agree to `--tol` × I_tot
  (default 1e-6), the finer value is kept, and the next magnitude starts from
  the coarser degree. The nuclear term ⟨|N|²⟩ = Σ Z_A Z_B j0(s R_AB) is
  analytic.
- **Range of s.** The command line takes s in Å⁻¹; internally s is in bohr⁻¹.
  Any range runs, and the full 0.3–10 Å⁻¹ runs ab initio, measured below.
  `--ab-initio-max-s` is an optional cutoff, an argument rather than a
  constant. Above it the IAM signal stands in for the ab initio one, so the
  excited states' beyond-atom part is taken as zero there, and the
  `ab_initio` column flags those rows.

## Files

| File | What |
| --- | --- |
| `scattering.py` | The library and the command line |
| `driver.py` | A PySCF state-averaged CASSCF, writing the inputs |
| `test_scattering.py` | The checks below |
| `bench.py` | The measurements below |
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

`uv run --group tools pytest -rs experimental/scattering` runs 15 cases in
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
| the command line, with a cutoff and a fraction | the outputs |
| a BSE JSON cc-pVDZ gives PySCF's cc-pVDZ RHF energy | the basis reader |

## Measured

The issue's case is 2-butanone, CH₃COCH₂CH₃, in aug-cc-pVDZ: 187 AOs and an
SA-CASSCF(10,8) over three singlets. That gives 15 core and 8 active orbitals,
with energies −231.1102, −230.9424 and −230.9279 Eh. The geometry is
idealised: planar heavy atoms and tetrahedral hydrogens (`bench.py`).

The runs used one thread (`OMP_NUM_THREADS=1`) on this session's 4-core cloud
VM, with s at 50 magnitudes. Wall time and peak RSS are the
`scattering.py` process's own, and include its IAM:

| Run | Wall | Peak RSS | Lebedev degree |
| --- | --- | --- | --- |
| butanone, 0.3–3 Å⁻¹ | 7.5 s | 214 MiB | 13 → 25 |
| butanone, 0.3–10 Å⁻¹ | 30.1 s | 591 MiB | 13 → 65 |
| ammonia (aug-cc-pVTZ, 115 AOs), 0.3–10 Å⁻¹ | 2.8 s | 171 MiB | 13 → 27 |

The degree each magnitude needed, for butanone to 10 Å⁻¹:

| s (Å⁻¹) | ≤ 0.7 | 0.9 | 1.1 | 1.3–1.7 | 1.9–2.5 | 2.7–3.1 | 3.3–3.5 | 3.7–4.5 | 4.7–5.6 | 5.8–6.8 | 7.0–8.2 | 8.4–9.4 | 9.6–10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| degree | 13 | 15 | 17 | 19 | 23 | 25 | 29 | 31 | 41 | 47 | 53 | 59 | 65 |

The issue estimated minutes on one core, dominated by the AO-pair integrals.
The measured time is seconds, not minutes. The integrals are half of it but do
not dominate. Under cProfile the 0.3–3 Å⁻¹ run took 6.9 s:

- `ft_aopair` took 3.4 s;
- the (ns, nao, nao) → (ns, nocc, nocc) transform took 2.8 s;
- F and P took 0.26 s;
- the IAM took 0.33 s.

Each magnitude evaluates two grids, the current degree and the next. Producing
the inputs costs far more: the SA-CASSCF took 488 s on four threads.

At `--tol 1e-9` the 0.3–3 Å⁻¹ run takes 9.9 s and reaches degree 31. Its ΔI/I
differs from the default run's by at most 2.5e-9, against values near 1e-2.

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
