# ras/hexs/outside

OpenMolcas's HEXS and DEXS numbers at fixed geometries, conventional
integrals: the core-hole CI and RASSCF energies, the RASPT2 over them and
the ground-to-core transition dipoles. Made by #5774, in the shape of
[`experimental/ras/raspt2/outside/`](../../raspt2/outside/README.md)
(#5475), whose build recipe is `tests/data/README.md`, "caspt2_outside".

## What was run

**OpenMolcas v26.10, commit `32a60dfd712fb951e66e775fd4a515b5b65a5ac3`**,
built from source out of tree on the cloud container with conda-forge's
gcc and gfortran 16.2.0, `-DLINALG=Internal` (its reference LAPACK
submodule, `04b044e0`), `-DOPENMP=OFF -DMPI=OFF -DHDF5=ON
-DCMAKE_BUILD_TYPE=Release`. Its own tests, `pymolcas verify -m caspt2`,
passed on that build (79 of 79 OK: 15 standard, 63 additional, 1
grayzone; 0 failed critical tests; 30 minutes at `-j 2`). Each input ran as
`pymolcas <name>.input -oe <name>.log` with `MOLCAS_NPROCS=1`,
`OMP_NUM_THREADS=2`, `MOLCAS_MEM=2000`, one at a time, 2 to 11 s each.
`energies.py <rundir>` read `energies.json` out of the logs and the
`rasscf.h5` and `rassi.h5` files. A second run of every
input, in a fresh scratch, wrote the same file byte for byte
(`energies.py --check <rundir>`: 930 energies and 48 dipole components,
largest difference 0.0, none over 1e-10 hartree or 1e-8 a.u.).

The numbers were also checked once against PySCF integrals and a
determinant CI over the committed orbitals (`mo`), the HEXS and DEXS
limits put in by leaving determinants out; that script is not kept. The
ground partner's, HEXS and DEXS energies agree within 5.1e-9 hartree, the
last printed digit, and the RASSI input states' dipoles within 2.4e-10
a.u.

| File | What it is |
|---|---|
| `<mol>_ground.input` | The ground partner: a RASSCF of one singlet, the 1s held |
| `<mol>_ground_free.input` | The same with nothing held |
| `<mol>_hexs_ci.input` | Four HEXS singlets, `CIOnly` at the ground partner's orbitals, then three `&CASPT2` |
| `<mol>_hexs_sa4.input` | The HEXS RASSCF over the four roots at equal weights, the 1s held, then three `&CASPT2`, the ground state's `CIOnly` at these orbitals and `&RASSI` |
| `<mol>_hexs_sa4_free.input` | The same RASSCF with nothing held |
| `h2o_dexs_ci.input` | One DEXS singlet, `CIOnly` at the ground partner's orbitals |
| `energies.py` | Writes `energies.json` from a run's directory, or checks a rerun against it (`--check`) |
| `energies.json` | Every number below |

`<mol>` is `h2o`, `tools/emit/rasci_reference.py`'s water, and
`nh3_str2`, `tools/emit/rasscf_reference.py`'s `STRETCHED_AMMONIA`: the
milestone's `h2o_631g_hexs114` and `nh3_str2_631g_hexs114`. All in C1, in
6-31G given inline from `data/basis/6-31g.json`, its strings verbatim.
Each input stands alone: it repeats the SCF and the ground partner's
RASSCF, headed `* stage ground`, and starts what follows from its
orbitals.

## The space, and the 1s

`Inactive = 2`, `Ras1 = 1`, `Ras2 = 4`, `Ras3 = 0`. `nActEl = 6 1 0` is
six electrons and at most one hole in RAS1; `HEXS = 1; 1` (one space,
number 1) adds the lower limit, one hole. DEXS is `nActEl = 6 2 0` and
`DEXS = 1; 1`.

**`Alter = 1; 1 1 3`** brings the 1s into RAS1: it swaps orbitals 1 and 3
of the SCF, so the start is RAS1 the 1s, RAS2 the SCF's orbitals 4 to 7
(`active_start_orbitals`), inactive its 2 and 3.

**`SUPSym` holds the 1s**, the keyword OpenMolcas's own core-hole tests
use. It gives the orbital a supersymmetry of its own, and the super-CI
drops every rotation between orbitals of different supersymmetry
(`rasscf/sxham.F90`:328-334): the 1s with the inactive, the RAS2 and the
secondary orbitals, all of them. What is left is inactive-RAS2,
inactive-secondary and RAS2-secondary. So the held 1s is the SCF's:
`ras1_overlap_with_scf_1s` is 1 within 1e-14 in every held reference and
in the `CIOnly` ones, and its coefficient on the heavy atom's first s
function (`ras1_1s_coefficient`) is 0.9958 in water and 0.9963 in
ammonia. The keyword's argument is the orbital's number: 1 in the ground
stage, where it follows the `Alter` (`rasscf/proc_inp.F90`:2785-2792
swaps the labels with the orbitals), 3 afterwards.

## The references

| Reference | Converged | Energies (hartree) |
|---|---|---|
| `h2o_ground` | 31 iterations | −76.03707991 |
| `h2o_ground_free` | no, 200 iterations | −76.03830935 at the last, still falling |
| `h2o_hexs_ci` | `CIOnly` | −55.84824817, −55.84065445, −55.05051152, −54.99971530 |
| `h2o_hexs_sa4` | 14 iterations | −56.22807269, −56.13645371, −55.66857095, −55.66577071 |
| `h2o_hexs_sa4_free` | no, stopped at iteration 5 | average −55.43 → −55.59 → −64.06 → −73.31 → −69.12 |
| `h2o_dexs_ci` | `CIOnly` | −32.65815237 |
| `nh3_str2_ground` | 20 iterations | −56.03445258 |
| `nh3_str2_ground_free` | no, 200 iterations | −56.03592880 at the last |
| `nh3_str2_hexs_ci` | `CIOnly` | −41.16181042, −41.06535168, −40.95067289, −40.91665081 |
| `nh3_str2_hexs_sa4` | 18 iterations | −41.28123901, −41.21039563, −41.11663260, −41.10559451 |
| `nh3_str2_hexs_sa4_free` | 40 iterations, not core-hole states | −55.94263022, −55.81915044, −55.71991771, −55.63493037 |

**With nothing held the 1s leaves RAS1, in all four runs.**

- The ground partners: the 1s goes to the inactive space (overlap 0.9975
  of an inactive orbital with the SCF's 1s in water, 0.9997 in ammonia)
  and a valence orbital takes its place in RAS1 (overlap 0.068 and 0.022).
  The energy falls below the held one, by 1.2e-3 hartree in water and
  1.5e-3 in ammonia, and neither run converges. The held ground partner is
  a stationary point under the constraint, not a minimum of the RASSCF.
- Water's HEXS: the average falls by 13 hartree in five iterations, the
  program stops with "Rasscf energy diverges" and then aborts, so there
  are no root energies and no final orbitals (`rasscf_energies` is empty).
- Ammonia's HEXS converges to valence-hole states: the hole HEXS forces is
  in an N 2p-like orbital, the 1s is doubly occupied and inactive (overlap
  1.0000), and the roots lie 0.09 to 0.40 hartree above the ground
  partner.

## The core hole, root by root

Energies above the ground partner, hartree, against the issue's bar of
15, and RAS1's occupation, from each root's 1-RDM.

| Reference | Root 1 | Root 2 | Root 3 | Root 4 | RAS1 |
|---|---|---|---|---|---|
| `h2o_hexs_ci` | 20.1888 | 20.1964 | 20.9866 | 21.0374 | 1 |
| `h2o_hexs_sa4` | 19.8090 | 19.9006 | 20.3685 | 20.3713 | 1 |
| `nh3_str2_hexs_ci` | **14.8726** | **14.9691** | 15.0838 | 15.1178 | 1 |
| `nh3_str2_hexs_sa4` | **14.7532** | **14.8241** | **14.9178** | **14.9289** | 1 |
| `h2o_dexs_ci` | 43.3789 | | | | 0 |

**Six of ammonia's eight roots miss the bar of 15 hartree**, by 0.03 to
0.25. They are 1s-hole states all the same: RAS1 is the N 1s (above) and
its occupation is 1 within 1e-15 in every root. Nitrogen's 1s lies at
−15.66 hartree in the SCF, and the hole's relaxation and the
electron's place in the valence take the excitation to about 15 (401 to
411 eV): the bar sits on nitrogen's K edge rather than below it. RAS1's
occupation is 1 within 1e-15 in every HEXS root and exactly 0 in the DEXS
one, both inside 1e-8.

## The RASPT2 cases

`<ref>_ipea0` is state-specific at `IPEA = 0.0`; `<ref>_ipea0_imag` adds
`Imaginary = 0.2`; `<ref>_xms_ipea0` is `XMultistate = all` at `IPEA =
0.0`. The state-specific ones are `Multistate = all` with `NoMultistate`,
which runs every root and couples none (`caspt2/procinp_caspt2.F90`:434).
All give `Frozen = 0`, so the inactive orbitals are correlated,
`Convergence = 1.0e-10`, `MaxIter = 300`, `NoMix` and `NoOrbitals`, and
`WTHR = 1.0e9 0.025 0.005`, which prints every first-order function
rather than the near-singular ones and changes no energy. Every solve
converged.

Over `<mol>_hexs_sa4` the perturbation is small and the energies are
usable: reference weights 0.89 to 0.97 state-specific. After XMS's
rotation two weights are lower, 0.67 (water's fourth) and 0.77 (ammonia's
second).

| Case | Root 1 | Root 2 | Root 3 | Root 4 |
|---|---|---|---|---|
| `h2o_hexs_sa4_ipea0` | −56.33560823 | −56.25309753 | −55.77170075 | −55.74828768 |
| `h2o_hexs_sa4_ipea0_imag` | −56.33560086 | −56.25308308 | −55.76999875 | −55.74811526 |
| `h2o_hexs_sa4_xms_ipea0` | −56.33959996 | −56.25844023 | −55.77590529 | −55.75211012 |
| `nh3_str2_hexs_sa4_ipea0` | −41.38236756 | −41.30586958 | −41.20000890 | −41.18928777 |
| `nh3_str2_hexs_sa4_ipea0_imag` | −41.38234524 | −41.30578547 | −41.20051413 | −41.18921228 |
| `nh3_str2_hexs_sa4_xms_ipea0` | −41.38758018 | −41.31008675 | −41.20289171 | −41.19192451 |

**Over `<mol>_hexs_ci` they are solutions of the equations and not
energies to compare states by.** The ground partner's orbitals are not
relaxed for the hole, and the valence part of H0 has small or negative
denominators. Water's reference weights are 0.44, 0.15, 0.036 and 0.0097
at IPEA 0 with E2 of −0.56, −1.08, −1.10 and −2.70 hartree, and the
imaginary shift does not repair them (root 3's E2 becomes −5.57);
ammonia's second root has weight 0.020 at IPEA 0, and 0.87 with the shift.
They stay useful as a check of an implementation's amplitudes, at a wider
bar where the weight is small. The refilling functions are not the cause:
their part of E2 is at most 1.5e-3 hartree in every state (below).

## The RASSI runs

At `<mol>_hexs_sa4`'s orbitals: state 1 is the ground state, a `CIOnly`
run in the space with no lower limit (−75.71689308 in water, −55.89665029
in ammonia), states 2 to 5 the HEXS roots.

| Root | Water: dipole (a.u.) | f | Ammonia: dipole (a.u.) | f |
|---|---|---|---|---|
| 1 | (0, 0, 0.055696) | 0.040304 | (−0.042104, 0.012621, 0.057584) | 0.051135 |
| 2 | (0, −0.064821, 0) | 0.054848 | (−0.022480, 0.066021, −0.028328) | 0.055481 |
| 3 | (0, −0.018474, 0) | 0.004561 | (0.002852, 0.006694, −0.009069) | 0.001332 |
| 4 | (0, 0, −0.009271) | 0.001149 | (−0.002211, −0.005169, 0.006952) | 0.000788 |

These are `input_states`: ⟨I\|μ\|J⟩ over the CI vectors as the RASSCF
wrote them (`Mein`), f = ⅔ ΔE \|μ\|² from them and the RASSCF energies,
by `energies.py`. **They are not the ones RASSI's own oscillator
strengths come from.** The HEXS roots are eigenvectors in the projected
space and the ground state in the whole one, so they are neither
orthogonal (overlaps up to 4.6e-4) nor uncoupled (H elements up to 0.035
hartree), and RASSI diagonalizes H over the five states first.
`eigenstates` has the energies, dipoles (`Mees`) and oscillator strengths
after that. The two differ by up to 4.5e-5 a.u. in a component for water
and 3.9e-4 for ammonia, and by up to 2.3 % in f.

**The nuclear term counts, for the same reason.** The dipole RASSI prints
is the whole operator's: the electronic part plus the nuclear dipole times
⟨I\|J⟩ (`rassi/mectl.F90`:206). For a neutral molecule that makes it
independent of the origin, although the states are not orthogonal. The
electronic part alone, about the centre of mass (`dipole_origin_bohr`),
is off from it by up to 4.6e-4 a.u., and by more elsewhere.

## What OpenMolcas does, read from its source

Paths are under `src/` of the commit above; lines are that commit's.

**(a) HEXS and DEXS are a projection of the sigma vector.** Neither adds a
shift and neither shortens the CI vector. The keyword takes a count and a
list of RAS (or GAS) spaces, so it acts on whichever spaces are named,
RAS1 or not (`rasscf/proc_inp.F90`:2796-2830 for HEXS, 2832-2866 for
DEXS). For each named space LUCIA marks the determinant blocks, one pair
of an α and a β string type each, in which both strings have the space's
largest occupation: those are the configurations with it full
(`lucia_util/i_am_so_excited.F90`:192-213). DEXS marks also the blocks one
electron short of that. So on RAS1 HEXS leaves
at least one hole and DEXS at least two, the upper limit staying
`nActEl`'s. The marked blocks of sigma are skipped or zeroed
(`lucia_util/rassg3.F90`:85-96 and 118-126), and their diagonal elements
set to zero (`lucia_util/gasdias.F90`:97-105 and 180-188). The number of
CSFs that remain is counted apart (`lucia_util/csfdim_gas.F90`:124-168)
and caps the explicit Hamiltonian the CI starts from
(`molcas_ci_util/lucia2molcas.F90`:33). When that explicit Hamiltonian
holds all of them it is diagonalized and is the answer
(`molcas_ci_util/davctl.F90`:96 and 130-133): the case here, 20 of 40
CSFs, so these HEXS runs do not exercise the sigma projection's own
iterations. The source does not say what a root would do whose start
vector had weight in the marked blocks; `molcas_ci_util/cstart.F90`:97-114
starts only from selected CSFs. A HEXS run with more CSFs than the
explicit Hamiltonian's size (`SDAV`), against a determinant CI, is the run
that would tell.

**(b) The orbital step knows nothing of the projection.** No HEXS or DEXS
symbol occurs in `rasscf/` outside the input's defaults, reading and
printing. The
super-CI leaves out rotations within one RAS space only
(`rasscf/proc_inp.F90`:3918-3941, "This is the only way the RAS concept is
explicitly used in the SX section"; `rasscf/sxham.F90`:312-326), so the
1s's rotations with the inactive, RAS2 and secondary orbitals are ordinary
parameters unless `SUPSym` removes them. A damping of core-hole rotations
is written in `rasscf/rotorb.F90`:139-165 but its switches are set to zero
just before it, so it never runs. The free runs above are what follows.

**(c) CASPT2 does not know of HEXS, and the functions that refill the 1s
are in its space, at denominators of about −20 hartree for O and −15 for
N.** No file of `caspt2/` mentions HEXS or DEXS. Its CSF space carries the
upper limits alone, at most `nHole1` holes and `nElec3` electrons
(`caspt2/sg_setup_caspt2.F90`:36-44): `csfs` is 40 in every case, the 20
with the 1s full among them. The thirteen classes are the ordinary ones
(`molcas_ci_util/caspt2_module.F90`:45-46). Take VJAI with the active
label t the 1s, an electron moved into it: its overlap is 2 − γ_tt
(`caspt2/mkse.F90`:53-54), which is 1 for a singly occupied 1s and would
be 0 for a full one, so the function is kept, and its H0 element carries
the 1s's own ε_t (`caspt2/mkbe.F90`:68-72). The denominator is that plus
the other orbitals' (`caspt2/resdia.F90`:43), large and negative, so no
shift is needed and the imaginary one, δ/(δ² + σ²), hardly moves them.

The runs show it. `denominators` splits every state's report (its sum
checked against E2 within 1e-5 hartree) at −5 hartree; nothing lies
between −12.4 and −1.1. Water has 272 refilling functions of 2116, at
−22.0 to −15.7 hartree, and ammonia 344 of 3168, at −16.5 to −12.5. They are in
VJTU, VJTI, ATVX, AIVX and VJAI. Over `<mol>_hexs_sa4` they **raise** E2
by 5.4e-4 to 1.3e-3 hartree a state, since the denominator is negative:

| E2 from the refilling functions (1e-3 hartree) | Root 1 | Root 2 | Root 3 | Root 4 |
|---|---|---|---|---|
| `h2o_hexs_sa4_ipea0` | 0.86 | 1.03 | 0.61 | 1.10 |
| `nh3_str2_hexs_sa4_ipea0` | 0.68 | 0.65 | 1.30 | 1.28 |

What the source does not settle is a refilling excitation within the
active space, E_tu with t the 1s: it is in no class, and the state it
makes is in CASPT2's CSF space and not in the CI's. It enters only as an
intermediate of the RDMs (`caspt2/mkfg3.F90`:297-374), where the filled-1s
CSFs are kept and two-hole ones dropped. A prototype's E2 with its RDMs'
intermediates cut each way, against these, is the run that would tell how
much that weighs.

## energies.json

`molecules.<mol>`: the geometry's source, the prototype case, the SCF
energy and `ao_functions`, the names of the AOs.

`references.<ref>`: the space (`ras`, `min_holes`, `max_holes`,
`electrons`, `inactive`), `weights`, `active_subspaces`,
`orbitals_are`, `converged` (null for `CIOnly`), and `stopped`,
`iterations` and `iteration_energies` where a run gives them;
`csfs` and, with HEXS or DEXS, `csfs_kept`; `rasscf_energies` (8
decimals, as printed) and their average; `natural_occupations`, a row a
root, and `subspace_occupations`, the diagonal of each root's 1-RDM over
the final orbitals, RAS1 first; the 1s's coefficient and overlaps, above.
The held references have `mo`, a row an orbital in the order inactive,
active, secondary, over `ao_functions`: the shells are
normalized contractions, the p functions x, y, z. A `_ci` reference's are
its ground partner's. An unconverged run's orbital fields are its last
iteration's.

`cases.<case>`: as #5475's, `reference`, `type`, `fock_operator`, the
shifts and orbital counts, `energies` (8 decimals), `states` with
`reference_energy`, `e2_non_variational`, `shift_correction`,
`e2_variational`, `total_energy`, `residual_norm`, `reference_weight`,
`class_contributions_1e-6` and `denominators` (above). A state-specific
total is the reference energy plus the variational E2. XMS adds
`f_model_space`, `u_xms_rotation` (the rotated states as columns),
`h_eff` over the rotated states and its eigenvectors in both bases;
`energies` are its eigenvalues.

`rassi.<ref>`: `input_states` and `eigenstates`, above, a row of
`transition_dipoles` and an entry of `oscillator_strengths` a HEXS root.
`checks`: the table of "The core hole, root by root".

Signs of dipoles, orbitals, vectors and off-diagonal elements are
phases, so `--check` compares magnitudes.

## Rerunning

The build is `tests/data/README.md`, "caspt2_outside", "Rerunning". Then,
from the repository root, with `<rundir>` an absolute path to a new
directory,

```bash
for f in experimental/ras/hexs/outside/*.input; do
  MOLCAS=<prefix>/build MOLCAS_NPROCS=1 OMP_NUM_THREADS=2 MOLCAS_MEM=2000 \
    MOLCAS_WORKDIR=<rundir> <prefix>/build/pymolcas "$f" \
    -oe <rundir>/$(basename "$f" .input).log
done
python experimental/ras/hexs/outside/energies.py --check <rundir>
```

Three of them end with a non-zero return code, as recorded:
`h2o_ground_free`, `nh3_str2_ground_free` (96, not converged) and
`h2o_hexs_sa4_free` (250, the abort).
