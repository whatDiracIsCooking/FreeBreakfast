# raspt2/outside

OpenMolcas's RASPT2 energies over the prototype's RAS references, at
fixed geometries, conventional integrals, for the comparison of #5482
("which variant OpenMolcas computes"). Made by #5475, in the shape of
[`tests/data/caspt2_outside/`](../../../../tests/data/caspt2_outside/)
(#4701; [`tests/data/README.md`](../../../../tests/data/README.md),
"caspt2_outside", is its recipe, kept here).

## What was run

**OpenMolcas v26.10, commit `32a60dfd712fb951e66e775fd4a515b5b65a5ac3`**,
built from source out of tree on the cloud container with conda-forge's
gcc and gfortran 16.2.0, `-DLINALG=Internal` (its reference LAPACK
submodule, `04b044e0`), `-DOPENMP=OFF -DMPI=OFF -DHDF5=ON
-DCMAKE_BUILD_TYPE=Release`. Its own tests, `pymolcas verify -m caspt2`,
passed on that build (79 of 79 OK: 15 standard, 63 additional, 1 grayzone; 0 failed critical tests; 26 minutes at `-j 1`). Each input ran as `pymolcas
<name>.input -oe <name>.log` with `MOLCAS_NPROCS=1`, `OMP_NUM_THREADS=2`,
`MOLCAS_MEM=2000`, one at a time, and `energies.py <logdir>` read
`energies.json` out of the logs. A second run of every input, in a fresh
scratch, reproduced every energy in it (`energies.py --check
<logdir>`: 93 energies, largest difference 0.0 Eh, none over 1e-10). Each input takes a few seconds (2 to 6 s; the seven 25 s together, the rerun 31 s).

| File | What it is |
|---|---|
| `nh3_str2_ras121.input`, `nh3_str2_ras121_sa2.input`, `nh3_cation_ras112.input` | The three RAS references: `&GATEWAY` (6-31G inline, `NoCD`), `&SEWARD`, `&SCF`, `&RASSCF` with `Ras1`, `Ras2`, `Ras3` and `nActEl = N 1 1`, then one `&CASPT2` a case, each headed `* case <name>` |
| `nh3_str2_cas44_ras.input`, `nh3_str2_cas44.input` | The control: the same four orbitals all in `Ras2`, as a RASSCF with RAS1 and RAS3 empty (`Ras1 = 0`, `Ras3 = 0`, `nActEl = 4 0 0`) and as the plain CASSCF (`nActEl = 4`, no `Ras1` or `Ras3`), each with its `&CASPT2` at IPEA 0 |
| `nh3_str2_cas44_sa2.input`, `nh3_cation_cas34.input` | The CASSCFs the other two references' limits are measured against, over the same four orbitals at the same weights and spin; no `&CASPT2` |
| `energies.py` | Writes `energies.json` from the logs, or checks a rerun's logs against it (`--check`) |
| `energies.json` | The program, version, commit, build and run; per reference the SCF and RASSCF energies, the occupations and the active orbitals' subspaces; per case every number below; the checks |

The inputs were written once, by hand-run code that is not kept: the
geometry and basis are copied, the keywords are the table's below. The
committed inputs differ from the ones run by their header comment's paths
alone, rewritten when this directory moved to `experimental/ras/`.

## The references

All in C1 (no `Symmetry`), in 6-31G given inline from
`data/basis/6-31g.json`: its exponent and coefficient strings verbatim,
an sp shell written as one s and one p contraction over its exponents
(zero where a contraction does not reach). OpenMolcas renormalizes each
contraction, which no energy sees. The geometries are
`tools/emit/rasscf_reference.py`'s, in Ångström, verbatim. Every RASSCF
gives `Thrs = 1.0e-11 1.0e-7 1.0e-7`, `CIMX = 200`, `Iter = 200 100`.

| Reference | Prototype case | Geometry | State | Inactive, RAS1, RAS2, RAS3 (electrons, holes, electrons) | Roots | Bind control |
|---|---|---|---|---|---|---|
| `nh3_str2_ras121` | `nh3_str2_631g_ras121` | `STRETCHED_AMMONIA` | singlet | 3, 1, 2, 1 (4, 1, 1) | 1 | `nh3_str2_cas44` |
| `nh3_str2_ras121_sa2` | `nh3_str2_631g_ras121_sa2` | `STRETCHED_AMMONIA` | two singlets at equal weights | 3, 1, 2, 1 (4, 1, 1) | 2 | `nh3_str2_cas44_sa2` |
| `nh3_cation_ras112` | `nh3_cation_631g_ras112` | `AMMONIA`, charge +1 | doublet | 3, 1, 1, 2 (3, 1, 1) | 1 | `nh3_cation_cas34` |
| `nh3_str2_cas44_ras`, `nh3_str2_cas44` | | `STRETCHED_AMMONIA` | singlet | 3, 0, 4, 0 (4) | 1 | |
| `nh3_str2_cas44_sa2` | | `STRETCHED_AMMONIA` | two singlets at equal weights | 3, 0, 4, 0 (4) | 2 | |
| `nh3_cation_cas34` | | `AMMONIA`, charge +1 | doublet | 3, 0, 4, 0 (3) | 1 | |

The prototype's RAS cases are its frontier orbitals: three core, then
RAS1, RAS2 and RAS3 in the SCF's order. RASSCF takes them the same way
from its start orbitals: `Inactive` first, then RAS1, RAS2, RAS3, each
the next orbitals in order (`active_start_orbitals`: RAS1 from orbital 4,
RAS2 and RAS3 after it, numbered from 1). The singlets start from the
RHF. The cation starts from the ROHF, the prototype's start: OpenMolcas's
`&SCF` has no ROHF, so its UHF's natural orbitals (`$Project.UnaOrb`)
start a RASSCF of one electron in one orbital (`Inactive = 4`, `Ras2 =
1`), whose energy is the ROHF's (`rohf_energy`; PySCF's DF-ROHF is
1.2e-6 above it), and the RAS and CAS references start from its
orbitals (`$Project.RasOrb`). From the UHF's natural orbitals directly,
the RAS [1, 1, 2] RASSCF stopped at another solution, 7.8e-4 hartree
above the prototype's minimum; from the ROHF it reaches the prototype's
(below).

Every RASSCF here reached the prototype's minimum: each energy is within
1.2e-5 hartree, the density fitting's difference, of `mcscf/gpu/tests/data/rasscf_df.json`'s
`minimum.energy` (ras121 4.4e-6, the average of the two singlets 1.2e-5,
the cation 1.0e-6; the CASSCFs against its `casscf_energy` 4.5e-6,
1.7e-6 and, for the singlets' average, 1.1e-5).

**The limits bind**, docs/rasscf.md's `BINDS` bar, 1e-5 hartree, the
RASSCF's (weighted) energy above its control CASSCF's: `nh3_str2_ras121` 1.04679e-3 over `nh3_str2_cas44`, `nh3_str2_ras121_sa2` 1.62899e-3 over `nh3_str2_cas44_sa2` (the averages at [0.5, 0.5]), `nh3_cation_ras112` 1.40047e-3 over `nh3_cation_cas34`; each passes.

**The control**: `nh3_str2_cas44_ras` and `nh3_str2_cas44` are one
calculation; their RASSCF energies, orbitals' occupations and CASPT2
numbers agree to every printed digit, E2 −0.0748204798 in both, a difference of 0.0 against the 1e-9 bar.

`natural_occupations` are each root's natural orbitals over the whole
active space, as the log prints them (6 decimals).
`subspace_occupations` are the final orbitals', the RASSCF's
"pseudonatural" orbitals: the weighted 1-RDM diagonalized within RAS1,
RAS2 and RAS3 apart, so in `active_subspaces`' order, at the 4 decimals
the orbital printout gives. Over a RAS reference the two differ: the
singlet's RAS1 orbital holds 1.5435 electrons and its RAS3 orbital
0.4512, against natural occupations 1.884 to 0.115, the RAS1-RAS3 block
of the 1-RDM that the subspaces keep apart.

## The cases

| Case | Reference | `IPEA` | `Shift` | `Imaginary` | `Frozen` | Multistate |
|---|---|---|---|---|---|---|
| `nh3_str2_ras121_ipea0` | `nh3_str2_ras121` | 0.0 | | | 0 | |
| `nh3_str2_ras121_ipea0_shift` | `nh3_str2_ras121` | 0.0 | 0.2 | | 0 | |
| `nh3_str2_ras121_ipea0_imag` | `nh3_str2_ras121` | 0.0 | | 0.2 | 0 | |
| `nh3_str2_ras121_ipea025` | `nh3_str2_ras121` | 0.25 | | | 0 | |
| `nh3_str2_ras121_ipea0_fc` | `nh3_str2_ras121` | 0.0 | | | 1 | |
| `nh3_str2_ras121_sa2_xms_ipea0` | `nh3_str2_ras121_sa2` | 0.0 | | | 0 | `XMultistate = all` |
| `nh3_cation_ras112_ipea0` | `nh3_cation_ras112` | 0.0 | | | 0 | |
| `nh3_str2_cas44_ras_ipea0` | `nh3_str2_cas44_ras` | 0.0 | | | 0 | |
| `nh3_str2_cas44_ipea0` | `nh3_str2_cas44` | 0.0 | | | 0 | |

Every case also gives `Convergence = 1.0e-10`, `MaxIter = 300`, `NoMix`
and `NoOrbitals`, as `caspt2_outside`'s, and the keywords mean what
`tests/data/README.md`, "caspt2_outside", "Which keywords fix H0", says:
`Frozen = 1` freezes the lowest quasi-canonical inactive orbital, `IPEA`
0.0 is written over its default of 0.25, and E2 (Variational) is the
Hylleraas functional at the shifted amplitudes.

## What OpenMolcas's RASPT2 is, read from its source

Paths are under `src/` of the commit above; lines are that commit's.

**(a) The active Fock between subspaces is dropped from H0, and the
active orbitals are rotated within each subspace first.** The
quasi-canonical orbitals diagonalize the Fock matrix within the
inactive, RAS1, RAS2, RAS3 and secondary blocks apart, one `DIAFCK` a
block (`caspt2/mkrptorb.F90`:124-179; the block list in the comment at
`caspt2/orbctl.F90`:45-52; "the zero-ing out of the off-diagonal blocks
happens here", `caspt2/mkrptorb.F90`:93), the CI vectors transformed to
match (`caspt2/orbctl.F90`:50-52). For a CAS that is the whole active
block; for a RAS it leaves f_tu between two subspaces non-zero. H0's
active part then reads only the diagonal ε_t = f_tt: its value on a CSF
is Σ_w ε_w n_w (`caspt2/h0diag_caspt2.F90`:47-49, through `ETA` in
`caspt2/dielmv.F90`:47 and 64, `ETA(ILEV) = EPSA(...)` at
`caspt2/poly3.F90`:67; "H0_I = \sum_t e_{t} |I><I|E_{tt}|I><I|" and
"this only works if the Fock matrix is presented in the block diagonal
form", `caspt2/mkfg3.F90`:225-228), its F matrices subtract `EPSA`
alone (`caspt2/mkfg3.F90`:323, 555-559, 606-620), and E_0's active sum
is Σ_t ε_t γ_tt (`EASUM`, `caspt2/stini.F90`:92-97). The couplings
between classes are the inactive-active, inactive-secondary and
active-secondary blocks alone, `FIT`, `FIA`, `FTA` and their transposes
(`caspt2/sigma_caspt2.F90`:27, 105-112): no active-active block. So
OpenMolcas's H0 is the block-diagonal one, f_tu zeroed between RAS
subspaces, in the subspace-wise quasi-canonical basis.

**(b) No excitation within the active space is in the first-order
space, and the RDMs are of the RAS space alone.** The first-order space
is the thirteen classes `VJTU`, `VJTIP`, `VJTIM`, `ATVX`, `AIVX`,
`VJAIP`, `VJAIM`, `BVATP`, `BVATM`, `BJATP`, `BJATM`, `BJAIP`, `BJAIM`
(`molcas_ci_util/caspt2_module.F90`:45-46), each with at least one
inactive (`I`, `J`) or secondary (`A`, `B`) label: none is an E_tu or
E_tu E_vx over active labels alone, so a determinant the RAS limits
exclude, reached by an active-to-active excitation, is not in it. And
the reference's density matrices are built inside the RAS space: the
GUGA graph CASPT2 sets up carries the RAS1 hole and RAS3 electron
limits (`caspt2/sg_setup_caspt2.F90`:36-44, `nRsPrt = 3`), whose
vertices that violate them are deleted (`sguga_util/sguga.F90`:259-264),
and G1, G2 and G3 and their F contractions are dot products of
E_pq\|0⟩ vectors over that graph's CSFs (`caspt2/mkfg3.F90`:297, 361,
372-374: "<0| E_zy E_ut |0> = G_tu,yz" as `dot_product(BUF2(1:nsgm1),
BUF1(1:nsgm1,ib))`, `nsgm1` the RAS space's CSF count). So each
intermediate between two generators is projected on the RAS space: G2
and G3 are not the exact ⟨0\|E E\|0⟩ and ⟨0\|E E E\|0⟩ whenever one
generator leaves it. This is read from the source, not run: #5482, the
prototype's oracle with the RDMs at the RAS space's reach (#5477's)
against these energies, is the run that tells whether the energies see
it.

**(c) The IPEA shift reads the diagonal of the active 1-RDM in the
subspace-wise quasi-canonical basis, as for a CAS.** Each class's
diagonal gains ½ ε S_PP s_P from `DREF`'s γ_tt (`caspt2/mkbe.F90`:76,
`caspt2/mkbg.F90`:73, `caspt2/mkba_dp.F90`:101, and `mkbb.F90`,
`mkbc_dp.F90`, `mkbd.F90`, `mkbf.F90` alike, as
`tests/data/README.md`, "caspt2_outside", lists), and no file of
`caspt2/mkb*.F90` reads `nRas1`, `nRas2` or `nRas3`: nothing about the
shift is particular to a RAS reference. The γ_tt are those of the
orbitals (a) makes, rotated within each subspace, not the basis where
the whole active Fock is diagonal; G1 itself is exact (one generator,
`caspt2/mkfg3.F90`:332). Whether OpenMolcas's IPEA energy is that
reading is `nh3_str2_ras121_ipea025` against the prototype's, at #5482.

## energies.json

As `tests/data/caspt2_outside/energies.json`'s, with the RAS fields.
`references.<ref>`: `input`, `geometry`, `prototype` (the
`rasscf_reference.py` case), `charge`, `multiplicity`, `ras`,
`max_holes` and `max_electrons`, `weights`, `inactive`, `scf` and
`scf_energy` (the `&SCF`'s, the cation's UHF), `rohf_energy` (the
cation's), `rasscf_energies` (one a root, 8 decimals as printed),
`rasscf_average` (at `weights`), `rasscf_iterations`,
`natural_occupations` (one row a root), `subspace_occupations`,
`active_subspaces` and `active_start_orbitals`. `cases.<case>`:
`reference`, `type` and `fock_operator` as the log prints them, `ipea`,
`real_shift`, `imaginary_shift`, the `frozen`, `inactive`, `active` and
`secondary` counts, `energies` (the log's "Total energy" lines, 8
decimals) and `states`, one entry a state (a rotated state for XMS) with
`reference_energy`, `e2_non_variational`, `shift_correction`,
`e2_variational`, `total_energy`, `residual_norm`, `reference_weight`
(10 decimals, 5 for the weight), and `class_contributions_1e-6`, the
solve's last iterate per class, as `caspt2_outside`'s. The XMS case adds
`f_model_space` (⟨I\|F̂\|J⟩ over the input roots), `u_xms_rotation` (its
eigenvectors, the rotated states as columns), `h_eff` (symmetric, over
the rotated states), `energies` (H_eff's eigenvalues ascending) and
`h_eff_eigenvectors_rotated_basis` and `h_eff_eigenvectors_input_states`
(rows as printed). `checks`: each RAS reference's `rasscf_minus_casscf`
against its control at the `BINDS` bar, and `control_e2`, the two
control E2s' difference at 1e-9. Signs of vectors and off-diagonals are
the roots' phases and OpenMolcas's unfixed eigenvector signs, as there.

## Rerunning

The build is `tests/data/README.md`, "caspt2_outside", "Rerunning", at
`make -j2` on the cloud container; then, from the repository root,

```bash
for f in experimental/ras/raspt2/outside/*.input; do
  MOLCAS=<prefix>/build MOLCAS_NPROCS=1 OMP_NUM_THREADS=2 MOLCAS_MEM=2000 \
    MOLCAS_WORKDIR=<scratch> <prefix>/build/pymolcas "$f" \
    -oe <logdir>/$(basename "$f" .input).log
done
python experimental/ras/raspt2/outside/energies.py --check <logdir>
```
