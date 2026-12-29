# The shared test data

Data more than one member's tests may read, kept at the workspace root:
the geometries (`*.xyz`, Angstrom, their comment line saying what each
is) and the outside programs' numbers below.

## caspt2_outside

OpenMolcas's CASPT2 energies at fixed geometries, conventional integrals,
for the outside comparison of `[caspt2]` ([`docs/caspt2.md`](../../docs/caspt2.md),
"The bars": E2 and the multistate correlation energies within 2e-4 Eh),
which `fb-mcscf`'s `mrpt/gpu/tests/device/caspt2_outside_device.rs` reads over
the DF-CASSCF references of its `tests/data/caspt2_outside/`. Made by
#4701.

### What was run

**OpenMolcas v26.10, commit `32a60dfd712fb951e66e775fd4a515b5b65a5ac3`**,
built from source out of tree with conda-forge's gcc and gfortran 16.2.0,
`-DLINALG=Internal` (its reference LAPACK submodule, `04b044e0`),
`-DOPENMP=OFF -DMPI=OFF -DHDF5=ON -DCMAKE_BUILD_TYPE=Release`. Its own
tests, `pymolcas verify -m caspt2` (the default groups' tests that run
`&CASPT2`), passed on that build; the PR quotes the count. Each input ran
as `pymolcas <name>.input` with `MOLCAS_NPROCS=1`, `OMP_NUM_THREADS=2`,
`MOLCAS_MEM=2000`, and `energies.json` was read out of the logs. Rerunning
each committed input once reproduced every energy in it within 1e-10 Eh
(the last printed digit), and every vector up to the sign below.

| File | What it is |
|---|---|
| `h2o.input`, `n2.input`, `ethylene.input`, `nh2.input` | One OpenMolcas input a reference: `&GATEWAY` (the basis inline, `NoCD`), `&SEWARD`, `&SCF`, `&RASSCF`, then one `&CASPT2` a case, each headed `* case <name>` |
| `n2.xyz`, `nh2.xyz` | The two geometries `tests/data/` did not have; water and ethylene are `tests/data/h2o.xyz` and `tests/data/ethylene.xyz` |
| `energies.json` | The program, version, commit and build; per reference the SCF and CASSCF energies and natural occupations; per case every number below |

### The references

All in C1 (no `Symmetry` keyword, so the log's one irrep is `a`), in
cc-pVDZ given inline from `data/basis/cc-pVDZ.json`: its exponents and
coefficients verbatim, its d shells spherical (SEWARD's default).
OpenMolcas renormalizes each contraction, which no energy sees. The
active orbitals are the RASSCF's pick from the SCF orbitals by
`Inactive` and `Ras2`, and each converged to the solution whose
occupations are recorded.

| Reference | Geometry | State | Inactive, active (electrons) | Roots | `Frozen` when on |
|---|---|---|---|---|---|
| `h2o` | `tests/data/h2o.xyz` | singlet | 3, 4 (4) | 1 | 1 |
| `n2` | `n2.xyz`, r = 1.0977 Å | singlet | 4, 6 (6) | 1 | 2 |
| `ethylene` | `tests/data/ethylene.xyz` | singlet, SA-CASSCF at equal weights | 7, 2 (2) | 3 | 2 |
| `nh2` | `nh2.xyz`, ²B₁ | doublet, from the UHF natural orbitals (`FileOrb = $Project.UnaOrb`) | 3, 3 (3) | 1 | 1 |

Ethylene's three roots are the whole CAS(2,2) singlet space: N, V
(occupations 1, 1) and Z. Their average density is V's own, so V's
E2 is the same under XMS and RMS; N and Z mix, V does not.

### The cases

Each reference runs seven `&CASPT2` cases, `<ref>_<tag>`, and ethylene
seven of each multistate form, `ethylene_{xms,xdw,rms}_<tag>`:

| Tag | `IPEA` | `Shift` | `Imaginary` | `Frozen` |
|---|---|---|---|---|
| `ipea0` | 0.0 | | | 0 |
| `ipea0_shift` | 0.0 | 0.2 | | 0 |
| `ipea0_imag` | 0.0 | | 0.2 | 0 |
| `ipea0_fc` | 0.0 | | | the table's |
| `ipea025` | 0.25 | | | 0 |
| `ipea025_shift` | 0.25 | 0.2 | | 0 |
| `ipea025_imag` | 0.25 | | 0.2 | 0 |

Every case also gives `Convergence = 1.0e-10` (the residual norm; its
default is 1e-6), `MaxIter = 300`, `NoMix` and `NoOrbitals`, and keeps
`Thresholds` at its defaults, 1e-10 and 1e-8.

### Which keywords fix H0, against `docs/caspt2.md`

- **State-specific** (no multistate keyword; the log's "Fock operator
  state-specific"): the root's own Fock, the page's "The state-specific
  result".
- **XMS**, `XMultistate = all`: one Fock of the average density at equal
  weights 1/n over the roots, whatever the RASSCF weights were
  (`wgtinit.F90`; equal here anyway), its matrix over the roots diagonalized
  and the roots rotated, then H_eff symmetrized: the page's XMS.
- **XDW**, `XMultistate = all`, `DWMS = 50.0`, `DWType = 1`. `DWType` has
  no default and must be given; 1 is the squared energy difference over the
  rotated states' ⟨Ĩ\|H\|Ĩ⟩, the page's ω. The weights are printed only at
  `MOLCAS_PRINT=VERBOSE`, which the input sets around the XDW cases alone.
- **RMS**, `RMultistate = all`: XMS's rotation, then each rotated state's
  own density (weights the identity), the page's ζ → ∞.
- **IPEA**, `IPEA = ε`, whose default is 0.25, so the 0.0 is written. Each
  class's diagonal gains ½ ε S_PP s_P, s_P summed over the operator's
  active labels: **γ_tt for each label it creates into and 2 − γ_tt for
  each it annihilates from** (`mkbe.F90`: E, E_ti E_aj, γ_tt; `mkbg.F90`:
  G, E_ai E_bt, 2 − γ_tt; `mkbb.F90` B γ_tt + γ_uu; `mkbf.F90` F 4 − γ_tt
  − γ_uu; `mkba_dp.F90` A, E_ti E_uv, γ_tt + γ_uu + 2 − γ_vv;
  `mkbc_dp.F90` C, E_at E_uv, 4 − γ_tt − γ_vv + γ_uu; `mkbd.F90` D, E_ai
  E_tu, γ_tt + 2 − γ_uu). That is the page's "IPEA" convention, which
  the comparison bears out where every γ_tt is near 2 or 0; at a singly
  occupied active orbital the two miss each other by up to 2.3e-3 Eh
  (#6637).
- **The orbitals.** OpenMolcas first takes quasi-canonical orbitals: the
  Fock that defines H0 diagonal within the inactive, the active and the
  secondary blocks, the CI vectors transformed to match. **The active
  block is rotated too**, so an IPEA case's γ_tt are in the basis where
  f_tu is diagonal: the state's Fock for a state-specific case, the
  average's for XMS, each rotated state's for XDW and RMS (one state a
  group, `procinp_caspt2.F90`). At `IPEA = 0` the rotation changes
  nothing; at 0.25 the comparison must diagonalize f_tu first. `Frozen =
  n` freezes the lowest n quasi-canonical inactive orbitals; its default
  is a deep-core table, so 0 is written.
- **The shifts.** `Shift` and `Imaginary` are the page's real and
  imaginary shifts. "E2 (Non-variational)" is ⟨0\|H\|Ψ1⟩ at the shifted
  amplitudes, the page's E_shift; "E2 (Variational)" is the unshifted
  Hylleraas functional there, the page's reported E2; "Shift correction"
  is their difference. Without a shift the two are equal.
- **What differs by design**: conventional integrals here against the
  tree's density fitting, the comparison's 2e-4 Eh bar; OpenMolcas's
  linear-dependence cuts (`Thresholds`) against the page's, far below
  that bar at these spaces.

### energies.json

`references.<ref>`: `scf_energy`, `casscf_energies` (one a root, 8
decimals as printed) and `natural_occupations` (one row a root).
`cases.<case>`: `reference`, `type` and `fock_operator` as the log
prints them, `ipea`, `real_shift`, `imaginary_shift`, the `frozen`,
`inactive`, `active` and `secondary` counts, and `states`, one entry a
state (a rotated state in the multistate forms) with
`reference_energy`, `e2_non_variational`, `shift_correction`,
`e2_variational`, `total_energy`, `residual_norm`, `reference_weight`
(10 decimals, 5 for the weight), and `class_contributions_1e-6`, the
solve's last iterate per class in OpenMolcas's names (VJTU = A = Si,
VJTI = B = Sij, ATVX = C = Sr, AIVX = D = Sir, VJAI = E = Sijr, BVAT = F
= Srs, BJAT = G = Srsi, BJAI = H = Sijrs), at the 6 decimals the table
prints. A multistate case adds `f_model_space` (⟨I\|F̂\|J⟩ over the input
roots, F̂ with its core part), `u_xms_rotation` (its eigenvectors, the
rotated states as columns), `h_eff` (over the rotated states, the
log's "Effective Hamiltonian matrix (Symmetric)" filled out from its lower
triangle; XDW prints an asymmetric one first, not recorded),
`energies` (H_eff's eigenvalues ascending, 8 decimals),
`h_eff_eigenvectors_rotated_basis` and `h_eff_eigenvectors_input_states`
(rows as printed), and for XDW `dw_type`, `dw_exponent` and `dwgt`,
OpenMolcas's DWGT(I, J): the weight of rotated state I in state J's
density, each column summing to 1, so the page's ω is its transpose.

**Signs**: the off-diagonals of `f_model_space` and `h_eff`, and every
vector, carry the roots' CI phases and OpenMolcas's unfixed eigenvector
signs; a rerun flipped some. Compare them up to sign, or after fixing
each vector's largest component positive as the page does.

### The RAS rows

OpenMolcas's RASPT2 at the same build, made by #5475 in
`experimental/ras/raspt2/outside/` and copied here by #6510, the inputs'
header paths alone rewritten: `ras_energies.json` (that directory's
`energies.json`, its `energies.py` the reader and rerun check) and the
seven `nh3_*.input`. Its `README.md` is the provenance and the
reading of OpenMolcas's source. In 6-31G inline from
`data/basis/6-31g.json`, `tools/emit/rasscf_reference.py`'s geometries,
`examples/ammonia_stretched.xyz` and `nh3.xyz` here, each RASSCF at
`Thrs = 1.0e-11 1.0e-7 1.0e-7` and every case's `&CASPT2` keywords as
above:

| Reference | State | Inactive, RAS1, RAS2, RAS3 (holes, electrons) | Cases |
|---|---|---|---|
| `nh3_str2_ras121` | singlet | 3, 1, 2, 1 (1, 1) | `ipea0`, `ipea0_shift`, `ipea0_imag`, `ipea0_fc` (`Frozen = 1`), `ipea025` |
| `nh3_str2_ras121_sa2` | two singlets at equal weights | 3, 1, 2, 1 (1, 1) | `xms_ipea0` |
| `nh3_cation_ras112` | doublet, from the ROHF's orbitals | 3, 1, 1, 2 (1, 1) | `ipea0` |
| `nh3_str2_cas44_ras`, `nh3_str2_cas44` | singlet, the control: RAS1 and RAS3 empty, and the CASSCF | 3, 0, 4, 0 | `ipea0` |
| `nh3_str2_cas44_sa2`, `nh3_cation_cas34` | the CASSCFs the limits bind against | 3, 0, 4, 0 | none |

OpenMolcas's RASPT2 H0 is the block-diagonal one, f_tu zeroed between
the subspaces, in orbitals quasi-canonical within each of the inactive,
RAS1, RAS2, RAS3 and secondary blocks apart; its first-order space has
no internal excitation; IPEA reads γ_tt in those orbitals. So an IPEA
case is compared in that frame, `fb-mcscf`'s `nh3_str2_ras121_ipea`, and
an IPEA-0 case, invariant to a rotation within a subspace, through the
step (`fb-steps`' `tests/device/caspt2_outside_ras_device.rs`), the XMS
case among them.

### The HEXS rows

OpenMolcas's core-excited references at the same build, made by #5774 in
`experimental/ras/hexs/outside/` and copied here by #6029, the inputs'
header paths alone rewritten: `hexs_energies.json` (that directory's
`energies.json`, its `energies.py` the reader and rerun check) and the
eleven inputs below. Its `README.md` is the provenance, the keys and the
reading of OpenMolcas's source. In 6-31G inline from
`data/basis/6-31g.json`, C1, `examples/water.xyz` and
`examples/ammonia_stretched.xyz`; two inactive orbitals, RAS1 the heavy
atom's 1s, four in RAS2, none in RAS3, six electrons, singlets.
`HEXS = 1; 1` asks at least one hole of RAS1 and `DEXS = 1; 1` two, and
`SUPSym` holds the 1s at the SCF's:

| Reference | What | Cases |
|---|---|---|
| `h2o_ground`, `nh3_str2_ground` | The ground partner, the 1s held | none |
| `h2o_hexs_ci`, `nh3_str2_hexs_ci` | Four HEXS roots at its orbitals (`CIOnly`) | `ipea0`, `ipea0_imag`, `xms_ipea0` |
| `h2o_hexs_sa4`, `nh3_str2_hexs_sa4` | The HEXS RASSCF over the four at equal weights, the 1s held | the same, and `rassi`: the ground state's dipoles to the four at these orbitals |
| `h2o_dexs_ci` | One DEXS root at the ground partner's orbitals | none |
| `*_ground_free`, `*_hexs_sa4_free` | The same RASSCFs with nothing held | none: the 1s leaves RAS1 in each, and only ammonia's HEXS one converges, to valence-hole states |

Read them with four things in mind:

- **The refilling functions are in its first-order space**: its CASPT2
  does not know of HEXS. They are compared with the functions kept
  ([`docs/caspt2.md`](../../docs/caspt2.md), "The classes").
- **The √2 of its VJTU–VJAI element.** OpenMolcas's H0 between VJTU and
  VJAI (Si and Sijr, coupled by f_ia) is √2 times the operators'
  (`caspt2/sgm.F90`: 1 and √2 where the mirror pair, ATVX and BJAT's, has
  √½ and 1). It is zero where f_ia is; over one root's Fock at the
  averages' orbitals it moves E2 by up to 7.2e-5 hartree, inside the
  comparison's 2e-4.
- **`h2o_hexs_sa4` is a symmetric saddle**, not the minimum: the
  average's CI-relaxed Hessian has the eigenvalue −0.058 there, over a
  mode the C2v start has no gradient along. The minimum
  (`h2o_631g_hexs114_sa4` of `mcscf/gpu/tests/data/caspt2/hexs/`) is
  32 millihartree lower, average −55.95699872 against −55.92470342 over
  the fit, so water's average is not compared. Ammonia's is the minimum.
- **Over the `_ci` references its RASPT2 energies are solutions of the
  equations, not energies to compare states by**: the orbitals are not
  relaxed for the hole, and water's reference weights fall to 0.0097.

### Rerunning

```bash
# a scratch prefix outside the repository: micromamba, then
micromamba create -p <prefix>/env -c conda-forge gfortran_linux-64 gcc_linux-64 \
    gxx_linux-64 cmake make python=3.12 pyparsing six hdf5
git clone --depth 1 --branch v26.10 https://gitlab.com/Molcas/OpenMolcas.git <prefix>/src
git -C <prefix>/src submodule update --init --depth 1 External/lapack
cmake -S <prefix>/src -B <prefix>/build -DLINALG=Internal -DOPENMP=OFF -DMPI=OFF \
    -DHDF5=ON -DCMAKE_BUILD_TYPE=Release   # the env's compilers as CMAKE_*_COMPILER
make -C <prefix>/build -j6
MOLCAS=<prefix>/build MOLCAS_NPROCS=1 OMP_NUM_THREADS=2 MOLCAS_WORKDIR=<scratch> \
    <prefix>/build/pymolcas tests/data/caspt2_outside/h2o.input -oe h2o.log
```
