# `raspt2/`: CASPT2 over a RAS reference, a host prototype

RASPT2 here is the fully internally contracted CASPT2 of
[`docs/caspt2.md`](../../../docs/caspt2.md) over a RAS reference
([`docs/rasscf.md`](../../../docs/rasscf.md)): the same eight classes, each
with an external index, built on a RASCI or RASSCF root (milestone 104). A
RAS CI vector embedded in the CAS determinant layout is a CAS-sector vector
with zeros, so `tools/emit/caspt2_reference.py`'s determinant-space oracle
applies to it as written. The milestone settles what that leaves open: which
H0, how far `fb-ci`'s extended space must reach, what omitting the internal
excitations costs, and which variant OpenMolcas computes. The working spec
is [`note/raspt2.md`](note/raspt2.md). It covers energies only.

This is plain Python over PySCF and numpy on the CPU, not Rust: `fb-ci`
links, so no Rust piece of it would build on the cloud. It needs no GPU and
no build of this tree, and it is on neither gate. It imports
`tools/emit/caspt2_reference.py`, `rasci_reference.py` and
`rasscf_reference.py` as modules and copies nothing out of them, so a
change in `tools/emit/` may break it, which `experimental/` allows. The
block order and the spec's field names are `rasscf.json`'s, so a state here
is what `[caspt2]` would read of a `[rasscf]`. Run everything from the
repository root with the `tools` dependency group:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools python -m raspt2.<script>
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools pytest -rs -s experimental/ras/raspt2/test_<module>.py
```

Importing `caspt2_reference` takes about 40 s, because its
`nevpt2_reference` imports block2, so every script and test pays that once.

## What is here

One row per module of the milestone. Each module's issue fills its own row.

| Module | Issue | What |
|--------|-------|------|
| [`note/raspt2.md`](note/raspt2.md) | #5474 | The working spec: the definition, the argument for the embedding and what it does not cover, and the four questions with the issue that answers each. |
| [`states.py`](states.py) | #5474 | The six references every later module reads, built with the generators' own functions and cached under `cache/` (gitignored). See "`states.py`" below. `test_states.py` checks the embedding, the energies, the minima against the fixture and the control against PySCF. |
| [`oracle.py`](oracle.py) | #5476 | RASPT2 by `caspt2_reference.oracle` called as it stands on a state at its embedded vector, the active Fock `"whole"` or `"block"` (f_tu zeroed between RAS subspaces by `block_diagonal(f, ncore, ras)`, through a wrap of the module's `fock` for the call; one subspace at limits that do not bind, so the control's two coincide). `oracle(state, active_fock, **kwargs)` takes the oracle's own keywords. `results/oracle/<case>.json`: per Fock each class's energies, kept count and least \|denominator\| at every shift, the gates, the rotations. Coupled E2 at IPEA 0, whole / block (hartree): ras121 −0.075349 / −0.081287; sa2 (the average's Fock) −0.101646 / −0.114720; cation −0.072422 / −0.077982; h2o RASCI −0.117178 / −0.117181; random −0.075417 / −0.081538; control CAS(4,4) −0.074822 both. The cut is the metric's, so the same for both Focks; against the control the restriction drops kept functions in Sij (66 of 78), Srs (456 of 528) and Sir (720 of 744) and none elsewhere. Least \|denominator\| (Si, Sr) at ras121: control 0.410, 0.446; whole 0.407, 0.445; block 0.300, 0.299 (sa2 block 0.187, 0.216): the block Fock raises E0 by 0.37 hartree and lowers the active-labelled denominators. Measured: the control against the CASPT2 oracle 0.0 for every energy, both Focks; a rotation within the subspaces moves the total at most 4e-16 (NH3) and 1.9e-12 (h2o); (1 − P_RAS) F′\|0⟩ exactly 0 on every case, E0 against Σ f′γ at most 4.3e-14; H0 asymmetry at most 2.8e-13, the class zeros and the active-sector projections exactly 0, a zero shift bitwise. Reported, not gated: a rotation across RAS1 and RAS2 (CI carried, 4.8e-2 of its weight leaves the space at NH3, 2.9e-3 at h2o) moves the whole total 2e-16 and 2e-13 and the block total −1.7e-5 and −1.05e-2; ‖(1 − P_RAS) F\|0⟩‖ with f whole 0.25 (ras121), 0.21 (sa2), 0.28 (cation), 2.2e-4 (h2o). `pytest -rs -s test_oracle.py`: 27 of 27 in 28 min on the cloud container (`OMP_NUM_THREADS=2`, beside other agents), a pass 30 to 95 s. |
| [`rdm.py`](rdm.py) | #5477 | The RDMs in the block layout and how far the extended space must reach. `rdm.Space.of(state)` is the state's space over `rasci_reference`'s `RasSpace`, E_pq on it; `space.rdms(c, f, reach)` gives dm1, dm2, dm3, dm2f, dm3f, dm4f (`docs/caspt2.md`'s layouts) of a block-order vector with every intermediate projected onto the space at limits + `reach`, `space.trans_rdms(b, c, reach, f=None)` the same between two vectors, `space.reference` the explicit products over the whole CAS sector, and `rdm.dimensions(spec, nelec)` the counts with no vector built (`results/rdm/dimensions.json`; every miss of every case at each reach in `results/rdm/reach.json`). **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=2`, beside two other agents; `pytest -rs -s experimental/ras/raspt2/test_rdm.py` 92 passed in 58 s from a warm cache, the ~40 s import included), the largest miss relative to the largest element over the SS root, the SA pair (both orders), the doublet, the RASCI root and a seeded random vector of its space, and the seeded random vector, each with the state's f_tu and a seeded order-1 f: reach 1, dm1 to dm3, dm2f, dm3f (and the transitions) 7.8e-16; against `make_dm123` 1.2e-15; reach 2, dm4f with f whole 3.1e-16; reach 1, dm4f with f′ 3.8e-16; f = 1, dm4f − N dm3 2.2e-15. **Planted**: reach 1, dm4f with the whole random f misses by 1.4e-4 (the RASCI's random vector) and 7.1e-2 (the doublet); with the states' own f_tu, 1.0e-6 (the RASCI root) and 6.6e-3 (the doublet); reach 0, dm2 misses by 2.6e-1 (the random vector) and 2.4e-3 (the RASCI's). Over [1, 2, 1] at 1/1 the +1 space is the whole CAS (36 of 36), so the ammonia singlets lose nothing at reach 1 even with f whole. **So**: +1 for dm1 to dm3, dm2f, dm3f; +2 for dm4f with f whole; +1 with f′. **The cost of the whole f to `fb-ci`**, dimension +2 / +1 at half filling (limits 1, 2, 3 holes and electrons): [2,2,2] 1.58, 1.08, 1.00; [4,4,4] 5.50, 2.71, 1.61; [6,4,6] 12.5, 6.27, 3.56; [8,4,8] 22.6, 11.7, 6.76; [10,2,10] 34.8, 18.4, 10.9 (the cases: nh3 [1,2,1] 1.00, the doublet 1.09, water [2,2,2] at 2/2 1.08). |
| [`internal.py`](internal.py) | #5478 | The internal space P_I = P_CAS − P_RAS (the CAS sector outside the RAS space) and what omitting it costs, in the oracle's own determinants. `internal.sector(state)` lays out a state once: \|0⟩, H\|0⟩ (`caspt2_reference.apply_h`), the eight classes' functions in the oracle's order, the internal determinants, and the contracted functions (1 − P_RAS) E_tu\|0⟩ and (1 − P_RAS) E_tu E_vw\|0⟩, their metric cut as the oracle cuts a class's. `internal.evaluate(state, active_fock, built=None)` takes one `oracle.oracle` pass and returns `omitted` (the eight classes' coupled total, unshifted) and per span (`uncontracted`, `contracted`) `included` (the coupled total over the eight classes plus the internal space, H0 = P F P on it, the coupling block through f_it, f_ta and f_ia kept), the internal space's uncoupled `e2_internal`, its least \|denominator\| and intruders (\|d\| < 0.05), the coupling block's largest element per class in the kept bases, and the total with that block zeroed. `results/internal/<case>.json` holds every number. Dimensions, uncontracted / contracted: 14 / 9 (the three ammonia singlets: 22 of 36 determinants in the space), 14 / 12 (the doublet), 164 / 72 (water), 0 / 0 (the control). ‖(1 − P_RAS) P_sector H\|0⟩‖: ras121 0.0336, sa2 0.0386, cation 0.0570, h2o 0.0170, random 0.0391, control 0; the contracted span holds all of it on every case, and its E2 is the uncontracted one's to 2.8e-17. **E2 omitted → included** (hartree; the difference; the least internal \|denominator\|), whole \| block: ras121 −0.075349 → −0.076142 (−7.93e-4; 0.821) \| −0.081287 → −0.082523 (−1.24e-3; 0.499); sa2 (the average's Fock) −0.101646 → −0.102649 (−1.00e-3; 0.462) \| −0.114720 → −0.116634 (−1.91e-3; 0.252); cation −0.072422 → −0.073413 (−9.91e-4; 1.414) \| −0.077982 → −0.079121 (−1.14e-3; 1.024); h2o RASCI −0.117178 → −0.117272 (−9.36e-5; 2.531) \| −0.117181 → −0.117275 (−9.36e-5; 2.531); random −0.075417 → −0.076601 (−1.18e-3; 0.818) \| −0.081538 → −0.083343 (−1.80e-3; 0.493); control −0.074822 → −0.074822 (0 exactly), both. The internal space's uncoupled E2, whole \| block: ras121 −8.63e-4 \| −1.21e-3, sa2 −1.34e-3 \| −2.35e-3, cation −1.09e-3 \| −1.25e-3, h2o −9.39e-5 both, random −1.21e-3 \| −1.75e-3: the coupling to the classes moves the included total by +2.5e-7 (h2o) to +3.4e-4 (sa2) with f whole and −5.6e-5 (random) to +4.4e-4 (sa2) with f block. No intruder on any case; the block Fock lowers the least internal denominator as it lowers the classes' (ras121 0.821 → 0.499, sa2 0.462 → 0.252). The coupling block's largest element (the kept bases): over the ammonia states Sr (by f_ta) 0.28 to 0.47 and Si (by f_it) 0.05 to 0.24, at water 7e-3 and 4e-3; Sir (by f_ia) under 2e-12 at the three RASSCFs and 2e-3 to 4e-3 at the random vector and the RASCI (f_ia ≠ 0); every other class 0 exactly. **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=2`, beside other agents): the control's internal space 0 / 0 and every number its omitted one exactly; each contracted function's projection on the RAS space and outside the CAS sector exactly 0; ‖(1 − P_RAS) P_sector H\|0⟩‖² against Σ_D ⟨0\|H\|D⟩² at most 3.0e-15 relative; the zeroed-coupling total against omitted + internal at most 4.2e-17 hartree; the extended H0's asymmetry at most 7.8e-16 of its largest element; the omitted total against the oracle's own 0.0. `pytest -rs -s test_internal.py`: 37 of 37 in 14.4 min from a warm cache (two oracle passes a case, 34 to 121 s each). |
| [`metrics.py`](metrics.py) | #5479 | The classes' metrics and right-hand sides from RDMs at a RAS reference: each class's S and b_t = ⟨Ω_t\|H\|0⟩ by `qd_nevpt2_reference`'s `pc_metrics`, `pc_tuples` and `pc_y` (imported, not rewritten) over `rdm.py`'s dm1 to dm3 (block order, reach 1, docs/caspt2.md's generator-product layout as those functions read it), the integral blocks from the state's h and B, and PC's per-tuple S and b mapped once into the oracle's raw labels (`raw_metric`, `raw_rhs`: direct block c S, c = 2 for Sijr and Srsi, exchange −S or S P; Sr's and Si's (t, u, v) PC's (u, t, v); Srs's and Sij's b at the swapped like pair), set beside `caspt2_reference.oracle`'s `s_raw` and `v_raw` at the embedded vector. `results/metrics/<case>.json`: per root and class the largest miss of S and b relative to the oracle's largest element, both kept counts, the planted negatives, and for the SA pair the transition b both orders. **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=2`, beside other agents; `pytest -rs -s experimental/ras/raspt2/test_metrics.py` 24 passed, 0 skipped, in 7.0 min, six oracle passes of 56 to 103 s each): the largest relative miss of S over all eight classes, ras121 7.7e-16, cation doublet 1.4e-15, h2o RASCI 8.9e-16, random 5.7e-16, sa2 (both roots) 1.3e-15; of b 6.9e-15, 1.2e-14, 1.2e-14, 1.3e-14, 1.9e-14; every kept count equal to the oracle's (ras121, random and sa2: Sijrs 300, Sijr 288, Srsi 768, Srs 456, Sij 66, Sir 720, Sr 160, Si 60; cation 300, 288, 768, 228, 72, 648, 128, 96; h2o 55, 120, 300, 465, 78, 700, 875, 350); the transition b ⟨Ω_t(I)\|H\|J⟩ against the oracle's Φᵀ H\|J⟩ on the SA pair 6.6e-15 (0←1) and 3.9e-15 (1←0), Sijrs's (zero by ⟨I\|J⟩ = 0, the oracle's 3e-17) relative to the pair's largest. **Planted**: Sr's S without the (t, u) relabel misses by 0.51 to 1.0; the RDMs at reach 0 (the space itself) miss S by 0.26 (ras121), 0.15 (cation), 2.6e-3 (h2o), 0.26 (random), 0.58 (sa2) and b by up to 1.08. **Not here, by decision**: the Fock blocks A and the couplings from RDMs; no host implementation of them exists, and one would be the tree's class formulas written twice, so the host half of the argument checks S and b only and the port tests the device A against the oracle at an embedded RAS vector. |
| [`multistate.py`](multistate.py) | #5480 | XMS, XDW and RMS (`docs/caspt2.md`, "The multistate forms") over the two-root average `nh3_str2_631g_ras121_sa2`: `multistate(state, active_fock, forms=None, cis=None, weights=None, d=None)` is `caspt2_reference.multistate` called as it stands on the embedded roots inside `oracle.py`'s Fock hook, so the one choice, `"whole"` or `"block"`, is the average's Fock (F_IJ, U, every XMS H0 and E0) and each rotated state's own (XDW, RMS); `["forms"]["xms"]["shifts"]["none"]["energies"]` are H_eff's eigenvalues. Each rotated state has its own eight classes, the internal space omitted. `two_singlets(control)` is the control's two lowest CAS(4,4) singlets at its orbitals, equal weights. `results/multistate/{xms,xdw,rms}.json`: per Fock U, F_IJ and its eigenvalues, ⟨Ĩ\|H\|Ĩ⟩, ω, E0, the reference block, per shift each rotated state's entries, the couplings, H_eff, its eigenvalues and vectors (XDW at ζ = 50); `checks.json` every check's number. H_eff eigenvalues at no shift, whole / block (hartree; the SA roots −56.001358, −55.860903): XMS −56.102908, −55.975765 / −56.114152, −55.983943; XDW50 −56.102026, −55.974645 / −56.114098, −55.983688; RMS −56.100178, −55.972639 / −56.112532, −55.979959. The block Fock turns the roots far more: U's off-diagonal 0.326 whole, 0.795 block (XDW50's ω off-diagonal 0.352 and 0.483). **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=2`, beside two other agents), whole / block: every rotated state's weight outside the RAS space exactly 0 / 0; the reference block against Uᵀ diag(E) U 3.6e-14 / 8.5e-14; XMS E0 against F's eigenvalues 2.1e-14 / 7.1e-15; XMS under a seeded rotation of the input roots (seed 4703, the Fock held) 2.8e-14 / 6.2e-10 (bar 1e-8; the block's smaller denominators amplify the rotated states' rounding); XDW at ζ = 0 against XMS 1.4e-14 / 4.0e-13; RMS's ω XDW's past 800 / gap² exactly; one root (`nh3_str2_631g_ras121`) through the multistate path against `oracle.py`'s total 0.0 / 0.0 at every shift; the control against `caspt2_reference.multistate` 0.0 / 0.0 over every number of every form; the oracle's gates over the forms' 16 passes: H0 asymmetry at most 1.1e-13, E0 in determinants 2.8e-14, the reference energy 5.0e-14, the coupled residual 2.5e-15, the class zeros and the CAS projection exactly 0, a zero shift bitwise. `pytest -rs -s test_multistate.py`: 18 of 18 in 37.6 min (42 passes, about 52 s each). |
| [`open_shell.py`](open_shell.py) | #5481 | RASPT2 of the cation's doublet `nh3_cation_631g_ras112` ([1, 1, 2] at 1/1, N_α = 2, N_β = 1, M_S = S) by `oracle.py`'s pass, both Focks. `open_shell.pt2(state, active_fock)` is one pass on any state dict: E_ref, E0, per shift (`none`, `real`, `imaginary`, `ipea`) E2 and E_ref + E2, the gate numbers; `open_shell.control(state)` the same orbitals at limits that do not bind (the CAS(3,4) doublet, by `states.reference` from `rasscf_reference.Case`'s unrestricted solver at `state["mo"]`); `layout(state)` the string classes and blocks, `embedding(state)` the map's checks. `results/open_shell/nh3_cation_631g_ras112.json`. **The layout**: α 4 classes (6 strings), β 3 (4 strings), 6 blocks, 10 of 24 determinants (the control 24 of 24). **Measured** (E2, hartree; E_ref −55.829591388729): whole none −0.072422133568, real −0.067820935637, imaginary −0.072060007357, IPEA −0.070876651530 (E0 −39.508896); block none −0.077981503921, real −0.072289782125, imaginary −0.077370108512, IPEA −0.075706600148 (E0 −39.052193); the control (E_ref −55.830930307032, PySCF's DF-CASCI to 0.0) none −0.072106012939, IPEA −0.070528229499, both Focks. ⟨S²⟩ of the embedded doublet 0.75 + 2e-16 (the control's + 3e-16), zero weight outside the space, the maps exact; H0 asymmetry 5.7e-14, E0 against Σ fγ at most 1.4e-14, the class zeros and the active-sector projection exactly 0, a zero shift bitwise, the reference energy against PySCF's at most 2.1e-14; a seeded rotation within RAS3 (the only subspace of two) moves the IPEA-0 total −1.6e-13 (whole) and −3.6e-14 (block); the control against `caspt2_reference.oracle` on that vector 0.0 for every energy, both Focks. Reported, not gated: the same rotation moves the IPEA total 7.7e-8 (whole) and −1.6e-5 (block), IPEA's weights being γ_tt's. `pytest -rs -s test_open_shell.py`: 12 of 12 in 7 min 41 s on the cloud container (`OMP_NUM_THREADS=2`, beside other agents, a cold cache's build of the cation included), a pass 41 to 57 s. |
| [`outside/`](outside/), [`outside.py`](outside.py) | #5475, #5482 | `outside/` (#5475): OpenMolcas v26.10's RASPT2 numbers over the same references, conventional integrals, with provenance and what its source says ([`outside/README.md`](outside/README.md)). `outside.py` (#5482): which variant OpenMolcas computes, by number, at **exact integrals on both sides**: B is the eigen-factor of 6-31G's conventional AO ERI (`exact_factor`, 117 of 120 pair eigenvalues kept above 1e-12 of the largest; ‖B Bᵀ − (μν\|λσ)‖ 1.2e-15 of its largest element), handed to PySCF as a DF `_cderi`, and `Exact` is `rasscf_reference.Case` over it; the references are its `route` under its `guard` (cached as `cache/outside_<ref>.npz`). Each is OpenMolcas's: the roots within 7.2e-10 (ras121), 3.9e-9 (sa2, both), 2.2e-9 (cation), 2.7e-9 (the CASSCF(4,4) control) of its RASSCF energies, the subspaces as `energies.json` records them, their occupations within 4.9e-5 of the printed 4 decimals. `run()` writes `results/outside/table.json` (every pass, the table, the verdict). **E2 miss against OpenMolcas** (hartree; whole/omitted, whole/included, block/omitted, block/included; "–" not evaluated: `internal.py` is unshifted, IPEA 0, one root): control (both its inputs) −3.9e-10 in all four (the Focks coincide); ras121 +5.94e-3, +5.14e-3, **−2.9e-9**, −1.24e-3; real shift 0.2 +4.65e-3, –, **−2.5e-9** (variational −2.9e-9), –; imaginary 0.2 +5.56e-3, –, **−2.8e-9** (variational −2.8e-9), –; frozen core +5.93e-3, +5.14e-3, **−2.9e-9**, −1.24e-3; the doublet +5.56e-3, +4.57e-3, **+3.9e-10**, −1.14e-3; XMS H_eff eigenvalues +9.5e-3 / +1.26e-2, –, **−3.0e-10 / −8.0e-9**, –. **So OpenMolcas computes block/omitted**: f_tu zeroed between RAS subspaces, no internal space, largest miss 8.0e-9 over every IPEA-0 case. **For XMS, F_IJ is the whole Fock's**: OpenMolcas builds ⟨I\|F\|J⟩ (`caspt2/grpini.F90`, `FOPAB` on `FIFA`) before `ORBCTL` zeroes the blocks, so its rotation is the whole Fock's and each rotated state's H0 the block one; our F_IJ whole matches its `f_model_space` to 1.2e-7 and U to 1.9e-8, and with F_IJ block (H0's own, as `multistate.py` ties them) the eigenvalues miss by −1.7e-3 and +4.4e-3. The table's XMS row takes F_IJ whole in every variant. **Not gated, IPEA 0.25**: block/omitted misses by +2.29e-4 in the reference's orbitals (docs/caspt2.md's convention) and +1.79e-4 in the subspace-wise quasi-canonical ones (#5475's (a) and (c): f diagonalized within each subspace first); whole/omitted +5.00e-3. Neither (a) nor (c) closes it; (b), RDMs over the RAS graph, is not it either on these cases, since the IPEA-0 energies match to 8e-9 (a reach-0 projection misses S by 0.26 at ras121, #5479). So the IPEA term itself differs at a RAS reference, unexplained here. **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=4`, nearly alone on the box): `outside.py` 15 min for the passes (a single-root pass with its internal space 31 to 85 s, XMS 134 to 140 s a Fock) and the references 79 s from cold, then the F_IJ-whole XMS 2.5 min (`--reuse`); `pytest -rs -s test_outside.py` 16 of 16 in 46 s, reading the table and recomputing the factor and the references' checks. From an empty `cache/` (2026-12-24, the workstation, `OMP_NUM_THREADS=4`) 16 of 16 in 66 s, the table untouched: the cache is gitignored, so the references are rebuilt, and `test_cache_is_this_tree` holds their energies to the table's within `REBUILT` (1.1e-12 hartree: two minima under `rasscf.guard`'s bars agree to MINIMUM_GRAD² / LEAST_EIGENVALUE = 1e-13, plus 1e-12 for the BLAS's rounding at \|E\| ≈ 56 Eh; `test_outside.py` derives it), not exactly; rebuilt here they miss by at most 7.8e-14 (#5917). |
| [`verdict.py`](verdict.py), [`goldens.py`](goldens.py), [`note/design.md`](note/design.md) | #5483 | The milestone's answer. `verdict.py` prints "The verdict"'s table below from the modules' `results/` files, each number with its file and key, none typed. `goldens.py` writes `results/goldens/`, the port's goldens at the verdict's H0 (f_tu zeroed between RAS subspaces, the internal space omitted): the six oracle cases and XMS over the average (F_IJ over the whole Fock, H0 over the block one), each a directory in `mcscf/gpu/tests/data/caspt2/`'s array layout (`mcscf/gpu/tests/data/README.md`, "`caspt2/`", "Files") with `ci_ras`, the root in block order, beside `ci`, and `goldens.json` the manifest; each case's total is `results/oracle/`'s `fock.block` one to the bit, asserted. It is one serial script (`OMP_NUM_THREADS=1`, which it requires: at two threads the coupled solve's reductions reorder and the average's total moves by 5.6e-17). `note/design.md` is the text the design pages would take, quoted section by section; `note/raspt2.md` has the answers. **Measured** (2026-12-23, the cloud container, `OMP_NUM_THREADS=1`, one run at a time): `goldens.py` 575 s (a pass 41 to 110 s, XMS 118 s, the ~40 s import), 6.1 MB; rerun into another directory with `--compare results/goldens` 524 s, every array and manifest number 0.0 off (bar 1e-12); every case's total, at every shift, 0.0 off `results/oracle/`'s (at two threads the average's moved 5.6e-17, so the script is serial). The gates of each pass: H0 asymmetry at most 1.7e-13, E0 in determinants 4.3e-14, the reference energy 6.4e-14, the coupled residual 2.3e-15, the class zeros and the CAS projection exactly 0, a zero shift bitwise. `verdict.py` 0.1 s. |

## The verdict

The answer to `note/raspt2.md`'s four questions, from the results of
#5476 to #5482. Every number here is a row of the table below, which
`verdict.py` prints from the `results/` files and keys its last column
names (`PYTHONPATH=experimental/ras uv run --frozen python -m
raspt2.verdict`); the
rows are cited by their first column. The text the design pages would
take is [`note/design.md`](note/design.md).

**1. Which H0: f_tu zeroed between the RAS subspaces, the internal space
omitted (block/omitted), as OpenMolcas computes it.** Against
OpenMolcas at exact integrals on both sides, block/omitted misses by at
most 7.99e-9 hartree over every IPEA-0 case, the real and imaginary
shifts, the frozen core, the doublet and XMS among them; whole/omitted
by up to 1.26e-2, and either variant with the internal space included by
1.24e-3 and 5.14e-3 (rows "1 H0"). No number argues against it: F̂′|0⟩
stays in the RAS space (‖(1 − P_RAS) F|0⟩‖ 0 with f block, 0.21 to 0.28
with f whole on the three RASSCF roots), the energy is invariant to a
rotation within the subspaces (4.3e-16 at ras121, 1.36e-12 at water)
and not across them (−1.75e-5, −1.05e-2), which change the space itself,
and it keeps dm4f at the extended space's +1 (question 2). **XMS's
ordering**: F_IJ, and so U, is the **whole** Fock's and every rotated
state's H0 the block one, OpenMolcas's order; U then matches OpenMolcas's
to 1.87e-8 and the eigenvalues to 3.0e-10 and 7.99e-9, where F_IJ over
the block Fock moves U by 0.469 and the eigenvalues by −1.73e-3 and
+4.43e-3 (XMS rows of "1 H0").

**2. The extended space's reach under that H0: +1 for everything
`[caspt2]` reads.** dm3 at +1 misses by at most 2.19e-16 relative and
dm4f with f block by at most 2.4e-16 over the five RAS cases, their
random vectors 1.55e-16 (rows "2 reach"). The planted ones: dm2 at +0
misses by up to 0.46 (the average), and dm4f with f whole at +1 by
7.07e-2 (the doublet's random vector), 6.6e-3 (the doublet) and 2.04e-4
(water's random vector), so f whole needs +2; over [1, 2, 1] at 1/1 the
+1 space is already the whole CAS, so the ammonia singlets cannot show
it. +2 would have cost the dimension ladder's ratio +2 / +1, from 1 (a
[2, 2, 2] space at 3/3) to 34.8 ([10, 2, 10] at 1/1). The block H0 avoids
it, so `docs/rasscf.md`'s extended space is unchanged.

**3. What the omitted internal space is worth: −9.36e-5 to −1.91e-3
hartree under the block H0** (rows "3 internal": water's RASCI
−9.36e-5, the doublet −1.14e-3, ras121 −1.24e-3, the random vector
−1.81e-3, the average −1.91e-3; with f whole −9.36e-5 to −1.18e-3). Its
least denominator is 0.252 (the average) to 2.53 (water), no intruder
under 0.05 on any case. It is omitted, as OpenMolcas omits it, and
reported.

**The cut and the denominators against the CAS** (rows "cut"): the cut
is the metric's, so the same under both Focks; against the CAS(4,4)
control the restriction keeps 66 of 78 Sij, 456 of 528 Srs and 720 of
744 Sir functions, every other class unchanged. The block Fock lowers
the active-labelled denominators: the least |D| of Si and Sr, 0.410 and
0.446 at the control and 0.407 and 0.445 at ras121 with f whole, are
0.300 and 0.299 with f block, 0.187 and 0.215 at the average. E2 at
ras121 is −0.0812869 block against −0.0753492 whole; the control's two
coincide (−0.0748218).

**4. IPEA: the docs' convention stands, OpenMolcas's RAS IPEA differs,
open.** At ε = 0.25 block/omitted misses OpenMolcas by 2.29e-4 in the
reference's orbitals and 1.79e-4 in the subspace-wise quasi-canonical
ones (whole/omitted by 5.0e-3), where IPEA 0 agrees to 8e-9 (rows
"4 IPEA"); the IPEA energy moves under a rotation within the subspaces
(−5.49e-5 at ras121, 1.09e-3 at water), as at a CAS. Unexplained: a RAS
IPEA run is held to the oracle alone, and no outside bar is set for it.

**What the host could not check** (rows "host"): S and b from RDMs at
+1 match the oracle to at most 1.42e-15 and 1.9e-14 relative on every
case (#5479). The classes' A and the couplings from RDMs have no host
implementation; the port's device A and σ are checked against the
goldens' determinant blocks (`h0_<class>`, `sigma_<P>_<Q>` in
`mcscf/gpu/tests/data/caspt2/raspt2/`), their only check.

**The goldens moved into the tree** (#5698): their arrays are
`mcscf/gpu/tests/data/caspt2/raspt2/` and their generator
`tools/emit/raspt2_reference.py`, which adds XDW and RMS to the
multistate case (`nh3_str2_631g_ras121_sa2_multistate`); the data
README's "`caspt2/`", "The RAS cases", is their record. `results/goldens/`
keeps `goldens.json`, the manifest the rows below read, and `goldens.py`
stays for `experimental/ras/hexs/goldens.py`, which imports its helpers;
its own `results/goldens/` arrays are gone.

**The goldens** (rows "goldens"): `goldens.py` at the block H0, each case's
coupled total equal to `results/oracle/`'s `fock.block` one exactly (0 on
all six cases, and at every shift in the manifest's `oracle_total_miss`),
E2 −0.0812869 (ras121) to −0.117181 (water); XMS over the average,
F_IJ whole and H0 block, gives H_eff eigenvalues −56.11241801 and
−55.98837728.

| Q | What | Value | Read from |
|---|---|---:|---|
| 1 H0 | largest E2 miss against OpenMolcas, block/omitted | +7.99e-09 | `outside/table.json:verdict.block/omitted.largest_miss` |
| 1 H0 | largest E2 miss against OpenMolcas, whole/omitted | 0.0126075 | `outside/table.json:verdict.whole/omitted.largest_miss` |
| 1 H0 | largest E2 miss against OpenMolcas, block/included | +0.00124 | `outside/table.json:verdict.block/included.largest_miss` |
| 1 H0 | largest E2 miss against OpenMolcas, whole/included | +0.00514 | `outside/table.json:verdict.whole/included.largest_miss` |
| 1 H0 | nh3_str2_ras121_ipea0, block/omitted: E2 − OpenMolcas | -2.9e-09 | `outside/table.json:cases.nh3_str2_ras121_ipea0.variants.block/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0, whole/omitted: E2 − OpenMolcas | +0.00594 | `outside/table.json:cases.nh3_str2_ras121_ipea0.variants.whole/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_shift, block/omitted: E2 − OpenMolcas | -2.52e-09 | `outside/table.json:cases.nh3_str2_ras121_ipea0_shift.variants.block/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_shift, whole/omitted: E2 − OpenMolcas | +0.00465 | `outside/table.json:cases.nh3_str2_ras121_ipea0_shift.variants.whole/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_imag, block/omitted: E2 − OpenMolcas | -2.83e-09 | `outside/table.json:cases.nh3_str2_ras121_ipea0_imag.variants.block/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_imag, whole/omitted: E2 − OpenMolcas | +0.00556 | `outside/table.json:cases.nh3_str2_ras121_ipea0_imag.variants.whole/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_fc, block/omitted: E2 − OpenMolcas | -2.91e-09 | `outside/table.json:cases.nh3_str2_ras121_ipea0_fc.variants.block/omitted.0.miss` |
| 1 H0 | nh3_str2_ras121_ipea0_fc, whole/omitted: E2 − OpenMolcas | +0.00593 | `outside/table.json:cases.nh3_str2_ras121_ipea0_fc.variants.whole/omitted.0.miss` |
| 1 H0 | nh3_cation_ras112_ipea0, block/omitted: E2 − OpenMolcas | +3.86e-10 | `outside/table.json:cases.nh3_cation_ras112_ipea0.variants.block/omitted.0.miss` |
| 1 H0 | nh3_cation_ras112_ipea0, whole/omitted: E2 − OpenMolcas | +0.00556 | `outside/table.json:cases.nh3_cation_ras112_ipea0.variants.whole/omitted.0.miss` |
| 1 H0 | XMS root 0, H0 block, F_IJ whole: − OpenMolcas | -3.03e-10 | `outside/table.json:cases.nh3_str2_ras121_sa2_xms_ipea0.variants.block/omitted.0.miss` |
| 1 H0 | XMS root 0, H0 block, F_IJ block: − OpenMolcas | -0.00173 | `outside/table.json:cases.nh3_str2_ras121_sa2_xms_ipea0.variants.block/omitted.0.own_rotation_miss` |
| 1 H0 | XMS root 1, H0 block, F_IJ whole: − OpenMolcas | -7.99e-09 | `outside/table.json:cases.nh3_str2_ras121_sa2_xms_ipea0.variants.block/omitted.1.miss` |
| 1 H0 | XMS root 1, H0 block, F_IJ block: − OpenMolcas | +0.00443 | `outside/table.json:cases.nh3_str2_ras121_sa2_xms_ipea0.variants.block/omitted.1.own_rotation_miss` |
| 1 H0 | XMS U, F_IJ whole, against OpenMolcas's | +1.87e-08 | `outside/table.json:xms_matrices.block, F_IJ whole.rotation_miss` |
| 1 H0 | XMS U, F_IJ block, against OpenMolcas's | 0.46873 | `outside/table.json:xms_matrices.block.rotation_miss` |
| 1 H0 | control, every variant: − OpenMolcas | +3.93e-10 | `outside/table.json:control_miss.block/omitted` |
| 1 H0 | nh3_str2_631g_ras121: ‖(1 − P_RAS) F\|0⟩‖, f whole | 0.251636 | `oracle/nh3_str2_631g_ras121.json:fock.whole.fock_outside_norm` |
| 1 H0 | nh3_str2_631g_ras121: ‖(1 − P_RAS) F\|0⟩‖, f block | 0 | `oracle/nh3_str2_631g_ras121.json:fock.block.fock_outside_norm` |
| 1 H0 | nh3_str2_631g_ras121_sa2: ‖(1 − P_RAS) F\|0⟩‖, f whole | 0.207413 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.whole.fock_outside_norm` |
| 1 H0 | nh3_str2_631g_ras121_sa2: ‖(1 − P_RAS) F\|0⟩‖, f block | 0 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.block.fock_outside_norm` |
| 1 H0 | nh3_cation_631g_ras112: ‖(1 − P_RAS) F\|0⟩‖, f whole | 0.284732 | `oracle/nh3_cation_631g_ras112.json:fock.whole.fock_outside_norm` |
| 1 H0 | nh3_cation_631g_ras112: ‖(1 − P_RAS) F\|0⟩‖, f block | 0 | `oracle/nh3_cation_631g_ras112.json:fock.block.fock_outside_norm` |
| 1 H0 | nh3_str2_631g_ras121, block: E2 moved by a rotation within the subspaces | +4.3e-16 | `oracle/nh3_str2_631g_ras121.json:fock.block.rotations.within.change` |
| 1 H0 | nh3_str2_631g_ras121, block: E2 moved by a rotation across RAS1–RAS2 (CI carried) | -1.75e-05 | `oracle/nh3_str2_631g_ras121.json:fock.block.rotations.across.change` |
| 1 H0 | h2o_631g_ras222, block: E2 moved by a rotation within the subspaces | +1.36e-12 | `oracle/h2o_631g_ras222.json:fock.block.rotations.within.change` |
| 1 H0 | h2o_631g_ras222, block: E2 moved by a rotation across RAS1–RAS2 (CI carried) | -0.0105148 | `oracle/h2o_631g_ras222.json:fock.block.rotations.across.change` |
| 2 reach | nh3_str2_631g_ras121: dm3 at +1, largest relative miss | +1.29e-16 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach1_state_block.dm3` |
| 2 reach | nh3_str2_631g_ras121: dm4f (f block) at +1 | +5.27e-17 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach1_state_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121: dm4f (f block) at +1, random vector | +1.55e-16 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach1_random_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121: planted, dm4f (f whole) at +1, random vector | +1.61e-16 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach1_random.dm4f` |
| 2 reach | nh3_str2_631g_ras121: planted, dm4f (f whole) at +1, the state | +1.61e-16 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach1_state.dm4f` |
| 2 reach | nh3_str2_631g_ras121: planted, dm2 at +0 | 0.258546 | `rdm/reach.json:nh3_str2_631g_ras121.00.reach0_state.dm2` |
| 2 reach | nh3_str2_631g_ras121_sa2: dm3 at +1, largest relative miss | +2.19e-16 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach1_state_block.dm3` |
| 2 reach | nh3_str2_631g_ras121_sa2: dm4f (f block) at +1 | +2.4e-16 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach1_state_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121_sa2: dm4f (f block) at +1, random vector | +1.29e-16 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach1_random_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121_sa2: planted, dm4f (f whole) at +1, random vector | +1.03e-16 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach1_random.dm4f` |
| 2 reach | nh3_str2_631g_ras121_sa2: planted, dm4f (f whole) at +1, the state | +8.56e-17 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach1_state.dm4f` |
| 2 reach | nh3_str2_631g_ras121_sa2: planted, dm2 at +0 | 0.458185 | `rdm/reach.json:nh3_str2_631g_ras121_sa2.00.reach0_state.dm2` |
| 2 reach | nh3_cation_631g_ras112: dm3 at +1, largest relative miss | +7.06e-17 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach1_state_block.dm3` |
| 2 reach | nh3_cation_631g_ras112: dm4f (f block) at +1 | +6.12e-17 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach1_state_block.dm4f` |
| 2 reach | nh3_cation_631g_ras112: dm4f (f block) at +1, random vector | +7.93e-17 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach1_random_block.dm4f` |
| 2 reach | nh3_cation_631g_ras112: planted, dm4f (f whole) at +1, random vector | 0.0706566 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach1_random.dm4f` |
| 2 reach | nh3_cation_631g_ras112: planted, dm4f (f whole) at +1, the state | +0.00663 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach1_state.dm4f` |
| 2 reach | nh3_cation_631g_ras112: planted, dm2 at +0 | 0.126253 | `rdm/reach.json:nh3_cation_631g_ras112.00.reach0_state.dm2` |
| 2 reach | h2o_631g_ras222: dm3 at +1, largest relative miss | +1.67e-16 | `rdm/reach.json:h2o_631g_ras222.00.reach1_state_block.dm3` |
| 2 reach | h2o_631g_ras222: dm4f (f block) at +1 | +1.25e-16 | `rdm/reach.json:h2o_631g_ras222.00.reach1_state_block.dm4f` |
| 2 reach | h2o_631g_ras222: dm4f (f block) at +1, random vector | +1.53e-16 | `rdm/reach.json:h2o_631g_ras222.00.reach1_random_block.dm4f` |
| 2 reach | h2o_631g_ras222: planted, dm4f (f whole) at +1, random vector | +0.000204 | `rdm/reach.json:h2o_631g_ras222.00.reach1_random.dm4f` |
| 2 reach | h2o_631g_ras222: planted, dm4f (f whole) at +1, the state | +1.03e-06 | `rdm/reach.json:h2o_631g_ras222.00.reach1_state.dm4f` |
| 2 reach | h2o_631g_ras222: planted, dm2 at +0 | +0.0026 | `rdm/reach.json:h2o_631g_ras222.00.reach0_state.dm2` |
| 2 reach | nh3_str2_631g_ras121_random: dm3 at +1, largest relative miss | +1.31e-16 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach1_state_block.dm3` |
| 2 reach | nh3_str2_631g_ras121_random: dm4f (f block) at +1 | +1.07e-16 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach1_state_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121_random: dm4f (f block) at +1, random vector | +7.74e-17 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach1_random_block.dm4f` |
| 2 reach | nh3_str2_631g_ras121_random: planted, dm4f (f whole) at +1, random vector | +8.21e-17 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach1_random.dm4f` |
| 2 reach | nh3_str2_631g_ras121_random: planted, dm4f (f whole) at +1, the state | +8.17e-17 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach1_state.dm4f` |
| 2 reach | nh3_str2_631g_ras121_random: planted, dm2 at +0 | 0.261605 | `rdm/reach.json:nh3_str2_631g_ras121_random.00.reach0_state.dm2` |
| 2 reach | dimension +2 / +1, [2,2,2] at 1/1: avoided | 1.57627 | `rdm/dimensions.json:ladder.0.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [2,2,2] at 2/2: avoided | 1.07527 | `rdm/dimensions.json:ladder.1.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [2,2,2] at 3/3: avoided | 1 | `rdm/dimensions.json:ladder.2.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [4,4,4] at 1/1: avoided | 5.49791 | `rdm/dimensions.json:ladder.3.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [4,4,4] at 2/2: avoided | 2.71046 | `rdm/dimensions.json:ladder.4.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [4,4,4] at 3/3: avoided | 1.60831 | `rdm/dimensions.json:ladder.5.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [6,4,6] at 1/1: avoided | 12.50501672 | `rdm/dimensions.json:ladder.6.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [6,4,6] at 2/2: avoided | 6.26906 | `rdm/dimensions.json:ladder.7.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [6,4,6] at 3/3: avoided | 3.56202 | `rdm/dimensions.json:ladder.8.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [8,4,8] at 1/1: avoided | 22.641485 | `rdm/dimensions.json:ladder.9.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [8,4,8] at 2/2: avoided | 11.66607047 | `rdm/dimensions.json:ladder.10.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [8,4,8] at 3/3: avoided | 6.75853 | `rdm/dimensions.json:ladder.11.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [10,2,10] at 1/1: avoided | 34.7536172 | `rdm/dimensions.json:ladder.12.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [10,2,10] at 2/2: avoided | 18.37590551 | `rdm/dimensions.json:ladder.13.plus2_over_plus1` |
| 2 reach | dimension +2 / +1, [10,2,10] at 3/3: avoided | 10.8719819 | `rdm/dimensions.json:ladder.14.plus2_over_plus1` |
| 3 internal | nh3_str2_631g_ras121: E2 included − omitted, f block | -0.00124 | `internal/nh3_str2_631g_ras121.json:fock.block.spans.contracted.difference` |
| 3 internal | nh3_str2_631g_ras121: least internal \|D\|, f block | 0.498897 | `internal/nh3_str2_631g_ras121.json:fock.block.spans.contracted.least_denominator` |
| 3 internal | nh3_str2_631g_ras121: intruders (\|D\| < 0.05) | 0 | `internal/nh3_str2_631g_ras121.json:fock.block.spans.contracted.intruders` |
| 3 internal | nh3_str2_631g_ras121: E2 included − omitted, f whole | -0.000793 | `internal/nh3_str2_631g_ras121.json:fock.whole.spans.contracted.difference` |
| 3 internal | nh3_str2_631g_ras121_sa2: E2 included − omitted, f block | -0.00191 | `internal/nh3_str2_631g_ras121_sa2.json:fock.block.spans.contracted.difference` |
| 3 internal | nh3_str2_631g_ras121_sa2: least internal \|D\|, f block | 0.251713 | `internal/nh3_str2_631g_ras121_sa2.json:fock.block.spans.contracted.least_denominator` |
| 3 internal | nh3_str2_631g_ras121_sa2: intruders (\|D\| < 0.05) | 0 | `internal/nh3_str2_631g_ras121_sa2.json:fock.block.spans.contracted.intruders` |
| 3 internal | nh3_str2_631g_ras121_sa2: E2 included − omitted, f whole | -0.001 | `internal/nh3_str2_631g_ras121_sa2.json:fock.whole.spans.contracted.difference` |
| 3 internal | nh3_cation_631g_ras112: E2 included − omitted, f block | -0.00114 | `internal/nh3_cation_631g_ras112.json:fock.block.spans.contracted.difference` |
| 3 internal | nh3_cation_631g_ras112: least internal \|D\|, f block | 1.02405 | `internal/nh3_cation_631g_ras112.json:fock.block.spans.contracted.least_denominator` |
| 3 internal | nh3_cation_631g_ras112: intruders (\|D\| < 0.05) | 0 | `internal/nh3_cation_631g_ras112.json:fock.block.spans.contracted.intruders` |
| 3 internal | nh3_cation_631g_ras112: E2 included − omitted, f whole | -0.000991 | `internal/nh3_cation_631g_ras112.json:fock.whole.spans.contracted.difference` |
| 3 internal | h2o_631g_ras222: E2 included − omitted, f block | -9.36e-05 | `internal/h2o_631g_ras222.json:fock.block.spans.contracted.difference` |
| 3 internal | h2o_631g_ras222: least internal \|D\|, f block | 2.53061 | `internal/h2o_631g_ras222.json:fock.block.spans.contracted.least_denominator` |
| 3 internal | h2o_631g_ras222: intruders (\|D\| < 0.05) | 0 | `internal/h2o_631g_ras222.json:fock.block.spans.contracted.intruders` |
| 3 internal | h2o_631g_ras222: E2 included − omitted, f whole | -9.36e-05 | `internal/h2o_631g_ras222.json:fock.whole.spans.contracted.difference` |
| 3 internal | nh3_str2_631g_ras121_random: E2 included − omitted, f block | -0.00181 | `internal/nh3_str2_631g_ras121_random.json:fock.block.spans.contracted.difference` |
| 3 internal | nh3_str2_631g_ras121_random: least internal \|D\|, f block | 0.492715 | `internal/nh3_str2_631g_ras121_random.json:fock.block.spans.contracted.least_denominator` |
| 3 internal | nh3_str2_631g_ras121_random: intruders (\|D\| < 0.05) | 0 | `internal/nh3_str2_631g_ras121_random.json:fock.block.spans.contracted.intruders` |
| 3 internal | nh3_str2_631g_ras121_random: E2 included − omitted, f whole | -0.00118 | `internal/nh3_str2_631g_ras121_random.json:fock.whole.spans.contracted.difference` |
| cut | nh3_str2_631g_ras121: E2 coupled, f block | -0.0812869 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.total` |
| cut | nh3_str2_631g_ras121: E2 coupled, f whole | -0.0753492 | `oracle/nh3_str2_631g_ras121.json:fock.whole.solutions.none.total` |
| cut | nh3_str2_631g_ras121_sa2: E2 coupled, f block | -0.11472 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.block.solutions.none.total` |
| cut | nh3_str2_631g_ras121_sa2: E2 coupled, f whole | -0.101646 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.whole.solutions.none.total` |
| cut | nh3_cation_631g_ras112: E2 coupled, f block | -0.0779815 | `oracle/nh3_cation_631g_ras112.json:fock.block.solutions.none.total` |
| cut | nh3_cation_631g_ras112: E2 coupled, f whole | -0.0724221 | `oracle/nh3_cation_631g_ras112.json:fock.whole.solutions.none.total` |
| cut | h2o_631g_ras222: E2 coupled, f block | -0.117181 | `oracle/h2o_631g_ras222.json:fock.block.solutions.none.total` |
| cut | h2o_631g_ras222: E2 coupled, f whole | -0.117178 | `oracle/h2o_631g_ras222.json:fock.whole.solutions.none.total` |
| cut | nh3_str2_631g_ras121_random: E2 coupled, f block | -0.0815376 | `oracle/nh3_str2_631g_ras121_random.json:fock.block.solutions.none.total` |
| cut | nh3_str2_631g_ras121_random: E2 coupled, f whole | -0.0754173 | `oracle/nh3_str2_631g_ras121_random.json:fock.whole.solutions.none.total` |
| cut | nh3_str2_631g_cas44: E2 coupled, f block | -0.0748218 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.total` |
| cut | nh3_str2_631g_cas44: E2 coupled, f whole | -0.0748218 | `oracle/nh3_str2_631g_cas44.json:fock.whole.solutions.none.total` |
| cut | nh3_str2_631g_ras121: kept Sij | 66 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.kept.Sij` |
| cut | nh3_str2_631g_cas44: kept Sij | 78 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.kept.Sij` |
| cut | nh3_str2_631g_ras121: kept Srs | 456 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.kept.Srs` |
| cut | nh3_str2_631g_cas44: kept Srs | 528 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.kept.Srs` |
| cut | nh3_str2_631g_ras121: kept Sir | 720 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.kept.Sir` |
| cut | nh3_str2_631g_cas44: kept Sir | 744 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.kept.Sir` |
| cut | nh3_str2_631g_cas44, f block: least \|D\| Si | 0.409677 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.least_denominator.Si` |
| cut | nh3_str2_631g_ras121, f whole: least \|D\| Si | 0.407222 | `oracle/nh3_str2_631g_ras121.json:fock.whole.solutions.none.least_denominator.Si` |
| cut | nh3_str2_631g_ras121, f block: least \|D\| Si | 0.299971 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.least_denominator.Si` |
| cut | nh3_str2_631g_ras121_sa2, f block: least \|D\| Si | 0.186775 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.block.solutions.none.least_denominator.Si` |
| cut | nh3_str2_631g_cas44, f block: least \|D\| Sr | 0.446439 | `oracle/nh3_str2_631g_cas44.json:fock.block.solutions.none.least_denominator.Sr` |
| cut | nh3_str2_631g_ras121, f whole: least \|D\| Sr | 0.444623 | `oracle/nh3_str2_631g_ras121.json:fock.whole.solutions.none.least_denominator.Sr` |
| cut | nh3_str2_631g_ras121, f block: least \|D\| Sr | 0.298866 | `oracle/nh3_str2_631g_ras121.json:fock.block.solutions.none.least_denominator.Sr` |
| cut | nh3_str2_631g_ras121_sa2, f block: least \|D\| Sr | 0.215457 | `oracle/nh3_str2_631g_ras121_sa2.json:fock.block.solutions.none.least_denominator.Sr` |
| 4 IPEA | IPEA 0.25, block/omitted − OpenMolcas, the reference's orbitals | +0.000229 | `outside/table.json:cases.nh3_str2_ras121_ipea025.variants.block/omitted.0.miss` |
| 4 IPEA | IPEA 0.25, block/omitted − OpenMolcas, quasi-canonical | +0.000179 | `outside/table.json:cases.nh3_str2_ras121_ipea025.variants.block/omitted.0.quasi_canonical_miss` |
| 4 IPEA | IPEA 0.25, whole/omitted − OpenMolcas | +0.005 | `outside/table.json:cases.nh3_str2_ras121_ipea025.variants.whole/omitted.0.miss` |
| 4 IPEA | nh3_str2_631g_ras121, block: IPEA E2 moved by a rotation within the subspaces | -5.49e-05 | `oracle/nh3_str2_631g_ras121.json:fock.block.rotations.within.ipea_change` |
| 4 IPEA | h2o_631g_ras222, block: IPEA E2 moved by a rotation within the subspaces | +0.00109 | `oracle/h2o_631g_ras222.json:fock.block.rotations.within.ipea_change` |
| host | nh3_str2_631g_ras121: S from RDMs, largest relative miss | +7.66e-16 | `metrics/nh3_str2_631g_ras121.json:largest.metric` |
| host | nh3_str2_631g_ras121: b from RDMs, largest relative miss | +6.94e-15 | `metrics/nh3_str2_631g_ras121.json:largest.rhs` |
| host | nh3_str2_631g_ras121_sa2: S from RDMs, largest relative miss | +1.33e-15 | `metrics/nh3_str2_631g_ras121_sa2.json:largest.metric` |
| host | nh3_str2_631g_ras121_sa2: b from RDMs, largest relative miss | +1.9e-14 | `metrics/nh3_str2_631g_ras121_sa2.json:largest.rhs` |
| host | nh3_cation_631g_ras112: S from RDMs, largest relative miss | +1.42e-15 | `metrics/nh3_cation_631g_ras112.json:largest.metric` |
| host | nh3_cation_631g_ras112: b from RDMs, largest relative miss | +1.18e-14 | `metrics/nh3_cation_631g_ras112.json:largest.rhs` |
| host | h2o_631g_ras222: S from RDMs, largest relative miss | +8.88e-16 | `metrics/h2o_631g_ras222.json:largest.metric` |
| host | h2o_631g_ras222: b from RDMs, largest relative miss | +1.25e-14 | `metrics/h2o_631g_ras222.json:largest.rhs` |
| host | nh3_str2_631g_ras121_random: S from RDMs, largest relative miss | +5.74e-16 | `metrics/nh3_str2_631g_ras121_random.json:largest.metric` |
| host | nh3_str2_631g_ras121_random: b from RDMs, largest relative miss | +1.34e-14 | `metrics/nh3_str2_631g_ras121_random.json:largest.rhs` |
| goldens | nh3_str2_631g_ras121: E2, f block | -0.0812869 | `goldens/goldens.json:cases.nh3_str2_631g_ras121.energies.none.total` |
| goldens | nh3_str2_631g_ras121: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.nh3_str2_631g_ras121.oracle_total_miss.none` |
| goldens | nh3_str2_631g_ras121_sa2: E2, f block | -0.11472 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_sa2.energies.none.total` |
| goldens | nh3_str2_631g_ras121_sa2: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_sa2.oracle_total_miss.none` |
| goldens | nh3_cation_631g_ras112: E2, f block | -0.0779815 | `goldens/goldens.json:cases.nh3_cation_631g_ras112.energies.none.total` |
| goldens | nh3_cation_631g_ras112: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.nh3_cation_631g_ras112.oracle_total_miss.none` |
| goldens | h2o_631g_ras222: E2, f block | -0.117181 | `goldens/goldens.json:cases.h2o_631g_ras222.energies.none.total` |
| goldens | h2o_631g_ras222: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.h2o_631g_ras222.oracle_total_miss.none` |
| goldens | nh3_str2_631g_ras121_random: E2, f block | -0.0815376 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_random.energies.none.total` |
| goldens | nh3_str2_631g_ras121_random: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_random.oracle_total_miss.none` |
| goldens | nh3_str2_631g_cas44: E2, f block | -0.0748218 | `goldens/goldens.json:cases.nh3_str2_631g_cas44.energies.none.total` |
| goldens | nh3_str2_631g_cas44: E2 − results/oracle's | 0 | `goldens/goldens.json:cases.nh3_str2_631g_cas44.oracle_total_miss.none` |
| goldens | XMS root 0: H_eff eigenvalue, H0 block, F_IJ whole | -56.11241801 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_sa2_xms.forms.xms.shifts.none.energies.0` |
| goldens | XMS root 1: H_eff eigenvalue, H0 block, F_IJ whole | -55.98837728 | `goldens/goldens.json:cases.nh3_str2_631g_ras121_sa2_xms.forms.xms.shifts.none.energies.1` |

## `states.py`

`states.load(name)` returns one state as a plain dict, building it and
every state of its group first if the cache does not have it. Run as a
script, `states.py` builds each state that is not cached yet (every state
with `--rebuild`, one with `--only <case>`) and prints each state's
energies and checks.

| Case | Kind | What |
|------|------|------|
| `nh3_str2_631g_ras121` | `rasscf` | The state-specific DF-RASSCF minimum of the stretched ammonia, 6-31G, 3 core / [1, 2, 1] / 8 virtual, one hole and one electron, by `rasscf_reference.route` and its `guard`. The uniqueness check is not run. |
| `nh3_str2_631g_ras121_sa2` | `rasscf` | The same space, the two-root average at [0.5, 0.5]. |
| `nh3_cation_631g_ras112` | `rasscf` | The cation's doublet over DF-ROHF, ammonia at no symmetry, [1, 1, 2], N_α = 2, N_β = 1. |
| `h2o_631g_ras222` | `rasci` | The DF-RASCI at the DF-RHF orbitals, water, [2, 2, 2], two holes and two electrons. It is non-stationary, so f_ia is non-zero. |
| `nh3_str2_631g_ras121_random` | `random` | `nh3_str2_631g_ras121`'s orbitals, and its root plus 0.1 times a seeded random singlet of the RAS space (seed 5474), normalised. |
| `nh3_str2_631g_cas44` | `control` | `nh3_str2_631g_ras121`'s orbitals at limits that do not bind (2 holes, 2 electrons over [1, 2, 1]): the CAS(4,4) root, the control the later issues compare against. |

Every state is built over this tree's 6-31G and cc-pVDZ-JKFIT documents
through `rasscf_reference.Case`. Each two-electron quantity is over that fit.

**The keys.** The oracle's reference dict, as
`caspt2_reference.reference` returns it, so `caspt2_reference.oracle(state)`
takes a state as it stands:

| Key | What |
|-----|------|
| `h` | h_pq, the core Hamiltonian over every MO, n_mo × n_mo |
| `b` | B[Q, p, q], the fit's MO three-index blocks over every MO, (pq\|rs) = Σ_Q B[Q,p,q] B[Q,r,s] (`nevpt2_reference.b_blocks`) |
| `mo` | the MO coefficients, PySCF's AO order, n_ao × n_mo: core, active (RAS1, RAS2, RAS3 in order), virtual |
| `ci` | the active CI vector the oracle reads, `direct_spin1`'s (n_α strings, n_β strings) array: `cis[0]` |
| `ncore`, `nact`, `nfrozen` | the core count, the active count and the frozen count (0) |
| `nelectron`, `nelecas` | the molecule's electron count and the active (N_α, N_β) |
| `e_nuc` | the nuclear repulsion |
| `fock` | the generalized Fock over the roots' weighted density, n_mo × n_mo, whose core and virtual blocks are diagonal (`caspt2_reference.canonical`) |

The core and virtual orbitals are canonical over `fock`. For the
state average that is the Fock of the weighted density, the XMS one. For
any other state it is the state's own. The active orbitals are the RASSCF's
(or the SCF's), unrotated.

The RAS spec and the CI in `[rasscf]`'s layout:

| Key | What |
|-----|------|
| `ras`, `max_holes`, `max_electrons` | the spec, `rasscf.json`'s names: `[n1, n2, n3]` and the two limits |
| `kind` | `rasscf`, `rasci`, `random` or `control` |
| `cis` | every root, `direct_spin1`'s full layout, exactly zero outside the space |
| `cis_ras` | the same roots in block order (`docs/rasscf.md`, "The space"; `rasci_reference.RasSpace`), as `rasscf_df.json` writes `ci` |
| `energies` | each root's energy, E_core and E_nuc included |
| `weights` | the state average's weights; `[1.0]` for one root |
| `shape` | (n_α strings, n_β strings) of the full layout |
| `elements` | the embed map: block position k is element `elements[k]` of the flattened full layout |
| `checks` | the build's own numbers: `gradient_norm`, `least_eigenvalue` and `newton_steps` from the route's guard (`rasscf`); `pyscf_casci`, PySCF's DF-CASCI over the same orbitals (`control`); `overlap_with_root` (`random`) |

`states.embed(state, x)` and `states.extract(state, c)` are the two maps:
block order to the full layout, and back. `states.space(state)` rebuilds the
`RasSpace`, with its string sets, its blocks and the extended space's
blocks.

`test_states.py` holds the issue's checks:

- every vector is exactly zero outside the space, and block order →
  embedded → block order is exact;
- ⟨c|H|c⟩ over the embedded vector, by `direct_spin1` from the state's own
  `h` and `b` (`caspt2_reference.pyscf_energy`), against the generator's
  root energy, within 1e-10 hartree, and each root's ⟨S²⟩;
- the RASSCF roots against `mcscf/gpu/tests/data/rasscf_df.json`'s minima
  within 1e-8 hartree, and ‖g‖ over every pair under 1e-8 (the RASCI root
  against the fixture's too);
- the control against PySCF's DF-CASCI over the same orbitals within
  1e-10.

Measured on 2026-12-23 on the cloud container (4 cores, no GPU,
`OMP_NUM_THREADS=2`), one run from a cold cache: building every state takes
80 s (the three RASSCF routes 26 s, 33 s and 20 s, each its SCF and the
route's Newton polish on the CI-relaxed Hessian; the RASCI and the control
under a second), and `pytest -rs -s experimental/ras/raspt2/test_states.py`
passes 18 of 18 in 130 s including that build and the 40 s import, or 49 s
from a warm cache. The measured misses: ⟨c|H|c⟩ against the generator's
energy at most 6.4e-14; the RASSCF roots against the fixture's at most
1.9e-13, ‖g‖ at most 3.4e-11; the RASCI root against the fixture's 8.5e-14,
|f_ia| 3.2e-3; the control against PySCF's DF-CASCI 1.4e-14; the random
vector's overlap with the root 0.9955. The cache is 1.5 MB.
