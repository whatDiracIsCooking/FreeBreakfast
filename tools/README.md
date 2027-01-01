# `tools/`

Standalone Python utilities: the basis and auxiliary-basis converters that
write `data/`, the FelizJueves kernel emitters that write the workspace's kernel
trees, and PySCF reference generators. Not tests, not a package, not on the
push gate.

Every `emit/` script writes into the workspace, and says where, or writes
nothing: the emitters whose only output was a C++ fixture nothing on main
reads are at `cpp-final:tools/emit/` (#2371), and so are the CASCI, CASSCF
and NEVPT2 references that `nevpt2_hessian/` imported
(`active_integrals`, `fci`, `casci`, `casscf`, `casscf_nac`,
`nevpt2`, `nevpt2_gradient` and `qd_nevpt2`'s `_reference.py`, #2956;
`casscf_gradient`'s came back with the crates' gradient, #3078, `casscf_nac`'s with its coupling, #3080, `casci`'s, rewritten over density fitting, with the `[casci]` step, #3064, and `nevpt2`'s and `qd_nevpt2`'s with the crates' NEVPT2, #3271 and #3272). The C++ generators that sat here (`sad`,
`mmd_records`, `qd_nevpt2_gradient`, `qd_nevpt2_hessian`,
`nevpt2_hessian/`, and `extract_integral_golden.py`, which copied
FelizJueves's libcint fixtures into `cpp-final:test/gtest/data/`) are at
`cpp-final:tools/`; `data/sad/`'s generator is now `tools/stamps`. The
C++-era generators that no longer imported on main
(`casscf_optimize`, `sa_casscf_optimize`, `constrained_optimize`, `irc`,
`df_hessian`, `dipole_derivative`, `one_electron_derivative`,
`one_electron_hessian` and `overlap_half_gradient`'s `_reference.py`, and
`ci_bench_integrals.py`) are at `cpp-final:tools/emit/` (#2461): a method's
reference generator is written against the crates when it is ported,
starting from the tag's copy. `tests/pytest/test_tools_import.py` imports
every module left here.

```
basis/bse_download.py
                  Fetch basis sets from the Basis Set Exchange as the JSON
                  fb_io::basis reads. Standard library only.
basis/cartesian_to_spherical.py
                  Relabel a BSE JSON document's gto_cartesian shells
                  gto_spherical (5D), in place, exponents and coefficients
                  untouched, so fb_io::basis reads it: how data/basis/
                  carries the Pople sets. Standard library only.
basis/add_elements.py
                  Copy elements a BSE JSON document lacks from another one,
                  in place, never overwriting: how data/basis/'s cc-pCVDZ
                  and cc-pCVTZ, which BSE starts at Li, take H and He from
                  cc-pVDZ and cc-pVTZ. Standard library only.
minao_from_pyscf.py
                  Write data/basis/minao.json: the MINAO free-atom minimal
                  basis (the IAOs' B2), converted from PySCF's
                  pyscf/gto/basis/minao.py, since the Basis Set Exchange
                  does not serve it. Needs PySCF.
jkfit_from_pyscf.py
                  Write data/aux_basis/cc-pV{D,T}Z-JKFIT.json and
                  def2-universal-JKFIT.json: Weigend's JK fitting sets,
                  converted from PySCF's pyscf/gto/basis/*-jkfit.dat, since
                  the Basis Set Exchange has no cc-pVDZ-JKFIT and PySCF is
                  the oracle. Needs PySCF.
atomic_cd/        The PySCF side of the acCD sets' checks: a BSE document's
                  shells as PySCF's (eri_quartet.basis_from_bse) and how
                  well an aux set fits (df_check). The generator is Rust
                  now, tools/stamps' fbf-accd; the Python one
                  was retired (#2141). atomic_cd/README.md has the measured
                  accuracy and the references.
emit/one_electron_kernels.py, emit/coulomb_kernels.py, emit/exchange_kernels.py
                  Regenerate what integrals/kernels/ carries of each
                  (the Boys routine, the dressed record bound) from the
                  FelizJueves submodule; with --out-root DIR, the whole
                  family laid out as cpp-final:src/integrals/. Each
                  docstring says which. Standard library only.
emit/packed_three_center_kernels.py
                  Regenerate the workspace's packed three-center kernels, ssperi3,
                  under integrals/kernels/. Standard library only.
emit/conventional_kernels.py
                  Regenerate the workspace's conventional-ERI kernels, seri
                  and its scatter passes' sxeri through g, under
                  integrals/kernels/. Standard library only.
emit/df_kernels.py and the *_gradient_kernels.py, *_hessian_kernels.py
                  Regenerate families the workspace does not carry, laid out as
                  cpp-final:src/integrals/ under the required --out-root.
                  Standard library only.
scf_hard_cases.py
                  Run the release fbf binary over the SCF's paths
                  (cdiis, ediis+cdiis, gdm, diis+gdm, trah, diis+trah,
                  cdiis with follow_instability) and the hard cases
                  (tests/data/'s water, benzene, gly10, stretched F2, N2
                  and C2, ethylene at its MECI), from generated configs
                  under the required --out DIR, and print the table
                  docs/measured/scf.md carries; --sweep runs
                  ediis+cdiis at threshold pairs instead. Needs a card.
                  Standard library only.
emit/one_center_reference.py
                  Write stamps/tests/data/one_center_integrals.json: PySCF's
                  int2e, int3c2e and int2c2e over one center (C cc-pVTZ, Fe
                  cc-pVDZ, an even-tempered aux set through l = 10), sampled
                  per shell block, the reference fb_stamps' one_center is
                  tested against. Needs PySCF.
emit/fci_reference.py
                  Write ci/gpu/tests/data/cistring.json: PySCF's
                  cistring.make_strings and gen_linkstr_index over seven
                  small shapes of one spin, the reference fb-ci's strings
                  are tested against; and trans_rdm.json: PySCF's
                  trans_rdm1 and symmetrized trans_rdm12 over the pairs of
                  direct_spin1.json's stored CI vectors, fb-ci's
                  transition RDMs' reference. Needs PySCF.
emit/casci_reference.py
                  Write mcscf/gpu/tests/data/casci.json: PySCF's
                  density-fitted CASCI over its own DF-RHF or DF-ROHF in
                  this tree's basis and aux files, examples/' water and
                  water cation, each case's lowest roots of spin S by a
                  dense diagonalization, their <S^2> and natural
                  occupations, the reference fb_mcscf::casci and the
                  [casci] step are tested against. Needs PySCF.
emit/casscf_fock_reference.py
                  Write mcscf/gpu/tests/data/casscf_fock.json and its .npy
                  files: the orbitals and weighted RDMs of casscf_df.json's
                  water at its CASCI start and its DF-CASSCF minimum,
                  regenerated by that fixture's route and checked against
                  it, the inputs fb-mcscf's Fock is tested at. Needs PySCF.
emit/casscf_reference.py
                  Write mcscf/gpu/tests/data/casscf_start.json and its .npy
                  files: the start orbitals of casscf_df.json's closed-shell
                  cases (the exact RHF's, picked by index, as frontier
                  orbitals or by AVAS), in the tree's AO order and
                  normalization, each checked by its DF-CASCI against the
                  fixture, the starts fb-mcscf's loop is tested from.
                  Needs PySCF.
emit/casscf_gradient_reference.py
                  Write mcscf/gpu/tests/data/casscf_gradient.json: PySCF's
                  df.grad.casscf terms on H2O and the skew H2O, and
                  df.grad.sacasscf's on both roots of H2CO SA-2 with each
                  root's multipliers, the references fb-mcscf's
                  fixed-weight gradient and Z-vector are tested against.
                  Needs PySCF.
emit/dw_casscf_reference.py
                  Write mcscf/gpu/tests/data/dw_casscf.json: the
                  dynamically weighted DF-CASSCF of H2CO CAS(4,3), two
                  singlets, at beta 3 and 10, by PySCF's fixed-weight state
                  average in an outer loop resetting the sech^2 weights
                  from its roots, each solve polished by
                  casscf_gradient_reference.py's Newton steps; the
                  reference fb-mcscf's dynamic weights are tested against.
                  Needs PySCF.
emit/dw_casscf_derivative_reference.py
                  Write mcscf/gpu/tests/data/dw_casscf_derivatives.json and
                  its .npy orbitals: the dynamically weighted DF-CASSCF of
                  the skew H2CO CAS(4,3), two singlets, at beta 3 and 10,
                  its fixed point and, along one random unit displacement,
                  each root's directional gradient and the directional
                  coupling by five-point differences over
                  dw_casscf_reference.py's outer loop (the overlaps by
                  casscf_nac_reference.py's finite_difference), each with
                  its error estimate; the references fb-mcscf's dynamically
                  weighted gradient and coupling are tested against.
                  Needs PySCF.
emit/dw_casscf_hessian_reference.py
                  Write mcscf/gpu/tests/data/dw_casscf_hessian.json: the
                  dynamically weighted DF-CASSCF Hessian's references, each
                  root's H . d of the skew H2CO CAS(4,3) at beta 3 and 10
                  along two random unit displacements, by a Richardson
                  difference of casscf_hessian_prototype.py's dense
                  analytic dynamically weighted gradient, re-converged from
                  dw_casscf_derivatives.json's fixed point, each with its
                  error estimate; the references fb-mcscf's dynamically
                  weighted Hessian is tested against. Needs PySCF.
emit/casscf_stretched_reference.py
                  Write mcscf/gpu/tests/data/casscf_stretched.json,
                  casscf_hessian.json and casscf_hessian_directional.json
                  and their .npy files (--part gradient, hessian,
                  directional): the stretched water's exact SA-CASSCF
                  gradients and multipliers (z_o, z_c, Theta) where PySCF
                  has no method; the C++ Hessian generator's whole
                  per-term fixture, the partly equal weights (0.4, 0.4,
                  0.2) added by the per-pair rotation rule; and H2CO's
                  H . d by a Richardson difference of PySCF's analytic DF
                  gradients. Needs PySCF.
emit/casscf_dipole_derivative_reference.py
                  Write mcscf/gpu/tests/data/casscf_dipole_derivative.json:
                  the fixed-weight DF-CASSCF dipole derivative of H2CO
                  CAS(4,3) (state-specific and SA-2, PySCF's analytic DF
                  gradients) and of the stretched water (state-specific,
                  (0.5, 0.3, 0.2) and (0.4, 0.4, 0.2), every root,
                  casscf_stretched_reference.py's exact gradient) and of
                  the skew H2CO at dynamic weights (beta 3 and 10,
                  casscf_hessian_prototype.py's gradient), each a
                  Richardson difference in the field of the relaxed
                  gradient, re-solved at every field point, with its error
                  estimate; and the state-specific water's IR intensities
                  from casscf_hessian.json's Hessian. With --relaxed it
                  writes casscf_dipole_relaxed.json alone instead: the
                  stretched water's relaxed dipole, each root's energy
                  differenced in the field.
                  Needs PySCF.
emit/casscf_nac_reference.py
                  Write mcscf/gpu/tests/data/casscf_nac.json and its .npy
                  orbitals: PySCF's DF SA-CASSCF nonadiabatic couplings and
                  their pieces for every ordered pair of H2CO SA-2 and the
                  skew H2CO SA-3 at equal weights, and the skew SA-3's
                  directional couplings at (0.5, 0.3, 0.2) by a five-point
                  difference of the states' overlaps, the references
                  fb-mcscf's fixed-weight coupling is tested against.
                  Needs PySCF.
emit/nevpt2_reference.py
                  Write mrpt/gpu/tests/data/nevpt2/: N2's DF-NEVPT2
                  inputs (B blocks, CI, RDMs, h1eff, the external integral
                  blocks) and PySCF's SC and block2's PC per class at
                  CAS(4,4) to (10,10), and the frozen-core SC and PC of
                  H2O and H2CO SA-2, the references fb_mrpt::nevpt2 is
                  tested against. Needs PySCF and block2.
emit/qd_nevpt2_reference.py
                  Write mrpt/gpu/tests/data/qd_nevpt2/: SC- and
                  PC-QD-NEVPT2 over polished DF SA-CASSCFs (H2CO SA-2 at
                  equal and unequal weights, the skew H2CO SA-3 at equal
                  and dynamic weights, three hydrogen cases): every pair's
                  transition RDMs, the per-class transition norms and
                  couplings, H_eff and its spectrum, checked against
                  PySCF's and block2's diagonal and, on the hydrogen
                  cases, the brute force over every determinant. Needs
                  PySCF and block2.
emit/nevpt2_gradient_reference.py
                  Write mrpt/gpu/tests/data/nevpt2_gradient/
                  nevpt2_gradient_frozen_core.json: the numerical
                  gradients of re-converged frozen-core SC- and
                  PC-NEVPT2 energies over PySCF's DF-CASSCF, the
                  references the frozen-core single-state gradient is
                  tested against; the port of cpp-final's, whose
                  all-electron nevpt2_gradient.json is carried unedited.
                  Needs PySCF and block2.
emit/dw_qd_nevpt2_derivative_reference.py
                  Write the NEVPT2 gradients' and couplings' references
                  that are differences of this tree's own [nevpt2]
                  energy, one file a case (--case) under
                  mcscf/gpu/tests/data/: dw_qd_nevpt2/ (dw, the default),
                  the skew H2CO SA-3's dynamically weighted QD gradients
                  and couplings at beta = 3 and 10, and
                  nevpt2_gradient_open_shell/ (open_shell), the skew
                  water cation doublet's state-specific and QD ones.
                  Drives the fbf binary at six displaced
                  geometries along a random direction, so it holds the
                  card. Needs PySCF.
emit/caspt2_gradient_reference.py
                  Write mrpt/gpu/tests/data/caspt2_gradient/: the CASPT2
                  gradient's references, five-point differences of this
                  tree's own [caspt2] energy along every Cartesian
                  component at two steps: the skew water's one root
                  (all-electron, frozen core, each shift), the skew
                  H2CO SA-3's roots, and its XMS states at a real shift
                  of 0.2, each at equal weights and at (0.5, 0.3, 0.2). Drives the
                  fbf binary, so it holds the card, in several holds if
                  asked (--runs, --seconds). Needs PySCF.
emit/caspt2_nac_reference.py
                  Write mrpt/gpu/tests/data/caspt2_nac/: the CASPT2
                  coupling's references: h_PQ and U^T dU of the skew H2CO
                  SA-3's XMS states by five-point differences of this
                  tree's own H_eff and U along every Cartesian component,
                  which drives the fbf binary, so it holds the card, in
                  several holds if asked (--runs, --seconds); and with
                  --pt2-density the PT2 transition density by
                  caspt2_reference.py's determinants, on no card. Needs
                  PySCF.
emit/caspt2_transition_density.py
                  That density as a function of caspt2_reference.py's
                  oracle; writes nothing.
emit/caspt2_gradient_reference_dw.py
                  Write mrpt/gpu/tests/data/caspt2_gradient_dw/: the CASPT2
                  gradient's references at dynamic weights, of the XDW and
                  RMS forms and of a doublet, five-point differences of
                  this tree's own [caspt2] energy along every Cartesian
                  component at two steps: the skew H2CO SA-3's XDW and RMS
                  states at equal weights, its XMS, XDW and RMS ones and
                  its roots at beta = 3, and the skew water cation's one root and XMS
                  states. Drives the fbf binary, so it holds the card, in
                  several holds if asked (--runs, --seconds). Needs PySCF.
emit/caspt2_nac_reference_dw.py
                  Write mrpt/gpu/tests/data/caspt2_nac_dw/: the CASPT2
                  coupling's second set, h_PQ and U^T dU by five-point
                  differences of this tree's own [caspt2] H_eff and U at
                  a real shift of 0.2: the skew H2CO SA-3's XMS at
                  dynamic weights, its XDW at equal and at dynamic ones and
                  its RMS, and the skew water cation's XMS of doublets, by
                  caspt2_nac_reference.py's functions. Drives the fbf binary, so it holds the
                  card. Needs PySCF.
emit/frozen_core_reference.py
                  Write basis/tests/data/frozen_core.json: PySCF's
                  chemcore_atm, the chemical-core orbital count by atomic
                  number, the reference fb-basis' frozen-core count is
                  tested against. Needs PySCF.
emit/sad_reference.py
                  Write stamps/tests/data/atomic_scf.json: PySCF's
                  spherically averaged atomic RHF densities, the reference
                  fb-stamps' guess is tested against. Needs PySCF.
emit/scf_reference.py
                  Writes nothing: the SCF cases' geometries, basis files and
                  open-shell cases, and pyscf_basis (this tree's BSE JSON in
                  PySCF's form), which the other emitters and
                  steps/tests/data/'s generators import. Needs PySCF.
emit/df_reference.py
                  Write steps/tests/data/df_rohf.json: PySCF's DF-ROHF
                  energies and orbital energies over this tree's data/basis
                  and data/aux_basis files, the reference fb-steps' ROHF
                  cases are tested against; and the home of the skew water
                  and the DF-RHF helpers the other emitters import. Needs
                  PySCF.
emit/rhf_hessian_reference.py
                  Writes nothing, and nothing on main imports it: the
                  DF-RHF Hessian's shared pieces the C++ tree's Hessian
                  scripts imported (the cases' geometries, the CPHF's
                  tolerance, column_mo1's CPHF solved column by column to
                  1e-12), kept as the home of the skew formaldehyde
                  steps/tests/data/'s Hessian generators cite. The
                  Hessian's own reference is
                  steps/tests/data/hessian_reference.py's.
emit/localization_reference.py
                  Write steps/tests/data/localization_rohf.json: PySCF's
                  Mulliken Pipek-Mezey and IBOs of two DF-ROHF references
                  per occupied space, both exponents, as the functional and
                  per-orbital atomic populations, the reference fb-steps'
                  open-shell localization is tested against. Needs PySCF.
emit/casscf_gradient_prototype.py
                  Writes nothing: the check of docs/casscf_gradient.md's
                  store form before it is built, the DF-CASSCF gradient's
                  store, partner and Coulomb pairs contracted with PySCF's
                  derivative integrals against df.grad.casscf and
                  df.grad.sacasscf, and the dynamic weights' formula
                  against a five-point difference of its outer loop.
                  Exits non-zero past a bar. Needs PySCF.
emit/casscf_hessian_prototype.py
                  Writes nothing: the check of docs/casscf_hessian.md's
                  equations before they are built, every term of the
                  DF-CASSCF Hessian of one root (state-specific, fixed
                  weights with rotating and eliminated pairs, dynamic
                  weights) over PySCF's derivative integrals against a
                  Richardson difference of its own analytic gradient.
                  Exits non-zero past a bar. With --fixture, checks
                  nothing past the assembly and writes
                  mcscf/gpu/tests/data/dw_casscf_hessian_corrections.json,
                  the dynamic cases' per-root scalars and W' and W''
                  terms. Needs PySCF.
emit/casscf_cubic_prototype.py
                  Write mcscf/gpu/tests/data/casscf_cubic.json,
                  dw_casscf_cubic.json and their .npy arrays:
                  docs/casscf_cubic.md's physical-point harness, the dense
                  prototype of the CASSCF cubic over
                  casscf_hessian_prototype.py's energy at
                  casscf_hessian.json's points (state-specific, unequal
                  and equal weights, and an eliminated pair beside
                  rotating ones) and at casscf_hessian_prototype.py's
                  dynamically weighted STO-3G H2CO (beta 3 and 10, eq.
                  dw's pieces), every piece a Richardson difference with its
                  error bar. Refuses to write unless the cubic meets the
                  difference of that file's analytic Hessian. Needs PySCF.
emit/casscf_cubic_reference.py
                  Write mcscf/gpu/tests/data/casscf_cubic_directional.json
                  and its .npy arrays: the CASSCF cubic's end-to-end
                  references, the skew H2CO CAS(4,3) state-specific, at
                  unequal weights and at dynamic weights, each
                  E^xyz along one seeded direction by a Richardson
                  difference of the fbf binary's analytic
                  DF-CASSCF Hessian, reconverged at each point, with its
                  ratio check and bound. Needs the binary built and a GPU.
emit/accd_reference.py
                  Write stamps/tests/data/accd_selection.json: the retired
                  Python tool's uncontracted acCD pivots for C/cc-pVTZ and
                  Fe/cc-pVDZ, the reference fb_stamps::accd is tested
                  against. Needs PySCF.
emit/accd_contraction_reference.py
                  Write stamps/tests/data/accd_contraction.json: the same
                  tool's contraction, its metric scaled to unit diagonal,
                  for C, Fe and Zn in three TZ sets. Needs PySCF.
emit/accd_method.py
                  The retired Python acCD generator's method, which the two
                  above run: the independent implementation, not a
                  generator (tools/stamps' fbf-accd is).
```

After bumping `deps/FelizJueves` or editing an `emit/*_kernels.py` that writes
the workspace's units, run `devtools/emit-kernels.py --update-manifest` and
commit the manifest; its `--verify`, in CI's `lint`, holds the units to it, and
`devtools/kernel-diff.sh` prints what changed in them. Everything but those,
`basis/` and `atomic_cd` writes tracked files, so the diff is the review.

## Running

`basis/` needs nothing beyond Python:

```sh
tools/basis/bse_download.py cc-pVDZ def2-SVP -o data/basis
tools/basis/bse_download.py --list
tools/basis/cartesian_to_spherical.py data/basis/6-31g.json
```

`atomic_cd`, `minao_from_pyscf.py`, `jkfit_from_pyscf.py` and the
`emit/*_reference.py` scripts need PySCF and numpy, which sit in the opt-in
`tools` dependency group in `pyproject.toml` rather than in `dev`, so the
image and the push gate do not carry them. Inside the devcontainer, add
`UV_PROJECT_ENVIRONMENT=$PWD/.venv` so the group goes into a worktree-local
venv rather than the image's `/opt/venv`:

```sh
uv run --group tools tools/minao_from_pyscf.py
uv run --group tools tools/jkfit_from_pyscf.py
uv run --group tools tools/emit/sad_reference.py
uv run --group tools tools/emit/df_reference.py
uv run --group tools tools/emit/localization_reference.py
uv run --group tools pytest -rs tests/pytest/test_atomic_cd.py
uv run --group tools pytest -rs tests/pytest/test_tools_import.py
```

An acCD set is written by `tools/stamps`' Rust bin, over a compiled-in
orbital set or a BSE document's path, `bse_download.py`'s output among them
(`data/aux_basis/README.md`, "Regenerating"):

```sh
cargo run --release -p fb-tools-stamps --bin fbf-accd -- \
    cc-pVDZ cc-pVDZ-acCD-6-6 -o data/aux_basis/cc-pVDZ-acCD-6-6.json
```

`atomic_cd/README.md` covers what is left of the Python tool, its measured
accuracy and the literature.
