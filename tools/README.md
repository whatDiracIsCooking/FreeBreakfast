# `tools/`

Standalone Python utilities: the basis and auxiliary-basis converters that
write `data/`, the FelizJueves kernel emitters that write the workspace's kernel
trees, and PySCF reference generators. Not tests, not a package, not on the
push gate.

Most `emit/*_reference.py` and `*_golden.py` scripts, `extract_integral_golden.py`
and `nevpt2_hessian/` wrote the C++ tree's gtest fixtures, which stayed with it
at tag `cpp-final` (`cpp-final:test/gtest/data/`). Each takes a required
`--out DIR`, DIR standing for that directory, and writes its fixture under DIR
where the C++ tree kept it; one that reads another fixture takes
`--source SRC`, a copy of the same directory. The ones the workspace reads
(`sad_reference.py` among them) write into it, and say so. The C++
generators that sat here (`sad`, `mmd_records`, `qd_nevpt2_gradient`,
`qd_nevpt2_hessian`) are at `cpp-final:tools/`; `data/sad/`'s generator is now
`tools/stamps`. The C++-era generators that no longer imported on main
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
                  now, tools/stamps' free-breakfast-accd; the Python one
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
                  Run the release free-breakfast binary over the SCF's paths
                  (cdiis, ediis+cdiis, gdm, diis+gdm, trah, diis+trah,
                  cdiis with follow_instability) and the hard cases
                  (tests/data/'s water, benzene, gly10, stretched F2, N2
                  and C2, ethylene at its MECI), from generated configs
                  under the required --out DIR, and print the table
                  docs/programming_model.md carries; --sweep runs
                  ediis+cdiis at threshold pairs instead. Needs a card.
                  Standard library only.
extract_integral_golden.py
                  Copy the libcint golden data cpp-final:test/gtest/data/{one_electron,
                  coulomb,exchange,overlap_mixed}/ hold out of FelizJueves's
                  fixtures, under the required --out DIR. Standard library
                  only.
emit/nonsymmetric_jk_golden.py
                  Write cpp-final:test/gtest/data/exchange/*_nonsymmetric.json:
                  PySCF's get_jk(hermi=0), vj and vk, of a random
                  non-symmetric density (fixed seed) over the H2O exchange
                  goldens' molecules and bases, which FelizJueves's fixtures
                  do not carry. Needs PySCF.
emit/record_bound_golden.py
                  Write cpp-final:test/gtest/data/record_bound/: FelizJueves's host
                  ao.k.record_bounds for every ordered shell pair of the
                  exchange goldens' bases. Needs numpy (FelizJueves's
                  reference Boys).
emit/one_center_reference.py
                  Write stamps/tests/data/one_center_integrals.json: PySCF's
                  int2e, int3c2e and int2c2e over one center (C cc-pVTZ, Fe
                  cc-pVDZ, an even-tempered aux set through l = 10), sampled
                  per shell block, the reference fb_stamps' one_center is
                  tested against. Needs PySCF.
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
                  Write cpp-final:test/gtest/data/scf/rhf.json and rohf.json: PySCF's
                  closed-shell RHF and open-shell ROHF energies and orbital
                  energies over this tree's data/basis files, the reference
                  the Scf step is tested against. Needs PySCF.
emit/df_reference.py
                  Write cpp-final:test/gtest/data/density_fitting/: libcint's spherical
                  (P|Q) and (mn|P), PySCF's DF vj/vk of one density and its
                  DF-RHF energies, over this tree's data/basis and
                  data/aux_basis files, the reference density fitting is
                  tested against; and its DF-ROHF energies into
                  steps/tests/data/df_rohf.json. Needs PySCF.
emit/rhf_hessian_reference.py
                  Writes nothing, and nothing on main imports it: the
                  DF-RHF Hessian's shared pieces the C++ tree's Hessian
                  scripts imported (the cases' geometries, the CPHF's
                  tolerance, column_mo1's CPHF solved column by column to
                  1e-12), kept as the home of the skew formaldehyde
                  steps/tests/data/'s Hessian generators cite. The
                  Hessian's own reference is
                  steps/tests/data/hessian_reference.py's.
emit/casscf_hessian_reference.py
                  Write cpp-final:test/gtest/data/casscf_hessian/: the DF-CASSCF
                  analytic Hessian's pieces (F^[x], the CP right-hand sides,
                  lambda^x, E_xy by piece, at a state average z, L_xy's z
                  part, L_x lambda, the third-derivative action and the
                  root-rotation term) and the relaxed-gradient difference
                  they are checked against, for the design's stretched water
                  CAS(4,4), state-specific and state-averaged, over
                  cc-pVDZ-JKFIT; analytic over libcint's derivative
                  integrals, the design's check_df and check_sa tables
                  reproduced. Needs PySCF.
emit/cis_reference.py
                  Write cpp-final:test/gtest/data/cis/: PySCF's RHF + TDA (CIS)
                  singlet and triplet roots and singlet oscillator
                  strengths, exact and density-fitted over cc-pVDZ-JKFIT,
                  each checked against a dense diagonalization of the
                  explicit A matrix, and the spherical AO dipole int1e_r,
                  the reference the CIS sigma is tested against. Needs
                  PySCF.
emit/localization_reference.py
                  Write cpp-final:test/gtest/data/localization/{pipek_mezey,ibo}.json
                  and steps/tests/data/localization_rohf.json:
                  PySCF's Mulliken Pipek-Mezey and IBOs of those RHF orbitals, both
                  exponents, as the functional and per-orbital atomic
                  populations, and of two DF-ROHF references per occupied
                  space, the reference the Localization step is tested
                  against. Needs PySCF.
emit/fci_reference.py
                  Write cpp-final:test/gtest/data/ci/direct_spin1.json: PySCF's
                  active-space integrals in its own MO basis, and
                  fci.direct_spin1's lowest roots over them, with <S^2> and
                  1-RDMs, and state averages (CI vectors with their weighted
                  make_rdm12 1- and 2-RDMs), the reference cpp-final:src/ci is tested
                  against. Needs PySCF.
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
                  generator (tools/stamps' free-breakfast-accd is).
emit/active_integrals_reference.py
                  Write cpp-final:test/gtest/data/active_space/active_space.json:
                  PySCF CASCI's E_core and the sign-invariant elements of
                  h_eff and (tu|vw) over this tree's basis files, the
                  reference integrals.active_space is tested against. Needs
                  PySCF.
emit/casci_reference.py
                  Write cpp-final:test/gtest/data/casci/casci.json: PySCF mcscf.CASCI
                  over its RHF in this tree's basis files (and mcscf.avas's
                  active spaces over this tree's MINAO), the lowest
                  singlets' (or a triplet case's) energies, <S^2> and natural occupations, the
                  reference the Casci step is tested against; and over a
                  DF-ROHF's orbitals, a doublet and a triplet, by index and
                  by mcscf.avas (its active orbitals recorded up to
                  sign). --append
                  keeps the file's cases and adds only new ones. Needs
                  PySCF.
emit/fci_step_reference.py
                  Write cpp-final:test/gtest/data/fci/fci.json: PySCF fci.FCI over
                  every orbital of its RHF in this tree's basis files, the
                  lowest singlets' (or a triplet case's) energies, <S^2> and natural occupations,
                  the reference the Fci step is tested against. Needs PySCF.
emit/casscf_reference.py
                  Write cpp-final:test/gtest/data/casscf/casscf.json: PySCF
                  mcscf.CASSCF (one root, or two singlets state-averaged)
                  over its RHF in this tree's basis files (and, fitted only,
                  from a DF-ROHF's orbitals, a doublet and a triplet),
                  checked against
                  mc2step and polished by Newton steps; at the start, the
                  CASCI energies and the sign-invariant parts of gen_g_hop's
                  gradient and orbital Hessian; converged, the energies,
                  each space's orbital energies and the natural occupations,
                  the reference cpp-final:src/response, cpp-final:src/mcscf and the Casscf step
                  are tested against. --append keeps each file's cases and
                  adds only new ones. Needs PySCF.
emit/nevpt2_reference.py
                  Write cpp-final:test/gtest/data/nevpt2/nevpt2_df.json: PySCF's SC
                  DF-NEVPT2 per root on the polished DF CASSCF orbitals of
                  casscf_df.json's cases, each class's norm and energy and
                  the total, and block2's PC-NEVPT2 per class on the same
                  state (active orbitals unrotated), with the cas_natorb
                  invariance of both checked. Needs PySCF and block2.
emit/nevpt2_gradient_reference.py
                  Write cpp-final:test/gtest/data/nevpt2_gradient/: the numerical
                  nuclear gradients (central differences at three steps
                  plus one Richardson step) of re-converged single-state
                  DF-CASSCF, SC-NEVPT2 (PySCF) and PC-NEVPT2 (block2)
                  energies, every displaced CASSCF through a continuity
                  guard, the oracle the NEVPT2 gradient is tested against.
                  Needs PySCF and block2.
emit/nevpt2_golden.py
                  Write cpp-final:test/gtest/data/nevpt2/<case>/<array>.npy: the
                  nevpt2-gpu-demo's density-fitted goldens as .npy, plus
                  PySCF's dm3, f3ca and f3ac (CAS(4,4) and CAS(8,8) only),
                  each checked against the golden's Sr and Si before
                  writing. Needs PySCF and a clone of the demo.
```

Re-run the `emit/*_kernels.py` that write the workspace's trees by default after
bumping `deps/FelizJueves`; `tests/pytest/test_emit_defaults.py` holds each bare
run to the committed copy. `extract_integral_golden.py`,
`emit/record_bound_golden.py` and `emit/nonsymmetric_jk_golden.py` (both read
the exchange goldens' shells) regenerate C++ fixtures, in a `cpp-final`
checkout. Everything but `basis/` and `atomic_cd` writes tracked files, so the
diff is the review.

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
uv run --group tools tools/emit/scf_reference.py
uv run --group tools tools/emit/df_reference.py
uv run --group tools tools/emit/cis_reference.py
uv run --group tools tools/emit/localization_reference.py
uv run --group tools tools/emit/casci_reference.py
uv run --group tools tools/emit/fci_step_reference.py
uv run --group tools tools/emit/casscf_reference.py
uv run --group tools tools/emit/nevpt2_reference.py
uv run --group tools tools/emit/nevpt2_gradient_reference.py
uv run --group tools tools/emit/nevpt2_golden.py <demo clone>
uv run --group tools tools/emit/record_bound_golden.py
uv run --group tools tools/emit/nonsymmetric_jk_golden.py
uv run --group tools pytest -rs tests/pytest/test_atomic_cd.py
uv run --group tools pytest -rs tests/pytest/test_tools_import.py
```

An acCD set is written by `tools/stamps`' Rust bin, over a compiled-in
orbital set or a BSE document's path, `bse_download.py`'s output among them
(`data/aux_basis/README.md`, "Regenerating"):

```sh
cargo run --release -p fb-tools-stamps --bin free-breakfast-accd -- \
    cc-pVDZ cc-pVDZ-acCD-6-6 -o data/aux_basis/cc-pVDZ-acCD-6-6.json
```

`atomic_cd/README.md` covers what is left of the Python tool, its measured
accuracy and the literature.
