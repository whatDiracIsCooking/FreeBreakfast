# The reference data

Reference data `fb-mcscf`'s tests read, never hand-edited. A row here
names a file's generator and its command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `casscf_df.json` | `tests/device/fock_device.rs`: the water case's recorded CASCI and converged energies, \|g\| and per-pair g; `tests/device/hessian_device.rs`: its per-pair `hessian_diagonal`, `g_hessian_g` and `hessian_g_norm` at the CASCI start; `tests/device/solve_device.rs`: the two ROHF starts' geometries, spaces and energies, the loop from `scf.json`'s DF-ROHF; `tests/device/casci_device.rs` and `scf_reference.py`: those starts' geometries; `mrpt/gpu/tests/device/nevpt2_device.rs`: `h2o_ccpvdz`'s and `h2co_ccpvdz_sa2`'s geometries and weights; `fb-steps`' `tests/casscf_device.rs`: `h2o_631g`'s geometry, space and weighted energy, `[casscf]` from the run's own SCF | Carried from `cpp-final:test/gtest/data/casscf/casscf_df.json`, written by `cpp-final:tools/emit/casscf_reference.py --only df` (its README there documents the cases, the keys and the drift, 1e-9) |
| `scf.json`, `scf_<row>_{c,epsilon}.npy` | `tests/device/casci_device.rs`, its staleness guard `the_committed_scf_orbitals_are_the_trees_scf` over every row (F C = S C ε, or an open shell's Brillouin blocks, in the tree's own integrals at 1e-8) and the CASCI at `water_ccpvdz`'s and `water_cation_ccpvdz`'s orbitals; `tests/device/solve_device.rs`: the ROHF starts from `nh2_ccpvdz`'s and `ch2_ccpvdz`'s; `mrpt/gpu/tests/device/nevpt2_device.rs`: N₂'s DF-CASSCF and DF-CASCI from `n2_ccpvdz`'s; `mrpt/gpu/tests/device/nevpt2_qd_device.rs`: the SA-CASSCFs of `qd_nevpt2/`'s H₈ ring and skew H₂CO from `h8_ring_sto3g`'s and `h2co_skew_ccpvdz`'s (#3606); `mrpt/gpu/tests/device/nevpt2_open_shell_device.rs`: the open-shell DF-CASSCFs of `nevpt2/`'s water cation and methylene triplet from `water_cation_ccpvdz`'s and `ch2_ccpvdz`'s DF-ROHF, and the SA-3s of `qd_nevpt2/`'s skew water cation and methylene from `water_cation_skew_sto3g`'s and `ch2_sto3g`'s (#3710); `mrpt/gpu/tests/device/nevpt2_gradient_device.rs`: `nevpt2_gradient/`'s skewed water's DF-CASSCF over `[2, 3, 5, 6]`, the NEVPT2 gradient's reference, from `h2o_skew_ccpvdz`'s (#3663); `mrpt/gpu/tests/device/nevpt2_qd_device.rs`: `qd_nevpt2_gradient/`'s SA-CASSCFs, the QD gradient's references, of `h6_631g_sa2` from `h6_631g`'s over `[2, 3, 5]`, `h2co_ccpvdz_sa2_weighted` from `h2co_ccpvdz`'s, and `h2co_skew_ccpvdz_sa3` and `h8_ring_sto3g_sa3` from `h2co_skew_ccpvdz`'s and `h8_ring_sto3g`'s (#3684); `mrpt/gpu/tests/device/nevpt2_gradient_device.rs`: the skewed water's again with its O 1s frozen, and `nevpt2_gradient/`'s formaldehyde over `[5, 6, 7, 8, 9, 10]` from `h2co_ccpvdz`'s (#3792); `mrpt/gpu/tests/device/nevpt2_qd_uniform_point_device.rs`: `qd_nevpt2_uniform_gradient/`'s PSB3 SA-CASSCF from `psb3_meci_ccpvdz`'s (#5160). The tree's own converged DF-SCF C and ε, `nao × nao` and `nao`, one row a system (#3627: a test that needs another adds a row to `ROWS`) | `scf_reference.py`: `CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools python mcscf/gpu/tests/data/scf_reference.py` (`--only <row>` for one row); it runs the tree's own binary (`cargo run --locked -p fb-steps --bin free-breakfast`) on each row's config at 1e-12 Eh and a commutator of 1e-10, and asserts C^T S C = 1 in the tree's overlap and the SCF's stationarity under PySCF's DF Fock matrices over the same fit before writing; `scf.json` records each row's run, the card, backend and revision |
| `casci.json` | `tests/device/casci_device.rs`: PySCF's DF-CASCI roots, ⟨S²⟩ and natural occupations of water's CAS(4,4) and the water cation's named CAS(3,4), and their DF-SCF energies; `fb-steps`' `tests/examples.rs`'s `casci_example` | `tools/emit/casci_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casci_reference.py` |
| `water.xyz`, `water_cation.xyz` | `tests/device/casci_device.rs`, `scf_reference.py` and `tools/emit/casci_reference.py`: the geometries of the examples' CASCI runs, the crate's own copies | a copy of `examples/` |
| `n2.xyz`, `h8_ring.xyz`, `h2co_skew.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometries of `nevpt2/`'s N₂ at 1.1 Å and `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` and `h2co_skew_ccpvdz_sa3` (and `_dw`), the crate's own copies in angstrom | `nevpt2_cases.json`'s `geometry_bohr` and `qd_nevpt2.json`'s `atoms_bohr`, written at the tree's CODATA 2018 Bohr radius to 17 digits (#3606) |
| `h2o_skew.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometry of `nevpt2_gradient/`'s `h2o_skew_ccpvdz`, the crate's own copy in angstrom (#3663) | a copy of `steps/tests/data/nevpt2_gradient/h2o_skew_ccpvdz.xyz`, `nevpt2_gradient.json`'s `atoms` written in angstrom at the tree's CODATA 2018 Bohr radius |
| `h6_631g_sa2.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometry of `qd_nevpt2_gradient/`'s `h6_631g_sa2`, the crate's own, in angstrom (#3684) | `qd_nevpt2_gradient/h6_631g_sa2.json`'s `atoms` written in angstrom at the tree's CODATA 2018 Bohr radius, as the `fb-steps` fragment it was taken from, which went with its last reader (#3754) |
| `h2co_ccpvdz.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometry of `nevpt2_gradient/`'s `h2co_ccpvdz` (#3792) and of `qd_nevpt2_gradient/`'s `h2co_ccpvdz_sa2_weighted` (#3684), the crate's own, in angstrom | `nevpt2_gradient.json`'s `atoms` written in angstrom at the tree's CODATA 2018 Bohr radius, as the `fb-steps` fragment it was taken from, which went with its last reader (#3792) |
| `water_cation_skew.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometry of `qd_nevpt2/`'s `h2o_skew_cation_sto3g_sa3`, the crate's own copy in angstrom (#3710) | `qd_nevpt2_open_shell.json`'s `atoms_bohr`, written at the tree's CODATA 2018 Bohr radius to 17 digits |
| `psb3_meci.xyz` | `scf_reference.py` and, through `scf.json`, `mrpt/gpu/tests/device/nevpt2_reference/`: the geometry of `qd_nevpt2_uniform_gradient/`'s `psb3_meci_ccpvdz_sa3`, PSB3 at its CASSCF S1/S0 intersection, the crate's own copy in angstrom (#5160) | a copy of `experimental/invariant_nevpt2/systems/psb3_meci/meci.xyz`, the file #4870's generator read |
| `casscf_start.json`, `casscf_start_<case>_c.npy` | `tests/device/solve_device.rs`: the start orbitals of `casscf_df.json`'s closed-shell cases, `nao × nmo` in the tree's AO order and normalization, the loop is solved from (its weighted energy, each root's and ‖g‖ against `casscf_df.json`'s `casscf`); `mrpt/gpu/tests/device/nevpt2_device.rs`: `h2o_ccpvdz`'s and `h2co_ccpvdz_sa2`'s, the CASSCFs `nevpt2_df_frozen_core.json`'s classes are over; `tests/device/zvectors_device.rs`: `hf_ccpvdz_sa2`, HF cc-pVDZ CAS(4,3) (3σ, one 1π and σ* active, the other 1π core) at two roots, a case of no fixture, whose CASSCF the CP solve refuses as singular | `tools/emit/casscf_reference.py`, the exact RHF's orbitals picked by `active`, as frontier orbitals or by AVAS over the tree's `minao.json`, as `cpp-final:tools/emit/casscf_reference.py` picked them, each start's DF-CASCI checked against the fixture's `casci` at 1e-9 (`hf_ccpvdz_sa2`'s, of no fixture, below its RHF): `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_reference.py` (`--only hf_ccpvdz_sa2` for that case alone) |
| `rasscf_df.json` | `[rasci]`'s and the orbital side's RAS tests and the RASSCF's (#3472, #3473, #3474, #3475, #3476, #3479; docs/rasscf.md, "The bars") and `tests/pytest/test_rasscf_reference.py`: water 6-31G CAS(6,6) over the frontier orbitals at `ras = [2, 2, 2]`, two holes and two electrons, one singlet, two singlets at [0.5, 0.5] and the cation's doublet over DF-ROHF, over cc-pVDZ-JKFIT; per case the DF SCF's orbitals (`nao × nmo`, the tree's AO order and normalization), E_core, h_eff and (tu\|vw), the RASCI roots (energy, CI vector in #3467's block order, γ, Γ) and the RASSCF start point over docs/rasscf.md's pairs in the tree's order (weighted γ, Γ and energy, g and H's diagonal per pair, gᵀHg, ‖Hg‖), no minimum (a saddle); and three cases with a guarded RASSCF minimum (#3541): ammonia in 6-31G distorted to no symmetry (`atoms`, Å), one hole and one electron, a singlet and two singlets at [0.5, 0.5] over `ras = [1, 2, 1]` with two N–H bonds stretched (`nh3_str2_631g_ras121`, `_sa2`, #4557) and the cation's doublet over DF-ROHF over `[1, 1, 2]` with one (`nh3_cation_631g_ras112`), each with the RASCI and start point as above and a `minimum` block: its orbitals, integrals, roots (energy, CI vector, γ, Γ), weighted γ, Γ and energy, g and H's diagonal per pair at fixed CI, gᵀHg, ‖Hg‖, the CI-relaxed Hessian's least eigenvalue and asymmetry, PySCF's DF-CASSCF energy over the same active orbitals, and the uniqueness check's spread among its converged perturbed starts and their count; and #3541's `nh3_631g_ras121_sa2` over the one-bond geometry, its RASCI and start point alone (its minimum route-dependent, #4557) | `tools/emit/rasscf_reference.py`, DF `mcscf.CASCI` over the masked solver of `tools/emit/rasci_reference.py` and `gen_g_hop` over the RAS pairs, checking in the same run the RASCI against PySCF's DF CASCI at unrestricting limits (1e-10), g from the generalized Fock against `gen_g_hop`'s (1e-10 relative) g and H against central differences (1e-6), and for each minimum its guard (‖g‖ ≤ 1e-8, the relaxed Hessian's least eigenvalue > 1e-3 Eh and asymmetry ≤ 1e-5, RASSCF − CASSCF > 1e-5), the uniqueness check (every perturbed start whose end passes that guard within 1e-7 hartree of the minimum, at least three of four converging) and the own check (unrestricted, no active–active pair: PySCF's DF-CASSCF at 1e-9); `--check-guard` runs the planted cases, the saddle and #3541's route-dependent singlets: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/rasscf_reference.py` |
| `casscf_fock.json`, `casscf_fock_h.npy`, `casscf_fock_{start,converged}_{c,gamma,gamma2}.npy` | `tests/device/fock_device.rs` and `tests/device/hessian_device.rs`: the orbitals and weighted RDMs the Fock and the Hessian are evaluated at | `tools/emit/casscf_fock_reference.py`, which checks its CASCI and converged energies against `casscf_df.json` at 1e-9: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_fock_reference.py` |
| `hessian_device_fd.json` | `tests/device/hessian_device.rs`: the central difference of the corrected gradient along two unit directions at the water's CASCI start, and g there, its guard | `tests/device/hessian_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact hessian_device::writes_the_difference_references --test-threads=1` |
| `hessian_ras_device_fd.json` | `tests/device/hessian_ras_device.rs`: the central difference of the corrected gradient over a RASSCF's pairs along two unit directions, the first seeded over the active–active pairs alone and the second over every pair, at `rasscf_df.json`'s `h2o_631g_ras222` RASCI start, and g there, its guard | `tests/device/hessian_ras_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact hessian_ras_device::writes_the_difference_references --test-threads=1` |
| `solve_hexs_device_fd.json` | `tests/device/solve_hexs_device.rs`: the central difference at h = 1e-3 of the four HEXS roots' equal-weight average energy, the CI re-solved at each point, along every orbital pair but RAS1's at `caspt2/hexs/`'s `h2o_631g_hexs114` and `nh3_str2_631g_hexs114` orbitals, and g there | `tests/device/solve_hexs_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact solve_hexs_device::writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_device_fd.json` | `tests/device/relaxed_hessian_device.rs`: the central difference of the corrected gradient, the CI re-solved at each point, along two unit directions at `casscf_stretched.json`'s `h2o_631g_sa3` and `h2o_631g_sa2_unequal` minima, and g there, its guard | `tests/device/relaxed_hessian_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact relaxed_hessian_device::writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_ras_device_fd.json` | `tests/device/relaxed_hessian_ras_device.rs`: the central difference of the corrected gradient, the CI re-solved over the restricted space at each point, along two unit directions, the first seeded over the active–active pairs alone and the second over every pair, at `rasscf_df.json`'s `nh3_str2_631g_ras121` and `nh3_str2_631g_ras121_sa2` minima, and g there, its guard | `tests/device/relaxed_hessian_ras_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact relaxed_hessian_ras_device::writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_blocks_device_fd.json` | `tests/device/relaxed_hessian_blocks_device.rs`: the central difference of each root's corrected gradient, its RDMs fixed, along two unit directions at `casscf_stretched.json`'s `h2o_631g_sa3_unequal` minimum, and g_I there, its guard | `tests/device/relaxed_hessian_blocks_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact relaxed_hessian_blocks_device::writes_the_difference_references --test-threads=1` |
| `gradient_device_fd.json` | `tests/device/gradient_device.rs`: the five-point difference of the extra MO adjoint's closed form E_x along two unit directions at the skew water in 6-31G, C carried by Löwdin, and E_x there, its guard | `tests/device/gradient_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact gradient_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_hessian_tangents_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_hessian_tangents_device.rs`: the five-point difference of f's core–core and virtual–virtual off-diagonal pairs along two coordinates' t_x of random (h^x, τ^x, W^x, λ^x) at `fb_mcscf::testing::water`'s canonical point, and f's blocks there with t_x's projections on fixed random weights, its guard | `mrpt/gpu/tests/device/nevpt2_hessian_tangents_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_hessian_tangents_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_point_nh3_cs_sto3g_c.npy` | `src/testing/reference_point.rs`: the start of `nevpt2_hessian/nh3_cs_sto3g.json`'s one-root DF-CASSCF, PySCF's at the golden's `active` [3, 5] polished to \|g\| < 1e-10 and within 1e-9 hartree of its `energies.casscf`, `n_ao × n_mo` in PySCF's AO order, each row over its contraction's norm; the test converges again from it | `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/nevpt2_reference_point.py nh3_cs_sto3g` |
| `nevpt2_point_hcn_sto3g_c.npy` | `src/testing/reference_point.rs` (`mrpt/gpu/tests/device/nevpt2_reference_point_hcn_device.rs`): the start of `nevpt2_hessian/hcn_sto3g.json`'s one-root DF-CASSCF, PySCF's at the golden's `active` [5, 6, 7, 8] polished to \|g\| < 1e-10 and within 1e-9 hartree of its `energies.casscf`, `n_ao × n_mo` in PySCF's AO order, each row over its contraction's norm; the test converges again from it | `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/nevpt2_reference_point.py hcn_sto3g` |
| `nevpt2_reference_point_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_reference_point_device.rs`: the five-point difference of f's core–core and virtual–virtual off-diagonal pairs along each of `nh3_cs_sto3g`'s symmetry-adapted coordinates' physical t at its reference point, in `common::reference_point`'s gauge, and f's blocks there with t's projections on fixed random weights, its guard | `mrpt/gpu/tests/device/nevpt2_reference_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_reference_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_hessian_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs`: under `sphere`, `sc_hessian_product`'s three directions (ḣ, Ḃ, ċ) with a share of ċ along c: the five-point difference at h = 2⁻¹⁴ of F's c-gradient P(ĉ) y(ĉ) / |c|, y that of `sc_adjoint` plus `zc::adjoint` at ĉ = c / |c|, and last the seven-point second difference at 2⁻¹⁰ of F = E_corr + Φ at ĉ, with the class energies and Φ its guard; under `sc`, the five-point difference at h = 2⁻¹⁴ of `sc_adjoint` plus `zc::adjoint`'s (E_corr + Φ at fixed multipliers z seeded on the host) h̄ and y whole, Λ at 256 elements seeded on the host, Λ against a fixed random weight, and X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, along four random directions, two (ḣ, Ḃ, 0), one (0, 0, u) and one (ḣ, Ḃ, u), ḣ, Ḃ and u of unit norm, u a singlet orthogonal to the root (the raw functional, c + s u unnormalized), at `fb_mcscf::testing::water`'s mixed point (no canonicalization; h and B carried to the mixed C on the host, the root's sign fixed on the host); and the eight SC class energies with the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_hessian_product_device::writes_the_difference_references --test-threads=1` |
| `adjoint_xy_device_fd.json` | `tests/device/adjoint_xy_device.rs`: every element of the Hessian of f(R) = ⟨h̄, h_MO(R)⟩ + ⟨Λ, B_MO(R)⟩ at a skew water in STO-3G over cc-pVDZ-JKFIT, seeded orthonormal orbitals C₀ = S₀^−½ U and a seeded random symmetric (h̄, Λ), by a fourth-order second difference at h = 2.5e-4 bohr (the diagonal's five-point stencil, the mixed elements' Richardson of the four-point stencil at h and 2h), C₀ carried by Löwdin to each displaced geometry and the manager's B turned into the reference's symmetric-square-root gauge; and f there, its guard | `tests/device/adjoint_xy_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact adjoint_xy_device::writes_the_difference_references --test-threads=1` |
| `adjoint_xyz_device_fd.json` | `tests/device/adjoint_xyz_device.rs`: at `adjoint_xy_device_fd.json`'s skew water, STO-3G over cc-pVDZ-JKFIT, its seeded orthonormal orbitals C₀ = S₀^−½ U and seeded random symmetric (h̄, Λ) (seed 5204), f(R) = ⟨h̄, h_MO(R)⟩ + ⟨Λ, B_MO(R)⟩ along the same path (C₀ carried by Löwdin, B turned into the reference's symmetric-square-root gauge); for every coordinate z the Richardson value (4 T(h) − T(2h)) / 3 at h = 5e-4 bohr of the eight-point mixed third difference T(s) along two seeded unit directions u, v and z, its error bar \|R(h) − R(2h)\| from the third step 4h plus R(h)'s rounding 1.375 ε_f / h³, and the ratio (T(2h) − T(4h)) / (T(h) − T(2h)), the rows `difference[0..3]`; and f there, its guard | `tests/device/adjoint_xyz_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact adjoint_xyz_device::writes_the_difference_references --test-threads=1` |
| `cubic_explicit_device_fd.json` | `tests/device/cubic_explicit_device.rs`: along two seeded unit directions, the Richardson value (4 D(h) − D(2h)) / 3 at h = 5e-3 bohr of the central differences of the Hessian's direct pass, its cross terms apart, at a fixed seeded density d = (D, Γ, ω) of the CASSCF gradient's form at `casscf_hessian.json`'s `h2o_631g` orbitals, and each element's error bar, the truncation \|R(h) − R(2h)\| / 15 from the third step 4h plus 1.5 ε_f / h; and the pass there, its guard | `tests/device/cubic_explicit_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact cubic_explicit_device::writes_the_difference_references --test-threads=1` |
| `cubic_explicit_fit_device_fd.json` | `tests/device/cubic_explicit_fit_device.rs`: along two seeded unit directions, the Richardson value (4 D(h) − D(2h)) / 3 at h = 5e-3 bohr of the central differences of the Hessian's explicit pass and its cross terms (`hessian_explicit::Tenants::build`'s pieces, the host's metric term at its W) and its one-electron terms, at seeded MO γ and Γ, ω = 1 and `casscf_hessian.json`'s `h2o_631g` orbitals held fixed, each geometry fitted afresh; each element's error bar, the truncation \|R(h) − R(2h)\| / 15 from the third step 4h plus 1.5 ε_f / h; and the pass there, its guard | `tests/device/cubic_explicit_fit_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mcscf --test device -- --include-ignored --exact cubic_explicit_fit_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 along two random directions moving every `EnergyInputs` field and B of the SC correlation energy (`class_energies`' sum) on `nevpt2/`'s N₂ cc-pVDZ CAS(8,8), CAS(4,4) and DF-CASSCF CAS(4,4) with its lowest core orbital frozen, the two CAS(4,4) with their core and virtual orbitals mixed by a fixed random rotation; of each of SC's Sijrs, Sijr, Srsi, Srs and Sij class energies on CAS(4,4) and CAS(8,8), and of Sr, Si and Sir on CAS(8,8); of Srs and Sij on CAS(4,4) with dm1 scaled to two active electrons and two active holes; and each energy there, its guard | `mrpt/gpu/tests/device/nevpt2_sc_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 along two random directions of L = Σ_MN W̄_MN C_MN, C SC-QD's couplings (`sc_effective_hamiltonian`) and W̄ a fixed random non-symmetric n × n, moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B, on `qd_nevpt2/`'s `h6_631g_sa2` and `h8_ring_sto3g_sa3_polished` with their core and virtual orbitals mixed by a fixed random rotation and B and the `h1e_v` displaced by a fixed random 1e-2 off the symmetric point; and L there, its guard. Under `pc/` (the round-off cut) and `pc_floored/` (a floor of 2e-3): the same for PC-QD's couplings (`pc_effective_hamiltonian`) at the same points, every RDM the signed CI's (`fb_ci::rdm`'s), along each direction's shared fields and B with the RDMs held and then along each root's normalized CI vector moved alone, orthogonal to every root; and L and every state's dropped counts, its guard | `mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hvp_device.rs`: at two W over `qd_nevpt2/`'s `h6_631g_sa2` (a projector u uᵀ, u a fixed random unit vector, and a fixed random symmetric W), the five-point difference at h = 3.90625e-6 along each of two random directions d_a of ⟨bars, d_b⟩, the bars `sc_effective_hamiltonian_adjoint`'s of L = Σ_MN W_MN C_MN, each direction moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B; at the point `nevpt2_qd_adjoint_device_fd.json` takes (its core and virtual orbitals mixed by a fixed random rotation, B and the `h1e_v` displaced by a fixed random 1e-2), every input host-seeded; and L there, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_qd_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_qd_hvp_device.rs`: at two W over `qd_nevpt2/`'s `h6_631g_sa2` (a projector u uᵀ, u a fixed random unit vector, and a fixed random symmetric W), at `[hessian] pc_floor`'s default 1e-10, the five-point difference at h = 2.5e-6 along each of two random directions d_a of ⟨bars, d_b⟩, the bars `pc_effective_hamiltonian_adjoint`'s of L = Σ_MN W_MN C_MN, each direction moving every input but the states' own dm1, dm2 and dm3; at the point `nevpt2_qd_hvp_device_fd.json` takes, every input host-seeded; and L there, its guard (#3357) | `mrpt/gpu/tests/device/nevpt2_pc_qd_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_qd_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_qd_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_qd_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots) at a seeded symmetric W (seed 52321) and the floor 2e-3, the five-point difference at h = 2⁻¹⁸ of `qd_hvp::pc_effective_hamiltonian_hvp`'s bars, the handed transition bars and Λ at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with the random direction of seed 52320, ẋ and ẍ the random directions of seeds 54931 and 54932 moving every input, every pair's RDM fields scaled by 2⁻⁶, every ket's dropped counts constant over the stencils; and the sum of the base walks' class energies and the contracted first tangent at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_qd_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_qd_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_couplings_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_couplings_hvp_device.rs`: over `qd_nevpt2/`'s `h6_631g_sa2` at a fixed random non-symmetric W̄ (seed 41163), per ket, both orders of the pair and each class with a solve, at 1e-10, the five-point difference at h = 2.5e-6 along two random directions (seed 41160) of `pc_adjoint::class_couplings_walk`'s bars with its bra, contracted with a fixed random unit weight, each direction moving every input but the states' own dm1, dm2 and dm3; and the class energy and the contraction there, its guard (#4116) | `mrpt/gpu/tests/device/nevpt2_pc_couplings_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_couplings_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_couplings_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_couplings_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots, two bras a ket) at a seeded symmetric W̄ (seed 54933), per ket at the floor 1e-10 for Sijr, Srsi and Srs and at 2e-3 for every class with a solve, the five-point difference at h = 2⁻¹⁸ of `pc_hvp::class_couplings_hvp_at`'s bars at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, the kept span's rotation taken, contracted with a fixed random unit weight (seed 54930), ẋ and ẍ the random directions of seeds 54931 and 54932 moving every input, every pair's RDM fields scaled by 2⁻⁶; and the class energy and the contracted first tangent at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_couplings_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_couplings_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs`: the five-point difference at h = 5e-6 of each of PC's Sijrs, Sijr, Srsi, Srs and Sij class energies along two random directions moving every `EnergyInputs` field and B, on `nevpt2/`'s N₂ cc-pVDZ CAS(4,4) from the CASCI's and the CASSCF's orbitals, and each energy and its dropped count there, its guard; of the PC correlation energy (`class_energies`' sum) along two curves, the RDMs on an active rotation and the rest of the fields and B raw, on CAS(4,4) from the CASCI's orbitals, CAS(4,4) from the CASSCF's with its lowest core orbital frozen, and CAS(8,8) at a conditioning floor of 3.5e-3, and the total and every class's dropped count there, its guard; every count constant over the stencil | `mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 of `sc_energy`, the SC correlation energy as E(h, B, c), along two random directions each moving h_MO and every B_L by symmetric directions over every orbital and the CI vector by a random one, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, all-electron and with the lowest core orbital frozen (`energy/frozen0`, `energy/frozen1`); the same along C → C (1 + θ) for one random θ over every orbital pair, h_MO and B_MO rebuilt on the host from the moved C and the manager's B, the CI vector held (`orbitals/frozen0`, `orbitals/frozen1`); and the eight class energies there, their guard | `mrpt/gpu/tests/device/nevpt2_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_cubic_product_device.rs`: `nevpt2_sc_cubic_product_device_fd.json`'s quantities at its point with the core and virtual orbital energies 2 hartree further from the active ones (`SPREAD`), its lines and multipliers, with PC's product, `pc_hessian_product` at the raised floor 1e-3 (a real mode of Srs and of Sij and two of Sir dropped), in its place, every class's dropped count the point's at every rung | `mrpt/gpu/tests/device/nevpt2_pc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_sc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_product_device.rs`: per line (seeds 52331 and 52332; (ḣ, Ḃ, {ċ_r}) and (0, 0, {ċ_r}), ḣ and Ḃ `nevpt2_sc_cubic_product_device`'s whole line's, each ċ_r a unit singlet plus 0.3 of the other root, raw), the five-point difference at h = 2⁻¹⁰ of the raw first tangent's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ, whole, along the line at the inputs moved by s along it straight (E\[W\]'s by `qd_adjoint_tangent`, Φ^SA's by the odd stencil over `zc::adjoint`, Ẋ and Ȧ by `source_tangent`); the nine-point third difference of E\[W\] + Φ^SA along the straight line at h₃ = 2⁻⁷ and at 2h₃; and E\[W\] and Φ^SA at the point, their guard; at `nevpt2_sc_cubic_product_device`'s point and z with a second orthonormal seeded singlet root, weights (0.6, 0.4) and a seeded symmetric W (seed 5273), tr W ≠ 0 | `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_sc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_cubic_product_device.rs`: per line (seeds 52231 and 52232; (ḣ, Ḃ, ċ) and (0, 0, ċ), ḣ and Ḃ symmetric and of unit norm, ċ a unit singlet orthogonal to the root plus 0.3 c), the five-point difference at h = 2⁻¹⁰ of `sc_hessian_product`'s ḣ̄, Λ̇, ẏ, Ẋ and Ȧ, whole, along the line at the inputs moved by s along it, taken at ĉ = (c + s ċ) / λ along (ḣ, Ḃ, ċ / λ) with ẏ over λ, λ = |c + s ċ|; the nine-point third difference of E_corr + Φ at (h + s ḣ, B + s Ḃ, ĉ(s)) at h₃ = 2⁻⁷ and at 2h₃; and E_corr and Φ at the point, their guard; at a seeded point off stationarity (`COUNTS`, all-electron, CAS(4,4) of four electrons, h with a diagonal of orbital energies under noise of 0.05, B of order 0.1, the root a seeded unit singlet) and fixed multipliers z (seed 5253) | `mrpt/gpu/tests/device/nevpt2_sc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_hvp_device.rs`: the five-point difference of SC's class bars (`class_energy_adjoint`'s, every field and Λ) contracted with a fixed random unit weight (seed 3345), along two random directions moving every `EnergyInputs` field and B, and Sijrs's also along the first's orbital energies alone and its B alone: of Sijrs, Sijr, Srsi, Srs and Sij at h = 2⁻¹⁰ and of Sr and Sir at h / 256 on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations; of Sr, Si and Sir at h / 16 on the DF-RHF CAS(8,8), mixed the same way; of Srs and Sij at h on CAS(4,4) with dm1 scaled to two active electrons and two active holes; and the class energy and the contraction there, its guard; and the nine-point second difference at 2h of the eight class energies' sum along each of the two directions on the mixed CAS(8,8), halved, with that sum there its guard (`cas88_mixed/walk`) | `mrpt/gpu/tests/device/nevpt2_sc_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_hvp_empty_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_hvp_empty_device.rs`: the nine-point second difference at k = 2⁻⁸, halved, of SC's Si class energy along `nevpt2_sc_hvp_device.rs`'s first random direction (seed 33451) on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations, where every Si perturber is empty; and the eight class energies' sum there, its guard (`cas44_casscf_mixed/Si`) | `mrpt/gpu/tests/device/nevpt2_sc_hvp_empty_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_hvp_empty_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_second_device.rs`: per class (Sijrs, Sijr, Srsi, Srs and Sij on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations; Sr, Si and Sir on its DF-RHF CAS(8,8), mixed the same way; Srs and Sij also on CAS(4,4) with dm1 scaled to two active electrons and two active holes), the five-point difference at h = 2⁻¹² of `sc_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with a fixed random unit weight (seed 5203), ẋ and ẍ the random directions of seeds 52031 and 52032 moving every `EnergyInputs` field and B (`tangent`); the nine-point third difference of the class energy along ẋ at each class's step h₃ (2⁻⁹, Srs at two active electrons 2⁻⁶) and at 2h₃ (`third`); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_sc_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_second_device.rs`: per class (Sijr, Srsi, Srs and Sij on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations, no mode dropped), the five-point difference at h = 2⁻²⁰ of `pc_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, the kept span's rotation off, contracted with a fixed random unit weight (seed 5212), ẋ and ẍ the random directions of seeds 52121 and 52122 moving every `EnergyInputs` field and B (`tangent`); the nine-point third difference of the class energy along ẋ with its RDM fields scaled by 2⁻⁶, at each class's step h₃ (Sijr and Srsi 2⁻⁶, Srs 2⁻¹⁰, Sij 2⁻¹¹) and at 2h₃ (`third`); for Sir, Sr and Si, which drop their null modes, the same five-point difference with the kept span's rotation taken along ẋ and ẍ with their RDM fields zero (`tangent`); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_second_span_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_second_span_device.rs`: per class with a solve on `nevpt2_pc_hvp_walk_device.rs`'s point (N₂ cc-pVDZ DF-CASSCF CAS(4,4), its core and virtual orbitals mixed) at that file's raised floor 2e-3 and at the default floor 1e-10, along two lines x + s ẋ + s²/2 ẍ, ẋ and ẍ that file's two directions with the CI moving (seeds 33531 and 33532) in one order and the other, the five-point difference at h = 2⁻¹³ of `pc_hvp`'s product with the kept span's rotation taken at x(s) along ẋ + s ẍ, contracted with `nevpt2_pc_hvp_device.rs`'s fixed random unit weight (seed 3350); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_second_span_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_second_span_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots) at the point `nevpt2_qd_adjoint_device_fd.json` takes (its core and virtual orbitals mixed by a fixed random rotation, B and the `h1e_v` displaced by a fixed random 1e-2), every input host-seeded, and a fixed random symmetric W (seed 5227), the five-point difference at h = 2⁻¹⁸ of `sc_effective_hamiltonian_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with a fixed random direction (seed 5227) over every bar, the handed transition bars and Λ, ẋ and ẍ the random directions of seeds 52271 and 52272 moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B (`tangent`); the nine-point third difference of E[W] = Σ_MN W_MN C_MN along ẋ at h₃ = 2⁻¹⁴ and at 2h₃ (`third`); and E[W] and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_qd_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hvp_empty_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hvp_empty_device.rs`: the nine-point second difference at k = 2⁻⁷, halved, of E[W] = Σ_MN W_MN C_MN, C SC-QD's couplings (`sc_effective_hamiltonian`) and W = v vᵀ, v a fixed random unit vector (seed 40631), along a random direction of B alone (seed 40631's B), every other input held, on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` at its golden point, unmoved, where tuples are empty for both roots; and E[W] there, its guard (`h2co_ccpvdz_sa2/projector`) | `mrpt/gpu/tests/device/nevpt2_qd_hvp_empty_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hvp_empty_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hessian_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs`: under `weights`, the five-point difference at h = 2⁻¹² along the weights' direction ẇ_a alone (a unit vector of two weights from seed 40881, its mean taken off so it sums to 0; h, B and the roots held) of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the shifted weights, fixed multipliers z seeded on the host)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host (seed 40880), Λ against a fixed random weight, X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, and N_r = ⟨γ̄_SA, γ_r⟩ + ⟨c_r, y^c_r⟩ / 2 w_r a root, at `common::water::Sa`'s SA2 (0.5, 0.5) point, its correlated core and virtuals mixed by `MIXED_SEEDS` (h and B carried on the host), in `Sa::gauged`'s fixed gauge (#3988, seeds 40883 and 40884); and every pair walk element's eight class energies, Φ^SA, N and the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hessian_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_fd_device.rs`: under `qd`, the five-point difference at h = 2⁻¹⁴ of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the weights, fixed multipliers z seeded on the host)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host, Λ against a fixed random weight, and X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, along four random directions, two (ḣ, Ḃ, 0), one (0, 0, {u_r}) and one (ḣ, Ḃ, {u_r}), ḣ, Ḃ and each u_r of unit norm, u_r a singlet orthogonal to every root (the raw functional, c_r + s u_r unnormalized), at `common::water::Sa`'s SA2 (0.5, 0.5) point, its correlated core and virtuals mixed by `MIXED_SEEDS` (h and B carried on the host), in `Sa::gauged`'s fixed gauge (#3988: each canonical orbital's and each root's sign read off a fixed random vector, seeds 40910 and 40911); and every pair walk element's eight class energies, Φ^SA and the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_partner_weight_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_partner_weight_device.rs`: under `weights`, the five-point difference at h = 2⁻¹² along the weights' direction ẇ_a alone (a unit vector of two weights from seed 42311, its mean taken off so it sums to 0; h, B and the roots held) of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the shifted weights, `nevpt2_qd_hessian_product_device.rs`'s seeded multipliers z)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host (seed 40880), Λ against a fixed random weight, X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, and N_r = ⟨γ̄_SA, γ_r⟩ + ⟨c_r, y^c_r⟩ / 2 w_r a root, at `common::water::Sa`'s SA2 (0.5, 0.5) point at its canonical C2v orbitals, unmixed (root 0's Sijr tuple empty by symmetry), in `Sa::gauged`'s fixed gauge (#3988, seeds 40883 and 40884); and every pair walk element's eight class energies, Φ^SA, N and Λ's contraction at the point, its guard | `mrpt/gpu/tests/device/nevpt2_qd_partner_weight_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_partner_weight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_pc_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`: under `qd`, `nevpt2_qd_hessian_product_fd_device_fd.json`'s difference at the same point, W, z, directions, samples and step, over PC's pair walk (`pc_effective_hamiltonian_adjoint` at `common::water::SA_PC_FLOOR`, 2e-2) in SC's place, every element's dropped counts asserted the point's at every stencil point; and every pair walk element's eight class energies, Φ^SA, the base adjoint's contractions on fixed weights and the dropped counts, its guard | `mrpt/gpu/tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_pc_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_coupling_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_coupling_hessian_product_fd_device.rs`: under `sc` and `pc`, `nevpt2_qd_hessian_product_fd_device_fd.json`'s and `nevpt2_qd_pc_hessian_product_fd_device_fd.json`'s differences at the same point, z, directions, samples and step, at a coupling's trace-0 W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ), R_P = (0.8, 0.6), R_Q = (−0.6, 0.8), in W = R Rᵀ's place, PC's dropped counts asserted the point's at every stencil point; and each's guard there | `mrpt/gpu/tests/device/nevpt2_qd_coupling_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_coupling_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_tangent_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_tangent_device.rs`: the five-point difference at h = 0.0625, exact on these outputs (each a polynomial of degree at most four in the step), of the contraction of each of `builders_tangent`'s twenty outputs a reader sees (`NAMES`) with a fixed random unit weight (seed 3344), along two random directions each moving h_MO and every B_L by symmetric directions over every orbital and the CI vector by a random one, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, all-electron; and each contraction there, its guard | `mrpt/gpu/tests/device/nevpt2_tangent_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_tangent_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_builders_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_builders_second_device.rs`: the five-point second difference at h = 0.125, exact on these outputs (each a polynomial of degree at most five in the step), of the contraction of each output a reader sees of `builders_tangent` (`NAMES`, the first root alone) and of `qd_builders_tangent` over three roots at weights 0.5 / 0.3 / 0.2 (`qd_names`) with a fixed random unit weight (seed 5206), along two random directions (seeds 52061 and 52062) of unit ḣ, Ḃ and ċ_r and a ẇ of norm one half, at a seeded random point (seed 52060: h_MO and B_MO symmetric with elements of order one, three orthonormal CI vectors, CAS(4,4) with two electrons of each spin, 2 core, 5 virtual and 12 aux functions, all-electron); and the contractions there, its guard (#5206) | `mrpt/gpu/tests/device/nevpt2_builders_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_builders_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_rotation_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_cubic_rotation_device.rs`: the mixed third difference ∂_A ∂_B ∂_C of the module's pairing f(s), the forward one-index transforms and the roots' exponential to third order on the host, over every ordered triple of three coordinates, the eight corners at h = 1/4 and 1/2 by Richardson's (4 D(h) − D(2h)) / 3, exact on f (a polynomial of degree five), at a seeded random point (seed 5213: h_MO and B_MO symmetric with elements of order one, 1 core, 2 active and 3 virtual orbitals and 5 aux functions, seven determinants, one and two orthonormal CI vectors), the coordinates' I^A, unit κ^A and raw ċ^A (seed 52131) and first-order adjoints (seed 52132); and f(0), its guard (#5213) | `mrpt/gpu/tests/device/nevpt2_cubic_rotation_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_rotation_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_functional_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs`: the five-point difference at h = 3.90625e-6 of E[W] = Σ_MN W_MN H_MN, W a fixed random symmetric 2 × 2, over `qd_adjoint::builders` and SC-QD's forward walk (`sc/`) or PC-QD's at a floor of 1e-8 (`pc/`), on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations and the CASCI's two lowest singlets at weights 0.6 and 0.4, all-electron and with the lowest core orbital frozen: SC's along two random directions each moving h_MO and every B_L by symmetric directions and every root by a random one, PC's along the first direction's h_MO and B with the roots held and along each root's normalized curve toward a random singlet direction orthogonal to every root; under `weights/`, each walk's in each weight alone; and the n² elements there, with PC's every dropped count, their guard; every count constant over the stencil | `mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_functional_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_lagrangian_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the single-state NEVPT2 Lagrangian L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩ (`src/testing/water.rs`'s `Moved`), its multipliers `lagrangian::Tenants::lagrangian`'s at the point and held, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations and canonicalized over f at the root's γ, SC (`sc`) and PC at a floor of 1e-5 (`pc`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35080), and along (c + t d) / ‖c + t d‖, d a random unit singlet direction orthogonal to the root (seed 35081), L's difference and each term's; and L and E_corr there, their guard | `mrpt/gpu/tests/device/nevpt2_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_coupling_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs`: the five-point difference at h = 2⁻¹² of h_PQ's Lagrangian, the QD-NEVPT2 Lagrangian at W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) of trace 0 (`src/testing/water.rs`'s `QdMoved`), at each pair (P, Q) of the three QD states, P < Q, R H_eff's eigenvectors from `nevpt2::state`'s QD energy at the point (the contraction's own, PC at floor 0), over the roots signed largest component positive and each column of R likewise, its multipliers `nevpt2::nac::numerator`'s at the point and held, on `src/testing/water.rs`'s state-averaged water (`Sa`) at SA3 of equal weights (1/3 each, every pair a ζ pair) (`sa3_equal_sc_01` … `sa3_equal_pc_12`, the pair's indices last), PC walked at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 33321), along each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random unit singlet direction orthogonal to every root (seed 33322 + r), and along each root pair's rotation (cos t, sin t), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩); and L and E[W^PQ] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_coupling_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the QD-NEVPT2 Lagrangian L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩ (`src/testing/water.rs`'s `QdMoved`), its multipliers `lagrangian::Tenants::qd_lagrangian`'s at the point and held, at a seeded symmetric W of trace 1 (seed 35330) over the roots signed largest component positive, on `src/testing/water.rs`'s state-averaged water (`Sa`: `casscf_fock.json`'s geometry, CAS(4,4), converged in the test, core and virtuals canonicalized over f^SA) at SA2 (0.5, 0.5) (`sa2_sc`, `sa2_pc`) and SA3 (0.5, 0.3, 0.2) (`sa3_sc`, `sa3_pc`), PC at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35331), along each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random unit singlet direction orthogonal to every root (seed 35332 + r), and along each root pair's rotation (cos t, sin t), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩); and L and E[W] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_lagrangian_dynamic_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the dynamically weighted QD-NEVPT2 Lagrangian with the weights moving with the roots, L = E[W] + Z · g_SA(w) + Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA(w)⟩ at w = w(E) of the roots' energies at each point (`src/testing/water.rs`'s `QdMoved::lagrangian_dynamic`), its multipliers `lagrangian::Tenants::qd_lagrangian_dynamic`'s at the point and held, at a seeded symmetric W of trace 1 (seed 35330) over the roots signed largest component positive, on `src/testing/water.rs`'s state-averaged water converged at its own dynamic weights (`Sa::dynamic`: `casscf_fock.json`'s geometry, CAS(4,4), three roots at β = 3 Eh⁻¹, converged in the test, core and virtuals canonicalized over f^SA) (`sa3_sc`, `sa3_pc`), PC at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35331), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩), first at the dynamic multipliers, then, the control, at `Tenants::qd_lagrangian`'s fixed-weight ones; and L and E[W] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_lagrangian_dynamic_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_zc_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_zc_device.rs`: the five-point difference at h = 2⁻¹⁰ of Φ = ⟨z, f(γ_SA)⟩ (`zc::adjoint`) at a fixed random symmetric z over the inactive pairs, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, at the CASCI's lowest root alone (`adjoint/roots1`) and its three lowest singlets at weights 0.5, 0.3 and 0.2 (`adjoint/roots3`), along two random directions each moving h_MO and every B_L by symmetric directions and every root by a random one, and along C → C (1 + θ) for one random θ, h_MO and B_MO moved in the MO basis, Φ their guard; and at the three roots' point with the core and virtuals canonicalized over f, z = `zc::multipliers` of a random antisymmetric A and the canonical ε, the difference along each inactive pair's rotation exp(κ_pq) (`stationarity/roots3`), z on those pairs its guard | `mrpt/gpu/tests/device/nevpt2_zc_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_zc_device::writes_the_difference_references --test-threads=1` |
| `sa_water_{sa2,sa3,sa3_unequal,sa3_beta3}_{c,ci}.npy` | `src/testing/water.rs`'s `Sa` (#3899), which every case over the state-averaged water starts its solve from and solves again under its convergence assert: `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4), all-electron, from its one-root orbitals with the correlated core and virtuals mixed by `MIXED_SEEDS`' rotations, the state average at (0.5, 0.5), (1/3, 1/3, 1/3), (0.5, 0.3, 0.2) and the dynamic weights at β = 3 Eh⁻¹ over three roots (`SA_POINTS`), converged to |g| < 1e-11 (`SA_POINT_TOL_GRAD`): `_c` the solve's C before the canonicalization (`n_ao × n_mo`), `_ci` its roots (`dim × roots`); `tests/device/sa_points_device.rs`'s slow case solves the equal-weight SA3 in full against its point | `tests/device/sa_points_device.rs`'s `writes_the_sa_points`, under `src/testing/fd.rs`'s guard: `FB_WRITE_FD_REFERENCES=1 cargo test --locked -p fb-mcscf --test device -- --include-ignored --exact sa_points_device::writes_the_sa_points --test-threads=1` |
| `coupled_{water_cs,decapentaene}{_c.npy,_ci.npy,.json}` | `tests/device/coupled_device.rs`: the points the coupled solve and the block solve take, C (`n_ao × n_mo`, the tree's AO order), the roots (`dim × roots`, the full layout) and the run's `casscf.json` (the roots' energies, the weights and the space): this tree's SA-CASSCF at equal weights, the skew water's SA(3)-CAS(4,4) and decapentaene's SA(2)-CAS(10,10) over its π space, cc-pVDZ / cc-pVDZ-JKFIT, converged to \|g\| < 1e-8 | `target/release/free-breakfast mcscf/gpu/tests/data/coupled_<case>.toml`, which writes `.temp/coupled_<case>/`; its `casscf_orbitals.npy`, `casscf_ci.npy` and `casscf.json` are these files, renamed `coupled_<case>_c.npy`, `_ci.npy` and `.json` |
| `nevpt2_points/<stem>_{c,ci}.npy` | `mrpt/gpu/tests/device/nevpt2_reference/`'s `casscf` (#3904), which every `Reference::Casscf` of `nevpt2_device.rs`, `nevpt2_qd_device.rs`, `nevpt2_coupling_device.rs`, `nevpt2_gradient_device.rs` and `nevpt2_open_shell_device.rs` starts its solve from (and `nevpt2_cubic_qd_unequal_point_device.rs`' and `nevpt2_cubic_qd_equal_point_device.rs`' QD points, from `scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2`, each its solve at its weights to `water::SA_POINT_TOL_GRAD` from it and the set's digest of it its guard) and solves again to `conv_tol` 1e-12 and `conv_tol_grad` 1e-9, the solve's own convergence its check: each reference's DF-CASSCF over its system (`System::scf`'s row or `System::start`'s case, the orbitals `System::active` named) at its weights or dynamic weights, solved from the system's start to \|g\| < 1e-11 (`POINT_TOL_GRAD`): `_c` the solve's C before the canonicalization (`n_ao × n_ao`), `_ci` its roots (`dim × roots`), the stem `Ask::point`'s (the system's name, core, active orbitals, electrons of each spin, named orbitals, and the weights or the roots and β) | the harness's cases themselves, under `src/testing/fd.rs`'s guard, which solve from the start and write their point: `FB_WRITE_FD_REFERENCES=1 FREE_BREAKFAST_FAST_TESTS=0 cargo test --locked -p fb-mrpt --test device -- --include-ignored nevpt2_device:: nevpt2_qd_device:: nevpt2_coupling_device:: nevpt2_gradient_device:: nevpt2_open_shell_device:: --test-threads=1`; the QD point's start by `nevpt2_cubic_qd_unequal_point_device.rs`' `writes_the_start`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_point_device::writes_the_start --test-threads=1` |
| `nevpt2_cubic_point/b.json`, `nevpt2_cubic_point/b_sc.npy`, `nevpt2_cubic_point/b_sc_error_bar.npy`, `nevpt2_cubic_point/b_pc.npy`, `nevpt2_cubic_point/b_pc_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/b.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_b_device.rs`: the harness's b^A = D_A L_x at one root at `point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`), the Richardson value R(h) of L_x's central differences at h, 2h and 4h along each Cartesian coordinate, h = 2⁻¹³ bohr, `n_param × 3 n_atom` in C order (rows κ_nr in `Pairs`' order, the root's full layout, κ_oo over `b::inactive_pairs`), beside it its error bar, the ladder's spread plus its rounding; SC's array and bar hold the in-irrep rows alone, the rows `b::cross_irrep` names (an a′–a″ rotation, along which SC is not differentiable) zero, while PC's hold every row; `b.json` its manifest (the digests of `point.json` and the four arrays, the provenance, the guard, check (a)'s L_x·v, and the record: the layout, the ladder's ratios and the visible components, and check (a)'s committed five-point differences of `water::Moved::lagrangian`'s L) | `mrpt/gpu/tests/device/nevpt2_cubic_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/b_shares.json`, `nevpt2_cubic_point/b_shares_sc.npy`, `nevpt2_cubic_point/b_shares_sc_error_bar.npy`, `nevpt2_cubic_point/b_shares_pc.npy`, `nevpt2_cubic_point/b_shares_pc_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_b_shares_device.rs`: the harness's b^A apart by L's parts at one root at `point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`): b_n (E_corr + Φ), b_cas (E_cas) and b_z (Z·g, the fixture's own frame, G′_Z + [K(Z), G]), each the Richardson value R(h) of its part of L_x (`b::Evaluated::parts`) on b^A's ladder (h, 2h, 4h along each Cartesian coordinate, h = 2⁻¹³ bohr), `3 × n_param × 3 n_atom` in C order (the parts n, cas, z; the rows as `b.json`'s), beside it its error bar, the ladder's spread plus 1.5 ε / h; SC's keep the in-irrep rows alone, as `b_sc.npy` does; the three sum to `b_<scheme>.npy`; `b_shares.json` its manifest (the digests of `point.json`, `b.json`, `b_{sc,pc}.npy` and the four arrays, the provenance, the guard, each part of L_x at 2h along a seeded direction on a seeded parameter direction, and the record: the layout, each part's ratios and visible components, the CP-CASSCF columns' unreduced residuals check (a) holds b_cas to, and the sum's offsets) | `mrpt/gpu/tests/device/nevpt2_cubic_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_b.json`, `nevpt2_cubic_point/doublet_b_{sc,pc}.npy`, `nevpt2_cubic_point/doublet_b_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/b.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_device.rs`: `b.json`'s set at `doublet_point.json`'s point, its layouts, guard and record; check (a)'s directions' root part at S = ½ (`common::singlet`); under SC `b::cross_irrep`'s rows zeroed, the root's over the other irrep's determinants among them, and every coordinate line its in-plane part (`total::in_plane`), the point Cs with an a″ orbital active | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_b_shares.json`, `nevpt2_cubic_point/doublet_b_shares_{sc,pc}.npy`, `nevpt2_cubic_point/doublet_b_shares_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_shares_device.rs`: `b_shares.json`'s set at `doublet_point.json`'s point over `doublet_b.json`, its layouts, guard and record, on `doublet_b`'s ladder (h = 2⁻¹⁰, under SC the in-plane lines and `b::cross_irrep`'s rows zero) | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_point.json`, `nevpt2_cubic_point/doublet_point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/point.rs`'s `DOUBLET` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_point_device.rs`: the harness's one-root point at the doublet, `scf.json`'s `water_cation_skew_sto3g` CAS(5,4) at N_α = 3, N_β = 2, solved from `nevpt2_points/scf_water_cation_skew_sto3g_core2_cas4_3a2b_w1` and gauged, gated at a minimum (the coupled orbital-CI Hessian's least eigenvalue over 1e-4, recorded); `point.json`'s layout, guard and difference, every later doublet set lists `doublet_point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_skeleton.json`, `nevpt2_cubic_point/doublet_skeleton_{adjoint,relaxed,relaxed_moved,root,root_moved}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/skeleton.rs` (`Grid::along`) and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_skeleton_device.rs`: `skeleton.json`'s five functionals at `doublet_point.json`'s point, SC and PC, along five triples alone, not the tensor: over the straight set's seeded a, b, c (seeds 52270–52272) and v, `nevpt2_cubic/directional.json`'s `doublet_<sc|pc>` direction, under SC each in the molecule's plane, the rows (a, a, a), (a, a, b), (a, b, c), (a, b, v), (b, c, v); each `[5][rows]` C order (R(h), its bar \|R(h) − R(2h)\| + 1.375 σ / h³, D(h), D(2h), D(4h)), h = 2⁻¹² bohr for `adjoint` and 2⁻⁷ for the others; `doublet_skeleton.json` its manifest (`doublet_point.json`, `directional.json` and the ten arrays' SHA-256s; the provenance; the guard, each functional at R₀; the record, each array's h, σ, ratio check and visible rows, the lines and the generator's check of the functionals' sum against the point's NEVPT2 gradient along a and b) | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_skeleton_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_straight.json`, `nevpt2_cubic_point/doublet_straight_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_straight_device.rs`: `straight.json`'s set at `doublet_point.json`'s point, its seeds, triples, columns, guard and record, h = 2⁻¹⁶ under SC and 2⁻¹⁴ under PC; under SC the lines in the molecule's plane, the point Cs with an a″ orbital active | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_straight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_responses.json`, `nevpt2_cubic_point/doublet_responses_zx_{sc,pc}.npy`, `nevpt2_cubic_point/doublet_responses_zcx_from_b_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_responses_device.rs`: `responses.json`'s set at `doublet_point.json`'s point over `doublet_b.json` and `doublet_zc.json`, its layouts, guard and record; the solve's space the root's S = ½ states off the root, under SC the in-irrep pairs and the root's irrep's determinants alone | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_responses_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_multiplier.json`, `nevpt2_cubic_point/doublet_multiplier_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_multiplier_device.rs`: `multiplier.json`'s set at `doublet_point.json`'s point over `doublet_responses.json` and `doublet_zc.json` (λ^C from `doublet_responses_zx_<scheme>.npy` and `doublet_zcx_<scheme>.npy`), its layout, guard and record, h = 2⁻⁹ bohr under both; under SC the straight set's directions in the molecule's plane | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_third.json`, `nevpt2_cubic_point/doublet_third_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_third_device.rs`: `third.json`'s set at `doublet_point.json`'s point, its layout, guard and record, h = 2⁻⁹ bohr (at 2⁻⁸ SC's E_corr ladder leaves 4, ratio 9.0), each row's ratio checked where its spread resolves; under SC the straight set's directions in the molecule's plane, x^d's κ across the irreps asserted zero | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_total.json`, `nevpt2_cubic_point/doublet_total_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_total_device.rs`: `total.json`'s set at `doublet_point.json`'s point over `doublet_responses.json` and `doublet_zc.json` (λ^d from `doublet_responses_zx_<scheme>.npy` and `doublet_zcx_<scheme>.npy`), its layout, guard and record, h = 2⁻⁹ bohr for L and for the term, v `nevpt2_cubic/directional.json`'s `doublet_<scheme>` (under SC its in-plane part), against aᵀ R(v) b of `nevpt2_cubic/directional_doublet_<scheme>.npy`; under SC the straight set's directions in the molecule's plane, x^d's κ across the irreps asserted zero; the record's visibilities the doublet's sets' arrays, `doublet_b_shares_<scheme>[1]` (b_cas, at one root the CP residual) named invisible | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_total_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/doublet_zc.json`, `nevpt2_cubic_point/doublet_zcx_{sc,pc}.npy`, `nevpt2_cubic_point/doublet_zc_ladder_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_doublet_zc_device.rs`: `zc.json`'s set at `doublet_point.json`'s point, its layouts, guard and record, h = 2⁻¹² under both; under SC each coordinate's line is its in-plane part (`total::in_plane`), the point Cs with an a″ orbital active | `mrpt/gpu/tests/device/nevpt2_cubic_doublet_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_doublet_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/multiplier.json`, `nevpt2_cubic_point/multiplier_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_device.rs`: the NEVPT2 cubic harness's multiplier term Σ_(AB|C) λ^C·D_AB g (`docs/nevpt2_cubic.md`, eq. cubic) at `point.json`'s point, SC and PC: D_ab g the Richardson mixed second central difference along (a, x^a) and (b, x^b) of g = (g_orb in the moved orbitals' own frame, g_ci, f = F^I + F^A) at `Point::inputs_at`, at h, 2h and 4h, contracted with λ^C = ((Z, z)^C from `responses_zx_<scheme>.npy`, z^c,C from `zcx_<scheme>.npy`) along the straight set's directions and triples (seeds 52270, 52271, 52272; under SC in the molecule's plane); each row `[value, error, difference_error, cas, cas_error, f, f_error, ratio, d_h, d_2h, d_4h]`, `[3 triples][11]` C order, the g_cas share (Z·g_orb + z·g_ci) and the f share (⟨z^c, f⟩) apart, each error bar the ladder's spread plus 1.5 σ / h² plus the multipliers' bars through |R_ab g| (`difference_error` the sum's without them); h = 2⁻⁹ bohr; `multiplier.json` its manifest (`point.json`, `responses.json`, `zc.json`, the four multiplier arrays and the two above by SHA-256; the provenance; the guard, the point's own multiplier term along the pair (0, 1), each share; the record, the step, each row's visibility over both bars and the path's first difference over its bar along each direction) | `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/point.json`, `nevpt2_cubic_point/point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/point.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_point_device.rs`: the NEVPT2 cubic harness's physical point, `scf.json`'s `h2o_skew_ccpvdz` CAS(4,4) over [2, 3, 5, 6], one root, solved from `nevpt2_points/`' committed start and gauged; `point.json` its manifest (`common::nevpt2_cubic::Manifest`: the inputs' SHA-256s, the geometry, the start's C and root, the two sets' documents and `point_fd.npy`; the provenance; the guard, E_cas, E_corr under SC and PC, ‖g‖, the Lagrangians' residuals and t_A's projections on fixed random weights), `point_fd.npy` the five-point central difference of `Point::inputs_at` along two seeded directions (d, x^d), h_MO, B_MO in the gauge and the root stacked (`2 × (n_mo² + n_aux n_mo² + dim)`, C order), which t_A is held to; every later set of the harness lists `point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_point.json`, `nevpt2_cubic_point/qd_unequal_point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/point.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_point_device.rs`: the NEVPT2 cubic harness's SA-3 QD point at fixed unequal weights (0.5, 0.3, 0.2), `scf.json`'s `h2co_skew_ccpvdz` CAS(4,3), solved from `nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2` and gauged; `qd_unequal_point.json` its manifest (the inputs' SHA-256s, the start's among them; the provenance; the guard, the weights, the roots' energies, ‖g_SA‖, the CP columns' largest residual and t_A's projections on fixed random weights, and SC's and PC's H_eff, its eigenvalues, state P and its smallest gap, L[W^P] at the point, the Z-vector's residual, state P's gradient and PC's dropped counts at `point::PC_FLOOR`; the record H_eff's vectors, τ and the five-point difference of L[W^P]'s terms along two seeded parameter directions at 2⁻¹⁴, which its stationarity is held to), `qd_unequal_point_fd.npy` the five-point central difference of `Point::inputs_at` along the one-root point's two seeded directions (d, x^d), h_MO, B_MO in the gauge over its rows p ≤ q and the three roots stacked (`2 × (n_mo² + n_aux n_mo (n_mo + 1) / 2 + 3 dim)`, C order), which t_A is held to; every later `qd_unequal_*` set lists `qd_unequal_point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_b.json`, `nevpt2_cubic_point/qd_equal_b_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_b_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_b_device.rs`: `qd_unequal_b.json`'s set at `qd_equal_point.json`'s point, its layouts, steps along the coordinates, guard and check (a), the rows' third block the three equal-weight rotations θ_sr (the record's `theta_rows`, b^A_θ for ζ^A), each of L's terms along v at its own step there (E_cas 2⁻⁹, E_corr 2⁻¹⁵, the rest 2⁻¹¹) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_b.json`, `nevpt2_cubic_point/qd_doublet_b_sc.npy`, `nevpt2_cubic_point/qd_doublet_b_sc_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_b_device.rs`: `qd_equal_b.json`'s set at `qd_doublet_point.json`'s point, SC alone, its layouts, steps along v, guard and check (a); every line its in-plane part (`qd::b::in_plane`), check (a)'s directions and the array with the rows across the irreps zeroed (`qd::b::cross_irrep`, the record's `cross_irrep_rows`), each coordinate's h by `qd_unequal_b`'s width rule from 2⁻¹⁰ | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_b_shares.json`, `nevpt2_cubic_point/qd_doublet_b_shares_sc.npy`, `nevpt2_cubic_point/qd_doublet_b_shares_sc_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_b_shares_device.rs`: `qd_equal_b_shares.json`'s set at `qd_doublet_point.json`'s point, SC alone, on `qd_doublet_b.json`'s ladder, in-plane lines and steps along v, check (a)'s directions and every part with the rows across the irreps zeroed (`qd::b::cross_irrep`, the record's `cross_irrep_rows`) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_couplings.json`, `nevpt2_cubic_point/qd_doublet_couplings_{second,first}_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/couplings.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_couplings_device.rs`: `qd_unequal_couplings.json`'s set at `qd_doublet_point.json`'s point over its `Over`, SC alone, a, b and c the seeds' in-plane parts (Cs), a step skipped while a corner reaches past 6.25e-3 bohr (the record's `reach`; h = 2⁻¹⁰ for both orders), the guard the roots' energies and SC's H_eff; h^AB_PQ's six bars past 1e-7 named in the record's `over` | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_couplings_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_couplings_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_multiplier.json`, `nevpt2_cubic_point/qd_doublet_multiplier_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_multiplier_device.rs`: `qd_equal_multiplier.json`'s set at `qd_doublet_point.json`'s point, SC alone, over `qd_doublet_responses.json` and `qd_doublet_zc.json`, a, b and c the seeds' in-plane parts, the step the largest 2⁻ⁿ from 2⁻⁹ whose every corner R₀ ± 4h (a ± b) stays within 6.25e-3 bohr (2⁻¹⁰, the record's `reach`) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_point.json`, `nevpt2_cubic_point/qd_doublet_point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/point.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_point_device.rs`: the harness's SA-3 of doublets (`qd::point::DOUBLET_SA3`), the skew water cation CAS(5,4) at N_α = 3, N_β = 2 in STO-3G at equal weights, solved on from `nevpt2_points/scf_water_cation_skew_sto3g_core2_cas4_3a2b_w0.3333-0.3333-0.3333` and gauged, gated at a minimum (the coupled orbital-CI Hessian of E_SA's least eigenvalue over 1e-4, recorded); `qd_equal_point.json`'s layouts, guard and record, SC's alone, the difference along the seeded directions' in-plane parts and the stationarity along parameter directions with their rows across the irreps zeroed; every later `qd_doublet_*` set lists `qd_doublet_point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_responses.json`, `nevpt2_cubic_point/qd_doublet_responses_{zx,zcx_from_b,zetax}_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_responses_device.rs`: `qd_equal_responses.json`'s set at `qd_doublet_point.json`'s point, SC alone, over `qd_doublet_b.json` and `qd_doublet_zc.json`, the solve's space κ_nr's in-irrep pairs and each root's S = ½ states from its own irrep's determinants alone (`qd::responses::basis`, `qd::b::cross_irrep`, the record's `cross_irrep_rows`) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_responses_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_skeleton.json`, `nevpt2_cubic_point/qd_doublet_skeleton_{adjoint,relaxed,relaxed_moved,root,root_moved}_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/skeleton.rs` (`Grid::along`) and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_skeleton_device.rs`: `qd_unequal_skeleton.json`'s set at `qd_doublet_point.json`'s point, SC alone, its functionals over the doublets' spin-summed RDMs, rows, steps (h = 2⁻¹¹ bohr for `adjoint`, 2⁻⁷ for the others), layouts, ladder checks, check (a) and guard, the pairs' coefficient ζ_sr alone, a, b, c and v (`nevpt2_cubic/directional.json`'s `qd_doublet_sc`) their in-plane parts (Cs); `qd_doublet_point.json`'s SHA-256 among the inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_skeleton_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_straight.json`, `nevpt2_cubic_point/qd_doublet_straight_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_straight_device.rs`: `qd_equal_straight.json`'s set at `qd_doublet_point.json`'s point, SC alone, its columns, steps (every 4h under 6.25e-3 bohr), check (a) and guard, a, b and c the seeds' in-plane parts (Cs) and each line's parts across the irreps zeroed (`qd::straight::across`, under 1e-10 of its largest); `qd_doublet_straight.json` the manifest (`qd_doublet_point.json`'s SHA-256 among the inputs; the guard, E^corr[W^P] under SC) and the record, each triple's h and w | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_straight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_third.json`, `nevpt2_cubic_point/qd_doublet_third_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_third_device.rs`: `qd_equal_third.json`'s set at `qd_doublet_point.json`'s point, SC alone, a, b and c the seeds' in-plane parts (each raw line and x^d across the irreps under 1e-10 of their largest), every corner R₀ ± 4h u within 6.25e-3 bohr (each term at 2⁻¹¹), L and E^corr also under `qd_unequal_b`'s width rule from 2⁻¹⁰; rows at or under ten bars named in the record's `under_ten_bars` | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_total.json`, `nevpt2_cubic_point/qd_doublet_total_sc.npy`, `nevpt2_cubic_point/qd_doublet_total_couplings_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_total_device.rs`: `qd_equal_total.json`'s set at `qd_doublet_point.json`'s point, SC alone, against `nevpt2_cubic/directional.json`'s `qd_doublet_sc`, a, b, c and v their in-plane parts, every corner within 6.25e-3 bohr (L's parts and E^corr at 2⁻¹¹, the multiplier term at 2⁻¹⁰, the couplings along v from the largest step at or under `qd_doublet_couplings`' within it); the record's rows name eq. qd3's terms invisible (within ten of the bar L's rounding sets at 2⁻¹¹) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_total_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_doublet_zc.json`, `nevpt2_cubic_point/qd_doublet_zcx_sc.npy`, `nevpt2_cubic_point/qd_doublet_zc_ladder_sc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_zc_device.rs`: `qd_equal_zc.json`'s set at `qd_doublet_point.json`'s point, SC alone, each coordinate's line its in-plane part, its layouts, guard and record, the ladder at 2⁻¹⁰ with 4h under w / 2 along every line | `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_doublet_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_b.json`, `nevpt2_cubic_point/qd_dynamic_b_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_b_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b.rs`, `mrpt/gpu/tests/common/nevpt2_cubic/qd/lx.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_b_device.rs`: `qd_equal_b.json`'s set at `qd_dynamic_point.json`'s point, b^A of L = Ẽ(x, ω) + z·Σ ω_r g_r + μ·(ω − w(E)) with μ held at the point's and ω riding as w + s ẇ^A, the rows `lx::n_param_dynamic`'s, the ω rows last (the record's `omega_rows`, b^A_ω = −μ^A), each of L's seven terms along v at its own step there (SC: E_cas 2⁻⁹, E_corr 2⁻¹⁵ along 56071 and 2⁻¹⁷ along 56074; PC: E_cas 2⁻¹⁰, E_corr 2⁻¹⁵; the rest 2⁻¹¹) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_b_shares.json`, `nevpt2_cubic_point/qd_dynamic_b_shares_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_b_shares_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_b_shares_device.rs`: `qd_unequal_b_shares.json`'s set at `qd_dynamic_point.json`'s point on `qd_dynamic_b.json`'s ladder and steps, five parts (`b_shares::PARTS_DYNAMIC`: the four, then the weights' term μ·(ω − w(E))) over `lx::n_param_dynamic`'s rows, `[5][n_param][3 n_atom]` C order, check (a) over L's seven terms, the parts' sum against the committed b^A within its bar plus the parts' own | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_couplings.json`, `nevpt2_cubic_point/qd_dynamic_couplings_{second,first,control,row_second,row_first}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/couplings.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_couplings_device.rs` (the unequal set's code at this point): `qd_unequal_couplings.json`'s set at `qd_dynamic_point.json`'s point, its layouts, steps, σ, guard and record, every re-solve at its own dynamic weights w(E) (β = 3, the weights following R) and check (a) against each pair's dynamic Lagrangian's numerator (`Tenants::qd_lagrangian_dynamic`) and state P's dynamic QD-NEVPT2 gradient; `_control_` h^AB_PQ's ladders (the `_second_` layout) at each contraction's `h_second` with the weights held at R₀'s, the record's `control` its step, σ and largest separation from h^AB_PQ in the two bars' sum; `_row_` what eq. qd3 needs along (e, e, v), e the unit Cartesian of coordinate 2 and v `directional.json`'s `qd_dynamic_<sc\|pc>` direction: h^AB_PQ's ladders over (e, e) and (e, v), the first difference of W^PQ's analytic numerator (`[3 rungs][2][n]`), and every pair's h^A along e and v (`[3 rungs][2][n][n]`), the record's `row` its steps, σ and check (a) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_couplings_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_couplings_device::writes_the_difference_references --test-threads=1`; the `_row_` files alone, the others untouched, by the same command at `appends_the_row` |
| `nevpt2_cubic_point/qd_dynamic_multiplier.json`, `nevpt2_cubic_point/qd_dynamic_multiplier_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_multiplier_device.rs`: `qd_unequal_multiplier.json`'s set at `qd_dynamic_point.json`'s point, g's rows at each corner's ω and the weights' constraint ω − w(E) after the pairs', λ^d from `qd_dynamic_responses.json`'s (Z, {z_r}, Θ)^C and μ^C and `qd_dynamic_zc.json`'s z^c,C; the record each triple's weights' part | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_point.json`, `nevpt2_cubic_point/qd_dynamic_point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/point.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_point_device.rs`: the harness's SA-3 QD point at dynamic weights, `dynamic_weights_beta = 3` (`qd::point::DYNAMIC`), the unequal point's case, solved on from its start `nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2` at its own dynamic weights w(E) and gauged, the CP columns the dynamically weighted CP's (`reference_point::Physical::run_dynamic`); `qd_unequal_point.json`'s layouts, guard and record, the weights w(E) within 3e-9 and ẇ's projections in the guard, the record's β, each root's dE_s/dx (`total`), ẇ^x and each state's mix v = ρ + q + u; every later `qd_dynamic_*` set lists `qd_dynamic_point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_responses.json`, `nevpt2_cubic_point/qd_dynamic_responses_zx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_responses_zcx_from_b_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_responses_mu_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_responses_device.rs`: `qd_unequal_responses.json`'s set at `qd_dynamic_point.json`'s point, the solve on Jᵀ = A_SAᵀ + G W′ᵀ Gᵀ dense on the host from `qd_dynamic_b.json`'s b^A (its ω rows ṗ^A + z·D_A g) and `qd_dynamic_zc.json`'s z^c,A, `qd_dynamic_responses_mu_<sc|pc>.npy` μ^A by eq. muA, its bar and its value with z^A·g_r dropped (`[3][3 n_atom][roots]`); the guard adds ‖J⁻ᵀ‖ and μ^A on seeded weights, and the record each root's first difference of E_r along check (c)'s directions (`check_g`, `[direction][root]`) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_responses_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_b_shares.json`, `nevpt2_cubic_point/qd_equal_b_shares_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_b_shares_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_b_shares_device.rs`: `qd_unequal_b_shares.json`'s set at `qd_equal_point.json`'s point, on `qd_equal_b.json`'s ladder and steps along v (E_cas 2⁻⁹, E_corr 2⁻¹⁵, the rest 2⁻¹¹), the rows' third block the equal pairs' θ, the pairs' part Σ ζ_sr ⟨c_s\|H\|c_r⟩ alone; the record also each part's largest θ-row share and bar | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_skeleton.json`, `nevpt2_cubic_point/qd_equal_skeleton_{adjoint,relaxed,relaxed_moved,root,root_moved}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/skeleton.rs` (`Grid::along`) and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_skeleton_device.rs`: `qd_unequal_skeleton.json`'s set at `qd_equal_point.json`'s point, its functionals, rows, steps (h = 2⁻¹¹ bohr for `adjoint`, 2⁻⁷ for the others), layouts, ladder checks, check (a) and guard, the pairs' coefficient ζ_sr alone (no pair rotates), v `nevpt2_cubic/directional.json`'s `qd_equal_<sc\|pc>` direction, whole under SC (C₁); `qd_equal_point.json`'s SHA-256 among the inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_skeleton_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_straight.json`, `nevpt2_cubic_point/qd_equal_straight_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_straight_device.rs`: `qd_unequal_straight.json`'s set at `qd_equal_point.json`'s point, its columns, steps, check (a) and guard, each line's roots' part carrying the equal pairs' rotation θ (2⁻¹⁶ to 2⁻¹⁴ under SC, 2⁻¹⁴ under PC); `qd_equal_straight.json` the manifest (`qd_equal_point.json`'s SHA-256 among the inputs; the guard, E^corr[W^P] under SC and PC) and the record, each triple's h and SC's w | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_straight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_third.json`, `nevpt2_cubic_point/qd_equal_third_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_third_device.rs`: `qd_unequal_third.json`'s set at `qd_equal_point.json`'s point, its terms, array, check (a) and guard, E_ρ at 3·2⁻¹⁰ bohr and the other CAS terms and ⟨z^c, f^SA⟩ at 3·2⁻⁹, L and E^corr at its steps, the pairs' terms at ζ_sr alone and each corner's roots carrying the equal pairs' rotation θ^d_sr | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_multiplier.json`, `nevpt2_cubic_point/qd_equal_multiplier_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_multiplier_device.rs`: `qd_unequal_multiplier.json`'s set at `qd_equal_point.json`'s point, its columns, step, guard and check (a), each equal pair's row ⟨c_s\|H\|c_r⟩ under its ζ_sr, λ^d's pairs ζ^d from `qd_equal_responses_zetax_<sc\|pc>.npy` beside `qd_equal_responses_zx_<sc\|pc>.npy` and `qd_equal_zcx_<sc\|pc>.npy`; `qd_equal_multiplier.json` its manifest (`qd_equal_point.json`, `qd_equal_responses.json`, `qd_equal_zc.json`, their arrays and this set's SHA-256s) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_total.json`, `nevpt2_cubic_point/qd_equal_total_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_total_couplings_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_total_device.rs`: `qd_unequal_total.json`'s set at `qd_equal_point.json`'s point, v `directional.json`'s `qd_equal_<sc\|pc>` direction, its rows, couplings along v, steps, bars, check (a) and guard; L's pairs part at ζ_sr alone, each corner's roots carrying the equal pairs' rotation θ^d, and the multiplier term's pairs ζ^d from `qd_equal_responses_zetax_<sc\|pc>.npy` beside `qd_equal_responses_zx_<sc\|pc>.npy` and `qd_equal_zcx_<sc\|pc>.npy`; `qd_equal_total.json` its manifest (the point's, responses', zc's and couplings' manifests and arrays, `directional.json` and the reference's arrays by SHA-256; the guard, L at the point; the record) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_total_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_point.json`, `nevpt2_cubic_point/qd_equal_point_fd.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/point.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_point_device.rs`: the harness's SA-3 QD point at equal weights (⅓, ⅓, ⅓), the unequal point's case, solved on from its start `nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2` at the equal weights and gauged; `qd_unequal_point.json`'s layouts, guard and record, the record's stationarity difference at 2⁻¹⁶, its largest equal-pair rotation \|θ^A_sr\| and each state's ζ; every later `qd_equal_*` set lists `qd_equal_point.json` among its inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_responses.json`, `nevpt2_cubic_point/qd_equal_responses_zx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_responses_zcx_from_b_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_responses_zetax_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_responses_device.rs`: `qd_unequal_responses.json`'s set at `qd_equal_point.json`'s point, from `qd_equal_b.json`'s and `qd_equal_zc.json`'s arrays; no pair rotates, so `_zx_` is (Z, {z_r})^A over (κ_nr, {ξ_r}), its right-hand side carrying Σ ζ^A_sr ∇⟨c_s\|H\|c_r⟩; `_zetax_` ζ^A = −b^A_θsr / (E_s − E_r) from b^A's θ rows, value then bar (`[2][3 n_atom][3]`, the pairs r < s in order); the record also each pair's ∂⟨c_s\|H\|c_r⟩/∂θ_sr against E_s − E_r | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_responses_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_lx.json` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/lx.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_lx_device.rs`: L[W^P]_x at the unequal-weight QD point, SC and PC; the manifest (the inputs' SHA-256s, `qd_unequal_point.json`'s among them; the guard, L's terms at R = 2⁻¹² d along the seeded coordinate 56070, each contraction's) and the record: the five-point differences of L's terms along the seeded parameter directions 56071 and 56074 at 2⁻¹¹, 2⁻¹², 2⁻¹⁴ and 2⁻¹⁵ (`[direction][step][term]`, `QdTerms::all`'s order), each term's step, its ladder estimate and rounding there, and SC's truncation estimate A t⁴ / (30 w³) along 56074, which each term's share is held to | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_lx_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_lx_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_multiplier.json`, `nevpt2_cubic_point/qd_unequal_multiplier_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/multiplier.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_multiplier_device.rs`: the multiplier term Σ_(AB\|C) λ^C·D_AB g at `qd_unequal_point.json`'s point, SC and PC: g term (i)'s constraints row by row (g_SA, each root's w_r · 2 (H − E_r) c_r, each rotating pair's 2 (w_r − w_s) ⟨c_s\|H\|c_r⟩, f^SA; `qd::multiplier::constraints_at`, each root by the one-root probe), its mixed second central difference along the straight set's directions (seeds 52270, 52271, 52272, full directions) at h = 2⁻⁹ bohr, contracted with λ^d from `qd_unequal_responses_zx_<sc\|pc>.npy` and `qd_unequal_zcx_<sc\|pc>.npy`; per triple `multiplier.json`'s eleven columns (`[3 triples][11]` C order: the term and its bar, the bar without the multipliers', the g_cas share and the f share each with its bar, the ratio, D(h), D(2h), D(4h)); `qd_unequal_multiplier.json` its manifest (`qd_unequal_point.json`, `qd_unequal_responses.json`, `qd_unequal_zc.json`, their arrays and this set's SHA-256s; the provenance; the guard, each contraction's own multiplier term along the pair (0, 1), each share; the record, the step, the visibilities and check (a), the path's first difference of g contracted with the point's multipliers and λ^a, over its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_multiplier_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_multiplier_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_b.json`, `nevpt2_cubic_point/qd_unequal_b_{sc,pc}.npy`, `nevpt2_cubic_point/qd_unequal_b_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_b_device.rs`: b^A = D_A L[W^P]_x at the unequal-weight QD point, SC and PC; `qd_unequal_b_<sc|pc>.npy` the Richardson difference R(h) = (4 D(h) − D(2h)) / 3 of L_x at ±k, k = h, 2h, 4h, along each Cartesian coordinate, the inputs moved along (A, x^A) (`lx::n_param × 3 n_atom`, C order, rows as `lx::n_param` lays them), `_error_bar.npy` its bar |R(h) − R(2h)| + 1.5 ε / h, L_x's rounding ε 1e-11 under SC and 1e-10 under PC; PC's h 2⁻¹³, SC's per coordinate the largest 2⁻ⁿ (n ≥ 13) whose reach 4h is under half the least near-null width w = √(2 N / N″) of the roots' own SC norms along the line; `qd_unequal_b.json` the manifest (the inputs' SHA-256s, `qd_unequal_point.json`'s and the arrays' among them; the guard, L_x·v at R₀ + h A along the check coordinates and `qd_unequal_lx`'s two directions) and the record: each coordinate's w, its perturber and h, the ladder's ratios and visible counts, and check (a), ⟨b^A, v⟩ against the Richardson difference along A of each of L's terms' five-point difference along v at its own step (E_corr 2⁻¹⁵, E_cas 2⁻⁸ under SC and 2⁻¹⁰ under PC, the rest 2⁻¹¹), with its bar and those differences at ±h, which the slow case holds fresh L_x·v to | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_b_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_b_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_couplings.json`, `nevpt2_cubic_point/qd_unequal_couplings_{second,first}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/couplings.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_couplings_device.rs`: the couplings at `qd_unequal_point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`): H_eff re-solved at R₀ + r (the SA-CASSCF from the point's orbitals carried to R, C₀ (C₀ᵀ S(R) C₀)^−½, at its weights to ‖g_SA‖ 1e-12 in its gauge, then each contraction's QD walk forward; the roots matched to R₀'s by CI overlap over 0.99, a swap refused, H_eff in R₀'s roots' signs, PC's dropped counts the point's) and M = Rᵀ H_eff R at R₀'s R; along the straight set's directions (seeds 52270, 52271, 52272, full directions) and the pairs (a, a), (a, b), (b, c) at the corners s (±u ± v), s = h, 2h, 4h, 31 geometries a step, each contraction's and order's h the largest 2⁻ⁿ, 6 ≤ n ≤ 15, at which PC's counts hold and the ladder's ratio settles (the record's `h_first`, `h_second`): `_second_` the mixed second central difference of M's row P (`[3 rungs][3 pairs][n]` C order, its Q ≠ P elements h^AB_PQ's ladders), `_first_` the first difference of every element of M along each pair's second direction (`[3 rungs][3 pairs][n][n]`, M_QQ′ at Q′ n + Q, every pair's h^A_QQ′), R(h) and its bar by `couplings::richardson` at the record's σ per element (1e-14 of H_eff's largest plus ‖(Z, z)‖ of the element's pair Lagrangian times the re-solves' largest ‖g_SA‖); `qd_unequal_couplings.json` its manifest (`qd_unequal_point.json` and the four arrays' SHA-256s; the provenance; the guard, the roots' energies and each contraction's H_eff at R₀; the record, the steps, each σ, state P, the h^AB_PQ bars past 1e-7 and check (a), each pair's analytic numerator along each direction against the first difference, over its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_couplings_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_couplings_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_invariant_n.json`, `nevpt2_cubic_point/qd_unequal_invariant_n_adjoint_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/skeleton.rs` (`Grid::adjoint_noise`, `Grid::balanced`) and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_invariant_n_device.rs`: k = 3 at N's adjoint at `qd_unequal_point.json`'s point, SC and PC, along `qd_unequal_total`'s rows (a, b, v) and (b, c, v), a, b, c the straight set's seeded directions (seeds 52270–52272) and v `nevpt2_cubic/directional.json`'s `qd_unequal_<sc|pc>` direction; each `[5][rows]` C order (R(h), its bar \|R(h) − R(2h)\| + 1.375 σ / h³, D(h), D(2h), D(4h)), σ the adjoint's evaluation error measured along a, b, c and v at δ = 2⁻¹⁴ bohr (orders 5 to 7), each row's h balancing truncation against rounding and at most the longest step whose every corner R₀ ± 4h (a ± b ± v) stays within 6.25e-3 bohr; `qd_unequal_invariant_n.json` its manifest (`qd_unequal_point.json`, `directional.json` and the two arrays' SHA-256s; the provenance; the guard, the adjoint at R₀; the record, σ's table, each row's longest step, c, h, ratio and rounding) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_invariant_n_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_invariant_n_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_b_shares.json`, `nevpt2_cubic_point/qd_unequal_b_shares_{sc,pc}.npy`, `nevpt2_cubic_point/qd_unequal_b_shares_{sc,pc}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/b_shares.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_b_shares_device.rs`: b^A apart by L[W^P]'s parts at the unequal-weight QD point, SC and PC, `qd_unequal_b_shares_<sc|pc>.npy` each part's share of L_x (N's E_corr + Φ, E_ρ's, Z·g's Z and z, the pairs') differenced on `qd_unequal_b.json`'s ladder and steps over the same evaluations (`4 × lx::n_param × 3 n_atom`, C order), `_error_bar.npy` b^A's bar form; `qd_unequal_b_shares.json` the manifest (the inputs' SHA-256s, `qd_unequal_point.json`'s, `qd_unequal_b.json`'s and b^A's arrays among them; the guard, each part's share at R₀ + h A along the check coordinates dotted with `qd_unequal_lx`'s two directions) and the record: the steps, each part's visible count, the ratios, the parts' sums against the run's and the committed b^A, and check (a), each term's share against its five-point difference along v at R₀ ± h A | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_b_shares_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_b_shares_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_responses.json`, `nevpt2_cubic_point/qd_unequal_responses_zx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_unequal_responses_zcx_from_b_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_responses_device.rs`: (Z, {z_r}, Θ)^A by a dense solve on the state average's operator at the unequal-weight QD point, SC and PC, `qd_unequal_responses_zx_<sc|pc>.npy` the value then each column's bar (`[2][3 n_atom][n_cas]`, the CAS rows of `lx::n_param`), `qd_unequal_responses_zcx_from_b_<sc|pc>.npy` eq. zcx's first line from b^A's κ_oo rows (`[2][3 n_atom][n_mo²]` as `qd_unequal_zcx_<sc|pc>.npy`); `qd_unequal_responses.json` the manifest (the inputs' SHA-256s, `qd_unequal_point.json`'s, `qd_unequal_b.json`'s, `qd_unequal_zc.json`'s and their arrays among them; the guard, ‖A⁻¹‖, ⟨a, A a⟩ and the responses on seeded weights) and the record: the operator's ‖A⁻¹‖ and asymmetry, check (c)'s second differences of E_SA, each contraction's residual, visibility and first line | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_responses_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_skeleton.json`, `nevpt2_cubic_point/qd_unequal_skeleton_{adjoint,relaxed,relaxed_moved,root,root_moved}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/skeleton.rs` (`Grid::along`) and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_skeleton_device.rs`: the k = 3 references at `qd_unequal_point.json`'s point, SC and PC: the third derivatives along the one parametrization of N's adjoint functional at L[W^P]'s extra MO adjoint, of the relaxed functional E_ρ + Z·g_SA + the roots' and pairs' CI terms at ρ = diag W^P, V_nn included, of its moved term, and of the root share E_ρ and its moved term, along five triples alone, not the tensor: over the straight set's seeded a, b, c (seeds 52270–52272) and v, `nevpt2_cubic/directional.json`'s `qd_unequal_<sc|pc>` direction, whole under SC too (the skew H₂CO is C₁), the rows (a, a, a), (a, a, b), (a, b, c), (a, b, v), (b, c, v); each `[5][rows]` C order (R(h), its bar \|R(h) − R(2h)\| + 1.375 σ / h³, D(h), D(2h), D(4h)), h = 2⁻¹¹ bohr for `adjoint` and 2⁻⁷ for the others; `qd_unequal_skeleton.json` its manifest (`qd_unequal_point.json`, `directional.json` and the ten arrays' SHA-256s; the provenance; the guard, each functional at R₀; the record, each array's h, σ, ratio check and visible rows, the lines and the generator's check of the adjoint's and the relaxed functional's sum against state P's QD-NEVPT2 gradient along a and b) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_skeleton_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_straight.json`, `nevpt2_cubic_point/qd_unequal_straight_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_straight_device.rs`: N‴ along straight raw input lines at the unequal-weight QD point, SC and PC, the third of F = E^corr[W^P] + Φ^SA at the point's z^c over (h_MO, B_MO, the three roots) along `straight.json`'s seeded triples, `straight.json`'s columns (R, its error bar, the ratio, D(h), D(2h), D(4h)); each triple's h the largest 2⁻ⁿ (13 ≤ n ≤ 17) at which PC's dropped counts at `point::PC_FLOOR` are the point's over both stencils and the ladder settles, under SC also its reach 4h under half the least near-null width w along the triple's lines and those its stencils lie on (2⁻¹⁵ to 2⁻¹⁴ under SC, 2⁻¹⁶ to 2⁻¹⁵ under PC); `qd_unequal_straight.json` the manifest (the inputs' SHA-256s, `qd_unequal_point.json`'s among them; the guard, E^corr[W^P] under SC and PC) and the record, each triple's h and SC's w | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_straight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_third.json`, `nevpt2_cubic_point/qd_unequal_third_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_third_device.rs`: L[W^P]'s third derivative at fixed multipliers along the one parametrization at `qd_unequal_point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`), each of L's terms apart (`qd::third::TERMS`: L, E_ρ with V_nn(R), E^corr[W^P], Z·g_SA, the roots' CI terms, the pairs' terms, ⟨z^c, f^SA⟩, each by `qd::b::evaluate`): the mixed third central difference over `Point::inputs_at(R₀ + α a + β b + γ c, α x^a + β x^b + γ x^c)`, the eight corners at h, 2h, 4h, along the straight set's directions and triples (seeds 52270, 52271, 52272, full directions), each term at its own h (the record's `h`: under SC L and E^corr at the largest 2⁻ⁿ, n ≥ 13, with 4h under half the least SC width over the triple's corner lines, the rest 2⁻⁹; under PC 2⁻¹¹); each row R(h), its error bar \|R(h) − R(2h)\| + 1.375 σ / h³ (σ 64 ε of the term's scale, `qd::third::rounding`), the ratio and D(h), D(2h), D(4h), `[3 triples][7 terms][6]` C order; `qd_unequal_third.json` its manifest (`qd_unequal_point.json` and the two arrays' SHA-256s; the provenance; the guard, L's terms at the point; the record, each step, each σ, SC's widths, each row's visibility and check (a), the path's first difference of L against state P's QD-NEVPT2 gradient along two directions, over its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_total.json`, `nevpt2_cubic_point/qd_unequal_total_{sc,pc}.npy`, `nevpt2_cubic_point/qd_unequal_total_couplings_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_total_device.rs`: check (a) at `qd_unequal_point.json`'s point, SC and PC: state P's E_P^abv = term (i) + eq. qd3's eigenvalue terms at the straight set's pair (a, b) (seeds 52270, 52271, full directions) and v `directional.json`'s `qd_unequal_<sc|pc>` direction. Term (i), R_Pᵀ H_eff^abv R_P, is L's six parts' mixed third central differences (`qd::third::third`, each at its own h: E^corr under SC at `qd_unequal_b`'s `sc_step` of the triple's least SC width, under PC 2⁻¹¹, the rest 2⁻⁹) plus Σ_(ab|v) λ^·D g (`qd::multiplier::second` at 2⁻⁹, λ^d from `qd_unequal_responses_zx_*` and `qd_unequal_zcx_*`); eq. qd3 is `fb_mrpt::nevpt2::cubic::eigenvalue::eigenvalue_third` over (a, b, v), h^ab_PQ and h^a, h^b `qd_unequal_couplings`' and h^av_PQ, h^vb_PQ and every h^v_QQ′ this set's, by `qd::couplings::at` over the pairs (a, a), (a, v), (v, b) at `qd_unequal_couplings`' steps and σ, its bar the pair bound. `qd_unequal_total_<sc|pc>.npy` is one row `[10]`: E_P^abv and its bar, L's part and the multiplier part with theirs, eq. qd3's terms and the pair bound, aᵀ R(v) b and its bar; `qd_unequal_total_couplings_<sc|pc>.npy` is `[2][n² + 2n]`, values then bars, h^v at Q′ n + Q then h^av_PQ and h^vb_PQ over Q. `qd_unequal_total.json` its manifest (the point's, responses', zc's and couplings' manifests and arrays, `directional.json` and the reference's arrays by SHA-256; the provenance; the guard, L at the point; the record, each step, each part's ladder, φ, χ, the couplings' bars and their agreement with `qd_unequal_couplings`', S, the kept-span terms, check (a) and the terms named invisible) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_total_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_unequal_zc.json`, `nevpt2_cubic_point/qd_unequal_zcx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_unequal_zc_ladder_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_zc_device.rs`: `zc.json`'s set at `qd_unequal_point.json`'s point, z^c,A at f^SA (eq. zcx at ε = diag f^SA) of term (i)'s Lagrangian at W^P, its layouts, guard and record, h = 2⁻¹⁴ under SC, its reach 4h under half the least near-null width w along every coordinate's line (the record's `sc_widths`), and 2⁻¹³ under PC | `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_unequal_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_equal_couplings.json`, `nevpt2_cubic_point/qd_equal_couplings_{second,first}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/couplings.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_couplings_device.rs` (the unequal set's code at the other point): the couplings at `qd_equal_point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`): H_eff re-solved at R₀ + r (the SA-CASSCF from the point's orbitals carried to R, C₀ (C₀ᵀ S(R) C₀)^−½, at its weights to ‖g_SA‖ 1e-12 in its gauge, then each contraction's QD walk forward; the roots matched to R₀'s by CI overlap over 0.99, a swap refused, H_eff in R₀'s roots' signs, PC's dropped counts the point's) and M = Rᵀ H_eff R at R₀'s R; along the straight set's directions (seeds 52270, 52271, 52272, full directions) and the pairs (a, a), (a, b), (b, c) at the corners s (±u ± v), s = h, 2h, 4h, 31 geometries a step, each contraction's and order's h the largest 2⁻ⁿ, 6 ≤ n ≤ 15, at which PC's counts hold and the ladder's ratio settles (the record's `h_first`, `h_second`): `_second_` the mixed second central difference of M's row P (`[3 rungs][3 pairs][n]` C order, its Q ≠ P elements h^AB_PQ's ladders), `_first_` the first difference of every element of M along each pair's second direction (`[3 rungs][3 pairs][n][n]`, M_QQ′ at Q′ n + Q, every pair's h^A_QQ′), R(h) and its bar by `couplings::richardson` at the record's σ per element (1e-14 of H_eff's largest plus ‖(Z, z)‖ of the element's pair Lagrangian times the re-solves' largest ‖g_SA‖); `qd_equal_couplings.json` its manifest (`qd_equal_point.json` and the four arrays' SHA-256s; the provenance; the guard, the roots' energies and each contraction's H_eff at R₀; the record, the steps, each σ, state P, the h^AB_PQ bars past 1e-7 and check (a), each pair's analytic numerator along each direction against the first difference, over its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_couplings_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_couplings_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_koo.json` | `mrpt/gpu/tests/device/root_path_three_roots_device.rs`: at `qd_dynamic_point.json`'s point, each root's κ_oo term −½ g_s·([κ_nr^a, κ_oo^b] + [κ_nr^b, κ_oo^a]) along `qd_dynamic_scalars_second.npy`'s direction pairs (`terms`, `s 4 + k`), κ_nr the plan's λ_o and κ_oo the point's total κ less it: what a D_ab E_s along κ_nr gains on the one parametrization's line; that file's slow case holds its run to it, and `fb-steps`' `casscf_cubic_roots_qd_dynamic_device.rs` reads it | `mrpt/gpu/tests/device/root_path_three_roots_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact root_path_three_roots_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_scalars.json`, `nevpt2_cubic_point/qd_dynamic_scalars_{first,second}.npy`, `nevpt2_cubic_point/qd_dynamic_scalars_{first,second}_error_bar.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/scalars.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_scalars_device.rs`: the per-root path scalars at `qd_dynamic_point.json`'s point, each root's E_s, SC's and PC's a_r = z·g_r at the converged z, and w(E), along (A, x^A) at the one parametrization; the first array D_A of all four (`[4 R, 3 n_atom]`: D_A E_s, D_A a_r less z^A·g_r, ẇ^A), the second D_ab of the first three over the straight set's direction pairs (`[3 R, 4]`, D_ab by polarization), Richardson at 2⁻¹⁰ with each one's error bar; check (a) D_A E_s against the point's `total` and ẇ^A against its `w_dot`; the guard the scalars at R₀ and R₀ + 2⁻¹⁰ along the check coordinates | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_scalars_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_scalars_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_zc.json`, `nevpt2_cubic_point/qd_dynamic_zcx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_zc_ladder_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_zc_device.rs`: `qd_unequal_zc.json`'s set at `qd_dynamic_point.json`'s point, the weights riding each line as ω = w + s ẇ^A (`qd::zc::evaluate_weighted`), its layouts, guard, record and steps | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_skeleton.json`, `nevpt2_cubic_point/qd_dynamic_skeleton_{adjoint,relaxed,relaxed_moved,root,root_moved}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/skeleton.rs` (`Grid::along`) and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_skeleton_device.rs`: `qd_unequal_skeleton.json`'s set at `qd_dynamic_point.json`'s point, its functionals, rows, steps (h = 2⁻¹¹ bohr for `adjoint`, 2⁻⁷ for the others), layouts, ladder checks, check (a) and guard, the relaxed functional and its moved term with the weights' term μ·(ω − w(E)) at the point's μ and ω, every pair rotating and ζ zero, v `nevpt2_cubic/directional.json`'s `qd_dynamic_<sc\|pc>` direction, whole under SC (C₁); `qd_dynamic_point.json`'s SHA-256 among the inputs | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_skeleton_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_straight.json`, `nevpt2_cubic_point/qd_dynamic_straight_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_straight_device.rs`: `qd_unequal_straight.json`'s set at `qd_dynamic_point.json`'s point, its columns, steps, check (a) and guard, the weights ω inputs too: each line's third input the roots' ċ then ẇ, F read at ω along it and the pairing's ω row ∂E^corr/∂ω_r + ⟨𝒲, γ_r⟩ | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_straight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_third.json`, `nevpt2_cubic_point/qd_dynamic_third_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_third_device.rs`: `qd_unequal_third.json`'s set at `qd_dynamic_point.json`'s point, eight terms (`third::TERMS_DYNAMIC`: the seven, L with the weights' term, then μ·(ω − w(E)) with ω riding the path), `[3 triples][8 terms][6]` C order; the guard L's eight terms at the point | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/qd_dynamic_total.json`, `nevpt2_cubic_point/qd_dynamic_total_{sc,pc}.npy`, `nevpt2_cubic_point/qd_dynamic_total_couplings_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_total_device.rs`: `qd_unequal_total.json`'s set at `qd_dynamic_point.json`'s point, v `directional.json`'s `qd_dynamic_<sc\|pc>` direction, its two rows and a third, (e, e, v), e the unit Cartesian of coordinate 2, where eq. dw3's W‴ term is past ten times twice R(v)'s error and the pair bound (the record's `weight_third` and `weight_third_bar`), its couplings `qd_dynamic_couplings_row_*`'s, couplings along v, steps, bars, check (a) and guard; L's parts `qd::third::TERMS_DYNAMIC`'s, the weights' term among them, and the multiplier term's weights' constraint under μ^d from `qd_dynamic_responses_mu_<sc\|pc>.npy` beside `qd_dynamic_responses_zx_<sc\|pc>.npy` and `qd_dynamic_zcx_<sc\|pc>.npy`, S at the record's ‖J⁻ᵀ‖; `qd_dynamic_total.json` its manifest (the point's, responses', zc's and couplings' manifests and arrays, `directional.json` and the reference's arrays by SHA-256; the guard, L at the point; the record) | `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_dynamic_total_device::writes_the_difference_references --test-threads=1`; the third row alone, the others untouched, by the same command at `appends_the_row` |
| `nevpt2_cubic_point/qd_equal_zc.json`, `nevpt2_cubic_point/qd_equal_zcx_{sc,pc}.npy`, `nevpt2_cubic_point/qd_equal_zc_ladder_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/qd/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_zc_device.rs`: `qd_unequal_zc.json`'s set at `qd_equal_point.json`'s point, its layouts, guard, record and steps | `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_qd_equal_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/skeleton.json`, `nevpt2_cubic_point/k3_{adjoint,relaxed,relaxed_moved,root,root_moved}_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/skeleton.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_skeleton_device.rs`: the NEVPT2 cubic harness's k = 3 references at `point.json`'s point, SC and PC, the third derivatives along the one parametrization (`Point::inputs_at` at zero parameters) of three functionals at fixed multipliers: `adjoint`, ⟨h̄, h_MO⟩ + ⟨Λ, B_MO⟩ at the Lagrangian's extra MO adjoint (⟨N_I, I^ABC⟩); `relaxed`, E_cas + Z·g_orb + z·g_ci at the root and (Z, z), V_nn included as `df_cubic::k3`'s ω V_nn^xyz is, less `relaxed_moved`, the moved term 2⟨F[I^(xy)], τ^z⟩ over its three splits (the integrals at R, the orbitals carried from R′), as `df_cubic::k3` defines k = 3 (the moved term already taken out: k = 3 is `relaxed` itself); `root` and `root_moved` the same of E_cas alone, z and Z at zero, a state-specific CASSCF's k = 3; each the mixed third central difference over every coordinate triple, the eight corners at h, 2h, 4h, h = 2⁻¹² bohr for `adjoint` and 2⁻⁷ for the others, `[5][3 n_atom]³` C order (R(h), its bar \|R(h) − R(2h)\| + 1.375 σ / h³ with σ = 64 ε times ⟨\|h̄\|, \|h_MO\|⟩ + ⟨\|Λ\|, \|B_MO\|⟩ for `adjoint` and \|F − V_nn\| + V_nn for the others, D(h), D(2h), D(4h)); `skeleton.json` its manifest (`common::nevpt2_cubic::Manifest`: `point.json` and the ten arrays' SHA-256s; the provenance; the guard, each functional at R₀; the record, each array's h, σ, ratio check, visible elements and check (a)'s directional difference along three seeded unit directions, seeds 52720–52722, and the generator's check of the functionals' sum against the point's NEVPT2 gradient) | `mrpt/gpu/tests/device/nevpt2_cubic_skeleton_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_skeleton_device::writes_the_difference_references --test-threads=1`, 1008 s on a GH200 |
| `nevpt2_cubic_point/straight.json`, `nevpt2_cubic_point/straight_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/straight.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_straight_device.rs`: N‴ along straight input lines at the harness's point (`point.json`), the mixed third central difference of F = E_corr + Φ at the point's z^c over I + α t_a + β t_b + γ t_c (h_MO and B_MO straight, the root straight then normalized), along the unit directions a, b, c (`fd::direction`, seeds 52270, 52271, 52272; under SC each in the molecule's plane, the Cs water's symmetry kept) the triples (a, a, a), (a, a, b) and (a, b, c); each row R, its error bar (|D(h) − D(2h)| plus 2e-15 / h³), the ratio and D(h), D(2h), D(4h), at h = 2⁻¹⁴ bohr under SC and 2⁻¹³ under PC (PC at `[hessian] pc_floor`'s 1e-10); `straight.json` its manifest, the guard the points' E_corr under SC and PC | `mrpt/gpu/tests/device/nevpt2_cubic_straight_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_straight_device::writes_the_difference_references --test-threads=1`, 5 s on a GH200 |
| `nevpt2_cubic_point/third.json`, `nevpt2_cubic_point/third_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_third_device.rs`: L's third derivative at fixed multipliers along the one parametrization at `point.json`'s point, SC and PC (PC's walk at `point::PC_FLOOR`), each of L's terms apart (`third::TERMS`: L, E_cas with V_nn(R), E_corr, Z·g_orb in the moved orbitals' own frame, z·g_ci, ⟨z^c, f⟩, each by `b::evaluate`): the mixed third central difference over `Point::inputs_at(R₀ + α a + β b + γ c, α x^a + β x^b + γ x^c)`, the eight corners at h, 2h, 4h, h = 2⁻⁹ bohr, along the straight set's directions and triples (seeds 52270, 52271, 52272; under SC in the molecule's plane); each row R(h), its error bar \|R(h) − R(2h)\| + 1.375 σ / h³ (σ 64 ε of the term's scale, `third::rounding`), the ratio and D(h), D(2h), D(4h), `[3 triples][6 terms][6]` C order; `third.json` its manifest (`point.json` and the two arrays' SHA-256s; the provenance; the guard, L's terms at the point; the record, the step, each σ, each row's visibility and check (a), the path's first difference of L against the point's NEVPT2 gradient along two directions, over its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_third_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_third_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/third_nr.json`, `nevpt2_cubic_point/third_nr_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_device.rs`: `third.json`'s set along κ_nr alone, x^d's inactive blocks dropped and its root part kept (`third::path_third_nr`), the multipliers' terms in the CASSCF cubic's global form (`b::evaluate_global_nr`: Z·g_orb as ½ ⟨J(K) K(Z), 2 (F − Fᵀ)⟩ at K = s κ_nr^d, z·g_ci as 2 (H c′)·(J′(Ω) Z_c) c′ at the root's rotation Ω), the same step, directions, triples, rows and layout, the ratio held where a row's spread is past ten times its rounding (`skeleton::Ladder::ratios`' rule); `third_nr.json` its manifest, as `third.json`'s, its terms at the point first held to `third.json`'s own frame's within 1e-12 of the larger of each and one hartree | `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_third_nr_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/third_nr_own.json`, `nevpt2_cubic_point/third_nr_own_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/third.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_own_device.rs`: `third_nr.json`'s set with the multipliers' terms in the moved orbitals' own frame (`third::terms_at_nr_own`, `b::evaluate_nr` at `b::Frame::Own`), the same step, directions, triples, rows, layout and ratio rule; `third_nr_own.json` its manifest, as `third_nr.json`'s | `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_own_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_third_nr_own_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/total.json`, `nevpt2_cubic_point/total_{sc,pc}.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/total.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_total_device.rs`: the NEVPT2 cubic harness's check (a) at `point.json`'s point, SC and PC: E^abv = D_abv L at fixed multipliers (`third::path_third`'s L) plus Σ_(ab|v) λ^·D g (`multiplier::second` at λ^d from `responses_zx_<scheme>.npy` and `zcx_<scheme>.npy`, their bars propagated), each part its own ladder at h, 2h, 4h, h = 2⁻¹¹ bohr for L and 2⁻⁹ for the term, along the pairs (0, 1) and (1, 2) of the straight set's directions and v `nevpt2_cubic/directional.json`'s (under SC its in-plane part), against aᵀ R(v) b of `nevpt2_cubic/directional_<scheme>.npy`; each row `[value, error, third, third_error, multiplier, multiplier_error, reference, reference_error, third_ratio, multiplier_ratio]`, `[2 pairs][10]` C order; `total.json` its manifest (`point.json`, `responses.json`, `zc.json`, the four multiplier arrays, the reference's json and arrays and the two above by SHA-256; the provenance; the guard, L at each point; the record, the directions, v, S and its parts, the PC kept share, check (a)'s miss, allowance and L alone's miss, and every set's arrays' visibility over their bars) | `mrpt/gpu/tests/device/nevpt2_cubic_total_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_total_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/zc.json`, `nevpt2_cubic_point/zcx_sc.npy`, `nevpt2_cubic_point/zcx_pc.npy`, `nevpt2_cubic_point/zc_ladder_sc.npy`, `nevpt2_cubic_point/zc_ladder_pc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/zc.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_zc_device.rs`: the NEVPT2 cubic harness's z^c,A (`docs/nevpt2_cubic.md`, eq. zcx) at `point.json`'s point, SC and PC (PC at 1e-10), the Richardson central difference along every Cartesian coordinate's path (A, x^A) of z^c re-solved by its closed form (`zc::multipliers` of E_corr's A and ε) at `Point::inputs_at`; `zcx_<sc, pc>.npy` R(h) and its error bar, `[2][3 n_atom][n_mo²]` C order, each coordinate's z^c,A column-major; `zc_ladder_<sc, pc>.npy` the ladder D(h), D(2h), D(4h) of z^c and of f's off-diagonal inactive pairs (core then virtual, p > q, symmetrized) and one evaluation's rounding bound, `[4][3 n_atom][n_mo² + n_f]`, h = 2⁻¹⁵ under SC and 2⁻¹² under PC; `zc.json` its manifest (`common::nevpt2_cubic::Manifest`: `point.json` and the four arrays' SHA-256s; the provenance; the guard, z^c at the point on fixed random weights and max \|z^c\|; the record, each contraction's step, max \|z^c,A\|, its largest bar, the smallest inactive gap, the ratio check's resolved count, worst ratio and visibility, and the premise's worst over twice its bar) | `mrpt/gpu/tests/device/nevpt2_cubic_zc_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_point/responses.json`, `nevpt2_cubic_point/responses_zx_sc.npy`, `nevpt2_cubic_point/responses_zx_pc.npy`, `nevpt2_cubic_point/responses_zcx_from_b_sc.npy`, `nevpt2_cubic_point/responses_zcx_from_b_pc.npy` | `mrpt/gpu/tests/common/nevpt2_cubic/responses.rs` and `mrpt/gpu/tests/device/nevpt2_cubic_responses_device.rs`: the NEVPT2 cubic harness's (Z, z)^A (`docs/nevpt2_cubic.md`, eq. zx) at `point.json`'s point, SC and PC, by a dense solve on the host: A_cas the point's coupled CASSCF product on every unit vector of (κ_nr, c) (its CI rows doubled, the Hessian of E_cas in b^A's rows, the orbitals' own frame), solved over κ_nr's pairs (under SC the in-irrep ones, `b::cross_irrep`) and the singlets off the root, against −(b^A_cas + f_xᵀ z^c,A) from `b_<scheme>.npy` and `zcx_<scheme>.npy`, f_xᵀ Φ's adjoint over the inactive pairs; `responses_zx_<sc, pc>.npy` (Z, z)^A and its error bar (‖A⁻¹‖ times the right-hand side's bar and the residual), `[2][3 n_atom][count + dim]` C order, κ_nr in `Pairs`' order then the root's full layout, SC's cross-irrep rows zero; `responses_zcx_from_b_<sc, pc>.npy` eq. zcx's first line −b^A_pq / (2 (ε_p − ε_q)) and its bar, `[2][3 n_atom][n_mo²]` as `zcx_*.npy`; `responses.json` its manifest (`common::nevpt2_cubic::Manifest`: `point.json`, `b.json`, `zc.json`, their arrays and the four above by SHA-256; the provenance; the guard, ‖A⁻¹‖, ⟨a, A a⟩ along check (c)'s directions and (Z, z)^A on fixed random weights; the record, each scheme's ‖A⁻¹‖, asymmetry, basis, largest response and bar, visibility, residual and the first line's worst, and check (c)'s five-point second differences of E_cas) | `mrpt/gpu/tests/device/nevpt2_cubic_responses_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_responses_device::writes_the_difference_references --test-threads=1` |
| `casscf_gradient.json` | The fixed-weight gradient and Z-vector tests (`tests/device/gradient_device.rs`, `tests/device/zvector_device.rs`, `tests/device/lagrangian_device.rs`): PySCF's `df.grad.casscf` terms on H₂O and the skew H₂O, and `df.grad.sacasscf`'s on both roots of H₂CO SA-2 with each root's `Lvec`; `fb-steps`' `tests/casscf_gradient_device.rs`: the H₂O case and CH₂'s triplet through `[casscf]` with `[gradient]` | `tools/emit/casscf_gradient_reference.py`, carried from `cpp-final:tools/emit/casscf_gradient_reference.py`, which checks its energies against `casscf_df.json`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_gradient_reference.py` |
| `dw_casscf.json` | `tests/device/dw_solve_device.rs`: the dynamically weighted H₂CO CAS(4,3) at β = 3 and 10 Eh⁻¹ from `casscf_start.json`'s `h2co_ccpvdz_sa2` start, each root's energy (1e-8) and the weights (1e-6) | `tools/emit/dw_casscf_reference.py`, PySCF's fixed-weight DF state average in an outer loop setting the weights from its roots until none moves by 1e-10, each solve polished by `casscf_gradient_reference.py`'s Newton steps over its fitted `_scf`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_reference.py` |
| `dw_rasscf_df.json` | `tests/device/dw_solve_ras_device.rs` and `fb-steps`' `rasscf_examples`: the dynamically weighted DF RASSCF of `rasscf_df.json`'s `nh3_str2_631g_ras121_sa2` from its SCF's orbitals at β = 3 Eh⁻¹ (5, 6, 8 and 10 have more than one fixed point, docs/rasscf.md), each root's energy (1e-8), the weights (1e-6), the weighted energy, ‖g‖, the outer iterations, the relaxed Hessian's least eigenvalue and asymmetry, PySCF's DF-CASSCF energy, the CI gap and the checks: the weights against the function of the energies, the multi-start spread (energies and weights, each start's outer iterations), the fixed-weight minimum's distance, the own DF-CASSCF check and the uniqueness check's spread and count; `tests/pytest/test_dw_rasscf_reference.py` holds the schema and the guard | `tools/emit/dw_rasscf_reference.py`, `rasscf_reference.py`'s route in `dw_casscf_reference.py`'s outer loop until no weight moves by 1e-10, from three starts (equal weights, the fixed-weight minimum at the final weights, the SCF's CI weights) whose ends agree within 1e-7 hartree and 1e-6, and the fixed-weight minimum at the final weights under `rasscf_reference.py`'s whole guard within 1e-7 of it; `--check-guard` runs the planted β = 10, two fixed points, refused naming the spread: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_rasscf_reference.py` |
| `casscf_open_shell.json` | `tests/device/solve_device.rs`: NH₂'s doublet CAS(5,5) at [0.5, 0.5] and [0.7, 0.3] and CH₂'s triplet CAS(4,4) over two core orbitals at [0.5, 0.5], two roots of the molecule's spin each, the loop from `scf.json`'s `nh2_ccpvdz` and `ch2_ccpvdz` DF-ROHF (each root's energy 1e-8, ⟨S²⟩ at S(S+1) 1e-6); `tests/device/dw_solve_device.rs`: CH₂'s at β = 3 Eh⁻¹ (energies 1e-8, weights 1e-6, #3288). Each records its roots' ⟨S²⟩, the next root of the spin, the sector's roots of another spin under the last kept one (none, in all four) and the coupled Hessian's least eigenvalue | `tools/emit/casscf_reference.py --open-shell`: from the committed DF-ROHF read back into PySCF, mc1step with `fix_spin_`, then exact Newton over PySCF's coupled orbital-CI Hessian to \|g\| under 1e-10, a saddle (NH₂'s equal-weight one, 0.95 mEh above the minimum, where mc1step and mc2step both stop) left along its mode; the dynamic case in `dw_casscf_reference.py`'s outer loop: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_reference.py --open-shell` |
| `dw_casscf_derivatives.json`, `dw_casscf_derivatives_beta<β>_c.npy` | The dynamically weighted gradient and coupling tests: the skew H₂CO CAS(4,3), two singlets, at β = 3 and 10 Eh⁻¹, its fixed point (orbitals, signed CI, energies, weights) and, along one committed unit displacement, each root's d · ∇E_I and the pair's d · d_IJ by five-point differences, each with its error estimate | `tools/emit/dw_casscf_derivative_reference.py`, differences over `dw_casscf_reference.py`'s outer loop, the overlaps by `casscf_nac_reference.py`'s `finite_difference`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_derivative_reference.py` |
| `dw_qd_nevpt2/dw_qd_nevpt2.json` | The dynamically weighted QD-NEVPT2 gradient and coupling tests (#3333, #3336): `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3_dw` (the skew H₂CO SA-3, CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT) at β = 3 and 10 Eh⁻¹, this tree's own `[casscf] dynamic_weights_beta` under `[nevpt2] quasi_degenerate = true` run by the `free-breakfast` binary, SC and PC over one CASSCF, at R0 (H_eff, its eigenvalues and vectors, the weights; at β = 3 the golden's weights and QD energies at 1e-7) and along one committed rigid-free unit displacement d: each QD state's d · ∇E_K, the coupling's numerator d · h_PQ = R_Pᵀ (d · ∇H_eff) R_Q and d · (d^NEV + d^CAS) from the zeroth-order states' overlaps, by five-point differences at h = 2.5e-4 bohr, each with its three-point value, its five-point value at 2h and the error estimate |five(h) − five(2h)| + 1e-10 / h, under 1e-6; roots matched by CI overlap and H_eff states by their vectors, a swap refused. No brute-force d^PT2: the case's full determinant space admits none. `tests/pytest/test_dw_qd_nevpt2_derivative_reference.py` holds the file to the generator's schema and checks | `tools/emit/dw_qd_nevpt2_derivative_reference.py`, on one CUDA card holding its locks, the binary built release: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py` |
| `dw_qd_nevpt2/dw_casscf_root_gradients.json` | `fb-steps`' `casscf_dw_hessian_device.rs`'s `beside_a_qd_nevpt2_at_beta_3_each_roots_derivative_is_the_energies_difference` (#4229) and `tests/device/casscf_dw_qd_nevpt2_device.rs` (#4397): each dynamically weighted CASSCF root's d · ∇E_s at β = 3 and 10 along `dw_qd_nevpt2.json`'s displacement d, the five-point difference at h = 2.5e-4 bohr of that file's converged root energies (each point's roots matched to R0's by CI overlap there), with its three-point value, its five-point value at 2h and the error estimate \|five(h) − five(2h)\| + 1e-10 / h, under 1e-6; a pure function of its source, re-run by nothing on a card. `tests/pytest/test_dw_casscf_root_gradient_reference.py` takes every value again from the source and holds the schema | `tools/emit/dw_casscf_root_gradient_reference.py`, on the host, no card: `uv run --frozen --group tools python tools/emit/dw_casscf_root_gradient_reference.py` |
| `dw_qd_nevpt2/dw_qd_nevpt2_fixed_point.json`, `dw_qd_nevpt2/dw_qd_nevpt2_beta3_c.npy`, `dw_qd_nevpt2/dw_qd_nevpt2_beta3_ci.npy` | `tests/device/casscf_dw_qd_nevpt2_device.rs` (#4397): R0's converged dynamically weighted CASSCF of `dw_qd_nevpt2.json` at β = 3 (the skew H₂CO SA-3, CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT), from one SC run of this tree's `free-breakfast` binary at that file's config: the orbitals C, n_ao × n_mo in the tree's AO order, and the three roots, a CI vector a column, '<f8' Fortran-order, beside the energies, weights and ‖g‖ (< 1e-10). Its check: the energies are `dw_qd_nevpt2.json`'s at β = 3 within 1e-8 (2.8e-14 as written, on a gfx1200 against the source's A6000) and the orbitals' and CI's overlaps with themselves the identity within 1e-8 | `tools/emit/dw_qd_nevpt2_derivative_reference.py --fixed-point`, on one card holding its locks, the binary built release, one run in seconds: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --fixed-point` |
| `nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json` | The open-shell NEVPT2 gradient's tests (#3335): `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3` geometry (the skew water cation, a doublet, CAS(5,4) at N_α = 3, N_β = 2 from the DF-ROHF, STO-3G / cc-pVDZ-JKFIT), this tree's own `[nevpt2]` run by the `free-breakfast` binary, SC and PC over one CASSCF: state-specific over one root (`ss`, each contraction's total), and QD over the SA-3 of the three lowest doublets at equal weights (`qd`; the lowest two are of different Cs irreps, so a QD over them alone would not couple; at R0 the golden's QD energies at 1e-7, H_eff, its eigenvalues and vectors). Along one committed rigid-free unit displacement d: each state's d · ∇E, and under QD the coupling's numerator d · h_PQ and d · (d^NEV + d^CAS), by five-point differences at h = 2.5e-4 bohr, each with its three-point value, its five-point value at 2h and the error estimate \|five(h) − five(2h)\| + 1e-10 / h, under 1e-6; roots matched by CI overlap and H_eff states by their vectors, a swap refused. No brute-force d^PT2. `tests/pytest/test_nevpt2_gradient_open_shell_reference.py` holds the file to the generator's schema and checks | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell`, on one CUDA card holding its locks, the binary built release, 28 runs in about 25 s: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell` |
| `dw_casscf_hessian.json` | The dynamically weighted Hessian's tests: `dw_casscf_derivatives.json`'s fixed point at β = 3 and 10 Eh⁻¹ (its `c` and CI are the start) and, along two committed unit displacements (the first that file's), each root's H_I · d by a Richardson difference, with its error estimate, and each root's gradient at R₀ | `tools/emit/dw_casscf_hessian_reference.py`, the Richardson central difference (h, 2h) of `casscf_hessian_prototype.py`'s dense analytic dynamically weighted gradient, re-converged at each point, refused past an estimate of 1e-7: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_hessian_reference.py` |
| `dw_casscf_hessian_corrections.json` | `tests/host/dynamic_hessian.rs`: the dynamic weights' Hessian corrections on the dense prototype's skew H₂CO SA-2 CAS(4,3), STO-3G over cc-pVDZ-JKFIT, root 0 at β = 3 and 10 Eh⁻¹, over the 12 coordinates then the three field components: per case `energies`, `weights`, `jacobian` ([r][s]), `second_derivative` ([r][s][t]), `u`, the per-root scalars `energy_x`, `z_g`, `z_g_x`, `g_lambda`, `z_h_lambda` ([r][x]), the right-hand side's coefficients `rhs` ([r][x]), the W′ and W″ terms `w_prime`, `w_double_prime` and the fixed-weight Hessian `fixed` ([x][y]), each term summed from L_xy's, L_xλ λ's and λᵀ L_λλ λ's as the prototype assembles them | `tools/emit/casscf_hessian_prototype.py --fixture`, the analytic assembly alone, about ten seconds: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_hessian_prototype.py --fixture` |
| `casscf_stretched.json`, `casscf_stretched_<case>_{c,ci}.npy`, `casscf_stretched_<case>_root<I>_z_{orb,ci,theta}.npy` | The Z-vector and SA gradient tests (`tests/device/zvector_device.rs`, `tests/device/lagrangian_device.rs`): the stretched water's exact gradients and z where PySCF has no method (unequal weights, Θ at three roots) | `tools/emit/casscf_stretched_reference.py --part gradient`, the gradient's part of `cpp-final:tools/emit/casscf_hessian_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part gradient` |
| `casscf_hessian.json`, `casscf_hessian_<case>_<key>.npy`, `casscf_hessian_<case>_root<I>_<key>.npy` | The fixed-weight CASSCF Hessian's tests (`tests/device/derivative_device.rs`: `c`, `ci`, `rhs_*`, each root's `fock_x`, `root_rhs_*` and `gradient`; `tests/device/third_derivative_device.rs`: the state averages' `c`, `ci`, `lambda_*`, each root's `z_*`, `third`, `random_*` and `third_random`, and the two cases with an equal pair's `c`, `ci`, `every_z_*`, `every_u_*` and `third_every`; `tests/device/integral_derivative_device.rs`: the state averages' `c`, `ci`, `lambda_*`, each root's `z_*`, `root_rhs_*`, `lxl_lambda`, `lxl_z_fd_*` and its `lxl_z_fd` record; `tests/device/sa_terms_device.rs`: the state averages' `c`, `ci`, `lambda_*`, `lxf_h`, each root's `z_*`, `lxl_lambda` and `lxf_z_*`, and the two cases with an equal pair's `c`, `ci`, `every_z_*` and `lxl_every_*`): the stretched water's per-term fixture, state-specific and the four state averages carried from `cpp-final:test/gtest/data/casscf_hessian/` (per case `c`, `ci`, `rhs_*`, `lambda_*`; per root E_xy's pieces, `fock`, `fock_x`, the response terms, z's terms, `third`, the eliminated pairs' `coupling` and `rot`, `hessian` and `relaxed_fd`; at a state average I^x z along one coordinate, `lxl_z_fd_*`, the fourth-order central difference (h = 1e-3 bohr) of the SA Hessian along z at fixed parameters, with its `coordinate` and `error_estimate`, |five-point − three-point|, which the `lxl_z_fd` part adds from the committed point without touching the other entries; at a state average `lxf_h`, the three h^F = Cᵀ r_c C about the origin, and each root's I^F z, `lxf_z_*`, the SA Hessian along z at fixed parameters at the integrals (h^F, 0), with its `lxf_z` record (the λ step against half the step, and the ±1e-4 a.u. central difference in the field), which the `lxf_z` part adds the same way; at the two cases with an equal pair, three equal weights and (0.4, 0.4, 0.2), every pair's Θ a parameter (#3461, (r, s) order): a seeded random unit z, `every_z_*`, three random unit columns U, `every_u_*`, `third_every`, Uᵀ (z·∂²g_SA/∂λ∂λ) U by `third`'s mixed fourth-order difference, and `lxl_every_*`, I^x z over every coordinate by `lxl_z`'s, each with its `every` record (E_SA's gradient along an equal pair, each difference against half its step, refused past 1e-8), which the `every` part adds from the committed point the same way; inputs the committed point and host-seeded draws, no device's), and the partly equal (0.4, 0.4, 0.2)'s `hessian` and `relaxed_fd` by the per-pair rule; `c` in the tree's normalization, its rows in PySCF's AO order (`pyscf_rows`) | `tools/emit/casscf_stretched_reference.py --part hessian`, `cpp-final:tools/emit/casscf_hessian_reference.py` whole again, each Hessian against its Richardson `relaxed_fd` at 1e-7, and `lxl_z_fd_*` within its estimate of the analytic `lxl_z`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part hessian` (`--part lxl_z_fd` for the difference alone, `--part lxf_z` for I^F z alone, `--part every` for the every-pair entries alone, about a second) |
| `sa_terms_one_root.json` | `tests/device/sa_terms_one_root_device.rs` (#3347), the z terms at one root: at `casscf_hessian.json`'s `h2o_631g` (its `c` and `ci`), a seeded random Z (`z`) and three columns Λ (`lambda`) in the operator's layout (the packed pairs, then d in the determinants, singlet and off the root), and the mixed differences of Z·g along the displaced Löwdin path C(R) = C (Cᵀ S(R) C)^−½ e^K and e^A c, g the prototype's exact gradient: `l_ab` ([x][y], #3460's), `l_ax` ([x][j]) and `third` ([i][j]), each `value` the Richardson mixed central difference over h and 2h at h = 4e-3 and its `estimate` the gap to the same over 2h and 4h, refused past 1e-8; `z_g` at R₀, the guard's | `tools/emit/casscf_hessian_prototype.py --z-terms`, about ten seconds: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/casscf_hessian_prototype.py --z-terms`; guarded by `tests/pytest/test_sa_terms_one_root_reference.py` |
| `zeta_terms.json` | `tests/device/zeta_terms_device.rs` (#4069, #4070) and `tests/device/zeta_terms_xx_device.rs` (#4071, #3352), the ζ term's shares: at `casscf_hessian.json`'s `h2o_631g_sa2` and `h2o_631g_sa3` (their `c` and `ci`), every pair's Θ a parameter (`Rotations::Every`), per case a seeded ζ (`zeta`, ζ_sr for r < s in (r, s) order, uniform in [−0.5, 0.5]) and three columns Λ (`columns`) in the operator's layout at `Every` (the packed pairs, each root's d over the determinants, singlet and off every root, Θ_sr for every r < s), and the mixed differences of T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩, H without E_core and V_nn, along the displaced Löwdin path C(R) = C (Cᵀ S(R) C)^−½ e^K and the roots (V e^A)_r: `lxy` ([x][y]), `lxl` ([x][j]) with `lxl_orbital`, `lxl_ci` and `lxl_theta` (Λ_j's packed pairs, CI rows, Θ slots alone), `lxx` ([i][j]) with `lxx_orbital` and `lxx_ci` (the columns' orbital parts alone, their CI rows and Θ slots alone), each `value` the Richardson mixed central difference over h and 2h at h = 6e-3 and its `estimate` the gap to the same over 2h and 4h, refused past 1e-8 or under a largest element of 1e-6 per block (the cross term `lxx − lxx_orbital − lxx_ci` among them); `t` at R₀ | `tools/emit/casscf_hessian_prototype.py --zeta`, about ten seconds: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_hessian_prototype.py --zeta`; guarded by `tests/pytest/test_zeta_terms_reference.py` |
| `casscf_cubic.json`, `casscf_cubic_<case>_<key>.npy` | The CASSCF cubic's pieces (`docs/casscf_cubic.md`, "The bars", #4733, #4735), each held to an array within twice its `error_bar`: at `casscf_hessian.json`'s `h2o_631g` (root 0), `h2o_631g_sa2_unequal` (root 1), `h2o_631g_sa2` (root 1) and `h2o_631g_sa3_mixed` (root 0), its `c` and `ci` with their sha256, four seeded unit parameter vectors (`random_{orb,ci,theta}`, the columns a, b, c, ζ) and a seeded density (`gamma`, `gamma2`, `omega`): eq. exyz term by term at that density and at the relaxed one (`exyz_<term>`, `relaxed_exyz_<term>`, [x][y][z], and the path's `exyz`, `relaxed_exyz`), per weight set (`root`, and `sa` at the state average) G^xy·a, (A^xy ζ)·a, a·𝒜^z b, 𝒯(a, b, c), 𝒯^z(ζ, a, b) and 𝒬(ζ, a, b, c), and ℰ⁽⁴⁾[I; K_a, K_b, K_c, K_ζ]; at the converged point λ^x and at the state average z, b^x and z^x (`lambda_*`, `z_*`, `b_*`, `zx_*`, in `casscf_hessian.json`'s layouts; `z_error_bar` and `zx_error_bar` their solves' spread under A's estimate), ‖A⁻¹‖, the groups `e3` to `e0` (the moved `2⟨F[I^(xy)], τ^z⟩` in `e2`), their sum `cubic`, and check (a)'s `hessian_difference`; at an eliminated pair (the case's `block`, `gaps`) the block's H^x (`block_h_x`, [s][s′][x]), H^xy_Is (`block_h_xy`, [s][x][y]), eq. phi's `phi_x` ([s][x]), `b_without_bphi_*` beside `b_*` (with eq. bphi), and eq. elim's `elim_second`, `elim_block` and `elim_diagonal`, in `cubic`; each array a Richardson difference (h, 2h, 4h) with its `error_bar` and `ratio` | `tools/emit/casscf_cubic_prototype.py`, the dense prototype over `casscf_hessian_prototype.py`'s energy, refused unless `cubic` meets the Richardson difference of that file's analytic Hessian within twice both bars plus the residual term S: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_cubic_prototype.py`; guarded by `tests/pytest/test_casscf_cubic_reference.py` |
| `dw_casscf_cubic.json`, `dw_casscf_cubic_<case>_<key>.npy` | The CASSCF cubic's pieces at dynamic weights (`docs/casscf_cubic.md`, "Dynamic weights", #4743), each held to an array within twice its `error_bar`: at `casscf_hessian_prototype.py`'s dynamic cases, the skew H₂CO SA-2 CAS(4,3), STO-3G / cc-pVDZ-JKFIT, root 0 at β = 3 and 10 Eh⁻¹ (`beta3`, `beta10`), converged by the generator to \|F\| < 1e-12 and written beside the arrays (`point`: `c` in the tree's AO order and normalization, `ci` the roots, each with its sha256, the energies and weights): W′, W″ and W‴ (`w1`, `w2`, `w3`); per root, the first axis, 𝖣_x E_s, 𝖣_xy E_s and 𝖣_xyz E_s (`de_x`, `de_xy`, `de_xyz`), a_r, a_{r,x} and a_{r,xy} (`a_r`, `a_x`, `a_xy`), w^x, w^xy and w^xyz (`w_x`, `w_xy`, `w_xyz`), u and u^x (`u`, `u_x`); λ^x and z by J, b^x by eq. bdw, z^x_0 and z^x by the Woodbury step (`lambda_*`, `z_*`, `b_*`, `zx0_*`, `zx_*`, in `casscf_hessian.json`'s layouts over the point's MO and CI bases, each but λ^x with its `*_error_bar`); eq. dw's four terms (`dw_d`, `dw_a`, `dw_splits`, `dw_w`), the W″ and W‴ terms of their sum (`dw_w2`, `dw_w3`), their sum `cubic`, and check (a)'s `hessian_difference` | `tools/emit/casscf_cubic_prototype.py`, one run writing both manifests, refused unless `cubic` meets the Richardson difference of `casscf_hessian_prototype.py`'s dynamically weighted Hessian, re-solved at each point, within twice both bars plus the residual term S: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_cubic_prototype.py`; guarded by `tests/pytest/test_casscf_cubic_reference.py` |
| `casscf_hessian_directional.json`, `casscf_hessian_directional_<case>_{c,ci}.npy` | The Hessian's second basis: H₂CO CAS(4,3) cc-pVDZ, state-specific and SA-2 at (0.5, 0.5), each root's H·d along one committed random unit d, with its error estimate, and R0's orbitals (the tree's AO order and normalization) and CI | `tools/emit/casscf_stretched_reference.py --part directional`, the Richardson central difference (h, 2h) of PySCF's analytic `df.grad.casscf` / `df.grad.sacasscf`, each displaced solve polished to \|g\| < 1e-10, refused past an estimate of 1e-7: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part directional` |
| `casscf_dipole_derivative.json` | The fixed-weight dipole derivative's and IR intensities' tests (#3116, #3117): per case each root's ∂μ_c/∂x, 3 n_atom × 3, by a Richardson difference in the field of an analytic relaxed gradient, with each element's error estimate; H₂CO CAS(4,3) cc-pVDZ state-specific and SA-2 at `casscf_hessian_directional.json`'s R₀, the stretched water state-specific, (0.5, 0.3, 0.2), (0.4, 0.4, 0.2) and three equal weights (#3301's control) at `casscf_hessian.json`'s, the skew H₂CO at dynamic weights (β = 3 and 10, both roots) at `dw_casscf_hessian.json`'s, and the state-specific water's frequencies and intensities from that file's Hessian | `tools/emit/casscf_dipole_derivative_reference.py`, PySCF's `df.grad.casscf` / `df.grad.sacasscf` (H₂CO), `casscf_stretched_reference.py`'s exact gradient (the water) and `casscf_hessian_prototype.py`'s dynamically weighted one (the skew H₂CO) at h + F · r, re-solved at every field point, refused past an estimate or a sum over atoms of 1e-7 e: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_dipole_derivative_reference.py` |
| `casscf_cubic_directional.json`, `casscf_cubic_directional_<case>.npy`, `casscf_cubic_directional_<case>_differences.npy` | The CASSCF cubic's totals (docs/casscf_cubic.md, "The bars"); `tests/host/casscf_cubic_reference_guard.rs`, its guard: the skew H₂CO CAS(4,3) cc-pVDZ / cc-pVDZ-JKFIT state-specific root 0, SA-2 at [0.7, 0.3] and at [0.5, 0.5] root 1, and dynamic weights at β = 3 root 1, each Σ_z E^xyz v_z along one seeded unit v, R(h) and D(h), D(2h), D(4h), with the ratio, the bound (truncation and rounding at the measured Hessian error ε), the centre's Hessian, its `xyz` and `config`, and the inputs' hash | `tools/emit/casscf_cubic_reference.py`, the Richardson central difference (h, 2h, 4h at h = 5e-3) of the `free-breakfast` binary's analytic DF-CASSCF Hessian, the CASSCF reconverged at each point, refused off a ratio of 4 within a fifth: the json's `provenance.command` |
| `casscf_dipole_relaxed.json` | `tests/device/lagrangian_device.rs`'s relaxed dipole (#3382): `casscf_hessian.json`'s stretched water, state-specific, (0.5, 0.3, 0.2) and (0.4, 0.4, 0.2), each root's μ_c = Σ_A Z_A R_Ac − ∂E_I/∂F_c by a five-point difference of its energy in the field, with its error estimate | `tools/emit/casscf_dipole_derivative_reference.py --relaxed`, `casscf_stretched_reference.py`'s energies at h + F · r, re-solved at every field point, refused past an estimate of 1e-7 e: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_dipole_derivative_reference.py --relaxed` |
| `casscf_nac.json`, `casscf_nac_<case>_c.npy` | The fixed-weight coupling tests (`tests/device/nac_device.rs`: every ordered pair's transition terms, g^(IJ), h_IJ, `trans_1` and `csf` of H₂CO SA-2 and the skew SA-3, the latter solved from the unequal case's `c`): PySCF's DF couplings and their pieces (numerator, CSF term, `grad_elec_active`, `gen_g_hop_active`'s orbital vector, z) for every ordered pair of H₂CO SA-2 and the skew H₂CO SA-3 at equal weights, and the skew SA-3 at (0.5, 0.3, 0.2)'s directional couplings by the overlaps' difference, with its orbitals, CI and energies | `tools/emit/casscf_nac_reference.py`, carried from `cpp-final:tools/emit/casscf_nac_reference.py` over `casscf_gradient_reference.py`'s CASSCF: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_nac_reference.py` |
| `caspt2/` (`<case>/<array>.npy`, `caspt2_cases.json`, `caspt2_multistate.json`, `caspt2_random_roots.json`) | `fb_mrpt::caspt2`'s tests: the determinant-space oracle's closed-shell CASPT2 on water 6-31G at CAS(0,0) to (4,4), stationary and not, and CAS(4,4) with its O 1s frozen: the inputs (h, B, CI), the Fock, each class's right-hand side and its metric and H0 block at one tuple, each coupled pair's H0 on a probe, every uncoupled and coupled energy unshifted and at a real, an imaginary and an IPEA shift; and XMS, XDW and RMS over a skewed water SA-2 and a LiH SA-3, fixed and dynamic weights, and XMS's per-class couplings over two roots that are not eigenstates ("`caspt2/`" below has the layouts and gates) | `tools/emit/caspt2_reference.py`: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/caspt2_reference.py` |
| `caspt2_outside/` (`caspt2_outside.json`, `<frame>/{h1,b_packed,ci}.npy`) | `mrpt/gpu/tests/device/caspt2_outside_device.rs`: the DF-CASSCF references of the workspace's `tests/data/caspt2_outside/` (water, N₂, ethylene SA-3, NH₂ doublet, at its geometries, cc-pVDZ and spaces, cc-pVDZ-JKFIT and ethylene's cc-pVTZ-JKFIT), each in its SA-CASSCF's orbitals and, as `<ref>_ipea` where f_tu is not already diagonal, in OpenMolcas's quasi-canonical active basis: h, B over every orbital packed by pairs p ≥ q ((Q, p (p + 1) / 2 + q)), the roots ((roots, n_α, n_β)); the manifest the counts, CASSCF energies beside OpenMolcas's, natural occupations, frames and each molecule's DF-MP2 fitting error; and for its RAS rows (`ras_references`) each RAS molecule's DF-MP2 fitting error (6-31G, cc-pVDZ-JKFIT) and `nh3_str2_ras121_ipea/` (`h1`, `b_packed`, `ci_ras`, the root in block order), `caspt2/raspt2/nh3_str2_631g_ras121` turned within each RAS subspace to diagonalize its f there, OpenMolcas's frame for the IPEA case | `tools/emit/caspt2_outside_reference.py`: `OMP_NUM_THREADS=10 uv run --frozen --group tools python tools/emit/caspt2_outside_reference.py` |
| `nevpt2/` (`<case>/<array>.npy`, `nevpt2_cases.json`, `nevpt2_df_frozen_core.json`) | `fb_mrpt::nevpt2`'s tests: N2's DF-NEVPT2 inputs (B blocks, CI, RDMs, h1eff and the external integral blocks) and answers, PySCF's SC and block2's PC per class, at CAS(4,4) to (10,10); frozen-core SC and PC on `h2o_ccpvdz` and `h2co_ccpvdz_sa2` ("`nevpt2/`" below has the layouts and gates) | `tools/emit/nevpt2_reference.py`, carried from `cpp-final:tools/emit/nevpt2_reference.py` and `nevpt2_golden.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_reference.py` |
| `qd_nevpt2/` (`<case>/<array>.npy`, `<case>/pair_<I>_<J>/<array>.npy`, `qd_nevpt2.json`) | `fb_mrpt::nevpt2`'s quasi-degenerate tests: per case the shared DF inputs (B blocks, h1eff, orbital energies), the signed CI vectors, every ordered pair's transition dm1, dm2, dm3, f3ca and f3ac, per class the transition norms and SC and PC couplings, and SC's and PC's H_eff, eigenvalues and eigenvectors; H₂CO SA-2 at equal and unequal weights, the skew H₂CO SA-3 at equal and at dynamic weights (β = 3), and three hydrogen cases checked by the brute force over every determinant ("`qd_nevpt2/`" below has the layouts and gates) | `tools/emit/qd_nevpt2_reference.py`, carried from `cpp-final:tools/emit/qd_nevpt2_reference.py` and `nevpt2_transition_golden.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/qd_nevpt2_reference.py` |
| `qd_nevpt2_uniform/` (`qd_nevpt2_uniform.json`, `<case>/{heff,couplings,dropped}.npy`, for every `qd_nevpt2/` case, the open-shell doublets and triplets at their (N_α, N_β) among them) | `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s `the_uniform_heff_is_the_generators`: the uniform PC-QD-NEVPT2 (one perturber space for every root, `fb_mrpt::nevpt2::pc`'s "The uniform solve") over the case's committed pair RDMs, roots and blocks at h = diag(`casci_energies`): H_eff (n × n), each class's coupling C[M, N, k] (bra M, ket N, `Class::ALL`'s order) and each class's dropped count of the union solve; the manifest the cases, files, bars and each case's gate misses (#4427, #4684, #4688) | `tools/emit/qd_nevpt2_uniform_reference.py` over `tools/emit/qd_nevpt2_uniform.py`: `OMP_NUM_THREADS=7 uv run --frozen --group tools python tools/emit/qd_nevpt2_uniform_reference.py` (about two minutes); gated by the committed RDMs equal to a fresh `transition_rdms` (1e-12), the block restriction equal to the committed `pc_couplings` and `pc_heff2` (1e-10) and, on the three hydrogen cases and the two open shells, the RDM-level solve equal to the union brute force over every determinant of the rebuilt state (1e-10); guarded by `tests/pytest/test_qd_nevpt2_uniform_reference.py` |
| `qd_nevpt2_uniform/separability/` (a `qd_nevpt2/` case's inputs and `pair_{0,1}_{0,1}/` RDMs) and `qd_nevpt2_uniform.json`'s `properties` | `mrpt/gpu/tests/device/nevpt2_uniform_properties_device.rs`: two non-interacting H₄ (STO-3G, 1 inactive / CAS(2,2) / 1 virtual each, each fragment's (pq\|rs) factored exactly into B and the two stacked over disjoint auxiliary rows, so every integral between them is zero) and the model space {0_A, 1_A} ⊗ 0_B, the supersystem's inputs with fragment A's two uniform eigenvalues and B's single-state PC energy; and on `qd_nevpt2/h8_sto3g_sa3_polished` each root's state-specific and uniform C_NN, the roots whose uniform denominators are all positive, and per class its metric dimension d, the union's kept count and each root's (#4689) | the same generator, `--only properties --out <dir>` for the properties alone (about 25 s); gated by the supersystem equal to the fragments (1e-10), each qualifying root's state-specific C_NN at or above its uniform one (1e-12), the Weyl bound on the metric spectra (1e-12 of σ₁) and the kept counts equal to the solves' dropped ones; guarded by the same pytest file |
| `qd_nevpt2_uniform_nac/` (`qd_nevpt2_uniform_nac.json`, `<case>/pt2_density.npy`, on `h6_631g_sa2`, `h8_sto3g_sa3_polished` and `h8_ring_sto3g_sa3_polished`) | The uniform PT2 transition density's test (#4875; no test reads it yet): the uniform PC-QD-NEVPT2's first-order wave functions Ψ⁽¹⁾_M (one perturber space for every root) built in the full determinant space of the case's rebuilt state by the union brute force, and [M, N, x, y] = ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩, E_xy spin summed, every ordered pair with the diagonal, over all n_mo orbitals, (n, n, n_mo, n_mo) `'<f8'` in Fortran order, `qd_nevpt2_nac/brute_force/`'s layout and phase rule over `qd_nevpt2/`'s committed roots; the manifest the cases, bars and each case's gate misses (#4871) | `tools/emit/qd_nevpt2_uniform_reference.py --only pt2_density` (about 45 s on 6 threads, the H6 solve most of it; a full run writes it too): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/qd_nevpt2_uniform_reference.py --only pt2_density`; gated by the rebuilt roots equal to the committed ones (1e-10, which signs them alike; at most 1.1e-11) and those keeping the phase rule, ⟨M\|V\|Ψ⁽¹⁾_N⟩ class by class equal to `qd_nevpt2_uniform/`'s committed `couplings` (1e-10; at most 1.5e-14), and every element outside the (t, i), (a, t) and (a, i) blocks exactly zero |
| `dyall_offroot/` (`dyall_offroot.json`, `<case>/pair_<I>_<J>/k_<class>.npy`, and `random_4o4e_seed7/`'s `h1e`, `h2e`, `ci` and `pair_<I>_<J>/{dm1,dm2,dm3,f3ca,f3ac}`) | `mrpt/gpu/tests/device/nevpt2_dyall_offroot_device.rs`: each class's Dyall block K^(I,J) = ⟨I\|μ† [H_act, ν]\|J⟩ (Sr, Si, Sijr, Srsi, Srs, Sij, Sir; row-major d × d in `pc_dyall`'s layout, Sir's the 2 × 2 blocks of its two spin couplings) over every ordered pair of roots, as plain inner products of the explicit FCI vectors μ\|I⟩ and ν\|J⟩ in the active space, on a seeded random CAS(4,4) (two singlet roots, its inputs written here) and `qd_nevpt2/`'s `h8_sto3g_sa3_polished` (its h1e, h2e, roots and pair RDMs read from there, not copied); gated by the oracle equal to `pc_dyall` on a root (1e-10) and H₈'s committed RDMs to a fresh `transition_rdms` over its committed roots (1e-12) (#4426) | `tools/emit/dyall_offroot_reference.py`, the port of `experimental/invariant_nevpt2/oracle.py`'s K: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dyall_offroot_reference.py` (seconds) |
| `nevpt2/nevpt2_open_shell.json`, `nevpt2/h2o_cation_ccpvdz_cas54/`, `nevpt2/ch2_triplet_ccpvdz_cas65/` | `fb_mrpt::nevpt2`'s open-shell tests (#3285): `nevpt2/`'s arrays, dm3, f3ca and f3ac among them, for the lowest root of the molecule's spin S at M_S = S, `nelecas` [N_α, N_β], over a DF-CASSCF from the DF-ROHF polished to \|g\| < 1e-10: the water cation (`examples/water_cation.xyz`, a doublet, CAS(5,4)) and methylene (`casscf_gradient_reference.METHYLENE`, a triplet, CAS(6,5)), cc-pVDZ over cc-pVDZ-JKFIT; PySCF's SC at `nelecas = (n_alpha, n_beta)` and block2's PC at the same spin, `nevpt2/`'s gates and two more: ⟨S²⟩ = S(S+1) to 1e-8, and the spin-summed dm1, dm2 and dm3 equal to the dense M_S = S − 1 component's to 1e-10 (#3275) | `tools/emit/nevpt2_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_reference.py --only open_shell` |
| `qd_nevpt2/qd_nevpt2_open_shell.json`, `qd_nevpt2/h2o_skew_cation_sto3g_sa3/`, `qd_nevpt2/ch2_triplet_sto3g_sa3/` | `fb_mrpt::nevpt2`'s open-shell quasi-degenerate tests (#3285): `qd_nevpt2/`'s arrays and pairs for an SA-3 over the lowest roots of the molecule's spin S at M_S = S from the DF-ROHF, the record's `nelecas` the total and `nelecas_alpha_beta` [N_α, N_β]: the water cation (CAS(5,4)) and methylene (CAS(6,5)) in STO-3G over cc-pVDZ-JKFIT, at `casscf_gradient_reference`'s `WATER_SKEW` and `METHYLENE`, both off their symmetry (at `examples/water_cation.xyz`'s C2v geometry the SA-3 breaks the mirror and lands in either of two mirror-image minima), one virtual each, so both are checked by the brute force over every determinant; unlike the closed shells, the active orbitals are the SA-CASSCF's state-averaged natural orbitals by descending occupation, each signed so its first AO coefficient within 1e-8 of its largest is positive, since the SA-CASSCF's own active gauge moves between threaded runs and flips the couplings' signs; `qd_nevpt2/`'s gates, ⟨S²⟩ and the M_S comparison among them (#3275) | `tools/emit/qd_nevpt2_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/qd_nevpt2_reference.py --only open_shell` |
| `nevpt2_gradient/nevpt2_gradient.json` | The single-state SC- and PC-NEVPT2 gradient's tests (#3327): skew H₂O CAS(4,4) and H₂CO CAS(6,6) in cc-pVDZ, the numerical gradients of PySCF's DF SC-NEVPT2 and block2's PC-NEVPT2 total energies and of the DF-CASSCF's, each re-converged at every displaced geometry, Richardson values with error bars ("`nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/nevpt2_gradient/nevpt2_gradient.json`, written by `cpp-final:tools/emit/nevpt2_gradient_reference.py` (PySCF and block2; not ported, the data is frozen) |
| `nevpt2_gradient/nevpt2_gradient_frozen_core.json` | The single-state SC- and PC-NEVPT2 gradient's frozen-core test (#3531): `nevpt2_gradient.json`'s skew H₂O with its O 1s frozen (`frozen_core = 1`), the same differences of the frozen-core energies ("`nevpt2_gradient/`" below) | `tools/emit/nevpt2_gradient_reference.py` (PySCF and block2; the port of the tag's generator with a frozen-core mode), `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_gradient_reference.py`, about 75 s |
| `qd_nevpt2_gradient/<case>.json`, `qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json` | The SC- and PC-QD-NEVPT2 gradient's tests (#3330): central differences of this tree's own QD-NEVPT2 energies, every H_eff eigenstate, and of each DF-SA-CASSCF root's, along three seeded directions (every Cartesian component on two cases), Richardson values with error bars that carry the energies' noise; and the single-state cross-check against `nevpt2_gradient.json` ("`qd_nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_gradient/`, written by `cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient`, C++ on a GPU; not ported, the data is frozen) |
| `qd_nevpt2_gradient/qd_nevpt2_frozen_core.json` | The frozen-core QD-NEVPT2 gradient's case (#3330): SC- and PC-QD-NEVPT2 with the lowest SA-canonical core orbitals frozen on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` and `h2co_skew_ccpvdz_sa3`, per class the diagonal couplings, H_eff, its eigenvalues and eigenvectors ("`qd_nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2/qd_nevpt2_frozen_core.json`, written by `cpp-final:tools/emit/qd_nevpt2_reference.py --frozen-core` (PySCF's class functions over the sliced integrals, block2's `frozen`; #3272 ported that generator without this mode) |
| `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json` | `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s `frozen_core_states_are_the_differences` (#3794): `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3` geometry (the skew H₂CO SA-3, CAS(4,3), equal weights, cc-pVDZ / cc-pVDZ-JKFIT) at `[nevpt2] frozen_core = true` (the C and O 1s), this tree's own `[nevpt2] quasi_degenerate` run by the `free-breakfast` binary, SC and PC over one CASSCF, at R0 (H_eff, its eigenvalues and vectors, the guard's energies; `qd_nevpt2_frozen_core.json`'s QD energies at 1e-7) and along one committed rigid-free unit displacement d: each QD state's d · ∇E_K, its five-point difference at h = 2.5e-4 bohr with its error estimate under 1e-6, beside its Hellmann-Feynman form and the H_eff and overlap couplings; held to its schema by `tests/pytest/test_qd_nevpt2_gradient_frozen_core_reference.py` | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case frozen_core` (the binary built release, on one card holding its locks): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case frozen_core` |
| `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json`, `qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json`, `qd_nevpt2_uniform_gradient/psb3_meci_ccpvdz_sa3.json` | The uniform PC-QD-NEVPT2 gradient's and coupling's physical points (#4870; `docs/nevpt2.md`, "The uniform perturber space"), for #4878, #4880 and #4881, and `mrpt/gpu/tests/device/nevpt2_qd_uniform_point_device.rs`'s forward (#5160): each case's CASSCF roots and R0 uniform QD energies at 1e-7 and its dropped counts exactly, the water cation's open shell among them: this tree's own `[nevpt2] perturbers = "uniform"` run by the `free-breakfast` binary, one PC run a point, on `qd_nevpt2.json`'s skew H₂CO SA-3 (CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT) at equal weights (`equal`), at `dynamic_weights_beta = 3` (`beta3`) and with the C and O 1s frozen (`frozen`); on `qd_nevpt2_open_shell.json`'s skew water cation SA-3 of the three lowest doublets (STO-3G, `qd`); and on PSB3 at its CASSCF S1/S0 intersection (`experimental/invariant_nevpt2/systems/psb3_meci/meci.xyz`, charge +1, CAS(6,6) SA-3 at equal weights, cc-pVDZ / cc-pVDZ-JKFIT, the CASSCF gap 4.7e-7 Eh at R0, `conv_tol_grad` 5e-10 where its CI solve stalls under 1e-10's), `gradient` alone. At R0 H_eff, its eigenvalues and vectors and the weights, and where `qd_nevpt2_uniform.json` has the case (equal, β = 3, the water cation) its uniform QD energies at 1e-7 (at most 2.2e-11 as written). Along one committed rigid-free unit displacement d: each QD state's d · ∇E_K beside its Hellmann-Feynman form R_Kᵀ (d · ∇H_eff) R_K, and but at PSB3 the coupling's numerator d · h_PQ and d · (d^NEV + d^CAS), by five-point differences at h = 2.5e-4 bohr, each with its three-point value, its five-point value at 2h and the error estimate \|five(h) − five(2h)\| + 1e-10 / h, under 1e-6 (the largest 7.3e-7, the water cation's), the Hellmann-Feynman form and the overlap coupling's antisymmetry within 1e-6 (at most 3.9e-8 and 1.2e-8). Roots matched by CI overlap but at PSB3, whose degenerate pair turns freely between points and whose H_eff is carried into R0's roots by the overlaps, S H_eff Sᵀ; the QD states matched over the span by R_K(R0)ᵀ S R_K(R) over 0.99, a swap refused, and the union solve's dropped counts fixed | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform`, `--case uniform_open_shell`, `--case uniform_psb3` (the binary built release, on one CUDA card holding its locks; 34 runs in about 40 s of binary time on an RTX 3080): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform` |
| `qd_nevpt2_nac/brute_force/<case>.json`, `qd_nevpt2_nac/brute_force/<case>/{sc,pc}_pt2_density.npy` | The PT2 transition density's tests (#3317) and the QD-NEVPT2 coupling's (#3334): on `qd_nevpt2/`'s three hydrogen cases, the first-order wave functions built in the full determinant space, the PT2 transition density ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩ over every ordered pair, and central differences of the whole coupling d_PQ and of d^PT2 alone along three seeded directions (every Cartesian component on the ring), Richardson values with error bars ("`qd_nevpt2_nac/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_nac/brute_force/`, written by `cpp-final:tools/emit/qd_nevpt2_nac_reference.py` (PySCF, one thread; not ported, the data is frozen) |
| `qd_nevpt2_nac/coupling/<case>.json` | The QD-NEVPT2 coupling's tests (#3334): central differences of the interstate coupling h_PQ (its reference and PT2 parts apart), of the zeroth-order coupling d^NEV + d^CAS and of the roots' own overlaps (QD off), every pair of H_eff's eigenstates, SC and PC, on skew H₂CO SA-3 at equal and 0.4/0.4/0.2 weights and the H₈ ring, Richardson values with error bars ("`qd_nevpt2_nac/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_nac/coupling/`, written by `cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient --coupling`, C++ on a GPU; not ported, the data is frozen) |
| `nevpt2_hessian/{h2co_skew_sto3g,nh3_cs_sto3g,h2co_neardeg_sto3g,hcn_sto3g}.json` | The one-root SC and PC Hessian's tests (#3363, #3365): semi-numerical Hessians of PySCF's DF SC-NEVPT2, block2's PC-NEVPT2 and the DF-CASSCF energies, re-converged at every point, each element with its recorded bar; `tests/host/nevpt2_hessian_references.rs` reads each through `tests/common/nevpt2_hessian.rs` ("`nevpt2_hessian/`" below) | Carried unedited from `cpp-final:test/gtest/data/nevpt2_hessian/`, written by `cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py` (PySCF and block2; not ported, the data is frozen) |
| `nevpt2_hessian/{h2co_skew_ccpvdz_sa3,h2co_skew_ccpvdz_sa3_weighted,h2co_skew_ccpvdz_sa3_w424,h4_631g_sa2,h2nb_sto3g_sa2,h2nb_sto3g_sa2_hessian,nh3_c3v_631g_sa2_degenerate}.json` | The fixed-weight QD state Hessian's tests (#3368, #3370, #4153): semi-numerical Hessians of the C++ tree's analytic SC- and PC-QD-NEVPT2 gradients, every state and pair at fixed W, each element with its recorded bar ("`nevpt2_hessian/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_hessian/`, written by `cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py` over the C++ driver `cpp-final:tools/qd_nevpt2_hessian/` (on a GPU; not ported, the data is frozen) |
| `nevpt2_hessian/{nh3_c3v_631g,nh3_near_631g,nh3_split_631g,ch4_td_631g,ch4_split_631g,hexatriene_sto3g,qd_nh3_c3v_631g_sa2,qd_nh3_near_631g_sa2}.json` | The degenerate-pair PC Hessian's tests (#3367, #3369, #3370): the C++ tree's numerical `[hessian]` over its analytic PC (and PC-QD state) gradient at degenerate, near-degenerate and clustered inactive orbitals, each element with its recorded bar ("`nevpt2_hessian/`" below) | Carried unedited from `cpp-final:test/gtest/data/pc_nevpt2_degenerate/`, written by `cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py` (the C++ `free-breakfast` binary on a GPU; not ported, the data is frozen) |
| `nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json` | The dynamically weighted QD state Hessian's tests (#3343; `docs/nevpt2_hessian.md`, "The bars": a state's H·d against twice the recorded error estimate plus 1e-7): `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3_dw` (the skew H₂CO SA-3, CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT) at `[casscf] dynamic_weights_beta = 3`, directional second derivatives H·v of this tree's own analytic dynamically weighted SC- and PC-QD-NEVPT2 gradient (#3333) run by the `free-breakfast` binary, a fourth-order central stencil at h, h/2 and h/4 (SC h = 3.125e-4 bohr, the golden's; PC 1e-2, past its state 1's noise), every point's CASSCF started from R0's files (`[casscf] start = "input"`) and guarded (each root's CI overlap with R0's and the active space's least singular value over 0.99, H_eff's eigenvalues and the mix continuous, PC's dropped counts fixed). `dw`: every state, both schemes, along six seeded orthonormal directions; `full`: PC state 0's whole Cartesian Hessian, symmetric within its bars; `zero`: SC state 0 along the first direction at β = 1e-9, #3342's `nevpt2_hessian/h2co_skew_ccpvdz_sa3.json` contracted with v within the two bars. Each element carries the ladder's error estimate, \|D(h/2) − D(h/4)\| where its ratio is judged in (12.8, 19.2), else the noise floor 20 σ_g (gain(h/2) + gain(h/4)), σ_g from four restarts of R0; all under 5e-7 hartree/bohr² (the largest 1.8e-7, PC state 1's floor). Each ladder's eight gradients are recorded; `tests/pytest/test_dw_qd_nevpt2_hessian_reference.py` recomputes and judges every ladder from them | `tools/emit/dw_qd_nevpt2_hessian_reference.py`, on one CUDA card holding its lock, the binary built release, 425 runs in about 8 minutes on an RTX 3080: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_hessian_reference.py --binary target/cuda/release/free-breakfast` |
| `nevpt2_hessian_open_shell/h2o_skew_cation_sto3g.json` | The doublet's NEVPT2 Hessian tests (#3372; #4157; `docs/nevpt2_hessian.md`, "Open shells", "The bars"): #3335's doublet, `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3` geometry (the skew water cation, CAS(5,4) at N_α = 3, N_β = 2 from the DF-ROHF, STO-3G / cc-pVDZ-JKFIT), second derivatives of this tree's own analytic open-shell SC- and PC-NEVPT2 gradient (#3335) run by the `free-breakfast` binary, `dw_qd_nevpt2_hessian_reference.py`'s fourth-order central stencil at h, h/2 and h/4 (h = 1e-2 bohr for the one-root Hessians; 6.25e-4 for the QD, whose SA-3 meets another minimum between 0.01 and 0.02 bohr along one direction and bends the gradient near it), its ladder judge and noise floor, every point's CASSCF started from R0's files and guarded (roots and active space by overlap over 0.99, H_eff's eigenvalues and mix continuous, PC's dropped counts fixed) and gated at a minimum: the coupled orbital-CI Hessian of PySCF's DF-CASSCF over the same fit at the binary's orbitals has its least eigenvalue over 1e-4 (`nevpt2_reference.coupled_minimum`, #3712). `ss`: the one-root SC and PC Hessians whole (column j along e_j), each symmetric within its bars; `qd`: every QD state of the SA-3 at equal weights, SC and PC, H·v along six seeded orthonormal directions (three roots: the lowest two doublets are of different Cs irreps and never couple). At R0 each analytic gradient contracted with `nevpt2_gradient_open_shell.json`'s d is its difference within 1e-6, and the QD energies the golden's within 1e-7. Each element carries the ladder's error estimate, all under 5e-7 hartree/bohr² (the largest 2.6e-7, QD SC state 1's floor; every ladder under its floor, none judged); each ladder's eight gradients are recorded; `tests/pytest/test_open_shell_nevpt2_hessian_reference.py` pins the bytes, recomputes and judges every ladder from them | `tools/emit/open_shell_nevpt2_hessian_reference.py`, on one CUDA card holding its lock, the binary built release, 472 runs in about 10 minutes on an RTX 3080: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/open_shell_nevpt2_hessian_reference.py --binary target/cuda/release/free-breakfast` |
| `nevpt2_hessian_uniform/h2co_skew_ccpvdz_sa3.json` | The uniform QD-NEVPT2 Hessian's tests (#4882, read by #4883; `docs/nevpt2_hessian.md`, "The bars"): `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3` geometry (the skew H₂CO SA-3, CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT) under `[nevpt2] perturbers = "uniform"`, PC alone, directional second derivatives H·v of every QD state of this tree's own analytic uniform gradient (#4880) run by the `free-breakfast` binary, `dw_qd_nevpt2_hessian_reference.py`'s fourth-order central stencil at h, h/2 and h/4 (h = 1e-2 bohr, its PC step), ladder judge, noise floor and guard (roots and active space by overlap over 0.99, H_eff's eigenvalues and mix continuous, the union solve's dropped counts fixed), along six seeded orthonormal directions. `equal`: equal weights, all three states from one run a point (`[gradient] roots = [0, 1, 2]`); `beta3`: `dynamic_weights_beta = 3`, a run a state (the binary takes `roots` at fixed weights alone). At R0 the QD energies are `qd_nevpt2_uniform.json`'s within 1e-7 (off by 7.7e-12 at most), the weights `qd_nevpt2.json`'s, and each gradient along `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json`'s d that file's difference within 1e-6. Every ladder settles, every error estimate under 5e-7 hartree/bohr² (the largest 2.4e-8, `beta3` state 2); each ladder's eight gradients are recorded; `tests/pytest/test_uniform_nevpt2_hessian_reference.py` pins the bytes, recomputes and judges every ladder from them | `tools/emit/dw_qd_nevpt2_hessian_reference.py --uniform`, on one CUDA card holding its lock, the binary built release, 212 runs in about 4 minutes on an RTX 3080: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_hessian_reference.py --uniform --binary target/cuda/release/free-breakfast` |
| `nevpt2_hessian_uniform/h2o_skew_cation_sto3g_sa3.json` | The uniform QD-NEVPT2 Hessian's open-shell tests (#4882, read by #4883; `docs/nevpt2_hessian.md`, "Open shells", "The bars"): `nevpt2_hessian_open_shell/`'s skew water cation SA-3 (the three lowest doublets at equal weights, CAS(5,4) at N_α = 3, N_β = 2, STO-3G / cc-pVDZ-JKFIT) under `[nevpt2] perturbers = "uniform"`, PC alone, H·v of every QD state of this tree's own analytic uniform gradient (#4880), all three from one run a point, along `open_shell_nevpt2_hessian_reference.py`'s six seeded directions, its stencil at h, h/2 and h/4 (h = 3.125e-4 bohr, the state-specific QD's over 2: the uniform gradient's lower noise exposes the truncation at 6.25e-4 along the SA-3's soft directions), guard and minimum gate (the coupled orbital-CI Hessian's least eigenvalue over 1e-4, the least 4.7e-3); the CASSCF to ‖g‖ < 1e-13, so the noise restarts and the displaced points stop alike (σ_g follows where they stop). At R0 each gradient along `qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json`'s d is that file's difference within 1e-6 (off by 1.5e-9 at most) and the QD energies `qd_nevpt2_uniform.json`'s within 1e-7 (2.2e-11). Every ladder under its floor, every estimate under 5e-7 hartree/bohr² (the largest 3.3e-8, state 0's floor); each ladder's eight gradients are recorded; `tests/pytest/test_uniform_nevpt2_hessian_reference.py` pins the bytes, recomputes and judges every ladder from them | `tools/emit/open_shell_nevpt2_hessian_reference.py --uniform`, on one CUDA card holding its lock, the binary built release, 53 runs in about 2.5 minutes on an RTX 3080: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/open_shell_nevpt2_hessian_reference.py --uniform --binary target/cuda/release/free-breakfast` |
| `nevpt2_cubic/directional.json`, `nevpt2_cubic/directional_<case>.npy`, `nevpt2_cubic/directional_<case>_differences.npy` | The NEVPT2 cubic's totals (`docs/nevpt2_cubic.md`, "The bars", #5202, #5209, #5224); `tests/host/nevpt2_cubic_reference_guard.rs`, its guard; each case Σ_z E^xyz v_z along one seeded unit v (`seed`, `direction`), R(h) and D(h), D(2h), D(4h), with the ratio, the bound (truncation and rounding at the Hessian error ε: the measured one, never under the response tolerance's 2 max ‖z^y‖ τ at `max_lambda`, under PC plus the kept span's repeatability, `kept_repeatability`, of the parts' largest element at a QD state and of the Hessian's at one root, #5941), the centre's Hessian and energies, its `xyz` and `config`, and the inputs' hash; cc-pVDZ / cc-pVDZ-JKFIT but the doublet's, every electron correlated, unscreened, PC at `[hessian] pc_floor`'s default. **One root**, `sc` and `pc`: the harness's point (#5208), the skew water `h2o_skew_ccpvdz` (`adjoint_xy_device.rs`'s `SKEW_WATER`), CAS(4,4) over the RHF orbitals [2, 3, 5, 6]; ratio 4.001 PC, 3.983 SC, bound 1.8e-6 of a largest element 1.36 under PC, 1.4e-5 of 26.5 under SC; h = 5e-3 bohr under PC and 1e-4 under SC, whose virtual pair 3.0e-3 Eh apart mixes within t_mix = 1.36e-2 bohr (`mix_step`): at h = 5e-3 SC's ratio is 1.9. **A QD state**, `qd_<equal|unequal|dynamic>_<sc|pc>`: the SA-3 over the skew H₂CO (`casscf_nac.json`'s `h2co_skew_ccpvdz_sa3` geometry, C₁), CAS(4,3) frontier, at equal weights, at (0.5, 0.3, 0.2) and at `[casscf] dynamic_weights_beta = 3` (`dynamic_weights_beta`, the converged `weights`); state 2 in each, the state whose smallest gap |Δ_Q| is largest (#5684's rule), followed along the ladder by its H_eff order (`follow`, the least tr(D W^P(s) D W^P(0)) over the roots' sign patterns D, the CI vectors' gauge, over ½), with `state`, `eigenvalues`, `w`, `rho`, `gaps`, `term_ii_share` and the roots' `casscf_energies`; ratio 3.999, 4.010 and 3.996 PC, 3.968, 4.005 and 4.000 SC (equal, unequal, dynamic), bound 3.0e-6, 2.5e-5 and 4.4e-5 of 1.00, 0.98 and 0.96 under PC, 1.2e-5, 2.8e-6 and 5.3e-6 of 1.10, 1.16 and 0.97 under SC; h = 5e-3 under PC, and under SC 4e-4 at equal weights, 2e-4 at unequal and 1e-4 at dynamic, the least of 1e-4 · 2^k whose ratio settled, within a twentieth of t_mix. **A doublet**, `doublet_<sc|pc>` and `qd_doublet_sc`: the skew water cation (`SKEW_WATER`, charge 1, multiplicity 2) in STO-3G / cc-pVDZ-JKFIT, CAS(5,4), each run's CASSCF gated at a minimum (the coupled orbital-CI Hessian's least eigenvalue over 1e-4, `curvature`), at one root and at state 2 of its SA-3 of doublets (SC alone), under SC v's in-plane part (Cs); ratio 4.001 PC, 3.971 and 4.001 SC, bound 6.0e-6 of 1.52 under PC, 3.4e-7 of 1.55 and 1.7e-5 of 27.3 under SC; h = 2.5e-3 under PC, 8e-4 and 1e-4 under SC | `tools/emit/nevpt2_cubic_reference.py`, the Richardson central difference of the `free-breakfast` binary's analytic SC- and PC-NEVPT2 Hessian (of the QD state, `[hessian] root`), the CASSCF reconverged from the SCF's orbitals at each point, refused off a ratio of 4 within a fifth, under PC off a class's kept eigenvalue moved past a factor 2, at a QD state off the rule's state or a changed order, at a doublet off a minimum: 110 Hessians, 1511 s on a GH200; the json's `provenance.command` |

The PySCF generators read the tree's own `data/basis` and `data/aux_basis`
JSON. `tests/pytest/test_casscf_gradient_reference.py` holds the gradient's
two files to their generators' schema and case list, and (slow, the `tools`
group) reruns both against the committed files: energies 1e-9 hartree,
gradients 1e-8 hartree/bohr, z 1e-7 in magnitude.
`tests/pytest/test_casscf_hessian_reference.py` does the same for
`casscf_hessian.json` and `casscf_hessian_directional.json`: each water
array 1e-8 of its largest element, H·d 1e-7 hartree/bohr².
`tests/pytest/test_casscf_nac_reference.py` does the same for
`casscf_nac.json`: energies 1e-9 hartree, couplings 1e-8 bohr⁻¹.
`tests/pytest/test_dw_casscf_derivative_reference.py` does the same for
`dw_casscf_derivatives.json`: energies and weights 1e-9, the directional
derivatives 1e-6. `tests/pytest/test_dw_casscf_hessian_reference.py` does
the same for `dw_casscf_hessian.json`: energies and weights 1e-9, H · d
1e-7 hartree/bohr².
`tests/pytest/test_casscf_dipole_derivative_reference.py` holds
`casscf_dipole_derivative.json` to its generator's schema and case list:
R₀'s energies the Hessian fixtures' to 1e-9, each error estimate
recomputed from `coarse` and under 1e-7 e, and each sum over atoms less
the charge under 1e-7 e; and (slow) reruns one case of each gradient's
machinery (`h2co_ccpvdz`, `h2o_631g`, `h2co_skew_ccpvdz_dw2_beta3`, by
`--only`): energies 1e-9 hartree, each dipole derivative 1e-7 e. The
whole regeneration, about an hour at eight threads, is the table's
command, run by hand.
`tests/pytest/test_casscf_dipole_relaxed_reference.py` does the same for
`casscf_dipole_relaxed.json`: R₀ `casscf_hessian.json`'s to 1e-9, each
dipole and its `coarse` recomputed from `field_energies`, each estimate
under 1e-7 e; and (slow) reruns it: energies 1e-9 hartree, each dipole
1e-7 e.

`tests/pytest/test_nevpt2_gradient_reference.py` holds the carried
`nevpt2_gradient/` and `qd_nevpt2_gradient/` files to their pinned bytes,
their schema and their error bars, their shared cases' reference energies
to `nevpt2/`'s and `qd_nevpt2/`'s at 1e-7 hartree, and each case's config
fragment under `fb-steps`' `tests/data/nevpt2_gradient/` to its geometry,
basis, space and weights, and the carried `nevpt2_hessian/` files to
their pinned bytes, layouts, ladders and bars ("`nevpt2_hessian/`" below),
and the carried `qd_nevpt2_nac/` files to their pinned bytes, schema, bars
and phase rule, and their reference energies to `qd_nevpt2/`'s and
`qd_nevpt2_gradient/`'s at 1e-7 hartree ("`qd_nevpt2_nac/`" below);
`doc_check/tests/fd_references.rs` lists each file with its generator at
the tag.

## `casscf_gradient.json`

All cc-pVDZ over `cc-pVDZ-JKFIT`, the CASSCF over a DF-RHF `_scf` sharing
its `with_df`, so PySCF's W is fitted as the energy is (each record's
`multiplicity` is 2S + 1); mc1step and mc2step
each converged, polished by Newton steps to |g| < 1e-10 and put in
canonical orbitals (`canonicalize(sort=True, cas_natorb=True)`, the CI
re-solved densely).

| `name` | Molecule | CAS, ncore | Weights | `from` (`casscf_df.json`) |
|---|---|---|---|---|
| `h2o_ccpvdz` | H₂O, C₂ᵥ | (4,4) over `active` [2, 3, 5, 6], 3 | [1] | `h2o_ccpvdz` |
| `h2o_skew_ccpvdz` | H₂O off symmetry | the same | [1] | — |
| `h2co_ccpvdz_sa2` | H₂CO | (4,3) frontier, 6 | [0.5, 0.5] | `h2co_ccpvdz_sa2` |
| `ch2_ccpvdz_rohf` | CH₂ triplet off symmetry, from the ROHF, its `_scf` the DF-RHF class at the ROHF's occupations | (6,6) frontier, 1 | [1] | `ch2_ccpvdz_rohf` |

Per case: `energies`, `energy` (weighted), `atoms` (bohr, gradient row
order), `orbitals` (`core_energies`, `virtual_energies`,
`natural_occupations`: what a test matches orbitals by, each gap over
1e-5, so an orbital is fixed up to its sign), `ci` (each root, n_alpha ×
n_beta strings in PySCF's `cistring` order), at a state average `pairs`
(the non-redundant (p, q), p > q, PySCF's packed row-major order; match by
(p, q), not by position), `roots` and `checks` (the generator's measured
rerun, parts' sum, translation, mc1step against mc2step, and a five-point
difference along two random displacements). Per root: `total` (n_atom ×
3, hartree/bohr) and `parts` (`kinetic`, `potential`, `overlap` (−W at
S′), `two_electron` (J, K, the active 2-RDM term and the aux response),
`nuclear_repulsion`; PySCF's own code with every other family of
derivative integrals zeroed, summing to `total`); at a state average
`responses` (`hamiltonian`, `orbital`, `ci`) and `z`: `orbital` (z_o over
`pairs`, κ_pq = z_pq), `ci` (z_c, one matrix per root of the average, in
`gen_g_hop`'s CI coordinates), `residual` (‖A z + b‖, the solve at
`conv_rtol` 1e-12) and `ci_overlap`. PySCF's A and b are each half this
tree's H and g on the orbital block; z is unchanged by the scale. No
AO-basis array is written, so the contraction-norm convention (the tree's
function is PySCF's times its norm d, `steps/tests/data/molecule.py`)
touches nothing here.

## `casscf_stretched.json`

The stretched C1 water (O–H 1.40 and 1.51 Å), CAS(4,4), 3 core, 6-31G /
cc-pVDZ-JKFIT: `h2o_631g_sa2_unequal` (0.7, 0.3), `h2o_631g_sa3` (equal)
and `h2o_631g_sa3_unequal` (0.5, 0.3, 0.2). The energy is the generator's
own (its docstring): the CASSCF along the Löwdin connection, C T(x) e^K,
the roots rotated within the singlet CI space, every derivative in λ exact,
taken from PySCF's start to a minimum (`descent`: PySCF's (0.7, 0.3)
solution is a saddle) and polished to |dE_SA/dλ| < 1e-12.

**`c`'s rows are in PySCF's AO order**, which sorts each atom's shells
by angular momentum: 6-31G's O is `1s 2s 3s 2p 3p` there and
`1s 2s 2p 3s 3p` in the tree, so a reader permutes the rows first
(`src/testing/mod.rs`'s `pyscf_rows`). The CI vectors and z
are over MOs and need nothing.

Per case: `weights`, `equal_weights`, `energies`, `e_sa`, `descent`,
`checks`, `roots` and `arrays` ('<f8' Fortran-order `.npy`): `c` (nao ×
nmo, **in the tree's normalization**, PySCF's rows divided by d) and `ci`
(n_det × nroots, determinant (ia, ib) at ia nb + ib, the roots diagonal in
their span). Per root: `energy`, `gradient` (n_atom × 3, the relaxed
energy's, the Lagrangian E_I + z·g_SA), `gradient_vs_fd` (against a
fourth-order difference of relaxed energies, h = 1e-3 bohr, under 1e-8),
at unequal weights `gradient_projected_vs_fd` (Θ projected out of z as
PySCF's solve does: 1e-10 at two roots, 2e-3 at three), and the arrays
`root<I>_z_orb` (nmo × nmo, K antisymmetric, C → C e^K, K_pq = κ_pq for
p > q over the non-redundant pairs), `root<I>_z_ci` (n_det × nroots,
column r root r's first-order change, projected off every root) and at
unequal weights `root<I>_z_theta` (nroots × nroots, antisymmetric, dc_r
gains Σ_s Θ_sr c_s). z solves A z = −∂E_I/∂λ over this energy's
parameters; its CI rows are the derivatives of the energy as written, not
the Z-vector's unweighted convention.

## `casscf_nac.json`

DF SA-CASSCF nonadiabatic (derivative) couplings, carried from
`cpp-final:test/gtest/data/casscf_nac/` with the unequal-weight case new.
All cc-pVDZ over `cc-pVDZ-JKFIT`, CAS(4,3) frontier (at the planar
geometry 1b1 π, 2b2 n and 2b1 π*), singlets, 6 core; each CASSCF over a
DF-RHF `_scf` sharing its `with_df`, from mc1step and from mc2step (to
1e-9 of each other), polished to |g| < 1e-10, put in canonical orbitals
and its CI re-solved densely, as `casscf_gradient.json`'s.

| `name` | Molecule | Roots, weights | Couplings | `from` (`casscf_df.json`) |
|---|---|---|---|---|
| `h2co_ccpvdz_sa2` | H₂CO, C₂ᵥ (`casscf_gradient.json`'s) | 2, [0.5, 0.5] | PySCF's, analytic | `h2co_ccpvdz_sa2` |
| `h2co_skew_ccpvdz_sa3` | H₂CO pyramidalized and twisted, C₁ | 3, [1/3, 1/3, 1/3] | PySCF's, analytic | — |
| `h2co_skew_ccpvdz_sa3_unequal` | the same | 3, [0.5, 0.3, 0.2] | directional, the overlaps' difference | — |

At the C₂ᵥ geometry many components vanish by symmetry; the skewed cases
have none that do, and pairs other than (0, 1). PySCF refuses unequal
weights in SA gradients and couplings, so the unequal case carries only
what the overlaps give.

**The DF route.** PySCF 2.14's `NonAdiabaticCouplings` derives from the
non-DF `grad.sacasscf.Gradients`. The generator's
`DFNonAdiabaticCouplings` derives from it and from
`df.grad.sacasscf.Gradients`: the NAC class's methods (transition RDMs in
place of a root's, core and nuclear terms removed, the CSF term), the DF
class's Lagrange terms, and a kernel that makes the Hellmann–Feynman
gradient the DF-CASSCF one. The total coupling matches a five-point
difference of the fitted states' overlaps (`checks.finite_difference`).
The C++ tool's fitting-set ladder (to cc-pVQZ-JKFIT, which the tree does
not carry) stays at the tag.

**Signs.** d_IJ changes sign with either state's phase. Each CI vector is
signed so that its first coefficient, in row-major (alpha string, beta
string) order, of magnitude within 1e-8 of its largest is positive; the
generator refuses a vector with a coefficient between 1e-8 and 1e-4 short
of its largest. Orbital signs are PySCF's. A test in its own orbitals
re-signs its CI vectors by the same rule, or compares d_IJ s_I s_J (s the
sign that aligns each of its CI vectors with `ci`). `h`, `total`, `etf`,
`csf`, `hellmann_feynman`, `lagrange`, the transition RDMs, `b`, `z` and
`directional` all flip with s_I s_J.

**Which state is the bra.** PySCF's docstring says `kernel(state=(ket,
bra))` is ⟨bra|∂ket⟩. The overlap difference shows the opposite:
`kernel(state=(I, J))` is ⟨I|∂J/∂R⟩ = h_IJ / (E_J − E_I) + d^CSF_IJ. Every
pair is written as `bra` I, `ket` J with that meaning.

Per case: `name`, `from`, `basis`, `aux_basis` (`name`, `file`, `sha256`,
`naux`), `charge`, `atoms` (`symbol`, `z`, `coord` in bohr, row order),
`electrons`, `nao`, `nmo`, `ncore`, `ncas`, `nelecas`, `weights`,
`energies`, `energy` (weighted), `orbitals` (`core_energies`,
`virtual_energies`, `natural_occupations`, as `casscf_gradient.json`'s),
`ci` (each root, n_alpha × n_beta strings in PySCF's `cistring` order,
signed as above), `couplings` (one record per ordered pair (I, J), I ≠ J,
sorted) and `checks`. At equal weights also `pairs` (the non-redundant
(p, q), p > q, PySCF's packed row-major order). At unequal weights also
`direction` (the unit displacement d, n_atom × 3), `step` (bohr) and
`arrays`: `c` (nao × nmo, '<f8' Fortran-order, **in the tree's AO order
and normalization**: PySCF's rows permuted from its by-l shell order to
the document's and divided by each function's contraction norm, as
`casscf_start.json`'s).

Per equal-weight pair, every vector n_atom × 3, row A, column k the
derivative along R_Ak, bohr⁻¹ (hartree/bohr for `h` and its halves):

| Key | Meaning |
|---|---|
| `bra`, `ket`, `energy_gap` | I, J and E_J − E_I (hartree) |
| `total` | d_IJ = ⟨I\|∂J/∂R⟩, the CSF term included (`use_etfs=False`) |
| `etf` | d_IJ without the CSF term, h_IJ / (E_J − E_I); translation-invariant |
| `csf` | d^CSF_IJ = `total` − `etf`: PySCF's `nac_csf` (not multiplied by the gap) |
| `h` | h_IJ, the `mult_ediff=True`, `use_etfs=True` numerator; symmetric in I, J |
| `hellmann_feynman` | h_IJ's Hellmann–Feynman half: PySCF's `grad_elec_active` at `sym_1`, `sym_2` |
| `lagrange` | h_IJ's multiplier half (`get_LdotJnuc`); `hellmann_feynman` + `lagrange` = `h` |
| `rdm` | `trans_1[p][q]` = ⟨I\|q†p\|J⟩, `trans_2` = ⟨I\|p†r†sq\|J⟩ flat row-major over (p, q, r, s) (`direct_spin1.trans_rdm12(c_I, c_J)`); `sym_1` = ½(γ + γᵀ), `sym_2` = ½(Γ_pqrs + Γ_qpsr) |
| `b` | `orbital`: `gen_g_hop_active`'s orbital gradient at `sym_1`, `sym_2` over `pairs` (PySCF's `2 pack(F − Fᵀ)`, equal to this tree's g); `ci_norm`, its CI part's norm |
| `z` | A z = −b at `conv_rtol` 1e-12: `orbital` over `pairs`, `ci` one matrix per root, `residual` ‖A z + b‖ |

Per unequal-weight pair: `bra`, `ket`, `energy_gap`, `directional` (d ·
d_IJ, the five-point difference of ⟨I(R₀)\|J(R₀ + h d)⟩, the displaced
states re-converged from Löwdin-carried orbitals and polished, each phased
to its own root), `three_point` (the three-point difference over the same
points) and `error_estimate` (|`directional` − `three_point`|; the
generator refuses one over 1e-6 bohr⁻¹).

`checks`, each asserted by the generator: at equal weights `rerun` (a
fresh coupling object, 1e-9), `antisymmetry` (1e-8), `pieces` (1e-10),
`etf_translation` (1e-8), `finite_difference` (`total` · d against the
overlaps' five-point difference, 1e-6); at unequal weights
`error_estimate` (the worst pair's, 1e-6) and `antisymmetry` (|s_IJ +
s_JI| of the differences, 1e-6). As written: `finite_difference` 2.4e-9
(SA-2) and 5.3e-8 (SA-3); the unequal case's `error_estimate` 2.4e-7 at
`step` 1e-3 bohr (5.6e-6 at the equal cases' 5e-3, over the bar), its
`antisymmetry` 2.6e-12. A rerun reproduces the C++ tree's couplings to
8.8e-11 bohr⁻¹; its `b` and `z` agree in magnitude to 2.8e-9 (an
orbital's sign is free between runs).

## `dw_casscf_derivatives.json`

The dynamically weighted DF-CASSCF (docs/casscf_gradient.md, "Dynamic
weights") of `casscf_nac.json`'s skew H₂CO (C₁, nothing vanishes by
symmetry), CAS(4,3), two singlets, cc-pVDZ over `cc-pVDZ-JKFIT`, at β = 3
and 10 Eh⁻¹. PySCF has no dynamically weighted method, so every number is
a difference over `dw_casscf_reference.py`'s outer loop (the fixed-weight
state average restarted with the sech² weights of its roots until none
moves by 1e-10, each solve polished to |g| < 1e-10).

Top level: `name`, `from`, `basis`, `aux_basis`, `atoms`, `electrons`,
`nao`, `nmo`, `ncore`, `ncas`, `nelecas` as `casscf_nac.json`'s,
`direction` (the unit displacement d, n_atom × 3: `casscf_nac.json`'s
unequal case's), `step` (bohr) and `cases`, one per β:

| Key | Meaning |
|---|---|
| `beta`, `weights`, `energies`, `energy` | The fixed point at R₀: the weights of its last solve (the sech² weights of `energies` to 1e-10), each root's energy and the weighted one |
| `gradient_norm`, `outer_iterations` | \|g\| at R₀ and the loop's iterations |
| `orbitals`, `ci`, `arrays` | As `casscf_nac.json`'s unequal case: canonical orbitals, the CI signed by its rule, `c` in the tree's AO order and normalization |
| `gradient` | Per `root`: `directional` (d · ∇E_I, the five-point difference of E_I over the displaced fixed points), `three_point`, `error_estimate` |
| `couplings` | Per ordered pair: `bra`, `ket`, `energy_gap`, `directional` (d · d_IJ, the five-point difference of ⟨I(R₀)\|J(R₀ + h d)⟩, each displaced root phased to its own at R₀), `three_point`, `error_estimate` |
| `displaced` | Per k = −2, −1, 1, 2: the fixed point at R₀ + k h d (`energies`, `weights`, `gradient_norm`, `outer_iterations`) |
| `checks` | `two_start` (mc1step's and mc2step's loops' energies and weights, 1e-9), `gradient_error`, `coupling_error` (the worst estimate, 1e-6), `antisymmetry` (\|s_01 + s_10\|, 1e-6), `displaced_gradient_norm` (1e-10) |

Each `error_estimate` is |`directional` − `three_point`| + 1e-10 / `step`,
the truncation's bound plus the points' error over the step; the generator
refuses one over 1e-6. As written, at `step` 1e-3 bohr: the worst
gradient estimate 2.5e-7 hartree/bohr and coupling estimate 3.4e-7
bohr⁻¹ (at 5e-3, root 0's gradient at β = 3 was 2.1e-6, over the bar,
though its five-point value moved by 2e-10), `two_start` 1e-13 and
`antisymmetry` 1e-12. The run takes about 13 minutes at eight threads.

## `dw_casscf_hessian.json`

The dynamically weighted DF-CASSCF Hessian's references
(docs/casscf_hessian.md, "Dynamic weights"), on `dw_casscf_derivatives.json`'s
skew H₂CO, CAS(4,3), two singlets, cc-pVDZ over `cc-pVDZ-JKFIT`, at β = 3
and 10 Eh⁻¹. PySCF has no dynamically weighted method, and a second
difference of energies is too coarse, so H_I · d is a first difference of
the dense analytic dynamically weighted gradient of
`tools/emit/casscf_hessian_prototype.py` (the mix v = e_I + u, z by
Woodbury), each point re-converged by its Newton on
F = Σ_r w_r(E) ∇E_r, the weights the roots' sech² at every step.

Top level: `name`, `from` (`dw_casscf_derivatives.json`), `basis`,
`aux_basis`, `atoms`, `ncore`, `ncas`, `nelecas` as that file's,
`direction_seed` (the second direction's), `step` (h, bohr), `error_bar`
and `cases`, one per β:

| Key | Meaning |
|---|---|
| `beta`, `weights`, `energies` | The fixed point at R₀, from that file's orbitals, CI and weights, re-converged to \|F\| < 1e-12; both agree with that file's to 1e-9 |
| `gradient` | Per root, the analytic gradient at R₀, n_atom × 3 (hartree/bohr) |
| `directions` | Per direction: `direction` (unit d, n_atom × 3) and per `root`: `hessian_direction` (H_I · d, the Richardson difference over R₀ + k h d, k = −2, −1, 1, 2), `three_point`, `error_estimate` (max \|five-point − three-point\|), `translation` (its largest sum over the atoms) |
| `checks` | `start` (energies and weights against the source, 1e-9), `gradient_guard` (the largest \|d · ∇E_I − the source's `directional`\| over that record's `error_estimate`, under 1), `r0_residual`, `displaced_residual` (\|F\|, 1e-10), `error_estimate` (the worst, 1e-7) |

As written, at `step` 6.25e-5 bohr (at 1e-3 root 0's estimate at β = 3
was 2.1e-7, and at 2.5e-4 root 1's at β = 10 along the second direction
5.1e-7, both over the bar; each scaled as h²): the worst estimate
3.9e-8 hartree/bohr² (that root), the rest under 4.2e-9; the guard's
largest miss 8.0e-9 hartree/bohr, 3.3% of its record's estimate; every
displaced \|F\| under 6.8e-12; H · d's sums over the atoms under
1.7e-10. The run takes about ten minutes at eight threads.

## `casscf_dipole_derivative.json`

The fixed-weight DF-CASSCF dipole derivative's references
(docs/casscf_hessian.md, "The dipole derivative"). The field couples to
the electrons alone, h → h + F · r, so root I's
∂μ_c/∂x = Z_A δ_kc − ∂(∂E_I/∂x)/∂F_c, the second term a difference in
the field of an analytic relaxed gradient that is re-solved at every
field point F = s h e_c, s = ±1, ±2, ±4. H₂CO (CAS(4,3) cc-pVDZ /
`cc-pVDZ-JKFIT`, `h2co_ccpvdz` and `h2co_ccpvdz_sa2`) takes PySCF's
`df.grad.casscf` / `df.grad.sacasscf`, the field entering through
`SCF.get_hcore` and the gradients' `hcore_generator`. The stretched
water (`h2o_631g`, `h2o_631g_sa3_unequal` at (0.5, 0.3, 0.2) and
`h2o_631g_sa3_mixed` at (0.4, 0.4, 0.2), its pair (0, 1) eliminated, and
`h2o_631g_sa3` at three equal weights, every pair eliminated: the
equal-pair term's control, #3301) takes `casscf_stretched_reference.py`'s exact gradient, because PySCF
refuses unequal weights. The skew H₂CO at dynamic weights
(`h2co_skew_ccpvdz_dw2_beta3` and `_beta10`, CAS(4,3), two singlets,
sech² weights) takes `casscf_hessian_prototype.py`'s dense dynamically
weighted gradient, and each field point's loop is converged to
\|F\| < 1e-11, with the weights re-set from the roots at every step.
Each R₀ is its Hessian fixture's (`r0_from`, the dynamic cases' by `beta`;
the orbitals and CI are there or in `dw_casscf_derivatives.json`).

Top level: `field_step` (h, a.u.), `offsets`, `error_bar`, `km_per_mol`,
`provenance` and `cases`:

| Key | Meaning |
|---|---|
| `name`, `gradient`, `basis`, `aux_basis`, `atoms` (`symbol`, `z`, `coord` in bohr), `charge`, `ncore`, `ncas`, `nelecas`, `weights`, `eliminated_pairs`, `energies` | The case and its R₀ |
| `r0_from` | `<file>:<case>`, the Hessian fixture whose R₀ this is (energies within 1e-9) |
| `checks` | `r0_energies` (against `r0_from`; at dynamic weights the energies' and weights' larger gap), `dipole_integrals` (`int1e_irp`'s derivative against a fourth-order difference of `int1e_r`), H₂CO's `polish_gradient` (the field points' largest \|g\|), the dynamic cases' `field_residual` (the field points' largest \|F\|, 1e-10) and `field_weights` (how far one more Newton step moves a field point's weights, 1e-10) |
| `beta` | The dynamic cases' β (Eh⁻¹); their `weights` are R₀'s sech² weights |
| `roots` | Per `root`: `energy`, `dipole_derivative` ([x][c], x = 3 A + k, e: the five-point difference over h and 2h), `coarse` (the same over 2h and 4h), `error_estimate` (\|`dipole_derivative` − `coarse`\| / 15 per element, the first's h⁴ truncation), `max_error_estimate`, `translation` (the largest \|Σ_A ∂μ_c/∂R_Ak − q δ_kc\|) |
| `harmonic` | `h2o_631g` alone: `hessian_from` (`casscf_hessian_h2o_631g_root0_hessian.npy`), `masses` (the most abundant isotopes'), `frequencies` (cm⁻¹, PySCF's `harmonic_analysis` of the symmetrized Hessian; an imaginary mode is negative, because the stretched water is not a minimum) and `intensities` (km/mol, `km_per_mol` · \|Σ_x L_xq ∂μ/∂x\|², L its `norm_mode`) |

As written, at h = 1.25e-4 a.u.: the worst estimate is 5.1e-9 e
(`h2o_631g_sa3_mixed` root 1), against 7.0e-8 at #3113's 2.5e-4. H₂CO's
estimates are under 4.5e-10 and every sum over atoms is under 3.4e-10.
The dynamic cases' estimates are under 5.3e-10 (β = 10, root 1), their sums
over atoms under 1.2e-10, their field points' \|F\| under 1.3e-11, and one
more Newton step moves their weights by at most 4.4e-12. The run takes
about seven minutes at eight threads for the fixed weights and twelve for
the dynamic ones (`--only` each), past them 50 minutes for `h2o_631g_sa3`
alone (R₀ ten, each of its 18 field points about two and a half), whose
estimates are under 1.0e-9 e and sums over atoms under 1.3e-11 e; its
`--only` run wrote `provenance.seconds`.

## `casscf_dipole_relaxed.json`

The relaxed dipole of each root of the stretched water's DF-CASSCF, the
check of `gradient::Tenants::lagrangian`'s D as the field's relaxed
density (#3382). μ_c = Σ_A Z_A R_Ac − ∂E_I/∂F_c about the xyz origin,
the derivative a five-point central difference over h and 2h of root I's
energy at h + F · r, F = s h e_c, s = ±1, ±2, ±4, each point re-solved
from `casscf_hessian.json`'s R₀ by `casscf_stretched_reference.py`'s
Newton to \|∂E_SA/∂λ\| < `energy_gradient` (1e-13: E_I is no stationary
point of the average, so its error is first order in the solve's). The
cases are `h2o_631g`, `h2o_631g_sa3_unequal` and `h2o_631g_sa3_mixed`
(pair (0, 1) eliminated). The file `casscf_dipole_derivative.json` is
not touched by this part.

Top level: `field_step`, `offsets`, `error_bar`, `energy_gradient`,
`provenance` and `cases`:

| Key | Meaning |
|---|---|
| `name`, `gradient`, `basis`, `aux_basis`, `atoms`, `charge`, `ncore`, `ncas`, `nelecas`, `weights`, `eliminated_pairs`, `energies`, `r0_from` | The case and its R₀, as in `casscf_dipole_derivative.json` |
| `nuclear` | Σ_A Z_A R_A, e bohr |
| `checks` | `r0_energies` (against `r0_from`) |
| `roots` | Per `root`: `energy`, `field_energies` ([c][s], E_I at F = s h e_c in `offsets`' order), `dipole` (e bohr, the difference over h and 2h), `coarse` (over 2h and 4h), `error_estimate` (\|`dipole` − `coarse`\| / 15 per component), `max_error_estimate` |

As written, at h = 1.25e-4 a.u.: the worst estimate is 7.7e-11 e and
the run takes about 10 s at eight threads.

## `caspt2/`

The CASPT2 references `fb_mrpt::caspt2`'s tests read, closed and open
shells ([`docs/caspt2.md`](../../../../docs/caspt2.md), "The bars"),
written by `tools/emit/caspt2_reference.py` and never hand-edited:

```bash
OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/caspt2_reference.py
```

`--document <manifest>` writes one of the four manifests and its cases
alone, the others untouched (the open-shell ones were written so, #4704);
`--only <case> --out <dir>` writes one case elsewhere (never here);
`tests/pytest/test_caspt2_reference.py` holds the files to this section and
reruns `h2o_631g_cas22_casscf`, `h2o_skew_631g_cas44_sa2` and
`nh2_631g_cas33_casscf` against them. `raspt2/`, the RAS references, is
`tools/emit/raspt2_reference.py`'s ("The RAS cases" below), and `hexs/`,
the core-excited ones, `tools/emit/hexs_reference.py`'s ("The core-excited
cases").
This section is that directory's README.

### The oracle

Nothing here comes from an RDM or a class formula. A reference (h, the
fitted B, the active CI vector) is laid out in determinants: every alpha
and beta string over the correlated orbitals with at most two core holes
and two virtual electrons, E_pq the sum of each spin's string excitation,
H|0⟩ the two-body H applied in that basis. Each class's functions
Ω|0⟩ = E_pq E_rs |0⟩ (below) are built as vectors there and projected off
the CAS space; then S = ⟨Ω_P|Ω_Q⟩, H0 = ⟨Ω_P|F̂|Ω_Q⟩ with
F̂ = Σ_pq f_pq E_pq, and b = ⟨Ω_P|H|0⟩ are inner products of them.

**Each class is solved** block by block (a block is a connected set of
its functions, one external tuple): the metric cut at PC-NEVPT2's floor,
max(1e-13, 100 ε √d) of the block's largest eigenvalue, H0 − E0 S
diagonalized in the kept range, its eigenvalues the denominators D. The
**uncoupled** class energy is −Σ y²/D over that basis. The **coupled**
total solves every class at once in those bases, couplings included, by a
dense LAPACK solve up to 6000 amplitudes (every case here) and MINRES to
a relative residual of 1e-13 past it, the residual measured and gated. The shifts and their corrections are `docs/caspt2.md`'s
("The shifts", "IPEA"): real D + ε, corrected E − ε⟨Ψ1|Ψ1⟩; imaginary
D + ε²/D, corrected E − ε² Σ y²/D; IPEA ½ ε s_P S_PP on each ± block's
diagonal, S_±'s, before the class solve (in the raw labels ½ ε s_P S_PQ
between each function and the others of its ± tuple, Sir's two blocks
and the unpaired classes on the raw diagonal; the goldens before #5393
held the raw diagonal for the paired classes too), s_P summed over the
function's active labels, γ_tt for each label created into and 2 − γ_tt for each
annihilated from (OpenMolcas's convention; the goldens before #4703 held
the swap), γ the state's own. Each case has one nonzero value of each:
`shifts` in the manifest, real 0.2, imaginary 0.2, IPEA 0.25.

The determinants are an alpha and a beta string set, of N_α and N_β
electrons, a state an (alpha, beta) matrix; a closed shell's two sets are
equal, so it takes the open shells' path (below).

### Orbitals and conventions

Orbitals are core, active, virtual, the frozen core the lowest core
columns. **Every array is in the oracle's orbitals**: the case's
orbitals with the core and the virtuals rotated to the eigenvectors of the
generalized Fock f = h + Σ_rs D_rs [(pq|rs) − ½(ps|rq)] in each block,
ascending (the whole core, frozen orbitals among them, before the lowest
are frozen); the active orbitals and the CI as the case gives them.
E0 = Σ_pq f_pq D_pq. The arrays depend on those orbitals' phases, the
energies do not, so a test reads h1, b and ci from here rather than
rebuilding them.

### The classes and their labels

Each class's functions are indexed by a label tuple, row-major in the
order given, i, j over the correlated core, r, s over the virtuals and
t, u, v over the active orbitals, each counted from its block's first
orbital (`labels` in the manifest gives each case's shape). Every label
is a function, coincident ones included (E_ri E_sj and E_sj E_ri are one
function at two labels): the cut drops the dependence.

| Class | OpenMolcas | Function | Labels |
|---|---|---|---|
| Sijrs | H | E_ri E_sj | (i, j, r, s) |
| Sijr | E | E_ti E_rj | (i, j, r, t) |
| Srsi | G | E_ri E_st | (r, s, i, t) |
| Srs | F | E_rt E_su | (r, s, t, u) |
| Sij | B | E_ti E_uj | (i, j, t, u) |
| Sir | D | E_ri E_tu (k = 0), E_ti E_ru (k = 1) | (i, r, k, t, u) |
| Sr | C | E_rt E_uv | (r, t, u, v) |
| Si | A | E_ti E_uv | (i, t, u, v) |

E_pq E_rs applies E_rs first. A class's functions run in its labels'
row-major order, and so does every array of it below: Sir's (i, r, k,
t, u), its spin coupling k at axis 2 (PC's (k, t, u) at an (i, r)).
Only these pairs share a Fock block; H0 between any other two classes,
and S between any two, is zero (a gate):

| Fock block | Class pairs |
|---|---|
| f_it | Si–Sij, Sr–Sir, Sir–Sijr, Srs–Srsi, Srsi–Sijrs |
| f_ta | Sr–Srs, Si–Sir, Sir–Srsi, Sij–Sijr, Sijr–Sijrs |
| f_ia | Si–Sijr, Sr–Srsi, Sir–Sijrs |

### Cases

Closed-shell singlets over the tree's `data/basis` JSON and
`data/aux_basis/cc-pVDZ-JKFIT.json`, every two-electron quantity over the
DF-RHF's fit. Water is `scf_reference.py`'s `WATER` (bohr, C2v), in the
manifest's `geometry_bohr`.

| case | basis | orbitals and CI | ncore (frozen) | CAS | nvirt | naux |
|---|---|---|---:|---|---:|---:|
| `h2o_631g_cas00_rhf` | 6-31G | DF-RHF, the determinant | 5 | (0, 0) | 8 | 116 |
| `h2o_631g_cas22_casscf` | 6-31G | DF-CASSCF, its CASCI vector | 4 | (2, 2) | 7 | 116 |
| `h2o_631g_cas22_random` | 6-31G | DF-CASSCF's rotated, its CI perturbed | 4 | (2, 2) | 7 | 116 |
| `h2o_631g_cas44_casscf` | 6-31G | DF-CASSCF, its CASCI vector | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_random` | 6-31G | DF-CASSCF's rotated, its CI perturbed | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_casci` | 6-31G | DF-RHF, its CASCI vector | 3 | (4, 4) | 6 | 116 |
| `h2o_631g_cas44_casscf_fc` | 6-31G | `h2o_631g_cas44_casscf`'s, its O 1s frozen | 3 (1) | (4, 4) | 6 | 116 |

A CASCI vector is the lowest root over the orbitals, refined to
|H c − E c| < 1e-9. A **random** case is non-stationary, so f_ia is
nonzero: the DF-CASSCF's orbitals times exp(K), K antisymmetric from
uniform entries in ±0.01 (seed 4700), and the DF-CASSCF's CI vector
plus 0.1 times a random unit combination of the CI space's singlets (the
null space of S², same generator), normalized. A random singlet alone
sits far above the ground state, where the coupled equation nears a pole
and the invariance gate missed by 9e-9 at CAS(4,4). The frozen
case shares its twin's orbitals, CI and integrals and writes no h1, b or
ci (`inputs_of` in the manifest).

### Files

Each `<case>/<array>.npy` is `<f8`, Fortran order past one index, as
`nevpt2/`'s are. n = n_mo, the label shapes the manifest's.

| Array | Shape | Contents |
|---|---|---|
| `h1` | n × n | the core Hamiltonian in the MO basis |
| `b` | n_aux × n × n | B, (pq\|rs) = Σ_Q B[Q,p,q] B[Q,r,s] |
| `ci` | n_α × n_β strings | the CI vector, PySCF's string order |
| `fock` | n × n | f, its core and virtual blocks diagonal |
| `rhs_<class>` | the labels | b = ⟨Ω\|H\|0⟩, raw (non-orthogonal) |
| `metric_<class>`, `h0_<class>` | d × d | S and ⟨Ω\|F̂\|Ω⟩ (not less E0) over the active labels at the first external tuple of distinct indices (i, j = 0, 1; r, s = 0, 1; one index of a kind 0), d their count, Sir's k outermost |
| `probe_<class>` | the labels | seeded uniform amplitudes in ±1 (seed 4701) |
| `sigma_<P>_<Q>` | P's labels | H0_PQ probe_Q, raw, for each coupled pair both ways |

A class with no function (CAS(0,0)'s seven) writes its empty `rhs` alone.
A σ in an orthonormal basis U (Ω_orth = Ω U) is `Uᵀ sigma` taken from
probe amplitudes t_Q = U_Qᵀ S_Q probe_Q, the probe's projection onto the
kept range.

`caspt2_cases.json` records per case its space, each class's function
count and label shape, E_ref, E0, and per `none`, `real`, `imaginary` and
`ipea`: each class's uncoupled energy and its shift-corrected one, the
coupled total and its corrected one, ⟨Ψ1|Ψ1⟩ and each class's kept count;
the least |D| of each class; and the gates' measured misses below.

### The gates

Run on every case, each a bar the generator asserts (`tolerances`):

| Check | Bar | Why |
|---|---|---|
| `reference_energy`: E_ref in determinants against PySCF's CASCI energy over the same h and B | 1e-10 | one sum in two orders |
| `e0_determinants`: ⟨0\|F̂\|0⟩ against Σ f D | 1e-12 | the same |
| `h0_symmetry`: max \|H0 − H0ᵀ\| | 1e-12 | f's rounding |
| `cross_class_metric`, `uncoupled_h0`, `cas_projection` | 1e-14 | exact zeros |
| `zero_shift_bitwise`: each shift at 0 against none | exact | the same arithmetic |
| `invariance`: every energy but IPEA's with the active orbitals mixed by a seeded rotation (seed 4699, the CI carried along) | 1e-10 | the solve's rounding |
| `mp2`: CAS(0,0)'s total against PySCF's DF-MP2 over the same fit | 1e-10 | the same sum |

`ipea_rotation_moves` records how far the same rotation moves the IPEA
total: no bar, nonzero by design.

### The multistate cases

`caspt2_multistate.json` and its case directories: XMS, XDW and RMS
([`docs/caspt2.md`](../../../../docs/caspt2.md), "The multistate forms"),
each rotated state one oracle pass as above. The reference is a DF-SA-CASSCF
over the case's fit (singlets alone), at equal fixed weights or at
`dw_casscf_reference.py`'s dynamic weights, w_r ∝ sech²(β (E_r − E_0)),
β = 3, settled from equal until no weight moves by 1e-10; each solve
polished by Newton steps to |g| < 1e-10, which a rerun's 1e-9 bar needs
(at mc1step's 1e-7 a rerun moved E2 by 1.5e-7); its roots the
lowest singlets over its orbitals by a dense solve, each signed so its
largest component is positive.

| case | molecule, basis, fit | CAS, roots | weights | ncore (frozen) | nvirt | naux |
|---|---|---|---|---:|---:|---:|
| `h2o_skew_631g_cas44_sa2` | skewed water (`casscf_gradient_reference.py`'s `WATER_SKEW`, no symmetry), 6-31G, cc-pVDZ-JKFIT | (4, 4), 2 | equal | 3 | 6 | 116 |
| `h2o_skew_631g_cas44_sa2_dw` | the same | (4, 4), 2 | dynamic | 3 | 6 | 116 |
| `h2o_skew_631g_cas44_sa2_fc` | `h2o_skew_631g_cas44_sa2`'s, its O 1s frozen | (4, 4), 2 | equal | 3 (1) | 6 | 116 |
| `lih_631g_cas22_sa3` | LiH at 6.0 bohr along z, 6-31G, def2-universal-JKFIT | (2, 2), 3 | equal | 1 | 8 | 69 |
| `lih_631g_cas22_sa3_dw` | the same | (2, 2), 3 | dynamic | 1 | 8 | 69 |

LiH's CAS(2,2) SA-3 is its whole singlet space; at 6 bohr its two lowest
rotated states lie 0.013 Eh apart, so XMS mixes them strongly.

**The forms** (`forms` in the manifest): `xms`; `xdw50` and `xdw5`, XDW
at ζ = 50 and 5; `rms`. XMS takes the Fock of the weights' average
density; U diagonalizes F_IJ = ⟨I|F̂|J⟩, columns ascending, each signed by
its largest-magnitude component, |Ĩ⟩ = Σ_J |J⟩ U_JI. XDW's
ω_IJ = exp(−ζ (H_ĨĨ − H_J̃J̃)²) / Σ_K exp(−ζ (H_ĨĨ − H_K̃K̃)²) over the
rotated states, each state's Fock that of D_I = Σ_J ω_IJ γ_J̃ with its own
canonical core and virtuals; RMS's ω is the identity. Each rotated state's
pass takes its E0 = ⟨Ĩ|F̂|Ĩ⟩, its own γ for IPEA, and gives
C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ from J̃'s (shifted) amplitudes. H_eff = ⟨Ĩ|H|J̃⟩ +
½ (C_IJ + C_JI), its diagonal ⟨Ĩ|H|Ĩ⟩ plus Ĩ's corrected E2, at each
shift of the state-specific cases; its eigenvalues ascending and its
eigenvectors signed as U's over the rotated states, `vectors_original`
U v over the input roots.

**The arrays**, `<f8`, Fortran order, in the case's orbitals: the
SA-CASSCF's, the core and virtuals canonical over the XMS Fock.

| Array | Shape | Contents |
|---|---|---|
| `h1`, `b` | as above | the inputs, in those orbitals |
| `ci` | n_roots × n_α × n_β | the input roots, PySCF's string order |
| `fock_<form>` | n_roots × n × n | each rotated state's Fock, in the case's orbitals (XMS's the one average Fock n times) |

The frozen case writes no h1, b or ci (`inputs_of`). Per case the
manifest records the space, `weights` (and `beta`, `outer_iterations`
where dynamic), `casscf_energies`, `model_fock` (F_IJ),
`model_fock_eigenvalues`, `rotation` (U), `h_rotated_diagonal`
(H_ĨĨ), and per form `zeta`, `omega`, `e0` and `h_ref` (⟨Ĩ|H|J̃⟩), and per
shift (`none`, `real`, `imaginary`, `ipea`): `states` (each rotated
state's energies as the state-specific cases'), `coupling` (C_IJ), `heff`,
`energies`, `vectors` and `vectors_original`.

**The gates**, each asserted (`tolerances`): every pass's own (above, the
invariance and MP2 aside), the largest over the passes kept;
`casscf_roots`, the state average's CI solver's roots over the polished
orbitals against the dense ones (1e-8);
`weights_vs_energies`, the dynamic weights against their function of the
roots (1e-9); `reference_block`, ⟨Ĩ|H|J̃⟩ in determinants against
Uᵀ diag(E) U (1e-10); `xms_e0`, each XMS E0 against F's eigenvalue
(1e-12); `xdw_zeta0`, XDW at ζ = 0 against XMS in H_eff at every shift,
equal weights only (1e-10); `rms_limit`, ω at ζ = 800 / (least gap)² the
identity, exactly; `xms_rotation`, XMS's eigenvalues and F's under a
seeded rotation of the input roots (seed 4703, the Fock held) (1e-9);
`one_state`, one root through the multistate path against the
state-specific oracle's E_ref + E2 at every shift (1e-12).

### The random roots

`caspt2_random_roots.json` and its case directory: XMS's couplings over
two roots that are not eigenstates of the CAS Hamiltonian (#6717), so
⟨Ĩ|H|J̃⟩ through the first-order space has no model-space shortcut.
`h2o_skew_631g_cas44_random2` is `h2o_skew_631g_cas44_sa2`'s committed
h1, b and roots, each root plus 0.3 times a seeded random singlet (seed
6717), orthonormalized, at equal weights. The roots are drawn once and
committed as `ci` (n_roots × n_α × n_β), and a regeneration reads them
back. The directory holds `h1` and `b`, canonical over the roots'
average, `ci` and `fock_xms`. The record holds F_IJ (`model_fock`), U
(`rotation`) and the unshifted C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩, whole (`coupling`) and
per class (`coupling_classes`, n × n with a zero diagonal). Its gate,
`classes_sum`, is the classes' sum against the whole C_IJ (1e-14).

### The open-shell cases

`caspt2_open_shell.json` (state-specific) and
`caspt2_open_shell_multistate.json` (multistate), laid out as
`caspt2_cases.json` and `caspt2_multistate.json` and their directories,
array for array: docs/caspt2.md's "Open shells", spin-free at M_S = S,
N_α − N_β = 2S (`nelecas` [N_α, N_β] active, `two_s` and `charge` in each
record), the classes, the metric, H0 and b over the determinants as
above, f the Fock of the spin-summed γ, IPEA's γ_tt the spin-summed. `ci`
is n_α × n_β strings (n_roots × n_α × n_β multistate). Each reference is
from its DF-ROHF over cc-pVDZ-JKFIT or def2-universal-JKFIT, no symmetry;
the multistate roots the lowest of the molecule's spin, densely.

| case | molecule, basis, fit | orbitals and CI | ncore | CAS, [N_α, N_β] | nvirt | naux |
|---|---|---|---:|---|---:|---:|
| `nh2_631g_cas33_casscf` | NH2 ²B1 (`scf_reference.py`'s `AMIDOGEN`), 6-31G, cc-pVDZ-JKFIT | DF-CASSCF, its CASCI vector | 3 | (3, 3), [2, 1] | 7 | 116 |
| `ch2_631g_cas44_casscf` | CH2 ³B1 (its `METHYLENE`, skewed), 6-31G, cc-pVDZ-JKFIT | DF-CASSCF, its CASCI vector | 2 | (4, 4), [3, 1] | 7 | 116 |
| `lih_cation_631g_cas12_sa2` | LiH⁺ at 4.0 bohr along z, 6-31G, def2-universal-JKFIT | DF-SA-CASSCF, 2 doublets, equal weights | 1 | (1, 2), [1, 0] | 8 | 69 |

LiH⁺'s two roots, Li⁺ + H and Li + H⁺ in character, are both σ and lie
0.37 Eh apart, so F_IJ couples them (H_eff's off-diagonal 0.024 Eh); its
four forms are the closed shells'.

**The gates**, besides the closed shells' (the same bars): `s2`, each
root's ⟨S²⟩ against S(S+1) (1e-8); `ms_rdms`, a state-specific root's
spin-summed dm1 to dm3 against the M_S = S − 1 component's (1e-10,
`nevpt2_reference.spin_gate`); `ms_component`, the oracle at the
M_S = S − 1 component (S₋ applied to the CI) against M_S = S's, E_ref,
E0 and every energy but IPEA's (1e-10, the invariance bar), IPEA's
difference recorded as `ms_component_ipea`, no bar: its term, S's entries
masked to each ± tuple, does not vanish on S's near-null directions, and
the kept range's σ^−½ amplifies their rounding (5e-11 in CH2's Srs). And
`closed_shell_path` in `caspt2_open_shell.json`'s `checks`: every
closed-shell case that writes h1, b and ci (`closed_shell_path_cases`)
rerun through this path from those committed arrays, each energy against
`caspt2_cases.json`'s (1e-12).

### The RAS cases

`raspt2/` and its manifest `raspt2.json`: RASPT2 over F̂′
([`docs/caspt2.md`](../../../../docs/caspt2.md), "The zeroth-order
Hamiltonian"), f_tu zeroed between RAS subspaces, the internal space
omitted, written by `tools/emit/raspt2_reference.py` and never
hand-edited. Each case is one oracle pass at the RAS root embedded in
the CAS layout (exactly zero outside the space), its H0 and E0 over F̂′
(the oracle's `active_fock`), its core and virtuals canonical over f,
laid out as `caspt2_cases.json`'s array for array, with `ci_ras` beside
`ci`: the root in block order ([`docs/rasscf.md`](../../../../docs/rasscf.md),
"The space"), as `[rasscf]` writes it. `fock` is F̂′. Every reference is
over the tree's 6-31G and cc-pVDZ-JKFIT, built with
`rasscf_reference.py`'s `Case`, `route` and `guard` (its uniqueness
check not run) and `rasci_reference.py`'s space.

| case | molecule, reference | ncore | `ras`, limits (holes / electrons) | [N_α, N_β] | nvirt | naux |
|---|---|---:|---|---|---:|---:|
| `nh3_str2_631g_ras121` | stretched NH₃, the state-specific DF-RASSCF | 3 | [1, 2, 1], 1 / 1 | [2, 2] | 8 | 139 |
| `nh3_str2_631g_ras121_sa2` | the same space's two-root average at [0.5, 0.5], its first root over the average's Fock | 3 | [1, 2, 1], 1 / 1 | [2, 2] | 8 | 139 |
| `nh3_cation_631g_ras112` | NH₃⁺, the doublet's DF-RASSCF over DF-ROHF | 3 | [1, 1, 2], 1 / 1 | [2, 1] | 8 | 139 |
| `h2o_631g_ras222` | water, the DF-RASCI on the DF-RHF orbitals, non-stationary | 2 | [2, 2, 2], 2 / 2 | [3, 3] | 5 | 116 |
| `nh3_str2_631g_ras121_random` | `nh3_str2_631g_ras121`'s orbitals, its root plus 0.1 times a seeded random singlet of the RAS space (seed 5474), normalised | 3 | [1, 2, 1], 1 / 1 | [2, 2] | 8 | 139 |
| `nh3_str2_631g_cas44` | the same orbitals at limits that do not bind: the CAS(4,4) root, F̂′ = F̂ | 3 | [1, 2, 1], 2 / 2 | [2, 2] | 8 | 139 |

**The multistate case** `nh3_str2_631g_ras121_sa2_multistate`, named for
the average, laid out as `caspt2_multistate.json`'s, with `ci_ras`
(n_roots × the space) beside `ci`: XMS, XDW at ζ = 50 (`xdw50`) and RMS
over the average's two roots ([`docs/caspt2.md`](../../../../docs/caspt2.md),
"The multistate forms"). F_IJ and U are over the average's Fock with
f_tu whole (`rotation_fock`), every rotated state's H0 and E0 over F̂′:
XMS's the average's, XDW's and RMS's each rotated state's own, of
D_I = Σ_J ω_IJ γ_J̃, its core and virtuals canonical over it.
`fock_<form>` is each rotated state's F̂′. `casscf_energies` are the
RASSCF roots, under `caspt2_multistate.json`'s key.

**The gates**, each asserted: every pass's own, as the state-specific
cases' (the invariance and MP2 aside: no rotation is a symmetry across
subspaces); and the multistate case's `reference_block`, `xms_e0` (each
XMS E0 against ⟨Ĩ|F̂′|Ĩ⟩, not F_IJ's eigenvalue: U diagonalizes F_IJ over
F̂, not over F̂′), `xdw_zeta0` (XDW at ζ = 0 against XMS in H_eff at every shift, 1e-10,
run once and not written) and `rms_limit`, as the multistate cases'
(`tolerances` in the manifest).

**Regenerating.** One thread a process, the four references' groups in
`--jobs` processes (4 by default), so the files do not depend on the
count:

```bash
OMP_NUM_THREADS=1 uv run --frozen --group tools python tools/emit/raspt2_reference.py
```

The committed set was written with `--inputs mcscf/gpu/tests/data/caspt2/raspt2`
(the manifest's `provenance`): each reference read from its state-specific
directory's `h1` and `b` and its `ci` and `ci_ras` (the average's roots
from the multistate case's) rather than rebuilt, those inputs the ones
`experimental/ras/raspt2`'s `goldens.py` wrote, moved unchanged, every
other array and number computed from them again (#5698). The multistate
case's `h1` and `b` are in the frame canonical over the XMS Fock, as
`fock_<form>` is, and so may differ from its average's in the sign of an
orbital. A fresh build instead repeats the SCF and the RASSCF route: its
arrays agree only up to the orbitals' phases, which is why a test reads
h1, b and ci from here, and its energies to 3.5e-11 hartree (1.5e-9 at
h2o's IPEA, on the cut below), but for `nh3_str2_631g_ras121_random`,
whose random singlet (`caspt2_reference.random_singlet`, a combination of
a degenerate eigenspace's eigenvectors) is not the same vector on another
machine. An `--inputs` rerun on another machine reproduces the
arrays to 2e-13 and every energy to 4e-11 hartree, but for an IPEA
class energy that sits on the metric's cut (h2o's IPEA Sr moved 2e-9
between two machines), so `--compare`'s 1e-12 is a bar on one machine.
`--only <case> --out <dir>` writes one case elsewhere (never here), at
any thread count; `tests/pytest/test_raspt2_reference.py` holds the files
to this section and reruns `nh3_cation_631g_ras112` from a fresh build.

### The core-excited cases

`hexs/` and its manifest `hexs.json`, written by
`tools/emit/hexs_reference.py` and never hand-edited: water and the
stretched ammonia in 6-31G over cc-pVDZ-JKFIT, `ras = [1, 4, 0]` over the
SCF's orbitals 0, 3, 4, 5 and 6 with the heavy atom's 1s in RAS1, six
electrons, singlets, `min_holes` the lower limit on RAS1's holes
([`docs/rasscf.md`](../../../../docs/rasscf.md), "The space", "The
references"). ncore is 2, naux 116 and 139, nvirt 6 and 8.
`<m>` is `h2o_631g_hexs114` or `nh3_str2_631g_hexs114`:

| case | What | holes | roots | Arrays |
|---|---|---|---:|---|
| `<m>_ground` | the ground partner: the DF-RASSCF minimum, the 1s held at the SCF's | 0 to 1 | 1 | `h1`, `b`, `mo`, `ci` (n_roots × n_α × n_β), `ci_ras` (n_roots × the space, block order) |
| `<m>` | the four HEXS roots at its orbitals | 1 | 4 | the same |
| `h2o_631g_hexs114_dexs` | the DEXS root there | 2 | 1 | the same |
| `<m>_ss`, `<m>_sa4` | the HEXS RASSCF's minima, the 1s held: the lowest root's, and the four's at equal weights | 1 | 1, 4 | the same |
| `<m>_ss_pt2`, `<m>_sa4_pt2` | RASPT2 of each root alone over its own Fock | 1 | 1, 4 | `raspt2/`'s single-state ones, of root 0 and of root 1 (`arrays_root`: not at its own minimum, so f_ia is not zero) |
| `<m>_ground_pt2` | the ground partner's RASPT2 | 0 to 1 | 1 | none, its energies in the manifest: `raspt2/` is that check |
| `<m>_sa4_xms` | XMS over the four roots | 1 | 4 | `h1`, `b`, `ci`, `ci_ras`, `fock_xms` |
| `<m>_dipoles` | from `<m>_ground`'s root to `<m>`'s four | | 4 | `trans_dm1` (4 × n_act × n_act, ⟨0\|E_pq\|J⟩), `overlap` (4), `dipole` (4 × 3, a.u., the core and nuclear part in it at the overlap's weight, about the manifest's `origin`) |

`mo` is over PySCF's AOs. RASPT2 is over F̂′ with the internal space
omitted and the **core-refilling functions projected out**
([`docs/caspt2.md`](../../../../docs/caspt2.md), "The classes"; the
manifest's `variant`): each class function is cut to its determinants of
at least `min_holes` holes in RAS1 (the oracle's `kept`), so a struck
label's row is zero in every `rhs_`, `metric_`, `h0_` and `sigma_`;
`struck` counts them. Every root's energies are in the manifest.

**`fock_xms` is not in the signs of its case's `h1` and `b`.** It is each
rotated state's F̂′ in the frame made canonical again over the average's
Fock, where some core and virtual orbitals changed sign, and `h1` and `b`
are `<m>_sa4`'s: rebuilt from them, F̂′ agrees with it in magnitude at
4e-15 and misses by up to 0.27 with its signs. Compare |F̂′|.

**The verdict** (`uniqueness`), beside each minimum's guard: the
uniqueness check of `rasscf_reference.py` over the held pairs, from the
minimum's own start, the SCF's orbitals or the ground partner's, turned
four times. `passes` also asks that the route from that start itself end
there (`own_route`). A minimum that does not pass is kept for the checks
at fixed orbitals and is no reference for a loop: `h2o_631g_hexs114_sa4`
alone, which all four turned starts reach and its own route, stopping at
the symmetric saddle at −55.92470342, does not
([`docs/rasscf.md`](../../../../docs/rasscf.md), "The pairs").

**The gates** (`tolerances`): every oracle pass's own, as the RAS cases';
and each minimum's guard over the held pairs, ‖g‖ under 1e-8 and the
least eigenvalue of the CI-relaxed Hessian above 1e-3 hartree.

**Regenerating.** One serial run of 15 minutes:

```bash
OMP_NUM_THREADS=1 uv run --frozen --group tools python tools/emit/hexs_reference.py
```

The arrays are `experimental/ras/hexs`' (#5784), moved unchanged (#6029).
The manifest was written again, with `--inputs
mcscf/gpu/tests/data/caspt2/hexs`, each reference read from its `h1`, `b`,
`mo`, `ci` and `ci_ras`: the prototype's IPEA energies were at the metric
cut before #6637, up to 5.9e-4 hartree away, and every other number of its
manifest is the same within 1e-8. That run reproduced every array to
1.4e-13. A fresh serial build with `--compare` is within 1.1e-9 of every
array and 3.9e-9 of every number, in the written files' gauge: the rotation
within RAS2, which a RASSCF state does not fix and the route leaves 1e-3
from another machine's, and the orbitals' and roots' signs are turned to
theirs first, and `fock_xms` is compared in magnitude. `--only <case> --out
<dir>` writes one case elsewhere (never here), and `--check-guard` runs the
guard on every committed minimum again;
`tests/pytest/test_hexs_reference.py` holds the files to this section, runs
that guard and reruns ammonia's `_ss_pt2` from its written reference.

## `nevpt2/`

The DF-NEVPT2 references `fb_mrpt::nevpt2`'s tests read: strongly
contracted NEVPT2 by PySCF (`pyscf.mrpt.NEVPT` over `dfnevpt2`'s fitted
integrals) and partially contracted by block2
(`pyblock2.icmr.icnevpt2_full.WickICNEVPT2`, over the same integrals),
written by `tools/emit/nevpt2_reference.py`, the port of
`cpp-final:tools/emit/nevpt2_reference.py` and `nevpt2_golden.py`. No file
here is hand-edited.

### Cases

N2 at 1.1 Å along z, every orbital and integral over this tree's
`data/basis` and `data/aux_basis` JSON (not PySCF's library sets), with
D2h symmetry so that each degenerate π pair is split by irrep. SC-NEVPT2
contracts per virtual pair, so an arbitrary split of a degenerate pair
would move Srs by up to 5e-6. Everything two-electron is fitted: the
DF-RHF, the DFCASCI and every integral block. The state is the lowest
singlet's CASCI vector, refined until |H c − E c| < 1e-9. It is
canonicalized as `NEVPT.kernel` does it: core and virtuals over its own
Fock, the active space its natural orbitals (`cas_natorb=True`).
`nevpt2_cases.json` records each case's space, energies, the generator's
measured gate misses and its provenance.

| case | basis / aux basis | orbitals | ncore | CAS (e, o) | nvirt | naux | dm3/f3 |
|---|---|---|---:|---|---:|---:|---|
| `n2_ccpvdz_cas44_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 5 | (4, 4) | 19 | 140 | yes |
| `n2_ccpvdz_cas44_casscf_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-CASSCF, polished to \|g\| < 1e-10 | 5 | (4, 4) | 19 | 140 | yes |
| `n2_ccpvdz_cas88_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 3 | (8, 8) | 17 | 140 | yes |
| `n2_ccpvdz_cas1010_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 2 | (10, 10) | 16 | 140 | no |
| `n2_ccpvtz_cas1010_df` | cc-pVTZ / cc-pVTZ-JKFIT | DF-RHF | 2 | (10, 10) | 48 | 158 | no |
| `h2o_stretched_ccpvdz_cas22_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 4 | (2, 2) | 18 | 116 | yes |

`h2o_stretched_ccpvdz_cas22_df` is water, not N2: `scf_reference.py`'s
`WATER` with both O–H bonds stretched 1.5 times (bohr, C2v, recorded as
the case's `geometry_bohr`), its active 3a1 and 4a1 at natural
occupations 1.955 and 0.045. A closed-shell CAS(2,2) has two active
electrons and two active holes, so its SC Srs and Sij are one-function
classes, which no N2 case reaches. N2's own CAS(2,2) over the DF-RHF
would take one orbital of each degenerate π pair, the HOMO's irrep a
rounding's choice; water at its equilibrium has 2e-4 active holes, its Si
energy (7e-8 hartree) under the tests' 1e-7 bar.

**dm3, f3ca and f3ac are written only up to CAS(8,8).** Each is n_act⁶
doubles, 8 MB at CAS(10,10), over the 3 MB per-file
`check-added-large-files` limit. Past it a test builds them from `ci`.

### Files

One `<case>/<array>.npy` per array, `'<f8'`, Fortran order past one index
(`np.load` returns the logically indexed tensor). Index names: `c` core,
`a`/`p q r s` active, `v` virtual, `L` auxiliary. Each external block is
exactly the slice and transpose PySCF's class function takes from its
`eris` (`pyscf/mrpt/nevpt2.py`, the `eris` branch of `Sr` … `Sir`).

| array | shape | what |
|---|---|---|
| `ci` | (na, nb) | the CI vector, PySCF `cistring` order |
| `dm1`, `dm2` | a², a⁴ | `fci.rdm.make_dm123('FCI3pdm_kern_sf', ...)` |
| `dm3` | a⁶ | the same call's third, raw (**not** `reorder_dm123`ed) |
| `f3ca`, `f3ac` | a⁶ | `mrpt.nevpt2._contract4pdm('NEVPTkern_cedf_aedf' / 'NEVPTkern_aedf_ecdf', aaaa, ...)`, `aaaa = ppaa[a, a]` |
| `h1e` | (a, a) | `h1eff[a, a]` |
| `h2e` | a⁴ | physicist: `h2e[p,q,r,s] = (pr\|qs)`, `ppaa[a, a].transpose(0,2,1,3)` |
| `e_core`, `e_virt` | (c,), (v,) | canonical orbital energies (sorted within each irrep) |
| `h1e_v_Sr` | (v, a) | `h1eff[v, a] - einsum('mbbn->mn', h2e_v_Sr)` |
| `h1e_v_Si`, `h1e_v_Sir` | (a, c), (v, c) | `h1eff[a, c]`, `h1eff[v, c]` |
| `h2e_v_Sr` | (v, a, a, a) | `ppaa[v, a].transpose(0,2,1,3)` |
| `h2e_v_Si` | (a, a, c, a) | `ppaa[a, c].transpose(0,2,1,3)` |
| `cvcv` | (c, v, c, v) | `(cv\|cv)` |
| `h2e_v_Sijr` | (v, a, c, c) | `pacv[c].transpose(3,1,2,0)` |
| `h2e_v_Srsi` | (v, v, c, a) | `pacv[v].transpose(3,0,2,1)` |
| `h2e_v_Srs` | (v, v, a, a) | `papa[v, :, v].transpose(0,2,1,3)` |
| `h2e_v_Sij` | (a, a, c, c) | `papa[c, :, c].transpose(1,3,0,2)` |
| `h2e_v1_Sir` | (v, a, c, a) | `ppaa[v, c].transpose(0,2,1,3)` |
| `h2e_v2_Sir` | (v, a, a, c) | `papa[v, :, c].transpose(0,3,1,2)` |
| `B_aa`, `B_ca`, `B_va`, `B_cv` | (L, ·, ·) | MO three-index blocks, `(pq\|rs) = Σ_L B[L,p,q] B[L,r,s]` (metric folded in) |
| `class_norms`, `class_energies` | (8,) | PySCF's per-class SC answer, order Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir |
| `e_nevpt2_total` | (1,) | the SC correlation energy, the sum of `class_energies` |
| `pc_class_energies` | (8,) | block2's PC per-class answer, the same order |
| `e_pc_total` | (1,) | the PC correlation energy |

Every integral array is built from the written B blocks alone. The
generator computes PySCF's eight class functions over integrals made from
those four blocks, with every other block NaN, and requires them to give
the kernel's norms and energies (1e-12). It also requires the B blocks to
reproduce `dfnevpt2._ERIS`'s (1e-12).

### `nevpt2/nevpt2_df_frozen_core.json`

Frozen-core SC and PC per root on `casscf_df.json`'s `h2o_ccpvdz` and
`h2co_ccpvdz_sa2`. Each starts from the same orbitals over cc-pVDZ /
cc-pVDZ-JKFIT, goes through `casscf_gradient_reference.py`'s `minimum`
(mc1step and mc2step, each polished to |g| < 1e-10), and is checked against
`casscf_df.json`'s energies. Over that minimum is a multi-root DFCASCI whose
roots are the dense singlets. Each `frozen_core` value is recorded as the
`[nevpt2]` key spells it (0 is the all-electron answer, `"auto"` PySCF's
`chemcore`, a count the lowest canonical core orbitals). For each value
and root the file has the eight SC classes' norms and energies, `e_corr`,
`energy` and block2's PC per class with `e_pc_total`. PySCF's NEVPT has no
frozen core, so SC is its class functions with the frozen orbitals sliced
out of `dfnevpt2._ERIS`'s integrals and orbital energies. `h1eff` stays
over the whole core, as block2's `frozen` and BAGEL's SMITH take it. PC is
block2's `frozen=n` over the same integrals.

### The gates

The generator writes nothing on a miss:

- SC's total is the sum of its classes (1e-12), and NEVPT took its DF
  branch.
- SC and PC are invariant to an active-orbital rotation. Each is computed
  again with the active orbitals mixed by a fixed random rotation and the
  CI vector carried along, and must agree per class to 1e-10 (rounding
  over the class sums).
- block2's SC equals PySCF's per class, and PC's Sijrs SC's, to 1e-10.
- No two canonical core or virtual orbitals of one irrep lie within 1e-6.
- Frozen core: the class functions at n = 0 equal PySCF's kernel, and
  frozen Sr and Srs (no core index) the all-electron ones, to 1e-12.

`tests/pytest/test_nevpt2_reference.py` holds the files to this table with
the standard library. With the `tools` group, it also reruns the generator
on `n2_ccpvdz_cas44_df` and compares every SC and PC class energy to 1e-8
hartree. CI's fast tier skips that half, and the nightly runs it.

### Regenerating

```sh
OMP_NUM_THREADS=12 uv run --frozen --group tools python \
    tools/emit/nevpt2_reference.py
```

`--only <case>` (an N2 case, or `frozen_core`) with `--out <dir>` writes
one. A rerun agrees to threaded rounding, not byte for byte; the sign of an
orbital, and with it of a B block or the CI vector, is the eigensolver's.

## `qd_nevpt2/`

The SC- and PC-QD-NEVPT2 references `fb_mrpt::nevpt2`'s quasi-degenerate
tests read, written by `tools/emit/qd_nevpt2_reference.py`, the port of
`cpp-final:tools/emit/qd_nevpt2_reference.py` and
`nevpt2_transition_golden.py` (whose transition RDMs and checks every pair
here carries). Neither PySCF nor block2 implements QD-NEVPT2, so the
reference is this tree's own, over PySCF's `mrpt.nevpt2` class arithmetic
and `dfnevpt2`'s fitted integrals, checked by PySCF's and block2's diagonal
and by the brute force over every determinant. No file here is
hand-edited.

### Cases

Every case is a density-fitted SA-CASSCF over this tree's `data/basis` and
`data/aux_basis` JSON (cc-pVDZ-JKFIT throughout), singlets: mc1step from
the RHF's frontier orbitals, polished by Newton steps to |g| < 1e-10, then
a multi-root DFCASCI over its orbitals whose roots are the dense singlets.
A case carried in `casscf_df.json` or `casscf_nac.json` reproduces its
energies (each root 1e-6, the weighted energy 1e-9). `qd_nevpt2.json` has
each case's geometry (bohr), space, weights, CASSCF and CASCI energies,
both H_eff and spectra, the largest off-diagonal and its ratio to its
roots' gap, PC's cut counts, and every gate's measured miss.

| case | basis | ncore | CAS (e, o) | nvirt | naux | weights | why |
|---|---|---:|---|---:|---:|---|---|
| `h2co_ccpvdz_sa2` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | [0.5, 0.5] | `casscf_df.json`'s; C2v, roots 1A1 and 1A2, so every off-diagonal is zero by symmetry |
| `h2co_ccpvdz_sa2_weighted` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | [0.7, 0.3] | the same at unequal weights: the SA Fock, and so every number, moves |
| `h2co_skew_ccpvdz_sa3` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | equal | `casscf_nac.json`'s; C1, no coupling vanishes |
| `h2co_skew_ccpvdz_sa3_dw` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | dynamic, β = 3 Eh⁻¹: (0.489, 0.406, 0.106) | the same at `dynamic_weights_beta = 3`; max \|H_IJ\| 0.032 Eh, every \|H_IJ\| under 7% of its roots' gap |
| `h6_631g_sa2` | 6-31G | 2 | (2, 3) | 7 | 138 | [0.5, 0.5] | brute force: H₆, C1, 48 400 determinants over all 12 orbitals |
| `h8_sto3g_sa3_polished` | STO-3G | 2 | (4, 4) | 2 | 184 | equal | brute force and near-degenerate: roots 1 and 2 coupled by about a quarter of their gap; 4 900 determinants |
| `h8_ring_sto3g_sa3_polished` | STO-3G | 1 | (6, 4) | 3 | 184 | equal | brute force and near-degenerate: H₈ on a distorted ring, roots 0 and 2 coupled by about a quarter of their gap; 4 900 determinants |

The C++ tree's unpolished H₈ cases and its two gradient-oracle cases are
not carried; the hydrogen cases keep its names. **The dynamically weighted
case** is the skew H₂CO SA-3 at the weights a `dynamic_weights_beta = 3`
CASSCF converges to, whose solution is the fixed-weight state average at
those held weights (`docs/casscf.md`, "Dynamic weights"). It is reached as
`tools/emit/dw_casscf_reference.py` reaches its own: the fixed-weight
solve, polished, in an outer loop that resets
w_r = sech²(β (E_r − E_0)) / Σ_s sech²(β (E_s − E_0)) from its roots until
no weight moves by 1e-10. `qd_nevpt2.json` records β
(`dynamic_weights_beta`), the held `weights`, the outer iterations and the
weights' miss against the function of the roots' energies; past the
weights it is a fixed-weight case.

### The states and orbitals

Each CI vector is **signed** so that its first coefficient (row-major,
alpha string then beta string) within 1e-8 of its largest is positive
(`casscf_nac_reference.signed`). The core and virtual orbitals are
canonicalized over the **state-averaged** Fock at the case's weights and
are shared by every root; the active orbitals are **not** rotated, so the
CI vectors are the SA-CASSCF's. Every integral and RDM is over these
orbitals.

### Conventions

- **Bra and ket.** For an ordered pair (I, J), I is the bra and J the ket:
  `pair_I_J/dm1[p, q]` = ⟨I|E_pq|J⟩, `dm2[p, q, r, s]` = ⟨I|E_pq E_rs|J⟩,
  `dm3[p, q, r, s, t, u]` = ⟨I|E_pq E_rs E_tu|J⟩ (`make_dm123`'s order,
  **not** reordered). `pair_I_I` is root I's own.
- **dm1 is the transpose of `make_dm123`'s**, which at I ≠ J is
  ⟨I|E_qp|J⟩ at [p, q] (as `trans_rdm1`'s is) while its dm2 and dm3 are in
  the order above. Here dm1 is in dm2's order, which the norm einsums read.
- **f3ca, f3ac** are the transition 4-RDM (`make_dm1234('FCI4pdm_kern_sf',
  I, J)`, raw) contracted with h2e as `make_a16`'s comments give them:
  `f3ca = einsum('kcij,rpqbajki->rpqbac', h2e, dm4)`,
  `f3ac = einsum('ijka,rpqbjcik->rpqbac', h2e, dm4)`, h2e physicist. At
  I = J they are PySCF's `_contract4pdm`.
- **Classes** are PySCF's order: Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir.
  A perturber t is one of PySCF's tuples in a class.
- **Transition norms.** `t_norms[I, J, k]` = Σ_{t ∈ k} ⟨I|V P_t V|J⟩,
  symmetric in I and J: per t the class's PySCF norm einsum over the
  transition RDMs, with its zero-body terms (hdm1's 2δ, dm1_h's, hdm2's δδ,
  Sir's h1e_v·h1e_v and the whole of Sijrs) times ⟨I|J⟩ = δ_IJ, and the
  mean of the einsum over (I, J) and over (J, I): Sr's, Si's and Sir's
  one-electron cross terms fold two Hermitian conjugates into one, which
  holds only at I = J. `qd_nevpt2.json`'s `norm_einsum_asymmetry` gives the
  largest per-perturber |einsum(I, J) − einsum(J, I)| per class.
- **SC couplings.** `couplings[I, J, k]` = ⟨I|V|Ψ_J⁽¹⁾⟩ from class k =
  −Σ_{t ∈ k} T^t_IJ / (Δ_t + H^J_t / N^J_t), Δ_t, H^J_t and N^J_t the
  ket's own, over the t with |N^J_t| > 1e-14 (`_norm_to_energy`'s guard;
  Sijrs unguarded, H = 0). Not symmetric. `class_norms[I, k]` and
  `class_energies[I, k]` (= `couplings[I, I, k]`) are root I's own, PySCF's
  `mrpt.NEVPT(casci, root=I)` on these orbitals.
- **PC couplings.** `pc_couplings[I, J, k]` = −Σ_t b_{I←J,t}ᵀ (K_J +
  Δ_t S_J)⁺ b_{J,t}, S_J, K_J and S₁_J state J's own as
  `nevpt2::pc_class_energies` lays them out, solved as `solve_class`: S and
  K symmetrized, S's eigenvalues at or below max(1e-13, 100 ε √d) of its
  largest dropped (`pc_dropped[J, k]` counts them, as `'<f8'`),
  K′ = Xᵀ K X over X = V_kept σ_kept^−½, K′ = W λ Wᵀ, U = X W, y = Uᵀ b.
  b_{J,t} = S_J x_t + S₁_J h1_t; b_{I←J,t} the same formulas over
  `pair_J_I`'s RDMs (bra J, ket I), unsymmetrized (S₁ must come from that
  orientation). Sijr's and Srsi's 2 direct − exchange is the bilinear
  Σ_t (2 y_{I,t} y_{J,t} − y_{I,t} y_{J,t′}) / (λ + Δ_t), t′ the exchange
  partner; Srs and Sij keep ½. Nothing is averaged, and Sijrs is SC's. A
  class with no positive metric eigenvalue, a denominator λ + Δ at
  round-off or an amplitude over 1 refuses the case; none is refused.
- **H_eff.** `heff2[I, J]` = Σ_k `couplings[I, J, k]`; `heff` =
  diag(`casci_energies`) + `heff2`, row bra, column ket, unsymmetrized;
  `heff_sym` = ½(`heff` + `heff`ᵀ); `eigenvalues` (ascending) and
  `eigenvectors` (columns, each signed so its largest-magnitude component
  is positive) are `heff_sym`'s: the QD-NEVPT2 energies and states in the
  CASCI basis. The `pc_` arrays are PC's the same way.

### Files

One `<case>/<array>.npy` per array, `'<f8'`, Fortran order past one index
(`np.load` returns the logically indexed tensor). Index names: `c` core,
`a` active, `v` virtual, `L` auxiliary, `n` roots.

| array | shape | what |
|---|---|---|
| `B_aa`, `B_ca`, `B_va`, `B_cv` | (L, ·, ·) | MO three-index blocks, (pq\|rs) = Σ_L B[L,p,q] B[L,r,s] (metric folded in) |
| `h1e`, `h2e` | (a, a), a⁴ | `h1eff`'s active block; physicist, `h2e[p,q,r,s]` = (pr\|qs) |
| `e_core`, `e_virt` | (c,), (v,) | SA-canonical orbital energies |
| `h1e_v_Sr`, `h1e_v_Si`, `h1e_v_Sir` | (v, a), (a, c), (v, c) | as in "`nevpt2/`" |
| `ci` | (n, na, nb) | the signed CI vectors, PySCF `cistring` order |
| `casci_energies`, `weights` | (n,) | the roots' total CASCI energies; the SA weights (the held ones at dynamic weights) |
| `pair_I_J/dm1`, `dm2`, `dm3` | a², a⁴, a⁶ | transition RDMs, bra I |
| `pair_I_J/f3ca`, `f3ac` | a⁶ | transition f3ca, f3ac, bra I |
| `t_norms`, `couplings` | (n, n, 8) | [I, J, k], above |
| `class_norms`, `class_energies` | (n, 8) | each root's own |
| `heff2`, `heff`, `heff_sym` | (n, n) | above |
| `eigenvalues`, `eigenvectors` | (n,), (n, n) | `heff_sym`'s |
| `pc_couplings` | (n, n, 8) | [I, J, k], PC |
| `pc_class_energies`, `pc_dropped` | (n, 8) | each root's own PC class energies (block2's) and its metrics' cut counts |
| `pc_heff2`, `pc_heff`, `pc_heff_sym` | (n, n) | PC's, as SC's |
| `pc_eigenvalues`, `pc_eigenvectors` | (n,), (n, n) | `pc_heff_sym`'s, signed as SC's |

The orbitals enter as these MO-basis blocks; no AO coefficients are
written. The external four-index blocks are not written either: the slabs
come from B.

### The gates

The generator writes nothing of a case on a miss:

- Each root's SC class norms and energies equal PySCF's
  `mrpt.NEVPT(casci, root=I)` on the SA-canonical orbitals, its DF branch,
  and its PC class energies block2's `WickICNEVPT2` over the same
  integrals, to 1e-10.
- dm1–dm4 equal explicit products of the spin-summed excitation operators
  on the CI vectors, and `make_dm123`'s dm1–dm3 `make_dm1234`'s, to 1e-12;
  f3ca and f3ac at I = J PySCF's `_contract4pdm`, to 1e-12; the B blocks
  reproduce `dfnevpt2._ERIS`'s, to 1e-12.
- **The brute force** (`h6_631g_sa2`, `h8_sto3g_sa3_polished`,
  `h8_ring_sto3g_sa3_polished`), over all orbitals and every determinant,
  with H from the same h1 and the fitted (pq|rs) = Σ B B and the Dyall
  Hamiltonian H_D = Σ_c ε_c n_c + Σ_r ε_r n_r + H_cas applied explicitly.
  SC: V|J⟩ restricted to each external occupation pattern t is H|J⟩
  restricted to it, so N^J_t, ⟨I|V P_t V|J⟩ and ⟨H_D⟩_t − ⟨J|H_D|J⟩
  give every class's `t_norms` and `couplings`. PC: per ket, class and
  tuple, the span of the class's spin-free E_pq E_rs on |J⟩,
  orthonormalized with the same cut, gives ⟨I|V|Ψ_J⁽¹⁾⟩_t =
  −(Qᵀ V|I⟩)ᵀ (Qᵀ (H_D − ⟨J|H_D|J⟩) Q)⁻¹ Qᵀ V|J⟩, every class's
  `pc_couplings`, and on the tuples with distinct external indices the
  span's null dimension is `pc_dropped`. Each element and both H_eff to
  1e-10: the same sums over the same determinants.
- At dynamic weights, the held weights are the function of the roots'
  energies to 1e-10.

`tests/pytest/test_qd_nevpt2_reference.py` holds the files to this
section with the standard library (each H_eff's diagonal against its
roots' energies and its trace against its eigenvalues, the dynamic
weights against β's function of the CASSCF energies). With the `tools`
group, it also reruns the generator on `h8_sto3g_sa3_polished` and
compares every class energy, H_eff and eigenvalue, SC and PC, to 1e-8
hartree. CI's fast tier skips that half, and the nightly runs it.

### Regenerating

```sh
OMP_NUM_THREADS=12 uv run --frozen --group tools python \
    tools/emit/qd_nevpt2_reference.py
```

`--only <case>` with `--out <dir>` writes one. A rerun agrees to threaded
rounding, not byte for byte; the sign of an orbital, and with it of a B
block, is the eigensolver's.

## `nevpt2_gradient/`

`nevpt2_gradient.json`, the single-state NEVPT2 gradient's oracle, carried
unedited from `cpp-final:test/gtest/data/nevpt2_gradient/` and written there
by `cpp-final:tools/emit/nevpt2_gradient_reference.py`: the data is frozen,
its bytes pinned, and the port (#3531) writes only the frozen-core file
beside it. No reference program has a NEVPT2 nuclear gradient, so
the oracle is the numerical gradient of re-converged energies, over the
same fitting set as the tree (`docs/nevpt2/nevpt2.tex`, "Verification").
The bar an analytic gradient is held to is **1e-6 hartree/bohr**, not 1e-7,
because the oracle is itself a difference; every error bar here is under
4e-9. The C++ tree's `nevpt2_optimize.json` beside it is not carried: it
is `[optimize]`'s, which no NEVPT2 issue ports.

| Key | Meaning |
|---|---|
| `provenance` | PySCF, block2 and numpy versions, `threads` (1), the command that wrote it at the tag |
| `guard` | The continuity guard's bounds (below): `prediction_bound` (hartree/bohr²), `subspace_tol`, `ci_tol`, `degenerate` (hartree, how close two canonical core or virtual energies may be), `pc_tau` and `pc_min_gap` (PC's cut and gap) |
| `tolerances` | The generator's checks before writing: `richardson` (against the finest central difference), `ladder` and `ladder_floor`, `translation`, `analytic` (hartree/bohr) |
| `cases` | One per molecule (below) |

Per case:

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `charge`, `atoms`, `electrons`, `nao` | The reference geometry, `coord` in bohr |
| `ncore`, `ncas`, `nelecas`, `active`, `weights` | The CASSCF: `active` its start, 0-based RHF orbital indices as `[casscf] active` takes them; one state, weight 1 |
| `energies` | `casscf`, `sc`, `pc`: the three total energies at the reference geometry |
| `e_corr` | `sc`, `pc`: `energies[x] − energies.casscf` |
| `classes` | Eight, PySCF's order: `name`, SC's `norm` and `energy`, block2's `pc_energy` |
| `inactive_gaps` | `core`, `virtual`: the smallest gap between two canonical orbital energies of the root's own Fock, the quantity SC's z^c divides by |
| `pc_kept_modes` | The modes PC's per-tuple solves keep, summed over every solve |
| `casscf_gradient` | PySCF's analytic DF-CASSCF gradient at the reference, n_atom × 3 |
| `steps` | The three central-difference steps h (bohr), halving |
| `gradients` | Per quantity (`casscf`, `sc`, `pc`): `central`, one n_atom × 3 gradient per step, D(h) = (E(+h) − E(−h)) / 2h; `richardson`, (4 D(h/2) − D(h)) / 3 over the two finest, **the gradient to test against**; `error_bar`, its distance from the same Richardson step over the two coarser |
| `displaced` | One per component, atom-major: `atom`, `axis`, and per quantity one `[E(−h), E(+h)]` pair per step |
| `guard` | The worst guard values over every displacement: `prediction`, `subspace`, `ci`, `inactive_gap` |
| `checks` | Per quantity the generator's measured checks; `reference_point`, `nevpt2_reference.py`'s at the reference |

| Case | CAS | steps (bohr) | smallest inactive gap | fragment |
|---|---|---|---|---|
| `h2o_skew_ccpvdz` | (4,4) over RHF orbitals 2, 3, 5, 6 | 5e-4, 2.5e-4, 1.25e-4 | virtual 3.0e-3 | `h2o_skew_ccpvdz.toml` |
| `h2co_ccpvdz` | (6,6) over RHF orbitals 5–10 | 2e-3, 1e-3, 5e-4 | virtual 0.016, core 0.24 | none: `scf.json`'s `h2co_ccpvdz` row (#3792) |

**The energies.** At every geometry the DF-CASSCF is PySCF's `mc1step`,
started from the reference's orbitals (Löwdin in the displaced overlap)
and polished to \|g\| < 1e-10; then SC by PySCF's `mrpt.NEVPT` and PC by
block2's `WickICNEVPT2` over the same fitted integrals, the core and
virtuals canonical over the root's Fock, the active orbitals unrotated.
**The continuity guard**: each displaced CASSCF must sit within
`prediction_bound` · h² of E₀ + g · ΔR, keep its active space (smallest
singular value of the overlap within 1e-3 of 1) and CI vector (overlap
within 1e-3 of 1), and PC must keep exactly `pc_kept_modes`; none missed.
**Measured**: Richardson against the finest difference within 1.4e-7, error
bars at most 3.5e-9, translational sums under 8.3e-9, the CASSCF's
Richardson gradient within 2.0e-9 of PySCF's analytic one.

`nevpt2_gradient_frozen_core.json` is the same schema plus `frozen_core`
per case (the count, the lowest canonical core orbitals of the root's
Fock, the core canonicalized whole), written by this tree's port,
`tools/emit/nevpt2_gradient_reference.py`: `h2o_skew_ccpvdz` with its O 1s
frozen, on the carried case's steps and fragment. Its energies are SC by
`nevpt2_reference.py`'s `sc_classes(..., nfrozen)` and PC by its
`block2(..., frozen=)` over `dfnevpt2`'s integrals, the modes
`nevpt2/nevpt2_df_frozen_core.json` is written by; its provenance drops
`threads` (the rerun agrees to threaded rounding), its `guard` keeps
`pc_tau` alone and its `tolerances` add `error_bar` (1e-7, each error bar's
bound). **Measured**: Richardson against the finest difference within
6.7e-8, error bars at most 3.4e-9, translational sums under 1.0e-9, the
CASSCF's Richardson gradient within 2.5e-9 of PySCF's analytic one and
1.8e-9 of the carried file's; freezing the 1s moves SC's and PC's gradient
by 7.1e-4.

| Case | frozen_core | steps (bohr) | fragment |
|---|---|---|---|
| `h2o_skew_ccpvdz` | 1 (the O 1s) | 5e-4, 2.5e-4, 1.25e-4 | `h2o_skew_ccpvdz.toml`, `frozen_core` added by the test |

Neither case is shared with `nevpt2/`, whose frozen-core water is
`casscf_df.json`'s symmetric one: that water's two lowest canonical
virtuals are 1.4e-3 hartree apart and of different C₂ᵥ symmetry, and SC,
not invariant to their mixing, has no converging ladder along a
symmetry-breaking step. `qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json`
reproduces `h2o_skew_ccpvdz`'s energies through the C++ tree's own chain.

## `qd_nevpt2_gradient/`

The QD-NEVPT2 gradient's oracle, carried unedited from
`cpp-final:test/gtest/data/qd_nevpt2_gradient/`, written there by
`cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient`,
C++ over the C++ tree's pipeline on a GPU), which is not ported: the data
is frozen. Numerical nuclear gradients of the SC- and PC-QD-NEVPT2 energies
E_K (every eigenstate K of the symmetrized H_eff), and of each DF-SA-CASSCF
root's energy. No other program has a QD-NEVPT2 energy, so the energy
differenced is the tree's own: the same B, the core and virtuals canonical
over the state-averaged Fock, the same PC cut. Its reference energies are
`qd_nevpt2/`'s (below), so the functional differenced is the one the Rust
energy computes. The bar an analytic gradient is held to is **1e-6
hartree/bohr**; every error bar here is under 1e-7.

| case | roots, weights | SC/PC | steps (bohr) | inactive gaps (core, virtual) | H_eff gaps SC (PC) | `qd_nevpt2/` case |
|---|---|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3` | 3, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.072, 7.6e-3 | 0.1545, 0.1986 (0.1546, 0.1985) | `h2co_skew_ccpvdz_sa3` |
| `h8_ring_sto3g_sa3` | 3, equal | both | 1e-4, 5e-5, 2.5e-5 | —, 1.8e-3 | 0.1416, 4.7e-3 (0.1400, 6.0e-3) | `h8_ring_sto3g_sa3_polished` |
| `h6_631g_sa2` | 2, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.28, 0.023 | 0.2907 (0.2898) | `h6_631g_sa2` |
| `h8_sto3g_sa3` | 3, equal | SC | 5e-4, 2.5e-4, 1.25e-4 | 0.039, 0.10 | 0.7512, 0.0152 | `h8_sto3g_sa3_polished` |
| `h2co_ccpvdz_sa2` | 2, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.020, 8.8e-5 | 0.1581 (0.1582) | `h2co_ccpvdz_sa2` |
| `h2co_ccpvdz_sa2_weighted` | 2, 0.7/0.3 | both | 1e-3, 5e-4, 2.5e-4 | 0.012, 2.0e-3 | 0.1589 (0.1587) | `h2co_ccpvdz_sa2_weighted` |
| `h2co_skew_ccpvdz_sa3_weighted` | 3, 0.4/0.4/0.2 | both | 1e-3, 5e-4, 2.5e-4 | 2.6e-3, 3.6e-3 | 0.1555, 0.2029 (0.1566, 0.1907) | none |
| `h8_ring12_ccpvdz_cas66_sa2` | 2, equal | both | 4e-4, 2e-4, 1e-4 | —, 2.2e-3 | 0.0867 (0.0861) | none |

Every case is a closed-shell singlet over cc-pVDZ-JKFIT, its active space
the RHF's frontier orbitals. The H₈ cases keep the C++ tree's names, and
their geometry, space and weights are `qd_nevpt2/`'s polished cases'; the
two with no `qd_nevpt2/` case are the C++ tree's gradient-oracle cases.
The inactive gaps are the smallest between two canonical core, or two
canonical virtual, orbital energies of the state-averaged Fock (— for a
core of one orbital): a near-degenerate pair is why the rings take small
steps, since SC is not invariant to the pair's rotation.

- **Directional** (every case): g · u along three unit vectors u in the
  3N space (`directions`, seeded by `seed`), translation and rotation
  projected out, each first projected onto the totally symmetric
  displacements of the geometry's symmetry (the C2v formaldehyde cases'
  directions are totally symmetric, where SC's mixing of near-degenerate
  virtuals of two irreps cannot enter).
- **Full** (`h2co_skew_ccpvdz_sa3`, `h8_ring12_ccpvdz_cas66_sa2`,
  `single_state_h2o_skew_ccpvdz`): every Cartesian component.
- **`h8_sto3g_sa3` is SC only**, as the C++ issue listed it.
- **`h8_ring12_ccpvdz_cas66_sa2`** is the one case over six active
  orbitals, where the index ranges of the 3-RDM and 4-RDM-digest
  contractions of the Sr and Si classes come apart.

**A point.** The reference is RHF, then the DF-SA-CASSCF from the RHF's
frontier orbitals at the case's weights to ‖g‖ < 1e-10 and |ΔE| < 1e-13,
then QD-NEVPT2 over it. A displaced point re-converges the DF-SA-CASSCF
from the reference's orbitals, Löwdin-orthonormalized in the displaced
overlap, at the same weights and bars. Each displaced root is matched to
the reference's by the largest CI overlap, and each eigenstate by the
overlap of its H_eff eigenvector; E_K is invariant to the signs. **The
continuity guard**: every point converged; each root's energy within
2.0 h² of E_r + g_r · ΔR; the active space's smallest overlap singular
value, each matched root's CI overlap and each matched eigenvector's
within 1e-3 of 1; and PC's cut counts the reference's at every point.

**The differences.** Per component, family (`casscf` per root, `sc` and
`pc` per eigenstate) and index: `central`, D(h) at each step; `richardson`,
(4 D(h/2) − D(h)) / 3 over the two finest, **the number to test against**;
`error_bar`, its distance from the Richardson step over the two coarser
**plus `energy_noise` / 2h** at the finest step (the GPU sums reassociate,
and each point's CASSCF stops at its own ‖g‖, so each energy carries noise
of its own, measured per case and recorded as `energy_noise`); and for
`casscf`, `analytic`, the C++ tree's analytic DF-SA-CASSCF gradient, g_r · u.
Before writing, every family and component had Richardson within 2e-7 of
the finest D, an error bar under 1e-7, the ladder ratio in (3.2, 4.8) where
a rung's change clears the noise, the full gradients' translational sums
within their error bars, and each root's CASSCF Richardson within its error
bar of the analytic gradient. **Measured**: error bars at most 9.4e-8
(`h2co_skew_ccpvdz_sa3_weighted`'s PC); CASSCF against analytic within
0.43 of the error bar; two full runs agree to 4.7e-8 hartree/bohr in any
Richardson gradient.

**The cross-check.** `single_state_h2o_skew_ccpvdz.json` is
`nevpt2_gradient.json`'s `h2o_skew_ccpvdz` (its steps, every Cartesian
component) through the same chain without `quasi_degenerate`. Its SC and PC
Richardson gradients match PySCF's and block2's per component within the
two error bars combined (`cross_check`: SC 5.1e-9, PC 4.3e-9, under 0.1 of
the bars).

**The frozen core.** `qd_nevpt2_frozen_core.json` is SC- and PC-QD-NEVPT2
with the lowest n_frozen SA-canonical core orbitals sliced out of
`dfnevpt2`'s integrals and orbital energies (h1eff over the whole core),
on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` and `h2co_skew_ccpvdz_sa3`, the same
states: per variant each root's per-class diagonal couplings, the
symmetrized H_eff, its eigenvalues and eigenvectors ([state][root]), SC's
and PC's. Its gate at the tag: the diagonal against PySCF's class functions
over the same slices (1e-10) and block2's `WickICNEVPT2` with
`frozen = n_frozen` (1e-10). Each variant's `frozen_core` is the C++
tree's spelling, which `[nevpt2] frozen_core` (`docs/nevpt2.md`, "Config")
reads otherwise: `"auto"` (the chemical core, n_frozen 2) is `true`, and a
count is that count. The C++ tree's frozen-core QD gradient test read its
skew H₂CO at `"auto"`, QD state 1, whose energies it held to these
eigenvalues (1e-8) before differencing them.

**The config fragments.** Each case's geometry, basis, active space and
weights are `fb-steps`' `tests/data/nevpt2_gradient/<case>.toml` with its
`<case>.xyz` (`[molecule]`, `[basis]`, `[eri]`, `[scf]`, `[casscf]`,
`[nevpt2]`; a QD case's with `quasi_degenerate = true`), named by the case;
`single_state_h2o_skew_ccpvdz` reads `h2o_skew_ccpvdz.toml`, and the
frozen-core cases their QD case's with `frozen_core` added. A test adds
`[gradient]` and the contraction. `h2co_ccpvdz` has none: its fragment
went with its last `fb-steps` reader, and its gradient starts from
`scf.json`'s row (#3792); nor have `h6_631g_sa2` and
`h2co_skew_ccpvdz_sa3_weighted`, whose QD gradients and couplings start
from `scf.json`'s `h6_631g` and `h2co_skew_ccpvdz` rows (#3684, #3754).

`tests/pytest/test_nevpt2_gradient_reference.py` holds both directories to
this section with the standard library: each file's bytes to a pinned
SHA-256 (the data is frozen), its keys and shapes, each Richardson value
recomputed from its two finest central differences, every error bar under
1e-7; each shared case's reference energies (CASSCF roots and H_eff
eigenvalues, SC and PC) against `qd_nevpt2/`'s at 1e-7 hartree, the energy
goldens' own bar, the cross-check's against `nevpt2_gradient.json`'s, and
the frozen-core cases' CASSCF energies against `qd_nevpt2/`'s; and each
config fragment to its case.

## `qd_nevpt2_nac/`

The QD-NEVPT2 derivative coupling's oracle, d_PQ =
½ [⟨Ψ⁽⁰⁾_P|∇Ψ̃_Q⟩ + ⟨Ψ̃_P|∇Ψ⁽⁰⁾_Q⟩] (`docs/nevpt2_gradient.md`, "The
coupling"; Park 2020, Eqs. 45–54), SC and PC, carried unedited from
`cpp-final:test/gtest/data/qd_nevpt2_nac/` (its README there is the long
form: the noise measurements, the ladder ratios, the visibility tables and
the cross-backend study). Neither generator is ported: the data is frozen,
its bytes pinned. Two directories, two oracles:

- `brute_force/`, written by `cpp-final:tools/emit/qd_nevpt2_nac_reference.py`
  (PySCF, one thread): the first-order wave functions Ψ⁽¹⁾_M built
  explicitly in the full determinant space, the PT2 transition density, and
  central differences of the **whole** coupling and of d^PT2 = Σ_MN T^PQ_MN
  ⟨Ψ⁽¹⁾_M|∇N⟩ alone (Park Eq. 49), which no zeroth-order overlap sees. The
  differences are of that definition's terms, its ½ written in the
  generator, so they check the terms and not the choice of definition.
- `coupling/`, written by `cpp-final:tools/qd_nevpt2_gradient/`
  (`free-breakfast-qd-nevpt2-gradient --coupling`, C++ over the C++ tree's
  pipeline on a GPU): central differences of h_PQ (reference and PT2 parts
  apart) and of the zeroth-order coupling d^NEV + d^CAS (Eqs. 47 + 48)
  through the C++ tree's own DF-SA-CASSCF and QD-NEVPT2, the chain and
  continuity guard of `qd_nevpt2_gradient/` (above), every point polished
  to ‖g‖ < 3e-12.

Every case is a closed-shell singlet over cc-pVDZ-JKFIT. Its geometry,
weights, seed (696) and three directions are `qd_nevpt2_gradient/`'s case
of the same name, and its geometry, basis, space and weights `qd_nevpt2/`'s
case where #3272 carries one:

| directory | case | roots, weights | steps (bohr) | components | `qd_nevpt2/` case |
|---|---|---|---|---|---|
| `brute_force/` | `h6_631g_sa2` | 2, equal | 1e-3, 5e-4, 2.5e-4 | 3 directions | `h6_631g_sa2` |
| `brute_force/` | `h8_sto3g_sa3` | 3, equal | 5e-4, 2.5e-4, 1.25e-4 | 3 directions | `h8_sto3g_sa3_polished` |
| `brute_force/` | `h8_ring_sto3g_sa3` | 3, equal | 6e-5, 3e-5, 1.5e-5 | 3 directions and all 24 Cartesian | `h8_ring_sto3g_sa3_polished` |
| `coupling/` | `h2co_skew_ccpvdz_sa3` | 3, equal | 1e-3, 5e-4, 2.5e-4 | 3 directions and all 12 Cartesian | `h2co_skew_ccpvdz_sa3` |
| `coupling/` | `h2co_skew_ccpvdz_sa3_weighted` | 3, 0.4/0.4/0.2 | 2.5e-4, 1.25e-4, 6.25e-5 | 3 directions | none |
| `coupling/` | `h8_ring_sto3g_sa3` | 3, equal | 6e-5, 3e-5, 1.5e-5 | 3 directions | `h8_ring_sto3g_sa3_polished` |

The overlaps are taken over the full AO cross overlap, so both oracles'
couplings are **total** couplings, the CSF term included
(`use_etfs = false`): not translation-invariant, so no translational sum
of a coupling is checked (h_PQ's is). `h2co_ccpvdz_sa2` is no case: its
roots couple only along an A₂ displacement, which H₂CO has none of.

### The phase rule

d_PQ changes sign with Ψ_P's and with Ψ_Q's, so the phases are part of the
data:

- **CI vectors.** Each root's CI vector at R₀ has its first coefficient
  (row-major over (α string, β string)) within 1e-8 of its largest
  magnitude positive. `brute_force/`'s `reference.ci` holds them.
  `coupling/`'s roots are as the C++ tree's solver left them, and the file
  does not store them: its signs are read off its data (the ring's
  cross-check found s_P s_Q = +1 on every pair of the committed run).
- **H_eff's eigenvectors.** Each column of R has its largest component
  positive: `brute_force/`'s `reference.{sc,pc}_vectors` (n × n, column P),
  `coupling/`'s `reference.{sc,pc}_heff_vectors` (flat, column P at
  [P n, (P + 1) n)).
- **A displaced point** is matched to R₀ root by root (the largest
  \|⟨M(R₀)|N(R)⟩\|) and signed so that overlap is positive; its H_eff is
  carried into that basis and its eigenvectors matched and signed the same
  way against R(R₀).
- **A consumer whose phases differ** multiplies d_PQ (and h_PQ) by
  s_P s_Q, its own signs against these: s_P read off the overlap of its
  root vectors with the reference's, carried through R. Only P < Q is
  written (`pairs`); d_QP = −d_PQ. The bra is P and the ket Q, as in
  `fb_mcscf`'s CASSCF coupling.

### `brute_force/`

`<case>.json` and `<case>/{sc,pc}_pt2_density.npy`. The density is
[M, N, x, y] = ⟨Ψ⁽¹⁾_M|E_xy|N⟩, E_xy spin summed, every ordered pair (M, N)
with the diagonal, over all n_mo orbitals (core, active, virtual),
(n, n, n_mo, n_mo) `'<f8'` in Fortran order; it is zero outside the
(t,i), (a,t) and (a,i) blocks (x, y), to 8.3e-15 of its largest element.
**It is over the tag's `qd_nevpt2/` fixture states**, which this tree does
not carry byte for byte: #3272's regenerated `h6_631g_sa2` and the
`_polished` H₈ cases sit at the polished R₀ the differences are taken at
(H_eff eigenvalues within 1.6e-11 of `reference`), up to 5.2e-8 hartree in
H_eff and 1.4e-6 in a CI coefficient from the tag's unpolished fixtures.
The differences are over the polished R₀ (‖g‖ ≤ 1.0e-14) and its displaced
points (each polished, ‖g‖ ≤ 3.1e-14).

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `atoms` (bohr), `ncore`, `ncas`, `nelecas`, `nmo`, `weights` | The case |
| `steps`, `seed`, `directions` | The three steps, halving; `directions` 3 × 3N, atom-major |
| `pairs` | P < Q, the order of every per-pair list |
| `noise`, `noise_measured` | Per scheme and term, per pair: three times the largest restart distance, at least 1e-14 |
| `fixture` | Ψ⁽¹⁾'s self-checks and the density's off-block maximum on the tag's fixture state, and its CI and H_eff against the tag's `qd_nevpt2/` |
| `reference` | The polished R₀: `gradient_norm`, `hessian_least_eigenvalue`, `casci_energies`, `ci` (signed), `inactive_gaps`, `psi1`, and per scheme `heff` (symmetrized), `energies`, `vectors` (R), `heff_gaps` |
| `directional`, `full` | Per scheme (`sc`, `pc`), per term (`zeroth` = d^NEV + d^CAS, `pt2` = d^PT2, `total`), a list over components of `central` (per step, per pair), `richardson`, `error_bar`, `richardson_minus_finest` (per pair) and `ratios`; `full` null but on the ring |
| `displaced` | Per family and component, per step the [−h, +h] pair of each scheme's overlap matrices, so every difference can be redone |
| `guard`, `checks`, `visibility`, `tolerances`, `provenance` | The generator's checks and bars, PySCF and numpy versions, the command |

`richardson` is (4 D(h/4) − D(h/2)) / 3 over the two finest steps, **the
number to test against**; `error_bar` is \|R(fine) − R(coarse)\| +
`noise` / 2h_finest. Every error bar is under 2e-7 (the largest, 1.7e-7, on
the ring's SC pair (1, 2), 4.7 mEh apart in H_eff); a consumer's bar is
twice it. d^PT2 is 7e-5 to 5e-2 of the whole coupling, which is why it is
differenced apart.

### `coupling/`

`<case>.json`. Per pair, the families differenced are `{sc,pc}_h_reference`
(Σ_r R_rP R_rQ E_r, h_PQ's reference part), `{sc,pc}_h_pt2`
(R_Pᵀ (H_eff − diag E) R_Q), `{sc,pc}_h` (h_PQ), `{sc,pc}_zeroth`
(Σ_MN R_MP(R₀) R_NQ(R) S_MN(R₀, R), d^NEV + d^CAS) and `casscf_zeroth`
(S_IJ(R₀, R), the roots' own coupling with QD off, with `analytic`, the
C++ tree's DF-CASSCF coupling); and from the Richardson values,
`{sc,pc}_d_nev` = h / (E_Q − E_P) and `{sc,pc}_d_cas`.

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `atoms` (bohr), `ncore`, `ncas`, `nelecas`, `active`, `weights`, `schemes` | The case |
| `steps`, `energy_noise`, `noise` | Per family, with `noise.measured` the restarts' |
| `pairs`, `seed`, `directions` | As `brute_force/`'s |
| `reference` | The polished R₀: `casscf_energies`, `casscf_gaps`, `{sc,pc}_energies`, `{sc,pc}_heff` (n × n flat, the roots' basis), `{sc,pc}_heff_vectors` (R), `{sc,pc}_heff_gaps`, `gradient_norm`, `casscf_gradient`, `inactive_gaps`, `pc_dropped`, `agreement` (with the tag's `qd_nevpt2/`), `nac` (per pair the CASSCF coupling's `total`, `numerator`, `csf`) |
| `directional`, `full` (skew H₂CO SA-3 only) | Per family a list over pairs of `central` (per step), `richardson`, `error_bar` (one per direction, or n_atom × 3 rows); `checks`; `displaced`, per component and step every family's [−h, +h] values and ‖g‖ |
| `guard`, `visibility` | `qd_nevpt2_gradient/`'s guard with `polish_passes`; each term's size against its bar |
| `brute_force_cross_check` | The ring only: `zeroth` against `brute_force/`'s along the same directions |

Same `richardson` and `error_bar` as `brute_force/`'s, the noise per family.
Every error bar is under 5e-6, a bound and not a target: under 2e-7 but
for skew H₂CO's `zeroth` (5.6e-7), the weighted case's PC `zeroth` (3.9e-6)
and PC h (3.6e-7), and the ring's `zeroth` (5.2e-7 SC, 2.3e-7 PC, a bar
widened to carry a CUDA–HIP round-off offset in its SC pair (1, 2); the
tag's README has the study). The derived `d_nev` carries h's bar over the
gap, up to 7.2e-6 on the ring's pair (1, 2). The ring's `zeroth` agrees
with `brute_force/`'s within 0.10 (SC) and 0.06 (PC) of the two bars
combined.

### The guard

`tests/pytest/test_nevpt2_gradient_reference.py` holds both directories to
this section with the standard library: each file's bytes to a pinned
SHA-256 (the data is frozen); each case's keys, pairs and orthonormal
directions; every ladder's Richardson value recomputed from its two finest
central differences and its error bars under the directory's bound (2e-7,
5e-6); each density's shape, order and off-block zero; `d_nev` against
h over the eigenvalue gap; the ring's cross-check; the phase rule above on
every case; and each case's reference energies (CASSCF roots and H_eff
eigenvalues, SC and PC) against `qd_nevpt2/`'s at 1e-7 hartree on the cases
#3272 carries (the largest miss 1.6e-11) and against `qd_nevpt2_gradient/`'s
same case on all six (its seed and directions equal).

### Regenerating

Only at the tag, from its checkout:
`UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools tools/emit/qd_nevpt2_nac_reference.py [case ...]`
(a few minutes) for `brute_force/`, and
`build-hip/tools/qd_nevpt2_gradient/free-breakfast-qd-nevpt2-gradient test/gtest/data --coupling [case ...]`
on a GPU for `coupling/`. A file regenerated there is a new file here, its
pinned bytes changed with it.

## `nevpt2_hessian/`

The NEVPT2 Hessian's fixed-weight references (`docs/nevpt2_hessian.md`,
"The bars"), carried unedited from three directories at the tag:
`cpp-final:test/gtest/data/nevpt2_hessian/`, the fixed-weight state
Hessians of `cpp-final:test/gtest/data/qd_nevpt2_hessian/` and
`cpp-final:test/gtest/data/pc_nevpt2_degenerate/`. Their generators,
`cpp-final:tools/nevpt2_hessian/` and the C++ driver
`cpp-final:tools/qd_nevpt2_hessian/`, are not ported: the data is frozen.
No other program has an NEVPT2 Hessian, so each is semi-numerical: a
fourth-order central stencil at steps h, h/2 and h/4 over a gradient, every
displaced point re-converged through a continuity guard. **An analytic
Hessian is held to each element's `bar`**, the larger of its two elements'
column bars, |D(h/2) − D(h/4)| or the measured noise floor where that is
larger; `h2co_neardeg_sto3g` and the degenerate-pair cases at twice it
(`docs/nevpt2_hessian.md`, "The bars"). Every case's fitting set is
`data/aux_basis/cc-pVDZ-JKFIT.json`, all-electron, closed-shell, over the
tree's own basis JSON (the recorded SHA-256s are the tree's files').

The C++ tree's MECI and crossing files beside them (`ethylene_*`), its
weight search (`qd_weight_search.json`), `h4_631g_sa2`'s PySCF reference
point (`h4_631g_sa2.pyscf.json`) and `h2nb_sto3g_sa2`'s coupling analysis
(`h2nb_sto3g_sa2.analysis.json`) are not carried: the crossing and seam
forms are out of the milestone's scope, and no Rust test reads the other
three.

### The one-root ladders

Written by `cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py` (#803 there):
the stencil over the fourth-order central gradient (step δ) of
re-converged PySCF energies, SC by `mrpt.NEVPT` and PC by block2's
`WickICNEVPT2` at the C++ step's cut. All STO-3G, one state, `frozen_core`
0. Every judged ratio lies in (12.8, 19.2); an element below its noise
floor (2.6e-8 to 6.2e-8) takes the floor as its bar.

| case | kind | CAS, `active` | h, δ (bohr) | inactive gaps (core, virtual) | schemes, blocks defined | bar, max (hartree/bohr²) |
|---|---|---|---|---|---|---|
| `h2co_skew_sto3g` | skew H₂CO (C1) | (4,4), 6–9 | 0.03, 5e-3 | 0.140, 0.341 | CASSCF, SC, PC; every block | 2.0e-7, 1.8e-7, 1.8e-7 |
| `nh3_cs_sto3g` | NH₃ (Cs), symmetry-adapted coordinates (7 A′, 5 A″) | (2,2), 3 and 5 | 0.03, 5e-3 | 0.285, 0.289 | CASSCF, PC every block; SC the A′ block alone (`may_fail`; its A″ × A″ pairs [7,8], [8,10], [8,11] fail bilinearity, `failing_pairs`) | 5.5e-8, 5.7e-6 (the failed block), 5.5e-8 |
| `h2co_neardeg_sto3g` | H₂CO with a near-degenerate virtual pair, not stationary | (4,4), 6–9 | 0.04, 5e-3 | 0.185, **6.0e-3** | CASSCF, PC; every block (no SC: not invariant to the pair's rotation) | 1.2e-7, 1.9e-7 |
| `hcn_sto3g` | linear HCN (C∞v), coordinates A1, B1, B2; PC's Sir metric has two null modes by symmetry | (4,4), 5–8 | 0.03, 5e-3 | 0.253, 0.758 | CASSCF, SC, PC; every block | 2.1e-7, 2.1e-7, 2.1e-7 |

`nh3_cs_sto3g`'s `active` [3, 5] is the case's state: from the RHF's
frontier [4, 5] this tree's CASSCF leaves the mirror and lands 4.75 mEh
higher. Keys (per case): `atoms` (bohr), `ncore`, `ncas`, `nelecas`,
`active`, `weights`, `energies`, `e_corr`, `classes`, `inactive_gaps`,
`steps`, `coordinates` (`labels`, `irreps`, `vectors`, row j the Cartesian
vector of coordinate j; a Cartesian Hessian is Qᵀ H Q), `may_fail`, and per
scheme (`casscf`, `sc`, `pc`, absent or null where not laddered)
`gradient`, `hessian` (the finest rung, symmetrized, in the coordinates),
`bar`, `ladder`, `ratios`, `column_bar`, `asymmetry`, `noise`, `points`,
`bilinearity`, `failing_pairs`, `asymmetric_pairs`, `failed_blocks`.

### The QD ladders

Written by `cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py` over the
driver `cpp-final:tools/qd_nevpt2_hessian/` (#953 there): the stencil over
the C++ tree's analytic QD gradient G(W), at W = u_K u_Kᵀ for each state
(`states`) and W^P + W^Q for each pair (`pairs`), the states tracked by
their H_eff eigenvectors. cc-pVDZ or 6-31G, Cartesian coordinates, every
block defined. Every element settled inside its floor, so every bar is its
floor; each pair is its two states' sum within the three bars.

| case | system, weights | CAS | scheme, h (bohr) | inactive gaps (core, virtual) | quantities | bar, max (hartree/bohr²) |
|---|---|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3` | skew H₂CO cc-pVDZ, 1/3 each | (4,3) | SC 3.125e-4; PC 2.5e-3 | 0.072, 7.6e-3 | states 0–2, pairs (0,1), (0,2), (1,2), both schemes | SC 5.0e-7, PC 6.4e-8 |
| `h2co_skew_ccpvdz_sa3_weighted` | the same, 0.4/0.4/0.2 | (4,3) | PC 2.5e-3 | 2.6e-3, 3.6e-3 | states 0–2 and every pair, PC alone (SC does not settle) | 1.4e-7 |
| `h2co_skew_ccpvdz_sa3_w424` | the same, 0.4/0.2/0.4 | (4,3) | SC 3.125e-4 | 0.084, 6.5e-3 | states 0–2 and every pair, SC alone (SC's unequal-weight case) | 3.5e-7 |
| `h4_631g_sa2` | two twisted H₂ 6-31G, 1/2 each | (2,2) | SC 3.125e-4; PC 5e-3 | —, 0.084 | states 0, 1, pair (0,1), both schemes | SC 7.0e-8, PC 4.4e-9 |
| `h2nb_sto3g_sa2_hessian` | H₂N–B STO-3G (C2v), 1/2 each, roots 1A1 and 1B2, symmetry-adapted coordinates (`coordinates`, as `h2nb_sto3g_sa2`'s); SC's Srsi tuples empty for one root and populated for the other | (4,3) | SC 3.125e-4; PC 2.5e-3 | 0.275, 0.148 | SC state 0 over every coordinate but B1 1, B2 1 and B2 2 (`steps.sc.coordinates`; along those three SC's surface crosses over and does not ladder, `not_laddered`, #1093 there); PC states 0, 1 and pair (0,1) over every one but B2 1 and B2 2 | SC 1.7e-8 |
| `h2nb_sto3g_sa2` | the same system: no Hessian, the coupling C_01 = H_eff[0][1] (zero by symmetry at the point) differenced along B2 1, B2 2 and their sum (`sc[0].directions`), its bilinearity, and the analytic Hessians' expected refusals (`expected_refusals`: none under SC) | (4,3) | SC 4e-5 | 0.275, 0.148 | C_01's ladders, SC | — |
| `nh3_c3v_631g_sa2_degenerate` | C3v NH₃ 6-31G, 1/2 each, virtual e pairs degenerate at f^SA | (8,7), 1–7 | PC 2.5e-3, `pc_floor` 1e-10 | —, 6.5e-14 | the pair (0,1) and the seam (0,1) at its `w`, no state; PC | 1.2e-7, 8.2e-8 |

The two `h2nb_*` record their Hessians over a block of the coordinates
(`steps.<scheme>.coordinates`, their labels), which
`tests/common/nevpt2_hessian.rs` reads as each Hessian's `block`.
`nh3_c3v_631g_sa2_degenerate`'s pair and seam are the crossing forms,
outside the milestone; its state Hessians at the floor are
`qd_nh3_c3v_631g_sa2`'s, below. Keys: `atoms` (`[symbol, bohr]`), `ncas`,
`nelecas`, `active` (null for the RHF's frontier), `weights`, `schemes`,
`pairs`, `pc_floor` (where not the round-off cut), `reference` (the
CASSCF energies, H_eff, its eigenvalues and eigenvectors per scheme),
`steps` per scheme, `stencil`, `coordinates` (the identity), `tolerances`,
`guard`, and per scheme `states` (`state`), `pairs` (`pair`) and `seams`
(`seam`, `w`, `roots`, `sign`), each with `gradient`, `hessian`, `bar`,
`ladder`, `ratios`, `column_bar`, `asymmetry`, `noise`, `points`.

### The degenerate-pair ladders

Written by `cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py`
(#1268, #1277, #1314 there): the C++ tree's own numerical `[hessian]`
through its `free-breakfast` binary, the ladder at h = 1e-3, 5e-4, 2.5e-4
bohr (the step's default) of the analytic PC gradient, or the PC-QD
state's tracked by its eigenvector, at `pc_floor` 1e-10, Cartesian
coordinates. Every ladder settled; every bar is the measured noise floor.
The analytic Hessian takes these pairs through their off-diagonal f in
turned bases; the ladder differences gradients that never see that
construction.

| case | system | CAS, `active` | pairs under 1e-6 Eh | schemes, blocks defined | bar (hartree/bohr²) |
|---|---|---|---|---|---|
| `nh3_c3v_631g` | C3v NH₃ 6-31G | (8,7), 1–7 | virtual e (10, 9), (12, 11), 3e-14 | PC, every block | 4.1e-7 |
| `nh3_near_631g` | the same, H1 moved 2e-6 bohr along x | (8,7), 1–7 | the same, 7.4e-8 | PC, every block | 3.2e-7 |
| `nh3_split_631g` | the same, H1 moved 3e-5 bohr along x | (8,7), 1–7 | none: 1.1e-6 and 2.9e-6, inside PC's 1e-4 Eh reach | PC, every block | 3.1e-7 |
| `ch4_td_631g` | Td CH₄ 6-31G | (8,8), 1–8 | two virtual t2 triples, clusters, 1e-12 | PC, every block | 4.1e-7 |
| `ch4_split_631g` | the same, H1 moved 1e-3 bohr | (8,8), 1–8 | none: a triple inside the reach, the pair (10, 9) at 9.2e-6 | PC, every block | 1.6e-7 |
| `hexatriene_sto3g` | all-trans C₆H₈ STO-3G (C2h) | (6,6), 19–24 | the terminal 1s (5, 4), 4.6e-7 | PC, every block | 1.2e-7 |
| `qd_nh3_c3v_631g_sa2` | `nh3_c3v_631g` SA-2, 1/2 each, PC-QD state 1 | (8,7), 1–7 | virtual e (9, 8), (11, 10) at f^SA, 1e-11 | PC-QD state 1, every block | 4.1e-7 |
| `qd_nh3_near_631g_sa2` | the same, H1 moved 2e-6 bohr along x | (8,7), 1–7 | the same, 2.3e-7 | PC-QD state 1, every block | 4.1e-7 |

Keys: `name`, `atoms` (`symbol`, `coord` in bohr), `charge`, `basis` and
`aux_basis` (`name`), `ncas`, `nelecas`, `active`, `pc_floor`, and `pc`:
`hessian` (the finest rung's, symmetrized), `bar`, `noise`, `unsettled`
(empty), `asymmetry`; a `qd_` case adds `nroots`, `weights`, `state` and
`qd` (the step's tracking report). `provenance` has the C++ commit, the
date and the config the binary ran.

`tests/common/nevpt2_hessian.rs` reads all three layouts into one `Case`
(its geometry, space, weights, coordinates, and each scheme's Hessians by
quantity, each with its bar), and `tests/host/nevpt2_hessian_references.rs`
reads every case against this section's tables.
`tests/pytest/test_nevpt2_gradient_reference.py` holds each file to its
pinned SHA-256, its layout, its Hessians to the symmetrized finest rung and
its bars to the larger column bar and at least the floor, every bar under
1e-6 (`nh3_cs_sto3g`'s failed SC block under 1e-5), each QD pair to its
states' sum within the three bars, the recorded basis hashes to the tree's
files, and each case to its row here; `doc_check/tests/fd_references.rs`
lists each file with its generator at the tag.
