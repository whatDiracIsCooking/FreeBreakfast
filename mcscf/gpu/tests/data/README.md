# The reference data

Reference data `fb-mcscf`'s tests read, never hand-edited. A row here
names a file's generator and its command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `casscf_df.json` | `tests/fock_device.rs`: the water case's recorded CASCI and converged energies, \|g\| and per-pair g; `tests/hessian_device.rs`: its per-pair `hessian_diagonal`, `g_hessian_g` and `hessian_g_norm` at the CASCI start; `fb-steps`' `tests/casscf_device.rs`: `h2o_631g`'s and the two ROHF starts' geometries, spaces and weighted energies, `[casscf]` from the run's own SCF | Carried from `cpp-final:test/gtest/data/casscf/casscf_df.json`, written by `cpp-final:tools/emit/casscf_reference.py --only df` (its README there documents the cases, the keys and the drift, 1e-9) |
| `casscf_start.json`, `casscf_start_<case>_c.npy` | `tests/solve_device.rs`: the start orbitals of `casscf_df.json`'s closed-shell cases, `nao × nmo` in the tree's AO order and normalization, the loop is solved from (its weighted energy, each root's and ‖g‖ against `casscf_df.json`'s `casscf`); `tests/zvectors_device.rs`: `hf_ccpvdz_sa2`, HF cc-pVDZ CAS(4,3) (3σ, one 1π and σ* active, the other 1π core) at two roots, a case of no fixture, whose CASSCF the CP solve refuses as singular | `tools/emit/casscf_reference.py`, the exact RHF's orbitals picked by `active`, as frontier orbitals or by AVAS over the tree's `minao.json`, as `cpp-final:tools/emit/casscf_reference.py` picked them, each start's DF-CASCI checked against the fixture's `casci` at 1e-9 (`hf_ccpvdz_sa2`'s, of no fixture, below its RHF): `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_reference.py` (`--only hf_ccpvdz_sa2` for that case alone) |
| `casscf_fock.json`, `casscf_fock_h.npy`, `casscf_fock_{start,converged}_{c,gamma,gamma2}.npy` | `tests/fock_device.rs` and `tests/hessian_device.rs`: the orbitals and weighted RDMs the Fock and the Hessian are evaluated at | `tools/emit/casscf_fock_reference.py`, which checks its CASCI and converged energies against `casscf_df.json` at 1e-9: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_fock_reference.py` |
| `hessian_device_fd.json` | `tests/hessian_device.rs`: the central difference of the corrected gradient along two unit directions at the water's CASCI start, and g there, its guard | `tests/hessian_device.rs`'s `writes_the_difference_references` (`tests/common/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-mcscf --test hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_device_fd.json` | `tests/relaxed_hessian_device.rs`: the central difference of the corrected gradient, the CI re-solved at each point, along two unit directions at `casscf_stretched.json`'s `h2o_631g_sa3` and `h2o_631g_sa2_unequal` minima, and g there, its guard | `tests/relaxed_hessian_device.rs`'s `writes_the_difference_references` (`tests/common/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-mcscf --test relaxed_hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_blocks_device_fd.json` | `tests/relaxed_hessian_blocks_device.rs`: the central difference of each root's corrected gradient, its RDMs fixed, along two unit directions at `casscf_stretched.json`'s `h2o_631g_sa3_unequal` minimum, and g_I there, its guard | `tests/relaxed_hessian_blocks_device.rs`'s `writes_the_difference_references` (`tests/common/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-mcscf --test relaxed_hessian_blocks_device -- --include-ignored --exact writes_the_difference_references --test-threads=1` |
| `casscf_gradient.json` | The fixed-weight gradient and Z-vector tests (`tests/gradient_device.rs`, `tests/zvector_device.rs`, `tests/lagrangian_device.rs`): PySCF's `df.grad.casscf` terms on H₂O and the skew H₂O, and `df.grad.sacasscf`'s on both roots of H₂CO SA-2 with each root's `Lvec`; `fb-steps`' `tests/casscf_gradient_device.rs`: the H₂O case and CH₂'s triplet through `[casscf]` with `[gradient]` | `tools/emit/casscf_gradient_reference.py`, carried from `cpp-final:tools/emit/casscf_gradient_reference.py`, which checks its energies against `casscf_df.json`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_gradient_reference.py` |
| `dw_casscf.json` | `tests/dw_solve_device.rs`: the dynamically weighted H₂CO CAS(4,3) at β = 3 and 10 Eh⁻¹ from `casscf_start.json`'s `h2co_ccpvdz_sa2` start, each root's energy (1e-8) and the weights (1e-6) | `tools/emit/dw_casscf_reference.py`, PySCF's fixed-weight DF state average in an outer loop setting the weights from its roots until none moves by 1e-10, each solve polished by `casscf_gradient_reference.py`'s Newton steps over its fitted `_scf`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_reference.py` |
| `dw_casscf_derivatives.json`, `dw_casscf_derivatives_beta<β>_c.npy` | The dynamically weighted gradient and coupling tests: the skew H₂CO CAS(4,3), two singlets, at β = 3 and 10 Eh⁻¹, its fixed point (orbitals, signed CI, energies, weights) and, along one committed unit displacement, each root's d · ∇E_I and the pair's d · d_IJ by five-point differences, each with its error estimate | `tools/emit/dw_casscf_derivative_reference.py`, differences over `dw_casscf_reference.py`'s outer loop, the overlaps by `casscf_nac_reference.py`'s `finite_difference`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_derivative_reference.py` |
| `dw_casscf_hessian.json` | The dynamically weighted Hessian's tests: `dw_casscf_derivatives.json`'s fixed point at β = 3 and 10 Eh⁻¹ (its `c` and CI are the start) and, along two committed unit displacements (the first that file's), each root's H_I · d by a Richardson difference, with its error estimate, and each root's gradient at R₀ | `tools/emit/dw_casscf_hessian_reference.py`, the Richardson central difference (h, 2h) of `casscf_hessian_prototype.py`'s dense analytic dynamically weighted gradient, re-converged at each point, refused past an estimate of 1e-7: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_hessian_reference.py` |
| `dw_casscf_hessian_corrections.json` | `tests/dynamic_hessian.rs`: the dynamic weights' Hessian corrections on the dense prototype's skew H₂CO SA-2 CAS(4,3), STO-3G over cc-pVDZ-JKFIT, root 0 at β = 3 and 10 Eh⁻¹, over the 12 coordinates then the three field components: per case `energies`, `weights`, `jacobian` ([r][s]), `second_derivative` ([r][s][t]), `u`, the per-root scalars `energy_x`, `z_g`, `z_g_x`, `g_lambda`, `z_h_lambda` ([r][x]), the right-hand side's coefficients `rhs` ([r][x]), the W′ and W″ terms `w_prime`, `w_double_prime` and the fixed-weight Hessian `fixed` ([x][y]), each term summed from L_xy's, L_xλ λ's and λᵀ L_λλ λ's as the prototype assembles them | `tools/emit/casscf_hessian_prototype.py --fixture`, the analytic assembly alone, about ten seconds: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_hessian_prototype.py --fixture` |
| `casscf_stretched.json`, `casscf_stretched_<case>_{c,ci}.npy`, `casscf_stretched_<case>_root<I>_z_{orb,ci,theta}.npy` | The Z-vector and SA gradient tests (`tests/zvector_device.rs`, `tests/lagrangian_device.rs`): the stretched water's exact gradients and z where PySCF has no method (unequal weights, Θ at three roots) | `tools/emit/casscf_stretched_reference.py --part gradient`, the gradient's part of `cpp-final:tools/emit/casscf_hessian_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part gradient` |
| `casscf_hessian.json`, `casscf_hessian_<case>_<key>.npy`, `casscf_hessian_<case>_root<I>_<key>.npy` | The fixed-weight CASSCF Hessian's tests (`tests/derivative_device.rs`: `c`, `ci`, `rhs_*`, each root's `fock_x`, `root_rhs_*` and `gradient`; `tests/third_derivative_device.rs`: the state averages' `c`, `ci`, `lambda_*`, each root's `z_*`, `third`, `random_*` and `third_random`; `tests/integral_derivative_device.rs`: the state averages' `c`, `ci`, `lambda_*`, each root's `z_*`, `root_rhs_*`, `lxl_lambda`, `lxl_z_fd_*` and its `lxl_z_fd` record; `tests/sa_terms_device.rs`: the state averages' `c`, `ci`, `lambda_*`, `lxf_h`, each root's `z_*`, `lxl_lambda` and `lxf_z_*`): the stretched water's per-term fixture, state-specific and the four state averages carried from `cpp-final:test/gtest/data/casscf_hessian/` (per case `c`, `ci`, `rhs_*`, `lambda_*`; per root E_xy's pieces, `fock`, `fock_x`, the response terms, z's terms, `third`, the eliminated pairs' `coupling` and `rot`, `hessian` and `relaxed_fd`; at a state average I^x z along one coordinate, `lxl_z_fd_*`, the fourth-order central difference (h = 1e-3 bohr) of the SA Hessian along z at fixed parameters, with its `coordinate` and `error_estimate`, |five-point − three-point|, which the `lxl_z_fd` part adds from the committed point without touching the other entries; at a state average `lxf_h`, the three h^F = Cᵀ r_c C about the origin, and each root's I^F z, `lxf_z_*`, the SA Hessian along z at fixed parameters at the integrals (h^F, 0), with its `lxf_z` record (the λ step against half the step, and the ±1e-4 a.u. central difference in the field), which the `lxf_z` part adds the same way), and the partly equal (0.4, 0.4, 0.2)'s `hessian` and `relaxed_fd` by the per-pair rule; `c` in the tree's normalization, its rows in PySCF's AO order (`pyscf_rows`) | `tools/emit/casscf_stretched_reference.py --part hessian`, `cpp-final:tools/emit/casscf_hessian_reference.py` whole again, each Hessian against its Richardson `relaxed_fd` at 1e-7, and `lxl_z_fd_*` within its estimate of the analytic `lxl_z`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part hessian` (`--part lxl_z_fd` for the difference alone, `--part lxf_z` for I^F z alone) |
| `casscf_hessian_directional.json`, `casscf_hessian_directional_<case>_{c,ci}.npy` | The Hessian's second basis: H₂CO CAS(4,3) cc-pVDZ, state-specific and SA-2 at (0.5, 0.5), each root's H·d along one committed random unit d, with its error estimate, and R0's orbitals (the tree's AO order and normalization) and CI | `tools/emit/casscf_stretched_reference.py --part directional`, the Richardson central difference (h, 2h) of PySCF's analytic `df.grad.casscf` / `df.grad.sacasscf`, each displaced solve polished to \|g\| < 1e-10, refused past an estimate of 1e-7: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py --part directional` |
| `casscf_dipole_derivative.json` | The fixed-weight dipole derivative's and IR intensities' tests (#3116, #3117): per case each root's ∂μ_c/∂x, 3 n_atom × 3, by a Richardson difference in the field of an analytic relaxed gradient, with each element's error estimate; H₂CO CAS(4,3) cc-pVDZ state-specific and SA-2 at `casscf_hessian_directional.json`'s R₀, the stretched water state-specific, (0.5, 0.3, 0.2) and (0.4, 0.4, 0.2) at `casscf_hessian.json`'s, the skew H₂CO at dynamic weights (β = 3 and 10, both roots) at `dw_casscf_hessian.json`'s, and the state-specific water's frequencies and intensities from that file's Hessian | `tools/emit/casscf_dipole_derivative_reference.py`, PySCF's `df.grad.casscf` / `df.grad.sacasscf` (H₂CO), `casscf_stretched_reference.py`'s exact gradient (the water) and `casscf_hessian_prototype.py`'s dynamically weighted one (the skew H₂CO) at h + F · r, re-solved at every field point, refused past an estimate or a sum over atoms of 1e-7 e: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_dipole_derivative_reference.py` |
| `casscf_dipole_relaxed.json` | `tests/lagrangian_device.rs`'s relaxed dipole (#3382): `casscf_hessian.json`'s stretched water, state-specific, (0.5, 0.3, 0.2) and (0.4, 0.4, 0.2), each root's μ_c = Σ_A Z_A R_Ac − ∂E_I/∂F_c by a five-point difference of its energy in the field, with its error estimate | `tools/emit/casscf_dipole_derivative_reference.py --relaxed`, `casscf_stretched_reference.py`'s energies at h + F · r, re-solved at every field point, refused past an estimate of 1e-7 e: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_dipole_derivative_reference.py --relaxed` |
| `casscf_nac.json`, `casscf_nac_<case>_c.npy` | The fixed-weight coupling tests (`tests/nac_device.rs`: every ordered pair's transition terms, g^(IJ), h_IJ, `trans_1` and `csf` of H₂CO SA-2 and the skew SA-3, the latter solved from the unequal case's `c`): PySCF's DF couplings and their pieces (numerator, CSF term, `grad_elec_active`, `gen_g_hop_active`'s orbital vector, z) for every ordered pair of H₂CO SA-2 and the skew H₂CO SA-3 at equal weights, and the skew SA-3 at (0.5, 0.3, 0.2)'s directional couplings by the overlaps' difference, with its orbitals, CI and energies | `tools/emit/casscf_nac_reference.py`, carried from `cpp-final:tools/emit/casscf_nac_reference.py` over `casscf_gradient_reference.py`'s CASSCF: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_nac_reference.py` |
| `nevpt2/` (`<case>/<array>.npy`, `nevpt2_cases.json`, `nevpt2_df_frozen_core.json`) | `fb_mcscf::nevpt2`'s tests: N2's DF-NEVPT2 inputs (B blocks, CI, RDMs, h1eff and the external integral blocks) and answers, PySCF's SC and block2's PC per class, at CAS(4,4) to (10,10); frozen-core SC and PC on `h2o_ccpvdz` and `h2co_ccpvdz_sa2` ("`nevpt2/`" below has the layouts and gates) | `tools/emit/nevpt2_reference.py`, carried from `cpp-final:tools/emit/nevpt2_reference.py` and `nevpt2_golden.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_reference.py` |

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
the charge under 1e-7 e; and (slow) reruns it: energies 1e-9 hartree,
each dipole derivative 1e-7 e.
`tests/pytest/test_casscf_dipole_relaxed_reference.py` does the same for
`casscf_dipole_relaxed.json`: R₀ `casscf_hessian.json`'s to 1e-9, each
dipole and its `coarse` recomputed from `field_energies`, each estimate
under 1e-7 e; and (slow) reruns it: energies 1e-9 hartree, each dipole
1e-7 e.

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
(`tests/common/mod.rs`'s `pyscf_rows`). The CI vectors and z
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
`h2o_631g_sa3_mixed` at (0.4, 0.4, 0.2), its pair (0, 1) eliminated)
takes `casscf_stretched_reference.py`'s exact gradient, because PySCF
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
the dynamic ones (`--only` each).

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

## `nevpt2/`

The DF-NEVPT2 references `fb_mcscf::nevpt2`'s tests read: strongly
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
