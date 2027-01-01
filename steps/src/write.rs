//! The run's record on disk, in [`Config::output`]: the directory,
//! `budget.txt` and the copies, made by [`run`] once setup and budget mode
//! have succeeded, before execute mode, so a config error leaves nothing
//! and a killed run keeps them; and `timing.json`, by [`Run::write`], on
//! the host after execute mode. A step's files are its own: each step
//! names them ([`Entry`]) and writes them at its own end, blocking it,
//! each under a temporary name then renamed, with no fsync, from the host
//! bytes it has, and a loaded step writes the bytes it read
//! (`docs/step_files.md`, "Writing"); the table below lists them beside
//! the record. A dry budget (`--budget-only`), and a run with `output` unset
//! (a test's), write nothing (`docs/step_files.md`, "Config").
//!
//! | File | Written | What it holds |
//! |---|---|---|
//! | `budget.txt` | when budget mode ends, and again after execute | the budget table, [`Run::table`]: what `--budget-only` prints; after execute, its "heap, unbudgeted" row the execute's heap growth as the allocation record saw it, where the binary installs it |
//! | `config.toml`, and the xyz file by its own name | when budget mode ends | the config's text as it was read, and a copy of `[molecule] xyz` |
//! | `timing.json` | after execute | `cards`, the runtime's name of each `[resources] devices` card in its order ([`fb_core_gpu::device::name`]: "NVIDIA GeForce RTX 3080"), the card a generated reference records; the run's times: `profile` (`debug` or `release`), `setup`, `budget` and `execute`, and per step of the last execute its [`StepTime`] (`run` the body's time, `compute`'s or `load`'s, and `write` its write's apart, zero for a step that does not write) and `loaded`, whether it loaded its files rather than ran ([`Run::loaded`]), each time integer nanoseconds, each lock its rank's name (`Manager(Eri)`, `Gpu(0)`), and its `scopes`, the step's [`ScopeTime`] rows as a tree: each `name`, `level` (`info`, `debug` or `trace`), `gpu` on a fan-out's thread alone, `count`, `total`, `syncs` and `blocked` (the host waits over its life and the time blocked in them) and its own `scopes`; with `sync_stages`, a stage's `total` runs to the device's end of it |
//! | `overlap.npy` | when the overlap writes (by default for `[overlap]` alone, else `[overlap] write = true`), at the step's end | S, `n_ao × n_ao` float64, a loaded step's the bytes it read |
//! | `core_hamiltonian.npy` | when the core Hamiltonian writes (`[core_hamiltonian] write = true`), at the step's end | H = T + V, `n_ao × n_ao` float64, T and V not apart; a loaded step's the bytes it read |
//! | `guess.npy` | when the guess writes (by default for `[guess]` alone, else `[guess] write = true`), at the step's end | the guess's density D, `n_ao × n_ao` float64, a loaded step's the bytes it read |
//! | `orthogonalizer.npy` | when the orthogonalizer writes (`[orthogonalizer] write = true`), at the step's end | X, `n_ao × n_ao` float64, downloaded from gpu0 when the step writes; a loaded step's the bytes it read |
//! | `metric.npy` | when the metric writes (`[metric] write = true`), at the step's end | (P\|Q), `n_aux × n_aux` float64, one file for every GPU's copy; a loaded step's the bytes it read |
//! | `b.npy` | when the ERI writes (`[eri] write = true`), at the step's end | B, `n_aux × n_col` float64 in C order ([`fb_io::npy::write_npy_c`]), the host slab's bytes as they are, a loaded step's the bytes it read |
//! | `g.npy`, and for an open shell `x.npy` | when the conventional ERI writes (`[eri] mode = "conventional"`, `[eri] write = true`), at the step's end | the slabs G and X, each `n_pp (n_pp + 1) / 2` float64 packed rows, `n_pp = n_ao (n_ao + 1) / 2`, the host slab's bytes as they are; a loaded step's the bytes it read |
//! | `scf.json` | when the SCF writes (by default), at the step's end | `energy`, `residual`, `iterations`, `converged`, `fp32_iterations`, `guess_rank`, `n_alpha` and `n_beta`, each double in its shortest round-trip form |
//! | `orbitals.npy`, `orbital_energies.npy` | when the SCF writes (by default), at the step's end | C, `n_ao × n_ao` float64 in Fortran order ([`fb_io::npy::write_npy`]), and ε, `n_ao`, ascending, the host copies' bytes as they are; a loaded step's the bytes it read |
//! | `fock.npy` | when an open-shell SCF writes (by default), at the step's end | its effective Fock matrix ([`ScfOutput::fock`]), `n_ao × n_ao` float64 |
//! | `localization.json` | when the localization writes (by default), at the step's end | `mode`, `exponent`, `functional_before`, `functional_after` (`L` of the SCF's orbitals and of the localized ones) and `sweeps`, each summed over the blocks, and `orbital_energies`, each localized orbital's `⟨i\|F\|i⟩` in `C_local`'s order, each double in its shortest round-trip form; a load reads the last four |
//! | `localized_orbitals.npy` | when the localization writes (by default), at the step's end | `C_local`, `n_ao × n_alpha` float64 in Fortran order, each block's columns ascending in `⟨i\|F\|i⟩`; a loaded step's the bytes it read |
//! | `localization.molden` | when the localization writes (by default), at the step's end | a report: the localized orbitals as Molden text ([`fb_io::molden::write`]), at occupation 2, an open shell's singly occupied at 1, each at its `⟨i\|F\|i⟩`, then the SCF's canonical virtuals at occupation 0, each at its `ε_a`, over the run's atoms and basis; never read back |
//! | `population.json` | when the populations write (by default), at the step's end | `alpha_populations`, `beta_populations`, `charges` and `spin_populations`, one double per atom in atom order each, in its shortest round-trip form, which a load reads |
//! | `stability.json` | when the stability check writes (by default), at the step's end | `kind`, and per kind it checks (`singlet`, `triplet`) `eigenvalues`, `residuals`, `iterations`, `passes` and `stable`, which a load reads but `stable`; the top level's `stable` and `tolerance`, a report's |
//! | `density.npy`, `energy_weighted_density.npy` | when the densities write (`[densities] write = true`), at the step's end | D and W, the method's density and energy-weighted density, each `n_ao × n_ao` float64 in Fortran order, the host copies' bytes as they are; a loaded step's the bytes it read |
//! | `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`, `nuclear_repulsion_gradient.npy` | when the one-electron gradient writes (`[one_electron_gradient] write = true`), at the step's end | `Σ D dT`, `Σ D dV`, `−Σ W dS` and `dV_nn/dR`, each `n_atom × 3` float64 in hartree/bohr in C order ([`fb_io::npy::write_npy_c`]), the xyz file's atom order, of several QD states (`[gradient] roots`) the first three `states × n_atom × 3`, the list's order; a loaded step's the bytes it read |
//! | `coupling_one_electron_gradient.npy` | beside them, with `[gradient]` beside a multistate coupling | the coupling's passes' kinetic, potential and overlap terms, `passes × 3 × n_atom × 3` float64 in C order, which `nac` takes in place of its own sweep; a loaded step's the bytes it read |
//! | `three_center_gradient.npy`, `metric_weight.npy`, `fitted_pairs.npy` | when the gradient pass writes (`[df_gradient] write = true`), at the step's end | the three-center term, `n_atom × 3` in C order; W, `n_aux × n_aux`; the fitted occupied pairs, `n_aux × n_occ × n_occ` in Fortran order, the store's bytes, a write beside `[gradient] terms` refused at setup; a loaded step's the bytes it read |
//! | `df_gradient.json` | when the gradient pass writes, at the step's end | `aux_batch_width`, the pass's widest aux batch in rows, which a load reads |
//! | `gradient.npy` | with `[gradient]` (by default), under the SCF, `[mp2]`, `[ccsd]`, `[casscf]` or `[nevpt2]`, at the step's end | `dE/dR`, `n_atom × 3` float64 in hartree/bohr, the xyz file's atom order, in C order, of several QD states (`[gradient] roots`) `states × n_atom × 3`, the list's order; a loaded step's the bytes it read |
//! | `gradient.json` | beside `gradient.npy`, at the step's end | `sum_over_atoms` (per axis), `max_abs` and `rms` of the components, `residual` (the SCF's final commutator), beside `[mp2]` or `[ccsd]` with `[gradient]` `response_residual` (the Z-vector's true residual), beside `[ccsd]`'s also `lambda_update` (Λ's last update), and under `[gradient] terms` `terms`: `kinetic`, `potential`, `overlap`, `coulomb`, `exchange` and `nuclear_repulsion`, each `n_atom` rows of three; a load reads `residual` and, beside `[mp2]` with `[gradient]`, `response_residual`; beside `[casscf]` with `[gradient]` `energy` (the root's), `gradient_norm` (the CASSCF's ‖g‖), `root` and `weights`, and of a state average `response_residual` (the Z-vector's true residual, with dynamic weights the largest of the roots') and `response_products`, and with dynamic weights `dynamic_weights_beta`, `mix` (v) and `response_residuals` (each root's), in place of `residual`, which a load reads, and its five `terms`, `two_electron` in place of `coulomb` and `exchange`; beside `[caspt2]` also `e_casscf`, `e2`, `frozen_core`, `shift`, `imaginary_shift`, `max_zc`, `min_inactive_gap`, `asymmetry` and `dropped`, over a state average `max_zeta` and `root_gap`, of a multistate state `multistate`, `state`, `eigenvalues`, `tau` and `heff_gap`, which a load reads, another `multistate` refused; of several `[gradient] roots` `roots` and each state's field a list in their order, `gradient_norm`, `weights`, `contraction`, `eigenvalues` and CASPT2's `multistate`, `frozen_core` and shifts once, a load at other `roots` refused |
//! | `kinetic_hessian.npy`, `potential_hessian.npy`, `overlap_hessian.npy`, `nuclear_repulsion_hessian.npy` | when the one-electron Hessian writes (`[one_electron_hessian] write = true`), at the step's end | `Σ D d²T`, `Σ D d²V`, `−Σ W d²S` and `d²V_nn`, each `3 n_atom × 3 n_atom` float64 in hartree/bohr² in C order, element `(x, y)` at `x 3 n_atom + y`; a loaded step's the bytes it read |
//! | `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy`, `hessian_shell_potential.npy`, `hessian_shell_overlap_first.npy`, `hessian_shell_kinetic_first.npy`, `hessian_shell_potential_first.npy`, `hessian_shell_metric_first.npy` | when the one-electron store writes (`[hessian_shell] write = true`), at the step's end | S's, T's and V's second derivatives by shell pair, then their first derivatives' and M¹'s by aux shell pair, each one-dimensional float64 in the layout's order ([`fb_integrals_host::hessian_store::HessianLayout`]); a loaded step's the bytes it read |
//! | `three_center_hessian.npy`, `coulomb_cross_hessian.npy`, `exchange_cross_hessian.npy` | when the explicit pass writes (`[df_hessian] write = true`, refused beside `[hessian] terms`), at the step's end | the three-center term over `Γᴶ + Γᴷ` and the two cross terms, each `3 n_atom × 3 n_atom` in C order; a loaded step's the bytes it read |
//! | `orbital_response.npy`, `cphf_residuals.npy`, `cphf_right_hand_side.npy`, `cphf_stationary_right_hand_side.npy`, `overlap_derivative_mo.npy`, `fock_derivative_mo.npy`, `overlap_density_two_electron_mo.npy` | when the response part writes (`[scf.response] write = true`), at the step's end | U, at `[scf.response] tolerance`, B and `B̃ = B + r`, each `3 n_atom × n_occ × n_vir`; each coordinate column's residual, `3 n_atom`; the MO stacks of S^x, F^(x) and G(D_S^x), each `3 n_atom × n_occ × n_ao`; each float64 in C order, the coordinate slowest; a loaded step's the bytes it read |
//! | `overlap_derivative_whole_mo.npy`, `fock_derivative_whole_mo.npy`, `first_order_two_electron_whole_mo.npy`, `frozen_active_orbital_response.npy`, `field_orbital_response.npy`, `dipole_whole_mo.npy`, `field_two_electron_whole_mo.npy` | when the response part writes where the MP2 Hessian requests them (`ResponseRequest::stacks`), at the step's end | S^x, F^(x) and G(D^x) whole in the MO basis, each `3 n_atom × n_mo × n_mo`; U's frozen-active block, `3 n_atom × n_act × n_frozen`; the field's U^F, `Cᵀ μ C` and G(D^F), each `3 × n_mo × n_mo`; each float64 in C order, the coordinate or component slowest; a loaded step's the bytes it read |
//! | `overlap_derivative_whole_mo.npy`, `first_order_fock_whole_mo.npy` | when the response part writes where the cubic requests them (`ResponseRequest::first_order`), at the step's end | S^x and the first-order Fock matrix `F^[x] = F^(x) + G(D^x)` whole in the MO basis, each `3 n_atom × n_mo × n_mo`, float64 in C order, the coordinate slowest; a loaded step's the bytes it read |
//! | `hessian_response.json` | when the response part writes, at the step's end | `sweeps`, the most a batch's CPHF took, `passes`, its J/K calls, `dipole_response`, the dipole derivative's stationary response term, `3 n_atom` rows of three, and `dipole_residuals`, its three columns' residuals, all of which a load reads |
//! | `response_hessian.npy` | when the closing products write (`[scf.response_hessian] write = true`), at the step's end | H_resp, `3 n_atom × 3 n_atom` float64 in C order; a loaded step's the bytes it read |
//! | `mo_store_oo.npy`, `mo_store_vo.npy`, `mo_store_vv.npy` | when the MO store writes (`[mo_store] write = true`, where it is built), at the step's end | the blocks `(ij\|Q)`, `(ai\|Q)` and `(ab\|Q)`, each `n_pair × n_aux` float64 in Fortran order, the slab's bytes as they are; a loaded step's the bytes it read |
//! | `hessian.npy` | with `[hessian]` (by default), at the step's end | `d²E/dx dy`, `3 n_atom × 3 n_atom` float64 in hartree/bohr², `x = 3 A + k` in the xyz file's atom order, exactly symmetric, so its Fortran order is its rows'; a loaded step's the bytes it read |
//! | `hessian.json` | with `[hessian]` (by default), at the step's end | `asymmetry` (the largest `\|H − Hᵀ\|` symmetrizing discards), `sum_rule` (the largest `\|Σ_A H[3 A + k][y]\|`), `cphf` (`sweeps`, the most a batch took, `passes`, its J/K calls, `residual`, the largest column's), `frequencies` (cm⁻¹, ascending, an imaginary one negative), `gradient_max_abs`, and under `[hessian] terms` `terms`: `one_electron`, `nuclear_repulsion`, `coulomb`, `exchange` and `response`, each `3 n_atom` rows; a load reads `asymmetry`, `sum_rule` and `gradient_max_abs` |
//! | `kinetic_cubic.npy`, `potential_cubic.npy`, `overlap_cubic.npy`, `nuclear_repulsion_cubic.npy`, `kinetic_cubic_first_order.npy`, `potential_cubic_first_order.npy`, `overlap_cubic_first_order.npy` | when the cubic's one-electron part writes (`[one_electron_cubic] write = true`), at the step's end | E3's four terms and E2's three, each `(3 n_atom)³` float64 in C order as held |
//! | `df_cubic_e3_coulomb.npy`, `df_cubic_e3_exchange.npy`, `df_cubic_e2_coulomb.npy`, `df_cubic_e2_exchange.npy`, `df_cubic_e1_coulomb.npy`, `df_cubic_e1_exchange.npy` | when the cubic's fit part writes (`[df_cubic] write = true`), at the step's end | E3's, E2's and E1's fit parts, Coulomb's and exchange's, each `(3 n_atom)³` float64 in C order as held |
//! | `casscf_df_cubic_e3.npy` | when the CASSCF cubic's k = 3 step writes (`[df_cubic] write = true` under `[casscf]`), at the step's end | The group k = 3, `(3 n_atom)³` float64 in C order as held; beside `[nevpt2]` at the Lagrangian's relaxed density |
//! | `nevpt2_cubic_skeleton.npy` | when the NEVPT2 cubic's skeleton writes (`[nevpt2_cubic_skeleton] write = true`, off by default), at the step's end | ⟨N_I, I^ABC⟩ at `nevpt2_response`'s adjoint, `(3 n_atom)³` float64 in C order as held |
//! | `nevpt2_cubic_response.json` | when the NEVPT2 cubic's response writes (`[nevpt2_cubic_response] write = true`, off by default), at the step's end | `max_zc` (max \|z^c,A\|), `residuals` and `products`, each column's unreduced residual and products of H̃, and `asymmetry`, the cubic product's raw max \|T_ABC − T_BAC\| over max \|T\| |
//! | `nevpt2_cubic_response_b.npy`, `nevpt2_cubic_response_zc.npy`, `nevpt2_cubic_response_z.npy` | likewise | b^A (`count + n_det + n_mo²` a coordinate), z^c,A (`n_mo²`) and (Z, z)^A (`count + n_det`; at a QD state every root's determinants and the pairs of roots), each `k ×` its rows float64 in C order as held, k `[hessian] coordinates`' rows |
//! | `nevpt2_cubic_response_cas.npy`, `nevpt2_cubic_response_z_terms.npy`, `nevpt2_cubic_response_skeleton_second.npy`, `nevpt2_cubic_response_rotation.npy`, `nevpt2_cubic_response_product.npy`, `nevpt2_cubic_response_koo_rows.npy`, `nevpt2_cubic_response_multiplier_z.npy`, `nevpt2_cubic_response_multiplier_zc.npy`; at a QD state `nevpt2_cubic_response_e_rho_2.npy`, `nevpt2_cubic_response_e_rho_1.npy`, `nevpt2_cubic_response_e_rho_0.npy`, `nevpt2_cubic_response_zeta_hessian.npy`, `nevpt2_cubic_response_zeta_third.npy` (at dynamic weights `nevpt2_cubic_response_dynamic_cross.npy`, `nevpt2_cubic_response_dynamic_third.npy`), no `nevpt2_cubic_response_cas.npy` | likewise | the parts past k = 3, eight or at a QD state twelve (`docs/nevpt2_cubic.md`, "One root, assembled", "A QD state"), each `(3 n_atom)³` float64 in C order over the Cartesians projected onto `[hessian] coordinates`' span |
//! | `cubic_response_e1.npy`, `cubic_response_e0.npy` | when the cubic's response part writes (`[cubic_response] write = true`), at the step's end | E1's derivative J/K and one-electron terms and E0, each `(3 n_atom)³` float64 in C order as held |
//! | `cubic.npy` | with `[cubic]` (by default), at the step's end | `E^xyz`, `(3 n_atom)³` float64 in hartree/bohr³, `x = 3 A + k` in the xyz file's atom order, exactly symmetric, so its Fortran order is its C order; a loaded step's the bytes it read |
//! | `cubic.json` | with `[cubic]` (by default), at the step's end | `asymmetry` (the largest spread of the groups' sum under a permutation of its indices, which symmetrizing discards), `sum_rule` (the largest `\|Σ_A E[3 A + k][y][z]\|`), `max_abs`, `normal_modes` (`frequencies` in cm⁻¹, `modes` L in Da^(−1/2), `phi` in hartree/(bohr³ Da^(3/2)) and `phi_cm` in cm⁻¹, `units`), and under `[cubic] terms` `terms`, each group's `norm` and, for `e3`, `e2` and `e1` of the SCF's, the Frobenius norms of `df_cubic`'s `coulomb` and `exchange` parts; beside `[casscf]` `root`; a load reads `asymmetry` and `sum_rule` |
//! | `cubic_e3.npy`, `cubic_e2.npy`, `cubic_e1.npy`, `cubic_e0.npy` | with `[cubic] terms`, at the step's end | the four groups as summed, before symmetrizing, each `(3 n_atom)³` float64 in C order; never read |
//! | `cubic_skeleton.npy`, `cubic_cas.npy`, `cubic_z_terms.npy`, `cubic_skeleton_second.npy`, `cubic_rotation.npy`, `cubic_product.npy`, `cubic_koo_rows.npy`, `cubic_multiplier_z.npy`, `cubic_multiplier_zc.npy`; at a QD state `cubic_e_rho_2.npy`, `cubic_e_rho_1.npy`, `cubic_e_rho_0.npy`, `cubic_zeta_hessian.npy`, `cubic_zeta_third.npy` (at dynamic weights `cubic_dynamic_cross.npy`, `cubic_dynamic_third.npy`), `cubic_term_eigen.npy`, no `cubic_cas.npy` | with `[cubic] terms` beside `[nevpt2]`, at the step's end, with `cubic_e3.npy` | the NEVPT2 cubic's terms (`docs/nevpt2_cubic.md`, "One root, assembled") as summed, before symmetrizing, each `(3 n_atom)³` float64 in C order; never read |
//! | `b_occupied_virtual.npy`, `mp2_pairs.json` | when the MP2's transform writes (`[mp2_pairs] write = true`), at the step's end | B_ia, `n_aux × n_vir × n_occ` float64 in Fortran order over the active occupied orbitals, the slab's bytes as they are, and `aux_batch_width`, the transform's aux batch in rows, which a load reads; a loaded step's the bytes it read |
//! | `pair_energies.npy` | with `[mp2]` (by default), at the step's end | the DF-MP2 pair energies, `n_occ × n_occ × 2` float64 in hartree, Fortran order: `e_os(i, j)` then `e_ss(i, j)` over the active occupied orbitals, each symmetric and summing to its energy; a loaded step's the bytes it read |
//! | `mp2.json` | with `[mp2]` (by default), at the step's end | `energy` (the total), `scf_energy`, `correlation_energy`, `opposite_spin_energy`, `same_spin_energy`, `scs_correlation_energy` (`6/5 E_os + 1/3 E_ss`), `scs_energy`, `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `block_width` and `resident` (the pair phase's blocks); a load reads `opposite_spin_energy`, `same_spin_energy` and `scf_energy` |
//! | `ccsd.json` | with `[ccsd]` (by default), at the step's end | `energy` (the total), `scf_energy`, `correlation_energy`, `mp2_correlation_energy` (the start's), `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `iterations`, the last `energy_change` and `update_norm`, and `t1_diagnostic`; a load reads `scf_energy`, `correlation_energy`, `mp2_correlation_energy`, `iterations`, `energy_change` and `update_norm` |
//! | `ccsd_t1.npy`, `ccsd_t2.npy` | with `[ccsd] write = true` (off by default), at the step's end | the converged amplitudes, `t1` `n_act × n_vir` and `t2` `n_act × n_act × n_vir × n_vir`, float64, C order, `t2[i, j, a, b]`; read by `[ccsd] load`, beside `ccsd.json`, with no iteration |
//! | `ccsd_lambda.json`, `ccsd_lambda_l1.npy`, `ccsd_lambda_l2.npy` | with `[ccsd]` and `[gradient]` under `[ccsd_lambda] write = true` (off by default), at the step's end | the multipliers in the residuals' normalisation, `λ1` `n_act × n_vir` and `λ2` `n_act × n_act × n_vir × n_vir`, float64, C order, `λ2[i, j, a, b]`, and the record: the orbitals' counts, `iterations`, the last update's largest element `update` and its 2-norm `update_norm`, and the two norms; read by `[ccsd_lambda] load`, all three, with no iteration |
//! | `ccsd_density.json`, `ccsd_density_d.npy`, `ccsd_density_gamma3.npy`, `ccsd_density_fock.npy`, `ccsd_density_rhs.npy`, `ccsd_density_x.npy` | with `[ccsd]` and `[gradient]` under `[ccsd_density] write = true` (off by default), at the step's end | the unrelaxed D and `F^g`, `n_mo × n_mo`, and Γ3 in aux rows, `n_aux × n_mo × n_mo`, float64, C order; the right-hand side's three-index part, `n_vir × n_occ`, and the frozen-active block x, `n_frz × n_act`, Fortran order; and the record: the orbitals' counts, `electronic_energy`, `identity`, `asymmetry_occupied`, `asymmetry_virtual` and `trace`; read by `[ccsd_density] load`, every file, running no phase |
//! | `ccsd_response.json`, `ccsd_response_z.npy`, `ccsd_response_relaxed.npy`, `ccsd_response_relaxed_ao.npy`, `ccsd_response_energy_weighted.npy`, `ccsd_response_gamma3.npy` | with `[ccsd]` and `[gradient]` under `[ccsd_response] write = true` (off by default), at the step's end | z, `n_vir × n_occ`, Fortran order; D_rel in the MO basis, `n_mo × n_mo`, and in the AO basis, W in the AO basis, `n_ao × n_ao`, and Γ3_rel in aux rows, `n_aux × n_mo × n_mo`, float64, C order; and the record, `residual` (the true residual) and `sweeps`; read by `[ccsd_response] load`, every file, with no solve |
//! | `ccsd_hessian_response.npy` | with `[ccsd]` and `[hessian]` under `[ccsd_hessian_response] write = true` (off by default), at the step's end | the response part's six terms over the coordinates and the field's three components, `6 × (3 n_atom + 3) × (3 n_atom + 3)` float64 in C order, their sum the part and its field's block; read by `[ccsd_hessian_response] load` |
//! | `hessian.npy`, `hessian.json` | under `[ccsd]` with `[hessian]` (by default), at the step's end | the DF-CCSD Hessian, `Hessian<Ccsd>`'s, as the DF-RHF Hessian's two files: `hessian.json` with `lambda_update`, `response_residual` and `first_order_update` (the first-order amplitudes' worst last update) beside `cphf`, the dipole derivative from the field's three perturbations (`docs/ccsd_hessian.md`, "The dipole derivative") and its `intensities`, and under `[hessian] terms` `terms`: `explicit`, `amplitudes` and `response`; a load reads `asymmetry`, `sum_rule` and `gradient_max_abs` |
//! | `ccsd_hessian_amplitudes.json`, `ccsd_amplitudes_hessian.npy`, `ccsd_quadratic_hessian.npy`, `ccsd_amplitudes_field.npy`, `ccsd_first_order_y.npy`, `ccsd_rotated_stack.npy` | with `[ccsd]` and `[hessian]` under `[ccsd_hessian_amplitudes] write = true` (off by default), at the step's end | the record: the solves' `iterations` and worst `update`, which a load reads, and the batch's `atoms`; the amplitudes' part `Kᵃ + Kᵃᵀ + Q` and its quadratic term Q, `3 n_atom × 3 n_atom`, the field's block `3 n_atom × 3`, and the stacks Y^(x) and K^x, `(3 n_atom + 3) × n_mo × n_mo` with the field's last, float64 in C order; t^x and t^F are in none, a loaded step's unread; a loaded step's the bytes it read |
//! | `ccsd_three_center_gradient.npy`, `ccsd_metric_weight.npy`, `ccsd_df_gradient.json` | when the DF-CCSD gradient's pass writes (`[df_gradient] write = true`, off by default, refused beside `[gradient] terms`), at the step's end | the three-center term, `n_atom × 3` in C order, and W_PQ, `n_aux × n_aux`, float64; and the record, `aux_batch_width`, which a load reads |
//! | `eom.json` | with `[eom]` (by default), at the step's end | `roots`, one object a root, ω ascending: `omega` (hartree), `omega_ev`, `singles_weight` and `residual_norm`; beside them `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals` and the solve's `iterations`; a load reads each root's `omega` and `residual_norm` and `iterations` |
//! | `eom_r1.npy`, `eom_r2.npy` | with `[eom] write = true` (off by default), at the step's end | the right vectors, `R1` `roots × n_act × n_vir` and `R2` `roots × n_act × n_act × n_vir × n_vir`, float64, C order, each root of unit 2-norm over both; read by `[eom] load`, beside `eom.json`, with no iteration |
//! | `eom_left.json`, `eom_l1.npy`, `eom_l2.npy` | with `[eom] properties = true` under `[eom_left] write = true` (off by default), at the step's end | the left vectors, `L1` `roots × n_act × n_vir` and `L2` `roots × n_act × n_act × n_vir × n_vir`, float64, C order, each scaled to `L_k·R_k = 1`, and the record: each root's left `omega`, `omega_ev` and `residual_norm`, the pairings `overlaps` and `largest_overlap`, the orbitals' counts and `iterations`; read by `[eom_left] load`, all three, with no iteration |
//! | `eom_transition.json` | with `[eom] properties = true` under `[eom_transition] write = true` (off by default), at the step's end | each root's `omega` (hartree) and `omega_ev`, the transition dipoles `m0k` and `mk0` (x, y, z, atomic units, about the coordinate origin), its `oscillator_strength` and its reference coefficient `r0`, beside `dipole_origin` and the orbitals' counts; read by `[eom_transition] load`, every root's keys but `omega_ev` |
//! | `casci.json` | with `[casci]` (by default), at the step's end | `ncas`, `nelecas` and `n_core`, which a load holds to `[casci]`'s, `core_energy` (E_core, nuclear repulsion included), `energies`, `spin_squares`, `natural_occupations` (each root's, descending) and `iterations` (the Davidson's), which a load reads |
//! | `casci_rdm1.npy` | with `[casci]` (by default), at the step's end | each root's spin-summed 1-RDM over the active orbitals, `nroots × ncas × ncas` float64 in C order; a loaded step's the bytes it read |
//! | `rasci.json` | with `[rasci]` (by default), at the step's end | `casci.json`'s keys, with `ras`, `min_holes` (absent, 0), `max_holes` and `max_electrons` beside `ncas`, `nelecas` and `n_core`, which a load holds to `[rasci]`'s; with `transition_dipoles = true`, `transition_dipoles` too, which no load reads: an object a pair, `from` the `input` run's root and `to` this one's, its `excitation_energy` (hartree) and `excitation_energy_ev`, `overlap`, `dipole` (x, y, z, atomic units) and `oscillator_strength` |
//! | `rasci_rdm1.npy` | with `[rasci]` (by default), at the step's end | as `casci_rdm1.npy`, `ncas` the sum of `ras` |
//! | `casscf.json` | with `[casscf]` (by default), at the step's end | `ncas`, `nelecas` and `n_core`, which a load holds to `[casscf]`'s, `energy` (the weighted), `energies` and `spin_squares` (each root's), `weights`, `gradient_norm` (‖g‖ over the final CI), `start_gradient_norm` and `start_ci_iterations` (the first macro iteration's ‖g‖ and CI iterations), and `macro_iterations`, `hessian_products` and `jk_passes` (the loop's), which a load reads |
//! | `casscf_orbitals.npy` | with `[casscf]` (by default), at the step's end | the canonical orbitals, core, active and virtual, `n_ao × n_ao` float64 in Fortran order, downloaded from gpu0; a later run's start under `[casscf] start = "input"` |
//! | `casscf_orbital_energies.npy` | with `[casscf]` (by default), at the step's end | the canonical orbital energies, `n_ao` float64: the state-averaged Fock's eigenvalues over the core and the virtuals, its diagonal over the active orbitals |
//! | `casscf_ci.npy` | with `[casscf]` (by default), at the step's end | the roots' CI vectors, `dim × nroots` float64 in Fortran order (root r the column r, PySCF's `fci.direct_spin1` layout), downloaded from gpu0; a later run's CI guess under `[casscf] start = "input"` |
//! | `casscf_rdm1.npy` | with `[casscf]` (by default), at the step's end | each root's spin-summed 1-RDM over the active orbitals, `nroots × ncas × ncas` float64 in C order |
//! | `rasscf.json` | with `[rasscf]` (by default), at the step's end | `casscf.json`'s keys, with `ras`, `min_holes` (absent, 0), `max_holes` and `max_electrons` beside `ncas`, `nelecas` and `n_core`, which a load and `[rasscf] start = "input"` hold to `[rasscf]`'s |
//! | `rasscf_orbitals.npy`, `rasscf_orbital_energies.npy`, `rasscf_ci.npy`, `rasscf_rdm1.npy` | with `[rasscf]` (by default), at the step's end | as `casscf`'s four files, the CI vectors `dim × nroots` over the space's blocks in its order, `dim` the space's determinants, and `ncas` the sum of `ras`; the orbitals and the CI are a later `[rasscf]` run's start, and the orbitals a `[rasci]` run's |
//! | `nevpt2.json` | with `[nevpt2]` (by default), at the step's end | the contraction, `frozen_core` and each root's `reference_energy`, `correlation_energy`, `energy` and eight `classes`, each its `name` and `energy` beside SC's `norm` or PC's `dropped`, which a load reads |
//! | `caspt2.json` | with `[caspt2]` (by default), at the step's end | `frozen_core`, `shift`, `imaginary_shift`, `ipea` and each root's `reference_energy`, `e0`, eight `classes`, each its `name` and `energy`, `e_shift`, `e2`, `energy`, `weight`, `iterations`, `residual` and `least_denominator`, which a load reads |
//! | `nevpt2_response.json` | with `[gradient]` beside `[nevpt2]` (by default), at the step's end | the contraction, `e_casscf`, `e_corr`, `phi`, `max_zc`, `min_inactive_gap`, the Z-vector's `residual` and `products`, the gate's six `asymmetry` blocks and the eight `classes`, each its `name` and `energy` beside PC's `dropped`, and of a QD coupling its `coupling`, the solves' `residuals`, `products` and `tolerances` among it, which a load reads, a coupling without `tolerances` (written before the fold) refused; of several `[gradient] roots` their `states`, each state's field a list in their order, H_eff's `eigenvalues` and the coupling's once, refused loaded at other `roots`; H̃'s probe's `rho`, once, without which a later step cannot start from the record |
//! | `nevpt2_z_orbital.npy`, `nevpt2_z_ci.npy`, `nevpt2_inactive.npy` | beside `nevpt2_response.json`, not of a QD coupling | the Lagrangian's multipliers: Z over the packed pairs, z in the root's full layout, z^c `n_mo × n_mo`; of several `[gradient] roots`, these three and the next row's a trailing state axis in their order |
//! | `nevpt2_adjoint_h.npy`, `nevpt2_adjoint_lambda.npy`, `nevpt2_adjoint_x.npy` | beside `nevpt2_response.json`, not of a QD coupling | the extra MO adjoint of E_corr + Φ the derivative pass reads: h̄ and X, `n_mo × n_mo`, and Λ, `n_aux × n_mo × n_mo` in Fortran order |
//! | `caspt2_response.json` | with `[gradient]` or `[nac]` beside `[caspt2]` when the response writes (`[caspt2_response] write = true`), at the step's end | `frozen_core`, `shift`, `imaginary_shift`, `e_casscf`, `e_shift`, `e2`, the eight `classes`, each its `name`, its `energy` of `e_shift` and what its cut `dropped`, `amplitude_residual`, `multiplier_residual`, `least_denominator`, `phi`, `max_zc`, `min_inactive_gap`, the Z-vector's `residual` and `products` and the gate's six `asymmetry` blocks, which a load reads, another frozen core or shift refused; and `arrays`, the next row's names; over a state average `root`, or of a multistate state `state`, `multistate`, H_eff's `eigenvalues`, `heff_gap` and `tau`, with `max_zeta`, `root_gap`, `mix`, `pairs`, `theta` and at dynamic weights `response_residuals`, another root or state refused; of several `[gradient] roots` their `states`, each state's field a list in their order; of a coupling `states`, its functionals after them in those lists, and `coupling`: its `states`, `pieces`, R (`eigenvectors`), U (`rotation`), the combinations' `theta`, `pairs` and `u`, `ediff`, `heff_gap`, `root_gap`, `max_zeta` and the solves' `residuals`, `products` and `tolerances`, another pair or `pieces` refused |
//! | `caspt2_z_orbital.npy`, `caspt2_z_ci.npy`, `caspt2_inactive.npy`, `caspt2_adjoint_h.npy`, `caspt2_adjoint_lambda.npy`, `caspt2_adjoint_x.npy` | beside `caspt2_response.json` | the Lagrangian's multipliers: Z over the packed pairs, z in the root's full layout, z^c `n_mo × n_mo`; and the extra MO adjoint of E2 + Φ the derivative pass reads: h̄ and X, `n_mo × n_mo`, and Λ, `n_aux × n_mo × n_mo`, in Fortran order; of several `[gradient] roots` a trailing state axis in their order, then a coupling's h_PQ and with `[nac] pieces` d^XMS, without them their folded sum |
//! | `nevpt2_hpq_z_orbital.npy`, `nevpt2_hpq_z_ci.npy`, `nevpt2_hpq_inactive.npy`, `nevpt2_hpq_adjoint_h.npy`, `nevpt2_hpq_adjoint_lambda.npy`, `nevpt2_hpq_adjoint_x.npy` | beside `nevpt2_response.json` of a QD coupling (`[nac]` beside `[nevpt2] quasi_degenerate`) | h_PQ's multipliers and extra adjoint, the coupling's own, in the layouts of the two rows above (with `[nac] pieces = false` the summed functional's, its one folded solve's) |
//! | `nevpt2_roots_z_orbital.npy`, `nevpt2_roots_z_ci.npy`, `nevpt2_roots_z_theta.npy`, `nevpt2_roots_gradient.npy` | beside `nevpt2_response.json` of a QD state with dynamic weights (not a coupling), its record then holding `dynamic`'s p, a, q and u | every root's own z_o, the packed pairs × `nroots`, z_c, `dim × nroots × nroots`, Θ, every pair × `nroots`, and g_r, the packed pairs × `nroots`, float64 in Fortran order from the heap, as `casscf_response`'s `casscf_roots_*` |
//! | `nevpt2_nac_z_orbital.npy`, `nevpt2_nac_z_ci.npy`, `nevpt2_nac_motion.npy` | beside `nevpt2_response.json` of a QD coupling (`[nac]` beside `[nevpt2] quasi_degenerate`) | d^CAS's then d^PT2's multipliers, Z over the packed pairs × 2 and z every root's × 2, downloaded from gpu0, and their basis-motion matrices, `n_ao × n_ao × 2`, in Fortran order; with `[nac] pieces = false` the multipliers zeros and d^CAS's matrix their sum's. `caspt2_nac_z_orbital.npy`, `caspt2_nac_z_ci.npy` and `caspt2_nac_motion.npy` beside `caspt2_response.json` of a coupling (`[nac]` beside `[caspt2] multistate = "xms"`) the same |
//! | `mp2_gamma.npy`, `mp2_density_occupied.npy`, `mp2_density_virtual.npy` | when the DF-MP2 gradient's density phase writes (`[mp2_density] write = true`), at the step's end | Γ_ia, `n_aux × n_vir × n_act` float64 in Fortran order over the active occupied orbitals, the slab's bytes as they are, and the unrelaxed density's P_ij, `n_act × n_act`, and P_ab, `n_vir × n_vir`; a loaded step's the bytes it read |
//! | `mp2_lagrangian.npy`, `mp2_unrelaxed_occupied.npy`, `mp2_unrelaxed_density.npy`, `mp2_unrelaxed_response.npy`, `mp2_y_oo.npy`, `mp2_y_ov.npy`, `mp2_y_vv.npy` | when the DF-MP2 gradient's Lagrangian writes (`[mp2_lagrangian] write = true`), at the step's end | float64 in Fortran order: the Z-vector's right-hand side ℓ, `n_vir × n_occ`; P⁰'s occupied block, `n_occ × n_occ`; P⁰_AO and `G(P⁰_AO)`, `n_ao × n_ao` each; Y^oo, `n_occ × n_act`, Y^ov, `n_occ × n_vir`, and Y^vv, `n_vir × n_vir`; a loaded step's the bytes it read |
//! | `mp2_response.json`, `mp2_z_vector.npy`, `mp2_relaxed_density.npy`, `mp2_energy_weighted_density.npy` | when the DF-MP2 gradient's response writes (`[mp2_response] write = true`), at the step's end | `residual` (the Z-vector's true residual) and `sweeps`, which a load reads; float64 in Fortran order: z, `n_vir × n_occ`; the relaxed density's correction P_AO and the energy-weighted density W, `n_ao × n_ao` each; a loaded step's the bytes it read, the relaxed density in the MO basis formed from z and the blocks it reads of `mp2_lagrangian` and `mp2_density` |
//! | `mp2_three_center_gradient.npy`, `mp2_metric_weight.npy`, `mp2_fitted_store.npy` | when the DF-MP2 gradient's pass writes (`[df_gradient] write = true`, refused beside `[gradient] terms`), at the step's end | the three-center term, `n_atom × 3` in C order; W_PQ, `n_aux × n_aux`, and the fitted store, `n_aux × n_occ × n_mo`, in Fortran order; a loaded step's the bytes it read |
//! | `casscf_response.json`, `casscf_z_orbital.npy`, `casscf_z_ci.npy`, and with dynamic weights `casscf_roots_z_orbital.npy`, `casscf_roots_z_ci.npy`, `casscf_roots_z_theta.npy`, `casscf_roots_gradient.npy` | when a state average's Z-vector writes (`[casscf_response] write = true`), at the step's end | `residuals` (each solve's true residual, one a root with dynamic weights, a coupling's last past them), `products` (H̃'s, each solve's), `theta` (Θ, a rotation a pair of roots) and `mix` (v, of a coupling u, empty at fixed weights), which a load reads; float64 in Fortran order: z_o over the packed pairs, and z_c, `dim × nroots`, downloaded from gpu0; with dynamic weights every root's own z_o, the packed pairs × `nroots`, z_c, `dim × nroots × nroots`, Θ, every pair × `nroots`, and g_r, the packed pairs × `nroots`, from the heap; a loaded step's the bytes it read |
//! | `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy`, `casscf_densities.npy` | when the CASSCF gradient's pass writes (`[df_gradient] write = true` under `[casscf]`), at the step's end | the three-center term, `n_atom × 3` in C order; W_PQ, `n_aux × n_aux`, and D then W, `n_ao × n_ao × 2`, in Fortran order; of several passes each pass's after another's, one a QD state of `[gradient] roots` in its order, then a coupling's; a loaded step's the bytes it read |
//! | `casscf_explicit_hessian.npy`, `casscf_hessian_metric_weight.npy`, `casscf_hessian_densities.npy`, `casscf_fock_derivative.npy`, `casscf_rhs_orbital.npy`, `casscf_rhs_ci.npy`, `casscf_hamiltonian_derivative.npy`, and of one root and of a state average's root at fixed weights `casscf_field_connection.npy`, and of a state average's root `casscf_rhs_theta.npy`, `casscf_root_rhs_orbital.npy`, `casscf_root_rhs_ci.npy`, `casscf_root_rhs_theta.npy`, and with dynamic weights `casscf_roots_fock_derivative.npy`, `casscf_roots_rhs_orbital.npy`, `casscf_roots_rhs_ci.npy`, `casscf_roots_rhs_theta.npy`, `casscf_energy_derivative.npy`, `casscf_roots_z_rhs.npy`, and beside a QD `[nevpt2]` `casscf_zeta_skeleton.npy`, `casscf_zeta_mixed.npy`, and under the `CouplingPairs` request `casscf_pair_explicit_hessian.npy`, `casscf_pair_hessian_metric_weight.npy`, `casscf_pair_hessian_densities.npy`, `casscf_pair_zeta_skeleton.npy`, `casscf_pair_zeta_mixed.npy`, `casscf_pair_root_rhs_orbital.npy`, `casscf_pair_root_rhs_ci.npy`, `casscf_pair_root_rhs_theta.npy`, and with `[casscf] dynamic_weights_beta` `casscf_pair_z_g_x.npy` | when the CASSCF Hessian's first step writes (`[df_hessian] write = true` under `[casscf]`), at the step's end | E_xy's seven device pieces, `7 × 3 n_atom × 3 n_atom` in C order; W_PQ, `n_aux × n_aux`, D then W, `n_ao × n_ao × 2`, F^\[x\], `n_mo × n_mo × 3 n_atom` (of one root `3 n_atom + 3`, the field's three columns last), the orbital, CI (and a state average's Θ, and its root's one-hot) right-hand sides and H̃^x, a coordinate (or a field component) a column, of one root the field's connection, `3 n_atom × 3` in C order, with dynamic weights every root's one-hot stacks, a root the last axis, where the step held them all, E_s^(x) + V_nn^x and z·G_s^x, `nroots × 3 n_atom` each, in Fortran order; beside a QD `[nevpt2]` ζ's shares, ∂²T/∂R∂R `3 n_atom × 3 n_atom` in C order and ∂²T/∂R∂λ a coordinate a column, Fortran; under `CouplingPairs` each pair's E_xy pieces, W_PQ, D then W, ζ's shares and root right-hand sides at its ρ a row, C order; a loaded step's the bytes it read |
//! | `casscf_hessian_response.json`, `casscf_response_hessian.npy`, `casscf_lambda_orbital.npy`, `casscf_lambda_ci.npy`; of one root and of a state average's root at fixed weights `casscf_response_field.npy`; at a state average `casscf_lambda_theta.npy`, `casscf_response_terms.npy`, at fixed weights `casscf_response_field_terms.npy`; with dynamic weights `casscf_g_lambda.npy`, and under the `CouplingPairs` request `casscf_pairs_h_lambda.npy` | when the CASSCF Hessian's CP columns write (`[casscf_hessian_response] write = true`, off by default), at the step's end | `rho` (the probe column's Rayleigh quotient), `products` and `residuals` (each column's products of H̃ and unreduced residual); the response, `3 n_atom × 3 n_atom` float64 in C order; λ_o, the packed pairs × `3 n_atom`, and λ_c, `dim × nroots × 3 n_atom`, in Fortran order, where the field runs three field columns past them, and its field block, `3 n_atom × 3` in C order; at a state average Θ, the rotating pairs × those columns in Fortran order, and the four response terms, `4 × 3 n_atom × 3 n_atom` in C order, at fixed weights the field block's five, `5 × 3 n_atom × 3` in C order, with dynamic weights six (`dynamic_first` and `dynamic_second` past them); with dynamic weights each root's g_s·λ^x, `nroots × 3 n_atom` in Fortran order, and under `CouplingPairs` each coupling pair's z·H_r·λ^x and then the state's, `nroots × n_x × (pairs + 1)`; a loaded step's the bytes it read |
//! | `casscf_cubic_response_e2.npy`, `casscf_cubic_response_e1.npy`, `casscf_cubic_response_e0.npy`, and at a state average `casscf_cubic_response.json` | when the CASSCF cubic's response groups write (`[casscf_cubic_response] write = true`), at the step's end | the groups k = 2, 1 and 0, each `(3 n_atom)³` float64 in C order as held; `z_norm` (‖z‖), z^x's `products` and `residuals`, one a coordinate, and beside an eliminated pair the block's `phi` and `chi`, else null, which a load reads |
//! | `hessian.npy`, `hessian.json` | under `[casscf]` with `[hessian]` (`[hessian]`, by default), at the step's end | the CASSCF Hessian of one root, as the DF-RHF Hessian's two files: `hessian.json` with `energy` (the root's), `gradient_norm` (the CASSCF's ‖g‖), `root`, `weights`, of a state average `z` and with dynamic weights `dynamic_weights_beta` and `mix` (v), which a load reads, another β refused, and `cp` (`products`, all of them, `residual`, the largest unreduced, `rho`, the probe's) in place of `cphf`, `dipole_derivative`, which a load reads, and `intensities`, and no gradient; `terms` under `[hessian] terms` (`explicit`, `connection`, `response`; of a state average's root `exy`, `lxlambda_lambda`, `root_hessian`, `third`, `rotation`, and with dynamic weights `dynamic_first` and `dynamic_second`) |
//! | `nevpt2_hessian_response.json`, `nevpt2_hessian_parts.npy`, `nevpt2_hessian_skeleton.npy`, under the `CouplingPairs` request `nevpt2_hessian_skeleton_pairs.npy`, under `Nevpt2HessianRequest::coupling_pairs` `nevpt2_hessian_pair_z_terms.npy`, `nevpt2_hessian_pair_e_rho.npy`, `nevpt2_hessian_pair_product.npy` and `nevpt2_hessian_couplings.npy`, there with `[casscf] dynamic_weights_beta` `nevpt2_hessian_pair_dynamic.npy` and `nevpt2_hessian_pair_p_dot.npy`, and `hessian.npy`, `hessian.json` | under `[nevpt2]` with `[hessian]`: the first three when their steps write (`[nevpt2_hessian_response] write`, `[nevpt2_hessian_skeleton] write`), the last two by default (`[hessian]`), each at the step's end | the one-root SC-NEVPT2 Hessian's parts but the skeleton, `13 × 3 n_atom × 3 n_atom` in C order, and their report; the skeleton, `3 n_atom × 3 n_atom`, and each pair's a row, as each pair's Z terms, E_ρ and ζ parts, and product and rotation rows, and each pair's h^AB_PQ, at dynamic weights each pair's two corrections and ṗ; the Hessian and `hessian.json` with `contraction`, the energies, the multipliers' reports, `frequencies` and, under `[hessian] terms`, `terms` (`docs/step_files.md`, "Files") |
//! | `nevpt2_eigenvector_response.json`, `nevpt2_eigenvector_response.npy`, `nevpt2_couplings.npy`; under the `coupling_pairs` request `nevpt2_pair_z.npy`, `nevpt2_pair_z_ci.npy`, `nevpt2_pair_z_core.npy`, `nevpt2_pair_zeta.npy`, `nevpt2_pair_theta.npy`, `nevpt2_pair_h_bar.npy`, `nevpt2_pair_lambda.npy`, `nevpt2_pair_x.npy`, `nevpt2_pair_densities.npy`, `nevpt2_pair_three_center.npy`, `nevpt2_pair_w_pq.npy`, and with `[casscf] dynamic_weights_beta` `nevpt2_pair_weights.npy` and, under `every_pair` too, `nevpt2_state_weights.npy` | under `[nevpt2] quasi_degenerate` with `[hessian]`, when `[nevpt2_eigenvector_response] write = true` (off by default), at the step's end | `state`, `contraction`, H_eff's `eigenvalues` and `eigenvectors`, `dr`, each pair's `residuals`, `sum_rule`, `qd_gap` and `largest`, which a load reads, another state or contraction refused; term (ii), `3 n_atom × 3 n_atom`, and every pair's h_PQ, `n (n − 1) / 2 × n_atom × 3`, float64 in C order; each pair's kept quantity a row, and at dynamic weights each pair's and state's v, a then p, `3 × n`, the record's `coupling_pairs` saying so, a load at the other request refused; a loaded step's the bytes it read |
//! | `casscf_csf_matrix.npy` | beside them under `[casscf]` with `[nac]` | the coupling's CSF matrix Dᵀ − D at `trans_rdm1(I, J)`, `n_ao × n_ao` float64 in Fortran order; a loaded step's the bytes it read |
//! | `nac.npy` | with `[nac]` under `[casscf]` (by default), at the step's end | the coupling d_IJ = ⟨I\|∂J/∂R⟩ by `[nac] mult_ediff` and `use_etfs`, `n_atom × 3` float64 in bohr⁻¹ (hartree/bohr under `mult_ediff`), the xyz file's atom order, in C order; a loaded step's the bytes it read |
//! | `nac.json` | beside `nac.npy`, at the step's end | `states`, `energies` (E_I, E_J), `gap`, `mult_ediff`, `use_etfs`, `numerator` (h_IJ) and `csf` (d^CSF), each `n_atom` rows of 3, `response_residual` and `response_products` (the Z-vector's), `weights` (the converged ones) and with dynamic weights `dynamic_weights_beta` and `mix` (u), which a load reads; another pair, other options or another β refused. Beside `[nevpt2] quasi_degenerate` `Nac<Nevpt2>`'s: the QD coupling d_PQ in `nac.npy`, and `states`, `contraction`, `mult_ediff`, `use_etfs`, `pieces`, H_eff's `eigenvalues` and `eigenvectors`, `ediff`, `heff_gap`, `root_gap`, `max_zeta`, the three solves' `residuals` and `products`, with `pieces` `numerator` (h_PQ), `cas`, `pt2` and `csf`, which a load reads; another pair, contraction, options or count of roots refused. Beside `[caspt2]` `Nac<Caspt2>`'s: the same of d_PQ, `multistate`, `shift` and `imaginary_shift` for `contraction`, `rotation` (U) beside `eigenvectors`, four `residuals` and `products`, and with `pieces` `xms` too |
//! | `mp2_df_gradient.json` | when the DF-MP2 gradient's pass writes, at the step's end | `aux_batch_width`, pass two's widest aux batch in rows, which a load reads |
//! | `mp2_amplitudes_hessian.npy`, `mp2_first_order_occupied.npy`, `mp2_first_order_virtual.npy`, `mp2_first_order_y.npy`, `mp2_rotated_gamma.npy` | when the DF-MP2 Hessian's amplitudes' loop writes (`[mp2_hessian_amplitudes] write = true`), at the step's end | the amplitudes' part, `3 n_atom × 3 n_atom` float64 in C order; P^(x)_ij, P^(x)_ab, the first-order Y and the rotated stack, each `… × (3 n_atom + 3)` with the field's three columns last, float64 in Fortran order as held; a loaded step's the bytes it read |
//! | `mp2_response_hessian.npy`, `mp2_response_field.npy` | when the DF-MP2 Hessian's response part writes (`[mp2_hessian_response] write = true`), at the step's end | its eight terms, `8 × 3 n_atom × 3 n_atom` float64 in C order, their sum the part; and the same at a field component the second perturbation, `8 × (3 n_atom + 3) × 3`, the first a nuclear coordinate (the dipole derivative's) then a field component (the polarizability's) |
//! | `hessian.npy`, `hessian.json` | under `[mp2]` with `[hessian]` (by default), at the step's end | the DF-MP2 Hessian, `Hessian<Mp2>`'s, as the DF-RHF Hessian's two files: `hessian.json` with `z_vector` (`sweeps`, `residual`) beside `cphf`, `intensities`, `dipole_derivative` and `polarizability` (three rows of three, bohr³), and under `[hessian] terms` `terms`: `explicit`, `amplitudes` and `response`; a load reads `asymmetry`, `sum_rule` and `gradient_max_abs` |
//! | `multipoles.json` | with `[multipoles]` (by default), at the step's end | `origin` and `max_order`, and the run's method's record, `scf` the SCF's density's: per order through `max_order` (`dipole`, `quadrupole`, `octupole`) its `components` and their `electronic`, `nuclear` and `total` parts, atomic units, raw Cartesian, and `traceless_quadrupole`, a report's; under `[mp2]` `mp2` alone, the MP2 relaxed density's record in the same form; a load reads the parts, its origin and order the config's |
//! | `moment_matrices.npy` | with `[multipoles] moment_matrices`, at the step's end | the moment matrices behind `multipoles.json`'s electronic parts, `components × n_ao × n_ao` in C order, each order's components in turn through `max_order`, a report's: a load builds them again |
//!
//! A host copy a step writes from exists only for a step that writes it
//! ([`host_copy`]); a load that does not write reads into the buffer the
//! build fills.
//!
//! [`Run::table`]: crate::Run::table
//! [`Config::output`]: crate::Config::output
//! [`run`]: crate::run
//! [`StepTime`]: fb_core_gpu::flow::StepTime
//! [`ScopeTime`]: fb_core_gpu::flow::ScopeTime
//! [`host_copy`]: crate::steps::host_copy
//! [`Entry`]: crate::registry::Entry
//! [`Run::loaded`]: crate::Run::loaded
//! [`ScfOutput::fock`]: crate::ScfOutput::fock

use std::path::Path;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::{Bus, ScopeTime};
use serde_json::{Value, json};

use crate::Run;

impl Run {
    /// Make [`Config::output`](crate::Config::output), when set, with its
    /// parents, and write the record's first part into it: `budget.txt`,
    /// `config.toml` and the xyz file's copy. [`run`](crate::run) calls it
    /// once budget mode is done, before execute mode; setup refused an
    /// `output` that existed, and one made since is refused here.
    ///
    /// # Errors
    /// `Io`, naming the directory or the file that cannot be made.
    pub(crate) fn open_output(&self) -> Status {
        let config = &self.plan.bus().shared().config;
        let Some(dir) = &config.output else {
            return Ok(());
        };
        let made = dir
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::create_dir(dir));
        made.map_err(|e| {
            Error::io(format!(
                "cannot make the output directory '{}': {e}",
                dir.display()
            ))
        })?;
        write_text(&dir.join("budget.txt"), &self.table)?;
        write_text(&dir.join("config.toml"), &config.text)?;
        let xyz = &config.molecule.xyz;
        let copy = dir.join(xyz.file_name().unwrap_or("molecule.xyz".as_ref()));
        std::fs::copy(xyz, &copy).map_err(|e| {
            Error::io(format!(
                "cannot copy '{}' to '{}': {e}",
                xyz.display(),
                copy.display()
            ))
        })?;
        Ok(())
    }

    /// Write the rest of the run's record into
    /// [`Config::output`](crate::Config::output): `timing.json`, and
    /// `budget.txt` again, its unbudgeted row the execute's; each step
    /// wrote its own files at its end. A dry budget, which made no
    /// output directory, and a config with `output` unset write nothing:
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    /// use fb_steps::{Config, run};
    ///
    /// let data = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[overlap]\n";
    /// let mut config = Config::parse(text, data).unwrap();
    /// let dir = std::env::temp_dir().join(format!("fb-steps-write-doc-{}", std::process::id()));
    /// config.output = Some(dir.clone());
    /// let run = run(config, Backing::Dry).unwrap();
    /// run.write().unwrap();
    /// assert!(!dir.exists());
    /// ```
    ///
    /// # Errors
    /// `Io`, naming the file that cannot be written; the runtime's, for a
    /// card whose name it cannot give.
    pub fn write(&self) -> Status {
        let Some(dir) = &self.plan.bus().shared().config.output else {
            return Ok(());
        };
        if self.steps.is_empty() {
            return Ok(());
        }
        write_text(&dir.join("budget.txt"), &self.table)?;
        write_json(&dir.join("timing.json"), &self.timing()?)
    }

    /// `timing.json`'s object, its `cards` empty for a run on the host's
    /// heap, which took none.
    fn timing(&self) -> Result<Value> {
        let bus = self.plan.bus();
        let taken: &[_] = if bus.ledger().backing().reads_cards() {
            &bus.shared().config.resources.devices
        } else {
            &[]
        };
        let cards = taken
            .iter()
            .map(|&d| fb_core_gpu::device::name(d))
            .collect::<Result<Vec<String>>>()?;
        let ns = |d: std::time::Duration| d.as_nanos();
        let steps: Vec<Value> = self
            .steps
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "loaded": self.loaded(s.name),
                    "run": ns(s.run),
                    "write": ns(s.write),
                    "sync": ns(s.sync),
                    "began": ns(s.began),
                    "ended": ns(s.ended),
                    "locks": s.locks.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>(),
                    "held": ns(s.held),
                    "released": ns(s.released),
                    "scopes": scopes(&s.scopes, None),
                })
            })
            .collect();
        Ok(json!({
            "cards": cards,
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "setup": ns(self.setup),
            "budget": ns(self.budget),
            "execute": ns(self.execute),
            "steps": steps,
        }))
    }
}

/// The rows of `rows` under `parent`, each with its own beneath it:
/// `timing.json`'s `scopes`.
fn scopes(rows: &[ScopeTime], parent: Option<usize>) -> Vec<Value> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| r.parent == parent)
        .map(|(i, r)| {
            let mut row = json!({
                "name": r.name,
                "level": r.level.as_str().to_ascii_lowercase(),
                "count": r.count,
                "total": r.total.as_nanos(),
                "syncs": r.syncs,
                "blocked": r.blocked.as_nanos(),
                "scopes": scopes(rows, Some(i)),
            });
            if let Some(gpu) = r.gpu {
                row["gpu"] = json!(gpu);
            }
            row
        })
        .collect()
}

/// `value`, pretty-printed, to `path`; serde_json writes each double in its
/// shortest round-trip form. Written under a temporary name beside
/// `path`, `<name>.tmp`, then renamed over it, so `path` never names a
/// half-written file, with no fsync, as [`fb_io::npy::write_npy`] writes
/// (`docs/step_files.md`, "Writing").
///
/// # Errors
/// `Io`, naming the file that cannot be written; `path` is left as it was.
pub(crate) fn write_json(path: &Path, value: &Value) -> Status {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = Path::new(&temporary);
    write_text(temporary, &format!("{value:#}\n"))?;
    std::fs::rename(temporary, path)
        .map_err(|e| Error::io(format!("cannot write '{}': {e}", path.display())))
}

/// `text` to `path`, a failure an `Io` error naming it.
fn write_text(path: &Path, text: &str) -> Status {
    std::fs::write(path, text)
        .map_err(|e| Error::io(format!("cannot write '{}': {e}", path.display())))
}

#[cfg(test)]
#[expect(clippy::let_underscore_must_use, reason = "a test module")]
mod tests {
    use serde_json::json;

    use super::write_json;

    /// Every `.npy` or `.json` file a step names in `src/steps/` is in
    /// this module's table: each string literal `"<name>.npy"` or
    /// `"<name>.json"` there appears in a row as `` `<name>` ``.
    #[test]
    fn the_table_lists_every_steps_files() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let table: String = std::fs::read_to_string(src.join("write.rs"))
            .unwrap()
            .lines()
            .filter(|l| l.starts_with("//! | "))
            .collect();
        let mut missing = Vec::new();
        let mut dirs = Vec::from([src.join("steps")]);
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                for name in text.split('"').skip(1).step_by(2) {
                    let file = name.strip_suffix(".npy").or(name.strip_suffix(".json"));
                    let named = file.is_some_and(|f| {
                        !f.is_empty()
                            && f.bytes()
                                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                    });
                    if named && !table.contains(&format!("`{name}`")) {
                        missing.push(format!("{name} ({})", path.display()));
                    }
                }
            }
        }
        assert!(missing.is_empty(), "write.rs's table lacks {missing:?}");
    }

    /// `write_json` writes under `<name>.tmp`, then renames: with that
    /// name taken by a directory, the write fails and the file keeps its
    /// bytes; with it free, the file is the value and no temporary is left.
    #[test]
    fn a_json_write_goes_through_a_temporary_name_then_renames() {
        let dir = std::env::temp_dir().join(format!("fb-steps-write-json-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("record.json");
        std::fs::write(&path, "kept\n").unwrap();
        std::fs::create_dir(dir.join("record.json.tmp")).unwrap();
        assert!(write_json(&path, &json!({ "a": 1 })).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept\n");
        std::fs::remove_dir(dir.join("record.json.tmp")).unwrap();
        write_json(&path, &json!({ "a": 0.1 })).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "{\n  \"a\": 0.1\n}\n"
        );
        assert!(!dir.join("record.json.tmp").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
