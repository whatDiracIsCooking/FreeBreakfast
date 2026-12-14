//! `steps`: the step layer's MainBus and every step's `mem_budget` and
//! body, in one crate so the bus names every `Output` with no cycle
//! (`docs/programming_model.md`, "The MainBus and its steps"). Method code
//! stays in the per-module crates the steps call: the density-fitted ERI's
//! is `fb-integrals`, whose [`EriManager`] is `eri`'s `Output`.
//!
//! - [`Config`]: the config file, a table per step ([`StepTable`] for a
//!   step with no options of its own) and per step family.
//! - [`MainBus`]: setup ([`MainBus::setup`]), the unbudgeted host phase:
//!   the geometry and the bases read and placed, every length counted into
//!   [`Dims`] by a walk that builds no array ([`for_each_pair`]), each
//!   GPU's `GpuResources` made, the caps read and clamped. Then the slots.
//! - [`plan`]: the DAG a config asks for; [`run`]: setup, budget mode and
//!   execute mode over the run's one executor, and [`Run::replay`], execute
//!   mode again in the same buffers.
//! - A step's files: each step names them and writes them at its own
//!   end under its table's `write`, or loads them from [`Config::input`]
//!   under `load = true`, its `load` its body (`docs/step_files.md`; the
//!   files, `write.rs`'s table).
//! - [`Run::write`]: the run's record in [`Config::output`], `budget.txt`
//!   and the config's and the xyz file's copies before execute mode, and
//!   `timing.json` after it, each step marked `loaded` or not
//!   ([`Run::loaded`]); no step's files.
//! - The `free-breakfast` binary (`src/main.rs`): `free-breakfast
//!   <config.toml>`, a config through [`run`] and [`Run::write`].
//!
//! ```text
//! overlap ──> orthogonalizer ─┐
//! core_hamiltonian ───────────┤
//! metric ──> eri ─────────────┼──> scf    (eri with [eri], scf with [scf])
//! guess ──────────────────────┘
//! ```
//!
//! `scf` reads `overlap` too, `localization` (with `[scf.localization]`)
//! reads `overlap` and `scf`, and `stability` (with `[scf.stability]`) reads
//! `eri` and `scf`. With `[gradient]`, `densities` reads `scf`,
//! `one_electron_gradient` reads `densities`, `df_gradient` reads `eri`, `scf` and, where it is
//! planned, `mo_store`, which reads `eri` and `scf`, and `gradient` reads `scf`,
//! `one_electron_gradient` and `df_gradient`. With `[hessian]`, `hessian_shell` reads nothing,
//! `one_electron_hessian` reads `scf` and `hessian_shell`, `one_electron_cubic` reads `scf`, `hessian_shell` and `hessian_response`, `cubic_response` reads `eri`, `scf`, `metric`, `hessian_shell` and `hessian_response`, `df_cubic` reads `eri`, `scf`, `df_gradient`, `hessian_shell` and `hessian_response`, `df_hessian` reads `eri`, `scf`, `df_gradient`, `hessian_shell` and `overlap` (S, for `[df_hessian] cross_pair_threshold`'s localization),
//! `hessian_response` reads `eri`,
//! `scf`, `hessian_shell` and `mo_store`, which its options plan
//! (`[scf.response] mo_store_product`, the default, or
//! `explicit_orbital_hessian`), `response_hessian` reads `scf` and
//! `hessian_response`, and `hessian` reads the four, `gradient` and
//! `df_gradient`. With `[cubic]`, `cubic` reads `hessian`, `one_electron_cubic`, `df_cubic`
//! and `cubic_response`. With `[mp2]`, `mp2_pairs` reads
//! `eri` and `scf`, and `mp2` reads `scf`, `mp2_pairs` and, where it is
//! planned, `mp2_density`, whose walk's energy it takes.
//! The DF-MP2 gradient's `mp2_density` reads `scf` and `mp2_pairs`, and
//! `mp2_lagrangian` reads `eri`, `scf` and `mp2_density`, and
//! `mp2_response` reads `eri`, `scf`, `mp2_density` and `mp2_lagrangian`,
//! `mp2_df_gradient` reads `eri`, `scf`, `mp2_density` and `mp2_response`,
//! MP2's `densities` reads `scf` and `mp2_response`, MP2's
//! `one_electron_gradient` reads it, and `mp2_gradient` reads `scf`,
//! `mp2_response`, `one_electron_gradient` and `mp2_df_gradient`;
//! `multipoles` (with `[multipoles]`) reads `scf`, and under `[mp2]`
//! `scf` and `mp2_response` ([`Mp2MultipolesStep`], the same step as
//! another type); `[mp2]` with `[gradient]` plans the seven after
//! `mp2_pairs` and `mp2`, the property steps over MP2 (`docs/derivatives.md`,
//! "The property steps"), and not the DF-RHF gradient's `df_gradient` or
//! `gradient` (`docs/mp2_gradient.md`,
//! "Steps").
//! The DF-MP2 Hessian's `mp2_df_hessian` reads `eri`, `scf`,
//! `mp2_response` and `mp2_df_gradient`; `mp2_hessian_amplitudes` reads
//! `eri`, `metric`, `scf`, `hessian_shell`, `hessian_response`,
//! `mp2_pairs` and `mp2_density`; `mp2_hessian_response` reads `eri`,
//! `scf`, `overlap`, `hessian_shell`, `hessian_response`, `mp2_density`,
//! `mp2_response` and `mp2_hessian_amplitudes`; and `mp2_hessian` reads
//! `hessian_response`, `mp2_response`, `mp2_gradient` and the three.
//! `[mp2]` with `[hessian]` plans the gradient's chain,
//! `hessian_shell`, `hessian_response` with the `mo_store` its options ask
//! for, and the four, and not
//! the DF-RHF Hessian's other steps (`docs/mp2_hessian.md`, "Steps").
//! With `[ccsd]`, the run's method, `ccsd` reads `scf` and `mo_store`,
//! which it plans (`docs/ccsd.md`, "Steps"); `[ccsd]` with `[gradient]`
//! plans the gradient's chain after it: `ccsd_lambda`, which reads `scf`,
//! `core_hamiltonian`, `mo_store` and `ccsd`; `ccsd_density`, which reads
//! the four and `ccsd_lambda`; `ccsd_response`, which reads `eri`, `scf`,
//! `mo_store` and `ccsd_density`; `ccsd_df_gradient`, which reads `eri`,
//! `scf`, `mo_store` and `ccsd_response`; CCSD's `densities`, which reads
//! `ccsd_response`, and its `one_electron_gradient`, which reads it; and
//! `ccsd_gradient`, which reads `scf`, `ccsd_lambda`, `ccsd_response`,
//! `one_electron_gradient` and `ccsd_df_gradient`, and not `df_gradient`
//! (`docs/ccsd_gradient.md`, "Steps"). With `[eom]`, the run's method, above `[ccsd]`, `eom` reads
//! `scf`, `mo_store` and `ccsd`, which it plans, `[ccsd]` written or not,
//! and implements no property (`docs/eom_ccsd.md`, "Steps").
//! With `[casci]`, the run's method, `casci` reads `eri`, `core_hamiltonian`
//! and `scf`, and implements no property (`docs/casscf.md`); `casscf`
//! with `[casscf]` reads the same and implements the gradient and the
//! coupling:
//! `[casscf]` with `[gradient]` plans `casscf_df_gradient`, which reads
//! `eri`, `core_hamiltonian` and `casscf`, and `casscf_gradient`, which
//! reads `casscf` and `casscf_df_gradient`, and not the DF-RHF gradient's
//! steps (`docs/casscf_gradient.md`, "Steps"); beside a `[casscf]` of more
//! than one root, `casscf_response` before them, which reads what
//! `casscf_df_gradient` does and is an optional read of both. `[casscf]`
//! with `[nac]` plans `casscf_response`, `casscf_df_gradient` and
//! `casscf_nac`, which reads `casscf`, `casscf_response` and
//! `casscf_df_gradient`: the two shared steps build the coupling's
//! numerator by the plan. `casscf_df_hessian`, which reads `eri`,
//! `metric`, `core_hamiltonian`, `casscf` and `hessian_shell`, is the
//! CASSCF Hessian's first step (`docs/casscf_hessian.md`, "Steps");
//! `casscf_hessian_response` reads `eri`, `core_hamiltonian`, `casscf`
//! and `casscf_df_hessian`, and `casscf_hessian` reads `casscf`,
//! `casscf_df_hessian` and `casscf_hessian_response`, and of a state
//! average `casscf_response`, an optional read of the three. `[casscf]`
//! with `[hessian]` plans the three after `casscf` and `hessian_shell`,
//! beside a `[casscf]` of more than one root `casscf_response` before
//! them, which `casscf_df_hessian` requests, and not the DF-RHF Hessian's
//! steps.
//! With `[gradient]` beside `[nevpt2]`, `nevpt2_response`, which reads
//! `eri`, `core_hamiltonian` and `casscf`, is planned in the `nevpt2`
//! energy step's place (`docs/nevpt2_gradient.md`, "Steps").
//! With `[nevpt2]` over a `[casscf]`, the run's method is NEVPT2: `nevpt2`
//! reads `eri`, `core_hamiltonian` and `casscf`, and implements no
//! property (`docs/nevpt2.md`).
//!
//! | Step | Runs on | Locks | `Output` | Scratch |
//! |---|---|---|---|---|
//! | [`OverlapStep`] | host, then gpu0 | none | S on gpu0 | the pinned staging |
//! | [`CoreHamiltonianStep`] | host, then gpu0 | none | H = T + V on gpu0 | the pinned staging |
//! | [`MetricStep`] | host, then every GPU | none | (P\|Q) on every GPU; nothing with `[eri] mode = "conventional"` | the pinned staging, uploaded to every GPU under one `Pending` |
//! | [`GuessStep`] | host, then gpu0 | none | the SAD density, or with `[guess] load` the input's `guess.npy`, on gpu0 | the pinned staging |
//! | [`OrthogonalizerStep`] | gpu0 | gpu0 | X = S^(-1/2) on gpu0 | the eigenvectors, a scaled copy, syevd's work and flag |
//! | [`EriStep`] | every GPU, two ring streams each | the [`EriManager`]'s, every GPU's | [`Eri`]: the [`EriManager`], L on every GPU, B on the host heap, each GPU's ERI buffer and staging; or the [`ConventionalManager`], its slabs on the host heap, each GPU's resident rows, ERI buffer and staging | the shell and pair tables, the aux records, each class's records, the Cholesky tile and flag; the conventional build's ring |
//! | [`ScfStep`] | every GPU, its loop on gpu0 | the [`EriManager`]'s, every GPU's | C, the orbital energies, D and the energy, on gpu0 and the host | on gpu0: J, K, F, the DIIS ring, syevd's work; the turn's pinned reads |
//! | [`LocalizationStep`] | gpu0 | gpu0 | `C_local` on the host, `L` before and after, the sweeps; under `livvo = true` the LIVVOs' same, each canonical virtual's `t_val` and each LIVVO's populations by atom and l ([`Livvo`]) | on gpu0: under `"ibo"` or `livvo` the IAOs' first; each occupied block's `S C`, population tensor and U with their pongs, angles, tables, G and `C U`, their pinned ends; under `livvo` last the LIVVOs': P and its eigenvectors, the VVOs, `S V`, Y, `diag(ε) Y`, G and W, `[V'; V'_IAO]` (`(n_ao + m) × v`, `m` MINAO's count), `V'_IAO`, the eigensolves' work and flags, and the sweeps' block over `n_ao + m` rows; the flags', Y's and the sorted `[L; L_IAO]`'s pinned ends |
//! | [`StabilityStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | each `[scf.stability] kind`'s (singlet, triplet) lowest eigenvalues of the RHF orbital Hessian, their residuals and the Davidson's record, on the host | on gpu0: the gaps and the preconditioner, the product's left factors, `G C_o` blocks and sums at the pass's width, the Ritz vectors and the Davidson's subspace; their pinned ends |
//! | [`Densities`] | host, then gpu0 | none | the method's D and W, `n_ao²` each, on the host and on gpu0 | their staging, pinned |
//! | [`OneElectronGradient`] | host | none | `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear repulsion's derivative on the host, `n_atom × 3` each, at `densities`' D and W | none |
//! | [`DfGradientStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the pass's three-center term and the metric's weight W on the host, Coulomb's and exchange's apart under `[gradient] terms`; the fitted occupied pairs' store, `n_aux × n_occ²` | on every GPU, [`EriManager::gradient_scratch`]'s: the records, `Wᴷ`, d and the accumulators, each with its host end |
//! | [`GradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its six terms | none |
//! | [`OneElectronHessianStep`] | host | none | `Σ D d²T`, `Σ D d²V`, `−Σ W d²S` and the nuclear repulsion's second derivative on the host, `3 n_atom × 3 n_atom` each | W, `n_ao²`, pinned |
//! | [`HessianShellStep`] | host | none | the one-electron second and first derivatives uncontracted, each shell pair's blocks of S's, T's and V's (V's at its kept pairs), M¹'s by aux shell pair, and their layout, on the host heap | none |
//! | [`DfHessianStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the explicit pass's three-center term, Coulomb's and exchange's apart under `[hessian] terms`, and the two cross terms, `3 n_atom × 3 n_atom` each, on the host | on every GPU, [`EriManager::hessian_scratch`]'s: the records, the Coulomb pair's fitted vector, the accumulators and the Gram blocks, each with its host end; on gpu0 M¹, `3 n_aux²`, its host end and d's |
//! | [`HessianResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the CPHF's U, B, `B̃` and residuals, and the MO stacks over every coordinate, on the host | on gpu0: [`EriManager::gradient_scratch`]'s, then M¹, a batch of atoms' AO stacks, MO blocks, B and U and the CPHF's vectors; their pinned staging |
//! | [`ResponseHessianStep`] | gpu0 | gpu0 | the Hessian's response part `H_resp`, `3 n_atom × 3 n_atom`, on the host | on gpu0, [`fb_scf::hessian_response::ProductSpans`]': E, a batch of atoms' U and `B̃`, the packed occupied blocks and the three products; pinned, their staging and H_resp's host end |
//! | [`HessianStep`] | gpu0 | gpu0 | the Hessian, `3 n_atom × 3 n_atom`, symmetrized, and under `[hessian] terms` its five terms; its asymmetry and sum rule, the CPHF's record, the gradient's largest component and the frequencies, on the host | on gpu0, the harmonic analysis's: the mass-weighted Hessian, the rigid motions' basis and products, the eigenvalues and syevd's work and flag; their pinned ends |
//! | [`CubicStep`] | gpu0 | gpu0 | the cubic force constants, `(3 n_atom)³`, symmetrized, and under `[cubic] terms` its four groups; its asymmetry and sum rule, the Hessian's frequencies and modes, and the constants in the normal modes, on the host | on gpu0, the harmonic analysis's, then the transform's: the tensor, L, two half-transformed stacks and Φ, `4 (3 n_atom)³ + (3 n_atom)²`; their pinned ends and V's |
//! | [`Mp2PairsStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | B_ia, B in the (active occupied, virtual) block, `n_aux × n_vir × n_occ`, on the host heap | none of its own: the transform's batches are tenants of the ERI buffer, made at [`EriManager::transform_least`] |
//! | [`Mp2Step`] | gpu0, one ring stream | gpu0 | the DF-MP2 pair energies, `n_occ × n_occ × 2`, E_os, E_ss and the total energy, on the host | on gpu0, within `[mp2] mem_per_gpu`: B_ia whole or two blocks of it, one block pair's `(ia\|jb)`, the active orbital energies and the pair energies; pinned, one block of B_ia and the energies' host ends |
//! | [`Mp2DensityStep`] | every GPU, one ring stream each | every GPU's | Γ_ia, laid out as B_ia, on the host heap, and the unrelaxed density's P_ij and P_ab; the pair energies and their sums, which [`Mp2Step`] takes | on every GPU, within `[mp2] mem_per_gpu`: the density phase's ([`fb_mp2::DensityPhase`]), the active orbital energies and the pair energies; pinned, its staging and landing and the energies' and the pair energies' host ends |
//! | [`Mp2LagrangianStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | ℓ, the Z-vector's right-hand side, `n_vir × n_occ`; P⁰'s occupied block, P⁰_AO and `G(P⁰_AO)`; Y^oo, Y^ov and Y^vv, on the host | on gpu0: P⁰ in the MO basis, `C P⁰`, P⁰_AO, G and its virtual-occupied block, `4 n_ao² + n_vir n_occ`; pinned, their host ends; the two passes' batches are tenants of the ERI buffer, made at [`EriManager::lambda_least`] |
//! | [`Mp2ResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | z, the Z-vector's solution, `n_vir × n_occ`; the relaxed density in the MO basis and P_AO; W, the energy-weighted density; the true residual and the sweeps, on the host | on gpu0: the CPHF's system at one column, then ℓ, z, P_AO, `G(P⁰_AO)`, X, `C X`, W and three occupied blocks, `5 n_ao² + 2 n_vir n_occ + 2 n_ao n_occ + n_occ²`; pinned, the host ends of what goes up and comes down |
//! | [`Mp2DfGradientStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the three-center term and W_PQ, Coulomb's and exchange's apart under `[gradient] terms`, and the fitted store, `n_aux × n_occ × n_mo`, on the host | on every GPU, [`EriManager::three_center_scratch`]'s past [`EriManager::fit_scratch`]'s; on gpu0 beside them D̄, `C D̄` and D_rel, and their pinned ends; the transforms', the fit's and pass two's batches are tenants of the ERI buffer |
//! | [`MoStoreStep`] | every GPU, over the [`EriManager`]; planned where `ccsd` reads it or `hessian_response` requests it | the [`EriManager`]'s, every GPU's | the MO store's blocks `(ij\|Q)`, `(ai\|Q)` and `(ab\|Q)` on the host heap, for `[scf.response] mo_store_product` or `explicit_orbital_hessian` | none of its own: the transforms' batches are tenants of the ERI buffer, made at [`EriManager::mo_store_least`] |
//! | [`Mp2GradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its six terms | D_rel, `n_ao²`, pinned |
//! | [`Mp2DfHessianStep`] | every GPU, over the [`EriManager`], then the host pool | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's explicit part and its eight terms, `3 n_atom × 3 n_atom` each, on the host | [`EriManager::hessian_scratch`]'s on every GPU; on gpu0 D̄, `C D̄`, D_rel, D′ and M¹, `4 n_ao² + 3 n_aux²`, and pinned their host ends and d′ |
//! | [`Mp2HessianAmplitudesStep`] | every GPU, over the [`EriManager`], the response phase on every GPU | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's amplitudes' part, `3 n_atom × 3 n_atom`, and the first-order stacks P^(x)_ij, P^(x)_ab, Y^(x) and the rotated stack, on the host | pass two's scratch and the response phase's on every GPU; on gpu0 the transform's records, M¹, L, `c_Γ`, Z, U^x, `C U^x`, a batch's first-order `B_ia`, `3 s n_aux n_act n_vir`, which the fit's B, Γ and B̃^x take after it, and the fit's product, `n_aux²`, and pinned their host ends |
//! | [`Mp2HessianResponseStep`] | every GPU, over the [`EriManager`], the products on gpu0 and the host | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's response part and its eight terms, `3 n_atom × 3 n_atom` each, and seven `n_mo² × 3 n_atom` stacks, on the host | the derivative calls' records and the fit's; on gpu0 M¹, `½ C P`, `S C`, the MO-basis D̄, W, P and `G(P)`, U^x and its four products, and a run's `3 s` slabs and their MO images, and pinned their host ends; the fit's on every other GPU |
//! | [`Mp2HessianStep`] | gpu0 | gpu0 | the DF-MP2 Hessian, `3 n_atom × 3 n_atom`, symmetrized, and under `[hessian] terms` its three parts; its asymmetry and sum rule, the CPHF's and the Z-vector's records, the gradient's largest component and the frequencies, on the host | on gpu0, the harmonic analysis's: the mass-weighted Hessian, the rigid motions' basis and products, the eigenvalues and syevd's work and flag; their pinned ends |
//! | [`CcsdStep`] | every GPU, one ring stream each | every GPU's | the DF-CCSD amplitudes `t1` and `t2`, the MP2 and CCSD correlation energies and the total, on the host; the dress phase's slabs, F̃, the ladder's slices and the residual's rows on the heap | on every GPU, within `[ccsd] mem_per_gpu`: `[t2, t1]`, `u`, `(ia\|jb)`, F̃'s blocks and the slabs `B̃_oo`, `B_ov`, `B̃_vo`, the residual's result, and the three phases' one scratch; on gpu0 beside it the update's Ω, the extrapolation and the DIIS ring; pinned, the uploads' and downloads' host ends and the phases' staging |
//! | [`CcsdLambdaStep`] | every GPU, one ring stream each | every GPU's | the DF-CCSD multipliers λ1 and λ2 and the iteration's record, on the host; the dress phase's slabs at the converged `t1`, F̃, `B̃_vv` exchanged, the ladder's slices, the Λ phase's rows, the ladder part of Γ̃3, Λ1's shares and h on the heap | on every GPU, within `[ccsd] mem_per_gpu`: `[t2, t1]`, `u`, `(ia\|jb)`, F̃'s blocks and the slabs `B̃_oo`, `B_ov`, `B̃_vo`, `[λ2, λ1]`, the Λ phase's result, and the five phases' one scratch; on gpu0 beside it the update's Ω, the extrapolation, the DIIS ring, Φ, `H C` and h; pinned, the uploads' and downloads' host ends and the phases' staging and landing |
//! | [`CcsdDensityStep`] | every GPU, one ring stream each | every GPU's | the DF-CCSD gradient's D, Γ3 in aux rows, `F^g`, the right-hand side's three-index part, the frozen-active block x, the electronic energy and the three checks, on the host; the dress phase's slabs at the converged `t1`, the ladder part of Γ̃3, the generalized Fock matrix's shares and h on the heap | on every GPU, within `[ccsd] mem_per_gpu`: `[t2, t1]`, `[λ2, λ1]` and the two phases' one scratch; on gpu0 beside it `H C` and h; pinned, the uploads' host ends, the dress phase's staging and the density phase's staging and landing |
//! | [`CcsdResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | z, D_rel in the MO and AO bases, W in the AO basis and Γ3_rel in aux rows, the true residual and the sweeps, on the host | on gpu0: the CPHF's system at one column, then ℓ, z, x, P⁰, P_AO, `G(D^x)`, X⁰, `C X⁰`, W and three occupied blocks; pinned, the host ends of what goes up and comes down |
//! | [`CcsdDfGradientStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the three-center term and W_PQ, exchange's apart under `[gradient] terms`, on the host; S⁰ (then the fitted store) and its partner, `n_aux × n_mo²` each, on the heap | on every GPU, [`EriManager::three_center_scratch`]'s at no Coulomb pair past [`EriManager::fit_scratch`]'s; the fit's and pass two's batches are tenants of the ERI buffer |
//! | [`CcsdGradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its six terms | none |
//! | [`EomStep`] | every GPU, one ring stream each | every GPU's | ω, R1 and R2 a root, the residual norms and the iterations on the host; the preconditioner's orbital-energy differences and the right sigma's host buffers, its dress phase's slabs at t and along R1, F̃, F̃ˣ and the ladder's slices, on the heap | on every GPU, within `[ccsd] mem_per_gpu`: t2, u, `(ia\|jb)`, R2, the blocks at t and along R1 and the right phase's result, and the three phases' one scratch; on gpu0 beside it Φᴿ, the other GPUs' results, the Davidson's V, AV, G, workspace and shifted preconditioner, the Ritz vectors and σ2's transpose; pinned, the uploads' and downloads' host ends and the phases' staging and landing |
//! | [`CasciStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | each root's energy, ⟨S²⟩, 1-RDM and natural occupations on the host; on gpu0 the strings, the sigma's table and [`EriManager::active_space`]'s scratch | on gpu0: the ordered C, the active-space integrals, ppaa and papa, the CI vectors, γ and its eigensolve, the 1-RDM's and the solver's scratch; pinned, the half-transform's slab and the host ends |
//! | [`CasscfStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the weighted energy, each root's energy and ⟨S²⟩, the weights, ‖g‖, each root's 1-RDM and the canonical orbital energies on the host; on gpu0 the canonical C, the CI vectors, the strings, the two sigmas' tables and [`EriManager::active_space`]'s scratch | on gpu0: a start's orbitals and CI, then [`fb_mcscf::solve::Spans`]' (the CI solver's, the CI response's and TRAH's, the integrals, the Fock matrices, H's store, exp(κ), the canonicalization's); pinned, their host ends and the strings' staging |
//! | [`CasscfResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | on gpu0 z_o and z_c, the strings, the two sigmas' tables and [`EriManager::active_space`]'s scratch; Θ, each solve's residual and products and with dynamic weights v and every root's z_r and g_r on the heap | on gpu0 the active-space integrals, γ and Γ, the Fock matrices and their scratch, the RDMs' scratch, H's store, g_I (with dynamic weights every root's g_r), then [`fb_mcscf::relaxed_hessian::Response`]'s for one column and [`fb_mcscf::zvector::Spans`]' (with dynamic weights [`fb_mcscf::dynamic_response::Spans`]' and every root's z_o and z_c, their Θ and their reads pinned); pinned, the strings' staging, the half-transform's slab, the integrals' host ends, the sigma's staging and H's host |
//! | [`CasscfDfGradientStep`] | every GPU, over the [`EriManager`], its densities on gpu0 | the [`EriManager`]'s, every GPU's | the pass's three-center term, W_PQ, D and W on the host, and the store and its partner, `n_aux × n_occ²` each (`n_aux × n_occ × n_mo` of a state average), on the heap; on gpu0 the strings and [`EriManager::active_space`]'s scratch | [`fb_mcscf::gradient::Spans`]' on every GPU; on gpu0 past them the active-space integrals, γ and Γ, the Fock matrices and their scratch, the RDMs' scratch, D and W; pinned, the strings' staging, the half-transform's slab and the host ends of γ, Γ, D and W |
//! | [`CasscfGradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its five terms; the root's energy and the CASSCF's ‖g‖ | none |
//! | [`CasscfDfHessianStep`] | every GPU, over the [`EriManager`], its densities and the derivative's walk on gpu0 | the [`EriManager`]'s, every GPU's | E_xy's seven device pieces, `3 n_atom × 3 n_atom` each, W_PQ, D and W, and the first-order stacks F^\[x\], the orbital and CI right-hand sides and H̃^x, on the host; the store and its partner, `n_aux × n_occ²` each, on the heap | [`fb_mcscf::hessian_explicit::Spans`]' on every GPU; on gpu0 past them [`fb_mcscf::exy::Spans`]' and [`fb_mcscf::derivative::Spans`]', the active-space integrals, γ and Γ, the Fock matrices and their scratch, the RDMs' scratch, M¹, the strings and a sigma's tables; pinned, the strings' staging, the half-transform's slab, the host ends of γ, Γ and M¹, S^x of every coordinate and a run's h^x |
//! | [`CasscfHessianResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | λ^x, the packed pairs and `dim` a coordinate, the response, `3 n_atom × 3 n_atom`, each column's products and unreduced residual and the probe's ρ, with dynamic weights each root's g_s·λ^x, on the host | on gpu0 the active-space integrals, γ and Γ, the Fock matrices and their scratch, the RDMs' scratch, H's store, then [`fb_mcscf::relaxed_hessian::Response`]'s and [`fb_mcscf::zvector::BlockSpans`]' for a batch of columns (with dynamic weights every root's g_r, z_o and z_c past them, uploaded through pinned), the strings, the two sigmas' tables and [`EriManager::active_space`]'s scratch; pinned, the strings' staging, the half-transform's slab, the integrals' host ends, the sigma's staging and H's host |
//! | [`CasscfHessianStep`] | gpu0 | gpu0 | the Hessian, `3 n_atom × 3 n_atom`, symmetrized, and under `[hessian] terms` its three parts; its asymmetry and sum rule, the root, the weights, the root's energy and ‖g‖, of a state average z's record, the CP columns' record and the frequencies, on the host | on gpu0, the harmonic analysis's: the mass-weighted Hessian, the rigid motions' basis and products, the eigenvalues and syevd's work and flag; their pinned ends |
//! | [`CasscfNacStep`] | host | none | the coupling, its numerator and its CSF term, `n_atom × 3` each; the pair's energies and the Z-vector's residual and products | none |
//! | [`Nevpt2Step`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | each root's reference and correlation energy, its eight class energies and SC's norms or PC's dropped counts, on the host | on gpu0: the strings, the active-space integrals, γ and Γ, the Fock matrices and their scratch, F, R, C_r and the canonicalization's work, R^T F^I R, the MO blocks and their transforms', h2e, the one-electron blocks, dm2, dm3, f3ca, f3ac and `rdm3`'s tile, δ, and the class walk's scratch; pinned, the strings' staging, the half-transform's slab and the host ends of the canonicalization, the transforms and the walk |
//! | [`Nevpt2NacStep`] | host | none | the QD-NEVPT2 coupling, its pass's numerator and its CSF terms, `n_atom × 3` each, with `[nac] pieces` h_PQ, d^CAS and d^PT2; H_eff's spectrum, the gaps and the three Z-vectors' residuals and products | none |
//! | [`Nevpt2ResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | Z, z and z^c, the class energies and the diagnostics on the host; on gpu0 the extra MO adjoint h̄, Λ and X | on gpu0: the strings, two sigmas' tables, the active-space integrals, γ and Γ, the Fock matrices, H's store and H̃'s response, h and B over every orbital, and `fb_mcscf::nevpt2::lagrangian::Spans`' (the builders' arrays and bars, the walk's, the block solve's and the gate's); pinned, their host ends and B's transform slab |
//! | [`MultipolesStep`] | host | none | the SCF density's multipole moments through `[multipoles] max_order`, electronic, nuclear and total, on the host | the largest order's moment matrices, `n_ao²` a component, pinned |
//! | [`Mp2MultipolesStep`] | host | none | [`MultipolesStep`]'s, and the MP2 relaxed density's moments beside them | [`MultipolesStep`]'s |
//!
//! The host steps build through `fb-integrals-host` inside
//! [`Shared::host_pool`], the one pool beside the executor, started in setup
//! with `[resources] host_compute_threads` threads (by default the host's
//! parallelism less `host_task_threads`, floored at one) and joined
//! when the bus drops; each writes its triangle into the step's pinned
//! staging, so no body allocates one of its own (`docs/programming_model.md`,
//! "CPU workers"; `docs/memory.md`, "The budget").
//!
//! A plan with no device behind it is budgeted exactly, every length a
//! count, syevd's work buffer as zero:
//!
//! ```
//! use fb_core_gpu::budget::Backing;
//! use fb_core_gpu::flow::{Bus, Executor};
//! use fb_steps::{Config, MainBus, plan};
//!
//! let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
//! let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
//!             [overlap]\n[core_hamiltonian]\n[guess]\n[orthogonalizer]\n";
//! let config = Config::parse(text, dir).unwrap();
//! let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
//! plan.budget(&Executor::new(2)).unwrap();
//! let n = plan.bus().shared().dims.n_ao as u64;
//! assert_eq!(n, 24);
//! // S, H, the guess and X on gpu0, each n × n doubles, and their scratch.
//! assert!(plan.bus().ledger().device_total(0) > 4 * n * n * 8);
//! ```

#![forbid(unsafe_code)]

mod bus;
mod files;
mod registry;
mod steps;
mod write;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan, Step, StepTime};

use crate::registry::Entry;

pub use bus::{
    BasisTable, Config, Dims, MainBus, MoleculeTable, ResourcesTable, Shared, StepTable,
};
/// The conventional ERI's manager, `eri`'s with `[eri] mode =
/// "conventional"` ([`Eri`]).
pub use fb_integrals::conventional::ConventionalManager;
/// The density-fitted ERI's method code, the manager of `eri`'s `Output`
/// by default ([`Eri`]) and what it is sized from, in its own crate
/// (`docs/design.md`, "A step's design").
pub use fb_integrals::df_eri::{
    ClassDim, DEFAULT_MEM_PER_GPU, Density, EriDims, EriManager, for_each_pair,
};
pub use steps::casci::options::{CasciStart, CasciTable};
pub use steps::casci::{CasciOutput, CasciStep, KeepReference};
pub use steps::casscf::gradient::df::{CasscfDfGradientOutput, CasscfDfGradientStep};
pub use steps::casscf::gradient::nac::{CasscfNacOutput, CasscfNacStep, NacTable};
pub use steps::casscf::gradient::response::{CasscfResponseOutput, CasscfResponseStep};
pub use steps::casscf::gradient::sum::{CasscfGradientOutput, CasscfGradientStep};
pub use steps::casscf::hessian::CasscfDfHessianOutput;
pub use steps::casscf::hessian::df::CasscfDfHessianStep;
pub use steps::casscf::hessian::response::{
    CasscfHessianResponseOutput, CasscfHessianResponseStep,
};
pub use steps::casscf::hessian::sum::{CasscfHessianOutput, CasscfHessianStep};
#[cfg(feature = "test-support")]
pub use steps::casscf::hessian::{DERIVATIVE_STACKS_CAP, DYNAMIC_CORRECTIONS_OFF};
pub use steps::casscf::options::{CasscfStart, CasscfTable};
pub use steps::casscf::{CasscfOutput, CasscfStep};
pub use steps::ccsd::gradient::{
    CcsdDensityOutput, CcsdDensityStep, CcsdDfGradientOutput, CcsdDfGradientStep,
    CcsdGradientOutput, CcsdGradientStep, CcsdLambdaOutput, CcsdLambdaStep, CcsdResponseOutput,
    CcsdResponseStep,
};
pub use steps::ccsd::options::{CcsdLambdaTable, CcsdResponseTable, CcsdTable};
pub use steps::ccsd::{CcsdOutput, CcsdStep};
pub use steps::core_hamiltonian::{CoreHamiltonianOutput, CoreHamiltonianStep};
pub use steps::cubes::CubicTable;
pub use steps::cubic::{CubicOutput, CubicStep};
pub use steps::cubic_response::{CubicResponseOutput, CubicResponseStep};
pub use steps::densities::{Ccsd, Densities, DensitiesOutput, Method, Mp2, Scf};
pub use steps::df_cubic::{DfCubicOutput, DfCubicStep};
pub use steps::eom::options::EomTable;
pub use steps::eom::{EomOutput, EomStep};
pub use steps::eri::options::{EriMode, EriTable};
pub use steps::eri::{Eri, EriStep};
pub use steps::gradient::Terms;
pub use steps::gradient::df::{DfGradientOutput, DfGradientStep};
pub use steps::gradient::sum::{GradientOutput, GradientStep, GradientTable};
pub use steps::guess::{GuessOutput, GuessStep, GuessTable, GuessType};
pub use steps::hessian::df::{DfHessianOutput, DfHessianStep};
pub use steps::hessian::response::{ResponseHessianOutput, ResponseHessianStep};
pub use steps::hessian::sum::{HessianOutput, HessianStep};
pub use steps::hessian::{DfHessianTable, HessianTable, ResponseRequest};
pub use steps::hessian_response::options::HessianResponseTable;
pub use steps::hessian_response::{HessianResponseOutput, HessianResponseStep};
pub use steps::hessian_shell::options::HessianShellTable;
pub use steps::hessian_shell::{HessianShellOutput, HessianShellStep};
pub use steps::metric::{MetricOutput, MetricStep};
pub use steps::mo_store::{MoStoreOutput, MoStoreStep};
pub use steps::mp2::gradient::{
    Mp2DensityOutput, Mp2DensityStep, Mp2DfGradientOutput, Mp2DfGradientStep, Mp2GradientOutput,
    Mp2GradientStep, Mp2LagrangianOutput, Mp2LagrangianStep, Mp2ResponseOutput, Mp2ResponseStep,
};
pub use steps::mp2::hessian::amplitudes::{Mp2HessianAmplitudesOutput, Mp2HessianAmplitudesStep};
pub use steps::mp2::hessian::df::{Mp2DfHessianOutput, Mp2DfHessianStep};
pub use steps::mp2::hessian::response::{Mp2HessianResponseOutput, Mp2HessianResponseStep};
pub use steps::mp2::hessian::sum::{Mp2HessianOutput, Mp2HessianStep};
pub use steps::mp2::multipoles::Mp2MultipolesStep;
pub use steps::mp2::options::{Mp2ResponseTable, Mp2Table};
pub use steps::mp2::{Mp2Output, Mp2PairsOutput, Mp2PairsStep, Mp2Step};
pub use steps::multipoles::options::MultipolesTable;
pub use steps::multipoles::{Moments, MultipolesOutput, MultipolesStep};
pub use steps::nevpt2::nac::{Nevpt2NacOutput, Nevpt2NacStep};
pub use steps::nevpt2::options::{Contraction, Nevpt2Table};
pub use steps::nevpt2::response::{Nevpt2ResponseOutput, Nevpt2ResponseStep, Nevpt2ResponseTable};
pub use steps::nevpt2::{Nevpt2Output, Nevpt2Step};
pub use steps::one_electron_cubic::{OneElectronCubicOutput, OneElectronCubicStep};
pub use steps::one_electron_gradient::{OneElectronGradient, OneElectronGradientOutput};
pub use steps::one_electron_hessian::{OneElectronHessianOutput, OneElectronHessianStep};
pub use steps::orthogonalizer::{OrthogonalizerOutput, OrthogonalizerStep};
pub use steps::overlap::{OverlapOutput, OverlapStep};
pub use steps::scf::localization::options::{LocalizationMode, LocalizationTable};
pub use steps::scf::localization::{LocalizationOutput, LocalizationStep, livvo::Livvo};
pub use steps::scf::options::ScfTable;
pub use steps::scf::stability::options::{StabilityKind, StabilityTable};
pub use steps::scf::stability::{StabilityCheck, StabilityOutput, StabilityStep};
pub use steps::scf::{ScfOutput, ScfStep};

/// The DAG `bus`'s config asks for: the steps its tables request
/// closed over `Reads` through the registry of steps
/// (`docs/step.md`, "Planning is one pass"): every required read of
/// a planned step, and each optional read a planned step's options
/// request (`hessian_response`'s MO store, `[scf.response]
/// mo_store_product`, the default, or `explicit_orbital_hessian`), in the
/// step list's order. Each step is added once its load passes setup's
/// refusals. In a run with a method, a tuning table plans nothing: the
/// plan is the same with or without one.
///
/// Refused, `InvalidConfig`, at the table's line: the requests'
/// refusals, a property the run's method does not implement, a flat
/// property table with no method table, naming the fix, add `[scf]`, and
/// a config with no step's table; then: in a run with a method, a table whose step the plan
/// does not hold, naming the step; and a planned `eri` with no `[eri]`,
/// whose `aux_basis` has no default. The conventional mode's refusal of
/// a step that needs the fitted tensor's derivatives is that step's, in
/// budget mode (`docs/conventional_eri.md`, "What refuses the mode"):
///
/// ```
/// use fb_core::error_handling::ErrorKind;
/// use fb_core_gpu::budget::Backing;
/// use fb_core_gpu::flow::Executor;
/// use fb_steps::{Config, MainBus, plan};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\nmode = \"conventional\"\n[scf]\n[gradient]\n";
/// let bus = MainBus::setup(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// let error = plan(bus).unwrap().budget(&Executor::new(2)).err().unwrap();
/// assert_eq!(error.kind, ErrorKind::Unsupported);
/// assert!(error.message.contains("the df_gradient step"), "{}", error.message);
/// ```
///
/// A step that loads (`load = true` in its table) is refused here, before
/// budget mode and so under `--budget-only` too, `InvalidConfig` naming
/// its table: with no `input`, and for a file of its missing from `input`
/// or an array of the wrong shape, read from its header alone
/// (`docs/step_files.md`, "Config"). A load plans the same DAG, and is
/// budgeted as a step that runs.
///
/// # Errors
/// Those refusals; [`Dag::build`]'s.
pub fn plan(bus: Arc<MainBus>) -> Result<Plan<MainBus>> {
    let shared = bus.shared();
    let config = &shared.config;
    let (requested, held) = requests(config)?;
    let planned = registry::closure(&requested, shared);
    if config.method().is_some() {
        // Rule 4: a table whose step the plan does not hold. A dotted table
        // is named before the head it made, which it wrote at its own line.
        let left = || {
            (config.tables.written())
                .filter(|(t, _)| !held.contains(t) && planned.iter().all(|r| r.table != *t))
        };
        if let Some((table, at)) = left().find(|(t, _)| t.contains('.')).or(left().next()) {
            let step = registry::parsed(table).map_or(table, |r| r.name);
            return Err(Error::config(format!(
                "{at}: [{table}] is set, but the plan does not hold step '{step}': a table \
                 tunes a step its run plans"
            )));
        }
    }
    if let Some(reader) = (planned.iter())
        .find(|r| (r.reads)().contains(&(EriStep::NAME, false)))
        .filter(|_| !config.written::<EriStep>())
    {
        return Err(Error::config(format!(
            "step '{}' reads step 'eri', which needs [eri]: its aux_basis has no default",
            reader.name
        )));
    }
    let mut dag = Dag::new();
    for row in planned {
        (row.add)(&mut dag, shared)?;
    }
    dag.build(bus)
}

/// The steps `config`'s tables request (`docs/step.md`, "The four
/// rules"), and the flat property tables among them, which name their
/// target by the run's method ([`Config::method`]). With no method table
/// every table present is a request. With one, the method's energy, each
/// bound step's dotted table (`[scf.localization]`, `[scf.stability]`)
/// and each flat property table's target, the run's method's:
/// `[gradient]` to `gradient` under the SCF, `mp2_gradient` under
/// MP2, `ccsd_gradient` under CCSD and `casscf_gradient` under the CASSCF, `[nac]` to `casscf_nac` under
/// the CASSCF alone and to `nevpt2_nac` beside `[nevpt2] quasi_degenerate`, `[hessian]` to `hessian`, `mp2_hessian` or `casscf_hessian`, `[multipoles]` to
/// [`MultipolesStep`] or [`Mp2MultipolesStep`], which reads the MP2
/// relaxed density, and `[cubic]` to `cubic` under the SCF, by one
/// `match` until the property traits are built. Every other
/// table only tunes.
///
/// # Errors
/// `InvalidConfig` at the table's line: a property the run's method does
/// not implement (`[cubic]` under MP2), naming the property and the
/// method; a flat property table with no method table, naming the fix,
/// add `[scf]`; and a config with no step's table, which requests
/// nothing, the same way.
fn requests(config: &Config) -> Result<(Vec<&'static registry::Row>, Vec<&'static str>)> {
    use registry::{StepKind, of};
    let Some(method) = config.method() else {
        let mut out = Vec::new();
        for (table, at) in config.tables.written() {
            let row = registry::parsed(table).expect("a written table is a row's");
            if row.kind == StepKind::Property {
                return Err(Error::config(format!(
                    "{at}: [{table}] asks for the {} of the run's method, and no method table \
                     is set: add [scf]",
                    row.name
                )));
            }
            out.push(row);
        }
        if out.is_empty() {
            return Err(Error::config(
                "config: no step's table is set, so the run requests nothing: add [scf] for the \
                 SCF's run",
            ));
        }
        return Ok((out, Vec::new()));
    };
    // NEVPT2's gradient and QD coupling plan no `nevpt2` energy step: its response's
    // forward pass is the energy (`docs/nevpt2_gradient.md`, "Steps"), and
    // `[nevpt2]` is held, the response's options.
    let nevpt2_gradient = method.name == Nevpt2Step::NAME
        && (config.tables.at(GradientStep::TABLE).is_some()
            || steps::nevpt2::response::coupling_states(config).is_some());
    let mut out = Vec::new();
    let mut held = Vec::new();
    match nevpt2_gradient {
        true => held.push(Nevpt2Step::TABLE),
        false => out.push(method),
    }
    out.extend(
        (registry::STEPS.iter())
            .filter(|r| r.kind == StepKind::Bound && config.tables.at(r.table).is_some()),
    );
    // The flat property tables by the run's method: the SCF's target, then
    // MP2's and the CASSCF's, `None` for a property the method does not
    // implement; the CASCI and EOM-CCSD implement none, the CASSCF the
    // gradient, the Hessian and the coupling, `[nac]`, which no other
    // method has.
    let properties = [
        (
            MultipolesStep::TABLE,
            Some(of::<MultipolesStep>()),
            Some(of::<Mp2MultipolesStep>()),
            None,
        ),
        (
            GradientStep::TABLE,
            Some(of::<GradientStep>()),
            Some(of::<Mp2GradientStep>()),
            Some(of::<CasscfGradientStep>()),
        ),
        (
            HessianStep::TABLE,
            Some(of::<HessianStep>()),
            Some(of::<Mp2HessianStep>()),
            Some(of::<CasscfHessianStep>()),
        ),
        (CubicStep::TABLE, Some(of::<CubicStep>()), None, None),
        (
            CasscfNacStep::TABLE,
            None,
            None,
            Some(of::<CasscfNacStep>()),
        ),
    ];
    for (table, scf, of_mp2, of_casscf) in properties {
        let Some(at) = config.tables.at(table) else {
            continue;
        };
        let target = match method.name {
            Mp2Step::NAME => of_mp2,
            CcsdStep::NAME => (table == GradientStep::TABLE).then(of::<CcsdGradientStep>),
            CasscfStep::NAME => of_casscf,
            CasciStep::NAME | EomStep::NAME => None,
            Nevpt2Step::NAME if table == GradientStep::TABLE => Some(of::<CasscfGradientStep>()),
            Nevpt2Step::NAME if steps::nevpt2::response::coupling_states(config).is_some() => {
                (table == CasscfNacStep::TABLE).then(of::<Nevpt2NacStep>)
            }
            Nevpt2Step::NAME => None,
            _ => scf,
        };
        let target = target.ok_or_else(|| {
            Error::config(format!(
                "{at}: [{table}] asks for the {table} of the run's method, {}, which has none: \
                 its step implements no {table}",
                method.name
            ))
        })?;
        out.push(target);
        held.push(table);
    }
    Ok((out, held))
}

/// What a whole run leaves: the plan (and through it the bus and every
/// step's `Output`), the executor, the budget table, and the times;
/// [`Run::write`] puts the times on disk, beside the record [`run`] began.
pub struct Run {
    /// The plan; `plan.output(ScfStep)` reads the energy.
    pub plan: Plan<MainBus>,
    /// The memory budget's table.
    pub table: String,
    /// Setup's wall time.
    pub setup: Duration,
    /// Budget mode's wall time.
    pub budget: Duration,
    /// Execute mode's wall time; zero for a dry budget.
    pub execute: Duration,
    /// Each step's time in the last execute mode; empty for a dry budget.
    pub steps: Vec<StepTime>,
    /// The steps that loaded their files in the last execute mode.
    loaded: Vec<&'static str>,
    executor: Executor,
}

impl Run {
    /// Execute mode again, at the same dimensions, in the same buffers:
    /// v0.0.2's reset mode, each step's `Output` carrying over what it
    /// keeps (the SCF's orbitals) and nothing in scratch.
    ///
    /// # Errors
    /// The first failing step's error; a dry budget's refusal.
    pub fn replay(&mut self) -> Result<()> {
        let shared = self.plan.bus().shared();
        self.loaded = self
            .plan
            .edges()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| shared.loads(name))
            .collect();
        let start = Instant::now();
        let steps = self.plan.execute(&self.executor);
        // A step loads on the first execute alone, finished or failed.
        shared.executed.store(true, Ordering::Relaxed);
        self.steps = steps?;
        self.execute = start.elapsed();
        Ok(())
    }

    /// Whether the step named `step` loaded its files in the last execute
    /// mode, rather than ran: its table's `load` on the plan's first
    /// execute; a replay runs it (`docs/step_files.md`, "Loading"). The
    /// binary prints it beside each step's times, and `timing.json` marks
    /// each step `loaded` by it.
    #[must_use]
    pub fn loaded(&self, step: &str) -> bool {
        self.loaded.contains(&step)
    }

    /// What the steps of the last execute mode say about themselves, a
    /// line each, in the DAG's order, for the binary to print after the
    /// run's times: the ERI's batches, the SCF's energy and its loop's
    /// times, the localization's functional. Each step's lines are kept
    /// beside its `Output`. A dry budget has none:
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    /// use fb_steps::{Config, run};
    ///
    /// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[overlap]\n";
    /// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
    /// assert!(run.report().is_empty());
    /// ```
    #[must_use]
    pub fn report(&self) -> Vec<String> {
        if self.steps.is_empty() {
            return Vec::new();
        }
        registry::reporters(&self.plan)
            .flat_map(|step| (step.lines)(&self.plan, &self.steps))
            .collect()
    }
}

/// The run of `config`: setup on `backing`, budget mode, and, unless the
/// budget is dry ([`Backing::Dry`] or [`Backing::Cards`]), execute mode, over the run's one executor
/// of `[resources] host_task_threads` workers and one per GPU of the run, made here and nowhere
/// else in the layer (`docs/programming_model.md`, "CPU workers"). Before execute mode
/// it makes [`Config::output`], when set, and writes the record's first
/// part into it: `budget.txt` and the copies of the config and the xyz
/// file ([`Run::write`]). A dry budget writes nothing.
///
/// Setup, the plan and the budget are made once: a refusal of the budget
/// is returned, never planned again (`docs/step.md`, "Planning is one
/// pass"). Two of them say on their context what fits. The host cap's
/// refusal of a plan with the MO store for `[scf.response] mo_store_product`
/// names the key, the store's bytes and the cap (`docs/hessian.md`, "The
/// CPHF's product from the MO store"). A device cap's under `[mp2]` with
/// `[hessian]`, with `[mp2] mem_per_gpu` unset, names the key and
/// the most to set it to, the MP2 phases' grant lowered by the bytes the
/// plan is over, where that holds each phase's least; a plan at that
/// value may still be refused (`docs/mp2_hessian.md`, "Config"). A
/// device cap's under `[ccsd]` names `[ccsd] diis_space` and the bytes
/// its ring takes on gpu0 beside `[ccsd] mem_per_gpu` (`docs/ccsd.md`,
/// "What it holds").
///
/// A dry budget over [`Backing::Dry`] touches no device:
///
/// ```
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, run};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n";
/// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// assert!(run.table.contains("scf"));
/// assert!(run.table.contains("cards: none read"));
/// assert!(run.steps.is_empty());
/// ```
///
/// # Errors
/// Setup's refusals, the plan's, the budget's refusal with its table,
/// `Io` naming the output directory or a file of the record that cannot
/// be written, or the first failing step's error.
pub fn run(config: Config, backing: Backing) -> Result<Run> {
    // A device sync blocks the worker it runs on, so each GPU's waiting
    // step has a worker beside the host tasks' (`docs/programming_model.md`,
    // "CPU workers").
    let gpus = config.resources.devices.len();
    let executor = Executor::new(config.resources.host_task_threads + gpus);
    let start = Instant::now();
    let plan = plan(MainBus::setup(config, backing)?)?;
    let setup = start.elapsed();
    let start = Instant::now();
    // The final node's refusal of a plan over a cap says what fits, for
    // the two keys whose default a cap can refuse (`docs/step.md`,
    // "Planning is one pass").
    plan.budget(&executor).map_err(|mut error| {
        let bus = plan.bus();
        let store = plan.edges().iter().any(|(n, _)| *n == MoStoreStep::NAME);
        let config = &bus.shared().config;
        let hessians = steps::mo_store::product(config) && !config.written::<CcsdStep>();
        if bus.ledger().over_host() && store && hessians {
            error = error.with_context(steps::mo_store::past_the_host_cap(bus.shared()));
        }
        let over_a_cap = error.kind == ErrorKind::Allocation;
        let fits = steps::mp2::hessian::fitting_mem_per_gpu(bus.shared(), bus.ledger());
        if let Some(fits) = fits.filter(|_| over_a_cap) {
            error = error.with_context(format!(
                "[mp2] mem_per_gpu is unset under [mp2] with [hessian] and the device \
                 cap refused its default: set `[mp2] mem_per_gpu = {fits}` or less, the MP2 \
                 phases' grant at most, lowered by the bytes the plan is over"
            ));
        }
        if over_a_cap && let Some(ring) = steps::ccsd::beside_the_grant(bus.shared()) {
            error = error.with_context(ring);
        }
        if over_a_cap && let Some(space) = steps::eom::davidson_beside_the_grant(bus.shared()) {
            error = error.with_context(space);
        }
        error
    })?;
    let budget = start.elapsed();
    let table = plan.bus().ledger().table();
    let mut run = Run {
        plan,
        table,
        setup,
        budget,
        execute: Duration::ZERO,
        steps: Vec::new(),
        loaded: Vec::new(),
        executor,
    };
    if backing.allocates() {
        // Setup and budget mode succeeded: the output directory, and the
        // record a killed run keeps.
        run.open_output()?;
        run.replay()?;
    }
    Ok(run)
}
