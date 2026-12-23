# Rules: caspt2

The register's rows for CASPT2. How a row reads, what checks it and which
file holds which area: [`rules.md`](../rules.md), "Reading the register",
"The areas".

## The CASPT2 energy

The rows of [`caspt2.md`](../caspt2.md).

| Rule | Stated | Checked by |
|---|---|---|
| CASPT2 is `fb_mcscf::caspt2`, a safe-Rust module of `fb-mcscf` that launches no kernel of its own and reuses `nevpt2::integrals` and PC's metrics, right-hand sides and solve without a copy | [`caspt2.md`](../caspt2.md), "The decisions", "The module and its edges" | `doc_check/tests/workspace_graph.rs::every_member_states_the_reason_for_its_boundary`; `doc_check/tests/unsafe_code.rs::unsafe_is_only_in_the_crates_the_doc_lists`; `doc_check/tests/copied_helpers.rs::a_helper_is_written_once` |
| `[caspt2]` is density-fitted alone over the SCF's `EriManager`, and `[eri] mode = "conventional"` is refused when the config is read | [`caspt2.md`](../caspt2.md), "The decisions", "Config" | **unenforced** (not built: #4717, the step) |
| The Fock of a state or an average splits into its blocks with the core and virtual canonical over it, E0 = 2 Σ f_ii + Σ f_tu γ_tu unmoved by the canonicalization | [`caspt2.md`](../caspt2.md), "Conventions and layouts", "The zeroth-order Hamiltonian" | `mcscf/gpu/tests/device/caspt2_fock_device.rs::fock_blocks_and_e0_match_the_oracle`; `mcscf/gpu/tests/device/caspt2_fock_device.rs::canonical_core_and_virtuals_are_diagonal_and_e0_unmoved` |
| dm4f is ⟨E_pq E_rs E_tu F⟩ row-major over one CI vector and a symmetric active f, N dm3 at f = 1, tiled to the untiled values | [`caspt2.md`](../caspt2.md), "Conventions and layouts" | `ci/gpu/tests/rdm4_f_device.rs::rdm4_f_matches_the_host_operator_product`; `ci/gpu/tests/rdm4_f_device.rs::at_f_one_rdm4_f_is_n_dm3`; `ci/gpu/tests/rdm4_f_device.rs::tiles_of_one_match_one_tile` |
| A class's metric and right-hand side are PC-NEVPT2's, and its Fock block is A + Δ S with A from S by the F-last substitution and the label dressing, Sijrs's A zero | [`caspt2.md`](../caspt2.md), "The classes" | `mcscf/gpu/tests/device/caspt2_classes_device.rs::metric_and_fock_block_match_the_oracle`; `mcscf/gpu/tests/device/caspt2_classes_device.rs::uncoupled_energies_match_the_oracle` |
| The amplitudes are ± adapted over each like external pair, every class block solved once in PC's way with K replaced by A | [`caspt2.md`](../caspt2.md), "The decisions", "The classes" | `mcscf/gpu/tests/device/caspt2_classes_device.rs::uncoupled_energies_match_the_oracle`; `mcscf/gpu/tests/device/caspt2_classes_device.rs::a_batch_of_one_is_the_widest` |
| Si–Sir's f_ta coupling is Si's metric with a label through f_ta, both ways, the oracle's block, symmetric | [`caspt2.md`](../caspt2.md), "The couplings through f_ta" | `mcscf/gpu/tests/device/caspt2_sigma_ta_device.rs::sigma_ta_is_the_oracles_block`; `mcscf/gpu/tests/device/caspt2_sigma_ta_device.rs::sigma_ta_is_symmetric` |
| The couplings through f_it, f_ta and f_ia act between the class pairs the page lists, symmetric across each pair, never reading the 4-RDM | [`caspt2.md`](../caspt2.md), "The couplings" | **unenforced** (not built: #4708, #4709, #4710) |
| The f_it coupling of Sr and Sir is the page's dm3 block, both ways in the classes' bases, symmetric | [`caspt2.md`](../caspt2.md), "The couplings through f_it" | `mcscf/gpu/tests/device/caspt2_sigma_it_device.rs::sigma_matches_the_oracle`; `mcscf/gpu/tests/device/caspt2_sigma_it_device.rs::sigma_is_symmetric` |
| The coupled solve is PCG over every class's amplitudes to a residual of 1e-8, preconditioned by the shifted diagonals, its non-convergence a `Numerical` error, and with the couplings zeroed it is the uncoupled sum | [`caspt2.md`](../caspt2.md), "The coupled solve" | **unenforced** (not built: #4713) |
| A class is refused only at a pole or an amplitude past 1, a `Numerical` error naming the class and the state | [`caspt2.md`](../caspt2.md), "The coupled solve" | **unenforced** (not built: #4707, #4713) |
| The real and imaginary shifts move the diagonal denominators, the reported E2 is the unshifted Hylleraas value at the shifted amplitudes, both nonzero is refused, and a shift of 0 is the unshifted run bitwise | [`caspt2.md`](../caspt2.md), "The shifts", "Config" | `mcscf/gpu/tests/device/caspt2_shift_device.rs::shifted_energies_match_the_oracle`; `mcscf/gpu/tests/device/caspt2_shift_device.rs::a_zero_shift_is_the_unshifted_run`; `mcscf/gpu/src/caspt2/shift.rs::both_nonzero_or_a_negative_is_refused` |
| IPEA adds ½ ε s_P S_PP on each class block's diagonal before the solve, takes the active orbitals as given and breaks the invariance to an active rotation | [`caspt2.md`](../caspt2.md), "IPEA" | **unenforced** (not built: #4712) |
| At `ipea = 0` the energy is invariant to an active rotation, and the active orbitals are not rotated | [`caspt2.md`](../caspt2.md), "The zeroth-order Hamiltonian" | **unenforced** (not built: #4714) |
| The state-specific result canonicalizes each root's core and virtuals over its own Fock, its total the reference's root energy plus E2 | [`caspt2.md`](../caspt2.md), "The state-specific result" | **unenforced** (not built: #4714) |
| XMS rotates the roots by the eigenvectors of ⟨I∣F∣J⟩ over the Fock of the average at the reference's weights, ascending and each signed by its largest component, and refuses a degenerate pair | [`caspt2.md`](../caspt2.md), "The multistate forms" | `mcscf/gpu/tests/device/caspt2_xms_device.rs::model_fock_rotation_and_rotated_dm1_match_the_oracle`; `mcscf/gpu/src/caspt2/xms.rs::a_degenerate_pair_is_refused` |
| XMS symmetrizes H_eff | [`caspt2.md`](../caspt2.md), "The multistate forms" | **unenforced** (not built: #4715) |
| XDW's weights are the page's Gaussian over the rotated states' H_ĨĨ, each row summing to 1, each state its own Fock; RMS is its ζ → ∞ limit and reads no ζ | [`caspt2.md`](../caspt2.md), "The multistate forms", "Config" | **unenforced** (not built: #4716) |
| `[caspt2]` reads one reference, `[casscf]` or `[casci]`, both or neither refused when the config is read | [`caspt2.md`](../caspt2.md), "The two references", "Config" | **unenforced** (not built: #4717, #4720) |
| `[caspt2] frozen_core` is spelled as `[mp2]`'s and freezes as NEVPT2 does, a count past the core refused naming the key | [`caspt2.md`](../caspt2.md), "Frozen core", "Config" | **unenforced** (not built: #4719) |
| Open shells take the same spin-free path over spin-summed RDMs, a root of another spin refused | [`caspt2.md`](../caspt2.md), "Open shells" | **unenforced** (not built: #4718, #4722) |
| Everything `[caspt2]` holds beside the manager is declared in `mem_budget`'s layout, the amplitudes resident on gpu0, and a run that does not fit refused by the budget with the bytes it needs | [`caspt2.md`](../caspt2.md), "Where it runs and what it holds" | **unenforced** (not built: #4713, #4717) |
| `[caspt2]`'s keys are the page's with their defaults, each refusal naming its key | [`caspt2.md`](../caspt2.md), "Config" | **unenforced** (not built: #4717, #4721) |
| `caspt2.json` holds the page's fields and a load reads it back | [`caspt2.md`](../caspt2.md), "What a run writes" | **unenforced** (not built: #4717) |
| Each layer check meets its bar against the oracle in one run | [`caspt2.md`](../caspt2.md), "The bars" | **unenforced** (not built: #4699, the oracle, and each layer issue) |
