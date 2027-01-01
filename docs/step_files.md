# Rust rebuild: a step's files, load and write

This page is the design of record for a step's files: what each step
writes, how a later run loads a step from them instead of running it, and
the config keys that ask for either. Each rule it states has a row in
[`rules/steps.md`](rules/steps.md), "A step's files", naming its check.

## The idea

A step computes or loads its files from a previous run, and either way
ends with its `Output` filled for every reader and the files it writes
complete; its file list, its `compute`, `load` and `write`, and which the
wrapper calls, are [`step.md`](step.md)'s ("What a step is",
"compute, load and write", "The file list"). That gives granular testing
(load a step's upstream, test the step) and a checkpoint (a run's output
is an input for the next). This page is what each step's files are, and
the rules a write and a load keep.

Every step implements both, with no exceptions and no list of loadable
steps. Each step's table takes the same two booleans, `load` and `write`.
There are no write levels, only each step's default, which follows its
kind ([`step.md`](step.md), "Targets and intermediates"), and one
exception: `[nevpt2_response] write_lambda = false` writes the step's
files but Λ's two (`nevpt2_adjoint_lambda.npy`,
`nevpt2_hpq_adjoint_lambda.npy`). Λ is a store, `n_aux n_mo²` a column,
B's size class, nearly all of the step's write, and the next step's
`start = "input"` reads none of it, so a dynamics run's carried step
skips it. A load from a directory written so is refused at setup naming
the key ("Loading", all or nothing), and the key false beside `load` is
refused, since a loaded step writes what it read.

## Config

| Key | Where | Meaning |
|---|---|---|
| `input` | top level | The one directory every loading step reads from. Relative to the config's directory |
| `output` | top level | The one directory every step writes to. Default `fbf_output`, relative to the config's directory. The command line has no override |
| `load` | each step's table | False by default. True: read this step's files from `input` instead of doing the work |
| `write` | each step's table | Whether the step writes its files. The default is the step's own ("What is written", below) |
| `type` | `[guess]` | `"sad"` (default) or `"orbitals"` ("The guess's paths", below) |
| `start` | `[casscf]`, `[rasscf]` | `"scf"` (default) or `"input"` ("The CASSCF's start", below) |
| `earlier_input` | `[casscf]` | Beside `start = "input"`, the run before `input`'s, or an array of up to three, the later first, over which the start is extrapolated with `input`'s ("The CASSCF's start", below). Each relative to the config's directory |

- **The tables are the request; there is no `calculation` key**, and one
  is refused by name at its line, naming the tables that replace its value
  (`docs/step.md`, "Tables"). A method table, `[scf]` or `[mp2]`,
  requests its method's energy, the top of the chain they form the run's
  method; `[gradient]`, `[hessian]`, `[cubic]` and `[multipoles]` request
  the property of the run's method, under `[mp2]` MP2's (`[multipoles]`
  there the MP2 relaxed density's moments, which plan its relaxed
  density's chain); `[scf.localization]`, `[scf.population]` and
  `[scf.stability]` request their bound steps. The plan is the requests' closure over `Reads`. With
  no method table every table present is a request: `[overlap]` alone is
  the overlap's run. A config with no step's table, and a property table
  with no method table, are refused, naming the fix, add `[scf]`.
- **Every step may have a table, named as the step is**: the name stdout
  and `timing.json` print. Each step absent from the document runs at its
  defaults. `[scf]`, `[eri]`, `[guess]`,
  `[scf.localization]`, `[scf.stability]`, `[scf.response]` (`hessian_response`'s),
  `[gradient]`, `[hessian]`, `[hessian_shell]`, `[df_hessian]`, `[mp2]`, `[mp2_response]` and
  `[multipoles]` hold the step's options too; `[overlap]`, `[core_hamiltonian]`, `[orthogonalizer]`, `[metric]`,
  `[densities]`, `[one_electron_gradient]`, `[df_gradient]`, `[one_electron_hessian]`,
  `[scf.response_hessian]` (`response_hessian`'s), `[scf.population]`,
  `[one_electron_cubic]`, `[df_cubic]`, `[cubic_response]`, `[casscf_cubic_response]`, `[mp2_pairs]`, `[mp2_density]`,
  `[mp2_lagrangian]` and `[mo_store]` hold `load` and `write` alone,
  each its step's `Options` (`docs/step.md`, "Options"). A property
  step's table is one over every method, its files the run's method's:
  `[df_gradient]` under `[mp2]` or `[ccsd]` is MP2's or CCSD's, and the
  old `[mp2_df_gradient]` and `[ccsd_df_gradient]` are refused at their
  line, naming `[df_gradient]` ([`derivatives.md`](derivatives.md), "One
  registry row an instantiation").
- **In a run with a method, a table only tunes**: an intermediate's table,
  and a method table below the run's method, set options, `load` and
  `write` and plan nothing. A table for a step the plan does not hold is a
  config error at its line, naming the step: `[scf]` with an
  `[mp2_pairs]` table is refused.
- **`input` and `output` must differ.** Setup refuses the same directory,
  so no file that is read is ever replaced.
- **An existing `output` is refused** at setup. A run always writes into a
  fresh directory, so there are never stale files from an earlier run.
- **`output` is created only once setup has succeeded**, so a config error
  leaves nothing behind. A run that dies in execute leaves its directory,
  and the steps that finished can be loaded from it.
- **`--budget-only` writes nothing to disk.** It prints the budget table to
  stdout, so it can be repeated, and followed by the real run, against the
  same `output`.
- **Refusals at setup**, each a config error: a step that loads with no
  `input`; an `input` that does not exist; a file missing or of the wrong
  shape. Setup checks the files under `--budget-only` too.
- **Tests** that build the config in code clear the output path or point
  it at a temp directory. The examples test copies `examples/` into its
  temp directory and runs the configs there.

### What a config looks like

```toml
input  = "run1"          # a previous run's output directory
output = "run2"          # must not exist; default "fbf_output"

[scf]                    # the run's method
load = true              # reads run1's SCF files, skips the SCF

[gradient]               # requests the SCF's gradient

[eri]
write = true             # writes b.npy, which is off by default

[overlap]
write = true             # a table that exists only for this

# or seed the SCF from run1's orbitals instead of skipping it:
[guess]
type = "orbitals"        # reads run1/orbitals.npy
```

## What is written

- **`write` defaults by the step's kind** (`docs/step.md`, "Targets
  and intermediates"): true for a method's energy wherever it is planned
  (`scf`, under `[mp2]` too, `mp2`, `ccsd` and `eom`), for a property's target
  (`gradient`, `hessian`, `cubic`, `multipoles`) and for a bound step (`localization`, `population`, `stability`); and
  for an intermediate only where it is itself the request, in a run with
  no method table, so `[overlap]` alone writes `overlap.npy`. It is what
  other programs keep (PySCF's chkfile, ORCA's `.gbw`).
- **It defaults to false for every other step**, B's among them. Each is
  turned on in its own table; no key turns on several.
- **A loaded step writes like a step that ran**: the same files, under the
  same `write`, from the bytes it read. So a run that loads the SCF still
  has the SCF's files in its `output`, and the next run can load from it.
  A loaded B is written again only with `[eri] write = true`.
- **The default costs one `n_ao²` array per SCF**, two for an open shell,
  written once when the SCF finishes (200 MB each at 5000 basis
  functions). Nothing is written per iteration.
- **The run's record** is `budget.txt`, written when budget mode ends, so
  a killed run has it, and again at the run's end with the execute's heap
  growth as its unbudgeted row; `timing.json`, at the run's end; and a copy of the
  config and the xyz file. `timing.json` marks each step `loaded` or not,
  and stdout says of each step whether it ran or loaded
  ([`diagnostics.md`](diagnostics.md), "What a step says").

## Files

**The rule:** a step's files hold what its `Output` holds and a load
cannot rebuild from the rest. One `.npy` per array, named for what it
holds (`orbitals.npy`), not for the code's symbol; scalars and reports in
`<step>.json`. The same set is what the step writes and what a load reads,
but a text report for other programs (`localization.molden`), built from
the `Output` and the run's setup, which is written and never read back,
so a load neither needs it nor reads it, and the response's Λ under
`write_lambda = false` ("The idea"), which a load is refused without.
Names are fixed by the step, which is why a load needs no path. B
(`b.npy`), the fitted tensor's name in the literature, is the one symbol among the names, and `G` and `X`
the conventional slabs' ([`conventional_eri.md`](conventional_eri.md),
"The tensors"). A row's notes that name a source under
`steps/src/steps/` point at the doc comments holding its files' shapes
and fields.

| Step | Files | Writes by default | `.npy` order | Notes |
|---|---|---|---|---|
| `overlap` | `overlap.npy` | no | Fortran | `overlap.rs` |
| `core_hamiltonian` | `core_hamiltonian.npy` | no | Fortran | `core_hamiltonian.rs` |
| `guess` | `guess.npy` | no | Fortran | `guess.rs` |
| `orthogonalizer` | `orthogonalizer.npy` | no | Fortran | `orthogonalizer.rs` |
| `metric` | `metric.npy` | no | Fortran | `metric.rs` |
| `eri` | `b.npy`; with `[eri] mode = "conventional"` `g.npy` and, for an open shell, `x.npy` | no | C | `eri.rs`; layout below ("B's layout", "The conventional slabs' layout") |
| `scf` | `scf.json`, `orbitals.npy`, `orbital_energies.npy`; an open shell also `fock.npy` | yes | Fortran | `scf/mod.rs`, its `Record` |
| `localization` | `localization.json`, `localized_orbitals.npy`, `localization.molden` | yes | Fortran | `scf/localization/record.rs`, its `Record` |
| `population` | `population.json` | yes | none | `scf/population/record.rs`, its `Record`: the per-atom arrays, then `d_threshold` and `d_blocks` |
| `stability` | `stability.json` | yes | none | `scf/stability/record.rs`, its `Record` |
| `multipoles` | `multipoles.json`; with `[multipoles] moment_matrices` also `moment_matrices.npy` | yes | C (`moment_matrices.npy`) | `multipoles.rs`, `multipoles/record.rs` |
| `densities` | `density.npy`, `energy_weighted_density.npy` | no | Fortran | `densities.rs` |
| `one_electron_gradient` | `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`, `nuclear_repulsion_gradient.npy`, of several QD states the first three with a leading state axis; beside the QD-NEVPT2 coupling also `coupling_one_electron_gradient.npy` | no | C | `one_electron_gradient.rs` |
| `df_gradient` | `df_gradient.json`, `three_center_gradient.npy`, `metric_weight.npy`, `fitted_pairs.npy` | no | C (`three_center_gradient.npy`); Fortran (`metric_weight.npy`, `fitted_pairs.npy`) | `gradient/df.rs` |
| `gradient` | `gradient.json`, `gradient.npy` | yes | C | `gradient/mod.rs`, its `Record` |
| `one_electron_hessian` | `kinetic_hessian.npy`, `potential_hessian.npy`, `overlap_hessian.npy`, `nuclear_repulsion_hessian.npy` | no | C | `one_electron_hessian.rs` |
| `hessian_shell` | `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy`, `hessian_shell_potential.npy`, `hessian_shell_overlap_first.npy`, `hessian_shell_kinetic_first.npy`, `hessian_shell_potential_first.npy`, `hessian_shell_metric_first.npy` | no | one axis | `hessian_shell.rs` |
| `df_hessian` | `three_center_hessian.npy`, `coulomb_cross_hessian.npy`, `exchange_cross_hessian.npy` | no | C | `hessian/df.rs` |
| `hessian` | `hessian.json`, `hessian.npy` | yes | Fortran (symmetric, so its rows' order too) | `hessian/sum.rs`, its `Record` |
| `one_electron_cubic` | `kinetic_cubic.npy`, `potential_cubic.npy`, `overlap_cubic.npy`, `nuclear_repulsion_cubic.npy`, `kinetic_cubic_first_order.npy`, `potential_cubic_first_order.npy`, `overlap_cubic_first_order.npy` | no | C | `one_electron_cubic.rs` |
| `df_cubic` | `df_cubic_e3_coulomb.npy`, `df_cubic_e3_exchange.npy`, `df_cubic_e2_coulomb.npy`, `df_cubic_e2_exchange.npy`, `df_cubic_e1_coulomb.npy`, `df_cubic_e1_exchange.npy` | no | C | `df_cubic.rs` |
| `cubic_response` | `cubic_response_e1.npy`, `cubic_response_e0.npy` | no | C | `cubic_response.rs` |
| `cubic` | `cubic.json`, `cubic.npy`; under `[cubic] terms` also `cubic_e3.npy`, `cubic_e2.npy`, `cubic_e1.npy`, `cubic_e0.npy` | yes | Fortran (exactly symmetric, so its C order too); C (the groups) | `cubic.rs`, its `Record` |
| `cubic` beside `[nevpt2]` | `cubic.json` (the CASSCF cubic's keys and the NEVPT2 ones, `docs/nevpt2_cubic.md`, "Config"), `cubic.npy`; under `[cubic] terms` also `cubic_e3.npy`, `cubic_skeleton.npy`, `cubic_cas.npy`, `cubic_z_terms.npy`, `cubic_skeleton_second.npy`, `cubic_rotation.npy`, `cubic_product.npy`, `cubic_koo_rows.npy`, `cubic_multiplier_z.npy`, `cubic_multiplier_zc.npy`, at a QD state `cubic_e_rho_2.npy`, `cubic_e_rho_1.npy` and `cubic_e_rho_0.npy` in `cubic_cas.npy`'s place and `cubic_zeta_hessian.npy`, `cubic_zeta_third.npy` (at dynamic weights `cubic_dynamic_cross.npy`, `cubic_dynamic_third.npy`) and `cubic_term_eigen.npy` | yes | Fortran (exactly symmetric, so its C order too); C (the terms) | `nevpt2/cubic/sum.rs` |
| `hessian_response` | `hessian_response.json`, `orbital_response.npy`, `cphf_residuals.npy`, `cphf_right_hand_side.npy`, `cphf_stationary_right_hand_side.npy`, `overlap_derivative_mo.npy`, `fock_derivative_mo.npy`, `overlap_density_two_electron_mo.npy`; where the DF-MP2 Hessian's chain requests the stacks (`[mp2]` with `[hessian]`) also `overlap_derivative_whole_mo.npy`, `fock_derivative_whole_mo.npy`, `first_order_two_electron_whole_mo.npy`, `frozen_active_orbital_response.npy`, `field_orbital_response.npy`, `dipole_whole_mo.npy`, `field_two_electron_whole_mo.npy`; where the cubic requests the first-order Fock matrix also `overlap_derivative_whole_mo.npy`, `first_order_fock_whole_mo.npy` | no | C | `hessian_response/entry.rs`, `hessian_response/record.rs` |
| `response_hessian` | `response_hessian.npy` | no | C | `hessian/response.rs` |
| `mp2_pairs` | `mp2_pairs.json`, `b_occupied_virtual.npy` | no | Fortran | `mp2/pairs.rs` |
| `mp2` | `mp2.json`, `pair_energies.npy` | yes | Fortran | `mp2/mod.rs` |
| `ccsd` | `ccsd.json`; `ccsd_t1.npy`, `ccsd_t2.npy` | `ccsd.json` yes; the amplitudes only under `[ccsd] write = true` | C | `ccsd/mod.rs` |
| `ccsd_lambda` | `ccsd_lambda.json`, `ccsd_lambda_l1.npy`, `ccsd_lambda_l2.npy` | no | C | `ccsd/gradient/lambda.rs` |
| `ccsd_density` | `ccsd_density.json`, `ccsd_density_d.npy`, `ccsd_density_gamma3.npy`, `ccsd_density_fock.npy`, `ccsd_density_rhs.npy`, `ccsd_density_x.npy` | no | C (D, Γ3, `F^g`); Fortran (ℓ³, x) | `ccsd/gradient/density.rs` |
| `ccsd_response` | `ccsd_response.json`, `ccsd_response_z.npy`, `ccsd_response_relaxed.npy`, `ccsd_response_relaxed_ao.npy`, `ccsd_response_energy_weighted.npy`, `ccsd_response_gamma3.npy` | no | Fortran (z); C (D_rel, D_rel,AO, W, Γ3_rel) | `ccsd/gradient/response/mod.rs` |
| `df_gradient` under `[ccsd]` | `ccsd_df_gradient.json`, `ccsd_three_center_gradient.npy`, `ccsd_metric_weight.npy` | no | C (`ccsd_three_center_gradient.npy`); Fortran (`ccsd_metric_weight.npy`) | `ccsd/gradient/df.rs` |
| `ccsd_hessian_amplitudes` | `ccsd_hessian_amplitudes.json`, `ccsd_amplitudes_hessian.npy`, `ccsd_quadratic_hessian.npy`, `ccsd_amplitudes_field.npy`, `ccsd_first_order_y.npy`, `ccsd_rotated_stack.npy` (t^x is in none, a loaded step's unread) | no | C | `ccsd/hessian/amplitudes.rs` |
| `ccsd_hessian_response` | `ccsd_hessian_response.npy` | no | C | `ccsd/hessian/response.rs` |
| `hessian` under CCSD (`Hessian<Ccsd>`) | `hessian.json`, `hessian.npy` | yes | Fortran (symmetric, so its rows' order too) | `ccsd/hessian/sum.rs`, `hessian/sum.rs` |
| `eom` | `eom.json`; `eom_r1.npy`, `eom_r2.npy` | `eom.json` yes; the vectors only under `[eom] write = true` | C | `eom/mod.rs`; `write` in `eom/options.rs` |
| `eom_left` | `eom_left.json`; `eom_l1.npy`, `eom_l2.npy` | no: an intermediate's, all three under `[eom_left] write = true` | C | `eom/left.rs` |
| `eom_transition` | `eom_transition.json` | no: an intermediate's, under `[eom_transition] write = true` | — | `eom/transition.rs` |
| `mp2_density` | `mp2_gamma.npy`, `mp2_density_occupied.npy`, `mp2_density_virtual.npy` | no | Fortran | `mp2/gradient/density.rs` |
| `mp2_lagrangian` | `mp2_lagrangian.npy`, `mp2_unrelaxed_occupied.npy`, `mp2_unrelaxed_density.npy`, `mp2_unrelaxed_response.npy`, `mp2_y_oo.npy`, `mp2_y_ov.npy`, `mp2_y_vv.npy` | no | Fortran | `mp2/gradient/lagrangian.rs` |
| `mp2_response` | `mp2_response.json`, `mp2_z_vector.npy`, `mp2_relaxed_density.npy`, `mp2_energy_weighted_density.npy` | no | Fortran | `mp2/gradient/response.rs` |
| `df_gradient` under `[mp2]` | `mp2_df_gradient.json`, `mp2_three_center_gradient.npy`, `mp2_metric_weight.npy`, `mp2_fitted_store.npy` | no | C (`mp2_three_center_gradient.npy`); Fortran (`mp2_metric_weight.npy`, `mp2_fitted_store.npy`) | `mp2/gradient/df.rs`; the store's layout in `gradient/df.rs` |
| `mp2_hessian_amplitudes` | `mp2_amplitudes_hessian.npy`, `mp2_first_order_occupied.npy`, `mp2_first_order_virtual.npy`, `mp2_first_order_y.npy`, `mp2_rotated_gamma.npy` | no | C (`mp2_amplitudes_hessian.npy`); Fortran (the others) | `mp2/hessian/amplitudes.rs` |
| `hessian` under MP2 (`Hessian<Mp2>`) | `hessian.json`, `hessian.npy` | yes | Fortran (symmetric, so its rows' order too) | `mp2/hessian/sum.rs`, `hessian/sum.rs` |
| `mp2_hessian_response` | `mp2_response_hessian.npy`, `mp2_response_field.npy` | no | C | `mp2/hessian/response.rs` |
| `casci` | `casci.json`, `casci_rdm1.npy` | yes | C | `casci.rs` |
| `rasci` | `rasci.json`, `rasci_rdm1.npy` | yes | C | `casci.rs`, `casci/rasci.rs` |
| `casscf` | `casscf.json`, `casscf_orbitals.npy`, `casscf_orbital_energies.npy`, `casscf_ci.npy`, `casscf_rdm1.npy` | yes | Fortran (`casscf_orbitals.npy`, `casscf_orbital_energies.npy`, `casscf_ci.npy`); C (`casscf_rdm1.npy`) | `casscf.rs`, `casscf/record.rs`, its `Record` |
| `rasscf` | `rasscf.json`, `rasscf_orbitals.npy`, `rasscf_orbital_energies.npy`, `rasscf_ci.npy`, `rasscf_rdm1.npy` | yes | as `casscf`'s | `casscf.rs`, `casscf/rasscf.rs`, `casscf/record.rs` |
| `nevpt2` | `nevpt2.json` | yes | none | `nevpt2.rs`, `nevpt2/options.rs`, its `Record` |
| `caspt2` | `caspt2.json` | yes | none | `caspt2.rs`, `caspt2/record.rs`, its `Record` |
| `nevpt2_response` | `nevpt2_response.json`, `nevpt2_z_orbital.npy`, `nevpt2_z_ci.npy`, `nevpt2_inactive.npy`, `nevpt2_adjoint_h.npy`, `nevpt2_adjoint_lambda.npy`, `nevpt2_adjoint_x.npy`; of a QD state with dynamic weights `nevpt2_roots_z_orbital.npy`, `nevpt2_roots_z_ci.npy`, `nevpt2_roots_z_theta.npy`, `nevpt2_roots_gradient.npy`; of a QD coupling, beside the record, `nevpt2_hpq_z_orbital.npy`, `nevpt2_hpq_z_ci.npy`, `nevpt2_hpq_inactive.npy`, `nevpt2_hpq_adjoint_h.npy`, `nevpt2_hpq_adjoint_lambda.npy`, `nevpt2_hpq_adjoint_x.npy`, `nevpt2_nac_z_orbital.npy`, `nevpt2_nac_z_ci.npy`, `nevpt2_nac_motion.npy` | no, `[nevpt2_response] write`; with `write_lambda = false` all but `nevpt2_adjoint_lambda.npy` and `nevpt2_hpq_adjoint_lambda.npy` ("The idea") | Fortran; of several `[gradient] roots` each state's array a trailing state axis in their order, the record their `states` and each state's field a list, a load at other `roots` refused; the record's `rho`, H̃'s, and `quasi_degenerate`'s `eigenvalues` and `eigenvectors` (R_MI, root M, QD state I, at `M + n I`), once each, and with the arrays each QD column's λ, a later step's start (`Nevpt2ResponseOutput::carried`) | `nevpt2/response/files.rs`, its `Record`; `qd_record.rs`, `qd.rs`, `coupling.rs`, `dynamic.rs` beside it |
| `caspt2_response` | `caspt2_response.json`, `caspt2_z_orbital.npy`, `caspt2_z_ci.npy`, `caspt2_inactive.npy`, `caspt2_adjoint_h.npy`, `caspt2_adjoint_lambda.npy`, `caspt2_adjoint_x.npy` | no, `[caspt2_response] write` | Fortran; the record of a root of an average its `root`, `mix`, `pairs` and `theta`, and at dynamic weights `response_residuals`, of a multistate state `state` for `root`, `multistate` and `eigenvalues`, of XDW and RMS `omega`, XDW's `zeta` and z^c a rotated state each, of several `[gradient] roots` a trailing state axis, `states` and each field a list; a load at another root, state, order, form, ζ or count of roots refused; of a coupling, its functionals after the states on that axis, `states`, the record's `coupling`, another pair or `pieces` refused, and `caspt2_nac_z_orbital.npy`, `caspt2_nac_z_ci.npy`, `caspt2_nac_motion.npy` | `caspt2/response/files.rs`, its `Record`; `coupling.rs` beside it |
| `casscf_response` | `casscf_response.json`, `casscf_z_orbital.npy`, `casscf_z_ci.npy`; with dynamic weights `casscf_roots_z_orbital.npy`, `casscf_roots_z_ci.npy`, `casscf_roots_z_theta.npy`, `casscf_roots_gradient.npy` | no | Fortran | `casscf/gradient/response.rs`, `casscf/gradient/files.rs`, its `Record` |
| `df_gradient` under `[casscf]` | `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy`, `casscf_densities.npy`, a pass's after another's, the QD states' then a coupling's; of a coupling `casscf_csf_matrix.npy` | no | C (`casscf_three_center_gradient.npy`); Fortran (`casscf_metric_weight.npy`, `casscf_densities.npy`, `casscf_csf_matrix.npy`) | `casscf/gradient/df.rs`, `casscf/gradient/files.rs` |
| `df_hessian` under `[casscf]` | `casscf_explicit_hessian.npy`, `casscf_hessian_metric_weight.npy`, `casscf_hessian_densities.npy`, `casscf_fock_derivative.npy`, `casscf_rhs_orbital.npy`, `casscf_rhs_ci.npy`, `casscf_hamiltonian_derivative.npy`, `casscf_field_connection.npy`; of a state average's root `casscf_rhs_theta.npy`, `casscf_root_rhs_orbital.npy`, `casscf_root_rhs_ci.npy`, `casscf_root_rhs_theta.npy`; with dynamic weights `casscf_roots_fock_derivative.npy`, `casscf_roots_rhs_orbital.npy`, `casscf_roots_rhs_ci.npy`, `casscf_roots_rhs_theta.npy`, `casscf_energy_derivative.npy`, `casscf_roots_z_rhs.npy`; beside a QD `[nevpt2]` `casscf_zeta_skeleton.npy`, `casscf_zeta_mixed.npy`, and under `CouplingPairs` `casscf_pair_<name>.npy`, a pair a row, for `explicit_hessian`, `hessian_metric_weight`, `hessian_densities`, `zeta_skeleton`, `zeta_mixed` and the root right-hand side at the pair's ρ, `root_rhs_orbital`, `root_rhs_ci`, `root_rhs_theta`, each at the pair's mix v at `[casscf] dynamic_weights_beta`, and there also `casscf_pair_z_g_x.npy`, a pair's z·G_s^x a row | no | C (`casscf_explicit_hessian.npy`, `casscf_field_connection.npy`, `casscf_zeta_skeleton.npy`); Fortran (the others) | `casscf/hessian/mod.rs` |
| `casscf_hessian_response` | `casscf_hessian_response.json`, `casscf_response_hessian.npy`, `casscf_lambda_orbital.npy`, `casscf_lambda_ci.npy`, `casscf_response_field.npy`; at a state average also `casscf_lambda_theta.npy`, `casscf_response_terms.npy` and `casscf_response_field_terms.npy`; with dynamic weights also `casscf_g_lambda.npy`, and under `CouplingPairs` `casscf_pairs_h_lambda.npy` | no | C (`casscf_response_hessian.npy`, `casscf_response_field.npy`, `casscf_response_terms.npy`, `casscf_response_field_terms.npy`); Fortran (the λ stacks) | `casscf/hessian/response.rs`, `casscf/hessian/hessian_files.rs`, its `Record` |
| `df_cubic` under `[casscf]`, and beside `[nevpt2]` at the Lagrangian's relaxed density | `casscf_df_cubic_e3.npy` | no | C | `casscf/cubic/df_cubic.rs` |
| `casscf_cubic_response` | `casscf_cubic_response_e2.npy`, `casscf_cubic_response_e1.npy`, `casscf_cubic_response_e0.npy`; at a state average `casscf_cubic_response.json` | no | C | `casscf/cubic/response.rs`, `casscf/cubic/response/record.rs` |
| `cubic` under `[casscf]` | as `cubic`'s, `cubic.json` with `root`, `response_residual`, `residual_estimate`, `weights`, `response_products`, `phi` and `chi` | under `[casscf]` with `[cubic]` | as `cubic`'s | `casscf/cubic/sum.rs`, `cubic.rs` |
| `hessian` under `[casscf]` | `hessian.json`, `hessian.npy` | under `[casscf]` with `[hessian]` | Fortran (symmetric, so its rows' order too) | `casscf/hessian/sum.rs` |
| `nevpt2_hessian_response` | `nevpt2_hessian_response.json`, `nevpt2_hessian_parts.npy`; under `CouplingPairs` also `nevpt2_hessian_pair_z_terms.npy`, a pair a row, its `z_lx` then `z_third`, `nevpt2_hessian_pair_e_rho.npy`, a pair a row, its `cp`, `root_hessian` then `zeta`, and `nevpt2_hessian_pair_product.npy`, a pair a row, its `hvp`, `rotation_tau`, `rotation_kappa`, `koo_rows` then `degenerate`, and `nevpt2_hessian_couplings.npy`, a pair a row, its h^AB_PQ symmetrized, at dynamic weights its two corrections in the sum; with `[casscf] dynamic_weights_beta` there also `nevpt2_hessian_pair_dynamic.npy`, a pair a row, its `dynamic_first` then `dynamic_second`, and `nevpt2_hessian_pair_p_dot.npy`, a pair a row, its ṗ along the coordinates, `k × n_roots` | no | C | `nevpt2/hessian/mod.rs`, `nevpt2/hessian/files.rs`, `request.rs`, `hab.rs` and `pairs_dw.rs` beside them |
| `nevpt2_hessian_skeleton` | `nevpt2_hessian_skeleton.npy`; under `CouplingPairs` also `nevpt2_hessian_skeleton_pairs.npy`, a pair a row | no | C | `nevpt2/hessian/skeleton.rs` |
| `nevpt2_cubic_skeleton` | `nevpt2_cubic_skeleton.npy` | no | C | `nevpt2/cubic/skeleton.rs` |
| `nevpt2_cubic_response` | `nevpt2_cubic_response.json`, `nevpt2_cubic_response_b.npy`, `nevpt2_cubic_response_zc.npy`, `nevpt2_cubic_response_z.npy`, `nevpt2_cubic_response_<part>.npy` for each of `cas`, `z_terms`, `skeleton_second`, `rotation`, `product`, `koo_rows`, `multiplier_z`, `multiplier_zc`, at a QD state `e_rho_2`, `e_rho_1` and `e_rho_0` in `cas`' place, `zeta_hessian` and `zeta_third` (at dynamic weights `dynamic_cross` and `dynamic_third`) | no | C | `nevpt2/cubic/response.rs`, its `Report` |
| `nevpt2_eigenvector_response` | `nevpt2_eigenvector_response.json`, `nevpt2_eigenvector_response.npy`, `nevpt2_couplings.npy`; under `coupling_pairs` also `nevpt2_pair_<name>.npy`, a pair a row, for `z`, `z_ci`, `z_core`, `zeta`, `theta`, `h_bar`, `lambda`, `x`, `densities`, `three_center`, `w_pq`, and at `[casscf] dynamic_weights_beta` `nevpt2_pair_weights.npy`, a pair's mix v, a then p, `pairs × 3 × n`, and under `every_pair` too `nevpt2_state_weights.npy`, each state's (Q, Q), `n × 3 × n` | no | C | `nevpt2/hessian/eigenvector.rs`, `eigenvector/weights.rs` beside it |
| `hessian` under `[nevpt2]` | `hessian.json`, `hessian.npy` | under `[nevpt2]` with `[hessian]` | Fortran (symmetric, so its rows' order too) | `nevpt2/hessian/sum.rs`, `nevpt2/hessian/files.rs` |
| `gradient` under `[casscf]` | `gradient.json`, `gradient.npy` | yes | C; of several `[gradient] roots` `gradient.npy` `k × n_atom × 3`, the states leading in their order, the record their `roots` and each state's field a list, a load at other `roots` refused | `casscf/gradient/sum.rs`, `casscf/gradient/record.rs` |
| `nac` under `[casscf]` | `nac.json`, `nac.npy` | under `[casscf]` with `[nac]` | C | `casscf/gradient/nac.rs` |
| `nac` under `[nevpt2]` | `nac.json`, `nac.npy` | beside `[nevpt2] quasi_degenerate` with `[nac]` | C | `nevpt2/nac.rs` |
| `nac` under `[caspt2]` | `nac.json`, `nac.npy` | beside `[caspt2] multistate = "xms"` with `[nac]` | C | `caspt2/nac.rs` |
| `mo_store` | `mo_store_oo.npy`, `mo_store_vo.npy`, `mo_store_vv.npy` | no | Fortran | `mo_store.rs` |

- **Each `.npy` is in the order its `Output` holds it**, the table's
  column: Fortran order, written by `fb_io::npy::write_npy`, for the
  matrices the linear algebra holds column-major; C order, by
  `write_npy_c`, for B and for the gradient's and Hessian's terms, whose
  `Output`s hold them row by row. The header says which, so a reader such
  as `numpy.load` gets the array either way.
- **A load reads from the JSON only the fields its `Output` holds**;
  doubles are written in shortest round-trip form, so they come back
  exact. Report-only fields (`terms`, `cphf`, `frequencies`, `intensities`, `dipole_derivative`) stay in the
  JSON and are never read back.
- **One listing in the code beside this table**: `fb_steps`' `write`
  module doc lists every file a step names, beside the run's record, with
  when it is written and what it holds.
- **Open shells keep the closed shell's shapes.** The open shell is ROHF:
  one C, one ε. `n_alpha` and `n_beta` in `scf.json` give the column
  classes: doubly occupied, singly occupied, virtual. A UHF, if it comes,
  takes file names of its own (`orbitals_alpha.npy`, `orbitals_beta.npy`,
  …), so these files never change shape.

### B's layout

`b.npy` is `n_aux × n_col` float64 in C order: row Q, then the packed pair
column. It is the host slab's bytes as they are. `n_col` is the
*unscreened* count of spherical pair columns, each shell pair's block
once; a pair the Schwarz screen dropped is a zero column. So the shape
depends on the two basis sets alone, not on `schwarz_threshold`, the card
count or `mem_per_gpu`.

**The slab is whole whenever B touches the disk.** Without `[eri] write`
or `load` the host never holds a GPU's own columns of its resident rows:
on one GPU the build places them on the device alone and the slab is
charged past them, and on several the first pass gives their pages back.
With either key the slab is charged whole on any GPU count, the build
places nothing on the device, every row going down to the slab as the
rows that stream do, and nothing is given back, so B is written from the
slab as it is and a load reads it there. **The disk path is the same on
every GPU count:** a build with either key and a load leave one state, no
GPU holding a column of its resident rows, and the first reader fills
every column of them from the slab, the same code on 1, 2, 4 or 8 GPUs.
The cost is the resident rows' own columns crossing the bus down once in
the build and up once in that fill. That is the
ERI's exception to a load's budget being a running step's: a plan with
either key charges the host all of B (both precisions with the fp32
copy), one with neither only what it holds without them. The write and the load
budget alike.

### The conventional slabs' layout

`g.npy` and `x.npy` are each a slab's packed rows as float64, one
dimension, `n_pp (n_pp + 1) / 2` long, `n_pp = n_ao (n_ao + 1) / 2`: row
`r`'s `r + 1` elements at `r (r + 1) / 2`, the lower triangle over packed
spherical AO pairs ([`conventional_eri.md`](conventional_eri.md), "The
layout"). It is the host slab's bytes as they are. The shape is the
orbital basis's alone, not `schwarz_threshold`'s (a dropped task leaves
its elements as the other passes wrote them), the card count's or
`mem_per_gpu`'s. Which files there are is the occupations': `x.npy` is
written and read exactly when the plan holds `X`, an open shell, so a
load into an open shell from a directory without `x.npy` is refused at
setup, naming the file, and a closed shell's load reads `g.npy` alone.

**The slabs are whole whenever they touch the disk**, as B is. With
`[eri] write` or `load` each slab is charged whole on any GPU count and
nothing is given back. The build builds the resident rows on their GPUs
as it does without the keys, then downloads them into their places on
the host, so the files are the slabs as they lie; a load reads them into
the host rows and uploads each GPU's resident rows from there. A build
with either key and a load leave one state, the same doubles on the host
and on each GPU, so a pass after a load gives the J and K of the build
that wrote the files to the last bit on the same GPUs. The cost is the
resident rows crossing the bus once, down after the build or up in the
load.

## Writing

- **At the end of each step, blocking it.** A finished step means the
  files it writes are complete. Writes do not wait for the end of the
  run, and survive a later step's failure.
- **Each file is written under a temporary name, then renamed**, so a name
  never points at a half-written file. A step killed between two of its
  files leaves part of its set, and a load of it is refused at setup for
  the missing file.
- **No fsync.** The target is a killed process, not a power loss.
- **From host bytes the step already has, where it has them**: the host
  copies of the host-built steps, the SCF's host copies of C and ε. An
  array that lives only on a GPU is downloaded when the step writes, and
  only then: the orthogonalizer's X, an open shell's Fock matrix, the
  guess's D from orbitals. A JSON record is built from the `Output` and
  the dimensions, never handed from the body to the write.
- **By the step's `write`, after its body** ([`step.md`](step.md),
  "compute, load and write"): the wrapper calls it where the step writes
  and its `compute` or `load` did not fail, so a failed step writes
  nothing. A step declares its files as one list (`Entry::files`, a
  `File` each: a host array, a device array, a JSON record) and its
  `write` is the generic one of `steps/src/files.rs`, which writes each
  host array as it is held and downloads a device array through the
  step's pinned staging, gpu0's copy of it, or, for an array held as
  its columns on gpu0 (`File::device_columns`: a QD coupling's d^CAS and
  d^PT2 multipliers), each column into its place, one after another, or,
  for an array held as runs (`File::rows`: NEVPT2's Λ, its leading rows
  on gpu0 and the rest on the host), each run in turn, a device run a row
  at a time; a load uploads them the same way back (#4389). The ERI's `write` is its own over its list
  (`files::own`), each slab from its host rows as they lie.
- **B is written from the host slab**, and the conventional slabs from
  theirs, in one sequential write a file at the end of the ERI's run. With `[eri] write` the slab is whole ("B's layout"):
  the build places nothing on the device and lands every row on the host,
  on any GPU count, and no pass gives a page back, so nothing streams and
  nothing is copied for the write. The conventional slabs' resident rows
  are downloaded into theirs once built ("The conventional slabs'
  layout").

## Loading

- **All or nothing.** A loading step needs every one of its files, or
  setup refuses. It refuses too the load of a step with no files, and one
  whose arrays that no file holds a later step reads.
- **A record without a field its `Output` holds is refused**,
  `InvalidConfig` naming the file and the field: a run from before the
  field was added is run again, unless the record's type gives the field's
  absence a meaning.
- **The step's `load` does the load**, in place of its `compute`, which
  the wrapper picks where the step loads, filling the same buffers the
  work fills: the generic one of `steps/src/files.rs`, reading each file
  of its list into the part of the `Output` it holds, but where the step
  rebuilds a part, as the host-built steps upload theirs and the SCF
  rebuilds D after the generic load; the ERI's `load` is its manager's,
  reading each file of its list into its slab. A host step's square file
  is read into its packed staging as the build fills it, with no square
  copy unless the step writes ("Rules that change"). A step never asks
  the run whether it loads (`Config::loads`, `Shared::loads`): its setup
  refusals of a load beside another key read the `load` key of its own
  table, or of another step's, from the options
  (`shared.options::<S>().load`), as the MP2 steps', `cubic`'s and the
  DF-RHF gradient's and Hessian's do.
- **A loaded `Output` equals the one that ran, field for field.** The one
  exception is a step's timing meter, which is zero: it measures this
  execution.
- **What a load rebuilds** is what the files leave out: the SCF's D, one
  matrix product from C on gpu0 by the routine the loop uses; the ERI's
  fp32 copy, recast from `b.npy`; and the cheap work the ERI's build did
  beside B, the metric's factor on each GPU and the gather weights. The
  first J/K call fills the resident rows as after a build with B on disk,
  every column from the slab, on any GPU count ("B's layout"). The
  conventional slabs need nothing rebuilt: the load uploads each GPU's
  resident rows from the slabs it read ("The conventional slabs'
  layout").
- **Size check only**, and for the SCF `n_alpha` and `n_beta` against the
  config. Users may load bad data: a config changed between the two runs
  loads stale products. A changed `schwarz_threshold` is one such case the
  size check cannot see: B's shape is the same, and the gradient forms its
  screen again at the current threshold.
- **A load beside the solve it was made at.** The sign of an orbital, of
  a CI vector or of a root, and the rotation of a degenerate set, are one
  solve's own: the same step solved again need not repeat them, and arrays
  of the two solves read together give a wrong result with no error. A
  step whose files are in such signs names the steps that set them, its
  `Entry::gauge`, and setup refuses its load beside one of those that does
  not load, `InvalidConfig` naming both tables and the key to set:
  - on `[scf]`: `[mo_store]`; `[mp2_pairs]`, `[mp2_density]`,
    `[mp2_lagrangian]` and `[mp2_hessian_amplitudes]`; `[ccsd]`,
    `[ccsd_lambda]`, `[ccsd_density]`, `[ccsd_response]` and
    `[ccsd_hessian_amplitudes]`; `[eom]`, and `[eom_left]`, which needs
    `[eom] load` too;
  - on `[casscf]`: `[casscf_response]`, `[nevpt2_response]` and
    `[caspt2_response]`; `[df_hessian]` and `[casscf_hessian_response]`;
    `[nevpt2_eigenvector_response]`;
  - by the plan, where the load alone is right in others: on `[scf]`, the
    SCF's `[df_gradient]` under `[hessian]` or `[cubic]` and
    `[scf.response]` under `[mp2]`, `[ccsd]` or `[cubic]`, and either
    where it writes; on `[casscf]`, beside a QD `[nevpt2]`,
    `[df_gradient]` with `[nac]`, `[one_electron_gradient]` with `[nac]`
    and `[gradient]`, and `[nevpt2_hessian_skeleton]` under `[cubic]`.

  A load whose own result is all the plan uses, `[ccsd]`'s for its energy
  or `[mp2_pairs]`' for MP2's, is refused as the rest are: setup has no
  list of which step reads which array, and a loaded step that writes, as
  `ccsd` does by default, would leave its files beside another solve's
  orbitals.
- **A loaded SCF is a converged one.** An SCF that does not converge is an
  error, so its step never finishes and writes nothing.
- **First execute only.** When a plan is executed again (`Run::replay`),
  a loading step runs. The binary executes once.
- **`mem_budget` does not change.** A loading step is budgeted as if it
  ran, so the plan can always run it on a later execute. The ERI is the
  one exception: with `load` (or `write`) its host slab is whole ("B's
  layout"), so its heap is all of B where a plan with neither holds
  less. The cost: a load-only run reserves, and `--budget-only` reports,
  memory it does not use.
- **The plan does not change.** A loaded step's upstream is still planned
  and still runs or loads.

### Resuming a killed run

There is no restart key. Point `input` at the killed run's directory and
set `load = true` on the steps that finished; its stdout and its files say
which. From a default run that is at most four steps: the SCF, the
localization, the gradient and the Hessian. A killed SCF is rerun from the
guess.

## The guess's paths

| Path | Spelling | Reads |
|---|---|---|
| Baked-in SAD stamp | `type = "sad"` (default), basis resolved by name | compiled-in data |
| Computed atomic SCF | `type = "sad"`, basis read from a path | nothing |
| MOs provided | `type = "orbitals"` | `orbitals.npy` from `input` |
| Loaded | `load = true` | `guess.npy` from `input` |

- The first three are ways the guess *runs*; the fourth is its load, the
  same as every step's. `load = true` beside a spelled `type` is refused.
- The first two are not a user choice: how the basis was resolved picks
  between them.
- **`orbitals` seeds an SCF from an earlier run's**: a tighter
  convergence, a changed option, a nearby geometry. It is the one place a
  step reads another step's file.
- The guess's `Output` is one spinless density on gpu0, which the SCF
  factors by an eigensolve on its first pass; from orbitals, an open
  shell's adds C (below).
- **From orbitals, D is formed on gpu0** by the SCF's own routine, from
  C's first `n_alpha` and `n_beta` columns, the occupations the current
  config's. The guess's budget and lock therefore depend on `type`.
- **The orbitals are carried into this run's overlap first**, by the
  CASSCF start's routine ("The CASSCF's start", below), its blocks the
  doubly occupied, the singly occupied and the virtual orbitals: each
  with the blocks before it projected out and orthonormalized by Löwdin,
  the orthonormal set nearest the file's, so a file from a nearby
  geometry in the same basis seeds the SCF there, as an MD step's SCF
  starts from the last step's, and D holds this run's electron count. At
  the file's own geometry the carry is the identity to rounding. Another
  basis is not carried, and the size check refuses its other `n_ao`. The
  guess reads the overlap step for it, on every path.
- **An open shell seeded from orbitals starts from C**, as a replay of
  the SCF starts from its own: its first pass is C's two spins', not the
  spinless D's factor. The SCF splits a spinless guess evenly,
  `Da = Db = D/2` (as for SAD), which empties the open-shell projector of
  the first Roothaan matrix and throws the converged spin split away: the
  water cation in cc-pVDZ, reseeded from its own orbitals, took 12 builds
  through the spinless hand-over, the same as from SAD, and takes 2 from
  C, measured in one process (#2264; water's closed shell 2 either way).
  The SAD path, a loaded guess and the closed shell are unchanged.
- **There is no `from` key**: an external density is loaded as
  `guess.npy`, and `from` is refused as any unknown key is.

## The CASSCF's start

`[casscf] start = "input"` starts the loop from an earlier run's
`casscf_orbitals.npy` and `casscf_ci.npy`, read from `input`: a tighter
convergence, more roots' weights changed, a restart. It is a start, not a
load: the loop runs from it, and the step writes its own files.

- **The orbitals take the SCF's place in the selection**: `active` and
  the core index the file's columns. Left out, `active` is the frontier,
  which over a CASSCF's own file is its core and active columns as they
  were, so the CI carries over too: the same determinant space in the
  same orbital order, its vectors the first CI's guess. From its own files
  a run starts converged, and stops in the loop's fewest macro
  iterations, two.
- **Size check only**, as a load's: the orbitals `n_ao × n_ao` and the CI
  `dim × nroots` at this config's space.
- **The orbitals are carried into this run's overlap**, so a file from
  another geometry in the same basis starts the loop there, as a
  dynamics step starts from the last one's: in the space's order, the
  core, the active orbitals and the virtuals each have the blocks before
  them projected out, B − P (Pᵀ S B), and are orthonormalized by Löwdin,
  B (Bᵀ S B)^(-1/2), the C++ tree's carry with the core and the active
  orbitals apart. Each block is the orthonormal set nearest the file's,
  so each spans what it spanned and the CI vectors stay the first CI's
  guess; at the file's own geometry Bᵀ S B is the identity to rounding
  and the orbitals are unchanged. Another basis is not carried: there is
  no mixed overlap, and the size check refuses its other `n_ao`.
- **Refusals at setup**, each a config error naming `[casscf] start =
  "input"`: no `input`, either file missing or of another shape, and
  `load = true` beside it.
- **The last runs' orbitals are extrapolated**, a dynamics step's start:
  `[casscf] earlier_input` names the run before `input`'s, or an array of
  up to three, the later first, and the loop starts from
  C = orth(Σ_j w_j C_j′) in this run's S, C₁ `input`'s orbitals, C₂ the
  run's before it, w_j = (−1)^(j+1) C(p, j) over p points: 2 C₁′ − C₂′,
  3 C₁′ − 3 C₂′ + C₃′ or 4 C₁′ − 6 C₂′ + 4 C₃′ − C₄′, the polynomial
  through them one step on. The points are to be the last consecutive
  steps, one time step apart, the newest first; nothing checks their order
  or spacing. The loop converges from others too, to the same `conv_tol`
  and `conv_tol_grad`, but in more iterations or, since the energy has
  more than one minimum in the orbitals, to another solution, as from any
  other start. The frame is F, C₁ carried as above. Each C_k is
  rotated into it by its MO overlap U_k = C_kᵀ S F: the core and the
  virtuals by the polar factor of their block of U_k, since a rotation
  within either is redundant, and the active orbitals by the permutation
  and signs of each of F's largest |U_k|, so `input`'s CI, in F's order,
  stays the first CI's guess. The sum is carried into S as F was. Over
  two points the CI is `input`'s, not extrapolated. Refused at setup, a
  config error naming the key and both files: without `start = "input"`,
  a fourth directory, and one with its orbitals missing, or with its
  orbitals, CI or `casscf.json`, where it holds them, of another basis,
  space or roots than `input`'s.
- **Over three or four points the active orbitals are turned back to the
  last step's**, by the polar factor of X_aᵀ S F_a, X the sum carried. A
  macro iteration has no rotation among them, so the next answer inherits
  a start's turn and a higher order's extrapolation makes it grow, as the
  cube of the step count over four points. The turn left, the norm of
  that overlap's antisymmetric part, is read back, and over 1e-5 radians
  the fit is not used (below). The CI is then Σ_j w_j c_j too, every
  root's c_j at the sign of its overlap with `input`'s, its file required
  of each run; where a run's active orbitals are not F's in order and
  sign its CI is over other determinants, and the guess is `input`'s
  alone, in one line of the log.
- **A point the fit cannot use is left out with every older one**, and the
  newer ones are fitted at their own count's weights, down to `input`
  alone: a file on one of whose active orbitals two of F's have their
  largest |U_k|, and, the oldest going, a sum whose active orbitals'
  turn is not determined (a direction orthogonal to F's) or not undone.
  One warning names its directory and why. The response's columns still
  read it. Only `input` itself stops the step.
- **A carried record holds the space**: where `input` holds a
  `casscf.json`, the step refuses, where it starts and before it reads
  the files, a config error naming `[casscf] start = "input"`, a record
  whose `ncas`, `nelecas` or `n_core` is not this config's space's, as a
  load's record is held when it reads it. The file's columns and CI are
  that space's, and a changed one can keep the CI's shape (CAS(6, 4) and
  CAS(2, 4) of a singlet both have 16 determinants). Beside the record
  the file is in its space's order, so an `active` naming other than its
  active columns `[n_core, n_core + ncas)` is refused the same way,
  naming those columns and the key: the SCF's list over it puts the
  file's virtuals in the active space under its CI. A start without the
  record, orbitals and CI made elsewhere, is held to the size check
  alone.
- The SCF still runs, but the selection reads nothing of it: the
  electron counts are the config's charge and multiplicity's, and the
  core is the file's `(N − nelecas) / 2` lowest columns not active, by
  their order there.

`[casci] start = "input"` takes the same `casscf_orbitals.npy` from
`input` in place of the SCF's orbitals, and no CI, which the CASCI solves
from its own guesses: a CASCI at a `[casscf]` run's orbitals, more roots
at the state average's orbitals among them. The selection, the size check
and the refusals are the CASSCF start's, each naming `[casci] start =
"input"`; from a CASSCF's own file with its space, its roots are the
CASSCF's.
`[rasscf] start = "input"` is the CASSCF's start over a restricted
space, from a `[rasscf]` run's `rasscf_orbitals.npy` and `rasscf_ci.npy`:
the selection, the carry, the size check (the CI `dim × nroots`, `dim`
the space's determinants) and the refusals are the CASSCF start's, each
naming `[rasscf] start = "input"`. A `rasscf.json` in `input` is read at
setup, before anything is allocated: another `ras`, `nelecas` or core is
refused, and so is an `active` naming other columns than the file's
active ones. Other limits (`min_holes`, `max_holes`, `max_electrons`) or
`nroots` take the orbitals and no CI, whose shape a changed limit can
keep.
`[rasci] start = "input"` takes a `[rasscf]` run's `rasscf_orbitals.npy`
the way `[casci]`'s takes `casscf_orbitals.npy`, its refusals naming
`[rasci] start = "input"`. With `transition_dipoles = true` it takes
`rasscf_ci.npy` and `rasscf.json` too, held to its `ras`, `active` and
`nelecas` ([`rasscf.md`](rasscf.md), "Transition dipoles").

## The round-trip tests

One round-trip test per step, every step, through one helper, with the
step's `write` on ([`testing.md`](testing.md), "The steps' tests"):

1. **Run** the calculation into a directory; keep the step's host bytes.
2. **Load** the step in a fresh plan with `input` set to that directory.
3. **Compare the step's `Output` bitwise** wherever it is read from a
   file. The two sides are one run's bytes and a read of the files that
   same run wrote, so no recomputation and no nondeterminism sits between
   them. What a load rebuilds (the SCF's D) is compared at the step's own
   bar.
4. **Compare one downstream product** at that step's own test bar, not
   bitwise, since a GPU step recomputes it. This is what shows every
   reader is satisfied. A step nothing reads (`gradient`, `hessian`) has no
   such comparison: its round trip is the whole test.
5. **Check the refusals:** a missing file and a wrong shape are each a
   config error at setup, not a panic.

Two more cases. A chain, one run of three plans
(`steps/tests/device/write_device.rs`): a run writes the SCF, a second loads it
and writes the SCF's files, and a third loads from the second; the
third's SCF `Output` is the first's, bitwise where read from a file. And
the orbitals guess: an SCF seeded from a converged run's `orbitals.npy`
reaches the same energy in a few iterations.

## The tests' run directories

The steps' tests use the mechanism as a user resumes a run
([`testing.md`](testing.md), "The steps' tests"). Each reference case of a
downstream step has a run directory committed under
`steps/tests/data/runs/<case>/`, the output of the `fbf` binary
on `<case>.toml` beside it, written whole as a run writes it: the record
(`budget.txt`, `config.toml`, the xyz file, `timing.json`) and the files of
every step that writes by default, the SCF's, and of a downstream step
whose table the config spells past the SCF's with `write = true`, the
CCSD's amplitudes (`h2o_ccpvdz`, and `h2o_ccpvdz_fc` with oxygen's 1s
frozen, the same SCF) and the CASSCF's files (`h2co_ccpvdz_sa2`,
`h2co_skew_ccpvdz_sa3`, `h2o_skew_ccpvdz`'s CAS(4,4), `h8_ring_sto3g_sa3`
and `h2nb_sto3g_sa2`). A directory holds one downstream step's: a run
has one correlated method. `provenance.json` there names the command, the
card and the revision. Each config is the
reference's geometry, charge, multiplicity and sets, the SCF at the tight
tolerances the references take; PySCF's orbitals are no source, its
built-in contractions differing from the tree's documents.

A case loads from it: `input` the directory and `load = true` on every
step upstream of the one tested whose files it holds. A load reads sizes
alone ("Loading"), so the directory is guarded: an SCF over its config
seeded from its `orbitals.npy` (`[guess] type = "orbitals"`) has a first
build's residual within ten times the config's `commutator_tolerance` and
converges to the energy in its `scf.json`, at 1e-9 Eh, or the guard fails
naming the command; where it holds the CCSD's amplitudes,
the CCSD iterated afresh from that SCF ends within 1e-9 Eh of
`ccsd.json`'s energy and 1e-8 of each amplitude, or the guard fails the
same way; where it holds the CASSCF's, the CASSCF restarted from its
`casscf_orbitals.npy` and `casscf_ci.npy` ("The CASSCF's start") in the
seeded SCF's run takes at most 2 macro iterations to within 1e-9 Eh of
`casscf.json`'s energy, its CI vectors within 1e-9 of the file's, each
root up to its sign, or the guard fails the same way. The ERI writes nothing there: `b.npy` is
the largest file of a run and its load changes the host slab's budget
("B's layout").

## Rules that change

What this design changed in the rules before it.

- **Every step implements load and names its files.** The `Entry` trait's
  files have no default and `plan` adds only a step that implements it,
  and `flow::Step`'s `load` and `write` have none either, so a step
  without them does not compile.
- **A step writes its files at its end and may read them from disk**, in
  its `write` and its `load`. The rule that no step allocates or waits on
  the disk for its products is retired: `Run::write` writes the run's
  record alone, `timing.json`.
- **`host_copy` exists for a step that writes its files**, no longer for
  the calculation alone, nor for a load. A load that does not write reads
  into the buffer the build fills: the overlap, the core Hamiltonian and
  the metric stream their square file's lower triangle straight into
  their packed pinned staging (`fb_io::npy::read_npy_lower_into`), with
  no `n²` heap copy. A load that writes reads into the copy, so it writes
  the bytes it read.
  `steps/tests/device/write_device.rs` holds the record and the chain;
  `steps/tests/host/write_host.rs` holds the output directory with no device:
  the keys, setup's refusals, and no directory from a failed setup or a
  dry budget.

## Postponed

- **A restart key** that loads every step whose files are in `input`, and
  a key that turns on every step's `write`. Both are sugar.
- **Hard-linking loaded files** into `output` instead of writing them
  again. It only pays for B.
- **Files beyond the rule**: T and V apart, the SCF's density, B's fp32
  copy, a pair map for B (so another code can unpack it without knowing
  the class order), and the raw (mn|P).
- **Per-iteration orbitals**, and with them resuming inside a killed SCF.
- **Replayed plans** (geometry optimisation, AIMD): a subdirectory per
  iteration, `<output>/<iter>`, and a write interval. Nothing replays yet,
  and nothing above blocks it: a step writes to the directory its execute
  was given.
- **Validation beyond size**: geometry, basis and convergence tokens.
- **Dropping a loaded step's upstream from the plan**, and a budget that
  charges a loading step less.
- **UHF and correlated methods past MP2**: the same mechanism is meant to
  extend to them; none is designed here.

## The C++ tree

`cpp-final:src/pipeline/step` had `LoadableStep`, a static `load(path,
View<...>)` returning the step's product; `[table] from = "..."` with no
other key beside it; the pipeline planned a loaded step by `load`'s
inputs, so its upstream dropped out. Three steps had it: xyz, guess and
hessian.
