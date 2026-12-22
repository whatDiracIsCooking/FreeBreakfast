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
kind ([`step.md`](step.md), "Targets and intermediates").

## Config

| Key | Where | Meaning |
|---|---|---|
| `input` | top level | The one directory every loading step reads from. Relative to the config's directory |
| `output` | top level | The one directory every step writes to. Default `fbf_output`, relative to the config's directory. The command line has no override |
| `load` | each step's table | False by default. True: read this step's files from `input` instead of doing the work |
| `write` | each step's table | Whether the step writes its files. The default is the step's own ("What is written", below) |
| `type` | `[guess]` | `"sad"` (default) or `"orbitals"` ("The guess's paths", below) |
| `start` | `[casscf]`, `[rasscf]` | `"scf"` (default) or `"input"` ("The CASSCF's start", below) |

- **The tables are the request; there is no `calculation` key**, and one
  is refused by name at its line, naming the tables that replace its value
  (`docs/step.md`, "Tables"). A method table, `[scf]` or `[mp2]`,
  requests its method's energy, the top of the chain they form the run's
  method; `[gradient]`, `[hessian]`, `[cubic]` and `[multipoles]` request
  the property of the run's method, under `[mp2]` MP2's (`[multipoles]`
  there the MP2 relaxed density's moments, which plan its relaxed
  density's chain); `[scf.localization]` and `[scf.stability]` request
  their bound steps. The plan is the requests' closure over `Reads`. With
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
  `[scf.response_hessian]` (`response_hessian`'s),
  `[one_electron_cubic]`, `[df_cubic]`, `[cubic_response]`, `[mp2_pairs]`, `[mp2_density]`,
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
  (`gradient`, `hessian`, `cubic`, `multipoles`) and for a bound step (`localization`, `stability`); and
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
so a load neither needs it nor reads it. Names are fixed by the step,
which is why a load needs no path.

| Step | Files | Writes by default | `.npy` order | Notes |
|---|---|---|---|---|
| `overlap` | `overlap.npy` | no | Fortran | S, square `n_ao × n_ao` |
| `core_hamiltonian` | `core_hamiltonian.npy` | no | Fortran | H, which is what the `Output` holds. T and V are not written separately |
| `guess` | `guess.npy` | no | Fortran | D, the guess's density, square `n_ao × n_ao` |
| `orthogonalizer` | `orthogonalizer.npy` | no | Fortran | X. It lives on gpu0 alone, so it is downloaded when the step writes |
| `metric` | `metric.npy` | no | Fortran | (P\|Q). One file; a load uploads it to every GPU |
| `eri` | `b.npy`; with `[eri] mode = "conventional"` `g.npy` and, for an open shell, `x.npy` | no | C | Layout below ("B's layout", "The conventional slabs' layout"). B is the fitted tensor's name in the literature, the one symbol among the names, and `G` and `X` the conventional slabs' ([`conventional_eri.md`](conventional_eri.md), "The tensors"). With `write` or `load` the host slab is whole, which changes the budget |
| `scf` | `scf.json`, `orbitals.npy`, `orbital_energies.npy`; an open shell also `fock.npy` | yes | Fortran | C, `n_ao × n_ao`; ε, `n_ao`. `scf.json` holds `energy`, `residual`, `iterations`, `converged`, `fp32_iterations`, `guess_rank`, `n_alpha` and `n_beta`, `follows` (`[scf] follow_instability`'s), `macro_iterations` (TRAH's), `jk_passes` (the run's J/K passes) and `follow_unconverged` (whether a follow's Davidson did not converge, the solution's stability unchecked), all of which a load reads, the last four 0, empty or false when absent. The density is not written: a load rebuilds it from C. The open shell's effective Fock matrix, `n_ao × n_ao`, cannot be rebuilt without a J/K pass, so it is a file |
| `localization` | `localization.json`, `localized_orbitals.npy`, `localization.molden` | yes | Fortran | `C_local`, `n_ao × n_alpha`. `localization.json` holds `mode` and `exponent`, a report's, and `functional_before`, `functional_after`, `sweeps` and `orbital_energies`, each localized orbital's `⟨i\|F\|i⟩` in `C_local`'s order, which a load reads. `localization.molden` is a report, the localized orbitals as Molden text (`fb_io::molden`) at occupation 2, an open shell's singly occupied at 1, each at its energy, then the SCF's canonical virtuals at occupation 0, each at its ε, as the C++ step wrote them, over the run's atoms and basis; never read back. The `Output` holds the virtuals where the step writes, copied from the SCF's host copy after the sweeps or the load: a load rebuilds them from the SCF it reads, so they are in no file of the step's, and a loaded step's file is the run's bytes through the localized orbitals, then the loading run's SCF's virtuals. Under `livvo = true`, `localization.json` also holds a `livvo` object, the LIVVOs' four fields, `orbitals`, their coefficients `n_ao × v` in Fortran order, `valence_character`, each canonical virtual's `t_val` in the SCF's order, and `populations`, each LIVVO's IAO population on each atom by angular momentum (`v` rows of `n_atom` rows of s, p, d, f), which a load reads (a record without them refused), and `bonds`, each LIVVO's `kind` (`"sigma"` or `"pi"`) and `centers` (`atom`, `population`, `character`), the C++ step's reading of the populations, a report's: `v`, MINAO's count less `n_alpha`, is no dimension setup knows, so no `.npy` whose shape it could check; and `localization_livvo.molden`, the LIVVOs at occupation 0, a report |
| `stability` | `stability.json` | yes | none | `kind`, `[scf.stability] kind`'s name, and an object for each kind it checks, `singlet` (RHF → RHF, at an open shell ROHF → ROHF) and `triplet` (RHF → UHF, at an open shell ROHF → UHF), each holding `eigenvalues` and `residuals`, `[scf.stability] roots` each, the lowest eigenvalues of that orbital Hessian, ascending, and each pair's residual norm, `iterations` and `passes`, all of which a load reads, and `stable`; the top level's `stable` (every check's) and `tolerance` are a report's. A few numbers, not an array a run carries on, so no `.npy`; a load refuses a record of another `kind` or `roots` |
| `multipoles` | `multipoles.json`; with `[multipoles] moment_matrices` also `moment_matrices.npy` | yes | C (`moment_matrices.npy`) | `origin` (bohr) and `max_order`, which a load holds to `[multipoles]`'s and refuses otherwise, and the record of the run's method's density, keyed by the method, `scf` the SCF's total density's: an object per order through `max_order`, `dipole`, `quadrupole` and `octupole`, each with its `components` (`"x"`, `"xy"`, …, lexicographic, `fb_integrals_host::r_moment::components`' order) and its `electronic`, `nuclear` and `total` parts in atomic units, raw Cartesian, one number a component, which a load reads; and `traceless_quadrupole`, Buckingham's form of the total, a report's. Under `[mp2]` it holds `mp2` alone, the same record of the MP2 relaxed density `D + P_AO` ([`mp2_gradient.md`](mp2_gradient.md), "The Z-vector"), which a load there reads and refuses the file without; under `[scf]` it holds `scf` alone (a flat property reports the run's method, [`step.md`](step.md), "The spelling"). At most 19 numbers a part, so no `.npy` for them. `moment_matrices.npy`, under `[multipoles] moment_matrices` (default false, refused beside `write = false`), is the moment matrices `⟨μ| (r − O)^e |ν⟩` behind the electronic parts, `components × n_ao × n_ao` in C order, the components of each order through `max_order` in turn in the record's order (19 at the octupole), so that `−Σ_μν D_μν M^e_μν` is any density's electronic part about the same `origin`: a report's, which a load does not read and builds again on the host, so a loaded step writes it too. The kept matrices are the `Output`'s, on the heap, in place of the step's scratch. The step is a host step after the SCF, read under any run's method and refused with no method table; `max_order` is 1 to 3 (default 3) and `origin` finite (default `[0, 0, 0]`) |
| `densities` | `density.npy`, `energy_weighted_density.npy` | no | Fortran | D and W, the method's density and energy-weighted density ([`derivatives.md`](derivatives.md), "Two slots"), each square `n_ao × n_ao`, from the host copies; a load uploads them to gpu0 as a run does |
| `one_electron_gradient` | `kinetic_gradient.npy`, `potential_gradient.npy`, `overlap_gradient.npy`, `nuclear_repulsion_gradient.npy` | no | C | The four terms, each `n_atom × 3` in C order, the atoms by the axes as the `Output` holds them |
| `df_gradient` | `df_gradient.json`, `three_center_gradient.npy`, `metric_weight.npy`, `fitted_pairs.npy` | no | C (`three_center_gradient.npy`); Fortran (`metric_weight.npy`, `fitted_pairs.npy`) | The pass's three-center term, `n_atom × 3`; the metric weight W, `n_aux × n_aux`; the fitted occupied pairs, `n_aux × n_occ × n_occ`, which the Hessian reads. `df_gradient.json` holds `aux_batch_width`, which a load reads. Under `[gradient] terms` the pass holds Coulomb's first two alone, so a write beside the key is refused at setup (a later load would read them as the fused ones), and a load beside it too: exchange's are in no file |
| `gradient` | `gradient.json`, `gradient.npy` | yes | C | The gradient of the run's method, `Gradient<Scf>`, `Gradient<Mp2>` or `Gradient<Ccsd>` (the CASSCF's below, `gradient` under `[casscf]`; [`derivatives.md`](derivatives.md), "The property steps"): `gradient.npy` is `n_atom × 3`. A load reads `residual`, the SCF's, from `gradient.json`, and the run's method's hook's fields, which it requires, a record without one refused: MP2's `response_residual`, the Z-vector's, and CCSD's `lambda_update`, Λ's last update, and `response_residual`; `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's. A load beside `[gradient] terms` is refused |
| `one_electron_hessian` | `kinetic_hessian.npy`, `potential_hessian.npy`, `overlap_hessian.npy`, `nuclear_repulsion_hessian.npy` | no | C | The four terms, each `3 n_atom × 3 n_atom` in C order, element `(x, y)` at `x 3 n_atom + y` as the `Output` holds it, at the method's D and W (under `[mp2]` D_rel) |
| `hessian_shell` | `hessian_shell_overlap.npy`, `hessian_shell_kinetic.npy`, `hessian_shell_potential.npy`, `hessian_shell_overlap_first.npy`, `hessian_shell_kinetic_first.npy`, `hessian_shell_potential_first.npy`, `hessian_shell_metric_first.npy` | no | one axis | The one-electron second derivatives' stores, S's, T's and V's, then their first derivatives' and M¹'s by aux shell pair (`fb_integrals_host::df_metric_hessian::metric_first_into`), each one-dimensional in the layout `fb_integrals_host::hessian_store::HessianLayout` lays out ([`hessian.md`](hessian.md), "The one-electron store"). The layout is not written: a load lays it out again from the basis and the geometry at the same threshold, and setup holds each file to its length |
| `df_hessian` | `three_center_hessian.npy`, `coulomb_cross_hessian.npy`, `exchange_cross_hessian.npy` | no | C | The explicit pass's three-center term and the two cross terms, each `3 n_atom × 3 n_atom` in C order. Under `[hessian] terms` the three-center term is Coulomb's alone, exchange's apart, so a write beside the key is refused at setup (a later load would read it as the fused one), and a load beside it too. Under `[mp2]` the same three over MP2's explicit pass and cross sides; a load of MP2's `df_gradient` beside the step when it does not load is refused, the sides it keeps for the step being in no file |
| `hessian` | `hessian.json`, `hessian.npy` | yes | Fortran (symmetric, so its rows' order too) | `hessian.npy` is `3 n_atom × 3 n_atom`. A load reads `asymmetry`, `sum_rule` and `gradient_max_abs` from `hessian.json`; `cphf`, `frequencies`, `intensities`, `dipole_derivative`, `polarizability` (three rows of three, bohr³, `hessian_response`'s), `terms` and, under `[scf.response] moment_derivatives` of 2 or 3, `quadrupole_derivative` and `octupole_derivative` (`3 n_atom` rows of six and ten, raw Cartesian about the origin, atomic units; absent at the default 1) are a report's: a loaded step takes the CPHF's record, U, the moments' response terms and the polarizability from `hessian_response`, which still runs, forms the moments' derivatives and runs the harmonic analysis again on the total it read. A load beside `[hessian] terms` is refused |
| `one_electron_cubic` | `kinetic_cubic.npy`, `potential_cubic.npy`, `overlap_cubic.npy`, `nuclear_repulsion_cubic.npy`, `kinetic_cubic_first_order.npy`, `potential_cubic_first_order.npy`, `overlap_cubic_first_order.npy` | no | C | E3's four one-electron terms and E2's three, each `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z` as the `Output` holds it, E2's summed over the splits ([`cubic.md`](cubic.md), "Steps") |
| `df_cubic` | `df_cubic_e3_coulomb.npy`, `df_cubic_e3_exchange.npy`, `df_cubic_e2_coulomb.npy`, `df_cubic_e2_exchange.npy`, `df_cubic_e1_coulomb.npy`, `df_cubic_e1_exchange.npy` | no | C | The fit parts of E3, E2 and E1, Coulomb's then exchange's, each `(3 n_atom)³` as the `Output` holds it. The run's width is `mem_budget`'s, no file's |
| `cubic_response` | `cubic_response_e1.npy`, `cubic_response_e0.npy` | no | C | E1's derivative J/K and one-electron terms, and E0, each `(3 n_atom)³` as the `Output` holds it. Its widths are `mem_budget`'s; a load makes no pass over B, and reports none |
| `cubic` | `cubic.json`, `cubic.npy`; under `[cubic] terms` also `cubic_e3.npy`, `cubic_e2.npy`, `cubic_e1.npy`, `cubic_e0.npy` | yes | Fortran (exactly symmetric, so its C order too); C (the groups) | `cubic.npy` is `E^xyz`, `3 n_atom × 3 n_atom × 3 n_atom` in hartree/bohr³, the groups' sum symmetrized ([`cubic.md`](cubic.md), "What a run writes"). A load reads `asymmetry` (the largest spread of the sum under a permutation of its indices) and `sum_rule` (the largest `\|Σ_A E^(3A+k) y z\|`) from `cubic.json`; `max_abs`, `normal_modes` (`frequencies` in cm⁻¹, the Hessian's; `modes`, `L = M^(−1/2) V`, `3 n_atom` rows of a value a mode in Da^(−1/2); `phi`, `Σ L_xi L_yj L_zk E^xyz` in hartree/(bohr³ Da^(3/2)), and `phi_cm`, the same in the reduced coordinates in cm⁻¹, each `n_modes` nested thrice; `units`) and `terms` (each group's Frobenius norm, `norm`, and for `e3`, `e2` and `e1` the norms of `df_cubic`'s `coulomb` and `exchange` parts) are a report's: a loaded step transforms the tensor it read into the normal modes again. The groups' files hold each group as summed, before symmetrizing, and are not read; a load beside `[cubic] terms` is refused |
| `hessian_response` | `hessian_response.json`, `orbital_response.npy`, `cphf_residuals.npy`, `cphf_right_hand_side.npy`, `cphf_stationary_right_hand_side.npy`, `overlap_derivative_mo.npy`, `fock_derivative_mo.npy`, `overlap_density_two_electron_mo.npy`; where the DF-MP2 Hessian's chain requests the stacks (`[mp2]` with `[hessian]`) also `overlap_derivative_whole_mo.npy`, `fock_derivative_whole_mo.npy`, `first_order_two_electron_whole_mo.npy`, `frozen_active_orbital_response.npy`, `field_orbital_response.npy`, `dipole_whole_mo.npy`, `field_two_electron_whole_mo.npy`; where the cubic requests the first-order Fock matrix also `overlap_derivative_whole_mo.npy`, `first_order_fock_whole_mo.npy` | no | C | Each in C order with the coordinate `x = 3 A + k` slowest, as the `Output` holds it: the CPHF's solutions U, at `[scf.response] tolerance` (a first-order reader carries its residual over λ_min), its right-hand side B and B's stationary partner `B̃ = B + r`, `r = B − M U`, which `response_hessian` reads, each `3 n_atom × n_occ × n_vir`; each coordinate column's residual, `3 n_atom`; the MO stacks `C_pᵀ X C_o` of S^x, F^(x) and G(D_S^x), each `3 n_atom × n_occ × n_ao`. `hessian_response.json` holds `sweeps` and `passes`, which a load reads and the Hessian reports, the dipole's response term `dipole_response` (`3 n_atom` rows of three), its columns' residuals `dipole_residuals` and the static polarizability `polarizability` (nine values, row-major, bohr³), and under `[scf.response] moment_derivatives` 2 or 3 the quadrupole's and the octupole's `quadrupole_response` and `octupole_response` (`3 n_atom` rows of six and ten) and `quadrupole_residuals` and `octupole_residuals`, which a load reads (a record without an order the config asks for is refused at setup). Under `[mp2]` with `[hessian]` the step keeps what the DF-MP2 Hessian's chain reads ([`mp2_hessian.md`](mp2_hessian.md), "The first-order response", "The dipole derivative"), and a load reads it too: S^x, F^(x) and G(D^x) at the total first-order density whole in the MO basis, each `3 n_atom × n_mo × n_mo`, element `[x][q][p]` the `(p, q)`; U's frozen-active block, `3 n_atom × n_act × n_frozen`, element `[x][j][c]` the `(c, n_frozen + j)`, empty with no orbital frozen; and the field's U^F, `Cᵀ μ C` and G(D^F), each `3 × n_mo × n_mo`, the component slowest. Where the cubic requests it, it keeps S^x and the first-order Fock matrix `F^[x] = F^(x) + G(D^x)` whole in the MO basis ([`hessian.md`](hessian.md), "What it holds"), each `3 n_atom × n_mo × n_mo`, element `[x][q][p]` the `(p, q)`, and a load reads them too. The batch width and the J/K weights are rebuilt. No option changes what the files hold beyond a stale config's load, so nothing is refused beside one; a request adds its files (`File::kept`), and a load at it of a run written without it is refused at setup for the missing files, by the step's `mem_budget`, which sees the request (`files::check_kept`) |
| `response_hessian` | `response_hessian.npy` | no | C | H_resp, the response part, `3 n_atom × 3 n_atom` in C order as the `Output` holds it, `[scf.response_hessian]`'s; a loaded `hessian_response` gives it the U, `B̃` and MO stacks a run does |
| `mp2_pairs` | `mp2_pairs.json`, `b_occupied_virtual.npy` | no | Fortran | `B_ia`, B in the (active occupied, virtual) block, `n_aux × n_vir × n_occ` over the active occupied orbitals, the heap slab's bytes as they are: element `(Q, a, i)` at `Q + n_aux (a + n_vir i)` ([`mp2.md`](mp2.md), "The two phases"). `mp2_pairs.json` holds `aux_batch_width`, which a load reads. The shape is the frozen count's, so a load under another `[mp2] frozen_core` is refused at setup for the shape |
| `mp2` | `mp2.json`, `pair_energies.npy` | yes | Fortran | The pair energies, `n_occ × n_occ × 2` over the active occupied orbitals: `e_os(i, j)` then `e_ss(i, j)`, each symmetric. A load reads `opposite_spin_energy`, `same_spin_energy` and `scf_energy` from `mp2.json`; `energy`, `correlation_energy`, `scs_correlation_energy`, `scs_energy`, `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `block_width` and `resident` are a report's, the last two its own pair phase's where it takes the energy from `mp2_density` |
| `ccsd` | `ccsd.json`; `ccsd_t1.npy`, `ccsd_t2.npy` | `ccsd.json` yes; the amplitudes only under `[ccsd] write = true` | C | `ccsd.json`'s `energy`, `scf_energy`, `correlation_energy`, `mp2_correlation_energy`, `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `iterations`, `energy_change`, `update_norm` and `t1_diagnostic` ([`ccsd.md`](ccsd.md), "What a run writes"); the amplitudes `t1`, `n_act × n_vir`, and `t2`, `n_act × n_act × n_vir × n_vir`, `t2[i, j, a, b]`. `write` absent writes `ccsd.json` alone, `write = true` the amplitudes too, `write = false` nothing. A load reads `ccsd.json`'s energies, `iterations`, `energy_change` and `update_norm`, and both amplitudes, which it needs, refused at setup where one is missing or misshapen; it iterates nothing, so its energy is the writer's bit for bit. The shapes are the frozen count's |
| `ccsd_lambda` | `ccsd_lambda.json`, `ccsd_lambda_l1.npy`, `ccsd_lambda_l2.npy` | no | C | The multipliers in the residuals' normalisation ([`ccsd_gradient.md`](ccsd_gradient.md), "The decisions"), `λ1`, `n_act × n_vir`, and `λ2`, `n_act × n_act × n_vir × n_vir`, `λ2[i, j, a, b]`; `ccsd_lambda.json`'s `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `iterations`, `update` (the last update's largest element), `update_norm`, `l1_norm` and `l2_norm`. A load reads `iterations`, `update` and `update_norm` and both arrays, refused at setup where one is missing or misshapen; it iterates nothing, so its λ is the writer's bit for bit. Its table is `[ccsd_lambda]`, planned by `[ccsd]` with `[gradient]` |
| `ccsd_density` | `ccsd_density.json`, `ccsd_density_d.npy`, `ccsd_density_gamma3.npy`, `ccsd_density_fock.npy`, `ccsd_density_rhs.npy`, `ccsd_density_x.npy` | no | C (D, Γ3, `F^g`); Fortran (ℓ³, x) | The unrelaxed densities and what the response reads of them ([`ccsd_gradient.md`](ccsd_gradient.md), "The dressed densities", "The generalized Fock matrix and the invariance", "The Z-vector"): D and `F^g`, `n_mo × n_mo`, `[p, q]`; Γ3 in aux rows, `n_aux × n_mo × n_mo`, `[Q, p, q]`; the right-hand side's three-index part `−(F^g − F^gᵀ)_ai`, `n_vir × n_occ` over every occupied orbital, the frozen ones first; and the frozen-active block `x_cj`, `n_frz × n_act`, empty with no orbital frozen. `ccsd_density.json`'s `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals`, `electronic_energy` (`Σ h D + ½ Σ Γ3 · B`), `identity` (it plus `E_nuc` less `E_scf + E_corr`), `asymmetry_occupied` and `asymmetry_virtual` (the largest `\|F^g − F^gᵀ\|` on the active-occupied and the virtual-virtual blocks) and `trace` (`tr D`). A load reads the five arrays and every key but the counts and `trace`, refused at setup where a file is missing or misshapen; it runs no phase, so its `Output` is the writer's bit for bit. The phases' cut is rebuilt. Its table is `[ccsd_density]`, planned by `[ccsd]` with `[gradient]` |
| `ccsd_response` | `ccsd_response.json`, `ccsd_response_z.npy`, `ccsd_response_relaxed.npy`, `ccsd_response_relaxed_ao.npy`, `ccsd_response_energy_weighted.npy`, `ccsd_response_gamma3.npy` | no | Fortran (z); C (D_rel, D_rel,AO, W, Γ3_rel) | The relaxation and the densities it gives ([`ccsd_gradient.md`](ccsd_gradient.md), "The Z-vector", "The relaxed densities and W"): z, `n_vir × n_occ` over every occupied orbital, the frozen ones first; D_rel, `n_mo × n_mo`, the total; D_rel,AO and W, `n_ao × n_ao`, W the SCF's part included; Γ3_rel in `ccsd_density`'s aux rows, `n_aux × n_mo × n_mo`, `[Q, p, q]`. `ccsd_response.json`'s `residual` (the true residual `‖M z − ℓ‖`) and `sweeps`. A load reads every file, refused at setup where one is missing or misshapen; it solves nothing, so its `Output` is the writer's bit for bit. Its table is `[ccsd_response]`, planned by `[ccsd]` with `[gradient]` |
| `df_gradient` under `[ccsd]` | `ccsd_df_gradient.json`, `ccsd_three_center_gradient.npy`, `ccsd_metric_weight.npy` | no | C (`ccsd_three_center_gradient.npy`); Fortran (`ccsd_metric_weight.npy`) | The DF-CCSD gradient's three-center term, `n_atom × 3`, and its metric weight W_PQ, `n_aux × n_aux` ([`ccsd_gradient.md`](ccsd_gradient.md), "The store"). `ccsd_df_gradient.json` holds `aux_batch_width`, pass two's widest aux batch in rows, which a load reads. The store and its partner are in no file: nothing downstream reads them. A write or a load beside `[gradient] terms` is refused, its files holding the fused terms alone |
| `eom` | `eom.json`; `eom_r1.npy`, `eom_r2.npy` | `eom.json` yes; the vectors only under `[eom] write = true` | C | The EOM-CCSD roots ([`eom_ccsd.md`](eom_ccsd.md), "What a run writes"): `eom.json`'s `roots`, one object a root, ω ascending, each its `omega` (hartree), `omega_ev`, `singles_weight` (`‖R1‖² / ‖R‖²`) and `residual_norm`, beside `frozen_orbitals`, `active_occupied_orbitals`, `virtual_orbitals` and the solve's `iterations`; the right vectors `R1`, `roots × n_act × n_vir`, and `R2`, `roots × n_act × n_act × n_vir × n_vir`, `t2`'s order a root, each root of unit 2-norm over both. `write` absent writes `eom.json` alone, `write = true` the vectors too, `write = false` nothing. A load reads each root's `omega` and `residual_norm` and `iterations`, and both vectors, which it needs, refused at setup where one is missing or misshapen and at the load where `eom.json` holds another count of roots than `[eom] roots`; it solves nothing, so its ω is the writer's bit for bit. The shapes are `[eom] roots`' and the frozen count's |
| `eom_left` | `eom_left.json`; `eom_l1.npy`, `eom_l2.npy` | no: an intermediate's, all three under `[eom_left] write = true` | C | The EOM-CCSD left vectors ([`eom_ccsd.md`](eom_ccsd.md), "What a run writes"): `eom_left.json`'s `roots`, one object a root, each its left `omega` (hartree), `omega_ev` and `residual_norm`, the pairings `overlaps` (`roots × roots`, `L_j·R_k` a row j) and their `largest_overlap`, j ≠ k, beside the orbitals' counts and the solve's `iterations`; the left vectors `L1`, `roots × n_act × n_vir`, and `L2`, `roots × n_act × n_act × n_vir × n_vir`, `t2`'s order a root, each scaled to `L_k·R_k = 1`. A load reads the roots' `omega` and `residual_norm`, the `overlaps` and `iterations`, and both vectors, refused where `eom_left.json` holds another count of roots than `[eom] roots`; it solves nothing |
| `eom_transition` | `eom_transition.json` | no: an intermediate's, under `[eom_transition] write = true` | — | The EOM-CCSD transition properties ([`eom_ccsd.md`](eom_ccsd.md), "What a run writes"): `roots`, one object a root, each its `omega` (hartree) and `omega_ev`, the transition dipoles `m0k` and `mk0` (x, y, z, atomic units, about the coordinate origin), its `oscillator_strength` and its reference coefficient `r0`, beside `dipole_origin` and the orbitals' counts. f is the step's own, so it is a file of its own, not a key of `eom.json`, which the `eom` step writes from its `Output`. A load reads every root's keys but `omega_ev`, refused where the file holds another count of roots than `[eom] roots`; it forms no density |
| `mp2_density` | `mp2_gamma.npy`, `mp2_density_occupied.npy`, `mp2_density_virtual.npy` | no | Fortran | Γ_ia, laid out as `B_ia`, `n_aux × n_vir × n_act` over the active occupied orbitals, the heap slab's bytes as they are: element `(Q, a, i)` at `Q + n_aux (a + n_vir i)`; and the unrelaxed density's blocks, P_ij, `n_act × n_act`, and P_ab, `n_vir × n_vir` ([`mp2_gradient.md`](mp2_gradient.md), "The amplitudes and the densities"). The energy's `mp2.json` and `pair_energies.npy` are `mp2`'s alone, in the gradient's and the Hessian's chains too, where `mp2` takes the pair energies from this step's walk; its load reads its three files and no energy, and `mp2` then walks the pairs itself. The phase's blocks are rebuilt. The shapes are the frozen count's, so a load under another `[mp2] frozen_core` is refused at setup for the shape |
| `mp2_lagrangian` | `mp2_lagrangian.npy`, `mp2_unrelaxed_occupied.npy`, `mp2_unrelaxed_density.npy`, `mp2_unrelaxed_response.npy`, `mp2_y_oo.npy`, `mp2_y_ov.npy`, `mp2_y_vv.npy` | no | Fortran | ℓ, the Z-vector's right-hand side, `n_vir × n_occ` over every occupied orbital, the frozen ones first; P⁰'s occupied block, `n_occ × n_occ`, the frozen-active block in it; P⁰_AO and `G(P⁰_AO)`, `n_ao × n_ao` each; and the projections Y^oo, `n_occ × n_act`, Y^ov, `n_occ × n_vir`, and Y^vv, `n_vir × n_vir` ([`mp2_gradient.md`](mp2_gradient.md), "The Lagrangian"). Λ°, Λᵛ, Y^vo and the transposed Γ are the run's scratch and in no file, so a loaded step's are not filled |
| `mp2_response` | `mp2_response.json`, `mp2_z_vector.npy`, `mp2_relaxed_density.npy`, `mp2_energy_weighted_density.npy` | no | Fortran | z, the Z-vector's solution, `n_vir × n_occ` over every occupied orbital, the frozen ones first; the relaxed density's correction `P_AO = C P Cᵀ` and the energy-weighted density W, the SCF's part in it, `n_ao × n_ao` each ([`mp2_gradient.md`](mp2_gradient.md), "The Z-vector", "The energy-weighted density"). `mp2_response.json` holds `residual`, the true residual, and `sweeps`, which a load reads. The relaxed density in the MO basis is in no file: a loaded step forms it from z and the blocks it reads from `mp2_lagrangian` and `mp2_density` |
| `df_gradient` under `[mp2]` | `mp2_df_gradient.json`, `mp2_three_center_gradient.npy`, `mp2_metric_weight.npy`, `mp2_fitted_store.npy` | no | C (`mp2_three_center_gradient.npy`); Fortran (`mp2_metric_weight.npy`, `mp2_fitted_store.npy`) | The DF-MP2 gradient's three-center term, `n_atom × 3`, its metric weight W_PQ, `n_aux × n_aux`, and the fitted store `L⁻ᵀ (T D̄ − 2Γ)`, `n_aux × n_occ × n_mo`, element `(Q, i, p)` at `Q + n_aux (i + n_occ p)` ([`mp2_gradient.md`](mp2_gradient.md), "The store"). `mp2_df_gradient.json` holds `aux_batch_width`, which a load reads. A write or a load beside `[gradient] terms` is refused when the step is budgeted: the files hold the fused terms |
| `mp2_hessian_amplitudes` | `mp2_amplitudes_hessian.npy`, `mp2_first_order_occupied.npy`, `mp2_first_order_virtual.npy`, `mp2_first_order_y.npy`, `mp2_rotated_gamma.npy` | no | C (`mp2_amplitudes_hessian.npy`); Fortran (the others) | The DF-MP2 Hessian's amplitudes' part, `3 n_atom × 3 n_atom`, row x the perturbation's; P^(x)_ij, `n_act × n_act × (3 n_atom + 3)`; P^(x)_ab, `n_vir × n_vir × (3 n_atom + 3)`; the first-order Y, `Cᵀ [Λ°^(x) Λᵛ^(x)]`, `n_mo × (n_act + n_vir) × (3 n_atom + 3)`; and the rotated stack `K^x_sa = Σ Γ_Q,ia (U^xᵀ B)_Q,is`, `n_mo × n_vir × (3 n_atom + 3)`, each with the field's three columns last ([`mp2_hessian.md`](mp2_hessian.md), "The Hessian", "The dipole derivative", "The polarizability"); a load reads all five |
| `hessian` under MP2 (`Hessian<Mp2>`) | `hessian.json`, `hessian.npy` | yes | Fortran (symmetric, so its rows' order too) | The DF-MP2 Hessian, `3 n_atom × 3 n_atom`, as `hessian`'s ([`mp2_hessian.md`](mp2_hessian.md), "Config"). A load reads `asymmetry`, `sum_rule` and `gradient_max_abs` from `hessian.json`; `cphf`, `z_vector` (`sweeps`, `residual`), `frequencies`, `intensities`, `dipole_derivative` (`3 n_atom` rows of three, e), `polarizability` (three rows of three, bohr³, [`mp2_hessian.md`](mp2_hessian.md), "The polarizability") and `terms` (`explicit`, `amplitudes` and `response`) are a report's: a loaded step takes the CPHF's record from `hessian_response` and the Z-vector's from `mp2_response`, which still run, forms the dipole derivative and the polarizability again from them and `mp2_hessian_response`, and runs the harmonic analysis again on the total it read. A load beside `[hessian] terms` is refused |
| `mp2_hessian_response` | `mp2_response_hessian.npy`, `mp2_response_field.npy` | no | C | The DF-MP2 Hessian's response part's eight terms, `first_order_y`, `first_order_fock`, `energies_and_w`, `skeleton_fock`, `derivative_jk_p`, `store_of_gamma`, `rotated_gamma` and `response_densities`, `8 × 3 n_atom × 3 n_atom`, row x the perturbation's; the part their sum (`docs/mp2_hessian.md`, "The Hessian"); and the same terms at a field component c the second perturbation, `8 × (3 n_atom + 3) × 3`, the first a nuclear coordinate x, the dipole derivative's ("The dipole derivative"), then a field component d, the polarizability's ("The polarizability"); a load reads both |
| `casci` | `casci.json`, `casci_rdm1.npy` | yes | C | Each root's spin-summed 1-RDM over the active orbitals, `nroots × ncas × ncas`. `casci.json` holds `ncas`, `nelecas` and `n_core`, which a load holds to `[casci]`'s and refuses otherwise, and `core_energy` (E_core, nuclear repulsion included), `energies`, `spin_squares`, `natural_occupations` (each root's, descending) and `iterations` (the Davidson's), which a load reads. The CI vectors are not written |
| `rasci` | `rasci.json`, `rasci_rdm1.npy` | yes | C | `casci`'s two files over the restricted space ([`rasscf.md`](rasscf.md), "What a run writes"): each root's 1-RDM, `nroots × ncas × ncas`, `ncas` the sum of `ras`; `rasci.json` is `casci.json`'s record with `ras`, `max_holes` and `max_electrons` beside `ncas`, `nelecas` and `n_core`, which a load holds to `[rasci]`'s and refuses otherwise. The CI vectors are not written |
| `casscf` | `casscf.json`, `casscf_orbitals.npy`, `casscf_orbital_energies.npy`, `casscf_ci.npy`, `casscf_rdm1.npy` | yes | Fortran (`casscf_orbitals.npy`, `casscf_orbital_energies.npy`, `casscf_ci.npy`); C (`casscf_rdm1.npy`) | The canonical orbitals, core, active and virtual, `n_ao × n_ao`, and their energies, `n_ao`: the state-averaged Fock's eigenvalues over the core and the virtuals, its diagonal over the active orbitals ([`casscf.md`](casscf.md), "What a run writes"); the roots' CI vectors, `dim × nroots`, root r the column r in `fci.direct_spin1`'s layout; each root's spin-summed 1-RDM, `nroots × ncas × ncas`. C and the CI vectors live on gpu0 alone and are downloaded when the step writes. `casscf.json` holds `ncas`, `nelecas` and `n_core`, which a load, and a start from the files ("The CASSCF's start"), hold to `[casscf]`'s and refuse otherwise, and `energy` (the weighted), `energies`, `spin_squares`, `weights`, `gradient_norm` (‖g‖ over the final CI), `macro_iterations`, `hessian_products` and `jk_passes`, which a load reads. The orbitals and the CI are also a later run's start ("The CASSCF's start") |
| `rasscf` | `rasscf.json`, `rasscf_orbitals.npy`, `rasscf_orbital_energies.npy`, `rasscf_ci.npy`, `rasscf_rdm1.npy` | yes | as `casscf`'s | `casscf`'s five files over the restricted space ([`rasscf.md`](rasscf.md), "What a run writes"): the CI vectors `dim × nroots` over the space's blocks in its order ("The space"), `dim` the space's determinants, and the 1-RDMs `nroots × ncas × ncas`, `ncas` the sum of `ras`; `rasscf.json` is `casscf.json`'s record with `ras`, `max_holes` and `max_electrons` beside `ncas`, `nelecas` and `n_core`, which a load, and a start from the files ("The CASSCF's start"), hold to `[rasscf]`'s and refuse otherwise. The orbitals and the CI are a later `[rasscf]` run's start, and the orbitals a `[rasci]` run's |
| `nevpt2` | `nevpt2.json` | yes | none | The state-specific NEVPT2 of every root of the `[casscf]` ([`nevpt2.md`](nevpt2.md), "What a run writes"): `contraction` (`"sc"` or `"pc"`), `frozen_core` (resolved to a count, the chemical core's for `true`) and `roots`, each its `reference_energy` (the CASSCF's), `correlation_energy` (the eight classes' sum), `energy` (their total) and `classes`, PySCF's order, each its `name` and `energy` beside SC's `norm` or PC's `dropped`. With `quasi_degenerate` the roots' entries are H_eff's diagonal, and `quasi_degenerate` holds `effective_hamiltonian` (by rows), `energies` (ascending) and `vectors` (one list over the roots each). A load reads it all, refusing a record of another contraction, frozen count or root count, or one without or with `quasi_degenerate` where the config differs, `InvalidConfig` naming `[nevpt2]` and the file |
| `nevpt2_response` | `nevpt2_response.json`, `nevpt2_z_orbital.npy`, `nevpt2_z_ci.npy`, `nevpt2_inactive.npy`, `nevpt2_adjoint_h.npy`, `nevpt2_adjoint_lambda.npy`, `nevpt2_adjoint_x.npy`; of a QD state with dynamic weights `nevpt2_roots_z_orbital.npy`, `nevpt2_roots_z_ci.npy`, `nevpt2_roots_z_theta.npy`, `nevpt2_roots_gradient.npy`; of a QD coupling, beside the record, `nevpt2_hpq_z_orbital.npy`, `nevpt2_hpq_z_ci.npy`, `nevpt2_hpq_inactive.npy`, `nevpt2_hpq_adjoint_h.npy`, `nevpt2_hpq_adjoint_lambda.npy`, `nevpt2_hpq_adjoint_x.npy`, `nevpt2_nac_z_orbital.npy`, `nevpt2_nac_z_ci.npy`, `nevpt2_nac_motion.npy` | no, `[nevpt2_response] write` | Fortran | The NEVPT2 Lagrangian of one root or of a QD state ([`nevpt2_gradient.md`](nevpt2_gradient.md), "Steps"): `nevpt2_response.json` holds `contraction`, `frozen_core` (the count), `e_casscf`, `e_corr`, `phi`, `max_zc`, `min_inactive_gap`, the Z-vector's `residual` and `products`, the gate's six `asymmetry` blocks and the eight `classes`, each its `name` and `energy` beside PC's `dropped`, and of a QD state `quasi_degenerate`: its `state`, H_eff's `eigenvalues`, the `mix` ρ, ζ's `pairs` (`n_roots × n_roots`, ζ_sr at `r + n_roots s`), `theta` (Θ every pair r < s), `max_zeta`, `root_gap`, `heff_gap` and `min_denominator` (the smallest perturber denominator over every state's kept perturbers, SC's \|Δ_t + H_t / N_t\|, PC's \|λ_k + Δ_t\|, from the forward walk's diagonal; [`nevpt2_hessian.md`](nevpt2_hessian.md), "The QD Hessian": reported, never refused), and in a Hessian's run `qd_gap` (the state's smallest \|E_P − E_Q\| over H_eff's) and `edge_gap` (E_{n+1} − E_n, the first root past the average at the solution's orbitals; null where the CI has no further root of the roots' spin), both null outside one (there `e_casscf` is Σ ρ_r E_r and each class Σ W_MN C_MN's, PC's `dropped` the most over the elements; with dynamic weights the `mix` is ρ + q + u), and with dynamic weights `response_residuals`, each root's Z-vector's true residual, and of a QD state (not a coupling) `dynamic`, the Lagrangian's weight terms `p`, `a` (Gᵀ Z), `q` (W′ᵀ p) and `u` (W′ᵀ a), a root each ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Dynamic weights"), which a load reads, refusing another contraction, frozen count, QD state, count of root residuals or of weight terms; of such a state, beside them, every root's own solve z_r = −Y_r and orbital gradient g_r as `casscf_response`'s are laid out, `nevpt2_roots_z_orbital.npy` (the packed pairs × `nroots`), `nevpt2_roots_z_ci.npy` (`dim × nroots × nroots`), `nevpt2_roots_z_theta.npy` (every pair × `nroots`) and `nevpt2_roots_gradient.npy` (the packed pairs × `nroots`), on the host and read by a load; the multipliers Z (`count`), z (`dim`, every root's side by side) and z^c (`n_mo × n_mo`); and the extra MO adjoint h̄ and X (`n_mo × n_mo`) and Λ (`n_aux × n_mo × n_mo`, the aux index fastest), on the host; Z and z on gpu0, downloaded when the step writes. Of a QD coupling (`[nac]` beside `[nevpt2] quasi_degenerate`) alone, the state's files above are not written and `quasi_degenerate` holds H_eff's spectrum alone (its `state` P, its `mix`, `pairs` and `theta` empty); beside `[gradient]` too, the state's files and every field above are QD state K's, the coupling's beside them. The record's `coupling` holds `states`, `pieces`, R (`eigenvectors`), `numerator` (h_PQ's `mix`, ζ's `pairs` and `theta`, as a state's are laid out; the summed functional's under `pieces = false`), d^CAS's then d^PT2's `theta`, `pairs` (P) and `u` (zero at fixed weights; with dynamic weights each its own right-hand side's correction, summing to 0), `ediff`, `heff_gap`, `root_gap`, `max_zeta`, the three solves' `residuals` and `products`, and h_PQ's `phi`, `max_zc`, `min_inactive_gap` and gate's `asymmetry` (under `pieces = false` d^CAS's place holds d^CAS + d^PT2's one combination and d^PT2's is zero, here and in the arrays below), a record of another pair, `pieces` or count of roots refused; beside them h_PQ's multipliers and extra adjoint in the state's layouts, `nevpt2_hpq_z_orbital.npy`, `nevpt2_hpq_z_ci.npy`, `nevpt2_hpq_inactive.npy`, `nevpt2_hpq_adjoint_h.npy`, `nevpt2_hpq_adjoint_lambda.npy` and `nevpt2_hpq_adjoint_x.npy` (the summed functional's under `pieces = false`); `nevpt2_nac_z_orbital.npy` (`count × 2`) and `nevpt2_nac_z_ci.npy` (`dim × 2`), d^CAS's then d^PT2's Z and z, and `nevpt2_nac_motion.npy` (`n_ao × n_ao × 2`), their basis-motion matrices |
| `casscf_response` | `casscf_response.json`, `casscf_z_orbital.npy`, `casscf_z_ci.npy`; with dynamic weights `casscf_roots_z_orbital.npy`, `casscf_roots_z_ci.npy`, `casscf_roots_z_theta.npy`, `casscf_roots_gradient.npy` | no | Fortran | A state average's Z-vector at root `[gradient] root` ([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged Lagrangian"): z_o over the packed pairs, and z_c, `dim × nroots`, root r the column r, unweighted in `gen_g_hop`'s coordinates; with `[casscf] dynamic_weights_beta` the mix v = e_I + u's, Σ_s v_s of the roots' ("Dynamic weights"), and of a dynamically weighted coupling the last solve's at g^(IJ) + Σ_s u_s g_s; both live on gpu0 alone and are downloaded when the step writes. With dynamic weights also every root's own z_r = −Y_r and orbital gradient g_r, which the CASSCF Hessian's Woodbury step reads ([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights"): z_o, the packed pairs × `nroots`, z_c, `dim × nroots × nroots` (a root's every CI row, then the root), Θ, every pair × `nroots`, and g_r, the packed pairs × `nroots`, held on the host and read by a load. `casscf_response.json` holds `residuals` (each solve's true residual: one, or one a root with dynamic weights and of a coupling the last solve's past them), `products` (H̃'s, each solve's), `theta` (Θ, a rotation a pair of roots r < s in (r, s) order) and `mix` (v, of a coupling u, empty at fixed weights), which a load reads; a record of another length of any of them is refused. A load needs `[casscf] load` from the same run, refused when the step is budgeted without it, whatever plan holds the step: z_c and z_o are in the writer's CI phases and orbitals, whose signs another CASSCF need not share, and nothing but the sizes is checked |
| `df_gradient` under `[casscf]` | `casscf_three_center_gradient.npy`, `casscf_metric_weight.npy`, `casscf_densities.npy`; of a coupling `casscf_csf_matrix.npy` | no | C (`casscf_three_center_gradient.npy`); Fortran (`casscf_metric_weight.npy`, `casscf_densities.npy`, `casscf_csf_matrix.npy`) | The CASSCF gradient's three-center term, `n_atom × 3`, its metric weight W_PQ, `n_aux × n_aux`, and D then W, `n_ao × n_ao × 2`, the one-electron density and the energy-weighted one ([`casscf_gradient.md`](casscf_gradient.md), "The gradient"): what the CASSCF's `densities` and `gradient` read; of a coupling (`[nac]`), the numerator's, and the CSF term's matrix Dᵀ − D at `trans_rdm1(I, J)`, `n_ao × n_ao`, what `casscf_nac` reads. Of the QD-NEVPT2 coupling with `[nac] pieces`, three passes, h_PQ's, d^CAS's and d^PT2's, each array's blocks after another (`3 n_atom × 3`, `n_aux × 3 n_aux`, `n_ao × n_ao × 6`), what `nevpt2_nac` reads; beside `[gradient]` QD state K's pass first, the one `densities` and `gradient` read, and the coupling's one or three after it. The store and its partner are in no file |
| `df_hessian` under `[casscf]` | `casscf_explicit_hessian.npy`, `casscf_hessian_metric_weight.npy`, `casscf_hessian_densities.npy`, `casscf_fock_derivative.npy`, `casscf_rhs_orbital.npy`, `casscf_rhs_ci.npy`, `casscf_hamiltonian_derivative.npy`, `casscf_field_connection.npy`; of a state average's root `casscf_rhs_theta.npy`, `casscf_root_rhs_orbital.npy`, `casscf_root_rhs_ci.npy`, `casscf_root_rhs_theta.npy`; with dynamic weights `casscf_roots_fock_derivative.npy`, `casscf_roots_rhs_orbital.npy`, `casscf_roots_rhs_ci.npy`, `casscf_roots_rhs_theta.npy`, `casscf_energy_derivative.npy`, `casscf_roots_z_rhs.npy`; beside a QD `[nevpt2]` `casscf_zeta_skeleton.npy`, `casscf_zeta_mixed.npy` | no | C (`casscf_explicit_hessian.npy`, `casscf_field_connection.npy`, `casscf_zeta_skeleton.npy`); Fortran (the others) | The CASSCF Hessian's fixed-parameter second derivative's device pieces at one root's functional ([`casscf_hessian.md`](casscf_hessian.md), "E_xy"), `three_center`, `coulomb_cross`, `exchange_cross`, `active_cross`, `connection_second`, `connection_fock` and `connection_twice`, `7 × 3 n_atom × 3 n_atom` as they are held; W_PQ, `n_aux × n_aux`; D^AO then W, `n_ao × n_ao × 2`, what the host's one-electron and overlap second derivatives contract; and the first-order stacks of every coordinate at the root's weights, F^[x], `n_mo × n_mo × n_x`, the orbital right-hand side, the packed pairs × `n_x`, the CI's, `dim × nroots × n_x`, and H̃^x, `nroots × nroots × n_x`, what the response reads, `n_x` `3 n_atom + 3`, the field's three columns last ([`casscf_hessian.md`](casscf_hessian.md), "The dipole derivative"); the field's connection −Σ W^F S^x, `3 n_atom × 3`, at a state average at the Lagrangian's relaxed D; of a state average's root, those at the average's weights, the Θ ones, the rotating pairs × `n_x`, and the root's own at its one-hot weights laid out the same, F^[x] the root's; with dynamic weights F^[x] and the root's own the mix v's, Θ over every pair, the average's orbital rows with the W′ term, every root's one-hot F^[x], orbital, CI and Θ stacks (its `nroots − 1` pairs) with a root the last axis, written only where the step held every root's (not where it walked a root at a time past the host cap, [`casscf_hessian.md`](casscf_hessian.md), "What it holds"), E_s^(x) + V_nn^x and past the coordinates the field's E_s^(F), `nroots × n_x`, and z·G_s^x, `nroots × n_x`; beside a QD `[nevpt2]` ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Steps") the root's own at the state's mix ρ with `nevpt2_response`'s multipliers, E_xy E_ρ's with the Z terms' L_AB folded in, the root's Θ stack over every pair, `nroots (nroots − 1) / 2 × n_x`, zero where a pair's two weights of ρ are equal, and ζ's shares, ∂²T/∂R∂R, `3 n_atom × 3 n_atom`, and ∂²T/∂R∂λ, `count + dim nroots + nroots (nroots − 1) / 2` a coordinate × `3 n_atom`, every pair's rotation a parameter. A load reads every one the step holds, the roots' stacks only where it holds them, refused at budget when they are missing. The store and its partner are in no file |
| `casscf_hessian_response` | `casscf_hessian_response.json`, `casscf_response_hessian.npy`, `casscf_lambda_orbital.npy`, `casscf_lambda_ci.npy`, `casscf_response_field.npy`; at a state average also `casscf_lambda_theta.npy`, `casscf_response_terms.npy` and `casscf_response_field_terms.npy`; with dynamic weights also `casscf_g_lambda.npy` | no | C (`casscf_response_hessian.npy`, `casscf_response_field.npy`, `casscf_response_terms.npy`, `casscf_response_field_terms.npy`); Fortran (the λ stacks) | The CASSCF Hessian's CP-CASSCF columns ([`casscf_hessian.md`](casscf_hessian.md), "The state-specific Hessian", "The state-averaged Hessian", "The dipole derivative"): the response, `3 n_atom × 3 n_atom` as formed, E_xλ λ^y of one root and the terms summed of a state average's root; the field block, `3 n_atom × 3`, of one root E_xλ λ^F and of a state average's root its terms summed, the terms by name in `casscf_response_field_terms.npy`, `lxlambda_lambda` (L_xλ λ^F), `lambda_lxf` (λ^xᵀ L_λF), `root_hessian`, `third` and `rotation` (the eliminated pairs' 2 ℋ^x_Is ℋ^F_Is / (E_I − E_s), zero at distinct weights), `5 × 3 n_atom × 3`, with dynamic weights at the mix v with H′ and H″'s field block past them, `dynamic_first` and `dynamic_second`, `7 × 3 n_atom × 3`; λ_o, the packed pairs × `n_x`, and λ_c, `dim × nroots × n_x`, unweighted in `gen_g_hop`'s coordinates, `n_x` the CASSCF's `df_hessian`'s columns, the field's three last; at a state average Θ, the rotating pairs × `n_x`, and the terms `lxlambda_lambda`, `root_hessian`, `third` and `rotation` (the eliminated pairs'), `4 × 3 n_atom × 3 n_atom`; with dynamic weights the first three at the mix v and two more, `dynamic_first` and `dynamic_second` (H′ and H″), `6 × 3 n_atom × 3 n_atom`, Θ over every pair, λ by Woodbury ([`casscf_hessian.md`](casscf_hessian.md), "Dynamic weights"), and each root's g_s·λ^x, `nroots × n_x`, which a load reads, beside a QD `[nevpt2]` with each root's D_x a_r = z·g_r^(x) + z·H_r·λ^x at NEVPT2's z past it, `nroots × n_x × 2` ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Dynamic weights"). `casscf_hessian_response.json` holds `rho` (the probe column's Rayleigh quotient), `products` and `residuals` (each column's products of H̃ and unreduced residual), which a load reads; a record of another count of columns is refused. Beside a QD `[nevpt2]` the step solves the CP columns alone ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Steps"): its response, field block and terms are written zero. A load needs `[casscf] load` from the same run, refused when the step is budgeted without it: λ is in the writer's CI phases and orbitals |
| `hessian` under `[casscf]` | `hessian.json`, `hessian.npy` | under `[casscf]` with `[hessian]` | Fortran (symmetric, so its rows' order too) | The CASSCF Hessian of one root, `3 n_atom × 3 n_atom`, as `hessian`'s ([`casscf_hessian.md`](casscf_hessian.md), "Config"). A load reads `asymmetry`, `sum_rule`, `energy` (the root's), `gradient_norm` (the CASSCF's ‖g‖), `root` and `weights` (with dynamic weights the converged ones), a record of another root or another count of roots refused, of a state average `z` (`casscf_response`'s `products`, all of them, and largest true `residual`) and with dynamic weights `dynamic_weights_beta` and `mix` (v), a record of another β refused, and `dipole_derivative` (`3 n_atom` rows of three, e, [`casscf_hessian.md`](casscf_hessian.md), "The dipole derivative"), a record of another count of rows refused, from `hessian.json`; `cp` (`products`, all of them, `residual`, the largest unreduced, and `rho`, the probe's), `frequencies`, `intensities` (each internal mode's in km/mol, [`casscf_hessian.md`](casscf_hessian.md), "Intensities") and `terms` (of one root `explicit`, `connection` and `response`; of a state average's `exy`, `lxlambda_lambda`, `root_hessian`, `third` and `rotation`, and with dynamic weights `dynamic_first` and `dynamic_second` past them) are a report's: a loaded step takes the CP record from `casscf_hessian_response` and runs the harmonic analysis again on the total it read, the intensities from the `dipole_derivative` it read. A load beside `[hessian] terms` is refused |
| `nevpt2_hessian_response` | `nevpt2_hessian_response.json`, `nevpt2_hessian_parts.npy` | no | C | The SC- or PC-NEVPT2 Hessian's parts but the skeleton ([`nevpt2_hessian.md`](nevpt2_hessian.md), "Steps"), `z_lxy`, `z_lx`, `z_third`, `hvp`, `rotation_tau`, `rotation_kappa`, `koo_rows`, `degenerate` (PC's degenerate inactive pairs' terms, zero under SC), and a QD state's `cp` (E_ρ's right-hand side at ρ against x in both orders), `root_hessian` (x_Aᵀ H̃_ρ x_B) and `zeta` (ζ's three shares), zero at one root, and a dynamically weighted QD state's `dynamic_first` (H′) and `dynamic_second` (H″), zero at fixed weights, `13 × 3 n_atom × 3 n_atom` as they are held; `nevpt2_hessian_response.json` the report, `defect`, `pairs`, `mix_step` (null where nothing mixes) and `max_kappa_oo`, under SC `rounding` (per reference root W weighs, its largest ρ_t = σ_t / ∣N_t∣ over its kept perturbers, `root`, `class`, `perturber`, `norm` and `rho`; null under PC), of a QD state `max_theta` (the largest ∣θ^x_sr∣ over every Cartesian and pair r < s, a rotating pair's the CP solve's Θ and an equal pair's Eq. `qd-theta`'s, at any fixed weights) and `zeta_shares` (the largest ∣element∣ of ζ's four shares before the `zeta` part sums them and of the products the xx share's blocks subtract, the scale of its round-off), and under PC `kept` (each class's smallest kept metric eigenvalue over its largest) and `lift_step` (each class's smallest Schur-lift t* over the coordinates, bohr, null where nothing lifts), each in PySCF's class order, at a QD state each class's least over the kets and beside them `ket_kept` and `ket_lift_step`, each ket's in turn, `degenerate_pairs` (the pairs `[p, q]` its rule took) and `rotation_shift` (the turned bases' largest E_corr shift, hartree, 0 with no pair), which a load reads. The tangents' stacks and the point are the run's scratch and in no file |
| `nevpt2_hessian_skeleton` | `nevpt2_hessian_skeleton.npy` | no | C | The skeleton Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s adjoint, `3 n_atom × 3 n_atom` |
| `nevpt2_eigenvector_response` | `nevpt2_eigenvector_response.json`, `nevpt2_eigenvector_response.npy`, `nevpt2_couplings.npy` | no | C | A QD state's term (ii) ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The QD Hessian"), `3 n_atom × 3 n_atom`, symmetric; every pair's coupling h_PQ, P < Q in row order, `n (n − 1) / 2 × n_atom × 3`, in the sign of the record's R; `nevpt2_eigenvector_response.json` with `state`, `contraction`, H_eff's `eigenvalues` and `eigenvectors` (R, column Q at `Q n`), `dr` (dR_P, component r of coordinate A at `r + n A`), each pair's Z-vector `residuals`, `sum_rule`, `qd_gap` and `largest`, which a load reads; a record of another state or contraction, or over another count of states or atoms, is refused |
| `hessian` under `[nevpt2]` | `hessian.json`, `hessian.npy` | under `[nevpt2]` with `[hessian]` | Fortran (symmetric, so its rows' order too) | The SC- or PC-NEVPT2 Hessian of one root or of a QD state, `3 n_atom × 3 n_atom`, as the CASSCF Hessian's two files: `hessian.json` with `contraction`, `asymmetry`, `sum_rule`, `e_casscf` and `e_corr`, which a load reads, another contraction refused, and `energy`, `max_zc`, `min_inactive_gap`, `residual` (the Z-vector's), under SC `defect`, `pairs`, `mix_step` and `rounding` (the report's) and under PC `pc_floor` (the run's, at a QD state too), `kept`, `lift_step`, at a QD state `ket_kept` and `ket_lift_step`, `degenerate_pairs` and `rotation_shift`, `frequencies`, under `[hessian] coordinates` `coordinates` (Q's rows, each over the Cartesians in the atoms' order), of a QD state `state`, `w` (W = R_P R_Pᵀ, `n²` row-major), `rho`, `eigenvalues` (H_eff's, ascending), `max_theta`, `max_kappa_oo`, `max_zeta`, `term_ii_share` (max ∣term (ii)∣ over max ∣H∣) and `gaps`, the table of divisions ([`nevpt2_hessian.md`](nevpt2_hessian.md), "The QD Hessian"): `qd_gap`, `root_gap`, `edge_gap` (null where the CI has no further root of the roots' spin), `min_inactive_gap` and `min_denominator`, hartree, with dynamic weights `dynamic_weights_beta`, the converged `weights` and the `mix` v = ρ + q + u (`rho` diag W), and, under `[hessian] terms`, `terms` (`exy`, `cp`, `z_lxy`, a QD state's `root_hessian`, `z_lx`, `z_third`, a QD state's `zeta`, `skeleton`, `hvp`, `rotation_tau`, `rotation_kappa`, `koo_rows`, under PC `degenerate`, with dynamic weights `dynamic_first` and `dynamic_second`, a QD state's `term_ii`), a report's; a loaded step runs the harmonic analysis again on the total it read, and a load beside `[hessian] terms` is refused at setup |
| `gradient` under `[casscf]` | `gradient.json`, `gradient.npy` | yes | C | The CASSCF root's gradient, `Gradient<Casscf>`, `n_atom × 3`, as `gradient`'s; NEVPT2's beside `[nevpt2]`. A load reads `energy`, the root's, `gradient_norm`, the CASSCF's ‖g‖, `root` and `weights`, a record of another root or another count of weights refused, and of a state average `response_residual` and `response_products`, the Z-vector's true residual (with dynamic weights the largest of the roots') and H̃'s products (all of them), which it requires, and with dynamic weights `dynamic_weights_beta` (β), `mix` (v = e_I + u; beside `[nevpt2]` the QD state's ρ + q + u) and `response_residuals` (each root's), a record at another β refused, from `gradient.json`; `sum_over_atoms`, `max_abs`, `rms` and `terms` (its five) are a report's. Beside `[nevpt2]` (`[gradient]` beside it, [`nevpt2_gradient.md`](nevpt2_gradient.md), "Config") `energy` is E_CASSCF + E_corr, and the record holds `contraction`, `e_casscf`, `e_corr`, `max_zc`, `min_inactive_gap`, the gate's six `asymmetry` blocks and PC's `dropped`, and of a QD state `state`, H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`, `energy` then the state's eigenvalue, which a load reads back, requiring the record. A record without a field the run's plan writes (of a state average the response's, beside `[nevpt2]` the NEVPT2 record's) is refused at setup naming it, as `gradient`'s are. A load beside `[gradient] terms` is refused |
| `nac` under `[casscf]` | `nac.json`, `nac.npy` | under `[casscf]` with `[nac]` | C | The coupling d_IJ = ⟨I\|∂J/∂R⟩ between `[nac] states = [I, J]`, `Nac<Casscf>`, `n_atom × 3`, by `mult_ediff` and `use_etfs` ([`casscf_gradient.md`](casscf_gradient.md), "The coupling"). A load reads `states`, `energies` (E_I, E_J), `mult_ediff` and `use_etfs`, a record of another pair or other options refused, `numerator` (h_IJ) and `csf` (d^CSF), each `n_atom` rows of 3, `response_residual` and `response_products`, the Z-vector's (with dynamic weights the largest true residual and all the products), and `weights` (the converged ones), and with dynamic weights `dynamic_weights_beta` (β) and `mix` (u), a record at another β or of another count of roots refused, from `nac.json`; `gap` is a report's |
| `nac` under `[nevpt2]` | `nac.json`, `nac.npy` | beside `[nevpt2] quasi_degenerate` with `[nac]` | C | The QD-NEVPT2 coupling d_PQ = ⟨Ψ_P\|∂Ψ_Q/∂R⟩ between `[nac] states = [P, Q]`, `Nac<Nevpt2>`, `n_atom × 3`, by `mult_ediff` and `use_etfs` ([`nevpt2_gradient.md`](nevpt2_gradient.md), "The coupling"). A load reads `states`, `contraction`, `mult_ediff`, `use_etfs` and `pieces`, a record of another pair, contraction or options refused, H_eff's `eigenvalues` and `eigenvectors` (R, column k at `k n`), a record over another count of roots refused, `ediff` (E_Q − E_P), `heff_gap`, `root_gap`, `max_zeta`, and h_PQ's, d^CAS's and d^PT2's `residuals` and `products`, and with `pieces` `numerator` (h_PQ), `cas` (d^CAS), `pt2` (d^PT2) and `csf`, each `n_atom` rows of 3, and with dynamic weights `dynamic_weights_beta` (β), the converged `weights` and `mix`, three rows of a root each (h_PQ's ρ^PQ + q + u, then d^CAS's and d^PT2's u), a record at another β or of other lengths refused, from `nac.json` |
| `mo_store` | `mo_store_oo.npy`, `mo_store_vo.npy`, `mo_store_vv.npy` | no | Fortran | The MO store's blocks `(ij\|Q)`, `(ai\|Q)` and `(ab\|Q)`, each `n_pair × n_aux`, the rows' bytes as they are, so numpy's transpose is PySCF's transformed `cderi`. Written and loaded only where the plan holds the store: under the Hessians' calculations with `[scf.response] mo_store_product` (the default) or `explicit_orbital_hessian`; a `[mo_store]` where neither is on is refused at planning time ([`memory.md`](memory.md), "The MO store"). A load needs `[scf] load` from the same run, refused at setup without it: the blocks are in the writer's orbitals, whose signs another SCF need not share |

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
  d^PT2 multipliers), each column into its place, one after another; a
  load uploads them the same way back (#4389). The ERI's `write` is its own over its list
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
  setup refuses.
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
  first J/K pass fills the resident rows as after a build with B on disk,
  every column from the slab, on any GPU count ("B's layout"). The
  conventional slabs need nothing rebuilt: the load uploads each GPU's
  resident rows from the slabs it read ("The conventional slabs'
  layout").
- **Size check only**, and for the SCF `n_alpha` and `n_beta` against the
  config. Users may load bad data: a config changed between the two runs
  loads stale products. A changed `schwarz_threshold` is one such case the
  size check cannot see: B's shape is the same, and the gradient forms its
  screen again at the current threshold.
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
- **A carried record holds the space**: where `input` holds a
  `casscf.json`, the step refuses, where it starts and before it reads
  the files, a config error naming `[casscf] start = "input"`, a record
  whose `ncas`, `nelecas` or `n_core` is not this config's space's, as a
  load's record is held when it reads it. The file's columns and CI are
  that space's, and a changed one can keep the CI's shape (CAS(6, 4) and
  CAS(2, 4) of a singlet both have 16 determinants). A start without the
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
naming `[rasscf] start = "input"`, and a `rasscf.json` in `input` is
held to the config's space and spec at setup, before anything is
allocated: a changed spec can keep the CI's shape too.
`[rasci] start = "input"` takes a `[rasscf]` run's `rasscf_orbitals.npy`
the way `[casci]`'s takes `casscf_orbitals.npy`, its refusals naming
`[rasci] start = "input"`.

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
`steps/tests/data/runs/<case>/`, the output of the `free-breakfast` binary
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
seeded from its `orbitals.npy` (`[guess] type = "orbitals"`) converges
within 2 iterations to the energy in its `scf.json`, at 1e-9 Eh, or the
guard fails naming the command; where it holds the CCSD's amplitudes,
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
