# host_scf — a density-fitted SCF, its gradient, its Hessian and its cubic on the host

The host SCF milestones' crate (108, 110 for the open shell and the
gradients, 119 for the Hessian, 126 for the open shell's response and
Hessian, and 130 for the closed shell's cubic and the long-range exchange):
the three-centre integrals
`(μν|P)` between an orbital and an auxiliary basis and their first to
third nuclear derivatives, the values and the first derivatives under
`erf(ω r)/r` too, the fitted Coulomb and exchange matrices, the restricted
Hartree-Fock from the SAD stamps by DIIS, a Fock hook through which another
prototype adds a density-dependent term without touching the SCF, the
coupled-perturbed solver with the hook's kernel, the unrestricted
Hartree-Fock through the same hook or one of the two spin densities, with
its own coupled-perturbed solver, the nuclear gradients of both with
the hook's term, their nuclear Hessians with the hook's second
derivatives and kernel, and the restricted energy's third nuclear derivatives
along two directions with the hook's own. Plain Rust over the
rebuild's device-free crates (`fb-core`, `fb-basis`, `fb-io`,
`fb-integrals-host`, `fb-stamps`), with faer for the dense linear algebra:
no GPU, no kernel library, no CMake target. Every module is checked
against a committed PySCF reference. It is the base the solvation,
relativistic and grid prototypes are written against.

A cargo package of its own outside the workspace (`fb-host-scf`, lib
`fb_host_scf`), so neither gate builds it. It is developed in the
`gpu-combined` cloud environment (`devtools/gpu-combined.sh`), which
carries cargo and PySCF.

## The interface

What a prototype written against this crate needs (#5664, #5682): every public
item, the hook's contract, how far each test and module reaches here and
how long it takes, and the manifest of a dependent. The modules' own
sections below are the detail and the checks' numbers.

### The public surface

Every matrix is a column-major `&[f64]` / `Vec<f64>`; `nao` is the orbital
set's spherical count, `naux` the fitting set's, `npairs =
pair_count(nao)`. A set is placed on the molecule and
`primitive_normalized()` (`TestMolecule::basis` / `aux` do both). *Contract*
is a `#[debug_requires]`, rendered under the item's `§ Contracts`: it runs
in the debug build (this package's dev profile keeps `debug-assertions`)
and not in release. *Err* is the `fb_core::error_handling::Error` the item
returns, never a panic; *panics* is a closure's or a callee's size check,
always on. The last column's test file is what holds the item's result
against PySCF or a finite difference.

| Item | Takes | Returns | Checks |
|------|-------|---------|--------|
| **`linalg`** | | | `src/linalg/tests.rs` |
| `eigh` | symmetric `a`, `n` | ascending `ε`, `n × n` eigenvectors | contract `a` is `n × n`; Err `numerical` if faer does not converge |
| `eigh_generalized` | symmetric `a`, positive-definite `s`, `n` | `ε`, `C` with `A C = S C ε`, `Cᵀ S C = 1` | contract each is `n × n`; Err `numerical` if `s` has no Cholesky factor or no convergence |
| `cholesky` | symmetric `a`, `n` | lower `L`, `A = L Lᵀ`, upper triangle zero | contract `n × n`; Err `numerical` if not positive definite |
| `solve_lower` | `L` (`n × n`), `n`, `b` (`n × ncols`, in place), `ncols` | `b ← L⁻¹ b` | contract both sizes |
| `solve_lower_transpose` | as `solve_lower` | `b ← L⁻ᵀ b` | contract both sizes |
| `inverse_sqrt` / `sqrt` | symmetric `s`, `n` | `S^{∓1/2}` by the spectrum | contract `n × n`; Err `numerical` at an eigenvalue `<= 0` / `< 0` |
| `unpack_lower` | `n`, the packed `n (n + 1) / 2` triangle | the full symmetric `n × n` | contract the triangle's length |
| **`molecules`** | | | `tests/harness.rs` |
| `TestMolecule` | — | `name`, `molecule` (`fb_basis::molecule::Molecule`, bohr), `basis_name`, `aux_name` | — |
| `TestMolecule::basis` / `aux` | — | the placed, primitive-normalized cc-pVDZ / cc-pVDZ-JKFIT `BasisSet` | Err if the set is not carried or lacks an element |
| `load(name)`, `all()`, `names()` | a key of `molecules.json` | one `TestMolecule`, every closed-shell one in `order`, their names | Err on a missing or malformed entry |
| `open_shell()` | — | triplet methylene and the OH radical | as `all` |
| `reference_dir()` | — | `reference/data/` under the manifest (compile-time path) | — |
| `read_reference(rel)` / `read_json(rel)` | a path under `reference/data/` | a column-major `NpyArray` / a `serde_json::Value` | Err if unreadable |
| **`three_center`** | | | `tests/three_center.rs` |
| `MAX_MOMENTUM`, `AUX_MAX_MOMENTUM` | — | 4 (g) and 8 | a compile-time assert against the Boys tables' order |
| `pair_count(nao)` | `nao` | `nao (nao + 1) / 2` | — |
| `tensor_into(basis, aux, out)` | both sets, `out` of `npairs × naux` | `(μν\|P)` at `lower_index(μ, ν) * naux + P` | contract orbital l `<= 4`, aux l `<= 8`, `out`'s length |
| `contract_density(basis, aux, d)` | any `nao × nao` `D` | `v_P = Σ_μν (μν\|P) D_μν`, `naux` values | contract the two l limits, `D`'s size |
| `contract_aux(basis, aux, q)` | `naux` values `q` | symmetric `F_μν = Σ_P (μν\|P) q_P` | contract the two l limits, `q`'s length |
| `Operator` | — | `Coulomb` (`Default`) or `LongRange { omega }`, `erf(ω r) / r` | — |
| `tensor_into_with(basis, aux, operator, out)` | as `tensor_into` | the tensor under `operator` | the same, and a finite `ω > 0` |
| `metric_with(aux, operator)` | the aux set | `(P\|Q)` under `operator`, its packed lower triangle | contract aux l `<= 8`, a finite `ω > 0` |
| **`three_center_gradient`** | | | `tests/three_center_gradient.rs` |
| `Gradient` | — | `atoms` (`3 natoms`, `3 a + k`), `aux` (`3 naux`, `3 P + k`) | — |
| `atoms_of(set)` | a `BasisSet` | each shell's atom by its grouping, `None` throughout for an ungrouped set | — |
| `contract_product(basis, aux, aux_atoms, d, c)` | `nao × nao` `D`, `naux` `c`, one `Option<usize>` per aux shell | `Σ D_μν c_P ∂(μν\|P)/∂R` | contract the l limits, a grouped orbital set, `aux_atoms`' length and range, `D`'s and `c`'s sizes |
| `contract_gamma(basis, aux, aux_atoms, gamma)` | `Γ` in the tensor's layout | `Σ_k,P Γ_kP ∂(k\|P)/∂R` | the same, `Γ`'s length |
| `contract_gamma_with(basis, aux, aux_atoms, operator, gamma)` | the same, an `Operator` | the same under `operator` | the same, a finite `ω > 0` |
| `contract_metric_with(aux, operator, m)` | the placed aux set, `naux × naux` `M` | `Σ_PQ M_PQ ∂(P\|Q)/∂R` under `operator`, `3 natoms` | contract aux l `<= 8`, a placed set, `M`'s size, a finite `ω > 0` |
| **`three_center_derivative`** | | | `tests/three_center_derivative.rs` |
| `derivative_into(basis, aux, aux_atoms, coordinate, out)` | a coordinate `3 A + k`, `out` in the tensor's layout | `∂(μν\|P)/∂R_x` | contract the l limits, `aux_atoms`' length and range, the coordinate, `out`'s length |
| `derivative_into_with(basis, aux, aux_atoms, operator, coordinate, out)` | the same, an `Operator` | the same under `operator` | the same, a finite `ω > 0` |
| **`three_center_hessian`** | | | `tests/three_center_hessian.rs` |
| `contract_product` / `contract_gamma` | as `three_center_gradient`'s | the `3N × 3N` contraction of `∂²(μν\|P)/∂R∂R'` | the same |
| **`three_center_cubic`** | | | `tests/three_center_cubic.rs` |
| `contract_gamma(basis, aux, gamma, a, b)` | `Γ` in the tensor's layout, two `3N` directions | `Σ_k,P Γ_kP ∂³(k\|P)/∂R∂a∂b`, `3N` values | contract the l limits, both sets on one molecule, `Γ`'s and the directions' lengths |
| **`directional`** | | | `tests/directional.rs` |
| `three_center_along_into(basis, aux, along, out)` | one or two `3N` directions, `out` in the tensor's layout | `(μν\|P)`'s derivative along them | contract the l limits, both sets on one molecule, the directions' count and lengths, `out`'s length |
| `metric_along(aux, along)` | one or two `3N` directions | `(P\|Q)`'s derivative along them, `naux × naux` | contract the l limit, a grouped set, the directions' count and lengths |
| **`jk`** | | | `tests/jk.rs` |
| `CHUNK` | — | 16, the fitting functions per exchange task | — |
| `Fit::new(basis, aux)` | both sets | `B = L⁻¹ (P\|μν)` | Err `numerical` if the metric has no Cholesky factor; `tensor_into`'s contracts |
| `Fit::with_operator(basis, aux, operator)` | the same, an `Operator` | `B` of its integrals, over the metric's directions above `LONG_RANGE_FLOOR` (1e-7) at a long-range one | as `new`; Err `numerical` if the eigensolve does not converge |
| `Fit::nao`, `naux`, `coefficients` | — | the counts; `B`, column-major `naux × npairs` | — |
| `Fit::fitting_coefficients` | — | `C = (P\|Q)⁻¹ (Q\|μν)`, in `B`'s layout | — |
| `jk(&fit, d)` | symmetric `nao × nao` `D`, lower triangle read | `(J, K)`, each exactly symmetric | contract `D`'s size |
| `exchange(&fit, d)` | any `nao × nao` `D`, all of it read | `K_μν = Σ_R Σ_λσ B_R,μλ D_λσ B_R,σν`, not symmetrised | contract `D`'s size |
| **`jk_derivative`** | | | `tests/jk_derivative.rs` |
| `JkDerivative::new(basis, aux, &fit, d, exchange)` | symmetric `nao × nao` `D`, the exchange fraction | what every coordinate shares | contract the sets are the fit's and on one molecule, `D`'s size |
| `JkDerivative::at(coordinate)` | `3 A + k` | `Derivative { j, k }`, `∂J` and `∂K` (`None` at a fraction of 0) | contract the coordinate |
| `second(basis, aux, &fit, d, exchange, a, b)` | `JkDerivative::new`'s, two `3N` directions | `Derivative`, `∂²J` and `∂²K` along them | contract as `new`, the directions' lengths |
| `jk_gradient_pair(basis, aux, &fit, a, b, exchange)` | any two `nao × nao` matrices, the exchange fraction | the nuclear gradient of `⟨a, J[b]⟩ − (x/2) ⟨a, K[b]⟩` at both held fixed, `3N` values | contract as `new`, both matrices' sizes |
| **`one_electron_second`** | | | `tests/one_electron_second.rs` |
| `one_electron_second(molecule, basis, a, b)` | two `3N` directions | `(S_ab, h_ab)`, `nao × nao` | contract orbital l `<= 4`, the basis placed on the molecule, the directions' lengths |
| **`rhf`** | | | `tests/rhf.rs` |
| `EIGENVALUE_FLOOR` | — | 1e-10, S's eigenvalues at or below it dropped | — |
| `Options` | — | `tolerance` 1e-9, `max_iterations` 100, `diis_history` 8, `exchange` 1, `long_range` `None` or `(ω, β)` (`Default`) | contracts `diis_history >= 1`, a finite `exchange`, a finite `ω > 0` and `β` (on `rhf`; `uhf` takes no `long_range`) |
| `Scf` | — | `energy`, `c` (`nao × nmo`), `orbital_energies`, `density`, `fock`, `occupied`, `iterations`, `exchange`, `fit`, `long_range` (`Option<LongRange { omega, beta, fit }>`) | — |
| `Scf::nmo` | — | the orthogonalizer's kept count | — |
| `core_hamiltonian(basis, molecule)` | the set and its molecule | `h = T + V`, `nao × nao` | — |
| `rhf(molecule, basis, aux, core, hook, &options)` | `core` (`nao × nao`), `Option<&mut Hook>` | `Result<Scf>` | contract `core`'s size; Err `config` (open shell), `numerical` (metric, eigensolve, too few orbitals), `max_iterations_exceeded`, the SAD guess's; panics if the hook's matrix is not `nao × nao` |
| **`rhf_gradient`** | | | `tests/rhf_gradient.rs` |
| `NuclearGradient` | — | `total`, `terms` (six, in `fb_integrals_host::df_gradient::TERMS`' order), `hook` (`Option`), each `3 natoms` at `3 A + k`, hartree/bohr | — |
| `rhf_gradient(molecule, basis, aux, &scf, hook)` | an `Scf` over `core_hamiltonian`, `Option<&mut GradientHook>` | `NuclearGradient` | contract the sets are the SCF's and the basis is placed on the molecule; panics if the hook's term is not `3 natoms` |
| **`two_electron_hessian`** | | | `tests/two_electron_hessian.rs` |
| `two_electron_hessian(basis, aux, &fit, d, exchange)` | symmetric `D`, the exchange fraction | `TwoElectronHessian { coulomb, exchange }`, each `3N × 3N` | contract as `JkDerivative::new`, a finite fraction |
| **`two_electron_cubic`** | | | `tests/two_electron_cubic.rs` |
| `two_electron_cubic(basis, aux, &fit, d, exchange, a, b)` | symmetric `D`, the exchange fraction, two `3N` directions | the two energies' third derivative along them, `3N` values | contract as `two_electron_hessian`, the directions' lengths |
| **`rhf_hessian`** | | | `tests/rhf_hessian.rs` |
| `NuclearHessian` | — | `total`, `terms` (five, in `fb_integrals_host::df_hessian::TERMS`' order), `hook` (`Option`), each `3N × 3N`, hartree/bohr²; `iterations` | — |
| `rhf_hessian(molecule, basis, aux, &scf, hook, &options)` | an `Scf` over `core_hamiltonian`, `Option<HessianHook>`, `cphf::Options` | `Result<NuclearHessian>` | contract the sets are the SCF's and placed on the molecule; Err `solve_right_hand_sides`'s; panics if a part of the hook's term or its kernel's matrix has another size |
| **`rhf_cubic`** | | | `tests/rhf_cubic.rs` |
| `rhf_cubic(molecule, basis, aux, &scf, a, b, hook, &options)` | an `Scf` over `core_hamiltonian`, two `3N` directions, `Option<CubicHook>`, `cphf::Options` | the energy's third derivative along the two, `Result` of `3N` values, hartree/bohr³ | contract as `rhf_hessian`, the directions' lengths; Err `solve_right_hand_sides`'s; panics if an array of the hook's has another size |
| **`uhf`** | | | `tests/uhf.rs` |
| `Spin` | — | one spin's `c`, `orbital_energies`, `density` (`D_σ`), `fock`, `occupied` | — |
| `Uhf` | — | `energy`, `alpha`, `beta`, `s_squared`, `iterations`, `exchange`, `fit` | — |
| `Uhf::density` | — | `D_α + D_β` | — |
| `uhf(molecule, basis, aux, core, hook, &options)` | `rhf`'s, the molecule at its own multiplicity, `Option<UhfHook>` | `Result<Uhf>` | as `rhf`; Err `config` if the electrons and the multiplicity do not fit |
| **`uhf_gradient`** | | | `tests/uhf_gradient.rs` |
| `uhf_gradient(molecule, basis, aux, &scf, hook)` | a `Uhf` over `core_hamiltonian`, `Option<UhfGradientHook>` | `NuclearGradient` | as `rhf_gradient` |
| **`uhf_hessian`** | | | `tests/uhf_hessian.rs` |
| `uhf_hessian(molecule, basis, aux, &scf, hook, &options)` | a `Uhf` over `core_hamiltonian`, `Option<UhfHessianHook>`, `cphf::Options` | `Result<NuclearHessian>` | as `rhf_hessian` |
| **`hook`** | | | `tests/hook.rs`, `tests/hook_gradient.rs`, `tests/hook_hessian.rs`, `tests/rhf_cubic.rs`, `tests/uhf_hook_hessian.rs` |
| `Hook<'a>` | `dyn FnMut(&[f64]) -> (Vec<f64>, f64)` | the callee's type ("The hook's contract") | — |
| `SpinHook<'a>` | `dyn FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>, f64)` | the callee's type of a term of `(D_α, D_β)` ("The hook's contract") | — |
| `UhfHook<'a>` | `Total(&mut Hook)` or `Spin(&mut SpinHook)` | what `uhf` takes | — |
| `fixed(matrix, constant)` | a symmetric `nao × nao`, a constant | a hook, `V = matrix`, `E = tr(D V) + constant` | the closure panics at a `D` of another size |
| `Embedding` | — | `potential` (`nao × nao`), `nuclear` (hartree) | — |
| `Embedding::new(basis, molecule, charges)` | `fb_integrals_host`'s `PointCharge`s | the charges' potential and their energy with the nuclei | — |
| `Embedding::hook()` | — | `fixed(potential, nuclear)` | as `fixed` |
| `GradientHook<'a>` | `dyn FnMut(&[f64]) -> Vec<f64>` | the callee's type of the gradient's term ("The hook's contract") | — |
| `SpinGradientHook<'a>` | `dyn FnMut(&[f64], &[f64]) -> Vec<f64>` | the callee's type of a `SpinHook`'s term of the gradient, from `(D_α, D_β)` | — |
| `UhfGradientHook<'a>` | `Total(&mut GradientHook)` or `Spin(&mut SpinGradientHook)` | what `uhf_gradient` takes | — |
| `embedding_gradient(basis, molecule, charges, d)` | the charges, held fixed, and `D` | `Embedding`'s `∂E_term/∂R`, `3 natoms` | contract the basis is placed on the molecule, `D`'s size |
| `HessianTerm` | — | `second` (`3N × 3N`), `potentials` (`3N` matrices `∂V/∂R_x`, `nao × nao`), at `D` held fixed | — |
| `HessianHook<'a>` | `term` (`&mut dyn FnMut(&[f64]) -> HessianTerm`), `kernel` (`Option<&mut Kernel>`) | the callee's Hessian terms ("The hook's contract") | — |
| `SpinHessianTerm` | — | `second` (`3N × 3N`), `potentials` (`[α, β]`, each `3N` matrices `∂V_σ/∂R_x`), at `D_α` and `D_β` held fixed | — |
| `SpinHessianHook<'a>` | `term` (`&mut dyn FnMut(&[f64], &[f64]) -> SpinHessianTerm`), `kernel` (`Option<&mut SpinKernel>`) | a `SpinHook`'s Hessian terms | — |
| `UhfHessianHook<'a>` | `Total(HessianHook)` or `Spin(SpinHessianHook)` | what `uhf_hessian` takes | — |
| `embedding_hessian(basis, molecule, charges, d)` | as `embedding_gradient` | `Embedding`'s `HessianTerm` | contract as `embedding_gradient` |
| `CubicTerm` | — | `third` (`3N`), `potentials` (`3N` matrices `∂V/∂R_x`), `second` (`∂²V` along the two directions), at `D` held fixed | — |
| `CubicHook<'a>` | `term`, `potential_gradient`, `kernel` (`Option<CubicKernel>`), boxed closures | the callee's cubic terms (`hook`'s module doc, "The cubic's terms") | — |
| `CubicKernel<'a>` | `response`, `second`, `derivative`, `gradient` | the kernel, its derivative by `D`, and its nuclear derivative as a matrix and as a gradient | — |
| `embedding_cubic(basis, molecule, charges)` | as `embedding_gradient` | `Embedding`'s `CubicHook`, no kernel | contract the basis is placed on the molecule |
| `quadratic(m, n, λ)` | a symmetric `n × n` `M` | a hook, `V = λ M D M`, `E = λ/2 tr(D M D M)` | contract `m` is `n × n`; the closure panics at a `D` that is not |
| `quadratic_cubic(m, n, λ, natoms)` | the same `M`, held still | `quadratic`'s `CubicHook` | contract `m` is `n × n` |
| `overlap_toy(s, n, λ)` | the overlap `S` | `quadratic` in `M = S` | as `quadratic` |
| **`cphf`** | | | `tests/cphf.rs` |
| `Kernel<'a>` | `dyn FnMut(&[f64]) -> Vec<f64>` | `δD -> δF`, the hook term's response | — |
| `Options` | — | `tolerance` 1e-8, `max_iterations` 100 (`Default`) | — |
| `Response` | — | `solutions` (each `U`, `nvir × nocc`), `densities` (each `δD`), `iterations` | — |
| `product(scf, u, kernel)` | `U` (`nvir × nocc`), `Option<&mut Kernel>` | `H U` | contract `u`'s length; panics if the kernel's matrix is not `nao × nao` |
| `response_density(scf, u)` | `U` | `δD`, `nao × nao` | contract `u`'s length |
| `solve(scf, perturbations, kernel, &options)` | symmetric `nao × nao` `h¹`s | `Result<Response>` | contract each `h¹`'s size; else as `solve_right_hand_sides` |
| `solve_right_hand_sides(scf, right_hand_sides, kernel, &options)` | the `b`s of `H U = b`, each `nvir × nocc` | `Result<Response>` | contract each `b`'s length; Err `numerical` (a gap or curvature `<= 0`), `max_iterations_exceeded`; panics as `product` |
| `dipole_matrices(basis)` | the set | `[M_x, M_y, M_z]` about the origin | — |
| `polarizability(scf, basis, kernel, &options)` | the SCF's set | `Result<[[f64; 3]; 3]>`, `α[k][l]`, a.u. | contract `basis` is the SCF's; `solve`'s |
| **`ucphf`** | | | `tests/ucphf.rs` |
| `SpinKernel<'a>` | `dyn FnMut(&[f64], &[f64]) -> (Vec<f64>, Vec<f64>)` | `(δD_α, δD_β) -> (δF_α, δF_β)`, the hook term's response | — |
| `Response` | — | `cphf`'s, each solution and density a pair `[α, β]` | — |
| `product`, `response_density`, `solve`, `solve_right_hand_sides`, `polarizability` | `cphf`'s of a `Uhf`, each vector or matrix a pair `[α, β]`, `Option<&mut SpinKernel>`, `cphf::Options` | `cphf`'s | `cphf`'s |

No item takes or returns a GPU type, and nothing in the crate is
`unsafe` (`#![forbid(unsafe_code)]`).

### The hook's contract

`### hook` below is the whole of it, with its reasons and checks; in short,
a `&mut Hook` passed to `rhf`:

- is called **once per Fock build** with that build's `D` (`nao × nao`,
  symmetric, `2 C_occ C_occᵀ`), never at an extrapolated density, and may
  keep state (`FnMut`);
- returns `(V[D], E_term[D])`: `V` (`nao × nao`, symmetric; another size
  panics) is added to `F = h + J − K/2`, `E_term` to the energy as it
  stands; the DIIS residual is over the full `F`, and `Scf::fock` and
  `Scf::energy` include the term;
- **owns every ½ and every constant**: the SCF never forms `tr(D V)` of a
  hook's matrix, and a nuclear part (the charges' energy with the nuclei, a
  reaction field's nuclear share) is in `E_term`. For the SCF's point to be
  stationary, `V = ∂E_term/∂D`;
- is not needed for a fixed one-electron term, which goes into `core`.

`uhf` takes either kind of `UhfHook`: `Total`, the same closure called with
`D_α + D_β`, its matrix added to both spins; or `Spin`, a `SpinHook` that
from `(D_α, D_β)` returns `(V_α, V_β, E_term)`, `V_σ` added to `F_σ` alone.
The rules are the same, with `V_σ = ∂E_term/∂D_σ` at the other spin's
density held fixed.

Its term of the nuclear gradient is a second closure, a `GradientHook` passed
to `rhf_gradient`: called once with the converged `D`, it returns
`∂E_term/∂R` at that `D` held fixed, added as it stands. `uhf_gradient`
takes a `UhfGradientHook`: `Total`, the same closure at `D_α + D_β`, or
`Spin`, a closure of `(D_α, D_β)`, both held fixed. That is the whole derivative if `V = ∂E_term/∂D` and the term's own
variables are stationary or their response is in the number; both are the
callee's.

Its linear response, `δD -> δF`, is the `cphf::Kernel` the same caller
passes to `cphf::solve` or `polarizability` (`λ M δD M` for `quadratic`);
without it the response is the plain SCF's, off by 0.87 to 9.4 a.u. in `α`
on the tests' terms (`### cphf`).

Its terms of the nuclear Hessian are a `HessianHook` passed to
`rhf_hessian`: a closure called once with the converged `D`, which returns
`∂²E_term/∂R∂R'` and the `3N` matrices `∂V/∂R_x`, both at that `D` held
fixed, and the same `Kernel`, or `None` if `V` does not depend on `D`.
`uhf_hessian` takes a `UhfHessianHook`: `Total`, the same at `D_α + D_β`, or
`Spin`, a `SpinHessianHook`, whose closure of `(D_α, D_β)` returns the
matrices `∂V_σ/∂R_x` for each spin and whose kernel is a `SpinKernel`.

Its terms of the nuclear cubic are a `CubicHook` passed to `rhf_cubic`, for
the closed shell alone: the term's third derivative and its potential's first
and second at that `D` held fixed, the potential's second derivatives against
a change of `D`, and the kernel with its derivatives by `D` and by the nuclei
(`hook`'s module doc, "The cubic's terms").

### The open shell and the gradients: checks, errors and times

What milestone 110 added, each with the check that holds it, the largest error
its module's section records, and one release run per molecule on the 4-core
cloud container (the timing program's, below; W, F, S, M and O are water,
formaldehyde, H2S, methylene and hydroxyl):

| Function | The check | Bar | Largest seen | Time, seconds |
|----------|-----------|-----|--------------|---------------|
| `uhf` | the energy vs PySCF's DF-UHF, vacuum and embedded | 1e-8 Eh | 5.0e-13 (hydroxyl, embedded) | W 0.032, F 0.076, S 0.067, M 0.029, O 0.018 |
| | `⟨S²⟩` vs PySCF | 1e-6 | 1.2e-9 (methylene, embedded) | |
| | a singlet vs `rhf` | 1e-9 Eh | 1.0e-12 (h2s) | |
| `rhf_gradient` | (a) vs the central difference of the energy | 1e-7 Eh/bohr | 1.8e-9 (h2s) | W 0.039, F 0.121, S 0.169 |
| | vs PySCF's DF-RHF gradient | 1e-7 | 7.0e-12 (formaldehyde) | |
| | net force and torque | 1e-9 | 3.8e-14 (formaldehyde) | |
| `uhf_gradient` | (a) vs the central difference of the energy | 1e-7 | 1.4e-10 (methylene) | W 0.040, F 0.136, S 0.135, M 0.027, O 0.018 |
| | vs PySCF's DF-UHF gradient | 1e-7 | 1.6e-11 (hydroxyl) | |
| | a singlet vs `rhf_gradient` | 1e-9 | 2.2e-14 (formaldehyde) | |
| `embedding_gradient`, by `rhf_gradient`'s hook | (a) vs the central difference of the embedded energy | 1e-7 | 2.6e-9 (h2s) | W 0.003, F 0.008, S 0.010 (the term alone, six charges) |
| | vs PySCF's `qmmm` gradient | 1e-7 | 3.8e-11 (h2s) | |
| | the field in `core` vs in the hook | 1e-9 | 1.5e-14 (formaldehyde) | |

The hook's term of a density-dependent energy is held in
[`experimental/solvation`](../solvation/README.md#scf) (#5681): the total
gradient of the solvated SCF, by this crate's `rhf_gradient`, to 4.1e-9
hartree/bohr against the difference of its energy.

### The cubic and the long-range exchange: checks and errors

What milestone 130 added, each with its check and the largest error `cargo
test --locked --test <file> -- --nocapture` printed for it, in debug; the
bars of the differences are each test's own, derived from its step:

| Function | The check | Bar | Largest seen |
|----------|-----------|-----|--------------|
| `three_center_cubic::contract_gamma` | vs a difference of the second derivatives' contraction (`three_center_cubic`) | 3.7e-9 to 1.9e-6 | 1.5e-11 (water, high l) |
| `directional`, along two directions | vs a difference (`directional`) | 6.4e-10, 2.7e-9 | 1.2e-12 (water, high l) |
| `one_electron_second` | `h` vs a difference (`one_electron_second`) | 4.0e-8 to 1.2e-6 | 4.8e-11 (h2s) |
| `jk_derivative::second` | J and K vs a difference of the first derivatives (`jk_derivative`) | 1.3e-8 to 7.7e-8 | 9.8e-12 (water, K) |
| `jk_gradient_pair` | vs a difference (`jk_derivative`) | 6.2e-8 to 2.9e-7 | 5.2e-11 (formaldehyde) |
| `two_electron_cubic` | vs a difference of `two_electron_hessian`'s product (`two_electron_cubic`) | 5.1e-7 to 3.6e-6 | 1.0e-10 (formaldehyde) |
| `rhf_cubic` | vs the committed difference of `rhf_hessian`'s product (`rhf_cubic`) | 1e-7 hartree/bohr³ | 4.6e-9 (formaldehyde) |
| | under a hook, vs the difference under the same hook | 1e-7 | 4.3e-9 (water, `quadratic`) |
| `rhf`, `Options::long_range` | the energy vs PySCF's (`rhf`) | 1e-8 Eh | 5.1e-13 (water, formaldehyde) |
| | `D`, of its largest element | 1e-6 | 7.1e-10 (formaldehyde) |
| `rhf_gradient`, a long-range SCF | vs the central difference of the energy (`rhf_gradient`) | 1e-7 Eh/bohr | 6.8e-9 (water) |
| | net force | 1e-9 | 1.9e-14 (formaldehyde) |

The hook's cubic of a density functional is
[`experimental/grid`](../grid/README.md#the-kohn-sham-cubic-against-differences-of-the-hessian)'s,
held there to the same bar.

### How far it reaches, and how long it takes

Every restricted test under `tests/` runs on the three closed shells of `molecules.json` (the open-shell ones on its two others); the largest is
formaldehyde (4 atoms, nao 38, naux 186), and the three-centre files add
water in `three_center.py`'s high-l sets (nao 56, naux 131). Each test file's
own time in one `cargo test --locked`, 96 s in all, in debug (this crate at
opt-level 1 over dependencies at 3) on 4 threads of a claude.ai cloud
container, 4 vCPU Intel Xeon @ 2.30GHz, nothing else running on it
(milestone 119):

| Test file | Tests | Largest system | debug |
|-----------|-------|----------------|-------|
| `src/` (`linalg`, the Boys function) | 7 | a random pencil, n = 50 | 0.30 s |
| `tests/harness.rs` | 2 | formaldehyde | 0.01 s |
| `tests/three_center.rs` | 4 | formaldehyde; water high l | 0.16 s |
| `tests/three_center_gradient.rs` | 3 | formaldehyde; water high l | 2.42 s |
| `tests/three_center_derivative.rs` | 2 | formaldehyde; water high l | 4.44 s |
| `tests/three_center_hessian.rs` | 2 | formaldehyde; water high l | 14.93 s |
| `tests/jk.rs` | 4 | formaldehyde | 0.13 s |
| `tests/jk_derivative.rs` | 4 | formaldehyde | 2.77 s |
| `tests/two_electron_hessian.rs` | 4 | formaldehyde | 11.77 s |
| `tests/rhf.rs` | 5 | formaldehyde | 0.34 s |
| `tests/rhf_gradient.rs` | 2 | formaldehyde | 9.75 s |
| `tests/rhf_hessian.rs` | 5 | formaldehyde | 16.74 s |
| `tests/hook.rs` | 3 | formaldehyde | 0.43 s |
| `tests/hook_gradient.rs` | 1 | formaldehyde | 5.34 s |
| `tests/hook_hessian.rs` | 4 | formaldehyde | 17.46 s |
| `tests/cphf.rs` | 5 | formaldehyde | 6.84 s |
| `tests/uhf.rs` | 5 | formaldehyde, as a singlet | 0.8 s |
| `tests/uhf_gradient.rs` | 5 | formaldehyde, as a singlet; methylene | 7.4 s |

At milestone 130 one `cargo test --locked` took 128 s, 107 passed, under the
same conditions (its own container, 4 vCPU Intel Xeon). The table above is
milestone 119's; each file's time now, the new ones among them:

| Test file | Tests | debug |
|-----------|------:|------:|
| `src/lib.rs` | 7 | 0.29 s |
| `tests/cphf.rs` | 5 | 5.47 s |
| `tests/directional.rs` | 2 | 0.31 s |
| `tests/harness.rs` | 2 | 0.01 s |
| `tests/hook.rs` | 3 | 0.36 s |
| `tests/hook_gradient.rs` | 1 | 4.29 s |
| `tests/hook_hessian.rs` | 4 | 12.53 s |
| `tests/jk.rs` | 4 | 0.11 s |
| `tests/jk_derivative.rs` | 7 | 8.52 s |
| `tests/one_electron_second.rs` | 1 | 0.08 s |
| `tests/rhf.rs` | 7 | 0.43 s |
| `tests/rhf_cubic.rs` | 6 | 24.47 s |
| `tests/rhf_gradient.rs` | 3 | 10.52 s |
| `tests/rhf_hessian.rs` | 5 | 12.24 s |
| `tests/three_center.rs` | 6 | 0.18 s |
| `tests/three_center_cubic.rs` | 1 | 0.60 s |
| `tests/three_center_derivative.rs` | 2 | 3.40 s |
| `tests/three_center_gradient.rs` | 4 | 4.36 s |
| `tests/three_center_hessian.rs` | 2 | 12.44 s |
| `tests/two_electron_cubic.rs` | 3 | 3.51 s |
| `tests/two_electron_hessian.rs` | 4 | 10.20 s |
| `tests/ucphf.rs` | 9 | 1.51 s |
| `tests/uhf.rs` | 5 | 0.52 s |
| `tests/uhf_gradient.rs` | 5 | 2.94 s |
| `tests/uhf_hessian.rs` | 5 | 5.34 s |
| `tests/uhf_hook_hessian.rs` | 4 | 2.89 s |

Release was no faster than debug at milestone 108: the debug
profile already optimizes (`## Running it`), so a dependent may test in
debug with every contract on.

**One run of each step, per molecule** (release, 4 threads, the same
container; one run each, by a throwaway timing program over the public
API, not committed). Benzene in cc-pVDZ / cc-pVDZ-JKFIT is no test's: it is
the probe of how far a step reaches past the tests' molecules (a planar
ring at 1.39 Å / 1.09 Å, shifted off the axes), its energy and `α` checked
by nothing.

| Molecule | nao | naux | three-centre build | `Fit::new` | one `jk` | converged RHF (builds) | polarizability |
|----------|-----|------|--------------------|------------|----------|------------------------|----------------|
| water | 24 | 116 | 0.006 s | 0.007 s | 0.3 ms | 0.012 s (14) | 0.010 s |
| formaldehyde | 38 | 186 | 0.019 s | 0.023 s | 1.0 ms | 0.044 s (15) | 0.034 s |
| h2s | 28 | 158 | 0.018 s | 0.016 s | 0.7 ms | 0.031 s (13) | 0.022 s |
| benzene | 114 | 558 | 0.39 s | 0.44 s | 35 ms | 0.90 s (13) | 1.70 s |

The open shell and the gradients, by the same kind of program (#5682; one run
each, seconds): `uhf` in vacuum from the SAD guess to 1e-9, its `Fit`
included (on a closed shell, its singlet), and one gradient of the converged
SCF.

| Molecule | nao | naux | `uhf` (builds) | `rhf_gradient` | `uhf_gradient` | `embedding_gradient` alone |
|----------|-----|------|----------------|----------------|----------------|----------------------------|
| water | 24 | 116 | 0.032 (13) | 0.039 | 0.040 | 0.003 |
| formaldehyde | 38 | 186 | 0.076 (14) | 0.121 | 0.136 | 0.008 |
| h2s | 28 | 158 | 0.067 (13) | 0.169 | 0.135 | 0.010 |
| methylene | 24 | 116 | 0.029 (16) | — | 0.027 | 0.003 |
| hydroxyl | 19 | 93 | 0.018 (15) | — | 0.018 | 0.003 |

In the first table, the build is `three_center::tensor_into`; `Fit::new` builds it again and
solves the metric into it; one `jk` is at the converged density; the RHF
is `rhf` with no hook from the SAD guess to 1e-9, its `Fit` included; the
polarizability is `cphf::polarizability` with no kernel, the three
right-hand sides to 1e-8. The same program in debug gave the same
energies and `α`, and times within 2× of these (benzene: 0.54, 0.50,
0.041, 1.23 and 1.89 s). The modules' own tables agree where they overlap
(`three_center`'s 0.017 s release build of formaldehyde, `rhf`'s 0.053 s
debug SCF).

**What bounds a step.** Nothing is screened, so every step is dense: the
fit's `B` is `8 npairs naux` bytes (29 MB at benzene), `K` is
`O(naux nao³)` per build, and the three-centre build `O(npairs naux)`
shell triples. The l limits are the hard ones: an orbital shell past g or
an aux shell past l = 8 is a contract (`three_center::MAX_MOMENTUM`,
`AUX_MAX_MOMENTUM`). The SAD guess reads the compiled-in stamps, so the
orbital set must be one `fb_io` carries, by name.

### A prototype's `Cargo.toml`

A dependent is a package of its own under `experimental/`, outside the
workspace (the root's `exclude`), as this one is:

```toml
[dependencies]
fb-host-scf = { path = "../host_scf" }
# Only for the types the API names (BasisSet, Molecule, PointCharge, Error):
# Rust needs a direct dependency to name them; host_scf re-exports none.
fb-basis = { path = "../../basis" }
fb-core = { path = "../../core/host" }
fb-integrals-host = { path = "../../integrals/host" }

# A patch is read from the root manifest only, so it is repeated here.
[patch.crates-io]
contracts = { path = "../../vendor/contracts" }

# Profiles too: without these the dependent's debug build runs faer and
# the integrals unoptimized (`## Running it` has the measurements).
[profile.dev.package."*"]
opt-level = 3

[profile.dev.package.<the-dependent>]
opt-level = 1
```

Start its `Cargo.lock` from this package's, so the shared crates resolve
to the same versions. It must build inside the repository:
`fb-integrals-host` is a `compile_error!` without FMA, which the
repository's `.cargo/config.toml` turns on for x86-64; a package outside
the tree needs `RUSTFLAGS="-C target-feature=+fma"`. Tried at #5664: a
package of that manifest, built from the scratchpad with that flag and
this `Cargo.lock`, ran `rhf` through a `quadratic` hook on water, with its
types from a direct `fb-basis`, to the tests' energy, −76.026777804.
`molecules::reference_dir` is this package's own directory, fixed at
compile time, so a dependent reads this package's molecules wherever it
runs; its own references are its own.

## Which prototypes take their SCF from here

The survey of `experimental/` (#5683), one row per directory: where its
Hartree-Fock comes from, whether it builds in the cloud (a cargo package
that links no GPU, kernel or system library), and whether it can take this
crate's. Three could, and since milestone 111 do, each converted by its own
issue and held to `### rhf`'s bars (the energy 1e-8 hartree, D 1e-6 of its
largest element); their rows say what they took before. Two of the three
needed a new PySCF reference: their committed goldens were over the exact
four-centre integrals, 2e-5 hartree from the fitted energy on water, so the
1e-8 bar could not hold against them.

| Directory | Its SCF today | Builds in the cloud | From `fb-host-scf`? |
|-----------|---------------|---------------------|---------------------|
| `aims` | none | yes | No: trajectories on adiabatic states behind an `Electronic` trait, whose own implementation is the model cone. |
| `aims-pyscf` | PySCF, in-process: the SA-CASSCF's start | yes, with a Python (its `build.rs` is the interpreter's rpath) | No: it needs an SA-CASSCF, its gradients, couplings and overlaps, all PySCF's. |
| `blas_workspace_scaling` | none | no, `wwr-sys` | No SCF: a `dtrsm`'s workspace. |
| `ccsd` | a `free-breakfast` device run: its MO store, `orbitals.npy`, `scf.json` | no, `wwr-sys`, `fb-core-gpu` | No: links. |
| `conventional_eri_kernel` | none | no, kernels by `build.sh` | No SCF: four ERI kernels timed. |
| `dag_transitive_closure` | none | no package (Python, HTML) | No SCF: a model of a DAG. |
| `derivative_pass_share` | none, a seeded Γ | no, `fb-core-gpu` | No SCF: kernels timed. |
| `diabatization` | none: the caller's state densities, seeded in its tests | yes | No: its densities are a CASSCF's or a CI's states'. |
| `dlpno` | this crate's; before #5789 a PySCF golden (`mp2/reference/data/molecules/<name>/`): C, ε and E(RHF) of the DF-RHF over cc-pVDZ-JKFIT, the pipeline's input | yes, `dlpno/mp2` | **Yes, #5789** (`dlpno/mp2`): the same DF-RHF run by `rhf` on the six molecules, the golden its reference (`tests/reference.rs`), and the DLPNO-MP2 pipeline from the computed orbitals. |
| `dynamics` | none | yes | No SCF: a model cone. |
| `faer_blas_lapack` | none | no, its `build.rs` links OpenBLAS | No SCF: eigensolvers timed on S and `(P\|Q)`. |
| `full_eri_gradient` | a PySCF golden (`reference/data/<system>_density.npy`), the exact-integral RHF | no, `fb-core-gpu` | No: links, and its RHF is over the four-centre integrals, which this crate has not. |
| `gemm` | none | no, `wwr-sys` | No SCF: a GEMM. |
| `grid` | this crate's, in `ks_scf` (milestones 116 and 119: the SCF, its gradient and Hessian, and the coupled-perturbed solver with the xc kernel), in `uks_scf` (milestone 126: the same of the open shell) and `tests/kohn_sham.rs` (#5788); E_xc, V_xc and their gradient alone, at a PySCF golden (`tests/data/ks_<name>_dm.npy`), a converged RKS/PBE density | yes | **Yes, #5788**: a Kohn-Sham SCF, `ks::vxc` through the hook, which adds `V_xc + K/2` (a pure functional has no exact exchange). Against PySCF's DF-RKS, a new golden: the committed density is over exact J. #5594, which it waited on, is closed. |
| `handle_ring` | none | no, `wwr-sys` | No SCF: BLAS handles. |
| `host_scf` | itself | yes | This crate. |
| `invariant_nevpt2` | PySCF, the start of its DF-SA-CASSCF | no package (Python) | No: Python, and a CASSCF. |
| `mixed_precision_axpy` | none | no, `wwr-sys` | No SCF: an axpy. |
| `mixed_precision_gemm` | none | no, `wwr-sys` | No SCF: a GEMM. |
| `multi_gpu_dsyevd` | none | no, `wwr-sys` | No SCF: an eigensolver. |
| `one_electron_combined` | none | yes | No SCF: integrals against `fb-integrals-host`'s. |
| `one_electron_d3` | none, seeded matrices | yes | No SCF: derivative integrals against central differences. |
| `one_electron_d4` | none, seeded matrices | yes | No SCF: as `one_electron_d3`. |
| `one_electron_gradients` | none, seeded matrices | yes | No SCF: as `one_electron_d3`. |
| `one_electron_hessians` | none, seeded matrices | yes | No SCF: as `one_electron_d3`. |
| `optimize_df_rhf_gradient` | none | no package (`plan.html`) | No SCF: a plan. |
| `optimize_nuclear_hessian` | a `free-breakfast` device run (`orbitals.npy`, `orbital_energies.npy`); its `probe/` runs PySCF's DF-RHF | no, `fb-core-gpu`, `fb-scf` | No: the package links, and the probe is Python. |
| `ozaki2_int8` | none | no, `wwr-sys` | No SCF: a GEMM. |
| `raspt2` | PySCF, the start of its RASCI and RASSCF | no package (Python) | No: Python, and a RASSCF. |
| `rayon_npy` | none | yes | No SCF: file writes. |
| `rayon_npy_direct` | none | yes | No SCF: file writes. |
| `rayon_npy_mmap` | none | yes | No SCF: file writes. |
| `rdm3_digests` | a `free-breakfast` device run's CASSCF root, beside random vectors | no, `fb-core-gpu`, `fb-ci` | No: links, and a CASSCF. |
| `relativistic` | this crate's; before #5787 PySCF goldens: the RHF energies over the X2C, `AtomicX` and DLU core Hamiltonians (`reference/data/{x2c,dlu}/summary.json`), the X2C-RHF densities of its two gradient comparisons, and, still, the RHF under `spin_states`' CASCI | yes | **Yes, #5787**: `rhf` over each core Hamiltonian, by the `core` argument, on water, H2S and HBr. Against PySCF's DF-RHF, a new golden: the committed energies are over exact integrals. The CASCI states stay golden (no CASCI here), and so does HI (no carried JKFIT set has iodine). The fit is def2-universal-JKFIT: cc-pVDZ-JKFIT has no g shell for Br's 3d exchange (#5792). |
| `rocblas_gfx1200` | none | no, hipBLAS by `run.sh` | No SCF: two rocBLAS faults. |
| `sad_factor` | none; the SAD stamps' atomic SCF is `fb-stamps`' | yes | No molecular SCF: it factors the guess `rhf` starts from. |
| `scattering` | PySCF, the start of its SA-CASSCF | no package (Python) | No: Python, and a CASSCF. |
| `step_redundancy` | `free-breakfast` device runs | no package (Python over the binary) | No: it times the binary's CASSCF on a card. |
| `step_tolerances` | `free-breakfast` device runs | no package (Python over the binary) | No: as `step_redundancy`. |
| `subflow` | none | yes | No SCF: a model of the step DAG. |
| `zvector_solves` | `fb-steps` device runs' SA-CASSCF | no, `fb-core-gpu`, `fb-mcscf` | No: links, and a CASSCF. |

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files under `reference/data/`; they need no
Python. The references are regenerated from the worktree root, one at a
time, on two threads:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 uv run --group tools python experimental/host_scf/reference/harness.py
```

and `uv run ruff check` / `uv run ruff format --check` over `reference/`.
A generator writes nothing run-dependent, so a rerun reproduces its files
byte for byte.

**The debug build is optimized** (`Cargo.toml`'s `[profile.dev.package]`
sections, decided at #5657): every dependency at opt-level 3 and this
crate at 1, `debug-assertions` and `overflow-checks` untouched, so every
contract still runs and no bar moves. faer's generics are monomorphized in
this crate, so its eigensolver ran 0.47 s on a cc-pVDZ-JKFIT metric
(n = 186) with the dependencies alone optimized and 6 ms with this crate at
1 as well; this crate at 3 was no faster than at 1. The first build of the
dependencies takes about two minutes; a rebuild of this crate about 8 s.

## The modules

`src/lib.rs` and `Cargo.toml` (with `Cargo.lock`) were fixed for the whole
of milestone 108 by its first issue (#5657): every module was declared, and
every dependency a module may use is already there. A module's issue fills
its own `src/<module>.rs` and its section below, and adds its generator
and test. Milestone 110's modules (`uhf` and the gradients) add their line to
`src/lib.rs` and leave the manifest alone.

| Module | What | Issue |
|--------|------|-------|
| `linalg` | `eigh`, `eigh_generalized(A, S)`, `cholesky`, `solve_lower`, `inverse_sqrt`, `sqrt` and `unpack_lower`: thin faer wrappers on column-major `&[f64]` | #5657 |
| `molecules` | The fixed molecules, the carried cc-pVDZ and cc-pVDZ-JKFIT, and the reference readers | #5657 |
| `three_center` | `(μν\|P)`, spherical, at any l, and its two contractions | #5658 |
| `three_center_gradient` | Its nuclear derivatives, contracted | #5660 |
| `three_center_derivative` | Its nuclear derivative on one coordinate, uncontracted | #6048 |
| `three_center_hessian` | Its second nuclear derivatives, contracted | #6047 |
| `three_center_cubic` | Its third nuclear derivative along two directions, contracted | #6518 |
| `directional` | The derivatives of `(μν\|P)` and of the metric along one or two directions, uncontracted | #6531 |
| `jk` | The fitted J and K of a symmetric density, and the K of any | #5659, #6049 |
| `jk_derivative` | Their nuclear derivatives as matrices, at a fixed density | #6052, #6519, #6522 |
| `one_electron_second` | The second nuclear derivatives of S and h as matrices, along two directions | #6520 |
| `rhf` | The closed-shell DF-RHF | #5661 |
| `rhf_gradient` | The nuclear gradient of the DF-RHF | #5678 |
| `two_electron_hessian` | The fitted J and K energies' second nuclear derivatives at a fixed density | #6051 |
| `two_electron_cubic` | Their third along two directions | #6531 |
| `rhf_hessian` | The nuclear Hessian of the DF-RHF | #6058 |
| `rhf_cubic` | The nuclear cubic of the DF-RHF along two directions | #6548 |
| `uhf` | The open-shell DF-UHF | #5677 |
| `uhf_gradient` | The nuclear gradient of the DF-UHF | #5680 |
| `hook` | The Fock hook, and its term of the gradient | #5662, #5679 |
| `cphf` | The coupled-perturbed solver and the polarizability | #5663 |
| `ucphf` | The unrestricted coupled-perturbed solver and the polarizability | #6274 |
| `uhf_hessian` | The nuclear Hessian of the DF-UHF | #6278 |

### `linalg`

`experimental/relativistic`'s (#5447), with the Cholesky pair added for a
fit's metric: `cholesky` is the lower factor of `A = L Lᵀ`, `solve_lower`
applies `L⁻¹` to an `n × ncols` block in place. faer is called on one
thread; a module's parallelism is its own rayon tasks. Its unit tests hold
`eigh_generalized` on a seeded random pencil at n = 50 to
`‖A C − S C ε‖_F ≤ 1e-12 ‖A‖_F` and `‖Cᵀ S C − 1‖_F ≤ 1e-12`, and
`L Lᵀ = S`, `L⁻¹ L = 1` to 1e-12.

### `three_center`

`(μν|P)` between an orbital and an aux set, spherical on all three
indices, by McMurchie-Davidson: the pair's Hermite expansion carried to
its two shells' harmonics once per primitive pair, the aux shell taken
directly in its harmonics by Hobson's theorem (as `fb-integrals-host`'s
metric), and one loop for every class: orbital shells through g
(`MAX_MOMENTUM`), aux shells through l = 8 (`AUX_MAX_MOMENTUM`), the
tree's limits, Boys order 16 of the 20 its tables reach. An aux set is a
`BasisSet` like any other, so an all-s set of arbitrary exponents and
centres is the same call. The Boys function is `fb-integrals-host`'s
source, symlinked into `src/three_center/` as `experimental/relativistic`'s
`pvp` links it; the Hermite expansion and the Hermite Coulomb table are
that crate's private ones, copied under their own names. All three are
`pub(crate)`, with the shell data, for `three_center_gradient`.

Three entry points:

| Function | What |
|----------|------|
| `tensor_into(basis, aux, out)` | the tensor into a caller's buffer of `pair_count(nao) × naux` |
| `contract_density(basis, aux, d)` | `v_P = Σ_μν (μν\|P) D_μν`, any column-major `nao × nao` `D` (not assumed symmetric) |
| `contract_aux(basis, aux, q)` | `F_μν = Σ_P (μν\|P) q_P`, the column-major `nao × nao` symmetric `F` |

`tensor_into_with` and `metric_with` take the operator, `1 / r` or its
long-range part `erf(ω r) / r`: the same recursion with the Boys argument's
`α` scaled by `θ = ω² / (ω² + α)` and the prefactor by `sqrt(θ)`, applied in
`aux_hermite` alone (#6526).

**The layout.** The pair `(μ, ν)`, `ν <= μ`, is `k = lower_index(μ, ν) =
μ (μ + 1) / 2 + ν`, `pair_count(nao) = nao (nao + 1) / 2` of them, and
`(μν|P)` is at `k * naux + P`: each pair's `naux` values contiguous. That
is the `npairs × naux` matrix row-major, which is the column-major
`naux × npairs` block `linalg::solve_lower` takes as it is, so `jk`'s
`B = L⁻¹ (P|μν)` is solved in place in the tensor's own buffer.

**The tasks.** One rayon task per shell pair `A >= B`. The tensor's rows
of a shell `A` are one contiguous run of the buffer, written from that
row's pair blocks; the contractions fold each pair's block into a partial
result and sum the partials in shell order, so no result depends on the
thread count. Nothing is screened.

**The checks** (`tests/three_center.rs`, against `reference/three_center.py`,
which runs in 0.1 s):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the tensor of each molecule vs `int3c2e`, of the largest element | 1e-10 | 3.0e-14 (formaldehyde) |
| a seeded all-s set, 24 off-atom centres per molecule (exponents log-uniform in 0.05–20, at least 0.7 bohr from an atom), on ghost atoms | 1e-10 | 4.3e-14 (water) |
| water in `three_center.py`'s own sets, orbital s–g with one contracted d, aux s through l = 8 on O and s, f, l = 8 on H (nao 56, naux 131) | 1e-10 | 2.5e-14 |
| both contractions vs the tensor contracted at seeded random `D` (not symmetric) and `q`, of the largest element | 1e-12 | 1.5e-15 (formaldehyde's `v`) |
| the tensor and the metric of water under `erf(ω r) / r`, ω = 0.3 and 0.33, vs `int3c2e` and `int2c2e` in `with_range_coulomb` (`reference/attenuated.py`), absolute | 1e-12 | 4.2e-13 (the metric at 0.33) |
| the same at ω = 1e6 vs the Coulomb ones, of the largest element | 1e-9 | 2.2e-12 (the tensor) |

**The time of one build** (`tensor_into`, timed by the tests' own clock in
each build, on the 4-core cloud container; the debug build is this crate at
opt-level 1, its dependencies at 3):

| Molecule | nao | naux | debug, 1 thread | debug, 4 | release, 1 | release, 4 |
|----------|-----|------|-----------------|----------|------------|------------|
| water | 24 | 116 | 0.018 s | 0.005 s | 0.013 s | 0.004 s |
| formaldehyde | 38 | 186 | 0.076 s | 0.021 s | 0.050 s | 0.017 s |
| h2s | 28 | 158 | 0.068 s | 0.029 s | 0.076 s | 0.014 s |

The debug build is as fast as the release one here, so the later
modules' tests can build a tensor per finite-difference step freely: the
whole test file runs in 0.16 s in debug.

### `three_center_gradient`

The nuclear derivatives of `(μν|P)`, contracted, never the derivative
tensor: on every orbital centre and every aux centre, per atom (`3N`) and
per aux function (`3 naux`), in a `Gradient { atoms, aux }`.

| Function | What |
|----------|------|
| `contract_product(basis, aux, aux_atoms, d, c)` | `Σ_μν,P D_μν c_P ∂(μν\|P)/∂R` over every ordered pair, the column-major `nao × nao` `D` as it is |
| `contract_gamma(basis, aux, aux_atoms, gamma)` | `Σ_k,P Γ_kP ∂(k\|P)/∂R` over the packed pairs `k = lower_index(μ, ν)`, `ν <= μ`, each once, `Γ` in the tensor's layout (the exchange part of a DF gradient is no product) |
| `atoms_of(set)` | each shell's atom by a placed set's grouping, `None` throughout for an ungrouped one |

**The centres.** The orbital set is a placed one, its shells' atoms its
grouping's. An aux shell names the atom it moves with, or none
(`aux_atoms`, one per aux shell; `atoms_of(&aux)` for the fitting set on
the molecule): `atoms` holds each atom's orbital derivatives plus those of
the aux shells naming it, and `aux` every aux function's derivative on its
own centre whatever it names, for a caller with its own centre-to-atom map
(a solvation surface's switching function) to fold.

**How.** A primitive's derivative on its centre is the two neighbouring
momenta, `2a x_A^(i+1) - i x_A^(i-1)`, so the pair's Hermite expansion is
built one momentum up on each side and the six derivative expansions
(`∂/∂A`, `∂/∂B` on each axis) are read off it, carried to the harmonics by
`three_center`'s own transform (`to_harmonics`), against `three_center`'s
aux side (`aux_hermite`) one Hermite order deeper: Boys order 17 at g and
l = 8. Both were extracted from `three_center`'s pair loop for the reuse,
which its tests still hold. The aux centre is by translational invariance,
`∂/∂C = -(∂/∂A + ∂/∂B)` triple by triple, so the sum rule over every centre
holds to rounding by construction and the tests check it. One rayon task
per shell pair, the partials summed in shell order.

**The checks** (`tests/three_center_gradient.rs`; seeded random `D`
(symmetric), `c` and `Γ`; the reference is `three_center`'s tensor at
displaced geometries contracted the same way, so no golden file):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| both forms vs the central difference, every molecule (each aux shell moving with its atom), of the largest element | 1e-7 | 1.4e-10 (H2S, `Γ`) |
| the same on water in `three_center.py`'s sets through g and l = 8 | 1e-7 | 2.6e-11 |
| a seeded all-s set, 16 off-atom centres per molecule naming no atom, the per-aux derivative vs the difference of its own column | 1e-7 | 1.9e-11 (H2S) |
| the translation sum rule over every centre, of the largest element | 1e-12 | 2.7e-14 (H2S) |
| under `erf(ω r) / r`, ω = 0.3, all four systems: a seeded `Γ`'s contraction and a seeded `M`'s with the metric vs the difference, hartree/bohr, by the step's truncation and rounding (#6533) | 7.1e-8 to 2.3e-7; 3.9e-9 to 1.6e-7 | 1.1e-9; 3.8e-10 (formaldehyde) |

The difference is at a step of 1e-3 bohr, by the five-point stencil
(`h⁴`): the three-point one's `h²` truncation at that step is 2e-7 (water)
to 1.6e-6 (the high-l set) of the largest element, cc-pVDZ's tight core
exponents, and falls as `h²` (measured at 2e-3, 1e-3, 5e-4 and 2.5e-4).

**The time of one contraction** (`contract_product`; `contract_gamma` is
the same; debug, on the 4-core cloud container), about 2.5 times a tensor
build:

| Molecule | nao | naux | 1 thread | 4 threads |
|----------|-----|------|----------|-----------|
| water | 24 | 116 | 0.038 s | 0.012 s |
| formaldehyde | 38 | 186 | 0.168 s | 0.045 s |
| h2s | 28 | 158 | 0.166 s | 0.051 s |
| water, high l | 56 | 131 | 0.183 s | 0.056 s |

The test file runs in 2.4 s in debug on 4 threads, almost
all of it the 4 × 6N tensor builds of the differences.

### `three_center_derivative`

`derivative_into(basis, aux, aux_atoms, coordinate, out)`: `∂(μν|P)/∂R_x`
for one nuclear coordinate `x = 3 A + k`, in `tensor_into`'s layout
(`pair_count(nao) × naux`), the orbital and the aux functions both moving
with their atoms (`aux_atoms` as `three_center_gradient` takes it; a shell
that names none stays). A caller that needs every coordinate reuses one
buffer, 1.1 MB on formaldehyde, so nothing grows with `3N`.

**How.** `three_center_gradient`'s own loops (its `Sets`: the primitive
pairs, the one-up Hermite expansions, `∂/∂A` and `∂/∂B`), on the one axis,
and the tensor's packing (`three_center`'s `packed_into`). With `a`, `b`,
`c` 1 for a shell that moves with atom `A`, a triple's derivative is
`(a - c) ∂/∂A + (b - c) ∂/∂B`, so each primitive pair has two expansions,
against the aux shells that move and those that do not, and a triple costs
one Hermite sum, as the integral does. A triple that is all on `A`, or not
on it at all, is an exact zero and is skipped.

**The checks** (`tests/three_center_derivative.rs`; the reference is the
five-point difference of `tensor_into` at h = 1e-3 bohr, so no golden
file). The difference's bar is per system, truncation plus rounding,
`h⁴ / (30 ℓ⁴) max |∂(μν|P)| + 1.5 δ / h`, both derived in
`tests/three_center_common/mod.rs`: `ℓ = 0.1` bohr from the shortest bond,
`δ` from the rounding of the positions times the steepest function of
l >= 1.

| Check | Bar | Largest seen |
|-------|-----|--------------|
| every element of every coordinate, water | 1.10e-9 | 2.6e-12 |
| the same, formaldehyde | 1.34e-9 | 2.7e-12 |
| the same, H2S | 1.74e-9 | 3.5e-12 |
| the same, water in `three_center.py`'s sets through g and l = 8 | 9.9e-10 | 8.0e-12 |
| contracted with a seeded random `Γ` vs `contract_gamma`, all four, every aux shell on its atom and every third one on none, of the largest element | 1e-12 | 1.4e-14 (formaldehyde) |

The largest derivative is 1.9 to 2.8 on the four. One coordinate takes
about one tensor build: 0.007 s (water) to 0.027 s (formaldehyde) in debug.

### `three_center_hessian`

The second nuclear derivatives of `(μν|P)`, contracted, over the orbital
and the aux centres: the symmetric `3N × 3N` matrix, `(3 A + i, 3 B + j)`
at `(3 A + i) * 3N + 3 B + j`.

| Function | What |
|----------|------|
| `contract_product(basis, aux, aux_atoms, d, c)` | `Σ_μν,P D_μν c_P ∂²(μν\|P)/∂R∂R'` |
| `contract_gamma(basis, aux, aux_atoms, gamma)` | `Σ_k,P Γ_kP ∂²(k\|P)/∂R∂R'`, `Γ` in the tensor's layout |

The arguments are `three_center_gradient`'s; an aux shell that names no
atom stays where it is.

**How.** `three_center_gradient`'s loops one order up: the pair's Hermite
expansion two momenta up on each side, and `∂²/∂A∂A`, `∂²/∂B∂B` and
`∂²/∂A∂B` read off it, Boys order 18 at g and l = 8, asserted against the
table's 20 at compile time. The aux centre is by translational invariance.
A triple with shells on two atoms has one second derivative, `+` on the two
diagonal blocks and `-` between them, and is read from the atom that holds
one centre: `∂²/∂A∂A` or `∂²/∂B∂B`, or, where the orbital pair is on one
atom, the pair's rigid motion `T`, the plain expansion two Hermite indices
up. No block is then the small difference of terms of a core exponent's
size. `Γ` is summed with one atom's aux shells first, so the expansions are
contracted once per atom, not once per triple.

**The checks** (`tests/three_center_hessian.rs`; seeded random `D`, `c` and
`Γ`; the reference is the five-point difference of
`three_center_gradient`'s contractions at h = 1e-3 bohr, so no golden
file). The difference's bar is `three_center_derivative`'s formula, `δ` now
a contracted gradient's: the element's rounding, times the steepest orbital
shell's `‖∇φ‖`, times `‖Γ ∘ (μν|P)‖_F`, a sum of random signs.

| Check | Bar | Largest seen |
|-------|-----|--------------|
| both forms vs the difference, water (largest element 36) | 2.0e-8 | 8.8e-11 |
| the same, formaldehyde (28) | 3.2e-8 | 2.2e-10 |
| the same, H2S (15) | 8.6e-8 | 2.9e-10 |
| the same, water in `three_center.py`'s sets through g and l = 8 (95), with every third aux shell on no atom too | 1.3e-8 | 2.9e-10 |
| the matrix's asymmetry, all four | 1.9e-13 | 1.8e-15 |
| its rows' sums over the atoms, all four | 1.9e-13 | 3.3e-14 |
| `contract_product` vs `contract_gamma` at `Γ = D c`, relative | 1e-12 | 0 (they share the sum) |

The bars are per system and form; the table has each row's tightest.

One contraction takes 0.01 to 0.02 s on water, 0.04 s on formaldehyde and
0.02 to 0.03 s on H2S in debug.

### `jk`

`J` and `K` of a symmetric AO density under density fitting. A `Fit` is
built once per geometry, `Fit::new(basis, aux)`: `three_center`'s tensor,
`fb-integrals-host`'s metric `(P|Q) = L Lᵀ`, and `B = L⁻¹ (P|μν)` solved
into the tensor's own buffer by `linalg::solve_lower` (column-major
`naux × npairs`, `Fit::coefficients`). After that neither matrix costs a
solve:

| Function | What |
|----------|------|
| `Fit::new(basis, aux)` | `B`; an error, never a panic, if the metric has no Cholesky factor |
| `jk(&fit, d)` | `(J, K)`, `J = Bᵀ (B d)`, `K = Σ_R B_R D B_R`, each column-major `nao × nao` and exactly symmetric |
| `exchange(&fit, d)` | `K_μν = Σ_R Σ_λσ B_R,μλ D_λσ B_R,σν` of any `D`, all of it read and `K` as summed (#6049) |

The closed-shell convention is the caller's (`F = h + J − K/2`). The
density is any symmetric matrix, not an occupied-orbital factor (a
coupled-perturbed or open-shell density is not positive), and only its
lower triangle is read, as `linalg` reads a symmetric input. `K` is
summed over the fitting functions in chunks of 16, one rayon task each,
the partials added in order, so no result depends on the thread count.

**A nonsymmetric density**, a transition density of an excitation's `A`
and `B` matrices, goes to `exchange`: `jk` would read its lower triangle
alone. `K[Dᵀ] = K[D]ᵀ`. J has no such entry, since `J[D]` is `J` of
`(D + Dᵀ) / 2`.

**The checks** (`tests/jk.rs`, against `reference/jk.py`, which runs in
0.1 s): PySCF's `df.DF(mol, auxbasis).get_jk` at two seeded random
symmetric densities per molecule (uniform in [-1, 1), symmetrized),
written beside them.

| Check | Bar | Largest seen |
|-------|-----|--------------|
| J and K of each molecule and density vs `get_jk`, of the largest element | 1e-8 | 3.2e-13 (water's J) |
| a density whose upper triangle is NaN gives the same J and K, bit for bit | exact | — |
| `exchange` at three seeded nonsymmetric densities on water vs the explicit `Σ_λσ (μλ\|σν) D_λσ` over `Fit::coefficients`, per element | `m ε S`, the two sums' roundings (`m = 2 naux + nao² + 2 nao + 1`) times the sum of absolute values: at most 3.5e-12 | 7.6e-3 of the bar; 2.1e-15 of K's largest |
| `K[Dᵀ]` vs `K[D]ᵀ`, of the largest element | 1e-12 | 4.0e-16 (water) |
| `exchange` at a symmetric `D` vs `jk`'s K, of the largest element | 1e-12 | 1.6e-16 (water) |

The bar is `κ(P|Q) ε` at the issue's κ ≈ 1e8; the test prints each κ, and
cc-pVDZ-JKFIT's on these molecules is smaller: 2.4e6 (water), 3.4e6
(formaldehyde), 1.3e7 (H2S).

**A density goes to PySCF the other way from a matrix element.** A tree
function is `d` times PySCF's, so a density's coefficients carry to PySCF
times `d d`, while `common.TreeMole.from_tree` divides by it (the inverse
of `to_tree`, right for a matrix element). `jk.py` carries its densities
with `TreeMole.density_to_pyscf` (its own `pyscf_density` until #5661
moved it into `common.py`, the goldens unchanged byte for byte); through
`from_tree` J and K moved by 3e-7 to 2.6e-6 of their largest element, far
past the bar.

**The time** (debug, the 4-core cloud container, the tests' own clock):
`Fit::new` 0.006 s (water), 0.024 s (formaldehyde), 0.020 s (H2S); one
`jk` call 1 ms or less on each. The whole test file runs in 0.3 s.

### `jk_derivative`

`JkDerivative::new(basis, aux, fit, density, exchange)` and its
`.at(coordinate)`: `∂J[D]/∂R_x` and `∂K[D]/∂R_x` as symmetric `nao × nao`
matrices for the nuclear coordinate `x = 3 A + k`, `D`'s elements held
fixed, in a `Derivative { j, k }`. `k` is `∂K` itself, not scaled, and
`None` at an exchange fraction of 0, where it is not built. The two-electron
part of a perturbation's Fock matrix is `j − (exchange / 2) k`.

**How.** With `C = (P|Q)⁻¹ (Q|μν)` and one tensor a coordinate,
`Z = ∂(P|μν) − ½ ∂(P|Q) C`, the fitted integrals' derivative is
`Zᵀ C + Cᵀ Z`, so no coordinate costs a solve: `∂J` is two matrix-vector
products and `∂K = X + Xᵀ`, `X = Σ_P Z_P D C_P`, `D C_P` formed once.
`∂(P|μν)` is `three_center_derivative`'s and `∂(P|Q)` is
`fb-integrals-host`'s `metric_derivative_into` with the atoms' signs.
Nothing grows with `3N`.

**The checks** (`tests/jk_derivative.rs`; a seeded random symmetric `D`; the
reference is the five-point difference of `jk` with the fit rebuilt at each
geometry, h = 1e-3 bohr). The bar is `three_center_derivative`'s formula,
`δ` the integrals' rounding carried through the fit
(`tests/two_electron_common/mod.rs`, `Sizes`).

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `∂J`, `∂K` element by element, water | 2.5e-9, 2.5e-9 | 1.2e-11, 8.7e-12 |
| the same, formaldehyde | 6.4e-9, 2.6e-9 | 1.4e-11, 1.3e-11 |
| the same, H2S | 5.4e-9, 3.2e-9 | 4.9e-12, 3.2e-12 |
| `½ tr(D ∂J)`, `−¼ tr(D ∂K)` vs `rhf_gradient`'s terms, relative | 1e-11 | 1.5e-14, 2.7e-14 |

The largest elements are 0.8 to 2.8. A coordinate takes 0.02 to 0.05 s in
debug, with the other molecules' tests running beside it.

### `rhf`

The closed-shell DF-RHF: `rhf(molecule, basis, aux, core, hook,
&options) -> Result<Scf>` (`hook` an `Option<&mut hook::Hook>`, `None`
for the plain SCF; `### hook` below), `F = h + J − K/2` with `J`, `K` from `jk` over a `Fit` it
builds, `core` the one-electron Hamiltonian as the caller's column-major
`nao × nao` matrix. `core_hamiltonian(basis, molecule)` is `T + V` from
`fb-integrals-host`; a prototype that replaces it (X2C, a fixed external
field) passes its own.

| Item | What |
|------|------|
| `Options` | `tolerance` 1e-9 (the residual's largest element), `max_iterations` 100 and `diis_history` 8 (the tree's `[scf]` defaults), `exchange` 1 (the fraction x of exact exchange, #5881) |
| `Scf` | `energy` (nuclear repulsion in), `c` (`nao × nmo`), `orbital_energies`, `density`, `fock`, `occupied`, `iterations`, `exchange`, `fit` |
| `core_hamiltonian(basis, molecule)` | `T + V`, column-major `nao × nao` |
| `EIGENVALUE_FLOOR` | 1e-10, `fb-scf`'s: S's eigenvalues at or below it are dropped |

The choices are the tree's SCF's: the SAD density from the compiled-in
stamps (`fb_stamps::sad_density` over `fb_io::sad::builtin_sad_density`,
for a basis resolved by name, as the `guess` step), its Fock matrix the
first build; the orthogonalizer over S's eigenvalues above `fb-scf`'s
floor, here canonical (`X = U λ^{-1/2}`, `nao × nmo`) where the tree's is
symmetric; Pulay's DIIS on `e = Xᵀ (F D S − S D F) X` over the last 8
pairs, the guess's kept, by the bordered solve, the newest `F` alone at a
pivot under 1e-14 (`fb_recipes::diis_solve`'s) of the Gram over its
largest diagonal. That scale is #5663's: the coefficients do not move
with it, but an absolute pivot read every subspace as singular once
`‖e‖²` fell under 1e-14, so the DIIS went off near a 1e-9 residual and
the overlap toy's SCF stalled at a 9e-3 residual short of 1e-10 on
formaldehyde (the build counts below are after it). The loop stops when the
residual's largest element is under `tolerance`; then `D`, `F` and the
energy are the last build's (`F = F[D]`), `C` and `ε` that `F`'s own
eigenpairs. A run that does not converge is `MaxIterationsExceeded`, an
open shell `InvalidConfig`, never a panic.

**A term of the caller's** has one seam (#5662): each turn takes its
two-electron part `G` and its energy from one closure of `D`, so a hook's
Fock term and its own energy are added there, and the residual and the
DIIS see the full `F`.

**The exchange fraction** (#5881): `Options::exchange` = x makes the
Fock matrix `F = h + J − (x/2) K` and the energy
`tr(D h) + ½ tr(D J) − (x/4) tr(D K)`, what a Kohn-Sham functional keeps of
the exact exchange; its own term comes by the hook. At x = 0 no K is
built. The `Scf` records its x, and `cphf` takes its response at that x; the
exchange-correlation kernel's part is the caller's (`### cphf`).

**The long-range exchange** (#6534): `Options::long_range` = `(ω, β)` adds
`−(β/2) K_lr` to `F` and `−(β/4) tr(D K_lr)` to the energy, `K_lr` the
exchange of `erf(ω r) / r`: PySCF's `x*HF + β*LR_HF(ω)`. It is fitted in the
same set over the attenuated integrals and metric (`Fit::with_operator`).
That metric is singular to working precision, so its inverse is PySCF's,
over the eigenvalues above 1e-7, and the floor is PySCF's because the energy
moves with it, by up to about 2e-8 hartree. The gradient takes it; `cphf`,
`rhf_hessian` and `uhf` refuse it by a contract.

**The checks** (`tests/rhf.rs`, against `reference/rhf.py`: PySCF's
`scf.RHF(mol).density_fit(auxbasis=…)` to `conv_tol` 1e-12 and
`conv_tol_grad` 1e-10, which runs in 0.5 s; D carried to the tree by
`density_to_tree`):

| Molecule | ΔE (bar 1e-8 Eh) | D, of its largest (bar 1e-6) | ε, largest | builds (PySCF's cycles) | time |
|----------|------------------|------------------------------|-----------|-------------------------|------|
| water | 2.6e-13 | 3.2e-10 | 1.7e-10 | 14 (30) | 0.016 s |
| formaldehyde | 5.1e-13 | 6.5e-10 | 3.9e-10 | 15 (37) | 0.053 s |
| h2s | 1.4e-12 | 6.6e-10 | 5.7e-11 | 13 (33) | 0.043 s |

At an exchange fraction (#5881), the energy at the same bar, and at x = 0.2
the central difference of the energy along a seeded rotation against
`⟨F, δD⟩`, at the converged orbitals (both zero) and at the Hartree-Fock
ones (both of order 0.1), within the difference's own h² and rounding error:

| Molecule | ΔE, x = 0 | ΔE, x = 0.2 | builds (PySCF's cycles) | dE/dt − ⟨F, δD⟩, larger of the two (bar) |
|----------|-----------|-------------|-------------------------|------------------------------------------|
| water | 3.0e-13 | 3.4e-13 | 12, 11 (37, 25) | 1.3e-9 (1.2e-8) |
| formaldehyde | 4.3e-13 | 5.1e-13 | 15, 13 (73, 56) | 9.8e-10 (2.9e-8) |
| h2s | 2.2e-12 | 1.1e-12 | 13, 12 (41, 36) | 6.5e-9 (5.0e-8) |

With the long-range exchange at CAM-B3LYP's `(x, β, ω)` = (0.19, 0.46, 0.33)
and wB97X's (0.157706, 0.842294, 0.3), against PySCF's density-fitted RKS
with no semilocal part, ΔE is at most 5.1e-13 hartree (bar 1e-8) and D within
7.1e-10 of its largest element (bar 1e-6) on water and formaldehyde.

The orbital energies, `|D S D / 2 − D|` (1.1e-14 at worst) and
`|Cᵀ S C − 1|` (2.8e-14) are printed, not gated. A run held to 3 builds
is an error, and the water cation (doublet) is refused. Times are debug
on the 4-core cloud container, the tests' own clock, the `Fit` included;
the whole test file runs in 0.34 s.

### `rhf_gradient`

`rhf_gradient(molecule, basis, aux, &scf, hook) -> NuclearGradient`: the
nuclear gradient of a converged `rhf` over `core_hamiltonian`, with the
derivative of whatever else the SCF ran with from `hook`, an
`Option<&mut hook::GradientHook>` (`### hook`, "The gradient's term"). The SCF is variational
in `D`, so there is no response beyond the energy-weighted density
`W = ½ D F D`:

```text
dE/dR = Σ D ∂T + Σ D ∂V − Σ W ∂S + ∂E_nuc + Σ Γ_μν,P ∂(μν|P) + Σ Ω_PQ ∂(P|Q)
```

`NuclearGradient` holds the `total` and the six `terms`, in the order and by
the names of `fb_integrals_host::df_gradient::TERMS`, each `3 natoms` values
at `3 A + k` in hartree/bohr, and the caller's term as `hook`. That module's `one_electron_terms`,
`two_electron_term` and `sum` are the assembly. With the fitting coefficients
`C_P,μν = Σ_Q (P|Q)⁻¹ (Q|μν)`, which `Fit::fitting_coefficients` gives from
the factor the `Fit` now keeps:

| Term | `Γ` | `Ω` |
|------|-----|-----|
| Coulomb | the product `D_μν c_P`, `c_P = Σ C_P,μν D_μν` | `−½ c_P c_Q` |
| exchange | `−½ (D C_P D)_μν` | `−½ Σ_μν Γ_P,μν C_Q,μν` |

The exchange row is times the fraction the SCF converged with,
`Scf::exchange` (#5885); at 0 neither of its parts is built and its term is
zero. The fitting functions move with their atoms, so PySCF's
`auxbasis_response = True` is the same quantity.

**The checks** (`tests/rhf_gradient.rs`, at SCFs converged to 1e-10, against
`reference/rhf_gradient.py`, 1.2 s; hartree/bohr):

| Molecule | largest component | vs the central difference (bar 1e-7) | vs PySCF (bar 1e-7) | net force, torque (bar 1e-9) | time |
|----------|-------------------|--------------------------------------|---------------------|------------------------------|------|
| water | 0.011557 | 2.8e-10 | 2.0e-12 | 2.7e-15, 2.6e-15 | 0.05 s |
| formaldehyde | 0.029218 | 7.3e-10 | 7.0e-12 | 3.8e-14, 2.3e-14 | 0.21 s |
| h2s | 0.003660 | 1.8e-9 | 6.7e-12 | 2.4e-14, 1.9e-14 | 0.26 s |

The difference is of `rhf`'s energy at a step of 1e-3 bohr, by the five-point
stencil. The three-point one's `h²` truncation at that step is past the bar
on two of the three (2.7e-7, 1.7e-7, 8.8e-8), as `three_center_gradient`'s
is. The times are debug, one run each. The test file is 9.8 s, the
differences' 120 SCFs nearly all of it.

At an exchange fraction (#5885), the same two bars, `rhf_gradient.py`'s
`J − (x/2) K` in the SCF and in the gradient:

| Molecule | x | largest component | vs the central difference | vs PySCF |
|----------|---|-------------------|---------------------------|----------|
| water | 0, 0.2 | 0.249182, 0.198147 | 3.6e-10, 3.7e-10 | 5.4e-12, 1.2e-11 |
| formaldehyde | 0, 0.2 | 0.340085, 0.269371 | 4.5e-10, 4.9e-10 | 5.2e-11, 9.0e-12 |
| h2s | 0, 0.2 | 0.165901, 0.136318 | 1.7e-9, 1.7e-9 | 1.9e-12, 1.7e-13 |

With a long-range exchange (#6552), `K_lr`'s derivative is in the exchange
term, `Γ` and `Ω` at `β/4` over its own fit against the attenuated
derivatives. Projected on three seeded unit directions, at CAM-B3LYP's and
wB97X's `(x, β, ω)` on water and formaldehyde, it is within 6.8e-9
hartree/bohr of the energy's difference (bar 1e-7), and the net force is
1.9e-14 at most (bar 1e-9). The derivative takes the directions the
attenuated metric's fit keeps as fixed, as PySCF's does; their mixing with
the dropped ones is about 1e-8 hartree/bohr.

`tests/common/mod.rs` holds what the gradients' tests share: the displaced
molecule, the central difference and the invariances.

### `two_electron_hessian`

`two_electron_hessian(basis, aux, fit, density, exchange)`: the `3N × 3N`
second derivatives of `½ tr(D J[D])` and `−(x/4) tr(D K[D])` with `D`'s
elements held fixed, `x` any fraction of exact exchange, apart in a
`TwoElectronHessian { coulomb, exchange }`, the second signed and scaled as
it adds. At `x = 0` it is zero and nothing of it is built.

**How.** Each energy is one quadratic form `½ s ⟨A, M⁻¹ A⟩` of
`A = (P|μν)` over `M = (P|Q)`, so with `C = M⁻¹ A` and `G_x = A_x − M_x C`

```text
E_xy = s ⟨C, A_xy⟩ − ½ s ⟨C, M_xy C⟩ + s ⟨G_x, M⁻¹ G_y⟩
```

The first two terms are `rhf_gradient`'s own `Γ` and `Ω` against the second
derivatives (`three_center_hessian`, `fb-integrals-host`'s
`metric_hessian`); the third, with `W_x = L⁻¹ G_x`, is the Gram matrix of
the first ones, the fitting coefficients' response included. The exchange
holds all `3N` tensors `W_x`, 13 MB on formaldehyde; the Coulomb part
`naux` numbers a coordinate.

**The checks** (`tests/two_electron_hessian.rs`; a seeded random symmetric
`D`, `x` = 1 and 0.2; the reference is the five-point difference of
`rhf_gradient`'s Coulomb and exchange terms, the fit rebuilt at each
geometry, h = 1e-3 bohr). The bars are `jk_derivative`'s, with one factor of
the steepest orbital shell's `‖∇φ‖` for the gradient's rounding.

| Check (Coulomb; exchange at `x` = 1; at 0.2) | Bar | Largest seen |
|-------|-----|--------------|
| vs the difference, water | 4.8e-8; 1.6e-8; 3.2e-9 | 1.1e-10; 3.3e-11; 6.5e-12 |
| the same, formaldehyde | 5.4e-8; 3.0e-8; 6.1e-9 | 8.3e-11; 6.5e-11; 1.3e-11 |
| the same, H2S | 2.1e-7; 7.4e-8; 1.5e-8 | 4.1e-10; 1.7e-10; 3.5e-11 |
| asymmetry, the three molecules | 5.5e-12; 2.1e-12; 4.2e-13 | 8.9e-16; 2.5e-13; 5.6e-14 |
| rows' sums over the atoms | 5.5e-12; 2.1e-12; 4.2e-13 | 3.3e-14; 3.7e-13; 1.3e-13 |

The bars are per molecule; the last two rows give the tightest. The largest
elements are 7.8 to 13 (Coulomb) and 3.4 to 8.9 (exchange at `x` = 1).

### `rhf_hessian`

`rhf_hessian(molecule, basis, aux, &scf, hook, &options) -> Result<NuclearHessian>`:
`d²E/dR dR'`, `3N × 3N`, at a converged `Scf` and its own exchange fraction,
the coupled-perturbed equations solved to `options` (`cphf::Options`). The
terms are apart, by `fb_integrals_host::df_hessian::TERMS`' names, and a
caller's term's second derivative is in `hook` (`### hook`). An `Scf` does
not record that it ran with a hook, so one whose `HessianHook` is not passed
gets a Hessian that lacks the term.

**How.** The fixed-density part is `fb-integrals-host`'s second derivatives
of T, V, S and the nuclear repulsion at `D` and `W = ½ D F D`, and
`two_electron_hessian`. The response part is one right-hand side per
coordinate for `cphf::solve_right_hand_sides`: with `F^x` the Fock matrix's
derivative at fixed `D` (`one_electron_derivative`'s matrices and
`jk_derivative`'s) and `∂D_oo = −2 C_occ S^x_oo C_occᵀ` the density's change
that keeps the orbitals orthonormal,

```text
H U = −C_virᵀ (F^x + G[∂D_oo]) C_occ + C_virᵀ S^x C_occ ε_occ,
E_xy += Σ ∂_yD F^x − Σ ∂_yW S^x.
```

The module doc has the derivation. The matrix is not symmetrized: its
asymmetry is the equations' residual.

**The checks** (`tests/rhf_hessian.rs`, SCFs at 1e-10; the difference is the
five-point one of `rhf_gradient` at 1e-3 bohr, each point its own SCF;
PySCF's is `df.hessian.rhf` with `auxbasis_response = 2`,
`reference/rhf_hessian.py`, 28 s, on water 3.6e-8 from the difference of
PySCF's own gradient; hartree/bohr²):

| Molecule, fraction | vs the difference (1e-6) | vs PySCF (1e-6) | asymmetry (1e-7) | row sums (1e-7) |
|---|---|---|---|---|
| water, 1 | 3.8e-9 | 3.6e-8 | 2.3e-9 | 4.3e-12 |
| formaldehyde, 1 | 8.3e-8 | 5.2e-8 | 8.2e-9 | 2.5e-11 |
| H2S, 1 | 2.2e-9 | 6.8e-9 | 2.7e-9 | 2.8e-10 |
| water, 0 | 2.1e-9 | | 9.7e-10 | 3.8e-11 |
| water, 0.2 | 8.0e-10 | | 6.9e-10 | 2.4e-11 |

The largest elements are 0.32 to 0.87. A Hessian takes 99 to 159 products of
the orbital Hessian, about 12 a coordinate. The test file runs in 17 s in
debug.

### `rhf_cubic`

The third nuclear derivative of the converged DF-RHF energy contracted with
two directions, the third coordinate free, at the SCF's exchange fraction.
By the 2n + 1 rule it takes the `3N` first-order responses `rhf_hessian`
solves and nothing of second order; the module doc is the derivation, term by
term. Where the free coordinate is in an integral the term is a contraction
(`two_electron_cubic`, the contracted Hessians at first-order densities,
`jk_gradient_pair`); where it is in a response, each coordinate traces its
own density with matrices built once for the two directions
(`one_electron_second`, `jk_derivative::second`).

**The checks** (`tests/rhf_cubic.rs`; the three molecules at `x` = 1, 0.2 and
0, two seeded pairs of directions each, SCF and responses to 1e-11; the
reference, `reference/data/rhf_cubic/`, is the five-point difference of
`rhf_hessian`'s product by `experimental/grid`'s
`grid_ks_cubic_reference`).

| Check | Bar | Largest seen |
|-------|-----|--------------|
| vs the difference | 1e-7 hartree/bohr³ | 4.6e-9 |
| symmetry in the two directions, at `x` = 0.2 | 1e-9 | 3.1e-15 |
| the sum over the atoms | 1e-9 | 2.7e-12 |
| water in a hook's term, vs the difference under the same: point charges; a quadratic term; one cubic in `D` and in a matrix that moves | 1e-7 | 1.9e-9; 4.3e-9; 3.5e-9 |

### `uhf`

The open-shell DF-UHF: `uhf(molecule, basis, aux, core, hook, &options) ->
Result<Uhf>`, `rhf`'s arguments and options, at the molecule's own
multiplicity. `F_σ = h + J[D] − x K[D_σ] + V_σ`, `D_σ = C_occ C_occᵀ` of each
spin, over `rhf`'s `Fit`, `jk`, orthogonalizer, DIIS and stopping rule.

| Item | What |
|------|------|
| `Uhf` | `energy`, `alpha` and `beta` (each a `Spin`), `s_squared` (`⟨S²⟩`), `iterations`, `exchange`, `fit` |
| `Uhf::density()` | the total `D_α + D_β` |
| `Spin` | `c`, `orbital_energies`, `density`, `fock`, `occupied` |

- **The start** is the SAD density split by the occupation,
  `D_σ = (N_σ / N) D_SAD`. At a singlet the two spins start equal and stay
  so, so the run is the RHF's; a broken-symmetry singlet is not looked for.
- **The DIIS** extrapolates both spins with one set of coefficients, over
  the two Fock matrices and the two residuals side by side.
- **The exchange fraction** x is `Options::exchange`, as `rhf`'s, and the
  `Uhf` records it: the energy is `tr(D h) + ½ tr(D J) −
  (x/2) Σ_σ tr(D_σ K[D_σ]) + E_term + E_nuc`, and at x = 0 no K is built.
- **The hook** is a `UhfHook`, called once per build: `Total`, `rhf`'s own
  closure of the **total** density, its matrix added to both spins, or
  `Spin`, a closure of `(D_α, D_β)` that returns a matrix for each spin and
  the energy, for a term that sees the spins apart.
- An electron count and a multiplicity that do not fit are an
  `InvalidConfig`.

**The checks** (`tests/uhf.rs`, against `reference/uhf.py`, PySCF's
`scf.UHF(mol).density_fit`, 1.2 s): `molecules.json`'s two open shells,
triplet methylene and the OH radical, in vacuum and in six seeded point
charges (drawn as `hook.py`'s) through `Embedding::hook`. A UHF has more
than one stationary point, so the golden is the one PySCF's stability
analysis finds no way down from; the embedded OH has another, 4.0e-3 hartree
higher, which that analysis leaves.

| Molecule | | E | ΔE (bar 1e-8) | `⟨S²⟩` | Δ (bar 1e-6) | builds |
|----------|-|---|---------------|--------|--------------|--------|
| methylene | vacuum | −38.926703026352 | 1.7e-13 | 2.015783 | 7.3e-10 | 16 |
| methylene | embedded | −38.932258461019 | 2.2e-13 | 2.015190 | 1.2e-9 | 17 |
| hydroxyl | vacuum | −75.393837460636 | 3.4e-13 | 0.754599 | 4.6e-11 | 15 |
| hydroxyl | embedded | −75.421802488202 | 5.0e-13 | 0.754489 | 8.8e-10 | 28 |

On every closed-shell molecule the singlet `uhf` is `rhf` at the exchange
fractions 1, 0.2 and 0, the energy and `D_σ = D / 2` both under 1e-9,
`⟨S²⟩` zero to 5e-14. At x = 0.2 with a spin hook quadratic in `D_α − D_β`,
triplet methylene's energy has the slope `⟨F_σ, δD_σ⟩` along a rotation of
either spin's orbitals, zero at the converged ones. One run is 0.10 to
0.13 s in debug on the 4-core cloud container; the test file 0.8 s.

### `uhf_gradient`

`uhf_gradient(molecule, basis, aux, &scf, hook) -> NuclearGradient`:
`rhf_gradient`'s assembly over the two spin densities. The one-electron terms
and the Coulomb `Γ` are at the total density, the exchange's `Γ` is summed
over the spins, `−x Σ_σ D_σ C_P D_σ`, before the one contraction, and
`W = Σ_σ D_σ F_σ D_σ`. `x` is the `Uhf`'s own exchange fraction; at 0 neither
`Γ` nor `Ω` of the exchange is built. The hook is a `UhfGradientHook`, called
once: `Total` with the total density, or `Spin` with `(D_α, D_β)`.

**The checks** (`tests/uhf_gradient.rs`, at SCFs converged to 1e-10, against
`reference/uhf_gradient.py`, PySCF's with the fitting set's response, 1.2 s;
hartree/bohr):

| Molecule | largest component | vs the central difference (bar 1e-7) | vs PySCF (bar 1e-7) | time |
|----------|-------------------|--------------------------------------|---------------------|------|
| methylene | 0.004762 | 1.4e-10 | 1.3e-12 | 0.11 s |
| hydroxyl | 0.009094 | 1.2e-10 | 1.6e-11 | 0.12 s |
| methylene, embedded | 0.010352 | 1.2e-10 | — | — |

On every closed-shell molecule at a singlet it is `rhf_gradient` at x = 1 and
0.2 (the bar is 1e-9). Methylene at x = 0.2 and 0, and at 0.2 with the charges
seen by the α electrons alone through the spin hooks, is held to the same
difference and bar. The difference is `rhf_gradient`'s
five-point one (the three-point one's truncation is 2.0e-7 on methylene), the
times debug. The net force and torque are 1.3e-14 at worst, printed. The test
file is 7.4 s.

### `hook`

What lets another prototype add a term to the SCF without touching it:
`rhf`'s `hook` argument, an `Option<&mut Hook<'_>>`,

```rust
pub type Hook<'a> = dyn FnMut(&[f64]) -> (Vec<f64>, f64) + 'a;
```

**The contract**, the interface the solvation, relativistic and grid
prototypes are written against:

- Each Fock build calls the hook once with that build's `D` (column-major
  `nao × nao`, symmetric, `2 C_occ C_occᵀ`). It returns the term's Fock
  contribution `V[D]` (column-major `nao × nao`, symmetric; a wrong size
  panics) and **its energy as the callee defines it**, `E_term[D]`. The
  SCF adds `V` to `F = h + J − K/2` and `E_term` to
  `tr(D h) + ½ tr(D G) + E_nuc`, nothing else; the DIIS residual is over
  the full `F`, so the term converges with the rest, and `Scf::fock` and
  `Scf::energy` include it.
- **Who owns which ½: the callee, every one.** The SCF never forms
  `tr(D V)` of a hook's matrix. A fixed field's energy is `tr(D V)` (no
  ½), a reaction field's `½ tr(D V[D])` (a self-interaction's ½). For the
  SCF's point to be stationary, `V` must be `∂E_term/∂D`.
- **A nuclear part is the callee's too**: the term's constant (the
  charges' energy with the nuclei, a reaction field's nuclear share) is
  folded into the number it returns; there is no third argument, and the
  SCF's `E_nuc` is the molecule's alone.
- **A fixed one-electron term needs no hook**: it is added to `core`
  (and its constant to the result by the caller).
- The hook is an `FnMut`, so it may keep state between builds; it is not
  called at an extrapolated density, only at the `D` each `F` is built
  from.
- **The gradient's term** (#5679) is a second closure of the same caller's,
  `GradientHook`, `dyn FnMut(&[f64]) -> Vec<f64>`, passed to `rhf_gradient`
  and called once at the converged `D`. It returns `∂E_term/∂R` at that `D`
  held fixed, `3 natoms` values at `3 A + k` in hartree/bohr, and is added
  as it stands. The SCF's part needs nothing more: the overlap term's
  `W = ½ D F D` is over the full `F`.
- **What makes that the whole derivative is the callee's to hold**, and is
  not checked: `V = ∂E_term/∂D`, and any variables of the term's own (a
  reaction field's charges) are stationary at the returned energy, or their
  response is inside the number. A term variational in its own variables
  owes nothing more than its explicit derivative.
- A fixed term added to `core` passes its derivative the same way:
  `rhf_gradient` differentiates `T + V` alone.

| Item | What |
|------|------|
| `Hook<'a>` | the callee's type, above |
| `fixed(matrix, constant)` | a density-independent term as a hook: `V = matrix`, `E = tr(D V) + constant` |
| `Embedding::new(basis, molecule, charges)` | point charges' `potential` (`fb_integrals_host::potential_en` over them, `nao × nao`) and `nuclear`, `Σ Z_A q_i / \|R_A − r_i\|`; no charge-charge energy, as PySCF's `qmmm.mm_charge` |
| `Embedding::hook()` | `fixed(potential, nuclear)` |
| `GradientHook<'a>` | the gradient's term, above |
| `embedding_gradient(basis, molecule, charges, d)` | `Embedding`'s: `∂/∂R` of `tr(D V)` (`fb_integrals_host::potential_en_gradient`, the charges its nuclei) and of the charge-nucleus energy, the charges held fixed |
| `quadratic(m, n, λ)` | `V = λ M D M`, `E = λ/2 tr(D M D M)`, `M` fixed symmetric |
| `overlap_toy(s, n, λ)` | `quadratic` in `M = S`, the issue's toy, whose response kernel `λ S δD S` #5663 takes |

**The overlap toy is constant on the SCF's densities.** A closed-shell
`D` has `(D S)² = 2 D S`, so `λ/2 tr(D S D S) = λ N` at every one, and
`λ S D S` is `2λ` on the occupied space, zero on the virtual: it shifts the
occupied orbital energies by `2λ` and leaves `D` the plain SCF's. Its
checks pass, and check the seam and the ½ (`E_term = λ N` to 1e-10), but
cannot fail on stationarity; the same checks are therefore also run on
`quadratic` in the seeded charges' potential over its largest element,
a term that moves `D`. A response density has an occupied-virtual block,
so the toy's kernel is not trivial in #5663.

**The checks** (`tests/hook.rs`, against `reference/hook.py`: six seeded
point charges per molecule, each 4 to 8 bohr from the nearest atom,
charges uniform in [-1, 1), and PySCF's `qmmm.mm_charge` over
`scf.RHF(mol).density_fit(…)` converged as `rhf.py`'s, to 200 cycles,
which runs in 0.6 s):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the embedded energy of each molecule, `core + V` route and hook route, vs the golden | 1e-8 Eh | 1.9e-12 (h2s) |
| the two routes against each other | 1e-10 Eh | 1.1e-12 (h2s) |
| `F = h + J − K/2 + V[D]` of the returned `D`, both toys | 1e-12 | 1.4e-14 |
| `Cᵀ (F D S − S D F) C`, both toys (nmo × the SCF's tolerance: an orthogonal turn of the SCF's residual) | 2.4e-8 to 3.8e-8 | 1.5e-9 (formaldehyde, overlap toy) |
| the central difference (step 1e-4) of the energy along a seeded unit occupied-virtual rotation `C exp(tK)`, overlap toy λ = 0.1 | 1e-7 | 8.8e-9 (h2s) |
| the same, `quadratic` in the charges' potential, λ = 0.05 | 1e-7 | 2.0e-9 (formaldehyde) |
| the overlap toy's `E_term − λ N`; `E − E_plain − λ N` | 1e-10; 1e-8 | 0 to print precision |
| the potential term's slope at the plain SCF's orbitals (the check bites) | > 1e-5 | 3.4e-3 to 5.0e-3 |

| Molecule | E embedded | E_nuc,mm | builds (both routes; PySCF's cycles) |
|----------|-----------|----------|--------------------------------------|
| water | −76.021565981087 | +2.943050 | 15 (41) |
| formaldehyde | −113.876185031259 | +0.767902 | 17 (55) |
| h2s | −398.708082183372 | −5.782348 | 15 (41) |

The whole test file runs in 0.43 s in debug on the 4-core cloud container.

**The gradient's checks** (`tests/hook_gradient.rs`, #5679, in the same
charges held fixed, SCFs to 1e-10, against `reference/hook_gradient.py`,
PySCF's `qmmm` gradient with the fitting set's response, 1.1 s;
hartree/bohr):

| Molecule | largest component (of the hook's term) | vs the central difference of the embedded energy (bar 1e-7) | vs PySCF (bar 1e-7) | the field in `core` vs in the hook (bar 1e-9) |
|----------|------------------|---------|---------|---------|
| water | 0.034254 (0.089385) | 2.8e-10 | 3.2e-11 | 8.7e-15 |
| formaldehyde | 0.030874 (0.021837) | 6.6e-10 | 3.2e-11 | 1.5e-14 |
| h2s | 0.026708 (0.075752) | 2.6e-9 | 3.8e-11 | 8.7e-15 |

The difference is `rhf_gradient`'s five-point one. The test file is 5.3 s.

**The Hessian's terms** (#6062). `rhf_hessian` takes the same caller's
`HessianHook { term, kernel }`. `term` is called once with the converged `D`
and returns a `HessianTerm`: `second`, `∂²E_term/∂R∂R'` at that `D` held
fixed, added as it stands; and `potentials`, `∂V/∂R_x` a coordinate, added
to the Fock matrix's derivative. `kernel` is `cphf`'s `δD -> δF`, added to
`G` wherever it meets a change of the density. `None` says that `V` does not
depend on `D`; a term with a kernel that names none gets a wrong response
that nothing detects. `embedding_hessian` is `Embedding`'s, over
`fb-integrals-host`'s second derivatives of V with the charges as atoms
without shells. A solvated Hessian would pass `experimental/solvation`'s
`hessian` and `fock_derivative` here.

`tests/hook_hessian.rs`, SCFs at 1e-10, against the five-point difference of
the gradient with the same term (hartree/bohr²):

| Check | vs the difference (1e-6) | asymmetry (1e-7) |
|-------|--------------------------|------------------|
| embedded water | 3.9e-9 | 3.3e-9 |
| embedded formaldehyde | 5.5e-9 | 4.5e-9 |
| embedded H2S | 2.0e-9 | 1.7e-9 |
| water, `quadratic` in the charges' potential held as one matrix, `λ` = 0.05 | 2.4e-9 | 1.9e-9 |

The term's own second derivative is 0.07 to 0.27 at its largest. The last
row's term has no nuclear derivative: with its kernel left out the matrix is
off by 3.6e-3, which the test asserts is over the bar.

**The open shell's** (#6282). `uhf_hessian` takes a `UhfHessianHook`, of the
kind of the SCF's `UhfHook`. `Total` is a `HessianHook` at `D_α + D_β`, its
potentials and its kernel's matrix both spins'. `Spin` is a
`SpinHessianHook { term, kernel }`: `term`, called once with the converged
`(D_α, D_β)`, returns `∂²E_term/∂R∂R'` and each spin's `∂V_σ/∂R_x`, both
densities held fixed, and `kernel` is `ucphf`'s `SpinKernel`.

`tests/uhf_hook_hessian.rs`, SCFs at 1e-10, hartree/bohr²:

| Check | Bar |
|-------|-----|
| triplet methylene in charges seen by the α electrons alone (no kernel), vs the five-point difference of `uhf_gradient` with that term | 1e-6 |
| the same, `λ/2 tr(m M m M)` of `m = D_α − D_β` in a fixed `M` (a kernel, no nuclear derivative); without the kernel it is off by more | 1e-6 |
| the asymmetry of both | 1e-7 |
| methylene, a `Total` term (the charges' field and `quadratic`) vs the same term as a `Spin` one | bitwise |
| water as a singlet, that `Total` term vs `rhf_hessian` with its `HessianHook` | 1e-7 |

### `cphf`

The closed-shell coupled-perturbed equations of a converged `Scf`. A
symmetric one-electron perturbation `h¹` turns the occupied orbitals into
the virtual ones, `δC_occ = C_vir U` (`U` column-major `nvir × nocc`),
with the response density `δD = 2 (C_vir U C_occᵀ + C_occ Uᵀ C_virᵀ)`
(symmetric, not positive: what `jk` already takes), and

```text
H U = −C_virᵀ h¹ C_occ,   H U = (ε_a − ε_i) U + C_virᵀ (J − (x/2) K + k)[δD] C_occ
```

`x` the SCF's own exchange fraction (`Scf::exchange`, 1 for
Hartree-Fock; no K is built at 0) and `k` the caller's `Kernel`,
`δD -> δF`, the linear response of the hook term the SCF ran with
(`λ M δD M` for `hook::quadratic`, the same closure's matrix); without a
hook there is none. For a Kohn-Sham SCF it is the exchange-correlation
kernel `f_xc[δD]`: an `Scf` does not record that it had a hook, so
without the kernel the solver converges to the wrong response and says
nothing.

| Item | What |
|------|------|
| `Kernel<'a>` | `dyn FnMut(&[f64]) -> Vec<f64>`: `δD -> δF`, each `nao × nao` |
| `Options` | `tolerance` 1e-8 (the true residual's largest element), `max_iterations` 100 (products per right-hand side) |
| `product(scf, u, kernel)` | `H U` |
| `response_density(scf, u)` | `δD` of `U` |
| `solve(scf, perturbations, kernel, &options) -> Result<Response>` | `Response`: `solutions` (each `U`), `densities` (each `δD`), `iterations` |
| `solve_right_hand_sides(scf, right_hand_sides, kernel, &options)` | the same from the `b` of `H U = b` (each `nvir × nocc`, its sign as it stands), for a perturbation that moves the overlap, whose right-hand side holds `ε_i C_virᵀ S¹ C_occ` beside `h¹`'s (#6046); `solve` projects and calls it |
| `dipole_matrices(basis)` | `fb_integrals_host::r_moment`'s dipole matrices about the origin, x, y, z |
| `polarizability(scf, basis, kernel, &options)` | `α[k][l] = −tr(M_k δD_l)`, `δD_l` the response to `h¹ = M_l` (a field `E` enters as `h + E · r`) |

**The solver** is a conjugate gradient per right-hand side, all stepped
together, preconditioned by `ε_a − ε_i`. A right-hand side is done when
its residual, recomputed as the true `b − H x`, is under the tolerance; a
recurrence that claims more restarts from the true residual. Not
converging is `MaxIterationsExceeded`; a non-positive `ε_a − ε_i` or
curvature `pᵀ H p` (not a minimum) `Numerical`. The moments are about the
origin; `tr(S δD) = 0`, so `α` does not depend on it.

**The checks** (`tests/cphf.rs`, against `reference/cphf.py`: PySCF's
DF-RHF converged as `rhf.py`'s, its dipole integrals and
`mf.gen_response`'s fitted response, the equations solved densely over
the orbital Hessian built from that response, residual 3e-16; PySCF's
own iterative `scf.cphf.solve` agrees to 3e-7, which its Krylov solver
does not tighten past a 1e-5 residual, so it is a check in the script,
not the golden; 2.2 s). Each with no kernel (the plain SCF), with the
overlap toy (`hook::overlap_toy` in the SCFs, its kernel `λ S δD S`,
λ = 0.1), and with `hook::quadratic` in #5662's charges' potential over
its largest element (λ = 0.05), a term that moves `D`:

| Check | Bar | Largest seen: plain, toy, quadratic |
|-------|-----|--------------------------------------|
| `⟨a, H b⟩ − ⟨b, H a⟩` at seeded random `a`, `b`, relative | 1e-10 | 5.4e-16, 6.3e-16, 7.8e-16 |
| `α` against the five-point central difference of `μ_k = −tr(D M_k)` in a finite field `h + E M_l`, step 1e-3 a.u., the SCFs to 1e-10 | 1e-5 a.u. | 1.4e-7, 3.2e-7, 2.6e-7 (h2s) |
| the same `α` without the kernel (the check bites) | > 1e-3 | —, 2.5 to 9.4, 0.87 to 3.5 |
| the plain `α` against the golden, per element | 1e-6 a.u. | 2.3e-8 (h2s) |

With no hook at the exchange fractions x = 0 and 0.2, a scaled-exchange
Hartree-Fock (#6046), the same checks and bars:

| Check | Bar | Largest seen: x = 0, x = 0.2 |
|-------|-----|------------------------------|
| the product's relative asymmetry | 1e-10 | 3.2e-15, 1.2e-15 (formaldehyde) |
| `α` against the five-point difference | 1e-5 a.u. | 4.3e-7 (h2s), 5.0e-7 (formaldehyde) |
| the same `α` at the other of the two fractions (the check bites) | > 1e-3 | 4.0 to 7.4, 1.5 to 3.7 |
| `−C_virᵀ h¹ C_occ` through `solve_right_hand_sides` against `solve`: `U`, `δD`, products (plain, quadratic, x = 0.2) | bitwise | equal |

The bite is not at the whole exchange: at the x = 0 orbitals of water that
product has a negative curvature, which the solver reports.

**The finite difference is the five-point one**, `(8 (μ(h) − μ(−h)) −
(μ(2h) − μ(−2h))) / 12h` at the issue's step. The three-point one's
error is `γ h² / 6`, `γ` the second hyperpolarizability, and on these
molecules it is past the bar: 3.8e-5 (water), 1.5e-4 (formaldehyde),
5.6e-5 (H2S) at h = 1e-3, scaling as h² (1.5e-4, 3.8e-5, 9.4e-6 on water
at 2e-3, 1e-3, 5e-4), so `γ` reaches about 900 a.u. The test prints it
beside the five-point one, whose truncation is `h⁴` and whose error is
the SCFs' convergence.

The toy shifts the occupied orbital energies by `2λ` and its kernel adds
`2λ U` back, so its `α` is the plain one (the same to the six printed
figures); without the kernel it is off by up to 9.4 a.u. A solver held
to two products is an error.

| Molecule | α_xx | α_yy | α_zz | products (x, y, z) | solve |
|----------|------|------|------|--------------------|-------|
| water | 4.445810 | 6.727071 | 3.857515 | 13, 13, 13 | 0.018 s |
| formaldehyde | 13.526933 | 13.164179 | 11.375707 | 15, 14, 15 | 0.063 s |
| h2s | 13.909006 | 17.895791 | 12.207289 | 13, 13, 13 | 0.023 s |

(In the molecules' turned frames, so `α` is full; atomic units.) The
whole test file runs in 6.8 s in debug on the 4-core cloud container, the
finite differences' 180 SCFs nearly all of it.

### `ucphf`

`cphf` over the two spins of a converged `Uhf`: one occupied-virtual block a
spin, `δD_σ = C_vir U_σ C_occᵀ + C_occ U_σᵀ C_virᵀ` (an occupied orbital
holds one electron, so no 2), and

```text
(H U)_σ = (ε_a − ε_i) U_σ + C_virᵀ (J[δD_α + δD_β] − x K[δD_σ] + k_σ[δD_α, δD_β]) C_occ
```

`x` the SCF's (`Uhf::exchange`) and `k` the caller's `SpinKernel`, the linear
response of the `UhfHook` term the SCF ran with. For a `Spin` term it is
`Σ_τ (∂V_σ/∂D_τ) δD_τ`, summed over both spins by the callee; for a `Total`
one with the restricted kernel `k`, `k[δD_α + δD_β]` for both. As in `cphf`, a
missing kernel is a wrong response that nothing detects.

`product`, `response_density`, `solve`, `solve_right_hand_sides` and
`polarizability` are `cphf`'s with every vector or matrix a pair `[α, β]`. The
solver is `cphf`'s own conjugate gradient, `Options` and errors, over the two
blocks laid end to end.

**The checks** (`tests/ucphf.rs`, the SCFs to 1e-10, the difference and its
bar `tests/cphf.rs`'):

| Check | Bar |
|-------|-----|
| `⟨A, H B⟩ − ⟨B, H A⟩` at seeded random `A`, `B`, relative | 1e-10 |
| `α` against the five-point difference: triplet methylene at x = 1 and 0.2, hydroxyl at x = 1 in vacuum and with its hole pinned by a point charge, the hydrogen atom (an empty β block) | 1e-5 a.u. |
| the same on methylene at x = 0.2 with a spin hook quadratic in `D_α − D_β` and its kernel | 1e-5; without the kernel off by > 1e-3 |
| a singlet's `α` against `cphf`'s, at x = 1 and 0.2 and with a hook of the total density | 1e-7 |
| the caller's right-hand sides against `solve` | bitwise |

**The hydroxyl's hole is degenerate** about the bond, so `H` has a zero
eigenvalue, to which a uniform field's right-hand side is orthogonal, and `α`
is the one at the orientation the SCF stopped at, held there. A finite field
across the bond turns the hole to the orientation it prefers, however weak the
field, so the vacuum difference is not that `α`: it is the bond's value along
the bond, and the larger of the two transverse ones across it, which is what
the vacuum check holds. With the hole pinned all nine elements are held.

### `uhf_hessian`

`uhf_hessian(molecule, basis, aux, &scf, hook, &options) -> Result<NuclearHessian>`:
`rhf_hessian`'s assembly over the two spins of a converged `Uhf`, at its own
exchange fraction `x`. The one-electron terms are at the total `D` and
`W = Σ_σ D_σ F_σ D_σ`, the Coulomb energy's second derivative at `D` and the
exchange's at each `D_σ` with a factor of `x/2`. The response is
`ucphf::solve_right_hand_sides` over the `3N` coordinates, each spin's
right-hand side from `F_σ^x = h^x + ∂J[D] − x ∂K[D_σ]` and its occupied block
`−½ S^x_oo`. The first derivatives and the response part are `rhf_hessian`'s
own code, over one channel there and two here. The SCF's hook passes its
terms as a `UhfHessianHook` (`### hook`, "The open shell's"); one left out is
a wrong Hessian that nothing detects.

**The checks** (`tests/uhf_hessian.rs`, the SCFs to 1e-10, the difference
`tests/rhf_hessian.rs`' of `uhf_gradient`; PySCF's is `df.hessian.uhf` with
`auxbasis_response = 2`, `reference/uhf_hessian.py`, 27 s; hartree/bohr²):

| Check | Bar |
|-------|-----|
| the whole matrix against the five-point difference: triplet methylene at x = 1 and 0.2, hydroxyl at x = 1 | 1e-6 |
| against PySCF at x = 1: methylene, hydroxyl | 1e-6 |
| asymmetry and row sums over the atoms, on each; the hydrogen atom (an empty β block) | 1e-7 |
| a singlet against `rhf_hessian`, term by term: the closed shells at x = 1, water at 0.2 and 0 | 1e-7 |

PySCF's hydroxyl matrix is itself 3.5e-7 from the difference of PySCF's own
gradient and 2.3e-7 from symmetric, which is nearly all of its distance from
this one. The hole's zero mode (`### ucphf`) does not reach this Hessian: a
displaced diatomic is still axial, so its right-hand sides are orthogonal to
the mode and its energy does not depend on where the hole points.

## The molecules and the harness

`reference/data/molecules.json` is the one table both sides read: water,
formaldehyde and H2S, closed-shell singlets, at
`experimental/relativistic`'s geometries (experimental equilibria, turned
by one fixed rotation and shifted so no atom lies on an axis or a
coordinate plane), in bohr, in `order`, with the orbital set's name
(`basis`, cc-pVDZ) and the fitting set's (`aux_basis`, cc-pVDZ-JKFIT).
Both are the tree's carried documents, `data/basis/cc-pVDZ.json` and
`data/aux_basis/cc-pVDZ-JKFIT.json`.

| Molecule | Atoms | nao | naux |
|----------|-------|-----|------|
| water | 3 | 24 | 116 |
| formaldehyde | 4 | 38 | 186 |
| h2s | 3 | 28 | 158 |
| methylene (triplet) | 3 | 24 | 116 |
| hydroxyl (doublet) | 2 | 19 | 93 |
| nh2 (doublet) | 3 | 24 | 116 |

Methylene and hydroxyl are the open shells (#5677), at their experimental equilibria
under the same rotation and shift. They are listed in `open_shell`, not in
`order`, and read by `molecules::open_shell()`: `order` and
`molecules::all()` stay the set a restricted SCF takes, here and in the
packages that read this table. A third list, `open_shell_ks`, is
`experimental/grid`'s Kohn-Sham radicals (#6270), methylene and nh2; no test
here runs it, and `molecules::load("nh2")` reads the NH2 radical.

**Hydroxyl is a Hartree-Fock test molecule only.** Its hole is in a
degenerate π pair, so an unrestricted Kohn-Sham SCF has nothing to choose the
hole's direction by and does not converge: PySCF's stalls near 1e-5 under
`pbe,pbe` and B3LYP (#6270). The DF-UHF converges on it, with the
direction left where the SCF stops (`### ucphf`, above). NH2 is the doublet in
its place.

`tests/harness.rs` is what proves the map from PySCF to the tree, on both
sets: S, T and V of every molecule from `fb-integrals-host` against
PySCF's `int1e_ovlp`, `int1e_kin` and `int1e_nuc`, and the metric `(P|Q)`
from `fb_integrals_host::df_metric::metric` against `int2c2e` over the
fitting set, each through `reference/common.py`, within 1e-12 of each
matrix's largest element. At #5657 the largest error was 1.9e-14 (H2S's
metric); the one-electron matrices' worst was 2.4e-15 (formaldehyde's V).
`harness.py` runs in 1.4 s, the test in under 0.1 s.

## Adding a module's reference and test

1. **The generator** is `reference/<module>.py`. It starts with
   `import common` (the script's directory is on `sys.path` when it is run
   by path; `common` pins BLAS and OpenMP to two threads before numpy
   loads, a caller's `OMP_NUM_THREADS` winning), then for each molecule:

   ```python
   tree = common.mole("water")  # TreeMole: .mol, .order, .norms
   aux = common.aux_mole("water")  # the same atoms over cc-pVDZ-JKFIT
   eri3 = pyscf.df.incore.aux_e2(tree.mol, aux.mol, "int3c2e")
   common.save("<module>/water_eri3", aux.to_tree(tree.to_tree(eri3, (0, 1)), (2,)))
   ```

   `common.mole` builds PySCF's `Mole` from `molecules.json` over the
   tree's cc-pVDZ (never PySCF's builtin, whose contractions differ),
   spherical, in bohr, with the entry's charge and spin; `common.aux_mole`
   the same atoms over the tree's cc-pVDZ-JKFIT, the `auxmol` of
   `int3c2e` and of a `df.DF`. `kwargs` go to
   `gto.M`. `common.tree_mole(name, atoms, shells_of)` is the general
   form, for a set of a module's own (seeded all-s shells at off-atom
   centres, on ghost atoms): its map is found the same way.
   `TreeMole.to_tree(array, axes=...)` carries each AO axis (default: the
   last two) to the tree's order and normalization, `from_tree` back, for
   a tree matrix element PySCF must read; a density goes the other way
   (its coefficients multiply the functions), by
   `TreeMole.density_to_pyscf` and `density_to_tree`. `common.save` writes
   column-major float64 under `reference/data/`, `common.write_json` a
   sorted JSON beside it. Keep the data small: pre-commit's large-file
   limit is 3 MB a file, and each module's own subdirectory of
   `reference/data/` holds its files. Print each run's time, for the PR.
2. **The test** is `tests/<module>.rs`. It reads the same molecule with
   `fb_host_scf::molecules::load(name)` (or `molecules::all()`), places it
   with `.basis()` and `.aux()` (primitive normalized, as
   `fb-integrals-host` takes a set), reads the reference with
   `molecules::read_reference("<module>/water_eri3")` (an `NpyArray`, data
   column-major) or `molecules::read_json`, and holds the module's result
   to its issue's bar. `linalg::unpack_lower` turns a host integral's
   packed triangle into the full matrix.
3. **The section**, `### <module>` above: what was built, the bar and the
   largest error seen, and the run times.

## The conventions `common.py` settles

- **AO order**: atom by atom, each atom's shells in the document's order,
  one shell per coefficient column, each shell's `2l + 1` real solid
  harmonics `m = -l..l` (p as x, y, z), which is PySCF's order within a
  shell. PySCF sorts an atom's shells by l; both documents already are, so
  for this milestone's sets the map is the identity, but `common.tree_mole`
  finds it shell by shell rather than assuming it.
- **Normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives. Every
  cc-pVDZ-JKFIT shell is one primitive of coefficient 1, so `d = 1` on the
  fitting axis; cc-pVDZ's published contractions are normalized to within
  5e-7, which the harness's 1e-12 bar resolves.
- **Units**: bohr and hartree.
