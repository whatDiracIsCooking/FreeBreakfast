# solvation — PCM on a smooth surface over the host SCF

The implicit-solvation milestones' crate (109, 117, 128): C-PCM, IEF-PCM
and SS(V)PE (and COSMO, C-PCM under another scaling) on a
switching/Gaussian cavity surface, as `pyscf.solvent.pcm` discretizes them,
over [`experimental/host_scf`](../host_scf/README.md). A smeared surface
charge is an s-type auxiliary function, so the surface potential and the
Fock term are three-centre contractions, the ones the tree's
density-fitting kernels already do. Solvated RHF, UHF and Kohn-Sham, their
gradients and response, the closed shells' Hessians, frequencies and
dynamics, excitations, the state-averaged field through NEVPT2, and SMD
whole; no ddCOSMO.

A cargo package of its own outside the workspace (`fb-solvation`, lib
`fb_solvation`), so neither gate builds it: no GPU, no kernel library, no
CMake target. It is developed in the `gpu-combined` cloud environment
(`devtools/gpu-combined.sh`), which carries cargo and PySCF.

## The verdict (#5676, #5925, #6418)

This is the first round's (milestone 109); "The second round" and "The
third round" below add milestones 117's and 128's, and the port plan after
them is all three rounds'.

Every prototype met its bar, on three molecules, three methods and two
solvents. The surface charges are an all-s auxiliary set, so the port needs
no new integral kernel, only new calls over the tree's three-centre ones.
What is new at molecule scale is size: the surface is two and a half times
the fitting set, so its three-centre integrals are walked and not held.
Every number here is quoted from the module's section below; none is new.
Times are `cargo test` in debug on a 4-core cloud container, no GPU.

### The prototypes, their checks and their errors

| Module | The check | Bar | Largest seen | Time |
|--------|-----------|-----|--------------|------|
| [`surface`](#surface) | every array vs `gen_surface` | 1e-12 | 1.2e-15 | under 0.1 s |
| [`matrices`](#matrices) | S, D, K, R and their products; the solve; IEF-PCM at ε = 1e12 vs C-PCM | 1e-10; 1e-9; 1e-8 | 2.2e-15; 1.3e-15; 9.3e-13 | 0.5 s |
| [`esp`](#esp) | the potential and the Fock term vs PySCF; their adjointness | 1e-10; 1e-12 | 1.5e-13; 1.6e-15 | 0.8 s |
| [`energy`](#energy) | `q`, `G` vs `PCM._get_vind`; (a) `F = ∂G/∂D` | 1e-9; 1e-11 | 2.7e-12; 5.1e-15 | 2.1 s |
| [`scf`](#scf) | the total energy, `G` (hartree) and the dipole (a.u.) vs PySCF | 1e-8; 1e-6 | 3.4e-11; 1.6e-9 | 1.7 s |
| [`scf`](#scf), the total gradient (#5681) | (a) vs the difference of the solvated SCF's energy; vs PySCF (hartree/bohr) | 1e-7; 1e-7 | 4.1e-9; 4.1e-11 | 94 s |
| [`surface_gradient`](#surface_gradient) | (a) each contraction vs its difference; invariances | 1e-7; 1e-11 | 2.0e-8; 4.8e-14 | 2.7 s |
| [`esp_gradient`](#esp_gradient) | (a) vs the difference of `⟨q, v(D)⟩`; translation | 1e-7; 1e-11 | 7.5e-12; 2.2e-14 | 6 s |
| [`gradient`](#gradient) | (a) vs the difference of `G`; vs `PCM.grad` (hartree/bohr); invariances | 1e-7; 1e-7; 1e-10 | 7.8e-10; 2.2e-15; 5.1e-14 | 26 s |
| [`response`](#response) | (c) symmetry; (a) vs the difference of `F`; the polarizability vs PySCF (a.u.) | 1e-10; 1e-11; 1e-6 | 7.1e-15; 9.9e-16; 4.4e-8 | 4 s |
| [`nonequilibrium`](#nonequilibrium) | the two limits; (a) the Fock term; one state; PySCF's TDA share (hartree) | 1e-10; 1e-11; 1e-12; 1e-8 | 1.2e-15; 1.1e-14; 0; 8.0e-16 | 3.6 s |

Two acceptance lines were false of the scheme rather than of the code, and
are recorded where they arose with what is tested instead: SS(V)PE does not
reach the conductor limit on a discretized surface (`matrices`), and turning
the atoms alone is no symmetry of a surface whose Lebedev directions stay in
the laboratory (`surface_gradient`, `gradient`). The surface's differences are
also five-point at 1e-4 bohr, where the issues asked for 1e-3
(`surface_gradient` has why). No bar moved.

### What the solvent does

IEF-PCM; the other methods are in the sections (`scf`, `gradient`,
`response`). ΔE is the SCF energy's change, |∂G| the norm of the solvent's
own gradient term, α the mean polarizability.

| Molecule | Solvent | ΔE, mEh | dipole, a.u. | \|∂G\|, Eh/bohr | α, a.u. | Fock builds |
|----------|---------|---------|--------------|----------------|---------|-------------|
| water | water | −9.955 | 0.8091 → 0.9075 | 0.01368 | 5.010 → 5.390 | 14 → 14 |
| | toluene | −4.699 | → 0.8558 | 0.00648 | → 5.195 | → 14 |
| formaldehyde | water | −8.155 | 1.0555 → 1.3053 | 0.01473 | 12.689 → 14.617 | 15 → 15 |
| | toluene | −3.804 | → 1.1726 | 0.00664 | → 13.602 | → 15 |
| H2S | water | −4.972 | 0.5114 → 0.6600 | 0.01002 | 14.671 → 17.810 | 13 → 13 |
| | toluene | −2.260 | → 0.5781 | 0.00470 | → 16.077 | → 13 |

- **The solvent costs no iterations**: at most one build more than vacuum.
- **It is not a small term**: 5 to 10 mEh in water, dipoles up 12 to 29 %,
  polarizabilities up 8 to 21 %, and a gradient term of 0.010 to 0.015
  hartree/bohr, which a geometry optimization cannot leave out.
- **The method matters only in the weak solvent.** In water the three agree
  to 0.12 mEh. In toluene C-PCM is 0.5 to 0.9 mEh (16 to 22 %) below
  IEF-PCM, and SS(V)PE is within 0.03 mEh of it.

So **IEF-PCM is the method to port first beside C-PCM**; SS(V)PE comes with
it for one more term in K, and is no better here. C-PCM alone has a
symmetric K, a Cholesky factor and no transpose solve.

### The second round (#5896)

Milestone 117 checked what the first round derived or estimated, in four
tracks. Every module met its bar. The Rust times are its test in debug and
the Python ones its pytest file, most on a shared 4-core container
(`common`'s vacuum CASSCFs are in every `casscf/` time), so they say which
is slow and no more.

| Module | The check | Bar | Largest seen | Time |
|--------|-----------|-----|--------------|------|
| **The state-averaged field** | in [`casscf/`](casscf/README.md) but for the last | | | |
| `casscf/common` | the vacuum energies vs `casscf_gradient.json`; two starts (hartree) | 1e-8; 1e-8 | 1.8e-13; 2.5e-12 | 80 s |
| `casscf/field` | (a) the gradient vs `E_SA`'s difference; CAS(2,1) vs the solvated RHF (hartree) | 1e-7; 1e-8 | 1.3e-8; 5.3e-13 | 70 s |
| `casscf/explicit` | (a) vs the difference at fixed AO densities; one density vs PySCF (hartree/bohr) | 1e-7; 1e-9 | 2.3e-11; 6.9e-17 | 72 s |
| `casscf/solve` | the gradient at the converged points; two starts (hartree) | 1e-8; 1e-9 | 3.1e-11; 2.3e-13 | 200 s |
| `casscf/hessian_vector` | (a) vs the gradient's difference; (c) symmetry | 1e-6; 1e-10 | 9.6e-12; 9.3e-15 | 97 s |
| `casscf/source` | (a) vs the difference of `E_I + g_I`; of the pair's element | 1e-7; 1e-7 | 3.9e-9; 3.0e-10 | 44 s |
| `casscf/gradient` | (a) vs the difference of the re-converged `E_I + g_I` (hartree/bohr) | 1e-6 | 5.9e-10 | 211 s |
| `casscf/coupling` | (a) vs the difference of the overlaps (bohr⁻¹) | 1e-6 | 3.1e-9 | 233 s |
| [`state_averaged_gradient`](#state_averaged_gradient) | (a) vs `g_I`'s difference; vs `casscf/explicit` (hartree/bohr) | 1e-7; 1e-9 | 1.1e-10; 1.1e-15 | 103 s |
| **Scale** | | | | |
| [`matrix_free`](#matrix_free) | every product vs the stored matrices | 1e-12 | 3.6e-15 | 2 s |
| [`iterative`](#iterative) | the charges vs the LU's, residual 1e-12; the same at gly5 | 1e-9; 1e-9 | 1.9e-10; 4.1e-10 | 1 min; 192 s by hand |
| [`walk`](#walk) | the Fock term vs the held tensor's; water's energies (hartree) | 1e-12; 1e-10 | 3.4e-15; 4.5e-13 | 1.5 min |
| [`point_counts`](#point_counts) | the energies at 110 to 590 points vs PySCF (hartree) | 1e-8 | 3.4e-11 | 25 s |
| [`threshold`](#threshold) | the jump of `G` at a dropped point (hartree); of its derivative (hartree/bohr) | 1e-12; 1e-8 | 1.0e-15; 1.6e-13 | 24 s |
| [`scale`](#scale) | gly5's walked, iterated SCF vs PySCF; formaldehyde's (hartree) | 1e-7; 1e-8 | 2.0e-9; 3.4e-11 | 22 to 49 min an SCF, by hand; 97 s |
| **The Hessian** | | | | |
| [`surface_derivative`](#surface_derivative) | (a) vs the products' difference; vs `surface_gradient` | 1e-7; 1e-12 | 2.4e-8; 3.0e-14 | 5 s |
| [`surface_hessian`](#surface_hessian) | (a) vs the first derivatives' difference; (c) symmetry | 1e-6; 1e-10 | 1.4e-8; 3.9e-16 | 0.5 s |
| [`double_layer_hessian`](#double_layer_hessian) | the same | 1e-6; 1e-10 | 3.3e-11; 2.2e-16 | 1.5 s |
| [`esp_derivative`](#esp_derivative) | (a) vs the potential's and the Fock term's difference; vs `esp_gradient` | 1e-7; 1e-12 | 8.5e-12; 8.8e-15 | 31 s |
| [`esp_hessian`](#esp_hessian) | (a) vs `esp_gradient`'s difference; (c) symmetry | 1e-7; 1e-10 | 2.8e-11; 4.0e-16 | 36 s |
| [`hessian`](#hessian) | (a) vs `solvent_gradient`'s difference; vs PySCF (hartree/bohr²) | 1e-6; 1e-7 | 6.9e-9; 1.6e-14 | 2 min |
| [`fock_derivative`](#fock_derivative) | (a) vs the Fock term's difference; vs PySCF | 1e-7; 1e-8 | 8.7e-12; 4.9e-14 | 86 s |
| **Breadth** | | | | |
| [`uhf`](#uhf) | the total energy, `G` vs PySCF; a singlet vs `scf` (hartree) | 1e-8; 1e-9 | 8.7e-12; 6.7e-11 | 8 s |
| [`uhf_gradient`](#uhf_gradient) | (a) vs the energy's difference; vs PySCF (hartree/bohr) | 1e-7; 1e-7 | 5.5e-10; 1.4e-9 | 27 s |
| [`smd`](#smd) | the surface vs PySCF's; `G` (hartree) | 1e-12; 1e-8 | 1.1e-15; 1.9e-11 | 3.4 s |
| [`cds`](#cds) | `G_CDS`, SMD's total energy vs PySCF (hartree) | 1e-8; 1e-8 | 7.7e-13; 9.1e-13 | 2.7 s |
| [`cds_gradient`](#cds_gradient) | (a) vs `G_CDS`'s difference; vs PySCF's routine (hartree/bohr) | 1e-7; 1e-7 | 3.1e-11; 2.6e-10 | 5.7 s |
| [`frame`](#frame) | atoms and frame turned together: `G`; the contractions | 1e-12; 1e-11 | 1.8e-15; 5.6e-14 | 24 s |

Three acceptance lines asked for what the scheme does not give, and each
section has what is tested instead: an open derivative of S is compared
weighted by F (`surface_derivative`), a residual of 1e-10 bounds the charges'
error by κ times itself and not by 1e-9 (`iterative`), and gly5 has no point
near the drop threshold until an atom is moved (`threshold`). No bar moved.
Some differences take a smaller step than their issue asked for.

**The state-averaged field: every term `nonequilibrium` derives is needed,
and it had left one out.** What a check misses by when the term is dropped,
all from [`casscf/`](casscf/README.md): two roots of formaldehyde at equal
weights, and in the first two rows one of water as well:

| Dropped | Off by | A bar of |
|---------|--------|----------|
| `q_sym` for `K⁻¹R v` in the gradient, IEF-PCM | 2.3e-6 and 9.3e-6, relative (`field`) | 1e-7 |
| `K(δD̄)` in the second derivative | 1.7e-3 to 2.4e-3, relative (`hessian_vector`) | 1e-6 |
| the same in the Z-vector's operator | 6.9e-5 hartree/bohr (`gradient`) | 1e-6 |
| `K(Δ_I)`'s source in every root's CI rows | 4.7e-5 hartree/bohr (`gradient`) | 1e-6 |
| the overlap's derivative through `D̄`, `K(Δ_I + D_z)`: **the one left out** | 2.4e-4 hartree/bohr (`gradient`) | 1e-6 |
| `K(D_IJ)` on a coupling's right-hand side | 7.3e-4 bohr⁻¹ (`coupling`) | 1e-6 |
| the overlap's term, `K(D_IJ + D_z)`, in a coupling | 6.7e-4 of a 4.4e-2 bohr⁻¹ element (`coupling`) | 1e-6 |
| a coupling's Z-vector projected off every averaged root, before and after each product | 1.1e-4 bohr⁻¹ (`coupling`) | 1e-6 |

One state is stationary in its own field, so its gradient needs `q_sym` and
none of the others. The kernel in the CASSCF's own operator changes no
result, only the count: Newton steps from the vacuum point are 9 to 11
without it, each gaining a factor of 6 to 10, and 3 with it, quadratic; from
the point the field's resets reach, 5 and 1 (`solve`). Unequal weights and
dynamic ones are the third round's.

**Scale: factor K while it fits, and walk the integrals.**

- *The solve.* At gly5 forming and factoring K is 1.6 to 1.9 s (C-PCM) and
  5.2 to 5.6 s (IEF-PCM), and each solve after it 0.05 s; one matrix-free
  solve is 3.6 to 7.4 s and 16 to 19 s, and an SCF takes one or two an
  iteration (`iterative`). Over gly5's SCF a warm
  start saves about 40 % of the iterations (`scale`). At gly20 the
  matrix-free solve is 116 s and 217 s; the factorization was not run there,
  and scaling gly5's by the cube of the points, 48, puts it near 90 s and
  270 s, once a geometry. So the iteration buys memory (7 MB against 2.2 GiB
  for C-PCM), not time, and a port needs it only past the size where one
  `n²` matrix fits. Its iterations grow slowly: 51 to 67 (C-PCM) and 42 to 54
  (IEF-PCM) from gly5 to gly20.
- *κ grows.* K with its diagonal scaled to one has κ under 80 on the three
  molecules, but 135 (C-PCM) and 198 (IEF-PCM) at gly5, and the charges are
  off by up to κ times the residual, so an iterative solve's tolerance is set
  from the charges wanted.
- *The walk.* A Fock term is two passes over `(μν|P)`, since the charges need
  the whole potential. On the host at gly5 a pass is 60 to 90 s whether it
  carries one density or nine, against 7 to 12 s for one J/K (`walk`). Those
  integrals are unscreened reference code, so the ratio does not carry to a
  GPU; that a block of densities costs one pass does.
  Over a whole gly5 SCF the walk is 81 to 92 % of a build (`scale`): it is
  the part a port has to make fast.
- *The point count: 302 stays the default.* 110 points a sphere leave 13 to
  73 μEh of the total energy and up to 1.3e-4 hartree/bohr of a gradient
  component on the three small molecules, 302 leave 2 to 15 μEh and 2.9e-5
  (`point_counts`). The error grows with the molecule: at gly5 it is 0.66 to
  0.68 mEh and 0.17 to 0.18 mEh, all against 590 points (`scale`), as a part
  of `G` 1.4 % and 0.3 %. What 110 buys
  is 2.3 times fewer points at molecule scale (`surface`): that much off the
  walk, 5 times off K and 12 off its factorization. The error is of one sign,
  so between two geometries much of it cancels, and `points_per_sphere = 110`
  is the setting for a molecule whose K does not fit at 302, not the default.
- *The drop threshold stays at 1e-16.* A point crossing it moves `G` by
  1.0e-15 hartree, rounding, and its derivative by 1.6e-13 (`threshold`).

**The Hessian: every solvent piece is done.** `hessian` is the explicit
second derivative and `fock_derivative` the right-hand side's term. A total
needs a nuclear coupled-perturbed solve too: `fock_derivative` on its right,
`response::kernel` in its product, and the same kernel wherever the response
density meets the overlap's derivative. host_scf's `HessianHook` (#6062) takes
exactly these pieces, and the third round's `total_hessian` puts the two
together.

**Breadth.**

- *The open shell* reads the total density alone, as expected, and is an
  issue of its own (#6082). The tree's open shell is ROHF and its
  gradient refuses one, so only the energy ports. What it will meet is a
  degenerate π hole held by nothing but the Lebedev points: OH takes 50 to
  105 builds by DIIS against 15 in vacuum (`uhf`).
- *SMD* is an issue of its own (#6083): host-side, its default 590 points
  a sphere, radii of its own and a term of the geometry alone, +1.6 to +6.5
  mEh in water (`cds`). That term's gradient jumps where two accessible
  spheres first touch, by 1.4e-3 hartree/bohr for two carbons in water
  (`cds_gradient`), so it has no Hessian there and a finite-difference one
  must not cross it.
- *A frame that follows the molecule is not worth having.* Turning a
  molecule moves `G` by 2.1 to 3.4 μEh at 302 points (`frame`), below the 13
  to 18 the count itself leaves in water (`point_counts`), which no frame
  removes; and a frame that moves with the atoms adds its own derivative to
  every gradient and Hessian term. The frame stays the laboratory's.

### The third round (#6395)

Milestone 128 took up what the second round left out. Every module met its
bar, and none was raised. Times are as the second round's: each its own test,
on a shared 4-core container.

| Module | The check | Bar | Largest seen | Time |
|--------|-----------|-----|--------------|------|
| **The total Hessian** | | | | |
| [`total_hessian`](#total_hessian) | (a) vs the difference of `solvated_gradient`; (c) symmetry; vs PySCF (hartree/bohr²) | 1e-6; 1e-8; 1e-6 | 1.3e-8; 6.9e-9; 4.5e-8 | 4.5 min |
| [`stationary`](#stationary) | the gradient at the relaxed point (hartree/bohr); the wavenumbers vs PySCF's; the translations (cm⁻¹) | 1e-6; 0.1; 0.1 | 2.3e-10; 1.4e-4; 3.0e-2 | 3.2 min |
| **SMD's derivatives** | | | | |
| [`smd_gradient`](#smd_gradient) | (a) vs the energy's difference; vs PySCF (hartree/bohr) | 1e-7; 1e-7 | 3.2e-9; 2.0e-11 | 4 min |
| [`cds_hessian`](#cds_hessian) | (a) vs `cds_gradient`'s difference; (c) symmetry (hartree/bohr²) | 1e-7; 1e-12 | 5.3e-12; 5.7e-17 | 3.6 s |
| [`smd_hessian`](#smd_hessian) | (a) vs `smd_gradient`'s difference; (c) symmetry; the electrostatic part vs PySCF (hartree/bohr²) | 1e-6; 1e-8; 1e-6 | 7.7e-8; 4.7e-9; 3.8e-8 | 90 s |
| **Dynamics** | | | | |
| [`dynamics`](#dynamics) | the energy's deviation, a step's over half of it; the linear momentum (a.u.) | 3.5 to 4.5; 1e-10 | 3.966; 2.7e-12 | 123 s |
| **Kohn-Sham** | | | | |
| [`ks`](#ks) | the total energy vs PySCF (hartree); (a) the Fock term, relative | 1e-8; 1e-7 | 2.4e-12; 4.9e-10 | 35 s |
| [`ks_gradient`](#ks_gradient) | (a) vs the energy's difference; vs PySCF (hartree/bohr) | 1e-7; 1e-7 | 3.9e-9; 2.3e-11 | 3 to 4 min |
| [`ks_response`](#ks_response) | (a) vs the Fock term's difference; (c) symmetry; the polarizability vs PySCF (a.u.) | 1e-7; 1e-10; 1e-5 | 9.2e-11; 8.2e-14; 1.0e-7 | 3.6 min |
| [`excitations`](#excitations) | TDA and TDDFT energies vs PySCF; the corrected shift vs `vertical` (hartree) | 1e-6; 1e-10 | 2.6e-11; 1.7e-16 | 1.3 to 1.8 min |
| [`ks_hessian`](#ks_hessian) | (a) vs `ks_gradient`'s difference; (c) symmetry; the grid held, vs PySCF (hartree/bohr²) | 1e-6; 1e-7; 1e-5 | 2.8e-8; 8.3e-9; 8.6e-9 | 2.7 min |
| **The averaged field** | in [`casscf/`](casscf/README.md) | | | |
| [`casscf/unequal`](casscf/README.md#unequal) | (a) the gradient (hartree/bohr) and the coupling (bohr⁻¹) vs their differences | 1e-6; 1e-6 | 2.4e-8; 6.3e-8 | 346 s |
| [`casscf/dynamic`](casscf/README.md#dynamic) | the gradient at the points; the weights vs their energies'; two solvers and two starts (hartree) | 1e-8; 1e-10; 1e-9 | 6.4e-14; 2.6e-14; 5.0e-11 | 6 min |
| [`casscf/dynamic_gradient`](casscf/README.md#dynamic_gradient) | (a) vs the difference of the re-converged `E_I + g_I` (hartree/bohr); (b) the weights' block | 1e-6; 1e-10 | 9.0e-10; 9.9e-15 | 293 s |
| [`casscf/dynamic_coupling`](casscf/README.md#dynamic_coupling) | (a) vs the difference of the overlaps; antisymmetry (bohr⁻¹) | 1e-6; 1e-9 | 1.6e-10; 2.7e-12 | 324 s |
| [`casscf/nevpt2`](casscf/README.md#nevpt2) | no field, vs the golden; SC in the field vs PySCF; PC vs block2 (hartree) | 1e-8; 1e-10; 1e-7 | 2.4e-12; 5.2e-15; 7.2e-12 | 110 s |
| [`casscf/nevpt2_response`](casscf/README.md#nevpt2_response) | (a) the relaxed dipole vs the re-converged difference (a.u.) | 1e-6 | 1.2e-8 | 230 s |
| [`casscf/nevpt2_gradient`](casscf/README.md#nevpt2_gradient) | (a) vs the re-converged difference (hartree/bohr) | 1e-6 | 1.0e-8 | 264 s |
| [`casscf/qd_nevpt2`](casscf/README.md#qd_nevpt2) | no field, vs the golden; the couplings in the field vs brute force (hartree); (a) the relaxed dipoles (a.u.) | 1e-8; 1e-8; 1e-6 | 7.6e-11; 4.5e-14; 7.2e-9 | 184 s |
| [`casscf/qd_nevpt2_gradient`](casscf/README.md#qd_nevpt2_gradient) | (a) each state; a pair's mix, vs the re-converged difference (hartree/bohr) | 1e-6; 1e-6 | 1.2e-8; 1.3e-7 | 261 s |
| [`casscf/qd_nevpt2_coupling`](casscf/README.md#qd_nevpt2_coupling) | (a) `h_PQ` (hartree/bohr) and `d^CAS` (bohr⁻¹) vs the re-converged differences; (a) the response to a given `X`, relative | 1e-6; 1e-6; 1e-6 | 8.5e-8; 6.7e-11; 9.3e-11 | 194 s |
| [`casscf/dw_qd_nevpt2`](casscf/README.md#dw_qd_nevpt2) | (a) vs the re-converged difference (hartree/bohr); (a) the derivative by the weights, relative | 1e-6; 1e-7 | 4.3e-8; 4.2e-8 | 280 s |

In one run each, on two threads of that container: the crate's whole suite, 125
passed and 6 left for hand, in 27 min, and the whole of `casscf/`, 377 passed
and none skipped, in 32 min.

Two things asked for are not what the scheme or the tree gives. Dropping the
turns' source was to miss every coupling at unequal weights, and one pair of
three reads it by only 1.6e-6 (`unequal`). And a QD coupling's `d^PT2` needs a
density no Python of the tree computes, so it is checked as the response to a
given one (`qd_nevpt2_coupling`). Some differences take another step than their
issue asked for, and each section says which.

**The averaged field: what the weights and NEVPT2 add.** The second round's
"Dropped" table, carried on, from [`casscf/`](casscf/README.md)'s sections;
IEF-PCM and skewed formaldehyde where no molecule is named, every bar 1e-6:

| Dropped | Off by |
|---------|--------|
| *Unequal fixed weights* | |
| the averaged roots' turns, projected off a coupling's source and Z-vector as at equal weights | 6.6e-4 to 7.5e-3 bohr⁻¹ (`unequal`) |
| the turns in the source `K(D_IJ)` alone | 1.1e-4 (two roots); 1.6e-6 to 1.5e-3 (three) (`unequal`) |
| *Dynamic weights*, β = 3; 10 Eh⁻¹ | |
| the weights' response whole, in a gradient | 1.1e-3 to 1.0e-2; 5.2e-3 to 7.6e-2 hartree/bohr (`dynamic_gradient`) |
| `K(Σ δw_r D_r)`, the field the weights move | 2.6e-5 to 3.8e-4; 2.6e-4 to 2.1e-3 hartree/bohr (`dynamic_gradient`) |
| the weights' response whole, in a coupling, the largest pair | 8.7e-3; 3.6e-2 bohr⁻¹ (`dynamic_coupling`) |
| *NEVPT2* | |
| `K(D⁽²⁾)` in the source, on a relaxed dipole | 7.2e-3 to 1.4e-2 a.u., formaldehyde (`nevpt2_response`) |
| the same, on a gradient | 3.8e-4 to 6.8e-4 hartree/bohr, formaldehyde; 2.5e-3 to 9.2e-3, skewed (`nevpt2_gradient`) |
| the explicit derivative at `D⁽²⁾` | 2.3e-4 to 5.0e-4, formaldehyde (`nevpt2_gradient`) |
| `K(D⁽²⁾)` in the overlap's term | 1.3e-4 to 1.4e-4, formaldehyde (`nevpt2_gradient`) |
| *QD-NEVPT2* | |
| `K(D⁽²⁾)` in the source, on a state's gradient | 5.0e-3 to 1.5e-2 hartree/bohr (`qd_nevpt2_gradient`) |
| the multiplier of two averaged roots' turn, the largest element | 2.5e-4 to 1.1e-2 hartree/bohr (`qd_nevpt2_gradient`) |
| `K(D_IJ)` in the roots' sources of `d^CAS`, the largest pair | 3.2e-3 bohr⁻¹ (`qd_nevpt2_coupling`) |
| `K(D_z)` in the overlap's term of a given `X`'s response | 2.6e-2 and 5.2e-2, relative (`qd_nevpt2_coupling`) |
| `K(Σ δw_r D_r)`, β = 3; 10 | 1.9e-5 to 1.9e-4; 2.7e-4 to 2.1e-3 hartree/bohr (`dw_qd_nevpt2`) |
| the weights' response whole | 1.1e-4 to 8.4e-3; 2.2e-3 to 5.8e-2 hartree/bohr (`dw_qd_nevpt2`) |

- *Nothing derived was wrong, and the turns were the gap.* At equal weights a
  turn of two averaged roots moves no density, and a coupling must be solved
  off it; at unequal weights it moves `F̄` and must be solved for (`unequal`);
  and NEVPT2's energy moves with it even at equal weights. A solve that keeps
  the turns in its space answers all of it with no equation more
  (`nevpt2_response`). Formaldehyde's symmetry hides the term: only
  `skewed_sa3` shows it.
- *Dynamic weights need a descent.* From the equal weights' point Newton
  alone converges at β = 3 to a saddle 41 mEh up, its gradient at 1e-10.
  Resetting the weights outside takes 11 settings at β = 3 and 20 at 10;
  solved with the step, 3 + 4 and 4 + 5 steps in all (`dynamic`).
- *PC-NEVPT2 off the stationary point is a choice of form.* The prototype's is
  symmetric there and the tree's commutator is not, so `D⁽²⁾` and the
  multipliers of the two are not comparable one by one, and the gradient is
  (`nevpt2`).
- *QD-NEVPT2 under dynamic weights needs no new equation*: `dynamic_gradient`'s
  system takes QD's source, and the derivative by the weights is the vacuum's
  and `tr K(d) D_r` (`dw_qd_nevpt2`).

**The Hessian and frequencies.** The solvent's kernel, left out, is 2.8e-2
hartree/bohr² of water's Hessian, and its Fock derivative 5.3e-2; symmetry and
the sums over the atoms see neither missing, so a port is to be held to a
difference (`total_hessian`). In water the stretches move by up to 48 cm⁻¹
(`stationary`).

**302 points stay the default, for frequencies and for dynamics.**

- *Frequencies.* The laboratory's directions leave the rotations at up to 103
  cm⁻¹ at 110 points and 69 at 590, some of them imaginary, so they are
  projected out before a mode is counted; that moves a vibration by 4.2e-3
  cm⁻¹ at the most. What is left at 302 points is 1.8 cm⁻¹ of a bend between
  orientations, and going to 590 changes as much, 1.5 (`stationary`).
- *Dynamics.* The energy is conserved as well at 110 points as at 590, with no
  drift. The angular momentum is not: over 300 fs it moves by up to 4.5 % at
  110, 0.97 % at 302 and 0.49 % at 590, which costs 1.6 to 1.9 times 302's time
  (`dynamics`).
- *The frame stays the laboratory's.* A following one would hold those errors
  constant and not lower them (`stationary`).

**SMD has a Hessian** wherever no two accessible spheres are about to touch
and no three meet in a point; within 1e-3 Å of either it is refused, the
atoms named (`cds_hessian`). It stays at SMD's 590 points: 302 change it by up
to 3.1e-4 hartree/bohr², and at 590 the explicit term takes 2.1 to 5.6 s and
13 to 35 MiB on the three molecules (`smd_hessian`).

**Kohn-Sham adds nothing to the solvent.** The two terms are summed, in the
Fock matrix, the gradient, the kernel and the Hessian (`ks` to `ks_hessian`).
What is new is the choice of the cavity that answers: at the optical ε∞ for an
excitation or a fast field, at ε for a static one. Most of an excitation's
shift is the ground state's field in the orbital energies; the state's own
density moves it by 0.05 to 0.33 eV more, its transition density by 0.004 to
0.11 (`excitations`).

### The port plan

| Piece | Where it lands | On what | Waits on | Issue |
|-------|----------------|---------|----------|-------|
| `surface`, `matrices` | a link-free crate, `fb-solvation`; K factored once a geometry | host pool; `fb_recipes::cholesky` on gpu0 for C-PCM, an LU for the others | — | #5848 |
| `esp`, `walk` | a manager's call beside `build_jk`, over every GPU | `three_center_spherical_class` at `lp = 0`, walked in batches for a block of densities, no fit | #5848 | #5849 |
| `energy`, `scf` | the SCF's Fock build and energy; the `[solvent]` table | two triangular solves an iteration on gpu0 | #5848, #5849 | #5850 |
| `surface_gradient` | `fb-solvation` | host pool, O(n²) pairs | #5848 | #5851 |
| `esp_gradient`, `gradient`, `state_averaged_gradient` | a term of the gradient's sum step | the DF gradient's three-centre pass (`ssgeri3` at `lp = 0`), Coulomb pairs alone, no store and no metric term | #5850, #5851 | #5852 |
| `response` | `Cphf`'s product | `esp`'s call over a block of densities | #5850 | #5853 |
| the averaged field at one state with a correlation density | the DF-MP2 gradient | `response` in the Z-vector and in W, `state_averaged_gradient`'s form | #5852, #5853 | not filed |
| `nonequilibrium`, `casscf/field`, `casscf/solve`, `casscf/dynamic` | the CASSCF energy in the averaged field, at fixed and dynamic weights; `vertical` as an energy | `h + F̄` in the orbital gradient and the CI | #5853 | #5854 |
| `casscf/gradient`, `casscf/coupling`, `casscf/unequal` | the CASSCF gradient and coupling at fixed weights | the terms in the second round's table, in the coupled Z-vector; the roots' turns in its space at unequal weights | #5852, #5854 | #5855 |
| `hessian`, `fock_derivative` and the derivatives under them; `total_hessian`, `stationary` | the DF-RHF Hessian's explicit and response parts, and its projected frequencies | host pool for the surface; `ssd2eri3` and `ssxeri3` at `lp = 0` | #5852, #5853 | #6081 |
| `uhf` | the ROHF's Fock build | #5850's term at the total density | #5850 | #6082 |
| `smd`, `cds`, `cds_gradient`, `smd_gradient` | `fb-solvation`, a model of the `[solvent]` table | host | #5852 | #6083 |
| `cds_hessian`, `smd_hessian` | `fb-solvation`; one more term of the Hessian's sum | host | whichever of #6081 and #6083 lands second takes it | #6081 |
| `casscf/nevpt2`, `casscf/qd_nevpt2` | the NEVPT2 and QD-NEVPT2 energies | `h + F̄` for `h`, nothing else | #5854 | #6652 |
| `casscf/nevpt2_response`, `casscf/nevpt2_gradient`, `casscf/qd_nevpt2_gradient`, `casscf/qd_nevpt2_coupling` | the NEVPT2 and QD-NEVPT2 gradient and coupling | `D⁽²⁾` joins the density in the source, the explicit term and the overlap's | #5855, #6652 | #6653 |
| `casscf/dynamic_gradient`, `casscf/dynamic_coupling`, `casscf/dw_qd_nevpt2` | the gradients and couplings at dynamic weights | the tree's `nroots × nroots` weight solve, with the field the weights move in it | #5855, #6653 | #6654 |
| `ks`, `ks_gradient`, `ks_response`, `excitations`, `ks_hessian` | the tree has no DFT | the two terms summed | the tree having DFT | not filed |
| `dynamics` | the tree has no integrator: a caller's, over the gradient | — | — | not filed |

`matrix_free` and `iterative` wait for a molecule whose K does not fit, and
have no issue.

Host-side: the surface, S, D, A, K and R and their contracted derivatives,
the nuclei's potential and its derivative, and the assembly of `G`. On the
GPUs: everything with a density in it, and the factored solves.

**What the surface costs as an auxiliary set** (`surface`, "At molecule
scale"). About 120 points an atom survive at 302 a sphere, 2.4 to 2.6 times
the cc-pVDZ-JKFIT set:

- Its `(μν|P)` over packed pairs would be 19 GB at gly10 and 144 GB at
  gly20, against a B two fifths of that, so it is generated and contracted at
  each iteration. All of it is in the cheapest classes, l_P = 0 with one
  primitive.
- K is 0.59 GiB at gly10, 2.2 GiB at gly20 and 4.9 GiB at gly30, on one
  GPU, and its factorization `n³/3` (Cholesky) or `2n³/3` (LU) once a
  geometry. Where it no longer fits, `iterative` is the way on, at the cost
  above.

**The `[solvent]` table** would hold:

| Key | What | Default |
|-----|------|---------|
| `model` | `"cpcm"`, `"iefpcm"`, `"ssvpe"` (`"cosmo"` is C-PCM's `f` alone); later `"smd"` (#6083) | required |
| `epsilon` | the static dielectric constant | required: no solvent table, so no number the config does not show; `"smd"` takes `solvent`, a name, instead |
| `optical_epsilon` | ε∞, read by the vertical energy alone (#5854) | none; required by what reads it |
| `points_per_sphere` | a Lebedev count that has a ξ | 302; 590 for `"smd"` |
| `radii_scale` | the scale on the Bondi radii | 1.2; `"smd"` takes none |

### What was not done, and stays out

- ddCOSMO, and a frame of the Lebedev directions that follows the molecule.
- An open-shell response or Hessian, and any of Kohn-Sham's open shells.
- A relaxed density of an excited state in solvent, and an excited state's
  gradient over Kohn-Sham (`excitations` has the unrelaxed one).
- The solvent answering the correlated density: NEVPT2's here is the
  CASSCF's, by decision (`nonequilibrium`).
- The CASSCF's and NEVPT2's Hessians in solvent.
- The coupling of two QD-NEVPT2 states under dynamic weights, and the density of
  `d^PT2`.
- A thermostat, or a dynamics on any surface but the closed-shell DF-RHF's.

## The scheme

What the locked PySCF (2.14.0) does, read from its source at #5665. Every
golden is its output, so every module implements this section, not its own
reading of the papers. Files are under `pyscf/`; the papers PySCF names are
Lange and Herbert, J. Chem. Phys. 133, 244111 (2010) (the surface and the
matrices) and J. Chem. Phys. 122, 194110 (2005) (the exponents). Where the
module offers a choice, the default is taken. Bohr and hartree throughout.

**The cavity** (`solvent/pcm.py`, `PCM.__init__`, `PCM.build`,
`gen_surface`). Atom `J` is a sphere of radius `R_J = 1.2 r_J`:

- `r_J` is `modified_Bondi`, `data/radii.py`'s `VDW` with hydrogen at
  1.10 Å instead of 1.20; `vdw_scale` 1.2, `r_probe` 0. Here C 1.70,
  O 1.52, S 1.80 Å. The table is in angstrom and is divided by PySCF's own
  Bohr radius, `data/nist.py`'s `BOHR` 0.52917721092 Å, not the tree's
  (3.2e-11 apart, relative). An element PySCF marks `unknown`
  (it takes 1.999999 Å) is refused here.
- Each sphere carries the `n = 302` Lebedev points of order 29
  (`dft/gen_grid.py`, `MakeAngularGrid`, which `fb_grid::lebedev::rule`
  reproduces point by point), turned by nothing: the directions `n_P` are
  fixed in the laboratory frame, `r_P = R_I + R_I n_P` (centre plus radius
  times direction). `w_P` is the rule's weight times 4π.

**The switching function** (`gen_surface`, `switch_h`; the `SWIG` default,
not `ISWIG`). For each other sphere `J`:

```text
R_sw,J = R_J √(14 / n)
α_J    = 1/2 + R_J/R_sw,J − √((R_J/R_sw,J)² − 1/28)
R_in,J = R_J − α_J R_sw,J
x_PJ   = (|r_P − R_J| − R_in,J) / R_sw,J,   0 where it is under 1e-8
h(x)   = x³ (10 − 15 x + 6 x²),   0 under 0, 1 over 1
F_P    = Π_{J ≠ I} h(x_PJ)
```

A point is kept where `w_P F_P > 1e-16`, in the order atom by atom, each
sphere's points in the rule's order.

**What a point carries** (`gen_surface`, `get_F_A`): its area
`A_P = w_P R_I² F_P`; its charge's width `ζ_P = ξ_n / (R_I √w_P)`, `ξ_n`
from the table `XI` by the sphere's point count (4.90498088169 at 302). The
smeared charge is the unit s Gaussian of **exponent `ζ_P²`** (`PCM._get_v`
passes `charge_exp**2` to `fakemol_for_charges`): `charge_exp` is ζ, not
the exponent.

**The matrices** (`get_D_S`), with `ζ_PQ = ζ_P ζ_Q / √(ζ_P² + ζ_Q²)`,
`r = |r_P − r_Q|`:

```text
S_PQ = erf(ζ_PQ r) / r                         S_PP = ζ_P √(2/π) / F_P
D_PQ = [erf(ζ_PQ r)/r³ − 2 ζ_PQ exp(−ζ_PQ² r²) / (√π r²)] (r_P − r_Q)·n_Q
                                               D_PP = −ζ_P √(2/π) / (2 R_I)
A    = diag(A_P)
```

**The methods** (`PCM.build`): the charges solve `K q = R v`.

| Method | `f` | `K` | `R` |
|--------|-----|-----|-----|
| C-PCM | `(ε − 1)/ε` | `S` | `−f` |
| COSMO | `(ε − 1)/(ε + 1/2)` | `S` | `−f` |
| IEF-PCM | `(ε − 1)/(ε + 1)` | `S − f/(2π) D A S` | `−f (1 − D A/(2π))` |
| SS(V)PE | `(ε − 1)/(ε + 1)` | `S − f/(4π) (D A S + S A Dᵀ)` | `−f (1 − D A/(2π))` |

`f = 1` at `ε = ∞`.

**The potential** (`PCM.build`'s `v_grids_n`, `_get_v`):
`v_P = Σ_A Z_A erf(ζ_P |r_P − R_A|)/|r_P − R_A| − Σ_μν D_μν (μν|P)`, the
electrostatic potential of the whole solute, the nuclei positive.

**The energy and the Fock term** (`PCM._get_vind`, `_get_vmat`). With
`Q = K⁻¹ R`,

```text
q     = Q v          qᵀ    = Qᵀ v = Rᵀ K⁻ᵀ v
q_sym = (q + qᵀ)/2
G     = ½ q_sym · v = ½ q · v
F_μν  = −Σ_P (μν|P) q_sym,P
```

`G` is quadratic in `v` through `Q`'s symmetric part alone, so the Fock term
that is its derivative carries `q_sym`. `Q` is symmetric for C-PCM and
COSMO; for IEF-PCM and SS(V)PE it is not (SS(V)PE symmetrizes `K`, not
`R`), so both need the transpose solve. The SCF adds `F` to the Fock matrix
and `G`, not `tr(D F)`, to the energy (`solvent/_attach_solvent.py`,
`SCFWithSolvent`).

**The gradient** (`solvent/grad/pcm.py`, `grad_qv`, `grad_nuc`,
`grad_solver`). At fixed `D`, with `p = K⁻ᵀ v`,

```text
∂G = q_sym · ∂v + ½ (pᵀ ∂R v − pᵀ ∂K q)
```

so C-PCM, where `p = −q/f`, needs the charges alone, and the other two
need `p` as well. The kept set is taken as fixed; the points move rigidly
with their atom.

**SMD** (`solvent/smd.py`; Marenich, Cramer and Truhlar, J. Phys. Chem. B
113, 6378 (2009)). The solvation free energy is the electrostatic `G` above
plus a function `G_CDS` of the geometry alone.

*The electrostatics* (`SMD.build`) are IEF-PCM's, with three changes. The
spheres are `smd_radii`'s, not scaled: H 1.20, C 1.85, N 1.89, F 1.73,
Si 2.47, P 2.12, S 2.49, Cl 2.38, Br 2.60 and I 2.74 Å (bromine's the later
SMD18's), O `1.52 + 1.8 max(0, 0.43 − α)` with `α` the solvent's acidity,
and `VDW` for the rest. The Lebedev rule is the 590-point one (`sasa_ng`).
`ε` is the solvent table's (`solvent_db`, which also carries `n`, `α`, `β`,
`γ`, `φ`, `ψ`): 78.355 for water, where this package's PCM runs take
78.3553. The SCF adds `G` and the constant `G_CDS`
(`scf_summary["e_solvent"]`, `["e_cds"]`).

*The non-electrostatic term* (`SMD.get_cds`) is `get_cds_legacy`, the
compiled `mnsol_interface` of `lib/solvent/mnsol.F`, a Fortran routine taken
from NWChem; the wheel ships only its binary, and this is read from the
source at the tag v2.14.0. With `A_K` atom K's solvent-accessible area,

```text
G_CDS = Σ_K (σ_K + σ_M) A_K / 1000,   cal/(mol Å²) times Å², so kcal/mol,
```

divided by 627.509451. The lengths are in ångström by the routine's own
bohr, 0.52917724924 Å.

- **The areas are exact**, not a quadrature: the area of the part of sphere
  K outside every other, a sum over the arcs of its intersection circles.
  The radii are Mantina's and Truhlar's van der Waals ones plus 0.4 Å (H
  1.20, C 1.70, O 1.52, S 1.80 before it), not the electrostatics'. Where
  four spheres share a point to 1e-11 it grows sphere K by 4e-11 and starts
  over.
- **The radii and the coefficients are single-precision literals** in the
  source, 2e-8 of an area; the switches' `r₀` and `Δ` are double.
- **The tensions.** `T(r; r₀, Δ) = exp(Δ/(r − r₀ − Δ))` for `r < r₀ + Δ`,
  else 0, is a bond's switch, and `σ_K` is by K's element, sums over the
  other atoms of the element named:

  ```text
  H:              σ_H + σ_HC Σ_C T(1.55, 0.3) + σ_HO Σ_O T(1.55, 0.3)
  C:              σ_C + σ_CC Σ_C T(1.84, 0.3) + σ_CN (Σ_N T(1.84, 0.3))²
  N:              σ_N + σ_NC (Σ_C T(1.84, 0.3) B_C²)^1.3 + σ_NC3 Σ_C T(1.225, 0.065)
  O:              σ_O + σ_OC Σ_C T(1.33, 0.1) + σ_ON Σ_N T(1.5, 0.3)
                      + σ_OO Σ_O T(1.8, 0.3) + σ_OP Σ_P T(2.1, 0.3)
  F Si S Cl Br:   σ_Z;   any other: 0
  B_C = Σ_L T(r_CL; r₀, 0.3) over every atom L but C and the nitrogen,
        r₀ = H 1.55, C N O F 1.84, P S 2.20, Cl 2.10, Br 2.30, I 2.60
  ```

  In water the coefficients are numbers of their own and `σ_M = 0`. In any
  other solvent each is `a n + b α + c β`, and
  `σ_M = 0.35 γ − 4.19 φ² − 6.68 ψ²`. The numbers are in `src/cds.rs`. The
  source has switches for more pairs (C-C at 1.27 Å, H-N-N, H-O-H, N-C=O,
  O-S, O-Si, S-S, S-P), all with zero coefficients.

`solvent/smd_experiment.py` is a Python form of the same tensions over
another area, the sum of a 590-point switched surface's `A_P`; nothing calls
it, and its `get_cds` reads an attribute (`_solvent`) `SMD` does not have.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files, under `reference/data/` here and in
`experimental/host_scf`. The references are regenerated from the worktree
root:

```bash
uv sync --frozen --group tools --python 3.13
uv run --group tools python experimental/solvation/reference/harness.py
```

Every generator writes the same bytes on a rerun. The debug build is
optimized (`Cargo.toml`'s profiles, host_scf's), its contracts on.

## The modules

`src/lib.rs`, `Cargo.toml` and `Cargo.lock` are fixed for each round by its
first issue (#5665, #5896, #6395). Each module below fills its own
`src/<module>.rs`, its test, its generator and its section here; the line
under a later round's module's row is what it measured.

| Module | What | Issue |
|--------|------|-------|
| `reference` | The solvents and the reference readers | #5665 |
| `surface` | The cavity's points, areas, widths and owners | #5666 |
| `matrices` | S, D, A, and K and R of each method | #5667 |
| `esp` | The surface potential and the Fock term of charges | #5668 |
| `energy` | The charges, `G` and its Fock term at a fixed density | #5669 |
| `scf` | The solvated Hartree-Fock, and its total nuclear gradient | #5670, #5681 |
| `surface_gradient` | Derivatives of the surface side, contracted | #5671 |
| `esp_gradient` | Derivatives of the potential, contracted | #5672 |
| `gradient` | The solvent term of the nuclear gradient | #5673 |
| `response` | `δD -> δF`, and the polarizability in solvent | #5674 |
| `nonequilibrium` | Vertical processes and the state-averaged field | #5675 |
| `state_averaged_gradient` | The state-averaged field's explicit nuclear derivative, as a function of two densities | #5899 |
| | 1.1e-10 of the largest element from `g_I`'s difference; `gradient`'s at one density, 1.3e-16 | |
| `matrix_free` | S, D, K and R applied to a vector with nothing stored | #5905 |
| | within 3.6e-15 of the stored matrices, row by row; one `K x` at gly5 is 0.1 s (C-PCM) and 0.3 s (IEF-PCM) | |
| `iterative` | The charges by conjugate gradients and GMRES over `matrix_free` | #5906 |
| | within 4.1e-10 of the LU's charges at a residual of 1e-12; 51 (C-PCM) and 42 (IEF-PCM) iterations at gly5, 67 and 54 at gly20, at 1e-10 | |
| `walk` | The potential and the Fock term of a block of densities in one pass, no tensor held | #5908 |
| | within 3.4e-15 of the held tensor; a pass at gly5 is 60 to 130 s for one density or for nine, in 37 MB | |
| `point_counts` | The solvated SCF at 110, 194, 302 and 590 points a sphere: `tests/point_counts.rs`, no module | #5907 |
| | 3.4e-11 Eh of PySCF at every count; from 590 points, 110 are 13 to 73 μEh off in the total energy and 302 are 2 to 15 | |
| `threshold` | What a dropped surface point costs on gly5: `tests/threshold.rs`, no module | #5909 |
| | at the drop `G` jumps by 1.0e-15 Eh, rounding, and its derivative by 1.6e-13 Eh/bohr | |
| `scale` | gly5's solvated SCF, walked and iterative, timed by part: `examples/gly5.rs` and `tests/scale.rs`, no module | #5910 |
| | 8.1e-11 Eh of PySCF; the solvent is 87 to 94 % of a build, most of it the walk; 302 points leave 0.17 to 0.18 mEh of the energy, 110 leave 0.66 to 0.68 | |
| `surface_derivative` | The derivative of S, D, A, K and R applied to a vector, for every coordinate | #5911 |
| | 2.4e-8 of the difference, 3.0e-14 of `surface_gradient` | |
| `surface_hessian` | The second derivatives of S and of the areas, contracted | #5912 |
| | 1.4e-8 of the difference, symmetric to 3.9e-16 | |
| `double_layer_hessian` | The second derivative of D, contracted | #5913 |
| | 3.3e-11 of the difference, symmetric to 2.2e-16 | |
| `esp_derivative` | The derivative of the potential at every point, and of the Fock term as matrices | #5914 |
| | 8.5e-12 of the difference, 8.8e-15 of `esp_gradient` | |
| `esp_hessian` | The second derivative of the potential, contracted | #5915 |
| | 2.8e-11 of the difference, symmetric to 4.0e-16 | |
| `hessian` | The second derivative of `G` at a fixed density | #5916 |
| | 6.9e-9 of the difference, 1.6e-14 of PySCF (hartree/bohr²) | |
| `fock_derivative` | The nuclear derivative of the solvent's Fock term at a fixed density | #5918 |
| | 8.7e-12 of the difference, 4.9e-14 of PySCF | |
| `uhf` | The solvated unrestricted Hartree-Fock | #5919 |
| | 6.3e-13 Eh of PySCF on two open shells, `⟨S²⟩` 4.5e-10; the singlet 1.3e-12 Eh of `scf` | |
| `uhf_gradient` | The total gradient of the solvated UHF | #5920 |
| | 5.5e-10 of the difference, 1.4e-9 of PySCF (hartree/bohr) | |
| `smd` | SMD's radii and solvent table, and its electrostatics as IEF-PCM on them | #5921 |
| | 1.1e-15 of PySCF's surface, 8.7e-13 Eh of its electrostatic energy | |
| `cds` | SMD's cavity-dispersion-solvent-structure term, and the SMD total energy | #5922 |
| | 6.1e-18 Eh of PySCF's term on the three molecules, 7.7e-13 on gly5 | |
| `cds_gradient` | The nuclear gradient of `cds` | #5923 |
| | 3.1e-11 of the difference, 8.1e-17 of PySCF, on the three molecules (hartree/bohr) | |
| `frame` | The Lebedev directions under a rotation, and the energy's spread over orientations | #5924 |
| | atoms and frame turned together: `G` to 1.8e-15; the atoms alone: 5 to 17 μEh of range at 110 points, 2 to 3 at 302 | |
| `total_hessian` | The total nuclear Hessian of the solvated DF-RHF | #6396 |
| | 1.3e-8 of the difference, asymmetric by 6.9e-9, 4.5e-8 of PySCF (hartree/bohr²); 2.3 to 10 s a Hessian | |
| `stationary` | Relaxed geometries and harmonic frequencies in solvent | #6404 |
| | wavenumbers 1.4e-4 cm⁻¹ of PySCF; the rotations up to 103 cm⁻¹ unprojected; projecting moves a vibration by 4.2e-3 at the most | |
| `smd_gradient` | SMD's total energy and its nuclear gradient | #6397 |
| | 3.2e-9 of the difference, 2.0e-11 of PySCF (hartree/bohr) | |
| `cds_hessian` | The second derivative of `cds` | #6398 |
| | 5.3e-12 of the difference, symmetric to 5.7e-17 (hartree/bohr²); refused within 1e-3 Å of two spheres touching | |
| `smd_hessian` | SMD's total nuclear Hessian | #6405 |
| | 7.7e-8 of the difference, 3.8e-8 of PySCF's electrostatic part (hartree/bohr²) | |
| `dynamics` | Velocity Verlet on the solvated surface | #6399 |
| | half the step, a quarter of the energy's deviation (3.966); over 300 fs no drift, and the angular momentum off by up to 4.5 % at 110 points, 0.97 % at 302 | |
| `ks` | The solvated DF-RKS energy | #6400 |
| | 2.4e-12 Eh of PySCF, three functionals; at ε = 1 the vacuum's exactly | |
| `ks_gradient` | The total nuclear gradient of the solvated DF-RKS | #6406 |
| | 3.9e-9 of the difference, 2.3e-11 of PySCF (hartree/bohr) | |
| `ks_response` | The solvent's and the functional's kernel together, and the polarizability | #6407 |
| | 9.2e-11 of the difference, symmetric to 8.2e-14; the polarizability 1.0e-7 a.u. of PySCF | |
| `excitations` | Singlet TDA and TDDFT energies in solvent, and the state-specific correction | #6410 |
| | 2.6e-11 Eh of PySCF, both regimes; the shift 1.7e-16 of `vertical`'s | |
| `ks_hessian` | The total nuclear Hessian of the solvated DF-RKS | #6411 |
| | 2.8e-8 of the difference, asymmetric by 8.3e-9; the grid held, 8.6e-9 of PySCF (hartree/bohr²) | |

### The molecules, the solvents and the harness

The molecules are host_scf's three (water, formaldehyde, H2S; cc-pVDZ,
cc-pVDZ-JKFIT), read from its `molecules.json`. The solvents are water,
ε = 78.3553, and toluene, ε = 2.3741, in `reference/data/solvents.json`.
`reference/common.py` loads host_scf's by path for its `Mole` builder and
the AO map, and adds PySCF's `PCM` built with every default.
`reference/harness.py` (0.5 s) records the kept counts of gly5 and gly10
(`surface`, "At molecule scale") and each default surface:

| Molecule | Points of 302 a sphere | Under the switching function | Area, bohr² |
|----------|------------------------|------------------------------|-------------|
| water | 556 of 906 | 240 | 164.402 |
| formaldehyde | 672 of 1208 | 336 | 231.725 |
| h2s | 553 of 906 | 213 | 224.004 |

### `surface`

`Surface::new(molecule, &Options) -> Result<Surface>`: the kept points in
PySCF's order, with each one's normal, `F`, area, ζ, sphere radius and
owning atom, as plain arrays. `Options` is the points per sphere (302) and
the radii's scale (1.2). An element without a radius, or a point count
PySCF has no ξ for, is an error.

`Options` also carries `radii`, one per atom in bohr in place of the scaled
table (`tests/harness.rs`: the table's own radii give the same surface to
1e-15, exactly on every molecule), and `frame`, the rotation of every
sphere's directions ([`frame`](#frame)).

`tests/surface.rs`, against `reference/surface.py` (0.6 s; the test is
under 0.1 s), at 302 points a sphere and at 50 (the size `matrices`' whole goldens are at):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| coordinates and normals of the largest element; `F`, areas, ζ, radii element by element | 1e-12 | 1.2e-15 |
| the kept count; the owners | equal | equal |
| the total area against the harness's | 1e-12 | passes |

The smallest `F` kept is 3.2e-8 (water), 4.0e-7 (formaldehyde) and 1.2e-5
(H2S) at 302 points; PySCF's threshold itself (`w F > 1e-16`, so F near
2e-15) is far below any of them.

**At molecule scale** (`gen_surface` on `tests/data/gly*.xyz`; the sets
cc-pVDZ and cc-pVDZ-JKFIT, spherical), the points kept. gly5's and gly10's
are `reference/harness.py`'s, which `tests/harness.rs` holds the crate's
to; the larger two are the same function by hand:

| Molecule | Atoms | AOs | JKFIT | 110 a sphere | 194 | 302 | an `n × n` matrix at 302 |
|----------|-------|-----|-------|------|------|------|------|
| gly5 | 38 | 379 | 1861 | 2067 | 3315 | 4747 | 0.17 GiB |
| gly10 | 73 | 734 | 3606 | 3887 | 6243 | 8903 | 0.59 GiB |
| gly20 | 143 | 1444 | 7096 | 7525 | 12069 | 17209 | 2.21 GiB |
| gly30 | 213 | 2154 | 10586 | 11160 | 17891 | 25515 | 4.85 GiB |

Two fifths of each sphere's points survive, about 120 an atom at 302, 2.4
to 2.6 times the JKFIT set. Whole, `(μν|P)` over the packed pairs is
`n nao (nao + 1)/2` doubles, 19 GB at gly10 and 144 GB at gly20. The
smallest `F` is 7.8e-9 in gly5, 2.6e-11 in gly10 and 2.5e-14 in gly20 and
gly30, whose smallest `w F`, 1.1e-15, is a factor 11 over the threshold.

### `matrices`

| Item | What |
|------|------|
| `Method` | `CPcm`, `Cosmo`, `IefPcm`, `SsVPe`, with `scaling(ε)`, the README's `f` |
| `Matrices::new(&surface)` | S, D (`n × n`) and A's diagonal |
| `Matrices::k_and_r(method, ε)` | the method's K and R |
| `Solver::new(&matrices, method, ε)` | K factored once by partially pivoted LU |
| `Solver::solve(v)`, `solve_transpose(v)`, `adjoint(v)` | `K⁻¹ R v`; `Rᵀ K⁻ᵀ v`; `K⁻ᵀ v` |

**S's diagonal is not bounded.** It is `ζ √(2/π)/F`, 6e8 on water, so a bar
on the largest element would let every other one go. The diagonal is held
element by element, S and D off it of the largest off-diagonal element, K
and R row by row. For the same reason `κ(K)` is 2e8 on water and says
nothing about the solve: `1/F` is a diagonal scaling, and K with its
diagonal scaled to one has κ under 40 at 50 points a sphere (under 80 at
302). A nearly switched-off point carries a charge that vanishes with F.

`tests/matrices.rs`, against `reference/matrices.py` (1.3 s; the test is 0.5 s): whole matrices
at 50 points a sphere; at the default 302, where one matrix passes the
repository's 3 MB file limit, each matrix's product with a seeded vector
from both sides, every element against the sum of its terms' magnitudes.

| Check | Bar | Largest seen |
|-------|-----|--------------|
| S, D, K and R at 50 points, every molecule, method and solvent | 1e-10 | 1.4e-15 |
| `M x` and `Mᵀ x` of all fourteen matrices at 302 points | 1e-10 | 2.2e-15 |
| `solve` at a seeded random `v` against the golden K and R | 1e-9 | 1.3e-15 |
| IEF-PCM's charges against C-PCM's at ε = 1e12 | 1e-8 | 9.3e-13 |
| SS(V)PE's distance from C-PCM's there, by the identity below | 1e-8 | 2.7e-12 |

**SS(V)PE does not reach the conductor limit on a discretized surface.** At
`f = 1` IEF-PCM factors, `K = (1 − X) S` and `R = −(1 − X)` with
`X = D A/(2π)`, so its charges are C-PCM's, `q_c = −S⁻¹ v`, whatever the
surface. SS(V)PE symmetrizes K and leaves R, so

```text
K (q − q_c) = ½ (X − S Xᵀ S⁻¹) v,
```

zero only where `X S` is symmetric: true of the continuous operators, not
of the matrices. At a seeded random `v` the charges are 6 to 8 % of the
largest off C-PCM's. #5667 asked for equality to 1e-8, which no
implementation of PySCF's SS(V)PE meets; the test holds the identity.

### `esp`

| Function | What |
|----------|------|
| `aux_set(&surface)` | the all-s auxiliary `BasisSet`, one unit-charge Gaussian of exponent ζ² per point |
| `nuclear(molecule, &surface)` | the nuclei's potential, closed form |
| `electronic(basis, &aux, d)` | `−Σ (μν\|P) D_μν` through `three_center::contract_density` |
| `fock(basis, &aux, q)` | `−Σ (μν\|P) q_P` through `three_center::contract_aux` |

The potential is `nuclear + electronic`; `fock` is `electronic`'s adjoint,
sign included. The shell's coefficient is the unit charge's `(α/π)^{3/2}`
and must not be primitive-normalized, which is a unit self-overlap.

`tests/esp.rs`, against `reference/esp.py` (0.7 s; the test is 0.8 s) at two seeded random
densities and charge vectors per molecule:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the nuclei's potential, of the largest element | 1e-10 | 6.9e-16 |
| the total potential | 1e-10 | 2.9e-14 |
| the Fock term | 1e-10 | 1.5e-13 |
| `⟨q, v_el(D)⟩ = ⟨D, F(q)⟩`, relative | 1e-12 | 1.6e-15 |

One contraction over a default surface, debug, 4 threads: 0.02 s (water) to
0.05 s (formaldehyde, 672 points).

### `energy`

`Pcm::new(molecule, &basis, method, ε, &Options)` owns the surface, the
factored equations, the auxiliary set and the nuclei's potential;
`Pcm::term(D) -> (F, G)` is exactly what an `fb_host_scf::hook::Hook`
returns, the ½ and the nuclei's share in `G`. `Pcm::potential`, `fock` and
`symmetric_charges(&solver, v)` are its pieces.

**It holds the tensor `(μν|P)`** over the surface (4 MB for formaldehyde)
and contracts it by a matrix product, where `esp`'s direct contractions
rebuild the integrals: 0.1 s a term against a few milliseconds, and an SCF
or a response takes many. A test holds the two to 1e-12 of each other.

**Which charges the Fock term carries**: `q_sym = ½ (K⁻¹R + RᵀK⁻ᵀ) v`, half
the charges and half the transpose solve's, for every method. For C-PCM the
two are the same. With `K⁻¹ R v` alone the Fock term is not `G`'s
derivative for IEF-PCM or for SS(V)PE, whose `K` is symmetric and `K⁻¹ R`
is not.

`tests/energy.rs`, against `reference/energy.py` (5.2 s) at `esp`'s two
seeded densities and the vacuum RHF's; every molecule, method and solvent,
2.1 s in debug:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `q` and `q_sym`, of the largest | 1e-9 | 2.7e-12 |
| `G`, relative | 1e-9 | 2.6e-13 |
| (a) `⟨F, δD⟩` against the central difference of `G`, relative | 1e-11 | 5.1e-15 |
| the same with `K⁻¹ R v` alone, IEF-PCM and SS(V)PE (the check bites) | > 1e-9 | 3.0e-6 to 6.1e-3 |

`G` at the vacuum density, millihartree:

| Molecule | C-PCM, water / toluene | IEF-PCM | SS(V)PE |
|----------|------------------------|---------|---------|
| water | −9.092 / −5.330 | −9.040 / −4.484 | −9.000 / −4.470 |
| formaldehyde | −6.722 / −3.941 | −6.693 / −3.452 | −6.643 / −3.433 |
| h2s | −4.376 / −2.566 | −4.348 / −2.120 | −4.321 / −2.110 |

### `scf`

`solvated_rhf(molecule, &basis, &aux, core, &pcm, &rhf::Options) ->
Result<Solvated>`: `Pcm::term` as host_scf's hook. `Solvated` is the `Scf`
(its energy and Fock matrix include the solvent's), `G` and the charges.

`tests/scf.rs`, against `reference/scf.py` (68 s, PySCF's `RHF` with
`density_fit` and `PCM`, converged as host_scf's goldens), 1.7 s in debug:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the total energy, every molecule, method and solvent | 1e-8 Eh | 2.6e-12 |
| `G` | 1e-8 Eh | 3.4e-11 |
| the dipole moment | 1e-6 a.u. | 1.6e-9 |

ΔE is the total energy's change from the vacuum SCF, in millihartree, `μ`
the dipole's length in atomic units, and "builds" the Fock builds:

| Molecule | Case | E, hartree | ΔE | G | μ | builds |
|----------|------|-----------|----|---|---|--------|
| water | vacuum | −76.026778 | | | 0.8091 | 14 |
| | C-PCM, water | −76.036795 | −10.017 | −11.034 | 0.9081 | 14 |
| | C-PCM, toluene | −76.032414 | −5.636 | −5.959 | 0.8650 | 14 |
| | IEF-PCM, water | −76.036733 | −9.955 | −10.959 | 0.9075 | 14 |
| | IEF-PCM, toluene | −76.031477 | −4.699 | −4.924 | 0.8558 | 14 |
| | SS(V)PE, water | −76.036681 | −9.903 | −10.893 | 0.9067 | 14 |
| | SS(V)PE, toluene | −76.031461 | −4.683 | −4.906 | 0.8555 | 14 |
| formaldehyde | vacuum | −113.876224 | | | 1.0555 | 15 |
| | C-PCM, water | −113.884422 | −8.198 | −9.986 | 1.3066 | 15 |
| | C-PCM, toluene | −113.880631 | −4.407 | −4.927 | 1.1912 | 15 |
| | IEF-PCM, water | −113.884380 | −8.155 | −9.925 | 1.3053 | 15 |
| | IEF-PCM, toluene | −113.880028 | −3.804 | −4.191 | 1.1726 | 15 |
| | SS(V)PE, water | −113.884303 | −8.079 | −9.813 | 1.3028 | 16 |
| | SS(V)PE, toluene | −113.880006 | −3.781 | −4.164 | 1.1719 | 16 |
| h2s | vacuum | −398.694504 | | | 0.5114 | 13 |
| | C-PCM, water | −398.699511 | −5.007 | −5.776 | 0.6610 | 13 |
| | C-PCM, toluene | −398.697269 | −2.765 | −2.987 | 0.5913 | 13 |
| | IEF-PCM, water | −398.699476 | −4.972 | −5.731 | 0.6600 | 13 |
| | IEF-PCM, toluene | −398.696764 | −2.260 | −2.413 | 0.5781 | 13 |
| | SS(V)PE, water | −398.699436 | −4.932 | −5.674 | 0.6582 | 13 |
| | SS(V)PE, toluene | −398.696752 | −2.248 | −2.400 | 0.5776 | 13 |

`G` is larger than ΔE: the solute pays about a tenth of it back in its own
polarization.

**The total gradient** (#5681): `solvated_gradient(molecule, &basis, &aux,
&pcm, &solvated) -> Result<NuclearGradient>` is host_scf's `rhf_gradient` at
the solvated density with `gradient`'s `solvent_gradient` as its hook. The
solvated energy is stationary in `D`, so nothing responds there; for IEF-PCM
and SS(V)PE it is not stationary in the charges, and the transpose solve
`p = K⁻ᵀ v` inside `solvent_gradient` is what carries that.

`tests/total_gradient.rs`, at SCFs converged to 1e-10, against
`reference/total_gradient.py` (PySCF's `nuc_grad_method` of the solvated
DF-RHF, with the fitting set's response); hartree/bohr:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the central difference of the solvated SCF's energy, every molecule, method and solvent | 1e-7 | 4.1e-9 (h2s, SS(V)PE, water) |
| against PySCF | 1e-7 | 4.1e-11 (formaldehyde, SS(V)PE, water) |

The largest component of the total, and in brackets of the solvent's term:

| Molecule | C-PCM, water / toluene | IEF-PCM | SS(V)PE |
|----------|------------------------|---------|---------|
| water | 0.00936 (0.00747) / 0.01037 (0.00406) | 0.00937 (0.00743) / 0.01050 (0.00349) | 0.00929 (0.00717) / 0.01048 (0.00342) |
| formaldehyde | 0.01820 (0.00825) / 0.02347 (0.00434) | 0.01826 (0.00820) / 0.02422 (0.00362) | 0.01839 (0.00818) / 0.02426 (0.00362) |
| h2s | 0.00466 (0.00534) / 0.00421 (0.00281) | 0.00465 (0.00531) / 0.00413 (0.00247) | 0.00465 (0.00518) / 0.00413 (0.00243) |

The difference is the five-point one over displacements of 5e-4 and 1e-3
bohr. At those no point enters or leaves the cavity's kept set, which the test
asserts; at 2e-3, the five-point stencil's reach at a 1e-3 step, four of
water's displacements move one, and the difference still agrees to 3.5e-10
(`surface_gradient`, "What the drop threshold costs"). The test file is 94 s in
debug on the 4-core cloud container, its 720 solvated SCFs nearly all of it.

### `surface_gradient`

`SurfaceGradient::new(molecule, &surface, &Options)`, then contractions of
surface vectors `a`, `b` to `3 natoms` values, never a derivative array:

| Function | What |
|----------|------|
| `s(a, b)`, `d(a, b)`, `area(a)` | `Σ a_P b_Q ∂S_PQ`, `Σ a_P b_Q ∂D_PQ`, `Σ a_P ∂A_P` |
| `k(&matrices, method, ε, a, b)` | `aᵀ ∂K b`, from the three by the product rule |
| `r(&matrices, method, ε, a, b)` | `aᵀ ∂R b`; zero for C-PCM and COSMO |

A pair on one sphere keeps its distance and is skipped. The switching
function enters as `∂ ln F_P`: `∂A_P = A_P ∂ ln F_P`, and on S's diagonal
`∂S_PP = −S_PP ∂ ln F_P`. SS(V)PE's `∂K` is IEF-PCM's with `a` and `b`
exchanged and averaged, so each of its two triple products costs one.

`tests/surface_gradient.rs`, eight contractions on each molecule at seeded
random vectors, 2.7 s in debug:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) each contraction against the difference of `matrices`' output | 1e-7 | 2.0e-8 (K, IEF-PCM, water) |
| translation | 1e-11 | 3.2e-14 |
| the atoms and the points turned together | 1e-11 | 4.8e-14 |

Three things the check had to settle:

- **The vectors are `F_P` times a uniform number**, as a surface charge
  is. S's diagonal is `1/F`, so with unscaled vectors one point at
  F = 3e-8 is the whole of the contraction (5e11 on water) and its `1/x³`
  has no usable difference: 5e-4 off even at the step below.
- **The step is 1e-4 bohr, five-point.** The three-point difference at the
  issue's 1e-3 is 4e-6 to 2e-4 off, because the switching function's third
  derivative is about `60/R_sw³` and jumps at both ends, and its
  displacements move one or two points in or out of the kept set.
- **Turning the atoms alone is no symmetry.** The Lebedev directions are
  fixed in the laboratory, so `Σ R_A × g_A` of a contraction is not zero
  (it is of the gradient's own size at random vectors). Turned with their
  points, the contractions turn with them.

**What the drop threshold costs.** A point leaves the kept set where
`w F = 1e-16`, F near 2e-15; its charge there is about `v F/ζ`, so its
share of `G` is of order `v² F`, under 1e-14 hartree. The energy's step is
below rounding, and the gradient's (`∂F ~ x²`, x near 6e-6) is under
1e-9. No molecule here has a point within a factor 1e6 of the threshold; a
large one does (`surface`, "At molecule scale").
`threshold` measures both on gly5.

### `esp_gradient`

`potential_gradient(molecule, basis, &surface, &aux, d, q)`: `Σ_P q_P ∂v_P`,
`3 natoms` values, `v` the potential of nuclei and electrons. The electrons'
part is host_scf's `three_center_gradient::contract_product` over the all-s
set, each point's shell naming its owning atom, so its derivative lands
there with no folding here; the nuclei's is closed form. The switching
function is not in `v`.

`tests/esp_gradient.rs`, seeded random `D` and `q` (6 s in debug, all of it
the difference's integrals):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `esp`'s `⟨q, v(D)⟩`, of the largest element | 1e-7 | 7.5e-12 |
| translation | 1e-11 | 2.2e-14 |

The difference is host_scf's five-point one at 1e-3 bohr (its
`three_center_gradient` section has why).

### `gradient`

`solvent_gradient(&pcm, d)`: `∂G/∂R` at a fixed density, the formula of
"The scheme": `potential_gradient` at `q_sym` plus half of
`SurfaceGradient`'s `r(p, v) − k(p, q)`. The solvated SCF is variational in
`D`, so at a converged density this is all the solvent adds to a gradient.
`Pcm` keeps its molecule, method, ε and options for it.

`tests/gradient.rs`, 26 s in debug on four cores, most of it the
differences' integrals:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) at a seeded random `D`, against the difference of `G`, every case (hartree/bohr, of gradients up to 15) | 1e-7 | 7.8e-10 (formaldehyde, SS(V)PE, water) |
| at the converged densities, against `PCM.grad` (hartree/bohr) | 1e-7 | 2.2e-15 |
| translation, of the largest element | 1e-10 | 5.1e-14 |
| a quarter turn about z, of the largest element | 1e-10 | 5.9e-15 |

The difference is `surface_gradient`'s five-point one at 1e-4 bohr, for the
reasons given there. A general turn of the molecule is no exact symmetry
(the Lebedev directions stay in the laboratory); the quarter turn is, the
octahedral group mapping a Lebedev rule onto itself.

|∂G| at the converged densities, hartree/bohr:

| Molecule | C-PCM, water / toluene | IEF-PCM | SS(V)PE |
|----------|------------------------|---------|---------|
| water | 0.01376 / 0.00752 | 0.01368 / 0.00648 | 0.01322 / 0.00634 |
| formaldehyde | 0.01482 / 0.00780 | 0.01473 / 0.00664 | 0.01449 / 0.00657 |
| h2s | 0.01007 / 0.00534 | 0.01002 / 0.00470 | 0.00971 / 0.00460 |

### `response`

`kernel(&pcm, delta)`: the Fock term a symmetric `δD` induces, `energy`'s
with the nuclei dropped: `−(μν|P) q_sym[−(P|λσ) δD_λσ]`. It is `∂²G/∂D²`,
and it is on `q_sym`, so it is symmetric for every method. Boxed, it is
host_scf's `cphf::Kernel`; a Z-vector or a TDHF would take the same
function.

`tests/response.rs`, every case, 4 s in debug:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (c) `⟨a, K b⟩ = ⟨b, K a⟩`, relative | 1e-10 | 7.1e-15 |
| (a) against the central difference of `Pcm::term`'s Fock matrix, step 1 (exact), relative | 1e-11 | 9.9e-16 |
| the polarizability in solvent against PySCF's (a.u.) | 1e-6 | 4.4e-8 (H2S, C-PCM, water) |

On `K⁻¹ R v` alone the kernel is not symmetric: 3.5e-5 to 1.1e-2 off,
relative, for IEF-PCM and SS(V)PE. Without the kernel the polarizability is
0.4 to 4.7 a.u. off. PySCF's `gen_response` leaves the solvent out unless
`with_solvent.equilibrium_solvation` is set, which the golden sets: a static
field gives the solvent time to relax.

The mean polarizability, a.u. (vacuum: host_scf's `cphf` goldens):

| Molecule | vacuum | C-PCM, water / toluene | IEF-PCM | SS(V)PE |
|----------|--------|------------------------|---------|---------|
| water | 5.010 | 5.392 / 5.231 | 5.390 / 5.195 | 5.384 / 5.193 |
| formaldehyde | 12.689 | 14.629 / 13.780 | 14.617 / 13.602 | 14.586 / 13.592 |
| h2s | 14.671 | 17.832 / 16.378 | 17.810 / 16.077 | 17.769 / 16.065 |

### `nonequilibrium`

The two functionals an excited-state method can take from the model, as
functions of densities (`Q₀` and `Q∞` the symmetrized `Q` at ε and at the
optical `ε∞ = n²`; `q[v] = Q₀ v`):

| Function | What |
|----------|------|
| `Nonequilibrium::new(&pcm, ε∞)` | the cavity with a second factored solver |
| `slow_charges(D_i)` | `q_s = (Q₀ − Q∞) v_i`, frozen in a vertical transition |
| `vertical(D_i, D_f)` | the Fock term in `D_f` and `G = ½ v_f·Q∞ v_f + q_s·v_f − ½ q_s·v_i` |
| `state_averaged(&pcm, densities, weights)` | the field of `D̄ = Σ w_I D_I`: its Fock term, `G(D̄)`, each state's `g_I = q̄·v_I − ½ q̄·v̄`, and `g_I − G(D_I) = −½ (v_I − v̄)·Q₀ (v_I − v̄) ≥ 0` |

`tests/nonequilibrium.rs`, 3.6 s in debug, seeded random densities on every
case but the last row:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `vertical` at `ε∞ = ε` is `G(D_f)`; at `D_f = D_i`, `G(D_i)` (relative) | 1e-10 | 1.2e-15 |
| (a) `vertical`'s Fock term against its central difference in `D_f`, step 1 (exact), relative | 1e-11 | 1.1e-14 |
| one state at weight 1 is `energy`'s term, relative | 1e-12 | 0 |
| three states: `Σ w_I g_I = G(D̄)`, and the penalties, relative | 1e-10 | 4.5e-15 |
| PySCF's share of a TDA excitation (hartree) | 1e-8 | 8.0e-16 |

**The PySCF comparison.** The locked version has no state-specific
non-equilibrium energy. Its TDA has the linear-response one: the kernel
`K∞` at ε∞ = 1.78 in the A matrix, which adds `T : K∞ : T` to a singlet's
excitation energy, `T` its transition density. That is `vertical`'s second
difference along `T`, which `reference/nonequilibrium.py` checks on the
four lowest singlets of formaldehyde in water (−3.1e-4 to −7.0e-3 hartree).
It tests `Q∞`, not the slow charges, which rest on the two limits.

**Which one the tree's gradients differentiate: the state-averaged field.**
`Σ_I w_I E_I + G(D̄)` is variational in the orbitals and in every root's CI
vector, and its roots are eigenvectors of one Hamiltonian
`H + F̄`, `F̄ = −(μν|P) q̄_P`. So they stay orthogonal, their gaps are its
eigenvalue gaps, and a coupling between two of them is defined, which it is
not when each state sits in a field of its own. `E_I + g_I` is then what
[`casscf_gradient.md`](../../docs/casscf_gradient.md) and
[`nevpt2_gradient.md`](../../docs/nevpt2_gradient.md) would differentiate.
`vertical` is for a vertical energy, absorption or emission, evaluated on
the converged densities: the slow charges belong to another state, so its
surface is not one a molecule relaxes on, and no gradient of it is planned.

What the state-averaged field adds to those Lagrangians, with
`Δ_I = D_I − D̄` and `K` this package's `response::kernel`:

- **The explicit derivative**, for root I:
  `q̄·∂v_I + q[v_I − v̄]·∂v̄ + v̄ᵀ ∂Q₀ (v_I − ½ v̄)`, the first two terms
  `esp_gradient`'s at two pairs of density and charges, the last
  `surface_gradient`'s bilinear forms with two different vectors. At one
  state it is `gradient`'s.
- **The one-electron Hamiltonian** is `h + F̄` wherever the energy's is:
  the generalized Fock matrix, the CI's σ, NEVPT2's Dyall Hamiltonian.
- **The Z-vector's operator** gains `K(δD̄)`, `δD̄ = Σ_r w_r δD_r` from the
  orbitals and from every root's CI vector. This couples the roots' CI rows
  to each other, which the vacuum operator at fixed weights does not.
- **The right-hand side** gains `K(Δ_I)`: `g_I` is not stationary in `D̄`.
  It enters the orbital gradient at `D̄` and, for every root r, a CI source
  `2 w_r P K(Δ_I) c_r`. The vacuum equations have no CI source at fixed
  weights; with dynamic weights they already do. It is zero at one state.
- **The overlap's derivative** gains one term beside the `h + F̄` in the
  generalized Fock matrix, which is its share at a fixed `F̄`: orbitals that
  stay orthonormal move `D̄` too, `δD̄ = −½ (S⁻¹ S′ D̄ + D̄ S′ S⁻¹)`, so with
  `D_z` the multipliers' response density, root I has
  `−½ tr S′ (D̄ K S⁻¹ + S⁻¹ K D̄)` at `K = K(Δ_I + D_z)`. It is zero at one
  state and 2.4e-4 hartree/bohr on formaldehyde (`casscf/gradient.py`).
- **A coupling's numerator** ⟨I|∂(H + F̄)|J⟩ has the same terms with the
  symmetrized transition density `D_IJ` for both `D_I` and `Δ_I` and no
  nuclei: `q̄·∂v_IJ + q[v_IJ]·∂v̄ + v̄ᵀ ∂Q₀ v_IJ`, and `K(D_IJ)` on the
  right-hand side and, with `D_z`, in the overlap's term. At equal weights
  the operator is singular along the turn of two roots into each other, which
  is the gap's to divide: the Z-vector is solved off every averaged root.
- **NEVPT2** in this reference field (the solvent answers the CASSCF
  density, not the correlated one) reads `D̄` through `F̄` alone, so its
  unrelaxed correlation density `D⁽²⁾` joins the source, `K(Δ_I + D⁽²⁾)`,
  the overlap's term, `K(Δ_I + D⁽²⁾ + D_z)`, and `D_I` in `q̄·∂v`, `q[·]·∂v̄`
  and `v̄ᵀ ∂Q₀`, without the nuclei. Its energy moves with a turn of two
  averaged roots, at equal weights too, so the solve keeps the turns.
  QD-NEVPT2 is the same at its mixed densities
  ([`casscf/`](casscf/README.md#nevpt2_gradient)).
- **Unequal weights** put the turns into the Z-vector's space and `K(D_IJ)`'s
  part along them into a coupling's source
  ([`casscf/`](casscf/README.md#unequal)); **dynamic ones** add a multiplier a
  weight and `K(Σ_r δw_r D_r)`
  ([`casscf/`](casscf/README.md#dynamic_gradient)).

### `state_averaged_gradient`

`explicit(&pcm, d, d_bar, nuclei)`: the explicit derivative of
`nonequilibrium`'s section, `3 natoms` values at fixed AO densities, in the
field of `d_bar` (`x = v − ½ v̄`, `y = v − v̄` with the nuclei; `x = y = v`
without):

`q̄·∂v + Q₀ y·∂v̄ + v̄ᵀ ∂Q₀ x`

| `nuclei` | `v` | For |
|----------|-----|-----|
| `true` | the nuclei's and `d`'s | a root's `g_I`, `d = D_I` |
| `false` | `d`'s alone | a response density, or a coupling's symmetrized `D_IJ` |

`∂Q₀` is the symmetrized `K⁻¹R`'s, so its bilinear form is the mean of
`pᵀ(∂R b − ∂K q)`, `p = K⁻ᵀa`, `q = K⁻¹R b`, over `(a, b) = (v̄, x)` and
`(x, v̄)`. It is twice `gradient`'s surface work and one more
`potential_gradient`.

`tests/state_averaged_gradient.rs`, every molecule and method in water,
seeded random densities but for the last row, 103 s in debug on two threads
of a shared box:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `state_averaged`'s `g_I`, of the largest element | 1e-7 | 1.1e-10 |
| the form without nuclei is what a density added to the state's adds, relative | 1e-12 | 2.7e-13 |
| at one density, against `solvent_gradient`, relative | 1e-12 | 1.3e-16 |
| translation, of the largest element | 1e-11 | 2.6e-14 |
| a quarter turn about z, of the largest element | 1e-10 | 6.5e-15 |
| at a converged SA-CASSCF's densities, each root's and its multipliers', against `casscf/explicit.py` (hartree/bohr) | 1e-9 | 1.1e-15 |

### `matrix_free`

`Operator::new(&surface, method, ε)`, then products with a vector, each one
or two passes over the `n²` pairs on the rayon pool, holding a few vectors:

| Function | What |
|----------|------|
| `s(x)`, `d(x)`, `d_transpose(x)` | `S x`, `D x`, `Dᵀ x` |
| `k(x)`, `k_transpose(x)` | `K x`, `Kᵀ x`: `(1 − X) S` and `S (1 − Xᵀ)` factor by factor, `X = f D A/(2π)`; SS(V)PE's is the half sum of the two |
| `r(x)`, `r_transpose(x)` | `R x`, `Rᵀ x` |
| `k_diagonal()` | K's diagonal |

A row is summed by one thread, so a product is the same on any number.

`tests/matrix_free.rs` (2 s) against `Matrices`' stored matrices at a
seeded vector, an element against the sum of its terms' magnitudes; three
molecules, four methods, two solvents:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| every product, 50 and 302 points a sphere | 1e-12 | 3.6e-15 |
| `⟨y, M x⟩ = ⟨Mᵀ y, x⟩`, K and R, 302 points | 1e-12 | 8.4e-15 |

By hand, release, 4 threads of a 4-core container, the nuclei's potential,
water (ε = 78.3553). The machine was shared, its load 5 to 7, so a time is
good to a factor of two; the range is over the runs:

| Seconds | gly5, 4747 points | gly10, 8903 points |
|---------|------|------|
| `K x`, C-PCM | 0.06 to 0.16 | 0.2 to 0.4 |
| `K x`, IEF-PCM | 0.33 to 0.42 | 0.6 to 1.1 |
| `K x`, SS(V)PE | 0.24 to 0.65 | 0.8 to 1.5 |
| `Matrices::new` | 0.6 to 0.7 | |
| K and its LU, C-PCM / IEF-PCM | 1.6 to 1.9 / 5.2 to 5.6 | |

### `iterative`

`Solver::new(operator, Options)` over a `matrix_free::Operator`, with
`matrices::Solver`'s three solves, each from zero or from a start vector:

| Function | What |
|----------|------|
| `solve(v, start)` | `K⁻¹ R v`, `start` the last charges |
| `adjoint(v, start)` | `p = K⁻ᵀ v`, `start` the last `p` |
| `solve_transpose(v, start)` | `Rᵀ p` with that `p`, `start` the last `p` |

K is scaled by its diagonal from both sides; C-PCM and COSMO take conjugate
gradients, IEF-PCM and SS(V)PE GMRES. `Options` is the relative residual of
the scaled equations (1e-10), the iterations allowed (500, past which it is
an `Err`) and GMRES' restart length (100, which no case here reaches). A
residual is recomputed by a product before it is believed. A solve is
therefore one product of K past its count, two from a start vector.

**A residual of 1e-10 is not charges to 1e-9.** The error of the scaled
charges is up to κ times the residual, κ the scaled K's condition number,
and a solute's potential, smooth over the surface, comes within a factor of
two of that (IEF-PCM on water: 42 of κ = 68). At the default the charges are
off by up to 1.5e-8 of the largest. #5906 asked for 1e-9 there; the test
holds the κ bound at 1e-10, and the 1e-9 at a residual of 1e-12, a sixth
to a quarter more iterations. κ grows with the molecule: under 80 on the
three, 135 (C-PCM) and 198 (IEF-PCM) at gly5 (singular values, by hand).

`tests/iterative.rs` (about a minute on a shared machine; its gly5 case, 192 s
in debug and 145 s in release, is ignored), 302 points a sphere, at a seeded
vector and at the nuclei's potential, four methods, two solvents:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the three solves against the LU's, cold and warm, residual 1e-12 | 1e-9 | 1.9e-10 |
| the same at gly5, C-PCM and IEF-PCM, water (ignored; by hand) | 1e-9 | 4.1e-10 |
| the scaled charges' error over the default residual, against κ | κ | 0.62 κ |
| `⟨y, K⁻¹ x⟩ = ⟨K⁻ᵀ y, x⟩`, residual 1e-12 | 1e-9 | 1.1e-11 |

GMRES restarted every 5 converges to the same charges in twice the
iterations (water at 110 points); one iteration too few, or a residual of 1e-20, is the `Err`.

By hand, `cargo run --locked --release --example krylov -- gly5 --stored`,
then `gly10`, and `gly20 --cold`: the nuclei's potential, water, residual
1e-10, 4 threads of a 4-core container that was shared at a load of 5 to 9,
so the iterations are exact and a time is good to a factor of two (the range
is over the runs). The start is the answer with each charge moved by 1e-3 of
itself, alternately up and down.

| Iterations; seconds | gly5, 4747 points | gly10, 8903 | gly20, 17209 |
|---|---|---|---|
| C-PCM, `solve` cold | 51; 3.6 to 7.4 | 57; 11 to 21 | 67; 116 |
| from 1e-3 away | 37; 4.0 to 4.6 | 41; 8 to 16 | |
| IEF-PCM, `solve` cold | 42; 16 to 19 | 47; 29 to 46 | 54; 217 |
| from 1e-3 away | 31; 13 to 15 | 35; 24 to 33 | |
| `solve_transpose` cold | 43; 14 to 20 | 49; 30 to 47 | |
| SS(V)PE, `solve` cold | 47; 12 to 30 | 53; 42 to 68 | 62; 288 |
| from 1e-3 away | 34; 9 to 23 | 38; 49 to 94 | |
| `solve_transpose` cold | 47; 12 to 30 | 53; 83 to 109 | |

The iterations grow by a third over 3.6 times the points. What this buys is
memory, not time: the C-PCM solve at gly20 peaked at 7 MB resident, where S
alone is 2.2 GiB; but at gly5 one cold solve costs two to four LU factors
(1.6 to 1.9 s for C-PCM, 5.2 to 5.6 s for IEF-PCM), and the factor's own
solve is 0.05 s after. While K fits, factoring it, or iterating on it
stored, is the faster way.

### `walk`

| Function | What |
|----------|------|
| `potentials(basis, &aux, densities, batch)` | the electrons' potential of each density, one pass |
| `focks(basis, &aux, charges, batch)` | the Fock term of each charge vector, one pass |
| `Pcm::walked(.., batch)` | `Pcm::new` with the tensor never held: `term`, `potential` and `fock`, and so the SCF, the response and the gradient, walk |

A pass is host_scf's `tensor_into` over `batch` points at a time, contracted
with the whole block and overwritten: `8 batch nao (nao + 1)/2` bytes. A
Fock term takes two passes, since the charges need the potential at every
point first. `Pcm::walked` is a second constructor and not an argument, so
`Pcm::new`'s callers stand; it still factors K (`scf`'s `Iterated` does not).

`tests/walk.rs` (about a minute and a half on a shared machine), walked
against held at a seeded density, three molecules, three methods, two
solvents, batches of 1, 64 and one past the point count:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `term`'s F; `response::kernel` (a batch of 64) | 1e-12 | 2.4e-15; 3.4e-15 |
| `term`'s G | 1e-12 | equal |
| three densities and three charge vectors in one pass against three | 1e-13 | 2.1e-15 |
| water's solvated energies against `scf`'s golden, walked | 1e-10 Eh | 4.5e-13 |

By hand, `cargo run --locked --release --example walk -- --held`: gly5, 379
functions, 4747 points, 4 threads of a 4-core container shared at a load of
5 to 9, so a time is good to a factor of two (the range is over two runs):

| Seconds | k = 1 | 3 | 9 |
|---|---|---|---|
| k potentials in a pass, a batch of 64 | 62 to 92 | 61 to 94 | 63 |
| a density | 62 to 92 | 20 to 31 | 7 |
| k Fock terms in a pass | 78 to 90 | 65 to 75 | 88 |

A batch of 16 or of 256 is no different past that noise. A walked `term` is
two passes, 140 to 180 s, beside one `jk` of 7 to 12 s and a `Fit::new` of
26 s. Held, the tensor is 2.7 GB and one pass to make (93 s), then 0.4 s a
potential and 0.3 s a Fock term. The integrals are the whole cost, so a
block of response columns is walked for the price of one; host_scf's code
for them is a reference, neither screened nor tuned for s functions.

### `point_counts`

No module: `Options::points_per_sphere` takes any count with a ξ.
`tests/point_counts.rs` (25 s in debug on a shared machine, one test a
molecule), `solvated_rhf` against `reference/point_counts.py` (495 s on the
same machine, `scf.py`'s SCF on other spheres), three molecules, C-PCM and
IEF-PCM, water and toluene:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the total energy and `G` at 110, 194 and 590 points, and at 302 against `scf`'s golden | 1e-8 Eh | 3.4e-11 |
| the dipole moment | 1e-6 a.u. | 1.6e-9 |
| the kept count | equal | equal |

The kept points at 110 / 194 / 302 / 590 a sphere are 226 / 372 / 556 / 1015
(water), 280 / 458 / 672 / 1228 (formaldehyde) and 221 / 372 / 553 / 1026
(h2s).

**What the count costs**: each quantity at 110 / 194 / 302 points less its
value at 590, `|∂G|` the norm of `solvent_gradient` at the converged density.
A measurement, not gated:

| Molecule | Case | E, μEh | `G`, μEh | \|μ\|, 1e-3 a.u. | \|∂G\|, 1e-5 Eh/bohr |
|----------|------|--------|----------|----------------|--------------------|
| water | C-PCM, water | +72.9 / +31.8 / +14.6 | +90.2 / +39.4 / +18.2 | −0.8 / −0.4 / −0.2 | −9.1 / −7.9 / −2.9 |
| | IEF-PCM, water | +73.0 / +31.5 / +14.4 | +90.2 / +38.9 / +17.9 | −0.8 / −0.4 / −0.2 | −9.1 / −7.6 / −2.8 |
| | C-PCM, toluene | +38.8 / +16.9 / +7.8 | +44.0 / +19.2 / +8.8 | −0.4 / −0.2 / −0.1 | −4.3 / −4.0 / −1.5 |
| | IEF-PCM, toluene | +41.9 / +14.1 / +6.8 | +46.4 / +15.6 / +7.5 | −0.5 / −0.1 / −0.1 | −3.1 / −0.6 / +0.7 |
| formaldehyde | C-PCM, water | +32.2 / +16.2 / +8.1 | +57.7 / +28.1 / +14.1 | −1.9 / −0.9 / −0.4 | −13.9 / −9.5 / −3.4 |
| | IEF-PCM, water | +31.9 / +15.7 / +7.8 | +57.1 / +27.2 / +13.6 | −1.8 / −0.8 / −0.4 | −13.6 / −9.2 / −3.2 |
| | C-PCM, toluene | +13.5 / +7.0 / +3.5 | +20.1 / +10.1 / +5.1 | −0.9 / −0.4 / −0.2 | −6.6 / −4.6 / −1.6 |
| | IEF-PCM, toluene | +14.0 / +4.0 / +1.5 | +19.3 / +5.9 / +2.4 | −0.8 / −0.3 / −0.1 | −3.9 / −2.4 / −0.1 |
| h2s | C-PCM, water | +55.6 / +23.6 / +9.8 | +75.9 / +32.9 / +13.6 | −1.8 / −0.8 / −0.3 | +0.1 / +0.1 / +1.0 |
| | IEF-PCM, water | +54.5 / +23.2 / +9.7 | +74.4 / +32.4 / +13.4 | −1.8 / −0.8 / −0.3 | +0.7 / +0.4 / +1.2 |
| | C-PCM, toluene | +28.2 / +11.8 / +4.9 | +33.7 / +14.3 / +5.9 | −0.9 / −0.4 / −0.2 | +1.2 / +0.7 / +1.0 |
| | IEF-PCM, toluene | +17.5 / +8.1 / +3.9 | +20.7 / +9.7 / +4.6 | −0.6 / −0.3 / −0.1 | +8.7 / +4.4 / +2.5 |

- **110 points cost 13 to 73 μEh of the total energy, 302 points 2 to 15**
  (194: 4 to 32). Against the solvation's own 2 to 10 mEh that is up to 1.1 %
  and 0.2 %. 590 points are not converged either: the error falls about as
  `1/n`, which would leave up to 15 μEh there. That is an extrapolation; no
  finer sphere was run.
- **It has one sign**, too little solvation at fewer points, so much of it
  cancels between two geometries, and turning the grid does not remove it
  (`frame`).
- The dipole is short by up to 1.9e-3 a.u. at 110 points, 4.3e-4 at 302, and
  no component of the gradient term is off by more than 1.3e-4 hartree/bohr
  at 110 points, 2.9e-5 at 302.
- For that, 110 a sphere has 2.3 times fewer points on the glycine chains
  (`surface`, "At molecule scale") and 2.4 to 2.5 on these three.

### `threshold`

No module: `tests/threshold.rs` moves an atom of gly5 until a point leaves
the kept set, 302 points a sphere, C-PCM and IEF-PCM in water.

No point of gly5 is near the threshold as it stands: of its 4747 the
smallest `w F` is 3.0e-10, at F = 7.8e-9, 3e6 times over it. gly20 and gly30
come within a factor 11 (`surface`, "At molecule scale"). But F goes as the
cube of the switching argument, so the distance is small all the same:
moving the atom whose sphere that point is deepest in by 6.9e-4 bohr towards
it takes it across, at F = 2.6e-15. So a geometry step does drop points.

The potential is the nuclei's plus, on each atom, a monopole that screens the
nucleus to a seeded charge of up to half an electron, and a seeded dipole,
all moving with their atoms: up to 0.70 a.u. on the surface, 0.37 at the
point, `G` = −0.86 hartree. Bare nuclei would make `G` hundreds of hartree,
whose rounding is past the bar. The two sides of the drop are neighbouring
floating-point displacements.

| Check | Bar | C-PCM | IEF-PCM |
|-------|-----|-------|---------|
| the jump of `G` across the drop, hartree | 1e-12 | 3.3e-16 | 1.0e-15 |
| the jump of its derivative along the line, hartree/bohr | 1e-8 | 1.5e-13 | 1.6e-13 |
| the derivative against the five-point difference at 1e-4 bohr, the point kept | 1e-7 | 1.5e-11 | 4.7e-13 |
| the same, the point dropped | 1e-7 | 7.9e-12 | 2.3e-12 |

The jump of `G` is rounding. The dropped charge is 1.2e-17, a tenth of
the `v F/ζ` that `surface_gradient`'s estimate takes, because what charges
the point is `v` less the other charges' potential there. The derivative's
jump is that charge's own term, `½ q` times the residual potential times
`∂ ln F` = 3/(x R_sw) = 6e5: about 1e-13. So the threshold costs an optimizer
or a finite difference nothing, and 1e-16 can stay.

The jumps are 24 s in debug on a shared machine, one geometry's S and D
and two factored K a side; the difference, eight more geometries, is an
ignored test, 97 s, and was run by hand.

### `scale`

No module: `examples/gly5.rs` is gly5's solvated DF-RHF through `scf`'s
`Iterated`, where nothing of the tensor's size or of K's is held: `walk`'s
two passes for the potential and the Fock term, and `iterative`'s solves at
1e-10, each started from the last build's charges. 379 functions, 1861
JKFIT functions, water, against `reference/scale.py` (PySCF, with its
surface integrals held).

`cargo run --locked --release --example gly5 -- cpcm 302`, by hand on a
container of 4 cores, a batch of 256 points. The bar is 1e-7 hartree. Every
SCF takes 21 builds, and the seconds are means over the last 20 (the first
holds the fit):

| Method, points a sphere | ΔE; Δ`G`, Eh | J/K, s | walk, s | solve, s | Krylov iterations, first to last build | solvent's share | SCF, s |
|---|---|---|---|---|---|---|---|
| C-PCM, 110 (2067) | 5.1e-11; 2.0e-9 | 7.8 | 53 | 0.5 | 42 to 7 | 0.87 | 1303 |
| IEF-PCM, 110 | 2.1e-11; 2.0e-9 | 9.1 | 60 | 4.0 | 38 and 39 to 7 and 8 | 0.88 | 1613 |
| C-PCM, 302 (4747) | 4.5e-11; 6.5e-10 | 8.6 | 128 | 2.9 | 58 to 7 | 0.94 | 2952 |
| IEF-PCM, 302 | 8.1e-11; 5.6e-10 | 4.8 | 70 | 11.3 | 48 and 49 to 8 and 8 | 0.94 | 1911 |

The container was shared for the first three and mostly idle for the last,
so the seconds compare within a row and not between rows; the shares do
not depend on it as much. An SCF is past 15 minutes, so by the issue's rule
194 points were not run here; PySCF's are below.

- **The solvent is 87 to 94 % of a build, and most of it is the walk**: 81
  to 92 % of the build, the solve 1 to 13 %. The integrals are a reference's,
  neither screened nor tuned (`walk`), so the share says what a port has to
  make fast, not what it will cost there.
- **The warm start pays late.** The iterations fall by a third over the
  first ten builds and to 7 or 8 at the last, as the density's change does.

**What the count costs at this size**, PySCF's value less its value at 590
points (8373 kept), μEh. A measurement, not gated:

| Method | | 110 | 194 | 302 |
|---|---|---|---|---|
| C-PCM | E | +677 | +518 | +174 |
| C-PCM | `G` | +873 | +664 | +215 |
| IEF-PCM | E | +656 | +501 | +175 |
| IEF-PCM | `G` | +842 | +640 | +217 |

The error grows with the molecule: 302 points leave 0.17 to 0.18 mEh of the total
energy, against 2 to 15 μEh on the three small ones (`point_counts`), and
110 leave 0.66 to 0.68. As a part of `G` it does not: up to 0.3 % and
1.4 %, against 0.2 % and 1.1 % there. Nor does it fall as `1/n` from 110
to 194, so nothing here says what 590 leave.

`tests/scale.rs` (97 s in debug on a shared machine) is the same path on
formaldehyde, three methods, two solvents, against `scf`'s golden:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the total energy; `G` | 1e-8; 1e-8 Eh | 9.1e-13; 3.4e-11 |
| the last build's first solve takes fewer iterations than the first's | fewer | 4 or 5 against 30 to 33 |

### `surface_derivative`

`SurfaceDerivative::new(molecule, &surface, &Options)`, then `3 natoms`
vectors of one value per point for a surface vector `b`, one after the other
(`chunks_exact(n)` is one a coordinate), and no derivative matrix:

| Function | What |
|----------|------|
| `s(b)`, `d(b)`, `d_transpose(b)`, `area()` | `(∂S) b`, `(∂D) b`, `(∂D)ᵀ b`, `∂A`'s diagonal |
| `k(&matrices, method, ε, b)`, `k_transpose(…)` | `(∂K) b`, `(∂K)ᵀ b`, by the product rule |
| `r(&matrices, method, ε, b)`, `r_transpose(…)` | `(∂R) b`, `(∂R)ᵀ b`; zero for C-PCM and COSMO |

The transposes of K and R are not in the issue. The response of
`p = K⁻ᵀ v` is `K⁻ᵀ (∂v − (∂K)ᵀ p)` and that of `q_sym` needs `(∂R)ᵀ p`, so
`hessian` and `fock_derivative` both take them.

`tests/surface_derivative.rs`, each form on each molecule and method at
seeded random vectors scaled by `F_P`, 5 s in debug on two threads:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `matrices`' product, five-point at 1e-4 bohr | 1e-7 | 2.4e-8 (S, water); 1e-11 (D, A, R) |
| `a · (∂M b)` against `SurfaceGradient`'s closed form | 1e-12 | 3.0e-14 |
| translation: each vector's sum over the atoms | 1e-11 | 1.4e-15 |

**S's and K's elements are compared weighted by `F_P`**, the left vector's
scale. The issue's line, an unweighted open side, is false of the
difference rather than of the derivative: `(∂S)_PP b_P` is `u ∂ ln F_P` and
goes as `1/x`, x the switching argument. Water's point at F = 4e-8 is then
the largest element (1.6e4) and the step is a tenth of its x, so the
difference there is 1e-3 off. Weighted, the largest element is 27 and the
bar is on the whole surface. D, A and R need no weight.

### `surface_hessian`

`SurfaceHessian::new(molecule, &surface, &Options)`, then `s(a, b)`,
`Σ a_P b_Q ∂²S_PQ`, and `area(a)`, `Σ a_P ∂²A_P`, each a symmetric
`3 natoms × 3 natoms` matrix, element `(3 A + k) 3 natoms + (3 B + l)`.

The switching function enters as `ln F_P`, a sum over the other spheres, so
`∂² ln F_P` is one 3 × 3 block for each sphere whose switching region the
point is in (`surface`'s `log_switching_hessian`). What couples two different
other spheres is the product of the first derivatives:

```text
∂²A_P  = A_P  (∂ ln F_P ∂ ln F_P + ∂² ln F_P)
∂²S_PP = S_PP (∂ ln F_P ∂ ln F_P − ∂² ln F_P)
```

Off the diagonal `∂²S = −g 1 − (g'/r) d dᵀ`, on the owners' diagonal blocks
and negated between them; S is symmetric, so each pair is taken once.

`tests/surface_hessian.rs`, seeded random vectors scaled by `F_P`, 0.5 s in
debug:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `SurfaceGradient`'s `s` and `area` | 1e-6 | 1.4e-8 (S, water); 2.0e-11 (A) |
| symmetry | 1e-10 | 3.9e-16 |
| translation: each row's sum over the atoms | 1e-10 | 1.9e-14 |

**The step is 2.5e-5 bohr, not the issue's 1e-4.** At water's smallest F, 4e-8,
1e-4 is a tenth of the switching argument, and S's diagonal is `1/F`. The error falls by the rule's fourth order, so it is
the difference's and not the derivative's:

| S against the difference, step in bohr | 1e-4 | 5e-5 | 2.5e-5 | 1e-5 |
|---|---|---|---|---|
| water | 3.9e-6 | 2.3e-7 | 1.4e-8 | 3.6e-10 |
| formaldehyde | 8.1e-7 | 5.0e-8 | 3.1e-9 | 9.0e-11 |
| H2S | 8.7e-9 | 5.5e-10 | 3.6e-11 | 4.0e-11 |

### `double_layer_hessian`

`d(molecule, &surface, a, b)`: `Σ a_P b_Q ∂²D_PQ`, a symmetric
`3 natoms × 3 natoms` matrix laid out as `surface_hessian`'s. With
`D_PQ = g d·n_Q`, `d = r_P − r_Q` and the normal fixed, a pair's block is

```text
γ (d nᵀ + n dᵀ + d·n 1) + (γ'/r) (d·n) d dᵀ,   γ = g'/r
```

on the two owners' diagonal blocks and negated between them. D is not
symmetric in P and Q, so every ordered pair is taken. The diagonal is
constant and D has no switching function, so there is no other term.

`tests/double_layer_hessian.rs`, seeded random vectors scaled by `F_P`, 1.5 s
in debug on two threads:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `SurfaceGradient::d`, five-point at 1e-4 bohr | 1e-6 | 3.3e-11 |
| symmetry | 1e-10 | 2.2e-16 |
| translation: each row's sum over the atoms | 1e-10 | 2.0e-14 |
| one atom's surface: the matrix is zero | exact | 0 |

### `esp_derivative`

One block a coordinate, laid out as `surface_derivative`'s:

| Function | What |
|----------|------|
| `potential(molecule, basis, &surface, d)` | `∂v_P`, `3 natoms × n`: nuclei and electrons |
| `nuclear(molecule, &surface)` | its nuclear part |
| `fock(basis, &surface, q)` | `∂F_μν = −∂(μν\|P) q_P`, `3 natoms` symmetric `nao × nao` matrices, the functions and the points both moving |

They take the surface and not `esp`'s auxiliary set, which is a function of
it. host_scf's derivatives are contracted on every side and its pieces are
private, so the open loop is `src/esp_derivative/smeared.rs`: the nuclear
attraction's McMurchie-Davidson sum with the Boys argument's `p` replaced by
`p ζ²/(p + ζ²)`. A derivative acts on the pair's Hermite expansion, to any
order, and `esp_hessian` takes the same loop one order up. The Boys function
is `fb-integrals-host`'s source by a link, as in host_scf.

`potential` contracts `D` with the expansions before the points and `fock`
the points before the functions, so each costs about one closed gradient:
0.15 and 0.12 s on water against `potential_gradient`'s 0.13 s (debug, two
threads, the box shared).

`tests/esp_derivative.rs`, seeded random `D` and `q`, 31 s in debug on two
threads, nearly all of it the difference's integrals:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) `potential` against the difference of `esp`'s, five-point at 1e-3 bohr | 1e-7 | 1.7e-12 |
| (a) `fock` against that of `esp::fock` | 1e-7 | 8.5e-12 |
| `Σ_P q_P ∂v_P` is `potential_gradient`, `Σ D_μν ∂F_μν` its electronic part | 1e-12 | 8.8e-15 |
| translation | 1e-11 | 1.3e-15 |

### `esp_hessian`

`potential_hessian(molecule, basis, &surface, d, q)`: `Σ_P q_P ∂²v_P` at a
fixed density and charges, a symmetric `3 natoms × 3 natoms` matrix laid out
as `surface_hessian`'s; `nuclear(molecule, &surface, q)` is the nuclei's part.

The electrons' part is `esp_derivative`'s loop with two derivatives on the
orbital pair, 21 of them a primitive pair, against each atom's points summed
once: a step of an atom's points is minus the pair's. The nuclei's is S's
off-diagonal block at `ζ_P` (`−g 1 − (g'/r) d dᵀ`), nothing for a point and
its own nucleus.

`tests/esp_hessian.rs`, seeded random `D` and `q`, 36 s in debug on two
threads, nearly all of it the difference's gradients:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the difference of `potential_gradient`, five-point at 1e-3 bohr | 1e-7 | 2.8e-11 |
| the nuclei's part against its own difference | 1e-9 | 3.7e-12 |
| symmetry | 1e-10 | 4.0e-16 |
| translation: each row's sum over the atoms | 1e-10 | 2.7e-15 |

### `hessian`

`solvent_hessian(&pcm, d)`: `∂²G/∂R∂R` at a fixed symmetric density,
hartree/bohr², a symmetric `3 natoms × 3 natoms` matrix: the explicit solvent
term of a nuclear Hessian. `gradient`'s expression once more:

```text
∂_y ∂_x G = ∂_y q_sym · ∂_x v + q_sym · ∂²v
          + ½ [∂_y p · (∂_x R v − ∂_x K q) + ∂_x Rᵀ p · ∂_y v
               − ∂_x Kᵀ p · ∂_y q + pᵀ ∂²R v − pᵀ ∂²K q]
```

`esp_hessian` gives `q_sym · ∂²v` and `fock_derivative`'s `Response` the
charges' derivatives. `pᵀ ∂²K q` and `pᵀ ∂²R v` are the product rule over
`D A S` and `D A`: `surface_hessian` and `double_layer_hessian` where one
factor is differentiated twice, `surface_derivative`'s open forms where two
are. SS(V)PE's `∂²K` is IEF-PCM's with its two vectors exchanged and averaged.

**Not here**: the coupled term through the density's response, which is
`fock_derivative`'s right-hand side and `response::kernel` in a nuclear
coupled-perturbed solve: `total_hessian` puts them together.

`tests/hessian.rs`, 2 min in debug on two threads (the box shared), 100 s of
it the difference's 264 gradients:

| Check | Bar, hartree/bohr² | Largest seen |
|-------|-----|--------------|
| (a) at a seeded density in water, against the difference of `solvent_gradient`, five-point at 1e-4 bohr: every method on water and H2S, IEF-PCM on formaldehyde | 1e-6 | 6.9e-9 (of 11) |
| symmetry there | 1e-9 | 2.8e-14 |
| translation there | 1e-9 | 8.9e-13 |
| at the converged densities, every method and solvent, against PySCF's three pieces | 1e-7 | 1.6e-14 (of 0.029) |

The step stays at 1e-4 where `surface_hessian`'s had to shrink: the
difference is 1e-9 on water, whose point at F = 4e-8 was the trouble there.
`reference/hessian.py` takes 93 s.

### `fock_derivative`

`fock_derivative(&pcm, d)`: `∂F[D]` of `Pcm::term` at a fixed symmetric
density, `3 natoms` symmetric `nao × nao` matrices one after the other: the
solvent's term of a nuclear coupled-perturbed right-hand side, whose product
is `response::kernel`. With `q = K⁻¹ R v` and `p = K⁻ᵀ v`,

```text
∂q     = K⁻¹ (∂R v − ∂K q) + K⁻¹ R ∂v
∂p     = K⁻ᵀ (∂v − ∂Kᵀ p)
∂q_sym = ½ (∂q + ∂Rᵀ p + Rᵀ ∂p)
∂F_μν  = −∂(μν|P) q_sym,P − (μν|P) ∂q_sym,P
```

`esp_derivative` gives `∂v` and the first term, `surface_derivative` the
open forms, and `Solver::inverse` (`K⁻¹ b`, `b` not under `R`) is new in
`matrices` for the first line.

`tests/fock_derivative.rs`, 86 s in debug on two threads, 68 of them the
difference:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) at a seeded density, the three methods in water, against the difference of `Pcm::term`'s `F`, five-point at 1e-4 bohr | 1e-7 | 8.7e-12 |
| at the converged densities, every method and solvent, against `analytical_grad_vmat` | 1e-8 | 4.9e-14 |

`reference/fock_derivative.py` takes 28 s and writes the packed triangles,
0.8 MB.

### `uhf`

`solvated_uhf(molecule, &basis, &aux, core, &pcm, &rhf::Options) ->
Result<SolvatedUhf>`: `Pcm::term` as the hook of host_scf's `uhf`, which
calls it with the total density and adds its matrix to both spins.
`SolvatedUhf` is the `Uhf`, `G` and the charges.

`tests/uhf.rs`, 8 s in debug, on host_scf's two open shells (triplet
methylene, the OH radical), every method and solvent, against
`reference/uhf.py` (83 s, PySCF's `UHF` with `density_fit` and `PCM`):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the total energy | 1e-8 Eh | 6.3e-13 |
| `G` | 1e-8 Eh | 8.7e-12 |
| `⟨S²⟩` | 1e-6 | 4.5e-10 |
| the dipole moment | 1e-6 a.u. | 7.1e-10 |
| the three closed shells at a singlet against `solvated_rhf`, the energy; `G` | 1e-9 Eh | 1.3e-12; 6.7e-11 |

In water / toluene, ΔE the change from the vacuum UHF:

| Molecule | Method | ΔE, mEh | G, mEh | `⟨S²⟩` | μ, a.u. | builds |
|----------|--------|---------|--------|--------|---------|--------|
| methylene | vacuum | | | 2.015783 | 0.2167 | 16 |
| | C-PCM | −1.545 / −0.874 | −1.679 / −0.917 | 2.015599 / 2.015679 | 0.2524 / 0.2365 | 15 / 15 |
| | IEF-PCM | −1.534 / −0.721 | −1.667 / −0.750 | 2.015600 / 2.015698 | 0.2522 / 0.2332 | 15 / 15 |
| | SS(V)PE | −1.526 / −0.718 | −1.657 / −0.747 | 2.015601 / 2.015699 | 0.2519 / 0.2331 | 15 / 15 |
| hydroxyl | vacuum | | | 0.754599 | 0.7096 | 15 |
| | C-PCM | −7.028 / −3.938 | −7.808 / −4.186 | 0.754476 / 0.754528 | 0.8009 / 0.7613 | 105 / 100 |
| | IEF-PCM | −6.985 / −3.307 | −7.757 / −3.484 | 0.754476 / 0.754538 | 0.8004 / 0.7533 | 97 / 63 |
| | SS(V)PE | −6.943 / −3.293 | −7.705 / −3.469 | 0.754477 / 0.754538 | 0.7998 / 0.7532 | 50 / 67 |

**The OH radical's hole.** In vacuum it turns about the bond at no cost. In
the cavity the Lebedev points alone hold it: the smallest eigenvalue of the
orbital Hessian is 0.8e-6 to 4.0e-6 hartree (`curvature` in the goldens;
methylene's is 0.29), and turning the density once around changes the energy
by 4e-7 to 4.6e-6 hartree. So the DIIS takes 50 to 105 builds from the SAD
start, past host_scf's default limit of 100 for C-PCM in water: the tests
allow 300, and a longer history is worse (20 pairs do not reach 1e-10 in 1000
builds for three of the six cases). PySCF's DIIS stalls at a gradient near 1e-7
and its iterative second-order solver no lower, so `uhf.py` finishes each
run by Newton steps with the whole Hessian; every golden is a minimum. The
port will meet the same on any atom or linear molecule with an open π shell.

### `uhf_gradient`

`solvated_uhf_gradient(molecule, &basis, &aux, &pcm, &solvated) ->
Result<NuclearGradient>` is host_scf's `uhf_gradient` at the two solvated
spin densities, with `solvent_gradient` at their sum as its hook: `scf`'s
`solvated_gradient` for the open shell.

`tests/uhf_gradient.rs`, 27 s in debug, at SCFs converged to 1e-10, against
`reference/uhf_gradient.py` (under 2 min, `uhf.py`'s SCFs again; PySCF's
gradient with the fitting set's response); hartree/bohr:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the central difference of the solvated UHF's energy, both molecules, C-PCM and IEF-PCM in water | 1e-7 | 5.5e-10 (hydroxyl, IEF-PCM) |
| against PySCF, every method and solvent | 1e-7 | 1.4e-9 (hydroxyl, SS(V)PE, water) |
| water at a singlet against `solvated_gradient`, every method and solvent | 1e-9 | 2.6e-11 |

The difference is `scf`'s five-point one, over displacements of 5e-4 and
1e-3 bohr; the test asserts that none moves the kept set. The largest
component of the total, and in brackets of the solvent's term:

| Molecule | C-PCM, water / toluene | IEF-PCM | SS(V)PE |
|----------|------------------------|---------|---------|
| methylene | 0.00447 (0.00233) / 0.00458 (0.00132) | 0.00447 (0.00233) / 0.00463 (0.00120) | 0.00447 (0.00225) / 0.00463 (0.00117) |
| hydroxyl | 0.00699 (0.00739) / 0.00806 (0.00406) | 0.00700 (0.00735) / 0.00812 (0.00354) | 0.00701 (0.00718) / 0.00812 (0.00349) |

### `smd`

`solvents() -> Result<Vec<Solvent>>` is `solvent_db`'s rows of water and
toluene (`reference/data/smd_solvents.json`), `radius(element, α)` SMD's
sphere radius in bohr, and `options(molecule, &solvent) -> Result<Options>`
the cavity: `Pcm::new(.., IefPcm, solvent.epsilon, &options)` is SMD's
electrostatics. An element with neither an SMD radius nor a van der Waals
one is an error, where PySCF takes 1.999999 Å.

`tests/smd.rs`, against `reference/smd.py` (64 s; the test is 3.4 s in
debug), every molecule in both solvents:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the radii of the 40 elements through xenon that have one | 1e-15 | passes |
| each atom's kept count; each area and ζ | equal; 1e-12 | equal; 1.1e-15 |
| the total energy less the non-electrostatic term | 1e-8 Eh | 8.7e-13 |
| `G` | 1e-8 Eh | 1.9e-11 |
| the dipole moment | 1e-6 a.u. | 1.0e-9 |

| Molecule | Solvent | Points of 590 a sphere | `G`, mEh | the default IEF-PCM's (`scf`) |
|----------|---------|------------------------|----------|-------------------------------|
| water | water | 1093 | −17.086 | −10.959 |
| | toluene | 636 | −2.797 | −4.924 |
| formaldehyde | water | 1282 | −15.632 | −9.925 |
| | toluene | 1222 | −3.691 | −4.191 |
| h2s | water | 799 | −4.550 | −5.731 |
| | toluene | 799 | −1.897 | −2.413 |

Oxygen's sphere is what moves: 1.52 Å in water against the default's
1.824, and 2.294 in toluene, where it leaves water's hydrogens 46 points of
their 1180.

### `cds`

`free_energy(molecule, &smd::Solvent) -> Result<f64>` is `G_CDS` in
hartree, and `accessible_areas(molecule)` each atom's area in Å², for
elements through xenon. SMD's energy is `smd`'s solvated SCF plus it.

**The areas** are the routine's exact ones by another bookkeeping. On the
unit sphere about an atom each neighbour covers a cap; what is left is
bounded by the arcs of the caps' circles that no other cap covers, and its
solid angle is, modulo 4π, minus the sum over those arcs of the solid angle
each subtends from one fixed direction: a spherical triangle and a circular
segment. So no polygon is traced or counted, no vertex is decided, and the
routine's restart where four spheres meet has no counterpart. The tables are
kept in the source's single precision: in double the term is up to 5e-10
hartree off, and water's area 1.9e-8 of itself.

`tests/cds.rs`, against `reference/cds.py` (76 s, nearly all of it
`smd.py`'s SCFs again; the test is 2.7 s in debug), in both solvents. The
clusters are sixteen seeded ones of 12 to 27 atoms, all eleven elements the
tensions name in each, packed so that every switch opens and some spheres
are buried; the three molecules open three of the nine.

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `G_CDS`: the three molecules; the clusters; gly5 | 1e-8 Eh | 6.1e-18; 7.3e-17; 7.7e-13 |
| the total area (`areacds`): the same | 1e-8 | 1.6e-15; 3.6e-15; 4.2e-11 |
| SMD's total energy | 1e-8 Eh | 9.1e-13 |
| translation; a quarter turn | 1e-12 Eh | 1.7e-18 |
| a free sphere, lone caps and an enclosed sphere, closed forms | 1e-12 | passes |

gly5's distance is the bohr its `.xyz` is read with, not the routine. The
routine returns the total area alone, so one atom's is held only through
the sum and through `G_CDS`, whose tensions weight the atoms differently.

| Molecule | Area, Å² | `G_CDS`, mEh, water / toluene | `smd_experiment.py`'s areas instead |
|----------|----------|-------------------------------|--------------------------------------|
| water | 55.652 | +2.2977 / −1.3479 | −0.0073 / +0.0006 |
| formaldehyde | 74.026 | +6.5420 / +0.7860 | +0.0029 / +0.0029 |
| h2s | 70.494 | +1.5960 / −2.0916 | −0.0074 / −0.0025 |

The Lebedev form is 7e-6 hartree away at the most, seven hundred times the
bar.

### `cds_gradient`

`free_energy_gradient(molecule, &smd::Solvent) -> Result<Vec<f64>>`,
`3 natoms` values in hartree/bohr. An exposed region changes only as its
boundary moves, so no vertex is differentiated: with neighbour J's circle on
sphere K at the angle `acos c` about the unit vector `u` to it, `d` away,
and `φ` over that circle's exposed arcs,

```text
∂Ω_K/∂R_J = u (1/r_K − c/d) ∫dφ − (√(1 − c²)/d) ∫ (e₁ cos φ + e₂ sin φ) dφ
```

and K takes the negative of the sum. The tensions' slopes, in the bond
lengths, come with the tensions from `cds`.

`tests/cds_gradient.rs`, against `reference/cds_gradient.py` (8.1 s; the
test is 5.7 s in debug), in both solvents:

| Check | Bar, hartree/bohr | Largest seen |
|-------|-------------------|--------------|
| (a) the five-point difference of `G_CDS` at 1e-3 bohr, the three molecules | 1e-7 | 3.1e-11 |
| `get_cds_legacy`'s derivative: the three molecules; gly5; `cds`' clusters | 1e-7 | 8.1e-17; 2.3e-11; 2.6e-10 |
| with `solvent_gradient` on `smd`'s surface, `SMD.grad` at a fixed density | 1e-7 | 3.6e-15 |
| translation; a quarter turn | 1e-11; 1e-10 | 1.2e-19; 3.3e-19 |

The clusters' distance is the routine's own: its gradient takes one switch
width, nitrogen's inner one, as a single-precision 0.30 where its energy has
the double. Where nitrogen's term is zero (toluene, `α = 0`) they agree to
2.3e-16.

The largest component is 4.7e-4, 9.2e-4 and 4.5e-4 hartree/bohr in water
(water, formaldehyde, H2S), 6 to 8 % of `G`'s.

**The gradient jumps where two accessible spheres first touch**: a cap opens
at a finite rate, `∂Ω/∂d = 2π (1/r_K − 1/d)` at `d = r_K + r_J`. It is
PySCF's as well: two carbons in water go from 0 to 1.4e-3 hartree/bohr at
4.2 Å. An optimization that carries a contact across that distance meets a
kink in the energy, and `G_CDS` has no Hessian there.

### `frame`

`Options::frame` is a rotation, row by row, and every sphere's Lebedev
directions are `frame n_P`; the identity is PySCF's surface, to the bit. A
matrix that is no rotation to 1e-12, a reflection among them, is refused by
`Surface::new`'s contract. It is a constant and does not follow the
molecule, so no derivative has a term for it: each one reads the points and
the normals off the `Surface`, never the rule.

| Function | What |
|----------|------|
| `turned(molecule, &options, u)` | the atoms, about the origin, and the frame turned together |
| `rotations(count, seed)`, `turn(&u, r)` | seeded rotations, uniform over SO(3); `u r` |
| `spread(&options, count, seed, number)` | the lowest, the highest and the rms deviation of `number` over the molecule's orientations in a fixed frame |

A molecule turned by `u` in the frame `F` is the molecule at rest in `uᵀ F`,
turned. So `spread` turns only the frame, and a density is carried with its
molecule by leaving it alone.

`tests/frame.rs`, 24 s in debug on a shared machine, C-PCM, IEF-PCM and
SS(V)PE in water:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| atoms and frame turned together: the area and `G` at the nuclei's potential plus seeded dipoles, 110 and 302 points, relative | 1e-12 | 1.8e-15 |
| the kept count, the same | equal | equal |
| the atoms alone turned, against the atoms at rest in the frame turned back | 1e-12 | in the line above |
| the contractions of `surface_gradient`, `surface_hessian` and `double_layer_hessian` turn | 1e-11 | 5.6e-14 |

**How much `G` depends on the orientation.** `G` at the vacuum density, 32
seeded orientations, the same at each count; the range (highest less lowest)
and in brackets the rms deviation, μEh. A measurement, not gated; the counts
past 110 are an ignored test (127 s):

| Molecule | Method | 110 a sphere | 194 | 302 | 590 |
|----------|--------|--------------|-----|-----|-----|
| water | C-PCM | 17.2 (3.6) | 5.6 (1.3) | 2.4 (0.6) | 1.1 (0.3) |
| | IEF-PCM | 17.3 (3.6) | 6.0 (1.4) | 2.4 (0.6) | 1.2 (0.3) |
| formaldehyde | C-PCM | 4.6 (1.2) | 3.7 (1.1) | 2.2 (0.5) | 1.2 (0.2) |
| | IEF-PCM | 4.6 (1.2) | 3.7 (1.1) | 2.1 (0.5) | 1.2 (0.2) |
| h2s | C-PCM | 13.3 (3.2) | 8.3 (1.9) | 3.4 (0.9) | 1.9 (0.4) |
| | IEF-PCM | 13.2 (3.2) | 8.0 (1.9) | 3.3 (0.9) | 1.9 (0.4) |

At 302 points that is under 4 μEh of a `G` of 4 to 9 mEh. The error the
count itself makes is larger and of one sign, so no choice of frame removes
it: from 110 to 590 points at rest, water's `G` falls by 58 μEh, h2s's by 40
and formaldehyde's by 13.

### `total_hessian`

`hessian(molecule, &basis, &aux, &pcm, &solvated, &cphf::Options) ->
Result<NuclearHessian>`: host_scf's `rhf_hessian` of a `solvated_rhf`, its
`HessianHook` this package's three pieces:

| The hook's part | Here |
|-----------------|------|
| `second`, `∂²G/∂R∂R'` at a fixed D | `hessian::solvent_hessian` |
| `potentials`, `∂F_s/∂R` at a fixed D | `fock_derivative::fock_derivative` |
| `kernel`, `δD → δF_s` | `response::kernel` |

`terms` are `rhf_hessian`'s, the response's with the solvent in it; `hook` is
the solvent's explicit share; `total`, the sum, is not symmetrized.
`solvent_term(&pcm, d)` is the first two parts as a `HessianTerm`: what
another model over a `Pcm` (a functional's grid terms) adds its own to before
it calls `rhf_hessian`. `hessian` itself takes any `Pcm`, whatever its
surface and options.

`tests/total_hessian.rs`, 4.5 min in debug on two threads (the box shared), at
SCFs converged to 1e-10 and `cphf::Options::default()`, a residual of 1e-8.
C-PCM and IEF-PCM in water and IEF-PCM in toluene, on the three molecules:

| Check | Bar, hartree/bohr² | Largest seen: water, formaldehyde, H2S |
|-------|-----|--------------|
| (a) every column on water, three on the others, against the difference of `solvated_gradient`, five-point at 1e-3 bohr | 1e-6 | 3.3e-9, 1.3e-8, 1.6e-9 (of 0.71, 0.73, 0.32) |
| (c) symmetry, before any symmetrization | 1e-8 | 2.0e-9, 6.9e-9, 1.8e-9 |
| the sums over the atoms | 1e-8 | 4.7e-11, 2.9e-11, 1.1e-9 |
| against PySCF's, the fitting set's response in full | 1e-6 | 3.9e-8, 4.5e-8, 9.7e-9 |
| at ε = 1, C-PCM and IEF-PCM, against `rhf_hessian` of the vacuum SCF | 1e-10 | 0, 0, 0 |

The asymmetry is the response's residual, so a smaller `tolerance` lowers it.
PySCF's distance is its own: its matrix is 4.7e-8 from the difference of its
gradient (water, IEF-PCM in water) and up to 3.2e-8 asymmetric.

**What each part is worth**, on water in C-PCM: without `kernel` the matrix is
2.8e-2 hartree/bohr² wrong, without `potentials` 5.3e-2, and `second` itself
is up to 3.4e-2. Symmetry and the sums over the atoms see neither of the
first two missing (1.7e-9 and 3.9e-11 still): only the difference and PySCF
do.

One Hessian takes 2.3 to 10 s in debug, 107 to 162 products of the orbital
Hessian. `reference/total_hessian.py` took 27 min with the box loaded, the
printed difference included.

### `stationary`

| Function | What |
|----------|------|
| `Model { basis, aux, cavity }`, `evaluate(molecule)` | a DF-RHF by its sets' names, in a `Cavity` or none; its energy, gradient and Hessian at a geometry, a fresh SCF |
| `relax(molecule, &model)` | Newton steps with `total_hessian` at every iterate, the rigid motions projected out of the gradient and the step, to 1e-9 hartree/bohr; `Relaxed`, each iterate's gradient and point count in it |
| `frequencies(molecule, hessian, masses, project)` | the harmonic modes, cm⁻¹, an imaginary one negative, each with the shares of it that are translation and rotation; projected, `3 N − 6` (linear, `3 N − 5`) |
| `projected_gradient`, `torque` | the gradient without its rigid part; `Σ r × ∂E/∂R` |

The orientation is the start's: `relax` does not turn the molecule, so its end
is a minimum of the shape and not of the orientation, and keeps a torque.

**A step may change the kept set**, and nothing is done about it: each iterate
has its own surface. A point comes or goes where its weight times its
switching function is 1e-16. On water's way to its C-PCM minimum, 556 points
to 551, the first to leave moves the energy by 2.8e-14 hartree, the gradient by
8.7e-15 and the Hessian by 8.1e-11. No run took more than four evaluations.

`tests/stationary.rs`, 3.2 min in debug on two threads (the box shared), in
vacuum and, in water, C-PCM and IEF-PCM, against `reference/stationary.py` (4
min), PySCF's Hessian at the committed geometries
(`data/stationary/geometries.json`):

| Check | Bar | Largest seen: water, formaldehyde, H2S |
|-------|-----|----------------------------------------|
| the projected gradient at the relaxed point, a fresh SCF | 1e-6 hartree/bohr | 1.4e-12, 2.3e-10, 2.6e-14 |
| the translations | 0.1 cm⁻¹ | 7.2e-3, 6.4e-3, 3.0e-2 |
| in vacuum, the rotations | 0.1 cm⁻¹ | 1.5e-2, 2.0e-2, 1.8e-2 |
| PySCF's projected wavenumbers | 0.1 cm⁻¹ | 1.4e-4, 5.7e-5, 3.6e-5 |
| `relax` again, water in all three, the others in IEF-PCM, against the committed geometry | 1e-7 bohr | 0, 0, 0 |
| the gradient where a point leaves the kept set | 1e-9 hartree/bohr | 8.7e-15 |
| CO's, H2's and OCO's modes on springs, closed forms | 1e-2 cm⁻¹ | passes |

The orbital response is solved to 1e-10: at `cphf`'s 1e-8 water's rotations in
vacuum are 0.25 cm⁻¹. The gradient left does the same, so 1e-7 of it, which is
enough for a geometry, is 1 cm⁻¹ of a rotation, and the bar is 1e-9.

**What the solvent does**, 302 points; Å, degrees, cm⁻¹:

| | Vacuum | C-PCM | IEF-PCM |
|-|--------|-------|---------|
| water: OH; HOH | 0.9463; 104.62 | 0.9491; 103.80 | 0.9491; 103.81 |
| | 1776.2, 4113.7, 4212.1 | 1749.0, 4080.7, 4164.0 | 1749.3, 4080.9, 4164.2 |
| formaldehyde: CO; CH; HCH | 1.1821; 1.1017; 115.64 | 1.1900; 1.0986; 116.04 | 1.1900; 1.0986; 116.03 |
| | 1324.6, 1359.9, 1637.6, 2013.1, 3109.5, 3184.1 | 1342.7, 1352.9, 1628.7, 1966.5, 3145.1, 3231.2 | 1342.7, 1352.9, 1628.8, 1966.8, 3144.9, 3231.0 |
| h2s: SH; HSH | 1.3394; 94.07 | 1.3400; 94.79 | 1.3400; 94.79 |
| | 1306.7, 2859.1, 2872.6 | 1280.3, 2854.7, 2869.2 | 1280.4, 2854.7, 2869.2 |

The largest shifts are of the stretches: water's −33 and −48 cm⁻¹, and
formaldehyde's CO −47 and CH +36 and +47.

**The rotational residue** of the laboratory-fixed directions, at the relaxed
point of each count. The torque's largest component, hartree; the rotations
before the projection, and the most the projection moves a vibration, cm⁻¹:

| Molecule | A sphere | Torque | Rotations, C-PCM | Rotations, IEF-PCM | Projection moves |
|----------|----------|--------|------------------|--------------------|------------------|
| water | 110 | 4.1e-5 | −102, 41, 89 | −103, 41, 88 | 6.8e-4 |
| | 302 | 1.5e-5 | −43, −25, 60 | −41, −21, 61 | 1.0e-3 |
| | 590 | 1.3e-5 | −26, 28, 34 | −31, 30, 37 | 4.4e-5 |
| formaldehyde | 110 | 2.7e-5 | −28, −1, 19 | −30, −5, 19 | 5.1e-4 |
| | 302 | 5.0e-6 | −10, 7, 27 | −10, 9, 28 | 1.0e-4 |
| | 590 | 4.1e-6 | −27, −15, −11 | −27, −16, −12 | 1.4e-4 |
| h2s | 110 | 6.2e-5 | −87, −38, 53 | −86, −36, 54 | 4.4e-4 |
| | 302 | 4.0e-5 | −30, 22, 58 | −33, 12, 56 | 1.6e-3 |
| | 590 | 1.3e-5 | −69, −17, 26 | −67, −12, 27 | 1.7e-3 |

The torque falls with the count; the rotations hardly do, being the root of a
curvature. Unprojected they are up to 100 cm⁻¹, and in most orientations some
are imaginary, so a solvated Hessian's imaginary modes are to be counted after
the projection only.

**Turned.** The same, relaxed again in IEF-PCM in four other seeded frames. The
range of each vibration over the five orientations, and what going from 302
to 590 points changes, cm⁻¹:

| Molecule | Range at 110 | Range at 302 | 302 to 590 |
|----------|--------------|--------------|------------|
| water | 2.2, 0.4, 0.4 | 0.9, 0.2, 0.1 | −1.5, −0.1, −0.1 |
| formaldehyde | 1.1, 0.7, 0.6, 0.1, 0.7, 0.7 | 0.7, 1.0, 0.9, 0.2, 0.3, 0.3 | −0.6, −0.6, −0.6, −0.3, −0.2, −0.2 |
| h2s | 1.6, 0.4, 0.4 | 1.8, 0.2, 0.2 | −1.0, 0.1, 0.1 |

In every orientation projecting moves a vibration by 4.2e-3 cm⁻¹ at the most.

**The frame stays fixed.** Frequencies do not change `frame`'s decision. The
rotations a following frame would make exact zeros are the ones the projection
takes out, at a cost of 4e-3 cm⁻¹. What is left, 1 to 2 cm⁻¹ on a bend, is the
quadrature's error at that orientation; a following frame would hold it
constant and not lower it, for the frame's own derivatives in every gradient
and Hessian. More points are the cure, and 302 to 590 changes as much.

The tables are `relaxed_geometries`' (by hand, 11 min), which writes the
geometries too.

### `smd_gradient`

`smd_rhf(molecule, &basis, &aux, &core, &smd::Solvent, &rhf::Options) ->
Result<Smd>` is the solvated DF-RHF in SMD's solvent: IEF-PCM at
`smd::options`' surface and the solvent's ε, and `G_CDS`, which the SCF does
not see. `Smd::energy()` is SMD's total energy. `gradient(molecule, &basis,
&aux, &smd) -> Result<NuclearGradient>` is its derivative:
`scf::solvated_gradient` and `cds_gradient::free_energy_gradient`, both of
SMD's terms in `hook`. Oxygen's radius follows the solvent's acidity and no
geometry, so it adds no term. `Smd`'s fields are public: another point count
is a `Pcm` and a `solvated_rhf` of the caller's.

`tests/smd_gradient.rs`, 4 min in debug on two threads (the box shared), at
SCFs converged to 1e-10 in water and toluene, against
`reference/smd_gradient.py` (3 min):

| Check | Bar, hartree/bohr | Largest seen: water, formaldehyde, H2S |
|-------|-------------------|----------------------------------------|
| (a) the difference of `Smd::energy`, five-point at 5e-4 bohr | 1e-7 | 6.5e-10, 1.2e-9, 3.2e-9 |
| PySCF's SMD gradient, the fitting set's response in it | 1e-7 | 1.9e-12, 2.0e-11, 7.7e-12 |
| every pair's distance from its accessible spheres touching, from outside or inside | over 0.1 bohr | 1.20, 1.13, 1.39 |

The largest component, hartree/bohr, in water / toluene:

| Molecule | Points | The total | What SMD adds | `G_CDS`'s, which is missed without `cds_gradient` |
|----------|--------|-----------|---------------|---------------------------------------------------|
| water | 1093 / 636 | 8.5e-3 / 1.04e-2 | 8.8e-3 / 3.3e-3 | 4.7e-4 / 3.8e-5 |
| formaldehyde | 1282 / 1222 | 1.26e-2 / 2.51e-2 | 1.08e-2 / 4.2e-3 | 9.2e-4 / 7.7e-4 |
| h2s | 799 / 799 | 4.8e-3 / 4.1e-3 | 5.3e-3 / 2.4e-3 | 4.5e-4 / 1.6e-4 |

On formaldehyde in water the difference's displacements move one point in or
out of the kept set, 1282 to 1283, which `tests/total_gradient.rs` avoids at
302 points. It costs nothing: such a point's weight times its switching
function is 1e-16.

### `cds_hessian`

`free_energy_hessian(molecule, &smd::Solvent) -> Result<Vec<f64>>`:
`∂²G_CDS/∂R∂R'` in closed form, hartree/bohr², `solvent_hessian`'s layout,
not symmetrized. With `A_K = r² Ω_K` and `σ_K` holding `σ_M`,

```text
∂²G_CDS = Σ_K A_K ∂²σ_K + ∂σ_K ⊗ ∂A_K + ∂A_K ⊗ ∂σ_K + σ_K ∂²A_K.
```

**The tensions' part** is a sum of squares of linear forms in the distances:
the switches' `T''`, the C-N sum squared, and N-C's `n^1.3` with
`n = Σ T h²`, `h` a sum of switches itself.

**The areas' part.** `cds_gradient`'s slope is `∂Ω_K/∂R_J = ∫ w_J(x) dφ` over
the exposed arcs of J's circle, `w_J(x) = u_J/r_K − x/d_J`. Its derivative is
the integrand's with the arcs' angles held, and the motion of their ends. An
end is a vertex, where the circles of J and M cross, and there
`w_J · δR_J` is the rate at which J's circle sweeps past `x`, so

```text
∂²Ω_K/∂R_J∂R_M = Σ_vertices ∓ w_J ⊗ w_M / D,   D = det(u_J, u_M, x),
```

the sign the end's, + where the arc starts. K takes the negative of the sums.

**Where there is no Hessian it returns an error that names the atoms:**

| Where | What happens there | Refused within |
|-------|--------------------|----------------|
| two accessible spheres touch, from outside or from inside | the gradient jumps | 1e-3 Å of that distance |
| three meet in a single point: two circles on a sphere are tangent | `D = 0`, an arc's end moves infinitely fast | 1e-3 Å between the two circles, on the sphere, crossing or not |
| four share an arc's end | the Hessian jumps, finite on each side | 1e-10 of a radius, where the fourth cannot be told apart |

The first two only where no other sphere covers the place: there nothing
happens, and the matrix is right. One of `cds`' sixteen clusters (27 atoms) is
refused as it stands, a nitrogen and a carbon 9.6e-4 Å short of touching.

`tests/cds_hessian.rs`, 3.6 s in debug, in both solvents: the three molecules,
each at three seeded displacements of up to 0.2 bohr a coordinate, and the
other fifteen clusters, 12 to 26 atoms with C, N and O in each:

| Check | Bar, hartree/bohr² | Largest seen: molecules; clusters |
|-------|--------------------|-----------------------------------|
| (a) the difference of `free_energy_gradient`, five-point at 1e-4 bohr | 1e-7 | 5.2e-13; 5.3e-12 (of 2.0e-2; 2.1e-2) |
| (c) symmetry, as it stands | 1e-12 | 1.7e-18; 5.7e-17 |
| translation | 1e-10 | 4.3e-18; 1.2e-17 |
| `H (ω × R)` against `ω × g`, about each axis | 1e-10 | 7.6e-18; 8.7e-17 |
| a contact and a triple point, at them and to each side within the distance | an error naming the atoms | passes |
| past the distance, and at a covered contact or triple point, (a) again | 1e-7 | 3.5e-12 |

**The step.** Over the same cases, truncation and rounding, the largest seen:

| Step, bohr | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|------------|------|------|------|------|
| (a) | 1.0e-3 | 1.4e-5 | 5.3e-12 | 2.0e-12 |

At 1e-3 two rows of 48 are over 1e-7, both one cluster's, where a step crosses
a place without a Hessian; the next largest is 5.4e-8. The molecules'
largest there is 5.1e-9.

### `smd_hessian`

`hessian(molecule, &basis, &aux, &Smd, &cphf::Options) ->
Result<NuclearHessian>`: `total_hessian::hessian` of an `smd_gradient::Smd`,
and `cds_hessian::free_energy_hessian`, which the orbitals' response does not
see. `hook` is SMD's explicit share, both terms; `total` is not symmetrized.
A geometry that `cds_hessian` refuses is an error here too, before any work.

`tests/smd_hessian.rs`, 90 s in debug on two threads (the box shared), at SCFs
converged to 1e-10 and a response residual of 1e-8, against
`reference/smd_hessian.py` (2 to 4 min):

| Check | Bar, hartree/bohr² | Water in water | Formaldehyde in water | H2S in toluene |
|-------|--------------------|----------------|-----------------------|----------------|
| (a) three columns against the difference of `smd_gradient::gradient`, five-point at 1e-3 bohr | 1e-6 | 2.2e-9 | 7.7e-8 | 3.1e-8 |
| (c) symmetry, as it stands | 1e-8 | 1.2e-9 | 4.7e-9 | 2.0e-9 |
| the sums over the atoms | 1e-8 | 2.7e-11 | 2.1e-11 | 9.2e-10 |
| PySCF's, the electrostatic part | 1e-6 | 3.8e-8 | 2.1e-8 | 7.5e-9 |
| PySCF's `G_CDS` part, which it differences | 1.1 of its own error | 2.07e-11 | 1.77e-10 | 6.58e-9 |
| its own error, from the golden | | 2.07e-11 | 1.77e-10 | 6.58e-9 |
| the largest element: the total; SMD's explicit share; `G_CDS`'s | | 0.70; 3.6e-2; 4.0e-4 | 0.73; 4.2e-2; 4.3e-3 | 0.32; 1.6e-2; 1.2e-3 |

PySCF's is a two-point difference of its gradient at 1e-4 bohr. The golden's
`cds_error` is that against five points at the same step, which are closer by
four digits; the closed form is as far from PySCF's as those are, so the
distance is PySCF's truncation.

**The point count** (`what_the_point_count_costs_and_changes`, by hand, 70 s;
debug, two threads, the peak resident memory over what the SCF holds):

| Molecule | Points at 302 / 590 a sphere | `solvent_hessian`, s | its memory, MiB | the whole Hessian, s | 302 changes the matrix by, hartree/bohr² |
|----------|------------------------------|----------------------|-----------------|----------------------|------------------------------------------|
| water | 585 / 1093 | 1.1 / 2.1 | 7 / 22 | 2.6 / 5.3 | 3.1e-4 |
| formaldehyde | 699 / 1282 | 2.6 / 5.6 | 12 / 35 | 8.7 / 15.5 | 2.9e-4 |
| h2s (toluene) | 441 / 799 | 2.3 / 3.2 | 5 / 13 | 4.8 / 6.5 | 2.4e-4 |

The memory is two or so dense matrices over the points, so it grows as their
square, 3 times here; the time, as the points. On these molecules neither is a
reason for fewer. What 302 points change is nearly as much as `G_CDS`'s whole
part on water, and 2.4e-5 to 2.7e-5 hartree in the energy (H2S 8e-6), so the
two counts are not to be mixed: a Hessian at 302 is not the derivative of a
gradient at 590.

### `dynamics`

`Trajectory::new(model, molecule, velocities) -> Result<Trajectory>` and
`Trajectory::step(dt) -> Result<Crossings>`: velocity Verlet, atomic units,
the most abundant isotopes' masses. `Model` is the two basis sets, the SCF's
options and a `Solvent` or none; `Crossings` counts the points the step
dropped from the kept set and gained; `rotating(molecule, omega)` is a rigid
rotation's velocities. The cavity is rebuilt at each geometry in the
laboratory's `frame`, so points enter and leave as the molecule turns.

The first SCF is `solvated_rhf`'s, from the SAD density; host_scf's `rhf`
takes no other start, so each later one is a loop of this module's from the
last step's density, the same Fock matrix, residual and DIIS. That saves
little, about two builds of 15 at a tolerance of 1e-10.

`tests/dynamics.rs`, 123 s in debug on one thread of a shared machine: water
in IEF-PCM water at 110 points a sphere, turning about (3, −1, 2) once in
300 fs, over 50 fs:

| Check | Bar | Seen |
|-------|-----|------|
| the energy's largest deviation, at 0.5 fs over at 0.25 fs | 3.5 to 4.5 | 3.966 (4.972 and 1.254 μEh), 72 crossings in each |
| the total linear momentum, both steps | 1e-10 a.u. | 2.7e-12 |
| the last SCF against one from the SAD density: energy | 1e-10 Eh | 2.3e-13 |
| the same, the gradient | 1e-8 Eh/bohr | 2.3e-11 |

With `surface`'s threshold raised from 1e-16 to 1e-3, so that a crossing is a
jump, the ratio is 2.09 and the test fails.

**300 fs**, 600 steps of 0.5 fs, IEF-PCM in water, the SCF to 1e-10; water
turning once in 300 fs (0.84 mEh, \|L\| = 3.40 a.u.), formaldehyde once in
1000 fs (0.38 mEh, 7.08 a.u.). A measurement, not gated; 54 min on two threads
of a shared machine, one trajectory a thread, the seconds each one's:

```bash
RAYON_NUM_THREADS=2 cargo run --locked --release --example dynamics
```

| Molecule | Points | largest \|ΔE\|, μEh | drift, μEh/ps | halves, μEh | largest \|ΔL\|, % | largest \|P\| | dropped / gained | builds a step | seconds |
|---|---|---|---|---|---|---|---|---|---|
| water | vacuum | 8.71 | +0.01 | -0.029 | 0.0000 | 5.9e-12 | 0 / 0 | 14.0 | 76 |
| water | 110 | 4.99 | -0.10 | +0.011 | 4.5060 | 4.8e-12 | 233 / 235 | 13.4 | 250 |
| water | 302 | 5.06 | -0.13 | +0.008 | 0.7863 | 1.1e-11 | 688 / 682 | 13.4 | 373 |
| water | 590 | 5.06 | -0.12 | +0.009 | 0.4269 | 7.6e-12 | 1387 / 1386 | 13.4 | 711 |
| formaldehyde | vacuum | 6.85 | +0.24 | -0.002 | 0.0000 | 2.6e-11 | 0 / 0 | 16.3 | 311 |
| formaldehyde | 110 | 2.62 | +0.01 | +0.023 | 1.8554 | 1.8e-11 | 112 / 112 | 16.0 | 772 |
| formaldehyde | 302 | 2.60 | +0.01 | +0.023 | 0.9735 | 2.4e-11 | 322 / 334 | 15.9 | 1523 |
| formaldehyde | 590 | 2.59 | +0.02 | +0.023 | 0.4927 | 3.4e-11 | 669 / 683 | 15.9 | 2475 |

Deviations are from the first value, the drift is the energy's least-squares
slope, and `halves` its mean over the second half less that over the first.

- **The energy does not see the point count.** Its deviation is Verlet's,
  within 0.07 μEh of the same at 110, 302 and 590 points, under vacuum's, and
  it does not grow: 0.03 μEh or less between the halves, through up to 2773
  crossings. So a coarse surface is as conservative as a fine one: its forces
  are the derivative of its own energy.
- **The angular momentum does.** Verlet keeps it exactly where the energy
  does not change with orientation, vacuum's 0.0000 %; the laboratory's
  directions make a torque of the spread `frame` measures. In 300 fs that
  moved L by up to 4.5 % at 110 points, 0.97 % at 302 and 0.49 % at 590: 0.153
  / 0.027 / 0.015 a.u. in water, 0.131 / 0.069 / 0.035 in formaldehyde. The
  percentages are of slow rotations: the same torque is a smaller share of a
  larger L.
- **302 points can stay the default for dynamics.** 110 save a third to a
  half of the time and lose 1.9 to 5.7 times more of L; 590 halve what 302
  lose, at 1.6 to 1.9 times the time. Where only the energy's conservation
  matters, nothing here is against 110 but the energy's own error
  (`point_counts`).

A frame that turned with the molecule would remove the torque, but it would
give the gradient a term that none of these modules has.

### `ks`

`solvated_rks(molecule, &basis, &aux, level, functional, &pcm,
&rhf::Options) -> Result<SolvatedRks>`: host_scf's `rhf` at the functional's
fraction of exact exchange, `term` its one hook. `term(&grid, &ao,
functional, &pcm, d) -> Result<Term>` is `V_xc + F_solvent` as one matrix with
`E_xc`, `G` and the grid's electrons apart, `fb_grid::ks::vxc` and `Pcm::term`
summed. `SolvatedRks` is the one `Scf` twice, as the two packages' functions
take it: `solvated`, `scf`'s `Solvated`, and `rks`, an `fb_grid::ks_scf::Rks`.

**What a solvated `Rks` can be handed to.** The grid crate's functions put no
solvent in:

| `fb_grid` | On a solvated `Rks` |
|-----------|---------------------|
| `ks_excitations::matrices` | right as it stands on the solvated orbitals; the solvent's kernel is a term to add to A and B, and without it the solvent is frozen |
| `ks_excitations::{tda, tddft}` | right, for the matrices they are given |
| `ks_scf::gradient` | wrong: `∂G/∂R` is missing, and only that |
| `ks_scf::polarizability` | wrong: the solvent does not answer the field |
| `ks_scf::hessian` | wrong: `∂²G/∂R∂R'`, `∂F_solvent/∂R` and the solvent's kernel are missing |

`tests/ks.rs`, 35 s in debug on two threads: `lda,vwn`, `pbe,pbe` and B3LYP
on the SSF grid of level 1, the grid crate's gradient and response goldens'.
Against `reference/ks.py` (7.6 min on two threads, the box shared), which
takes the grid crate's own generator's PySCF object, its grid, functionals
and thresholds included, and solvates it:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the total energy, every molecule and functional, C-PCM and IEF-PCM in water | 1e-8 Eh | 2.4e-12 |
| `G` | 1e-8 Eh | 2.9e-11 |
| the dipole moment | 1e-6 a.u. | 4.7e-9 |
| `E_xc`; the electrons on the grid | 1e-8 | 6.6e-10; 5.3e-14 |
| at ε = 1, energy, `E_xc` and density against `fb_grid::ks_scf::rks` | 1e-10 | 0 |
| (a) `V_xc + F_solvent` against the difference of `E_xc + G` along a random symmetric δD, five-point at 1e-3 | 1e-7 relative | 4.9e-10 |

(a) is at a seeded positive definite `D`, not a converged one: there ρ stays
positive at every displaced density, where a random δD would take a converged
density's tail below the functionals' cut at zero.

IEF-PCM in water; ΔE is from the vacuum DF-RKS on the same grid, in
millihartree as `G`, and `μ`, its vacuum value in brackets, in atomic units.
C-PCM's ΔE is 0.02 to 0.06 lower:

| Molecule | Functional | E, hartree | ΔE | G | μ | builds |
|----------|------------|-----------|----|---|---|--------|
| water | `lda,vwn` | −75.863690 | −9.018 | −9.983 | 0.8663 (0.7665) | 12 |
| | `pbe,pbe` | −76.341799 | −8.373 | −9.279 | 0.8304 (0.7332) | 12 |
| | B3LYP | −76.429064 | −8.703 | −9.630 | 0.8487 (0.7514) | 11 |
| formaldehyde | `lda,vwn` | −113.593604 | −4.676 | −5.676 | 0.9641 (0.7735) | 13 |
| | `pbe,pbe` | −114.378210 | −4.426 | −5.369 | 0.9365 (0.7517) | 13 |
| | B3LYP | −114.512377 | −5.191 | −6.293 | 1.0208 (0.8226) | 12 |
| h2s | `lda,vwn` | −397.996651 | −5.114 | −5.956 | 0.6899 (0.5306) | 11 |
| | `pbe,pbe` | −399.215401 | −4.689 | −5.435 | 0.6460 (0.4970) | 11 |
| | B3LYP | −399.413822 | −4.537 | −5.242 | 0.6262 (0.4821) | 12 |

Against Hartree-Fock's (`scf`) formaldehyde's `G` is 37 to 46 percent
smaller, its vacuum dipole being 22 to 29 smaller; water's is 9 to 15 smaller,
and H2S' within 9 either way. Without `F_solvent` in F the
energy is 0.9 millihartree too high and `G` 1.9 off (water, `lda,vwn`,
C-PCM).

### `ks_gradient`

`gradient(&pcm, &SolvatedRks) -> Result<Gradient>`: host_scf's `rhf_gradient`
at the functional's exchange fraction, its hook the sum of
`fb_grid::ks_gradient::gradient` and `gradient`'s `solvent_gradient`. The
solvated energy is stationary in `D`, so the solvent adds its explicit term to
`fb_grid::ks_scf::gradient`'s and nothing else. The parts are apart: `terms`
(`rhf_gradient`'s six), `xc` (explicit, riding, weight) and `solvent`.

`tests/ks_gradient.rs`, 3 to 4 min in debug on two threads, at SCFs converged to
1e-10 on the level-1 grid: `lda,vwn`, `pbe,pbe` and B3LYP in water, IEF-PCM on
the three molecules and C-PCM on water. Hartree/bohr;
`reference/ks_gradient.py` takes 4 min:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) every component against the difference of `solvated_rks`' energy | 1e-7 | 3.9e-9 (h2s) |
| against PySCF's, `grid_response` and `auxbasis_response` set | 1e-7 | 2.3e-11 (formaldehyde) |
| the sum over the atoms | 1e-9 | 4.0e-14 |

The difference is `scf`'s five-point one over displacements of 5e-4 and 1e-3
bohr, the grid rebuilt at each; none moves a surface point in or out of the
kept set, which the test asserts.

The largest component of the total and, in brackets, of the solvent's term:

| Molecule | `lda,vwn` | `pbe,pbe` | B3LYP |
|----------|-----------|-----------|-------|
| water, C-PCM | 0.02129 (0.00731) | 0.02161 (0.00651) | 0.01434 (0.00678) |
| water | 0.02128 (0.00727) | 0.02160 (0.00647) | 0.01432 (0.00675) |
| formaldehyde | 0.01766 (0.00722) | 0.02128 (0.00636) | 0.01050 (0.00685) |
| h2s | 0.01718 (0.00592) | 0.01581 (0.00530) | 0.01115 (0.00507) |

The solvent's term is what `fb_grid::ks_scf::gradient` misses on a solvated
`Rks`. The sum over the atoms does not see it missing: the term is
translation invariant on its own (9.9e-15 still, on water in C-PCM), nor the weights'
derivatives, 0.66 hartree/bohr there; the difference and PySCF see both.

### `ks_response`

`kernel(&KsKernel, &pcm, delta)`: `f_xc[δD] + K_solvent[δD]`, the change of
`ks::term`'s matrix, as host_scf's `cphf::Kernel`; `polarizability(&rks, &pcm,
&cphf::Options)` is `cphf::polarizability` with it. Both take the cavity that
answers, which is the whole of the choice between two regimes:

| The field | The cavity | What answers |
|-----------|------------|--------------|
| static | the SCF's `pcm` | the relaxed solvent, `K₀` at ε |
| too quick for the solvent's nuclei | `optical(&pcm, ε∞)`, `pcm` with its equations at ε∞ = n² (water's 1.78) | the solvent's electrons, `K∞`; the slow charges stay the ground state's, already in the orbitals |

An excitation takes the solvent's half alone, `response::kernel` at
`optical`'s cavity or at `pcm`, beside `ks_excitations::matrices`, which has
`f_xc` in it. The field is the one at the solute: no cavity-field factor.

`tests/ks_response.rs`, 3.6 min in debug on two threads (the box shared):
`lda,vwn`, `pbe,pbe` and B3LYP on the level-1 grid, IEF-PCM in water, the
three molecules, both regimes; `reference/ks_response.py` takes 4 min:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (c) `⟨a, K b⟩ = ⟨b, K a⟩` at seeded random symmetric densities, relative | 1e-10 | 8.2e-14 |
| (a) against the difference of `ks::term`'s matrix, five-point at 1e-3, relative | 1e-7 | 9.2e-11 |
| `K∞` against `Nonequilibrium::vertical`'s Fock term, its slow charges frozen, relative | 1e-10 | 1.0e-15 |
| the polarizability against PySCF's (a.u.) | 1e-5 | 1.0e-7 |
| the polarizability against the five-point difference of the solvated dipole in a field of 1e-3, every element (a.u.) | 1e-5 | 2.3e-7 |

(a) and (c) are at a positive definite `D`, as `ks`'s. The optical
polarizability's difference is of SCFs whose slow charges are frozen at the
field-free density, `Nonequilibrium::vertical` as their hook.

The mean polarizability, a.u., all three on the solvated orbitals; "frozen"
is `fb_grid::ks_scf::polarizability`, which leaves the solvent out:

| Molecule | Functional | static | optical | frozen |
|----------|------------|--------|---------|--------|
| water | `lda,vwn` | 5.698 | 5.279 | 5.075 |
| | `pbe,pbe` | 5.800 | 5.367 | 5.155 |
| | B3LYP | 5.696 | 5.276 | 5.071 |
| formaldehyde | `lda,vwn` | 15.913 | 14.094 | 13.246 |
| | `pbe,pbe` | 15.848 | 14.039 | 13.195 |
| | B3LYP | 15.420 | 13.698 | 12.890 |
| h2s | `lda,vwn` | 18.123 | 15.723 | 14.661 |
| | `pbe,pbe` | 18.078 | 15.686 | 14.629 |
| | B3LYP | 17.990 | 15.615 | 14.565 |

So the relaxed solvent adds 12 to 24 percent and its electrons alone 4 to 7.

### `excitations`

`matrices(&rks, &pcm)`: `fb_grid::ks_excitations::matrices` of a solvated
`Rks` with the solvent's kernel, projected onto the pairs, added to A and to
B; that crate's `tda` and `tddft` take the result. The ground state's solvent
is in the orbital energies already. The cavity passed is the regime, as in
`ks_response`:

| Regime | The cavity | For |
|--------|------------|-----|
| vertical, the default choice | `ks_response::optical(&pcm, ε∞)`: `K∞`, the slow charges the ground state's | absorption, emission |
| equilibrium | the SCF's `pcm`: `K₀` | a state that outlives the solvent's relaxation |

**The corrected linear response**, a first-order state-specific energy, has
the solvent answer the state's charge and not its transition density.
`difference_density(&rks, x)` is TDA's unrelaxed
`ΔD = C_vir X Xᵀ C_virᵀ − C_occ Xᵀ X C_occᵀ` and
`state_specific_shift(&fast, &ΔD)` is `½ ΔD : K∞ : ΔD`. It is added to an
energy with the solvent frozen, `fb_grid::ks_excitations::{matrices, tda}` on
the solvated `Rks`, in place of the transition density's term. From
`Nonequilibrium::vertical`, quadratic in the final density:

```text
vertical(D₀, D₀ + ΔD) − vertical(D₀, D₀) = tr F_solvent ΔD + ½ ΔD : K∞ : ΔD,
```

the first term the ground state's field, in the orbital energies. TDDFT's
`ΔD`, with a Y in it, and the relaxed one of either are not built.

`tests/excitations.rs`, 1.3 to 1.8 min in debug on two threads (the box
shared): water and formaldehyde, `pbe,pbe` and B3LYP on the level-1 grid,
IEF-PCM in water, ε∞ = 1.78. `reference/excitations.py` takes 4.6 min:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the six lowest TDA and TDDFT energies, both regimes, against PySCF's (hartree) | 1e-6 | 2.6e-11 |
| their oscillator strengths, none of them degenerate to 1e-3 hartree | 1e-5 | 5.4e-11 |
| `K∞ = 0` (`ε∞ = 1`) against the grid crate's matrices and energies on the solvated orbitals | 1e-12 | 0 |
| the shift against `vertical`'s change less `tr F_solvent ΔD` (hartree) | 1e-10 | 1.7e-16 |
| `ΔD`'s electrons, and its hole's | 1e-10 | passes: 0 and 1 |

B3LYP, eV; "frozen" has no response of the solvent, "corrected" is it and the
shift. Six states in ascending order in each column, so a high one need not be
the same state across a row; these are the lowest:

| Molecule | State | | vacuum | frozen | vertical | equilibrium | corrected |
|----------|-------|-|--------|--------|----------|-------------|-----------|
| water | 1 | TDA | 7.643 | 8.132 | 8.108 | 8.059 | 7.971 |
| | | TDDFT | 7.615 | | 8.079 | 8.027 | |
| | 2 | TDA | 9.485 | 10.049 | 10.045 | 10.036 | 9.831 |
| | | TDDFT | 9.479 | | 10.039 | 10.030 | |
| formaldehyde | 1 | TDA | 4.026 | 4.127 | 4.119 | 4.102 | 4.073 |
| | | TDDFT | 4.003 | | 4.098 | 4.082 | |
| | 2 | TDA | 8.083 | 8.462 | 8.354 | 8.138 | 8.137 |
| | | TDDFT | 8.055 | | 8.336 | 8.130 | |

Most of the solvent's shift is the ground state's field in the orbital
energies. The transition density's term lowers these states by 0.004 to
0.11 eV, the difference density's by 0.05 to 0.33. The first is large where
the state is bright (formaldehyde's second, f 0.14) and at most 0.008 eV on the
two dark ones, water's second and formaldehyde's first, whose moved charge the
second still sees.
Leaving the solvent's kernel out of B moves water's TDDFT energies by up to
5.9e-4 hartree (`pbe,pbe`, vertical).

### `ks_hessian`

`hessian(&pcm, &SolvatedRks, &fb_grid::ks_scf::HessianOptions) ->
Result<Hessian>`: host_scf's `rhf_hessian` at the functional's exchange
fraction, each of its hook's three parts the grid crate's plus this
package's:

| The hook's part | The functional's | The solvent's |
|-----------------|------------------|---------------|
| `second`, at a fixed D | `ks_hessian::hessian_products` over the 3N unit directions | `hessian::solvent_hessian` |
| `potentials`, `∂F/∂R` at a fixed D | `vxc_derivative` | `fock_derivative` |
| `kernel`, `δD → δF` | `KsKernel` | `response::kernel` |

`terms` are `rhf_hessian`'s five, the response's with both models in it; `xc`
(explicit, riding, weight) and `solvent` are the explicit shares. `total` is
not symmetrized. The options' `GridResponse::Fixed` holds the grid's points
and weights, never the cavity: that is what PySCF's analytic Hessian
differentiates, and the derivative of no gradient.

`tests/ks_hessian.rs`, 2.7 min in debug on two threads (the box shared), at
SCFs converged to 1e-10 and responses to 1e-8: `pbe,pbe` and B3LYP on the
level-1 grid, IEF-PCM in water. Hartree/bohr²; `reference/ks_hessian.py` takes
7 min:

| Check | Bar | Largest seen: water, formaldehyde, H2S |
|-------|-----|--------------|
| (a) every column on water, two on formaldehyde, one on H2S, against the difference of `ks_gradient`, five-point at 1e-3 bohr | 1e-6 | 7.9e-9, 2.8e-8, 4.6e-9 (of 0.67, 0.67, 0.30) |
| (c) symmetry, before any symmetrization | 1e-7 | 5.2e-9, 8.3e-9, 2.5e-9 |
| the sums over the atoms | 1e-7 | 1.6e-11, 1.9e-11, 1.1e-9 |
| the grid held, against PySCF's | 1e-5 | 5.2e-9, 8.6e-9, 2.4e-9 |
| at ε = 1, against `fb_grid::ks_scf::hessian` (formaldehyde and H2S by hand, `--ignored`) | 1e-9 | 0, 0, 0 |

**What each part is worth**, on water with `pbe,pbe`: without the solvent's
`kernel` the matrix is 3.1e-2 hartree/bohr² wrong, without its `potentials`
6.0e-2, without its `second` 3.6e-2. The symmetry and the sums see none of the
three missing (4.4e-9 and 1.6e-11 still); the difference and PySCF do. The
grid's response, which PySCF leaves out, is 0.04 to 0.12 on water and
formaldehyde and 3.7 to 3.9 on H2S.

One Hessian takes 4 to 6 s on water in debug, 81 to 131 products of the
orbital Hessian over the three molecules.
