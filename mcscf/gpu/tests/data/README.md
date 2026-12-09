# The reference data

Reference data `fb-mcscf`'s tests read, never hand-edited. A row here
names a file's generator and its command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `casscf_df.json` | `tests/fock_device.rs`: the water case's recorded CASCI and converged energies, \|g\| and per-pair g; `tests/hessian_device.rs`: its per-pair `hessian_diagonal`, `g_hessian_g` and `hessian_g_norm` at the CASCI start; `fb-steps`' `tests/casscf_device.rs`: `h2o_631g`'s and the two ROHF starts' geometries, spaces and weighted energies, `[casscf]` from the run's own SCF | Carried from `cpp-final:test/gtest/data/casscf/casscf_df.json`, written by `cpp-final:tools/emit/casscf_reference.py --only df` (its README there documents the cases, the keys and the drift, 1e-9) |
| `casscf_start.json`, `casscf_start_<case>_c.npy` | `tests/solve_device.rs`: the start orbitals of `casscf_df.json`'s closed-shell cases, `nao × nmo` in the tree's AO order and normalization, the loop is solved from (its weighted energy, each root's and ‖g‖ against `casscf_df.json`'s `casscf`) | `tools/emit/casscf_reference.py`, the exact RHF's orbitals picked by `active`, as frontier orbitals or by AVAS over the tree's `minao.json`, as `cpp-final:tools/emit/casscf_reference.py` picked them, each start's DF-CASCI checked against the fixture's `casci` at 1e-9: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_reference.py` |
| `casscf_fock.json`, `casscf_fock_h.npy`, `casscf_fock_{start,converged}_{c,gamma,gamma2}.npy` | `tests/fock_device.rs` and `tests/hessian_device.rs`: the orbitals and weighted RDMs the Fock and the Hessian are evaluated at | `tools/emit/casscf_fock_reference.py`, which checks its CASCI and converged energies against `casscf_df.json` at 1e-9: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_fock_reference.py` |
| `hessian_device_fd.json` | `tests/hessian_device.rs`: the central difference of the corrected gradient along two unit directions at the water's CASCI start, and g there, its guard | `tests/hessian_device.rs`'s `writes_the_difference_references` (`tests/common/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-mcscf --test hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1` |
| `relaxed_hessian_device_fd.json` | `tests/relaxed_hessian_device.rs`: the central difference of the corrected gradient, the CI re-solved at each point, along two unit directions at `casscf_stretched.json`'s `h2o_631g_sa3` and `h2o_631g_sa2_unequal` minima, and g there, its guard | `tests/relaxed_hessian_device.rs`'s `writes_the_difference_references` (`tests/common/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-mcscf --test relaxed_hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1` |
| `casscf_gradient.json` | The fixed-weight gradient and Z-vector tests (`tests/gradient_device.rs`, `tests/zvector_device.rs`, `tests/lagrangian_device.rs`): PySCF's `df.grad.casscf` terms on H₂O and the skew H₂O, and `df.grad.sacasscf`'s on both roots of H₂CO SA-2 with each root's `Lvec`; `fb-steps`' `tests/casscf_gradient_device.rs`: the H₂O case and CH₂'s triplet through `[casscf]` with `[gradient]` | `tools/emit/casscf_gradient_reference.py`, carried from `cpp-final:tools/emit/casscf_gradient_reference.py`, which checks its energies against `casscf_df.json`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_gradient_reference.py` |
| `dw_casscf.json` | `tests/dw_solve_device.rs`: the dynamically weighted H₂CO CAS(4,3) at β = 3 and 10 Eh⁻¹ from `casscf_start.json`'s `h2co_ccpvdz_sa2` start, each root's energy (1e-8) and the weights (1e-6) | `tools/emit/dw_casscf_reference.py`, PySCF's fixed-weight DF state average in an outer loop setting the weights from its roots until none moves by 1e-10, each solve polished by `casscf_gradient_reference.py`'s Newton steps over its fitted `_scf`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/dw_casscf_reference.py` |
| `casscf_stretched.json`, `casscf_stretched_<case>_{c,ci}.npy`, `casscf_stretched_<case>_root<I>_z_{orb,ci,theta}.npy` | The Z-vector and SA gradient tests (`tests/zvector_device.rs`, `tests/lagrangian_device.rs`): the stretched water's exact gradients and z where PySCF has no method (unequal weights, Θ at three roots) | `tools/emit/casscf_stretched_reference.py`, cut down from `cpp-final:tools/emit/casscf_hessian_reference.py` to the gradient: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_stretched_reference.py` |

Both generators read the tree's own `data/basis` and `data/aux_basis`
JSON. `tests/pytest/test_casscf_gradient_reference.py` holds each file to
its generator's schema and case list, and (slow, the `tools` group) reruns
both against the committed files: energies 1e-9 hartree, gradients 1e-8
hartree/bohr, z 1e-7 in magnitude.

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
