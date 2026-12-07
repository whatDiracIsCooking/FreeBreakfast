# The reference data

Generated reference data `fb-steps`' tests read, never hand-edited. Each
file is written by the `*_reference.py` beside it, whose docstring is its
provenance: what each number and array is, and the command that writes it.
A row here names a file's generator and that command, run from the
checkout root.

| Data | Read by | Written by |
|---|---|---|
| `multipoles.json` | `tests/multipoles_device.rs`: water's moments through the octupole and the bar's inputs | `multipoles_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/multipoles_reference.py`; it asserts its dipole is PySCF's `dip_moment` and its quadrupole the shift theorem's before writing |
| `multipoles_mp2.json` | `tests/multipoles_mp2_device.rs`: water's moments through the octupole over the relaxed DF-MP2 density and the bar's inputs | `multipoles_mp2_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/multipoles_mp2_reference.py`; it asserts its correction is `mp2_gradient_h2o_ccpvdz_relaxed.npy`, its dipole `mp2_gradient.json`'s relaxed one and its quadrupole the shift theorem's before writing |
| `mp2_gradient.json`, `mp2_gradient_<case>_{c,unrelaxed,relaxed}.npy` | `tests/mp2_gradient_host.rs`, and the DF-MP2 gradient's device cases | `mp2_gradient_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/mp2_gradient_reference.py` |
| `mp2_hessian_terms.json` | `mp2_hessian_device.rs` (the waters' dipole derivative), the parts' device cases; `docs/mp2_hessian.md`, "What the equations were checked against", and #2624's generator, which imports the script's `gradient` and `relaxed_dipole` | `mp2_hessian_dense.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_hessian_dense.py` |
| `mp2_hessian.json`, `mp2_hessian_<case>_unrelaxed_derivative.npy` | `mp2_hessian_device.rs`, the DF-MP2 Hessian's, dipole derivative's and intensities' device cases; and its first-order unrelaxed density's | `mp2_hessian_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_hessian_reference.py`; `tests/pytest/test_mp2_hessian_reference.py` guards its shape, keys and recorded bars |
| `mp2_polarizability.json` | `mp2_hessian_device.rs`'s two water cases, the DF-MP2 static polarizability | `mp2_polarizability_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_polarizability_reference.py`; it asserts its zero-field dipole is `mp2_gradient.json`'s relaxed one, its asymmetry and its gap to the same Richardson step at half the field under 1e-7 before writing |
| `transform_derivative.json`, `transform_derivative_h2o_{left,right,bx}.npy` | `tests/transform_derivative_device.rs` | `transform_derivative_reference.py`: `OMP_NUM_THREADS=1 uv run --frozen --group tools python steps/tests/data/transform_derivative_reference.py` |
| `mo_store.json`, `mo_store_h2o_{c,oo,vo,vv}.npy` | `tests/explicit_orbital_hessian_device.rs`: the written MO store against PySCF's transformed `cderi` | `mo_store_reference.py`: `OMP_NUM_THREADS=1 uv run --frozen --group tools python steps/tests/data/mo_store_reference.py`; `tests/pytest/test_mo_store_reference.py` guards its shapes, keys and the bar's quantities |
| `cubic_response.json`, `cubic_response_h2o_e0.npy` | `tests/cubic_response_device.rs`: the skew water's E0 against `tests/pytest/test_cubic_formula.py`'s `group_e0` on PySCF's quantities | `tools/emit/cubic_response_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python tools/emit/cubic_response_reference.py`; it asserts the group symmetric within 1e-10 of its largest element before writing |
| `df_gradient_device_fd.json` | `tests/df_gradient_device.rs`: the DF gradient pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test df_gradient_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
| `df_hessian_device_fd.json` | `tests/df_hessian_device.rs`: the explicit Hessian pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test df_hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
| `cubic_reference.json`, `cubic_reference_{h2o,h2co}.npy` | `tests/cubic_device.rs` (#2807): the cubic against Richardson differences of the analytic DF-RHF Hessian, water's full tensor and formaldehyde's three directions, at twice each case's `bound`; `tests/cubic_reference_guard.rs`: the inputs' hash, water's asymmetry and sum over the atoms | `tools/emit/rhf_cubic_reference.py`, on the RTX 3080 with the binary built release: `bash -c '. devtools/lib.sh && with_gpu_card cuda uv run --frozen --group tools python tools/emit/rhf_cubic_reference.py'`; its docstring derives the bound, and the file's `provenance` names the card and revision |
| `hessian_device_fd.json` | `tests/hessian_device.rs`: the whole Hessian against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |

## `mp2_gradient.json`

PySCF's DF-RHF + `mp.dfmp2.DFMP2` over one fitting set for the SCF and the
MP2, on `mp2.json`'s first four cases, each in the tree's own basis
documents. Hartree and bohr.

| Key | Meaning |
|---|---|
| `atoms` | The gradient's geometry, bohr: skew (C1) for water and ammonium, `mp2.json`'s for carbon monoxide |
| `scf_energy`, `e_os`, `e_ss`, `e_corr` | The energies at `atoms` |
| `energy_reference` | The same generator's energies at `mp2.json`'s geometry of the case, which ties it to that file at 1e-9 Eh |
| `gradient_h1`, `gradient_h2` | Central differences of E_scf + E_corr at 1e-3 and 2e-3 bohr, `n_atom × 3`, hartree/bohr |
| `truncation` | On the component where the two plain differences part most: central differences at 5e-4, 1e-3, 2e-3 and 4e-3 bohr, the ratios of their successive gaps (4 for a pure h² term) and the third derivative f‴ the gap implies. The host test's bar on the gap is (h₂² − h₁²)/6 × 4 Eh/bohr³ = 2e-6 hartree/bohr; the cases measure an f‴ of 0.89 (water), 0.21 (ammonium) and 2.12 Eh/bohr³ (carbon monoxide) |
| `gradient` | Their Richardson combination, (4 g(h) − g(2h)) / 3: the reference |
| `c` | The file of the orbitals, `nao × nao`, ascending in energy, the first `nocc` occupied |
| `unrelaxed`, `relaxed` | The files of `mp.dfmp2_native.DFRMP2`'s one-particle densities over the same fit, as below |
| `dipole` | The check of the relaxed density: its dipole against the energy's finite-field derivative |

The density files are the **MP2 correction alone**, PySCF's
`make_rdm1_unrelaxed()` and `make_rdm1_relaxed()` less the SCF's
`2 δ_ij` of the occupied block they include, spin-summed (a block's trace
counts electrons), transformed `C P C^T` to the AO basis, symmetric, in
the tree's AO order and the tree's normalization (PySCF's element divided
by `d_μ d_ν`, `d` a function's contraction norm; `molecule.py`). The total
density is `2 C_o C_o^T` over `c`'s first `nocc` columns plus a
correction. The relaxed one carries the z-vector, and with a frozen core
the frozen-active block, half in each triangle.

## `mp2_hessian.json`

Richardson central differences (h = 1e-3, 2e-3 bohr) of
`mp2_hessian_dense.py`'s analytic DF-MP2 gradient and relaxed dipole, on
`mp2_gradient.json`'s four cases at the same geometries, bases, charges
and frozen counts. Hartree, bohr and e; x = 3 A + k.

| Key | Meaning |
|---|---|
| `gradient`, `dipole`, `scf_energy`, `e_corr` | The dense script's at the central geometry |
| `hessian_h1`, `hessian_h2` | Central differences of the gradient, `3 n_atom × 3 n_atom`, rows x the displaced coordinate, unsymmetrized, hartree/bohr² |
| `hessian` | Their Richardson combination, (4 H(h) − H(2h)) / 3: the reference |
| `dipole_derivative`, `_h1`, `_h2` | The same of the relaxed dipole about the origin, `3 n_atom × 3`, e |
| `frequencies`, `intensities` | `pyscf.hessian.thermo.harmonic_analysis` of the symmetrized `hessian` at `COMMON_ISOTOPE_MASSES` (cm⁻¹, an imaginary mode negative) and the IR intensities in km/mol by `docs/hessian.md`, "Intensities" |
| `unrelaxed_derivative` | The waters only: the file of the Richardson difference of the unrelaxed MP2 density correction in the AO basis, `nao × nao × 3 n_atom`, in `mp2_gradient.json`'s convention |
| `found` | The generator's measured values against the top-level `bars`, each asserted before the file is written |
