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
| `ccsd.json` | `tests/ccsd_reference_host.rs`, which ties each case's E_scf to its committed run directory and `mp2.json` and its starting MP2 energy to `mp2.json`, each within 1e-9 Eh; the `ccsd` step's device cases: PySCF's `RCCSD` over the SCF's own fit on `mp2.json`'s first four cases | `ccsd_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/ccsd_reference.py`, some 10 s on 12 threads, carbon monoxide's 7 s of it; `--case NAME` times one case and writes nothing; it asserts each case's last energy change under 1e-11 Eh and amplitude update under 1e-9 before writing |
| `ccsd_gradient.json` | `tests/ccsd_gradient_reference_host.rs`, which holds each case's central energy within 1e-9 Eh of `ccsd.json`'s, its two plain differences within 2e-6 hartree/bohr of each other and the Richardson gradient's sum over atoms under 1e-8 an axis; the DF-CCSD gradient's device cases: Richardson central differences of the DF-RHF + `RCCSD` energy over the SCF's own fit, PySCF's Λ norms and its unrelaxed one-particle density in the AO basis, on `ccsd.json`'s four cases at its geometries | `ccsd_gradient_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/ccsd_gradient_reference.py`, some 6 min on 12 threads, carbon monoxide's 24 displaced cc-pVTZ energies, some 10 s each, most of it; `--time` times one displaced energy of each case and prints the set's estimate; it asserts the guard's bars, the density's symmetry and traces, and every solve's convergence before writing |
| `mp2_gradient.json`, `mp2_gradient_<case>_{c,unrelaxed,relaxed}.npy` | `tests/mp2_gradient_host.rs`, and the DF-MP2 gradient's device cases; `fb-mp2`'s `tests/mp2_density_device.rs` reads its own byte-identical copy of the JSON and the `unrelaxed` and `relaxed` arrays (`mp2/gpu/tests/data/`) | `mp2_gradient_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/mp2_gradient_reference.py` |
| `mp2_hessian_terms.json` | `mp2_hessian_device.rs` (the waters' dipole derivative), the parts' device cases; `docs/mp2_hessian.md`, "What the equations were checked against", and #2624's generator, which imports the script's `gradient` and `relaxed_dipole` | `mp2_hessian_dense.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_hessian_dense.py` |
| `ccsd_terms.json` | `docs/ccsd.md`, "What the equations were checked against", and #3171's generator, which imports the script's `fitted`, `dress`, `dressed_fock`, `residuals`, `energy` and `solve` | `ccsd_dense.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/ccsd_dense.py`, about 15 s; it asserts its residuals at PySCF's RCCSD amplitudes, its CCSD energy against PySCF's and its MP2 energy against `DFMP2`'s before writing |
| `ccsd_gradient_terms.json` | `docs/ccsd_gradient.md`, "What the equations were checked against"; the Λ and density phases' device cases (#3174, #3175) | `ccsd_gradient_dense.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/ccsd_gradient_dense.py`; it asserts every bar of the page's "The bars" it can reach before writing |
| `ccsd_response.json` | `tests/ccsd_response_device.rs`: the DF-CCSD gradient's z, relaxed density and W in the AO basis, `ccsd_gradient_dense.py`'s equations at `ccsd_gradient.json`'s water, the run directory `h2o_ccpvdz`'s geometry, with every electron and with the 1s frozen | `ccsd_response_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/ccsd_response_reference.py`, some 40 s on 12 threads; it asserts `F^L − F^Lᵀ` and `W − ½ (F^L + F^Lᵀ)` under 1e-9 before writing |
| `eom_ccsd.json` | `tests/pytest/test_eom_ccsd_reference.py`, which recomputes the SHA-256 of each input it records (the orbital and fitting sets, the run directories' XYZ files), holds its geometries to those files within 1e-10 bohr, its SCFs to the run directories' within 1e-9 Eh, the water's CCSD to `ccsd.json`'s within 1e-10 Eh and, where PySCF is installed, the file to the generator's cases; the `eom` step's cases (#3489): PySCF's `EOMEESinglet` lowest four singlet ω over the SCF's own fit, the run directory `h2o_ccpvdz`'s water with every electron and `h2co_skew_ccpvdz`'s formaldehyde with its cores frozen, in cc-pVDZ, and the `[ccsd]` and `[eom]` keys each case sets | `eom_ccsd_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/eom_ccsd_reference.py`, some 6 s on 12 threads; it asserts the CCSD's and every root's convergence before writing; `--case NAME` runs one case and writes nothing |
| `mp2_hessian.json`, `mp2_hessian_<case>_unrelaxed_derivative.npy` | `mp2_hessian_device.rs`, the DF-MP2 Hessian's, dipole derivative's and intensities' device cases; and its first-order unrelaxed density's | `mp2_hessian_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_hessian_reference.py`; `tests/pytest/test_mp2_hessian_reference.py` guards its shape, keys and recorded bars |
| `mp2_polarizability.json` | `mp2_hessian_device.rs`'s two water cases, the DF-MP2 static polarizability | `mp2_polarizability_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_polarizability_reference.py`; it asserts its zero-field dipole is `mp2_gradient.json`'s relaxed one, its asymmetry and its gap to the same Richardson step at half the field under 1e-7 before writing |
| `rohf_stability.json` | `tests/stability_device.rs`: the water cation's and triplet methylene's three lowest ROHF orbital Hessian eigenvalues, and the UHF one's at their orbitals (ROHF → UHF), loading their committed runs | `rohf_stability_reference.py`: `OMP_NUM_THREADS=6 uv run --frozen --group tools python steps/tests/data/rohf_stability_reference.py`; it asserts `fb_scf::OrbitalHessian`'s open and external products, in numpy, are PySCF's `gen_g_hop_rohf` and `gen_g_hop_uhf` on random vectors to 1e-10 before writing; `tests/pytest/test_rohf_stability_reference.py` guards its stops, its tie to the runs and the bar's quantities |
| `mo_store.json`, `mo_store_h2o_{c,oo,vo,vv}.npy` | `tests/explicit_orbital_hessian_device.rs`: the written MO store against PySCF's transformed `cderi` | `mo_store_reference.py`: `OMP_NUM_THREADS=1 uv run --frozen --group tools python steps/tests/data/mo_store_reference.py`; `tests/pytest/test_mo_store_reference.py` guards its shapes, keys and the bar's quantities |
| `cubic_response.json`, `cubic_response_h2o_e0.npy` | `tests/cubic_response_device.rs`: the skew water's E0 against `tests/pytest/test_cubic_formula.py`'s `group_e0` on PySCF's quantities | `tools/emit/cubic_response_reference.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python tools/emit/cubic_response_reference.py`; it asserts the group symmetric within 1e-10 of its largest element before writing |
| `cubic_reference.json`, `cubic_reference_{h2o,h2co}.npy` | `tests/cubic_device.rs` (#2807): the cubic against Richardson differences of the analytic DF-RHF Hessian, water's full tensor and formaldehyde's three directions, at twice each case's `bound`; `tests/cubic_reference_guard.rs`: the inputs' hash, water's asymmetry and sum over the atoms | `tools/emit/rhf_cubic_reference.py`, on the RTX 3080 with the binary built release: `bash -c '. devtools/lib.sh && with_gpu_card cuda uv run --frozen --group tools python tools/emit/rhf_cubic_reference.py'`; its docstring derives the bound, and the file's `provenance` names the card and revision |
| `hessian_device_fd.json` | `tests/hessian_device.rs`: the whole Hessian against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
| `qd_nevpt2_gradient_device_fd.json` | `tests/qd_nevpt2_gradient_device.rs`: the QD-NEVPT2 states' gradients with a frozen core (`h2co_skew_ccpvdz_sa3` at `frozen_core = true`, every state, SC and PC) against the five-point difference of this tree's `[nevpt2]` QD energies along two seeded directions at h = 5e-3 bohr, after the guard on the undisplaced eigenvalues (#3330) | Its generator case, on an RTX A6000 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test qd_nevpt2_gradient_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
| `dry/<example>.budget.txt` | `tests/step_tables_host.rs`'s `every_examples_dry_budget_is_as_before`: each example's budget table over a dry plan, the `host:` line left out, one file an example | The test itself, from main at c5f04cd1 before the keys moved: `FB_WRITE_DRY_BUDGETS=1 cargo test --locked -p fb-steps --test step_tables_host every_examples_dry_budget_is_as_before`, which writes every example's file and removes one no example writes; a change to a step's budget regenerates it and the PR explains the diff |
| `dry/<example>.report.txt` | `src/registry.rs`'s `the_report_is_line_for_line_as_before`: each example's report over a dry budget, the steps' lines in the DAG's order, a line marking a step whose lines read past a dry `Output`'s empty buffers, one file an example | The test itself, from main at f2515a9f before the registry replaced `REPORTS`: `FB_WRITE_DRY_REPORTS=1 cargo test --locked -p fb-steps --lib the_report_is_line_for_line_as_before`, which writes every example's file and removes one no example writes; a change to a step's lines regenerates it and the PR explains the diff |
| `nevpt2_gradient/<case>.{toml,xyz}` | The NEVPT2 gradient's step tests (#3327, #3330): each carried gradient reference's case as a config, `[molecule]` (the geometry in Angstrom at CODATA 2018), `[basis]`, `[eri]`, `[scf]`, `[casscf]` (the space and weights) and `[nevpt2]` (`quasi_degenerate` on a state average's); the test adds `[gradient]` and the contraction | Written from the cases of `fb-mcscf`'s `tests/data/nevpt2_gradient/nevpt2_gradient.json` and `tests/data/qd_nevpt2_gradient/<case>.json` (that crate's data README has the cases) when they were carried (#3308); `tests/pytest/test_nevpt2_gradient_reference.py` holds each to its case's geometry (1e-10 bohr), basis, space and weights |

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
