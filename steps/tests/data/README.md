# The reference data

Generated reference data `fb-steps`' tests read, never hand-edited. Each
file is written by the `*_reference.py` beside it, whose docstring is its
provenance: what each number and array is, and the command that writes it.
A row here names a file's generator and that command, run from the
checkout root.

| Data | Read by | Written by |
|---|---|---|
| `mp2_gradient.json`, `mp2_gradient_<case>_{c,unrelaxed,relaxed}.npy` | `tests/mp2_gradient_host.rs`, and the DF-MP2 gradient's device cases | `mp2_gradient_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/mp2_gradient_reference.py` |
| `mp2_hessian_terms.json` | Nothing yet: `docs/mp2_hessian.md`, "What the equations were checked against", and #2624's generator, which imports the script's `gradient` and `relaxed_dipole` | `mp2_hessian_dense.py`: `OMP_NUM_THREADS=4 uv run --frozen --group tools python steps/tests/data/mp2_hessian_dense.py` |
| `df_gradient_device_fd.json` | `tests/df_gradient_device.rs`: the DF gradient pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test df_gradient_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
| `df_hessian_device_fd.json` | `tests/df_hessian_device.rs`: the explicit Hessian pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --release --locked -p fb-steps --test df_hessian_device -- --include-ignored --exact writes_the_difference_references --test-threads=1`; the file's `provenance` names the card and revision |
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
