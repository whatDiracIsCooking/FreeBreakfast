# The reference data

Generated reference data `fb-mp2`'s tests read, never hand-edited. Each
file is written by a `*_reference.py`, whose docstring is its provenance:
what each array is, the checks it passed before it was written and the
command that writes it. A row here names a file's generator and that
command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `mp2_density.json`, `mp2_density_{h2o,nh4,co}_{c,epsilon}.npy`, `mp2_density_<case>_z.npy` | `tests/mp2_density_device.rs` (#2884), every case, its staleness guards F C = S C ε and `‖M z − ℓ‖` among them: the tree's own converged DF-RHF C and ε of `mp2_gradient.json`'s three systems (skew water and ammonium in cc-pVDZ / cc-pVDZ-JKFIT, carbon monoxide in cc-pVTZ / cc-pVTZ-JKFIT, unscreened, 1e-12 Eh and a commutator of 1e-10), and its own DF-MP2 Z-vector of each of the four cases at that C, so no SCF converges and no solve runs in the test | `mp2_density_reference.py`: `CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools python mp2/gpu/tests/data/mp2_density_reference.py`; it runs the tree's own binary (`cargo run --locked -p fb-steps --release --bin free-breakfast`) on each case's `calculation = "mp2_gradient"` config, and asserts C^T S C = 1 in the tree's overlap, PySCF's DF Fock matrix over the same fit satisfying F C = S C ε at the run's orbitals within 1e-8, and the Z-vector's true residual under 1e-9 before writing; `mp2_density.json` records the card, backend, revision and each run's `scf.json` and `mp2_response.json` |
| `mp2_gradient.json`, `mp2_gradient_<case>_{unrelaxed,relaxed}.npy` | `tests/mp2_density_device.rs`: PySCF's DF-MP2 unrelaxed and relaxed densities of the four cases, their geometries, bases, charges and frozen counts | a copy of `steps/tests/data/`'s files of the same names, which `fb-steps`' gradient cases also read, written by `steps/tests/data/mp2_gradient_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python steps/tests/data/mp2_gradient_reference.py`, then copied here; the two stay byte-identical (`doc_check/tests/copied_data.rs`) |
