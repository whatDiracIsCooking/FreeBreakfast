# The reference data

Generated reference data `fb-scf`'s tests read, never hand-edited. Each
file is written by the `*_reference.py` beside it, whose docstring is its
provenance: what each array is, the checks it passed before it was
written and the command that writes it. A row here names a file's
generator and that command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `cphf.json`, `cphf_h2o_{c,epsilon}.npy` | `tests/cphf_device.rs`, the CPHF case `one_right_hand_side_on_water_solves_with_no_hessian_response` (#2882), its staleness guard F C = S C ε among it: water's converged DF-RHF C and ε in cc-pVDZ / cc-pVDZ-JKFIT (`tests/data/h2o.xyz`), the orbital-Hessian system's orbitals with no SCF in the test | `cphf_reference.py`: `CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools python scf/gpu/tests/data/cphf_reference.py`; it runs the tree's own binary (`cargo run --locked -p fb-steps --release --bin free-breakfast`) on the case's config, and asserts C^T S C = 1 in the tree's overlap and PySCF's DF Fock matrix over the same fit satisfies F C = S C ε at the run's orbitals before writing; `cphf.json` records the card, backend, revision and the run's `scf.json` |
