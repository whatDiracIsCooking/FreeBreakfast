# The reference data

Generated reference data `fb-integrals`' tests read, never hand-edited.
Each file is written by the `*_reference.py` beside it, whose docstring is
its provenance, or by its test file's generator case. A row here names a
file's generator and that command, run from the checkout root. The
`*_reference.py` scripts load `steps/tests/data/molecule.py`, the molecule
as the tree reads it, by path.

| Data | Read by | Written by |
|---|---|---|
| `transform_derivative.json`, `transform_derivative_h2o_{left,right,bx}.npy` | `tests/device/transform_derivative_device.rs` | `transform_derivative_reference.py`: `OMP_NUM_THREADS=1 uv run --frozen --group tools python integrals/gpu/tests/data/transform_derivative_reference.py` |
| `transform_derivative_response.json`, `transform_derivative_response_h2o_{c,rx}.npy` | `tests/device/transform_derivative_device.rs`: the fit's whole response against the central differences | `transform_derivative_response_reference.py`: `OMP_NUM_THREADS=1 uv run --frozen --group tools python integrals/gpu/tests/data/transform_derivative_response_reference.py` |
| `df_hessian_device_fd.json` | `tests/device/df_hessian_device.rs`: the explicit Hessian pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-integrals --test device -- --ignored --exact df_hessian_device::writes_the_difference_references --test-threads=1`; the file's `provenance` names the card, the revision and the command it was written with, `-p fb-steps` from before the file moved here (#2874) |
| `df_gradient_device_fd.json` | `tests/device/df_gradient_device.rs`: the DF gradient pass against the directional differences, after the guard on the differenced quantity | Its generator case, on the RTX 3080 (`docs/testing.md`, "Finite-difference references are generated, not recomputed"): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-integrals --test device -- --ignored --exact df_gradient_device::writes_the_difference_references --test-threads=1`; the file's `provenance` names the card, the revision and the command it was written with, `-p fb-steps` from before the file moved here (#2877) |
| `active_space.json`, `active_space_h2o_{c,h,h_eff,eri,ppaa,papa}.npy` | `tests/device/active_space_device.rs`: the active-space integrals against PySCF's DF-CASSCF over the same aux set | `tools/emit/active_integrals_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/active_integrals_reference.py` |
