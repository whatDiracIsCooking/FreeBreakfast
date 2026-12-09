# The reference data

Reference data `fb-mcscf`'s tests read, never hand-edited. A row here
names a file's generator and its command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `casscf_df.json` | `tests/fock_device.rs`: the water case's recorded CASCI and converged energies, \|g\| and per-pair g | Carried from `cpp-final:test/gtest/data/casscf/casscf_df.json`, written by `cpp-final:tools/emit/casscf_reference.py --only df` (its README there documents the cases, the keys and the drift, 1e-9) |
| `casscf_fock.json`, `casscf_fock_h.npy`, `casscf_fock_{start,converged}_{c,gamma,gamma2}.npy` | `tests/fock_device.rs`: the orbitals and weighted RDMs the Fock is evaluated at | `tools/emit/casscf_fock_reference.py`, which checks its CASCI and converged energies against `casscf_df.json` at 1e-9: `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/casscf_fock_reference.py` |
