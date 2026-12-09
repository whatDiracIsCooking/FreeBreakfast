# The reference data

Generated reference data `fb-ci`'s tests read, never hand-edited. Each
file is written by a `*_reference.py`, whose docstring is its provenance:
what each array is and the command that writes it; `direct_spin1.json` is
carried byte for byte from the C++ tree, and its `provenance` key names
the C++ tree's generator. A row here names a
file's generator and that command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `cistring.json` | `tests/strings.rs`, `the_order_and_the_lists_equal_pyscfs`: PySCF's `cistring.make_strings` and `gen_linkstr_index` for seven shapes of one spin up to eight orbitals, the vacuum and the full string among them, compared exactly | `tools/emit/fci_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference` |
| `direct_spin1.json` | `tests/sigma_device.rs`, `sigma_and_rdm1_match_pyscfs_roots`, and `tests/rdm_device.rs`, `rdm12_matches_pyscfs_make_rdm12`: four active spaces (water in STO-3G and 6-31G, N₂ in cc-pVDZ, formaldehyde in STO-3G), each its CASCI integrals (E_core, h_eff, `(tu\|vw)`) in PySCF's MO basis, `fci.direct_spin1`'s roots, and state averages with their CI vectors and `make_rdm12`'s densities | carried from `cpp-final:test/gtest/data/ci/direct_spin1.json`, written there by `cpp-final:tools/emit/fci_reference.py` (`uv run --group tools tools/emit/fci_reference.py` at that tag) |
| `trans_rdm.json` | `tests/rdm_device.rs`, `the_transition_rdms_match_pyscfs`: for every ordered pair of the CI vectors `direct_spin1.json` stores (water's two STO-3G singlets, each ground state with itself), PySCF's `trans_rdm1(bra, ket)` as returned and the symmetrized `trans_rdm12` | `tools/emit/fci_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference` |
