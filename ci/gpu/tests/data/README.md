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
| `ras_direct_spin1.json` | the restricted-space tests of #3468 onward (docs/rasscf.md, "The bars"), and `tests/pytest/test_rasci_reference.py`: five restricted spaces over `direct_spin1.json`'s integrals, named by case (a singlet with all three subspaces, a doublet, a triplet in M_s = 1, an empty RAS1, an empty RAS3), each its spec, each spin's strings and classes as `StringSet::restricted` builds them at one more hole and electron, the blocks of the space and of the extended space, the determinants in block order with their `fci.direct_spin1` elements, and in that full layout, zero outside the space, diag(H), three seeded vectors with their σ = P H c, the lowest roots of the sector's spin (energy, ⟨S²⟩, vector, σ) and a state average's `make_rdm12`; and, over each case with a RAS1 at one hole at least there (`lower_limit`), the dimension and the lowest roots of the dense P H P | `tools/emit/rasci_reference.py`, a masked `fci.direct_spin1` (P H̃ P by `contract_2e`, dense `eigh`, every root's residual under 1e-10; `lower_limit` by `eigh` over `pspace`'s H): `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/rasci_reference.py` |
| `trans_rdm.json` | `tests/rdm_device.rs`, `the_transition_rdms_match_pyscfs`: for every ordered pair of the CI vectors `direct_spin1.json` stores (water's two STO-3G singlets, each ground state with itself), PySCF's `trans_rdm1(bra, ket)` as returned and the symmetrized `trans_rdm12` | `tools/emit/fci_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference` |

`tests/rdm3_device.rs` reads no file here: it holds `fb_ci::rdm::rdm3`'s
dm3, f3ca and f3ac to PySCF's on `fb-mcscf`'s NEVPT2 goldens,
`mcscf/gpu/tests/data/nevpt2/` (the cases that carry them, up to
CAS(8,8); that directory's README has their layout and generator), by
path from this crate's manifest, so a change there selects `fb-mcscf`'s
tests and not these: rerun them by hand after regenerating that data.
