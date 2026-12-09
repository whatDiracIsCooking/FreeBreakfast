# The reference data

Generated reference data `fb-ci`'s tests read, never hand-edited. Each
file is written by a `*_reference.py`, whose docstring is its provenance:
what each array is and the command that writes it. A row here names a
file's generator and that command, run from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `cistring.json` | `tests/strings.rs`, `the_order_and_the_lists_equal_pyscfs`: PySCF's `cistring.make_strings` and `gen_linkstr_index` for seven shapes of one spin up to eight orbitals, the vacuum and the full string among them, compared exactly | `tools/emit/fci_reference.py`: `OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference` |
