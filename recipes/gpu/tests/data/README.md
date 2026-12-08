# The reference data

Generated reference data `fb-recipes`' tests read, never hand-edited. A
row here names a file's generator and the command that writes it, run
from the checkout root.

| Data | Read by | Written by |
|---|---|---|
| `frequencies.json` | `src/harmonic/tests.rs`'s cases: PySCF's DF-RHF/cc-pVDZ Hessians of water at its minimum and of carbon dioxide off every axis, and their `thermo.harmonic_analysis` frequencies at `COMMON_ISOTOPE_MASSES` | a copy of `steps/tests/data/frequencies.json`, which `fb-steps`' `tests/hessian_device.rs` also reads, written by `steps/tests/data/frequencies_reference.py`: `uv run --group tools python steps/tests/data/frequencies_reference.py`, then copied here; the two stay byte-identical (`doc_check/tests/copied_data.rs`) |
