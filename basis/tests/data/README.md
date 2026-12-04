# The reference data

Reference data `fb-basis`' tests read, never hand-edited: each file names
the tool that wrote it.

## `frozen_core.json`

PySCF's `pyscf.data.elements.chemcore_atm`, the number of chemical-core
orbitals of each element, which `tests/frozen_core.rs` holds
`Element::core_orbital_count` equal to. Written by
`tools/emit/frozen_core_reference.py`, which imports PySCF.

| Key | Meaning |
|---|---|
| `provenance` | The PySCF version, the table's name there, the command that wrote it |
| `core_orbitals` | The count by atomic number, index 0 (no nucleus) to 118 |

Regenerate with:

```sh
uv run --group tools tools/emit/frozen_core_reference.py
```
