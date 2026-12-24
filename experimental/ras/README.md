# ras — RAS wavefunctions, on the host

The prototypes over restricted-active-space references, built on the host
before the tree builds them. Plain Python over PySCF and numpy: `fb-ci`
links, so no Rust piece of these would build on the cloud. They need no GPU
and no build of this tree, and are on neither gate.

| Prototype | What |
|---|---|
| [`raspt2/`](raspt2/README.md) | RASPT2 (milestone 104): the CASPT2 of `docs/caspt2.md` over a RAS reference, by the determinant-space oracle; complete, with its verdict, goldens and the port's proposed design text. |
| [`hexs/`](hexs/README.md) | HEXS, the core-hole projection of a RAS wavefunction (milestone 114): a lower limit on RAS1's holes, `min_holes`, over the same string-class blocks. The verdict: the extended space reaches one hole below the limit, the RASSCF holds the 1s, and RASPT2 leaves out the functions that refill it, where OpenMolcas keeps them; with the K-edge sticks of water and ammonia, the port's goldens and proposed design text. |

## Running

From the repository root, with the `tools` dependency group:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools python -m raspt2.<script>
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools pytest -rs -s experimental/ras/raspt2/test_<module>.py
```

Each prototype is a package under this directory, so with this directory on
the path one imports another's modules by name (`from raspt2 import
states`), and two may each have a `states.py`. Importing
`caspt2_reference` takes tens of seconds (its `nevpt2_reference` imports
block2), and every script and test pays that once.

## Shared conventions

- **The generators are imported, never copied.** `raspt2/states.py` puts
  `tools/emit/` on the path and imports `caspt2_reference.py`,
  `rasci_reference.py` and `rasscf_reference.py` as modules, so a change
  there may break a prototype, which `experimental/` allows.
- **The spec's names and the block order are `rasscf.json`'s**, the file
  the tree's `[rasscf]` writes (`ras`, `max_holes`, `max_electrons`,
  `active`; [`docs/rasscf.md`](../../docs/rasscf.md)), so a state here is
  what that step hands on.
- **A state is a dict**, `caspt2_reference`'s reference dict plus the spec,
  the block-order CI and the maps between the block order and the whole
  CAS sector, as [`raspt2/README.md`](raspt2/README.md)'s "The keys"
  documents it. States are cached under each prototype's `cache/`
  (gitignored).
