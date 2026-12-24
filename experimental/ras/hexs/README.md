# `hexs/`: the core-hole projection of a RAS wavefunction, a host prototype

HEXS keeps the determinants of a RAS space that have a hole in RAS1, the
core-valence separation as OpenMolcas's `HEXS` and `DEXS` build it
(milestone 114). The spec gains one key, `min_holes`, a lower limit on
RAS1's holes: 1 is HEXS, 2 is DEXS, 0 is the plain RAS space. The working
spec, with the open questions and the issue that answers each, is
[`note/hexs.md`](note/hexs.md).

This is plain Python over PySCF and numpy on the CPU, on neither gate. It
imports `tools/emit/`'s generators and [`raspt2/`](../raspt2/README.md)'s
modules and copies nothing out of them. Run everything from the repository
root with the `tools` dependency group:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools python -m hexs.<script>
OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras uv run --frozen --group tools pytest -rs -s experimental/ras/hexs/test_<module>.py
```

## What is here

One row per module of the milestone. Each module's issue fills its own row.

| Module | Issue | What |
|--------|-------|------|
| [`note/hexs.md`](note/hexs.md) | #5775 | The working spec: the definition, the cases, and the open questions with the issue that answers each. |
| [`space.py`](space.py) | #5775 | The space and its CI. `HexsSpace(norb, nelec, ras, max_holes, max_electrons, min_holes=0)` is `rasci_reference.RasSpace` with the blocks under the lower limit taken out, the same string sets and block order, `RasSpace` exactly at 0; it raises on each spec the note refuses. `HexsFCI` is `rasci_reference.RasFCI` over it. `dense(h1, eri, norb, nelec, spec)` is the oracle: H over the whole CAS sector element by element, the kept rows and columns diagonalized. `test_space.py`, 16 checks with no molecule: the four lowest singlets against the oracle's at seeded random integrals over four specs (largest miss 1.8e-14), the dimensions against a determinant count, the refusals. |
| `states.py` | #5776 | *To be filled by #5776*: the cached references, ground partners and core-excited roots at fixed orbitals. |
| `rdm.py` | #5777 | *To be filled by #5777*: the RDMs and the extended space's reach under a lower limit. |
| `rasscf.py` | #5778 | *To be filled by #5778*: the HEXS RASSCF, the 1s's pairs and collapse. |
| `cvs.py` | #5779 | *To be filled by #5779*: what the projection costs against the unprojected roots. |
| `dipoles.py` | #5780 | *To be filled by #5780*: same-orbital transition dipoles and the K-edge sticks. |
| `pt2.py` | #5781 | *To be filled by #5781*: RASPT2 over a HEXS reference, the core-refilling functions kept or projected. |
| `multistate.py` | #5782 | *To be filled by #5782*: XMS over the core-excited roots. |
| `outside/`, `outside.py` | #5774, #5783 | *To be filled by #5783*: OpenMolcas's numbers (`outside/`, #5774) and the comparison. |
| the verdict | #5784 | *To be filled by #5784*: the answers, the proposed design text and the goldens. |
