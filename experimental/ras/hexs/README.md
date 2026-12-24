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
| [`rdm.py`](rdm.py) | #5777 | The RDMs RASPT2 and the dipoles read, and how far the extended space must reach under a lower limit. `rdm.Space` is `raspt2.rdm.Space` over a `HexsSpace` with a reach `(up, down)`: every intermediate is projected onto `min_holes − down ≤ h ≤ max_holes + up`, `e ≤ max_electrons + up`. `space.rdms(c, f, reach)` and `space.trans_rdms(b, c, reach, f=None, bra=None)` give dm1, dm2, dm3, dm2f, dm3f and dm4f in `docs/caspt2.md`'s layouts; `bra` is b's `Space` where it is not c's, and the reach is counted from c's limits. **The rule**, for a product of k generators, a whole f counted as one and the block-diagonal f′ as none: the upward reach is ⌊k/2⌋. The downward reach is ⌊k/2⌋ too when bra and ket are in one space, and **k − 1 when the bra is in the ground space**, whose missing lower limit bounds nothing from the left. A reach stops at `min_holes` downward and at the most holes and electrons the orbitals take upward. `rdm.least(name, space, ground_bra, block)` returns it. (up, down) before those stops: dm1 (0, 0) both ways; dm2 and dm2f (1, 1) both ways; dm3 and dm3f (1, 1), from a ground bra (1, 2); dm4f (2, 2), from a ground bra (2, 3); with f′, dm2f (0, 0), dm3f (1, 1), dm4f (1, 1), from a ground bra (1, 2). **So at `min_holes = 1` the downward reach is 1 for everything but dm1 (and dm2f with f′), and the two kinds of density do not differ; from `min_holes = 2` they do.** The transition dm1 of a dipole needs (0, 0): it has no intermediate. Its bra is no intermediate either and need not lie in the ket's extended space; code that holds both vectors in one space must hold the ground space for the bra's sake. **Measured** at seeded random vectors and a seeded f, six electrons (`results/rdm/reach.json`: every density at every reach, largest absolute miss): `[1, 4, 0]` at `min_holes, max_holes` (1, 1) and (2, 2), `[2, 3, 1]` at (1, 2) and `max_electrons = 1`, and `[2, 3, 1]` at (3, 3), added because only there does no downward reach stop at 0 holes. At its least reach every density is within 2.7e-15 of the whole-sector product; at every reach not at or above it, in either direction, the miss is at least 5.2e-2, so each pair is the one least, not one of several. At (2, 2) the upward least is 0, one orbital holding no third hole, and no step is below it. **The dimensions** (`results/rdm/dimensions.json`, each spin filling RAS1 and half of RAS2): the extended space at down = `min_holes` *is* the unprojected RAS space at the same upward reach, so HEXS saves the CI vector and nothing in the intermediates: `[2, 4, 8]` at 1 hole and 1 electron, 1760 against 2180 determinants, and 31800 at (1, 1) both ways. DEXS at (1, 1) saves little: `[2, 4, 8]` at 2 and 2, 171508 against 175080. `test_rdm.py`: 49 checks, the counts against a filter of every determinant and `min_holes = 0` against `raspt2.rdm` bit for bit among them. |
| `rasscf.py` | #5778 | *To be filled by #5778*: the HEXS RASSCF, the 1s's pairs and collapse. |
| `cvs.py` | #5779 | *To be filled by #5779*: what the projection costs against the unprojected roots. |
| `dipoles.py` | #5780 | *To be filled by #5780*: same-orbital transition dipoles and the K-edge sticks. |
| `pt2.py` | #5781 | *To be filled by #5781*: RASPT2 over a HEXS reference, the core-refilling functions kept or projected. |
| `multistate.py` | #5782 | *To be filled by #5782*: XMS over the core-excited roots. |
| `outside/`, `outside.py` | #5774, #5783 | *To be filled by #5783*: OpenMolcas's numbers (`outside/`, #5774) and the comparison. |
| the verdict | #5784 | *To be filled by #5784*: the answers, the proposed design text and the goldens. |
