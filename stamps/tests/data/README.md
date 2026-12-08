# The reference data

Golden reference data `tests/sad.rs`, `tests/accd.rs` and `src/accd/tests.rs` read, never
hand-edited: each file names the tool that wrote it. `atomic_scf.json` is a
copy of the C++ tree's `cpp-final:test/sad/data/atomic_scf.json`, byte for
byte, and names the source it came from.

## `atomic_scf.json`

PySCF's spherically averaged atomic RHF (`AtomSphAverageRHF`) for H, He, Li,
Be, C, N, O, Ne, Na, Ar and Zn in STO-3G, H, He, C, O and Ne in cc-pVDZ, and C
and O in cc-pVTZ, each with its basis in BSE form. Written by
`tools/emit/sad_reference.py`, which runs PySCF.

| Key | Meaning |
|---|---|
| `provenance` | PySCF and numpy versions, date, host, the command that wrote it |
| `bases` | `{name: {elements: {Z: {electron_shells}}}}` in Basis Set Exchange JSON form: raw coefficients over primitive-normalised Gaussians, so a test reads it with `parse_basis` and `primitive_normalized` as a production run would |
| `atoms` | One per (basis, element): `basis`, `z`, `symbol`, `energy` (hartree, for a reader; no test compares it), and `density_blocks` |
| `density_blocks` | Per l, the spin-summed density over that momentum's shells for one m (the same for every m, zero between different m), over PySCF's **unit-normalised** spherical AOs. A test divides element (i, j) by N_i N_j, N_i the norm of this tree's function i |

Every element is one whose per-l electron counts in PySCF's
`NRSRHF_CONFIGURATION` equal the plain Madelung fill `fb_stamps` uses.
Regenerate with:

```sh
uv run --group tools tools/emit/sad_reference.py
```

## `accd_selection.json`

The retired Python `tools/atomic_cd`'s uncontracted acCD pivots (its CLI's
`--no-contract`, unscreened, no `--max-l` or `--prune-l`; the method kept in
`tools/emit/accd_method.py`) for C in cc-pVTZ and Fe in cc-pVDZ
at `--threshold` 1e-4 and 1e-7, over this tree's `data/basis/` documents
(read by `eri_quartet.basis_from_bse`, not PySCF's library copies). Written
by `tools/emit/accd_reference.py`; `fb_stamps::accd` is tested against it.

| Key | Meaning |
|---|---|
| `provenance` | PySCF and numpy versions, the command that wrote it |
| `cases` | One per (basis, element, threshold): `basis`, `element`, `threshold` and `by_l` |
| `by_l` | Per target l with a candidate: `l`, `candidates` (the distinct candidate exponents, for a reader) and `pivots`, the kept exponents tightest first as Python `repr` strings |

Regenerate, from the repo root, with:

```sh
uv run --group tools python -m tools.emit.accd_reference
```

## `accd_contraction.json`

The retired Python `tools/atomic_cd`'s SVD-contracted acCD shells
(`tools/emit/accd_method.py`) for C, Fe and Zn in cc-pVTZ,
aug-cc-pVTZ and def2-TZVP at the `*-acCD-6-6` settings (`--threshold` 1e-6,
`--contract-threshold` 1e-6, `--max-l` 6, unscreened), over this tree's
`data/basis/` documents, with one change to its contraction: each l's metric is
scaled to unit diagonal before its `eigh`. Unscaled, near-duplicate pivots
leave the committed sets' coefficients good to about 1e-3 in the Coulomb
norm, too coarse to test against. Written by
`tools/emit/accd_contraction_reference.py`, which pins BLAS to one thread
and so writes the same bytes on a rerun at any `OMP_NUM_THREADS`; `fb_stamps::accd`'s contraction is tested against it.

| Key | Meaning |
|---|---|
| `provenance` | PySCF and numpy versions, the command that wrote it |
| `threshold`, `contraction_threshold`, `max_l` | the settings every case ran at |
| `cases` | One per (basis, element): `basis`, `element` and `by_l` |
| `by_l` | Per kept l: `l`, `exponents` (the pivots, tightest first) and `coefficients`, one list per contracted function over normalized primitives, largest singular value first, each signed so its largest-magnitude entry is positive; all as Python `repr` strings |

Regenerate, from the repo root, with:

```sh
uv run --group tools python -m tools.emit.accd_contraction_reference
```

## `one_center_integrals.json`

PySCF's `int2e`, `int3c2e` (`df.incore.aux_e2`) and `int2c2e` for C in
cc-pVTZ and Fe in cc-pVDZ (each element's shells read from this tree's
`data/basis/` documents, one shell per coefficient column, in order) with an
even-tempered aux set, exponents 0.25, 1 and 4 at every l from 0 to 10, all on
one center, over PySCF's unit-normalised spherical functions. Written by
`tools/emit/one_center_reference.py`; `fb_stamps`' `one_center` is tested
against it.

The tensors are **sampled**, not written whole (Fe's `int3c2e` alone is
43² × 363 doubles, the file would be tens of MB): one record per canonical
shell block, which keeps every block's norm, so every element enters the
comparison through it.

| Key | Meaning |
|---|---|
| `provenance` | PySCF and numpy versions, the command that wrote it |
| `aux` | `max_l` and `exponents` of the aux set, one single-primitive shell per (l, exponent), l-major |
| `cases` | One per (basis, element): `basis`, `z`, `shells` (each `[l, exponents]`, for the test to check its own shells against) and the three kinds |
| `four_center` | `[a, b, c, d, norm, at, value]` per shell quartet with `a >= b`, `c >= d`, pair `ab >= cd`: the block's Frobenius norm, and its element of largest magnitude, `at` its place in the block with the first index fastest |
| `three_center` | `[a, b, P, norm, at, value]` per `a >= b` and aux shell `P` |
| `two_center` | `[P, Q, norm, at, value]` per `P >= Q` |

PySCF's `int2c2e` is itself off the closed form past h (2e-12 at l = 6,
3e-10 at l = 10), so the test compares the two-center records through h and
holds every l to the closed form instead. Regenerate, from the repo root,
with:

```sh
OMP_NUM_THREADS=32 uv run --group tools python -m tools.emit.one_center_reference
```
