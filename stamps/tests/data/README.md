# The reference data

Golden reference data `tests/sad.rs` and `tests/accd.rs` read, never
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

`tools/atomic_cd`'s uncontracted acCD pivots (its CLI's `--no-contract`,
unscreened, no `--max-l` or `--prune-l`) for C in cc-pVTZ and Fe in cc-pVDZ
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
