# host_scf — a density-fitted closed-shell SCF on the host

The host SCF milestone's crate (milestone 108): the three-centre integrals
`(μν|P)` between an orbital and an auxiliary basis and their nuclear
derivatives, the fitted Coulomb and exchange matrices, the restricted
Hartree-Fock from the SAD stamps by DIIS, a Fock hook through which another
prototype adds a density-dependent term without touching the SCF, and the
coupled-perturbed solver with the hook's kernel. Plain Rust over the
rebuild's device-free crates (`fb-core`, `fb-basis`, `fb-io`,
`fb-integrals-host`, `fb-stamps`), with faer for the dense linear algebra:
no GPU, no kernel library, no CMake target. Every module is checked
against a committed PySCF reference. It is the base the solvation,
relativistic and grid prototypes are written against.

A cargo package of its own outside the workspace (`fb-host-scf`, lib
`fb_host_scf`), so neither gate builds it. It is developed in the
`gpu-combined` cloud environment (`devtools/gpu-combined.sh`), which
carries cargo and PySCF.

## The interface

Filled by #5664: the public surface in one table, the hook's contract, the
sizes each module reaches and the times.

## Running it

In this directory:

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

The tests read only committed files under `reference/data/`; they need no
Python. The references are regenerated from the worktree root, one at a
time, on two threads:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 uv run --group tools python experimental/host_scf/reference/harness.py
```

and `uv run ruff check` / `uv run ruff format --check` over `reference/`.
A generator writes nothing run-dependent, so a rerun reproduces its files
byte for byte.

**The debug build is optimized** (`Cargo.toml`'s `[profile.dev.package]`
sections, decided at #5657): every dependency at opt-level 3 and this
crate at 1, `debug-assertions` and `overflow-checks` untouched, so every
contract still runs and no bar moves. faer's generics are monomorphized in
this crate, so its eigensolver ran 0.47 s on a cc-pVDZ-JKFIT metric
(n = 186) with the dependencies alone optimized and 6 ms with this crate at
1 as well; this crate at 3 was no faster than at 1. The first build of the
dependencies takes about two minutes; a rebuild of this crate about 8 s.

## The modules

`src/lib.rs` and `Cargo.toml` (with `Cargo.lock`) are fixed for the whole
milestone by its first issue (#5657): every module below is declared, and
every dependency a module may use is already there. A module's issue fills
its own `src/<module>.rs` and its section below, and adds its generator
and test; it touches neither of those files.

| Module | What | Issue |
|--------|------|-------|
| `linalg` | `eigh`, `eigh_generalized(A, S)`, `cholesky`, `solve_lower`, `inverse_sqrt`, `sqrt` and `unpack_lower`: thin faer wrappers on column-major `&[f64]` | #5657 |
| `molecules` | The fixed molecules, the carried cc-pVDZ and cc-pVDZ-JKFIT, and the reference readers | #5657 |
| `three_center` | `(μν\|P)`, spherical, at any l, and its two contractions | #5658 |
| `three_center_gradient` | Its nuclear derivatives, contracted | #5660 |
| `jk` | The fitted J and K of a symmetric density | #5659 |
| `rhf` | The closed-shell DF-RHF | #5661 |
| `hook` | The Fock hook | #5662 |
| `cphf` | The coupled-perturbed solver and the polarizability | #5663 |

### `linalg`

`experimental/relativistic`'s (#5447), with the Cholesky pair added for a
fit's metric: `cholesky` is the lower factor of `A = L Lᵀ`, `solve_lower`
applies `L⁻¹` to an `n × ncols` block in place. faer is called on one
thread; a module's parallelism is its own rayon tasks. Its unit tests hold
`eigh_generalized` on a seeded random pencil at n = 50 to
`‖A C − S C ε‖_F ≤ 1e-12 ‖A‖_F` and `‖Cᵀ S C − 1‖_F ≤ 1e-12`, and
`L Lᵀ = S`, `L⁻¹ L = 1` to 1e-12.

### `three_center`

Filled by #5658.

### `three_center_gradient`

Filled by #5660.

### `jk`

Filled by #5659.

### `rhf`

Filled by #5661.

### `hook`

Filled by #5662.

### `cphf`

Filled by #5663.

## The molecules and the harness

`reference/data/molecules.json` is the one table both sides read: water,
formaldehyde and H2S, closed-shell singlets, at
`experimental/relativistic`'s geometries (experimental equilibria, turned
by one fixed rotation and shifted so no atom lies on an axis or a
coordinate plane), in bohr, in `order`, with the orbital set's name
(`basis`, cc-pVDZ) and the fitting set's (`aux_basis`, cc-pVDZ-JKFIT).
Both are the tree's carried documents, `data/basis/cc-pVDZ.json` and
`data/aux_basis/cc-pVDZ-JKFIT.json`.

| Molecule | Atoms | nao | naux |
|----------|-------|-----|------|
| water | 3 | 24 | 116 |
| formaldehyde | 4 | 38 | 186 |
| h2s | 3 | 28 | 158 |

`tests/harness.rs` is what proves the map from PySCF to the tree, on both
sets: S, T and V of every molecule from `fb-integrals-host` against
PySCF's `int1e_ovlp`, `int1e_kin` and `int1e_nuc`, and the metric `(P|Q)`
from `fb_integrals_host::df_metric::metric` against `int2c2e` over the
fitting set, each through `reference/common.py`, within 1e-12 of each
matrix's largest element. At #5657 the largest error was 1.9e-14 (H2S's
metric); the one-electron matrices' worst was 2.4e-15 (formaldehyde's V).
`harness.py` runs in 1.4 s, the test in under 0.1 s.

## Adding a module's reference and test

1. **The generator** is `reference/<module>.py`. It starts with
   `import common` (the script's directory is on `sys.path` when it is run
   by path; `common` pins BLAS and OpenMP to two threads before numpy
   loads, a caller's `OMP_NUM_THREADS` winning), then for each molecule:

   ```python
   tree = common.mole("water")  # TreeMole: .mol, .order, .norms
   aux = common.aux_mole("water")  # the same atoms over cc-pVDZ-JKFIT
   eri3 = pyscf.df.incore.aux_e2(tree.mol, aux.mol, "int3c2e")
   common.save("<module>/water_eri3", aux.to_tree(tree.to_tree(eri3, (0, 1)), (2,)))
   ```

   `common.mole` builds PySCF's `Mole` from `molecules.json` over the
   tree's cc-pVDZ (never PySCF's builtin, whose contractions differ),
   spherical, in bohr, with the entry's charge and spin; `common.aux_mole`
   the same atoms over the tree's cc-pVDZ-JKFIT, the `auxmol` of
   `int3c2e` and of a `df.DF`. `kwargs` go to
   `gto.M`. `common.tree_mole(name, atoms, shells_of)` is the general
   form, for a set of a module's own (seeded all-s shells at off-atom
   centres, on ghost atoms): its map is found the same way.
   `TreeMole.to_tree(array, axes=...)` carries each AO axis (default: the
   last two) to the tree's order and normalization, `from_tree` back, for
   a tree quantity PySCF must read (a density). `common.save` writes
   column-major float64 under `reference/data/`, `common.write_json` a
   sorted JSON beside it. Keep the data small: pre-commit's large-file
   limit is 3 MB a file, and each module's own subdirectory of
   `reference/data/` holds its files. Print each run's time, for the PR.
2. **The test** is `tests/<module>.rs`. It reads the same molecule with
   `fb_host_scf::molecules::load(name)` (or `molecules::all()`), places it
   with `.basis()` and `.aux()` (primitive normalized, as
   `fb-integrals-host` takes a set), reads the reference with
   `molecules::read_reference("<module>/water_eri3")` (an `NpyArray`, data
   column-major) or `molecules::read_json`, and holds the module's result
   to its issue's bar. `linalg::unpack_lower` turns a host integral's
   packed triangle into the full matrix.
3. **The section**, `### <module>` above: what was built, the bar and the
   largest error seen, and the run times.

## The conventions `common.py` settles

- **AO order**: atom by atom, each atom's shells in the document's order,
  one shell per coefficient column, each shell's `2l + 1` real solid
  harmonics `m = -l..l` (p as x, y, z), which is PySCF's order within a
  shell. PySCF sorts an atom's shells by l; both documents already are, so
  for this milestone's sets the map is the identity, but `common.tree_mole`
  finds it shell by shell rather than assuming it.
- **Normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives. Every
  cc-pVDZ-JKFIT shell is one primitive of coefficient 1, so `d = 1` on the
  fitting axis; cc-pVDZ's published contractions are normalized to within
  5e-7, which the harness's 1e-12 bar resolves.
- **Units**: bohr and hartree.
