# relativistic — spin-free X2C and spin-orbit coupling, on the host

The relativistic milestone's prototypes (milestone 103): the spin-free
exact two-component (X2C) one-electron Hamiltonian, its diagonal local
unitary (DLU) approximation and their nuclear gradients, and the
spin-orbit couplings (one- and two-electron, atomic mean-field, and under
the X2C picture change). Plain Rust over the rebuild's device-free crates
(`fb-core`, `fb-basis`, `fb-io`, `fb-integrals-host`, `fb-stamps`), with
faer for the dense eigenproblems: no GPU, no kernel library, no CMake
target. Every module is checked against a committed PySCF reference.

A cargo package of its own outside the workspace (`fb-relativistic`), so
neither gate builds it. It is developed in the `gpu-combined` cloud
environment (`devtools/gpu-combined.sh`), which carries cargo and PySCF.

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
uv sync --frozen --group tools
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/molecules.py
```

and `uv run ruff check` / `uv run ruff format --check` over `reference/`.
A generator writes nothing run-dependent, so a rerun reproduces its files
byte for byte.

## The modules

`src/lib.rs` and `Cargo.toml` (with `Cargo.lock`) are fixed for the whole
milestone by its first issue (#5447): every module below is declared, and
every dependency a module may use is already there. A module's issue fills
its own `src/<module>.rs`, writes its `notes/<module>.md`, and adds its
generator and test; it touches neither of those files.

| Module | What | Notes |
|--------|------|-------|
| `linalg` | `eigh`, `eigh_generalized(A, S)`, `inverse_sqrt`, `sqrt` and `unpack_lower`: thin faer wrappers on column-major `&[f64]` | below |
| `molecules` | The fixed molecules, the carried cc-pVDZ contracted and uncontracted, and the reference readers | below |
| `pvp` | The scalar pVp integrals `<∇μ\|V\|∇ν>` | [notes/pvp.md](notes/pvp.md) |
| `pvp_gradient` | pVp's nuclear derivative | [notes/pvp_gradient.md](notes/pvp_gradient.md) |
| `atomic` | The atomic X2C blocks | [notes/atomic.md](notes/atomic.md) |
| `x2c` | Spin-free one-electron X2C | [notes/x2c.md](notes/x2c.md) |
| `x2c_gradient` | Its nuclear gradient | [notes/x2c_gradient.md](notes/x2c_gradient.md) |
| `dlu` | The diagonal local unitary approximation | [notes/dlu.md](notes/dlu.md) |
| `dlu_gradient` | Its nuclear gradient | [notes/dlu_gradient.md](notes/dlu_gradient.md) |
| `spin_rdm` | The spin densities the couplings contract with | [notes/spin_rdm.md](notes/spin_rdm.md) |
| `soc` | One-electron spin-orbit coupling | [notes/soc.md](notes/soc.md) |
| `so2e` | The two-electron spin-orbit terms | [notes/so2e.md](notes/so2e.md) |
| `amfi` | Atomic mean-field spin-orbit integrals | [notes/amfi.md](notes/amfi.md) |
| `x2c_soc` | Spin-orbit coupling under the X2C picture change | [notes/x2c_soc.md](notes/x2c_soc.md) |

A notes link is dangling until its module's issue lands.

## The molecules and the harness

`reference/data/molecules.json` is the one table both sides read: water,
H2S, HBr, formaldehyde and thioformaldehyde at experimental equilibria,
turned by one fixed rotation and shifted so no atom lies on an axis or a
coordinate plane, and the atoms O and S (triplets) and Br (a doublet) at
the origin. Bohr, with each entry's charge and multiplicity, in `order`.
Each is run in cc-pVDZ as `data/basis/cc-pVDZ.json` carries it
(`contracted`) and in the same set uncontracted (`uncontracted`: every
distinct exponent of each l its own one-primitive shell of coefficient 1,
l ascending, tightest first). `reference/data/constants.json` is PySCF's
speed of light, `LIGHT_SPEED`, which every test reads.

`tests/harness.rs` is what proves the map from PySCF to the tree: S, T and
V of every molecule from `fb-integrals-host` against PySCF's `int1e_ovlp`,
`int1e_kin` and `int1e_nuc` through `reference/common.py`, contracted and
uncontracted, within 1e-10 of each matrix's largest element. At #5447 the
largest error was 2.4e-15 (formaldehyde's contracted V); the uncontracted
sets' worst was below that.

`linalg`'s unit tests hold `eigh_generalized` on a seeded random symmetric
A and positive-definite S at n = 50 to `‖A C − S C ε‖_F ≤ 1e-12 ‖A‖_F` and
`‖Cᵀ S C − 1‖_F ≤ 1e-12` (2.8e-15 and 1.5e-14 at #5447).

## Adding a module's reference and test

1. **The generator** is `reference/<module>.py`. It starts with
   `import common` (the script's directory is on `sys.path` when it is run
   by path; `common` pins BLAS and OpenMP to two threads before numpy
   loads, a caller's `OMP_NUM_THREADS` winning), then for each molecule it
   needs:

   ```python
   tree = common.mole("hbr", "uncontracted")  # TreeMole: .mol, .order, .norms
   h = some_pyscf_quantity(tree.mol)  # PySCF's AO order and norms
   common.save("<module>/hbr_uncontracted_h", tree.to_tree(h))
   ```

   `common.mole` builds PySCF's `Mole` from `molecules.json` over the
   tree's basis file (never PySCF's builtin cc-pVDZ, whose contractions
   differ), spherical, in bohr, with the entry's charge and spin;
   `kwargs` go to `gto.M`. `TreeMole.to_tree(array, axes=...)` carries
   each AO axis (default: the last two) to the tree's order and
   normalization, `from_tree` back, for a tree quantity PySCF must read.
   `common.save` writes column-major float64 under `reference/data/`,
   `common.write_json` a sorted JSON beside it; `common.light_speed()` is
   the c to use. Keep the data small: pre-commit's large-file limit is
   3 MB a file, and each module's own subdirectory of `reference/data/`
   holds its files. Print each run's time, for the PR.
2. **The test** is `tests/<module>.rs` (or unit tests in the module). It
   reads the same molecule with `fb_relativistic::molecules::load(name)`,
   places it with `.basis(Contraction::Uncontracted)` (primitive
   normalized, as `fb-integrals-host` takes it), reads the reference with
   `molecules::read_reference("<module>/hbr_uncontracted_h")` (an
   `NpyArray`, data column-major) and `molecules::light_speed()` for c,
   and holds the module's result to its issue's bar. `linalg::unpack_lower`
   turns a host integral's packed triangle into the full matrix.
3. **The notes**, `notes/<module>.md`, the module's account: what was
   built, the bar and the largest error seen, and the run times.

## The conventions `common.py` settles

- **AO order**: atom by atom, each atom's shells in the document's order,
  one shell per coefficient column, each shell's `2l + 1` real solid
  harmonics `m = -l..l` (p as x, y, z), which is PySCF's order within a
  shell. PySCF sorts an atom's shells by l; cc-pVDZ's document already is,
  so for this milestone's sets the map is the identity, but `common.mole`
  finds it shell by shell rather than assuming it.
- **Normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives; an uncontracted
  shell has `d = 1`. cc-pVDZ's published contractions are normalized to
  within 5e-7, which the harness's 1e-10 bar still resolves.
- **Units**: bohr and hartree; c is PySCF's `LIGHT_SPEED`, 137.03599967994.
