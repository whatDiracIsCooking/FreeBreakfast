# `data/sad/`

The SAD initial guess's atomic densities, computed ahead of time. Like
`data/basis/`, this is **build input, not installed data**: `fb_io::sad`
(`io/src/sad/`) compiles every file into the binary, and the Guess step takes an element's
density from there instead of running its atomic SCF.

## Layout

```
<basis>/<Z>.npy     e.g. cc-pVDZ/026.npy
```

- `<basis>` is the set's canonical name, the BSE `name` field of its
  `data/basis/*.json` document. That is what `BasisSet::name()` holds, and the
  lookup compares it exactly. A directory naming no `data/basis` document fails
  the configure.
- `<Z>` is the atomic number, three digits, so a listing sorts by element.
- Each file is one atom's converged spherically averaged density over its own
  spherical AOs: n x n float64 in Fortran order, n the atom's spherical AO
  count. It is what `sad_density` computes for that atom alone. Load one with
  a plain `np.load`.

Every element of every `data/basis` set is here, but one row: 379 files,
about 3.8 MB. The exception is aug-cc-pVTZ's Sc–Zn, at 119 Cartesian AOs
each, past the 96 the atomic SCF holds its n⁴ tensor for (`fb-stamps`, `stamps`).
The generator skips them because the runtime refuses them the same way, so a
molecule with one of them fails its Guess step in aug-cc-pVTZ, stamp or no
stamp.

## Why

The atomic SCF holds its whole n⁴ two-electron tensor and has no screening.
Until #2138 it took minutes for a 3d element in cc-pVDZ or cc-pVTZ, nearly all
of it the two-electron integrals (Fe: 152 s and 423 s on one GH200 core); since
it computes each primitive pair once over the spherical functions, Fe takes
0.46 s and 0.88 s. On the commit that added this directory, FeO in cc-pVDZ
took 2 min 17 s end to end with the SCF, and 0.43 s with the stamp. The
densities depend only on the element and its shells, so they are computed
once here, not on every run.

## When it is used, and when it is not

Only for a basis that `resolve_basis` took from the binary by name. A basis
read from a path computes every element, even when its document calls itself
`cc-pVDZ`, because only the compiled-in set is known to have the shells the
stamps were computed over (`fb-basis`'s `BasisSet::name`). An element with
no file here is computed too.

## Regenerating

After a change to a `data/basis/` set, regenerate that set; after a change to
the atomic SCF in `fb-stamps` (`stamps`), regenerate them all. The generator is
`tools/stamps` (`fb-tools-stamps`, the `free-breakfast-sad-stamps` binary). It
resolves each set through the sets `fb_io::basis` compiles in, and `fb_io::sad`
picks the new files up at the next `cargo build` with no other step:

```sh
cargo run --release --manifest-path Cargo.toml --bin free-breakfast-sad-stamps -- data cc-pVDZ
cargo run --release --manifest-path Cargo.toml --bin free-breakfast-sad-stamps -- data --all
```

Its STO-3G output is compared with `STO-3G/` here, element by element at
1e-9, by its own test (`tools/stamps/tests/stamps.rs`). The C++ tree's
generator (`cpp-final:tools/sad/main.cpp`) wrote the stamps before #2137;
since then the Rust atomic SCF builds its Fock matrix in its own order, and
since #2138 its two-electron integrals another way (`fb-stamps`'
`one_center`), so the stamps agree with the C++ tree's to roundoff, not to
the bit: #2138's regeneration moved no element of any stamp by more than
2.7e-10.

Its `--all` takes each `data/basis` document by its BSE `name`,
not its file name, since a file name is not always a spelling `resolve_basis`
folds to (`6-31gstar.json` is `6-31G*`). It runs one SCF per element
on as many threads as the process may use; `taskset` bounds them.

A set is named as `resolve_basis` takes it, so `cc-pvdz` is `cc-pVDZ`. Naming
none is a usage error rather than a quiet `--all`: the full run is the
expensive one, and it is rarely what a change needs.

The generator resolves each set **through the binary**, so build first: a set
the binary does not carry yet is refused with "not compiled into this binary".
It removes each regenerated set's directory before writing, so an element that
is gone leaves nothing behind, and leaves the other sets' directories alone.
`--all` removes every subdirectory here, so a set that is gone leaves nothing
behind either. On a 64-core GH200, `--all` takes 2 s
of wall time (#2138; the slowest element, a 3d one in cc-pVTZ, about 1 s).

The files are binary, so `git diff` shows only that they changed. The review
is `fb-stamps`' `baked_matches_computed_for_hco` (`stamps/tests/baked_stamps.rs`):
it recomputes H, C and O of every set, and `baked_matches_computed_through_argon` every element through
argon. Both, and `fb-tools-stamps`' check of the generator's STO-3G output,
hold each element to 1e-9, the atomic SCF's own stopping tolerance, on
every architecture, not to the bit: the stamps may be generated on x86-64
or aarch64, and libm's `exp` and `sqrt` need not round the same on the two.
Stamps baked on x86-64 and recomputed on aarch64 (a GH200) agree to 1.7e-12
for every element through argon of every set. A stale stamp moves far more
than that.
