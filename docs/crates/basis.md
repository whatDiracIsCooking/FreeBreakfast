# The crates: basis

The rows of the molecule, the basis sets, their files and the per-element stamps. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_basis` | The Gaussian basis, the shells, their two AO layouts and the rotation of their axes; its own crate because the integrals and the atomic SCF need it without `fb-io`'s compiled-in sets |
| `fb_basis::molecule` | A geometry as host data and the nuclear repulsion with its derivatives |
| `fb_basis::molecule::atom` | The element and one positioned atom |
| `fb_io` | The file formats and the compiled-in data; its own crate because only the two binaries build those in, every other reader taking them as a test fixture |
| `fb_io::xyz` | The XYZ geometry reader |
| `fb_io::npy` | NumPy's `.npy`, both directions |
| `fb_io::molden` | The Molden writer |
| `fb_io::basis` | The BSE JSON reader and the compiled-in orbital and aux sets by name |
| `fb_io::sad` | The compiled-in SAD stamps |
| `fb_stamps` | Every per-element thing derived from an orbital basis, the SAD guess here; its own crate because only the stamp generators and the binary read it |
| `fb_stamps::accd` | One element's acCD aux shells, selected and contracted |
| `fb_tools_stamps`, the `fbf-sad-stamps` binary and the `fbf-accd` one | The generators of `data/sad/` and of the `*-acCD-6-6` sets; its own crate because nothing depends on a binary |
