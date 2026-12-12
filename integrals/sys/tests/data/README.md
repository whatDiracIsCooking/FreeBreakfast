# The fully spherical three-center reference data

## The fully spherical class

One class, (p d | d), of the fully spherical packed (μν|P) of water
(`examples/water.xyz`) in cc-pVDZ against cc-pVDZ-JKFIT, with the
inputs it was computed from, for `tests/device/three_center_spherical.rs`: the
output of the prototype `experimental/rust/df_batched/single_gpu_spherical`'s own
`ssperi3` library (`fbx_ssperi3_packed_class`), the same kernel text as
`fb_three_center_spherical_class` launches, on the same input bits.

| File | What |
|---|---|
| `spherical_records.npy` | The class's 10 bra records, 11 fields of 10, field-major (ζ, P, P − A, P − B, `s = c_a c_b (π/ζ)^{3/2}`), every (p, d) shell pair's primitive pairs in turn |
| `spherical_aux.npy` | The aux basis's 42 records, 5 fields of 42 (centre, α, `c (π/α)^{3/2}`) |
| `spherical_cells.npy` | The 36 cells, 6 fields of 36 (bra record range, aux record range, destination, diagonal flag), each an integer held as a float64: the 4 pairs against the 9 d aux shells, each pair's 15 spherical columns side by side |
| `spherical_eri3.npy` | The batch, shape (116, 60), Fortran order (aux fastest), zero outside the d aux functions' rows |

Written on the RTX 3080 (CUDA) by the experiment's `ssperi3-class-golden`
binary (`src/class_golden.rs` there, which documents each input). The
prototype is removed, and the crates it builds against went before it, so
the recipe runs in a checkout of `99e2d21b`, the commit that wrote these
files: from its root, after building its rust/ CMake project (`cmake
--preset cuda && cmake --build --preset cuda`, from rust/), then copying
the four files into this directory of the current tree:

```bash
E=experimental/rust/df_batched/single_gpu_spherical
cmake -S $E/kernels -B $E/kernels/build -G Ninja && cmake --build $E/kernels/build
cargo run --release --manifest-path $E/Cargo.toml --bin ssperi3-class-golden -- out
for f in records aux cells eri3; do
  cp out/$f.npy integrals/sys/tests/data/spherical_$f.npy
done
```

A change to either basis file, to the record formula or to the class
leaves the test comparing old inputs with old outputs, still valid; a
change to the kernels (a `deps/FelizJueves` bump) wants it written again.

## The conventional ERI

PySCF's spherical four-index ERI, `int2e_sph`, and its combination
`G = A − ½ X`, `X[(mn), (ls)] = ½ ((ml|ns) + (ms|nl))`, as rows of the
packed lower triangle, for `tests/device/conventional.rs`, which holds
`conventional_eri_class`'s row batches and `conventional_eri_pass`'s `G`
to them at 1e-10 of the largest element. Row `r` of the triangle is its `r + 1` elements
`A[r, 0..=r]`, `A[pidx(m, n), pidx(l, s)] = (mn|ls)`,
`pidx(m, n) = m (m + 1) / 2 + n` for `m >= n`, rows one after another
(the host's packed rows, `docs/conventional_eri.md`, "The layout").

| File | What |
|---|---|
| `h2o_cc-pvdz_eri.npy` | Water (`tests/data/h2o.xyz` at the repository root) in cc-pVDZ, 24 AOs, through d: the whole triangle, rows `[0, 300)`, 45,150 elements |
| `hf.xyz` | Hydrogen fluoride, hydrogen first and the bond off every axis, in Angstrom: fluorine's f shell is the last shell in def2-TZVP, so its row block holds every task with that f in it |
| `hf_def2-tzvp_eri.npy` | `hf.xyz` in def2-TZVP, 37 AOs, through f: the f shell's row block, AOs `[30, 37)`, rows `[465, 703)`, 139,111 elements |
| `cc-pvqz_h_o.json` | cc-pVQZ for H and O from the Basis Set Exchange (`tools/basis/bse_download.py cc-pVQZ --elements H,O`), read from its path: the tree carries no cc-pVQZ, and this is the smallest document with a g shell |
| `h2o_cc-pvqz_g_rows.npy` | `G` of water in `cc-pvqz_h_o.json`, 115 AOs, through g: oxygen's g shell's row block, AOs `[46, 55)`, rows `[1081, 1540)`, every fifth of its 601,749 elements from the first, 120,350 of them. The whole block is 4.8 MB, the whole triangle 178 MB; the sample keeps the file under the largest golden of the tree and still holds an element of every momentum combination the block has (1,668 of its 1,800 shell blocks; the 132 it misses are single elements of s shells) |
| `conventional_reference.py` | The script that wrote them |

The script pins what `integrals/host/tests/data/README.md` says the host
integrals' references pin, by the same means: the basis is the BSE JSON of
`data/basis/` the binary compiles in, the coordinates are converted to bohr
with CODATA 2018's radius, and each of the four indices is scaled by its
published contraction's norm, since the basis never renormalizes a
contraction (up to 0.76 off 1 in def2-TZVP). From the checkout root, with
PySCF in the `tools` dependency group:

```bash
export OMP_NUM_THREADS=16
D=integrals/sys/tests/data
uv run --group tools python $D/conventional_reference.py \
    tests/data/h2o.xyz cc-pvdz 0 24 $D/h2o_cc-pvdz_eri.npy
uv run --group tools python $D/conventional_reference.py \
    $D/hf.xyz def2-tzvp 30 37 $D/hf_def2-tzvp_eri.npy
uv run --group tools python $D/conventional_reference.py \
    tests/data/h2o.xyz $D/cc-pvqz_h_o.json 46 55 $D/h2o_cc-pvqz_g_rows.npy \
    --tensor g --stride 5
```

Written 2026-12-03 with PySCF from `uv.lock`. A change to a basis file
wants them written again; a `deps/FelizJueves` bump does not, since they
are the integrals, not a kernel's output.
