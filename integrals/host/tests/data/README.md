# The host integrals' reference data

PySCF's references for `fb-integrals-host`'s integration tests, so the tests
need no PySCF: one directory per integral module, each holding the
references its test compares against and the `reference.py` that wrote
them. A file named in a section below lies in that section's directory.

## The overlap's reference data (`s_overlap/`)

PySCF's spherical AO overlap S for the three fixtures `tests/host/overlap.rs`
compares against, so the tests need no PySCF. Copied from
`cpp-final:experimental/rust/s_overlap/data` (byte for byte, but for `reference.py`'s
paths).

| File | What |
|---|---|
| `tests/data/h2o.xyz`, `tests/data/co.xyz` | The molecules, shared by the workspace's tests, in Angstrom: water, and CO with the bond off every axis |
| `h2o_sto-3g.npy`, `h2o_cc-pvdz.npy`, `co_cc-pvtz.npy` | S, float64, `nao` × `nao` (7, 24, 60), in the spherical AO order the basis's layout follows |
| `reference.py` | The script that wrote them |

### What the reference pins, and why

The comparison is meant to measure the integrals and nothing else, so
`reference.py` matches three conventions to what the basis crates read:

- **The same basis digits.** It loads the BSE JSON of `data/basis/` that
  `fb_io::basis::resolve_basis` compiles in, found by the same folded name,
  and converts it with `tools/atomic_cd/eri_quartet.py`'s `basis_from_bse`.
  PySCF's own copy of a named set can differ.
- **The same coordinates.** It converts Angstrom to bohr itself with CODATA
  2018's Bohr radius, `fb_core::constants::BOHR_PER_ANGSTROM`'s, and passes
  bohr. PySCF's own conversion uses CODATA 2010's, about 2e-10 apart, enough
  to move S past the bar.
- **The same contraction normalization.** The basis normalizes each
  primitive (`BasisStamp::primitive_normalized`) but never renormalizes a
  contraction, so an AO's norm is that of the published coefficients.
  PySCF rescales every contraction to exactly 1. So S = D S_pyscf D, with
  D_ii the published contraction's norm, which the script computes from
  PySCF's own primitives (`gto_norm`, `gaussian_int`) and applies before
  writing.

diag(S) is therefore not 1: it is off by 7e-11 in STO-3G and by up to
1.3e-6 in cc-pVDZ and cc-pVTZ.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group; inside the
devcontainer, set `UV_PROJECT_ENVIRONMENT` to a scratch path first, so the
group does not install into the image's `/opt/venv`):

```bash
uv run --group tools python \
    integrals/host/tests/data/s_overlap/reference.py \
    mol.xyz cc-pvdz mol_cc-pvdz.npy
```

## The kinetic energy's reference data (`t_kinetic/`)

PySCF's spherical AO kinetic-energy matrix T for the three fixtures
`tests/host/kinetic.rs` compares against, so the tests need no PySCF.

| File | What |
|---|---|
| `tests/data/h2o.xyz`, `tests/data/co.xyz` | The molecules, shared by the workspace's tests, in Angstrom: water, and CO with the bond off every axis |
| `h2o_sto-3g.npy`, `h2o_cc-pvdz.npy`, `co_cc-pvtz.npy` | T, float64, `nao` × `nao` (7, 24, 60), in the spherical AO order the basis's layout follows |
| `reference.py` | The script that wrote them: the overlap's, with `int1e_kin` for `int1e_ovlp` |

### What the reference pins, and why

The same three conventions the overlap's reference pins, for the same
reason (its section above has each in full), so the comparison measures the
integrals and nothing else:

- **The same basis digits**: the BSE JSON of `data/basis/` that
  `fb_io::basis::resolve_basis` compiles in, converted with
  `tools/atomic_cd/eri_quartet.py`'s `basis_from_bse`.
- **The same coordinates**: Angstrom converted to bohr with CODATA 2018's
  Bohr radius, `fb_core::constants::BOHR_PER_ANGSTROM`'s, and passed in bohr.
- **The same contraction normalization**: T = D T_pyscf D, D_ii the
  published contraction's norm, since the basis normalizes each primitive
  but never a contraction.

The script, run on the overlap's fixture, writes the overlap's committed
`co_cc-pvtz.npy` byte for byte.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group; inside the
devcontainer, set `UV_PROJECT_ENVIRONMENT` to a scratch path first, so the
group does not install into the image's `/opt/venv`):

```bash
uv run --group tools python \
    integrals/host/tests/data/t_kinetic/reference.py \
    mol.xyz cc-pvdz mol_cc-pvdz.npy
```

## The nuclear attraction's reference data (`v_potential_en/`)

PySCF's spherical AO nuclear-attraction matrix V (`int1e_nuc`, point
nuclei) for the three fixtures `tests/host/potential_en.rs` compares against, so
the tests need no PySCF.

| File | What |
|---|---|
| `tests/data/h2o.xyz`, `tests/data/co.xyz` | The molecules, shared by the workspace's tests, in Angstrom: water, and CO with the bond off every axis |
| `h2o_sto-3g.npy`, `h2o_cc-pvdz.npy`, `co_cc-pvtz.npy` | V, float64, `nao` × `nao` (7, 24, 60), in the spherical AO order the basis's layout follows |
| `reference.py` | The script that wrote them: the overlap's, with `int1e_nuc` for `int1e_ovlp` |

### What the reference pins, and why

The same three conventions the overlap's reference pins, for the same
reason (its section above has each in full), so the comparison measures the
integrals and nothing else:

- **The same basis digits**: the BSE JSON of `data/basis/` that
  `fb_io::basis::resolve_basis` compiles in, converted with
  `tools/atomic_cd/eri_quartet.py`'s `basis_from_bse`.
- **The same coordinates**: Angstrom converted to bohr with CODATA 2018's
  Bohr radius, `fb_core::constants::BOHR_PER_ANGSTROM`'s, and passed in bohr.
  The nuclei sit at the atoms, so they move with it.
- **The same contraction normalization**: V = D V_pyscf D, D_ii the
  published contraction's norm, since the basis normalizes each primitive
  but never a contraction.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group; inside the
devcontainer, set `UV_PROJECT_ENVIRONMENT` to a scratch path first, so the
group does not install into the image's `/opt/venv`):

```bash
uv run --group tools python \
    integrals/host/tests/data/v_potential_en/reference.py \
    mol.xyz cc-pvdz mol_cc-pvdz.npy
```

## The metric's reference data (`df_metric/`)

PySCF's spherical Coulomb metric (P|Q), `int2c2e`, for the two fixtures
`tests/host/metric.rs` compares against, so the tests need no PySCF.

| File | What |
|---|---|
| `tests/data/h2o.xyz` | Water, in Angstrom, the geometry the workspace's tests share |
| `tests/data/feh2o.xyz` | Iron beside that water, the Fe–O bond off every axis: def2-universal-JKFIT reaches h and i only from Sc on, so water alone would stop at g |
| `h2o_cc-pvdz-jkfit.npy` | M of water in cc-pVDZ-JKFIT, 116 × 116, aux through f, every shell one primitive of coefficient 1 |
| `feh2o_def2-universal-jkfit.npy` | M of iron and water in def2-universal-JKFIT, 377 × 377, aux through i (Fe's 3h 1i), contracted shells on every atom |
| `reference.py` | The script that wrote them |

Both are float64, in the spherical order the basis's layout follows. Each
was written by PySCF 2.14.0 (`uv.lock`), which reported the smallest
eigenvalues 6.7e-5 and 1.1e-6, both above the 1e-8 the script asserts.

### What the reference pins, and why

The conventions the one-electron references pin, for the same reason
(the overlap's section above has each in
full), so the comparison measures the integrals and nothing else:

- **The same basis digits**: the BSE JSON of `data/aux_basis/` that
  `fb_io::basis::resolve_aux_basis` compiles in, converted with
  `tools/atomic_cd/eri_quartet.py`'s `basis_from_bse`.
- **The same coordinates**: Angstrom converted to bohr with CODATA 2018's
  Bohr radius, and passed in bohr.
- **The same contraction normalization**: M = D M_pyscf D, D_ii the
  published contraction's norm, since the basis normalizes each primitive
  but never a contraction. D is 1 on every cc-pVDZ-JKFIT function of water;
  on the def2-universal-JKFIT fixture it is up to 0.80 from 1, so that case
  is the one that checks the convention.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group; inside the
devcontainer, set `UV_PROJECT_ENVIRONMENT` to a scratch path first, so the
group does not install into the image's `/opt/venv`):

```bash
D=integrals/host/tests/data/df_metric
OMP_NUM_THREADS=8 uv run --group tools python $D/reference.py \
    tests/data/h2o.xyz cc-pvdz-jkfit $D/h2o_cc-pvdz-jkfit.npy
OMP_NUM_THREADS=8 uv run --group tools python $D/reference.py \
    tests/data/feh2o.xyz def2-universal-jkfit $D/feh2o_def2-universal-jkfit.npy
```

## The moments' reference data (`r_moment/`)

PySCF's spherical moment integrals at orders 1 to 3 about a non-zero origin,
`int1e_r`, `int1e_rr` and `int1e_rrr` under `set_common_orig`, and the
dipole's nuclear derivative about the same origin contracted with the matrix
`1 / (m + n + 1)`, from `int1e_irp`, for the three fixtures
`tests/host/r_moment.rs` (the moments) and `tests/host/r_moment_gradient.rs` (the
derivative, at order 1) compare against, so the tests need no PySCF.

| File | What |
|---|---|
| `tests/data/h2o.xyz`, `tests/data/co.xyz`, `tests/data/znh2.xyz` | The molecules: the overlap's two, and ZnH2, whose zinc carries cc-pVTZ's g shell |
| `<stem>_order1.npy`, `<stem>_order2.npy`, `<stem>_order3.npy` for `h2o_cc-pvdz`, `co_cc-pvtz`, `znh2_cc-pvtz` | `M^e = <m\| (r − O)^e \|n>` about O = (0.7, −0.4, 0.25) bohr for each power e of the order in `r_moment::components`' order, float64, each matrix's lower triangle packed row by row, `n (n + 1) / 2 × n_c` in Fortran order, the crate's `moment_via_cartesian` layout |
| `h2o_cc-pvdz_dipole_gradient.npy`, `co_cc-pvtz_dipole_gradient.npy`, `znh2_cc-pvtz_dipole_gradient.npy` | `Σ M ∂μ_c/∂R_Ak` about the same O, `3 × 3 n_atom` in Fortran order, element `(c, 3 A + k)` at `c + 3 (3 A + k)`, the crate's layout |
| `reference.py` | The script that wrote them, which checks the derivative against a central difference of `int1e_r` (h = 1e-4 bohr, within 1e-8 of its largest element) and its sum over the atoms before it writes |

The basis digits, the coordinates and the contraction normalization are the
overlap's (its section above; the script loads `s_overlap/reference.py`'s
helpers): `M^e = D M^e_pyscf D`, and the derivative is PySCF's at D M D.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group):

```bash
D=integrals/host/tests/data/r_moment
OMP_NUM_THREADS=4 uv run --group tools python $D/reference.py tests/data/h2o.xyz cc-pvdz h2o_cc-pvdz
OMP_NUM_THREADS=4 uv run --group tools python $D/reference.py tests/data/co.xyz cc-pvtz co_cc-pvtz
OMP_NUM_THREADS=4 uv run --group tools python $D/reference.py tests/data/znh2.xyz cc-pvtz znh2_cc-pvtz
```

## The overlap's half derivative (`s_overlap_half_gradient/`)

PySCF's `G[a][A, k] = Σ_{m on A} Σ_n a_mn ⟨∂m/∂A_k | n⟩`, libcint's
`−int1e_ipovlp` contracted over the bra's AOs as PySCF's `_nac_csf` does,
for `tests/host/overlap_half_gradient.rs`, so the test needs no PySCF.

| File | What |
|---|---|
| `h2co.xyz` | Formaldehyde in Angstrom, its atoms off every axis and plane, this test's own |
| `h2co_cc-pvdz_a.npy` | The non-symmetric `a`, float64, 38 × 38, uniform in [-1, 1) from NumPy's `default_rng(3082)` |
| `h2co_cc-pvdz_g.npy` | `G[a]`, float64, a vector of `3 n_atom` at `3 A + k` |
| `reference.py` | The script that wrote them, which checks `G[a] + G[aᵀ]` against a central difference of `int1e_ovlp` (h = 1e-4 bohr, within 1e-8 of its largest element) before it writes |

The basis digits, the coordinates and the contraction normalization are the
overlap's (its section above; the script loads `s_overlap/reference.py`'s
helpers): the contraction is PySCF's at `D a D`.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group):

```bash
D=integrals/host/tests/data/s_overlap_half_gradient
OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py \
    $D/h2co.xyz cc-pvdz h2co_cc-pvdz
```

## The overlap between two bases (`overlap_mixed/`)

libcint's Cartesian `gto.intor_cross('int1e_ovlp')` between two bases of
water, for `tests/host/overlap_mixed.rs`, so the test needs no PySCF.
Byte for byte `cpp-final:test/gtest/data/overlap_mixed/`, which
`tools/extract_integral_golden.py` took from FelizJueves's oracle fixtures
(each file's `source` and `provenance` name the revision and the command).

| File | What |
|---|---|
| `h2o_sto3g_x_631g.json` | Rows STO-3G, columns 6-31G, one geometry |
| `h2o_sto3g_x_631g_moved.json` | The same rows, columns 6-31G displaced and distorted, no column shell on a row shell's center |
| `h2o_sto3g_x_ccpvdz.json` | The same rows, columns cc-pVDZ, d shells included |

Each holds both bases as shells, in bohr, with the coefficients libcint
used (its radial normalization folded in), and the `rows × cols` values,
row-major. The test reads the shells as given, so the two sides compute the
same thing with no basis digits, coordinates or norms to pin, and carries
the Cartesian values to the spherical layout by each basis's
`spherical_transform_matrix`.

### A new reference

FelizJueves's `PYTHONPATH=test uv run --group oracle python -m
oracle.generate --regenerate <fixture>`, from its checkout
(`deps/FelizJueves`), then the fixture's `rows`, `cols` and
`int1e_ovlp_cross` kept.

## The plane-wave integrals (`plane_wave/`)

PySCF's `<m| cos(s·r) |n>` and `<m| sin(s·r) |n>` from `ft_aopair`, the
integral of `m n exp(−i G·r)` at `G = s` (so the sin part is minus its
imaginary part), for `tests/host/plane_wave.rs`, so the test needs no PySCF.

| File | What |
|---|---|
| `tests/data/h2o.xyz`, `tests/data/co.xyz` | The overlap's two molecules |
| `s_points.npy` | The scattering vectors, bohr⁻¹, `n_s × 3`, each off every axis: `\|s\|` from 1e-3 to 8.8 |
| `h2o_cc-pvdz.npy`, `co_cc-pvtz.npy` | For each `s`, the cos matrix's lower triangle packed row by row and then the sin matrix's, a vector of `2 n_s n (n + 1) / 2`, the crate's `plane_wave` layout |
| `reference.py` | The script that wrote them, which checks `ft_aopair` at `G = 0` against `int1e_ovlp` and the sin part at `\|s\| = 1e-3` against `s·<m\| r \|n>` from `int1e_r` before it writes |

The basis digits, the coordinates and the contraction normalization are the
overlap's (its section above; the script loads `s_overlap/reference.py`'s
helpers): each matrix is `D M D`.

### A new reference

From the checkout root (PySCF is in the `tools` dependency group):

```bash
D=integrals/host/tests/data/plane_wave
OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py tests/data/h2o.xyz cc-pvdz h2o_cc-pvdz
OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py tests/data/co.xyz cc-pvtz co_cc-pvtz
```

## The finite-difference references (`*_fd.json`)

Each test file that checks a derivative by finite differences reads its
directional differences, and the differenced quantity at the undisplaced
geometry its guard holds, from a file its own generator case wrote
(`docs/testing.md`, "Finite-difference references are generated, not
recomputed"). The file's `provenance` holds the command, the card (`host`)
and the revision; never edit one by hand.

| File | Read by |
|---|---|
| `gradients_fd.json` | `tests/host/gradients.rs`: S, T, V and the metric's gradients |
| `one_electron_hessian_fd.json` | `tests/host/one_electron_hessian.rs`: S, T and V's Hessians |
| `metric_hessian_fd.json` | `tests/host/metric_hessian.rs`: the metric's Hessian |
| `r_moment_gradient_fd.json` | `tests/host/r_moment_gradient.rs`: the moments' gradient at orders 2 and 3, the difference of the contracted moments |
| `df_metric_cubic_fd.json` | `tests/host/df_metric_cubic.rs`: the metric's third derivative, the difference of its Hessian |
| `r_moment_hessian_fd.json` | `tests/host/r_moment_hessian.rs`: the moments' Hessian at orders 1 to 3, the difference of their gradient |

### A new reference

From the checkout root, `<test>` the file's test:

```bash
FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-integrals-host \
  --test <test> -- --include-ignored --exact writes_the_difference_references --test-threads=1
```

## The DF-RHF gradient and its committed orbitals (`tests/data/` itself)

The DF-RHF gradient's per-term references and the tree's own converged
orbitals they are computed at (#3647), so no test of this crate or of
fb-integrals runs an SCF. fb-integrals depends on this crate, so its
tests read these files here; never the reverse.

| File | Read by | Written by |
|---|---|---|
| `gradient.json` | `tests/host/gradient.rs` (the one-electron terms); fb-integrals' `tests/device/gradient_device.rs` (Coulomb and exchange); fb-steps' `tests/device/gradient_device.rs` (the total): PySCF's `df.grad.rhf` total and terms of its `df_rhf` cases | `tools/emit/gradient_reference.py`: `UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools tools/emit/gradient_reference.py`, moved here from `steps/tests/data/` unedited (#3647) |
| `orbitals.json`, `<stem>_{c,epsilon}.npy`, `<stem>.xyz` | The same tests of this crate and fb-integrals: the tree's own converged DF-RHF C and ε, one row of the generator's `CASES` a case (a later case adds a row), each `gradient.json`'s `df_rhf` case of the same name, at its run directory's geometry (the `.xyz`, a copy); held by `tests/host/gradient.rs`'s guard `Cᵀ S C = 1` and fb-integrals' `tests/device/gradient_device.rs`'s staleness guard F C = S C ε in the tree's integrals | `orbitals_reference.py`: `OMP_NUM_THREADS=6 uv run --frozen --group tools python integrals/host/tests/data/orbitals_reference.py [--case NAME ...]`; it takes fb-steps' run directory `steps/tests/data/runs/<name>/`'s `orbitals.npy` and `orbital_energies.npy` as they are (1e-12 Eh, a commutator of 1e-10, guarded by fb-steps' `runs_device`), asserting C^T S C = 1 in the tree's overlap and PySCF's DF Fock matrix over the same fit satisfies F C = S C ε within 1e-8 before writing; `orbitals.json` records each case's source, run record, provenance and the checks' values |
