# eri3 — the host three-index integrals `(μν|K)` (#5524)

`src/eri3.rs`: the Coulomb integrals `(μν|K)` of the orbital basis
(cc-pVDZ) against the fitting set (cc-pVDZ-JKFIT), shaped for the sparse
transformation of paper I (Scheme 1, lines 3–7): one aux shell `K` at a
time, over a caller's list of AO shells for `μ` and one for `ν`.

## The surface

- `Eri3::new(&basis, &aux)`: the two placed, primitive-normalized sets
  (`TestMolecule::basis`, `TestMolecule::aux_basis`), read once.
- `Eri3::block(k, mu, nu)`: `I_K(μ, ν)` for every function of aux shell
  `k`, `n_μ × n_ν × (2 l_k + 1)`, column-major, `(i, j, m)` at
  `i + n_μ (j + n_ν m)`; the lists' shells in the caller's order, each
  shell's functions in the tree's. `Eri3::functions(list)` is `n_μ` or
  `n_ν`.
- `Eri3::dense()`: the whole `nao × nao × naux` tensor, `(μ, ν, K)` at
  `μ + nao (ν + nao K)` (PySCF's `int3c2e` shape, Fortran order): `block`
  with full lists, aux shell after aux shell.
- `Eri3::nao()`, `Eri3::naux()`.
- `BlockSource { nao, naux, block }` (#6092): what `transform` and
  `../mp2_gradient`'s adjoint read a three-index tensor through, a trait
  object's reference. `Eri3` is one; `PackedTensor::new(&basis, &aux,
  &values)` is the other, over a stored tensor `X(μν|K)` symmetric in μ
  and ν (a derivative of the integrals along a direction), in
  `fb_host_scf::three_center::tensor_into`'s layout: `ν <= μ` at
  `lower_index(μ, ν) * naux + K`. Its block copies elements, so it is
  exact, in the same layout as `Eri3::block`'s.

## The method

McMurchie–Davidson. Per primitive pair `ab`, the two-centre Hermite
expansion per direction; per aux primitive, the Hermite Coulomb integrals
`R_tuv(α, P − C)` from the Boys function. The aux function is taken directly
in its solid harmonics by Hobson's theorem (the aux harmonic is
`H(∇_C) exp(−c r²) / (2c)^l`), as `fb-integrals-host`'s metric does, so
only `R` of the aux shell's top order enters, with the harmonic's own
coefficients. The AO pair is formed Cartesian and carried to the solid
harmonics by `fb_basis::SolidHarmonics`' columns at the end of each shell
triple. One rayon task per pair of listed shells; no screening, no
permutational symmetry.

`fb-integrals-host`'s `boys`, `hermite` and `shells` are private modules,
so the module writes its own recursions and Boys function: the series at
the top order and downward recursion below `x = 30`, `erf` and upward
recursion from it on (unit tests: Simpson's rule on the integral at 1e-13
relative, and the two branches against each other on 20..40 at 1e-14).

## The checks (`tests/eri3.rs`)

| Check | Bar | Measured |
|---|---|---|
| H2O dense tensor vs PySCF `int3c2e` (`reference/eri3.py`) | 1e-11 absolute | 1.3e-13 (max \|ref\| 5.8) |
| `(μν\|K) − (νμ\|K)` | 1e-13 | 4.9e-16 |
| Blocks over seeded random shuffled sublists, every aux shell, vs the dense slice | bitwise | equal |

`PackedTensor` is checked where it is read, in `tests/transform.rs`.

The golden bar follows the metric's (`integrals/host/tests/host/metric.rs`,
`1e-12 max |M_ref|`): with a largest element near 6 that is 6e-12, and the
1e-11 absolute bar is the same order.

## Timing (reported, not gated)

The dense butane tensor (106 × 106 × 510), release, 2 rayon threads on the
cloud session's 4-core host: 1.15 s
(`cargo test --release --test eri3 -- --ignored --nocapture`).

## Regenerating the golden

From the worktree root:

```bash
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/eri3.py
OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python experimental/dlpno/mp2/reference/eri3.py --check
```

`reference/data/eri3/h2o.npy`, 24 × 24 × 116, about 0.5 MB.
