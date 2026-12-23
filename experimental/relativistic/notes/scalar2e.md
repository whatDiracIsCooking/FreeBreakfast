# scalar2e — one-centre scalar small-component two-electron integrals (#5645)

`src/scalar2e.rs`: for one atom's shells (uncontracted primitives, as
`so2e::one_center` takes them), the three spin-free small-component
two-electron classes, dense, and their J and K contractions with a density
without any `n⁴` array.

## The classes and libcint's names, settled against the reference

Chemists' notation, the first index pair electron 1's:

| Class | Integral | libcint (PySCF 2.14), `comp`, component order | Trace |
|-------|----------|-----------------------------------------------|-------|
| `ss_ll` | `(∇μ·∇ν \| λσ)` | `int2e_ipvip1`, 9, `( nabla i, nabla j \| k l )`, `3a + b` | `a = b` |
| `ss_ss` | `(∇μ·∇ν \| ∇λ·∇σ)` | `int2e_ipvip1ipvip2`, 81, `27a + 9b + 3c + d` (a on i, b on j, c on k, d on l) | `a = b`, `c = d` |
| `sl_sl` | `Σ_a (∂ₐμ ν \| ∂ₐλ σ)` | `int2e_ip1ip2`, 9, `( nabla i, j \| nabla k, l )`, `3a + c` | `a = c` |

`nabla` is `∇` on the function, no sign and no `i`: the module's arrays
match these traces with no factor (largest elements positive: O's
`(SS|LL)` 3.58e6, `(SS|SS)` 1.13e11, `(SL|SL)` 7.16e5). Each libcint array
is `[comp, i, j, k, l]` in PySCF's AO order; `common.TreeMole.to_tree`
carries it to the tree's (the identity for an uncontracted set).

Symmetries: `(SS|LL)` in `μν` and in `λσ`; `(SS|SS)` in both and under
pair exchange `(μν) ↔ (λσ)`; `(SL|SL)` under pair exchange only (the dot
product joins the electrons). PySCF's traces hold them to 2.3e-16 of their
largest (I's `(SL|SL)` the worst); the module's to 4.5e-17.

The public surface:

- `Class::{SsLl, SsSs, SlSl}`, `Class::ALL` and `label()` (`ss_ll`, ...).
- `one_center(&[Shell]) -> Scalar2e { n, g: [Vec<f64>; 3] }`, each `n⁴` at
  `μ + n(ν + n(λ + nσ))`, and `get(class, μ, ν, λ, σ)`.
- `contract(&[Shell], &D) -> [Coulomb; 3]` (in `Class::ALL`'s order), any
  column-major `n × n` `D`, each `Coulomb { j, j_bra, k }`:

  ```text
  J_μν     = Σ_λσ G_μνλσ D_λσ
  J^bra_λσ = Σ_μν D_μν G_μνλσ
  K_μσ     = Σ_νλ G_μνλσ D_νλ
  ```

  `J^bra = J` for the two pair-symmetric classes; the other exchange
  `Σ_μσ D_μσ G_μνλσ` is `K` at `Dᵀ`, transposed, by the symmetries. Each
  momentum quartet's block is folded into J and K as it is made (a rayon
  fold), so the memory is a block plus `9 n²` per task: I's three arrays
  would be 2.9 GB.

## How it is computed

`so2e`'s route. With `r·∇S_a = l_a S_a` (Euler, `S_a` homogeneous),

```text
∇a·∇b = [∇S_a·∇S_b − 2(l_a β + l_b α) S_a S_b + 4αβ r² S_a S_b] e^{−(α+β) r²}
∂ₐa b = [∂ₐS_a S_b − 2α x_a S_a S_b] e^{−(α+β) r²}
```

so a side is a short sum of homogeneous polynomials with exponent weights
(degrees `n − 2, n, n + 2` and `n − 1, n + 1`, `n = l_a + l_b`), the plain
`λσ` one polynomial. Each is projected onto `r^{d−K} S_KM`; bra and ket
meet at equal `(K, M)` through the closed-form radial integral, summed over
the shared Cartesian index for `(SL|SL)`. Per class and momentum quartet,
every primitive radial factor (weights included) over each l's distinct
exponents is evaluated once per (bra term, ket term, K), contracted index
by index into the shells, and multiplied into the angular factor
`Σ_channel Σ_M B C`. Odd total parity is zero and skipped.

**Not `fb_stamps::one_center` directly**, as the issue asked: its `radial`
is `pub(crate)` and the module private, and `so2e.rs`'s polynomial and
contraction helpers are private to that file; both are outside this
issue's files. So `radial`, `Poly`, `Momentum` and `contract_all` are
copied here (from `so2e`, itself a copy of `fb-stamps`'). A port takes
`fb_stamps::one_center::radial` directly, as #5538 does for `so2e`.

## The reference and the bar

`reference/scalar2e.py` builds each class's `n⁴` trace in PySCF bra shell
pair by bra shell pair (`shls_slice`, so no 81-component array of the
whole atom is held), asserts its symmetries to 1e-12, and writes, under
`data/scalar2e/` (7.6 MB, the largest file 1.6 MB):

- for O and S in uncontracted cc-pVDZ (n = 26, 41), each class's canonical
  elements past `DROP` = 1e-14 of its largest, as a flat index and a value
  file (the full arrays, 3.6 and 22.6 MB a class, cannot be committed); the
  test rebuilds every other element by the class's symmetries, or zero,
  and compares all `n⁴`;
- for O, S, Br (uncontracted cc-pVDZ, n = 77) and I (uncontracted
  x2c-SVPall, n = 105), a seeded (5645) random non-symmetric `D` and each
  class's `J`, `J^bra`, `K` of PySCF's full trace.

`tests/scalar2e.rs`, bar 1e-10 of the largest element (`so2e`'s, the
radial recurrences' rounding); symmetries 1e-12. Largest errors seen:

| | `(SS\|LL)` | `(SS\|SS)` | `(SL\|SL)` |
|---|---|---|---|
| O array, the listed elements | 1.9e-16 | 1.4e-16 | 1.6e-16 |
| S array, the listed elements | 2.9e-16 | 2.5e-16 | 1.8e-16 |
| O, S, the dropped elements (vs 0) | 9.9e-15 | 1.0e-14 (9.99e-15) | 9.95e-15 |
| symmetry (O, S) | 3.6e-17 | 1.7e-17 | 4.5e-17 |
| O J, J^bra, K | 3.3e-16 | 4.7e-16 | 6.1e-16 |
| S J, J^bra, K | 8.1e-14 | 2.0e-15 | 1.2e-15 |
| Br J, J^bra, K | 1.1e-15 | 2.6e-15 | 2.9e-15 |
| I J, J^bra, K | 7.2e-16 | 8.9e-16 | 1.8e-15 |

The dropped elements are genuine small integrals (PySCF's under 1e-14 of
the largest, the module's the same size), compared against zero: that
comparison's error is their own size, not the module's. S's `(SS|LL)` J
(8.1e-14) is the one contraction past 1e-14: a cancelling sum over a
non-symmetric random `D`, whose `J` elements are sums of `n² = 1681` terms
up to 1.0e8 each; still 1.2e3 under the bar.

## Run times

Cloud container, 2 PySCF threads, `cargo test` in debug, one run:

- PySCF's three traces: O 1.5 s, S 5.3 s, Br 55.4 s, **I 197.5 s**
  (`int2e_ipvip1` 20.7 s, `int2e_ipvip1ipvip2` 152.3 s, `int2e_ip1ip2`
  24.5 s), under the issue's 10 minutes, so I is run in full, every shell;
  the whole generator 4 min 46 s.
- the module: `one_center`'s three arrays 0.20–0.45 s (O), 1.3–4.2 s (S,
  sharing cores with the other test); `contract`'s three classes 0.17 s
  (O), 0.52 s (S), 4.1 s (Br), 14.5 s (I). The test file 19.3 s.
