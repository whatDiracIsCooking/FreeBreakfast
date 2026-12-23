# so2e — one-centre two-electron spin-orbit integrals (#5451)

`src/so2e.rs`: for one atom's shells, the three components of PySCF's
`int2e_p1vxp1`, dense, and their contractions with a density, which the
atomic mean field (`amfi`, #5459) is built from.

## The convention, settled against the reference

PySCF names it `( p* i, cross p j | k l )`: with `p = −i∇`,
`(p μ)* × (p ν) = ∇μ × ∇ν`, so element `[k, μ, ν, λ, σ]` of
`mol.intor("int2e_p1vxp1", comp=3)` is

```text
(μν|g^k|λσ) = ∫∫ (∇μ × ∇ν)_k(r₁) r₁₂⁻¹ λ(r₂) σ(r₂) dr₁ dr₂
            = −⟨μ λ| (∇₁ r₁₂⁻¹ × ∇₁)_k |ν σ⟩
```

real, no factor of `i`, the first index pair electron 1's (the cross
product's), antisymmetric in `μν` and symmetric in `λσ`. The second line is
the first integrated by parts (`∇ × ∇ν = 0`). PySCF's own array holds the
two symmetries to 5e-16 and 1.1e-15 of its largest element (Br); the
module's to 5.3e-16.

The public surface:

- `one_center(&[Shell]) -> SpinOrbit2e`: `g: [Vec<f64>; 3]` (x, y, z), each
  `n⁴`, `(μν|g^k|λσ)` at `μ + n(ν + n(λ + nσ))`, and `get(k, μ, ν, λ, σ)`.
  The shells are taken at one centre (a `debug_requires`).
- `SpinOrbit2e::contract(&D) -> Contracted { j, k1, k2 }`, each
  `[Vec<f64>; 3]` of column-major `n × n`:

  ```text
  J^k_μν  = Σ_λσ D_λσ (μν|g^k|λσ)
  K1^k_μν = Σ_λσ D_λσ (μλ|g^k|σν)
  K2^k_μν = Σ_λσ D_λσ (σν|g^k|μλ)
  ```

  any `D` (the mean field's is symmetric).

## How it is computed

The gradient of a primitive `S_a e^{−α r²}` (Racah's solid harmonic, the
tree's convention) is `(∇S_a − 2α r S_a) e^{−α r²}`, so a primitive pair's
cross product is

```text
(∇a × ∇b)_k = [Q⁰ − 2α Qᵅ − 2β Qᵝ] e^{−(α+β) r²}
Q⁰ = ε_kij ∂_i S_a ∂_j S_b,  Qᵅ = ε_kij x_i S_a ∂_j S_b,  Qᵝ = ε_kij ∂_i S_a x_j S_b
```

(the `r × r` term vanishes): three homogeneous polynomials of degree
`la + lb − 2`, `la + lb`, `la + lb`. Each is projected on `r^{d−K} S_KM` by
its sphere moments, the ket's `S_c S_d` the same way, and the two meet only
at equal `(K, M)`, through the closed-form radial Coulomb integral of
`fb_stamps::one_center` (`radial`, a double sum of positive terms). Per
momentum quartet, the primitive radial factors over each l's distinct
exponents are evaluated once per (term, K), contracted index by index into
the contracted shells (the cc sets' general contractions share their
primitives), and multiplied into the angular factor `Σ_M B^K_M C^K_M`
formed once per momentum quartet. Quartets of two s functions or of odd
total parity are zero and skipped. Momentum quartets are rayon tasks.

`fb_stamps::one_center` is not reused directly: its `four_center` and
`radial` are `pub(crate)`, and its distributions depend on a primitive pair
only through `α + β`, which the `−2α`, `−2β` weights break. The recursion is
written here over the same formulas, its `radial` copied as is; `fb-stamps`
is unchanged.

## The reference and the bar

`reference/so2e.py` runs `int2e_p1vxp1` on O, S and Br in contracted
cc-pVDZ (n = 14, 18, 27), carries it to the tree's order and normalization,
asserts its antisymmetry in `μν` and symmetry in `λσ` to 1e-12, and writes
each component's canonical elements (`μ > ν`, `λ ≥ σ`: an
`n(n−1)/2 × n(n+1)/2` matrix), a seeded (5451) random symmetric `D`, and
J, K1, K2 of PySCF's full array at that D (`n × n × 3`). The full Br array
is 12.7 MB; its canonical part is 1.06 MB a component, so every file stays
well under the 3 MB limit while every element is compared (the test checks
the module's array holds the same two symmetries). All of `data/so2e/` is
4.1 MB.

`tests/so2e.rs` holds every element, and every J, K1 and K2 component, to
1e-10 of the reference's largest element. Largest errors seen:

| | O | S | Br |
|---|---|---|---|
| integrals | 2.1e-15 | 1.3e-15 | 4.1e-15 |
| J | 2.0e-15 | 2.0e-15 | 6.9e-15 |
| K1 | 3.8e-15 | 3.8e-15 | 8.0e-15 |
| K2 | 4.1e-15 | 7.4e-15 | 9.0e-15 |

(worst over the three components).

## Run times

On the cloud container, 2 threads:

- the module's Br array: 0.27 s in the debug test build, 0.08 s in release
  (bar: 60 s);
- PySCF's `int2e_p1vxp1`: 0.07 s (O), 1.6 s (S), 24.9 s (Br); the whole
  generator 27 s.
