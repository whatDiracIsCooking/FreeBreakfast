# transform — the sparse three-index transformation to `(i μ̃|K)` (#5531)

`src/transform.rs`, checked by `tests/transform.rs`. Paper I, Scheme 1;
the digest's "The pipeline", step 6 (`../../README.md`).

## The surface

- `transform(&eri, &basis, &aux, c, paos, &maps) -> Transformed`: `c` the
  valence LMOs (`nao × n_lmo`, column-major), `paos` the redundant PAOs
  (`nao × n_pao`, column μ̃ PAO μ̃), `basis` and `aux` the sets `Eri3::new`
  took (read only for their shell layout).
- `TransformMaps`: the six maps as plain `SparseMap` references, every one
  over functions: `aux_to_ao_lmo` `L(K→μ)`, `aux_to_ao_pao` `L(K→ν)`,
  `aux_to_lmo` `L(K→i)`, `lmo_to_ao` `L(i→μ)`, `pao_to_ao` `L(μ̃→ν)`,
  `lmo_to_pao_ext` `L_ext(i→μ̃)`. Not the `domains` struct, so the module
  depends on `sparse_map` and `eri3` alone.
- `Transformed { slabs, integrals, dense_integrals }`, `fraction()`: one
  `Slab { paos, aux, values }` per LMO, `values[p + paos.len() q]` PAO
  `paos[p]` against aux function `aux[q]`, both lists sorted: `paos` is
  `L_ext(i→μ̃)` and `aux` is `L_ext(i→K)`, taken as the inverse of
  `L(K→i)`. `integrals` counts every `(μν|K)` `Eri3::block` computed;
  `fraction()` is it over `nao² naux`, the close-out's scaling column.

## What is summed

`(i μ̃|K) = Σ_{μ ∈ L(i→μ) ∩ L(K→μ)} Σ_{ν ∈ L(μ̃→ν) ∩ L(K→ν)} C_μi P̃_νμ̃ (μν|K)`.

With the method's chained maps `L(K→μ) ⊇ L(i→μ)` for every `i ∈ L(K→i)`,
so the intersections are the plain domains; written as intersections, the
definition holds for any maps, which is what the truncated test draws.

Per aux shell K (one rayon task each):

1. the AO shells holding `L(K→μ)` and `L(K→ν)`, and `I_K = Eri3::block`;
2. the coefficient superblock `C_sub` (block's μ × `L(K→i)`), `C_μi` where
   μ is in both lists, else 0; `(iν|K) = C_subᵀ I_K`, one product over all
   the shell's functions at once;
3. reordered to (ν, i, m); `P̃_sub` (block's ν × `L(K→μ̃)`, the union of
   `L_ext(i→μ̃)` over `L(K→i)`), `P̃_νμ̃` where ν is in both lists;
   `(iμ̃|K) = P̃_subᵀ (iν|K)`, the second product;
4. each LMO keeps its own `L_ext(i→μ̃)` rows, scattered into its slab at
   the shell's columns.

Both products are `linalg::matmul` (faer, `Par::Seq`): faer's matmul needs
no feature beyond the manifest's `std`.

## Decisions

- **The aux-side rows are read per shell**: each of `L(K→μ)`, `L(K→ν)`,
  `L(K→i)` must be the same for every function of an aux shell (a
  `#[debug_requires]`), as a map closed under atoms is. One block per
  shell then serves every function of it.
- **`L(K→μ̃)` is not an argument**: it is the union of `L_ext(i→μ̃)` over
  `L(K→i)`, its definition, computed per shell.
- **Elements past a list are masked, not dropped**: the block covers whole
  AO shells; a function of a listed shell that its list lacks gets a zero
  coefficient. Under atom-closed maps there is none.
- **Integrals are counted whole blocks**, shell-expanded, as computed.

## The checks (`tests/transform.rs`)

The reference is plain loops over `Eri3::dense`, per aux function, with
the coefficients masked by the maps. Seeded random C and P̃ in [-1, 1]; C
has the golden's valence count of columns, P̃ is `nao × nao`.

| Check | Bar | Measured |
|---|---|---|
| H2O, full maps | 1e-12 relative (max \|Δ\| / max \|T\|) | 2.9e-16 |
| butane, full maps | 1e-12 relative | 5.0e-16 |
| H2O, 8 seeded random atom-closed maps | 1e-12 relative | ≤ 3.6e-16 (integrals 9–64% of dense) |
| butane, 2 seeded random atom-closed maps | 1e-12 relative | ≤ 3.7e-16 (34–38% of dense) |
| slab lists are `L_ext(i→μ̃)` and the inverse of `L(K→i)`, nothing else stored | exact | equal |
| full maps compute every integral once | exact | `integrals == nao² naux` |

Dropping the `L(μ̃→ν)` mask fails the truncated H2O case at 1.1 relative,
so the check sees the maps.

## Timing (reported, not gated)

butane, full maps (13 LMOs × 106 PAOs × 510 aux), release, 2 rayon
threads on the cloud session's 4-core host: 1.46 s, of which the dense
integrals alone are about 1.15 s (`notes/eri3.md`)
(`cargo test --release --test transform -- --ignored --nocapture`).
