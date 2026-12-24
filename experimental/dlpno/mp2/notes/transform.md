# transform — the sparse three-index transformation to `(i μ̃|K)` (#5531)

`src/transform.rs`, checked by `tests/transform.rs`. Paper I, Scheme 1;
the digest's "The pipeline", step 6 (`../../README.md`).

## The surface

- `transform(&eri, &basis, &aux, c, paos, &maps) -> Transformed`: `c` the
  valence LMOs (`nao × n_lmo`, column-major), `paos` the redundant PAOs
  (`nao × n_pao`, column μ̃ PAO μ̃), `basis` and `aux` the sets `Eri3::new`
  took (read only for their shell layout). `eri` is any
  `eri3::BlockSource` (#6092): `Eri3`, or a stored `PackedTensor`.
- `TransformMaps`: the six maps as plain `SparseMap` references, every one
  over functions: `aux_to_ao_lmo` `L(K→μ)`, `aux_to_ao_pao` `L(K→ν)`,
  `aux_to_lmo` `L(K→i)`, `lmo_to_ao` `L(i→μ)`, `pao_to_ao` `L(μ̃→ν)`,
  `lmo_to_pao_ext` `L_ext(i→μ̃)`. Not the `domains` struct, so the module
  depends on `sparse_map` and `eri3` alone.
- `Transformed { slabs, integrals, dense_integrals }`, `fraction()`: one
  `Slab { paos, aux, values }` per LMO, `values[p + paos.len() q]` PAO
  `paos[p]` against aux function `aux[q]`, both lists sorted: `paos` is
  `L_ext(i→μ̃)` and `aux` is `L_ext(i→K)`, taken as the inverse of
  `L(K→i)`. `integrals` counts every `(μν|K)` asked of `eri`'s `block`;
  `fraction()` is it over `nao² naux`, the close-out's scaling column.
- `function_shells`, `shells_covering`: the block's AO shells and functions
  from a map's row, public for `../mp2_gradient`'s adjoint, which gathers
  the same block.

## What is summed

`(i μ̃|K) = Σ_{μ ∈ L(i→μ) ∩ L(K→μ)} Σ_{ν ∈ L(K→ν)} C_μi P̃_νμ̃ (μν|K)`.

With the method's chained maps `L(K→μ) ⊇ L(i→μ)` for every `i ∈ L(K→i)`,
so the LMO side's intersection is the plain domain; written as one, the
definition holds for any maps, which is what the truncated test draws.
The PAO side is cut to `L(K→ν)` alone, the same AOs for every PAO of the
shell (#5606, below); `transform` requires `L(K→ν) ⊇ L(μ̃→ν)` for every
`μ̃ ∈ L(K→μ̃)` (a `#[debug_requires]`), which the chain
`L(K→ν) = L(K→μ̃) ⊂ L(μ̃→ν)` is, so no PAO loses a coefficient its own
`t_cut_c` domain keeps.

Per aux shell K (one rayon task each):

1. the AO shells holding `L(K→μ)` and `L(K→ν)`, and `I_K = eri.block`;
2. the coefficient superblock `C_sub` (block's μ × `L(K→i)`), `C_μi` where
   μ is in both lists, else 0; `(iν|K) = C_subᵀ I_K`, one product over all
   the shell's functions at once;
3. reordered to (ν, i, m); `P̃_sub` (block's ν × `L(K→μ̃)`, the union of
   `L_ext(i→μ̃)` over `L(K→i)`), `P̃_νμ̃` where ν is in `L(K→ν)`;
   `(iμ̃|K) = P̃_subᵀ (iν|K)`, the second product;
4. each LMO keeps its own `L_ext(i→μ̃)` rows, scattered into its slab at
   the shell's columns.

Both products are `linalg::matmul` (faer, `Par::Seq`): faer's matmul needs
no feature beyond the manifest's `std`.

## The PAO side's AOs (#5606)

Paper I's `L(μ̃→ν)` cuts each PAO's coefficients below `t_cut_c`. Applied
PAO by PAO in the second product (`ν ∈ L(μ̃→ν) ∩ L(K→ν)`, the module's
first form), it broke #5534's bars at the defaults: n-octane recovered
100.290% (bar 99.9–100.05%) and the 60-bohr dimer's
`|E(dimer) − 2E(h2o) − gap − ΔE_DIP|` was 6.95e-6 (bar 1e-8), both
passing at `t_cut_c` = 0.

**Why.** Cut PAO by PAO, the transformed functions are `P̃'_μ̃ = P̃_μ̃ +
δ_μ̃`, each `δ_μ̃` a tail of entries at most `t_cut_c`. `pao::Paos::domain`
builds a domain's orthonormal PAOs `a = P̃_D x` from the exact `S̃_D`, and
a kept direction of eigenvalue λ has `‖x‖ = λ^{-1/2}`: its error `δ_D x` is
amplified by `λ^{-1/2}`, up to 1e4 at `s_cut` = 1e-8. A per-PAO cut is no
operator on functions: two expansions of the same function (they differ
by a null combination, `P̃_D v ≈ 0`) are cut to different functions, so
the near-redundant combinations, whose value is a cancellation, lose it.
The cut functions are also no longer orthogonal to the occupied space,
which is how the error reaches the energy (occupied–occupied integrals
in `K^ij`). Even a full domain is hit: h2o alone at defaults was 2.0e-5
off the golden.

**The rule.** Every PAO of an aux shell is cut to one AO set, `L(K→ν)`:
`(i μ̃|K) = (i, R_K P̃_μ̃|K)` with `R_K` the restriction to `L(K→ν)`, one
linear map on functions. Then `R_K P̃_D x = R_K a` for every expansion:
the null combinations stay null and a domain's orthonormal PAO `a` is
cut to `R_K a`, whose error is `a`'s own tail beyond `L(K→ν)`, a property
of the function and the AO set, not of `x`: no `λ^{-1/2}`, and the same
whatever `s_cut` keeps. Since `L(K→ν) ⊇ L(μ̃→ν)` for every PAO it serves,
each single PAO's tail is at most its own `t_cut_c` tail, and `a`'s, a
unit combination of them, is a small multiple of it (measured below).
The cost is unchanged: `L(K→ν)` is the map that chooses which integrals
are computed (the block's ν), and the second product is dense over it
either way, so `t_cut_c` on the PAO side is now the screening of
`(μν|K)` alone, paper I's purpose for it. The LMO side keeps its
per-orbital cut: an LMO is used as itself, never through a redundant
expansion, so its error is its own `t_cut_c` tail (+1.2e-4 Eh on octane,
#5606's breakdown).

**Not chosen.** Raising `s_cut` (1e-6 brought octane's `c`+`do` error
from −3.8e-3 to +7e-5 Eh) tunes a paper-I threshold. Building `S̃` and `F̃`
from the cut PAOs makes the near-null directions occupied-like, and
`pno`'s positive-denominator contract fires (#5534's agent). A
redundancy rule tied to `t_cut_c` would drop real virtual directions to
hide an artefact the common cut does not make.

**Measured** (`tests/transform.rs`'s
`the_common_cut_is_not_amplified_by_redundancy`; octane's PAOs, 8 seeded
ball domains, 2–7 bohr, per cutoff; the S-norm tail lost by each
quasi-canonical PAO of `Paos::domain`, over the largest single PAO's):

| `t` | common cut, worst ratio | per-PAO cut, worst ratio |
|---|---|---|
| 1e-3 (default) | 0: the common set is all 26 atoms | 252 (a tail of 0.61) |
| 3e-2 | 6.4 | 506 |
| 1e-1 | 3.6 | 35 |

The test's bars: the common ratio within 20, and some per-PAO ratio past
100 so the check discriminates. At the defaults octane's `L(K→ν)` is the
whole molecule, so the pipeline's PAO side is exact there; the looser
cutoffs are what exercise the bound.

**With #5534's pipeline** (`origin/wip/5534`'s `energy.rs` and its
tests, run locally): octane at defaults recovers 99.954580% (Δ +5.27e-4
Eh), the 60-bohr dimer's residual is 2.57e-9, and the zero-threshold
cases equal the golden to 7.4e-11 (h2o), 1.4e-11 (h2o dimer) and 5.9e-11
(butane). The integral counts are those of the per-PAO form: `L(K→ν)` is
the same map.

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
| H2O, 8 seeded random atom-closed maps | 1e-12 relative | ≤ 4.3e-16 (integrals 21–92% of dense) |
| butane, 2 seeded random atom-closed maps | 1e-12 relative | ≤ 3.5e-16 (59–63% of dense) |
| slab lists are `L_ext(i→μ̃)` and the inverse of `L(K→i)`, nothing else stored | exact | equal |
| `PackedTensor` of `host_scf`'s tensor against `Eri3`, default maps, h2o_dimer and butane (#6092) | 1e-12 relative | 3.2e-14, 1.3e-14 |
| `PackedTensor::block` of numbered elements, unordered lists | exact | equal |
| full maps compute every integral once | exact | `integrals == nao² naux` |
| octane's PAOs cut to a common AO set: tail ratio (#5606, above) | ≤ 20; per-PAO > 100 | 6.4; 506 |

The random maps' `L(K→ν)` rows are widened to hold `L(μ̃→ν)` over
`L(K→μ̃)`, the precondition. The reference masks `P̃` by `L(K→ν)` alone.

## Timing (reported, not gated)

butane, full maps (13 LMOs × 106 PAOs × 510 aux), release, 2 rayon
threads on the cloud session's 4-core host: 1.46 s, of which the dense
integrals alone are about 1.15 s (`notes/eri3.md`)
(`cargo test --release --test transform -- --ignored --nocapture`).
