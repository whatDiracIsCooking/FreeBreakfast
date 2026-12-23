# domains — every sparse map of the method (#5530)

`src/domains.rs`: `Domains::new` builds every map of the digest's table
(`../../README.md`, "Sparse maps") from dense inputs, through
`sparse_map`'s operations alone. It computes no integral and calls
neither `doi` nor `localize`: the LMO coefficients, the redundant PAO
coefficients, the AO overlap, the `DOI(i, μ̃)` matrix and the pair list
`L(i→j)` are its arguments (`Inputs`), with each AO's and each aux
function's atom. `transform`, `local_fit` and `energy` read the one
struct, `Domains`.

## The maps

| Field | Map | Built as |
|---|---|---|
| `lmo_ao` | `L(i→μ)` | `from_dense(C, t_cut_c)`, contracted to atoms, expanded to AOs |
| `pao_ao` | `L(μ̃→ν)` | the same on `P̃` |
| `lmo_pao` | `L(i→μ̃)` | `from_dense(DOI, t_cut_do)`, contracted, expanded to PAOs |
| `lmo_aux` | `L(i→K)` | `from_dense(q, t_cut_mkn)` over atoms, expanded to aux functions |
| `pair_pao`, `pair_aux` | `L(ij→μ̃)`, `L(ij→K)` | `L(ij→i) ⊂ L(i→·)`, `L(ij→i)` the pair's two orbitals |
| `ext_pao`, `ext_aux` | `L_ext(i→μ̃)`, `L_ext(i→K)` | `L(i→j) ⊂ L(j→·)` |
| `aux_lmo` | `L(K→i)` | `ext_aux.inverse()` |
| `aux_pao` | `L(K→μ̃)` | `L(K→i) ⊂ L_ext(i→μ̃)` |
| `aux_lmo_ao` | `L(K→μ)` | `L(K→i) ⊂ L(i→μ)` |
| `aux_pao_ao` | `L(K→ν)` | `L(K→μ̃) ⊂ L(μ̃→ν)` |

A PAO sits on its AO's atom (`pao::ao_atoms`), so the AO atoms group the
PAOs too. The pairs are those of the pair list with `i ≤ j`, by `i` then
`j` (`Domains::pairs`); row `p` of the pair maps is pair `pairs[p]`, and
`Domains::pair(i, j)` finds it either way round.

The extended domain is `∪_{j ∈ L(i→j)} (L(i) ∪ L(j))`; since the pair
list holds every diagonal pair (a contract on `new`, with its symmetry),
that is `∪_{j ∈ L(i→j)} L(j)`, one chain. `K^ij` needs `(i μ̃|K)` for
every μ̃ and K of every one of i's pair domains, which is what the
extended domains are.

## The Mulliken rule, decided

Paper I does not spell out ORCA's selection of the fitting domain. Here
it is a plain cutoff on the gross population: atom A is in `L(i→K)` when
`q_Ai = |Σ_{μ∈A} C_μi (S C)_μi| > t_cut_mkn`, and then every aux function
on A is. The absolute value keeps a (rare) negative gross population
from being dropped for its sign.

Every cutoff is strict (`>`), as `from_dense`'s: at zero thresholds an
atom is out only when every value on it is exactly zero, which no real
LMO, PAO or DOI matrix has, so every map is full and the method is
canonical DF-MP2.

## Costs

The thresholded maps cost their dense inputs once (`n_ao × n_occ`,
`n_ao²`); the Mulliken populations `n_ao² n_occ` (a dense `S C`). Both
are the dense prototype's price, not the method's: a linear-scaling
build would screen `C` and `P̃` by `L(i→μ)` first. The chains cost what
`sparse_map`'s notes give.

## Checked by

`tests/domains.rs`, 256 seeded `XorShiftRng` draws per check (seeds
5530 to 5534): 1 to 6 atoms on a random geometry, each with 1 to 4 AOs
and 0 to 5 aux functions, LMO and PAO coefficients and a positive DOI
matrix decaying as `exp(-R/ℓ)` from their centre, a random symmetric
overlap, a random symmetric pair list with every diagonal pair, and
thresholds log-uniform in [1e-6, 1] or zero.

- zero thresholds: every map is full;
- raising any one of the nine thresholds never adds an entry to any map;
- every map equals its definition evaluated by brute force on dense
  boolean matrices (exact; the populations are summed in the module's
  order, so the cutoff comparison is bit-identical);
- every map with AO, PAO or aux columns is closed under atoms, and the
  maps from aux functions give an atom's functions one row;
- `L_ext(i→·) ⊇ L(i→·)`, with equality at a diagonal pair list.

A plain seeded loop rather than the tree's property runner, as in
`sparse_map`'s tests.
