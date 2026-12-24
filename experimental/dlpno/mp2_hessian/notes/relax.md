# relax — the orbital response, to first order

`src/relax.rs` (#6114), checked by `tests/relax.rs`: the derivative along v
of `../mp2_gradient`'s `relax(scf, S, n_core, C̄, F̄_ao)`. `../README.md`,
"The SCF" and "The reverse tangents", are the method.

## The surface

| Item | What |
|---|---|
| `RelaxReference::new(&scf_reference, C̄, F̄_ao, &relaxed)` | what the directions share, from the gradient's own `relax` result |
| `relax_tangent(&scf_reference, &relax_reference, &orbital_response, C̄^v, F̄_ao^v, v)` | `RelaxedTangent { fock_response, overlap, iterations }`: `F̄_response^v` and `(C W̄ Cᵀ)^v` |

`C̄` is `[C̄_core, C̄_val]` at the SCF's canonical orbitals and `C̄^v` its
derivative where they move by `C^v = C U^v`, `OrbitalResponse`'s: the
adjoint's tangent as the orbital stage backwards gives it.

## The equations

In the moving frame the Fock matrix over the orbitals, `φ`, is ε at the
reference and `φ^v` has whole core-core, valence-valence and virtual-virtual
blocks, zero ones between. `relax` divides by differences of ε; written with
φ, the same definitions hold at every point of the path, F̄ the relaxed one:

    φ_cc z − z φ_ii = A_ci − A_icᵀ,      φ_vv z − z φ_oo = Y_vo,
    Y = A + 4 Cᵀ G[F̄] C_occ,             F̄ = F̄_ao − sym(C z C_occᵀ),
    W̄_same = −½ Y_same,   W̄_ci = z φ_ii − Y_icᵀ,   W̄_vo = z φ_oo.

The second is the z-vector equation with `G[δD(z)]` left inside Y. The
tangent is the product rule over these:

1. `A^v = U^vᵀ A + Cᵀ C̄^v`, U^v whole, its virtual rows and columns too;
2. `(ε_c − ε_i) z_ci^v = (A_ci − A_ic)^v − (φ^v z − z φ^v)_ci`;
3. `Y^v = A^v + 4 [2 sym(Ĝ U^v) + Cᵀ (G^(v)[F̄] + G[F̄^v]) C]`, `Ĝ = Cᵀ G[F̄] C`,
   without `z_vo^v` in `F̄^v` for now;
4. `H z_vo^v = Y_vo^v − (φ^v z − z φ^v)_vo`: what step 3 left out is
   `−G[δD(z_vo^v)]`, the operator's own two-electron part;
5. `F̄^v`, `Y^v` completed, then `W̄^v` and `(C W̄ Cᵀ)^v`.

`H^v z` of `../README.md` is the commutator of step 4, the turned Ĝ and
`G^(v)[−¼ δD(z)]`, the last two inside step 3's terms at the relaxed F̄.

## Decisions

- **No equation of the gradient is solved again**: `relaxed.fock_response`
  is `−sym(C z C_occᵀ)`, so `Cᵀ S (·) S C` gives every multiplier back.
- **`G^(x)[F̄]` is formed for all `3N` coordinates once**, at the one density
  that holds both `Y^v`'s and `H^v z`'s, as `ScfReference` does for D.
- **The right-hand side is a value of its own** (`Partial::right`), and
  everything computed before the solve is in `Partial`: a caller that needs
  no `z^v` stops there. The Fock builds of a direction are one before the
  solve, the solve's, and one after.

## Results

Relative to each derivative's largest element, the worst of two seeded
directions and of the functional's four choices (one Q at a time, all
three); bar 1e-6. The displaced points are the harness's. Host only.

| | `F̄_response^v` | `(C W̄ Cᵀ)^v` | Fock builds of the solve |
|---|---|---|---|
| h2o | 2.6e-8 | 2.2e-8 | 15 to 18 |
| h2o_dimer | 5.0e-9 | 7.4e-9 | 15 to 20 |
