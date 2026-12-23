# pao — projected atomic orbitals and their quasi-canonical form in a domain

`src/pao.rs` (#5526), checked by `tests/pao.rs`. The digest's "The spaces"
(`../../README.md`) is the method; this is what the module decided.

## The redundant PAOs

`Paos::new(s, c, mo_energy, n_occupied, atoms)` takes the golden's AO
overlap, canonical orbitals and energies and the atom of each AO
(`ao_atoms(basis)`):

- `P̃ = 1 − C_occ C_occᵀ S` over **every** occupied orbital, the frozen core
  included, so the virtual space the PAOs span is orthogonal to the core
  too. Column μ̃ is AO μ's PAO, scaled to `S̃_μ̃μ̃ = 1`; it sits on AO μ's
  atom.
- `S̃ = P̃ᵀ S P̃` and `F̃ = P̃ᵀ F P̃` with `F = S C ε Cᵀ S`, the AO Fock
  rebuilt from the canonical orbitals (no integrals). `F̃` is formed as
  `Mᵀ ε M`, `M = Cᵀ S P̃`, so the AO Fock is never built. Both are
  symmetrized to the bit.

A PAO with no norm left (its AO inside the occupied space) is an error;
cc-pVDZ has none.

`Paos::from_fock(s, c_occ, f_ao, atoms)` (#5750) is the same map with the AO
Fock given, `F̃ = P̃ᵀ F_ao P̃`, for occupied orbitals that need not
diagonalize it nor be orthonormal: the formula for `P̃` is taken as
written. `P̃` and `S̃` come from one body and agree with `Paos::new`'s to the
bit; with `F_ao = S C ε Cᵀ S` the two `F̃` agree for any C, by algebra, and
`tests/pao.rs` holds them to 1e-12 of the largest element (1.8e-15,
3.2e-15 and 4.7e-14 on `h2o`, `h2o_dimer` and `butane`; 1.5e-15 at worst
over 100 seeded C, ε and S).

## Inside a domain

`Paos::domain(atoms, s_cut)` takes any list of atoms (order and repeats do
not matter; an orbital domain from `prescreen`, a pair domain from
`energy`). Its PAOs are those whose atom is listed, in AO order
(`Domain::paos`). Then:

1. diagonalize the domain block `S̃_D = U λ Uᵀ`;
2. **drop every eigenvector with `λ < s_cut · λ_max`**, the threshold
   relative to the block's largest eigenvalue (decided: paper I's
   `s_cut` = 1e-8, `Thresholds::s_cut`, kept by `Thresholds::zero()` since
   it removes redundancy, not information);
3. `X = U_kept λ^{-1/2}`, then one Löwdin step `X ← X (Xᵀ S̃_D X)^{-1/2}`
   (below);
4. diagonalize `Xᵀ F̃_D X = W ε Wᵀ`; `Domain::transform = X W` and
   `Domain::energies = ε`, ascending.

So `transformᵀ S̃_D transform = 1` and `transformᵀ F̃_D transform =
diag(ε)`: the domain's quasi-canonical non-redundant PAOs and their own
energies. In the full domain the null space of `S̃` is exactly the
occupied space (`n_occ` eigenvalues zero to rounding), so the count is
the canonical virtuals' and the energies are the canonical virtual ε.

## At a given rank (#5750)

`Paos::domain_at_rank(atoms, rank)` keeps the `rank` largest overlap
eigenvalues' directions in step 2, whatever their size, and is otherwise
the same body: `domain` hands it the number of eigenvalues at or above the
cutoff. At that rank the two agree to the bit (`tests/pao.rs`, on the
goldens' domains and on 100 seeded overlaps whose spectra span twelve
decades, truncated and not). A rank that reaches an eigenvalue that is not
positive is an `Error::numerical`: it has no `λ^{-1/2}`. An empty domain,
or a rank of zero, has no PAOs; `linalg::eigh` returns nothing for n = 0,
where faer underflows, a panic under overflow checks.

## Orthonormality near the cutoff

A kept direction with a small relative eigenvalue λ carries its
eigenvector's backward error `O(u ‖S̃‖)` amplified by `1/λ`: `Xᵀ S̃ X − 1`
is `O(u · λ_max / λ)`, which at λ near `s_cut` is far above the 1e-10 the
tests ask. In butane's seeded sub-domains the case that shows it (10
atoms, 86 PAOs, one dropped at 1.1e-9 relative, the smallest kept at
8.2e-8) gave `max |TᵀS̃T − 1|` = 2.1e-10 with `U λ^{-1/2}` alone and
2.8e-11 after one Löwdin step (`max |TᵀF̃T − ε|` 3.4e-11). The step costs
two `kept × kept` products and an `S^{-1/2}`, small beside the domain's own
eigendecompositions.

The step does not remove the floor: any S̃-orthonormal basis of a span
holding a direction of eigenvalue λ has a column of norm at least
`λ^{-1/2}`, so the check's own rounding is up to `u · d · λ_max / λ`. A
domain whose smallest kept eigenvalue sits just above `s_cut` (1e-8) can
therefore miss a 1e-10 bar on `TᵀS̃T − 1` in double precision whatever the
algorithm; the energies downstream only need the span, which is not
affected.

## The checks

`tests/pao.rs`, on the h2o and butane goldens:

| Check | Bar | Seen |
|---|---|---|
| `max |C_occᵀ S P̃|` | 1e-10 | 9.8e-12 (h2o), 7.5e-11 (butane) |
| `max |S̃_μμ − 1|` | 1e-12 | 1.2e-15, 1.0e-14 |
| full domain: count = n_virtual | exact | 19 of 24, 89 of 106 |
| full domain: `max |ε − ε_virt|` | 1e-9 | 3.8e-14, 1.1e-13 |
| full domain: `TᵀS̃T = 1`, `TᵀF̃T` diagonal | 1e-10 | 1.5e-14 at worst |
| 24 seeded butane sub-domains: the same two, count ≤ the domain's AOs | 1e-10 | 3.4e-11 at worst |

`C_occᵀ S P̃` carries the golden C's orthonormality error (`tests/goldens.rs`
holds `CᵀSC = 1` to 1e-10), which is why its bar is that one.
