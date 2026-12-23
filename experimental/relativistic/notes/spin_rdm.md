# spin_rdm — spin-difference and spin-flip transition densities (#5454)

## What was built

`src/spin_rdm.rs`, on the host, over α and β occupation strings:

- `CiVector::new(norb, [n_α, n_β], coefficients)`: one sector's CI vector
  `c[ia, ib]`, column-major (`c[ia + n_α_strings · ib]`, what
  `fb_io::npy::read_npy` returns for the generator's dumps). It refuses a
  length that is not `C(norb, n_α) · C(norb, n_β)`, an electron count past
  `norb`, and `norb` past `MAX_ORBITALS` (16).
- `spin_densities(bra, ket) -> SpinDensities { summed, difference }`:
  `⟨bra| E^α_pq ± E^β_pq |ket⟩` between two vectors of one sector.
- `spin_flip_density(bra, ket)`: `⟨bra| a†_pα a_qβ |ket⟩`, ket in
  `(n_α, n_β)` and bra in `(n_α + 1, n_β − 1)`.
- `strings(norb, k)`: PySCF's string list, the order a `CiVector` is in.

Every density is `D[p, q] = ⟨bra| Ô_pq |ket⟩`, bra on the left, column-major
`norb × norb` (`D[p + norb · q]`): the generator's convention and the
**transpose** of PySCF's `trans_rdm1(bra, ket)`. The loops run over each
string's single excitations with their phases; no performance target, and
nothing here is a device path or depends on `fb-ci`.

## The conventions

String order and determinant sign are PySCF's, as `notes/spin_states.md`
states them, since the vectors are its dumps: bit p of a string is active
orbital p, strings ascending; every α creator stands left of every β one,
the highest orbital leftmost within a string. So:

- `a†_p` or `a_p` on one spin's string takes `(−1)^(occupied orbitals of
  that string above p)` (`cistring.cre_sign`);
- a β operator also passes the `n_α` α creators, `(−1)^{n_α}`. In
  `E^β_pq` the pair passes them twice and the factor cancels; in the flip,
  `a_qβ` acts on the ket first and takes the ket's `(−1)^{n_α}`, and
  `a†_pα` passes no β creator.

The functions take any vectors of the right sectors: high spin is what
makes the densities the couplings' (below), not a requirement of the code.

## How a coupling uses them (for `soc`, #5457)

With the generator's operator, `H^SO = i Σ_k Σ_pq h^k_pq T^k_pq` and
`T^k_pq = Σ_στ (s_k)_στ a†_pσ a_qτ`, the spin parts in spherical form are

    T^z_pq = ½ (E^α_pq − E^β_pq),   T^+_pq = T^x + i T^y = a†_pα a_qβ,   T^-_pq = a†_pβ a_qα,

    Σ_k h^k T^k = h^z T^z + ½ (h^x − i h^y) T^+ + ½ (h^x + i h^y) T^-.

So the two elements between the high-spin vectors are

    ⟨I,S,S| H^SO |J,S,S⟩       = (i/2) Σ_pq h^z_pq          difference_pq,
    ⟨I,S,S| H^SO |J,S−1,S−1⟩   = (i/2) Σ_pq (h^x − i h^y)_pq flip_pq,

(T^± change M_S, so the first takes no T^±, and the second only T^+.)
For every other sublevel pair, each `T_pq` is a rank-1 spin tensor
(`T_{+1} = −T^+/√2`, `T_0 = T^z`, `T_{−1} = T^-/√2`), and Wigner–Eckart,
`⟨I,S,M| T_m |J,S',M'⟩ = ⟨S' M'; 1 m | S M⟩ · R_pq(I S; J S')`, gives
every element from one reduced density per state pair:

- same S: `R = ½ difference / ⟨S S; 1 0 | S S⟩`, with
  `⟨S S; 1 0 | S S⟩ = √(S / (S + 1))`;
- S' = S − 1: `R = −flip / √2`, since `⟨S−1 S−1; 1 1 | S S⟩ = 1`;
- S' = S + 1: the Hermitian conjugate of the previous with bra and ket
  exchanged (H^SO is Hermitian).

The sublevels below M = S are the generator's, `S₋|S,M⟩` normalized
(Condon–Shortley, every lowering coefficient positive), which is the phase
the Clebsch–Gordan coefficients above assume. The density-level relations
here are this note's derivation; `soc` checks the matrix it builds against
the generator's brute-force `H^SO` over all 8 sublevels, which is what
settles them.

## The checks and the run (the cloud container)

`tests/spin_rdm.rs` reads `reference/data/spin_states/` (#5450's
generator, unchanged here: it already writes the CAS(6,6) case). The bar is
1e-12, absolute, on every element.

| Check | Pairs | Largest |
|-------|-------|---------|
| summed vs the generator (tied there to `trans_rdm1`ᵀ) | 8 per molecule | 6.3e-30 |
| difference vs the generator | 4 triplet pairs per molecule | 3.2e-30 |
| flip vs the generator (tied there to `addons.cre_a`/`des_b`) | 4 triplet–singlet pairs per molecule | 0 |
| CAS(6,6) seeded random pair, summed and difference, sectors (3,3) and (4,2) | 2 | 2.8e-17 |
| CAS(6,6) seeded random pair, flip `⟨y0| a†α aβ |x0⟩` | 1 | 2.8e-17 |
| the string lists vs the generator's `strings` | every count | equal |

Molecules are formaldehyde and thioformaldehyde, CASCI(4,3). The random
CAS(6,6) vectors carry no spin or spatial symmetry, so a wrong phase
cannot cancel: dropping the flip's `(−1)^{n_α}` fails that test
(`n_α = 3` there; planted and seen), while the molecules' flip kets are
singlets with `n_α = 2`, for which the factor is +1, so they cannot see it.

The whole test takes under 0.01 s.
