# region — some LMOs and the active space as one dense problem

`src/region.rs` (#6321), checked by `tests/region.rs`. `Regions::new` makes,
once a molecule, the domains of every LMO and every active orbital;
`Regions::region(&members)` cuts one region. R is the caller's, and may be
empty: the active space alone.

## The lists

An active orbital gets its domains as an LMO does, through the same
`Domains::new`: atoms with a differential overlap with a PAO over `t_cut_do`,
atoms with a Mulliken population over `t_cut_mkn`, atoms with a coefficient
over `t_cut_c`. A region's lists are the unions over its members and every
active orbital, so the domain of any pair of members is within them.

- **Virtual orbitals**: `Paos::domain` of the PAO domain, one orthonormal
  quasi-canonical set. `Region::virtuals` holds them as `../ccsd`'s `Space`.
- **AOs**: one list for every orbital of the region, the PAOs' among them, for
  the reason `../mp2/notes/transform.md` gives ("The PAO side's AOs"). At the
  default 1e-3 it is every AO even in `hexene`.
- **Fitting functions**: `B = L⁻¹ (K|pq)`, L the Cholesky factor of the
  metric over the list. It is made from the AO integrals for each region, not
  cut from the closed-shell part's sparse integrals, which have no active
  orbital and hold zeros outside their own maps.

## The one-electron matrices

With J and K from the region's own B, over every orbital p, q of the region,

    f_active = Σ_tu γ⁰_tu [(pq|tu) − ½ (pt|uq)]
    h        = F⁰ − Σ_{k∈R} [2 (pq|kk) − (pk|kq)] − f_active

F⁰ = h_core + the field of the frozen orbitals, of every LMO and of γ⁰
(`notes/reference.md`), so what is left in `h` is h_core and the field of
every doubly occupied orbital outside R, the frozen ones and the other LMOs.
That is the h that the generated equations need (`notes/plan.md`, "The
tensors"), and `f_active` is their `f_active`, with the same sign and at the
γ⁰ that F⁰ was made with. So it stays when c relaxes.

`h + f_active + the members' field` is F⁰ exactly, whatever is cut. A list
that is too short changes how F⁰ is shared out, not F⁰. For three LMOs at the
defaults (0, 1 and 2 of each), `h` over the LMOs and the active orbitals is
off its value at `zero()` by 3.4e-6 hartree in `butene` and 5.2e-6 in
`hexene`, `f_active` by 3.8e-6 and 5.4e-6.

F⁰'s block between LMOs and virtual orbitals is kept as it is. It is zero only
as far as the CASSCF converged: at most 7.4e-10 hartree in `h2o_sym`, 2.8e-10
in `butene` and 5.0e-10 in `hexene`. The closed-shell part takes zero there.

## g

`Region::b` is `B^K_pq` over every p and q, exactly symmetric. `Region::block`
copies out one pair of spaces and `Region::g` makes `(pq|rs)` over any four.
The region keeps no block of g: whoever runs the plan holds the ones it asks
for, and a second copy would be waste. The blocks with three and four virtual
labels can be made the same way at this size, or taken from B (#6320).

## In and out

`carry_in(space)` is `Tᵀ S̃ Q`, the region's orbitals by a pair's or an LMO's
natural ones, and `carry_out(space)` its transpose. A space within the region's
comes back unchanged, `Qᵀ S̃ T Tᵀ S̃ Q = 1`.

**Within** is by the PAO list. The two bases each drop the overlap
eigenvectors below `s_cut` of their own list, and a smaller list can keep a
direction of which the larger one drops a part. Seen in `hexene` alone, where a
region's virtual space is 44 of 53: the largest element of `Qᵀ S̃ T Tᵀ S̃ Q − 1`
is 4.8e-5 for the region of a C–H bond of the end carbon, and 5.0e-5 is the
worst of a third of the regions of two LMOs. In the region of all 17 it is
7.9e-12, and in `butene`, whose regions all have the whole virtual space,
1.8e-13 over every region of one and of two.

## Results

| Check | Bar | Worst seen |
|---|---|---|
| `h`, `h2o_sym` at `zero()`, R both LMOs, one or none, hartree | 1e-9 | 2.8e-14 |
| `f_active`, the same | 1e-9 | 2.4e-14 |
| all 81 blocks of g, the same | 1e-9 | 8.2e-15 |
| F⁰ from `h`, `f_active` and the members' field, `butene` and `hexene`, three LMOs, hartree | 1e-10 | 2.8e-15 |
| B against a direct fit over the same lists, the same two | 1e-11 | 2.6e-12 |
| a pair's natural orbitals in and out, `butene`, six pairs | 1e-11 | 1.7e-13 |

The first three are against `fb_host_scf`'s fit over the golden's canonical
orbitals, rotated; its `h` adds the outside orbitals' field up, and does not
start from F⁰. The three LMOs are the bonds of the end =CH₂ carbon:

| | PAOs | virtuals | fitting functions |
|---|---|---|---|
| `butene` | 48 of 52 | 35 of 35 | 325 of 464 |
| `hexene` | 46 of 78 | 44 of 53 | 325 of 696 |

`butene`'s region has the whole virtual space, so `hexene` is in the second
and third checks too; in the direct fit its `t_cut_c` is 0.3, which cuts the
AOs to 59 of 78. The result has the same bits on 1 and 4 threads,
and from the AO integrals that `Regions::holding` keeps for a caller that asks
for many regions (`notes/first_order.md`, "The cost").
