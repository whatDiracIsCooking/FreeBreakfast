# reference — a CASSCF in local orbitals, and the closed-shell part

`src/reference.rs` (#6319), checked by `tests/reference.rs` on the committed
references (`reference/data/README.md`).

## The Fock matrix

The density of the reference has the inactive orbitals, frozen and core,
doubly occupied and γ⁰ over the active ones:

    D  = 2 C_in C_inᵀ + C_act γ⁰ C_actᵀ
    F⁰ = h + J[D] − ½ K[D]

J and K are `fb_host_scf`'s, fitted in the whole cc-pVDZ-JKFIT set. F⁰ takes
γ⁰ at the CASSCF's own CI vector and stays that matrix when c relaxes: the
change goes through the active part, whose `f_active` is fixed too
(`notes/plan.md`).

## The closed-shell part

`Orbitals::from_reference` localizes the core orbitals alone and projects the
PAOs off every frozen, core and active orbital, so no LMO, pair or PAO
reaches an active orbital, whatever the domains. From there the closed-shell
part is `../ccsd` as it is, with F⁰ for the SCF's Fock matrix: `converge`
over `Casscf::orbitals`, or `classify`, `transform_vv` and `Equations` one at
a time. There is no wrapper, as it would add nothing.

Two of its assumptions had to be looked at:

- `FockBlocks::scf` sets F between an LMO and a virtual orbital to zero. For
  a CASSCF that is the generalised Brillouin condition, true of F⁰ as of an
  RHF's Fock matrix: the energy's derivative by an inactive–virtual rotation
  is 4 F⁰_ia. It holds only as far as the orbitals are converged, so
  `Casscf::new` errors above 1e-6 hartree. The active–virtual and the
  inactive–active blocks of F⁰ are not zero, and the closed-shell part has
  neither.
- F⁰_ij and F⁰_ab need not be diagonal, and after the localization are not.

## The energy

With `F_in = h + J[2 C_in C_inᵀ] − ½ K[2 C_in C_inᵀ]`, and Γ2 normal-ordered,

    ⟨0|H|0⟩ = E_nuc + ½ Σ D_in (h + F_in) + Σ D_act F_in + ½ Σ_tuvw Γ2_tu,vw (tu|vw)

`(tu|vw)` is `C_actᵀ J[c_v c_wᵀ] C_act`, one Coulomb matrix a pair: at most 16.

## Orthonormality

A heavy atom's 1s function keeps a norm of 1.5e-3 past the occupied orbitals,
and scaling that to 1 scales the orbitals' own error by 650
(`../mp2/notes/energy.md`). With the golden's orbitals as they are, the PAOs
overlap the inactive ones by up to 1.5e-11 (`butadiene`). `Casscf::new` first
orthonormalizes the internal orbitals symmetrically in this side's overlap
matrix, which moves no active orbital by 1e-9, and the same overlap is then
8.0e-13. No second projection was needed, so `../mp2` is unchanged.

## Results

| Check | Bar | Worst seen |
|---|---|---|
| `⟨0\|H\|0⟩` against `E_ref`, nine cases, hartree | 1e-8 | 2.8e-12, `hexene` |
| F⁰ off the diagonal, the golden's inactive orbitals, hartree | 1e-7 | 6.6e-14 |
| the same, its virtual orbitals | 1e-7 | 1.4e-11 |
| the PAOs' overlap with the active orbitals | 1e-12 | 1.5e-13, `butadiene` |
| the LMOs' | 1e-12 | 6.4e-16 |
| the closed-shell CCSD at `zero()` against `reference/dense.py`, hartree | 1e-8 | 2.1e-11 `h2o_sym`, 5.3e-12 `ethylene_90` |
| `h2o_cas00` against `dlpno_ccsd`, at `zero()` and at the defaults, hartree | 1e-10 | 1.2e-12 |

The generator chose the inactive and the virtual orbitals to diagonalize its
own F⁰, so the second and third rows hold this one to PySCF's. An energy does
not see the block between inactive and virtual orbitals, and `h2o_cas00` has
no active field at all.
