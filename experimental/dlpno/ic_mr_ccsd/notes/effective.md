# effective — the energy and the effective Hamiltonian of the CAS

`src/effective.rs` (#6323), checked by `tests/effective.rs`. `Effective::new`
fixes the plan's `heff` block on a region; `Effective::at` makes H_eff over
the CAS determinants at one set of amplitudes; `Hamiltonian::energy` and
`Hamiltonian::root` take a CI vector.

    E(t, c) = ⟨0|H|0⟩ + E_CCSD(t) + 2 Σ_{i∈R,a} F⁰_ia t_ia
              + [⟨Σ_n W_n(t) e_n⟩_c − ⟨Σ_n W_n(0) e_n⟩_c⁰]

`⟨0|H|0⟩` is `Casscf::energy`, over the whole molecule at the reference's own
c⁰, `E_CCSD` is `../ccsd`'s `Equations::energy` over every LMO, and W_n are the
block's arrays on the region R. H_eff is the same with the last mean over c
left open, a matrix, so **E is H_eff's expectation value at any normalised c**,
relaxed or fixed, and its eigenvalue at the root.

## Where each scalar is

Take first every LMO as the region. By `notes/plan.md`,

    P H̄ P = K + E₀ + W_0 + Σ_{n≥1} W_n e_n
    E₀ = 2 Σ_i (h + f)_ii + Σ_ij [2 (ii|jj) − (ij|ij)] + E_corr(t)

f being `f_active`, K the nuclear repulsion and the frozen orbitals' energy,
and E_corr the closed-shell correlation energy at F⁰, `2 Σ F⁰_ia t_ia` in it.
Everything of K + E₀ − E_corr is a constant: h, f and the core orbitals stay
when t and c move. At t = 0 and c⁰ the left side is ⟨0|H|0⟩ and E_corr = 0, so

    constant = ⟨0|H|0⟩ − ⟨W_0(0) + Σ W_n(0) e_n⟩_c⁰

and nothing of K or E₀ needs to be added up. `W_0(0) = −2 Σ_i f_ii` is not zero;
it cancels in the bracket.

What the field f does is then in three places that cancel:

- E_CCSD is at F⁰, which has f in it;
- `W_0(t)` has `−2 Σ_i f_ii − 2 Σ f_ia t_ia`, which takes f out of the scalar;
- W_1 and W_2 have the same field with e^t_u for γ⁰_tu, `2 Σ_ia t_ia Σ_tu [(ia|tu) −
  ½ (it|au)] e^t_u`, so at c⁰ it is there once, and at another c it follows c.

## A region that is a part

Put the amplitudes with a label outside R to zero in every term with an active
label. An LMO k ∉ R is then an occupied orbital that nothing excites: it acts
on the rest by its field alone, and that is in the region's h
(`notes/region.md`). So W_n for n ≥ 1 is the same whether k is in the region
or not, and W_0 differs by the constant `−2 f_kk`, which the bracket takes
off. The pairs with an end outside R have their closed-shell energy in
`E_CCSD`, which stays the molecule's. So the formula is unchanged, with R's
W_n, and no term is counted twice or lost but the ones the region is there to
leave out. `ΔE_active` is the first-order estimate of those.

The outside singles' term in W_1 is among the ones left out, and with it its
share of `−2 Σ f_ia t_ia`. At c⁰ the two are equal and opposite, so what is lost
of them is also first order in c − c⁰.

## F⁰ between LMOs and virtual orbitals

It is zero as far as the CASSCF converged, at most 7.4e-10 hartree in
`h2o_sym`. `../ccsd` takes it as zero, `E_CCSD` with it. The dense method and the region's
h keep it, so `Effective` adds `2 Σ F⁰_ia t_ia` over R. At the random
amplitudes, up to 0.1, it is 1.3e-10 hartree, over the check's bar;
at a solution's it is far below any tolerance.

## The corrections

`Corrections` are apart from H_eff, as none depends on c: `E_weak`, `ΔE_PNO`,
`ΔE_crude` and `ΔE_DIP` of the closed-shell part (`Corrections::of_pairs`), and
`ΔE_active`. The active classes' `ΔE_PNO` is to be added to `delta_e_pno`.

A weak pair inside R has its doubles in W_n and not in `E_CCSD`: its own
energy is `E_weak`'s, its terms with an active label are the bracket's. The
two share nothing.

## The integrals

H_eff reads no integral with more than two virtual labels: every virtual label
of an amplitude ends on the one Hamiltonian. `Effective::new` makes the blocks
with at most two from the region's B and drops them once the fixed nodes are
made. No density matrix is in the block, so the fixed nodes hold for every c.

## Results

Complete spaces (`MrThresholds::zero()`).

| Check | Bar | Worst seen |
|---|---|---|
| H_eff at the random amplitudes, `h2o_sym`, its scalar out, of the norm | 1e-10 | 1.4e-13 |
| that scalar, less E_nuc and the frozen orbitals' energy, hartree | 1e-10 | 4.3e-14 |
| E at the random c and amplitudes, hartree | 1e-10 | 1.3e-13 |
| H_eff of a smaller region against the whole one's, hartree | 1e-10 | 4.3e-14 |
| t = 0, nine cases, R every LMO, one or none: E(c⁰) − E_ref, hartree | 1e-8 | 2.8e-12 |
| the same, the root − E_ref | 1e-8 | 2.8e-12 |
| the same, the norm of `H_eff c⁰ − E c⁰` | 1e-8 | 1.1e-13 |

The scalar's row is where the split is: `dense.py`'s H_eff has the scalar of
the whole order-2 H̄ over the correlated orbitals and is made without a
split. The smaller regions are one LMO and none of `h2o_sym`'s two, and two of
`ethylene_90`'s five, at seeded random amplitudes; the closed-shell amplitudes
outside are zero there too, as the larger region would otherwise have their
terms.

The checks see a mistake. With `f_active` put to zero in the block alone the
matrix still agrees, and the scalar is off by 8.3e-2 hartree. Without the
subtraction at t = 0 it is off by 16, and with F⁰ for h by 1.2.

At the default thresholds the region's integrals are not the ones of the
reference's own fit. At t = 0 E(c⁰) is E_ref by construction, and the root is
below it by 1.1e-11 hartree in `butene` and 2.1e-11 in `hexene`, with three
LMOs in the region.
