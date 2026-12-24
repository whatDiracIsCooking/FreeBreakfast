# energy — the pipeline end to end

`src/energy.rs` (#6327), checked by `tests/energy.rs`.

    let energy = dlpno_ic_mr_ccsd(&load("butadiene")?, &MrThresholds::default())?;
    let (total, correlation) = (energy.parts.total(), energy.parts.correlation());

| | From | To |
|---|---|---|
| `dlpno_ic_mr_ccsd` | a case | `Energy` |
| `correlate` | a `Casscf`, which no threshold enters | `Energy` |
| `choose` | the same | `Choice`: the pairs, the first order with the region, the spaces |
| `Choice::converge` | a `Choice` | `Converged`: the energy, the choice, ccsd's equations, the `Solution` |

A sweep makes the plan and the `Casscf` once and calls `correlate`. A solve
that does not converge is an error, as `../ccsd`'s, so that no `Energy` is an
unconverged one; the message has the residual and the last step of c.

## The energy

    E = ⟨0|H|0⟩ + E_CCSD + E_active + E_weak + ΔE_PNO + ΔE_crude + ΔE_DIP + ΔE_active

The first three are H_eff's expectation value (`effective.md`), and c is relaxed
on them alone. `Energy::parts` has each term; `Energy::delta_e_pno` is ΔE_PNO by
class, `Sijrs` the strong pairs'.

`Energy::first_order` is over the domains, before a natural orbital is cut:
`Sijrs` is SC-LMP2 over every pair, ΔE_crude and ΔE_DIP in it; the active
classes are the region's, and `first_order_sum` adds ΔE_active. At `zero()`
they are the dense method's.

## To hold a choice along a curve

`Choice` is public and is made before any integral of the solve. A caller that
wants the region and the sizes of another geometry changes it before
`converge`, the spaces by `Spaces::at_counts` (`spaces.md`). What is matched
between two geometries is the caller's: `src/bin/mr_curve.rs` follows the LMOs
by their overlap (`curves.md`).

## What the report has

- `Counts`: the pairs by class, R's virtual orbitals n_R and fitting functions,
  the sizes of each kind of space (mean, least, most), and the kept functions
  by class with the metric's eigenvalues on both sides of the cut.
- `Timings`: the stages, and in the iterations the closed-shell and the active
  part of the residual. Divided by `evaluations` they are an iteration's; what is
  left of `iterations` is the fixed nodes at each c, H_eff and DIIS.
- `Storage`: bytes by quantity. `fixed` is in `peak`, the most that the active
  part's program held; the rest is beside it.

## Results

| Check | Bar | Measured |
|---|---|---|
| `h2o_sym`, `zero()`, relaxed, against `reference/dense.py`, hartree | 1e-8 | +4.6e-12 |
| `h2o_str` | 1e-8 | −1.3e-12 |
| `ethylene_90` | 1e-8 | −7.7e-12 |
| the kept counts of the three, every class | equal | equal |
| their first-order energies, every class, hartree | 1e-9 | passed |
| `h2o_cas00` against `dlpno_ccsd`, which makes its own DF-RHF, at `zero()` | 1e-9 | +6.2e-12 |
| `h2o_sym` and `h2o_str` at `zero()` but `t_cut_pno` = 1e-14, against `reference/dense.py` | 1e-8 | 4.6e-12, −1.3e-12 |
| `h2o_cas00` against `dlpno_ccsd` at the defaults | 1e-9 | +2.7e-12 |
| `ethylene_h2o_60` less ethylene and water, at the defaults, against the dense difference, hartree | 1e-7 | +3.2e-9 |
| `butadiene` at the defaults, of the dense correlation energy | 99.7 to 100.1% | 99.964% |

At 60 bohr the difference is −6.32e-8 hartree, the dense one −6.64e-8; each of
the three energies is off its dense one by up to 5.7e-5, and that cancels. The
region is ethylene's five LMOs in both.

**The band for `butadiene` is an estimate**: planning's 6-31G run at order 1 had
99.92% without ΔE_PNO, and ccsd's own band is the same. No analysis is behind it.

The checks see a mistake. Planted one at a time: the strong pairs' ΔE_PNO added
twice fails the sum over the classes in every case; half of η in the solve keeps
336 `Sir` of `h2o_sym` for 324 and is off by 7.6e-8; the pairs classified at the
default thresholds are off by 8.0e-6 in `h2o_str` at `zero()` and by 6.0e-6 in
`h2o_cas00`.

## `butadiene`

cc-pVDZ, CAS(4,4), 9 LMOs, all in the region, 69 virtual orbitals. Hartree:

| | Local | Dense |
|---|---|---|
| E_CCSD | −0.3243464 | −0.3246447 |
| E_active | −0.2122590 | −0.2123740 |
| E_weak, 4 of 45 pairs | −0.0001289 | |
| ΔE_PNO | −0.0000917 | |
| ΔE_crude, ΔE_DIP, ΔE_active | 0 | |
| E_corr | −0.5368260 | −0.5370188 |

The error is +1.9e-4; before V(ij) had PNO(ij)'s density (#6638, `spaces.md`) it
was +3.7e-4, 99.930%. Without ΔE_PNO 99.947% is recovered. Of ΔE_PNO −7.2e-5 is
the strong pairs', −1.8e-5 `Srsi`'s, −7e-8 `Sijr`'s and −1.1e-6 `Srs`'s.

Orbitals of a space, mean and least to most: PNO(ij) 26.6 (17 to 32), V(i) 45.4
(40 to 55), V(A) 69, V(ij) 44.9 (31 to 57), W(i) 40.1 (37 to 47), W(A) 59.

|⟨c|c⁰⟩| is 0.997940, the dense 0.997935. `Sir` keeps functions down to an
eigenvalue of 2.07e-4 and drops one at 1.56e-4, on both sides of 2η, the
nearest of any class.

One run: 216 s, of which the iterations 200 (34 updates in 8 macro-iterations, 42
evaluations: closed-shell 17, active 175), first order 4.4, the pairs 3.3, the
programs 2.9. Optimized test build, 4 threads of a shared 4-core cloud box
**with other solves on it** (load 6 to 12), so these
are not an idle box's seconds. The active part's program held 2.7 GB at most, 0.70 GB of
it fixed; ccsd's blocks are 0.24 GB and the region's B 22 MB.
