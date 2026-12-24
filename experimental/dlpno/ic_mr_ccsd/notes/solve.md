# solve — the amplitudes and the relaxed CI vector

`src/solve.rs` (#6326), checked by `tests/solve.rs`. The method is
`../../../ic_mr_ccsd/note/ic_mr_ccsd.md`, "The solve".

    let problem = Problem::new(&plan, &casscf, &equations, &spaces, Some(&region), eta)?;
    let made = problem.solve(problem.start(&pairs), &casscf.ci, &Solver::default())?;
    let energy = made.hamiltonian.energy(&made.ci, corrections);
    let kept = problem.kept(&made.basis);

`equations` are `Spaces::equations`. Without active orbitals the region is
`None`, H_eff is the number E_ref + E_CCSD, and the solve is one macro-iteration.
`Solution` holds what belongs together: the residual, the basis and H_eff are
those of its amplitudes at its c, converged or not. Its `spent` is the time in
the two parts of the residual over its `evaluations`, and the active part's peak
memory.

## The unknowns

| | Step | Residual's norm in |
|---|---|---|
| orthogonal amplitudes of every part of `Spaces`, `ia` of the region's LMOs among them | `R̃ / max(d, 0.1)` | the orthogonal functions |
| singles outside the region, strong doubles | `Equations::updated` | ccsd's form |

DIIS is mp2's `extrapolate` over the last eight of the whole vector, its error the
step, as the dense method's; with the residual for the error `butene` takes the
same number of updates. The weak pairs' doubles are not in the vector, inside the
region either, and keep their bits.

So `Solution::residual` is not the dense |R̃| to the digit: ccsd's form of a
pair is not divided by its metric. At 1e-10 it makes no difference to the energies.

## What is made anew when c moves

The orthogonal functions, their denominators and the residual's fixed nodes. The
raw amplitudes are projected on the new functions, and DIIS begins again. F⁰
stays the reference's in the denominators too: these set the way to the
solution, not the solution.

The spaces, the region and F⁰ are the caller's. Nothing here chooses one, so
spaces and a region of sizes taken from another geometry need no change here.

The start is the CASSCF's c, which is H_eff's root at no amplitudes
(`effective.md`). With c moving, the amplitudes are converged to 1e-3, then to a
hundredth of c's last step, in at most 30 updates. c is extrapolated over its last
three.

## Failure

`converged` is false when an iteration limit ends it. A residual or an H_eff
that is not finite, and a complex root, are errors.

## Updates

At the defaults but for `t_cut_active`, from the first-order amplitudes to 1e-10.
Seconds of a release build, 4 threads of a shared 4-core cloud box with other
solves on it, load 6 to 12:

| | `t_cut_active` | LMOs in the region | c fixed | c relaxed (macro) | Seconds, fixed and relaxed |
|---|---|---|---|---|---|
| `butene` | 1e-4 | 11 of 11 | 24 | 32 (7) | 13.5, 26.7 |
| | 1e-3 | 5 of 11 | 18 | 27 (7) | 7.5, 13.6 |
| `hexene` | 0 | 17 of 17 | 25 | 33 (7) | 66.5, 103.4 |
| | 1e-4 | 11 of 17 | 24 | 32 (7) | 48.8, 60.8 |
| | 1e-3 | 5 of 17 | 18 | 27 (7) | 24.3, 47.5 |

**Leaving LMOs out does not cost updates.** Planning's trial at order 1 took 13
to 15 with every LMO in the region and 22 to 32 with some left out. That code is
not in the tree, so its cause is not proved, but the suspected one has the size:
with one denominator a family, the mean over its keys and functions, `butene`
at fixed c takes 28 updates with 5 LMOs in, for 18, and 28 with all, for 22. Here
d is each key's own, at the LMO's F_ii and in the key's own orbitals, so
leaving a key out changes no other's. The mean F_ii in place of each LMO's own
changes nothing (22 and 18). These trials, and the 22 and 18 they are held to,
are from before V(ij) was made larger (#6638), which costs two updates with every
LMO in.

In complete spaces, relaxed: `h2o_sym` 51 (9), `h2o_str` 56 (9), `ethylene_90`
19 (2), `h2o_cas00` 19 (1). `ethylene_90`'s second macro-iteration is only to
converge the amplitudes, as c has nothing to relax.

## Results

Hartree, `zero()`, every LMO in the region, equal kept counts in all:

| Check | Bar | Worst seen |
|---|---|---|
| `h2o_sym`, c fixed, against `reference/dense.py` | 1e-8 | 8.0e-13 |
| `h2o_sym`, relaxed | 1e-8 | 4.6e-12 |
| `h2o_str`, relaxed | 1e-8 | 1.3e-12 |
| `ethylene_90`, relaxed | 1e-8 | 7.7e-12 |
| the energy against H_eff's root, the four relaxed | 1e-9 | 4.0e-12 |
| `h2o_cas00` against ccsd's energy, one macro-iteration | 1e-9 | 7.4e-12 |
| `butene` at the defaults, and with 6 LMOs left out | converged | both |

The checks see a mistake. Planted one at a time: the density matrices left at the
CASSCF's c moves `h2o_sym` by 3.2e-4; the metric left there keeps 336 `Sir` for
324; the weak pairs' doubles in the DIIS vector fail the test on `butene`.
