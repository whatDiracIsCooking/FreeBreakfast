# frozen — the frozen-choice energy, in two stages

`src/frozen.rs` (#6199), checked by `tests/frozen.rs`. The digest's "What is
differentiated in CCSD" (`../../README.md`) is the definition, and
`../../mp2_gradient/notes/frozen.md` the account of what the two gradients
share: the maps, the orbital stage, what may be perturbed and by how much.

## The surface

| Item | What |
|---|---|
| `Frozen { mp2, strong, singles }` | `../mp2_gradient`'s `Frozen` of the fine pass with no partner lists, each pair's class, each LMO's singles count |
| `Frozen::capture(molecule, thresholds)`, `Frozen::of(orbitals, pairs, thresholds)` | the choices of a whole run, or of pairs `classify` has already made |
| `orbital_stage(frozen, integrals, orbitals)` | `OrbitalStage { mp2, like }`: `../mp2_gradient`'s, and `(μ̃ ν̃\|K)`, `(i j\|K)` |
| `pair_stage(frozen, inputs, like, solver)` | `PairStage { pairs, singles, equations, solution, e_strong, e_weak, delta_e_pno }`, and `energy()`; `inputs` is `stage.mp2.inputs` |
| `frozen_energy(frozen, integrals, orbitals, solver)` | the two in order |
| `SOLVER` | a residual norm of 1e-12, which every difference runs at |

What the reverse pass reads, and where it is: per pair (`pairs`) `T_D`, the
PAO energies, K in the redundant PAOs and in the domain's, both sets of
occupations and `Q`; per LMO (`singles`) the second cut `d_i` with its
occupations, `Q_i` being `equations.bases.single[i].q`; the overlaps, the
undressed blocks and the Fock blocks in `equations`; t in
`solution.amplitudes`. Nothing is kept that one call makes again: a dressed
set, the pair density, the dropped eigenvectors.

## Decisions

- **The pairs' states are `../mp2_gradient`'s `pair_stage`** with no partner
  and an infinite tolerance: its residual then returns at once, and the
  domain, fit and PNOs at frozen choices are not written twice.
- **A singles space is the diagonal pair's density cut once more**, by
  `pno::pair_at_count` at the LMO's own count. It is canonical in itself, as
  `../ccsd`'s is, but nothing here relies on that.
- **`f_cut` is 0** whatever the thresholds had.
- **`ΔE_crude` is not in `energy()`**: `crude` has its own frozen choices, the
  crude pass's maps, and adds it.
- **A weak pair may have no PNO.** Its space is empty: it couples nothing, and
  `E_weak`, in the whole PAO domain, does not notice.

## The three points

`tests/points/mod.rs` has them for every converged check, with the forward
pass there and the frozen energy at a displaced geometry:

| | Strong / weak / dropped | `E_frozen`, less `ΔE_crude` | Updates | Orbital stage | Pair stage |
|---|---|---|---|---|---|
| h2o_dimer, defaults | 27 / 9 / 0 | −0.4240540295 | 27 | 0.2 s | 1.2 s |
| h2o_dimer, `t_cut_pairs` 1e-3 | 20 / 7 / 9 | −0.4235312363 | 27 | 0.2 s | 0.7 s |
| butane, defaults | 82 / 9 / 0 | −0.6501050057 | 20 | 2.4 s | 18 s |

Seconds are one evaluation's on a cloud box of 4 cores that another build was
using. The SCF there is converged to 1e-12 and not the pipeline's 1e-9, which
moves the energy by up to 3e-11 Eh (butane): over a step of 1e-3 bohr that
alone would be some 1e-8 Eh/bohr.

## Results

At the pipeline's own orbitals, against `converge`'s equations solved on to
1e-12, the largest difference of any part (bar 1e-10 Eh):

| Case | `E_CCSD` | `E_weak` | `ΔE_PNO` |
|---|---|---|---|
| h2o, zero | 4.0e-14 | 0 | 3.5e-18 |
| h2o_dimer, zero | 2.3e-14 | 0 | 2.4e-17 |
| h2o_dimer, defaults | 1.6e-14 | 7.4e-17 | 2.1e-17 |
| h2o_dimer, `t_cut_pairs` 1e-3 | 1.2e-14 | 8.4e-17 | 2.8e-17 |
| h2o_dimer, `t_cut_pno` 1e-5, 9 weak pairs with no PNO | 1.0e-14 | 7.4e-17 | 6.3e-17 |
| butane, defaults | 2.0e-14 | 1.3e-16 | 1.5e-15 |

So the `f_cut` of 0 changes nothing that can be seen here.

**Smoothness.** Along a seeded unit direction of h2o_dimer's atoms, the
four-point difference at 1e-3 bohr and the one at 2e-3 bohr, the SCF solved
at each point:

| | 1e-3 | 2e-3 | Apart |
|---|---|---|---|
| frozen | −0.008515058731 | −0.008515058724 | 7.3e-12 |
| `dlpno_ccsd`, the same three parts | −0.008515059 | −0.008318063 | 2.0e-4 |

A pair's PNO count goes from 19 to 18 between −2e-3 and −4e-3 bohr, a step of
the energy of 4.7e-6 Eh. Of the seeds 0 to 11 eight cross a count within
4e-3 bohr; `study.md` scans 1 to 12, and the twelfth makes nine.
