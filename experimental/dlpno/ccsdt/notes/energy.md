# energy — the pipeline end to end

`src/energy.rs` (#6254), checked by `tests/energy.rs`. `dlpno_ccsdt` is all of
it, `correlate` the same over orbitals already made and within `Limits`.

1. `../ccsd`'s `converge`: DLPNO-CCSD, its pairs, spaces, blocks and
   amplitudes.
2. `Triples::new` and `t0::t0`: the triples, the dropped ones, the spaces,
   where T3 starts. A triple whose iterated space is empty has no amplitudes
   and is taken out here; its (T0) energy is in `ΔE_TNO`.
3. `Equations::new`: the kept triples' undressed blocks, as many as `store`
   may hold.
4. `Equations::solve`: T1, the strong pairs' T2 and T3 together.
5. `Energy`:

       E = E_strong + E_weak + ΔE_PNO + ΔE_crude + ΔE_DIP + ΔE_TNO + ΔE_screened

   `E_strong` is the strong pairs' energy at the CCSDT singles and doubles.
   The other four pair terms are CCSD's own, and the last two are t0's.

## One iteration

- CCSD's residual at the present T1 and T2, `Equations::residual` as it is.
- What the triples read of the whole molecule: ccsd's `coulomb`, every pair's
  `r2_fock::parts` with `hole_fock`, and `quadratic::intermediates`.
  `parts` is made a second time, as ccsd's residual keeps its own to itself.
  It is under 1% of the time below.
- One parallel loop over the triples. Each takes its blocks, dresses them,
  carries the doubles, sums its six terms, takes out the totally symmetric
  part once and makes its `feedback`. The feedback is added in the triples'
  order, 256 triples at a time, so no result depends on the threads.
- One Jacobi step: ccsd's `updated`, and T3 over
  `f_aa + f_bb + f_cc − F_ii − F_jj − F_kk`. The TNOs are canonical and the
  denominator is symmetric in abc, so T3 keeps no symmetric part. Then mp2's
  `extrapolate` over T1, the strong T2 and T3, eight vectors.

It stops at 1e-9 in the norm of the singles and doubles residual, 1e-8 in the
triples' (over i ≤ j ≤ k) and 1e-10 Eh in the energy.

## Memory

`Equations::store` is the one place the iterations take a triple's blocks from,
and `store::History` holds the DIIS vectors. Both are under a cap, `Limits`,
which changes the time and not the answer (`store.md`). `Energy::storage` says
what was chosen: triples held and rebuilt, bytes, T3 vectors; the time of the
rebuilds is the term `rebuild` of `Terms`. The metric factors are held with the
blocks: the dressing fits its Coulomb vector with them.

## Against canonical DF-CCSDT

| Run | E_corr (Eh) | Golden | Error | Bar |
|---|---|---|---|---|
| `h2o`, zero thresholds | −0.21445541397 | −0.21445541396 | 1.6e-11 | 1e-8 |
| `h2o_dimer`, zero thresholds | −0.43099793378 | −0.43099793377 | 2.4e-12 | 1e-8 |
| `h2o_dimer`, every triple dropped, against `dlpno_ccsd` | | | 3.6e-12 | 1e-10 |
| `h2o_dimer_60` − 2 `h2o`, defaults | 4.9487e-7 | 4.8134e-7 | 1.35e-8 | 1e-7 |

At the defaults:

| | `h2o` | `h2o_dimer` | `h2o_dimer_60` | propane |
|---|---|---|---|---|
| E_corr (Eh) | −0.21438414 | −0.43075503 | −0.42876779 | −0.50839080 |
| of the golden | 99.967% | 99.944% | 99.967% | 99.892% |
| E(CCSDT) − E(CCSD) (Eh) | −3.1969e-3 | −6.7010e-3 | −6.3937e-3 | −1.39513e-2 |
| strong / weak triples | 14 / 2 | 29 / 83 | 27 / 5 | 91 / 119 |
| their mean TNOs | 19.0 / 19.0 | 22.3 / 23.2 | 19.0 / 19.0 | 42.7 / 37.9 |
| ΔE_TNO (Eh) | 0 | −9.4e-6 | 0 | −5.8e-5 |
| updates | 17 | 19 | 17 | 15 |

No triple is dropped in any of them. Most of what is missing is CCSD's own
error: 2.1e-4 of the dimer's 2.4e-4 Eh, 5.0e-4 of propane's 5.5e-4. The
canonical `E(CCSDT) − E(CCSD)` is −6.7325e-3 for the dimer and −1.39996e-2 for
propane, so 99.5% and 99.7% of it is recovered.

Propane's test asks for 99.7% to 100.1%. The band is `../ccsd`'s, an estimate
and not an error analysis.

## The two space choices, at converged amplitudes

`ring` projects the summed virtual d of `t_ljk` into ijk's TNOs, and
`quadratic` projects its particle intermediate into an LMO's singles space
(`ring.md`, `quadratic.md`). Both were left to this driver. `h2o_dimer` at the
defaults, every correction in, each case converged by a scratch copy of the
driver that is not in the tree:

| | E_corr (Eh) | From the code's | Off the golden |
|---|---|---|---|
| the code: both projected | −0.43075502724 | | 2.429e-4 |
| `ring` with d not projected | −0.43074967004 | 5.4e-6 | 2.483e-4 |
| `quadratic` over the whole virtual space | −0.43075375458 | 1.3e-6 | 2.442e-4 |

- **ring.** #6250 takes the other route if it moves the energy by more than
  1e-5 Eh. It moves it by 5.4e-6, so d stays projected. The first-order
  estimate in `ring.md`, 1.01e-5, was nearly twice that. The unprojected run
  made the ring over the whole virtual space with d alone left free; the same
  code with d put through the TNOs gave the first row to every digit.
- **quadratic.** 1.3e-6 Eh is 0.02% of the (T0) energy, and #6251's limit is
  1%. It stays.

The last column is no evidence for either choice, as CCSD's error is 40 times
the differences. Against the triples' own limit the order is not the same: with
the iterated TNOs' cutoffs a hundredth of the defaults (26.4 and 28.2 TNOs) the
energy is −0.43075133497, from which the code is 3.7e-6 and the unprojected
ring 1.7e-6. The unprojected ring is then the slightly better one, for four
times the ring's cost as measured here.

## Time

Two threads of a shared 4-core box, other jobs running, so no more than a
guide. `h2o_dimer`, seconds:

| | defaults | zero thresholds |
|---|---|---|
| CCSD | 1.8 | 7.4 |
| t0 | 1.2 | 3.1 |
| triples' blocks | 0.2 | 0.6 |
| iterations | 55.5 | 373.5 |
| of which the triples' loop | 49.5 | 341.7 |

Thread seconds in that loop:

| Step | defaults | zero thresholds |
|---|---|---|
| dress | 2.4 | 11.3 |
| doubles | 1.3 | 4.3 |
| source_particle | 10.9 | 65.4 |
| source_hole | 5.7 | 23.0 |
| pairs_coupling | 29.3 | 207.6 |
| ladder | 14.9 | 159.9 |
| ring | 25.7 | 151.8 |
| quadratic, without its intermediates | 2.2 | 14.9 |
| symmetrize | 0.3 | 1.3 |
| feedback | 4.7 | 25.4 |

`quadratic::intermediates` is 3.2 and 13.9 s of wall time beside the loop.
Propane at the defaults, 210 triples on four threads, takes 424 s: CCSD 4.2,
t0 5.8, blocks 1.2 and iterations 412 (26 for each of the 16 residuals), of
which the triples' loop 383. Its thread seconds: pairs_coupling 603, ring 332,
ladder 296, source_particle 132, feedback 46, source_hole 41, quadratic 24,
dress 17, doubles 9. `pairs_coupling`, which carries other triples' T3 into a
triple's space, is the largest step in all three runs.

Blocks, their metric factors, T3 and the history hold 117, 23, 11 and 181 MB at
the defaults, and 397, 48, 49 and 793 MB at zero thresholds, where the process
peaked at 1.9 GB. Propane's hold 845, 85, 116 and 1856 MB, and its process
peaked at 3.7 GB.
