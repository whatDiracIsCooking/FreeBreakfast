# The verdict

Which icMRCCSD the tree should build, by milestone 115's prototype, and
what it did not settle. Every measured number is in a table, its last column
the `results/` file and the path in it that it is read from;
[`test_verdict.py`](../test_verdict.py) reads each back (its docstring has
the notation). Energies are in hartree. A number that is only in a module's
README row or its test is not repeated here.

## What to build

| Question | Recommended | Decided by |
|---|---|---|
| The state | c relaxed in H_eff, one singlet | `note/ic_mr_ccsd.md` |
| The order | 2 in the residual, 2 in the energy and H_eff | #5816 |
| The operators | plain, vacuum-normal-ordered, T over them | #5819 |
| The cut, scale and η as one choice | the metric of the doubles normal-ordered to the reference, absolute at 2η, with η = 1e-4 | #5819's scale, #5817's η |
| The equations | generated, regrouped into products over Γ1 to Γ5 | #5821 |

**Build it, as far as a measurement on a card first.** Against FCI it is an
order of magnitude or more better than CASPT2 and PC-NEVPT2 on four curves
("How good it is"), and the generated equations are the oracle's. Two things
stand against it: the metric's cut puts kinks and one pole on the energy
("The cut"), and nobody knows whether a card carries the order-2 residual's
many small products ("What it costs"). The second is measured before the
solver is written. The first is the method's, and the port inherits it.

**The three choices were measured apart.** The order was chosen, and the
curves were run, at the plain relative cut with η = 1e-6. The two were first
run together by milestone 127 ("What is not settled").
`icmrccsd`'s default is still that old cut, because every committed result
here was made with it; the port takes the recommended one.

## The order

Orders are pairs (residual, energy), the energy's being H_eff's too. The
miss is |E − E_exact|, the largest over eight cases: `h2o_631g_cas22`,
`h2o_631g_cas44`, `lih_str_631g_cas22` and five points of water's symmetric
stretch in CAS(4,4) (#5816).

| Order | Largest miss | Read from |
|---|---:|---|
| (1, 1) | 4.8e-3 | largest(`truncation/*.json#pairs/[order=1,1]/exact`) |
| (2, 1) | 2.5e-3 | largest(`truncation/*.json#pairs/[order=2,1]/exact`) |
| **(2, 2)** | 7.5e-5 | largest(`truncation/*.json#pairs/[order=2,2]/exact`) |
| (2, 4) | 7.4e-5 | largest(`truncation/*.json#pairs/[order=2,4]/exact`) |
| **(3, 2)** | 2.4e-6 | largest(`truncation/*.json#pairs/[order=3,2]/exact`) |
| (4, 4) | 3.2e-9 | largest(`truncation/*.json#pairs/[order=4,4]/exact`) |

(2, 2) is the lowest pair under 1e-4 on every case, and (3, 2) under 1e-5.
**A port that stops at (2, 2) misses the tighter bar**, and a higher energy
order does not help it: what is missing is the residual's third commutator.
Along water's stretch the miss falls steadily, so it tilts the curve:

| Water's stretch, 1.0 to 3.0 times the equilibrium | Value | Read from |
|---|---:|---|
| (2, 2) less exact, at 1.0 | 7.5e-5 | `truncation/water_sym_1.0.json#pairs/[order=2,2]/exact` |
| (2, 2) less exact, at 3.0 | 1.1e-6 | `truncation/water_sym_3.0.json#pairs/[order=2,2]/exact` |
| The non-parallelity of the exact order against FCI | 9.1e-5 | spread(`truncation/water_sym_*.json#exact/fci`) |
| The non-parallelity of (2, 2) against FCI | 1.62e-4 | spread(`truncation/water_sym_*.json#pairs/[order=2,2]/fci`) |
| The least error of the exact order against FCI | 3.1e-4 | min(`truncation/water_sym_*.json#exact/fci`) |
| The largest | 4.0e-4 | max(`truncation/water_sym_*.json#exact/fci`) |

So the truncation costs less than the method's own error on every point,
but adds most of that error's variation again. With no active orbital the
exact order is CCSD and (2, 2) is not: that series ends at the fourth
commutator.

## The cut

**η means nothing without its scale**, so the two are one choice. Along
water's stretch, 0.9 to 1.9 times the equilibrium in steps of 0.05 (#5817),
the jump is the largest step of E − E_FCI less the mean of the two beside it:

| Scale | η | Largest jump | Read from |
|---|---|---:|---|
| Plain, relative | 1e-4 | 2.0e-4 | jump(`threshold/stretch.json#1e-04/*/energy`; `threshold/stretch.json#1e-04/*/e_fci`) |
| Plain, relative | 1e-5 | 2.5e-5 | jump(`threshold/stretch.json#1e-05/*/energy`; `threshold/stretch.json#1e-05/*/e_fci`) |
| Plain, relative | 1e-6 | 8.8e-5 | jump(`threshold/stretch.json#1e-06/*/energy`; `threshold/stretch.json#1e-06/*/e_fci`) |
| Plain, relative | 1e-8 | 8.8e-5 | jump(`threshold/stretch.json#1e-08/*/energy`; `threshold/stretch.json#1e-08/*/e_fci`) |
| Plain, relative | 1e-10 | 1.3e-4 | jump(`threshold/stretch.json#1e-10/*/energy`; `threshold/stretch.json#1e-10/*/e_fci`) |
| **Shifted, absolute** | **1e-4** | 2.5e-5 | jump(`threshold/stretch.json#gno 1e-04/*/energy`; `threshold/stretch.json#gno 1e-04/*/e_fci`) |
| Shifted, absolute | 1e-5 | 8.8e-5 | jump(`threshold/stretch.json#gno 1e-05/*/energy`; `threshold/stretch.json#gno 1e-05/*/e_fci`) |

Shifted means the metric of the doubles normal-ordered to the reference, and
absolute that a function is kept over 2η in every class. Two pairs tie at the
least jump, plain at 1e-5 and shifted at 1e-4, and the size consistency
decides between them: only the shifted, absolute cut has it by construction
("The operators"). **The evidence is one curve of one molecule in one small
basis.** The best of the decades is not a cut without kinks.

**The cut is the method's weak point**, and no η mends it.

- **The energy depends on it.** At `h2o_631g_cas44` nearly every decade
  keeps other functions, and the whole range is wider than the truncation's largest miss:

  | Plain, relative η | E | Kept | Read from |
  |---|---:|---:|---|
  | 1e-2 | −76.117146 | 546 | `threshold/scan.json#h2o_631g_cas44/[eta=0.01]/{energy,size}` |
  | 1e-4 | −76.117360 | 870 | `threshold/scan.json#h2o_631g_cas44/[eta=0.0001]/{energy,size}` |
  | 1e-5 | −76.117416 | 1,046 | `threshold/scan.json#h2o_631g_cas44/[eta=1e-05]/{energy,size}` |
  | 1e-6 | −76.117538 | 1,094 | `threshold/scan.json#h2o_631g_cas44/[eta=1e-06]/{energy,size}` |
  | 1e-8 | −76.117587 | 1,222 | `threshold/scan.json#h2o_631g_cas44/[eta=1e-08]/{energy,size}` |
  | 1e-10 | −76.117487 | 1,294 | `threshold/scan.json#h2o_631g_cas44/[eta=1e-10]/{energy,size}` |

  Shifted and absolute at 1e-4 it is the plain 1e-5's energy. Stretched LiH
  has no eigenvalue near any of these cuts and does not move.
- **It has a pole that no count shows.** From 1e-6 down the largest jump is
  between two points that keep the same functions: one kept `Sir` function's
  metric eigenvalue goes to zero between them.

  | Plain, relative, η = 1e-6 | Value | Read from |
  |---|---:|---|
  | E − E_FCI at 1.70 | 3.76e-4 | less(`threshold/stretch.json#1e-06/[x=1.7]/{energy,e_fci}`) |
  | at 1.75 | 4.43e-4 | less(`threshold/stretch.json#1e-06/[x=1.75]/{energy,e_fci}`) |
  | Kept at 1.75 less at 1.70 | 0 | less(`threshold/stretch.json#1e-06/[x=1.75]/size`; `threshold/stretch.json#1e-06/[x=1.7]/size`) |

  The recommended cut has dropped that function there. Nothing keeps
  another molecule's eigenvalue from nearing zero with its function kept.
- **A small η can end on another solution.** At 1e-10 the first point took
  many more updates and landed well below where every other cut lands:

  | Plain, relative, at 0.90 | Value | Read from |
  |---|---:|---|
  | Updates, η = 1e-10 | 1,224 | `threshold/stretch.json#1e-10/[x=0.9]/updates` |
  | Its energy less that at η = 1e-8 | −3.55e-4 | less(`threshold/stretch.json#1e-10/[x=0.9]/energy`; `threshold/stretch.json#1e-08/[x=0.9]/energy`) |

  Both solves converged. The smaller η keeps a few more functions, but the
  size of the step says it is another solution. If so a converged residual
  does not say which one was found.

What does hold is the invariance: core, active and virtual rotations at a
fixed kept count, at nine η on two cases, change the energy by at most

| | Value | Read from |
|---|---:|---|
| The largest change under a rotation | 2.7e-11 | largest(`threshold/scan.json#*/*/rotations/*/change`) |

A weight that goes smoothly to zero with the eigenvalue, in place of a cut
that keeps or drops a function whole, is untried.

## The operators

**The plain, vacuum-normal-ordered doubles, and T over them** (#5819). The
generalised-normal-ordered doubles are the same T in other amplitudes: at
the default cut both keep the same functions and give the same size
consistency errors, E(pair) − ΣE(parts), at order 2 too.

| Size consistency | Error | Read from |
|---|---:|---|
| LiH + H2 at 100 Å, order 2, plain | −6.0e-11 | `extensivity/lih_h2_far.json#[order=2]/[scheme=plain]/error` |
| The same, shifted | −6.0e-11 | `extensivity/lih_h2_far.json#[order=2]/[scheme=gno]/error` |
| Four pairs with no interaction, every order, either form, η = 1e-6 | under 1e-12 | largest(`extensivity/h*.json#[eta=1e-06]/error`) |
| Plain, relative cut, η = 0.1, the worst pair | 1.9e-6 | largest(`extensivity/*.json#[eta=0.1]/[scheme=plain]/error`) |
| Shifted, relative cut, η = 0.1 | 1.9e-6 | largest(`extensivity/*.json#[eta=0.1]/[scheme=gno]/error`) |
| Plain, absolute cut, η = 0.1 | 1.2e-7 | largest(`extensivity/*.json#[eta=0.1]/[scheme=plain, absolute]/error`) |
| Shifted, absolute cut, η = 0.1 | under 1e-10 | largest(`extensivity/*.json#[eta=0.1]/[scheme=gno, absolute]/error`) |

What is left on the far pair is the fitted densities' own interaction
(`states.py`). The rows at 0.1 are far past any η to be used: they show
which cut is exact by construction, and only the last is.

## How good it is

Against FCI on four curves of 11 points, H4 with a second reference (#5820).
**The icMRCCSD here is the exact order at the plain cut with η = 1e-6**, not
the recommended pair of choices. The largest error:

| Curve | icMRCCSD | CASPT2 | PC-NEVPT2 | CCSD | Read from |
|---|---:|---:|---:|---:|---|
| Water, 0.8 to 3.0 times the equilibrium, CAS(4,4) | 4.1e-4 | 7.5e-3 | 1.0e-2 | −2.0e-2 | `benchmark/h2o_stretch.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/largest` |
| LiH, 1.0 to 5.0 Å, CAS(2,2) | 4.0e-6 | 4.5e-4 | 1.0e-3 | 1.1e-4 | `benchmark/lih.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/largest` |
| H4, ratio 0.5 to 1.0, the symmetric CAS(2,2) | 4.4e-4 | 2.1e-2 | 1.5e-2 | 2.0e-3 | `benchmark/h4.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/largest` |
| The same, the broken CAS(2,2) | 1.3e-3 | 4.5e-2 | 5.1e-2 | 2.0e-3 | `benchmark/h4_broken.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/largest` |
| N2, 0.9 to 3.0 Å, CAS(6,6) | 2.8e-5 | 4.4e-3 | 7.1e-3 | −2.1e-1 | `benchmark/n2.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/largest` |

The non-parallelity, the greatest error less the least:

| Curve | icMRCCSD | CASPT2 | PC-NEVPT2 | CCSD | Read from |
|---|---:|---:|---:|---:|---|
| Water, 0.8 to 3.0 times the equilibrium, CAS(4,4) | 1.0e-4 | 2.6e-3 | 3.8e-3 | 3.0e-2 | `benchmark/h2o_stretch.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/nonparallelity` |
| LiH, 1.0 to 5.0 Å, CAS(2,2) | 3.6e-6 | 4.2e-4 | 9.7e-4 | 9.9e-5 | `benchmark/lih.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/nonparallelity` |
| H4, ratio 0.5 to 1.0, the symmetric CAS(2,2) | 3.6e-4 | 1.5e-2 | 1.1e-2 | 2.0e-3 | `benchmark/h4.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/nonparallelity` |
| The same, the broken CAS(2,2) | 1.2e-3 | 3.1e-2 | 3.7e-2 | 2.0e-3 | `benchmark/h4_broken.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/nonparallelity` |
| N2, 0.9 to 3.0 Å, CAS(6,6) | 2.8e-5 | 4.4e-3 | 7.0e-3 | 2.2e-1 | `benchmark/n2.json#summary/{icmrccsd,caspt2,nevpt2,ccsd}/nonparallelity` |

Every method converged at every point. What the tables do not say:

- **CCSD is as good or better on H4 up to a ratio of 0.85**, where a single
  determinant is a sound reference.
- **N2 tests less than its CAS suggests.** With the 1s frozen no virtual is
  left, and only `it`, `Sij` and `Si` exist.
- **H4's symmetric reference is a saddle of the CASSCF** off the square. The
  lower solution breaks the symmetry, and from it icMRCCSD is worse.
- Water's curve has the pole of "The cut" on it.

## What it costs

From the committed term lists and `cost.py`'s model (#5814, #5823). "N"
counts core, virtual and auxiliary labels, the active space fixed.

| | Value | Read from |
|---|---:|---|
| Terms in the residual, order 1 | 3,489 | `census/residual.json#1/all/terms` |
| Order 2 | 84,479 | `census/residual.json#2/all/terms` |
| The highest RDM rank, order 1 | 4 | `census/residual.json#1/all/rank` |
| Order 2 | 5 | `census/residual.json#2/all/rank` |
| Order-2 terms that scale as N⁶ | 82 | `cost/model.json#2/degrees/6` |
| As N⁵ | 3,530 | `cost/model.json#2/degrees/5` |
| Order-2 pairwise products, term by term, g as B Bᵀ | 326,819 | `cost/model.json#2/intermediates/products` |
| With equal partial products made once | 95,790 | `cost/model.json#2/intermediates/distinct_products` |
| `contracted.py`'s regrouped products an evaluation, g whole, orders 0 to 2 | 54,459 | `cost/model.json#2/regrouped/every` |
| The same through order 1 | 1,812 | `cost/model.json#1/regrouped/every` |

The leading powers, nc² nv⁴ at order 1 and nc³ nv³ at order 2, are CCSD's
N⁶. **The first cost of a port is not the leading term but the number of
products**: tens of thousands of small ones an evaluation at order 2. On
the CPU, at the sizes the prototype runs, the contracted order-2 residual
is slower than the determinant one wherever there are active orbitals
(#5821's README row has the seconds). Whether a card carries that many is
not known, and the port measures it before it builds the solver.

**The RDMs.** Γ is the normal-ordered RDM of the active space.

| Needs | Terms | Read from |
|---|---:|---|
| Γ4 in the residual, order 1 | 18 | `cost/model.json#1/ranks/all/4` |
| Order 2 | 1,646 | `cost/model.json#2/ranks/all/4` |
| Γ5, order 2 | 60 | `cost/model.json#2/ranks/all/5` |
| of them in `Sr` | 30 | `cost/model.json#2/ranks/Sr/5` |
| and in `Si` | 30 | `cost/model.json#2/ranks/Si/5` |

- `fb-ci` has what the metric reads (dm1 to dm3) and, for order 1, the six
  Γ4 terms with an all-active g (its f3ca and f3ac).
- **It lacks**, for order 1, Γ4 against a g with one or two core or virtual
  labels and a three-body active operator on a CI vector, H_eff's.
- **It lacks**, for order 2, Γ4 and Γ5 against products with amplitudes in
  them, new at every iteration, and a four-body operator on a CI vector.
- No term needs Γ6, and none needs Γ4 or Γ5 whole: contracted first, six
  active labels are the most any term leaves. Holding both whole is still
  the simplest first port, for as long as they fit, and is what the port
  issues ask for; the contracted forms are for larger active spaces.

## What missed its bar

| | Value | Read from |
|---|---|---|
| **#5823**: the order-1 residual's measured exponent in nv, asked within 0.5 of the leading power | 0.27 | `cost/time.json#slopes/water/seconds` |
| the leading power | 4 | `cost/time.json#slopes/water/leading_power` |
| the exponent of the counted multiplications | 2.40 | `cost/time.json#slopes/water/multiplications` |

- **#5823 is not met.** Up to 18 virtuals the time is a fixed cost for each
  product, and even the multiplication count is not yet near its limit.
  The cost model is checked term by term against the lists' values; its
  prediction of a time at a real size is not.
- **#5812, order 0 at `h2o_631g_cas22`** meets its bar only on another
  scale. Five of the eleven classes vanish there, being the CASSCF's
  orbital gradient, so their miss is taken of the one-electron part's norm
  and not of the class's own. The other six at order 0, all eleven at order
  1 and every random case keep the issue's scale.

## What is not settled

- **Nothing outside this directory confirms a number.** The correctness
  rests on exact limits (CCSD at a one-CSF reference, FCI for two electrons
  or two holes) and on the determinant and the contracted layers agreeing.
  No other icMRCCSD program was run and no published energy compared:
  #5803, which would have transcribed some, was closed unbuilt. The two
  layers share one note, so an error in the definition would be in both.
- **Small cases only.** Bases of 6-31G size, at most six active orbitals
  and at most 3e5 determinants; the contracted layer has run on at most
  four active orbitals. Nothing here shows a triple-zeta basis, a 3d metal
  or an active space of eight.
- **`h2o_631g_cas44` is a saddle of the CASSCF**, not its minimum. The
  water stretch at 1.0 is the same molecule at a lower solution:

  | | Value | Read from |
  |---|---:|---|
  | E_ref of the saddle less that solution's | 0.050 | less(`truncation/h2o_631g_cas44.json#e_ref`; `truncation/water_sym_1.0.json#e_ref`) |

  It is a valid point for the identities and the truncation, and says
  nothing of water's own error.
- **The third commutator** was only run in determinants. The note's bound
  gives it Γ6 in `Sr` and `Si`, its lists are not generated, and which
  classes of it matter is not known.
- **The recommended order and cut together were held to the exact order at two
  points only**, in milestone 127: water in CAS(4,4) near its equilibrium and
  stretched, at the CASSCF's minimum. With the one cut on both sides order (2,
  2) is within 1e-4 of the exact order at both
  ([`method.md`](../../dlpno/ic_mr_ccsd/notes/method.md), "Results"). The eight
  cases of "The order" are at the old cut, and **the curves of "How good it is"
  were run with neither**: no error against FCI is known for the pair.
- **The kinks remain**, and with them the choice of η: one curve decided it.
  Milestone 127's two curves, a twisted and a stretched double bond in CAS(2,2),
  keep the same functions at every point, so they say nothing of it.
- **The chosen cut has run in the contracted layer**, which milestone 127
  settled: its dense method is `contracted.py`'s residual with the shifted,
  absolute cut in place of the plain one, equal to determinants on the same two
  points and run up to butadiene in cc-pVDZ and CAS(4,4). `contracted.py` by
  itself still takes the plain, relative one.
- **Singlets, one state, the energy.** No open shell, no several states, no
  triples, no gradient. No intruder was looked for; the pole of "The cut"
  was met on a benchmark curve.
- **Convergence is only as tested.** `h2o_631g_cas44_random` does not
  converge at its own c, which is no CAS root; it does once c relaxes.

## The port

Issues of their own, by title, each with the numbers of this list it waits
on. [`design.md`](design.md) is the text the first one lands. The twelfth is
the measurement on a card, before the solver. The last is no part of the
port: it is what a tighter bar than 1e-4 needs first.

1. icmrccsd: docs/ic_mr_ccsd.md, the design page, and its register rows (ready)
2. icMRCCSD references: the determinant oracle and each equation at random inputs (ready)
3. icMRCCSD references: the converged cases (waits on 2)
4. icMRCCSD terms: the spin-free algebra and the term lists under tools/emit (waits on 2)
5. icMRCCSD terms: the committed contraction plan (waits on 4)
6. recipes: the permute and the contraction at rank 10 (ready)
7. ci rdm: the normal-ordered RDMs of one vector, Γ1 to Γ5 (ready)
8. ci: an active operator of one to four bodies on a CI vector (ready)
9. icmrccsd plan: the reader and the executor (waits on 1, 5, 6)
10. icmrccsd blocks: h and g from (h, B), and the walk over what is not held (waits on 9)
11. icmrccsd basis: the metric's cut, X and the maps (waits on 9)
12. experimental: the icMRCCSD order-2 residual's time on a card (waits on 7, 10)
13. icmrccsd solve: the amplitudes and the relaxed reference (waits on 3, 8, 11, 12)
14. icmrccsd state: the body of `[icmrccsd]`, its frozen core, layout and refusals (waits on 13)
15. steps: `[icmrccsd]`, the relaxed icMRCCSD energy from a config (waits on 14)
16. experimental/ic_mr_ccsd: the residual's third commutator, which part of it matters (ready)
