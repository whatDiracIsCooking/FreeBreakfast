# `step_naf`: natural auxiliary functions for the perturbation theory, counted

**A threshold of 1e-3 keeps half of JKFIT and holds the energy.** On the L-RSB
geometry, over the pairs the NEVPT2 classes read, it keeps 51.8 % of
cc-pVDZ-JKFIT's functions and 64.1 % of the acCD 1e-4 set's. At 1e-4 JKFIT
keeps 66.7 % and acCD 82.7 %. Over every orbital pair no threshold of 1e-3 or
tighter gets under 70 %.

This page counts functions, on the host. What dropping them does to the
NEVPT2 energy and its time is [`energy.md`](energy.md) (#7706): at 1e-3 the
gap moves by at most 0.063 meV and each state by at most 0.065 mhartree over
JKFIT, and the class walks forward take 35 % less time, the projection included.

## What is counted

- **B** is the fitted tensor, (pq|rs) = Σ_Q B^Q_pq B^Q_rs, over the CASSCF's
  orbitals.
- **W_PQ = Σ_pq B^P_pq B^Q_pq**, Kállay's matrix. Its eigenvectors are the
  natural auxiliary functions, and its eigenvalues are in hartree.
- **The threshold is absolute.** A function is kept where its eigenvalue of W
  is at least the threshold. It is not scaled by the largest eigenvalue, the
  trace or the molecule's size.
- **The sum takes both orders of a pair**, pq and qp. Counting each block the
  step holds once instead (core–virtual but not virtual–core) keeps less, 46.9 %
  and 58.1 % at 1e-3 on the L-RSB geometry. The verdict is the same.
- **The discarded weight** is the sum of the dropped eigenvalues.

Two pair choices:

- **Every pair**, core–core and virtual–virtual included.
- **The pairs the classes read:** active–active, core–active, active–virtual
  and core–virtual, the blocks of B the step holds
  ([`docs/nevpt2.md`](../../docs/nevpt2.md), "Orbitals, pairs and conventions").
  Every class together reads all four, so this is one projection for the whole
  perturbation theory.

## What ran

On the host, with no card: PySCF 2.14.0's integrals and numpy, one process, 6
threads, 163 s, 4.9 GiB at its peak.

- **PSB3, decapentaene and the L-RSB geometry at CAS(10,10)** take the
  `converged` runs of [`../step_redundancy/`](../step_redundancy/workstation.md)'s
  last round, at f1f255547 (the L-RSB one with its `scopes_5410.patch`).
- **Full L-RSB, CAS(12,12),** takes its own energy run's orbitals, at 813618cf5.
- **All four CASSCFs were made over JKFIT**, and the acCD rows use the same
  orbitals.
- **The acCD set** is [`../step_aux/`](../step_aux/README.md)'s, `fbf-accd` at
  1e-4 for both thresholds.
- **The orbitals fit the integrals:** CᵀSC is 1 within 2.7e-10 on all four,
  over the tree's own cc-pVDZ document.

## The counts

Functions kept, and their share, over the pairs the classes read:

| System | Set | Functions | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---:|---:|---:|---:|---:|
| PSB3 CAS(6,6) | JKFIT | 604 | 218 (36.1 %) | 316 (52.3 %) | 396 (65.6 %) | 486 (80.5 %) |
| | acCD 1e-4 | 501 | 222 (44.3 %) | 320 (63.9 %) | 408 (81.4 %) | 481 (96.0 %) |
| Decapentaene CAS(10,10) | JKFIT | 976 | 358 (36.7 %) | 519 (53.2 %) | 650 (66.6 %) | 793 (81.2 %) |
| | acCD 1e-4 | 808 | 368 (45.5 %) | 524 (64.9 %) | 666 (82.4 %) | 781 (96.7 %) |
| The L-RSB geometry, CAS(10,10) | JKFIT | 2578 | 910 (35.3 %) | 1336 (51.8 %) | 1719 (66.7 %) | 2111 (81.9 %) |
| | acCD 1e-4 | 2109 | 923 (43.8 %) | 1352 (64.1 %) | 1744 (82.7 %) | 2062 (97.8 %) |
| Full L-RSB, CAS(12,12) | JKFIT | 2578 | 913 (35.4 %) | 1341 (52.0 %) | 1725 (66.9 %) | 2115 (82.0 %) |
| | acCD 1e-4 | 2109 | 927 (44.0 %) | 1359 (64.4 %) | 1750 (83.0 %) | 2065 (97.9 %) |

Over every pair, on the L-RSB geometry (full L-RSB's counts are equal):

| Set | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---:|---:|---:|---:|
| JKFIT | 1721 (66.8 %) | 2221 (86.2 %) | 2426 (94.1 %) | 2450 (95.0 %) |
| acCD 1e-4 | 1835 (87.0 %) | 2108 (100.0 %) | 2109 (100.0 %) | 2109 (100.0 %) |

- **The two sets end at nearly the same number of functions** at 1e-2 to 1e-4,
  within about 3 %. A smaller set to start from leaves less to drop, so the two
  savings do not multiply: at 1e-3, 1336 from JKFIT against 1352 from acCD.
- **The share hardly depends on the system.** At 1e-3 it is 51.8 to 53.2 % on
  JKFIT and 63.9 to 64.9 % on acCD. PSB3 and decapentaene stand in for L-RSB's
  count.
- **The virtual–virtual and core–core pairs are what hold the rest.** They
  carry 80 % of W's trace on the L-RSB geometry. The Fock matrices still read
  them, so J and K keep the whole set.

## What is dropped

Over the pairs the classes read, on the L-RSB geometry:

| | Set | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---:|---:|---:|---:|
| Discarded weight, of a trace of 135 | JKFIT | 1.9 | 1.7e-1 | 1.6e-2 | 1.2e-3 |
| | acCD 1e-4 | 1.9 | 1.7e-1 | 1.3e-2 | 3.4e-4 |
| Largest error of one integral, hartree | JKFIT | 2.8e-4 | 5.4e-5 | 5.4e-6 | 4.0e-7 |
| | acCD 1e-4 | 3.8e-4 | 3.7e-5 | 6.4e-6 | 3.6e-7 |

The largest error is exact, not a bound. The error matrix is positive
semidefinite, so its largest element is on its diagonal, (pq|pq), and every
such element was evaluated. The energy's error sums many integrals and does
not follow from it.

## One projection for each class

Every class but Sir reads one or two of the four blocks, so its own projection
can be smaller. On the
L-RSB geometry at 1e-3, over JKFIT: Srs 14.7 %, Sr 14.8 %, Sij 3.7 %, Si
4.2 %, but Sijrs 48.9 %, Sijr 49.0 % and Srsi 51.7 %. The three that read
core–virtual pairs gain almost nothing on the shared 51.8 %. On that geometry
Srsi and Sijrs are 319 of the 365 s of the walks backwards on the gfx1200
([`../step_efficiency/`](../step_efficiency/README.md)). Sir reads all
four blocks. The other classes' and sets' rows are in [`tables.md`](tables.md).

## What it could save

**From the class walks backwards, at most 9.6 % of the target card's step at
1e-3 over JKFIT, computed:** those walks are 20.0 % of a GH200's step
([`../step_redundancy/`](../step_redundancy/README.md), "The measured state"),
and 48.2 % of the functions are gone. At 1e-4 it is 6.7 %. Both suppose
every second of those walks scales with the number of functions, which is the
most that can be saved there. The forward walks, the projection's own cost and
the response a gradient would need are left out. [`energy.md`](energy.md)
times the forward walks on a card.

## Checks

- **With every function kept, B comes back.** ‖B V Vᵀ - B‖ is at most 0.31 of
  n · ε · ‖B‖ (Frobenius norms, n the number of functions) in all 16 rows: four
  systems, two sets, two pair choices.
- **The discarded weight was computed twice,** from the eigenvalues and from
  B's own rows. The two agree within 1e-13 hartree.

## Verdict

| Question | Verdict |
|---|---|
| Does the count pass the 70 % bar? | Yes: 51.8 % (JKFIT) and 64.1 % (acCD 1e-4) at 1e-3, and 66.7 % (JKFIT) at 1e-4 |
| Over every pair | No port: 86.2 % at 1e-3 over JKFIT, and all but one function over acCD |
| Over the pairs the classes read | Port of the energy at 1e-3 over JKFIT; the carried step needs the gradient's response ([`energy.md`](energy.md)) |
| On top of acCD 1e-4 rather than JKFIT | No port for the walks: both end at about 1340 functions at 1e-3, at the same time and the same error |
| One projection for each class | No port: the classes with core–virtual pairs, where the L-RSB geometry's walks spend most of their time, keep within 3 points of the shared one's 51.8 % |

## Running it

```bash
python3 ../step_aux/aux.py sets      # the acCD set; needs fbf-accd built
uv run --group tools python naf.py count --runs $RUNS --lrsb $ENERGY \
    --accd ../step_aux/sets/cc-pVDZ-accd-4.json
uv run --group tools python naf.py page
```

`$RUNS` holds `psb3/`, `decapentaene/` and `lrsb-cas10/`, each with a
`converged` run, and `$ENERGY` is full L-RSB's energy run. `count` writes
`naf.json` and `page` writes `tables.md` from it. `naf.json` has both sets'
sha256.
