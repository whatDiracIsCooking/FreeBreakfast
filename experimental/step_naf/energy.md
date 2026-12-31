# The NEVPT2 energy over natural auxiliary functions

**A threshold of 1e-3 holds the energy and keeps about half of JKFIT.** On the
three stand-ins it moves the QD-NEVPT2 gap by at most 0.063 meV over JKFIT
(0.081 over acCD), against a bar of 1 meV, and each state by at most 0.065
mhartree, against 0.1. On the L-RSB geometry the class walks forward take 38 % less time, 35 % with the
projection's own cost counted.

Every number is one card's, the RX 9060 XT (gfx1200, HIP), under its lock, one
run each, release binaries. CUDA was not run. Every energy, class and second
is in [`energy_tables.md`](energy_tables.md).

## The projection

- **`[nevpt2] naf_threshold = t`** is [`naf.patch`](naf.patch)'s switch,
  absent by default. The step forms W from its own B over the pairs the
  classes read, as [`README.md`](README.md) defines it, diagonalizes it, and
  replaces each block by VᵀB over the functions with an eigenvalue of at
  least t hartree. The walks then run at the smaller count.
- **t = 0 keeps every function** and still rotates by all of W's
  eigenvectors, so its run tests the projection.
- **What stays whole:** the CASSCF, every J and K, F^I, and the active
  integrals `h2e`. Those are the active Hamiltonian that the CI vectors and
  the four-body intermediates are made with. Every perturber integral, the
  Σ_b (rb|ba) taken off `h1e_v_sr` included, is over the projected B.
- **It is the energy's alone.** Setup refuses it beside `[gradient]`,
  `[hessian]`, `[cubic]`, `[nac]` or `load = true`.

## What ran

- **The carried step's `[nevpt2]`** at x0, with no gradient and no coupling:
  PC-QD-NEVPT2, state-specific perturbers, all-electron, cc-pVDZ.
- **One reference a system and a set.** The CASSCF was converged once over
  each fitting set, and every threshold loads it: 7, 6 and 8 macro iterations
  and 139, 113 and 338 J/K passes on PSB3, decapentaene and the L-RSB
  geometry, the same over either set. An energy run has no macro iteration
  and no Z-vector. The binary counts no launches.
- **A row's reference** is the unpatched binary's run over the same set.
- **The commits:** the JKFIT CASSCFs are at e30e0c360 and every other run at
  78a6aa877, whose crates are the same.

## The error

The change against the whole set: the gap between QD states 0 and 1, and the
state that moves most:

| Set | Threshold | PSB3: Δgap, meV | ΔE, mhartree | Decapentaene: Δgap, meV | ΔE, mhartree | L-RSB geometry: Δgap, meV | ΔE, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|
| JKFIT | 1e-5 | +0.001 | +0.0000 | +0.0004 | +0.0000 | +0.0001 | -0.0001 |
| JKFIT | 1e-4 | -0.001 | +0.0007 | -0.002 | +0.0008 | +0.003 | +0.0007 |
| JKFIT | 1e-3 | +0.040 | -0.0064 | -0.062 | -0.0036 | +0.011 | -0.0650 |
| JKFIT | 1e-2 | +0.687 | -0.3383 | -3.130 | -0.2832 | +0.873 | -2.3531 |
| acCD 1e-4 | 1e-5 | +0.001 | -0.0000 | +0.0001 | +0.0000 | -0.0001 | -0.0001 |
| acCD 1e-4 | 1e-4 | -0.0005 | +0.0009 | -0.0001 | +0.0016 | +0.001 | +0.0023 |
| acCD 1e-4 | 1e-3 | +0.037 | +0.0045 | -0.081 | +0.0072 | -0.004 | -0.0508 |
| acCD 1e-4 | 1e-2 | +0.860 | -0.3081 | -2.771 | -0.2513 | +0.788 | -2.2526 |

- **1e-2 fails.** Every system misses the state bar, by up to 2.4 mhartree.
  Decapentaene's gap moves by 3.1 meV and PSB3's to state 2 by 1.8; the
  L-RSB geometry's stays inside 1 meV.
- **1e-3 passes on all three, over both sets.** PSB3's gap to state 2 moves by
  at most 0.025 meV.
- **The state bar has little room at 1e-3 on the L-RSB geometry**, 0.065 of
  0.1 mhartree. The error grows with the molecule there: PSB3 and decapentaene
  are at 0.004 to 0.007. 1e-4 is within 0.003 mhartree and 0.004 meV
  everywhere.
- **The gap keeps only what does not cancel.** Sijrs is the same for every
  root, and with Srsi it is most of the L-RSB geometry's error at 1e-3.
- **The error is not one-signed**: Sijrs loses energy at 1e-4 and gains it at
  1e-3 there, so one threshold's error does not give another's.

## The cost

On the L-RSB geometry, CAS(10,10), in seconds. The walks forward are the
`couplings` scope less the transition RDMs inside it:

| Set | Threshold | Kept | Walks forward | Block fetches: calls, s | Projection | Both, of the unpatched | The run |
|---|---:|---:|---:|---:|---:|---:|---:|
| JKFIT |  | unpatched | 69.4 | 550, 52.3 |  | 100 % | 96.9 |
| JKFIT | 0 | 2578 (100.0 %) | 69.7 | 550, 52.6 | 2.8 | 105 % | 100.5 |
| JKFIT | 1e-5 | 2111 (81.9 %) | 59.1 | 464, 43.1 | 2.6 | 89 % | 89.3 |
| JKFIT | 1e-4 | 1719 (66.7 %) | 50.6 | 370, 35.3 | 2.3 | 76 % | 80.5 |
| JKFIT | 1e-3 | 1336 (51.8 %) | 42.7 | 402, 29.4 | 2.1 | 65 % | 72.5 |
| JKFIT | 1e-2 | 910 (35.3 %) | 33.3 | 316, 20.7 | 1.9 | 51 % | 62.6 |
| acCD 1e-4 |  | unpatched | 59.5 | 464, 43.5 |  | 100 % | 86.3 |
| acCD 1e-4 | 0 | 2109 (100.0 %) | 59.3 | 464, 43.3 | 1.9 | 103 % | 88.0 |
| acCD 1e-4 | 1e-5 | 2062 (97.8 %) | 58.3 | 464, 42.5 | 1.9 | 101 % | 87.4 |
| acCD 1e-4 | 1e-4 | 1744 (82.7 %) | 51.2 | 370, 35.8 | 1.7 | 89 % | 79.8 |
| acCD 1e-4 | 1e-3 | 1352 (64.1 %) | 43.0 | 398, 29.6 | 1.6 | 75 % | 71.5 |
| acCD 1e-4 | 1e-2 | 923 (43.8 %) | 33.5 | 316, 21.0 | 1.3 | 59 % | 61.6 |

- **The walks fall nearly with the count.** Most of their time is the slabs,
  nearly all of it inside the fetches of B's streamed rows, and a slab's host
  time includes its wait for the kernels before it.
- **The projection costs 2.1 s at 1e-3 over JKFIT:** 0.76 s for W, 0.53 s for
  its eigensolve and 0.84 s for the products. W and the products each stream
  the core–virtual block once more. It is made once a run, on orbitals every
  root shares.
- **The small systems gain little.** At 1e-3 over JKFIT, PSB3's walks and
  projection take 0.39 s against the walks' 0.39, and decapentaene's
  2.84 against 3.00: metric solves over the active space, which do not
  move, are most of decapentaene's.
- **The plan's peak grows,** from 6.35 to 6.56 GiB, by W and its eigensolve's
  work. The count kept is not known when the plan is made, so no tenant
  shrinks.
- **acCD 1e-4 adds nothing to it.** From either set 1e-3 ends at the same
  walk, 42.7 s from JKFIT and 43.0 s from acCD, at the same error. acCD on
  its own saves 14 % of the walks, and moves the L-RSB geometry's states by
  1.6 mhartree and its gap by 0.40 meV against JKFIT.
- **As a share of the target step, computed:** the class walks backwards are
  20.0 % of the GH200's 51.0 s step
  ([`../step_redundancy/`](../step_redundancy/README.md)). If they shrink as
  the walks forward do here, 1e-3 saves 7.7 % of it and 1e-4 5.4 %, or 7.1 %
  and 4.7 % with the projection at this card's ratio to the walks. The walks
  backwards were not run.

## What a gradient would add

Nothing here is built or checked.

- **The response is closed-form.** The energy does not move under a rotation
  inside the kept functions, only under one between a kept k and a dropped d.
  With Λ̃ the walks' bar on the projected B, M_dk = Σ_pq (V_dᵀB)_pq Λ̃_k,pq,
  and z_dk = M_dk / (w_k − w_d). The bar on the whole B is then V Λ̃ plus
  (V_d z V_kᵀ + its transpose) B, with W's weights on the pairs. No iterative
  solve and no Z-vector is added.
- **Its cost is about the projection's again,** computed: M is one pass over
  the blocks and the second term another, each streaming the core–virtual
  block, and both read B's dropped rows, which the energy discards. Λ
  is over the whole set again after it, so the derivative pass saves nothing.
- **The denominator is small.** W's spectrum has 383 eigenvalues between 1e-4
  and 1e-3 on the L-RSB geometry, a mean spacing near 1e-3 of about 6e-6
  hartree, computed. A cut inside that band can make z large.
- **A fixed threshold is not smooth.** A function crossing it changes the
  energy by about 2e-7 hartree, the mean between those two rows, computed. A
  trajectory would fix the count instead, and still meets crossings at the
  edge.

## Acceptance

| Line | Result |
|---|---|
| With every function kept the patched energies are the unpatched run's within 1e-10 hartree | Pass: at most 1.7e-13 on the QD energies and 2.8e-14 on a class, over three systems and two sets |
| The table is present | Pass: 36 runs, five thresholds and the unpatched binary a set and a system |

One more check: the counts kept are the host's of [`tables.md`](tables.md) in
all 24 rows with a threshold, made there from PySCF's integrals.

## Verdict

| Question | Verdict |
|---|---|
| The threshold that holds the gap to 1 meV and each state to 0.1 mhartree | 1e-3, at 52 to 53 % of JKFIT: at most 0.063 meV and 0.065 mhartree. 1e-2 misses both |
| The energy at 1e-3 over JKFIT | Port: 35 % off the L-RSB geometry's walks forward, projection included. 1e-4 is the cautious setting: 24 % off, and 0.001 mhartree |
| On top of acCD 1e-4 | No port for the walks: the same 43 s and the same error as from JKFIT |
| The carried step | Not settled here: it needs the gradient's response. At most about 7 % of the GH200's step, computed. A gradient on decapentaene against finite differences would settle the response, and a `cold` run of the L-RSB geometry the saving |

## Running it

After the CMake build, the unpatched binary is built first, then the patched
one beside it:

```bash
FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked \
  --target-dir target/hip -p fb-steps --bin fbf
cp target/hip/release/fbf /tmp/fbf-base
git apply experimental/step_naf/naf.patch
FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked \
  --target-dir target/hip -p fb-steps --bin fbf
mv target/hip/release/fbf target/hip/release/fbf-naf
mv /tmp/fbf-base target/hip/release/fbf
git apply -R experimental/step_naf/naf.patch
cd experimental/step_naf
A=../step_aux/sets/cc-pVDZ-accd-4.json           # aux.py sets
python3 energy.py run --system psb3 --accd $A    # and decapentaene
python3 energy.py run --system lrsb-cas10 --accd $A --timeout 900 \
  --lrsb ../../.temp/nevpt2/rsb/sim
python3 energy.py read --system psb3             # into energy.json, each
python3 energy.py page                           # energy_tables.md
```

`run` takes the card's lock itself, one hold a run, so never wrap it.
