# `step_virtuals`: the NEVPT2 energy over fewer virtual orbitals

**The canonical cut does not hold the gap.** Leaving the highest 5 % of the
canonical virtuals out of every class (#7702) moves the QD-NEVPT2 gap by
1.1 to 19.5 meV on the three stand-ins, against a bar of 1 meV, and saves
11 % of the class walks forward on the largest.

| Question | Verdict |
|---|---|
| The canonical cut, as a speed lever | No port. The smallest cut run, 5 %, already misses 1 meV on every stand-in: +19.5 meV on PSB3, +1.1 on decapentaene, −2.2 on the L-RSB geometry at CAS(10,10) |
| The largest k that holds the gap to 1 meV | None on all three. The one row inside the bar, 30 % on the L-RSB geometry (−0.20 meV), is where the error changes sign between −4.1 meV at 20 % and +3.7 at 40 % |
| What it would save | 11 % of the walks forward at 5 %, 19 % at 10 %, 62 % at 40 %, on the L-RSB geometry. At the GH200 step's shares, computed: 2.1 %, 3.8 % and 12.4 % of the step |
| A cut below 5 % | Not settled here, and small: under 11 % of the walks. Runs at k = 1 to 20 would settle it |

Every energy, class and second is in [`tables.md`](tables.md). Every run is
one card's, the RX 9060 XT (gfx1200, HIP), under its lock, one run each, the
release binary at e30e0c360, the cuts' with `virtuals.patch` on it. CUDA was
not run.

## The cut

- **`[nevpt2] cut_virtuals = k`** is the patch's switch, 0 by default. It is
  the frozen core's mirror: the virtuals are canonicalized whole over the
  state-averaged Fock, and the k highest are then left out of the MO blocks,
  of ε and of `h1e_v_sr` and `h1e_v_sir`. The reference, F^I and the Fock are
  untouched, so k = 0 is today's run and no cut canonicalizes again.
- **It is the energy's alone.** Setup refuses it beside `[gradient]`,
  `[hessian]`, `[cubic]`, `[nac]` or `load = true`.
- **`state/virtuals.rs` holds the choice**, `VirtualCut`, applied between the
  canonicalization and the slices. Another cut is another variant, which
  leaves its kept virtuals in the same leading columns.

## What ran

- **One reference a system.** The CASSCF of `../step_redundancy`'s
  `converged` run was solved once on this card (7, 6 and 8 macro iterations
  and 139, 113 and 338 J/K passes on PSB3, decapentaene and the L-RSB
  geometry), and every energy loads its orbitals and CI vectors. An energy
  run builds the SCF and B again and has no macro iteration and no Z-vector.
  The binary counts no launches.
- **The carried step's `[nevpt2]`** at x0, with no gradient and no coupling:
  PC-QD-NEVPT2, state-specific perturbers, all-electron, cc-pVDZ and
  cc-pVDZ-JKFIT.
- **k** is 0, 5, 10, 20, 30 and 40 % of the virtuals, rounded, beside one run
  of the unpatched binary.

## The error

The gap between QD states 0 and 1 against k = 0, and state 0's energy:

| Left out | PSB3 (99 virtuals): k | Δgap, meV | ΔE0, mhartree | Decapentaene (159): k | Δgap, meV | ΔE0, mhartree | L-RSB, CAS(10,10) (432): k | Δgap, meV | ΔE0, mhartree |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 % | 5 | +19.51 | +23.8 | 8 | +1.12 | +27.8 | 22 | −2.17 | +93.0 |
| 10 % | 10 | +43.18 | +48.6 | 16 | +2.18 | +61.6 | 43 | −4.29 | +179.5 |
| 20 % | 20 | +91.17 | +96.2 | 32 | +9.99 | +131.3 | 86 | −4.10 | +347.6 |
| 30 % | 30 | +94.00 | +141.3 | 48 | +30.26 | +206.4 | 130 | −0.20 | +549.6 |
| 40 % | 40 | +125.33 | +194.3 | 64 | +43.36 | +294.5 | 173 | +3.73 | +799.5 |

- **The states' energies lose 24 to 93 mhartree at 5 %**, and the gap keeps
  only what does not cancel. The frozen core moves the energies by 15 to
  66 mhartree and the gap by 0.4 to 0.9 meV, on a GH200 at the next geometry
  ([`../step_frozen_core/`](../step_frozen_core/README.md)): its error
  cancels better.
- **Most of the loss is Sijrs**, the class with two core and two virtual
  indices: 74 to 92 % of it at 5 %. It is the same for every root, so it
  leaves the gap alone.
- **What moves the gap differs by system.** On PSB3 and decapentaene it is
  the roots' own energies: root 1 loses more than root 0, in Srsi, and on
  PSB3 as much again in Srs. On the L-RSB geometry it is H_eff's
  off-diagonal element, which shrinks from 11.03 to 10.85 mhartree at 5 % and 10.35 at 40 %, against a
  roots' difference that grows the other way. The two cancel near 30 %.
- **PSB3 is the hard case.** Its geometry is a QD intersection, with a gap of
  8.6e-6 hartree at k = 0, and root 1 loses 0.73 mhartree more than root 0
  at 5 %. That opens the gap by nearly its whole size. The gap to state 2
  stays within 1 meV through 10 %.
- **The highest canonical virtuals are not the least correlating ones.** The
  loss at 5 % is 2 to 3 % of the correlation energy and grows nearly in
  proportion to k.

## The cost

The walks forward are the `couplings` scope less the transition RDMs inside
it, seconds on this card:

| Left out | PSB3 | Decapentaene | L-RSB, CAS(10,10) | of k = 0 | Slabs on L-RSB | The L-RSB run |
|---:|---:|---:|---:|---:|---:|---:|
| 0 % | 0.42 | 3.01 | 69.9 | 100 % | 130 | 97.8 |
| 5 % | 0.43 | 2.89 | 62.5 | 89 % | 108 | 90.1 |
| 10 % | 0.37 | 2.79 | 56.7 | 81 % | 102 | 84.2 |
| 20 % | 0.36 | 2.60 | 45.6 | 65 % | 88 | 73.0 |
| 30 % | 0.30 | 2.40 | 35.4 | 51 % | 72 | 62.8 |
| 40 % | 0.25 | 2.26 | 26.6 | 38 % | 64 | 53.5 |

- **On the L-RSB geometry the walks fall nearly as the square of the kept
  virtuals.** Their time is the slabs, 53 of 70 s, nearly all of it the fetch
  of B's streamed rows, and the largest class, Sijrs, has two virtual indices.
- **The metric solves do not move** (28 calls, 1.8 s on the two CAS(10,10)
  systems): they are over the active space. They are most of
  decapentaene's walk, so it gains 25 % at 40 %.
- **The plan's peak falls by 1 %** at 40 % on the L-RSB geometry, 6.35 to
  6.28 GiB.
- **As a share of the target step, computed:** the class walks backwards are
  20.0 % of the GH200's 51.0 s step
  ([`../step_redundancy/`](../step_redundancy/README.md)). If they shrink as
  the walks forward do here, a cut saves 0.2 × (11, 19, 35, 49, 62 %) of it:
  2.1, 3.8, 7.0, 9.9 and 12.4 %. The walks backwards were not run, and their
  mix of bus and kernel on a GH200 is another one.

## What a gradient would need

Nothing here is built. It is the frozen core's response, mirrored
(`docs/nevpt2_gradient.md`, "Frozen core"):

- the walk's bars land at the kept virtuals' offsets, the dropped columns'
  bars zero, and h̄, Λ, X, A and ε stay the whole frame's;
- z^c covers the kept–dropped pairs, whose rotation moves an orbital into or
  out of the classes: z_ab = −A_ab / (2 (ε_a − ε_b)) with A ≠ 0;
- **that denominator is the edge's gap, and it is small.** At the 15 cuts run
  it is 0.0016 to 0.061 hartree. A frozen core's edge lies between
  the 1s and the valence orbitals; this one lies inside a dense band, so the
  multiplier can blow up, and a trajectory at fixed k jumps where a kept and
  a dropped virtual cross.

## Acceptance

| Line | Result |
|---|---|
| At k = 0 the patched energies are the unpatched run's within 1e-12 hartree | Pass: 8.5e-14 on PSB3, 0 on decapentaene, 2.3e-13 on the L-RSB geometry; every class within 1.6e-14 |
| The table is present for every k and stand-in | Pass: 18 runs |

Two checks of the cut itself hold in every run: Si and Sij, which have no
virtual index, move by at most 9.1e-15 hartree, and no class gains energy.

## Running it

After the CMake build, the unpatched binary is built first, then the patched
one beside it:

```bash
FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked \
  --target-dir target/hip -p fb-steps --bin fbf
cp target/hip/release/fbf /tmp/fbf-base
git apply experimental/step_virtuals/virtuals.patch
FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked \
  --target-dir target/hip -p fb-steps --bin fbf
mv target/hip/release/fbf target/hip/release/fbf-virtuals
mv /tmp/fbf-base target/hip/release/fbf
git apply -R experimental/step_virtuals/virtuals.patch
cd experimental/step_virtuals
python3 virtuals.py run --system psb3            # and decapentaene
python3 virtuals.py run --system lrsb-cas10 --timeout 1200 \
  --lrsb ../../.temp/nevpt2/rsb/sim
python3 virtuals.py read --system psb3           # into virtuals.json, each
python3 virtuals.py page                         # tables.md
```

`run` takes the card's lock itself, one hold a run, so never wrap it.
