# `step_virtuals`: the NEVPT2 energy over fewer virtual orbitals

**Neither cut holds the gap on all three stand-ins.** Leaving 5 % of the
virtuals out of every class moves the QD-NEVPT2 gap by 1.1 to 19.5 meV when
they are the highest canonical ones (#7702), and by 0.8 to 6.0 meV when they
are the least occupied natural ones (#7703), against a bar of 1 meV. The
natural cut loses 10 to 17 times less energy there, but what it loses does
not cancel between the states. Either saves about 11 % of the class walks
forward on the largest system.

| Question | Verdict |
|---|---|
| The canonical cut, as a speed lever | No port. The smallest cut run, 5 %, already misses 1 meV on every stand-in: +19.5 meV on PSB3, +1.1 on decapentaene, −2.2 on the L-RSB geometry at CAS(10,10) |
| The natural cut, as a speed lever | No port. At 5 % it holds 1 meV on decapentaene alone (+0.83 meV); PSB3 is +6.0 and the L-RSB geometry +2.6 |
| The largest k that holds the gap to 1 meV | Canonical: none on all three. The one row inside the bar, 30 % on the L-RSB geometry (−0.20 meV), is where the error changes sign between −4.1 meV at 20 % and +3.7 at 40 %. Natural: 5 % on decapentaene (k = 8), none on the other two |
| Whether the difference is worth a response | No. The natural cut's rotation needs a response of its own, an MP2-like reverse pass a gradient (below), for 2.1 % of the step at 5 %, computed, less that pass, and one stand-in of three holds the bar |
| What either would save | 11 % of the walks forward at 5 %, 19 % at 10 %, 62 % at 40 %, on the L-RSB geometry. At the GH200 step's shares, computed: 2.1 %, 3.8 % and 12.4 % of the step |
| A cut below 5 % | Not settled here, and small: under 11 % of the walks. Runs at k = 1 to 20 would settle it |
| A density that sees the one-virtual classes | Not settled here. They hold most of the natural cut's error in the gap. The same runs over such a density would settle it |

Every energy, class and second is in [`tables.md`](tables.md). Every run is
one card's, the RX 9060 XT (gfx1200, HIP), under its lock, one run each, the
release binary of e30e0c360's crates, the cuts' with `virtuals.patch` on it.
The canonical rows from 5 % on are #7702's runs, by the patch as it was
before the natural cut. This patch's canonical run at k = 0, from the same
start, agrees with that one's within 1e-13 hartree. CUDA was not run.

## The cut

- **`[nevpt2] cut_virtuals = k`** is the patch's switch, 0 by default. It is
  the frozen core's mirror: k virtuals are left out of the MO blocks, of ε
  and of `h1e_v_sr` and `h1e_v_sir`. The reference, F^I and the Fock are
  untouched, so k = 0 is today's run.
- **The canonical cut** (#7702) canonicalizes the virtuals whole over the
  state-averaged Fock and leaves the k highest out.
- **The natural cut** (#7703), `natural_virtuals = true`, leaves out the
  reference's last k virtuals and canonicalizes the kept ones among
  themselves. It is for an orbital file whose virtuals are natural orbitals
  by falling occupation, which `natural.py` writes.
- **It is the energy's alone.** Setup refuses it beside `[gradient]`,
  `[hessian]`, `[cubic]`, `[nac]` or `load = true`.
- **`state/virtuals.rs` holds the choice**, `VirtualCut`: the orbitals the
  canonicalization is over, all of them or the kept ones. Either way the kept
  virtuals end in the same leading columns.

## The natural virtuals

`natural.py` makes them on the host, from the converged CASSCF, with PySCF's
integrals over the tree's own cc-pVDZ and cc-pVDZ-JKFIT. They are the
eigenvectors of the virtual block of an MP2-like density,

```text
D_ab = 2 Σ_ijc w_i w_j t_ij^ac (2 t_ij^bc − t_ij^cb),   t_ij^ab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)
```

- **i and j** run over the core (w = 1) and the state-averaged active natural
  orbitals (w half the occupation), a, b and c over the virtuals.
- **One density for both states**, the state average's, so both are in the
  same space and the gap's error is no difference of two spaces.
- **A core or virtual ε is the state-averaged Fock's eigenvalue. An active
  one is its Koopmans ionization**, the generalized Fock matrix's diagonal
  over the occupation. The Fock's own diagonal puts the weakly occupied
  orbitals above the lowest virtual (by 0.10 hartree on PSB3, 0.18 on
  decapentaene), where t's denominator changes sign.
- **D sees pairs into two virtuals alone.** The classes with one virtual
  index are not in it; the error below is mostly theirs.
- **Its checks**: CᵀSC, the Fock's eigenvalues, the active 1-RDM and the
  CASSCF energy are the run's own within 1.3e-9 on every system
  ([`tables.md`](tables.md)). The L-RSB geometry takes 49 s on 6 threads and
  4.9 GiB of the host.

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

The gap between QD states 0 and 1, and state 0's energy, against the same
cut's run at k = 0:

| System | Left out | k | Canonical: Δgap, meV | Natural: Δgap, meV | Canonical: ΔE0, mhartree | Natural: ΔE0, mhartree |
|---|---:|---:|---:|---:|---:|---:|
| PSB3 (99 virtuals) | 5 % | 5 | +19.51 | +6.05 | +23.8 | +1.4 |
|  | 10 % | 10 | +43.18 | +14.84 | +48.6 | +3.8 |
|  | 20 % | 20 | +91.17 | +24.84 | +96.2 | +17.1 |
|  | 30 % | 30 | +94.00 | +28.76 | +141.3 | +37.7 |
|  | 40 % | 40 | +125.33 | +26.43 | +194.3 | +64.0 |
| Decapentaene (159) | 5 % | 8 | +1.12 | +0.83 | +27.8 | +2.8 |
|  | 10 % | 16 | +2.18 | +2.18 | +61.6 | +6.9 |
|  | 20 % | 32 | +9.99 | +6.17 | +131.3 | +29.8 |
|  | 30 % | 48 | +30.26 | +12.95 | +206.4 | +65.1 |
|  | 40 % | 64 | +43.36 | +27.25 | +294.5 | +113.0 |
| L-RSB, CAS(10,10) (432) | 5 % | 22 | −2.17 | +2.59 | +93.0 | +8.7 |
|  | 10 % | 43 | −4.29 | +5.01 | +179.5 | +21.3 |
|  | 20 % | 86 | −4.10 | +10.06 | +347.6 | +77.3 |
|  | 30 % | 130 | −0.20 | +14.11 | +549.6 | +173.3 |
|  | 40 % | 173 | +3.73 | +30.33 | +799.5 | +310.5 |

### The natural cut

- **Its energies are far better.** State 0 loses 1.4 to 8.7 mhartree at 5 %,
  a tenth to a seventeenth of the canonical cut's loss, 0.2 to 0.3 % of the
  correlation energy. At 40 % it is still 2.6 to 3.0 times less.
- **Its gap is not better by as much.** PSB3's error falls 3 times at 5 %,
  decapentaene's by a quarter, and at 10 % decapentaene's is the canonical
  cut's (+2.18 meV both). On the L-RSB geometry it is larger from 5 % on,
  +2.6 to +30.3 meV: the canonical cut's small numbers there are two errors
  cancelling, and here H_eff's off-diagonal element hardly moves (11.03 to
  11.00 mhartree at 5 %).
- **The error does not cancel between the states.** On all three systems
  and at every k, root 1 loses more than root 0 and the gap opens.
- **Most of it is Sir**, the class with one core and one virtual index: 58 to
  91 % of the roots' difference through 20 %. At 5 % on PSB3 root 1 loses
  0.50 mhartree in it and root 0 0.29. Sijrs, which D is closest to, is the
  same for every root. D has no excitation into one virtual, so it ranks
  Sir's virtuals by the wrong measure.
- **PSB3 stays the hard case**, at +6.0 meV over a gap of 0.23 meV. Its gap
  to state 2 stays within 0.15 meV through 20 %.

### The canonical cut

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
it, seconds on this card, the natural cut's runs. The canonical cut's at
equal k are within 0.5 s on the L-RSB geometry, with equal slabs, solves and
planned peaks:

| Left out | PSB3 | Decapentaene | L-RSB, CAS(10,10) | of k = 0 | Slabs on L-RSB | The L-RSB run |
|---:|---:|---:|---:|---:|---:|---:|
| 0 % | 0.40 | 2.99 | 69.6 | 100 % | 130 | 97.4 |
| 5 % | 0.37 | 2.88 | 62.2 | 89 % | 108 | 90.0 |
| 10 % | 0.35 | 2.79 | 56.5 | 81 % | 102 | 84.2 |
| 20 % | 0.31 | 2.61 | 45.5 | 65 % | 88 | 73.2 |
| 30 % | 0.27 | 2.45 | 35.3 | 51 % | 72 | 62.9 |
| 40 % | 0.25 | 2.32 | 26.5 | 38 % | 64 | 54.0 |

- **On the L-RSB geometry the walks fall nearly as the square of the kept
  virtuals.** Their time is the slabs, 53 of 70 s, nearly all of it the fetch
  of B's streamed rows, and the largest class, Sijrs, has two virtual indices.
- **The metric solves do not move** (28 calls, 1.8 s on the two CAS(10,10)
  systems): they are over the active space. They are most of
  decapentaene's walk, so it gains 22 % at 40 %.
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

**A natural cut needs the rotation's response in place of z^c over those
pairs**, for each of the step's gradients and its coupling:

- the condition between a kept and a dropped virtual is D_ab = 0, not
  f_ab = 0. Its multiplier is ζ_ab = −A_ab / (n_a − n_b) up to a factor.
  Its denominator is the edge's difference of occupations, 1.4e-6 to 8.1e-5
  electrons at the 15 cuts run, so it is worse conditioned than the energies'
  edge;
- ζ then goes back through D: an MP2-like reverse pass over the amplitudes of
  every occupied pair, onto the three-index integrals, the Fock, the active
  1-RDM and, by the Koopmans energies, the active 2-RDM. D is written over
  canonical core and virtual orbitals, so the pass has their f_pq = 0
  multipliers too;
- those are sources in the orbitals and in the CI vectors. They join the
  CASSCF Z-vector's right-hand side before it is solved, so the count of
  solves stays, and the pass's integral bars join the derivative pass.

## Acceptance

| Line | Result |
|---|---|
| Canonical (#7702): at k = 0 the patched energies are the unpatched run's within 1e-12 hartree | Pass: 2.8e-14 on PSB3, 5.7e-14 on decapentaene, 2.3e-13 on the L-RSB geometry; every class within 1.5e-14 |
| Natural (#7703): with every natural virtual kept, the energies are the unrotated run's within 1e-8 hartree | Pass: 0, 5.7e-14 and 2.3e-13; every class within 1.3e-14 |
| The table is present for both cuts, every k and stand-in | Pass: 36 runs |

Two checks of the cut itself hold in every run: Si and Sij, which have no
virtual index, move by at most 1.9e-14 hartree, and no class gains energy.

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
python3 virtuals.py run --system psb3 --cuts canonical   # and decapentaene
OMP_NUM_THREADS=6 uv run --group tools python natural.py --system psb3
python3 virtuals.py run --system psb3 --cuts natural
python3 virtuals.py run --system lrsb-cas10 --cuts canonical --timeout 1200 \
  --lrsb ../../.temp/nevpt2/rsb/sim
python3 virtuals.py read --system psb3           # into virtuals.json, each
python3 virtuals.py page                         # tables.md
```

`run` takes the card's lock itself, one hold a run, so never wrap it.
