# `invariant_nevpt2/`: invariant PC-{,QD-}NEVPT2 energies, a host prototype

The host prototype of the uniform-perturber-space PC-{,QD-}NEVPT2 energy: one
perturber space for all roots, the union of the roots' internally contracted
functions, so the effective Hamiltonian is an operator on the model space and
its eigenvalues do not move under a rotation of the reference states. The
tree's QD-NEVPT2 (Park's, state-specific perturbers) stays the default; this
is the variant beside it.

Python over PySCF and numpy on the CPU. It needs no GPU and no build of this
tree, but for `binary.py`, which runs the tree's binary on a card. It is not
on either gate. Run everything from the repository root with
the `tools` dependency group:

```bash
OMP_NUM_THREADS=8 uv run --frozen --group tools python experimental/invariant_nevpt2/<script>.py
```

## What is here

| Path | What |
|------|------|
| [`note/invariant.tex`](note/invariant.tex) | The working note, and the milestone's spec: section 3 is the working equations, section 7 the off-root Dyall blocks, section 11 the checks that would establish the theory. Section 15 is the analytic nuclear gradient, at equal, fixed unequal and dynamic weights: derived, not run. Section 16 is the analytic nuclear Hessian, over the same three cases: derived, not run. Not compiled here (`pdflatex` it by hand if you want the PDF). The papers it cites are not in the repository. |
| [`checks/`](checks/) | The note's three determinant-space checks (its section 14), none of which touches the tree's code. |
| [`states.py`](states.py) | The states every later piece reads, built with `tools/emit/qd_nevpt2_reference.py`'s own functions and cached. |
| [`oracle.py`](oracle.py) | The off-root oracle: each class's S, S1, A = <M\|mu^+ H nu\|M'> and K between two roots as plain inner products in the active space, in `pc_metrics`' layout, over a `states.py` case or a seeded random active Hamiltonian; its docstring is the table of each class's operator and index order. `test_oracle.py` checks it against `pc_metrics` and `pc_dyall` (every bar under 1e-10, 30 s). |
| [`dyall_low.py`](dyall_low.py) | Sijr's and Srsi's off-root Dyall blocks K^(M,M') from a pair's transition RDMs, in `pc_dyall`'s layout: `make_a3` with row 1 as `"ia,pi->pa"` and `hdm1`'s constant scaled by the overlap, `make_k27` unchanged. `test_dyall_low.py` checks them against the oracle in both orders, the Hermiticity of the stacked A, and `pc_dyall` on a root (every miss under 1e-14; 3 s of checks after the 40 s import of the generator on one thread). |
| [`dyall_dm3.py`](dyall_dm3.py) | The off-root Dyall blocks K^(M,M') = <M\|mu^+ [H_act, nu]\|M'> of Srs (`make_a7`), Sij (`make_a9` over Hdm2, Hdm3) and Sir (`make_a12`, `make_a13`) from a pair's transition RDMs, in `pc_dyall`'s layout, held as `intermediates.rs`' rows: no row changes off-root, and the three delta-only rows of Hdm1 and Hdm2 take the overlap. `test_dyall_dm3.py` checks it against the oracle in both orders, the Hermiticity of A, and `pc_dyall` on a root (every bar met, 45 s). |
| [`dyall_f3.py`](dyall_f3.py) | The off-root Dyall blocks of Sr (`make_a16`) and Si (`make_a22`), K^(M,M') from the pair's own transition dm2, dm3, f3ca and f3ac in `pc_dyall`'s layout: PySCF's rows as written, none needing a change off-root. `test_dyall_f3.py` checks them against the oracle for both orders of each pair, the Hermiticity of K + E S, and `pc_dyall` on a root (every miss under 4e-14; 41 s wall, the checks themselves under a second). |
| [`brute_force.py`](brute_force.py) | The uniform theory in the full determinant space, per class and external tuple, in any frame (a Sylvester solve over the union of every root's functions): the reference the RDM-level pieces are checked against. `whole_space` is the same solve over every E_pq\|M> and E_pq E_rs\|M>. `test_brute_force.py` checks it against `pc_brute_force` (one root, and the ket's own span), the whole-space solve and a rotated frame (`pytest -rs -s`, by hand). |
| [`uniform.py`](uniform.py) | The uniform PC-QD-NEVPT2 from RDMs (note, section 3.2): per class the pairs' S, S1 and off-root K stacked to n d x n d, A = K + S (h x 1) cut at `pc_cut(n d)` and solved as one pencil, each bra's right-hand side stacked over the span, C_MN and H_eff = h + (C + C^T) / 2, with the generator's refusals and a per-class kept-count report. A full h gives the frame-covariant form; `block=True` is the conventional theory (`pc_qd`). `test_uniform.py` checks it against the union brute force, `pc_qd` with one root and with the block switch (every miss under 2e-14), and the frame form on H8 (`pytest -rs -s`, 2 minutes on 4 threads). |
| [`frame.py`](frame.py) | The frame-covariant form (note, Eq. `frame`) over `uniform.py`'s solve: `effective_hamiltonian` with a pole check that skips a mode whose beta^N is at round-off (section 12.4), a per-class report of the union's kept count and smallest kept metric eigenvalue beside each root's own, each root's smallest denominator, and `rotate` (a frame with every transition RDM rebuilt from the rotated CI vectors). `test_frame.py` checks the frame rotation on H8 (eigenvalues 1.8e-15 apart) and the pole check; `test_properties.py` the ordering (Eq. `order`, against `brute_force.whole_space`), the metric bound (Eq. `weyl`) and separability on two non-interacting H4 (`pytest -rs -s`, 1 minute on 2 threads). |
| [`artifact.py`](artifact.py) | PSB3 at its CASSCF S1/S0 intersection (#4354's point, loops and cuts) from its own PySCF DF-SA3-CASSCF: the rotation test (both theories' eigenvalues as the degenerate pair turns 0 to 90 degrees), both theories at every loop and cut point beside the Rust code's conventional energies, and the report (`systems/fit.py`'s measure per theory, the plots). `results/rotation.*`, `results/loop*.csv`, `results/cut*.csv`, `results/summary.json`. See "The answer (#4331)". |
| [`binary.py`](binary.py) | The same loops and cuts from the tree's own `free-breakfast` binary, both theories at every point (`perturbers = "uniform"` beside the default), beside the prototype's and #4354's energies, and `systems/fit.py`'s measure per theory. `results/binary/`, `results/fit/binary_*/`. See "From the binary (#4686)". |
| [`scan.py`](scan.py) | LiF SA-2 CAS(2,2) from 4 to 14 bohr, both theories (`results/lif.csv`); the theories' per-class difference on the brute-force cases and LiF's end points (`results/classes.json`); and the uniform theory's cost per class (`results/cost.json`). Seconds to minutes on one thread. |

### `checks/`

- `uniform.py`: the Bloch-equation form of the theory, solved in the full
  determinant space on distorted BH3 (STO-3G, 2 inactive / CAS(4,4) /
  2 virtual, three singlet roots): the perturber-space dimensions, the frame
  rotation, the ordering of the diagonal, the Weyl bound on the union metric,
  and separability on two non-interacting H4. `uniform.out` is its output.
  A rerun prints the same values: every energy, coupling and dimension agrees
  to its last printed digit, and only quantities at round-off differ (the
  `1e-14`/`1e-15` residuals, and the frame rotation's projector difference,
  at the metric cut's level, `1.4e-7` in `uniform.out` and `5.8e-7` in a
  rerun). About 1.5 minutes on 8 threads.
- `offroot.py`: `A3`'s and `A25`'s rows on a random 4-orbital active space,
  against explicit inner products, over transition RDMs in both orientations
  and transposes. Off-root, `A3` as coded is wrong and matches to round-off
  with row 1 as `"ia,pi->pa"`. Seconds.
- `sc_rotation.py`: PySCF's SC-NEVPT2 on C3v NH3 (6-31G, CAS(2,4)) under a
  rotation of a degenerate inactive pair and a degenerate virtual pair. The
  energy moves by 1e-8 to 2e-7 hartree. The exact shifts depend on the gauge
  that PySCF's eigensolver picks inside each degenerate pair, which changes
  from run to run, so a rerun does not repeat the note's numbers. Seconds.

## `states.py`

For the two equal-weight brute-force cases of the QD-NEVPT2 reference,
`h6_631g_sa2` (6-31G H6, 2 inactive / CAS(2,3) / 7 virtual, SA-2, 48 400
determinants) and `h8_sto3g_sa3_polished` (STO-3G H8, 2 inactive / CAS(4,4) /
2 virtual, SA-3, 4 900 determinants), it builds:

- the `State`: the SA-canonical orbitals, the CASCI roots, their energies and
  the integral blocks (`build_state`);
- every ordered pair's transition RDMs (dm1, dm2, dm3, f3ca, f3ac) with
  bra I (`transition_rdms`);
- the full determinant space (`full_space`): H and the Dyall Hamiltonian over
  every orbital, each root embedded, `H|J>` and `H_D H|J>`.

It imports the generator by path, without copying it, so a change in
`tools/emit/` may break this, which `experimental/` allows. Each case is
cached as one `.npz` under `cache/`, which is gitignored and rebuilt on
demand. `states.load(name)` returns a `Case(state, rdms, space)` in the
generator's own types. The CASCI object is not kept: `state.casci` is a
stand-in that carries `ncore`, `ncas` and `nelecas`, which is all that
`sc_qd`, `pc_qd` and `pc_brute_force` read.

Run as a script, it builds each uncached case (every case with `--rebuild`,
one case with `--only`). It then checks each case: the generator's `pc_qd`
over the cached arrays must reproduce the committed conventional PC-QD
effective Hamiltonian (`mcscf/gpu/tests/data/qd_nevpt2/<case>/pc_heff2.npy`)
within the generator's `tolerances()["pc_brute_force"]` (1e-10 hartree), and
`pc_brute_force` must agree with it over the cached full space.

Measured on 2026-12-17 on the host (Ryzen 9 5900X, `OMP_NUM_THREADS=8`):

| case | build (state + RDMs + full space) | `pc_qd` | `pc_brute_force` | `pc_heff2` vs committed | brute force vs `pc_qd` |
|------|------|------|------|------|------|
| `h6_631g_sa2` | 2.0 s (1.7 + 0.0 + 0.3) | < 0.1 s | 59 s, 430 tuples | 4.0e-16 | 2.4e-16 |
| `h8_sto3g_sa3_polished` | 1.6 s (1.5 + 0.1 + 0.0) | < 0.1 s | 1.3 s, 105 tuples | 1.1e-14 | 1.5e-14 |

So the cache saves little time today. It exists so that later pieces read the
same roots and the same signs. `pc_brute_force` on H6 is the slow step, and
the full script takes 80 s from a cold cache. The cache is 3.7 MB for H6 and
1.5 MB for H8.

## The answer (#4331)

`artifact.py` and `scan.py` produce it, from their own PySCF states and both
theories of `uniform.py`. `uniform.effective_hamiltonian(..., block=True)` is
the conventional theory, the tree's PC-QD-NEVPT2. Every number below comes
from one run of the command named beside it, made on 2026-12-17 on the cloud
host (4 cores, no GPU). The outputs are under `results/`.

### The states

The states use the generator's own `casscf`, `sa_canonical`, `integral_blocks`
and `transition_rdms`, imported by path (`artifact.build_state`):

- A DF-SA-CASSCF at equal weights. From an RHF start, PySCF's own mc1step
  runs first, at its default step controls, with the spin fixed to a singlet.
  Without the fixed spin it converges onto a triplet root. The generator's
  `casscf` follows it, at `conv_tol_grad` 1e-8 for PSB3's point (#4354's) and
  1e-7 for the loops, the cuts and LiF (the generator's own). From another
  geometry's orbitals, Löwdin-orthonormalised in the new metric, only the
  generator's `casscf` runs. On LiF the tight mc1step stalls at |g| = 1.7e-8, with the
  energy settled to 1e-15. Run alone from an RHF start, the generator's tight
  augmented-Hessian controls take steps of one micro-iteration and never
  converge. The polish is not run.
- The SA-canonical orbitals: the core and virtuals over the state-averaged
  Fock, and the dense singlet CASCI roots, signed.
- PSB3 is #4354's: cc-pVDZ over cc-pVDZ-JKFIT, charge +1, CAS(6,6) over the
  π space, SA-3. Its geometries are read from `systems/psb3_meci/geoms/`.

### The reference degeneracy: PSB3, the measured artifact and the null

The positive control and the null are measured by #4354 and #4332 from the
Rust code, `systems/fit.py`, fitting both loops jointly. On the 0.002 Å loop
the conventional PC-QD-NEVPT2's misfit is:

| | sum S0+S1 | gap S1−S0 |
|---|---|---|
| **PSB3**, conventional QD | **1.2e-4 Eh** | **1.3e-4 Eh** |
| PSB3, CASSCF | 1.5e-9 | 7.0e-8 |
| ethylene CAS(2,2), QD (the null) | 3.1e-12 | 1.9e-7 |
| ethylene CAS(4,4), QD | 1.4e-8 | 9.4e-7 |

### The rotation test

The test runs at the point (`systems/psb3_meci/meci.xyz`). The reference pair,
roots 0 and 1, is rotated by θ = 0 to 90° in steps of 5°: |0'⟩ = cos θ |0⟩ +
sin θ |1⟩ and |1'⟩ = −sin θ |0⟩ + cos θ |1⟩. The transition RDMs are rotated
with `uniform.rotate_rdms`. The model-space Hamiltonian h = Wᵀ diag(E) W is
carried whole:

- the uniform theory takes h as it is (its frame-covariant form);
- the conventional theory takes diag(h) in its denominators (`block=True`) and
  adds h's off-diagonal to H_eff, as Park's QD does in a frame that is not an
  eigenframe.

```bash
OMP_NUM_THREADS=4 uv run --frozen --group tools python experimental/invariant_nevpt2/artifact.py rotation
```

| | S0 | S1 | S2 | S0+S1 |
|---|---|---|---|---|
| **conventional**: max − min over θ (Eh) | **2.54e-4** | **1.05e-4** | 2.9e-6 | 2.19e-4 |
| **uniform**: max − min over θ (Eh) | **2.0e-12** | **< 1e-12** | < 1e-12 | 2.0e-12 |

- **The degeneracy's own residual.** The pair's CASSCF gap at the point is
  **3.2e-7 Eh** from this prototype's CASSCF, and 4.7e-7 from #4354's. The
  issue asks for under 1e-9, and **neither point meets that.** #4354 closed
  its gap to 4.7e-7 with five Newton steps along g, and no closer point
  exists. Because the rotated frame's h is carried exactly, the residual
  enters no theory as an error. It only makes each rotated frame a
  non-eigenframe by at most 1.6e-7 Eh off-diagonal. The conventional spread
  is 2.5e-4, 800 times that residual.
- **The artifact is reproduced, and the uniform theory removes it.** The
  conventional eigenvalues move by 2.5e-4 Eh as θ goes from 0 to 90°, and
  they return at 90° (the pair swapped). The uniform eigenvalues move by
  2e-12, which is the CSV's last digit, against the bar of 1e-8.
- No refusals in either theory. The Sir dropped count is (1, 1, 1) per ket in
  the conventional theory and 3 in the uniform one's single solve, at every θ.
- The conventional eigenvalues at θ = 0 are −248.924564777, −248.875696200
  and −248.744122956. #4354's at the point (`cutg_10`) are −248.924568460,
  −248.875696345 and −248.744122747. Root 0 is 3.7e-6 Eh off. At a 3e-7 gap
  the pair's mixing is set by orbital differences at the 1e-7 level, and the
  conventional energy moves with that mixing (the table above). The 1e-6 bar
  is set on the loops, where the gap is at least 3e-4.
- The uniform energies at the point are −248.924710918, −248.875800222 and
  −248.744268754. They are 1.5e-4, 1.0e-4 and 1.5e-4 Eh below the
  conventional ones at θ = 0. The uniform metric keeps the union of the
  three roots' functions.

![rotation](results/rotation.svg)

### The loops and cuts

Both theories ran at every point of #4354's loops, beside the Rust code's
conventional energies (`systems/psb3_meci/tables/`):

- The first point's CASSCF starts from the point's own, which `artifact.py`
  builds from its RHF.
- Each later point starts from the previous one's orbitals, Löwdin-
  orthonormalised in the new geometry's metric. Without that, mc1step starts
  from orbitals that are not orthonormal and lands 1.7e-3 Eh below #4354's
  energies.
- `conv_tol_grad` is 1e-7 (the generator's own). At 1e-8 the loops' first
  point stalls. The energy error goes as |g|², far under the 1e-6 bar.

```bash
OMP_NUM_THREADS=4 uv run --frozen --group tools python experimental/invariant_nevpt2/artifact.py sweep --only loop0.002 --only loop0.02
OMP_NUM_THREADS=4 uv run --frozen --group tools python experimental/invariant_nevpt2/artifact.py sweep --only loop0.02 --only cutg --only cuth
OMP_NUM_THREADS=1 uv run --frozen --group tools python experimental/invariant_nevpt2/artifact.py report
```

The first command was stopped by its shell's 30-minute limit after the
0.002 Å loop. The second reran the 0.02 Å loop whole, then the cuts. A point
takes 56 s (0.002 Å loop) to 89 s (0.02 Å loop) on 4 threads.

**The prototype against the tree.** Over all 48 loop points the conventional
QD energies equal the Rust code's to **1.8e-7 Eh** at most, under the bar of
1e-6, and the CASSCF energies to 1.0e-7. No refusals in either theory. The
Sir dropped count is (1, 1, 1) per ket in the conventional theory and 3 in
the uniform one's single solve, at every point.

| | loop 0.002 Å | loop 0.02 Å |
|---|---|---|
| max \|conventional − Rust\|, three roots (Eh) | 1.8e-7 | 1.4e-7 |
| max \|CASSCF − Rust CASSCF\| (Eh) | 4.3e-8 | 1.0e-7 |
| CASSCF gap, min–max (Eh) | 3.04e-4 – 3.27e-4 | 3.01e-3 – 3.30e-3 |
| conventional gap, min–max (Eh) | 4.8389e-2 – 4.9070e-2 | 4.6865e-2 – 5.0876e-2 |
| uniform gap, min–max (Eh) | 4.8712e-2 – 4.9110e-2 | 4.6934e-2 – 5.0916e-2 |
| uniform − conventional gap (Eh) | 4.0e-5 – 3.8e-4 | 3.9e-5 – 3.9e-4 |
| gap, non-smooth part: CASSCF | 4.0e-8 | 6.0e-7 |
| gap, non-smooth part: Rust conventional | 1.87e-5 | 2.14e-5 |
| gap, non-smooth part: **conventional** | **1.88e-5** | **2.14e-5** |
| gap, non-smooth part: **uniform** | **7.9e-8** | **1.3e-7** |

"Non-smooth part" is #4332's measure: the peak-to-peak of what a 4th-order
Fourier fit in the loop angle leaves.

`systems/fit.py` fits both loops jointly, as #4354 measured its own tables,
once per theory (`results/fit/<theory>/`). The table gives each fit's misfit
on the 0.002 Å loop, in Eh:

| | sum S0+S1 | gap S1−S0 |
|---|---|---|
| CASSCF (this prototype's) | 1.5e-8 | 1.2e-7 |
| Rust conventional (#4354's tables) | 1.17e-4 | 1.33e-4 |
| **conventional, this prototype** | **1.17e-4** | **1.33e-4** |
| **uniform** | **1.1e-7** | **7.3e-8** |

The prototype reproduces #4354's artifact: a misfit of 1.2e-4 in the sum and
1.3e-4 in the gap, as #4354 found. On the same states the uniform theory
brings the misfit down to the CASSCF's own level, about 1e-7. The uniform
sum's 1.1e-7 is seven times the CASSCF's 1.5e-8, and is within the
convergence level of these orbitals (conv_tol_grad 1e-7). The two theories'
gaps differ by between 4e-5 and 3.9e-4 Eh around each loop, a cos 2θ in the
pair's mixing angle. That swing is the artifact itself.

![loop 0.002](results/loop0.002.svg)
![loop 0.02](results/loop0.02.svg)

Along the cuts (21 points over ±0.02 Å along g and along h, through the
point; the second sweep command above):

| | cut g | cut h |
|---|---|---|
| max \|conventional − Rust\| (Eh), point excluded | 1.3e-7 | 1.2e-7 |
| \|conventional − Rust\| at the point, t = 0 (Eh) | 1.2e-6 | 3.5e-6 |
| CASSCF gap, min–max (Eh) | 4.1e-7 – 3.17e-3 | 3.3e-7 – 3.18e-3 |
| conventional gap, min–max (Eh) | 4.6893e-2 – 5.0876e-2 | 4.8609e-2 – 4.8869e-2 |
| uniform gap, min–max (Eh) | 4.6934e-2 – 5.0916e-2 | 4.8907e-2 – 4.9034e-2 |
| uniform − conventional gap (Eh) | 3.92e-5 – 4.10e-5 | 4.2e-5 – 3.03e-4 |

- **At the point itself the conventional energies miss the Rust code's by 1e-6
  to 4e-6 Eh**, as in the rotation test. There the CASSCF gap is 3e-7 to
  5e-7, and the conventional theory's energy follows the pair's mixing,
  which orbitals converged to the 1e-7 level do not fix. The uniform theory
  has no such dependence.
- **Along g**, the crossing coordinate, the pair's mixing angle hardly turns,
  and the two theories' gaps differ by a near-constant 4e-5.
- **Along h**, the coupling, the mixing angle turns through 90° from one end
  to the other. The difference then swings from 3.0e-4 at the ends to 4e-5
  at the middle: the same cos 2θ as on the loops.
- No refusals. The Sir dropped count is (1, 1, 1) conventional and 3 uniform,
  at every point.

![cut g](results/cutg.svg)
![cut h](results/cuth.svg)

### LiF: a realistic molecule, not a known-artifact case

The case:

- LiF in cc-pVDZ, DF-SA2-CASSCF(2,2) over the σ pair at equal weights.
- The σ pair is the highest occupied and the lowest virtual σ orbital of each
  point's own RHF. A CASSCF continued from the previous point breaks the axial
  symmetry, and the SA-2 then takes a Π state as its second root.
- The fitting set is cc-pVDZ-acCD-6-6, the tree's generated set for cc-pVDZ.
  cc-pVDZ-JKFIT has no Li.
- The issue's 6 to 14 bohr is extended to 4 bohr. The CASSCF's own avoided
  crossing (its least gap, 0.048 Eh at 6.5 bohr) is at the issue's inner end,
  and the QD's least gap (0.031 Eh) is near 8 bohr.
- The F 2p π pair is degenerate by symmetry. The generator's `sa_canonical`
  refuses that, to keep its committed data free of the eigensolver's gauge,
  so `scan.py` lowers its threshold for the call. The energy is invariant
  under a rotation within a degenerate core pair.

```bash
OMP_NUM_THREADS=1 uv run --frozen --group tools python experimental/invariant_nevpt2/scan.py lif
```

| R (bohr) | CASSCF gap (Eh) | conventional QD gap | uniform QD gap | max \|uniform − conventional\| | QD mixing (root-1 weight of the lower state) |
|---|---|---|---|---|---|
| 4.0 | 0.129979 | 0.169071 | 0.169071 | 0 | 0.0045 |
| 5.0 | 0.078504 | 0.112532 | 0.112532 | 1.4e-14 | 0.025 |
| 6.0 | 0.050092 | 0.066554 | 0.066554 | 0 | 0.130 |
| 6.5 | **0.048376** | 0.049312 | 0.049312 | 1.4e-14 | 0.206 |
| 7.0 | 0.052771 | 0.037226 | 0.037226 | 1.4e-14 | **0.214** |
| 7.5 | 0.059711 | 0.031278 | 0.031278 | 0 | 0.145 |
| 8.0 | 0.067068 | **0.031046** | **0.031046** | 0 | 0.069 |
| 9.0 | 0.080494 | 0.039031 | 0.039031 | 0 | 0.011 |
| 10.0 | 0.092024 | 0.049469 | 0.049469 | 0 | 0.0020 |
| 12.0 | 0.110544 | 0.068442 | 0.068442 | 1.4e-14 | 8.7e-5 |
| 14.0 | 0.123523 | 0.082086 | 0.082086 | 0 | 4.6e-6 |

(Every 0.5 bohr is in `results/lif.csv`. No point has a refusal, and the
active orbitals' σ weight is 1.000 at every point.)

**At CAS(2,2) the two theories are the same theory.** They agree to 3e-14 Eh
at every point, through an avoided crossing where the QD mixes the roots by
up to 21%. With two electrons in two σ orbitals and two singlet roots, each
root's internally contracted functions already span every class's whole
excitation space. The union is then each root's own span, and the block
solve is the full one (`classes` below: every class to 5e-14).

Granovsky's LiF artifact is for the state-specific Dyall Hamiltonian, and
this tree's variant (state-averaged Dyall, state-specific perturbers) has no
such case here. The reference roots never become degenerate along the bond,
so LiF tests the theory's behaviour on a realistic crossing, not the
artifact.

**CAS(6,6) with two frozen core orbitals was not run.** One point would take
seconds, but the SA-2's second root at CAS(6,6) over F 2p and Li 2s/2p is a
Π state of the covalent asymptote. The generator's dense root solver does
not restrict the CI to A1, so the run would need a symmetry-adapted root
solve this prototype does not have.

### How far the two theories differ away from any crossing

The largest difference per class between the uniform and the conventional
couplings, (C + Cᵀ)/2, in Eh:

```bash
OMP_NUM_THREADS=1 uv run --frozen --group tools python experimental/invariant_nevpt2/scan.py classes
```

| class | H6 6-31G SA-2: diag / off-diag | H8 STO-3G SA-3: diag / off-diag | LiF 4 bohr | LiF 14 bohr |
|---|---|---|---|---|
| Sr | 6e-18 / 1e-18 | 2e-17 / 1e-17 | 1e-15 | 4e-16 |
| Si | 3e-17 / 3e-18 | 2e-17 / 1e-17 | 2e-18 | 6e-20 |
| Sijrs | 0 / 0 | 0 / 0 | 0 | 0 |
| Sijr | **7.5e-6 / 1.9e-6** | **8.1e-7 / 2.4e-5** | 4e-17 | 2e-15 |
| Srsi | 9e-18 / 2e-19 | **8.3e-7 / 2.3e-5** | 3e-16 | 5e-14 |
| Srs | 7e-19 / 0 | 3e-15 / 1e-14 | 9e-17 | 2e-19 |
| Sij | 2e-17 / 4e-17 | 4e-15 / 1e-14 | 5e-19 | 7e-22 |
| Sir | 5e-17 / 2e-18 | **3.3e-8 / 2.6e-7** | 1e-15 | 4e-14 |
| **eigenvalues** | **7.6e-6** | **2.1e-5** | 0 | 0 |

The difference sits in the classes whose per-root span is not already the
whole space (Sijr, Srsi and Sir on H8, Sijr on H6). It is largest in the
off-diagonal couplings, which only the union metric treats symmetrically.
Away from a crossing the uniform eigenvalues differ from the conventional
ones by 1e-5 Eh. At PSB3's point (above) they differ by 1e-4. At CAS(2,2)
(LiF) every class agrees to 5e-14, because each root's span is already the
union.

### What the uniform theory costs

For each class with an active index, the table gives:

- the per-root dimension d;
- the uniform matrix n·d;
- the off-root blocks K^(I,J) the uniform theory needs beyond the
  conventional one's (n(n−1) per class; the conventional theory already
  reads the off-root S and S1 for its right-hand sides);
- the kept counts after the metric cut.

The host wall times are for one call each over the same pair blocks. The pair
blocks themselves are timed on-root (what the conventional theory needs) and
off-root (what the uniform one adds).

```bash
OMP_NUM_THREADS=1 uv run --frozen --group tools python experimental/invariant_nevpt2/scan.py cost
```

| class | PSB3 CAS(6,6) SA-3: d → n·d | kept: uniform / conventional per ket | H8 CAS(4,4) SA-3: d → n·d, kept | H6 CAS(2,3) SA-2: d → n·d, kept |
|---|---|---|---|---|
| Sr | 216 → 648 | 210 / 207, 188, 208 | 64 → 192, 20 / 20 | 27 → 54, 3 / 3 |
| Si | 216 → 648 | 210 / 207, 190, 207 | 64 → 192, 20 / 20 | 27 → 54, 8 / 8 |
| Sijr | 6 → 18 | 18 / 6 | 4 → 12, 12 / 4 | 3 → 6, 6 / 3 |
| Srsi | 6 → 18 | 18 / 6 | 4 → 12, 12 / 4 | 3 → 6, 3 / 3 |
| Srs | 36 → 108 | 108 / 36 | 16 → 48, 16 / 16 | 9 → 18, 1 / 1 |
| Sij | 36 → 108 | 108 / 36 | 16 → 48, 16 / 16 | 9 → 18, 9 / 9 |
| Sir | 72 → 216 | 213 / 71 | 32 → 96, 35 / 31 | 18 → 36, 9 / 9 |
| off-root K blocks per class | 6 | | 6 | 2 |

| host wall time, one thread (s) | PSB3 | H8 | H6 | LiF CAS(2,2), 4 bohr |
|---|---|---|---|---|
| pair blocks, on-root | 0.048 | 0.009 | 0.005 | 0.004 |
| pair blocks, off-root (uniform only) | 0.096 | 0.018 | 0.004 | 0.003 |
| conventional solves | 0.86 | 0.015 | 0.006 | 0.005 |
| uniform solves | 1.25 | 0.021 | 0.007 | 0.005 |

- **The block solve costs 1.5 times the conventional one at PSB3.** That is
  far less than the n² = 9 of a dense n·d pencil against n solves of d. The
  time is in the Sr and Si pencils (648 against three of 216), and both are
  seconds on the host.
- **The real cost of a device port is not in this table.** The off-root
  Dyall blocks of Sr and Si read the pair's transition f3ca and f3ac (n⁶
  each). Today `fb_ci::rdm` makes them only on a root's diagonal, so the
  uniform theory needs n(n−1)/2 more `trans_rdm3`-sized passes with the f3
  consume. That is the same order as the roots' own f3 already costs, per
  pair.
- The prototype's state build (the SA-CASSCF, canonicalisation, the dense 4-RDM
  for the transition f3, about 50 s at PSB3 on 4 threads after the first
  point) is the same for both theories.

### The verdict

**The uniform theory is worth a device port, as an opt-in variant beside
the conventional default.**

- **It removes a measured artifact.** At PSB3's CASSCF intersection, the one
  case where this tree's conventional PC-QD-NEVPT2 is shown to have the
  rotation artifact (#4354: a 1.2e-4 Eh misfit on the 0.002 Å loop), the
  conventional eigenvalues move by 2.5e-4 Eh under a rotation of the
  degenerate pair. The uniform ones move by 2e-12. That is 10⁸ times less and
  well under #4330's 1e-8 bar.
- **On #4354's loops** the uniform theory brings the fitted misfit down to
  the CASSCF's own level, 1.1e-7 Eh in the sum and 7.3e-8 Eh in the gap. The
  conventional theory's is 1.2e-4 and 1.3e-4 on the same states, and it
  equals the Rust code's to 1.8e-7 Eh at every point.
- **It changes nothing it should not.**
  - Away from a crossing it moves the energies by about 1e-5 Eh (H6, H8),
    through the classes whose per-root span is not the whole space.
  - At CAS(2,2) it equals the conventional theory to roundoff, LiF's avoided
    crossing included.
  - It refused nothing in any run, and Sijrs is unchanged.
- **It is cheap where the conventional theory is.** The solve costs about
  1.5 times the conventional one on the host. The new work is the transition
  f3ca and f3ac and the off-root Dyall rows, both already written and checked
  here.

The port, in four issues filed outside this milestone, has landed on main:

1. #4425: the transition f3ca and f3ac in `fb_ci::rdm`'s `trans_rdm3`
   (`trans_rdm3_f3`).
2. #4426: the off-root builders' corrected rows in `nevpt2::intermediates`
   (`make_a3`'s row 1 off-root, and the overlap on the delta-only rows).
3. #4427: the block solve in `pc.rs` and `qd.rs`
   (`pc_effective_hamiltonian_uniform`).
4. #4428: `[nevpt2] perturbers = "uniform"`, with the response steps refused
   until they have their uniform forms (`examples/qd_nevpt2_uniform.toml`).

Not shown here: the uniform theory's analytic gradient and couplings, whose
Lagrangian gains the off-root blocks, and its behaviour at a degeneracy where
the SA-CASSCF itself does not converge.

## From the binary (#4686)

`binary.py` runs the tree's `free-breakfast` at #4354's point, then at every
point of both loops and both cuts, twice per point, each run under the
card's lock:

- `<label>.ss`: the DF-SA3-CASSCF(6,6) started from the point's own
  (`[casscf] start = "input"`, as #4354's sweep), `conv_tol_grad` 1e-8, then
  the default PC-QD-NEVPT2 (state-specific perturbers);
- `<label>.uni`: that run's SCF and CASSCF loaded (`load = true`), then
  `perturbers = "uniform"`. Both theories read one CASSCF.

```bash
uv run --frozen --group tools python experimental/invariant_nevpt2/binary.py \
    run --binary target/cuda/release/free-breakfast --runs RUNS_DIR
uv run --frozen --group tools python experimental/invariant_nevpt2/binary.py \
    report --runs RUNS_DIR
```

One release build at 2f521ef24, CUDA, on one A100-SXM4-40GB, 2026-12-22:
the 90 points' 180 runs took 1.3 to 2.8 s each, the card's lock and the
process's start included (the uniform run 1.5 s on average, its
CASSCF loaded). No run refused. The Sir dropped count is (1, 1, 1) per ket
state-specific and 3 in the uniform solve, at every point, as the
prototype's.

| | loop 0.002 Å | loop 0.02 Å | cut g | cut h |
|---|---|---|---|---|
| max \|uniform − prototype's uniform\|, three roots (Eh) | 1.4e-7 | 1.4e-7 | 1.3e-7 | 1.2e-7 |
| max \|state-specific − #4354's\| (Eh) | 3.2e-10 | 3.1e-10 | 3.1e-10 | 2.4e-10 |
| max \|state-specific − prototype's conventional\| (Eh) | 1.8e-7 | 1.4e-7 | 1.2e-6 | 3.5e-6 |
| max \|CASSCF − prototype's CASSCF\| (Eh) | 4.3e-8 | 1.0e-7 | 4.6e-8 | 9.7e-8 |
| uniform gap, min–max (Eh) | 4.8712e-2 – 4.9110e-2 | 4.6934e-2 – 5.0915e-2 | 4.6934e-2 – 5.0915e-2 | 4.8907e-2 – 4.9034e-2 |

- **The binary's uniform energies are the prototype's**, to 1.4e-7 Eh at
  every point, the two codes' SA-CASSCFs differing by up to 1.0e-7 (the
  prototype's at `conv_tol_grad` 1e-7).
- **Its state-specific energies are #4354's** to 3e-10 Eh, from a CUDA
  build where #4354's were HIP. The cuts' 1.2e-6 and 3.5e-6 against the
  prototype's conventional theory are at the point itself, where the
  conventional energy follows the pair's mixing (see "The loops and cuts").

`systems/fit.py` over both loops jointly, per theory (`results/fit/binary_*`;
`results/binary/summary.json`), the misfit on the 0.002 Å loop in Eh:

| | sum S0+S1 | gap S1−S0 |
|---|---|---|
| CASSCF (the binary's) | 1.4e-9 | 7.0e-8 |
| **state-specific** (the default) | **1.17e-4** | **1.33e-4** |
| **uniform** | **1.5e-9** | **5.0e-10** |

The state-specific theory reproduces #4354's artifact to its digits. The
uniform theory's misfit is the CASSCF sum's own, 1.5e-9 against 1.4e-9, and
below the prototype's 1.1e-7 and 7.3e-8: here both theories read one
CASSCF at `conv_tol_grad` 1e-8, seeded at the point, so the prototype's
floor was its orbitals'. The uniform gap, 0.049 Eh and far from a cone,
takes the fit better than the CASSCF's own near-degenerate gap does.
