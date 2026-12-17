# `invariant_nevpt2/`: invariant PC-{,QD-}NEVPT2 energies, a host prototype

The host prototype of the uniform-perturber-space PC-{,QD-}NEVPT2 energy: one
perturber space for all roots, the union of the roots' internally contracted
functions, so the effective Hamiltonian is an operator on the model space and
its eigenvalues do not move under a rotation of the reference states. The
tree's QD-NEVPT2 (Park's, state-specific perturbers) stays the default; this
is the variant beside it.

Python over PySCF and numpy on the CPU. It needs no GPU and no build of this
tree. It is not on either gate. Run everything from the repository root with
the `tools` dependency group:

```bash
OMP_NUM_THREADS=8 uv run --frozen --group tools python experimental/invariant_nevpt2/<script>.py
```

## What is here

| Path | What |
|------|------|
| [`note/invariant.tex`](note/invariant.tex) | The working note, and the milestone's spec: section 3 is the working equations, section 7 the off-root Dyall blocks, section 11 the checks that would establish the theory. Not compiled here (`pdflatex` it by hand if you want the PDF). The papers it cites are not in the repository. |
| [`checks/`](checks/) | The note's three determinant-space checks (its section 14), none of which touches the tree's code. |
| [`states.py`](states.py) | The states every later piece reads, built with `tools/emit/qd_nevpt2_reference.py`'s own functions and cached. |
| [`oracle.py`](oracle.py) | The off-root oracle: each class's S, S1, A = <M\|mu^+ H nu\|M'> and K between two roots as plain inner products in the active space, in `pc_metrics`' layout, over a `states.py` case or a seeded random active Hamiltonian; its docstring is the table of each class's operator and index order. `test_oracle.py` checks it against `pc_metrics` and `pc_dyall` (every bar under 1e-10, 30 s). |
| [`dyall_low.py`](dyall_low.py) | Sijr's and Srsi's off-root Dyall blocks K^(M,M') from a pair's transition RDMs, in `pc_dyall`'s layout: `make_a3` with row 1 as `"ia,pi->pa"` and `hdm1`'s constant scaled by the overlap, `make_k27` unchanged. `test_dyall_low.py` checks them against the oracle in both orders, the Hermiticity of the stacked A, and `pc_dyall` on a root (every miss under 1e-14; 3 s of checks after the 40 s import of the generator on one thread). |
| [`dyall_dm3.py`](dyall_dm3.py) | The off-root Dyall blocks K^(M,M') = <M\|mu^+ [H_act, nu]\|M'> of Srs (`make_a7`), Sij (`make_a9` over Hdm2, Hdm3) and Sir (`make_a12`, `make_a13`) from a pair's transition RDMs, in `pc_dyall`'s layout, held as `intermediates.rs`' rows: no row changes off-root, and the three delta-only rows of Hdm1 and Hdm2 take the overlap. `test_dyall_dm3.py` checks it against the oracle in both orders, the Hermiticity of A, and `pc_dyall` on a root (every bar met, 45 s). |
| [`dyall_f3.py`](dyall_f3.py) | The off-root Dyall blocks of Sr (`make_a16`) and Si (`make_a22`), K^(M,M') from the pair's own transition dm2, dm3, f3ca and f3ac in `pc_dyall`'s layout: PySCF's rows as written, none needing a change off-root. `test_dyall_f3.py` checks them against the oracle for both orders of each pair, the Hermiticity of K + E S, and `pc_dyall` on a root (every miss under 4e-14; 41 s wall, the checks themselves under a second). |
| [`brute_force.py`](brute_force.py) | The uniform theory in the full determinant space, per class and external tuple, in any frame (a Sylvester solve over the union of every root's functions): the reference the RDM-level pieces are checked against. `whole_space` is the same solve over every E_pq\|M> and E_pq E_rs\|M>. `test_brute_force.py` checks it against `pc_brute_force` (one root, and the ket's own span), the whole-space solve and a rotated frame (`pytest -rs -s`, by hand). |
| [`uniform.py`](uniform.py) | The uniform PC-QD-NEVPT2 from RDMs (note, section 3.2): per class the pairs' S, S1 and off-root K stacked to n d x n d, A = K + S (h x 1) cut at `pc_cut(n d)` and solved as one pencil, each bra's right-hand side stacked over the span, C_MN and H_eff = h + (C + C^T) / 2, with the generator's refusals and a per-class kept-count report. A full h gives the frame-covariant form; `block=True` is the conventional theory (`pc_qd`). `test_uniform.py` checks it against the union brute force, `pc_qd` with one root and with the block switch (every miss under 2e-14), and the frame form on H8 (`pytest -rs -s`, 2 minutes on 4 threads). |
| [`frame.py`](frame.py) | The frame-covariant form (note, Eq. `frame`) over `uniform.py`'s solve: `effective_hamiltonian` with a pole check that skips a mode whose beta^N is at round-off (section 12.4), a per-class report of the union's kept count and smallest kept metric eigenvalue beside each root's own, each root's smallest denominator, and `rotate` (a frame with every transition RDM rebuilt from the rotated CI vectors). `test_frame.py` checks the frame rotation on H8 (eigenvalues 1.8e-15 apart) and the pole check; `test_properties.py` the ordering (Eq. `order`, against `brute_force.whole_space`), the metric bound (Eq. `weyl`) and separability on two non-interacting H4 (`pytest -rs -s`, 1 minute on 2 threads). |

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
