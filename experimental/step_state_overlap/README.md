# `step_state_overlap`: the QD states' overlap across a step

A step with no coupling vector needs the overlap of the QD-NEVPT2 states at
its two ends. This page builds it on the host from two runs' written files,
and compares the coupling it gives with the tree's vectors (#7699). **The
overlap costs 0.01 s on PSB3 and 0.10 s on decapentaene. The coupling costs
1.28 s of PSB3's 6.47 s step and 7.53 s of decapentaene's 27.79 s.** At
PSB3's x₀, which lies on a QD intersection, the overlap stays bounded where
½(d + d)·Δx is 799. One acceptance bar is missed there: the symmetric part
does not fall by 4.

| File | What |
|---|---|
| `overlap.py` | `run` makes the new points on the card, `table` measures the overlaps on the host |
| `overlap.json`, [`tables.md`](tables.md) | Every number, and every table |

```bash
uv run --group tools python experimental/step_state_overlap/overlap.py run --base DIR
uv run --group tools python experimental/step_state_overlap/overlap.py table --base DIR
```

`DIR` holds the unmodified path of
[`../step_redundancy/`](../step_redundancy/README.md)'s `psb3` and
`decapentaene`.

## What is computed

```
S_IJ = Σ_MN R_MI(x₀) ⟨M(x₀)|N(x₁)⟩ R_NJ(x₁)
```

- **⟨M|N⟩ is the CASSCF states' overlap**, from `casscf_orbitals.npy` and
  `casscf_ci.npy`, by [`../aims-pyscf/`](../aims-pyscf/README.md)'s own
  functions.
- **R is H_eff's eigenvectors over the CASSCF roots**, from `nac.json`.
- **The frame follows the nuclei.** Each point's orbitals are taken over its
  own Löwdin-orthonormalised AOs, those are one set of labels at both points,
  and the labels turn with the molecule
  ([`../aims/note.md`](../aims/note.md), "Orbitals that follow the nuclei").
  The overlap "in space" takes PySCF's cross-geometry AO overlap instead.
- **Phases.** The kets' signs are those that make S a proper rotation
  (det > 0) with the largest trace.
- **The first-order wavefunction is left out.** A state here is its model
  function Σ_M |M⟩ R_MI. Ψ⁽¹⁾ would add ⟨Ψ⁽⁰⁾|Ψ⁽¹⁾⟩ terms, of first order in
  the perturbation and in the displacement, and ⟨Ψ⁽¹⁾|Ψ⁽¹⁾⟩, of second order in
  the perturbation. The tree's coupling holds the first kind, as d^PT2.

Every run writes these files, so no patch was needed. **A step without
`[nac]` does not write R**: neither its `gradient.json` nor its
`nevpt2_response.json` has it.

## What ran

One RTX 3080, CUDA, the release binary at e30e0c360, one run a point under
the card's lock. HIP was not run. PSB3's x₀ and x₁ are 0.401 bohr apart (the
norm over all atoms), decapentaene's 0.020. Both systems' ends are the shared
base runs. The new points are h/2 for both, and h/4 and h/8 from each end for
PSB3.

The CASSCF's `conv_tol_grad` is 1e-7, and every run stopped at 8.4e-8 or
under. Two solutions of one geometry overlap to within 5e-9 of the identity.

## Orthogonality

From x₀, following the nuclei. In brackets is the factor from the row above.

| | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
|---|---:|---:|---:|---:|
| PSB3, h | 4.63e-1 | 8.32e-3 | 1.08e-3 | 4.67e-3 |
| PSB3, h/2 | 1.17e-1 (3.95) | 1.16e-3 (7.19) | 1.65e-3 (0.65) | 1.36e-3 (3.44) |
| PSB3, h/4 | 2.93e-2 (4.00) | 2.08e-4 (5.55) | 1.07e-3 (1.54) | 1.29e-3 (1.05) |
| PSB3, h/8 | 7.31e-3 (4.01) | 4.36e-5 (4.78) | 5.83e-4 (1.84) | 7.54e-4 (1.72) |
| Decapentaene, h | 1.26e-3 | 3.94e-5 | | |
| Decapentaene, h/2 | 3.18e-4 (3.97) | 9.95e-6 (3.96) | | |

- **SᵀS − 1 falls by 3.95 on PSB3: pass.** It does not see R, which is
  orthogonal at each point. It measures what the three CASSCF states lose
  together.
- **The symmetric part: missed on PSB3.** Of its three pairs only 12 is
  between 3 and 5 from h to h/2. Decapentaene's one pair passes.

**Why it is missed.** PSB3's x₀ has a QD gap of 8.6e-6 hartree. States 0 and
1 turn by 18.6 to 19.1 degrees between x₀ and every other point, however
near. A finite turn times a first-order mixing with state 2 is first order in
h, so pairs 02 and 12 tend to a factor of 2. Two tests:

- **The turn taken out.** x₀'s states 0 and 1 were turned among themselves by
  one fixed angle, the turn at h/8. The symmetric 02 and 12 at h/8 then drop
  by 71 and 20 times, and the last halving's factors are 3.43, 2.92 and 5.05.
- **From x₁**, where the gap is 0.040 and no such turn occurs, the last
  halving gives 3.51, 3.41 and 6.12.

The factors still away from 4 in both tests, and pair 01's 7.19 falling to
4.78, are what higher orders at these displacements would leave. That part is
not tested further: no point nearer than h/8 was run. From x₁, ‖SᵀS − 1‖ itself
falls by 3.09, 3.54 and 3.83.

## The coupling's step element

(S₀₁ − S₁₀)/2 beside ½(d(x₀) + d(x₁))·Δx.

| | following | in space | ½(d + d)·Δx |
|---|---:|---:|---:|
| Decapentaene, h | 1.141e-3 | 1.068e-3 | 1.081e-3 |
| Decapentaene, h/2 | 5.761e-4 | 5.410e-4 | 5.454e-4 |
| PSB3 from x₀, h | −0.283 | −0.054 | −799 |
| PSB3 from x₀, h/2 | −0.311 | −0.199 | −400 |
| PSB3 from x₁, h/2 | −4.69e-3 | −1.97e-3 | −2.14e-3 |
| PSB3 from x₁, h/8 | −1.138e-3 | −7.12e-4 | −7.26e-4 |

Three things separate the first column from the last:

- **The frame's term**, #6761's. The tree's `[nac]` is the derivative of the
  overlap in space. Computed at the middle point over the whole Δx, the tree's
  frame less the following one is −6.8e-5 on decapentaene, where the two
  overlaps differ by −7.3e-5. On PSB3 it is +3.4e-3, as large as the whole
  coupling there (−3.6e-3).
- **d^PT2**, which these overlaps leave out: 7.5e-6 on decapentaene (0.7 % of
  the coupling) and 7.6e-5 on PSB3 (2 %).
- **The finite step.** Near the intersection it is everything: |d| at x₀ is
  5.7e3 per bohr, and an average of two end vectors says nothing about the
  turn between them.

## What it costs

| | Step with its coupling | Without | The coupling | One overlap, host |
|---|---:|---:|---:|---:|
| PSB3, s | 6.47 | 5.20 | 1.28 (20 %) | 0.01 |
| — J/K passes; Z-vector products | 371; 25, 25, 31 | 297; 25, 25 | 74; 31 | none |
| Decapentaene, s | 27.79 | 20.26 | 7.53 (27 %) | 0.10 |
| — J/K passes; Z-vector products | 150; 6, 7, 7 | 124; 6, 7 | 26; 7 | none |

Seconds are the steps' runs, one run each, the step without its coupling
carried along its own path. The overlap's seconds leave out reading the files
and took 6 threads. On the GH200's 51.0 s L-RSB step, the rows that are the
coupling's alone (h_PQ's right-hand side and Z-vector, D^PT2's second walk,
the combination) are 5.4 s, 10.6 %, computed from
[`../step_redundancy/redundancy.md`](../step_redundancy/redundancy.md). Those
rows are 2.98 s of decapentaene's 7.53, so the whole share there should be
larger. The overlap at CAS(12,12) was not timed.

## Verdict

| Question | Verdict |
|---|---|
| The followed QD overlap in place of the coupling vector, for the time-derivative coupling | Port, for a scheme that needs no vector: it saves 20 % of PSB3's step and 27 % of decapentaene's. It needs #6760, #6761's `followed_overlaps`, and R written by a step without `[nac]` |
| (S − Sᵀ)/2 as the step element at an intersection | No port as it stands: at a finite turn the symmetric part is first order in h. S itself is sound, and a scheme that reads the whole matrix is not tried here |
| ½(d + d)·Δx near an intersection | No port: 799 where the states turn by 19 degrees |
| A hop's momentum direction without a vector | Not settled here: S gives a number along Δx, not a direction |
