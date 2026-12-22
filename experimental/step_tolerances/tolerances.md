# The carried step's solver tolerances

Written by `tolerances.py table` from `runs/` (`README.md` says how they were
run). Each row is run 0 of the carried step (state 0's gradient and the
coupling ⟨0|d1/dR⟩) at one `[casscf] response_tolerance` or `conv_tol_grad`,
against its sweep's tightest run: the gradient's largest |Δ| (hartree/bohr),
the coupling's largest |Δ| over its largest element ("(−)": its sign flipped
against the reference's, a state's phase, and aligned before the
difference), and the QD energies' largest |Δ|. The counts are the three
Z-vectors' (the state's Lagrangian, h_PQ's and d^CAS + d^PT2's): products of
H̃, the probes' 11 or 20 each among them and the solves' own in brackets;
the J/K passes (the `contract` scopes under the three Z-vector scopes); and
the sigmas of the two solves the log counts (the state's and h_PQ's; the
d^CAS + d^PT2 solve logs none). ρ is the probe column's Rayleigh quotient,
μ_min in the bar. The seconds are `timing.json`'s, under `sync_stages`.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

`[casscf] response_tolerance`, conv_tol_grad 1e-06, against the rt1e-10_ctg1e-06 run:

| response_tolerance | max \|Δg\| Eh/bohr | max \|Δd\| / max \|d\| | max \|ΔE\| Eh | H̃ products (the solves' own) | J/K | sigmas (two solves) | macro | ρ | CASSCF s | Z-vectors s | nevpt2_response s | steps s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-10 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 88 (17+18+20) | 183 | 4306 | 4 | 2.1820e-01 | 0.81 | 3.07 | 6.76 | 9.93 |
| 1e-09 | 2.27e-11 | 1.38e-10 (−) | 3.98e-13 | 84 (16+17+18) | 175 | 4171 | 4 | 2.1200e-01 | 0.81 | 2.95 | 6.71 | 9.84 |
| 1e-08 | 4.12e-10 | 9.60e-10 (−) | 5.68e-13 | 78 (14+15+16) | 163 | 3947 | 4 | 2.1660e-01 | 0.81 | 2.77 | 6.46 | 9.58 |
| 1e-07 | 6.17e-09 | 1.46e-08 (−) | 1.71e-13 | 73 (12+13+15) | 153 | 3497 | 4 | 2.1240e-01 | 0.81 | 2.53 | 6.23 | 9.40 |
| 1e-06 | refused: nevpt2 Lagrangian's gate: X^L is not symmetric on its active–active block, max \|X^L − X^Lᵀ\| 2.680e-8 past 1e-8 [step 'nevpt2_response'] | | | | | | | | | | | |

`[casscf] conv_tol_grad`, response_tolerance 1e-10, against the rt1e-10_ctg1e-08 run:

| conv_tol_grad | max \|Δg\| Eh/bohr | max \|Δd\| / max \|d\| | max \|ΔE\| Eh | H̃ products (the solves' own) | J/K | sigmas (two solves) | macro | ρ | CASSCF s | Z-vectors s | nevpt2_response s | steps s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-08 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 88 (17+18+20) | 183 | 4330 | 5 | 2.1730e-01 | 1.03 | 3.07 | 6.78 | 10.16 |
| 1e-07 | 3.57e-10 | 1.03e-08 (−) | 4.71e-11 | 88 (17+18+20) | 183 | 4335 | 4 | 2.1750e-01 | 0.81 | 3.10 | 6.85 | 10.05 |
| 1e-06 | 3.58e-10 | 1.03e-08 (−) | 4.76e-11 | 88 (17+18+20) | 183 | 4306 | 4 | 2.1820e-01 | 0.81 | 3.07 | 6.76 | 9.93 |
| 1e-05 | 1.30e-08 | 1.81e-07 | 1.31e-09 | 88 (17+18+20) | 183 | 4348 | 4 | 2.1360e-01 | 0.74 | 3.09 | 6.78 | 10.03 |

**Verdict:** against a gradient error at or under 1e-06 hartree/bohr and a coupling error at or under 1e-06 relative, the loosest `response_tolerance` is 1e-07, and the loosest `conv_tol_grad` 1e-05.

Acceptance (`tolerances.py table`'s check):

- ‖b^x‖: the largest of 66 coordinates' forward differences at 0.01 bohr, 1.1280e+00 (atom 4 x); μ_min, the probe's ρ, 2.1820e-01
- response_tolerance 1e-09: max |Δg| 2.27e-11 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-09 × 1.128e+00 / 2.1820e-01 = 5.17e-09: pass
- response_tolerance 1e-08: max |Δg| 4.12e-10 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-08 × 1.128e+00 / 2.1820e-01 = 5.17e-08: pass
- response_tolerance 1e-07: max |Δg| 6.17e-09 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-07 × 1.128e+00 / 2.1820e-01 = 5.17e-07: pass
- response_tolerance 1e-06: refused by the binary, no gradient to hold to the bar: nevpt2 Lagrangian's gate: X^L is not symmetric on its active–active block, max |X^L − X^Lᵀ| 2.680e-8 past 1e-8 [step 'nevpt2_response']
- the tightest run's QD energies [-386.9621125527897, -386.7967763592579] against redundancy.md's run 0 [-386.9621125527886, -386.79677635925805]: max |ΔE| 1.08e-12 hartree against 1e-10: pass

### L-RSB

Not run: no `--lrsb <dir>` run in `runs/lrsb/`.
