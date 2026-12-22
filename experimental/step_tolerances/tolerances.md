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
"(gate off)" marks a row run with `[nevpt2_response] symmetry_gate = false`,
the Lagrangian's symmetry gate off; every other row has it on.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

`[casscf] response_tolerance`, conv_tol_grad 1e-06, against the rt1e-10_ctg1e-06 run:

| response_tolerance | max \|Δg\| Eh/bohr | max \|Δd\| / max \|d\| | max \|ΔE\| Eh | H̃ products (the solves' own) | J/K | sigmas (two solves) | macro | ρ | CASSCF s | Z-vectors s | nevpt2_response s | steps s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-10 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 88 (17+18+20) | 183 | 4332 | 4 | 2.1790e-01 | 0.83 | 4.36 | 8.75 | 13.04 |
| 1e-09 | 2.12e-11 | 9.25e-11 | 5.12e-13 | 84 (16+17+18) | 175 | 4250 | 4 | 2.1860e-01 | 0.82 | 3.03 | 6.77 | 10.08 |
| 1e-08 | 4.38e-10 | 7.84e-10 (−) | 1.59e-12 | 78 (14+15+16) | 163 | 4000 | 4 | 2.2640e-01 | 0.81 | 2.80 | 6.51 | 9.56 |
| 1e-07 | 6.15e-09 | 1.46e-08 | 1.53e-12 | 73 (12+13+15) | 153 | 3525 | 4 | 2.1900e-01 | 0.80 | 2.53 | 6.22 | 9.22 |
| 1e-06 (gate off) | 3.45e-08 | 5.53e-08 (−) | 1.82e-12 | 69 (11+12+13) | 145 | 3203 | 4 | 2.1710e-01 | 0.81 | 2.31 | 5.70 | 8.78 |

`[casscf] conv_tol_grad`, response_tolerance 1e-10, against the rt1e-10_ctg1e-08 run:

| conv_tol_grad | max \|Δg\| Eh/bohr | max \|Δd\| / max \|d\| | max \|ΔE\| Eh | H̃ products (the solves' own) | J/K | sigmas (two solves) | macro | ρ | CASSCF s | Z-vectors s | nevpt2_response s | steps s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-08 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 88 (17+18+20) | 183 | 4340 | 5 | 2.1850e-01 | 1.03 | 3.08 | 6.75 | 10.04 |
| 1e-07 | 3.56e-10 | 1.03e-08 | 4.84e-11 | 88 (17+18+20) | 183 | 4278 | 4 | 2.1880e-01 | 0.80 | 3.03 | 6.70 | 9.79 |
| 1e-06 | 3.58e-10 | 1.03e-08 | 4.79e-11 | 88 (17+18+20) | 183 | 4332 | 4 | 2.1790e-01 | 0.83 | 4.36 | 8.75 | 13.04 |
| 1e-05 | 1.30e-08 | 1.81e-07 (−) | 1.31e-09 | 88 (17+18+20) | 183 | 4340 | 4 | 2.1880e-01 | 0.74 | 3.09 | 6.77 | 9.75 |

**Verdict:** against a gradient error at or under 1e-06 hartree/bohr and a coupling error at or under 1e-06 relative, the loosest `response_tolerance` is 1e-06 (with `[nevpt2_response] symmetry_gate = false`), and the loosest `conv_tol_grad` 1e-05.

Acceptance (`tolerances.py table`'s check):

- ‖b^x‖: the largest of 66 coordinates' forward differences at 0.01 bohr, 1.1280e+00 (atom 4 x); μ_min, the probe's ρ, 2.1790e-01
- response_tolerance 1e-09: max |Δg| 2.12e-11 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-09 × 1.128e+00 / 2.1790e-01 = 5.18e-09: pass
- response_tolerance 1e-08: max |Δg| 4.38e-10 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-08 × 1.128e+00 / 2.1790e-01 = 5.18e-08: pass
- response_tolerance 1e-07: max |Δg| 6.15e-09 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-07 × 1.128e+00 / 2.1790e-01 = 5.18e-07: pass
- response_tolerance 1e-06 (gate off): max |Δg| 3.45e-08 Eh/bohr against τ ‖b^x‖ / μ_min = 1e-06 × 1.128e+00 / 2.1790e-01 = 5.18e-06: pass
- the tightest run's QD energies [-386.96211255278894, -386.79677635925765] against redundancy.md's run 0 [-386.96211255278905, -386.79677635925833]: max |ΔE| 6.82e-13 hartree against 1e-10: pass

### L-RSB

Not run: no `--lrsb <dir>` run in `runs/lrsb/`.
