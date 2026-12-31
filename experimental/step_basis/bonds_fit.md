# The bonds and the fit

Written by `bonds_fit.py page` from `bonds_fit.json`;
[`README.md`](README.md) reads it. Every number is one run on the
RTX 3080, the release binary at 282181187.

## PSB3's state 0, optimized

|  | cc-pVDZ | cc-pVDZ-no-H-p |
|---|---:|---:|
| Gradients | 11 | 11 |
| Largest gradient component, start and end, hartree/bohr | 2.5e-02, 3.3e-05 | 2.5e-02, 3.2e-05 |
| A bond's largest change by one more Newton step, Å | 6.9e-05 | 6.8e-05 |
| Farthest atom from the mean plane, Å | 0.0006 | 0.0006 |
| QD gap at the end, eV | 4.2519 | 4.2606 |
| Active, by SCF index | 17, 20, 21, 22, 24, 28 | 17, 20, 21, 22, 24, 28 |
| One run, median, s | 3.4 | 3.0 |

| Bond, Å | cc-pVDZ | cc-pVDZ-no-H-p | Change |
|---|---:|---:|---:|
| C1-C2 | 1.36227 | 1.36306 | +0.00078 |
| C1-H7 | 1.09492 | 1.09997 | +0.00505 |
| C1-H8 | 1.09297 | 1.09836 | +0.00539 |
| C2-C3 | 1.43997 | 1.44060 | +0.00063 |
| C2-H9 | 1.09481 | 1.09886 | +0.00405 |
| C3-C4 | 1.38382 | 1.38424 | +0.00041 |
| C3-H10 | 1.09835 | 1.10203 | +0.00367 |
| C4-C5 | 1.41653 | 1.41700 | +0.00046 |
| C4-H11 | 1.09538 | 1.09953 | +0.00415 |
| C5-N6 | 1.31763 | 1.31971 | +0.00208 |
| C5-H12 | 1.09572 | 1.09941 | +0.00369 |
| N6-H13 | 1.02059 | 1.02752 | +0.00693 |
| N6-H14 | 1.01891 | 1.02557 | +0.00666 |

## The auxiliary set, at close1

|  | cc-pVDZ | cc-pVDZ-no-H-p |
|---|---:|---:|
| RHF, exact ERI, hartree | -248.10869378 | -248.07344339 |
| RHF, cc-pVDZ-JKFIT less exact, µhartree | +363.9 | +322.1 |
| RHF, def2-universal-JKFIT less exact, µhartree | +57.3 | +46.4 |
| cc-pVDZ-JKFIT, functions | 604 | 604 |
| QD gap, cc-pVDZ-JKFIT, eV | 1.078240 | 1.073099 |
| def2-universal-JKFIT, functions | 596 | 596 |
| QD gap, def2-universal-JKFIT, eV | 1.078467 | 1.073362 |
| Universal less cc-pVDZ-JKFIT: gap, meV | +0.227 | +0.264 |
| Universal less cc-pVDZ-JKFIT: energy, states 0, 1, hartree | -2.6e-04, -2.5e-04 | -4.9e-04, -4.8e-04 |
| Universal less cc-pVDZ-JKFIT: gradient, largest \|Δ\|, states 0, 1, hartree/bohr | 5.5e-05, 7.3e-05 | 5.6e-05, 6.8e-05 |
| Universal less cc-pVDZ-JKFIT: g₁ - g₀, largest \|Δ\| | 2.8e-05 | 2.9e-05 |
| Universal less cc-pVDZ-JKFIT: coupling, largest \|Δ\| | 0.039 % | 0.045 % |

cc-pVDZ-no-H-p less cc-pVDZ, each auxiliary set used for both:

| Auxiliary set | Δgap, meV | max \|Δg\|, states 0, 1 |
|---|---:|---:|
| cc-pVDZ-JKFIT | -5.14 | 4.4e-03, 4.4e-03 |
| def2-universal-JKFIT | -5.10 | 4.4e-03, 4.4e-03 |
