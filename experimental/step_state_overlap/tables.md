# `step_state_overlap`: the tables

Written by `overlap.py table` from the runs, with `overlap.json`.

## The files

| Run | Cᵀ S C − 1 | CI − 1 | 1-RDM against the run's | S against itself − 1 | Orbital gradient | CASSCF gap, hartree | QD gap, hartree | norm of d, 1/bohr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PSB3 SA3-CAS(6,6), `converged` | 2.5e-14 | 1.8e-14 | 1.3e-15 | 6.1e-14 | 3.8e-09 | 6.03e-02 |  |  |
| PSB3 SA3-CAS(6,6), `previous` | 2.2e-14 | 1.4e-14 | 2.4e-15 | 1.5e-14 | 7.0e-09 | 6.03e-02 | 8.64e-06 | 5.71e+03 |
| PSB3 SA3-CAS(6,6), `step` | 3.8e-14 | 6.2e-15 | 2.0e-15 | 3.0e-14 | 4.4e-09 | 1.30e-02 | 0.0396 | 0.881 |
| PSB3 SA3-CAS(6,6), `cold` | 2.8e-14 | 1.3e-14 | 2.0e-15 | 2.0e-14 | 7.5e-09 | 1.30e-02 | 0.0396 | 0.881 |
| PSB3 SA3-CAS(6,6), `half` | 1.8e-14 | 6.7e-15 | 2.9e-15 | 2.1e-14 | 7.3e-09 | 3.19e-02 | 0.0214 | 1.96 |
| PSB3 SA3-CAS(6,6), `quarter` | 2.1e-14 | 1.5e-14 | 1.3e-15 | 1.3e-13 | 4.2e-09 | 4.55e-02 | 0.0111 | 3.94 |
| PSB3 SA3-CAS(6,6), `eighth` | 3.3e-14 | 1.2e-14 | 1.6e-15 | 1.3e-14 | 7.2e-09 | 5.28e-02 | 0.00564 | 7.87 |
| PSB3 SA3-CAS(6,6), `back-quarter` | 3.6e-14 | 1.5e-14 | 2.2e-15 | 2.0e-14 | 3.4e-08 | 2.05e-02 | 0.0308 | 1.22 |
| PSB3 SA3-CAS(6,6), `back-eighth` | 2.1e-14 | 1.2e-14 | 1.3e-15 | 2.3e-14 | 8.2e-09 | 1.61e-02 | 0.0353 | 1.03 |
| Decapentaene SA2-CAS(10,10), `converged` | 1.3e-13 | 8.4e-15 | 1.5e-14 | 5.3e-14 | 5.5e-08 | 1.69e-01 |  |  |
| Decapentaene SA2-CAS(10,10), `previous` | 6.8e-14 | 1.8e-14 | 1.5e-13 | 4.1e-14 | 4.1e-08 | 1.69e-01 | 0.164 | 0.724 |
| Decapentaene SA2-CAS(10,10), `step` | 5.6e-14 | 2.2e-14 | 1.3e-14 | 2.0e-14 | 8.4e-08 | 1.70e-01 | 0.165 | 0.721 |
| Decapentaene SA2-CAS(10,10), `cold` | 7.4e-14 | 1.8e-14 | 4.1e-14 | 6.4e-14 | 4.9e-08 | 1.70e-01 | 0.165 | 0.721 |
| Decapentaene SA2-CAS(10,10), `half` | 6.3e-14 | 1.5e-14 | 2.5e-14 | 4.4e-14 | 2.2e-08 | 1.69e-01 | 0.165 | 0.723 |

## PSB3 SA3-CAS(6,6), from x0: the QD states, following the nuclei

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 19.11 | 4.631e-01 | 8.316e-03 | 1.076e-03 | 4.670e-03 |
| h/2 | 0.2005 | 18.78 | 1.173e-01 (÷ 3.95) | 1.157e-03 (÷ 7.19) | 1.652e-03 (÷ 0.65) | 1.359e-03 (÷ 3.44) |
| h/4 | 0.1003 | 18.65 | 2.931e-02 (÷ 4.00) | 2.083e-04 (÷ 5.55) | 1.072e-03 (÷ 1.54) | 1.294e-03 (÷ 1.05) |
| h/8 | 0.0501 | 18.58 | 7.311e-03 (÷ 4.01) | 4.361e-05 (÷ 4.78) | 5.827e-04 (÷ 1.84) | 7.543e-04 (÷ 1.72) |

## PSB3 SA3-CAS(6,6), from x0: the CASSCF states, following

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 19.11 | 4.631e-01 | 3.630e-03 | 6.350e-03 | 2.670e-03 |
| h/2 | 0.2005 | 18.78 | 1.173e-01 (÷ 3.95) | 5.871e-04 (÷ 6.18) | 7.487e-04 (÷ 8.48) | 3.817e-04 (÷ 7.00) |
| h/4 | 0.1003 | 18.65 | 2.931e-02 (÷ 4.00) | 1.497e-04 (÷ 3.92) | 5.820e-05 (÷ 12.87) | 7.120e-05 (÷ 5.36) |
| h/8 | 0.0501 | 18.58 | 7.311e-03 (÷ 4.01) | 3.946e-05 (÷ 3.79) | 1.485e-06 (÷ 39.19) | 1.587e-05 (÷ 4.49) |

## PSB3 SA3-CAS(6,6), from x0: the QD states, orbitals in space

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 18.95 | 1.685e+00 | 1.279e-03 | 1.539e-04 | 1.002e-03 |
| h/2 | 0.2005 | 18.69 | 1.066e+00 (÷ 1.58) | 4.499e-04 (÷ 2.84) | 9.767e-04 (÷ 0.16) | 9.607e-04 (÷ 1.04) |
| h/4 | 0.1003 | 18.61 | 3.761e-01 (÷ 2.84) | 8.108e-05 (÷ 5.55) | 9.315e-04 (÷ 1.05) | 1.298e-03 (÷ 0.74) |
| h/8 | 0.0501 | 18.55 | 1.036e-01 (÷ 3.63) | 1.348e-05 (÷ 6.02) | 5.648e-04 (÷ 1.65) | 8.310e-04 (÷ 1.56) |

## PSB3 SA3-CAS(6,6), from x0: the coupling's step element, 01

| Displacement | (S₀₁ − S₁₀)/2, following | in space | ½(d + d)·Δx |
| --- | ---: | ---: | ---: |
| h | -2.8291e-01 | -5.3916e-02 | -7.9940e+02 |
| h/2 | -3.1084e-01 | -1.9851e-01 | -3.9970e+02 |
| h/4 | -3.1706e-01 | -2.8221e-01 | -1.9985e+02 |
| h/8 | -3.1788e-01 | -3.0849e-01 | -9.9925e+01 |

## PSB3 SA3-CAS(6,6), from x1: the QD states, following the nuclei

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 19.11 | 4.631e-01 | 8.316e-03 | 1.076e-03 | 4.670e-03 |
| h/2 | 0.2005 | 0.75 | 1.500e-01 (÷ 3.09) | 2.297e-04 (÷ 36.20) | 2.157e-04 (÷ 4.99) | 3.907e-03 (÷ 1.20) |
| h/4 | 0.1003 | 0.35 | 4.237e-02 (÷ 3.54) | 8.568e-05 (÷ 2.68) | 7.384e-05 (÷ 2.92) | 9.401e-04 (÷ 4.16) |
| h/8 | 0.0501 | 0.18 | 1.108e-02 (÷ 3.83) | 2.442e-05 (÷ 3.51) | 2.163e-05 (÷ 3.41) | 1.536e-04 (÷ 6.12) |

## PSB3 SA3-CAS(6,6), from x1: the CASSCF states, following

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 19.11 | 4.631e-01 | 3.630e-03 | 6.350e-03 | 2.670e-03 |
| h/2 | 0.2005 | 0.75 | 1.500e-01 (÷ 3.09) | 1.598e-03 (÷ 2.27) | 3.333e-03 (÷ 1.91) | 6.738e-04 (÷ 3.96) |
| h/4 | 0.1003 | 0.35 | 4.237e-02 (÷ 3.54) | 5.656e-04 (÷ 2.83) | 7.985e-04 (÷ 4.17) | 1.419e-04 (÷ 4.75) |
| h/8 | 0.0501 | 0.18 | 1.108e-02 (÷ 3.83) | 1.677e-04 (÷ 3.37) | 1.202e-04 (÷ 6.65) | 2.509e-05 (÷ 5.66) |

## PSB3 SA3-CAS(6,6), from x1: the QD states, orbitals in space

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 18.95 | 1.685e+00 | 1.279e-03 | 1.539e-04 | 1.002e-03 |
| h/2 | 0.2005 | 0.86 | 1.077e+00 (÷ 1.56) | 3.415e-06 (÷ 374.50) | 1.707e-04 (÷ 0.90) | 2.771e-03 (÷ 0.36) |
| h/4 | 0.1003 | 0.40 | 3.842e-01 (÷ 2.80) | 1.939e-05 (÷ 0.18) | 8.927e-05 (÷ 1.91) | 9.360e-04 (÷ 2.96) |
| h/8 | 0.0501 | 0.20 | 1.064e-01 (÷ 3.61) | 7.373e-06 (÷ 2.63) | 2.884e-05 (÷ 3.10) | 1.763e-04 (÷ 5.31) |

## PSB3 SA3-CAS(6,6), from x1: the coupling's step element, 01

| Displacement | (S₀₁ − S₁₀)/2, following | in space | ½(d + d)·Δx |
| --- | ---: | ---: | ---: |
| h | -2.8291e-01 | -5.3916e-02 | -7.9940e+02 |
| h/2 | -4.6899e-03 | -1.9741e-03 | -2.1433e-03 |
| h/4 | -2.4557e-03 | -1.4628e-03 | -1.5897e-03 |
| h/8 | -1.1381e-03 | -7.1230e-04 | -7.2575e-04 |

## PSB3 SA3-CAS(6,6), from x0: x0's states 0 and 1 turned

By the turn of the overlap at h/8, one angle for every row.

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 | symmetric 02 | symmetric 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h | 0.4010 | 1.90 | 4.631e-01 | 2.189e-04 | 5.063e-04 | 8.842e-03 |
| h/2 | 0.2005 | 1.19 | 1.173e-01 (÷ 3.95) | 7.883e-05 (÷ 2.78) | 3.999e-05 (÷ 12.66) | 1.282e-03 (÷ 6.90) |
| h/4 | 0.1003 | 0.67 | 2.931e-02 (÷ 4.00) | 3.235e-05 (÷ 2.44) | 2.403e-05 (÷ 1.66) | 1.930e-04 (÷ 6.64) |
| h/8 | 0.0501 | 0.35 | 7.311e-03 (÷ 4.01) | 9.441e-06 (÷ 3.43) | 8.234e-06 (÷ 2.92) | 3.825e-05 (÷ 5.05) |

## Decapentaene SA2-CAS(10,10), from x0: the QD states, following the nuclei

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.07 | 1.261e-03 | 3.943e-05 |
| h/2 | 0.0100 | 0.03 | 3.179e-04 (÷ 3.97) | 9.948e-06 (÷ 3.96) |

## Decapentaene SA2-CAS(10,10), from x0: the CASSCF states, following

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.07 | 1.261e-03 | 3.374e-05 |
| h/2 | 0.0100 | 0.03 | 3.179e-04 (÷ 3.97) | 8.510e-06 (÷ 3.96) |

## Decapentaene SA2-CAS(10,10), from x0: the QD states, orbitals in space

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.06 | 1.389e-02 | 3.725e-05 |
| h/2 | 0.0100 | 0.03 | 3.492e-03 (÷ 3.98) | 9.434e-06 (÷ 3.95) |

## Decapentaene SA2-CAS(10,10), from x0: the coupling's step element, 01

| Displacement | (S₀₁ − S₁₀)/2, following | in space | ½(d + d)·Δx |
| --- | ---: | ---: | ---: |
| h | +1.1414e-03 | +1.0682e-03 | +1.0807e-03 |
| h/2 | +5.7611e-04 | +5.4098e-04 | +5.4537e-04 |

## Decapentaene SA2-CAS(10,10), from x1: the QD states, following the nuclei

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.07 | 1.261e-03 | 3.943e-05 |
| h/2 | 0.0100 | 0.03 | 3.130e-04 (÷ 4.03) | 9.771e-06 (÷ 4.04) |

## Decapentaene SA2-CAS(10,10), from x1: the CASSCF states, following

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.07 | 1.261e-03 | 3.374e-05 |
| h/2 | 0.0100 | 0.03 | 3.130e-04 (÷ 4.03) | 8.362e-06 (÷ 4.03) |

## Decapentaene SA2-CAS(10,10), from x1: the QD states, orbitals in space

| Displacement | bohr | QD turn, degrees | ‖SᵀS − 1‖ | symmetric 01 |
| --- | ---: | ---: | ---: | ---: |
| h | 0.0200 | 0.06 | 1.389e-02 | 3.725e-05 |
| h/2 | 0.0100 | 0.03 | 3.488e-03 (÷ 3.98) | 9.256e-06 (÷ 4.02) |

## Decapentaene SA2-CAS(10,10), from x1: the coupling's step element, 01

| Displacement | (S₀₁ − S₁₀)/2, following | in space | ½(d + d)·Δx |
| --- | ---: | ---: | ---: |
| h | +1.1414e-03 | +1.0682e-03 | +1.0807e-03 |
| h/2 | +5.6538e-04 | +5.3093e-04 | +5.3528e-04 |

## d at the middle, along x₁ − x₀, by piece

| System | h₀₁/ΔE | d^CAS | d^PT2 | total | the frame's, computed |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSB3 SA3-CAS(6,6) | +6.3483e-02 | -6.7119e-02 | +7.5624e-05 | -3.5601e-03 | +3.4362e-03 |
| Decapentaene SA2-CAS(10,10) | -8.9043e-05 | +1.1622e-03 | +7.4829e-06 | +1.0806e-03 | -6.8354e-05 |

## The step with its coupling and without

| System, run | Runs, s | Macro iterations | J/K passes | Z-vector products | Z-vector sigmas | Load at the start | One overlap on the host, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PSB3 SA3-CAS(6,6), `coupled` | 6.47 | 6 | 371 | [25, 25, 31] | 4625 | 0.97 | 0.01 |
| PSB3 SA3-CAS(6,6), `uncoupled` | 5.2 | 6 | 297 | [25, 25] | 2893 | 1.26 | 0.01 |
| Decapentaene SA2-CAS(10,10), `coupled` | 27.79 | 3 | 150 | [6, 7, 7] | 1499 | 1.15 | 0.10 |
| Decapentaene SA2-CAS(10,10), `uncoupled` | 20.26 | 3 | 124 | [6, 7] | 979 | 1.05 | 0.10 |
