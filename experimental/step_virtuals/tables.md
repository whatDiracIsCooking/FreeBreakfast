# The tables

Written by `virtuals.py page` from `virtuals.json`;
[`README.md`](README.md) reads them. Every run is one card's: the
gfx1200, HIP, at e30e0c360, a cut's with `virtuals.patch`
on it. A difference is against the same cut's run at k = 0. A
canonical cut's edge is in hartree, a natural one's in electrons.

## Both cuts at equal k

| System, share | k | Canonical: Δgap, meV | Natural: Δgap, meV | Canonical: ΔE0, mhartree | Natural: ΔE0, mhartree |
|---|---:|---:|---:|---:|---:|
| PSB3 SA3-CAS(6,6), QD states 0 and 1, 5 % | 5 | +19.51 | +6.05 | +23.77 | +1.40 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, 10 % | 10 | +43.18 | +14.84 | +48.59 | +3.80 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, 20 % | 20 | +91.17 | +24.84 | +96.20 | +17.12 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, 30 % | 30 | +94.00 | +28.76 | +141.29 | +37.68 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, 40 % | 40 | +125.33 | +26.43 | +194.29 | +64.00 |
| Decapentaene SA2-CAS(10,10), 5 % | 8 | +1.12 | +0.83 | +27.84 | +2.82 |
| Decapentaene SA2-CAS(10,10), 10 % | 16 | +2.18 | +2.18 | +61.62 | +6.94 |
| Decapentaene SA2-CAS(10,10), 20 % | 32 | +9.99 | +6.17 | +131.27 | +29.81 |
| Decapentaene SA2-CAS(10,10), 30 % | 48 | +30.26 | +12.95 | +206.36 | +65.08 |
| Decapentaene SA2-CAS(10,10), 40 % | 64 | +43.36 | +27.25 | +294.49 | +113.01 |
| The L-RSB geometry at SA2-CAS(10,10), 5 % | 22 | -2.17 | +2.59 | +93.03 | +8.72 |
| The L-RSB geometry at SA2-CAS(10,10), 10 % | 43 | -4.29 | +5.01 | +179.48 | +21.28 |
| The L-RSB geometry at SA2-CAS(10,10), 20 % | 86 | -4.10 | +10.06 | +347.55 | +77.34 |
| The L-RSB geometry at SA2-CAS(10,10), 30 % | 130 | -0.20 | +14.11 | +549.58 | +173.25 |
| The L-RSB geometry at SA2-CAS(10,10), 40 % | 173 | +3.73 | +30.33 | +799.46 | +310.49 |

## The density's checks

| System | C^T S C less 1 | F less the run's energies | 1-RDM less the run's | Energy less the run's, hartree | Lowest virtual over highest occupied, hartree | Trace of D | Host, s | Host's peak, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSB3 SA3-CAS(6,6), QD states 0 and 1 | 1.9e-10 | 4.3e-10 | 4.4e-16 | -3.1e-10 | 0.462 | 0.381 | 0.3 | 0.2 |
| Decapentaene SA2-CAS(10,10) | 2.7e-10 | 1.3e-09 | 2.0e-15 | -3.5e-10 | 0.455 | 0.624 | 1.4 | 0.5 |
| The L-RSB geometry at SA2-CAS(10,10) | 2.2e-10 | 1.3e-09 | 2.9e-15 | -1.2e-09 | 0.451 | 2.066 | 49.3 | 4.9 |

## Checks

- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, k = 0 against the unpatched run: the QD energies 2.8e-14 hartree against 1e-12, the classes 9.9e-15: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 5 %: Si and Sij, which have no external index, move 6.9e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 10 %: Si and Sij, which have no external index, move 8.9e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 20 %: Si and Sij, which have no external index, move 8.6e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 30 %: Si and Sij, which have no external index, move 6.7e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 40 %: Si and Sij, which have no external index, move 1.5e-14 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, k = 0 against the unpatched run: the QD energies 0.0e+00 hartree against 1e-08, the classes 6.6e-15: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, 5 %: Si and Sij, which have no external index, move 9.5e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, 10 %: Si and Sij, which have no external index, move 1.9e-14 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, 20 %: Si and Sij, which have no external index, move 4.9e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, 30 %: Si and Sij, which have no external index, move 9.6e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, natural, 40 %: Si and Sij, which have no external index, move 5.0e-15 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, k = 0 against the unpatched run: the QD energies 5.7e-14 hartree against 1e-12, the classes 5.8e-15: pass
- Decapentaene SA2-CAS(10,10), canonical, 5 %: Si and Sij, which have no external index, move 4.5e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 10 %: Si and Sij, which have no external index, move 4.3e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 20 %: Si and Sij, which have no external index, move 1.0e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 30 %: Si and Sij, which have no external index, move 3.1e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 40 %: Si and Sij, which have no external index, move 2.6e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), natural, k = 0 against the unpatched run: the QD energies 5.7e-14 hartree against 1e-08, the classes 1.3e-14: pass
- Decapentaene SA2-CAS(10,10), natural, 5 %: Si and Sij, which have no external index, move 2.1e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), natural, 10 %: Si and Sij, which have no external index, move 3.2e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), natural, 20 %: Si and Sij, which have no external index, move 3.9e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), natural, 30 %: Si and Sij, which have no external index, move 4.3e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), natural, 40 %: Si and Sij, which have no external index, move 2.9e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, k = 0 against the unpatched run: the QD energies 2.3e-13 hartree against 1e-12, the classes 1.5e-14: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 5 %: Si and Sij, which have no external index, move 7.2e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 10 %: Si and Sij, which have no external index, move 1.6e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 20 %: Si and Sij, which have no external index, move 2.0e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 30 %: Si and Sij, which have no external index, move 1.2e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 40 %: Si and Sij, which have no external index, move 7.2e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, k = 0 against the unpatched run: the QD energies 2.3e-13 hartree against 1e-08, the classes 1.1e-14: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, 5 %: Si and Sij, which have no external index, move 1.1e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, 10 %: Si and Sij, which have no external index, move 3.0e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, 20 %: Si and Sij, which have no external index, move 9.5e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, 30 %: Si and Sij, which have no external index, move 1.1e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), natural, 40 %: Si and Sij, which have no external index, move 1.1e-16 hartree; no class gains energy: pass

## PSB3 SA3-CAS(6,6), QD states 0 and 1: 99 virtuals

| Cut | Share | k | Last kept, first dropped | E0, hartree | E1, hartree | E2, hartree | ΔE0, mhartree | ΔE1, mhartree | ΔE2, mhartree | Gap 0–1, hartree | Gap 0–2, hartree | Δgap 0–1, meV | Δgap 0–2, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -248.95519507 | -248.95518643 | -248.83172779 | +0.000 | +0.000 | +0.000 | 0.0000086 | 0.1234673 | +0.000 | +0.000 | 0.0545 |
| Canonical | 5 % | 5 | 2.798, 2.847 | -248.93142711 | -248.93070160 | -248.80796727 | +23.768 | +24.485 | +23.761 | 0.0007255 | 0.1234598 | +19.507 | -0.202 | 0.0646 |
| Canonical | 10 % | 10 | 2.464, 2.486 | -248.90660846 | -248.90501296 | -248.78311278 | +48.587 | +50.173 | +48.615 | 0.0015955 | 0.1234957 | +43.181 | +0.773 | 0.0703 |
| Canonical | 20 % | 20 | 2.158, 2.219 | -248.85899371 | -248.85563450 | -248.73536741 | +96.201 | +99.552 | +96.360 | 0.0033592 | 0.1236263 | +91.174 | +4.327 | 0.0552 |
| Canonical | 30 % | 30 | 1.821, 1.853 | -248.81390310 | -248.81044016 | -248.68962900 | +141.292 | +144.746 | +142.099 | 0.0034629 | 0.1242741 | +93.996 | +21.955 | 0.1513 |
| Canonical | 40 % | 40 | 1.613, 1.634 | -248.76090392 | -248.75628959 | -248.63651170 | +194.291 | +198.897 | +195.216 | 0.0046143 | 0.1243922 | +125.327 | +25.169 | 0.1390 |
| Natural | 0 % | 0 |  | -248.95519507 | -248.95518643 | -248.83172779 | +0.000 | +0.000 | +0.000 | 0.0000086 | 0.1234673 | +0.000 | +0.000 | 0.0545 |
| Natural | 5 % | 5 | 8.1e-05, 7.6e-05 | -248.95379783 | -248.95356688 | -248.83033588 | +1.397 | +1.620 | +1.392 | 0.0002309 | 0.1234620 | +6.049 | -0.145 | 0.0600 |
| Natural | 10 % | 10 | 1.4e-04, 1.3e-04 | -248.95139358 | -248.95083974 | -248.82793157 | +3.801 | +4.347 | +3.796 | 0.0005538 | 0.1234620 | +14.836 | -0.143 | 0.0651 |
| Natural | 20 % | 20 | 4.1e-04, 3.9e-04 | -248.93807406 | -248.93715257 | -248.81460250 | +17.121 | +18.034 | +17.125 | 0.0009215 | 0.1234716 | +24.840 | +0.117 | 0.0530 |
| Natural | 30 % | 30 | 5.5e-04, 5.5e-04 | -248.91751989 | -248.91645453 | -248.79378356 | +37.675 | +38.732 | +37.944 | 0.0010654 | 0.1237363 | +28.755 | +7.321 | 0.0088 |
| Natural | 40 % | 40 | 8.8e-04, 8.0e-04 | -248.89119482 | -248.89021497 | -248.76724435 | +64.000 | +64.971 | +64.483 | 0.0009799 | 0.1239505 | +26.428 | +13.148 | 0.0386 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 0.41 | 100 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.47 | 2.4 | 561.07 MiB | 11.5 |
| Canonical, 0 % | 0 | 0.39 | 100 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.45 | 2.3 | 561.07 MiB | 5.2 |
| Canonical, 5 % | 5 | 0.43 | 109 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.50 | 2.6 | 554.46 MiB | 11.0 |
| Canonical, 10 % | 10 | 0.37 | 95 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.43 | 2.3 | 548.14 MiB | 11.0 |
| Canonical, 20 % | 20 | 0.36 | 91 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.43 | 2.4 | 536.33 MiB | 10.7 |
| Canonical, 30 % | 30 | 0.30 | 76 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.36 | 2.3 | 525.66 MiB | 10.5 |
| Canonical, 40 % | 40 | 0.25 | 64 % | 78, 0.01 | 63, 0.13 | 0.01 | 0.31 | 2.1 | 516.12 MiB | 10.3 |
| Natural, 0 % | 0 | 0.40 | 100 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.45 | 2.3 | 561.07 MiB | 4.6 |
| Natural, 5 % | 5 | 0.37 | 94 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.43 | 2.2 | 554.46 MiB | 4.0 |
| Natural, 10 % | 10 | 0.35 | 89 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.41 | 2.2 | 548.14 MiB | 3.5 |
| Natural, 20 % | 20 | 0.31 | 79 % | 78, 0.01 | 63, 0.13 | 0.01 | 0.37 | 2.2 | 536.33 MiB | 3.2 |
| Natural, 30 % | 30 | 0.27 | 69 % | 78, 0.01 | 63, 0.13 | 0.01 | 0.33 | 2.1 | 525.66 MiB | 2.9 |
| Natural, 40 % | 40 | 0.25 | 62 % | 78, 0.00 | 63, 0.13 | 0.01 | 0.30 | 2.1 | 516.12 MiB | 2.6 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.010054 | -0.435207 | -0.033366 | -0.159602 | -0.015652 | -0.117282 | -0.776449 |
| Canonical | 5 % | +0.006 | +18.155 | +0.069 | +3.728 | +0.572 | +1.231 | +23.760 |
| Canonical | 10 % | +0.031 | +36.293 | +0.543 | +8.577 | +1.058 | +2.076 | +48.579 |
| Canonical | 20 % | +0.076 | +67.621 | +1.972 | +20.199 | +2.328 | +3.998 | +96.193 |
| Canonical | 30 % | +0.230 | +95.643 | +3.431 | +31.981 | +3.423 | +6.578 | +141.285 |
| Canonical | 40 % | +0.531 | +130.453 | +4.890 | +43.082 | +4.587 | +10.739 | +194.283 |
| Natural | 0 % | -0.010054 | -0.435207 | -0.033366 | -0.159602 | -0.015652 | -0.117282 | -0.776449 |
| Natural | 5 % | +0.013 | +0.858 | +0.012 | +0.192 | +0.026 | +0.289 | +1.390 |
| Natural | 10 % | +0.055 | +2.249 | +0.043 | +0.642 | +0.110 | +0.695 | +3.794 |
| Natural | 20 % | +0.126 | +12.763 | +0.159 | +2.590 | +0.293 | +1.181 | +17.113 |
| Natural | 30 % | +0.148 | +27.546 | +0.577 | +6.977 | +0.675 | +1.744 | +37.668 |
| Natural | 40 % | +0.189 | +46.512 | +1.055 | +11.730 | +1.286 | +3.219 | +63.992 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.024711 | -0.435207 | -0.033459 | -0.161458 | -0.024269 | -0.146958 | -0.836443 |
| Canonical | 5 % | +0.010 | +18.155 | +0.082 | +4.104 | +0.997 | +1.140 | +24.487 |
| Canonical | 10 % | +0.064 | +36.293 | +0.454 | +9.445 | +1.843 | +2.071 | +50.170 |
| Canonical | 20 % | +0.198 | +67.621 | +1.640 | +22.114 | +3.943 | +4.022 | +99.537 |
| Canonical | 30 % | +0.413 | +95.643 | +3.229 | +33.254 | +5.704 | +6.491 | +144.734 |
| Canonical | 40 % | +1.086 | +130.453 | +4.653 | +44.678 | +7.507 | +10.491 | +198.869 |
| Natural | 0 % | -0.024711 | -0.435207 | -0.033459 | -0.161458 | -0.024269 | -0.146958 | -0.836443 |
| Natural | 5 % | +0.020 | +0.858 | +0.013 | +0.189 | +0.042 | +0.502 | +1.625 |
| Natural | 10 % | +0.134 | +2.249 | +0.048 | +0.629 | +0.173 | +1.116 | +4.349 |
| Natural | 20 % | +0.342 | +12.763 | +0.169 | +2.531 | +0.448 | +1.782 | +18.034 |
| Natural | 30 % | +0.406 | +27.546 | +0.585 | +6.865 | +1.014 | +2.313 | +38.729 |
| Natural | 40 % | +0.488 | +46.512 | +1.102 | +11.366 | +1.808 | +3.696 | +64.972 |

Root 2's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.010044 | -0.435207 | -0.033957 | -0.163834 | -0.014036 | -0.106503 | -0.768470 |
| Canonical | 5 % | +0.007 | +18.155 | +0.068 | +3.769 | +0.569 | +1.198 | +23.766 |
| Canonical | 10 % | +0.030 | +36.293 | +0.540 | +8.694 | +1.042 | +2.027 | +48.626 |
| Canonical | 20 % | +0.074 | +67.621 | +1.970 | +20.525 | +2.273 | +3.920 | +96.384 |
| Canonical | 30 % | +0.236 | +95.643 | +3.462 | +32.898 | +3.240 | +6.639 | +142.118 |
| Canonical | 40 % | +0.531 | +130.453 | +4.950 | +44.332 | +4.306 | +10.680 | +195.252 |
| Natural | 0 % | -0.010044 | -0.435207 | -0.033957 | -0.163834 | -0.014036 | -0.106503 | -0.768470 |
| Natural | 5 % | +0.011 | +0.858 | +0.012 | +0.202 | +0.025 | +0.286 | +1.394 |
| Natural | 10 % | +0.068 | +2.249 | +0.043 | +0.667 | +0.105 | +0.668 | +3.801 |
| Natural | 20 % | +0.140 | +12.763 | +0.159 | +2.662 | +0.271 | +1.138 | +17.133 |
| Natural | 30 % | +0.167 | +27.546 | +0.578 | +7.296 | +0.630 | +1.739 | +37.955 |
| Natural | 40 % | +0.224 | +46.512 | +1.068 | +12.247 | +1.142 | +3.297 | +64.491 |

## Decapentaene SA2-CAS(10,10): 159 virtuals

| Cut | Share | k | Last kept, first dropped | E0, hartree | E1, hartree | ΔE0, mhartree | ΔE1, mhartree | Gap 0–1, hartree | Δgap 0–1, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -386.96247305 | -386.79804182 | +0.000 | +0.000 | 0.1644312 | +0.000 | -2.0609 |
| Canonical | 5 % | 8 | 3.063, 3.069 | -386.93463138 | -386.77015890 | +27.842 | +27.883 | 0.1644725 | +1.123 | -2.0614 |
| Canonical | 10 % | 16 | 2.634, 2.636 | -386.90085679 | -386.73634545 | +61.616 | +61.696 | 0.1645113 | +2.180 | -2.0758 |
| Canonical | 20 % | 32 | 2.366, 2.394 | -386.83120568 | -386.66640750 | +131.267 | +131.634 | 0.1647982 | +9.985 | -2.1826 |
| Canonical | 30 % | 48 | 2.007, 2.028 | -386.75611320 | -386.59056999 | +206.360 | +207.472 | 0.1655432 | +30.259 | -2.2391 |
| Canonical | 40 % | 64 | 1.784, 1.808 | -386.66798019 | -386.50195567 | +294.493 | +296.086 | 0.1660245 | +43.356 | -2.3452 |
| Natural | 0 % | 0 |  | -386.96247305 | -386.79804182 | +0.000 | +0.000 | 0.1644312 | +0.000 | -2.0609 |
| Natural | 5 % | 8 | 1.0e-04, 9.9e-05 | -386.95964841 | -386.79518650 | +2.825 | +2.855 | 0.1644619 | +0.835 | -2.0494 |
| Natural | 10 % | 16 | 1.5e-04, 1.4e-04 | -386.95553346 | -386.79102228 | +6.940 | +7.020 | 0.1645112 | +2.176 | -2.0219 |
| Natural | 20 % | 32 | 4.3e-04, 4.2e-04 | -386.93266690 | -386.76800885 | +29.806 | +30.033 | 0.1646580 | +6.172 | -1.9823 |
| Natural | 30 % | 48 | 6.1e-04, 6.0e-04 | -386.89739586 | -386.73248887 | +65.077 | +65.553 | 0.1649070 | +12.946 | -2.0034 |
| Natural | 40 % | 64 | 1.0e-03, 9.6e-04 | -386.84945905 | -386.68402640 | +113.014 | +114.015 | 0.1654327 | +27.250 | -2.0007 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 2.99 | 100 % | 36, 0.02 | 28, 1.83 | 0.03 | 3.38 | 6.0 | 2.02 GiB | 6.9 |
| Canonical, 0 % | 0 | 2.98 | 100 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.37 | 6.1 | 2.02 GiB | 2.4 |
| Canonical, 5 % | 8 | 2.89 | 97 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.28 | 5.5 | 2.00 GiB | 3.1 |
| Canonical, 10 % | 16 | 2.79 | 94 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.18 | 5.3 | 1.99 GiB | 2.0 |
| Canonical, 20 % | 32 | 2.60 | 87 % | 36, 0.02 | 28, 1.81 | 0.03 | 2.99 | 5.2 | 1.99 GiB | 1.9 |
| Canonical, 30 % | 48 | 2.40 | 81 % | 36, 0.02 | 28, 1.77 | 0.03 | 2.78 | 4.8 | 1.98 GiB | 1.8 |
| Canonical, 40 % | 64 | 2.26 | 76 % | 36, 0.01 | 28, 1.77 | 0.03 | 2.64 | 4.8 | 1.97 GiB | 1.7 |
| Natural, 0 % | 0 | 2.99 | 100 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.37 | 6.1 | 2.02 GiB | 2.2 |
| Natural, 5 % | 8 | 2.88 | 96 % | 36, 0.02 | 28, 1.82 | 0.03 | 3.27 | 6.0 | 2.00 GiB | 2.0 |
| Natural, 10 % | 16 | 2.79 | 93 % | 36, 0.02 | 28, 1.82 | 0.03 | 3.17 | 5.8 | 1.99 GiB | 1.8 |
| Natural, 20 % | 32 | 2.61 | 87 % | 36, 0.02 | 28, 1.82 | 0.03 | 2.99 | 5.6 | 1.99 GiB | 1.7 |
| Natural, 30 % | 48 | 2.45 | 82 % | 36, 0.02 | 28, 1.82 | 0.03 | 2.83 | 5.5 | 1.98 GiB | 1.7 |
| Natural, 40 % | 64 | 2.32 | 78 % | 36, 0.01 | 28, 1.82 | 0.03 | 2.69 | 5.2 | 1.97 GiB | 1.7 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.011912 | -0.704696 | -0.040102 | -0.243624 | -0.028134 | -0.195500 | -1.229703 |
| Canonical | 5 % | +0.000 | +23.424 | +0.000 | +3.238 | +0.190 | +0.990 | +27.842 |
| Canonical | 10 % | -0.000 | +51.474 | +0.000 | +7.280 | +0.505 | +2.357 | +61.617 |
| Canonical | 20 % | +0.073 | +101.082 | +1.464 | +21.299 | +1.561 | +5.792 | +131.270 |
| Canonical | 30 % | +0.211 | +148.290 | +3.790 | +39.452 | +3.665 | +10.956 | +206.364 |
| Canonical | 40 % | +0.878 | +204.138 | +6.590 | +59.794 | +5.877 | +17.223 | +294.500 |
| Natural | 0 % | -0.011912 | -0.704696 | -0.040102 | -0.243624 | -0.028134 | -0.195500 | -1.229703 |
| Natural | 5 % | -0.000 | +1.910 | -0.000 | +0.374 | +0.102 | +0.438 | +2.824 |
| Natural | 10 % | -0.000 | +4.674 | -0.000 | +0.950 | +0.259 | +1.055 | +6.939 |
| Natural | 20 % | +0.001 | +23.507 | +0.094 | +3.612 | +0.617 | +1.973 | +29.804 |
| Natural | 30 % | +0.012 | +50.256 | +0.778 | +10.334 | +1.197 | +2.500 | +65.076 |
| Natural | 40 % | +0.035 | +82.976 | +1.555 | +19.004 | +2.769 | +6.674 | +113.012 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.015538 | -0.704696 | -0.041003 | -0.247540 | -0.025985 | -0.194042 | -1.234098 |
| Canonical | 5 % | +0.000 | +23.424 | -0.000 | +3.309 | +0.183 | +0.967 | +27.883 |
| Canonical | 10 % | +0.000 | +51.474 | -0.000 | +7.388 | +0.480 | +2.353 | +61.696 |
| Canonical | 20 % | +0.076 | +101.082 | +1.484 | +21.859 | +1.525 | +5.606 | +131.631 |
| Canonical | 30 % | +0.258 | +148.290 | +3.741 | +40.747 | +3.588 | +10.843 | +207.467 |
| Canonical | 40 % | +1.062 | +204.138 | +6.572 | +61.695 | +5.746 | +16.866 | +296.079 |
| Natural | 0 % | -0.015538 | -0.704696 | -0.041003 | -0.247540 | -0.025985 | -0.194042 | -1.234098 |
| Natural | 5 % | -0.000 | +1.910 | +0.000 | +0.385 | +0.101 | +0.460 | +2.856 |
| Natural | 10 % | +0.000 | +4.674 | -0.000 | +0.964 | +0.247 | +1.135 | +7.021 |
| Natural | 20 % | +0.001 | +23.507 | +0.094 | +3.709 | +0.603 | +2.121 | +30.035 |
| Natural | 30 % | +0.013 | +50.256 | +0.777 | +10.648 | +1.155 | +2.705 | +65.554 |
| Natural | 40 % | +0.039 | +82.976 | +1.565 | +19.582 | +2.650 | +7.204 | +114.017 |

## The L-RSB geometry at SA2-CAS(10,10): 432 virtuals

| Cut | Share | k | Last kept, first dropped | E0, hartree | E1, hartree | ΔE0, mhartree | ΔE1, mhartree | Gap 0–1, hartree | Δgap 0–1, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -987.59796231 | -987.52783650 | +0.000 | +0.000 | 0.0701258 | +0.000 | -11.0268 |
| Canonical | 5 % | 22 | 2.804, 2.820 | -987.50493316 | -987.43488717 | +93.029 | +92.949 | 0.0700460 | -2.172 | -10.8485 |
| Canonical | 10 % | 43 | 2.645, 2.653 | -987.41848052 | -987.34851242 | +179.482 | +179.324 | 0.0699681 | -4.292 | -10.6223 |
| Canonical | 20 % | 86 | 2.281, 2.283 | -987.25041061 | -987.18043552 | +347.552 | +347.401 | 0.0699751 | -4.101 | -10.4609 |
| Canonical | 30 % | 130 | 1.979, 1.984 | -987.04838077 | -986.97826239 | +549.582 | +549.574 | 0.0701184 | -0.202 | -10.4129 |
| Canonical | 40 % | 173 | 1.786, 1.792 | -986.79850315 | -986.72824024 | +799.459 | +799.596 | 0.0702629 | +3.731 | -10.3501 |
| Natural | 0 % | 0 |  | -987.59796231 | -987.52783650 | +0.000 | +0.000 | 0.0701258 | +0.000 | -11.0268 |
| Natural | 5 % | 22 | 1.2e-04, 1.1e-04 | -987.58924077 | -987.51901991 | +8.722 | +8.817 | 0.0702209 | +2.586 | -11.0028 |
| Natural | 10 % | 43 | 1.8e-04, 1.7e-04 | -987.57668367 | -987.50637375 | +21.279 | +21.463 | 0.0703099 | +5.010 | -10.9281 |
| Natural | 20 % | 86 | 3.8e-04, 3.8e-04 | -987.52062465 | -987.45012926 | +77.338 | +77.707 | 0.0704954 | +10.057 | -10.9047 |
| Natural | 30 % | 130 | 6.3e-04, 6.2e-04 | -987.42471030 | -987.35406606 | +173.252 | +173.770 | 0.0706442 | +14.107 | -10.8192 |
| Natural | 40 % | 173 | 1.0e-03, 1.0e-03 | -987.28747317 | -987.21623272 | +310.489 | +311.604 | 0.0712405 | +30.331 | -11.1347 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 70.19 | 100 % | 130, 53.01 | 28, 1.83 | 1.08 | 75.65 | 97.7 | 6.35 GiB | 3.3 |
| Canonical, 0 % | 0 | 69.22 | 100 % | 130, 52.22 | 28, 1.81 | 1.05 | 74.63 | 96.8 | 6.35 GiB | 4.1 |
| Canonical, 5 % | 22 | 62.49 | 90 % | 108, 49.41 | 28, 1.82 | 1.03 | 67.89 | 90.1 | 6.34 GiB | 2.1 |
| Canonical, 10 % | 43 | 56.72 | 82 % | 102, 45.08 | 28, 1.82 | 1.02 | 62.11 | 84.2 | 6.33 GiB | 2.0 |
| Canonical, 20 % | 86 | 45.57 | 66 % | 88, 34.94 | 28, 1.81 | 0.95 | 50.90 | 73.0 | 6.32 GiB | 2.2 |
| Canonical, 30 % | 130 | 35.38 | 51 % | 72, 27.23 | 28, 1.81 | 0.91 | 40.65 | 62.8 | 6.30 GiB | 2.1 |
| Canonical, 40 % | 173 | 26.62 | 38 % | 64, 18.90 | 28, 1.80 | 0.86 | 31.84 | 53.5 | 6.28 GiB | 2.2 |
| Natural, 0 % | 0 | 69.63 | 100 % | 130, 52.58 | 28, 1.82 | 1.05 | 75.02 | 97.4 | 6.35 GiB | 2.5 |
| Natural, 5 % | 22 | 62.23 | 89 % | 108, 49.30 | 28, 1.82 | 1.02 | 67.60 | 90.0 | 6.34 GiB | 2.2 |
| Natural, 10 % | 43 | 56.53 | 81 % | 102, 44.98 | 28, 1.82 | 1.01 | 61.88 | 84.2 | 6.33 GiB | 2.4 |
| Natural, 20 % | 86 | 45.48 | 65 % | 88, 34.94 | 28, 1.81 | 0.94 | 50.78 | 73.2 | 6.32 GiB | 2.0 |
| Natural, 30 % | 130 | 35.25 | 51 % | 72, 27.14 | 28, 1.81 | 0.91 | 40.53 | 62.9 | 6.30 GiB | 2.0 |
| Natural, 40 % | 173 | 26.53 | 38 % | 64, 18.92 | 28, 1.80 | 0.86 | 31.75 | 54.0 | 6.28 GiB | 1.9 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.018161 | -2.772547 | -0.081734 | -0.310817 | -0.031999 | -0.233050 | -3.457471 |
| Canonical | 5 % | +0.007 | +85.177 | +0.324 | +5.998 | +0.357 | +1.110 | +92.973 |
| Canonical | 10 % | +0.013 | +165.837 | +0.687 | +10.273 | +0.713 | +1.832 | +179.354 |
| Canonical | 20 % | +0.078 | +312.982 | +2.461 | +24.997 | +1.935 | +4.922 | +347.373 |
| Canonical | 30 % | +0.221 | +487.824 | +5.192 | +43.936 | +3.651 | +8.561 | +549.385 |
| Canonical | 40 % | +0.499 | +709.580 | +8.240 | +62.896 | +5.192 | +12.833 | +799.239 |
| Natural | 0 % | -0.018161 | -2.772547 | -0.081734 | -0.310817 | -0.031999 | -0.233050 | -3.457471 |
| Natural | 5 % | +0.045 | +7.359 | +0.084 | +0.704 | +0.105 | +0.414 | +8.711 |
| Natural | 10 % | +0.149 | +17.427 | +0.207 | +1.939 | +0.324 | +1.196 | +21.241 |
| Natural | 20 % | +0.202 | +69.148 | +0.471 | +4.699 | +0.599 | +2.169 | +77.288 |
| Natural | 30 % | +0.295 | +154.563 | +1.414 | +12.592 | +1.326 | +2.980 | +173.171 |
| Natural | 40 % | +0.372 | +270.624 | +3.278 | +26.769 | +3.050 | +6.403 | +310.495 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.016730 | -2.772547 | -0.083225 | -0.315909 | -0.031085 | -0.231397 | -3.460288 |
| Canonical | 5 % | +0.007 | +85.177 | +0.324 | +6.027 | +0.345 | +1.126 | +93.006 |
| Canonical | 10 % | +0.013 | +165.837 | +0.697 | +10.322 | +0.682 | +1.901 | +179.451 |
| Canonical | 20 % | +0.076 | +312.982 | +2.460 | +25.243 | +1.810 | +5.009 | +347.580 |
| Canonical | 30 % | +0.218 | +487.824 | +5.226 | +44.355 | +3.403 | +8.745 | +549.771 |
| Canonical | 40 % | +0.485 | +709.580 | +8.291 | +63.602 | +4.877 | +12.982 | +799.816 |
| Natural | 0 % | -0.016730 | -2.772547 | -0.083225 | -0.315909 | -0.031085 | -0.231397 | -3.460288 |
| Natural | 5 % | +0.053 | +7.359 | +0.092 | +0.723 | +0.102 | +0.497 | +8.827 |
| Natural | 10 % | +0.200 | +17.427 | +0.226 | +1.985 | +0.317 | +1.346 | +21.500 |
| Natural | 20 % | +0.260 | +69.148 | +0.506 | +4.767 | +0.589 | +2.487 | +77.757 |
| Natural | 30 % | +0.363 | +154.563 | +1.456 | +12.775 | +1.292 | +3.402 | +173.852 |
| Natural | 40 % | +0.461 | +270.624 | +3.334 | +27.142 | +2.904 | +7.133 | +311.598 |
